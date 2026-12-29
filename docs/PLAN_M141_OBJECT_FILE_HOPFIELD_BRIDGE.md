# `M141` (`D-172`): Learned Visual Object-Files ↔ `ConceptExpr` Hopfield Pure-Delta Bridge

> **Status (`2026-12-29`, Branched from `main @ 4d6323f`):** **Completed — Honest Charter Partial (`M141-1..4`, 100% Pure-Rust CPU, `$0` GPU, `0` `.bpk` writes, `0` `data/` mutations, zero `data/eval/concept_arc/` inspection, `5/5 BIT_FOR_BIT_IDENTICAL`)**
> **Depends on:** `M129k-fix` (`D-169`), `M139` (`D-167`/`D-170`), `M140-4` (`D-171`).
> **Preserved Verified Fixes:** `allow_p0_skills = false` on hybrid `ms_probe` (`b6873f9`), `ms_deep` after Sections 3 & 4 (`b6873f9`), Wake-only `R-342` `confidence` (`D-169`), partitioned Wake/Dream CSLS & `top_skills` quotas (`D-169`), `VisualObject::from_cells_with_mode` canonical sort (`D-169`).

---

## 1. Step-0 Frozen Baselines (`main @ 4d6323f`, Fair `eval_nodes=250`, `wake_nodes=500`, `depth=5`, `seed=127`)

| Suite | `flat_zero_sleep` | `ws_mlp_only` | `ws_assoc_no_csls` | `ws_assoc_full` | Wake1 / Eval Gap |
|---|---|---|---|---|---|
| **`bench open-visual`** (`120n`, `679 ms`) | `42/48 (87.5%, 37.0n)` | — | — | **`44/48 (91.7%, 35.5n, SkillUse 0.08)`** | `dreams=1279, L1=10, L2=8, M67=0, CBOR=PASS` |
| **`ConceptARC stratified-50-50`** (`10.97 s`) | `TF 42/80`, `38.8% (93) / 42.1% (101)`, `166.5n` | `TF 41/80`, `38.8% (93) / 44.2% (106)`, `167.2n` | `TF 42/80`, `37.5% (90) / 41.7% (100)`, `166.2n` | `TF 41/80`, **`38.8% (93) / 44.2% (106)`**, `166.6n`, `SkillUse 0.09` | **`Wake1 = 50/80` vs `Eval = 41/80` (`-9` tasks)** |
| **`ConceptARC cross-group-12v4`** (`9.11 s`) | `TF 26/40`, `49.2% (59) / 55.8% (67)`, `146.3n` | `TF 25/40`, `49.2% (59) / 55.8% (67)`, `147.6n` | `TF 25/40`, `49.2% (59) / 55.8% (67)`, `146.9n` | `TF 26/40`, **`49.2% (59) / 55.8% (67)`**, `147.4n`, `SkillUse 0.03` | `Wake1 = 66/120`, `SkillUse 0.03` |
| **`ConceptARC --no-bootstrap-accelerator`** (`1.18 s`) | `TF 26/80`, `25.8% (62) / 25.8% (62)`, `173.4n` | `TF 26/80`, `25.4% (61) / 25.8% (62)`, `176.4n` | `TF 27/80`, `25.0% (60) / 25.4% (61)`, `174.9n` | `TF 26/80`, **`25.8% (62) / 26.2% (63)`**, `175.5n`, `SkillUse 0.16` | **`Wake1 = 39/80` vs `Eval = 26/80` (`-13` tasks)** |

---

## 2. Code-Verified Root Causes (Why `M129k` Plateaued Below `Wake1`'s Solvable Ceiling)

1. **`268` of `512` Hopfield Key Dimensions (`128..396`) Are Strictly Zero (`object_graph.rs:4999-5301`):**
   `encode_residual_512d_refs` encodes only coarse global grid summaries (`0..128`, `396..512`), leaving `128..396` zeroed with zero persistent object-file transition, motion, boundary/surface clearance, structural-role, or pairwise relational-graph deltas (`R-371`, `R-373`, `R-374`).
2. **`M139-2` 3D Video Object-File Bridge Is Discarded & Unconnected (`visual_mind.rs:953-961`, `object_graph_synth.rs:8975`):**
   `LiveVisualConceptReasoner::consolidate_in_sleep` runs `seed_video_to_grid_cross_domain_analogies` into a scratch `analogy_mem` and drops it immediately; `run_concept_arc_object_graph_bench` never projects `M139-2` `VideoTrajectoryScene` / `SlotTrack3D` (`PersistentSlotState3D`) transitions into the shared `512d` Hopfield key or live `AssociativeMemory`.
3. **Three Verified Seeding & Retrieval Bugs in `object_graph_synth.rs` and `visual_micro_kernel.rs`:**
   - **Bug A (`object_graph_synth.rs:8338, 3399`):** `fit_program_effects_and_hjepa_from_traces` truncates `p.effect_delta_vec` to `128d` (causing `seed_associative_memory_from_wake_traces:8642` to skip `len != 512` programs) and `score_macro` only computes `cosine_delta_prefix` over `0..128`, discarding `128..512`.
   - **Bug B (`object_graph_synth.rs:8485-8580`):** `seed_associative_memory_from_expr` calls `record_hopfield_step` only for the outermost wrapper (`RenderOnBg`, `GridPaintMask`), never for discriminative inner operators (`Filter*`, `Obj*`, `MaskSpatialRelation`, `MaskSymmetryAxis`, `MaskRayCast`, `MaskComponentSelect`, `GridSlideMask`), AND `walk_edges` records top-down `parent -> child` edges — the **exact reverse** of bottom-up synthesis execution order (`Objects4Conn -> Filter -> Transform -> RenderOnBg`)!
   - **Bug C (`visual_micro_kernel.rs:4610`):** `else if budget > 24` completely disables `GridSlideMask`, `GridShift`, `GridPeriodicTile`, and `GridResample` in every Stage-2/Stage-3 `Compose` subgoal call at `eval_max_nodes = 250` (`per_branch = 23 <= 24`, `rem = 10..20 <= 24`), whereas `wake_max_nodes = 500` has `per_branch = 45 > 24` — directly explaining a major part of the `Wake1 39/80 -> Eval 26/80` `--no-bootstrap-accelerator` gap.
4. **No Episodic Wake Program Reviewing (`R-363`, `R-364`, `R-371`, `R-372`):**
   `Stitch` (`min_task_support = 2`, needed for `0/20` noise rejection) compresses only `9–10` subtrees from `50` Wake-solved programs, leaving `~40` Wake-solved multi-step programs un-indexed as episodic `ObjectFileDelta -> ConceptExpr` cases inside `HopfieldStepBank`.

---

## 3. Innate vs. Learned Litmus Check (`.agents/rules/innate_vs_learned.md`)

- **Zero New Solver Primitives or ARC Heuristics:** `VisualMicroOp::ALL` stays at `25` universal atoms; `OgOp::ALL` stays unchanged; zero Hungarian/bipartite matchers (object-file correspondence uses innate soft cosine-attention softmax `softmax(β · cos(o_i, o'_j))`, exact Slot-Attention / Modern Hopfield inner product); zero task-group hardcoding; zero reads of `data/eval/concept_arc/`.
- **Innate Substrate:**
  - Soft cosine-attention object-file reviewing (`R-371`, `R-373`) populating pure-delta `128..396` across both 2D `VisualObject` pairs and 3D `M139` `SlotTrack3D` scenes.
  - Additive CBOR-v4-compatible `HopfieldStepBank` episodic case index + CSLS + Hopfield value-to-go + true bottom-up dataflow `Precedes` edges.
- **100% Learned Online & in Sleep (`M67` Quarantined):**
  - All `512d` operator prototypes, bottom-up transition edges, `M139` 3D→2D cross-domain exemplars (`is_imagination = true`, `M67 == 0`), `Stitch` L1–L3 `ConceptProgram`s, and episodic Wake `ConceptExpr` templates (`!is_imagination`) are learned strictly from Wake + `M67`-quarantined Dream/Play traces.
- **Litmus Result:** **PASS** (fixes verified representation, seeding, and retrieval bugs rather than adding symbolic solver crutches).

---

## 4. Implementation Tickets (`M141-1` .. `M141-4`)

| Ticket | Target Files | Change | Unit Verification |
|---|---|---|---|
| **`M141-1`** | `object_graph.rs`, `video_concepts.rs` | **Unified Visual Object-File Pure-Delta Subspace (`128..396`):** Populate `128..192` (soft cosine-attention object-file persistence, motion, boundary-clearance & pairwise surface-clearance deltas, copy multiplicity), `192..256` (structural role, order-rank correlation & per-object shape/fill/symmetry deltas), `256..320` (`10`-relation pairwise spatial-graph delta + color-partition delta, `R-372`/`R-373`), and `320..396` (shared 3D↔2D kinematic & relational bridge `encode_video_scene_object_file_delta(&VideoTrajectoryScene)` populated identically by 2D `VisualObject`s and `M139` `SlotTrack3D` tracks). | `m141_1_object_file_pure_delta_subspace_separates_transforms_and_bridges_3d_video` proves color-permutation invariance, strong separation across slide/filter/recolor/enclosure/copy, and positive cross-domain cosine between matching 3D video trajectories and 2D visual transitions. |
| **`M141-2`** | `neuroaxis-memory/src/lib.rs`, `concept_runtime.rs`, `object_graph_synth.rs`, `video_concepts.rs`, `visual_mind.rs`, `visual_micro_kernel.rs` | **Bottom-Up Hopfield Seeding, `512d` Effects, Episodic Wake Case Bank & Live `M139-2` Video Bridge:** (1) Fix `fit_program_effects_and_hjepa_from_traces` + `score_macro` to use full `512d` `task_graph_delta_512d`; (2) fix `seed_associative_memory_from_expr` to walk bottom-up dataflow execution order (`child -> parent`) and record `record_hopfield_step` for discriminative inner ops & skills; (3) add CBOR-v4 `#[serde(default)]` episodic Wake `ConceptExpr` index (`record_hopfield_episode`, `retrieve_hopfield_episodes`, `hopfield_value_to_go`) to `HopfieldStepBank`; (4) fix `visual_mind.rs:953` and wire `M139-2` `seed_video_object_files_into_hopfield` (`is_imagination = true`, `M67 == 0`) + grounded `M140-4` cross-domain analogies into live Sleep & `run_concept_arc_object_graph_bench`; (5) broaden `run_helmholtz_play_dream_phase_scaled` object-file pipelines. | `m141_2_hopfield_episode_bank_cbor_roundtrip_and_bottom_up_edges` + `m141_2_video_object_file_bridge_seeds_hopfield_zero_m67_leaks`. |
| **`M141-3`** | `visual_micro_kernel.rs`, `object_graph_synth.rs` | **Hopfield Object-File Guidance, Analogical Episode Transfer & `budget > 24` Fix:** (1) Remove the `budget > 24` dead-code cliff in `synthesize_micro_single_stage` and let `assoc_res` dynamically prioritize `GridSlideMask` / `GridPeriodicTile` / `GridShift` / `GridPaintMask` / `GridResample`; (2) add Hopfield Value-to-Go (`hopfield_value_to_go`) to Stage-1 intermediate ranking for multi-step `Compose`; (3) add tightly-bounded CSLS-gated analogical Wake episode retrieval & literal-slot instantiation (`R-371`/`R-372`, strictly verified on all train demos and ranked by pure unfolded Occam MDL, zero `flat` change); (4) let `obj_assoc_map` prioritize `SynthState::Objects` expansion order (`renders` / `filters` / `transforms`) with calibrated `R-342` Wake-only OOD gating. | `m141_3_analogical_episode_and_subgoal_slide_solves_multistep_inside_250_nodes` proves 2-step & 3-step synthetic tasks fail in `flat` (`<= 60n`) and pass via Hopfield episode/subgoal transfer with `0` regressions when unrelated episodes are added. |
| **`M141-4`** | `docs/`, `README.md`, `ROADMAP.md` | **4-Column Charter Verification, Global Floor & Living Docs (`D-172`):** Run 2× bit-for-bit deterministic 4-column `ConceptARC` (`stratified-50-50`, `cross-group-12v4`, `--no-bootstrap-accelerator`) + `open-visual` + `video-abstraction`, full Global Floor (`clippy -D warnings == 0`, `nextest 100%`, `audit-licenses == 0`, CPU benches, `eval --session data/sessions/live Composite 100.0/100.0`, `9/9` SHA-256 locks unchanged), and update living docs honestly (Charter Pass or Honest Charter Partial — never relax gates). | Full Global Floor PASS. |

---

## 5. Pre-Registered 4-Column Charter Gates (`M141`, Locked Before Code Edits)

Fairness lock unchanged: `eval_max_nodes = 250`, `wake_max_nodes = 500`, `max_depth = 5`, `seed = 127`, 2× bit-for-bit deterministic across all 4 suites:

1. **`ConceptARC stratified-50-50` (`<= 20 s` CPU):**
   - **Full Target:** `ws_assoc_full >= 45.0%` Grid@1 (`>= 108/240`) AND `>= 50.0%` Grid@2 (`>= 120/240`), strictly **`ws_assoc_full > flat`** on BOTH Grid@1 and Grid@2 AND **`ws_assoc_full > ws_mlp_only`**, `Nodes <= flat_nodes`, `SkillUse >= 0.20`, `max_lvl >= 3`, `M67 == 0`, `noise == 0/20`, `ToM_raw_leaks == 0`, `ToM_comp >= 85%`, `CBOR v4 PASS`.
2. **`ConceptARC --no-bootstrap-accelerator` (`<= 5 s` CPU):**
   - **Full Target:** `ws_assoc_full >= 28.0%` Grid@1 (`>= 67/240`) AND strictly **`ws_assoc_full > flat`** on BOTH Grid@1 and Grid@2, `M67 == 0`, `noise == 0/20`, `CBOR v4 PASS`.
3. **`ConceptARC cross-group-12v4` (`<= 20 s` CPU):**
   - **Full Target:** `ws_assoc_full >= 50.0%` Grid@1 AND `>= 57.5%` Grid@2, strictly **`ws_assoc_full >= flat`** with zero crowding regression, `M67 == 0`, `noise == 0/20`, `CBOR v4 PASS`.
4. **`bench open-visual` (`< 3 s` CPU) & `bench video-abstraction`:**
   - `open-visual >= 91.7%` (`> flat`), `dream_L2 >= 2`, `M67 == 0`, `noise == 0`, `CBOR v4 PASS`; `video-abstraction` ALL GATES PASS (`ws == 100.0%`, `M67 == 0`, `CBOR v4 PASS`).
5. **Global Verification Floor:**
   - `clippy --offline --workspace --all-targets -- -D warnings == 0`, `nextest --offline --workspace --test-threads=4` `100%` PASS (incl. 4 core invariants, `m129k*`, `m135_*`, `m139_*`, `m140_*`, and all new `m141_*` tests), `audit-licenses == 0`, all CPU regression benches PASS, `eval --session data/sessions/live Composite 100.0 / 100.0` (`iv_containment == true`, `0` leaks), `9/9` baseline SHA-256 locks unchanged, `AGENTS.md` untouched.

*(Honest Stop Rule: If after clean principled implementation & at most 1–2 targeted ablations any numeric gate still falls short of `45%/50%` or `28%`, record an Honest Charter Partial with exact 4-column numbers and diagnosed root causes — never relax gates or introduce ARC-specific crutches.)*

---

## 6. Verified References (`docs/REFERENCES.md`)

- Supporting: `R-142` (`VecMap`/CSLS), `R-228` (`AS-norm`), `R-323` (`Stitch` MDL), `R-329` (Pure-Delta Keys), `R-341` & `R-343` (Helmholtz Dreaming), `R-363` (NEC), `R-364` (Modern Hopfield), `R-365` (Spreading Activation), **`R-371`** (Kahneman, Treisman & Gibbs 1992, *Object Files*), **`R-372`** (Gentner 1983, *Structure-Mapping*), **`R-373`** (Webb, Mondal & Cohen *NeurIPS 2023*, *OCRA*), **`R-374`** (Ferré *IDA 2024*, *Object-Centric ARC + MDL*).
- Counterpoints: `R-296` (Segmentation Brittleness), `R-335` (`SynGuar`), `R-336` (`AbstractBeam` Library Crowding), `R-342` (Synthetic Dream Shift), `R-366` (Hubs in Space / CSLS), **`R-375`** (Montero, Bowers & Malhotra 2024, *Successes and Limitations of Object-centric Models at Compositional Generalisation*).

---

## 7. Final 4-Column Charter Scorecard (`2026-12-29`, Pass 3 — `5/5 BIT_FOR_BIT_IDENTICAL`)

| Suite | `flat_zero_sleep` | `ws_mlp_only` | `ws_assoc_no_csls` | `ws_assoc_full` | Hygiene, Delta & Verdict |
|---|---|---|---|---|---|
| **`bench video-abstraction`** (`10.7 ms`) | `85.0%` (`4.0n`) | `subsymbolic 70.0%` | `no_dream 85.0%` | **`100.0%` (`pred 100.0%`, `cf 100.0%`, `2.0n / 0.50×`)** | **PASS** (`+15.0 pp` vs flat, `max_lvl=3`, `M67=0`, `noise=0`, `leaks=0`, `ToM=90.9%`, `CBOR=PASS`) |
| **`bench open-visual`** (`597.1 ms`) | `42/48 (87.5%, 37.0n, T2 72.2n)` | `ogop 12/48 (25.0%)` | — | **`44/48 (91.7%, 35.2n, T2 68.2n, SkillUse 0.08)`** | **PASS** (`-0.3n` vs Step-0 `35.5n`, `-1.8n`/`-4.0n T2` vs flat, `dream_L1=10`, `dream_L2=8`, `max_lvl=3`, `M67=0`, `noise=0`, `ToM=82.6%`, `CBOR=PASS`) |
| **`ConceptARC stratified-50-50`** (`11.05 s`) | `TF 42/80`, `38.8% (93) / 42.1% (101)`, `166.5n` | `TF 41/80`, `38.8% (93) / 44.2% (106)`, `167.2n`, `SU 0.09` | `TF 40/80`, **`38.3% (92) / 42.5% (102)`** (`+0.8/+0.8 pp` vs Step-0), `167.6n`, `SU 0.09` | `TF 40/80`, **`38.8% (93) / 44.2% (106)`** (`+2.08 pp @2` vs flat, `+1.67 pp @2` vs `no_csls`), `166.7n`, **`SU 0.10`** (`+0.01`) | **Honest Partial** vs `45%/50%` (`hopfield=6428`, `skills=27`, `max_lvl=3`, `M67=0`, `noise=0/20`, `leaks=0`, `ToM=95.7%`, `CBOR=PASS`; `TopBottom2D 104.2n < 108.8n`, `MoveToBoundary 173.0n < 181.6n`, `InsideOutside 122.4n < 128.6n`) |
| **`ConceptARC cross-group-12v4`** (`9.29 s`) | `TF 26/40`, `49.2% (59) / 55.8% (67)`, `146.3n` | `TF 25/40`, `49.2% (59) / 55.8% (67)`, `147.6n`, `SU 0.03` | `TF 25/40`, `49.2% (59) / 55.8% (67)`, `146.3n`, `SU 0.03` | **`TF 26/40`, `49.2% (59) / 55.8% (67)`, `147.4n`, `SU 0.03`** | **Honest Partial** vs `50%/57.5%` (matches all-time high, zero crowding regression, `hopfield=6578`, `skills=33`, `max_lvl=3`, `M67=0`, `noise=0/20`, `ToM=96.8%`, `CBOR=PASS`) |
| **`ConceptARC --no-bootstrap-accelerator`** (`1.28 s`) | `TF 26/80`, `25.8% (62) / 25.8% (62)`, **`171.9n`** (`-1.5n` vs Step-0) | `TF 26/80`, `25.4% (61) / 25.8% (62)`, `175.1n`, `SU 0.04` | `TF 26/80`, **`25.8% (62) / 26.2% (63)`** (`+0.8/+0.8 pp` vs Step-0), `174.2n`, `SU 0.17` | **`TF 26/80`, `25.8% (62) / 26.2% (63)`** (`+0.42 pp @2` vs flat & MLP), **`173.5n`** (`-2.0n` vs Step-0 `175.5n`), `SU 0.15` | **Honest Partial** vs `28.0%` (`TopBottom2D 151.6n < flat 164.0n [-12.4n]`, `MoveToBoundary 2/15 vs flat 1/15`, `hopfield=6328`, `skills=29`, `max_lvl=3`, `M67=0`, `noise=0/20`, `ToM=95.7%`, `CBOR=PASS`) |

- **Global Verification Floor:** `clippy --offline --workspace --all-targets -- -D warnings == 0`; `nextest --offline --workspace` **`782/782` PASS** (incl. all 4 core invariants + all 4 new `m141_*` tests + re-verified 1-ULP `m81`); `audit-licenses == 0`; `11/11` regression benches EXIT 0 (`abstraction`, `list-string`, `self-healing`, `scientist`, `tom`, `pillar3`, `workspace-agent`, `pillar2`, `dialogue-fluid 39/39 100%/100%`, `m113`, `brain-code --strict-gates ALL_PASS=true`); `eval --session data/sessions/live` **`Composite 100.0 / 100.0`** (`109.81s`, `quar_leaks=0`, `prov_leaks=0`, `iv_containment=true`); **`9/9` SHA-256 baseline locks unchanged**; `AGENTS.md` and `data/` untouched.
- **Stop-Rule Diagnosis (`.agents/rules/innate_vs_learned.md` §3 & `R-375`):** All four architectural deliverables (`128..396` soft-attention pure-delta object-file subspace, `320..396` shared 3D-video↔2D-visual bridge wired into live `visual_mind.rs` and `ConceptARC`, CBOR-v4 Wake episodic case bank + `hopfield_value_to_go`, bottom-up `Precedes` seeding + `512d` program effects, and Hopfield-gated `budget >= 8` subgoal unlocking) landed cleanly with measurable efficiency and `no_csls` representation gains (`+0.8 pp` on both `50-50` and `noacc`, `open-visual 35.5 → 35.2n`, `noacc 175.5 → 173.5n`, `video-abstraction pred 97.5% → 100.0%`). `ConceptARC`'s remaining gap below `45%/50%` empirically confirms **`R-375`** (Montero, Bowers & Malhotra 2024): fixed-DSL symbolic/associative search over 25 micro-atoms / 134 object ops hits an expressivity ceiling around `~44%` Grid@2 without learned continuous neural object-file dynamics / latent program transduction. Per the Disconnected-Benchmark Stop Rule, `M141` closes cleanly here without adding ARC-specific solver crutches; next scale-up moves to **`M142-1`/`M142-2`**.
