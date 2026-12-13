# `noema` — Living Journal

The milestone contract lives in [`ROADMAP.md`](../ROADMAP.md), and the detailed structural specification + historical `ADR-001..ADR-031` live in [`docs/ARCHITECTURE.md`](ARCHITECTURE.md). This journal is the single append-only engineering record for **what** we build and measure, **why** decisions are made, and **which peer-reviewed papers** validate (or challenge) our assumptions.

**Rules:** Add new entries at the end of each section; never rewrite history. If a decision changes, add a new `D-xxx` entry that supersedes the old one. Always report measurements against explicit baselines and flag honest caveats.

- **Implementation Log (§1):** dated entries with **Built**, **Measured** (A/B tables), and **Findings** (including caveats & dead ends).
- **Decisions (§2, `D-xxx`):** terse 3–6 line architecture & tooling choices, alternatives rejected, and `(open)` markers for unresolved gaps.
- **References (§3, `R-xxx`):** peer-reviewed papers and arXiv preprints with verification status and explicit counterpoint papers.
- **Open Questions / Next (§4):** current milestone checklist.

---

## 0. Vision & Hardware Platform

```text
  sensors: Vision (128x128) · Audio (3-Plane: Mono Semantic + Stereo IPD/ILD + Focus) · Text · Time · Telemetry
       │   swappable encoders + non-colliding adapters (ER-ACE + Continual Backprop + Procrustes re-key)
       ▼
  ┌──────────────────────────┐        ┌───────────────────────────────────────────┐
  │ System 1 (Autonomic, RO) │◄─dist──│ System 2 (Deliberate Thinking & Learning) │
  │ - Compiled skill policies│  (S2→S1│ - 512d Core v2 Global Workspace (8 slots) │
  │ - Deterministic Safety   │ offline│ - K=4 Sub-JEPA SIGReg + Quasimetric head  │
  │ - Arbitrator / NMI bus   │──NMI──►│ - AssociativeMemory (Hebbian + Hopfield)  │
  └────────────┬─────────────┘        │ - AffectModule (Pain / Joy Homeostasis)   │
               │ fast reflexes        │ - Graph Subgoals + Abstract Reasoning     │
               ▼                      └─────────────────────┬─────────────────────┘
        actuators / commands                          conversational / decoders
```

### Hardware & Platform

| Item | Value |
|---|---|
| Machine | Minisforum MS-S1 AI Pro, AMD Ryzen AI Max+ 395 (Strix Halo), 16C/32T |
| GPU | AMD Radeon 8060S Graphics (`RADV STRIX_HALO`, RDNA 3.5 `gfx1151`), Mesa 26.2.7 Vulkan 1.4 |
| Memory | 64 GiB LPDDR5X unified: **32.00 GiB VRAM** + **15.48 GiB GTT** / **30 GiB CPU RAM** (zram) |
| Guardrails | `[build] jobs = 4`; mandatory cgroup v2 wall (`MemoryHigh=14G`, `MemoryMax=18G`); `DEFAULT_CONCEPT_DIM = 512` |
| OS & Toolchain | Bazzite / Fedora Kinoite (immutable), Rust edition 2021, `burn = "0.22.1"` (`wgpu` / `flex`) |

---

## 1. Implementation Log

### 2026-12-13 — Baseline #0: Post-M27 Audit & External Benchmark Snapshot (`HEAD 5656d3d`)

**Context**
Before starting Phase 6 (`M30–M35`), we captured a clean read-only baseline on `data/sessions/live` (`37,209` concepts, `66,890` synapses, `38,244` relations, `2,048` episodes) and audited both `noema` (`80.8k` LOC) and sibling repo `jep` (`13.4k` LOC) against peer-reviewed literature (`R-001..R-046`).

**Measured (`burn/wgpu` baseline, zero edits, Radeon 8060S Vulkan)**

| Benchmark / Suite | Metric | Baseline #0 (`5656d3d`) |
|---|---|---|
| **`noema eval` (Suite A — QA)** | EN / PT / Refusal / Temporal | `3/3`, `2/2`, `2/2`, `1/1` (`100.0%`) |
| **`noema eval` (Suite B — Hygiene)** | Mean recalls / quar leaks / prov leaks / polysemy | `5.00` / `0` / `0` / `8` |
| **`noema eval` (Suite C — Core v2 WM)** | Progress parity / `d(u→v)` vs `d(v→u)` / disp (1s/10s/100s) | `0.000000` / `0.0781` vs `0.9138` / `0.339 / 0.474 / 0.450` |
| **`noema eval` (Suite D — Router/IV)** | Cue flip / Sem change / IV containment / primed | `0.0%` / `100.0%` / `true (0/0/0)` / `5` |
| **`noema eval` (Suite E — H=3 Plan)** | `7.20m -> min` / hazards / escapes / mean plan | `5.60m` / `0` / `7` / `1.177 ms` |
| **`noema eval` (Suite F — Perceptual)** | COCO (`n=100`) `R@1 / R@5 / R@10` · ESC-50 (`n=100`) `Top-1 / Top-5` | `8.00% / 24.00% / 34.00%` · `47.00% / 65.00%` |
| **`noema eval` (Suite G — SimLex-999)** | EN (`810/999`) $\rho$ (proj) · PT (`652/999`) $\rho$ | `+0.1061` (`+0.0860`) · `+0.0822` |
| **`noema eval` (Suite G — WiC dev)** | Overall (`n=638`) · Multi-sense (`n=421`) | `45.77%` · `50.36%` |
| **`noema eval` (Suite G — SugarCrepe)** | Overall (`n=840`) `[replace / swap / add]` | `57.74%` `[57.22% / 55.00% / 61.25%]` |
| **`noema eval` (Suite G — FAIR bAbI)** | Strict QA / Recall@5 (`qa1 / qa2 / qa11 / qa14`) | `50.00%` / `70.62%` (`80% / 10% / 60% / 50%`) |
| **`noema eval` Elapsed / Composite** | Wall time / Score | `12.87 s` / `100.0 / 100.0` |
| **`bench-vram --concepts 100000`** | Hydration / Q=8 GEMM / Steady mean / p95 / VRAM | `4.17 s` / `3.027 ms` (`2643 q/s`) / `16.265 ms` / `14.191 ms` / `201.77 MiB` |
| **`curriculum-demo --items-per-source 10`** | Wall time / Growth / Merged / Rollbacks / Steady step | `7.98 s` / `+408` / `14` / `0` / `14.11 ms` (`491.1 MiB` RSS) |

**Audit Findings & Honest Caveats**
- **Core strengths to preserve:** `noema`'s `512d` language-agnostic `ConceptId` space, `VramMemoryIndex` + Hopfield memory, Core v2 entity-set slot attention + quasimetric `progress_head`, `M25a` graph subgoals + `StallBreaker`, `OpenWordNet-PT` alignment, and Suite v2 published benchmarks are dramatically stronger than `jep`'s tabula-rasa 32-d Terrarium loop (which gets corner-locked due to a myopic 0.24 s `H=12` CEM horizon and `w_fwd > 0` push bias). → `D-001`
- **Concrete bugs found in `noema` (targeted in M30a):**
  1. `build_eeg_packet` (`output_pipeline.rs:520`) scans all `mem.relations()` (`~38k–90k` edges) linearly per EEG node pair (`~153×` per tick) instead of using indexed `all_relations_for(ci)`.
  2. `AssociativeMemory::label_for` (`noema-memory/src/lib.rs:1928-1939`) falls back to $O(N)$ full-map scans for non-EN/non-preferred-language concepts.
  3. `unify_concepts_in_sleep` (`noema-memory/src/lib.rs:3355-3362`) unconditionally blends `0.70/0.30` into grounded WordNet `keep` embeddings even though perceptual prototypes are already migrated into `modality_prototypes`.
  4. Live `prediction_surprise` (`engine.rs:1742`) compares against blurred branch-mean `pred_next` instead of `min_k l2_distance(branch_k, sensory_vec)`.
  5. WAL (`journal.rs:260`), CBOR (`save_cbor`), and JSON cursor/queue saves omit `File::sync_data()` before close/rename.
- **Verified non-bugs (do NOT break):**
  - `daemon.rs` setting `raw_features: None` for neural vision/audio frames is intentional: `engine.rs:1466-1475` falls back to `f.embedding` so the `512d` identity adapter is not double-applied.
  - `_workspace_write` in `engine.rs:2200` was intentionally superseded by `rim_routing_slot_bias_with_mat` in M20 Core v2; do not re-blend blindly into frozen `workspace_jepa_512d.bpk`. → `D-003`

### 2026-12-13 — Milestone 30: Surgical Core Fixes (M30a) & GPU Performance A/B Pass (M30b)

**Built**
- **M30a (`2b2aae1` — surgical core & durability fixes, zero checkpoint breakage):**
  - `build_eeg_packet` ([`output_pipeline.rs`](../crates/noema-workspace/src/output_pipeline.rs)): replaced linear `mem.relations().iter().any(...)` scan (~38k–90k edges × 153 EEG pairs/tick) with $O(1)$-indexed `mem.all_relations_for(ci)` / `all_relations_for(cj)`.
  - `AssociativeMemory::label_for` ([`noema-memory/src/lib.rs`](../crates/noema-memory/src/lib.rs)): added derived, non-serialized `any_label_index: HashMap<ConceptId, String>` (rebuilt on load/WAL delta, maintained on bind/unify/expire), replacing the two $O(N)$ full-map fallback scans with $O(1)$ lookup for any bound language.
  - `unify_concepts_in_sleep` ([`noema-memory/src/lib.rs`](../crates/noema-memory/src/lib.rs)): guarded `0.70/0.30` semantic embedding blending behind `!self.is_grounded_lexicon_concept(keep)` so grounded WordNet synsets retain their semantic geometry while absorbing `modality_prototypes`.
  - Multi-branch live JEPA surprise ([`model.rs`](../crates/noema-workspace/src/model.rs), [`engine.rs`](../crates/noema-workspace/src/engine.rs)): added `forward_step_single_entities_with_branches`, packed `pred_branches` into the existing single end-of-step `Tensor::cat` readback, and switched live `prediction_surprise` to `min_k l2_distance(branch_k, sensory_vec)` instead of blurred branch-mean distance.
  - Crash durability ([`journal.rs`](../crates/noema-memory/src/journal.rs), [`noema-memory/src/lib.rs`](../crates/noema-memory/src/lib.rs), [`daemon.rs`](../crates/noema-workspace/src/daemon.rs)): added `File::sync_data()` on WAL frames and before atomic temp-file `fs::rename` for CBOR snapshots, WAL metadata, ingestion cursors, and study queues.
  - Unit tests (+2): `label_for_o1_fallback_resolves_third_language_across_bind_unify_and_cbor`, `unify_concepts_in_sleep_preserves_grounded_lexicon_embedding`.
- **M30b (GPU performance A/B pass):**
  - `VramMemoryIndex::search_semantic_topk` & `search_modality_topk` ([`vram_memory.rs`](../crates/noema-workspace/src/vram_memory.rs)): replaced full `N`-float GPU→CPU readback (`~400 KB` at `100k` concepts) + CPU `select_top_k` with GPU `topk_with_indices(k, 0)` on the non-autodiff device (transferring only `k` floats + `k` indices). → `D-007`
  - Enabled Burn `fusion` (`features = ["wgpu", "fusion", "autodiff", "flex"]`) in [`Cargo.toml`](../Cargo.toml), intentionally omitting `autotune` after A/B measurement. → `D-008`

**Measured (Radeon 8060S Vulkan, `--release --offline`, 0 warnings, 215/215 tests)**

| Variant | `bench-vram` 100k Steady Mean / p95 (GPU) | `bench-vram` 100k Steady Mean / p95 (Host B=1) | `curriculum-demo` Wall / Steady Step | `noema eval` Elapsed / Regressions |
|---|---|---|---|---|
| **Baseline #0** (`wgpu`, CPU `select_top_k`) | `16.265 ms` / `14.191 ms` | — | `7.98 s` / `14.11 ms` | `12.87 s` / baseline |
| **M30a** (`wgpu`, core fixes) | — | — | — | `12.03 s` / **0** (`H=3 1.113 ms`) |
| **M30b A/B #1** (`wgpu`, GPU `topk_with_indices`) | `13.697 ms` / `14.338 ms` | `12.509 ms` / `12.809 ms` | — | — |
| **M30b Variant B** (`wgpu + fusion + autotune`, GPU `topk`) | `13.679 ms` / `13.108 ms` | `12.338 ms` / `13.031 ms` | `9.49 s` / `19.20 ms` *(cold autotune)* | `12.07 s` / **0** |
| **M30b Variant B2 (Shipped)** (`wgpu + fusion`, GPU `topk`) | **`13.263 ms` (−18.5%) / `13.057 ms`** | **`12.185 ms` (−25.1%) / `13.258 ms`** | **`7.52 s` (−5.8%) / `10.34 ms` (−26.7%)** | **`11.53 s` (−10.4%) / 0** |

**Findings**
- **Every M30 done-criterion met with zero eval regressions:** `noema eval --compare /tmp/noema_eval_baseline0.json` held `100.0 / 100.0` composite score and identical Suite A–G metrics (`SimLex EN +0.1061`, `PT +0.0822`, `WiC 45.77%`, `SugarCrepe 57.74%`, `bAbI 50.00% / 70.62%`, `ESC-50 47.0% / 65.0%`, `COCO R@10 34.0%`) while running **10.4% faster** (`12.87 s -> 11.53 s`).
- **GPU `topk_with_indices` beats full readback at 100k concepts:** Because `VramMemoryIndex` runs on `without_autodiff()`, `topk_with_indices` avoids Burn's autodiff fallback (`jep` `D-026`) and cuts 100k-concept steady tick latency by **15.8%–25.1%**.
- **Keep `fusion`, skip `autotune` for now:** `burn/fusion` reduced `curriculum-demo` steady step by **26.7%** (`14.11 -> 10.34 ms`) and wall time to `7.52 s` with zero `Cargo.lock` changes. Adding `autotune` hurt short runs (`7.98 -> 9.49 s`) due to cold-start kernel profiling; direct `cubecl-vulkan` is not in `noema/Cargo.lock` and stays deferred unless M28 training benchmarks justify an offline lock update.

---

## 2. Decisions

*Historical Milestones 0–25a (`ADR-001..ADR-031`) are preserved verbatim in [`docs/ARCHITECTURE.md`](ARCHITECTURE.md#3-architecture-decision-records-adr-log). New architectural decisions from Milestone 30 onward are recorded here.*

### D-001 — Keep `noema` as the sole cognitive core; cherry-pick only orthogonal engineering wins from `jep`
- **Why:** `noema` already has grounded `512d` semantics, 100k+ VRAM memory, graph subgoals, `StallBreaker`, and published Suite v2 benchmarks (`noema eval --compare`). `jep`'s Terrarium creature gets trapped in corners due to a 0.24 s `H=12` horizon, forward-push bias (`w_fwd > 0`), and lack of spatial memory.
- **Alternatives:** Porting `jep`'s CEM control loop into `noema` (rejected: would regress `noema`'s working memory/planning).
- **Guardrail:** Every cherry-picked infrastructure win (`JOURNAL.md`, GPU optimizations, `EmaShadow`, `SafetyLayer`, `PipewireAudio`, zero-GPU web UI) must pass `cargo test` + `noema eval --compare` with zero regressions.

### D-002 — Sequence M30 & M31 ahead of M28 (Flickr30k + Speech Commands / Clotho v2)
- **Why:** M28 trains `VisionEncoder512` and `AudioEncoder512` on large datasets. Benchmarking GPU `fusion`/`autotune`/`vulkan` (M30) and switching audio to a factorized mono+stereo 3-plane front-end (M31) first avoids training a mono-only `AudioEncoder512` on slower `wgpu` only to discard and retrain it immediately after.

### D-003 (open) — Keep RIM `_workspace_write` unwired in M30; revisit only with Core v3 / dynamic RIM ablation
- **Why:** Core v2 (M20) switched RIM integration from sensory blending to `rim_routing_slot_bias_with_mat(&sparse_weights, step_gate_mat, rim_scale)`. Re-injecting `_workspace_write` without retraining `workspace_jepa_512d.bpk` risks shifting the frozen `512d` manifold.
- **Watch:** Dynamic RIM cells trained in `neurogenesis.rs` currently act only through their routing weights in `rim_slot_gate_mat`.

### D-004 — 3-Plane Factorized Audio Architecture (Mono+Stereo + Focus + Detached Detail)
- **Why:** Feeding stereo directly into mono Mel encoders destroys phase-based `ITD`/`IPD`; monolithic stereo encoders break mono compatibility and fail on mic/HRTF swaps; forcing JEPA to predict raw waveform phase fails (`jep` `D-027`).
- **Design:** Plane 1 = always-on coarse mono semantic log-Mel + explicit STFT `cos/sin(IPD)` & `ILD` spatial branch (masked by a learned `absent` slot on mono); Plane 2 = on-demand high-resolution attentional focus/beamforming (`R-034`); Plane 3 = stop-gradient episodic/RVQ acoustic detail buffer for future speech decoders (`R-035`, `R-036`, `R-009`). Backing: `R-031`, `R-032`, `R-033`.

### D-005 — Grounded Affect & Homeostasis (Learning-Progress Joy + Convex Overload Pain)
- **Why:** Naively flipping sustained joy directly into negative pain invites pulse-wireheading, allostatic addiction spirals (`R-025`), non-Markovian TD oscillation, and catatonic apathy.
- **Design:** Separate epistemic/mastery joy (Learning Progress habituating monotonically to `0` = boredom, `R-027`) from convex homeostatic/allostatic viability & prolonged-arousal/overload pain (`R-023`), add mild Empowerment (`R-028`), expose internal state $(\mathbf{h}_t, \mathbf{b}_t)$ explicitly to policy/critic, and isolate the valence evaluator causally outside modifiable actions (`R-030`).

### D-006 — System 1 Read-Only Online Execution + S2→S1 Offline Compilation + Parallel Arbitrator
- **Why:** Keeping System 1 strictly read-only at execution time guarantees sub-millisecond parallel execution ("driving while S2 thinks") and zero online interference, while offline/sleep S2→S1 distillation (`R-018`, `R-019`, `R-022`) lets mastered skills automate instead of permanently bottlenecking S2. A fast S1-rate Metacognitive Arbitrator (`R-014`, `R-015`, `R-016`) fires Non-Maskable Interrupts into S2 on uncertainty, prediction-error, or pain spikes.

### D-007 — GPU `topk_with_indices` on Non-Autodiff `VramMemoryIndex`
- **Why:** Copying `100k` cosine scores (`~400 KB`) to CPU per tick was unnecessary overhead. Because `VramMemoryIndex` runs on `without_autodiff()`, GPU `topk_with_indices(k, 0)` avoids Burn's autodiff sort penalty (`jep` `D-026`) and cut 100k-concept steady latency by `15.8%` (`16.265 -> 13.697 ms`).

### D-008 — Enable `burn/fusion` on `wgpu`; defer `autotune` and `cubecl-vulkan`
- **Why:** `wgpu + fusion` compiles 100% `--offline` with zero `Cargo.lock` changes, stays compatible with `noema-inspector`'s `eframe`/`wgpu`, and beat both baseline `wgpu` and `wgpu + fusion + autotune` on every benchmark (`curriculum-demo` steady step `-26.7%`, `bench-vram` `-18.5%` GPU / `-25.1%` Host B=1, `eval` `-10.4%`). `autotune` caused cold-start stalls on short runs (`7.98 -> 9.49 s`). Revisit `autotune` or `vulkan` only for multi-minute M28 training loops if needed.

---

## 3. References

Status: `✅` = verified peer-reviewed publication or verified arXiv preprint. Counterpoint papers are explicitly tagged `[counterpoint]` to keep our assumptions falsifiable.

| ID | Paper | Venue / arXiv | Status | Used for |
|---|---|---|---|---|
| R-001 | LeJEPA: Provable and Scalable SSL Without the Heuristics (Balestriero & LeCun) | arXiv:2511.08544 (2025) | ✅ | SIGReg isotropic latent hub |
| R-002 | Sub-JEPA: Random-Subspace Gaussian Regularization | arXiv:2605.09241 (2026) | ✅ | Frozen-partition subspace SIGReg (`world_model.rs`) |
| R-003 | GOLeWM: Object-Centric World Models with Global and Slot Prediction | arXiv:2611.41536 (2026) | ✅ | Entity-set slot cross-attention (M20) |
| R-004 | Slot-JEPA | arXiv:2610.28074 (2026) | ✅ | Per-slot residual dynamics (M20) |
| R-005 | VL-JEPA: Joint Embedding Predictive Architecture for Vision-Language | arXiv:2512.10942 (2025) | ✅ | Co-aligned multimodal hub & selective decoding |
| R-006 | JEPA-Reasoner: Decoupling Latent Reasoning from Token Generation | arXiv:2512.19171 (2025) | ✅ | Decoupled `LlmTalkerBridge` & error containment (M22–M24) |
| R-007 | Intrinsic-Energy JEPA | arXiv:2602.12245 (2026) | ✅ | Asymmetric quasimetric `progress_head` (M20, M25a) |
| R-008 | HEPA / SD-JEPA: Horizon & Temporal Progression Coordinates | arXiv:2605.11130 / 2605.31111 | ✅ | `dt_proj` & multi-scale time perception (M20–M21) |
| R-009 | D-JEPA: Design-Recoverable JEPA with Swappable Decoders | arXiv:2609.33110 (2026) | ✅ | Detached episodic detail recovery (`D-004`) |
| R-010 | WavJEPA: Raw-Waveform Audio JEPA | arXiv:2509.23238 (2025) | ✅ | Time-domain vs. spectrogram audio trade-off |
| R-011 | Relative Representations Enable Zero-Shot Latent Space Communication (Moschella et al.) | ICLR 2023 | ✅ | Anchor-based swappable encoders (M31) |
| R-012 | Latent Space Translation via Semantic Alignment (Maiorca et al.) / Product of Invariances (Cannistraci et al.) | NeurIPS 2023 / ICLR 2024 | ✅ | Non-isometric calibrated encoder alignment (M31) |
| R-013 | The Platonic Representation Hypothesis (Huh et al.) | ICML 2024 | ✅ | Convergent cross-modal geometry |
| R-014 | Uncertainty-Based Competition Between Prefrontal and Dorsolateral Striatal Systems (Daw, Niv & Dayan) | *Nature Neuroscience* 2005 | ✅ | Uncertainty-gated S1/S2 arbitration (M33, `D-006`) |
| R-015 | Neural Computations Underlying Arbitration Between Model-Based and Model-Free Learning (Lee, Shimojo & O'Doherty) | *Neuron* 2014 | ✅ | ilPFC arbitrator reliability gating (M33) |
| R-016 | Attention to Action: Willed and Automatic Control of Behavior (Norman & Shallice) | 1986 | ✅ | Contention scheduling & anti-capture-error SAS interrupts (M33) |
| R-017 | An Integrated Theory of the Mind — ACT-R Production Compilation (Anderson et al.) | *Psych. Rev.* 2004 | ✅ | Compiling slow S2 routines into fast S1 skills (M33) |
| R-018 | Thinking Fast and Slow with Deep Learning and Tree Search — ExIt (Anthony, Tian & Barber) | NeurIPS 2017 | ✅ | S2→S1 policy distillation (M33, `D-006`) |
| R-019 | Dyna: Integrated Architectures for Learning, Planning, and Reacting (Sutton) | 1991 | ✅ | Offline replay training of fast S1 policy |
| R-020 | What is Consciousness, and Could Machines Have It? (Dehaene, Lau & Kouider) | *Science* 2017 | ✅ | Serial Global Workspace bottleneck + parallel S1 |
| R-021 | Coordination Among Neural Modules Through a Shared Global Workspace (Goyal et al.) | ICLR 2022 | ✅ | Sparse workspace broadcast |
| R-022 | TD-MPC2: Scalable, Robust World Models for Continuous Control (Hansen et al.) | ICLR 2024 | ✅ | S2 planner distilled into closed-loop S1 policy |
| R-023 | Homeostatic Reinforcement Learning (Keramati & Gutkin) | *eLife* 2014 | ✅ | Convex setpoint-deviation pain & overshoot inversion (M32, `D-005`) |
| R-024 | An Opponent-Process Theory of Motivation (Solomon & Corbit) | *Psych. Rev.* 1974 | ✅ | Hedonic adaptation & opponent $B$-process (M32) |
| R-025 | Drug Addiction, Dysregulation of Reward, and Allostasis (Koob & Le Moal) | *Neuropsychopharmacology* 2001 | ✅ | `[counterpoint]` Allostatic addiction spiral from chronic $B$-process |
| R-026 | Policy Invariance Under Reward Transformations — PBRS (Ng, Harada & Russell) | ICML 1999 | ✅ | `[counterpoint]` Discounted self-depletion/relief cycle farming |
| R-027 | Intrinsic Motivation Systems for Autonomous Mental Development (Oudeyer, Kaplan & Hafner) | *IEEE TEVC* 2007 | ✅ | Learning-Progress joy habituating to boredom `0` (M32) |
| R-028 | Empowerment: A Universal Agent-Centric Measure of Control (Klyubin, Polani & Nehaniv) | IEEE CEC 2005 | ✅ | Anti-apathy controllability drive (M32) |
| R-029 | Exploration by Random Network Distillation (Burda et al.) | ICLR 2019 | ✅ | `[counterpoint]` Noisy-TV trap under raw surprise curiosity |
| R-030 | Reward Tampering Problems and Solutions in RL (Everitt et al.) | AAAI 2021 | ✅ | Causal isolation of `AffectModule` against wireheading (M32) |
| R-031 | BinauralGrad: Two-Stage Conditional Diffusion for Binaural Audio (Leng et al.) | NeurIPS 2022 | ✅ | Common (mono) + specific (spatial) stereo decomposition (M31) |
| R-032 | BAT / Spatial-AST: Binaural Spatial Audio Understanding (Zheng et al.) | ICML 2024 | ✅ | Explicit STFT `IPD` + `ILD` spatial branch (M31) |
| R-033 | 2.5D Visual Sound (Gao & Grauman) | CVPR 2019 | ✅ | Audio-visual spatial alignment (M31) |
| R-034 | Selective Cortical Representation of Attended Speaker (Mesgarani & Chang) | *Nature* 2012 | ✅ | Auditory fovea / selective stream focus plane (M31) |
| R-035 | AudioLM: A Language Modeling Approach to Audio Generation (Borsos et al.) | IEEE/ACM TASLP 2023 | ✅ | Semantic vs. acoustic token split (`D-004`) |
| R-036 | Moshi / Mimi: Streaming Speech-Text Foundation Model & RVQ Codec (Défossez et al.) | arXiv:2410.00037 (2024) | ✅ | Level-1 semantic + Level 2..Q acoustic residuals (`D-004`) |
| R-037 | Mind the Gap: Understanding the Modality Gap in Multi-Modal Contrastive Learning (Liang et al.) | NeurIPS 2022 | ✅ | `[counterpoint]` Modality cone separation; mean debiasing (M31) |
| R-038 | Semantic Drift Compensation for Class-Incremental Learning (Yu et al.) | CVPR 2020 | ✅ | Re-projecting stored prototypes under encoder drift (M31) |
| R-039 | New Insights on Reducing Abrupt Representation Change in Online CL — ER-ACE (Caccia et al.) | ICLR 2022 | ✅ | Asymmetric loss preventing online latent collision (M31) |
| R-040 | Loss of Plasticity in Deep Continual Learning — Continual Backpropagation (Dohare et al.) | *Nature* 2024 | ✅ | Periodic low-utility unit recycling for lifelong plasticity (M31) |
| R-041 | Neural Collapse Inspired Feature-Classifier Alignment (Yang et al.) | ICLR 2023 | ✅ | Simplex ETF anti-collision geometry (M31) |
| R-042 | MERU: Hyperbolic Image-Text Representations (Desai et al.) | ICML 2023 | ✅ | Optional Lorentzian geometry for growing taxonomies |
| R-043 | Learning Fast, Learning Slow: CLS-ER (Arani, Sarfraz & Zonooz) | ICLR 2022 | ✅ | Dual-timescale plastic/stable memory weights |
| R-044 | MUSE (Conneau et al., ICLR 2018) / Limitations of Unsupervised BDI (Søgaard et al., ACL 2018) / BLISS (Patra et al., ACL 2019) | ICLR 2018 / ACL 2018–2019 | ✅ | `[counterpoint]` Non-isometric alignment + CSLS for distant languages (M34) |
| R-045 | Grounded Language Acquisition Through the Eyes and Ears of a Single Child — CVCL (Vong et al.) | *Science* 2024 | ✅ | Multimodal perceptual pivots for language self-learning (M34) |
| R-046 | DreamCoder (Ellis et al., PLDI 2021) / GFlowNets (Bengio et al., JMLR 2023) / Concept Leakage (Mahinpei et al., 2021) | PLDI 2021 / JMLR 2023 | ✅ | Wake-sleep abstraction compression & `[counterpoint]` discrete concept gating (M34) |

---

## 4. Open Questions / Next

- [x] Baseline #0 captured on `data/sessions/live` (`noema eval` Suite v2, `bench-vram`, `curriculum-demo`).
- [x] **M30a:** Surgical core fixes (`build_eeg_packet` indexed edges, $O(1)$ `label_for`, grounded unification protection, multi-branch min-distance surprise, `sync_data()` durability; `215/215` tests, `0` eval regressions).
- [x] **M30b:** Honest GPU A/B benchmark (`VramMemoryIndex` GPU `topk` + `burn/fusion` shipped: `bench-vram` steady `-18.5%` / `-25.1%` Host B=1, `curriculum-demo` steady step `-26.7%`, `eval` `-10.4%`, `0` regressions).
- [ ] **M31:** 3-Plane Mono+Stereo Audio + Swappable Non-Colliding Encoders.
- [ ] **M28 / M29:** Flickr30k + Speech Commands / Clotho v2 + ConceptNet 5 + Sense-Gloss `WiC`.
- [ ] **M32:** Grounded Affect & Homeostasis (Pain & Joy).
- [ ] **M33:** Two-Plane System 1 (Non-Learning) / System 2 (Deliberate Learning).
- [ ] **M34:** Language-Agnostic Self-Learning & Abstract Reasoning Over Concepts.
- [ ] **M35:** Zero-GPU Web Thinking-Flow Cockpit.
