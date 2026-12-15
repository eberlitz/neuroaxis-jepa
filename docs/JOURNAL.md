# `noema` — Living Journal (Active: Phase 12+)

> **Append-only active engineering & research log.**
> - **Phases 0–11 Archive (`Baseline #0`–`M61`, `D-001`–`D-055`):** [`docs/archive/JOURNAL_PHASES_0_11.md`](archive/JOURNAL_PHASES_0_11.md)
> - **Verified Paper Registry (`R-001`–`R-131`):** [`docs/REFERENCES.md`](REFERENCES.md)
> - **Living Architecture:** [`docs/ARCHITECTURE.md`](ARCHITECTURE.md) · **Active Roadmap:** [`ROADMAP.md`](../ROADMAP.md)
> - **Token-Hygiene Rule:** Keep this file scoped to the active phase; roll completed phases into `docs/archive/` on phase completion.

---

## Active Decisions & Measurements (`D-056+`)

### D-056 — Milestone 62: Theory of Mind, Multi-Agent Belief Attribution, Epistemic Vigilance & Metacognitive `SelfModel`
- **What Changed (Pure-Rust, Zero External LLM, Zero `.bpk` Writes, 100% CBOR v4 Backwards-Compatible):**
  1. **`crates/noema-core/src/epistemic.rs`:** Added `SubjectiveOpinion` (`R-119`, Jøsang 2016: `(belief, disbelief, uncertainty, base_rate)` with trust discounting, cumulative fusion incl. dogmatic limit, and exponential staleness decay), `BeliefScope` (`World` / `Agent(ConceptId)` / `NestedAgent { holder, about }`), `AgentTrustProfile` (`R-119`, Sperber 2010 asymmetric `1.5×` refutation vigilance), and `SelfModel` (`R-120`, Fleming & Daw 2017, Maniscalco & Lau 2012, Graziano: live sensor/decoder capability registry, staleness policy, Mann-Whitney U `Type-2 AUROC` + 10-bin `ECE` + Brier calibration monitor, and `KnowDoAbstain` decision gate).
  2. **`crates/noema-memory/src/tom.rs` & `lib.rs`:** Added language-agnostic `EpistemicWorldState` (`R-114` SymbolicToM + `R-118` DEL observability rules for enter/exit/co-presence/transparency/private peeks/testimony/ground-truth verification + `R-119` trust-discounted fusion & conflict abstention), `SimToM` (`R-115`) `filter_episodes_for_agent`, and `#[serde(default)]` `EpistemicWorldSnapshot` persistence inside `AssociativeMemorySnapshot` (verified clean CBOR v4 load of `data/sessions/live/memory.cbor`).
  3. **`crates/noema-workspace/src/tom.rs`, `tom_bench.rs`, `engine.rs`, & `noema-cli`:** Added language-agnostic epistemic utterance ingestor (`EN`/`PT`), ToM & `SelfModel` Q&A responder, non-verbal embodied `BToM` 2D trajectory inverse planner (`R-116`/`R-117`), `CognitiveEngine::self_model` (snapshotted/restored cleanly in `EngineEvalSnapshot`), and 6-probe adversarial `noema-cli tom-bench [--disable-tom] [--compare]`.
- **Verified Measure-First A/B Results (`tom-bench --compare /tmp/noema_m62_baseline.json`, `0.003 s` for `500` adversarial items):**
  - **Probe 1 (`ToMi` 1st/2nd-order + reality/memory, `n=120`):** `25.0% -> 100.0% (+75.0 pp)` (`1st=100%`, `2nd=100%`, `reality=100%`, `memory=100%`).
  - **Probe 2 (`Ullman` `R-121` trivial alterations, `n=80`):** `75.0% -> 100.0% (+25.0 pp)` (`trans=100%`, `copres=100%`, `told=100%`, `opaque_fb=100%`).
  - **Probe 3 (`ExploreToM`/`FANToM` `R-122` 3–4 agent partial-obs + private peeks, `n=80`):** `25.0% -> 100.0% (+75.0 pp)`.
  - **Probe 4 (Epistemic Vigilance & Source Trust, `n=80`):** `25.0% -> 100.0% (+75.0 pp)` (`dual=100%`, `abstain=100%`, `trust=100%`, `dict_prot=100%`).
  - **Probe 5 (Non-Verbal Embodied `BToM`, `n=60`):** `50.0% -> 100.0% (+50.0 pp)`.
  - **Probe 6 (`SelfModel` Metacognition, `n=80`):** `offline_honesty 62.5% -> 100.0% (+37.5 pp)`, `stale_abstain 50.0% -> 100.0% (+50.0 pp)`, **`Type-2 AUROC 0.500 -> 0.872 (+0.372)`**, **`10-bin ECE 0.213 -> 0.058 (-0.155)`**.
  - **Overall M62 ToM Score:** **`42.7% -> 100.0% (+57.3 pp)`**.
- **Full Regression Gate:** `0` Clippy warnings (default + `--features mujoco`); **`405/405` default + `411/411` `--features mujoco` workspace tests PASS** (`+9` new M62 unit tests); `eval --session data/sessions/live --compare /tmp/noema_eval_baseline0.json` **`Composite 100.0 / 100.0`**, `Ripple-Revision 100%`, `bAbI Core-4 100%`, `COCO R@10 47.00%`, `SugarCrepe 61.22%`, `0` regressions; `0` `.bpk` checkpoints modified.

### D-057 — Milestone 63: Active Causal Experimentation ("Scientist Mode") & Utility-Pruned Procedural Skill Library
- **What Changed (Pure-Rust, Zero External LLM, Zero `.bpk` Writes, 100% CBOR v4 Backwards-Compatible):**
  1. **`crates/noema-core/src/scientist.rs`:** Added `CausalHypothesis` (`Forward`/`Reverse`/`Confounded`/`Independent`), `CausalPosterior` (observational Markov-equivalence likelihoods + exact Shannon entropy), `InterventionAction` + exact Bayesian `expected_information_gain` / `select_best_intervention` (`ABCI` `R-125`, `Hauser-Bühlmann` `R-124`, `ACDB` `R-127`, gated by `safe`, `manipulable`, and `SelfModel` capability liveness), and `ProceduralSkillLibrary` (`Konidaris 2018` `R-128`, `DreamCoder`/`LILO` `R-046`/`R-129`, `Minton 1990` `R-130` scale-invariant utility pruning, `Harb 2018` `R-131` deliberation cost $\eta = 0.45$).
  2. **`crates/noema-memory/src/lib.rs`:** Added `#[serde(default)]` `procedural_skills: ProceduralSkillLibrary` persistence to `AssociativeMemory` & `AssociativeMemorySnapshot` (verified CBOR v4 roundtrip + clean load of `data/sessions/live/memory.cbor`).
  3. **`crates/noema-workspace/src/scientist.rs`, `scientist_bench.rs`, `engine.rs`, & `noema-cli`:** Added stochastic SCM sandbox `CausalLabEnv`, `run_active_causal_experiment` (EIG-optimal safe `do()` loop committing verified `Causes` edges & retracting spurious confounded edges via AGM revision without harming `Dictionary` facts), deliberation-cost-aware hierarchical planner `plan_symbolic_task`, `CognitiveEngine` skill accessors, and 4-probe `noema-cli scientist-bench [--disable-scientist] [--compare]`.
- **Verified Measure-First A/B Results (`scientist-bench --compare /tmp/noema_m63_baseline.json`, `0.049 s`):**
  - **Probe 1 (Causal Disambiguation, `n=80`):** `50.0% -> 95.0% (+45.0 pp)` (`fwd=95%`, `rev=100%`, `conf=85%`, `indep=100%`).
  - **Probe 2 (EIG Budget, Safety & AGM Retraction, `n=60`):** `eig_steps = 11.70 vs rand = 14.37` (`-2.67` steps), `safety = 100.0%`, `agm_retract = 98.3%`, `dict_prot = 100.0%`.
  - **Probe 3 (Unseen Compositional Skill Transfer, `n=80`):** `solve = 0.0% -> 100.0% (+100.0 pp)`, `mean_nodes = 4.0` (**`20.25×` node speedup**), `delib_savings = 20.7%`.
  - **Probe 4 (`Minton 1990` Utility-Problem Pruning, `n=60`):** `junk_pruned = 100.0%` (`50/50`), **`match_speedup = 12.90×`**, **`post_prune_solve = 100.0%`**.
  - **Overall M63 Scientist Score:** **`33.3% -> 98.6% (+65.3 pp)`**.
- **Full Regression Gate:** `0` Clippy warnings (default + `--features mujoco`); **`410/410` default + `416/416` `--features mujoco` workspace tests PASS** (`+5` new M63 unit tests); `eval --session data/sessions/live --compare /tmp/noema_eval_baseline0.json` **`Composite 100.0 / 100.0`**, `0` regressions, `0` `.bpk` writes.

---

## Open Questions / Next

> Completed Phases 0–11 (`M0`–`M61` + `M60b` + Research Audits) are archived in [`docs/archive/JOURNAL_PHASES_0_11.md`](archive/JOURNAL_PHASES_0_11.md).

- [x] **M62 (Measure-First — Theory of Mind & Self-Model, `R-097`, `R-114`–`R-122`, `D-056`):** `SubjectiveOpinion` + `BeliefScope` (`World`/`Agent`/`NestedAgent`) + `AgentTrustProfile` + `SelfModel` (`noema-core`), CBOR-compatible `EpistemicWorldState` (`SymbolicToM`/`DEL`/`SimToM`, `noema-memory`), ToM Q&A + non-verbal `BToM` + `tom-bench` (`noema-workspace`/`noema-cli`): **`tom-bench --compare` `42.7% -> 100.0% (+57.3 pp)`** in `0.003 s` (`ToMi 25% -> 100%`, `Ullman 75% -> 100%`, `ExploreToM 25% -> 100%`, `Epistemic Vigilance 25% -> 100%`, `Non-Verbal BToM 50% -> 100%`, `SelfModel offline 62.5% -> 100%`, `stale 50% -> 100%`, **`Type-2 AUROC 0.500 -> 0.872`**, **`ECE 0.213 -> 0.058`**); `405/405` default + `411/411` `--features mujoco` tests PASS, `0` Clippy warnings, `Composite 100.0` (`0` regressions, `0` `.bpk` writes).
- [x] **M63 (Measure-First — Active Causal Experimentation & Procedural Skill Library, `R-046`, `R-098`, `R-123`–`R-131`, `D-057`):** EIG-optimal safe `do()` `CausalScientist` + AGM retraction (`ABCI`/`Hauser-Bühlmann`/`ACDB`) & CBOR-persisted `ProceduralSkillLibrary` (`Konidaris`/`DreamCoder`/`Minton` utility pruning/`Harb` deliberation cost $\eta$): **`scientist-bench --compare` `33.3% -> 98.6% (+65.3 pp)`** in `0.049 s` (`causal_disambig 50% -> 95%`, `eig 11.70 vs rand 14.37`, `safety 100%`, `agm_retract 98.3%`, `skill_transfer 0% -> 100%` at **`20.25×` node speedup** & `20.7%` delib savings, `Minton junk_pruned 100%` / **`12.90×` match speedup** / `100%` post-prune solve); `410/410` default + `416/416` `--features mujoco` tests PASS, `0` Clippy warnings, `Composite 100.0` (`0` regressions, `0` `.bpk` writes).
- [ ] **M64 (Measure-First — Conversational `TextVocoder`, Continuous Speech I/O, Natural Neural Voice & Live Camera, `R-099`):** Multi-turn EN/PT dialogue fluency polish, open-vocab streaming speech comprehension, `~10M` Flow-Matching voice vocoder (Klatt failover), and live `--cam` feed in `noema ui`.
- [ ] **M65 (Measure-First — Unsupervised Real-World L3 Immersion & Full Legacy Table Retirement, `R-045`):** Autonomous immersion in a real 3rd language (Spanish/German) with zero handcrafted rules, retiring the final `25%` (`1/4`) of legacy EN/PT surface tables with zero EN/PT forgetting.
- [ ] **M66 (Measure-First — Detached Visual & Video "Imagination Renderer", `R-009`, `R-099`):** `~10–15M` Conditional Flow-Matching pixel/video decoder (`512d` slots → `64×64`/`128×128` RGB, strictly detached from `JEPA-2` autodiff) trained on `ROCm BF16 NorMuon` and streamed into `noema ui` / `noema-inspector`.
