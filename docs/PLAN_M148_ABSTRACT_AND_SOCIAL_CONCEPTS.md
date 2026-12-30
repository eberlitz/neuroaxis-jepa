# Milestone `M148` — Zero-Clue Abstract Concepts & Counterfactual-Verified Social `ConceptProgram`s

> **Status (`2026-12-30`, Completed — `D-181` + `D-182`, Phase A, Track 3, `100%` Pure-Rust CPU / `$0` GPU):** Zero-clue distributional induction of `SemanticCategory::Abstract` with concrete-superordinate veto (`R-385`), zero-retrocompatibility unification of three duplicate abstraction stores into one canonical `ConceptProgramLibrary` gated by counterfactual twin-episode `Stitch` admission (`R-386`), and held-out multilingual `bench social-abstract` — all pre-registered gates passed (`812/812` nextest, `eval Composite 100.0/100.0`).
>
> **Dependencies:** None (runs in parallel with `M142-2d`, `M143`, and `M145`). Feeds `M76c`.

---

## 1. File Scope

- `crates/neuroaxis-workspace/src/frame_learner.rs`
- `crates/neuroaxis-core/src/concept_program.rs`
- `crates/neuroaxis-core/src/scientist.rs`
- `crates/neuroaxis-core/src/epistemic.rs`
- `crates/neuroaxis-memory/src/lib.rs`
- `crates/neuroaxis-memory/src/tom.rs`
- `crates/neuroaxis-workspace/src/reasoning.rs`
- New benchmark: `bench social-abstract` (`crates/neuroaxis-cli/src/bench.rs`)

---

## 2. Hardened Specification (`M148-1` & `M148-2`)

### `M148-1` — Context-Only Distributional Abstract Induction + Superordinate Veto (`R-385`)
- **Counterpoint Addressed (`R-385`, Bolognesi et al., 2020):** Distributional variance + missing single-image prototype conflates **concrete superordinates** (*vehicle, animal, tool*) with **abstract concepts** (*justice, causality, trust*).
- **5-Target `SyntacticFrameLearner`:** Expand `SyntacticFrameLearner::TARGET_CATEGORIES` to **5 targets** by adding **`SemanticCategory::Abstract`**.
- **Dual Classification Criterion:**
  1. Positive propositional/causal/epistemic complement frames (*believes / that-clause, causes, prevents, requires, lacks*) **+** negative physical-affordance contrast.
  2. **Mandatory `Hyponym`-Concreteness Superordinate Veto:** Any concept whose `Hyponym` children hold perceptual prototypes is classified as a concrete superordinate, **never** `SemanticCategory::Abstract`.
- **Morphology-Free & Affect-Isolated:** Works on short (`<= 5`-char) and suffixless L3 words (*"trust", "truth", "law", "grief", "paz", "dor", "Sinn", "Recht"*) with **zero hardcoded social/abstract word lists** and **`0` `AffectModule` reads** (Invariant 4).

### `M148-2` — Unified `ConceptProgramLibrary` & Counterfactual-Gated `EpistemicProgramHost` (`R-386`)
- **Zero-Retrocompatibility Store Unification (Invariant 6):** Delete triplicate stores by folding:
  1. `ProceduralSkillLibrary`
  2. `Vec<RelationalAbstraction>`
  3. Closed 4-variant `enum EpistemicMotifKind`
  into **one canonical `ConceptProgramLibrary`**.
- **`EpistemicProgramHost`:** Expose `BeliefScope`, `SubjectiveOpinion`, `Testimony` provenance, `M80` heard-prosody arousal shifts, `SelfModel` gaps, and `Causal`/`Intent` edges to `Stitch`-MDL compression.
- **Counterfactual Twin-Episode Admission Gate (`R-386`, Shapira et al. `arXiv:2305.14763` & `FANToM` `arXiv:2310.15421`):**
  - Blocks *Clever Hans* ToM shortcuts (*"agent exited → false belief"*) and false-positive omniscience biases.
  - `Stitch` admits a Level-2/3 social `ConceptProgram` (*intentional deception* vs *honest misunderstanding* vs *rumor/echo-chamber* vs *calibrated skepticism*) **only if it flips its truth value** across minimally perturbed 1-edge counterfactual twin episodes (toggling observability, transparency, or testimony trust on stored/simulated DEL episodes).

### `M148-3` — Held-Out `bench social-abstract`
- Multilingual evaluation across `EN`, `PT`, `ES`, and `DE`, including:
  - Short / suffixless L3 abstract words
  - Concrete-superordinate trap words (*vehicle, animal, tool, furniture, weapon* & translations)
  - `FANToM` / `Ullman`-style counterfactual 1-edge social twin episodes

---

## 3. Pre-Registered Gates & Verified Results (`D-182`)

| Metric / Invariant | Target Gate | Verified Result (`D-182`) |
|---|---|---|
| Zero-clue `SemanticCategory::Abstract` induction (`EN`/`PT`/`ES`/`DE`) | **`>= 85.0%`** | **`24/24 (100.0%)`** |
| Concrete-superordinate false-positive rate (`R-385`) | **`< 5.0%`** | **`0/20 (0.0%)`** (`true_abstract_veto_fp = 0`) |
| Organic social abstraction level | **`max_lvl >= 3`** | **`max_social_level = 3`** (`proc=1, rel=1, social=6` in single `ConceptProgramLibrary`) |
| Clever Hans `ToggleTransparency` rejections (`R-386`) | **`>= 1`** | **`2`** |
| Counterfactual twin discrimination (`deception` vs `misunderstanding` vs `rumor` vs `skepticism`) | **`>= 90.0%`** | **`24/24 (100.0%)`** |
| Hardcoded social/abstract word lists | **`0`** | **`0`** |
| `AffectModule` reads | **`0`** | **`0`** (compile-time isolated: zero `crate::affect` imports in `epistemic.rs` & `frame_learner.rs`) |
| `ThoughtIR` raw unnamed ID leaks | **`0`** | **`0`** (`tom_differentiated = true`) |
| `CBOR v4` round-trip | **PASS** | **`PASS` (`8 -> 8 progs, max_lvl=3, reloaded_acc=100.0%`)** |
| `bench abstraction` | **PASS** | **`M125-5 PASS \| M125-6 PASS \| Step-0 VERIFIED`** (`T1/T2/T3 = 100%/100%/100%`, `ToM compression = 97.1%`, `rec_reduction = 77.3%`) |
| `eval --session data/sessions/live` | **`100.0/100.0`** | **`Composite 100.0 / 100.0`** (exact parity) |
| Workspace checks & deleted types | **0 warnings / all pass / 0 refs** | **`clippy` 0 warnings**, **`nextest 812/812`**, **`0` refs** in `crates/` for `ProceduralSkillLibrary`, `RelationalAbstraction`, `EpistemicMotifKind` |
