# `neuroaxis` Brain Evaluation Charter (5-Pillar Scorecard)

> **Core Principle (Skill-Acquisition Efficiency — Chollet 2019):**
> Do **not** benchmark a brain-like cognitive architecture primarily on closed-book internet trivia recall (e.g. `MMLU-Pro` without tools). Benchmark **intelligence as skill-acquisition efficiency**: drop the engine into novel problems with minimal examples and tools, and measure how fast it invents abstractions, transfers them, revises beliefs, acts in grounded environments, and stays honest — **per watt, per megabyte, and per example**.
>
> **Non-Negotiable Anti-Cheating Rule (Option 2 Research Bridge):**
> **NEVER score the brain on Option 2's (`1.5B–4B` local dumb mouth) prose.** Every cognitive benchmark must grade the engine directly on its raw **`ThoughtIR`** output (or direct symbolic/latent state). If Option 2 injects *any* fact, entity, or reasoning step not present in `ThoughtIR`, that counts as a **faithfulness FAIL**, never a cognitive pass.

---

## Mandatory 4-Column Rule (Every Milestone Report)

Every benchmark table recorded in [`docs/JOURNAL.md`](JOURNAL.md) or promoted to [`README.md`](../README.md) must report four columns side-by-side:

| Column | Required Contents | What It Prevents |
|---|---|---|
| **1. External Blind Score** | Strictly held-out third-party benchmarks we did **not** write (`ConceptARC` / `ARC-AGI`, `LongMemEval`, `LoCoMo`, `IntPhys 2`, open-book workspace tasks) | Prevents Goodhart's Law on self-designed `100%` internal toys |
| **2. Ablation Control Delta** | Full Brain vs. *No Sleep / No Recursion* AND vs. *Same-Hardware Stateless Local Model* | Proves cognitive mechanisms (not luck or scale) cause the gain |
| **3. Raw `ThoughtIR` vs. Realized Prose** | Brain-only `ThoughtIR` correctness separated from `ThoughtIR → Text` faithfulness/fluency | Guarantees Option 2 (`1.5B–4B`) never smuggles LLM knowledge into brain scores |
| **4. Efficiency Cost** | Training GPU-hours, examples needed, peak RAM/VRAM, and inference latency (`ms`) | Directly tracks the cheap-hardware brain-efficiency thesis vs. data-center LLMs |

---

## The 5 Evaluation Pillars

### Pillar 1 — Fluid Abstraction & Concept Invention *(Core Thesis — Zero-Memorization)*
Internal synthetic suites (`neuroaxis-cli bench abstraction`, `M125-3`) are **regression unit tests**, never standalone proof of general intelligence. Pair them with external memorization-free benchmarks:

1. **`ConceptARC` & `ARC-AGI-1 / 2` (held-out public eval splits, eval-only):**
   - Visual/symbolic abstraction (`2–4` examples/task, zero trivia: symmetry, containment, counting, occlusion, gravity, tiling).
   - **Required Brain Metric (Sleep Transfer):** Solve training puzzles → run Wake-Sleep MDL compression (minting reusable `ConceptId`s) → measure `Solve@1`/`Solve@2` and search-node reduction on **unseen eval puzzles** vs. a fresh zero-sleep engine.
2. **DreamCoder-Style Program & Rule Induction (`List` / `String` / `Tree` / `Regex` synthesis):**
   - Measure `% solved` on held-out deeper compositions, **MDL compression ratio**, `max_abstraction_level`, and **search speedup** as the library grows from Level `0 → 1 → 2 → 3`.
3. **Noise Rejection Guard:**
   - Random non-repeating traces must yield **`0` junk `ConceptId`s minted** under the MDL gate.

---

### Pillar 2 — Continual Online Learning, Memory & Belief Revision
1. **External Long-Horizon Memory:** `LongMemEval` (`n=500`) and `LoCoMo` (`n=1,982`, strictly LLM-free retrieval/answering graded on raw memory/`ThoughtIR`).
2. **Belief-Revision Stress Test:** `Ripple-Revision` (`edit`/`ripple`/`loc`/`prot`) plus multi-session contradictory document streams over `>= 10,000` epochs measuring **retraction accuracy**, **zero catastrophic forgetting (`BWT >= 0.0%`)**, **`0` quarantined/provenance leaks**, and **`0` spurious concept mints**.
3. **Day-30 vs. Day-1 Accumulation:** Verify an engine running across weeks of tasks solves unseen related tasks **faster and more accurately** than a Day-1 baseline without forgetting earlier domains.

---

### Pillar 3 — Grounded World Model, Physics & Active Causal Discovery
1. **Intuitive Physics (`IntPhys 2` Main, external zero-shot):** Possible-vs-impossible VoE surprise vs. `copy_last` and `inertia` controls across all 4 physical principles (currently `52.0%` vs. human `~92–96%`).
2. **Compositional Embodied Transfer (`DMControl` / `LIBERO` / `SimWorld2D`):** Learn Skill `A` and Skill `B` separately → run Sleep → measure **few-shot sample efficiency** on unseen composite Task `A + B` vs. learning from scratch.
3. **Multi-Variable Active Science (`M63+`):** Move beyond 2-variable labs to `5–10`-variable unknown causal sandboxes (hidden confounders / intermediate variables) where the agent must invent intermediate concepts via active `do()` interventions (`EIG / cost`) and retract refuted beliefs via AGM.

---

### Pillar 4 — Open-Book Personal Agent *(Brain + Tools vs. Stateless LLMs)*
Because a human brain externalizes raw details rather than memorizing them, evaluate real personal-agent utility **open-book with tools** (local file search, docs, sandboxed compiler/shell, external lookup) — never closed-book trivia:

- **Living Workspace Suite (`>= 50` multi-week tasks):** A real evolving codebase/notes workspace where requirements change, files move, and old facts go stale.
- **Required Comparisons:**
  1. `neuroaxis` Brain + Tools (running locally on cheap hardware, `$0` cloud cost),
  2. **Stateless local LLM (`4B–8B`) + naive RAG** on the same hardware (direct control),
  3. **Frontier cloud LLM** (reference ceiling).
- **Metrics:** Task completion rate, **cross-task speedup** (skills graduated in Tasks `1–20` accelerating Tasks `21–50`), post-update factual accuracy, peak RAM/VRAM, and `$0` cloud spend.

---

### Pillar 5 — Split `ThoughtIR` & Broca Realization *(Two Strictly Separate Scores)*

1. **Brain-Only Score (on raw `ThoughtIR`, zero realizer):**
   - Structural correctness of propositions, plans, causal chains, polarity, and calibrated abstention (`SelfModel` `AUROC` / `ECE`).
   - **`0` raw unnamed `#id` leaks** (every nameless invented concept unfolded cleanly down to grounded leaves).
   - **ToM Compression Gate:** Informed listener receives concise `NamedConcept`; uninformed listener automatically receives unfolded child tree (`>= 50%` node compression after naming).
2. **Realizer-Only Score (`ThoughtIR → Text`, Option 2 vs. Option 1 `M126`):**
   - **Strict Faithfulness:** `100%` of `ThoughtIR` nodes expressed, **`0` added facts/entities**, **`0` polarity flips**, **`0` gibberish tokens**.
   - **Mandatory Human Spot-Check:** Every text/dialogue gate must print and inspect representative raw generated transcripts alongside aggregate metrics before promotion.
   - **Option 1 Target (`M126`):** `>= 95%` of Option 2's faithfulness & fluency inside `<= 600 MiB` RAM and `< 150 ms`/sentence on local hardware.

---

## Eval Hygiene & Pre-Registration Invariants

All rules from [`AGENTS.md`](../AGENTS.md) and [`ROADMAP.md`](../ROADMAP.md) remain strictly enforced across every pillar:
- **Zero Contamination (Invariant 7):** Held-out eval splits (`COCO val/test`, `SugarCrepe`, `WiC`, `ESC-50 Fold 5`, `SpeechCmd val/test`, `IntPhys 2`, `LongMemEval`, `LoCoMo`, `ConceptARC`/`ARC-AGI` eval) never enter training, curricula, or hyperparameter tuning.
- **State Rollback:** Stateful evaluations snapshot and roll back engine state in memory (`EngineEvalSnapshot`) with identical pre/post session SHA-256 hashes.
- **Pre-Registered Gates:** Pass margins are committed in [`docs/JOURNAL.md`](JOURNAL.md) **before** any training or A/B run; negative and null results are logged honestly without changing frozen checkpoints.
- **Core Regression Floor:** Every milestone must preserve `eval --session data/sessions/live` `Composite 100.0 / 100.0`, `0` quarantine/provenance leaks, `0` license violations (`cargo xtask audit-licenses`), `clippy -D warnings`, and `cargo nextest run --offline --workspace` (including all 4 invariant tests).
