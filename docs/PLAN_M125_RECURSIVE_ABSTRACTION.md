# `M125`–`M126`: `ThoughtIR`-First Output, Recursive Concept/Abstraction Invention & Dedicated `ThoughtIR → Text` Realizer *(Active North-Star Plan)*

> **North-Star Thesis:** Build a brain-like, sample-efficient personal cognitive engine that runs on cheap local hardware instead of massive data centers — achieving high capability **not** by memorizing trivia in giant static weights, but by **(1) recursively inventing composable concepts/abstractions**, **(2) maintaining persistent, belief-revising memory**, and **(3) separating non-verbal conceptual thought from a compact 1D language serializer** (mirroring Fedorenko et al. 2024: language is a communication interface, not the reasoning engine).
>
> **Output-Layer Strategy (Explicit Architectural Decision):**
> - **Canonical Contract (`M125` Phase 1 — Built FIRST):** The cognitive core emits an explicit, inspectable, ToM-unfolded **`ThoughtIR`** tree. Building `ThoughtIR` output **first** turns language into a clean X-ray / debugger while we iterate on the recursive abstraction brain.
> - **Option 2 — Research-Phase Local Dumb Mouth (`M125` Phase 1, Active Now):** Route `ThoughtIR` to a frozen, strictly decoupled local small model (`1.5B–4B`, `~1–3 GiB`, zero cloud, zero memory writes, zero core coupling) with one rigid job: *"Render this `ThoughtIR` into natural prose; add nothing."* Lets us debug the brain in crystal-clear natural language immediately without burning months fighting BPE soup.
> - **Option 1 — Target Standalone Realizer (`M126`, End Goal):** Once the recursive abstraction loop and `ThoughtIR` schema are proven, train/distill a **dedicated small serial `ThoughtIR → Text` neural realizer (`100M–300M` params, `~200–600 MiB` RAM)** strictly on `(ThoughtIR → fluent text)` — zero trivia, zero reasoning, pure grammar & phrasing — and hot-swap out Option 2 behind the same `ThoughtIrRealizer` trait (Invariant 5). Note: parallel/hierarchical thought in concept space + 1D serial motor realization in Broca's area matches human biology and eliminates parallel-diffusion morphology bugs.
> - **Option 3 — Pure Symbolic Construction Grammar (REJECTED):** Explicitly rejected as a natural-prose writer; brittle, robotic, and unable to scale to expressive multi-paragraph communication.
>
> **Execution Order:** **Phase 1 FIRST** (`ThoughtIR` schema + unfolding + Option 2 local dumb-mouth debugger, 100% CPU + optional local endpoint, `$0`) → **Phase 2** (Recursive Concept & Abstraction Invention Loop, 100% CPU, `$0`, debuggable via `ThoughtIR` from day 1) → **Phase 3 (`M126`)** (Dedicated `100M–300M` serial `ThoughtIR → Text` realizer replacing Option 2).

---

## Architecture — Recursive Concept/Abstraction & `ThoughtIR` Loop

```mermaid
flowchart TD
  subgraph W1["Wake 1 — Solve Tier-1 Tasks"]
    T1["Solve from primitives"] --> TR1["Abstract Trace: prim_a, prim_b, ..."]
  end

  subgraph S1["Sleep 1 — MDL Compression"]
    M1["Find recurring patterns with delta-MDL > 0"] --> C1["Mint nameless ConceptId #L1_a in AssociativeMemory"]
    C1 --> E1["Attach executable Skill/Schema + compositional 512d embedding"]
    E1 --> RW1["Rewrite traces using #L1_a"]
  end

  subgraph W2["Wake 2 — Solve Tier-2 Tasks (intractable by flat search)"]
    P2["Planner invokes #L1_a as a single step"] --> TR2["Emit abstract trace: #L1_a, #L1_b (no flattening)"]
  end

  subgraph S2["Sleep 2 — Recursive MDL Compression"]
    M2["Compress #L1_a, #L1_b with delta-MDL > 0"] --> C2["Mint higher-order ConceptId #L2_a"]
  end

  subgraph OUT["Speech & Text Output — ThoughtIR Pipeline"]
    UF["ToM-gated unfold: #L2_a -> #L1_a -> grounded concepts"] --> IR["Emit explicit ThoughtIR tree"]
    IR -->|"Option 2 (Research)"| R2["Local 1.5B-4B Dumb Mouth (render faithfully, add nothing)"]
    IR -->|"Option 1 (M126 Target)"| R1["Dedicated 100M-300M Serial ThoughtIR-to-Text Realizer"]
  end

  TR1 --> M1
  RW1 --> P2
  TR2 --> M2
  C2 -.->|"compose further into L3+"| P2
  C2 --> UF
```

---

## Architectural Diagnosis (Verified on `7b54dd6`)

1. **No explicit `ThoughtIR` contract yet:** `discourse_planner.rs` selects 1–3 flat `(subject, relation, object)` triples and passes continuous `16 × 512d` slots to `TextVocoder`. Neither developers nor a realizer can inspect a clean recursive concept tree or watch nameless abstractions unfold.
2. **Core types already support recursion (`crates/neuroaxis-core/src/scientist.rs:288-305`):** `SkillStep.action_kind` and `SymbolicAtom.predicate` are **already `ConceptId`**, **but** `ProceduralSkill` (`scientist.rs:357-372`) only has `id: u64` — it never mints a `ConceptId` in `AssociativeMemory`, has no `512d` compositional embedding, and cannot be named via sleep unification or composed into higher levels.
3. **Flattening kills recursion (`crates/neuroaxis-workspace/src/scientist.rs:340-349`):** When `plan_symbolic_task` applies a Level-1 skill, it flattens `inst.grounded_steps` back into primitive steps with empty `pre`/`add`/`del`, erasing Level-1 abstractions before any Level-2 compressor can see them.
4. **Sleep compression is unwired:** `ProceduralSkillLibrary::extract_common_subskills_in_sleep` (`crates/neuroaxis-core/src/scientist.rs:673-715`) has **0 callers** across the workspace, and `AbstractReasoner::extract_common_abstractions` (`crates/neuroaxis-workspace/src/reasoning.rs:1749-1782`) only groups edges by the fixed `SemanticRelationKind` enum (only called in a single unit test, never minting a `ConceptId`).

---

## Dependency & Execution Order

```mermaid
flowchart TD
  subgraph P1["Phase 1 (FIRST): ThoughtIR Output & Option 2 Debugger"]
    T1["M125-1: ThoughtIR Schema, ToM-Gated Unfolding & Debug Inspection"]
    T2["M125-2: Swappable ThoughtIrRealizer + Option 2 Frozen Local Dumb Mouth (1.5B-4B)"]
    T1 --> T2
  end
  subgraph P2["Phase 2: Recursive Concept & Abstraction Invention Loop"]
    T3["M125-3: Step-0 3-Tier Compositional Benchmark (bench abstraction)"]
    T4["M125-4: ConceptId Reification & Non-Flattening Planner Traces"]
    T5["M125-5: Wake-Sleep MDL Compression, Trace Rewriting & Pruning"]
    T6["M125-6: 512d Neural Recognition Guidance & Predicate Invention"]
    T3 --> T4 --> T5 --> T6
  end
  subgraph P3["Phase 3 (M126 Target): Option 1 Dedicated Realizer"]
    M126["M126: 100M-300M Serial ThoughtIR-to-Text Realizer (Swaps Out Option 2)"]
  end
  T2 --> T3
  T5 -.->|"live ThoughtIR debugging"| T2
  T6 --> M126
```

---

## Status Scorecard

| Ticket | Phase | Status | Target / Outcome |
|---|---|---|---|
| `M125-1` | Phase 1 (First) | **Done** | `ThoughtNode` / `ThoughtIR` in `neuroaxis-core::thought_ir`; ToM listener vocabulary in `EpistemicWorldState` + `MemoryTomUnfoldResolver`; `build_thought_ir_from_{frame,qa,symbolic_plan,thought}`; live `chat --thought-ir` / `--thought-ir-json` / `/thought-ir`, `WebCockpit` SSE + `/api/chat` + `<pre id="thought-ir-box">`, and `mcp` `tool_chat` (`0` raw unnamed IDs leaked; `clippy` 0 issues, `nextest` 100% pass, `eval` `100.0/100.0`) |
| `M125-2` | Phase 1 (First) | **Done** | `ThoughtIrRealizer` trait + `ThoughtIrDebugRealizer` (S-expr, no Option 3 templates) + loopback-only **Option 2** `LocalBrocaRealizer` (`--broca-url` / `--broca-model` on `chat` & `daemon`) + `ThoughtIrRoutedDecoder` + `verify_realization_faithfulness` (polarity EN/PT/ES/DE, verbatim spans, extra entities/numbers; `0` memory/core writes, `0` frozen `.bpk` writes) |
| `M125-3` | Phase 2 (Step 0) | **Done** | `neuroaxis-cli bench abstraction` (`112.6 ms`, `max_nodes=250`, unseen entities) saved to `data/baselines/m125_step0_abstraction.json`: Flat T1/T2/T3 `100%/0%/0%` (`35/251/251` nodes); current Wake-Sleep (`12` L1 skills, `max_lvl=1`) T1/T2/T3 `100%/100%/0%` (`1/48/251` nodes); noise `0/20` junk; `ThoughtIR` `0` raw ID leaks, `88.9%` compression (`9->1` informed vs. `9` uninformed, ToM PASS); CBOR v4 round-trip PASS (`12->12`, T2 `100%`, T3 `0%`); Oracle L2 unit test passes T3 |
| `M125-4` | Phase 2 | **Done** | Additive `concept_id` / `abstraction_level` / `mdl_gain` on `ProceduralSkill`; `AssociativeMemory::mint_abstraction_concept` + `reify_procedural_skill` (nameless + compositional vec + `DependsOn`/`Holonym` edges, non-quarantined); non-flattening `plan_symbolic_task` traces for reified skills + cycle-safe `unfold_grounded_step` + direct `concept_id` lookup in `MemoryTomUnfoldResolver`; CBOR v4 round-trip PASS |
| `M125-5` | Phase 2 | **Done** | Bounded `wake_trace_buffer` (cap `256`, `M67` rejects `is_imagination`) + greedy `extract_common_subskills_mdl` (`ΔMDL = occ*(L-1) - L > 0`, trace rewriting, `ConceptId` reification) + `AssociativeMemory::consolidate_procedural_skills_mdl` wired into `CognitiveEngine` sleep: **`bench abstraction` `55.1 ms` — T1 `100%` (`1.0` node), T2 `100%` (`48.0 -> 1.0`), T3 `0.0% -> 100.0% (+100.0 pp, 251.0 -> 9.0 nodes)`, `skills=6`, `max_lvl=2`**, noise `0/20` junk, **organic L2 `ThoughtIR` `0` leaks / `88.9%` compression / ToM PASS**, CBOR v4 reload **`6->6`, T2/T3 `100%`**, `bench scientist` **`98.6%`**, `m125_5_gate=PASS` |
| `M125-6` | Phase 2 | **Done** | `512d` goal-delta (`Δz`) neural recognition ranking (`plan_symbolic_task_guided`, stall-fallback) + MDL-gated relational predicate invention (`Chain2Hop`, maximal `PropertyBundle`, Level-2+ `ComposedChain`) wired into `MemoryTomUnfoldResolver` & `build_thought_ir_from_relational_derivation`: **recognition `skills=56, top_k=8, solve=100% -> 100%, match_checks=56760 -> 12864 (-77.3%)`**; **predicate `chain2=true, bundle=true, l2=true, unseen=true, leaks=0, tom=true, cbor=true, noise_junk=0, false_deriv=0`**, `m125_6_gate=PASS`, `bench scientist=98.6%`, `eval=100.0/100.0` |
| `M126` | Phase 3 (Target) | **Deferred (Step 0 Done)** | **Option 1 ([PLAN_M126_SERIAL_REALIZER.md](PLAN_M126_SERIAL_REALIZER.md)):** Deferred for future per user decision; active path is **`ThoughtIR`-first default + opt-in generic OpenAI-compatible `--broca-url` / `NEUROAXIS_BROCA_URL` / `/broca`**. Per-act prompt baseline (`Qwen3-4B-Instruct-2507-GGUF`, `2,560 MiB`): faithful **`30/40 (75.0%)`**, fluent **`26/40 (65.0%)`**, spans **`97.1%`**, `distinct_2=0.8832`, `0` raw ID leaks, ToM IR `86.1%` |

---

## Phase 1 (Built First) — `ThoughtIR` Output & Option 2 Local Dumb-Mouth Debugger

### `M125-1` — `ThoughtIR` Schema, Recursive ToM-Gated Unfolding & Debug Inspection
- **Why:** Make every thought, discourse plan, belief revision, causal explanation, and invented abstraction directly inspectable *before* touching the recursive abstraction engine — turning `ThoughtIR` into both the permanent mind→language contract and an always-on brain debugger.
- **Files:** `crates/neuroaxis-core/src/thought_ir.rs` (new, exported from `lib.rs`), `crates/neuroaxis-workspace/src/{discourse_planner.rs,engine.rs,web_cockpit.rs,mcp.rs}`, `crates/neuroaxis-cli/src/runtime.rs`.
- **Scope:**
  1. Define versioned, additive, `Serialize`/`Deserialize` `ThoughtIR` & `ThoughtNode` in `neuroaxis-core` (zero `burn` deps):
     - `NamedConcept { id: ConceptId, surface: String }`
     - `Unfold { id: ConceptId, level: u8, args: Vec<ThoughtNode>, children: Vec<ThoughtNode> }`
     - `Proposition { predicate: ConceptId, predicate_label: String, subject: Box<ThoughtNode>, object: Box<ThoughtNode>, polarity: bool, confidence: f32 }`
     - `Sequence(Vec<ThoughtNode>)`, `Causal { cause: Box<ThoughtNode>, effect: Box<ThoughtNode> }`, `Contrast { left: Box<ThoughtNode>, right: Box<ThoughtNode> }`, `Conditional { cond: Box<ThoughtNode>, then_branch: Box<ThoughtNode> }`, `EpistemicState { known: bool, uncertainty: f32, gap: Option<String> }`
     - Top-level `ThoughtIR { speech_act, target_lang, listener_id, nodes, verbatim_spans, affect_tone_hint }`
  2. Implement `unfold_for_listener(...)` (works on both current `PreverbalDiscoursePlan` / `MemoryQaResult` / `SymbolicPlanOutcome` AND future recursive `ConceptId` skills):
     - Checks `EpistemicWorldState` (`M62` ToM) + lexical binding tables: if `listener_id` knows a word for `concept_id`, emit `NamedConcept`; if `concept_id` is nameless or unknown to `listener_id`, recursively unfold its definition until every leaf has a grounded surface word (`max_depth = 8`, cycle-guarded, **`0` raw internal IDs leaked**).
  3. Add deterministic, human-readable **compact S-expression** (`to_sexpr()`) + JSON (`to_json()`) formatters and wire live inspection into `neuroaxis chat --thought-ir`, `WebCockpit` SSE telemetry, and `mcp` tool responses.
- **Gate:** `ThoughtIR` round-trips JSON/CBOR with `#[serde(default)]`; emits clean, grounded S-expr trees for Q&A, causal explanations, belief revisions, uncertainty/abstention, and multi-step plans; ToM unit test proves an informed listener receives a compressed `NamedConcept` while an uninformed listener receives the unfolded tree; `0` frozen `.bpk` writes; `clippy` & `nextest` green.

### `M125-2` — Swappable `ThoughtIrRealizer` Trait + Option 2 Frozen Local Dumb Mouth (`1.5B–4B`)
- **Why:** Give ourselves fluent, expressive natural-language output on day 1 while developing Phase 2, without entangling the cognitive core with an LLM (strictly preserving Invariant 2: no LLM inside JEPA, memory, planning, or specialists; `0` memory writes from realized text).
- **Files:** `crates/neuroaxis-workspace/src/thought_realizer.rs` (new), `crates/neuroaxis-workspace/src/{decoders.rs,daemon.rs}`, `crates/neuroaxis-cli/src/runtime.rs`.
- **Scope:**
  1. Define a clean, swappable `ThoughtIrRealizer` trait (`realize(&self, ir: &ThoughtIR) -> Result<RealizedUtterance, WorkspaceError>`) behind `DecoderRegistry` (Invariant 5 — so Option 1 in `M126` is a drop-in swap).
  2. Implement **`LocalBrocaRealizer` (Option 2 — opt-in via `--broca-url` / config, local endpoint only, e.g., `http://127.0.0.1:...` running a frozen `1.5B–4B` local model on Strix Halo / llama.cpp / Lemonade):**
     - Prompt contract strictly enforces: *"Translate this `ThoughtIR` into natural `<target_lang>` prose. Express every node faithfully, preserve polarity and uncertainty, and add ZERO facts, entities, or reasoning not present in the `ThoughtIR`."*
     - Run a lightweight **faithfulness check** (`LeveltSelfMonitor` / `ThoughtIR` span & polarity verification) comparing the realized text against `ir.verbatim_spans` and polarity flags, logging any hallucination/omission visibly in debug mode.
     - Hard isolation: core builds, tests, and runs `eval` with zero external servers running; realized text **never** writes back into `AssociativeMemory`, `JEPA-2`, or `ProceduralSkillLibrary`.
  3. Provide `ThoughtIrDebugRealizer` (prints compact `ThoughtIR` S-expr directly when no local endpoint is attached — zero symbolic prose template bloat, honoring the rejection of Option 3).
- **Gate:** Live `neuroaxis chat --thought-ir --broca-url <local>` renders `ThoughtIR` into fluent EN/PT/ES/DE prose while displaying the exact `ThoughtIR` alongside it; faithfulness check flags injected extra entities and polarity flips (`0` silent hallucinations); `0` mutations to `AssociativeMemory` or frozen `.bpk`s; `eval --session data/sessions/live` `Composite 100.0` with local server offline.

---

## Phase 2 — Recursive Concept & Abstraction Invention Loop *(Debugged Live via `ThoughtIR`)*

### `M125-3` — Step-0 Benchmark: 3-Tier Compositional Abstraction Harness (`bench abstraction`)
- **Why:** Lock a falsifiable, memorization-free benchmark *before* modifying the planner or sleep compressor so we cannot fool ourselves with flat synthetic wins.
- **Scope:**
  - Deterministic, unseen-entity 3-tier compositional curriculum (`max_nodes = 250`, CPU-only, `< 2s`):
    - **Tier 1 (depth `2–3`):** solvable from primitives; recurring patterns across tasks.
    - **Tier 2 (depth `6–9`, unseen entities):** composes `2–3` Tier-1 patterns; flat search at `max_nodes = 250` must fail (`~0%`).
    - **Tier 3 (depth `12–18`, unseen entities):** composes `2–3` Tier-2 patterns; both flat search and current L1-flattened search must fail (`~0%`).
  - Three mandatory hygiene probes:
    1. **Noise resistance:** 20 random non-repeating traces → must mint **`0`** junk concepts.
    2. **`ThoughtIR` unfolding before vs. after naming:** `0` raw unnamed `#id` leaks before naming; `>= 50%` node compression in `ThoughtIR` after teaching a word for `L2`, with ToM differentiating informed vs. uninformed listeners.
    3. **CBOR v4 persistence:** save → reload → solve unseen Tier-3 tasks with zero re-learning.
  - Wire `neuroaxis-cli bench abstraction [--json <path>] [--show-thought-ir]`.
- **Gate:** Step-0 baseline saved to `data/baselines/m125_step0_abstraction.json` and logged in `docs/JOURNAL.md` proving Flat fails Tier 2/3 and L1-flattened fails Tier 3.

### `M125-4` — First-Class `ConceptId` Reification & Non-Flattening Planner Traces
- **Files:** `crates/neuroaxis-core/src/scientist.rs`, `crates/neuroaxis-memory/src/lib.rs`, `crates/neuroaxis-workspace/src/scientist.rs`.
- **Scope:**
  1. Add additive `#[serde(default)]` fields to `ProceduralSkill`: `concept_id: Option<ConceptId>`, `abstraction_level: u8`, `mdl_gain: f32`.
  2. Add `AssociativeMemory::mint_abstraction_concept(child_concepts, compositional_vec, epoch) -> ConceptId` using existing nameless concept minting + `DependsOn`/`Holonym` edges so sleep unification can later bind any human-taught name to the invented concept.
  3. Fix `plan_symbolic_task` (`crates/neuroaxis-workspace/src/scientist.rs:340-355`): carry grounded `pre`/`add`/`del` + `skill_concept_id` on `SkillInstantiation`, push **one abstract `GroundedActionStep`** (`action_kind: skill_concept_id`) onto `next_trace`, and provide cycle-safe recursive `unfold_grounded_step(step, max_depth)` for on-demand primitive execution and `ThoughtIR` unfolding.
- **Gate:** `bench scientist` stays `>= 98.6%` (`0` regressions); L1 trace preserves `action_kind == skill.concept_id` and unfolds cleanly to valid primitives; CBOR v4 round-trip PASS.

### `M125-5` — Wake-Sleep MDL Compression, Trace Rewriting & Utility Pruning
- **Files:** `crates/neuroaxis-core/src/scientist.rs`, `crates/neuroaxis-memory/src/lib.rs`, `crates/neuroaxis-workspace/src/engine.rs`.
- **Scope:**
  1. Add bounded `#[serde(default)] wake_trace_buffer: VecDeque<Vec<GroundedActionStep>>` (cap `256`, strictly real verified traces, never `is_imagination == true` per `M67`).
  2. Upgrade `extract_common_subskills_in_sleep` (`scientist.rs:673-715`) with an explicit **Minimum Description Length (MDL)** gate:
     $$\Delta\text{MDL}(C) = \text{cost}(\mathcal{T}_{\text{before}}) - \text{cost}(\mathcal{T}_{\text{rewritten}}(C)) - \text{def\_cost}(C) > 0$$
     requiring support across `>= 2` distinct traces and strictly positive net compression.
  3. On acceptance: mint `ConceptId`, compute `abstraction_level = 1 + max(step_level)`, store in `ProceduralSkillLibrary`, and **rewrite matching windows in `wake_trace_buffer`** into single abstract steps using the new `ConceptId` so Sleep 2 automatically discovers Level-2 over Level-1 (and Level-3 over Level-2).
  4. Wire into `CognitiveEngine::consolidate_procedural_skills_in_sleep` (`engine.rs:1808`), keeping `Minton` utility pruning and `SleepRetentionGate` intact.
- **Pre-Registered Gate:**
  - `bench abstraction`: Tier 1 `100%`, Tier 2 `>= 90%`, **Tier 3 `>= 80%`** at `max_nodes = 250` (vs. Step-0 Flat `0%` & L1-flattened `~0%`).
  - `max_abstraction_level >= 2` minted organically during sleep (zero hardcoded macros).
  - Noise probe: **`0` junk concepts** minted on 20 random traces.
  - `ThoughtIR` unfolding & CBOR v4 reload probes PASS; printable live `ThoughtIR` trace inspected before and after naming `L2`.

### `M125-6` — `512d` Neural Recognition Guidance & Relational Predicate Invention
- **Files:** `crates/neuroaxis-workspace/src/scientist.rs`, `crates/neuroaxis-workspace/src/reasoning.rs`, `crates/neuroaxis-memory/src/lib.rs`.
- **Scope:**
  1. **Neural recognition model (DreamCoder wake guidance):** Compute a `512d` goal-delta vector `Δz = l2_norm(encode(goal) - encode(current_state))` from `AssociativeMemory`'s quantized slab; rank candidate `ConceptId` skills by cosine similarity to their learned `512d` effect-delta embedding (expand Top-`K` first, fallback to full scan on stall).
  2. **Relational concept / predicate invention:** Upgrade `AbstractReasoner::extract_common_abstractions` (`reasoning.rs:1749-1782`) + `induce_relational_schemas` (`reasoning.rs:1790`) to compress recurring multi-hop relational motifs (`?X --r1--> ?Y --r2--> ?Z`) and multi-property bundles with `ΔMDL > 0` into newly minted higher-order `ConceptId`s (`RelationalAbstraction`), wired into `ThoughtIR` unfolding.
- **Pre-Registered Gate:** `>= 30%` fewer `match_checks` on a distractor-loaded `>= 50`-skill library with `0` solve-rate drop; predicate invention discovers a recurring 2-hop/property bundle, mints a `ConceptId`, composes it in higher-order inference, and unfolds cleanly into `ThoughtIR` (`0` false derivations on noise).

---

## Phase 3 (`M126` Target) — Option 1: Dedicated Small Serial `ThoughtIR → Text` Realizer (`100M–300M`)

- **Why:** Replace the temporary Option 2 (`1.5B–4B`) research bridge with a **pure, compact, standalone Broca's Area** (`100M–300M` params, `~200–600 MiB` RAM) running fast on cheap CPU/APU hardware with **zero** dependency on an external LLM server.
- **Core Design:**
  - **Input:** Serialized `ThoughtIR` S-expression (explicit concepts, unfolded definitions, roles, polarity, uncertainty, verbatim copy spans).
  - **Model:** Compact **`100M–300M` autoregressive encoder-decoder or causal decoder** (`burn` BF16/FP32) trained **strictly** on `(ThoughtIR → fluent prose)` pairs (100% permissive / disclosed synthetic-distillable corpus, including distilled outputs verified against Option 2 + AMR-style semantic-graph-to-text pairs).
  - **Why serial (AR) for the mouth only:** Thought remains 100% parallel/hierarchical in concept space (`JEPA-2` + recursive `ConceptId` abstractions + `AssociativeMemory`); only the 1D speech/writing motor sequence decodes serially token-by-token so morphology, agreement, and multi-sentence flow stay crisp with zero BPE soup.
  - **Hot-swap behind `ThoughtIrRealizer` (Invariant 5):** Zero changes to the cognitive core; Option 2 remains available only as a decoupled eval/reference ceiling.
- **Pre-Registered Target Gate (refined in `M126` Step 0):** Matches `>= 95%` of Option 2's faithfulness & fluency on held-out `ThoughtIR` trees (`0` hallucinations, `0` polarity inversions, `0` gibberish tokens) inside `<= 600 MiB` RAM and `< 150 ms` per sentence on Strix Halo, with `0` license violations (`cargo xtask audit-licenses`).

---

## Global Verification Gate (`M125` Closure)

All `M125`–`M126` evaluations follow the **[5-Pillar Brain Evaluation Charter](EVAL_CHARTER.md)** (4-column reporting: External Blind Score, Ablation Control Delta, Raw `ThoughtIR` vs. Realized Prose with strict Option-2 anti-cheating isolation, and Efficiency Cost).

Before closing `M125` and logging `D-132` in `docs/JOURNAL.md`:
1. `cargo clippy --offline --workspace --all-targets -- -D warnings` — **0 warnings**.
2. `cargo nextest run --offline --workspace` — **100% pass**, including all 4 end-to-end cognitive invariant tests.
3. `cargo run --release --offline -p neuroaxis-cli -- bench abstraction` — Tier 1/2/3, noise, `ThoughtIR` unfolding (pre/post naming + ToM), and CBOR reload gates PASS *(internal unit gate; external transfer tracked under Pillar 1 `ConceptARC` / DreamCoder suites per `EVAL_CHARTER.md`)*.
4. `cargo run --release --offline -p neuroaxis-cli -- bench scientist` — **`0` regressions** (`>= 98.6%`).
5. `cargo run --release --offline -p neuroaxis-cli -- eval --session data/sessions/live` — **`Composite 100.0 / 100.0`**, `quar_leaks = 0`, `prov_leaks = 0`, `0` frozen `.bpk` SHA-256 changes, `0` license violations (`cargo xtask audit-licenses`).
