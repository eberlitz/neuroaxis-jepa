# `M128`: Unified `ConceptExpr` Thought-Programs, Stitch-MDL Compression, Self-Healing Repair & Closed-Loop `JEPA-2` Execution *(Active Next — Incorporates `M127-1..4`)*

> **Status (`2026-12-26`):** **Active Next** and linked into `ROADMAP.md`. `M125` bug-fixes landed (`db25876`), and `M127` Step 0 (`D-134`, [`data/baselines/m127_step0_concept_arc.json`](../data/baselines/m127_step0_concept_arc.json)) is **locked as `M128`'s frozen `ConceptARC` Step-0 baseline**. `M127-1..4` are folded into `M128-1..5` to build the unified architecture once in `neuroaxis-core` instead of grid-only throwaway code.
>
> **Why `M128` Exists (Empirical Trigger from `M125` & `M127`):**
> `M125` proved that reifying abstractions as first-class `ConceptId`s with Wake-Sleep MDL compression organically induces Level-2 skills (`0% -> 100%` on Tier 3 in `bench abstraction`) and unfolds cleanly into ToM-gated `ThoughtIR`. `M127` ([PLAN_M127_CONCEPT_ARC.md](PLAN_M127_CONCEPT_ARC.md)) then exposed the **exact expressive ceiling** on third-party **`ConceptARC`**:
> 1. **Flat straight-line macro ceiling:** Straight-line `2..=3`-step STRIPS / parameterless grid macros stalled at `17.5% Grid@1` (`TrainFit 14/80`; `0/15` on `Center`, `HorizontalVertical`, `Order`) because they cannot express `filter(objects, pred)`, `map(objects, fn)`, `if/else`, bounded `repeat_until`, `fallback`, or multi-argument spatial relations (`between`, `same_color`, `above`).
> 2. **Hardcoded relational cap:** `M125-6` `RelationalMotif` has only 3 fixed shapes (`Chain2Hop`, `PropertyBundle`, `ComposedChain`) and caps relational invention at Level 2.
> 3. **Spurious / bad abstractions hurt transfer:** In `M127` §4.1, pure syntactic `ΔMDL > 0` minted degenerate empty-grid macros (`gravity down -> count objects row -> extract interior`) that dragged `cross-group-12v4` down `-2.50 pp`. Real open-ended learning needs **semantic admission checks, runtime counterexample tracking, surgical sleep repair, refuted tombstones, and dependency-safe cascade eviction**.
> 4. **Open-loop vs. closed-loop cognition:** Thought should not be a blind open-loop macro — it should be a **compositional `ConceptExpr` program** wrapped by **`JEPA-2` in three roles: Propose (intuition), Simulate (imagination), and Monitor (live surprise / NMI interrupt)**.
>
> **Core Principle & Charter Governance:** 100% pure Rust (`neuroaxis-core` stays `burn`-free), `0` LLM reasoning inside the cognitive core (Invariant 2; `ThoughtIR` → Option 2 / Option 1 Broca stays strictly decoupled), additive `#[serde(default)]` CBOR v4 persistence, and 4-column evaluation under [EVAL_CHARTER.md](EVAL_CHARTER.md).

---

## Architecture — Closed-Loop `JEPA-2 ↔ ConceptExpr` Thought-Program Engine

```mermaid
flowchart TD
  subgraph ENV["Sensors, Tools & Grounded Worlds (ConceptARC / Code / Files / SimWorld / MuJoCo)"]
    OBS["Live observations, tool outputs & verifiable feedback"]
  end

  subgraph JEPA["JEPA-2 World Model (16 slots, 512d) — 3 Roles"]
    PROP["1. Propose: rank Top-K relevant ConceptIds by 512d/slot intuition"]
    SIM["2. Simulate: mentally roll candidate ConceptExpr before acting"]
    MON["3. Monitor: track live prediction_surprise & Affect during execution"]
  end

  subgraph EXEC["Active Thought = Composed ConceptExpr Program (L0..Lk ConceptIds)"]
    RUN["Execute typed AST: Map / Filter / Fold / If / RepeatUntil / Fallback / RelMatch"]
    EMIT_ACT["Emit concrete actions: grid ops, shell/file/code tools, motor commands"]
    EMIT_IR["Emit ThoughtIR (ToM-unfolded AST) -> Option 2 / M126 Option 1 Broca -> Text"]
    FAIL["On step failure or JEPA-2 NMI: trigger Fallback + log Counterexample"]
  end

  subgraph SLEEP["Sleep — Stitch-MDL Compression & 5-Layer Self-Healing"]
    STITCH["Stitch-style subtree anti-unification (ΔMDL > 0 + non-degeneracy check)"]
    REPAIR["Surgical Repair: contrastive success-vs-counterexample precondition/If patch"]
    EVICT["Tombstones + dependency-safe cascade demotion + SleepRetentionGate rollback"]
    MINT["Mint / refine Dual-Faced ConceptId (ConceptProgram AST + 512d recognition vec)"]
    S1["Compile rock-solid high-utility ConceptPrograms -> 50 Hz System 1"]
  end

  OBS --> PROP
  OBS --> MON
  PROP --> SIM
  SIM -->|"approved (low pain/hazard)"| RUN
  SIM -.->|"rejected (dead-end/hazard)"| PROP
  MON -->|"live state + fuzzy predicates"| RUN
  MON -->|"NMI / high surprise"| FAIL
  RUN --> EMIT_ACT
  RUN --> EMIT_IR
  RUN -->|"step/postcondition fail"| FAIL
  EMIT_ACT --> OBS
  RUN -->|"verified real traces (M67)"| STITCH
  FAIL -->|"counterexample snapshots"| REPAIR
  STITCH --> MINT
  REPAIR --> MINT
  REPAIR --> EVICT
  MINT -.->|"L_{k+1} primitives available next wake"| PROP
  MINT --> S1
```

---

## Core Representation — Dual-Faced Neuro-Symbolic `ConceptProgram`

Every invented abstraction `ConceptId` carries **two synchronized faces**:
1. **Neural Face (`AssociativeMemory` + `JEPA-2`):** `512d` compositional embedding + `effect_delta_vec` (handles fuzzy perceptual grounding, analogical similarity, and fast Top-`K` recognition over thousands of concepts).
2. **Compositional Face (`ConceptProgram` in `neuroaxis-core`):** ONE small, typed, guaranteed-terminating AST unifying functional transforms (DreamCoder / `Stitch`), agent control flow (Behavior Trees / HTN), and general relational logic (Datalog):

```rust
/// Bounded runtime value manipulated by `ConceptExpr` programs (zero `burn` deps).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ConceptValue {
    Unit,
    Bool(bool),
    Int(i64),
    Concept(ConceptId),
    List(Vec<ConceptValue>),
    /// Opaque domain handle (e.g., Grid, Object, FileSpan, WorldState) referenced by host runtime.
    Handle { domain: String, id: u64 },
}

/// Static coarse type used to prune invalid AST compositions during synthesis & anti-unification.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ConceptType {
    Any,
    Unit,
    Bool,
    Int,
    Concept,
    List(Box<ConceptType>),
    Handle(String),
    Fn { params: Vec<ConceptType>, ret: Box<ConceptType> },
}

/// Unified neuro-symbolic thought-program AST (`M128-1`).
///
/// Subsumes:
/// - `M125` straight-line STRIPS macros -> `Seq([Call(...), ...])`
/// - `M125-6` `Chain2Hop` / `PropertyBundle` / `ComposedChain` -> `And([RelMatch(...), ...])` (arbitrary depth)
/// - `ConceptARC` visual/object transforms -> `Map` / `Filter` / `Fold` / `Lambda`
/// - Personal-agent tool & robotics workflows -> `Seq` / `If` / `RepeatUntil` / `Fallback`
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ConceptExpr {
    // 1. Typed Functional Core (DreamCoder / Stitch)
    Var(u8),
    Const(ConceptValue),
    Call { concept: ConceptId, args: Vec<ConceptExpr> },
    Lambda { params: u8, body: Box<ConceptExpr> },
    Map { list: Box<ConceptExpr>, func: Box<ConceptExpr> },
    Filter { list: Box<ConceptExpr>, pred: Box<ConceptExpr> },
    Fold { list: Box<ConceptExpr>, init: Box<ConceptExpr>, func: Box<ConceptExpr> },

    // 2. Control Flow & Recovery (Behavior Trees / Personal Agents / Robotics)
    Seq(Vec<ConceptExpr>),
    If {
        cond: Box<ConceptExpr>,
        then_br: Box<ConceptExpr>,
        else_br: Box<ConceptExpr>,
    },
    RepeatUntil {
        cond: Box<ConceptExpr>,
        body: Box<ConceptExpr>,
        max_iters: u8, // hard bounded totality (no infinite loops)
    },
    Fallback(Vec<ConceptExpr>),

    // 3. General Relational Logic (Unbounded Datalog / Predicate Invention)
    RelMatch { predicate: ConceptId, args: Vec<ConceptExpr> },
    And(Vec<ConceptExpr>),
    Not(Box<ConceptExpr>),
    Cmp { op: CmpOp, left: Box<ConceptExpr>, right: Box<ConceptExpr> },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CmpOp { Eq, Ne, Lt, Le, Gt, Ge }

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AbstractionStatus {
    Provisional, // newly invented or parent-demoted; requires verification before full trust
    Verified,    // passed semantic + counterexample + transfer checks
    Patched,     // surgically refined from counterexamples and regression-verified
    Retired,     // evicted/tombstoned (never re-invented with identical signature)
}
```

### Bounded Total Execution Guarantees
- **Hard step budget (`max_eval_steps`)** + **hard loop cap (`max_iters`)** + **active recursion stack (`max_call_depth <= 8`)**: no invented `ConceptExpr` can hang, stack-overflow, or OOM.
- **No panics in production:** Every type mismatch, out-of-bounds index, or oracle failure returns a structured `EvalFailure` that feeds directly into `Fallback` and counterexample recording.

---

## Dependency & Execution Order

```mermaid
flowchart TD
  M125["M125: ThoughtIR + ConceptId Reification + 8 Bug Fixes (Done/In Progress)"] --> T0["M128-0: Step-0 Multi-Domain Baseline & Literature Audit"]
  M127["M127: ConceptARC External Benchmark (In Progress)"] --> T0
  T0 --> T1["M128-1: ConceptExpr AST, Typed Evaluator & ThoughtIR Unfolding"]
  T1 --> T2["M128-2: Stitch-Style Subtree MDL Compressor & Semantic Admission Guard"]
  T2 --> T3["M128-3: 5-Layer Self-Healing Repair, Tombstones & Cascade Eviction"]
  T2 --> T4["M128-4: Closed-Loop JEPA-2 (Propose / Simulate / Monitor) Runtime"]
  T3 --> T5["M128-5: Multi-Domain Charter Validation (ConceptARC + List/String + Personal Agent)"]
  T4 --> T5
```

---

## Status Scorecard

| Ticket | Phase | Status | Target / Outcome |
|---|---|---|---|
| `M128-0` | Step 0 | Pending | Verify paper registry (`Stitch` POPL 2023, `DreamCoder`, `LILO`, `LambdaBeam`, `ILP` contrastive specialization); snapshot Step-0 baselines across `ConceptARC`, DreamCoder list/string domain, and personal-agent tool sandbox |
| `M128-1` | Phase 1 | Pending | `ConceptExpr` / `ConceptProgram` / `ConceptProgramLibrary` in `neuroaxis-core`, bounded typed evaluator (`DomainHost` trait), zero-loss bridging of `M125` skills & `RelationalAbstraction`s, recursive ToM-gated `ThoughtIR` unfolding (`If`/`RepeatUntil`/`Map`/`Filter`/`Fallback`/`RelMatch`), CBOR v4 persistence |
| `M128-2` | Phase 1 | Pending | Pure-Rust **Stitch-style** top-down subtree anti-unification compressor (`ΔMDL > 0` across ASTs, lifting higher-order λ-abstractions, control-flow trees, and arbitrary-depth `L1 -> L2 -> L3+` relational rules) + semantic non-degeneracy & counterexample admission guard (`0` empty-grid / no-op junk macros) |
| `M128-3` | Phase 2 | Pending | 5-layer self-healing engine: runtime counterexample capture, sleep contrastive precondition specialization & `If`-branch patching with regression re-verification, `M114` refuted tombstones, dependency-safe cascade demotion, `SleepRetentionGate` atomic rollback, and `HumanDirect` `ThoughtIR` correction |
| `M128-4` | Phase 2 | Pending | Closed-loop `JEPA-2 ↔ ConceptExpr` runtime: (1) `512d`/slot Top-`K` proposal, (2) mental rollout simulation before real-world actions, (3) live surprise/Affect monitoring with NMI interrupt → `Fallback`, and live sleep wiring in `CognitiveEngine` |
| `M128-5` | Phase 3 | Pending | 4-column Charter validation (`EVAL_CHARTER.md`): `ConceptARC` (`stratified-50-50` + `cross-group-12v4`), external DreamCoder list/string benchmark, Living Workspace personal-agent sandbox (Pillar 4), and adversarial bad-abstraction self-healing stress test |

---

## Ticket Specifications

### `M128-0` — Step-0 Literature Grounding & Multi-Domain Baseline Lock
- **Why:** Pre-register exact baselines and verify both supporting and counterpoint papers (`docs/REFERENCES.md` / `docs/JOURNAL.md`) before writing `ConceptExpr` code.
- **Scope:**
  1. Log verified citations + counterpoints in `docs/REFERENCES.md`:
     - **Supporting:** *Stitch: Corpus-Guided Library Learning* (Bowers et al., POPL 2023), *DreamCoder* (Ellis et al., PLDI 2021), *Learning Compositional Control / Behavior Trees*, *Inductive Logic Programming / Metagol* (Muggleton et al., predicate invention).
     - **Counterpoints:** *LILO* (Grand et al., 2023 — syntactic MDL mints non-transferable idioms without semantic/auto-doc/utility filtering), *LambdaBeam* (Shi et al., 2023 — search explosion under large higher-order DSLs without neural guidance), *ARC-AGI* (Chollet 2019 — DSL over-engineering vs. genuine generalization).
  2. Lock Step-0 JSON baselines for:
     - `ConceptARC` (post-`M127` state),
     - A clean external **List/String Program Induction** suite (e.g. `20` train / `20` deeper held-out tasks requiring `map`, `filter`, `fold`, conditionals),
     - A **Living Workspace Personal-Agent Sandbox** (`20`–`50` tool tasks over a synthetic evolving repo/notes directory: search, inspect, edit, test-verify, handle stale/contradictory facts, recover from failures).
- **Gate:** All Step-0 baselines saved under `data/baselines/m128_step0_*.json` and pre-registered margins logged in `docs/JOURNAL.md`.

### `M128-1` — Unified `ConceptExpr` AST, Bounded Typed Evaluator & `ThoughtIR` Unfolding
- **Files:** `crates/neuroaxis-core/src/concept_program.rs` (new, exported from `lib.rs`), `crates/neuroaxis-core/src/thought_ir.rs`, `crates/neuroaxis-memory/src/lib.rs`, `crates/neuroaxis-workspace/src/discourse_planner.rs`.
- **Scope:**
  1. Implement `ConceptExpr`, `ConceptType`, `ConceptValue`, `ConceptProgram`, and `ConceptProgramLibrary` (pure Rust, zero `burn` deps, additive `#[serde(default)]` on `AssociativeMemory` + `AssociativeMemorySnapshot` for CBOR v4 and WAL recovery).
  2. Define a clean, domain-agnostic `ProgramHost` trait (`call_primitive(&mut self, op: ConceptId, args: &[ConceptValue]) -> Result<ConceptValue, EvalFailure>`, `eval_relation(&self, pred: ConceptId, args: &[ConceptValue]) -> bool`) so **one single evaluator** executes grid tasks (`ConceptARC`), list/string tasks, relational queries, embodied `SimWorld2D` actions, and personal-agent tool calls.
  3. Provide lossless adapters converting existing `M125` `ProceduralSkill`s (`Seq([Call(...)])`) and `M125-6` `RelationalAbstraction`s (`And([RelMatch(...)])`) into `ConceptProgram`s — removing the hardcoded Level-2 Pass-3 cap cleanly.
  4. Extend `ThoughtIR` unfolding (`unfold_concept_program_for_listener`) so `If`, `RepeatUntil`, `Fallback`, `Map`, `Filter`, `Fold`, `RelMatch`, and nested `L1`/`L2`/`L3+` calls unfold cleanly into grounded `ThoughtNode`s (`0` raw unnamed ID leaks, ToM compression preserved).
- **Gate:** Bounded evaluator tests confirm termination on malicious loops/cycles (`max_iters`, `max_call_depth`, `max_eval_steps`), zero panics, CBOR v4 + WAL round-trip PASS, `ThoughtIR` unfolds nested `L3` `ConceptExpr` with `0` raw ID leaks and `>= 50%` ToM compression after naming, `0` regressions on `M125` & `M127`.

### `M128-2` — Pure-Rust Stitch-Style Subtree MDL Compressor & Semantic Admission Guard
- **Why:** Replace fixed `2..=3`-step linear window scanning with true **AST subtree anti-unification** so Sleep can invent higher-order abstractions (`λf. map(filter(xs, ...), f)`), branching routines (`If(test_fails, Fallback(...))`), and unbounded `L1 → L2 → L3+` relational rules — while strictly blocking `M127`-style degenerate macros.
- **Files:** `crates/neuroaxis-core/src/concept_program.rs`, `crates/neuroaxis-memory/src/lib.rs`, `crates/neuroaxis-workspace/src/engine.rs`.
- **Scope:**
  1. Implement pure-Rust **top-down branch-and-bound subtree anti-unification** (Stitch algorithm, Bowers et al. POPL 2023):
     - Given a bounded corpus of verified wake `ConceptExpr` traces (`M67` strictly excludes `is_imagination == true`), search candidate parameterized abstractions `λ?0..?k. body` ordered by an upper bound on compression utility.
     - Exact MDL objective:
       $$\Delta\text{MDL}(C) = \text{ast\_cost}(\mathcal{P}_{\text{before}}) - \text{ast\_cost}(\mathcal{P}_{\text{rewritten}}(C)) - \text{def\_cost}(C) > 0$$
       requiring support across `>= 2` distinct tasks.
  2. **4-Check Semantic Admission Guard (blocks `M127` empty-grid / junk macros):**
     - Reject any candidate whose structural signature is in `refuted_tombstones`.
     - Reject any candidate whose execution across its supporting tasks produces degenerate constant/empty/no-op outputs (`output == input` or constant output across distinct inputs).
     - Replay candidate on stored real traces to verify `0` immediate contradictions.
     - Mint a dual-faced `ConceptId` in `AssociativeMemory` (nameless + compositional `512d` embedding + `effect_delta_vec` + `DependsOn`/`Holonym` dependency edges) and **rewrite the trace corpus** using the new `ConceptId` so subsequent iterations compose `L2`, `L3`, `L4` organically.
- **Gate:** Compresses recurring parameterized subtrees (`Map`/`Filter`/`If`/multi-hop `RelMatch`) across `>= 3` abstraction levels (`max_level >= 3`); **`0` degenerate/constant/empty macros** admitted; **`0` junk concepts** on 20 random AST noise traces; `>= 20×` faster than naive exhaustive enumeration on 200 ASTs.

### `M128-3` — 5-Layer Self-Healing Repair, Refuted Tombstones & Dependency-Safe Cascade Eviction
- **Why:** Directly guarantees that **wrong or stale learned abstractions are safely fixable** without corrupting higher-level concepts or poisoning memory.
- **Files:** `crates/neuroaxis-core/src/concept_program.rs`, `crates/neuroaxis-memory/src/lib.rs`, `crates/neuroaxis-workspace/src/engine.rs`.
- **Scope:**
  1. **Bounded Counterexample Store:** Each `ConceptProgram` keeps `success_snapshots` and `counterexamples` (bounded ring, cap `16`, storing `(input_features/state, expected_outcome, actual_outcome, epoch)`). On runtime failure or `JEPA-2` NMI interrupt, log the counterexample immediately and lower `net_utility_score()`.
  2. **Surgical Sleep Repair (`repair_failing_programs_in_sleep`):**
     - For any `ConceptProgram` with `success_rate ∈ (0.20, 0.95)` and `>= 1` counterexample:
       - **Contrastive Precondition Specialization:** Find a discriminating predicate `P` holding on `success_snapshots` and failing on `counterexamples` → tighten `preconditions` with `P`.
       - **Conditional Branch Patching:** When a verified recovery trace exists for the failure case, patch body to `If(P, old_body, recovery_body)`.
     - **Regression Verification:** Re-run the patched `ConceptProgram` against *all* recorded `success_snapshots` AND `counterexamples`; promote to `AbstractionStatus::Patched` **only** if pass rate strictly improves with `0` regressions on prior successes.
  3. **Tombstones & Dependency-Safe Cascade Eviction:**
     - If repair fails or `success_rate < 0.50` after `>= 2` uses (or `Minton` pruning fires):
       - Record structural signature in `refuted_tombstones` (bounded LRU, cap `512`, persisted in CBOR) so Sleep never re-invents the same broken abstraction.
       - Traverse reverse dependency graph (`dependents(cid)`): **never orphan a parent!** In-place patches (`Patched`) keep the same `ConceptId` so `L2`/`L3` parents inherit fixes automatically; hard retirements (`Retired`) **cascade-demote** dependent `L2`/`L3` programs to `Provisional` (or retire if unrepairable).
  4. **Atomic `SleepRetentionGate` Rollback:** Snapshot `concept_programs`, `procedural_skills`, `relational_abstractions`, and `refuted_tombstones` inside `engine.rs`'s retention gate so failed sleep cycles roll back atomically.
  5. **Human-in-the-Loop Repair (`ThoughtIR` + `HumanDirect`):** Expose a clean command/API (`correct_abstraction(cid, guard_or_retract)`) so a user inspecting unfolded `ThoughtIR` can directly retract or add a guard to a bad abstraction.
- **Pre-Registered Gate (Adversarial Self-Healing Probe):**
  - Inject `10` over-generalized/buggy abstractions (missing edge-case guards) + `5` environment-shift regressions + `5` L2 parents calling broken L1 children:
  - **`>= 90%`** of over-generalized abstractions surgically repaired in Sleep with `100%` retention on prior successes.
  - **`100%`** of unrepairable abstractions cleanly retired + tombstoned (`0` re-inventions over `10` subsequent sleep cycles).
  - **`0` orphaned / broken `L2`/`L3` parents** after pruning or retirement.
  - Synthetic sleep drift triggers atomic `SleepRetentionGate` rollback with exact pre-sleep parity.

### `M128-4` — Closed-Loop `JEPA-2 ↔ ConceptExpr` Runtime & Live `CognitiveEngine` Integration
- **Why:** Turn `ConceptExpr` from a benchmark library into the **actual live executive loop** of `CognitiveEngine`, wrapped by `JEPA-2`'s Propose / Simulate / Monitor loop.
- **Files:** `crates/neuroaxis-workspace/src/{engine.rs,scientist.rs,planner.rs,system1.rs,daemon.rs}`.
- **Scope:**
  1. **Role 1 — Propose (Intuition):** Use `JEPA-2`'s `16`-slot workspace state + `512d` goal-delta (`Δz`) to rank Top-`K` `ConceptProgram`s (with stall fallback to full scan), eliminating the unguided macro overhead seen in `M127`.
  2. **Role 2 — Simulate (Mental Rollout):** Before executing side-effecting tool/motor steps in the real world, roll candidate `ConceptExpr` steps through `JEPA-2` (or domain sandbox) under `is_imagination = true` (`M67` strictly quarantined); reject plans predicting high pain, hazard contact, or excessive epistemic dispersion.
  3. **Role 3 — Monitor (Live Surprise & NMI):** While executing a `ConceptExpr`, feed step observations through `JEPA-2` / `Affect`; if `prediction_surprise` crosses threshold or an action fails, emit an NMI interrupt → invoke `Fallback` branch → log counterexample onto the active `ConceptId`.
  4. **Live Sleep & System-1 Distillation:** Wire `wake_program_traces`, `Stitch`-MDL compression, `repair_failing_programs_in_sleep`, and `invent_relational_abstractions_in_sleep` directly into `CognitiveEngine`'s live sleep cycle, and compile rock-solid high-utility `ConceptProgram`s (`uses >= 5`, `success_rate >= 0.95`) into read-only System-1 skills.
- **Pre-Registered Gate:** End-to-end live `CognitiveEngine` soak proves: (a) wake execution records verified traces, (b) live sleep organically mints `L1`/`L2` `ConceptProgram`s and patches a faulty one, (c) `JEPA-2` simulation rejects a hazardous candidate before execution (`0` hazard actions taken), (d) `M67` quarantine maintains `0` imagined-rollout memory leaks across `1,000` epochs, and (e) `eval --session data/sessions/live` stays `Composite 100.0 / 100.0`.

### `M128-5` — Multi-Domain Validation Under the 5-Pillar Brain Evaluation Charter
- **Why:** Prove the exact same `ConceptExpr` + Stitch-MDL + Self-Healing + `JEPA-2` loop generalizes across **three completely different domains** without domain-specific hacks, reported strictly in the **4-Column Charter format** ([EVAL_CHARTER.md](EVAL_CHARTER.md)).
- **Domains & Pre-Registered Targets (refined against `M128-0` Step-0 baselines):**
  1. **Domain A — `ConceptARC` (Pillar 1 External, `stratified-50-50` & `cross-group-12v4`, carried-forward `M127` Step-0 gates vs. [`data/baselines/m127_step0_concept_arc.json`](../data/baselines/m127_step0_concept_arc.json)):**
     - Unlocks compositional object groups (`Center`, `HorizontalVertical`, `Order`, `SameDifferent`, `FilledNotFilled`, `AboveBelow`) via `ConceptExpr` `Map`/`Filter`/`If`/`RelMatch` + `ProgramHost` visual/object atomics.
     - **`0` degenerate empty-grid macros**; **`Nodes <= 160` (`>= 25%` node reduction)** via `JEPA-2`/`512d` proposal with `0` `Grid@1` drop.
     - **`stratified-50-50` (`240` unseen test grids):** `TrainFit >= 30/80 (37.5%)`, **`Grid@1 >= 30.0%`**, **`Grid@2 >= 35.0%`**, `wake_sleep >= flat + 3.0 pp`.
     - **`cross-group-12v4` (`120` unseen-group test grids):** positive transfer (**`wake_sleep >= flat + 2.0 pp`**).
  2. **Domain B — DreamCoder-Style List/String Synthesis (Pillar 1 External):**
     - Same `ConceptExpr` AST & Stitch compressor (zero grid-specific code) solves deeper held-out tasks with `max_abstraction_level >= 3`, beating flat search by `>= +30 pp` under identical search budgets.
  3. **Domain C — Open-Book Personal Agent Workspace Sandbox (Pillar 4):**
     - `>= 30` evolving multi-step tool tasks (file search, edit, compiler/test verify, changing specs/stale facts, error recovery with `Fallback`).
     - Demonstrates measurable **cross-task speedup** (skills invented & repaired on Tasks `1–15` accelerate Tasks `16–30`), `100%` AGM retraction of obsolete facts, `$0` cloud cost, and direct comparison against a stateless local model control.

---

## Global Verification Gate (`M128` Closure)

Before closing `M128` and logging `D-135+` in `docs/JOURNAL.md`:
1. `cargo clippy --offline --workspace --all-targets -- -D warnings` — **0 warnings**.
2. `cargo nextest run --offline --workspace` — **100% pass** (including all 4 end-to-end cognitive invariant tests and `M67` quarantine tests).
3. **4-Column Charter Report ([EVAL_CHARTER.md](EVAL_CHARTER.md))** recorded in `docs/JOURNAL.md` across `ConceptARC`, List/String synthesis, Living Workspace Agent, and the Adversarial Self-Healing Probe (strictly separating raw `ThoughtIR` brain scores from Option 2 prose).
4. `neuroaxis-cli bench abstraction`, `bench scientist`, and `bench concept-arc` — **0 regressions** (and positive `ConceptARC` transfer on both splits).
5. `neuroaxis-cli eval --session data/sessions/live` — **`Composite 100.0 / 100.0`**, `quar_leaks = 0`, `prov_leaks = 0`, `0` frozen `.bpk` SHA-256 changes, `0` license violations (`cargo xtask audit-licenses`).
