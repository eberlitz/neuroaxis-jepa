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

## Architecture — Closed-Loop `JEPA-1 / JEPA-2 ↔ ConceptExpr` (Thinking → Concept → Reflex → Repair)

```mermaid
flowchart TD
  subgraph ENV["Sensors, Tools & Grounded Worlds (ConceptARC / Code / Files / SimWorld / MuJoCo)"]
    OBS["Live observations, tool outputs & verifiable feedback"]
  end

  subgraph S1["System 1 — JEPA-1 MOSAIC (Read-Only CPU, < 1 ms Reflexes — Invariant 3)"]
    REFLEX["Stage 3 Fast Path: fire automatized reflex chunk (zero planning/search)"]
    NMI["Stage 4 NMI: high surprise / pain / hazard -> wake System 2 (De-Automatize)"]
  end

  subgraph JEPA["System 2 — JEPA-2 World Model (16 slots, 512d) — 3 Roles"]
    PROP["1. Propose: rank Top-K relevant ConceptIds by 512d/slot intuition"]
    SIM["2. Simulate: roll candidate ConceptExpr (1-hop H-JEPA over L2+ concepts)"]
    MON["3. Monitor: track live prediction_surprise & Affect during execution"]
  end

  subgraph EXEC["Active Thought = Composed ConceptExpr Program (L0..Lk ConceptIds)"]
    RUN["Execute typed AST: Map / Filter / Fold / If / RepeatUntil / Fallback / RelMatch"]
    EMIT_ACT["Emit concrete actions: grid ops, shell/file/code tools, motor commands"]
    EMIT_IR["Emit ThoughtIR (ToM-unfolded AST) -> Option 2 / M126 Option 1 Broca -> Text"]
    FAIL["On step failure or NMI: trigger Fallback + log Counterexample"]
  end

  subgraph SLEEP["Sleep — Stitch-MDL, Self-Healing & Safe JEPA Distillation"]
    STITCH["Stitch-style subtree anti-unification (ΔMDL > 0 + non-degeneracy check)"]
    REPAIR["Surgical Repair: contrastive success-vs-counterexample precondition/If patch"]
    EVICT["Tombstones + dependency-safe cascade demotion + SleepRetentionGate rollback"]
    MINT["Mint / refine Dual-Faced ConceptId (ConceptProgram AST + 512d recognition vec)"]
    DISTILL["Automatize mastered ConceptPrograms (R-075 >=50% real floor): -> JEPA-1 reflexes & JEPA-2 1-hop H-JEPA"]
  end

  OBS --> REFLEX
  REFLEX -->|"low surprise (expected)"| EMIT_ACT
  REFLEX -->|"unexpected / pain"| NMI
  NMI -->|"drop back to explicit ConceptExpr"| PROP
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
  RUN -->|"verified real traces + S2 demos (M67)"| STITCH
  FAIL -->|"counterexample snapshots"| REPAIR
  STITCH --> MINT
  REPAIR --> MINT
  REPAIR --> EVICT
  MINT -.->|"L_{k+1} primitives available next wake"| PROP
  MINT -->|"uses >= K, success >= 95%"| DISTILL
  DISTILL -.->|"safe sleep-compiled reflex update"| REFLEX
  DISTILL -.->|"1-hop temporal jump + sharper Top-K"| SIM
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
| `M128-0` | Step 0 | **Done (`D-135`)** | Verified paper registry (`R-287`..`R-292`: `ConceptARC`, `Chollet 2019`, `Alford`/`LILO`/`LambdaBeam` counterpoints, `Stitch` POPL 2023, `Metagol` ILP, `Behavior Trees`); locked Step-0 baselines: `data/baselines/m127_step0_concept_arc.json` (`17.5% Grid@1`), `data/baselines/m128_step0_list_string.json` (`train=14/20`, `eval=4/20 (20.0%)`, `374.1` nodes), and `data/baselines/m128_step0_workspace_agent.json` (`p1=15/15 p2=15/15`, `p2_cost=15.3`) |
| `M128-1` | Phase 1 | **Done (`D-135`)** | `crates/neuroaxis-core/src/concept_program.rs`: `ConceptExpr`/`ConceptProgram`/`ConceptProgramLibrary` (zero `burn` deps, zero panics), bounded total evaluator (`max_eval_steps`, `max_call_depth`, `max_list_len`, `max_iters`), `ProgramHost` trait, lossless `M125` `ProceduralSkill`/`RelationalAbstraction` adapters, recursive ToM-gated `ThoughtIR` unfolding (`0` raw ID leaks, `>= 50%` compression), and additive CBOR v4 + WAL persistence (`M67` quarantine enforced) |
| `M128-2` | Phase 1 | **Done (`D-135`)** | Pure-Rust **Stitch-style** top-down branch-and-bound subtree anti-unification compressor (closed-abstraction `hole_bound_vars` + De Bruijn shift) + 4-check semantic admission guard (`tombstone`, `non-degeneracy`, `zero-contradiction replay`, `dual-faced mint + rewrite`): `max_abstraction_level >= 3`, `0` noise junk, `>= 20×` pruning speedup on `200` ASTs (`20 ms`), `list-string` `+10.0 pp` (`20.0% -> 30.0%`, `-48.6` nodes), `workspace-agent` `p2_cost 15.3 -> 8.7 (-43.8%)` |
| `M128-3` | Phase 2 | **Done (`D-136`)** | 5-layer self-healing engine (`concept_program.rs` + `neuroaxis-memory` + `engine.rs` + `bench self-healing`): `10/10 (100.0%)` over-generalized repaired (`pre=5, if=5`), `prior_retention=100.0%`, `5/5` unrepairable retired+tombstoned, `reinventions_10_cycles=0`, L2 cascade safety (`inherited=2, fallback_survived=1, cascade_retired=2, orphaned_broken=0`), `rollback_parity=true`, `human_direct=true`, `raw_id_leaks=0` (`28.4 ms`) |
| `M128-4` | Phase 2 | **Done (`D-136`)** | Closed-loop `concept_runtime.rs` + `engine.rs` (`JEPA-1` / `JEPA-2` Propose / Simulate / Monitor + Sleep automatization `R-075 >= 50%` real floor + 1-hop `H-JEPA` + NMI de-automatization -> counterexample -> Sleep repair -> re-distilled `< 1 ms` reflex + `0` wake weight writes + `0` `M67` leaks across `1,000` imagined ticks) |
| `M128-5` | Phase 3 | **Done — Honest Charter Partial (`D-136`)** | **Domain B (`list-string`) PASS:** **`+50.0 pp`** (`20.0% -> 70.0%`), **`max_lvl=3`**, `nodes -161.9`, `tom_comp=91.7%`, `noise=0/20`, `cbor_v4=PASS`. **Domain C (`workspace-agent`) PASS:** `p1=15/15 p2=15/15`, `stale_retract=100.0%` vs `stateless_control=0.0%`, `p2_cost 15.3 -> 2.0 (-86.9%)`, `healed=1`, `cbor_v4=PASS`. **Domain A (`ConceptARC`, `58` general ops, `0` degenerate macros, `CBOR v4 PASS`):** `stratified-50-50` `16.2% / 17.1%` (`Nodes 215.1`), `cross-group-12v4` `24.2% / 25.8%` (up from `21.7%` `D-134`); multi-arg object-graph DSL ceiling deferred cleanly to **`M129`** |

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

### `M128-4` — Closed-Loop `JEPA-1 / JEPA-2 ↔ ConceptExpr` Runtime, Skill Automatization & NMI De-Automatization
- **Why:** Turn `ConceptExpr` from a benchmark library into the **actual live executive loop** of `CognitiveEngine`, AND close the biological **Thinking → Concept → Neural Reflex → Repair** cycle: novel problems start as deliberate `ConceptExpr` reasoning, compress into `ConceptId`s, and once mastered **distill during Sleep into `< 1 ms` `JEPA-1` / System-1 reflexes and 1-hop `JEPA-2` (`H-JEPA`) jumps** — while preserving Invariant 3 (**zero live weight mutation in System 1 during Wake**).
- **Files:** `crates/neuroaxis-workspace/src/{engine.rs,scientist.rs,planner.rs,system1.rs,jepa1.rs,plasticity.rs,daemon.rs}`.
- **Scope:**
  1. **Role 1 — Propose (Intuition):** Use `JEPA-2`'s `16`-slot workspace state + `512d` goal-delta (`Δz`) to rank Top-`K` `ConceptProgram`s (with stall fallback to full scan), eliminating the unguided macro overhead seen in `M127`.
  2. **Role 2 — Simulate (Mental Rollout / `H-JEPA`):** Before executing side-effecting tool/motor steps in the real world, roll candidate `ConceptExpr` steps through `JEPA-2` (or domain sandbox) under `is_imagination = true` (`M67` strictly quarantined); reject plans predicting high pain, hazard contact, or excessive epistemic dispersion.
  3. **Role 3 — Monitor (Live Surprise & NMI De-Automatization):** While executing either a `JEPA-1` reflex or a `ConceptExpr`, feed step observations through `JEPA-2` / `Affect`; if `prediction_surprise` or pain spikes:
     - **De-automatize:** NMI preempts `JEPA-1` and hands control back to System 2's underlying explicit **`ConceptProgram`** (never lost after compilation!), invokes `Fallback` or deliberate repair, and records the counterexample onto the active `ConceptId`.
  4. **Stage 3 — Sleep Automatization (`ConceptProgram → JEPA-1 & JEPA-2` Distillation):**
     - **Online Wake Capture (Invariant 3 safe):** Verified `ConceptProgram` executions stream `(state_z, goal_z, concept_id, action_chunk, next_state_z)` triples into `S2DemonstrationBuffer` / `HIRO` buffer with **zero** live weight writes to `JEPA-1` / `System1Runtime`.
     - **Sleep Distillation into `JEPA-1` (`MOSAIC` / `System 1`):** Once a `ConceptProgram` is battle-tested (`status ∈ {Verified, Patched}`, `uses >= 5`, `success_rate >= 0.95`, `0` open counterexamples), Sleep distills its policy into read-only `JEPA-1` `MOSAIC` micro-experts / `Director` goal codes — using the executable `ConceptProgram` to augment real episodes with clean synthetic variations strictly inside the **`R-075` `>= 50%` real-data floor** — so next Wake executes the routine as a **`< 1 ms` CPU reflex** with zero planning.
     - **Sleep Distillation into `JEPA-2` (`H-JEPA` Temporal Abstraction):** Train `JEPA-2` on `(z_before, ConceptId(#L2)) -> z_after` pairs so `JEPA-2` learns to predict an entire `L2+` macro's end-state in **one latent hop** and improves Top-`K` proposal accuracy for `#L2`.
     - **Atomic Safety Guard:** Wrap all Sleep `JEPA-1` / `JEPA-2` distillation + `Stitch`-MDL + `repair_failing_programs_in_sleep` inside **`SleepRetentionGate`** so any regression on held-out anchor reflexes or world-model predictions rolls back cleanly.
- **Pre-Registered Gate:** End-to-end live `CognitiveEngine` soak proves:
  1. Wake execution records verified traces & `S2` demos with **`0` wake weight writes to `System1`/`JEPA-1`** (Invariant 3).
  2. Live Sleep organically mints `L1`/`L2` `ConceptProgram`s, patches a faulty one, and distills a mastered `ConceptProgram` into `JEPA-1` so repeat unseen-state triggers fire via **`< 1 ms` System-1 reflex** (`>= 10×` latency speedup vs. System-2 planning).
  3. **NMI De-Automatization probe:** Inject an environment shift / obstacle mid-reflex → NMI fires immediately, hands back to `#L2`'s explicit `ConceptProgram` + `Fallback`, logs the counterexample, surgically patches `#L2` in Sleep, and re-distills the fixed reflex with `0` regressions on prior tasks.
  4. `JEPA-2` simulation rejects a hazardous candidate before execution (`0` hazard actions taken) and `1`-hop `L2` latent prediction beats naive `copy_last`.
  5. `M67` quarantine maintains `0` imagined-rollout memory leaks across `1,000` epochs, and `eval --session data/sessions/live` stays `Composite 100.0 / 100.0`.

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
