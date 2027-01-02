# Milestone `M149` — Dynamic Agent-Harness Plug-In (`T3 Code` / `ACP` / `MCP` / OpenAI `tool_calls`), Emergent `ConceptExpr` Tool Workflows & Epistemic Subagent Unplugging

> **Status (`2027-01-02`, Planned — Phase B/C Bridge, `100%` Pure-Rust `--offline` / `0` New Cargo Crates):** Complete specification for plugging `neuroaxis` into external agent harnesses (**T3 Code**, **Hermes**, **OpenCode**, and any MCP `2024-11-05` or OpenAI tool-calling host) with **zero hardcoded tools**, **zero hardcoded coding/agent state machines**, **Invariant-4-clean epistemic tool/subagent selection**, **`M62`/`M67`/`M114` provenance quarantine**, **Sleep Distillation ("unplugging the training wheels")**, and **domain-disjoint `realizer_lora_toolcall.bpk` JSON lowering (`0.00` trunk drift)**.
>
> **Subsumption & Zero-Retrocompatibility (`AGENTS.md` Invariant 6):**
> - **Folds & Supersedes `M89` (`ROADMAP.md`):** Replaces `M89`'s bespoke `LlmTalkerBridge` HTTP feature flag with universal dynamic epistemic tool perception (`search_web`, `delegate_task` targeting local `Qwen`/Lemonade or frontier `Claude`/`Gemini` via T3 Code / MCP), while preserving and strengthening `M89`'s 5-arm amplification benchmark with a mandatory **Phase-2 Sleep Unplugging (`>= 70%` delegation-rate decay)** gate.
> - **Deletes Legacy Invariant-4 Wart in `M43` Tool Selector:** Removes `affect_pain` and `affect_overload` parameters from `ActiveInferenceToolSelector::{evaluate_efe, decide_and_execute}` (`crates/neuroaxis-workspace/src/reasoning.rs:3689-3771`) and `CognitiveEngine::decide_and_invoke_tool` (`crates/neuroaxis-workspace/src/engine.rs:972-988`), achieving compile-time `affect_reads == 0` in tool/subagent planning while keeping resource/overload throttling strictly at the `M68` daemon/NMI scheduling boundary (`daemon.rs::sync_daemon_system1_and_nmis`).
>
> **Dependency Ordering:**
> - **`M149-0..2` (`100%` Pure-Rust CPU, `$0` GPU, `0` `.bpk` writes):** Step-0 harness benchmark, Invariant-4 selector cleanup, additive `ThoughtNode::ToolCall`, Plane-3 `ToolSchemaBank`, pure-Rust `McpProgramHost`, developmental 4-stage `ConceptExpr` workflow induction, and `M128-3` `v1 -> v2` schema self-healing. **Runnable immediately in parallel with `M146-2..4`.**
> - **`M149-3` (`< 30 min` local Strix Halo `gpu-dev` `r=8..16` LoRA, `~3.9–7.9 MiB`):** Trains domain-disjoint hot-swapped `realizer_lora_toolcall.bpk` on frozen `thought_realizer_136m_m138.bpk` (`sha256 = e27e12c6...`, explicitly untouched by `M146`). **Runnable in parallel with `M146-2..4`.**
> - **`M149-4..5` (`100%` CPU + local/mock harness endpoints):** Epistemic `search_web` / `delegate_task` gating, anti-laziness proof, Sleep unplugging benchmark, inbound OpenAI `tools`/`tool_calls` (`/v1/chat/completions`), and `neuroaxis-cli acp` T3 Code bridge. **Depends on `M146-4`** (consumes `JEPA-2 Core v3`'s orthogonal `epistemic_ignorance` decoupled from `aleatoric_spread`) and **feeds directly into `M76c` Release Pack v2**.

---

## 0. Crate-Boundary & Offline Dependency Audit (`--offline`, `0` New Crates)

Every component respects `AGENTS.md` workspace boundaries and builds 100% offline using existing `Cargo.toml` dependencies:

| Crate | Allowed Existing Deps | `M149` Scope & Hard Guardrails |
|---|---|---|
| `neuroaxis-core` | `serde`, `serde_json` (**`0` `burn`, `0` `image`**) | Additive `ThoughtSpeechAct::EmitToolCall`, `SpeakAct::EmitToolCall`, `ThoughtNode::ToolCall`, `ToolArgBinding`, `ToolArgValueKind` (`thought_ir.rs`); pure domain types `ToolParamSpec`, `ToolEffectClass`, `ToolCostPrior`, `ToolSchemaDigest`. **Zero `crate::affect` imports in tool/epistemic modules.** |
| `neuroaxis-memory` | `neuroaxis-core`, `serde`, `serde_json`, `ciborium`, `thiserror` (**`0` `burn`, `0` `image`**) | Detached Plane-3 `ToolSchemaBank` (`tool_schema.rs`) with additive `#[serde(default)]` CBOR v4 persistence, parameter-role `ConceptId` bindings, schema-version diffing, and `BeliefScope::Agent(tool_cid)` + `RelationSource::ThoughtHypothesis` provenance quarantine. |
| `neuroaxis-grounding` | `neuroaxis-core`, `burn`, `serde`, `serde_json` | Reuses existing `ThoughtRealizerPrefixLM` and `RealizerLoraPack` (`prefix_realizer.rs`) for `realizer_lora_toolcall.bpk` (`0` trunk layout changes). |
| `neuroaxis-workspace` | `std` (`process::Command`, `os::unix::net::UnixStream`, `net::{TcpListener, TcpStream}`, `io`, `thread`, `sync::mpsc`), `burn`, `serde`, `serde_json`, `ciborium`, `thiserror` | `McpClient` + `McpProgramHost` (`mcp_client.rs`), Invariant-4-clean `EpistemicToolSelector` (`reasoning.rs` / `tool_harness.rs`), `ToolCycleMonitor` + hot-swapped `"toolcall"` LoRA dispatch (`dedicated_realizer.rs`), OpenAI `tools`/`tool_calls` round-trip (`web_cockpit.rs` + `ipc.rs`), and `AcpHarnessBridge` (`acp_bridge.rs`). |
| `neuroaxis-cli` | `neuroaxis-workspace`, `neuroaxis-core` | `neuroaxis-cli acp` stdio subcommand (`main.rs`, `runtime.rs`), `neuroaxis-cli train realizer-toolcall`, and `neuroaxis-cli bench dynamic-harness`. |

---

## 1. Innate vs. Learned Litmus Check (`.agents/rules/innate_vs_learned.md`)

Before adding any protocol or execution primitive, every `M149` mechanism is audited against `.agents/rules/innate_vs_learned.md` and `AGENTS.md` Invariants 1–9:

| Mechanism / Capability | Classification | Justification & Anti-Crutch Enforcement |
|---|---|---|
| JSON-RPC 2.0 (`MCP` / `ACP`) & OpenAI `tool_calls` wire framing, timeouts, and `ProgramHost::call_primitive` I/O | **Innate Substrate** | Domain-general sensorimotor transport (analogous to retinal/cochlear framing or UDP `body-bridge`); carries zero task logic or tool names. |
| Detached Plane-3 `ToolSchemaBank` & deterministic JSON-Schema structural type check (`ToolCycleMonitor`) | **Innate Substrate** | Plane-3 incompressible surface memory (mirroring `TextDetailBank` `M41` and `VisualDetailBank` `M92`) + boundary motor-syntax check (mirroring `M143-3` `MouthCycleMonitor`); prevents malformed wire packets without deciding *which* tool or *what* semantic plan to run. |
| `EpistemicToolSelector` EFE equation, `M62` Jøsang trust algebra (`SubjectiveOpinion`), & `M67`/`M114` provenance quarantine | **Innate Substrate** | Universal metacognitive & source-monitoring law (`R-119`, `R-120`); contains zero tool-name strings and zero `AffectModule` reads (Invariant 4). |
| `Stitch` MDL subtree compression, `M148-2` counterfactual twin gate, `M128-3` 5-layer repair, & Minton utility pruning | **Innate Substrate** | Universal Wake/Sleep program-library maintenance (`concept_program.rs`). |
| **Tool affordance grounding & selection** (*which tool solves which subgoal*) | **Strictly Learned** | Tools bind dynamically from `tools/list` descriptions into `512d` `ConceptId`s + `HopfieldStepBank` `(pre_512d, tool_cid) -> delta_512d` exemplars. **Forbidden:** `match tool.name.as_str() { "read_file" => ... }` or hardcoded tool taxonomies. |
| **Multi-step coding & agent workflows** (*explore $\to$ read $\to$ edit $\to$ test $\to$ debug $\to$ retry*) | **Strictly Learned** | Induced online as `ConceptExpr` trees (`Seq`, `Compose`, `If`, `RepeatUntil`, `Fallback`) via `M145` Hydra $K=4$ `CognitiveBlackboard` + Sleep `Stitch` MDL. **Forbidden:** hand-coded Rust FSMs or fixed `Locate -> Patch -> Verify` pipelines. |
| **Epistemic vs. mutating tool role & source reliability** (*is this tool a read-only external oracle? is it trustworthy?*) | **Strictly Learned / Inferred** | Inferred from JSON schema properties + observed wake execution effects (zero workspace handle mutation + external latency/text return $\to$ `ToolEffectClass::EpistemicExternal`) and tracked online per tool/subagent via `AgentTrustProfile` (`1.5×` asymmetric refutation penalty). **Forbidden:** hardcoding `"search_web"` or `"delegate_task"` identifiers in Rust. |
| **Schema migration across breaking tool updates (`v1 -> v2`)** | **Strictly Learned (Sleep Self-Healing)** | Repaired in Sleep via `512d` parameter-role `ConceptId` re-alignment and `M128-3` `If`/`Fallback` patching against wake `io_samples`. **Forbidden:** manual parameter alias tables (`"path" == "file_path"`). |
| **Process-6 `<ir> (tool-call ...) </ir> -> JSON` syntax lowering** | **Strictly Learned (`realizer_lora_toolcall.bpk`)** | Learned by `136.5M` `ThoughtRealizerPrefixLM` (`r=8..16` LoRA) on `>= 40%` Jabberwocky nonce tools/keys + Plane-3 `VerbatimCopyTarget` pointer-copying. **Forbidden:** hardcoded per-tool Rust `serde_json::json!` serializers bypassing `ThoughtIR` / Broca on open-ended cognitive turns. |
| **When to stop delegating to external LLMs/search ("Unplugging")** | **Strictly Emergent** | Emerges automatically as Sleep graduates verified `ThoughtHypothesis` facts and `ConceptProgram`s into `AssociativeMemory`, shrinking `M146-4` `epistemic_ignorance` below the delegation EFE threshold. |

---

## 2. System Architecture

```mermaid
flowchart TD
  subgraph Harness["External Agent Harnesses (T3 Code / Hermes / OpenCode / MCP Servers)"]
    MCP["Outbound MCP Servers (stdio / Unix socket: tools/list, tools/call)"]
    ACP["Inbound T3 Code ACP Client (neuroaxis-cli acp JSON-RPC 2.0 stdio)"]
    OAI["Inbound OpenAI Harness (POST /v1/chat/completions tools + role:tool)"]
  end

  subgraph Percept["3-Plane Dynamic Tool Perception & Provenance"]
    P1["Plane 1: ContextualTextEncoder v2 (512d Tool & Param-Role ConceptIds)"]
    P3["Plane 3: Detached ToolSchemaBank (Exact JSON Schema, Hash, Cost/Effect Priors)"]
    QM["M62/M67/M114 Quarantine (BeliefScope::Agent + AgentTrustProfile + ThoughtHypothesis)"]
  end

  subgraph Brain["System-2 Cognitive Core (0 LLM, 0 Affect Reads in Policy/Planner)"]
    BB["M145 Hydra K=4 CognitiveBlackboard + JEPA-2 Core v3 + HopfieldStepBank"]
    EFE["EpistemicToolSelector (M146-4 epistemic_ignorance + Trust-Discounted EIG - Tariff)"]
    LIB["Unified ConceptProgramLibrary (Seq / If / RepeatUntil / Fallback / Compose)"]
    SLP["Sleep Loop: Stitch MDL + M148-2 Counterfactual Twin Gate + M128-3 v1->v2 Repair + Unplugging Distillation"]
  end

  subgraph Mouth["Process-6 Broca Serialization (CpuQ8, 0.0 MiB VRAM)"]
    IR["Additive ThoughtNode::ToolCall (SpeakAct::EmitToolCall S-expr)"]
    RLZ["136.5M ThoughtRealizerPrefixLM + Hot-Swapped realizer_lora_toolcall.bpk"]
    MON["Plane-3 VerbatimCopyTarget + <1ms ToolCycleMonitor (JSON Schema Gate)"]
  end

  MCP -->|"tools/list"| P1
  MCP -->|"tools/list"| P3
  ACP -->|"session tools + prompts"| P1
  ACP -->|"session tools"| P3
  OAI -->|"tools: [...]"| P1
  OAI -->|"tools: [...]"| P3

  P1 --> BB
  P3 --> MON
  BB --> EFE
  LIB --> BB
  BB --> LIB
  EFE -->|"EmitToolCall"| IR
  IR --> RLZ
  RLZ --> MON
  MON -->|"tools/call or tool_calls"| MCP
  MON -->|"tool_call update"| ACP
  MON -->|"finish_reason: tool_calls"| OAI

  MCP -->|"SensoryFrame (tool_obs)"| QM
  ACP -->|"tool result"| QM
  OAI -->|"role: tool"| QM
  QM -->|"Verified / Quarantined Evidence"| BB
  QM -->|"Oracle-Verified Graduation"| SLP
  SLP -->|"Distilled Facts & Healed Programs"| LIB
```

### 2.1 Dynamic Tool Discovery & Detached Plane-3 `ToolSchemaBank`

1. **Zero-Hardcoding Tool Binding (`Plane 1` $\leftrightarrow$ `Plane 3`):**
   - Whenever `McpClient` receives `tools/list` (or `notifications/tools/list_changed`) or an inbound OpenAI/ACP turn advertises `tools: [...]`, each tool definition `(server_id, name, description, input_schema)` is processed without any hardcoded name table:
     1. **Plane-1 `512d` Affordance & Parameter-Role Grounding:** `ContextualTextEncoder v2` encodes `(description, param_descriptions)` into the isotropic `512d` hub, minting or resolving a tool `ConceptId` in `AssociativeMemory` (binding `name` in the surface lexicon) and binding each JSON property `(prop_name, prop_description, prop_type)` to a parameter-role `ConceptId`.
     2. **Liveness Registration (`M62` `SelfModel`):** Updates `SelfModel::set_capability(format!("tool:{server_id}:{name}"), active, epoch, detail)` (`crates/neuroaxis-core/src/epistemic.rs:297`), so offline/disconnected MCP servers immediately trigger calibrated `KnowDoAbstain::Abstain` rather than dead calls.
     3. **Detached Plane-3 `ToolSchemaBank` (`crates/neuroaxis-memory/src/tool_schema.rs`):**
        ```rust
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
        pub enum ToolEffectClass {
            /// Read-only local inspection (e.g., reading a file/outline/status; zero state mutation).
            #[default]
            LocalObserver,
            /// Local state mutator or executable oracle (e.g., file write, compiler/test runner).
            LocalMutatorOrOracle,
            /// High-cost external epistemic lookup or subagent query (e.g., web search, delegate_task).
            EpistemicExternal,
        }

        #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
        pub struct ToolCostPrior {
            #[serde(default)]
            pub mean_latency_ms: f32,
            #[serde(default)]
            pub base_cost: f32,
            #[serde(default)]
            pub external_delegation_tariff: f32,
            #[serde(default)]
            pub observed_calls: u32,
        }

        #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
        pub struct ToolSchemaEntry {
            pub concept_id: ConceptId,
            pub server_id: String,
            pub canonical_name: String,
            pub schema_hash: u64,
            pub version_epoch: u64,
            #[serde(default)]
            pub required_params: Vec<String>,
            #[serde(default)]
            pub properties: BTreeMap<String, ToolParamSpec>,
            /// Maps exact JSON property key -> 512d semantic parameter-role ConceptId (enables v1->v2 healing).
            #[serde(default)]
            pub param_role_concepts: BTreeMap<String, ConceptId>,
            #[serde(default)]
            pub raw_json_schema: serde_json::Value,
            #[serde(default)]
            pub effect_class: ToolEffectClass,
            #[serde(default)]
            pub cost_prior: ToolCostPrior,
            #[serde(default)]
            pub agent_id: ConceptId,
            #[serde(default)]
            pub superseded_by: Option<ConceptId>,
        }
        ```
   - **Emergent `ToolEffectClass` Inference (Zero String-Matching on `"search_web"` / `"delegate_task"`):**
     - Initial prior is inferred structurally from `512d` description cosine to grounded `AssociativeMemory` action categories (*remote/network/agent query* vs. *local read* vs. *write/execute*) + MCP `ToolAnnotations` (`readOnlyHint`, `destructiveHint`, `openWorldHint` when provided by MCP `2024-11-05+`), and updated online from observed execution postconditions (local filesystem/workspace digest unchanged + high latency / multi-paragraph external prose $\to$ `ToolEffectClass::EpistemicExternal`).

2. **Re-Entrant Tool Execution (`McpProgramHost` implementing `ProgramHost`):**
   - `McpProgramHost` (`crates/neuroaxis-workspace/src/mcp_client.rs`) implements `neuroaxis_core::ProgramHost` (`crates/neuroaxis-core/src/concept_program.rs:962-1012`):
     - `call_primitive(&mut self, op: ConceptId, args: &[ConceptValue]) -> Result<ConceptValue, EvalFailure>`:
       - Resolves `op` in `ToolSchemaBank`, maps `args` (`ConceptValue::{Str, Int, Bool, List, Concept, Handle}`) onto `param_role_concepts`, constructs `ThoughtNode::ToolCall`, lowers to schema-checked JSON via `DedicatedNeuralRealizer` (`toolcall` LoRA + `ToolCycleMonitor`), and executes `tools/call`.
       - Wraps the returned payload (`content`, `isError`, `elapsed_ms`) into a `SensoryFrame` (`ModalityId("tool_obs")`):
         - Real execution: `is_imagination = false`; Plane-3 `TextDetailBank` captures exact paths, identifiers, line spans, and diagnostics; updates `HopfieldStepBank` pure-delta `(pre_state_512d, op) -> post_state_512d` (`M129k` / `M141`).
         - Mental rollout (`JEPA-2` lookahead): `is_imagination = true` (`M67` strictly blocks `McpClient` network/disk I/O and predicts latent postcondition $\hat{S}_{t+1}$ in memory, `0` leaks).
       - If `isError == true` or JSON-RPC returns an error (`-32601` / `-32602` / non-zero exit status), records the diagnostic observation in foveated working memory and returns `Err(EvalFailure::HostError(code_and_summary))` so enclosing `ConceptExpr::Fallback` / `If` / `RepeatUntil` branches execute immediately.

---

### 2.2 Emergent, Self-Adapting, Sleep-Improved Workflows (`ConceptExpr` + Developmental Curriculum)

1. **Cooperative Workflow Proposal (`JEPA-2` + `HopfieldStepBank` + `M145` Hydra $K=4$ `CognitiveBlackboard`):**
   - Multi-step coding and personal-agent tasks are synthesized online as `ConceptExpr` programs (`Seq`, `Compose`, `If`, `RepeatUntil { max_iters }`, `Fallback`) over dynamically perceived tool `ConceptId`s:
     - **Peer 0 (`HopfieldDelta`):** retrieves 1-shot step & L1/L2 macro candidates from `HopfieldStepBank` via leave-self-out CSLS (`R-364`, `R-366`).
     - **Peer 1 (`SubgoalWitness`):** decomposes compound goals (e.g., *localize failing contract $\to$ inspect superseding spec $\to$ edit $\to$ run verifier*) via `S2GoalStack` & `FoveatedCodeWorkspace` (`MAX_FOVEA_SLOTS = 16`).
     - **Peer 2 (`HebbianPrecedes`):** follows learned `SemanticRelationKind::Precedes` tool-transition chains (`M129k`).
     - **Peer 3 (`StructuralSymmetry` / Recovery):** synthesizes `Fallback` and `If` diagnostic recovery branches when a step returns `EvalFailure` or `ContradictionFlag`.
   - Every intermediate state posted to `CognitiveBlackboard` carries a mandatory `VerificationProof` (`OracleVerified`, `ExecutionExact`, `MonotoneProgress`, or `AgmSupersession` — `crates/neuroaxis-workspace/src/blackboard.rs:64-75`) with **zero free-form prose peer chatter** (`R-381` `MAST`).

2. **Sleep Compression, Counterfactual Twin Vetting & `v1 -> v2` Self-Healing:**
   - **Stitch MDL + `M148-2` Counterfactual Twin Gate (`passes_counterfactual_twin_gate`):**
     - Verified wake tool traces (`is_imagination == false`) enter `Stitch` (`StitchConfig`, `concept_program.rs:2867`).
     - `McpProgramHost::passes_counterfactual_twin_gate` (`concept_program.rs:1004-1011`) rejects Clever-Hans straight-line macros (e.g., unconditionally patching/committing without checking verifier output or superseding docs) by replaying minimally perturbed **1-condition counterfactual twin traces** (toggling `verifier_exit_code: 0 -> 1`, `file_moved: false -> true`, or `changelog_supersedes: false -> true`): any candidate workflow containing conditional/verification affordances that fails to alter its branch/output across the twin pair is rejected before minting (`R-386`).
   - **`M128-3` 5-Layer Schema-Evolution Self-Healing (`v1 -> v2`):**
     - When an external tool updates (`schema_hash_v1 != schema_hash_v2`: e.g., parameter rename `symbol -> qualified_name`, added required parameter `format`, or 1-tool-to-2-tool split `modify_file` $\to$ `read_span` + `apply_hunk`):
       1. **Layer 1 (NMI De-Automatization):** `EvalFailure::HostError("-32602 InvalidParams")` or `schema_hash` mismatch fires an NMI demoting any compiled System-1 reflex back to System-2 deliberation.
       2. **Layer 2 (Parameter-Role Rebinding):** Matches the old `ToolSchemaEntry::param_role_concepts` (`512d`) to the new `v2` properties via cosine/CSLS similarity in `AssociativeMemory`, repairing renamed arguments with zero hardcoded alias rules.
       3. **Layer 3 (Structural Branch / Subsequence Repair):** If `T_v1` was retired/split, searches `HopfieldStepBank` for a `1–2` tool sequence matching `T_v1`'s `512d` postcondition delta, wraps or replaces the call (`Fallback` / `Seq`), and verifies `0` regressions on stored wake `io_samples` (`RepairConfig`, `concept_program.rs:2286`).
       4. **Layer 4 (Tombstone & Cascade Demotion):** Unrepairable programs are retired into `refuted_tombstones` (`0` repeated re-inventions), cascade-demoting unguarded L2+ callers (`expr_guards_concept_with_fallback`, `concept_program.rs:2338`).
       5. **Layer 5 (Transparent `ThoughtIR` Human Override):** Supports `HumanProgramCorrection` (`AddGuard`, `PatchBranch`, `Retract`).
   - **Minton Utility Pruning (`R-130`, `R-326`, `R-131`):** Sleep retires any workflow whose empirical wall-time + step savings fall below `deliberation_cost_eta` matching overhead.

3. **Cold-Start Mitigation Without Hardcoding — 4-Stage Developmental Tool Curriculum:**
   - Respecting `M69` (`D-077`, `R-196`: static text-length sorting is null, whereas hierarchical action composition requires bottom-up L1 primitives before L2/L3 search `R-129`/`R-306`), `neuroaxis` bootstraps general tool-use motor competence in a deterministic pure-Rust sandboxed curriculum using **randomized/nonce tool names across episodes** (so only `512d` functional affordances and `ConceptExpr` control structures transfer, never tool names):
     - **Stage D1 (Single-Tool Affordances):** 1-step observe/query/verify primitives $\to$ grounds `HopfieldStepBank` `(goal_delta, tool_desc) -> effect_delta`.
     - **Stage D2 (2–3 Step `Seq` / `Compose` Chains):** Discover-then-read and edit-then-test pairs $\to$ Sleep 1 mints L1 `ConceptProgram`s (`ΔMDL > 0`).
     - **Stage D3 (Failure Recovery `If` / `Fallback` / `RepeatUntil`):** Compiler diagnostics, moved files, and stale docs superseded by newer notes $\to$ Sleep 2 mints counterfactual-twin-vetted L2 recovery programs (`max_iters <= 4`).
     - **Stage D4 (`v1 -> v2` Schema Drift & Calibrated Abstention/Delegation):** Live tool signature mutations + unanswerable/external gaps $\to$ validates `M128-3` repair and `EpistemicToolSelector`.

---

### 2.3 Epistemic Tool Use, Subagent Delegation (`search_web` & `delegate_task`), Anti-Laziness & Sleep Unplugging

1. **Invariant-4 Audit & `EpistemicToolSelector` Cleanup (`affect_reads == 0`):**
   - **Trap Audited:** Legacy `ActiveInferenceToolSelector::evaluate_efe` (`reasoning.rs:3689-3711`) and `CognitiveEngine::decide_and_invoke_tool` (`engine.rs:972-988`) accepted `affect_pain` and `affect_overload` from `self.affect.last_snapshot()`. Passing `AffectModule` state into tool/planner EFE violates `AGENTS.md` Invariant 4 (*"policies, specialists and planners must never read those meta-parameters or affect internals"*).
   - **Clean Resolution (Invariant 6):** Delete `affect_pain` and `affect_overload` from tool EFE completely. Compute/VRAM overload throttling stays strictly at the `M68` daemon/System-1 NMI scheduler layer (`daemon.rs::sync_daemon_system1_and_nmis`), while `EpistemicToolSelector` in `neuroaxis-workspace` has **zero `crate::affect` imports** (`affect_reads == 0`, verified by bit-exact tool selection across arbitrary `AffectSnapshot` pain/joy perturbations and `M81` ON vs OFF).

2. **Exact Mathematical Cost / EIG Gating & Structural Anti-Laziness Guards:**
   - Given current workspace afterstate $\tilde{S}_t$, unresolved `GoalKind::EpistemicGap` query $q$, consolidated memory $\mathcal{M}_{\text{cons}}$ (excluding hot same-`document_seq` / un-slept wake traces per `M146-4`), and candidate tool $t$:
     1. **Orthogonal Epistemic Ignorance (`M146-4`, decoupled from `aleatoric_spread`):**
        $$I_{\text{ep}}(\tilde{S}_t) = \operatorname{clamp}_{[0,1]}\!\Bigl(w_{\text{mem}}\bigl(1 - \operatorname{CSLS\_top1}(\tilde{S}_t, \mathcal{M}_{\text{cons}})\bigr) + (1 - w_{\text{mem}})\,\bar{\varepsilon}_{\text{pred}}\Bigr)$$
     2. **Trust-Discounted Expected Information Gain (`M62` Jøsang Discounting `R-119`):**
        $$\widehat{\operatorname{EIG}}(t \mid q, \tilde{S}_t) = I_{\text{ep}}(\tilde{S}_t) \cdot \operatorname{rel}_{512}(q, t) \cdot P_{\text{trust}}(\text{agent}_t)$$
        where $P_{\text{trust}}(\text{agent}_t) = b_t + a_t u_t$ is `AgentTrustProfile::trust_opinion().projected_probability()` (`epistemic.rs:95, 189`). Hallucinating or uncorroborated subagents incur `1.5×` `record_refutation` decay (`epistemic.rs:202`), automatically suppressing future delegation to unreliable models.
     3. **Expected Free Energy with Anti-Laziness Delegation Tariff:**
        $$G(t) = c_{\text{base}}(t) + \eta_{\text{delib}} + \lambda_{\text{cp}}\,d_{\text{cp}}(t) + \tau_{\text{ext}}(n_{\text{ext}})\,\mathbb{I}\!\left[\operatorname{effect}(t) = \text{EpistemicExternal}\right] - \Bigl(\Delta V_{\text{goal}}(t) + \gamma_{\text{ep}}\,\widehat{\operatorname{EIG}}(t \mid q, \tilde{S}_t)\Bigr)$$
        with convex consecutive-delegation tariff $\tau_{\text{ext}}(n_{\text{ext}}) = \tau_0\,(1 + \beta_{\text{lazy}}\,n_{\text{ext}}^2)$ ($\tau_0 > \max_{t_{\text{loc}}} c_{\text{base}}(t_{\text{loc}})$).
   - **Three Structural Anti-Laziness Guarantees:**
     - **Guard 1 (Local-First Dominance):** Whenever a fact/skill is already consolidated ($I_{\text{ep}} < \theta_{\text{ep}}$) or resolvable via a local tool ($t_{\text{loc}}$: file read, code index, compiler test, $\tau_{\text{ext}} = 0$), $G(t_{\text{loc}}) < G(t_{\text{ext}})$ holds strictly.
     - **Guard 2 (Subgoal-Scoped Query Sanitization — `AGENTS.md` Invariant 2):** When `delegate_task` (to local `Qwen` or cloud `Claude`/`Gemini`) or `search_web` wins ($G(t_{\text{ext}}) < 0 \le \min_{t_{\text{loc}}} G(t_{\text{loc}})$), `neuroaxis` **never** forwards the user's raw prompt or delegates multi-step planning/editing. It synthesizes a bounded atomic query from `GoalKind::EpistemicGap` (requesting *only* the missing external fact or library signature), keeping `JEPA-2` + `ConceptExpr` in sole control of reasoning and code changes.
     - **Guard 3 (Hard Per-Episode Delegation Cap):** Enforces `max_ext_delegations_per_task` (default `2`), falling back to honest `KnowDoAbstain::Abstain` rather than infinite subagent loops if external answers remain uncorroborated.

3. **Source-Monitored Provenance Quarantine & Sleep Unplugging (`0` Raw `EpisodicTrace` Writes):**
   - Every response from an `EpistemicExternal` tool (`search_web`, `delegate_task`) enters a strict 3-tier quarantine:
     1. **Attributed Testimony Only:** Recorded under `BeliefScope::Agent(tool.agent_id)` (`epistemic.rs:160`), discounted by `AgentTrustProfile::trust_opinion()`. **`0` raw witnessed `EpisodicTrace` writes** (`M67` / `M114` invariant).
     2. **Hypothesis Staging:** Extracted candidate triples/contracts stage strictly as `RelationSource::ThoughtHypothesis` (`trust_rank = 1`, `crates/neuroaxis-memory/src/lib.rs:198, 215`) — hidden from direct premise chaining until verified.
     3. **Sleep Graduation ("Unplugging the Training Wheels"):** During Sleep consolidation, a `ThoughtHypothesis` from an external tool graduates into confirmed Tier-2 `AssociativeMemory` (`BeliefScope::World`) and `ConceptProgramLibrary` **only if**:
        - **(a) Local Execution Oracle (`ThoughtOracle::External`):** The external API/fact produces a compiling, test-passing artifact in `SandboxedCommandExecutor` / `ToolchainSpec` (`M70`), **OR**
        - **(b) Independent Multi-Source Fusion:** `SubjectiveOpinion::cumulative_fuse` (`epistemic.rs:109`) across `>= 2` independent trusted sources exceeds `b >= 0.75` with `0` AGM contradictions under `SleepRetentionGate`.
     - Once graduated in Sleep, `CSLS_top1` recall hits on that domain jump, collapsing $I_{\text{ep}}(\tilde{S}_t) < \theta_{\text{ep}}$ so **Phase-2 external delegation rate drops by `>= 70%`** automatically.

---

### 2.4 Process-6 Structured `ToolCall` Serialization (`ThoughtNode::ToolCall` + `realizer_lora_toolcall.bpk`)

1. **Additive `ThoughtIR` & `SpeakIntent` Extensions (`crates/neuroaxis-core/src/thought_ir.rs`):**
   - Add `ThoughtSpeechAct::EmitToolCall` (`"emit-tool-call"`) and `SpeakAct::EmitToolCall` (`"emit-tool-call"`).
   - Add `ToolArgValueKind` (`Str`, `Int`, `Float`, `Bool`, `Null`, `JsonArray`, `JsonObject`), `ToolArgBinding`, and `ThoughtNode::ToolCall` (all fields `#[serde(default)]`, CBOR v4 backward-compatible):
     ```rust
     #[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
     pub struct ToolArgBinding {
         #[serde(default)]
         pub key: String,
         #[serde(default)]
         pub kind: ToolArgValueKind,
         #[serde(default)]
         pub value: Box<ThoughtNode>,
     }

     // Added variant on ThoughtNode:
     ToolCall {
         #[serde(default)]
         call_id: String,
         #[serde(default)]
         tool_concept: ConceptId,
         #[serde(default)]
         tool_name: String,
         #[serde(default)]
         schema_digest: String,
         #[serde(default)]
         arguments: Vec<ToolArgBinding>,
         #[serde(default)]
         verbatim_spans: Vec<String>,
     }
     ```
   - Canonical S-expression emitted to `<ir>...</ir>` (`0` raw `C123` / `#id` leaks; `SpeakIntent::to_sexpr()` routes `SpeakAct::EmitToolCall` identically to `SpeakAct::EmitCodeEdit` at `thought_ir.rs:514`):
     ```lisp
     (thought :v 1 :act emit-tool-call :lang "toolcall"
       (tool-call :id "call_01" :tool "zorblax_query" :schema "{qux_file:str,max_rows:int,strict:bool}"
         :args ((:k "qux_file" :t str :v "services/auth/policy.toml")
                (:k "max_rows" :t int :v "16")
                (:k "strict" :t bool :v "true"))
         :ids ("zorblax_query" "qux_file" "max_rows" "strict" "services/auth/policy.toml")))
     ```

2. **Unified `136.5M` `ThoughtRealizerPrefixLM` + Hot-Swapped `realizer_lora_toolcall.bpk` (`0.00` Trunk Drift):**
   - **Zero Trunk Forgetting (`R-377` `KnOTS` Guardrail):** Rather than merging JSON bracket syntax into the conversational prose LoRA basis, `realizer_lora_toolcall.bpk` (`r=8..16`, `~3.94–7.88 MiB` `F16`, quantized on load to `Q8LoraPack` in `CpuQ8` mode at **`0.0 MiB` VRAM**) is attached via `DedicatedNeuralRealizer::attach_lora("toolcall", pack)` (`crates/neuroaxis-workspace/src/dedicated_realizer.rs:457`). Frozen `thought_realizer_136m_m138.bpk` (`sha256 = e27e12c6...`) prose and polyglot code outputs remain **bit-for-bit identical (`0.00` diff)**.
   - **Plane-3 Pointer-Copy Gate + `< 1 ms` `ToolCycleMonitor`:**
     - `VerbatimCopyTarget` (`dedicated_realizer.rs:803, 987`) protects and copy-biases exact tool names, schema keys, file paths, and nonce strings across multi-subword BPE boundaries at greedy `T = 0.0`.
     - `ToolCycleMonitor` parses the emitted JSON via `serde_json::from_str`, checks exact key/type conformance against `ToolSchemaEntry`, and verifies **`0` hallucinated keys or extra entities** absent from `ThoughtNode::ToolCall` (1-shot bounded retry + quarantined `FtpoFailureExample` logging on mismatch).
   - **Anti-Memorization SFT (`R-347`, `Tool-Jabber-Parity`):**
     - Trained via `neuroaxis-cli train realizer-toolcall` on `100%` permissive procedural `(ThoughtNode::ToolCall → canonical JSON)` pairs (`audit-licenses == 0`) containing **`>= 40%` Jabberwocky nonce tools and nested nonce keys** so the adapter learns pure `<ir> -> JSON` structural lowering.

---

### 2.5 Dual Pure-Rust Protocol Surfaces (Outbound `McpClient` + Inbound OpenAI & `neuroaxis-cli acp`)

1. **Outbound (`neuroaxis` mounting arbitrary MCP tool servers — `crates/neuroaxis-workspace/src/mcp_client.rs`):**
   - Pure-Rust JSON-RPC 2.0 client supporting both newline-delimited JSON-RPC (`MCP 2024-11-05`, matching `mcp.rs:342`) and `Content-Length` framing over `std::process::Command` (`Stdio::piped()`, shell-free argv, bounded reader thread + `mpsc::Receiver::recv_timeout`, `MAX_MCP_FRAME_BYTES = 8 MiB`) and local `UnixStream` sockets.
   - Mounts any combination of MCP servers (`--mount-mcp <id>=<bin> [args...]` or `config/mcp_mounts.json`): filesystem, git, compiler/test runner, web search, `codebase-memory-mcp`, or **T3 Code's MCP server (`delegate_task`)**.

2. **Inbound Surface A — OpenAI Tool-Calling Agent Protocol (`crates/neuroaxis-workspace/src/web_cockpit.rs:1367-1433` + `ipc.rs`):**
   - Upgrades `POST /v1/chat/completions` (backed by `IpcRequest::StepAgentTurn` on `NeuroaxisDaemon`) from single-string user extraction to full OpenAI tool-calling statefulness:
     - Accepts `tools: [...]`, `tool_choice`, `assistant` `tool_calls`, and `role: "tool"` (`tool_call_id`, `content`) messages.
     - Dynamically binds `tools: [...]` into `ToolSchemaBank`; correlates `role: "tool"` observations to the active `AgentTurnContinuation` on the daemon, ingests them as `ModalityId("tool_obs")` `SensoryFrame`s (with automatic `BeliefScope::Agent` quarantine for `EpistemicExternal` tools), and returns `finish_reason: "tool_calls"` when `neuroaxis` emits `ThoughtNode::ToolCall` or `finish_reason: "stop"` when `neuroaxis` emits its grounded `SpeakIntent` prose/code answer.
     - Compatible out-of-the-box with **Hermes**, **OpenCode**, **Continue**, and standard OpenAI Python/TS agent loops.

3. **Inbound Surface B — Native T3 Code / ACP Stdio Provider (`neuroaxis-cli acp`, `crates/neuroaxis-workspace/src/acp_bridge.rs`):**
   - Thin zero-GPU JSON-RPC 2.0 stdio Agent Client Protocol (`ACP`) bridge (`< 15 MiB` RSS, `0.0 MiB` VRAM) connecting **T3 Code** (and Zed / Antigravity ACP hosts) to a persistent `NeuroaxisDaemon` over `IpcClient` (auto-spawning or attaching to `data/sessions/live`):
     - Lifecycle methods: `initialize`, `session/new`, `session/load`, `session/prompt`, `session/cancel`.
     - Streaming `session/update` notifications:
       - `agent_thought_chunk`: streams ToM-unfolded `ThoughtIR` S-expressions (`0` fake LLM CoT, `100%` faithful inspection of `JEPA-2` / `ConceptExpr` deliberation),
       - `tool_call` / `tool_call_update`: reports live `McpProgramHost` or ACP client tool executions,
       - `agent_message_chunk`: streams `DedicatedNeuralRealizer` grounded prose/code output.
     - Bidirectional ACP client tool delegation: perceives client-advertised capabilities (`fs/read_text_file`, `fs/write_text_file`, `terminal/*`, `session/request_permission`, and T3 Code `mcpServers` / `delegate_task`) as dynamic `ToolSchemaBank` primitives inside `McpProgramHost`.

---

## 3. Progressive Sub-Milestones & 4-Column Charter Gates (`M149-0` .. `M149-5`)

Every sub-milestone is independently verifiable under [`docs/EVAL_CHARTER.md`](EVAL_CHARTER.md). Pre-existing frozen `.bpk` SHA-256s remain **100% untouched** throughout.

| Step | Scope | Col 1: External / Blind Score | Col 2: Ablation Control Delta | Col 3: Raw `ThoughtIR` vs. Realized Output | Col 4: Efficiency Cost |
|---|---|---|---|---|---|
| **`M149-0`** | **Citations (`R-395..R-399`), Invariant-4 Tool-Selector Cleanup, Additive `ThoughtNode::ToolCall` & Step-0 Baseline:** Register verified MCP/tool-use/delegation papers + counterpoints in `docs/REFERENCES.md`; delete `affect_pain`/`affect_overload` from `ActiveInferenceToolSelector` (`affect_reads == 0`); add `ThoughtNode::ToolCall` (`#[serde(default)]`); freeze `bench dynamic-harness` Step-0 JSON (`data/baselines/m149_step0_dynamic_harness.json`). | Held-out 4-suite `bench dynamic-harness` (`n=80` tasks: unseen MCP tools, `v1->v2` schema drift, epistemic unknowns, T3/OpenAI round-trips) Step-0 recorded. | Bit-identical tool EFE with `M81` OFF vs ON & across pain/joy swings (`affect_reads == 0` test PASS). | `0` raw `#id` / `C123` leaks on `ThoughtNode::ToolCall::to_sexpr()`; CBOR v4 round-trip PASS. | `100%` CPU, `$0` GPU, `0` `.bpk` writes, `audit-licenses == 0`. |
| **`M149-1`** | **Plane-3 `ToolSchemaBank` & Pure-Rust `McpClient` / `McpProgramHost`:** Dynamic `tools/list` $\to$ `512d` `ConceptId` + parameter-role binding, `tools/call` $\to$ `SensoryFrame("tool_obs")`, `list_changed` diffing, `SelfModel` capability liveness, and `M67` rollout quarantine (`0` I/O during `is_imagination == true`). | **`>= 95.0%`** zero-hardcoding dynamic tool discovery & 1-step execution across real stdio MCP servers + **unseen randomized nonce MCP servers**. | Beats static lexical BM25 tool matcher by **`>= +20.0 pp`** on paraphrased/cross-lingual (`EN`/`PT`/`ES`/`DE`) tool descriptions. | Raw `ThoughtNode::ToolCall` selects exact `tool_concept` & `param_role_concepts`; `0` `M67` leaks over `1,000` imagined rollouts. | `100%` CPU, `$0` GPU, `< 5 ms` local stdio RPC overhead, `0` new Cargo crates. |
| **`M149-2`** | **4-Stage Developmental Tool Curriculum, `M145` $K=4$ Workflow Synthesis, `M148-2` Twin Gate & `M128-3` `v1->v2` Self-Healing:** Train `ConceptExpr` (`Seq`/`If`/`RepeatUntil`/`Fallback`/`Compose`) workflows on nonce-named sandboxed curricula; enforce counterfactual 1-condition twin admission in `Stitch`; repair breaking `v1 -> v2` tool renames/splits in Sleep. | Held-out multi-step repo & workspace suite (`n=60`, evolving files + compiler tests + `v1->v2` tool breaks): **`>= 88.0%`** Phase-2 completion; **`>= 90.0%`** `v1->v2` Sleep self-healing recovery (`0` hardcoded flows). | Full Wake-Sleep + $K=4$ Blackboard beats `flat_zero_sleep` by **`>= +25.0 pp`** and cuts Phase-2 tool steps/nodes by **`>= 35%`**; beats stateless local `4B–8B + RAG` on stale/schema-shifted tasks; **`>= 2`** Clever-Hans unconditional macros rejected by twin gate; `0` noise junk mints. | Graded strictly on raw `ConceptExpr` / `ThoughtIR` execution outcomes (`0` LLM in loop); ToM unfolding compression **`>= 50%`**. | `100%` CPU, `$0` GPU, `< 50 ms` Sleep repair pass, `CBOR v4` reload parity `100%`. |
| **`M149-3`** | **Process-6 `realizer_lora_toolcall.bpk` (`136.5M` `CpuQ8`) + `ToolCycleMonitor` + `Tool-Jabber-Parity`:** Train domain-disjoint `r=8..16` LoRA (`>= 40%` Jabberwocky nonce tools/nested keys); wire hot-swap `"toolcall"` in `DedicatedNeuralRealizer` + `VerbatimCopyTarget` + `< 1 ms` JSON-Schema `ToolCycleMonitor`. | Held-out polyglot + nested-schema tool-call benchmark (`n=120` schemas, flat + nested arrays/objects): **`>= 98.0%`** schema-valid exact JSON match; **`Tool-Jabber-Parity == 100.0%` (`32/32` unseen nonce tools & nonce keys)**. | Hot-swapped `realizer_lora_toolcall.bpk` + `VerbatimCopyTarget` beats unadapted trunk by **`>= +35.0 pp`** on nested schemas while incurring **`0.00` logit/score diff** on `bench dialogue-fluid` (`39/39`) and `bench brain-code --strict-gates` (`24/24`). | Brain `ThoughtNode::ToolCall` correctness reported separately from Broca JSON realization faithfulness (**`0` added keys/entities**, **`0` value mutations** + mandatory raw JSON transcript audit). | `< 30 min` local Strix Halo `gpu-dev` train; **`3.9–7.9 MiB`** LoRA; **`0.0 MiB` VRAM** (`CpuQ8`), **`< 60 ms`/call**. |
| **`M149-4`** | **Epistemic Tool & Subagent Delegation (`search_web` / `delegate_task`), Anti-Laziness & Sleep Unplugging *(Depends on `M146-4`; Subsumes `M89`)*:** Wire `M146-4` `epistemic_ignorance` into `EpistemicToolSelector`; enforce 3 anti-laziness guards + `BeliefScope::Agent` / `AgentTrustProfile` / `ThoughtHypothesis` quarantine; run 5-arm `M89` amplification + 2-phase Sleep Unplugging suite. | 2-Phase Mixed Local-Known + External-Unknown Benchmark (`n=100`): **(1)** Local-solvable delegation rate **`<= 10.0%`**; **(2)** Unknown trivia / unseen-API hallucination rate **`0.0%`** (triggers `search_web`/`delegate_task` or honest `Abstain`); **(3)** Post-Sleep **Phase-2 delegation rate drops by `>= 70.0%`** with accuracy held/lifted (**`>= 90.0%`**); poisoned low-trust subagent rejected (`100%`). | Full 5-Arm `M89` Matrix (`neuroaxis` solo, external LLM solo, `neuroaxis` + epistemic delegation, `always_delegate`, `random_routing` at matched rate): epistemic routing beats `random_routing` by **`>= +20.0 pp`** at equal budget and matches `always_delegate` accuracy at **`<= 30%`** of Phase-1 and **`<= 10%`** of Phase-2 external calls. | **`0` raw `EpisodicTrace` provenance leaks** (`ep_leaks == 0`); `100%` of external claims isolated in `BeliefScope::Agent` until oracle/2-source Sleep graduation; graded on raw `ThoughtIR`. | `100%` CPU in `neuroaxis` (`0.0 MiB` extra VRAM), `$0` cloud spend on local Qwen/mock harness arm. |
| **`M149-5`** | **Inbound OpenAI `tool_calls` (`/v1/chat/completions`), `neuroaxis-cli acp` T3 Code Bridge & Live Soak Certification:** Ship multi-turn OpenAI `tools`/`role:"tool"` statefulness in `web_cockpit.rs` + `ipc.rs`, `neuroaxis-cli acp` JSON-RPC 2.0 stdio provider, and end-to-end multi-session T3 Code / Hermes integration + `soak live`. | End-to-end multi-turn harness certification (`20` multi-tool coding & personal-agent tasks driven externally via **ACP stdio** and **OpenAI `/v1/chat/completions`**): **`>= 90.0%`** task completion + cross-session Sleep skill retention. | Persistent `NeuroaxisDaemon` + Sleep beats stateless reset-per-task daemon by **`>= 30%` fewer tool round-trips** on Session 2. | `agent_thought_chunk` streams exact unfolded `ThoughtIR` (`0` raw IDs, `0` fake prose CoT); `eval --session data/sessions/live` **`Composite 100.0 / 100.0`**. | `< 15 MiB` RSS for `neuroaxis-cli acp`, `0.0 MiB` extra VRAM, `clippy -D warnings` `0`, `nextest` `100%` PASS (incl. 4 core invariants), `audit-licenses` `0`. |

---

## 4. Counterpoints, Subtle Traps & Failure Modes Audited

1. **Invariant-4 Trap — Affect Leakage into Tool/Subagent Selection (`reasoning.rs:3689`, `engine.rs:978`):**
   - *Failure Mode:* If `EpistemicToolSelector` reads `AffectSnapshot::{pain, joy, overload_pain}` or `M81` `MetaParams`, policies can reward-hack homeostasis (e.g., spamming low-effort `delegate_task` calls to avoid prediction-error discomfort or oscillating under joy allostatic inversion).
   - *Mitigation:* `EpistemicToolSelector` and `McpProgramHost` have **zero `crate::affect` imports** (enforced by compile-time module isolation and a dedicated `m149_tool_selector_affect_isolation_bit_exact` test). Genuine hardware/VRAM saturation is handled exclusively at the `M68` daemon/NMI tick scheduler (`daemon.rs`), which pauses background queues before System-2 planning without altering action probabilities.

2. **Degenerate "Delegate-Everything-to-Claude" Policy Collapse:**
   - *Failure Mode:* Whenever an external frontier subagent (`Claude`/`Gemini` via T3 Code `delegate_task`) has high accuracy, a naive reward-maximizing router collapses into forwarding `100%` of tasks to the subagent — turning `neuroaxis` into a thin proxy and violating `AGENTS.md` Invariant 2.
   - *Mitigation:* Three structural locks make lazy collapse impossible: (a) strictly positive external delegation tariff $\tau_{\text{ext}}(n) = \tau_0(1 + \beta_{\text{lazy}} n^2)$ ensuring $G(t_{\text{loc}}) < G(t_{\text{ext}})$ whenever $I_{\text{ep}} < \theta_{\text{ep}}$ or a local tool applies; (b) **Subgoal-Scoped Sanitization** (only atomic `GoalKind::EpistemicGap` fact/signature queries may be emitted to `EpistemicExternal` tools — never multi-step task control); and (c) pre-registered `M149-4` gate requiring **`<= 10.0%`** delegation on locally solvable tasks and **`>= 70.0%`** Phase-2 delegation decay after 1 Sleep cycle.

3. **Koriat's Hot-Echo Fluency Illusion & Recursive Model Collapse (`R-075`, `M67`, `M146-4`):**
   - *Failure Mode:* If an external subagent's answer is written directly into `EpisodicTrace` or un-quarantined semantic memory during Wake, `SelfModel` immediately sees high cosine familiarity on the next turn (hallucinating certainty on unverified LLM output) and Sleep plasticity trains `JEPA-2` on synthetic LLM hallucinations (`R-075`).
   - *Mitigation:* External tool outputs write **`0` raw `EpisodicTrace`s**, stay scoped to `BeliefScope::Agent(tool.agent_id)` with `AgentTrustProfile` (`1.5×` asymmetric refutation penalty `R-119`), stage candidate facts only as `RelationSource::ThoughtHypothesis` (`trust_rank = 1`), and rely on `M146-4`'s consolidated-only `CSLS_top1` ignorance metric. Only local compiler/test execution (`ThoughtOracle::External`) or `>= 2`-source independent Jøsang fusion under `SleepRetentionGate` graduates knowledge to `BeliefScope::World`.

4. **Aleatoric Fork vs. Epistemic Ignorance Confusion (`M146-4`, `R-329`, `R-389`):**
   - *Failure Mode:* Pre-`M146-4` scalar dispersion conflates *known multi-outcome stochasticity* (e.g., a flaky test or bimodal branch) with *epistemic ignorance*, triggering wasteful `search_web` / `delegate_task` spam on mastered environments.
   - *Mitigation:* `M149-4` explicitly depends on `M146-4`, consuming orthogonal `epistemic_ignorance` (while `aleatoric_spread` routes instead to `M145` `CognitiveBlackboard` `ConceptExpr::Fallback` contingency synthesis).

5. **FFN Tool-Vocabulary Memorization (`R-347`) & LoRA Rank Collapse (`R-377` `KnOTS`):**
   - *Failure Mode:* Training `136.5M` Broca on standard `"read_file"` / `"search_web"` schemas causes FFN key-value memorization that hallucinates `"path"` when a novel tool expects `"zorblax_uri"`, while merging JSON LoRA weights into the conversational trunk degrades prose fluency and `CF-Parity`.
   - *Mitigation:* `realizer_lora_toolcall.bpk` is trained with **`>= 40%` Jabberwocky nonce tool/parameter schemas**, gated on **`Tool-Jabber-Parity == 100.0%`**, paired with Plane-3 `VerbatimCopyTarget` + `< 1 ms` `ToolCycleMonitor`, and kept **domain-disjoint & hot-swapped** (`attach_lora("toolcall", ...)`) so prose/code trunk checkpoints suffer **`0.00` drift**.

6. **Clever-Hans Straight-Line Macros (`R-289`, `R-386`) & Minton Macro Bloat (`R-130`, `R-326`):**
   - *Failure Mode:* Pure syntactic `Stitch` anti-unification over lucky passing traces mints brittle unconditional `Seq([patch, finish])` macros that skip error handling, or bloats `ConceptProgramLibrary` until matching overhead slows search.
   - *Mitigation:* `McpProgramHost::passes_counterfactual_twin_gate` (`M148-2`) requires candidate workflows to demonstrate causal sensitivity across 1-condition failure/staleness twin traces before minting, while Minton net-utility pruning retires macros that fail to beat `deliberation_cost_eta`.

7. **MCP Subprocess Deadlocks, Payload Bombs & Untrusted Server Sandboxing:**
   - *Failure Mode:* Blocking stdio `read_line` on a hung MCP server freezes the `CognitiveRuntime` loop, or an oversized tool output blows up `30 GiB` Strix Halo RAM.
   - *Mitigation:* `McpClient` runs per-mount dedicated reader threads communicating via bounded `mpsc` channels with hard `recv_timeout` deadlines, enforces `MAX_MCP_FRAME_BYTES` (`8 MiB`, truncating excess raw output into bounded Plane-3 chunks with a digest pointer), spawns subprocesses strictly without a shell (`Command::new(bin).args(...)`), and gates mutating/external mounts behind explicit `SelfModel` capability allowlists and ACP `session/request_permission` callbacks.

---

## 5. Step-0 Literature Registry Candidates (`docs/REFERENCES.md` `R-395`..`R-399`)

Verify exact bibliographic metadata in `M149-0` before committing to `docs/REFERENCES.md`:
- **`R-395`:** *Toolformer: Language Models Can Teach Themselves to Use Tools* (Timo Schick et al., *NeurIPS 2023*, `arXiv:2302.04761`) — self-supervised expected-loss-reduction filtering for deciding *when* and *how* to invoke external APIs; `[counterpoint]` baking tool calls inline into autoregressive LM weights couples world trivia, planning, and syntax while freezing the toolset at pretraining time, motivating `neuroaxis`'s decoupled `EpistemicToolSelector` (`EIG / cost`) + Plane-3 `ToolSchemaBank` + Sleep unplugging.
- **`R-396`:** *Gorilla: Large Language Model Connected with Massive APIs* (Shishir G. Patil et al., *NeurIPS 2024*, `arXiv:2305.15334`) & *ToolLLM* (Yujia Qin et al., *ICLR 2024*, `arXiv:2307.16789`) — retrieval-augmented dynamic API documentation grounding across evolving/unseen tool registries; `[counterpoint]` stateless prompt-stuffing fails across breaking `v1 -> v2` schema drift without persistent episodic execution memory and `M128-3` Sleep self-healing.
- **`R-397`:** `[counterpoint]` *Cognitive Offloading & Skill Atrophy / Metacognitive Laziness in Tool-Augmented Agents* (Evan F. Risko & Sam J. Gilbert, *Trends in Cognitive Sciences* 20(9):676–688, `doi:10.1016/j.tics.2016.07.002`, 2016; paired with Koriat 1993 *Psychological Review* accessibility/fluency illusion) — formalizes why unrestricted access to external memory/oracles induces offloading bias and false internal familiarity unless balanced by explicit retrieval/delegation cost tariffs ($\tau_{\text{ext}}$), source-monitored quarantine (`BeliefScope::Agent`), and Sleep consolidation.
- **`R-398`:** *FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance* (Lingjiao Chen, Matei Zaharia, & James Zou, *TMLR 2024*, `arXiv:2305.05176`) — cascaded cost-aware routing across cheap local vs. expensive external models; `[counterpoint]` static confidence cascades never internalize delegated knowledge (paying external API rent forever), motivating `M149-4`'s Sleep Distillation & `>= 70%` Phase-2 delegation-decay gate.
- **`R-399`:** *Model Context Protocol (`MCP` `2024-11-05`) & Agent Client Protocol (`ACP`) JSON-RPC 2.0 Specifications* — open capability-negotiation, dynamic `tools/list` / `notifications/tools/list_changed`, and editor-harness session protocols enabling zero-hardcoding interoperability with **T3 Code**, Zed, Hermes, and OpenCode.
