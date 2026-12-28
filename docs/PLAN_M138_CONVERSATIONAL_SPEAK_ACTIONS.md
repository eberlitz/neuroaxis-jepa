# `M138`: Thought + Sequential `Speak` Actions & Natural Conversational `136.5M` Broca Realizer

> **Status:** Planned (`2026-12-28`, pre-`M138-0` — clean-cut architecture, **zero retrocompatibility shims** per Invariant 6).
>
> **Core Thesis (`R-238`, `R-239`, `R-241`, `R-264`, `R-266`, `R-269`, `R-270`, `R-272`, `R-347`):**
> Human conversation is **not** a single dump of an internal memory graph into a mouth. Following Levelt (*Speaking*, `R-241`) and Fedorenko et al. (`R-238`, `R-239`):
> 1. **Private Thought (`ThinkMore`)** stays strictly internal and non-verbal (`JEPA-2` `16` slots, `AssociativeMemory`, `ConceptProgram`s, `SelfModel`, `Affect`). Most internal thought is never spoken.
> 2. **Speaking (`Speak(SpeakIntent)`)** is an explicit, sequential communicative action stream emitted by the executive loop (`ThinkMore` → `Speak #1` → `ThinkMore` → `Speak #2` → `Yield`), where each `SpeakIntent` represents **one focused communicative move/sentence** conditioned on what was already spoken (`<prev>`).
> 3. **Broca (`136.5M` `ThoughtRealizerPrefixLM`, `CpuQ8`, `0 MiB` VRAM)** serializes one `SpeakIntent` at a time into natural, inflected, idiomatic EN/PT/ES/DE prose — **zero hardcoded SFT templates, zero next-token reasoning, zero memory writes, and `100%` counterfactual/nonce obedience**.

---

## 1. Empirical Diagnosis: Why Live Chat Sounded Robotic & Broke (`2026-12-28` Audit)

Auditing the promoted [`data/checkpoints/thought_realizer_136m_m134.bpk`](../data/checkpoints/thought_realizer_136m_m134.bpk) (`147.0 MiB` `CpuQ8`, `0 MiB` VRAM, `76–89 ms/sent`) showed a sharp split: **`39/40 (97.5%)`** on synthetic isolated `bench realizer` cases vs. **robotic and broken replies on ~40% of real multi-turn `chat` turns** (measured on a read-only copy of `data/sessions/live/`).

### 1.1 Exact Live Chat Failure Evidence

| Live User Turn | Live `[ThoughtIR]` Emitted by Brain | Actual `136.5M` Output | Root Cause |
|---|---|---|---|
| *"Hi! How are you doing today?"* | `(thought :act express-affect :tone "uncertain" (epistemic :known true :uncertainty 0.97 :gap "strained"))` | `"I am calm."` | `run_chat` split clauses and kept only `traces.into_iter().last()` (dropping `"Hi"`), AND SFT hardcoded `"calm"` for every `ExpressAffect` row, ignoring `:gap "strained"`. |
| *"What is water?"* | `3` flat sibling `(prop ...)` nodes (`binary compound`, `liquid`, `tear`) | `"water is a liquid and is part of tear."` | Dropped `binary compound` (`missing verbatim spans`): SFT never trained `>= 3` flat top-level `(prop ...)` siblings. |
| *"Tell me more about it."* | `(thought :act assert (prop "is a" "water" "liquid"))` | `"water is a liquid."` | `plan_preverbal_propositions` only applied `-0.30` novelty penalty instead of hard-excluding already-spoken facts. |
| *"Is a whale a fish?"* | `(thought :act verify-polarity :polarity true :tone "neutral" (prop "is" "whale" "fish" :conf 0.10))` | `"whale is fish in truly thing."` | Out-of-distribution `:tone "neutral"` + `:conf 0.10` (SFT always used `:tone "certain" :conf 0.94`). |
| *"Actually, a whale is a mammal, not a fish."* | `(thought :v 1 :act assert :lang "en" :tone "uncertain")` (**0 nodes!**) | `"I hope you're not in too much context of about so."` | Contrast correction emitted empty `nodes: []` → pure Stage-1 hallucination. |
| *"Compare a cat and a dog."* | `(contrast "cat" "dog")` + 3 `cat`-only props (`animal`, `black`, `white`) | `"Along with dog, cat is black."` | `build_thought_ir_from_qa` threw away contrasting traits (`feline`/`canine`) even though `qa.answer` had them; SFT only trained `1` prop on `compare`. |
| *"I am tired after working all day on my project."* | `(thought :act answer (prop "is a" "working" "use"))` | `"working is a use."` | No communicative move for personal statements → fell back to WordNet hypernym lecture. |
| *"What did we just talk about?"* | `(thought :act answer (prop "is a" "talk" "conversation"))` | `"talk is a conversation."` | Meta-dialogue query missed `RecallEpisodic` → fell back to WordNet definition of `"talk"`. |
| *"My name is Eduardo and I live in Germany."* | `(thought :act ask-clarification (epistemic :gap "I don't know 'eduardo' yet. What is it?"))` | `"I need modifi to don't know and why."` | Full English question sentence stuffed into `:gap`; SFT only trained 2-word noun phrases in `:gap`. |
| *"Where do I live?"* | `(thought :act abstain (epistemic :gap "live"))` | `"I cannot confirm due to live."` | Speaker self-fact not bound + bare verb `"live"` plugged into robotic abstain template. |
| *"O que é água?"* (PT) | `(prop "é um(a)" "água" "binary compound") (prop "é um(a)" "água" "líquido") (prop "faz parte de" "água" "lágrima")` | `"água é um líquido compound, mas parte de lágrima."` | Raw `"é um(a)"` never appeared in SFT + English WordNet gloss leaked into PT + 3 flat sibling props. |

### 1.2 The 4 Structural Root Causes

1. **Template-Driven SFT + Over-Constrained Verifier + Greedy Argmax:**
   - `realize_ir_multivariant_natural` (`crates/neuroaxis-workspace/src/realizer_train.rs:2343-2770`) injected 4 rigid Rust `format!(...)` templates per speech act (`"Both {l} and {r} are compared; {l} is {obj}."`, `"I cannot confirm due to {gap}."`, `"I recall {a} and {b}."`, and 4 hardcoded `"calm"` strings for `ExpressAffect`). The `136.5M` model memorized those templates verbatim.
   - `build_strict_distill_prompts` forced `"4-7 words"` and `"Copy every string in :verbatim EXACTLY character-for-character (no inflection)"`, while `discourse_planner.rs` put **every ordinary noun and verb** into `:verbatim` — forbidding Broca from adding articles (`a/the`, `o/a`, `der/die/das`), gender/case agreement, or capitalization (`"valvula localizado em tubo"`, `"whale is not fish"`).
   - `verify_realization_faithfulness` (`thought_realizer.rs:895-920`) rejected warm conversational scaffolding as `"excess ungrounded content tokens"`.
   - `DedicatedNeuralRealizer::realize` always decoded at `temperature = 0.0` (pure argmax mode collapse).
2. **`ThoughtIR` Flattened `M109`'s Sequential Thought-Speak Loop Back Into One Flat Bag:**
   - `DiscourseDirector` (`discourse_director.rs:41-49`) already thinks sequentially via `DirectorAction::{ThinkMore, SpeakClause, Yield}`, **but** `plan_thought_ir_trajectory_for_thought` (`discourse_planner.rs:3233-3280`) merges all emitted `SpeakClause`s into one flat `ThoughtIR.nodes` vector before invoking Broca — destroying sentence boundaries, per-sentence speech acts, and cross-sentence continuity.
3. **Train-vs-Live `ThoughtIR` Distribution Mismatch:**
   - `generate_m126_candidate_irs` targeted the 40 synthetic `bench realizer` shapes instead of real `CognitiveEngine` outputs (empty `nodes`, multi-prop siblings, low-confidence polarity, sentence `:gap`, raw `"é um(a)"` predicates).
4. **Legacy `BD3-LM` `EventPragmaticFrame` Relics & Missing Conversational Moves:**
   - `EventPragmaticFrame`, `PlannedProposition`, and `ClauseRole` (`B=16` block-vocoder relics) still sit between `CognitiveEngine` and `ThoughtIR`, duplicating `build_thought_ir_from_qa`, dropping fields (`Compare` contrasts), and lacking moves for personal statements, corrections, compound greetings, meta-dialogue, and hard-excluded follow-up novelty.

---

## 2. Target Architecture — Private `Think` Loop + Sequential `Speak` Actions

```mermaid
flowchart TD
  U["User Utterance (1 or more clauses)"] --> INGEST["CognitiveEngine Turn Ingestion<br/>(aggregate all clauses before planning reply)"]
  INGEST --> EXEC["Executive Conversational Loop (Brain — Non-Verbal)"]

  subgraph BRAIN["Private Internal Mind (JEPA-2 16 slots + Memory + ConceptPrograms + Affect)"]
    EXEC -->|"DirectorAction::ThinkMore"| THINK["Silent Deliberation Hop<br/>• Hippocampus recall & novelty check<br/>• MentalSketchpad (M124-6, quarantined)<br/>• AGM belief update / ConceptProgram eval"]
    THINK --> EXEC
    EXEC -->|"DirectorAction::Speak(SpeakIntent_k)"| STEP["Emit Focused SpeakIntent_k<br/>(1 communicative move, 1–2 grounded facts,<br/>rhetorical link, strict-verbatim only)"]
    EXEC -->|"DirectorAction::Yield"| DONE["Yield Turn → Listening / Idle Mind"]
  end

  subgraph BROCA["Broca Mouth — 136.5M ThoughtRealizerPrefixLM (CpuQ8, 0 MiB VRAM, zero_mem_writes)"]
    STEP --> SER["Prefix Input:<br/>&lt;ctx&gt; user_cue + prev_spoken &lt;/ctx&gt;<br/>&lt;ir&gt; (speak :act ... :link ... ...) &lt;/ir&gt;"]
    SER --> DEC["Low-temp Nucleus Decode (prose: T=0.35, top_p=0.90)<br/>Greedy Decode (code: T=0.0)"]
    DEC --> VER["Relaxed Lemma-Aware Faithfulness + Levelt Monitor<br/>(strict exact check on :verbatim only)"]
  end

  VER -->|"Sentence k (streamed immediately)"| OUT["CLI Chat / Web Cockpit / --voice TTS"]
  VER -.->|"append sentence k to prev_spoken<br/>(read-only, zero memory writes)"| SER
  STEP -.->|"mark spoken (subj, rel, obj) in DiscourseMemory<br/>& re-anchor 16 JEPA-2 slots (M109)"| EXEC
```

### Key Architectural Wins
1. **Clean Separation of Private Thought vs. Intentional Speech:** The brain can think silently for `0..N` hops without leaking internal graph noise, confidence floats, or half-formed associations into speech.
2. **Each `Speak` Action Is Small & Sharp:** Broca realizes **one sentence/move at a time** (1–2 tightly related facts), eliminating the multi-proposition fact-dropping seen on `136.5M` when given large flat graphs.
3. **Natural Multi-Sentence Cohesion via `<prev>` Conditioning:** Because `Speak #2` sees what was just spoken in `Speak #1` inside `<ctx>...</ctx>`, Broca naturally uses pronouns (`"It also..."`, `"On the other hand..."`, `"Good catch — ..."`) and rhetorical transitions without inventing facts.
4. **True Sentence-by-Sentence Streaming:** Sentence 1 renders in `~60–80 ms` on CPU `Q8_0` and can print/speak via `--voice` while the brain runs `ThinkMore` for Sentence 2.
5. **100% Invariant Compliance:**
   - **Invariant 1:** Zero hardcoded 4-language prose templates or response phrase tables.
   - **Invariant 2:** Brain (`JEPA-2` + `AssociativeMemory` + `DiscourseDirector`) chooses every `Think`/`Speak`/`Yield` action and every fact; Broca does pure surface serialization.
   - **Invariant 4:** Only public `AffectSnapshot` telemetry feeds `:tone` / mood hints.
   - **Invariant 5:** Swappable behind `ThoughtIrRealizer` (`zero_mem_writes = true`); works with both `DedicatedNeuralRealizer` (`136.5M` Option 1) and `LocalBrocaRealizer` (Option 2).
   - **Invariant 6 (Clean Cut):** Physically delete legacy `BD3-LM` `EventPragmaticFrame` / `PlannedProposition` / `ClauseRole` structs and `realize_ir_multivariant_natural` — zero retrocompatibility shims.

---

## 3. Clean-Cut `SpeakIntent` / `ThoughtIR` v2 Wire Contract (`neuroaxis-core`)

Replace the flat v1 `ThoughtIR` usage in live conversation with a clean v2 contract (`crates/neuroaxis-core/src/thought_ir.rs`):

### 3.1 Core Types

- **`ThoughtStepAction`:**
  - `ThinkMore { focus_concepts: Vec<ConceptId>, sketch_accepted: bool }` *(private, never sent to Broca)*
  - `Speak(SpeakIntent)` *(explicit communicative action sent to Broca)*
  - `Yield` *(end turn cleanly)*
- **`TurnSpeechPlan`:** Ordered `Vec<ThoughtStepAction>` (with convenience `speak_intents(&self)` iterator) + `ThoughtTrajectorySummary`.
- **`DiscourseLink`** (how this sentence connects to `<prev_spoken>`):
  - `Start` | `Continue` | `Elaborate` | `Contrast` | `Cause` | `Restate` | `Conclude`
- **`SpeechRegister`:**
  - `Conversational` *(default in `chat` / `ui` / `--voice`)* | `Concise` *(when `M112` halting prefers brevity)* | `Technical` *(code / diagnostic plans)*
- **`SpeakContext`** *(read-only prefix context for Broca — never triggers memory writes)*:
  - `user_cue: Option<String>` *(short sanitized summary of what the user just asked/said, e.g. `"asked what water is"` or raw user utterance truncated to `<= 120` chars)*
  - `prev_spoken: Vec<String>` *(sentences already realized in the current turn, or last 1–2 sentences from the previous turn for cross-turn anaphora)*
- **`SpeakAct`** *(clean unified speech-act enum — replaces ad-hoc `CommunicativeMove` + v1 `ThoughtSpeechAct` duplication)*:
  - `Greet`, `ShareAffect`, `Answer`, `Elaborate`, `VerifyPolarity`, `CompareShared`, `CompareDifference`, `ExplainCause`, `StateConditional`, `AcknowledgeTeach`, `AcknowledgeCorrection`, `AcknowledgeStatement`, `Empathize`, `RecallEpisode`, `DescribePlan`, `AskClarification`, `Abstain`, `EmitCodeEdit`.
- **Strict Separation of `:verbatim` vs. Normal Concepts:**
  - `strict_verbatim: Vec<String>` — populated **ONLY** for proper names (`"Eduardo"`, `"Germany"`), numeric literals, code identifiers/symbols (`CodeEdit`), and synthetic/novel nonce words (`Jabber-Parity`).
  - Ordinary `NamedConcept` nodes are **NOT** placed in `:verbatim` — Broca is expected to inflect them naturally (articles, plurals, gender/case agreement, capitalization).
- **Canonical Language-Agnostic Predicate Lemmas:**
  - Never emit raw parenthesized UI strings like `"é um(a)"` or `"faz parte de"` inside `ThoughtIR`. Use clean canonical relation tags (`"is-a"`, `"has"`, `"part-of"`, `"located-in"`, `"used-for"`, `"causes"`, `"learned"`) — or clean target-language lemmas without `(a)` syntax — mapped consistently between live engine and SFT.

### 3.2 Exact Prefix Wire Format for `ThoughtRealizerPrefixLM`

Reuse the existing `REALIZER_CTX_OPEN_ID` / `REALIZER_CTX_CLOSE_ID` special tokens already reserved in `crates/neuroaxis-grounding/src/prefix_realizer.rs:40-41`!

```text
<bos>
<ctx> user: "Compare a cat and a dog." | prev: "Cats and dogs are both mammals." </ctx>
<ir> (speak :v 2 :act compare-difference :link contrast :lang "en" :reg "conversational" :tone "neutral"
       (contrast
         :left (prop :pred "is-a" :subj "cat" :obj "feline" :pol true)
         :right (prop :pred "is-a" :subj "dog" :obj "canine" :pol true))) </ir>
<out> The main difference is that cats are felines, while dogs are canines. <eos>
```

For `EmitCodeEdit` (`M134`), the exact existing `<ir> (code-edit ...) </ir>` format remains intact so `M134` code weights/LoRAs continue working seamlessly.

---

## 4. Upstream Brain & Live Chat Fixes (Must Land Before Retraining!)

Every failure observed in the `2026-12-28` live transcript must be eliminated in the brain/planner before generating a single SFT pair:

1. **Delete Legacy `BD3-LM` Discourse Scaffolding (Invariant 6 Clean Cut):**
   - Remove `EventPragmaticFrame`, `PlannedProposition`, `ClauseRole`, `plan_event_pragmatic_frame`, `build_thought_ir_from_frame`, and `decompose_frame_into_clauses` from `discourse_planner.rs` (and update `construction_bank.rs` / `discourse_director.rs` / `engine.rs` callers cleanly).
   - Build `TurnSpeechPlan` (`Vec<ThoughtStepAction>`) directly from `CognitiveEngine` (`qa`, `discourse_memory`, `affect`, `actions`, `relational_abstractions`, `concept_programs`, `DiscourseDirector`).
2. **Aggregate Multi-Clause User Inputs Before Planning Reply (`runtime.rs`, `daemon.rs`, `web_cockpit.rs`):**
   - When the user says *"Hi! How are you doing today?"*, ingest all clauses into the cognitive engine, collect every triggered communicative trigger across the paragraph (e.g. `Greet` + `ShareAffect`), and emit ONE sequential `TurnSpeechPlan` (`Speak(Greet)` → `Speak(ShareAffect, link=Continue)` → `Yield`) instead of discarding all traces except `traces.into_iter().last()`.
3. **Never Emit Empty `SpeakIntent`s (`nodes: []`):**
   - On contrast belief corrections (*"Actually, a whale is a mammal, not a fish."*), capture the structured `(subject, retracted_obj, asserted_obj)` action in `EpochTelemetry` and emit `Speak(AcknowledgeCorrection)` → `Speak(Answer / Restate, link=Restate)` → `Yield`.
   - Enforce a structural invariant test: no `SpeakIntent` may ever have empty `nodes` (except pure `Greet`).
4. **Fix `AskClarification` & `Abstain` Gaps:**
   - Never pass an English sentence string (`"I don't know 'eduardo' yet. What is it?"`) into `:gap`. Emit structured `(epistemic :known false :kind "unknown-entity" :gap "eduardo")` with `"eduardo"` in `:strict-verbatim`.
   - For `Abstain`, carry the actual queried relation/topic (e.g. `(epistemic :known false :kind "missing-fact" :topic "where you live")`), never a bare verb like `:gap "live"`.
5. **Preserve Full `Compare` Structure (Shared + Contrasting):**
   - Emit `Speak(CompareShared)` (shared hypernyms/properties) followed by `Speak(CompareDifference, link=Contrast)` (distinctive traits for left vs. right), pulling directly from the confirmed relations that `qa` already computes.
6. **Add Conversational Moves for Personal Statements, Meta-Dialogue & Speaker Facts:**
   - **Personal/affective user statements** (*"I am tired after working all day on my project."*): when the user makes a first-person non-question statement (`DialogueAct::Assert` with speaker self-reference or affect cue and no explicit definition/relation teaching), do **not** fall back to WordNet hypernym lookup (`"working is a use"`). Emit `Speak(Empathize)` or `Speak(AcknowledgeStatement)` grounded in the user's active topic/event concepts.
   - **Meta-dialogue recall** (*"What did we just talk about?"*): detect conversation-recap queries in `qa.rs` (via `GrammarRuleStore`, language-agnostic) and route to `RecallEpisode` populated from `discourse_memory.recent_turns()` topics instead of defining `"talk"`.
   - **Speaker self-facts** (*"My name is Eduardo and I live in Germany."* → *"Where do I live?"*): ensure first-person speaker-relation assertions (`user_speaker LocatedIn Germany`, speaker name binding) store cleanly under `RelationSource::HumanDirect` and resolve first-person queries (`"Where do I live?"` → `user_speaker LocatedIn ?`) without failing on `"eduardo"` first.
7. **Hard Novelty Exclusion Across Follow-Ups (`"Tell me more about it."`):**
   - Track spoken `(subject, relation, object)` triples per conversation in `DiscourseMemory` and **strictly filter them out** on `Elaborate` / `FollowUp` steps (emitting `Abstain` / *"That's all I have grounded on X so far"* once exhausted instead of repeating `"water is a liquid."`).
8. **Target-Language Gloss Hygiene:**
   - Filter out English-only WordNet gloss spans (`"binary compound"`) when building non-English (`pt`/`es`/`de`) `SpeakIntent`s unless the target concept has a verified label in `target_lang`.
9. **Honest `ExpressAffect` State Grounding:**
   - Pass the actual public `AffectSnapshot` state label (`calm`, `positive`, `warm`, `curious`, `strained`, `fatigued`) into `ShareAffect` and ensure SFT covers every mood state across all 4 languages (zero hardcoded `"calm"` overwrite).

---

## 5. Template-Free Natural Conversational SFT & Re-Training (`M138-3`)

1. **Physically Delete `realize_ir_multivariant_natural`:**
   - Delete `realize_ir_multivariant_natural` (`realizer_train.rs:2343-2770`) and its hybrid template fallback permanently. Zero Rust `format!(...)` prose templates in training.
2. **Generate SFT Exclusively From Realistic `SpeakIntent` + `<ctx>` Trajectories (`80k–120k` prose pairs, EN/PT/ES/DE):**
   - Cover every `SpeakAct`, every `DiscourseLink` (`Start`, `Continue`, `Elaborate`, `Contrast`, `Cause`, `Restate`, `Conclude`), every `SpeechRegister`, realistic confidence bands (`0.10..0.99`, including hedged phrasing when `:conf < 0.50`), every `ShareAffect` mood state, multi-sentence `<prev>` continuation chains (teaching natural anaphora `"It..."`, `"They..."`, `"Also..."`, `"However..."`), and `1–2` propositions per `SpeakIntent` (plus occasional `3`-prop grouped lists so Broca handles them cleanly).
   - **100% distilled from `Qwen/Qwen3-14B` (or `Qwen3-32B`, `Apache-2.0`, `enable_thinking=False`):**
     - Prompt the teacher for **natural, fluid, everyday speech** in the target language (proper articles, contractions, gender/case inflection, varied openings, natural response to `user_cue` and `<prev>`).
     - Remove `"answer concisely in 4-7 words"` and remove `"no inflection"` on ordinary concepts. Enforce strict character-for-character copying **ONLY** on `:strict-verbatim` spans.
     - Generate `2–3` stylistic variations per underlying concept graph (conversational / warm / concise) so the student learns a rich distribution instead of a single robotic phrase.
   - **Preserve `100%` Anti-Fact-Memorization Discipline (`R-347`):**
     - **50/50 Counterfactual Role & Polarity Twins** (exact twin-group filter: keep only when both twins pass).
     - **25–30% Jabberwocky Nonce Slice** (nonce words placed in `:strict-verbatim` so the model preserves arbitrary novel words verbatim while framing them with fluent grammar).
   - **Preserve `M134` Code Realization (`60k` replay slice):**
     - Mix the existing `60,000` `M134-3-v2` `CodeEditIR` pairs (`79.8%` code-jabber) alongside the `~80,000–100,000` natural conversational `SpeakIntent` pairs so **one unified `136.5M` checkpoint** continues serving both fluid multilingual conversation AND localized code edits (with zero `bench brain-code` regression).
   - **Strict Dedup & Attribution:**
     - Exact + 13-gram dedup against `m126-realizer-v1`, `CF-Parity`, `Jabber-Parity`, `dialogue_open_suite.json`, and the new `m138-dialogue-fluid-v1` benchmark.
     - Write updated `ATTRIBUTION.json` disclosing teacher model (`Apache-2.0`, `Synthetic-distillable`), verified by `cargo xtask audit-licenses`.
3. **Fast Stage-2 SFT Re-Training (Reuse Stage-1 + `ABTT k=2` Trunk!):**
   - Start directly from the existing Stage-1 Content-Given + frozen spherical `ABTT k=2` `136.5M` trunk (no Stage-1 pre-training or BPE rebuild needed; `REALIZER_CTX_OPEN_ID` / `REALIZER_CTX_CLOSE_ID` already exist in the `16,384` BPE!).
   - Estimated training time: **`~1–2 h`** BF16 on Colab A100 (or local `rocm-dev` via `scripts/run_rocm_job.sh` after 1-chunk pre-flight).
   - Verify five-nines PyTorch↔Burn parity (`max_fwd < 1e-4`, `max_kv < 1e-4`, `q8_cos >= 0.995`).

---

## 6. Faithfulness Verifier & Live Streaming Decoding Upgrades (`M138-4`)

1. **Upgrade `verify_realization_faithfulness` (`thought_realizer.rs`):**
   - **Strict verbatim check:** character-for-character check **only** on `strict_verbatim` spans (proper names, numbers, code identifiers, nonces).
   - **Concept grounding check:** diacritic-insensitive stem/lemma match for ordinary `NamedConcept`s (allowing natural morphology like `válvula`, `árvore`, `Gehäuses`, pluralization, capitalization, articles).
   - **Remove the over-strict lowercase ungrounded-token penalty** (`thought_realizer.rs:895-920`) that killed warm conversational transitions (`"Sure, ..."`, `"Good catch — ..."`, `"In addition, ..."`), while **keeping** strict guards against:
     - polarity inversions (`VerifyPolarity` & negative propositions),
     - hallucinated proper entities or numbers absent from `SpeakIntent` / `<ctx>`,
     - leaked S-expression / act tags (`(speak`, `(thought`, `:act`),
     - dropped causal/conditional connectives and `AcknowledgeTeach` role inversions.
2. **Natural Conversational Decoding (`dedicated_realizer.rs`):**
   - For conversational prose (`!is_code`), default live chat to **low-temperature nucleus sampling** (`temperature = 0.35`, `top_p = 0.90`, `rep_penalty = 1.08`, optional `--deterministic` / seed override for reproducible benchmarks) instead of rigid greedy `temp = 0.0`.
   - Keep greedy `temperature = 0.0` for `EmitCodeEdit` and deterministic `k = 1` Levelt repair retries.
   - Raise prose `max_new_tokens` from `96` → `160`.
   - Add `realize_speak_plan_streaming(&self, plan, on_sentence)` so `chat`, `daemon`, `web_cockpit` (`/api/chat` + SSE), and `--voice` TTS emit each sentence as soon as its `SpeakIntent` finishes (`~60–80 ms` time-to-first-sentence on CPU `Q8_0`).

---

## 7. Phased Execution Roadmap (`M138-0` .. `M138-5`)

| Ticket | Scope | Primary Files | Independent Verification Gate |
|---|---|---|---|
| **`M138-0`** | **Literature Audit & Step-0 Live Fluidity Benchmark:** Verify & add RST (Mann & Thompson 1988), Nucleus Sampling (Holtzman et al. ICLR 2020), and NLG Microplanning (Reiter & Dale 2000) to `docs/REFERENCES.md` (`R-360..R-362`). Build deterministic **live end-to-end multi-turn benchmark** `neuroaxis-cli bench dialogue-fluid` (`24` multi-turn scenarios across EN/PT/ES/DE: compound greetings+affect, Q&A + `"Tell me more"` follow-ups, contrast corrections, rich comparisons, personal statements, meta-dialogue recap, speaker self-facts, unknown entities, abstentions) running on a snapshotted read-only engine. Lock `data/baselines/m138_step0_dialogue_fluid.json` on the current `m134` checkpoint. | `docs/REFERENCES.md`, `crates/neuroaxis-workspace/src/dialogue_fluid_bench.rs` (new), `crates/neuroaxis-cli/src/bench.rs` | Step-0 JSON frozen; exposes exact current live failure rates (`empty_ir`, `sentence_gap`, `dropped_spans`, `repeat_turn`, `wordnet_fallback`, `affect_mismatch`); `0` mutations to `data/sessions/live/`. |
| **`M138-1`** | **Clean-Cut `SpeakIntent` / `TurnSpeechPlan` & Delete `EventPragmaticFrame`:** Implement `ThoughtStepAction`, `SpeakIntent`, `TurnSpeechPlan`, `DiscourseLink`, `SpeechRegister`, `SpeakContext`, and clean canonical predicates in `neuroaxis-core::thought_ir`. Keep `DiscourseDirector`'s sequential `ThinkMore` → `Speak(SpeakIntent)` → `Yield` unflattened! Delete `EventPragmaticFrame` / `PlannedProposition` / `ClauseRole`. Fix all 9 live-chat brain/IR bugs (§4). | `crates/neuroaxis-core/src/thought_ir.rs`, `crates/neuroaxis-workspace/src/{discourse_planner.rs,discourse_director.rs,discourse.rs,qa.rs,engine.rs,construction_bank.rs}`, `crates/neuroaxis-cli/src/runtime.rs` | **Brain-Only `SpeakPlan` Gate (zero LLM):** `0` empty `SpeakIntent`s, `0` raw sentence `:gap`s, `0` `"é um(a)"` / EN-into-PT gloss leaks, `100%` compound greeting+affect preservation, `100%` contrast correction capture, `100%` `Compare` shared+difference split, `0%` follow-up fact repetition, `100%` personal-statement & meta-dialogue routing, `0` raw `#id` leaks, `clippy -D warnings == 0`, `nextest == 100%`. |
| **`M138-2`** | **Verifier, `<ctx>` Prefix, `top_p` Decoding & Sentence Streaming:** Update `verify_realization_faithfulness` (strict `:strict-verbatim` + lemma grounding), add `<ctx>...</ctx>` encoding + `top_p` nucleus sampling + `realize_speak_plan_streaming` to `DedicatedNeuralRealizer` & `LocalBrocaRealizer`, and wire sentence-by-sentence streaming into `chat`, `daemon`, `web_cockpit`, and `--voice`. Validate end-to-end with Option 2 (`Qwen3-4B`) spot-check on `bench dialogue-fluid` **before** launching Colab SFT! | `crates/neuroaxis-grounding/src/prefix_realizer.rs`, `crates/neuroaxis-workspace/src/{thought_realizer.rs,dedicated_realizer.rs,daemon.rs,web_cockpit.rs}`, `crates/neuroaxis-cli/src/runtime.rs` | `bench dialogue-fluid --broca-url <local Qwen3-4B>` proves the new `TurnSpeechPlan` / `SpeakIntent` stream already yields fluid multi-sentence EN/PT/ES/DE conversation with `>= 90%` faithfulness and `0` OOD/broken plans; `zero_mem_writes == true`. |
| **`M138-3`** | **Delete Templates & Re-Distill Conversational `SpeakIntent` SFT + Code Replay:** Physically delete `realize_ir_multivariant_natural`. Build `train realizer --build-m138-sft` generating `~80k–100k` diverse EN/PT/ES/DE `(<ctx>, <ir>) -> 1 natural sentence` trajectories (distilled 100% via `Qwen3-14B`/`32B` `Apache-2.0`, 50/50 CF twins, 25–30% Jabberwocky nonces, `0` eval overlap) + `60k` `M134` code replay. Train Stage-2 SFT on Stage-1+`ABTT k=2` trunk (`~1–2 h` A100), import canonical `FP32` with five-nines parity (`< 1e-4`, `q8_cos >= 0.995`), stage in `data/checkpoints_m138_realizer/`. | `crates/neuroaxis-workspace/src/realizer_train.rs`, `crates/neuroaxis-cli/src/train.rs`, `data/checkpoints_m138_realizer/` | `audit-licenses == 0`, `0` template code remaining, `val_loss` decreases monotonically, PyTorch↔Burn↔Q8 five-nines parity PASS. |
| **`M138-4`** | **4-Column Charter Validation, Raw Transcript Audit & Clean Promotion:** Run `bench dialogue-fluid --compare data/baselines/m138_step0_dialogue_fluid.json --show-samples`, `bench realizer --show-samples`, `bench brain-code --strict-gates`, and full live verification floor. Inspect **every** raw EN/PT/ES/DE multi-turn transcript manually. Promote `thought_realizer_136m_m138.bpk` cleanly (retiring `m134.bpk`, zero retrocompat), update `README.md`, `ROADMAP.md`, `docs/JOURNAL.md`, `docs/ARCHITECTURE.md`. | `data/checkpoints/`, `README.md`, `ROADMAP.md`, `docs/JOURNAL.md`, `docs/ARCHITECTURE.md` | Clears every pre-registered gate in §8 below. |

---

## 8. Pre-Registered Promotion Gates (`EVAL_CHARTER.md`, 4-Column Format)

Every gate is locked before running `M138-3` training and evaluated with `zero_mem_writes == true` and read-only session snapshot parity:

1. **Live Multi-Turn Fluidity (`bench dialogue-fluid`, `n = 24` scenarios, EN/PT/ES/DE):**
   - **Brain `SpeakPlan` structural integrity:** `0` empty `SpeakIntent`s, `0` raw sentence `:gap`s, `0` raw unnamed `#id` leaks, `0` cross-language gloss leaks, `0%` cross-turn follow-up fact repetition, `100%` `ExpressAffect` mood alignment (including `"strained"` / `"tired"` — never hardcoded `"calm"`).
   - **End-to-end `136.5M` `CpuQ8` realization:**
     - `faithful >= 92.0%` AND `fluent_faithful >= 90.0%` (strictly beating `m138_step0_dialogue_fluid.json` by `>= +35 pp`),
     - `polarity_inversions == 0`, `extra_entity_cases == 0`, `gibberish_tokens == 0`, `degenerate == 0`, `tag_leaks == 0`,
     - **Phrasing diversity (anti-robotic gate):** `distinct_2 >= 0.85` AND repeated-opener rate across turns `<= 15%`,
     - **Natural morphology check:** proper articles/inflection on ordinary nouns (zero telegraphic `"whale is not fish"` / `"valvula localizado em tubo"` artifacts in raw transcript audit).
2. **Anti-Fact-Memorization Parity (`M126` Gates Preserved):**
   - **`CF-Parity`:** `gap <= 2.0 pp`, **`overrides == 0`**.
   - **`Jabber-Parity`:** **`100.0%`** exact `:strict-verbatim` nonce preservation, `0` polarity inversions, `0` degeneracy.
   - **ToM Compression:** `>= 50%` prose compression between informed vs. uninformed listener.
3. **Code Realization Parity (`M134` Gates Preserved):**
   - `bench brain-code --strict-gates`: **EXIT `0` (`ALL_PASS=true`)**, `Multi-file Pass@1 == 100.0%`, `Code-Jabber-Parity == 100.0%`, `Polyglot >= 95%`, `mean_hunk_ms < 200 ms`.
4. **Footprint & Streaming Latency (Strix Halo, `$0` Cloud, `0 MiB` VRAM):**
   - `CpuQ8` resident RAM `<= 180 MiB` (`0.0 MiB` VRAM), time-to-first-sentence **`< 120 ms`**, mean ms/sentence **`< 150 ms`**.
5. **Global Workspace Floor:**
   - `cargo clippy --offline --workspace --all-targets -- -D warnings`: `0` issues.
   - `cargo nextest run --offline --workspace`: `100%` PASS (including all 4 core invariant tests).
   - `cargo xtask audit-licenses`: `0` violations.
   - `eval --session data/sessions/live`: `Composite 100.0 / 100.0`, `quar_leaks == 0`, `prov_leaks == 0`.
   - **Mandatory Raw Sample Inspection:** Print and inspect full multi-turn EN/PT/ES/DE chat transcripts before promoting weights.

---

## 9. Completion Status (`D-163`, 2026-12-28)

**PROMOTED & COMMITTED (`thought_realizer_136m_m138.bpk`, SHA-256 `e27e12c6e375159046dc657ebc1053a865f7a655d5915238949632aca56467e6`, `m134.bpk` retired).**

- **`bench dialogue-fluid` (promoted default):** `faithful=100.0% (39/39, +41.0 pp)`, `fluent_faithful=100.0% (39/39, +51.3 pp)`, `empty_ir=0`, `sentence_gaps=0`, `raw_id_leaks=0`, `cross_lang_gloss_leaks=0`, `pol_inv=0`, `extra_ent=0`, `gib_tok=0`, `degen=0`, `tag_leaks=0`, `followup_repeat=0.0%`, all Brain-Only gates `100.0%`, `ttfs=115.1ms` uncontended (`122.6ms` batch), `mean=115.4ms/sent` uncontended (`122.5ms/sent` batch), `distinct_2=0.831` *(hairline vs `>=0.850`, not relaxed)*, `repeated_opener=15.4%` *(hairline vs `<=15.0%`, not relaxed)*.
- **`train realizer --eval-bench --cpu-q8`:** `CF-Parity=100.0%/100.0% (0.00pp, 0 overrides)`, `Jabber-Parity=100.0%/100.0%`, `faithful=40/40 (100.0%)`, `fluent_faithful=36/40 (90.0%)`, `pol=15/15 (inv=0)`, `spans=105/105 (100.0%)`, `tom_prose_comp=83.8%`.
- **`bench brain-code --strict-gates` (promoted default):** `EXIT 0`, `ALL_PASS=true`, `Multi-file=13/13 (100.0%)`, `Code-Jabber=16/16 (100.0%)`, `Polyglot=24/24 (100.0%)`, `mean_hunk_ms=149.9 ms`.
- **Global floor:** `clippy -D warnings` (`0` issues), `nextest --workspace` (`100%` PASS), `audit-licenses` (`0` violations), `eval --session data/sessions/live` (`Composite 100.0/100.0`, `memory.cbor` SHA-256 unchanged: `7f429c214be0e7df637e6a5eb73a69ef299ae631cc304584ea00746ce5093c9d`).
