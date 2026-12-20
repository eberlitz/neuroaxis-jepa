# `neuroaxis` Roadmap — Native Grounded Dialogue Track (`M97`–`M100`)

> **Token-Hygiene Companion to [`ROADMAP.md`](../ROADMAP.md):** Kept in its own file so `ROADMAP.md` stays lean. All contract rules from `ROADMAP.md` apply verbatim (`Step 0` pre-registered in `docs/JOURNAL.md`, `0` frozen `.bpk` writes unless promoted, eval-split isolation, `0` Idle/Sleep leaks, `eval --session data/sessions/live` `Composite 100.0`, 4 invariant tests, clippy `-D warnings`, no `unwrap`/`expect` in non-test code, additive `#[serde(default)]` schemas).
>
> **Core Posture:** 100% LLM-free (Invariant 2) and small for end users. Pairs `neuroaxis`'s non-verbal cognitive core (`JEPA-2`, `AssociativeMemory`, `ToM`, `SelfModel`, `AGM`) with a small neural Wernicke comprehension head (`M98`) and a Retrieve-and-Inpaint `BD3-LM` Broca decoder (`M99`), grounded in [`docs/REFERENCES.md`](REFERENCES.md) (`R-091`, `R-132`, `R-147`, `R-150`, and `R-238`–`R-252`).

---

## Plan Overview

| Milestone | Title | Source ID | Machine Fit |
|---|---|---|---|
| `M97` | Dialogue state, lexical priming & uncertainty-gated repair *(done, `D-090`)* | `DIALOGUE-1` | CPU-only *(M1 Pro ready)* |
| `M98` | Neural Wernicke: multi-turn dialogue-act & span tagger | `DIALOGUE-2` | Light GPU *(M1 Pro / ROCm)* |
| `M99` | Retrieve-and-inpaint Broca (`BD3-LM` v2 + construction bank + language adapters) | `DIALOGUE-3` | Heavy GPU *(Strix Halo `rocm-dev`)* |
| `M100` | Online conversational consolidation & multi-turn soak | `DIALOGUE-4` | CPU-only |

## Dependency DAG

```mermaid
flowchart TD
  M37["M37 AGM belief revision (done)"] --> M97
  M62["M62 ToM + SelfModel (done)"] --> M97
  M97["M97 dialogue state + lexical priming + repair (done)"] --> M98["M98 neural Wernicke (act + span tagger)"]
  M98 --> M99["M99 retrieve-and-inpaint Broca (BD3-LM v2 + adapters)"]
  M64["M64 Desktop60M TextVocoder (done)"] --> M99
  M99 --> M100["M100 online dialogue consolidation + soak"]
  M67["M67 provenance quarantine (done)"] --> M100
```

---

## Milestone 97 — Dialogue State, Lexical Priming & Uncertainty-Gated Repair *(Completed — `DIALOGUE-1`, `D-090`)*
- **Why:** Real PT chat sessions exposed three core dialogue bugs fixable without retraining: (1) `AssociativeMemory::label_for` / `canonical_label` (`crates/neuroaxis-memory/src/lib.rs:3001-3041`) and `build_live_vocoder_inputs` (`vocoder_pipeline.rs:423-444`) return a static canonical label (`cachorra`) with zero user-term mirroring (`R-242`); (2) `SyntacticFrameLearner::predict_unknown` (`frame_learner.rs:943-998`, called via `specialists.rs`) induces bare unknown words (`eu`, `perguntei`) as `(ProperNoun, Location)` at `best_prob >= 0.42`, and typos (`"Oque"`) fall into declarative `X é um Y` learning instead of uncertainty-gated clarification (`R-244`); (3) `DiscourseMemory` (`discourse.rs:303-592`) tracks 3rd-person narrative referents (`last_person`/`last_entity`), not multi-turn conversational history, 1st/2nd-person deixis (`eu`/`você`), or conversational corrections (`"X, não Y"`).
- **Step 0 (`bench dialogue --baseline`, new CLI):** Create a held-out `60`-dialogue multilingual diagnostic suite (`EN`/`PT`/`ES`/`DE`, `data/eval/dialogue/`): typos (`"Oque é..."`), lexical corrections (`"cachorro, não cachorra"`), factual corrections, 1st/2nd/3rd-person pronouns, follow-ups, and unknown words. Record baseline `spurious_concept_mint_rate`, `lexical_mirror_rate`, `clarify_on_unknown%`, `repair_accuracy`, and `Composite 100.0`. Complement the hand-built suite with eval-only external sets under `data/eval/` (allowed regardless of licence, `D-067`): `QuAC` / `CoQA` follow-up questions (history), `FaQuAD` (`PT-BR` "O que é X?"), and the `MASSIVE` / `DailyDialog` `test` splits (dialogue acts, consumed by `M98`).
- **Scope:**
  - Extend `DiscourseMemory` (`discourse.rs`) with a `6`-turn `DialogueTurn` ring buffer (`speaker`, `raw_text`, `parsed_act`, `active_concepts`, `primed_surfaces`, `last_system_claim`) wired to `EpistemicWorldState` (`M62` ToM).
  - Add decaying per-dialogue **lexical priming** + user-preference ranking (`R-242`) on `(ConceptId, Lang, surface)` in `AssociativeMemory::label_for` (`lib.rs`) and `build_live_vocoder_inputs` (`vocoder_pipeline.rs`) so partner terms (`cachorro`) outrank static ties (`cachorra`).
  - Add data-driven **1st/2nd-person deixis binding** (`eu`/`I` → current `SpeakerId`, `você`/`you` → `SelfModel`, `ele`/`isso`/`it` → active topic/last claim; Invariant 1).
  - Gate `SyntacticFrameLearner::predict_unknown` (`frame_learner.rs`) and declarative induction behind `SelfModel` confidence (`R-244`): low-confidence/unknown spans emit `AskQuestion`/`Clarify` instead of minting `Location`; contrast clauses (`"X, não Y"`) route to lexical preference update (`set_canonical_label`) or `M37` AGM belief retraction.
- **Verification gate:** `0%` spurious concept minting on typos/pronouns in `bench dialogue`; `lexical_mirror_rate >= 95%`; `clarify_on_unknown%` and `repair_accuracy` clear pre-registered `docs/JOURNAL.md` margins; `0` `.bpk` writes; `Composite 100.0`; `clippy` clean & workspace tests PASS.
- **Depends on:** `M37`, `M62` *(done)*. **Cost:** CPU only, ~2–3 dev-days, zero `.bpk` writes.
- **Outcome (`D-090`, `bench dialogue`, live session, `60` dialogues):** `spurious_concept_mint_rate 87.1% -> 0.0%`, `clarify_on_unknown 0.0% -> 100.0%`, `lexical_mirror_rate 0.0% -> 100.0%`, `repair_accuracy 20.0% -> 100.0%`; `EN`/`PT` teach controls held at `100%` with `0` over-clarification. Implemented as a `6`-turn `DialogueTurn` ring in `DiscourseMemory`, runtime-only decaying lexical primes in `AssociativeMemory::label_for`/`preferred_label` (also used by `build_live_vocoder_inputs`), `Speaker`/`Addressee` `PronounRule` deixis seeds (`EN`/`PT`; merged into older sessions on load), and a `dialogue.rs` gate (contrast repair -> `set_canonical_label` or AGM `contradict_relation` + relearn; `Clarify` action on typos, unknown words in questions, unparsable languages and sub-`SelfModel`-floor frame predictions). Honest limits: `ES`/`DE` teach controls now clarify instead of silently learning nothing (`0/1` at Step 0 too: the live grammar has no `ES`/`DE` "is a" pattern); the hand-built suite is small and the external `QuAC`/`CoQA`/`FaQuAD` sets were deferred to `M98`; a reply to a `Clarify` (`"é um animal"`) is not yet bound to the clarified surface.

## Milestone 98 — Neural Wernicke: Multi-Turn Dialogue-Act & Span Tagger *(Planned — `DIALOGUE-2`)*
- **Why:** Hardcoded question prefixes (`Q_PREFIXES` in `vocoder_pipeline.rs:305-320`, the literal `"o que é "`/`"o que e "` matchers in `qa.rs:859-860,1128-1129`, and seeded `QuestionSchemaRule` cues in `grammar_rules.rs:1710`; all miss `"oque "`) and symbolic frame heuristics break on typos, colloquial phrasing, and indirect corrections. Neuroscience shows the language network uses hierarchical neural predictive coding (`R-238`, `R-239`, `R-240`), while pure symbolic unification hits scalability limits (`R-147`).
- **Step 0:** Measure `M97` parser accuracy on `bench dialogue --noisy` (dropped spaces, typos, colloquial paraphrases, indirect corrections, multi-turn pronouns). Pre-register target F1 gain in `docs/JOURNAL.md`.
- **Scope:** Detached `~2–5M` char/subword + frozen `ContextualTextEncoder` (`contextual_text_512d.bpk`) multi-turn head reading `[current_turn + last 3 turns]`. Predicts `DialogueAct` distribution (`Query`, `Assert`, `Teach`, `LexicalCorrect`, `FactualCorrect`, `FollowUp`, `Clarify`, `Acknowledge`), token/span roles (`Subject`, `Object`, `PreferredForm`, `RejectedForm`, `DeicticRef`, `Unknown`), and calibrated confidence feeding `SelfModel`. Trained on permissive/synthetic noisy multilingual perturbations (`EN`/`PT`/`ES`/`DE`) with strict eval-split dedup: real `Query`/`Assert` utterances from **MASSIVE** (`CC BY 4.0`, `pt-PT`/`en`/`es`/`de` `train` split; `test` split held out for eval), while `LexicalCorrect`/`FactualCorrect`/`FollowUp`/`Acknowledge` (absent from MASSIVE's assistant-command intents) stay code-generated synthetic perturbations (`D-066`, no LLM provenance).
- **Verification gate:** Clears pre-registered gain (`>= +20 pp` macro act/span F1 over `M97` on `bench dialogue --noisy`); `< 10 ms` latency; `0` frozen `.bpk` writes; `Composite 100.0`; `clippy` clean & workspace tests PASS.
- **Depends on:** `M97`. **Cost:** ~15–45 min GPU (`< 1 GiB` VRAM), `< 10 MB` detached `.bpk`.

## Milestone 99 — Retrieve-and-Inpaint Broca (`BD3-LM` v2 + Construction Bank + Language Adapters) *(Planned — `DIALOGUE-3`)*
- **Why:** `TextVocoder` repeats single-triple boilerplate (`"cachorra é um tipo de canídeo."`) because (1) all `6,000` `build_conversational_dialogue_docs` (`vocoder_train.rs:709-880`) are 6 hardcoded wrappers around one `{x} é um tipo de {y}` triple mixed with `20,000` short triples; (2) `build_live_vocoder_inputs` (`vocoder_pipeline.rs:358-509`) never injects user-turn/prior-turn embeddings into `VOCODER_MAX_SLOTS = 16`; (3) `VOCODER_BLOCK_SIZE = 32` (`text_vocoder.rs:31`) + `K = 1` sampling (`synthesize_for_thought`, `vocoder_pipeline.rs:687-742`) suffers from non-AR multimodality blurring (`R-252`) with no semantic check (`R-241`, `R-251`); and (4) `VOCODER_LANG_*` (`text_vocoder.rs:39-42`) lacks dedicated `ES`/`DE` capacity (`R-150`).
- **Step 0:** Benchmark frozen `M64` `TextVocoder` on `bench dialogue`: `distinct-2` diversity, `Plane-3` fact fidelity, ungrounded slot hallucination/omission rate (`R-249`, `R-251`), and `InnerVoice` round-trip cosine (`cos(Enc(reply), preverbal_plan)`). Pre-register pass margins in `docs/JOURNAL.md`.
- **Scope:**
  - **Episodic Construction Bank (`R-247`, `R-248`):** index grounded conversational skeletons in VRAM memory keyed by `(DialogueAct, Affect, Confidence, Lang)` and retrieve the top prototype as the masked canvas for `BD3-LM` inpainting.
  - **Multi-Turn + 16-Slot Context Wiring (`vocoder_pipeline.rs`, `R-245`, `R-250`):** feed user-utterance + last `3` dialogue turns + primed `Plane-3` spans alongside live `Core v3` slots into existing `VOCODER_MAX_SLOTS = 16` ("Modularly E2E" residual context mitigating rigid discrete-schema flattening, `R-250`); add `REPAIR` and `FOLLOWUP` intents to `cond_from_thought`.
  - **Per-Language Tiny Adapters + Block-Size A/B (`text_vocoder.rs`, `R-091`, `R-150`, `R-246`):** retrain `Desktop60M` `BD3-LM` (`B = 8`–`16` A/B vs `32`) with lazy-loaded `~10–15M` per-language adapters (`en`/`pt`/`es`/`de`).
  - **Grounded Dialogue Data (`vocoder_train.rs`, `R-249`):** replace the 6 synthetic wrappers with licence-audited (`docs/DATA_LICENSES.md`) dialogue corpora, eval-deduped. **Permissive pack (`D-067`) trains only on `OpenAssistant oasst1`** (`Apache-2.0`, human-written, multilingual incl. `PT`), filtered to short turns so the decoder verbalises slots instead of answering from its own weights (Invariant 2). `FaithDial` (MIT declared, but Wikipedia/WoW-derived `CC BY-SA` knowledge, `EN` only) and `DailyDialog` (`CC BY-NC-SA 4.0`) are **eval-only**; `DailyDialog` may enter the local research tier only after a documented permissive wall (`D-066`/`D-067`).
  - **Levelt Covert Self-Monitor (`vocoder_pipeline.rs` + `inner_voice.rs`, `R-241`, `R-132`, `R-251`):** batch-inpaint `K = 3` drafts, re-encode via `ContextualTextEncoder` + verify `Plane-3` slot preservation, reject degenerate/ungrounded drafts (`"é um tipo de um"`).
- **Verification gate:** Clears pre-registered gains in `distinct-2` & `InnerVoice` round-trip cosine over `M64` across `EN` + `PT` (+ `ES`/`DE`); `>= 95%` `Plane-3` copy fidelity; `0` ungrounded slot hallucinations on FaithDial-style held-out probe; `<= 250 ms`/turn; `<= 20 MB` active adapter RAM/lang; `0` frozen core `.bpk` writes; `Composite 100.0`.
- **Depends on:** `M97`, `M98`, `M64` *(done)*. **Cost:** ~2–6 GPU-h `ROCm BF16` on Strix Halo; `+~30–60 MB` end-user footprint.

## Milestone 100 — Online Conversational Consolidation & Multi-Turn Soak *(Planned — `DIALOGUE-4`)*
- **Why:** Let `neuroaxis` gradually acquire natural phrasing skeletons from live conversation without memory contamination or drift.
- **Step 0:** Define quarantine admission thresholds (corroboration count, round-trip cosine, zero eval-split overlap) and a `100`-turn multi-topic `EN` + `PT` soak script.
- **Scope:** Quarantine verified conversational turns (`M67`), consolidate high-utility phrasing skeletons into the Episodic Construction Bank during sleep under `SleepRetentionGate` (rollback on regression), and verify unified behavior across `chat`, `ui`, `mcp`, and voice (`M87`/`M88`).
- **Verification gate:** `100`-turn live multi-topic `EN` + `PT` soak with `0` memory corruption, `0` spurious concept minting, persistent user corrections across restart, `0` frozen `.bpk` writes, `Composite 100.0`.
- **Depends on:** `M99`, `M67` *(done)*. **Cost:** CPU only.
