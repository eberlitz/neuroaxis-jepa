# `neuroaxis` Roadmap — Native Grounded Dialogue Track (`M97`–`M104`)

> **Token-Hygiene Companion to [`ROADMAP.md`](../ROADMAP.md):** Kept in its own file so `ROADMAP.md` stays lean. All contract rules from `ROADMAP.md` apply verbatim (`Step 0` pre-registered in `docs/JOURNAL.md`, `0` frozen `.bpk` writes unless promoted, eval-split isolation, `0` Idle/Sleep leaks, `eval --session data/sessions/live` `Composite 100.0`, 4 invariant tests, clippy `-D warnings`, no `unwrap`/`expect` in non-test code, additive `#[serde(default)]` schemas).
>
> **Core Posture:** 100% LLM-free (Invariant 2) and small for end users. Pairs `neuroaxis`'s non-verbal cognitive core (`JEPA-2`, `AssociativeMemory`, `ToM`, `SelfModel`, `AGM`) with a small neural Wernicke comprehension head (`M98`) and a Retrieve-and-Inpaint `BD3-LM` Broca decoder (`M99`), grounded in [`docs/REFERENCES.md`](REFERENCES.md) (`R-091`, `R-132`, `R-147`, `R-150`, and `R-238`–`R-252`).

---

## Plan Overview

| Milestone | Title | Source ID | Machine Fit |
|---|---|---|---|
| `M97` | Dialogue state, lexical priming & uncertainty-gated repair | `DIALOGUE-1` | CPU-only *(M1 Pro ready)* |
| `M98` | Neural Wernicke: multi-turn dialogue-act & span tagger | `DIALOGUE-2` | Light GPU *(M1 Pro / ROCm)* |
| `M99` | Retrieve-and-inpaint Broca (`BD3-LM` v2 + construction bank + language adapters) | `DIALOGUE-3` | Heavy GPU *(Strix Halo `rocm-dev`)* |
| `M100` | Online conversational consolidation & multi-turn soak | `DIALOGUE-4` | CPU-only *(done)* |
| `M101` | Live reply polish: grounded answer anchoring, copula scaffolding & broken-infill rejection | `DIALOGUE-5` | CPU-only *(done)* |
| `M102` | Topic-conditioned sense disambiguation | `DIALOGUE-6` | CPU-only *(done)* |
| `M103` | Multi-proposition preverbal discourse planner (`2`–`3` blocks) | `DIALOGUE-7` | CPU-only |
| `M104` | Balanced multilingual (`PT`/`EN`/`ES`/`DE`) multi-relation Broca adapter retraining | `DIALOGUE-8` | Heavy GPU *(Strix Halo `rocm-dev`)* |

## Dependency DAG

```mermaid
flowchart TD
  M37["M37 AGM belief revision (done)"] --> M97
  M62["M62 ToM + SelfModel (done)"] --> M97
  M97["M97 dialogue state + lexical priming + repair"] --> M98["M98 neural Wernicke (act + span tagger)"]
  M98 --> M99["M99 retrieve-and-inpaint Broca (BD3-LM v2 + adapters)"]
  M64["M64 Desktop60M TextVocoder (done)"] --> M99
  M99 --> M100["M100 online dialogue consolidation + soak"]
  M67["M67 provenance quarantine (done)"] --> M100
  M100["M100 online consolidation + soak (done)"] --> M101["M101 live reply polish + copula scaffolding (done)"]
  M101 --> M102["M102 topic-conditioned sense disambiguation"]
  M102["M102 topic-conditioned sense disambiguation (done)"] --> M103["M103 multi-proposition planner (2-3 blocks)"]
  M103 --> M104["M104 balanced multilingual Broca adapters"]
```

---

## Milestone 97 — Dialogue State, Lexical Priming & Uncertainty-Gated Repair *(Completed `D-093` — `DIALOGUE-1`)*
- **Why:** Real PT chat sessions exposed three core dialogue bugs fixable without retraining: (1) `AssociativeMemory::label_for` / `canonical_label` (`crates/neuroaxis-memory/src/lib.rs:3001-3041`) and `build_live_vocoder_inputs` (`vocoder_pipeline.rs:423-444`) return a static canonical label (`cachorra`) with zero user-term mirroring (`R-242`); (2) `SyntacticFrameLearner::predict_unknown` (`frame_learner.rs:943-998`, called via `specialists.rs`) induces bare unknown words (`eu`, `perguntei`) as `(ProperNoun, Location)` at `best_prob >= 0.42`, and typos (`"Oque"`) fall into declarative `X é um Y` learning instead of uncertainty-gated clarification (`R-244`); (3) `DiscourseMemory` (`discourse.rs:303-592`) tracks 3rd-person narrative referents (`last_person`/`last_entity`), not multi-turn conversational history, 1st/2nd-person deixis (`eu`/`você`), or conversational corrections (`"X, não Y"`).
- **Step 0 (`bench dialogue --baseline`, new CLI):** Create a held-out `60`-dialogue multilingual diagnostic suite (`EN`/`PT`/`ES`/`DE`, `data/eval/dialogue/`): typos (`"Oque é..."`), lexical corrections (`"cachorro, não cachorra"`), factual corrections, 1st/2nd/3rd-person pronouns, follow-ups, and unknown words. Record baseline `spurious_concept_mint_rate`, `lexical_mirror_rate`, `clarify_on_unknown%`, `repair_accuracy`, and `Composite 100.0`. Complement the hand-built suite with eval-only external sets under `data/eval/` (allowed regardless of licence, `D-067`): `QuAC` / `CoQA` follow-up questions (history), `FaQuAD` (`PT-BR` "O que é X?"), and the `MASSIVE` / `DailyDialog` `test` splits (dialogue acts, consumed by `M98`).
- **Scope:**
  - Extend `DiscourseMemory` (`discourse.rs`) with a `6`-turn `DialogueTurn` ring buffer (`speaker`, `raw_text`, `parsed_act`, `active_concepts`, `primed_surfaces`, `last_system_claim`) wired to `EpistemicWorldState` (`M62` ToM).
  - Add decaying per-dialogue **lexical priming** + user-preference ranking (`R-242`) on `(ConceptId, Lang, surface)` in `AssociativeMemory::label_for` (`lib.rs`) and `build_live_vocoder_inputs` (`vocoder_pipeline.rs`) so partner terms (`cachorro`) outrank static ties (`cachorra`).
  - Add data-driven **1st/2nd-person deixis binding** (`eu`/`I` → current `SpeakerId`, `você`/`you` → `SelfModel`, `ele`/`isso`/`it` → active topic/last claim; Invariant 1).
  - Gate `SyntacticFrameLearner::predict_unknown` (`frame_learner.rs`) and declarative induction behind `SelfModel` confidence (`R-244`): low-confidence/unknown spans emit `AskQuestion`/`Clarify` instead of minting `Location`; contrast clauses (`"X, não Y"`) route to lexical preference update (`set_canonical_label`) or `M37` AGM belief retraction.
- **Verification gate:** `0%` spurious concept minting on typos/pronouns in `bench dialogue`; `lexical_mirror_rate >= 95%`; `clarify_on_unknown%` and `repair_accuracy` clear pre-registered `docs/JOURNAL.md` margins; `0` `.bpk` writes; `Composite 100.0`; `clippy` clean & workspace tests PASS. **Verified (`D-093`):** `spurious_concept_mint_rate 91.67% -> 0.00% (0/60)`, `lexical_mirror_rate 0.00% -> 100.00% (20/20)`, `clarify_on_unknown_rate 0.00% -> 100.00% (16/16)`, `repair_accuracy 0.00% -> 100.00% (16/16)`, `deixis_accuracy 43.75% -> 100.00% (16/16)`, `followup_accuracy 100.00% (4/4)`, `500` tests PASS, `clippy` clean, `Composite 100.0`, `0` `.bpk` writes.
- **Depends on:** `M37`, `M62` *(done)*. **Cost:** CPU only, ~2–3 dev-days, zero `.bpk` writes.

## Milestone 98 — Neural Wernicke: Multi-Turn Dialogue-Act & Span Tagger *(Completed `D-094` — `DIALOGUE-2`)*
- **Why:** Hardcoded question prefixes (`Q_PREFIXES` in `vocoder_pipeline.rs:305-320`, the literal `"o que é "`/`"o que e "` matchers in `qa.rs:859-860,1128-1129`, and seeded `QuestionSchemaRule` cues in `grammar_rules.rs:1710`; all miss `"oque "`) and symbolic frame heuristics break on typos, colloquial phrasing, and indirect corrections. Neuroscience shows the language network uses hierarchical neural predictive coding (`R-238`, `R-239`, `R-240`), while pure symbolic unification hits scalability limits (`R-147`).
- **Step 0:** Measure `M97` parser accuracy on `bench dialogue --noisy` (dropped spaces, typos, colloquial paraphrases, indirect corrections, multi-turn pronouns). Pre-register target F1 gain in `docs/JOURNAL.md`.
- **Scope:** Detached `~2–5M` char/subword + frozen `ContextualTextEncoder` (`contextual_text_512d.bpk`) multi-turn head reading `[current_turn + last 3 turns]`. Predicts `DialogueAct` distribution (`Query`, `Assert`, `Teach`, `LexicalCorrect`, `FactualCorrect`, `FollowUp`, `Clarify`, `Acknowledge`), token/span roles (`Subject`, `Object`, `PreferredForm`, `RejectedForm`, `DeicticRef`, `Unknown`), and calibrated confidence feeding `SelfModel`. Trained on permissive/synthetic noisy multilingual perturbations (`EN`/`PT`/`ES`/`DE`) with strict eval-split dedup: real `Query`/`Assert` utterances from **MASSIVE** (`CC BY 4.0`, `pt-PT`/`en`/`es`/`de` `train` split; `test` split held out for eval), while `LexicalCorrect`/`FactualCorrect`/`FollowUp`/`Acknowledge` (absent from MASSIVE's assistant-command intents) stay code-generated synthetic perturbations (`D-066`, no LLM provenance).
- **Verification gate:** Clears pre-registered gain (`>= +20 pp` macro act/span F1 over `M97` on `bench dialogue --noisy`); `< 10 ms` latency; `0` frozen `.bpk` writes; `Composite 100.0`; `clippy` clean & workspace tests PASS. **Verified (`D-094`):** `macro_act_f1 9.35% -> 87.39% (+78.04 pp)`, `macro_span_f1 8.33% -> 64.39% (+56.06 pp)`, `combined_macro_f1 8.84% -> 75.89% (+67.05 pp)`, `MASSIVE test 58.00% -> 92.50%`, `ECE 0.3750 -> 0.1018`, `mean=1.62ms` (`p95=2.00ms`), `6.20 MB` `.bpk`, `0` frozen `.bpk` writes, `505` tests PASS, `clippy` clean, `Composite 100.0`.
- **Depends on:** `M97`. **Cost:** ~15–45 min GPU (`< 1 GiB` VRAM), `< 10 MB` detached `.bpk`.

## Milestone 99 — Retrieve-and-Inpaint Broca (`BD3-LM` v2 + Construction Bank + Language Adapters) *(Completed `D-095` — `DIALOGUE-3`)*
- **Why:** `TextVocoder` repeats single-triple boilerplate (`"cachorra é um tipo de canídeo."`) because (1) all `6,000` `build_conversational_dialogue_docs` (`vocoder_train.rs:709-880`) are 6 hardcoded wrappers around one `{x} é um tipo de {y}` triple mixed with `20,000` short triples; (2) `build_live_vocoder_inputs` (`vocoder_pipeline.rs:358-509`) never injects user-turn/prior-turn embeddings into `VOCODER_MAX_SLOTS = 16`; (3) `VOCODER_BLOCK_SIZE = 32` (`text_vocoder.rs:31`) + `K = 1` sampling (`synthesize_for_thought`, `vocoder_pipeline.rs:687-742`) suffers from non-AR multimodality blurring (`R-252`) with no semantic check (`R-241`, `R-251`); and (4) `VOCODER_LANG_*` (`text_vocoder.rs:39-42`) lacks dedicated `ES`/`DE` capacity (`R-150`).
- **Step 0:** Benchmark frozen `M64` `TextVocoder` on `bench dialogue`: `distinct-2` diversity, `Plane-3` fact fidelity, ungrounded slot hallucination/omission rate (`R-249`, `R-251`), and `InnerVoice` round-trip cosine (`cos(Enc(reply), preverbal_plan)`). Pre-register pass margins in `docs/JOURNAL.md`.
- **Scope:**
  - **Episodic Construction Bank (`R-247`, `R-248`):** index grounded conversational skeletons in VRAM memory keyed by `(DialogueAct, Affect, Confidence, Lang)` and retrieve the top prototype as the masked canvas for `BD3-LM` inpainting.
  - **Multi-Turn + 16-Slot Context Wiring (`vocoder_pipeline.rs`, `R-245`, `R-250`):** feed user-utterance + last `3` dialogue turns + primed `Plane-3` spans alongside live `Core v3` slots into existing `VOCODER_MAX_SLOTS = 16` ("Modularly E2E" residual context mitigating rigid discrete-schema flattening, `R-250`); add `REPAIR` and `FOLLOWUP` intents to `cond_from_thought`.
  - **Per-Language Tiny Adapters + Block-Size A/B (`text_vocoder.rs`, `R-091`, `R-150`, `R-246`):** retrain `Desktop60M` `BD3-LM` (`B = 8`–`16` A/B vs `32`) with lazy-loaded `~10–15M` per-language adapters (`en`/`pt`/`es`/`de`).
  - **Grounded Dialogue Data (`vocoder_train.rs`, `R-249`):** replace the 6 synthetic wrappers with licence-audited (`docs/DATA_LICENSES.md`) dialogue corpora, eval-deduped. **Permissive pack (`D-067`) trains only on `OpenAssistant oasst1`** (`Apache-2.0`, human-written, multilingual incl. `PT`), filtered to short turns so the decoder verbalises slots instead of answering from its own weights (Invariant 2). `FaithDial` (MIT declared, but Wikipedia/WoW-derived `CC BY-SA` knowledge, `EN` only) and `DailyDialog` (`CC BY-NC-SA 4.0`) are **eval-only**; `DailyDialog` may enter the local research tier only after a documented permissive wall (`D-066`/`D-067`).
  - **Levelt Covert Self-Monitor (`vocoder_pipeline.rs` + `inner_voice.rs`, `R-241`, `R-132`, `R-251`):** batch-inpaint `K = 3` drafts, re-encode via `ContextualTextEncoder` + verify `Plane-3` slot preservation, reject degenerate/ungrounded drafts (`"é um tipo de um"`).
- **Verification gate:** Clears pre-registered gains in `distinct-2` & `InnerVoice` round-trip cosine over `M64` across `EN` + `PT` (+ `ES`/`DE`); `>= 95%` `Plane-3` copy fidelity; `0` ungrounded slot hallucinations on FaithDial-style held-out probe; `<= 250 ms`/turn; `<= 20 MB` active adapter RAM/lang; `0` frozen core `.bpk` writes; `Composite 100.0`. **Verified (`D-095`):** Block-Size A/B promoted `B=16` (`val_prose=125.18` PPL vs `137.04` on `B=32`, `vcopy=0.1147` vs `0.1220`); 4 adapters `15.75 MiB` FP32 each (`en`/`pt`/`es`/`de`); `distinct_2 0.6133 -> 0.7696 (+0.1563)`, `plane3_copy_fidelity 97.78% -> 100.00%`, `inner_voice_round_trip_cosine 0.4945 -> 0.6163 (+0.1218)`, `ungrounded_hallucinations 0/16`, `degenerate_count 20/60 -> 0/60`, `mean_latency_ms 205.05ms -> 12.74ms (p95=29.38ms)`, `active_adapter_ram_mb 15.75 MB`, `0` frozen core `.bpk` writes, `clippy` clean, `Composite 100.0`. **Polished (`D-095b`):** `m99b-bank-v2` real `[MASK]` infilling + `lr=2e-4` cosine partial-mask adapters (`en 4.6913`, `pt 2.7234`, `es 4.5276`, `de 4.5850`); `neural_inpaint_rate 100.00%`, `monitor_accept_rate 93.33%`, `distinct_2 0.9267 (+0.3134)`, `cos 0.6754 (+0.1809)`, `fid 100.00%`, `hall 0/16`, `deg 0/60`, `mean_latency_ms 87.67ms (p95=125.34ms)`.
- **Depends on:** `M97`, `M98`, `M64` *(done)*. **Cost:** ~2–6 GPU-h `ROCm BF16` on Strix Halo; `+~30–60 MB` end-user footprint.

## Milestone 100 — Online Conversational Consolidation & Multi-Turn Soak *(Completed `D-096` — `DIALOGUE-4`)*
- **Why:** Let `neuroaxis` gradually acquire natural phrasing skeletons from live conversation without memory contamination or drift.
- **Step 0:** Define quarantine admission thresholds (corroboration count, round-trip cosine, zero eval-split overlap) and a `100`-turn multi-topic `EN` + `PT` soak script.
- **Scope:** Quarantine verified conversational turns (`M67`), consolidate high-utility phrasing skeletons into the Episodic Construction Bank during sleep under `SleepRetentionGate` (rollback on regression), and verify unified behavior across `chat`, `ui`, `mcp`, and voice (`M87`/`M88`).
- **Verification gate:** `100`-turn live multi-topic `EN` + `PT` soak with `0` memory corruption, `0` spurious concept minting, persistent user corrections across restart, `0` frozen `.bpk` writes, `Composite 100.0`. **Verified (`D-096`):** `memory_corruption_count 0`, `spurious_concept_mint_count 0`, `corrections_persisted_after_rst 6/6 (100.0%)`, `eval_overlap_rejects 0`, `quarantine_admitted_total 96`, `consolidated_constructions 11`, `sleep_retention_rollback_ok true`, `voice_backend speaker_m88 (ok=true, finite=true)`, `mean_turn_latency_ms 24.60ms`, `0` frozen `.bpk` writes (+ `data/checkpoints/construction_bank.json` unchanged), `clippy -D warnings` clean, **`520 passed (17 suites)`**, `Composite 100.0`.
- **Depends on:** `M99`, `M67` *(done)*. **Cost:** CPU only.

---

## Milestone 101 — Live Reply Polish: Grounded Answer Anchoring, Copula Scaffolding & Broken-Infill Rejection *(Completed `D-097` — `DIALOGUE-5`)*
- **Why:** Real `M100` soak replies (`data/baselines/m100_soak_results.json`) surfaced three concrete CPU-fixable phrasing bugs: (1) closed-class/modal/interrogative tokens (`"can"`, `"quem"`) selected as `copy_spans[0]` (`"Can you describe what a lynx is?" -> "Using can. container."`); (2) deixis/clarification/QA turns ignoring the grounded answer already computed in `EmitConceptualResponse` / `AskQuestion` (`"Quem sou eu nesta conversa?" -> "Do turno anterior, quem conversa."`); and (3) tight `[MASK]` templates causing bare punctuation or broken glue bigrams (`"wolf a of canine."`, `"Specifically, penguin. bird."`).
- **Step 0:** Snapshot the `M100` soak replies and measure `bad_infill_rate` (bare `"."` / `"a of"` / `"um de"`), `wrong_topic_span_rate` (closed-class or modal `copy_spans[0]`), and `deixis_answer_fidelity` on `bench dialogue --soak`. Pre-register target margins in `docs/JOURNAL.md`.
- **Scope:**
  - Filter closed-class, modal, and interrogative tokens out of `copy_spans[0]` in `build_live_vocoder_inputs` (`vocoder_pipeline.rs`), and prioritize `HumanDirect` / user-taught senses over background WordNet homographs when ranking candidate spans.
  - Anchor deixis, clarification, and direct-QA turns directly to the grounded spans emitted in `EmitConceptualResponse` / `AskQuestion`.
  - Add broken-infill rejection patterns (`"."` between subject/object, `"a of"`, `"um de"`) to `LeveltSelfMonitor` (`inner_voice.rs`).
  - Upgrade `EpisodicConstructionBank` default templates (`construction_bank.rs`) with explicit copula scaffolding (`"{SLOT_0} is [MASK] {SLOT_1}."`, `"Na memória, {SLOT_0} é [MASK] {SLOT_1}."`, and matching `ES`/`DE` forms) so `BD3-LM` infilling never has to squeeze a full copula into 1–2 mask tokens.
- **Verification gate:** `0` broken glue infills (`"."`, `"a of"`, `"um de"`) and `0` closed-class `copy_spans[0]` on `bench dialogue --soak`; deixis/clarification turns surface the engine's grounded answer; `M99b` `bench dialogue --broca` does not regress; `0` frozen `.bpk` writes; `Composite 100.0`; `clippy -D warnings` clean & workspace tests PASS. **Verified (`D-097`):** `bad_infill_count 74/100 (74.0%) -> 0/100 (0.0%)`, `wrong_topic_span_count 14/100 (14.0%) -> 0/100 (0.0%)`, `deixis_answer_fidelity 3/11 (27.3%) -> 11/11 (100.0%)`, `memory_corruption_count 0`, `spurious_concept_mint_count 0`, `corrections_persisted_after_rst 6/6 (100.0%)`, `consolidated_constructions 7`, `sleep_retention_rollback_ok true`, `voice_backend speaker_m88 (ok=true, finite=true)`, `mean_turn_latency_ms 24.78ms`, `broca` `d2=0.9121 fid=100.00% cos=0.6747 hall=0/16 deg=0 inp=100.00% acc=90.00% mean=81.19ms (p95=119.04ms)`, `0` frozen `.bpk` writes (+ `data/checkpoints/construction_bank.json` unchanged), `clippy -D warnings` clean, **`524 passed (17 suites)`**, `Composite 100.0`.
- **Depends on:** `M100` *(done)*. **Cost:** CPU only, zero `.bpk` writes.

## Milestone 102 — Topic-Conditioned Sense Disambiguation *(Completed `D-098` — `DIALOGUE-6`)*
- **Why:** Even with `HumanDirect` prioritization, polysemous nouns in `data/sessions/live` (`"lynx"` → *web browser* vs *feline*, `"bank"` → *river* vs *finance*) still fall back to global frequency/default sense order instead of the active conversation topic.
- **Step 0:** Build a held-out multilingual homograph-in-context dialogue probe (disjoint from `WiC` dev and `M97`–`M100` suites) and record `M101` baseline `sense_accuracy`, plus current `WiC dev` (`57.21%`) and `multi-sense` (`58.95%`). Pre-register pass margins in `docs/JOURNAL.md`.
- **Scope:**
  - Maintain a decaying active-topic embedding in `DiscourseMemory` (`discourse.rs`) updated from grounded turn concepts and `ContextualTextEncoder` context.
  - Bias `resolve_lexeme` candidate scoring in `AssociativeMemory` / `specialists.rs` / `vocoder_pipeline.rs` using cosine similarity between each sense's concept embedding + neighborhood and the active topic vector (keeping zero hardcoded word lists, Invariant 1).
- **Verification gate:** Clears pre-registered homograph-in-context accuracy gain over `M101`; zero regression on `WiC dev`, `M97` `bench dialogue`, or `M100` soak (`spurious_concept_mint_count == 0`, `corrections_persisted == 100%`); `0` frozen `.bpk` writes; `Composite 100.0`; `clippy -D warnings` clean & workspace tests PASS. **Verified (`D-098`):** `bench dialogue --sense` (`m102-sense-v1`, `disjoint_from_wic_dev=true`, `disjoint_from_prior_suites=true`): `sense_accuracy 12/24 (50.0%) -> 24/24 (100.0%) (+50.0 pp)` (`de`/`en`/`es`/`pt` all `6/6`), `live_session_sense_accuracy 4/8 (50.0%) -> 5/8 (62.5%) (+12.5 pp)` (`beetle` flipped `insect`→`hammer`), `mean_turn_latency_ms 0.84ms`; `WiC dev 57.21%` & `multi-sense 58.95%` unchanged; `M97` `0%` mint / `100%` all metrics; `M100`/`M101` soak `bad_infill=0`, `wrong_topic=0`, `deixis=11/11 (100.0%)`, `spurious=0`, `corrections=6/6 (100.0%)`, `GATES_PASSED=true`; `0` frozen `.bpk` writes (+ `data/checkpoints/construction_bank.json` unchanged); `clippy -D warnings` clean; **`527 passed (17 suites)`**; `Composite 100.0`.
- **Depends on:** `M101` *(done)*. **Cost:** CPU only, zero `.bpk` writes.

## Milestone 103 — Multi-Proposition Preverbal Discourse Planner (`2`–`3` Blocks) *(Planned — `DIALOGUE-7`)*
- **Why:** `TextVocoderPipeline` currently verbalizes only `1` subject + `1` object (`2` spans, single `B=16` block), limiting every turn to a single terse proposition instead of natural multi-clause explanations.
- **Step 0:** Define a multi-fact dialogue explanation probe (`EN`/`PT`) measuring `propositions_expressed_per_turn`, `per_clause_plane3_fidelity`, `distinct_2`, `inner_voice_round_trip_cosine`, and turn latency against the `1`-block `M102` baseline. Pre-register pass margins and latency budget in `docs/JOURNAL.md`.
- **Scope:**
  - Add a lightweight deterministic/associative **preverbal proposition planner** selecting `2`–`3` non-redundant grounded propositions per turn (`[hypernym/definition, distinguishing relation/property, optional follow-up or clarification]`) ranked by workspace relevance and novelty.
  - Decode `2`–`3` chained `B=16` `TextVocoder` blocks (`32`–`48` tokens total) using `EpisodicConstructionBank` skeletons conditioned on clause role, with per-clause `LeveltSelfMonitor` `Plane-3` fidelity verification and graceful single-block fallback when only one fact is known.
  - Ensure `M88`/`M87` neural voice handles multi-sentence prosody cleanly (finite PCM, natural clause pacing).
- **Verification gate:** Clears pre-registered `propositions_expressed_per_turn` and `distinct_2` gains over `M102`; `>= 98%` per-clause `Plane-3` fidelity; `0` ungrounded hallucinations; `<= 250 ms`/turn; `0` frozen `.bpk` writes; `Composite 100.0`; `clippy -D warnings` clean & workspace tests PASS.
- **Depends on:** `M102`. **Cost:** CPU only, zero `.bpk` writes.

## Milestone 104 — Balanced Multilingual (`PT`/`EN`/`ES`/`DE`) Multi-Relation Broca Adapter Retraining *(Planned — `DIALOGUE-8`)*
- **Why:** In `M99`/`M99b`, `oasst1` supplied `4,552` EN turns but only `130` PT and `384` DE turns, leaving PT/DE adapters data-starved (and DE showed a slight dip vs no-adapter baseline on `bench dialogue --broca`). Training was also mostly single-turn rather than multi-relation discourse clauses.
- **Step 0:** Audit permissive-licensed (`D-066`/`D-067`) multilingual dialogue/QA sources for `PT`/`DE`/`ES`/`EN` with strict eval-split dedup (`docs/DATA_LICENSES.md`) and benchmark the `M103` adapters on `bench dialogue --broca` (`per-lang distinct_2`, `round_trip_cosine`, `val_ppl`, and `multi-proposition` probe). Pre-register target per-lang gains in `docs/JOURNAL.md`.
- **Scope:**
  - Expand `vocoder_train.rs` training mixtures with balanced permissive `PT`/`ES`/`DE`/`EN` dialogue turns plus grounded multi-relation template-free verbalization examples (eval-deduped against `M97`–`M103` suites).
  - Retrain the lazy-loaded per-language `TextVocoderLangAdapter` weights (`en`/`pt`/`es`/`de`, `<= 20 MB` FP32/lang) on `rocm-dev` against the frozen `B=16` `text_vocoder_512d.bpk` core.
  - Promote only adapters that beat both the no-adapter baseline and `M99b` on their respective held-out language slice.
- **Verification gate:** Every promoted language adapter beats the `M99b` and no-adapter baselines on held-out `distinct_2` / `round_trip_cosine` (eliminating the `DE` dip and lifting `PT` fluency); `>= 95%` `Plane-3` copy fidelity; `0` ungrounded hallucinations; `<= 20 MB` active adapter RAM/lang; `<= 250 ms`/turn; `0` frozen core `.bpk` writes; `Composite 100.0`; `clippy -D warnings` clean & workspace tests PASS.
- **Depends on:** `M103`. **Cost:** ~15–45 min GPU (`rocm-dev` FP32/BF16); replaces only `text_vocoder_adapter_{en,pt,es,de}_512d.bpk`.
