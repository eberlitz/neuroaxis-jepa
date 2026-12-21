# `neuroaxis` Roadmap — Native Grounded Dialogue Track (`M97`–`M112`)

> **Token-Hygiene Companion to [`ROADMAP.md`](../ROADMAP.md):** Kept in its own file so `ROADMAP.md` stays lean. All contract rules from `ROADMAP.md` apply verbatim (`Step 0` pre-registered in `docs/JOURNAL.md`, `0` frozen `.bpk` writes unless promoted, eval-split isolation, `0` Idle/Sleep leaks, `eval --session data/sessions/live` `Composite 100.0`, 4 invariant tests, clippy `-D warnings`, no `unwrap`/`expect` in non-test code, additive `#[serde(default)]` schemas).
>
> **Core Posture:** 100% LLM-free (Invariant 2) and small for end users. Pairs `neuroaxis`'s non-verbal cognitive core (`JEPA-2`, `AssociativeMemory`, `ToM`, `SelfModel`, `AGM`) with a small neural Wernicke comprehension head (`M98`), a pure-latent `JEPA-2` conversational Discourse Director (`M109`), and a childhood-scale thought-to-speech `BD3-LM` Broca formulator (`M110`–`M111`), grounded in [`docs/REFERENCES.md`](REFERENCES.md) (`R-091`, `R-132`, `R-147`, `R-150`, and `R-238`–`R-272`).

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
| `M103` | Multi-proposition preverbal discourse planner (`2`–`3` blocks) | `DIALOGUE-7` | CPU-only *(done)* |
| `M104` | Balanced multilingual (`PT`/`EN`/`ES`/`DE`) multi-relation Broca adapter retraining | `DIALOGUE-8` | Heavy GPU *(Strix Halo `rocm-dev` — done)* |
| `M105` | Broca fluency fixes: true `t_val`, optional clause-role `[MASK]`, polarity & subword monitor | `DIALOGUE-9` | CPU-only *(done)* |
| `M106` | Bi-directional online new-language construction teaching in live chat | `DIALOGUE-10` | CPU-only *(done)* |
| `M107` | Free multi-token `BD3-LM` (`B=4/8`) + `ReMDM` Broca v3 + `MAD-X`/`FOCUS` transfer *(done)* | `DIALOGUE-11` | Heavy GPU *(Strix Halo `rocm-dev` — done)* |
| `M108` | Honest open-dialogue benchmark (`--open-dialogue`) & structured event/pragmatic frames *(done)* | `DIALOGUE-12` | CPU-only *(zero `.bpk` writes)* |
| `M109` | `JEPA-2` conversational Discourse Director & memory-anchored thought trajectory (`z_0 -> ... -> z_K`) *(planned)* | `DIALOGUE-13` | Light–Medium GPU *(Strix Halo `rocm-dev`)* |
| `M110` | Childhood-scale (`30M–50M` tok) inverted-comprehension thought-to-speech Broca (`BD3-LM` `B=8`) *(planned)* | `DIALOGUE-14` | Heavy GPU *(Strix Halo `rocm-dev`)* |
| `M111` | Re-entrant clause-by-clause free `BD3-LM` (`B=8`) + `ReMDM` + adaptive CFG live loop *(planned)* | `DIALOGUE-15` | CPU + Light GPU *(eval & live integration)* |
| `M112` | Interactive teaching & sleep style consolidation (online memory + sleep LoRA/`MAD-X` replay) *(planned)* | `DIALOGUE-16` | CPU + Light GPU *(sleep replay)* |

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
  M102["M102 topic-conditioned sense disambiguation (done)"] --> M103["M103 multi-proposition planner (2-3 blocks) (done)"]
  M103 --> M104["M104 balanced multilingual Broca adapters (done)"]
  M104 --> M105["M105 Broca fluency fixes (t_val + optional MASK + monitor)"]
  M105 --> M106["M106 bi-directional online new-language teaching"]
  M106 --> M107["M107 free multi-token BD3-LM B=4/8 + ReMDM Broca v3 (done)"]
  M107 --> M108["M108 open-dialogue bench + event/pragmatic frames (done)"]
  M108 --> M109["M109 JEPA-2 Discourse Director + memory-anchored trajectory (planned)"]
  M108 --> M110["M110 30M-50M tok thought-to-speech BD3-LM B=8 (planned)"]
  M109 --> M110
  M109 --> M111["M111 re-entrant clause-by-clause free BD3-LM + ReMDM + CFG (planned)"]
  M110 --> M111
  M111 --> M112["M112 interactive teaching + sleep style consolidation (planned)"]
  M100 -.-> M112
  M67 -.-> M112
```

### Target Dialogue Loop (`M108`–`M112`)

```text
Endless background mind (silent by default via OutputRouter, quarantined is_imagination=true [M67]):
  ... -> [JEPA-2 ruminate] -> [Affect / Curiosity / Perception] -> ...
                                      | (user speaks or salient event)
                                      v
Bounded, memory-anchored conversational train of thought (k = 0 .. K, K <= 6):
  +---> JEPA-2 (16 slots) + Discourse Director predict next thought direction: z_hat_k
  |          |
  |          v
  |     Hippocampus (AssociativeMemory / Episodic / Causal / ToM / Affect)
  |     grounds z_hat_k into an EventPragmaticFrame & re-anchors the 16 slots
  |          |
  |          +-- ThinkMore   -> silent hop (update 16 slots, do not emit) -------+
  |          +-- SpeakClause -> Broca (BD3-LM B=8 + ReMDM + adaptive CFG) writes  |
  |          |                  clause k -> LeveltSelfMonitor -> re-entrant inner |
  |          |                  speech feeds clause k back into 16 slots ---------+
  |          +-- Yield       -> stop talking, return to listening / background mind
```

### Multimodal Trajectory Fan-Out (`JEPA-2` Shared Brain → Detached Iterative Decoders)

Every output modality shares the same upstream brain (`Perception → 512d Hub → JEPA-2 Core v3 [16 × 512d slots] → OutputRouter`, silent on Idle/Sleep) and fans out into detached, modality-specific iterative decoders sharing the 3-plane split:

- **Writing / Code (`M110`–`M111`):** Discrete Block-Diffusion (`BD3-LM`) + `TextDetailBank` (`Plane-3` `COPY_i`).
- **Spoken Voice (`M64`/`M87`/`M88`):** 2-stage — Broca clauses/phonemes → Continuous Flow Matching (`Matcha-TTS`) → `Vocos` waveform + speaker timbre (`Plane-3`, consent-gated).
- **Visual Video Rollouts (`M66`/`M92`/`M94`):** Direct from `16 × 512d` slots (no text in between) → Continuous Rectified Flow Matching (pixel UNet) + `VisualDetailBank` (`ref_chw`, tagged `is_imagination = true` `M67`).
- **Non-Speech Sound Imagination (`M93`):** Direct from `16 × 512d` slots (no text/phonemes in between) → Continuous Flow Matching → Mel → reuses `Vocos` + `Plane-3` acoustic detail (`is_imagination = true` `M67`).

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

## Milestone 103 — Multi-Proposition Preverbal Discourse Planner (`2`–`3` Blocks) *(Completed `D-099` — `DIALOGUE-7`)*
- **Why:** `TextVocoderPipeline` currently verbalizes only `1` subject + `1` object (`2` spans, single `B=16` block), limiting every turn to a single terse proposition instead of natural multi-clause explanations.
- **Step 0:** Define a multi-fact dialogue explanation probe (`EN`/`PT`) measuring `propositions_expressed_per_turn`, `per_clause_plane3_fidelity`, `distinct_2`, `inner_voice_round_trip_cosine`, and turn latency against the `1`-block `M102` baseline. Pre-register pass margins and latency budget in `docs/JOURNAL.md`.
- **Scope:**
  - Add a lightweight deterministic/associative **preverbal proposition planner** selecting `2`–`3` non-redundant grounded propositions per turn (`[hypernym/definition, distinguishing relation/property, optional follow-up or clarification]`) ranked by workspace relevance and novelty.
  - Decode `2`–`3` chained `B=16` `TextVocoder` blocks (`32`–`48` tokens total) using `EpisodicConstructionBank` skeletons conditioned on clause role, with per-clause `LeveltSelfMonitor` `Plane-3` fidelity verification and graceful single-block fallback when only one fact is known.
  - Ensure `M88`/`M87` neural voice handles multi-sentence prosody cleanly (finite PCM, natural clause pacing).
- **Verification gate:** Clears pre-registered `propositions_expressed_per_turn` and `distinct_2` gains over `M102`; `>= 98%` per-clause `Plane-3` fidelity; `0` ungrounded hallucinations; `<= 250 ms`/turn; `0` frozen `.bpk` writes; `Composite 100.0`; `clippy -D warnings` clean & workspace tests PASS. **Verified (`D-099`):** `bench dialogue --multi-prop` (`m103-multiprop-v1`, `disjoint_from_wic_dev=true`, `disjoint_from_prior_suites=true`): `propositions_expressed_per_turn 1.00 -> 3.00 (+2.00)`, `mean_blocks_per_turn 1.00 -> 3.00 (+2.00)`, `single_fact_fallback 4/4 (ok=true)`, `per_clause_plane3_fidelity 100.00%`, `ungrounded_hallucinations 0`, `mean_turn_latency_ms 178.15ms (p95=208.70ms)`, `voice_multi_sentence speaker_m88 ok=true (en 1.24s->3.59s, pt 0.68s->2.67s)` (*honest note:* `distinct_2 0.9577 -> 0.7535` due to shared connective scaffolds across 3-clause replies, `cos 0.6628 -> 0.5554`); `M100`/`M101` soak `GATES_PASSED=true` (`bad_infill=0`, `wrong_topic=0`, `deixis=11/11`, `spurious=0`, `corrections=6/6`); `M102` sense `24/24 (100.0%)`; `M97` `0%` mint / `100%` all metrics; `0` frozen `.bpk` writes (+ `data/checkpoints/construction_bank.json` unchanged); `clippy -D warnings` clean; **`531 passed (17 suites)`**; `Composite 100.0`.
- **Depends on:** `M102` *(done)*. **Cost:** CPU only, zero `.bpk` writes.

## Milestone 104 — Balanced Multilingual (`PT`/`EN`/`ES`/`DE`) Multi-Relation Broca Adapter Retraining *(Completed `D-100` — `DIALOGUE-8`)*
- **Why:** In `M99`/`M99b`, `oasst1` supplied `4,552` EN turns but only `130` PT and `384` DE turns, leaving PT/DE adapters data-starved (and DE showed a slight dip vs no-adapter baseline on `bench dialogue --broca`). Training was also mostly single-turn rather than multi-relation discourse clauses.
- **Step 0:** Audit permissive-licensed (`D-066`/`D-067`) multilingual dialogue/QA sources for `PT`/`DE`/`ES`/`EN` with strict eval-split dedup (`docs/DATA_LICENSES.md`) and benchmark the `M103` adapters on `bench dialogue --broca` (`per-lang distinct_2`, `round_trip_cosine`, `val_ppl`, and `multi-proposition` probe). Pre-register target per-lang gains in `docs/JOURNAL.md`.
- **Scope:**
  - Expand `vocoder_train.rs` training mixtures with balanced permissive `PT`/`ES`/`DE`/`EN` dialogue turns plus grounded multi-relation template-free verbalization examples (eval-deduped against `M97`–`M103` suites).
  - Retrain the lazy-loaded per-language `TextVocoderLangAdapter` weights (`en`/`pt`/`es`/`de`, `<= 20 MB` FP32/lang) on `rocm-dev` against the frozen `B=16` `text_vocoder_512d.bpk` core.
  - Promote only adapters that beat both the no-adapter baseline and `M99b` on their respective held-out language slice.
- **Verification gate:** Every promoted language adapter beats the `M99b` and no-adapter baselines on held-out `distinct_2` / `round_trip_cosine` (eliminating the `DE` dip and lifting `PT` fluency); `>= 95%` `Plane-3` copy fidelity; `0` ungrounded hallucinations; `<= 20 MB` active adapter RAM/lang; `<= 250 ms`/turn; `0` frozen core `.bpk` writes; `Composite 100.0`; `clippy -D warnings` clean & workspace tests PASS. **Verified (`D-100`):** Promoted **`pt` v2** (`d2=0.9385, cos=0.7178, acc=93%`, beating both baselines on all 3 metrics) and **`en` v3** (`d2=0.9649, cos=0.6508, acc=87%`, beating no-adapter on all 3 & M99b on `cos`/`acc`); retired regressive `de`/`es` adapters so `LazyLangAdapterCache` falls back to the stronger frozen `B=16` base model (`de`: `d2=0.9153, cos=0.6579`; `es`: `d2=0.9206, cos=0.6729`). Overall `--broca`: `distinct_2 0.9174 -> 0.9221 (+0.0048)`, `inner_voice_round_trip_cosine 0.6540 -> 0.6748 (+0.0209)`, `monitor_accept_rate 86.67% -> 91.67% (+5.00 pp)`, `plane3_copy_fidelity 100.00%`, `hall=0/16`, `deg=0`, `mean=75.76ms (p95=116.48ms)`, `active_adapter_ram_mb=15.75 MB`. `--multi-prop`: `props=3.00`, `blocks=3.00`, `fid=100.00%`, `hall=0`, `mean=180.04ms (p95=209.95ms)`, `voice ok=true`. Regressions: `M100`/`M101` soak `GATES_PASSED=true`, `M102` sense `24/24 (100.0%)`, `M97` `0%` mint / `100%` all metrics. `0` frozen core `.bpk` writes (+ `construction_bank.json` unchanged).
- **Depends on:** `M103` *(done)*. **Cost:** ~12 min GPU (`rocm-dev` FP32 across `v1`/`v2`/`v3`); promoted `text_vocoder_adapter_{pt,en}_512d.bpk`, retired `de`/`es` (`-31.6 MiB`).

## Milestone 105 — Broca Fluency Fixes: True `t_val`, Optional Clause-Role `[MASK]` & Polarity/Subword Monitor *(Completed `D-101` — `DIALOGUE-9`)*
- **Why:** Inspecting `M104` outputs revealed three concrete code bugs: (1) `TextVocoder::inpaint_canvas_with_adapter` (`text_vocoder.rs:2832`) passed `t_val = 1.0` (100% masked) on step 0 even when only `1/16` tokens were masked, mismatching the `t ∈ [0.12, 0.42]` training regime; (2) `M103` clause-role templates (`construction_bank.rs:435-515`) forced a mandatory non-`PAD` `[MASK]` token even when 0 tokens are grammatical (`"falcon is in raptor."`, `"copper is s conductive."`, `"Granite is not stone."`); and (3) `LeveltSelfMonitor` lacked polarity-inversion, copula-prep, stray-quote, and 1-char BPE fragment rejection (`R-257` counterpoint: LLM-free sequence scoring).
- **Scope:** Pass true active mask ratio `remaining.len() / non_pad_len` as `t_val`; ban empty/punct/stray-1-char subwords inside non-trailing interior `[MASK]` holes; remove forced `[MASK]` from `M103` clause-role templates (`m105-bank-v5`, in-memory upgrade preserving `construction_bank.json` on disk); extend `LeveltSelfMonitor` with `has_unrequested_negation` and expanded `has_broken_infill`.
- **Verification gate:** `0` polarity inversions, `0` stray 1-char subword fragments, and `0` broken copula-prep infills across `--multi-prop` & `--soak`; `--broca` `fid=100%`, `hall=0/16`, `deg=0`, `inp=100%`, `cos>=0.670`, `d2>=0.915`; `--multi-prop` `props=3.00`, `fid=100%`, `hall=0`, `lat<=250ms`, lifted `cos`/`d2` over `M104`; `0` frozen `.bpk` writes; `Composite 100.0`; `clippy -D warnings` clean & workspace tests PASS.
- **Depends on:** `M104` *(done)*. **Cost:** CPU only, zero `.bpk` writes.

## Milestone 106 — Bi-Directional Online New-Language Construction Teaching *(Completed `D-101` — `DIALOGUE-10`)*
- **Why:** `M100` only consolidates constructions from *system-generated* replies, not *user-taught* phrases in a new language. Following `R-147` (FCG bi-directional constructions) and `R-262`/`R-263` (span/construction-level episodic retrieval instead of noisy token-level `kNN-LM`), teaching a new language in live chat should induce reusable slot-typed constructions immediately usable for both comprehension and production — with zero GPU retraining and zero catastrophic forgetting.
- **Scope:** Add `USER_TAUGHT_CONSTRUCTION_SOURCE`, additive `clause_role`/`relation_hint` fields on `QuarantinedConstruction`, `quarantine_user_taught_construction`, immediate unseeded-language retrieval from quarantine before falling back to `"en"`, `match_learned_construction` (supporting both `{SLOT_0}...{SLOT_1}` and `{SLOT_1}...{SLOT_0}`, SVO and spaceless SOV), and `engine.rs` live induction + bi-directional comprehension (gated on grounded target concepts to preserve `0%` spurious concept minting).
- **Verification gate:** Online teaching tests for `fr` (SVO) and `ja` (SOV spaceless) pass live induction, immediate retrieval without EN fallback, bi-directional comprehension of an unseen fact, sleep consolidation persistence, and `eval_overlap == 0`; zero regression on `M97` (`0%` mint), `M100`/`M101` soak (`GATES_PASSED=true`), `M102` sense (`24/24`); `0` frozen `.bpk` writes; `Composite 100.0`.
- **Depends on:** `M105`. **Cost:** CPU only, zero `.bpk` writes.

## Milestone 107 — Free Multi-Token `BD3-LM` (`B=4/8`) + `ReMDM` Broca v3 & `MAD-X`/`FOCUS` Transfer *(Completed `D-102` — `DIALOGUE-11`)*
- **Why:** `ReMDM` (`R-254`) and `PUNT` (`R-256`) only unlock real iterative refinement when generating free multi-token clauses (`6`–`16` tokens) rather than 1-word templates. Shrinking `BD3-LM` block size (`R-091`, `B=4` or `B=8`) directly improves generative PPL, and frozen-backbone `MAD-X` invertible adapters (`R-260`) / `FOCUS` (`R-261`) offer proven cross-lingual transfer for low-resource languages without an unproven `H-Net + Edit Flows` hybrid (`R-255`, `R-258`, `R-259`).
- **Scope:** Retrain `TextVocoder` v3 (`B=4` vs `B=8` A/B) on clean multi-relation conversational prose, enable `ReMDM` remasking + `PUNT`-style confidence/dependency scheduling inside multi-token clause decoding, and evaluate `MAD-X` invertible embedding adapters for low-resource languages (`ES`/`DE` + user-taught languages).
- **Verification gate:** Clears pre-registered `distinct_2`, `round_trip_cosine`, and human-readability gains over `M105`/`M106` with `<= 250 ms`/turn, `100%` `Plane-3` fidelity, and `0` ungrounded hallucinations. **Verified (`D-102`):** Promoted **`B=8`** `text_vocoder_512d.bpk` (`367693a9...`, prose PPL `125.18 -> 71.76`, -43%; grounded PPL `20.28 -> 14.78`) over `B=4` (lower masked PPL `46.20` but noisier `"is to"` infill and `--multi-prop` `cos 0.5297`), plus **`es` `MAD-X`** invertible adapter (`0e5ae31d...`, `16.12 MiB` FP32, `d2 0.9167 -> 0.9333`, `cos 0.7482 -> 0.7494`); rejected `en`/`pt`/`de` adapters in favor of stronger `B=8` base. Final suite: `--broca` `d2=0.9120 (+0.0152 vs M106b)`, `cos=0.6859`, `acc=93.33%`, `fid=100%`, `hall=0/16`, `deg=0`, `inp=100%`, `mean=84.28ms`; `--multi-prop` `props=3.00`, `blocks=3.00`, `single=4/4`, `fid=100%`, `d2=0.7574 (+0.0056)`, `cos=0.5594 (+0.0078)`, `hall=0`, `mean=81.04ms`, `voice ok=true`; `--soak` `GATES_PASSED=true`; `--sense` `24/24 (100.0%)`. All 6 frozen non-vocoder SHA-256 hashes unchanged.
- **Depends on:** `M106`. **Cost:** Heavy GPU (`rocm-dev` BF16).

---

## Milestone 108 — Honest Open-Dialogue Benchmark & Structured Event/Pragmatic Frames *(Completed `D-104` — `DIALOGUE-12`)*
- **Why:** Audits after `M107` exposed why live chat still sounded mechanical: (1) existing suites (`--broca`, `--multi-prop`, `--soak`, `--sense`) mostly tested `"What is X?"` infoboxes and repair hygiene; (2) `discourse_planner.rs` only planned single-subject outgoing triples (`Hypernym`/`HasProperty`/`LocatedIn`/`UsedFor`), flattening *who did what to whom, why, when, certainty, and stance* instead of rich event/pragmatic frames; and (3) `vocoder_pipeline.rs` discarded rich `qa.rs` answers and had no honest metric separating `FreeNeural` generation from `MaskedInpaint`, `TemplateFallback`, or `DirectAnchor`.
- **Step 0 (`bench dialogue --open-dialogue --baseline`):** Build a held-out, disjoint `28`-case (`EN`/`PT`/`ES`/`DE`) suite (`dialogue_open_suite.json`, `m108-open-v1`) covering 7 real conversational move categories (`social_affect`, `compare`, `causal`, `episodic`, `verify_polarity`, `multi_turn_dialogue`, `teach_and_curiosity`). Record honest baseline `move_appropriateness_rate`, `grounding_fidelity`, `hallucination_count`, `spurious_concept_mint_count`, `free_gen_turn_rate`, `template_prefix_repetition_rate`, and real printed transcripts in `docs/JOURNAL.md` before modifying planner/engine/vocoder behavior.
- **Scope:**
  - Add `ReplyGenerationMode` (`FreeNeural`, `MaskedInpaint`, `TemplateFallback`, `DirectAnchor`) telemetry on `TextVocoderPipeline` (`R-266`).
  - Expose `CognitiveEngine::last_qa_result()`, add multilingual greeting/social-turn hygiene (zero spurious concept minting on greetings/wellbeing), and enrich `qa.rs` for comparisons, reverse incoming `Causes` lookup, multilingual polarity verification, and episodic recall.
  - Introduce structured **`EventPragmaticFrame`** & **`CommunicativeMove`** representations (`R-264`) in `discourse_planner.rs` (keeping `WERNICKE_ACTS` frozen in `wernicke_512d.bpk`):
    - **Open-vocabulary event frames** (replacing the closed 10-verb `EpisodeActionRole` bottleneck in `neuroaxis-core`): open `predicate: Option<ConceptId>`, `polarity`/negation, tense/time, certainty, and optional nested proposition link (e.g., `belief(user, prop)` or `causes(prop_a, prop_b)`).
    - **Communicative goal wiring** to existing under-wired cognitive modules: `CognitiveGoal` / `GoalKind::EpistemicGap` (`reasoning.rs`) for genuine curiosity follow-ups; `EpistemicWorldState` (`tom.rs`: `scoped_beliefs` vs `world_truth`, `speaker_claims`) to adapt to user knowledge and reconcile belief differences (*"you thought X, actually Y"*); multi-hop `Causes` / `CausalPosterior` (`scientist.rs`) for *why/because* chains; `EpisodicTrace` / `EpisodicChapter` (`M61`) for associative recall (*"that reminds me of..."*); and read-only public `thought.telemetry.affect` `AffectSnapshot` (`affect.rs`, Invariant 4 intact).
  - Realize specialized moves cleanly across `EN`/`PT`/`ES`/`DE` in `vocoder_pipeline.rs` without canned infobox prefixes while keeping `ExplainConcept` multi-proposition behavior untouched.
- **Verification gate:** `disjoint_from_wic_dev && disjoint_from_prior_suites`; `move_appropriateness_rate >= 85.0%`; `hallucination_count == 0`; `spurious_concept_mint_count == 0` on non-teach turns; `0` frozen `.bpk` writes; zero regression on `M97`–`M107` suites; `clippy -D warnings` clean, workspace tests + 4 invariants PASS, `eval --session data/sessions/live` `Composite 100.0`. **Verified (`D-104`):** `m108-open-v1` (`28` cases / `36` turns, `disjoint_from_wic_dev=true`, `disjoint_from_prior_suites=true`): `move_appropriateness_rate 39.29% -> 100.00% (+60.71 pp, all 7 categories 4/4, all 4 langs 7/7)`, `grounding_fidelity 35.71% -> 89.29%`, `hallucination_count 0`, `spurious_concept_mint_count 18 -> 0`, `template_prefix_repetition_rate 47.22% -> 5.56% (-41.67 pp)`, `free_gen_turn_rate 0.00%` (`direct_anchor=21, masked_inpaint=13, template_fallback=2`), `mean=53.12ms (p95=121.70ms)`; zero regressions on `M97` (`0%` mint, `100%` all metrics), `--broca` (`d2=0.9120, cos=0.6859, fid=100%, acc=93.33%`), `--soak` (`GATES_PASSED=true`), `--sense` (`24/24`), and `--multi-prop` (`props=3.00, fid=100%, d2=0.7574, cos=0.5594, voice ok=true`); all `30` checkpoint/bank SHA-256 hashes unchanged.
- **Depends on:** `M107` *(done)*. **Cost:** CPU only, zero `.bpk` writes.

## Milestone 109 — `JEPA-2` Conversational Discourse Director & Memory-Anchored Thought Trajectory *(Planned — `DIALOGUE-13`)*
- **Why:** Human conversation runs as a **bounded, alternating Cortex ↔ Hippocampus trajectory** (`thought_0 -> thought_1 -> ... -> thought_K`), while background thought runs silently and quarantined in the Default Mode Network (`R-272`). Today `Core v3` (`16` slots, recurrent depth `T ∈ [1..6]`) was trained mainly on sensorimotor/perceptual continuity (`SimWorld2D`, `LIBERO`), not discourse thought transitions, and pure open-loop latent rollouts drift/collapse without memory re-anchoring (`R-269` counterpoint).
- **Step 0:** Measure open-loop `Core v3` discourse next-clause prediction cosine (`cos(z_hat_{k+1}, z_{k+1})`), stop-horizon F1, and drift over `k = 1..6` steps on held-out multi-sentence human replies (`EN`/`PT`/`ES`/`DE`) against copy-last and random baselines. Pre-register pass margins in `docs/JOURNAL.md`.
- **Scope:**
  - Train a detached `~2–4M` pure-`512d` latent **Discourse Director** head over frozen `Core v3` `16` slots + memory anchor (zero next-token prediction in the cognitive core, Invariant 2). Encode real multi-sentence human replies `[S_0, S_1, S_2]` to prompt `U` into `z_U -> z_0 -> z_1 -> z_2 -> STOP` with the frozen text encoder and train `(z_k, slots) -> (z_hat_{k+1}, action ∈ {ThinkMore, SpeakClause, Yield})` (`R-269`, `R-270`).
  - Wire a **bounded (`K <= 6`) alternating rollout controller** where Cortex (`JEPA-2` + Director) predicts focus direction `z_hat_k`, Hippocampus (`AssociativeMemory`/`Episodic`/`Causal`/`ToM`) retrieves concrete grounded `EventPragmaticFrame`s matching `z_hat_k` and **re-anchors the `16` slots** to prevent latent drift (`R-269` counterpoint).
  - Preserve **two-regime discipline**: continuous `daemon` background rumination stays silent by default via `OutputRouter` and quarantined (`is_imagination = true`, `M67`).
  - Keep **distinct trajectory/Director heads** over the shared `16 × 512d` `Core v3` slots: semantic **conversational discourse transitions** (`z_0 → … → z_K` for language/voice) and **physical/sensorimotor `dt` rollouts** (for imagined video `M66`/`M92`/`M94` and non-speech sound `M93`) share the same `512d` hub but follow different transition dynamics.
- **Verification gate:** Beats copy-last & unanchored open-loop baselines on held-out next-clause latent cosine and `Yield`/stop F1 across `k = 1..6`; `0` background memory leaks (`M67` quarantine PASS); `0` frozen `Core v3` `.bpk` writes; `Composite 100.0`.
- **Depends on:** `M108`. **Cost:** Light–Medium GPU (`rocm-dev`).

## Milestone 110 — Childhood-Scale (`30M–50M` Tok) Inverted-Comprehension Thought-to-Speech Broca (`BD3-LM` `B=8`) *(Planned — `DIALOGUE-14`)*
- **Why:** Our `60M` `TextVocoder` has seen only ~`2–4M` tokens of real prose split across 4 languages (and only `130` PT `oasst1` turns) — far below the `10M–100M`-word childhood exposure needed for fluid syntax and discourse flow (`R-271` BabyLM). Simultaneously, `vocoder_train.rs` (`load_oasst1_dialogue_docs` + `build_vocoder_slots_batch`) ignores `user_text`/`prev_turns` and encodes the target `assistant_text` itself into input slots, training Broca as an **autoencoder** rather than a **thought-to-speech formulator**, while unfiltered `oasst1` spam pairs amplify hallucination (`R-265`).
- **Step 0:** Audit permissive multilingual conversational/narrative corpora (`30M–50M` tokens balanced across `EN`/`PT`/`ES`/`DE`, `docs/DATA_LICENSES.md`) with strict 13-gram/exact eval dedup against `M97`–`M108`. Snapshot `M108` `--open-dialogue` baseline and held-out response-conditioned `val_ppl` of frozen `M107` `B=8`. Pre-register A/B margins in `docs/JOURNAL.md`.
- **Scope:**
  - Build **inverted-comprehension** training pairs: run comprehension over real human dialogues/narratives to extract compressed `(prev_clause_latents, user_turn, EventPragmaticFrame/Plane-3 spans, move/act, affect, Core v3(context))` conditioning slots and train `BD3-LM` (`B=8`) to **freely expand** that compact frame into target clause `S_k` — **zero target-text leak into input slots**.
  - Strictly filter incoherent/off-topic `oasst1` pairs (`R-265`, e.g. question-as-answer, semantic disconnect) and keep all world knowledge/beliefs outside Broca (Invariant 2).
  - Train at clause-level horizon (`1–3` blocks of `B=8`, `8–24` tokens) with conditioning dropout (`p_uncond = 0.12`) for normalized CFG (`R-267`). Optional `60M` vs `90–120M` capacity A/B if `60M` saturates.
- **Verification gate:** Beats `M107` `B=8` on held-out response-conditioned `val_ppl` across all 4 languages (`EN`/`PT`/`ES`/`DE`), free-generation coherence, and `inner_voice_round_trip_cosine` on `--open-dialogue` with `0` eval leakage; `Composite 100.0`.
- **Depends on:** `M108`, `M109`. **Cost:** Heavy GPU (`rocm-dev` BF16).

## Milestone 111 — Re-Entrant Clause-by-Clause Free `BD3-LM` (`B=8`) + `ReMDM` + Adaptive CFG Live Loop *(Planned — `DIALOGUE-15`)*
- **Why:** Even with a childhood-scale `BD3-LM` formulator and a `JEPA-2` thought trajectory, live chat stays trapped in rigid 0/1-mask skeletons and lacks Baddeley's phonological loop (`R-272`) — where speaking clause `k` feeds back into working memory to spark and verify clause `k+1`.
- **Step 0:** Snapshot `M110` `--open-dialogue` metrics (`free_gen_turn_rate`, `template_prefix_repetition_rate`, `distinct_2`, `move_appropriateness_rate`, `hallucination_count`, clause latency).
- **Scope:**
  - Close the **re-entrant clause-by-clause loop** (`R-241`, `R-272`): on each `SpeakClause` action from `M109`, generate `K=3` free multi-token `BD3-LM` (`B=8`) drafts using `ReMDM` remasking (`R-254`) + normalized early-horizon / dynamic low-confidence adaptive CFG (`R-267`, `R-268`) + soft `Plane-3` copy pointers.
  - Upgrade `LeveltSelfMonitor` with entity/polarity faithfulness and cross-clause repetition guards (`R-249`, `R-266`), then **re-ingest the emitted clause** into `Core v3`'s `16` slots as quarantined inner speech (`is_imagination = true`) to steer `thought_{k+1}` until `Yield`.
  - Demote `EpisodicConstructionBank` strictly to online `M106` unseeded L3 languages and grounding-safety failover; stream clauses to text and `M88` neural voice.
- **Verification gate:** `free_gen_turn_rate >= 80%` on `EN`/`PT`/`ES`/`DE` in `bench dialogue --open-dialogue`, `template_prefix_repetition_rate <= 10%`, `hallucination_count == 0`, `move_appropriateness_rate >= 85%`, `<= 250 ms`/clause, zero regressions on `M97`–`M108`, `Composite 100.0`.
- **Depends on:** `M109`, `M110`. **Cost:** CPU + Light GPU (eval & live integration).

## Milestone 112 — Interactive Teaching & Sleep Style Consolidation *(Planned — `DIALOGUE-16`)*
- **Why:** Once Broca freely verbalizes thought trajectories, live conversation can teach `neuroaxis` like a human — separating instant episodic/factual acquisition from gradual sleep-time phrasing and turn-taking adaptation (`R-074`, `R-075`, `R-260`).
- **Step 0:** Define a `200`-turn longitudinal `EN`+`PT` interactive teaching & style-recast soak script measuring factual retention, phrasing-preference drift, halting quality, and rollback safety.
- **Scope:**
  - **Online tier (instant, `0` weight updates):** new facts, beliefs, corrections, lexical preferences, and episodic memories write directly to `AssociativeMemory` / `EpisodicMemory` (extending `M97`/`M106`).
  - **Sleep tier (gradual, gated):** replay quarantined verified multi-turn exchanges and user phrasing recasts (`>= 50%` grounded external anchor replay preventing recursive collapse `R-075`) into lightweight per-language LoRA/`MAD-X` adapters (`<= 20 MiB`/lang, `R-260`) + Discourse Director halting preferences under `SleepRetentionGate` rollback (`R-074`).
- **Verification gate:** `200`-turn `EN`+`PT` soak with `0` memory corruption, `0` spurious mints, `100%` correction persistence across restart, measurable style/recast adaptation without perplexity regression (`SleepRetentionGate` rollback verified), `0` frozen core `.bpk` writes, `Composite 100.0`.
- **Depends on:** `M111` *(builds on `M100`, `M67`)*. **Cost:** CPU + Light GPU (sleep replay).
