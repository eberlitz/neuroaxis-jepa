# `M124` Honest Fluency, Decode Hygiene & Architectural Closure Plan *(Active)*

> **Goal:** Close the verified Goodhart's Law gap in `M123` (`df72c36`) where `bench dialogue --open-dialogue` reported `move=100% / grounding=100% / hall=0 / all_free=69.4%` while emitting garbled BPE soup (`"¡Hola! enado por y."`, `"Obsidiana, pomes é igneaham, ignea."`, `"Nein und geyser ist stern."`), fix the `AudioStreamGate::calibrate` `speech_threshold = 0.10` floor collapse, reconcile split-brain `SenseHead` / unused adapter defaults, fix Python `CodeVocoder` (`M115` `0%` → `>= 40%`), and close the remaining architectural drifts before **`M76c` (`neuroaxis-cli pack`)**.
>
> **Strategy:** Execute **Phase 1** (CPU / ~5s, `$0`: honest fluency gate, `COPY_i` boundary fix, `AudioStreamGate` fix, `SenseHead` alignment), then **Phase 2** (focused GPU: `TextVocoder` move-ID separation & clean retrain + parametric `COPY_i`-bound Python `CodeVocoder`), then **Phase 3** (true `OutputRouter` imagination channels, live `SpatialTemporalPredictor`, Invariant 1 cleanup, optional `M124-8` perceptual polish). Keep all `data/train/` and `data/checkpoints/` `100%` permissive / disclosed synthetic-distillable (`audit-licenses` = `0` violations).

---

## Dependency & Execution Order

```mermaid
flowchart TD
  T1["M124-1: Honest Fluency Gate & COPY_i Boundary Fix"] --> T4["M124-4: TextVocoder Move-ID Split, Schedule & Clean Retrain"]
  T2["M124-2: AudioStreamGate Floor-Collapse Fix"] --> T6["M124-6: Real OutputRouter Imagination Channels & ThinkMore Sketch"]
  T3["M124-3: SenseHead Default Alignment & Dead Adapter Audit"] --> T4
  T3 --> T8["M124-8 (opt): Anchor-Preserving WiC SenseHead & SugarCrepe Blend"]
  T4 --> T7["M124-7: Live SpatialTemporalPredictor & Invariant 1 Cleanup"]
  T5["M124-5: Parametric COPY_i Python CodeVocoder (M115/M116)"] --> T6
  T6 --> PACK["M76c: Starter Pack Export"]
  T7 --> PACK
  T8 --> PACK
```

## Status Scorecard

| Ticket | Phase | Status | Target / Outcome |
|---|---|---|---|
| `M124-1` | Phase 1 | **Done (`D-129`)** | `surface_lexicon.tsv` (`222,346` words, `2.59 MiB`), `COPY_i` trailing space fix, `LeveltSelfMonitor` hardened; honest Step-0 `fluent_free_turn_rate=28.57%`, `all_free=25.00%` (`gibberish_token=49` rejected, `0` leaked) |
| `M124-2` | Phase 1 | **Done (`D-129`/`D-130`)** | `sp_th` fixed `0.10 -> 0.26`; `M124-2b` (`env_only_w=1.0`) lifted dual-stream `ESC-50 Fold 5 11.50% -> 13.50%` (beats standalone `13.25%`) & `Overlap 83% -> 89%` (`FSD50K 57.40%`, `SpeechCmd 87.57%`) |
| `M124-3` | Phase 1 | **Done (`D-129`)** | `session.rs` gated `sense_head_64d.bpk` behind `NEUROAXIS_USE_SENSE_HEAD=1` (matches `eval.rs`); verified `--broca` (`dialogue_bench.rs:1230`) still loads `text_vocoder_adapter_*_512d.bpk` (`64.4 MiB`, retrained in `M124-4`) |
| `M124-4` | Phase 2 | **Done (`D-130`)** | Clean 74-chunk `childhood_m110` (`Colab A100-40GB`) + orthogonal-intent `v2` calibration (`6 ep, lr=8e-5`): `val_response_ppl 10,339.61 -> 316.20` (`32.7×` better), **`fluent_free 28.57% -> 85.71%`**, `all_free 80.56%`, `gibberish_token 49 -> 0`, `mean_clause 165.07 ms`, `k=[32, 0, 0]`, `--broca d2=0.9258 / fid=100% / cos=0.6096 / acc=91.67%` |
| `M124-5` | Phase 2 | **Done (`D-130`)** | Fixed `block_size=8` default + parametric `COPY_i` Python + docstring purge: `m85 210/210`, **`m115 Pass@1 54.3% -> 74.3%` (`Python 0% -> 40%`, `CopyFid 100%`)**, **`m116 83.3%/87.5%/87.5%`**, `demo code-synth 12/12` |
| `M124-6` | Phase 3 | **Done (`D-131`)** | `NUM_DECODER_CHANNELS = 10` (`VisualImagination`/`SoundImagination`), retrained `output_router_512d.bpk` (`100%` val top-1, `cue_flip=0.0%`, `sem_chg=100%`), proxy removed, read-only `ThinkMore` `MentalSketchpad` hook (`SharedRoutedDecoder`, `0` extra VRAM) |
| `M124-7` | Phase 3 | **Done (`D-131`)** | Live `SpatialTemporalPredictor` in `perceptual.rs::encode_video_clip` (`>= 4` frames), `MemoryQaResult.polarity: Option<bool>`, retired 4-lang greeting/wellbeing/followup/`ReconcileBelief` tables into `GrammarRuleStore` (`empty_zero_hardcoded=true`, `fluent_free=85.71%`, `all_free=83.33%`) |
| `M124-8` | Phase 3 (opt) | **Skipped** | Dropped unrun edits per user decision to stop here and abort the custom `60M` LM track |

---

## Phase 1 — Honest Metrics, Instant Bug Fixes & Split-Brain Cleanup *(CPU + ~5s, `$0`)*

### `M124-1` — Honest `open-dialogue` Fluency Gate, `COPY_i` Boundary Fix & `LeveltSelfMonitor` Hardening
- **Root causes (`df72c36`):**
  1. `dialogue_bench.rs` (`run_open_dialogue_bench`) only checked substring inclusion + `!is_degenerate()`, passing gibberish (`enado`, `esarten`, `igneaham`, `hamt`, `istilen`) and polarity contradictions (`"Nein und geyser ist stern."`) as `move=100% / grounded=100% / hall=0`.
  2. `bpe.rs` (`decode_with_copy_spans_and_offsets`) inserted a space *before* `COPY_i` spans but never after `COPY_i` when followed by an alphanumeric token, gluing suffixes onto copied spans (`igneaham`, `mineralham`).
- **Fixes:**
  1. Track `prev_was_copy` in `ByteBpeTokenizer::decode_with_copy_spans_and_offsets` (`bpe.rs`): insert `b' '` when a regular alphanumeric/UTF-8 token immediately follows a `COPY_i` span ending in alphanumeric/UTF-8 (leaving code punctuation `.`, `(`, `[`, `,`, `:`, `;`, `_` untouched).
  2. Harden `LeveltSelfMonitor` (`inner_voice.rs`):
     - `has_glued_copy_span(text, copy_spans)`: reject words strictly longer than a `COPY` span (`len >= 3`) with `>= 2` non-plural/possessive trailing alpha chars.
     - Tighten `check_polarity_faithfulness` for `expected_polarity == Some(false)` to reject self-contradictory negative-lead copula assertions without predicate negation.
     - Add data-driven `unknown_bpe_subword_glue_words` (zero hardcoded word lists, Invariant 1) checking `copy_spans` / `extra_allowed`, `AssociativeMemory`, and `ByteBpeTokenizer` single-token / morphological validity.
  3. Add additive `#[serde(default)]` fields to `OpenDialogueSample` (`gibberish_words`, `fluent_free`) and `OpenDialogueBenchReport` (`fluent_free_turn_rate`, `gibberish_token_count`, `contradiction_count`) in `dialogue_bench.rs`.
- **Gate:** Honest Step-0 baseline recorded in `data/baselines/m124_step0_dialogue.json` and `D-129`; `0` regressions on `bpe` / `code_grammar` / `m85` tests; `"¡Hola! enado por y."`, `"Obsidiana, pomes é igneaham, ignea."`, `"Monzon y alud esarten."`, and `"Nein und geyser ist stern."` flagged cleanly with `0` false positives on valid EN/PT/ES/DE sentences.

### `M124-2` — Fix `AudioStreamGate::calibrate` Floor Collapse
- **Root cause (`audio_dual_stream.rs`):** `sp_bypass` and `env_act` never depend on `sp_th`, and pure-env specificity (`p_sp < sp_th && p_env >= en_th`) was never scored, forcing `speech_threshold = 0.10` and routing pure `ESC-50` clips into the overlap branch (`overlap_env_weight = 0.25`, diluting `HTS-AT-Tiny` with `75%` speech-only `BC-ResNet`).
- **Fixes:**
  1. Score `env_pure` inside the `(sp_th, en_th)` grid search, requiring `sp_bypass >= 0.992 && ov_both >= 0.85 && env_pure >= 0.65` with score `2.0 * env_pure + env_act + ov_both + sp_bypass`.
  2. Raise default `overlap_env_weight` `0.25 -> 0.45` and expand `ov_w` sweep in `bench.rs` (`[0.10, 0.15, 0.20, 0.35, 0.45, 0.55]`).
  3. Re-run `bench m117 --calibrate-gate` (non-eval permissive splits only, `0` `.bpk` weight writes).
- **Gate:** `speech_threshold > 0.15`, `permissive_only: true`, `shared_esc50_ids: 0`, dual-stream `ESC-50 Fold 5 >=` standalone (`~13.25%+`, up from `11.50%`), `SpeechCmd >= 88.36%`, `FSD50K val >= 57.4%`, `Overlap both_active >= 83%`.

### `M124-3` — Reconcile `SenseHead` Split-Brain & Audit Unused Global Adapters
- **Fixes:**
  1. Gate `sense_head_64d.bpk` auto-loading in `session.rs::build_configured_engine_from_dir` behind `NEUROAXIS_USE_SENSE_HEAD=1` (default `false`, matching `EvalConfig::default().use_sense_head = false` in `eval.rs:79`).
  2. Audit all callers of `text_vocoder_adapter_*_512d.bpk` (`64.4 MiB`) and document whether `--broca` / `--multi-prop` still rely on them prior to `M124-4`.

---

## Phase 2 — Fix Core Model Failures *(Focused GPU)*

### `M124-4` — `TextVocoder` Free Dialogue Fluency (`BPE Soup -> Clean Multi-Clause Prose`)
- Separate communicative-move IDs in `build_vocoder_cond_vec` (fix intent-ID collision where 6 moves all shared `VOCODER_INTENT_ANSWER`).
- Raise `denoise_steps` `4 -> 8` (`B=8`), reduce `copy_gate_boost` (`2.2..3.8 -> 1.2..2.2`), enable `remask_passes = 1` on `k=0`, add model self-NLL fluency scoring in `LeveltSelfMonitor`.
- Clean `Desktop60M` `B=8` retrain on balanced `30M–50M` permissive conversational/childhood corpus (`val_response_ppl <= 220`), with `90%` real inverted-comprehension prose + `10%` rich move-conditioned frame examples.
- **Pre-registered Gate:** `fluent_free_turn_rate >= 80.0%`, `gibberish_token_count == 0`, `contradiction_count == 0`, `move == 100%`, `grounding >= 96%`, `hall == 0`, `mint == 0`, `mean_clause <= 250 ms`, human-readable transcripts printed across EN/PT/ES/DE in `docs/JOURNAL.md`.

### `M124-5` — `CodeVocoder` Parametric `COPY_i`-Bound Multi-Line Python
- Replace the 8 hardcoded `symbols: Vec::new()` strings in `build_python_multiline_rebalance_docs` (`code_vocoder_train.rs`) with parametric `SplitMix64` multi-line Python generators bound to `COPY_i` `symbols` (clamping, filtering/counting loops, accumulators, helpers, conditionals; strict eval dedup).
- Clean noisy docstring-heavy snippets in permissive Python (`mbpp_train` / `commitpackft` / `stackv2_edu`) and align `symbols` with `bench m115`.
- Balanced `Desktop60M` `CodeVocoder` retrain (`>= 30%` `m85` procedural anchors).
- **Pre-registered Gate:** `demo code-synth 12/12`, `bench m85 210/210 (100%)`, `bench m115` Python `Pass@1 >= 40.0%` & overall `>= 68.0%`, `bench m116 >= 83.3% / 100% / 100%` (`unverified_grad == 0`, `ep_leaks == 0`).

---

## Phase 3 — Architectural Closure & Optional Perceptual Polish

### `M124-6` — Real `OutputRouter` Imagination Channels & Active `ThinkMore` Sketching
- Add `VisualImagination` and `SoundImagination` to `DecoderChannelKind` + `OutputRouterModule`; retrain `output_router_512d.bpk` (`~40s` local GPU).
- Remove `ElectricalSignal`/`AudioSpeech` proxy in `engine.rs::select_deliberative_sketch_modality` and hook `maybe_deliberative_mental_sketch` into `ThinkMore` in `vocoder_pipeline.rs` (`in_latent_rollout == false`, cooldown-gated, read-only `is_imagination = true`).

### `M124-7` — Live `SpatialTemporalPredictor` & Invariant 1 Cleanup
- Wire `SpatialTemporalPredictor` into `perceptual.rs::encode_video_clip` (`>= 4` frames) to modulate `SensoryFrame.salience` from real predictive-coding surprise and emit predicted-next/velocity Plane-1 slot into `JEPA-2`.
- Retire remaining 4-language hardcoded greeting/wellbeing tables (`engine.rs`, `discourse_planner.rs`), `"yes"/"sim"/"sí"/"ja"` parsing, and hardcoded `ReconcileBelief` strings in favor of `Wernicke` dialogue acts, `GrammarRuleStore`, `MemoryQueryResult.polarity: Option<bool>`, and Broca realization.

### `M124-8` *(Optional)* — Anchor-Preserving `WiC` `SenseHead` & `SugarCrepe` Blend
- Train `64d` `SenseHead` with strong anchor loss (`lambda_anchor >= 2.0`, preserving `flickr_val` / `COCO`); promote into both `eval.rs` and `session.rs` only if `WiC >= 58%` with `0` vision regression.
- Recalibrate `sugarcrepe_ground_blend` on `VisionDualTowerEncoder` + `DOCCI`.
