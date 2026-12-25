# `M123` Post-Reboot Remediation & Architecture Closure Plan *(Completed — `D-128`, 2026-12-25)*

> **Status:** **COMPLETE** (see `D-128` in `docs/JOURNAL.md`). All Phase A/B remediations and full `VisionDualTowerEncoder` migration landed (`M123-1..8` + `8c2a008`), legacy `vision_encoder_512d.bpk` is permanently retired (`data/checkpoints/` = `1,183 MiB`), `M123-9` (`811b653`, `50b29ed`) fixed the Burn autodiff VRAM leak, and Phase C candidates (`M123-9`/`10`/`11`) were strictly A/B-gated with stronger baselines preserved. Ready for **`M76c` (`neuroaxis-cli pack`)**.

> **Goal:** Close every verified regression from the `M122` permissive reboot (`D-127`), fix the 4 remaining architectural drifts against our unified cognitive design, clean up the last pre-pack hygiene items, and prepare `data/checkpoints/` for **`M76c` (`neuroaxis-cli pack`)**.
>
> **Strategy:** Execute **Phase A** (zero-retrain code fixes + `~12 min` local Strix Halo resync — recovers the largest metric drops immediately at `$0`), then **Phase B** (4 clean architectural purity upgrades), then **Phase C** (focused GPU polish for `WiC`, `M115` Python, and `M111` `all_free >= 80%`). Commit after each green ticket; keep all `data/train/` and `data/checkpoints/` `100%` permissive / disclosed synthetic-distillable (`audit-licenses` = `0` violations).

---

## Dependency & Execution Order

```mermaid
flowchart TD
  T1["M123-1: Hygiene, Trimodal Guard & AudioGate env_weight"] --> T2["M123-2: eval.rs 256x256 / 16x16 Multi-Scale Fix"]
  T2 --> T3["M123-3: Permissive WiC & SugarCrepe Calibration"]
  T1 --> T4["M123-4: Resync Stage 2/3 to 23:58 Core v3 (~12m local)"]
  T4 --> T5["M123-5: Fix Dialogue mint=28 & Seed Lexicon Audit"]
  T4 --> T6["M123-6: Core v3 Clause Step + Language-Agnostic Social Check"]
  T6 --> T7["M123-7: System-2-Triggered Mind's Eye/Ear (OutputRouter-Gated)"]
  T3 --> T9["M123-9: Fixed-Length Joint SenseHead (WiC >= 60%)"]
  T4 --> T10["M123-10: CodeVocoder Python Multi-Line Polish (M115/M116)"]
  T6 --> T11["M123-11: TextVocoder Fluency >= 80%, Full Eval & M76c Pack"]
  T7 --> T11
  T10 --> T8["M123-8: Failure-Gated InnerVoice for Code Debugging"]
  T11 --> T8
  T9 --> T11
```

## Summary Scorecard: Current (`D-127`) → Target After `M123`

| Track / Metric | Current (`D-127`) | Root Cause (Verified) | Target After `M123` | Ticket |
|---|---:|---|---:|---|
| `DiscourseDirector` `yield_F1` | `5.48%` | Trained at `15:35` (`75.70%` val), desynced when `jepa-geom` overwrote `workspace_jepa_v3_512d.bpk` at `23:58` | **`>= 75.0%`** | `M123-4` |
| `COCO val2017` (`eval n=1000` / `m120 n=100`) | `8.0%` / `43.0%` | `eval.rs` & `encode_chw_batch*` hardcode `128×128` (`8×8`), ignoring `256×256` (`16×16`) `2D-RoPE` | **Native `256×256` uplift** (`n=100 >= 48%`, `n=1000 >= 12%`) | `M123-2` |
| `SugarCrepe` (`eval n=1424`) | `53.58%` | Hardcoded `128×128` (`8×8`) + uncalibrated `sugarcrepe_ground_blend=0.4` | **`>= 58.0%`** (stretch `>= 60%`) | `M123-2`, `M123-3` |
| `WiC dev` (`n=638`) | `52.98%` | `calib_pairs` empty after `SimpleWiki` purge → uncalibrated `threshold=0.35`, `wiki_calib_acc=0.5`; `SenseHead` frozen & opt-in | **`>= 57.5%`** (calib), **`>= 60.0%`** (joint `SenseHead`) | `M123-3`, `M123-9` |
| `ESC-50` dual vs standalone (`bench m117`) | `9.75%` vs `13.25%` | `AudioStreamGate::calibrate` hardcodes `env_only_weight: 0.25` (diluting `HTS-AT-Tiny` with `75%` Speech-only `BC-ResNet`) | **Dual >= standalone** (`SpeechCmd >= 88.4%`, `FSD50K >= 57.4%`) | `M123-1` |
| `bench dialogue` `mint` | `28` | Missing permissive lexical bindings after `ConceptNet` purge (needs audit) | **`0`** | `M123-5` |
| `bench dialogue` `all_free_turn_rate` | `63.89%` | `TextVocoder` trained `18:43` before `23:58` `Core v3` + inter-clause slot averaging + conversational polish | **`>= 80.0%`** (`<= 250 ms/clause`) | `M123-4`, `M123-6`, `M123-11` |
| `bench m115` Python / Overall | `0.0%` / `54.3%` | Single `27m` pass; Python multi-line distribution/prompt mismatch | **`>= 40.0%`** / **`>= 68.0%`** (`m85 210/210`) | `M123-10` |
| `bench m116` (`debug / design / transfer`) | `66.7% / 75% / 75%` | `CodeVocoder` Python gap + `Core v3` `23:58` slot shift | **`>= 83.3% / 100% / 100%`** (`0` unverified) | `M123-4`, `M123-8`, `M123-10` |
| Architecture Purity (4 Drifts) | 4 minor drifts | Hardcoded greeting cues, `0.5/0.5` slot averaging, cam/mic-only sketchpad, static `design_trace` | **All 4 closed cleanly** | `M123-6`–`M123-8` |
| License & Pack Hygiene | 2 stale rows, `51 MiB` leftover files | Stale `DATA_LICENSES.md` rows (`L24`, `L93–L94`); `stage1_ijepa.bpk` (`41.1 MiB`) & `vision_encoder_512d.bpk` (`10.1 MiB`) in `data/checkpoints/` | **`0` stale rows, `~1.09 GiB` clean pack** | `M123-1`, `M123-11` |

---

## Phase A — Fast Zero-Retrain Code Fixes & Local Resync (`M123-1` → `M123-5`)

### Ticket `M123-1` — Hygiene, `train trimodal` Audio Guard & `AudioStreamGate` `env_only_weight` Fix (CPU / Code-Only)
- **Root Causes Verified:**
  1. `crates/neuroaxis-workspace/src/audio_dual_stream.rs:995` (`AudioStreamGate::calibrate`) hardcodes `env_only_weight: 0.25, overlap_env_weight: 0.20` (left over from when `BC-ResNet` was trained on `ESC-50 Folds 1–4`). Because `BC-ResNet` is now strictly Speech-only (`SpeechCmd`), `75%` `BC-ResNet` actively dilutes `HTS-AT-Tiny` on environmental clips (`13.25% -> 9.75%`).
  2. `crates/neuroaxis-cli/src/m121.rs:459-475` (`run_train_trimodal`) guards saving `vision_dual_tower` behind `if vision_lr_scale > 0.0`, but unconditionally overwrites `audio_env_encoder_512d.{bpk,meta.json}` (clobbering standalone `FSD50K` weights and replacing `31,498` FSD50K metadata with `5,744` `TRI1` clip count).
  3. `docs/DATA_LICENSES.md:24,93-94` still contain stale references to purged `conceptnet_commonsense_en.tsv` (`Share-alike`) and the pre-`M122` `Synthetic-restricted` seed session.
  4. `data/checkpoints/vision_dual_tower_512d.stage1_ijepa.bpk` (`41.1 MiB`) is an intermediate Stage-1 training artifact sitting in top-level `data/checkpoints/`.
- **Concrete Changes:**
  1. **`crates/neuroaxis-workspace/src/audio_dual_stream.rs` (`L853-1000`):** Update `AudioStreamGate::calibrate` defaults to `env_only_weight: 0.95` (or `1.0` when `env_active && !speech_active`, while keeping pure-speech bypass `env_weight == 0.0` bit-for-bit untouched) and `overlap_env_weight: 0.45`; re-calibrate `data/checkpoints/audio_env_encoder_512d.meta.json` (preserving `FSD50K` `best_val_top1/top5` & `permissive_only: true`).
  2. **`crates/neuroaxis-cli/src/m121.rs` (`L459-475`):** Only save `audio_env_encoder_512d.{bpk,meta.json}` when `audio_lr_scale > 0.0` **and** `--save-audio-env` is explicitly passed (default `false` so `train trimodal` never silently overwrites the standalone `FSD50K`-trained `audio_env_encoder_512d` checkpoint). When saved, preserve `best_val_top1`/`fsd50k_*` fields from `preserved_gate_meta`.
  3. **`docs/DATA_LICENSES.md`:** Update `L24` (`permissive_commonsense_en.tsv`), delete stale `L93` (`conceptnet_commonsense_en.tsv`), and update `L94` (`data/sessions/live` → `WordNet 3.0 + own-pt/openWordnet-PT CC BY 4.0 + ATOMIC 2020 CC BY 4.0 + Visual Genome graphs CC BY 4.0 + Common Pile`, tier `Permissive / Synthetic-distillable`, blocker `None`).
  4. Move or delete `data/checkpoints/vision_dual_tower_512d.stage1_ijepa.bpk` (`41.1 MiB`) out of top-level `data/checkpoints/`.
- **Verification Gate:**
  - `cargo nextest run --offline -p neuroaxis-workspace audio_dual_stream` PASS.
  - `cargo run --release --offline -p neuroaxis-cli -- bench m117`: dual-stream `ESC-50` `>=` standalone (`~13.25%+`, up from `9.75%`), `SpeechCmd >= 88.43%` (`0` regression), `FSD50K val >= 57.40%`.
  - `cargo run --offline -p neuroaxis-xtask -- audit-licenses` = `0` violations.

---

### Ticket `M123-2` — Fix `eval.rs` & `NeuralPerceptualEncoders` to Evaluate `VisionDualTowerEncoder` at Native `256×256` / `16×16` (CPU / Code-Only, Zero Retraining)
- **Root Cause Verified:**
  - `vision_dual_tower_512d.meta.json` declares `"default_input_size": [256, 256]` (`2D-RoPE` multi-scale, `best_val_r10 = 59.57%`, `best_val_negclip_acc = 84.77%`), and `vision_bind_512d.bpk` (`val_negclip_bound = 91.92%`) supports dynamic `gh × gw` grids (`bind_slots_grid`).
  - Yet `crates/neuroaxis-workspace/src/eval.rs:1486-1494` (`COCO`), `eval.rs:2557-2613` (`SugarCrepe`), and `crates/neuroaxis-workspace/src/neural_encoders.rs:1567-1583, 1971-2008` (`encode_chw_batch`, `encode_chw_batch_with_spatial`) hardcode `VISION_INPUT_SIZE = 128` (`8×8` grid) and `CANVAS_CELLS = 64`, throwing away `75%` of the image pixels during `eval --full`!
- **Concrete Changes:**
  1. **`crates/neuroaxis-workspace/src/neural_encoders.rs`:**
     - Add `encode_chw_batch_hw(&self, chws: &[Vec<f32>], h: usize, w: usize)` (dispatching to `dual.forward_chw_hw_valid(..., h, w, ...)` when `vision_dual` is active, or resizing/asserting `128×128` only for legacy `NeuralVisionEncoder`).
     - Add `encode_chw_batch_with_spatial_hw(&self, flat_chw: &[f32], batch_n: usize, h: usize, w: usize) -> Result<Option<(Vec<f32>, Vec<f32>, usize, usize)>, WorkspaceError>` returning `(z_flat, spatial_flat, gh, gw)` via `VisionDualTowerEncoder::forward_chw_hw_valid_with_streams`.
  2. **`crates/neuroaxis-workspace/src/eval.rs`:**
     - In `run_cognitive_eval` (`L1486-1494`, `COCO`): query `let (in_h, in_w) = enc_ref.vision_input_hw();`, load/resize `CocoValDataset` frames at `(in_h, in_w)` (using `rgb_frame_to_chw_sized`), and call `encode_chw_batch_hw`.
     - In `eval_sugarcrepe_benchmark` (`L2550-2650`): decode frames at `(in_h, in_w) = encs.vision_input_hw()`, compute dynamic `sp_stride = gh * gw * SPATIAL_FEAT_DIM`, call `encode_chw_batch_with_spatial_hw`, and pass `(gh, gw)` into `vb.binder.bind_slots_grid(sp_t, gh, gw)` (instead of fixed `8×8`).
  3. Add unit test verifying `encode_chw_batch_with_spatial_hw` on `256×256` returns `(gh=16, gw=16)` and feeds `VisionBindModule::bind_slots_grid` cleanly with finite outputs.
- **Verification Gate:**
  - `cargo clippy --offline --workspace --all-targets -- -D warnings` & `cargo nextest run --offline -p neuroaxis-workspace vision_dual vision_bind`.
  - `flock -x /tmp/gpu.lock cargo run --release --offline -p neuroaxis-cli -- eval --session data/sessions/live --skip-external --skip-extended`: strictly beats `D-127` `128×128` baselines on `COCO val2017` (`n=100` & `n=1000`) and `SugarCrepe` with `0` audio/text/memory regressions.

---

### Ticket `M123-3` — Permissive WiC & `sugarcrepe_ground_blend` Calibration Fix (`text_train.rs`, ~2 min GPU, Zero Encoder Retraining)
- **Root Cause Verified:**
  - `data/checkpoints/contextual_text_512d.meta.json` holds uncalibrated fallback constants (`wic_same_threshold: 0.35`, `calibration_same_mean: 0.55`, `calibration_diff_mean: 0.2`, `wiki_calib_acc: 0.5`, `sugarcrepe_ground_blend: 0.4`).
  - `crates/neuroaxis-workspace/src/text_train.rs:640-718` (`load_yarowsky_and_jepa`) only built `WsdCalibPair`s from purged `SimpleWiki` articles, and `calibrate_loaded_models` (`text_train.rs:1915-2208`) still takes `eval_vis: &NeuralVisionEncoder` + `flickr_val`.
- **Concrete Changes:**
  1. **`crates/neuroaxis-workspace/src/text_train.rs` (`load_yarowsky_and_jepa`, `L442-718`):** Build held-out (`doc_idx % 10 == 0`) balanced `WsdCalibPair`s from permissive multi-paragraph prose (`data/train/common_pile_m122/{libretexts,pressbooks,oercommons}.jsonl` + `data/train/cosmopedia_m122/*.jsonl` + `WordNet 3.0` example sentences; strict 13-gram/exact exclusion against `WiC dev`). Fail loudly with a warning/error if `calib_pairs.len() < 100`.
  2. **`crates/neuroaxis-workspace/src/text_train.rs` (`calibrate_loaded_models`, `L1915-2208`):** Replace `eval_vis: &NeuralVisionEncoder` + `flickr_val` with `VisionDualTowerEncoder` (at `default_input_size`) + a strictly held-out internal validation slice of `data/train/permissive_vision` (`DOCCI`/`Open Images CC BY 2.0`, `0` `COCO val2017` dHash overlap) to calibrate `sugarcrepe_ground_blend`.
  3. Expose/verify `--calibrate-only` in `train text-encoder` so we re-write `data/checkpoints/contextual_text_512d.meta.json` in ~1–2 minutes without touching `contextual_text_512d.bpk`.
- **Verification Gate:**
  - `contextual_text_512d.meta.json` shows non-default calibrated `wic_same_threshold`, `wiki_calib_acc > 0.55`, and calibrated `sugarcrepe_ground_blend`.
  - `eval --session data/sessions/live`: `WiC dev` recovers from `52.98%` toward **`>= 56.5–57.5%`**, and `SugarCrepe` holds or improves.

---

### Ticket `M123-4` — Resync Stage 2/3 Dependents Onto Final `23:58` `workspace_jepa_v3_512d.bpk` (~12 min Local Strix Halo `$0`)
- **Root Cause Verified:**
  - `discourse_director_512d.bpk` (`15:35`, `best_val_yield_f1 = 75.70%`), `output_router_512d.bpk` (`15:34`), `rim_specialists_512d.bpk` (`15:33`), `policy_512d.bpk` (`15:33`), `tactile_adapter_512d.bpk` (`15:36`), and `text_vocoder_512d.bpk` (`18:43`) were all trained **before** `train jepa-geom` overwrote `workspace_jepa_v3_512d.bpk` at `23:58:46`.
- **Concrete Actions (strictly in order against the final `23:58` `workspace_jepa_v3_512d.bpk`):**
  1. Check/kill any stray `neuroaxis-cli` processes, then run under `flock -x /tmp/gpu.lock` on local `rocm-dev`:
     - `train rim` (`~1m`)
     - `train policy` (`~10s`)
     - `train robotics` (`~4m 20s`)
     - `train discourse-director` (`~1m`)
     - `train router` (`~40s`)
     - `train text-vocoder --m111-frame-calibrate` (`~4m 40s`)
  2. **Prevent future recurrence:** In `crates/neuroaxis-cli/src/train.rs` (`run_train_jepa_geom`), print an explicit post-save warning listing downstream Stage 2/3 checkpoints (`discourse_director`, `output_router`, `rim`, `policy`, `robotics`, `text_vocoder --m111-frame-calibrate`) if their mtimes are older than `workspace_jepa_v3_512d.bpk`, and record `core_v3_sha256` (optional `#[serde(default)]`) in `DiscourseDirectorMeta` so `bench dialogue --director` warns immediately on mismatch!
- **Verification Gate:**
  - `bench dialogue --director`: `DiscourseDirector yield_F1` jumps **`5.48% -> >= 74.0%`**, `bg_leaks == 0`.
  - `bench dialogue --open-dialogue`: `move=100%`, `grounding >= 96.4%`, `hall=0`, `mean_clause <= 250 ms` (log post-resync `all_free_turn_rate` delta).
  - `bench m116 --deliberative-only`: check `Core v3` slot resync uplift.

---

### Ticket `M123-5` — Diagnose & Eliminate `bench dialogue` `mint=28` (CPU / Seed Lexicon Hygiene)
- **Root Cause Hypothesis to Verify First:**
  - Pre-`M122` `bench dialogue --open-dialogue` had `mint = 0`; post-`M122` (`D-127`) jumped to `mint = 28` after rebuilding `data/sessions/live` without `ConceptNet 5` (`CC BY-SA`).
- **Concrete Steps:**
  1. Run `bench dialogue --open-dialogue` (capturing the per-sample `mint=` lines printed by `dialogue_bench.rs:4890`) to list the exact 28 minted surface words and which languages (`en`/`pt`/`es`/`de`) triggered them.
  2. Fix the confirmed root cause without hardcoding vocabularies (Invariant 1):
     - If missing multilingual permissive lexical bindings (e.g., `es`/`de` or `pt` function/common words previously supplied by `ConceptNet`), hydrate them cleanly from verified permissive sources (`own-pt/openWordnet-PT` `CC BY 4.0`, `MASSIVE` `CC BY 4.0`, `Tatoeba` `CC BY 2.0 FR` / `childhood_m110` frequency-filtered closed-class/common lexicon during `train language` / seed hydration).
     - If `run_open_dialogue_bench` is misclassifying legitimate open-vocabulary dialogue entities or unhydrated `permissive_commonsense_en.tsv` concepts, fix the seed hydration step cleanly.
- **Verification Gate:**
  - `bench dialogue --open-dialogue`: **`mint == 0`** (`0` spurious concept mints across all 36 turns / 4 languages), `move=100%`, `grounding >= 96.4%`, `hall=0`.

---

## Phase B — Close the 4 Architectural Drifts (`M123-6` → `M123-8`)

### Ticket `M123-6` — Dialogue Purity: Language-Agnostic Social Check & Frozen `Core v3` Inter-Clause Thought Step
- **Drift #1 — Hardcoded 4-language social greeting list (`crates/neuroaxis-workspace/src/vocoder_pipeline.rs:2243-2249`):**
  - **Fix:** Delete the literal `cues` match (`"hello"`, `"olá"`, `"hola"`, `"hallo"`, …). Validate `spec.is_social` drafts strictly in **`512d` concept/pragmatic space**:
    1. Keep `LeveltSelfMonitor`'s `round_trip_cosine` against the `EventPragmaticFrame`'s grounded social-intent target vector (plus `word_count >= 2`), **and**
    2. When `engine_opt` has a loaded **Wernicke** tagger, verify `wernicke.predict_act(draft)` classifies the draft as `Greet` / `Acknowledge` / `ExpressState` (or `round_trip_cosine >= threshold` fallback when Wernicke is absent).
  - **Unit test:** Add a 5th-language (e.g., French/Italian or synthetic learned greeting) test confirming social validation passes with zero hardcoded word lists.
- **Drift #2 — Linear `0.5/0.5` slot averaging between clauses (`crates/neuroaxis-workspace/src/vocoder_pipeline.rs:2354-2370`):**
  - **Fix:** Inside `synthesize_for_thought_with_context` (which already receives `engine_opt: Option<&CognitiveEngine>` at `L1468`), after emitting clause `k` and re-encoding `win_text` into `zen`:
    1. When `engine_opt` is `Some(engine)`, run **1 quarantined read-only inference step** through `engine.workspace_model().forward_step_batched_entities_with_think_steps(cur_slots, zen_entity, Some(mask), mem_anchor, None, None, None, 1, 0)` (`is_imagination = true`, zero weight mutation, zero memory writes).
    2. Update `live_slots` from `out.next_slots` (preserving slow/goal slots `8..16` if needed or letting `Core v3` gate them naturally) and expose `out.epistemic_dispersion` into the `ThinkMore` / `Yield` decision. Keep linear blend only when `engine_opt` is `None` (detached unit tests).
  - **Unit test:** Verify slot differentiation is preserved across 2 clauses (slots `0..8` are NOT identical duplicates), `0` memory mutations occur, and latency overhead is `<= 5 ms/clause`.
- **Verification Gate:**
  - `cargo nextest run --offline -p neuroaxis-workspace vocoder_pipeline dialogue_bench`.
  - `bench dialogue --open-dialogue`: `mean_clause <= 250 ms`, `move=100%`, `grounding >= 96.4%`, `hall=0`, `mint=0`, `all_free_turn_rate >=` pre-ticket baseline.

---

### Ticket `M123-7` — System-2-Triggered Mind's Eye / Mind's Ear (`M113` Drift #3)
- **Root Cause Verified:**
  - `MentalSketchpad::maybe_sketch_read_only` (`crates/neuroaxis-workspace/src/multimodal_monitor.rs:510-602`) is currently only invoked in `daemon.rs:1057-1068` (`run_daemon_mic_loop`) and `daemon.rs:1193-1205` (`run_daemon_camera_loop`), leaving visual/auditory imagination dormant during text-only reasoning.
- **Concrete Changes:**
  1. Add a read-only helper on `CognitiveEngine` (`maybe_deliberative_mental_sketch`) callable from `think_silently` and/or `vocoder_pipeline.rs`'s `ThinkMore` branch (`L1999-2104`) — strictly requiring:
     - `in_latent_rollout == false` (`0` rollout decode overhead),
     - `epistemic_dispersion >= sketch_uncertainty_threshold` (only when genuinely uncertain),
     - **`OutputRouter` modality gate:** query `HostOutputRouterCache` / `OutputRouter` on the current thought vector — trigger `SketchModality::Visual` only when `VisualImagination` probability exceeds threshold, or `SketchModality::Audio` only when `SoundImagination` probability exceeds threshold,
     - Cooldown enforced by `MentalSketchpad`.
  2. Route rendering through the daemon/engine's loaded `ImaginationRoutedDecoder` (`VisualMonitorEncoder::DualTower`) or `SoundImaginationRoutedDecoder` (`M93`), strictly under `is_imagination = true`, and pass accepted re-encoded vectors **only into read-only `AssociativeMemory::recall`** (`0` memory writes, `0` episode leaks) to enrich `ThinkMore` candidate concepts.
  3. Add integration test: text-only high-uncertainty visual/acoustic reasoning turn triggers `MentalSketchpad`, uses `VisualMonitorEncoder::DualTower`, enriches read-only recall, respects cooldown & `in_latent_rollout` block, and causes `0` memory mutations.
- **Verification Gate:**
  - `cargo nextest run --offline -p neuroaxis-workspace multimodal_monitor thought_bench`.
  - `bench m113`: `low_a=0.0%`, `caught=100%`, `recall[Visual]=100%`, `0` memory leaks, `0` rollout overhead.

---

### Ticket `M123-8` — Failure/Uncertainty-Gated Real `InnerVoice` for Code Debugging (`M116` Drift #4)
- **Root Cause Verified:**
  - `crates/neuroaxis-workspace/src/code_deliberation.rs:572-705` (`run_code_design_trajectory`) drives `JEPA-2` slots (`deliberated_slots`) genuinely, while `design_trace` emits static `format!()` strings and never invokes `InnerVoiceLoop` when a test fails.
- **Concrete Changes:**
  1. Keep deterministic `design_steps` and the fast `~200 ms` `Suite C` verified-skill transfer path completely untouched (zero overhead when Round-1 or skill transfer passes).
  2. Inside `deliberative_repair_code` (`code_deliberation.rs`), **strictly when `SandboxedCodeVerifier` returns `AssertionMismatch` or `RuntimeError` (or `jepa_surprise_delta >= threshold`)** and an optional `TextVocoderPipeline` / `InnerVoiceLoop` is attached:
     - Generate `1–2` concise quarantined (`is_imagination = true`) verbal diagnosis clauses conditioned on `deliberated_slots` + parsed diagnostic summary.
     - Re-encode the verbal diagnosis via `ContextualTextEncoder` and advance `cur_slots` by 1 quarantined `Core v3` step before the targeted `CodeVocoder` repair pass, recording the real utterance in `design_trace` (tagged as `inner_voice` vs `telemetry`).
  3. Keep `StagedCodeDiagnosis` zero-minting and `VerifiedCodeWitness::from_oracle` (`unverified_grad == 0`) invariants strictly intact.
- **Verification Gate:**
  - `bench m116 --deliberative-only`: `Suite C` latency stays fast (`<= 350 ms`, `>= 8×` speedup), `debug_pass_rate >=` pre-ticket baseline (no regression), `unverified_grad == 0`, `ep_leaks == 0`. *(Run after `M123-10`/`M123-11` so `InnerVoice` uses the polished `TextVocoder`.)*

---

## Phase C — Focused GPU Polish & `M76c` Pack Release (`M123-9` → `M123-11`)

### Ticket `M123-9` — Fixed-Length Padded Joint `SenseHead` (`M118`, Target `WiC >= 60%`)
- **Root Cause Verified:**
  - `crates/neuroaxis-workspace/src/sense_head_train.rs:1167-1244` (`joint_tokens`, `joint_content_tokens`, `joint_masked_and_content_tokens`) calls `build_contextual_text_batch_trimmed_with_lex`, creating variable sequence lengths on every minibatch and stalling CubeCL CUDA/ROCm allocators on A100.
- **Concrete Changes:**
  1. Replace `build_contextual_text_batch_trimmed_with_lex` in `--joint-backbone` paths with a fixed padded length (`SENSE_JOINT_FIXED_LEN = 64`, truncating/padding cleanly with attention mask `0.0` on pad tokens) so every GPU step has identical tensor shapes.
  2. Add unit test `joint_backbone_fixed_len_padding_matches_trimmed_unpadded_tokens` confirming masked pad positions do not alter content token states or gradients.
  3. Train `train sense-head --joint-backbone --include-pt --out-dir data/checkpoints_m123_sense` (`~10m` on Colab A100 or local `ROCm BF16`), re-run `M123-3` calibration on the updated `contextual_text_512d.bpk`, and run controlled A/B (`eval --full` on `WiC`, `LongMemEval`, `LoCoMo`, `COCO`, `SugarCrepe`).
  4. **Promotion rule:** Promote `sense_head_64d.bpk` + updated `contextual_text_512d.bpk` AND flip `EvalConfig::default().use_sense_head = true` **only if** `WiC dev >= 60.0%`, `LongMemEval R@5 >= 81.3%`, `LoCoMo R@5 >= 56.7%`, and `0` perceptual/core regressions.

---

### Ticket `M123-10` — `CodeVocoder` Python Multi-Line Fix & Polish (`M115` `Python >= 40%`, `M116` Recovery)
- **Root Cause:** `D-127`'s single `27m` `Desktop60M` run held `bench m85 210/210 (100%)` with zero Rosetta, but scored `bench m115` `54.3%` (`python 0%`) and `bench m116` `66.7%/75%/75%`.
- **Concrete Steps:**
  1. Run `bench m115 --verbose` on current `data/checkpoints/code_vocoder_512d.bpk` and log the exact 5 Python outputs + `bench m116` failing task IDs.
  2. Audit `crates/neuroaxis-workspace/src/code_vocoder_train.rs` Python chunk sampling (`mbpp_train.jsonl`, `self_oss_instruct_sc2.jsonl`, `commitpackft`, `stackv2_edu`, procedural multi-line docs): ensure Python multi-line functions with loops, conditionals, accumulators, and local helpers receive `>= 40%` of Python doc weight and match `bench m115` untyped/typed prompt formatting (with strict `EvalDedupIndex`, `0` eval overlap).
  3. Run a `~25–35m` warm-start polish pass (`--warm-start --profile desktop60m --polyglot`) into `data/checkpoints_m123_code` (local Strix Halo `ROCm BF16` `bs=128` or Colab A100).
- **Verification Gate:**
  - `demo code-synth`: **`12/12 (100.0%)`**.
  - `bench m85`: **`210/210 (100.0%)`** (`0` Rosetta `GFDL-1.2`).
  - `bench m115`: **Python `Pass@1 >= 40.0%` (`>= 2/5`)**, overall **`Pass@1 >= 68.0%`**, `CopyFid >= 99.0%`.
  - `bench m116 --deliberative-only`: **`debug >= 83.3%`, `design == 100.0%`, `transfer == 100.0%`**, `unverified_grad == 0`, `ep_leaks == 0`.
  - Promote winner directly to `data/checkpoints/` once green (Invariant 6).

---

### Ticket `M123-11` — `TextVocoder` Fluency Polish (`all_free >= 80%`), Retire Legacy `vision_encoder_512d.bpk` & `M76c` Pack Handoff
- **Concrete Steps:**
  1. Measure `bench dialogue --open-dialogue` after `M123-4` (`Core v3` resync), `M123-5` (`mint=0`), and `M123-6` (`Core v3` inter-clause step + language-agnostic social check).
  2. If `all_free_turn_rate` is still `< 80.0%`, inspect `rejection_reasons` (e.g., `degenerate` vs `missing_plane3_span` vs `low_round_trip_cosine`) and run a targeted warm-start `TextVocoder` (`Desktop60M`) conversational polish pass on `childhood_m110` + `cosmopedia_m122` + `oasst1/2` + `common_pile_m122` (`~30–45m` Colab A100 or local `ROCm BF16`), followed by `--m111-frame-calibrate` (`~5m` local) and `vocoder-adapters` (`~2m`).
  3. Confirm **zero** live/bench callers still need legacy `data/checkpoints/vision_encoder_512d.bpk` (`10.1 MiB`) and remove it from `data/checkpoints/` (final top-level pack `~1.09 GiB`, `100%` `VisionDualTowerEncoder`).
  4. **Final `M123` Verification Battery (ALL must pass before `M76c`):**
     ```bash
     cargo run --offline -p neuroaxis-xtask -- audit-licenses
     cargo clippy --offline --workspace --all-targets -- -D warnings
     cargo nextest run --offline --workspace
     flock -x /tmp/gpu.lock cargo run --release --offline -p neuroaxis-cli -- eval --full --session data/sessions/live
     flock -x /tmp/gpu.lock cargo run --release --offline -p neuroaxis-cli -- bench dialogue --open-dialogue
     flock -x /tmp/gpu.lock cargo run --release --offline -p neuroaxis-cli -- bench dialogue --director
     flock -x /tmp/gpu.lock cargo run --release --offline -p neuroaxis-cli -- bench dialogue --soak
     flock -x /tmp/gpu.lock cargo run --release --offline -p neuroaxis-cli -- bench m85
     flock -x /tmp/gpu.lock cargo run --release --offline -p neuroaxis-cli -- bench m115
     flock -x /tmp/gpu.lock cargo run --release --offline -p neuroaxis-cli -- bench m116 --deliberative-only
     flock -x /tmp/gpu.lock cargo run --release --offline -p neuroaxis-cli -- bench m117
     flock -x /tmp/gpu.lock cargo run --release --offline -p neuroaxis-cli -- bench m91 --split Main --fps 5
     flock -x /tmp/gpu.lock cargo run --release --offline -p neuroaxis-cli -- bench m93
     flock -x /tmp/gpu.lock cargo run --release --offline -p neuroaxis-cli -- bench m94
     flock -x /tmp/gpu.lock cargo run --release --offline -p neuroaxis-cli -- bench m113
     flock -x /tmp/gpu.lock cargo run --release --offline -p neuroaxis-cli -- bench thought
     ```
  5. Update `README.md`, `docs/JOURNAL.md` (`D-128`), `docs/ARCHITECTURE.md`, `docs/DATA_LICENSES.md`, and `ROADMAP.md`, commit & push, and proceed to **`M76c`** (`neuroaxis-cli pack`) after user sign-off on `data/backup_pre_m122/`.

---

## Compute Budget Estimate

| Phase | Tickets | Hardware | Estimated Time |
|---|---|---|---:|
| **Phase A** | `M123-1`–`M123-5` (hygiene, `256×256` eval, WiC calib, `Core v3` resync, `mint=0`) | Local Strix Halo (`$0`) | **~20 min GPU** + code |
| **Phase B** | `M123-6`–`M123-8` (all 4 architectural drifts closed) | Local Strix Halo (`$0`) | **Code + ~5 min bench** |
| **Phase C** | `M123-9`–`M123-11` (joint `SenseHead`, Python `CodeVocoder`, `TextVocoder >= 80%`, final eval) | Local Strix Halo or Colab `A100` | **~1–1.5h GPU** + ~30m full eval |
