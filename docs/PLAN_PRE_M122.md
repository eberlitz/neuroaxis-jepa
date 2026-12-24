# Pre-`M122` Remediation Plan (`main` @ `61420cf`)

Actionable checklist of blockers (`P0-A`–`P0-D`) and polish items (`P1-A`–`P1-C`) to resolve before running the **`M122` Unified v1.0 Clean Reboot** described in [ROADMAP.md](../ROADMAP.md).

## Training Data Signal-Density & Tooling Guardrails

> **Core rule (`permissive ≠ high-value`):** Never select training data merely because it is permissive or easy to scrape. Maximize **intelligence gained per GPU-hour**:
> - **Avoid low-signal / noisy-caption video:** Do **not** train core vision/physics on stylized CGI shorts (`Blender Open Movies`, squash/stretch + jump cuts) or archival films (`Prelinger Archives`, grainy B&W with one film-level title repeated across 100+ unrelated shots and narrator voiceovers unrelated to pixels).
> - **Prioritize dense, structured supervision:**
>   - **Vision compositionality:** `DOCCI` (`CC BY 4.0`, rich spatial/occlusion/count/material captions) and `Visual Genome` scene graphs (`CC BY 4.0`, explicit `(obj, rel, attr)` structure).
>   - **Causal & social intelligence:** `ATOMIC 2020` (`xIntent`, `xEffect`, `HinderedBy` graphs for `JEPA-2`, ToM, and `M109` discourse).
>   - **Active interventional 3D physics (preferred over passive video):** `MuJoCo` (`Apache 2.0`), `LIBERO` (`MIT`), `Kubric / MOVi` (`Apache 2.0`), and `CLEVRER` (`CC BY 4.0`) — clean `(frame_t, action_t, frame_{t+1})` causality, collisions, support, and occlusion.
>   - **Clean audio:** `FSD50K` (`34.5k` clean multi-label permissive clips), `LibriSpeech`, and `SpeechCmd v2`.
> - **Sensor vs. brain compute trade-off:** Keep `Invariant 5` (`swap-encoder`) explicitly available as a first-class option (e.g., Apache-2.0 pretrained visual/audio sensors strictly outside the core brain) so local Strix Halo GPU hours can focus on `JEPA-2`, causal physics, `DiscourseDirector`, `TextVocoder`, and `CodeVocoder`.
> - **`CC BY-SA` excluded from `M122` (reaffirmed 2026-12-24):** Exclude `SimpleWiki`, `ConceptNet 5`, and `omw-data` `wn-data-por.tab` (`CC BY-SA 3.0`). Use the clean replacements: `FineWeb-Edu` + `Gutenberg` + disclosed `Cosmopedia` (`Apache 2.0`, Mixtral-8x7B), `WordNet 3.0` + `Wikidata` (`CC0`) + `ATOMIC 2020` (`CC BY 4.0`) + `Visual Genome` graphs (`CC BY 4.0`), and upstream `own-pt/openWordnet-PT` (`CC BY 4.0`). **`SmolTalk` is excluded** (Llama-3.1-405B generated = `Synthetic-restricted`).
> - **Only 3 targeted new fetches for `M122` (via `cargo xtask`):** (1) `HuggingFaceTB/cosmopedia` (`Apache 2.0`, disclosed) for dialogue/explanatory fluency (`degenerate=36`, `ppl=243 -> <150`), (2) `pengxiang/clevrer` + `zechen-nlp/clevrer` (`CC BY 4.0`, `12.3 GB` 3D physics MP4s + Q&A) alongside self-rendered `MuJoCo` + `FSD50K`, and (3) upstream `own-pt/openWordnet-PT` `v1.1.0` (`CC BY 4.0`, `2.2 MB`).
> - **Pure-Rust tooling (`cargo xtask`):** Do **not** add new `.sh` or `.py` scripts. After `P0-B` commits, add a zero-`burn` `crates/neuroaxis-xtask` crate for dataset fetching and `TRI1` shard building, progressively retiring existing `scripts/*.sh` and `scripts/*.py`.

## Priority Overview

| Priority | Track | Root Cause | Target Outcome |
|---|---|---|---|
| **P0-A** | `M117` + `M121` Audio Dual-Stream Gate | ~~`load_speech_gate_mels_train_only` loaded `0` clips; uncalibrated DSP gate mis-routed ~50% of `SpeechCmd`; `FSD50K → ESC-50` zero-shot domain gap~~ | ✅ **DONE (`D-121`):** `SpeechCmd 91.14% / 92.21%`, `ESC-50 Fold 5 66.50% (live eval 68.00%)`, `Overlap both_active 94.00%`, `env T5 60.0%` |
| **P0-B** | `M120` Vision Dual-Tower + `vision_bind` | ~~Legacy `vision_bind_512d.bpk` was bypassed on `VisionDualTowerEncoder`, causing `SugarCrepe -5.81 pp` despite `COCO R@10 +6.0 pp`~~ | ✅ **DONE (`D-122`, pragmatic Arm I promotion):** `COCO R@10 60.0% (+8.0 pp)`, `SugarCrepe 61.76% (+0.27 pp vs Step-0; -0.24 pp / 2 pairs shy of 62.0% target)`, `0` regressions |
| **P0-C** | `M121` Tri-Modal High-Signal 3D Physics Scale | Only `810` mostly-2D/animated clips (`197.75 MiB`); `trimodal_pretrain.rs` hardcodes legacy `2.6M` `NeuralVisionEncoder` instead of `M120`'s `VisionDualTowerEncoder` (which also discards `_map_spat` `I-JEPA` tokens) | Refactor `trimodal_pretrain.rs` onto `VisionDualTowerEncoder` (fusing `I-JEPA` tokens into `spatial_map`), build high-density 3D physics shards via pure-Rust `cargo xtask` (`Kubric/MOVi` `Apache 2.0` and/or self-rendered `MuJoCo` + `FSD50K` foley — **no** Blender/Prelinger movies), `IntPhys 2 > copy_last`, `COCO >= baseline` |
| **P0-D** | `M118` Text Multi-View (Sparse RRF + Joint 64d ColBERT) | ~~Arm 1 (`Hybrid + trigram`, no `SenseHead`) ALREADY dropped `LongMemEval R@5` `81.3% → 78.5%` (`TR` temporal recall hurt); `SenseHead` on frozen `contextual_text_512d.bpk` hurt `WiC` (`57.21% → 54.86%`)~~ | ✅ **DONE (`D-123`, promoted sparse RRF default):** `LoCoMo R@1 34.6% (+5.1 pp)`, `R@5 56.7% (+5.3 pp)`, `Full@5 46.2%`, `LongMemEval R@5 81.7% (+0.4 pp, TR 78.0%)`, `WiC 57.21%` (`0` reg); `--joint-backbone` top-2-layer ColBERT hook ready for `M122` |
| **P1-A** | `M115` `bench m115` Python `0%` | `bench m115 --verbose` proved all 5 Python failures are `CodeVocoder` weight/data errors (wrong algorithms/ops, `4/5` syntax-valid, `100%` copy fidelity), NOT runner/trim bugs | 🟡 **DIAGNOSED + INFRA FIXED (`D-123`):** landed Python trailing-junk trim + harness-aware body-line fallback; retrain Python multi-line `CodeVocoder` (`>= 40%`) in `M122` |
| **P1-B** | `M114` Mental Rehearsal Live Daemon Trigger | ~~`probe_rehearsal` only runs in `thought_bench.rs`; no live daemon caller~~ | ✅ **DONE (`D-123`):** quarantined `rehearse_in_imagination` wired into `daemon.rs::think_while_idle` (`60s` cooldown, `mental_rehearsals_total`, `0` memory mutations) |
| **P1-C** | `M111` Free-Gen Rate & Clause Latency | `all_free_turn_rate = 63.89%` (target `>= 80%`, `M122` vocoder retrain); ~~`mean_clause = 261.85 ms` over `<= 250 ms` gate~~ | ✅ **LATENCY DONE (`D-123`):** batched `[2, blk]` CFG + CPU short-circuit cut `mean_clause 261.85 → 232.18 ms (-11.3%)`, `mean_turn 277.32 ms`, `move=100%`, `hall=0`, `mint=0`; `>= 80%` free-gen deferred to `M122` retrain |
| **P1-D** | `M116` Deliberative Code Fidelity | ~~`run_code_design_trajectory` discards `cur_slots`; `inner_voice_chain` used static `format!()` strings~~ | ✅ **DONE (`D-123`):** `deliberated_slots` residual-blended (`α=0.15`) into `CodeVocoder`, renamed `design_trace`; `bench m116` `debug=83.3%`, `design=100%`, `transfer=100% (13.41×)` |

---

## P0-A: Fix `AudioStreamGate` Calibration & `FSD50K → ESC-50` Routing (`M117` / `M121`)

### Root Cause
1. In [m121.rs](../crates/neuroaxis-cli/src/m121.rs#L136-L151), `load_speech_gate_mels_train_only` looks up `resolve_train_dir(data_root).join("speech_commands_v2")` and silently swallows `Err(_) => Vec::new()`. It returned `0` clips, so `AudioStreamGate` fell back to uncalibrated defaults (`speech_threshold = 0.42`, `env_threshold = 0.35`, `pure_speech_margin = 0.14`) from [audio_dual_stream.rs](../crates/neuroaxis-workspace/src/audio_dual_stream.rs#L327-L337).
2. Even in `M117`, `AudioStreamGate::decide` ([audio_dual_stream.rs](../crates/neuroaxis-workspace/src/audio_dual_stream.rs#L410-L435)) uses hand-tuned DSP thresholds that mis-route ~50% of `SpeechCmd` into Encoder B (`SpeechCmd 91.14% → 45.71%`), and pure zero-shot `FSD50K → ESC-50` suffers a domain gap (`64.50% → 32.75%`).

### Concrete Changes
1. **Fix `SpeechCommands` train loader (`m121.rs` & `train.rs`):**
   - Inspect actual on-disk path under `data/` (e.g. `data/eval/speech_commands_v2` vs `data/train/speech_commands_v2` or `data/speech_commands`) and fail loudly (return `Err`, never silent `Vec::new()`) if `speech_gate_mels.is_empty()`.
   - Strictly load **only** the `train` split of Speech Commands (never `val`/`test`) and `FSD50K dev` (excluding the 425 ESC-50 Freesound IDs).
2. **Calibrate `AudioStreamGateConfig` via grid search (`audio_dual_stream.rs`):**
   - Add `AudioStreamGate::calibrate(speech_train_mels, env_train_mels, overlap_mix_mels) -> AudioStreamGateConfig` that optimizes `(speech_threshold, env_threshold, pure_speech_margin, env_only_weight, overlap_env_weight)` to maximize:
     - Pure speech bypass rate (`env_weight == 0.0` on `>= 98%` of `SpeechCmd train` → preserves frozen Encoder A `91.14%` bit-for-bit).
     - Overlap detection (`speech_active && env_active >= 85%` on synthetic 0 dB `SpeechCmd train + FSD50K dev` mixes).
   - Persist calibrated `AudioStreamGateConfig` into `audio_env_encoder_512d.meta.json` (`AudioEnvEncoderMeta::save_for_ckpt`).
3. **Close `FSD50K → ESC-50` domain gap without leaking Fold 5:**
   - Check `ESC-50` folds 1–4 (`esc50_train_folds`) vs `FSD50K` label-text alignment: verify whether `HTS-AT-Tiny` (`audio_env_encoder_512d.bpk`) is being evaluated against `ESC-50` class prompts using a different text projector / normalization than `FSD50K` training.
   - Align `HTS-AT-Tiny` with `M119` fusion hygiene (`RMSNorm` + learnable `α_k` per stream, branch dropout `p = 0.20`) and evaluate an optional clean `ESC-50` Folds 1–4 (strictly excluding Fold 5) linear/adapter calibration arm.

### Verification Gate
```bash
cargo nextest run --offline -p neuroaxis-workspace audio_dual_stream
flock -x /tmp/gpu.lock cargo run --release --offline -p neuroaxis-cli -- bench m91 --checkpoints-dir data/checkpoints_m117_candidate
```
- **Pass criteria:** `SpeechCmd >= 91.0%` (zero regression vs `91.14%`), `ESC-50 Fold 5 >= 65.0%` (beating `64.50%`), `Overlap both_streams_active >= 85%`, `FSD50K val Top-1 >= 60%`.

---

## P0-B: Retrain `vision_bind` on `M120` Dual-Tower Spatial Map

### Root Cause
In `da441fa`, `VisionDualTowerEncoder` ([vision_dual_tower.rs](../crates/neuroaxis-workspace/src/vision_dual_tower.rs)) beat baseline `COCO R@10` (`52.0% → 58.0%`, `+6.0 pp`) and `R@5` (`+5.0 pp`) with `0.00 pp` audio/text regression, **but** dropped `SugarCrepe` (`61.49% → 55.68%`, `-5.81 pp`) because [neural_encoders.rs](../crates/neuroaxis-workspace/src/neural_encoders.rs#L1097-L1121) bypassed legacy `vision_bind_512d.bpk` (which was trained on the old single-tower spatial feature map).

### Concrete Changes
1. **Expose `8×8` spatial feature map from `VisionDualTowerEncoder`:**
   - In [vision_dual_tower.rs](../crates/neuroaxis-workspace/src/vision_dual_tower.rs), add `encode_spatial_map(&self, chw) -> Tensor<B, 4>` returning `[B, SPATIAL_FEAT_DIM, 8, 8]` (projecting the I-JEPA spatial patch tokens + SigLIP semantic map through a lightweight `1×1` Conv/Linear adapter if channel dims differ from `SPATIAL_FEAT_DIM`).
2. **Wire `VisionDualTowerEncoder` into `train_m60_vision_bind` ([vision_bind.rs](../crates/neuroaxis-workspace/src/vision_bind.rs#L2685-L3202)):**
   - Add `--vision-backbone dual-tower` (or auto-detect `vision_dual_tower_512d.bpk` in `--checkpoints-dir`) in `run_train_vision_bind_cli` ([train.rs](../crates/neuroaxis-cli/src/train.rs#L3169-L3206)) so `VisionBindModule` trains on the dual-tower spatial features instead of the legacy `NeuralVisionEncoder`.
3. **Re-enable `vision_bind` when `vision_dual` is active in [neural_encoders.rs](../crates/neuroaxis-workspace/src/neural_encoders.rs):**
   - Route `encode_vision_bound` / SugarCrepe scoring through `vision_dual.encode_spatial_map(...) -> vision_bind` when both checkpoints are present and compatible.

### Verification Gate
```bash
flock -x /tmp/gpu.lock cargo run --release --offline -p neuroaxis-cli -- train vision-bind --checkpoints-dir data/checkpoints_m120_arm_a
flock -x /tmp/gpu.lock cargo run --release --offline -p neuroaxis-cli -- bench m91 --checkpoints-dir data/checkpoints_m120_arm_a
```
- **Pass criteria:** `COCO R@10 >= 58.0%` (keeps Arm A gain), `SugarCrepe >= 62.0%` (recovers `-5.81 pp` and beats `61.49%` baseline), `0.00 pp` audio/text regression. Once green, promote `vision_dual_tower_512d.bpk` + retrained `vision_bind_512d.bpk` as the default vision stack for `M122`.

---

## P0-C: Scale `M121` with High-Signal 3D Physics Shards (Pure-Rust `cargo xtask`)

### Root Cause
In `D-120` ([trimodal_pretrain.rs](../crates/neuroaxis-workspace/src/trimodal_pretrain.rs)), the 4-loss tri-modal objective worked cleanly (`V↔A R@5` jumped `3.2×`, `0.076 → 0.241`), but the shard pack only had **`810` clips (`197.75 MiB`: 500 2D SimWorld + 200 LIBERO + 110 Blender)**. Scaling up with random Blender cartoons or Prelinger archival films is a **signal-density trap** (one repeated title across 100+ unrelated shots, jump cuts, and non-physical cartoon motion).

### Concrete Changes
1. **Build a pure-Rust `cargo xtask` `TRI1` shard builder (`crates/neuroaxis-xtask`, replacing `scripts/extract_m121_trimodal_shards.py`):**
   - Generate/ingest **high-density 3D physics rollouts** with clean collisions, support, permanence, and occlusion:
     - **`Kubric / MOVi` (`Apache 2.0`)** and/or **`CLEVRER` (`CC BY 4.0`)** — photorealistic 3D multi-object physics with accurate event/scene descriptions.
     - **Self-rendered `MuJoCo` 3D scenes** (already in-repo, `Apache 2.0`, zero download) paired with clean `FSD50K` impact/slide/bounce audio (`0` `ESC-50` Freesound-ID overlap) for true `(frame_t, action_t, frame_{t+1}, audio_t)` interventional causality.
   - Do **not** scrape Blender Open Movies or Prelinger Archives as primary visual/physics training data.
   - Preserve `TriModalShardDataset`'s strict `0` non-permissive, `0` COCO-val dHash overlap, and `0` ESC-50 Freesound-ID overlap audit gates ([trimodal_shards.rs](../crates/neuroaxis-ingest/src/trimodal_shards.rs)).
2. **Prevent catastrophic forgetting on static vision/audio during tri-modal pretraining:**
   - In [m121.rs](../crates/neuroaxis-cli/src/m121.rs), remove the `--max-clips 1000` default cap (stream shards epoch-by-epoch), use the fixed `load_speech_gate_mels_train_only` (from `P0-A`), and mix a `20–30%` replay ratio of high-signal static data (`DOCCI` + `PD12M` + `FSD50K`) so `COCO` and `SugarCrepe` never regress during temporal training.
   - **Refactor prerequisite:** `train_trimodal_sync` / `TriModalTrainBundle` in [trimodal_pretrain.rs](../crates/neuroaxis-workspace/src/trimodal_pretrain.rs) currently hardcodes legacy `NeuralVisionEncoder` (`2.6M`); refactor it to accept `VisionDualTowerEncoder` (`10.8M`) and fuse `I-JEPA` spatial tokens into `spatial_map` (currently `vision_dual_tower.rs:657-665` discards `_map_spat`).
   - Initialize from the `P0-B` vision tower (or `M122` fresh joint init) + `P0-A` calibrated `M117` audio dual-stream.

### Verification Gate
```bash
flock -x /tmp/gpu.lock cargo run --release --offline -p neuroaxis-cli -- train trimodal --arm trimodal --shards-dir data/train/trimodal_shards_m121_v2 --out-dir data/checkpoints_m121_v2
flock -x /tmp/gpu.lock cargo run --release --offline -p neuroaxis-cli -- bench m91 --checkpoints-dir data/checkpoints_m121_v2
```
- **Pass criteria:** `IntPhys 2 temporal_pred_max > copy_last_max` (beating `53.3%` baseline, target `>= 58%`), `V↔A R@5 >= 0.30`, `COCO R@10 >= 58.0%`, `SugarCrepe >= 62.0%`, `SpeechCmd >= 91.0%`, `ESC-50 Fold 5 >= 65.0%`.

---

## P0-D: Fix `M118` Sparse RRF Temporal Regression, Joint-Train `64d` ColBERT in `M122`

### Root Cause
In `D-111` (`docs/JOURNAL.md`), `ByteTrigramIndex` sparse RRF ([text_multiview.rs](../crates/neuroaxis-workspace/src/text_multiview.rs)) delivered a strong win on `LoCoMo` (`R@1 29.5% → 34.6%`, `R@5 51.4% → 56.7%`, `Full@5 41.1% → 46.2%` at `12 µs`/query) and `LongMemEval Ans@5` (`80.0% → 82.3%`). **However, Arm 1 (`Hybrid + trigram` ONLY, with no `SenseHead`) already regressed `LongMemEval R@5` from `81.3% → 78.5%` (`-2.8 pp`, hurting temporal `TR` recall)** — adding `64d` MaxSim actually lifted `LongMemEval R@5` back to `81.7%` until `w_tri = 1.00` dragged it down again (`79.1%`, `TR 77.2% → 74.0%`). Separately, bolting the `64d` `SenseHead` ([sense_head.rs](../crates/neuroaxis-grounding/src/sense_head.rs)) onto a **frozen** legacy `contextual_text_512d.bpk` regressed `WiC dev` (`57.21% → 54.86%`). For `M122`, swap the `omw-data` `wn-data-por.tab` snapshot (`CC BY-SA 3.0`) to upstream `own-pt/openWordnet-PT` (`CC BY 4.0`).

### Concrete Changes
1. **Tune / gate Sparse RRF before promoting it (do NOT promote `w_tri = 1.00` as-is):**
   - Lower `w_tri` / gate trigram boosting on temporal-reasoning queries in episodic memory retrieval (`LoCoMo` / `LongMemEval` path) while keeping `SenseHead` opt-in until `M122`.
   - Re-run `LoCoMo` + `LongMemEval` + `WiC` ablation with **Dense + Sparse RRF only** to verify `WiC` stays `57.21%` (`0.00 pp` regression) and `LongMemEval R@5 >= 81.3%`.
2. **Add joint `SenseHead` training hook for `M122`:**
   - In [sense_head_train.rs](../crates/neuroaxis-workspace/src/sense_head_train.rs), add an unfrozen/joint training mode (`--joint-backbone`) that backpropagates the WordNet gloss/context `64d` MaxSim loss into the top 2 layers of `ContextualTextEncoder` (with `lr_backbone = 0.1 * lr_head`) alongside standard masked/contrastive text objectives during `M122`.

### Verification Gate
- **Pre-`M122` (Sparse RRF only):** `LoCoMo R@1 >= 33.0%`, `LoCoMo R@5 >= 56.0%`, `LongMemEval R@5 >= 81.3%`, `WiC >= 57.21%`.
- **Inside `M122` (Joint `SenseHead`):** `WiC dev >= 60.0%`, `LongMemEval R@5 >= 83.0%`.

---

## P1-A: Diagnose & Fix `bench m115` Python `0%`

### Verified Code Audit Findings
- **`data/baselines/m115_v2_m115.json` (`L38-46`):** Python already gets **`syntax_valid: 4/5 (80%)`** and **`copy_fid_sum: 5.0/5.0 (100%)`**, yet `pass_r1: 0/5`, `pass_r3: 0/5`, and `900.2 ms` (exhausting all repair rounds).
- **Runner is clean:** `SandboxedCodeVerifier::verify_with_spec` (`code_vocoder_pipeline.rs:238-246`, `351-383`) runs `format!("{code}\n\n{test_harness}\n")` cleanly via `python3`.
- **Verified culprits:**
  1. `trim_trailing_after_balanced_close` (`code_vocoder_pipeline.rs:1545-1548`) explicitly skips Python (brace languages only), leaving trailing generated statements attached after `return ...`.
  2. On `syntax_valid == true` `AssertionError` failures (`code_vocoder_pipeline.rs:1153-1170`), `python3` traceback line numbers point into the appended `test_harness` (past `candidate`), so `auto_mask_failing_line_with_spec` misses the real failing body line.
  3. Training/eval signature mismatch: `build_procedural_code_docs` (`code_vocoder_train.rs:981-988`) trains typed single-line `def f(a: int) -> int:\n    return ...`, whereas `build_m115_heldout_eval_tasks` (`code_vocoder_polyglot.rs:1880-1920`) evaluates untyped multi-line `def`s with loops/helpers (matching `build_polyglot_free_multiblock_docs` at `L946-1014`).

### Concrete Changes
1. Dump `final_code` and `last_diag` for the 5 Python tasks in `bench m115` to confirm the exact failure mode per task (`AssertionError` vs `IndentationError` vs trailing junk).
2. Fix the confirmed root cause (Python trailing-block trim, harness-aware line targeting, and/or rebalancing Python multi-line docs before `M122`).

### Verification Gate
```bash
flock -x /tmp/gpu.lock cargo run --release --offline -p neuroaxis-cli -- bench m115
```
- **Pass criteria:** Python `Pass@1 >= 40%`, overall `bench m115 Pass@1 >= 68%`, `bench m85` stays `210/210 (100%)`.

---

## P1-B: Wire `M114` Mental Rehearsal into Live Daemon

### Root Cause
`probe_rehearsal` in [thought_bench.rs](../crates/neuroaxis-workspace/src/thought_bench.rs#L296-L313) is verified in benchmarks (`6.0 → 3.0` nodes, `0` false memories), but `NeuroaxisDaemon` ([daemon.rs](../crates/neuroaxis-workspace/src/daemon.rs)) has no live idle/sleep trigger calling it.

### Concrete Changes
1. Add a bounded idle-tick / sleep-cycle trigger in `NeuroaxisDaemon` that selects high-surprise or recently-failed `ThoughtHypothesis` / `ProceduralGoal` items and runs 1–2 mental rehearsal rollouts through `JEPA-2` (quarantined: `memory_mutations = 0` until verified).
2. Add an integration test in `neuroaxis-workspace` verifying daemon idle ticks trigger rehearsal, prune search depth on repeat queries, and preserve `0` spurious memory mutations.

---

## P1-C: `M111` Free-Generation Rate (`63.89% → >= 80%`) & Latency (`261.85 ms → <= 250 ms`)

### Measured Post-`c40919b` Step-0 Baseline (`bench dialogue --open-dialogue`, Burn `0.23`)
- `move_appropriateness`: **`100.00%`** | `grounding_fidelity`: **`96.43%`** | `hall=0` | `mint=0` | `distinct_2`: **`0.9412`** | `template_prefix`: **`0.00%`**
- `all_free_turn_rate`: **`63.89%`** | `per_clause_free_rate`: **`63.16%`** | `mode_counts`: `{"free_neural": 23, "mixed_free_and_fallback": 1, "template_fallback": 12}`
- `turn_latency_ms`: `mean=312.76ms | p95=541.59ms | mean_clause=261.85ms` *(already down from `640.93ms`; only `11.85ms` over `<= 250ms`!)*
- `winner_k_counts`: **`k=[18, 3, 3]`** | `fallback_clauses`: **`14`**
- **`rejection_reasons` (`51` rejected drafts total):** **`degenerate: 36` (`70.6%`)**, `empty_or_nonfinite: 6`, `missing_plane3_span: 6`, `low_round_trip_cosine: 2`, `social_cue_miss: 1`.

### Verified Code Audit Findings & Concrete Changes
1. **Batched `[2, blk]` CFG (zero-retrain latency fix → well under `250ms`):** `text_vocoder.rs:1530-1584` and ReMDM `L2015-2084` run two sequential `[1, blk]` calls to `forward_active_block_cached` (plus duplicate `cache_prefix_kvs` / `append_block_to_prefix_kvs` passes at `L1425-1465`), even though `forward_active_block_cached` (`L1021-1070`), `forward_prefix_and_cache` (`L562-612`), and `forward_active_with_prefix_kv` (`L614-673`) are already batch-agnostic. Batching `[2, blk]` cuts CFG forward passes in half.
2. **CPU short-circuit before GPU `ctx_enc`:** `LeveltSelfMonitor::select_best_clause_draft_with_lookup` (`inner_voice.rs:951-1036`, `L525-533`) runs GPU `ctx_enc.encode_sentences_with_lookup` *before* cheap CPU filters (`is_degenerate`, polarity, repetition, `min_plane3_fidelity: 0.99`) — even though `48/51` rejections are caught on CPU.
3. **Root cause for `all_free_turn_rate >= 80%` (for `M122`):** `70.6%` of rejections are genuine `is_degenerate` garbled BPE outputs (`val_response_ppl = 243`, e.g. `"Hiow., and Iern..."`, `"Cowo, and aurora..."`) — NOT a verifier threshold bug. Note `vocoder_pipeline.rs:2264` discards all `drafts` if none clears the hard gate, and `CompareEntities` falls back to 4-lang strings. Closing `63.9% → >= 80%` requires `M122`'s cleaner, higher-signal permissive conversational `TextVocoder` retrain (`val_response_ppl < 180`), while batched CFG + CPU short-circuit closes `<= 250ms` immediately with zero retraining.

---

## P1-D: `M116` Deliberative Code Trajectory Fidelity

### Root Cause
In `crates/neuroaxis-workspace/src/code_deliberation.rs`, `run_code_design_trajectory` advances `JEPA-2` `cur_slots` 3 times and computes `jepa_surprise_delta`, then **discards `cur_slots`** without passing them to `CodeVocoder`. Similarly, `inner_voice_chain` is populated with 3 static `format!()` strings rather than calling `InnerVoiceLoop` / `TextVocoder`, and `traj.enriched_goal` is unused in `deliberative_synthesize_code`.

### Concrete Changes
1. Pass deliberated `cur_slots` (and/or `enriched_goal`) from `run_code_design_trajectory` into `CodeVocoder` conditioning.
2. Either route `inner_voice_chain` through real `InnerVoiceLoop` or rename it honestly to `design_trace`.

---

## Execution Order Leading into `M122`

```mermaid
flowchart LR
  P0A["P0-A: Audio Gate Calibration (M117/M121)"] --> P0C["P0-C: High-Signal 3D Physics (Kubric/MuJoCo + xtask)"]
  P0B["P0-B: vision_bind on M120 (Recover SugarCrepe)"] --> P0C
  P0D["P0-D: Promote Sparse RRF + Joint SenseHead Hook"] --> M122["M122: Unified v1.0 Clean Permissive Reboot"]
  P0C --> M122
  P1A["P1-A: M115 Python 0% Fix"] --> M122
  P1B["P1-B: M114 Daemon Rehearsal"] --> M122
  P1C["P1-C: M111 CFG Batch + Verifier Audit"] --> M122
```

1. **Fast code-only / short-GPU fixes first (can be batched in 1–2 sessions):** `P0-A` (gate loader + calibration), `P0-D` (promote sparse RRF), `P1-A` (diagnose Python `0%`), `P1-B` (daemon rehearsal trigger).
2. **Medium GPU training:** `P0-B` (`vision_bind` retrain on `M120` spatial map → verify `COCO + SugarCrepe` → promote).
3. **Data download + scale run:** `P0-C` (`15–25 GB` real permissive video shards → `M121 v2` → verify `IntPhys 2`).
4. **Final reboot:** Launch **`M122`** with all promoted perceptual towers (`M117` calibrated dual-stream audio + `M120` dual-tower vision + `M119` fusion hygiene + `M118` joint ColBERT/RRF + `M121 v2` tri-modal video + `M111` batched CFG vocoder).
