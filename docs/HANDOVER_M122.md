# Handover Spec: Permissive-Only Purge, Pre-`M122` Fixes & Unified v1.0 Reboot (`H1`–`H10`)

> **Target Runner:** Single sequential orchestrator (e.g., Orchestrator Neon Medium coordinating Helium Medium workers). Execute tickets **`H1` → `H10` strictly in order**, committing after each green ticket. **Zero additional paper research is needed** — all `H1`–`H10` papers (including `R-283`–`R-286` for `H6`) are already verified in [docs/REFERENCES.md](REFERENCES.md).
> **Repo State at Handover:** `main` (`c523a79` + `ROADMAP.md` status sync; 18 superseded `checkpoints_*` scratch dirs already pruned).
> **Mandatory Reading First:** [AGENTS.md](../AGENTS.md), [docs/DATA_LICENSES.md](DATA_LICENSES.md), [docs/PLAN_PRE_M122.md](PLAN_PRE_M122.md), and the tail of [docs/JOURNAL.md](JOURNAL.md) (`D-121`–`D-125`).

---

## 0. Policy & Operating Guardrails (Do Not Violate)

1. **Strict Permissive Non-Share-Alike Training Data Only:**
   - **Allowed (Permissive real/sim):** `PD`, `CC0`, `CC BY 2.0/3.0/4.0`, `ODC-By 1.0`, `MIT`, `Apache-2.0`, `BSD`, `ISC`, `Unlicense`, `WordNet 3.0`.
   - **Allowed (Synthetic-distillable, disclosed + 13-gram eval-deduped per `D-066`):** `Cosmopedia` (`Apache 2.0`, Mixtral-8x7B), `PD12M` Florence-2 captions (`MIT`, over `CC0` images), `self_oss_instruct_sc2` (`ODC-By 1.0`, StarCoder2-15B). *(If the user flips this toggle to human/sim-only, drop those 3 dirs in `H4`/`H5`.)*
   - **Strictly FORBIDDEN in training & PURGED from disk (`H5`):**
     - Share-alike: `ConceptNet 5` (`CC BY-SA 4.0`), `SimpleWiki` / `ptwiki` / `eswiki` / `dewiki` (`CC BY-SA 4.0`), old `omw-data` `wn-data-por.tab` (`CC BY-SA 3.0`), `Rosetta Code` (`GFDL-1.2`).
     - Non-commercial / Unclear / Restricted: `Flickr30k` (NC), `ESC-50` train copies (`CC BY-NC 3.0`), `SciQ` (`CC BY-NC 3.0`), `CIFAR-100` (Unclear), `CC3M` (Unclear), `OpenBookQA` (Unclear), `TinyStories` (Synthetic-restricted), `SmolTalk` (Synthetic-restricted).
   - **Strictly PRESERVED Read-Only:** `data/eval/*` (held-out evaluation only; `data/eval/esc50/meta/esc50.csv` is also used strictly as a read-only Freesound-ID exclusion list when loading `FSD50K`).
2. **Code First, Disk Purge Second:** Complete **`H1`–`H4`** (and pass `cargo nextest`) **before** deleting any dataset in **`H5`**.
3. **No Legacy Shims (Invariant 6):** Remove non-permissive training flags, loaders, and fallback shims cleanly instead of deprecating them.
4. **Honest Zero-Shot Perception + `Invariant 5`:** Because `Flickr30k` and `ESC-50 Folds 1–4` are removed permanently, report honest 100% permissive from-scratch `COCO` / `ESC-50 Fold 5` scores in `M122` and preserve `memory swap-encoder` (Apache-2.0 plug-in sensors) as an opt-in tier.
5. **Staging Safety & Backup:** Keep **one** temporary backup of pre-reboot `data/checkpoints/` + `data/sessions/live/` at `data/backup_pre_m122/` (`H7`), build all `M122` weights inside `data/checkpoints_m122_staging/`, and atomically cut over to `data/checkpoints/` only after Stage 4 clears gates (`H10`).
6. **Hardware & Orchestration Rules (`AGENTS.md`):**
   - Start by confirming `codebase-memory-mcp` index freshness on `/var/home/eberlitz/projects/neuroaxis` (project `var-home-eberlitz-projects-neuroaxis`); query the graph in the parent and pass bounded file/symbol context to Helium Medium workers.
   - Always pass `--offline` to Cargo; **never** run concurrent Cargo builds.
   - Wrap every GPU job in `flock -x /tmp/gpu.lock timeout --signal=TERM --kill-after=15 <secs> ... > /tmp/<job>.log 2>&1`, check/kill orphan `neuroaxis-cli` processes before launching `rocm-dev` jobs, and echo only `tail -n 30` (zero polling).

---

## 1. Verified Baseline (`main` @ `c523a79`) & Open Ceilings to Close

| Metric | Current (`main`) | Target After `H1`–`H10` | Closed By |
|---|---:|---:|---|
| `eval --full` `Composite` | `100.0 / 100.0` | `100.0 / 100.0` (`0` leaks) | `H7`–`H10` |
| `M111` `all_free_turn_rate` / `val_ppl` | `63.89%` / `243.34` | **`>= 80.0%` / `< 150`** (`<= 250 ms/clause`) | `H9` (`Cosmopedia` + `Common Pile`) |
| `M118` `WiC dev` (`n=638`) | `57.21%` | **`>= 60.0%`** | `H7` (`--joint-backbone` `64d` ColBERT) |
| `LoCoMo R@1 / R@5` | `34.6% / 56.7%` | `>= 34.0% / >= 56.0%` | `H7` (sparse RRF + joint `SenseHead`) |
| `LongMemEval R@5` (`n=500`) | `81.7%` (`TR 78.0%`) | **`>= 83.0%`** | `H7` |
| `M115` `bench m115` Python / Overall | `0.0%` (`0/5`) / `60.0%` | **`>= 40.0%` / `>= 68.0%`** (`m85 210/210`) | `H4` + `H9` (`code_m122` Python rebalance) |
| `IntPhys 2` `spatial_pred_max` (`M91`/`D-125`) | `53.3%` (`< copy_last 53.8%`) | **`> copy_last_max`, target `>= 58.0%`** | `H6` (`SpatialTemporalPredictor`) + `H7` |
| Tri-Modal `V↔A R@5` (val) | `0.007` (silent `CLEVRER`) | **`>= 0.30`** | `H6` (`MuJoCo` contact-synced `FSD50K`) |
| `COCO R@10` (`n=100`) / `SugarCrepe` (`n=740`) | `60.0%` / `61.76%` *(Flickr30k)* | Permissive `>= 55%` (stretch `>= 60%`) / **`>= 62.0%`** | `H7` (unfrozen hub + `DOCCI`/`OI`/`PD12M`) |
| `SpeechCmd` / `FSD50K val` / `Overlap both` | `91.1%` / `56.8%` / `94.0%` *(ESC-50 cal)* | `>= 91.0%` / **`>= 60.0%`** / `>= 90.0%` (honest zero-shot `ESC-50`) | `H7` (pure permissive `FSD50K` + `SpeechCmd`) |
| `M93` Sound Imagination `cycle_cos` | `0.815 / 0.847` *(ESC-50)* | **`>= 0.80`** (100% permissive `FSD50K`) | `H3` + `H9` |
| License Audit (`data/train/` & `data/checkpoints/`) | Mixed (NC / SA / Unclear) | **100% Permissive + Disclosed Distillable (`0` violations)** | `H1`–`H5`, `H10` |

---

## 2. Sequential Execution Plan (`H1`–`H10`)

### Ticket `H1` — Ingest, Grounding & Hydration Permissive Refactor (CPU / Code-Only)
- **Goal:** Remove `CIFAR-100`, `ConceptNet`, `TinyStories`, and non-permissive curriculum discovery from `neuroaxis-ingest`, `neuroaxis-grounding`, and `cli/src/train.rs`.
- **Exact Edits:**
  1. `crates/neuroaxis-ingest/src/download.rs`: Replace `ensure_datasets` (`WordNet + CIFAR-100`) with `ensure_wordnet30(cache_dir)` returning `WordNetPaths { wordnet_dir }`. Remove `CIFAR100_URL` / `CIFAR100_FILES`.
  2. Delete `crates/neuroaxis-ingest/src/cifar100.rs` and `crates/neuroaxis-ingest/src/conceptnet.rs` (and remove exports from `crates/neuroaxis-ingest/src/lib.rs`).
  3. `crates/neuroaxis-ingest/src/curriculum.rs`: Delete `read_tinystories_chunk` and remove `simplewiki`/`ptwiki`/`eswiki`/`dewiki`/`conceptnet`/`flickr30k`/`esc50` from `discover_curriculum_sources`. Discover strictly permissive sources under `data/train/`: `childhood_m110`, `common_pile_m122`, `cosmopedia_m122`, `atomic2020`, `visual_genome` (JSON graphs only), `permissive_vision`, `fsd50k`, `speech_commands_v2`, `librispeech`, `massive`, `oasst1`, `wordnet_pt`.
  4. `crates/neuroaxis-grounding/src/{lexicon.rs, train.rs, hydrate.rs, lib.rs}`:
     - Delete `conceptnet_hydrate.rs` (`hydrate_conceptnet_for_langs`, `hydrate_conceptnet_and_collect_features`).
     - Decouple `SelectedLexicon::build` and `train_grounding` from `Cifar100Dataset` → align `WordNet 3.0` + upstream `data/train/wordnet_pt/wn-data-por.tab` (`own-pt/openWordnet-PT` `CC BY 4.0`) with visual embeddings/crops from `data/train/permissive_vision` (`DOCCI` + `Open Images CC BY 2.0` + `PD12M`).
     - Update `hydrate_grounded_memory` / `load_or_hydrate_cached_memory_for_dim` to hydrate strictly from `WordNet 3.0` + `wordnet_pt` (`CC BY 4.0`) + `ATOMIC 2020` (`CC BY 4.0`) + `Visual Genome` scene graphs (`CC BY 4.0`).
  5. `crates/neuroaxis-cli/src/{train.rs, bench.rs, memory.rs}`: Update `run_train_grounding` (remove `encode_cifar_pool` / `Cifar100Dataset`), plus callers of `ensure_datasets` (`run_train_jepa`, `run_train_rim`, `run_train_policy`, `run_bench_vram`, `run_rim_ablation`, `run_refresh_prototypes`, `run_shadow_read`).
- **Verification Gate:**
  ```bash
  cargo clippy --offline --workspace --all-targets -- -D warnings
  cargo nextest run --offline -p neuroaxis-ingest -p neuroaxis-grounding
  ```
- **Commit:** `refactor(h1): remove CIFAR-100, ConceptNet & TinyStories from ingest and grounding`

---

### Ticket `H2` — Permissive `DeclarativeMemoryIndex` & `PlausibilityScorer` (CPU / Code-Only)
- **Goal:** Replace `conceptnet_commonsense_en.tsv` + `simplewiki_en.jsonl` (`CC BY-SA`) in `eval.rs`, `declarative_index.rs`, and `plausibility_train.rs` so deleting `data/train/conceptnet` and `data/train/text` never drops Frontier MCQ or plausibility training.
- **Exact Edits:**
  1. `crates/neuroaxis-workspace/src/declarative_index.rs`:
     - Replace `ensure_conceptnet_commonsense_cache`, `load_conceptnet_tsv`, and `load_simplewiki_jsonl` with permissive equivalents:
       - `ensure_permissive_commonsense_cache(train_dir, out_tsv)` compiling `(head, rel, tail, weight)` edges from `data/train/atomic2020/train.tsv` (`CC BY 4.0`) + `data/train/visual_genome/{relationships,attributes}.json` (`CC BY 4.0`) + `WordNet 3.0` gloss/hypernym edges (stored as `permissive_commonsense_en.tsv`).
       - `load_permissive_prose_jsonl` ingesting `data/train/common_pile_m122/{libretexts,pressbooks,oercommons}.jsonl` + `data/train/cosmopedia_m122/{openstax,khanacademy,wikihow}.jsonl` while preserving strict eval holdout dedup (`CSQA`/`PIQA`/`ARC`/`WinoGrande`).
     - Update `declarative_index_enforces_wiki_holdout_and_scores_coevidence_and_conceptnet` test to test the permissive index & holdout dedup.
  2. `crates/neuroaxis-workspace/src/eval.rs` (`L1782-L1795`): Switch `run_cognitive_eval` from `conceptnet_commonsense_en.tsv` + `simplewiki_en.jsonl` to `permissive_commonsense_en.tsv` + permissive prose JSONLs.
  3. `crates/neuroaxis-workspace/src/plausibility_train.rs` & `crates/neuroaxis-cli/src/train.rs` (`run_train_plausibility`): Delete `collect_conceptnet_triplets`, `collect_simplewiki_triplets`, `collect_tinystories_triplets`; train strictly on `collect_atomic2020_triplets` (`CC BY 4.0`) + `collect_wordnet_gloss_triplets` + new `collect_visual_genome_triplets` (`CC BY 4.0`) + `collect_common_pile_triplets` (`LibreTexts`/`Pressbooks`/`OERCommons`/`Cosmopedia`).
- **Verification Gate:**
  ```bash
  cargo clippy --offline --workspace --all-targets -- -D warnings
  cargo nextest run --offline -p neuroaxis-workspace declarative_index plausibility
  ```
- **Commit:** `refactor(h2): replace ConceptNet/SimpleWiki with permissive ATOMIC/VG/CommonPile in declarative index & plausibility`

---

### Ticket `H3` — Vision, Audio & Sound Imagination Permissive Trainers (CPU / Code-Only)
- **Goal:** Eliminate every training reference to `Flickr30k`, `CC3M`, and `data/train/esc50` (`CC BY-NC`) across vision, audio, fusion hygiene, and imagination trainers.
- **Exact Edits:**
  1. `crates/neuroaxis-workspace/src/neural_encoders.rs`: Delete `Flickr30kDataset`, `parse_flickr30k_csv_row`, `Cc3mTarDataset`, and `Esc50Dataset::load_train_val` (keep eval-only `Esc50Dataset::load_fold5_eval` reading `data/eval/esc50/`).
  2. `crates/neuroaxis-cli/src/train.rs`:
     - `run_train_encoders`: Remove `Flickr30k`, `CC3M`, and `ESC-50` train loading; use `data/train/permissive_vision` + `FSD50K` (`CC0`/`CC BY 3.0`, `0` ESC-50 IDs using `data/eval/esc50/meta/esc50.csv` purely as exclusion filter) + `SpeechCmd v2` (`CC BY 4.0`).
     - `run_train_audio_env`: Delete `--esc50-calibrate` flag and all `ESC-50 Folds 1–4` calibration paths; calibrate `AudioStreamGate` strictly on `SpeechCmd v2 train` + clean permissive `FSD50K dev` + 0 dB overlaps.
     - `run_train_sound_imagination` (`L3864-4236`): Replace `data/train/esc50` (`CC BY-NC`) with **clean permissive `FSD50K` (`CC0`/`CC BY 3.0`, `0` ESC-50 Freesound IDs, `data/cache/fsd50k_permissive_mels_40x64.bin` / `data/train/fsd50k`)**, reserving a deterministic uploader-disjoint internal val split.
     - `run_train_imagination`: Replace `Flickr30k` with `data/train/permissive_vision` (`DOCCI` + `Open Images CC BY 2.0` + `PD12M`) + `SimWorld2D`/`MuJoCo`/`CLEVRER`.
  3. `crates/neuroaxis-workspace/src/vision_bind.rs` & `crates/neuroaxis-cli/src/{m119.rs, m120.rs}`:
     - Remove `--corpus flickr-docci` / `Flickr30k` paths in `m120.rs`, `m119.rs`, `vision_bind.rs`, and `l3_immersion.rs`.
     - Calibrate `vision_bind` `slot_weight` on a strictly held-out internal validation slice of `DOCCI`/`Open Images CC BY 2.0` (zero `COCO val2017` / `SugarCrepe` overlap).
     - Preserve `memory swap-encoder` (`Invariant 5`) untouched.
  4. `crates/neuroaxis-cli/src/main.rs`: Update `print_train_usage` descriptions so none advertise `CIFAR-100`, `Flickr30k`, `ESC-50`, `ConceptNet`, `Wiki`, or `TinyStories`.
- **Verification Gate:**
  ```bash
  cargo clippy --offline --workspace --all-targets -- -D warnings
  cargo nextest run --offline -p neuroaxis-workspace vision_bind vision_dual audio_dual_stream sound_imagination fusion_hygiene
  ```
- **Commit:** `refactor(h3): remove Flickr30k, CC3M & ESC-50 train paths across vision/audio/imagination trainers`

---

### Ticket `H4` — Text, `64d` ColBERT & `CodeVocoder` Permissive Trainers (CPU / Code-Only)
- **Goal:** Switch `ContextualTextEncoder`, `SenseHead`, `TextVocoder`, and `CodeVocoder` strictly to permissive corpora, and wire the Python multi-line rebalancing fix (`P1-A`) + `Cosmopedia`/`Common Pile` conversational uplift (`P1-C`) ready for `M122`.
- **Exact Edits:**
  1. `crates/neuroaxis-workspace/src/text_train.rs` & `crates/neuroaxis-cli/src/train.rs` (`run_train_text_encoder`):
     - Delete `load_flickr_train_captions_only`, `load_conceptnet_multiclause_chains`, and all `simplewiki`/`ptwiki`/`eswiki`/`dewiki`/`tinystories` reads.
     - Wire permissive text sources: `data/train/childhood_m110/{en,pt,es,de}.jsonl` + `data/train/common_pile_m122/*.jsonl` + `data/train/cosmopedia_m122/*.jsonl` + `data/train/permissive_vision/manifest.jsonl` captions + `data/train/atomic2020/train.tsv` multi-clause causal chains + `WordNet 3.0` + `data/train/wordnet_pt/wn-data-por.tab` (`CC BY 4.0`).
     - Add `--out-dir` support (default `data/checkpoints`) to all Stage 1–3 trainers that still hardcode `data/checkpoints` so `H7`–`H9` can train cleanly into `data/checkpoints_m122_staging/`.
  2. `crates/neuroaxis-workspace/src/sense_head_train.rs`: Default `--include-pt` to **true** using verified upstream `data/train/wordnet_pt/wn-data-por.tab` (`CC BY 4.0`, checking `ATTRIBUTION.json` license == `CC-BY-4.0`) and verify `--joint-backbone` saves both updated `contextual_text_512d.bpk` and `sense_head_64d.bpk` to `--out-dir`.
  3. `crates/neuroaxis-workspace/src/vocoder_train.rs`: Wire `data/train/cosmopedia_m122/*.jsonl` + `data/train/common_pile_m122/{libretexts,pressbooks,oercommons,dpi}.jsonl` alongside `data/train/childhood_m110` + `oasst1` (with 13-gram eval dedup against `M97`–`M112` / `WiC` / `LoCoMo` / `LongMemEval`) into `train_text_vocoder` so `M122` pushes `val_response_ppl < 150` and `all_free_turn_rate >= 80%`.
  4. `crates/neuroaxis-workspace/src/code_vocoder_train.rs` & `crates/neuroaxis-cli/src/train.rs` (`run_train_code_vocoder`):
     - Delete `rosetta_path` (`--rosetta-path`, `GFDL-1.2`) cleanly.
     - Ingest `data/train/permissive_code_m115` + `data/train/code_m122/{commitpackft,mbpp_train.jsonl,self_oss_instruct_sc2.jsonl}` + `data/train/common_pile_m122/stackv2_edu` (keeping strict `EvalDedupIndex` against `HumanEval`/`MultiPL-E`/`M85`/`M115`/`M116`).
     - **Fix `P1-A` Python `0%` distribution mismatch:** ensure Python training chunks allocate `>= 35%` weight to **untyped & typed multi-line functions with loops, conditionals, accumulators, and local helpers** (matching `build_m115_heldout_eval_tasks` diversity without leaking eval tasks), not single-line `def f(a: int) -> int: return ...`.
- **Verification Gate:**
  ```bash
  cargo clippy --offline --workspace --all-targets -- -D warnings
  cargo nextest run --offline --workspace
  ```
- **Commit:** `refactor(h4): wire permissive text/code corpora, Python rebalancing & --out-dir staging support`

---

### Ticket `H5` — Pure-Rust License Auditor, Script Cleanup & Disk Purge (`~14+ GiB` Reclaimed)
- **Prerequisite:** `H1`–`H4` merged and `cargo nextest run --offline --workspace` 100% PASS.
- **Exact Edits & Actions:**
  1. **Add `cargo xtask audit-licenses`** in `crates/neuroaxis-xtask/src/main.rs`:
     - Walks `data/train/` and `data/cache/`.
     - Fails closed (non-zero exit) if any banned dir/file exists (`cc3m`, `flickr30k`, `conceptnet`, `polyglot_code`, `cifar100`, `simplewiki`, `ptwiki`, `eswiki`, `dewiki`, `tinystories`, `sciq`, `openbookqa`, `data/train/esc50`, `trimodal_downloads`, `rosetta`) OR if any `ATTRIBUTION.json` lists `BY-SA`, `BY-NC`, `GFDL`, `GPL`, `LGPL`, `AGPL`, `Synthetic-restricted`, or `Unclear`.
     - Add unit test verifying both allow and reject cases.
  2. **Retire legacy non-permissive scripts:** Delete `scripts/download_polyglot_code.sh` and `scripts/extract_m121_trimodal_shards.py`; strip non-permissive (`ConceptNet`, `SimpleWiki`, `TinyStories`, `Flickr30k`, `CC3M`, `ESC-50` train, `SciQ`, `OpenBookQA`, `omw-data`) blocks from `scripts/download_datasets.sh` and `scripts/download_train_data.sh`.
  3. **Safety check before `rm`:** Confirm `data/eval/coco2017` and `data/eval/esc50` are real standalone directories (not symlinks into `data/cache/datasets/`), and confirm `data/train/visual_genome/` contains zero raw `.jpg`/`.png` files.
  4. **Purge non-permissive / share-alike training data on disk (`~14.3 GiB`):**
     ```bash
     rm -rf \
       data/train/cc3m \
       data/train/flickr30k \
       data/train/esc50 \
       data/train/conceptnet \
       data/train/text \
       data/train/polyglot_code \
       data/train/trimodal_shards_m121 \
       data/cache/cifar100 \
       data/cache/datasets \
       data/cache/trimodal_downloads \
       data/cache/hydrated_memory_*_v4.* \
       data/train/visual_genome/*.zip
     ```
     *(Keep `data/eval/*` 100% untouched! Keep `data/checkpoints/` untouched until `H10`!)*
  5. Update `docs/DATA_LICENSES.md` to mark all purged sources as removed from code & disk.
- **Verification Gate:**
  ```bash
  cargo run --offline -p neuroaxis-xtask -- audit-licenses
  cargo clippy --offline --workspace --all-targets -- -D warnings
  cargo nextest run --offline --workspace
  ```
- **Commit:** `chore(h5): add xtask audit-licenses, retire non-permissive scripts & purge SA/NC training data`

---

### Ticket `H6` — Fix `D-125` Wall: `SpatialTemporalPredictor` (`[B,4,64,320] → [B,64,320]`) + Contact-Synced `MuJoCo+FSD50K` Shards
- **Goal:** Solve the `D-125` hard-stop before running `M122`: replace globally pooled `512d` `TemporalVisionEncoder` MLP with patch-level spatial prediction backed by verified `R-283` (V-JEPA L1 patch VoE), `R-284` (*Frozen in a Frame* TI-JEPA finite-difference velocity codes), `R-285` (*Inertial-JEPA* gated inertial residuals on CLEVRER/MOVi), and `R-286` (*TimeSformer* divided space-time attention), paired with true contact-synchronized 3D `MuJoCo+FSD50K` `TRI1` shards.
- **Exact Architecture Spec:**
  1. **`SpatialTemporalPredictor` (`crates/neuroaxis-workspace/src/neural_encoders.rs`, saved as `temporal_vision_512d.bpk` + `temporal_vision_512d.meta.json`, zero legacy MLP shim):**
     - Input: `frames_spatial: Tensor<B, 4>` of shape `[B, T=4, P=64, C=320]` (from `VisionDualTowerEncoder::forward_with_spatial_map`) + optional `action: Option<Tensor<B, 2>>` (`[B, ACTION_DIM]`).
     - **Explicit finite-difference velocity input (`R-284`, fixing single-frame velocity blind spot):** compute per-patch finite differences `v_0 = 0`, `v_t = x_t - x_{t-1}` (`t = 1..3`) and inject via a learned `vel_proj(v_t)` added to `x_t` alongside learned `spatial_pos: [1, 1, 64, 320]` + `temporal_pos: [1, 4, 1, 320]` + optional projected action bias.
     - `2`–`3` **TimeSformer divided space-time Pre-LN Transformer blocks (`R-286`)** (`d_model=320, n_heads=5, d_ff=640`, GELU, `~3.5M–4.5M` params total):
       - Temporal self-attention across `T=4` independently per patch `p ∈ 0..64` (`[B*64, 4, 320]`).
       - Spatial self-attention across `P=64` (`8×8` grid) at each timestep (`[B*4, 64, 320]`) so moving objects and occluders interact across neighboring patches.
     - **Gated Inertial Prior + Interaction Residual Readout (`R-285`, gated to handle `camera:Moving` parallax counterpoint):**
       - From final timestep `h[:, 3]`, predict per-patch inertia gate `γ_p = sigmoid(inertia_gate(h[:, 3]))` (`[B, 64, 1]`) and interaction residual `δ_p = spatial_head(h[:, 3])` (`[B, 64, 320]`):
         `pred_next_spatial = x[:, 3] + γ_p * (x[:, 3] - x[:, 2]) + δ_p`
       - Pooled hub prediction: `pred_next_z = l2_normalize(hub_head(mean_p(pred_next_spatial)))` (`[B, 512]`).
     - Expose `forward_spatial_clip(&self, x: Tensor<B, 4>, action: Option<Tensor<B, 2>>) -> (Tensor<B, 3>, Tensor<B, 2>)` returning `(pred_next_spatial [B,64,320], pred_next_z [B,512])`.
  2. **Motion-Weighted L1 + Velocity + Multi-Step Loss (`crates/neuroaxis-workspace/src/trimodal_pretrain.rs`):**
     - Compute per-patch motion weight `w_p = 1.0 + 4.0 * clamp(||target_p - last_p||_1 / τ, 0, 2)` (`τ = 0.25`) so moving/occluded patches dominate over static background.
     - **Primary patch L1 + cosine loss (`R-283`):** `L_patch = mean(w_p * (L1(pred_p, target_p) + 0.5 * (1 - cos(pred_p, target_p))))`.
     - **Joint finite-difference velocity loss (`R-284`):** `L_vel = mean(w_p * L1((pred_p - last_p), (target_p - last_p)))` (prevents `copy_last` collapse when objects are moving).
     - Explicit patch beat-`copy_last` margin: `L_beat = mean(w_p * relu(L1(pred_p, target_p) - L1(last_p, target_p) + 0.02))`.
     - Train across both `1`-step (`t -> t+1`) and `2`-step (`t -> t+2`, autoregressive rollout on 5-frame clips) horizons so `SpatialTemporalPredictor` predicts through short occlusions (`R-283`).
     - Keep `L_av` (`SigLIP` Vision↔Audio), `L_txt` (with `p_text_drop = 0.40`), and `L_fh` (`M119` fusion hygiene) balanced alongside `20–30%` static replay (`DOCCI`/`PD12M`/`FSD50K`).
  3. **Localized Top-`k` Spatial L1 VoE Scoring in `bench m91` (`crates/neuroaxis-cli/src/bench.rs:6422`):**
     - Extract `[N, 64, 320]` spatial patch grids via `VisionDualTowerEncoder::encode_chw_batch_with_spatial` (default `--fps 5`, i.e. `200 ms` step where motion/occlusion is salient, not `67 ms` @ `15 fps`).
     - Per sliding window `w`, compute per-patch **L1 prediction error** (`R-283`/`R-182`) `e_p = mean_c(|pred_p - target_p|)` vs. both `copy_last` (`|last_p - target_p|`) and un-gated linear-inertia (`|(2*last_p - prev_p) - target_p|`) controls (also support `k=2` rollout horizon `--horizon 1|2`).
     - Frame surprise = **mean of top-`k` (`k = 8`) highest-error patches** (so a teleporting/disappearing object in 4–8 patches is never drowned out by 56 static background patches!). Report `spatial_l1_max`, `spatial_l1_mean`, `copy_last_l1_max`, and `inertia_l1_max` across all `IntPhys 2` principles (`permanence`, `solidity`, `immutability`, `continuity`) and `camera:Fixed` vs `camera:Moving`.
  4. **Contact-Synchronized 3D `MuJoCo` + `FSD50K` `TRI1` Shards (`crates/neuroaxis-mujoco/` + `crates/neuroaxis-cli/src/m121.rs` or `crates/neuroaxis-xtask/src/trimodal.rs`):**
     - Generate `>= 2,000` 3D `MuJoCo` (`Apache 2.0`) multi-object physics clips (`5` frames @ `5 fps`, `128×128` RGB via `MujocoEnv::render_rgb_frame`) across diverse scenes (collisions, falls, pushes, occlusions) while reading `MjData` contact-force impulses per frame.
     - Place clean permissive `FSD50K` (`CC0`/`CC BY 3.0`, `0` ESC-50 IDs) impact/slide/roll waveforms **aligned to the exact contact-impulse frame offset** (low ambient noise on non-contact frames), and combine with the `3,991` `CLEVRER` (`CC BY 4.0`) visual clips into `data/train/trimodal_shards_m121_v3` (`ATTRIBUTION.json` included, `0` leaks).
     - Note: in `V↔A` val evaluation, score `V↔A R@5` specifically on clips with real contact-synced audio (not silent `CLEVRER` prototype clips) so retrieval measures genuine cross-modal synchrony!
- **Pre-`M122` Isolated Smoke Validation (`rocm-dev`, `data/checkpoints/` stays frozen!):**
  ```bash
  cargo clippy --offline --workspace --all-targets -- -D warnings
  cargo nextest run --offline -p neuroaxis-workspace trimodal spatial_temporal
  # Check/kill any stray neuroaxis-cli first, then run under flock:
  flock -x /tmp/gpu.lock timeout --signal=TERM --kill-after=15 3600 \
    distrobox enter rocm-dev -- bash -lc \
    "cargo run --profile gpu-dev --offline --features rocm -p neuroaxis-cli -- train trimodal --arm trimodal --vision-lr-scale 0.0 --shards-dir data/train/trimodal_shards_m121_v3 --out-dir data/checkpoints_h6_probe" \
    > /tmp/h6_trimodal.log 2>&1
  flock -x /tmp/gpu.lock cargo run --release --offline -p neuroaxis-cli -- bench m91 --split Main --fps 5 --checkpoints-dir data/checkpoints_h6_probe --json /tmp/h6_m91.json
  ```
- **Pass Criteria (Pre-Registered):** `IntPhys 2 spatial_pred_max > spatial_copy_last_max` (target `>= 58.0%`), contact-synced `V↔A R@5 >= 0.30`, `0` leaks, `0` frozen `.bpk` writes (`rm -rf data/checkpoints_h6_probe` after logging in `docs/JOURNAL.md`).
- **Commit:** `feat(h6): patch-level SpatialTemporalPredictor, localized IntPhys2 VoE & MuJoCo contact-synced TRI1 shards`

---

### Ticket `H7` — `M122` Stage 0 & Stage 1: Fresh Permissive Sensory Hub (`rocm-dev` BF16)
- **Stage 0 (Snapshot & Staging Setup):**
  1. Run pre-reboot baselines into `data/baselines/pre_m122_*.json`:
     - `eval --full --session data/sessions/live --json data/baselines/pre_m122_eval.json`
     - `bench dialogue --open-dialogue --json data/baselines/pre_m122_dialogue.json`
     - `bench m115 --json data/baselines/pre_m122_m115.json`
     - `bench m116 --deliberative-only --json data/baselines/pre_m122_m116.json`
     - `bench m91 --split Main --fps 5 --json data/baselines/pre_m122_m91.json`
  2. Back up current live state once: `mkdir -p data/backup_pre_m122 && cp -a data/checkpoints data/sessions/live data/backup_pre_m122/`.
  3. Create `STAGING=data/checkpoints_m122_staging` and copy **only** the already-100%-permissive (`CC BY 4.0`) voice checkpoints unchanged:
     - `voice_cfm_16k.bpk`, `voice_vocos_16k.bpk`, `voice_expressive_cfm_16k.bpk`, `voice_expressive_vocos_16k.bpk`, `voice_speaker_cfm_16k.bpk`, `speaker_encoder_192d.bpk`.
- **Stage 1 Execution Order (all writing into `$STAGING`, strictly 100% permissive):**
  1. `train grounding --out-dir $STAGING` (`WordNet 3.0` + `own-pt` `CC BY 4.0` + `DOCCI`/`OpenImages`/`PD12M`).
  2. `train text-encoder --out-dir $STAGING` + `--long-context`, followed by **`train sense-head --joint-backbone --include-pt --out-dir $STAGING`** (unfreezing top 2 `ContextualTextEncoder` blocks).
  3. `train encoders --out-dir $STAGING` (Speech `SpeechCmd v2` + `LibriSpeech` → `audio_encoder_512d.bpk`) + `train audio-env --out-dir $STAGING` (`HTS-AT-Tiny` on pure permissive `FSD50K` `CC0`/`CC BY 3.0`, `0` ESC-50 IDs, calibrated 12-feature logistic `AudioStreamGate`).
  4. `train vision-dual --corpus permissive --out-dir $STAGING` (`10.8M` `I-JEPA + SigLIP` on `DOCCI`/`OpenImages`/`PD12M`/`CLEVRER`/`MuJoCo`) + `train vision-bind --checkpoints-dir $STAGING` (aligned to the fresh unfrozen text+grounding hub).
  5. `train trimodal --arm trimodal --shards-dir data/train/trimodal_shards_m121_v3 --out-dir $STAGING` (co-training `SpatialTemporalPredictor` + `FusionHygieneAdapter` with `20–30%` static replay).
- **Stage 1 Verification Gate (on `$STAGING`):**
  - `WiC dev >= 60.0%` (up from `57.21%`)
  - `LoCoMo R@1 >= 34.0%`, `R@5 >= 56.0%`; `LongMemEval R@5 >= 83.0%`
  - `SpeechCmd >= 91.0%`, `FSD50K val >= 60.0%`, `Overlap both_streams_active >= 90.0%`, honest zero-shot `ESC-50 Fold 5` logged
  - Permissive `COCO R@10 >= 55.0%` (stretch `>= 60.0%`), `SugarCrepe >= 62.0%` + `memory swap-encoder` dry-run `fit_cos >= 0.90`
  - `IntPhys 2 spatial_pred_max >= 58.0%` (`> copy_last_max`), contact-synced `V↔A R@5 >= 0.30`, `10×` scale-skew `>= 0.99`, `mean_abs_corr <= 0.08`
- **Log:** Append Stage 1 measurements to `docs/JOURNAL.md` (`D-126`) and commit docs.

---

### Ticket `H8` — `M122` Stage 2: Fresh Core Mind (Aligned to `$STAGING` Hub)
- **Execution Order (all reading/writing `$STAGING`):**
  1. `train jepa` (`Core v3` on `MuJoCo`/`LIBERO`/`SimWorld2D` + spatial physics)
  2. `train jepa-geom` (`M59` causal-geometric + `stasis_gate_512d.bpk`)
  3. `train rim` (`rim_specialists_512d.bpk`) + `train policy` (`policy_512d.bpk`) + `train robotics` (`tactile_adapter_512d.bpk`)
  4. `train plausibility` (`ATOMIC 2020` + `Visual Genome` + `WordNet` + `Common Pile`)
  5. `train wernicke` (`MASSIVE` `CC BY 4.0`) + `train discourse-director` (`discourse_director_512d.bpk`)
  6. `train speech-stream` (`SpeechCmd` + `LibriSpeech` + Klatt) + `train router` (`output_router_512d.bpk`)
  7. `train language` modular packs (`en`, `pt`, `es`, `de` → `frame_learner`, `grammar_rules`, `language_learner`, `construction_bank` strictly from permissive corpora).
- **Stage 2 Gate:** `bench dialogue --director` (`yield_F1 >= 75%`, `bg_leaks = 0`), `eval --checkpoints-dir $STAGING --skip-external` `Composite 100.0 / 100.0`, `0` NaN/Inf.
- **Log:** Append Stage 2 measurements to `docs/JOURNAL.md` and commit.

---

### Ticket `H9` — `M122` Stage 3: Fresh Detached Decoders (Closing `M111`, `M115` Python & `M93` License)
- **Execution Order (all aligned to `$STAGING`):**
  1. **`train text-vocoder`** (`Desktop60M`, `B=8`, `p_uncond=0.12` on `childhood_m110` + `cosmopedia_m122` + `common_pile_m122` + `oasst1`/`oasst2`, then `--m111-frame-calibrate`) + `train vocoder-adapters` (`en`/`pt`/`es`/`de`).
     - **Gate:** `val_response_ppl < 150`, `bench dialogue --open-dialogue`: **`all_free_turn_rate >= 80.0%`** (up from `63.89%`), `mean_clause <= 250.0 ms`, `move 100%`, `grounding >= 96%`, `hall = 0`, `mint = 0`, `template_prefix = 0%`.
  2. **`train code-vocoder`** (`Desktop60M`, `B=8`, `p_uncond=0.12` on `permissive_code_m115` + `code_m122` + `stackv2_edu` with Python multi-line rebalancing; `0` Rosetta `GFDL-1.2`).
     - **Gate:** `demo code-synth 12/12 (100%)`, `bench m85 210/210 (100%)`, **`bench m115 Python Pass@1 >= 40.0%`** / overall **`>= 68.0%`**, `bench m116` holds `debug >= 83%`, `design 100%`, `transfer 100%` (`0` unverified skills).
  3. **`train sound-imagination`** (`M93`, strictly on **100% permissive `FSD50K` `CC0`/`CC BY 3.0`**, `0` `ESC-50` clips).
     - **Gate:** `bench m93` `cycle_cos >= 0.80`, `mel_flux_ratio <= 1.0`, `mean_click_ratio <= 1.5`, `0` quarantine leaks in 1,000-epoch soak.
  4. **`train imagination --arm b` → `--arm ref` (`M66`/`M92`) + `train imagination-lora` (`M94`)** on permissive `DOCCI`/`PD12M`/`SimWorld2D`/`MuJoCo`/`CLEVRER` against fresh `$STAGING` vision encoder (no legacy `vision_encoder_512d.bpk` needed — update `M66`/`M92`/`M94`/`M113` benches if any still expect legacy filename!).
     - **Gate:** `bench m94` `flick_l1 <= 0.03`, `bench m113` `low_cycle = 0.0%`, `0` memory leaks.
- **Log:** Append Stage 3 measurements to `docs/JOURNAL.md` and commit.

---

### Ticket `H10` — `M122` Stage 4: Fresh Permissive Seed Mind, Atomic Cutover & Final Audit
- **Execution Order:**
  1. Verify `$STAGING` has **zero** legacy files (`conceptnet_commonsense_en.tsv` and `vision_encoder_512d.bpk` absent).
  2. Atomically promote: `mv data/checkpoints data/backup_pre_m122/checkpoints_replaced && mv data/checkpoints_m122_staging data/checkpoints`.
  3. Rebuild fresh permissive seed session `data/sessions/live` (hydrated strictly from `WordNet 3.0`, `own-pt/openWordnet-PT` `CC BY 4.0`, `ATOMIC 2020` `CC BY 4.0`, `Visual Genome` graphs `CC BY 4.0`, `Common Pile`) + rebuild `permissive_commonsense_en.tsv`.
  4. **Final Verification Battery (ALL must pass):**
     ```bash
     cargo run --offline -p neuroaxis-xtask -- audit-licenses
     cargo clippy --offline --workspace --all-targets -- -D warnings
     cargo nextest run --offline --workspace
     flock -x /tmp/gpu.lock cargo run --release --offline -p neuroaxis-cli -- eval --full --session data/sessions/live --compare data/baselines/pre_m122_eval.json
     flock -x /tmp/gpu.lock cargo run --release --offline -p neuroaxis-cli -- bench dialogue --open-dialogue
     flock -x /tmp/gpu.lock cargo run --release --offline -p neuroaxis-cli -- bench dialogue --soak
     flock -x /tmp/gpu.lock cargo run --release --offline -p neuroaxis-cli -- bench m115
     flock -x /tmp/gpu.lock cargo run --release --offline -p neuroaxis-cli -- bench m116 --deliberative-only
     flock -x /tmp/gpu.lock cargo run --release --offline -p neuroaxis-cli -- bench m91 --split Main --fps 5
     flock -x /tmp/gpu.lock cargo run --release --offline -p neuroaxis-cli -- bench m93
     flock -x /tmp/gpu.lock cargo run --release --offline -p neuroaxis-cli -- bench m94
     flock -x /tmp/gpu.lock cargo run --release --offline -p neuroaxis-cli -- bench m113
     flock -x /tmp/gpu.lock cargo run --release --offline -p neuroaxis-cli -- bench thought
     flock -x /tmp/gpu.lock cargo run --release --offline -p neuroaxis-cli -- bench m117
     ```
  5. Run `50k`-epoch soak (`0` NaN/Inf, `0` rollbacks).
  6. Update [README.md](../README.md), [docs/JOURNAL.md](JOURNAL.md), [docs/DATA_LICENSES.md](DATA_LICENSES.md) (mark every active checkpoint **Permissive** or **Permissive + Disclosed Distillable** with `0` SA/NC/Unclear blockers!), [docs/ARCHITECTURE.md](ARCHITECTURE.md), and [ROADMAP.md](../ROADMAP.md) (`M122` Completed → next step `M76c`).
  7. Commit & push to `origin main`. Leave `data/backup_pre_m122/` for final user sign-off before deleting it.

---

## 3. Orchestrator Tips (Neon Medium + Helium Medium)

- **Keep edits atomic per ticket:** Dispatch one bounded coding sub-task at a time (e.g., `H1` ingest cleanup → verify → commit → `H2` declarative index → verify → commit). Do not batch `H1`–`H5` into one mega-diff.
- **Pre-query `codebase-memory-mcp` in the orchestrator:** Pass exact qualified names, line ranges, and call chains into Helium Medium worker prompts so workers don't waste turns grepping.
- **Never skip the `H6` smoke gate:** If `SpatialTemporalPredictor` + `MuJoCo` contact-synced shards do not beat `spatial_copy_last_max` on `IntPhys 2` in `H6`, diagnose and fix it *before* spending ~1–2 days on `H7`–`H9`.
- **Orphan GPU cleanup before every `rocm-dev` command:**
  ```bash
  pgrep -af 'neuroaxis-cli.*(train|eval|bench)' || true
  pkill -TERM -f 'neuroaxis-cli.*(train|eval|bench)' 2>/dev/null || true
  ```

---

## 4. Hybrid Colab `A100` (`--features cuda`) Offload Guide

Offload only the heavy GPU-bound `M122` runs to Colab `A100` (40/80 GB, native `BF16`, ~3×–5× faster than local Strix Halo `8060S` `ROCm BF16`). Skip `T4` (no native `BF16`) and `L4` (similar memory bandwidth to Strix Halo).

### 4.1 Build Once & Cache Binary on Google Drive
```bash
# Online Cargo build required once on Colab to fetch cubecl-cuda:
cargo build --profile gpu-dev --features cuda -p neuroaxis-cli
cp target/gpu-dev/neuroaxis-cli /content/drive/MyDrive/neuroaxis_bin/neuroaxis-cli-cuda
```

### 4.2 Compact Data-Only Uploads (Never Upload Raw 42 GB WAVs or 12 GB Videos)
| Job | Compact Upload | Size |
|---|---|---:|
| `TextVocoder` (`60M`) | `data/train/{childhood_m110,common_pile_m122,cosmopedia_m122}` | `~1.3 GB` |
| `CodeVocoder` (`60M`) | `data/train/{permissive_code_m115,code_m122,common_pile_m122/stackv2_edu}` | `~450 MB` |
| `VisionDualTower` + `vision-bind` | `data/train/permissive_vision` | `~2.5 GB` |
| `trimodal` (`SpatialTemporalPredictor`) | `data/train/trimodal_shards_m121_v3` | `~1.5 GB` |
| `audio-env` / `sound-imagination` | `data/cache/fsd50k_permissive_mels_40x64.bin` | `338 MB` |

### 4.3 Recommended Hybrid Split & Drop-In Sync
- **Colab `A100`:** `H7` `vision-dual` + `trimodal`, `H9` `text-vocoder` (`60M`) + `code-vocoder` (`60M`) + `imagination`.
- **Local Strix Halo (`$0`):** `H1`–`H6` code/purge/shard builds, `H7` `grounding` + `text-encoder` + `sense-head`, all of `H8` Stage 2 Core Mind, all `eval`/`bench` suites, `H10` cutover + `50k` soak.
- Burn `.bpk` checkpoints trained under `--features cuda` are 100% binary-compatible with local ROCm/Vulkan — copy them straight into `data/checkpoints_m122_staging/`.
