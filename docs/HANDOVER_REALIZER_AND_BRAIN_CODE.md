# Handover: Parallel `M126` (`136.5M` Serial `ThoughtIR → Text` Realizer via Colab) → `M134` (Brain-Like Code Eye & Legacy Vocoder Deletion)

> **Generated:** `2026-12-27` (`main` @ `9ff1b63` + uncommitted `D-151` planning docs in `/var/home/eberlitz/projects/neuroaxis`).
> **Concurrent Agent Warning (CRITICAL):** A sibling agent is actively executing the **Unified Non-LLM Visual Mind track (`M133b` `D-152` → `M129i` `D-153` → `M135` `D-154`)** directly inside `/var/home/eberlitz/projects/neuroaxis` and using the local Strix Halo `8060S` GPU.
> - **Reserved for Visual Mind agent:** `D-152`, `D-153`, `D-154`, `/var/home/eberlitz/projects/neuroaxis/target/`, local Strix Halo GPU while `M133b` trains, and files `physics_slots.rs`, `vision_dual_tower.rs`, `visual_micro_kernel.rs`, `object_graph*.rs`, `open_visual_bench.rs`, `concept_program.rs`, `visual_mind.rs`, `engine.rs`, `daemon.rs`, `cli/src/bench.rs`.
> - **Allocated to THIS track:** **`M126` (`D-155`)** and **`M134` (`D-156`)**, running in an **isolated Git Worktree** + **Google Colab GPU (`colab-proxy-mcp`)** for `Qwen3-4B` distillation and `136.5M` training (`0.0 GiB` local GPU contention).

---

## 1. Durable Docs & Baselines to Read First

*(Note: If launched in a fresh T3 Code git worktree branched from `9ff1b63`, read/copy the uncommitted `D-151` planning docs directly from `/var/home/eberlitz/projects/neuroaxis/docs/` and `/var/home/eberlitz/projects/neuroaxis/ROADMAP.md`.)*

1. `/var/home/eberlitz/projects/neuroaxis/docs/PLAN_M126_SERIAL_REALIZER.md` — Authoritative `M126` spec (`ThoughtRealizerPrefixLM`, `58.7M` pilot / `136.5M` primary, `max_seq_len = 2,048`, fresh `16,384` polyglot+code UTF-8 `ByteBpeTokenizer`, `r=8..16` `3.94–7.88 MiB` LoRA language-pack hook, Content-Given Stage-1 pre-training, 50/50 counterfactual twins + 25–35% Jabberwocky nonce slice, `CF-Parity` & `Jabber-Parity` gates).
2. `/var/home/eberlitz/projects/neuroaxis/docs/PLAN_M134_BRAIN_CODE_AND_VOCODER_SUNSET.md` — Authoritative `M134` Stage-B spec (`M134-0..4`: `CodeEditIR`, 3-layer Language-Zero Structural Eye + `CodeGraphTool` sleep distillation, `16`-slot code foveation + `M62`/`M63` compiler-oracle loop, polyglot `CodeEditIR → hunk` SFT + LoRA packs, and full physical deletion of legacy `TextVocoder` & `CodeVocoder` saving `~522.8 MiB`).
3. `/var/home/eberlitz/projects/neuroaxis/docs/JOURNAL.md` (tail `D-151`), `/var/home/eberlitz/projects/neuroaxis/docs/REFERENCES.md` (`R-238`, `R-239`, `R-344`–`R-347`), `/var/home/eberlitz/projects/neuroaxis/docs/EVAL_CHARTER.md` (Pillar 5), and `/var/home/eberlitz/projects/neuroaxis/docs/DATA_LICENSES.md` (`D-066` `Synthetic-distillable` disclosure).
4. Frozen Step-0 baseline JSON: `/var/home/eberlitz/projects/neuroaxis/data/baselines/m126_step0_option2_realizer.json` (`Qwen3-4B-Instruct-2507-GGUF` on 40-case held-out `m126-realizer-v1`: `faithful = 72.5%–75.0%`, `fluent_faithful = 57.5%–65.0%`, `2,560 MiB`, `201.6 ms/sent`).
5. Existing prose `ThoughtIR` v1 contract (already stable & frozen): `crates/neuroaxis-core/src/thought_ir.rs` and `crates/neuroaxis-workspace/src/thought_realizer.rs` (`ThoughtIrRealizer`, `ThoughtRealizerBackend::DedicatedNeuralRealizer`).

---

## 2. Parallel Isolation & Colab Offload Architecture

1. **Worktree & Build Isolation (Mandatory while Visual Mind agent is active):**
   - Never edit files or run `cargo` inside `/var/home/eberlitz/projects/neuroaxis`. Work strictly inside an isolated git worktree with its own `CARGO_TARGET_DIR`.
   - Symlink or read `/var/home/eberlitz/projects/neuroaxis/data` **read-only** (`data/train/`, `data/eval/`, `data/baselines/`, `data/checkpoints/`). Write new artifacts strictly into an isolated staging directory `data/checkpoints_m126_realizer/` (`thought_realizer_bpe.json`, `thought_realizer_136m.bpk`, `thought_realizer_136m.meta.json`, `ATTRIBUTION.json`).
   - Before running any host `cargo` compile/test in the worktree, check `pgrep -af 'cargo|rustc'`; wait if another `cargo` compile is actively running, and cap host builds with:
     ```bash
     systemd-run --user --scope -p MemoryHigh=8G -p MemoryMax=10G -p MemorySwapMax=2G -- env CARGO_BUILD_JOBS=4 <cmd>
     ```
2. **Zero-Conflict File Footprint During `M126-1..4`:**
   - Implement inside brand-new modules (`crates/neuroaxis-grounding/src/prefix_realizer.rs`, `crates/neuroaxis-xtask/src/realizer_data.rs`, `crates/neuroaxis-workspace/src/realizer_train.rs`, `crates/neuroaxis-workspace/src/dedicated_realizer.rs`) plus minimal module exports, postponing shared `cli/src/bench.rs` / `daemon.rs` merges until rebasing cleanly onto `main` after `M135` lands.
3. **Colab GPU Offload (`colab-proxy-mcp`, `0.0 GiB` Local VRAM):**
   - Connect to Google Colab (`A100` preferred, `L4` acceptable) via `colab-proxy-mcp` (`open_colab_browser_connection`).
   - Run **both** heavy GPU workloads on Colab:
     1. **Dataset Distillation (`M126-2`, `>= 80k` verified EN/PT/ES/DE pairs):** Export synthesized `ThoughtIR` trees (including **50/50 counterfactual entity/polarity twins** and **25–35% Jabberwocky phonotactic nonce concepts**), batch-realize on Colab GPU with `Qwen3-4B-Instruct-2507` (`Apache-2.0`, per-act prompts with zero `"Yes/No"` bleed on declarative acts), enforce `100%` `verify_realization_faithfulness` + `0` gibberish + `0` prior overrides + exact & 13-gram dedup against `m126-realizer-v1` and `dialogue_open_suite.json`, and write `ATTRIBUTION.json`.
     2. **`Primary136M` Training (`M126-3`, `136,474,368` params, `d=768, L=18, H=12, KV=4, d_ff=2304, V=16384`):**
        - **Stage 1 (Content-Given Delexicalized Prefix Pre-Training, `R-347`):** Permissive prose + code corpora (`childhood_m110`, `common_pile_m122`, disclosed `cosmopedia_m122`, `oasst1`) formatted as `<bos> <ir> (:lang "..." :lemmas (...)) </ir> <out> target <eos>` (loss masked strictly to `<out> ... <eos>`, stronger dropout `0.05–0.10` / weight decay on SwiGLU MLP than `Q/K/V/O` so world-fact memorization gets `0.0` bits reward).
        - **Stage 2 (Supervised `ThoughtIR → Prose` SFT):** Train on the `>= 80k` filtered EN/PT/ES/DE + counterfactual + Jabberwocky pairs (`seq = 512`, 1D-RoPE ready up to `seq = 2,048`).
        - Export canonical `FP32` weights + `.meta.json` that load deterministically into pure-Rust `Burn` `ThoughtRealizerPrefixLM` (`max_abs < 1e-4` logits parity verified between Colab trainer and Rust `Burn` forward + KV-cache decode + `Q8_0` CPU fallback).

---

## 3. Required `M126` (`D-155`) Completion Gates Before Promoting & Advancing to `M134` (`D-156`)

1. **Architecture & Parity Unit Tests (`M126-1`):**
   - Exact param counts: `Pilot65M = 58,737,152`, `Primary136M = 136,474,368`, optional `r=16` LoRA = `4,128,768` (`r=8` = `2,064,384`).
   - Fresh `thought_realizer_bpe.json` (`V = 16,384`): `0` `<unk>` across UTF-8 scripts and polyglot code indentation/operators.
   - `seq = 2,048` GQA KV-cache greedy decode matches full Prefix-LM forward (`max_abs < 1e-4`); `Q8_0` CPU cosine `>= 0.995`; attaching/detaching a language LoRA leaves Tier-1 trunk logits bit-identical.
2. **Held-Out `bench realizer` Promotion Gates (`M126-5`, vs `m126_step0_option2_realizer.json`):**
   - **Faithfulness:** **`>= 90.0%`** (and `>= 95%` relative to Option 2).
   - **Fluent & Faithful:** **`>= 85.0%`** (fixing Option 2's `compare` second-entity drops and PT/ES/DE negative copula bugs).
   - **Zero Hallucination / Hygiene:** `polarity_inversions == 0`, `gibberish_token_total == 0`, `degenerate_count == 0`, `empty_count == 0`, `zero_memory_writes_verified == true`, `ToM prose compression >= 50%`.
   - **Pure Language-Traits Proof (`R-239`, `R-347`):**
     - **`CF-Parity`:** Counterfactual/inverted world facts within **`<= 2.0 pp`** of true facts (`0` world-prior overrides).
     - **`Jabber-Parity`:** **`100%` exact nonce noun/verb preservation** + grammatical EN/PT/ES/DE framing on unseen phonotactic nonces.
   - **Efficiency (Strix Halo):** **`<= 600 MiB`** resident (`~290 MiB` GPU `F16`/`BF16` or `~170 MiB` CPU `Q8_0`), **`< 150 ms`/sentence**.
   - **Raw Sample Audit:** Print and inspect all 40 held-out EN/PT/ES/DE samples + counterfactual + Jabberwocky samples alongside aggregate metrics.
3. **Clean Rebase & Stage-B Handoff (`M134`, `D-156`):**
   - Once the sibling Visual Mind agent finishes `M135` on `main`, rebase cleanly onto `main`, pass the full workspace verification floor (`clippy -D warnings`, `nextest`, `audit-licenses 0`, `eval --session data/sessions/live Composite 100.0/100.0`), commit `M126` (`D-155`), and proceed into **`M134-0..4` (`D-156`)** in `docs/PLAN_M134_BRAIN_CODE_AND_VOCODER_SUNSET.md` (ending with full deletion of legacy `TextVocoder` & `CodeVocoder`, `~522.8 MiB` reclaimed).
