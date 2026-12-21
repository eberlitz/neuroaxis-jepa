# AGENTS.md — AI Agent Guide for `neuroaxis`

`neuroaxis` is a pure-Rust experimental cognitive architecture built around a continuous Global Workspace loop, JEPA latent predictive learning (`512d` hub), dual-tier associative memory (Hebbian + Modern Hopfield), causally isolated Affect, and a two-plane System 1 / System 2 split — explicitly **not** a next-token LLM.

## Start Here (Durable Pointers)

- [`docs/JOURNAL.md`](docs/JOURNAL.md) — **Append-only** engineering & research log: dated A/B measurements, decisions (`D-xxx`), and verified paper registry (`R-xxx`, including counterpoints).
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Living system design, ADRs, benchmarks, and known quirks.
- [`ROADMAP.md`](ROADMAP.md) — Milestone contracts and active next tracks.
- **Data & Scripts:** `data/sessions/live/` (persistent live mind), `data/checkpoints/` (pre-trained `512d` `.bpk` weights), `scripts/` (dataset & eval benchmark downloaders).
- **CLI Discovery:** Run `neuroaxis-cli --help` (or inspect `crates/neuroaxis-cli/src/main.rs`) for all trainers, demos, `eval`, `daemon`, `ui`, `chat`, and `mcp` subcommands.

## Hardware & Build Guardrails (AMD Strix Halo)

- **Host & GPU:** Immutable Linux (Bazzite / Fedora Kinoite, no `/opt/rocm`); `AMD Radeon 8060S (RADV STRIX_HALO)` via Vulkan + `burn` (`wgpu` backend; CPU tests use `flex`).
- **Unified Memory Topology (CRITICAL):** **32 GiB VRAM** (+ 15.5 GiB GTT) and **30 GiB CPU RAM** (zram swap).
  - **Keep `[build] jobs = 4`** in `.cargo/config.toml`; **never** enable global `[profile.dev.package."*"] opt-level = 2` (only targeted hot CPU math crates in `Cargo.toml`, with `debug = 0` on deps).
  - **Mandatory cgroup v2 Memory Wall:** Run every `cargo` build/test/binary inside a capped user scope, always pass `--offline` (no unapproved new deps), use `--test-threads=1` for tests, and **never run concurrent Cargo builds**:
    ```bash
    scargo() {
      systemd-run --user --scope -p MemoryHigh=14G -p MemoryMax=18G -p CPUWeight=50 nice -n 10 cargo "$@"
    }
    ```
  - Store heavy tensors/matrices in `burn` GPU VRAM rather than duplicating large `Vec<f32>` buffers on CPU heap.
- **`rocm-dev` GPU Jobs & Orphan Cleanup (`PidMode: host`):** `distrobox enter rocm-dev` shares the host PID namespace, so cancelling an agent command can leave the inner `neuroaxis-cli` process alive hogging 100% GPU. Before launching any `rocm-dev` GPU training/eval job (and immediately after any cancelled/timed-out run), check and terminate any stray job from the host:
  ```bash
  pgrep -af 'neuroaxis-cli.*(train|eval|bench)' || true
  pkill -TERM -f 'neuroaxis-cli.*(train|eval|bench)' 2>/dev/null || true
  # if still alive after 2s: pkill -KILL -f 'neuroaxis-cli.*(train|eval|bench)' 2>/dev/null || true
  ```
  Wrap long `rocm-dev` jobs with `timeout --signal=TERM --kill-after=15 <max_secs>`, redirect verbose epoch/step logs to `/tmp/<job>.log` (echoing only the final summary / `tail -n 30` to keep context compact), and run with a generous `NotificationTimeoutSeconds` (e.g. `1800`–`3600`) and zero polling so the agent wakes once on completion.

## Workspace Boundaries

- `neuroaxis-core`: Pure domain contracts (`ConceptId`, `DEFAULT_CONCEPT_DIM = 512`, modalities, actions, telemetry, causally isolated affect, math). **No `burn` or `image`.**
- `neuroaxis-memory`: Dual-tier associative memory (Hebbian semantic graph, typed relations, Modern Hopfield episodic bank, multilingual lexicon, WAL + CBOR persistence). **No `burn` or `image`.**
- `neuroaxis-ingest`: Streaming corpus & multimodal curriculum readers with held-out eval split isolation. **No `burn` or `image`.**
- `neuroaxis-grounding`: Shared `512d` contrastive grounding (`burn`) and cached memory hydration.
- `neuroaxis-workspace`: Neural Global Workspace / JEPA world model, System 2 engine, read-only CPU System 1 runtime, swappable encoders/decoders, reasoning/Q&A, daemon, IPC/MCP/zero-GPU Web cockpit, and eval harness.
- `neuroaxis-cli` & `neuroaxis-inspector`: CLI entrypoints and native `egui` + `wgpu` live inspector.

## Architectural & Research Invariants

1. **Language-Agnostic Concepts & Zero Hardcoded Vocabularies:** Internal cognition uses `ConceptId`, never raw strings; surface forms live in lexical binding tables. Grammar/lexicon seeding is only a bootstrap accelerator — new languages, categories, and roles must be learnable online without dataset- or language-specific hardcoding.
2. **No LLM / Next-Token Shortcut:** Never replace the associative loop, JEPA predictor, or specialists with external LLM APIs or an autoregressive LM. (External local LLMs may only be evaluated as decoupled downstream/bridge harnesses.)
3. **Two-Plane System 1 / System 2 Split:** System 2 owns all deliberation and online learning (GPU). System 1 runs structurally **read-only** compiled skills on CPU (zero online weight mutation) and signals System 2 via NMIs on pain, overload, surprise, or safety triggers.
4. **Causally Isolated Affect:** Pain/joy homeostasis lives in `neuroaxis-core` with private internal state so policies cannot reward-hack it; sustained excess joy must invert into allostatic overload pain. Affect may broadcast **one-way** into learning meta-parameters (plasticity, replay count, exploration temperature, planner horizon; `M81`, `D-065`), but policies, specialists and planners must never read those meta-parameters or affect internals (enforced by tests).
5. **Swappable Lossy Encoders & Detached Detail:** Modalities project into the shared `512d` hub through swappable encoders/adapters without retraining core weights; fine-grained detail (visual/audio focus & acoustic detail banks) stays detached from JEPA's autodiff graph.
6. **Non-Verbal Induction & Pre-Release Policy (No Retrocompatibility):** Unfamiliar non-verbal stimuli mint nameless `ConceptId`s (merged only via sleep unification). Nothing is released yet — do **not** keep legacy defaults, deprecated flags, or compatibility shims; always default to the best-performing option. Only preserve existing `data/checkpoints/` (`512d` `.bpk`) and `data/sessions/live/` to avoid unnecessary retraining unless explicitly asked to migrate/reset them.
7. **Strict Eval Hygiene:** Never ingest held-out eval splits (`COCO` test split, `ESC-50` Fold 5, unseen `SugarCrepe`) into online curricula. Stateful benchmarks must snapshot and roll back engine state in memory so eval never contaminates subsequent suites or persisted sessions.
8. **No Panics in Production:** Avoid `.unwrap()`, `.expect()`, and `panic!()` outside `#[cfg(test)]`; propagate structured errors via `thiserror`.
9. **Paper-Backed Research & Living Docs:** Ground design choices in verified peer-reviewed papers (logging both supporting and counterpoint papers in `docs/JOURNAL.md`) and measure against explicit baselines. Always keep the latest evaluation results updated in `README.md` before committing, and update `docs/JOURNAL.md`, `docs/ARCHITECTURE.md`, and `ROADMAP.md` on completed milestones; do **not** churn `AGENTS.md` on routine milestones (editing it invalidates prompt prefix caching).

## Standard Verification Shortcuts

```bash
scargo() {
  systemd-run --user --scope -p MemoryHigh=14G -p MemoryMax=18G -p CPUWeight=50 nice -n 10 cargo "$@"
}

# Required before finishing code changes
scargo clippy --offline --workspace --all-targets -- -D warnings
scargo test --offline --workspace -- --test-threads=1

# Full leak-free benchmark suite on the live mind (add --compare <baseline.json> for A/B deltas)
scargo run --release --offline -p neuroaxis-cli -- eval --session data/sessions/live

# Common diagnostics & live entrypoints (see `neuroaxis-cli --help` for full list)
scargo run --offline -p neuroaxis-cli -- doctor
scargo run --release --offline -p neuroaxis-cli -- curriculum-demo --items-per-source 10
scargo run --release --offline -p neuroaxis-cli -- ui          # zero-GPU web cockpit
scargo run --release --offline -p neuroaxis-inspector -- --smoke-test
```

Changes to the neural workspace or cognitive engine must continue passing the 4 end-to-end invariant tests in `cargo test`: `idle_stream_stability_1000_epochs`, `jepa_predictive_training_decreases_loss`, `zero_shot_location_induction_from_syntax`, and `cross_lingual_portuguese_binding`.
