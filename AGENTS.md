# AGENTS.md — Guidelines for AI Agents Working on `noema`

`noema` is an independent, pure-Rust experimental cognitive architecture combining a **continuous Global Workspace loop**, **JEPA latent predictive learning**, **online Hebbian + Modern Hopfield associative memory**, and **modular specialists** — explicitly designed *not* to be a standard next-token LLM.

## Hardware & Build Environment (Minisforum MS-S1 AI Pro — AMD Strix Halo)

- **Host OS:** Immutable Linux (Bazzite / Fedora Kinoite) without system `/opt/rocm`.
- **GPU Compute:** `AMD Radeon 8060S Graphics (RADV STRIX_HALO)` via **Vulkan + `burn` (`wgpu` backend)**.
- **Memory Topology (CRITICAL):** BIOS splits unified memory into **~48 GiB GPU VRAM** and **16 GiB CPU System RAM**.
  - **NEVER remove `[build] jobs = 8` in `.cargo/config.toml`.** Running 32 parallel `rustc` link/codegen jobs on 16 GiB RAM will thrash swap.
  - Keep heavy tensor/matrix storage in `burn` GPU tensors (VRAM), not massive duplicated `Vec<f32>` buffers on CPU heap.

## Architectural Rules

1. **Language-Agnostic Concepts (`ConceptId`):** Concepts inside `noema-memory` and `noema-workspace` MUST remain identified by `ConceptId`, never raw English strings. Surface words in `"en"`, `"pt"`, or any other language live strictly in lexical binding tables mapping `(LanguageTag, surface) -> ConceptId`.
2. **No LLM API Wrappers or Next-Token LM Shortcut:** Never replace the associative loop, JEPA predictor, or specialists with calls to external LLM APIs or an autoregressive token transformer.
3. **Strict Crate Boundaries:**
   - `noema-core`: Pure domain contracts, types (`ConceptId`, `SensoryInput`, `CognitiveAction`, `EpochTelemetry`), and math primitives. No `burn` dependency.
   - `noema-memory`: Dual-tier associative memory (Hebbian semantic graph, Modern Hopfield episodic bank, multilingual lexicon, concept induction). No `burn` dependency.
   - `noema-workspace`: `burn` neural modules (`WorkspaceModel`, JEPA training, `CognitiveEngine`, specialists).
   - `noema-cli` (and future `noema-inspector` / `noema-ingest`): Binaries, GPU probes, datasets, and UI.
4. **Never Panic in Non-Test Code:** Avoid `.unwrap()`, `.expect()`, and `panic!()` outside `#[cfg(test)]`. Propagate structured errors via `thiserror`.
5. **Preserve Continuous Loop Invariants:** Any change to `WorkspaceModel` or `CognitiveEngine` MUST pass:
   - `idle_stream_stability_1000_epochs` (1,000 consecutive `SensoryInput::Idle` ticks remain finite, non-NaN, and bounded in workspace energy),
   - `jepa_predictive_training_decreases_loss`,
   - `zero_shot_location_induction_from_syntax`,
   - `cross_lingual_portuguese_binding`.

## Standard Verification Commands

```bash
cargo test
cargo run -p noema-cli -- doctor
cargo run -p noema-cli -- demo
```
