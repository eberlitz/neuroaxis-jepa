# AGENTS.md — Guidelines for AI Agents Working on `noema`

`noema` is an independent, pure-Rust experimental cognitive architecture combining a **continuous Global Workspace loop**, **JEPA latent predictive learning**, **online Hebbian + Modern Hopfield associative memory**, and **modular specialists** — explicitly designed *not* to be a standard next-token LLM.

## Hardware & Build Environment (Minisforum MS-S1 AI Pro — AMD Strix Halo)

- **Host OS:** Immutable Linux (Bazzite / Fedora Kinoite) without system `/opt/rocm`.
- **GPU Compute:** `AMD Radeon 8060S Graphics (RADV STRIX_HALO)` via **Vulkan + `burn` (`wgpu` backend)**.
- **Memory Topology (CRITICAL):** BIOS UMA splits unified memory into **32 GiB dedicated GPU VRAM** (+ **15.5 GiB GTT**) and **30 GiB CPU System RAM** (with zram swap inside RAM).
  - **NEVER remove `[build] jobs = 4` in `.cargo/config.toml`.** Running unconstrained parallel `rustc` link/codegen jobs across 32 hardware threads can starve CPU RAM and freeze the desktop.
  - **NEVER enable `[profile.dev.package."*"] opt-level = 2`** globally (only optimize targeted hot CPU math crates such as `gemm`, `gemm-common`, `gemm-f32`, and `burn-flex` while keeping `debug = 0` on dependencies).
  - **MANDATORY cgroup v2 Memory Wall:** Always run Cargo builds, tests, and heavy training jobs inside a user systemd scope capped at 18 GiB so the kernel terminates only the build if memory spikes, keeping KDE Plasma responsive:
    ```bash
    systemd-run --user --scope -p MemoryHigh=14G -p MemoryMax=18G -p CPUWeight=50 nice -n 10 cargo <args>
    ```
  - Keep heavy tensor/matrix storage in `burn` GPU tensors (VRAM), not massive duplicated `Vec<f32>` buffers on CPU heap.

## Architectural Rules

1. **Language-Agnostic Concepts (`ConceptId`):** Concepts inside `noema-memory` and `noema-workspace` MUST remain identified by `ConceptId`, never raw English strings. Surface words in `"en"`, `"pt"`, or any other language live strictly in lexical binding tables mapping `(LanguageTag, surface) -> ConceptId`.
2. **No LLM API Wrappers or Next-Token LM Shortcut:** Never replace the associative loop, JEPA predictor, or specialists with calls to external LLM APIs or an autoregressive token transformer.
3. **Strict Crate Boundaries:**
   - `noema-core`: Pure domain contracts, types (`ConceptId`, `ModalityId`, `SensoryFrame` w/ optional `raw_features`, `ThoughtState`, `SpeechOutput`, `MotorActionKind`, `MotorCommand`, `EegPacket`/`EegGraphSnapshot`, `CategoryId`, `SpecialistId`, `EmergentCategory`, `SensoryInput` incl. `PerceptualFrame`/`MultiFrame`, `CognitiveAction` incl. `AskQuestion`, `ConsolidatePerceptualAdapter`, `EpochTelemetry`), and math primitives. No `burn` or `image` dependency.
   - `noema-memory`: Dual-tier associative memory (`canonical_labels`, `modality_prototypes`, `update_perceptual_embedding`, `modality_prototypes_for`, `merged_into`, `IdentityEvidence`, nameless perceptual induction, `unify_concepts_in_sleep`, Hebbian semantic graph, typed `ConceptRelation` store w/ `hypernym_chain`/`incoming_relations_for`, `SavedFrameContext` buffer, emergent category sleep discovery, Modern Hopfield episodic bank w/ `modalities`, multilingual lexicon, provisional/emergent concept induction, CBOR v4 `f32_le_bytes` + v3/v2/v1 snapshots). No `burn` or `image` dependency.
   - `noema-ingest`: Streaming WordNet 3.0 & CIFAR-100 acquisition, parsing, and sense alignment. No `burn` or `image` dependency.
   - `noema-grounding`: Shared `256d` `VisionBackbone`, `DefinitionProjector`, InfoNCE training, evaluation, canonical headword-priority `AssociativeMemory` hydration (`DEFAULT_INTERACTIVE_CONCEPTS = 30_000`), and fingerprinted disk cache (`load_or_hydrate_cached_memory`).
   - `noema-workspace`: `burn` neural modules (multi-timescale `WorkspaceModel`, VICReg + Truncated BPTT `world_model`, symmetric per-modality `InputPipeline` front-ends in `input_pipeline.rs`, real HD `.png`/`.jpg`/video, `.wav`/Mel, & telemetry front-ends in `perceptual.rs`, residual `ModalAdapterModule` + zero-stall `HostAdapterCache` in `perceptual_adapter.rs`, decoupled `OutputPipeline`s in `output_pipeline.rs`, endless background `CognitiveRuntime`/`RuntimeHandle` in `runtime.rs`, neural Broca `SpeechDecoderModule`/`HostSpeechDecoderCache` + curiosity questions in `speech_decoder.rs`, grounded EN/PT Q&A in `qa.rs`, 4 competitive Top-2 `RimSpecialistBank` cells in `rim.rs` wrapped in `DynamicRimPool` in `neurogenesis.rs`, Active Inference `ActiveInferencePolicy` in `policy.rs`, lifelong & perceptual sleep mixed-replay plasticity in `plasticity.rs`, compositional EN/PT generator in `generator.rs`, GPU `VramMemoryIndex` w/ in-place `sync_modified_rows`, dynamic `4+K` self-supervised `SyntacticFrameLearner` in `frame_learner.rs`, progressive Portuguese L2 curriculum in `curriculum_pt.rs`, CBOR+JSON+`.bpk` session persistence in `session.rs`, `CognitiveEngine` w/ `teach_identity`, `UnifyConcepts`, `AskQuestion` curiosity, Q&A interception, dynamic RIM routing, `context_state`-primed recall & `Idle` sleep consolidation, EN/PT definitional `"X is a Y"` extractor and provisional/4-category/emergent zero-shot specialists).
   - `noema-cli` & `noema-inspector`: Binaries, GPU probes, grounding/JEPA/RIM/PT/policy/`train-speech` trainers, `speech-demo`, `perceptual-demo`, `stream-demo`, `modality-demo`, `neurogenesis-demo`, `plasticity-demo`, interactive `chat` REPL (cached `30k` concepts + `/see-file`, `/hear-file`, `/telemetry`, `/sense`, `/unify`, `/inspect`, `/good`, `/bad`, `/prefer`), `bench-vram`, and `egui` + `wgpu` live EEG UI decoupled via `CognitiveRuntime` + `EegOutputSubscriber` (cached `30k` concepts, Broca speech + `AskQuestion` telemetry, `Play/Pause`/`Hz`, live `Language` & `MotorCommand` readouts, `[DYN]` pool panel, `Nameless` badges, file/telemetry controls & identity linking).
4. **Never Panic in Non-Test Code:** Avoid `.unwrap()`, `.expect()`, and `panic!()` outside `#[cfg(test)]`. Propagate structured errors via `thiserror`.
5. **Preserve Continuous Loop Invariants:** Any change to `WorkspaceModel` or `CognitiveEngine` MUST pass:
   - `idle_stream_stability_1000_epochs` (1,000 consecutive `SensoryInput::Idle` ticks remain finite, non-NaN, and bounded in workspace energy),
   - `jepa_predictive_training_decreases_loss`,
   - `zero_shot_location_induction_from_syntax`,
   - `cross_lingual_portuguese_binding`.
6. **Keep Living Architecture Docs Current:** Every completed milestone or significant architectural, algorithmic, or hardware/build decision MUST update [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) (System Design, ADR Log, Benchmarks, Known Quirks, and Changelog) in the same commit.
7. **Per-Modality Pipelines, Non-Verbal Concepts & Sleep Unification (Phase 2 Principle):** Treat grammar/lexicon seeding solely as a training accelerator, never a hard requirement for cognition. Keep modality front-ends (`Text`, `Vision`, `Video`, `Audio`, `Motor`, `Sensor`) structured as symmetric per-modality `InputPipeline` modules, allow unfamiliar non-verbal stimuli to mint **nameless `ConceptId`s** (merging duplicates only via offline sleep unification after cross-modal evidence), and route external behavior through decoupled per-modality `OutputPipeline`s fed by the continuous internal loop and gated by `ActiveInferencePolicy`.
8. **MVP-First & Preserve Trained Checkpoints:** Ship working incremental MVPs on top of the `256d` stack and extend via additive wrappers, `modality -> 256d` adapters, and backwards-compatible CBOR/JSON schemas rather than invalidating or retraining the 5 core `.bpk`/`.json` checkpoints from scratch unless explicitly required by a deliberate core tensor layout change.

## Standard Verification Commands

```bash
systemd-run --user --scope -p MemoryHigh=14G -p MemoryMax=18G -p CPUWeight=50 nice -n 10 cargo test
systemd-run --user --scope -p MemoryHigh=14G -p MemoryMax=18G -p CPUWeight=50 nice -n 10 cargo run -p noema-cli -- doctor
systemd-run --user --scope -p MemoryHigh=14G -p MemoryMax=18G -p CPUWeight=50 nice -n 10 cargo run -p noema-cli -- demo
systemd-run --user --scope -p MemoryHigh=14G -p MemoryMax=18G -p CPUWeight=50 nice -n 10 cargo run --release -p noema-cli -- train-grounding --epochs 12 --concepts 4000
systemd-run --user --scope -p MemoryHigh=14G -p MemoryMax=18G -p CPUWeight=50 nice -n 10 cargo run --release -p noema-cli -- train-jepa --epochs 18 --concepts 4000
systemd-run --user --scope -p MemoryHigh=14G -p MemoryMax=18G -p CPUWeight=50 nice -n 10 cargo run --release -p noema-cli -- train-rim --epochs 20 --concepts 4000
systemd-run --user --scope -p MemoryHigh=14G -p MemoryMax=18G -p CPUWeight=50 nice -n 10 cargo run --release -p noema-cli -- train-pt --concepts 4000
systemd-run --user --scope -p MemoryHigh=14G -p MemoryMax=18G -p CPUWeight=50 nice -n 10 cargo run --release -p noema-cli -- train-policy --epochs 25 --concepts 4000
systemd-run --user --scope -p MemoryHigh=14G -p MemoryMax=18G -p CPUWeight=50 nice -n 10 cargo run --release -p noema-cli -- train-speech --epochs 35 --concepts 4000
systemd-run --user --scope -p MemoryHigh=14G -p MemoryMax=18G -p CPUWeight=50 nice -n 10 cargo run --release -p noema-cli -- grounded-demo
systemd-run --user --scope -p MemoryHigh=14G -p MemoryMax=18G -p CPUWeight=50 nice -n 10 cargo run --release -p noema-inspector -- --smoke-test
systemd-run --user --scope -p MemoryHigh=14G -p MemoryMax=18G -p CPUWeight=50 nice -n 10 cargo run --release -p noema-cli -- neurogenesis-demo
systemd-run --user --scope -p MemoryHigh=14G -p MemoryMax=18G -p CPUWeight=50 nice -n 10 cargo run --release -p noema-cli -- plasticity-demo
systemd-run --user --scope -p MemoryHigh=14G -p MemoryMax=18G -p CPUWeight=50 nice -n 10 cargo run --release -p noema-cli -- modality-demo
systemd-run --user --scope -p MemoryHigh=14G -p MemoryMax=18G -p CPUWeight=50 nice -n 10 cargo run --release -p noema-cli -- stream-demo
systemd-run --user --scope -p MemoryHigh=14G -p MemoryMax=18G -p CPUWeight=50 nice -n 10 cargo run --release -p noema-cli -- perceptual-demo
systemd-run --user --scope -p MemoryHigh=14G -p MemoryMax=18G -p CPUWeight=50 nice -n 10 cargo run --release -p noema-cli -- speech-demo
systemd-run --user --scope -p MemoryHigh=14G -p MemoryMax=18G -p CPUWeight=50 nice -n 10 cargo run --release -p noema-cli -- body-demo
systemd-run --user --scope -p MemoryHigh=14G -p MemoryMax=18G -p CPUWeight=50 nice -n 10 cargo run --release -p noema-cli -- body-bridge --bind 127.0.0.1:0 --remote 127.0.0.1:9459 --max-ticks 2 --concepts 4000
systemd-run --user --scope -p MemoryHigh=14G -p MemoryMax=18G -p CPUWeight=50 nice -n 10 cargo run --release -p noema-cli -- bench-vram --concepts 100000 --epochs 100
```
