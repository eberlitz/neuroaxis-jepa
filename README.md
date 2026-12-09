# `noema`

> *νόημα* — conceptual content held in the stream of consciousness, distinct from the surface words used to express it.

`noema` is a pure-Rust cognitive AI prototype built around a **continuous stream-of-consciousness loop**, **dual-tier associative memory** (online Hebbian graph + Modern Hopfield episodic memory), **JEPA latent predictive learning**, and **modular specialists** — evolved directly from [January 2016 design notes](docs/ORIGIN_2016.md) as an architectural alternative to static next-token LLMs.

---

## Architecture Overview

```text
  SensoryInput (Idle | Utterance | VisualPrototype | MultimodalEpisode)
        │
        ▼
  ┌─────────────────────────┐       ┌──────────────────────────────────┐
  │  Modular Specialists    │◄─────►│  noema-memory                    │
  │  - Syntactic Location   │       │  - ConceptId (language-agnostic) │
  │  - Multimodal Grounding │       │  - Multilingual Lexicon (en, pt) │
  └────────────┬────────────┘       │  - Online Hebbian Synapses       │
               │ z_t                │  - Episodic Modern Hopfield Bank │
               ▼                    └────────────────┬─────────────────┘
  ┌──────────────────────────────────────────────────▼─────────────────┐
  │  Global Workspace (noema-workspace / burn wgpu Vulkan GPU)         │
  │  [K latent slots] ──► Gated Update + LayerNorm ──► JEPA Predictor  │
  └────────────┬─────────────────────────────────────┬─────────────────┘
               │ EpochTelemetry (EEG)                │
               ▼                                     ▼
        CognitiveActions                      Next Epoch (t + 1)
```

### Workspace Crates
- **`crates/noema-core`**: Language-agnostic `ConceptId`, `LanguageTag`, `PartOfSpeech`, `SemanticCategory`, `SensoryInput`, `CognitiveAction`, `EpochTelemetry`, and vector primitives.
- **`crates/noema-memory`**: Dual-tier associative memory (`AssociativeMemory`), online Hebbian co-activation, Modern Hopfield retrieval, zero-shot concept induction, and starter English dictionary seeding.
- **`crates/noema-workspace`**: `burn` recurrent multi-slot Global Workspace + JEPA latent predictor (`WorkspaceModel`), GPU/CPU training (`train_jepa_steps`), specialists, and continuous `CognitiveEngine`.
- **`crates/noema-cli`**: `noema doctor` (Strix Halo GPU probe & autodiff check) and `noema demo` (4-act cognitive showcase).

---

## Target Hardware Notes (Minisforum MS-S1 AI Pro — AMD Strix Halo)

- Runs directly on **AMD Radeon 8060S Graphics (`RADV STRIX_HALO`)** via **`burn` + `wgpu` (Vulkan)** — no ROCm installation required on immutable Fedora/Bazzite hosts.
- Takes advantage of the **48 GiB GPU VRAM** partition for tensor operations while `.cargo/config.toml` caps Cargo parallel build jobs (`jobs = 8`) to keep compilation friendly to the **16 GiB CPU RAM** split.

---

## Quickstart

```bash
# Run unit and cognitive invariant tests (CPU Flex backend)
cargo test

# Verify Strix Halo Vulkan GPU compute + autodiff training
cargo run -p noema-cli -- doctor

# Run the 4-act stream-of-consciousness demo on GPU
cargo run -p noema-cli -- demo
```

See [ROADMAP.md](ROADMAP.md) for the full 7-milestone plan designed for iterative development with AI agents.
