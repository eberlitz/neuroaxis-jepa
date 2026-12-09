# `noema`

> *νόημα* — conceptual content held in the stream of consciousness, distinct from the surface words used to express it.

`noema` is a pure-Rust cognitive AI prototype built around a **continuous stream-of-consciousness loop**, **dual-tier associative memory** (online Hebbian graph + Modern Hopfield episodic memory), **JEPA latent predictive learning**, and **modular specialists** — evolved directly from [January 2016 design notes](docs/ORIGIN_2016.md) as an architectural alternative to static next-token LLMs.

---

## Architecture Overview

```text
  SensoryInput (Idle | Utterance | VisualPrototype | MultimodalEpisode | PerceptualFrame | MultiFrame)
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
- **`crates/noema-core`**: Language-agnostic `ConceptId`, `ModalityId`, `SensoryFrame` (w/ optional `raw_features`), `ThoughtState`, `SpeechOutput`, `MotorActionKind`, `MotorCommand`, `EegPacket`/`EegGraphSnapshot`, `CategoryId`, `SpecialistId`, `EmergentCategory`, `SpecialistKind`, `PolicyActionKind`, `LanguageTag`, `PartOfSpeech`, `SemanticCategory`, `SemanticRelationKind`, `ConceptNode` (`provisional`, `emergent_category`, `origin_modality`, `nameless`), `SensoryInput` (incl. `PerceptualFrame`, `MultiFrame`), `CognitiveAction` (incl. `AskQuestion`, `StoreEpisode`, `InducePerceptualConcept`, `UnifyConcepts`, `LearnRelation`, `MaterializeCategory`, `SpawnSpecialist`, `PruneSpecialist`, `ConsolidateNeuralWeights`, `ConsolidatePerceptualAdapter`), `EpochTelemetry` (w/ `slot_energies`, `policy_probs`, `free_energy`, `active_dynamic_specialists`), UTF-8 tokenization, English + Portuguese morphology fallback, and vector primitives.
- **`crates/noema-memory`**: Dual-tier associative memory (`AssociativeMemory`) with canonical display headwords (`canonical_labels`), per-modality prototype storage (`modality_prototypes`, `update_perceptual_embedding`), canonical alias merging (`merged_into`), `IdentityEvidence`, nameless perceptual induction (`match_or_induce_perceptual_concept`), sleep concept unification (`unify_concepts_in_sleep`), typed `ConceptRelation` graph w/ cycle-safe `hypernym_chain`/`incoming_relations_for`, `SavedFrameContext` buffer, emergent category discovery (`discover_emergent_categories`), online Hebbian co-activation, Modern Hopfield retrieval (`EpisodicTrace` w/ `modalities`), irregular inflection resolution, provisional/emergent concept induction, definitional `"X is a Y"` vector pull + dirty-row tracking, `lemmas_for_pos_category`, binary-packed CBOR v4 (`f32_le_bytes`) + v3/v2/v1 backwards-compatible snapshots (`save_cbor`/`load_cbor`), online translation helpers (`bind_translation_online`, `top_neighbors`), and starter English dictionary seeding.
- **`crates/noema-ingest`**: Streaming acquisition & parsing of Princeton WordNet 3.0 (`117,659` synsets + irregular exceptions) and CIFAR-100 (`60,000` RGB images) with deterministic 100-class WordNet sense alignment.
- **`crates/noema-grounding`**: Shared `256d` `VisionBackbone` + `DefinitionProjector` trained via dual InfoNCE contrastive learning in `burn`, checkpointing (`.bpk`), held-out evaluation, canonical headword-priority `AssociativeMemory(256)` hydration (`DEFAULT_INTERACTIVE_CONCEPTS = 30_000`), and fingerprinted disk caching (`load_or_hydrate_cached_memory`).
- **`crates/noema-workspace`**: `burn` multi-timescale Global Workspace + JEPA latent predictor (`WorkspaceModel`), pre-norm VICReg & Truncated BPTT training (`train_jepa_bptt`), symmetric per-modality `InputPipeline` front-ends (`input_pipeline.rs`), real perceptual encoders (`perceptual.rs`: `VisionFileOrFramePipeline`, `AudioSpectrogramPipeline`, `SensorTelemetryPipeline`), residual `ModalAdapterModule` + zero-stall `HostAdapterCache` (`perceptual_adapter.rs`), decoupled `OutputPipeline`s (`output_pipeline.rs`: `LanguageOutputPipeline`, `MotorActuatorOutputPipeline`, `EegOutputSubscriber`), endless background `CognitiveRuntime` (`runtime.rs`), neural "Broca" speech decoder (`speech_decoder.rs`: `SpeechDecoderModule` + zero-stall `HostSpeechDecoderCache` + curiosity questions), grounded EN/PT relational & episodic Q&A (`qa.rs`), closed-loop 2.5D embodied arena + zero-prior visuomotor forward model + Active Inference $G(\pi)$ motor controller (`embodied.rs`), non-blocking UDP/JSON sensorimotor hardware bridge (`hardware_bridge.rs`), 4 competitive RIM cells (`RimSpecialistBank`) wrapped in `DynamicRimPool` (`4+K` dynamic sleep neurogenesis & homeostasis in `neurogenesis.rs`), Active Inference Actor-Critic policy head (`policy.rs`), lifelong & perceptual sleep mixed-replay neural plasticity (`plasticity.rs`), EN/PT compositional response generator (`generator.rs`), GPU `VramMemoryIndex` w/ in-place `sync_modified_rows`, dynamic `4+K` self-supervised `SyntacticFrameLearner` (`frame_learner.rs`), progressive Portuguese L2 curriculum (`curriculum_pt.rs`), CBOR+JSON+`.bpk` session persistence (`session.rs`), EN/PT definitional `IsA` + provisional/emergent induction specialists (`specialists.rs`), and continuous `CognitiveEngine` w/ curiosity & Q&A interception.
- **`crates/noema-cli`**: `noema doctor`, `noema demo`, `noema train-grounding`, `noema train-jepa`, `noema train-rim`, `noema train-pt`, `noema train-policy`, `noema train-speech`, `noema body-demo`, `noema body-bridge`, `noema speech-demo`, `noema perceptual-demo`, `noema stream-demo`, `noema modality-demo`, `noema neurogenesis-demo`, `noema plasticity-demo`, `noema chat` (cached `30k` concepts + `--concepts` + `/lang`, `/see`, `/see-file`, `/hear-file`, `/telemetry`, `/sense`, `/unify`, `/teach`, `/inspect`, `/good`, `/bad`, `/prefer`, `/sleep`, `/stats`, `/save`), `noema grounded-demo`, and `noema bench-vram`.
- **`crates/noema-inspector`**: Live `egui` + `wgpu` visual EEG & Embodied Inspector decoupled onto `CognitiveRuntime` + `EegOutputSubscriber` (cached `30k` concepts, Broca speech decoder + `AskQuestion` telemetry): `Play/Pause` + `2/5/10/20 Hz` stream controls, `"EEG Hebbian Graph"` | `"2D Embodied Body"` center tabs (interactive `12x12` raycast arena w/ 8 lidar beams, FOV cone, clickable goal objects, `3x` `64x48` egocentric camera preview, and Active Inference $G(\pi)$ breakdown), real-time Workspace slot energies, RIM Top-2 + `[DYN]` pool & Active Inference gauges w/ live feedback controls (`Good`/`Bad`/`Focus`/`Store`/`Respond`) and sleep plasticity status, live `Language` & `MotorCommand` Output Pipeline readouts, 80-epoch sparklines, interactive `EegGraphSnapshot` + `is-a` Hypernym graph (distinct `SpatialRelation`, Provisional, `Nameless`, & `Emergent` styling + hover tooltips), multimodal, audio/sensor band & `.png`/`.jpg`/`.wav`/`.csv`/telemetry controls, identity linker (`Unify <-> Sleep`), online translation binder, and CBOR+JSON+`.bpk` session persistence.

---

## Target Hardware Notes (Minisforum MS-S1 AI Pro — AMD Strix Halo)

- Runs directly on **AMD Radeon 8060S Graphics (`RADV STRIX_HALO`)** via **`burn` + `wgpu` (Vulkan)** — no ROCm installation required on immutable Fedora/Bazzite hosts.
- Configured for the **32 GiB dedicated GPU VRAM** (+ **15.5 GiB GTT**) / **30 GiB CPU RAM** UMA split: `.cargo/config.toml` caps parallel Cargo build jobs (`jobs = 4`), `Cargo.toml` disables debuginfo on dependencies (`debug = 0`) while optimizing only targeted math crates (`gemm`, `gemm-common`, `gemm-f32`, `burn-flex`), and builds should be wrapped in a cgroup v2 `systemd-run` memory cap (`MemoryHigh=14G`, `MemoryMax=18G`) so the desktop always stays responsive.

---

## Quickstart

```bash
# Optional shell helper for memory-capped Cargo builds/runs
alias scargo='systemd-run --user --scope -p MemoryHigh=14G -p MemoryMax=18G -p CPUWeight=50 nice -n 10 cargo'

# Run unit and cognitive invariant tests (CPU Flex backend)
scargo test

# Verify Strix Halo Vulkan GPU compute + autodiff training
scargo run -p noema-cli -- doctor

# Run the Milestone 0 4-act stream-of-consciousness demo on GPU
scargo run -p noema-cli -- demo

# Download WordNet 3.0 + CIFAR-100 and train the 256d shared visual + definition grounding model
scargo run --release -p noema-cli -- train-grounding --epochs 12 --concepts 4000

# Train the self-supervised multi-timescale JEPA world model (VICReg + Truncated BPTT) & verify 30-epoch persistence
scargo run --release -p noema-cli -- train-jepa --epochs 18 --concepts 4000

# Train the 4 competitive RIM specialists (Top-2 gating) & run the 4-category 256d WordNet zero-shot benchmark
scargo run --release -p noema-cli -- train-rim --epochs 20 --concepts 4000

# Run the progressive Portuguese L2 curriculum, train self-supervised EN+PT SyntacticFrameLearner & verify EN<->PT transfer
scargo run --release -p noema-cli -- train-pt --concepts 4000

# Train the Active Inference Actor-Critic policy head over 4,072 256d concepts
scargo run --release -p noema-cli -- train-policy --epochs 25 --concepts 4000

# Train the additive Neural Speech Decoder ("Broca's Area") checkpoint (`speech_decoder_256d.bpk`)
scargo run --release -p noema-cli -- train-speech --epochs 35 --concepts 4000

# Chat live (default 30,000 cached WordNet concepts) and teach Portuguese online w/ session persistence (`memory.cbor` + `frame_learner.json`)
scargo run --release -p noema-cli -- chat --lang pt

# Launch the live egui + wgpu Visual EEG Inspector (or pass `--smoke-test` headless)
scargo run --release -p noema-inspector

# Demonstrate Broca speech decoding, AskQuestion curiosity, EN/PT relational & episodic Q&A, & cached 30k lexicon
scargo run --release -p noema-cli -- speech-demo

# Run the live 256d cognitive stream demo hydrated with WordNet 3.0, unseen CIFAR-100 test photos, & Act 5 sleep consolidation
scargo run --release -p noema-cli -- grounded-demo

# Benchmark 100,000+ concepts in Radeon 8060S VRAM + sleep consolidation epochs
scargo run --release -p noema-cli -- bench-vram --concepts 100000 --epochs 100

# Demonstrate wakefulness gap detection -> isolated GPU sleep neurogenesis -> Top-2 conquest -> pruning
scargo run --release -p noema-cli -- neurogenesis-demo

# Demonstrate lifelong sleep JEPA + Active Inference mixed-replay plasticity with anchor distillation
scargo run --release -p noema-cli -- plasticity-demo

# Demonstrate per-modality InputPipelines -> nameless Vision/Audio concepts -> sleep UnifyConcepts
scargo run --release -p noema-cli -- modality-demo

# Demonstrate endless background CognitiveRuntime -> autonomous Idle sleep -> decoupled Language, Motor & EEG outputs
scargo run --release -p noema-cli -- stream-demo

# Demonstrate real HD .png, .wav spectrogram, & 4-ch motor telemetry pipelines + GPU sleep modal adapter plasticity
scargo run --release -p noema-cli -- perceptual-demo

# Demonstrate closed-loop 2.5D sensorimotor embodiment, G(pi) goal navigation & UDP loopback
scargo run --release -p noema-cli -- body-demo

# Start the non-blocking UDP/JSON sensorimotor hardware bridge (loopback/external robot)
scargo run --release -p noema-cli -- body-bridge --bind 127.0.0.1:9458 --remote 127.0.0.1:9459 --hz 10
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the living technical design and Architecture Decision Records (ADRs), and [ROADMAP.md](ROADMAP.md) for the complete roadmap — **Phase 1 (Milestones 0–9, completed)**, **Phase 2 (Milestones 10–14, completed)**, and **Phase 3 (Milestones 15–20, planned: robust 24/7 daemon, `512d` neural multimodal encoders, rich discourse & technical text reading, continuous internet curricula, and multi-step goal planning + external coding agent bridge)**.
