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
- **`crates/noema-core`**: Language-agnostic `ConceptId`, `ModalityId`, `SensoryFrame` (w/ optional `raw_features`), `ThoughtState`, `SpeechOutput`, `MotorActionKind`, `MotorCommand`, `EegPacket`/`EegGraphSnapshot`, `CategoryId`, `SpecialistId`, `EmergentCategory`, `SpecialistKind`, `PolicyActionKind`, `LanguageTag`, `PartOfSpeech`, `SemanticCategory`, `SemanticRelationKind`, `ConceptNode` (`provisional`, `emergent_category`, `origin_modality`, `nameless`), `SensoryInput` (incl. `PerceptualFrame`, `MultiFrame`), `CognitiveAction` (incl. `AskQuestion`, `StoreEpisode`, `InducePerceptualConcept`, `UnifyConcepts`, `LearnRelation`, `MaterializeCategory`, `SpawnSpecialist`, `PruneSpecialist`, `ConsolidateNeuralWeights`, `ConsolidatePerceptualAdapter`, `PruneQuarantine`, `SleepRetentionCheck` w/ `worst_domain_retention` & `worst_domain`), `RuntimeMemoryStats` (w/ `quarantined_count`, `retention_rollbacks`), `EpochTelemetry` (w/ `slot_energies`, `policy_probs`, `free_energy`, `active_dynamic_specialists`), UTF-8 tokenization, English + Portuguese morphology fallback, and vector primitives.
- **`crates/noema-memory`**: Dual-tier associative memory (`AssociativeMemory`) with physical `free_rows` row recycling, `QuarantineConfig`/`QuarantineEntry`/`is_noise_like_surface` provisional & nameless decay + promotion, 1-tick-per-epoch sighting guard, incremental IEEE CRC32 WAL + auto-compaction + torn-tail crash recovery (`journal.rs`: `IncrementalMemoryStore`, `MemoryDeltaFrame`, `IngestionCursorStore`), canonical display headwords (`canonical_labels`), per-modality prototype storage (`modality_prototypes`, `update_perceptual_embedding`), canonical alias merging (`merged_into`), `IdentityEvidence`, nameless perceptual induction (`match_or_induce_perceptual_concept`), sleep concept unification (`unify_concepts_in_sleep`), typed `ConceptRelation` graph w/ cycle-safe `hypernym_chain`/`incoming_relations_for`, `SavedFrameContext` buffer, emergent category discovery (`discover_emergent_categories`), online Hebbian co-activation, Modern Hopfield retrieval (`EpisodicTrace` w/ `modalities`), binary-packed CBOR v4 (`f32_le_bytes`) + v3/v2/v1 backwards-compatible snapshots (`save_cbor`/`load_cbor`), and starter English dictionary seeding.
- **`crates/noema-ingest`**: Streaming acquisition & parsing of Princeton WordNet 3.0 (`117,659` synsets + irregular exceptions), CIFAR-100 (`60,000` RGB images) with deterministic 100-class WordNet sense alignment, and resumable Milestone 19 curriculum stream readers ([`curriculum.rs`](crates/noema-ingest/src/curriculum.rs)) across SimpleWiki EN, PtWiki PT, TinyStories, Markdown tech docs, COCO `val2017`, and ESC-50.
- **`crates/noema-grounding`**: Shared `512d` `VisionBackbone` + `DefinitionProjector` trained via dual InfoNCE contrastive learning in `burn`, checkpointing (`.bpk`), held-out evaluation, canonical headword-priority `AssociativeMemory(512)` hydration (`DEFAULT_INTERACTIVE_CONCEPTS = 30_000`), and fingerprinted disk caching (`load_or_hydrate_cached_memory`).
- **`crates/noema-workspace`**: `burn` multi-timescale Global Workspace + JEPA latent predictor (`WorkspaceModel(512)` w/ `SIGReg`, `K=4` Energy-Score branches, `action_proj`, open-loop rollouts, discarded `InverseDynamicsHead`), symmetric per-modality `InputPipeline` front-ends (`input_pipeline.rs`), real perceptual + pure-Rust neural encoders (`perceptual.rs`, `neural_encoders.rs`: `VisionEncoder512`, `AudioEncoder512`), residual identity/JL `ModalAdapterModule` + zero-stall `HostAdapterCache` (`perceptual_adapter.rs`), decoupled `OutputPipeline`s (`output_pipeline.rs`), endless background `CognitiveRuntime` w/ `StepParagraphAndWait`/`InspectWord`/`GetEngineSnapshot`/`SaveIncrementalCheckpointWithCursors` (`runtime.rs`), persistent always-on interleaved curriculum/study/sleep/checkpoint daemon (`daemon.rs`: `NoemaDaemon`, `StudyQueueState`, `metrics.jsonl`), Unix domain socket NDJSON IPC (`ipc.rs`: `IpcServer`, `IpcClient`, `IpcSubscription`) & zero-GPU JSON-RPC 2.0 MCP stdio proxy (`mcp.rs`: `NoemaMcpProxy`), EN/PT continuous discourse + coreference (`discourse.rs`), neural "Broca v2" speech decoder (`speech_decoder.rs`), grounded EN/PT multi-hop Q&A (`qa.rs`), closed-loop 2.5D embodied arena + Active Inference motor controller (`embodied.rs`), non-blocking UDP/JSON hardware bridge (`hardware_bridge.rs`), `DynamicRimPool` (`neurogenesis.rs`), `ActiveInferencePolicy` (`policy.rs`), lifelong & perceptual sleep plasticity (`plasticity.rs`), automated post-sleep retention gate & per-domain floor rollback (`retention_gate.rs`: `SleepRetentionGate`, `RetentionDomain`), 50k-epoch unattended soak harness (`soak.rs`), GPU `VramMemoryIndex` w/ reused-row `sync_modified_rows`, EN/PT generator (`generator.rs`), `SyntacticFrameLearner`, `curriculum_pt.rs`, incremental WAL+CBOR+JSON+`.bpk` session persistence (`session.rs`), noise-guarded `specialists.rs`, and `CognitiveEngine` w/ `reason_multi_hop` & atomic sleep prototype rollback (`engine.rs`).
- **`crates/noema-cli`**: `noema doctor`, `noema demo`, `noema train-grounding`, `noema train-jepa`, `noema train-rim`, `noema train-pt`, `noema train-policy`, `noema train-speech`, `noema train-encoders`, `noema encoders-demo`, `noema body-demo`, `noema body-bridge`, `noema speech-demo`, `noema discourse-demo`, `noema perceptual-demo`, `noema stream-demo`, `noema modality-demo`, `noema neurogenesis-demo`, `noema plasticity-demo`, `noema soak-test`, `noema daemon` (incl. `--curriculum`, `--block-items`, `--modality-dropout`), `noema daemon-demo`, `noema mcp` (MCP JSON-RPC 2.0 stdio proxy), `noema curriculum-demo`, `noema chat [--attach SOCK]`, `noema grounded-demo`, and `noema bench-vram`.
- **`crates/noema-inspector`**: Live `egui` + `wgpu` visual EEG, Embodied & Curriculum Inspector running locally on `CognitiveRuntime` or attached remotely over Unix IPC (`noema-inspector --attach <socket>` / `--smoke-test --attach <socket>`): `Play/Pause` + `2/5/10/20 Hz` controls, `"EEG Hebbian Graph"` | `"2D Embodied Body"` | `"Curriculum & Retention"` center tabs (longitudinal concept growth, unifications, quarantine & retention curves + live Topic Probe), real-time Workspace gauges, RIM Top-2 + `[DYN]` pool & Active Inference bars, live `Language` & `MotorCommand` readouts, quarantine/rollback status (`quar=`, `rb=`), telemetry formatting, 80-epoch sparklines, interactive `EegGraphSnapshot` + `is-a` Hypernym graph, multimodal/file senders, identity linker, online translation binder, and session persistence.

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

# Download WordNet 3.0 + CIFAR-100 and train the 512d shared visual + definition grounding model
scargo run --release -p noema-cli -- train-grounding --epochs 12 --concepts 4000

# Train the schema-proofed multi-timescale JEPA world model (SIGReg + K-branch Energy Score + Open-Loop BPTT) & verify 30-epoch persistence
scargo run --release -p noema-cli -- train-jepa --epochs 18 --concepts 4000

# Train the 4 competitive RIM specialists (Top-2 gating) & run the 4-category 512d WordNet zero-shot benchmark
scargo run --release -p noema-cli -- train-rim --epochs 20 --concepts 4000

# Run the progressive Portuguese L2 curriculum, train self-supervised EN+PT SyntacticFrameLearner & verify EN<->PT transfer
scargo run --release -p noema-cli -- train-pt --concepts 4000

# Train the Active Inference Actor-Critic policy head over 4,072 512d concepts
scargo run --release -p noema-cli -- train-policy --epochs 25 --concepts 4000

# Train the additive Neural Speech Decoder ("Broca's Area") checkpoint (`speech_decoder_512d.bpk`)
scargo run --release -p noema-cli -- train-speech --epochs 35 --concepts 4000

# Train pure-Rust Neural VisionEncoder512 (COCO val2017) & AudioEncoder512 (ESC-50) and evaluate vs 96d/64d baselines
scargo run --release -p noema-cli -- train-encoders --vision-epochs 28 --audio-epochs 45

# Inspect unseen COCO photo & ESC-50 Fold-5 audio retrieval using the 512d neural encoders
scargo run --release -p noema-cli -- encoders-demo

# Chat live (default 30,000 cached WordNet concepts) and teach Portuguese online w/ session persistence (`memory.cbor` + `frame_learner.json`)
scargo run --release -p noema-cli -- chat --lang pt

# Launch the live egui + wgpu Visual EEG Inspector (or pass `--smoke-test` headless)
scargo run --release -p noema-inspector

# Demonstrate Broca speech decoding, AskQuestion curiosity, EN/PT relational & episodic Q&A, & cached 30k lexicon
scargo run --release -p noema-cli -- speech-demo

# Demonstrate M18 continuous EN/PT discourse, anaphora, 6 typed relations, StepJEPA multi-hop reasoning & Broca v2
scargo run --release -p noema-cli -- discourse-demo

# Run the live 512d cognitive stream demo hydrated with WordNet 3.0, unseen CIFAR-100 test photos, & Act 5 sleep consolidation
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

# Run the unattended 50k-epoch soak campaign verifying bounded VRAM rows, noise quarantine, WAL crash recovery & sleep rollback protection
scargo run --release -p noema-cli -- soak-test --epochs 50000 --concepts 30000

# Run the always-on background cognitive daemon (`cursors.json` + `study_queue.json` + `metrics.jsonl` + Unix IPC)
scargo run --release -p noema-cli -- daemon --session data/sessions/live --socket data/sessions/live/noema.sock --study-file notes.txt:en

# Attach live CLI chat or visual EEG Inspector to the running daemon (detach freely with `/quit` or window close)
scargo run --release -p noema-cli -- chat --attach data/sessions/live/noema.sock
scargo run --release -p noema-inspector -- --attach data/sessions/live/noema.sock

# End-to-end GPU daemon + live IPC + restart cursor resumption verification demo
scargo run --release -p noema-cli -- daemon-demo

# Run the M19 interleaved multimodal internet curriculum demo (SimpleWiki EN + COCO + PtWiki PT + ESC-50 + TinyStories + ARCHITECTURE.md)
scargo run --release -p noema-cli -- curriculum-demo --items-per-source 10

# Demonstrate M21 perceptual clock, tick-rate-invariant decay, 8h restart gap, EN/PT temporal Q&A, per-modality VRAM & B=1 host fast-path
scargo run --release -p noema-cli -- time-demo

# Train & verify M22 additive sparse OutputRouterModule (`output_router_512d.bpk`) + counterfactual routing & selective IPC
scargo run --release -p noema-cli -- train-router --epochs 30 --concepts 4000
scargo run --release -p noema-cli -- router-demo --concepts 4000

# Demonstrate M23 ElectricalSignalDecoder (UDP loopback + sleep 0.0 cutoff) & external LlmTalkerBridge with Broca v2 failover
scargo run --release -p noema-cli -- decoders-demo --concepts 4000

# Demonstrate M24 source-tagged guarded ModalityId("inner_voice") recall priming, 100% hallucination containment & guardrails
scargo run --release -p noema-cli -- inner-voice-demo --concepts 4000

# Demonstrate M25a pure cognitive hierarchical H=3 quasimetric planner, graph sub-goals & stall breaker
scargo run --release -p noema-cli -- plan-demo --concepts 4000

# Attach a live local OpenAI-compatible LLM Talker (llama-server / ollama) + guarded inner voice to chat, daemon, or inspector
scargo run --release -p noema-cli -- chat --talker-url http://127.0.0.1:8080/v1/chat/completions --talker-model local --inner-voice

# Hydrate OpenWordNet-PT directly onto Princeton WordNet 3.0 ConceptIds (zero duplicate concepts) & run Level 3 parallel shadow-read
scargo run --release -p noema-cli -- hydrate-pt --session data/sessions/live
scargo run --release -p noema-cli -- shadow-read --file data/cache/datasets/text/ptwiki_pt.jsonl:pt --max-docs 4000 --workers 4 --session data/sessions/live

# Download published external benchmarks (SimLex-999 EN/PT, WiC, SugarCrepe, FAIR bAbI) & run the 7-suite cognitive eval scorecard
bash scripts/download_eval_benchmarks.sh
scargo run --release -p noema-cli -- eval --session data/sessions/live --json /tmp/noema_eval_v2.json

# Or start the always-on daemon on all downloaded multimodal curriculum streams (3-level parallel prefetch + host fast-path enabled by default; optional `--study-audio-dir <DIR>`)
scargo run --release -p noema-cli -- daemon --curriculum --session data/sessions/live --socket data/sessions/live/noema.sock --prefetch-workers 4

# Run the zero-GPU MCP stdio proxy (used by Antigravity / Claude Code via `~/.gemini/config/mcp_config.json`; optional `--talker-url`)
noema-cli mcp --session data/sessions/live --socket data/sessions/live/noema.sock
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the living technical design and Architecture Decision Records (ADRs), and [ROADMAP.md](ROADMAP.md) for the complete roadmap — **Phase 1 (Milestones 0–9, completed)**, **Phase 2 (Milestones 10–14, completed)**, **Phase 3 (`Milestones 15–19.7` completed: incremental WAL checkpoints, noise quarantine, 50k-epoch rollback-guarded soak stability, `noema daemon`, Unix IPC `--attach`, per-domain retention floors, permanent `512d` schema-proofed JEPA & neural `VisionEncoder512` / `AudioEncoder512`, rich discourse/coreference/multi-hop reasoning & Broca v2, continuous multimodal internet curricula w/ longitudinal Inspector dashboard, relation provenance, polysemy fission, abstract induction, chat isolation, and sleep EN↔PT alignment)**, and **Phase 4 (`Milestone 20` Core v2 `512d` schema lock & retrain completed; `Milestone 21` additive Multi-Scale Time Perception, `ModalityId("time")`, continuous $e^{-\Delta t/\tau}$ decay, subjective density, live `dt_proj` + sleep `progress_head` replay, EN/PT temporal Q&A, per-modality VRAM indexing, and `< 1e-4`-parity `B=1` host CPU fast-path completed; `Milestone 22` additive sparse `OutputRouterModule` (`output_router_512d.bpk`), swappable `DecoderRegistry`, counterfactual routing verification & selective Unix IPC completed; `Milestone 23` pure-Rust `ElectricalSignalDecoder` (clamped/slew-limited Continuous/PWM/GPIO + sleep `0.0` cutoff + UDP/IPC) & crash-safe external `LlmTalkerBridge` (with Broca v2 failover) completed; `Milestone 24` source-tagged, hallucination-guarded `ModalityId("inner_voice")` phonological feedback loop (`InnerVoiceLoop`, `RelationSource::InnerVoice` write containment, cooldown/echo/idle guardrails & Inspector `[INNER VOICE]` styling) completed; `Milestone 24.5` live local LLM Talker (`--talker-url`/`--talker-sock`, chunked HTTP/1.1) & non-blocking async `InnerVoice` worker across `chat`, `daemon`, and `noema-inspector` completed; `Milestone 25a` pure cognitive hierarchical $H > 1$ multi-step goal planner, zero-stall `HostProgressHeadCache` quasimetric scoring, graph-grounded sub-goals, `StallBreaker` & `SimWorld2D::detour_arena()` completed; `Milestone 25b` external coding agent bridge deferred; plus repeatable `noema eval` 6-suite benchmark harness, upgraded MCP Talker/InnerVoice proxy, zero-stall batched GPU training loops, sliding-window audio (`--study-audio-dir`), and 3-level parallel daemon ingestion)**.
