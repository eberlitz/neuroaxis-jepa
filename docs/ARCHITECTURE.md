# `neuroaxis` — Living Architecture & Technical Decisions

> **Status:** Phase 13 in progress (`M0`–`M65c` complete, 2026-12-16; `M66` next)  
> **Living Experiment Log & Paper Registry:** See [`docs/JOURNAL.md`](JOURNAL.md) for dated A/B measurements, honest caveats, concise decisions (`D-001`–`D-066`; Phases 0–11 in `docs/archive/`), and verified peer-reviewed references (`R-001`–`R-204`, in [`docs/REFERENCES.md`](REFERENCES.md)).  
> **Roadmap & Milestone Contracts:** See [`ROADMAP.md`](../ROADMAP.md) (`M0`–`M65c` complete; `M66`–`M96` planned with a dependency DAG).  
> **Target Hardware:** Minisforum MS-S1 AI Pro — AMD Strix Halo (`AMD Radeon 8060S Graphics`, `RADV STRIX_HALO` / Mesa 26.2.7 Vulkan 1.4, **32 GiB dedicated VRAM** + **15.48 GiB GTT** / **30 GiB CPU System RAM** with zram; optional `rocm-dev` `BF16` training exporting canonical `FP32` `.bpk` checkpoints).  
> **Origin:** Evolved from ideas first sketched in 2015.

---

## Maintenance Protocol

This is a **living engineering document**. Whenever a roadmap milestone completes, a subsystem interface changes, or a non-obvious architectural/hardware trade-off is made, update this file in the **same commit**:

1. Keep **Section 2** aligned with live crate boundaries, tensor shapes, dataflows, checkpoints, and hyperparameters.
2. Keep **Section 3 (ADR Index)** synchronized with decisions in [`docs/JOURNAL.md`](JOURNAL.md).
3. Record observed test/benchmark runs (run *after* final edits) in **Section 4**.
4. Track real remaining gaps, honest ceilings, and next-phase frontiers in **Section 5**.
5. Keep **Section 6 (Living Document Changelog)** updated by milestone/phase.

---

## 1. Core Philosophy & Non-Negotiable Invariants

`neuroaxis` (from Greek *νόημα* — conceptual content held in consciousness, distinct from surface words) is an experimental, pure-Rust cognitive architecture built as a deliberate alternative to static, autoregressive next-token LLMs.

Instead of predicting surface subword tokens in a stateless request/response pass, `neuroaxis` runs an **always-on, epoch-driven Global Workspace ("stream of consciousness")** grounded in a **language-agnostic `512d` conceptual hub (`ConceptId`)**, backed by **sparse quantized associative memory + hierarchical autobiographical episodic storage**, **two-plane System 1 / System 2 & `2-JEPA` world modeling**, **causally isolated Affect**, and **decoupled non-AR decoders (`BD3-LM` `TextVocoder`, `CodeVocoder`, pure-Rust voice, motor/electrical, inner voice)**.

### Hard Invariants (Enforced by `AGENTS.md` & CI Tests)

1. **Language-Agnostic Concepts & Zero Hardcoded Vocabularies (`ConceptId`):** Internal cognition uses `ConceptId(u32)`, never raw strings. Surface words (`"en"`, `"pt"`, unsupervised L3) live exclusively in lexical binding tables (`(LanguageTag, surface) -> Vec<(ConceptId, f32)>`).
2. **No LLM / Next-Token Shortcut:** Never replace the associative loop, JEPA predictors, or specialists with external LLM APIs or an autoregressive token LM. (External local LLMs may only be evaluated behind decoupled downstream bridges such as `LlmTalkerBridge`.)
3. **Two-Plane System 1 / System 2 Split:** System 2 owns all deliberation and online/sleep learning (GPU). System 1 (`50 Hz` `System1Runtime` + `JEPA-1` `MOSAIC`) runs structurally **read-only** compiled skills on CPU (zero online weight mutation) and preempts System 2 via Non-Maskable Interrupts (NMIs) on pain, overload, surprise, or safety triggers.
4. **Causally Isolated Affect:** Homeostatic pain/joy/boredom/fatigue (`AffectModule`) lives in `neuroaxis-core` with private internal state so policies cannot reward-hack it; sustained excess joy inverts into allostatic overload pain (`R-023`–`R-030`); affect may broadcast one-way into learning meta-parameters (plasticity, replay count, exploration temperature, planner horizon), never readable by policies (`M81`, `D-065`).
5. **Swappable Lossy Encoders & Detached Detail:** Modalities project into the shared `512d` hub through swappable encoders/adapters without retraining core weights (`swap-encoder`, `R-011`–`R-012`); fine-grained detail (`TextDetailBank`, `AcousticDetailBank`, visual focus) stays detached from JEPA's autodiff graph (`R-009`).
6. **Non-Verbal Induction & Additive `512d` Compatibility:** Unfamiliar non-verbal stimuli mint nameless `ConceptId`s (merged only via sleep unification). Preserve `512d` `.bpk` checkpoints and backwards-compatible CBOR v4 / WAL / JSON schemas (`#[serde(default)]`).
7. **Strict Eval Hygiene:** Never ingest held-out eval splits (`COCO` test split, `ESC-50` Fold 5, unseen `SugarCrepe`) into online curricula. Stateful benchmarks snapshot and roll back engine state in memory (`EngineEvalSnapshot`).
8. **Strict Crate Layering & No Production Panics:** `neuroaxis-core`, `neuroaxis-memory`, and `neuroaxis-ingest` have **zero `burn` or `image` dependencies**. Avoid `.unwrap()`, `.expect()`, and `panic!()` outside `#[cfg(test)]`; propagate errors via `thiserror`.
9. **Continuous Loop Invariant Suite (`cargo test`):** Every workspace change passes all 4 end-to-end cognitive invariants: `idle_stream_stability_1000_epochs`, `jepa_predictive_training_decreases_loss`, `zero_shot_location_induction_from_syntax`, and `cross_lingual_portuguese_binding`.

```text
  Inputs: Text (128-tok) | Vision (128px + M60 384px Fovea) | Audio (Mono+Stereo 3P)
          Video (V-JEPA) | Tactile (Force/Touch) | Physical Time | Optional MuJoCo 3D
                                           │
                                           ▼
  ┌─────────────────────────────────────────────────────────────────────────────────┐
  │  3-Plane Perceptual Front-End + M60 Active Foveated Vision & Slot Binder        │
  │  • Plane 1 Semantic (54.3 MiB): Haar-ResSE Vision · BC-ResNet Audio · 3L Text   │
  │  • M60 VisionBind: 37-tok Fovea (15.6×) · MotionGatedCanvas · M=8 Visual Slots  │
  │  • Plane 2 Focus (Audio Beamform / Text Focus) · Plane 3 Detached Detail Banks  │
  └────────────────────────────────────────┬────────────────────────────────────────┘
                                           │ 512d concept latents + M=8 entity slots
                                           ▼
  ┌───────────────────────────────────────────────┐    ┌────────────────────────────┐
  │  System 2 — JEPA-2 Core v3 (12.91M, GPU)      │◄──►│  AssociativeMemory (M44/61)│
  │  • 16 Entity Slots (0..8 Ctrl / 8..16 Exog)   │    │  • i8 SharedQuantizedSlab  │
  │  • Prelude → Recurrent Core × T (1..6) → Coda │    │  • K=256 IVF + dot_i16_i8  │
  │  • M59 StasisGate + K=4 Branches + dt_proj    │    │  • Hebbian + Typed Graph   │
  │  • RIMs (4+K) · Affect · AGM Belief Revision  │    │  • Tier-1 2,048 Hopfield   │
  │  • AMIE+ Schemas · do() · Grammar Distillation│    │  • Tier-2 Chapters + Disk  │
  └───────────────────────┬───────────────────────┘    │    cold_episodes.cborlog   │
                          │ offline S2→S1 / HIRO       │  • CRC32 WAL + Quarantine  │
                          ▼                            └────────────────────────────┘
  ┌───────────────────────────────────────────────┐
  │  System 1 (CPU Read-Only, 50 Hz) + JEPA-1     │◄── NMI Preemption on Pain/Stall
  │  • MOSAIC E=8 Top-2 (857K active, <0.6 ms)    │
  │  • ACT H=6 Chunking · 0.0 Sleep Torque Cutoff │
  └───────────────────────┬───────────────────────┘
                          ▼
  Sparse OutputRouter ──► BD3-LM TextVocoder | Grammar-Masked CodeVocoder | Broca v2
                      ──► Native 16 kHz Voice | Electrical/Motor | Guarded Inner Voice
                      ──► Zero-GPU Web Cockpit (neuroaxis ui) | 14-Tool MCP | EEG Inspector
```

---

## 2. Live System Design (Post-Milestone 63)

### 2.1 Workspace Crate Graph

| Crate | Path | Neural / GPU | Responsibility |
|---|---|---|---|
| `neuroaxis-core` | [`crates/neuroaxis-core/src/lib.rs`](../crates/neuroaxis-core/src/lib.rs), [`epistemic.rs`](../crates/neuroaxis-core/src/epistemic.rs), [`scientist.rs`](../crates/neuroaxis-core/src/scientist.rs) | No | `DEFAULT_CONCEPT_DIM = 512`, `ConceptId`, `ModalityId`, `SensoryFrame`, `ThoughtState`, `EpisodeRoles`, causally isolated `AffectModule`, **M62 `SubjectiveOpinion`/`BeliefScope`/`AgentTrustProfile`/`SelfModel`**, **M63 `CausalPosterior`/`EIG` design & `ProceduralSkillLibrary`**, `ExecutionMode`, `S1Observation`/`Jepa1Observation`/`NmiSignal`, `MotorCommand`, `EegPacket`, tokenization, EN/PT morphology, L2/cosine/hash primitives. |
| `neuroaxis-memory` | [`crates/neuroaxis-memory/src/lib.rs`](../crates/neuroaxis-memory/src/lib.rs), [`journal.rs`](../crates/neuroaxis-memory/src/journal.rs), [`tom.rs`](../crates/neuroaxis-memory/src/tom.rs) | No | Dual-tier `AssociativeMemory`: zero-copy `SharedQuantizedSlab` (`Arc<RwLock<i8>>`, `dot_i16_i8`), Hebbian graph + homeostasis, typed `ConceptRelation` + AGM belief revision/reconsolidation, **M62 `EpistemicWorldState`**, **M63 CBOR-persisted `ProceduralSkillLibrary`**, Quarantine + physical `free_rows` reuse, Tier-1 Modern Hopfield ring (`2,048`) + **M61 Tier-2 `EpisodicChapter` compression & CRC32 `cold_episodes.cborlog` (`NMC1`)**, CBOR v4 snapshots + CRC32 `memory_delta.wal` (`NMW1`) + `IngestionCursorStore`. |
| `neuroaxis-ingest` | [`crates/neuroaxis-ingest/src/lib.rs`](../crates/neuroaxis-ingest/src/lib.rs) | No | Streaming dataset readers for WordNet 3.0, OpenWordNet-PT, ConceptNet 5.7.0, CIFAR-100, SimpleWiki/PtWiki, TinyStories, TechDocs, Flickr30k, COCO val2017 (strict test split isolation), ESC-50 (Fold 5 isolated), Speech Commands v2, and LeRobot/LIBERO multimodal robotics shards. |
| `neuroaxis-grounding` | [`crates/neuroaxis-grounding/src/lib.rs`](../crates/neuroaxis-grounding/src/lib.rs) | Yes (`burn`) | `512d` contrastive grounding (`VisionBackbone`, `DefinitionProjector`), 3-layer `128`-token Plane-1 `ContextualTextEncoder` (`M41`/`M50`/`M56`), Attract-Repel/ConceptNet PPMI-SVD hydration (`82,209` grounded concepts), and cached memory hydration. |
| `neuroaxis-workspace` | [`crates/neuroaxis-workspace/src/lib.rs`](../crates/neuroaxis-workspace/src/lib.rs) | Yes (`burn`) | `CognitiveEngine`, `JEPA-2 Core v3` (`model.rs`, `world_model.rs`), `JEPA-1` `MOSAIC` (`jepa1.rs`), M59 `jepa_geom.rs` (`StasisGateModule`), M60/M60b `vision_bind.rs` (`VisionBindModule`), M61 `episodic_bench.rs`, M62 `tom.rs`/`tom_bench.rs`, **M63 `scientist.rs`/`scientist_bench.rs` (`CausalLabEnv`, hierarchical deliberation-cost planner)**, `VramMemoryIndex` (`K=256` IVF), `SpatialResSeVisionTower` & `BcResNetAudioTower` (`neural_encoders.rs`), `System1Runtime` (`system1.rs`), `RimSpecialistBank` + `DynamicRimPool`, `ActiveInferencePolicy`, `S2GoalStack`/AMIE+/`do()` (`reasoning.rs`), `GrammarRuleStore` + `DeepSleepDistiller`, `TextVocoder` & `CodeVocoder` (`BD3-LM`), `OutputRouter`, `AudioSpeechDecoder`, `InnerVoiceLoop`, `NeuroaxisDaemon`, Unix IPC, zero-GPU `WebCockpit`, `14`-tool `NeuroaxisMcpProxy`, and leak-free `eval` / `eval_frontier` suites. |
| `neuroaxis-cli` | [`crates/neuroaxis-cli/src/main.rs`](../crates/neuroaxis-cli/src/main.rs) | Yes (`burn`) | Unified CLI for trainers, showcases, `eval` (`--full`, `--compare`), `jepa-geom-bench`, `vision-bind-bench`, `episodic-mem-bench`, `tom-bench`, `scientist-bench`, `soak-live`, `daemon`, `ui`, `mcp`, `chat` (`--attach`, `--vocoder`, `--code-vocoder`), and `swap-encoder`. |
| `neuroaxis-inspector` | [`crates/neuroaxis-inspector/src/main.rs`](../crates/neuroaxis-inspector/src/main.rs) | Yes (`burn` + `eframe`) | Native `egui` + `wgpu` live visual EEG, Hebbian graph, 2D embodied arena, and curriculum retention inspector (standalone or `--attach`). |
| `neuroaxis-mujoco` | [`crates/neuroaxis-mujoco/src/lib.rs`](../crates/neuroaxis-mujoco/src/lib.rs) | Optional (`--features mujoco`) | FFI-isolated MuJoCo 3D physics embodiment (`mujoco-rs`), DMControl Suite H benchmark (`point_mass`, `cartpole`, `reacher`, `walker`), and 3D physics-to-language playground (`playground-demo`), keeping all core crates 100% C/FFI-free. |

---

### 2.2 Two-Plane `2-JEPA` Cognitive Engine (`JEPA-1` + `JEPA-2 Core v3`)

- **`JEPA-2 Core v3` (`model.rs`, `world_model.rs`, `workspace_jepa_v3_512d.bpk`, `12.91M` params / `+78.8 MiB` VRAM):**
  - Follows Huginn-style recurrent latent depth (`R-089`): `Prelude → Shared Recurrent Core × T (T ∈ [1..6], input re-injection) → Coda` over **`16` entity slots** (`attn_dim = 512`, `8` heads, `2` shared `ffn = 2048` blocks).
  - Multi-branch Energy-Score prediction (`K = 4` `pred_branches` + `epistemic_dispersion`), `dt_proj` physical time-delta conditioning, asymmetric quasimetric `progress_head[32]`, `action_cond`, and frozen-partition `Sub-JEPA SIGReg` (`R-002`).
  - **M59 Causal-Geometric Factorization & `StasisGateModule` (`jepa_geom.rs`, `stasis_gate_512d.bpk` ~522 KiB):** Partitions `Core v3`'s `16` slots into **Controllable (`0..8`)** vs. **Exogenous (`8..16`)** subspaces (`R-094` `FCG-JEPA`) using action-permutation counterfactual sensitivity, non-vanishing clutter invariance, rotation-invariant pairwise Gram preservation, and innovation-kurtosis rare-contact upweighting (`[0.5, 4.5]`). Additive `StasisGateModule` gates `z_gated = l2_norm(g * z_pred + (1 - g) * z_curr)` over bumper-fused controllable slots to eliminate U-barrier wall-push hallucinations (`R-095`).
- **`JEPA-1` Nervous System (`jepa1.rs`, CPU Read-Only, `0` GPU contention):**
  - `MOSAIC` (`R-083`) sparse paired `(Forward Predictor, Reflex Controller)` micro-experts (`E = 8`, Top-2 routing, `hidden_dim = 384`, `857K` active params, `0.36–0.56 ms/tick`).
  - `ACT` (`R-087`) `H = 6` action chunking with mode-switch buffer reset, `Director` (`R-084`) `GroundedGoalCodebook`, `DAgger` (`R-086`) NMI escalation logging, `HIRO` (`R-085`) hindsight sleep distillation, and strict `0.0` sleep actuator torque cutoff.
- **`System1Runtime` (`system1.rs`), `AffectModule`, AGM Belief Revision & Deliberate Reasoning:**
  - `50 Hz` read-only CPU autonomic reflexes (`< 10 µs`) compiled offline from System 2 demonstrations (`R-017`–`R-018`) with NMI preemption back into System 2.
  - Causally isolated `AffectModule` (`pain`, `joy`, `valence`, `overload_pain`, `boredom`, `fatigue`, `arousal_load`) guiding curriculum selection and recovery sleep.
  - AGM Belief Revision (`R-049`), spaced-repetition stability (`R-051`), `S2GoalStack` decomposition + AMIE+ variable schema induction + `do()` causal counterfactuals (`M43`), `GrammarRuleStore` + `DeepSleepDistiller` (`M42`, `75%` of legacy EN/PT surface tables retired), and **M62 Theory of Mind (`EpistemicWorldState` DEL/SymbolicToM/SimToM + Subjective Logic Epistemic Vigilance + Non-Verbal `BToM`) & Metacognitive `SelfModel`** (`Type-2 AUROC` / `ECE` / `KnowDoAbstain`).

---

### 2.3 3-Plane Multimodal Perception, M60 Active Foveated Vision & Swappable Encoders

- **Plane 1 Semantic Encoders (`54.3 MiB` total FP32):**
  - **Vision (`vision_encoder_512d.bpk`, `10.1 MiB`):** `SpatialResSeVisionTower` (Haar-Pyramid ResSE CNN over `128×128` RGB, exposing `[B, 320, 8, 8]` spatial maps via `forward_with_spatial_map` with zero `.bpk` schema change).
  - **Audio (`audio_encoder_512d.bpk`, `11.3 MiB`):** `BcResNetAudioTower` (`R-079`, 2D-freq + broadcasted 1D-temp residual blocks over `40×64` log-Mel spectrograms, plus mono+stereo 3-plane IPD/ILD spatial branch & beamforming).
  - **Text (`contextual_text_512d.bpk`, `33.0 MiB`):** 3-layer `128`-token `ContextualTextEncoder` (`M41`/`M50`/`M56`) trained leak-free with NegCLIP + ConceptNet + SimpleWiki passages (`anchor_sent = 0.965`, `anchor_vis = 0.971`).
  - **Temporal Video & Tactile (`M51`):** `TemporalVisionEncoder` (`temporal_vision_512d.bpk`, `3.3 MiB` V-JEPA clip encoder) and `TactileAdapter` (`tactile_adapter_512d.bpk`, `292 KiB` force-torque/touch encoder projecting into `512d`).
  - **Physical Time (`M21`):** `ModalityId("time")` perceptual clock with restart gap detection and `tick_hz`-invariant $e^{-\Delta t/\tau}$ decay.
- **M60 / M60b Active Foveated Vision, Motion-Gated Canvas & Object-Centric Binding (`vision_bind.rs`, `vision_bind_512d.bpk`, `3.4 MiB`):**
  - Strictly additive module (`R-096` Slot Attention, `R-100` `aViT`, `R-102` `APT`, `R-104` `FoveaTer`, `R-105` `CanViT`) combining:
    1. `FoveatedTokenizer` + `FoveatedPatchEncoder`: `37` concentric `16→32→64/128 px` tokens (**`15.6×` token reduction** on `384×384` frames), `APT` multi-scale `1px/2px` luminance-gradient + 8-bin local luminance-entropy saliency (`select_surprise_fixation_multi`), true multiplicative 3-axis `Q/K` `SR-RoPE` over `(cx, cy, log_scale)`, and `FoveaTer` epistemic-dispersion-gated adaptive glimpses (`encode_adaptive_glimpses`, `1..=4` glimpses with inhibition-of-return and confidence-weighted logit fusion).
    2. `MotionGatedCanvas`: `8×8` spatial memory grid (`Read → Self-Attn → Motion-Gated Write → RMS-Rescale`) with shared-frame multiplicative 3-axis `SR-RoPE` on Read/Write `Q`/`K`, resolving `aViT` App. C.2's dynamic-scene temporal lag (`100.0%` freshness) while retaining static off-fixation objects (`100.0%` static retention).
    3. `VisualSlotBinder`: `T = 3` competitive Slot Attention over `[320, 8, 8]` spatial features emitting `M = 8` object-centric `512d` slots + `(x, y)` centroids directly into `Core v3`'s `16` entity slots, plus residual-boosted compositional slot-caption scoring.
- **Plane 2 Focus & Plane 3 Detached Detail + Zero-Retrain `swap-encoder`:**
  - Selective `audio_focus` beamforming (`+29.8 dB`) and `text_focus` span attention; detached `TextDetailBank` and `AcousticDetailBank` preserving exact verbatim names, numbers, and acoustic timbre outside JEPA's autodiff graph.
  - Opt-in multi-view text (`M118`, `D-111`, gate failed, off by default): `sense_head.rs` (`512 -> 64` per-token MaxSim) and `text_multiview.rs` (byte-trigram BM25 + RRF). With the head installed, `SelfModel` uncertainty or disagreeing rankings make Plane 2 re-read candidates token by token.
  - Closed-form ridge/relative alignment (`swap-encoder`, `M31`) migrates stored modality prototypes via Semantic Drift Compensation (`R-038`) without retraining `WorkspaceModel`.

---

### 2.4 Sparse Quantized Associative Memory & M61 Hierarchical Episodic Compression

- **Quantized Concept Memory & VRAM Index (`M44`):**
  - `AssociativeMemory` compacts dense `[N × 512]` `f32` rows into a zero-copy `SharedQuantizedSlab` (`Arc<RwLock<QuantizedEmbeddingSlab>>`, symmetric per-row `i8` + `f32` scales).
  - `VramMemoryIndex` pairs `K = 256` Coarse-Centroid IVF with 8-way unrolled `dot_i16_i8` and batched dirty-row sync: **`82,209` concepts occupy `45.82 MiB`** (`~584 B/concept`), scaling to **`250,000` concepts in `127.84 MiB`** (`8.32×` RAM reduction, `100.00%` Top-5 parity vs exact `f32`, `5.95 ms` mean step).
- **Graph, Quarantine & Incremental WAL (`M15`, `M36`):**
  - Symmetric Hebbian graph (`max_deg = 48`, `consolidated_floor = 0.22`) + `O(1)` subject-indexed typed `ConceptRelation`s + AGM belief revision.
  - Noise Quarantine expires uncorroborated transient tokens in sleep and recycles physical `free_rows` in place.
  - `IncrementalMemoryStore` (`journal.rs`) persists binary-packed CBOR v4 (`memory.cbor`) + IEEE CRC32 append-only WAL deltas (`memory_delta.wal`, `NMW1`) with automatic compaction and torn-tail crash recovery.
- **M61 Hierarchical Episodic Compression & Disk-Backed Cold Archive (`neuroaxis-memory`, `qa.rs`):**
  - **Tier 1 (Fast Modern Hopfield Ring):** Bounded `2,048`-episode ring buffer for zero-I/O hot recall and surprise/affect-weighted sleep replay.
  - **Tier 2 (Autobiographical `EpisodicChapter` Nodes + `cold_episodes.cborlog`):** Before/on eviction from the `2,048` ring and during sleep (`compress_evicted_episodes_in_sleep`), contiguous semantically cohesive episode clusters (`size <= 16`, topic-shift split when cosine `< 0.18` after `>= 4` eps) compress into durable timestamped `EpisodicChapter` nodes (`centroid_vec`, `key_concepts`, `all_concept_ids`, `roles_summary`, `start/end` epoch & Unix timestamp) while raw `Vec<EpisodicTrace>` clusters append to a CRC32-framed (`NMC1`) disk log (`cold_episodes.cborlog`).
  - **Transparent Two-Tier Retrieval:** `latest_episode_hierarchical`, `episodes_before_hierarchical`, `episodes_after_hierarchical`, `search_episodes_hierarchical` (unsupervised chapter-IDF concept overlap + centroid cosine + on-demand disk hydration), and `hopfield_retrieve_hierarchical` check Tier 1 first (zero disk I/O for recent memories) and seamlessly cross into Tier 2 chapters and cold disk traces for memories `> 5,000` episodes old (`~590 B` RAM per evicted episode, `< 1 ms` mean query, 100% CBOR v4 / WAL backwards-compatible via `#[serde(default)]`).

---

### 2.5 Native Decoders, `BD3-LM` Vocoders & Live Runtime Stack

- **Sparse `OutputRouterModule` (`output_router_512d.bpk`) & `DecoderRegistry`:** Routes intact `512d` thought payloads across swappable output channels without distorting the latent hub:
  - **`TextVocoder` (`M57b`/`D-050`, `text_vocoder_512d.bpk`, `19.50M` / `+64 MiB`):** Pure-Rust Block-Masked-Diffusion (`BD3-LM`, `R-090`/`R-091`, `B = 32` blocks, incremental prefix KV-cache) over unified `16×512d` slots + Plane-3 Pointer-Copy + invertible `8,192` Byte-BPE, trained on `ROCm BF16 + NorMuon` (`best_val_mdlm = 1.186`, `ppl = 3.27`, `4.7–5.0 ms/blk`, `100%` unseen Plane-3 copy).
  - **`CodeVocoder` (`M58b`, `code_vocoder_512d.bpk`, `19.50M` / `+64 MiB`):** Grammar-masked `BD3-LM` synthesizing whole Rust/Python function bodies (`ExprBody`) and performing zero-hint auto-localized compiler-guided repair (`rustc`/`python3` via `SandboxedCommandExecutor`, **`12/12 = 100.0%` strict Round-1 `pass@1`**).
  - **Broca v2 (`speech_decoder_512d.bpk`) & Native Spoken Voice (`M45`):** Lightweight neural Broca fallback + zero-dep pure-Rust `16 kHz` Klatt formant/diphone prosody synthesizer (`AudioSpeechDecoder`, affect-modulated pitch/rate, `0` idle/sleep leaks).
  - **Electrical/Motor (`ElectricalSignalDecoder`), Guarded `InnerVoiceLoop` (`M24`, `RelationSource::InnerVoice` write containment), and Optional `LlmTalkerBridge`.**
- **Learning from Thought (`M114`, `D-113`):** `CognitiveEngine::think_silently` walks up to `3` hops from recent episodes (and `learn_from_mental_sketch` consumes `M113` read-only sketch hits), staging conclusions as `RelationSource::ThoughtHypothesis`, hidden from all readers until verified (refuted tombstones are bounded separately and cannot be erased by noisy corpus text). Deductions graduate at once and fall with their premises (`R-281`, including on concept expiry); the rest wait for a human, an experiment, or a code run. Dead ends become `GoalKind::EpistemicGap` goals saved in `study_queue.json`, primed immediately on daemon restart (`prime_epistemic_gaps`), and excluded from the S1 NMI goal cap. The daemon runs an idle pass once per new lived episode. `rehearse_skill_in_imagination` and `verify_thought_with_code` (`M116`) have no live daemon caller yet.
- **Always-On Daemon & Interfaces:**
  - `NeuroaxisDaemon` + `CognitiveRuntime` (continuous background study/sleep/retention-gate/WAL-compaction loop, `metrics.jsonl`, `study_queue.json`, `cursors.json`, live `--vocoder` / `--code-vocoder` / `--mic` / `--voice`).
  - Unix NDJSON IPC (`ipc.rs`) powering `neuroaxis chat --attach` (`/code`, `/repair`, `/vocoder`), native `neuroaxis-inspector --attach`, **Zero-GPU Web Thinking-Flow Cockpit (`neuroaxis ui`, `0.0 MiB` extra VRAM, `16` Core v3 slots, SSE `/events`, `POST /api/chat`, `POST /api/code`)**, and **`14`-tool JSON-RPC 2.0 MCP proxy (`neuroaxis mcp`)**.

---

### 2.6 Active `512d` Checkpoint Inventory (`data/checkpoints/`, `M122` Permissive Cutover — `1.14 GiB` top-level)

| File | Size | Role & Notes |
|---|---|---|
| `grounding_512d.bpk` | `25.0 MiB` | `512d` `VisionBackbone` + `DefinitionProjector` (WordNet + OpenWordNet-PT + permissive vision) |
| `vision_dual_tower_512d.bpk` | `41.1 MiB` | Primary `VisionDualTowerEncoder` (`10.77M`, 2D-RoPE `256×256 --multi-scale`, `+ .stage1_ijepa.bpk`, `+ .meta.json`) |
| `vision_bind_512d.bpk` | `4.4 MiB` | Additive M60/M60b `VisionBindModule` (native `16×16` fovea `FOVEA_PATCH_DIM=768` + `hub_proj`, `+ .meta.json`) |
| `vision_encoder_512d.bpk` *(fallback)* | `10.1 MiB` | Legacy `SpatialResSeVisionTower` kept temporarily on disk after migrating 5 runtime callers to dual-tower |
| `audio_encoder_512d.bpk` | `11.3 MiB` | Plane-1 `BcResNetAudioTower` (`40×64` log-Mel, SpeechCmd v2 permissive) |
| `audio_env_encoder_512d.bpk` | `31.0 MiB` | Plane-1 `HTS-AT-Tiny` (`8.13M`, `FSD50K` `CC0`/`CC BY`, `permissive_only=true`, `+ .meta.json`) |
| `speech_stream_512d.bpk` | `24.2 MiB` | Streaming `FastConformer-CTC` speech encoder (`M64`) |
| `contextual_text_512d.bpk` | `33.0 MiB` | Plane-1 3-layer `128`-token `ContextualTextEncoder` (`+ .meta.json`) |
| `sense_head_64d.bpk` | `4.1 MiB` | `M118` `64d` late-interaction `SenseHead` (EN + PT WordNet `CC BY 4.0`) |
| `temporal_vision_512d.bpk` | `10.9 MiB` | `M121`/`H6` `SpatialTemporalPredictor` (`2.86M`, 2 TimeSformer blocks over `[4, 64, 320]`, `+ .meta.json`) |
| `fusion_hygiene_512d.bpk` | `1.5 MiB` | `M119` `FusionHygieneAdapter` (`RMSNorm + α_k` gains, branch dropout, `z_shared`/`z_private`, `+ .meta.json`) |
| `tactile_adapter_512d.bpk` | `292 KiB` | `ModalityId("tactile")` force-torque/touch encoder (`M51`) |
| `workspace_jepa_v3_512d.bpk` | `49.3 MiB` | `JEPA-2 Core v3` (`12.91M`, `16` slots, recurrent depth `T∈[1..6]`, M59 factorized; legacy `workspace_jepa_512d.bpk` `18.7 MiB`) |
| `stasis_gate_512d.bpk` | `522 KiB` | Additive M59 `StasisGateModule` (U-barrier stasis calibration) |
| `discourse_director_512d.bpk` | `13.6 MiB` | Detached pure-`512d` `JEPA-2` Discourse Director (`3.55M`, `M109`, `+ .meta.json`) |
| `wernicke_512d.bpk` | `6.2 MiB` | `M98` act/span tagger (`+ .meta.json`) |
| `text_vocoder_512d.bpk` | `229.2 MiB` | `Desktop60M` `BD3-LM` `TextVocoder` (`B=8`, `V=16384`, `M111`-calibrated, `+ .meta.json`, `+ text_vocoder_bpe.json`, `+ 4× 16.1 MiB` `en`/`pt`/`es`/`de` adapters) |
| `code_vocoder_512d.bpk` | `229.2 MiB` | `Desktop60M` `M115` Grammar-Masked `CodeVocoder` (`B=8`, `V=16384`, default profile, `+ .meta.json`, `+ code_vocoder_bpe.json`) |
| `sound_imagination_512d.bpk` | `56.4 MiB` | `M93` non-speech sound imagination (`FSD50K` permissive) |
| `imagination_arm_b_512d.bpk` / `arm_c_ref_512d.bpk` / `motion_lora_512d.bpk` | `43.4` / `49.7` / `0.45 MiB` | `M66`/`M92`/`M94` detached visual & video imagination decoders |
| `voice_{cfm,vocos,expressive_cfm,expressive_vocos,speaker_cfm}_16k.bpk` + `speaker_encoder_192d.bpk` | `102.4 MiB` | `M64`/`M87`/`M88` pure-Rust `16 kHz` `Matcha-TTS + Vocos` neural voice & speaker encoder |
| `rim_specialists_512d.bpk` | `21.6 MiB` | 4-cell Top-2 competitive `RimSpecialistBank` |
| `plausibility_512d.bpk` + `permissive_commonsense_en.tsv` | `5.5` + `33.5 MiB` | Discriminative commonsense scorer (`M53a`, `ATOMIC 2020` + `VG` graphs + WordNet) |
| `output_router_512d.bpk` / `policy_512d.bpk` | `553` / `521 KiB` | Sparse `OutputRouterModule` (`M22`) / `ActiveInferencePolicy` Actor-Critic |
| `{frame_learner,grammar_rules,language_learner}_512d.json` | `153 KiB` | Language-agnostic `GrammarRuleStore` and learner sidecars |

---

## 3. Architectural Decision Record (ADR) Index

Detailed dated A/B measurements and decisions live in [`docs/JOURNAL.md`](JOURNAL.md) (`D-056+`) and [`docs/archive/JOURNAL_PHASES_0_11.md`](archive/JOURNAL_PHASES_0_11.md) (`D-001`–`D-055`); verified paper citations (`R-001`–`R-141`) live in [`docs/REFERENCES.md`](REFERENCES.md).

| ADR / Decision | Scope | Summary of Architectural Choice |
|---|---|---|
| `ADR-001`–`ADR-016` | Phases 0–1 (`M0`–`M9`) | Pure-Rust `burn`+`wgpu` Vulkan stack, language-agnostic `ConceptId`, flat VRAM associative memory, Truncated BPTT JEPA, Top-2 competitive RIMs, bilingual EN/PT `SyntacticFrameLearner`, `ActiveInferencePolicy`, open ontology, `DynamicRimPool`, and sleep neural plasticity. |
| `ADR-017`–`ADR-022` | Phase 2 (`M10`–`M14`) | Symmetric per-modality `InputPipeline`/`OutputPipeline`, nameless perceptual induction + sleep unification, endless `CognitiveRuntime`, real perceptual adapters, Broca + Q&A + CBOR v4, and `SimWorld2D` + UDP `body-bridge`. |
| `ADR-023`–`ADR-029` | Phases 3–4 (`M15`–`M25a`) | IEEE CRC32 WAL (`NMW1`) + Quarantine + `SleepRetentionGate`, `NeuroaxisDaemon` + Unix IPC + MCP, permanent `512d` hub + `Sub-JEPA SIGReg`, continuous discourse + multi-hop reasoning, interleaved curricula, physical `ModalityId("time")`, sparse `OutputRouter`, `ElectricalSignalDecoder`, guarded `InnerVoice`, and $H=3$ quasimetric planner. |
| `ADR-030` (`D-004`–`D-015`) | Phase 5 (`M30`–`M37`) | GPU `topk` + `burn/fusion`, 3-plane mono+stereo audio + zero-retrain `swap-encoder`, causally isolated `AffectModule`, two-plane read-only `50 Hz` System 1 / System 2 + NMI, zero-GPU Web Cockpit (`neuroaxis ui`), AGM belief revision, and `bAbI` Core-4 `100%`. |
| `ADR-031` (`D-019`–`D-031`) | Phases 6–7 (`M28`–`M29`, `M38`–`M46`) | Attract-Repel + ConceptNet 5.7.0 PPMI-SVD (`82k` concepts), Flickr30k/SpeechCmd NegCLIP, `EngineEvalSnapshot` rollback hygiene, `EpisodeRoles` (`bAbI` `99.65%`), 3-plane Text (`ContextualTextEncoder` + `TextDetailBank`), S2 grammar-to-encoder sleep distillation, AMIE+ schemas + `do()`, `i8` `SharedQuantizedSlab` + `K=256` IVF (`127.8 MiB` @ `250k`), native pure-Rust `16 kHz` voice, and live soak certification. |
| `ADR-032` (`D-032`–`D-041`) | Phase 8 (`M47`–`M53`) | Isolated `neuroaxis-mujoco` 3D DMControl + physics playground, 3-tier comparative leaderboard (`Suite I`/`J`), `BcResNetAudioTower` + `SpatialResSeVisionTower` + 3-layer Text (`M50`), multimodal robotics (`LIBERO` + `lerobot_tactile` + V-JEPA), and Frontier MCQ + `LongMemEval`. |
| `ADR-033` (`D-042`–`D-046`) | Phase 9 (`M54`–`M56`) | `2-JEPA` split: `JEPA-1` `MOSAIC` CPU nervous system (`ACT` `H=6`, `Director`, `DAgger`, `HIRO`) + `JEPA-2 Core v3` (`12.91M`, `16` slots, recurrent depth `T∈[1..6]`) + `128`-token Plane-1 text scaling (`D-003` closed). |
| `ADR-034` (`D-044`–`D-050`) | Phase 10 (`M57`–`M58b`) | Native non-AR `BD3-LM` `TextVocoder` & Grammar-Masked `CodeVocoder` (`19.50M` / `+64 MiB` each, Plane-3 Pointer-Copy, whole-body `ExprBody`, zero-hint auto-localized compiler repair `12/12` R1 `pass@1`, `ROCm BF16 + NorMuon` training) wired live across `daemon`, `chat`, `ui`, and `14`-tool `mcp`. |
| `ADR-035` (`D-051`) | Phase 11 (`M59`) | Causal-Geometric `Core v3` controllable/exogenous slot factorization, innovation-kurtosis rare-contact weighting, and additive `StasisGateModule` (`-99.85%` wall-push hallucination, 8/8 `jepa-geom-bench` wins). |
| `ADR-036` (`D-052`, `D-055`) | Phase 11 (`M60`/`M60b`) | Additive `VisionBindModule` (`37`-token `FoveatedTokenizer` = `15.6×` reduction, multiplicative 3-axis `Q/K` `SR-RoPE` + `log_scale`, `APT` entropy saliency, `FoveaTer` adaptive glimpses, `MotionGatedCanvas` `100%` freshness & `100%` static retention, `M=8` Slot Attention → `Core v3`, `SugarCrepe 61.22–61.35%`). |
| `ADR-037` (`D-053`) | Phase 11 (`M61`) | Sleep-time `EpisodicChapter` compression + CRC32 `cold_episodes.cborlog` (`NMC1`) + two-tier IDF-weighted hierarchical episodic recall (`0% -> 100%` evicted autobiographical recall, `0% -> 59.26%` scaled `5,200`-ep `LongMemEval`), full `ARCHITECTURE.md` sync, and `50,000`-epoch live soak. |
| `ADR-038` (`D-056`) | Phase 12 (`M62`) | Language-agnostic `BeliefScope` (`World`/`Agent`/`NestedAgent`), Subjective Logic trust-discounted fusion & asymmetric epistemic vigilance (`R-119`), `DEL`/`SymbolicToM`/`SimToM` observability (`R-114`/`R-115`/`R-118`), non-verbal embodied `BToM` (`R-116`/`R-117`), and explicit metacognitive `SelfModel` (`R-120`, `tom-bench 42.7% -> 100.0%`, `Type-2 AUROC 0.872`, `ECE 0.058`, CBOR v4 compatible). |
| `ADR-039` (`D-057`) | Phase 12 (`M63`) | Query-focused Bayesian `EIG / cost` active causal experimentation (`ABCI`/`Hauser-Bühlmann`/`ACDB`, `SelfModel`/safety-gated `do()` + AGM retraction) & CBOR-persisted `ProceduralSkillLibrary` (`Konidaris` anti-unification + `DreamCoder` compression + `Minton` scale-invariant utility pruning + `Harb` deliberation cost $\eta$, `scientist-bench 33.3% -> 98.6%`, `20.25×` node speedup, `12.90×` match speedup). |
| `ADR-040` (`D-058`) | Phase 13 (`M64`) | Keep `512d` cognitive hub frozen while scaling desktop `TextVocoder` to `Desktop60M` (`60.07M`, `16,384` BPE, `256` ctx, `Fast-dLLM` + word-stutter-guarded `ReMDM`, `ppl 3.27 -> 2.11`), preserving `Compact19M` for `CodeVocoder` (`12/12` R1); add dual-head `FastConformer-CTC` streaming speech (`speech_stream_512d.bpk`), `~8.2M` `Matcha-TTS OT-CFM + Vocos iSTFT` neural voice (`RTF 0.066`, Klatt failover), and live `--cam` + `MeRoPE` + `WorldCrafter` `PoseQueriedCanvas` (`m64-bench 42.9% -> 73.1%`). |
| `ADR-041` (`D-059`) | Phase 13 (`M65`) | Retire final `25%` (`4/4 = 100%`) of legacy EN/PT surface tables into `GrammarRuleStore`, add `VecMap` CSLS + `CVCL`/`MUVE` perceptual pivots + `Morfessor` MDL morphology + `Riedel`-gated induction (`l3_immersion.rs`, `95.0%` on ES/DE), and persist grammar/learner sidecars in `session.rs`. |
| `ADR-042` (`D-060`) | Phase 13 (`M65b`) | Enforce physical `data/train/` vs. `data/eval/` isolation (`download_{train,eval}_data.sh`, `resolve_{train,eval}_*`, `eval_only` loaders, `Flickr30k` train curriculum replacing `coco_val2017`); generalize generator/decoder/discourse/vocoder/ConceptNet/OMW/memory/shadow-reader into pure data-driven `GrammarRuleStore` + CBOR `learned_morphology_suffixes`; add modular `train-language --lang <TAG>` (zero `.bpk`/session writes unless `--session`) and pre-quarantine automatic online sleep immersion. |
| `ADR-043` (`D-126`–`D-127`) | `M122` Cutover | Unified v1.0 100% permissive reboot (`0` violations under `cargo xtask audit-licenses`, `1.14 GiB` `data/checkpoints/`): 2D-RoPE multi-scale `VisionDualTowerEncoder` (`256×256`), native `16×16` fovea + `hub_proj`, `SpatialTemporalPredictor` (`IntPhys 2 h=1 52.0% > 49.0%`, `h=2 52.5% > 50.8%`), `CodeVocoder Desktop60M` default (`fail-closed` CLI), and 5 runtime callers migrated off legacy `vision_encoder_512d.bpk`. |

---

## 4. Verified Phase 11–12 Benchmark Snapshot (`M63`)

All evaluations are strictly leak-free (`EngineEvalSnapshot` rollback between suites; zero held-out `COCO`, `SugarCrepe`, `WiC`, `ESC-50 Fold 5`, or `SpeechCmd` test/val training overlap).

- **Core Health & Suites A–J:** `Composite 100.0 / 100.0` · `0` regressions · `COCO R@10 = 47.0%` · `SugarCrepe (n=740, unseen) = 61.35%` · `ESC-50 Fold-5 = 64.5%` · `SpeechCmd v2 = 91.1% / 93.1%` · `SimLex-999 EN/PT = 0.512 / 0.488` · `WiC = 55.5%` · `FAIR bAbI All-20 = 99.65%` · `Ripple-Revision = 100%` · `Continual BWT = +0.0%` · `AMIE+ Schemas 2h/3h/do = 100%` · `DMControl Suite H = 662.1 / 1000` (`walker 784.6 @ 100k`) · `LongMemEval(500) R@5 = 81.7%` (`KU 76%`, `TR 79%`, `ABS 57%`) · `LIBERO + tactile` `dt1 = 0.950`, `qm = 90.4%`, `tac = 0.995` · `TextVocoder` `vocoder-demo` ALL 5 ACTS PASS (`ppl 3.27`) · `CodeVocoder` `code-synth-demo` `12/12 (100.0%)` strict R1 `pass@1`.
- **M59 (`jepa-geom-bench --compare`, 8/8 improved):** `distractor_leak_r2 0.402 -> 0.291`, `ctrl_clean_clutter_cos 0.929 -> 0.988`, `exogenous_retain_r2 0.607 -> 0.883`, `libero_contact_dt1 0.211 -> 0.884`, `wall_hallucinated_progress 1.215 -> 0.002 (-99.85%)`, `raw_wm_stall_rate 100% -> 75%`, `core_anchor_cos = 0.9951`.
- **M60 / M60b (`vision-bind-bench --compare`, all probes improved):** `bind_swap 52.0% -> 77.8%`, `spatial_rel 51.5% -> 64.9%`, `count 41.2% -> 99.6%`, `384px small_obj 10.0% -> 70.8%` (`15.6×` token reduction), `APT grayscale 0.0% -> 100.0%`, `FoveaTer cluttered 8.3% -> 67.5%` (`1.61` easy vs `2.69` cluttered glimpses), `dyn_fresh 8.3% -> 100.0%`, `static_retain 0.0% -> 100.0%`, `canvas_rms_max = 1.000`, `SugarCrepe 61.22% / 61.35%`.
- **M61 (`episodic-mem-bench --compare`, `6,000` eps / `ring_cap = 2,048`):**
  - Evicted Early/Mid Concept Recall: **`0.00% -> 100.00% (+100.00 pp)`** (`recent = 100.0%`)
  - Evicted `HowLongAgo` QA / Temporal Before+After / Semantic Vector R@5 / Cold Disk Reload: **`0.00% -> 100.00% (+100.00 pp)`**
  - Scaled `5,200`-Episode Real `LongMemEval` (100% evicted past `2,048` ring, `n = 54`): `lme_scaled_evicted_r5` **`0.00% -> 59.26%`**, `KU` **`0.00% -> 80.00%`**, `TR` **`0.00% -> 70.00%`**
  - Footprint & Speed: `988` chapters covering `3,952` evicted episodes at **`590.5 B` RAM/evicted episode**, `11.35 MiB` CRC32 cold archive, **`0.874 ms`** mean query.
- **M61 `50,000`-Epoch Live Soak (`soak-live --epochs 50000 --items-per-source 80 --ring-cap 256 --vocoder --code-vocoder`):** **`50,173` epochs in `222.75 s`** (`steady_step = 3.51 ms`), **`109` sleep cycles**, **`67` episodic chapters (`589` evicted)**, `s1_ticks = 11,041`, `jepa1_ticks = 10,044`, `cockpit_sse = 49,995` (`0.0 MiB` extra VRAM), `chat_ok = 4/4` (`TextVocoder`), `code_ok = true` (`CodeVocoder` over `POST /api/code`), `RSS` flat post-warmup (`803.9 -> 831.9 MiB`, `0.0 MiB` drift over final `15k` epochs), `VRAM 19.47 -> 20.66 MiB (+1.19 MiB)`, **`0` rollbacks**, **`0` NaN/Inf** across `115` metrics rows, `reload_verified = true` in `0.20 s`.
- **M62 (`tom-bench --compare`, `500` adversarial items in `0.003 s`, zero `.bpk` writes):** `ToMi (1st/2nd/reality/memory)` **`25.0% -> 100.0%`**, `Ullman (trans/copres/told/opaque_fb)` **`75.0% -> 100.0%`**, `ExploreToM (3–4 agent partial-obs + peeks)` **`25.0% -> 100.0%`**, `Epistemic Vigilance (dual/abstain/trust/dict)` **`25.0% -> 100.0%`**, `Non-Verbal BToM` **`50.0% -> 100.0%`**, `SelfModel` `offline_honesty` **`62.5% -> 100.0%`**, `stale_abstain` **`50.0% -> 100.0%`**, **`Type-2 AUROC 0.500 -> 0.872`**, **`10-bin ECE 0.213 -> 0.058`**, Overall **`42.7% -> 100.0% (+57.3 pp)`**.
- **M63 (`scientist-bench --compare`, `0.049 s`, zero `.bpk` writes):** `Causal Disambig (n=80)` **`50.0% -> 95.0%`**, `EIG steps 11.70 vs rand 14.37`, `safety 100.0%`, `agm_retract 98.3%`, `dict_prot 100.0%`, `Unseen Compositional Skill Transfer (n=80)` **`0.0% -> 100.0%`** (**`20.25×` node speedup**, `20.7%` deliberation savings), `Minton Utility Pruning (n=60)` **`junk_pruned = 100.0%`**, **`match_speedup = 12.90×`**, **`post_prune_solve = 100.0%`**, Overall **`33.3% -> 98.6% (+65.3 pp)`**.
- **Workspace Test & Lint Gate:** `0` Clippy warnings (default + `--features mujoco`), **`419/419` default + `425/425` `--features mujoco` tests PASS**.

---

## 5. Known Quirks, Honest Ceilings & Active Next Frontiers

| Area | Current Status / Honest Ceiling | Planned Milestone |
|---|---|---|
| **Perceptual Pre-Training Scale Ceiling** | Remaining gap vs. Same-Budget Top-1 on `COCO R@10` (`47.0%` vs `78.4%`), `ESC-50` (`64.5%` vs `~92%`), `SugarCrepe` (`61.7%` vs `81.4%`), and `WiC` (`55.5%` vs `~68%`) reflects compact scratch pre-training scale (`29k` Flickr30k, `1.6k` ESC-50, `60k` SimpleWiki) rather than architecture. | Optional `M50b` data scale-up |
| **Natural Dialogue, Continuous Speech, Neural Voice & Live Camera** | **Completed (`D-058`):** `Desktop60M` `TextVocoder` (`val_ppl 2.11`), `FastConformer-CTC` streaming speech (`66.6%`, `1-CER 76.4%`), `Matcha-TTS + Vocos` `NeuralVoice` (`MCD 16.93 dB`, `RTF 0.066` w/ Klatt failover), live `--cam` + `MeRoPE` + `WorldCrafter` (`100%` revisit). Remaining honest ceiling: multi-speaker cloning and long-form noisy ASR WER. | **Completed (`Phase 13 — M64`)** |
| **Real-World L3 Immersion, Table Retirement & Physical Data Split** | **Completed (`D-059`–`D-060`, `ADR-041`–`042`):** `4/4 (100%)` legacy EN/PT surface tables retired into `GrammarRuleStore`; ES/DE immersion (`l3-immersion-bench 95.0%`); physical `data/train/` vs. `data/eval/` isolation; modular `train-language --lang <TAG>` & pre-quarantine auto sleep immersion. Remaining honest ceiling: DE Plane-1 text encoder accuracy (`25%`) vs. S2 (`100%`). | **Completed (`Phase 13 — M65` / `M65b`)** |
| **Detached Visual/Video Imagination Renderer (`D-JEPA`)** | Native multimodal outputs cover Text, Code, Voice, and Motor, but not yet latent-to-pixel visual/video rendering (`R-009`, `R-099`); `Atlas` World Model (`arXiv:2612.12474`) & rollout-forcing audits already completed (`D-054`, `R-106`–`R-113`). | **Phase 13 — M66** |
| **Unified `136.5M` Serial Broca, Brain-Like Code Eye & Legacy `BD3-LM` Vocoder Sunset (`D-159`, `D-160`)** | Replaced both legacy `60M` parallel-diffusion `BD3-LM` vocoders (`TextVocoder` & `CodeVocoder`, 8 modules deleted, `~522.8 MiB` `.bpk` ready for post-merge removal) with **one** unified `136.5M` `ThoughtRealizerPrefixLM` (`CpuQ8`, `147.0 MiB`, **`0.0 MiB` VRAM**) + 3-layer Language-Zero Structural Eye (`code_eye.rs`) + `16`-slot foveated `CodeBrain` (`code_brain.rs`) + `CodeRealizerPipeline` (`code_sandbox.rs`). `bench realizer` **12/12 PASS** (`97.5%/97.5%`, `76.0 ms/sent`, `CF/Jabber 100%`); `bench brain-code --strict-gates` **ALL_PASS** (`100%` loc, `13/13` multi-file, `16/16` Code-Jabber, `23/24` polyglot, `149.1 ms/hunk`); `eval` **`100.0/100.0`**. | **Completed (`M126` `D-159`, `M134` `D-160`)** ([`PLAN_M126`](PLAN_M126_SERIAL_REALIZER.md), [`PLAN_M134`](PLAN_M134_BRAIN_CODE_AND_VOCODER_SUNSET.md)) |
| **Two-Stream Modular Dorsal-3D Depth, 6-DoF Ego-Motion & 3D Object-File Physics (`D-157` revising `D-155`)** | `M133b` (`D-152`) reached `55.8%` (`v9b 56.6%`, `Fixed 62.7%`) on `IntPhys 2 Main`, stalling on moving cameras due to flat 2D warping and 2D-only `(xy, vel_xy)` slots. Rather than risking semantic-vs-geometric gradient tug-of-war or breaking `93.5 MiB` of `ImaginationRenderer` decoders with a `35M` `5→1` monolith (`R-352`, `R-355`), `M136` keeps Ventral `vision_dual_tower_512d.bpk` (`10.77M`) and Active Fovea `vision_bind_512d.bpk` (`4.4 MiB`, `15.6×` reduction) frozen, upgrades Dorsal `LivePhysicsWorldState` (`~8.4M` `dorsal_3d_physics_512d.bpk`) with multi-scale `DepthHead (1/Z, sigma_t)` + `Pose6DHead` (6-DoF feeding `PoseQueriedCanvas`) + `PersistentSlotState3D (xyz, vel_xyz)` trained via hybrid permissive RGB-D/Pose GT + self-supervised `Monodepth2`/`SC-SfMLearner` reprojection, purges all 2D camera/VoE heuristics in `physics_slots.rs`, and retires only redundant 2D `temporal_vision_512d.bpk` (`-10.9 MiB`). | **`M136`** ([`PLAN_M136`](PLAN_M136_UNIFIED_3D_VISION_PHYSICS.md)) |
| **Pure-CPU `ConceptARC` Closure (`D-155`)** | `M129i` (`D-153`) cleared `open-visual` (`91.7%`), `cross-group-12v4` (`48.3%/56.7%`), and `ws_jepa_full > flat` on both splits (`10×` faster), but remained Honest Partial on `stratified-50-50` (`38.8%/42.5%` vs `45%/50%`) and `--no-bootstrap-accelerator` (`22.9%` vs `25%`). `M129j` closes both purely on CPU (`$0` GPU) via closed-loop execution-guided step-by-step `JEPA-2` search (`R-294`/`R-295`/`R-327`), multi-step subgoal factoring (`R-328`), 4 universal micro-atoms (`21 → 25`), and multi-object Helmholtz Dream/Play. | **`M129j`** ([`PLAN_M129J`](PLAN_M129J_CONCEPT_ARC_CLOSURE.md)) |

---

## 6. Living Document Changelog

| Date | Phase / Milestones | Summary |
|---|---|---|
| 2026-12-09 | **Phases 0–2 (`M0`–`M14`)** | Pure-Rust `burn`+Vulkan foundation, WordNet+CIFAR grounding, VRAM associative memory, Truncated BPTT JEPA, Top-2 RIMs, bilingual EN/PT `SyntacticFrameLearner`, `ActiveInferencePolicy`, open ontology, `DynamicRimPool`, sleep neural plasticity, nameless perceptual unification, `CognitiveRuntime`, real perceptual adapters, Broca + Q&A + CBOR v4, and `SimWorld2D` + UDP `body-bridge`. |
| 2026-12-09–10 | **Phases 3–4 (`M15`–`M25a`)** | CRC32 WAL (`NMW1`) + Quarantine + `SleepRetentionGate`, `NeuroaxisDaemon` + Unix IPC + MCP, permanent `512d` hub + `Sub-JEPA SIGReg`, continuous discourse + multi-hop reasoning, interleaved curricula, physical `ModalityId("time")`, sparse `OutputRouter`, `ElectricalSignalDecoder`, guarded `InnerVoice`, and $H=3$ quasimetric planner. |
| 2026-12-10–12 | **Phases 5–7 (`M28`–`M46`)** | GPU `topk` + `burn/fusion`, 3-plane audio + zero-retrain `swap-encoder`, causally isolated `AffectModule`, `50 Hz` read-only System 1 / System 2, zero-GPU Web Cockpit (`neuroaxis ui`), AGM belief revision, Attract-Repel + ConceptNet 5.7.0 (`82k` concepts), Flickr30k/SpeechCmd NegCLIP, `EngineEvalSnapshot` eval hygiene, `EpisodeRoles` (`bAbI 99.65%`), 3-plane Text, S2 grammar sleep distillation, AMIE+ schemas + `do()`, `i8` `SharedQuantizedSlab` + `K=256` IVF (`127.8 MiB` @ `250k`), pure-Rust `16 kHz` voice, and live soak certification. |
| 2026-12-12–13 | **Phases 8–9 (`M47`–`M56`)** | FFI-isolated `neuroaxis-mujoco` DMControl (`662.1/1000`, `walker 784.6 @ 100k`) + 3D physics playground, 3-tier comparative leaderboard (`Suite I`/`J`), `BcResNet` Audio + `Haar-ResSE` Vision + 3-layer Text (`M50`), `LIBERO` + tactile + `V-JEPA` (`M51`), Frontier MCQ + `LongMemEval` (`M52`–`M53`), `JEPA-1` `MOSAIC` nervous system (`M54`), `JEPA-2 Core v3` `16`-slot recurrent depth (`M55`), and `128`-token Plane-1 text scaling (`M56`). |
| 2026-12-13–14 | **Phase 10 (`M57`–`M58b`, `D-047`–`D-050`)** | Native non-AR `BD3-LM` `TextVocoder` (`ROCm BF16 NorMuon`, `ppl 3.27`, `100%` Plane-3 copy) and Grammar-Masked `CodeVocoder` (`12/12 = 100.0%` strict R1 `pass@1` whole-body synthesis & zero-hint auto-localized repair), wired live across `daemon`, `chat`, zero-GPU `ui` (`16` slots + `POST /api/code`), and `14`-tool `mcp`. |
| 2026-12-14–15 | **Phase 11 (`M59`–`M61` + `M60b`, `D-051`–`D-055`)** | **M59:** Causal-geometric `Core v3` slot factorization + `StasisGateModule` (8/8 `jepa-geom-bench` wins, `-99.85%` wall-push hallucination). **M60/M60b:** Active foveated vision (`15.6×` token reduction, multiplicative 3-axis `SR-RoPE`, `APT` entropy saliency, `FoveaTer` adaptive glimpses) + `MotionGatedCanvas` (`100%` freshness / `100%` static retention) + `M=8` Slot Attention (`vision_bind_512d.bpk`, `small_obj 10% -> 70.8%`, `bind_swap 52% -> 77.8%`). **M61:** Sleep-time `EpisodicChapter` compression + CRC32 `cold_episodes.cborlog` (`0% -> 100%` evicted recall, `0% -> 59.26%` `5,200`-ep `LongMemEval`), full `ARCHITECTURE.md` sync, and `50,000`-epoch extended live soak certification. |
| 2026-12-15 | **Phase 12 (`M62`–`M63`, `D-056`–`D-057`, `R-114`–`R-131`)** | **M62:** Pure-Rust non-LLM Theory of Mind (`EpistemicWorldState` DEL/SymbolicToM/SimToM), Subjective Logic Epistemic Vigilance, non-verbal embodied `BToM`, and explicit metacognitive `SelfModel` (`tom-bench 42.7% -> 100.0%`, `Type-2 AUROC 0.872`, `ECE 0.058`). **M63:** Active EIG causal experimentation (`ABCI`/`Hauser-Bühlmann`/`ACDB` + AGM retraction) & CBOR-persisted `ProceduralSkillLibrary` (`Konidaris`/`DreamCoder`/`Minton` pruning/`Harb` deliberation cost $\eta$, `scientist-bench 33.3% -> 98.6%`, `20.25×` node speedup, `12.90×` Minton match speedup, `410/410` + `416/416` tests PASS). |
| 2026-12-15 | **Phase 13 (`M64`, `D-058`, `R-109`, `R-112`, `R-132`–`R-141`)** | **M64:** Desktop-scale `60.07M` `BD3-LM + Fast-dLLM + ReMDM` `TextVocoder` (`16,384` BPE, `256` ctx, `val_ppl 3.27 -> 2.11`, `EN sem_cos 0.676 -> 0.805`, `vocoder-demo` ALL 5 ACTS PASS; `Compact19M` preserved for `CodeVocoder` `12/12` R1), `FastConformer-CTC` `StreamingSpeechEncoder` (`8.0% -> 66.6%`, `1-CER 76.4%`, `oov_span 61.7%`), `Matcha-TTS OT-CFM + Vocos` `NeuralVoice` (`MCD 37.95 -> 16.93 dB`, `RTF 0.066`, Klatt failover), & live `--cam` + `MeRoPE` + `WorldCrafter` `PoseQueriedCanvas` (`revisit 2.7% -> 100%`, `GET /api/camera/frame` `0.0 MiB` VRAM); `m64-bench 42.9% -> 73.1% (+30.1 pp)`, `419/419` + `425/425` tests PASS. |
| `2026-12-15` | **Phase 13 (`M65`, `D-059`, `ADR-041`, `R-142`–`R-150`)** | **M65 (`ADR-041`):** Retired final `25%` (`4/4 = 100%`) of legacy EN/PT surface tables in `discourse.rs` into `GrammarRuleStore` (`ClauseConnectiveRule`, `PronounRule`, `ConjunctionRule`, `DummyCopulaRule`, `DeterminerRule`, `NegationCueRule`, `QuestionSchemaRule`, `MorphologySuffixRule`), upgraded `LanguageSelfLearner` with perceptual-vector pivots (`CVCL`/`MUVE`), variance-whitened iterative `VecMap` symmetric-CSLS (`R-142`), and `Morfessor` MDL morphology (`R-146`), and added zero-hardcoded `l3_immersion.rs` (`FCG` distributional + `Mintz`/`Riedel`-gated induction) validated on real Spanish & German Wikipedia (`56,225` train sents) + `ESC-50` Folds `1–4` audio pivots (`l3-immersion-bench 24.7% -> 90.1% [+65.4 pp]`, `100%` EN/PT retention, `423/423` + `429/429` tests PASS, `Composite 100.0 / 100.0`). |
| 2026-12-16 | **Phase 13 (`M65c`, `D-061`)** | **M65c:** Suite J in-/out-of-ontology diagnostic (relational-path criterion) + leaderboard footprint column + MMLU-Pro + OpenAI-compatible `/v1/chat/completions` & `/v1/embeddings` on `neuroaxis ui`; extended `neuroaxis-mujoco` tasks (approximate scenes); opt-in CC3M/Visual Genome vision loaders (COCO-val dHash de-dup) with automatic `data/checkpoints_prev/` backups (Stage-1-only run did not improve COCO/SugarCrepe, see `D-061`). `428` default workspace tests PASS. |
| 2026-12-15 | **Phase 13 (`M65b`, `D-060`, `ADR-042`)** | **M65b (`ADR-042`):** Physically separated `data/train/` and `data/eval/` via hardlinked zero-leak split scripts (`Flickr30k` train curriculum replacing `coco_val2017`, `eval_only` loaders, dynamic `*_<lang>.jsonl` discovery); removed residual EN/PT behavior hardcoding across `generator`/`speech_decoder`/`discourse`/`vocoder`/`conceptnet_hydrate`/`neuroaxis-memory`/`daemon` via `GrammarRuleStore` (`NounModifierOrderRule`, `StatusPhraseRule`) & CBOR `learned_morphology_suffixes`; added modular CPU-only `train-language --lang <TAG>` (zero `.bpk`/session mutation), pre-quarantine automatic online sleep immersion, and full `EngineEvalSnapshot` rollback audit (`428/428` default + `434/434` `--features mujoco` tests PASS, `l3-immersion-bench 95.0%`, `Composite 100.0 / 100.0`). |
| `2026-12-25` | **`M122` Reboot (`D-126`–`D-127`, `ADR-043`)** | **M122:** Completed 100% permissive from-scratch reboot (`H1`–`H10`, `28` final jobs: `6h 04m 18s` Colab `A100-SXM4-80GB` + `2h 36m 23s` Strix Halo `8060S` = `8h 40m 41s`, `~6h 15m` wall-clock, `1.14 GiB` checkpoints, `0` license violations). `eval --full Composite 100.0`, `m120 COCO R@10 43.0%`, `m117 FSD50K 57.4%/71.2%`, `m91 IntPhys 2 h=1 52.0% > 49.0% / h=2 52.5% > 50.8%`, `m85 210/210`, `m115 54.3% Pass@1`, `642/642` tests PASS. |
| `2026-12-27` | **`M133b` (`D-152`)** | **M133b:** Upgraded `SlotPhysicsWorldModel` (`v11`, `6.27M`, `K=16` = `6` FG + `10` BG, dual-timescale `obs_slots`/`obs_xy`, inertial coasting, `w-4..w` occlusion tape, 4-negative contrastive VoE hinge, `800` 3D pinhole z-buffer shards, `B=32` bidirectional parallax-aligned VoE). All 4 val gates hit highs (`val_cos=0.8318`, `val_pred_l1=0.3036` vs `copy 0.3679`/`warp 0.3548`, `active=15.86`, `cf_acc=99.4%`); blind `IntPhys 2 Main` (`394` pairs) beat all 3 zero-model controls at both `fps=3` (`55.8%`, `v9b 56.6%`) and `fps=2` (`53.6%`, `slot_xy 53.6%`) with all 4 principles `> 51.2%` (Honest Charter Partial). |
| `2026-12-27` | **`M129i` (`D-153`)** | **M129i:** `9.5×–14.4×` deterministic CPU speedup (`par_map_deterministic`, `Arc<HashMap>`, `RootSegCache`, `ObjectGraphHost::reset`), `21`-atom `g.bg`-invariant `VisualMicroOp` micro-kernel (`2×2` opening, masked per-component slide, `1×1` swatch & fixed-span count bars), behavioral equivalence clustering (`R-323`), `4`-slice Round-2 Helmholtz L2 auto-discovery (`dream_L1=10`, `dream_L2=7`, `M67=0`), pure unfolded MDL + anti-`Conn4`-bias gating, and skill-guided residual chaining. `open-visual` **`91.7% > 87.5% flat` (`370.4 ms`)**; `ConceptARC cross-group-12v4` **`48.3%/56.7% > 47.5% flat`** (`+2.50 pp > ws_no_jepa`); `stratified-50-50` **`38.8%/42.5% > 38.3%/40.8% flat` (`-0.1%` nodes, `10.1 s`)**; `--no-bootstrap-accelerator` **`22.9%` (`3.95×` vs `D-149`)**; `765/765` tests, `8/8` regression benches, `Composite 100.0/100.0` (Honest Charter Partial). |
| `2026-12-27` | **`M135` (`D-154`)** | **M135:** Integrated `LivePhysicsWorldState` (`Arc`-shared `SlotPhysicsWorldModel` + `PhysicsStaticGrids`, camera-compensated VoE, `obs_mass`-relative coasting, epistemic trigger) and strictly lazy `LiveVisualConceptReasoner` (persistent `HybridVisualHost` arena replacing `NullProgramHost` in Sleep, strict `M67` quarantine, unfolded `ThoughtIR` + ASCII render) directly into `CognitiveEngine` (`EngineEvalSnapshot` rollback) and `NeuroaxisDaemon::start`. Both `m135_*` live integration tests PASS (`wake_admitted=1, dream_L1=10, dream_L2=7, max_lvl=3, m67=0`; `voe_imp=0.0098 vs 0.0025`, `coasting=3..5`, `think_steps=1->4`), `767/767` tests, `clippy 0`, `audit-licenses 0`, `Composite 100.0/100.0`. |
| `2026-12-28` | **`M126` (`D-158`)** | **M126 (Stage A — 12/12 Gates PASS):** Implemented pure-Rust `Burn` `ThoughtRealizerPrefixLM` (`136.5M`, GQA `12Q/4KV`, `max_seq_len=2,048` 1D-RoPE, `r=8..16` LoRA packs, Space-Decoupled `16,384` polyglot+code BPE), Content-Given Stage-1 (`val_loss=1.4245`), `Qwen/Qwen3-14B` (`Apache-2.0`) distilled + balanced Stage-2 `v5` with frozen spherical `ABTT k=2` embeddings (`val_loss=0.1239`, five-nines parity), Levelt `k=1` deterministic repair, and AVX2-FMA fused 16-core adaptive-spin `CpuQ8` (`147.0 MiB`, `0.0 MiB` VRAM). `m126-realizer-v1`: **`faithful=97.5%`, `fluent_faithful=97.5%`**, `pol_inv=0`, `gib=0`, `extra_ent=0`, **`CF-Parity=100%/100% (0.00pp)`**, **`Jabber-Parity=100%`**, `tom_prose_comp=77.8%`, **`143.4 ms/sent`**, `zero_mem_writes=true`. Wired `--realizer-ckpt` into `bench realizer`, `chat`, and `daemon.rs`. |
