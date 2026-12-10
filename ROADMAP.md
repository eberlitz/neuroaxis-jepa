# `noema` Roadmap — Building in Conceivable Milestones

This roadmap organizes the development of `noema` into **four phases** of verifiable milestones:

- **Phase 1 — Cognitive Core & Plasticity (Milestones 0–9)** *(Completed)*: proved the architecture in pure Rust + Vulkan on Strix Halo, WordNet dictionary + 256d visual grounding, VRAM for 100k+ concepts, JEPA with VICReg/BPTT, competitive RIM specialists with dynamic neurogenesis during sleep, self-supervised bilingual acquisition (`en` + `pt`), *Active Inference* policy, EEG Inspector, open ontology, and continuous neural plasticity during sleep.
- **Phase 2 — Open Multimodal Mind, True Continuous Loop & Output Pipelines (Milestones 10–14)** *(Completed)*: aligns the system completely with your architectural vision — grammar/lexicon as a training accelerator (not a permanent crutch), **one dedicated input pipeline per modality** following the same 4-stage design (text, image, video, audio, motor, sensors) with **automatic induction of nameless concepts** unified only during sleep, an **endless internal loop** feeding **decoupled output pipelines**, Broca speech + Q&A, and a closed 2.5D sensorimotor environment (`SimWorld2D` + `UdpSensorMotorBridge`).
- **Phase 3 — Robust Foundation for Continuous Multimodal Teaching & "Big Brain + Hands" (`512d`, Milestones 15–20)** *(Milestones 15–19 Completed · Milestone 20 Planned)*: hardens long-running incremental storage, noise quarantine, multi-sleep rollback safety, and a local 24/7 background daemon (`noema daemon` + live IPC attach for `noema-inspector` / `noema chat`) first on `256d`, then promotes the permanent latent space once cleanly to **`512d`** (keeping total `noema` VRAM at **`~1.5–3 GiB`** so a local coding LLM fits alongside on Strix Halo's `32 GiB` VRAM) paired with real pure-Rust neural Vision/Audio encoders, paragraph/coreference/technical-text/diff comprehension, multi-clause Broca speech, resumable multimodal internet curricula (text + photos + audio + optional AST accelerator), and hierarchical multi-step goal planning (`H > 1`) with an external LLM coding agent bridge.
- **Phase 4 — Multi-Decoder Output Routing, Hardware/LLM Decoders & Guarded Inner Voice (`512d`, Milestones 21–23)** *(Planned)*: adds a dedicated sparse `OutputRouter` head (preserving the full `512d` SIGReg JEPA vector as payload rather than carving selector bits out of it) feeding swappable downstream decoders — bounded electrical/hardware signal decoders, an external fine-tuned LLM "Talker" bridge, and a source-tagged `ModalityId("inner_voice")` phonological feedback loop with strict anti-hallucination and sleep-inhibition guards.

---

## Milestone 0 — Vertical Foundation & Hardware Loop *(Completed)*
- **Goal:** Prove the complete end-to-end architecture in **pure Rust + `burn` (Vulkan/`wgpu`)** on the **AMD Radeon 8060S (Strix Halo)** iGPU.
- **Deliverables:**
  - Cargo workspace (`noema-core`, `noema-memory`, `noema-workspace`, `noema-cli`) with `jobs = 4` to protect system RAM.
  - Language-agnostic concept identifiers (`ConceptId`) decoupled from surface words (`LanguageTag`).
  - `AssociativeMemory` with online Hebbian graph + *Modern Hopfield* episodic buffer + initial English seed lexicon with definitions, POS, and visual prototypes.
  - `WorkspaceModel` (multi-slot Global Workspace stabilized with `LayerNorm` + JEPA latent predictor) trainable with `Autodiff` on the Vulkan GPU.
  - `SyntacticLocationSpecialist` (zero-shot induction of unknown locations) and `MultimodalLanguageSpecialist` (cross-lingual binding of Portuguese `"praia"` via visual prototype).
  - CLI `noema doctor` and `noema demo` + cognitive invariant test suite.

---

## Milestone 1 — Real Lexicon & Multimodal Grounding Pipeline *(Completed)*
- **Goal:** Replace the seed mini-lexicon with a full real dictionary (Princeton WordNet 3.0) grounded in real images (CIFAR-100).
- **Deliverables:**
  1. Crate `noema-ingest`: download and streaming parser for **WordNet 3.0** (`117,659` synsets, definitions, `lex_filenum`, semantic pointers, and morphological exception tables) and **CIFAR-100 Binary** (`50,000` training images + `10,000` test images), with deterministic 1-to-1 alignment of the 100 visual classes to WordNet noun synsets.
  2. Crate `noema-grounding`: single shared convolutional `VisionBackbone` (`Conv2d` + `GroupNorm` + residual blocks) + `DefinitionProjector` (lemmas, glosses, POS, and semantic category) projecting both into the same **`256d`** space via dual contrastive **InfoNCE** loss on the Radeon 8060S.
  3. Full hydration (`hydrate_grounded_memory`) loading ~`4,000` real WordNet concepts, hypernymy/meronymy synapses, and visual prototypes into `AssociativeMemory(256)` for the continuous `grounded-demo` loop.
- **Success criteria:** Top-5 > 60% on unseen validation images (`test.bin`) and lemma-masked definitions, plus `grounded-demo` running in `256d` on real photos.

---

## Milestone 2 — VRAM Associative Memory (32 GiB) & "Sleep" Consolidation *(Completed)*
- **Goal:** Scale from dozens to **100,000+ concepts** and episodes taking advantage of the Strix Halo's **32 GiB of VRAM**.
- **Deliverables:**
  1. `AssociativeMemory` refactored with flat `[N * dim]` embeddings, row-indexed synapses, episodic traces (`EpisodicTrace`) with *prediction surprise*, and morphosyntactic disambiguation (`resolve_lexeme_with_hint`, resolving `"walked"` directly to the motion verb `walk`).
  2. `VramMemoryIndex` in `noema-workspace` holding **`100,010` concepts (`100.67 MiB`)** and the Modern Hopfield buffer in Radeon 8060S VRAM (`1.987 ms`/batch `Q=8`, **`4,026 queries/s`**) with single-pass fused GPU→CPU readback in `CognitiveEngine`.
  3. **Homeostatic scaling** (`apply_homeostasis`), symmetric pruning (`max_deg` reduced from `671` to `48`), and **offline consolidation ("sleep")** on `SensoryInput::Idle` sequences (`ConsolidateSleep`), validated in `bench-vram --concepts 100000 --epochs 100` with mean latency of **`2.014 ms`** per epoch (`p95 = 1.671 ms`) and **4 sleep cycles**, plus Act 5 in `grounded-demo`.

---

## Milestone 3 — Self-Supervised World Model Training (JEPA) *(Completed)*
- **Goal:** Train the multi-slot temporal loop of the Global Workspace on long narratives and visual sequences without representation collapse.
- **Deliverables:**
  1. Multi-scale `WorkspaceModel` (symmetry-broken `slot_embed`, `keep_bias` from `-0.4` to `+2.0`, L2-normalized `pred_next` head, and slow `context_state` head + `.bpk` checkpoints).
  2. Pre-normalization **VICReg** regularization (variance + cross-dimension covariance and inter-slot Gram orthogonality) with **truncated BPTT** (`chunk_len = 8`, `slots.detach()`) in `crates/noema-workspace/src/world_model.rs`.
  3. Subcommand `noema train-jepa` (`320` training episodes + `80` validation with WordNet + unseen CIFAR-100, saving `workspace_jepa_256d.bpk` automatically loaded in `grounded-demo`): validated loss drop (`val_pred 1.0183 -> 0.5260`, `val_ctx 0.9669 -> 0.3642`), zero collapse (`slot_cos = 0.088`), and retention of `kitchen`/`beach`/`sea` across `10–30` consecutive epochs with scene switching (`21/21` tests passing and `2.342 ms`/epoch with 100k concepts in VRAM).

---

## Milestone 4 — Competitive Specialists (RIMs) & Broad Zero-Shot Induction *(Completed)*
- **Goal:** Evolve the existing specialists into independent neural modules (*Recurrent Independent Mechanisms*) competing via sparse Top-$k$ attention over Workspace slots.
- **Deliverables:**
  1. `RimSpecialistBank` in `crates/noema-workspace/src/rim.rs` with 4 independent cells without weight sharing (**`SyntacticRelational`**, **`SpatialVisual`**, **`CausalTemporal`**, **`SurpriseDetector`**), neural key-value routing + modality priors, Top-2 masking entirely in GPU tensors (zero intermediate *readback*), strict state freezing for losing specialists, and sparse attention among winners + `.bpk` checkpoints.
  2. Bidirectional morphosyntactic disambiguation and multi-category zero-shot induction for **`Location`**, **`PhysicalObject`**, **`Action`**, and **`Property`** combining compositional patterns with multimodal visual cues (`specialists.rs` + `hydrate.rs` guarded against closed-class WordNet homographs).
  3. Integration into `CognitiveEngine` with packed `[7, dim]` upload + single fused readback (`3.471 ms`/epoch with **`100,069`** concepts in VRAM), `train-rim` in the CLI, and multi-category Act 3 in `grounded-demo`: **`val_top2 = 100.0%`**, balanced usage `[33%, 17%, 25%, 25%]`, and **`40/40 (100.0%)`** zero-shot accuracy on 40 unseen syntactic frames over 256d WordNet (`cos = 0.842`; `28/28` tests passing).

---

## Milestone 5 — Full Second-Language Acquisition Curriculum (Portuguese) & Syntactic Frame Learner *(Completed)*
- **Goal:** Teach **Portuguese** to the system *without* rebuilding `ConceptId`s and without erasing English — validating the principle that languages are associative interfaces over a shared conceptual layer — and replace hardcoded syntactic rules with a language-agnostic self-supervised learner.
- **Deliverables:**
  1. Full UTF-8 and Portuguese morphology support in [`noema-core`](crates/noema-core/src/lib.rs) / [`noema-memory`](crates/noema-memory/src/lib.rs), L2 normalization of `context_hint` in concept induction, and `Location` refinement via WordNet hypernyms + `MotionVerb` priority and `"place"` anchor in [`hydrate.rs`](crates/noema-grounding/src/hydrate.rs) without invalidating `grounding_256d.bpk`.
  2. Per-language [`SyntacticFrameLearner`](crates/noema-workspace/src/frame_learner.rs): multinomial logistic classifier trained via self-supervised masking of known tokens (learning `Adj+Noun` order in English and `Noun+Adj` + prepositions `"para"`, `"até"`, `"em"`, `"no"`, `"na"`, `"pelo"`, `"pela"`, `"sobre"`, `"sob"` in Portuguese without hardcoded rules) + language-agnostic bidirectional disambiguation in [`specialists.rs`](crates/noema-workspace/src/specialists.rs).
  3. 3-stage progressive curriculum ([`curriculum_pt.rs`](crates/noema-workspace/src/curriculum_pt.rs)) and CLI `noema train-pt --concepts 4000` (saving `frame_learner_bilingual.json`, loaded automatically by `grounded-demo`): **`4,072 -> 4,072` concepts (`0` duplicates)**, **`15/15 (100.0%)` English `ConceptId` retention** (`98.2%` Stage 2 overlap / `92.7%` post-sleep), **`6/6` PT alignment**, **`36/40 (90.0%)` EN** and **`39/40 (97.5%)` PT** on unseen frames (`cos = 0.843–0.844`), **`EN->PT = true | PT->EN = true`**, **`3.458 ms`/epoch** with `100,069` concepts in VRAM (`33/33` tests passing and `0` `clippy` warnings).

---

## Milestone 6 — Action Policy (Active Inference) & Visual Inspector (`egui`) *(Completed)*
- **Goal:** Close the full cognitive cycle (perception → thought → internal/external action) and build a real-time "visual EEG" with session persistence for live continuous teaching.
- **Deliverables:**
  1. [`ActiveInferencePolicy`](crates/noema-workspace/src/policy.rs) (*Actor-Critic* + expected free energy prior $G(\pi)$) integrated into the single GPU readback in `CognitiveEngine`, autonomously arbitrating `InternalRuminate`, `FocusAssociation`, `StoreEpisode`, and `EmitConceptualResponse` (trained via `noema train-policy --epochs 25 --concepts 4000` with **`97.7%` validation accuracy** on the Radeon 8060S, `policy_256d.bpk`).
  2. Compositional language generator ([`generator.rs`](crates/noema-workspace/src/generator.rs)) respecting `Adj+Noun` order in English and `Noun+Adj` in Portuguese (`; recalling` / `; lembrando`), plus atomic CBOR associative memory persistence + syntactic learner JSON ([`session.rs`](crates/noema-workspace/src/session.rs)) and interactive REPL `noema chat` (`/lang`, `/see`, `/teach`, `/sleep`, `/save`).
  3. Crate [`noema-inspector`](crates/noema-inspector/src/main.rs) in **`egui 0.37` + `eframe` + `wgpu 30`** sharing Vulkan on the Radeon 8060S to visualize the 8 Workspace slots in real time, Top-2 RIM specialists, *Active Inference* policy, *sparklines* (Energy, JEPA Surprise, Free Energy $F$), interactive Hebbian graph, and live multimodal teaching panel (`--smoke-test` validated with reload of `4,073` concepts, `39/39` tests passing, `0` `clippy` warnings, and **`3.666 ms`/epoch** @ `100,069` concepts in VRAM).

---

## Milestone 7 — Provisional Concepts, Natural Relational Learning (`"X is a Y"`) & Emergent Categories in Sleep *(Completed)*
- **Goal:** Overcome the closed 4-category ontology by letting `noema` admit uncertainty while awake, learn relational definitions in natural language, update VRAM vectors incrementally, and materialize new categories during sleep with zero-shot generalization.
- **Deliverables:**
  1. Open ontology in [`noema-core`](crates/noema-core/src/lib.rs) (`CategoryId`, `EmergentCategory`, `ConceptNode::{provisional, emergent_category}`, `CognitiveAction::{LearnRelation, MaterializeCategory}`) and relational memory in [`noema-memory`](crates/noema-memory/src/lib.rs) (`ConceptRelation`, `SavedFrameContext`, `induce_provisional_concept`, `induce_emergent_concept`, `induce_anchor_noun`, `learn_definitional_relation`, `discover_emergent_categories`, CBOR v2 persistence backward-compatible with v1).
  2. In-place GPU synchronization of modified rows ([`VramMemoryIndex::sync_modified_rows`](crates/noema-workspace/src/vram_memory.rs)), EN/PT copular extractor `"X is a Y"` / `"X é um(a) Y"` (guarded against pronouns such as `"it is a quendel"` and against usage-frame pollution), and epistemic guard on `[MotionVerb] + <UNK> + [Determiner]` ([`specialists.rs`](crates/noema-workspace/src/specialists.rs)), plus dynamic expansion to `4 + K` classes with contrastive replay freezing the 4 base classes in [`SyntacticFrameLearner`](crates/noema-workspace/src/frame_learner.rs).
  3. Visual Inspector ([`noema-inspector`](crates/noema-inspector/src/main.rs)) and `noema chat` updated with distinct color for `SpatialRelation`, highlight rings for Provisional/`Emergent` nodes, live legend, weak contextual edges (`> 0.015`), highlighted `is-a` relations, interactive hover *tooltip*, and `/inspect <word>`: `43/43` tests passing, `0` `clippy` warnings, `--smoke-test` materializing `Emergent("direction")` (`2.59 ms`/step, `4,077` concepts reloaded), and `bench-vram` maintaining **`3.918 ms`/epoch** @ **`100,069`** concepts in VRAM.

---

## Milestone 8 — Dynamic Specialist Neurogenesis & Pruning in Sleep *(Completed)*
- **Goal:** Evolve `RimSpecialistBank` from a fixed set of 4 cells into a system capable of automatically creating new specialists during sleep when accumulating surprising experiences not explained by current modules, as well as pruning/merging redundant modules.
- **Deliverables:**
  1. Wrapper [`DynamicRimPool`](crates/noema-workspace/src/neurogenesis.rs) (`M = 4 + K` cells) wrapping `RimSpecialistBank` in [`CognitiveEngine`](crates/noema-workspace/src/engine.rs) with 100% compatibility with the base checkpoint (`rim_specialists_256d.bpk`), VRAM-cached key/centroid matrices (`[d_k, k_dyn]` / `[d, k_dyn]`), vectorized Top-2 routing with zero intermediate *readbacks*, and strict freezing of the `M - 2` unselected specialists.
  2. **Awake gap detection (`observe_awake_step`):** Selective buffering in `novelty_buffer` only for genuinely unexplained experiences (visual OOD with weak direct match `< 0.45`, unknown/provisional/emergent vocabulary, or real low confidence `< 0.48`), preserving `0` false triggers on familiar streams (`bench-vram`, `grounded-demo`).
  3. **Isolated neurogenesis & sleep homeostasis (`sleep_neurogenesis_and_pruning`):** Recurring semantic clusters instantiate and train via AdamW on GPU only the new `DynamicRimCellModule` cell (freezing the 4 base specialists and applying key repulsion + anti-hijack contrast over familiar *replay*), with atomic persistence `dynamic_rims.json` + `.bpk` in [`session.rs`](crates/noema-workspace/src/session.rs), `SpawnSpecialist`/`PruneSpecialist` actions in [`noema-core`](crates/noema-core/src/lib.rs), redundancy merging (`redundant_merge`), and idleness pruning (`underutilized`).
  4. **GPU validation (`AMD Radeon 8060S` Vulkan):** `46/46` tests passing, `0` `clippy` warnings, `noema neurogenesis-demo` creating `Rim1("sonar_echo")` during sleep in **`607.5 ms`** with **`4/4` Top-2** on the new domain (`0` baseline hijack), stable **`2.34 ms`/step** latency, and automatic pruning after prolonged deprivation; `noema-inspector --smoke-test` (`2.41 ms`/step) and `bench-vram` (`3.613 ms`/epoch @ `100,069` concepts in VRAM) verified.

---

## Milestone 9 — Continuous Neural Plasticity in Sleep (JEPA + Active Inference Policy) *(Completed)*
- **Goal:** Allow the world model (`WorkspaceModel` JEPA) and decision policy (`ActiveInferencePolicy`) to continuously adapt their neural weights from live experience and user feedback during sleep (`ConsolidateSleep`), without catastrophic forgetting or degradation of the VRAM loop.
- **Deliverables:**
  1. Engine [`SleepPlasticityEngine`](crates/noema-workspace/src/plasticity.rs) coupled to [`CognitiveEngine`](crates/noema-workspace/src/engine.rs) capturing awake temporal windows (filtered by real novelty `direct_top_strength < 0.60`, unknown vocabulary, or provisional/emergent concept) and live explicit feedback (`/good`, `/bad`, `/prefer <ruminate|focus|store|respond>` in `noema chat` and buttons in `noema-inspector`), plus [`CognitiveAction::ConsolidateNeuralWeights`](crates/noema-core/src/lib.rs) and EN/PT verbalization in [`generator.rs`](crates/noema-workspace/src/generator.rs).
  2. **Mixed-Replay + Anchor Distillation with Rollback:** During sleep, consolidates `WorkspaceModel` via BPTT + VICReg and cosine distillation with batched *readback* over protected Hebbian anchors (`base_jepa_anchors` + recent *replay*), and consolidates `ActiveInferencePolicy` via weighted cross-entropy + KL distillation against a 96-sample anchor reservoir (`lambda_policy_distill = 1.45`, guard `max_policy_kl = 0.20`).
  3. **Neural session persistence & GPU validation:** [`session.rs`](crates/noema-workspace/src/session.rs) saves and restores `workspace_jepa.bpk` + `policy.bpk` + dynamic specialists (`load_session_neural_state_into_engine`). Validated with **`49/49` tests passing**, **`0` `clippy` warnings**, `noema plasticity-demo` reducing unseen cyclic surprise (**`1.452 -> 1.262`**), elevating the taught `FocusAssociation` action to Top-1 (**`0.270 -> 0.498`**) with **`88.3%`** validation retention, `noema-inspector --smoke-test` (`2.60 ms`/step), and `bench-vram` at **`3.605 ms`/epoch** @ **`100,069`** concepts in VRAM.

---

# Phase 2 — Open Multimodal Mind, True Continuous Loop & Output Pipelines (Milestones 10–14)

> **Phase 2 Architectural Principles:**
> 1. **Grammar as a training accelerator:** Dictionary hydration and `SyntacticFrameLearner` reduce *bootstrap* cost, but conceptual reasoning must never depend on verbal language.
> 2. **One input pipeline per modality with the same high-level design:** Text, image, video, audio, motors, and electronic sensors have their own front-end *pipelines* following 4 identical stages (*Preprocess → Encode into `256d` → Match modality prototype or induce a nameless `ConceptId` → Emit `SensoryFrame`*). Concepts without words are born immediately; duplicate concepts across modalities coexist until sleep proves identity (`UnifyConcepts`).
> 3. **Endless loop driving independent output pipelines:** The continuous stream of consciousness runs asynchronously and continuously, while dedicated output *pipelines* (Language, Actuators/Motors, Curiosity, EEG UI) observe the internal flow and decide when to act or stay silent via *Active Inference*.
> 4. **Incremental MVP & Zero-Scratch-Retrain Extension (`256d` Stable):** Keep `DEFAULT_CONCEPT_DIM = 256` and all 5 existing pre-trained checkpoints (`grounding_256d.bpk`, `workspace_jepa_256d.bpk`, `rim_specialists_256d.bpk`, `policy_256d.bpk`, `frame_learner_bilingual.json`) + reusable CBOR sessions across Milestones 10–14 via *wrappers*, backward-compatible *schemas*, and lightweight modality adapters (`modality -> 256d`). Only retrain the core from scratch if internal dimensions or core `WorkspaceModel` layouts change intentionally.

---

## Milestone 10 — Per-Modality Input Pipelines, Nameless Concepts & Sleep Unification *(End-to-End MVP · Zero Retrain · Completed)*
- **Goal:** Replace the rigid input enum with extensible modality *pipelines* (`Text`, `Vision`, `Audio`, `Video`, `Motor`, `Sensor`), let any novel percept create a purely sensory concept without a verbal name (even if a word for the same referent already exists), and unify equivalent concepts only after consolidated evidence during sleep.
- **Delivered:**
  1. Defined extensible [`ModalityId`](crates/noema-core/src/lib.rs) (`text`, `vision`, `audio`, `video`, `motor`, `sensor`, custom tags), `SensoryFrame`, `SensoryInput::{PerceptualFrame, MultiFrame}`, `CognitiveAction::{InducePerceptualConcept, UnifyConcepts}`, and the [`InputPipeline`](crates/noema-workspace/src/input_pipeline.rs) trait with symmetric 4-stage implementations (`TextInputPipeline`, `VisionInputPipeline`, `AudioInputPipeline`, `SensorInputPipeline`).
  2. Evolved [`AssociativeMemory`](crates/noema-memory/src/lib.rs) with `modality_prototypes` (`HashMap<(ConceptId, ModalityId), Vec<f32>>`), `merged_into`, `IdentityEvidence`, automatic induction of nameless concepts (`nameless = true`) via `match_or_induce_perceptual_concept`, safe co-activation / explicit identity accumulation (`teach_identity`), and CBOR v3 persistence backward-compatible with v1/v2 + in-place synchronization of zeroed rows in VRAM (`embedding_row_count`).
  3. Implemented `UnifyConcepts` in `ConsolidateSleep`, GPU command `noema modality-demo`, `/sense` and `/unify` commands in `noema chat`, and perceptual/identity frame controls + badges for nameless concepts in `noema-inspector`.
- **Verified results (Radeon 8060S Vulkan):** `modality-demo` creates nameless `C4073` (vision) and `C4074` (audio), keeps them separate while awake (`nameless_count=2`), unifies both into `C101 ('beach')` during sleep with `modalities=[audio, text, vision]`, and reactivates `'beach'` on post-sleep vision-only or audio-only probes with CBOR v3 reload (`52/52` tests, `0` `clippy` warnings, `bench-vram` `100,069` concepts in `3.624 ms`/epoch).

- **Retraining Policy & MVP Scope:** **Zero retraining from scratch** — fully reused the 5 existing `256d` checkpoints and v1/v2-compatible CBOR v3 sessions.

---

## Milestone 11 — Real-Time Continuous Loop ("Endless Stream") & Modal Output Pipelines *(Runtime MVP · Zero Retrain · Completed)*
- **Goal:** Evolve `noema` from synchronous turn-based calls to a continuous real-time runtime running on its own cycle, feeding independent output *pipelines* from the internal stream of consciousness.
- **Delivered:**
  1. Pure contracts [`ThoughtState`](crates/noema-core/src/lib.rs), `SpeechOutput`, `MotorActionKind`/`MotorCommand`, and `EegPacket`/`EegGraphSnapshot` in `noema-core`; continuous runtime [`CognitiveRuntime`](crates/noema-workspace/src/runtime.rs) + `RuntimeHandle` on a dedicated neural thread (`"noema-cognitive-loop"`) with frame coalescing (`MultiFrame`), fixed-rate pacing (`next_tick_at` / `0.0 Hz` continuous), organic sleep during `Idle`, and non-blocking query/persistence.
  2. [`OutputPipeline`](crates/noema-workspace/src/output_pipeline.rs) trait + `OutputSubscriber` with **`LanguageOutputPipeline`** (silence inhibition during pure rumination and anti-repetition cooldown), **`MotorActuatorOutputPipeline`** (deterministic continuous projection into `[-1, 1]^3`, `Explore`, `Approach`, `OrientFocus`, and `Rest` during sleep), and **`EegOutputSubscriber`**, plus the `noema stream-demo` command and full migration of [`noema-inspector`](crates/noema-inspector/src/main.rs) (`Play/Pause`, `2/5/10/20 Hz` controls, and live output readers without direct engine ownership).
- **Verified results (Radeon 8060S Vulkan):** `noema stream-demo` receives concurrent inputs (`Utterance` + `VisionFrame` + `AudioFrame`) at `15 Hz`, maintains `rumination_speech_leaks = 0` during autonomous rumination through `ConsolidateSleep` (`MotorActionKind::Rest`), responds to awake interruption, and sustains `31` continuous epochs with all 3 *pipelines* active at **`steady_step_ms = 2.785 ms`** (`mean = 2.799 ms`), with `--smoke-test` validating reload via `CognitiveRuntime` (`3.66 ms`/step), `55/55` tests, `0` `clippy` warnings, and `bench-vram` at `3.871 ms`/epoch (`100,069` concepts).

- **Retraining Policy & MVP Scope:** **Zero retraining from scratch** — wrapped the existing `CognitiveEngine` in `CognitiveRuntime` with pluggable `OutputPipeline`s, fully preserving the 5 `.bpk`/`.json` files and existing sessions.

---

## Milestone 12 — Real Perceptual Encoders (HD Image, Audio, Video & Sensors) + Perceptual Plasticity in Sleep *(Adapters-Only Training · Completed)*
- **Goal:** Move beyond the `32×32` CIFAR-100 thumbnail limit by connecting real image/video *pipelines* (`.png`/`.jpg`/webcam), audio spectrograms, and numeric telemetry series from motors/electronic sensors, with online plasticity during sleep.
- **Delivered:**
  1. Implemented [`VisionFileOrFramePipeline`](crates/noema-workspace/src/perceptual.rs) (`96d` multi-resolution + multi-crop `.png`/`.jpg`/`.jpeg`/`.ppm` and `VideoClip` encoder using `image 0.25` with zero new transitive dependencies), [`AudioSpectrogramPipeline`](crates/noema-workspace/src/perceptual.rs) (RIFF/WAVE parser, pre-emphasis, 256-point Radix-2 FFT, 24-band Mel filterbank + MFCC `64d` descriptor), and [`SensorTelemetryPipeline`](crates/noema-workspace/src/perceptual.rs) (multi-channel time-series & CSV loader `48d` descriptor), carrying `raw_features: Option<Vec<f32>>` in [`SensoryFrame`](crates/noema-core/src/lib.rs).
  2. Added lightweight residual [`ModalAdapterModule`](crates/noema-workspace/src/perceptual_adapter.rs) (`modality -> 256d`) with a zero-stall CPU [`HostAdapterCache`](crates/noema-workspace/src/perceptual_adapter.rs) (`< 1e-4` parity vs GPU forward) and `.bpk` session persistence (`PerceptualAdapterBank`), extended [`SleepPlasticityEngine`](crates/noema-workspace/src/plasticity.rs) with `consolidate_perceptual_adapters` (mixed-replay, contrast repulsion, anchor distillation & `>= 85%` retention rollback guard) updating [`AssociativeMemory::update_perceptual_embedding`](crates/noema-memory/src/lib.rs) + VRAM dirty rows (`ConsolidatePerceptualAdapter`), plus `noema perceptual-demo`, `/see-file`, `/hear-file`, `/telemetry`, and Inspector file/telemetry controls.
- **Verified results (Radeon 8060S Vulkan):** `noema perceptual-demo` passes `4/4` HD `320×240` `.png` multi-view invariance (`C4073..C4076`), `3/3` `.wav` spectrogram matches (`C4077..C4079`), and `2/2` 4-channel motor telemetry matches (`C4080..C4081`); sleep (`3195.6 ms`) unifies `beach` (`C101`) across `[audio, text, vision]` and adapts all 3 modal encoders on GPU with `0` rollbacks and **`100.0%` anchor retention** (`audio: 0.3510 -> 0.0016`, `motor: 0.4378 -> 0.0040`, `vision: 0.4477 -> 0.0020`), reloading **`loaded_perceptual_adapters = 3`** cleanly across sessions (`61/61` tests, `0` `clippy` warnings, `bench-vram` at `3.673 ms`/epoch @ `100,069` concepts).

- **Retraining Policy:** **Train modal adapters only** (`modality -> 256d` aligned to the already-trained latent space) — zero scratch retraining, preserving the 5 core `.bpk`/`.json` checkpoints and existing live memories.

---

## Milestone 13 — Neural Speech Decoder ("Broca's Area"), Active Curiosity & Clean Large-Scale Lexicon *(Additive Extension · Completed)*
- **Goal:** Replace the templates in [generator.rs](crates/noema-workspace/src/generator.rs) with a learned, flexible linguistic output *pipeline* (keeping grammar as a *bootstrap*), enable spontaneous questions and memory-grounded Q&A, and scale the default lexicon with clean canonical display.
- **Delivered:**
  1. Built [`SpeechDecoderModule`](crates/noema-workspace/src/speech_decoder.rs) (`dim*2+16 -> 192 -> 128 -> [10 DiscourseIntents, 6 clause gates, 4 style variants, 256d concept_query]`) and zero-stall CPU [`HostSpeechDecoderCache`](crates/noema-workspace/src/speech_decoder.rs) (`speech_decoder_256d.bpk`) wired into `decode_thought_to_speech` and `CognitiveEngine`, verbally differentiating EN (`Adj + Noun`) and PT (`Noun + Adj`) while explicitly surfacing uncertainty on nameless/provisional nodes.
  2. Added [`CognitiveAction::AskQuestion`](crates/noema-core/src/lib.rs) (triggered by Active Inference curiosity on recurring `nameless`/`provisional` concepts, cleared upon relational/unification grounding, emitted via [`LanguageOutputPipeline`](crates/noema-workspace/src/output_pipeline.rs)) and [`qa.rs`](crates/noema-workspace/src/qa.rs) (`parse_memory_query` / `try_answer_memory_query` traversing multi-hop `hypernym_chain` relations and `ModalityId`-tagged `EpisodicTrace`s with canonical alias resolution).
  3. Scaled default interactive sessions (`noema chat`, `noema-inspector`) to `DEFAULT_INTERACTIVE_CONCEPTS = 30_000` via fast binary-packed CBOR v4 [`load_or_hydrate_cached_memory`](crates/noema-grounding/src/hydrate.rs), and fixed canonical headword priority (`canonical_labels` surfacing `"walk"`, `"open"`, `"direction"` cleanly above rare synonyms `"take_the_air"`, `"open_up"`, `"management"`). Added `noema train-speech` and `noema speech-demo`.
- **Verified results (Radeon 8060S Vulkan):** `noema train-speech` (`35` epochs) achieves **`100.0%` held-out intent / slot / style accuracy (`concept_cos = 0.972`)** while keeping all 5 core checkpoints intact; `noema speech-demo` hydrates **`30,071` concepts in VRAM (`32.37 MiB`)** in **`1.922s` cold / `0.150–0.151s` warm** (`< 3s` target), displays canonical `"walk"` & `"open"`, emits `AskQuestion` on recurring HD `.png` (`u=0.99`) and `"glorb"`, automatically shifts `.png` speech and EN/PT episodic Q&A to `"beach"`/`"praia"` after sleep unification, answers EN/PT multi-hop relational queries cleanly, and saves/reloads `30,073` concepts via CBOR v4 in `~97–125 ms`; `noema-inspector --smoke-test` passes in `158.4 ms` init (`Emergent('direction')`, Q&A `"what is towards?" -> direction`), `72/72` tests, `0` `clippy` warnings, and `bench-vram` runs at **`3.581 ms/epoch`** @ `100,069` concepts.

- **Retraining Policy:** **Additive downstream extension** — adds the speech decoder, `AskQuestion`, Q&A, and lexicon cache without invalidating or retraining the existing conceptual/JEPA core.

---

## Milestone 14 — Closed Sensorimotor Environment (Interactive "Body") *(Online Adaptation · Completed)*
- **Goal:** Close the complete cycle perception → continuous thought → physical action → new perception (the final scientific core of the 2016 notes) inside an interactive 2D world and/or physical hardware/sensor bridge.
- **Tasks:**
  1. [x] Build an **interactive simulated 2D world** (`SimWorld2D` in `crates/noema-workspace/src/embodied.rs`) and **non-blocking UDP/JSON bridge** (`UdpSensorMotorBridge` in `hardware_bridge.rs` + `noema body-bridge`) where outputs from `ActiveInferenceMotorController` alter position, visual focus, and contact in the next frame of the vision, sensor, and audio *pipelines*.
  2. [x] Continuously adapt JEPA (`WorkspaceModel` w/ true slow-slot replay in `plasticity.rs`), perceptual adapters (`consolidate_perceptual_adapters`), and the zero-prior visuomotor forward model (`SensorimotorForwardModel`) + Expected Free Energy $G(\pi)$ control to predict sensory consequences of motor actions, explore unknown objects, unify cross-modal concepts (`'beacon'`), and navigate toward goals learned online, visualized live in `noema-inspector`'s `"2D Embodied Body"` center tab.
- **Success criteria:** *Verified (`body-demo`, `body-bridge`, `noema-inspector --smoke-test`, `76/76` tests, `bench-vram` `3.604 ms/epoch` @ `100,069` concepts):* induces `7` nameless concepts during unseen exploration, learns `TurnLeft`/`TurnRight`/`MoveForward` hemifield routing from zero priors (`L2 0.3540 -> 0.3097`), cuts identical-trajectory mean JEPA surprise `1.1781 -> 0.4653` (`-60.5%`) in sleep, unifies `'beacon'` across 4 modalities, reaches the learned goal in `23` steps (`5.46m -> 1.18m`, `avoided_hazard=true`), and completes 3-tick UDP loopback + CBOR v4 persistence without scratch retraining.
- **Retraining Policy:** **Continuous online adaptation** — entered directly on top of the existing `256d` checkpoints with zero scratch retraining.

---

## Milestone 15 — Long-Running Storage, Noise Quarantine & 24h Soak Stability *(Operational Hardening · 256d · Completed)*
- **Goal:** Guarantee that `noema` can run unattended across tens of thousands of epochs and dozens of consecutive sleep cycles without checkpoint stalls, unbounded memory growth, noisy concept pollution, or catastrophic forgetting.
- **Tasks:**
  1. [x] Replaced monolithic single-file session persistence with [`IncrementalMemoryStore`](crates/noema-memory/src/journal.rs) (`memory.cbor` base CBOR v4 + IEEE CRC32 append-only `memory_delta.wal` w/ auto-compaction & torn-tail crash recovery), `IngestionCursorStore` (`cursors.json`), and [`save_incremental_session`](crates/noema-workspace/src/session.rs) + `RuntimeCommand::SaveIncrementalCheckpoint` (`runtime.rs`).
  2. [x] Added noise & provisional/nameless quarantine (`QuarantineConfig`, `QuarantineEntry`, `is_noise_like_surface` flagging hex hashes, IDs, gibberish, and unexpanded contractions) with sleep promotion/TTL sweep (`PruneQuarantine`), 1-tick-per-epoch sighting guard, expired-replay purge (`plasticity.rs`), and physical `free_rows` recycling in both CPU embeddings (`noema-memory`) and GPU [`VramMemoryIndex`](crates/noema-workspace/src/vram_memory.rs) (`sync_modified_rows`).
  3. [x] Wired automated post-sleep retention gate & pre-sleep snapshot rollback ([`SleepRetentionGate`](crates/noema-workspace/src/retention_gate.rs) with 8 canonical `PolicyCueFeatures`, JEPA/RIM/anchor/adapter checks -> `SleepRetentionCheck`) plus [`noema soak-test`](crates/noema-workspace/src/soak.rs) and Inspector `quar`/`rb` status telemetry (`noema-inspector`).
- **Success criteria:** *Verified (`noema soak-test --epochs 50000 --concepts 30000`, `84/84` tests, `0` clippy warnings, `bench-vram` `4.386 ms/epoch` @ `100,069` concepts):* runs `50,000` mixed noisy + multimodal epochs in `195.39s` (`255.9 epochs/s`, `step mean=3.544 ms`, `p95=3.924 ms`) across `66` sleep cycles, expires `2,469` noise concepts (`promoted=2`), bounds physical VRAM rows (`30,071 -> 30,126`, `free_reusable=26`), `max_deg=44`, `RSS 175.8 -> 535.8 MiB`, `VRAM 32.37 MiB`, `zero_nan_or_inf=true`, writes `52` WAL deltas (`mean=14.00 ms`) & `15` compactions, verifies `torn_tail_recovered=true` & `reload_verified=true`, and passes `SleepRetentionCheck` cleanly (`0` false rollbacks on clean sleeps; `Rollbacks: 1` verified under synthetic drift at sleep `10`).
- **Retraining Policy:** **Zero scratch retraining** — operates cleanly on top of the existing `256d` checkpoints.

---

## Milestone 16 — Background `noema daemon`, Live Local IPC & Per-Domain Retention Floors *(Always-On Service · Completed)*
- **Goal:** Separate continuous 24/7 cognitive life and background study from interactive tools so `noema` can run persistently on Strix Halo under strict resource caps while humans attach/detach live at will, and guard niche concept domains against silent erosion.
- **Tasks:**
  1. [x] Implemented `noema daemon` & [`NoemaDaemon`](crates/noema-workspace/src/daemon.rs) hosting [`CognitiveRuntime`](crates/noema-workspace/src/runtime.rs), persistent `study_queue.json` & resumable `byte_offset`-sought `cursors.json`, automated `study -> sleep -> verify -> checkpoint` (`SaveIncrementalCheckpointWithCursors`) scheduling, and `metrics.jsonl` health telemetry.
  2. [x] Upgraded [`SleepRetentionGate`](crates/noema-workspace/src/retention_gate.rs) with immutable per-domain / per-modality [`RetentionDomain`](crates/noema-workspace/src/retention_gate.rs) anchor buckets (`Text`, `Vision`, `Audio`, `Emergent`) and a `min_domain_retention = 0.75` floor catching single-domain erosion even when aggregate recall stays `>= 0.85`.
  3. [x] Exposed local Unix domain socket NDJSON IPC ([`ipc.rs`](crates/noema-workspace/src/ipc.rs): `IpcServer`, `IpcFanoutSubscriber`, `IpcClient`, `IpcSubscription`) streaming live `EegPacket`/`SpeechOutput`/`MotorCommand` + synchronous RPC control, plus `noema daemon-demo`, `noema chat --attach`, and `noema-inspector --attach` (`--smoke-test --attach`).
- **Success criteria:** *Verified (`88/88` tests, `0` clippy warnings, `noema daemon-demo`, live multi-process attach/detach e2e, `inspector --smoke-test`, `plasticity-demo`, `bench-vram`):* `daemon-demo` (`30,071` cached concepts) boots in `0.11s`, pauses mid-study at `6/24` across restarts and resumes cleanly from `cursors.json` to `24/24` with `0` duplicates and `0` rollbacks (`worst_dom=text:1.0`, `metrics_samples=13`); live `noema-inspector --smoke-test --attach` connects in `29.4 ms` and detaches cleanly while CLI `--attach` continues interacting and shutting down cleanly (`socket` unlinked).
- **Retraining Policy:** **Zero scratch retraining** — wraps `CognitiveRuntime` in a persistent local service.

---

## Milestone 17 — Permanent `512d` Latent Space & Schema-Proofed Neural Multimodal JEPA *(One-Time 512d Foundation Upgrade · Completed)*
- **Goal:** Establish the permanent **`512d`** semantic space (`CLIP ViT-B` class, **`~1.5–3 GiB`** total VRAM for `500k` concepts + neural encoders so `noema daemon` can coexist side-by-side with a local `14B–32B` coding LLM in Strix Halo's `32 GiB` VRAM) paired with genuine pure-Rust neural encoders and a future-proofed JEPA architecture *before* large-scale internet teaching begins.
- **Tasks:**
  1. [x] Promoted `DEFAULT_CONCEPT_DIM = 512` across all crates and parameterized `.bpk` checkpoint paths (`ckpt_name`), keeping historical `*_256d.bpk` checkpoints intact on disk, and schema-proofed `WorkspaceModel(512)` before retraining:
     - Replaced VICReg-only regularization with step-rotated **pre-norm `SIGReg` (`lambda_sigreg = 6.0`) + zero-at-`N(0,I)` hinge (`lambda_var = 0.35`)** and **`compute_correlated_sigreg_loss`** (`world_model.rs`).
     - Added zero-masked **`action_proj` (`ACTION_COND_DIM = 8`)**, **$K = 4$ multi-branch future heads** trained with spherical **Energy Score (`compute_branch_energy_score_loss`)** + `epistemic_dispersion` curiosity (`engine.rs`), **2-step open-loop rollouts**, and a **training-only `InverseDynamicsHead`** (`0` inference cost once discarded).
  2. [x] Added finite-difference velocity deltas ([`encode_motion_delta`/`fuse_pose_and_motion`](crates/noema-workspace/src/perceptual.rs), [`SimWorld2D`](crates/noema-workspace/src/embodied.rs)) and built pure-Rust [`NeuralVisionEncoder`](crates/noema-workspace/src/neural_encoders.rs) (`VisionEncoder512`, `[3, 64, 64]` on COCO val2017) and [`NeuralAudioEncoder`](crates/noema-workspace/src/neural_encoders.rs) (`AudioEncoder512`, `[1, 40, 64]` 16 kHz / 512-pt log-Mel on ESC-50) trained via InfoNCE + direct positive pull + cross-modal `pred_text` alignment + correlated SIGReg, plus `noema train-encoders` & `noema encoders-demo`.
- **Success criteria:** *Verified (`95/95` tests, `0` clippy warnings, all 7 `512d` checkpoints retrained cleanly on Radeon 8060S Vulkan):* `grounding_512d` **39.93% Top-1 / 71.83% Top-5** on 10k unseen CIFAR-100 & **99.10% / 100.00%** on 4k masked WordNet defs; `workspace_jepa_512d` passes 30-epoch persistence & context-switch probes; `rim_specialists_512d` **40/40 (100.0%)** unseen frames; `train-pt` **90.0% EN / 97.5% PT**; `policy_512d` **97.7%**; `speech_decoder_512d` **100.0%** intent/slot/style (`cos=0.970`); **`AudioEncoder512` 49.75% Top-1 / 70.75% Top-5** on held-out ESC-50 Fold-5 (`20.75% / 47.00%` for handcrafted `64d+Linear`); **`VisionEncoder512` 2x–4x** handcrafted `96d+Linear` on unseen COCO val2017 photos (`R@10 6.20% vs 3.70%` on 1k imgs; `R@1 4.00% vs 1.00%` on 200 imgs); **`bench-vram` sustains `9.288 ms` mean / `10.619 ms` p95** @ `100,069` concepts in **`201.45 MiB` VRAM**.
- **Retraining Policy:** **One planned permanent upgrade to `512d` (Completed)** — all subsequent Phase 3 milestones (`M18–M20`) build additively on `*_512d.bpk`.

---

## Milestone 18 — Rich Discourse Comprehension, Multi-Hop Latent Reasoning & Broca v2 (`512d`) *(Additive 512d Extension · Completed)*
- **Goal:** Move beyond isolated single-clause templates so `noema` can absorb encyclopedia articles, stories, technical docs, and diffs accurately, reason across multi-hop relations in latent space, and express richer multi-clause answers grounded in its graph.
- **Delivered:**
  1. Built [`discourse.rs`](crates/noema-workspace/src/discourse.rs) (`normalize_discourse_text` / `normalize_utterance_for_engine`, `TechnicalCue` log/diff markers, `segment_clauses`, rolling EN/PT `DiscourseMemory` anaphora resolution with grounded-person + dummy-copula guards, and table-driven `try_induce_typed_relations` yielding cleanly to copular `IsA`), plus multi-clause `step_paragraph` routing in `CognitiveEngine` and interactive `noema chat`.
  2. Expanded [`SemanticRelationKind`](crates/noema-core/src/lib.rs) with `HasProperty`, `PartOf`, `LocatedIn`, `Causes`, `UsedFor`, `ActionTarget`, and `DependsOn` + EN/PT labels, added CBOR-compatible graph traversal (`typed_relations_for`, `incoming_typed_relations_for`, `relation_chain`) in [`noema-memory`](crates/noema-memory/src/lib.rs), extended [`qa.rs`](crates/noema-workspace/src/qa.rs) (`WhyCauses`, `WhereLocated`, `WhatHas`, `WhatUsedFor` + strict unknown refusal), and added read-only JEPA-steered `1..=4`-hop `reason_multi_hop` (early halt at `cos >= 0.96`).
  3. Upgraded Broca (`decode_thought_to_speech_with_relations` in [`speech_decoder.rs`](crates/noema-workspace/src/speech_decoder.rs)) to compose multi-clause EN/PT explanations directly from reasoning chains without retraining `speech_decoder_512d.bpk`, and verified via `noema discourse-demo`, `speech-demo`, `plasticity-demo`, `103/103` workspace tests, and `0` clippy warnings.
- **Retraining Policy:** **Additive downstream extension on `512d`** — preserves all Milestone 17 `512d` base checkpoints.

---

## Milestone 19 — Continuous Multimodal Internet Curriculum (Text + Vision + Audio Together) *(Lifelong Online & Sleep Adaptation · Completed)*
- **Goal:** Launch sustained autonomous multimodal education on real public datasets running through `noema daemon` with interference protection, full retention safety, and live human oversight.
- **Tasks:**
  1. [x] Added resumable streaming dataset ingestors in [`curriculum.rs`](crates/noema-ingest/src/curriculum.rs) across all three modalities simultaneously: **Text** (SimpleWiki EN, PtWiki PT, TinyStories, and Markdown tech docs), **Vision + Captions** (COCO `val2017`), and **Audio + Labels** (ESC-50), keeping technical understanding grounded through standard text ingestion.
  2. [x] Orchestrated round-robin interleaved curriculum blocks (`interleave_jobs = true`, `study -> sleep -> per-domain retention gate -> checkpoint`) in [`daemon.rs`](crates/noema-workspace/src/daemon.rs) using deterministic paired modality dropout (`0.25`), inward-only identity-anchored `512d -> 512d` residual modal adapters ([`perceptual_adapter.rs`](crates/noema-workspace/src/perceptual_adapter.rs), [`plasticity.rs`](crates/noema-workspace/src/plasticity.rs)) w/ Sleep-1 drift bounds & atomic pre-sleep prototype rollback ([`engine.rs`](crates/noema-workspace/src/engine.rs)), `StepParagraphAndWait` ([`runtime.rs`](crates/noema-workspace/src/runtime.rs)), `IpcRequest::ReadMetricsHistory` ([`ipc.rs`](crates/noema-workspace/src/ipc.rs)), and `noema daemon --curriculum` + `noema curriculum-demo`.
  3. [x] Added `"Curriculum & Retention"` longitudinal learning & retention dashboard in [`noema-inspector`](crates/noema-inspector/src/main.rs) (concept growth, cross-modal unifications `merged`, quarantine pool, worst per-domain retention curve, per-domain floor bars vs. `0.75`, and live Topic Probe `inspect_word` + `"Ask Live Question"`).
- **Success criteria:** *Verified (`113/113` workspace tests, `0` clippy warnings, `curriculum-demo --items-per-source 10`, live multi-process `daemon --curriculum` + `noema-inspector --smoke-test --attach`, `bench-vram` `9.573 ms/epoch` @ `100,069` concepts in `201.45 MiB`):* `curriculum-demo` runs both mid-curriculum live IPC pause (`9/60`, live Q&A + `inspect_word('forest')`) and cursor-resumed completion (`60/60` across all 6 streams: `text=40, vision=10, audio=10`, `paired_dropout_applied=6`, `sleeps=4`), acquires `+413` new concepts (`30071 -> 30484`) and `4` cross-modal unifications (`adapter_updates=2`), holds **`rollbacks=0`** and **`100.0%` retention across `audio`, `text`, and `vision`**, while live `noema-inspector --smoke-test --attach` verifies background daemon interaction cleanly.
- **Planned Follow-Ups (Curriculum Hygiene & Parallel Ingestion Scale-Up):**
  1. **Document / Topic-Boundary Reset (`EndOfDocument`):** Keep working-memory activations, `DiscourseMemory` coreference, and JEPA temporal continuity strictly intact **inside** each multi-sentence paragraph, story, or conversation, and insert a lightweight `EndOfDocument` / topic-boundary reset between independent curriculum items and interleaved stream switches ([`daemon.rs`](crates/noema-workspace/src/daemon.rs) / [`engine.rs`](crates/noema-workspace/src/engine.rs)) — flushing stale `DiscourseMemory` pronoun referents and splitting JEPA replay windows so JEPA only trains temporal transitions within coherent documents rather than across unrelated stream jumps.
  2. **Three-Level Parallel Ingestion Preserving a Single Line of Thought:**
     - *Level 1 — Parallel Perceptual Front-End Workers → Simultaneous `MultiFrame`:* Move dataset I/O, JPEG decoding, log-Mel spectrogram extraction, and batched GPU neural encoding (`VisionEncoder512`, `AudioEncoder512`) off the daemon scheduler thread onto parallel producer workers feeding pre-encoded `512d` `SensoryFrame`s into [`CognitiveRuntime`](crates/noema-workspace/src/runtime.rs)'s `MultiFrame` coalescer.
     - *Level 2 — Coherent Block Interleaving (Delivered in M19):* Round-robin coherent blocks (`--block-items`) across unrelated streams, paired with `EndOfDocument` boundary resets.
     - *Level 3 — Bulk Offline Scale-Up ("Shadow Readers" + Guarded Sleep Merge):* For million-document static corpora, run $N$ read-only worker clones on disjoint shards emitting concept/relation WAL deltas, episodic traces, and JEPA replay windows, then deduplicate (`canonical_id` / `UnifyConcepts`) and merge into the single live mind during a [`SleepRetentionGate`](crates/noema-workspace/src/retention_gate.rs)-guarded sleep cycle while keeping interactive chat, embodiment, and reasoning strictly inside one unified endless loop.
- **Retraining Policy:** **Continuous online & sleep adaptation on `512d`** — lifelong curriculum builds cumulatively without scratch restarts.

---

## Milestone 20 — Hierarchical Multi-Step Goal Planning & External Coding Agent Bridge ("Big Brain + Hands") *(Online Adaptation · Planned)*
- **Goal:** Pair `noema`'s persistent conceptual mind (`512d` daemon, memory, episodic history, and causal knowledge) with an external LLM-based coding/tool agent acting purely as syntactic hands, while preserving `noema`'s non-LLM core 100% pure.
- **Tasks:**
  1. Extend Active Inference control and workspace slot persistence from 1-step $G(\pi)$ decisions to hierarchical multi-step goal & sub-goal planning ($H > 1$): retrieve realizable candidate sub-goals from the [`AssociativeMemory`](crates/noema-memory/src/lib.rs) / `EpisodicTrace` graph instead of unconstrained latent targets, rank transitions with a **directed temporal progress score** and an **amortized candidate/skill proposer** over the frozen JEPA (`< 10–12 ms/epoch`), and track expectation vs. real outcome with a **residual prediction-error stall breaker** that detects and escapes repeated failing edit cycles.
  2. Build a decoupled bridge (`AgentBridgeOutputPipeline` + `AgentBridgeInputPipeline` over `noema daemon`'s local IPC / JSON-RPC): `noema` formulates conceptual briefs/questions/constraints, dispatches coding/execution steps to an external LLM coding agent ("hands"), ingests diffs, compiler/test logs, and UI screenshots back through standard text & vision pipelines, and learns root-cause lessons permanently during sleep.
  3. *(Optional training accelerator)* Allow an optional pluggable AST `InputPipeline` emitting `PartOf` / `DependsOn` `SensoryFrame`s to accelerate codebase structure learning when desired, without ever making `noema` depend on AST parsing to understand technical text or diffs.
- **Success criteria:** On a sandboxed multi-step engineering task, `noema` proposes graph-grounded sub-goals to an external coding agent, detects a simulated or real test failure in the returned text log, avoids stall loops via residual error detection, diagnoses the conceptual blocker, requests a targeted follow-up fix until tests pass, and persists the root-cause lesson across a sleep cycle while coexisting within Strix Halo's `32 GiB` VRAM and keeping `noema`'s core 100% free of embedded LLMs.
- **Retraining Policy:** **Continuous online adaptation on `512d`** — adds hierarchical planning + bridge pipelines on top of Milestones 17–19 without retraining from scratch.

---

# Phase 4 — Multi-Decoder Output Routing, Hardware/LLM Decoders & Guarded Inner Voice (Milestones 21–23)

> **Phase 4 Architectural Principles:**
> 1. **Dedicated Router Head, Intact `512d` Payload:** Never slice selector bits directly out of `WorkspaceModel`'s `512d` SIGReg-regularized JEPA latent vector; instead, broadcast the full `512d` `ThoughtState` payload alongside a learned sparse `OutputRouter` gate over active decoders (`Silent`, `BrocaSpeech`, `LlmTalker`, `InnerVoice`, `ElectricalSignal`, `MotorActuator`, `AgentBridge`, `Custom`).
> 2. **Swappable External Decoders Without Contaminating `noema`'s Core:** Electrical/hardware signal decoders and external fine-tuned LLM "Talker" decoders attach cleanly as decoupled `OutputPipeline` / Unix IPC subscribers (`M16`), preserving `noema`'s non-LLM cognitive core and operating seamlessly even when external LLMs are offline.
> 3. **Source-Tagged, Epistemically Guarded Inner Voice:** Re-injecting verbalized thoughts from an LLM back into `noema` uses a dedicated `ModalityId::inner_voice()` channel with lower salience, blocked direct commits of permanent ground-truth facts/relations, refractory cooldown, self-echo suppression, and strict `Idle`/sleep inhibition.

---

## Milestone 21 — Sparse Multi-Decoder Output Router & Swappable Decoder Registry *(Additive 512d Extension · Planned)*
- **Goal:** Let `noema`'s `512d` JEPA thought stream selectively address a dynamic bank of heterogeneous output decoders without carving discrete selector bits out of the `512d` conceptual hypersphere or retraining core checkpoints.
- **Tasks:**
  1. Define domain routing contracts in [`noema-core`](crates/noema-core/src/lib.rs) (`DecoderId`, `DecoderChannelKind::{Silent, BrocaSpeech, LlmTalker, InnerVoice, ElectricalSignal, MotorActuator, AgentBridge, Custom}`, and `RoutedOutputPacket` carrying the full `512d` `ThoughtState` payload, active `ConceptId`s, and per-decoder gate probability).
  2. Implement an additive neural `OutputRouterModule` + zero-stall CPU inference cache (`output_router_512d.bpk`) reading `[workspace_summary, context_state, PolicyCueFeatures]` and emitting sparse Top-$k$/thresholded channel gates coordinated with [`ActiveInferencePolicy`](crates/noema-workspace/src/policy.rs).
  3. Build a pluggable `DecoderRegistry` supporting selective Unix IPC subscription filtering (`IpcServer` / `OutputPipeline`) and live router-gate gauges in [`noema-inspector`](crates/noema-inspector/src/main.rs).
- **Success criteria:** Trained `OutputRouterModule` selects matching target decoders cleanly under unit and integration probes without altering `workspace_jepa_512d.bpk` or `AssociativeMemory` recall; unselected channels remain dormant at zero downstream execution cost, and `noema-inspector` displays live per-decoder router gates in real time.
- **Retraining Policy:** **Additive downstream extension on `512d`** — zero scratch retraining of Milestone 17–19 checkpoints.

---

## Milestone 22 — Electrical Signal Decoders & External Fine-Tuned LLM "Talker" Bridge *(Swappable Decoders · Planned)*
- **Goal:** Connect `noema`'s routed `512d` output payload to both low-level electrical/hardware actuator decoders and an external fine-tuned LLM "Talker" over decoupled pipelines.
- **Tasks:**
  1. Implement a pure-Rust `ElectricalSignalDecoder` (`512d -> N` bounded continuous/PWM/GPIO signal channels with explicit safety clamping, slew-rate limiting, and safe-idle `0.0` cutoff during sleep/rumination) routable over [`UdpSensorMotorBridge`](crates/noema-workspace/src/hardware_bridge.rs) and Unix IPC.
  2. Build an external `LlmTalkerBridge` (`OutputPipeline` / Unix IPC client adapter) supporting both structured concept-brief verbalization and an optional lightweight latent soft-prompt projector (`512d -> LLM_embed_dim`) for a local fine-tuned LLM running alongside `noema` on Strix Halo, falling back automatically to native Broca v2 (`SpeechDecoderModule`) whenever no external LLM is attached.
  3. Add an end-to-end `noema decoders-demo` showcasing simultaneous isolated routing across Broca v2, electrical signal channels, and the external LLM Talker bridge.
- **Success criteria:** `noema decoders-demo` routes distinct `ThoughtState` contexts cleanly to `ElectricalSignalDecoder` (bounded outputs, `0` out-of-range spikes, `0.0` safe-idle during sleep) and `LlmTalkerBridge`, while cleanly failing over to Broca v2 when the external LLM endpoint is disconnected (`0` panics, `noema` core remains 100% LLM-free).
- **Retraining Policy:** **Additive downstream decoders on `512d`** — preserves all core checkpoints and existing memory intact.

---

## Milestone 23 — Source-Tagged "Inner Voice" Feedback Loop (`ModalityId("inner_voice")`) *(Guarded Re-Entry · Planned)*
- **Goal:** Give `noema` an optional phonological "inner voice" loop — letting an external LLM verbalize routed latent thoughts and feed those words back into `noema` to prime associative recall and multi-hop reasoning without causing hallucination spirals or sleep disruption.
- **Tasks:**
  1. Add dedicated `ModalityId::inner_voice()` (`"inner_voice"`) provenance tagging so re-injected inner-voice utterances enter at reduced salience (`~0.4–0.5`) to prime [`AssociativeMemory`](crates/noema-memory/src/lib.rs) and Hopfield episodic retrieval while strictly blocking direct writes of permanent `ConceptRelation`s, unverified `IsA` definitions, or quarantine promotions without external sensor/human/verifier corroboration.
  2. Implement `InnerVoiceLoop` (`InnerVoiceOutputPipeline` -> external LLM verbalizer over IPC -> `InnerVoiceInputPipeline`) gated by `OutputRouter` alongside `epistemic_dispersion`/surprise, enforcing a multi-epoch refractory cooldown, token/length cap, self-echo cosine suppressor, and hard inhibition during `Idle` and `ConsolidateSleep`.
  3. Add `noema inner-voice-demo` plus distinct styling for `inner_voice` ticks in [`noema-inspector`](crates/noema-inspector/src/main.rs), verifying associative recall gains alongside containment of synthetic uncorroborated LLM outputs.
- **Success criteria:** `noema inner-voice-demo` demonstrates measurable associative recall priming from `inner_voice` re-entry, **`100%` containment** of uncorroborated synthetic inner-voice claims (zero ungrounded permanent relations or memory pollution), clean cooldown & echo suppression, zero chatter during `Idle`/`ConsolidateSleep`, and **`0` sleep retention rollbacks**.
- **Retraining Policy:** **Continuous online adaptation on `512d`** — additive feedback loop preserving all `512d` core checkpoints.
