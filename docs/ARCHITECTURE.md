# `noema` — Living Architecture & Technical Decisions

> **Status:** Post-Milestone 12 Baseline (2026-12-09)  
> **Target Hardware:** Minisforum MS-S1 AI Pro — AMD Strix Halo (`AMD Radeon 8060S Graphics`, `RADV STRIX_HALO` / Mesa 26.2.7 Vulkan 1.4, **32 GiB dedicated VRAM** + **15.48 GiB GTT** / **30 GiB CPU System RAM** with zram)  
> **Origin:** Evolved directly from the January 2016 conceptual notes preserved in [`ORIGIN_2016.md`](ORIGIN_2016.md).

---

## Maintenance Protocol

This is a **living engineering document**. Whenever a roadmap milestone completes, a subsystem interface changes, or a non-obvious architectural/hardware trade-off is made, update this file in the **same commit**:

1. Update **Section 2** so module diagrams, tensor shapes, dataflows, and hyperparameters match the live code.
2. Append a new entry to **Section 3 (ADR Log)** for any structural, algorithmic, dependency, or hardware decision (including rejected alternatives and constraints).
3. Record observed test/benchmark runs (run *after* final edits) in **Section 4**.
4. Add or retire items in **Section 5 (Known Quirks & Open Debt)** as bugs are discovered or resolved.
5. Append a dated entry to **Section 6 (Living Document Changelog)**.

---

## 1. Core Philosophy & Non-Negotiable Invariants

`noema` (from Greek *νόημα* — conceptual content held in consciousness, distinct from surface words) is an experimental, pure-Rust cognitive architecture built as a deliberate alternative to static, autoregressive next-token LLMs.

Instead of predicting surface subword tokens in a stateless request/response pass, `noema` maintains an **always-on, epoch-driven Global Workspace ("stream of consciousness")** grounded in a **language-agnostic conceptual space (`ConceptId`)**, fed by **dual-tier associative memory** (online Hebbian graph + Modern Hopfield episodic buffer) and **modular specialists**, trained via **JEPA latent prediction** and **multimodal contrastive grounding**.

### Hard Invariants (Enforced by `AGENTS.md` & CI Tests)

1. **Language-Agnostic Concepts (`ConceptId`):** Internal concepts in `noema-core`, `noema-memory`, and `noema-workspace` are identified solely by `ConceptId(u32)`, never raw English strings. Surface words (`"en"`, `"pt"`, etc.) live exclusively in external lexical binding tables mapping `(LanguageTag, surface) -> Vec<(ConceptId, f32)>`.
2. **No LLM API Wrappers or Next-Token Shortcuts:** Never replace the associative loop, JEPA predictor, or specialists with calls to external LLM APIs or an autoregressive token transformer.
3. **Strict Crate Layering:** `noema-core`, `noema-memory`, and `noema-ingest` have **no `burn` dependency** and remain lightweight CPU domain/memory/data crates. Only `noema-grounding` and `noema-workspace` own neural modules and GPU tensors.
4. **No Panics in Production Paths:** Avoid `.unwrap()`, `.expect()`, and `panic!()` outside `#[cfg(test)]`. Errors propagate via `thiserror` (`MemoryError`, `IngestError`, `GroundingError`, `WorkspaceError`).
5. **Continuous Loop Invariant Suite (`cargo test`):** Every workspace change must pass all 4 end-to-end cognitive invariants in `crates/noema-workspace/src/engine.rs` and `model.rs`:
   - `idle_stream_stability_1000_epochs` — 1,000 consecutive `SensoryInput::Idle` ticks stay finite, non-NaN, and strictly bounded in workspace energy.
   - `jepa_predictive_training_decreases_loss` — JEPA latent transition loss decreases without collapse.
   - `zero_shot_location_induction_from_syntax` — unseen location names (e.g., `"valdris"`) are induced zero-shot as `ProperNoun` / `Location` aligned with the `Location` semantic prototype.
   - `cross_lingual_portuguese_binding` — pairing a visual prototype with `"pt"` text binds `"praia"` onto the same `ConceptId` as `"beach"` and recalls associated concepts after `25` silent `Idle` ticks.

### Guiding Design Principles (Phase 2 Evolution: Milestones 10–14)

Following Phase 1 completion (Milestones 0–9), Phase 2 aligns `noema`'s I/O and continuous runtime with three core principles:

1. **Grammar & Dictionary Hydration as Training Accelerators:** Bootstrapping early concepts from WordNet definitions and self-supervised syntactic frames cuts training cost dramatically on single-GPU hardware, but verbal grammar is an *interface* — never a prerequisite for forming or reasoning with internal concepts.
2. **Per-Modality Input Pipelines Sharing One High-Level Blueprint + Delayed Sleep Unification:** `Text`, `Vision`, `Video`, `Audio`, `Motor`, and hardware `Sensor` streams each own a specialized front-end pipeline implementing the same 4-stage flow: **Preprocess → Modality Encoder (`256d`) → Match Modality Prototype or Induce Nameless `ConceptId` → Emit `SensoryFrame`**. An unfamiliar sight, sound, or sensor reading mints a nameless concept immediately — even if a word for the same thing already exists separately — and cross-modal identity merges duplicates (`UnifyConcepts`) only after co-occurrence or teaching consolidates in sleep.
3. **Endless Internal Loop Driving Decoupled Output Pipelines:** The internal stream of consciousness ticks continuously on an asynchronous clock and broadcasts its state to independent per-modality output pipelines (`LanguageOutputPipeline`, `MotorActuatorOutputPipeline`, `EegInspectorOutputPipeline`), with `ActiveInferencePolicy` gating action vs. silent rumination.
4. **MVP-First, Zero-Retrain Incremental Extension (`256d` Stable):** Deliver each capability as a minimal end-to-end working slice on top of the existing `DEFAULT_CONCEPT_DIM = 256` latent space. Preserve all 5 pre-trained checkpoints (`grounding_256d.bpk`, `workspace_jepa_256d.bpk`, `rim_specialists_256d.bpk`, `policy_256d.bpk`, `frame_learner_bilingual.json`) and CBOR snapshots across Milestones 10–14 using wrappers, backwards-compatible schemas, and lightweight modality adapters rather than retraining the entire stack from scratch (retraining from zero only if core latent dimensions or base `Module` tensor layouts intentionally change).

```text
[Text Pipeline]   ─┐
[Vision Pipeline] ─┤  4-stage blueprint per modality:
[Audio Pipeline]  ─┼─ preprocess ─► encode ─► match or mint NAMELESS ConceptId ─► SensoryFrame
[Sensor/Motor]    ─┘                                    │
                                                        ▼
                          ┌──────────────────────────────────────────────────────────┐
                          │   Endless Cognitive Stream (Async Global Workspace)      │
                          │   JEPA + Dynamic RIM Pool + Plasticity + Sleep Unify     │
                          └─────────────────────────────┬────────────────────────────┘
                                                        │ (ThoughtState broadcast, Active Inference gated)
                                                        ▼
                        [Language Output Pipeline]  [Motor/Actuator Pipeline]  [EEG UI]
```

---

## 2. Current System Design (Post-Milestone 12)

### 2.1 Workspace Crate Graph

```text
           ┌───────────────────────┐   ┌───────────────────────────┐
           │       noema-cli       │   │      noema-inspector      │  eframe 0.37 + egui + wgpu
           │ doctor|train-*|chat.. │   │  Live EEG & Hebbian Graph │
           └──────────┬────────────┘   └─────────────┬─────────────┘
                      └──────────────┬───────────────┘
                                     ▼
             ┌───────────────┬───────┴─────────┐
             │noema-workspace│   noema-grounding│  burn 0.22.1 (Vulkan / flex CPU) + image 0.25
             │CognitiveRuntime   VisionBackbone │
             │In/Out/Adapters│   DefProjector   │
             │RIM+Policy+VRAM│   InfoNCE+Hydrate│
             └───────┬───────┘─────────┬────────┘
                     └────────┬────────┘
                              ▼
             ┌──────────────────┐   ┌──────────────────┐
             │   noema-memory   │   │   noema-ingest   │  pure Rust (no burn/image)
             │ Flat [N×dim] Vec │   │ WNdb-3.0 Parser  │
             │ Hebbian + Homeo  │   │ CIFAR-100 Loader │
             │ Hopfield + CBOR  │   │ Streaming Fetch  │
             └────────┬─────────┘   └────────┬─────────┘
                      └──────────┬───────────┘
                                 ▼
                       ┌──────────────────┐
                       │    noema-core    │  ConceptId, ModalityId, SensoryFrame (+raw_features),
                       │                  │  ThoughtState, Speech/Motor/EEG, EEG Telemetry
                       └──────────────────┘
```

| Crate | Path | Neural / GPU | Responsibility |
|---|---|---|---|
| `noema-core` | [`crates/noema-core/src/lib.rs`](../crates/noema-core/src/lib.rs) | No | Domain types (`ConceptId`, `ModalityId`, `SensoryFrame` w/ optional `raw_features`, `RuntimeMemoryStats`, `ThoughtState`, `SpeechOutput`, `MotorActionKind`, `MotorCommand`, `EegNodeSnapshot`, `EegEdgeSnapshot`, `EegGraphSnapshot`, `EegPacket`, `CategoryId`, `SpecialistId`, `EmergentCategory`, `SpecialistKind`, `PolicyActionKind`, `LanguageTag`, `PartOfSpeech`, `SemanticCategory`, `SemanticRelationKind`, `ConceptNode` w/ `provisional`, `emergent_category`, `origin_modality`, & `nameless`, `SensoryInput`, `CognitiveAction` incl. `ConsolidatePerceptualAdapter`, `EpochTelemetry`), UTF-8 `.to_lowercase()` tokenization, POS-tagged English + Portuguese inflection candidates, L2/cosine/hash primitives, `DEFAULT_CONCEPT_DIM = 256`. |
| `noema-memory` | [`crates/noema-memory/src/lib.rs`](../crates/noema-memory/src/lib.rs) | No | Dual-tier `AssociativeMemory`: contiguous `[N * dim]` concept embeddings w/ dirty-row tracking & `embedding_row_count`, `modality_prototypes` + `modality_prototypes_for` + `update_perceptual_embedding`, `merged_into`, `IdentityEvidence`, `match_or_induce_perceptual_concept`, `record_cross_modal_coactivation`, `record_explicit_identity`, `unify_concepts_in_sleep`, compact row-indexed Hebbian adjacency graph, typed `ConceptRelation` store & `SavedFrameContext` buffer, `EmergentCategory` registry & sleep discovery (`discover_emergent_categories`), multilingual lexicon (`en`, `pt`), CBOR v3/v2/v1 snapshots (`save_cbor` / `load_cbor`), `EpisodicTrace` Hopfield ring buffer, homeostatic scaling/pruning, offline sleep consolidation, and provisional/emergent/relational grounding. |
| `noema-ingest` | [`crates/noema-ingest/src/lib.rs`](../crates/noema-ingest/src/lib.rs) | No | Streaming dataset downloader (`download.rs`), Princeton WordNet 3.0 WNDB parser (`wordnet.rs`), CIFAR-100 binary loader (`cifar100.rs`), and 100/100 coarse-disambiguated CIFAR-to-WordNet alignment. |
| `noema-grounding` | [`crates/noema-grounding/src/lib.rs`](../crates/noema-grounding/src/lib.rs) | Yes (`burn`) | Feature hashing & CIFAR-100 augmentation (`features.rs`), shared `VisionBackbone` + `DefinitionProjector` (`model.rs`), WordNet subgraph BFS + full-corpus top-up up to `100,000+` synsets (`lexicon.rs`), joint contrastive trainer (`train.rs`), validation & free-text probes (`eval.rs`), `.bpk` checkpointing, and `hydrate_grounded_memory` (`hydrate.rs`) with closed-class POS safety, WordNet hypernym spatial category refinement, core `MotionVerb` sense priority, and spatial `"place"` anchoring. |
| `noema-workspace` | [`crates/noema-workspace/src/lib.rs`](../crates/noema-workspace/src/lib.rs) | Yes (`burn`) | Multi-timescale `WorkspaceModel` + `.bpk` checkpointing (`model.rs`), VICReg + Truncated BPTT `train_jepa_bptt` (`world_model.rs`), GPU `VramMemoryIndex` (`vram_memory.rs`), symmetric `InputPipeline`s ([`input_pipeline.rs`](../crates/noema-workspace/src/input_pipeline.rs)), real perceptual encoders ([`perceptual.rs`](../crates/noema-workspace/src/perceptual.rs): `VisionFileOrFramePipeline`, `AudioSpectrogramPipeline`, `SensorTelemetryPipeline`), neural modal adapters + host cache ([`perceptual_adapter.rs`](../crates/noema-workspace/src/perceptual_adapter.rs): `ModalAdapterModule`, `HostAdapterCache`, `PerceptualAdapterBank`), decoupled `OutputPipeline`s ([`output_pipeline.rs`](../crates/noema-workspace/src/output_pipeline.rs)), endless background [`CognitiveRuntime`](../crates/noema-workspace/src/runtime.rs) (`runtime.rs`), `RimSpecialistBank` (`rim.rs`) + `DynamicRimPool` (`neurogenesis.rs`), `ActiveInferencePolicy` (`policy.rs`), lifelong & perceptual sleep plasticity [`SleepPlasticityEngine`](../crates/noema-workspace/src/plasticity.rs) (`plasticity.rs`), EN/PT generator (`generator.rs`), `SyntacticFrameLearner` (`frame_learner.rs`), `curriculum_pt.rs`, `session.rs`, `specialists.rs`, and `CognitiveEngine` (`engine.rs`). |
| `noema-cli` | [`crates/noema-cli/src/main.rs`](../crates/noema-cli/src/main.rs) | Yes (`burn`) | Hardware probe (`doctor`), demo (`demo`), trainers (`train-grounding`, `train-jepa`, `train-rim`, `train-pt`, `train-policy`), showcases (`perceptual-demo`, `stream-demo`, `modality-demo`, `neurogenesis-demo`, `plasticity-demo`, `grounded-demo`), interactive REPL (`chat` with `/lang`, `/see`, `/see-file`, `/hear-file`, `/telemetry`, `/sense`, `/unify`, `/teach`, `/inspect`, `/good`, `/bad`, `/prefer`, `/sleep`, `/stats`, `/save`), and 100k+ VRAM benchmark (`bench-vram`). |
| `noema-inspector` | [`crates/noema-inspector/src/main.rs`](../crates/noema-inspector/src/main.rs) | Yes (`burn` + `eframe`) | Live `egui` + `wgpu` visual EEG Inspector decoupled onto `CognitiveRuntime` + `EegOutputSubscriber` (zero engine lock on UI thread): Play/Pause + `2/5/10/20 Hz` stream clock, live `LanguageOutputPipeline` & `MotorCommand` readouts, 8-slot Workspace gauges, RIM Top-2 & `[DYN]` pool list, Active Inference bars w/ live feedback controls, 80-epoch sparklines, interactive `EegGraphSnapshot` w/ `Nameless`/Provisional/`Emergent` styling & tooltips, image/WAV/CSV perceptual file + telemetry senders, and headless `--smoke-test`. |

---

### 2.2 Continuous Epoch Loop (`CognitiveEngine::step`)

`CognitiveEngine` ([`crates/noema-workspace/src/engine.rs`](../crates/noema-workspace/src/engine.rs)) converts `WorkspaceModel`, `RimSpecialistBank`, and `ActiveInferencePolicy` into strict inference mode (`device.without_autodiff()` + `.valid()`) and mirrors `AssociativeMemory` into GPU buffers via [`VramMemoryIndex`](../crates/noema-workspace/src/vram_memory.rs) (`device = IntegratedGpu(0)`), performing **one packed `[7, dim]` upload** and **one fused 1D GPU-to-CPU readback per epoch** (`Tensor::cat([next_slots, next_pred, next_context, sparse_weights, policy_probs, free_energy], 0)`).

Each tick (`step(&mut self, input: SensoryInput)`) executes a deterministic 6-stage epoch:

1. **Reuse Cached Summary & Decay Working Activations:**
   - Reads host-cached `cached_workspace_summary` (`[dim]`), `cached_prev_pred`, and `cached_context_state` from the end of the prior epoch (eliminating start-of-step GPU stalls).
   - Decays short-term `working_activations` multiplicatively (`* 0.72`, pruning entries `< 0.12`).
2. **Modular Specialist Dispatch & Incremental VRAM Sync:**
   - `SensoryInput::Idle`: marks `is_idle = true` and increments `idle_streak`; sensory vector is zero (`[0.0; dim]`).
   - `SensoryInput::Utterance { lang, text }`: resets `idle_streak = 0`, updates `preferred_lang`, and runs `SyntacticLocationSpecialist::analyze` ([`crates/noema-workspace/src/specialists.rs`](../crates/noema-workspace/src/specialists.rs)) with syntactic POS hints (`resolve_lexeme_with_hint`).
   - `SensoryInput::VisualPrototype { embedding, label_hint }`: resets `idle_streak = 0`, L2-normalizes `embedding`, matches top-3 concepts above cosine `0.25` via `match_visual_prototype`, and optionally binds `label_hint` Hebbian-wise (`0.85 * sim`).
   - `SensoryInput::MultimodalEpisode { lang, text, visual_embedding }`: resets `idle_streak = 0`, runs `MultimodalLanguageSpecialist::ground` followed by `SyntacticLocationSpecialist::analyze`.
   - Calls `vram_index.sync_new_concepts(&memory)` so any zero-shot induced `ConceptId` is immediately uploaded to VRAM via owned `slice_assign` before associative recall.
   - Blends active concept/visual vectors into `sensory_vec` ($z_t$) and computes JEPA surprise `l2_distance(prev_pred_vec, &sensory_vec)` on non-idle stimulus ticks (`epoch > 1`).
3. **Context-Primed GPU Dual-Tier Associative Recall:**
   - Blends `workspace_summary` (`0.45`) with the trained slow-slot `cached_context_state` (`0.55`) into `recall_query` when non-zero, keeping internal thought and association priming anchored to persistent scene context during `Idle` ticks.
   - **GPU Semantic Search:** `VramMemoryIndex::search_semantic_topk` runs an `[N, dim] × [dim, 1]` GEMV in Vulkan VRAM (against up to `100,000+` concepts), retrieving exact top-24 cosine hits (`> 0.15`) via an $O(N)$ bounded floor scan.
   - **GPU Modern Hopfield Retrieval:** `VramMemoryIndex::hopfield_retrieve` computes
     $$\text{hopfield}(q, E) = \operatorname{normalize}\!\left(\operatorname{softmax}(\beta \, q E^T)\, E\right), \qquad \beta = 4.0$$
     directly inside the VRAM `[max_episodes, dim]` ring buffer.
   - **Combined Recall (`AssociativeMemory::recall_with_candidates`):** merges CPU Hebbian spreading activation (`act * w * 1.4`) from active neighbors' compact adjacency rows with GPU semantic hits (`sim * 0.65`), filters out active direct inputs, ranks `top_k = 5`, and blends their embeddings with `hopfield_vec` (`weight = 0.45`) into `memory_vec`.
4. **Online Hebbian Consolidation & Rich Episodic Storage:**
   - When `>= 2` concepts co-activate directly, strengthens symmetric synapses online (`strengthen_hebbian(..., lr = 0.08, decay = 0.01)`):
     $$w'_{ij} = \operatorname{clamp}\!\big((1 - \text{decay}) w_{ij} + \text{lr} \cdot a_i a_j,\; 0,\; 1\big)$$
   - Non-idle non-zero snapshots push an `EpisodicTrace` (`context_vec`, `active_concepts`, `prediction_surprise`, `origin_epoch`) into CPU `episodes` and copy the L2-normalized vector in place (`slice_assign`) into the GPU `episode_matrix` circular buffer.
5. **Offline Sleep Consolidation (`Idle` Streaks):**
   - When `is_idle` reaches `idle_trigger_streak` (`12` default) and repeats every `sleep_interval_ticks` (`25`), `CognitiveEngine` selects top `max_replay_episodes = 8` episodic traces scored by:
     $$\text{priority} = \frac{\text{prediction\_surprise} + 0.10}{1.0 + \text{replay\_count}}$$
     (down-ranking repeatedly replayed low-surprise traces where `replay_count >= 3 && surprise < 0.15`).
   - Runs one batched `[Q, dim] × [dim, N]` GPU GEMM (`search_semantic_batch_topk`, `top_k = 4`, `min_sim = 0.35`) to discover semantic bridges in VRAM.
   - Calls `AssociativeMemory::consolidate_sleep` (global decay `0.02`, surprise-weighted Hebbian replay, bridge wiring, `apply_homeostasis` degree cap `<= 48`, strict symmetry) and emits `CognitiveAction::ConsolidateSleep`.
6. **Competitive RIM Gating & Multi-Timescale Global Workspace (`RimSpecialistBank` + `WorkspaceModel`):**
   - `CausalTemporalSpecialist` blends `cached_context_state`, `memory_vec`, and `workspace_summary`; `SurpriseDetectorSpecialist` computes normalized prediction error residual `l2_normalize(sensory_vec - prev_pred_vec)`.
   - Packs `[sensory, memory, context_state, syn_vec, vis_vec, causal_vec, surprise_vec]` in a single `[7, dim]` tensor upload and advances `RimSpecialistBank::forward_step_single` (`k = 2` active winners) producing `workspace_write` and `sparse_weights`.
   - On non-idle stimulus ticks, blends `effective_sensory = normalize(0.80 * sensory + 0.20 * workspace_write)`; on `Idle` ticks keeps `effective_sensory = 0` so persistent 30-epoch spatial/contextual dynamics remain intact, modulating `effective_memory` (`0.85 * memory + 0.15 * workspace_write`).
   - Advances `WorkspaceModel::forward_step_full` (learned `slot_embed`, multi-timescale `keep_bias` `-0.4..+2.0`, per-slot `LayerNorm`, L2-normalized `pred_next` + slow `context_state`).
   - Flattens and concatenates `[next_slots, next_pred, next_context, sparse_weights]` along axis `0`, executes ONE GPU readback, records active `SpecialistKind` winners and host caches, and emits `EpochTelemetry`.

#### Self-Supervised JEPA World-Model Training (`world_model.rs` & `noema train-jepa`)
- **Checkpoint Serialization:** Saves/loads trained weights via Burn `.bpk` (`ModuleRecord`, default `data/checkpoints/workspace_jepa_256d.bpk`; automatically loaded by `noema grounded-demo` when present).
- **Pre-Normalization VICReg + Inter-Slot Gram Diversity (`compute_vicreg_losses`):**
  - Applied to pre-L2-normalization tensors `pred_raw` and `context_raw` (`[M, dim]`) plus unit-normalized slots `[M, K, dim]`:
    $$\mathcal{L}_{\text{var}} = \frac{1}{D}\sum_{j=1}^D \max\!\big(0,\; \gamma - \sqrt{\operatorname{Var}(H_{:,j}) + 10^{-4}}\big), \qquad \mathcal{L}_{\text{cov}} = \frac{1}{D}\sum_{i \neq j} C(H)_{ij}^2$$
    $$\mathcal{L}_{\text{slot}} = \frac{1}{M K (K - 1)} \sum_{m, a \neq b} \langle \hat{s}_{m,a}, \hat{s}_{m,b} \rangle^2$$
- **Truncated BPTT Loop (`train_jepa_bptt`):**
  - Unrolls episodes of length `32–34` in `chunk_len = 8` chunks, calling `slots = slots.detach()` between chunks.
  - Trains `pred_next` via `next_active_mask`-masked cosine distance (skipping `Idle` next-steps so 1-step predictions never collapse toward zero) alongside persistent `context_state` cosine loss over every step (`Idle` ticks included), with `VicRegJepaConfig` defaults (`lambda_pred = 1.0`, `lambda_ctx = 1.0`, `lambda_var = 0.65`, `lambda_cov = 0.04`, `lambda_slot_div = 0.15`, `var_gamma = 1.0`).
  - `noema train-jepa` trains over `320` episodes (`160` WordNet narrative sequences across 12 locations + `160` CIFAR-100 `train.bin` visual sequences) and validates held-out convergence over `80` episodes (`40` unseen narrative phrasings + `40` unseen `test.bin` sequences) plus three live `CognitiveEngine` 30-epoch persistence & switch probes.

---

### 2.3 Multimodal Grounding Pipeline (`noema-ingest` + `noema-grounding`)

Addresses the 2016 design question *"como é feito a classificação em massa de diferentes tipos de imagens? uma RN para cada tipo?"* with a **single shared convolutional vision backbone** and a **dictionary/ontology projector** mapped onto a **shared `256d` L2-normalized conceptual hypersphere**.

```text
  RGB Image [B, 3, 32, 32]                WordNet Gloss + Optional Lemma + POS + Cat
           │                                                │
           ▼                                                ▼
  VisionBackbone (base=48)                      DefinitionProjector
  stem(3→48) + s1(48→96,res)                    16,384-bucket L1-weighted tokens (256d)
  + s2(96→192,res) + s3(192→256)                + pos_embed (32d) + cat_embed (32d)
  + GlobalAvgPool + MLP(256→256)                + Linear(320→384)→LN→GELU→Linear(384→256)
           │                                                │
           ▼                                                ▼
      v ∈ ℝ^256 (‖v‖₂ = 1)                             u ∈ ℝ^256 (‖u‖₂ = 1)
           └──────────────────┬─────────────────────────────┘
                              ▼
             L_total = L_vis(InfoNCE) + 0.5 * [ L_def(Sym-InfoNCE) + 0.20 * L_rel(Margin-Hinge) ]
```

#### Data Ingestion (`noema-ingest`)
- **Streaming Acquisition ([`download.rs`](../crates/noema-ingest/src/download.rs)):** Fetches `WNdb-3.0.tar.gz` (`https://wordnetcode.princeton.edu/3.0/WNdb-3.0.tar.gz`) and `cifar-100-binary.tar.gz` (`https://www.cs.toronto.edu/~kriz/cifar-100-binary.tar.gz`) with `ureq 3.6` (`resp.body_mut().as_reader()`, `timeout_global(None)`, `timeout_connect(30s)`, `timeout_per_read(60s)`), writing `.part` staging files cleanly and extracting exact required basenames (`data.{noun,verb,adj,adv}`, `train.bin`, `test.bin`, `{fine,coarse}_label_names.txt`).
- **WordNet 3.0 Parser ([`wordnet.rs`](../crates/noema-ingest/src/wordnet.rs)):**
  - Parses hexadecimal `w_cnt` vs decimal `p_cnt`; folds satellite adjectives `'s'` onto `'a'`; strips syntactic markers `(a)`/`(p)`/`(ip)` from lemmas; reads files via `fs::read` + `String::from_utf8_lossy` to tolerate occasional Latin-1 characters.
  - Maps WNDB `lex_filenum` onto `SemanticCategory` and `PartOfSpeech` (e.g., noun `15` → `Location`, verb `38` → `MotionVerb`).
  - Maps WNDB pointers onto `SemanticRelationKind` (`@`/`@i` Hypernym, `~`/`~i` Hyponym, `#m`/`#s`/`#p` Holonym, `%m`/`%s`/`%p` Meronym, `&`/`=` Similar).
- **CIFAR-100 Loader & Sense Alignment ([`cifar100.rs`](../crates/noema-ingest/src/cifar100.rs)):**
  - Loads `3074`-byte binary records (`[coarse, fine, 3072 CHW RGB]`) for `50,000` train and `10,000` test images across `100` fine classes.
  - Deterministically aligns all `100/100` CIFAR-100 fine classes to Princeton WordNet noun synsets using a coarse-category scorer (`score_synset_for_coarse` checking `lex_filenum` + depth-bounded hypernym keywords + fine-name heuristics).
- **Subgraph Curation ([`lexicon.rs`](../crates/noema-grounding/src/lexicon.rs)):**
  - `SelectedLexicon::build` reserves indices `0..100` for the 100 visual CIFAR-WordNet synsets, ensures 25 core narrative/spatial anchor lemmas (`beach`, `ocean`, `forest`, `kitchen`, `walk`, `enter`, etc.) include distinct grammatical roles (`Noun`, `Verb`, `MotionVerb`), runs BFS over WordNet semantic relations, and deterministically fills up to `max_concepts` from sorted WordNet synsets when BFS components complete (supporting `100,000+` real concepts).

#### Model & Contrastive Training (`noema-grounding`)
- **`VisionBackbone` ([`model.rs`](../crates/noema-grounding/src/model.rs)):** Shared residual CNN (`base = 48`: channels `48 -> 96 -> 192 -> 256`, stride-2 downsampling + residual `3x3` blocks + `GroupNorm` with `>= 8` channels/group + GELU + global mean pool + 2-layer `fc1/fc2` projection + L2 row normalization). Image preprocessing applies per-channel CIFAR mean/std normalization plus random horizontal flip (`p = 0.5`) and `±4px` zero-padded random shift during training.
- **`DefinitionProjector` ([`features.rs`](../crates/noema-grounding/src/features.rs), [`model.rs`](../crates/noema-grounding/src/model.rs)):**
  - Hashes optional lemmas (`weight 2.4` + split words `1.5`), gloss content words (`1.0`, excluding 34 common stopwords), 4–5 char prefix stems (`* 0.55`), and sliding 4-char n-grams (`* 0.30`) via `stable_hash` into `VOCAB_BUCKETS = 16,384` buckets, selecting the top `MAX_TEXT_FEATURES = 32` L1-normalized entries.
  - Pools weighted token embeddings (`256d`) and concatenates `pos_embed` (`16 -> 32d`) + `cat_embed` (`16 -> 32d`) → `Linear(320 -> 384) -> LayerNorm -> GELU -> Linear(384 -> 256)` → L2 row normalization.
- **Joint Contrastive Objective ([`train.rs`](../crates/noema-grounding/src/train.rs)):**
  - Defaults: `dim = 256`, `epochs = 12`, `batch_size = 128`, `def_batch_size = 96`, `def_loss_weight = 0.5`, `temperature_inv = 14.0`, AdamW (`weight_decay = 1e-4`, gradient norm clip `1.0`), cosine LR decay (`2.5e-3 -> 2.5e-4`).
  - **`L_vis`:** Contrastive cross-entropy between augmented CIFAR-100 images and the `100` visual WordNet synsets (with **50% random headword/POS/category masking** per step so visual concepts align with definition meaning, not only headword strings).
  - **`L_def`:** Symmetric InfoNCE across strictly unique shuffled batches (`def_n = 96`) matching unmasked concepts (`lemmas + gloss + POS + Cat`) against **headword-masked raw glosses** (`None, gloss, POS=Unknown, Cat=Unknown`), plus a **WordNet relational margin-hinge** (`rel_n = 32` sampled edges):
    $$\mathcal{L}_{\text{rel}} = 0.20 \cdot \mathbb{E}_{(u,v)}\!\left[\max(0,\; 0.35 - \langle u, v \rangle)^2\right]$$
- **Serialization & Memory Hydration ([`hydrate.rs`](../crates/noema-grounding/src/hydrate.rs)):**
  - Saves/loads checkpoints in Burn `.bpk` format via `ModuleRecord` (`data/checkpoints/grounding_256d.bpk`).
  - `hydrate_grounded_memory` encodes all `SelectedLexicon` concepts in `1024`-sized GPU batches, computes `32`-sample averaged `VisionBackbone` prototypes per CIFAR class, binds lemmas (and `spaced` underscores plus `"fridge"` alias), raises episodic capacity to `2,048`, wires WordNet relation edges as symmetric Hebbian synapses (`0.72`), registers `WordNetCorpus` exceptions, refines `Location` noun categories along bounded depth-6 WordNet hypernym chains (`refine_hydrated_category`) without altering `DefinitionProjector` inputs (`grounding_256d.bpk`), promotes core `MotionVerb` senses (`enter`, `walk`, `go`, `run`, `arrive`, `travel`), seeds closed-class English function words (`canonical_pos`-aware), and anchors `"place"` to `SemanticCategory::Location` → yielding **4,072–100,069+ hydrated concepts** in `AssociativeMemory(256)`.

---

### 2.4 Lexical Resolution & Cross-Lingual Grounding

1. **Bidirectional POS-Aware Resolution Cascade (`AssociativeMemory::resolve_lexeme_with_hint` + `SyntacticRelationalSpecialist`):**
   - Pass 1a resolves `(LanguageTag, normalized_surface)` → irregular `exceptions` → morphological verb/noun candidates (`english_lemma_candidates_with_pos`) using left-context syntactic POS hints.
   - Pass 1b applies bidirectional lookahead refinement (disambiguating modal verbs vs CIFAR/WordNet nouns, pre-nominal adjectives vs verb homographs like `"warm"` before unknown noun heads, and finite verbs before determiners/prepositions).
2. **4-Category Zero-Shot Concept Induction (`classify_unknown_in_frame`):**
   - Uses left/right anchor extraction (skipping known adjectives and degree adverbs via `resolve_anchors_left`), prior-clause `MotionVerb` spatial vs infinitive `"to"` disambiguation, subword morphology, and visual category cosine similarity (`AssociativeMemory::visual_category_similarities`) to induce unknown words across **`Location`**, **`PhysicalObject`**, **`Action`**, and **`Property`** above margin thresholds (`score >= 1.6`, `margin >= 0.25`), linking them to category prototypes (`category_prototype`) and canonical anchors (`place`, `object`/`thing`, `action`, `property`).
3. **One-Shot Cross-Lingual Binding (`SpatialVisualSpecialist` / `MultimodalLanguageSpecialist`):**
   - Given `MultimodalEpisode { lang, text, visual_embedding }`, matches `visual_embedding` against stored `visual_prototypes` (`cos >= 0.25`), exposes 4-category visual similarities for multimodal disambiguation, and binds single/pair foreign surface words in `lang` (e.g., `pt:"floresta"`) directly onto the matched visual `ConceptId` without touching weights or English bindings.

---

### 2.5 Competitive RIM Specialists (`crates/noema-workspace/src/rim.rs`)

Transforms modular specialists into **4 independent Recurrent Independent Mechanisms (`RimCell`)** competing via sparse Top-2 routing (`RimSpecialistBank`, saved as `data/checkpoints/rim_specialists_256d.bpk` and auto-loaded by `noema grounded-demo`):

- **4 Independent Mechanisms (`SpecialistKind`):**
  1. `SyntacticRelational` (`keep_bias = 0.0`): lexical/syntactic relations and zero-shot argument induction.
  2. `SpatialVisual` (`keep_bias = 0.2`): visual prototype perception and spatial-object multimodal disambiguation.
  3. `CausalTemporal` (`keep_bias = 1.4`): slow workspace continuity and episodic memory carryover across `Idle` ticks.
  4. `SurpriseDetector` (`keep_bias = -0.3`): latent JEPA prediction residual $z_t - \hat{z}_t$ detecting sudden context shifts and novel inputs.
- **Zero-Readback GPU Top-$k$ Competition & Strict State Freeze:**
  - Key-value router queries (`router_hidden -> router_query` dot `specialist_keys`) combine with modality/surprise inductive priors (`RimCueFeatures::prior_logits * 1.25`).
  - Rank counts computed purely in Vulkan tensors via pairwise `greater` + `lower_elem(k)` with deterministic index tie-breaking (zero GPU-to-CPU barriers during competition), followed by finite `-1e4` masking, masked sparse `softmax`, and sparse cross-specialist attention (`comm_q/k/v/out` + `LayerNorm`) over active winners only.
  - Unselected specialists (`topk_mask == 0.0`) remain **strictly frozen** (`next_states = mask * comm_updated + (1 - mask) * prev_states`), ensuring modular parameter & state isolation.

---

### 2.6 Self-Supervised Bilingual Frame Learning & Shared Concept Acquisition (`frame_learner.rs` + `curriculum_pt.rs`)

- **Language-Agnostic Bidirectional Disambiguation (`resolve_tokens_bidirectional`):** Pass 1a uses left `Determiner`/`SpatialPreposition` (`Noun`), subject (`Verb`), and property-`Adverb` (`Adjective`) cues alongside `english_lemma_candidates_with_pos` / `portuguese_lemma_candidates_with_pos` (UTF-8 `.to_lowercase()` preserving `"é"`/`"e"`, `"à"`/`"a"`). Pass 1b inspects right lookahead via `(PartOfSpeech, SemanticCategory)` flags (`prev_is_linking`, `prev_is_modal`, `prev_is_degree_adv`) — resolving both English pre-nominal adjectives and Portuguese post-nominal / predicative adjectives uniformly without English-only surface checks.
- **Per-Language Self-Supervised Frame Learner (`crates/noema-workspace/src/frame_learner.rs`):** Replaces hardcoded English zero-shot grammar rules when trained (`is_ready`: `observations >= 12` and all 4 classes seen). `extract_frame_features` extracts structural POS/Category unigrams, surround bigrams/trigrams (`l2_l1_r1`), modifier-skipping anchors (`resolve_structural_anchors`), clause flags (`has_prior_motion`, `has_prior_copula`, `has_prior_spatial`, `has_right_verb`, `has_right_noun`), and subtle (`0.35`) UTF-8 2/3-char suffixes. Training (`train_from_corpus`) masks each known content token across unlabeled utterances in `lang` with class-balanced weighting; live turns also run online updates (`observe_resolved_online`). Serializes via `frame_learner_bilingual.json` and fuses visual category priors in multimodal episodes.
- **3-Stage Portuguese Curriculum (`crates/noema-workspace/src/curriculum_pt.rs`):** Attaches `LanguageTag::pt()` strictly onto existing `ConceptId`s (Stage 1 visual episodes + Stage 2 contextual function/verb/adjective bindings + Stage 3 self-supervised EN/PT frame learning and live PT sleep), achieving `0` duplicate concepts and bidirectional `EN↔PT` conceptual recall.

---

### 2.7 Active Inference Policy, Compositional Speech & Live EEG Inspector (`policy.rs` + `generator.rs` + `session.rs` + `noema-inspector`)

- **Autonomous Action Policy ([`policy.rs`](../crates/noema-workspace/src/policy.rs)):** Computes posterior probabilities over `[InternalRuminate, FocusAssociation, StoreEpisode, EmitConceptualResponse]` via $\text{softmax}(\text{actor\_logits} - \gamma \, G(\pi))$ over L2-normalized `[workspace_summary, context_state]` paired with 8 real-time epistemic/pragmatic cues (`PolicyCueFeatures`) and an Actor-Critic value baseline (`data/checkpoints/policy_256d.bpk`). Fuses cleanly into `CognitiveEngine`'s single end-of-step GPU-to-CPU readback along with scalar free energy $F = -\ln \sum_\pi \exp(\text{logit}_\pi)$.
- **Compositional Language Generator ([`generator.rs`](../crates/noema-workspace/src/generator.rs)):** Replaces bracketed `[label, ...]` summaries with grounded phrases in `"en"` (`Adj + Noun`, `; recalling ...`) and `"pt"` (`Noun + Adj`, `; lembrando ...`), verbalizing zero-shot induction, provisional induction, natural-language `IsA` relations, sleep category materializations, cross-lingual bindings, narrative clauses, and perceptual scenes directly from `ConceptId` semantic/syntactic roles.
- **Persistent Live Teaching & Visual Inspector ([`session.rs`](../crates/noema-workspace/src/session.rs), `noema chat`, [`noema-inspector`](../crates/noema-inspector/src/main.rs)):** `AssociativeMemory` serializes its entire `[N * dim]` vectors, Hebbian synapses, typed `ConceptRelation`s, emergent categories, saved frame contexts, visual prototypes, Hopfield episodes, and multilingual lexicons atomically in CBOR (`memory.cbor` v2, reading legacy v1 cleanly) alongside `frame_learner.json` so live conversational teaching (`/lang`, `/see`, `/teach`, `/inspect`, `/sleep`) and visual EEG inspection persist cleanly across restarts.

---

### 2.8 Open-Ended Ontology: Provisional Concepts, Natural-Language `IsA` Grounding & Emergent Categories in Sleep

Evolves `noema` from a closed 4-category induction model into an expandable ontology capable of admitting uncertainty during wakefulness, learning definitions conversationally, and consolidating recurring abstractions into new distributional categories during sleep:

1. **Epistemic Humility & Provisional Induction (`induce_provisional_concept`):** Ambiguous or pre-determiner relational slots (`[MotionVerb] + <UNK> + [Determiner]`, e.g., `"she walks glorb the sun"`) are no longer force-labeled as `Location`. Both `classify_unknown_in_frame` and `SyntacticFrameLearner::predict_unknown` abstain when no emergent class claims the slot, causing `SyntacticRelationalSpecialist` to induce a `provisional = true` node (`SemanticCategory::Unknown`, `PartOfSpeech::Unknown`) connected via Hebbian synapses (`0.28–0.75`) to its active context neighbors and capture its `SavedFrameContext`.
2. **Natural-Language Definitional Learner (`try_learn_definitional_relation` + `learn_definitional_relation`):** Recognizes English and Portuguese copular `IsA` patterns (`"[Det?] X is/was/are/é/era/são a/an/um/uma [kind/type/tipo of/de]? Y"`, rejecting `Pronoun` subjects so `"it is a quendel"` / `"isso é uma quendel"` remain nominal zero-shot inductions). Records a directed `SemanticRelationKind::Hypernym` edge, strengthens their Hebbian synapse (`0.72`), smoothly pulls `X`'s `256d` vector toward `Y`'s vector (`alpha = 0.40–0.55`), syncs only dirty matrix rows into VRAM in place (`VramMemoryIndex::sync_modified_rows`), updates `X`'s gloss, and skips copular frame capture so definitional syntax never masquerades as distributional usage.
3. **Sleep Category Discovery & Dynamic $4+K$ Frame Expansion (`discover_emergent_categories` + `SyntacticFrameLearner`):** During `ConsolidateSleep`, any non-generic `Hypernym` anchor reaching `min_emergent_cluster_members` (`>= 3`) with cluster cosine cohesion `>= 0.38` materializes an [`EmergentCategory`](../crates/noema-core/src/lib.rs) (`CategoryId`), clears `provisional` on its members, gently aligns member embeddings to the centroid (`0.20`), emits `CognitiveAction::MaterializeCategory`, and dynamically expands `SyntacticFrameLearner` (`LanguageFrameModel` `Vec<f32>` columns + contrastive replay with frozen base columns `0..4`) so future unseen words in the same slot generalize zero-shot without forgetting base categories.

---

### 2.9 Dynamic RIM Neurogenesis & Sleep Homeostasis (`neurogenesis.rs`)

Completes Milestone 8 by growing the 4 fixed core RIM cells into an open `M = 4 + K` competitive pool ([`DynamicRimPool`](../crates/noema-workspace/src/neurogenesis.rs)) without altering `rim_specialists_256d.bpk`:

1. **Vectorized $4 + K$ GPU Competition & Strict Freeze (`forward_step_single`):** Wraps `RimSpecialistBank` alongside `Vec<DynamicRimSpecialist>` (`K <= max_dynamic_specialists`, default `8`) and cached GPU-resident transposed matrices (`cached_init_keys_t` `[d_k, k_dyn]`, `cached_centroids_t` `[d, k_dyn]`) rebuilt on spawn/merge/prune/load so steady-state execution adds zero host-to-GPU uploads per step. Computes GPU Top-2 masks across all `M = 4 + K` logits without intermediate readbacks and freezes all `M - 2` unselected rows.
2. **Wakefulness Gap Detection (`observe_awake_step`):** Separates current-epoch direct sensory match strength (`direct_top_strength`) from temporally decayed `working_activations` and records unexplained high-surprise inputs (`prediction_surprise >= novelty_surprise_threshold`) into `novelty_buffer` only when triggered by genuinely unexplained gaps (`has_visual && direct_top_strength < 0.45`, `unknown_ratio > 0.0 || has_provisional_or_emergent`, or `direct_top_strength < 0.48`), keeping familiar corpus streams (`bench-vram`, `grounded-demo`) at `0` false spawns.
3. **Isolated Sleep Neurogenesis (`sleep_neurogenesis_and_pruning`):** Clusters recurring novel samples (cosine `>= 0.52`, `min_cluster_samples = 5`, plus emergent-category triggers), initializes a [`DynamicRimCellModule`](../crates/noema-workspace/src/neurogenesis.rs) keyed toward the normalized semantic centroid, and trains **only** that new module in autodiff via `24` AdamW steps on Vulkan (`base` and existing dynamic cells stay frozen), balancing positive cluster write alignment against contrastive familiar anti-hijack routing and key-repulsion penalties (`routing_margin = 1.4`), emitting `CognitiveAction::SpawnSpecialist` and extending `rim_states`.
4. **Homeostatic Merging, Pruning & Persistence:** During sleep consolidation, merges redundant dynamic pairs (`cos(centroid) >= 0.85 && cos(key) >= 0.78`, `reason="redundant_merge"`), prunes cells inactive for `prune_after_idle_sleeps` cycles past grace sleep (`reason="underutilized"`), emits `CognitiveAction::PruneSpecialist`, verbalizes lifecycle events via [`generator.rs`](../crates/noema-workspace/src/generator.rs), and persists active dynamic specialists atomically alongside live sessions (`dynamic_rims.json` + `.bpk` checkpoints loaded cleanly via `load_dynamic_rims_into_engine`).

---

### 2.10 Lifelong Sleep Plasticity: Mixed-Replay JEPA & Policy Consolidation (`plasticity.rs`)

Adds genuine lifelong neural weight adaptation ([`SleepPlasticityEngine`](../crates/noema-workspace/src/plasticity.rs)) during `ConsolidateSleep` so `WorkspaceModel` (JEPA) and `ActiveInferencePolicy` continuously adapt from live online interaction without catastrophic forgetting:

1. **Wakefulness Trajectory & Explicit Feedback Capture (`observe_step`, `record_policy_feedback`):** Records CPU-side trajectory snapshots (`sensory_vec`, `memory_vec`, `running_scene_ctx` EMA) at zero GPU sync cost. Sliding JEPA windows (`window_len = 8`, `stride = 6`) are promoted to `pending_jepa_windows` only when `>= 2` active transitions and `>= 2` novel steps (`direct_top_strength < 0.60`, `unknown_ratio > 0.0`, or provisional/emergent concept) occur, preventing gratuitous retraining on routine familiar streams. Implicit policy disagreement (`chosen_action != epistemic_best`) and live user feedback (`/good`, `/bad`, `/prefer <action>`, Inspector buttons -> weighted at `explicit_feedback_weight = 4.5`) populate `explicit_policy_memory` / `pending_policy_samples`.
2. **Mixed-Replay JEPA Consolidation + Batched Teacher Distillation (`consolidate_jepa`):** Reuses [`unroll_bptt_chunk`](../crates/noema-workspace/src/world_model.rs) with VICReg regularization on up to `8` live windows mixed against protected Hebbian-walk + promoted replay anchors (`base_jepa_anchors` + `promoted_jepa_anchors`). Precomputes teacher `pred_next` / `context_state` targets in a batched 2-sync readback before autodiff and accepts weights only if finite and `last_drift <= max_anchor_drift` (`0.45`).
3. **Mixed-Replay Policy Consolidation + KL Trust-Region Gate (`consolidate_policy`):** Prioritizes explicit feedback samples over up to `64` grounded policy anchor samples from `policy_anchor_reservoir` (generated via [`build_policy_training_dataset`](../crates/noema-workspace/src/policy.rs)) under weighted cross-entropy + value MSE + KL teacher distillation (`lambda_policy_distill = 1.45`), accepting updates only when `last_kl <= max_policy_kl` (`0.20`).
4. **Session Persistence of Adapted Neural Weights ([`session.rs`](../crates/noema-workspace/src/session.rs)):** `save_live_session` saves adapted `workspace_jepa.bpk` and `policy.bpk` whenever `neural_plasticity_updates() > 0`, and `load_session_neural_state_into_engine` restores `workspace_jepa.bpk`, `policy.bpk`, and dynamic RIMs cleanly upon restart.

---

### 2.11 Per-Modality Input Pipelines, Nameless Perceptual Concepts & Sleep Concept Unification ([`input_pipeline.rs`](../crates/noema-workspace/src/input_pipeline.rs))

Implements the Milestone 10 zero-retrain MVP across `noema-core`, `noema-memory`, `noema-workspace`, `noema-cli`, and `noema-inspector`:

1. **Uniform `InputPipeline` Contract (`TextInputPipeline`, `VisionInputPipeline`, `AudioInputPipeline`, `SensorInputPipeline`):** Each modality channel produces a unit-normalized [`SensoryFrame`](../crates/noema-core/src/lib.rs) carrying [`ModalityId`](../crates/noema-core/src/lib.rs), a `256d` embedding (via zero-retrain Johnson-Lindenstrauss band projection `project_numeric_bands` for `audio`/`sensor`/`motor` or dense unit features for `vision`), optional text captions, and provenance summary, routed through [`SensoryInput::PerceptualFrame`](../crates/noema-core/src/lib.rs) and [`SensoryInput::MultiFrame`](../crates/noema-core/src/lib.rs).
2. **Nameless Perceptual Concept Induction (`match_or_induce_perceptual_concept`, `modality_prototypes`):** Replaces the single `visual_prototype` ceiling with per-concept multi-modality prototypes `HashMap<(ConceptId, ModalityId), Vec<f32>>` (preserving `visual_prototypes` + CBOR v1/v2/v3 compatibility). When a non-verbal `SensoryFrame` fails to match an existing prototype in its modality (`vision < 0.58`, `audio`/`sensor` `< 0.68`), `process_perceptual_frame` mints a brand-new **`nameless = true` `ConceptId`** (`ConceptNode.origin_modality = Some(modality)`) and emits `CognitiveAction::InducePerceptualConcept`, keeping perceptual concepts distinct from pre-existing lexical entries during wakefulness while reusing the same `ConceptId` on repeated observations.
3. **Sleep Concept Unification (`record_cross_modal_coactivation`, `teach_identity`, `unify_concepts_in_sleep`):** Wakefulness cross-modal co-activation (strictly guarded on complementary modalities with `>= 1` nameless non-closed-class concept) or explicit `CognitiveEngine::teach_identity(a, b)` (`/unify` / Inspector `Link`) accumulates `IdentityEvidence`. During `ConsolidateSleep`, qualifying pairs emit `CognitiveAction::UnifyConcepts { keep, absorbed, ... }`, merging prototypes, lexemes, relations, episodes, saved frames, `O(deg)` Hebbian synapses, `working_activations`, and alias redirects (`merged_into`) in place while zeroing absorbed VRAM rows cleanly (`dirty_embedding_rows` + `embedding_row_count`).

---

### 2.12 Endless Real-Time Loop (`CognitiveRuntime`) & Decoupled Output Pipelines ([`runtime.rs`](../crates/noema-workspace/src/runtime.rs), [`output_pipeline.rs`](../crates/noema-workspace/src/output_pipeline.rs))

Completes Milestone 11 by decoupling `CognitiveEngine` onto an autonomous background clock feeding independent downstream `OutputPipeline` channels over `std::sync::mpsc`:

1. **Background Neural Thread (`CognitiveRuntime` + `RuntimeHandle`):** Owns `CognitiveEngine` inside a dedicated `"noema-cognitive-loop"` worker thread (`Send`-safe across `burn 0.22.1` Vulkan), accepting non-blocking `SensoryInput`/`SensoryFrame` feeds, coalescing concurrent `Frame` bursts (up to `max_batch_frames = 8`) into `PerceptualFrame`/`MultiFrame`, maintaining fixed-rate `next_tick_at` `Idle` ticking (pausable at 0% idle CPU or run unthrottled at `tick_hz = 0.0`), triggering organic `ConsolidateSleep` during uninterrupted `Idle` streaks, and servicing synchronous control/inspection queries (`step_and_wait`, `trigger_sleep`, `bind_translation`, `teach_identity`, `resolve_concept_ref`, `record_feedback`, `save_session`, `stats`, `reset_stats`).
2. **Decoupled `ThoughtState` Broadcast & Output Channels (`OutputPipeline`, `OutputSubscriber`):** Every epoch builds one pure-domain [`ThoughtState`](../crates/noema-core/src/lib.rs) snapshot (`epoch`, `elapsed_ms`, `step_latency_ms`, `is_idle`, `idle_streak`, `sleep_cycles`, `EpochTelemetry`, `context_state`, `RuntimeMemoryStats`) and notifies attached subscribers without blocking:
   - **`LanguageOutputPipeline`** -> [`SpeechOutput`](../crates/noema-core/src/lib.rs): enforces strict idle silence inhibition whenever `InternalRuminate` dominates without milestone actions or strong `EmitConceptualResponse` probability (`>= 0.36`), deduplicates repeated non-milestone phrases within `repeat_cooldown_epochs = 3`, and lets milestones (`MaterializeCategory`, `SpawnSpecialist`, `PruneSpecialist`, `UnifyConcepts`, `ConsolidateNeuralWeights`, induction/relation) speak transparently.
   - **`MotorActuatorOutputPipeline`** -> [`MotorCommand`](../crates/noema-core/src/lib.rs): projects `context_state` onto 3 deterministic basis axes bounded in `[-1.0, 1.0]` (`[linear_vel, angular_yaw, gaze_pitch]`) via `.tanh()`, suppresses involuntary motor twitches during idle rumination, emits `Explore` on novel perceptual induction / high surprise, `Approach`/`OrientFocus` on active `FocusAssociation`, and `Rest` on `ConsolidateSleep`.
   - **`EegOutputSubscriber` / `EegInspectorOutputPipeline`** -> [`EegPacket`](../crates/noema-core/src/lib.rs): builds [`EegGraphSnapshot`](../crates/noema-core/src/lib.rs) (active + outer recalled/hypernym/primary-neighbor nodes, edges, emergent categories, dynamic specialists) directly on the neural thread so [`noema-inspector`](../crates/noema-inspector/src/main.rs) renders lock-free from `mpsc::Receiver<EegPacket>` with `Play/Pause`, `2/5/10/20 Hz` selector, and live Language/Motor readouts.

---

### 2.13 Real Perceptual Encoders & Sleep Modal Adapter Plasticity ([`perceptual.rs`](../crates/noema-workspace/src/perceptual.rs), [`perceptual_adapter.rs`](../crates/noema-workspace/src/perceptual_adapter.rs))

Completes Milestone 12 without retraining any of the 5 existing `256d` checkpoints from scratch:

1. **Real Perceptual Front-Ends (`VisionFileOrFramePipeline`, `AudioSpectrogramPipeline`, `SensorTelemetryPipeline`):**
   - **Vision / Video (`96d`):** [`VisionFileOrFramePipeline`](../crates/noema-workspace/src/perceptual.rs) decodes arbitrary-resolution `.png`/`.jpg`/`.jpeg`/`.ppm` images (`image = 0.25` with zero new transitive crates added to `Cargo.lock`) and `VideoClip` frame sequences into a block zero-mean normalized `96d` descriptor (global/foreground HSV histograms, 3 concentric illumination-normalized radial chromaticity rings, multi-scale `64×64`/`32×32` z-scored Sobel orientation & patch texture statistics, and multi-crop `full`/`75%`/`55%` contrast summaries; `Video` clips add temporal motion modulation).
   - **Audio (`64d`):** [`AudioSpectrogramPipeline`](../crates/noema-workspace/src/perceptual.rs) parses uncompressed RIFF/WAVE (`read_wav_mono` PCM 8/16/24/32-bit + float32) and waveforms via pre-emphasis (`0.97`), RMS loudness normalization, Hann-windowed 256-point Radix-2 FFT, and a 24-band Mel filterbank (`60 Hz` to Nyquist) into `64d` descriptors (mean & std log-mel, spectral/temporal stats, and DCT-II cepstral coefficients $c_1\dots c_8$).
   - **Sensor / Motor Telemetry (`48d`):** [`SensorTelemetryPipeline`](../crates/noema-workspace/src/perceptual.rs) reads multi-channel numeric series or CSV files (`read_telemetry_csv`), extracting `48d` descriptors (up to 8 folded channel profiles × `[mean, std, span, slope, lag-1 autocorr]` + 8 global cross-channel coupling/jerk/entropy stats).
   - All emitted [`SensoryFrame`](../crates/noema-core/src/lib.rs) packets carry `raw_features: Option<Vec<f32>>` alongside their `project_perceptual_base` `256d` embedding.
2. **Residual `ModalAdapterModule` & Zero-Stall `HostAdapterCache` ([`perceptual_adapter.rs`](../crates/noema-workspace/src/perceptual_adapter.rs)):**
   - Each non-text modality owns a residual adapter `l2_norm(raw @ base_matrix + 0.45 * fc2(gelu(norm(fc1(raw)))))` mapping `in_dim -> 256d` while preserving the deterministic base projection prior (`perceptual_adapter_<modality>.bpk` + `perceptual_adapters.json` in [`session.rs`](../crates/noema-workspace/src/session.rs)).
   - During awake `CognitiveEngine::step` calls, adapted modalities execute through `HostAdapterCache` (`< 0.05 ms` pure CPU parity `< 1e-4` vs GPU tensors) with **zero Vulkan synchronization stalls**.
3. **Sleep Perceptual Plasticity (`consolidate_perceptual_adapters` in [`plasticity.rs`](../crates/noema-workspace/src/plasticity.rs)):**
   - Captures normalized wakefulness `(modality, raw_features, concept_id)` tuples, remaps IDs after `UnifyConcepts`, and runs bounded AdamW GPU updates per modality balancing alignment (unified concepts pull toward shared `ConceptId` space while nameless concepts consolidate multi-view centroids), cross-concept margin repulsion (`> 0.25`), and frozen teacher/base anchor distillation (`lambda_perceptual_distill = 1.25`).
   - Enforces a hard rollback safety guard (`anchor_retention >= 0.85`, `mean_drift <= 0.35`), refreshes `AssociativeMemory::update_perceptual_embedding` + `VramMemoryIndex::sync_modified_rows` on commit (leaving pre-trained WordNet text embeddings untouched), and emits `CognitiveAction::ConsolidatePerceptualAdapter`.

---

### 2.14 Neural Speech Decoder ("Broca's Area"), Active Curiosity, Grounded Q&A & Fast `30k` Lexicon Cache ([`speech_decoder.rs`](../crates/noema-workspace/src/speech_decoder.rs), [`qa.rs`](../crates/noema-workspace/src/qa.rs), [`hydrate.rs`](../crates/noema-grounding/src/hydrate.rs))

Completes Milestone 13 as an additive downstream extension preserving all 5 pre-trained core `.bpk`/`.json` checkpoints:

1. **Broca's Neural Thought-to-Text Decoder (`SpeechDecoderModule` + `HostSpeechDecoderCache`):** Reads concatenated `[l2(workspace_summary), l2(context_state), SpeechCueFeatures(16)]` through a 2-layer `LayerNorm` + GELU MLP (`dim*2+16 -> 192 -> 128`) into four specialized heads: 10 [`DiscourseIntent`](../crates/noema-workspace/src/speech_decoder.rs) logits, 6 continuous clause-realization gates (`[subject, predicate, modifier, relation, recall, uncertainty]`), 4 stylistic register logits, and a `256d` semantic `concept_query` vector used to re-rank associative recalls in `decode_thought_to_speech`. Awake inference runs through `HostSpeechDecoderCache` (`< 1e-4` parity vs Vulkan tensors, zero GPU syncs), outputting EN (`Adj + Noun`) or PT (`Noun + Adj`) sentences grounded in live workspace memory without any autoregressive token LLM.
2. **Active Inference Epistemic Curiosity (`CognitiveAction::AskQuestion`):** Tracks repeated wakefulness encounters (`uncertain_encounters`) on `nameless` perceptual or `provisional` lexical concepts. When a recurring concept appears `>= 2` times past a 12-epoch per-concept cooldown and Active Inference `curiosity_drive >= 0.42`, `CognitiveEngine` emits `CognitiveAction::AskQuestion { target, question, uncertainty }` via `compose_curiosity_question` (pushed through [`LanguageOutputPipeline`](../crates/noema-workspace/src/output_pipeline.rs) as a milestone `SpeechOutput`). Teaching a relation (`LearnRelation`, `BindLexeme`) or sleep unification (`UnifyConcepts`) clears curiosity automatically.
3. **Grounded Relational & Episodic Q&A ([`qa.rs`](../crates/noema-workspace/src/qa.rs)):** Intercepts natural EN & PT queries (`parse_memory_query`, `try_answer_memory_query`) prior to syntactic token induction so interrogatives never spawn spurious provisional words: traverses cycle-safe multi-hop `Hypernym` chains (`hypernym_chain`), lists category members (`incoming_relations_for` + emergent categories), and walks `EpisodicTrace` buffers (tagged with epoch `ModalityId`s) while canonicalizing through `merged_into`, so unified perceptual concepts immediately answer as `"beach"` / `"praia"`.
4. **Canonical Display Hygiene & Fast `30k` CBOR v4 Disk Cache:** [`hydrate_grounded_memory`](../crates/noema-grounding/src/hydrate.rs) records preferred `canonical_labels` in `AssociativeMemory` (surface order `"walk"`, `"open"`, `"direction"` outranking secondary synonyms `"take_the_air"`, `"open_up"`, `"management"` at `<= 0.78`), [`AssociativeMemory::save_cbor`](../crates/noema-memory/src/lib.rs) bumps to backwards-compatible CBOR v4 packing flat embeddings in compact little-endian IEEE-754 byte strings (`f32_le_bytes`), and [`load_or_hydrate_cached_memory`](../crates/noema-grounding/src/hydrate.rs) caches `DEFAULT_INTERACTIVE_CONCEPTS = 30_000` hydrated WordNet concepts in `data/cache/` keyed by checkpoint fingerprint (`< 0.2s` warm startup).

---

## 3. Architecture Decision Records (ADR Log)

### ADR-001 — Pure Rust + `burn 0.22.1` (`wgpu` Vulkan + `flex`) Instead of Python/PyTorch/ROCm
- **Status:** Accepted (Milestone 0)
- **Context:** Target machine runs immutable **Bazzite / Fedora Kinoite** with an AMD Strix Halo APU (`Radeon 8060S`, Mesa RADV Vulkan 1.4) and **no host `/opt/rocm`**. Running PyTorch would require containerized ROCm toolchains and would force a later Python-to-Rust rewrite for high-frequency associative memory loops and UI integration.
- **Decision:** Build natively in **Rust (`edition = "2021"`)** using `burn = "0.22.1"` with `features = ["wgpu", "autodiff", "flex"]`. GPU training/inference targets `IntegratedGpu(0)` via Vulkan (`wgpu`), while unit tests use `Device::flex()` on CPU.
- **Consequences:** Zero driver/container friction on immutable Linux, verified native GPU Vulkan autodiff on `AMD Radeon 8060S`, unified codebase from CLI/UI down to tensor kernels, with occasional adaptation to `burn 0.22.1`'s fast-moving API surface (captured in ADR-007).

### ADR-002 — Strix Halo UMA Memory & Build Guardrails
- **Status:** Accepted (Milestone 0, tightened in Milestone 1)
- **Context:** BIOS UMA splits unified memory into **32 GiB dedicated VRAM (+ 15.48 GiB GTT)** and **30 GiB CPU System RAM** (with zram inside RAM). Unconstrained `cargo` builds across all 32 hardware threads or global `[profile.dev.package."*"] opt-level = 2` starved system RAM and risked freezing KDE Plasma during compilation/linking.
- **Decision:**
  1. Pin `[build] jobs = 4` in [`.cargo/config.toml`](../.cargo/config.toml).
  2. Never apply `opt-level = 2` globally in dev profile; optimize **only** CPU tensor math hot crates (`gemm`, `gemm-common`, `gemm-f32`, `burn-flex`) while keeping `debug = 0` for all dependencies ([`Cargo.toml`](../Cargo.toml)).
  3. Mandate running heavy builds/tests/training inside a cgroup v2 user scope: `systemd-run --user --scope -p MemoryHigh=14G -p MemoryMax=18G -p CPUWeight=50 nice -n 10 cargo ...`.
  4. Plan large dataset/memory matrices (Milestone 2+) to live inside `burn` GPU tensors in the 32 GiB VRAM pool rather than duplicating huge `Vec<f32>` heaps in CPU RAM.
- **Consequences:** `noema-grounding` unit tests sped up from **~68s to 5.73s** on CPU Flex while keeping desktop responsiveness rock-solid during builds and GPU runs.

### ADR-003 — Language-Agnostic `ConceptId` Core with External Lexical Bindings
- **Status:** Accepted (Milestone 0)
- **Context:** Directly realizes the 2016 vision of thoughts and dictionary definitions existing as conceptual relations independent of a single language, allowing future acquisition of Portuguese or other languages without retraining concept geometry from scratch.
- **Decision:** Represent all internal concepts, synapses, workspace vectors, and visual prototypes by `ConceptId(u32)` (`noema-core`), keeping surface tokens strictly inside `(LanguageTag, surface) <-> ConceptId` bindings in `noema-memory`.
- **Consequences:** Enforces clean separation of semantics from lexical form; proven by binding `pt:"praia"` and `pt:"floresta"` in a single multimodal episode onto English-bootstrapped visual concepts without altering neural weights.

### ADR-004 — Gated `LayerNorm`-Stabilized Multi-Slot Global Workspace + JEPA + Autodiff-Free Loop
- **Status:** Accepted (Milestone 0)
- **Context:** Continuous stream-of-consciousness loops run hundreds or thousands of `Idle` ticks without input. Unnormalized RNNs either explode (`NaN`/overflow) or collapse to zero, while keeping autodiff tapes attached across ticks leaks unbounded VRAM/RAM.
- **Decision:** Use convex `sigmoid` gate + `tanh` candidate blending followed by per-slot `LayerNorm`, paired with a 2-layer GELU JEPA predictor head (`WorkspaceModel`). `CognitiveEngine::new` strips autodiff (`device.without_autodiff()` + `model.valid()`) for O(1) per-epoch loop memory.
- **Consequences:** Passes `idle_stream_stability_1000_epochs` with constant memory and bounded energy; prepares clean slot structure for future VICReg anti-collapse (Milestone 3) and RIM specialist competition (Milestone 4).

### ADR-005 — Single Shared `VisionBackbone` + `DefinitionProjector` on a `256d` Hypersphere
- **Status:** Accepted (Milestone 1)
- **Context:** Answers the 2016 note *"como é feito a classificação em massa de diferentes tipos de imagens? uma RN para cada tipo?"*. Maintaining one CNN per visual class cannot scale to `100+` or `100,000+` WordNet concepts and cannot bridge dictionary prose to pixels.
- **Decision:** Train a single shared residual CNN (`VisionBackbone`) and a hashed gloss/lemma/POS projector (`DefinitionProjector`) jointly onto a shared L2-normalized `256d` hypersphere (`DEFAULT_CONCEPT_DIM = 256`). Feature hashing (`16,384` buckets + prefix stems + char 4-grams + WordNet POS/Category embeddings) avoids locking into a closed BPE/WordPiece tokenizer.
- **Consequences:** Allows zero-shot free-text dictionary lookup (`"large body of salt water"` → `[sea(0.78), ocean(0.58), ...]`) and unseen image classification (`39.26%` Top-1 / `70.90%` Top-5 on 100-way CIFAR-100) from one compact `.bpk` checkpoint.

### ADR-006 — Contrastive Training & Data Pipeline Stabilization Decisions
- **Status:** Accepted (Milestone 1)
- **Context:** Early Milestone 1 integration surfaced four distinct failure modes:
  1. `VisionBackbone`'s initial `groups_for` helper picked `GroupNorm(16, 16)` at small channel widths (`base = 16` in tests), degenerating into **1-channel-per-group `InstanceNorm2d`** and erasing cross-channel RGB color contrast (`contrastive_infonce_aligns_synthetic_multimodal_pairs` stuck at `3/6`–`4/6`).
  2. Pulling connected WordNet concepts via `(1.0 - cos_uv).mean() * 0.25` collapsed distinct semantic neighbors (e.g., `sea` and `forest`) toward `cos = 1.0`.
  3. `WNdb-3.0.tar.gz` ships `dict/data.*` and `dict/index.*` **without** `*.exc` exception files, failing strict archive extraction checks.
  4. `cave.cs.toronto.edu` serves `cifar-100-binary.tar.gz` (~161 MiB) slowly (~193 KB/s, >300s), triggering `ureq`'s default global timeout and `read_to_vec` 10 MB cap.
- **Decision:**
  1. Enforce `>= 8` channels per group in `GroupNorm` (`for g in [8, 4, 2, 1] { if ch >= g * 8 && ch.is_multiple_of(g) ... }`).
  2. Replace relational cosine attraction with a **margin-hinge penalty** (`0.20 * mean(max(0, 0.35 - cos_uv)^2)`) and sample strictly unique concepts inside every `def` InfoNCE batch.
  3. Treat `*.exc` files as optional in `download.rs`/`wordnet.rs`, relying on `noema-core::english_lemma_candidates` fallback when absent.
  4. Stream HTTP responses via `resp.body_mut().as_reader()` with `timeout_global(None)`, `timeout_connect(30s)`, and `timeout_per_read(60s)`.
- **Consequences:** All unit tests and full end-to-end WordNet+CIFAR-100 training runs complete cleanly and deterministically.

### ADR-007 — `burn 0.22.1` API Conventions
- **Status:** Accepted (Milestone 0 & 1)
- **Context:** `burn 0.22.1` changed tensor/module ergonomics compared to earlier `0.14–0.16` releases.
- **Decision:** Standardize across `noema-grounding` and `noema-workspace` on:
  - Non-generic `Tensor<D>` and `#[derive(Module)]` structs (backend lives on `Device`).
  - `Device::wgpu_options().device_kind(DeviceKind::IntegratedGpu(0)).init_with_setup()` for Strix Halo, `device.autodiff()` / `device.without_autodiff()`, and `model.valid()` for inference.
  - `Device::flex()` for pure-Rust CPU unit tests (replacing deprecated `ndarray`).
  - `TensorData::try_to_vec::<f32>()` (replacing deprecated `.to_vec()`), `Tensor::try_into_scalar::<f32>()`, and `burn::store::ModuleRecord` for `.bpk` checkpoints.
- **Consequences:** Workspace compiles with **0 warnings** under `burn 0.22.1`.

### ADR-008 — GPU-Resident `VramMemoryIndex` with Owned `slice_assign` & CPU/GPU Crate Seam
- **Status:** Accepted (Milestone 2)
- **Context:** Scaling `AssociativeMemory` from `4,000` to `100,000+` concepts exposed CPU bottlenecks in iterating `HashMap<ConceptId, Vec<f32>>` per tick, while `noema-memory` must remain `burn`-free (strict crate layering rule #3). Meanwhile, GPU calls per tick (`slots.mean_dim(0)`, `last_predicted_latent`, `next_slots`) introduced extra Vulkan readback barriers, and mutating a `100 MiB+` tensor naively with `.clone().slice_assign(...)` would double VRAM allocations on copy-on-write.
- **Decision:**
  1. Refactor `noema-memory` to store contiguous flat `embedding_data: Vec<f32>` (`[N * dim]`) and row-indexed `synapses: Vec<Vec<(ConceptId, f32)>>` while keeping `burn` out of `noema-memory`.
  2. Introduce `VramMemoryIndex` in `noema-workspace` holding `[capacity, 256]` concepts and `[max_episodes, 256]` Hopfield traces directly on the Radeon 8060S Vulkan device.
  3. Always `.take()` ownership out of `Option<Tensor<2>>` before calling `.slice_assign(...)` during incremental concept induction sync or circular episode writes so `burn` mutates device memory in place (`refcount == 1`), and grow buffer capacity cleanly by dropping the old tensor prior to allocating a larger buffer.
  4. Consolidate end-of-step GPU readbacks into a single `Tensor::cat([next_slots, next_pred], 0)` transfer and compute the next-step workspace mean summary from those already-fetched floats.
- **Consequences:** Hydrates `100,010` real WordNet concepts into `100.67 MiB` of VRAM buffers in `1.88s`, serves batched 8-query cosine recalls at `4,026 queries/s` (`1.987 ms`/batch), and maintains `mean = 2.014 ms` (`p95 = 1.671 ms`) per live `CognitiveEngine` epoch.

### ADR-009 — Complementary Learning Systems: Awake Memory + `Idle` Sleep Consolidation, Homeostasis & POS-Hinted Disambiguation
- **Status:** Accepted (Milestone 2)
- **Context:** Live continuous learning cannot rely solely on unbounded online Hebbian strengthening (which saturates hub vertices — WordNet initialization alone gave `max_deg = 671`) or run backprop on single live episodes (catastrophic forgetting). Separately, raw lemmatization without POS preferences resolved `"walked"` onto high-confidence nominal homographs (`base_on_balls`).
- **Decision:**
  1. Separate fast awake learning (`EpisodicTrace` storage with `prediction_surprise` + bounded online Hebbian updates) from offline consolidation during extended `SensoryInput::Idle` streaks (`sleep_interval_ticks = 25`, `idle_trigger_streak = 12`), replaying high-surprise traces via GPU batch semantic bridge discovery followed by Synaptic Homeostasis downscaling, per-node budget scaling (`target_weight_budget = 12.0`), threshold pruning (`0.08`), degree capping (`max_degree = 48`), and mutual-edge symmetry enforcement.
  2. Pair POS-tagged morphological inference (`english_lemma_candidates_with_pos`) with local syntactic POS hints in `SyntacticLocationSpecialist` to rank matching verb vs noun senses cleanly.
- **Consequences:** Long `Idle` streaks actively organize memory while shrinking runaway hubs (`max_deg` bounded from `671 -> 48`), and `"walked"` resolves accurately to motion verb `walk` / `take_the_air` in live `grounded-demo` narratives.

### ADR-010 — Multi-Timescale Slot Specialization, Pre-Norm VICReg & Truncated BPTT
- **Status:** Accepted (Milestone 3)
- **Context:** Training a uniform multi-slot GRU/gated workspace on sequences mixed with long `Idle` stretches hit three pitfalls: (1) symmetric slots converged to near-identical copies unless initialized with symmetry breaking and diverse gate time constants; (2) computing VICReg variance (`gamma = 1.0`) *after* L2 row normalization mathematically conflicts with unit norm (`per-dim RMS = 1/sqrt(D)`), while an unmasked `Idle` JEPA loss or too-strong slow gate bias (`+2.6`) either collapses next-step predictions to zero or resists switching when a new location enters; (3) in `burn-autodiff 0.22.1`, calling `.to_device(&train_device).train().set_require_grad(true)` on parameters originally created on an autodiff device panics (`Can't convert a non leaf tensor into a tracked tensor`).
- **Decision:**
  1. Give `WorkspaceModel` learned `slot_embed` (`[K, dim]`) and linearly spaced timescale bias `keep_bias` (`-0.4` fast sensory slots to `+2.0` slow persistent slots), splitting `pred_next` (all slots, masked to active steps) from `context_state` (slow slots $K/2\dots K-1$, trained across all steps including `Idle`), normalizing outputs onto the unit hypersphere (`l2_normalize_rows`) while running VICReg variance/covariance on the **pre-norm** tensors (`pred_raw`, `context_raw`) plus inter-slot Gram orthogonality (`slot_div_loss`).
  2. Train across 32–34 step narrative/visual episodes via Truncated BPTT (`chunk_len = 8`, `slots = slots.detach()` between chunks), explicitly simulating stale prior-scene `memory_vec` on location-switch transitions so slow gates learn 1–3 tick context shifts alongside 30-tick retention.
  3. Normalize device/autodiff entry inside `train_jepa_bptt` cleanly via `model = model.valid().to_device(&train_device).train();` so weights initialized on either plain or autodiff devices transition safely as tracked leaves.
- **Consequences:** Held-out `train-jepa` drops prediction loss `1.0183 -> 0.5260` and context loss `0.9669 -> 0.3642` in 18 GPU epochs (`~0.85s/epoch`) with diverse slots (`slot_cos = 0.088`) and holds scenes across `10–30` silent/distractor ticks while switching smoothly on new locations.

### ADR-011 — Competitive RIM Specialists via Zero-Readback GPU Top-$k$ Masking & Closed-Class Homograph Safety
- **Status:** Accepted (Milestone 4)
- **Context:** Scaling modular cognition beyond 2 deterministic specialists required 4 truly independent recurrent specialists (`SyntacticRelational`, `SpatialVisual`, `CausalTemporal`, `SurpriseDetector`) competing cleanly on every epoch without (a) CPU readback synchronization stalls in the inner `CognitiveEngine` loop, (b) `0 * -inf = NaN` explosions under masked attention, or (c) state drift in unselected specialists. Separately, real Princeton WordNet `data.noun` indexes chemical/unit/CIFAR homographs for English closed-class words (`"a"`, `"an"`, `"in"`, `"at"`, `"he"`, `"it"`, `"can"`, `"will"`, `"are"`), and `warm` appears in `data.verb` before `data.adj`, causing `if lookup_lexeme().is_none()` and single-pass left hints to misclassify function/modifier tokens on real 256d WordNet runs.
- **Decision:**
  1. Implement `RimSpecialistBank` ([`crates/noema-workspace/src/rim.rs`](../crates/noema-workspace/src/rim.rs)) using 4 unshared `RimCell` modules, key-value neural routing + `RimCueFeatures` priors, pure-tensor Top-$k$ ranking (`tie_broken` pairwise `greater` + `lower_elem(k)` with zero CPU readback), finite `-1e4` masked sparse softmax + key-masked cross-specialist attention, and exact frozen state blend `next_states = mask * updated + (1 - mask) * prev_states`.
  2. Pack all 7 epoch input vectors into one `[7, dim]` host->GPU tensor upload and merge `sparse_weights` into `CognitiveEngine`'s single fused 1D GPU->CPU readback.
  3. Expand closed-class seeding in `hydrate.rs` to check `canonical_pos == pos` (rather than `is_none()`) and add Pass 1b bidirectional POS disambiguation in [`SyntacticRelationalSpecialist`](../crates/noema-workspace/src/specialists.rs) plus 4-category compositional zero-shot induction with visual category scores.
- **Consequences:** `noema train-rim` reaches **100.0% Top-2 routing match**, balanced utilization `[33%, 17%, 25%, 25%]`, **40/40 (100.0%)** unseen syntactic zero-shot induction across all 4 categories on real `4,071`-concept 256d WordNet (`mean cos = 0.842`), and keeps `100,069`-concept VRAM execution at **`3.471 ms/epoch`** (`p95 = 4.055 ms`).

### ADR-012 — Self-Supervised Language-Agnostic `SyntacticFrameLearner`, Shared-Concept Portuguese Acquisition & Hydration/Scale Fixes
- **Status:** Accepted (Milestone 5)
- **Context:** Scaling zero-shot concept induction to Portuguese without creating duplicate concepts or breaking English uncovered four concrete design issues:
  1. Hardcoding Portuguese grammar rules (`noun + adj`, `"para"`, `"até"`, `"no"`, `"na"`) inside `specialists.rs` would violate genuine self-supervised language acquisition.
  2. Real WordNet 3.0 assigns geographic and architectural locations (`beach`, `ocean`, `forest`, `river`, `mountain`, `plain`, `kitchen`, `hospital`, `house`, `bridge`, `city`) to `lex_filenum = 17` (`PhysicalObject`), `6` (`PhysicalObject`), or `14` (`Abstract`) rather than `15` (`Location`), leaving zero `Location` training examples in real-corpus self-supervision; lowest-offset WordNet synsets for `"enter"`/`"walk"`/`"go"`/`"run"` and `"place"` also ranked non-motion/action homographs ahead of spatial/motion senses.
  3. Pass 1b's modal lookahead ran before predicative adjective disambiguation, mis-tagging `"warm"` as `Verb` after `"is"`/`"was"`/`"remarkably"`, while English `is_ascii_lowercase` broke Portuguese diacritics (`"é"` vs `"e"`).
  4. `WorkspaceModel` `LayerNorm` slots carry L2 norm $\approx \sqrt{D} \approx 16$ at `256d`; adding unnormalized `context_hint` directly in `AssociativeMemory::induce_concept` swamped `cat_anchor` (`weight 0.55`) and lowered `cos(emb, location_prototype)` below `0.45`.
- **Decision:**
  1. Replace hardcoded zero-shot rules (once trained) with [`SyntacticFrameLearner`](../crates/noema-workspace/src/frame_learner.rs), a per-language online multinomial logistic classifier trained purely by masking known content tokens inside each language's own utterances, paired with UTF-8 lowercase/morphology (`noema-core`, `noema-memory`) and `resolve_tokens_bidirectional` ordering degree-adverb/predicative-adjective promotion ahead of verb disambiguation.
  2. Refine hydrated noun `Location` categories in [`hydrate.rs`](../crates/noema-grounding/src/hydrate.rs) via bounded depth-6 WordNet hypernym inspection **only** during `AssociativeMemory` insertion (preserving `grounding_256d.bpk` and `noema-ingest/src/wordnet.rs` unchanged), prioritize physical `MotionVerb` senses, and anchor `"place"` to `Location`.
  3. L2-normalize non-zero `context_hint` vectors inside `AssociativeMemory::induce_concept` before weighted blending with `cat_anchor` (`0.55`) and `surface_basis` (`0.35`).
- **Consequences:** Teaches Portuguese across `4,072` real WordNet concepts with **`0` duplicate concepts minted**, **`15/15 (100.0%)` English `ConceptId` retention** (`98.2%` Stage 2 / `92.7%` post-sleep recall overlap), **`6/6` PT ConceptId & cluster alignment**, **`36/40 (90.0%)` learned EN** and **`39/40 (97.5%)` learned PT** unseen 40-frame accuracy (`cos = 0.843–0.844`), and **`EN->PT=true | PT->EN=true`** bidirectional cross-lingual transfer while preserving **`3.458 ms/epoch`** at `100,069` VRAM concepts.

### ADR-013 — Active Inference Actor-Critic Policy Head, Compositional Language Generation, CBOR Session Persistence & Visual EEG Inspector (`egui 0.37` + `wgpu 30`)
- **Status:** Accepted (Milestone 6)
- **Context:** With bilingual conceptualization and 4 competitive RIM cells working at `~3.5 ms/epoch`, closing the live cognitive loop required autonomous internal/external action arbitration instead of fixed bracketed emission, real compositional responses respecting English vs Portuguese word order, persistent live teaching across runs (`CBOR` + `JSON`), and a real-time EEG inspector compatible with `burn 0.22.1`'s `wgpu 30.0.2` stack on Wayland/X11. Also verified that `burn::store::ModuleRecord::load` retains lazy file-backed tensor references until evaluated, requiring tests to finish model evaluation before unlinking temporary `.bpk` files.
- **Decision:**
  1. Add [`ActiveInferencePolicy`](../crates/noema-workspace/src/policy.rs) combining normalized workspace/slow-context representations with expected free energy $G(\pi)$ priors inside `CognitiveEngine`'s single fused GPU-to-CPU readback (no extra sync barriers).
  2. Add [`generate_conceptual_response`](../crates/noema-workspace/src/generator.rs) assembling phrases from `ConceptNode` grammatical/semantic roles (`en` `Adj+Noun` vs `pt` `Noun+Adj`).
  3. Add atomic CBOR snapshot persistence (`AssociativeMemory::save_cbor`/`load_cbor`, [`session.rs`](../crates/noema-workspace/src/session.rs)) paired with `noema chat` interactive teaching and [`crates/noema-inspector`](../crates/noema-inspector/src/main.rs) built on `eframe 0.37.0` + `egui 0.37.0` + `wgpu 30.0.2` (with `--smoke-test` headless CI support).
- **Consequences:** `noema train-policy` hits **`97.7%`** held-out action accuracy (`0.053s/epoch` GPU), `grounded-demo` and `chat` articulate grounded EN/PT thoughts autonomously, `noema-inspector --smoke-test` passes live end-to-end persistence (`4,072 -> 4,073` concepts reloaded cleanly), and `100,069`-concept VRAM epochs stay at **`3.666 ms/epoch` (`p95 = 4.709 ms`)** (`39/39` unit tests, `0` clippy warnings across all 6 crates).

### ADR-014 — Provisional Concept Induction, Natural-Language `IsA` Grounding, Dynamic $4+K$ Frame Learner & Sleep Category Materialization
- **Status:** Accepted (Milestone 7)
- **Context:** Live testing (`"she walks towards the sun"`) exposed three connected gaps in the closed 4-category ontology: (1) seeded function words started from orthogonal random vectors with zero initial synapses, looking visually indistinguishable from `Location` or hanging nodes in the Inspector; (2) truly unknown words in pre-determiner relational slots (`[MotionVerb] + <UNK> + [Determiner]`) were force-classified into `Location`; and (3) telling `noema` natural definitions like `"towards is a direction"` created neither a typed `Hypernym` relation nor centroid pull, and sleep could not materialize new categories beyond the fixed `[Location, PhysicalObject, Action, Property]` softmax.
- **Decision:**
  1. Add [`CategoryId`](../crates/noema-core/src/lib.rs), [`EmergentCategory`](../crates/noema-core/src/lib.rs), backwards-compatible `provisional` / `emergent_category` fields on `ConceptNode`, and `LearnRelation` / `MaterializeCategory` actions without altering `burn`-free core crates.
  2. Track `dirty_embedding_rows` in [`AssociativeMemory`](../crates/noema-memory/src/lib.rs) so [`VramMemoryIndex::sync_modified_rows`](../crates/noema-workspace/src/vram_memory.rs) updates only changed vectors in place via owned `slice_assign` (`O(|dirty|)`).
  3. Add [`try_learn_definitional_relation`](../crates/noema-workspace/src/specialists.rs) for EN/PT `"X is a Y"` / `"X é um(a) Y"` utterances (excluding `Pronoun` subjects such as `"it is a quendel"` and skipping copular utterances during frame capture so definitions do not pollute usage slots), plus an abstention guard for `[MotionVerb] + <UNK> + [Determiner]` leading to `induce_provisional_concept`.
  4. Migrate [`SyntacticFrameLearner`](../crates/noema-workspace/src/frame_learner.rs) (`LanguageFrameModel`) from fixed `[f32; 4]` arrays to `Vec<f32>`/`Vec<usize>` (deserializing legacy 4-class `frame_learner_bilingual.json` unchanged) and train new emergent columns during [`consolidate_sleep_at_cycle`](../crates/noema-memory/src/lib.rs) via contrastive replay with frozen base columns `0..4`.
  5. Upgrade [`noema-inspector`](../crates/noema-inspector/src/main.rs) (gold `SpatialRelation`, dashed/ringed Provisional & Emergent nodes, full legend, visible active edges `> 0.015`, `"is-a"` `Hypernym` edges, hover node inspection tooltip) and add `/inspect <word>` to `noema chat`.
- **Consequences:** `noema` notes ambiguous relational slots as provisional, immediately links and pulls embeddings on `"X is a Y"`, materializes `Emergent("direction")` during sleep, generalizes zero-shot onto `"she walks zentrix the sun"` without degrading base 4-class generalization, persists state atomically across CBOR v2/v1 + JSON, and preserves `3.918 ms/epoch` live latency across `100,069` VRAM concepts (`43/43` tests passing, `0` clippy warnings).

### ADR-015 — Wrapper `DynamicRimPool` Preserving Legacy `.bpk` Compatibility, Cached GPU Matrices & Sleep Homeostasis
- **Status:** Accepted (Milestone 8)
- **Context:** Turning `RimSpecialistBank`'s fixed `[RimCell; 4]` into an open-ended `4 + K` neural specialist pool exposed three practical constraints:
  1. Mutating `#[derive(Module)] struct RimSpecialistBank` fields directly would invalidate the schema of pre-trained `data/checkpoints/rim_specialists_256d.bpk`.
  2. Under `top_k = 2` softmax over cooperative familiar utterances (`"the traveler walked toward the forest"`), two winners naturally share `[0.57, 0.43]`, making winner probability/margin alone sensitive to false-positive novelty triggers, while decayed `working_activations` could mask OOD inputs unless current-epoch `direct_top_strength` is inspected directly.
  3. Initial GPU verification of `DynamicRimPool::forward_step_single` uploaded per-cell key/centroid host arrays via `Tensor::from_data` on every epoch and ran per-cell scalar slice loops, producing `10.11 ms` probe means across the first 4 un-warmed probes right after neurogenesis.
- **Decision:**
  1. Keep `RimSpecialistBank` struct fields untouched for zero-breakage `.bpk` loading, expose read-only router/candidate/comm helpers (`rim.rs`), and wrap it inside [`DynamicRimPool`](../crates/noema-workspace/src/neurogenesis.rs) (`K=0` delegates directly to `base.forward_step_single` with zero overhead).
  2. Cache transposed GPU matrices (`cached_init_keys_t`, `cached_centroids_t`) rebuilt strictly on dynamic pool mutations and vectorize `M = 4 + K` router matmuls, Top-2 masking blends, and `sparse_weights.matmul(all_props)` workspace writes.
  3. Gate `novelty_buffer` on `prediction_surprise` plus `direct_top_strength` / unknown-surface checks, train new dynamic cells in isolated Vulkan AdamW loops with anti-collision + key repulsion, run homeostatic `redundant_merge` / `underutilized` pruning during sleep, and persist via `dynamic_rims.json` + `.bpk` (`load_dynamic_rims_into_engine`).
- **Consequences:** Preserves 100% compatibility with all 5 existing `.bpk`/`.json` checkpoints; spawns `Rim1("sonar_echo")` in `607.5 ms` GPU sleep time capturing **`4/4` Top-2** on the unseen domain with **`0` baseline hijacks** and **`2.34 ms`/step** steady-state latency (`46/46` tests passing, `0` clippy warnings, `bench-vram` `100,069` concepts at `3.613 ms/epoch`).

### ADR-016 — Mixed-Replay Sleep Consolidation with Novelty-Gated Eligibility, Anchor KL/Cosine Distillation & Session `.bpk` Persistence
- **Status:** Accepted (Milestone 9)
- **Context:** With `RimSpecialistBank` growing dynamically in M8, `WorkspaceModel` (JEPA predictor) and `ActiveInferencePolicy` remained frozen after offline training, preventing genuine lifelong world-model adaptation or live preference shaping. Naive unconstrained gradient descent during sleep surfaced two failure modes in GPU verification: (1) mixing large batches of noisy OOD implicit policy traces against small anchor sets (`32` anchors, `lambda_distill = 0.55`) dipped held-out baseline policy accuracy from `96.7%` to `84.2%`; and (2) triggering autodiff on every un-gated high-surprise jump inside `bench-vram` pushed 100-epoch mean latency to `28.704 ms` (`max = 2108.651 ms`) even though 95% of ticks took `< 4.671 ms`.
- **Decision:**
  1. Keep live `CognitiveEngine::step` purely inference-only (`without_autodiff`) and record wakefulness state into [`SleepPlasticityEngine`](../crates/noema-workspace/src/plasticity.rs) without extra GPU-to-CPU syncs.
  2. Gate implicit JEPA window eligibility on genuine step novelty (`direct_top_strength < 0.60`, `unknown_ratio > 0.0`, or provisional/emergent concept) with `>= 2` novel steps per window, and gate implicit policy samples on genuine active disagreement (`chosen_action != epistemic_best`) while prioritizing explicit user feedback (`/good`, `/bad`, `/prefer`, Inspector controls).
  3. Snapshot non-autodiff teacher predictions on protected Hebbian/policy anchor reservoirs before sleep updates (using a batched 2-sync readback in `consolidate_jepa`), enforce VICReg + cosine/KL distillation (`anchor_policy_count = 96`, `64`-sample anchor batch, `lambda_policy_distill = 1.45`), and roll back candidates automatically if `last_drift > max_anchor_drift` (`0.45`) or `last_kl > max_policy_kl` (`0.20`).
  4. Persist adapted `workspace_jepa.bpk` and `policy.bpk` inside live session directories ([`session.rs`](../crates/noema-workspace/src/session.rs)) via `load_session_neural_state_into_engine`.
- **Consequences:** Enables online user policy shaping (`focus_prob 0.270 -> 0.498`, winning Top-1 at `0.50`) and novel-sequence JEPA surprise reduction (`1.452 -> 1.262`) during GPU sleep consolidation while retaining **`88.3%`** held-out policy accuracy (`0` rollbacks), preserving `bench-vram` at **`3.605 ms/epoch`** (`100,069` VRAM concepts, `49/49` tests passing, `0` clippy warnings).

### ADR-017 — Per-Modality Input/Output Pipelines, Nameless Perceptual Concepts & Delayed Sleep Concept Unification
- **Status:** Accepted for Phase 2 Roadmap (Milestones 10–14)
- **Context:** Phase 1 built the continuous cognitive core, but relied on a fixed 4-variant `SensoryInput` enum, forced every unknown concept induction through text syntax, held only a single `visual_prototype` per `ConceptNode`, ticked synchronously per CLI/UI call, and coupled speech output directly inside `CognitiveEngine::step`.
- **Decision:**
  1. Adopt **one dedicated `InputPipeline` per modality** (`Text`, `Vision`, `Video`, `Audio`, `Motor`, `Sensor`), sharing a uniform 4-stage contract (`Preprocess -> Modality Encoder -> Match Modality Prototype or Mint Nameless ConceptId -> SensoryFrame`).
  2. Support **nameless modality-specific concepts** cleanly alongside existing lexical concepts (`HashMap<ModalityId, Vec<f32>>` prototypes per concept), postponing cross-modal merging to offline **`CognitiveAction::UnifyConcepts`** during `ConsolidateSleep` once co-occurrence or explicit identity evidence passes threshold (preserving a `merged_into` redirect map and VRAM sync).
  3. Decouple an **endless asynchronous cognitive runtime** from pluggable **`OutputPipeline` modules** (`LanguageOutputPipeline`, `MotorActuatorOutputPipeline`, `EegInspectorOutputPipeline`), relying on `ActiveInferencePolicy` inhibition so output decoders emit speech or physical commands selectively without babbling during pure rumination.
- **Architectural Constraints Acknowledged:** Each modality pipeline requires a locally invariant front-end encoder (or perceptual clustering) so repeated observations of an unnamed stimulus map to the *same* nameless `ConceptId` rather than fragmenting into one concept per frame; learned neural thought-to-text decoding remains bounded to grounded conceptual/episodic states rather than encyclopedic prose generation.
- **Checkpoint & Retrain Discipline:** All Phase 2 extensions target the stable `256d` latent space via wrapper layers, backwards-compatible CBOR/JSON schemas, and adapter-only training (`modality -> 256d` or downstream speech heads) so existing `.bpk` weights and saved user sessions survive intact without full retrains from scratch (full retraining occurs only if `DEFAULT_CONCEPT_DIM` or core `WorkspaceModel` tensor shapes intentionally change).

### ADR-018 — CBOR v3 Canonical Alias Unification, Zeroed-Row In-Place VRAM Sync & O(1) Concept Lookup
- **Status:** Accepted (Milestone 10)
- **Context:** Implementing sleep concept unification (`UnifyConcepts`) over a `100,069`-concept VRAM index surfaced two structural constraints:
  1. Compacting/shifting `concept_order` and `embedding_data` during sleep unification would invalidate every downstream row index in `concept_to_row`, `synapses`, and GPU `VramMemoryIndex` unless the entire `100 MiB` table were re-uploaded to Vulkan.
  2. Initial profiling of `bench-vram --concepts 100000 --epochs 100` jumped from `3.605 ms` to `5.754–6.693 ms/epoch` (`p95 = 11.7–15.7 ms`) despite unchanged `1.74 ms` GPU GEMM recall, traced directly to calling `reverse_lexicon.keys().any(...)` inside `is_nameless` on every wakeful `(ci, cw)` co-activation pair plus scanning all synapse rows during unification.
- **Decision:**
  1. Keep `concept_order` dense by keeping absorbed rows in place, zeroing absorbed embedding vectors via `zero_embedding_row` (`dirty_embedding_rows` triggers O(1) `VramMemoryIndex::sync_modified_rows` so absorbed concepts score `0.0 < 0.15` in GPU cosine search), and routing `VramMemoryIndex` sizing/sync through `embedding_row_count()`.
  2. Persist `modality_prototypes`, `merged_into`, and `identity_evidence` inside `MEMORY_SNAPSHOT_VERSION = 3` while keeping `#[serde(default)]` backwards compatibility for v1/v2 CBOR sessions.
  3. Keep `is_nameless` and `canonical_id` strictly `O(1)` (`ConceptNode::nameless` flag + `merged_into.is_empty()` fast path), early-return nameless concepts before fallback scans in `label_for`, and remap symmetric synapses in `O(deg(absorbed))` via `concept_to_row` instead of scanning all rows.
- **Consequences:** Preserves all 5 existing `.bpk`/`.json` checkpoints and CBOR v1/v2 snapshots, restores `100,069`-concept VRAM execution to **`3.624 ms/epoch`** (`p95 = 4.949 ms`), and completes end-to-end nameless vision/audio minting -> sleep unification -> CBOR v3 reload cleanly (`52/52` tests passing, `0` clippy warnings).

### ADR-019 — Dedicated Neural Thread (`std::thread` + `mpsc`), Fixed-Rate Pacing & Policy-Gated Output Inhibition
- **Status:** Accepted (Milestone 11)
- **Context:** Moving `noema` from synchronous turn-by-turn `engine.step()` calls to a real-time continuous stream with decoupled Language, Motor, and EEG outputs raised three engineering constraints:
  1. Adding a heavy async executor (`tokio`) for a single GPU-bound loop (`~2–4 ms`/tick) was unnecessary dependency weight while `burn 0.22.1` `wgpu` Vulkan tensors are `Send` cleanly across threads.
  2. Initial `stream-demo` runs sleeping `deadline = Instant::now() + period` after each tick over only `15` spaced ticks (`15.0 Hz` / `60.0 Hz`) reported `mean_step_ms = 7.76–8.48 ms` (`max = 33.5 ms`) even though `bench-vram` at `100k` concepts ran at `3.678 ms`: spaced inter-tick pauses allowed Strix Halo's RADV `gfxoff` GPU power-gating to downclock between ticks alongside first-frame `sync_new_concepts` Vulkan `slice_assign` JIT compilation.
  3. An autonomous stream ticking continuously on `Idle` would babble repetitive output or twitch motor axes unless external pipelines enforce Active Inference policy inhibition.
- **Decision:**
  1. Isolate `CognitiveEngine` in a dedicated OS thread (`"noema-cognitive-loop"`) inside [`CognitiveRuntime`](../crates/noema-workspace/src/runtime.rs) using stdlib `mpsc` channels (`RuntimeHandle`), coalescing concurrent frames into `MultiFrame`, keeping synchronous `StepAndWait`/`SaveSession` responsive even while paused, and tracking both overall `mean_step_ms` and continuous non-sleep `steady_step_ms`.
  2. Use fixed-rate `next_tick_at` pacing (with graceful catch-up resync instead of burst catch-up) plus optional `tick_hz = 0.0` unthrottled streaming and `reset_stats` for throughput verification.
  3. Implement [`OutputPipeline`](../crates/noema-workspace/src/output_pipeline.rs) + [`OutputSubscriber`](../crates/noema-workspace/src/output_pipeline.rs) completely decoupled from neural weights: [`LanguageOutputPipeline`](../crates/noema-workspace/src/output_pipeline.rs) suppresses non-milestone idle rumination speech and repeat spam, [`MotorActuatorOutputPipeline`](../crates/noema-workspace/src/output_pipeline.rs) emits bounded `[-1, 1]^3` `Explore`/`Approach`/`OrientFocus`/`Rest` frames, and [`EegOutputSubscriber`](../crates/noema-workspace/src/output_pipeline.rs) snapshots `EegPacket`s on the neural thread so [`noema-inspector`](../crates/noema-inspector/src/main.rs) never locks `CognitiveEngine`.
- **Consequences:** Zero new dependencies added (`Cargo.lock` unchanged), zero rumination speech leaks (`0`) across autonomous idle streams and Inspector live bursts, `stream-demo` hits **`2.785 ms` `steady_step_ms`** (`2.799 ms` mean) under sustained streaming with all 3 output pipelines active (vs `7.928 ms` steady at spaced `15.0 Hz` due to GPU clock gating), all 5 checkpoints remain untouched (`55/55` tests passing, `0` clippy warnings).

### ADR-020 — Block-Zero-Mean Perceptual Descriptors, Zero-Stall `HostAdapterCache` & Adapter-Only Sleep Plasticity
- **Status:** Accepted (Milestone 12)
- **Context:** Scaling `noema` beyond fixed `32×32` CIFAR-100 thumbnails required ingesting real HD photos/video clips, WAV spectrograms, and multi-channel sensor telemetry while letting sleep refine modal encoders without (a) histogram baseline saturation making unrelated objects collide above threshold, (b) allocating per-epoch Vulkan upload/readback stalls during awake `PerceptualFrame` inference, or (c) corrupting prior perceptual concepts or pre-trained `256d` WordNet representations during sleep adaptation.
- **Decision:**
  1. Enable the already-locked `image` (`png`, `jpeg`) workspace dependency exclusively in `noema-workspace` (adding `0` new external crates to `Cargo.lock`) and implement symmetric front-end feature extractors ([`perceptual.rs`](../crates/noema-workspace/src/perceptual.rs)) using block-wise zero-mean contrast normalization (`96d` vision/video, `64d` WAV/STFT Mel+MFCC, `48d` multi-channel telemetry).
  2. Attach `raw_features: Option<Vec<f32>>` (with `#[serde(default)]`) to [`SensoryFrame`](../crates/noema-core/src/lib.rs) and route non-text raw features through residual `ModalAdapterModule`s mirrored in [`HostAdapterCache`](../crates/noema-workspace/src/perceptual_adapter.rs) (`0` GPU stalls while awake, `.bpk` persisted in sessions).
  3. Adapt only modal adapters during `ConsolidateSleep` (`consolidate_perceptual_adapters` with cross-concept contrast, Cycle-1 base-matrix / prior-cycle teacher anchor distillation, `>= 85%` nearest-prototype anchor retention guard, and `update_perceptual_embedding` updating only modality prototypes + nameless embedding rows), followed by deterministic `working_activations` decay between independent post-sleep probes (`0.72` decay per tick).
- **Consequences:** `noema perceptual-demo` achieves `4/4` HD `320×240` `.png` invariance, `3/3` `.wav` spectrogram matches, `2/2` 4-channel telemetry matches, converges all 3 GPU modal adapters during sleep (`audio: 0.3510 -> 0.0016`, `motor: 0.4378 -> 0.0040`, `vision: 0.4477 -> 0.0020`, **`100.0%` anchor retention**, **`0` rollbacks**), roundtrips all 3 `.bpk` adapters across sessions, preserves all 5 core checkpoints (`61/61` tests passing, `0` clippy warnings), and runs `bench-vram` at **`3.673 ms/epoch`** @ `100,069` concepts.

### ADR-021 — Structured Neural Speech Decoder ("Broca"), Grounded Q&A Interception & Binary-Packed CBOR v4 Lexicon Cache
- **Status:** Accepted (Milestone 13)
- **Context:** Scaling interactive sessions from `4,072` to `30,000+` concepts and adding neural speech decoding, spontaneous curiosity (`AskQuestion`), and factual Q&A surfaced four structural bottlenecks:
  1. Serializing `30,000 × 256` (`7.68M`) embeddings as boxed CBOR float arrays ballooned disk size and load time above `3s`, while calling `ciborium::de::Deserializer::deserialize_bytes` rejected payloads larger than its `4096`-byte scratch buffer.
  2. Secondary WordNet synonym ordering let rare multi-word synonyms (`"take_the_air"`, `"open_up"`) outrank headwords (`"walk"`, `"open"`) and let `"management"` hijack `"direction"`.
  3. Feeding conversational questions (`"what did you see earlier?"`, `"o que é towards?"`) straight into syntactic induction risked minting bogus provisional nodes (`"what"`, `"earlier"`), while high `StoreEpisode` expected free energy after visual sleep transitions could drop `EmitConceptualResponse` probability slightly below fixed non-idle emission thresholds.
  4. Generating free text directly via an autoregressive token head risks hallucinating facts absent from memory (`noema` rule #2 forbids autoregressive LM shortcuts).
- **Decision:**
  1. Factor `SpeechDecoderModule` (`data/checkpoints/speech_decoder_256d.bpk`, zero-stall `HostSpeechDecoderCache`) as a structured latent-to-discourse plan + recall-query decoder ([`speech_decoder.rs`](../crates/noema-workspace/src/speech_decoder.rs)), strictly grounding lexical realization in active workspace concepts, learned `ConceptRelation`s, and `MemoryQaResult`.
  2. Intercept EN/PT Q&A cleanly inside `CognitiveEngine::step` before syntactic induction ([`qa.rs`](../crates/noema-workspace/src/qa.rs)), track epoch `ModalityId`s on `EpisodicTrace`, keep `Idle` rumination strictly inhibited while letting any `!is_idle` active stimulus verbalize across `CognitiveEngine` and `LanguageOutputPipeline`, and emit `AskQuestion` on recurring uncertain concepts past cooldown.
  3. Add explicit `canonical_labels` + headword-priority confidences (`>= 0.86` headwords vs `<= 0.78` secondary synonyms) in [`hydrate.rs`](../crates/noema-grounding/src/hydrate.rs), pack CBOR v4 embeddings via `f32_le_bytes` read with `deserialize_byte_buf` (backwards-compatible with v1/v2/v3), and cache `30,000` hydrated concepts on disk in `load_or_hydrate_cached_memory`.
- **Consequences:** Trains `speech_decoder_256d.bpk` to **`100.0%` held-out intent/slot/style accuracy (`concept_cos = 0.972`)**, drops `30,071`-concept startup to **`0.150–0.158s`** warm (`1.922s` cold build) and CBOR v4 save/reload to **`~97–125 ms`**, eliminates `"take_the_air"`/`"open_up"`/`"management"` display collisions, preserves all 5 core checkpoints untouched, and keeps `bench-vram` @ `100,069` concepts at **`3.581 ms/epoch`** (`72/72` tests passing, `0` clippy warnings).

---

## 4. Verified Baselines & Benchmark History

All measurements below were directly observed after their respective final commits on `AMD Radeon 8060S Graphics (RADV STRIX_HALO | backend=Vulkan | driver=radv Mesa 26.2.7)`.

### Test & Lint Baseline (Milestone 13, `2026-12-09`)
- **Tests (`cargo test --offline -- --test-threads=1`):** **72/72 tests passed, 0 failed, 0 ignored** (`noema-cli`: 0, `noema-core`: 5, `noema-grounding`: 4 in `5.69s`, `noema-ingest`: 2, `noema-inspector`: 0, `noema-memory`: 10 in `0.01s`, `noema-workspace`: 51 in `8.62s` — incl. `ask_question_action_roundtrips_json`, `canonical_label_overrides_secondary_synonyms_and_roundtrips_cbor_v4`, `hypernym_chain_traverses_multi_hop_and_avoids_cycles`, `canonical_display_prefers_headwords_over_secondary_synonyms`, `relational_qa_walks_multi_hop_in_en_and_pt_without_hallucinating_unknown`, `episodic_qa_reflects_nameless_percept_then_updates_automatically_after_unification`, `host_speech_decoder_matches_burn_forward_within_1e4`, `speech_decoder_training_converges_and_checkpoint_roundtrips`, `speech_decoder_updates_naturally_after_nameless_unification_en_and_pt`, `recurring_nameless_and_provisional_concepts_trigger_ask_question_and_resolve_after_teaching`, and `grounded_relational_and_episodic_qa_updates_after_sleep_unification`).
- **Clippy (`cargo clippy --offline -p noema-core -p noema-memory -p noema-grounding -p noema-workspace -p noema-cli -p noema-inspector --no-deps --all-targets -- -D warnings`):** **exits 0 with 0 warnings**. *(Pre-existing Milestone 1 lints remain only in untouched `noema-ingest/src/cifar100.rs`.)*

### Milestone 13 Neural Speech Decoder, Active Curiosity, Q&A & Cached `30k` Lexicon Checks
- **`noema train-speech` (`35` epochs on `AMD Radeon 8060S` Vulkan, `2,000` train + `400` held-out val samples, `10` intents, EN+PT):**
  - Training loss `2.0100 -> 0.0299` (`0.136–0.150s/epoch` steady); Baseline -> Final Held-Out Val: **`intent_acc: 9.2% -> 100.0%`**, **`slot_acc: 58.1% -> 100.0%`**, **`style_acc: 26.0% -> 100.0%`**, **`concept_cos: 0.010 -> 0.972`**; saved `data/checkpoints/speech_decoder_256d.bpk` (`637K`, preserving all 5 pre-existing checkpoints untouched).
- **`noema speech-demo` (`30,071` concepts in `32.37 MiB` VRAM):**
  - **Cached Startup & Hygiene:** Cold cache build (`hydrated_memory_30000_256d_v1.cbor`, `40M`) completes in **`1.922s`**; warm cache hit starts in **`0.150–0.151s`** (`< 3.0s` target); canonical display resolves `walk -> walk (C131)`, `open -> open (C142)`, `traveler -> traveler (C127)`.
  - **Broca EN/PT Decoding & Active Curiosity:** Composes EN (`"traveler walk toward warm beach; recalling shore, travel."`) and PT (`"traveler walk toward praia quente; lembrando shore, plage."`), emits `AskQuestion(target=C30072, u=0.99)` on 2nd HD `coast.png` sighting and `AskQuestion` on recurring provisional `"glorb"` (`LanguageOutputPipeline` `16` emissions, `AskQuestion emitted=true`), unifies `C30072 -> beach (C101)` in sleep and automatically shifts `.png` speech to `"I notice beach; recalling shore, plage."`.
  - **Grounded Q&A & CBOR v4 Persistence:** Answers EN/PT relational (`"towards is a direction; linked to is, glorb, a."` / `"towards é um(a) direction..."`, `"examples of 'direction': towards, glorb."`), updated episodic recall (`"earlier I saw: beach (epoch 15)."` / `"vi recentemente: praia (época 15)."`), and honest unknown refusal (`"what is blargle?"`); saves `30,073` concepts in **`96.6–102.0 ms`** and reloads in **`106.7–125.1 ms`**.
- **`noema-inspector --smoke-test` (`30,071` cached concepts):** Initialized in **`158.4 ms`** (`0.13s` cache hit), verifies canonical `"walk"` & `"open"`, `Emergent('direction')` (`3` concepts), grounded Q&A (`"what is towards?" -> "towards is a direction; linked to is, northward, ahead."`), **`step_ms = 3.56 ms`**, `last_F = -1.077`, reloading **`30,076` concepts + `1` emergent category in `109.7 ms`**.
- **`noema perceptual-demo`:** `4/4` HD `.png`, `3/3` `.wav`, `2/2` motor telemetry; sleep `4154.4 ms`, `beach(C101)` `unified_merges=2`, `modalities=[audio, text, vision]`, `rollbacks=0`, **`100.0%` anchor retention** (`audio: 0.4160->0.0017`, `motor: 0.4215->0.0034`, `vision: 0.4228->0.0019`), `loaded_perceptual_adapters=3`.
- **`noema stream-demo`:** `15.0 Hz` (`rumination_speech_leaks = 0`), unthrottled continuous 31 ticks **`mean_step_ms = 3.505 ms` | `steady_step_ms = 3.514 ms`**, `shutdown_clean = true`.
- **`noema modality-demo`:** Vision + Audio unify cleanly into `'beach' (C101)` (`modalities=[audio, text, vision]`, `reloaded_canon_match = true`).
- **`noema plasticity-demo`:** Surprise `1.452 -> 1.263`, `focus_prob 0.270 -> 0.497`, held-out **`val_acc = 89.2%`** (`jepa_updates=1 (rollbacks=0)`, `policy_updates=1 (rollbacks=0)`, `post_reload_energy=15.785`).
- **`noema neurogenesis-demo`:** Spawns `Rim1('sonar_echo')` in **`591.9 ms`**, **`4/4` Top-2**, `Baseline dynamic hijack: false`, **`Active dyn step steady mean: 2.39 ms`** (`cold #1: 16.09 ms`), prunes cleanly (`0` remaining).
- **`grounded-demo`:** Exits `0` across all 5 acts (`4,072` concepts, `ConsolidateSleep` synapses `3459 -> 3467`).
- **`bench-vram --concepts 100000 --epochs 100`:** `100,069` concepts (`100.72 MiB` VRAM buffers) hydrated in `2.14s`; Q=8 GEMM recall **`1.939 ms` / batch (`4,124.8 queries/s`)**; 100-epoch live loop **`mean = 3.581 ms` | `p95 = 4.690 ms` | `max = 19.383 ms`** (`< 5.0 ms` target); `4` sleep cycles (`110,229` synapses, `mean_deg = 2.203`, `max_deg = 48`).

### Test & Lint Baseline (Milestone 12, `2026-12-09`)
- **Tests (`cargo test -- --test-threads=1`):** **61/61 tests passed, 0 failed, 0 ignored** (`noema-cli`: 0, `noema-core`: 4, `noema-grounding`: 3 in `5.69s`, `noema-ingest`: 2, `noema-inspector`: 0, `noema-memory`: 8 in `0.01s`, `noema-workspace`: 44 in `8.18s` — incl. `hd_png_vision_pipeline_keeps_perturbed_views_close_and_unrelated_objects_far`, `wav_spectrogram_pipeline_roundtrips_and_separates_distinct_sounds`, `sensor_telemetry_pipeline_reads_csv_and_distinguishes_regimes`, `host_adapter_cache_matches_burn_forward_within_1e4_and_roundtrips_bpk`, `perceptual_adapter_sleep_consolidation_reduces_loss_and_enforces_rollback_guard`, and `end_to_end_real_perceptual_pipelines_unify_adapt_in_sleep_and_roundtrip_session`).
- **Clippy (`cargo clippy -p noema-core -p noema-memory -p noema-grounding -p noema-workspace -p noema-cli -p noema-inspector --no-deps --all-targets -- -D warnings`):** **exits 0 with 0 warnings**. *(Pre-existing Milestone 1 lints remain only in untouched `noema-ingest/src/cifar100.rs`.)*

### Milestone 12 Real Perceptual Encoders, Sleep Adapter Plasticity & Regression Checks
- **`noema perceptual-demo` (on `AMD Radeon 8060S` Vulkan, zero core retrain over `4,072` hydrated WordNet concepts):**
  - **Act 1 (`320×240` `.png` Visual Induction):** Induces `C4073..C4076` nameless concepts (`vis_beach.png`, `vis_amphora.png`, `vis_fern.png`, `vis_grid.png`) and hits **`4/4`** view-invariance matches on shifted/brightness/noisy `.png` variants.
  - **Act 2 (`.wav` Spectrograms & 4-Channel Motor Telemetry):** Induces `C4077..C4079` (`ocean_surf`, `harmonic_chirp`, `engine_pulse`, **`3/3`** repeat matches) and `C4080..C4081` (`motor_cruise`, `motor_stall`, **`2/2`** repeat matches).
  - **Act 3 (Unification + GPU Perceptual Adapter Plasticity in Sleep, `3195.6 ms`):** Unifies HD `beach` photo + `ocean_surf` WAV into `C101 ('beach')` (`modalities=[audio, text, vision]`, `unified_merges=2`) and runs GPU `ConsolidatePerceptualAdapter` across all 3 channels with **`0` rollbacks**:
    - `audio`: loss `0.3510 -> 0.0016` | **`anchor_retention = 100.0%`**
    - `motor`: loss `0.4378 -> 0.0040` | **`anchor_retention = 100.0%`**
    - `vision`: loss `0.4477 -> 0.0020` | **`anchor_retention = 100.0%`**
    - Post-sleep unseen harder probes resolve `beach_v3.png -> C101 ('beach')`, `surf_v3.wav -> C101 ('beach')`, while `amphora.png -> C4074` remains distinct.
  - **Act 4 (Session Persistence):** Saves & reloads **`loaded_perceptual_adapters = 3`** (`perceptual_adapter_{audio,motor,vision}.bpk`) cleanly (`beach.png -> 'beach' = true | surf.wav -> 'beach' = true`).
- **`noema stream-demo`:** `15.0 Hz` Act 1+2 (`rumination_speech_leaks = 0`, `motor_rest = true`), unthrottled continuous 31 ticks **`mean_step_ms = 3.512 ms` | `steady_step_ms = 3.478 ms`**, `shutdown_clean = true`.
- **`noema modality-demo`:** Vision (`C4073`) & Audio (`C4074`) unify cleanly into `'beach' (C101)` (`reloaded_canon_match = true`).
- **`noema plasticity-demo`:** Surprise `1.452 -> 1.262`, `focus_prob 0.270 -> 0.498`, held-out **`val_acc = 88.3%`** (`jepa_updates=1 (rollbacks=0)`, `policy_updates=1 (rollbacks=0)`).
- **`noema neurogenesis-demo`:** Spawns `Rim1('sonar_echo')` in **`456.0 ms`**, **`4/4` Top-2**, `Baseline dynamic hijack: false`, **`Active dyn step steady mean: 2.26 ms`** (`cold #1: 14.23 ms`), prunes cleanly (`0` remaining).
- **`grounded-demo`:** Exits `0` across all 5 acts (`4,072` concepts, `BindLexeme floresta`, `ConsolidateSleep` synapses `3457 -> 3465`).
- **`noema-inspector --smoke-test`:** `last_F = -0.827`, `slots = 8`, `emergent_cats = 1`, `step_ms = 3.76 ms`, reloads **`4,077` concepts and `1` emergent category** (`runtime ticks = 28, mean = 12.03 ms`).
- **`bench-vram --concepts 100000 --epochs 100`:** `100,069` concepts (`100.72 MiB` VRAM buffers) hydrated in `1.96s`; Q=8 GEMM recall **`1.756 ms` / batch (`4,556.1 queries/s`)**; 100-epoch live loop **`mean = 3.673 ms` | `p95 = 4.212 ms` | `max = 22.095 ms`** (`< 5.0 ms` target); `4` sleep cycles (`110,229` synapses, `mean_deg = 2.203`, `max_deg = 48`).

### Test & Lint Baseline (Milestone 11, `2026-12-09`)
- **Tests (`cargo test -- --test-threads=1`):** **55/55 tests passed, 0 failed, 0 ignored** (`noema-core`: 4, `noema-grounding`: 3 in `5.66s`, `noema-ingest`: 2, `noema-inspector`: 0, `noema-memory`: 8 in `0.01s`, `noema-workspace`: 38 in `8.03s` — incl. `language_and_motor_pipelines_inhibit_during_idle_rumination_and_fire_on_stimulus`, `endless_runtime_ticks_autonomously_coalesces_multiframe_and_inhibits_rumination_speech`, and `runtime_handle_supports_concurrent_producers_and_live_commands`).
- **Clippy (`cargo clippy -p noema-core -p noema-memory -p noema-grounding -p noema-workspace -p noema-cli -p noema-inspector --no-deps --all-targets -- -D warnings`):** **exits 0 with 0 warnings**. *(Pre-existing Milestone 1 lints remain only in untouched `noema-ingest/src/cifar100.rs`.)*

### Milestone 11 Endless Runtime, Decoupled Output Pipelines & Regression Checks
- **`noema stream-demo` (on `AMD Radeon 8060S` Vulkan, zero retrain over `4,072` hydrated WordNet concepts):**
  - **Act 1 (Concurrent async producers @ `15.0 Hz`):** `eeg_packets = 2`, `speech_outputs = 2` (`"traveler walk toward calm forest..."`, `"noticing unfamiliar vision stimulus (nameless C4074)..."`), `motor_commands = 2` (`Explore` JSON w/ bounded `axes` in `[-1.0, 1.0]`).
  - **Act 2 (Autonomous Idle Rumination & Organic Sleep):** `eeg_packets = 12`, `sleep_reached = true`, `speech_emissions = 0`, **`rumination_speech_leaks = 0`**, `motor_rest = true` (`MotorActionKind::Rest` JSON at `Epoch 16`).
  - **Act 3a (Wake-up interruption & paced telemetry):** Immediate `wake_speeches = 1`, `wake_motors = 1` (`Explore`), `Paced RuntimeLoopStats (15.0 Hz)`: `total_ticks = 15, idle_ticks = 12, stimulus_ticks = 3, mean_step_ms = 7.873 ms, steady_step_ms = 7.928 ms, max_step_ms = 34.552 ms, sleep_cycles = 1` (reflecting spaced inter-tick GPU wakeups + Epoch 4 `sync_new_concepts` JIT).
  - **Act 3b (Sustained continuous unthrottled stream w/ all 3 decoupled output pipelines):** `total_ticks = 31, idle_ticks = 31, eeg_received = 30`, **`mean_step_ms = 2.799 ms` | `steady_step_ms = 2.785 ms`** (`< 5.0 ms` target) | `max_step_ms = 13.214 ms`, **`rumination_speech_leaks = 0`**, **`shutdown_clean = true`**.
- **`noema-inspector --smoke-test` (`CognitiveRuntime` + `EegOutputSubscriber` + 260ms unpaused 20 Hz burst):** `last_F = -0.827`, `slots = 8`, `emergent_cats = 1`, `step_ms = 3.66 ms`, reloads **`4,077` concepts and `1` emergent category** cleanly (`runtime ticks = 28, mean = 14.88 ms`).
- **`noema modality-demo`:** Vision (`C4073`) & Audio (`C4074`) unify cleanly into `'beach' (C101)` (`modalities=[audio, text, vision]`, `merged_aliases=2`, CBOR v3 `reloaded_canon_match=true`).
- **`noema plasticity-demo`:** GPU sleep plasticity **`1547.4 ms`** (`0` rollbacks), surprise `1.452 -> 1.262`, `focus_prob 0.270 -> 0.498`, held-out **`val_acc = 88.3%`**, session reload `jepa=true, policy=true, post_reload_energy=15.784`.
- **`noema neurogenesis-demo`:** Spawns `Rim1('sonar_echo')` in **`588.8 ms`**, **`4/4` Top-2 hit rate**, `Baseline dynamic hijack: false`, **`Active dyn step steady mean: 2.36 ms`** (`cold probe #1: 14.88 ms`), prunes cleanly (`0` remaining).
- **`grounded-demo`:** Exits `0` across all 5 acts (`4,072` concepts, `BindLexeme floresta`, `ConsolidateSleep` synapses `3457 -> 3465`).
- **`bench-vram --concepts 100000 --epochs 100`:** `100,069` concepts (`100.72 MiB` VRAM buffers) hydrated in `1.95s`; Q=8 GEMM recall **`1.791 ms` / batch (`4,466.8 queries/s`)**; 100-epoch live loop **`mean = 3.871 ms` | `p95 = 4.629 ms` | `max = 29.172 ms`** (`< 5.0 ms` target); `4` sleep cycles (`110,229` synapses, `mean_deg = 2.203`, `max_deg = 48`).

### Test & Lint Baseline (Milestone 10, `2026-12-09`)
- **Tests (`cargo test -- --test-threads=1`):** **52/52 tests passed, 0 failed, 0 ignored** (`noema-core`: 4, `noema-grounding`: 3 in `5.63s`, `noema-ingest`: 2, `noema-inspector`: 0, `noema-memory`: 8 in `0.01s`, `noema-workspace`: 35 in `7.91s` — incl. `nameless_perceptual_concept_unifies_with_word_during_sleep_and_roundtrips_cbor`, `audio_and_sensor_pipelines_mint_and_reidentify_nameless_concepts`, and `multimodal_co_occurrence_unifies_nameless_vision_and_word_in_sleep`).
- **Clippy (`cargo clippy -p noema-core -p noema-memory -p noema-grounding -p noema-workspace -p noema-cli -p noema-inspector --no-deps --all-targets -- -D warnings`):** **exits 0 with 0 warnings**. *(Pre-existing Milestone 1 lints remain only in untouched `noema-ingest/src/cifar100.rs`.)*

### Milestone 10 Per-Modality Pipelines, Nameless Concepts & Regression Checks
- **`noema modality-demo` (on `AMD Radeon 8060S` Vulkan, zero retrain over `4,072` hydrated WordNet concepts):**
  - **Act 1 (Nameless Perceptual Minting):** `VisionFrame(dim=256)` mints nameless `C4073` (`repeat_hit=true, re_induced=false`), `AudioFrame(bands=8)` mints nameless `C4074` (`nameless=true`) separate from WordNet noun `C101 ('beach')`.
  - **Act 2 (Wakefulness Cross-Modal Co-Occurrence):** Concepts remain unmerged (`canon(c_vis)=C4073, canon(c_aud)=C4074, nameless_count=2`).
  - **Act 3 (Sleep Consolidation `[Epoch 15]`):** Emits `UnifyConcepts(keep=C4073 <- absorbed=C4074, ev=5.94)` + `UnifyConcepts(keep=C101 'beach' <- absorbed=C4073, ev=3.91)`, converging to `canon(c_vis)=C101, canon(c_aud)=C101`, `modalities=[audio, text, vision]`, `merged_aliases=2`.
  - **Act 4 (Post-Unification Modality Probes & CBOR v3):** Vision-only (`Epoch 16`) and Audio-only (`Epoch 17`) probes both activate `beach(C101:1.00)` and recall `geological_formation`, `shore`, `plage`, `sand` (`0.99`); CBOR v3 snapshot reload confirms `reloaded_canon_match=true`.
- **`noema plasticity-demo`:** Pre-sleep surprise `1.452`, `focus_prob = 0.270`, held-out `val_acc = 96.7%`; GPU sleep plasticity **`1572.8 ms`** (`jepa_updates=1 (rollbacks=0)`, `policy_updates=1 (rollbacks=0)`); post-sleep surprise **`1.452 -> 1.262`**, `focus_prob` **`0.270 -> 0.498`**, held-out **`val_acc = 88.3%`**, session reload **`jepa=true, policy=true, post_reload_energy=15.785`**.
- **`noema neurogenesis-demo`:** Spawns `Rim1('sonar_echo')` in **`591.4 ms`**, **`4/4` Top-2 hit rate**, `Baseline dynamic hijack: false`, **`Active dyn step steady mean: 2.44 ms`** (`cold probe #1: 15.11 ms`), prunes cleanly (`Remaining dynamic specialists: 0`).
- **`noema-inspector --smoke-test`:** `last_F = -2.405`, `slots = 8`, `emergent_cats = 1`, `step_ms = 2.37 ms`, reloads **`4,077` concepts and `1` emergent category**.
- **`grounded-demo`:** Exits `0` across all 5 acts (`4,072` concepts, `BindLexeme floresta`, `ConsolidateSleep` synapses `3457 -> 3465`, zero unintended unifications).
- **`bench-vram --concepts 100000 --epochs 100`:** `100,069` concepts (`100.72 MiB` VRAM buffers) hydrated in `1.95s`; Q=8 GEMM recall **`1.789 ms` / batch (`4,470.6 queries/s`)**; 100-epoch live loop **`mean = 3.624 ms` | `p95 = 4.949 ms` | `max = 18.940 ms`** (`< 5.0 ms` target); `4` sleep cycles (`110,229` synapses, `mean_deg = 2.203`, `max_deg = 48`).

### Test & Lint Baseline (Milestone 9, `2026-12-09`)
- **Tests (`cargo test -- --test-threads=1`):** **49/49 tests passed, 0 failed, 0 compiler warnings** (`noema-core`: 4, `noema-grounding`: 3 in `5.60s`, `noema-ingest`: 2, `noema-inspector`: 0, `noema-memory`: 7, `noema-workspace`: 33 in `7.79s` — incl. `sleep_jepa_consolidation_reduces_novel_sequence_surprise_without_forgetting_anchors`, `sleep_policy_consolidation_learns_explicit_live_feedback_without_forgetting_baseline`, and `session_persistence_roundtrips_adapted_jepa_and_policy_weights`).
- **Clippy (`cargo clippy -p noema-core -p noema-memory -p noema-grounding -p noema-workspace -p noema-cli -p noema-inspector --no-deps --all-targets -- -D warnings`):** **exits 0 with 0 warnings**. *(Pre-existing Milestone 1 lints remain only in untouched `noema-ingest/src/cifar100.rs`.)*

### Milestone 9 Lifelong Sleep Neural Plasticity & Regression Checks
- **`noema plasticity-demo` (on `AMD Radeon 8060S` Vulkan, `4,072` hydrated WordNet `256d` concepts + all 5 checkpoints):**
  - **Pre-sleep baseline:** novel 4-vector cycle mean JEPA surprise = **`1.452`**, probe `focus_prob = 0.270`, held-out policy `val_acc = 96.7%`.
  - **Wakefulness exposure:** buffers `pending_jepa_windows = 5`, `pending_explicit_feedback = 3`, `pending_policy_samples = 16`.
  - **Sleep consolidation (`Epoch 31`):** emits `ConsolidateNeuralWeights(jepa_win=6: 0.990->0.568, policy_n=7 [fb=3]: 1.036->0.651)` (plus `SpawnSpecialist(Rim1)`) in **`2190.1 ms`** on Vulkan GPU (**`jepa_updates = 1 (rollbacks = 0)`**, **`policy_updates = 1 (rollbacks = 0)`**).
  - **Post-sleep adaptation & retention:** novel cycle mean surprise drops **`1.452 -> 1.262`**; probe `focus_prob` climbs **`0.270 -> 0.498`** (flipping `policy_top2 = [focus_association(0.50), emit_response(0.38)]`); held-out policy **`val_acc = 88.3%`** (`>= 85%`); adapted `workspace_jepa.bpk` + `policy.bpk` reload cleanly (**`jepa=true, policy=true, post_reload_energy=15.784`**).
- **`noema neurogenesis-demo`:** Captures `6` unexplained gaps (`sonar_echo`), spawns `Rim1` in **`587.6 ms`**, achieves **`4/4` Top-2 hit rate**, **`Baseline dynamic hijack: false`**, **`Active dyn step steady mean: 2.42 ms`** (`cold probe #1: 15.19 ms`), and prunes on extended deprivation (`Remaining dynamic specialists: 0`).
- **`noema-inspector --smoke-test`:** `last_F = -2.405`, `slots = 8`, `emergent_cats = 1`, `step_ms = 2.60 ms`, reloads **`4,077` concepts and `1` emergent category**.
- **`grounded-demo`:** Exits `0` cleanly across all 5 acts (`4,072` concepts).
- **`bench-vram --concepts 100000 --epochs 100`:** `100,069` concepts (`100.72 MiB` VRAM buffers) hydrated in `1.93s`; Q=8 GEMM recall **`1.740 ms` / batch (`4,597.1 queries/s`)**; 100-epoch live loop **`mean = 3.605 ms` | `p95 = 4.172 ms` | `max = 20.481 ms`** (`< 5.0 ms` target); `4` sleep cycles (`110,229` synapses, `mean_deg = 2.203`, `max_deg = 48`).

### Test & Lint Baseline (Milestone 8, `2026-12-09`)
- **Tests (`cargo test -- --test-threads=1`):** **46/46 tests passed, 0 failed, 0 compiler warnings** (`noema-core`: 4, `noema-grounding`: 3 in `5.59s`, `noema-ingest`: 2, `noema-inspector`: 0, `noema-memory`: 7, `noema-workspace`: 30 in `7.70s` — incl. `dynamic_rim_pool_freezes_inactive_base_and_dynamic_specialists`, `sleep_neurogenesis_spawns_specialist_capturing_novel_domain_without_degrading_baseline`, and `sleep_homeostasis_prunes_underutilized_and_merges_redundant_specialists`).
- **Clippy (`cargo clippy -p noema-core -p noema-memory -p noema-grounding -p noema-workspace -p noema-cli -p noema-inspector --no-deps --all-targets -- -D warnings`):** **exits 0 with 0 warnings**. *(Pre-existing Milestone 1 lints remain only in untouched `noema-ingest/src/cifar100.rs`.)*

### Milestone 8 Dynamic RIM Neurogenesis, Sleep Homeostasis & Regression Checks
- **`noema neurogenesis-demo` (on `AMD Radeon 8060S` Vulkan):**
  - Baseline utterance (`"the traveler walked toward the forest"`): `rim_top2=[syntactic_relational(0.76), causal_temporal(0.24)]`, `F=-1.767`.
  - Sustaining novel domain (`sonar_echo`): `novelty_buffer` captures **`6` unexplained high-surprise gaps** (`surprise = 1.450–1.464`).
  - Sleep consolidation (`Epoch 25`): triggers `SpawnSpecialist(id=Rim1, name="sonar_echo", cluster=6, mean_surprise=1.45)` in **`607.5 ms`** GPU sleep time (`Post-sleep dynamic RIMs: 1`).
  - Post-sleep novel probes & baseline preservation: **Top-2 hit rate = `4/4`** (`Rim1(sonar_echo)` `0.53–0.55` + `spatial_visual`), **`Baseline dynamic hijack: false`** (`syntactic_relational(0.70), causal_temporal(0.30)`), **`Active dyn step steady mean: 2.34 ms`** (`cold probe #1` w/ `[1, 5, 256]` Vulkan pipeline JIT: `29.28 ms`).
  - Extended sleep deprivation (`Epoch 137`): triggers `PruneSpecialist(id=Rim1, name="sonar_echo", reason="underutilized", merged_into=None)` (`Pruning triggered: true | Remaining dynamic specialists: 0`).
- **`noema-inspector --smoke-test`:** Hydrates `4,072` WordNet `256d` concepts (`last_F = -2.405`, `slots = 8`, `emergent_cats = 1`, `step_ms = 2.41 ms`) and reloads `4,077` concepts + `1` emergent category via session persistence.
- **`grounded-demo`:** Loads all 5 checkpoints cleanly (`4,072` concepts), executes all 5 acts (`BindLexeme floresta`, `ConsolidateSleep`) with `0` spurious dynamic spawns.
- **`bench-vram --concepts 100000 --epochs 100` (with `DynamicRimPool` + `VramMemoryIndex`):**
  - `100,069` hydrated concepts (`100.72 MiB` VRAM tensor buffers) in `1.95s`; Q=8 GEMM recall **`1.758 ms` / batch (`4,550.3 queries/s`)**; 100-epoch live loop **`mean = 3.613 ms` | `p95 = 4.285 ms` | `max = 20.278 ms`** (`< 5.0 ms` target); **`4` sleep cycles** (`110,229` synapses, `mean_deg = 2.203`, `max_deg = 48`).

### Test & Lint Baseline (Milestone 7, `2026-12-09`)
- **Tests (`cargo test -- --test-threads=1`):** **43/43 tests passed, 0 failed, 0 compiler warnings** (`noema-core`: 4, `noema-grounding`: 3 in `5.61s`, `noema-ingest`: 2, `noema-inspector`: 0, `noema-memory`: 7, `noema-workspace`: 27 in `7.16s` — incl. `frame_learner_loads_legacy_4_class_json`, `provisional_induction_on_pre_det_relational_slot`, `definitional_learning_links_and_pulls_embedding`, and `sleep_materializes_emergent_category_and_generalizes_zero_shot`).
- **Clippy (`cargo clippy -p noema-core -p noema-memory -p noema-grounding -p noema-workspace -p noema-cli -p noema-inspector --no-deps --all-targets -- -D warnings`):** **exits 0 with 0 warnings**. *(Pre-existing Milestone 1 lints remain only in untouched `noema-ingest/src/cifar100.rs`.)*

### Milestone 7 Open Ontology, Emergent Categories & Visual Inspector Checks
- **`noema-inspector --smoke-test`:** Hydrates `4,072` WordNet `256d` concepts on AMD Radeon 8060S Vulkan (`step_ms = 2.59 ms`), runs EN/PT utterances, multimodal `'floresta'`, online `/teach`, `towards`/`northward`/`ahead is a direction`, and sleep (`[Epoch 22] sleep materialized new category 'direction' (3 concepts).`, `last_F = -2.405`, `emergent_cats = 1`), reloading **`4,077` concepts and `1` emergent category** cleanly via CBOR+JSON persistence.
- **`grounded-demo` (auto-loaded all 5 legacy checkpoints, incl. 4-class `frame_learner_bilingual.json`):** Loads cleanly (`4,072` hydrated concepts), notes uncertain pre-determiner/ambiguous slots provisionally (`zorbak` at Epoch 07 as `Provisional(Unknown)`), induces `valdris(Location)`, `skarned(Action)`, `pluvish(Property)`, grounds `pt:"floresta" -> forest(C34)`, and completes Act 5 `ConsolidateSleep(replayed=8, strengthened=70, pruned=1, mean_deg=1.700)`.
- **`bench-vram --concepts 100000 --epochs 100` (with in-place `sync_modified_rows` + Active Inference + RIMs):**
  - `100,069` hydrated concepts (`100.72 MiB` VRAM buffers) in `1.97s`; Q=8 GEMM recall **`1.699 ms` / batch (`4,708.3 queries/s`)**; 100-epoch live loop **`mean = 3.918 ms` | `p95 = 7.243 ms` | `max = 19.610 ms`** (`< 5.0 ms` mean target); **`4` sleep cycles** (`110,229` synapses, `mean_deg = 2.203`, `max_deg = 48`).

### Test & Lint Baseline (Milestone 6, `2026-12-09`)
- **Tests (`cargo test -- --test-threads=1`):** **39/39 tests passed, 0 failed, 0 compiler warnings** (`noema-core`: 4, `noema-grounding`: 3 in `5.70s`, `noema-ingest`: 2, `noema-inspector`: 0, `noema-memory`: 7 — incl. `associative_memory_cbor_snapshot_roundtrip_preserves_bilingual_state`, `noema-workspace`: 23 in `7.10s` — incl. `active_inference_policy_prefers_ruminate_on_idle_and_respond_on_utterance`, `active_inference_policy_training_improves_accuracy_and_checkpoint_roundtrips`, `generator_respects_en_and_pt_adjective_word_order`, `generator_verbalizes_induction_and_visual_perception`, and `live_session_save_and_reload_preserves_online_portuguese_learning`).
- **Clippy (`cargo clippy -p noema-core -p noema-memory -p noema-grounding -p noema-workspace -p noema-cli -p noema-inspector --no-deps --all-targets -- -D warnings`):** **exits 0 with 0 warnings**. *(Pre-existing Milestone 1 lints remain only in untouched `noema-ingest/src/cifar100.rs`.)*

### Milestone 6 Active Inference Policy, Inspector & Regression Checks
- **`train-policy --epochs 25 --concepts 4000` (`4,072` hydrated WordNet `256d` concepts, `1,200` train + `300` held-out val samples):**
  - Baseline Val -> Epoch 25 Val: `val_ce: 1.2025 -> 0.8653`, `val_v: 0.2410 -> 0.0003`, **held-out `val_acc: 66.3% -> 97.7%`** (`0.053s/epoch` on Radeon 8060S Vulkan GPU, saved to `data/checkpoints/policy_256d.bpk`).
- **`grounded-demo` (auto-loaded all 5 checkpoints: `grounding_256d.bpk`, `workspace_jepa_256d.bpk`, `rim_specialists_256d.bpk`, `policy_256d.bpk`, `frame_learner_bilingual.json`):**
  - Emits autonomous Active Inference posteriors & free energy (`F = -1.365` on `'sea'` photo -> `emit_response(0.56)` -> `perceiving sea (with plain, cloud); recalling body of water, hydrosphere.`; `F = -0.699` on next `Idle` -> `focus_association(0.64)` -> `FocusAssociation(beaufort_sea)`; `valdris`/`skarned`/`pluvish` inductions + `StoreEpisode`; `pt:"floresta"` multimodal binding + PT compositional response `"percebendo floresta; lembrando vegetation, bosk."`; Act 5 `internal_ruminate(0.81)` + `ConsolidateSleep(replayed=8, strengthened=68, pruned=1, mean_deg=1.700)`).
- **`noema-inspector --smoke-test`:** Initializes `4,072` WordNet `256d` concepts on AMD Radeon 8060S Vulkan (`slots=8`, `last_F = -0.931`), executes live EN/PT utterances, multimodal `'floresta'` episode, online `/teach` translation (`pt:"oceano"`), `Idle` tick, and verifies CBOR+JSON session persistence (`4,073` concepts reloaded cleanly).
- **`bench-vram --concepts 100000 --epochs 100` (with `ActiveInferencePolicy` + `RimSpecialistBank` + `WorkspaceModel`):**
  - `100,069` hydrated concepts (`100.72 MiB` VRAM tensor buffers) in `3.35s`; Q=8 GEMM recall **`1.813 ms` / batch (`4,412.5 queries/s`)**; 100-epoch live loop **`mean = 3.666 ms` | `p95 = 4.709 ms` | `max = 22.994 ms`** (`< 5.0 ms` target); **`4` sleep cycles** (`110,229` synapses, `mean_deg = 2.203`, `max_deg = 48`).

### Test & Lint Baseline (Milestone 5, `2026-12-09`)
- **Tests (`cargo test -- --test-threads=1`):** **33/33 tests passed, 0 failed, 0 compiler warnings** (`noema-core`: 4, `noema-grounding`: 3 in `5.67s`, `noema-ingest`: 2, `noema-memory`: 6 — incl. `induce_concept_normalizes_unscaled_context_hint`, `noema-workspace`: 18 in `6.82s` — incl. `frame_learner_acquires_english_and_portuguese_word_order_without_hardcoded_rules` and `portuguese_curriculum_reuses_concepts_with_zero_english_degradation`).
- **Clippy (`cargo clippy -p noema-core -p noema-memory -p noema-grounding -p noema-workspace -p noema-cli --no-deps --all-targets -- -D warnings`):** **exits 0 with 0 warnings**. *(Pre-existing Milestone 1 lints remain only in untouched `noema-ingest/src/cifar100.rs`.)*

### Milestone 5 Bilingual EN+PT Curriculum & Self-Supervised Frame Learner (`train-pt --concepts 4000`)
- **Hydration & Concept Reuse:** `4,072` hydrated WordNet concepts -> `4,072` post-curriculum (**`0` duplicate concepts minted**); **`21` multimodal PT visual bindings (`exactConceptId` matches)** + **`164` contextual PT lexical bindings** onto shared `ConceptId`s.
- **English Zero-Degradation Preservation:** **`15/15 (100.0%)` English `ConceptId` retention**; **`98.2%` Stage 2 top-5 recall overlap** (after live multimodal episodes + lexical bindings); **`92.7%` post-sleep top-5 recall overlap**; **`6/6` Portuguese `ConceptId` alignment & PT associative cluster recalls**.
- **Self-Supervised `SyntacticFrameLearner` (`data/checkpoints/frame_learner_bilingual.json`):**
  - **English training:** `187` masked examples (`counts = [51, 43, 67, 26]`), `train_acc = 96.8%` → **40 unseen EN test frames: `36/40 (90.0%)` | `mean cos = 0.843`** (`Location: 9/10`, `PhysicalObject: 9/10`, `Action: 9/10`, `Property: 9/10`).
  - **Portuguese training:** `173` masked examples (`counts = [53, 36, 54, 30]`), `train_acc = 97.7%` → **40 unseen PT test frames: `39/40 (97.5%)` | `mean cos = 0.844`** (`Location: 10/10`, `PhysicalObject: 9/10`, `Action: 10/10`, `Property: 10/10`).
- **Bidirectional Cross-Lingual Transfer:** **`EN->PT = true | PT->EN = true`** (`thalora` induced in English & recalled in PT coastal/location space; `miravela` induced in Portuguese & recalled in EN forest/location space).

### Milestone 5 Regression Checks (`grounded-demo` & `bench-vram`)
- **`grounded-demo` (auto-loaded `grounding_256d.bpk`, `workspace_jepa_256d.bpk`, `rim_specialists_256d.bpk`, `frame_learner_bilingual.json`):**
  - `4,072` hydrated concepts; unseen `'sea'` photo (`Epoch 01`), `Idle` coastal recalls (`Epoch 02–03`), `valdris(Location)` (`Epoch 05`), `skarned(Action)` (`Epoch 08`), `pluvish(Property)` (`Epoch 09`), unseen `'forest'` photo grounding `pt:"floresta" -> forest(C34)` (`Epoch 10`, recalled at `Epoch 31`), Act 5 `ConsolidateSleep(replayed=8, strengthened=68, pruned=3, mean_deg=1.699)` (`synapses 3453 -> 3461`, `max_deg=48`), and RIM routing counts `[syn=8, vis=2, cau=40, sur=42]`.
- **`bench-vram --concepts 100000 --epochs 100`:**
  - `100,069` hydrated concepts (`100.72 MiB` VRAM tensor buffers) in `1.96s`; Q=8 GEMM recall **`1.669 ms` / batch (`4,793.4 queries/s`)**; 100-epoch live loop **`mean = 3.458 ms` | `p95 = 3.673 ms` | `max = 19.252 ms`** (`< 5.0 ms` target); **`4` sleep cycles** (`110,227` synapses, `mean_deg = 2.203`, `max_deg = 48`).

### Test & Lint Baseline (Milestone 4, `2026-12-09`)
- **Tests (`cargo test -- --test-threads=1`):** **28/28 tests passed, 0 failed, 0 compiler warnings** (`noema-core`: 3, `noema-memory`: 5, `noema-ingest`: 2, `noema-grounding`: 2 in `5.63s`, `noema-workspace`: 16 in `6.72s` — includes `rim_sparse_topk_gating_freezes_inactive_specialists`, `rim_router_specializes_by_input_modality`, `rim_training_improves_routing_and_balances_specialists`, `rim_checkpoint_save_and_load_roundtrip`, `zero_shot_multi_category_induction_exceeds_85_percent_on_unseen_frames`, `multimodal_visual_context_disambiguates_zero_shot_induction`, `cognitive_engine_emits_sparse_rim_telemetry_across_modalities`, and all 4 continuous loop invariants).
- **Clippy (`cargo clippy -p noema-core -p noema-memory -p noema-workspace -p noema-cli --no-deps --all-targets -- -D warnings`):** **exits 0 with 0 warnings**. *(Pre-existing Milestone 1 lints remain in untouched `noema-ingest/src/cifar100.rs`.)*

### Milestone 4 Competitive RIM Training & 256d Zero-Shot Benchmark (`train-rim --epochs 20 --concepts 4000`)
- **Dataset & Architecture:** `4,071` hydrated WordNet concepts; `240` Train + `60` Held-Out Val episodes (length `16`) using real WordNet semantics and CIFAR-100 `train.bin`/`test.bin` visual vectors; 4 competing RIM cells with Top-2 sparse gating (`~1.39s/epoch` on GPU after shader warmup, saved to `data/checkpoints/rim_specialists_256d.bpk`).
- **Convergence:** `train_loss`: `1.5167 -> 0.7084`; held-out `val_route`: `0.7891 -> 0.6677`; held-out `val_write` cosine loss: `0.6194 -> 0.0412`; **held-out `val_top2`: `100.0%`**; balanced specialist shares **`[syn=33%, vis=17%, cau=25%, sur=25%]`**.
- **Held-Out 4-Category Zero-Shot Concept Induction (`256d` WordNet, 40 unseen syntactic frames):**
  - **Overall: `40/40 (100.0%)` | mean prototype cosine = `0.842`**
  - `Location`: `10/10 (100.0%)` | `PhysicalObject`: `10/10 (100.0%)` | `Action`: `10/10 (100.0%)` | `Property`: `10/10 (100.0%)`

### Milestone 4 Regression Checks (`grounded-demo` & `bench-vram`)
- **`grounded-demo` (auto-loaded `grounding_256d.bpk`, `workspace_jepa_256d.bpk`, `rim_specialists_256d.bpk`):**
  - Live Top-2 specialization across acts (`[syn=8, vis=2, cau=40, sur=42]`): `spatial_visual + causal_temporal` on unseen CIFAR-100 `'sea'` photo (`Epoch 01`), `causal_temporal + surprise_detector` during `Idle` coastal recalls, `syntactic_relational + surprise_detector` inducing `valdris (Location)`, `zorbak (PhysicalObject)`, `skarned (Action)`, and `pluvish (Property)` in Act 3, `spatial_visual + syntactic_relational` grounding `pt:"floresta" -> forest(C34)` in Act 4, and `ConsolidateSleep(replayed=8, strengthened=72, pruned=3, mean_deg=1.700)` in Act 5.
- **`bench-vram --concepts 100000 --epochs 100` (with Competitive RIM Bank + Multi-Timescale `WorkspaceModel`):**
  - `100,069` hydrated concepts (`100.72 MiB` VRAM tensor buffers) in `1.91s`; Q=8 GEMM recall **`1.809 ms` / batch (`4,422.5 queries/s`)**; 100-epoch live loop **`mean = 3.471 ms` | `p95 = 4.055 ms`** (`< 5.0 ms` target); **`4` sleep cycles** (`110,227` synapses, `mean_deg = 2.203`, `max_deg = 48`).

### Test Suite Baseline (Milestone 3, `2026-12-09`)
Command: `systemd-run --user --scope -p MemoryHigh=14G -p MemoryMax=18G -p CPUWeight=50 nice -n 10 cargo test -- --test-threads=1`
*(Note: `--test-threads=1` avoids interleaving `Device::flex()`'s process-global RNG `SEED` across concurrent test threads.)*
- **Result:** **21/21 tests passed, 0 failed, 0 compiler warnings** (`noema-core`: 3, `noema-memory`: 5, `noema-ingest`: 2, `noema-grounding`: 2 in `5.64s`, `noema-workspace`: 9 in `5.36s`).

### Milestone 3 Self-Supervised JEPA + VICReg Training (`train-jepa --epochs 18 --concepts 4000`)
- **Dataset:** `320` Train episodes (`160` WordNet narratives across 12 locations + `160` CIFAR-100 `train.bin` visual streams, length `32`) and `80` Held-Out Validation episodes (`40` unseen narrative phrasings + `40` unseen `test.bin` streams).
- **Training & Held-Out Convergence (`18` GPU epochs, `~0.85s/epoch`, saved to `data/checkpoints/workspace_jepa_256d.bpk`):**
  - Train loss: `1.8834 -> 1.1479` (`pred: 0.5471 -> 0.3254`, `ctx: 0.7266 -> 0.3492`).
  - Held-Out `val_pred_loss`: **`1.0183 -> 0.5260`**; Held-Out `val_ctx_loss`: **`0.9669 -> 0.3642`**.
  - VICReg Health (Epoch 00 → 18): `min_std: 0.013 -> 0.168`, `mean_std: 0.028 -> 0.376`, `cov_rms: 0.0566`, `slot_cos: 0.088`.
- **Live 30-Epoch Temporal Persistence & Context-Switch Probes (`CognitiveEngine` over `4,015` WordNet synsets):**
  - **Narrative 1 (`maria entered kitchen -> 30 ticks -> forest`):** `cos@1 = 0.762`, `cos@10 = 0.822 (top5=true)`, `cos@20 = 0.789 (top5=true)`, `cos@30 = 0.736 (top5=true)`; switch → `forest`: `cos = 0.621 (top5=true)`.
  - **Narrative 2 (`traveler arrived beach -> 30 ticks -> hospital`):** `cos@1 = 0.635`, `cos@10 = 0.786 (top5=true)`, `cos@20 = 0.709 (top5=true)`, `cos@30 = 0.641 (top5=true)`; switch → `hospital`: `cos = 0.407 (top5=false)`.
  - **Visual (`unseen CIFAR sea -> 30 Idle ticks -> unseen CIFAR castle`):** `cos@1 = 0.774`, `cos@10 = 0.905 (top5=true)`, `cos@20 = 0.698 (top5=true)`, `cos@30 = 0.521 (top5=false)`; switch → `castle`: `cos = 0.596 (top5=true)`.

### Milestone 3 Regression Checks (`grounded-demo` & `bench-vram`)
- **`grounded-demo` (auto-loaded `workspace_jepa_256d.bpk`):** bounded JEPA surprise across all 5 acts (`1.078`, `1.238`, `1.431`, `1.181`, `1.034`), rich `context_state`-primed `Idle` coastal recalls (`beaufort_sea`, `ross_sea`, `greenland_sea`, `baffin_bay`), `"walked"` → motion verb `take_the_air(C131)`, `"valdris"` induced zero-shot (`C4016`), `pt:"floresta"` → `forest(C34)`, and Act 5 `ConsolidateSleep(replayed=6, strengthened=39, pruned=2, mean_deg=1.712)`.
- **`bench-vram --concepts 100000 --epochs 100` (with upgraded multi-timescale `WorkspaceModel`):**
  - `100,010` concepts (`100.67 MiB` VRAM buffers) hydrated in `1.94s`; Q=8 GEMM recall **`1.727 ms` / batch (`4,632.0 queries/s`)**; 100-epoch live loop **`mean = 2.342 ms` | `p95 = 2.530 ms`** (under the `< 5.0 ms` threshold); **`4` sleep cycles** (`110,227` synapses, `mean_deg = 2.204`, `max_deg = 48`).

### Milestone 2 VRAM Scale & Sleep Benchmark (`bench-vram --concepts 100000 --epochs 100`)
- **VRAM Footprint & Hydration:** `100,010` hydrated WordNet concepts synced into **`100.67 MiB`** tensor buffers on Radeon 8060S VRAM in **`1.88s`**; Q=8 recall `1.987 ms` (`4,026.2 queries/s`); live loop `mean = 2.014 ms` (`p95 = 1.671 ms`); `4` sleep cycles (`122,715 -> 110,241` synapses, `max_deg 671 -> 48`).

### Milestone 1 Multimodal Grounding Metrics (`train-grounding --epochs 12 --concepts 4000`)
- **Corpus Extracted:** `117,659` WordNet 3.0 synsets, `147,306` unique lemmas; `50,000` train + `10,000` unseen test CIFAR-100 images; **100/100** CIFAR-WordNet class alignment; **4,000** curated subgraph concepts & **8,818** relation edges.
- **Training Loss (12 epochs on GPU, ~29s/epoch):** total loss `4.8530 -> 2.2650` (`vis: 4.6406 -> 2.2575`, `def: 0.4249 -> 0.0151`).
- **Held-Out Evaluation (10,000 unseen `test.bin` images, 100-way classification; random = 1.0% / 5.0%):**
  - Image → WordNet Concept: **Top-1 = `39.26%` | Top-5 = `70.90%`**
  - Masked-Headword Raw Gloss (no lemma, `POS=Unknown`, `Cat=Unknown`, 100 visual concepts): **Top-1 = `100.00%`**
  - Masked-Headword Raw Gloss (all 4,000 concepts): **Top-1 = `99.00%` | Top-5 = `100.00%`**

---

## 5. Known Quirks, Limitations & Open Technical Debt

| Area | Observed Issue / Limitation | Planned Milestone |
|---|---|---|
| **Canonical Display Lemma Ordering (Retired)** | Addressed in Milestone 13: [`hydrate_grounded_memory`](../crates/noema-grounding/src/hydrate.rs) now records explicit `canonical_labels` in [`AssociativeMemory`](../crates/noema-memory/src/lib.rs) (`label_for` yields `"walk"`, `"open"`, `"direction"`) and caps secondary WordNet synonyms (`<= 0.78`) below primary headwords (`0.86–0.96`). | **Milestone 13 (Done)** |
| **Symmetric `InputPipeline` & Nameless Perceptual Unification (Retired)** | Addressed in Milestone 10: added `ModalityId`, `SensoryFrame`, `PerceptualFrame`/`MultiFrame`, `InputPipeline` implementations (`Text`, `Vision`, `Audio`, `Sensor`/`Motor`), nameless perceptual `ConceptId` induction, and sleep `UnifyConcepts` merging with CBOR v3 & `3.624 ms/epoch` @ 100k VRAM concepts. | **Milestone 10 (Done)** |
| **Endless Background Runtime & Decoupled Output Pipelines (Retired)** | Addressed in Milestone 11: moved `CognitiveEngine` into [`CognitiveRuntime`](../crates/noema-workspace/src/runtime.rs) (`std::thread` + `mpsc`), added [`OutputPipeline`](../crates/noema-workspace/src/output_pipeline.rs) (`LanguageOutputPipeline` w/ rumination silence inhibition, `MotorActuatorOutputPipeline` w/ 3-axis bounded commands, `EegOutputSubscriber`), migrated `noema-inspector`, and verified `2.785 ms/epoch` steady streaming (`bench-vram` `3.871 ms/epoch`). | **Milestone 11 (Done)** |
| **Frozen `32×32` CIFAR-Only Visual Front-End (Retired)** | Addressed in Milestone 12: added [`perceptual.rs`](../crates/noema-workspace/src/perceptual.rs) (`VisionFileOrFramePipeline` HD `.png`/`.jpg`/video, `AudioSpectrogramPipeline` `.wav`/Mel/MFCC, `SensorTelemetryPipeline` time-series/CSV) + [`perceptual_adapter.rs`](../crates/noema-workspace/src/perceptual_adapter.rs) (`ModalAdapterModule` + zero-stall `HostAdapterCache`) + sleep perceptual adapter plasticity (`consolidate_perceptual_adapters`, `100.0%` anchor retention). | **Milestone 12 (Done)** |
| **Template Speech Generator, Missing Q&A & Small Session Lexicon (Retired)** | Addressed in Milestone 13: added neural [`SpeechDecoderModule`](../crates/noema-workspace/src/speech_decoder.rs) + `HostSpeechDecoderCache` (`speech_decoder_256d.bpk`, `100.0%` val intent/slot/style accuracy), `CognitiveAction::AskQuestion`, grounded EN/PT relational & episodic [`qa.rs`](../crates/noema-workspace/src/qa.rs), and CBOR v4 (`f32_le_bytes`) cached `30,071`-concept startup (`0.150s` warm, `1.922s` cold). | **Milestone 13 (Done)** |
| **Open-Loop External Actions (No Embodiment)** | External outputs do not yet feed back to alter subsequent sensory inputs in a closed sensorimotor environment. | **Milestone 14** |
| **Neural Sleep Weight Consolidation & Dynamic RIM Neurogenesis (Retired)** | Addressed across Milestones 7 & 8: `Idle` sleep cycles now consolidate episodic synapses, semantic bridges, emergent syntactic categories (`SyntacticFrameLearner` `4+K`), and dynamic neural [`DynamicRimPool`](../crates/noema-workspace/src/neurogenesis.rs) specialists w/ homeostatic merging/pruning (`< 2.4 ms`/step steady-state). | **Milestone 8 (Done)** |
| **Bilingual Coverage (EN + PT Retired Risk → Future Additional Languages)** | English + Portuguese now share WordNet `ConceptId`s cleanly via self-supervised `SyntacticFrameLearner` (`frame_learner_bilingual.json`); extending to 3rd+ languages can reuse `curriculum_pt.rs`'s zero-duplicate multimodal + masked-frame pipeline. | **Milestone 5 (EN+PT Done)** |
| **Telemetry & Fixed Action Heuristic (Retired)** | Addressed in Milestone 6: replaced by `ActiveInferencePolicy`, `generate_conceptual_response`, interactive `noema chat`, CBOR+JSON live session persistence, and `noema-inspector` (`egui` + `wgpu` live EEG UI). | **Milestone 6 (Done)** |

---

## 6. Living Document Changelog

| Date | Commit | Milestone / Change | Summary |
|---|---|---|---|
| 2026-12-09 | `96e9cb7` | Milestone 0 — Vertical Foundation | Bootstrapped 4-crate pure-Rust workspace (`noema-core`, `noema-memory`, `noema-workspace`, `noema-cli`), language-agnostic `ConceptId`, dual-tier Hebbian+Hopfield memory, gated `LayerNorm` Global Workspace + JEPA on Radeon 8060S Vulkan, 4 cognitive invariant tests, `doctor` and `demo`. |
| 2026-12-09 | `3dac0ad` | Milestone 1 — WordNet 3.0 & `256d` Grounding | Added `noema-ingest` and `noema-grounding`; parsed `117,659` WordNet synsets and CIFAR-100 (`100/100` sense alignment); trained `256d` shared `VisionBackbone` + `DefinitionProjector` (`70.90%` Top-5 unseen images, `99.00%` Top-1 masked gloss on 4k concepts); added `train-grounding` and `grounded-demo`; locked Strix Halo build/memory guardrails. |
| 2026-12-09 | `30315cd` | Architecture Documentation | Created [`docs/ARCHITECTURE.md`](ARCHITECTURE.md) as the living system design & ADR reference, wired maintenance rule #6 into [`AGENTS.md`](../AGENTS.md), linked in [`README.md`](../README.md), and aligned [`ROADMAP.md`](../ROADMAP.md) to the 32 GiB VRAM / `jobs = 4` hardware config. |
| 2026-12-09 | `23386bd` | Milestone 2 — VRAM Associative Memory, Homeostasis & Sleep | Refactored `noema-memory` to flat `[N×dim]` embeddings + row-indexed synapses; added `VramMemoryIndex` (`100,010` concepts in `100.67 MiB` VRAM, `2.014 ms` mean epoch latency, `4,026 queries/s` GEMM recall); implemented multiplicative homeostasis (`max_deg=48`), `Idle`-streak sleep consolidation (`ConsolidateSleep`), POS-hinted verbal sense disambiguation (`"walked"` -> motion verb `walk`), `bench-vram`, and 5-act `grounded-demo` (`18/18` tests passing). |
| 2026-12-09 | `7da8e96` | Milestone 3 — Self-Supervised JEPA World Model (VICReg + BPTT) | Upgraded `WorkspaceModel` with `slot_embed`, multi-timescale `keep_bias` (`-0.4..+2.0`), slow `context_state` readout, and `.bpk` checkpoints; built `world_model.rs` (pre-norm VICReg anti-collapse, inter-slot diversity, `chunk_len=8` Truncated BPTT, 30-epoch persistence probes); wired `context_state`-primed recall into `CognitiveEngine` (`mean = 2.342 ms` @ 100k VRAM concepts); added `train-jepa` (`val_pred 1.018->0.526`, `val_ctx 0.967->0.364`, 30-epoch `kitchen`/`beach` persistence, `21/21` tests passing). |
| 2026-12-09 | `eabf3fa` | Milestone 4 — Competitive Specialists (RIMs) & Multi-Category Zero-Shot Induction | Added `SpecialistKind` + `EpochTelemetry::active_specialists` + expanded morphology (`noema-core`), category prototypes & visual category similarities (`noema-memory`), closed-class POS-safe WordNet hydration (`noema-grounding`), 4 unshared Top-2 GPU `RimSpecialistBank` cells with pure-tensor masking and strict frozen states (`rim.rs`), bidirectional POS disambiguation & 4-category zero-shot induction across `Location`, `PhysicalObject`, `Action`, and `Property` (`specialists.rs`), packed single-readback RIM+Workspace execution (`engine.rs`), and `train-rim` (`100.0%` held-out Top-2 routing, `40/40` 256d WordNet unseen-frame zero-shot induction, `3.471 ms`/epoch @ `100,069` VRAM concepts, `28/28` tests passing). |
| 2026-12-09 | `d64d545` | Milestone 5 — Bilingual Portuguese Acquisition & Self-Supervised `SyntacticFrameLearner` | Added UTF-8 `.to_lowercase()` + Portuguese morphology (`noema-core`, `noema-memory`), `lemmas_for_pos_category`, scale-normalized `induce_concept`, WordNet hypernym spatial category refinement + `MotionVerb`/`"place"` priority (`hydrate.rs`), language-agnostic self-supervised `SyntacticFrameLearner` (`frame_learner.rs`) & language-agnostic `resolve_tokens_bidirectional`, 3-stage `run_portuguese_curriculum` & bilingual transfer evaluation (`curriculum_pt.rs`), and `noema train-pt` (`0` duplicate concepts across `4,072` WordNet nodes, `100%` EN `ConceptId` retention, `98.2%` Stage 2 / `92.7%` post-sleep recall overlap, `36/40` EN `90.0%` & `39/40` PT `97.5%` learned unseen-frame generalization, `EN->PT=true | PT->EN=true`, `3.458 ms`/epoch @ `100,069` VRAM concepts, `33/33` tests, `0` clippy warnings). |
| 2026-12-09 | `0aea3b7` | Milestone 6 — Active Inference Policy, Compositional Speech, Session Persistence & Visual EEG Inspector | Added `PolicyActionKind` + `CognitiveAction::StoreEpisode` + EEG telemetry (`noema-core`), CBOR snapshots + online teaching helpers (`noema-memory`), `ActiveInferencePolicy` + `train-policy` (`97.7%` val accuracy, `policy.rs`), EN/PT compositional `generate_conceptual_response` (`generator.rs`), `save_live_session`/`load_live_session` (`session.rs`), interactive `noema chat` REPL (`noema-cli`), and `crates/noema-inspector` (`eframe`/`egui 0.37` + `wgpu 30` visual EEG + Hebbian graph UI, `--smoke-test` verified); single-readback `CognitiveEngine` runs at `3.666 ms`/epoch @ `100,069` VRAM concepts (`39/39` tests passing, `0` clippy warnings across all 6 crates). |
| 2026-12-09 | `3703f26` | Milestone 7 — Open Ontology, Relational Learning & Emergent Sleep Categories | Added `CategoryId`, `EmergentCategory`, `ConceptNode::{provisional, emergent_category}` & `LearnRelation`/`MaterializeCategory` (`noema-core`), typed `ConceptRelation` + `SavedFrameContext` + dirty-row tracking + `induce_provisional_concept`/`learn_definitional_relation`/`discover_emergent_categories` & CBOR v2/v1 (`noema-memory`), `sync_modified_rows` (`vram_memory.rs`), dynamic `4+K` `SyntacticFrameLearner` (`frame_learner.rs`), EN/PT copular `try_learn_definitional_relation` & provisional fallback (`specialists.rs`), visual Inspector styling/hover tooltip/`is-a` edges (`noema-inspector`), and `/inspect` in `noema chat` (`43/43` tests passing, `0` clippy warnings, `--smoke-test` `2.59 ms`/step w/ `Emergent(direction)`, `3.918 ms`/epoch @ `100,069` VRAM concepts). |
| 2026-12-09 | `6d762d8` | Milestone 8 — Dynamic RIM Neurogenesis & Sleep Homeostasis | Added `SpecialistId`, `SpawnSpecialist`/`PruneSpecialist` & `active_dynamic_specialists` (`noema-core`), exposed base helper methods without breaking `.bpk` layout (`rim.rs`), built [`DynamicRimPool`](../crates/noema-workspace/src/neurogenesis.rs) (`4+K` cells, VRAM-cached `[d_k,k_dyn]`/`[d,k_dyn]` matrices, vectorized zero-readback Top-2 routing w/ strict freeze, wakefulness gap detector, isolated GPU AdamW sleep neurogenesis w/ anti-collision contrast & key repulsion, `redundant_merge` & `underutilized` pruning, JSON+`.bpk` persistence), integrated into [`CognitiveEngine`](../crates/noema-workspace/src/engine.rs), [`session.rs`](../crates/noema-workspace/src/session.rs), [`generator.rs`](../crates/noema-workspace/src/generator.rs), [`noema-inspector`](../crates/noema-inspector/src/main.rs) (`[DYN]` pool UI), and `noema neurogenesis-demo` (`46/46` tests passing, `0` clippy warnings, `Rim1` spawned in `607.5 ms`, `4/4` Top-2 capture, `0` baseline hijack, `2.34 ms`/step steady mean, `3.613 ms`/epoch @ `100,069` VRAM concepts). |
| 2026-12-09 | `2e024aa` | Milestone 9 — Lifelong Sleep Neural Plasticity (Mixed-Replay JEPA & Policy Consolidation) | Added `CognitiveAction::ConsolidateNeuralWeights` (`noema-core`), built [`SleepPlasticityEngine`](../crates/noema-workspace/src/plasticity.rs) (novelty-gated wakefulness trajectory windows, `/good`/`/bad`/`/prefer` & Inspector feedback capture, VICReg BPTT + batched teacher distillation for `WorkspaceModel`, KL-anchored mixed-replay consolidation for `ActiveInferencePolicy`, drift/KL rollback guards), persisted adapted `workspace_jepa.bpk` & `policy.bpk` in [`session.rs`](../crates/noema-workspace/src/session.rs), wired EN/PT speech ([`generator.rs`](../crates/noema-workspace/src/generator.rs)), `noema plasticity-demo`, `noema chat`, and Inspector controls (`49/49` tests passing, `0` clippy warnings, novel surprise `1.452 -> 1.262`, taught `focus_prob` `0.270 -> 0.498`, `88.3%` held-out policy retention, `neurogenesis-demo` `2.42 ms`/step, `bench-vram` `3.605 ms`/epoch @ `100,069` VRAM concepts). |
| 2026-12-09 | `b481d78` | Phase 2 Roadmap & Architecture Alignment (`ADR-017`, Milestones 10–14) | Codified Phase 2 architectural principles & MVP-first zero-retrain discipline in [`ARCHITECTURE.md`](ARCHITECTURE.md), [`ROADMAP.md`](../ROADMAP.md), [`README.md`](../README.md), and [`AGENTS.md`](../AGENTS.md): grammar as training accelerator, symmetric per-modality `InputPipeline`/`OutputPipeline` blueprints, nameless perceptual `ConceptId` induction + sleep concept unification (`M10`, zero-retrain MVP), endless async cognitive clock (`M11`, zero-retrain), HD vision/audio/sensor adapters + perceptual plasticity (`M12`, adapter-only), learned speech decoder + `AskQuestion` + Q&A + cached `30k–100k` lexicon (`M13`, additive downstream), and closed-loop sensorimotor embodiment (`M14`, online adaptation). |
| 2026-12-09 | `872c2b3` | Milestone 10 — Per-Modality Input Pipelines, Nameless Perceptual Concepts & Sleep Unification | Added `ModalityId`, `SensoryFrame`, `ConceptNode::{origin_modality, nameless}`, `PerceptualFrame`/`MultiFrame`, and `InducePerceptualConcept`/`UnifyConcepts` (`noema-core`); added `modality_prototypes`, `merged_into`, `IdentityEvidence`, `match_or_induce_perceptual_concept`, `record_cross_modal_coactivation`, `record_explicit_identity`, `unify_concepts_in_sleep` w/ `O(deg)` synapse + zeroed-row in-place VRAM updates, `O(1)` `is_nameless`/`canonical_id` hot paths, and backwards-compatible CBOR v3 snapshots (`noema-memory`); added `input_pipeline.rs` (`InputPipeline`, `TextInputPipeline`, `VisionInputPipeline`, `AudioInputPipeline`, `SensorInputPipeline`) and wired `PerceptualFrame`/`MultiFrame`, `teach_identity`, `UnifyConcepts` canonicalization, and EN/PT verbalization (`noema-workspace`); added `noema modality-demo`, `/sense`, `/unify`, and Inspector perceptual/identity UI + nameless node badges (`noema-cli`, `noema-inspector`) (`52/52` tests passing, `0` clippy warnings, `modality-demo` converging `C4074 -> C4073 -> C101 'beach'`, `plasticity-demo` `88.3%` val accuracy, `neurogenesis-demo` `2.44 ms`/step, `bench-vram` `3.624 ms`/epoch @ `100,069` VRAM concepts). |
| 2026-12-09 | `573a21c` | Milestone 11 — Endless Real-Time Cognitive Loop & Decoupled Output Pipelines (`ADR-019`) | Added `RuntimeMemoryStats`, `ThoughtState`, `SpeechOutput`, `MotorActionKind`, `MotorCommand`, and `Eeg*Snapshot`/`EegPacket` (`noema-core`); built [`output_pipeline.rs`](../crates/noema-workspace/src/output_pipeline.rs) (`OutputPipeline`, `OutputSubscriber`, `LanguageOutputPipeline` w/ idle rumination inhibition & repeat cooldown, `MotorActuatorOutputPipeline` w/ deterministic `[-1,1]^3` `context_state` projection & `Rest`/`Explore`/`Approach`/`OrientFocus`, `EegInspectorOutputPipeline`/`EegOutputSubscriber`) and [`runtime.rs`](../crates/noema-workspace/src/runtime.rs) (`CognitiveRuntime` + `RuntimeHandle` on dedicated thread w/ `MultiFrame` coalescing, fixed-rate `next_tick_at` pacing, pause/resume & `steady_step_ms` telemetry); added `noema stream-demo` (`noema-cli`) and migrated `noema-inspector` off direct `CognitiveEngine` access onto `CognitiveRuntime` + Play/Pause/Hz controls + live Output Pipelines readout (`55/55` tests passing, `0` clippy warnings, `stream-demo` `steady_step_ms = 2.785 ms` unthrottled w/ `0` rumination leaks & `Rest`/`Explore` JSON, `--smoke-test` `3.66 ms`/step, `bench-vram` `3.871 ms`/epoch @ `100,069` VRAM concepts). |
| 2026-12-09 | `32ff40c` | Milestone 12 — Real Perceptual Encoders & Sleep Modal Adapter Plasticity (`ADR-020`) | Added optional `raw_features` on `SensoryFrame` & `ConsolidatePerceptualAdapter` (`noema-core`), `update_perceptual_embedding` w/ nameless dirty-row VRAM sync & `modality_prototypes_for` (`noema-memory`), real multi-resolution `.png`/`.jpg`/video (`96d`), `.wav`/Mel/MFCC (`64d`), and multi-channel/CSV telemetry (`48d`) pipelines ([`perceptual.rs`](../crates/noema-workspace/src/perceptual.rs)), residual `ModalAdapterModule` + zero-stall `HostAdapterCache` (`perceptual_adapter_<mod>.bpk` persistence, [`perceptual_adapter.rs`](../crates/noema-workspace/src/perceptual_adapter.rs)), sleep `consolidate_perceptual_adapters` w/ contrast + anchor distillation + retention rollback ([`plasticity.rs`](../crates/noema-workspace/src/plasticity.rs)), wired through `engine.rs`/`session.rs`/`generator.rs`/`output_pipeline.rs`/`runtime.rs`, added `noema perceptual-demo` + `/see-file`/`/hear-file`/`/telemetry` (`noema-cli`) and Inspector file/telemetry senders (`noema-inspector`) (`61/61` tests passing, `0` clippy warnings, `perceptual-demo` `4/4` HD `.png`, `3/3` `.wav`, `2/2` telemetry, all 3 GPU sleep adapters converged w/ `100.0%` anchor retention & `0` rollbacks, `loaded_perceptual_adapters=3`, `bench-vram` `3.673 ms/epoch` @ `100,069` concepts). |
| 2026-12-09 | *(milestone 13)* | Milestone 13 — Neural Speech Decoder ("Broca"), Active Curiosity, Q&A & Cached `30k` Lexicon (`ADR-021`) | Added `CognitiveAction::AskQuestion` (`noema-core`), `canonical_labels`, `hypernym_chain`/`incoming_relations_for`, `EpisodicTrace::modalities`, and fast CBOR v4 `f32_le_bytes` persistence (`noema-memory`), fixed headword priority + `load_or_hydrate_cached_memory` @ `DEFAULT_INTERACTIVE_CONCEPTS = 30_000` (`noema-grounding`), built EN/PT grounded relational/episodic Q&A ([`qa.rs`](../crates/noema-workspace/src/qa.rs)) & neural Broca decoder `SpeechDecoderModule`/`HostSpeechDecoderCache` (`speech_decoder_256d.bpk`, [`speech_decoder.rs`](../crates/noema-workspace/src/speech_decoder.rs)), integrated curiosity, Q&A interception, & Broca decoding across `engine.rs`/`generator.rs`/`output_pipeline.rs`/`runtime.rs`/`noema-cli`/`noema-inspector`, added `train-speech` & `speech-demo` (`72/72` tests passing, `0` clippy warnings, `train-speech` `100.0%` val intent/slot/style & `0.972` cos, `30,071`-concept startup `0.150s` warm / `1.922s` cold, CBOR v4 reload `~110 ms`, `bench-vram` `3.581 ms/epoch` @ `100,069` concepts). |
