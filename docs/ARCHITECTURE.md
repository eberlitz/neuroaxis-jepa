# `noema` — Living Architecture & Technical Decisions

> **Status:** Post-Milestone 1 Baseline (`commit 3dac0ad` on `main`, 2026-12-09)  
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

---

## 2. Current System Design (Post-Milestone 1)

### 2.1 Workspace Crate Graph

```text
                       ┌──────────────────┐
                       │    noema-cli     │  doctor | demo | train-grounding | grounded-demo
                       └────┬────────┬────┘
                            │        │
            ┌───────────────▼──┐   ┌─▼──────────────────┐
            │ noema-workspace  │   │  noema-grounding   │  burn 0.22.1 (wgpu Vulkan / flex CPU)
            │ WorkspaceModel   │   │  VisionBackbone    │
            │ JEPA + Engine    │   │  DefProjector      │
            │ Specialists      │   │  InfoNCE + Hydrate │
            └───────┬──────────┘   └──┬──────────┬──────┘
                    │                 │          │
                    └──────┬──────────┘          │
                           ▼                     ▼
                 ┌──────────────────┐   ┌──────────────────┐
                 │   noema-memory   │   │   noema-ingest   │  pure Rust (no burn)
                 │ Hebbian Graph    │   │ WNdb-3.0 Parser  │
                 │ Modern Hopfield  │   │ CIFAR-100 Loader │
                 │ Lexicon + Induce │   │ Streaming Fetch  │
                 └────────┬─────────┘   └────────┬─────────┘
                          │                      │
                          └──────────┬───────────┘
                                     ▼
                           ┌──────────────────┐
                           │    noema-core    │  ConceptId, SensoryInput, CognitiveAction,
                           │                  │  DEFAULT_CONCEPT_DIM=256, math primitives
                           └──────────────────┘
```

| Crate | Path | Neural / GPU | Responsibility |
|---|---|---|---|
| `noema-core` | [`crates/noema-core/src/lib.rs`](../crates/noema-core/src/lib.rs) | No | Domain types (`ConceptId`, `LanguageTag`, `PartOfSpeech`, `SemanticCategory`, `SemanticRelationKind`, `ConceptNode`, `SensoryInput`, `CognitiveAction`, `EpochTelemetry`), English inflection candidates, L2/cosine/hash primitives, `DEFAULT_CONCEPT_DIM = 256`. |
| `noema-memory` | [`crates/noema-memory/src/lib.rs`](../crates/noema-memory/src/lib.rs) | No | Dual-tier `AssociativeMemory`: concept & visual prototype store, multilingual lexicon + reverse index + irregular exception table, symmetric Hebbian synapse graph, bounded Modern Hopfield episodic buffer (`max_episodes = 256`), zero-shot `induce_concept`, and 64d starter `seed_english_lexicon`. |
| `noema-ingest` | [`crates/noema-ingest/src/lib.rs`](../crates/noema-ingest/src/lib.rs) | No | Streaming dataset downloader (`download.rs`), Princeton WordNet 3.0 WNDB parser (`wordnet.rs`), CIFAR-100 binary loader (`cifar100.rs`), and 100/100 coarse-disambiguated CIFAR-to-WordNet alignment. |
| `noema-grounding` | [`crates/noema-grounding/src/lib.rs`](../crates/noema-grounding/src/lib.rs) | Yes (`burn`) | Feature hashing & CIFAR-100 augmentation (`features.rs`), shared `VisionBackbone` + `DefinitionProjector` (`model.rs`), WordNet subgraph BFS (`lexicon.rs`), joint contrastive trainer (`train.rs`), validation & free-text probes (`eval.rs`), `.bpk` checkpointing, and `hydrate_grounded_memory` (`hydrate.rs`). |
| `noema-workspace` | [`crates/noema-workspace/src/lib.rs`](../crates/noema-workspace/src/lib.rs) | Yes (`burn`) | `WorkspaceModel` + JEPA latent trainer (`model.rs`), `SyntacticLocationSpecialist` & `MultimodalLanguageSpecialist` (`specialists.rs`), continuous `CognitiveEngine` loop (`engine.rs`). |
| `noema-cli` | [`crates/noema-cli/src/main.rs`](../crates/noema-cli/src/main.rs) | Yes (`burn`) | Hardware probe (`doctor`), Milestone 0 64d showcase (`demo`), Milestone 1 GPU training (`train-grounding`), and 256d live showcase on WordNet + unseen CIFAR-100 photos (`grounded-demo`). |

---

### 2.2 Continuous Epoch Loop (`CognitiveEngine::step`)

`CognitiveEngine` ([`crates/noema-workspace/src/engine.rs`](../crates/noema-workspace/src/engine.rs)) converts `WorkspaceModel` into strict inference mode (`device.without_autodiff()` + `model.valid()`) so arbitrarily long loops consume constant device memory without retaining computation graphs.

Each tick (`step(&mut self, input: SensoryInput)`) executes a deterministic 6-stage epoch:

1. **Read State & Decay Working Activations:**
   - Reads current `workspace_summary = slots.mean_dim(0)` (`[dim]`) and `prev_pred_vec` (`last_predicted_latent`).
   - Decays short-term `working_activations` multiplicatively (`* 0.72`, pruning entries `< 0.12`).
2. **Modular Specialist Dispatch:**
   - `SensoryInput::Idle`: marks `is_idle = true`; sensory vector is `0` (`[0.0; dim]`), letting working memory decay and internal workspace + Hopfield/Hebbian associations drive thought.
   - `SensoryInput::Utterance { lang, text }`: updates `preferred_lang` and runs `SyntacticLocationSpecialist::analyze` ([`crates/noema-workspace/src/specialists.rs`](../crates/noema-workspace/src/specialists.rs)).
   - `SensoryInput::VisualPrototype { embedding, label_hint }`: L2-normalizes `embedding`, matches top-3 concepts above cosine `0.25` via `match_visual_prototype`, and optionally binds `label_hint` Hebbian-wise (`0.85 * sim`).
   - `SensoryInput::MultimodalEpisode { lang, text, visual_embedding }`: runs `MultimodalLanguageSpecialist::ground` followed by `SyntacticLocationSpecialist::analyze`, blending lexical and visual signals.
3. **Sensory Blending & JEPA Surprise:**
   - Blends L2-normalized active concept embeddings (and visual embedding at weight `1.0` when present) into conceptual vector `z_t` (`sensory_vec`).
   - Computes latent prediction surprise on non-idle stimulus ticks (`epoch > 1`): `prediction_surprise = l2_distance(&prev_pred_vec, &sensory_vec)`.
4. **Dual-Tier Associative Recall (`AssociativeMemory::recall`):**
   - **Hebbian Spreading Activation:** adds `act * w * 1.4` from active neighbors' synaptic weights `synapses[cid]`.
   - **Semantic Cosine Similarity:** scores concepts against `workspace_summary` when cosine similarity `> 0.15` (weight `* 0.65`).
   - Filters out concepts already in the active direct-input set, takes `top_k = 5` recalled associations (`> 0.05`), and blends their embeddings with Modern Hopfield episodic retrieval (`beta = 4.0`, weight `0.45`):
     $$\text{hopfield}(q, E) = \operatorname{normalize}\!\left(\operatorname{softmax}(\beta \, q E^T)\, E\right)$$
     yielding `memory_vec`.
5. **Online Consolidation & Episodic Trace Storage:**
   - When `>= 2` concepts co-activate directly, strengthens symmetric synapses online (`strengthen_hebbian(..., lr = 0.08, decay = 0.01)`):
     $$w'_{ij} = \operatorname{clamp}\!\big((1 - \text{decay}) w_{ij} + \text{lr} \cdot a_i a_j,\; 0,\; 1\big)$$
   - Non-idle non-zero `sensory_vec` snapshots are pushed into the bounded FIFO `episodes` ring buffer (`max_episodes = 256`).
6. **Global Workspace Neural Step (`WorkspaceModel::forward_step`):**
   - Replicates `sensory_t` (`[1, dim]`) and `memory_t` (`[1, dim]`) across `num_slots` (`8` in CLI/config default, `4` in unit test) and concatenates `[slots, sensory_rep, memory_rep]` (`[num_slots, 3 * dim]`).
   - Computes gated convex state transition + `LayerNorm` to guarantee bounded state norm over infinite silent loops:
     $$g_t = \sigma(W_g X_t), \qquad \tilde{h}_t = \tanh(W_c X_t)$$
     $$\text{slots}_{t+1} = \operatorname{LayerNorm}\!\big(g_t \odot \text{slots}_t + (1 - g_t) \odot \tilde{h}_t\big)$$
   - Pools `mean_dim(0)` and predicts the next latent via a 2-layer GELU JEPA head (`Linear(dim, dim) -> GELU -> Linear(dim, dim)`).
   - Emits `EpochTelemetry` ("live EEG") including active/recalled concepts, mean slot L2 norm (`workspace_energy`), `prediction_surprise`, and `CognitiveAction`s (`InternalRuminate`, `FocusAssociation`, `InduceConcept`, `BindLexeme`, `EmitConceptualResponse`).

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
  - `SelectedLexicon::build` reserves indices `0..100` for the 100 visual CIFAR-WordNet synsets, anchors 25 core narrative/spatial lemmas (`beach`, `ocean`, `forest`, `kitchen`, `walk`, `enter`, etc.), and runs BFS over WordNet semantic relations up to `max_concepts` (`4,000` default → yielding `8,818` internal relation edges).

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
  - `hydrate_grounded_memory` encodes all `SelectedLexicon` concepts, computes `32`-sample averaged `VisionBackbone` prototypes per CIFAR class, binds lemmas (and `spaced` underscores plus `"fridge"` alias), wires WordNet relation edges as symmetric Hebbian synapses (`0.72`), registers `WordNetCorpus` exceptions, and seeds 16 English closed-class function words (determiners, pronouns, conjunction, spatial prepositions) omitted by WordNet → yielding **4,016 hydrated concepts** in `AssociativeMemory(256)`.

---

### 2.4 Lexical Resolution & Cross-Lingual Grounding

1. **Resolution Cascade (`AssociativeMemory::resolve_lexeme`):**
   - Exact `(LanguageTag, normalized_surface)` lookup → registered irregular `exceptions` (`geese -> goose`, WNDB `*.exc`) → rule-based `english_lemma_candidates` fallback (`-ies`, `-ied`, `-ed`, `-ing`, `-es`, `-s`, plus 22 common irregular verbs/nouns).
2. **Zero-Shot Location Induction (`SyntacticLocationSpecialist`):**
   - Scans resolved POS tags for spatial syntactic frames preceding an unknown word — e.g., `[MotionVerb | Verb] + [SpatialPreposition] + [Determiner?] + [Unknown]` or `[SpatialPreposition] + [Determiner?] + [Unknown]`.
   - Calls `AssociativeMemory::induce_concept` blending `SemanticCategory::Location` anchor (`0.55`), surface hash basis (`0.35`), and active workspace context (`0.25`), registers the new `ConceptId`, binds `(lang, surface)`, and wires Hebbian synapses to active neighbors and `"place"`.
3. **One-Shot Cross-Lingual Binding (`MultimodalLanguageSpecialist`):**
   - Given `MultimodalEpisode { lang, text, visual_embedding }`, matches `visual_embedding` against stored `visual_prototypes` (`cos >= 0.25`) and binds unknown surface words in `lang` (e.g., `pt:"floresta"`) directly onto the matched visual `ConceptId` without touching weights or English bindings.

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

---

## 4. Verified Baselines & Benchmark History

All measurements below were directly observed after their respective final commits on `AMD Radeon 8060S Graphics (RADV STRIX_HALO | backend=Vulkan | driver=radv Mesa 26.2.7)`.

### Test Suite Baseline (Re-verified at `3dac0ad` on `2026-12-09`)
Command: `systemd-run --user --scope -p MemoryHigh=14G -p MemoryMax=18G -p CPUWeight=50 nice -n 10 cargo test`
- **Result:** **12/12 tests passed, 0 failed, 0 compiler warnings** (`noema-core`: 2, `noema-memory`: 2, `noema-ingest`: 2, `noema-grounding`: 2 in `5.73s`, `noema-workspace`: 4 in `0.08s`).

### Milestone 1 Multimodal Grounding Metrics (`train-grounding --epochs 12 --concepts 4000`)
- **Corpus Extracted:** `117,659` WordNet 3.0 synsets, `147,306` unique lemmas; `50,000` train + `10,000` unseen test CIFAR-100 images; **100/100** CIFAR-WordNet class alignment; **4,000** curated subgraph concepts & **8,818** relation edges.
- **Training Loss (12 epochs on GPU, ~29s/epoch):** total loss `4.8530 -> 2.2650` (`vis: 4.6406 -> 2.2575`, `def: 0.4249 -> 0.0151`).
- **Held-Out Evaluation (10,000 unseen `test.bin` images, 100-way classification; random = 1.0% / 5.0%):**
  - Image → WordNet Concept: **Top-1 = `39.26%` | Top-5 = `70.90%`**
  - Masked-Headword Raw Gloss (no lemma, `POS=Unknown`, `Cat=Unknown`, 100 visual concepts): **Top-1 = `100.00%`**
  - Masked-Headword Raw Gloss (all 4,000 concepts): **Top-1 = `99.00%` | Top-5 = `100.00%`**
- **Qualitative Probes:**
  - Unseen `sea` photo → `[sea(0.68), plain(0.64), cloud(0.63), ...]`
  - Free-form description `"large body of salt water"` → `[sea(0.78), ocean(0.58), estuary(0.58), body_of_water(0.57), stream(0.55)]`

### Milestone 1 Live 256d Cognitive Stream (`grounded-demo`)
- Hydrated **4,016 real WordNet concepts** into `AssociativeMemory(256)` (+ `VisionBackbone` prototypes + relation synapses + 16 closed-class function words).
- **256d JEPA Workspace Warmup:** MSE loss `0.042275 -> 0.008216` on GPU.
- **Act 1:** Unseen `test.bin[4]` (`sea`) → activated `sea(C72:0.87)` and recalled `body_of_water`, `hydrosphere`, `adriatic`, `aegean`, `arabian_sea`, shifting associations to `mediterranean` / `ligurian_sea` across subsequent `Idle` ticks.
- **Acts 2 & 3:** Induced unknown `"valdris"` (`C4017`, `ProperNoun`, `Location`) zero-shot inside real 256d WordNet memory; querying `"valdris"` recalled `position(C124)`.
- **Act 4:** Unseen `test.bin[1]` (`forest`) + `pt:"floresta"` bound `"floresta"` → `C34 (forest)`; after `20` silent `Idle` ticks, text-only `pt:"floresta"` reactivated `C34` and recalled `second_growth`, `tree`, `vegetation`, `bosk`, `grove`.

---

## 5. Known Quirks, Limitations & Open Technical Debt

| Area | Observed Issue / Limitation | Planned Milestone |
|---|---|---|
| **Sense & POS Disambiguation in Utterances** | Observed in `grounded-demo` Acts 2 & 3: `"walked"` in `"the traveler walked toward the forest"` resolved via lemma fallback `"walk"` to WordNet noun `base_on_balls(C129)` instead of motion verb `walk` because `resolve_lexeme` returns the first highest-confidence lemma hit without preferring verbal POS in verb morphological/syntactic slots. | **Milestone 2** |
| **CPU `HashMap` Recall Scaling** | `AssociativeMemory::recall` currently iterates over `HashMap<ConceptId, Vec<f32>>` in CPU RAM; scaling to `100,000+` synsets requires GPU-resident `[N, 256]` embedding matrices and sparse synapse buffers in VRAM. | **Milestone 2** |
| **Synaptic Saturation & Missing Sleep Consolidation** | Synapses strengthen online via Hebbian updates without global homeostatic scaling, pruning, or offline `Idle` replay of high-surprise Hopfield episodes. | **Milestone 2** |
| **JEPA Single-Step MSE Warmup Only** | Current `train_jepa_steps` runs simple unregularized MSE over short 4-word chains; multi-sentence narrative persistence requires VICReg (variance + covariance) anti-collapse and truncated BPTT. | **Milestone 3** |
| **Heuristic Specialists (Non-Neural Competition)** | `SyntacticLocationSpecialist` and `MultimodalLanguageSpecialist` use deterministic rules and sequential dispatch rather than competing Recurrent Independent Mechanisms (RIMs) with Top-$k$ sparse gating covering `PhysicalObject`, `Action`, and `Property`. | **Milestone 4** |
| **Monolingual Dataset Coverage** | Currently only English WordNet + 16 seeded function words; full Portuguese lexical & syntactic curriculum is not yet built. | **Milestone 5** |
| **Telemetry & Fixed Action Heuristic** | `CognitiveEngine` emits fixed bracketed summaries `[c1, c2, ...]` to stdout rather than trained Actor-Critic / Active Inference action selection, compositional speech generation, or a live `egui` EEG UI. | **Milestone 6** |

---

## 6. Living Document Changelog

| Date | Commit | Milestone / Change | Summary |
|---|---|---|---|
| 2026-12-09 | `96e9cb7` | Milestone 0 — Vertical Foundation | Bootstrapped 4-crate pure-Rust workspace (`noema-core`, `noema-memory`, `noema-workspace`, `noema-cli`), language-agnostic `ConceptId`, dual-tier Hebbian+Hopfield memory, gated `LayerNorm` Global Workspace + JEPA on Radeon 8060S Vulkan, 4 cognitive invariant tests, `doctor` and `demo`. |
| 2026-12-09 | `3dac0ad` | Milestone 1 — WordNet 3.0 & `256d` Grounding | Added `noema-ingest` and `noema-grounding`; parsed `117,659` WordNet synsets and CIFAR-100 (`100/100` sense alignment); trained `256d` shared `VisionBackbone` + `DefinitionProjector` (`70.90%` Top-5 unseen images, `99.00%` Top-1 masked gloss on 4k concepts); added `train-grounding` and `grounded-demo`; locked Strix Halo build/memory guardrails. |
| 2026-12-09 | *(docs)* | Architecture Documentation | Created [`docs/ARCHITECTURE.md`](ARCHITECTURE.md) as the living system design & ADR reference, wired maintenance rule #6 into [`AGENTS.md`](../AGENTS.md), linked in [`README.md`](../README.md), and aligned [`ROADMAP.md`](../ROADMAP.md) to the 32 GiB VRAM / `jobs = 4` hardware config. |
