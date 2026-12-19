# `noema`

> *νόημα* — conceptual content held in the stream of consciousness, distinct from the surface words used to express it.

**`noema` is a grounded, online-learning cognitive engine (not a next-token LLM)** — written in pure Rust (`burn` + `wgpu` Vulkan) and evolved from [January 2016 design notes](docs/ORIGIN_2016.md).

> [!NOTE]
> **Scope & Expectations:** `noema` is a personal engineering exploration and living lab — built for fun from a 2016 idea. PRs, issues, and ideas are welcome, with no obligation to maintain an enterprise library, stable public API, or production SLAs.

---

## Core Ideas

- **Language-Agnostic `512d` Concept Hub:** Text, vision, mono/stereo audio, physical time, and 3D physics project onto shared `ConceptId`s (English + Portuguese online, plus unsupervised L3 acquisition).
- **System 1 / System 2 + Sleep Consolidation:** A read-only `50 Hz` System 1 reflex loop (`< 10 µs`) is compiled offline from deliberate System 2 reasoning. During idle sleep, memories replay, explicit System 2 grammar rules distill into neural encoders, and an automated retention gate rolls back any drift.
- **3-Plane Lossy JEPA + Focus + Verbatim Detail:** Compact semantic encoders (`BC-ResNet` audio, Haar-Pyramid ResSE vision, 3-layer `ContextualTextEncoder`) handle abstract prediction while selective Focus planes and detached verbatim detail banks preserve exact names, numbers, and acoustic/visual details.
- **Homeostatic Affect & AGM Belief Revision:** Learning-progress joy and objective pain guide exploration and avoidance (with prolonged pleasure overload flipping to pain to prevent wireheading). Mistaken beliefs revise in place via reconsolidation while entrenched foundational knowledge stays protected.
- **Sparse Quantized Memory & Swappable I/O:** `82k+` concepts fit in `45.8 MiB` quantized VRAM (`~584 B/concept`, scaling to `250k` concepts in `127.8 MiB`). Encoders swap without retraining via closed-form alignment, and a sparse `OutputRouter` drives native speech synthesis, Broca text, electrical actuators, an optional external LLM Talker, or a write-contained inner voice.
- **Optional 3D Physics Embodiment:** An isolated `crates/noema-mujoco` crate (keeping all core crates 100% C/FFI-free) bridges MuJoCo DMControl and a 3D physics-to-language playground directly into JEPA, System 1, and Affect.

---

## Architecture Overview

```text
  Inputs (Text | Vision | Mono+Stereo Audio | Physical Time | Optional 3D MuJoCo)
                                     │
                                     ▼
  ┌────────────────────────────────────────────────────────────────────────────┐
  │  3-Plane Perceptual Encoders + Specialists + Detached Verbatim Detail Bank │
  │  (BC-ResNet Audio · Haar-ResSE Vision · 3-Layer ContextualText · Focus)    │
  └──────────────────────────────────┬─────────────────────────────────────────┘
                                     │ 512d concept latents
                                     ▼
  ┌────────────────────────────────────────────┐    ┌──────────────────────────┐
  │  System 2 — Deliberate Learning & Sleep    │◄──►│  AssociativeMemory       │
  │  • WorkspaceModel JEPA (SIGReg, K=4, dt)   │    │  • Quantized VRAM Index  │
  │  • Affect (Pain/Joy) & AGM Belief Revision │    │  • Hebbian + Typed Graph │
  │  • AMIE+ Schemas, Causal do(), H=3 Planner │    │  • Modern Hopfield Bank  │
  └──────────────────────┬─────────────────────┘    └──────────────────────────┘
                         │ offline S2→S1 compile + NMI takeover
                         ▼
  ┌────────────────────────────────────────────┐
  │  System 1 — 50 Hz Read-Only Reflexes       │
  └──────────────────────┬─────────────────────┘
                         ▼
  Sparse OutputRouter ──► Native Voice | Broca | Electrical/Motor | Optional LLM Talker
                      ──► Guarded Inner Voice | Zero-GPU Web Cockpit | Visual EEG Inspector
```

---

## Evaluation Results

All benchmarks below are **strictly leak-free**: `noema eval` snapshots and rolls back memory between suites via `EngineEvalSnapshot` so online learning never leaks into evaluation, and zero `COCO val2017`, `SugarCrepe`, `WiC`, `ESC-50 Fold 5`, or `SpeechCmd` test/val clips appear in training.

- **Core Cognitive Health:** `Composite 100.0 / 100.0` · `428/428` default workspace tests passing (`23/23` for `noema-mujoco --features mujoco`) · `0` regressions · **`50,173`-epoch autonomous live soak** (`222.75 s`, `3.51 ms` steady step, `109` sleeps, `67` episodic chapters, live `TextVocoder` + `CodeVocoder` + `JEPA-1` + `50 Hz` S1 + zero-GPU `ui` + WAL compaction, `0` rollbacks, `0` NaN/Inf, flat RSS/VRAM, `0.20 s` cold reload) · `JEPA-1` Nervous System `0.36–0.56 ms/tick` (`857K` active Top-2 CPU params, `0` GPU contention, `-100%` post-sleep crosswind NMIs) · `JEPA-2 Core v3` `12.91M` recurrent depth (`16` slots, `+78.8 MiB` VRAM, `dt1 0.950`, `qm 90.4%`, `core_anchor_cos 0.9951`) + **M59 Causal-Geometric Hardening** (`stasis_gate_512d.bpk`: `distractor_leak_r2 0.402 -> 0.291`, `ctrl_clean_clutter_cos 0.988`, `exogenous_retain_r2 0.607 -> 0.883`, `libero_contact_dt1 0.211 -> 0.884`, `wall_hallucinated_progress 1.215 -> 0.002 [-99.85%]`, `raw_wm_stall_rate 100% -> 75%`) + **M60/M60b Active Foveated Vision & Slot Binding** (`vision_bind_512d.bpk`, `SR-RoPE` + `APT` + `FoveaTer`: `bind_swap 52.0% -> 77.8%`, `spatial_rel 51.5% -> 64.9%`, `count 41.2% -> 99.6%`, `384px small_obj 10.0% -> 70.8%` at `15.6×` token reduction, `APT grayscale 0% -> 100%`, `FoveaTer cluttered 8.3% -> 67.5%`, `dyn_fresh 100.0%`, `static_retain 100.0%`, `SugarCrepe 61.22% / 61.66%` full) + **M61 Hierarchical Episodic Compression** (`EpisodicChapter` + CRC32 `cold_episodes.cborlog`: `6,000`-ep evicted Early/Mid/QA/Temporal/Cold-Reload recall **`0% -> 100.0%`**, `5,200`-ep evicted `LongMemEval R@5 0% -> 59.3%` / `KU 80%` / `TR 70%` at `590.5 B` RAM/evicted ep, `0.87 ms` query) + **M62 Theory of Mind, Epistemic Vigilance & Metacognitive `SelfModel`** (`tom-bench`: `42.7% -> 100.0%`, `Type-2 AUROC 0.500 -> 0.872`, `ECE 0.213 -> 0.058`) + **M63 Active Causal Scientist & Utility-Pruned Procedural Skill Library** (`scientist-bench`: `33.3% -> 98.6%`, `causal_disambig 50% -> 95%`, `skill_transfer 0% -> 100%` at **`20.25×` node speedup**, `Minton junk_pruned 100%` / **`12.90×` match speedup**) + **M64 Natural Multimodal Interface & Desktop `60M` `TextVocoder`** (`m64-bench`: **`42.9% -> 73.1% (+30.1 pp)`**, `Desktop60M` `60.07M` / `16,384` BPE / `256` ctx `val_ppl 3.27 -> 2.11` & `EN sem_cos 0.676 -> 0.805` & `vocoder-demo` ALL 5 ACTS PASS, `FastConformer-CTC` `StreamingSpeechEncoder` `8.0% -> 66.6%` / `1-CER 76.4%`, `Matcha-TTS + Vocos` `NeuralVoice` `MCD 37.95 -> 16.93 dB` / `RTF 0.066` w/ Klatt failover, live `--cam` + `MeRoPE` + `WorldCrafter` `PoseQueriedCanvas` `revisit 2.7% -> 100.0%` & `GET /api/camera/frame` `0.0 MiB` VRAM) + **M65/M65b Unsupervised L3 Immersion & Physical Split (`ADR-041`/`042`)** (`l3-immersion-bench 23.1% -> 95.0%`, `4/4 = 100%` surface-table retirement, physical `data/train/` vs `data/eval/` split + data-driven language stack + modular `train-language --lang <TAG>` & pre-quarantine auto online sleep immersion) · `128`-token Plane-1 `ContextualTextEncoder` (`anchor_sent 0.965`, `anchor_vis 0.971`) · Grammar-Masked `CodeVocoder` (`M58b`, `19.50M` / `+64.0 MiB`, **`12/12 (100.0%)` strict Round-1 `pass@1`**) · Live-wired across `daemon`, Unix IPC, `chat`, zero-GPU `ui` (`0.0 MiB` extra VRAM), and `14`-tool `mcp`.
- **3-Tier Comparative Leaderboard** (`Noema` vs. **Same-Budget Top-1**, **Well-Known Non-Top-1**, and **Category Top-1 SOTA**):

| Category | Benchmark | **Noema** | Same-Budget Top-1 | Well-Known (Non-Top-1) | Category Top-1 (SOTA) |
|---|---|---|---|---|---|
| **Vision-Text** | COCO R@10 (`n=1,000` full, unseen) | **11.7%** (`R@1 1.7%`, `R@5 7.4%`) | MobileCLIP-S0 (`78.4%`) | CLIP ViT-B/32 (`66.9%` / `83.6%`) | EVA02-CLIP-bigE-14+ (`~92%+`) |
| **Env. Audio** | ESC-50 Top-1 (eval / full Fold-5) | **56.0% / 64.5%** | EfficientAT mn05/10 (`~92.0%`) | PANNs CNN14 (`83.3–93.0%`); AST (`95.6%`) | BEATs Iter3+ (`98.1%`) |
| **Spoken Cmd** | SpeechCmd v2 (eval / full test) | **91.1% / 93.1%** | BC-ResNet-1 (`96.9%`) | MatchboxNet (`97.6%`); AST (`98.1%`) | BC-ResNet-8 (`98.7%`) |
| **V-L Compos.** | SugarCrepe (`n=1,424` unseen) | **61.2%** | OpenCLIP ViT-B/32 (`81.4%`) | CLIP ViT-B/32 (`~73.0%`) | EVA02-CLIP-bigE-14+ (`86%+`) |
| **Lexical Sim** | SimLex-999 EN / PT $\rho$ | **0.512 / 0.488** | Attract-Repel (`0.710–0.730`) | Word2Vec (`0.410`); GloVe (`0.410`) | Lexicon-Hybrid (`0.760`) |
| **Context WSD** | WiC dev (`n=638`) | **55.5%** (`pred_T 39.0%`) | DeBERTa-v3-xsmall (`~68.0%`) | BERT-base (`65.5%`) | T5-11B / DeBERTa-1.5B (`~77%`) |
| **Episodic QA** | FAIR bAbI All-20 (`n=20,000` full) | **99.67%** (`17/20` at `100%`, Core-4 `100%`, `live 95%`) | MemN2N (`92.5%`) | DNC (`87.2%`); EntNet (`90.3%`) | WMN / RRN (`99.7%` / `99.5%`) |
| **Belief Rev.** | Ripple-Revision (edit/rip/loc/prot) | **100% / 100% / 100% / 100%** | MEMIT GPT-2 XL (`39.1%`) | ROME (`37.7%` / `26.5%`) | ICE (`74%+`) |
| **Continual** | Seq-Domain Retention / BWT | **100% (BWT +0.0%)** | ER-ACE / CLS-ER (`~60–72%`) | Online SGD (`~15%`); EWC (`~25–35%`) | DualPrompt (`86%+`) |
| **Rel. Schema** | Unseen 2-hop / 3-hop / `do()` | **100% / 100% / 100%** | Edge-Transf / GNN (`~78–85%`) | BERT-base (`~45–62%`) | Neuro-Sym CTP / GPT-4 (`~95%+`) |
| **3D Physics** | DMControl Suite H (`point_mass`/`reacher`/`cartpole`/`walker` @ `500k`) | **914.6 / 1000** (`point_mass 893.7`, `reacher 948.0`, `cartpole 837.8`, `walker 978.9`) | TD-MPC2 / LeWorldModel | DreamerV3 (`walker 881.0` @ 500k) | TD-MPC2 (`walker 978.7` @ 500k) |
| **Frontier MCQ** | PIQA / CSQA / WinoG / ARC-E / ARC-C / MMLU-Pro (`--full`, `n=19,906`) | **55.4% / 26.9% / 51.4% / 41.2% / 19.2% / 10.7%** (`Macro 34.2%`) | Qwen2.5-0.5B (`71.1 / 54.9 / 56.8 / 67.8%`; MMLU-Pro `~15%`) | SmolLM2-135M (`68.1 / 20.4 / 39.3 / 58.4%`) | GPT-4o / Gemini (`~88–95%`) |
| **Long-Term** | LongMemEval (`n=500` full) | **R@5 81.7%** (`KU 76%`, `TR 79%`, `ABS 57%`) | Llama-3.1-8B (`R@5 52.4%`) | ChatGPT-4o (`57.7%`) | GPT-4o+FactMem (`R@5 70.6%`) |
| **Robotics** | Held-Out `LIBERO` + `lerobot_tactile` (`36` eval eps) | **`dt1 0.950 (best 0.954)` / `qm 90.4%` / `vid_ord 89.8%` / `tac 0.995`** (`Core v3`) | `core_anchor_cos = 0.9995` | `12.9M` Core v3 + `3.3 MiB` V-JEPA + `292 KiB` tactile | OpenVLA / $\pi_0$ |
| **Theory of Mind** | `tom-bench` (`ToMi`/`Ullman`/`ExploreToM`/Vigilance/`BToM`/`SelfModel`) | **100.0%** (`AUROC 0.872`, `ECE 0.058`) | SymbolicToM / SimToM (LLM-backed) | Frontier LLMs on ExploreToM (`5–9%`, `R-122`) | Human / DEL-Oracle (`100%`) |
| **Active Science** | `scientist-bench` (Causal EIG / Skill Transfer / Minton Pruning) | **98.6%** (`disambig 95%`, `20.25×` node / `12.90×` match speedup) | ABCI / DreamCoder (`R-125`, `R-046`) | Observational-only (`50%`) | Exact SCM Oracle (`100%`) |
| **Natural I/O** | `m64-bench` (`TextVocoder 60M` / `FastConformer-CTC` / `Matcha+Vocos` / `--cam`) | **73.1%** (`ppl 2.11`, `1-CER 76.4%`, `MCD 16.93 dB`, `revisit 100%`) | BD3-LM / FastConformer / Matcha-TTS + Vocos | Pre-M64 Baseline (`42.9%`: `19.5M`, Klatt `37.95 dB`) | AR LLM + Whisper + Cloud TTS |
| **L3 Immersion** | `l3-immersion-bench` (Unsupervised `ES`+`DE` Wiki+Audio+Vision & `4/4` Retire) | **95.0%** (`BLI 90%`, `MDL 95%`, **`Comp 100%`**, **`Q&A 100%`**, `DS 85%`, `EN/PT 100%`) | VecMap + Morfessor + FCG/Riedel (`R-142`–`R-150`) | Zero-Rule Baseline (`23.1%`) | Supervised Multilingual LLM |

**Footprint & Honest Ceiling:** Total neural encoder footprint is **`54.3 MiB`** (`11.3 MiB` audio + `10.1 MiB` vision + `32.9 MiB` text), and `82,209` concepts occupy **`45.87 MiB`** quantized VRAM (`127.84 MiB` at `250k` concepts, `5.95 ms` mean step). Remaining perceptual gaps vs. Same-Budget Top-1 reflect compact pre-training scale (`29k` Flickr30k, `1.6k` ESC-50, `60k` SimpleWiki vs. 13M DataCompDR / 2M AudioSet / 160 GB text) rather than architecture. A Stage-1-only vision run on `73k` Flickr30k + CC3M + Visual Genome pairs did **not** improve COCO/SugarCrepe (confounded, see [`docs/JOURNAL.md`](docs/JOURNAL.md) `D-061`), so those corpora are opt-in.

> The three extra `noema-mujoco` tasks (`cheetah-run`, `hopper-hop`, `quadruped-walk`) use simplified approximate scenes; their returns (`86.3` / `149.3` / `267.2` at `20k` steps) are **not** comparable to published DMControl scores.

---

## Workspace Crates

| Crate | Role |
|---|---|
| `crates/noema-core` | Language-agnostic `ConceptId`, modalities, telemetry, tokenization, and math primitives. |
| `crates/noema-memory` | Dual-tier associative memory: Hebbian + typed relation graph, Modern Hopfield bank, AGM belief revision, quarantine, and CRC32 WAL/CBOR persistence. |
| `crates/noema-ingest` | Streaming readers for WordNet 3.0, OpenWordNet-PT, ConceptNet 5, CIFAR-100, Wiki/TinyStories, COCO/Flickr30k, and ESC-50/SpeechCmd. |
| `crates/noema-grounding` | `512d` contrastive grounding (`DefinitionProjector`, `VisionBackbone`) and 3-layer Plane-1 `ContextualTextEncoder`. |
| `crates/noema-workspace` | Core `CognitiveEngine`, `WorkspaceModel` JEPA, quantized VRAM index, `BC-ResNet` audio & Haar-ResSE vision encoders, System 1/2, Affect, AMIE+ reasoning, `OutputRouter`, native voice synth, `NoemaDaemon`, Unix IPC, MCP proxy, zero-GPU Web Cockpit, and `eval`. |
| `crates/noema-cli` | CLI for training, evaluation (`eval`), interactive `chat`, `daemon`, web cockpit (`ui`), MCP proxy, and demos. |
| `crates/noema-inspector` | Live `egui` + `wgpu` visual EEG, Hebbian graph, embodied arena, and curriculum inspector (`--attach` or standalone). |
| `crates/noema-mujoco` | Optional FFI-isolated MuJoCo 3D physics embodiment, DMControl benchmark, and 3D physics-to-language playground (`--features mujoco`). |

---

## Quickstart

Runs on **Vulkan** via `burn` + `wgpu` (no CUDA or ROCm required). Developed on AMD Strix Halo (Radeon 8060S); on Linux, wrapping builds in `systemd-run` keeps desktop memory bounded. **Platform:** Linux + Vulkan is the only tested configuration; macOS and Windows are untested.

> **No data or weights are shipped.** `data/` (datasets, `.bpk` checkpoints, sessions) is git-ignored. `eval`, `chat`, `daemon` and `ui` need trained checkpoints and a session under `data/` — see [Bootstrapping from scratch](#bootstrapping-from-scratch).

```bash
# Optional helper for memory-capped Cargo builds/runs on Linux
alias scargo='systemd-run --user --scope -p MemoryHigh=14G -p MemoryMax=18G -p CPUWeight=50 nice -n 10 cargo'

# 1. Verify tests & GPU compute
scargo test --workspace -- --test-threads=1
scargo run --release -p noema-cli -- doctor

# 2. Download held-out eval data & run the leak-free comparative scorecard
bash scripts/download_eval_data.sh
scargo run --release -p noema-cli -- eval --session data/sessions/live

# 3. Interactive chat, daemon, zero-GPU web cockpit, or grouped CLI (`train` / `bench` / `memory` / `demo`)
scargo run --release -p noema-cli -- --help
scargo run --release -p noema-cli -- chat
scargo run --release -p noema-cli -- daemon --curriculum --session data/sessions/live --socket data/sessions/live/noema.sock
scargo run --release -p noema-cli -- ui --socket data/sessions/live/noema.sock --bind 127.0.0.1:7878
# (the `ui` endpoint also serves OpenAI-compatible POST /v1/chat/completions and POST /v1/embeddings)

# 4. Visual EEG Inspector (standalone or attached to daemon)
scargo run --release -p noema-inspector -- --attach data/sessions/live/noema.sock

# 5. Optional 3D MuJoCo Physics-to-Language Playground
bash scripts/download_mujoco.sh
MUJOCO_DYNAMIC_LINK_DIR=$PWD/data/cache/mujoco/mujoco-3.17.0/lib \
LD_LIBRARY_PATH=$PWD/data/cache/mujoco/mujoco-3.17.0/lib \
  scargo run --release -p noema-mujoco --features mujoco -- playground-demo
```

---

## Bootstrapping from scratch

The repository contains code only. To reproduce the results:

1. `bash scripts/download_train_data.sh` and `bash scripts/download_eval_data.sh` (datasets are fetched from their upstream sources into `data/train/` and `data/eval/`; optional large extras such as Visual Genome `~15 GiB` and CC3M `~4.6 GiB` are only needed for the opt-in `--max-vg` / `--max-cc3m` flags of `train encoders`). `bash scripts/download_mujoco.sh` is only needed for the optional `noema-mujoco` crate.
2. Train the `512d` checkpoints with `noema-cli train <target>` — `grounding` first (the `encoders` target requires it), then the remaining targets listed by `noema-cli train --help`; the checkpoint inventory is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) §2.6. A full bootstrap takes many GPU-hours.
3. Run `noema-cli eval --session data/sessions/live` (add `--full` for complete splits).

`train encoders` copies any checkpoint it overwrites into `data/checkpoints_prev/`.

---

## Data & third-party licenses

No dataset is redistributed; everything is downloaded from upstream. Known terms: ConceptNet 5 (CC BY-SA 4.0), ESC-50 (CC BY-NC 3.0), Google Speech Commands (CC BY 4.0), Visual Genome (CC BY 4.0), MuJoCo (Apache-2.0), Flickr30k (non-commercial research terms). For every other corpus or benchmark used (WordNet, OpenWordNet-PT, SimpleWiki, TinyStories, CIFAR-100, COCO, CC3M, SciQ, OpenBookQA, PIQA, CommonsenseQA, WinoGrande, ARC, MMLU-Pro, LongMemEval, SugarCrepe, WiC, SimLex, bAbI) see the upstream terms. Model weights trained on non-commercial data inherit those restrictions.

---

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option. Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this work shall be dual licensed as above, without any additional terms or conditions.

---

## Further Reading

- [docs/ORIGIN_2016.md](docs/ORIGIN_2016.md) — Original January 2016 design notes.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Living Phase 13 (`M65b`) technical architecture, checkpoint inventory, and ADR index.
- [docs/JOURNAL.md](docs/JOURNAL.md) — Active Phase 12+ lab notebook (`D-056`–`D-061`; Phases 0–11 archived in [docs/archive/JOURNAL_PHASES_0_11.md](docs/archive/JOURNAL_PHASES_0_11.md)).
- [docs/REFERENCES.md](docs/REFERENCES.md) — Verified paper reference registry (`R-001`–`R-150`, including counterpoints).
- [ROADMAP.md](ROADMAP.md) — Active Phase 12–13 milestones (`M62`–`M66`; Phases 0–11 archived in [docs/archive/ROADMAP_PHASES_0_11.md](docs/archive/ROADMAP_PHASES_0_11.md)).
