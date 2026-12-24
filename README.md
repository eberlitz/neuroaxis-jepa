# `neuroaxis-jepa`

> A grounded, online-learning cognitive engine uniting fast System 1 reflexes, deliberate System 2 reasoning, and multimodal memory along one continuous axis.

**`neuroaxis-jepa` is a small, local cognitive engine that keeps learning while it runs.** It is written in pure Rust (`burn` + `wgpu`/Vulkan), it is **not** a next-token LLM, and it grew out of ideas first sketched in 2015.

- **What it is:** a brain-inspired loop made of perception encoders, a shared 512-dimensional concept space, associative memory, a fast reflex system and a slower reasoning system. It learns online and consolidates what it learned during "sleep".
- **What it is not:** a chatbot wrapped around a large pretrained language model, or a production library.
- **Status:** research prototype. Linux + Vulkan is tested; macOS Apple Silicon (Metal) portability shims are wired (untested). No weights or data are shipped.

> [!NOTE]
> **Scope and expectations:** `neuroaxis-jepa` is a personal engineering exploration and a living lab, evolved from ideas first sketched in 2015 and built for fun. Pull requests, issues and ideas are welcome. There is no commitment to maintain an enterprise library, a stable public API or production SLAs.

## Contents

- [Project Goal](#project-goal)
- [How it works](#how-it-works)
- [Results](#results)
- [Roadmap at a glance](#roadmap-at-a-glance)
- [Quickstart](#quickstart)
- [Bootstrapping from scratch](#bootstrapping-from-scratch)
- [Repository layout](#repository-layout)
- [Data and third-party licenses](#data-and-third-party-licenses)
- [License](#license)
- [Further reading](#further-reading)

---

## Project Goal

The goal of `neuroaxis-jepa` is to **make capable AI local and efficient for everyone**. That means building something *intelligent* rather than *super-intelligent*: a cognitive engine inspired by how biological minds work, able to run continuously on ordinary hardware (desktops, laptops, phones and robots) without cloud subscriptions or datacenter GPUs.

Large autoregressive models (LLMs) are excellent at memorizing and interpolating complex patterns, but they use a lot of energy and are frozen at inference time. `neuroaxis-jepa` explores a different trade-off. It gives up brute-force verbatim memorization in exchange for **lightweight cognition that learns online**, centered on grounded concepts, memory and real-time action.

### Guiding principles

- **LLM-free core, modular I/O:** Dedicated encoders (text, vision, audio, time, and tactile or electrical signals) project everything into one shared, language-independent 512-dimensional concept hub. On the output side, the hub feeds decoupled decoders for text and code, voice, motor or electrical actuators and, later, visual imagination.
- **Two systems (System 1 and System 2):** A fast, read-only 50 Hz "nervous system" (**System 1 / JEPA-1**) handles routine perception and reflexes. When prediction *surprise* grows beyond what it can resolve, control escalates to **System 2 (JEPA-2)**. System 2 does deliberate reasoning, revises beliefs online and consolidates memory during sleep.
- **Intrinsic motivation and continual learning:** Built-in homeostatic signals (satisfaction from learning progress, and objective pain) guide exploration and risk avoidance. New experiences and languages are absorbed online and consolidated during idle sleep, with no retraining from scratch.
- **Optional collaboration with external LLMs:** The core never needs an LLM. It can optionally act as a smart *harness* around external models (local or via API), delegating only when needed to save tokens and improve reliability. This is the optional "LLM Talker" decoder.

### Deployment modes

| Mode | What runs where | Typical target | Status |
|---|---|---|---|
| **Reactive (System 1 only)** | Only the fast reflex loop, with a minimal footprint | Simple autonomous agents (rabbit- or mouse-level reflexes) | Planned |
| **Full local (System 1 + 2)** | Both loops on the same machine | Desktop or laptop | Available (`daemon`) |
| **Split / embedded** | System 1 on the robot or phone, System 2 on a local PC over a bus | Robots, phones | Planned |

### Long-term vision

Beyond a single local agent, this lab investigates whether many lightweight agents could eventually share filtered discoveries with a central coordinator for **distributed online learning**.

---

## How it works

1. **Encode:** text, vision, mono/stereo audio, physical time and (optionally) 3D physics are turned into `512d` concept latents by small, swappable encoders.
2. **Deliberate and remember:** System 2 learns with a JEPA world model, tracks affect (pain/joy), revises beliefs and reasons causally. It reads and writes an associative memory.
3. **Compile to reflexes:** reasoning that proves useful is compiled offline into read-only System 1 skills. System 1 runs at `50 Hz` and hands control back to System 2 (an NMI) on pain, overload, surprise or safety triggers.
4. **Sleep:** while idle, memories replay and consolidate, and a retention gate rolls back any drift.
5. **Act and speak:** a sparse `OutputRouter` sends results to voice, text, motors or actuators, an optional external LLM, or an inner voice.

```text
  Inputs (Text | Live Cam/Vision | FastConformer-CTC Speech & Audio | Time | Optional 3D MuJoCo)
                                     │
                                     ▼
  ┌────────────────────────────────────────────────────────────────────────────┐
  │  3-Plane Sensory Encoders + Specialists + Detached Verbatim Detail Bank │
  │  • Plane 1: Semantic → 512d (BC-ResNet · Haar-ResSE · ContextualText)     │
  │  • Plane 2: Active Focus (Foveated/Canvas · Beamforming · Span Focus)     │
  │  • Plane 3: Detached Detail (names, numbers, timbre outside JEPA graph)   │
  └──────────────────────────────────┬─────────────────────────────────────────┘
                                     │ 512d concept latents
                                     ▼
  ┌────────────────────────────────────────────┐    ┌──────────────────────────┐
  │  System 2 — Deliberate Learning & Sleep    │◄──►│  AssociativeMemory       │
  │  • WorkspaceModel JEPA (SIGReg, K=4, dt)   │    │  • Quantized VRAM Index  │
  │  • Affect (Pain/Joy) & AGM Belief Revision │    │  • Hebbian + Typed Graph │
  │  • ToM/SelfModel, AMIE+, do(), Scientist   │    │  • Chapters + Cold Log   │
  └──────────────────────┬─────────────────────┘    └──────────────────────────┘
                         │ offline S2→S1 compile + NMI takeover
                         ▼
  ┌────────────────────────────────────────────┐
  │  System 1 — 50 Hz Read-Only Reflexes       │
  └──────────────────────┬─────────────────────┘
                         ▼
  Sparse OutputRouter ──► BD3-LM Text/Code Vocoders | Matcha-TTS+Vocos NeuralVoice
                      ──► Electrical/Motor | Optional LLM Talker | Guarded Inner Voice
                      ──► Zero-GPU Web Cockpit | Visual EEG Inspector
```

### Key mechanisms

- **Language-agnostic `512d` concept hub:** Text, vision, mono/stereo audio, physical time and 3D physics project onto shared `ConceptId`s. English and Portuguese are learned online, plus unsupervised L3 language acquisition (`M65`/`M65b`).
- **3-plane sensory perception (rich modalities):** Vision, audio and text split processing across three planes (lightweight signals like physical `time` and `tactile` only need Plane 1):
  - **Plane 1 — Lossy semantic encoder:** compresses input into the shared `512d` hub (`Haar-ResSE` vision, `BC-ResNet` audio, 3-layer `ContextualTextEncoder`).
  - **Plane 2 — Active focus / attention:** selective high-resolution inspection (`M60` foveated glimpses + `MotionGatedCanvas` for vision, beamforming `audio_focus` for audio, span `text_focus` for text, triggered by real `JEPA-2` dispersion; an opt-in token-level zoom, `M118`, missed its gate and is off by default).
  - **Plane 3 — Detached verbatim detail:** keeps exact names, numbers and acoustic timbre outside JEPA's autodiff graph so the world model stays compact and abstract without losing exact facts.
- **Native non-AR output decoders (`M57`/`M58`/`M64`):** `BD3-LM` `TextVocoder` and grammar-masked `CodeVocoder` generate text and code without next-token autoregression, while `FastConformer-CTC` streaming speech and `Matcha-TTS + Vocos` `NeuralVoice` handle live voice I/O.
- **Sleep consolidation & hierarchical memory (`M61`):** The read-only `50 Hz` System 1 reflex loop (`< 10 µs`) is compiled offline from deliberate System 2 reasoning. During idle sleep, memories replay, explicit System 2 grammar rules distill into neural encoders, evicted episodes compress into durable `EpisodicChapter` nodes backed by a CRC32 cold archive, and an automated retention gate rolls back any drift.
- **Homeostatic affect, Theory of Mind & Scientist Mode (`M62`/`M63`):** Learning-progress joy and objective pain guide exploration and avoidance, with overload flipping to pain to prevent wireheading. Mistaken beliefs are revised in place via AGM reconsolidation, `ToM`/`SelfModel` track per-source trust and calibration, and Scientist Mode runs active causal experiments compiled into procedural skills.
- **Sparse quantized memory and swappable I/O:** `82k+` concepts fit in `45.8 MiB` of quantized VRAM (`~584 B/concept`, scaling to `250k` concepts in `127.8 MiB`). Encoders swap without retraining via closed-form alignment.
- **Optional 3D physics embodiment:** An isolated `crates/neuroaxis-mujoco` crate (keeping all core crates 100% C/FFI-free) bridges MuJoCo DMControl and a 3D physics-to-language playground directly into JEPA, System 1, and Affect.

---

## Results

All benchmarks below are **strictly leak-free**: `neuroaxis eval` snapshots and rolls back memory between suites via `EngineEvalSnapshot`, so online learning never leaks into evaluation. Zero `COCO val2017`, `SugarCrepe`, `WiC`, `ESC-50 Fold 5`, or `SpeechCmd` test/val clips appear in training.

### Highlights

- **Health:** `Composite 100.0 / 100.0`, `590+` workspace tests passing (`cargo nextest run --offline --workspace`; `23/23` for `neuroaxis-mujoco --features mujoco`), `0` regressions.
- **Stability:** `50,173`-epoch autonomous live soak with `0` rollbacks, `0` NaN/Inf, flat RSS/VRAM and a `0.20 s` cold reload.
- **Episodic QA:** FAIR bAbI All-20 `99.67%`.
- **Long-term memory:** LongMemEval `R@5 81.7%` (`n=500` full).
- **3D control:** DMControl suite `914.6 / 1000`.
- **Belief revision:** Ripple-Revision `100% / 100% / 100% / 100%`.
- **Continual learning:** sequential-domain retention `100%` (`BWT +0.0%`).

### Comparative leaderboard

Each row compares `neuroaxis-jepa` against three reference points: the **same-budget top-1** (best model of similar size), a **well-known non-top-1** model, and the **category top-1 SOTA**.

Perception benchmarks (COCO, ESC-50, SugarCrepe, frontier MCQ) are well below the compact baselines. The memory, reasoning and belief-revision suites are where `neuroaxis-jepa` is strong.

| Category | Benchmark | **neuroaxis-jepa** | Same-Budget Top-1 | Well-Known (Non-Top-1) | Category Top-1 (SOTA) |
|---|---|---|---|---|---|
| **Vision-Text** | COCO R@10 (eval `n=100` / `n=1,000` full, unseen) | eval `n=100`: **60.0%** (`R@1 12.0%`, `R@5 42.0%`; prev `52.0%` `n=100`; `11.7%` legacy `n=1,000`) | MobileCLIP-S0 (`78.4%`) | CLIP ViT-B/32 (`66.9%` / `83.6%`) | EVA02-CLIP-bigE-14+ (`~92%+`) |
| **Env. Audio** | ESC-50 Top-1 (eval / full Fold-5) | **68.0% / 66.5%** | EfficientAT mn05/10 (`~92.0%`) | PANNs CNN14 (`83.3–93.0%`); AST (`95.6%`) | BEATs Iter3+ (`98.1%`) |
| **Spoken Cmd** | SpeechCmd v2 (eval / full test) | **91.1% / 93.1%** | BC-ResNet-1 (`96.9%`) | MatchboxNet (`97.6%`); AST (`98.1%`) | BC-ResNet-8 (`98.7%`) |
| **V-L Compos.** | SugarCrepe (eval `n=740` / `n=1,424` full, unseen) | **61.8%** (`61.76%` `P0-B` `M120`+`vision_bind`; prev `61.2%` full) | OpenCLIP ViT-B/32 (`81.4%`) | CLIP ViT-B/32 (`~73.0%`) | EVA02-CLIP-bigE-14+ (`86%+`) |
| **Lexical Sim** | SimLex-999 EN / PT $\rho$ | **0.512 / 0.488** | Attract-Repel (`0.710–0.730`) | Word2Vec (`0.410`); GloVe (`0.410`) | Lexicon-Hybrid (`0.760`) |
| **Context WSD** | WiC dev (`n=638`) | **57.2%** (`57.21%`, `pred_T 38.9%`) | DeBERTa-v3-xsmall (`~68.0%`) | BERT-base (`65.5%`) | T5-11B / DeBERTa-1.5B (`~77%`) |
| **Episodic QA** | FAIR bAbI All-20 (`n=20,000` full) | **99.67%** (`17/20` at `100%`, Core-4 `100%`, `live 95%`) | MemN2N (`92.5%`) | DNC (`87.2%`); EntNet (`90.3%`) | WMN / RRN (`99.7%` / `99.5%`) |
| **Belief Rev.** | Ripple-Revision (edit/rip/loc/prot) | **100% / 100% / 100% / 100%** | MEMIT GPT-2 XL (`39.1%`) | ROME (`37.7%` / `26.5%`) | ICE (`74%+`) |
| **Continual** | Seq-Domain Retention / BWT | **100% (BWT +0.0%)** | ER-ACE / CLS-ER (`~60–72%`) | Online SGD (`~15%`); EWC (`~25–35%`) | DualPrompt (`86%+`) |
| **Rel. Schema** | Unseen 2-hop / 3-hop / `do()` | **100% / 100% / 100%** | Edge-Transf / GNN (`~78–85%`) | BERT-base (`~45–62%`) | Neuro-Sym CTP / GPT-4 (`~95%+`) |
| **3D Physics** | DMControl Suite H (`point_mass`/`reacher`/`cartpole`/`walker` @ `500k`) | **914.6 / 1000** (`point_mass 893.7`, `reacher 948.0`, `cartpole 837.8`, `walker 978.9`) | TD-MPC2 / LeWorldModel | DreamerV3 (`walker 881.0` @ 500k) | TD-MPC2 (`walker 978.7` @ 500k) |
| **Frontier MCQ** | PIQA / CSQA / WinoG / ARC-E / ARC-C / MMLU-Pro (`--full`, `n=19,906`) | **55.4% / 26.9% / 51.4% / 41.2% / 19.2% / 10.7%** (`Macro 34.2%`) | Qwen2.5-0.5B (`71.1 / 54.9 / 56.8 / 67.8%`; MMLU-Pro `~15%`) | SmolLM2-135M (`68.1 / 20.4 / 39.3 / 58.4%`) | GPT-4o / Gemini (`~88–95%`) |
| **Long-Term** | LongMemEval (`n=500` full) | **R@5 81.7%** (`Ans@5 81.3%`, `KU 76%`, `TR 78%`, `ABS 60%`) | Llama-3.1-8B (`R@5 52.4%`) | ChatGPT-4o (`57.7%`) | GPT-4o+FactMem (`R@5 70.6%`) |
| **Long-Term** | LoCoMo (`n=1,536` non-adv full, LLM-free `R@k`*) | **R@5 56.7%** (`R@1 34.6%`, `R@10 64.3%`, `Full@5 46.2%`) | Turn-level BM25/dense (eval-only) | — | ACL 2024 QA (LLM-judge only; not comparable) |
| **Robotics** | Held-Out `LIBERO` + `lerobot_tactile` (`36` eval eps) | **`dt1 0.950 (best 0.954)` / `qm 90.4%` / `vid_ord 89.8%` / `tac 0.995`** (`Core v3`) | `core_anchor_cos = 0.9995` | `12.9M` Core v3 + `3.3 MiB` V-JEPA + `292 KiB` tactile | OpenVLA / $\pi_0$ |
| **Intuitive Physics** | IntPhys 2 `Main` (`n=506` matched pairs, zero-shot VoE surprise) | **52.6% ± 4.4** (= copy-last control `52.6%`; at chance) | — | Most video models near chance (`R-182`) | V-JEPA 2 (`~57.5%`); humans `~92–96%` |
| **Theory of Mind** | `tom-bench` (`ToMi`/`Ullman`/`ExploreToM`/Vigilance/`BToM`/`SelfModel`) | **100.0%** (`AUROC 0.872`, `ECE 0.058`) | SymbolicToM / SimToM (LLM-backed) | Frontier LLMs on ExploreToM (`5–9%`, `R-122`) | Human / DEL-Oracle (`100%`) |
| **Active Science** | `scientist-bench` (Causal EIG / Skill Transfer / Minton Pruning) | **98.6%** (`disambig 95%`, `20.25×` node / `12.90×` match speedup) | ABCI / DreamCoder (`R-125`, `R-046`) | Observational-only (`50%`) | Exact SCM Oracle (`100%`) |
| **Natural I/O** | `m64-bench` (`TextVocoder 60M` / `FastConformer-CTC` / `Matcha+Vocos` / `--cam`) | **73.1%** (`ppl 2.11`, `1-CER 76.4%`, `MCD 16.93 dB`, `revisit 100%`) | BD3-LM / FastConformer / Matcha-TTS + Vocos | Pre-M64 Baseline (`42.9%`: `19.5M`, Klatt `37.95 dB`) | AR LLM + Whisper + Cloud TTS |
| **L3 Immersion** | `l3-immersion-bench` (Unsupervised `ES`+`DE` Wiki+Audio+Vision & `4/4` Retire) | **95.0%** (`BLI 90%`, `MDL 95%`, **`Comp 100%`**, **`Q&A 100%`**, `DS 85%`, `EN/PT 100%`) | VecMap + Morfessor + FCG/Riedel (`R-142`–`R-150`) | Zero-Rule Baseline (`23.1%`) | Supervised Multilingual LLM |

*\*LoCoMo (`snap-research/locomo`, `CC BY-NC 4.0`, eval-only) uses LLM-free evidence-turn `recall@k` rather than LLM-judge QA F1; note community audits (GitHub Issue #30) flag label errors in `locomo10.json` QA answer keys.*

### Milestone results

| Milestone | Capability | Headline result |
|---|---|---|
| `M58b` | Grammar-masked `CodeVocoder` | `12/12 (100.0%)` strict Round-1 `pass@1` |
| `M59` | Causal-geometric hardening | `wall_hallucinated_progress 1.215 -> 0.002` (`-99.85%`), `exogenous_retain_r2 0.607 -> 0.883` |
| `M60`/`M60b` | Active foveated vision and slot binding | `count 41.2% -> 99.6%`, `bind_swap 52.0% -> 77.8%` |
| `M61` | Hierarchical episodic compression | evicted recall `0% -> 100.0%`, `LongMemEval R@5 0% -> 59.3%` |
| `M62` | Theory of Mind, vigilance, `SelfModel` | `tom-bench 42.7% -> 100.0%` |
| `M63` | Active causal scientist, skill library | `scientist-bench 33.3% -> 98.6%` |
| `M64` | Natural multimodal interface, `60M` `TextVocoder` | `m64-bench 42.9% -> 73.1%` |
| `M65`/`M65b` | Unsupervised L3 immersion, physical train/eval split | `l3-immersion-bench 23.1% -> 95.0%` |
| `M114` | Learning from thought, verified before use | `bench thought`: derivation `0% -> 85%`, gap recall `0% -> 100%`, `0` false memories |
| `M93` | Detached non-speech sound imagination | `sound_imagination_512d.bpk` (`56.4 MB`), `cycle_cos 0.815 / 0.847`, seam flux `-77.7%` |
| `M94` | Multi-step video motion LoRA | `453 KiB` LoRA, `flick_l1 -60.0% / -57.4%`, `cyc_cos 2.73× / 3.09×` |
| `M108`–`M112` | Native open dialogue & sleep style adapters | `M108` `move 39.3% -> 100%`, `M109` `3.55M` pure-`512d` Discourse Director, `M110` `32.8M`-tok `BD3-LM` (`val_ppl 1668 -> 255`), `M111` re-entrant LLM-free `InnerVoice`, `M112` `200`-turn `EN+PT` soak `100%` retention (`4.69 MiB` adapters) |
| `M113` | Selective Mind's Eye / Ear monitor | `low_cycle`: `COCO 10.9% -> 0.0%`, `ESC-50 14.1% -> 0.0%`, `0` leaks |
| `M115` | `Desktop60M` permissive `CodeVocoder` (`B=8`) | `demo 12/12`, `bench m85 210/210 (100%)` zero `GFDL-1.2`, `bench m115 Pass@1 60.0%` |
| `M116` | Deliberative code design, debug & skill transfer | Suite A `33.3% -> 83.3%`, Suite B `12.5% -> 100%`, Suite C `0% -> 100%` (`13.06×` speedup) |
| `M119` | Multi-encoder fusion hygiene & multi-slot Plane-1 | `RMSNorm + α_k`, `mean_abs_corr -49.7%` (`0.0792`), `private_recon_r2 0.836` |

<details>
<summary>Full system-health metrics</summary>

- `Composite 100.0 / 100.0`
- `590+` workspace tests passing (`cargo nextest run --offline --workspace`; `23/23` for `neuroaxis-mujoco --features mujoco`)
- `0` regressions
- **`50,173`-epoch autonomous live soak** (`222.75 s`, `3.51 ms` steady step, `109` sleeps, `67` episodic chapters, live `TextVocoder` + `CodeVocoder` + `JEPA-1` + `50 Hz` S1 + zero-GPU `ui` + WAL compaction, `0` rollbacks, `0` NaN/Inf, flat RSS/VRAM, `0.20 s` cold reload)
- `JEPA-1` Nervous System `0.36–0.56 ms/tick` (`857K` active Top-2 CPU params, `0` GPU contention, `-100%` post-sleep crosswind NMIs)
- `JEPA-2 Core v3` `12.91M` recurrent depth (`16` slots, `+78.8 MiB` VRAM, `dt1 0.950`, `qm 90.4%`, `core_anchor_cos 0.9951`)
- **M59 Causal-Geometric Hardening** (`stasis_gate_512d.bpk`: `distractor_leak_r2 0.402 -> 0.291`, `ctrl_clean_clutter_cos 0.988`, `exogenous_retain_r2 0.607 -> 0.883`, `libero_contact_dt1 0.211 -> 0.884`, `wall_hallucinated_progress 1.215 -> 0.002 [-99.85%]`, `raw_wm_stall_rate 100% -> 75%`)
- **M60/M60b Active Foveated Vision & Slot Binding** (`vision_bind_512d.bpk`, `SR-RoPE` + `APT` + `FoveaTer`: `bind_swap 52.0% -> 77.8%`, `spatial_rel 51.5% -> 64.9%`, `count 41.2% -> 99.6%`, `384px small_obj 10.0% -> 70.8%` at `15.6×` token reduction, `APT grayscale 0% -> 100%`, `FoveaTer cluttered 8.3% -> 67.5%`, `dyn_fresh 100.0%`, `static_retain 100.0%`, `SugarCrepe 61.22% / 61.66%` full)
- **M61 Hierarchical Episodic Compression** (`EpisodicChapter` + CRC32 `cold_episodes.cborlog`: `6,000`-ep evicted Early/Mid/QA/Temporal/Cold-Reload recall **`0% -> 100.0%`**, `5,200`-ep evicted `LongMemEval R@5 0% -> 59.3%` / `KU 80%` / `TR 70%` at `590.5 B` RAM/evicted ep, `0.87 ms` query)
- **M62 Theory of Mind, Epistemic Vigilance & Metacognitive `SelfModel`** (`tom-bench`: `42.7% -> 100.0%`, `Type-2 AUROC 0.500 -> 0.872`, `ECE 0.213 -> 0.058`)
- **M63 Active Causal Scientist & Utility-Pruned Procedural Skill Library** (`scientist-bench`: `33.3% -> 98.6%`, `causal_disambig 50% -> 95%`, `skill_transfer 0% -> 100%` at **`20.25×` node speedup**, `Minton junk_pruned 100%` / **`12.90×` match speedup**)
- **M64 Natural Multimodal Interface & Desktop `60M` `TextVocoder`** (`m64-bench`: **`42.9% -> 73.1% (+30.1 pp)`**, `Desktop60M` `60.07M` / `16,384` BPE / `256` ctx `val_ppl 3.27 -> 2.11` & `EN sem_cos 0.676 -> 0.805` & `vocoder-demo` ALL 5 ACTS PASS, `FastConformer-CTC` `StreamingSpeechEncoder` `8.0% -> 66.6%` / `1-CER 76.4%`, `Matcha-TTS + Vocos` `NeuralVoice` `MCD 37.95 -> 16.93 dB` / `RTF 0.066` w/ Klatt failover, live `--cam` + `MeRoPE` + `WorldCrafter` `PoseQueriedCanvas` `revisit 2.7% -> 100.0%` & `GET /api/camera/frame` `0.0 MiB` VRAM)
- **M65/M65b Unsupervised L3 Immersion & Physical Split (`ADR-041`/`042`)** (`l3-immersion-bench 23.1% -> 95.0%`, `4/4 = 100%` surface-table retirement, physical `data/train/` vs `data/eval/` split + data-driven language stack + modular `train-language --lang <TAG>` & pre-quarantine auto online sleep immersion)
- `128`-token Plane-1 `ContextualTextEncoder` (`anchor_sent 0.965`, `anchor_vis 0.971`)
- Grammar-Masked `CodeVocoder` (`M58b`, `19.50M` / `+64.0 MiB`, **`12/12 (100.0%)` strict Round-1 `pass@1`**)
- Live-wired across `daemon`, Unix IPC, `chat`, zero-GPU `ui` (`0.0 MiB` extra VRAM), and `14`-tool `mcp`.

</details>

### Footprint and honest ceiling

**Footprint & Honest Ceiling:** Total neural encoder footprint is **`54.3 MiB`** (`11.3 MiB` audio + `10.1 MiB` vision + `32.9 MiB` text), and `82,209` concepts occupy **`45.87 MiB`** quantized VRAM (`127.84 MiB` at `250k` concepts, `5.95 ms` mean step). Remaining perceptual gaps vs. Same-Budget Top-1 reflect compact pre-training scale (`29k` Flickr30k, `1.6k` ESC-50, `60k` SimpleWiki vs. 13M DataCompDR / 2M AudioSet / 160 GB text) rather than architecture. A Stage-1-only vision run on `73k` Flickr30k + CC3M + Visual Genome pairs did **not** improve COCO/SugarCrepe (confounded, see [`docs/JOURNAL.md`](docs/JOURNAL.md) `D-061`), so those corpora are opt-in.

> The three extra `neuroaxis-mujoco` tasks (`cheetah-run`, `hopper-hop`, `quadruped-walk`) use simplified approximate scenes; their returns (`86.3` / `149.3` / `267.2` at `20k` steps) are **not** comparable to published DMControl scores.

---

## Roadmap at a glance

Active work in [ROADMAP.md](ROADMAP.md) (`M66`–`M122`) and [docs/ROADMAP_DIALOGUE.md](docs/ROADMAP_DIALOGUE.md) (`M108`–`M112`) follows these tracks:

1. **Permissive starter pack (`M76a`–`M76c`):** Retrain blocked checkpoints on permissive/distillable data (see [docs/DATA_LICENSES.md](docs/DATA_LICENSES.md)) and ship a reproducible, checksummed pack so others can run `neuroaxis-jepa` without multi-day GPU bootstrapping.
2. **Edge & distributed deployment (`M77`, `M78`, `M90`):** CPU-only Reactive System 1 mode, Split S1↔S2 over a transport bus, and eventually multi-agent filtered discovery sharing.
3. **Visual & audio imagination with quarantine (`M66`, `M67`, `M92`–`M94`):** Detached visual/video motion-LoRA and non-speech sound imagination tagged `is_imagination` so dreamed or imagined states never corrupt real memory.
4. **Social, expressive & embodied cognition (`M68`, `M79`–`M83`, `M87`–`M88`):** Speaker identity memory, heard and expressive prosody, compute interoception, one-way affect-modulated meta-parameters, latent sleep "dreaming", and learning-progress exploration.
5. **Native open dialogue & sleep style adaptation (`M108`–`M112`):** Open-vocabulary `EventPragmaticFrame`, pure-`512d` `JEPA-2` Discourse Director, childhood-scale `BD3-LM` thought-to-speech, re-entrant LLM-free `InnerVoice`, and gated per-session style adapters (`docs/ROADMAP_DIALOGUE.md`).
6. **Mind's Eye/Ear & thought learning (`M113`–`M114`):** Selective cycle-consistent self-monitoring and source-monitored learning from silent thought (`0` unverified leaks).
7. **Polyglot non-AR & deliberative code synthesis (`M70`, `M85`, `M86`, `M115`–`M116`):** Permissive `Desktop60M` `CodeVocoder`, localized `tree-sitter` remasking, test-trace debugging, and alpha-normalized verified skill transfer.
8. **3-plane / tri-modal perceptual upgrades (`M117`–`M121`) & v1.0 reboot (`M122`):** `M119` fusion hygiene is promoted; `M117` dual-stream audio, `M118` multi-view text, `M120` compact `I-JEPA + SigLIP` vision, and `M121` tri-modal pre-training remain opt-in pending `docs/PLAN_PRE_M122.md` before the single clean permissive `M122` reboot.
9. **LLM delegation harness (`M89`):** Measure `neuroaxis-jepa` as a lightweight front-end and amplifier for external local LLMs.

---

## Quickstart

No CUDA or ROCm required: `burn` + `wgpu` runs on **Vulkan** (Linux) or **Metal** (macOS). Developed on AMD Strix Halo (Radeon 8060S); also verified on Apple M1 (16 GB). Windows is untested.

> **No data or weights are shipped.** `data/` (datasets, `.bpk` checkpoints, sessions) is git-ignored. Steps 1–2 need no data. Steps 3–5 need trained checkpoints and a session under `data/`: see [Bootstrapping from scratch](#bootstrapping-from-scratch).

Run every block from the repository root.

### Linux

**1. Install prerequisites** (Rust via rustup, `uv` for the data scripts). You also need a Vulkan driver (Mesa RADV/ANV or your vendor's); `vulkaninfo --summary` should list your GPU.

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
. "$HOME/.cargo/env"
rustup update stable
curl -LsSf https://astral.sh/uv/install.sh | sh
. "$HOME/.local/bin/env"
```

**2. Verify tests & GPU compute**

```bash
cargo nextest run --offline --workspace
cargo run --release -p neuroaxis-cli -- doctor
```

**3. Download held-out eval data & run the leak-free scorecard.** The first run also fetches the full dataset cache (COCO, Wikipedia, Flickr30k, …): many GB.

```bash
bash scripts/download_eval_data.sh
cargo run --release -p neuroaxis-cli -- eval --session data/sessions/live
```

**4. Chat, daemon, web cockpit and inspector.** `--help` lists the grouped CLI (`train` / `bench` / `memory` / `demo`). The `ui` endpoint also serves OpenAI-compatible `POST /v1/chat/completions` and `POST /v1/embeddings`.

```bash
cargo run --release -p neuroaxis-cli -- --help
cargo run --release -p neuroaxis-cli -- chat
```

Daemon, then (in two more terminals) the web cockpit at <http://127.0.0.1:7878> and the visual EEG inspector:

```bash
cargo run --release -p neuroaxis-cli -- daemon --curriculum --session data/sessions/live --socket data/sessions/live/neuroaxis.sock
```

```bash
cargo run --release -p neuroaxis-cli -- ui --socket data/sessions/live/neuroaxis.sock --bind 127.0.0.1:7878
```

```bash
cargo run --release -p neuroaxis-inspector -- --attach data/sessions/live/neuroaxis.sock
```

**5. Optional: 3D MuJoCo physics-to-language playground** (x86_64 only)

```bash
bash scripts/download_mujoco.sh
export MUJOCO_DYNAMIC_LINK_DIR="$PWD/data/cache/mujoco/mujoco-3.17.0/lib"
export LD_LIBRARY_PATH="$MUJOCO_DYNAMIC_LINK_DIR:${LD_LIBRARY_PATH:-}"
cargo run --release -p neuroaxis-mujoco --features mujoco -- playground-demo
```

### macOS (Apple Silicon)

**1. Install prerequisites** (Xcode command-line tools, Rust via rustup, `uv` via [Homebrew](https://brew.sh)). If `xcode-select` opens an installer, let it finish before continuing; if it says the tools are already installed, ignore the message. Metal is selected automatically; voice playback uses `afplay`. Add `ffmpeg` to the `brew install` line only if you use `--mic` or `--cam`.

```bash
xcode-select --install
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
. "$HOME/.cargo/env"
rustup update stable
brew install uv
```

**2. Verify tests & GPU compute.** `TMPDIR=/tmp` keeps test socket paths under the macOS 104-byte limit. The first release build takes about 12 minutes on an M1.

```bash
TMPDIR=/tmp cargo test --workspace -- --test-threads=1
cargo run --release -p neuroaxis-cli -- doctor
```

**3. Download held-out eval data & run the leak-free scorecard.** The first run also fetches the full dataset cache (COCO, Wikipedia, Flickr30k, …): many GB.

```bash
bash scripts/download_eval_data.sh
cargo run --release -p neuroaxis-cli -- eval --session data/sessions/live
```

**4. Chat, daemon, web cockpit and inspector.** `--help` lists the grouped CLI (`train` / `bench` / `memory` / `demo`). The `ui` endpoint also serves OpenAI-compatible `POST /v1/chat/completions` and `POST /v1/embeddings`.

```bash
cargo run --release -p neuroaxis-cli -- --help
cargo run --release -p neuroaxis-cli -- chat
```

Daemon, then (in two more terminals) the web cockpit at <http://127.0.0.1:7878> and the visual EEG inspector:

```bash
cargo run --release -p neuroaxis-cli -- daemon --curriculum --session data/sessions/live --socket data/sessions/live/neuroaxis.sock
```

```bash
cargo run --release -p neuroaxis-cli -- ui --socket data/sessions/live/neuroaxis.sock --bind 127.0.0.1:7878
```

```bash
cargo run --release -p neuroaxis-inspector -- --attach data/sessions/live/neuroaxis.sock
```

**5. Optional: 3D MuJoCo physics-to-language playground**

```bash
bash scripts/download_mujoco.sh
export MUJOCO_DYNAMIC_LINK_DIR="$PWD/data/cache/mujoco/mujoco-3.17.0/mujoco.framework"
export DYLD_FRAMEWORK_PATH="$PWD/data/cache/mujoco/mujoco-3.17.0:${DYLD_FRAMEWORK_PATH:-}"
export DYLD_LIBRARY_PATH="$MUJOCO_DYNAMIC_LINK_DIR:${DYLD_LIBRARY_PATH:-}"
cargo run --release -p neuroaxis-mujoco --features mujoco -- playground-demo
```

---

## Bootstrapping from scratch

The repository contains code only. To reproduce the results:

1. Download data: `bash scripts/download_train_data.sh` and `bash scripts/download_eval_data.sh`. Datasets are fetched from their upstream sources into `data/train/` and `data/eval/`. Optional large extras such as Visual Genome `~15 GiB` and CC3M `~4.6 GiB` are only needed for the opt-in `--max-vg` / `--max-cc3m` flags of `train encoders`. `bash scripts/download_mujoco.sh` is only needed for the optional `neuroaxis-mujoco` crate.
2. Train the `512d` checkpoints with `neuroaxis-cli train <target>`. Start with `grounding` (the `encoders` target requires it), then the remaining targets listed by `neuroaxis-cli train --help`. The checkpoint inventory is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) §2.6. A full bootstrap takes many GPU-hours.
3. Run `neuroaxis-cli eval --session data/sessions/live` (add `--full` for complete splits).

`train encoders` copies any checkpoint it overwrites into `data/checkpoints_prev/`.

To share trained checkpoints and a live session between machines without git:

```bash
cargo run --release -p neuroaxis-cli -- pack                 # writes neuroaxis-pack.tar.gz + SHA-256 manifest
cargo run --release -p neuroaxis-cli -- pack inspect neuroaxis-pack.tar.gz
cargo run --release -p neuroaxis-cli -- pack unpack neuroaxis-pack.tar.gz
```

---

## Repository layout

| Crate | Role |
|---|---|
| `crates/neuroaxis-core` | Language-agnostic `ConceptId`, modalities, telemetry, tokenization, and math primitives. |
| `crates/neuroaxis-memory` | Dual-tier associative memory: Hebbian + typed relation graph, Modern Hopfield bank, AGM belief revision, quarantine, and CRC32 WAL/CBOR persistence. |
| `crates/neuroaxis-ingest` | Streaming readers for WordNet 3.0, OpenWordNet-PT, ConceptNet 5, CIFAR-100, Wiki/TinyStories, COCO/Flickr30k, and ESC-50/SpeechCmd. |
| `crates/neuroaxis-grounding` | `512d` contrastive grounding (`DefinitionProjector`, `VisionBackbone`) and 3-layer Plane-1 `ContextualTextEncoder`. |
| `crates/neuroaxis-workspace` | Core `CognitiveEngine`, `WorkspaceModel` JEPA, quantized VRAM index, `BC-ResNet` audio & Haar-ResSE vision encoders, System 1/2, Affect, AMIE+ reasoning, `OutputRouter`, native voice synth, `NeuroaxisDaemon`, Unix IPC, MCP proxy, zero-GPU Web Cockpit, and `eval`. |
| `crates/neuroaxis-cli` | CLI for training, evaluation (`eval`), interactive `chat`, `daemon`, web cockpit (`ui`), MCP proxy, and demos. |
| `crates/neuroaxis-inspector` | Live `egui` + `wgpu` visual EEG, Hebbian graph, embodied arena, and curriculum inspector (`--attach` or standalone). |
| `crates/neuroaxis-mujoco` | Optional FFI-isolated MuJoCo 3D physics embodiment, DMControl benchmark, and 3D physics-to-language playground (`--features mujoco`). |

---

## Data and third-party licenses

No dataset is redistributed; everything is downloaded from upstream. Known terms: ConceptNet 5 (CC BY-SA 4.0), ESC-50 (CC BY-NC 3.0), Google Speech Commands (CC BY 4.0), Visual Genome (CC BY 4.0), MuJoCo (Apache-2.0), Flickr30k (non-commercial research terms). For every other corpus or benchmark used (WordNet, OpenWordNet-PT, SimpleWiki, TinyStories, CIFAR-100, COCO, CC3M, SciQ, OpenBookQA, PIQA, CommonsenseQA, WinoGrande, ARC, MMLU-Pro, LongMemEval, IntPhys 2 (CC BY-NC 4.0, eval-only), SugarCrepe, WiC, SimLex, bAbI) see the upstream terms. Model weights trained on non-commercial data inherit those restrictions. A per-dataset licence and checkpoint-lineage audit is in [docs/DATA_LICENSES.md](docs/DATA_LICENSES.md).

---

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option. Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this work shall be dual licensed as above, without any additional terms or conditions.

---

## Further reading

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Living technical architecture, checkpoint inventory, and ADR index.
- [docs/JOURNAL.md](docs/JOURNAL.md) — Active Phase 12+ lab notebook (`D-056`–`D-120`; Phases 0–11 archived in [docs/archive/JOURNAL_PHASES_0_11.md](docs/archive/JOURNAL_PHASES_0_11.md)).
- [docs/REFERENCES.md](docs/REFERENCES.md) — Verified paper reference registry (`R-001`–`R-282`, including counterpoints).
- [docs/ROADMAP_DIALOGUE.md](docs/ROADMAP_DIALOGUE.md) — Native open dialogue track (`M108`–`M112`).
- [ROADMAP.md](ROADMAP.md) — Active milestones `M66`–`M122` with a dependency DAG (Phases 0–11 archived in [docs/archive/ROADMAP_PHASES_0_11.md](docs/archive/ROADMAP_PHASES_0_11.md)).
