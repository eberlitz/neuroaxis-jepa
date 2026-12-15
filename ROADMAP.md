# `noema` Roadmap — Active Milestones (Phase 12+)

> **Token-Hygiene Policy:** Completed Phases 0–11 (`M0`–`M61` + `M60b`) are archived verbatim in [`docs/archive/ROADMAP_PHASES_0_11.md`](docs/archive/ROADMAP_PHASES_0_11.md). Whenever a phase finishes, roll it into `docs/archive/` so this file stays compact.

## Completed Phases Summary (`M0`–`M61` + `M60b`)

| Phase | Milestones | Key Verified Outcomes |
|---|---|---|
| **0–1** | `M0`–`M9` | Pure-Rust `burn`+Vulkan loop, WordNet+CIFAR grounding, VRAM associative memory, Truncated BPTT JEPA, Top-2 RIMs, EN/PT `SyntacticFrameLearner`, `ActiveInferencePolicy`, open ontology, `DynamicRimPool`, sleep neural plasticity. |
| **2** | `M10`–`M14` | Symmetric per-modality `InputPipeline`/`OutputPipeline`, nameless perceptual induction + sleep unification, endless `CognitiveRuntime`, real perceptual adapters, Broca v2 + Q&A + CBOR v4, `SimWorld2D` + UDP `body-bridge`. |
| **3–4** | `M15`–`M25a` | IEEE CRC32 WAL (`NMW1`) + Quarantine + `SleepRetentionGate`, `NoemaDaemon` + Unix IPC + MCP, permanent `512d` hub + `Sub-JEPA SIGReg`, continuous discourse + multi-hop reasoning, interleaved curricula, physical `ModalityId("time")`, sparse `OutputRouter`, `ElectricalSignalDecoder`, guarded `InnerVoice`, $H=3$ quasimetric planner. |
| **5** | `M30`–`M37` | GPU `topk` + `burn/fusion`, 3-plane mono+stereo audio + zero-retrain `swap-encoder`, causally isolated `AffectModule`, read-only `50 Hz` System 1 / System 2 + NMI, zero-GPU Web Cockpit (`noema ui`), AGM belief revision, `FAIR bAbI` Core-4 `100%`. |
| **6–7** | `M28`–`M29`, `M38`–`M46` | Attract-Repel + ConceptNet 5.7.0 (`82k` concepts), Flickr30k/SpeechCmd NegCLIP, `EngineEvalSnapshot` rollback hygiene, `EpisodeRoles` (`bAbI 99.65%`), 3-plane Text, S2 grammar sleep distillation (`75%` tables retired), AMIE+ schemas + `do()`, `i8` IVF VRAM (`127.8 MiB` @ `250k`), pure-Rust `16 kHz` voice, live soak certification. |
| **8** | `M47`–`M53` | Isolated `noema-mujoco` DMControl (`662.1/1000`, `walker 784.6 @ 100k`) + 3D physics playground, 3-tier comparative leaderboard (`Suite I`/`J`), `BcResNet` Audio + `Haar-ResSE` Vision + 3-layer Text (`M50`), `LIBERO` + tactile + `V-JEPA` (`M51`), Frontier MCQ + `LongMemEval` (`M52`–`M53`). |
| **9** | `M54`–`M56` | `2-JEPA` split: `JEPA-1` `MOSAIC` CPU nervous system (`ACT` `H=6`, `Director`, `DAgger`, `HIRO`) + `JEPA-2 Core v3` (`12.91M`, `16` slots, recurrent depth `T∈[1..6]`) + `128`-token Plane-1 text scaling (`D-003` closed). |
| **10** | `M57`–`M58b` | Native non-AR `BD3-LM` `TextVocoder` (`ROCm BF16 NorMuon`, `ppl 3.27`, `100%` Plane-3 copy) and Grammar-Masked `CodeVocoder` (`12/12 = 100.0%` strict R1 `pass@1`), wired live across `daemon`, `chat`, zero-GPU `ui`, and `14`-tool `mcp`. |
| **11** | `M59`–`M61`, `M60b` | **M59:** Causal-geometric `Core v3` factorization + `StasisGate` (`-99.85%` wall-push hallucination). **M60/M60b:** Active foveated vision (`15.6×` token reduction, multiplicative 3-axis `SR-RoPE`, `APT` grayscale `100%`, `FoveaTer` adaptive glimpses, `MotionGatedCanvas` `100%` freshness/`100%` static retain, `small_obj 70.8%`, `SugarCrepe 61.7%` full). **M61:** `EpisodicChapter` + CRC32 `cold_episodes.cborlog` (`0% -> 100%` evicted recall, `50,173`-epoch live soak). |

---

# Phase 12: Social Cognition, Active Science & Reusable Skills (`Milestones 62–63`)

## Milestone 62 — Theory of Mind, Multi-Agent Belief Attribution & Explicit Self-Model *(Completed & Verified — `D-056`, `R-097`, `R-114`–`R-122`)*
- **Verified Results (`noema-cli tom-bench --compare /tmp/noema_m62_baseline.json`, `0.003 s`, zero `.bpk` writes, 100% CBOR v4 backwards-compatible on `data/sessions/live`):**
  - **Probe 1 (`ToMi` 1st/2nd-order false-belief + reality/memory, `n=120`):** `25.0% -> 100.0% (+75.0 pp)` (`1st=100%`, `2nd=100%`, `reality=100%`, `memory=100%`).
  - **Probe 2 (`Ullman` `R-121` trivial alterations, `n=80`):** `75.0% -> 100.0% (+25.0 pp)` (`transparent=100%`, `co-present=100%`, `told=100%`, `opaque_fb=100%`).
  - **Probe 3 (`ExploreToM` / `FANToM` `R-122` 3–4 agent partial-observability + private peeks, `n=80`):** `25.0% -> 100.0% (+75.0 pp)`.
  - **Probe 4 (Conflicting-Speaker Epistemic Vigilance & Source Trust, `n=80`, `R-119`):** `25.0% -> 100.0% (+75.0 pp)` (`dual=100%`, `equal-trust abstain=100%`, `trust calibration=100%`, `dict protection=100%`).
  - **Probe 5 (Non-Verbal Embodied `BToM` 2D Trajectory Inference, `n=60`, `R-116`/`R-117`):** `50.0% -> 100.0% (+50.0 pp)`.
  - **Probe 6 (`SelfModel` Metacognition, `n=80`, `R-120`):** `offline_honesty 62.5% -> 100.0%`, `stale_abstain 50.0% -> 100.0%`, **`Type-2 AUROC 0.500 -> 0.872 (+0.372)`**, **`10-bin ECE 0.213 -> 0.058 (-0.155)`**.
  - **Overall M62 ToM Score:** **`42.7% -> 100.0% (+57.3 pp)`**.
- **Regression Gate:** `405/405` default + `411/411` `--features mujoco` tests PASS, `0` Clippy warnings, `eval --compare` `Composite 100.0 / 100.0` (`Ripple-Revision 100%`, `bAbI Core-4 100%`, `0` regressions).

## Milestone 63 — Active Causal Experimentation ("Scientist Mode") & Reusable Procedural Skill Library *(Planned — Measure-First)*
- **Why:** `noema` can evaluate `do()` counterfactual queries over its graph (`M43`), but does not yet actively design and run experiments to resolve causal ambiguity — nor compile successful multi-step plans into reusable parameterized procedures between fast `JEPA-1` reflexes (`H=6`) and slow `S2GoalStack` heuristics.
- **Step 0 — Measure-First Causal-Intervention & Skill-Transfer Baseline (`noema-cli scientist-bench`):** Benchmark (1) confounded vs. true-causal pairs where passive observation cannot disambiguate `A -> B` from `C -> {A, B}`, and (2) multi-step `SimWorld2D` / `MuJoCo` / sandboxed-tool task families requiring compositional sub-task reuse.
- **Scope:**
  1. **Active Causal Experimentation:** Trigger competing causal hypotheses on high `epistemic_dispersion`, execute sandboxed physical/tool `do(A)` interventions, and update the causal graph via AGM belief revision from observed outcomes.
  2. **Procedural Option / Skill Library (`R-098`, `R-046`):** Compile successful multi-step trajectories into reusable parameterized skills `(preconditions, sub-goal steps, postconditions)` stored in memory and invoked by `S2GoalStack`.
- **Verification Gate:** Verified causal-disambiguation accuracy lift via active `do()` interventions + multi-step skill transfer speedup on unseen task combinations (`scientist-bench --compare`), `0` regressions on `Composite 100.0`.

---

# Phase 13: Natural Human Interface, Real L3 Immersion & Visual Imagination (`Milestones 64–66`)

## Milestone 64 — Conversational `TextVocoder` Fluency, Continuous Speech I/O, Natural Neural Voice & Live Camera *(Planned — Measure-First)*
- **Why:** Make daily multimodal interaction with `noema` genuinely natural: remove residual BPE roughness in conversational `TextVocoder` prose, move beyond 35 isolated spoken keywords (`SpeechCmd`) and robotic Klatt formants (`M45`), and add live camera vision (`--cam`).
- **Step 0 — Measure-First Interaction Baseline:** Measure multi-turn grounded dialogue fluency/coherence (`TextVocoder` perplexity + human/automated rubric), open-vocabulary speech-to-concept recall (beyond 35 words), voice naturalness/roundtrip acoustic parity, and live camera frame throughput.
- **Scope:**
  1. Curated multi-turn EN/PT grounded dialogue & Q&A realization polish for `TextVocoder` (`ROCm + BF16 + NorMuon`).
  2. Streaming non-LLM open-vocabulary speech-to-concept encoder (`512d` concept stream + Plane-3 verbatim spans).
  3. Compact `~10M` neural Flow-Matching acoustic voice vocoder (keeping pure-Rust Klatt `M45` as zero-VRAM failover).
  4. Live `--cam` (`V4L2`/PipeWire video) stream in `noema daemon` surfaced in zero-GPU `noema ui`, with optional `MeRoPE`-style (`R-109`) norm-preserving camera-pose conditioning & `WorldCrafter`-style (`R-112`) pose-queried canvas readout for moving cameras.
- **Verification Gate:** Verified fluency/recall/roundtrip gains, `vocoder-demo` ALL 5 ACTS PASS, `voice-demo` PASS, `ui-demo` `0.0 MiB` extra VRAM, `Composite 100.0`.

## Milestone 65 — Unsupervised Real-World L3 Immersion & Full Legacy Table Retirement *(Planned — Measure-First)*
- **Why:** `M42` proved language acquisition on synthetic `kl` and 20 German sentences, leaving `25%` (`1/4`) of legacy EN/PT surface grammar tables intact. True language-agnostic emergence (`AGENTS.md` Invariant #1) must be proven on a full real third language at scale.
- **Step 0 — Measure-First L3 Immersion Baseline:** Establish held-out L3 (e.g., Spanish or German) comprehension, translation, and production benchmarks with zero L3 rules seeded.
- **Scope:** Immerse `noema` autonomously in real L3 Wikipedia + audio streams using `GrammarRuleStore` + `DeepSleepDistiller` + multimodal perceptual pivots (`R-045`) with zero handcrafted L3 rules, and retire the final `25%` of legacy EN/PT surface tables.
- **Verification Gate:** Verified L3 comprehension/production lift from zero-rule immersion, `4/4 (100%)` legacy surface tables retired, and zero EN/PT forgetting (`eval --compare` `Composite 100.0`).

## Milestone 66 — Detached Visual & Video "Imagination Renderer" (`D-JEPA` Conditional Flow-Matching Decoder) *(Planned — Measure-First)*
- **Why:** Complete the final native multimodal output channel (`Text` + `Code` + `Voice` + `Motor` + **`Vision/Video`**) so `JEPA-2`'s latent concept imagery and multi-step physics rollouts (`LIBERO`, `MuJoCo`, `SimWorld2D`, `COCO`) can be visually rendered and inspected live.
- **Step 0 — Measure-First Reconstruction, Semantic-Cycle & Revisit-Persistence Baseline:** Measure latent-to-pixel cycle consistency (`cos(VisionEncoder512(render(z)), z)`), PSNR/SSIM on held-out `COCO`/`LIBERO`/`SimWorld2D` frames, `Orbia`-style (`R-113`) 3-axis revisit-persistence & cross-view consistency, and per-frame latency/VRAM budget (`<= 100 MiB` resident VRAM).
- **Scope:** Build a detached `~10–15M` Conditional Flow-Matching decoder (`R-009`, `R-099`: `512d` slots + Focus Plane → `64×64`/`128×128` RGB frames/clips, strictly outside `JEPA-2`'s autodiff graph) incorporating `D-054` audit findings — `Atlas` Hierarchical Keyframe Rollouts (`R-106`), `Self Forcing` rolling-KV rollout stability (`R-107`), `MeRoPE` norm-preserving camera conditioning (`R-109`), `GenRec` observation-masked reconstruct-vs-generate split (`R-111`, Plane-3 detail vs. JEPA imagination), and `RoGe` direct implicit latent conditioning (`R-111`) — trained on `ROCm + BF16 + NorMuon`, behind `DecoderRegistry` with live streaming into `noema ui` / `noema-inspector`.
- **Verification Gate:** High semantic cycle consistency on held-out concepts & physics rollouts, `0` frozen-checkpoint writes, `0` Idle/Sleep leaks, `Composite 100.0`.

---

### Deferred Optional Heavy Plug-Ins & Completed Research Audits
- **Research Audit Queue — Atlas World Model, Camera Encoding, 3D Recon & Rollout Forcing *(Completed — `D-054`, `R-106`–`R-113`)*:** Audited all 24 papers (`Atlas` `arXiv:2612.12474`, `Teacher/Diffusion/Self Forcing`, `Transfusion`, `RoPE`/`Plücker`/`GTA`/`PRoPE`/`MeRoPE`/`UCPE`, `3DGS`/`Zip-NeRF`/`LaCT`/`VGGT-Ω`/`MoGe-2`, `Seva`/`CAT3D`/`GenRec`/`RoGe`/`MoVieS`, `Orbia`/`WorldCrafter`/`Genie 3`); actionable mechanisms folded into `M64` & `M66` above.
- **Research Audit Queue — M60 Active Vision & Efficient-ViT Reading List *(Completed — `D-052`, `D-054`, `R-100`–`R-105`)*:** Audited all 13 papers (`aViT`, `ViT`, `DINOv3`, `PVT`, `Swin`, `DynamicViT`, `ToMe`, `Co-Me`, `APT`, `RAM`, `FoveaTer`, `STT`, `CanViT`) against live `vision_bind.rs`; 3 concrete optional `M60b` polish items logged above.
- **Optional External Bridges (Deferred):** External open-weights 7B–8B non-AR Masked Diffusion renderer (`DiffuCoder-7B` `R-092` / `LLaDA-8B` `R-093`) or **Lemonade Small-LLM Cognitive Amplification Benchmark** (`http://localhost:13305`) strictly behind `LlmTalkerBridge` / `AgentBridge` for heavy multi-file software engineering or small-LLM amplification studies — keeping `noema`'s core 100% LLM-free.
