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

## Milestone 63 — Active Causal Experimentation ("Scientist Mode") & Reusable Procedural Skill Library *(Completed & Verified — `D-057`, `R-046`, `R-098`, `R-123`–`R-131`)*
- **Verified Results (`noema-cli scientist-bench --compare /tmp/noema_m63_baseline.json`, `0.049 s`, zero `.bpk` writes, 100% CBOR v4 compatible on `data/sessions/live`):**
  - **Probe 1 (Confounded vs. Causal Disambiguation, `n=80`):** `50.0% -> 95.0% (+45.0 pp)` (`fwd=95%`, `rev=100%`, `conf=85%`, `indep=100%`).
  - **Probe 2 (EIG Efficiency, Safety Gate & AGM Retraction, `n=60`):** `eig_steps = 11.70 vs rand = 14.37` (`-2.67` steps), `safety = 100.0%`, `agm_retract = 98.3%`, `dict_prot = 100.0%`.
  - **Probe 3 (Unseen Compositional Skill Transfer, `n=80`):** `solve = 0.0% -> 100.0% (+100.0 pp)`, `mean_nodes = 4.0` (**`20.25×` node speedup**), `delib_savings = 20.7%`.
  - **Probe 4 (`Minton 1990` Utility-Problem Pruning, `n=60`):** `junk_pruned = 100.0%`, **`match_speedup = 12.90×`**, **`post_prune_solve = 100.0%`**.
  - **Overall M63 Scientist Score:** **`33.3% -> 98.6% (+65.3 pp)`**.
- **Regression Gate:** `410/410` default + `416/416` `--features mujoco` tests PASS, `0` Clippy warnings, `eval --compare` `Composite 100.0 / 100.0` (`0` regressions). *(Phase 12 `M62`–`M63` complete!)*

---

# Phase 13: Natural Human Interface, Real L3 Immersion & Visual Imagination (`Milestones 64–66`)

## Milestone 64 — Conversational `TextVocoder` Fluency, Continuous Speech I/O, Natural Neural Voice & Live Camera *(Completed & Verified — `D-058`, `R-109`, `R-112`, `R-132`–`R-141`)*
- **Desktop Sizing Decision:** Kept the `512d` cognitive hub (`DEFAULT_CONCEPT_DIM = 512`) and all 12 upstream `.bpk` checkpoints 100% frozen (preserving `Compact19M` for `CodeVocoder` `12/12` R1), while scaling desktop `TextVocoder` to **`Desktop60M`** (`60.07M` params, `229.13 MiB` FP32, pure power-of-2 `d=512, L=10, H=8, ff=2048, V=16_384, seq=256`, `.meta.json` auto-detection, optional `DesktopLarge140M` profile) for MacBook M-series & AMD Strix Halo MS-S1 Max.
- **Verified Results (`noema-cli m64-bench --compare /tmp/noema_m64_baseline.json`, `5.90 s` on host pure-`wgpu`, all 12 frozen `.bpk` checkpoints untouched):**
  - **Probe 1 (`Desktop60M` `BD3-LM + Fast-dLLM + ReMDM` `TextVocoder`):** `val_ppl 3.27 -> 2.11 (-35.5% on 2× vocab)`, `chars/tok 3.73 -> 4.25 (+13.9%)`, `copy = 100.0%`, `vocoder-demo` **ALL 5 ACTS PASS** (`EN sem_cos 0.676 -> 0.805`, `PT conf 0.997` @ `8.86 ms/blk`, `4`-block `unique_bigrams 0.901`, `6/6` cluster hits; held-out conversational `75.4%` / `78.1%` w/ `remask=0`).
  - **Probe 2 (`FastConformer-CTC` `StreamingSpeechEncoder`, `~4.5M`, `speech_stream_512d.bpk`):** **`8.0% -> 66.6% (+58.6 pp)`** (`R@5 23.3% -> 73.3%`, `sem_cos 0.108 -> 0.495`, **`1-CER 0.0% -> 76.4%`**, **`oov_span 0.0% -> 61.7%`**).
  - **Probe 3 (`Matcha-TTS OT-CFM + F5-TTS Sway + Vocos iSTFT` `NeuralVoice`, `~8.2M`, Klatt failover):** **`27.1% -> 50.3% (+23.2 pp)`** (**`MCD 37.95 -> 16.93 dB [-21.02 dB]`**, `SC 2.000 -> 1.508`, **`rt_cos 0.485 -> 0.659`**, `prosody 100%`, **`RTF 0.066` [`15×` real time]**, `0` Sleep leaks).
  - **Probe 4 (`LiveCamera --cam` + `MeRoPE` + `WorldCrafter` `PoseQueriedCanvas` + `noema ui` `/api/camera/frame`):** **`61.1% -> 100.0% (+38.9 pp)`** (`MeRoPE_err = 4.77e-7`, **`revisit 2.7% -> 100.0%`**, `freshness 100%`, `FPS = 12,607`).
  - **Overall M64 Natural Interface Score:** **`42.9% -> 73.1% (+30.1 pp)`**.
- **Regression Gate:** `419/419` default + `425/425` `--features mujoco` tests PASS, `0` Clippy warnings, `vocoder-demo` / `code-synth-demo (12/12)` / `voice-demo` / `ui-demo (0.0 MiB VRAM)` PASS, `eval --compare` `Composite 100.0 / 100.0` (`0` regressions).

## Milestone 65 — Unsupervised Real-World L3 Immersion & Full Legacy Table Retirement *(Completed & Verified — `D-059`, `ADR-041`, `R-044`, `R-045`, `R-070`–`R-075`, `R-142`–`R-150`)*
- **Zero-Hardcoded-L3 Guarantee:** Audited all production modules (`grammar_rules.rs`, `discourse.rs`, `language_learner.rs`, `l3_immersion.rs`, `qa.rs`, `engine.rs`) for zero hardcoded Spanish/German rules or vocabularies. Retired the final `25%` (`4/4 = 100%`) of legacy EN/PT surface tables in `discourse.rs` (`ClauseConnectiveRule`, `PronounRule`, `ConjunctionRule`, `DummyCopulaRule`, `DeterminerRule`, `NegationCueRule`, `QuestionSchemaRule`, `MorphologySuffixRule`) into `GrammarRuleStore` (verified empty-store returns `0` hardcoded matches) and persisted `grammar_rules.json` + `language_learner.json` sidecars in `session.rs` (`CognitiveEngine::immerse_l3_corpus`).
- **Verified Results (`noema-cli l3-immersion-bench --compare /tmp/noema_m65p_base.json`, `48.92 s`, real `eswiki_es.jsonl` `27,201` train / `6,747` eval + `dewiki_de.jsonl` `29,024` train / `7,232` eval + `20` real `ESC-50` Folds `1–4` audio pivots + `30` real `Flickr30k` train vision pivots, zero `.bpk` writes):**
  - **Probe 1 (`CVCL`/`MUVE` Perceptual Pivots + Iterative `VecMap` Symmetric-CSLS BLI):** **`0.0% -> 90.0% (+90.0 pp)`** (`ES` & `DE`: `pivot=100.0%`, `unseen_BLI=83.3%`, `10` real audio + `15` real vision pivots each).
  - **Probe 2 (`Morfessor` MDL Statistical Morphology `R-146`):** **`0.0% -> 95.0% (+95.0 pp)`** (`ES=90.0%`, `DE=100.0%`, `16` MDL suffixes synced to `GrammarRuleStore`).
  - **Probe 3 (`FCG` Distributional + `Mintz`/`Riedel`-Gated L3 Comprehension `R-147`–`R-149`):** **`8.3% -> 100.0% (+91.7 pp)`** (`ES=100.0%` [rel/neg/coref/seg `100%`, `riedel_rej=4`]; `DE=100.0%` [rel/neg/coref/seg `100%`, `riedel_rej=3`]).
  - **Probe 4 (Emergent L3 Q&A & Pure L3 Production):** **`0.0% -> 100.0% (+100.0 pp)`** (`ES=100.0%`, `DE=100.0%`, zero hardcoded ES/DE templates).
  - **Probe 5 (`DeepSleepDistiller` Plane-1 Proceduralization `R-070`–`R-075`, `R-150`):** **`30.0% -> 85.0% (+55.0 pp)`** (`ES`: `enc=100%`, `dec=100%`, `replay=60%`, `anchor_cos=0.9975`; `DE`: `dec=100%`, `replay=50%`, `anchor_cos=0.9952`; `0` rollbacks).
  - **Probe 6 (`4/4 = 100%` Legacy Table Retirement & Zero EN/PT Forgetting):** **`100.0%`** (`retired=4/4 [100%]`, `empty_zero_hardcoded=true`, `en_pt_retention=100.0%`).
  - **Overall M65 L3 Immersion Score:** **`23.1% -> 95.0% (+71.9 pp)`**.
- **Regression Gate:** `423/423` default + `429/429` `--features mujoco` tests PASS, `0` Clippy warnings, `discourse-demo` **ALL 5 ACTS PASS**, `grammar-sleep-demo` **ALL 6 ACTS PASS** (`retired=4/4 [100%]`), `eval --session data/sessions/live` **`Composite 100.0 / 100.0`** (`0` regressions, all 12 frozen `.bpk` checkpoints untouched).

## Milestone 65b — Physical Train/Eval Data Split, Data-Driven Language Stack & Modular Language Training *(Completed & Verified — `D-060`, `ADR-042`)*
- **Physical `data/train/` vs. `data/eval/` Separation (`scripts/download_train_data.sh` & `download_eval_data.sh`):**
  - Materialized strictly disjoint directories via `os.link` hardlinks and filtered metadata (`0` extra media bytes): `data/train/` holds ONLY `Flickr30k train` (`29,000` rows/images), `ESC-50 Folds 1–4` (`1,600` clips, zero Fold 5), `SpeechCmd v2` train clips (`84,843` clips, `20,986` val/test excluded), `ConceptNet`, `WordNet-PT`, `TinyStories`, and `80%` (`idx % 5 != 0`) Wikipedia train shards (`48k` EN, `32k` PT, `2.4k` ES, `2.4k` DE; **zero `coco2017`**, **zero Fold 5**, **zero `*_eval.jsonl`**). `data/eval/` holds ONLY `COCO val2017`, `ESC-50 Fold 5` (`400` clips), `SpeechCmd` `testing_list.txt` (`11,005` clips), `20%` held-out `wiki_<lang>_eval.jsonl` (`12k` EN, `8k` PT, `600` ES, `600` DE), and all Suite G/I/J benchmarks.
  - Added `resolve_train_dir`, `resolve_eval_dir`, `resolve_eval_{coco,esc50,speechcmd}_dir`, `resolve_eval_wiki_path`, and `discover_train_text_shards` / `discover_text_shards_in_dir` (`noema-ingest`); retired `coco_val2017` from curriculum discovery in favor of `Flickr30k` train + automatic `*_<lang>.jsonl` discovery; added `eval_only` dataset loaders in `neural_encoders.rs`; and wired split resolution across `eval.rs`, `l3_immersion_bench.rs`, `m64_bench.rs`, and `noema-cli`.
- **Data-Driven Language Stack Architecture (`0` hardcoded language logic outside bootstrap):**
  - Extended `GrammarRuleStore` with `NounModifierOrderRule` + `StatusPhraseRule` (and `is_post_nominal`, `status_phrase`, `load_checkpoint_or_{empty,bootstrap}`); routed `generator.rs`, `speech_decoder.rs`, and `discourse.rs` contradiction summaries via `_with_grammar`; made `broca_fallback_draft` (`vocoder_pipeline.rs`) language-neutral; replaced `vocoder_train.rs` EN/PT shard paths with `discover_text_shards_in_dir`; generalized `conceptnet_hydrate.rs` to `hydrate_conceptnet_for_langs` & `hydrate.rs` to `hydrate_openwordnet_lang`; added CBOR-compatible `learned_morphology_suffixes` + `grounded_languages()` in `noema-memory`; generalized `immerse_l3_corpus` cognate bootstrap across all grounded languages + synced MDL suffixes; and upgraded `daemon::shadow_read_text_shards_with_grammar` to use `grammar.match_relation_pattern`.
- **Modular Offline `noema-cli train-language` & Automatic Online Sleep Immersion:**
  - Added `noema-cli train-language --lang <TAG> [--corpus PATH] [--wordnet PATH] [--session DIR] [--out-dir DIR]` updating ONLY modular language JSONs (`grammar_rules_512d.json`, `language_learner_512d.json`, `frame_learner_512d.json` with **zero `.bpk` writes** and read-only session reading unless `--session` is explicit).
  - Added `online_immersion_buffer` (`cap=512`) + `consolidate_online_language_immersion(12)` pre-quarantine inside `CognitiveEngine` sleep consolidation + `SessionMeta` delta tracking (`session.rs`), plus `EngineEvalSnapshot` completeness audit (`sleep_cycles`, `preferred_lang`, clocks, `last_retention_report`, `rim_activation_counts`, `online_immersion_buffer`).
- **Verification Gate:** `0` Clippy warnings (default + `--features mujoco`), **`428/428` default + `434/434` `--features mujoco` tests PASS** (incl. `automatic_online_immersion_triggers_in_sleep_for_unseen_language`, `eval_snapshot_roundtrip_preserves_exact_session_hash`, `eval_runs_cleanly_without_train_dir`), `train-language --lang en` (`21.61 s`) & `--lang pt` (`44.40 s`, zero `.bpk` writes), `l3-immersion-bench --compare` (`23.1% -> 95.0%`), `grammar-sleep-demo` (`6/6`), `discourse-demo` (`5/5`), `curriculum-demo --items-per-source 10` (`8/8` sources), `eval --session data/sessions/live` **`Composite 100.0 / 100.0`** (`0` regressions, `data/sessions/live` + all 12 frozen `.bpk` `sha256` hashes identical).

## Milestone 65c — Eval Diagnostics, DMControl Extension & Visual Corpus Scaling Attempt *(Completed — `D-061`)*
- Suite J ontology diagnostic (relational-path / schema criterion) + leaderboard footprint column + MMLU-Pro (`--full` `10.7%`).
- OpenAI-compatible `POST /v1/chat/completions` and `POST /v1/embeddings` on the zero-GPU `ui` endpoint.
- Extended `noema-mujoco` tasks (`cheetah-run`, `hopper-hop`, `quadruped-walk`; simplified approximate scenes, no published baselines).
- CC3M + Visual Genome loaders (COCO-val dHash de-dup) — Stage-1-only run did **not** improve COCO/SugarCrepe and is confounded; now opt-in with automatic checkpoint backups. Follow-ups logged in `D-061`.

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
