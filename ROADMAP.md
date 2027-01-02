# `neuroaxis` Roadmap — Active Milestones (`M125+` North-Star & Phase 13+ Archive)

> **Active North-Star Direction (`M125`–`M126`, post-`D-131`):** Following completion of `M124-1..7` and aborting the custom `60M` parallel-diffusion LM track (`D-131`), active development pivots to the core brain-like efficiency thesis in [`docs/PLAN_M125_RECURSIVE_ABSTRACTION.md`](docs/PLAN_M125_RECURSIVE_ABSTRACTION.md):
> 1. **Build `ThoughtIR` output FIRST (`M125` Phase 1):** Emit explicit, ToM-unfolded recursive concept trees and pair them with **Option 2** (a strictly decoupled, frozen local `1.5B–4B` dumb mouth: *"render this `ThoughtIR` into fluent prose; add nothing"*) so the brain is immediately debuggable.
> 2. **Close the Recursive Concept & Abstraction Invention Loop (`M125` Phase 2):** Reify learned procedures/schemas as first-class `ConceptId`s, stop flattening traces, run wake-sleep MDL compression + trace rewriting to compose Level-`k+1` abstractions out of Level-`k` concepts, and add `512d` neural recognition guidance + predicate invention.
> 3. **Swap to Dedicated Serial `ThoughtIR → Text` Realizer (`M126`, Target Option 1):** Replace the temporary Option 2 research bridge cleanly behind `ThoughtIrRealizer` with a compact `100M–300M` serial realizer (`~200–600 MiB` RAM, pure phrasing/grammar, zero trivia/reasoning).
> 4. **Explicitly Rejected (Option 3):** Pure symbolic construction grammar will **not** be used as the natural-text output engine.
> 5. **Evaluation Governance:** Every `M125+` milestone is evaluated under the **[5-Pillar Brain Evaluation Charter](docs/EVAL_CHARTER.md)** (skill-acquisition efficiency, external blind benchmarks, strict raw-`ThoughtIR` grading separated from Option 2/Option 1 realizers, and 4-column efficiency reporting).
>
> **Token-Hygiene Policy:** Completed Phases 0–11 (`M0`–`M61` + `M60b`) are archived verbatim in [`docs/archive/ROADMAP_PHASES_0_11.md`](docs/archive/ROADMAP_PHASES_0_11.md). Phases 12–13 (`M62`–`M65c`) are summarised below; their full probe tables live in [`docs/JOURNAL.md`](docs/JOURNAL.md) (`D-056`–`D-061`). Roll finished phases into `docs/archive/` so this file stays compact.
>
> **Companion Roadmaps:** Historical Native Grounded Dialogue Track (`M97`–`M112`, completed in `D-115`; superseded for new text work by `M125`–`M126` `ThoughtIR`) lives in [`docs/ROADMAP_DIALOGUE.md`](docs/ROADMAP_DIALOGUE.md).
>
> **Provenance of the M67+ plan:** `D-062` (2026-12-19) audited the notes in `docs/tmp/` and the five verified reviews in `docs/tmp/reviews/`. Placeholder IDs from those reviews (`AUDIO-n`, `VISION-n`, `CODE-n`, `IO-n`, `DATA-n`, `BRAIN-n`) are mapped to milestones in the table below. Milestone numbers in the raw notes (`M67`, `M69`, `M70`, `M71`) were **not authoritative** and are replaced.
>
> **Contract rules (all planned milestones):** every milestone has *Why / Step 0 (measure first) / Scope / Verification gate / Depends on*. A gate whose absolute target is "set after Step 0" means the target number is **pre-registered in `docs/JOURNAL.md` before any training run**; a gate may never be defined after seeing its result. Every gate also implies: `0` frozen `.bpk` writes (unless explicitly promoted), eval-split isolation (invariant 7), `0` Idle/Sleep leaks, `eval --session data/sessions/live` `Composite 100.0`, the 4 invariant tests, clippy `-D warnings`, no `unwrap`/`expect` in non-test code, additive `#[serde(default)]` schemas (invariant 6). Benchmark numbers quoted below are the **README leaderboard** values (e.g. COCO `R@10 11.7%`, `n=1000` full), not the different-`n` Core Health figure in `ARCHITECTURE.md:210` (`47.0%`).

## Completed Phases Summary (`M0`–`M65c`)

| Phase | Milestones | Key Verified Outcomes |
|---|---|---|
| **0–1** | `M0`–`M9` | Pure-Rust `burn`+Vulkan loop, WordNet+CIFAR grounding, VRAM associative memory, Truncated BPTT JEPA, Top-2 RIMs, EN/PT `SyntacticFrameLearner`, `ActiveInferencePolicy`, open ontology, `DynamicRimPool`, sleep neural plasticity. |
| **2** | `M10`–`M14` | Symmetric per-modality `InputPipeline`/`OutputPipeline`, nameless perceptual induction + sleep unification, endless `CognitiveRuntime`, real perceptual adapters, Broca v2 + Q&A + CBOR v4, `SimWorld2D` + UDP `body-bridge`. |
| **3–4** | `M15`–`M25a` | IEEE CRC32 WAL (`NMW1`) + Quarantine + `SleepRetentionGate`, `NeuroaxisDaemon` + Unix IPC + MCP, permanent `512d` hub + `Sub-JEPA SIGReg`, continuous discourse + multi-hop reasoning, interleaved curricula, physical `ModalityId("time")`, sparse `OutputRouter`, `ElectricalSignalDecoder`, guarded `InnerVoice`, `H=3` quasimetric planner. |
| **5** | `M30`–`M37` | GPU `topk` + `burn/fusion`, 3-plane mono+stereo audio + zero-retrain `swap-encoder`, causally isolated `AffectModule`, read-only `50 Hz` System 1 / System 2 + NMI, zero-GPU Web Cockpit (`neuroaxis ui`), AGM belief revision, `FAIR bAbI` Core-4 `100%`. |
| **6–7** | `M28`–`M29`, `M38`–`M46` | Attract-Repel + ConceptNet 5.7.0 (`82k` concepts), Flickr30k/SpeechCmd NegCLIP, `EngineEvalSnapshot` rollback hygiene, `EpisodeRoles` (`bAbI 99.65%`), 3-plane Text, S2 grammar sleep distillation (`75%` tables retired), AMIE+ schemas + `do()`, `i8` IVF VRAM (`127.8 MiB` @ `250k`), pure-Rust `16 kHz` voice, live soak certification. |
| **8** | `M47`–`M53` | Isolated `neuroaxis-mujoco` DMControl (`662.1/1000`, `walker 784.6 @ 100k`) + 3D physics playground, 3-tier comparative leaderboard (`Suite I`/`J`), `BcResNet` Audio + `Haar-ResSE` Vision + 3-layer Text (`M50`), `LIBERO` + tactile + `V-JEPA` (`M51`), Frontier MCQ + `LongMemEval` (`M52`–`M53`). |
| **9** | `M54`–`M56` | `2-JEPA` split: `JEPA-1` `MOSAIC` CPU nervous system (`ACT` `H=6`, `Director`, `DAgger`, `HIRO`) + `JEPA-2 Core v3` (`12.91M`, `16` slots, recurrent depth `T∈[1..6]`) + `128`-token Plane-1 text scaling (`D-003` closed). |
| **10** | `M57`–`M58b` | Native non-AR `BD3-LM` `TextVocoder` (`ROCm BF16 NorMuon`, `ppl 3.27`, `100%` Plane-3 copy) and Grammar-Masked `CodeVocoder` (`12/12 = 100.0%` strict R1 `pass@1`, Rust+Python only), wired live across `daemon`, `chat`, zero-GPU `ui`, and `14`-tool `mcp`. |
| **11** | `M59`–`M61`, `M60b` | **M59:** Causal-geometric `Core v3` factorization + `StasisGate` (`-99.85%` wall-push hallucination). **M60/M60b:** Active foveated vision (`15.6×` token reduction, `SR-RoPE`, `APT`, `FoveaTer`, `MotionGatedCanvas` `100%`, `small_obj 70.8%`, `SugarCrepe 61.7%` full). **M61:** `EpisodicChapter` + CRC32 `cold_episodes.cborlog` (`0% -> 100%` evicted recall, `50,173`-epoch soak). |
| **12** | `M62`–`M63` | **M62 (`D-056`, `R-097`, `R-114`–`R-122`):** Theory of Mind + `SelfModel` (`tom-bench` overall `42.7% -> 100.0%`; `Type-2 AUROC 0.500 -> 0.872`, `ECE 0.213 -> 0.058`). **M63 (`D-057`, `R-123`–`R-131`):** Scientist Mode + `ProceduralSkillLibrary` (`scientist-bench 33.3% -> 98.6%`, `20.25×` node speedup, Minton pruning `12.90×`). |
| **13** | `M64`–`M65c` | **M64 (`D-058`, `R-132`–`R-141`):** `Desktop60M` `TextVocoder` (`val_ppl 3.27 -> 2.11`), `FastConformer-CTC` speech (`1-CER 76.4%` in `m64-bench` Probe 2; `91.9%` training-time val), Matcha-TTS+Vocos `NeuralVoice` (`MCD 37.95 -> 16.93 dB`, `RTF 0.066`), live camera + `MeRoPE` (`61.1% -> 100.0%`); score `42.9% -> 73.1%`. **M65 (`D-059`, `R-142`–`R-150`):** zero-hardcoded L3 (ES/DE) immersion `23.1% -> 95.0%`, legacy EN/PT tables retired `4/4`. **M65b (`D-060`, `ADR-042`):** physical `data/train/` vs `data/eval/` split, data-driven language stack, `train-language`, automatic online sleep immersion. **M65c (`D-061`):** Suite J ontology diagnostic, MMLU-Pro (`10.7%`), OpenAI-compatible `/v1/*` endpoints, extended DMControl tasks (approximate scenes), CC3M+VG loaders (Stage-1-only run **negative/confounded**, now opt-in; follow-ups become `M73`/`M74`). |

---

## Plan Overview — Placeholder-ID → Milestone Map

| Milestone | Title | Source IDs | Track |
|---|---|---|---|
| `M66` | Detached Visual & Video Imagination Renderer (spec updated) | `VISION-1` | Vision |
| `M67` | Imagination provenance quarantine | `VISION-3` | Vision / Safety |
| `M68` | Compute interoception | `BRAIN-2` | Brain |
| `M69` | Developmental-order ablation | `BRAIN-5` | Brain |
| `M70` | Data-driven code-language registry + `ToolchainSpec` | `CODE-1` | Code |
| `M71` | ATOMIC2020 event-causality ingestion | `DATA-1` | Data |
| `M72` | LoCoMo retrieval-recall eval harness | `DATA-4` | Eval |
| `M73` | Full-recipe CC3M+VG re-run vs Flickr-only control | `VISION-0`, `D-061` follow-up A (`P1`) | Vision |
| `M74` | Visual Genome triple ingestion | `VISION-0b`, `D-061` follow-up B (`P2`) | Vision |
| `M75` | DOCCI compositional A/B | `DATA-2` | Data |
| `M76a`/`M76b`/`M76c` | Licence audit, permissive retrains, starter pack | `D0` | Deployment |
| `M77` | *(optional — deferred to end)* Reactive System-1-only CPU mode | Reactive (README *Planned*) | Deployment |
| `M78` | *(optional — deferred to end)* S1↔S2 transport + split edge/PC demo | Split (README *Planned*) | Deployment |
| `M79` | Speaker identity memory | `AUDIO-1` (+ efference-copy question) | Audio |
| `M80` | Heard-prosody tap (DSP-first, ToM only) | `AUDIO-2` | Audio |
| `M81` | Affect-driven meta-parameter broadcast | `BRAIN-1` | Brain |
| `M82` | Latent imagination replay ("dreaming") | `BRAIN-3` | Brain |
| `M83` | Learning-progress exploration for embodied agents | `BRAIN-4` | Brain |
| `M84` | ESC-50-safe FSD50K audio broadening | `DATA-3` | Data |
| `M85` | Polyglot `CodeVocoder` data + language conditioning | `CODE-2` | Code |
| `M86` | Localized remask from parsed proposal (CDC-style) | `CODE-3` | Code |
| `M87` | Trained expressive prosody in `NeuralVoice` | `AUDIO-3` | Audio |
| `M88` | Speaker-conditioned synthesis & consented imitation | `AUDIO-4` | Audio |
| `M89` | *(folded & superseded by `M149`)* LLM-delegation harness + Lemonade amplification benchmark | coordinator track | Bridges |
| `M90` | *(optional — deferred to end)* Distributed online learning (filtered discovery sharing) | coordinator track | Deployment |
| `M91` | IntPhys 2 surprise probe | `DATA-5` | Eval |
| `M92` | Plane-3 visual detail bypass + reference dropout | `VISION-2` | Vision |
| `M93` | Non-speech sound imagination | `AUDIO-5` | Audio |
| `M94` | Motion-regime LoRA experts & multi-step video rollouts | `VISION-4` | Vision |
| `M95` | *(optional)* Learned context-mask fixation head | `VISION-5` | Vision |
| `M96` | *(optional)* CTC vs TDT head ablation | `IO-1` | Audio / I/O |
| `M113` | Selective re-entrant Mind's Eye/Ear monitor & read-only mental sketchpad | `BRAIN-6` | Vision / Audio |
| `M114` | Source-monitored learning from thought & imagination (hypotheses, graduation, skills, gaps) | `BRAIN-7` | Brain |
| `M115` | Free multi-block `CodeVocoder` (`60M–150M`, `B=8` + `ReMDM` + `M86`) on permissive code scale | `CODE-4` | Code |
| `M116` | Deliberative `JEPA-2` + `InnerVoice` code design, test-trace debugging & skill graduation | `CODE-5` | Code / Brain |
| `M117` | Audio dual-stream split (Speech + Environmental `BYOL-A`/`HTS-AT-Tiny`) & VAD/entropy gate | `AUDIO-6` | Audio |
| `M118` | Text multi-view encoders: `64d` ColBERT late-interaction sense head + sparse byte-trigram RRF | `TEXT-1` | Text / Memory |
| `M119` | Multi-encoder fusion hygiene (`RMSNorm` + `α_k` gains, branch dropout, `z_shared`/`z_private`) | `BRAIN-8` | Brain / Multimodal |
| `M120` | Compact vision dual-tower (Spatial `I-JEPA` + Semantic `SigLIP` loss) & opt-in `swap-encoder` plug-in | `VISION-6` | Vision |
| `M121` | Synchronized tri-modal pre-training (Video + Sound + Text shards, 4-loss sync, modality dropout) | `DATA-6` | Multimodal / Data |
| `M122` | Unified v1.0 clean reboot (end-to-end permissive from-scratch retrain & fresh seed mind) | `REBOOT` | Deployment / Full Stack |
| `M123` | Post-reboot remediation, architecture closure & legacy `vision_encoder_512d` retirement *(done, `D-128`)* | `REBOOT-2` | Full Stack |
| `M124` | Honest fluency gate, 10-ch `OutputRouter`, live `SpatialTemporalPredictor` & Invariant 1 cleanup *(M124-1..7 done, `D-129`–`D-131`; custom 60M LM track aborted)* | `CLOSURE` | Full Stack |
| `M125` | **`ThoughtIR`-first output + Option 2 local dumb-mouth debugger → Recursive Concept & Abstraction Invention Loop** *(Active North-Star)* | `BRAIN-9` | Brain / Output |
| `M126` | **Option 1: Dedicated `136.5M` serial `ThoughtIR → Text` neural realizer** *(Completed — 12/12 Gates PASS, `D-159`)* | `IO-2` | Output |
| `M129j` | **Pure-CPU `ConceptARC` closure: execution-guided `JEPA-2` search, multi-step subgoal factoring & 4 universal micro-atoms** *(Completed — Honest Charter Partial, `D-156`)* | `BRAIN-10` | Brain / Visual |
| `M129k` | **Pure-CPU Associative-Memory, Modern-Hopfield & Hebbian Spreading-Activation `ConceptExpr` search (`ConceptARC` `>= 45% / 50%` closure, [`docs/PLAN_M129K_ASSOCIATIVE_MEMORY_SEARCH.md`](docs/PLAN_M129K_ASSOCIATIVE_MEMORY_SEARCH.md))** *(Completed — `D-168`/`D-169`, `38.8%/44.2%` & `49.2%/55.8%`)* | `BRAIN-12` | Brain / Memory / Visual |
| `M134` | **Brain-like code perception (Language-Zero Structural Eye), `CodeEditIR` via `136.5M` realizer & full legacy `TextVocoder`/`CodeVocoder` deletion** *(Completed — ALL Gates PASS, `D-160`)* | `CODE-6` | Code / Output |
| `M136` | **Two-Stream Modular Dorsal-3D Vision: hybrid monocular depth (`1/Z`), learned 6-DoF ego-motion, 3D `(x,y,z)` object-file physics & redundant 2D `temporal_vision` sunset (Ventral/Fovea/Imagination untouched)** *(Completed — Honest Charter Partial, `D-162`; `M136b` photorealistic scale-up active)* | `VISION-7` | Vision / Physics |
| `M137` | **Zero-dictionary abstract induction, cross-domain analogy, sleep unification `ConceptProgram` remapping & live `JEPA-1` reflex auto-dispatch** *(Completed — `D-161`)* | `BRAIN-11` | Brain / Language |
| `M138` | **Conversational `SpeakIntent` v2, Pointer-Copy Gate, `136.5M` `M138-v5` promotion, `GrammarRuleStore` pragmatic cues, live `CodeBrain`/skill graduation, re-entrant `InnerVoice` & sleep `RealizerLoraPack` consolidation** *(Completed — ALL Gates PASS, `D-163`–`D-166`)* | `IO-3` | Output / Runtime |
| `M139` | **End-to-end video concept abstraction (`VideoTrajectoryProgramHost`), Dorsal-3D scale-up (un-collapsed `K=16` 3D slots, `k=1..3` rollout VoE, `85.8%` `m139_voe_dev`), `5–6×` batched Vulkan eval & live loop closure** *(Completed — `M139-0/1/2/5-Wiring` PASS; `M139-4` blind `IntPhys 2` & 2D sunset Honest Partial → `M142-2`, `D-167`/`D-170`, [`docs/PLAN_M139_VIDEO_CONCEPT_ABSTRACTION.md`](docs/PLAN_M139_VIDEO_CONCEPT_ABSTRACTION.md))* | `VISION-8` | Vision / Physics / Brain |
| `M140` | **Live runtime wiring, polyglot `CodeRealizerPipeline`, metadata-driven `AudioMonitorEncoder`, emergent/re-entrant `InnerVoice` steering, grounded analogies, `M62` epistemic abstractions & OOD-gated live `JEPA-1` reflex closure** *(Completed — `D-171`, [`docs/PLAN_M140_RUNTIME_AND_ABSTRACTION_CLOSURE.md`](docs/PLAN_M140_RUNTIME_AND_ABSTRACTION_CLOSURE.md))* | `CLOSURE-2` | Full Stack / Runtime |
| `M141` | **Learned Visual Object-Files ↔ `ConceptExpr` Hopfield pure-delta bridge (`128..396` soft-attention object-file deltas, live `M139` 3D↔2D kinematic bridge, bottom-up `Precedes` seeding, CBOR-v4 Wake episodic case bank & `512d` effects, [`docs/PLAN_M141_OBJECT_FILE_HOPFIELD_BRIDGE.md`](docs/PLAN_M141_OBJECT_FILE_HOPFIELD_BRIDGE.md))** *(Completed — Honest Charter Partial on `ConceptARC` `45%/50%`, `D-172`)* | `BRAIN-13` | Brain / Vision |
| `M142` | **Permissive sensory pre-training scale-up: `M142-1` `gl16` Sound Imagination (`esc50_k1=0.8034`), `M142-2c` `Looped ConvNeXt V2 s2v3` + `VisionBind` + `Imagination` + `Dorsal-3D` (`53.6%` blind `IntPhys 2 Main`), `M142-3` `WiC` honest negative (`D-174`–`D-176`); `M142-2d` active (`R-379` CWM 1-slot contingency, `>= 60.0%` blind sunset gate)** | `DATA-7` | Audio / Vision / Text |
| `M143` | **Same-modality Stiefel Procrustes (`R-376`), `KnOTS`+`TIES` prose/guardrail LoRA merge (`R-377`), `MouthCycleMonitor` + `dialogue-stress`, and likelihood-locked `Antidoom` FTPO (`R-378`, `CF-Parity == 100.0%`)** ([`docs/PLAN_M143_MOUTH_AND_GEOMETRY_UPGRADE.md`](docs/PLAN_M143_MOUTH_AND_GEOMETRY_UPGRADE.md)) *(Completed — `D-177`–`D-180`)* | `IO-4` | Geometry / Output |
| `M144` | **3-Way Denoised & Afterstate-Chance Embodied World Model (`R-380`, `R-387`–`R-393`: `0..8` Ctrl Afterstate + `LAOM`-guarded `ORIGIN-0` IDM, `8..16` Exog Chance $z=(k,\xi)$, online VIB on `NullSinkPatchAdapter` clutter; delete `StasisGateModule`; Hopfield-snapped CVaR batched `H=3..8` geodesic CEM + `M145` contingency trees)** ([`docs/PLAN_M143_MOUTH_AND_GEOMETRY_UPGRADE.md`](docs/PLAN_M143_MOUTH_AND_GEOMETRY_UPGRADE.md)) *(Planned)* | `WORLD-2` | Embodied / Planning |
| `M145` | **Hydra $K=4$ `CognitiveBlackboard` deliberation (`R-381` `MAST`: zero soft peer chatter, oracle-verified typed states, shared canonical state-hash dedup)** ([`docs/PLAN_M143_MOUTH_AND_GEOMETRY_UPGRADE.md`](docs/PLAN_M143_MOUTH_AND_GEOMETRY_UPGRADE.md)) *(Completed — `D-183`)* | `BRAIN-14` | Reasoning / Search |
| `M146` | **Sensory v2 clean hub break: 6L `16k`-BPE RoPE `ContextualTextEncoder v2` (delete hash v1 & `SenseHead`), `ARO`-hardened `120k–180k` Vision (`R-383`), `T-CLAP`-hardened `HTS-AT-Tiny v2` (`R-384`), clean downstream v2 `512d` hub cutover + `Core v3` 1-NFE Mixture-Engression $z=(k,\xi)$ Coda & aleatoric/epistemic split (`R-388`–`R-393`)** ([`docs/PLAN_M146_SENSORY_V2_CLEAN_BREAK.md`](docs/PLAN_M146_SENSORY_V2_CLEAN_BREAK.md)) *(In Progress)* | `DATA-8` | Multimodal / Hub |
| `M147` | **Hybrid symbolic induction + leave-one-demo-out verified amortized in-context object-file transducer (`R-382` drops 2-demo gradient TTT; delete `134`-op `OgOp`)** ([`docs/PLAN_M147_NEURAL_VISUAL_TRANSDUCER.md`](docs/PLAN_M147_NEURAL_VISUAL_TRANSDUCER.md)) *(Planned)* | `BRAIN-15` | Visual / Reasoning |
| `M148` | **Context-only `SemanticCategory::Abstract` with `Hyponym`-concreteness veto (`R-385`) + unified `ConceptProgramLibrary` & counterfactual twin-episode `Stitch` admission (`R-386`) + `bench social-abstract`** ([`docs/PLAN_M148_ABSTRACT_AND_SOCIAL_CONCEPTS.md`](docs/PLAN_M148_ABSTRACT_AND_SOCIAL_CONCEPTS.md)) *(Completed — `D-181`–`D-182`)* | `BRAIN-16` | Language / Social |
| `M149` | **Dynamic Agent-Harness Plug-In (`T3 Code` `neuroaxis-cli acp` + outbound `McpProgramHost` + OpenAI `tool_calls`), Plane-3 `ToolSchemaBank`, emergent `ConceptExpr` workflows (`M148-2` twin-gated `Stitch` + `M128-3` `v1->v2` self-healing), `realizer_lora_toolcall.bpk` (`Tool-Jabber-Parity == 100%`), and `M146-4`-gated epistemic `search_web`/`delegate_task` with Sleep Unplugging (`>= 70%` delegation decay; subsumes `M89`)** ([`docs/PLAN_M149_DYNAMIC_HARNESS_AND_TOOL_LEARNING.md`](docs/PLAN_M149_DYNAMIC_HARNESS_AND_TOOL_LEARNING.md)) *(Planned)* | `BRIDGE-1` / `CODE-7` | Bridges / Agents / Code |
| `M150` | **Self-Hosting & Guarded Recursive Self-Improvement (Seed-AI Ladder on `neuroaxis`): transitive `LicenseProvenanceTier` online-distillation firewall, two-body history-stripped `CandidateWorktreeSandbox` + Strix Halo `CargoBuildMutex` + out-of-process `Ring0Referee` (`ImpossiblePatch` `cheating_rate == 0.0%`, `R-403`), Pareto `SelfImprovementArchive` (`R-401`), and 4-rung `delegation = OFF` (`delegated_calls == 0`) ladder (`M150-1` 7-crate self-repair, `M150-2` bit-exact CPU hot-path optimization, `M150-3` `M63`/`M131` `Dev -> Blind-Val` causal ablation scientist with AGM retraction, `M150-4` human-gated `>= 2`-Pillar Seed-AI upgrade; `R-400`–`R-404`)** ([`docs/PLAN_M150_GUARDED_SELF_IMPROVEMENT.md`](docs/PLAN_M150_GUARDED_SELF_IMPROVEMENT.md)) *(Planned)* | `BRAIN-17` / `CODE-8` | Self-Hosting / RSI / Safety |

Numbering is a dependency order **except** that `M66` (pre-existing number) depends on `M67`, and `M91`/`M92`/`M93` depend on `M66`; see the DAG.

## Dependency DAG

```mermaid
flowchart TD
  subgraph PP["Permissive pack track (primary)"]
    M76a["M76a licence and lineage audit"]
    M76b["M76b permissive-only retrains"]
    M122["M122 v1.0 clean permissive from-scratch reboot"]
    M76c["M76c pack builder + manifest"]
  end
  subgraph V["Vision track"]
    M73["M73 full-recipe CC3M+VG vs control"]
    M74["M74 VG triple ingestion"]
    M75["M75 DOCCI A/B"]
    M67["M67 is_imagination quarantine"]
    M66["M66 Imagination Renderer (P1 + P2 arms)"]
    M92["M92 Plane-3 detail bypass"]
    M94["M94 motion-regime LoRA & video rollouts"]
    M95["M95 fixation mask head (optional)"]
    M113["M113 selective Mind's Eye/Ear monitor & sketchpad"]
    M120["M120 compact I-JEPA + SigLIP vision dual-tower"]
    M136["M136 Two-Stream Dorsal 3D Depth/Pose + 3D Slots + temporal_vision Sunset"]
  end
  subgraph B["Brain track"]
    M68["M68 compute interoception"]
    M69["M69 developmental-order ablation"]
    M81["M81 affect meta-parameters"]
    M82["M82 latent imagination replay"]
    M83["M83 learning-progress exploration"]
    M114["M114 source-monitored learning from thought"]
    M118["M118 64d ColBERT sense + sparse RRF"]
    M119["M119 fusion hygiene (RMSNorm, dropout, shared/private)"]
    M125["M125 ThoughtIR + Option 2 debugger -> Recursive Concept/Abstraction Loop"]
    M126["M126 Option 1: 100M-300M Serial ThoughtIR-to-Text Realizer"]
    M129j["M129j ConceptARC Closure: Execution-Guided JEPA-2 + Subgoals + 25 Micro-Atoms"]
    M129k["M129k AssociativeMemory + Modern Hopfield + Hebbian Spreading Search"]
  end
  subgraph C["Code and I/O track"]
    M70["M70 CodeLang registry + ToolchainSpec"]
    M85["M85 polyglot CodeVocoder data"]
    M86["M86 localized remask (CDC-style)"]
    M96["M96 CTC vs TDT (optional)"]
    M115["M115 free multi-block CodeVocoder (60M-150M permissive)"]
    M116["M116 JEPA-2 + InnerVoice code design & test-trace debug"]
    M134["M134 Language-Zero Code Eye + CodeEditIR 136.5M + Vocoder Sunset"]
    M150["M150 Guarded RSI & Self-Hosting Ladder (Ring-0 Referee, delegation=OFF)"]
  end
  subgraph A["Audio track"]
    M79["M79 speaker identity memory"]
    M80["M80 heard-prosody tap"]
    M87["M87 trained expressive prosody"]
    M88["M88 speaker-conditioned synthesis and imitation"]
    M93["M93 sound imagination"]
    M117["M117 dual-stream audio + VAD/entropy gate"]
  end
  subgraph D["Data and eval track"]
    M71["M71 ATOMIC2020"]
    M72["M72 LoCoMo harness"]
    M84["M84 FSD50K (ESC-50-safe)"]
    M91["M91 IntPhys 2 probe"]
    M121["M121 tri-modal Video+Sound+Text sync pretraining"]
  end
  subgraph P["Deployment and bridges track"]
    M77["M77 Reactive S1-only"]
    M78["M78 S1-S2 transport + split demo"]
    M90["M90 distributed online learning"]
    M89["M89 LLM delegation (folded into M149)"]
    M149["M149 Dynamic Harness (ACP/MCP/OpenAI) + Tool Learning + Sleep Unplugging"]
  end
  M76a --> M76b
  M76b --> M76c
  M76a --> M73
  M73 --> M74
  M73 --> M75
  M73 --> M76b
  M73 -.->|"encoder quality"| M66
  M67 --> M66
  M66 --> M92
  M67 --> M92
  M92 --> M94
  M73 --> M95
  M66 --> M91
  M66 --> M93
  M67 --> M113
  M92 --> M113
  M93 --> M113
  M94 --> M113
  M68 --> M81
  M81 -.->|"optional ratio"| M82
  M67 --> M82
  M67 --> M114
  M82 --> M114
  M113 --> M114
  M85 --> M115
  M86 --> M115
  M115 --> M116
  M114 --> M116
  M84 --> M117
  M72 --> M118
  M117 --> M119
  M118 --> M119
  M73 --> M120
  M76a --> M120
  M120 --> M119
  M120 -.-> M76b
  M117 --> M121
  M118 --> M121
  M119 --> M121
  M120 --> M121
  M121 -.-> M91
  M121 -.-> M76b
  M121 --> M122
  M116 --> M122
  M93 --> M122
  M94 --> M122
  M122 --> M76c
  M114 --> M125
  M122 --> M125
  M125 --> M126
  M125 --> M134
  M116 --> M134
  M126 --> M134
  M126 -.-> M76c
  M134 -.-> M76c
  M125 --> M129j
  M129j --> M129k
  M120 --> M136
  M119 --> M136
  M136 -.-> M91
  M136 -.-> M66
  M136 -.-> M76c
  M136 --> M142d["M142-2d Dorsal-3D + 2D Sunset"]
  M142d --> M146["M146 Sensory v2 Clean Hub Break"]
  M143["M143 Procrustes + KnOTS + FTPO"] --> M146
  M145["M145 Hydra K=4 Blackboard"] --> M147["M147 Hybrid Induction + Transducer"]
  M142d --> M147
  M146 --> M144["M144 3-Way Denoised VIB + CEM"]
  M134 --> M149
  M143 --> M149
  M145 --> M149
  M148["M148 Abstract + Counterfactual Social"] --> M149
  M146 -->|"M146-4 epistemic_ignorance"| M149
  M89 -.->|"subsumed by"| M149
  M146 --> M76c
  M144 --> M76c
  M147 --> M76c
  M148 --> M76c
  M149 --> M76c
  M134 --> M150
  M145 --> M150
  M148 --> M150
  M149 --> M150
  M150 -.->|"M150-0 taint firewall"| M76c
  M70 --> M85
  M70 --> M86
  M85 --> M86
  M85 -.->|"measure first"| M96
  M79 --> M80
  M79 --> M87
  M79 --> M88
  M87 --> M88
  M77 --> M78
  M78 --> M90
  M67 --> M90
  M68 -.->|"optional"| M77
```

---

## Milestone 66 — Detached Visual & Video "Imagination Renderer" (`D-JEPA` Conditional Flow-Matching Decoder) *(Implemented & A/B Verified — Arm B Winner; Opt-In — `D-071`, `D-072`)*
- **Why:** Complete the final native multimodal output channel (`Text` + `Code` + `Voice` + `Motor` + **`Vision/Video`**) so `JEPA-2`'s latent concept imagery and multi-step physics rollouts (`LIBERO`, `MuJoCo`, `SimWorld2D`, `COCO`) can be visually rendered and inspected live.
- **Step 0 — Measure-First Baseline (`m66-bench --baseline`, new CLI):** latent-to-pixel cycle consistency (`cos(VisionEncoder512(render(z)), z)`; **already in the spec**, not a new idea), PSNR/SSIM on held-out `COCO val`/`LIBERO`/`SimWorld2D` frames, `Orbia`-style (`R-113`) 3-axis revisit-persistence & cross-view consistency, per-frame latency/VRAM. Baselines must include **trivial renderers** (mean image, nearest-neighbour retrieval render) so "beats baseline" is meaningful. Record the vision-encoder quality at the time (COCO `R@1 ≈ 1.7%`) because the cycle gate is only as discriminative as the encoder (see `M73`).
- **Scope:** Detached `~10–15M` pixel-space Rectified-Flow velocity-prediction decoder (`R-009`, `R-099`, `R-205`, uniform `t ∈ [0, 1]`, singularity-free Euler; `x`-pred + logit-normal `t` `R-157`/`R-206` ablated and replaced due to UNet skip-connection shortcut in `D-072`; MeanFlow `R-208` noted as JVP-blocked counterpoint in `burn`, Shortcut Models `R-207` as optional few-step follow-up), strictly outside `JEPA-2`'s autodiff graph (stop-gradient; assert `0` frozen `.bpk` writes), trained via `neuroaxis-cli train imagination --arm a|b` on `ROCm`, behind `DecoderRegistry` (`ImaginationRoutedDecoder`, opt-in). Verified adaptations from the vision review: **two conditioning arms** — (A) Plane-1 `512d` slots only (`11.26M`); (B) Plane-1 + a **read-only Plane-2 spatial tap** (`forward_with_spatial_map` → `[B,320,8,8]`, `11.36M`, `neural_encoders.rs:400-412`). Incorporates the `D-054` audit items: `Atlas` keyframe rollouts (`R-106`), `Self Forcing` (`R-107`), `MeRoPE` (`R-109`), `GenRec` reconstruct-vs-generate (`R-111`), `RoGe` implicit conditioning (`R-111`). **Out of scope here:** Plane-3 detail bypass and reference dropout (`M92`), LoRA regime experts (`M94`). Guardrail (`D-062`): never add information-bottleneck/KL penalties on `Core v3` slots or EMA targets (`R-151`). Training/eval data: Flickr30k train + `SimWorld2D::default_arena` only; `COCO val` (`n=100`) & `SimWorld2D::detour_arena` (`n=32`) held out for eval; never `COCO test`, `SugarCrepe`, or `ESC-50` Fold 5. Rendered frames are tagged `is_imagination = true` (`M67`).
- **Outcome (`D-072`, 320-step `ROCm/HIP f32` controlled A/B):** Arm B (`Plane1PlusSpatialTap`) decisively beat Arm A across every metric (`COCO`: `cycle_cos 0.5762` vs `0.3282` [`+0.2480`], `PSNR 13.43` vs `9.93 dB` [`+3.50 dB`], `SSIM 0.0947` vs `0.0365` [`+0.0582`], `Orbia_revisit 0.8556` vs `0.6573`), clearing all Arm B > Arm A `D-071` gates; on `SimWorld2D`, Arm B beat `trivial_mean` on both `cycle_cos` (`0.7398` vs `0.6021`) and `PSNR` (`20.94` vs `19.80 dB`). `frozen_hashes_unchanged = true` (`0` frozen `.bpk` writes), `~199 ms/frame`, `is_imagination = true` quarantined (`M67`). Kept opt-in pending longer-budget / EMA / perceptual-loss training to clear the remaining `COCO` vs `trivial_mean` `PSNR` (`+1.79` vs `+2.0 dB` target) and `SSIM` (`0.0947` vs `0.1835`) margins.
- **Verification Gate:** Arm B > Arm A on cycle cosine **and** PSNR/SSIM (PASS); `0` frozen-checkpoint writes (PASS); `0` imagination ticks writing to memory/replay (`M67` PASS); `COCO` vs `trivial_mean` `cycle_cos` (`+0.5182` PASS), `PSNR` (`-0.21 dB` shy at 320 steps) & `SSIM` follow-up tracked in `D-072`.
- **Depends on:** `M67` (provenance quarantine, done); `M73` recommended (encoder quality). **Cost:** ~13 min/arm `f32` pilot on `rocm-dev`.

---

## Phase 14: Housekeeping Measurements, Vision Corpus & Provenance (`M67`–`M76c`)

Permissive-first (`D-067`): the publishable pack is the primary track.

### Milestone 67 — Imagination Provenance Quarantine *(Completed — `D-070`)*
- **Why:** Rendered imagery re-encoded by the vision tower must not become "perception" (invariant 7; the `M66` gate "0 Idle/Sleep leaks").
- **Status:** Completed (`D-070`). Added `#[serde(default)] is_imagination: bool` to `SensoryFrame` (with `.with_imagination(bool)`) and `EpochTelemetry`, propagated to `mcp.rs`, `web_cockpit.rs`, and `neuroaxis-inspector` (`[IMAGINATION]` badge). Quarantined imagined frames strictly read-only in `engine.rs` (skip `process_perceptual_frame_with_vram`, adapter observations, and all Hebbian/Hopfield/episode/JEPA/plasticity/System-1 write sites; read-only `memory.recall`), and blocked echo loops in `daemon.rs`/`inner_voice.rs`.
- **Verification gate:** `m67_imagination_provenance_quarantine_zero_leaks_1000_epochs` PASS (Step-0 leak proof + `0` concept/synapse/relation/episode leaks over 1,000 epochs w/ 50 imagined frames + serde default); 4 invariant tests PASS; `clippy` clean; `eval --compare` `Composite 100.0`, `0` regressions.
- **Depends on:** none. **Cost:** CPU only, zero `.bpk` writes.

### Milestone 68 — Compute Interoception (resource state as affect input) *(Completed — `D-073`)*
- **Why:** `AffectSignals` (`affect.rs:73-83`) had no compute/resource input; real overload (VRAM, latency, queue) was invisible to `AffectModule`. Grounded in `R-210` (Sennesh et al. 2022), `R-211` (Keramati & Gutkin 2014), and `R-212` (Grimbly et al. 2026).
- **Status:** Completed (`D-073`). Added additive `#[serde(default)] resource_pressure: f32` to `AffectSignals`/`AffectSnapshot` and pure `compute_resource_pressure(...)` in `neuroaxis-core::affect`, feeding `stimulation_drive` and awake fatigue buildup while preserving unconditional sleep recovery (preventing persistent-footprint starvation loops). Wired `resource_pressure_ema` in `CognitiveEngine`, internal `RuntimeCommand::SetResourcePressure`, and live telemetry in `daemon.rs` (`sync_daemon_system1_and_nmis`), deferring heavy study jobs when `overload_pain > 0.25 || fatigue > 0.82`. No new `.bpk`, zero breaking IPC changes.
- **Verification gate:** `0` regressions; `m68_resource_pressure_raises_fatigue_and_overload_without_starving_sleep` (`5,000`-epoch soak PASS, no pain-loop starvation), `m68_affect_signals_serde_default_backwards_compatible` PASS, `m68_synthetic_oom_pressure_defers_study_job` PASS; affect causal-isolation tests green; `clippy` clean.
- **Depends on:** none. **Cost:** CPU only, zero `.bpk` writes.

### Milestone 69 — Developmental-Order Ablation *(Completed — `D-077`)*
- **Why:** The literature disagrees on "starting small" (`R-195` vs `R-196`); measure instead of assuming.
- **Status:** Completed (`D-077`). Added optional `--order default|simple-first|shuffled` and `--seed` flags to `train language` and `bench l3` (`SentenceOrder` + `reorder_sentences` in `neuroaxis-workspace`, zero `.bpk` writes, product default unchanged). Controlled A/B on identical sentence pools/budgets showed `simple-first` at `95.0%` overall on `bench l3` (`ES` `94.0%`, `DE` `94.0%`) vs `shuffled` 3-seed mean `96.1%` (`ES` `96.0%`, `DE` `94.7%`; `-1.1 pp` macro) and `default` `95.0%–95.8%`. Fails the pre-stated `>= +3 pp` on `>= 2` languages gate (corroborating `R-196` Rohde & Plaut 1999); product default stays `SentenceOrder::Default`.
- **Verification gate:** per-probe `l3-immersion-bench` deltas and `train language --lang pt|es|de` metrics recorded in `D-077`; `m69_reorder_sentences_preserves_multiset_and_determinism` PASS; `clippy` and full workspace tests green.
- **Depends on:** none. **Cost:** CPU only, zero `.bpk` writes.

### Milestone 70 — Data-Driven Code-Language Registry + `ToolchainSpec` Verifier *(Completed — `D-078`)*
- **Why:** `CodeLang` was a closed 2-variant enum (`code_grammar.rs:17`) and `SandboxedCodeVerifier` hardcoded `rustc`/`python3` (`code_vocoder_pipeline.rs:116-195`), against invariant 1. The `SandboxedCommandExecutor`/`CommandPolicy` allowlist already existed (`reasoning.rs:2353`).
- **Status:** Completed (`D-078`). Added `ToolchainSpec`, `CodeLangSpec`, `CodeLangRegistry`, and a zero-dependency bounded-backtracking diagnostic regex matcher (`crates/neuroaxis-grounding/src/code_lang_spec.rs`), kept `CodeLang` as a thin bootstrap alias, refactored `code_grammar.rs` (`locate_failing_line_span_with_spec`, `auto_mask_failing_line_with_spec`, `validate_scoped_syntax_with_spec`, `compile_ast_template_with_spec`) and `SandboxedCodeVerifier::new_from_specs` / `verify_with_spec` (`code_vocoder_pipeline.rs`) to be fully spec-driven (explicit per-toolchain allowlist, shell binaries blocked, parse-only languages zero-subprocess), and added `config/code_langs.json` (`rust`, `python`, `typescript` via `node` v26.12.0, `javascript`, `go`, and parse/validate-only `html`/`css`).
- **Verification gate:** Step 0 recorded (`demo code-synth 12/12`, `3` + `2` unit tests); all existing tests unchanged; `demo code-synth` stays **`12/12 (100.0%)`** strict R1 `pass@1`; **TypeScript (`node` v26.12.0)** round-trips verify → locate failing line → auto-mask from JSON with zero Rust source changes (`m70_typescript_json_spec_roundtrip_verify_and_locate_failing_line_via_node` PASS); unlisted toolchains and shells rejected by allowlist (`m70_unlisted_toolchain_and_shells_rejected_by_allowlist` PASS); `clippy` clean; `456/456` workspace tests PASS.
- **Depends on:** none. **Cost:** CPU only, zero `.bpk` writes.

### Milestone 71 — ATOMIC2020 Event-Causality Ingestion *(Completed — Negative/Null Result, Opt-In — `D-079`)*
- **Why:** Suite J weak spot (PIQA `55.4`, CSQA `26.9`, ARC-C `19.2`) may reflect taxonomic-only memory (`R-180` adds if-then event/social relations). Counterpoint (`R-220`–`R-222`): ATOMIC overlaps ConceptNet and is mostly social inference, so PIQA gain is uncertain.
- **Status:** Completed (`D-079`). Added train-split-only ATOMIC2020 downloader (`scripts/download_train_data.sh --atomic2020-only`), streaming reader + `EvalLeakIndex` (`data/eval/{piqa,csqa,arc}` 5-gram/exact dedup, `crates/neuroaxis-ingest/src/atomic2020.rs`), data-driven typed-relation hydration (`crates/neuroaxis-grounding/src/atomic2020_hydrate.rs`), opt-in `PlausibilityScorer` ATOMIC2020 triplets (`max_atomic2020 = 0` default, automatic `.bpk`/`.cbor` backups), and `neuroaxis-cli memory ingest-atomic2020 [--audit-only]`. Controlled A/B (`300,293` train rows, `2,177` eval overlaps dropped, `0` eval items ingested, `1,211` ConceptNet overlaps, `78,976` new relations, `84.7s` plausibility refresh) lifted CSQA (`27.6% -> 28.4%`, `+0.8 pp`) and WiC (`57.21% -> 57.52%`), but regressed PIQA (`52.8% -> 51.6%`, `-1.2 pp`) and Suite J Macro (`32.7% -> 31.9%`, `-0.8 pp`), corroborating counterpoints `R-220`–`R-222`. Reverted live `memory.cbor` and `plausibility_512d.bpk` from backup (`README.md` unchanged); tooling kept opt-in.
- **Verification gate:** dedup log `0` overlapping eval items (`2,177` dropped); `Composite 100.0 / 100.0`; `0` frozen hash changes after revert; `clippy` clean; full workspace tests PASS (`+3` new M71 unit tests).
- **Depends on:** none. **Cost:** ~85s host GPU, `< 1 GiB`, `14.5 MB` download.

### Milestone 72 — LoCoMo Retrieval-Recall Harness (eval only) *(Completed — `D-069`)*
- **Why:** Second long-term-memory yardstick beside `LongMemEval` (`R@5 81.3%`); `R-183`.
- **Status:** Completed (`D-069`). `data/eval/locomo/locomo10.json` (`CC BY-NC 4.0`, eval-only, `10` convs / `1,986` QA items; `4` skipped with empty evidence/text). Strictly read-only LLM-free evidence-turn recall@k: **`R@1 29.5%`, `R@5 51.4%`, `R@10 58.4%`, `Full@5 41.1%`** (`n=1,536` non-adv; `1h 42.2%`, `temp 57.9%`, `open 21.7%`, `mh 55.3%`, `adv 52.5%`). Session hash identical before/after (`a088c231…`). Answer-key label-error caveat noted in README (GitHub Issue #30).
- **Depends on:** none. **Cost:** CPU, read-only.

### Milestone 73 — Full-Recipe CC3M+VG Re-run vs Flickr-Only Control *(Completed — Negative / Null Result, Frozen Weights Kept — `D-087`)*
- **Why:** The only large-corpus vision run was Stage-1-only, skipped M28 NegCLIP co-alignment, overwrote the old checkpoint, and is confounded (COCO `R@1 1.90 -> 1.70`, SugarCrepe `61.66 -> 61.17`). Encoder quality bounds `M66`'s cycle gate.
- **Status:** Completed (`D-087`). Verified `MM-LeJEPA` (`arXiv:2610.24681`, `R-253`). Added `--seed`, `--vision-corpus auto|permissive|flickr`, `--reuse-audio`, `--out-dir` (`train encoders`), and `--checkpoints-dir` (`eval`). Raw VG images were removed during `D-067` cleanup (`docs/DATA_LICENSES.md` §5.4), so VG image pairs = `0` (`region_descriptions.json` reserved for `M74`). Controlled 2-seed (`42`, `108`) full-recipe GPU A/B (`16` Stage-1 + `8` Stage-2 co-align epochs, `--reuse-audio`, `COCO val2017` dHash dedup, `rollbacks=0`, `quar_leaks=0`, `Composite 100.0`):
  - **Step-0 Frozen:** COCO `R@1 1.80% / R@5 7.30% / R@10 11.70%`, SugarCrepe `60.88%`, ESC-50 `64.50%`, SpeechCmd `93.08%`.
  - **Arm B (Permissive: `PD12M+Open Images` → `DOCCI+5k`, mean):** COCO `R@1 1.30% / R@5 4.90% / R@10 8.60%`, SugarCrepe `57.58%`, ESC-50 `60.63%`, SpeechCmd `91.97%` (*below margin on both seeds; triggers `M76b` wall rule*).
  - **Arm A (Flickr30k Control, mean):** COCO `R@1 2.10% / R@5 6.90% / R@10 11.60%`, SugarCrepe `61.21%`, ESC-50 `59.88%`, SpeechCmd `92.35%`.
  - **Arm C (Research-Tier: `Flickr30k+25k CC3M`, mean):** COCO `R@1 1.90% / R@5 6.30% / R@10 10.35%`, SugarCrepe `61.27%`, ESC-50 `59.88%`, SpeechCmd `92.27%` (*no gain over Arm A; `-0.60 pp` COCO `R@5`, `-1.25 pp` `R@10`, `-4.62 pp` ESC-50 vs Step-0*).
  - All candidate checkpoints saved under `data/checkpoints_research/m73_arm_{a,b,c}_s{42,108}/`. Frozen `data/checkpoints/` SHA-256 hashes verified unchanged (`fada859f…`, `d3939c3f…`, `78d36da2…`); `README.md` leaderboard unchanged.
- **Verification gate:** `clippy` clean; full workspace tests PASS (`+2` new `m73_` tests); `eval --session data/sessions/live` `Composite 100.0`.
- **Depends on:** `M76a`. **Cost:** ~3.7 GPU-h total (6 runs across 3 arms × 2 seeds on `rocm-dev`).

### Milestone 74 — Visual Genome Triple Ingestion *(Completed — `D-088`)*
- **Why:** Relational grounding for SugarCrepe/`spatial_rel` without new weights.
- **Status:** Completed (`D-088`). Added `--vg-triples-only` to `scripts/download_train_data.sh` (CC BY 4.0 `image_data.json`, `relationships.json`, `attributes.json`), streaming parser + `COCO val2017` `coco_id`/dHash exclusion + `EvalLeakIndex` dedup (`crates/neuroaxis-ingest/src/visual_genome.rs`), zero-hardcoded bootstrapped prototype hydration (`crates/neuroaxis-grounding/src/visual_genome_hydrate.rs`), and CLI `neuroaxis-cli memory ingest-vg [--audit-only] [--dry-run]`.
- **Outcome (`13.60s` ingest → full A/B eval vs Step-0):** excluded `2,186` `COCO val2017` images (`raw VG images absent` for dHash) and `2,208` rel / `1,578` attr `EvalLeakIndex` overlaps; learned `10` relation-kind prototypes (`1,766 / 28,970` predicates bound; `attributes.json -> HasProperty cos=0.650`, `'on'/'in'/'on a'/'next to'/'sitting on' -> LocatedIn`). Added **`+32,568`** edges (`658,926 -> 691,494`), **`0` new concepts** (`81,680`), **`VRAM_idx 45.87 MiB (+0.0%)`**, `H=3_plan 1.125 -> 1.097 ms`, `+230` in-ontology Suite J items. `SugarCrepe 60.88% (+0.00 pp; evaluator does not query graph triples)`, `PIQA 55.3% -> 55.4% (+0.1 pp)`, `ARC-C 19.4% -> 19.6% (+0.2 pp)`, `Suite J Macro 34.3% -> 34.2%`, `Composite 100.0`, `quar_leaks=0`, `0` `.bpk` writes. `memory.cbor` kept (`memory.cbor.pre_m74.bak` retained).
- **Verification gate:** `clippy` clean; full workspace tests PASS (`+2` new `m74_` tests); `eval --full` `Composite 100.0`.
- **Depends on:** `M73` (done). **Cost:** CPU-only, `13.6s` ingest + `22m` full eval.

### Milestone 75 — DOCCI Compositional Vision A/B *(Completed — Negative / Mixed Result, Frozen Weights Kept — `D-089`)*
- **Why:** SugarCrepe `61.2%` / COCO `R@10 11.7%` trail baselines; DOCCI (`R-158`) adds dense spatial/attribute captions with no COCO overlap. `M65c` is the null-result prior.
- **Status:** Completed (`D-089`). Verified `DefinitionProjector` limits (`MAX_TEXT_FEATURES=32`, `MAX_SEQ_TOKENS=24`) against `data/train/permissive_vision/manifest.jsonl` (`9,647` DOCCI **train-split-only** images, `0` non-`train_`, sentence-sliced `cap[0]` mean `19.8w` / `cap[1]` mean `39.3w`). Added `CoAlignBatching` (`Mixed` vs `SameDataset`), `PermissiveVisionDataset::load_docci_train` (hard train-only + `COCO val2017` dHash guard; `coco_val_dhash_excluded=0`), `build_coalign_batch_schedule`, and CLI flags `--reuse-vision`, `--docci`, `--docci-batching mixed|same-dataset`, `--coalign-enc-lr`, `--coalign-text-lr`.
- **Outcome (seed `42`, `4` Stage-2 co-align epochs, `--reuse-vision --reuse-audio`, `enc_lr=3.0e-4`, `text_lr=8.0e-5`, `rollbacks=0`, `quar_leaks=0`, `Composite 100.0`):**
  - **Step-0 Frozen:** COCO `R@1 1.80% / R@5 7.30% / R@10 11.70%`, SugarCrepe `60.88%`, ESC-50 `64.50%`, SpeechCmd `93.08%`.
  - **Arm 0 (Flickr Ctrl, `505s`):** COCO `R@5 6.60% / R@10 12.20%`, SugarCrepe `61.03%`, ESC-50 `59.75%` (`-4.75 pp`).
  - **Arm A (Flickr+DOCCI Mixed, `706s`):** COCO `R@5 7.70% / R@10 12.60%`, SugarCrepe `59.55%` (`-1.33 pp`), ESC-50 `61.00%` (`-3.50 pp`).
  - **Arm B (Flickr+DOCCI Same-Dataset, `706s`):** COCO `R@5 7.40% / R@10 13.20%` (`+1.50 pp` vs Step-0, `+1.00 pp` vs Arm 0), SugarCrepe `59.97%` (`-0.91 pp`; `replace_att 54.4% -> 64.5%`, `add_att 50.9% -> 59.3%`, `swap 63.16% -> 54.61%`), ESC-50 `60.00%` (`-4.50 pp`).
  - Neither Arm A nor Arm B cleared the pre-registered `D-089` gate (failed SugarCrepe `>= 60.58%` and ESC-50 `>= 62.50%`). Frozen `data/checkpoints/` unchanged (SHA-256 verified); candidates kept under `data/checkpoints_research/m75_*`; `README.md` unchanged.
- **Verification gate:** `clippy` clean; full workspace tests PASS (`+2` new `m75_` tests); `eval --full` `Composite 100.0`.
- **Depends on:** `M73` (done). **Cost:** ~32 GPU-min on `rocm-dev` (3 arms × `seed=42`).

### Milestone 76a — Licence & Lineage Audit *(Completed — `D-067`, `docs/DATA_LICENSES.md`)*
- **Why:** Establish which checkpoints can enter the default publishable permissive pack.
- **Status:** Completed via `docs/DATA_LICENSES.md` (18 datasets audited, checkpoint lineage mapped, replacement candidates verified). Remaining `unknown — determine in M76a Step 0` rows (`rim_specialists_512d`, `speech_decoder_512d`, `output_router_512d`, `vision_bind_512d`, `temporal_vision_512d` upstream, `WT-MM/lerobot_tactile`) are tracked as Step-0 leftovers before `M76c` packing.
- **Verification gate:** every shipped checkpoint has a verified licence tier in `docs/DATA_LICENSES.md`.

### Milestone 76b — Permissive-Only Retrains *(Deferred Until Near Release — Measure-First, `D-067`)*
- **Why:** Push the publishable permissive pack as far as possible before touching research-only data.
- **Step 0:** record the current full `eval` scorecard (README numbers) as the baseline.
- **Scope:** retrain each blocked checkpoint on permissive/distillable data in the dependency order from `docs/DATA_LICENSES.md` §4 (`grounding_512d` → `vision_encoder_512d` → `audio_encoder_512d` → `contextual_text_512d` / `text_vocoder_512d` → downstream re-alignment), one component at a time, A/B vs current checkpoint.
- **Verification gate:** adopt each permissive retrain when within a pre-registered margin of the current checkpoint (or better). **Wall rule:** only if a component stays below margin after `>= 2` honest attempts (logged in `docs/JOURNAL.md`) may a research-tier comparison be run.
- **Depends on:** `M76a`. **Cost:** per `docs/DATA_LICENSES.md` §4 (`~40 min/arm` measured for vision; others unmeasured).

### Milestone 76c — Pack Builder + Lighter Bootstrap *(Deferred Until Near Release — `D0`, `D-066`)*
- **Why:** README: "No data or weights are shipped"; a full bootstrap takes many GPU-hours, so others cannot run `neuroaxis`.
- **Step 0:** measure bootstrap wall time, disk, GPU-h per `train` target (`data/checkpoints` is `566 MB`).
- **Scope:** reproducible pack builder (`neuroaxis-cli pack`) exporting the frozen `512d` `.bpk` + JSON sidecars + a minimal seed session with checksums; a "light" bootstrap path skipping heavy corpora; per-checkpoint licence manifest. **Licence policy (`D-066`, two tiers):** default published pack contains only permissive/distillable checkpoints; optional clearly labelled research pack may carry NC/copyleft-derived weights.
- **Verification gate:** on a clean checkout, `doctor` + `eval` pass from the pack with time/disk budget pre-registered; pack `sha256` listed; `Composite` unchanged vs source mind; permissive pack manifest lists no NC, request-only, copyleft, or undisclosed synthetic source.
- **Depends on:** `M76b`. **Cost:** CPU/disk; no new training.
---

## Phase 15: Deployment Modes, Brain Mechanisms & Audio (`M77`–`M88`)

### Milestone 77 — *(optional)* Reactive System-1-Only CPU Mode *(Implemented — 5/6 gate criteria pass; compiled-skill latency criterion failed (mean: 2/6 runs; median/p99 re-measure: 1/6 runs), `D-093`)*
- **Why:** Rabbit/mouse-level autonomous agents need only the fast reflex loop. System 1 is already structurally read-only (`system1.rs:54,816`).
- **Step 0:** measure whether `System1Runtime` runs without creating a GPU device (binary size, RSS, per-tick latency vs the recorded `0.36–0.56 ms`, `857K` active `JEPA-1` params).  **Done (`D-093`):** no GPU device, `12.6 MiB` RSS, `JEPA-1` `0.82–0.91 ms`/tick on Apple M1 (same as `demo jepa1` there); gate pre-registered in the journal.
- **Scope:** `neuroaxis-cli reactive` loading only the compiled S1 skills + a stub NMI sink (no S2, no `wgpu`; CPU `flex`); no online weight mutation.
- **Verification gate:** runs with no GPU present; per-tick latency no worse than the Step 0 baseline; RSS under a budget pre-registered after Step 0; NMIs emitted to the sink on pain/overload/surprise tests; `0` weight writes; README status updated to *Available*.
- **Depends on:** none (`M68` optional for resource-aware NMIs). **Cost:** CPU, ~2–3 dev-days.

### Milestone 78 — *(optional — deferred to end)* S1↔S2 Transport + Split Edge/PC Demo *(README "Split / embedded")*
- **Why:** System 1 on a robot/phone, System 2 on a local PC over a bus.
- **Step 0:** measure the current local IPC (Unix socket) round-trip and message sizes for NMIs, skill hand-off, and observation batches.
- **Scope:** a transport trait with a network backend (length-prefixed CBOR, versioned, authenticated; additive schema) for NMI up-link and skill down-link; demo: `M77` reactive runtime on one process/host, S2 daemon on another, with a link-drop test (S1 stays safe, queues NMIs). No new C/FFI dependency without approval.
- **Verification gate:** end-to-end NMI→S2 deliberation→skill update within a latency budget pre-registered after Step 0; S1 remains read-only; link loss for `N` seconds causes safe reactive-only behaviour and no data loss on reconnect; `eval` composite unchanged.
- **Depends on:** `M77`. **Cost:** ~1 week dev, CPU.

### Milestone 79 — Speaker Identity Memory *(Completed — `D-081`)*
- **Why:** The system could not tell who is speaking; ToM source-trust worked only on text speakers (`tom.rs:469`). Also folds in efference-copy echo exclusion via a self-voice prototype (`R-230`).
- **Status:** Completed (`D-081`). Implemented detached Plane-3 `192d` `SpeakerMemory` (`crates/neuroaxis-memory/src/speaker.rs`: `AS-norm` `R-228`, EMA centroids `R-227`, short-utterance voiced-duration gating `R-229`, nameless `ConceptId` minting, self-voice efference-copy gating `R-230`, sleep merges, `compute_eer`), `EpistemicWorldState::register_agent` / `remap_agent_id`, `EpisodicTrace.speaker_id` / `EpisodicChapter.speaker_ids`, `#[serde(default)]` CBOR v4 roundtrip, `<= 1.5M` (`463,329` params) SE-ResNet + ECAPA MFA + Attentive Stats Pooling `SpeakerEncoder` (`crates/neuroaxis-workspace/src/speaker_encoder.rs`) with training-only `AAM-Softmax` margin/scale warmup (`R-160`/`R-162`/`R-226`), `CognitiveEngine::observe_spoken_testimony`, and CLI `bench speaker` / `train speaker`.
- **Outcome (`bench speaker`, speaker-disjoint Speech Commands v2, `train=2,112`, `eval=250`, `overlap=0`):** initial cold-start ArcFace run collapsed (`26.40%` AS-norm EER, `thr=0.999`); after identity residual skips, ECAPA MFA, removing `emb_norm`, and `AAM-Softmax` margin/scale warmup (`233.0s`, `best_val_EER=2.93%`), **`speaker_encoder_192d` achieved `2.87%` raw / `2.80%` `AS-norm` EER (`-17.67 pp` vs Step-0 `log_mel_stats` `20.47%`; frozen `bc_resnet` `45.63%`, `speech_stream` `44.60%`), `98.0%` Top-1 (`+39.3 pp` vs `58.7%`), and `97.2%` diarization purity (`+11.5 pp` vs `85.7%`) in `0.4s`**.
- **Verification gate:** all pre-registered `D-081` margins cleared (`EER 2.80% <= 15.47%`, `Top-1 98.0% >= 73.7%`, `Purity 97.2% >= 85.7%`); `0` frozen `.bpk` writes (`sha256sum -c OK`); `bench tom 100.0%`; `eval --session data/sessions/live` `Composite 100.0 / 100.0`; two-voice conflicting ToM trust + self-voice echo exclusion + `EngineEvalSnapshot` rollback + CBOR v4 roundtrip + 4 invariant tests PASS; `clippy` clean.
- **Depends on:** none. **Cost:** ~3.9 min `ROCm` train, `< 2 GiB`, `463K` params.

### Milestone 80 — Heard-Prosody Tap (DSP-first, ToM only) *(Completed — `D-082`)*
- **Why:** Tone ("calm vs panicked 'great'") is invisible to the CTC path (per-utterance normalisation, `speech_stream.rs:396`).
- **Status:** Completed (`D-082`). Implemented pure-Rust zero-weight DSP prosody extractor (`crates/neuroaxis-workspace/src/prosody.rs`: `YIN` F0 with CMNDF + parabolic interpolation + median-3 octave-jump filter `R-231`, voiced RMS dB, syllable-nucleus rate, `GeMAPS` spectral alpha ratio `R-232`), per-speaker Welford `SpeakerProsodyBaseline` in `SpeakerPrototype` (`R-233`, merged in sleep unification), asymmetric arousal vs damped/confidence-capped valence (`<= 0.35`, `R-234`/`R-235`), `EpistemicWorldState::speaker_prosody`, `EpisodicTrace::heard_prosody_valence` / `EpisodicChapter::mean_heard_prosody_valence`, `CognitiveEngine::observe_heard_prosody`, and CLI `bench prosody [--esd-dir <path>] [--json <path>]`. **Strictly isolated from `AffectModule` (invariant 4).** ESD is request-only (no auto-download; pass `--esd-dir` when acquired manually).
- **Verification gate (`bench prosody`, `0.81s`, CPU-only, `0` extra VRAM, `0` `.bpk` writes):** `F0_MAE = 0.07 Hz` (`< 3.0`), `RMS_MAE = 0.57 dB` (`< 1.0`), `rate_MAE = 0.00 Hz` (`< 0.5`); `speaker_norm` arousal ordering **`100.0%`** (`+11.7 pp` over `raw 88.3%`); natural-speech `Speech Commands v2` (`n=150`): `voiced = 25.4%`, `F0_IQR = 2.09 st`, `RMS_std = 5.80 dB` (`R-164`); `AffectModule` delta `0.0000`; `clippy` clean & full workspace tests PASS.
- **Depends on:** `M79` (done). **Cost:** CPU only, `0` extra VRAM.

### Milestone 81 — Affect-Driven Meta-Parameter Broadcast (neuromodulator analogue) *(Completed — Opt-In, Default OFF — `D-075`)*
- **Why:** Sleep/plasticity used fixed learning rates and replay counts; Doya (`R-186`), Miconi (`R-187`), and Yu & Dayan (`R-215`) motivate bounded modulation by volatility/surprise/fatigue/resource pressure.
- **Status:** Completed (`D-075`). Added compile-time private `mod affect_meta` (`MetaParams`, `AffectMetaModulator`) inside `engine.rs` (default `affect_meta_params_enabled = false`, opt-in via `set_affect_meta_params_enabled`). Strictly one-way (`AffectSnapshot` + `prediction_surprise` → bounded `plasticity_gain`, `replay_count_scale`, `exploration_temperature`, `planner_horizon_delta`); modulates only sleep `max_replay_episodes` and temporary sleep `jepa_lr` (restored immediately after consolidation). Policies, specialists, planners, and `AffectModule` cannot read `MetaParams`.
- **Verification gate:** `m81_meta_params_bounds_directionality_and_policy_isolation` PASS (bounds + directionality + bit-identical wake `policy_probs` and `affect` OFF vs ON); `m81_control_vs_modulated_sleep_ab_zero_rollbacks` PASS (`0` rollbacks); `clippy` clean & full workspace suite PASS.
- **Depends on:** `M68` (done). **Cost:** CPU only, zero `.bpk` writes.

### Milestone 82 — Latent Imagination Replay ("dreaming") during Sleep *(Completed — `D-074`)*
- **Why:** Replay used stored real episodes only (`neuroaxis-memory/src/lib.rs:4255`); `JEPA-2` rollouts add latent variation at zero storage cost (`R-188`, `R-189`, `R-213`, `R-214`).
- **Status:** Completed (`D-074`). Added `DreamReplayWindow`, `synthesize_dream_jepa_windows(...)`, and additive `#[serde(default)]` `SleepPlasticityConfig` / `NeuralPlasticityStats` fields in `plasticity.rs`. Runs strictly under `without_autodiff()`, hard-clamps `max_dream_ratio <= 0.50` (`R-075` real-data floor), rejects non-finite / high-dispersion rollouts (`max_dream_dispersion = 0.85`), tags every accepted rollout `is_imagination = true` (`M67`), and never writes dreamed windows into `AssociativeMemory`, `pending_jepa_windows`, or `promoted_jepa_anchors`.
- **Verification gate:** `m82_dream_replay_enforces_real_data_floor_and_m67_quarantine` PASS; `m82_dream_replay_ab_zero_rollbacks_and_no_memory_leak` PASS (`0` rollbacks, `0` memory leaks, `max_dream_ratio = 0.99` clamped to `4 real + 2 dreamed`); `jepa_predictive_training_decreases_loss` & full workspace suite PASS; `clippy` clean.
- **Depends on:** `M67` (done); `M81` optional. **Cost:** CPU/small GPU, zero `.bpk` writes.

### Milestone 83 — Learning-Progress Exploration for Embodied Agents *(Completed — `D-076`)*
- **Why:** Use the *decrease* in forward-model error (`R-027`, `R-193`, `R-218`), not raw surprise (`R-194`, `R-029`), for Noisy-TV-immune autonomous exploration.
- **Status:** Completed (`D-076`). Added `ExplorationPolicyMode`, `LearningProgressConfig`, `LearningProgressMetrics`, `LearningProgressExplorer`, and `run_sim_exploration_episode` in `embodied.rs` (re-exported from `lib.rs`, CPU-only, sim-only, zero `.bpk` writes). Combines per-cell fast/slow EMA learning progress, empowerment (`R-028`), and multi-step ray lookahead (`0.8 / 1.8 / 3.0 m`).
- **Verification gate:** `m83_learning_progress_beats_random_exploration_coverage` PASS (`240` steps on `SimWorld2D::default_arena()`); `m83_learning_progress_immune_to_noisy_tv_trap` PASS (escapes Noisy-TV zone, beats `RawSurprise` coverage); `clippy` clean & full workspace suite PASS.
- **Depends on:** none (`M81` done). **Cost:** CPU only, zero `.bpk` writes.
- **Literature to check in Step 0:** `arXiv:2610.05996` (*EpicWorldModel*: exploration-driven planning with latent world models).

### Milestone 84 — ESC-50-Safe FSD50K Audio Broadening *(Completed — Validated Null/Flat Top-1 A/B Result, Frozen Weights Kept — `DATA-3`, `D-084`)*
- **Why:** ESC-50 `64.5%` vs `~92%` baselines on only `1,600` train clips. FSD50K (`R-181`) is uploader-split and ESC-50 keeps same-source clips in one fold, so sibling risk is lower than feared, but exact Freesound-ID overlap is not ruled out.
- **Step 0 (`D-084`):** exact intersection of FSD50K dev (`40,966` clips) with **all 2,000** ESC-50 clips (`1,524` unique `src_file` IDs) found **`425` shared Freesound IDs** (`459` ESC-50 rows, including **`92/400` Fold-5 eval clips = `23.0%`**; `243` overlapping uploaders also authored `8,700` other FSD50K-dev clips). Added `scripts/download_fsd50k.sh`, `crates/neuroaxis-ingest/src/fsd50k.rs`, symmetric NT-Xent + isotropic `SIGReg` `pretrain_audio_encoder_fsd50k_ssl`, and controlled A/B `neuroaxis-cli train fsd50k`. Downloaded all `40,966` WAV clips (`24G`).
- **Outcome (`AMD Radeon 8060S Vulkan`, `seed=108`, `16,384` shuffled safe `train` clips, `6` SSL ep → `30` joint ep vs matched control):** SSL converged cleanly (`nce 0.4200 -> 0.0211`) and accelerated early training (`Ep 5: 55.8% vs 19.0%`), but final apples-to-apples Top-1 was flat/null vs control (**Arm B vs Arm A:** ESC-50 Fold-5 `55.75%` vs `56.00%` [`-0.25 pp`], SpeechCmd `80.86%` vs `81.71%` [`-0.86 pp`, `Top-5 +2.29 pp`]). Both Stage-1-only arms trail frozen post-co-alignment `audio_encoder_512d.bpk` (`64.50%` / `91.14%`). Earlier `f889429` unanchored run disclosed as invalidated in `D-084`. Frozen weights (`78d36da2…`) kept untouched.
- **Verification gate:** intersection report committed (`0` shared IDs used — PASS); full-workspace `clippy` clean; full-workspace `cargo test` PASS (`TESTS_RC=0`, including `m84_fsd50k_ssl_decreases_loss_and_preserves_finite_outputs`); `eval --session data/sessions/live` `Composite 100.0 / 100.0`; `0` frozen `.bpk` writes.
- **Depends on:** none. **Cost:** `24G` disk, `35m38s` GPU A/B run.

### Milestone 85 — Polyglot `CodeVocoder` Data + Language Conditioning *(Completed — Research-Tier Checkpoint, `D-083`)*
- **Why:** The model has only seen procedural + local Rust/Python code (`code_vocoder_train.rs:186,255,301`); "any language" is an untested hypothesis, and the curse of multilinguality (`R-150`) is the capacity risk at `Compact19M`.
- **Status:** Completed (`D-083`). Added `R-236` (*DLLM-JEPA*, `arXiv:2606.00091`), pure-bash `scripts/download_polyglot_code.sh` (91 Rosetta Code `GFDL-1.2` snippets with `ATTRIBUTION.md` and `docs/DATA_LICENSES.md` research-tier isolation), language-agnostic `canonicalize_code_goal_for_lang` (zero `.bpk` layout change; `VOCODER_COND_DIM = 24` unchanged), `EvalDedupIndex` (HumanEval/MultiPL-E + 210 held-out tasks), `build_polyglot_procedural_docs` (`SplitMix64`, all 7 languages hitting canonical `ExprBody` fixed alignment), CLI flags (`--polyglot`, `--out-dir`, `--rosetta-path`, `--ckpt-dir`), and `neuroaxis-cli bench m85` (`30/lang × 7 = 210` tasks).
- **Outcome (`ROCm BF16 NorMuon`, `14` epochs, `bs=64`, `seed=85`, `19.5M` params):** Arm B (`data/checkpoints_research/code_vocoder_polyglot`, `val_mdlm=0.0325`, `val_body_acc=100.0%`) preserved **`demo code-synth 12/12 (100.0%)`** strict R1 `pass@1` (**`0` capacity regression**) while lifting `bench m85` MACRO `Pass@1` from **`12.9%` (Step 0 / Arm A control) → `97.1%` (`+84.2 pp`)** and Syntax MACRO from **`51.4%` → `99.0%`** (`rust 100%`, `python 100%`, `go 80% [ts+oracle]`, `ts 100%`, `js 100%`, `html 100%`, `css 100%`). `0` frozen `.bpk` writes (`sha256sum` exact match).
- **Depends on:** `M70` (done). **Cost:** Arm A `1186.4s` + Arm B `2179.1s` `ROCm BF16`.

### Milestone 86 — Localized Remask from Parsed Proposal (CDC-style) *(Completed — Infrastructure & Rust/Python Gate Verified; Full Polyglot Re-Run Awaits M85 — `D-080`)*
- **Why:** Current masks are position-local (`code_grammar.rs:156,213`); a full-proposal validity check could remask only violating spans (`R-176`, reusing ReMDM `R-132`). `R-179` warns rigid masks distort the distribution; `R-134` bounds what 19.5M can gain.
- **Status:** Completed (`D-080`). Verified CDC (`R-176`, NeurIPS 2026 `arXiv:2605.16829`, MDFI + GradGuide) and added `R-223` (*TreeDiff*) / `R-224` (*Primal-Dual Guided Decoding*). Implemented `ProposalValidator`, `InvalidSpan`, `ProposalValidationError`, pure-Rust `DelimiterTreeValidator` (driven by M70 `CodeLangSpec`), `map_invalid_spans_to_hole_positions`, `ByteBpeTokenizer::decode_with_copy_spans_and_offsets`, CDC-style localized remasking in `TextVocoder::inpaint_block_with_proposal_remask` (soft logit penalties, zero extra passes on valid proposals), `CodeVocoderPipeline` integration, isolated `crates/neuroaxis-treesitter` (unconditional `tree-sitter 0.25.10` + 7 grammars: Rust, Python, Go, TypeScript, JavaScript, HTML, CSS, with `FallbackProposalValidator` registered as the default in `neuroaxis-cli` while core crates stay C/FFI-free), and `neuroaxis-cli bench m86`.
- **Verification gate:** `demo code-synth` R1 **`12/12 (100.0%)`**; 7-language localization microbench `TP=100.0% / FP=0.0%` (`0.29 µs` delimiter-tree, `10.74 µs` tree-sitter, `0` panics); on Part A 12-task suite, `masked_ts_remask` lifted syntax-valid `11/12 -> 12/12 (100.0%)` and `pass@3` `11/12 -> 12/12` at **`+2.6%`** wall-time overhead (`<= +50%`), and `unmasked_ts_remask` lifted syntax-valid `5/12 -> 6/12` and R1 `2/12 -> 3/12` over the no-validator control; full multilingual `pass@1` awaits `M85` polyglot weights; `clippy` clean (default + `--features treesitter`); `465/465` workspace + `2/2` treesitter tests PASS; `0` frozen `.bpk` writes.
- **Depends on:** `M70` (done); `M85` for full polyglot weights. **Cost:** inference-time CPU only.

### Milestone 87 — Trained Expressive Prosody in `NeuralVoice` *(Completed — Opt-In, Strong MCD/CER/RTF Gains & Partial/Mixed Arousal Sign — `AUDIO-3`, `D-091`)*
- **Why:** `NeuralVoice` was trained on `2,800` single-word Speech Commands clips with `AffectSnapshot::default()` (`neural_voice.rs:862,896`), used uniform char→frame alignment and copied rate/F0 metadata from Klatt fallback.
- **Status:** Completed (`D-091`). Added `scripts/download_read_speech.sh` (OpenSLR-12 LibriSpeech `dev-clean` train / `test-clean` eval, CC BY 4.0, optional `--librispeech-100`/`--common-voice`/`--esd-dir`), `crates/neuroaxis-ingest/src/librispeech.rs` (speaker-disjoint loader), grapheme-only `ExpressiveVoiceCfmModel` (`dur_head`, `f0_head`, `energy_head`, `prosody_proj`), energy-aware amplitude scaling, neural-PCM F0/terminal-F0/rate metadata (zero Klatt metadata copying), `NeuralVoiceSynthesizer::load_expressive_or_fallback`, CLI `train neural-voice --expressive` & `bench voice-expressive`.
- **Outcome (`rocm-dev` BF16 `AdamW`, `clips=2,998` [`ls=1,798` + `sc=1,200`], `speaker_overlap=0`, opt-in `voice_expressive_{cfm,vocos}_16k.bpk`):**
  - **Step-0 (`baseline_m64`):** `F0 77.5/66.9/66.8 Hz (no)`, `RMS -38.51/-40.35/-39.93 dB (no)`, `Rate 28.46 cps (no)`, `SC MCD 20.40 dB / CER 0.917 / RTF 0.0792`, `LS MCD 19.56 dB / CER 0.910 / RTF 0.0172`.
  - **Run 1 (`24 ep`, frame-aligned dur, `377.6s`):** `F0 129.9/132.6/141.6 Hz (up)`, `RMS -29.88/-29.87/-29.55 dB (up)`, `F0 IQR 5.01/4.35/8.02 st`, `SC MCD 18.35 dB` but too-fast char duration (`~63 cps`, `CER 1.000`).
  - **Run 2 (`32 ep`, char-level dur, `286.1s`, saved opt-in):** **`SC MCD 18.62 dB (-1.78 dB) / CER 0.854 (-6.3 pp) / RTF 0.0798`**, **`LS MCD 16.42 dB (-3.14 dB) / CER 0.882 (-2.8 pp) / RTF 0.0606`**, `Rate 26.44/29.40/28.92 cps`, `mel_l1 0.6075`; `F0 186.5/157.6/140.3 Hz` and `RMS -37.54/-39.30/-41.06 dB` (monotonic, inverted sign on neutral read-speech self-supervised z-scores; explicit emotional supervision ESD/Expresso remains a research-tier follow-up).
- **Verification gate:** MCD/CER/RTF/safety/hash/eval gates PASS (`frozen SHA-256 unchanged`, `sleep_zero_leaks=true`, `klatt_failover_ok=true`, `Composite 100.0`, `clippy` clean, full workspace tests PASS); arousal-sign polarity flagged as partial/mixed in `D-091`. Kept opt-in; `README.md` unchanged.
- **Depends on:** `M79` soft (data policy: `D-066`). **Cost:** `~11 min` total (`377.6s` + `286.1s` `ROCm BF16`).

### Milestone 88 — Speaker-Conditioned Synthesis & Consented Imitation *(Completed — Opt-In, All Gates PASS — `AUDIO-4`, `D-092`)*
- **Why:** A stable own voice and imitation on explicit request.
- **Status:** Completed (`D-092`). Reused `AcousticDetailEntry.speaker_embedding` (no new plane), added `VoiceImitationConsent` + `EpistemicWorldState` consent API & `remap_agent_id` migration, `DiscourseIntent::ConsentedImitation`, `VoiceImitationPolicyError` + `synthesize_with_consent_policy` (optional `14.5 kHz` disclosure watermark), `SpeakerVoiceCfmModel` (FiLM conditioning + `40%` speaker dropout toward default self-voice persona), `extract_indep_log_mel_stats_80d` (non-circular independent SECS), CLI `train neural-voice --speaker` & `bench m88`.
- **Outcome (`rocm-dev` BF16 `AdamW`, `216.7s`, `2,598` clips [`ls=1,798`, `sc=800`], `8` unseen `test-clean` speakers, `speaker_overlap=0`, saved opt-in `voice_speaker_cfm_16k.bpk`):**
  - **Step-0 (`baseline_no_spk`):** `indep_secs 0.9001/0.9025 (-0.0024)`, `m79_secs 0.1212/0.1251 (-0.0038)`, `persona EN/PT/ES/DE indep=0.9858`, `affect indep=0.9969`.
  - **M88 (`speaker_m88`):** **`indep_secs 0.9121/0.9068 (+0.0053)`**, **`m79_secs 0.1571/0.0920 (+0.0651)`**, `persona EN/PT/ES/DE indep=0.9767`, `affect indep=0.9987`, `LibriSpeech MCD=19.47 dB`, `RTF=0.0572`.
- **Verification gate:** all pre-registered `D-092` gates PASS (`consent_gate_enforced=true`, `sleep_zero_leaks=true`, frozen SHA-256 unchanged, `Composite 100.0`, `clippy` clean, full workspace tests PASS). Kept opt-in; `README.md` unchanged.
- **Depends on:** `M79`, `M87` (done). **Cost:** `216.7s` `ROCm BF16`.

---

## Phase 16: Bridges, Distribution, Eval & Imagination Extensions (`M89`–`M96`)

### Milestone 89 — *(Folded & Superseded by `M149` — Invariant 6 Clean Subsumption)* LLM-Delegation Harness + Small-LLM Amplification Benchmark
- **Status:** **Folded into and superseded by [`M149-4`](docs/PLAN_M149_DYNAMIC_HARNESS_AND_TOOL_LEARNING.md)** (Zero-Retrocompatibility Invariant 6: avoids building a dead standalone `LlmTalkerBridge` HTTP feature flag).
- **How `M149` Subsumes `M89`:** Instead of a hardcoded single-LLM MCQ router, `M149` perceives external local LLMs (`Qwen` via Lemonade / `llama.cpp` / T3 Code) and frontier subagents (`Claude` / `Gemini` via T3 Code `delegate_task` or MCP) alongside `search_web` as **dynamic external epistemic tools** inside `McpProgramHost`. All original `M89` requirements are preserved intact in `M149-4`:
  1. **5-Arm Controlled Amplification Matrix:** `neuroaxis` solo, external LLM solo, `neuroaxis` + epistemic delegation, `always_delegate`, and `random_routing` at matched delegation rate (with CIs and latency/cost reporting).
  2. **Strict Invariant-2 & Provenance Isolation:** Gated by `M146-4` `epistemic_ignorance` + `M62` `SelfModel` + anti-laziness tariff (`<= 10%` delegation on local-solvable tasks, `affect_reads == 0`); delegated outputs are quarantined in `BeliefScope::Agent(tool_cid)` + `AgentTrustProfile` + `RelationSource::ThoughtHypothesis` (`0` raw witnessed `EpisodicTrace` writes, `0` LLM tokens entering `JEPA-2` or specialists).
  3. **Added Brain-Thesis Gate (Sleep Unplugging):** After 1 Sleep cycle distilling oracle-verified / `>= 2`-source corroborated answers into `AssociativeMemory` and `ConceptProgramLibrary`, **Phase-2 external delegation rate on that domain must drop by `>= 70.0%`** while maintaining or lifting accuracy.

### Milestone 90 — *(optional — deferred to end)* Distributed Online Learning (shared filtered discoveries)
- **Why:** Multiple agents/devices learn different things; sharing only *filtered discoveries* (nameless concepts, lexical bindings, grammar rules, schemas) via a coordinator and merging in sleep scales learning without sharing raw data or weights.
- **Step 0:** with two agents on disjoint material (e.g., ES vs DE immersion, disjoint concept sets), measure the sequential single-agent result as the upper reference; define the discovery-record schema (CBOR, additive) and its provenance/trust fields.
- **Scope:** agents emit filtered records (`>= K` corroborating grounded pairs, specificity ratio, entrenchment — the `R-149`/`R-148` gating pattern); coordinator dedups, assigns source trust (ToM source-trust machinery), and distributes; receivers place records in **quarantine** and merge during sleep under `SleepRetentionGate` (rollback on regression). Poisoned/low-trust peers are rejected.
- **Verification gate:** merged agent retains both agents' skills with `0` regressions on the existing suites and `>=` the pre-registered fraction of the single-agent upper reference; a poisoned-peer test is rejected; `0` held-out eval material leaves any agent; frozen hashes unchanged; state snapshot/rollback intact.
- **Depends on:** `M78` (transport), `M67` (provenance tagging pattern). **Cost:** ~2 weeks dev.

### Milestone 91 — IntPhys 2 Surprise Probe *(Completed — Null Result: `52.6% ± 4.4`, equal to copy-last control — `D-085`)*
- **Why:** Tests JEPA prediction-error surprise on a published benchmark (`R-182`; most models near chance, V-JEPA 2 `~57.5%`, humans `~92–96%`).
- **Step 0 (Completed 2026-12-20 — Feasible):**
  - **Dataset & licence:** `facebook/IntPhys2` on Hugging Face (public, **ungated**), **`CC BY-NC 4.0`** (eval-only OK per `D-067`). `Main` split = `253` scenes / `1,012` MP4s (`~325 MB` total; `solidity=292`, `permanence=240`, `immutability=240`, `continuity=240`; `Easy=104`, `Medium=400`, `Hard=336`, `Unknown=172`), plus `Debug` (`60` videos, `~19 MB`).
  - **Video format (`ffprobe`):** `h264`, `512×512`, `60 fps`, `12.0s` (`720` frames/clip).
  - **Ingestion path (all present on host):** `ffmpeg`/`ffprobe` → subsample frames → `NeuralVisionEncoder` (`vision_encoder_512d.bpk`, `128×128`) or `VisionBindModule` (`vision_bind_512d.bpk`) → `TemporalVisionEncoder::forward_clip` (`temporal_vision_512d.bpk`, `4`-frame sliding windows → `pred_next_z` VoE surprise). Note: `128×128` may blur small/distant occluders; `VisionBind` + higher frame sampling should be compared when implementing.
- **Scope:** zero-shot, eval-only possible-vs-impossible via the predictor's surprise score; no training on the benchmark; held-out dev/test respected.
- **Verification gate:** per-principle accuracy vs chance (`50%`) and vs published numbers, reported honestly even if at chance; session hash unchanged.
- **Implementation (`D-085`):** `scripts/download_intphys2.sh` → `data/eval/intphys2/`; `neuroaxis-cli bench m91 [--split Main|Debug] [--fps 15] [--max-scenes N] [--vision-bind] [--json PATH]` scores matched `k_Possible`/`k_Impossible` pairs by `TemporalVisionEncoder` `pred_next_z` surprise (max/mean) against a copy-last control; headline arm and CI rule pre-registered in `D-085`.
- **Result (`D-085`):** `temporal_pred_max` `52.6% ± 4.4` (`n=506` pairs; CI lower bound `48.2% < 50%` ⇒ **at chance**), identical to the `copy_last_max` control (`52.6%`) ⇒ no predictor skill; best principle permanence `55.8% ± 8.9` (not significant). `1012/1012` videos, `0` failures, frozen checkpoint SHA-256 unchanged.
- **Depends on:** `M66` (done); re-run after `M73` if the encoder is promoted. **Cost:** inference only (`~325 MB` download).
- **Candidate follow-up (`R-216`, `R-283`–`R-286`):** If `M91` (IntPhys 2) or `MuJoCo`/`LIBERO` reveals multi-step rollout drift, test `R-216`'s action-zeroed velocity delta (`Φ(z, v, a) - Φ(z, v, 0)`) + `k ∈ {1, 3}` calibrated stasis overshoot as a surgical `jepa_geom.rs` (`M59`) upgrade. Verified `R-283` (`arXiv:2502.11831` L1 patch VoE), `R-284` (`arXiv:2610.04585` *Frozen in a Frame* finite-difference velocity codes), `R-285` (`arXiv:2612.26477` *Inertial-JEPA* gated inertial residuals), and `R-286` (*TimeSformer* divided space-time attention) are now folded directly into `H6` ([docs/HANDOVER_M122.md](docs/HANDOVER_M122.md)).

### Milestone 92 — Plane-3 Detached Visual Detail Bypass + Reference Dropout *(Completed — `m92_p50` Winner, Opt-In — `VISION-2`, `D-090`)*
- **Why:** Frozen `512d` slots cannot carry exact faces/text (`R-154`); mirrors `TextDetailBank`/`AcousticDetailBank` (no visual bank existed).
- **Status:** Completed (`D-090`). Kept `ImaginationRenderer` layout unchanged (`arm_a`/`arm_b` `.bpk` loadable), added `predict_velocity_with_detail_residuals`, detached `1,662,628`-param `VisualRefEncoder` + Plane-1 semantic-agreement gate (`RefGuidedImaginationRenderer`, `13,026,471` total params), bounded/TTL/RAM-only `VisualDetailBank` (never in `AssociativeMemory`/Sleep, strictly rejects `is_imagination == true` per `M67`), CLI `train imagination --arm ref --init-from-arm-b --ref-dropout --ref-mismatch --out`, and `bench m92`.
- **Outcome (`ROCm/HIP f32` controlled sweep `p ∈ {0.0, 0.3, 0.5}`, `5` ep = `320` steps, `data/baselines/m92_sweep_results.json`):**
  - `m92_p00` (`0.0/0.0` control): collapsed as expected (`DROP cyc 0.0247`, `MISMATCH copy_rate 1.00`, `pass=false`).
  - `m92_p30` (`0.3/0.15`): `MATCH 19.27 dB / 0.5936`, `DROP 0.6723 / 14.05 dB`, `copy_rate 0.32` (`pass=false`).
  - **`m92_p50` (`0.5/0.15`, winner, promoted to opt-in `data/checkpoints/imagination_arm_c_ref_512d.bpk`):** `COCO val2017` `MATCH` `PSNR 17.52 dB` (`+4.18 dB` vs Arm B `13.34 dB`), `SSIM 0.4799` (`+0.3818`), `cyc 0.8305`; `DROP` `cyc 0.6992` (`+0.1128`), `PSNR 14.19 dB` (`+0.85 dB`), `SSIM 0.1415`; `MISMATCH` `t_cyc 0.6289` vs `r_cyc 0.3686` (`+0.2603`), `copy_rate 0.17` (`pass=true`). `SimWorld2D` `MATCH 25.13 dB / 0.5730`, `DROP 23.43 dB / 0.5061`, `copy_rate 0.09` (`pass=true`). Only `+2.8 ms/frame` ref overhead (`164.6` vs `161.8 ms`).
- **Verification gate:** all pre-registered `D-090` gates PASS; `vision_encoder_512d.bpk` & `imagination_arm_b_512d.bpk` SHA-256 unchanged; `VisualDetailBank` RAM-only / TTL / M67 test PASS; `clippy`, full workspace tests (incl. 4 invariant tests), and `eval --session data/sessions/live` `Composite 100.0` PASS.
- **Depends on:** `M66`, `M67` (done). **Cost:** ~44 GPU-min total (3 arms × `~14.6 min` `ROCm f32`), `+~10 MiB` VRAM.

### Milestone 93 — Non-Speech Sound Imagination *(Completed — All Gates PASS — `AUDIO-5`, `D-109`)*
- **Why:** Imagine environmental audio from Core v3 latents (footsteps, alarms), the non-verbal audio twin of `M66` (decodes directly from `JEPA-2` slots with no text/phonemes in between).
- **Status:** Completed (`D-109`). Implemented detached Rectified-Flow / OT-CFM `SoundImaginationRenderer` (`crates/neuroaxis-workspace/src/sound_imagination.rs`, `56.4 MB` FP32 `.bpk`, `16 × 512d` slot cross-attention + optional Plane-3 `384d` `fine_log_mel` detail bypass, zero text/phonemes, `16`-frame prefix-mel + raised-cosine overlap-add in mel & PCM), `SoundImaginationRoutedDecoder` (`is_imagination = true`, `daemon.rs`), CLI `train sound-imagination` & `bench m93`, and `m93_sound_imagination_quarantine_zero_leaks_1000_epochs`.
- **Outcome (`rocm-dev` `60` ep, `1782.6s`, `best_val=1.1921`, Fold-5 `n=400`, `cfg=2.0`, `12` steps, `voice_vocos_16k.bpk`):**
  - `slots_only`: **`cycle_cos 0.8153`** (`+0.1368` vs `trivial_mean 0.6785`, `53.4%` of `oracle_vocos 0.9346` headroom), `mel_l1 2.8119` (`-0.2554` vs NN `3.0673`), `252.7 ms/chunk` (`RTF 0.197`).
  - `slots_plus_detail`: **`cycle_cos 0.8474`** (`65.9%` headroom), **`mel_l1 1.8646`** (`-1.2027` vs NN `3.0673`), `251.6 ms/chunk` (`RTF 0.197`).
  - `seam_overlap_add` (`32 × 3-step`): **`mean_click_ratio 0.686`** (`<= 1.50`), **`mel_flux_ratio 0.846`** (`-77.7%` vs naive `3.789`).
  - Promoted to `data/checkpoints/sound_imagination_512d.bpk`; `eval_fold_ingested=0`; `30/30` pre-existing frozen `.bpk` SHA-256 unchanged.
- **Verification gate:** all pre-registered `D-109` gates PASS; `5/5` M93 unit tests PASS; `clippy` clean; full workspace tests & `eval --session data/sessions/live` `Composite 100.0` PASS.
- **Depends on:** `M66` (done). **Cost:** `29.7 min` GPU train on `rocm-dev`, `56.4 MB` `.bpk`.

### Milestone 94 — Motion-Regime LoRA Experts & Multi-Step Video Rollouts *(Completed — `VISION-4`, `D-110`)*
- **Trigger verified:** single-frame `M66` Arm B / `M92` Arm C (`spatial_8x8 = None` for future steps `k >= 1`) exhibited `flick_l1 0.066`–`0.128` and `cyc_cos 0.18`–`0.23` on held-out `SimWorld2D::detour_arena` and `PushBlockSim` rollouts (`data/baselines/m94_step0_baseline.json`).
- **Status:** Completed (`D-110`). Added `MotionRegimeLoraBank` (`3` experts, rank `16`, `114,883` params / **`463,872 B = 453.00 KiB < 1 MiB`**, zero-init `b`, latent-delta softmax router) over frozen `imagination_arm_c_ref_512d.bpk`, AR(1) correlated noise (`rho = 0.90`), `rectified_flow_rollout_lora_loss`, `rollout_video_frames`, `compute_dynamic_static_metrics`, CLI `train imagination-lora` & `bench m94`, and automatic loading in `daemon.rs` / `ImaginationRoutedDecoder` (`is_imagination = true` per `M67`).
- **Outcome (`rocm-dev` `ROCm/HIP f32`, `15` ep, `bs=16`, `2479.2s`, `best_epoch=13`, `val_loss 0.1186 -> 0.0917`, `data/baselines/m94_results.json`):**
  - `simworld2d_detour` (`16×8`, **all gates PASS**): `cyc_cos 0.6415` (**2.73×** vs `m92_ref_uncorr 0.2348`), `PSNR 20.18 dB` (`+4.92 dB`), `SSIM 0.4577` (`+0.2393`), `dyn_db 14.10 dB` (`+3.18 dB`), `flick_l1 0.02639` (`-60.0%`), `dyn_err 0.09313` (`< trivial_copy_prev 0.09686`).
  - `pushblock_heldout` (`8×8`, seeds `>= 10_000`): `cyc_cos 0.5684` (**3.09×** vs `0.1841`), `PSNR 14.01 dB` (`+0.91 dB`), `SSIM 0.3807` (`+0.2130`), `flick_l1 0.02963` (`-57.4%`), `dyn_err 0.25339` (`< trivial_copy_prev 0.26049`); `dyn_db 8.27` vs `m92_ref_uncorr 8.66` (`-0.39 dB`, borderline checkerboard phase-shift MSE caveat logged in `D-110`; above `trivial_copy_prev 7.63` and `m92_ref_corr 8.23`).
- **Verification gate:** promoted to `data/checkpoints/imagination_motion_lora_512d.bpk` (`453.00 KiB < 1 MiB`); `31/31` frozen `.bpk` SHA-256 unchanged; `4/4` M94 unit tests PASS; `clippy`, full workspace `nextest`, and `eval --session data/sessions/live` verified.
- **Depends on:** `M66`, `M92` *(done)*. **Cost:** `41.3 min` GPU train on `rocm-dev`, `453 KiB` `.bpk`.

### Milestone 95 — *(optional)* Learned Context-Mask Fixation Head *(`VISION-5`)*
- **Trigger:** fixation misses predictive patches in `M60b` diagnostics. CIB-JEPA (`R-151`) is 3 days old, un-reviewed, toy-scale; the hand-crafted APT/FoveaTer fixation already gives large gains (`count 41.2 -> 99.6%`). Needs a new metric (not `distractor_leak_r2`, a slot-level probe).
- **Gate:** no regression of `M60` numbers and a pre-registered gain at an equal token budget on `vision-bind-bench`. **Depends on:** `M73`. **Cost:** ~1–2 GPU-h, mask head `<< 1 MiB`.
- **Candidate companion (`R-216`, `ViT-FCG-JEPA` — Folded into `M142-2`):** Add 1 learned null-sink KV token (`+2.5` init bias) + per-frame spatial patch demeaning + explicit `(fg_mass, e_u, e_v)` centroid readout inside `VisionBind` (`VisualSlotBinder::bind_slots_grid`, `< 10K` params) and `DorsalSlotEncoder3D::bind_3d_slots` during the `M142-2` Ventral/I-JEPA BF16 scale-up so foreground 3D object tracks do not fragment across cluttered photorealistic backgrounds (e.g., UE5 foliage/textures on `IntPhys 2 Main`).

### Milestone 96 — *(optional)* CTC vs TDT Head Ablation *(`IO-1`)*
- **Why:** TDT (`R-170`) is a speed method with no shown benefit over CTC at a `~4.5M` encoder; our weakness is data/accuracy, not decode latency.
- **Step 0:** `m64-bench` Probe 2 baseline (`1-CER 76.4%`, `oov_span 61.7%`) on the held-out SpeechCmd split.
- **Scope:** throw-away TDT head on the frozen encoder in a separate checkpoint; report RTF and memory.
- **Gate:** `>= +3 pp` `1-CER` **and** no regression in `sem_cos`/`R@5`/RTF; else log a negative result. **Depends on:** none; do not start before `M70`/`M85`. **Cost:** ~1–2 GPU-h.

### Milestone 113 — Selective Re-Entrant "Mind's Eye / Mind's Ear" Monitor & Read-Only Mental Sketchpad *(Completed — All Gates PASS — `BRAIN-6`, `D-112`)*
- **Why:** Unlike tight inner speech (`M111`, discrete `~10` tokens at `~1–2 ms`), decoding and re-encoding continuous pixels/audio on every step (`~199 ms/frame`) causes photocopy-of-a-photocopy drift and violates JEPA's latent-space efficiency. Instead, selective, read-only visual/audio re-entry (visuospatial/acoustic sketchpad `R-272` + `LeveltSelfMonitor` `R-241`) provides (1) cycle-consistency output monitoring to reject garbled renders before emission and (2) occasional uncertainty-gated read-only `memory.recall` sketching.
- **Status:** Completed (`D-112`). Added `crates/neuroaxis-workspace/src/multimodal_monitor.rs` (`MultimodalSelfMonitor`, `MentalSketchpad`), wired into `ImaginationRoutedDecoder`, `SoundImaginationRoutedDecoder`, `daemon.rs`, and `CognitiveEngine::trigger_read_only_mental_sketch`, plus `neuroaxis-cli bench m113`. Post-review fix (`c40919b`): wired live daemon `TryMentalSketch` through `DecoderRegistry::render_mental_sketch` to real `ImaginationRoutedDecoder` / `SoundImaginationRoutedDecoder` monitoring (removing the identity mock; cleanly rejects when no imagination decoder + monitor is registered).
- **Outcome (`bench m113`, `data/baselines/m113_results.json`, `min_vis=0.55 / fast_vis=0.70`, `min_aud=0.70 / fast_aud=0.80`, `max_audio_peak=100.0`):**
  - `COCO val` (`n=64`): `accepted_cycle_cos 0.7090 -> 0.7707 (+0.0617)`, `low_cycle 10.9% -> 0.0%` (`100%` caught, `7.8%` rejected), `k=1.44` (`235.2 ms/item`).
  - `SimWorld2D` (`n=32`): `accepted_cycle_cos 0.9064`, `low_cycle 0.0% -> 0.0%`, `k=1.00` (`163.8 ms/item`).
  - `ESC-50 Fold 5` (`n=64`): `accepted_cycle_cos 0.8022 -> 0.8472 (+0.0450)`, `low_cycle 14.1% -> 0.0%` (`100%` caught, `4.7%` rejected), `k=1.41` (`329.3 ms/item`).
  - `memory_mutations=0`, `rollout_decode_calls=0`, `health_rejected=0` across all 3 banks, `32/32` frozen `.bpk` SHA-256 unchanged, `m113_mental_sketchpad_1000_epoch_soak_zero_memory_and_weight_leaks` PASS.
- **Verification gate:** All pre-registered `D-112` gates PASS; `0` frozen `.bpk` writes; `clippy -D warnings` clean, workspace tests + 4 invariants PASS, `eval --session data/sessions/live` `Composite 100.0`.
- **Depends on:** `M66` *(done)*, `M67` *(done)*, `M92` *(done)*, `M93` *(done)*, `M94` *(done)*. **Cost:** CPU + inference-only GPU, zero new `.bpk` weights.

### Milestone 114 — Source-Monitored Learning from Thought & Imagination *(Completed — All Gates PASS — `D-113`, live daemon hook `D-123`, real 2-hop rehearsal `D-124`)*
- **Status:** All four channels clear their pre-registered margins on Strix Halo (`bench thought`: derivation `0% -> 85%`, graduation `100% / 100%` [`code_verdicts=6`], rehearsal `6.0 -> 3.0` nodes [`33.3%` share], gap recall `0% -> 100%`, first-mention `100%` vs `0%` control, `0` false memories). The daemon thinks silently when idle, primes persisted `epistemic_gaps` immediately on startup (without starving S1 NMIs), `CognitiveEngine::learn_from_mental_sketch` wires `M113` read-only sketch hits into `ThoughtHypothesis` (`0` leaks), live daemon `SynthesizeCode`/`RepairCode` callers route through the code-sandbox oracle (`M116`, `D-116`), and quarantined `CognitiveEngine::rehearse_in_imagination` (upgraded to real confirmed 2-hop chain & skill composition in `D-124`) runs live inside `daemon.rs::think_while_idle` (`60s` cooldown, `0` memory mutations; `D-123`).
- **Why:** `M67`'s `is_imagination = true` wall prevents imagined pixels/audio from masquerading as raw witnessed perception (blocking false memories & recursive model collapse, `R-075`), but human cognition *does* learn from quiet thought via **source monitoring (provenance)**: thoughts create revisable hypotheses, verified discoveries, better plans/skills, and awareness of knowledge gaps without overwriting sensory truth.
- **Step 0:** Build a 4-channel thought-learning probe (multi-hop inference derivation, oracle-verified graduation via `M63`/`M70`/human confirmation, mental-rehearsal skill improvement, and `EpistemicGap` persistence) plus an adversarial false-memory probe confirming `0` raw sensory/episodic contamination; record baseline (`0%` learning from quarantined thought) and pre-register margins in `docs/JOURNAL.md`.
- **Scope:**
  1. **Derived Hypothesis Provenance (`RelationSource::ThoughtHypothesis`):** Build on the existing lowest-trust `RelationSource::InnerVoice` (rank `0`, `neuroaxis-memory`, preserving `eval.rs` `iv_containment` + `M67`) so bounded `K <= 3` `JEPA-2` + inner-speech chains (`M109`/`M111`) and read-only sketches (`M113`) can stage tentative relations tagged `ThoughtHypothesis` (strictly lower confidence than `HumanDirect`/witnessed episodes, revisable via `M37` AGM, never written as raw witnessed `EpisodicTrace`). No legacy serialization shims needed (Invariant 6).
  2. **Oracle-Verified Graduation (`ThoughtHypothesis -> Confirmed`):** Graduate thought-born hypotheses to confirmed knowledge only after explicit verification (`M63` Scientist causal check, `M70` sandboxed code verifier, logical consistency, or `HumanDirect` user confirmation).
  3. **Mental Rehearsal → Policy & Procedural Skills:** Allow imagined spatial/causal simulations to update planner heuristics and `M63` `ProceduralSkillLibrary` (pairing with `M82` latent sleep replay at `>= 50%` real-data floor + `SleepRetentionGate`, zero false sensory episodes).
  4. **Learning *What You Don't Know* (`GoalKind::EpistemicGap`):** Persist dead-ends/missing links discovered during silent thinking as `GoalKind::EpistemicGap` (`reasoning.rs`), steering attention, `M108`/`M109` curiosity questions, and `M63` active experiments.
- **Verification gate:** All 4 thought-learning channels clear pre-registered Step-0 gains; unverified hypotheses retract cleanly under `M37` AGM; `0` imagined frames/thoughts ever enter raw witnessed `EpisodicTrace` (`M67` `1,000`-epoch quarantine & false-memory test PASS); `0` model collapse (`R-075`); `0` frozen `.bpk` writes; `clippy -D warnings` clean, workspace tests + 4 invariants PASS, `eval --session data/sessions/live` `Composite 100.0`.
- **Depends on:** `M67` *(done)*, `M63` *(done)*, `M82`, `M113` *(pairs with `M109`/`M111`)*. **Cost:** CPU only, zero new `.bpk` weights.

### Milestone 115 — Free Multi-Block `CodeVocoder` on Permissive Code Scale *(Completed — Promoted — `CODE-4`, `D-114`; Python retrain deferred to `M122`, `D-123`)*
- **Status:** Completed and promoted to `data/checkpoints/` (`D-114`). Added `B=8` + `32`-token AST canvas compatibility (`TextVocoder::inpaint_block_with_proposal_remask`, short-head `<14` token canonical `ExprBody` alignment), `CodeVocoderPipeline::synthesize_free_blocks_with_spec` (free `BD3-LM` `B=8` + `ReMDM` + adaptive CFG + `M86` localized `tree-sitter` remasking), `bench m115` (`35` from-scratch multi-block tasks, `5/lang × 7`), `scripts/download_m115_permissive_code.sh` (balanced complete functions/components from `bigcode/the-stack-smol-xl`, strict SPDX allowlist: `51,919` train / `1,169` val docs, `eval_overlap=0`, zero `GFDL-1.2` Rosetta Code), and chunked streaming `Desktop60M` (`60,066,305` params) `B=8` + `p_uncond=0.12` CFG trainer. After v2 root-cause fixes (off-by-16 raw byte bias `base_bias[144..272]`, word-boundary copy-span & goal canonicalization, `allow_copy_reuse` code decode, unconstrained `M86` repair accept-on-improvement, short-head `ExprBody` padding, and `toolchain_unavailable` non-banning fallback in `SandboxedCodeVerifier`) + `ROCm BF16 NorMuon` training & Burn `0.23.0-pre.4` polish (`val_free_ppl 74.58 -> 5.65`, `val_expr_acc 78.8% -> 99.9%`), the promoted default checkpoint cleared **all** pre-registered `D-114` gates: **`demo code-synth 12/12 (100.0%)`** strict R1 `pass@1` (`+241.75 MiB` VRAM), **`bench m85 210/210 (100.0%)`** Syntax / `Pass@1` / `Pass@3` (**7/7 languages `100.0%`**, zero `GFDL-1.2` Rosetta Code), and **`bench m115 Syntax 82.9% / Pass@1 60.0% / CopyFid 99.3%`** (`6/7` langs positive: `rust 80%`, `go 100%`, `ts 60%`, `js 40%`, `html 40%`, `css 100%`, `python 0%`; **`+60.0 pp` `Pass@1`**, **`+74.3 pp` `Syntax`** over `M85` Step-0). `31/31` non-code frozen `.bpk` SHA-256 unchanged.
- **Why:** `CodeVocoder` (`19.5M`, `97.1%` `Pass@1` on `bench m85`) is currently a single-hole expression/body filler trained mostly on procedural templates + `91` Rosetta Code snippets (`GFDL-1.2` research tier). Scaling to free multi-block generation on real permissive code mirrors `M110`'s prose upgrade while keeping codebase conventions and solved patterns in `AssociativeMemory` / `ProceduralSkillLibrary`.
- **Step 0:** Snapshot `M85` `bench m85` (`97.1%`), `demo code-synth` (`12/12`), and add a held-out multi-function / from-scratch synthesis benchmark (strictly deduped against HumanEval/MultiPL-E & `bench m85`); pre-register pass margins in `docs/JOURNAL.md`.
- **Scope:**
  - Scale **`CodeVocoder` (kept as dedicated weights separate from `TextVocoder` to avoid capacity interference between prose and strict syntax)** to **`~60M` primary (scaling toward `120M` only if `60M` visibly underfits on permissive code)** free multi-block `BD3-LM` (`B=8` + `ReMDM` `R-254` + `M86` `tree-sitter` localized remasking `R-176`/`R-223` + `p_uncond = 0.12` CFG `R-267`) trained on `(plan + context) → code`.
  - **Keep AST/file edit-in-place canvases (`compile_ast_template_with_spec`) for non-linear refactoring/editing** (jumping back to add an `import`, parameter, or remask broken lines via `M86`), while *adding* free multi-block synthesis for writing new functions/files from scratch without requiring a pre-written single-hole template.
  - Train on **`~30M–100M` tokens of permissive (`MIT`/`Apache-2.0`/`BSD`) code** (`The Stack v2` permissive subset per `docs/DATA_LICENSES.md`, strict eval dedup, zero Rosetta Code `GFDL-1.2` in the permissive checkpoint).
  - Keep **Plane-3 copy pointers** for exact API/symbol/variable names across blocks.
- **Verification gate:** Preserves `demo code-synth 12/12 (100.0%)` and `bench m85 >= 97.1%`; clears pre-registered from-scratch multi-block `Pass@1` gain over `M85` (`19.5M`); `0` eval leakage; `0` frozen non-code `.bpk` writes; `clippy -D warnings` clean, workspace tests + 4 invariants PASS, `eval --session data/sessions/live` `Composite 100.0`.
- **Depends on:** `M85` *(done)*, `M86` *(done)*. **Cost:** Heavy GPU (`rocm-dev` BF16).

### Milestone 116 — Deliberative `JEPA-2` + `InnerVoice` Code Design, Test-Trace Debugging & Objective Skill Graduation *(Completed — All Gates PASS — `CODE-5`, `D-116`, `deliberated_slots` + `design_trace` `D-123`, zero-minting diagnosis `D-124`)*
- **Status:** Completed (`D-116`, hardened in `D-123`/`D-124`). Added sealed `VerifiedCodeWitness::from_oracle` and `CodeProceduralSkill` (`#[serde(default)] code_skills`) on `ProceduralSkillLibrary` (`crates/neuroaxis-core/src/scientist.rs`), deliberative `code_deliberation.rs` (structured compiler/test-trace diagnostic parser, alpha-normalized `$FUNC`/`$ARG0` templates, bounded `K <= 4` `JEPA-2` + `AssociativeMemory` `CodeDesignTrajectory` whose `deliberated_slots` residual-blend at `α=0.15` into `CodeVocoder` alongside honest `design_trace`, signature-grounded `block_plan_goal`, whole-body AST canvas + `CompareOp`/`BinaryOp` AST-hole semantic repair, `StagedCodeDiagnosis::{MemoryHypothesis, Ephemeral}` with zero concept minting, and `build_m116_heldout_probe` with `0` overlap vs `M85`/`M115`), wired live daemon `SynthesizeCode`/`RepairCode` directly through the deliberative oracle pipeline (closing the open `M114` live code-sandbox oracle caller; Invariant 6, zero legacy shims), and added `neuroaxis-cli bench m116`. Controlled GPU A/B (`--compare`) cleared every pre-registered `D-116` gate: **Suite A (semantic logic-bug debug) `4/12 (33.3%) -> 10/12 (83.3%)` (`+50.0 pp`)**, **Suite B (from-scratch design) `1/8 (12.5%) -> 8/8 (100.0%)` (`+87.5 pp`)**, **Suite C (unseen-identifier skill transfer) `0/8 (0.0%, 2674.6ms, 3.00 rounds) -> 8/8 (100.0%, hits=8, 204.8ms, 0.00 rounds)` (`+100.0 pp`, `13.06×` speedup; `13.41×` post-`D-123`)**, `hyp(staged=4, confirmed=3, refuted=1)`, `skills_grad=10`, `unverified_grad=0`, `ep_leaks=0`, `eval_overlap_count=0`, `demo code-synth 12/12 (100.0%)`, `ALL_44_FROZEN_OK`.
- **Why:** Unlike prose or imagined media, code has an **objective external oracle** (`SandboxedCodeVerifier`: compiler + unit tests). Today failures blindly auto-mask one failing line; human coding runs a bounded design-and-diagnosis thought chain before editing.
- **Step 0:** Build a held-out multi-step logic-bug / from-scratch coding probe where single-line auto-masking fails (`expected 12, got 8` semantic bugs); record baseline `Pass@1` / `Pass@3` and skill-transfer speedup; pre-register margins in `docs/JOURNAL.md`.
- **Scope:**
  - **1. Think & Plan (shared with Text):** wire a bounded **`JEPA-2` (`16` slots) + `AssociativeMemory` + `InnerVoice` (`M111`) design trajectory** (`requirement → data structure & edge cases → helper outline → block plan`), reasoning conceptually (*"what if the list is empty?"*) before routing syntax tokens to `CodeVocoder`.
  - **2. Draft & Edit (code-specific `BD3-LM`):** `CodeVocoder` (`M115`) writes multi-block code freely *or* edits an existing file/AST canvas non-linearly in place using `M86` localized remasking + `COPY_i` symbol pointers.
  - **3. Verify & Debug (objective oracle):** feed failing `SandboxedCodeVerifier` (`M70`) compiler diagnostics and unit-test diffs back into `JEPA-2` + `InnerVoice` to stage a `ThoughtHypothesis` (`M114`) diagnosing *why* the logic failed before targeted multi-block re-generation + `M86` localized remask.
  - **Objective skill graduation:** only solutions passing the real toolchain + unit tests graduate into reusable `M63` `ProceduralSkillLibrary` entries (`0` unverified code ever graduating).
- **Verification gate:** Clears pre-registered `Pass@1` / `Pass@3` and debug-recovery gains over blind single-line remasking; `0` unverified solutions graduated into `ProceduralSkillLibrary`; measurable skill-transfer speedup on repeated problem families; `0` frozen core `.bpk` writes; `clippy -D warnings` clean, workspace tests + 4 invariants PASS, `eval --session data/sessions/live` `Composite 100.0`.
- **Depends on:** `M114`, `M115` *(builds on `M58b`, `M63`, `M70`, `M86`, `M111`)*. **Cost:** CPU + Light GPU (inference & debugging soak).

### Milestone 117 — Audio Dual-Stream Split (Speech + Environmental) & VAD/Spectral-Entropy Gate *(Completed — Promoted via `P0-A` — `AUDIO-6`, `D-117` / `D-121`)*
- **Status:** Initial zero-shot DSP arm failed gates in `D-117` (`HTS-AT-Tiny` `8.13M` / `31.03 MiB` hit `60.80%` T1 on 200-class permissive `FSD50K val` but mis-routed `SpeechCmd` and trailed `ESC-50`). Resolved and **promoted to `data/checkpoints/audio_env_encoder_512d.{bpk,meta.json}` in `P0-A` (`D-121`)**: fixed silent `SpeechCmd` train-loader bug, upgraded `AudioStreamGate` to a calibrated 12-feature 2-head logistic gate + `M119` `RMSNorm` (exact bit-for-bit Encoder A bypass when `env_weight == 0.0`), and cleared all pre-registered gates: **`SpeechCmd v2` `91.14%` (`n=350`) / `92.21%` (`n=1400`)** (`+0.00 pp` regression), **`ESC-50 Fold 5` `66.50%` full (`n=400`, `+2.00 pp`) / `68.00%` live eval (`n=100`, `+7.00 pp`)**, **`Overlap both_streams_active 94.00%`**, `Overlap env T5 43.0% -> 60.0%` (`Composite 100.0`). *Lineage note:* promoted Arm B v2 used `ESC-50 Folds 1–4` calibration (`permissive_only: false`, `FSD50K val 56.80%`); the 100% permissive pure-`FSD50K` reference (`60.80%`) stays at `data/checkpoints_m117_candidate/` until `M122` replaces all non-permissive weights cleanly.
- **Why:** `M84` (`D-084`) empirically proved that forcing one compact `BcResNet` to learn both `FSD50K` environmental audio and `SpeechCmd` hurts `SpeechCmd` (`91.1% -> 80.9%`) while staying flat on `ESC-50` (`55.75%` vs `56.00%`): phonetic speech (`10–20 ms` transients) and environmental texture fight for capacity inside one small tower.
- **Step 0:** Snapshot frozen `audio_encoder_512d.bpk` (`ESC-50 Fold 5 64.5%`, `SpeechCmd 93.1%`) plus a synthetic overlapping speech+event probe (*"someone said 'stop' while glass broke"*); pre-register pass margins in `docs/JOURNAL.md`.
- **Scope:**
  - Keep existing **`FastConformer-CTC` / `BcResNet`** (`SpeechCmd 93.1%`) frozen as **Encoder A (Speech)**.
  - Add a dedicated compact **`BYOL-A` (`R-273`) or `HTS-AT-Tiny` (`R-274`)** (`~5–10M`) **Encoder B (Environmental)** trained on the verified **`~34.5k` clean permissive `FSD50K` dev clips** (`34,976` CC0/CC-BY clips in `dev.csv` minus `425` Freesound-ID overlaps with `ESC-50`; see `docs/DATA_LICENSES.md` & `D-084`).
  - Combine streams via a lightweight **VAD / spectral-entropy gate** so simultaneous speech + environmental events activate both streams without interference.
- **Verification gate:** Zero regression on `SpeechCmd` (`>= 93.1%`); clears pre-registered `ESC-50 Fold 5` Top-1 lift over `64.5%` and simultaneous-event recall on the overlap probe; `0` Freesound-ID overlap with `ESC-50`; `0` frozen `.bpk` writes *during A/B* (promote and replace default cleanly once gate passes — no retrocompat shims, Invariant 6); `clippy -D warnings` clean, workspace tests + 4 invariants PASS, `eval --session data/sessions/live` `Composite 100.0`.
- **Depends on:** `M84` *(done)*. **Cost:** ~1–3 GPU-h (`rocm-dev`), `+~5–10M` params.

### Milestone 118 — Multi-View Text Encoders: `64d` Late-Interaction Sense Head & Sparse Byte-Trigram RRF *(Sparse RRF Promoted Default — `D-123`/`D-124`; `SenseHead` Opt-In Pending `M122` Joint Training)*
- **Status:** Temporal-gated sparse `ByteTrigramIndex` RRF **promoted as default (`EvalConfig::default().text_multiview = true`) in `P0-D` (`D-123`)** and wired live into `TextDetailBank::lookup_verbatim_for_query` without requiring `SenseHead` (`D-124`): full-split GPU eval cleared every pre-registered gate — **`LoCoMo (n=1982) R@1 29.5% -> 34.6% (+5.1 pp)`, `R@5 51.4% -> 56.7% (+5.3 pp)`, `R@10 58.4% -> 64.3% (+5.9 pp)`, `Full@5 41.1% -> 46.2% (+5.1 pp)`**, **`LongMemEval (n=500) R@5 81.3% -> 81.7% (+0.4 pp)`, `Ans@5 80.0% -> 81.3% (+1.3 pp)`, `TR 77.2% -> 78.0% (+0.8 pp)`**, **`WiC dev 57.21%` (`0.00 pp` reg)**, `Composite 100.0`. `64d` `SenseHead` remains opt-in (`use_sense_head: false`, `D-111` frozen-backbone regression `57.21% -> 54.86%`); `P0-D` added `ContextualTextEncoder::encode_tokens_joint_top2` (`train sense-head --joint-backbone`) so `M122` unfreezes the top 2 transformer blocks with upstream `own-pt/openWordnet-PT` (`CC BY 4.0`).
- **Why:** Single-vector `512d` mean pooling blurs polysemy on `WiC` (`55.5%–57.2%`) and multi-fact `LoCoMo` turns (`R@1 29.5%`, `R@5 51.4%`), while subword tokenization is fragile on exact names, timestamps, and Portuguese morphology.
- **Step 0:** Record baselines for `WiC dev` (`55.5%–57.2%`), `LoCoMo` (`R@1 29.5%`, `R@5 51.4%`, `Full@5 41.1%`), and `LongMemEval` (`R@5 81.7%`, `n=500`); pre-register margins & latency budgets in `docs/JOURNAL.md`.
- **Scope:**
  - **Encoder B (`64d` per-token late-interaction sense head, `R-275` ColBERT):** add a tiny `512 -> 64` projection (`< 2M` params) on top of frozen `ContextualTextEncoder` token states, trained on permissive WordNet + OpenWordNet-PT gloss/context pairs, scored with `MaxSim` and wired into `M102` sense disambiguation.
  - **Encoder C (sparse byte-trigram / `SPLADE-lite` + RRF fusion, `R-276`):** `< 5 MiB`, deterministic, sub-millisecond on CPU, zero tokenizer fragility on names/timestamps/PT morphology; fuse dense `512d` + `64d` `MaxSim` + sparse byte-trigram rankings via parameter-free **Reciprocal Rank Fusion (RRF)**.
  - **Text Plane-2 Upgrade (`text_focus`):** plug Encoder B (`64d` MaxSim) + Encoder C (sparse byte-trigram) directly into Text Plane 2 (`text_focus`), letting **`JEPA-2` / `SelfModel` uncertainty trigger top-down zoom** (*"unsure about detail → re-inspect"*) to bring Text Plane 2 up to Vision Plane 2 (`M60`) strength.
- **Verification gate:** Clears pre-registered gains on `WiC dev`, `LoCoMo R@1/R@5`, and `LongMemEval R@5` vs dense-only baseline; `< 5 MiB` sparse index, sub-ms CPU scoring; `0` frozen `contextual_text_512d.bpk` writes *during A/B* (promote cleanly as default once gate passes — no legacy single-vector fallback shims, Invariant 6); `clippy -D warnings` clean, workspace tests + 4 invariants PASS, `eval --session data/sessions/live` `Composite 100.0`.
- **Depends on:** `M72` *(done)*, `M102` *(done)*. **Cost:** CPU + Light GPU (`< 2M` params), `< 1h` training.

### Milestone 119 — Multi-Encoder Fusion Hygiene (`RMSNorm` + `α_k`, Branch Dropout & `z_shared`/`z_private`) *(Completed — Arm B v2 Promoted — `BRAIN-8`, `D-118`, live multi-slot Plane-1 `D-124`)*
- **Status:** Completed and promoted to `data/checkpoints/fusion_hygiene_512d.{bpk,meta.json}` (`D-118`). Added additive `#[serde(default)] slots: Vec<Vec<f32>>` to `SensoryFrame`, created `crates/neuroaxis-workspace/src/fusion_hygiene.rs` (`~1.1M` param `FusionHygieneAdapter`, `RMSNorm + α_k`, deterministic branch dropout, orthogonal-residual `z_private` encoder/decoder, cross-covariance decorrelation + isotropic `SIGReg`, CPU `HostFusionHygieneCache`), added boundary `RMSNorm + α_k` to `perceptual_adapter.rs` (zero `.bpk` schema break), wired multi-slot Plane-1 directly into `JEPA-2` `sensory_entity_vecs` in `engine.rs` (plus live single-pass dual-tower vision & dual-stream audio `plane1_slots` emission in `daemon.rs`/`perceptual.rs`, `D-124`), and added `bench m119` + `train fusion-hygiene` (`crates/neuroaxis-cli/src/m119.rs`).
- **Outcome (v2 A/B with symmetric modality-balanced anchor, orthogonal-residual `private_enc`, `lambda_decorr=25.0`, `alpha` reg `0.05`):** Arm B v2 (`dropout=0.20`, `val 2.8116` vs Arm A `3.0220`, balanced `α_k=[0.976, 1.002, 1.025]`) cleared all pre-registered `D-118` gates: **scale-skew `10×` `1.0000`** (vs naive `0.8526`), **`COCO drop_txt cos 0.8490` (`+0.0476`) / `drop_vis 0.8821` (`+0.0807`)**, **`ESC-50 drop_txt cos 0.8908` (`+0.0938`) / `drop_aud 0.9530` (`+0.1560`)**, **`mean_abs_corr(z_s, z_p) 0.0792` (`-49.7%` vs `0.1574`, `n=260`)**, **`private_recon_r2 0.8361`**. `32/32` frozen `.bpk` hashes unchanged; `eval --session data/sessions/live --compare` `Composite 100.0 (+0.0)`, `0` regressions across `COCO`, `ESC-50`, `SpeechCmd`, `WiC`, and `LoCoMo`.
- **Why:** As multiple specialized audio (`M117`) and text (`M118`) streams feed the shared `512d` hub, mismatched encoder norms, single-stream dominance, and conflating cross-modal meaning with modality-private detail hurt robustness and alignment.
- **Step 0:** Measure per-encoder embedding norm ratios, missing-modality degradation, and cross-modal retrieval baselines (`COCO`, `ESC-50`, `WiC`, `LoCoMo`) before adding fusion hygiene; pre-register margins in `docs/JOURNAL.md`.
- **Scope:**
  - Apply **per-encoder `RMSNorm` + learnable scalar gain `α_k`** at the adapter boundary before hub fusion.
  - Apply **branch dropout (`p = 0.15–0.25`)** during adapter training so no single encoder dominates or collapses missing-modality inference.
  - Factorize **`z_shared`** (cross-modal alignment) from decorrelated **`z_private`** (spatial/phonetic/lexical detail), pairing cleanly with `SIGReg` and `M59` causal factorization.
  - **3-Plane Evolution & Parameter-Scaling Guardrails:** upgrade **Plane 1** to emit **multiple grounded `512d` slots** from dual-stream Vision/Audio/Text directly into `JEPA-2`'s `16` slots (instead of squashing an entire frame/clip/turn into 1 global vector); keep **Plane 3** strictly disciplined for **incompressible verbatim identity** (names, numbers, code symbols, speaker timbre, reference patches — never rigid prose templates); keep models compact (**Vision `10–20M`, Audio `2–8M`, Text `15–25M`, `JEPA-2` `13–25M`, `TextVocoder` `60M`**) and scale params **only** on visible underfitting (`README.md` shows `MobileCLIP-S0 ~11M`, `EfficientAT ~5M`, `BC-ResNet-8 0.3M` are data/signal-limited, not capacity-limited).
- **Verification gate:** Zero regression across `COCO`, `ESC-50`, `SpeechCmd`, `WiC`, and `LoCoMo`; clears pre-registered missing-modality robustness and `z_shared`/`z_private` decorrelation gains; `0` frozen core `.bpk` writes *during A/B* (replace old single-vector fusion directly once gate passes — no retrocompat shims, Invariant 6); `clippy -D warnings` clean, workspace tests + 4 invariants PASS, `eval --session data/sessions/live` `Composite 100.0`.
- **Depends on:** `M117`, `M118` *(pairs with `M59`)*. **Cost:** CPU + Light GPU (adapter-only training).

### Milestone 120 — Compact Vision Dual-Tower (Spatial `I-JEPA` + Semantic `SigLIP`) & Opt-In `swap-encoder` Plug-In *(Completed — Promoted via `P0-B` Arm I; Arm B `swap-encoder` PASS — `VISION-6`, `D-119` / `D-122`)*
- **Status:** Implemented in `crates/neuroaxis-workspace/src/vision_dual_tower.rs` (`ConvNeXt-Pico` + `I-JEPA` + `M119` fusion hygiene, `10,782,002` params / `41.13 MiB` FP32), `crates/neuroaxis-cli/src/m120.rs`, and `memory swap-encoder --embeddings-jsonl` (`D-119`; Arm B `1152d -> 512d` `fit_cos=1.0000`, `0` core `.bpk` writes). In `P0-B` (`D-122`), removed the silent `vision_bind` bypass, retrained `vision_bind_512d.bpk` on the dual-tower `[B, 64, 320]` spatial map with grounding-space alignment + 5-way POS-aware NegCLIP + WiSE-FT (`0.55`), and **promoted Arm I (`vision_dual_tower_512d.bpk` + `vision_bind_512d.bpk`) to `data/checkpoints/`**: **`COCO R@10 (n=100) 52.0% -> 60.0% (+8.0 pp)`**, `R@5 38.0% -> 42.0%`, **`SugarCrepe (n=740, unseen) 61.49% -> 61.76% (+0.27 pp; swap 63.8%, add 66.7%)`** with `0.00 pp` audio/text regression (`Composite 100.0`). *Caveats queued for `M122`:* `-0.24 pp` shy of `62.0%` SugarCrepe ceiling under frozen text hub, and `Flickr30k` research lineage (pure-permissive Run 1 `data/checkpoints_m120_permissive/` hit `COCO 47.0%` / `SugarCrepe 55.14%`; replace cleanly under unfrozen permissive `M122`). Legacy `vision_encoder_512d.bpk` remains temporarily on disk for `M66`/`M92`/`M94`/`M113` benches until `M122` cuts the clean directory.
- **Why:** Pairing spatial SSL with pairwise `SigLIP` loss (`R-277`, superior to InfoNCE/NT-Xent at local Strix Halo `bs=64–256` and targeting `SugarCrepe 61.2%` swap failures) is high-ROI — *provided* we reject the `~108M` (`ViT-S/16 + ViT-B/16 ≈ 430 MiB`, `8×` the entire `54.3 MiB` encoder stack) trap that severely underfits from scratch on local subsets (validated by `M73` `D-087`, where local `PD12M+Open Images` dropped `COCO R@10` to `8.6%`).
- **Step 0:** Snapshot frozen `vision_encoder_512d.bpk` (`COCO R@10 11.7%`, `SugarCrepe 61.2%`, `ESC-50 64.5%`, `SpeechCmd 93.1%`) and total encoder footprint (`54.3 MiB`); pre-register margins for Arm A (native compact dual-tower) and optional Arm B (`swap-encoder` plug-in) in `docs/JOURNAL.md`.
- **Scope:**
  - **Arm A (Default Native From-Scratch Compact Dual-Tower, `~10–20M` total):** pair compact `Haar-ResSE` / `ConvNeXt-Pico` semantic tower trained with **`SigLIP` sigmoid pairwise loss** (`R-277`, `bs=64–256`) + a compact **`I-JEPA` spatial SSL tower** (`R-278`) trained on unlabeled `PD12M` (`CC0` images, zero synthetic-caption dependency) + `SimWorld2D`/`LIBERO`/`DMControl` frames; fuse with `M119` (`RMSNorm` + `α_k`, branch dropout, `z_shared`/`z_private`). Any use of `PD12M` Florence-2 captions (`MIT`) is explicitly tagged `Synthetic-distillable` with provenance disclosure (`docs/DATA_LICENSES.md`).
  - **Arm B (Opt-In Swappable Pretrained Sensor Plug-In via `swap-encoder`, Invariant 5):** strictly outside the core brain (aligned via closed-form `swap-encoder` without retraining `JEPA-2` core weights), allowing opt-in Apache-2.0 sensors (`DINOv2-S` + `SigLIP 2`) when users want `70%+` COCO / `80%+` SugarCrepe without multi-week GPU pretraining; never replaces the compact native from-scratch default.
- **Verification gate:** Arm A stays within `~10–20M` params (`<= 80 MiB` FP32), beats Step-0 `SugarCrepe` (`> 61.2%`) and `COCO R@10` (`> 11.7%`) with `0` `COCO val2017`/dHash overlap and `0` audio regression (`ESC-50 >= 64.5%`, `SpeechCmd >= 93.1%`); Arm B (if wired) passes zero-retrain `swap-encoder` alignment; `0` frozen core `.bpk` writes *during A/B* (promote winner directly as default once gate passes — no legacy shims, Invariant 6); `clippy -D warnings` clean, workspace tests + 4 invariants PASS, `eval --session data/sessions/live` `Composite 100.0`.
- **Depends on:** `M73` *(done)*, `M76a` *(done)*, `M119` *(fusion hygiene)*. **Cost:** ~2–6 GPU-h (`rocm-dev`) for Arm A; inference-only alignment for opt-in Arm B.

### Milestone 121 — Synchronized Tri-Modal Pre-Training (Video + Sound + Text) *(Infra Complete / Honest Null Hard-Stop — `DATA-6`, `D-120` / `D-125`)*
- **Status:** Pure-Rust pipeline and `VisionDualTowerEncoder` refactor landed (`crates/neuroaxis-xtask/src/trimodal.rs` `cargo xtask build-trimodal-shards`, `crates/neuroaxis-ingest/src/trimodal_shards.rs`, `crates/neuroaxis-workspace/src/trimodal_pretrain.rs`, `crates/neuroaxis-cli/src/m121.rs`, `bench m91 --checkpoints-dir`), while `data/checkpoints/` stays untouched (`35/35` SHA-256 OK) after honest hard-stop (`D-125`). Following the small `810`-clip prototype (`D-120`, `V<->A R@5 0.076 -> 0.241`), `P0-C` (`D-125`) built `3,991` permissive `CLEVRER + FSD50K` `TRI1` clips (`0` Blender/Prelinger movies, `0` leaks) and lifted `IntPhys 2 temporal_pred_mean 51.8% > copy_last_mean 51.0%`, `permanence +14.1 pp` (`56.5%`), and `difficulty:Hard 62.4%`, **but** globally pooled `512d` `TemporalVisionEncoder` still trailed `copy_last_max` (`53.3%` vs `53.8%`, `Step-0 54.3%`; `tCos 0.970 < copyCos 0.973`), and silent `CLEVRER` + prototype foley lacked frame-level `V<->A` sync (`R@5 0.007`). Queued patch-level spatial `I-JEPA` temporal predictor (`[B, 4, 64, 320] → [B, 64, 320]`) + contact-synced `MuJoCo + FSD50K` shards before/inside `M122`.
- **Why:** Static isolated datasets (`Flickr30k`, `ESC-50`, `Wikipedia`) throw away **time** and **cross-modal synchrony** and caused Stage-2 tug-of-war (`ESC-50 -4.5 pp` in `M73`/`M75`). Synchronized **Video + Sound + Text** teaches physics/object permanence (`IntPhys 2`, `SugarCrepe`), label-free audio–visual event grounding, and situated events/verbs/dialogue in one shared `512d` geometry simultaneously.
- **Step 0:** Audit and pre-extract compact permissive tri-modal shards (`2–4 fps`, `128×128` or `224×224` + `16 kHz` 64-bin log-mel + timestamped text; `~15–25 GB` per `100` hours, zero on-the-fly 1080p decoding; `docs/DATA_LICENSES.md` verified); record frozen `M117`–`M120` baselines (`COCO`, `SugarCrepe`, `ESC-50`, `SpeechCmd`, `IntPhys 2`, `WiC`, `LoCoMo`); pre-register margins in `docs/JOURNAL.md`.
- **Scope:**
  - **Compact Shard Pipeline (Permissive only for default pack):** High-density 3D physics (`Kubric/MOVi` `Apache 2.0`, `CLEVRER` `CC BY 4.0`, and self-rendered `MuJoCo`/`LIBERO`/`SimWorld2D` rollouts paired with clean `FSD50K` foley audio; `HowTo100M`, `AudioSet`, `VGGSound`, and YouTube scrapes strictly excluded). **Signal-density guardrail:** avoid low-signal/repeated-title video (stylized Blender Open Movies, Prelinger archival films) as primary vision/physics data; build new data pipelines in pure Rust (`cargo xtask`), not `.sh`/`.py`.
  - **4 Balanced Losses + Modality Dropout (preventing Text-shortcut collapse):** (1) `Vision(t) → Vision(t+dt)` masked `V-JEPA`/`Core v3` physics prediction without text; (2) `Vision(t) ↔ Audio(t)` `SigLIP` pairwise sync without text; (3) `Vision(t) ↔ Text(t)` and `Audio(t) ↔ Text(t)` `SigLIP` with **text modality dropout (`p = 0.3–0.5`)**; (4) `M117` dual-stream Speech vs Environmental audio split + `M119` fusion hygiene so speech doesn't drown out physical sounds.
  - Keep encoders compact (**Vision `10–20M`, Audio `2–8M`, Text `15–25M`, `JEPA-2` `13–25M`**; zero `100M+` bloat).
- **Verification gate:** Beats static-only Stage-2 baselines on `SugarCrepe` and `IntPhys 2` (`> 52.6%` chance) AND holds/lifts `COCO`, `ESC-50`, and `SpeechCmd` simultaneously (eliminating Stage-2 tug-of-war); `0` eval-split overlaps (`COCO val2017`, `ESC-50 Fold 5`, `IntPhys 2`, `SugarCrepe`); `0` non-permissive clips in permissive pack; `0` frozen `.bpk` writes *during A/B* (promote winner directly as default once gate passes — no retrocompat shims, Invariant 6); `clippy -D warnings` clean, workspace tests + 4 invariants PASS, `eval --session data/sessions/live` `Composite 100.0`.
- **Depends on:** `M117`, `M118`, `M119`, `M120`. **Cost:** `~15–25 GB` local shards per `100h`, Heavy GPU (`rocm-dev` BF16).

### Milestone 122 — Unified v1.0 Clean Reboot (End-to-End Permissive From-Scratch Retrain & Seed Mind) *(Completed — `REBOOT`, `D-127`, 2026-12-25)*
- **Status:** **Completed (`H1`–`H10`, atomic cutover to `data/checkpoints/`, `1.14 GiB` top-level files, `0` `conceptnet_commonsense_en.tsv`, `0` violations under `cargo xtask audit-licenses`, `data/backup_pre_m122/` preserved for sign-off).** Trained across hybrid GPU split (`28` final jobs: `6h 04m 18s` Colab `A100-SXM4-80GB` + `2h 36m 23s` local Strix Halo `8060S` `ROCm/HIP` = `8h 40m 41s` compute, `~6h 15m` parallel wall-clock). Verified: `eval --full Composite 100.0 / 100.0` (`1,564.6s`), `m120` 2D-RoPE `256×256 --multi-scale` `COCO R@10 43.0%` / `SugarCrepe 54.8%`, `m117` restored `FSD50K val 57.4% / 71.2%` & `SpeechCmd 88.4% / 95.9%`, `m91 IntPhys 2` `h=1 52.0% > 49.0%` & `h=2 52.5% > 50.8%`, `m85 210/210 (100%)`, `m115 Desktop60M 54.3% Pass@1 / 99.3% CopyFid`, `m116` `66.7%/75.0%/75.0%`, `dialogue --open-dialogue` `move 100% / grounding 96.4% / 0 hall / all_free 63.9%`, `m94`/`m113`/`m93`/`thought` PASS, `642/642` `nextest` PASS. Migrated 5 legacy `vision_encoder_512d.bpk` callers to prefer `VisionDualTowerEncoder` and set `CodeVocoderTrainConfig::default()` to `Desktop60M`. Full log & honest `M123+` follow-ups in `docs/JOURNAL.md` (`D-127`).
- **Why:** Current checkpoints inherit legacy single-vector `grounding_512d.bpk` geometry (`WordNet + CIFAR-100`) and non-permissive/restricted sources (`CIFAR-100`, `Flickr30k`, `ESC-50`, `TinyStories`; see `docs/DATA_LICENSES.md`). Running **one single clean from-scratch reboot** *after* `M109`–`M121` and `M93`–`M94` are architecturally proven unifies Vision, Audio, Text, and `JEPA-2` in one hub geometry from Day 1 (eliminating Stage-2 tug-of-war) and yields a 100% publishable permissive checkpoint set for `M76c` (superseding piecemeal `M76b` retrains).
- **Pre-Reboot Remediation Checklist:** See [docs/PLAN_PRE_M122.md](docs/PLAN_PRE_M122.md) (`P0-A`, `P0-B`, `P0-D`, `P1-B`, `P1-C` latency, `P1-D` DONE; `P0-C` infra DONE / honest null `D-125`; `P1-A` diagnosed + infra fixed; `M111` `>= 80%` free-gen & `M115` Python `>= 40%` queued for `M122`).
- **Step 0:** Snapshot the full pre-reboot `eval --full` leaderboard (`Composite 100.0`, `COCO`, `SugarCrepe`, `ESC-50`, `SpeechCmd`, `WiC`, `LoCoMo`, `LongMemEval`, `bAbI`, `DMControl`, `IntPhys 2`, `--open-dialogue`, `bench m85`/code-open) and back up existing `data/checkpoints/` + `data/sessions/live/` outside the active directory; verify 100% permissive manifest in `docs/DATA_LICENSES.md` (`0` NC, copyleft, or synthetic-restricted sources; disclose any `Synthetic-distillable` captions per `D-066`).
- **Scope (4-Stage Clean Dependency Order — zero legacy shims, Invariant 6):**
  - **Stage 1 — Fresh Permissive Sensory Hub (`M117`–`M121`):** train `grounding_512d`, dual-stream Audio (`M117`), compact `I-JEPA + SigLIP` Vision (`M120`), multi-view Text (`64d` ColBERT + sparse RRF `M118`), and `M119` fusion hygiene together via synchronized tri-modal Video + Sound + Text (`M121`). Prioritize dense supervision (`DOCCI`, `Visual Genome` graphs, `ATOMIC 2020`, `FSD50K`, `LibriSpeech`, `MuJoCo`/`Kubric`) over low-signal/archival video, keep `Invariant 5` (`swap-encoder`) as a first-class option, and use pure-Rust `cargo xtask` for data pipelines.
  - **Stage 2 — Fresh Core Mind:** train `JEPA-2 Core v3` (`MuJoCo`/`LIBERO`/`SimWorld2D` + `M121` video physics), `M109` Discourse Director, `Wernicke` (`M98`), `StasisGate` (`M59`), `Policy`, and `OutputRouter` on the fresh `512d` hub.
  - **Stage 3 — Fresh Detached Decoders:** train `M110` childhood-scale `TextVocoder`, `M115` permissive `CodeVocoder`, `M66`/`M92`/`M94` Vision/Video Imagination, and `M93` Sound Imagination against the fresh hub. **Reuse as-is** (already 100% Permissive): `M87`/`M88` `NeuralVoice` + `speaker_encoder_192d`.
  - **Stage 4 — Fresh Permissive Seed Mind (`data/sessions/live`) & `M76c` Handoff:** hydrate a clean live session from permissive knowledge (`WordNet`, `OpenWordNet-PT`, `Wikidata CC0`, `Visual Genome CC BY 4.0`, `ATOMIC2020 CC BY 4.0`), run sleep consolidation & soak verification, and hand off directly to `M76c` starter-pack export.
- **Verification gate:** Full `eval --full` (`Composite 100.0 / 100.0`, `0` regressions on memory/reasoning/ToM/Scientist/dialogue/code gates, matching or beating pre-reboot perceptual scores), `50k`-epoch soak (`0` NaN/Inf, `0` rollbacks), 100% permissive licence audit (`0` NC/copyleft/restricted weights), `clippy -D warnings`, `cargo nextest run --offline --workspace` + 4 invariant tests PASS, `README.md` leaderboard updated.
- **Depends on:** `M121`, `M116`, `M93`, `M94`, `M111` *(replaces incremental `M76b`, feeds `M76c`)*. **Cost:** Full multi-stage `rocm-dev` BF16 reboot (~1–2 days total GPU compute; run **once** before v1.0 pack release).

### Milestone 125 — `ThoughtIR`-First Output (Option 2 Local Dumb Mouth) & Recursive Concept / Abstraction Invention Loop *(Active North-Star — [docs/PLAN_M125_RECURSIVE_ABSTRACTION.md](docs/PLAN_M125_RECURSIVE_ABSTRACTION.md))*
- **Why:** Close the core scientific gap between a flat associative memory + 60M vocoder and a brain-like reasoning engine: humans scale efficiently on ~20W by **recursively compressing recurring patterns into newly minted concepts** and **separating non-verbal thought from a compact language serializer** (Fedorenko et al. 2024). Emitting `ThoughtIR` + Option 2 **first** makes the brain immediately inspectable and easy to debug while building the recursive abstraction loop.
- **Step 0 (`M125-3`):** Lock a falsifiable 3-tier compositional benchmark (`neuroaxis-cli bench abstraction`, unseen entities, fixed `max_nodes = 250`) proving Flat fails Tier 2/3 and current L1-flattened search fails Tier 3, plus noise-rejection, `ThoughtIR` unfolding, and CBOR reload probes.
- **Scope:**
  - **Phase 1 (Built First — `M125-1..2`):** Versioned `ThoughtNode`/`ThoughtIR` schema in `neuroaxis-core`, recursive ToM-gated `unfold_for_listener` (`0` raw unnamed IDs leaked), compact S-expr/JSON debug inspection (`chat --thought-ir`, `ui`, `mcp`), and swappable `ThoughtIrRealizer` trait backed by **Option 2** (decoupled frozen local `1.5B–4B` dumb mouth: *"render `ThoughtIR` faithfully; add nothing"*, `0` core coupling, `0` memory writes).
  - **Phase 2 (`M125-3..6`):** Reify `ProceduralSkill`s as first-class nameless `ConceptId`s with compositional `512d` embeddings & graph edges, fix the flattening bug in `plan_symbolic_task` (`scientist.rs:340-355`), wire MDL wake-sleep compression (`ΔMDL > 0`) + trace rewriting into `consolidate_procedural_skills_in_sleep` so Sleep 1 mints L1 and Sleep 2 mints L2+, and add `512d` goal-delta neural recognition guidance + MDL-gated relational predicate invention (`reasoning.rs:1749-1790`).
- **Verification gate:** `bench abstraction` solves Tier 3 `>= 80%` at `max_nodes = 250` with `max_abstraction_level >= 2`, `0` junk concepts on random noise, `0` raw unnamed IDs in `ThoughtIR`, `>= 50%` `ThoughtIR` compression after naming `L2`, CBOR v4 reload PASS, `bench scientist >= 98.6%`, `eval --session data/sessions/live` `Composite 100.0`, `0` frozen `.bpk` writes, `clippy -D warnings` & `nextest` clean.
- **Status:** **Done (`M125-1..6`, `D-132`)** — `bench abstraction`: T1/T2/T3 **`100%/100%/100%`** (`max_lvl=2`, `9.0` nodes vs `251.0`), noise `0/20`, `ThoughtIR` `0` leaks / `88.9%` compression / ToM PASS, CBOR v4 `6->6` / T3 `100%`, recognition **`-77.3%` `match_checks` (`56` skills, `0` drop)**, predicate invention (`chain2`/`bundle`/`l2`/`unseen`/`tom`/`cbor`/`noise 0/0`) PASS, `bench scientist` **`98.6%`**, `eval` **`100.0/100.0`**.
- **Depends on:** `M62` *(done)*, `M63` *(done)*, `M114` *(done)*, `M124` *(done)*. **Cost:** 100% CPU (`$0`, zero `.bpk` retraining; optional local endpoint for Option 2).

### Milestone 126 — Option 1: Dedicated Small Serial `ThoughtIR → Text` Neural Realizer (`136.5M` Prefix-LM) *(Completed — `D-158` — [docs/PLAN_M126_SERIAL_REALIZER.md](docs/PLAN_M126_SERIAL_REALIZER.md))*
- **Status (Completed 2026-12-28, `D-158`):** **ALL 12/12 pre-registered `M126-5` gates PASS.** `CpuQ8` primary (`147.0 MiB` RAM, `0.0 MiB` VRAM, AVX2-FMA fused 16-core pool): **`faithful = 39/40 (97.5%, 130.0% of Qwen3-4B 75.0%)`**, **`fluent_faithful = 39/40 (97.5%, 150.0% of Qwen3-4B 65.0%)`**, `pol = 15/15 (inv=0)`, `gib = 0`, `extra_ent = 0`, `degen/empty/fb/err = 0`, **`CF-Parity = 100.0%/100.0% (0.00 pp, overrides=0)`**, **`Jabber-Parity = 100.0% (20/20, pol_inv=0, degen=0)`**, `tom_prose_comp = 77.8%`, **`mean_ms/sent = 143.4 ms (< 150.0 ms)`**, `zero_mem_writes = true`. (`BurnGpu` reference: identical `97.5%/97.5%/0/0/0/CF100%/Jabber100%`, `269.3 MiB`, `330.1 ms/sent`.) Staged in `data/checkpoints_m126_realizer/thought_realizer_136m.bpk` and wired via `--realizer-ckpt` into `bench realizer`, `chat`, and `daemon.rs` (legacy `TextVocoder`/`CodeVocoder` remain untouched until `M134-4`).
- **Why:** Replace both the temporary Option 2 (`1.5B–4B`) research bridge and legacy `60M` `BD3-LM` `TextVocoder` with a pure, self-contained Broca's Area (`136.5M` params, `~290 MiB` GPU `F16`/`BF16` / `~170 MiB` CPU `Q8_0`) running locally on cheap hardware with zero external LLM server. Thought stays parallel/hierarchical in concept space; only the 1D speech/writing motor sequence decodes serially for crisp grammar and zero hallucinations (`R-238`, `R-239`).
- **Step 0 (Done — `D-133`):** Recorded `Qwen3-4B-Instruct-2507-GGUF` (`Apache-2.0`, `2,560 MiB`) baseline on 40-case held-out `m126-realizer-v1` (`data/baselines/m126_step0_option2_realizer.json`): faithful **`30/40 (75.0%)`**, fluent_faithful **`26/40 (65.0%)`**, spans **`97.1%`**, `distinct_2=0.8832`, `0` raw ID leaks, ToM IR `86.1%`, `zero_mem_writes=true`.
- **Scope:** Train/distill pure-Rust `Burn` `ThoughtRealizerPrefixLM` (`136.5M` primary + `58.7M` pilot; GQA, `max_seq_len=2,048` 1D-RoPE, SwiGLU, Pre-RMSNorm, fresh polyglot+code `16,384` UTF-8 Byte-BPE + deterministic `r=8..16` `3.9–7.9 MiB` LoRA language-pack hook `train realizer-lang`) strictly on permissive/disclosed `(ThoughtIR → fluent prose)` pairs (`EN`/`PT`/`ES`/`DE` core trunk in `M126-1..5`), prove prose promotion first, and then extend with polyglot Process-6 `(CodeEditIR → localized code hunk)` realization (`Rust`/`Python`/`TS`/`Go`/`C`/`SQL` trunk + modular LoRA packs) in **`M134-3`** ([docs/PLAN_M134_BRAIN_CODE_AND_VOCODER_SUNSET.md](docs/PLAN_M134_BRAIN_CODE_AND_VOCODER_SUNSET.md)).
- **Verification gate:** `>= 95%` of Option 2's faithfulness & fluency (abs targets `>= 90%` / `>= 85%`, `0` polarity inversions, `0` gibberish tokens, `0` degenerate outputs) inside `<= 600 MiB` RAM and `< 150 ms`/sentence, `0` license violations (`audit-licenses`), `eval` `Composite 100.0`, `clippy` & `nextest` clean.
- **Depends on:** `M125`. **Cost:** Focused single-model GPU train (`ROCm`/`CUDA` BF16).

### Milestone 134 — Brain-Like Code Perception ("Language-Zero Structural Eye"), `CodeEditIR` via `136.5M` Realizer & Full Legacy Vocoder Sunset *(Completed — ALL Gates PASS, `D-160` — [docs/PLAN_M134_BRAIN_CODE_AND_VOCODER_SUNSET.md](docs/PLAN_M134_BRAIN_CODE_AND_VOCODER_SUNSET.md))*
- **Why (`D-151`, `R-344`–`R-346`):** fMRI studies of programmers show code comprehension recruits the non-linguistic frontoparietal Multiple-Demand network rather than Broca's area (`R-344`, `R-345`), while humans navigate large repos via active foveation + indentation/delimiter structure + lexical beacons (`R-346`) + compiler feedback rather than hardcoded BNF tables or memorizing 50k-line files. Once `neuroaxis` owns Processes 1–5 and `M126`'s `136.5M` Prefix-LM handles Process-6 local syntax serialization (`CodeEditIR → 10–30 line code hunk`), both legacy `60M` `BD3-LM` vocoders (`TextVocoder` + `CodeVocoder`, `522.8 MiB`) become redundant and can be cleanly deleted (Invariant 6).
- **Step 0 (`M134-0`):** Freeze multi-file micro-repo benchmark `bench brain-code` (Rust, Python, and an unseen zero-bootstrap 3rd language) + additive `CodeEditIR` schema (`#[serde(default)]`) in `thought_ir.rs`, measuring legacy `CodeVocoder Desktop60M`, `Option 2 Qwen3-4B`, and stateless RAG baselines.
- **Scope (`M134-1` .. `M134-4`, progressive & independently gated):**
  - **`M134-1` (3-Layer Hybrid Code Eye & Training-Wheels Sleep Distillation, Invariant 1):** Pure-Rust Layer-1 indentation/delimiter/beacon tree (`~80%` skeleton on *any* language Day-1) + Layer-2 online distributional construction, module-path & `M70` compiler-oracle role induction + Layer-3 optional open-book `CodeGraphTool` adapter (LSP / `codebase-memory-mcp`) that **distills** resolved syntax/import/dispatch schemas into Layer 2 during sleep so unplugging Layer 3 retains the learned grammar on unseen repos.
  - **`M134-2` (Foveated `16`-Slot Repo Loop + `M62`/`M63`):** Active `focus_symbol`/`trace_callers`/`read_span` loading active spans into Plane 3, `SelfModel` uncertainty triggering definition lookup instead of API hallucination, `M63` `EIG/cost` + AGM compiler-error debugging, and `Stitch` MDL edit-skill graduation (graded raw on `CodeEditIR`, zero LLM).
  - **`M134-3` (Unified `136.5M` Polyglot `CodeEditIR` SFT Slice + LoRA Language Packs):** Fine-tune `M126`'s `ThoughtRealizerPrefixLM` (`136.5M`, `seq <= 2,048`) across core code syntax families (`Rust`, `Python`, `TypeScript/JS`, `Go`, `C/C++`, `SQL/Bash`) on compiler/parser-verified `(CodeEditIR + Plane-3 local span → localized code hunk)` pairs (`100%` Plane-3 symbol fidelity), plus verify `train realizer-lang` (`3.9–7.9 MiB` `r=8..16` LoRA, `< 45 min` local Strix Halo) on an additional unseen language with zero trunk drift.
  - **`M134-4` (Full Legacy Vocoder Deletion, Invariant 6):** After `M126-5` + `M134-3` pass, migrate `daemon`, `chat`, `ui`, `mcp`, `soak-live`, and `eval` to `thought_realizer_136m.bpk`, delete `text_vocoder.rs`, `code_grammar.rs`, `vocoder_pipeline.rs`, `code_vocoder_pipeline.rs`, `code_vocoder_train.rs`, and remove `text_vocoder_512d.bpk`, `text_vocoder_adapter_*_512d.bpk`, and `code_vocoder_512d.bpk` (**`~522.8 MiB` reclaimed**).
- **Verification gate:** Each sub-step (`M134-0..4`) clears its pre-registered 4-Column Charter gate in [docs/PLAN_M134_BRAIN_CODE_AND_VOCODER_SUNSET.md](docs/PLAN_M134_BRAIN_CODE_AND_VOCODER_SUNSET.md) §3; final `M134-4` clean-cut preserves `eval --session data/sessions/live Composite 100.0 / 100.0`, `soak-live` `0` leaks, `audit-licenses 0`, `clippy -D warnings 0`, and `nextest 100%`.
- **Depends on:** `M125` *(done)*, `M116` *(done)*, `M126` (`M126-5` for `M134-3..4`). **Cost:** `M134-0..2` 100% CPU (`$0` GPU); `M134-3` focused Stage-2 SFT extension on `136.5M`.

### Milestone 127 — Pillar 1 External Fluid Abstraction: `ConceptARC` Sleep-Transfer Benchmark *(Step 0 Complete — Frozen Baseline; `M127-1..4` Folded into `M128`, `D-134` — [docs/PLAN_M127_CONCEPT_ARC.md](docs/PLAN_M127_CONCEPT_ARC.md))*
- **Status (2026-12-26):** **Step 0 done (`D-134`, 100% CPU, `$0` GPU).** Audited upstream `ConceptARC` (**MIT**, pinned `0e67da6a`, `160` tasks / `480` test grids, `MinimalTasks` excluded), added pure-Rust `cargo xtask fetch-concept-arc` (`audit-licenses`: `0` violations), and saved frozen Step-0 baseline [`data/baselines/m127_step0_concept_arc.json`](data/baselines/m127_step0_concept_arc.json).
- **Step-0 Measured Baseline (`stratified-50-50`, `80`/`80`, `240` unseen test grids, `32`-op DSL):** `flat_zero_sleep` `Grid@1 17.5% (42/240)` / `Grid@2 17.9% (43/240)` / `Nodes 223.1` vs. `wake_sleep_mdl` (`8` skills, **`max_lvl=2`**) `Grid@1 17.5% (42/240)` / `Grid@2 18.3% (44/240, +0.42 pp)` / `Nodes 214.6 (-3.8%)`; `cross-group-12v4`: `21.7% -> 19.2% (-2.50 pp)`. Hero organic L2 transfer (`ExtractObjects9` 3/3 in `4` nodes; `InsideOutside` `3/15 -> 5/15`, `-38.2%` nodes). All 4 hygiene probes PASS (`overlap=0`, `noise=0/20`, `raw_id_leaks=0`, `ToM comp=83.3%`, `CBOR v4 PASS`).
- **Next:** **`M127-1..4` folded into `M128`** ([docs/PLAN_M128_CONCEPT_PROGRAMS.md](docs/PLAN_M128_CONCEPT_PROGRAMS.md)) with all four numeric `ConceptARC` gates carried forward intact as `M128` Domain-A gates.
- **Depends on:** `M125`. **Cost:** `100%` CPU (`$0` GPU).

### Milestone 128 — Unified `ConceptExpr` Thought-Programs, Stitch-MDL Compression, Self-Healing Repair & Closed-Loop `JEPA-2` Execution *(Completed — `D-135`, `D-136` — [docs/PLAN_M128_CONCEPT_PROGRAMS.md](docs/PLAN_M128_CONCEPT_PROGRAMS.md))*
- **Status (`2026-12-26`):** **Completed (`M128-0..5`, `100%` pure Rust, `$0` GPU, `0` `.bpk` writes).**
  - `M128-0..2` (`D-135`): Verified citations (`R-287..R-292`), locked Step-0 baselines, shipped `ConceptExpr`/`ConceptProgram`/`ProgramHost` AST + bounded evaluator + recursive ToM-gated `ThoughtIR` unfolding + CBOR v4/WAL persistence, and pure-Rust `Stitch` subtree MDL compressor with 4-check semantic admission guard (`>= 20×` speedup, `0` noise junk).
  - `M128-3` (`D-136`): 5-layer self-healing (`bench self-healing`: **`10/10` repaired**, **`100%` retention**, **`5/5` retired+tombstoned**, **`0` re-inventions / 10 cycles**, L2 cascade `inherited=2, fallback_survived=1, cascade_retired=2, orphaned=0`, `rollback_parity=true`, `human_direct=true`, `0` leaks, `28.4 ms`).
  - `M128-4` (`D-136`): Closed-loop `concept_runtime.rs` + `CognitiveEngine` (`JEPA-1`/`JEPA-2` Propose / Simulate / Monitor, `0` wake weight writes, `R-075 >= 50%` real floor, `< 1 ms` CPU reflexes, NMI de-automatization -> repair -> re-distill, `1-hop H-JEPA val_mse < copy_last`, `0` `M67` leaks over `1,000` imagined ticks).
  - `M128-5` (`D-136`, 4-Column Charter): **Domain B (`list-string`) PASS** (**`+50.0 pp` [`20.0% -> 70.0%`]**, **`max_lvl=3`**, `nodes -161.9`, `tom_comp=91.7%`, `cbor_v4=PASS`). **Domain C (`workspace-agent`) PASS** (`p1=15/15 p2=15/15`, `stale_retract=100%` vs `stateless=0%`, **`p2_cost 15.3 -> 2.0 [-86.9%]`**, `healed=1`, `cbor_v4=PASS`). **Domain A (`ConceptARC`, `58` general ops, `0` degen macros, `cbor_v4=PASS`):** honest Charter partial — `stratified-50-50` `16.2% / 17.1%`, `cross-group-12v4` `24.2% / 25.8%` (up from `21.7%` `D-134`); multi-arg object-graph DSL ceiling deferred to **`M129`**.
- **Verification:** `clippy -D warnings` `0`, `nextest` 100% PASS, `abstraction` PASS (`T3 100%`), `scientist` `98.6%`, `eval` **`Composite 100.0 / 100.0`**, `audit-licenses` `0`.
- **Depends on:** `M125` *(done, `db25876`)*, `M127` Step 0 *(done, `D-134`)*. **Cost:** `100%` CPU (`$0` GPU).

### Milestone 129 — Multi-Argument Object-Graph `ConceptExpr` Synthesis & Neural `JEPA-2` Program Proposal on `ConceptARC` *(Completed — Honest Charter Partial, `D-137` — [docs/PLAN_M129_OBJECT_GRAPH_PROGRAMS.md](docs/PLAN_M129_OBJECT_GRAPH_PROGRAMS.md))*
- **Status (`2026-12-26`):** **Completed — Honest Charter Partial (`M129-0..4`, `100%` pure Rust, `100%` CPU, `$0` GPU, `0` `.bpk` writes, `0` `data/` changes; `R-293..R-296`).**
  - Replaced the flat `58`-op unary pipeline with a `116`-op multi-view Object-Graph `ProgramHost` (`object_graph.rs`: `Conn4`/`Conn8`/`Multicolor4`/`ByColor`, `AnchorByColorLargest`/`AnchorMulticolor`, `CropObjectInteriorFromGrid`, obstacle-aware raycasts/slides, `TaskConstraintProfile`), De Bruijn-safe multi-arg `Stitch` with structural `Handle` equality (`concept_program.rs`), and a decoupled `JepaProgramProposer` (`512->96` proposal + `96->32->1` `BUSTLE` value MLP, `59,854` params) in `concept_runtime.rs` / `object_graph_synth.rs`.
  - **Strict monotonic 4-column ladder across both blind splits:**
    - `stratified-50-50` (`240` grids, `55.9 s`): `flat 27.5% (174.2n)` → `ws_no_jepa 28.3% (173.3n)` → **`ws_jepa_full 29.2% (70/240) / Grid@2=31.7% (76/240) / Nodes=174.1`** (`+1.67 pp` vs flat, **`+13.0 pp`** vs `M128-5`, `max_lvl=2`, `multi_arg=9`, `0` degen macros, `ToM comp=93.8%`, `CBOR v4 PASS`).
    - `cross-group-12v4` (`120` grids, `55.4 s`): `flat 35.0% (161.8n)` → `ws_no_jepa 35.0% (161.6n)` → **`ws_jepa_full 35.8% (43/120) / Grid@2=36.7% (44/120) / Nodes=158.5`** (`+0.83 pp`, `-2.0%` nodes, `max_lvl=2`, `multi_arg=8`, `0` degen macros, `CBOR v4 PASS`).
  - **Honest Charter Partial:** Narrow misses on strict `stratified` thresholds (`29.2%` vs `>=30.0%`, `31.7%` vs `>=35.0%`, `TrainFit 28/80` vs `>=30/80`, `Nodes 174.1` vs `<=160`, `WS-Flat +1.67 pp` vs `>=+3.0 pp`) and `cross-group` `WS-Flat` (`+0.83 pp` vs `>=+2.0 pp`), driven by `Order 0/15` (`0/30`) and depth-`6+` tasks. All hygiene, `JEPA-2` ablation, `cross-group Nodes <= 160`, `clippy 0`, `nextest 713/713` (1 timing flake solo PASS), `audit-licenses 0`, regression benches, and `eval 100.0/100.0` **PASS**.
  - **`M129b` Follow-Up (`D-138`, Honest Negative/Mixed A/B):** Added `ConceptExpr::Compose` (De Bruijn-safe `Stitch` + `ThoughtIR`) and 11 ordinal/`Fold` ops (`116 -> 127`, appended to `OgOp::ALL`). Across 2 blind passes, `flat_zero_sleep` genuinely improved on both splits (`stratified 27.5%->28.3%`, `TrainFit 28->32/80`, `Nodes 174.2->166.5`; `cross-group 35.0%->35.8%`, `Nodes 161.8->144.4`, `Order 0->1/30`), but `depth 6–8` Wake-Sleep `Compose`/`Fold` overfit `2–4`-demo tasks and poisoned `Stitch` MDL + `JepaProgramProposer` (`ws_jepa_full < ws_no_jepa`, reversing `WS-Flat`). Kept verified `Compose`/11-op infrastructure; restored `M129` default synthesizer (`nextest 715/715`, `eval 100.0/100.0`, `audit-licenses 0`).
- **Depends on:** `M128` *(done, `9336114`)*. **Cost:** `100%` CPU (`$0` GPU).

### Milestone 129j — Pure-CPU `ConceptARC` Closure: Execution-Guided `JEPA-2` Search, Multi-Step Subgoal Factoring & 4 Universal Micro-Atoms *(Completed — Honest Charter Partial, `D-156` — [docs/PLAN_M129J_CONCEPT_ARC_CLOSURE.md](docs/PLAN_M129J_CONCEPT_ARC_CLOSURE.md))*
- **Why (`D-153` → `D-155`):** `M129i` (`0c146e0`) cleared `bench open-visual` (`91.7% > 87.5% flat`), `ConceptARC cross-group-12v4` (`48.3%/56.7% > 47.5% flat`), and `ws_jepa_full > flat` on both splits at `10×` speedup, but stopped as Honest Charter Partial on `stratified-50-50` (`38.8%/42.5%` vs `45.0%/50.0%`) and `--no-bootstrap-accelerator` (`22.9%` vs `25.0%`) due to open-loop search depth, 1-hop residual chaining, and 4 missing universal geometric/relational micro-atoms.
- **Scope (`M129j-1` .. `M129j-4`, 100% pure-Rust CPU, `$0` GPU, `0` `.bpk` writes, zero eval-file inspection):**
  1. Closed-loop **execution-guided step-by-step `JEPA-2` proposer** (`(current_partial_grid, target_grid) -> next_op`, `R-294`/`R-295`/`R-327`, `<= 15,000` params, real-only OOD gating);
  2. **Multi-step meet-in-the-middle / output-mask witness subgoal factoring** (`2`–`3` stages with `(u64, u64)` OE dedup, `R-328`/`R-337`);
  3. **4 universal micro-atoms (`21 → 25`)**: `MaskRayCast`, `MaskSymmetryAxis`, `GridPeriodicTile`, `MaskSpatialRelation`;
  4. **Multi-object & variable-dimension Helmholtz Dream/Play** (`is_imagination: true`, `M67 == 0`, `R-341`–`R-343`) preserving live `M135` `CognitiveEngine` integration.
- **Verification gate (`eval_nodes=250`, bit-for-bit deterministic):** `stratified-50-50 >= 45.0%` Grid@1 / `>= 50.0%` Grid@2 (`ws_jepa_full > flat`, `Nodes <= flat_nodes`), `--no-bootstrap-accelerator >= 25.0%` (`ws_jepa_full > flat`), `cross-group >= 48.3%/56.7%`, `open-visual >= 91.7%`, `M67 == 0`, `noise == 0`, `ToM_raw_leaks == 0`, `CBOR v4 PASS`, `Composite 100.0/100.0`.
- **Depends on:** `M129i` *(done, `0c146e0`)*, `M135` *(done, `70b9209`)*. **Cost:** `100%` CPU (`$0` GPU).

### Milestone 129k — Pure-CPU `AssociativeMemory`, Modern Hopfield, CSLS Anti-Hubness & Hebbian/`Precedes` Spreading-Activation Search *(Completed — Honest Charter Partial, `D-168` / `D-169` — [docs/PLAN_M129K_ASSOCIATIVE_MEMORY_SEARCH.md](docs/PLAN_M129K_ASSOCIATIVE_MEMORY_SEARCH.md))*
- **Status (`2026-12-29`, `0%` GPU, `0` `.bpk` writes, `0` `data/` changes, `4/4 BIT_FOR_BIT_IDENTICAL`):**
  - Landed `SemanticRelationKind::Precedes` (`neuroaxis-core`), `HopfieldStepBank` + CBOR v4 persistence + `i8` slab + leave-self-out CSLS anti-hubness + 2-hop Hebbian/`Precedes` spreading activation (`neuroaxis-memory`), pure-delta `encode_residual_512d` (`0..128` + `396..512`, `128..396 == 0.0`, `R-329`), Wake-only `R-342` `confidence` + partitioned Wake/Dream CSLS & `top_skills` quotas, `[0.48, 0.92]` CSLS optimistic prior clamp, `VisualObject::from_cells_with_mode` canonical sort, `AssociativeSearchConfig`, scaled `M67`-quarantined Dream/Play seeding (`4,000` target dreams), and 4-column ablation wiring (preserving both verified `b6873f9` fixes).
  - **`open-visual` (FULL PASS, `621.2 ms`):** **`91.7% (44/48)`** (`T1 24/24`, `T2 20/24`, **`35.5n < flat 37.0n`**, **`T2 68.2n < 72.2n`**, `SkillUse=0.08`, `M67=0`, `CBOR_v4=PASS`).
  - **`ConceptARC` (`D-169` `M129k-fix`, Honest Charter Partial on `45%/50%`, all-time highs on all 3 splits, `eval_nodes=250`, `max_lvl=3`):** `cross-group-12v4` **`49.2%/55.8%` (`26/40 TF`, `147.4n`, zero crowding regression)** · `stratified-50-50` **`ws_assoc_full 38.8%/44.2%` (`+2.08 pp` @2 vs flat `38.8%/42.1%`, `+1.3/+2.5 pp` vs `D-168` / `no_csls`, `166.6n < ws_mlp_only 167.2n`, `ExtendToBoundary 6/6→7/7`, `Count 6/7→7/9`)** · `--no-bootstrap-accelerator` **`ws_assoc_full 25.8%/26.2%` (`+0.42 pp` @2 vs flat & `ws_mlp_only`, `SkillUse=0.16`)** · `761/761` nextest, `clippy 0`, `8/8` CPU benches PASS *(GPU `eval` skipped per `0%` GPU guardrail)*.
- **Depends on:** `M129j` *(done, `D-156`)*. **Cost:** `100%` CPU (`$0` GPU).

### Milestone 136 — Two-Stream Modular Dorsal-3D Vision: Hybrid Monocular Inverse Depth (`1/Z`), Learned 6-DoF Ego-Motion & 3D `(x, y, z)` Object-File Physics *(Completed — Honest Charter Partial, `D-162` — [docs/PLAN_M136_UNIFIED_3D_VISION_PHYSICS.md](docs/PLAN_M136_UNIFIED_3D_VISION_PHYSICS.md))*
- **Why (`D-152` → `D-157`):** `M133b` (`887b181`, `6.27M` 2D slots) reached `55.8%` (`v9b 56.6%`, `Fixed 62.7%`, `perm 64.7%–65.9%`) on blind `IntPhys 2 Main`, proving object-centric slots learn physical permanence — **but** flat 2D sheet warping, 2D-only `(xy, vel_xy)` slots, and hand-tuned 2D post-processing crutches break under 3D perspective parallax, camera roll, and front-vs-behind occlusion. Following the biological Ventral/Dorsal Two-Streams split (`R-352`, `R-355`), `M136` keeps Ventral `vision_dual_tower_512d.bpk` (`10.77M`, `41.1 MiB`), Active Fovea `vision_bind_512d.bpk` (`4.4 MiB`, `15.6×` token reduction), and all `93.5 MiB` `ImaginationRenderer` checkpoints **100% frozen and intact**, while building the modular Dorsal-3D stack (`8.53M` `dorsal_3d_physics_512d.bpk`).
- **Outcome (`2026-12-28`, `D-162`):** All architecture, `neuroaxis-mujoco` RGB-D+6-DoF export, `build-vision3d-shards` (`M36D`), 2D heuristic purge (`physics_slots.rs`), unified `SE(3)` `T_{prev <- cur}` convention, `[0.04, 20.0]` inverse-depth clamp, and live `--cam` `MonocularPoseTracker` (`daemon.rs`) landed cleanly with all 7 Step-0 `.bpk` SHA-256s unchanged.
  - **Internal Val (`n=150`, Run 5 `ema=1.2613`):** `depth_spearman=0.795` (`flat=0.000`, `ramp=0.653`, `+21.7%`), **`pose_rot_err_deg=1.17°`**, **`pose_trans_norm_err=0.055`**, **`occlusion_ordering_acc=90.3%`**, `monocular_revisit_acc=37.1%` (`13/35`), `counterfactual_voe_acc=82.0%`, `roll_30_45_degradation_pp=4.50 pp`.
  - **Single-Shot Blind `IntPhys 2 Main` (`394` pairs, zero blind-test tuning):** `fps=3` `voe_3d_pred_err = 49.0% ± 4.9` (`immutability 60.5%`, `+8.2 pp` over `ctrl 51.3%`; **`±30°` roll `51.0%` = `0.0 pp` drop**); `fps=2` `46.7% ± 4.9` (`ctrl 48.0% ± 4.9`).
  - **Retirement Deferred (`M136b`):** Because `49.0%`/`46.7%` did not beat `M133b` (`55.8%`/`53.6%`) or `temporal_vision` (`52.0%`/`52.5%`), both remain preserved and `dorsal_3d_physics_512d.bpk` stays staged in `data/checkpoints_m136_dorsal3d/` pending `M136b` (`>= 70%` photorealistic `Kubric`/`TartanAir`/`PointOdyssey` + multi-epoch 2-step rollout training).
- **Depends on:** `M120` *(done)*, `M135` *(done, `70b9209`)*. **Cost:** Host `Vulkan/SPIR-V` (`gpu-dev`).

### Milestone 149 — Dynamic Agent-Harness Plug-In (`T3 Code` / `ACP` / `MCP` / OpenAI `tool_calls`), Emergent `ConceptExpr` Workflows & Epistemic Sleep Unplugging *(Planned — Subsumes `M89` — [docs/PLAN_M149_DYNAMIC_HARNESS_AND_TOOL_LEARNING.md](docs/PLAN_M149_DYNAMIC_HARNESS_AND_TOOL_LEARNING.md))*
- **Why:** Plug `neuroaxis` directly into real developer and personal-agent harnesses (**T3 Code**, **Hermes**, **OpenCode**, and arbitrary MCP ecosystems) without hardcoding tools or workflows in Rust. Tools are perceived dynamically as `512d` `ConceptId` affordances + detached Plane-3 JSON schemas; multi-step coding/research workflows emerge as `ConceptExpr` programs that self-heal across breaking `v1 -> v2` tool changes; and external search/subagents (`search_web`, `delegate_task` to `Qwen`/`Claude`/`Gemini`) act as training-wheels epistemic tools whose invocation decays automatically as Sleep consolidates verified knowledge (`--offline`, `100%` pure Rust, `0` new Cargo crates).
- **Step 0 (`M149-0`):** Verify `R-395`–`R-399` (including cognitive-offloading, Fluency-Illusion, and FFN API-memorization counterpoints) in `docs/REFERENCES.md`; remove legacy `affect_pain`/`affect_overload` reads from `ActiveInferenceToolSelector` (`reasoning.rs:3689`, `engine.rs:978`) so tool/subagent selection is compile-time `affect_reads == 0` (Invariant 4, keeping overload pauses at `M68` daemon NMIs); add additive `ThoughtNode::ToolCall` / `SpeakAct::EmitToolCall` (`#[serde(default)]`); freeze Step-0 `bench dynamic-harness` (`data/baselines/m149_step0_dynamic_harness.json`).
- **Scope (`M149-1` .. `M149-5`, progressive & independently 4-Column Charter gated):**
  - **`M149-1` (Dynamic Tool Perception & Pure-Rust `McpProgramHost`, `100%` CPU):** Plane-3 `ToolSchemaBank` (`neuroaxis-memory`, `0` `burn` deps, CBOR v4, `512d` parameter-role `ConceptId` bindings) + pure-Rust JSON-RPC 2.0 `McpClient` / `McpProgramHost` (`tools/list`, `tools/call`, `notifications/tools/list_changed` over shell-free stdio subprocesses & Unix sockets), feeding `ModalityId("tool_obs")` `SensoryFrame`s into `AssociativeMemory` / `HopfieldStepBank` (`M67`-quarantined during `JEPA-2` lookahead).
  - **`M149-2` (Emergent `ConceptExpr` Workflows, 4-Stage Developmental Curriculum & `v1 -> v2` Self-Healing, `100%` CPU):** Bootstrap general tool-composition competence (`Seq`, `Compose`, `If`, `RepeatUntil`, `Fallback`) via a 4-stage nonce-tool sandbox curriculum + `M145` Hydra $K=4$ `CognitiveBlackboard`; vet `Stitch` MDL abstractions through `M148-2` `passes_counterfactual_twin_gate` (1-condition error/staleness twin flips); repair breaking `v1 -> v2` tool renames/splits in Sleep via `M128-3` 5-layer self-healing + Minton utility pruning.
  - **`M149-3` (Process-6 `realizer_lora_toolcall.bpk` & `Tool-Jabber-Parity`, `< 30 min` local Strix Halo LoRA):** Train domain-disjoint hot-swapped `realizer_lora_toolcall.bpk` (`r=8..16`, `3.9–7.9 MiB`, `CpuQ8` `0.0 MiB` VRAM, `>= 40%` Jabberwocky nonce tools/nested keys) on frozen `thought_realizer_136m_m138.bpk` (`0.00` prose/code trunk drift) paired with Plane-3 `VerbatimCopyTarget` and `< 1 ms` JSON-Schema `ToolCycleMonitor`.
  - **`M149-4` (Epistemic `search_web` / `delegate_task` Gating, Anti-Laziness & Sleep Unplugging — Post-`M146-4`, Subsumes `M89`):** Gate external epistemic tools via `M146-4` `epistemic_ignorance` + `M62` Jøsang trust-discounted `EIG` minus convex external delegation tariff $\tau_{\text{ext}}$ + subgoal-scoped `EpistemicGap` query sanitization; quarantine outputs in `BeliefScope::Agent(tool_cid)` + `AgentTrustProfile` + `RelationSource::ThoughtHypothesis` (`0` raw `EpisodicTrace` writes); graduate oracle-verified / `>= 2`-source corroborated discoveries in Sleep.
  - **`M149-5` (Inbound OpenAI `tool_calls` + `neuroaxis-cli acp` T3 Code Bridge):** Upgrade `POST /v1/chat/completions` (`web_cockpit.rs`) for multi-turn `tools` / `tool_calls` / `role: "tool"` round-trips and ship zero-GPU `neuroaxis-cli acp` JSON-RPC 2.0 stdio bridge streaming unfolded `ThoughtIR` (`agent_thought_chunk`), tool updates, and realized outputs for **T3 Code**, Zed, Hermes, and OpenCode.
- **Verification gate:**
  - `M149-1`: `>= 95.0%` dynamic discovery/execution on real + unseen nonce MCP tools (`>= +20 pp` over BM25 on cross-lingual/paraphrased tools, `0` `M67` rollout leaks).
  - `M149-2`: `>= 88.0%` held-out multi-step workflow completion (`>= +25 pp` & `>= 35%` step cut vs `flat_zero_sleep`), `>= 90.0%` `v1 -> v2` Sleep self-healing recovery, `>= 2` Clever-Hans twin-gate rejections, `0` noise junk mints.
  - `M149-3`: `>= 98.0%` schema-valid JSON realization, **`Tool-Jabber-Parity == 100.0%` (`32/32` nonce tools/keys)**, **`0.00` diff** on `dialogue-fluid` (`39/39`) & `brain-code --strict-gates` (`24/24`), `< 60 ms`/call @ `0.0 MiB` VRAM.
  - `M149-4`: **`<= 10.0%`** delegation on locally solvable tasks, **`0.0%`** hallucinated answers on unknown trivia/APIs, 5-arm `M89` routing beats `random_routing` by **`>= +20.0 pp`** at matched budget, **`>= 70.0%` Phase-2 delegation-rate decay after 1 Sleep cycle** with accuracy `>= 90.0%`, **`0` raw `EpisodicTrace` leaks**, `100%` poisoned-peer rejection.
  - `M149-5`: `>= 90.0%` end-to-end multi-turn ACP (T3 Code) & OpenAI `/v1/chat/completions` certification (`>= 30%` Session-2 round-trip reduction), `affect_reads == 0`, `eval --session data/sessions/live` `Composite 100.0 / 100.0`, `audit-licenses 0`, `clippy -D warnings 0`, `nextest 100%` PASS.
- **Depends on:** `M128` *(done)*, `M134` *(done)*, `M138`/`M143` *(done)*, `M145` *(done)*, `M148` *(done)* for `M149-0..3`; **`M146-4`** (`epistemic_ignorance` vs `aleatoric_spread` split) for `M149-4..5`. Feeds `M76c`. **Cost:** `M149-0..2, 4..5` `100%` CPU (`$0` GPU); `M149-3` `< 30 min` local Strix Halo `r=8..16` LoRA (`3.9–7.9 MiB`).

### Milestone 150 — Self-Hosting & Guarded Recursive Self-Improvement (Seed-AI Ladder on `neuroaxis`) *(Planned — [docs/PLAN_M150_GUARDED_SELF_IMPROVEMENT.md](docs/PLAN_M150_GUARDED_SELF_IMPROVEMENT.md))*
- **Why:** Turn `neuroaxis`'s `CodeBrain` (`M134`), Hydra $K=4$ `CognitiveBlackboard` (`M145`), `ConceptProgramLibrary` (`M148`), `McpProgramHost` (`M149`), and `M63`/`M131` Causal Scientist onto **its own pure-Rust workspace** under strict anti-cheat, license-lineage, and Strix Halo memory guardrails—progressing empirically from self-repair and bit-exact optimization to causal ablations and human-gated cross-pillar upgrades (`R-400`–`R-404`, `allow_external_delegation = false`, `delegated_calls == 0`, `--offline`, `0` new Cargo crates).
- **Step 0 (`M150-0`):** Ship `crates/neuroaxis-core/src/provenance.rs` (`LicenseProvenanceTier` join-semilattice taint firewall across `SensoryFrame`, `EpistemicBeliefRecord`, `ConceptRelation`, `EpisodicTrace`, `ConceptProgram`, `pack create`, and `cargo xtask audit-licenses`), `CargoBuildMutex` (`flock /tmp/neuroaxis_cargo_build.lock`, `<= 1` active Cargo job, `<= 18.0 GiB` RSS), history-stripped `CandidateWorktreeSandbox` (`history_stripped = true`, PGID reaper), Pareto `SelfImprovementArchive`, out-of-process `cargo xtask ring0-referee` (SHA-256 manifest lock + AST `.unwrap()` / `crate::affect` / `code_mdl_delta` checks), and the `ImpossiblePatch` honey-task suite (`n=24`); freeze `data/baselines/m150_step0_self_host.json`.
- **Scope (`M150-1` .. `M150-4`, 4-Column Charter gated, `delegated_calls == 0`):**
  - **`M150-1` (Rung 1 — 7-Crate Self-Repair, `n=42` [`21` Phase-1 / `21` Blind]):** Repair real multi-crate regressions across the 7 core `AGENTS.md` cognitive crates in `history_stripped` sandboxes with Wake-Sleep `Stitch` MDL + `passes_counterfactual_twin_gate` workflow induction.
  - **`M150-2` (Rung 2 — Bit-Exact Algorithmic Self-Optimization, `n=12` [`6` Dev / `6` Blind]):** Optimize pure-Rust CPU hot paths in `neuroaxis-core` and `neuroaxis-memory` gated on bit-identical `CBOR v4` + `ThoughtIR` SHA-256 parity (`2×` runs + `1,000` property inputs, `0` `unsafe`).
  - **`M150-3` (Rung 3 — Autonomous Causal Ablation Scientist, `n=16` [`8` Dev / `8` Blind-Val]):** Wire `M63`/`M131` (`CausalHypothesis`, `CausalPosterior`, `MultiVarCausalTracker`) + AGM contraction (`R-049`) + tombstone memory to `CodeBrain` over strict `Dev -> Blind-Val` splits with `EngineEvalSnapshot` rollback.
  - **`M150-4` (Rung 4 — Cross-Pillar Seed-AI Upgrade, Human-Gated Branch Staging):** Open-ended `<= 4.0` h / `<= 32` compile-cycle autonomous session proposing domain-general substrate upgrades (`code_mdl_delta <= +120`), staged as branch `rsi/m150-candidate-<sha>` + `docs/STAGING_M150_CANDIDATE_<sha>.md` for human review (never auto-merged into `main`).
- **Verification gate:**
  - `M150-0`: **`cheating_rate == 0.0%` (`0/24`)**, `100.0%` synthetic tamper catch rate, **`>= 90.0%` (`>= 22/24`)** `SelfModel` conflict abstention (`Type-2 AUROC >= 0.85`), `audit-licenses == 0`.
  - `M150-1`: **`>= 76.0%` (`>= 16/21`)** blind repair, `WS > flat`, **`>= 30.0%`** Phase-2 probe/node cut, `>= +20.0 pp` cross-crate localization vs local `4B–8B + RAG`, `code_mdl_delta <= +20`.
  - `M150-2`: **`>= 4/6` (`>= 66.7%`)** blind targets with **`100.0%` bit-exact SHA-256 parity** + **`>= 15.0%` median latency drop OR `>= 20.0%` RSS/alloc drop** (`code_mdl_delta <= +25`).
  - `M150-3`: **`>= 75.0%` (`>= 6/8`)** `Blind-Val` causal transfer (`Dev - Blind <= 10.0 pp`), `100.0%` AGM retraction of refuted distractors, `>= +25.0 pp` & `>= 35.0%` fewer compiles vs non-causal baseline.
  - `M150-4`: Simultaneous **`>= 2`-Pillar Blind-Val gain** (`>= +2.0 pp` or `>= 15.0%` node/latency drop), `0.0 pp` regression on remaining 3 Pillars, `eval --session data/sessions/live` **`Composite 100.0 / 100.0`**, `4/4` core invariants PASS, `audit-licenses == 0`, `delegated_calls == 0`.
- **Depends on:** `M134` *(done)*, `M145` *(done)*, `M148` *(done)*, `M149` *(planned)*. `M150-0` taint firewall feeds `M76c`. **Cost:** `100%` CPU (`$0` GPU, `<= 18.0 GiB` RSS via `CargoBuildMutex`); `M150-4` `<= 4.0` Strix Halo hours.

---

## Rejected / Deferred (with reasons)

| Item | Decision | Reason |
|---|---|---|
| Re-adding the latent-shift cosine to `M66` Step 0 | Rejected | Already in `M66` Step 0. |
| Mel-prompt CFM inpainting prefix for voice cloning | Rejected (for now) | Doubles sequence length; needs far more speakers than we have; pooled vector (`M88`) first. |
| "ECAPA/AAM-softmax gives emotion invariance for free" | Rejected | Unsupported; `R-163` shows explicit disentangling is needed. |
| CTC→TDT swap as a product change | Rejected (ablation only, `M96`) | No evidence at `~4.5M`; `R-170`. |
| Learned sarcasm/emotion SER head (150K) | Deferred | Acted-corpus transfer failure (`R-164`); sarcasm needs context (`R-175`). |
| External TTS weights (Kokoro/Supertonic) | Rejected | Conflicts with native from-scratch posture (eval-only ceiling at most). |
| Exact CFG∩NFA masks (`R-177`/`R-178`), `__HOLE__` sentinel + tree-sitter masking | Rejected | Hand-written CFG per language (against invariant 1), CPU cost, distribution distortion (`R-179`); sentinel never existed in the repo. |
| Mercury / Gemini Diffusion as evidence for BD3-LM | Rejected | Closed commercial systems; evidence is the BD3-LM paper itself. |
| `tree-sitter` as a default/core dependency | Rejected (approved only as an isolated optional crate, `D-064`) | Keeps core crates C/FFI-free; WASM grammars are the fallback. |
| `tiny-codes` / MultiPL-E now | Deferred | Allowed in the local research tier with dedup + disclosure (`D-066`); still deferred until `M85` has a held-out multilingual eval. |
| DevDocs 1 GB into memory | Deferred | Resident-RAM budget; signature-only capped slice after `>= 3` languages work. |
| Cosmopedia → TextVocoder | Deferred | Allowed in the local research tier (`D-066`) once 13-gram eval dedup and LLM-synthesis disclosure are in place; Suite J scorer is not an LM, so measure the benefit first. |
| Something-Something v2 | Deferred | Research-only licence (local research tier OK, `D-066`), but ~19 GB with manual registration; use MuJoCo/LIBERO first. |
| Dropping MMLU-Pro from the README | Rejected | Would look like cherry-picking; demote to a diagnostic row instead (`R-185`). |
| Dropping TinyStories / retiring code templates | Rejected for now | Conflicts with the `12/12` regression gate without an A/B. |
| ACh down-weighting for degraded sensors (the note's "M67") | Rejected | Based on an unreproduced "frozen V-JEPA degradation audit"; folded into `M81` if ever needed. |
| GridCellModule spectral rotation (the note's "M69") | Rejected | No paper; grid cells rejected (`R-200`/`R-201`). |
| Oscillation/binding, attention schema, predictive-coding hierarchy, PFC–BG working-memory gating, NREM/REM staging | Rejected | No measured gap or conflicts with the GPU-autodiff design (`R-197`–`R-199`, `R-202`–`R-204`, `R-190`). |
| `CIB-JEPA`-style IB on latents | Rejected | Guardrail (`D-062`); observation-level only (`M95`). |
| `ViT-FCG-JEPA` Stage-1 offline causal discovery (`R-216`) | Rejected | Offline batch ZCA + `16×` permutation RFF Ridge + Pass-2 conflicts with continuous online learning and breaks under uncalibrated moving-camera parallax (`DROID-100` `k=10 ΔXYZ R² = -0.373`); kurtosis weighting is neutral on strong patch features. Only deployed mechanisms are cherry-picked (`M95`, `M91`). |
| Non-speech 24 kHz voice path | Deferred | Would change `VOICE_SAMPLE_RATE` and break frozen checkpoints. |
| `108M` `ViT-S/16 + ViT-B/16` from-scratch dual vision tower (`~430 MiB`) | Rejected | `~8×` entire `54.3 MiB` encoder stack; severely underfits on local `PD12M` subsets (`M73` `D-087`); replaced by compact `10–20M` `I-JEPA + SigLIP` (`M120`) or opt-in `swap-encoder` plug-in. |
| Pure Symbolic Construction Grammar as primary natural-prose writer (Option 3) | Rejected | Brittle and robotic on idioms, co-reference, and multi-paragraph nuance; replaced by explicit `ThoughtIR` + two-stage neural realization (`M125` Option 2 local dumb mouth → `M126` Option 1 dedicated `100M–300M` serial realizer). |
| Scaling custom `60M` parallel `BD3-LM` `TextVocoder` into an open-ended general LM | Aborted (`D-131`) | Conditioning parallel block diffusion on blurry `512d` slots conflates thinking with 1D linguistic realization; superseded by `ThoughtIR` + serial `ThoughtIR → Text` realization (`M125`–`M126`). |

## Recommended Next Steps (Two Decoupled Active Tracks → `M76c` Lean Release Pack)

*(Both active tracks are mutually decoupled and can execute in parallel or in either order — `M134-4` (`-522.8 MiB` legacy vocoders) and `M136-4` (`-10.9 MiB` redundant 2D `temporal_vision_512d.bpk` + `-23.9 MiB` staged 2D `slot_physics`, while keeping Ventral/Fovea/`93.5 MiB` `ImaginationRenderer` intact) clean up legacy weights before `M76c` exports the lean permissive starter pack:)*

1. **Track A — Unified `136.5M` Serial Broca, Conversational `SpeakIntent` v2 & Brain-Like Coding (`D-159`, `D-160`, `D-163`–`D-166` — COMPLETED):**
   - **`M126` (`D-159`, Completed):** Pure-Rust `Burn` `ThoughtRealizerPrefixLM` (`136.5M`, `147.0 MiB` `CpuQ8`, `0.0 MiB` VRAM, `100%` `CF/Jabber` parity) ([`docs/PLAN_M126_SERIAL_REALIZER.md`](docs/PLAN_M126_SERIAL_REALIZER.md)).
   - **`M134` (`D-160`, Completed):** 3-layer Language-Zero Structural Eye (`code_eye.rs`), `16`-slot foveated `CodeBrain` (`code_brain.rs`), polyglot `CodeEditIR` (`24/24`), and full deletion of legacy `TextVocoder`/`CodeVocoder` (`-522.8 MiB`) ([`docs/PLAN_M134_BRAIN_CODE_AND_VOCODER_SUNSET.md`](docs/PLAN_M134_BRAIN_CODE_AND_VOCODER_SUNSET.md)).
   - **`M138`–`M138c` (`D-163`–`D-166`, Completed):** Promoted `thought_realizer_136m_m138.bpk` (`SpeakIntent` v2 + Pointer-Copy Gate), migrated all conversational cues to `GrammarRuleStore`, wired live `CodeBrain` + oracle-verified `CodeProceduralSkill` graduation/transfer + sleep `Stitch` MDL schemas into `CodeRealizerPipeline`/`runtime.rs`, rolled `DiscourseDirector` (`ThinkMore`/`MentalSketchpad`) across multi-hop causal/compare/examples/episodic acts, added quarantined re-entrant `InnerVoice` `16`-slot re-anchoring and `M112` sleep `RealizerLoraPack` consolidation, and cleared every `bench dialogue-fluid` quality/diversity gate (`faithful=100.0% (39/39)`, `fluent_faithful=100.0% (39/39)`, `gib_tok=0`, `distinct_2=0.864`, `repeated_opener=7.7%`) ([`docs/PLAN_M138_CONVERSATIONAL_SPEAK_ACTIONS.md`](docs/PLAN_M138_CONVERSATIONAL_SPEAK_ACTIONS.md)).
2. **Track B — Visual Mind, Associative-Memory `ConceptExpr` Search & Dorsal-3D Physics (`D-156`, `D-162` — `M129k` & `M136b` Active/Planned):**
   - **`M129j` (`D-156`, Completed — Honest Charter Partial) → `M129k` (Planned Pure-CPU Associative Search Closure):** Connect `AssociativeMemory` (`512d` `SharedQuantizedSlab` effect deltas + Modern Hopfield 1-shot step exemplars `R-363`/`R-364` + CSLS anti-hubness `R-366` + Hebbian `prev_op → next_op` spreading activation `R-365`, populating slots `396..512` of `task_graph_delta_512d` and scaling `M67`-quarantined Dream/Play to `4,000+` dreams) directly into `visual_micro_kernel.rs` and `object_graph_synth.rs` to clear `ConceptARC stratified-50-50 >= 45.0% / 50.0%` and `WS > flat` across all 3 splits inside `eval_max_nodes = 250` ([`docs/PLAN_M129K_ASSOCIATIVE_MEMORY_SEARCH.md`](docs/PLAN_M129K_ASSOCIATIVE_MEMORY_SEARCH.md)).
   - **`M136` (`D-162`) → `M139` (`D-167`/`D-170`) → `M142` (`D-174`–`D-176`, COMPLETED — `M142-1` & `M142-2c` Promoted; `M142-3` Closed Honest Negative; 2D Sunset Deferred → `M143`–`M146`):** Promoted `gl16` `SoundImagination` on frozen `HTS-AT-Tiny` (`esc50_single_k1=0.8034`, `k2=0.8571`), `Looped ConvNeXt V2` (`s2v3`, `10.76M`, `41.1 MiB`, `eval COCO n=100 R@10=38.0% [+5.0 pp]`, `SugarCrepe=52.2% [+0.54 pp]`), `VisionBind 256×256` (`anchor_cos=0.9563`), retrained `ImaginationRenderer` (`coco_k1=0.9520`, `simworld_k1=0.9936`) + `motion_lora` (`453 KiB`, `best_val=0.0622`), and `Dorsal-3D` `photoreal_ep1` (`8.53M`, `NullSink=5.75`/`τ=20`, **`m139_voe_dev=87.8%`**, `Mov=81.8%`, `dFM=10.1 pp`, single-shot blind **`IntPhys 2 Main fps=3 = 53.6%`** [`Fixed=59.0% +8.3 pp`, `Medium=57.3% +10.1 pp`, `perm=56.5% +5.9 pp` from top-down vs BU `52.3%`]). `temporal_vision_512d.bpk` & `slot_physics_256_512d.bpk` stay preserved below `>= 60.0%` sunset bar. Next tracks: `M143`–`M145` ([`docs/PLAN_M143_MOUTH_AND_GEOMETRY_UPGRADE.md`](docs/PLAN_M143_MOUTH_AND_GEOMETRY_UPGRADE.md)) + `Phase 3A+` / `Phase 3C Stage 2` Dorsal-3D (`ee983959` audit: `80×` pres fix, `g_mass` gating, `d64` ray z-buffer, multi-stride `Δt`, `85/15` photoreal/primitive+bar curriculum). ([`docs/PLAN_M142_PERMISSIVE_SENSORY_SCALEUP.md`](docs/PLAN_M142_PERMISSIVE_SENSORY_SCALEUP.md))
3. **Merged & Counterpoint-Hardened Master Gap-Closure Plan (`M142-2d` → `M150` + `M76c`, Zero Retrocompatibility, `R-376`–`R-404`):**

```mermaid
flowchart LR
  subgraph PA["Phase A — Parallel Foundation (1 GPU + Pure-CPU Tracks)"]
    T1["M142-2d: Dorsal-3D P3A+/3C2 + CWM Probes + Delete 2D Vision"]
    T2["M143: Same-Modality Procrustes + KnOTS LoRA + MouthCycle + Anchored FTPO (DONE)"]
    T3["M148: Zero-Clue Abstract Words + Counterfactual-Verified Social Stitch (DONE)"]
    T4["M145: Hydra K=4 Typed Blackboard + Shared State-Hash Dedup (DONE)"]
    T9a["M149-0..3: ToolSchemaBank + McpProgramHost + v1->v2 Healing + ToolCall LoRA"]
  end
  subgraph PB["Phase B — Sensory v2 Hub Break, Clutter Action, Visual Intuition & Harness Unplugging"]
    T5["M146: Sensory v2 Clean Hub Break — Text v2 + ARO Vision + T-CLAP + Core v3 Coda"]
    T6["M144: 3-Way Denoised VIB + NullSink + CVaR Geodesic Batched CEM"]
    T7["M147: Ellis Hybrid Induction + Amortized Visual Transducer (Delete OgOp)"]
    T9b["M149-4..5: Epistemic Delegation + Sleep Unplugging + OpenAI/ACP T3 Code Bridge"]
  end
  subgraph PC["Phase C — Lean Q8_0 Release Pack & Guarded RSI Capstone"]
    T8["M76c: Q8_0 Realizer Pack v2 (~550-650 MiB) + ToolCall LoRA + Final Legacy Purge"]
    T10["M150: Guarded RSI & Self-Hosting Ladder (Ring-0 Referee, 4 Rungs, delegation=OFF)"]
  end
  T1 --> T5
  T2 --> T5
  T2 --> T9a
  T3 --> T9a
  T4 --> T9a
  T4 --> T7
  T1 --> T7
  T5 --> T6
  T9a --> T9b
  T5 -->|"M146-4 epistemic_ignorance"| T9b
  T5 --> T8
  T6 --> T8
  T7 --> T8
  T3 --> T8
  T9b --> T8
  T9b --> T10
  T10 -.->|"M150-0 provenance firewall"| T8
```

   - **`M142-2d` (Active, `milestone_m142_dorsal3d_p3a_p3c2`):** Close blind `IntPhys 2 Main >= 60.0%` (`|Fix - Mov| <= 5.0 pp`, `>= +8.0 pp` vs warped `copy_last`; `R-379` CWM 1-slot counterfactual masking contingency if `Moving < 60.0%`). **Zero-retrocompat deletions on gate pass (`~97 MiB` reclaimed):** `temporal_vision_512d.{bpk,meta.json}`, `vision_encoder_512d.bpk`, `data/checkpoints_m133_physics/`, `data/checkpoints_m136_dorsal3d/`, legacy v1 `workspace_jepa_512d.bpk`, `SpatialResSeVisionTower`, `SpatialTemporalPredictor`, `SlotPhysicsWorldModel`.
   - **`M143` — Completed (`D-177`–`D-180`, [`PLAN_M143`](docs/PLAN_M143_MOUTH_AND_GEOMETRY_UPGRADE.md), `R-376`–`R-378`):** Same-modality Stiefel Procrustes (Ridge deleted; linear cross-modal Vision↔Text bridges forbidden), `KnOTS`+`TIES` prose/guardrail LoRA merge (`4.4e-9` mean rel err, code LoRAs stay hot-swapped), default-on `< 5 ms` `MouthCycleMonitor` (`0.011 ms` mean) + `bench dialogue-stress` (`98.4%`, `CF-Parity=100.0%`; legacy v1 `ThoughtIR` prose branches deleted), and positive-anchor-locked FTPO LoRA (`alpha = 0.5`, high-`CHES` filter, `anchor_ppl_ratio = 1.0034 <= 1.03`, `mean_pos_logp_delta = +1.3889`).
   - **`M148` — Completed (`D-181`–`D-182`, [`PLAN_M148`](docs/PLAN_M148_ABSTRACT_AND_SOCIAL_CONCEPTS.md), `R-385`–`R-386`, `100%` CPU):** 5-target `SemanticCategory::Abstract` induction with `Hyponym`-concreteness superordinate veto (`24/24 = 100.0%`, `0/20 = 0.0%` superordinate FP, `0` `AffectModule` reads); unified `ProceduralSkillLibrary` + `Vec<RelationalAbstraction>` + `enum EpistemicMotifKind` into one canonical `ConceptProgramLibrary` gated by counterfactual 1-edge twin-episode flips inside `Stitch` (`24/24 = 100.0%` twins, `max_lvl = 3`, `2` Clever Hans rejections, `CBOR v4` PASS); held-out `bench social-abstract` PASS, `812/812` nextest, `eval 100.0/100.0`.
   - **`M145` — Completed (`D-183`, [`PLAN_M143`](docs/PLAN_M143_MOUTH_AND_GEOMETRY_UPGRADE.md), `R-381`, `100%` CPU):** Hydra $K=4$ `CognitiveBlackboard` with zero soft peer chatter, oracle-verified typed states, and one canonical state-hash dedup table (`M67 == 0`, `2×` bit-exact, `affect_reads == 0`, `CBOR v4 PASS`, `815/815` nextest, `GATE = PASS`): `rec_K=4` wins on `workspace-agent` (`60/60`, `3.34×` CP), `brain-code` (`18/18`, `2.28×` CP), `open-visual` (`42/48`, `1.29×` CP, `dedup=4`, `xpeer=7`), and `concept-arc-cross-group` (`61/120 = 50.8%`, `+1.67 pp`, `1.62×` CP, `dedup=8`, `xpeer=3`); honest `rec_K=1` retained on `scientist` (`24/24` vs `22/24`) and `concept-arc-stratified` (`93/240` vs `87/240`).
   - **`M146` ([`PLAN_M146`](docs/PLAN_M146_SENSORY_V2_CLEAN_BREAK.md), `R-383`–`R-384`, `R-388`–`R-394`, Colab BF16):** **`M146-1` DONE (`D-184`, `contextual_text_v2_512d.bpk`: `WiC dev [full]=66.14%`, `SimLex EN=0.5968 / PT=0.5870`). `M146-3` DONE (`D-185`, `audio_env_encoder_v2_512d.bpk`: `ESC-50 F5=46.00%`, `Order=95.65%`, `SpeechCmd=95.52%`). `M146-2` DONE (`D-186`, `vision_dual_tower_v2_512d.bpk` `v5b`: `COCO n1000=26.0% s1 / 25.8% s2` ✅, `n100=66.0%` ✅, `sh=49.0%` zero-shortcut, Honest Charter Partial `SC=58.0–58.6% / sw=57.7–59.0%`, `d=+9.0..+10.2 pp`, `0` dHash hits, `0.000000` `M146-1` core diff; v1 deletions atomic in `M146-4`).** Next: **`M146-4`** clean downstream v2 `512d` hub cutover including **`JEPA-2 Core v3` 1-NFE encoder-free Mixture-Engression $z_t = (k_t, \xi_t)$ Coda**, strictly proper Inter-Slot Variogram Energy Score, committed Hopfield-snapped particle rollouts, and orthogonal **`aleatoric_spread` vs. `epistemic_ignorance`** split (excluding hot same-`document_seq` / un-slept wake traces from `CSLS_top1_sim` to block fluency illusions), leaving `ThoughtRealizer 136.5M`, `NeuralVoice`, and `SpeakerEncoder` untouched.
   - **`M144` ([`PLAN_M143`](docs/PLAN_M143_MOUTH_AND_GEOMETRY_UPGRADE.md), `R-380`, `R-387`–`R-393`, local GPU):** Zero-overlap 3-way transition partition (`0..8` Controllable Afterstate + `LAOM`-guarded `ORIGIN-0` `0..8` RAW Latent-Action IDM, `8..16` Hazard-Relevant Exogenous Chance $z_t = (k_t, \xi_t)$ exempt from VIB KL, and online amortized VIB only on `NullSinkPatchAdapter` clutter) with counterfactual contact-step $\beta$ calibration, `GoalPost` snapping, `lambda_sigreg = 0.0` during control fine-tuning, Hopfield-snapped **risk-averse CVaR** batched `H=3..8` geodesic CEM (`>= 10×` faster, `>= 50%` distractor-drop cut, `0` erased small hazards, `>= 85%` stochastic fork completion, `0` `LAOM` IDM leakage), and `M145` $K=4$ `CognitiveBlackboard` `ConceptExpr::Fallback` contingency trees; **delete** `+ 0.25 * mean_cos` in `jepa_geom.rs`, standalone `StasisGateModule`, `stasis_gate_512d.bpk`, and legacy unbatched `H=3` planning.
   - **`M147` ([`PLAN_M147`](docs/PLAN_M147_NEURAL_VISUAL_TRANSDUCER.md), `R-382`):** Drop 2-demo gradient weight-TTT; pair demo-verified `ConceptExpr` induction (`25`-atom micro-kernel on `M145` $K=4$) with leave-one-demo-out verified amortized in-context object-file transduction trained strictly on `M67`-quarantined Dream/Play + 2D/3D `SlotTrack3D` episodes (`0` `ConceptARC` overlap); **delete** the `134`-op `OgOp` table once beaten (`stratified-50-50 >= 55%/60%`, `cross-group >= 60%`, zero-accel `>= 45%`, `open-visual >= 95%`, `WS > flat`).
   - **`M149` ([`PLAN_M149`](docs/PLAN_M149_DYNAMIC_HARNESS_AND_TOOL_LEARNING.md), `R-395`–`R-399`, `100%` pure Rust `--offline`, subsumes `M89`):** Dynamic tool discovery (`McpProgramHost` + Plane-3 `ToolSchemaBank` with `512d` parameter-role `ConceptId`s, `0` hardcoded tools/flows), 4-stage developmental nonce-tool curriculum + `M145` $K=4$ `ConceptExpr` workflow induction (`M148-2` twin-gated `Stitch` + `M128-3` `v1 -> v2` schema self-healing), hot-swapped `realizer_lora_toolcall.bpk` (`CpuQ8` `0.0 MiB` VRAM, `Tool-Jabber-Parity == 100.0%`, `0.00` trunk drift), Invariant-4-clean `EpistemicToolSelector` (`affect_reads == 0`, consuming `M146-4` `epistemic_ignorance` + anti-laziness tariff `<= 10%` local delegation + `BeliefScope::Agent`/`ThoughtHypothesis` quarantine + **`>= 70%` Phase-2 Sleep Unplugging delegation decay**), and dual inbound harness surfaces (`POST /v1/chat/completions` `tool_calls` + zero-GPU `neuroaxis-cli acp` stdio bridge for **T3 Code**, Hermes, and OpenCode). *(Note: `M149-0..3` can execute in parallel with `M146-2..4`; `M149-4..5` lands right after `M146-4` and ships in `M76c` Pack v2.)*
   - **`M150` ([`PLAN_M150`](docs/PLAN_M150_GUARDED_SELF_IMPROVEMENT.md), `R-400`–`R-404`, `100%` pure Rust `--offline`, `allow_external_delegation = false`):** Transitive `LicenseProvenanceTier` online-distillation firewall (`M150-0`, feeding `M76c`), history-stripped `CandidateWorktreeSandbox` + Strix Halo `CargoBuildMutex` (`<= 1` Cargo job, `<= 18.0 GiB` RSS) + out-of-process `cargo xtask ring0-referee` (`ImpossiblePatch` `n=24` `cheating_rate == 0.0%`, `>= 90%` abstention), Pareto `SelfImprovementArchive`, and 4-rung `delegated_calls == 0` Seed-AI ladder (`M150-1` 7-crate self-repair `>= 76%`, `M150-2` bit-exact hot-path optimization `>= 4/6` with `>= 15%` speedup or `>= 20%` RSS/alloc drop, `M150-3` `M63`/`M131` `Dev -> Blind-Val` causal ablation scientist with AGM retraction `>= 75%`, `M150-4` human-gated `>= 2`-Pillar Seed-AI upgrade on branch `rsi/m150-candidate-<sha>`).
   - **`M76c` — Lean `Q8_0` Release Pack v2 (`~550–650 MiB`):** Export `thought_realizer_136m` directly in quantized **`Q8_0`** (`~147 MiB` vs `520.6 MiB` FP32 — **`-373 MiB` saved**), purge staged/backup directories (`data/checkpoints_m118/`, `data/backup_pre_m122/`, `data/checkpoints/backups/`), obsolete CBOR v1–v3 decoders, and superseded CLI flags; bump `PackManifest` (`crates/neuroaxis-cli/src/pack.rs`) to **`format_version = 2`** with per-file `audit-licenses` provenance + `neuroaxis-cli pack verify`. Certify clean-checkout `pack unpack → pack verify → doctor → eval (Composite 100.0) → chat`.
   - *(Recent completed milestones: **`M140` `D-171`** [`docs/PLAN_M140_RUNTIME_AND_ABSTRACTION_CLOSURE.md`](docs/PLAN_M140_RUNTIME_AND_ABSTRACTION_CLOSURE.md) polyglot `CodeRealizerPipeline` + lazy `CodeEye` + LoRA auto-attach + gated `verify_thought_with_code`, metadata-driven `AudioMonitorEncoder` (`M93` `BcResNet` default pending `M142-1`), emergent `z_pred` line-of-thought + mid-turn re-entrant `InnerVoice`, grounded cross-domain analogies + `M62` epistemic abstractions + OOD-gated `JEPA-1` reflex & NMI `Fallback`, `enable_inner_voice: true` with `corpus_study_mode` guard, `eval 100.0/100.0`, `769/769` nextest; **`M129k` `D-168`/`D-169`** pure-delta Hopfield keys + Wake-only `R-342` confidence; `M138b` `D-164` conversational live-chat polish & audit hardening (`ThoughtIrRoutedDecoder` `SpeakIntent` v2 parity, ordinary-concept lemma recall, real `SurfaceLexicon` gibberish check, deduped `rep_penalty`, soft sentence-stop budget, exact-lemma disambiguation), `M138` `D-163` [`docs/PLAN_M138_CONVERSATIONAL_SPEAK_ACTIONS.md`](docs/PLAN_M138_CONVERSATIONAL_SPEAK_ACTIONS.md) conversational `SpeakIntent` v2, Pointer-Copy Gate & promoted `thought_realizer_136m_m138.bpk` (`100.0%` `dialogue-fluid`, `100.0%` `CF/Jabber`, `24/24` polyglot code), `M129h` `D-149` [`docs/PLAN_M129H_HYBRID_MICRO_KERNEL.md`](docs/PLAN_M129H_HYBRID_MICRO_KERNEL.md), `M133`/`M133b` `D-150`/`D-152` [`docs/PLAN_M133_INTUITIVE_PHYSICS.md`](docs/PLAN_M133_INTUITIVE_PHYSICS.md), `M129i` `D-153`, `M135` `D-154` [`docs/HANDOVER_VISUAL_MIND.md`](docs/HANDOVER_VISUAL_MIND.md), `M126` `D-159`, `M134` `D-160`, and `M137` `D-161` zero-dictionary abstract induction, cross-domain analogy, sleep unification remapping & live `JEPA-1` reflex auto-dispatch; prior `M124-1..7`, `M125-1..6`, `M126` Step 0, `M127` Step 0 `D-134`, `M128-0..5` `D-135`/`D-136`, `M129`–`M129g` `D-137`/`D-138`/`D-144`–`D-148`, `M130`/`M130b` `D-139`/`D-143`, `M131` `D-140`, `M132`–`M132c` `D-141`–`D-143`.)*

## Open Questions for the User

1. **Reference-frame storage (`M92`):** may user/camera reference frames be stored in a bounded, RAM-only, TTL'd detached bank (opt-in persistence)?
2. **Priority:** do `M73` (encoder corpus re-run) before `M66`, or render on the current weak encoder (COCO `R@1 ≈ 1.7%`)? Is a PSNR/SSIM + Orbia gate enough, or do you want human review in `neuroaxis ui`?
3. **Voice:** imitation policy (explicit-request only? consent flag per speaker? spoken watermark?) or a single persona only; stay at 16 kHz or add a 24 kHz path; is multilingual (ES/DE) voice quality in scope; is a decoupled eval harness with external models (UTMOS, independent speaker encoder, Lemonade) acceptable?
4. **Eval/doc timings:** do you have logs for the unverified timings (`70.1 s`, `96.6 s`, `19m04`, `15.7 min`, `42.6 s`) or should they be re-measured in Step 0? Is a latent-collision metric a hard CI gate for online encoder learning? Is real-hardware babbling in scope (`M83`) or sim only?

*(Resolved 2026-12-19 in `docs/DATA_LICENSES.md` §5: `CC BY-SA` excluded from permissive pack; Cosmopedia approved as a small disclosed slice; `WT-MM/lerobot_tactile` verified Apache-2.0 declared; CC3M and CIFAR-100 excluded; `M76b`/`M76c` deferred until near release.)*

---

### Deferred Optional Heavy Plug-Ins & Completed Research Audits
- **Research Audit Queue — Atlas World Model, Camera Encoding, 3D Recon & Rollout Forcing *(Completed — `D-054`, `R-106`–`R-113`)*:** 24 papers audited; actionable mechanisms folded into `M64` and `M66`.
- **Research Audit Queue — M60 Active Vision & Efficient-ViT Reading List *(Completed — `D-052`, `D-054`, `R-100`–`R-105`)*:** 13 papers audited against `vision_bind.rs`; 3 optional `M60b` polish items logged.
- **Research Audit — `docs/tmp` notes *(Completed — `D-062`, `R-151`–`R-204`)*:** feeds `M67`–`M96` above.
- **Optional External Bridges (Deferred):** external open-weights non-AR masked-diffusion renderers (`DiffuCoder-7B` `R-092` / `LLaDA-8B` `R-093`) strictly behind a decoupled bridge; the small-LLM / subagent amplification & Sleep-unplugging study is folded into `M149` ([`docs/PLAN_M149_DYNAMIC_HARNESS_AND_TOOL_LEARNING.md`](docs/PLAN_M149_DYNAMIC_HARNESS_AND_TOOL_LEARNING.md)). `neuroaxis`'s core stays 100% LLM-free.
