# Milestone `M143`–`M146` — Unified 5-Pillar Post-`M142` Upgrade Plan & Handover (`M143` Plato's Key & Broca Mouth Guardrails, `M144` ViT-FCG-JEPA v3.1 Embodied World Model, `M145` Hydra `CognitiveBlackboard`, `M142-2c`/`M146` `Looped ConvNeXt V2`)

> **Status (`2026-12-30`, Branch `milestone_m142_sensory_scaleup` → `M143`–`M146`):** Pre-registered engineering specification and durable handover covering (1) closure of active `M142` sensory scale-up tracks (`M142-1`, `M142-2b`, `M142-3`) and (2) the validated 5-pillar upgrade roadmap (`M143`, `M144`, `M145`, and `M142-2c`/`M146` `Looped ConvNeXt V2`).

---

## 0. Standing Rules, Hardware Guardrails & Locked Baselines

- **Standing Research Rule:** Whenever any benchmark or training run yields an unexpected result, spawn a read-only **`Gemini Carbon (High)`** research subagent (`TypeName: "research"`, `Model: "Gemini Carbon (High)"`) to adversarially audit code, math, and data assumptions before guessing or re-running (querying `codebase-memory-mcp` graph & `check_index_coverage` in the parent first).
- **Hardware & Build Hygiene (AMD Strix Halo — `32 GiB` VRAM / `30 GiB` RAM):**
  - Always use `CARGO_TARGET_DIR=/var/home/eberlitz/.cache/neuroaxis_target_m139`, pass `--offline`, use `--profile gpu-dev` for GPU trainers/benchmarks, and **never run concurrent Cargo builds**.
  - Before any build, train, or eval command, verify zero active jobs:
    ```bash
    pgrep -ax 'cargo|rustc|clippy-driver|cargo-nextest|neuroaxis-cli' || true
    ```
  - Do **not** push to `origin` without explicit user approval; do **not** edit `AGENTS.md` on routine milestones.

### Read-Only Step-0 Baseline SHA-256 Locks (Preserve Until Explicit Promotion Gate Passes)

| Asset | SHA-256 / Reference Baseline |
|---|---|
| `data/checkpoints/vision_dual_tower_512d.bpk` | `29ff903fbdbb9fbdbc75e5cd47b733039f459ada445d86522fd6056743a2a87d` (`10.77M`, `16×16`, `val_r1=19.14%`, `val_r10=59.57%`, `val_negclip=84.77%`) |
| `data/checkpoints/vision_bind_512d.bpk` | `416b1a23e1e065729b7e9e5f9f0ec0da1e6df8af3c3c827cd1d30eb605db43ff` (`val_negclip_base=89.68%`, `val_negclip_bound=91.92%`) |
| `data/checkpoints/imagination_arm_b_512d.bpk` | `82bb51c440bf5eba225ba1ee1a7f10e1e072ede56f2053a17b1547568ab5556d` |
| `data/checkpoints/imagination_arm_c_ref_512d.bpk` | `f94ffca446934485c870a1131ad5ac51a329f12d8cfa9a88d53adedc9a1e0652` |
| `data/checkpoints/imagination_motion_lora_512d.bpk` | `e848eb404e2634319ed2bf804f247a9e7f192b47a900ed05a1e128c48812a9ef` |
| `data/checkpoints/temporal_vision_512d.bpk` *(2D sunset candidate)* | `b98898513167b577022fb7223fe55c6c8e1e133aea5641b0e814615ba9b8a3a4` |
| `data/checkpoints_m133_physics/slot_physics_256_512d.bpk` *(2D sunset candidate)* | `de9a7954c12d5d5ab409b3b274a8b1dd5ce32e535fb6d3d6dc0a76c837be1de4` |
| `data/checkpoints/thought_realizer_136m_m138.bpk` | `e27e12c6e375159046dc657ebc1053a865f7a655d5915238949632aca56467e6` |
| `data/sessions/live/memory.cbor` | `7f429c214be0e7df637e6a5eb73a69ef299ae631cc304584ea00746ce5093c9d` |
| `Pass 12 Ep 2` `dorsal_3d_physics_512d.bpk` *(staged ref)* | `61438ec2559c7ba5edec527a0d925adf82e94742915a0d631c770980fc23dfa2` (`internal_val` `cf=93.0%`; `m139_voe_dev=85.8%`; blind `IntPhys 2 Main fps=3`: `51.8%` `lam=0.15` / `51.3%` BU) |

---

## 1. `M142` Handover Summary & Remaining Closure Checklist

Detailed `M142` contract: [`docs/PLAN_M142_PERMISSIVE_SENSORY_SCALEUP.md`](PLAN_M142_PERMISSIVE_SENSORY_SCALEUP.md).

### 1.1 Verified Findings & Staged Artifacts From `M142`
1. **`M142-2a` (`90c9500`, Done — Honest Negative):**
   - `NullSink` (`null_sink_bias=10.0`, `qk_norm_tau=20.0`, `spatial_demean=true`) on frozen `10.77M` reached all-time highs on `internal_val` (`cf_voe=96.2%`, `depth=0.8758`, `pose=0.315°`) and `m139_voe_dev` (`86.25%`), plus `Fix=56.0%` BU on blind `IntPhys 2 Main`, **but** regressed `Mov=45.0%` and `permanence=71% < 75%` (`46.7%` overall @ `lam=0.15`).
   - **Verified Root Causes:** `RC-1` (`null_sink_bias=10.0` drained `obs_mass < 0.018`, collapsing `pred_pres` vanish signal `~10×`), `RC-2` (near-zero `last_masks.sum` teleported `obs_xyz → [0,0,0]`), `RC-3` (`spatial_demean` drift under camera motion), `RC-4` (single-prototype BG geom & usage losses).
2. **`M142-2b` (`f1c711a` + uncommitted v2 fixes, `19,418,546` params / `74.08 MiB` FP32 `VisionDualTower`):**
   - Architecture: `ConvNeXt [3, 3, 5]` (`96/192/320` pyramid) + `IJepaSpatialTower` (`d=384, h=6, L=7, ff=1536`, `16×16` grid @ `256×256`).
   - **Stage 1 I-JEPA (`40` ep, `54.5k` permissive images + `20k` `.m36d` clips):** `cos=0.814, tok_std=1.037, tgt_std=0.956, vc=0.001` (Drive folder `15tDu_e_ZwbP6brbUp2uGv-0_Pt9MPX2h`, `stage1_ijepa_ep40.pt` ID `1TpZtNGHvZ2NGf2lg52MwtgpUUBZSCzY_`).
   - **Stage 2 v2 (`24` ep, `bs=128`, `EMA=0.998`, `DropPath=0.10`, multi-scale letterbox + 50% cutout, fixed-scale `10.0` pairwise softplus margin `l_hn`, correlated `SIGReg(rho=0.72)`, `spatial.spatial_proj` basis+semantic alignment):**
     - Staged locally at `/var/home/eberlitz/.cache/neuroaxis_m142_2b/candidate_19m_v2/` (Drive `v2` folder `1Fvzu2Y_woyD87VQRSCEUwUZnEU5C7NLM`):
       - `vision_dual_tower_512d.bpk` (ID `1nIXTa4OlSGf2tkJyOULN5ElWR8aq6kdX`): `sha256=c09c92be7c91008c608b4f3651af5fc0eed9537b10061ac02ad5e4f0b6bc26c2`
       - `vision_dual_tower_512d.meta.json` (ID `1DNOXdq9vGShKIqrU8t0-xP800NbY3fTP`): `sha256=c5af8f7a0ef0fdefdeb024df213a21992a99afb9d34a4c7ee07416122db3765c`
     - `512`-way val (Ep 24, zero overfitting): `R@1=19.92%` (peak `20.51%`, vs `10.77M` `19.14%`), **`R@10=63.09%`** (vs `59.57%`, `+3.52 pp`), **`neg2=86.52%`** (vs `84.77%`, `+1.75 pp`), `cos=0.3566`, `alphas=[0.855, 0.664]`, `sp_d=11.92`.
     - Standalone `bench m120` (no `VisionBind`): `COCO n=100` `R@1=9.00%` (vs `7.00%`), `R@10=45.00%` (vs `43.00%`), `cos=0.1492` (vs `0.1470`); `COCO n=500` `R@1=2.60%` (vs `2.40%`), `R@10=13.60%` (vs `14.20%`); `SugarCrepe n=804` `swap_mean=53.92%` (vs `51.96%`, `swap_obj=58.82%`), `overall=54.60%` (vs `56.09%`); `swap_probe fit_cos=1.0000 (PASS)`.
   - **Dorsal-3D on `19.42M v2` (2 Controlled Arms, `--vis-ckpt` wired in `crates/neuroaxis-cli/src/bench.rs`):**
     - **Arm 1 (`dorsal_19m_ns6` — `RC-1..RC-4`, `qk_norm_tau=20.0`, `null_sink_bias=6.0`, `spatial_demean=false`):** Staged locally at `/var/home/eberlitz/.cache/neuroaxis_m142_2b/dorsal_19m_ns6/` (`ep1` `100f96ffbff2...`, `ep2` `1ed7f9c5012f...`, `ep3` `5492d42c3332...`; Drive `m142_2b_19m_dorsal_ckpts`).
     - **Arm 2 (`dorsal_19m_p12ctrl` — pure Pass-12 recipe control on `19.42M v2`: `null_sink_bias=None`, `qk_norm_tau=None`, `spatial_demean=false`):** Mirrored to Drive `/content/drive/MyDrive/neuroaxis/neuroaxis_m139_colab/m142_2b_19m_dorsal_pass12ctrl_ckpts/`.
3. **`M142-1` (Sound Imagination on Frozen `HTS-AT-Tiny` `audio_env_encoder_512d.bpk`):**
   - **64-Clip ESC-50 Fold-5 4-Way Environmental Oracle Breakthrough:**
     - `oracle_gt_stft = 1.0000` (`3.08 ms/chunk`)
     - `oracle_vocos_raw = 0.7480` (`4.63 ms/chunk` — single-pass Vocos phase prediction destroys broadband environmental textures via Hann OLA phase cancellation; speech `voice_vocos_16k.bpk` also capped at `0.7524`)
     - `oracle_vocos_gl16 = 0.9186` (`38.82 ms/chunk` — `sound_vocos_16k.bpk` `log_mag` + 16-iter Fast Griffin-Lim)
     - **`oracle_mel_uncl_gl16 = 0.9812` (`37.65 ms/chunk`)** — unclipped `[-14.0, 5.0]` `50–7900 Hz` scaled-power mel (`stft_sound_features_16khz`) + 12-iter Richardson-Lucy (`mel_to_mag_richardson_lucy_16khz`) + 16-iter Fast Griffin-Lim (`fast_griffin_lim_16khz`, **zero neural vocoder weights!**).
   - **4 CFM Bugs Fixed in `SoundImaginationRenderer` & `train sound-imagination`:** (1) `Normal(0, 0.02)` `slot_pos` init breaking the zero-gradient cross-attention symmetry lock, (2) decoupled `detail` CFG (`1.5` slots-only / `1.0` when `detail` present), (3) standardized `[-14.0, 5.0]` flow target (`mean=-7.5, std=3.5, noise_std=1.0`), (4) deduplicated `16,000`-clip stratified FSD50K training (`70` ep, `val_loss <= 0.3011` at Ep 65) with exact 16-frame seam alignment (`p_mel[0..16] == mel_target[0..16]`), staged at `/var/home/eberlitz/.cache/neuroaxis_m142_1/candidate_gl16/` (logs: `/tmp/m142_1_gl16_train.log`, `/tmp/m142_1_gl16_m113.json`).

### 1.2 Remaining `M142` Closure Steps (Before Starting `M143`)
1. **Verify `M142-1` (`candidate_gl16`):** Confirm `bench m113` clears `esc50_single_k1 >= 0.80`, `recall[Audio] acc >= 14/16`, `frozen_hashes_unchanged = true`.
2. **Verify `M142-2b` (`19.42M v2` Dorsal-3D Arms `dorsal_19m_ns6` & `dorsal_19m_p12ctrl` + `VisionBind`):**
   - Verify PyTorch↔Rust FP32 parity (`<= 1e-4`), evaluate `internal_val (n=500)` and `m139_voe_dev (n=400)` (`all >= 84.5%`, `perm >= 75.0%`, `Mov >= 88.0%`, `|Fix - Mov| <= 4.0 pp`).
   - **Decision Gate on `19.42M v2`:**
     - If `null_sink_bias=6.0` still over-drains moving FG relative to `dorsal_19m_p12ctrl`: apply **`R-216` v3.1's softer `+2.5` effective sink regime + explicit `(m_q, e_u, e_v)` 2D UV centroid coasting** (Phase 3A).
     - Once a candidate clears all `m139_voe_dev` gates, run single-shot blind `IntPhys 2 Main` (`>= 60.0%` @ `fps=3` unlocks 2D `temporal_vision_512d.bpk` & `slot_physics_256_512d.bpk` retirement) and refresh `VisionBind` (`vision_bind_512d.bpk`, `val_negclip_bound > 91.92%`).
     - **If `19.42M v2` (shallow 11-block `5×5` ConvNeXt-v1 without `GRN`) plateaus below `60.0%` blind `IntPhys 2 Main` or `VisionBind` `SugarCrepe` gates:** immediately execute **Phase 3C (`M142-2c`: `Looped ConvNeXt V2` + Looped `DorsalDepthHead`)** on Colab G4 BF16. Otherwise, promote `19.42M v2` to close `M142` and schedule `Looped ConvNeXt V2` as **`M146`** (compressing `19.42M` / `74.08 MiB` → `<= 12.5M` / `<= 50 MiB` while adding adaptive System-1 / System-2 test-time passes).
3. **Execute `M142-3` (Residual `SenseHead` `WiC` Gate):** Beat Step-0 `WiC dev = 54.2%` (`n=638`) with `SimLex-999 EN rho >= 0.429` and `eval --session data/sessions/live` `Composite 100.0/100.0`, promote winning `M142` checkpoints, update `PLAN_M142`, `JOURNAL.md`, `ARCHITECTURE.md`, `ROADMAP.md`, `README.md`, and commit `M142`.

---

## 2. Architectural Guardrails for the 5-Pillar Upgrade (`M143`–`M146`)

What we **explicitly reject** upfront across all five external inspirations (*LFM2.5 / Antidoom*, *Plato's Key*, *ViT-FCG-JEPA v3.1*, *Hydra 1 Flash*, *Looped ConvNeXt V2*):

1. **No LLM / Next-Token Cognitive Core (Invariant 2):** Reject 28T-token LM pretraining, CoT-RL inside the LM, and `321B` MoE multi-agent RL. Thinking remains non-verbal inside `JEPA-2 Core v3` + `AssociativeMemory` + `ConceptProgram`s; Broca (`136.5M` `DedicatedNeuralRealizer`) remains pure surface realization.
2. **No Offline Batch ZCA / RFF / Empirical-Wiener Stage-1 (`ROADMAP.md`, `R-216` counterpoint):** Conflicts with continual online learning, requires action channels absent in passive video (`IntPhys 2`), and fails under uncalibrated moving-camera parallax (`DROID-100 k=10 ΔXYZ R² = -0.373`). Only online/amortized mechanisms (`NullSink`, `(m_q, e_u, e_v)` centroid readout, online amortized VIB, geodesic CEM) are adopted.
3. **No Mandatory Non-Native `108M` ViT or DINOv2 Default (Invariant 5 & `ROADMAP.md:697`):** Native permissive vision remains compact (`<= 15–20M` params, `<= 60–80 MiB` FP32); external pretrained ViTs stay strictly opt-in behind `swap-encoder` (`M120` Arm B).
4. **Zero Frozen `.bpk` Mutations During A/B & Zero New Cargo Crates (`--offline`):** Pure-Rust `f64` linear algebra and native `burn` modules only (reusing the `cyclic_jacobi_symmetric_eigen` pattern in `crates/neuroaxis-memory/src/lib.rs`).

---

## 3. Complete 5-Pillar Upgrade Specification (`M143`–`M146`)

| Pillar / Phase | Source Inspiration | Milestone | Hardware / Cost | Crate / File Scope |
|---|---|---|---|---|
| **Phase 0** — Verified Citations + Step-0 Baselines | All 5 (+ counterpoints) | `M143-0` | `$0` (docs) | `docs/REFERENCES.md`, `docs/JOURNAL.md`, `docs/PLAN_M143_*.md` |
| **Phase 1** — **Plato's Key** Rectangular Thin-SVD Procrustes + Transitive Composition | *Plato's Key* | **`M143-1`** | `100%` CPU (`$0`) | `crates/neuroaxis-workspace/src/encoder_alignment.rs`, `engine.rs`, `runtime.rs`, `crates/neuroaxis-cli/src/{memory.rs,m120.rs}` |
| **Phase 2A** — **Broca** `SLERP`/`TIES` Rank-$r$ LoRA Merge + `MouthCycleMonitor` + **Antidoom** FTPO LoRA | *LFM2.5 / Antidoom* | **`M143-2..4`** | CPU + `<15 min` local `r=8` LoRA (frozen trunk) | `crates/neuroaxis-grounding/src/prefix_realizer.rs`, `crates/neuroaxis-workspace/src/{dedicated_realizer.rs,thought_realizer.rs,style_consolidation.rs}` |
| **Phase 2B** — **Hydra** $K$-Peer `CognitiveBlackboard` + Shared Grid-Hash Dedup + Critical-Path `EIG` | *Hydra 1 Flash* | **`M145`** | `100%` CPU (`$0`) | `crates/neuroaxis-workspace/src/{blackboard.rs,code_brain.rs,scientist.rs,object_graph_synth.rs}` |
| **Phase 3A** — **ViT-FCG-JEPA v3.1** Softer `+2.5` `NullSink` + `(m_q, e_u, e_v)` Centroid Coasting | *ViT-FCG-JEPA v3.1* | **`M142-2`** | Colab G4 BF16 | `crates/neuroaxis-workspace/src/dorsal_3d.rs`, `scripts/train_dorsal3d_pytorch.py` |
| **Phase 3B** — Compact `1–2M` Online Amortized VIB + Geodesic Embodied World Model + Batched CEM | *ViT-FCG-JEPA v3.1* | **`M144`** | Local Strix Halo `gpu-dev` | `crates/neuroaxis-workspace/src/{jepa_geom.rs,planner.rs}`, `crates/neuroaxis-mujoco/` |
| **Phase 3C** — **`Looped ConvNeXt V2`** (`7×7` + `GRN` + `d=[2,2,3]×r=[1,2,4]=18` + Adaptive System-1/2 Passes + Looped `DorsalDepthHead`) | *Looped ConvNeXt* (Yang et al.) | **`M142-2c`** *or* **`M146`** | Colab G4 BF16 + local Burn parity | `crates/neuroaxis-workspace/src/{vision_dual_tower.rs,dorsal_3d.rs}`, `scripts/{train_vision_dual_pytorch.py,train_dorsal3d_pytorch.py}` |
| **Phase 4** *(Optional / Deferred)* — `M90` Mind-to-Mind Procrustes Sync, Broca v2 Hybrid Conv+GQA, Stage-3 Looped `ImaginationRenderer`, `M76c` Pack | All | `M90` / `M76c` | On demand | Deferred until requested |

---

### Phase 0 (`M143-0`) — Literature Registry & Step-0 Baselines (`$0`, Pure Docs)

- **Files:** [`docs/REFERENCES.md`](REFERENCES.md), [`docs/JOURNAL.md`](JOURNAL.md).
- **Exact Changes:**
  1. Verify exact arXiv IDs, titles, authors, and dates before committing (never copy unverified IDs from video summaries), then register supporting + `[counterpoint]` entries:
     - **Plato's Key** (*Cheng et al., Stanford Hazy Research*) — `[counterpoint]`: demonstrated primarily on single-fact base-LLM representations; sensitive to anchor coverage/layer choice and lossy (`~72.5%` relative recovery).
     - **LFM2.5 & Antidoom / FTPO** (*Liquid AI, 2026*) — `[counterpoint]`: FTPO fixes token-level surface failures only and cannot correct upstream `SpeakIntent` or `DiscourseDirector` planning errors.
     - **Update `R-216`** ([`docs/REFERENCES.md`](REFERENCES.md)) with `ViT-FCG-JEPA v3.1` (`1.15M` VIB + geodesic manifold + `+2.5` `NullSink` + `(m_q, e_u, e_v)` centroid readout, DAVIS-2017 distractors, `70.5×` CEM speedup vs `19.85M` DINO-WM), keeping the offline Stage-1 / moving-camera parallax counterpoint.
     - **Hydra 1 Flash** (*Perplexity, MIT, Dec 2026*) — `[counterpoint]`: dropping an untrained model into a prose multi-agent harness degrades via duplicate work and cross-talk; coordination requires RL or structural typed-blackboard contracts + critical-path cost shaping.
     - **Looped ConvNeXt** (*Yang, Moon & Bhattad, Johns Hopkins University — "ConvNets Beat Transformers in Parameter-Matched Looped Vision Models"*) — `[counterpoint]`: weight-sharing saves parameters and weight VRAM, **not** forward/backward FLOPs or BPTT activation memory (`r_s` passes $\approx r_s\times$ compute on looped stages, requiring early high-res `s1` to stay unlooped); looping without `GRN` + residual LayerScale induces inter-channel collapse and multi-pass activation drift.
  2. Record Step-0 baselines:
     - `bench dialogue-fluid` (`39/39 100%`, `distinct_2=0.864`, `repeated_opener=7.7%`, `124.5 ms/sent`)
     - `bench brain-code --strict-gates` (`Polyglot 24/24`, `Code-Jabber 16/16`, `Multi-file 13/13`)
     - `bench m120 --swap-probe` extended with held-out unseen `val_cos` + transitive $A \to B \to C$ baseline
     - Vision `ms/frame` at `128×128` and `256×256` alongside `COCO R@10`, `SugarCrepe`, `m139_voe_dev`, and blind `IntPhys 2 Main`.

---

### Phase 1 (`M143-1`) — "Plato's Key" Geometry-Preserving Procrustes Alignment (`100%` CPU, `$0` GPU)

- **Why:** [`AlignedEncoderBridge::fit`](../crates/neuroaxis-workspace/src/encoder_alignment.rs) currently implements only unconstrained ridge regression (which shears/shrinks singular values when `anchors <= in_dim`), and [`run_swap_encoder_probe`](../crates/neuroaxis-cli/src/m120.rs) evaluates `fit_cos` in-sample on its 64 fitting anchors (`fit_cos = 1.0000` trivially) rather than held-out concepts.
- **Exact Scope:**
  1. **Rectangular Rank-$r$ Thin-SVD Partial Isometry (`crates/neuroaxis-workspace/src/encoder_alignment.rs`):**
     - Add `#[derive(Default)] pub enum AlignmentMethod { #[default] Procrustes, Ridge }` (defaulting to the A/B winner per Invariant 6) and `spectral_rank: Option<usize>` (e.g. `256` PC truncation for `1152d` SigLIP+DINOv2 or `384d` DINOv2).
     - Implement `AlignedEncoderBridge::fit_procrustes(anchors, debias_modality_gap, spectral_rank)` in `f64`:
       1. Optional centering $X_c = X - \mu_s$, $Y_c = Y - \mu_t$ when `debias_modality_gap = true`.
       2. For rectangular or rank-deficient cross-covariance $M = X_c^\top Y_c \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$ with effective rank $r \le \min(m, d_{\text{in}}, d_{\text{out}}, \text{spectral\_rank})$, compute pure-Rust thin SVD $M = U_r \Sigma_r V_r^\top$ via dual-basis reduction + symmetric cyclic Jacobi eigensolver (`< 50 ms` for `1152×512`).
       3. Form the **Stiefel partial isometry** $W = U_r V_r^\top$ ($W^\top W = I_r$), which strictly preserves angles inside $\text{span}(U_r)$ while zeroing unanchored nullspace noise directions (avoiding random orthogonal completion noise when $m < \min(d_{\text{in}}, d_{\text{out}})$), scaled by uniform Frobenius/trace gain $\alpha = \text{tr}(\Sigma_r) / \|X_c U_r\|_F^2$ (`uniform_scale: f32`).
     - Implement **exact transitive composition** `AlignedEncoderBridge::compose(&self, next: &AlignedEncoderBridge) -> Result<AlignedEncoderBridge, WorkspaceError>` ($A \to B \to C$ without running encoder $B$) and additive `#[serde(default)]` persistence.
  2. **CLI & Diagnostic Wiring:**
     - Expose `--method procrustes|ridge` and `--rank <k>` in `engine.rs`, `runtime.rs`, `crates/neuroaxis-cli/src/memory.rs`, and `crates/neuroaxis-cli/src/m120.rs`.
     - Upgrade `run_swap_encoder_probe` to split anchors into `fit` (64) and **held-out `val` (256+)** plus a 2-hop transitive $A \to B \to C$ check.
     - Run diagnostic centered-Procrustes probes on `VisionDualTower` (`z_shared → eval_space` text cone) and `HTS-AT-Tiny ↔ BcResNet` *(note: as proven in `M142-1`, no `512d` rotation onto legacy `BcResNet` `M93` can exceed speech-Vocos's `0.7524` waveform phase-cancellation ceiling on `HTS-AT-Tiny`, so `M142-1`'s native `gl16` retrain remains authoritative)*.
- **Pre-Registered Gates (`M143-1`):**
  - Partial-isometry orthogonality $\|W^\top W - I_r\|_F < 10^{-5}$; `0.000` cosine distortion for uncentered origin rotations (`debias_modality_gap = false`) inside $\text{span}(U_r)$; transitive $A \to B \to C$ retains `>= 97%` of direct $A \to C$ held-out cosine.
  - Held-out `val_cos` on `m120` `swap-encoder` matches or beats Ridge, with `0` frozen `.bpk` writes.

---

### Phase 2A (`M143-2` .. `M143-4`) — Broca Mouth Guardrails, Iterative LoRA Merging & Surgical `Antidoom` / FTPO

- **Why:** [`DedicatedNeuralRealizer`](../crates/neuroaxis-workspace/src/dedicated_realizer.rs) currently attaches only a single [`RealizerLoraPack`](../crates/neuroaxis-grounding/src/prefix_realizer.rs) with no composition primitive, and [`style_consolidation.rs`](../crates/neuroaxis-workspace/src/style_consolidation.rs) uses full-sequence CE SFT rather than pinpoint token-level preference updates at surface failure indices.
- **Exact Scope:**
  1. **`M143-2` — Constant-Rank Iterative LoRA Merging (`crates/neuroaxis-grounding/src/prefix_realizer.rs`, `dedicated_realizer.rs`):**
     - Implement `RealizerLoraPack::merge_weighted(&[(pack, weight)])`, `merge_slerp(pack_a, pack_b, t)`, and `merge_ties(&[(pack, weight)], trim_density)` (sign-consensus merge in $\Delta W = B A$ space followed by rank-$r$ thin-SVD re-factorization so rank stays `r=8` with **zero extra CPU runtime latency** in `ThoughtRealizerQ8Cpu` / `Q8LoraPack::from_burn`).
     - Expose CLI `neuroaxis-cli train realizer-merge`.
  2. **`M143-3` — On-Policy `SpeakIntent → Realizer → Wernicke` `MouthCycleMonitor` & `bench dialogue-stress` (`thought_realizer.rs`, `dedicated_realizer.rs`):**
     - Build read-only `MouthCycleMonitor` chaining `Wernicke` round-trip parse + [`verify_realization_faithfulness`](../crates/neuroaxis-workspace/src/thought_realizer.rs) + 3-gram doom-loop & opener-diversity detector (checking polarity agreement, `:verbatim` span preservation, predicate/role consistency, zero control-tag leaks).
     - On mismatch: trigger bounded retry (at most 1 retry) and emit a quarantined `FtpoFailureExample { prefix_ids, output_ids, fail_pos, rejected_token_id, preferred_token_ids, reason }` (`0` memory writes, `0` concept minting).
     - Build 60+ turn adversarial **`bench dialogue-stress`** (multi-clause elaborations, rapid polarity corrections, tricky PT/ES/DE inflections, polyglot `CodeEditIR` hunks) to measure real failure rates where `dialogue-fluid` (`39/39`) is saturated.
  3. **`M143-4` — Surgical `Antidoom` / FTPO Sleep LoRA Consolidation (`style_consolidation.rs`, `realizer_train.rs`):**
     - Implement **Final Token Preference Optimization (FTPO)** operating strictly at `fail_pos`:
       $$\mathcal{L}_{\text{FTPO}} = -\log \sigma\!\left(\beta \left[\log p_\theta(y^+ \mid x_{<t}) - \log p_\theta(y^- \mid x_{<t}) - \left(\log p_{\text{ref}}(y^+ \mid x_{<t}) - \log p_{\text{ref}}(y^- \mid x_{<t})\right)\right]\right) + \lambda_{\text{KL}}\,\text{KL}(p_{\text{ref}} \,\|\, p_\theta)$$
       paired with `>= 50%` external anchor replay (`R-075`) into an `r=8` (`~3.9 MiB`) `realizer_lora_guardrail.bpk`, with atomic rollback if `anchor_ppl_ratio > 1.03`.
     - Merge `realizer_lora_guardrail.bpk` with language/code specialist LoRAs via `M143-2` `TIES`/`SLERP` and verify zero capability interference.
- **Pre-Registered Gates (`M143-2..4`):**
  - `bench dialogue-fluid`: `39/39 (100%/100%)`, `gib_tok=0`, `pol_inv=0`, `repeated_opener <= 7.7%`, `zero_mem_writes=true`.
  - `bench dialogue-stress`: reduces on-policy cycle-consistency / loop / opener failures by `>= 50%` vs Step-0 with `anchor_ppl_ratio <= 1.03` and `< 5 ms` monitor overhead.
  - `bench brain-code --strict-gates`: **`ALL_PASS = true`** (`Polyglot 24/24`, `Code-Jabber 16/16`, `Multi-file 13/13`) with merged LoRA attached.
  - Frozen `thought_realizer_136m_m138.bpk` SHA-256 (`e27e12c6...`) **100% unchanged**.

---

### Phase 2B (`M145`) — Hydra Cooperative $K$-Peer `CognitiveBlackboard` Deliberation (`100%` CPU, `$0` GPU)

- **Core Primitive (`crates/neuroaxis-workspace/src/blackboard.rs`):**
  - Bounded, `M67`-quarantined `CognitiveBlackboard` shared across $K=2..4$ read-only peer workers operating on an immutable `Arc` snapshot of `AssociativeMemory` (zero wake mutation races, zero private `AffectModule` reads per Invariant 4):
    - Typed non-verbal entries: `TaskClaim(u64)`, `EvidenceFinding { concepts, belief, provenance }`, `DeadEndWarning(u64)`, `ContradictionFlag`, **shared canonical partial-state/grid equivalence hash table**, and running `(tool_cost, critical_path_depth)`.
    - **Peer 0 (Global Workspace Synthesizer):** deterministic reduction order, AGM belief revision (`M36`) conflict resolution, single commit (`0` `M67` imagination leaks).
- **Two High-ROI Pure-CPU Targets:**
  1. **Parallel Open-Book & Code Investigation ([`code_brain.rs`](../crates/neuroaxis-workspace/src/code_brain.rs), [`scientist.rs`](../crates/neuroaxis-workspace/src/scientist.rs), `workspace_agent_bench.rs`):**
     - Score probes by `EIG / (cost + λ · critical_path)` across $K=2..4$ parallel peers (API/caller foveation peer, local code-oracle counterfactual peer, contradicting-belief memory peer), and score consolidated sleep schemas by critical-path latency + tool cost.
  2. **Cooperative $K=4$ Peer `ConceptARC` Portfolio Search (`object_graph_synth.rs` / `visual_micro_kernel.rs`):**
     - Partition fixed `eval_max_nodes = 250` across 4 diverse priors (Hopfield-delta peer, Hebbian-`Precedes` peer, subgoal-witness peer, structural-symmetry peer) **sharing one canonical partial-grid hash dedup table** on the blackboard so peers never re-expand equivalent intermediate grids (preventing depth-3 starvation while testing width > depth toward `ConceptARC stratified-50-50 >= 45% / 50%`).
- **Pre-Registered Gates (`M145`):**
  - `K=4` beats `K=1` sequential baseline on **both** accuracy/recall and critical-path wall-clock latency under identical total node/tool budget across `bench workspace-agent`, `bench brain-code --strict-gates`, and `bench concept-arc` (deterministic reduction, `M67 == 0`, `CBOR v4 PASS`; retain `K=1` default on any domain where `K=4` does not win under equal budget and log honest negative).

---

### Phase 3 (`M142-2` Closure + `M144` + `M142-2c`/`M146`) — `ViT-FCG-JEPA v3.1` & `Looped ConvNeXt V2` Vision/World-Model Upgrades

#### Track 3A — Passive 3D Physics Closure (`M142-2`, [`dorsal_3d.rs`](../crates/neuroaxis-workspace/src/dorsal_3d.rs), [`scripts/train_dorsal3d_pytorch.py`](../scripts/train_dorsal3d_pytorch.py))
- Softer `NullSink` KV sink bias (`~+2.5` effective threshold vs `M142-2a`'s `+10.0`) + **explicit attention-weighted spatial centroid readout `(m_q, e_u, e_v)`** coasting `(e_u, e_v, Z)` from the prior track whenever foreground mass `m_q` drops under occlusion/motion (eliminating the `obs_xyz → [0,0,0]` teleportation bug `RC-2`), paired with `19.42M v2` `VisionDualTower` (`16×16` ViT + `96/192/320` ConvNeXt pyramid).
- **Gate:** `m139_voe_dev >= 85.8%` (all 4 principles `>= 75%`, `|Fix - Mov| <= 4.0 pp`) $\to$ single-shot blind `IntPhys 2 Main >= 60.0%` @ `fps=3` (`>= 57.5%` @ `fps=2`, `|Fix - Mov| <= 5.0 pp`) $\to$ retire 2D `temporal_vision_512d.bpk` & `slot_physics_256_512d.bpk`.

#### Track 3B — Action-Conditioned Distractor-Invariant Embodied World Model (`M144`, [`jepa_geom.rs`](../crates/neuroaxis-workspace/src/jepa_geom.rs), [`planner.rs`](../crates/neuroaxis-workspace/src/planner.rs), `crates/neuroaxis-mujoco/`)
- Build a compact **`~1–2M` online causal-geodesic dynamics head** over frozen Ventral/Dorsal patch tokens:
  - `NullSinkPatchAdapter` (absorbs moving background clutter with zero masks)
  - **Online amortized VIB bottleneck** ($\mathcal{L}_{\text{pred}} + \beta\,\text{KL}(q_\phi(z \mid x) \,\|\, \mathcal{N}(0, I))$, strictly online — zero offline ZCA/RFF batch stage)
  - **Geodesic / quasimetric latent consistency** wired directly into batched `H=3..8` CEM rollout planning in `planner.rs`.
- Add held-out **natural-video distractor overlay stress suite** (unseen permissive moving-texture backgrounds composited onto `SimWorld2D` / `DMControl` / `LIBERO`).
- **Gate:** Match or beat clean `DMControl` (`662.1/1000`) & `SimWorld2D` baselines, cut distractor-overlay reward/success drop by `>= 50%`, and achieve `>= 10×` faster CEM rollout planning vs full-patch rollouts.

#### Track 3C — `Looped ConvNeXt V2` Compact Deep Ventral & Depth Backbone (`M142-2c` Fallback *or* `M146` Efficiency + Adaptive-Pass Upgrade)
- **Why It Targets Our Exact Bottleneck:**
  - Current [`ConvNeXtBlock`](../crates/neuroaxis-workspace/src/vision_dual_tower.rs) (`L230-285`) is shallow ConvNeXt-v1 (`5×5` depthwise conv, `GroupNorm`, `3C` pointwise expand, **no `GRN`**, **no LayerScale**, **unlooped** `9` blocks in `10.77M` or `11` blocks in `19.42M`), while [`ROADMAP.md`](../ROADMAP.md) (`L697`) caps native vision at `10–20M` params (`<= 80 MiB` FP32; `19.42M` is already `74.08 MiB`).
  - Upgrading to **`ConvNeXtV2Block` (`7×7` dw-conv + `GRN` + LayerScale)** and **looping deeper stages (`d_s` unique blocks $\times$ `r_s` passes $= e_s$ effective blocks)** expands effective depth from `9–11` blocks to **`18` `7×7` blocks** (full-frame `>256×256` receptive field) inside **`~11.9–12.5M` total params (`~46–48 MiB` FP32)** while preserving exact `96/192/320` `DorsalPyramidTap` channels and unlocking **variable System-1 (`r3=2`) / System-2 (`r3=4..6`) test-time passes** from one checkpoint.
- **Trigger & Deconfliction With Active `19.42M v2`:**
  - **As `M142-2c` (Immediate Fallback):** Triggered right after evaluating `dorsal_19m_ns6` & `dorsal_19m_p12ctrl` if `19.42M v2` misses `>= 60.0%` blind `IntPhys 2 Main` or `VisionBind` `SugarCrepe`/`COCO` gates.
  - **As `M146` (Post-`M142` Compression & Adaptive-Pass Milestone):** Scheduled after `M142` if `19.42M v2` already clears `>= 60.0%`, compressing `74.08 MiB` $\to$ `<= 50 MiB` and adding adaptive `50 Hz` System-1 / deep System-2 pass control.
- **Exact Scope:**
  1. **Stage 1 — `ConvNeXtV2LoopedTower` ([`vision_dual_tower.rs`](../crates/neuroaxis-workspace/src/vision_dual_tower.rs), `crates/neuroaxis-cli/src/m120.rs`, [`scripts/train_vision_dual_pytorch.py`](../scripts/train_vision_dual_pytorch.py), [`scripts/train_dorsal3d_pytorch.py`](../scripts/train_dorsal3d_pytorch.py)):**
     - **`ConvNeXtV2Block` (5-nines Burn↔PyTorch FP32 parity):**
       1. `7×7` depthwise `Conv2d` (`padding = 3`, `groups = C`).
       2. `GroupNorm` (`FP32` variance accumulation).
       3. `1×1` pointwise expand (`C → 4C`) + `GELU`.
       4. **Global Response Normalization (`GRN`)** in `FP32` (`eps = 1e-6`, zero-initialized $\gamma, \beta$):
          $$\text{GRN}(x) = \gamma \cdot \left(x \cdot \frac{\|x\|_{2,(H,W)}}{\text{mean}_c\!\left(\|x\|_{2,(H,W)}\right) + \epsilon}\right) + \beta + x$$
       5. `1×1` pointwise project (`4C → C`) + learnable per-channel LayerScale (`init = 0.1`) + residual add.
     - **Stage-Wise Looped Topology (100% Drop-In `96/192/320` `DorsalPyramidTap` Compatibility):**
       - `stem`: `4×4` stride-4 (`64` ch @ `H/4`, unchanged).
       - `s1`: `96` ch @ `H/4` (`64×64`), **`d1 = 2, r1 = 1` (`e1 = 2`, unlooped)** — keeps high-res FLOPs and activation VRAM lean.
       - `s2`: `192` ch @ `H/8` (`32×32`), **`d2 = 2, r2 = 2` (`e2 = 4`, looped)** — deeper mid-level geometry features for `DorsalDepthHead` in fewer weights than `3×1`.
       - `s3`: `320` ch @ `H/16` (`16×16`), **`d3 = 3, r3 = 4` (`e3 = 12`, looped)** — `3×` deeper `7×7` context (`18` total effective blocks in `~6.0M` tower).
     - **Adaptive System-1 / System-2 Pass API:** Expose `forward_pyramid_with_passes(&self, images, r2, r3)` and `forward_with_passes(...)` (default `r2=2, r3=4`), trained with **randomized loop-depth sampling** (`r3 ∈ {2, 3, 4}` with `p = [0.15, 0.20, 0.65]`) so `r3 = 2` serves `50 Hz` System-1 perception and `r3 = 4..6` serves cluttered System-2 reasoning.
     - **Controlled 2-Arm Ablation (Staged in `data/checkpoints_m142_looped_convnext/`):**
       - **Arm A (`~12.5M` Drop-In Dual-Tower):** `ConvNeXtV2LoopedTower` (`~6.0M`) + `IJepaSpatialTower` (`256d`, `5.3M`) + `DualTowerFusionHead`, trained with the proven Stage-2 v2 loss recipe (`SigLIP` + fixed-scale `10.0` pairwise softplus `l_hn` + correlated `SIGReg(rho=0.72)` + `spatial_proj` alignment + multi-scale letterbox/cutout + `EMA=0.998`).
       - **Arm B (`~11.9M` Pure Looped ConvNeXt V2 Single-Tower):** Replace ViT `IJepaSpatialTower` with wider `C = [96, 224, 384]` (`1×1` `384 → 320` tap projection preserving `spatial_16` compatibility), `d = [2, 2, 3], r = [1, 2, 4]`, trained jointly with masked patch `I-JEPA`/self-distillation + `SigLIP` + NegCLIP (`-38%` FLOPs vs ViT attention). Promote whichever arm wins cleanly (no legacy shims per Invariant 6).
  2. **Stage 2 — Looped `16×16` Context in `DorsalDepthHead` ([`dorsal_3d.rs`](../crates/neuroaxis-workspace/src/dorsal_3d.rs) `L565-645`, `train_dorsal3d_pytorch.py`):**
     - Replace the 2 shallow `3×3` dilated convs (`s3_dil1`, `s3_dil2` on `128` ch at `16×16`) with a **looped `ConvNeXtV2Block` (`d = 1, r = 3`, `7×7` dw-conv + `GRN` + LayerScale, `~+0.14M` params)** feeding `gru_gate`/`gru_cand` (using partial key transfer when warm-starting from non-looped Dorsal-3D `.bpk`s so only the new depth-context block initializes fresh).
- **Pre-Registered Gates (`Looped ConvNeXt V2`):**
  - Footprint strictly `<= 15M` params (`<= 60 MiB` FP32); Burn FP32 vs PyTorch FP32 forward parity `max_abs_diff < 1e-4` across `r3 ∈ {1, 2, 4}`; 1-chunk pre-flight speed & VRAM verified before multi-epoch training.
  - Beats frozen `M122` (`10.77M`) baseline on **both** `COCO R@10` (`> 43.0%` `n=100` and full `n=1000 > 8.9%`) AND unseen `SugarCrepe` (`> 54.8%`), with `0.00 pp` audio/text regression.
  - Monotonic adaptive pass curve: `r3 = 4` beats `r3 = 2`, while `r3 = 2` stays within `<= 2.5 pp` at `>= 1.5×` faster tower inference.
  - Downstream `Dorsal-3D`: `m139_voe_dev >= 85.8%` (`perm >= 75%`, `|Fix - Mov| <= 4.0 pp`) and blind `IntPhys 2 Main > 51.8%` (targeting `>= 60.0%`).

---

### Phase 4 (Explicitly Deferred Until Requested)
- **4A (`M90`):** Mind-to-Mind `ProcrustesKey` federation exchanging filtered `512d` concepts/skills across separately seeded instances over shared anchor concepts (`0` raw memory sharing).
- **4B (Broca v2 Hybrid Gated Short-Conv + Sparse GQA Trunk):** Only if real-time `--voice` ever requires cutting CPU `Q8_0` realization latency from `~124 ms/sent` to `~45–60 ms/sent` (deferred so `thought_realizer_136m_m138.bpk` stays untouched).
- **4C (Stage 3 Visual Imagination — Looped `8×8` Bottleneck in [`imagination_renderer.rs`](../crates/neuroaxis-workspace/src/imagination_renderer.rs) `L932-1025`):** Replace `mid1`/`mid2` (`2` `3×3` `FilmResBlock`s at `8×8`, `320` ch) with a FiLM-conditioned Looped `ConvNeXtV2` bottleneck (`d=2, r=3..4`) **only** if `M66`/`M92` visual imagination is scheduled for a retrain.
- **4D (`M76c`):** Reproducible lean permissive starter pack (`neuroaxis-cli pack`) once `M142` + `M143` close.

---

## 4. Ordered Execution Checklist

1. [ ] **Close `M142` (`milestone_m142_sensory_scaleup`):**
   - Verify `M142-1` (`candidate_gl16`: `esc50_single_k1 >= 0.80`, `recall[Audio] >= 14/16`).
   - Verify `M142-2b` (`19.42M v2` Dorsal-3D arms `dorsal_19m_ns6` & `dorsal_19m_p12ctrl` dev gates → single-shot blind `IntPhys 2 Main` + `VisionBind` refresh; **trigger Track 3C `M142-2c` `Looped ConvNeXt V2` immediately if `19.42M v2` misses `>= 60.0%` blind `IntPhys 2` or `SugarCrepe` gates**).
   - Execute `M142-3` (residual `SenseHead` `WiC > 54.2%`), verify `eval Composite 100.0/100.0` + `clippy` + `nextest`, update docs/README, and commit `M142` (ask before pushing).
2. [ ] **Execute `M143-0` + `M143-1` (`100%` CPU):** Register verified `REFERENCES.md` entries (all 5 papers + counterpoints) & Step-0 baselines; implement rectangular rank-$r$ thin-SVD `Procrustes` + `compose` + held-out `swap-encoder` `val_cos` gates in `encoder_alignment.rs`.
3. [ ] **Execute `M143-2..4` (Broca Mouth Guardrails):** Implement constant-rank `SLERP`/`TIES` `RealizerLoraPack` merge, `MouthCycleMonitor` + 60-turn `bench dialogue-stress`, and surgical `Antidoom` FTPO `r=8` sleep LoRA (`anchor_ppl_ratio <= 1.03`, `brain-code --strict-gates` `ALL_PASS`).
4. [ ] **Execute `M145` (`100%` CPU Hydra Blackboard):** Implement `CognitiveBlackboard` with canonical state-hash dedup + critical-path `EIG` across `CodeBrain`/`workspace-agent` and $K=4$ `ConceptARC` portfolio search.
5. [ ] **Execute `M144` (`gpu-dev` Embodied World Model):** Implement `1–2M` online amortized VIB + `NullSinkPatchAdapter` + geodesic batched CEM planner and evaluate on the natural-video distractor overlay stress suite.
6. [ ] **Execute `M146` (`Looped ConvNeXt V2` Compact Adaptive-Pass Vision, if not already run as `M142-2c`):** Implement `ConvNeXtV2LoopedTower` (`d=[2,2,3], r=[1,2,4]`, adaptive `forward_with_passes`) + Stage-2 looped `DorsalDepthHead`, run 2-arm Dual-Tower vs Pure-ConvNeXt-V2 ablation on Colab G4 BF16, and promote if all `COCO`/`SugarCrepe`/`Dorsal-3D` gates pass inside `<= 15M` params.
