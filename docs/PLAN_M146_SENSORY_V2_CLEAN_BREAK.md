# Milestone `M146` — Sensory v2 Clean Hub Break (`ContextualTextEncoder v2` + `ARO` Vision + `T-CLAP` Audio)

> **Status (`2026-12-30`, Planned — Phase B, Track 5):** Approved specification for replacing the legacy `16k`-hash text encoder, bag-of-words vision pairs, and order-blind environmental audio pooling with a clean, permissive, counterfactual-hardened v2 `512d` sensory hub while leaving `ThoughtRealizer 136.5M`, `NeuralVoice`, and `SpeakerEncoder` **untouched**.
>
> **Dependencies:** `M142-2d` (Dorsal-3D closure & 2D vision sunset), `M143` (same-modality Procrustes & mouth guardrails). Feeds `M144` and `M76c`.

---

## 1. Non-Negotiable License & Counterpoint Guardrails

1. **Zero `CC BY-SA` Wikipedia (`docs/DATA_LICENSES.md`):** Exclude all Wikipedia dumps. Train text strictly on permissive multilingual corpora (`FineWeb-2`, `Gutenberg`, `Tatoeba`, non-SA `Common Pile`, `Cosmopedia` disclosed slice) + eval-deduped WordNet 3.0 / `OpenWordNet-PT`.
2. **Per-Clip `CC0`/`CC-BY` Audio Filtering & `0` `ESC-50` Overlap:** Filter `FSD50K`, `Clotho`, and `WavCaps` per clip for `CC0`/`CC-BY` waveforms with **`0` `ESC-50` Freesound-ID overlap** (`audit-licenses == 0`).
3. **No Brute-Force `500k` Vanilla `SigLIP` Scaling (`R-383`, `ARO`, `arXiv:2210.01936`):** Vanilla caption scaling yielded null results in `M65c`/`M73` because random batch negatives are solved by noun detection alone. Train on a **high-density `120k–180k` permissive core** with mandatory in-batch counterfactual relation/attribute-swap hard negatives.
4. **No Order-Blind Global Audio Pooling (`R-384`, `T-CLAP`, `arXiv:2404.17806` & `arXiv:2609.30540`):** Global average pooling collapses `"bark then horn"` == `"horn then bark"`. Retain sequence-preserving temporal pooling and train with counterfactual chronological 2-clip concatenations.
5. **No Linear Cross-Modal Bridges (`R-376`, `arXiv:2610.25252`):** Cross-modal Vision/Audio ↔ Text alignment **must** use nonlinear `FusionHygiene` MLPs + joint co-training, never linear Procrustes.
6. **No Inverse Chance Encoders $q_\phi(s_t, s_{t+1})$, Multi-NFE Inner-Loop ODEs, or Improper Mean-Pulling Branch Losses (`R-334`, `R-388`–`R-393`):** Inverse latent-variable encoders leak future targets and exogenous distractors (`LAOM` `R-388`); unimodal Gaussian noise smears filaments across disconnected forks (`R-392`); multi-step ODE flows slow CEM `~3.8×` (`R-391`); and `+ mean_branch_cos` / centroid-averaged rollouts break strict propriety (`R-334`). `JEPA-2 Core v3` uses 1-NFE encoder-free Afterstate-Chance Mixture-Engression $z_t = (k_t, \xi_t)$ trained under a strictly proper Variogram-augmented Energy Score (`R-390`, `R-393`).
7. **Zero-Retrocompatibility Rule (Invariant 6):** Delete legacy hash-bucket text, `SenseHead`, improper `+ mean_branch_cos` / centroid-averaged rollout paths, legacy additive `dt_proj`, and superseded sensory weights cleanly upon gate pass; keep **`ThoughtRealizer 136.5M`, `NeuralVoice`, and `SpeakerEncoder` untouched**.

---

## 2. Architecture & Training Specification (`M146-1` .. `M146-4`)

### `M146-1` — `ContextualTextEncoder v2` (Delete Hash Buckets & `SenseHead`)
- **Zero-Retrocompat Deletions:** Delete `16,384`-hash 3L `contextual_text.rs` v1, `sense_head.rs`, `sense_head_train.rs`, `sense_head_64d.bpk`, and `data/checkpoints_m118/`.
- **Architecture:** `~20–24M` params, **6 Pre-RMSNorm + 1D-RoPE + SwiGLU bidirectional layers**, `d = 384 → 512`, using the real invertible **`16,384` `thought_realizer_bpe.json`** tokenizer + **`ABTT` isotropy** post-projection.
- **Native Plane-2 Token Spans:** Top-layer contextual token spans serve Plane-2 `text_focus` directly (eliminating standalone `SenseHead`).
- **Training Data & Objectives:** Masked denoising + eval-deduped WordNet 3.0 / `OpenWordNet-PT` contextual sense-contrastive pairs + permissive multilingual prose (`FineWeb-2`, `Gutenberg`, `Tatoeba`, non-SA `Common Pile`, disclosed `Cosmopedia`). Zero `CC BY-SA` Wikipedia.

### `M146-2` — `ARO`-Hardened Compositional Vision Co-Trained With Text v2 (`R-383`)
- **Dataset (`120k–180k` dense permissive pairs, `COCO val2017` dHash-deduped):** `DOCCI` + `Open Images v7` (`CC BY 2.0`) + `PD12M` + `Visual Genome` (`CC BY 4.0`) scene graphs.
- **Architecture:** `Looped ConvNeXt V2` (`~12–15M`, `d = [2, 2, 3]`, `r = [1, 2, 4]`, adaptive System-1 `r3 = 2` / System-2 `r3 = 4`) + `VisionBind` **ordered slot-pair `(slot_i, slot_j)` channels**.
- **Objective:** Co-trained jointly with `ContextualTextEncoder v2` using **mandatory in-batch counterfactual relation/attribute-swap hard negatives** (`ARO` style: e.g. `"A chases B"` vs `"B chases A"`, swapped color-object bindings) scored over ordered `(slot_i, slot_j)` pairs on every step.

### `M146-3` — `T-CLAP`-Hardened Permissive Environmental Audio Co-Trained With Text v2 (`R-384`)
- **Dataset:** Per-clip `CC0`/`CC-BY` filtered `FSD50K`, `Clotho`, and `WavCaps` (**`0` `ESC-50` Freesound-ID overlap**) + `M121` contact-synced `MuJoCo + FSD50K` video shards.
- **Architecture:** Upgraded `HTS-AT-Tiny v2` on `M142-1`'s unclipped `50–7900 Hz` scaled-power mel with **sequence-preserving temporal pooling** (no order-destroying flat average pool) before `512d` projection.
- **Objectives:** Masked-patch SSL + **counterfactual chronological 2-clip concatenations** (`Clip_A ⊕ Clip_B` matched to `"A followed by B"` vs counterfactual `"B followed by A"`) + 2-source acoustic mixtures.
- **Downstream Audio Refresh:** Refresh `AudioStreamGate` and `gl16` Sound Imagination on the v2 audio tower.

### `M146-4` — Clean Downstream v2 Hub Cutover & Stochastic `JEPA-2 Core v3` Coda (`z_t = (k_t, \xi_t)`)
- Re-align and retrain downstream modules onto the v2 `512d` hub (`~2–4` GPU-h on Colab BF16):
  - `grounding_512d`
  - `FusionHygiene` (nonlinear cross-modal MLP per `R-376`, no linear cross-modal Procrustes)
  - `VisionBind`
  - `Dorsal-3D` *(with optional `R-379` CWM 1-slot counterfactual masking probes, `R-387` continuous physical-time RoPE $\theta_k \Delta\tau$ + Plücker 3D ray embeddings with learned `missing_calib` token fallback [keeping passive-video collapse regularizers per Table 12 counterpoint], & dynamic `24×24` / `384px` `DorsalPyramidTap` if needed after `M142-2d`; align train/eval `obs_mass` scale — `train_dorsal3d_pytorch.py:2557,2722` `25.0 / active_mass` vs `dorsal_3d.rs:2978` hardcoded `obs_mass * 80.0` when `null_sink_bias.is_some()`)*
  - `Wernicke`, `DiscourseDirector`, `OutputRouter`, `Plausibility`
  - **`JEPA-2 Core v3` (`workspace_jepa_v3_512d.bpk`) — Part 1 True Stochastic Latent $z_t = (k_t, \xi_t)$ Upgrade (`model.rs`, `world_model.rs`, `engine.rs`, `plasticity.rs`, `R-388`–`R-393`):**
    1. **Structural Afterstate $\to$ Chance Coda (`1 NFE`, `< 0.8M` params, `0` inverse encoder $q_\phi$):** Restrict `action_cond` injection strictly to Controllable slots `0..8` to form deterministic Afterstate $\tilde{S}_t$ (`R-389`); replace additive `dt_proj` with `R-387` continuous physical-time RoPE ($\theta_k \Delta\tau$); replace slot-collapsed `slots.mean_dim(1)` branch projection with a discrete fork prior $\pi_\theta(k_t \mid \tilde{S}_t^{\text{exog}})$ ($K = 4$, disconnecting topological modes per `R-392`) + rank-16 FiLM continuous noise $\xi_t \sim \mathcal{N}(0, I_{16})$ (`R-390`) predicting **per-slot residual transitions** $\hat{S}_{t+1}^{(k, \xi)} \in \mathbb{R}^{16 \times 512}$.
    2. **Strictly Proper Mixture + Inter-Slot Variogram Energy Score (`R-334`, `R-390`, `R-393`):** Delete improper `+ 0.15 * mean_branch_cos` and `beta = 0.45` under-repulsion in `world_model.rs`; evaluate 2 independent noise draws $\xi^{(1)}, \xi^{(2)}$ per branch ($4 \times 2 = 8$ samples in 1 batched matmul) under the exact $\frac{1}{2}$-repulsion $\pi_\theta$-weighted Energy Score over (a) per-slot spherical distance, (b) low-dim `progress_head[32]` coordinates, and (c) inter-slot Gram variogram $\|G(\hat{S}) - G(S)\|_F$ (plus batch-marginal $\text{KL}(\text{Uniform} \,\|\, \bar{\pi}_{\text{batch}})$ anti-dead-branch floor).
    3. **Committed Particle Rollouts & Hopfield Multi-Well Snapping (`R-269`, `R-364`):** Delete `pred_branches.mean_dim(1)` centroid averaging in open-loop BPTT (`world_model.rs`) and `M82` dreaming (`plasticity.rs`); every multi-step rollout commits to a sampled $(k_\tau, \xi_\tau) \sim \mathbb{P}_\theta$ per step and applies soft Modern-Hopfield multi-well attraction (`HopfieldStepBank` / `VramMemoryIndex` when `CSLS_sim >= tau_snap`) every 2 steps so distinct branches lock onto distinct concept wells without drifting off-manifold.
    4. **Orthogonal `aleatoric_spread` vs. `epistemic_ignorance` Split (`R-329`, `R-366`):** Separate **`aleatoric_spread`** ($H(\pi_\theta) +$ mixture branch distance, exposed via additive `#[serde(default)] pub aleatoric_spread: f32` on `EpochTelemetry` for `M144` CVaR CEM, `M145` `CognitiveBlackboard` contingency branching, `web_cockpit.rs`, and `mcp.rs`) from **`epistemic_ignorance`** (`1 - CSLS_top1_sim(S̃_t, HopfieldStepBank)` + fast regional prediction-error EMA) — explicitly excluding hot same-`document_seq` / un-slept wake episodic traces (query only non-quarantined Tier-2 semantic or sleep-consolidated prototypes to prevent Koriat's hot-echo fluency illusion in `SelfModel::evaluate_decision_gate`). Route true `epistemic_ignorance` into `WorkspaceStepOutput::epistemic_dispersion` / `EpochTelemetry::epistemic_dispersion` so every existing epistemic consumer — `Core v3` adaptive thinking steps `T` (`model.rs`), `FoveaTer` active saccades (`vision_bind.rs`), `M62` `SelfModel` abstention, `M63` `EIG` `do()` experiments, `M82` dream rejection (`plasticity.rs`), `EpistemicGap` minting (`neurogenesis.rs`), spoken certainty/hedging (`discourse_planner.rs`), `InnerVoice` reflection (`inner_voice.rs`), and mental-sketch triggers (`daemon.rs`) — stops firing on mastered stochastic forks.
  - Clean re-hydration of `data/sessions/live`
- **Untouched Assets:** `ThoughtRealizer 136.5M`, `NeuralVoice`, and `SpeakerEncoder` remain **100% untouched**.

---

## 3. Pre-Registered Promotion Gates

| Benchmark / Check | Baseline | `M146` Target Gate |
|---|---|---|
| `WiC dev` (`n=638`) | `54.2%` | **`>= 66.0%`** |
| `SimLex-999` EN / PT (`rho`) | `~0.429` | **`>= 0.58`** |
| `COCO val2017 R@10` (`n=1000` / `n=100`) | `7.8%` / `38.0%` | **`>= 25.0%`** / **`>= 65.0%`** |
| `SugarCrepe` (overall / `swap`) | `52.2%` | **`>= 66.0%`** / **`swap >= 64.0%`** |
| Zero-shot `ESC-50 Fold 5` | `13.5%` | **`>= 45.0%`** |
| Temporal audio-order probe (`A⊕B` vs `B⊕A`) | N/A | **`>= 80.0%`** |
| `SpeechCmd` | `>= 90%` | **`>= 90.0%`** |
| `Core v3` Symmetric Bimodal Fork Probe (`Left`/`Right`, `n=128`) | Centroid collapse | **`0.0%` chasm collapse** (`min_mode_cos >= 0.90`, `\|π_L - 0.5\| <= 0.08`; unimodal `max_k π_k >= 0.85`) |
| `Core v3` Aleatoric vs. Epistemic Split Probe | Conflated (`T=6` on 50/50 fork) | Mastered 50/50 fork: **`aleatoric >= 0.55`, `epistemic <= 0.20`, `T <= 2`**; OOD unseen: **`epistemic >= 0.55`, `T >= 4`** |
| `cargo xtask audit-licenses` | `0` | **`0` violations** (`0` `CC BY-SA` Wiki, `0` `ESC-50` ID overlap) |
| `eval --session data/sessions/live` + 4 Core Invariants | `100.0/100.0` | **`Composite 100.0/100.0`** + **4/4 invariant tests PASS** |
