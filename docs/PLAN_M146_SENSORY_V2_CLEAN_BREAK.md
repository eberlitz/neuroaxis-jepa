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
6. **Zero-Retrocompatibility Rule (Invariant 6):** Delete legacy hash-bucket text, `SenseHead`, and superseded sensory weights cleanly upon gate pass; keep **`ThoughtRealizer 136.5M`, `NeuralVoice`, and `SpeakerEncoder` untouched**.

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

### `M146-4` — Clean Downstream v2 Hub Cutover
- Re-align and retrain downstream modules onto the v2 `512d` hub (`~2–4` GPU-h on Colab BF16):
  - `grounding_512d`
  - `FusionHygiene` (nonlinear cross-modal MLP per `R-376`, no linear cross-modal Procrustes)
  - `VisionBind`
  - `Dorsal-3D` *(with optional `R-379` CWM 1-slot counterfactual masking probes, `R-387` continuous physical-time RoPE $\theta_k \Delta\tau$ + Plücker 3D ray embeddings with learned `missing_calib` token fallback [keeping passive-video collapse regularizers per Table 12 counterpoint], & dynamic `24×24` / `384px` `DorsalPyramidTap` if needed after `M142-2d`)*
  - `Wernicke`, `DiscourseDirector`, `JEPA-2 Core v3`, `OutputRouter`, `Plausibility`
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
| `cargo xtask audit-licenses` | `0` | **`0` violations** (`0` `CC BY-SA` Wiki, `0` `ESC-50` ID overlap) |
| `eval --session data/sessions/live` | `100.0/100.0` | **`Composite 100.0/100.0`** |
