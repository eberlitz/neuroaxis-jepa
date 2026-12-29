# Milestone 142 — Permissive Sensory Scale-Up (`M142-1` Sound Imagination on `HTS-AT-Tiny`, `M142-2` Dorsal-3D `NullSink`/`QK-Norm` & Ventral Backbone Scale-Up, `M142-3` Residual `SenseHead`)

> **Status (`2026-12-29`, Branch `milestone_m142_sensory_scaleup`):** `M142-2a` completed as an **Honest Negative / Mixed Ablation** (new all-time highs on `internal_val n=500` and `m139_voe_dev`, but `permanence=71% < 75%` and blind `IntPhys 2 Main fps=3` `46.7%` `lam=0.15` / `48.7%` BU vs Pass 12 `51.8%`/`51.3%`). Pass 12 Ep 2 remains the staged reference; the 2D vision sunset remains locked; **`M142-2b` Option A (`~19.49M` `VisionDualTower`)** is definitively triggered and approved. All 9 Step-0 baseline SHA-256 locks remain intact.

## 1. Read-Only Step-0 Baselines & SHA-256 Locks

All baselines below remain untouched until a candidate explicitly clears its pre-registered gate:

| Asset | SHA-256 / Key Baseline |
|---|---|
| `data/checkpoints/vision_dual_tower_512d.bpk` | `29ff903fbdbb9fbdbc75e5cd47b733039f459ada445d86522fd6056743a2a87d` (`10.77M`, `16×16`, `val_r1=19.14%`, `val_r10=59.57%`, `val_negclip=84.77%`) |
| `data/checkpoints/vision_bind_512d.bpk` | `416b1a23e1e065729b7e9e5f9f0ec0da1e6df8af3c3c827cd1d30eb605db43ff` (`val_negclip_base=89.68%`, `val_negclip_bound=91.92%`) |
| `data/checkpoints/imagination_arm_b_512d.bpk` | `82bb51c440bf5eba225ba1ee1a7f10e1e072ede56f2053a17b1547568ab5556d` |
| `data/checkpoints/imagination_arm_c_ref_512d.bpk` | `f94ffca446934485c870a1131ad5ac51a329f12d8cfa9a88d53adedc9a1e0652` |
| `data/checkpoints/imagination_motion_lora_512d.bpk` | `e848eb404e2634319ed2bf804f247a9e7f192b47a900ed05a1e128c48812a9ef` |
| `data/checkpoints/temporal_vision_512d.bpk` *(retirement candidate)* | `b98898513167b577022fb7223fe55c6c8e1e133aea5641b0e814615ba9b8a3a4` |
| `data/checkpoints_m133_physics/slot_physics_256_512d.bpk` *(retirement candidate)* | `de9a7954c12d5d5ab409b3b274a8b1dd5ce32e535fb6d3d6dc0a76c837be1de4` |
| `data/checkpoints/thought_realizer_136m_m138.bpk` | `e27e12c6e375159046dc657ebc1053a865f7a655d5915238949632aca56467e6` |
| `data/sessions/live/memory.cbor` | `7f429c214be0e7df637e6a5eb73a69ef299ae631cc304584ea00746ce5093c9d` |
| `Pass 12 Ep 2` `dorsal_3d_physics_512d.bpk` *(staged ref, untouched)* | `61438ec2559c7ba5edec527a0d925adf82e94742915a0d631c770980fc23dfa2` (`internal_val`: `depth_spearman=0.8732`, `pose=0.327°/0.0203`, `revisit=100%`, `occ=98.52%`, `cf=93.0%`, `roll_drop=0.0 pp`; `m139_voe_dev=85.8%` @ `lam=0.15` / `84.5%` BU; blind `IntPhys 2 Main`: `51.8%` @ `fps=3` / `49.5%` @ `fps=2`, BU `51.3%`/`51.5%`) |
| `M142-1` Step-0 `bench m113` (`/tmp/speedup_after/m113_step0.json`) | `audio=speech_bcresnet`, `coco_single_k1=0.9079`, `simworld_single_k1=0.9897`, `esc50_single_k1=0.8254` (`k2=0.8562`, `sel=0.8438`), `recall[Audio] acc=15 rej=1`, `frozen_hashes_unchanged=true` |
| `M142-3` Step-0 `WiC dev` (`D-173` `eval`) | `WiC dev (n=638) = 54.2%`, `SimLex-999 EN rho = 0.429`, `Composite 100.0/100.0` |

## 2. Staged `M142-2a` Artifacts (Colab G4 RTX PRO 6000 Blackwell, `95 GiB VRAM`)

Trained on the exact `40,362` `.m36d` clips from Pass 12 Ep 2 with **zero extra parameters (`8,532,636`)**, `spatial_demean=true`, L2 QK-Norm `qk_norm_tau=20.0`, `R-216` `null_sink_bias=10.0` (`cos_thr=0.50`), `sink_band_weight=0.50`, `K+1` mixture `L1` recon, and normalized active-`K` `L2` usage entropy:

- Drive folder: `/content/drive/MyDrive/neuroaxis/neuroaxis_m139_colab/m142_2a_nullsink_ckpts/` (`pass12_ckpts/` untouched)
- `dorsal_3d_ep1.bpk`: `sha256=a1f7b46eef36c66eabfca053c8c37687a17d83bd75b23c38cbbd85f20bdf9c13`
- `dorsal_3d_ep2.bpk`: `sha256=2dabe11f5e3e90589857e706c9d7fc0688d89c6c4abb45c6ad315c9531a5071b`
- `dorsal_3d_ep3.bpk`: `sha256=d15202ac17039ba07ac294f5b764d8c13473949af36d6a4433fadd679e3166a0` (`ema=2.2312`, `1,047.0s` total 3 ep)

## 2b. Verified `M142-2a` Scorecard vs. `Pass 12 Ep 2`

- **PyTorch CUDA ↔ Rust Vulkan FP32 Parity (`dorsal_3d_ep3.bpk`, `clevrer_09500_f3.m36d`):** **PASS** (`<= 7.4e-5`; `d64_t8_mean` diff `7.9e-7`, `pose_t8` max diff `9.8e-6`, `slot_t8_mean` `6.5e-8`, `xyz_t8_mean` `3.1e-5`, `pm8_mean` `7.4e-5`, `vm8_sum` `0.0`, `l1_t8_frustum` `3.8e-5`).

| Metric | Pass 12 Ep 2 (ref) | `M142-2a Ep 2` | `M142-2a Ep 3` |
|---|---|---|---|
| `internal_val` (`n=500`, `ramp=0.7390` exact) `depth_spearman` | `0.8732` | **`0.8739`** | **`0.8758`** |
| `internal_val` `pose_rot / pose_trans` | `0.327° / 0.0203` | **`0.316° / 0.0202`** | **`0.315° / 0.0202`** |
| `internal_val` `monocular_revisit` | `100.0% (133/133)` | `98.5% (133/135)` | `99.3% (134/135)` |
| `internal_val` `occlusion_ordering` | `98.52%` | **`98.73%`** | **`98.73%`** |
| `internal_val` `counterfactual_voe` | `93.0%` | **`96.2%`** (`clevrer 115/119`, `movi_c 117/119`, `other 135/144`, `pinhole3d 114/118`) | **`96.0%`** |
| `internal_val` `roll_30_45_degradation` | `0.0 pp (38/40)` | **`0.0 pp (39/40)`** | **`0.0 pp (40/40)`** |
| `m139_voe_dev` (`n=400`, `lam=0.15`) `ALL` | `85.8% (343/400)` (`cont=91%, imm=91%, perm=75%, sol=86%`) | **`86.25% (345/400)`** (`cont=95%, imm=88%, perm=71% [<75% gate], sol=91%; Fix=94.1%, Mov=84.1%, Roll=80.3%`) | `85.0% (340/400)` (`cont=96%, imm=90%, perm=70%, sol=84%`) |
| `m139_voe_dev` (`n=400`, `lam=0.00` BU) `ALL` | `84.5% (338/400)` | `83.0% (332/400)` (`perm=61%`) | `83.5% (334/400)` (`perm=63%`) |
| **Blind `IntPhys 2 Main`** (`394` pairs, `fps=3`, `lam=0.15`, `ep2` ONLY) | **`51.8% ± 4.9`** (`Fix=50.7%, Mov=52.3%, \|F-M\|=1.6 pp, roll30=49.0%`) | `46.7% ± 4.9` (`Fix=49.3%, Mov=45.4%, cont=45.1%, imm=53.5%, perm=43.5%, sol=45.4%, ctrl=49.5%, roll30=52.5%`) | *not run* |
| **Blind `IntPhys 2 Main`** (`394` pairs, `fps=3`, `lam=0.00` BU, `ep2` ONLY) | **`51.3% ± 4.9`** (`Fix=51.5%, Mov=51.2%`) | `48.7% ± 4.9` (**`Fix=56.0%`** [`+4.5 pp` vs Pass 12 BU, `+3.0 pp` vs `ctrl 53.0%`], `Mov=45.0%` [`-6.2 pp`], `\|F-M\|=11.0 pp`, `cont=46.3%, imm=51.2%, perm=48.2%, sol=48.9%`) | *not run* |

*(Single-shot diagnostic blind eval on `ep2` ONLY — `ep1`/`ep3` NOT run, zero blind tuning, `frozen_checkpoints_unchanged=true`.)*

- **Actionable Diagnosis & Next Step (`M142-2b` Option A):**
  1. Fixed-camera BU (`56.0%`) and in-domain 3D (`cf_voe=96.2%`, `m139_voe_dev=86.25%`) improved, while Moving-camera UE5 (`45.0%`) and `permanence` (`71%` dev, `43.5%` UE5) regressed: on the frozen `10.77M` `16×16` Ventral stem, moving foliage/parallax yields weak foreground patch norms that fall below `NullSink` `cos_thr=0.50` and get absorbed into background.
  2. Retain the clean, zero-overhead `DorsalSlotBindConfig` runtime and PyTorch trainer code (defaulting off for Pass 12 compatibility), preserve Pass 12 Ep 2 and all 2D physics baselines untouched, and launch **`M142-2b` Option A** (`ConvNeXt [3,3,5]` + `IJepa d=384, h=6, L=7, ff=1536`, `~19.49M` params / `~74.3 MiB` FP32; recalibrate `null_sink_bias` softer when retraining Dorsal-3D afterward).
  3. **Colab G4 `M142-2b` Staging Verified:** `permissive_vision` (`54,543` rows: `pd12m 23,991`, `openimages 20,905`, `docci 9,647`; `100/100` random PIL opens OK; native W p10/p50/p90 `256/341/386`, H `256/256/357`), `stage1_vision_2drope_ckpts.tar` (`96.77 MiB`), `trimodal_shards_m121_v3.tar` (`1562.97 MiB`).

## 3. Pre-Registered Sub-Milestone Gates

### `M142-2a` — Controlled `NullSink` + `QK-Norm` + `Spatial Demeaning` Ablation (Fixed `10.77M` Ventral Stem)
- **PyTorch ↔ Rust FP32 Parity:** On `clevrer_09500_f3.m36d`, `d64_t8_mean`, `pose_t8`, `slot_t8_mean`, `xyz_t8_mean`, `pm8_mean`, `l1_t8_frustum` must agree within `<= 1e-4`.
- **`internal_val` (`n=120`):** `depth_spearman >= 0.85`, `pose_rot < 1.0°`, `pose_trans < 0.04`, `monocular_revisit >= 95.0%`, `occlusion >= 95.0%`, `counterfactual_voe >= 90.0%`, `roll_30_45_degradation_pp <= 2.0 pp`.
- **`m139_voe_dev` (`n=400`, `lam=0.15` & `lam=0.00` BU):** `>= 84.5%` overall AND all 4 principles (*permanence, immutability, continuity, solidity*) `>= 75.0%`. Passing unlocks **ONE single-shot blind `IntPhys 2 Main` evaluation** (`394` pairs, `fps=3` `--check-roll-deg 30` & `fps=2`, zero blind tuning) on the single dev-winning epoch vs Pass 12 Ep 2 (`51.8%` / `51.5%` BU).
- **2D Vision Sunset Unlock:** `temporal_vision_512d.bpk` and `slot_physics_256_512d.bpk` may ONLY be retired if blind `IntPhys 2 Main >= 60.0%` @ `fps=3` (`>= 57.5%` @ `fps=2`, `|F-M| <= 5.0 pp`, beats `ctrl` by `>= +8.0 pp`).

### `M142-2b` — Ventral Backbone Scale-Up (`VisionDualTower` + `VisionBind` BF16) + Dorsal-3D Retrain
Triggered if `M142-2a` confirms a frozen `10.77M` `16×16` Ventral backbone ceiling on UE5 `IntPhys 2 Main`:
- Train scaled permissive `VisionDualTower` (`permissive_vision.tar`: `54,543` PD12M/OpenImages/DOCCI images, zero CC BY-SA/non-permissive) and `VisionBind` on Colab G4 BF16.
- Must strictly beat current `VisionDualTower` (`COCO R@10`, `SugarCrepe`, `val_r1=19.14%`, `val_negclip=84.77%`) and `VisionBind` (`val_negclip_bound=91.92%`), then retrain Dorsal-3D with `M142-2a` `NullSink`/`QK-Norm`/`spatial_demean` to target blind `IntPhys 2 Main >= 60.0%`.

### `M142-1` — Retrain `M93` Sound Imagination onto Frozen `HTS-AT-Tiny` (`audio_env_encoder_512d.bpk`)
- Train strictly on `ESC-50`-excluded permissive `FSD50K` (`0` shared ESC-50 Freesound IDs) and emit `sound_imagination_512d.meta.json` declaring `audio_env_encoder` / `env_hts_at`.
- **Gate:** `bench m113` auto-selects `env_hts_at` via `AudioMonitorEncoder::load_preferred` with **`esc50_single_k1 >= 0.80`** (vs collapsed `0.3555` in `M140-2`), **`recall[Audio] acc >= 14/16`**, `frozen_hashes_unchanged = true`, `eval Composite 100.0/100.0`.

### `M142-3` — Residual `SenseHead` `WiC` Gate
- Must beat baseline `WiC dev 54.2%` (`n=638`) cleanly with zero regression on `SimLex-999 EN rho` (`>= 0.429`) and `eval Composite 100.0/100.0`.

## 4. Invariants & Hygiene
- `0` edits to `AGENTS.md`, `data/sessions/live/`, or locked baselines until promotion gates pass.
- Strictly permissive training corpora (`audit-licenses`: `0` violations).
- Held-out eval isolation: never ingest `COCO test`, `ESC-50 Fold 5`, unseen `SugarCrepe`, or `IntPhys 2 Main`.
- Production code free of `.unwrap()` / `.expect()` / `panic!()`; additive `#[serde(default)]` metadata.
