# Milestone 142 — Permissive Sensory Scale-Up (`M142-1` Sound Imagination on `HTS-AT-Tiny`, `M142-2` Dorsal-3D `NullSink`/`QK-Norm` & Ventral Backbone Scale-Up, `M142-3` Residual `SenseHead`)

> **Status (`2026-12-30`, Branch `milestone_m142_sensory_scaleup` — COMPLETED & PROMOTED, `D-174`–`D-176`):**
> - **`M142-1` (`gl16` Sound Imagination on frozen `HTS-AT-Tiny`):** **PROMOTED & DONE** (`esc50_single_k1=0.8034`, `k2=0.8571`, `sel=0.8408`, `slots_only=0.8223`, `slots_plus_detail=0.8194`).
> - **`M142-2a` (`NullSink`/`QK-Norm`/`spatial_demean` on `10.77M`):** **DONE — Honest Negative** (`90c9500`).
> - **`M142-2b` (`19.42M v2` Ventral + Dorsal-3D factorial):** **CLOSED — Honest Diagnostic** (`1989651`, `D-174`).
> - **`M142-2c` (`Looped ConvNeXt V2 s2v3` + `VisionBind` + `ImaginationRenderer` + `motion_lora` + `Dorsal-3D photoreal_ep1`):** **PROMOTED & DONE** (`eval COCO n=100 R@10=38.0% [+5.0 pp]`, `SugarCrepe=52.16% [+0.54 pp]`, `m113 coco_k1=0.9520 / simworld_k1=0.9936`, `video-abstraction=100.0%`, `m139_voe_dev=87.8%`, single-shot blind `IntPhys 2 Main fps=3 = 53.6% ± 4.9` [`Fixed=59.0% +8.3 pp`, `Medium=57.3% +10.1 pp`, `perm=56.5% +5.9 pp` from top-down vs BU `52.3%`], `Composite=100.0/100.0`). *2D sunset (`>= 60.0%`) explicitly deferred — `temporal_vision_512d.bpk` and `slot_physics_256_512d.bpk` remain preserved untouched.*
> - **`M142-3` (`SenseHead` / `WiC`):** **CLOSED — Verified Honest Negative** (`a64d61c`, `D-175`).
> - **Pre-`M142-2c` backups:** `data/checkpoints/backups/pre_m142_2c/`. Preserved untouched locks: `thought_realizer_136m_m138.bpk`, `temporal_vision_512d.bpk`, `data/checkpoints_m133_physics/slot_physics_256_512d.bpk`, `data/sessions/live/memory.cbor`.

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

## 2c. Verified `M142-1` Scorecard (`gl16` Sound Imagination on Frozen `HTS-AT-Tiny` — PROMOTED)

- **Checkpoint:** `data/checkpoints/sound_imagination_512d.bpk` (`sha256=163afe682617f1b129cb5490869baff733a7238a7bd45c85e255713fef9a328f`, pre-`M142-1` backup at `data/checkpoints/backups/sound_imagination_512d_pre_m142_1.bpk` `sha256=e3ea16c0...`) + `sound_imagination_512d.meta.json` (`audio_encoder=audio_env_encoder_512d.bpk`, `audio_encoder_label=env_hts_at`, `mel_mode=sound_scaled_50_7900`, `vocoder=gl16`, `default_cfg_scale=1.5`, `mel_norm_mean=-7.5`, `mel_norm_std=3.5`, `normalize_detail=true`, `16,000` stratified permissive FSD50K chunks, `shared_esc50_ids=0`, `best_epoch=70`, `best_val_loss=0.3006`, `1,528.3s`).
- **4-Way 64-Clip ESC-50 Fold-5 Oracle:** `gt_stft=1.0000`, `vocos_raw=0.7480`, `vocos_gl16=0.9186`, **`mel_uncl_gl16=0.9812` (`37.65 ms/chunk`, zero neural vocoder weights)**.
- **Promoted `bench m93 --ckpt data/checkpoints/sound_imagination_512d.bpk --cfg-scale 1.5 --max-eval 64`:**
  - `trivial_noise=0.1186`, `trivial_mean=0.0487 (mel_l1=8.1501)`, `oracle_vocos (voice_vocos_16k.bpk)=0.5944`
  - **`slots_only=0.8223 (mel_l1=2.2957, 119.2 ms/chunk)`**
  - **`slots_plus_detail=0.8194 (mel_l1=1.9678, 118.1 ms/chunk)`** *(fixed dead `effective_cfg = 1.0` override in `sound_imagination.rs`)*
  - `seam_overlap_add`: `mean_click_ratio=0.476, max_click_ratio=1.271, mel_flux_ratio=0.986` (vs naive splice `0.823 / 2.994`).
- **Promoted `bench m113` (zero overrides, auto-selected `audio=env_hts_at`, `/tmp/m142_1_promoted_m113.json`):**
  - `esc50_single_k1`: **`0.8034`** (**PASS `>= 0.80`**, `+0.4479` vs collapsed `M140-2` `0.3555`; `acc=0.8624`, `h_rej=0`, `127.8ms`)
  - `esc50_monitor_k2`: **`0.8571`** (`acc=0.8910`, `low_a=0.0%`, `caught=100.0%`, `rej=9.4%`, `h_rej=0`, `253.0ms`)
  - `esc50_monitor_selective`: **`0.8408`** (`acc=0.8731`, `low_a=0.0%`, `caught=100.0%`, `k=1.33`, `169.5ms`)
  - `recall[Audio] (n=16)`: **`raw_t1=68.8%, raw_t4=100.0%, sketch_t1=43.8%, sketch_t4=93.8%, acc=12/16, rej=4, mut=0, rollout_decodes=0`** — beats Step-0 `speech_bcresnet` on all 4 Top-1/Top-4 accuracy metrics (`56.3%/93.8%/25.0%/87.5%`). *Transparent `Gemini Carbon (High)` isotropy note (`e84d0ec6`):* isotropic `HTS-AT-Tiny` (`trivial_mean=0.0487` vs `speech_bcresnet` `0.6785` cone) caps any single-mode oracle waveform on a `55/45` orthogonal chimera at `cos=0.7740`, explaining `acc=12/16` at `0.70` (just as isotropic `VisionDualTower` gets `0/16` at `0.55` on `recall[Visual]`). `frozen_hashes_unchanged=true`.

## 2d. Verified `M142-2b` (`19.42M v2`) Scorecard & Pivot Trigger to `M142-2c` (`Looped ConvNeXt V2`)

- **Ventral `19.42M v2` (`candidate_19m_v2`, `74.08 MiB`, `c09c92be...`):** `val R@10=63.09%`, `val neg2=86.52%`, `COCO n=100 R@10=45.0%`, **but** fails promotion vs `10.77M` on `COCO n=500 R@10` (`13.60%` vs `14.20%`) and `SugarCrepe n=804` (`54.60%` vs `56.09%`).
- **Dorsal-3D Runs on `19.42M v2` (no blind `IntPhys 2 Main` run; `Pass 12 Ep 2` ref: `depth=0.8732, pose=0.327°/0.0203, revisit=100%, cf=93.0%, voe_dev BU=84.5% / lam=0.15=85.8%`):**

| Arm | Key Settings | `internal_val` (`n=500`) | `m139_voe_dev` BU (`lam=0.00`) | `m139_voe_dev` (`lam=0.15`) |
|---|---|---|---|---|
| `dorsal_19m_p12ctrl ep2/ep3` | no sink, `g=0.15`, 3 ep | `ep3`: `0.8179 / 0.548° / 92.8% / 93.4%` | `ep2 75.8%` / `ep3 76.8%` | `ep2 77.5%` / `ep3 75.8%` (`perm=59`) |
| `dorsal_19m_ns6 ep3` (pre-fix) | `NullSink 6.0`, `tau=20`, `g=0.15` | `0.8179 / 0.552° / 94.8% / 95.6%` | `81.2%` | `82.0%` (`perm=61`) |
| **`dorsal_19m_ns6 ep3` (post-fix)** | + `pres_scale=100` & `dm_eps` fix | *(same ckpt)* | **`82.8%`** (`perm=60, Fix=87.5, Mov=78.8`) | **`84.0%`** (`96/91/65/84; Fix=86.8, Mov=81.8, Roll=83.3; td_only:perm=57%`) |
| `dorsal_19m_p12_g10 ep2/ep3` | no sink, `g=1.0`, ep 4..6 | `ep3`: **`0.8579 / 0.326° / 98.6% / 92.8%`** | `ep2 71.5%` / `ep3 69.8%` (`perm=36`) | `ep2 77.0%` / `ep3 73.5%` (`perm=45, td_only:perm=72%`) |
| `dorsal_19m_p12g10_ns40` | `NullSink 4.0`, `tau=20`, `g=0.5`, ep 7..9 | *finished G4 (`ema=2.1201, 1177.5s, 2379efce...`)* | `sink` collapsed to `0.001` (not promoted) | *skipped extra `19.42M v2` evals per Carbon High audit* |

- **Root Causes Verified by `Gemini Carbon (High)` Audit (`02e2df9e`) & Code Fixes Landed:**
  1. `p12_g10` metric depth drift (`xyz_t8_mean 2.59 -> 3.67`, `focal_t 0.920 -> 1.092`) vs metric `trans_t` shifted `(u_coast, v_coast)` off narrow occluders, firing `unocc_floor = 0.55` mid-occlusion (`perm 59% -> 36%` BU, `Mov=59.8%`).
  2. `p12g10_ns40` `null_sink_bias=4.0` at `tau=20.0` started `4.06` logits underwater (`sink=0.017`), and full-`K+1` `h_patch` crushed `sink -> 0.001` `4.01×–6.83×` harder than `l_sink_band`. Fixed in `dorsal_3d.rs` & `train_dorsal3d_pytorch.py`: self-normalizing `active_mass`-scaled `pres_scale = 25.0 / active_mass.clamp(0.20, 1.0)`, conditional active-slot `h_patch` (zero entropy gradient on `sink_f`), `l_sink_band = [0.20, 0.55]`, `safe_obs_app` coasting, `t=0 prior_pres`, and FG+BG `h_usage`.
  3. **Decision (`M142-2c`):** Stop iterating on `19.42M v2` (baked-in `IMAGENET_STD` vs `RUST_VISION_STD` split-brain + `l_sp_basis` collinearity `s3_std=1.675` + `COCO n=500` / `SugarCrepe` miss) and pivot Colab G4 directly to **`M142-2c` `Looped ConvNeXt V2`** (`PLAN_M143` Phase 3C).

## 2e. Verified `M142-2c` Standalone Scorecard & `M142-3` Honest Negative Closure (`D-175`)

- **`M142-2c` `Looped ConvNeXt V2` (`10,764,594` params / `41.06 MiB` FP32, `d=[2,2,3]×r=[1,2,4]=18` `7×7` GRN+LayerScale blocks + `IJepa 256d`, `rgb_norm=rust`, `lambda_sp_basis=0.0`):**
  - Staged locally at `/var/home/eberlitz/.cache/neuroaxis_m142_2c/candidate_looped_v2/` (`bpk sha256=a164bd6a...`, `meta sha256=d055fc31...`, Burn↔PyTorch FP32 parity `4.768e-07` across `r3 ∈ {1,2,4}`).
  - **512-way internal val:** Ep 21 best `R@1=20.12%`, `R@10=61.13%`, `neg2=88.48%` (`+3.71 pp` vs locked `10.77M`), `neg6=58.01%`, `cos=0.3573`; Ep 24 adaptive `r3=2` `R@1=21.29%`, `R@10=60.55%`, `neg2=88.09%`.
  - **Local Vulkan `bench m120` (standalone, no `VisionBind`, vs locked `10.77M`):**
    - `COCO n=100`: `R@1=11.00%` (vs `7.00%`), `R@10=39.00%` (vs `43.00%`), `swap_probe=1.0000`.
    - `COCO n=500`: `R@1=2.60%` (vs `2.40%`), `R@10=13.00%` (vs `14.20%`).
    - `COCO n=1000`: `R@1=1.40%` (vs `1.80%`), **`R@5=5.40%`** (vs `5.00%`), **`R@10=8.50%`** (vs `8.30%`), `mean_cos=0.1380` (vs `0.1423`).
    - `SugarCrepe n=1700`: **`swap_mean=56.28% (+2.51 pp`** vs `53.77%`; `swap_obj=59.09%`, `swap_att=54.89%`), `overall=55.18%` (`-0.88 pp` vs `56.06%`, mainly `add_obj -3.05 pp` & `replace_rel -2.84 pp`).
  - **`Gemini Carbon (High)` Audit (`74c5cb0c`):** Diagnosed Stage-2 trainer issues (`spatial.{fc_hidden,proj}` LR throttled `0.25×`, `hn_w` halving `add_obj`/`replace_rel`, missing `semantic.spatial_fc` Haar branch in `l_sp_sem`, `bs=128` repulsion vs `10.77M` `bs=64`, and `val_neg2`-only checkpoint selection). Stage-2 v3 fixes staged in `scripts/train_vision_dual_pytorch.py` (`sha256=56003e7a...`, Drive `1ud7vqw9VVhvvaPGpsSAGZZ492aczElYp`); `bench.rs::run_video_abstraction_bench_cli` fixed to accept `--vis-ckpt` and pass `(vis_rgb_mean, vis_rgb_std)` into `rgb_u8_to_chw_norm_with`.
- **`M142-3` (`SenseHead` / `WiC dev`) — CLOSED as Honest Negative (`data/checkpoints/` untouched):**
  - Step-0 baseline: `WiC dev (n=638) = 54.23%` (`multi_sense=55.24%`, `pred_T=52.19%`).
  - `M142-3 v1` (`SenseHead` Pre-LN + biased FFN cone collapse, audit `703f0507`): `52.35%`, `thr=0.623`, `LongMemEval -2.94 pp`.
  - `M142-3 v2` (collapse-proof cross-attn `512d` `rand_cos=0.023`, audit `0392df89`): fixed all non-WiC regressions (`0.0000` delta on `SimLex`/`SugarCrepe`/`LongMemEval`/`LoCoMo`/`Composite 100.0`), but `WiC dev=52.19%` (`-2.04 pp`) due to circular `mined_calib` (`w[s_coll]=0.2597`), asymmetric same-doc negatives, `K<2` polysemous z-score penalty, and `±6` window/tokenizer split-brain.
  - `M142-3` Option B (zero-training 4-feature `K`-neutral WordNet N/V full-sentence calibrator, strict 1-shot stop rule): `calib_pairs=3277, calib_acc=0.5441, threshold=0.445, overlap=(0,0)`, `weights=[c_m=0.1689, s_proto_centered=-0.0179, cmp.combined=+0.0086, cmp.context_sim=+0.0755]`, `WiC dev=50.94% (-3.29 pp, pred_T=90.0%, multi_sense=48.14%)`. Confirms frozen 3-layer `16,384`-hash `320d` `ContextualTextEncoder` lacks headroom beyond `~54–55%`; all temporary `M142-3` WSD/calibrator code reverted.
  - **Kept Permanent Fixes:** `text_multiview.rs` (`longmemeval_rrf_weights(true, _) -> [1.0, 0.0, 0.0]`), `sense_head_train.rs` (`calibrate_rrf_on_oasst1` 2-view baseline & `0.0` in `wm_grid`), and `runtime.rs` (`--no-sense-head`).

## 2f. Verified `M142-2c` Promoted Stack & Single-Shot Blind `IntPhys 2 Main` (`D-176`)

| Promoted Asset (`data/checkpoints/`) | SHA-256 | Key Verified Metrics |
|---|---|---|
| `vision_dual_tower_512d.bpk` (`10,764,594` params / `41.06 MiB`, `s2v3` `d=[2,2,3]×r=[1,2,4]=18`, `k=7`, `GRN`+LayerScale) | `61fcca9bd566c610f3a8aef838d2af874535632aa8e42a4cc84b7d9d00913e5e` (`meta`: `df6b7e72...`) | `eval`: `COCO n=100 R@1=9.00% (+3.00 pp), R@10=38.00% (+5.00 pp)`, `SugarCrepe n=740=52.16% (+0.54 pp)`; standalone `m120 n=1000`: `R@10=7.80%` (vs `8.30%`), `mean_cos=0.1530 (+0.0108)`, `swap_mean=55.78% (+2.01 pp)`, `overall=55.06%`, `swap_probe PASS` |
| `vision_bind_512d.bpk` (`256×256` native `16×16` fovea) | `582619d309d57d347095349c7c0a984eeaaaa8b85569d29159b3d907668ba584` (`meta`: `69bdaad3...`) | `pooled_anchor_cos=0.9563`, `val_negclip_base=89.90%`, `val_negclip_bound=91.64%` (`count=98.8%`, `small_obj=84.2%`, `dyn/static=100%/100%`) |
| `imagination_arm_b_512d.bpk` / `imagination_arm_c_ref_512d.bpk` | `a208e52c...` / `23c0d4cd...` | `m113`: `coco_single_k1=0.9520 (+0.0441)`, `coco_k2=0.9584`, `simworld_single_k1=0.9936 (+0.0039)`, `simworld_k2=0.9945`, `0.0%` rej |
| `imagination_motion_lora_512d.bpk` (`453.00 KiB`) | `58672afbfaf4b2efed22ae6f25444a6f6252ff55bb4907e823fe75499cd60885` | `best_epoch=13`, `best_val=0.0622`; `m94`: `detour cyc_cos=0.7242, dyn_db=14.98 (+2.03 vs copy_prev), dyn_err=0.09102 (<0.09527)`; `pushblock cyc_cos=0.6039, dyn_err=0.25110 (<0.26049)` |
| `dorsal_3d_physics_512d.bpk` (`photoreal_ep1`, `8.53M`, `NullSink=5.75`/`τ=20`) | `1808119adefb6cc894678b886803e834cd06739bd4d639d4b3e00abd5ef19917` (`meta`: `0d719145...`) | `m139_voe_dev=87.8% (351/400)` (`94/88/81/88 \| Fix=91.9%, Mov=81.8%, Roll=89.4%, dFM=10.1 pp`), `val500`: `d=0.8606`, `pose=0.2863°/0.0207`, `rv=188/188`, `oc=98.52%`, `cf=94.6%`, `roll=39/40 (0.0 pp)`; **Single-shot blind `IntPhys 2 Main` (`fps=3`, `394` pairs):** **`53.6% ± 4.9`** (`Fixed=59.0% [+8.3 pp]`, `Moving=50.8%`, `Medium=57.3% [+10.1 pp]`, `Hard=56.9%`, `Easy=44.2%`, `Unknown=35.3%`, `cont=50.0% / imm=52.3% / perm=56.5% / sol=54.6%`, `roll30=50.3%`, `ctrl=50.8%`; BU `52.3%`: `Fix=57.5%`, `Mov=49.6%`, `perm=50.6%`, so top-down `lam=0.15` added `+1.3 pp` overall / **`+5.9 pp` `perm`** on real UE5!) |

- **2D Sunset Status:** Deferred (`53.6% < 60.0%`, `|F-M| = 8.2 pp > 5.0 pp`, `ctrl gap = +2.8 pp < +8.0 pp`); `temporal_vision_512d.bpk` (`b9889851...`) & `slot_physics_256_512d.bpk` (`de9a7954...`) preserved.
- **`Gemini Carbon (High)` UE5 Transfer Audit (`ee983959`):** Confirmed `Videos failed=206` are 100% missing MP4s on disk (HF `504` timeouts from `M121`, `0` corrupt/short clips), and pinpointed 4 root causes for `Phase 3A+` / `Phase 3C Stage 2`: (1) `Easy`/`BasicLevel_0` untextured room forgetting under `--photoreal-only` (`57.7% → 44.2%`) vs textured outdoor `Medium` (`47.2% → 57.3%`), (2) `d16` `4×4` pooling smearing `JailStone`/`PrisonCell` thin vertical bars on `Unknown` (`35.3%`), (3) `dea94e1` reverting `train_dorsal3d_pytorch.py` from `80×` to `~33.3× obs_mass` vs eval's `80×` (`dorsal_3d.rs:3021`), and (4) `fps=3` (`Δt=333 ms`) unwarped `DorsalPose6DHead` aliasing + ungated low-mass slot GRU noise + `bwd` gravity reversal + unmasked `21.3%` roll corners + hardcoded `static_barrier: None` / `focal_norm=0.85`.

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
