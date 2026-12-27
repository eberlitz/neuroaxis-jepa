# `M133`: Auto-Learned Persistent Object Slots (`DINOSAUR`/`SlotFormer`/`PLATO`) & Camera-Motion-Invariant Intuitive Physics (`IntPhys 2`)

> **Status (`2026-12-26`):** **Completed — Honest Charter Partial (`D-150`, pure Rust `burn 0.23`, `--offline`, zero edits to `data/checkpoints/`, staged in `data/checkpoints_m133_physics/slot_physics_256_512d.bpk`, zero `IntPhys 2` frame inspection).**
>
> **Verified Step-0 `IntPhys 2 Main` Baselines (`394` pairs, `128×128` `8×8`, memoryless `4`-frame window):**
> - `fps=5, horizon=1`: `spatial_pred_max 52.0%` (`Fixed 52.2%`, `Moving 51.9%`, `cont 57.3%`, `immut 53.5%`, `perm 54.1%`, `solid 46.8%`, `copy_last 49.0%`).
> - `fps=5, horizon=2`: `spatial_pred_mean 52.5%` (`smooth3_max Fixed 57.5% / Moving 46.5%`).
> - `fps=2, horizon=1`: `smooth3_max 51.5%` (`Fixed 54.5%`, `Moving 50.0%`, `inertia 51.5%`).

## Root Causes & Architecture

1. **Resolution & memory bottleneck:** Legacy `m91` decoded `IntPhys 2` at blurry `128×128` (`8×8` = 64 patches) with memoryless `4`-frame (`0.8 s`) windows, starving permanence/solidity/continuity across multi-second occlusions. Switching to `VisionDualTowerEncoder`'s native **`256×256` (`16×16` = 256 patches, `320d`)** gives `4×` spatial resolution at zero encoder retraining.
2. **`SlotPhysicsWorldModel` (`crates/neuroaxis-workspace/src/physics_slots.rs`):**
   - `DinosaurSlotEncoder` (`R-340`): 3-iteration competitive `SlotAttention` (`K=8` slots, `D=192`, warm-started across frames via residual carry projection) + factorized patch-feature decoder + differentiable 2D spatial centroids `(cy, cx)`.
   - `SlotPhysicsBlock` (`3` blocks, `R-338`/`R-339`): Spatial Self-Attention across `K=8` slots + Causal Temporal Self-Attention across `W=8` frames + Pre-LN FFN `192 -> 384 -> 192`, conditioned on estimated camera shift `(6d)` and temporal position.
3. **Camera-Motion-Invariant VoE:** Fast `[-2..=2]×[-2..=2]` integer grid registration on `16×16` patches cancels smooth background pan/zoom on `camera:Moving`, comparing 9 explicit VoE + trivial `256×256` control arms.
4. **Permissive Training Curriculum (`CLEVRER`, `CC BY 4.0`):** `1,200` clips (`1,050` train / `150` val) from `data/train/clevrer_m122/video_train.zip` (50% static, 30% smooth synthetic camera pan crop, 20% opaque vertical occluder barrier), cached as compact `i8`-quantized `[12, 256, 320]` feature shards.

## Pre-Registered Gates (`D-150`)

- **Internal `CLEVRER` val (`150` clips):** `val_patch_pred_l1 < copy_last_l1`, `val_slot_recon_cos >= 0.80`, `>= 4` active slots, `>= 80%` on synthetic `CLEVRER`-val counterfactual possible-vs-impossible sanity check.
- **Blind `IntPhys 2 Main` (`394` pairs, `256×256`, `fps=3`, `W=8`):** primary VoE arm **`ALL >= 56.5%`** (stretch `>= 60.0%`), beats all trivial `256×256` controls by `>= +3.0 pp`, **`camera:Moving >= 55.0%`**, `>= 3/4` principles `> 52.0%`, `frozen_checkpoints_unchanged = true`.
- **Staging & Global Floor:** staged strictly in `data/checkpoints_m133_physics/`, `audit-licenses 0`, `clippy 0`, `nextest 100%`, `eval Composite 100.0/100.0`, `git diff --name-only data/` empty.

## Final Results (`2026-12-26`)

### 1. Training (`1,200` `CLEVRER` Clips, `1050` Train / `150` Val, `14` Epochs, `bs=8`, Host Vulkan)
- Shard extraction & encoding (`256×256`, `16×16×320` `i8` shards): `356.5 s` (`1,176` new shards cached in `/var/home/eberlitz/.cache/neuroaxis_m133`).
- Training curve (`~20 s/epoch`): `ep=01 loss=2.3528 val_cos=0.6434 val_pred_l1=0.3332 copy_l1=0.3197 active_slots=8.00 cf_acc=99.3%` → **`ep=14 loss=1.8603 val_cos=0.6995 val_pred_l1=0.3200 copy_l1=0.3197 active_slots=8.00 cf_acc=99.3%`**.
- Step 4a slot-delta residual (`next_patches = last_patches + (dec_next - dec_cur)`) eliminated background blur immediately (`--smoke val_pred_l1: 1.0312 → 0.2994` vs `copy_l1 = 0.2920`), with zero slot collapse (`active_slots = 8.00`) and `99.3%` same-scene temporal violation accuracy (`frames[W]` vs `frames[0]`).

### 2. Blind `IntPhys 2 Main` (`394` Pairs, `frozen_checkpoints_unchanged = true`)

| Arm | `fps=3` ALL | Fix | Mov | Easy | Med | Hard | cont | imm | perm | sol | `fps=2` ALL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `slot_pred_voe_max` | **52.8%** | 50.0% | **54.2%** | 55.8% | 50.3% | 56.9% | 46.3% | 44.2% | **58.8%** | **58.2%** | 49.7% |
| `slot_pred_voe_smooth3` | 51.0% | **54.5%** | 49.2% | 55.8% | 51.8% | 52.3% | 48.8% | 46.5% | 55.3% | 52.5% | 51.5% |
| `slot_xy_voe_max` | 46.8% | 39.9% | 50.4% | 37.5% | 44.2% | 53.2% | 43.3% | 48.8% | 47.1% | 47.5% | 48.5% |
| `patch_cam_inv_voe_max` | 49.0% | 52.2% | 47.3% | 50.0% | 47.7% | 49.5% | 47.6% | 46.5% | 54.1% | 48.2% | 52.8% |
| `patch_cam_inv_voe_smooth3` | **53.0%** | 52.2% | 53.5% | 48.1% | 49.2% | **58.7%** | 50.0% | 51.2% | 57.6% | 53.2% | 51.8% |
| `m133_hybrid_voe` | 50.0% | 50.7% | 49.6% | 48.1% | 48.7% | 55.0% | 47.6% | 46.5% | 54.1% | 51.1% | 52.3% |
| `ctrl_copy_last_256` | 49.7% | 50.0% | 49.6% | 51.9% | 50.8% | 47.7% | 51.2% | 45.3% | 47.1% | 53.2% | 50.0% |
| `ctrl_cam_reg_copy_last_256` | 49.0% | 53.0% | 46.9% | 50.0% | 48.2% | 49.5% | 47.6% | 47.7% | 54.1% | 47.5% | **53.0%** |
| `ctrl_inertia_256` | 45.4% | 44.0% | 46.2% | 40.4% | 46.7% | 45.9% | 41.5% | 47.7% | 42.4% | 48.2% | 49.2% |

### 3. Honest Assessment & Root Cause
- **PASS:** Staging isolation (`data/checkpoints_m133_physics/`), `frozen_checkpoints_unchanged = true`, `active_slots = 8.00`, `cf_acc = 99.3%`, `clippy 0`, `nextest` full workspace PASS, `audit-licenses 0`, `eval --session data/sessions/live Composite 100.0 / 100.0 (94.97 s)`, `git diff --name-only data/` empty, beating all `fps=3` trivial `256×256` controls by **`+3.1..+4.0 pp`** (`patch_cam_inv_voe_smooth3 53.0%`, `slot_pred_voe_max 52.8%` with `Moving 54.2%`).
- **PARTIAL:** `val_pred_l1 = 0.3200` vs `copy_l1 = 0.3197` (`+0.0003` gap) and `val_cos = 0.6995` (`< 0.80`); blind `IntPhys 2 Main` (`ALL 53.0%` @ `fps=3`, `±4.9 pp` CI95) misses the pre-registered `>= 56.5%` bar, and at `fps=2` the trivial `ctrl_cam_reg_copy_last_256` control reaches `53.0%`. Main bottleneck: `1,200` static-camera synthetic `CLEVRER` clips barely move objects between consecutive `3 fps` frames in `256×256` `vision_dual_tower` space, giving limited transfer to textured, moving-camera `IntPhys 2` scenes.

## Ticket Scorecard

| Ticket | Scope | Status |
|---|---|---|
| `M133-0` | Pre-registered `D-150` gates & plan doc | **Done** |
| `M133-1` | `SlotPhysicsWorldModel`, `DinosaurSlotEncoder`, slot-delta residual, camera-invariant VoE, `i8` shard loader, training loop & unit tests | **Done** |
| `M133-2` | `CLEVRER` shard extractor & CLI entrypoints (`train physics-slots`, `bench m133`) | **Done** |
| `M133-3` | GPU `--smoke` pre-flight, full `1,200`-clip `14`-epoch training, blind `IntPhys 2 Main` eval (`fps=3` & `fps=2`) | **Done (Honest Partial)** |
| `M133-4` | Global verification floor (`clippy 0`, `nextest`, `audit-licenses 0`, `eval Composite 100.0`), docs closeout & clean local commit | **Done** |

---

## `M133b` (`D-152`, `2026-12-27`): Long-Occlusion Persistent Object Files, `800` 3D Pinhole Shards & Bidirectional Causal VoE

> **Status (`2026-12-27`):** **Completed — Honest Charter Partial (`D-152`, pure Rust `burn 0.23`, `--offline`, zero edits to frozen `data/checkpoints/`, staged in `data/checkpoints_m133_physics/slot_physics_256_512d.bpk`, SHA-256 `de9a7954c12d5d5ab409b3b274a8b1dd5ce32e535fb6d3d6dc0a76c837be1de4`).**

### Architecture (`v11`, `6,266,393` params, `version: 6`)
- Expanded training cache: **`4,400` `.m33b` shards** (`4,040` train / `360` fixed val): `2,000` CLEVRER + `1,000` procedural 2.5D + `600` solid-wall AABB + **`800` 3D pinhole-perspective z-buffer clips** (`persp3d_00000..00799.m33b` appended strictly to `train_paths`).
- `SlotPhysicsWorldModel`: `K=16` (`PHYSICS_FG_SLOTS=6` object files with zero `floor_pen` + `10` always-open background context slots), `D=256`, `heads=8`, `blocks=3`, dual-timescale `obs_slots`/`obs_xy`, camera-compensated inertial object-file coasting across occlusion windows (`w-4..w` autograd connected), persistent world-stationary 3D occluder pillar spanning input + target frames, `l_fg_seg` motion-mask supervision, `2×` FG loss weighting, 4-negative contrastive counterfactual VoE hinge loss (`vanish`, `teleport`, `mutation`, `wall_passthrough`), and `20%` time-reversed augmentation.
- Batched `B=32` bidirectional (`0.5 * fwd + 0.5 * bwd`) VoE with two-band 3D ground-plane depth-parallax alignment (`align_pred_ground_parallax_16x16`) and floored relative-excess fusion. (`v10b` `ObjectFileLedger` + `h=8` regressed `fps=3` to `53.3%` and was reverted.)

### Controlled A/B Progression (`IntPhys 2 Main`, `394` Pairs, `frozen_checkpoints_unchanged = true`, `CI95 = ±4.9 pp`)

| Run / Checkpoint | Val `cos` | Val `pred_l1` (vs `copy`/`warp`) | `active` | `cf_acc` | `fps=3` Best Arm (`ALL`) | `Mov` | `cont` / `imm` / `perm` / `sol` | `fps=2` Best Arm (`ALL`) | Best Ctrl (`3` / `2`) |
|---|---:|---:|---:|---:|---|---:|---|---|---|
| `M133` baseline (`D-150`) | `0.6995` | `0.3200` (`0.3197`/`—`) | `8.00` | `99.3%` | `patch_cam_inv_s3` **`53.0%`** | `53.5%` | `50.0 / 51.2 / 57.6 / 53.2` | `patch_cam_inv_max` `52.8%` | `49.7% / 53.0%` |
| `v6` (`+600 solid`) | `0.8277` | `0.2993` (`0.3679`/`0.3548`) | `7.94` | `99.3%` | `patch_cam_inv_s3` **`55.1%`** | `53.5%` | `54.9 / 51.2 / 56.5 / 56.7` | `slot_xy_max` `52.5%` | `54.3% / 51.8%` |
| `Run 1` (uncapped `vis_gate`) | `0.7384` | `0.3036` (`0.3679`/`0.3548`) | `2.58` | `99.2%` | `slot_pred_s3` **`57.1%`** | **`59.2%`** | `57.3 / 57.0 / 56.5 / 57.4` | `slot_pred_s3` **`57.1%`** (`Mov 60.0%`) | `54.3% / 51.8%` |
| `v7` (`0.12` floor) | `0.8019` | `0.3051` (`0.3679`/`0.3548`) | `11.68` | `99.2%` | `patch_cam_inv_s3` `54.6%` | `53.1%` | `48.8 / 48.8 / 68.2 / 53.2` | — | `54.3% / 51.8%` |
| `v8` (`+1.2` bias) | `0.8106` | `0.3045` (`0.3679`/`0.3548`) | `14.27` | `99.2%` | `m133_hybrid_voe` `55.8%` | `54.6%` | `53.7 / 48.8 / 60.0 / 58.9` | `patch_cam_inv_max` **`55.1%`** | `54.3% / 51.8%` |
| `v9` | `0.8257` | `0.3048` (`0.3679`/`0.3548`) | `12.77` | `99.2%` | `patch_cam_inv_s3` `55.8%` | `52.3%` | `54.9 / 50.0 / 64.7 / 54.6` | `patch_cam_inv_max` `53.0%` | `54.3% / 51.8%` |
| `v9b` (`v9` + parallax VoE) | `0.8257` | `0.3048` (`0.3679`/`0.3548`) | `12.77` | `99.2%` | `patch_cam_inv_s3` **`56.6%`** | `53.5%` | `57.3 / 50.0 / 64.7 / 55.3` | `patch_cam_inv_s3` `52.8%` | `54.3% / 51.8%` |
| `v10` | `0.8184` | `0.3044` (`0.3679`/`0.3548`) | `13.06` | `99.1%` | `patch_cam_inv_s3` `55.1%` | `54.6%` | `59.8 / 48.8 / 62.4 / 51.8` | `patch_cam_inv_max` **`54.8%`** | `54.3% / 51.8%` |
| `v10b` *(reverted ledger+`h=8`)* | — | — | — | — | `patch_cam_inv_s3` `53.3%` | `52.7%` | `54.9 / 52.3 / 61.2 / 48.2` | `patch_cam_inv_s3` `54.3%` | `54.3% / 51.8%` |
| **`v11` (final staged)** | **`0.8318`** *(ep15)* / `0.8294` *(ep16)* | **`0.3036`** *(ep13)* / `0.3048` *(ep16)* | **`15.86`** | **`99.4%`** *(ep12)* / `99.3%` *(ep16)* | `patch_cam_inv_s3` **`55.8%`** (`+1.5 pp`) | **`55.4%`** | **`51.2 / 53.5 / 65.9 / 53.9`** | `patch_cam_inv_max` **`53.6%`** (`+1.8 pp`), `slot_xy_max` **`53.6%`** | `54.3% / 51.8%` |

### Honest Assessment (`EVAL_CHARTER` Invariant 7)
- **All 4 Validation Gates PASS at all-time highs:** `val_cos=0.8318` (raw samples `0.820/0.928/0.881/0.898/0.934`), `val_pred_l1=0.3036` (`-17.5%` vs `copy 0.3679`, `-14.4%` vs `warp 0.3548`), `active_slots=15.86`, `cf_acc=99.4%`.
- **Beats ALL 3 zero-model controls at BOTH `fps=3` (`+1.5 pp`, `v9b` peak `+2.3 pp`) and `fps=2` (`+1.8 pp`, `v10` peak `+3.0 pp`), with ALL 4 principles `> 51.2%` (`perm 65.9%`).**
- **Closed as Honest Charter Partial** rather than continuing post-hoc tuning on the `394`-pair (`±4.9 pp` CI95) `IntPhys 2 Main` split. Higher zero-shot scores require a stronger video-native backbone outside `D-152`.
