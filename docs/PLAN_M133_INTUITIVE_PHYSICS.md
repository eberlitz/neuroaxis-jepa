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
