# `M136`: Two-Stream Modular Dorsal-3D Vision — Hybrid Monocular Inverse Depth (`1/Z`), Learned 6-DoF Ego-Motion & 3D `(x, y, z)` Object-File Physics (Zero Hand-Coded Camera Heuristics)

> **Status (`2026-12-28`, `D-162` implementing `D-157`):** **Completed — Honest Charter Partial** (`M136-0..4` landed, all 2D crutches purged, live `MonocularPoseTracker` wired into `--cam`; `IntPhys 2 Main` single-shot blind `49.0%`/`46.7%` did not clear `60.0%` or beat `M133b` `55.8%`/`temporal_vision` `52.0%`, so both baselines remain preserved).
>
> **Core Rule (Anti-Crutch & Anti-Hill-Climbing, [`docs/EVAL_CHARTER.md`](EVAL_CHARTER.md)):**
> 1. **Purge all 2D camera/VoE crutches:** Delete `estimate_grid_shift_16x16`, `estimate_subpatch_camera_motion_16x16`, `align_pred_ground_parallax_16x16`, border slot multipliers, manual `w_slot`/`w_patch` camera-speed switches, and multi-arm post-hoc VoE selection from [`crates/neuroaxis-workspace/src/physics_slots.rs`](../crates/neuroaxis-workspace/src/physics_slots.rs).
> 2. **Strict val-only tuning & single-shot blind eval:** Tune architecture, hybrid depth/pose loss weights, and 3D slot dynamics **strictly** on internal permissive 3D validation splits; evaluate blind `IntPhys 2 Main` **once** at the end with **one** pre-registered, knob-free 3D prediction-error score (`voe_3d_pred_err`) judged against a learned-6D-depth-warped `copy_last` zero-dynamics control.

---

## 1. Motivation, `M133b` Root Cause & Why Two-Stream Beats a `5→1` Monolith (`D-157`)

In `M133b` (`D-152`, `887b181`), `SlotPhysicsWorldModel` (`6.27M` params over `256×256` `16×16` patches) reached `55.8%` overall on blind `IntPhys 2 Main` (`v9b 56.6%`, `62.7%` on `camera:Fixed`, `64.7%–65.9%` on permanence — already within ~1–2 pp of Meta FAIR's `1.2B`-param 2D `V-JEPA 2` at `57.5%`). That proved compact object-centric slot prediction learns real physical permanence — **but** moving cameras exposed three structural limits:
1. **Flat 2D sheet warping:** Pre-warping frames with a hand-written 2D `(dr, dc, zoom)` estimator breaks under 3D perspective parallax, camera roll, and multi-depth clutter.
2. **2D-only object files:** `PersistentSlotState` tracks 2D `(xy, vel_xy)` with no depth `z` or `vel_z`, so it cannot natively distinguish *"passes in front of pillar (stays visible)"* from *"passes behind pillar (occluded → coast)"* or *"vanishes in unobstructed foreground air (Permanence VoE)."*
3. **Researcher hill-climbing risk:** Patching 2D limits with hand-tuned post-processing heuristics (top/bottom row bands, border cutoffs, camera-speed fusion weights) neither generalizes to arbitrary real-world video nor reflects learned intelligence.

### Why Biological Two-Stream Modularity (`~19.2M` Total) Replaces `D-155`'s `35M` `5→1` Monolith (`R-352`, `R-355`)

Primate visual cortex splits early V1/V2 features into two specialized pathways (`R-355` Goodale & Milner 1992) because their geometric objectives conflict (`R-352` Punzo et al. 2026):
- **Ventral ("What") + Active Fovea Stay 100% Frozen & Intact:**
  - `vision_dual_tower_512d.bpk` (`10.77M`, `41.1 MiB`) optimizes semantic/category invariance (`COCO`, `SugarCrepe`, `512d` `Core v3` hub) and conditions **`93.5 MiB` of working `M66`/`M92`/`M94`/`M113` `ImaginationRenderer` checkpoints** (`imagination_arm_b_512d.bpk`, `imagination_arm_c_ref_512d.bpk`, `imagination_motion_lora_512d.bpk`). Keeping it frozen avoids semantic-vs-geometric gradient tug-of-war (`M73`/`M75`/`M121`/`M122`) and causes **zero collateral decoder breakage**. *(Legacy `vision_encoder_512d.bpk` was already retired on disk in `M123`.)*
  - `vision_bind_512d.bpk` (`~1.1M`, `4.4 MiB`) preserves `37`-token (`15.6×` token reduction) sparse `384×384` foveal saccades (`APT 100%`, `dyn_fresh 100%`, `static_retain 100%`, `count 99.6%`) without forcing static images through a heavy `35M` video-tubelet ViT.
- **Dorsal-Only `3 → 1` Consolidation (`dorsal_3d_physics_512d.bpk`, `~8.4M` params, `~33.6 MiB` FP32 / `~16.8 MiB` BF16):**
  - Consolidates **only** the three overlapping Dorsal temporal/geometry components:
    1. Upgrades staged 2D `slot_physics_256_512d.bpk` (`6.27M`, `23.9 MiB`) in place into **`DepthHead` + `Pose6DHead` + `SlotPhysicsWorldModel` v3 (`~8.4M` combined)**,
    2. Feeds monocular `Pose6DHead` `Δpose_t` directly into `MeRoPE` `PoseQueriedCanvas` ([`camera.rs`](../crates/neuroaxis-workspace/src/camera.rs), eliminating its external pose-sensor requirement on live `--cam`), and
    3. Retires the redundant coarse `8×8` 2D `temporal_vision_512d.bpk` (`2.86M`, `-10.9 MiB` from `data/checkpoints/`) once `M136-3` beats it.

```mermaid
flowchart LR
  RGB["Monocular RGB Video / Live --cam (256x256)"] --> STEM["Frozen VisionDualTowerEncoder (10.77M): ConvNeXtPico Multi-Scale Pyramid (s1/s2/s3) + IJepaSpatial 16x16x320"]
  STEM --> VENT["Ventral Stream (Untouched): 512d Core v3 Hub + VisionBind 37-tok Fovea + 93.5 MiB ImaginationRenderer"]
  STEM --> DEPTH["Dorsal DepthHead (+~1.1M, Lite-Mono): Inv-Depth d_t = 1/Z_t, Confidence sigma_t + Temporal Scale-Shift Align"]
  STEM --> POSE["Dorsal Pose6DHead (+~0.8M): 6-DoF Rigid Ego-Motion (vx,vy,vz,pitch,yaw,roll) + Focal Scale f"]
  POSE --> CANVAS["PoseQueriedCanvas (camera.rs): Zero-External-Sensor Monocular 3D MeRoPE Revisit"]
  DEPTH --> WARP["Differentiable 3D Pinhole Reprojection & Hybrid GT + Self-Supervised Monodepth2/SC-SfM Loss"]
  POSE --> WARP
  STEM --> SLOTS["SlotPhysicsWorldModel v3 (~6.5M, K=16): PersistentSlotState3D (xyz, vel_xyz, r) + Z-Buffer Occlusion Coasting"]
  DEPTH --> SLOTS
  POSE --> SLOTS
  SLOTS --> VOE["Single Knob-Free voe_3d_pred_err (0.5*fwd + 0.5*bwd) vs 6D-Depth-Warped copy_last -> CognitiveEngine"]
```

Published compact 3D vision results (*Lite-Mono* `3.1M` params `R-357`, *Monodepth2* `~14M` `R-356`, *SAVi++* `R-358`, *CUT3R* `R-349`) confirm our compact Two-Stream budget (`~19.2M` total Vision + 3D Dorsal Physics, `< 77 MiB` FP32 / `< 39 MiB` BF16) has ample capacity to learn crisp inverse depth, 6-DoF ego-motion, and 3D object permanence without touching `Core v3` or Ventral weights.

---

## 2. Modular Dorsal-3D Architecture (`~8.4M` Dorsal / `~19.2M` Total Vision + Physics)

Upgrade `LivePhysicsWorldState` (`M135`, [`visual_mind.rs`](../crates/neuroaxis-workspace/src/visual_mind.rs)) and [`physics_slots.rs`](../crates/neuroaxis-workspace/src/physics_slots.rs) in place (Invariant 6 — zero legacy 2D fallback flags):

1. **Multi-Scale Read-Only Stem Tap & Monocular Inverse-Depth Head (`DepthHead`, `+~1.1M` params, `R-351`, `R-353`, `R-357`):**
   - Exposes a read-only multi-scale forward tap on frozen `VisionDualTowerEncoder` (`0` `.bpk` mutation, saving ~70% of vision backprop FLOPs): high-resolution early `ConvNeXtPicoTower` pyramid maps (`s1`/`s2`/`s3` preserving sharp sub-patch edges for `1–3 px` far-field parallax) fused with `IJepaSpatialTower` `16×16×320` tokens via a lightweight *Lite-Mono*-style dilated local-global neck (`R-357`).
   - Predicts positive inverse depth `d_t(r, c) = 1 / Z_t(r, c)` (`softplus`) and aleatoric confidence `sigma_t(r, c)` per spatial cell, plus a compact recurrent 3D scene state (`R-349` `CUT3R`) and least-squares low-motion background scale-shift stabilization (`R-353`) so per-frame depth scale never jitters into false VoE spikes.
2. **Learned 6-DoF Camera Ego-Motion Head (`Pose6DHead`, `+~0.8M` params, `R-109`, `R-356`, `R-359`):**
   - Reads consecutive multi-scale spatial maps `(F_{t-1}, F_t)` and predicts 6-DoF rigid camera motion `(vx, vy, vz, pitch, yaw, roll)` + self-calibrated focal scale `f`, streaming `Δpose_t` directly into `PoseQueriedCanvas` (`camera.rs`).
   - Differentiable 3D pinhole reprojection warps `F_{t-1} -> t` (and high-res pyramid/RGB maps during training) using `(d_t, Pose_{t-1->t}, f)`.
   - **Hybrid 3D Training Signal (Solving Both Untextured Walls & Unlabeled Real Video):**
     - *Permissive GT / Distilled Geometry Loss (where shard GT or optional `Apache-2.0` `Depth-Anything-V2-Small` teacher depth is present, `R-351`, `R-353`):* scale-and-shift-invariant inverse-depth + multi-scale spatial gradient loss + 6-DoF `SE(3)` pose loss — preventing depth collapse on untextured `IntPhys 2`/`CLEVRER` walls/floors and moving-object scale corruption (`R-359`).
     - *Self-Supervised Monocular Reprojection Loss (all video clips & live unlabeled `--cam`, `R-356`, `R-359`):* minimum-across-neighbors reprojection L1+cosine error + edge-aware depth smoothness + stationary-pixel auto-masking (*Monodepth2* `R-356`) + inter-frame projected depth geometry consistency mask (*SC-SfMLearner* `R-359`) so independently moving foreground objects are excluded from ego-motion and unlabeled cameras self-calibrate `f` online.
3. **3D Persistent Object Files (`PersistentSlotState3D` in `SlotPhysicsWorldModel` v3, `~6.5M` params, `R-338`–`R-340`, `R-358`):**
   - Upgrade all `K=16` slots from 2D `(xy, vel_xy)` to 3D `(xyz, vel_xyz, radius)` where observed `z` is mask- and `sigma_t`-pooled from `Z_t = 1 / d_t`.
   - **Scale-free geometry-driven occlusion & solidity:**
     - *Behind-occluder coasting:* When a slot's predicted 3D depth lies behind observed foreground surface depth at its projected `(x, y)` (`z_slot > Z_t(x, y) + margin` — monotonic ordinal check, invariant to positive affine depth scale `R-353`), visibility closes naturally and the slot coasts inertially in 3D camera-compensated coordinates, re-emerging with proper `1/Z` perspective foreshortening.
     - *Permanence vs. Solidity VoE:* Vanishing in unobstructed foreground space (`z_slot <= Z_t(x, y)`) triggers a clean Permanence residual; passing through a co-depth solid obstacle (`|z_slot - Z_obs| < radius`) triggers a Solidity residual; contrastive 3D counterfactual margin loss trains crisp separation on synthetic vanish/teleport/wall-passthrough negatives (`0` `IntPhys 2` access).
4. **Single Pre-Registered Knob-Free VoE Metric (`voe_3d_pred_err`):**
   - Score videos with **one** pre-registered metric: `sigma_t`-confidence-weighted patch L1 + 3D-slot prediction residual inside the valid 3D pinhole frustum (`0.5 * fwd + 0.5 * bwd`), compared directly against a **learned-6D-depth-warped `copy_last`** zero-dynamics control.
   - Permanently delete `estimate_grid_shift_16x16`, `estimate_subpatch_camera_motion_16x16`, `align_pred_ground_parallax_16x16`, border slot multipliers, manual `w_slot`/`w_patch` speed switches, and multi-arm VoE menus.
   - *(Optional Invariant 5 Plug-In Preserved:* External permissive sensors such as `MIT` `V-JEPA 2.1` or `Apache-2.0` `Depth-Anything-V2-Small` remain compatible via `swap-encoder`, never replacing the compact native pure-Rust `Burn` default.)*

---

## 3. Fast Learning & Permissive 6-DoF Data Pipeline (`5×–10×` Speedup on Local Strix Halo)

1. **Pure-Rust `cargo xtask build-vision3d-shards` (`50k–100k` clips, `M36D` binary format, `audit-licenses == 0`):**
   - **`Kubric MOVi-C..E`** (`Apache-2.0`, `R-354` — photorealistic rigid bodies + full 6-DoF moving cameras + exact depth/pose/masks),
   - **`TartanAir`** (`CC BY 4.0`, `R-354` — indoor/outdoor 6-DoF trajectories with camera roll, pitch, and multi-layer depth clutter),
   - **`PointOdyssey`** (`MIT`, `R-354` — long-horizon 3D occlusion & ego-motion) + **`CLEVRER`** (`CC BY 4.0`, already on disk; optional `Apache-2.0` `Depth-Anything-V2-Small` pseudo-depth disclosed as `Synthetic-distillable` in `ATTRIBUTION.json` per `D-066`),
   - **Self-rendered `neuroaxis-mujoco` + procedural 3D pinhole z-buffer rigid-body clips** (exact metric `Z` + 6-DoF extrinsics, long occlusions, solid-wall rebounds).
   - *Strict Licence & Leak Guardrails:* `CC-BY-NC-4.0` `Depth-Anything-V2-Base/Large` and `VGGT-1B` are **strictly excluded**; `0` overlap with `data/eval/intphys2/`, `COCO val2017` (dHash-checked), or `SugarCrepe`.
2. **`M83` Learning-Progress / High-Parallax Shard Filtering (`3×–4×` fewer epochs):**
   - Drop static/low-information cruising windows during shard packing; oversample clips with strong multi-plane depth parallax, camera roll/pitch, behind-pillar occlusions, and non-linear collisions.
3. **GPU Throughput Hygiene (`scripts/run_rocm_job.sh`):**
   - Train in **`BF16`** (`ROCm/HIP` WMMA matrix cores, FP32 master weights) instead of Vulkan FP32 (`~2×` speedup).
   - Raise **`batch_size` from `8` → `32..64`** with `NorMuon` optimizer (`~3×–4×` better GPU occupancy).
   - Pre-pack `M36D` binary shards (`0` `ffmpeg` decode during training) and keep `VisionDualTowerEncoder` 100% frozen (`~1.5–3 GPU-h` local Strix Halo; optional Colab `A100` burst only if scaling past `100k` clips).

---

## 4. Ticket Breakdown & Pre-Registered 4-Column Charter Gates (`M136-0` .. `M136-4`)

Every ticket is independently verifiable under [`docs/EVAL_CHARTER.md`](EVAL_CHARTER.md); frozen `data/checkpoints/` remain **100% untouched** during `M136-0..3`.

| Ticket | Scope & Engineering Details | Pre-Registered 4-Column Charter Gate | Compute / Hardware |
|---|---|---|---|
| **`M136-0`** | **Step-0 Baseline Freeze & Literature Lock:** Freeze `data/baselines/m136_step0_dorsal3d.json` (`M133b` `IntPhys 2` `55.8%`/`53.6%`, `temporal_vision` `m91` `52.0%`/`52.5%`, `M64` `--cam` pose revisit, `COCO`/`SugarCrepe`/`vision-bind`/`Orbia`, frozen `.bpk` SHA-256s). Confirm verified citations `R-348`–`R-359` (including counterpoints `R-352`, `R-353`, `R-359`) and pre-registered gates in `docs/JOURNAL.md` (`D-157`) before any training run. | Frozen baseline JSON recorded; `0` `.bpk` writes; all gates locked before training. | CPU (`< 5 min`) |
| **`M136-1`** | **Permissive 6-DoF Shard Builder & `neuroaxis-mujoco` RGB-D+Pose Export:** Extend `crates/neuroaxis-mujoco/src/sim.rs` to export exact metric `Z` + 6-DoF camera extrinsics alongside RGB; implement pure-Rust `cargo xtask build-vision3d-shards` (`Kubric/MOVi`, `TartanAir`, `PointOdyssey`, `CLEVRER`, `MuJoCo`/3D pinhole) with `M83` high-parallax/occlusion filtering and `COCO val2017` dHash + `IntPhys 2` zero-overlap checks. | Deterministic `M36D` shard round-trip unit tests PASS; `audit-licenses == 0`; `eval_overlap == 0`; parallax filter drops static cruising windows cleanly. | CPU + disk (`~15–25 GB` shard cache) |
| **`M136-2`** | **`DepthHead` + `Pose6DHead` + `SlotPhysicsWorldModel` v3 & 2D Heuristic Purge:** Add read-only multi-scale pyramid tap on `VisionDualTowerEncoder` (`0` weight change); implement `DepthHead` (`1/Z`, `sigma_t`, background scale-shift align), `Pose6DHead` (6-DoF + `f`, wired into `PoseQueriedCanvas` in `camera.rs`), 3D pinhole reprojection, hybrid GT + `Monodepth2`/`SC-SfMLearner` loss, `PersistentSlotState3D` `(xyz, vel_xyz, r)` z-buffer coasting, and single `voe_3d_pred_err`; **delete** `estimate_grid_shift_16x16`, `estimate_subpatch_camera_motion_16x16`, `align_pred_ground_parallax_16x16`, border multipliers, and speed switches. | Zero 2D camera/VoE heuristics remain in `physics_slots.rs`; unit tests PASS including **`45°` camera-roll invariance** (where 2D top/bottom row-band tilt fails), exact 3D pinhole identity warp, and behind-occluder z-buffer coasting (`0` panics/`unwrap`). | CPU + local GPU unit tests |
| **`M136-3`** | **Val-Only `BF16` Training & Single-Shot Blind `IntPhys 2` Eval:** Train `dorsal_3d_physics_512d.bpk` (`~8.4M` params, staged under `data/checkpoints_m136_dorsal3d/`) via `scripts/run_rocm_job.sh` (`BF16`, `B=32..64`, `NorMuon`, pre-flight `.meta.json` + 1-chunk VRAM/speed check). **Stop all tuning on internal permissive val splits**, then run blind `IntPhys 2 Main` **once** with `voe_3d_pred_err`. | **1. Internal Val Gates (ALL tuning stops here):** Held-out `MOVi-E`/`TartanAir`/`MuJoCo` depth Spearman `>= 0.75` (`>= +25%` over flat & 2D vertical-ramp baselines), 6-DoF pose err `< 5°` / `< 0.08`, zero-sensor monocular `PoseQueriedCanvas` revisit `>= 95%`, front-vs-behind occlusion ordering `>= 90%`, counterfactual VoE `>= 95%`, `±30°`/`45°` camera-roll degradation `<= 2.0 pp`.<br>**2. Single-Shot Blind External Gate (run ONCE):** `IntPhys 2 Main` (`394` pairs, `fps=3` & `fps=2`, single `voe_3d_pred_err` arm): **`ALL >= 60.0%`** at `fps=3` (stretch `>= 62.0%`, beating Meta's `1.2B` 2D `V-JEPA 2` `57.5%`), strictly beats `M133b` (`55.8%`/`53.6%`), `temporal_vision` (`52.0%`/`52.5%`), and 6D-depth-warped `copy_last` at **both** `fps=3` & `fps=2`, shrinks **`\|Fixed - Moving\| <= 4.0 pp`**, and holds `<= 2.0 pp` degradation under `±30°` camera roll. | Local Strix Halo `ROCm BF16` (`~1.5–3 GPU-h`) or Colab `A100` |
| **`M136-4`** | **Live `CognitiveEngine` Swap, Redundant 2D `temporal_vision` Sunset & Global Floor:** Load `dorsal_3d_physics_512d.bpk` into `LivePhysicsWorldState` (`visual_mind.rs` / `engine.rs` / `daemon.rs`, `O(1)` `Arc` `EngineEvalSnapshot` rollback) and live monocular `--cam` (`PoseQueriedCanvas`). Once `M136-3` beats `temporal_vision_512d.bpk`, promote `dorsal_3d_physics_512d.bpk` to `data/checkpoints/`, retire redundant 2D `temporal_vision_512d.bpk` (`-10.9 MiB`) and staged 2D `slot_physics_256_512d.bpk` (`-23.9 MiB`), and keep `vision_dual_tower_512d.bpk`, `vision_bind_512d.bpk`, and all `93.5 MiB` `ImaginationRenderer` `.bpk`s **100% untouched**. | Live `m136_*` engine tests PASS (zero-sensor `--cam` 3D revisit, 3D occlusion coasting vs foreground-vanish VoE `think_steps` trigger, exact `EngineEvalSnapshot` rollback, `M67 == 0`, zero private `AffectModule` reads); `COCO`/`SugarCrepe`/`vision-bind`/`ImaginationRenderer` `0.00` regression; `clippy -D warnings 0`; `nextest --workspace 100%` (incl. 4 invariants); `audit-licenses 0`; `eval --session data/sessions/live Composite 100.0 / 100.0`. | CPU + local GPU verify |

---

## 5. Relationship to Sibling Roadmap Tracks & Literature

- **Zero Conflict with `M126` (`136.5M` Serial Realizer), `M134` (Brain-Code Eye), or `M66`/`M92`/`M94` (Imagination):** `M136` touches strictly the **Dorsal 3D geometry & physics stream** (`physics_slots.rs`, `camera.rs`, `visual_mind.rs`, plus a read-only pyramid tap in `vision_dual_tower.rs`), leaving Ventral `512d` semantics, `VisionBind` active foveation, and `93.5 MiB` of Imagination decoders intact while retiring redundant 2D `temporal_vision_512d.bpk` (`-10.9 MiB`) alongside `M134-4`'s `-522.8 MiB` legacy vocoder sunset before `M76c` starter-pack export.
- **Complementary to `M129j` (`D-156`, Pure-CPU Visual Micro-Kernel):** `M129j` handles discrete symbolic/compositional grid program synthesis (`LiveVisualConceptReasoner`) on CPU, while `M136` upgrades continuous 3D spatiotemporal perception, ego-motion, and physical permanence (`LivePhysicsWorldState`).
- **Verified Literature Anchor:** `R-109` (`MeRoPE`), `R-182` (`IntPhys 2`), `R-338`–`R-340` (`PLATO`/`SlotFormer`/`DINOSAUR`), `R-348`–`R-350` (`VGGT`/`CUT3R`/`StreamVGGT`), `R-351` (`Depth Anything V2-Small` `Apache-2.0`), `R-352` (`[counterpoint]` Punzo et al. semantic vs geometric layer divergence), `R-353` (`[counterpoint]` MiDaS/Eigen scale-shift ambiguity), `R-354` (`Kubric`/`TartanAir`/`PointOdyssey`), `R-355` (Goodale & Milner Two-Streams Ventral/Dorsal split), `R-356` (*Monodepth2* min-reprojection & auto-masking), `R-357` (*Lite-Mono* compact CNN-Transformer depth), `R-358` (*SAVi++* depth-guided object slots), `R-359` (`[counterpoint]` Bian et al. *SC-SfMLearner* moving-object & inter-frame scale degeneracy).

---

## 6. Measured Closeout Scorecard (`2026-12-28`, `D-162` — Honest Charter Partial)

| Metric | Pre-Registered Gate | Measured Result | Verdict |
|---|---|---|---|
| Internal Val `depth_spearman` (`n=150`) | `>= 0.75` & `>= 1.25× ramp` | **`0.795`** (`flat=0.000`, `ramp=0.653`, `+21.7%`) | Partial |
| Internal Val `pose_rot_err_deg` / `trans_err` | `< 5.0°` / `< 0.08` | **`1.17°` / `0.055`** | **PASS** |
| Internal Val `occlusion_ordering_acc` | `>= 90.0%` | **`90.3%`** | **PASS** |
| Internal Val `monocular_revisit_acc` (27-step) | `>= 95.0%` | `37.1%` (`13/35`, open-loop `0.50m` bucket) | Partial |
| Internal Val `counterfactual_voe_acc` | `>= 95.0%` | `82.0%` (`clevrer 11/16`, `movi_c 15/19`, `movi_e 16/19`, `pinhole3d 81/96`) | Partial |
| Internal Val `roll_30_45_degradation_pp` | `<= 2.0 pp` | `4.50 pp` (`31/40`; Run 4 `0.00 pp`) | Partial |
| **Blind `IntPhys 2 Main` `fps=3` (`394` pairs, single-shot)** | `>= 60.0%`, beats `M133b`/`temp_vis`/`ctrl` | `49.0% ± 4.9` (`Fixed 42.5%`, `Moving 52.3%`, `immutability 60.5%` [`+8.2 pp` vs `ctrl 51.3%`], `perm 47.1%`, `cont 46.3%`, `sol 44.7%`) | Partial |
| **Blind `IntPhys 2 Main` `fps=3` `±30°` roll drop** | `<= 2.0 pp` | **`0.0 pp`** (`49.0% → 51.0% ± 4.9`) | **PASS** |
| **Blind `IntPhys 2 Main` `fps=2` (`394` pairs, single-shot)** | beats `M133b`/`temp_vis`/`ctrl` | `46.7% ± 4.9` (`ctrl 48.0% ± 4.9`) | Partial |
| Frozen Ventral/Fovea/Imagination `.bpk` SHA-256 | unchanged (`0.00` regression) | **7/7 bit-for-bit match** (`temporal_vision` & `slot_physics` preserved) | **PASS** |

**`M136b` / `M139` Update (`2026-12-29`, `D-167` / `D-170`, [`PLAN_M139_VIDEO_CONCEPT_ABSTRACTION.md`](PLAN_M139_VIDEO_CONCEPT_ABSTRACTION.md)):** Multi-epoch Colab A100 BF16 training (`40,362` clips, `92.6%` photorealistic/multi-body 3D) with self-supervised 3D slot discovery (`--slot-discovery`, permanently curing Slot Attention collapse) and `k = 1..3` presence-normalized slot rollout (`Pass 12 Ep 2`, staged `data/checkpoints_m139_dorsal3d/dorsal_3d_physics_512d.bpk`, SHA-256 `61438ec2...`) **passed every `M139-1` internal/dev gate**: `depth_spearman = 0.8732`, `pose = 0.327° / 0.0203`, **`monocular_revisit = 100.0% (133/133)`**, `occlusion = 98.52%`, `cf = 93.0%`, **`roll_drop = 0.0 pp (38/40)`**, and **`m139_voe_dev = 85.8%`** (`lam = 0.15`, all 4 principles `>= 75%`, `+25.0 pp` / `+45.5 pp Moving` vs collapsed slots). Single-shot blind `IntPhys 2 Main` (`394` pairs) reached `51.8%` @ `fps=3` (`|Fix - Mov| = 1.6 pp`, `solidity = 57.4%`, beats `ctrl = 49.7%`) and `49.5%` / `51.5%` (BU) @ `fps=2`, remaining short of `60.0%` & `M133b` (`55.8%`). Accordingly, `temporal_vision_512d.bpk` and `slot_physics_256_512d.bpk` remain **untouched**, and blind UE5 clutter transfer (`R-216` `NullSink` background slot + spatial patch demeaning + stronger Ventral/I-JEPA backbone) is routed cleanly to **`M142-2`**.
