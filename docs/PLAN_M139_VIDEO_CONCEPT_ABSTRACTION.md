# `M139` (`D-164`): End-to-End Video Concept Abstraction, Dorsal-3D Scale-Up (`M136b`), Top-Down Physical VoE, Cross-Domain Video → Visual Program Transfer (`M129k`), and Redundant 2D Vision Sunset

> **Status (`2026-12-28`, `D-164` Step 0):** **In Progress** (gates pre-registered before training; `M138`/`D-163` reserved for [`docs/PLAN_M138_CONVERSATIONAL_SPEAK_ACTIONS.md`](PLAN_M138_CONVERSATIONAL_SPEAK_ACTIONS.md)).
>
> **Core Rule (Anti-Crutch & Anti-Leak, [`docs/EVAL_CHARTER.md`](EVAL_CHARTER.md) & [`.agents/rules/innate_vs_learned.md`](../.agents/rules/innate_vs_learned.md)):**
> 1. **Zero held-out eval tuning:** All Dorsal-3D, VoE, video-abstraction, and cross-domain visual synthesis iterations run strictly on permissive train + disjoint internal dev/val splits (`m139_voe_dev`, `CLEVRER-val` `09500..09999`, `Kubric-val`, `MuJoCo-val`, `m139_visual_synth_dev`). `data/eval/intphys2/Main/` and `data/eval/concept_arc/corpus/` are never inspected or tuned against.
> 2. **Zero hardcoded physics-law names or dictionaries:** No `"collision"`, `"gravity"`, `"occlusion"`, `"permanence"`, color/shape dictionaries, or 2D camera heuristics. All higher-level physical concepts are induced organically by `Stitch` MDL over innate kinematic/geometric primitives and `PersistentSlotState3D` tracks.

---

## 1. Innate vs. Learned Litmus Check

| Component | Innate Substrate | Learned Capability | Litmus Result |
|---|---|---|---|
| `M139-1` Dorsal-3D & Loop Closure | 3D pinhole projection (`K, SE(3)`), ordinal z-buffer `(d_s - d_c)/(d_s + d_c + eps)`, bounded `SE(3)` pose-graph interpolation | Inverse depth `1/Z`, confidence `sigma_t`, 6-DoF ego-motion + focal `f`, roll-invariant landmark descriptor, 3D slot binding & dynamics | **PASS** (zero 2D heuristics, zero external sensors) |
| `M139-2` `VideoTrajectoryProgramHost` | Finite differences (`Δpos`, `Δvel`), surface clearance `||x_i - x_j|| - (r_i + r_j)`, ray depth order, momentum residual, quantifier/filter/intervention combinators | Reusable L1/L2/L3 multi-object spatiotemporal laws (`ConceptProgram`s), causal chain schemas, organic EN/PT/ES/DE PMI lexical binding | **PASS** (zero hardcoded physics-law strings or dicts) |
| `M139-3` Cross-Domain Analogy (`M129k`) | `AbstractReasoner::invent_cross_domain_analogies` structure-mapping, OE dedup, output-mask witness `(M_rem, M_add)`, variable-dim composition | Cross-domain 3D→2D `RelationalAbstraction`s, L1/L2/L3 visual skills via 3-round Dream/Play, residual-state `JEPA-2` proposer | **PASS** (zero task/group hardcoding, `R-075` real-only OOD) |
| `M139-4` Top-Down Physical VoE | Single scalar blend `voe_3d_concept_err = voe_3d_pred_err + lambda_topdown * concept_invariant_violation` | Bottom-up 3D patch/slot prediction + Sleep-graduated video invariant residuals | **PASS** (single knob-free metric calibrated on `m139_voe_dev`) |

---

## 2. Architecture Flow

```mermaid
flowchart LR
  V["Permissive 3D Video (CLEVRER + Kubric MOVi-C..E + TartanAir + PointOdyssey + MuJoCo + Pinhole3D)"] --> STEM["Frozen VisionDualTowerEncoder (10.77M, SHA-256 locked)"]
  STEM --> D3["Dorsal3dPhysicsWorldModel (8.53M, M139-1): 1/Z Depth + 6-DoF Pose + SE(3) Cycle + 4-Step Rollout + K=16 3D Slots"]
  D3 --> LC["CameraPoseAccumulator + Visual Landmark Loop Closure (zero external sensor)"]
  D3 --> VT["VideoTrajectoryProgramHost (M139-2): Innate Kinematic Primitives -> Wake/Dream/Sleep Stitch L1/L2/L3"]
  VT --> TOP["Top-Down VoE (M139-4): voe_3d_concept_err -> CognitiveEngine epistemic trigger"]
  VT --> ANA["Cross-Domain Analogy (M139-3, M137): 3D Video Invariants -> 2D Visual Dream/Play + ConceptARC"]
```

---

## 3. Data Mix, Licence Tier & Split Hygiene

- **Train (`~45k–48k` clips, `>= 75%` photorealistic / multi-body 3D physics):**
  - `CLEVRER` (`CC BY 4.0`, `video_00000..09499` strictly disjoint from val) + optional `Depth-Anything-V2-Small` (`Apache-2.0`, `Synthetic-distillable`, disclosed in `ATTRIBUTION.json`; SSI loss only — never metric `log_l1`).
  - `Kubric MOVi-C / D / E` (`Apache-2.0`, Euclidean ray distance → pinhole planar `Z` conversion, Blender → OpenCV `c2w`).
  - `TartanAir` (`CC BY 4.0` via `lumpin/monst3r_tartanair` `Apache-2.0`) & `PointOdyssey` (`MIT`, `sample.tar.gz`).
  - Expanded `neuroaxis-mujoco` (`Apache-2.0`): `MultiBallCollision`, `PillarOcclusionPass`, `InclinedRampRoll`, `BlockStackSupport`, `OpenBoxContainment` (exact metric `Z` + `c2w`).
  - Procedural `pinhole3d` enclosed-room high-roll clips (`~12–15%`).
- **Disjoint Dev/Val Suites:**
  - `m139_voe_dev` (`400` pairs: `100` each of *permanence, immutability, continuity, solidity* across `Fixed`, `Moving`, `Roll30_45` from held-out `MuJoCo-val`, `Kubric-val`, `CLEVRER-val` `09500..09999`).
  - `m139_visual_synth_dev` (synthetic 2D compositional dev tasks for `M139-3` iteration without touching `data/eval/concept_arc/`).
- **Strictly Excluded:** `Depth-Anything-V2-Base/Large` (`CC-BY-NC-4.0`), `VGGT-1B` (`CC-BY-NC-4.0`).

---

## 4. Pre-Registered 4-Column Charter Gates (`D-164`)

| Ticket | Gate Criteria |
|---|---|
| **`M139-1`** (Dorsal-3D Dev) | `depth_spearman >= 0.82` (`>= 1.25× ramp` & `>= flat + 0.25`); `pose_rot_err_deg < 3.0°` & `trans_err < 0.06`; `monocular_revisit_acc >= 95.0%` (27-step); `occlusion_ordering_acc >= 94.0%`; `m139_voe_dev >= 80.0%` overall & `>= 75.0%` per principle; `roll_30_45_degradation_pp <= 2.0 pp`. |
| **`M139-2`** (Video Abstraction) | `wake_sleep_video_concepts >= 85.0%` (`predictive >= 82.0%`, `counterfactual >= 80.0%`); beats `flat_zero_sleep` & `subsymbolic_dorsal_only` by `>= +15.0 pp` at `<= 0.65×` nodes; `max_abstraction_level >= 3`; `noise == 0/20`; `ThoughtIR raw_id_leaks == 0`; `ToM_comp >= 85.0%`; `M67 == 0`; `CBOR v4 PASS`. |
| **`M139-3`** (Cross-Domain `M129k`) | `ConceptARC stratified-50-50`: `ws_jepa_full >= 45.0% / 50.0%` (`> flat`, `>= ws_no_jepa`, `Nodes <= flat`, `max_lvl >= 3`); `--no-bootstrap-accelerator`: `>= 26.0%` (`> flat`); `cross-group-12v4`: `>= 48.5% / 56.7%` (`> flat`, `>= ws_no_jepa`); `open-visual`: `>= 91.7%` (`> flat`, `dream_L2 >= 3`, `M67 == 0`). All 2× deterministic. |
| **`M139-4`** (Blind `IntPhys 2 Main`) | `m139_voe_dev >= 85.0%` first; then `voe_3d_concept_err`: `ALL >= 60.0%` @ `fps=3` (stretch `>= 62.0%`); beats `M133b` (`55.8%/53.6%`), `temporal_vision` (`52.0%/52.5%`), & `ctrl_6d_depth_warped_copy_last` at both FPS; `\|Fixed - Moving\| <= 4.0 pp`; `±30°` roll drop `<= 2.0 pp`; all 4 principles `>= 53.0%`. |
| **`M139-5`** (Live & Sunset) | Promote `dorsal_3d_physics_512d.bpk`, retire `temporal_vision_512d.{bpk,meta.json}` & `data/checkpoints_m133_physics/`; 5 frozen Ventral/Fovea/Imagination SHA-256s unchanged; all 10 CPU regression benches PASS; `clippy -D warnings == 0`; `nextest == 100%`; `audit-licenses == 0`; `eval --session data/sessions/live Composite 100.0/100.0`. |

---

## 5. References
`R-109`, `R-182`, `R-294`–`R-296`, `R-323`, `R-327`–`R-331`, `R-337`–`R-343`, `R-348`–`R-359`, `R-363`–`R-366`.

---

## 6. Current Checkpoint Scorecard (Rebased on `main @ b6b33c4`)

| Ticket | Status | Verified Result & File Pointer |
|---|---|---|
| **`M139-0`** | **PASS** | `40,362` clean train shards (`92.6%` photorealistic/multi-body 3D, Apache-2.0 `Depth-Anything-V2-Small` distilled on `CLEVRER`, `audit-licenses == 0`), `1,317` clean val shards, `400`-pair 20-frame `m139_voe_dev`. |
| **`M139-1`** | **Partial (5/6 Dev Geometry Gates PASS)** | `data/baselines/m139_1_pass4b_internal_val.json`: `monocular_revisit = 100.0% (55/55)`, `pose_rot = 0.637°`, `pose_trans = 0.0306`, `occlusion = 97.04%`, `roll_drop = 0.0 pp`, `depth_spearman = 0.8189` (`0.0011` shy of `0.82`). |
| **`M139-2`** | **PASS (ALL GATES)** | `data/baselines/m139_2_video_abstraction.json` (48 real Dorsal-3D val scenes + 80 eval scenes): `ws = 100.0%`, `pred = 97.5%`, `cf = 100.0%`, `+67.5 pp` vs `flat`, `+71.25 pp` vs `subsymbolic`, `node_ratio = 0.50×`, `max_lvl = 3`, `noise = 0`, `leaks = 0`, `ToM_comp = 90.9%`, `M67 = 0`, `CBOR = PASS`. |
| **`M139-3`** | **Partial (`open-visual` PASS)** | `open-visual`: **`93.8%` (`45/48`, `dream_L2 = 8`, `Nodes < flat`, `M67 = 0`, `CBOR = PASS`)**. `ConceptARC` deterministic plateau: `stratified-50-50 = 38.8%/42.1%` (target `45%/50%`), `cross-group-12v4 = 45.8%/54.2%` (target `48.5%/56.7%`), `--no-bootstrap-accelerator = 26.2%` vs `26.7%` flat. |
| **`M139-4`** | **Honest Partial (Baselines Preserved)** | Locked `lambda_topdown = 25.0` from `data/baselines/m139_4_voe_dev_lambda_sweep_400.json`: `m139_voe_dev (400 pairs) = 67.5%` (`+7.5 pp` vs bottom-up `60.0%`, `cont=78%`, `imm=78%`, `perm=62%`, `sol=52%`, `Fixed=74.3%`, `Moving=64.4%`, `Roll=63.6%`). Blind `IntPhys 2 Main fps=2` (`m139_4_intphys2_fps2.json`): **`ALL = 53.3% ± 4.9`** (`Fixed=54.5%`, `Moving=52.7%`, `\|F-M\|=1.8 pp`, `cont=57.3%`, `imm=58.1%`, `perm=55.3%`, `sol=46.8%`, beats `ctrl=50.0%`, `temporal_vision=52.5%`, M136 `50.8%`). Blind `IntPhys 2 Main fps=3` (`m139_4_intphys2_fps3.json`): `ALL = 50.3% ± 4.9` (`Fixed=50.0%`, `Moving=50.4%`, `perm=56.5%`, `sol=48.9%`, `imm=48.8%`, `cont=47.6%`, vs `ctrl=51.3%`) — short of `>= 60.0%` & `M133b` (`55.8%`). |
| **`M139-5`** | **Deferred** | `temporal_vision_512d.bpk`, `slot_physics_256_512d.bpk`, and all 5 frozen Ventral/Fovea/Imagination `.bpk` files remain **untouched** until `M139-4` clears blind `IntPhys 2 Main`. Staged checkpoint: `data/checkpoints_m139_dorsal3d/dorsal_3d_physics_512d.bpk` (`ATTRIBUTION.json` committed). |
