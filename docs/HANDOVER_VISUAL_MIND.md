# Handover: Unified Non-LLM Visual Mind (`M133b` → `M129i` → `M135`) — **COMPLETE**

> **Updated:** `2026-12-27` — **All 3 milestones completed and cleanly committed locally on `main` (cleanly isolated per-milestone commits):**
> - **Milestone 1 (`M133b`, `D-152`):** `887b181` — *Completed — Honest Charter Partial* (`val_cos=0.8318`, `val_pred_l1=0.3036`, `cf_acc=99.4%`, `IntPhys 2 Main` `fps=3` `55.8%` [`v9b 56.6%`] / `fps=2` `53.6%`, beating all 3 controls; SHA-256 `de9a7954c12d5d5ab409b3b274a8b1dd5ce32e535fb6d3d6dc0a76c837be1de4`).
> - **Milestone 2 (`M129i`, `D-153`):** `0c146e0` — *Completed — Honest Charter Partial* (`9.5×–14.4×` deterministic CPU speedup, `21`-atom `g.bg`-invariant micro-kernel, `open-visual 91.7% > 87.5% flat [370.4 ms, dream_L1=10, dream_L2=7]`, `ConceptARC cross-group-12v4 48.3%/56.7% > 47.5% flat`, `stratified-50-50 38.8%/42.5% > 38.3%/40.8% flat`, `--no-bootstrap-accelerator 22.9% [3.95× vs D-149]`, `8/8` regression benches PASS, `765/765` tests PASS).
> - **Milestone 3 (`M135`, `D-154`):** `70b9209` — *Completed — All Gates PASS* (`visual_mind.rs` wired lazily into `CognitiveEngine` & `NeuroaxisDaemon::start`, `m135_*` live tests PASS with `wake_admitted=1, dream_L1=10, dream_L2=7, max_lvl=3, m67=0`, `voe_imp=0.0098 vs 0.0025`, `coasting=3..5`, `think_steps 1→4`, `767/767` tests PASS, `clippy 0`, `audit-licenses 0`, `Composite 100.0/100.0`).
> - **Numbering Note:** Concurrent doc edits in the working tree allocate **`D-151`** and **`M134`** to the Brain-Like Code Perception & Legacy Vocoder Sunset track and were preserved untouched and unstaged.

---

## 0. Architectural Freedom: Zero Retrocompatibility (Pre-Release)

Nothing is released yet. **Take bold, clean architectural decisions** rather than preserving retrocompatibility with unreleased code or staged weights:
- Do **not** keep legacy shims, deprecated flags, sequential fallback wrappers, or `.bpk` tensor-layout lock-in on the staged `data/checkpoints_m133_physics/slot_physics_256_512d.bpk` (retraining from scratch on cached `.m33b` shards takes only ~10 min).
- Prefer one clean, well-directed design across `SlotPhysicsWorldModel`, `VisualMicroOp`, the joint Wake/Sleep/Dream visual synthesizer, and `CognitiveEngine` integration.
- **Still preserve untouched:** frozen core `data/checkpoints/` (`512d` `.bpk`), `data/baselines/`, `data/sessions/live/`, `data/eval/`, and the concurrent `M134`/`D-151` Brain-Code doc edits.

---

## 1. Current Repo & Working Tree State (`main` @ `9ff1b63`)

- **Modified code files (uncommitted `M133b` v6 work, clean clippy + tests):**
  - `crates/neuroaxis-workspace/src/physics_slots.rs` — Full `M133b` v6 `SlotPhysicsWorldModel` (`K=16, D=256, heads=8, FF=512`, `PhysicsStaticGrids`, 2-layer cross-attn `DinosaurSlotEncoder`, domain-invariant convex `slot_app` dictionary readout, separable `5×5` advection + bounded `±0.08` `fine_head`, `--resume` warm-start, parallel cam precompute, `sync_channel(1)` prefetch). Confirmed Step-548 VoE regressions (`0.35 * l1(pred_rec, obs_rec)` blend, `mad_z`, `[-3..=3]` / `0.004` shift clamp) reverted back to clean pure-L1 `h in {1, 2, 4}`, `[-4..=4]` / `0.0015` shift search, `0.0..=15.0` analytical overlap mask, and `normalize_temporal`.
  - `crates/neuroaxis-workspace/src/vision_dual_tower.rs` — Added `encode_chw_hw_batch_spatial_tensor` returning GPU `Tensor<3>` `[B, 256, 320]`.
  - `crates/neuroaxis-cli/src/bench.rs` — Added `--solid-clips`, `--resume`, `generate_procedural_25d_solid_clip`, parallel 8-thread `ffmpeg` decode, and isolated `M33E` `bf16` eval feature cache.
- **Concurrent doc edits (DO NOT revert or overwrite):**
  - `ROADMAP.md`, `docs/JOURNAL.md` (`D-151`), `docs/ARCHITECTURE.md`, `docs/PLAN_M126_SERIAL_REALIZER.md`, `docs/REFERENCES.md`, `docs/PLAN_M134_BRAIN_CODE_AND_VOCODER_SUNSET.md`.
- **Untouched tracked data:** `git diff --name-only data/` is empty (`data/baselines/`, `data/checkpoints/`, `data/backup_pre_m122/`, `data/sessions/live/`, `data/eval/`).

---

## 2. Staged Checkpoints & Cached Disk Assets (Reuse Directly)

- **Physics Checkpoint (`M133b` v6):**
  - Path: `data/checkpoints_m133_physics/slot_physics_256_512d.bpk` (+ `.meta.json`)
  - SHA-256: `8f5e4a847b16409eaecaccc1944131655495877ac9f670871865a949d22edf3e`
  - Architecture: `6,266,390` params, `grid=[16, 16]`, `patch_dim=320`, `num_slots=16`, `slot_dim=256`, `dec_dim=256`, `window_frames=8`, `blocks=3`, `heads=8`.
  - **ALL 4 Validation Gates PASSED:**
    - `val_slot_recon_cos = 0.8277` (target `>= 0.80`)
    - `val_patch_pred_l1 = 0.2993` vs `copy_l1 = 0.3679` (`-18.6%`) & `warp_l1 = 0.3548` (`-15.6%`)
    - `val_active_slots = 7.94` (target `>= 7.0`)
    - `val_cf_acc = 99.3%` (target `>= 95.0%`)
    - Raw val sample cosines: `0.843 / 0.929 / 0.900 / 0.923 / 0.931`
- **Training/Val Feature Shard Cache (`/var/home/eberlitz/.cache/neuroaxis_m133b/`):**
  - **`3,600` `.m33b`** `14`-frame `256×256` (`16×16×320`) `i8` shards:
    - `clev_00000..01999.m33b` (`2,000` multi-rate CLEVRER clips from `data/train/clevrer_m122/video_train.zip`, which has `10,000` total clips)
    - `proc_00000..00999.m33b` (`1,000` procedural 2.5D rigid-body clips over `permissive_vision` textures)
    - `solid_00000..00599.m33b` (`600` grounded solid-wall/ledge AABB collision clips, appended strictly to `train_paths`; fixed `360`-clip `val_paths` preserved)
- **Isolated Eval Feature Cache (`/var/home/eberlitz/.cache/neuroaxis_m133_eval_bf16/`):**
  - `Main_fps3/` (`806` `.m33e` shards) and `Main_fps2/` (`806` `.m33e` shards) — `bf16` frozen-`VisionDualTowerEncoder` features keyed by `vision_dual_tower_512d.bpk` byte length. **Never read by training.**

---

## 3. `M133b` (`D-152`): `IntPhys 2 Main` (`394` Pairs) A/B Scorecard & Exact Path to `>= 58.0%`

### Recorded A/B Progression (`394` pairs, `806` scored videos, `frozen_checkpoints_unchanged=true`)

| Run / Weights | `fps` | Best Arm | `ALL` | `Fixed` | `Moving` | `cont` | `imm` | `perm` | `sol` | Best Ctrl |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline `M133` (`D-150`) | `3` | `patch_cam_inv_voe_smooth3` | `53.0%` | — | `53.5%` | — | — | `57.6%` | `53.2%` | `49.7%` |
| v3 (`m133b`, `K=12` ep-2) | `3` | `patch_cam_inv_voe_max` | `56.1%` | `54.5%` | `56.9%` | `50.0%` | `57.0%` | `63.5%` | `54.6%` | `54.3%` |
| v5 (`m133d`, `K=16` `slot_app`) | `3` | `m133_hybrid_voe` | `56.1%` | `56.0%` | `56.2%` | `56.1%` | `53.5%` | `62.4%` | `53.9%` | `54.1%` |
| v5 (`m133d`, `K=16` `slot_app`) | `2` | `patch_cam_inv_voe_max` | `54.6%` | `53.0%` | `55.4%` | `59.8%` | `51.2%` | `54.1%` | `53.9%` | `52.0%` |
| v5 (`m133e_ab_v5`, fixed VoE) | `3` | `m133_hybrid_voe` | `54.6%` | `56.7%` | `53.5%` | `52.4%` | `50.0%` | `60.0%` | `55.3%` | `54.3%` |
| **v6 (`m133e_main`, +600 solid)** | `3` | `patch_cam_inv_voe_smooth3` | **`55.1%`** | **`58.2%`** | `53.5%` | `54.9%` | `51.2%` | `56.5%` | **`56.7%`** | `54.3%` |
| v6 (`m133e_main`, +600 solid) | `3` | `slot_pred_voe_max` | `54.3%` | `52.2%` | `55.4%` | `56.1%` | `52.3%` | `54.1%` | `54.6%` | `54.3%` |
| v6 (`m133e_main`, +600 solid) | `2` | `slot_xy_voe_max` | `52.5%` | `51.5%` | `53.1%` | `58.5%` | `51.2%` | `51.8%` | `50.4%` | `51.8%` |
| v6 (`m133f`, **reverted** `obs_rec`+`mad_z`) | `3` | `patch_cam_inv_voe_smooth3` | `51.8%` | `50.7%` | `52.3%` | `50.0%` | `55.8%` | `47.1%` | `53.2%` | `54.3%` |

Holding VoE fixed (`m133e_ab_v5` vs `m133e_main`), **v6 weights beat v5 weights on every individual physics arm** (`slot_pred_voe_max` `52.0% -> 54.3%`, `slot_xy_voe_max` `49.2% -> 52.8%` `fps=3` & `48.7% -> 52.5%` `fps=2`, `patch_cam_inv_voe_smooth3` `53.6% -> 55.1%`, `solidity` `+6.4 pp`).

### Abandoned VoE Dead-Ends (Do Not Repeat)
- `top_k=8` + `0.45 * (1 - cos)` patch residual (`-4.8 pp` sparse-token noise).
- Diffusive 4-step bilinear `warp_valid_mask_16x16` (over-erodes valid overlap at `h=4`).
- `0.35 * l1(pred_rec, obs_rec)` blend (dilutes raw disocclusion spikes).
- Per-video `mad_z` (`1.4826 * mad`) normalization (penalizes `Impossible` clips whose multi-frame anomalies inflate their own MAD).
- Tighter `[-3..=3]` / `0.004` camera shift penalty and `0.5..=14.5` mask clipping.

### 4 Concrete Steps to Finish `M133b` (`>= 58.0%` Overall, `Moving >= 56.0%`, Both `fps=2` & `fps=3`)
*(Zero retrocompatibility required on staged `slot_physics_256_512d.bpk` — free to add new heads/fields and retrain cleanly on the cached `.m33b` shards!)*
1. **Batch `B=32` videos per GPU call** in `bench m133` (`~3m15s -> ~10s` per FPS using the existing `M33E` cache).
2. **Cleanly upgrade `SlotPhysicsWorldModel` for long-occlusion persistence & VoE margin:**
   - Replace `vis_gate` `+2.0` open bias and `0.4×` velocity decay in `finish_persistent_step` (~L1419–1425) with explicit camera-compensated inertial object-file coasting (`coasted_xy = pr.xy + pr.vel_xy - cam_delta_xy`, keeping `0.95 * pr.vel_xy` while occluded) gated by `obs_mass` drop relative to `pr.presence`.
   - Keep the autograd tape connected across occlusion windows (`w - 5..w`) instead of detaching `prior_st` at `t = 5` (~L3155).
   - Add a **contrastive counterfactual VoE hinge/margin loss** during training against synthetic vanish, teleport, appearance-mutation, and solid-wall pass-through negatives (100% general intuitive physics, zero `IntPhys 2` access).
3. **Add `800` 3D pinhole-perspective z-buffer rigid-body shards** (`persp3d_00000..00799.m33b` in `bench.rs`): yaw+pitch camera rotation, `1/Z` perspective foreshortening, textured 3D ground plane, cast 3D floor shadows, depth-separated 3D occluders vs solid walls — append to `train_paths` (preserving the 360-clip `val_paths`), and retrain or warm-start cleanly on the expanded shard set.
4. **Add Bidirectional Time-Reversal Causal Consistency (`forward + time-reversed` rollout)** in `compute_m133_video_voe_with_gpu` (`0.5 * fwd_err[t] + 0.5 * bwd_err[t]`), cancelling asymmetric camera border-entry errors while doubling SNR on vanish/pop-in, mutation, teleport, and wall-ghosting violations.
- **Note:** If a step is slow, spawn a Neon High / research profiler subagent to diagnose bottlenecks before iterating.

---

## 4. `M129i` (`D-153`): Speedup + 21-Atom Universal Micro-Kernel + Joint Wake/Sleep/Dream

### Step 2.0 FIRST — `10×–17×` Deterministic CPU Speedup (`106.7 s -> ~6–11 s/split`, zero new crates)
- `object_graph_synth.rs`: Add `pub(crate) fn par_map_deterministic<T: Sync, R: Send>` using `std::thread::scope` + `AtomicUsize` dynamic work-stealing + `8 MiB` worker stacks (`std::thread::Builder::new().stack_size(8 * 1024 * 1024).spawn_scoped(...)` with fallback). Plug into `eval_og_arm` (Flat, WS-No-JEPA, WS-Full, CBOR), Wake 1, Wake 2, and `open_visual_bench.rs` Arms 0–3 + Wake; replay stateful mutations sequentially in index order `0..N` (100% bit-for-bit identical).
- `object_graph_synth.rs`: Add `RootSegCache` (all 4 `SegmentationMode`s + `OgOp::ANCHORS` precomputed once per task in `synthesize_concept_arc_expr`), remove duplicate `eval_context_objects` in `build_macro_arg_sets` (L1990/1995), unify startup `encode_grid_graph_512d` / `TaskConstraintProfile`.
- `object_graph.rs` & `visual_micro_kernel.rs`: Wrap `cid_to_op` in `Arc<HashMap<ConceptId, _>>`, add `ObjectGraphHost::reset(&mut self)`, hoist hosts outside inner candidate/grid loops.
- Hot-path micro-opts: `VisualObject::interior_cells` early return when `self.is_rect || bh < 3 || bw < 3` + stack BFS (`<= 900`); `cells_touching` bbox `> 1` early reject; fast-path `ObjRecolor`/`ObjRecolorToAnchorColor`/`ObjMoveToGridCenter` preserving exact `seg_mode`; precomputed base metrics in `objs_heuristic`; `u64` witness selection bitmasks (`ol.len() <= 64`); borrow `&grids[id]`/`&masks[id]` in `eval_micro_op`; cache `masks: Vec<GridMask>` in `MaskCand`; `(u64, u64)` semantic dedup keys.

### Steps 2.1–2.3 — Universal Composition & ConceptARC Gates
- Extend `VisualMicroOp` (`16 -> 21` universal atoms, zero task/group hardcoding): `MaskComponentSelect`, `GridCropMask`, `GridSubgrid`, `GridResample`, `GridSlideMask`.
- Unlock `synthesize_micro_kernel_expr` and `synthesize_hybrid_visual_expr` beyond `same_dims` (variable-dimension crop, subgrid, tile, resample).
- Upgrade `run_helmholtz_play_dream_phase` for multi-task compositional L1/L2 auto-discovery (`dream_L1 >= 6`, `dream_L2 >= 2`, `is_imagination: true`, `m67_wake_imagination_traces == 0`).
- Replace bolted-on sequential fallbacks and legacy shims with one clean, unified joint Wake/Sleep/Dream visual concept synthesizer across micro-kernel atoms, Stitch L1/L2 skills, and toggleable `OgOp` primitives: shared `ConceptProgramLibrary`, Dream/Play in Sleep 1, skills in Stage-3 `Compose`, higher micro-kernel Wake cost cap, unfolded fragility (`collect_expr_concepts_unfolded`) + Bayesian MDL & JEPA skill credit, fix `n1.max(28) + window` early-stop starvation, top-4 multi-arg skills at `depth == 1`, reload both registries in `run_og_cbor_probe`, plus universal geometric/relational improvements (parity center, `FoldPropagateShiftStep` + container stamping, 2-branch aspect-ratio dispatch, 2.5D collinear-occlusion completion & z-order).
- **Gates:**
  - `bench open-visual` (2× bit-for-bit identical): `micro_kernel_dream_play >= 75.0%` (stretch `>= 85.0%`), `hybrid_mixture_dream_play >= 75.0%` (stretch `>= 85.0%`), strictly beats `micro_kernel_flat`, `dream_L2 >= 1`, skill reuse, `M67 == 0`, `ToM leaks == 0`, `CBOR v4 PASS`.
  - `bench concept-arc --split stratified-50-50 --no-bootstrap-accelerator`: `>= 25.0%` Grid@1.
  - `bench concept-arc --split stratified-50-50`: `>= 45.0%` Grid@1 / `>= 50.0%` Grid@2 AND `ws_jepa_full > flat`.
  - `bench concept-arc --split cross-group-12v4`: `>= 48.0%` Grid@1 AND `ws_jepa_full > flat`.

---

## 5. `M135` (`D-154`): Live `CognitiveEngine` Integration

- Create `crates/neuroaxis-workspace/src/visual_mind.rs` (`LivePhysicsWorldState` + `LiveVisualConceptReasoner`), export in `lib.rs`, wire into `CognitiveEngine` (`engine.rs`, `EngineEvalSnapshot` rollback isolation, replacing `NullProgramHost` in `step_internal` Sleep directly with the live visual host — no legacy compat flags), and opportunistic checkpoint loading in `NeuroaxisDaemon::start` (`daemon.rs`).
- Add integration tests:
  - `m135_live_engine_wake_dream_sleep_visual_transfer_and_snapshot_isolation`
  - `m135_live_engine_slot_physics_checkpoint_occlusion_voe_and_epistemic_trigger`
- Inspect raw live `CognitiveEngine` outputs (`ThoughtIR`, ASCII grids, physics rollout/VoE telemetry) before committing.

---

## 6. Mandatory Guardrails & Verification Floor

- **Cgroupv2 Memory Cap (Mandatory — prevents IDE OOM):** Wrap every Cargo build, test, train, and bench command in:
  ```bash
  systemd-run --user --scope -p MemoryHigh=10G -p MemoryMax=12G -p MemorySwapMax=2G -- env CARGO_BUILD_JOBS=6 <cmd>
  ```
- **Offline & Single Build:** Always pass `--offline`; never run concurrent Cargo builds; do not modify `Cargo.toml`/`Cargo.lock` or `AGENTS.md`.
- **Cleanliness:** Zero `.unwrap()`, `.expect()`, or `panic!()` outside `#[cfg(test)]`. Never inspect held-out eval files (`data/eval/concept_arc/corpus/`, `data/eval/intphys2/` frames). Keep `git diff --name-only data/` empty on tracked files. Do not `git push` without asking.
- **Verification Floor Before Every Commit:**
  - `cargo clippy --offline --workspace --all-targets -- -D warnings`
  - `cargo nextest run --offline --workspace`
  - `./target/release/neuroaxis-cli eval --session data/sessions/live` (`Composite 100.0/100.0`)
