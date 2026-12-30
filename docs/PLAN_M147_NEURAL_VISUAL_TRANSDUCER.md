# Milestone `M147` — Hybrid Induction + Amortized Neural Visual Transducer (Delete `134`-Op `OgOp`)

> **Status (`2026-12-30`, Planned — Phase B, Track 7):** Approved specification replacing the legacy `134`-op `OgOp` bootstrap table with an Ellis-style orthogonal hybrid of **demo-verified `ConceptExpr` symbolic induction** over the `25`-atom micro-kernel and a **leave-one-demo-out verified amortized in-context object-file transducer** — explicitly **dropping 2-demo gradient weight-TTT (`R-382`)**.
>
> **Dependencies:** `M142-2d` (3D `SlotTrack3D` episodes), `M145` (`K=4` `CognitiveBlackboard` with canonical grid-hash dedup). Feeds `M76c`.

---

## 1. Counterpoint-Driven Architecture (`R-382` + `R-375`)

- **Explicitly Rejected Dead-End — 2-Demo Gradient Weight-TTT (`R-382`, Li, Hu, ..., & Ellis, *ICLR 2025*, `arXiv:2411.02272`):** Gradient-based test-time weight adaptation on `2–4` ARC demos catastrophically overfits small (`4–8M`) models.
- **Orthogonal Hybrid Principle (`R-382` + `R-375`, Montero et al., `arXiv:2412.18743`):** Pure transduction fails exact counting/iteration while pure program synthesis fails fuzzy perceptual/Gestalt transforms. Combining **symbolic induction** and **amortized zero-weight-update in-context transduction** captures both error-orthogonal regimes cleanly.

---

## 2. File Scope & Design

- **Files:**
  - `crates/neuroaxis-workspace/src/object_transducer.rs` *(new)*
  - `crates/neuroaxis-workspace/src/visual_micro_kernel.rs`
  - `crates/neuroaxis-workspace/src/object_graph.rs`
  - `crates/neuroaxis-workspace/src/object_graph_synth.rs`

### 2.1 Amortized Object-File Transducer (`~4–8M` params)
- Compact permutation-equivariant transformer over object-file tokens using **in-context demo-set cross-attention** (**zero per-task gradient weight-TTT** at eval time).
- **Strict Quarantine & Training Data (`0` `ConceptARC` Overlap):** Trained strictly on `M67`-quarantined (`is_imagination = true`) **Helmholtz Dream/Play** episodes + **2D/3D `SlotTrack3D` episodes** from `M142-2d`.

### 2.2 Complementary Two-Path Arbitrator
1. **Path 1 — Guided Symbolic Induction (Exact Composition / Counting / Iteration):**
   - Infer continuous rule latent $z_{\text{rule}}$ + intermediate meet-in-the-middle subgoal slot states to guide `ConceptExpr` search over the **`25`-atom micro-kernel** on the `M145` $K=4$ `CognitiveBlackboard` (canonical grid-hash dedup, `eval_max_nodes = 250`).
   - Any `ConceptExpr` passing all train demos with non-degenerate MDL wins **Candidate #1**.
2. **Path 2 — Leave-One-Demo-Out (LOO) Verified Amortized Transduction (Fuzzy Perceptual / Gestalt Transforms):**
   - Evaluate the transducer's direct prediction using **leave-one-demo-out cross-validation** across the task's `2–4` training demos (zero weight updates).
   - Emit as **Candidate #2**, or promote to **Candidate #1** when no discrete `ConceptExpr` fits all demos within `250` nodes **and** LOO cross-validation passes.

### 2.3 Zero-Retrocompatibility Deletion (`Invariant 6`)
- Once Hybrid Induction + Transduction + `25`-atom micro-kernel + `Stitch`-MDL surpasses the legacy `134`-op `OgOp` table across **all** splits, **delete the `134`-op `OgOp` bootstrap table cleanly** (no legacy fallback flag).

---

## 3. Pre-Registered Gates (`2×` Bit-Exact Determinism)

| Split / Metric | `M129k` Baseline (`D-169`) | `M147` Target Gate |
|---|---|---|
| `ConceptARC stratified-50-50` `Grid@1` / `Grid@2` | `38.8%` / `44.2%` | **`>= 55.0%`** / **`>= 60.0%`** |
| `ConceptARC cross-group-12v4` | `49.2%` / `55.8%` | **`>= 60.0%`** |
| Zero-accel (`--no-bootstrap-accelerator`) | `25.8%` / `26.2%` | **`>= 45.0%`** |
| `bench open-visual` | `91.7%` | **`>= 95.0%`** |
| Wake-Sleep ablation | `WS > flat` | **Strictly `WS > flat`** on all splits |
| Quarantine & hygiene | `M67 == 0`, `overlap == 0` | **`M67 == 0`**, **`0` `ConceptARC` overlap**, `2×` bit-exact |
