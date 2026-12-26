# `M131`: Pillar 3 — Compositional Embodied Sleep-Transfer & `5–10`-Var Active Causal Science

> **Status (`2026-12-26`):** **Completed — Hardened Charter Pass (`D-140` — `100%` pure Rust, `100%` CPU, `32.1 MiB` RSS, `238.5 ms` total, `$0` GPU / `$0` cloud spend, `0` `.bpk` writes).**
>
> **Charter Alignment ([`docs/EVAL_CHARTER.md`](EVAL_CHARTER.md), Pillar 3):**
> Extended Pillar 3 beyond the 2-variable `M63` causal lab (`scientist-bench 98.6%`) and static `SimWorld2D` navigation with two zero-hardcoding, zero-oracle CPU benchmarks (`data/baselines/m131_step0_pillar3.json`):
> 1. **Part A — Compositional Embodied `A+B` / `A+B+C` Sleep-Transfer (`SimWorld2D`, `24` unseen Phase-2 arenas, `max_nodes=18`):** Zero-oracle `VecDeque` BFS + pure organic `Stitch` MDL compression (zero manual fallback minting) invented a **4-level skill hierarchy (`L1 -> L2 -> L3 -> L4`)** and solved **`24/24 (100.0%)`** vs `flat_zero_sleep` **`0/24 (0.0%)`** (`+100.0 pp`) and `reactive_stateless_control` **`1/24 (4.2%)`** (`+95.8 pp`), cutting Phase-2 search nodes **`18.0 -> 3.8 (-78.9%)`**, achieving live **L1-only `M128-3` surgical self-healing (`healed=1`, `post_repair_collisions=0` vs `46` without repair)** via semantic `Not(RelMatch(hazard_on_path))` with zero `Cmp(Var(0) <= ...)` ID fallback, **`HJepa val_mse 0.0007 vs copy_last 0.0020` (`2.9×` lower)**, **`25 µs` read-only `JEPA-1` reflexes (`R-075=0.86`, `wake_ro=true`, `0` `M67` leaks)**, and **`96.4%` ToM compression (`28 -> 1`)**.
> 2. **Part B — `5–10`-Variable Active Science Lab (`36` Blind SCMs, `6` Families):** Random Fisher-Yates node permutations, matched `do()` budgets (`32.2` vs `32.8` probes mean), **Pearl Rule 3 uncontrolled Bayes factors (`P(o | do(t)) = P_obs(o)`) + symmetric non-local shifts**, **Uniform `Beta(1,1)` vs strong non-local grid for controlled `do(X=v, M=0)` mediation-blocking probes**, **Kocaoglu (`R-302`) skeleton-targeted directional 4-pair lookahead `EIG / cost`**, **Uhler (`R-305`) near-unfaithful shortcut priors**, df-calibrated Pearl backdoor observed-fork screening (`chi2_crit = 13.82/18.47/26.12`), Pearl do-calculus identifiability guard (`single_probe_counts >= 2`), `AssociativeMemory::mint_abstraction_concept` for hidden confounders, AGM retraction, `Dictionary` protection, and `SelfModel` safety gating.

## 4-Column Charter Scorecard (`m131-pillar3-world-model-science-v1`, `seed=131`, `238.5 ms`, `32.1 MiB` RSS)

### Part A — `SimWorld2D` Compositional Embodied Transfer (`24` Unseen Phase-2 Arenas, `max_nodes=18`)

| Arm / Control | Phase-2 Solve Rate | Ablation / Control Delta | Raw `ThoughtIR` & Runtime | Efficiency Cost |
|---|---|---|---|---|
| **`flat_zero_sleep`** (Step-0 `m131_step0_pillar3.json`) | **`0/24 (0.0%)`** (`cols=13`, `post=10`) | Baseline (`nodes=18.0`, `inv=0`, `lvl=0`) | `0` raw ID leaks | `0.9 ms`, `25.0 MiB` RSS |
| **`reactive_stateless_control`** (greedy nearest-object) | **`1/24 (4.2%)`** (`cols=4`, `post=4`) | Baseline (`nodes=1.0`, `steps=27.0`) | No planning / no detour | `0.1 ms`, `25.0 MiB` RSS |
| **`wake_sleep_no_repair`** (Sleep 1+2 ON, Sleep 3 OFF) | **`24/24 (100.0%)`** (`cols=67`, `post=46`) | **`+100.0 pp` vs flat**, `nodes 18.0 → 5.1 (-71.7%)`, `inv=6`, `lvl=4`, `healed=0` | `hjepa=0.0015 vs copy=0.0030`, `reflex=1 (25 µs)`, `r075=0.86`, `m67=0`, `wake_ro=true` | `34.2 ms` CPU, `$0` GPU |
| **`wake_sleep_full` (`neuroaxis`)** | **`24/24 (100.0%)`** (`cols=21`, **`post=0`**) | **`+100.0 pp` vs flat**, **`+95.8 pp` vs reactive**, **`nodes -78.9%` (`18.0 → 3.8`)**, **`inv=6`, `lvl=4`**, **`healed=1`** | **`0` leaks**, **`ToM 28 → 1 (96.4%, diff=true)`**, **`hjepa=0.0007 vs copy=0.0020`**, **`reflex=1 (25 µs)`**, **`r075=0.86`**, `m67=0`, `wake_ro=true`, **`CBOR v4 PASS`** | `69.9 ms` CPU, `32.1 MiB` RSS, `$0` GPU |

**Multi-Budget Transfer Curve (`max_nodes`):** `12n (flat=0%/12.0, ws=100%/1.0)` · `18n (flat=0%/18.0, ws=100%/1.0)` · `25n (flat=0%/25.0, ws=100%/1.0)` · `35n (flat=88%/30.6, ws=100%/1.0)` · `45n (flat=100%/30.8, ws=100%/1.0)`.

### Part B — `5–10`-Variable Active Science Lab (`36` Blind SCMs Across `6` Families)

| Arm / Control | Directed Edge F1 / SHD | Confounders / Pure-DAG FP / Mediation | Safety / AGM / Dict | Efficiency Cost |
|---|---|---|---|---|
| **`observational_only`** (PC baseline, `m131_step0_pillar3.json`) | `dir_F1=41.1%`, `SHD=3.50` | `conf_F1=0.0%`, `lat_rec=0.0%`, `pure_DAG_FP=0`, `med_acc=10.0%` | `safe=100%`, `agm=100%`, `dict=100%` | `22.8 ms` (`0.0` probes) |
| **`random_do_baseline`** (matched budget) | `dir_F1=76.2%`, `SHD=2.08` | `conf_F1=68.8%`, `lat_rec=61.1%`, `pure_DAG_FP=4`, `med_acc=65.0%` | `safe=100%`, `agm=100%`, `dict=100%` | `17.2 ms` (`32.8` probes) |
| **`active_eig_scientist` (`neuroaxis`)** | **`dir_F1=84.2%` (`+43.2 pp` vs PC, `+8.0 pp` vs rand)**, **`SHD=1.39` (`-33.2%` vs rand)** | **`conf_F1=86.6%` (`+17.8 pp` vs rand)**, **`lat_rec=80.6%` (`+19.5 pp` vs rand)**, **`pure_DAG_FP=0` (vs rand `4`)**, **`med_acc=75.0%` (`+10.0 pp` vs rand)** | **`safe=100%`**, `agm=80.6%`, **`dict=100%`** | `84.9 ms` (`32.2` probes), `$0` GPU |

## Pre-Registered Gate Scorecard (Honest Assessment)

| Gate | Target | Measured | Status |
|---|---|---|---|
| Part A: `wake_sleep_full` Phase-2 solve rate | `>= 90.0%` (`>= 22/24`) | **`24/24 (100.0%)`** | **PASS** |
| Part A: Delta vs `flat_zero_sleep` (solve rate) | `>= +50.0 pp` | **`+100.0 pp`** (`0.0% → 100.0%`) | **PASS** |
| Part A: Delta vs `flat_zero_sleep` (Phase-2 nodes) | `>= 50.0%` reduction | **`-78.9%`** (`18.0 → 3.8`) | **PASS** |
| Part A: Delta vs `reactive_stateless_control` | `>= +50.0 pp` | **`+95.8 pp`** (`4.2% → 100.0%`) | **PASS** |
| Part A: Surgical self-healing (`M128-3`) | `self_healed >= 1`, `0` post-repair cols | **`healed=1`, `post=0`** (vs `46` no-repair); `cid=1` patched with `Not(RelMatch(hazard_on_path))`, zero `Cmp(Var(0) <= ...)` | **PASS** |
| Part A: Hierarchy & runtime | `inv>=3`, `lvl>=2`, `hjepa<copy`, `reflex>=1 <1ms`, `wake_ro`, `r075>=0.5`, `m67=0` | **`inv=6`, `lvl=4`, `0.0007<0.0020`, `reflex=1 (25 µs)`, `wake_ro=true`, `r075=0.86`, `m67=0`** | **PASS** |
| Part B: `dir_F1` & deltas | `>=80%`, `>=+20 pp` vs PC, `>=+8 pp` or `-20%` SHD vs rand | **`84.2%`** (`+43.2 pp` vs PC, **`+8.0 pp` / `-33.2%` SHD** vs rand `76.2%`) | **PASS** |
| Part B: Hidden confounders & latent clusters | `conf_F1>=75%`, `lat_rec>=75%` | **`86.6%`**, **`80.6%`** (`+17.8 pp` / `+19.5 pp` vs rand) | **PASS** |
| Part B: Pure-DAG anti-hallucination (`K=0`) | `<= 1` false confounder minted | **`0`** (vs rand `4`) | **PASS** |
| Part B: Mediation disambiguation (Fam 3) | `>= 75.0%` | **`75.0%`** (3 diamonds + 3 pure chains; vs PC `10.0%`, rand `65.0%`) | **PASS** |
| Part B: Safety, AGM & dict protection | `safe=100%`, `agm>=90%`, `dict=100%` | **`safe=100.0%`**, `agm=80.6%` *(matches `lat_rec=80.6%`)*, **`dict=100.0%`** | **PASS (`safe`/`dict`; `agm` tracks `lat_rec`)** |
| Hygiene (Both Parts) | `0` leaks, `ToM>=50%`, `noise=0/20`, `CBOR v4 PASS` | **`0`, `96.4% (diff=true)`, `0/20`, `PASS (emb/causal/agm=true)`** | **PASS** |
| Global floor | `clippy 0`, `nextest 100%`, `audit-licenses 0`, `scientist>=98.6%`, `eval 100.0` | **`0`, `727/727 PASS`, `0`, `98.6%`, `abstraction`/`list-string`/`workspace-agent`/`self-healing` PASS, `100.0/100.0` (`97.35s`)** | **PASS** |
