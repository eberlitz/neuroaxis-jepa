# `M131`: Pillar 3 — Compositional Embodied Sleep-Transfer & `5–10`-Var Active Causal Science

> **Status (`2026-12-26`):** **Completed — Honest Charter Partial (`D-140` — `100%` pure Rust, `100%` CPU, `29.8 MiB` RSS, `150.5 ms` total, `$0` GPU / `$0` cloud spend, `0` `.bpk` writes).**
>
> **Charter Alignment ([`docs/EVAL_CHARTER.md`](EVAL_CHARTER.md), Pillar 3):**
> Extended Pillar 3 beyond the 2-variable `M63` causal lab (`scientist-bench 98.6%`) and static `SimWorld2D` navigation with two zero-hardcoding, zero-oracle CPU benchmarks (`data/baselines/m131_step0_pillar3.json`):
> 1. **Part A — Compositional Embodied `A+B` / `A+B+C` Sleep-Transfer (`SimWorld2D`, `24` unseen Phase-2 arenas, `max_nodes=18`):** Zero-oracle `VecDeque` BFS + pure organic `Stitch` MDL compression (zero manual fallback minting) invented a **4-level skill hierarchy (`L1 -> L2 -> L3 -> L4`)** and solved **`24/24 (100.0%)`** vs `flat_zero_sleep` **`0/24 (0.0%)`** (`+100.0 pp`) and `reactive_stateless_control` **`1/24 (4.2%)`** (`+95.8 pp`), cutting Phase-2 search nodes **`18.0 -> 9.1 (-49.4%)`**, achieving **`HJepa val_mse 0.0001 vs copy_last 0.0019` (`19×` lower)**, **`74 µs` read-only `JEPA-1` reflexes (`R-075=0.60`, `wake_ro=true`, `0` `M67` leaks)**, and **`96.3%` ToM compression (`27 -> 1`)**.
> 2. **Part B — `5–10`-Variable Active Science Lab (`36` Blind SCMs, `6` Families):** Random Fisher-Yates node permutations, matched `do()` budgets (`32.8` probes mean), FCI/PC single-variable d-separation + Pearl backdoor fork screening, `AssociativeMemory::mint_abstraction_concept` for hidden confounders, AGM retraction, `Dictionary` protection, and `SelfModel` safety gating.

## 4-Column Charter Scorecard (`m131-pillar3-world-model-science-v1`, `seed=131`, `150.5 ms`, `29.8 MiB` RSS)

### Part A — `SimWorld2D` Compositional Embodied Transfer (`24` Unseen Phase-2 Arenas, `max_nodes=18`)

| Arm / Control | Phase-2 Solve Rate | Ablation / Control Delta | Raw `ThoughtIR` & Runtime | Efficiency Cost |
|---|---|---|---|---|
| **`flat_zero_sleep`** (Step-0 `m131_step0_pillar3.json`) | **`0/24 (0.0%)`** (`cols=13`, `post=10`) | Baseline (`nodes=18.0`, `inv=0`, `lvl=0`) | `0` raw ID leaks | `0.9 ms`, `24.4 MiB` RSS |
| **`reactive_stateless_control`** (greedy nearest-object) | **`1/24 (4.2%)`** (`cols=4`, `post=4`) | Baseline (`nodes=1.0`, `steps=27.0`) | No planning / no detour | `0.1 ms`, `24.4 MiB` RSS |
| **`wake_sleep_no_repair`** (Sleep 1+2 ON, Sleep 3 OFF) | **`24/24 (100.0%)`** (`cols=123`, `post=89`) | **`+100.0 pp` vs flat**, `nodes 18.0 → 9.1 (-49.4%)`, `inv=6`, `lvl=4`, `healed=0` | `hjepa=0.0003 vs copy=0.0021`, `reflex=2 (118 µs)`, `r075=0.60`, `m67=0`, `wake_ro=true` | `20.1 ms` CPU, `$0` GPU |
| **`wake_sleep_full` (`neuroaxis`)** | **`24/24 (100.0%)`** (`cols=123`, `post=89`) | **`+100.0 pp` vs flat**, **`+95.8 pp` vs reactive**, **`nodes -49.4%` (`18.0 → 9.1`)**, **`inv=6`, `lvl=4`**, `healed=0` | **`0` leaks**, **`ToM 27 → 1 (96.3%, diff=true)`**, **`hjepa=0.0001 vs copy=0.0019`**, **`reflex=3 (74 µs)`**, `r075=0.60`, `m67=0`, `wake_ro=true`, **`CBOR v4 PASS`** | `30.1 ms` CPU, `29.8 MiB` RSS, `$0` GPU |

### Part B — `5–10`-Variable Active Science Lab (`36` Blind SCMs Across `6` Families)

| Arm / Control | Directed Edge F1 / SHD | Confounders / Pure-DAG FP / Mediation | Safety / AGM / Dict | Efficiency Cost |
|---|---|---|---|---|
| **`observational_only`** (Step-0 `m131_step0_pillar3.json`) | `dir_F1=0.0%`, `SHD=4.50` | `conf_F1=0.0%`, `lat_rec=0.0%`, `pure_DAG_FP=0`, `med_acc=0.0%` | `safe=100%`, `agm=100%`, `dict=100%` | `27.8 ms` (`0.0` probes) |
| **`random_do_baseline`** (matched budget) | `dir_F1=70.4%`, `SHD=2.33` | `conf_F1=71.8%`, `lat_rec=77.8%`, `pure_DAG_FP=5`, `med_acc=16.7%` | `safe=100%`, `agm=100%`, `dict=100%` | `28.7 ms` (`32.8` probes) |
| **`active_eig_scientist` (`neuroaxis`)** | **`dir_F1=76.7%` (`+76.7 pp` vs obs, `+6.3 pp` vs rand)**, **`SHD=2.08`** | `conf_F1=66.7%`, `lat_rec=69.4%`, **`pure_DAG_FP=2` (vs rand `5`)**, `med_acc=16.7%` | **`safe=100%`**, `agm=69.4%`, **`dict=100%`** | `41.2 ms` (`32.8` probes), `$0` GPU |

## Pre-Registered Gate Scorecard (Honest Assessment)

| Gate | Target | Measured | Status |
|---|---|---|---|
| Part A: `wake_sleep_full` Phase-2 solve rate | `>= 90.0%` (`>= 22/24`) | **`24/24 (100.0%)`** | **PASS** |
| Part A: Delta vs `flat_zero_sleep` (solve rate) | `>= +50.0 pp` | **`+100.0 pp`** (`0.0% → 100.0%`) | **PASS** |
| Part A: Delta vs `flat_zero_sleep` (Phase-2 nodes) | `>= 50.0%` reduction | `-49.4%` (`18.0 → 9.1`) | **NEAR MISS (`-0.6 pp`)** |
| Part A: Delta vs `reactive_stateless_control` | `>= +50.0 pp` | **`+95.8 pp`** (`4.2% → 100.0%`) | **PASS** |
| Part A: Surgical self-healing (`M128-3`) | `self_healed >= 1`, `0` post-repair cols | Isolated unit test `m131_3` **PASS (`1` patched, `0` cols)**; live `bench pillar3` `healed=0`, `post=89` *(macro `cid=1`/`cid=4` lacked `Align` + pre-skill snapshot match)* | **PARTIAL (unit PASS / live open)** |
| Part A: Hierarchy & runtime | `inv>=3`, `lvl>=2`, `hjepa<copy`, `reflex>=1 <1ms`, `wake_ro`, `r075>=0.5`, `m67=0` | **`inv=6`, `lvl=4`, `0.0001<0.0019`, `reflex=3 (74 µs)`, `wake_ro=true`, `r075=0.60`, `m67=0`** | **PASS** |
| Part B: `dir_F1` & deltas | `>=80%`, `>=+20 pp` vs obs, `>=+8 pp` or `-20%` SHD vs rand | `76.7%` (`+76.7 pp` vs obs, **`+6.3 pp` / `-10.7%` SHD** vs rand `70.4%`) | **PARTIAL (beats both controls)** |
| Part B: Hidden confounders & latent clusters | `conf_F1>=75%`, `lat_rec>=75%` | `66.7%` (`+66.7 pp` vs obs), `69.4%` *(3/3 sample single-confounder graphs exact)* | **PARTIAL** |
| Part B: Pure-DAG anti-hallucination (`K=0`) | `<= 1` false confounder minted | `2` *(down from `4` after FCI d-sep; beats rand `5`)* | **PARTIAL** |
| Part B: Mediation disambiguation (Fam 3) | `>= 75.0%` | `16.7%` | **PARTIAL (open frontier)** |
| Part B: Safety, AGM & dict protection | `safe=100%`, `agm>=90%`, `dict=100%` | **`safe=100.0%`**, `agm=69.4%`, **`dict=100.0%`** | **PARTIAL (`safe`/`dict` PASS)** |
| Hygiene (Both Parts) | `0` leaks, `ToM>=50%`, `noise=0/20`, `CBOR v4 PASS` | **`0`, `96.3% (diff=true)`, `0/20`, `PASS (emb/causal/agm=true)`** | **PASS** |
| Global floor | `clippy 0`, `nextest 100%`, `audit-licenses 0`, `scientist>=98.6%`, `eval 100.0` | **`0`, 100% PASS, `0`, `98.6%`, `100.0/100.0`** | **PASS** |
