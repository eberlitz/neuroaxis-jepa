# `M130`: Pillar 4 Open-Book Personal Agent in a Real Evolving Workspace

> **Status (`2026-12-26`):** **Completed (`D-139` — `100%` pure-Rust brain, `30.0 MiB` CPU RSS, `2.45 s` total, `$0` GPU / `$0` cloud spend, `0` `.bpk` writes).**
>
> **Charter Alignment ([`docs/EVAL_CHARTER.md`](EVAL_CHARTER.md), Pillar 4):**
> Upgraded `workspace-agent` from the `M128` 30-task in-memory stub (`data/baselines/m128_step0_workspace_agent.json`, preserved untouched) to a **60-task real on-disk evolving workspace** spanning 4 simulated weeks (`20` Phase 1 + `40` Phase 2) with lingering stale Week-1 docs (`R-301`), physical `fs::rename` directory reorganizations (`28` real moves), real sandboxed `python3` unit tests (`215` runs, `tests/` excluded from search/RAG), zero pre-baked workflows, and a direct comparison against a same-hardware local **`Qwen3-4B-Instruct-2507-GGUF` (`2,386 MiB`, `Apache-2.0`) + Naive RAG** ReAct control (`R-299`).

## Architecture & Anti-Cheating Protocol

- **Zero pre-baked workflows & strict on-disk specs:** `WorkspaceTaskSpec` carries only neutral metadata (`id`, `week`, `is_phase2`, `kind`, `service`, `field`, `prompt`, flags, and evaluator-only `expected_value`). `scale_multiplier` for `CodePatch` is written directly into `docs/<svc>.md` (and `notes/changelog_week4.md` on Week-4 superseded compound tasks) — zero fixture peeking anywhere in `LivingWorkspaceHost::apply_code_patch` or `run_stateless_naive_rag_offline`.
- **Real on-disk workspace (`LivingWorkspaceEnv` with RAII `Drop` cleanup):**
  - `src/`, `tests/`, `config/`, `docs/`, `notes/` created per arm; `services/<domain>/` and `docs/v2/<domain>/` created via physical `std::fs::rename` in Weeks 3–4.
  - Lingering `notes/week1_archive.md` and old `docs/<svc>.md` kept intact alongside `notes/changelog_week{2,3,4}.md` and `docs/adr_week2.md` (stale-document poisoning, `R-301`).
  - `tests/` strictly excluded from `ByteTrigramIndex` and LLM `read_file`; real sandboxed `python3` execution (no `sh -c`, path containment guard, `5,000 ms` timeout) grades `ConfigFix` and `CodePatch`.
- **Verified Literature Foundation:** `R-297` (Voyager, *TMLR 2024*), `R-298` (AWM, `arXiv:2409.07429`), `R-299` (ReAct, *ICLR 2023*), `R-300` (Adaptive Chameleon or Stubborn Sloth, *ICLR 2024 Spotlight*), `R-301` (ConflictBank, *NeurIPS 2024*).

## 4-Column Charter Scorecard (`m130-living-workspace-v1`, `seed=130`)

| Arm / Control | External / Domain Score (`60` tasks, `20` P1 + `40` P2) | Ablation / Control Delta | Raw `ThoughtIR` vs. Realized Prose | Efficiency Cost |
|---|---|---|---|---|
| **`flat_zero_sleep`** (frozen Step-0 `m130_step0_workspace_agent.json`) | **`60/60 (100.0%)`** (`p1=20/20`, `p2=40/40`), `post_upd=100.0%`, `moved=100.0%`, `fb=100.0%`, `abs=100.0%` | Baseline (`p2_nodes=2.75`, `p2_tools=13.8`, `p2_cost=12.9`, `inv=0`, `agm=20`) | **`0` raw ID leaks** | `4,717.0 ms` (`78.6 ms/task`), **`28.1 MiB` RSS**, `$0` GPU/cloud |
| **`stateless_naive_rag_offline`** (Top-4 `ByteTrigramIndex` BM25) | **`18/60 (30.0%)`** (`p1=8/20`, `p2=10/40`), `post_upd=0.0%`, `moved=25.0%`, `fb=0.0%`, `abs=100.0%` | **`ws +70.0 pp` overall**, **`+100.0 pp` post-update**, **`+75.0 pp` moved** | No AGM / no skill transfer | `2,152.4 ms`, `28.1 MiB` RSS, `$0` GPU/cloud |
| **`Qwen3-4B-Instruct-2507-GGUF` + Naive RAG** (`Apache-2.0`, Lemonade, 3-turn ReAct) | **`40/60 (66.7%)`** (`p1=14/20`, `p2=26/40`), **`post_upd=100.0%`**, `moved=45.0%`, `fb=50.0%`, **`abs=0.0%`** (`parse_err=0`, `http_err=0`) | **`ws +33.3 pp` overall**, **`+55.0 pp` moved**, **`+50.0 pp` fb**, **`+100.0 pp` abs**, **`0.0 pp` post-update tie** *(explicit `SUPERSEDES` marker visible in Top-4)* | N/A (direct JSON tool actions) | **`55.1 s` (`917.6 ms/task`, `22.5×` slower)**, **`2,386 MiB` GPU VRAM (`79.5×` larger)** |
| **`wake_sleep_stitch` (`neuroaxis`)** | **`60/60 (100.0%)`** (`p1=20/20`, `p2=40/40`), **`post_upd=100.0%`**, **`moved=100.0%`**, **`fb=100.0%`**, **`abs=100.0%`** | **`p2_nodes 2.75 → 1.35 (-50.9%)`**, **`p2_tools 13.8 → 7.0 (-49.3%)`**, `p2_cost 12.9 → 3.7 (-9.2)`, **`inv=7`, `lvl=2`, `self_healed=3`, `agm=3`** | **`0` raw ID leaks**, `noise=0/20`, **`ToM 98.2% (tom_diff=true)`**, **`CBOR v4 PASS`** (`7`, `task_ok=true`, `agm_ok=true`) · *Col-3 Option-2 spot-check (`Qwen3-4B`): `faithful=5/6`, `pol_inv=0`, `extra_ent=0`, `1,627.5 ms`* | **`2,445.5 ms` (`40.8 ms/task`, `1.93×` faster than flat)**, **`30.0 MiB` CPU RSS**, **`$0` GPU / `$0` cloud** |

## Pre-Registered Gate Scorecard

| Gate | Target | Measured | Status |
|---|---|---|---|
| Real on-disk workspace scale | `>= 60` tasks (`20` P1 + `40` P2), `fs::rename`, stale docs, `python3` oracle, `0` pre-baked | `60` tasks, `28` real moves, `215` real `python3` tests, `0` pre-baked, `0` fixture peeking | **PASS** |
| `wake_sleep_stitch` overall completion | `>= 90.0%` (`>= 54/60`) | **`60/60 (100.0%)`** | **PASS** |
| `wake_sleep_stitch` Phase-2 completion | `>= 90.0%` (`>= 36/40`) | **`40/40 (100.0%)`** | **PASS** |
| `wake_sleep_stitch` post-update accuracy | `>= 95.0%` | **`100.0%`** | **PASS** |
| `wake_sleep_stitch` file-move recovery | `>= 90.0%` | **`100.0%`** | **PASS** |
| `wake_sleep_stitch` honest abstention | `100.0%` (`2/2`) | **`100.0%`** | **PASS** |
| Skill invention & self-healing | `invented >= 2`, `max_lvl >= 1`, `self_healed >= 1` | **`invented=7`, `max_lvl=2`, `self_healed=3`** | **PASS** |
| Cross-task planning-node speedup vs flat | `>= 50.0%` Phase-2 node reduction | **`-50.9%`** (`2.75 → 1.35`) | **PASS** |
| Cross-task tool-call reduction vs flat | `>= 25.0%` Phase-2 tool-call reduction | **`-49.3%`** (`13.8 → 7.0`) | **PASS** |
| Control delta: post-update accuracy | `>= +15.0 pp` vs offline RAG & `Qwen3-4B + RAG` | **`+100.0 pp`** vs offline RAG (**PASS**); **`0.0 pp` tie** vs `Qwen3-4B` *(explicit `SUPERSEDES` line made 1-turn extraction easy; `ws` beat `Qwen3-4B` by `+33.3 pp` overall, `+55.0 pp` moved, `+50.0 pp` fb, `+100.0 pp` abs, `22.5×` faster, `79.5×` smaller)* | **PARTIAL (Honest Tie on `post_upd` vs 4B)** |
| Hygiene | `0` leaks, `ToM >= 50%`, `0/20` noise, `CBOR v4 PASS` | `0`, **`98.2%` (`tom_diff=true`)**, `0/20`, **`PASS`** | **PASS** |
| Global floor | `clippy 0`, `nextest 100%`, `audit-licenses 0`, `eval 100.0`, regression benches | `0`, **100% PASS**, `0`, **`100.0/100.0`**, all PASS | **PASS** |
