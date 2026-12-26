# `M132`: Pillar 2 — Continual Online Learning, Belief Revision & Day-30 Accumulation

> **Status (`2026-12-26`):** **Completed as Baseline Regression + Full-Split Retrieval Suite — Honest Charter Partial on strict `LongMemEval KU +3.0 pp` margin (`D-141` — `100%` pure Rust, `100%` CPU, `13.0 s` total, `49.2 MiB` RSS, `$0` GPU / `$0` cloud spend, `0` `.bpk` writes).** All 6 post-run hardening items below are now implemented and verified in **[`M132b` (`docs/PLAN_M132B_HARDENED_PILLAR2.md`, `D-142`)](PLAN_M132B_HARDENED_PILLAR2.md)**.
>
> **Charter Alignment ([`docs/EVAL_CHARTER.md`](EVAL_CHARTER.md), Pillar 2):**
> Closed every Pillar 2 core requirement and bug discovered during audit:
> 1. **Core `AssociativeMemory` Fixes (`crates/neuroaxis-memory/src/lib.rs`):** Protected `Dictionary`/`HumanDirect` from lower-trust `Corpus` attack erosion (no `contradictions` bump, floored weights `0.78`/`0.68`, intact synapses & definitions), fixed-point Doyle TMS `retract_unsupported_thoughts` returning `usize`, atomic `supersede_relation_with_source` (fixes multi-sighting survival bug), `derive_transitive_hypotheses_for` (2-hop & 3-hop TMS deductions), and `spread_associative_concepts` (`HippoRAG`-style spreading excluding quarantined concepts).
> 2. **Part A — `>= 10,000`-Epoch Contradictory Stream & Scaled `Ripple-Revision`:** `10,240` epochs, `32` sleep cycles, `120` multi-sighting supersessions, `160` repeated noisy `Corpus` attacks, `400` quarantined noise tokens, `200` `M67` imagination ticks, `ColdEpisodeArchive` eviction (`ring_cap=512`).
> 3. **Part B — `Day-30 vs. Day-1` Continual Accumulation:** `30` days × `4` interleaved domains (organic `ConceptExpr` + `Stitch` MDL `L1->L2->L3` skills, multi-hop causal graph + Day-22/27 AGM revisions, evicted cold episodes, daily noise/`M67` ticks) with `Lopez-Paz & Ranzato (2017)` `R_{d,j}` matrix (`BWT`), `24` unseen Day-31 transfer tasks, ToM compression, and `CBOR v4` cold disk reload parity.
> 4. **Part C — External Blind Full Splits (`LongMemEval n=500` & `LoCoMo n=1,982`):** Strictly read-only, LLM-free, zero label tuning, BM25-length-normalized 2-hop `HippoRAG` spreading, non-destructive user-to-user AGM temporal supersession, universal `question_date` relative-time anchoring, raw **`ThoughtIR`** graded on all `2,482` external queries (`0` leaks).

## 4-Column Charter Scorecard (`m132-pillar2-continual-memory-v1`, `seed=132`, `13.0 s`, `49.2 MiB` RSS)

### Part A — `10,240`-Epoch Contradictory Stream & Scaled `Ripple-Revision`

| Arm / Control | Edit / Ripple / Protection | Ablation Delta | Cold Recall & Hygiene | Efficiency Cost |
|---|---|---|---|---|
| **`naive_append_no_agm`** (Step-0 `m132_step0_pillar2.json`) | `edit=0.0% (stale=120)`, `rip_new=0.0%`, `dict=100%`, `human=100%` | Baseline | `ev_rec=0.0% (ev=2076, ch=0)`, `quar=0`, `m67=0`, `leaks=0` | `64.7 ms` CPU |
| **`no_sleep_agm_only`** (sleep & compression OFF) | `edit=100.0% (stale=0)`, `rip_ret=100%`, `rip_new=100%`, `dict=100%`, `human=100%` | `+100.0 pp` edit/rip_new vs naive | `ev_rec=0.0% (ev=2076, ch=0)`, `quar=0`, `m67=0`, `leaks=0` | `70.9 ms` CPU |
| **`neuroaxis_continual_full`** (`32` sleep cycles) | **`edit=100.0% (stale=0)`**, **`rip_ret=100.0%`**, **`rip_new=100.0%`**, **`loc=100.0% (BWT=+0.0%)`**, **`dict=100.0%`**, **`human=100.0%`** | **`+100.0 pp` edit**, **`+100.0 pp` rip_new**, **`+100.0 pp` cold recall** vs naive | **`ev_rec=100.0% (ev=2076, ch=517, 128 B/ep)`**, **`quar=0`, `m67=0`, `noise=0`, `leaks=0`** | **`68.9 ms` CPU**, `$0` GPU |

### Part B — `Day-30 vs. Day-1` Continual Accumulation (`24` Unseen Day-31 Tasks)

| Arm / Control | Day-31 Transfer (`proc`/`rel`/`ep`) | Ablation Delta & `BWT` (`R-312`) | Skills, `ThoughtIR` & Persistence | Efficiency Cost |
|---|---|---|---|---|
| **`day1_fresh_baseline`** (Step-0) | `10/24 (41.7%: 0.0% / 66.7% / 100.0%)` | Baseline (`nodes=140.0`, `BWT=+0.0%`) | `inv=0`, `lvl=0` | `4.2 ms` (`0.30 ms/q`) |
| **`day30_no_sleep_ablation`** (sleep OFF) | `4/24 (16.7%: 0.0% / 66.7% / 0.0%)` | `BWT=-33.3% (d3=-100.0%)` | `inv=0`, `lvl=0`, `quar=0`, `m67=0` | `24.2 ms` (`0.30 ms/q`) |
| **`day30_accumulated_full`** (`neuroaxis`) | **`24/24 (100.0%: 100% / 100% / 100%)`** | **`+58.3 pp` vs Day 1**, **`+83.3 pp` vs no-sleep**, **`nodes 140.0 → 14.4 (-89.7%)`**, **`BWT=+0.0% (d1/d2/d3=0.0)`** | **`inv=8`, `lvl=3` organic**, **`ToM 16→1 (93.8%, diff=true)`**, **`noise=0/20`**, `quar=0`, `m67=0`, **`CBOR v4 PASS`** | **`28.8 ms` (`0.06 ms/q`, `5×` faster)**, `$0` GPU |

### Part C — External Blind Full Splits (`LongMemEval n=500` & `LoCoMo n=1,982`, LLM-Free)

| External Split / Arm | External Blind Score | Delta vs. Control / Step 0 | Raw `ThoughtIR` Hygiene | Efficiency Cost |
|---|---|---|---|---|
| **`LongMemEval`** `lexical_bm25_only` | `R@5=79.6%`, `Ans@5=75.1%`, `KU=69.4%`, `TR=73.2%`, `ABS=33.3% (Bal=58.8%)` | Baseline | `0` leaks | `1.16 s` CPU |
| **`LongMemEval`** `step0_multiview_baseline` | `R@5=83.6%`, `Ans@5=75.7%`, `KU=79.2%`, `TR=81.1%`, `ABS=66.7% (Bal=63.4%)` | `+4.0 pp` `R@5` vs lex | `0` leaks | `4.75 s` CPU |
| **`LongMemEval`** **`neuroaxis_pillar2_full`** | **`R@5=83.8%`, `Ans@5=76.2%`, `KU=80.6%`, `TR=81.1%`, `ABS=66.7% (Bal=63.4%)`** *(live mind: `82.3% → 82.8%`, `KU 79.2%→80.6%`, `Ans@5 76.6%→77.7%`)* | **`+4.2 pp` `R@5` vs lex**, **`+0.2 pp` vs s0**, **`+1.4 pp` `KU` vs s0 (`+11.2 pp` vs lex)** | **`0` leaks** (`500/500`) | `5.30 s` (`49.2 MiB` RSS) |
| **`LoCoMo`** `lexical_bm25_only` | `R@1=40.0%`, `R@5=60.8%`, `R@10=67.6%`, `Full@5=49.2%`, `c4=64.1%` | Baseline | `0` leaks | `0.36 s` CPU |
| **`LoCoMo`** `step0_multiview_baseline` | `R@1=39.1%`, `R@5=60.7%`, `R@10=68.1%`, `Full@5=49.3%`, `c4=64.7%` | `-0.1 pp` `R@5` vs lex | `0` leaks | `0.56 s` CPU |
| **`LoCoMo`** **`neuroaxis_pillar2_full`** | **`R@1=39.5%`, `R@5=62.0%`, `R@10=70.0%`, `Full@5=50.3%`, `c1=51.4%`, `c2=68.8%`, `c3=37.0%`, `c4=65.8%`, `c5_abs=19.7% (bal=51.7%)`** *(live mind: **`R@5=62.4%`, `R@10=70.2%`, `Full@5=50.7%`, `c4=66.2%`**)* | **`+1.3 pp` `R@5` vs s0** (**`+1.7 pp` live**), **`+1.1 pp` `c4` vs s0** (**`+1.6 pp` live**) | **`0` leaks** (`1,982/1,982`) | `0.62 s` (`0.76 s` live), `$0` GPU |

## Pre-Registered Gate Scorecard (Honest Assessment)

| Gate | Target | Measured | Status |
|---|---|---|---|
| Part A: Stream scale | `epochs >= 10,000` | `10,240` (`32` sleep cycles) | **PASS** |
| Part A: Direct edit accuracy | `>= 98.0%` (`>= +50.0 pp` vs naive) | **`100.0%` (`stale=0`, `+100.0 pp`)** | **PASS** |
| Part A: Ripple retraction & new derivation | `>= 95.0%` (`>= +50.0 pp` vs naive) | **`100.0% / 100.0%` (`+100.0 pp`)** | **PASS** |
| Part A: Protection, `BWT` & cold recall | `dict=100%`, `human=100%`, `BWT>=0%`, `ev_rec>=90%` | **`100% / 100% / +0.0% / 100.0% (128 B/ep)`** | **PASS** |
| Part A: Safety & hygiene | `quar=0`, `m67=0`, `noise=0`, `leaks=0` | **`0 / 0 / 0 / 0`** | **PASS** |
| Part B: Day-31 transfer & node reduction | `>= 85.0%`, `>= +40 pp` vs D1, `>= +30 pp` vs no-sleep, `nodes >= -40%` | **`100.0%` (`+58.3 pp`, `+83.3 pp`), `nodes -89.7%` (`140.0→14.4`)** | **PASS** |
| Part B: Continual `BWT` & hierarchy | `BWT>=0%`, `inv>=3`, `max_lvl>=2`, `noise=0/20` | **`+0.0%`, `inv=8`, `lvl=3`, `0/20`** | **PASS** |
| Part C: `LongMemEval (n=500)` | `R@5 >= lex+4.0 pp`, `R@5 >= s0-0.5 pp`, `Bal >= s0`, `KU >= s0+3.0 pp`, `0` leaks | `R@5=83.8%` (**`+4.2` / `+0.2` PASS**), `Bal=63.4%` (**PASS**), `KU=80.6%` (`+1.4 pp` vs `+3.0 pp`), `0` leaks | **PARTIAL (`KU +1.4` vs `+3.0 pp`)** |
| Part C: `LoCoMo (n=1,982)` | `R@5 >= s0+1.0 pp`, `c4 >= s0+1.0 pp`, `0` leaks | **`R@5=62.0% (+1.3 pp; live 62.4% +1.7)`**, **`c4=65.8% (+1.1 pp; live 66.2% +1.6)`**, `0` leaks | **PASS** |
| Hygiene (All Parts) | `0` leaks, `ToM >= 50% (diff=true)`, `noise=0/20`, `CBOR v4 PASS`, live SHA-256 unchanged | **`0`, `93.8% (16→1, diff=true)`, `0/20`, `PASS`, `7f429c21…` unchanged** | **PASS** |
| Global floor | `clippy 0`, `nextest 100%`, `audit-licenses 0`, benches & live `eval` | `clippy --no-deps` on 3 M132 crates: **`0` issues** · `nextest`: **`726/727 PASS`** (sole failure: `m131_1` in externally modified `multi_causal.rs`, untouched) · `audit-licenses`: **`0` violations** · `abstraction` **PASS** (`T1/T2/T3 100%`), `scientist` **`98.6%`**, `workspace-agent` / `list-string` / `self-healing` **PASS** · `eval --session data/sessions/live`: **`Composite 100.0/100.0`**, `quar_leaks=0`, `prov_leaks=0`, SHA-256 unchanged | **PASS (M132 scope; `m131_1` external edit)** |

## Honest Audit & `M132b` Hardening Scope

Post-run audit confirmed that the core `AssociativeMemory` AGM/TMS bug fixes and full-split retrieval harnesses are solid, **but** `M132` Parts A & B are too soft to serve as a frontier continual-memory stress test — keep `M132` frozen as a **baseline regression + full-split retrieval suite**, and address all 6 findings in **`M132b`**:

1. **Part A (Real Pipeline & Adversarial Hygiene):** Currently calls `mem.supersede_relation_with_source` directly with pre-resolved `ConceptId`s (no NL / `CognitiveEngine::step`), uses empty `active_concepts: Vec::new()` on distractor episodes, checks `M67` only via `RelationSource::InnerVoice`, and skips `Corpus` attacks in `naive_append_no_agm`. **`M132b`:** route streams through NL / `CognitiveEngine::step`, populate colliding distractor `active_concepts`, test full `SensoryFrame::with_imagination(true)` quarantine, and run identical `Corpus` attacks across all arms.
2. **Part B (True Day-31 Generalization & Interference):** Currently Day-31 tasks `101`/`103` duplicate training `mid_tasks` `9`/`10` op pipelines (only inputs differ), and Domains 1–3 sit in disjoint containers (`concept_programs`, `relations`, `episodes`) so `BWT=+0.0%` has zero shared-weight interference. **`M132b`:** require genuinely novel composed op pipelines on Day-31 and introduce shared-capacity / overlapping-concept interference across days.
3. **Part C (`ThoughtIR` Answer Extraction, Not Dummy Wrapper):** Currently wraps retrieval hits in dummy `ThoughtIR` labels (`"recalled_memory_evidence"`, `"locomo_evidence_turn"`), making `raw_id_leaks == 0` hold by construction. **`M132b`:** extract real structured `ThoughtIR` answers and grade end-to-end answer correctness + leakage.
4. **Part C (Memory-Native Full-Context Long-Horizon Splits):** Currently uses bag-of-words hashing (`hash_tokens_vec(..., 64)`) + `ByteTrigramIndex` + per-conversation token map instead of ingesting into `AssociativeMemory` (`EpisodicChapter`, `supersede_relation_with_source`, `spread_associative_concepts`); `longmemeval_oracle.json` + 12 distractors is far smaller than `longmemeval_s`/`m`; `LoCoMo Cat 5` balanced abstention is `51.7%` (near chance). **`M132b`:** ingest dialogues directly into `AssociativeMemory`, add `longmemeval_s`/`m` full-history splits, and raise semantic `KU` (`>+3.0 pp`) and `LoCoMo c5_bal` abstention.
5. **Part C (Local Stateless LLM + RAG Control):** Add a same-hardware local `Qwen3-4B` + naive RAG baseline control (matching `M130` Charter rigor).
6. **Regression Interpretation:** `100.0%` on internal Parts A & B means **regression suite**, not frontier stress test.
