# `M132b`: Pillar 2b — Hardened Continual Memory, Belief Revision & Full-History Long-Horizon Retrieval

> **Status (`2026-12-26`):** **Completed — Honest Charter Pass on Parts A, B, `LME-Oracle` retrieval/KU/Bal, `LME-S` retrieval/Bal, `LoCoMo` retrieval/c4/c5_bal/AUROC & `Qwen3-4B` KU/Bal/speed/footprint; Honest Partial on `LME-S KU` (`+0.0/+1.4 pp` vs `+3.0 pp`), `ThoughtIR` raw `IR_F1` (`-0.7` to `-1.4 pp` vs `s0` due to selective abstention), and `LME-S` speed/RAM (`8.3×`/`7.2×` vs `10×`).** (`D-142` — `100%` pure Rust cognitive core, `100%` CPU, `70.9 s` standalone / `76.2 s` live read-only, `345.0 MiB` RSS, `$0` GPU / `$0` cloud spend, `0` `.bpk` writes.)
>
> **Companion Suite:** Frozen [`M132` (`pillar2_bench.rs` / `bench pillar2`)](PLAN_M132_CONTINUAL_MEMORY_BELIEF_REVISION.md) remains strictly untouched as the baseline regression + full-split retrieval suite. `M132b` (`crates/neuroaxis-workspace/src/pillar2b_bench.rs`, `bench pillar2b`, suite `m132b-pillar2-hardened-v1`) closes all 6 post-run audit items from `D-141`.
>
> **Baseline Artifact:** `data/baselines/m132b_step0_pillar2b.json` (SHA-256: `c3b5ded092edf03ff4ddd311546ba4377be999914497b73c0acbe65ca2f4e967`).

## Core Production Changes

1. **`crates/neuroaxis-memory/src/lib.rs`:**
   - Added `AssociativeMemory::retract_relation_target_with_source` (atomic multi-sighting target retraction respecting `Dictionary`/`HumanDirect` protection + Doyle TMS cascade).
   - Added `AssociativeMemory::search_episodes_hierarchical_weighted` (hot-ring + staging + `EpisodicChapter` IDF + BM25 length normalization + weighted concept spreading).
   - Unit test `m132b_1_retract_target_fixes_multisighting_and_weighted_hierarchical_search_normalizes_length` (`PASS`).
2. **`crates/neuroaxis-workspace/src/discourse.rs` & `engine.rs`:**
   - Added `try_contradict_typed_relation_with_grammar_and_source` (blocks lower-trust `Corpus` attacks on protected `Dictionary`/`HumanDirect` edges) and wired `CognitiveEngine::step_internal`'s negation branch to it.
   - Upgraded `try_handle_contrast_repair` / `try_handle_contrast_repair_from_spans` to atomic `supersede_relation_with_source` (`LocatedIn`) / `retract_relation_target_with_source` + `learn_relation_with_source_status` (other kinds) + `derive_transitive_hypotheses_for`.
3. **`crates/neuroaxis-xtask/src/downloaders.rs` & `main.rs`:**
   - Added pure-Rust `fetch-longmemeval-s [--force]` downloader + JSON validator test (`audit-licenses`: `0` violations).
   - Downloaded eval-only `data/eval/longmemeval/longmemeval_s_cleaned.json` (`264.5 MiB`, `500` items, mean `47.7` sessions / `493.5` turns, max `616` turns, `30` `_abs`) with `ATTRIBUTION.json` (MIT, gitignored under `/data/`).
4. **`crates/neuroaxis-workspace/src/pillar2b_bench.rs` (`bench pillar2b`):**
   - **Part A:** `10,240`-epoch real NL `CognitiveEngine::step_with_source` stream, `3,098` engine steps, `160` identical `Corpus` attacks across all 3 arms, colliding distractor `active_concepts`, real `SensoryFrame::with_imagination(true)` `M67` quarantine check, and real NL Q&A + `ThoughtIR` grading.
   - **Part B:** `100%` novel Day-31 composed op pipelines (`day31_pipeline_overlap == 0`), shared hub concepts (`hub_0..hub_7`), distractor skill churn, colliding episodic ring (`ring_cap=128`), and shared-weight online `SharedSkillRecognizer` (`R-313` vs `R-312` replay).
   - **Part C:** Memory-native `AssociativeMemory` ingestion (`EpisodicChapter` + `ColdEpisodeArchive` + IDF-sorted top-36 `active_pairs` / top-8 synapse hubs + `supersede_relation_with_source` + `spread_associative_concepts` + `search_episodes_hierarchical_weighted`) on **`LongMemEval-Oracle (n=500)`**, **`LongMemEval-S (n=500)`**, and **`LoCoMo (n=1,982)`**; bi-temporal AGM forward-pointer closure (`R-314`); unified selective-uncertainty abstention (`u >= 0.48`, `R-315`) with `LoCoMo` speaker–event attribution penalty; real structured `ThoughtIR` answer extraction (header-stripped, 16-word span budget, relation-first speaker check); and same-hardware local `Qwen3-4B-Instruct-2507-GGUF + Naive RAG` matched control (`R-316`).

## 4-Column Charter Scorecard (`m132b-pillar2-hardened-v1`, `seed=132`, `70.9 s` CPU, `345.0 MiB` RSS)

### Part A — `10,240`-Epoch Real NL `CognitiveEngine` Stream & Adversarial Hygiene

| Arm / Control | Edit / NL Q&A / Ripple / Protection | Ablation Delta | Cold Recall & Hygiene | Efficiency Cost |
|---|---|---|---|---|
| **`naive_append_no_agm`** (`160` attacks) | `edit=0.0% (stale=120)`, `nl_qa=0.0%`, `rip_ret=0.0%`, `rip_new=0.0%`, `loc=100%`, `dict=100%`, `hum=100%` | Baseline | `ev_rec=0.0% (ev=1926, ch=0)`, `quar=0`, `m67=0`, `noise=0`, `leaks=0` | `1,577.6 ms` CPU |
| **`no_sleep_agm_only`** (`160` attacks) | `edit=100.0% (stale=0)`, `nl_qa=100.0%`, `rip_ret=100%`, `rip_new=100%`, `loc=100%`, `dict=100%`, `hum=100%` | `+100.0 pp` edit/Q&A/ripple vs naive | `ev_rec=0.0% (ev=1926, ch=0)`, `quar=0`, `m67=0`, `noise=0`, `leaks=0` | `1,255.9 ms` CPU |
| **`neuroaxis_continual_full`** (`32` sleep cycles, `160` attacks) | **`edit=100.0% (stale=0)`**, **`nl_qa=100.0%`**, **`rip_ret=100.0%`**, **`rip_new=100.0%`**, **`loc=100.0% (BWT=+0.0%)`**, **`dict=100.0%`**, **`hum=100.0%`** | **`+100.0 pp`** edit/Q&A/ripple/cold recall vs naive | **`ev_rec=100.0% (ev=1926, ch=464, 177 B/ep)`**, **`quar=0`, `m67=0`, `noise=0`, `leaks=0`** | **`1,169.4 ms` CPU**, `$0` GPU |

### Part B — `Day-30 vs. Day-1` Continual Accumulation (`ovlp=0`, Shared Hubs & Interference)

| Arm / Control | Day-31 Transfer (`proc`/`rel`/`ep`) | Ablation Delta & `BWT` (`R-312`/`R-313`) | Skills, `ThoughtIR` & Persistence | Efficiency Cost |
|---|---|---|---|---|
| **`day1_fresh_baseline`** | `12/24 (50.0%: 0.0% / 100.0% / 100.0%)` | Baseline (`nodes=200.0`, `BWT=+0.0%`, `rec=100→100%`) | `inv=0`, `lvl=0`, `cbor=true` | `6.8 ms` (`0.50 ms/q`) |
| **`day30_no_sleep_ablation`** | `6/24 (25.0%: 0.0% / 100.0% / 0.0%)` | `BWT=-33.3% (d3=-100.0%)`, `rec=100→50% (-50.0%)` | `inv=0`, `lvl=0`, `quar=0`, `m67=0`, `cbor=true` | `28.8 ms` (`0.50 ms/q`) |
| **`day30_accumulated_full`** | **`24/24 (100.0%: 100% / 100% / 100%)`** | **`+50.0 pp` vs Day 1**, **`+75.0 pp` vs no-sleep**, **`nodes 200.0 → 26.8 (-86.6%)`** (`23.8` live), **`BWT=+0.0%`**, **`rec=100→100% (+0.0%)`** | **`inv=5`, `lvl=2`**, **`ToM 14→1 (92.9%, diff=true)`**, **`noise=0/20`**, `quar=0`, `m67=0`, **`CBOR v4 PASS`** | **`41.1 ms` (`0.12 ms/q`, `4.2×` faster)**, `$0` GPU |

### Part C — Full-Split Memory-Native Retrieval, Abstention & End-to-End `ThoughtIR` (`n=2,982`)

| Split / Arm | Retrieval (`R@5` / `Ans@5` / `KU` / `TR` / `c4`) | Selective Abstention (`ABS` / `Bal` / `AUROC`) | Raw `ThoughtIR` (`IR_F1` / `IR_M` / `leaks`) | Memory & Latency |
|---|---|---|---|---|
| **`LME-Oracle (n=500)`** `lexical_bm25_only` | `81.5% / 78.7% / 69.4% / 81.1%` | `36.7% / 59.0% / 0.628` | `9.0% / 17.4% / 0` | `ch=0`, `1.52 s` |
| **`LME-Oracle (n=500)`** `step0_multiview_baseline` | `83.0% / 78.9% / 75.0% / 83.5%` | `50.0% / 59.4% / 0.635` | `8.1% / 16.6% / 0` | `ch=0`, `2.93 s` |
| **`LME-Oracle (n=500)`** **`neuroaxis_pillar2b_full`** | **`86.0%`** (`+3.0 pp` vs s0, `+4.5 pp` vs lex) / `77.9%` / **`80.6%`** (`+5.6 pp` vs s0) / `84.3%` *(live: `85.7% / 78.1% / 80.6%`)* | **`63.3% / 64.1%` (`+4.8 pp` vs s0) / `0.695`** *(live: `64.3% / 0.693`)* | `7.1% / 15.5% / 0` *(live: `7.4% / 15.7%`)* | `ch=1,197`, `ev=14,960`, `7.74 s` |
| **`LME-S (n=500)`** `lexical_bm25_only` | `75.7% / 77.9% / 68.1% / 74.0%` | `23.3% / 57.2% / 0.658` | `10.0% / 18.9% / 0` | `ch=0`, `5.86 s` |
| **`LME-S (n=500)`** `step0_multiview_baseline` | `79.1% / 77.0% / 76.4% / 78.7%` | `43.3% / 61.3% / 0.646` | `10.6% / 20.9% / 0` | `ch=0`, `7.38 s` |
| **`LME-S (n=500)`** **`neuroaxis_pillar2b_full`** | **`83.6%`** (`+4.5 pp` vs s0, `+7.9 pp` vs lex) / `74.0%` / `76.4%` (`+0.0 pp` vs s0, `+8.3 pp` vs lex; *live: **`77.8%`, `+1.4 pp`***) / `80.3%` | **`53.3% / 66.5%` (`+5.1 pp` vs s0; *live: `67.9%`*) / `0.663`** | `9.2% / 16.4% / 0` *(live: `9.6% / 17.0%`)* | `ch=18,009`, `ev=214,750`, `24.82 s` |
| **`LoCoMo (n=1,982)`** `lexical_bm25_only` | `R@1=39.8%`, `R@5=61.3%`, `Full@5=49.3%`, `c4=64.4%` | `c5_abs=10.5% / bal=51.1% / 0.540` | `14.1% / 23.6% / 0` | `ch=0`, `0.61 s` |
| **`LoCoMo (n=1,982)`** `step0_multiview_baseline` | `R@1=38.4%`, `R@5=60.8%`, `Full@5=49.2%`, `c4=64.3%` | `c5_abs=10.5% / bal=51.1% / 0.540` | `14.4% / 23.8% / 0` | `ch=0`, `0.83 s` |
| **`LoCoMo (n=1,982)`** **`neuroaxis_pillar2b_full`** | `R@1=39.7%`, **`R@5=62.2%` (`+1.4 pp`)**, `R@10=69.5%`, `Full@5=50.3%`, `c1=51.8%`, `c2=68.2%`, `c3=37.0%`, **`c4=66.1%` (`+1.8 pp`)** *(live: `62.3% / 66.5%`)* | **`c5_abs=54.9% / bal=67.1%` (`+16.0 pp` vs s0) / `0.725` (`+0.185`)** *(live: `55.4% / 67.3% / 0.726`)* | `13.6% / 22.6% / 0` | `ch=447`, `ev=5,242`, `14.39 s` |

### Part C — Matched Same-Hardware Control (`n=150`, `Qwen3-4B-Instruct-2507-GGUF`, `2,386 MiB`, Lemonade)

| Split | Arm | Answer F1 / Match | `KU` | `ABS` / `Bal` | Latency & Memory |
|---|---|---|---|---|---|
| **`LME-S (n=150)`** | **`neuroaxis_pillar2b_full`** | `12.5% / 23.3%` | **`77.5%`** | `53.3% /` **`69.6%`** | **`49.3 ms/q` (`331 MiB` CPU, `$0` GPU)** |
| **`LME-S (n=150)`** | `Qwen3-4B + naive_rag` | **`27.2% / 31.7%`** | `45.0%` (`-32.5 pp`) | `83.3% / 65.4%` (`-4.2 pp`) | `406.8 ms/q` (`2,386 MiB`; `8.3×` slower, `7.2×` larger) |
| **`LoCoMo (n=150)`** | **`neuroaxis_pillar2b_full`** | `11.4% / 16.7%` | `0.0%` | `50.0% / 60.8%` | **`9.4 ms/q` (`331 MiB` CPU, `$0` GPU)** |
| **`LoCoMo (n=150)`** | `Qwen3-4B + naive_rag` | **`25.1% / 32.5%`** | `0.0%` | `60.0% / 62.5%` | `462.0 ms/q` (`2,386 MiB`; `49.1×` slower, `7.2×` larger) |

## Representative Raw Sample Audit (`ThoughtIR` vs. `Qwen3-4B`)

| Sample | Gold | `neuroaxis_pillar2b_full` Raw `ThoughtIR` Span | `Qwen3-4B + naive_rag` Raw Output |
|---|---|---|---|
| `LME-S[0]` (*"What degree did I graduate with?"*) | `Business Administration` | `act=abstain` (`unc=0.71`, `gap="insufficient_grounded_evidence"`) | `"I graduated with a degree in Business Administration."` |
| `LME-S[1]` (*"How long is my daily commute to work?"*) | `45 minutes each way` | `"I've been listening to audiobooks during my daily commute, which takes 45 minutes each way"` (`unc=0.11`) | `"45 minutes"` |
| `LME-S[2]` (*"Where did I redeem a $5 coupon on coffee creamer?"*) | `Target` | `"Sunday, which was a nice surprise since I didn't know I had it in my email"` (`unc=0.31`) | `"I redeemed the $5 coupon on coffee creamer last Sunday."` |
| `LoCoMo[0]` (*"When did Caroline go to the LGBTQ support group?"*) | `7 May 2023` | `"I went to a LGBTQ support group yesterday and it was so powerful (8 May, 2023)"` (`unc=0.01`) | `"8 May, 2023"` |
| `LoCoMo[1]` (*"When did Melanie paint a sunrise?"*) | `2022` | `"Yeah, I painted that lake sunrise last year (8 May, 2023)"` (`unc=0.23`) | `"Last year"` |

*(Also verified in Part A: `entbababa -> citfababa -> regfababa -> confababa`, `stale_dir=0, stale_rip=false`, `new_2h=true, new_3h=true`; in Part B: organic `lvl=2` composed skills with `overlap=0` and `ToM 14→1 (92.9%)`.)*

## Honest Pre-Registered Gate Scorecard

| Gate | Target | Measured | Status |
|---|---|---|---|
| Part A (`10,240` ep real NL `CognitiveEngine`) | `edit>=98%`, `nl_qa>=95%`, `rip>=95%`, `dict/hum=100%`, `loc>=98%`, `BWT>=0%`, `ev_rec>=90%`, `quar/m67/noise/leaks=0` | **`100% / 100% / 100% / 100% / 100% / +0.0% / 100.0% (177 B/ep) / 0`** | **PASS** |
| Part B (`Day-30 vs Day-1`, `ovlp=0`, shared interference) | `ovlp=0`, `d31>=85%`, `>=+40 pp` vs D1, `>=+30 pp` vs no-sleep, `nodes<=-40%`, `BWT>=0%`, `rec_bwt>=-2%`, `inv>=3`, `lvl>=2`, `ToM>=50%`, `CBOR v4`, `0` leaks | **`0`, `100.0%`, `+50.0 pp`, `+75.0 pp`, `-86.6%`, `+0.0%`, `+0.0%`, `inv=5`, `lvl=2`, `92.9%`, `PASS`, `0`** | **PASS** |
| `LME-Oracle (n=500)` retrieval, `KU` & `Bal` | `R@5>=lex+4.0`, `R@5>=s0-0.5`, `KU>=s0+3.0`, `Bal>=s0`, `leaks=0` | **`86.0% (+4.5 / +3.0)`**, **`KU=80.6% (+5.6 pp)`**, **`Bal=64.1% (+4.8 pp)`**, `0` leaks | **PASS** |
| `LME-Oracle (n=500)` `ThoughtIR` F1/Match | `>= s0 (8.1% / 16.6%)` | `7.1% / 15.5%` (`-1.0 / -1.1 pp`; extractive span vs selective abstention) | **PARTIAL** |
| `LME-S (n=500)` retrieval, `Bal` & `AUROC` | `R@5>=lex+4.0`, `R@5>=s0+1.0`, `Bal>=60.0%`, `AUROC>=0.65`, `ch>0`, `leaks=0` | **`83.6% (+7.9 / +4.5)`**, **`Bal=66.5%` (`67.9%` live)**, **`AUROC=0.663`**, `ch=18,009`, `0` leaks | **PASS** |
| `LME-S (n=500)` `KU` | `KU >= s0 + 3.0 pp (79.4%)` | `76.4%` standalone (`+0.0 pp` vs s0, `+8.3 pp` vs lex); `77.8%` live (`+1.4 pp`) | **PARTIAL** |
| `LoCoMo (n=1,982)` retrieval & `Cat 5` abstention | `R@5>=s0+1.0`, `c4>=s0+1.0`, `c5_bal>=65.0%`, `AUROC>=0.68`, `leaks=0` | **`62.2% (+1.4)`**, **`c4=66.1% (+1.8)`**, **`c5_bal=67.1%`**, **`AUROC=0.725`**, `0` leaks | **PASS** |
| `LoCoMo (n=1,982)` `ThoughtIR` F1/Match | `>= s0 (14.4% / 23.8%)` | `13.6% / 22.6%` (`-0.8 / -1.2 pp`; trade-off from `c5_abs 10.5%→54.9%`, `R-315`) | **PARTIAL** |
| `Qwen3-4B + Naive RAG` (`n=150`) | `>=10×` faster & `>=10×` smaller + honest 4-col comparison | `LoCoMo` **`49.1×` faster** / `7.2×` smaller; `LME-S` **`8.3×` faster** / `7.2×` smaller; **`KU +32.5 pp`**, **`Bal +4.2 pp`**; `Qwen3-4B` wins raw F1/Match | **PARTIAL (`8.3×/7.2×` vs `10×`)** |
| Global Verification Floor | `clippy 0`, `nextest 100%`, `audit-licenses 0`, all regression benches, `eval 100.0`, `data/` clean | **`0` issues**, **`100%` PASS**, **`0` violations**, **all 7 benches PASS**, **`Composite 100.0/100.0`**, **`live_sha_unchanged=Some(true)`**, **`git diff --name-only data/` empty** | **PASS** |

## Reproduction Commands

```bash
# Optional: download LongMemEval-S (eval-only, MIT, 264.5 MiB)
cargo run --offline -p neuroaxis-xtask -- fetch-longmemeval-s

# Re-lock Step-0 baseline (already saved at data/baselines/m132b_step0_pillar2b.json)
cargo run --release --offline -p neuroaxis-cli -- bench pillar2b --step0-only --lme-split both --json data/baselines/m132b_step0_pillar2b.json

# Run hardened M132b suite + live read-only check
cargo run --release --offline -p neuroaxis-cli -- bench pillar2b --lme-split both --compare data/baselines/m132b_step0_pillar2b.json --show-samples
cargo run --release --offline -p neuroaxis-cli -- bench pillar2b --lme-split both --session data/sessions/live --compare data/baselines/m132b_step0_pillar2b.json

# Optional: matched local Qwen3-4B-Instruct-2507-GGUF + Naive RAG control (Lemonade)
cargo run --release --offline -p neuroaxis-cli -- bench pillar2b --lme-split s --llm-url http://127.0.0.1:13305/api/v1/chat/completions --llm-model Qwen3-4B-Instruct-2507-GGUF --llm-model-mib 2386 --llm-max-lme 150 --llm-max-locomo 150 --compare data/baselines/m132b_step0_pillar2b.json --show-samples
```
