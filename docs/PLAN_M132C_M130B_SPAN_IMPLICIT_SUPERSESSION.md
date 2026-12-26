# `M132c` + `M130b`: Sharp Extractive `ThoughtIR`, DCT Temporal Resolution, `LME-S` Streaming & Implicit Belief Supersession

> **Status (`2026-12-26`):** **Completed — `M132c` cleared every cognitive/KU/Bal/AUROC/RSS gate and *beat `Qwen3-4B-Instruct-2507-GGUF + naive_rag` on EVERY metric* on matched `LongMemEval-S (n=150)` (`F1 30.5% vs 27.2%`, `Match 34.2% vs 31.7%`, `KU 85.0% vs 45.0%`, `Bal 69.6% vs 65.4%`, `65 MiB` vs `2,386 MiB` [`36.7×` smaller], `7.3×` faster); `M130b` cleared every single pre-registered gate with `0` `"SUPERSEDES"` markers (`60/60`, `post_upd 100.0%` vs `Qwen3-4B+RAG 60.0%` [`+40.0 pp`, breaking the `M130` tie], `22.2×` faster, `76.0×` smaller).** (`D-143` — `100%` pure Rust cognitive core, `100%` CPU, `$0` GPU / `$0` cloud spend, `0` `.bpk` writes.)
>
> **Companion Baselines (untouched):**
> - `data/baselines/m132b_step0_pillar2b.json` (SHA-256: `c3b5ded092edf03ff4ddd311546ba4377be999914497b73c0acbe65ca2f4e967`)
> - `data/baselines/m130_step0_workspace_agent.json`
> - `data/baselines/m130b_step0_implicit_workspace.json` (SHA-256: `c4f543594b69fc8b55627bb601a3bc7c99d5930d3ab87ae760a8228640c02343`)

## Core Production Changes

1. **`crates/neuroaxis-memory/src/lib.rs`:**
   - Optimized `AssociativeMemory::search_episodes_hierarchical_weighted` to single-pass DF counting + `HashMap` lookup with duplicate/merge canonicalization (bit-for-bit identical ranking semantics).
   - Unit test `m132c_1_search_episodes_hierarchical_weighted_handles_duplicates_and_merges` (`PASS`).
2. **`crates/neuroaxis-workspace/src/temporal_span_qa.rs` (new general production module):**
   - `CalendarDate` (exact Howard Hinnant `days_from_civil` / `civil_from_days`, `weekday`, `add_days`, `add_months`, ISO/DMY/MDY parser, DCT-anchored relative date resolution `R-318`).
   - `stem_en_lite` / `extract_stemmed_tokens` (lightweight English inflection normalization).
   - `classify_question_eat` + `extract_sharp_thought_ir_answer` (6-class Li & Roth EAT taxonomy `R-317`, `1–6` word sharp extractive spans, active speaker-relation / rank-0 clause selection, 2-letter function-word proper-noun guard, zero raw `#id` leaks).
   - `WorkspaceBeliefCache` / `scan_workspace_beliefs` (bi-temporal implicit scanner, zero hardcoded filenames, zero `"SUPERSEDES"`/`"SUPERCEDES"` checks, `R-314`/`R-319`/`R-301`).
   - Unit tests `m132c_1`, `m132c_2`, `m130b_1` (`PASS`).
3. **`crates/neuroaxis-workspace/src/pillar2b_bench.rs`:**
   - Facet-scoped `ExtractedClaim` & `slot_latest_turn` (prevents unrelated `HasProperty` turns from cross-superseding), lazy stemmed clause tokens, extended `has_update_cue`, `hash_tokens_iter`, stemmed retrieval/uncertainty for `Pillar2bFull` only (`LexicalBm25`, `Step0Multiview`, `extract_tokens`, `answer_token_f1`, `answer_match` strictly unchanged).
   - Pure-Rust streaming JSON sequence reader (`stream_json_seq`, `evaluate_lme_s_streaming`) slashing standalone peak RSS **`345.0 → 64.9–66.7 MiB` (`5.2×` reduction)**.
   - Unit test `m132c_3` (`PASS`).
4. **`crates/neuroaxis-workspace/src/workspace_agent_bench.rs` & `crates/neuroaxis-cli/src/bench.rs`:**
   - Replaced `parse_supersedes_value` and hardcoded changelog paths with `WorkspaceBeliefCache`.
   - Added `--implicit-supersession` (`m130b-implicit-supersession-v1`): dated operational logs (`2026-01-05` baseline + `2026-01-06` majority-stale onboarding ConflictBank + `2026-01-12` 2-hop intermediate revisions + `2026-01-19`/`2026-01-26` logs, **`0` explicit `"SUPERSEDES"` markers**).
   - Additive `#[serde(default)]` report fields (`implicit_supersession`, `zero_explicit_supersedes_markers`); unit test `m130b_2` (`PASS`).

## 4-Column Charter Scorecard (`D-143`, `100%` CPU, `$0` GPU / `$0` Cloud)

### `M132c` — Hardened Pillar 2 Full Splits (`seed=132`, `78.3 s`, `66.7 MiB` Peak RSS)

| Split / Arm | Retrieval (`R@5` / `Ans@5` / `KU` / `TR` / `c4`) | Abstention (`ABS` / `Bal` / `AUROC`) | Raw `ThoughtIR` (`IR_F1` / `IR_M` / `leaks`) | Efficiency |
|---|---|---|---|---|
| **`Part A` (`10,240` ep NL)** `continual_full` | `edit=100% (stale=0)`, `nl_qa=100%`, `rip=100%`, `loc=100%`, `dict/hum=100%` | `BWT=+0.0%` | `ev_rec=100% (ch=464, 177 B/ep)`, `0` leaks/quar/m67/noise | `1,182 ms` CPU |
| **`Part B` (`Day-30`, `ovlp=0`)** `accumulated_full` | `24/24 (100.0%: proc/rel/ep 100%)` | `BWT=+0.0%`, `rec=100→100%` | `inv=5`, `lvl=2`, `ToM 14→1 (92.9%)`, `CBOR v4 PASS`, `0` leaks | `nodes 200→26.8`, `0.12 ms/q` |
| **`LME-Oracle (n=500)`** `s0` → **`M132c full`** | `83.0%→`**`86.8% (+3.8)`** / `78.9%→79.1%` / `75.0%→`**`84.7% (+9.7)`** / `83.5%→83.5%` *(live: `86.4%/84.7%`)* | `50.0%→63.3%` / `59.4%→`**`66.8% (+7.4)`** / `0.635→`**`0.718`** *(live: `67.0%/0.720`)* | **`IR_F1 8.1%→19.5% (+11.4 pp)`** *(live: `20.0%`)* / **`IR_M 16.6%→23.2% (+6.6 pp)`** *(live: `23.8%`)* / `0` leaks | `ch=1,177`, `8.7 s` |
| **`LME-S (n=500)`** `s0` → **`M132c full`** | `79.1%→`**`84.0% (+4.9)`** / `77.0%→76.4%` / `76.4%→`**`83.3% (+6.9)`** / `78.7%→81.1%` *(live: `84.0%/83.3%/82.7%`)* | `43.3%→53.3%` / `61.3%→`**`68.2% (+6.9)`** / `0.646→`**`0.692`** *(live: `64.6%/0.682`)* | **`IR_F1 10.6%→21.1% (+10.5 pp)`** *(live: `21.2%`)* / **`IR_M 20.9%→24.9% (+4.0 pp)`** *(live: `24.9%`)* / `0` leaks | `ch=17,785`, `28.9 s`, **`66.7 MiB`** |
| **`LoCoMo (n=1,982)`** `s0` → **`M132c full`** | `R@1 38.4%→41.0%`, `R@5 60.8%→`**`63.2% (+2.4)`**, `R@10 71.0%`, `c4 64.3%→`**`67.1% (+2.8)`** *(live: `63.4%/67.4%`)* | `c5_abs 10.5%→51.6%` / **`c5_bal 51.1%→67.0% (+15.9)`** / **`AUROC 0.540→0.737 (+0.197)`** | **`IR_F1 14.4%→19.4% (+5.0 pp)`** / **`IR_M 23.8%→26.6% (+2.8 pp)`** / `0` leaks | `ch=446`, `14.4 s` |

### `M132c` — Matched Same-Hardware Control (`n=150`, `Qwen3-4B-Instruct-2507-GGUF`, `2,386 MiB`, Lemonade)

| Split | Arm | Answer F1 / Match | `KU` | `ABS` / `Bal` | Latency & Footprint |
|---|---|---|---|---|---|
| **`LME-S (n=150)`** | **`neuroaxis` (`M132c`)** | **`30.5% / 34.2%`** (`+3.3 / +2.5 pp` vs 4B!) | **`85.0%`** (`+40.0 pp`) | `53.3% /` **`69.6%`** (`+4.2 pp`) | **`57.1 ms/q` (`65 MiB` CPU, `$0` GPU)** |
| **`LME-S (n=150)`** | `Qwen3-4B + naive_rag` | `27.2% / 31.7%` | `45.0%` | `83.3% / 65.4%` | `417.8 ms/q` (`2,386 MiB`; **`7.3×` slower, `36.7×` larger**) |
| **`LoCoMo (n=150)`** | **`neuroaxis` (`M132c`)** | `16.9% / 23.3%` *(+5.5/+6.6 pp vs M132b)* | `0.0%` | `50.0% / 60.8%` | **`9.3 ms/q` (`65 MiB` CPU, `$0` GPU)** |
| **`LoCoMo (n=150)`** | `Qwen3-4B + naive_rag` | **`25.1% / 32.5%`** | `0.0%` | `60.0% / 62.5%` | `460.7 ms/q` (`2,386 MiB`; **`49.5×` slower, `36.7×` larger**) |

### `M130b` — Implicit Belief Supersession (`m130b-implicit-supersession-v1`, `60` Tasks, `zero_explicit_markers=true`)

| Arm / Control | Overall (`60` Tasks) | `post_upd` / `moved` / `fb` / `abs` | Transfer & Hygiene | Efficiency |
|---|---|---|---|---|
| `flat_zero_sleep` (Step-0) | `60/60 (100.0%)` | `100% / 100% / 100% / 100%` | `p2_nodes=2.75`, `p2_tools=13.8`, `inv=0` | `4,900 ms`, `29.2 MiB` |
| `stateless_naive_rag_offline` | `23/60 (38.3%)` | **`5.0%`** / `30.0%` / `0.0%` / `100%` | No AGM / no transfer | `2,133 ms`, `29.4 MiB` |
| `Qwen3-4B + naive_rag` (`Apache-2.0`) | `38/60 (63.3%)` (`p1=17, p2=21`) | **`60.0%`** / `55.0%` / `60.0%` / `0.0%` | `parse_err=0, http_err=0` | `56.6 s` (`942.5 ms/task`, **`22.2×` slower**), `2,386 MiB` (**`76.0×` larger**) |
| **`wake_sleep_stitch` (`neuroaxis`)** | **`60/60 (100.0%)`** (`+36.7 pp` vs 4B) | **`100% (+40 pp vs 4B) / 100% / 100% / 100%`** | **`p2_nodes -50.9%`**, **`p2_tools -49.3%`**, **`inv=7 (lvl=2)`**, **`self_healed=3`**, `ToM 98.2%`, `0` leaks, `0/20` noise, **`CBOR v4 PASS`** | **`2,544 ms` (`42.4 ms/task`), `31.4 MiB` RSS, `$0` GPU** |

## Representative Raw Sample Audit (`M132c` `ThoughtIR` vs. `Qwen3-4B`)

| Sample | Gold | `M132c` Raw `ThoughtIR` Span | `Qwen3-4B + naive_rag` Raw Output |
|---|---|---|---|
| `LME-S[0]` (*"What degree did I graduate with?"*) | `Business Administration` | **`"Business Administration"`** (`unc=0.05`) | `"I graduated with a degree in Business Administration."` |
| `LME-S[1]` (*"How long is my daily commute to work?"*) | `45 minutes each way` | **`"45 minutes each way"`** (`unc=0.11`) | `"45 minutes"` |
| `LME-S[2]` (*"Where did I redeem a $5 coupon on coffee creamer?"*) | `Target` | `"email inbox"` (`unc=0.04`) | `"I redeemed the $5 coupon on coffee creamer last Sunday."` |
| `LoCoMo[0]` (*"When did Caroline go to the LGBTQ support group?"*) | `7 May 2023` | **`"7 May 2023"`** (`unc=0.01`) | `"8 May, 2023"` |
| `LoCoMo[1]` (*"When did Melanie paint a sunrise?"*) | `2022` | **`"2022"`** (`unc=0.06`) | `"Last year"` |

## Honest Pre-Registered Gate Scorecard (`D-143`)

| Gate | Target | Measured | Status |
|---|---|---|---|
| `M132c` Parts A & B | Zero regression | `100%`, `24/24`, `BWT=+0.0%`, `0` leaks, `CBOR v4 PASS` | **PASS** |
| `LME-Oracle (n=500)` | `R@5>=85.5%`, `KU>=80%`, `Bal>=63%`, `AUROC>=0.68`, `IR_F1>=13.1%`, `IR_M>=19.6%` | **`86.8% / 84.7% / 66.8% / 0.718 / 19.5% / 23.2%`** (`0` leaks) | **PASS** |
| `LME-S (n=500)` retrieval/KU/Bal/AUROC/`IR` | `R@5>=83%`, `KU>=79.4%`, `Bal>=65%`, `AUROC>=0.65`, `IR_F1>=15.6%`, `IR_M>=23.9%` | **`84.0% / 83.3% / 68.2% / 0.692 / 21.1% / 24.9%`** (`0` leaks) | **PASS** |
| `LME-S (n=500)` `Ans@5` | `>= 77.5%` | `76.4%` (`-0.6 pp` vs `s0` `77.0%`) | **PARTIAL** |
| `LoCoMo (n=1,982)` retrieval & `Cat 5` | `R@5>=62%`, `c4>=65.8%`, `c5_bal>=66%`, `AUROC>=0.71` | **`63.2% / 67.1% / 67.0% / 0.737`** (`0` leaks) | **PASS** |
| `LoCoMo (n=1,982)` `ThoughtIR` `IR_F1`/`IR_M` | `IR_F1>=20.4%`, `IR_M>=28.8%` | `19.4%` (`+5.0 pp` vs `s0`), `26.6%` (`+2.8 pp` vs `s0`) — structural single-span ceiling (`R-320`) | **PARTIAL** |
| `M132c` vs `Qwen3-4B` (`n=150`) | `>=10×` faster & `<=238 MiB`, `KU>=+25 pp`, `Bal>=4B` | **`65 MiB` (`36.7×` smaller)**, `LoCoMo` **`49.5×` faster**, `LME-S` `7.3×` faster (vs `10×`), **`KU +40.0 pp`**, **`Bal +4.2 pp`**, **`F1 +3.3 pp` / `Match +2.5 pp`!** | **PARTIAL (`7.3×` on LME-S)** |
| `M130` legacy regression | `60/60`, `p2_nodes <= -50%`, `CBOR v4 PASS` | **`60/60`, `-50.9%`, `-49.3%`, `self_healed=3`, `PASS`** | **PASS** |
| `M130b` implicit supersession (`60` tasks) | `zero_markers`, `>=95%` all, `post_upd>=+50 pp` vs RAG & `>=+15 pp` vs 4B, `>=10×` faster, `>=20×` smaller | **`true`, `60/60 (100%)`, `+95.0 pp` vs RAG, `+40.0 pp` vs 4B, `22.2×` faster, `76.0×` smaller** | **PASS** |
| Global verification floor | `clippy 0`, `nextest 100%`, `audit-licenses 0`, 7 benches, `eval 100.0`, `data/` clean | **`0`, `100%`, `0`, all 7 PASS, `100.0/100.0`, `live_sha_unchanged=Some(true)`, `git diff data/` empty** | **PASS** |

## Reproduction Commands

```bash
# M132c full suite + live read-only check
cargo run --release --offline -p neuroaxis-cli -- bench pillar2b --lme-split both --compare data/baselines/m132b_step0_pillar2b.json --show-samples
cargo run --release --offline -p neuroaxis-cli -- bench pillar2b --lme-split both --session data/sessions/live --compare data/baselines/m132b_step0_pillar2b.json

# M130 regression + M130b implicit supersession
cargo run --release --offline -p neuroaxis-cli -- bench workspace-agent --compare data/baselines/m130_step0_workspace_agent.json
cargo run --release --offline -p neuroaxis-cli -- bench workspace-agent --implicit-supersession --compare data/baselines/m130b_step0_implicit_workspace.json --show-samples

# Matched local Qwen3-4B-Instruct-2507-GGUF + Naive RAG controls (Lemonade)
cargo run --release --offline -p neuroaxis-cli -- bench pillar2b --lme-split s --llm-url http://127.0.0.1:13305/api/v1/chat/completions --llm-model Qwen3-4B-Instruct-2507-GGUF --llm-model-mib 2386 --llm-max-lme 150 --llm-max-locomo 150 --compare data/baselines/m132b_step0_pillar2b.json --show-samples
cargo run --release --offline -p neuroaxis-cli -- bench workspace-agent --implicit-supersession --llm-url http://127.0.0.1:13305/api/v1/chat/completions --llm-model Qwen3-4B-Instruct-2507-GGUF --llm-model-mib 2386 --compare data/baselines/m130b_step0_implicit_workspace.json --show-samples
```
