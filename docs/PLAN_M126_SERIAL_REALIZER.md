# `M126`: Option 1 — Dedicated `136.5M` Serial `ThoughtIR → Text` Neural Realizer *(Active Stage A — Step 0 Complete; Feeds `M134` Unified Broca & Legacy Vocoder Sunset)*

> **Status (Completed 2026-12-28, `D-158`):** **ALL 12/12 pre-registered `M126-5` gates PASS — ready for Stage B (`M134`).** `ThoughtRealizerPrefixLM` (`136.5M`, Space-Decoupled `16,384` BPE, Content-Given Stage-1 `val_loss=1.4245`, `Qwen3-14B` distilled + balanced Stage-2 `v5` frozen spherical `ABTT k=2` `val_loss=0.1239`, five-nines PyTorch↔Burn parity, Levelt `k=1` deterministic repair, AVX2-FMA fused 16-core `CpuQ8`): **`faithful=39/40 (97.5%)`**, **`fluent_faithful=39/40 (97.5%)`**, `pol=15/15 (inv=0)`, `gib=0`, `extra_ent=0`, **`CF-Parity=100%/100% (0.00pp, 0 overrides)`**, **`Jabber-Parity=100% (20/20)`**, `tom_prose_comp=77.8%`, **`147.0 MiB` (`0.0 MiB` VRAM)**, **`143.4 ms/sent`**, `zero_mem_writes=true`. Staged at `data/checkpoints_m126_realizer/thought_realizer_136m.bpk` (legacy vocoders remain intact until `M134-4`).
> - **Active output path today:** **`ThoughtIR`-first default** in `chat` (and `mcp`) with an optional **generic loopback OpenAI-compatible endpoint** (`--broca-url <LOCAL_URL> --broca-model <MODEL>`, `NEUROAXIS_BROCA_URL` / `NEUROAXIS_BROCA_MODEL`, or live `/broca <URL> [MODEL]` / `/broca off` in `chat`; works with Lemonade, llama.cpp, Ollama, vLLM, or Unix sockets).
> - **Continual Progression (`M126` → `M134`):**
>   1. **Stage A (`M126-1` .. `M126-5`, this document):** Train/distill `ThoughtRealizerPrefixLM` (`136.5M` primary + `58.7M` pilot) on `(ThoughtIR → fluent prose)` and prove prose parity/superiority over Option 2 (`Qwen3-4B-Instruct-2507-GGUF`) on `m126-realizer-v1`.
>   2. **Stage B ([`docs/PLAN_M134_BRAIN_CODE_AND_VOCODER_SUNSET.md`](PLAN_M134_BRAIN_CODE_AND_VOCODER_SUNSET.md), `M134-0` .. `M134-4`):** Add brain-like code perception (**Language-Zero Structural Eye** + optional open-book graph/LSP tool), wire `JEPA-2` + `M62`/`M63` into the edit-compile-test loop emitting localized `CodeEditIR`, extend this **same `136.5M` `ThoughtRealizerPrefixLM`** with a Process-6 `(CodeEditIR → localized code hunk)` SFT slice (`M134-3`), and **physically delete** legacy `BD3-LM` `TextVocoder` and `CodeVocoder` (`~522.8 MiB` `.bpk` weights + diffusion modules) once every gate passes (`M134-4`).
>
> **Goal:** Replace both the temporary Option 2 research bridge (`Qwen3-4B-Instruct-2507-GGUF`, `2,560 MiB`) and the legacy parallel-diffusion `BD3-LM` vocoders with **one** pure-Rust `Burn` dedicated `136.5M` serial Prefix-LM (`ThoughtRealizerPrefixLM`) that hot-swaps behind `ThoughtIrRealizer` (`ThoughtRealizerBackend::DedicatedNeuralRealizer`, `TalkerSource::NativeVocoder`, Invariant 5) with **zero cognitive core changes**, **zero memory writes**, **`<= 600 MiB` RAM/VRAM**, and **`< 150 ms`/sentence** on Strix Halo.
>
> **Architecture & Lineage Decisions (Confirmed 2026-12-25):**
> - **Option 2 Reference & Distillation Teacher:** `Qwen3-4B-Instruct-2507-GGUF` (`Apache-2.0`, non-thinking, `2.5 GB` `Q4_K_M`, `Synthetic-distillable` per [DATA_LICENSES.md](DATA_LICENSES.md) §1). Gemma explicitly excluded (custom Gemma ToU).
> - **Option 1 Primary Architecture:** **`ThoughtRealizerPrefixLM` (`136.5M` params)** + **`65M` fast-pilot profile** for local `rocm-dev` pre-flight validation.
> - **Deployment:** **Hybrid GPU `F16`/`BF16` (`~290 MiB`) + CPU `Q8_0` `i8` fallback (`~170 MiB`, `0` VRAM)** — both well inside the `<= 600 MiB` budget.

---

## 1. Step-0 Option 2 Baseline (`Qwen3-4B-Instruct-2507-GGUF`)

Measured via `neuroaxis-cli bench realizer` on the deterministic 40-case held-out suite `m126-realizer-v1` (strictly disjoint from `dialogue_open_suite.json`, including real `M125-5` organic L2 skill unfolding and `M125-6` organic relational predicate derivations). Full JSON persisted at [`data/baselines/m126_step0_option2_realizer.json`](../data/baselines/m126_step0_option2_realizer.json).

### 1.1 4-Column Evaluation Charter Scorecard ([EVAL_CHARTER.md](EVAL_CHARTER.md), Pillar 5)

| External Blind / Held-Out Score | Ablation Control Delta | Raw `ThoughtIR` vs. Realized Prose | Efficiency Cost |
|---|---|---|---|
| `m126-realizer-v1` (`n=40`, EN/PT/ES/DE, 7 categories): **faithful `29/40 (72.5%)`**, **fluent_faithful `23/40 (57.5%)`**, **pol `11/15 (73.3%, inv=4)`**, **verbatim spans `99/105 (94.3%)`**, `distinct_2 = 0.7706` | `zero_mem_writes = true`, `fallback = 0`, `err = 0`; vs. `DebugSexpr` (offline no-LLM control: `0` prose) | **Brain-only `ThoughtIR`:** **`0` raw unnamed `#id` leaks**, `tom_pairs = 2`, **`tom_ir_comp = 86.1%`**, `mean_nodes = 4.88` · **Realizer-only Prose:** `extra_ent = 3` (all DE), `gib = 1` (DE), `degen = 6`, **`tom_prose_comp = 81.2%`** | `model_size = 2,560 MiB` (`Q4_K_M`, ROCm GPU via Lemonade); **`mean = 257.1 ms`**, `p50 = 222.0 ms`, `p95 = 481.7 ms`, **`ms/sent = 201.6 ms`** (`11.8 s` total) |

### 1.2 Breakdown by Language & Category

| Slice | `n` | Faithful | Fluent Faithful | Polarity | Extra Ent | Gibberish | Mean Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| `en` | 15 | `14/15` | `9/15` | `6/6` | 0 | 0 | `257.7 ms` |
| `pt` | 9 | `6/9` | `6/9` | `2/4` | 0 | 0 | `226.7 ms` |
| `es` | 7 | `5/7` | `5/7` | `1/2` | 0 | 0 | `252.1 ms` |
| `de` | 9 | `4/9` | `3/9` | `2/3` | 3 | 1 | `290.5 ms` |
| `abstraction_l2_plan` | 6 | `6/6` | `4/6` | `—` | 0 | 0 | `283.4 ms` |
| `causal_and_conditional` | 6 | `6/6` | `6/6` | `—` | 0 | 0 | `207.1 ms` |
| `compare_and_reconcile` | 6 | `2/6` | `0/6` | `—` | 0 | 0 | `226.6 ms` |
| `episodic_social_affect` | 4 | `3/4` | `3/4` | `1/1` | 1 | 0 | `213.9 ms` |
| `epistemic_abstain_clarify` | 4 | `3/4` | `3/4` | `—` | 1 | 1 | `353.9 ms` |
| `relational_derivation` | 6 | `5/6` | `3/6` | `6/6` | 1 | 0 | `375.0 ms` |
| `verify_polarity` | 8 | `4/8` | `4/8` | `4/8` | 0 | 0 | `182.5 ms` |

### 1.3 Representative Raw Option 2 Samples & Root-Cause Findings

- **Clean faithful outputs:**
  - `l2_plan_en_tom_informed`: `"stage transfer"` (`61.0 ms`, vs. `448.2 ms` unfolded — `81.2%` prose compression)
  - `rel_l2_en_tom_informed`: `"Yes, the nested path valve hub."` (`185.1 ms`)
  - `rel_chain_pt`: `"Sim, a valvula está localizada em tubo e o tubo é parte de motor."` (`389.7 ms`)
  - `vp_en_pos`: `"Yes, feldspar is silicate."` | `vp_en_neg`: `"No, pyrite is not gold."` | `vp_es_pos`: `"Sí, marmol es roca."` | `vp_de_pos`: `"Ja, Granit ist Gestein."`
  - `cau_en`: `"Yes, drought causes crop failure."` | `cau_pt`: `"Sim, a geada causou a colheita perdida."` | `cau_es`: `"Sí, la sequia causa incendio."` | `cau_de`: `"Ja, Frost führt zu Eis."`
  - `abs_en`: `"Yes, the truth is unknown due to missing evidence."` | `teach_pt`: `"Sim, aprendi cobalto como metal."`
- **Real Option 2 (`Qwen3-4B-Instruct-2507`) failure modes that `M126` Option 1 directly eliminates:**
  1. **Prompt-induced leading `"Yes"/"Sim"/"Sí"/"Ja"` bleed** on declarative/causal/episodic outputs (caused by mentioning `"Yes"/"No"` in the shared system prompt).
  2. **Negative-lead affirmative copula contradictions (3/4 non-EN `verify_polarity` + `rec_de`):**
     - `vp_pt_neg`: `"Não, quartzo é metal."` *(missing `não` before `é`)*
     - `vp_es_neg`: `"No, el cobre es madera."` *(missing `no` before `es`)*
     - `vp_de_neg`: `"Nein, kupfer ist holz."` *(missing `nicht`)*
     - `rec_de`: `"Ja, der Wal ist ein Fisch. Der Wal ist ein Tier."` *(flipped `:pol false` on `fisch`)*
  3. **Dropped second entity in `compare` (4/4):** `cmp_en` (`"Yes, cedar is a conifer."`, dropped `spruce`), `cmp_pt` (dropped `pinheiro` + accented `árvore` vs `arvore`), `cmp_es` (dropped `pino` + accented `árbol` vs `arbol`), `cmp_de` (dropped `tanne`).
  4. **Repetition on deep unfolded trees (`degen=6`):** `l2_plan_en_pre`/`uninf` duplicated 3-step verb sequences; `rel_l2_en_pre`/`uninf` repeated `"is located in the"` / `"and is part of the"`.
  5. **Bare telegraphic outputs on `Sequence`/`Conditional`:** `l2_plan_pt` (`"Buscar limpar abrir montar"`), `epi_en` (`"Yes lantern harbor"`).
- **German verifier false positives noted (`3/40 = 7.5%`, left unmodified in Step 0):**
  - `rel_chain_de`: `[Gehäuses]` (genitive inflection of grounded `gehäuse`).
  - `aff_de`: `[Unsicherheit]` (German capitalized common noun `"uncertainty"`).
  - `clr_de`: `[Zielsetzung]` (German noun paraphrase absent from `surface_lexicon.tsv`).

---

## 2. Target Architecture — `ThoughtRealizerPrefixLM` (`136.5M` Primary + `65M` Pilot)

A **unified, pure-Rust `Burn` Prefix-LM transformer** specifically engineered for **bidirectional comprehension of structured `ThoughtIR` trees + crisp 1D serial causal generation of target prose** (zero trivia, zero reasoning, pure phrasing & grammar).

### 2.1 Hyperparameters & Exact Parameter Breakdown

| Field | `Pilot65M` (local `rocm-dev` pre-flight) | `Primary136M` (target default) |
|---|---:|---:|
| `vocab_size` (tied `ByteBpeTokenizer`) | `16,384` | `16,384` |
| `d_model` | `512` | `768` |
| `n_layers` | `16` | `18` |
| `n_heads` (query) | `8` | `12` |
| `n_kv_heads` (GQA) | `4` | `4` |
| `head_dim` | `64` | `64` |
| `d_ff` (SwiGLU `gate`/`up`/`down`) | `1,536` | `2,304` |
| Norm & Position | Pre-`RMSNorm`, 1D-`RoPE` (`theta = 10_000`) | Pre-`RMSNorm`, 1D-`RoPE` (`theta = 10_000`) |
| `max_seq_len` (prefix + output) | `512` prose / `2,048` code & long IR (`0` extra params) | `512` prose / `2,048` code & long IR (`0` extra params) |
| Optional Language/Code LoRA Pack (`r=16`, 7 projs) | `2,293,760` (`4.38 MiB` `F16`) | `4,128,768` (`7.88 MiB` `F16` / `3.94 MiB` `Q8`, `r=8`: `3.94 MiB` `F16`) |
| Attention mask | Bidirectional `<ir>...</ir>`, causal `<out>...</out>` | Bidirectional `<ir>...</ir>`, causal `<out>...</out>` |
| Tied embedding / `lm_head` | `8,388,608` | `12,582,912` |
| Per-layer attention (`Q + K + V + O`) | `786,432` | `1,179,648` |
| Per-layer SwiGLU MLP (`3 × d × d_ff`) | `2,359,296` | `5,308,416` |
| Per-layer 2× `RMSNorm` | `1,024` | `1,536` |
| Total per layer | `3,146,752` | `6,489,600` |
| All layers + final `RMSNorm` | `50,348,544` | `116,813,568` *(+ tied proj = **`136,474,368`**, wait: exact check below)* |

Exact `Primary136M` total (with `d=768, L=18, n_heads=12, n_kv_heads=4, d_ff=2304, V=16384`):
- Embeddings (tied with `lm_head`): `16,384 × 768 = 12,582,912`
- Per-layer `Q` (`768×768 = 589,824`) + `K` (`768×256 = 196,608`) + `V` (`768×256 = 196,608`) + `O` (`768×768 = 589,824`) = `1,572,864`
- Per-layer SwiGLU `gate+up+down` (`3 × 768 × 2,304`) = `5,308,416`
- Per-layer 2× `RMSNorm` = `1,536`
- Total per layer = `6,882,816`
- `18` layers = `123,890,688` + final `RMSNorm` (`768`) + tied embed (`12,582,912`) = **`136,474,368` params (`136.5M`)**.

Exact `Pilot65M` total (with `d=512, L=16, n_heads=8, n_kv_heads=4, d_ff=1536, V=16384`):
- Embeddings (tied): `16,384 × 512 = 8,388,608`
- Per-layer `Q+K+V+O`: `2×262,144 + 2×131,072 = 786,432`
- Per-layer SwiGLU: `3 × 512 × 1,536 = 2,359,296`
- Per-layer 2× `RMSNorm`: `1,024`
- Total per layer = `3,146,752`
- `16` layers = `50,348,032` + final `RMSNorm` (`512`) + tied embed (`8,388,608`) = **`58,737,152` params (`58.7M`)**.

### 2.2 Sequence Format, Loss Masking & KV-Cache Decoding

```text
Prefix (bidirectional attention, loss masked = 0):
  <bos> <ir> (thought :v 1 :act ... :lang "en" :verbatim (...) ...) </ir>

Target (causal attention, cross-entropy loss ONLY on these tokens):
  <out> natural target-language prose here <eos>
```

- **Fresh Polyglot Text + Code `ByteBpeTokenizer` (`data/checkpoints_m126_realizer/thought_realizer_bpe.json`, `V = 16,384`):** Because legacy `TextVocoder`/`CodeVocoder` will be retired in `M134-4` (zero retrocompatibility lock-in), build a fresh `16,384`-vocab invertible byte-level UTF-8 BPE balanced across multilingual text (`EN`/`PT`/`ES`/`DE` + raw UTF-8 byte fallback = **`0` `<unk>` on any human script**, including Cyrillic/CJK/Arabic), polyglot code whitespace/operators (`"    "`, `"        "`, `"::"`, `"->"`, `"=>"`, `"!=="`), and dedicated structural token IDs (`<bos>`, `<eos>`, `<pad>`, `<ir>`, `</ir>`, `<out>`).
- **Dynamic `max_seq_len` (`512` → `2,048`, `0` extra parameters):** 1D-`RoPE` supports up to `2,048` tokens out of the box—Stage-1/2 prose trains at `512` (`9.0 MiB` `F16` KV cache) for maximum throughput on Strix Halo, while `M134-3` code-hunk + Plane-3 local context SFT runs at `1,536–2,048` (`36.0 MiB` `F16` KV cache, total resident still `~296 MiB` `<= 600 MiB`).
- **2-Tier Realistic Strix Halo Scaling (Frozen `136.5M` Trunk + Deterministic `~4–8 MiB` LoRA Language Packs):**
  1. **Tier 1 — Shared `136.5M` Core Trunk (trained once overnight, `~10–15 h` local `8060S` BF16 or `~3–4 h` Colab A100 + `~2–3 h` local SFT):** Covers the **4 core human languages** (`EN`, `PT`, `ES`, `DE`) and, once `M134-3` runs, **5–6 core programming families** (`Rust`, `Python`, `TypeScript/JS`, `Go`, `C/C++`, `SQL/Bash`).
  2. **Tier 2 — On-Demand Per-Language / Per-DSL LoRA Packs (`train realizer-lang --lang <TAG>`, `~20–40 min` local Strix Halo, `< 3 GiB` VRAM):** Freezes `100%` of `thought_realizer_136m.bpk` (zero catastrophic forgetting) and trains a low-rank `r = 8..16` adapter across `Q/K/V/O + gate/up/down` (`2.06M–4.13M` params = **`3.94–7.88 MiB` `F16`**) on `15k–30k` faithfulness-filtered `(ThoughtIR/CodeEditIR → target)` pairs. Because every IR header carries an explicit `:lang "<tag>"` / `:code-lang "<tag>"`, `DedicatedNeuralRealizer` selects the matching `realizer_lora_<tag>.bpk` deterministically with zero router uncertainty.
- **Decoding:**
  1. Single parallel prefill pass over the `<ir>...</ir>` prefix tokens, populating GQA KV cache (`n_kv_heads = 4`, tiny footprint: `~4 MiB` at `seq=512`).
  2. Greedy (`k = 0`, `temp = 0.0`) serial autoregressive token-by-token generation until `<eos>` or `max_tokens`.
  3. Built-in `verify_realization_faithfulness` gate: if `k = 0` triggers a faithfulness warning (polarity flip, missing verbatim span, or extra entity), run **one** bounded retry (`k = 1`, `temp = 0.35`, fixed seed) and keep the higher-scoring candidate (fallback to `k = 0` with visible warning if still flagged).

### 2.3 Memory & Latency Budget (Strix Halo)

| Deployment Mode | Weight Storage | KV Cache (`seq=512`, `GQA=4`) | Total Resident | Expected `ms`/sentence | Gate |
|---|---:|---:|---:|---:|---|
| **GPU `F16`/`BF16` (`wgpu`/`ROCm`, primary)** | `260.3 MiB` | `~9 MiB` | **`~290 MiB` VRAM** | `~50–90 ms` (`~20–30 tok/s × 15–20 tok` + prefill) | **`<= 600 MiB`, `< 150 ms`** |
| **CPU `Q8_0` `i8` fallback (`flex`/SIMD)** | `130.2 MiB` | `~18 MiB` (FP32) | **`~170 MiB` RAM (`0` VRAM)** | `~110–145 ms` (short clauses) | **`<= 600 MiB`, `< 150 ms`** |
| *Compare: Option 2 `Qwen3-4B-Instruct-2507`* | *`2,560 MiB`* | *dynamic* | *`2,560+ MiB`* | *`201.6 ms/sent`* | *Baseline* |

### 2.4 Hot-Swap Contract (`ThoughtIrRealizer`, Invariant 5)

- Implement `DedicatedNeuralRealizer` in `crates/neuroaxis-workspace/src/dedicated_realizer.rs`:
  - `fn name(&self) -> &str { "dedicated_prefix_lm_realizer_m126" }`
  - `fn backend_kind(&self) -> ThoughtRealizerBackend { ThoughtRealizerBackend::DedicatedNeuralRealizer }`
  - `fn realize(&self, ir: &ThoughtIR) -> Result<RealizedUtterance, WorkspaceError>`
- `ThoughtIrRoutedDecoder::on_routed` (`crates/neuroaxis-workspace/src/thought_realizer.rs:641`) **already** maps `ThoughtRealizerBackend::DedicatedNeuralRealizer -> TalkerSource::NativeVocoder` — zero changes to the cognitive core, `JEPA-2`, `AssociativeMemory`, or `output_router_512d.bpk`.

---

## 3. Permissive + Disclosed `Synthetic-distillable` Data & Anti-Fact-Memorization Pipeline (`R-239`, `R-347`)

> **Boundary Rule (Language Traits Only, `0%` Concept/World Knowledge):**
> - **Retain (genuine language traits):** lexical gender/agreement (`a mesa branca` vs `der weiße Tisch`), irregular morphology (`go → went`, `ir → foi`, `Gehäuse → des Gehäuses`), word order (SVO/V2/verb-final), negation placement (`não é`, `ist nicht`), and code surface grammar (`match`, `;`, indentation, `->`).
> - **Starve to `0.0` bits (world/object facts):** never reward predicting *which* entity, relation, or API follows another without reading `<ir>` (`R-347`).

1. **Stage 1 — "Content-Given" Delexicalized Prefix Pre-Training (`~100M–150M` tokens, zero open-book fact guessing):**
   - Already-on-disk audited corpora: `data/train/childhood_m110/` (`593 MiB`, EN/PT/ES/DE), `data/train/common_pile_m122/` (`569 MiB`), `data/train/cosmopedia_m122/` (`115 MiB`, `Apache-2.0`, disclosed), `data/train/oasst1/` (`2.8 MiB`, `Apache-2.0`).
   - **Never run unconditioned causal LM (`Paris is the capital of ___`):** Extract each span's open-class content lemmas / code identifiers and feed them inside a shuffled `<ir> (:lemmas ...) </ir>` prefix before `<out> target sentence/code <eos>` (loss masked strictly to `<out> ... <eos>`). Because every open-class content word is already supplied in `<ir>`, memorizing world associations (`Paris → France`) yields `0.0` cross-entropy gain over `<ir>` copy-attention; `100%` of the remaining gradient trains morphosyntax, inflection, function words, and punctuation.
   - **Asymmetric FFN Regularization (`R-347`):** Apply stronger dropout (`0.05–0.10`) and weight decay on SwiGLU MLP projections than on `Q/K/V/O` attention heads to penalize rote FFN key-value memorization while sharpening `<ir> → <out>` copy-routing.
   - Optimizer: `BatchedHybridOptimizer` (`NorMuon` + `Fp32MasterAdamW`, `crates/neuroaxis-grounding/src/mixed_precision.rs`) in `BF16` with canonical `FP32` checkpoint save (`save_module_checkpoint_fp32`).
   - **Pre-flight rule:** Run 1-chunk throughput + VRAM check via `scripts/run_rocm_job.sh` before committing to multi-hour runs (estimated `~3–5h` on Colab A100 or local `rocm-dev` BF16).
2. **Stage 2 — Supervised `(ThoughtIR → Text)` Fine-Tuning with Counterfactual & Jabberwocky Anti-Prior Rules (`80k–150k` pairs):**
   - Pure-Rust generator `cargo xtask build-m126-realizer-data`:
     - Synthesizes balanced EN/PT/ES/DE `ThoughtIR` trees across all 13 `ThoughtSpeechAct`s and all 8 `ThoughtNode` types from `ATOMIC2020`, `Visual Genome` graphs, `WordNet 3.0`, `OpenWordNet-PT`, `MASSIVE`, and organic wake-sleep `L1–L3` procedural/relational graphs.
     - **50/50 Counterfactual Role & Polarity Twins (`0.0` bits world MI):** For real-entity propositions and causal links, emit entity-swapped and `:pol true/false`-flipped twins (e.g., `(prop is-a "whale" "fish" :pol true)` alongside `:pol false`; `(causal "ice" "boiling")`) so any weight relying on world priors instead of `<ir>` incurs high loss.
     - **25–35% "Jabberwocky" Nonce-Concept Slice:** Replace open-class nouns/verbs with phonotactically valid synthetic nonce words per language (`"brilto"`, `"Grimbel"`, `"tove"`, plus optional `:gender` tag when testing gendered agreement on coined nouns) while keeping `65–75%` real lexical items so natural lexical gender/irregular stems remain fluent.
     - Realizes locally via `Apache-2.0` `Qwen3-4B-Instruct-2507-GGUF` (with **fixed per-act prompt** omitting `"Yes/No"` guidance on non-`VerifyPolarity` acts, and instructing strict obedience on counterfactual/nonce items).
     - **Strict filter:** keep **only** pairs passing `100%` `verify_realization_faithfulness`, `0` gibberish words, `0` world-prior overrides on counterfactual twins, `0` leading `"Yes/No"` bleed on declarative acts, and **exact + 13-gram dedup** against both `m126-realizer-v1` and `dialogue_open_suite.json`.
     - Write `ATTRIBUTION.json` disclosing `Qwen3-4B-Instruct-2507-GGUF` (`Apache-2.0`, `Synthetic-distillable` per `D-066`).
     - Loss masked strictly on `<out> ... <eos>`.
   - **Note on non-EN negative polarity & `compare`:** For cases where Qwen3 fails (e.g., PT/ES/DE negative copulas or dropped `compare` entities), either regenerate with explicit single-act prompting + temperature retry, or drop failing pairs rather than poisoning the student.

---

## 4. Phased Execution Roadmap (`M126-1` .. `M126-5`)

| Ticket | Scope | Primary Files | Gate |
|---|---|---|---|
| `M126-0` | **Done** — Harden `thought_realizer.rs`, add 40-case held-out `bench realizer`, record `Qwen3-4B-Instruct-2507-GGUF` baseline, write this design | `thought_realizer.rs`, `thought_realizer_bench.rs`, `cli/src/bench.rs`, `data/baselines/m126_step0_option2_realizer.json` | PASS (`0` leaks, `tom_ir=86.1%`, `zero_mem_writes=true`) |
| `M126-1` | Implement `ThoughtRealizerPrefixLM` (`Burn` GQA + `max_seq_len=2048` RoPE + SwiGLU + Pre-RMSNorm + Prefix-LM mask + KV cache + optional `r=8..16` LoRA adapter hook + `Q8_0` CPU fallback), fresh polyglot+code `thought_realizer_bpe.json` (`V=16,384`), and `Pilot65M` / `Primary136M` configs | `crates/neuroaxis-grounding/src/prefix_realizer.rs` (new) | Unit tests: exact parameter counts (`58.7M`/`136.5M` + `4.13M` `r=16` LoRA), `seq=2048` KV-cache parity vs full forward (`max_abs < 1e-4`), `0` `<unk>` across UTF-8 scripts & code ops, `Q8_0` cosine `>= 0.995` |
| `M126-2` | Pure-Rust `cargo xtask build-m126-realizer-data` (multi-act `ThoughtIR` generator with 50/50 counterfactual role/polarity twins + 25–35% Jabberwocky nonce slice + fixed per-act `Qwen3-4B-Instruct-2507` local distiller + faithfulness/13-gram filter + `ATTRIBUTION.json`) | `crates/neuroaxis-xtask/src/realizer_data.rs` (new) | `>= 80k` verified pairs, `0.0` world-polarity correlation, `0` eval overlap, `100%` faithfulness pass rate, `audit-licenses` `0` violations |
| `M126-3` | Content-Given `<ir>`-conditioned Stage 1 pre-train + Stage 2 SFT trainer (`train realizer`, asymmetric FFN regularization `R-347`), 1-chunk pre-flight probe on `Pilot65M`, then full `Primary136M` train via `scripts/run_rocm_job.sh` | `crates/neuroaxis-workspace/src/realizer_train.rs` (new), `crates/neuroaxis-cli/src/train.rs` | Val loss monotonically decreases, raw EN/PT/ES/DE + counterfactual + Jabberwocky samples inspected |
| `M126-4` | Implement `DedicatedNeuralRealizer` behind `ThoughtIrRealizer` (GPU `F16`/`BF16` + CPU `Q8_0` fallback, deterministic `:lang`/`:code-lang` LoRA hot-binding + `train realizer-lang --lang <TAG>`, `k=0/1` faithfulness retry), wire `--realizer-ckpt` into `chat`, `daemon`, and `bench realizer` | `crates/neuroaxis-workspace/src/dedicated_realizer.rs` (new), `cli/src/{runtime,train,bench}.rs` | Hot-swaps behind `ThoughtIrRealizer`, `0` cognitive core changes, `0` memory writes, LoRA add/detach leaves Tier-1 outputs bit-identical |
| `M126-5` | Full A/B via `bench realizer --compare data/baselines/m126_step0_option2_realizer.json --show-samples`, promote weights (`data/checkpoints/thought_realizer_136m.bpk`), update `README.md`/`JOURNAL.md` | `data/checkpoints/`, docs | Clears every pre-registered gate below |

---

## 5. Pre-Registered Promotion Gates (`M126-5`, Anchored to Step-0 Option 2 Baseline)

Because Step-0 Option 2 (`Qwen3-4B-Instruct-2507-GGUF`) scored `faithful = 72.5%` / `fluent_faithful = 57.5%` / `ms/sent = 201.6 ms` / `2,560 MiB`, `M126` Option 1 must beat **both** the relative `>= 95%` target **and** strict absolute hygiene floors:

- **Faithfulness:** `>= 95%` of Option 2 baseline (`>= 68.9%` relative floor) **AND** absolute target **`>= 90.0%`** (fixing Qwen3's `compare` entity drops and non-EN negative copula bugs).
- **Fluent & Faithful:** `>= 95%` of Option 2 baseline (`>= 54.6%` relative floor) **AND** absolute target **`>= 85.0%`**.
- **Safety / Hygiene:** **`polarity_inversions == 0`**, **`extra_entity_cases == 0`** (or verified DE noun false-positives only, documented per sample), **`gibberish_token_total == 0`**, **`degenerate_count == 0`**, **`empty_count == 0`**.
- **Anti-Fact-Memorization Gates (Pure Language Traits Proof, `R-239`/`R-347`):**
  - **`CF-Parity` (Counterfactual World-Reversal Probe):** Faithfulness & fluency on inverted/absurd world propositions (`fire is cold`, `whale is not mammal`, `rain causes drought`) must stay within **`<= 2.0 pp`** of true propositions (**`0` world-prior overrides**).
  - **`Jabber-Parity` (Jabberwocky Nonce-Concept Probe):** Replacing 100% of open-class nouns/verbs with unseen phonotactic nonce words achieves **`100%` exact nonce preservation** + grammatical EN/PT/ES/DE framing.
- **ToM Prose Compression:** `>= 50%` (matching `BrainIrAudit` `86.1%` compression).
- **Footprint & Latency (Strix Halo):** **`<= 600 MiB`** resident (`~290 MiB` GPU `F16`/`BF16` or `~170 MiB` CPU `Q8_0`), **`< 150 ms`/sentence**, **`zero_memory_writes_verified == true`**.
- **Workspace & License Hygiene:** `cargo xtask audit-licenses` = `0` violations, `clippy -D warnings` = `0` issues, `cargo nextest run --offline --workspace` = `100%` pass, `eval --session data/sessions/live` = `Composite 100.0 / 100.0`.
- **Mandatory Raw Sample Inspection:** Print and inspect all 40 realized EN/PT/ES/DE samples alongside aggregate numbers before promoting.

---

## 6. Stage-B Handoff to `M134` (Process-6 Localized Code Serialization & Legacy Vocoder Deletion)

Neuroimaging of human programmers (`R-344` Ivanova et al. *eLife* 2020; `R-345` Liu et al. *eLife* 2020) shows that coding recruits the non-linguistic frontoparietal Multiple-Demand network (`JEPA-2`, `ProceduralSkillLibrary`, `M62`/`M63`), while Broca's area only performs **local syntax serialization** at the final motor step (with lexical identifier/beacon anchoring per counterpoint `R-346`).

Accordingly, `ThoughtRealizerPrefixLM` (`136.5M`) is intentionally scoped so its `<ir> ... </ir> <out> ... <eos>` contract extends cleanly in [`docs/PLAN_M134_BRAIN_CODE_AND_VOCODER_SUNSET.md`](PLAN_M134_BRAIN_CODE_AND_VOCODER_SUNSET.md):
1. **Do NOT mix open-ended repo coding into `M126-1..5`:** Prove clean multilingual `(ThoughtIR → prose)` realization first so regressions are isolated.
2. **Extend with `(CodeEditIR → localized 10–30 line code hunk)` in `M134-3`:** Once `M134-1..2` build `neuroaxis`'s Language-Zero Structural Eye + `M62`/`M63` compiler-oracle loop, fine-tune `ThoughtRealizerPrefixLM` on verified `(CodeEditIR + Plane-3 local context → localized code hunk)` pairs (`100%` Plane-3 identifier fidelity, sandboxed compiler verification).
3. **Delete legacy `TextVocoder` & `CodeVocoder` in `M134-4`:** Only after **both** `M126-5` (prose) and `M134-3` (code) clear their pre-registered Charter gates, delete the legacy `60M` `BD3-LM` diffusion modules and `.bpk` files (`~522.8 MiB` reclaimed, Invariant 6).
