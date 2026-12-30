# `neuroaxis-jepa`

> A brain-like, local cognitive engine built in pure Rust — built around **non-verbal reasoning**, **recursive `ConceptExpr` program synthesis (Stitch-MDL)**, **5-layer self-healing repair**, **persistent belief-revising memory**, and a clean split between **thought (`ThoughtIR`)** and a compact **language serializer**.

**`neuroaxis-jepa` is NOT a next-token LLM.** Instead of cramming internet trivia into massive static weights inside data centers, it models cognition the way biological brains scale on ~20 watts: perception projects multimodal signals into a language-agnostic `512d` concept space (`ConceptId`), backed by persistent associative & episodic memory, a `50 Hz` read-only System-1 reflex plane (`JEPA-1`), a deliberate System-2 world model (`JEPA-2` in **Propose / Simulate / Monitor** roles), causally isolated Affect, and a **recursive `ConceptExpr` abstraction loop** that compresses verified traces via **Stitch-MDL (`L1 → L2 → L3+`)**, repairs failing abstractions in Sleep, distills mastered routines into `< 1 ms` reflexes, and emits structured **`ThoughtIR`** trees for decoupled text realization.

- **Status:** Active research prototype (Linux + Vulkan/ROCm/CUDA tested; macOS Apple Silicon Metal shims wired, untested). No weights or datasets are shipped in git.
- **Active Architecture (`M125`–`M138c`):** Unified `ConceptExpr` thought-programs + multi-argument Object-Graph & `25`-atom Visual Micro-Kernel (`M129j`) + Stitch-MDL (`L1 → L2 → L3/L4`) + 5-layer self-healing + closed-loop `JEPA-1 / JEPA-2` runtime + sequential `SpeakIntent` v2 conversational actions (with full `DiscourseDirector` `ThinkMore`/`MentalSketchpad` rollout & quarantined re-entrant `InnerVoice` `16`-slot re-anchoring) & unified zero-VRAM `136.5M` `ThoughtRealizerPrefixLM` (`CpuQ8`, `147.0 MiB` RAM, `0.0 MiB` VRAM, per-session sleep `RealizerLoraPack` style consolidation, serving both EN/PT/ES/DE prose and `CodeEditIR` alongside live 3-layer `CodeEye`, `16`-slot foveated `CodeBrain`, and oracle-verified `CodeProceduralSkill` graduation), governed by the [5-Pillar Brain Evaluation Charter](docs/EVAL_CHARTER.md).
- **Lineage:** `100%` permissive / disclosed synthetic-distillable training stack (`0` violations under `cargo xtask audit-licenses`; see [docs/DATA_LICENSES.md](docs/DATA_LICENSES.md)).

## Contents

- [Core Thesis & Output-Layer Strategy](#core-thesis--output-layer-strategy)
- [Reasoning & Fluid Abstraction Benchmarks (Featured — `M125`–`M128`)](#reasoning--fluid-abstraction-benchmarks-featured--m125m128)
- [How It Works](#how-it-works)
- [Runtime Cost, Memory & Speed](#runtime-cost-memory--speed)
- [Full Multimodal, Memory, Code & Dialogue Scorecard](#full-multimodal-memory-code--dialogue-scorecard)
- [Offline Pre-Training Cost & Time](#offline-pre-training-cost--time)
- [Quickstart](#quickstart)
- [Repository Layout](#repository-layout)
- [Data & Licenses](#data--licenses)
- [Further Reading](#further-reading)

---

## Core Thesis & Output-Layer Strategy

1. **Learn abstractions, mint concepts, compose recursively (`M125`):** Rather than memorizing every detail in dense parameters, the mind compresses recurring procedures, dynamics, and relational motifs during sleep under Minimum Description Length (MDL) into **new first-class `ConceptId`s**, then uses Level-`k` concepts as single primitives to invent Level-`k+1` abstractions.
2. **Separate thought from language (`ThoughtIR`):** Following cognitive neuroscience (Fedorenko et al. 2024: language is a communication interface, not the reasoning engine), all reasoning, memory, planning, belief revision, and Theory of Mind happen non-verbally over `ConceptId`s. When communicating, the engine unfolds newly invented or listener-unknown concepts down to shared vocabulary and emits an explicit **`ThoughtIR`** tree.
3. **Two-stage `ThoughtIR → Text` Broca roadmap (explicitly rejecting pure symbolic prose):**
   - **Option 2 (Research / Debugging Bridge — `M125` Phase 1):** Emit explicit `ThoughtIR` / `SpeakIntent` first and optionally pair it with a strictly decoupled, frozen local small model (`1.5B–4B`, `~1–3 GiB`, zero cloud, zero core coupling, zero memory writes) acting strictly as a **dumb mouth** (*"render this `ThoughtIR` into fluent prose; add nothing"*).
   - **Option 1 (Promoted Default — `M126` / `M134` / `M138`):** Dedicated pure-Rust **`136.5M` serial `ThoughtRealizerPrefixLM` (`CpuQ8`, `147.0 MiB` RAM, `0.0 MiB` VRAM, Pointer-Copy Gate)** trained strictly on `(SpeakIntent / CodeEditIR → fluent prose / localized code hunk)` — zero trivia, `100%` Counterfactual & Jabberwocky obedience, and per-session sleep `RealizerLoraPack` style consolidation (`M112`). Legacy `60M` parallel `BD3-LM` `TextVocoder`/`CodeVocoder` modules and weights (`~522.8 MiB`) were deleted in `M134-4` (`D-160`).
   - **Rejected (Option 3):** Pure symbolic construction grammar is explicitly rejected as a primary natural-text writer.

```mermaid
flowchart TD
  subgraph W1["Wake 1 — Solve Tier-1 Tasks"]
    T1["Solve from primitives"] --> TR1["Abstract Trace: prim_a, prim_b, ..."]
  end

  subgraph S1["Sleep 1 — MDL Compression"]
    M1["Find recurring patterns with delta-MDL > 0"] --> C1["Mint nameless ConceptId #L1_a in AssociativeMemory"]
    C1 --> E1["Attach executable Skill/Schema + compositional 512d embedding"]
    E1 --> RW1["Rewrite traces using #L1_a"]
  end

  subgraph W2["Wake 2 — Solve Tier-2 Tasks (intractable by flat search)"]
    P2["Planner invokes #L1_a as a single step"] --> TR2["Emit abstract trace: #L1_a, #L1_b (no flattening)"]
  end

  subgraph S2["Sleep 2 — Recursive MDL Compression"]
    M2["Compress #L1_a, #L1_b with delta-MDL > 0"] --> C2["Mint higher-order ConceptId #L2_a"]
  end

  subgraph OUT["Speech & Text Output — ThoughtIR Pipeline"]
    UF["ToM-gated unfold: #L2_a -> #L1_a -> grounded concepts"] --> IR["Emit explicit ThoughtIR tree"]
    IR -->|"Option 2 (Research)"| R2["Local 1.5B-4B Dumb Mouth (render faithfully, add nothing)"]
    IR -->|"Option 1 (M126 Target)"| R1["Dedicated 100M-300M Serial ThoughtIR-to-Text Realizer"]
  end

  TR1 --> M1
  RW1 --> P2
  TR2 --> M2
  C2 -.->|"compose further into L3+"| P2
  C2 --> UF
```

---

## Reasoning & Fluid Abstraction Benchmarks (Featured — `M125`–`M132c`)

Evaluated strictly under the **[5-Pillar Brain Evaluation Charter](docs/EVAL_CHARTER.md)** (`4`-column format, `100%` pure Rust, `$0` GPU / `$0` cloud cost, zero LLM reasoning inside the cognitive core, raw **`ThoughtIR`** grading separated from prose realization). Latest verified results from `docs/JOURNAL.md` (`D-132`–`D-147`):

| External / Reasoning Suite | Score | Ablation / Control Delta | `ThoughtIR` & Efficiency Cost |
|---|---|---|---|
| **Sharp `ThoughtIR`, DCT Temporal Resolution & Streaming `LongMemEval-S` / `LoCoMo`** (`M132c`, `D-143`, `bench pillar2b`, Pillar 2b) | **Parts A/B:** `100%` / `24/24 (100%)` (`BWT=+0.0%`, `inv=5 lvl=2`) · **Part C (`2,982` ext):** **`LME-O R@5=86.8% (KU=84.7%, Bal=66.8%, IR_F1=19.5%, IR_M=23.2%)`**, **`LME-S R@5=84.0% (KU=83.3%, Bal=68.2%, AUROC=0.692, IR_F1=21.1%, IR_M=24.9%)`**, **`LoCoMo R@5=63.2% (c4=67.1%, c5_bal=67.0%, AUROC=0.737, IR_F1=19.4%, IR_M=26.6%)`** | **vs `Qwen3-4B+RAG` (`LME-S n=150`):** **beats 4B on EVERY metric** — **`F1 +3.3 pp` (`30.5%` vs `27.2%`)**, **`Match +2.5 pp` (`34.2%` vs `31.7%`)**, **`KU +40.0 pp` (`85.0%` vs `45.0%`)**, **`Bal +4.2 pp` (`69.6%` vs `65.4%`)** · *(`LoCoMo n=150`: `F1 16.9%` vs `25.1%`, `49.5×` faster)* | **`0` leaks**, **`92.9%` ToM comp (`14→1`)**, `0/20` noise, **`CBOR v4 PASS`**, **`64.9–66.7 MiB` RSS (`36.7×` smaller than 4B)**, `LME-S 57.1 ms/q (7.3×)`, `LoCoMo 9.3 ms/q (49.5×)`, `$0` GPU |
| **Implicit Belief Supersession (Living Workspace)** (`M130b`, `D-143`, `bench workspace-agent --implicit-supersession`, `60` tasks, `0` `SUPERSEDES` markers) | **`60/60 (100.0%)`**, **`post_upd=100.0%`**, `moved=100%`, `fb=100%`, `abs=100%`, **`inv=7` (`lvl=2`), `self_healed=3`** | **`p2_nodes -50.9%`**, **`p2_tools -49.3%`** vs flat · **`+95.0 pp` `post_upd`** vs offline RAG (`5.0%`) · **`+40.0 pp` `post_upd`** vs local `Qwen3-4B+RAG` (`38/60`, `post_upd=60.0%`, `moved=55%`, `abs=0%`) | **`0` leaks**, **`zero_explicit_markers=true`**, **`98.2%` ToM comp**, **`CBOR v4 PASS`**, **`2.54 s` (`22.2×` faster than 4B)**, **`31.4 MiB` RSS (`76.0×` smaller)**, `$0` cloud |
| **Continual Memory, `10k`-Ep Revision & Day-30 Transfer** *(Baseline Regression + Full-Split Retrieval)* (`M132`, `D-141`, `bench pillar2`, Pillar 2) | **Part A (`10,240` ep):** **`edit=100%`**, `rip_ret/new=100%`, `dict/human=100%`, `ev_rec=100% (128 B/ep)` · **Part B (Day-30):** **`24/24 (100.0%)`**, **`inv=8 (lvl=3)`**, **`BWT=+0.0%`** · **Part C (`2,482` ext):** **`LME R@5=83.8%` (`KU=80.6%`)**, **`LoCoMo R@5=62.0%` (`62.4%` live, `c4=65.8%/66.2%`)** | **Part A:** **`+100.0 pp`** edit/rip_new/ev_rec vs naive · **Part B:** **`+58.3 pp`** vs Day-1 (`nodes -89.7%`, `140→14.4`), **`+83.3 pp`** vs no-sleep (`BWT=-33.3%`) · **Part C:** `LME` **`+4.2 pp`** vs lex (`+1.4 pp KU` vs s0); `LoCoMo` **`+1.3 pp` (`+1.7 pp` live)** vs s0 | **`0` leaks**, **`93.8%` ToM comp (`16→1`)**, `0/20` noise, `quar=0`, `m67=0`, **`CBOR v4 PASS`**, **`13.0 s`**, **`49.2 MiB` RSS**, `$0` GPU |
| **Compositional Embodied Transfer & `5–10`-Var Science** (`M131`, `D-140`, `bench pillar3`, Pillar 3) | **Part A:** **`24/24 (100.0%)`**, **`inv=6` (`lvl=4` organic)**, **`healed=1` (`post=0` cols)**, `hjepa=0.0007 < 0.0020`, `reflex=1 (25 µs)` · **Part B (`36` SCMs):** **`dir_F1=84.2%`**, **`SHD=1.39`**, **`conf_F1=86.6%`**, **`lat_rec=80.6%`**, **`pure_DAG_FP=0`**, **`med_acc=75.0%`**, `safe=100%`, `dict=100%` | **Part A:** **`+100.0 pp`** vs flat (`0/24`, **`nodes -78.9%`**), **`+95.8 pp`** vs reactive (`1/24`) · **Part B:** **`+43.2 pp`** `dir_F1` vs PC (`41.1%`), **`+8.0 pp` `dir_F1` / `+17.8 pp` `conf_F1` / `+10.0 pp` `med_acc`** vs random-`do` | **`0` leaks**, **`96.4%` ToM comp (`28→1`)**, `0/20` noise, **`CBOR v4 PASS`**, `m67=0`, `wake_ro=true`, **`238.5 ms`**, **`32.1 MiB` RSS**, `$0` GPU |
| **DreamCoder List/String Synthesis** (`M128-5`, `bench list-string`, `20/20`, `max_nodes=400`) | **`14/20 (70.0%)`** (`4` invented, **`max_lvl=3`**, `mdl=11.50`) | **`+50.0 pp`** vs `flat_zero_sleep` `4/20 (20.0%)` · **`nodes 374.1 → 212.2 (-161.9)`** | **`0` raw ID leaks**, **`91.7%` ToM comp**, `0/20` noise junk, `CBOR v4 PASS`, **`80.1 ms`** CPU (`$0` GPU) |
| **Open-Book Personal Agent (Evolving Workspace)** (`M130`, `D-139`, `bench workspace-agent`, `60` on-disk tasks / `4` wks, Pillar 4) | **`60/60 (100.0%)`** (`p1=20/20`, `p2=40/40`), `post_upd=100%`, `moved=100%`, `fb=100%`, `abs=100%`, **`inv=7` (`lvl=2`), `self_healed=3`** | **`p2_nodes -50.9%` (`2.75→1.35`)**, **`p2_tools -49.3%` (`13.8→7.0`)** vs flat · **`+70.0 pp`** vs offline RAG (`18/60`, `post_upd 0%`) · **`+33.3 pp`** vs local `Qwen3-4B + RAG` (`40/60`, `moved 45%`, `abs 0%`, `post_upd 100%` tie) | **`0` leaks**, `0/20` noise, **`98.2%` ToM comp**, **`CBOR v4 PASS`**, **`2.45 s` (`40.8 ms/task`, `22.5×` faster than 4B)**, **`30.0 MiB` RSS (`79.5×` smaller)**, `$0` cloud |
| **5-Layer Self-Healing Probe** (`M128-3`, `bench self-healing`, adversarial) | **`10/10 (100.0%)`** over-generalized repaired (`pre=5, if=5`), `100.0%` prior-success retention, **`5/5`** unrepairable retired + tombstoned | **`0`** re-inventions / `10` sleep cycles · L2 cascade `inherited=2, fallback_survived=1, cascade_retired=2, orphaned=0` · atomic `SleepRetentionGate` rollback & `HumanDirect` PASS | **`0` raw ID leaks**, **`28.4 ms`** CPU |
| **Closed-Loop `JEPA-1 / JEPA-2` Runtime** (`M128-4`, `CognitiveEngine` soak) | **PASS** (`0` wake `JEPA-1` weight writes, `R-075 ≥ 50%` real floor, `1-hop H-JEPA val_mse < copy_last`) | Hazard simulation rejected unsafe action before execution · NMI de-automatization → Sleep repair → re-distilled **`< 1 ms`** CPU reflex | **`0` `M67` leaks** across `1,000` imagined ticks, `< 1 ms` reflex latency |
| **3-Tier Recursive Abstraction** (`M125`, `bench abstraction`, `56` skills) | **`T1/T2/T3 = 100.0%`** (`max_lvl=2`, MDL relational predicate invention PASS) | **`T3: 0.0% → 100.0%` (`251 → 9` nodes)** · `512d` recognition **`-77.3%`** match checks | **`0` raw ID leaks**, `88.9%` ToM comp, `0/20` noise junk, **`65.1 ms`** CPU |
| **Theory of Mind** (`M62`, `tom-bench`) | **`100.0%`** (`AUROC 0.872`, `ECE 0.058`) | Full belief/perspective attribution vs `42.7%` ToM-disabled | CPU/core (`0.003 s`) |
| **Active Causal Science** (`M63`, `scientist-bench`) | **`98.6%`** (disambig `95.0%`, `safety 100%`, `AGM 98.3%`, `Minton 100%`) | `eig_steps 11.70 vs rand 14.37` · **`20.25×`** transfer node speedup | CPU/core (`0.075 s`) |
| **Belief Revision & Continual** (`Ripple-Revision`, Seq-Domain) | **`100% / 100% / 100% / 100%`** (`BWT +0.0%`, `0` rollbacks) | Zero catastrophic forgetting across `3` sequential domains | `45.87 MiB` VRAM index |
| **Episodic & Long-Horizon Reasoning** (`bAbI All-20`, `LongMemEval`, `LoCoMo`) | **`99.71%`** (`Core-4 100%`) · **`R@5 79.8%`** · **`R@5 57.0%`** (`LLM-free R@k`) | Strict `EngineEvalSnapshot` rollback, `0` quar/prov leaks | `982 KiB` trigram (`20 µs/q`) |
| **Open-Ended Visual Micro-Kernel** (`M141`, `D-172`, `bench open-visual`, `25` universal atoms + `HopfieldStepBank` Object-File Bridge) | **`91.7%` (`44/48`)** (`T1 24/24`, `T2 20/24`, **`35.2n < 37.0n`, `T2 68.2n < 72.2n`**, `dream_L1=10`, **`dream_L2=8`**, `wake=4`, **`max_lvl=3`**, `SkillUse=0.08`) | **`+4.2 pp`** vs `micro_kernel_flat` (`87.5%`, `42/48`) · **`-1.8n` / `-4.0n` T2** vs flat (`-0.3n` vs `D-169`) · **`+66.7 pp`** vs `OgOp`-only (`25.0%`) | **`M67=0`**, **`0` noise**, **`0` leaks**, **`82.6%` ToM comp**, **`CBOR v4 PASS`**, **`597.1 ms`** CPU (`2×` deterministic) |
| **`ConceptARC` External Blind** (`M141`, `D-172`, `bench concept-arc`, Hybrid `134`+`25` ops + `512d` Object-File Pure-Delta & 3D↔2D Video Hopfield Bridge) | `cross-group-12v4`: **`flat 49.2%/55.8%`**, **`ws_assoc_full 49.2%/55.8%`** (`26/40 TF`, `147.4n`, `skills=33`, **`max_lvl=3`**) · `stratified-50-50`: **`ws_assoc_full 38.8%/44.2%`** (`40/80 TF`, **`166.7n < ws_mlp_only 167.2n`**, **`SkillUse=0.10`**, **`max_lvl=3`**) vs `flat 38.8%/42.1%` · zero-accel: **`ws_assoc_full 25.8%/26.2%`** (`SkillUse=0.15`, **`173.5n`** [`-2.0n` vs `D-169`], **`max_lvl=3`**) vs `flat 25.8%/25.8%` (`171.9n`) | **`+2.08 pp` @2 vs flat** & **`+1.67 pp` vs `no_csls`** (`50-50`, `no_csls +0.8/+0.8 pp`), **`+0.42 pp` @2 vs flat & `ws_mlp_only`** (`noacc`, `TopBottom2D 151.6n < 164.0n`), live `M139` 3D↔2D bridge + CBOR-v4 episodic case bank (`5/5 BIT_FOR_BIT_IDENTICAL`) *(Honest Charter Partial on `45%/50%`, confirming `R-375`)* | **`0` degen**, **`0` leaks**, `0` overlap, `0/20` noise, **`95.7–96.8%` ToM comp**, **`CBOR v4 PASS`**, **`1.28–11.05 s`** CPU (`2×` deterministic) |
| **Conversational `SpeakIntent` v2 & `136.5M` `M138-v5` Realizer** (`M138`–`M138c`, `D-163`–`D-166`, `bench dialogue-fluid`, `24` scenarios / `39` turns EN/PT/ES/DE, strict `SurfaceLexicon` + ordinary-concept recall) | **`faithful=100.0% (39/39)`**, **`fluent_faithful=100.0% (39/39)`**, **`pol_inv=0`**, **`extra_ent=0`**, **`gib=0`**, **`degen=0`**, **`tag_leaks=0`**, `empty_ir=0`, `sentence_gaps=0`, **`followup_repeat=0.0%`**, **`distinct_2=0.864`**, **`repeated_opener=7.7%`**, all Brain-Only gates **`100.0%`** | **`+41.0 pp` faithful / `+51.3 pp` fluent_faithful vs Step-0 `m134.bpk`** (`59.0%/48.7%`, `pol_inv=4`, `empty_ir=7`), `distinct_2` `0.662→0.864` (`>=0.850`), `repeated_opener` `30.8%→7.7%` (`<=15.0%`), `abstain_es_cousin` `"primo"` (`gib_tok 1→0`), full `GrammarRuleStore` Invariant-1 cues + re-entrant `InnerVoice` | **`0` leaks**, **`147.0 MiB` (`0.0 MiB` VRAM)**, **`ttfs=115.1–125.5 ms`**, **`mean=115.4–127.8 ms/sent`**, `zero_mem_writes=true`, `m134.bpk` retired |
| **Dedicated `136.5M` Serial `ThoughtIR → Text` Realizer** (`M126`/`M134-4`/`M138`–`M138c`, `D-159`/`D-160`/`D-163`–`D-166`, `bench realizer`, `108` cases) | **`faithful=95.0% (38/40)`**, **`fluent_faithful=90.0% (36/40)`**, `pol=15/15 (inv=0)`, `spans=98.1% (103/105)`, **`CF-Parity=100%/100% (0.00pp, 0 overrides)`**, **`Jabber-Parity=100% (20/20)`** | **`+20.0 pp` faithful / `+25.0 pp` fluent_faithful vs `Qwen3-4B-Instruct-2507`** (`75.0%/65.0%`, `2,560 MiB`, `244.4 ms/sent`), emitted-subword BPE gibberish ban (`+5.0 pp` fluent vs `D-165`) + deduped `rep_penalty` | **`0` leaks**, **`81.7%` ToM prose comp**, **`147.0 MiB` (`0.0 MiB` VRAM, `17.4×` smaller)**, **`118.8–135.4 ms/sent` (`p50=81.8–103.6 ms`)**, `zero_mem_writes=true` |
| **Brain-Like Code Eye, Foveated `CodeBrain` & Unified `136.5M` Polyglot Realizer** (`M134-0..4`/`M138`, `D-160`/`D-163`, `bench brain-code --strict-gates`) | **`Eye Rust/Py=100%/100%`**, **`zig/go=100% day1, 0%→100% cross`**, **`Loc=100.0% (18/18)`**, **`Multi-file=13/13 (100.0%)`**, **`Code-Jabber=16/16 (100.0%)`**, **`Polyglot=24/24 (100.0%)`** | **`+66.7 pp` loc vs RAG (`33.3%`)**, **`+25.7 pp` polyglot vs legacy `CodeVocoder` (`74.3%`)**, **`MDL -41.7%`**, legacy `BD3-LM` vocoders **deleted** (`~522.8 MiB` reclaimed) | **`0` hallucinated APIs**, **`0` leaks**, `max_fovea=2`, **`147.0 MiB` (`0.0 MiB` VRAM)**, **`149.9 ms/hunk`**, `eval` **`100.0/100.0`** |
| **Intuitive Physics (`IntPhys 2 Main`)** (`M133b`, `D-152`, `bench m133`, `256×256` `v11` `K=16` Object Files) | `fps=3`: `patch_cam_inv_voe_smooth3` **`55.8%`** (`Mov 55.4%`, `perm 65.9%`, all 4 principles `> 51.2%`; `v9b 56.6%`) · `fps=2`: **`53.6%`** (`slot_xy 53.6%`, all 4 `> 51.2%`) | **`+1.5 pp`** (`fps=3`) / **`+1.8 pp`** (`fps=2`) vs best zero-model control (`54.3%`/`51.8%`); **`+2.8 pp`** vs `M133` *(Honest Charter Partial, `±4.9 pp` CI95)* | **`val_cos=0.8318`**, **`val_pred_l1=0.3036`** (`copy 0.3679`/`warp 0.3548`), **`active=15.86`**, **`cf_acc=99.4%`**, `frozen_unchanged=true`, staged `data/checkpoints_m133_physics/` |
| **Live Visual Mind Engine Integration** (`M135`, `D-154`, `visual_mind.rs` in `CognitiveEngine` + `daemon.rs`) | **PASS** (`wake_admitted=1`, `dream_L1=10`, `dream_L2=7`, `total_skills=18`, `max_lvl=3`, live `slot_physics_256_512d.bpk` loaded) | Live `HybridVisualHost` replaces `NullProgramHost` in Sleep · `voe_imp=0.0098` (`3.9×` vs plausible `0.0025`, `coasting=3..5`) elevates `think_steps 1→4` | **`m67_imag=0`**, lazy `Default` (`0` concepts in `new()`), `O(1)` `Arc` `EngineEvalSnapshot` rollback, **`767/767`** tests PASS, `Composite 100.0/100.0` |
| **Two-Stream Dorsal-3D Vision, 6-DoF Ego-Motion & 3D Object-File Physics** (`M139` → **`M142-2c`**, `D-167`/`D-170`/`D-176`, `8.53M` `photoreal_ep1` on `Looped ConvNeXt V2 s2v3`, **PROMOTED**) | **`m139_voe_dev=87.8%`** (`lam=0.15`, `94/88/81/88`, `Fix=91.9%`, `Mov=81.8%`, `Roll=89.4%`, `dFM=10.1 pp`; `ep3` `88.2%` @ `0.30`; `val500`: `d=0.8606`, `pose=0.2863°/0.0207`, `rv=188/188`, `oc=98.52%`, `cf=94.6%`, `roll=39/40 [0.0 pp]`) · **Blind `IntPhys 2 Main` (`394` pairs, `fps=3`, single-shot):** **`53.6% ± 4.9`** (**`Fixed=59.0%`**, `Moving=50.8%`, `Medium+Hard=57.1%`, `perm=56.5%`, `sol=54.6%`; BU **`52.3%`**) | **`+2.0 pp`** dev & **`+1.8 pp`** blind (`+8.3 pp` Fixed, `+10.1 pp` Medium, `+5.9 pp` perm from top-down vs BU) vs Pass 12 Ep 2 (`51.8%`); **`+2.8 pp`** vs `ctrl` (`50.8%`) *(Honest Partial on `>=60%` 2D sunset; `temporal_vision`/`slot_physics` preserved)* | **`frozen_unchanged=true`**, `video-abstraction=100.0%` (`12.5 ms`), `32.6 MiB` promoted in `data/checkpoints/` |
| **Video Concept Abstraction** (`M139-2`, `D-167`/`D-170`, `bench video-abstraction`, `VideoTrajectoryProgramHost`) | **`ws_video_concepts=100.0%`** (`pred=100.0%`, `cf=100.0%`, `max_lvl=3`, `node_ratio=0.50×`) | **`+15.0 pp`** vs `flat` (`85.0%`), **`+30.0 pp`** vs `subsymbolic` (`70.0%`), zero hardcoded physics-law strings | **`M67=0`**, `noise=0`, `leaks=0`, **`ToM_comp=90.9%`**, `CBOR v4 PASS`, **`13.3 ms`** CPU |

Reproduce the full CPU reasoning suite locally with zero GPU cost:

```bash
cargo run --release --offline -p neuroaxis-cli -- bench self-healing --show-samples
cargo run --release --offline -p neuroaxis-cli -- bench list-string --compare data/baselines/m128_step0_list_string.json --show-samples
cargo run --release --offline -p neuroaxis-cli -- bench workspace-agent --compare data/baselines/m130_step0_workspace_agent.json --show-samples
cargo run --release --offline -p neuroaxis-cli -- bench workspace-agent --implicit-supersession --compare data/baselines/m130b_step0_implicit_workspace.json --show-samples
cargo run --release --offline -p neuroaxis-cli -- bench pillar2 --compare data/baselines/m132_step0_pillar2.json --show-samples
cargo run --release --offline -p neuroaxis-cli -- bench pillar2b --lme-split both --compare data/baselines/m132b_step0_pillar2b.json --show-samples
cargo run --release --offline -p neuroaxis-cli -- bench pillar3 --compare data/baselines/m131_step0_pillar3.json --show-samples
cargo run --release --offline -p neuroaxis-cli -- bench abstraction --compare data/baselines/m125_step0_abstraction.json
cargo run --release --offline -p neuroaxis-cli -- bench scientist
cargo run --release --offline -p neuroaxis-cli -- bench concept-arc --split stratified-50-50 --compare data/baselines/m127_step0_concept_arc.json --show-samples
```

---

## How It Works

```text
  Inputs (Text | Vision / Live Cam | Speech & Env Audio | Time | Optional 3D MuJoCo)
                                     │
                                     ▼
  ┌────────────────────────────────────────────────────────────────────────┐
  │  3-Plane Sensory Encoders + M119 Fusion Hygiene + Detached Detail Bank │
  │  • Vision: 2D-RoPE Dual-Tower (256×256 multi-scale) + 16×16 Fovea      │
  │  • Audio:  Dual-Stream HTS-AT-Tiny (env) + BC-ResNet (speech)          │
  │  • Text:   3-Layer ContextualTextEncoder + 64d SenseHead + Trigram RRF │
  └──────────────────────────────────┬─────────────────────────────────────┘
                                     │ 512d concept latents
                                     ▼
  ┌──────────────────────────────────────────┐   ┌─────────────────────────┐
  │  System 2 — Deliberate Learning & Sleep  │◄─►│  AssociativeMemory      │
  │  • JEPA-2 Core v3 (16 slots, T∈[1..6])   │   │  • i8 IVF VRAM Index    │
  │  • SpatialTemporalPredictor (IntPhys 2)  │   │  • Hebbian + Typed Graph│
  │  • Affect, AGM Revision, ToM, Scientist  │   │  • Chapters + Cold Log  │
  │  • Recursive Concept/MDL Loop (M125)     │   │  • Skill Library        │
  └─────────────────────┬────────────────────┘   └─────────────────────────┘
                        │ offline S2→S1 compile + NMI takeover
                        ▼
  ┌──────────────────────────────────────────┐
  │  System 1 — 50 Hz Read-Only CPU Reflexes │
  └─────────────────────┬────────────────────┘
                        ▼
  10-Channel OutputRouter
    ├──► Sequential SpeakIntent v2 / ThoughtIR & CodeEditIR (ToM-Unfolded, M125/M138)
    │      ├──► Option 1 (Default): Unified 136.5M Prefix-LM Realizer (CpuQ8, 147 MiB, 0 VRAM)
    │      └──► Option 2 (Optional): Decoupled Local 1.5B–4B OpenAI-Compatible Dumb Mouth
    ├──► Matcha-TTS + Vocos NeuralVoice | Visual/Video & Sound Imagination (M66/M92/M93/M94)
    └──► Motor / Electrical | Zero-GPU Web Cockpit | Visual Inspector | 14-Tool MCP
```

- **Language-agnostic `512d` concept hub:** Internal cognition operates on `ConceptId`s (`81,680` concepts in the live mind), with surface lexicons (`en`, `pt`, `es`, `de`) kept in decoupled binding tables.
- **3-plane perception:** Plane 1 projects lossy semantics into `512d` (`M119` `RMSNorm + α_k` fusion hygiene); Plane 2 runs active focus (multi-crop native-`16×16` foveated glimpses, audio beamforming, span focus); Plane 3 stores exact verbatim detail outside JEPA's autodiff graph.
- **Two-plane System 1 / System 2:** Read-only compiled skills run at `50 Hz` on CPU and trigger NMIs on pain, overload, surprise, or safety bounds. System 2 handles online learning, AGM belief revision, Theory of Mind, causal experimentation, and sleep consolidation.
- **Causally isolated Affect:** Learning-progress joy and objective pain live in `neuroaxis-core` with private state; excess joy inverts into overload pain to prevent reward hacking.
- **Swappable detached decoders:** `OutputRouter` dispatches across `10` channels (including `VisualImagination`, `SoundImagination`, `NeuralVoice`, `CodeVocoder`, `Motor`, and the `ThoughtIR` text realization pipeline) without disturbing core cognitive weights.

---

## Runtime Cost, Memory & Speed

Measured on the `M123`/`M124` permissive build (`AMD Radeon 8060S`, `32 GiB` VRAM, `Vulkan`/`ROCm` + `Colab L4 CUDA BF16` training):

| Subsystem | Metric | Final Value |
|---|---|---|
| **Checkpoints on disk** | Total top-level `data/checkpoints/` | **`1.16 GiB`** (`1,183 MiB`, `0` legacy `vision_encoder`) |
| **Sensory encoders** | `VisionDualTower` / `HTS-AT-Tiny` / `BC-ResNet` / `Text` / `SenseHead` | `41.1` / `31.0` / `11.3` / `33.0` / `4.1 MiB` |
| **Core & physics** | `JEPA-2 Core v3` / `SpatialTemporalPredictor` / `FusionHygiene` / `VisionBind` | `49.3` / `10.9` / `1.5` / `4.4 MiB` |
| **Decoders** | `ThoughtRealizer 136.5M` (`CpuQ8` / `.bpk`) / `SoundImag.` / `VisualImag.` | `147.0 MiB` RAM (`0` VRAM; `520.6 MiB` FP32 `.bpk`) / `56.4` / `93.5 MiB` |
| **Memory index** | Quantized VRAM index (`81,680` concepts) | **`45.87 MiB`** (`589 B/concept`) |
| **Eval process RAM** | Resident set size (`eval --full`) | `4,628.6 MiB` |
| **Web Cockpit** | Zero-GPU `ui` extra VRAM | `0.0 MiB` |
| **Reflex loop (`JEPA-1`)** | CPU tick latency | `0.36–0.56 ms/tick` |
| **Planner (`H=3`)** | Mean detour planning latency | **`1.889 ms`** |
| **Trigram view (`M118`)** | Footprint / query latency | `982 KiB` / `20 µs/query` |
| **Discourse Director** | Params / step latency | `13.6 MiB` (`3.55M`) / `1.58 ms/step` |
| **Open dialogue (`M124`)** | Turn latency (`mean` / `p95` / `clause`) | **`197.2 ms` / `574.7 ms` / `165.1 ms`** |
| **Code generation (`M124`)** | `M85` / `M115` block latency | `22.0–37.0 ms/blk` / `23.8–92.9 ms/blk` |
| **Video motion LoRA (`M94`)** | Footprint / rollout speed | `453 KiB` / `73.2–74.9 ms/frame` |
| **Self-monitor (`M113`)** | Selective cycle-check latency | `68.5–125.7 ms` |
| **NeuralVoice (`M64`)** | Real-time factor | `RTF 0.066` |

---

## Full Multimodal, Memory, Code & Dialogue Scorecard

Full system health & perceptual scores from the **`M123`/`M124` permissive build** (latest `M128` `eval --session data/sessions/live`: **`Composite 100.0 / 100.0`**, `RSS 2,003.1 MiB`, `VRAM_idx 45.87 MiB`, `0` quar/prov leaks, `0` license violations). Held-out `COCO val2017`, `SugarCrepe`, `WiC`, `ESC-50 Fold 5`, and `SpeechCmd` val/test never enter training. See [Reasoning & Fluid Abstraction Benchmarks (Featured — `M125`–`M128`)](#reasoning--fluid-abstraction-benchmarks-featured--m125m128) above for the flagship `M125`–`M128` reasoning results.

| Category | Benchmark | Final Result | Eval Runtime / Footprint |
|---|---|---|---|
| **Core Health** | `eval --session data/sessions/live` (`Composite`) | **`100.0 / 100.0`** (`0` quar/prov leaks, `0` license violations) | `95.9s` (`RSS 2,073.1 MiB`) |
| **Vision-Text** | `COCO val2017` (`eval`, `n=100` / `m120 n=1,000`, `M142-2c` `Looped ConvNeXt V2` `256×256`) | **`R@10 38.0%` (`R@1 9.0%`, `n=100`, `+5.0 pp` vs `33.0%`)** / `m120 n=1,000`: `R@10 7.8%` (`cos 0.153`, `swap_mean 55.8%`) | `41.1 MiB` (`10.76M`, `d=[2,2,3]×r=[1,2,4]`) |
| **V-L Compositional** | `SugarCrepe` (`eval`, `n=740` unseen / `m120 n=1,700`, `M142-2c`) | **`52.2%` (`+0.54 pp` vs `51.6%`; `replace_att 62.5%`)** / `m120`: `55.1%` (**`swap_mean 55.8%`**) | `41.1 MiB` |
| **Env. Audio** | `FSD50K val` (permissive, `n=500`) | **`Top-1 57.4%` / `Top-5 71.2%`** (`cos 0.288`) | `31.0 MiB` (`8.13M`, `HTS-AT-Tiny`) |
| **Env. Audio** | `ESC-50 Fold 5` (zero-shot, `n=400`) | `13.3%` / `34.0%` standalone (**`13.5%` / `30.5%`** dual-stream) | `10s` (`bench m117`) |
| **Spoken Commands** | `SpeechCmd v2` (`eval n=11,005` / `m117 n=1,400`) | **`89.3%` / `96.5%`** (`m117`: `87.6%`; overlap dual-active `89.0%`) | `11.3 MiB` (`BC-ResNet`) |
| **Intuitive Physics** | `IntPhys 2 Main` (`n=394` pairs, `5 fps`) | **`h=1: 52.0%`** (`copy_last 49.0%`, `inertia 48.5%`) | `10.9 MiB` (`2.86M` `SpatialTemporal`) |
| **Lexical Similarity** | `SimLex-999 EN / PT` | `ρ = 0.492 / 0.471` | `45.87 MiB` VRAM index |
| **Context WSD** | `WiC dev` (`n=638`) | **`54.7%`** (`pred_T 52.0%`, multi-sense `55.7%`) | `4.1 MiB` (`64d` `SenseHead`) |
| **Episodic QA** | `FAIR bAbI All-20` (`n=20,000`) | **`99.71%`** (`Core-4 100.0%`, live `92.5%`) | `45.87 MiB` VRAM index |
| **Long-Term Memory** | `LongMemEval` (`n=500`) | **`R@5 79.8%`** (`Ans@5 80.4%`, `KU 76.4%`, `TR 72.4%`, `ABS 53.3%`) | `45.87 MiB` VRAM index |
| **Long-Term Memory** | `LoCoMo` (`n=1,982`, LLM-free `R@k`*) | **`R@5 57.0%`** (`R@1 34.6%`, `R@10 66.1%`, `Full@5 46.0%`) | `982 KiB` trigram (`20 µs/q`) |
| **Belief Revision** | `Ripple-Revision` (edit / ripple / loc / prot) | **`100% / 100% / 100% / 100%`** | `45.87 MiB` VRAM index |
| **Continual Learning** | Seq-Domain Retention / BWT | **`100%` (`BWT +0.0%`, `0` rollbacks)** | `45.87 MiB` VRAM index |
| **Relational Schema** | Unseen 2-hop / 3-hop / `do()` | **`100% / 100% / 100%`** | `45.87 MiB` VRAM index |
| **Frontier MCQ** | `PIQA` / `CSQA` / `WinoG` / `ARC-E` / `ARC-C` / `MMLU-Pro` (`n=19,906`) | `Macro 31.9%` (`53.9%` / `20.0%` / `50.1%` / `37.0%` / `19.5%` / `10.8%`) | `544.9s` |
| **3D Physics** | `DMControl Suite H` (`500k`) | **`914.6 / 1000`** | optional `neuroaxis-mujoco` |
| **Robotics** | Held-out `LIBERO` + `lerobot_tactile` | **`dt1 0.9456` / `qm 91.0%`** (`tactile_lang_cos 0.9948`) | `292 KiB` tactile adapter |
| **Polyglot Code** | `bench m85` (`n=210`, `7` langs, zero Rosetta) | **`210/210` (`100.0%` Syntax / Pass@1 / Pass@3)** | `62.1s` (`22–37 ms/blk`) |
| **Free Code** | `bench m115` (`Desktop60M`, `n=35`, `7` langs) | **`74.3% Pass@1` / `88.6% Syntax` / `100.0% CopyFid`** (`Python 40%`) | `38.6s` |
| **Deliberative Code** | `bench m116` (`JEPA-2` + `InnerVoice`) | **`debug 83.3%` / `design 87.5%` / `transfer 87.5%`** (`0` unverified, `0` leaks) | `41.8s` |
| **Open Dialogue** | `bench dialogue --open-dialogue` (`n=36` turns) | **`move 100.0%` / `grounding 100.0%` / `0 hall/mint/gib/contra` / `fluent_free 85.7%` / `all_free 80.6%`** | **`197.2 ms/turn` (`165.1 ms/clause`)** |
| **Discourse Director** | `bench dialogue --director` (`n=477` transitions) | **`yield_F1 73.7%` / `cos 0.449`** (`bg_leaks=0`, beats `copy_last` on all 4 langs) | `1.58 ms/step` |
| **Thought Learning** | `bench thought` | `derivation 81.7%` / `graduation 100%` / `gap recall 100%` / `0` leaks | `1.64s` |
| **Self-Monitor (`M113` / `M142-1` / `M142-2c`)** | `Mind's Eye/Ear` (`Looped ConvNeXt V2` + `env_hts_at` + `gl16` `M93`) | **`COCO k1 0.952, k2 0.958` / `SimWorld k1 0.994, k2 0.995` / `ESC-50 k1 0.803, k2 0.857, sel 0.841` / `low_a 0.0%` / `caught 100%` / `recall[Visual] 93.8%/100%` / `recall[Audio] 68.8%/100%/43.8%/93.8% (12/16)`** | `72.9–243.2 ms` |
| **Brain-Code (`M134` / `M140-1`)** | `bench brain-code --strict-gates` (`136.5M` `CpuQ8`, `CodeLangRegistry`) | **`Multi-file 13/13 (100%)` · `Code-Jabber 16/16 (100%)` · `Polyglot 24/24 (100%)` · `zig`/`go` `+100 pp` · `ALL_PASS=true`** | `147.0 MiB` (`141.4 ms/hunk`) |
| **Dialogue Fluidity (`M138` / `M140-3`)** | `bench dialogue-fluid` (`n=24` scenarios / `39` turns, re-entrant `InnerVoice`) | **`faithful 39/39 (100.0%)` · `fluent_faithful 39/39 (100.0%)` · `0` pol_inv/extra/gib/degen/leaks · `distinct_2 0.864` · `rep_open 7.7%`** | `147.0 MiB` (`124.5 ms/sent`, `0.0 MiB` VRAM) |
| **Video LoRA (`M94` / `M142-2c`)** | `simworld2d_detour` / `pushblock_heldout` (`Looped ConvNeXt V2 s2v3`) | **`cyc_cos 0.7242 / 0.6039` · `flick_l1 0.0227 / 0.0242` · `dyn_err 0.0910 / 0.2511`** (beats `copy_prev`) | `453 KiB` (`84.0–95.1 ms/frame`) |
| **Sound Imag. (`M93` / `M142-1`)** | `ESC-50 Fold-5` (`n=64`, zero-shot, `HTS-AT-Tiny` + `gl16`, `cfg=1.5`) | **`slots_only 0.8223` / `slots_plus_detail 0.8194` (`mel_l1 1.968`)** · `oracle_gl16 0.981` · `seam_ola 0.476` | `118.1 ms` (`56.4 MiB`, `0` Vocos) |
| **Theory of Mind** | `tom-bench` | **`100.0%`** (`AUROC 0.872`, `ECE 0.058`) | CPU/core |
| **Active Science** | `scientist-bench` | **`98.6%`** | CPU/core |
| **Recursive Abstr. (`M125`)** | `bench abstraction` (3-tier, `56` skills) | **`T1/T2/T3 100%` (`max_lvl=2`) · `rec -77.3%` · `pred PASS` (`0` noise)** | CPU/core (`69.5 ms`) |
| **Concept Programs (`M128`)** | `list-string` / `workspace-agent` / `self-healing` | **`+50.0 pp` (`70.0%`, `L3`) · `p2_nodes -50.9%` / `p2_tools -49.3%` (`60/60`, `healed=3`) · `10/10` repaired (`0` orphaned)** | CPU/core (`23.9–2098 ms`) |
| **ConceptARC (`M141`)** | `stratified-50-50` / `cross-group-12v4` (pure-CPU `512d` Object-File Hopfield + 3D↔2D bridge, `D-172`) | **`38.8% / 44.2%` (`+2.08 pp @2`, `SU 0.10`, `L3`)** · **`49.2% / 55.8%` (`L3`, `100%` det., `CBOR v4 PASS`)** | CPU/core (`9.3–11.1 s`) |

*\*LoCoMo (`snap-research/locomo`, `CC BY-NC 4.0`, eval-only) uses LLM-free evidence-turn `recall@k`. Remaining perceptual and MCQ gaps reflect compact from-scratch permissive training budgets and flat (non-recursive) concept libraries — directly addressed by the `M125`–`M126` pivot ([docs/PLAN_M125_RECURSIVE_ABSTRACTION.md](docs/PLAN_M125_RECURSIVE_ABSTRACTION.md), `D-131`).*

---

## Offline Pre-Training Cost & Time

Final runs only (excluding superseded experiments and rebuilds). Local jobs ran on an AMD Strix Halo laptop APU (`AMD Radeon 8060S`, `32 GiB` VRAM, `$0` cloud cost); heavy vision/text jobs ran on Google Colab `A100-SXM4-80GB` (`CUDA`) and `VisionDualTower` imagination retrains ran on Google Colab `L4` (`CUDA`).

| Stage | Model / Job | Machine / GPU | Duration | Peak VRAM |
|---|---|---|---:|---:|
| **Stage 1** | `grounding` (`512d` WordNet + permissive vision) | Strix Halo `8060S` (`ROCm`) | `1m 30s` (`90s`) | `< 4 GiB` |
| **Stage 1** | `encoders --audio-only` (`audio_encoder_512d`) | Strix Halo `8060S` (`ROCm`) | `12m 30s` (`750s`) | `< 4 GiB` |
| **Stage 1** | `audio-env` (`HTS-AT-Tiny`, `FSD50K`) | Strix Halo `8060S` (`ROCm BF16`) | `48m 32s` (`2,912s`) | `~10 GiB` |
| **Stage 1** | `text-encoder` (Stage 1+2) | Colab `A100-SXM4-80GB` (`CUDA`) | `29m 08s` (`1,748s`) | `23.1 GiB` |
| **Stage 1** | `text-encoder --long-context` (`M56`) | Colab `A100-SXM4-80GB` (`CUDA`) | `7m 01s` (`421s`) | `~18 GiB` |
| **Stage 1** | `text-encoder --calibrate-only` (`M123-3`) | Strix Halo `8060S` (`Vulkan`) | `10s` | `< 2 GiB` |
| **Stage 1** | `sense-head --include-pt` (`64d` ColBERT) | Colab `A100-SXM4-80GB` (`CUDA`) | `9m 26s` (`566s`) | `63.9 GiB`* |
| **Stage 1** | `vision-dual` (`2D-RoPE 256×256 --multi-scale`, `bs=64`) | Colab `A100-SXM4-80GB` (`CUDA`) | `3h 29m 30s` (`12,570s`) | `18.7 GiB` |
| **Stage 1** | `vision-bind` (native `16×16` fovea + `hub_proj`) | Colab `A100-SXM4-80GB` (`CUDA`) | `25m 28s` (`1,528s`) | `1.0 GiB` |
| **Stage 1** | `trimodal` (`SpatialTemporalPredictor`, `12 ep`) | Strix Halo `8060S` (`ROCm`) | `30m 12s` (`1,812s`) | `~14 GiB` |
| **Stage 2** | `jepa` (`Core v3`) | Strix Halo `8060S` (`ROCm`) | `6m 20s` (`380s`) | `< 8 GiB` |
| **Stage 2** | `jepa-geom` (`M59` + `StasisGate`) | Strix Halo `8060S` (`ROCm`) | `2m 10s` (`130s`) | `< 8 GiB` |
| **Stage 2** | `rim` (`RIM Specialists`) | Strix Halo `8060S` (`ROCm`) | `1m 00s` (`60s`) | `< 4 GiB` |
| **Stage 2** | `policy` (`Active Inference`) | Strix Halo `8060S` (`ROCm`) | `10s` | `< 4 GiB` |
| **Stage 2** | `robotics` (`M51` tactile + JEPA) | Strix Halo `8060S` (`ROCm`) | `4m 20s` (`260s`) | `< 8 GiB` |
| **Stage 2** | `plausibility` (`M53a`) | Strix Halo `8060S` (`ROCm`) | `1m 20s` (`80s`) | `< 4 GiB` |
| **Stage 2** | `wernicke` (`M98`) | Strix Halo `8060S` (`ROCm`) | `1m 30s` (`90s`) | `< 4 GiB` |
| **Stage 2** | `discourse-director` (`M109`) | Strix Halo `8060S` (`ROCm`) | `1m 00s` (`60s`) | `< 4 GiB` |
| **Stage 2** | `speech-stream` (`FastConformer-CTC`) | Strix Halo `8060S` (`ROCm BF16`) | `6m 21s` (`381s`) | `< 12 GiB` |
| **Stage 2** | `router` (`OutputRouter`, 10-ch `M124-6`) | Strix Halo `8060S` (`ROCm`) | `40s` | `< 4 GiB` |
| **Stage 2** | `language` (`en`/`pt`/`es`/`de` packs) | Strix Halo CPU (`flex`) | `7s` | `< 2 GiB` RAM |
| **Stage 3** | `thought_realizer_136m_m138` (unified `136.5M` `ThoughtIR` + `CodeEditIR`, `M126`/`M134`/`M138`, replaces retired `text-vocoder`, `vocoder-adapters`, `code-vocoder`) | Colab `A100-SXM4-80GB` (`CUDA BF16`) | *(see `D-159`/`D-163`)* | `147.0 MiB CpuQ8` (`0.0 MiB` VRAM runtime) |
| **Stage 3** | `sound-imagination` (`M93`, `FSD50K`) | Strix Halo `8060S` (`ROCm`) | `6m 50s` (`410s`) | `< 8 GiB` |
| **Stage 3** | `imagination --arm b` (`M66`, `VisionDualTower`) | Colab `L4` (`CUDA`) | `23m 06s` (`1,386s`) | `11.2 GiB` |
| **Stage 3** | `imagination --arm ref` (`M92`, `VisionDualTower`) | Colab `L4` (`CUDA`) | `24m 16s` (`1,456s`) | `10.9 GiB` |
| **Stage 3** | `imagination-lora` (`M94`, `VisionDualTower`) | Colab `L4` (`CUDA`) | `12m 19s` (`739s`) | `6.5 GiB` |

### Totals (Final Runs Only)

- **Colab `A100-SXM4-80GB` (`CUDA`, `80 GiB` VRAM / `167 GiB` RAM):** **`5h 38m 07s`** (`20,287s`) — `7` jobs, peak VRAM **`78.7 GiB`***, host CPU RAM `< 6 GiB`.
- **Colab `L4` (`CUDA`, `23 GiB` VRAM, `VisionDualTower` `imagination`):** **`59m 41s`** (`3,581s`) — `3` jobs, peak VRAM **`11.2 GiB`**.
- **Local Strix Halo (`AMD Radeon 8060S`, `ROCm/HIP` + `Vulkan`, `32 GiB` VRAM / `30 GiB` RAM, `$0`):** **`2h 35m 41s`** (`9,341s`) — `19` jobs, peak VRAM **`~24 GiB`**.
- **Combined GPU/CPU Compute:** **`9h 13m 29s`** (`33,209s`) producing **`1.16 GiB`** (`1,183 MiB`) of 100% permissive checkpoints.

*\*CubeCL's CUDA allocator retains freed VRAM pools across shapes/steps, so `nvidia-smi` peaks (`63.9 GiB` / `78.7 GiB`) reflect allocator high-water marks rather than minimum required VRAM — the same `Desktop60M` `bs=128` BF16 vocoder ran cleanly inside `32 GiB` VRAM locally on Strix Halo.*

---

## Quickstart

`burn` + `wgpu` runs on **Vulkan** (Linux) or **Metal** (macOS); optional features enable `rocm` or `cuda`.

```bash
# 1. Verify tests & GPU compute (no datasets needed)
cargo nextest run --offline --workspace
cargo run --release -p neuroaxis-cli -- doctor

# 2. Fetch datasets & verify license hygiene (pure-Rust xtask)
cargo run --offline -p neuroaxis-xtask -- --help
cargo run --offline -p neuroaxis-xtask -- audit-licenses

# 3. Train checkpoints (start with `grounding`) and run full leak-free eval
cargo run --release -p neuroaxis-cli -- train --help
cargo run --release -p neuroaxis-cli -- eval --full --session data/sessions/live

# 4. Run live daemon, zero-GPU Web Cockpit (http://127.0.0.1:7878), chat, or inspector
cargo run --release -p neuroaxis-cli -- daemon --curriculum --session data/sessions/live --socket data/sessions/live/neuroaxis.sock
cargo run --release -p neuroaxis-cli -- ui --socket data/sessions/live/neuroaxis.sock --bind 127.0.0.1:7878
cargo run --release -p neuroaxis-cli -- chat
cargo run --release -p neuroaxis-inspector -- --attach data/sessions/live/neuroaxis.sock

# 5. Export / import a checksummed checkpoint + session pack
cargo run --release -p neuroaxis-cli -- pack
```

On macOS Apple Silicon, prefix test runs with `TMPDIR=/tmp` and use `cargo test --workspace -- --test-threads=1`. For optional 3D MuJoCo physics, enable `--features mujoco` on `neuroaxis-mujoco`.

---

## Repository Layout

| Crate | Role |
|---|---|
| `crates/neuroaxis-core` | Pure domain contracts (`ConceptId`, `512d` hub constants, modalities, affect, skills, **`ConceptExpr`/Stitch-MDL/5-layer self-healing**, `ThoughtIR`, math). No `burn`/`image`. |
| `crates/neuroaxis-memory` | Dual-tier associative memory (Hebbian graph, Hopfield bank, AGM revision, CRC32 WAL/CBOR). No `burn`/`image`. |
| `crates/neuroaxis-ingest` | Streaming readers with held-out eval split isolation. No `burn`/`image`. |
| `crates/neuroaxis-grounding` | `512d` contrastive grounding and 3-layer `ContextualTextEncoder`. |
| `crates/neuroaxis-workspace` | `CognitiveEngine`, `JEPA-2 Core v3`, **closed-loop `JEPA-1/2 ↔ ConceptExpr` runtime (`concept_runtime`)**, reasoning/self-healing/synthesis benches, encoders, decoders, daemon, IPC/MCP, Web Cockpit, eval harness. |
| `crates/neuroaxis-cli` | CLI for training, benchmarks, `eval`, `chat`, `daemon`, `ui`, `mcp`, and `pack`. |
| `crates/neuroaxis-xtask` | Pure-Rust dataset downloaders, `TRI1` shard builder, and `audit-licenses`. |
| `crates/neuroaxis-inspector` | Live `egui` + `wgpu` visual EEG and graph inspector. |
| `crates/neuroaxis-mujoco` | Optional FFI-isolated MuJoCo 3D physics embodiment (`--features mujoco`). |

---

## Data & Licenses

No dataset or weight is redistributed in git. Active checkpoints are trained solely on **Permissive** or disclosed **Synthetic-distillable** sources (`0` non-commercial, `0` share-alike, `0` unclear training blockers; verified by `cargo xtask audit-licenses`). Full per-dataset URLs, disclosures, and checkpoint lineage live in [docs/DATA_LICENSES.md](docs/DATA_LICENSES.md).

Code is dual-licensed under [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT), at your option.

## Further Reading

- [docs/PLAN_M140_RUNTIME_AND_ABSTRACTION_CLOSURE.md](docs/PLAN_M140_RUNTIME_AND_ABSTRACTION_CLOSURE.md) — Live runtime wiring, polyglot `CodeRealizerPipeline`, metadata-driven `AudioMonitorEncoder`, emergent/re-entrant `InnerVoice` steering, grounded analogies, `M62` epistemic abstractions, and OOD-gated `JEPA-1` reflex closure (`D-171`, `eval 100.0/100.0`, `769/769` tests).
- [docs/PLAN_M128_CONCEPT_PROGRAMS.md](docs/PLAN_M128_CONCEPT_PROGRAMS.md) — Unified `ConceptExpr` thought-programs, Stitch-MDL compression, 5-layer self-healing repair, and closed-loop `JEPA-1 / JEPA-2` execution (`D-135`–`D-136`).
- [docs/EVAL_CHARTER.md](docs/EVAL_CHARTER.md) — 5-Pillar Brain Evaluation Charter (external zero-memorization benchmarks, Option-2 anti-cheating rule, and 4-column efficiency reporting).
- [docs/PLAN_M125_RECURSIVE_ABSTRACTION.md](docs/PLAN_M125_RECURSIVE_ABSTRACTION.md) — `ThoughtIR`-first output (Option 2 local dumb mouth → Option 1 dedicated `100M–300M` realizer) + Recursive Concept/Abstraction Invention Loop (`D-132`).
- [ROADMAP.md](ROADMAP.md) — Milestone contracts, dependency DAG, rejected paths, and upcoming tracks (`M129`, `M126`, `M76c`).
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Living system design, active checkpoint inventory, and ADR index.
- [docs/JOURNAL.md](docs/JOURNAL.md) — Chronological engineering log, A/B experiments, `D-127`–`D-171`.
- [docs/DATA_LICENSES.md](docs/DATA_LICENSES.md) — Dataset licence audit and checkpoint lineage.
- [docs/REFERENCES.md](docs/REFERENCES.md) — Verified paper reference registry.
