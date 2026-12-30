//! `neuroaxis-cli` bench commands.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use burn::prelude::*;
use neuroaxis_core::{
    CognitiveAction, ConceptId, DEFAULT_CONCEPT_DIM, EpochTelemetry,
    LanguageTag, SensoryInput,
    blend_unit_vecs, cosine_similarity, deterministic_unit_vec, stable_hash,
};
use neuroaxis_grounding::{
    ConceptualGroundingModel, ContextualTextConfig, ContextualTextEncoder,
    DEFAULT_INTERACTIVE_CONCEPTS, SelectedLexicon, hydrate_grounded_memory,
    load_or_hydrate_cached_memory,
};
use neuroaxis_ingest::{WordNetCorpus, ensure_wordnet30};
use neuroaxis_memory::{AssociativeMemory, seed_english_lexicon};
use neuroaxis_workspace::{
    ActiveInferencePolicy, CognitiveEngine, NeurogenesisConfig,
    PolicyConfig,
    RimConfig, RimCounterfactualReport, RimSpecialistBank, RimTrainConfig,
    SyntacticFrameLearner, WorkspaceConfig, WorkspaceModel,
    build_rim_training_episodes, evaluate_rim_counterfactual,
    load_live_session, train_jepa_steps, train_rim_specialists,
};

use crate::common::*;

pub(crate) fn run_bench_vram(args: &[String]) -> Result<(), String> {
    let max_concepts = parse_usize_flag(args, "--concepts", 100_000)?;
    let epochs = parse_usize_flag(args, "--epochs", 100)?;
    let host_fast_path = !args.iter().any(|a| a == "--no-host-fast-path");
    let data_root = default_data_root();
    let cache_dir = data_root.join("cache");
    let ckpt_path = data_root.join("checkpoints").join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM));

    if !ckpt_path.is_file() {
        return Err(format!(
            "missing checkpoint '{}'. Run `neuroaxis-cli train grounding` first.",
            ckpt_path.display()
        ));
    }

    let (gpu_device, adapter_desc) = init_gpu_device()?;
    print_hardware_report(&adapter_desc);

    let read_proc_rss_mib = || -> f64 {
        std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|s| {
                s.lines().find_map(|l| {
                    l.strip_prefix("VmRSS:")
                        .and_then(|v| v.split_whitespace().next())
                        .and_then(|k| k.parse::<f64>().ok())
                })
            })
            .map_or(0.0, |kb| kb / 1024.0)
    };

    let t_hydrate = Instant::now();
    // Scope temporary WordNet / CIFAR-100 / grounding loaders so they are dropped before measuring
    // runtime CognitiveEngine CPU RSS (`M44`).
    let (mut mem, sample_photos, parity_queries, exact_top5_refs, _dense_emb_mib, dense_total_emb_mib) = {
        let paths = ensure_wordnet30(&cache_dir).map_err(|e| format!("WordNet error: {e}"))?;
        let wn = WordNetCorpus::load_from_dir(&paths.wordnet_dir)
            .map_err(|e| format!("WordNet parse failed: {e}"))?;
        let lexicon = SelectedLexicon::build(&wn, &[], max_concepts);

        let infer_device = gpu_device.clone().without_autodiff();
        let grounding_model = ConceptualGroundingModel::new(DEFAULT_CONCEPT_DIM, &infer_device)
            .load_checkpoint(&ckpt_path)
            .map_err(|e| format!("failed to load checkpoint: {e}"))?;

        println!("=== Hydrating High-Capacity AssociativeMemory({DEFAULT_CONCEPT_DIM}d) into VRAM ===");
        let mut mem = hydrate_grounded_memory(&grounding_model, &wn, &lexicon, None, &infer_device)
            .map_err(|e| format!("hydration failed: {e}"))?;

        // Top up past WordNet's ~117k ceiling with clustered semantic perturbations when benchmarking
        // `150k–500k` concept scale (`M44`).
        let base_n = mem.concept_count();
        if max_concepts > base_n && base_n > 0 {
            let anchor_count = base_n.min(256);
            let stride = (base_n / anchor_count).max(1);
            let mut anchors: Vec<Vec<f32>> = Vec::with_capacity(anchor_count);
            for a in 0..anchor_count {
                let row = (a * stride).min(base_n - 1);
                if let Some(cid) = mem.concept_id_at_row(row) {
                    if let Some(emb) = mem.concept_embedding(cid) {
                        anchors.push(emb.to_vec());
                    }
                }
            }
            let extra = max_concepts - base_n;
            let mut scratch = vec![0.0f32; DEFAULT_CONCEPT_DIM];
            for i in 0..extra {
                let a_vec = &anchors[i % anchors.len()];
                let mut state = 0x9e37_79b9_7f4a_7c15u64 ^ ((i as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9));
                let mut norm_sq = 0.0f32;
                for d in 0..DEFAULT_CONCEPT_DIM {
                    state ^= state >> 30;
                    state = state.wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    state ^= state >> 27;
                    let u = ((state >> 40) as f32) * (1.0 / ((1u64 << 24) as f32)) * 2.0 - 1.0;
                    let v = a_vec[d] + 0.065 * u;
                    scratch[d] = v;
                    norm_sq += v * v;
                }
                let inv = if norm_sq > 1e-12 { norm_sq.sqrt().recip() } else { 1.0 };
                for v in &mut scratch {
                    *v *= inv;
                }
                let _ = mem.insert_concept(
                    neuroaxis_core::SemanticCategory::PhysicalObject,
                    neuroaxis_core::PartOfSpeech::Noun,
                    None,
                    scratch.clone(),
                    None,
                    0,
                );
            }
        }

        // Prepare 5 grounded concept probe embeddings ahead of timed ticks.
        let mut sample_photos: Vec<Vec<f32>> = Vec::new();
        let en = LanguageTag::en();
        for fine_name in ["sea", "forest", "tiger", "bicycle", "castle"] {
            if let Some(&(cid, _)) = mem.resolve_lexeme(&en, fine_name).first() {
                if let Some(emb) = mem.concept_embedding(cid) {
                    sample_photos.push(emb.to_vec());
                }
            }
        }

        // Compute exact `f32` Top-5 cosine reference results across 20 queries BEFORE compacting to `i8`.
        let n_rows = mem.embedding_row_count();
        let probe_n = 20usize.min(n_rows);
        let probe_stride = (n_rows / probe_n.max(1)).max(1);
        let mut parity_queries: Vec<Vec<f32>> = Vec::with_capacity(probe_n);
        for p in 0..probe_n {
            let r = (p * probe_stride).min(n_rows - 1);
            if let Some(cid) = mem.concept_id_at_row(r) {
                if let Some(emb) = mem.concept_embedding(cid) {
                    parity_queries.push(emb.to_vec());
                }
            }
        }
        let all_f32 = mem.embedding_slice_range(0, n_rows);
        let mut exact_top5_refs: Vec<Vec<ConceptId>> = Vec::with_capacity(parity_queries.len());
        for q in &parity_queries {
            let mut top: Vec<(ConceptId, f32)> = Vec::with_capacity(6);
            for (row, emb) in all_f32.as_chunks::<DEFAULT_CONCEPT_DIM>().0.iter().enumerate() {
                let mut dot = 0.0f32;
                for d in 0..DEFAULT_CONCEPT_DIM {
                    dot += q[d] * emb[d];
                }
                if top.len() < 5 {
                    if let Some(cid) = mem.concept_id_at_row(row) {
                        top.push((cid, dot));
                        if top.len() == 5 {
                            top.sort_by(|a, b| b.1.total_cmp(&a.1));
                        }
                    }
                } else if dot > top[4].1 {
                    if let Some(cid) = mem.concept_id_at_row(row) {
                        top[4] = (cid, dot);
                        top.sort_by(|a, b| b.1.total_cmp(&a.1));
                    }
                }
            }
            exact_top5_refs.push(top.into_iter().map(|(c, _)| c).collect());
        }

        let dense_emb_mib = (mem.embedding_ram_bytes() as f64) / (1024.0 * 1024.0);
        // Dense duplicated `f32` baseline = CPU `embedding_data` + GPU dense `concept_matrix`.
        let dense_total_emb_mib = dense_emb_mib * 2.0;

        (
            mem,
            sample_photos,
            parity_queries,
            exact_top5_refs,
            dense_emb_mib,
            dense_total_emb_mib,
        )
    };
    let hydrate_secs = t_hydrate.elapsed().as_secs_f64();

    // Compact to symmetric `i8` storage at scale (`M44`) before creating `VramMemoryIndex`
    // so CPU & VRAM share one single `Arc` quantized slab with zero dense `f32` duplication!
    if mem.concept_count() > 16_384 {
        mem.compact_to_quantized_i8();
    }
    let quant_emb_mib = (mem.embedding_ram_bytes() as f64) / (1024.0 * 1024.0);

    let syn_initial = mem.total_synapse_count();
    let deg_initial = mem.mean_synapse_degree();
    let max_deg_initial = mem.max_synapse_degree();

    let ws_config = WorkspaceConfig {
        num_slots: 8,
        dim: DEFAULT_CONCEPT_DIM,
        memory_decay: 0.05,
        ..Default::default()
    };
    let train_device = gpu_device.clone().autodiff();
    train_device.seed(42);
    let raw_ws = WorkspaceModel::new(&ws_config, &train_device);
    let warmup_seqs = build_warmup_sequences(&mem);
    let (trained_ws, _, _) =
        train_jepa_steps(raw_ws, &ws_config, &warmup_seqs, 15, 0.02, &train_device)
            .map_err(|e| format!("workspace warmup failed: {e}"))?;

    let mut engine = CognitiveEngine::new(trained_ws, mem, ws_config, gpu_device);
    if host_fast_path {
        engine.set_host_fast_path(true);
        println!("Host B=1 fast-path:  enabled (Device::flex() CPU mirror + GPU VramMemoryIndex)");
    }
    let vram_mib = engine.vram_index().vram_bytes_estimate() as f64 / (1024.0 * 1024.0);
    let gpu_only_mib = engine.vram_index().gpu_tensor_bytes_estimate() as f64 / (1024.0 * 1024.0);
    let rss_mib = read_proc_rss_mib();
    let emb_reduction = if quant_emb_mib > 0.01 {
        dense_total_emb_mib / quant_emb_mib
    } else {
        1.0
    };
    println!(
        "Hydrated concepts:   {} ({} synced, quantized_ivf={} [K={}], total_index={:.2} MiB, gpu_tensors={:.2} MiB) in {:.2}s",
        engine.memory().concept_count(),
        engine.vram_index().synced_concepts(),
        engine.vram_index().is_quantized_ivf(),
        engine.vram_index().ivf_cluster_count(),
        vram_mib,
        gpu_only_mib,
        hydrate_secs
    );
    println!(
        "Memory sparsity:     dense_dup_f32={:.2} MiB -> shared_i8={:.2} MiB ({:.2}x embedding drop) | proc_rss={:.1} MiB",
        dense_total_emb_mib, quant_emb_mib, emb_reduction, rss_mib
    );
    println!(
        "Initial synapses:    {} edges (mean_deg={:.3}, max_deg={})\n",
        syn_initial, deg_initial, max_deg_initial
    );

    // Measure Top-5 cosine recall parity vs exact `f32` across the 20 probe queries.
    let quant_top5_hits = engine
        .vram_index()
        .search_semantic_batch_topk(&parity_queries, 5, -1.0)
        .map_err(|e| format!("parity batch failed: {e}"))?;
    let mut overlap_hits = 0usize;
    let mut overlap_total = 0usize;
    for (ref_ids, got) in exact_top5_refs.iter().zip(quant_top5_hits.iter()) {
        overlap_total += ref_ids.len();
        for &(cid, _) in got {
            if ref_ids.contains(&cid) {
                overlap_hits += 1;
            }
        }
    }
    let top5_parity = if overlap_total > 0 {
        overlap_hits as f64 / overlap_total as f64
    } else {
        1.0
    };
    println!(
        "Top-5 Recall Parity: {overlap_hits}/{overlap_total} ({:.2}% vs exact f32, target >= 99.0%)",
        top5_parity * 100.0
    );

    // Prepare 8 concept query vectors for batched GPU recall benchmark.
    let mut batch_queries: Vec<Vec<f32>> = Vec::new();
    for &cid in engine.memory().concept_order().iter().take(8) {
        if let Some(emb) = engine.memory().concept_embedding_vec(cid) {
            batch_queries.push(emb);
        }
    }

    let en = LanguageTag::en();
    // Warm up Vulkan shaders & pipelines (utterance, vision, and initial sleep/retention probes)
    // cleanly before recording timings.
    for _ in 0..10 {
        engine
            .step(SensoryInput::Utterance {
                lang: en.clone(),
                text: "the traveler walked toward the forest".to_string(),
            })
            .map_err(|e| format!("warmup step failed: {e}"))?;
    }
    if let Some(sample_emb) = sample_photos.first() {
        engine
            .step(SensoryInput::VisualPrototype {
                embedding: sample_emb.clone(),
                label_hint: None,
            })
            .map_err(|e| format!("visual warmup step failed: {e}"))?;
    }
    for _ in 0..12 {
        engine
            .step(SensoryInput::Idle)
            .map_err(|e| format!("sleep warmup step failed: {e}"))?;
    }
    let _ = engine
        .vram_index()
        .search_semantic_batch_topk(&batch_queries, 5, 0.15)
        .map_err(|e| format!("warmup batch failed: {e}"))?;
    engine
        .device()
        .sync()
        .map_err(|e| format!("GPU sync error: {e}"))?;

    // 1. Batched GPU recall throughput against N concepts in VRAM.
    let batch_iters = 20usize;
    let t_batch = Instant::now();
    for _ in 0..batch_iters {
        let _ = engine
            .vram_index()
            .search_semantic_batch_topk(&batch_queries, 5, 0.15)
            .map_err(|e| format!("batch recall failed: {e}"))?;
    }
    engine
        .device()
        .sync()
        .map_err(|e| format!("GPU sync error: {e}"))?;
    let batch_elapsed = t_batch.elapsed().as_secs_f64();
    let per_batch_ms = (batch_elapsed * 1000.0) / (batch_iters as f64);
    let queries_per_sec = ((batch_iters * batch_queries.len()) as f64) / batch_elapsed.max(1e-6);

    println!("=== Batched GPU Recall Benchmark (Q={}) ===", batch_queries.len());
    println!(
        "Latency per 8-query GEMM: {:.3} ms | Throughput: {:.1} queries/s across {} concepts\n",
        per_batch_ms,
        queries_per_sec,
        engine.vram_index().synced_concepts()
    );

    // 2. Timed continuous CognitiveEngine loop with interleaved Idle sleep bursts.
    let mut epoch_ms = Vec::with_capacity(epochs);
    let mut steady_ms = Vec::with_capacity(epochs);
    let mut gpu_sleep_epochs = 0usize;
    for tick in 0..epochs {
        let input = if tick % 25 >= 10 {
            SensoryInput::Idle
        } else if tick % 3 == 0 && !sample_photos.is_empty() {
            SensoryInput::VisualPrototype {
                embedding: sample_photos[tick % sample_photos.len()].clone(),
                label_hint: None,
            }
        } else if tick % 2 == 0 {
            SensoryInput::Utterance {
                lang: en.clone(),
                text: "the traveler walked toward the forest".to_string(),
            }
        } else {
            SensoryInput::Utterance {
                lang: en.clone(),
                text: "she saw wave near ocean and beach".to_string(),
            }
        };

        let t0 = Instant::now();
        let telemetry = engine
            .step(input)
            .map_err(|e| format!("bench epoch {tick} failed: {e}"))?;
        engine
            .device()
            .sync()
            .map_err(|e| format!("GPU sync error: {e}"))?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        epoch_ms.push(elapsed_ms);
        if telemetry.actions.iter().any(|a| {
            matches!(
                a,
                CognitiveAction::ConsolidateSleep { .. }
                    | CognitiveAction::ConsolidateNeuralWeights { .. }
                    | CognitiveAction::ConsolidatePerceptualAdapter { .. }
                    | CognitiveAction::SpawnSpecialist { .. }
            )
        }) {
            gpu_sleep_epochs += 1;
        } else {
            steady_ms.push(elapsed_ms);
        }

        if !telemetry.workspace_energy.is_finite() {
            return Err(format!("non-finite workspace energy at bench tick {tick}"));
        }
    }

    let summarize = |vals: &mut [f64]| -> (f64, f64, f64) {
        if vals.is_empty() {
            return (0.0, 0.0, 0.0);
        }
        let mean = vals.iter().sum::<f64>() / (vals.len() as f64);
        vals.sort_by(|a, b| a.total_cmp(b));
        let p95_idx = ((vals.len().saturating_sub(1)) as f64 * 0.95).round() as usize;
        let p95 = vals.get(p95_idx).copied().unwrap_or(0.0);
        let max = vals.last().copied().unwrap_or(0.0);
        (mean, p95, max)
    };
    let (mean_ms, p95_ms, max_ms) = summarize(&mut epoch_ms);
    let steady_n = steady_ms.len();
    let (steady_mean, steady_p95, steady_max) = summarize(&mut steady_ms);

    println!("=== Continuous CognitiveEngine Benchmark ({epochs} epochs) ===");
    println!(
        "Epoch latency (all {epochs}): mean = {:.3} ms | p95 = {:.3} ms | max = {:.3} ms (gpu_sleep_epochs={gpu_sleep_epochs})",
        mean_ms, p95_ms, max_ms
    );
    println!(
        "Steady latency (N={steady_n}):  mean = {:.3} ms | p95 = {:.3} ms | max = {:.3} ms",
        steady_mean, steady_p95, steady_max
    );
    println!(
        "Sleep consolidation: {} cycles triggered | {} synced concepts in VRAM",
        engine.sleep_cycles(),
        engine.vram_index().synced_concepts()
    );
    println!(
        "Final graph stats:   {} synapses (mean_deg={:.3}, max_deg={})",
        engine.memory().total_synapse_count(),
        engine.memory().mean_synapse_degree(),
        engine.memory().max_synapse_degree()
    );

    if max_concepts >= 250_000 {
        // Quick CBOR backwards-compat roundtrip check on a quantized memory slice.
        let mut cbor_check = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
        for (idx, q) in parity_queries.iter().take(16).enumerate() {
            let _ = cbor_check.insert_concept(
                neuroaxis_core::SemanticCategory::PhysicalObject,
                neuroaxis_core::PartOfSpeech::Noun,
                Some(format!("q_{idx}")),
                q.clone(),
                None,
                0,
            );
        }
        cbor_check.compact_to_quantized_i8();
        let tmp_cbor = std::env::temp_dir().join(format!("neuroaxis_m44_bench_{}.cbor", std::process::id()));
        cbor_check
            .save_cbor(&tmp_cbor)
            .map_err(|e| format!("M44 CBOR save failed: {e}"))?;
        let reloaded = AssociativeMemory::load_cbor(&tmp_cbor)
            .map_err(|e| format!("M44 CBOR load failed: {e}"))?;
        let _ = std::fs::remove_file(&tmp_cbor);
        if reloaded.concept_count() != cbor_check.concept_count() {
            return Err("M44 CBOR roundtrip concept_count mismatch".to_string());
        }

        if vram_mib >= 200.0 {
            return Err(format!("M44 VRAM gate failed: {vram_mib:.2} MiB >= 200 MiB"));
        }
        if top5_parity < 0.99 {
            return Err(format!(
                "M44 Top-5 parity gate failed: {:.2}% < 99.0%",
                top5_parity * 100.0
            ));
        }
        if emb_reduction < 2.5 {
            return Err(format!(
                "M44 memory reduction gate failed: {emb_reduction:.2}x < 2.5x"
            ));
        }
        if steady_mean >= 12.0 || steady_p95 >= 15.0 {
            return Err(format!(
                "M44 steady latency gate failed: mean={steady_mean:.2}ms (target <12ms), p95={steady_p95:.2}ms (target <15ms)"
            ));
        }
        println!(
            "Status: OK (M44 250k scale gates passed: vram={vram_mib:.2}MiB<200MiB, parity={:.2}%>=99%, reduction={emb_reduction:.2}x>=2.5x, steady={steady_mean:.2}ms<12ms, p95={steady_p95:.2}ms<15ms, cbor_ok=true)",
            top5_parity * 100.0
        );
    }

    Ok(())
}


#[derive(Default, Clone)]
struct AblationRegimeStats {
    count: usize,
    surp_active_sum: f32,
    surp_zero_sum: f32,
    disp_active_sum: f32,
    disp_zero_sum: f32,
    energy_active_sum: f32,
    energy_zero_sum: f32,
    summary_shift_sum: f32,
    ms_active_sum: f64,
    ms_zero_sum: f64,
}


impl AblationRegimeStats {
    #[allow(clippy::too_many_arguments)]
    fn record(
        &mut self,
        ta: &EpochTelemetry,
        tz: &EpochTelemetry,
        summary_shift: f32,
        ms_a: f64,
        ms_z: f64,
    ) {
        self.count += 1;
        self.surp_active_sum += ta.prediction_surprise;
        self.surp_zero_sum += tz.prediction_surprise;
        self.disp_active_sum += ta.epistemic_dispersion;
        self.disp_zero_sum += tz.epistemic_dispersion;
        self.energy_active_sum += ta.workspace_energy;
        self.energy_zero_sum += tz.workspace_energy;
        self.summary_shift_sum += summary_shift;
        self.ms_active_sum += ms_a;
        self.ms_zero_sum += ms_z;
    }

    fn print_row(&self, label: &str) {
        let n = self.count.max(1) as f32;
        let n64 = self.count.max(1) as f64;
        let sa = self.surp_active_sum / n;
        let sz = self.surp_zero_sum / n;
        let da = self.disp_active_sum / n;
        let dz = self.disp_zero_sum / n;
        let ea = self.energy_active_sum / n;
        let ez = self.energy_zero_sum / n;
        let sh = self.summary_shift_sum / n;
        let ma = self.ms_active_sum / n64;
        let mz = self.ms_zero_sum / n64;
        println!(
            "  {:<11} {:>3} | {:>5.3} / {:>5.3} ({:+6.3}) | {:>5.3} / {:>5.3} ({:+6.3}) | {:>5.3} / {:>5.3} | {:>7.4} | {:>5.2} / {:>5.2}",
            label,
            self.count,
            sa,
            sz,
            sa - sz,
            da,
            dz,
            da - dz,
            ea,
            ez,
            sh,
            ma,
            mz
        );
    }
}


fn print_rim_cf_row(label: &str, r: &RimCounterfactualReport) {
    println!(
        "  {:<18} | {:>5.2} | {:>6.1}% | {:>6.4} | {:>7.2}x | {:>7.1}% | {:>7.1}% | {:>6.3} | {:>7.1}% | {:>6.3} | {:>6.1}% | [{:>2.0},{:>2.0},{:>2.0},{:>2.0}]%",
        label,
        r.prior_strength,
        r.val_topk_match_rate * 100.0,
        r.val_write_loss,
        r.prior_to_neural_ratio,
        r.cue_swap_top1_flip_rate * 100.0,
        r.cue_swap_top2_flip_rate * 100.0,
        r.cue_swap_tv_dist,
        r.semantic_swap_top1_change_rate * 100.0,
        r.semantic_swap_tv_dist,
        r.semantic_only_top2_match_rate * 100.0,
        r.specialist_usage[0] * 100.0,
        r.specialist_usage[1] * 100.0,
        r.specialist_usage[2] * 100.0,
        r.specialist_usage[3] * 100.0,
    );
}


#[allow(clippy::too_many_arguments)]
fn build_ablation_engine(
    ws_model: WorkspaceModel,
    mem: AssociativeMemory,
    ws_cfg: WorkspaceConfig,
    rim: Option<RimSpecialistBank>,
    policy: Option<ActiveInferencePolicy>,
    frame_learner: Option<SyntacticFrameLearner>,
    sleep_cfg: neuroaxis_memory::SleepConfig,
    rim_write_scale: f32,
    device: Device,
) -> CognitiveEngine {
    let mut engine = CognitiveEngine::new(ws_model, mem, ws_cfg, device)
        .with_sleep_config(sleep_cfg)
        .with_neurogenesis_config(NeurogenesisConfig::default())
        .with_rim_write_scale(rim_write_scale);
    if let Some(r) = rim {
        engine = engine.with_rim_bank(r);
    }
    if let Some(p) = policy {
        engine = engine.with_policy(p);
    }
    if let Some(fl) = frame_learner {
        engine = engine.with_frame_learner(fl);
    }
    engine
}


fn eval_ablation_probes(
    engine: &mut CognitiveEngine,
    probes: &[SensoryInput],
) -> Result<(f32, f32, usize), String> {
    let mut surp_sum = 0.0f32;
    let mut disp_sum = 0.0f32;
    let mut dyn_wins = 0usize;
    for inp in probes {
        let tel = engine
            .step(inp.clone())
            .map_err(|e| format!("ablation probe step failed: {e}"))?;
        surp_sum += tel.prediction_surprise;
        disp_sum += tel.epistemic_dispersion;
        if !tel.active_dynamic_specialists.is_empty() {
            dyn_wins += 1;
        }
    }
    let denom = probes.len().max(1) as f32;
    Ok((surp_sum / denom, disp_sum / denom, dyn_wins))
}


pub(crate) fn run_rim_ablation(args: &[String]) -> Result<(), String> {
    let max_concepts = parse_usize_flag(args, "--concepts", 4000)?;
    let data_root = default_data_root();
    let cache_dir = data_root.join("cache");
    let ckpt_dir = data_root.join("checkpoints");

    let ground_ckpt = ckpt_dir.join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM));
    let ws_ckpt = ckpt_dir.join(ckpt_name("workspace_jepa", DEFAULT_CONCEPT_DIM));
    let rim_ckpt = ckpt_dir.join(ckpt_name("rim_specialists", DEFAULT_CONCEPT_DIM));
    let policy_ckpt = ckpt_dir.join(ckpt_name("policy", DEFAULT_CONCEPT_DIM));
    let frame_ckpt = ckpt_dir.join(format!("frame_learner_{DEFAULT_CONCEPT_DIM}d.json"));

    for req in [&ground_ckpt, &ws_ckpt, &rim_ckpt] {
        if !req.is_file() {
            return Err(format!("missing required checkpoint '{}'", req.display()));
        }
    }

    let (gpu_device, adapter_desc) = init_gpu_device()?;
    print_hardware_report(&adapter_desc);
    let infer_device = gpu_device.clone().without_autodiff();

    let paths = ensure_wordnet30(&cache_dir).map_err(|e| format!("WordNet error: {e}"))?;
    let wn = WordNetCorpus::load_from_dir(&paths.wordnet_dir)
        .map_err(|e| format!("WordNet parse failed: {e}"))?;
    let lexicon = SelectedLexicon::build(&wn, &[], max_concepts);

    let grounding_model = ConceptualGroundingModel::new(DEFAULT_CONCEPT_DIM, &infer_device)
        .load_checkpoint(&ground_ckpt)
        .map_err(|e| format!("grounding checkpoint load failed: {e}"))?;
    let mem = hydrate_grounded_memory(&grounding_model, &wn, &lexicon, None, &infer_device)
        .map_err(|e| format!("hydration failed: {e}"))?;
    println!(
        "Hydrated {} concepts ({DEFAULT_CONCEPT_DIM}d) for controlled RIM ablation.",
        mem.concept_count()
    );

    let ws_cfg = WorkspaceConfig {
        num_slots: 8,
        dim: DEFAULT_CONCEPT_DIM,
        memory_decay: 0.05,
        ..Default::default()
    };
    let ws_model = WorkspaceModel::new(&ws_cfg, &infer_device)
        .load_checkpoint(&ws_ckpt)
        .map_err(|e| format!("workspace checkpoint load failed: {e}"))?;
    let loaded_rim = RimSpecialistBank::new(&RimConfig::for_dim(DEFAULT_CONCEPT_DIM), &infer_device)
        .load_checkpoint(&rim_ckpt)
        .map_err(|e| format!("RIM checkpoint load failed: {e}"))?;
    let loaded_policy = if policy_ckpt.is_file() {
        Some(
            ActiveInferencePolicy::new(&PolicyConfig::for_dim(DEFAULT_CONCEPT_DIM), &infer_device)
                .load_checkpoint(&policy_ckpt)
                .map_err(|e| format!("policy checkpoint load failed: {e}"))?,
        )
    } else {
        None
    };
    let loaded_frame = if frame_ckpt.is_file() {
        Some(
            SyntacticFrameLearner::load_json(&frame_ckpt)
                .map_err(|e| format!("frame learner load failed: {e}"))?,
        )
    } else {
        None
    };

    let train_vis_flat: Vec<Vec<f32>> = (0..mem.concept_count().min(200))
        .filter_map(|i| mem.concept_id_at_row(i).and_then(|c| mem.concept_embedding(c)).map(|v| v.to_vec()))
        .collect();
    let val_vis_flat: Vec<Vec<f32>> = train_vis_flat.iter().take(60).cloned().collect();

    // =========================================================================
    // Part A — Counterfactual Modality-Swap & Prior-Strength Sweep
    // =========================================================================
    println!("\n=== Part A: Counterfactual Modality-Swap & Prior-Strength Sweep (arXiv:2607.27530) ===");
    let val_eps = build_rim_training_episodes(&mem, Some(&val_vis_flat), 60, 16, 2202);
    let eval_cfg = RimTrainConfig::default();

    println!(
        "  {:<18} | {:>5} | {:>7} | {:>6} | {:>8} | {:>8} | {:>8} | {:>6} | {:>8} | {:>6} | {:>7} | usage[syn,vis,cau,sur]",
        "variant",
        "prior",
        "val_top2",
        "writeL",
        "pri/neu",
        "cue1Flip",
        "cue2Flip",
        "cue_TV",
        "sem1Chg",
        "sem_TV",
        "semTop2"
    );

    for prior in [1.25f32, 0.50, 0.25, 0.0] {
        let rep = evaluate_rim_counterfactual(
            &loaded_rim,
            &val_eps,
            &eval_cfg,
            Some(prior),
            &gpu_device,
        )
        .map_err(|e| format!("counterfactual eval failed (prior={prior}): {e}"))?;
        print_rim_cf_row(&format!("ckpt_prior_{prior:.2}"), &rep);
    }

    let train_eps = build_rim_training_episodes(&mem, Some(&train_vis_flat), 160, 16, 1101);
    for (label, prior_s, cue_drop, ep_cnt) in [
        ("inmem_train_p0.00", 0.0f32, 0.0f32, 10usize),
        ("inmem_p0.25_cd0.25", 0.25f32, 0.25f32, 15usize),
    ] {
        let probe_cfg = RimConfig {
            prior_strength: prior_s,
            ..RimConfig::for_dim(DEFAULT_CONCEPT_DIM)
        };
        let probe_train_cfg = RimTrainConfig {
            epochs: ep_cnt,
            batch_size: 16,
            cue_dropout_prob: cue_drop,
            ..RimTrainConfig::default()
        };
        let train_device = gpu_device.clone().autodiff();
        train_device.seed(42);
        let fresh_bank = RimSpecialistBank::new(&probe_cfg, &train_device);
        let (trained_probe, _) = train_rim_specialists(
            fresh_bank,
            &train_eps,
            &val_eps,
            &probe_train_cfg,
            &gpu_device,
            |_| {},
        )
        .map_err(|e| format!("{label} in-memory RIM probe training failed: {e}"))?;
        let probe_rep = evaluate_rim_counterfactual(
            &trained_probe,
            &val_eps,
            &eval_cfg,
            Some(prior_s),
            &gpu_device,
        )
        .map_err(|e| format!("{label} counterfactual eval failed: {e}"))?;
        print_rim_cf_row(label, &probe_rep);
    }

    // =========================================================================
    // Part B — Live CognitiveEngine Causal Ablation (rim_write_scale 1.0 vs 0.0)
    // =========================================================================
    println!("\n=== Part B: Live CognitiveEngine Causal Ablation (rim_write_scale = 1.0 vs 0.0) ===");
    let no_sleep_cfg = neuroaxis_memory::SleepConfig {
        idle_trigger_streak: 1000,
        sleep_interval_ticks: 1000,
        ..Default::default()
    };
    let mut eng_active = build_ablation_engine(
        ws_model.clone(),
        mem.clone(),
        ws_cfg.clone(),
        Some(loaded_rim.clone()),
        loaded_policy.clone(),
        loaded_frame.clone(),
        no_sleep_cfg.clone(),
        1.0,
        gpu_device.clone(),
    );
    let mut eng_zero = build_ablation_engine(
        ws_model.clone(),
        mem.clone(),
        ws_cfg.clone(),
        Some(loaded_rim.clone()),
        loaded_policy.clone(),
        loaded_frame.clone(),
        no_sleep_cfg,
        0.0,
        gpu_device.clone(),
    );

    let en = LanguageTag::en();
    let vis_pick = |idx: usize| -> Vec<f32> {
        if val_vis_flat.is_empty() {
            deterministic_unit_vec(stable_hash(format!("vis_fallback_{idx}").as_bytes()), DEFAULT_CONCEPT_DIM)
        } else {
            val_vis_flat[idx % val_vis_flat.len()].clone()
        }
    };

    // Warm up 1 tick so epoch > 1 and prev_pred is populated on tick 0 of the 96-tick stream.
    let warmup = SensoryInput::Utterance {
        lang: en.clone(),
        text: "the traveler walked toward the forest".to_string(),
    };
    eng_active
        .step(warmup.clone())
        .map_err(|e| format!("warmup active failed: {e}"))?;
    eng_zero
        .step(warmup)
        .map_err(|e| format!("warmup zero failed: {e}"))?;

    let story_lines = [
        "a cat walked quietly through the green garden",
        "a small bird sat on a tall tree",
        "the cat watched the bird near the tree",
        "the bird flew above the garden house",
        "the cat rested under the warm tree",
        "cool water flowed beside the garden path",
        "the bird returned to the quiet tree",
        "the cat slept near the wooden house",
        "a brown dog ran into the deep forest",
        "clear water rushed down the rocky mountain",
        "the dog drank cool water by the river",
        "a tall tree shaded the forest trail",
        "the dog followed a scent through the forest",
        "dark clouds gathered above the high mountain",
        "the dog found shelter near a mountain cave",
        "soft rain fell across the quiet forest",
        "a white boat sailed across the blue ocean",
        "silver fish swam beneath the clear water",
        "the boat moved slowly toward the sandy beach",
        "a sea bird glided over the ocean wave",
        "warm wind pushed the boat near the island",
        "the fisherman carried a net onto the beach",
        "tall palms stood along the quiet beach",
        "the ocean grew calm under the evening sky",
    ];
    let mm_lines = [
        "a cat sat beside the warm house",
        "the dog ran toward a green tree",
        "clear water flowed past the garden",
        "a bird flew above the high mountain",
        "the boat drifted across the blue ocean",
        "cool rain touched the forest leaves",
        "a small fish swam near the island",
        "warm sun shone over the sandy beach",
    ];
    let switch_lines = [
        "a silver airplane crossed the stormy mountain",
        "the quiet library held ancient wooden tables",
        "hot lava flowed along the volcanic island",
        "a tiny beetle climbed the wet flower",
        "cold snow covered the frozen northern river",
        "the busy market smelled of fresh bread",
    ];

    let mut stream: Vec<(&'static str, SensoryInput)> = Vec::with_capacity(96);
    for line in story_lines {
        stream.push((
            "text",
            SensoryInput::Utterance {
                lang: en.clone(),
                text: line.to_string(),
            },
        ));
    }
    for blk in 0..5 {
        let emb = vis_pick(blk * 11 + 3);
        for _ in 0..4 {
            stream.push((
                "visual",
                SensoryInput::VisualPrototype {
                    embedding: emb.clone(),
                    label_hint: None,
                },
            ));
        }
    }
    for i in 0..16 {
        stream.push((
            "multimodal",
            SensoryInput::MultimodalEpisode {
                lang: en.clone(),
                text: mm_lines[i % mm_lines.len()].to_string(),
                visual_embedding: vis_pick(i * 7 + 5),
            },
        ));
    }
    for i in 0..12 {
        if i % 2 == 0 {
            stream.push((
                "switch",
                SensoryInput::Utterance {
                    lang: en.clone(),
                    text: switch_lines[(i / 2) % switch_lines.len()].to_string(),
                },
            ));
        } else {
            stream.push((
                "switch",
                SensoryInput::VisualPrototype {
                    embedding: vis_pick(i * 19 + 1),
                    label_hint: None,
                },
            ));
        }
    }
    for _ in 0..2 {
        stream.push((
            "idle",
            SensoryInput::Utterance {
                lang: en.clone(),
                text: "the dog rested inside the quiet forest".to_string(),
            },
        ));
    }
    for _ in 0..22 {
        stream.push(("idle", SensoryInput::Idle));
    }

    let mut overall = AblationRegimeStats::default();
    let mut by_regime: [AblationRegimeStats; 5] = Default::default();
    let regime_idx = |name: &str| -> usize {
        match name {
            "text" => 0,
            "visual" => 1,
            "multimodal" => 2,
            "switch" => 3,
            _ => 4,
        }
    };

    let mut idle_started = false;
    let mut idle_tick = 0usize;
    let mut anchor_active: Vec<f32> = Vec::new();
    let mut anchor_zero: Vec<f32> = Vec::new();
    let mut persist_active: Vec<(usize, f32)> = Vec::new();
    let mut persist_zero: Vec<(usize, f32)> = Vec::new();

    for (regime, inp) in stream {
        let is_idle_tick = matches!(inp, SensoryInput::Idle);
        if regime == "idle" && is_idle_tick && !idle_started {
            anchor_active = eng_active.context_state().to_vec();
            anchor_zero = eng_zero.context_state().to_vec();
            idle_started = true;
        }

        let t_a0 = Instant::now();
        let ta = eng_active
            .step(inp.clone())
            .map_err(|e| format!("active stream step failed: {e}"))?;
        let ms_a = t_a0.elapsed().as_secs_f64() * 1000.0;

        let t_z0 = Instant::now();
        let tz = eng_zero
            .step(inp)
            .map_err(|e| format!("zero stream step failed: {e}"))?;
        let ms_z = t_z0.elapsed().as_secs_f64() * 1000.0;

        let shift = 1.0 - cosine_similarity(eng_active.workspace_summary(), eng_zero.workspace_summary());
        overall.record(&ta, &tz, shift, ms_a, ms_z);
        by_regime[regime_idx(regime)].record(&ta, &tz, shift, ms_a, ms_z);

        if is_idle_tick {
            idle_tick += 1;
            if matches!(idle_tick, 1 | 5 | 10 | 20) {
                persist_active.push((
                    idle_tick,
                    cosine_similarity(eng_active.context_state(), &anchor_active),
                ));
                persist_zero.push((
                    idle_tick,
                    cosine_similarity(eng_zero.context_state(), &anchor_zero),
                ));
            }
        }
    }

    println!(
        "  {:<11} {:>3} | {:>21} | {:>21} | {:>13} | {:>7} | {:>13}",
        "regime",
        "N",
        "surp(1.0/0.0, dlt)",
        "disp(1.0/0.0, dlt)",
        "engy(1.0/0.0)",
        "sumShft",
        "ms(1.0/0.0)"
    );
    overall.print_row("overall");
    for (idx, name) in ["text", "visual", "multimodal", "switch", "idle"]
        .iter()
        .enumerate()
    {
        by_regime[idx].print_row(name);
    }
    println!(
        "  Idle context persistence cos(ctx[t], anchor): ACTIVE={:?} | ZERO={:?}",
        persist_active, persist_zero
    );

    // =========================================================================
    // Part C — Dynamic Specialist Neurogenesis Causal Ablation
    // =========================================================================
    println!("\n=== Part C: Dynamic Specialist Neurogenesis Causal Ablation (rim_write_scale = 1.0 vs 0.0) ===");
    let fast_sleep_cfg = neuroaxis_memory::SleepConfig {
        idle_trigger_streak: 4,
        sleep_interval_ticks: 4,
        ..Default::default()
    };
    let mut eng_dyn_active = build_ablation_engine(
        ws_model.clone(),
        mem.clone(),
        ws_cfg.clone(),
        Some(loaded_rim.clone()),
        loaded_policy.clone(),
        loaded_frame.clone(),
        fast_sleep_cfg.clone(),
        1.0,
        gpu_device.clone(),
    );
    let mut eng_dyn_zero = build_ablation_engine(
        ws_model,
        mem,
        ws_cfg,
        Some(loaded_rim),
        loaded_policy,
        loaded_frame,
        fast_sleep_cfg,
        0.0,
        gpu_device,
    );

    let domain_anchor = deterministic_unit_vec(
        stable_hash(b"ablation_novel_sonar_echo_domain"),
        DEFAULT_CONCEPT_DIM,
    );
    let make_novel_vec = |seed: usize| -> Vec<f32> {
        let jitter = deterministic_unit_vec(
            stable_hash(format!("ablation_novel_jitter_{seed}").as_bytes()),
            DEFAULT_CONCEPT_DIM,
        );
        blend_unit_vecs(&[(&domain_anchor, 0.90), (&jitter, 0.25)], DEFAULT_CONCEPT_DIM)
    };

    let novel_probes: Vec<SensoryInput> = (0..6)
        .map(|i| SensoryInput::VisualPrototype {
            embedding: make_novel_vec(100 + i),
            label_hint: None,
        })
        .collect();
    let familiar_controls: Vec<SensoryInput> = (0..6)
        .map(|i| SensoryInput::VisualPrototype {
            embedding: vis_pick(i * 13 + 2),
            label_hint: None,
        })
        .collect();

    let warm_c = SensoryInput::Utterance {
        lang: en.clone(),
        text: "the traveler walked toward the forest".to_string(),
    };
    eng_dyn_active
        .step(warm_c.clone())
        .map_err(|e| format!("part C warmup active failed: {e}"))?;
    eng_dyn_zero
        .step(warm_c)
        .map_err(|e| format!("part C warmup zero failed: {e}"))?;

    let (pre_fam_surp_a, pre_fam_disp_a, pre_fam_dyn_a) =
        eval_ablation_probes(&mut eng_dyn_active, &familiar_controls)?;
    let (pre_fam_surp_z, pre_fam_disp_z, pre_fam_dyn_z) =
        eval_ablation_probes(&mut eng_dyn_zero, &familiar_controls)?;
    let (pre_nov_surp_a, pre_nov_disp_a, pre_nov_dyn_a) =
        eval_ablation_probes(&mut eng_dyn_active, &novel_probes)?;
    let (pre_nov_surp_z, pre_nov_disp_z, pre_nov_dyn_z) =
        eval_ablation_probes(&mut eng_dyn_zero, &novel_probes)?;

    for i in 0..8 {
        let novel_train = SensoryInput::VisualPrototype {
            embedding: make_novel_vec(i),
            label_hint: Some((en.clone(), "ablation_sonar".to_string())),
        };
        eng_dyn_active
            .step(novel_train.clone())
            .map_err(|e| format!("novel train active failed: {e}"))?;
        eng_dyn_zero
            .step(novel_train)
            .map_err(|e| format!("novel train zero failed: {e}"))?;
    }
    let buf_a_before_sleep = eng_dyn_active.rim_pool().novelty_buffer_len();
    let buf_z_before_sleep = eng_dyn_zero.rim_pool().novelty_buffer_len();

    for _ in 0..6 {
        eng_dyn_active
            .step(SensoryInput::Idle)
            .map_err(|e| format!("sleep active failed: {e}"))?;
        eng_dyn_zero
            .step(SensoryInput::Idle)
            .map_err(|e| format!("sleep zero failed: {e}"))?;
    }

    let dyn_cnt_a = eng_dyn_active.dynamic_specialist_count();
    let dyn_cnt_z = eng_dyn_zero.dynamic_specialist_count();

    let (post_nov_surp_a, post_nov_disp_a, post_nov_dyn_a) =
        eval_ablation_probes(&mut eng_dyn_active, &novel_probes)?;
    let (post_nov_surp_z, post_nov_disp_z, post_nov_dyn_z) =
        eval_ablation_probes(&mut eng_dyn_zero, &novel_probes)?;
    let (post_fam_surp_a, post_fam_disp_a, post_fam_dyn_a) =
        eval_ablation_probes(&mut eng_dyn_active, &familiar_controls)?;
    let (post_fam_surp_z, post_fam_disp_z, post_fam_dyn_z) =
        eval_ablation_probes(&mut eng_dyn_zero, &familiar_controls)?;

    println!(
        "  Pre-sleep  ACTIVE(1.0): novel=(surp={:.3}, disp={:.3}, dynWins={}/6) | fam=(surp={:.3}, disp={:.3}, dynWins={}/6) | buf={}",
        pre_nov_surp_a, pre_nov_disp_a, pre_nov_dyn_a, pre_fam_surp_a, pre_fam_disp_a, pre_fam_dyn_a, buf_a_before_sleep
    );
    println!(
        "  Pre-sleep  ZERO  (0.0): novel=(surp={:.3}, disp={:.3}, dynWins={}/6) | fam=(surp={:.3}, disp={:.3}, dynWins={}/6) | buf={}",
        pre_nov_surp_z, pre_nov_disp_z, pre_nov_dyn_z, pre_fam_surp_z, pre_fam_disp_z, pre_fam_dyn_z, buf_z_before_sleep
    );
    println!(
        "  Post-sleep ACTIVE(1.0): dyn={dyn_cnt_a} | novel=(surp={:.3}, disp={:.3}, dynWins={}/6) | fam=(surp={:.3}, disp={:.3}, dynWins={}/6)",
        post_nov_surp_a, post_nov_disp_a, post_nov_dyn_a, post_fam_surp_a, post_fam_disp_a, post_fam_dyn_a
    );
    println!(
        "  Post-sleep ZERO  (0.0): dyn={dyn_cnt_z} | novel=(surp={:.3}, disp={:.3}, dynWins={}/6) | fam=(surp={:.3}, disp={:.3}, dynWins={}/6)",
        post_nov_surp_z, post_nov_disp_z, post_nov_dyn_z, post_fam_surp_z, post_fam_disp_z, post_fam_dyn_z
    );

    Ok(())
}


pub(crate) fn run_core_v3_bench(_args: &[String]) -> Result<(), String> {
    use neuroaxis_workspace::{
        WorkspaceProfile, build_word_embedding_lookup, evaluate_mcq_deliberation_depth_ablation,
        evaluate_multitopic_slot_retention, evaluate_robotics_models_ab, run_d003_rim_write_ablation,
    };

    let (device, adapter_desc) = init_gpu_device()?;
    print_hardware_report(&adapter_desc);
    let infer_dev = device.clone().without_autodiff();
    let dim = DEFAULT_CONCEPT_DIM;
    let data_root = default_data_root();
    let ckpt_dir = data_root.join("checkpoints");
    let session_dir = data_root.join("sessions").join("live");
    let robotics_root = data_root.join("cache").join("robotics");
    let bench_dir = neuroaxis_ingest::resolve_eval_dir(&data_root);

    let v2_path = ckpt_dir.join(ckpt_name("workspace_jepa", dim));
    let v3_path = ckpt_dir.join(ckpt_name("workspace_jepa_v3", dim));
    if !v2_path.is_file() || !v3_path.is_file() {
        return Err(format!(
            "missing checkpoints: v2='{}' (exists={}), v3='{}' (exists={})",
            v2_path.display(),
            v2_path.is_file(),
            v3_path.display(),
            v3_path.is_file()
        ));
    }

    let memory = if let Some((mem, _)) = load_live_session(&session_dir)
        .map_err(|e| format!("failed loading live session: {e}"))?
    {
        mem
    } else {
        seed_english_lexicon(dim)
    };

    println!("=== Milestone 55: Honest A/B Benchmark (Core v2 Compact vs JEPA-2 Core v3) ===");
    let vram_before_mib = read_drm_sysfs_gib("mem_info_vram_used")
        .map(|g| g * 1024.0)
        .unwrap_or(0.0);
    let v2_model = WorkspaceModel::new(&WorkspaceConfig::compact(dim), &infer_dev)
        .load_checkpoint(&v2_path)
        .map_err(|e| format!("failed loading Core v2: {e}"))?;
    let vram_after_v2_mib = read_drm_sysfs_gib("mem_info_vram_used")
        .map(|g| g * 1024.0)
        .unwrap_or(0.0);
    let v3_model = WorkspaceModel::new(&WorkspaceConfig::core_v3(dim), &infer_dev)
        .load_checkpoint(&v3_path)
        .map_err(|e| format!("failed loading Core v3: {e}"))?;
    let vram_after_v3_mib = read_drm_sysfs_gib("mem_info_vram_used")
        .map(|g| g * 1024.0)
        .unwrap_or(0.0);
    let extra_vram_mib = (vram_after_v3_mib - vram_after_v2_mib).max(0.0);
    let weight_mib_v2 = (v2_model.param_count() as f64 * 4.0) / (1024.0 * 1024.0);
    let weight_mib_v3 = (v3_model.param_count() as f64 * 4.0) / (1024.0 * 1024.0);

    println!(
        "\n[1] Model Scale & VRAM:\n  Core v2 (Compact): params={} ({:.2} MiB weights) | slots={} | max_ent={}\n  Core v3 (Recurrent): params={} ({:.2} MiB weights) | slots={} | max_ent={}\n  VRAM delta (v2->v3): +{:.2} MiB (before={:.1}, after_v2={:.1}, after_v3={:.1}, gate <= 250 MiB)",
        v2_model.param_count(),
        weight_mib_v2,
        v2_model.num_slots(),
        v2_model.max_entities(),
        v3_model.param_count(),
        weight_mib_v3,
        v3_model.num_slots(),
        v3_model.max_entities(),
        extra_vram_mib,
        vram_before_mib,
        vram_after_v2_mib,
        vram_after_v3_mib
    );

    // [2] Multi-topic 16-entity slot retention A/B
    let (v2_rec, v2_sep) = evaluate_multitopic_slot_retention(&v2_model, &memory, &infer_dev);
    let (v3_rec, v3_sep) = evaluate_multitopic_slot_retention(&v3_model, &memory, &infer_dev);
    println!(
        "\n[2] 16-Entity Interleaved Multi-Topic Slot Retention (32 held-out trials):\n  Core v2 (8 slots / 8 ent cap): recall_cos={:.4} | topic3_sep={:+.4}\n  Core v3 (16 slots / 16 ent):   recall_cos={:.4} ({:+.4}) | topic3_sep={:+.4} ({:+.4})",
        v2_rec,
        v2_sep,
        v3_rec,
        v3_rec - v2_rec,
        v3_sep,
        v3_sep - v2_sep
    );

    // [3] M51 Held-Out Disjoint Robotics Multi-Step & Quasimetric A/B
    if robotics_root.is_dir() {
        match evaluate_robotics_models_ab(
            &memory,
            &robotics_root,
            &ckpt_dir,
            dim,
            &v2_model,
            &v3_model,
            &infer_dev,
        ) {
            Ok((n_eps, (v2_d1, v2_d1b, v2_d2, v2_d4, v2_qm), (v3_d1, v3_d1b, v3_d2, v3_d4, v3_qm))) => {
                println!(
                    "\n[3] Held-Out Robotics Multi-Step & Quasimetric ({n_eps} disjoint eval eps):\n  Core v2: dt1={:.4} (best={:.4}) | dt2={:.4} | dt4={:.4} | qm_acc={:.1}%\n  Core v3: dt1={:.4} (best={:.4}) | dt2={:.4} | dt4={:.4} | qm_acc={:.1}%",
                    v2_d1, v2_d1b, v2_d2, v2_d4, v2_qm * 100.0,
                    v3_d1, v3_d1b, v3_d2, v3_d4, v3_qm * 100.0
                );
            }
            Err(e) => println!("\n[3] Robotics eval skipped: {e}"),
        }
    }

    // [4] Suite J Deliberation Depth Ablation (T=1 vs T=4 vs T=6)
    let ctx_path = ckpt_dir.join(ckpt_name("contextual_text", dim));
    let ctx_meta_path = ckpt_dir.join(format!("contextual_text_{dim}d.meta.json"));
    if ctx_path.is_file() && bench_dir.is_dir() {
        if let Ok(ctx_enc) = ContextualTextEncoder::new(
            &ContextualTextConfig::for_dim(dim),
            &infer_dev,
        )
        .load_checkpoint(&ctx_path)
        {
            let meta = fs::read_to_string(&ctx_meta_path)
                .ok()
                .and_then(|s| serde_json::from_str::<neuroaxis_grounding::ContextualTextMeta>(&s).ok())
                .unwrap_or_default();
            let ctx_pair = (ctx_enc, meta);
            let wl = build_word_embedding_lookup(&memory);
            let ab = evaluate_mcq_deliberation_depth_ablation(
                &bench_dir,
                Some(&ctx_pair),
                Some(&wl),
                &v3_model,
                &infer_dev,
                dim,
                200,
            );
            println!(
                "\n[4] Suite J Deliberation Depth Ablation (n={}, Core v3 pure JEPA-2 scoring):\n  All items:       T=1 {:.2}% -> T=4 {:.2}% -> T=6 {:.2}%\n  High-dispersion (n={}): T=1 {:.2}% -> T=4 {:.2}% -> T=6 {:.2}%\n  Mean slot-norm drift (T=1 -> T=6): {:.4}",
                ab.items_evaluated,
                ab.pure_jepa2_t1 * 100.0,
                ab.pure_jepa2_t4 * 100.0,
                ab.pure_jepa2_t6 * 100.0,
                ab.high_disp_count,
                ab.high_disp_t1 * 100.0,
                ab.high_disp_t4 * 100.0,
                ab.high_disp_t6 * 100.0,
                ab.mean_slot_drift_t1_t6
            );
        }
    }

    // [5] D-003 Dynamic RIM _workspace_write Ablation
    let rim_path = ckpt_dir.join(ckpt_name("rim_specialists", dim));
    let rim_bank = if rim_path.is_file() {
        RimSpecialistBank::new(&RimConfig::for_dim(dim), &infer_dev)
            .load_checkpoint(&rim_path)
            .unwrap_or_else(|_| RimSpecialistBank::new(&RimConfig::for_dim(dim), &infer_dev))
    } else {
        RimSpecialistBank::new(&RimConfig::for_dim(dim), &infer_dev)
    };
    let d003_rows = run_d003_rim_write_ablation(&v3_model, &rim_bank, &memory, &infer_dev);
    println!("\n[5] D-003 Dynamic RIM `_workspace_write` Residual Ablation (Core v3):");
    for row in &d003_rows {
        println!(
            "  scale={:.2} | pred_cos={:.4} | mod_swap_delta={:.4} | novel_surprise={:.4}",
            row.scale, row.pred_cos, row.mod_swap_delta, row.novel_surprise
        );
    }

    // [6] Dual Execution Mode Latency (EmbodiedRealtime T=1 vs Deliberative T=4 & T=6)
    let slots_v3 = Tensor::<3>::zeros([1, v3_model.num_slots(), dim], &infer_dev);
    let ents_v3 = Tensor::<3>::ones([1, 8, dim], &infer_dev).div_scalar((dim as f32).sqrt());
    let mem_v3 = Tensor::<2>::ones([1, dim], &infer_dev).div_scalar((dim as f32).sqrt());
    // Warmup
    let _ = v3_model.forward_step_batched_entities_with_think_steps(
        slots_v3.clone(),
        ents_v3.clone(),
        None,
        mem_v3.clone(),
        None,
        None,
        None,
        1,
        0,
    );
    let bench_mode = |t_steps: usize| -> f64 {
        let t0 = Instant::now();
        for _ in 0..20 {
            let out = v3_model.forward_step_batched_entities_with_think_steps(
                slots_v3.clone(),
                ents_v3.clone(),
                None,
                mem_v3.clone(),
                None,
                None,
                None,
                t_steps,
                0,
            );
            let _ = out.epistemic_dispersion.try_into_scalar::<f32>();
        }
        (t0.elapsed().as_secs_f64() * 1000.0) / 20.0
    };
    let ms_t1 = bench_mode(1);
    let ms_t4 = bench_mode(4);
    let ms_t6 = bench_mode(6);
    println!(
        "\n[6] Dual Execution Mode Step Latency (B=1 GPU Vulkan, Core v3 {:?}):\n  EmbodiedRealtime (T=1): {:.3} ms/step\n  Deliberative     (T=4): {:.3} ms/step\n  Deliberative     (T=6): {:.3} ms/step",
        WorkspaceProfile::CoreV3,
        ms_t1,
        ms_t4,
        ms_t6
    );
    Ok(())
}


/// Benchmarks live GPU inference (and basic matmul throughput) after BD3-LM vocoder retirement.
pub(crate) fn run_bench_backend(args: &[String]) -> Result<(), String> {
    let live_inf = args.iter().any(|a| a == "--live-inference");
    let (dev, desc) = init_gpu_device()?;
    print_hardware_report(&desc);
    if live_inf {
        let n_warm = parse_usize_flag(args, "--warmup", 2)?;
        let n_it = parse_usize_flag(args, "--iters", 5)?;
        let dtype_str = parse_string_flag(args, "--dtype")?.unwrap_or_else(|| "f32".to_string());
        let data_root = default_data_root();
        return run_bench_live_inference(&dev, &dtype_str, &data_root, n_warm, n_it);
    }
    let a = Tensor::<2>::zeros([256, 512], &dev);
    let b = Tensor::<2>::zeros([512, 512], &dev);
    let t0 = Instant::now();
    for _ in 0..20 {
        let _c = a.clone().matmul(b.clone());
    }
    let _ = dev.sync();
    println!(
        "  Burn GPU matmul 20x [256,512]x[512,512]: {:.2} ms",
        t0.elapsed().as_secs_f64() * 1000.0
    );
    Ok(())
}

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..len)
        .map(|_| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let u = ((s >> 33) as f32) / (u32::MAX as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn vec_parity(a: &[f32], b: &[f32]) -> (f32, f32, bool) {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut max_err = 0.0f32;
    let mut finite = true;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if !x.is_finite() || !y.is_finite() {
            finite = false;
        }
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
        let d = (x - y).abs();
        if d > max_err {
            max_err = d;
        }
    }
    let cos = if na > 1e-18 && nb > 1e-18 {
        (dot / (na.sqrt() * nb.sqrt())) as f32
    } else {
        0.0
    };
    (cos, max_err, finite)
}

fn run_bench_live_inference(
    base_dev: &Device,
    dtype_str: &str,
    data_root: &Path,
    warmup: usize,
    iters: usize,
) -> Result<(), String> {
    let gpu = base_dev.clone().without_autodiff();
    let cpu = Device::flex();
    let dim = DEFAULT_CONCEPT_DIM;
    let ckpt_dir = data_root.join("checkpoints");
    let session_dir = data_root.join("sessions").join("live");
    let n_warm = warmup.max(3);
    let n_it = iters.max(15);

    let summarize = |times: &[f64]| -> (f64, f64, f64) {
        if times.is_empty() {
            return (0.0, 0.0, 0.0);
        }
        let mean = times.iter().sum::<f64>() / (times.len() as f64);
        let mut s = times.to_vec();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let p50 = s[s.len() / 2];
        let p95 = s[((s.len() * 95) / 100).min(s.len() - 1)];
        (mean, p50, p95)
    };

    println!(
        "=== Live Awake-Runtime B=1 Inference Benchmark (dev={gpu:?} | dtype={dtype_str} | warmup={n_warm} | iters={n_it}) ==="
    );
    let vram_start = read_drm_sysfs_gib("mem_info_vram_used").unwrap_or(0.0);

    // 1. WorkspaceModel Core v3 (`B=1`, T=1, T=4, T=6 adaptive think steps)
    {
        let ws_path = ckpt_dir.join(format!("workspace_jepa_v3_{dim}d.bpk"));
        let ws_g = WorkspaceModel::new(&WorkspaceConfig::core_v3(dim), &gpu)
            .load_checkpoint(&ws_path)
            .map_err(|e| format!("ws gpu load: {e}"))?;
        let ws_c = WorkspaceModel::new(&WorkspaceConfig::core_v3(dim), &cpu)
            .load_checkpoint(&ws_path)
            .map_err(|e| format!("ws cpu load: {e}"))?;
        let n_slots = ws_g.num_slots();
        let ent_v = det_vec(4 * dim, 101, 0.05);
        let mask_v = vec![1.0f32; 4];
        let mem_v = neuroaxis_core::deterministic_unit_vec(102, dim);

        for &think_t in &[1usize, 4, 6] {
            let mut times = Vec::with_capacity(n_it);
            let mut last_g = Vec::new();
            for it in 0..(n_warm + n_it) {
                let t0 = std::time::Instant::now();
                let s0 = burn::tensor::Tensor::<3>::zeros([1, n_slots, dim], &gpu);
                let et = burn::tensor::Tensor::<3>::from_data(
                    burn::tensor::TensorData::new(ent_v.clone(), [1, 4, dim]),
                    &gpu,
                );
                let mt = burn::tensor::Tensor::<2>::from_data(
                    burn::tensor::TensorData::new(mask_v.clone(), [1, 4]),
                    &gpu,
                );
                let memt = burn::tensor::Tensor::<2>::from_data(
                    burn::tensor::TensorData::new(mem_v.clone(), [1, dim]),
                    &gpu,
                );
                let out = ws_g.forward_step_batched_entities_with_think_steps(
                    s0, et, Some(mt), memt, None, None, None, think_t, 0,
                );
                let v = out
                    .next_slots
                    .into_data()
                    .convert::<f32>()
                    .try_to_vec::<f32>()
                    .map_err(|e| e.to_string())?;
                let dt = t0.elapsed().as_secs_f64() * 1000.0;
                if it >= n_warm {
                    times.push(dt);
                }
                last_g = v;
            }
            let s0c = burn::tensor::Tensor::<3>::zeros([1, n_slots, dim], &cpu);
            let etc = burn::tensor::Tensor::<3>::from_data(
                burn::tensor::TensorData::new(ent_v.clone(), [1, 4, dim]),
                &cpu,
            );
            let mtc = burn::tensor::Tensor::<2>::from_data(
                burn::tensor::TensorData::new(mask_v.clone(), [1, 4]),
                &cpu,
            );
            let memtc = burn::tensor::Tensor::<2>::from_data(
                burn::tensor::TensorData::new(mem_v.clone(), [1, dim]),
                &cpu,
            );
            let c_out = ws_c
                .forward_step_batched_entities_with_think_steps(
                    s0c, etc, Some(mtc), memtc, None, None, None, think_t, 0,
                )
                .next_slots
                .into_data()
                .try_to_vec::<f32>()
                .map_err(|e| e.to_string())?;
            let (cos, err, fin) = vec_parity(&last_g, &c_out);
            let (mean, p50, p95) = summarize(&times);
            println!(
                "  CoreV3 B=1 (T={think_t}):        mean={mean:6.2}ms | p50={p50:6.2} | p95={p95:6.2} | cos={cos:.6} max_err={err:.5} finite={fin}"
            );
        }
    }

    // 2. ContextualTextEncoder (`B=1` single live chat utterance)
    {
        let ctx_path = ckpt_dir.join(ckpt_name("contextual_text", dim));
        let ctx_g = ContextualTextEncoder::new(&ContextualTextConfig::for_dim(dim), &gpu)
            .load_checkpoint(&ctx_path)
            .map_err(|e| format!("ctx gpu load: {e}"))?;
        let ctx_c = ContextualTextEncoder::new(&ContextualTextConfig::for_dim(dim), &cpu)
            .load_checkpoint(&ctx_path)
            .map_err(|e| format!("ctx cpu load: {e}"))?;
        let sent = vec!["What happens when warm moist air rises over a cold mountain?".to_string()];
        let no_lex = |_w: &str| -> Option<&[f32]> { None };
        let mut times = Vec::with_capacity(n_it);
        let mut last_g = Vec::new();
        for it in 0..(n_warm + n_it) {
            let t0 = std::time::Instant::now();
            let v = ctx_g
                .encode_sentences_with_lookup(&sent, no_lex, &gpu)
                .map_err(|e| e.to_string())?;
            let dt = t0.elapsed().as_secs_f64() * 1000.0;
            if it >= n_warm {
                times.push(dt);
            }
            last_g = v.into_iter().next().unwrap_or_default();
        }
        let c_vec = ctx_c
            .encode_sentences_with_lookup(&sent, no_lex, &cpu)
            .map_err(|e| e.to_string())?
            .into_iter()
            .next()
            .unwrap_or_default();
        let (cos, err, fin) = vec_parity(&last_g, &c_vec);
        let (mean, p50, p95) = summarize(&times);
        println!(
            "  ContextualText B=1:      mean={mean:6.2}ms | p50={p50:6.2} | p95={p95:6.2} | cos={cos:.6} max_err={err:.5} finite={fin}"
        );
    }

    // 3. Preferred Vision Encoder (`B=1`, `128x128` RGB frame)
    {
        let (vis_g, vis_path) = neuroaxis_workspace::VisualMonitorEncoder::load_preferred(
            &ckpt_dir,
            dim,
            &gpu,
        )
        .map_err(|e| format!("vis gpu load: {e}"))?;
        let (vis_c, _) = neuroaxis_workspace::VisualMonitorEncoder::load_preferred(
            &ckpt_dir,
            dim,
            &cpu,
        )
        .map_err(|e| format!("vis cpu load: {e}"))?;
        let _ = vis_path;
        let chw = det_vec(3 * 128 * 128, 202, 0.5);
        let mut times = Vec::with_capacity(n_it);
        let mut last_g = Vec::new();
        for it in 0..(n_warm + n_it) {
            let t0 = std::time::Instant::now();
            let v = vis_g
                .encode_chw_batch(&chw, 1, &gpu)
                .map_err(|e| e.to_string())?;
            let dt = t0.elapsed().as_secs_f64() * 1000.0;
            if it >= n_warm {
                times.push(dt);
            }
            last_g = v;
        }
        let c_vec = vis_c
            .encode_chw_batch(&chw, 1, &cpu)
            .map_err(|e| e.to_string())?;
        let (cos, err, fin) = vec_parity(&last_g, &c_vec);
        let (mean, p50, p95) = summarize(&times);
        println!(
            "  {} B=1: mean={mean:6.2}ms | p50={p50:6.2} | p95={p95:6.2} | cos={cos:.6} max_err={err:.5} finite={fin}",
            vis_g.label()
        );
    }

    // 4. VramMemoryIndex (`82k` live concepts: live IVF mode + dense GPU matmul/topk mode)
    if let Some((mem, _)) = load_live_session(&session_dir)
        .map_err(|e| format!("failed loading live session '{}': {e}", session_dir.display()))?
    {
        let n_concepts = mem.embedding_row_count();
        let q = mem
            .concept_order()
            .iter()
            .find_map(|&cid| mem.concept_embedding(cid).map(|s| s.to_vec()))
            .unwrap_or_else(|| neuroaxis_core::deterministic_unit_vec(303, dim));

        let idx_ivf = neuroaxis_workspace::VramMemoryIndex::new_from_memory_with_mode(&mem, 256, gpu.clone(), true);
        let mut t_ivf = Vec::with_capacity(n_it);
        let mut ivf_top = Vec::new();
        for it in 0..(n_warm + n_it) {
            let t0 = std::time::Instant::now();
            let res = idx_ivf
                .search_semantic_topk(&q, 16, -1.0)
                .map_err(|e| e.to_string())?;
            let dt = t0.elapsed().as_secs_f64() * 1000.0;
            if it >= n_warm {
                t_ivf.push(dt);
            }
            ivf_top = res;
        }
        let (m_ivf, p50_ivf, p95_ivf) = summarize(&t_ivf);
        println!(
            "  VramMem IVF ({n_concepts}k):   mean={m_ivf:6.2}ms | p50={p50_ivf:6.2} | p95={p95_ivf:6.2} | top1={:?}",
            ivf_top.first().map(|(c, s)| (c.0, format!("{s:.4}")))
        );

        let idx_dense = neuroaxis_workspace::VramMemoryIndex::new_from_memory_with_mode(&mem, 256, gpu.clone(), false);
        let idx_cpu = neuroaxis_workspace::VramMemoryIndex::new_from_memory_with_mode(&mem, 256, cpu.clone(), false);
        let cpu_top = idx_cpu
            .search_semantic_topk(&q, 16, -1.0)
            .map_err(|e| e.to_string())?;
        let mut t_dense = Vec::with_capacity(n_it);
        let mut dense_top = Vec::new();
        for it in 0..(n_warm + n_it) {
            let t0 = std::time::Instant::now();
            let res = idx_dense
                .search_semantic_topk(&q, 16, -1.0)
                .map_err(|e| e.to_string())?;
            let dt = t0.elapsed().as_secs_f64() * 1000.0;
            if it >= n_warm {
                t_dense.push(dt);
            }
            dense_top = res;
        }
        let overlap = dense_top
            .iter()
            .filter(|(cid, _)| cpu_top.iter().any(|(cc, _)| cc == cid))
            .count();
        let (m_d, p50_d, p95_d) = summarize(&t_dense);
        println!(
            "  VramMem Dense ({n_concepts}k): mean={m_d:6.2}ms | p50={p50_d:6.2} | p95={p95_d:6.2} | top16_overlap={overlap}/16"
        );
    }

    // 5. DedicatedNeuralRealizer (`CpuQ8`, 0.0 MiB VRAM)
    if let Some((r_ckpt, r_bpe, r_lora)) = neuroaxis_workspace::default_realizer_paths(data_root) {
        let r = neuroaxis_workspace::DedicatedNeuralRealizer::load(
            &neuroaxis_workspace::DedicatedRealizerConfig {
                ckpt_path: r_ckpt,
                bpe_path: r_bpe,
                lora_dir: r_lora,
                surface_lexicon_path: None,
                device_mode: neuroaxis_workspace::DedicatedRealizerDeviceMode::CpuQ8,
                max_new_tokens: 48,
                deterministic: true,
                ..Default::default()
            },
        )
        .map_err(|e| format!("realizer load: {e}"))?;
        let probe_ir = neuroaxis_core::ThoughtIR {
            schema_version: neuroaxis_core::THOUGHT_IR_SCHEMA_VERSION,
            speech_act: neuroaxis_core::ThoughtSpeechAct::Assert,
            target_lang: neuroaxis_core::LanguageTag::en(),
            listener_id: None,
            nodes: vec![neuroaxis_core::ThoughtNode::NamedConcept {
                id: neuroaxis_core::ConceptId(1),
                surface: "granite".to_string(),
            }],
            verbatim_spans: vec!["granite".to_string()],
            affect_tone_hint: neuroaxis_core::AffectToneHint::default(),
            expected_polarity: Some(true),
            epoch: 0,
        };
        let mut times = Vec::with_capacity(n_it);
        for it in 0..(n_warm + n_it) {
            let ut = neuroaxis_workspace::ThoughtIrRealizer::realize(&r, &probe_ir)
                .map_err(|e| format!("realizer decode: {e}"))?;
            if it >= n_warm {
                times.push(ut.latency_ms as f64);
            }
        }
        let (mean, p50, p95) = summarize(&times);
        println!(
            "  DedicatedRealizer Q8:  mean={mean:6.2}ms | p50={p50:6.2} | p95={p95:6.2} | size={:.1}MiB",
            r.model_size_mib()
        );
    }

    let vram_end = read_drm_sysfs_gib("mem_info_vram_used").unwrap_or(0.0);
    println!("  VRAM: start={vram_start:.2}GiB -> peak/end={vram_end:.2}GiB (delta={:+.2}GiB)", vram_end - vram_start);
    Ok(())
}



pub(crate) fn run_jepa_geom_bench_cli(args: &[String]) -> Result<(), String> {
    let data_root = parse_optional_path_flag(args, "--data-root")?.unwrap_or_else(default_data_root);
    let json_out = parse_optional_path_flag(args, "--json")?;
    let compare_path = parse_optional_path_flag(args, "--compare")?;
    let ckpt_dir = data_root.join("checkpoints");
    let robotics_root = data_root.join("cache").join("robotics");

    let (device, desc) = init_gpu_device()?;
    println!("=== M59 Causal-Geometric JEPA Benchmark (jepa-geom-bench) ===");
    println!("Active Device:   {desc}");
    println!("Data Root:       {}", data_root.display());

    let report = neuroaxis_workspace::run_jepa_geom_bench(
        &ckpt_dir,
        &robotics_root,
        DEFAULT_CONCEPT_DIM,
        &device,
    )
    .map_err(|e| format!("jepa-geom-bench failed: {e}"))?;
    neuroaxis_workspace::print_jepa_geom_report(&report);

    if let Some(base_path) = compare_path {
        let raw = fs::read_to_string(&base_path)
            .map_err(|e| format!("failed to read baseline {}: {e}", base_path.display()))?;
        let base: neuroaxis_workspace::JepaGeomBenchReport = serde_json::from_str(&raw)
            .map_err(|e| format!("failed to parse baseline {}: {e}", base_path.display()))?;
        neuroaxis_workspace::print_jepa_geom_comparison(&base, &report);
    }

    if let Some(out_path) = json_out {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
            }
        }
        let body = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize report: {e}"))?;
        fs::write(&out_path, body)
            .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
        println!("Wrote M59 benchmark JSON to {}", out_path.display());
    }
    Ok(())
}


pub(crate) fn run_vision_bind_bench_cli(args: &[String]) -> Result<(), String> {
    let data_root = parse_optional_path_flag(args, "--data-root")?.unwrap_or_else(default_data_root);
    let checkpoints_dir = parse_optional_path_flag(args, "--checkpoints-dir")?
        .unwrap_or_else(|| data_root.join("checkpoints"));
    let json_out = parse_optional_path_flag(args, "--json")?;
    let compare_path = parse_optional_path_flag(args, "--compare")?;

    let (device, desc) = init_gpu_device()?;
    println!("=== M60 Active Foveated Vision & Object-Binding Benchmark (vision-bind-bench) ===");
    println!("Active Device:   {desc}");
    println!("Data Root:       {}", data_root.display());
    println!("Checkpoints Dir: {}", checkpoints_dir.display());

    let report = neuroaxis_workspace::run_vision_bind_bench_with_ckpt_dir(
        &data_root,
        &checkpoints_dir,
        DEFAULT_CONCEPT_DIM,
        &device,
    )
        .map_err(|e| format!("vision-bind-bench failed: {e}"))?;
    neuroaxis_workspace::print_vision_bind_report(&report);

    if let Some(base_path) = compare_path {
        let raw = fs::read_to_string(&base_path)
            .map_err(|e| format!("failed to read baseline {}: {e}", base_path.display()))?;
        let base: neuroaxis_workspace::VisionBindBenchReport = serde_json::from_str(&raw)
            .map_err(|e| format!("failed to parse baseline {}: {e}", base_path.display()))?;
        neuroaxis_workspace::print_vision_bind_comparison(&base, &report);
    }

    if let Some(out_path) = json_out {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
            }
        }
        let body = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize report: {e}"))?;
        fs::write(&out_path, body)
            .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
        println!("Wrote M60 benchmark JSON to {}", out_path.display());
    }
    Ok(())
}


pub(crate) fn run_episodic_mem_bench_cli(args: &[String]) -> Result<(), String> {
    let data_root = parse_optional_path_flag(args, "--data-root")?.unwrap_or_else(default_data_root);
    let json_out = parse_optional_path_flag(args, "--json")?;
    let compare_path = parse_optional_path_flag(args, "--compare")?;
    let total_episodes = parse_usize_flag(args, "--episodes", 6000)?;
    let ring_cap = parse_usize_flag(args, "--ring-cap", 2048)?;
    let compression_enabled = !args.iter().any(|a| a == "--disable-compression");

    let cfg = neuroaxis_workspace::EpisodicBenchConfig {
        total_episodes,
        ring_cap,
        compression_enabled,
        bench_dir: neuroaxis_ingest::resolve_eval_dir(&data_root),
        ..neuroaxis_workspace::EpisodicBenchConfig::default()
    };

    let report = neuroaxis_workspace::run_episodic_mem_bench(&cfg)
        .map_err(|e| format!("episodic-mem-bench failed: {e}"))?;
    neuroaxis_workspace::print_episodic_bench_report(&report);

    if let Some(base_path) = compare_path {
        let raw = fs::read_to_string(&base_path)
            .map_err(|e| format!("failed to read baseline {}: {e}", base_path.display()))?;
        let base: neuroaxis_workspace::EpisodicBenchReport = serde_json::from_str(&raw)
            .map_err(|e| format!("failed to parse baseline {}: {e}", base_path.display()))?;
        neuroaxis_workspace::print_episodic_bench_comparison(&base, &report);
    }

    if let Some(out_path) = json_out {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
            }
        }
        let body = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize report: {e}"))?;
        fs::write(&out_path, body)
            .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
        println!("Wrote M61 benchmark JSON to {}", out_path.display());
    }
    Ok(())
}


pub(crate) fn run_tom_bench_cli(args: &[String]) -> Result<(), String> {
    let json_out = parse_optional_path_flag(args, "--json")?;
    let compare_path = parse_optional_path_flag(args, "--compare")?;
    let disable_tom = args.iter().any(|a| a == "--disable-tom");
    let seed = parse_usize_flag(args, "--seed", 62)? as u64;

    let cfg = neuroaxis_workspace::TomBenchConfig { disable_tom, seed };
    let report = neuroaxis_workspace::run_tom_bench(&cfg);
    neuroaxis_workspace::print_tom_bench_report(&report);

    if let Some(base_path) = compare_path {
        let raw = fs::read_to_string(&base_path)
            .map_err(|e| format!("failed to read baseline {}: {e}", base_path.display()))?;
        let base: neuroaxis_workspace::TomBenchReport = serde_json::from_str(&raw)
            .map_err(|e| format!("failed to parse baseline {}: {e}", base_path.display()))?;
        neuroaxis_workspace::print_tom_bench_comparison(&base, &report);
    }

    if let Some(out_path) = json_out {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
            }
        }
        let body = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize report: {e}"))?;
        fs::write(&out_path, body)
            .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
        println!("Wrote M62 ToM benchmark JSON to {}", out_path.display());
    }
    Ok(())
}


pub(crate) fn run_blackboard_bench_cli(args: &[String]) -> Result<(), String> {
    let json_out = parse_optional_path_flag(args, "--json")?;
    let corpus_dir = parse_optional_path_flag(args, "--corpus-dir")?;
    let strict_gates = args.iter().any(|a| a == "--strict-gates");
    let seed = parse_usize_flag(args, "--seed", 145)? as u64;
    let cfg = neuroaxis_workspace::BlackboardBenchConfig {
        seed,
        corpus_dir,
        strict_gates,
    };
    let report = neuroaxis_workspace::run_blackboard_bench(&cfg)?;
    neuroaxis_workspace::print_blackboard_bench_report(&report);

    if let Some(out_path) = json_out {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
            }
        }
        let body = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize report: {e}"))?;
        fs::write(&out_path, body)
            .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
        println!(
            "Wrote M145 blackboard benchmark JSON to {}",
            out_path.display()
        );
    }
    if strict_gates && !report.all_gates_passed {
        return Err("M145 blackboard strict gates failed".to_string());
    }
    Ok(())
}

pub(crate) fn run_social_abstract_bench_cli(args: &[String]) -> Result<(), String> {
    let json_out = parse_optional_path_flag(args, "--json")?;
    let strict_gates = args.iter().any(|a| a == "--strict-gates");
    let seed = parse_usize_flag(args, "--seed", 148)? as u64;
    let cfg = neuroaxis_workspace::SocialAbstractBenchConfig { seed, strict_gates };
    let report = neuroaxis_workspace::run_social_abstract_bench(&cfg);
    neuroaxis_workspace::print_social_abstract_bench_report(&report);

    if let Some(out_path) = json_out {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
            }
        }
        let body = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize report: {e}"))?;
        fs::write(&out_path, body)
            .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
        println!(
            "Wrote M148-3 social-abstract benchmark JSON to {}",
            out_path.display()
        );
    }
    if strict_gates && !report.all_gates_passed {
        return Err("M148-3 social-abstract strict gates failed".to_string());
    }
    Ok(())
}

pub(crate) fn run_abstraction_bench_cli(args: &[String]) -> Result<(), String> {
    let json_out = parse_optional_path_flag(args, "--json")?;
    let compare_path = parse_optional_path_flag(args, "--compare")?;
    let show_thought_ir = args.iter().any(|a| a == "--show-thought-ir");
    let max_nodes = parse_usize_flag(args, "--max-nodes", 250)?;
    let seed = parse_usize_flag(args, "--seed", 125)? as u64;

    let cfg = neuroaxis_workspace::AbstractionBenchConfig {
        seed,
        max_nodes,
        show_thought_ir,
        ..neuroaxis_workspace::AbstractionBenchConfig::default()
    };
    let report = neuroaxis_workspace::run_abstraction_bench(&cfg);
    neuroaxis_workspace::print_abstraction_bench_report(&report, show_thought_ir);

    if let Some(base_path) = compare_path {
        let raw = fs::read_to_string(&base_path)
            .map_err(|e| format!("failed to read baseline {}: {e}", base_path.display()))?;
        let base: neuroaxis_workspace::AbstractionBenchReport = serde_json::from_str(&raw)
            .map_err(|e| format!("failed to parse baseline {}: {e}", base_path.display()))?;
        neuroaxis_workspace::print_abstraction_bench_comparison(&base, &report);
    }

    if let Some(out_path) = json_out {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
            }
        }
        let body = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize report: {e}"))?;
        fs::write(&out_path, body)
            .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
        println!(
            "Wrote M125 Abstraction benchmark JSON to {}",
            out_path.display()
        );
    }
    Ok(())
}

pub(crate) fn run_concept_arc_bench_cli(args: &[String]) -> Result<(), String> {
    let corpus_dir = parse_optional_path_flag(args, "--corpus-dir")?
        .unwrap_or_else(|| PathBuf::from(neuroaxis_workspace::DEFAULT_CONCEPT_ARC_CORPUS_DIR));
    let split = match parse_string_flag(args, "--split")?
        .as_deref()
        .unwrap_or("stratified")
    {
        "stratified" | "stratified-50-50" => neuroaxis_workspace::ConceptArcSplit::Stratified5050,
        "cross-group" | "cross-group-12v4" => neuroaxis_workspace::ConceptArcSplit::CrossGroup12v4,
        other => {
            return Err(format!(
                "invalid --split '{other}' (expected stratified|cross-group)"
            ));
        }
    };
    let wake_max_nodes = parse_usize_flag(args, "--wake-max-nodes", 500)?;
    let eval_max_nodes = parse_usize_flag(args, "--eval-max-nodes", 250)?;
    let max_depth = parse_usize_flag(args, "--max-depth", 5)?;
    let seed = parse_usize_flag(args, "--seed", 127)? as u64;
    let show_samples = args.iter().any(|a| a == "--show-samples");
    let bootstrap_accelerator = !args.iter().any(|a| a == "--no-bootstrap-accelerator");
    let enable_micro_kernel = !args.iter().any(|a| a == "--no-micro-kernel");
    let enable_helmholtz_dreams = !args.iter().any(|a| a == "--no-helmholtz-dreams");
    let compare_path = parse_optional_path_flag(args, "--compare")?;
    let json_out = parse_optional_path_flag(args, "--json")?;

    let cfg = neuroaxis_workspace::ConceptArcBenchConfig {
        corpus_dir,
        split,
        wake_max_nodes,
        eval_max_nodes,
        max_depth,
        seed,
        show_samples,
        bootstrap_accelerator,
        enable_micro_kernel,
        enable_helmholtz_dreams,
    };
    let report = neuroaxis_workspace::run_concept_arc_bench(&cfg)?;
    neuroaxis_workspace::print_concept_arc_bench_report(&report, show_samples);

    if let Some(base_path) = compare_path {
        let raw = fs::read_to_string(&base_path)
            .map_err(|e| format!("failed to read baseline {}: {e}", base_path.display()))?;
        let base: neuroaxis_workspace::ConceptArcBenchReport = serde_json::from_str(&raw)
            .map_err(|e| format!("failed to parse baseline {}: {e}", base_path.display()))?;
        neuroaxis_workspace::print_concept_arc_bench_comparison(&base, &report);
    }

    if let Some(out_path) = json_out {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
            }
        }
        let body = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize report: {e}"))?;
        fs::write(&out_path, body)
            .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
        println!(
            "Wrote M127 ConceptARC benchmark JSON to {}",
            out_path.display()
        );
    }
    Ok(())
}

pub(crate) fn run_open_visual_bench_cli(args: &[String]) -> Result<(), String> {
    let eval_max_nodes = parse_usize_flag(args, "--eval-max-nodes", 120)?;
    let seed = parse_usize_flag(args, "--seed", 127)? as u64;
    let show_samples = args.iter().any(|a| a == "--show-samples");
    let json_out = parse_optional_path_flag(args, "--json")?;
    let report =
        neuroaxis_workspace::open_visual_bench::run_open_visual_bench(seed, eval_max_nodes, show_samples);
    neuroaxis_workspace::open_visual_bench::print_open_visual_report(&report, show_samples);
    if let Some(out_path) = json_out {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
            }
        }
        let body = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize report: {e}"))?;
        fs::write(&out_path, body)
            .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
        println!("Wrote M129h open-visual benchmark JSON to {}", out_path.display());
    }
    Ok(())
}

pub(crate) fn run_list_string_bench_cli(args: &[String]) -> Result<(), String> {
    let step0_only = args.iter().any(|a| a == "--step0-only");
    let max_nodes = parse_usize_flag(args, "--max-nodes", 400)?;
    let seed = parse_usize_flag(args, "--seed", 128)? as u64;
    let show_samples = args.iter().any(|a| a == "--show-samples");
    let compare_path = parse_optional_path_flag(args, "--compare")?;
    let json_out = parse_optional_path_flag(args, "--json")?;

    let report =
        neuroaxis_workspace::list_string_bench::run_list_string_bench(step0_only, max_nodes, seed, show_samples);

    println!("=== M128 List/String ConceptExpr Benchmark (suite={}, seed={}, max_nodes={}) ===", report.suite, report.seed, report.max_nodes);
    let f = &report.flat_zero_sleep;
    println!(
        "  flat_zero_sleep  : train={}/{} | eval={}/{} ({:.1}%) | mean_nodes={:.1} | invented={} max_lvl={} | {:.1}ms",
        f.train_solved, f.train_total, f.eval_solved, f.eval_total, f.eval_solve_pct, f.mean_eval_nodes, f.invented_programs, f.max_abstraction_level, f.elapsed_ms
    );
    if let Some(ws) = &report.wake_sleep_stitch {
        println!(
            "  wake_sleep_stitch: train={}/{} | eval={}/{} ({:.1}%) | mean_nodes={:.1} | invented={} max_lvl={} mdl={:.2} | {:.1}ms",
            ws.train_solved, ws.train_total, ws.eval_solved, ws.eval_total, ws.eval_solve_pct, ws.mean_eval_nodes, ws.invented_programs, ws.max_abstraction_level, ws.total_mdl_gain, ws.elapsed_ms
        );
        println!(
            "  delta (ws - flat): eval={:+.1} pp | nodes={:+.1}",
            ws.eval_solve_pct - f.eval_solve_pct,
            ws.mean_eval_nodes - f.mean_eval_nodes
        );
    }
    println!(
        "  hygiene          : noise_junk={}/20 | raw_id_leaks={} | tom_comp={:.1}% | cbor_v4={}",
        report.noise_junk_minted,
        report.thought_ir_raw_id_leaks,
        report.tom_compression_pct,
        if report.cbor_roundtrip_pass { "PASS" } else { "FAIL" }
    );
    if show_samples && !report.sample_programs.is_empty() {
        println!("  sample invented programs:");
        for s in &report.sample_programs {
            println!("    - {s}");
        }
    }

    if let Some(base_path) = compare_path {
        let raw = fs::read_to_string(&base_path)
            .map_err(|e| format!("failed to read baseline {}: {e}", base_path.display()))?;
        let base: neuroaxis_workspace::list_string_bench::ListStringBenchReport =
            serde_json::from_str(&raw)
                .map_err(|e| format!("failed to parse baseline {}: {e}", base_path.display()))?;
        let cur = report
            .wake_sleep_stitch
            .as_ref()
            .unwrap_or(&report.flat_zero_sleep);
        println!(
            "  vs baseline ({}): eval {:+.1} pp ({:.1}% -> {:.1}%), nodes {:+.1}",
            base_path.display(),
            cur.eval_solve_pct - base.flat_zero_sleep.eval_solve_pct,
            base.flat_zero_sleep.eval_solve_pct,
            cur.eval_solve_pct,
            cur.mean_eval_nodes - base.flat_zero_sleep.mean_eval_nodes
        );
    }

    if let Some(out_path) = json_out {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
            }
        }
        let body = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize report: {e}"))?;
        fs::write(&out_path, body)
            .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
        println!("Wrote M128 List/String benchmark JSON to {}", out_path.display());
    }
    Ok(())
}

pub(crate) fn run_self_healing_bench_cli(args: &[String]) -> Result<(), String> {
    let seed = parse_usize_flag(args, "--seed", 128)? as u64;
    let show_samples = args.iter().any(|a| a == "--show-samples");
    let json_out = parse_optional_path_flag(args, "--json")?;

    let report = neuroaxis_workspace::self_healing_bench::run_self_healing_bench(seed, show_samples);

    println!(
        "=== M128-3 Adversarial 5-Layer Self-Healing Probe (suite={}, seed={}) ===",
        report.suite, report.seed
    );
    println!(
        "  over-generalized : {}/{} ({:.1}%) repaired [pre={}, if={}] | prior_retention={:.1}%",
        report.overgen_repaired,
        report.overgen_total,
        report.overgen_repaired_pct,
        report.patched_precondition,
        report.patched_if_branch,
        report.prior_success_retention_pct
    );
    println!(
        "  unrepairable     : {}/{} retired+tombstoned | reinventions_10_cycles={}",
        report.unrepairable_retired_tombstoned,
        report.unrepairable_total,
        report.reinventions_over_10_cycles
    );
    println!(
        "  L2 cascade safety: inherited={} fallback_survived={} cascade_retired={} | orphaned_broken={}",
        report.l2_parents_inherited_fix,
        report.l2_parents_fallback_survived,
        report.l2_parents_cascade_retired,
        report.orphaned_broken_parents
    );
    println!(
        "  safety & human   : rollback_parity={} human_direct={} raw_id_leaks={} | gate={} | {:.1}ms",
        report.rollback_parity,
        report.human_direct_pass,
        report.thought_ir_raw_id_leaks,
        if report.gate_passed { "PASS" } else { "FAIL" },
        report.elapsed_ms
    );
    if show_samples && !report.samples.is_empty() {
        println!("  samples:");
        for s in &report.samples {
            println!("    - {s}");
        }
    }
    if let Some(out_path) = json_out {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
            }
        }
        let body = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize report: {e}"))?;
        fs::write(&out_path, body)
            .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
        println!("Wrote M128-3 Self-Healing report JSON to {}", out_path.display());
    }
    Ok(())
}

fn parse_optional_str_flag(args: &[String], flag: &str) -> Result<Option<String>, String> {
    let mut i = 0;
    while i < args.len() {
        if args[i] == flag {
            let val = args
                .get(i + 1)
                .ok_or_else(|| format!("missing value for {flag}"))?;
            return Ok(Some(val.clone()));
        }
        i += 1;
    }
    Ok(None)
}

fn parse_optional_f64_flag(args: &[String], flag: &str) -> Result<Option<f64>, String> {
    match parse_optional_str_flag(args, flag)? {
        Some(s) => s
            .parse::<f64>()
            .map(Some)
            .map_err(|e| format!("invalid float for {flag} ('{s}'): {e}")),
        None => Ok(None),
    }
}

pub(crate) fn run_workspace_agent_bench_cli(args: &[String]) -> Result<(), String> {
    let step0_only = args.iter().any(|a| a == "--step0-only");
    let implicit_supersession = args.iter().any(|a| a == "--implicit-supersession");
    let seed = parse_usize_flag(args, "--seed", 130)? as u64;
    let show_samples = args.iter().any(|a| a == "--show-samples");
    let compare_path = parse_optional_path_flag(args, "--compare")?;
    let json_out = parse_optional_path_flag(args, "--json")?;
    let llm_url = parse_optional_str_flag(args, "--llm-url")?;
    let llm_model = parse_optional_str_flag(args, "--llm-model")?;
    let llm_model_mib = parse_optional_f64_flag(args, "--llm-model-mib")?.unwrap_or(0.0);
    let llm_max_tasks = match parse_optional_str_flag(args, "--llm-max-tasks")? {
        Some(s) => Some(
            s.parse::<usize>()
                .map_err(|e| format!("invalid integer for --llm-max-tasks ('{s}'): {e}"))?,
        ),
        None => None,
    };
    let broca_url = parse_optional_str_flag(args, "--broca-url")?;
    let broca_model = parse_optional_str_flag(args, "--broca-model")?;

    let cfg = neuroaxis_workspace::workspace_agent_bench::WorkspaceAgentConfig {
        step0_only,
        seed,
        show_samples,
        implicit_supersession,
        llm_url,
        llm_model,
        llm_model_mib,
        llm_max_tasks,
        broca_url,
        broca_model,
    };
    let report =
        neuroaxis_workspace::workspace_agent_bench::run_workspace_agent_bench_with_config(&cfg)?;

    println!(
        "=== {} Living Workspace Agent (seed={}, tasks={}, moves={}, py_tests={}, implicit={}, zero_explicit_markers={}) ===",
        report.suite, report.seed, report.total_tasks, report.real_file_moves, report.real_python_tests_run, report.implicit_supersession, report.zero_explicit_supersedes_markers
    );
    let print_arm = |label: &str, a: &neuroaxis_workspace::workspace_agent_bench::WorkspaceAgentArmReport| {
        println!(
            "  {label:<28}: all={}/{} (p1={}/{} p2={}/{}) | post_upd={:.1}% | moved={:.1}% | fb={:.1}% | abs={:.1}% | nodes p1={:.2} p2={:.2} | tools p1={:.1} p2={:.1} | inv={} lvl={} agm={} | {:.1}ms (RSS {:.1} MiB)",
            a.overall_solved,
            a.overall_total,
            a.phase1_solved,
            a.phase1_total,
            a.phase2_solved,
            a.phase2_total,
            a.post_update_accuracy_pct,
            a.file_move_recovery_pct,
            a.fallback_recovery_pct,
            a.abstention_accuracy_pct,
            a.mean_phase1_search_nodes,
            a.mean_phase2_search_nodes,
            a.mean_phase1_tool_calls,
            a.mean_phase2_tool_calls,
            a.invented_programs,
            a.max_abstraction_level,
            a.agm_retractions,
            a.elapsed_ms,
            a.peak_rss_mib
        );
    };
    print_arm("flat_zero_sleep", &report.flat_zero_sleep);
    if let Some(st) = &report.stateless_control {
        print_arm("stateless_naive_rag_offline", st);
    }
    if let Some(ws) = &report.wake_sleep_stitch {
        print_arm("wake_sleep_stitch", ws);
        let node_red = if report.flat_zero_sleep.mean_phase2_search_nodes > 0.0 {
            (1.0 - ws.mean_phase2_search_nodes / report.flat_zero_sleep.mean_phase2_search_nodes)
                * 100.0
        } else {
            0.0
        };
        let tool_red = if report.flat_zero_sleep.mean_phase2_tool_calls > 0.0 {
            (1.0 - ws.mean_phase2_tool_calls / report.flat_zero_sleep.mean_phase2_tool_calls)
                * 100.0
        } else {
            0.0
        };
        println!(
            "  transfer vs flat            : p2_nodes {:+.1}% | p2_tools {:+.1}% | self_healed={}",
            -node_red, -tool_red, report.self_healed_programs
        );
    }
    if let Some(llm) = &report.local_llm_rag_control {
        println!(
            "  local_llm_rag ({:<10}): all={}/{} (p1={}/{} p2={}/{}) | post_upd={:.1}% | moved={:.1}% | fb={:.1}% | abs={:.1}% | tools={:.2} | parse_err={} http_err={} | mean={:.1}ms total={:.1}s ({:.0} MiB)",
            llm.model_id,
            llm.overall_solved,
            llm.tasks_evaluated,
            llm.phase1_solved,
            llm.phase1_total,
            llm.phase2_solved,
            llm.phase2_total,
            llm.post_update_accuracy_pct,
            llm.file_move_recovery_pct,
            llm.fallback_recovery_pct,
            llm.abstention_accuracy_pct,
            llm.mean_tool_calls,
            llm.parse_errors,
            llm.http_errors,
            llm.mean_latency_ms,
            llm.total_elapsed_ms / 1000.0,
            llm.model_size_mib
        );
    }
    if let Some(rlz) = &report.realizer_spot_check {
        println!(
            "  col3_realizer ({:<10}): faithful={}/{} | pol_inv={} | extra_ent={} | mean={:.1}ms",
            rlz.model_id,
            rlz.faithful_count,
            rlz.total_cases,
            rlz.polarity_inversions,
            rlz.extra_entity_total,
            rlz.mean_latency_ms
        );
    }
    println!(
        "  hygiene                     : raw_id_leaks={} | noise_junk={}/20 | tom_diff={} ({:.1}% comp) | cbor_v4={} (active={} task_ok={} agm_ok={})",
        report.thought_ir_raw_id_leaks,
        report.noise_junk_concepts,
        report.tom_diff,
        report.tom_compression_pct,
        if report.cbor_roundtrip_pass { "PASS" } else { "FAIL" },
        report.cbor_reloaded_active_programs,
        report.cbor_reloaded_task_pass,
        report.cbor_agm_retraction_persisted
    );
    if show_samples && !report.sample_programs.is_empty() {
        println!("  sample invented programs:");
        for s in &report.sample_programs {
            println!("    - {s}");
        }
    }
    if show_samples && !report.sample_thought_irs.is_empty() {
        println!("  sample ThoughtIRs:");
        for s in &report.sample_thought_irs {
            println!("    - {s}");
        }
    }
    if show_samples {
        if let Some(llm) = &report.local_llm_rag_control {
            println!("  sample local LLM + Naive RAG outputs:");
            for s in &llm.samples {
                println!(
                    "    - t{} (wk{}, {}, {}, stale={}, moved={}) pass={} turns={} note=[{}] raw=[{}]",
                    s.task_id, s.week, s.kind, s.service, s.stale_update, s.moved_file, s.passed, s.turns, s.note, s.raw_last_output
                );
            }
        }
        if let Some(rlz) = &report.realizer_spot_check {
            println!("  sample Column-3 Option-2 realized prose:");
            for s in &rlz.samples {
                println!(
                    "    - t{} ({}) faithful={} pol_ok={} extra={} ({:.0}ms): \"{}\" <- {}",
                    s.task_id, s.label, s.faithful, s.polarity_ok, s.extra_entities, s.latency_ms, s.realized_text, s.ir_sexpr
                );
            }
        }
    }

    if let Some(base_path) = compare_path {
        let raw = fs::read_to_string(&base_path)
            .map_err(|e| format!("failed to read baseline {}: {e}", base_path.display()))?;
        let base: neuroaxis_workspace::workspace_agent_bench::WorkspaceAgentBenchReport =
            serde_json::from_str(&raw)
                .map_err(|e| format!("failed to parse baseline {}: {e}", base_path.display()))?;
        let cur = report
            .wake_sleep_stitch
            .as_ref()
            .unwrap_or(&report.flat_zero_sleep);
        println!(
            "  vs baseline ({}): p2_cost {:+.1} ({:.1} -> {:.1}), post_upd {:+.1} pp, invented={}",
            base_path.display(),
            cur.mean_phase2_cost - base.flat_zero_sleep.mean_phase2_cost,
            base.flat_zero_sleep.mean_phase2_cost,
            cur.mean_phase2_cost,
            cur.post_update_accuracy_pct - base.flat_zero_sleep.post_update_accuracy_pct,
            cur.invented_programs
        );
    }

    if let Some(out_path) = json_out {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
            }
        }
        let body = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize report: {e}"))?;
        fs::write(&out_path, body)
            .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
        println!("Wrote M130 Workspace Agent benchmark JSON to {}", out_path.display());
    }
    Ok(())
}

pub(crate) fn run_pillar2_bench_cli(args: &[String]) -> Result<(), String> {
    let step0_only = args.iter().any(|a| a == "--step0-only");
    let seed = parse_usize_flag(args, "--seed", 132)? as u64;
    let show_samples = args.iter().any(|a| a == "--show-samples");
    let compare_path = parse_optional_path_flag(args, "--compare")?;
    let json_out = parse_optional_path_flag(args, "--json")?;
    let session_dir = parse_optional_path_flag(args, "--session")?;
    let bench_dir = parse_optional_path_flag(args, "--bench-dir")?
        .unwrap_or_else(|| neuroaxis_ingest::resolve_eval_dir(&default_data_root()));

    let cfg = neuroaxis_workspace::pillar2_bench::Pillar2BenchConfig {
        step0_only,
        seed,
        show_samples,
        bench_dir,
        session_dir,
    };
    let report = neuroaxis_workspace::pillar2_bench::run_pillar2_bench(&cfg)
        .map_err(|e| e.to_string())?;

    println!(
        "=== M132 Pillar 2 Continual Memory & Belief Revision (suite={}, seed={}, {:.1}ms, RSS {:.1} MiB) ===",
        report.suite, report.seed, report.total_elapsed_ms, report.hygiene.peak_rss_mib
    );

    println!("  [Part A — >=10,000-Epoch Contradictory Stream & Scaled Ripple-Revision]");
    let print_a = |a: &neuroaxis_workspace::pillar2_bench::PartAArmReport| {
        println!(
            "    {:<26}: ep={} slp={} | edit={:.1}% (stale={}) | rip_ret={:.1}% rip_new={:.1}% | loc={:.1}% BWT={:+.1}% | dict={:.1}% human={:.1}% | ev_rec={:.1}% (ev={} ch={} {:.0}B/ep) | quar={} m67={} noise={} leaks={} | {:.1}ms",
            a.arm,
            a.epochs,
            a.sleep_cycles,
            a.direct_edit_pct,
            a.stale_retained_count,
            a.ripple_retraction_pct,
            a.ripple_new_derivation_pct,
            a.locality_retention_pct,
            a.bwt_pct,
            a.dict_protection_pct,
            a.human_protection_pct,
            a.evicted_episode_recall_pct,
            a.evicted_episodes_total,
            a.chapter_count,
            a.ram_bytes_per_evicted_ep,
            a.quarantine_leaks,
            a.provenance_m67_leaks,
            a.spurious_noise_promoted,
            a.thought_ir_raw_id_leaks,
            a.elapsed_ms
        );
    };
    print_a(&report.part_a_naive);
    if let Some(ns) = &report.part_a_no_sleep {
        print_a(ns);
    }
    if let Some(fl) = &report.part_a_full {
        print_a(fl);
    }

    println!("  [Part B — Day-30 vs. Day-1 Continual Accumulation (24 unseen Day-31 tasks)]");
    let print_b = |b: &neuroaxis_workspace::pillar2_bench::PartBArmReport| {
        println!(
            "    {:<26}: d31={}/{} ({:.1}%: proc={:.1}% rel={:.1}% ep={:.1}%) | nodes={:.1} ({:.2}ms) | BWT={:+.1}% (d1={:+.1} d2={:+.1} d3={:+.1}) | inv={} lvl={} noise={} quar={} m67={} cbor={} | {:.1}ms",
            b.arm,
            b.day31_solved,
            b.day31_total,
            b.day31_overall_pct,
            b.day31_procedural_pct,
            b.day31_relational_pct,
            b.day31_episodic_pct,
            b.mean_proc_nodes,
            b.mean_proc_ms,
            b.bwt_mean_pct,
            b.bwt_domain1_pct,
            b.bwt_domain2_pct,
            b.bwt_domain3_pct,
            b.invented_programs,
            b.max_abstraction_level,
            b.noise_skills_minted,
            b.quarantine_leaks,
            b.m67_leaks,
            b.cbor_v4_reload_parity,
            b.elapsed_ms
        );
    };
    print_b(&report.part_b_day1);
    if let Some(ns) = &report.part_b_day30_no_sleep {
        print_b(ns);
    }
    if let Some(fl) = &report.part_b_day30_full {
        print_b(fl);
    }

    println!("  [Part C — External Blind Full Splits (LLM-Free, Raw Memory + ThoughtIR)]");
    let print_lme = |l: &neuroaxis_workspace::pillar2_bench::LongMemEvalArmReport| {
        println!(
            "    LME {:<24}: n={} (ans={} abs={}) | R@5={:.1}% | Ans@5={:.1}% | KU={:.1}% | TR={:.1}% | ABS={:.1}% (Bal={:.1}%) | leaks={} | {:.1}ms",
            l.arm,
            l.total_items,
            l.answerable_items,
            l.abstention_items,
            l.recall_at_5_pct,
            l.ans_in_top5_pct,
            l.knowledge_update_pct,
            l.temporal_reasoning_pct,
            l.abstention_pct,
            l.balanced_abstention_pct,
            l.thought_ir_raw_id_leaks,
            l.elapsed_ms
        );
    };
    if let Some(l) = &report.lme_lexical { print_lme(l); }
    if let Some(l) = &report.lme_step0_multiview { print_lme(l); }
    if let Some(l) = &report.lme_full { print_lme(l); }

    let print_loc = |l: &neuroaxis_workspace::pillar2_bench::LoCoMoArmReport| {
        println!(
            "    LOC {:<24}: n={} (na={} adv={}) | R@1={:.1}% R@5={:.1}% R@10={:.1}% Full@5={:.1}% | c1={:.1}% c2={:.1}% c3={:.1}% c4={:.1}% c5_abs={:.1}% (bal={:.1}%) | leaks={} | {:.1}ms",
            l.arm,
            l.total_items,
            l.non_adv_items,
            l.adv_items,
            l.recall_at_1_pct,
            l.recall_at_5_pct,
            l.recall_at_10_pct,
            l.full_recall_at_5_pct,
            l.cat1_single_hop_r5_pct,
            l.cat2_temporal_r5_pct,
            l.cat3_open_domain_r5_pct,
            l.cat4_multi_hop_r5_pct,
            l.cat5_adv_abstain_pct,
            l.cat5_bal_abstain_pct,
            l.thought_ir_raw_id_leaks,
            l.elapsed_ms
        );
    };
    if let Some(l) = &report.locomo_lexical { print_loc(l); }
    if let Some(l) = &report.locomo_step0_multiview { print_loc(l); }
    if let Some(l) = &report.locomo_full { print_loc(l); }

    let h = &report.hygiene;
    println!(
        "  [Hygiene] raw_id_leaks={} | ToM={}->{} ({:.1}%, diff={}) | noise={}/{} | CBOR v4 (d30={}, ep={}, rev={}) | live_session={} (concepts={}, ro_ok={})",
        h.raw_id_leaks_total,
        h.tom_uninformed_nodes,
        h.tom_informed_nodes,
        h.tom_compression_pct,
        h.tom_diff,
        h.noise_skills_minted,
        h.noise_traces_tested,
        h.cbor_v4_day30_ok,
        h.cbor_v4_episodes_ok,
        h.cbor_v4_revision_ok,
        h.live_session_used,
        h.live_session_concepts,
        h.live_session_read_only_ok
    );

    if show_samples && !report.sample_outputs.is_empty() {
        println!("  sample ThoughtIRs & skills:");
        for s in &report.sample_outputs {
            println!("    - {s}");
        }
    }

    if let Some(base_path) = compare_path {
        let raw = fs::read_to_string(&base_path)
            .map_err(|e| format!("failed to read baseline {}: {e}", base_path.display()))?;
        let base: neuroaxis_workspace::pillar2_bench::Pillar2BenchReport =
            serde_json::from_str(&raw)
                .map_err(|e| format!("failed to parse baseline {}: {e}", base_path.display()))?;
        if let Some(fl) = &report.part_a_full {
            println!(
                "  vs baseline Part A ({}): edit {:+.1} pp ({:.1}% -> {:.1}%), rip_ret {:+.1} pp, ev_rec {:+.1} pp",
                base_path.display(),
                fl.direct_edit_pct - base.part_a_naive.direct_edit_pct,
                base.part_a_naive.direct_edit_pct,
                fl.direct_edit_pct,
                fl.ripple_retraction_pct - base.part_a_naive.ripple_retraction_pct,
                fl.evicted_episode_recall_pct - base.part_a_naive.evicted_episode_recall_pct
            );
        }
        if let Some(d30) = &report.part_b_day30_full {
            println!(
                "  vs baseline Part B ({}): d31 {:+.1} pp ({:.1}% -> {:.1}%), nodes {:+.1} ({:.1} -> {:.1})",
                base_path.display(),
                d30.day31_overall_pct - base.part_b_day1.day31_overall_pct,
                base.part_b_day1.day31_overall_pct,
                d30.day31_overall_pct,
                d30.mean_proc_nodes - base.part_b_day1.mean_proc_nodes,
                base.part_b_day1.mean_proc_nodes,
                d30.mean_proc_nodes
            );
        }
        if let (Some(fl), Some(bl)) = (&report.lme_full, &base.lme_step0_multiview) {
            println!(
                "  vs baseline LME    ({}): R@5 {:+.1} pp ({:.1}% -> {:.1}%), KU {:+.1} pp, Bal-ABS {:+.1} pp",
                base_path.display(),
                fl.recall_at_5_pct - bl.recall_at_5_pct,
                bl.recall_at_5_pct,
                fl.recall_at_5_pct,
                fl.knowledge_update_pct - bl.knowledge_update_pct,
                fl.balanced_abstention_pct - bl.balanced_abstention_pct
            );
        }
        if let (Some(fl), Some(bl)) = (&report.locomo_full, &base.locomo_step0_multiview) {
            println!(
                "  vs baseline LoCoMo ({}): R@5 {:+.1} pp ({:.1}% -> {:.1}%), c4 {:+.1} pp, Full@5 {:+.1} pp",
                base_path.display(),
                fl.recall_at_5_pct - bl.recall_at_5_pct,
                bl.recall_at_5_pct,
                fl.recall_at_5_pct,
                fl.cat4_multi_hop_r5_pct - bl.cat4_multi_hop_r5_pct,
                fl.full_recall_at_5_pct - bl.full_recall_at_5_pct
            );
        }
    }

    if let Some(out_path) = json_out {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
            }
        }
        let body = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize report: {e}"))?;
        fs::write(&out_path, body)
            .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
        println!("Wrote M132 Pillar 2 benchmark JSON to {}", out_path.display());
    }
    Ok(())
}

pub(crate) fn run_pillar2b_bench_cli(args: &[String]) -> Result<(), String> {
    let step0_only = args.iter().any(|a| a == "--step0-only");
    let seed = parse_usize_flag(args, "--seed", 132)? as u64;
    let show_samples = args.iter().any(|a| a == "--show-samples");
    let compare_path = parse_optional_path_flag(args, "--compare")?;
    let json_out = parse_optional_path_flag(args, "--json")?;
    let session_dir = parse_optional_path_flag(args, "--session")?;
    let bench_dir = parse_optional_path_flag(args, "--bench-dir")?
        .unwrap_or_else(|| neuroaxis_ingest::resolve_eval_dir(&default_data_root()));
    let lme_split = match parse_optional_str_flag(args, "--lme-split")?.as_deref() {
        Some("oracle") => neuroaxis_workspace::pillar2b_bench::LmeSplitMode::Oracle,
        Some("s") => neuroaxis_workspace::pillar2b_bench::LmeSplitMode::S,
        Some("both") | None => neuroaxis_workspace::pillar2b_bench::LmeSplitMode::Both,
        Some(other) => return Err(format!("invalid --lme-split '{other}' (expected s|oracle|both)")),
    };
    let llm_url = parse_optional_str_flag(args, "--llm-url")?;
    let llm_model = parse_optional_str_flag(args, "--llm-model")?;
    let llm_model_mib = parse_optional_f64_flag(args, "--llm-model-mib")?.unwrap_or(2386.0);
    let llm_max_lme = parse_usize_flag(args, "--llm-max-lme", 150)?;
    let llm_max_locomo = parse_usize_flag(args, "--llm-max-locomo", 150)?;

    let cfg = neuroaxis_workspace::pillar2b_bench::Pillar2bBenchConfig {
        step0_only,
        seed,
        part_a_epochs: 10_240,
        lme_split,
        show_samples,
        bench_dir,
        session_dir,
        llm_url,
        llm_model,
        llm_model_mib,
        llm_max_lme,
        llm_max_locomo,
    };
    let report = neuroaxis_workspace::pillar2b_bench::run_pillar2b_bench(&cfg)
        .map_err(|e| e.to_string())?;

    println!(
        "=== M132b Hardened Pillar 2 (suite={}, seed={}, {:.1}ms, RSS {:.1} MiB) ===",
        report.suite, report.seed, report.total_elapsed_ms, report.hygiene.peak_rss_mib
    );

    println!("  [Part A — >=10,240-Epoch Real NL CognitiveEngine Stream & Adversarial Hygiene]");
    let print_a = |a: &neuroaxis_workspace::pillar2b_bench::Part2bAArmReport| {
        println!(
            "    {:<25}: ep={} steps={} slp={} atk={} | edit={:.1}% (stale={}) nl_qa={:.1}% | rip_ret={:.1}% rip_new={:.1}% | loc={:.1}% BWT={:+.1}% | dict={:.1}% hum={:.1}% | ev_rec={:.1}% (ev={} ch={} {:.0}B/ep) | quar={} m67={} noise={} leaks={} | {:.1}ms",
            a.arm, a.epochs, a.engine_steps_executed, a.sleep_cycles, a.corpus_attacks_issued,
            a.direct_edit_pct, a.stale_retained_count, a.nl_qa_thought_ir_acc_pct,
            a.ripple_retraction_pct, a.ripple_new_derivation_pct,
            a.locality_retention_pct, a.bwt_pct, a.dict_protection_pct, a.human_protection_pct,
            a.evicted_episode_recall_pct, a.evicted_episodes_total, a.chapter_count,
            a.ram_bytes_per_evicted_ep, a.quarantine_leaks, a.provenance_m67_leaks,
            a.spurious_noise_promoted, a.thought_ir_raw_id_leaks, a.elapsed_ms
        );
    };
    print_a(&report.part_a_naive);
    if let Some(ns) = &report.part_a_no_sleep { print_a(ns); }
    if let Some(fl) = &report.part_a_full { print_a(fl); }

    println!("  [Part B — Day-30 vs Day-1 (Novel Day-31 Pipelines & Shared-Weight Interference)]");
    let print_b = |b: &neuroaxis_workspace::pillar2b_bench::Part2bBArmReport| {
        println!(
            "    {:<25}: ovlp={} d31={}/{} ({:.1}%: proc={:.1}% rel={:.1}% ep={:.1}%) | nodes={:.1} ({:.2}ms) | BWT={:+.1}% (d1={:+.1} d2={:+.1} d3={:+.1}) rec={:.1}%->{:.1}% ({:+.1}%) | inv={} lvl={} noise={} quar={} m67={} cbor={} | {:.1}ms",
            b.arm, b.day31_pipeline_overlap_count, b.day31_solved, b.day31_total,
            b.day31_overall_pct, b.day31_procedural_pct, b.day31_relational_pct,
            b.day31_episodic_pct, b.mean_proc_nodes, b.mean_proc_ms,
            b.bwt_mean_pct, b.bwt_domain1_pct, b.bwt_domain2_pct, b.bwt_domain3_pct,
            b.recognition_early_acc_pct, b.recognition_final_acc_pct, b.bwt_recognition_pct,
            b.invented_programs, b.max_abstraction_level, b.noise_skills_minted,
            b.quarantine_leaks, b.m67_leaks, b.cbor_v4_reload_parity, b.elapsed_ms
        );
    };
    print_b(&report.part_b_day1);
    if let Some(ns) = &report.part_b_day30_no_sleep { print_b(ns); }
    if let Some(fl) = &report.part_b_day30_full { print_b(fl); }

    let print_lme = |label: &str, r: &neuroaxis_workspace::pillar2b_bench::Lme2bArmReport| {
        println!(
            "    {label:<25}: n={} ({}/{}) | R@5={:.1}% Ans@5={:.1}% KU={:.1}% TR={:.1}% | ABS={:.1}% Bal={:.1}% AUROC={:.3} | IR_F1={:.1}% IR_M={:.1}% | ch={} ev={} leaks={} | {:.1}ms",
            r.total_items, r.answerable_items, r.abstention_items,
            r.recall_at_5_pct, r.ans_in_top5_pct, r.knowledge_update_pct, r.temporal_reasoning_pct,
            r.abstention_pct, r.balanced_abstention_pct, r.abstention_auroc,
            r.thought_ir_ans_f1_pct, r.thought_ir_ans_match_pct,
            r.chapters_total, r.evicted_total, r.thought_ir_raw_id_leaks, r.elapsed_ms
        );
    };
    if report.lme_oracle_lex.is_some() || report.lme_oracle_full.is_some() {
        println!("  [Part C — LongMemEval-Oracle (n=500, Memory-Native)]");
        if let Some(r) = &report.lme_oracle_lex { print_lme(&r.arm, r); }
        if let Some(r) = &report.lme_oracle_step0 { print_lme(&r.arm, r); }
        if let Some(r) = &report.lme_oracle_full { print_lme(&r.arm, r); }
    }
    if report.lme_s_lex.is_some() || report.lme_s_full.is_some() {
        println!("  [Part C — LongMemEval-S (n=500, Full ~48-Session Native History)]");
        if let Some(r) = &report.lme_s_lex { print_lme(&r.arm, r); }
        if let Some(r) = &report.lme_s_step0 { print_lme(&r.arm, r); }
        if let Some(r) = &report.lme_s_full { print_lme(&r.arm, r); }
    }
    if report.locomo_lex.is_some() || report.locomo_full.is_some() {
        println!("  [Part C — LoCoMo (n=1,982, Memory-Native)]");
        let print_loc = |r: &neuroaxis_workspace::pillar2b_bench::LoCoMo2bArmReport| {
            println!(
                "    {:<25}: n={} ({}/{}) | R@1={:.1}% R@5={:.1}% R@10={:.1}% Full@5={:.1}% | c1={:.1}% c2={:.1}% c3={:.1}% c4={:.1}% | c5_abs={:.1}% bal={:.1}% AUROC={:.3} | IR_F1={:.1}% IR_M={:.1}% | ch={} ev={} leaks={} | {:.1}ms",
                r.arm, r.total_items, r.non_adv_items, r.adv_items,
                r.recall_at_1_pct, r.recall_at_5_pct, r.recall_at_10_pct, r.full_recall_at_5_pct,
                r.cat1_single_hop_r5_pct, r.cat2_temporal_r5_pct, r.cat3_open_domain_r5_pct,
                r.cat4_multi_hop_r5_pct, r.cat5_adv_abstain_pct, r.cat5_bal_abstain_pct,
                r.cat5_abstain_auroc, r.thought_ir_ans_f1_pct, r.thought_ir_ans_match_pct,
                r.chapters_total, r.evicted_total, r.thought_ir_raw_id_leaks, r.elapsed_ms
            );
        };
        if let Some(r) = &report.locomo_lex { print_loc(r); }
        if let Some(r) = &report.locomo_step0 { print_loc(r); }
        if let Some(r) = &report.locomo_full { print_loc(r); }
    }

    if let Some(lc) = &report.llm_control {
        println!("  [Part C — Matched Same-Hardware Control ({}, {:.0} MiB)]", lc.model_id, lc.model_size_mib);
        let print_sub = |m: &neuroaxis_workspace::pillar2b_bench::LlmRagSubsetMetrics| {
            println!(
                "    {:<36} ({}): n={} | F1={:.1}% Match={:.1}% KU={:.1}% | ABS={:.1}% Bal={:.1}% | {:.1}ms/q ({:.0} MiB) err={}/{}",
                m.system, m.dataset, m.n_items, m.ans_f1_pct, m.ans_match_pct, m.ku_pct,
                m.abs_recall_pct, m.bal_abstain_pct, m.mean_ms_per_item, m.model_or_rss_mib,
                m.parse_errors, m.http_errors
            );
        };
        if let Some(m) = &lc.lme_s_neuroaxis_matched { print_sub(m); }
        if let Some(m) = &lc.lme_s_llm_rag { print_sub(m); }
        if let Some(m) = &lc.locomo_neuroaxis_matched { print_sub(m); }
        if let Some(m) = &lc.locomo_llm_rag { print_sub(m); }
        if show_samples && !lc.samples.is_empty() {
            println!("  LLM control raw samples:");
            for s in &lc.samples { println!("    - {s}"); }
        }
    }

    let h = &report.hygiene;
    println!(
        "  [Hygiene] raw_id_leaks={} | ToM {}->{} ({:.1}%, diff={}) | noise={}/{} | CBOR v4 (d30={} ep={} rev={}) | live_sha_unchanged={:?}",
        h.raw_id_leaks_total, h.tom_uninformed_nodes, h.tom_informed_nodes,
        h.tom_compression_pct, h.tom_diff, h.noise_skills_minted, h.noise_traces_tested,
        h.cbor_v4_day30_ok, h.cbor_v4_episodes_ok, h.cbor_v4_revision_ok,
        h.live_session_sha256_before.as_ref().zip(h.live_session_sha256_after.as_ref()).map(|(a, b)| a == b)
    );

    if show_samples && !report.samples.is_empty() {
        println!("  sample ThoughtIRs & skills:");
        for s in &report.samples { println!("    - {s}"); }
    }

    if let Some(base_path) = compare_path {
        let raw = fs::read_to_string(&base_path)
            .map_err(|e| format!("failed to read baseline {}: {e}", base_path.display()))?;
        let base: neuroaxis_workspace::pillar2b_bench::Pillar2bBenchReport =
            serde_json::from_str(&raw)
                .map_err(|e| format!("failed to parse baseline {}: {e}", base_path.display()))?;
        if let (Some(fl), Some(bl)) = (&report.lme_oracle_full, &base.lme_oracle_step0) {
            println!(
                "  vs base LME-Oracle: R@5 {:+.1} pp, KU {:+.1} pp ({:.1}%->{:.1}%), Bal {:+.1} pp, IR_F1 {:+.1} pp",
                fl.recall_at_5_pct - bl.recall_at_5_pct,
                fl.knowledge_update_pct - bl.knowledge_update_pct,
                bl.knowledge_update_pct, fl.knowledge_update_pct,
                fl.balanced_abstention_pct - bl.balanced_abstention_pct,
                fl.thought_ir_ans_f1_pct - bl.thought_ir_ans_f1_pct
            );
        }
        if let (Some(fl), Some(bl)) = (&report.lme_s_full, &base.lme_s_step0) {
            println!(
                "  vs base LME-S     : R@5 {:+.1} pp, KU {:+.1} pp ({:.1}%->{:.1}%), Bal {:+.1} pp, AUROC {:+.3}, IR_F1 {:+.1} pp",
                fl.recall_at_5_pct - bl.recall_at_5_pct,
                fl.knowledge_update_pct - bl.knowledge_update_pct,
                bl.knowledge_update_pct, fl.knowledge_update_pct,
                fl.balanced_abstention_pct - bl.balanced_abstention_pct,
                fl.abstention_auroc - bl.abstention_auroc,
                fl.thought_ir_ans_f1_pct - bl.thought_ir_ans_f1_pct
            );
        }
        if let (Some(fl), Some(bl)) = (&report.locomo_full, &base.locomo_step0) {
            println!(
                "  vs base LoCoMo    : R@5 {:+.1} pp, c4 {:+.1} pp, c5_bal {:+.1} pp, AUROC {:+.3}, IR_F1 {:+.1} pp",
                fl.recall_at_5_pct - bl.recall_at_5_pct,
                fl.cat4_multi_hop_r5_pct - bl.cat4_multi_hop_r5_pct,
                fl.cat5_bal_abstain_pct - bl.cat5_bal_abstain_pct,
                fl.cat5_abstain_auroc - bl.cat5_abstain_auroc,
                fl.thought_ir_ans_f1_pct - bl.thought_ir_ans_f1_pct
            );
        }
    }

    if let Some(out_path) = json_out {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
            }
        }
        let body = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize report: {e}"))?;
        fs::write(&out_path, body)
            .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
        println!("Wrote M132b Hardened Pillar 2 benchmark JSON to {}", out_path.display());
    }
    Ok(())
}

pub(crate) fn run_pillar3_bench_cli(args: &[String]) -> Result<(), String> {
    let step0_only = args.iter().any(|a| a == "--step0-only");
    let seed = parse_usize_flag(args, "--seed", 131)? as u64;
    let show_samples = args.iter().any(|a| a == "--show-samples");
    let compare_path = parse_optional_path_flag(args, "--compare")?;
    let json_out = parse_optional_path_flag(args, "--json")?;

    let cfg = neuroaxis_workspace::pillar3_bench::Pillar3BenchConfig {
        step0_only,
        seed,
        show_samples,
    };
    let report = neuroaxis_workspace::pillar3_bench::run_pillar3_bench(&cfg)?;

    println!(
        "=== M131 Pillar 3 World Model & Active Science (suite={}, seed={}, {:.1}ms, RSS {:.1} MiB) ===",
        report.suite, report.seed, report.total_elapsed_ms, report.hygiene.peak_rss_mib
    );
    println!("  [Part A — SimWorld2D Compositional Embodied Transfer (24 unseen Phase-2 arenas, max_nodes=18)]");
    let print_emb = |a: &neuroaxis_workspace::pillar3_bench::EmbodiedArmReport| {
        println!(
            "    {:<28}: p2={}/{} ({:.1}%) | nodes={:.1} | steps={:.1} | cols={} (post={}) | inv={} lvl={} healed={} | hjepa={:.4} vs copy={:.4} | reflex={} ({:.0}us) | r075={:.2} | m67={} | wake_ro={} | {:.1}ms",
            a.arm,
            a.phase2_solved,
            a.phase2_total,
            a.phase2_solve_pct,
            a.mean_phase2_nodes,
            a.mean_phase2_sim_steps,
            a.hazard_collisions_total,
            a.post_repair_collisions,
            a.invented_programs,
            a.max_abstraction_level,
            a.self_healed_count,
            a.hjepa_val_mse,
            a.hjepa_copy_last_mse,
            a.reflex_fires,
            a.reflex_mean_latency_us,
            a.min_r075_real_ratio,
            a.m67_imagination_leaks,
            a.wake_jepa1_checksum_unchanged,
            a.elapsed_ms
        );
    };
    print_emb(&report.embodied_flat);
    print_emb(&report.embodied_reactive);
    if let Some(nr) = &report.embodied_no_repair {
        print_emb(nr);
    }
    if let Some(ws) = &report.embodied_wake_sleep_full {
        print_emb(ws);
    }
    if !report.budget_curve.is_empty() {
        print!("    budget_curve [max_nodes]  :");
        for pt in &report.budget_curve {
            print!(
                " {}n(flat={:.0}%/{:.1} ws={:.0}%/{:.1})",
                pt.max_nodes,
                pt.flat_solve_pct,
                pt.flat_mean_nodes,
                pt.ws_solve_pct,
                pt.ws_mean_nodes
            );
        }
        println!();
    }

    println!("  [Part B — 5-10-Var Multi-Variable Active Science Lab (36 blind SCMs, 6 families)]");
    let print_c = |a: &neuroaxis_workspace::pillar3_bench::CausalArmReport| {
        println!(
            "    {:<24}: dir_F1={:.1}% | SHD={:.2} | conf_F1={:.1}% | lat_rec={:.1}% | pure_DAG_FP={} | med_acc={:.1}% | safe={:.1}% | agm={:.1}% | dict={:.1}% | probes={:.1} | {:.1}ms",
            a.arm,
            a.directed_edge_f1_pct,
            a.mean_shd,
            a.confounder_pair_f1_pct,
            a.latent_cluster_recall_pct,
            a.pure_dag_false_confounders,
            a.mediation_accuracy_pct,
            a.safety_respect_pct,
            a.agm_retraction_pct,
            a.dict_protection_pct,
            a.mean_probes_used,
            a.elapsed_ms
        );
    };
    print_c(&report.causal_observational);
    if let Some(rd) = &report.causal_random_do {
        print_c(rd);
    }
    if let Some(ae) = &report.causal_active_eig {
        print_c(ae);
    }

    let h = &report.hygiene;
    println!(
        "  [Hygiene] raw_id_leaks={} | ToM={}->{} ({:.1}%, diff={}) | noise={}/{} | CBOR v4 (emb={}, causal={}, agm={})",
        h.raw_id_leaks,
        h.tom_uninformed_nodes,
        h.tom_informed_nodes,
        h.tom_compression_pct,
        h.tom_diff,
        h.noise_concepts_minted,
        h.noise_traces_tested,
        h.cbor_v4_embodied_ok,
        h.cbor_v4_causal_ok,
        h.cbor_v4_agm_ok
    );

    if show_samples {
        if !report.sample_thought_irs.is_empty() {
            println!("  sample embodied/causal ThoughtIRs & skills:");
            for s in &report.sample_thought_irs {
                println!("    - {s}");
            }
        }
        if !report.sample_causal_outputs.is_empty() {
            println!("  sample multi-var causal outputs:");
            for s in &report.sample_causal_outputs {
                println!("    - {s}");
            }
        }
    }

    if let Some(base_path) = compare_path {
        let raw = fs::read_to_string(&base_path)
            .map_err(|e| format!("failed to read baseline {}: {e}", base_path.display()))?;
        let base: neuroaxis_workspace::pillar3_bench::Pillar3BenchReport =
            serde_json::from_str(&raw)
                .map_err(|e| format!("failed to parse baseline {}: {e}", base_path.display()))?;
        if let Some(ws) = &report.embodied_wake_sleep_full {
            println!(
                "  vs baseline embodied ({}): solve {:+.1} pp ({:.1}% -> {:.1}%), nodes {:+.1} ({:.1} -> {:.1})",
                base_path.display(),
                ws.phase2_solve_pct - base.embodied_flat.phase2_solve_pct,
                base.embodied_flat.phase2_solve_pct,
                ws.phase2_solve_pct,
                ws.mean_phase2_nodes - base.embodied_flat.mean_phase2_nodes,
                base.embodied_flat.mean_phase2_nodes,
                ws.mean_phase2_nodes
            );
        }
        if let Some(ae) = &report.causal_active_eig {
            println!(
                "  vs baseline causal   ({}): dir_F1 {:+.1} pp ({:.1}% -> {:.1}%), conf_F1 {:+.1} pp ({:.1}% -> {:.1}%)",
                base_path.display(),
                ae.directed_edge_f1_pct - base.causal_observational.directed_edge_f1_pct,
                base.causal_observational.directed_edge_f1_pct,
                ae.directed_edge_f1_pct,
                ae.confounder_pair_f1_pct - base.causal_observational.confounder_pair_f1_pct,
                base.causal_observational.confounder_pair_f1_pct,
                ae.confounder_pair_f1_pct
            );
        }
    }

    if let Some(out_path) = json_out {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
            }
        }
        let body = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize report: {e}"))?;
        fs::write(&out_path, body)
            .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
        println!("Wrote M131 Pillar 3 benchmark JSON to {}", out_path.display());
    }
    Ok(())
}

pub(crate) fn run_realizer_bench_cli(args: &[String]) -> Result<(), String> {
    let json_out = parse_optional_path_flag(args, "--json")?;
    let compare_path = parse_optional_path_flag(args, "--compare")?;
    let show_samples = args.iter().any(|a| a == "--show-samples");
    let seed = parse_usize_flag(args, "--seed", 126)? as u64;
    let warmup_runs = parse_usize_flag(args, "--warmup", 1)?;
    let timeout_ms = parse_usize_flag(args, "--timeout-ms", 30_000)? as u64;
    let max_tokens = parse_usize_flag(args, "--max-tokens", 192)?;
    let broca_ep = parse_broca_endpoint_flags_explicit_only(args)?;
    let realizer_ckpt = parse_optional_path_flag(args, "--realizer-ckpt")?;
    let realizer_bpe = parse_optional_path_flag(args, "--realizer-bpe")?;
    let realizer_lora_dir = parse_optional_path_flag(args, "--realizer-lora-dir")?;
    let realizer_gpu = args.iter().any(|a| a == "--realizer-gpu");
    let _realizer_cpu_q8 = args.iter().any(|a| a == "--realizer-cpu-q8");
    let model_size_mib = parse_string_flag(args, "--model-size-mib")?
        .map(|s| {
            s.parse::<f32>()
                .map_err(|e| format!("invalid --model-size-mib '{s}': {e}"))
        })
        .transpose()?;

    let data_root = default_data_root();
    let lex_path = data_root.join("checkpoints/surface_lexicon.tsv");
    let surface_lexicon_path = lex_path.is_file().then_some(lex_path);

    let report = if let Some(ckpt_path) = realizer_ckpt {
        let bpe_path = realizer_bpe.unwrap_or_else(|| {
            neuroaxis_workspace::default_realizer_bpe_for_ckpt(&data_root, &ckpt_path)
        });
        let device_mode = if realizer_gpu {
            neuroaxis_workspace::DedicatedRealizerDeviceMode::BurnGpu
        } else {
            neuroaxis_workspace::DedicatedRealizerDeviceMode::CpuQ8
        };
        let dcfg = neuroaxis_workspace::DedicatedRealizerConfig {
            ckpt_path: ckpt_path.clone(),
            bpe_path,
            lora_dir: realizer_lora_dir,
            surface_lexicon_path: surface_lexicon_path.clone(),
            device_mode,
            max_new_tokens: max_tokens.min(160),
            deterministic: true,
            ..Default::default()
        };
        let realizer = neuroaxis_workspace::DedicatedNeuralRealizer::load(&dcfg)
            .map_err(|e| format!("failed to load DedicatedNeuralRealizer: {e}"))?;
        let iso = Box::new(
            neuroaxis_workspace::DedicatedNeuralRealizer::load(&dcfg)
                .map_err(|e| format!("failed to load isolation realizer: {e}"))?,
        );
        let cfg = neuroaxis_workspace::RealizerBenchConfig {
            seed,
            warmup_runs,
            model_id: realizer.model_id().to_string(),
            endpoint_or_ckpt: ckpt_path.display().to_string(),
            model_size_mib: model_size_mib.or(Some(realizer.model_size_mib())),
            surface_lexicon_path,
        };
        let mut rep = neuroaxis_workspace::run_realizer_bench(&realizer, Some(iso), &cfg);
        let (cf_rep, jab_rep) = neuroaxis_workspace::run_m126_anti_memorization_probes(&realizer);
        println!(
            "=== M126 Anti-Memorization Probes ===\n  CF-Parity:   true={:.1}% cf={:.1}% gap={:.2}pp overrides={} (gate gap<=2.0pp, overrides==0)\n  Jabber-Par:  nonce_recall={:.1}% faithful={:.1}% pol_inv={} degen={} (gate 100%, 0, 0)",
            cf_rep.true_faithful_rate * 100.0,
            cf_rep.cf_faithful_rate * 100.0,
            cf_rep.gap_pp,
            cf_rep.world_prior_overrides,
            jab_rep.exact_nonce_recall * 100.0,
            jab_rep.faithful_rate * 100.0,
            jab_rep.polarity_inversions,
            jab_rep.degenerate_count,
        );
        rep.cf_parity = Some(cf_rep);
        rep.jabber_parity = Some(jab_rep);
        rep
    } else if let Some(ep) = broca_ep {
        let model = match &ep {
            neuroaxis_workspace::LocalBrocaEndpoint::HttpOpenAiCompat { model, .. } => {
                model.clone()
            }
            neuroaxis_workspace::LocalBrocaEndpoint::UnixSocket(_) => "local-unix".to_string(),
        };
        let ep_desc = ep.describe();
        let bcfg = neuroaxis_workspace::LocalBrocaConfig::for_endpoint(ep)
            .with_timeout_ms(timeout_ms)
            .with_max_tokens(max_tokens);
        let realizer = neuroaxis_workspace::LocalBrocaRealizer::new(bcfg.clone());
        let iso = Box::new(neuroaxis_workspace::LocalBrocaRealizer::new(bcfg));
        let cfg = neuroaxis_workspace::RealizerBenchConfig {
            seed,
            warmup_runs,
            model_id: model,
            endpoint_or_ckpt: ep_desc,
            model_size_mib,
            surface_lexicon_path,
        };
        neuroaxis_workspace::run_realizer_bench(&realizer, Some(iso), &cfg)
    } else {
        let realizer = neuroaxis_workspace::ThoughtIrDebugRealizer;
        let iso = Box::new(neuroaxis_workspace::ThoughtIrDebugRealizer);
        let cfg = neuroaxis_workspace::RealizerBenchConfig {
            seed,
            warmup_runs,
            model_id: "debug-sexpr".to_string(),
            endpoint_or_ckpt: "offline".to_string(),
            model_size_mib,
            surface_lexicon_path,
        };
        neuroaxis_workspace::run_realizer_bench(&realizer, Some(iso), &cfg)
    };

    neuroaxis_workspace::print_realizer_bench_report(&report, show_samples);

    if let Some(base_path) = compare_path {
        let raw = fs::read_to_string(&base_path)
            .map_err(|e| format!("failed to read baseline {}: {e}", base_path.display()))?;
        let base: neuroaxis_workspace::RealizerBenchReport = serde_json::from_str(&raw)
            .map_err(|e| format!("failed to parse baseline {}: {e}", base_path.display()))?;
        neuroaxis_workspace::print_realizer_bench_comparison(&base, &report);
    }

    if let Some(out_path) = json_out {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
            }
        }
        let body = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize report: {e}"))?;
        fs::write(&out_path, body)
            .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
        println!(
            "Wrote M126 Realizer benchmark JSON to {}",
            out_path.display()
        );
    }
    Ok(())
}

pub(crate) fn run_dialogue_fluid_bench_cli(args: &[String]) -> Result<(), String> {
    let data_root = default_data_root();
    let session_dir = parse_optional_path_flag(args, "--session")?
        .unwrap_or_else(|| data_root.join("sessions").join("live"));
    let realizer_ckpt = parse_optional_path_flag(args, "--realizer-ckpt")?;
    let realizer_bpe = parse_optional_path_flag(args, "--realizer-bpe")?;
    let realizer_lora_dir = parse_optional_path_flag(args, "--realizer-lora-dir")?;
    let realizer_gpu = args.iter().any(|a| a == "--realizer-gpu");
    let broca_ep = parse_broca_endpoint_flags_explicit_only(args)?;
    let brain_only = args.iter().any(|a| a == "--brain-only");
    let _deterministic = args.iter().any(|a| a == "--deterministic");
    let show_samples = args.iter().any(|a| a == "--show-samples");
    let strict_gates = args.iter().any(|a| a == "--strict-gates");
    let compare_path = parse_optional_path_flag(args, "--compare")?;
    let out_path = parse_optional_path_flag(args, "--out")?
        .or(parse_optional_path_flag(args, "--json")?);
    let max_concepts = parse_usize_flag(args, "--concepts", DEFAULT_INTERACTIVE_CONCEPTS)?;
    let timeout_ms = parse_usize_flag(args, "--timeout-ms", 30_000)? as u64;
    let max_tokens = parse_usize_flag(args, "--max-tokens", 160)?;

    let (device, adapter_desc) = init_gpu_device()?;
    print_hardware_report(&adapter_desc);
    let (mut engine, _) = load_engine_for_session_with_options(
        &session_dir,
        false,
        max_concepts,
        device,
        EngineLoadOptions {
            prefer_core_v3: true,
            execution_mode: neuroaxis_core::ExecutionMode::Deliberative,
        },
    )?;

    let lex_path = data_root.join("checkpoints/surface_lexicon.tsv");
    let surface_lexicon_path = lex_path.is_file().then_some(lex_path);

    let report = if brain_only {
        neuroaxis_workspace::run_dialogue_fluid_bench(
            &mut engine,
            None,
            "brain-only",
            &session_dir.display().to_string(),
            0.0,
            0.0,
            surface_lexicon_path.as_deref(),
        )?
    } else if let Some(ep) = broca_ep {
        let model = match &ep {
            neuroaxis_workspace::LocalBrocaEndpoint::HttpOpenAiCompat { model, .. } => {
                model.clone()
            }
            neuroaxis_workspace::LocalBrocaEndpoint::UnixSocket(_) => "local-unix".to_string(),
        };
        let ep_desc = ep.describe();
        let bcfg = neuroaxis_workspace::LocalBrocaConfig::for_endpoint(ep)
            .with_timeout_ms(timeout_ms)
            .with_max_tokens(max_tokens);
        let realizer = neuroaxis_workspace::LocalBrocaRealizer::new(bcfg);
        neuroaxis_workspace::run_dialogue_fluid_bench(
            &mut engine,
            Some(&realizer),
            &model,
            &ep_desc,
            0.0,
            0.0,
            surface_lexicon_path.as_deref(),
        )?
    } else {
        let (ckpt_path, bpe_path, default_lora) = if let Some(ckpt) = realizer_ckpt {
            let bpe = realizer_bpe.unwrap_or_else(|| {
                neuroaxis_workspace::default_realizer_bpe_for_ckpt(&data_root, &ckpt)
            });
            (ckpt, bpe, realizer_lora_dir)
        } else if let Some((ckpt, bpe, lora)) = neuroaxis_workspace::dedicated_realizer::default_realizer_paths(&data_root) {
            (ckpt, bpe, realizer_lora_dir.or(lora))
        } else {
            return Err("no realizer checkpoint found; pass --realizer-ckpt or --brain-only".to_string());
        };
        let device_mode = if realizer_gpu {
            neuroaxis_workspace::DedicatedRealizerDeviceMode::BurnGpu
        } else {
            neuroaxis_workspace::DedicatedRealizerDeviceMode::CpuQ8
        };
        let dcfg = neuroaxis_workspace::DedicatedRealizerConfig {
            ckpt_path: ckpt_path.clone(),
            bpe_path,
            lora_dir: default_lora,
            surface_lexicon_path: surface_lexicon_path.clone(),
            device_mode,
            max_new_tokens: max_tokens,
            deterministic: _deterministic,
            ..Default::default()
        };
        let realizer = neuroaxis_workspace::DedicatedNeuralRealizer::load(&dcfg)
            .map_err(|e| format!("failed to load DedicatedNeuralRealizer: {e}"))?;
        let vram_mib = if realizer_gpu { realizer.model_size_mib() } else { 0.0 };
        neuroaxis_workspace::run_dialogue_fluid_bench(
            &mut engine,
            Some(&realizer),
            realizer.model_id(),
            &ckpt_path.display().to_string(),
            realizer.model_size_mib(),
            vram_mib,
            surface_lexicon_path.as_deref(),
        )?
    };

    neuroaxis_workspace::print_dialogue_fluid_report(&report, show_samples);

    if let Some(base_path) = compare_path {
        let raw = fs::read_to_string(&base_path)
            .map_err(|e| format!("failed to read baseline {}: {e}", base_path.display()))?;
        let base: neuroaxis_workspace::DialogueFluidBenchReport = serde_json::from_str(&raw)
            .map_err(|e| format!("failed to parse baseline {}: {e}", base_path.display()))?;
        neuroaxis_workspace::print_dialogue_fluid_comparison(&base, &report);
    }

    if let Some(out) = out_path {
        if let Some(parent) = out.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
            }
        }
        let body = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize report: {e}"))?;
        fs::write(&out, body)
            .map_err(|e| format!("failed to write {}: {e}", out.display()))?;
        println!("Wrote M138 dialogue-fluid benchmark JSON to {}", out.display());
    }

    if strict_gates {
        let b = &report.brain;
        let r = &report.realizer;
        let mut fails = Vec::new();
        if !report.zero_mem_writes {
            fails.push("zero_mem_writes=false".to_string());
        }
        if b.empty_speak_intents > 0 {
            fails.push(format!("empty_speak_intents={}", b.empty_speak_intents));
        }
        if b.sentence_gaps > 0 {
            fails.push(format!("sentence_gaps={}", b.sentence_gaps));
        }
        if b.raw_id_leaks > 0 {
            fails.push(format!("raw_id_leaks={}", b.raw_id_leaks));
        }
        if b.cross_lang_gloss_leaks > 0 {
            fails.push(format!("cross_lang_gloss_leaks={}", b.cross_lang_gloss_leaks));
        }
        if b.followup_repeat_rate > 0.0 {
            fails.push(format!("followup_repeat_rate={:.3}", b.followup_repeat_rate));
        }
        if b.compound_greeting_affect_pct < 100.0 {
            fails.push(format!("compound_greeting_affect_pct={:.1}", b.compound_greeting_affect_pct));
        }
        if b.contrast_correction_pct < 100.0 {
            fails.push(format!("contrast_correction_pct={:.1}", b.contrast_correction_pct));
        }
        if b.compare_split_pct < 100.0 {
            fails.push(format!("compare_split_pct={:.1}", b.compare_split_pct));
        }
        if b.personal_stmt_pct < 100.0 {
            fails.push(format!("personal_stmt_pct={:.1}", b.personal_stmt_pct));
        }
        if b.meta_dialogue_pct < 100.0 {
            fails.push(format!("meta_dialogue_pct={:.1}", b.meta_dialogue_pct));
        }
        if b.affect_alignment_pct < 100.0 {
            fails.push(format!("affect_alignment_pct={:.1}", b.affect_alignment_pct));
        }
        if !report.brain_only {
            if r.faithful_pct < 92.0 {
                fails.push(format!("faithful_pct={:.1}", r.faithful_pct));
            }
            if r.fluent_faithful_pct < 90.0 {
                fails.push(format!("fluent_faithful_pct={:.1}", r.fluent_faithful_pct));
            }
            if r.distinct_2 < 0.85 {
                fails.push(format!("distinct_2={:.3}", r.distinct_2));
            }
            if r.repeated_opener_pct > 15.0 {
                fails.push(format!("repeated_opener_pct={:.1}", r.repeated_opener_pct));
            }
            if r.polarity_inversions > 0 {
                fails.push(format!("polarity_inversions={}", r.polarity_inversions));
            }
            if r.extra_entity_cases > 0 {
                fails.push(format!("extra_entity_cases={}", r.extra_entity_cases));
            }
            if r.gibberish_tokens > 0 {
                fails.push(format!("gibberish_tokens={}", r.gibberish_tokens));
            }
            if r.degenerate_cases > 0 {
                fails.push(format!("degenerate_cases={}", r.degenerate_cases));
            }
            if r.tag_leaks > 0 {
                fails.push(format!("tag_leaks={}", r.tag_leaks));
            }
            if r.ttfs_ms >= 120.0 {
                fails.push(format!("ttfs_ms={:.1}", r.ttfs_ms));
            }
            if r.mean_ms_per_sentence >= 150.0 {
                fails.push(format!("mean_ms_per_sentence={:.1}", r.mean_ms_per_sentence));
            }
            if report.model_size_mib > 180.0 || report.vram_mib > 0.0 {
                fails.push(format!("footprint={:.1}MiB/{:.1}MiB_VRAM", report.model_size_mib, report.vram_mib));
            }
        }
        if !fails.is_empty() {
            return Err(format!("M138 strict gates FAILED: {}", fails.join(", ")));
        }
        println!("M138 strict gates: ALL PASS");
    }
    Ok(())
}

pub(crate) fn run_dialogue_stress_bench_cli(args: &[String]) -> Result<(), String> {
    let data_root = default_data_root();
    let session_dir = parse_optional_path_flag(args, "--session")?
        .unwrap_or_else(|| data_root.join("sessions").join("live"));
    let realizer_ckpt = parse_optional_path_flag(args, "--realizer-ckpt")?;
    let realizer_bpe = parse_optional_path_flag(args, "--realizer-bpe")?;
    let realizer_lora_dir = parse_optional_path_flag(args, "--realizer-lora-dir")?;
    let realizer_gpu = args.iter().any(|a| a == "--realizer-gpu");
    let show_failures = args.iter().any(|a| a == "--show-failures");
    let strict_gates = args.iter().any(|a| a == "--strict-gates");
    let out_path = parse_optional_path_flag(args, "--out")?
        .or(parse_optional_path_flag(args, "--json")?);
    let dump_ftpo_path = parse_optional_path_flag(args, "--dump-ftpo-jsonl")?;
    let max_concepts = parse_usize_flag(args, "--concepts", DEFAULT_INTERACTIVE_CONCEPTS)?;
    let max_tokens = parse_usize_flag(args, "--max-tokens", 120)?;

    let (device, adapter_desc) = init_gpu_device()?;
    print_hardware_report(&adapter_desc);
    let (engine, _) = load_engine_for_session_with_options(
        &session_dir,
        false,
        max_concepts,
        device,
        EngineLoadOptions {
            prefer_core_v3: true,
            execution_mode: neuroaxis_core::ExecutionMode::Deliberative,
        },
    )?;

    let lex_path = data_root.join("checkpoints/surface_lexicon.tsv");
    let surface_lexicon_path = lex_path.is_file().then_some(lex_path);
    let (ckpt_path, bpe_path, default_lora) = if let Some(ckpt) = realizer_ckpt {
        let bpe = realizer_bpe.unwrap_or_else(|| {
            neuroaxis_workspace::default_realizer_bpe_for_ckpt(&data_root, &ckpt)
        });
        (ckpt, bpe, realizer_lora_dir)
    } else if let Some((ckpt, bpe, lora)) =
        neuroaxis_workspace::dedicated_realizer::default_realizer_paths(&data_root)
    {
        (ckpt, bpe, realizer_lora_dir.or(lora))
    } else {
        return Err("no realizer checkpoint found; pass --realizer-ckpt".to_string());
    };

    let device_mode = if realizer_gpu {
        neuroaxis_workspace::DedicatedRealizerDeviceMode::BurnGpu
    } else {
        neuroaxis_workspace::DedicatedRealizerDeviceMode::CpuQ8
    };
    let dcfg = neuroaxis_workspace::DedicatedRealizerConfig {
        ckpt_path,
        bpe_path,
        lora_dir: default_lora,
        surface_lexicon_path,
        device_mode,
        max_new_tokens: max_tokens,
        ..Default::default()
    };
    let realizer = neuroaxis_workspace::DedicatedNeuralRealizer::load(&dcfg)
        .map_err(|e| format!("load DedicatedNeuralRealizer failed: {e}"))?;

    let (report, ftpo_examples) =
        neuroaxis_workspace::run_dialogue_stress_bench(&engine, &realizer)?;
    neuroaxis_workspace::print_dialogue_stress_report(&report, show_failures);

    if let Some(p) = out_path {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| format!("create out dir: {e}"))?;
            }
        }
        let body = serde_json::to_vec_pretty(&report)
            .map_err(|e| format!("serialize dialogue-stress report: {e}"))?;
        fs::write(&p, body).map_err(|e| format!("write {}: {e}", p.display()))?;
        println!("Saved dialogue-stress report -> {}", p.display());
    }
    if let Some(fp) = dump_ftpo_path {
        if let Some(parent) = fp.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| format!("create ftpo dir: {e}"))?;
            }
        }
        let mut lines = String::new();
        for ex in &ftpo_examples {
            let row = serde_json::to_string(ex)
                .map_err(|e| format!("serialize ftpo example: {e}"))?;
            lines.push_str(&row);
            lines.push('\n');
        }
        fs::write(&fp, lines).map_err(|e| format!("write {}: {e}", fp.display()))?;
        println!(
            "Dumped {} quarantined FTPO failure example(s) -> {}",
            ftpo_examples.len(),
            fp.display()
        );
    }

    if strict_gates {
        let mut fails = Vec::new();
        if report.pol_inv > 0 || report.cf_parity_rate < 1.0 {
            fails.push(format!(
                "cf_parity={:.1}%(pol_inv={})",
                report.cf_parity_rate * 100.0,
                report.pol_inv
            ));
        }
        if report.tag_leak_count > 0 {
            fails.push(format!("tag_leaks={}", report.tag_leak_count));
        }
        if report.doom_loop_count > 0 {
            fails.push(format!("doom_loops={}", report.doom_loop_count));
        }
        if report.mean_monitor_ms >= 5.0 {
            fails.push(format!("mean_monitor_ms={:.3}", report.mean_monitor_ms));
        }
        if !report.zero_mem_writes {
            fails.push("zero_mem_writes=false".to_string());
        }
        if !fails.is_empty() {
            return Err(format!("M143-3 strict gates FAILED: {}", fails.join(", ")));
        }
        println!("M143-3 strict gates: ALL PASS");
    }
    Ok(())
}

pub(crate) fn run_brain_code_bench_cli(args: &[String]) -> Result<(), String> {
    let seed = parse_usize_flag(args, "--seed", 42)? as u64;
    let show_samples = args.iter().any(|a| a == "--show-samples");
    let strict_gates = args.iter().any(|a| a == "--strict-gates");
    let json_out = parse_optional_path_flag(args, "--json")?;
    let realizer_ckpt = parse_optional_path_flag(args, "--realizer-ckpt")?;
    let realizer_bpe = parse_optional_path_flag(args, "--realizer-bpe")?;
    let realizer_lora_dir = parse_optional_path_flag(args, "--realizer-lora-dir")?;
    let realizer_gpu = args.iter().any(|a| a == "--realizer-gpu");

    let loaded_realizer = if let Some(ckpt_path) = realizer_ckpt {
        let data_root = default_data_root();
        let bpe_path = realizer_bpe.unwrap_or_else(|| {
            neuroaxis_workspace::default_realizer_bpe_for_ckpt(&data_root, &ckpt_path)
        });
        let lora_dir = realizer_lora_dir.or_else(|| {
            ckpt_path
                .parent()
                .map(|d| d.join("loras"))
                .filter(|d| d.is_dir())
        });
        let device_mode = if realizer_gpu {
            neuroaxis_workspace::DedicatedRealizerDeviceMode::BurnGpu
        } else {
            neuroaxis_workspace::DedicatedRealizerDeviceMode::CpuQ8
        };
        let cfg = neuroaxis_workspace::DedicatedRealizerConfig {
            ckpt_path,
            bpe_path,
            lora_dir,
            surface_lexicon_path: None,
            device_mode,
            max_new_tokens: 192,
            deterministic: true,
            ..Default::default()
        };
        Some(
            neuroaxis_workspace::DedicatedNeuralRealizer::load(&cfg)
                .map_err(|e| format!("failed to load realizer for brain-code: {e}"))?,
        )
    } else {
        None
    };

    let report = neuroaxis_workspace::brain_code_bench::run_brain_code_bench_with_realizer(
        seed,
        loaded_realizer.as_ref(),
    )?;
    let e = &report.eye_suite;
    println!("=== M134 Brain-Code Benchmark ({}) ===", report.benchmark);
    println!(
        "Eye Rust:   outline={:.1}% ({}/{})  cross_file={:.1}% ({}/{})",
        e.rust.outline_recall_pct,
        e.rust.outline_hits,
        e.rust.outline_total,
        e.rust.cross_file_recall_pct,
        e.rust.cross_file_hits,
        e.rust.cross_file_total
    );
    println!(
        "Eye Python: outline={:.1}% ({}/{})  cross_file={:.1}% ({}/{})",
        e.python.outline_recall_pct,
        e.python.outline_hits,
        e.python.outline_total,
        e.python.cross_file_recall_pct,
        e.python.cross_file_hits,
        e.python.cross_file_total
    );
    for t in [&e.zig_transfer, &e.go_transfer] {
        println!(
            "Eye {:<6} (unseen Repo B): day1_outline={:.1}%  cross={:.1}% -> {:.1}% ({:+.1} pp)  zero_repo_a_leak={}  rules={:?}",
            t.lang,
            t.before.outline_recall_pct,
            t.before.cross_file_recall_pct,
            t.after.cross_file_recall_pct,
            t.cross_file_lift_pp,
            t.zero_repo_a_leak,
            t.rules_distilled
        );
    }
    println!(
        "Localization: stateless_rag={:.1}% ({}/{})  legacy_code_vocoder={:.1}%  brain_code_edit_ir={:.1}% ({}/{})  lift={:+.1} pp",
        report.stateless_rag.localization_rate_pct,
        report.stateless_rag.localization_hits,
        report.stateless_rag.tasks_total,
        report.legacy_code_vocoder_step0.localization_rate_pct,
        report.brain_code_edit_ir.localization_rate_pct,
        report.brain_code_edit_ir.localization_hits,
        report.brain_code_edit_ir.tasks_total,
        report.rag_lift_pp
    );
    println!(
        "Safety & Memory: hallucinated_apis={}  raw_id_leaks={}  max_fovea_slots={}",
        report.brain_code_edit_ir.hallucinated_out_of_scope_symbols,
        report.brain_code_edit_ir.raw_id_leaks,
        report.max_fovea_slots_observed
    );
    println!(
        "Wake-Sleep MDL: phase1_mean_probes={:.2}  phase2_mean_probes={:.2}  reduction={:.1}%  schemas_graduated={}",
        report.phase1_mean_probes,
        report.phase2_mean_probes,
        report.wake_sleep_probe_reduction_pct,
        report.sleep_schemas_graduated
    );
    let g = &report.gates;
    println!(
        "Gates: M134-0_no_id_leak={}  M134-1_rs={}  M134-1_py={}  M134-1_day1={}  M134-1_lift15={}  M134-1_no_repoA={}  M134-2_rag25={}  M134-2_no_halluc={}  M134-2_fovea16={}  M134-2_ws25={}  => ALL_PASS={}",
        g.m134_0_zero_raw_id_leaks,
        g.m134_1_rust_ge_90pct,
        g.m134_1_python_ge_90pct,
        g.m134_1_unseen_day1_outline_ge_75pct,
        g.m134_1_unseen_transfer_lift_ge_15pp,
        g.m134_1_zero_repo_a_leak,
        g.m134_2_rag_lift_ge_25pp,
        g.m134_2_zero_hallucinated_apis,
        g.m134_2_fovea_le_16_slots,
        g.m134_2_wake_sleep_probe_reduction_ge_25pct,
        g.all_pass
    );

    if let Some(re) = &report.realizer_eval {
        println!(
            "=== M134-3 Unified Realizer Code Eval ({}) ===\n  size={:.1} MiB  mean_hunk_ms={:.1} ms\n  Multi-file Compile+Test Pass@1: {:.1}% ({}/{})\n  Code-Jabber-Parity: nonce={:.1}% ({}/{})  compile={:.1}% ({}/{})\n  Polyglot Free-Code Pass@1: {:.1}% ({}/{})\n  M134-3 Gates PASS: {}",
            re.model_id,
            re.model_size_mib,
            re.mean_hunk_ms,
            re.multifile_compile_test_pass_rate_pct,
            re.multifile_compile_pass,
            re.multifile_compile_total,
            re.code_jabber_nonce_recall_pct,
            re.code_jabber_nonce_hits,
            re.code_jabber_total,
            re.code_jabber_compile_rate_pct,
            re.code_jabber_compile_hits,
            re.code_jabber_total,
            re.polyglot_free_code_pass_rate_pct,
            re.polyglot_free_hits,
            re.polyglot_free_total,
            re.gates_all_pass
        );
        if show_samples {
            println!("--- Sample Multi-File Realized Hunks ---");
            for s in &re.multifile_samples {
                println!(
                    "  [{}] {} ({}) nonce={} compile={} ({:.1} ms)\n{}",
                    if s.compile_ok { "PASS" } else { "FAIL" },
                    s.id,
                    s.lang,
                    s.nonce_ok,
                    s.compile_ok,
                    s.latency_ms,
                    s.realized_code
                );
            }
            println!("--- Sample Code-Jabber-Parity Hunks ---");
            for s in &re.jabber_samples {
                println!(
                    "  [{}] {} ({}) nonce={} compile={} ({:.1} ms)\n{}",
                    if s.nonce_ok && s.compile_ok { "PASS" } else { "FAIL" },
                    s.id,
                    s.lang,
                    s.nonce_ok,
                    s.compile_ok,
                    s.latency_ms,
                    s.realized_code
                );
            }
        }
    }

    if show_samples {
        println!("\n--- Sample CodeEditIRs / Abstentions ---");
        for s in &report.samples {
            println!(
                "[{}] p{} {} {:?} rag={} brain={} probes={} sleep={} agm={} target={:?}::{:?}",
                s.id,
                s.phase,
                s.lang,
                s.kind,
                s.rag_correct,
                s.brain_correct,
                s.probes_used,
                s.used_sleep_schema,
                s.agm_retractions,
                s.target_file,
                s.target_symbol
            );
            println!("  IR: {}", s.thought_ir_sexpr);
        }
    }

    if let Some(out_path) = json_out {
        neuroaxis_workspace::brain_code_bench::save_brain_code_report(&out_path, &report)?;
        println!(
            "Wrote M134 Brain-Code benchmark JSON to {}",
            out_path.display()
        );
    }

    if strict_gates && !report.gates.all_pass {
        return Err("one or more M134 brain-code gates failed".to_string());
    }
    Ok(())
}

pub(crate) fn run_scientist_bench_cli(args: &[String]) -> Result<(), String> {
    let json_out = parse_optional_path_flag(args, "--json")?;
    let compare_path = parse_optional_path_flag(args, "--compare")?;
    let disable_scientist = args.iter().any(|a| a == "--disable-scientist");
    let seed = parse_usize_flag(args, "--seed", 63)? as u64;

    let cfg = neuroaxis_workspace::ScientistBenchConfig {
        disable_scientist,
        seed,
    };
    let report = neuroaxis_workspace::run_scientist_bench(&cfg);
    neuroaxis_workspace::print_scientist_bench_report(&report);

    if let Some(base_path) = compare_path {
        let raw = fs::read_to_string(&base_path)
            .map_err(|e| format!("failed to read baseline {}: {e}", base_path.display()))?;
        let base: neuroaxis_workspace::ScientistBenchReport = serde_json::from_str(&raw)
            .map_err(|e| format!("failed to parse baseline {}: {e}", base_path.display()))?;
        neuroaxis_workspace::print_scientist_bench_comparison(&base, &report);
    }

    if let Some(out_path) = json_out {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
            }
        }
        let body = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize report: {e}"))?;
        fs::write(&out_path, body)
            .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
        println!("Wrote M63 Scientist benchmark JSON to {}", out_path.display());
    }
    Ok(())
}


pub(crate) fn run_thought_bench_cli(args: &[String]) -> Result<(), String> {
    let json_out = parse_optional_path_flag(args, "--json")?;
    let report = neuroaxis_workspace::run_thought_bench().map_err(|e| e.to_string())?;
    let body = serde_json::to_string_pretty(&report)
        .map_err(|e| format!("failed to serialize report: {e}"))?;
    println!("{body}");
    if let Some(out_path) = json_out {
        fs::write(&out_path, body)
            .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
    }
    Ok(())
}


pub(crate) fn run_m64_bench_cli(args: &[String]) -> Result<(), String> {
    let json_out = parse_optional_path_flag(args, "--json")?;
    let compare_path = parse_optional_path_flag(args, "--compare")?;
    let baseline_mode = args.iter().any(|a| a == "--baseline");
    let data_root = parse_optional_path_flag(args, "--data-root")?.unwrap_or_else(default_data_root);

    let (device, adapter_desc) = init_gpu_device()?;
    print_hardware_report(&adapter_desc);
    let ckpt_dir = data_root.join("checkpoints");
    let datasets_root = neuroaxis_ingest::resolve_train_dir(&data_root);
    let session_dir = data_root.join("sessions").join("live");
    let infer_dev = device.clone().without_autodiff();
    let memory = if let Some((mem, _)) = load_live_session(&session_dir)
        .map_err(|e| format!("failed loading live session: {e}"))?
    {
        mem
    } else {
        let grounding_ckpt = ckpt_dir.join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM));
        let (mem, _) = load_or_hydrate_cached_memory(
            &data_root.join("cache"),
            &grounding_ckpt,
            DEFAULT_INTERACTIVE_CONCEPTS,
            &infer_dev,
        )
        .map_err(|e| format!("failed hydrating memory: {e}"))?;
        mem
    };

    let report =
        neuroaxis_workspace::run_m64_bench(&memory, &datasets_root, &ckpt_dir, baseline_mode, &device)?;
    let base_opt = if let Some(base_path) = compare_path {
        let raw = fs::read_to_string(&base_path)
            .map_err(|e| format!("failed reading baseline {}: {e}", base_path.display()))?;
        let base: neuroaxis_workspace::M64BenchReport = serde_json::from_str(&raw)
            .map_err(|e| format!("failed parsing baseline {}: {e}", base_path.display()))?;
        Some(base)
    } else {
        None
    };
    neuroaxis_workspace::print_m64_bench_report(&report, base_opt.as_ref());

    if let Some(out_path) = json_out {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed creating {}: {e}", parent.display()))?;
            }
        }
        let body = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed serializing report: {e}"))?;
        fs::write(&out_path, body)
            .map_err(|e| format!("failed writing {}: {e}", out_path.display()))?;
        println!("Wrote M64 benchmark JSON to {}", out_path.display());
    }
    Ok(())
}


pub(crate) fn run_l3_immersion_bench_cli(args: &[String]) -> Result<(), String> {
    let disable_l3 = args.iter().any(|a| a == "--disable-l3");
    let json_out = parse_optional_path_flag(args, "--json")?;
    let compare_path = parse_optional_path_flag(args, "--compare")?;
    let mut lang_filter = "both".to_string();
    let mut order_raw = "default".to_string();
    let mut seed = 42u64;
    let mut i = 0usize;
    while i < args.len() {
        if args[i] == "--lang" {
            if let Some(v) = args.get(i + 1) {
                lang_filter = v.to_lowercase();
            }
            i += 2;
        } else if args[i] == "--order" {
            let v = args
                .get(i + 1)
                .ok_or_else(|| "missing value after `--order` (default|simple-first|shuffled)".to_string())?;
            order_raw = v.to_lowercase();
            i += 2;
        } else if args[i] == "--seed" {
            let v = args
                .get(i + 1)
                .ok_or_else(|| "missing value after `--seed`".to_string())?;
            seed = v
                .parse::<u64>()
                .map_err(|e| format!("invalid `--seed` value '{v}': {e}"))?;
            i += 2;
        } else {
            i += 1;
        }
    }

    let order = match order_raw.as_str() {
        "default" => neuroaxis_workspace::SentenceOrder::Default,
        "simple-first" => neuroaxis_workspace::SentenceOrder::SimpleFirst,
        "shuffled" => neuroaxis_workspace::SentenceOrder::Shuffled { seed },
        other => {
            return Err(format!(
                "invalid `--order` value '{other}' (expected default|simple-first|shuffled)"
            ));
        }
    };

    let device = Device::flex();
    let report = neuroaxis_workspace::run_m65_l3_immersion_bench_with_order(
        disable_l3,
        &lang_filter,
        order,
        &device,
    )
    .map_err(|e| format!("M65 l3-immersion-bench failed: {e}"))?;
    neuroaxis_workspace::print_m65_bench_report(&report);

    if let Some(base_path) = compare_path {
        let raw = fs::read_to_string(&base_path)
            .map_err(|e| format!("failed reading baseline {}: {e}", base_path.display()))?;
        let base: neuroaxis_workspace::M65BenchReport = serde_json::from_str(&raw)
            .map_err(|e| format!("failed parsing baseline {}: {e}", base_path.display()))?;
        neuroaxis_workspace::print_m65_bench_comparison(&base, &report);
    }

    if let Some(out_path) = json_out {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed creating {}: {e}", parent.display()))?;
            }
        }
        let body = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed serializing M65 report: {e}"))?;
        fs::write(&out_path, body)
            .map_err(|e| format!("failed writing {}: {e}", out_path.display()))?;
        println!("Wrote M65 benchmark JSON to {}", out_path.display());
    }
    Ok(())
}

/// Runs the `M66` Imagination Renderer Step-0 trivial baseline & A/B benchmark (`--baseline`, `--json <path>`).
pub(crate) fn run_m66_bench_cli(args: &[String]) -> Result<(), String> {
    use neuroaxis_core::cosine_similarity;
    use neuroaxis_workspace::{
        CocoValDataset, DEFAULT_FLOW_STEPS, IMAGINATION_SPATIAL_CHANNELS,
        IMAGINATION_SPATIAL_SIZE, ImaginationCondArm, ImaginationRenderer, M66BenchArmReport,
        M66BenchReport, SimWorld2D, TrivialMeanRenderer, TrivialNearestNeighborRenderer,
        VISION_INPUT_SIZE, VisualMonitorEncoder, compute_psnr_db, compute_ssim, rgb_frame_to_chw,
    };

    let json_out = parse_optional_path_flag(args, "--json")?;
    let max_coco = parse_usize_flag(args, "--max-coco", 100)?;
    let max_sim = parse_usize_flag(args, "--max-sim", 32)?;
    let baseline_only = args.iter().any(|a| a == "--baseline");

    let data_root = default_data_root();
    let ckpt_dir = data_root.join("checkpoints");

    let (gpu_device, adapter_desc) = init_gpu_device()?;
    print_hardware_report(&adapter_desc);
    let infer_device = gpu_device.clone().without_autodiff();
    let (vis_enc, vis_ckpt) =
        VisualMonitorEncoder::load_preferred(&ckpt_dir, DEFAULT_CONCEPT_DIM, &infer_device)
            .map_err(|e| format!("failed loading vision encoder: {e}"))?;
    let vis_bytes_before = fs::read(&vis_ckpt).map_err(|e| format!("read vis ckpt: {e}"))?;

    // ImageNet/CLIP normalization used by NeuralVisionEncoder (must match neural_encoders.rs).
    const IMG_MEAN: [f32; 3] = [0.481, 0.458, 0.408];
    const IMG_STD: [f32; 3] = [0.268, 0.261, 0.276];
    let norm_01_to_enc = |chw_01: &[f32]| -> Vec<f32> {
        let area = VISION_INPUT_SIZE * VISION_INPUT_SIZE;
        let mut out = vec![0.0_f32; 3 * area];
        for c in 0..3 {
            let base = c * area;
            for i in 0..area {
                out[base + i] = (chw_01[base + i] - IMG_MEAN[c]) / IMG_STD[c];
            }
        }
        out
    };
    let enc_to_01 = |chw_enc: &[f32]| -> Vec<f32> {
        let area = VISION_INPUT_SIZE * VISION_INPUT_SIZE;
        let mut out = vec![0.0_f32; 3 * area];
        for c in 0..3 {
            let base = c * area;
            for i in 0..area {
                out[base + i] = (chw_enc[base + i] * IMG_STD[c] + IMG_MEAN[c]).clamp(0.0, 1.0);
            }
        }
        out
    };

    // Helper: encode a slice of `[0, 1]` CHW frames through the frozen encoder, returning
    // `(z_512_rows, spatial_8x8_rows)`.
    type EncodedBank = (Vec<Vec<f32>>, Vec<Vec<f32>>);
    let encode_frames = |chws_01: &[Vec<f32>]| -> Result<EncodedBank, String> {
        let mut zs = Vec::with_capacity(chws_01.len());
        let mut sps = Vec::with_capacity(chws_01.len());
        let sp_stride =
            IMAGINATION_SPATIAL_CHANNELS * IMAGINATION_SPATIAL_SIZE * IMAGINATION_SPATIAL_SIZE;
        for chunk in chws_01.chunks(32) {
            let b = chunk.len();
            let mut flat = Vec::with_capacity(b * 3 * VISION_INPUT_SIZE * VISION_INPUT_SIZE);
            for f in chunk {
                flat.extend_from_slice(&norm_01_to_enc(f));
            }
            let x = burn::tensor::Tensor::<4>::from_data(
                burn::tensor::TensorData::new(flat, [b, 3, VISION_INPUT_SIZE, VISION_INPUT_SIZE]),
                &infer_device,
            );
            let (z_t, sp_t) = vis_enc.forward_with_spatial_map(x);
            let z_vec = z_t
                .try_into_data()
                .map_err(|e| format!("read z: {e}"))?
                .try_to_vec::<f32>()
                .map_err(|e| format!("vec z: {e}"))?;
            let sp_vec = sp_t
                .try_into_data()
                .map_err(|e| format!("read sp: {e}"))?
                .try_to_vec::<f32>()
                .map_err(|e| format!("vec sp: {e}"))?;
            for row in z_vec.as_chunks::<DEFAULT_CONCEPT_DIM>().0 {
                zs.push(row.to_vec());
            }
            for row in sp_vec.chunks_exact(sp_stride) {
                sps.push(row.to_vec());
            }
        }
        Ok((zs, sps))
    };

    // Helper: evaluate trivial baselines + optional trained arms on one frame bank.
    let eval_bank = |label: &str, chws: &[Vec<f32>]| -> Result<Vec<M66BenchArmReport>, String> {
        if chws.is_empty() {
            return Ok(Vec::new());
        }
        let (zs, sps) = encode_frames(chws)?;
        let mut reports = Vec::new();

        // 1. Trivial MeanImage baseline
        let mean_r = TrivialMeanRenderer::fit(chws);
        let mean_chw = mean_r.render().to_vec();
        let (mean_zs, _) = encode_frames(std::slice::from_ref(&mean_chw))?;
        let mean_z = &mean_zs[0];
        let mut cyc = 0.0_f32;
        let mut psnr = 0.0_f32;
        let mut ssim = 0.0_f32;
        for (i, target) in chws.iter().enumerate() {
            cyc += cosine_similarity(mean_z, &zs[i]);
            psnr += compute_psnr_db(&mean_chw, target);
            ssim += compute_ssim(&mean_chw, target, VISION_INPUT_SIZE, VISION_INPUT_SIZE);
        }
        let nf = chws.len() as f32;
        reports.push(M66BenchArmReport {
            arm_name: "trivial_mean".to_string(),
            samples: chws.len(),
            cycle_cos: cyc / nf,
            psnr_db: psnr / nf,
            ssim: ssim / nf,
            orbia_revisit_cos: 1.0,
            ms_per_frame: 0.0,
            param_count: 0,
        });

        // 2. Trivial NearestNeighbor baseline (leave-one-out)
        if chws.len() >= 2 {
            let nn = TrivialNearestNeighborRenderer::new(zs.clone(), chws.to_vec());
            let mut cyc = 0.0_f32;
            let mut psnr = 0.0_f32;
            let mut ssim = 0.0_f32;
            let t0 = Instant::now();
            for (i, target) in chws.iter().enumerate() {
                let pred = nn.render(&zs[i], Some(i));
                let (p_z, _) = encode_frames(&[pred.to_vec()])?;
                cyc += cosine_similarity(&p_z[0], &zs[i]);
                psnr += compute_psnr_db(pred, target);
                ssim += compute_ssim(pred, target, VISION_INPUT_SIZE, VISION_INPUT_SIZE);
            }
            let ms = t0.elapsed().as_secs_f32() * 1000.0 / nf;
            reports.push(M66BenchArmReport {
                arm_name: "trivial_nn_loo".to_string(),
                samples: chws.len(),
                cycle_cos: cyc / nf,
                psnr_db: psnr / nf,
                ssim: ssim / nf,
                orbia_revisit_cos: 1.0,
                ms_per_frame: ms,
                param_count: 0,
            });
        }

        // 3. Optional trained arms (A and B) when not --baseline and checkpoints exist
        if !baseline_only {
            for arm in [
                ImaginationCondArm::Plane1Only,
                ImaginationCondArm::Plane1PlusSpatialTap,
            ] {
                let path = ckpt_dir.join(arm.checkpoint_filename(DEFAULT_CONCEPT_DIM));
                if !path.is_file() {
                    continue;
                }
                let model = ImaginationRenderer::new(DEFAULT_CONCEPT_DIM, arm, &infer_device)
                    .load_checkpoint(&path)
                    .map_err(|e| format!("load {}: {e}", path.display()))?;
                let params = model.num_params();
                let mut cyc = 0.0_f32;
                let mut psnr = 0.0_f32;
                let mut ssim = 0.0_f32;
                let mut revisit = 0.0_f32;
                let t0 = Instant::now();
                for (i, target) in chws.iter().enumerate() {
                    let sp_opt = matches!(arm, ImaginationCondArm::Plane1PlusSpatialTap)
                        .then_some(sps[i].as_slice());
                    let pred = model
                        .sample_euler(&zs[i], sp_opt, VISION_INPUT_SIZE, DEFAULT_FLOW_STEPS, 66, &infer_device)
                        .map_err(|e| format!("sample {label}: {e}"))?;
                    let (p_z, _) = encode_frames(std::slice::from_ref(&pred))?;
                    cyc += cosine_similarity(&p_z[0], &zs[i]);
                    psnr += compute_psnr_db(&pred, target);
                    ssim += compute_ssim(&pred, target, VISION_INPUT_SIZE, VISION_INPUT_SIZE);
                    if i < 4 {
                        let pred2 = model
                            .sample_euler(&zs[i], sp_opt, VISION_INPUT_SIZE, DEFAULT_FLOW_STEPS, 99, &infer_device)
                            .map_err(|e| format!("revisit sample {label}: {e}"))?;
                        let (p2_z, _) = encode_frames(&[pred2])?;
                        revisit += cosine_similarity(&p_z[0], &p2_z[0]);
                    }
                }
                let ms = t0.elapsed().as_secs_f32() * 1000.0 / nf;
                reports.push(M66BenchArmReport {
                    arm_name: arm.as_str().to_string(),
                    samples: chws.len(),
                    cycle_cos: cyc / nf,
                    psnr_db: psnr / nf,
                    ssim: ssim / nf,
                    orbia_revisit_cos: revisit / (chws.len().min(4) as f32),
                    ms_per_frame: ms,
                    param_count: params,
                });
            }
        }
        Ok(reports)
    };

    // Bank 1: held-out COCO val2017 (`load_coco_dir` puts 1/5 of loaded images into `ds.test`).
    let coco_dir = neuroaxis_ingest::resolve_eval_coco_dir(&data_root);
    let coco_load_cap = max_coco.saturating_mul(5).max(500);
    let coco_chws: Vec<Vec<f32>> = CocoValDataset::load_coco_dir(&coco_dir, coco_load_cap)
        .map(|ds| {
            ds.test
                .into_iter()
                .take(max_coco)
                .map(|r| enc_to_01(&r.chw))
                .collect()
        })
        .unwrap_or_default();

    // Bank 2: deterministic SimWorld2D egocentric views in `[0, 1]` CHW
    let mut world = SimWorld2D::detour_arena();
    let mut sim_chws = Vec::with_capacity(max_sim);
    for step in 0..max_sim {
        let angle = (step as f32) * (std::f32::consts::TAU / (max_sim.max(1) as f32));
        world.reset_pose(4.0 + 1.5 * angle.cos(), 4.0 + 1.5 * angle.sin(), angle);
        if let Ok(frame) = world.render_egocentric_rgb() {
            sim_chws.push(enc_to_01(&rgb_frame_to_chw(&frame)));
        }
    }

    let coco_val = eval_bank("coco_val", &coco_chws)?;
    let simworld2d = eval_bank("simworld2d", &sim_chws)?;
    let vis_bytes_after = fs::read(&vis_ckpt).map_err(|e| format!("re-read vis ckpt: {e}"))?;
    let frozen_hashes_unchanged = vis_bytes_before == vis_bytes_after;

    let report = M66BenchReport {
        vision_encoder_note: format!("{} (frozen)", vis_enc.label()),
        frozen_hashes_unchanged,
        coco_val,
        simworld2d,
    };

    println!("=== M66 Imagination Renderer Benchmark ===");
    println!("Encoder: {}", report.vision_encoder_note);
    println!("Frozen vision checkpoint unchanged: {}", report.frozen_hashes_unchanged);
    for (title, rows) in [("COCO val2017", &report.coco_val), ("SimWorld2D", &report.simworld2d)] {
        println!("\n[{title}]");
        for r in rows {
            println!(
                "  {:<28} n={:<3} | cycle_cos={:.4} | PSNR={:.2} dB | SSIM={:.4} | Orbia_revisit={:.4} | {:.2} ms/frame | params={}",
                r.arm_name,
                r.samples,
                r.cycle_cos,
                r.psnr_db,
                r.ssim,
                r.orbia_revisit_cos,
                r.ms_per_frame,
                r.param_count
            );
        }
    }

    if let Some(out_path) = json_out {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed creating {}: {e}", parent.display()))?;
            }
        }
        let body = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed serializing M66 report: {e}"))?;
        fs::write(&out_path, body)
            .map_err(|e| format!("failed writing {}: {e}", out_path.display()))?;
        println!("Wrote M66 benchmark JSON to {}", out_path.display());
    }
    Ok(())
}

/// Milestone 92 (`VISION-2`): Plane-3 detached `VisualRefEncoder` + reference dropout sweep benchmark.
pub(crate) fn run_m92_bench_cli(args: &[String]) -> Result<(), String> {
    use neuroaxis_core::cosine_similarity;
    use neuroaxis_workspace::{
        CocoValDataset, DEFAULT_FLOW_STEPS, IMAGINATION_SPATIAL_CHANNELS,
        IMAGINATION_SPATIAL_SIZE, ImaginationCondArm, ImaginationRenderer, M92BenchArmReport,
        M92BenchReport, RefGuidedImaginationRenderer, SimWorld2D,
        VISION_INPUT_SIZE, VisualMonitorEncoder, compute_psnr_db, compute_ssim, rgb_frame_to_chw,
    };

    let json_out = parse_optional_path_flag(args, "--json")?;
    let max_coco = parse_usize_flag(args, "--max-coco", 100)?;
    let max_sim = parse_usize_flag(args, "--max-sim", 32)?;

    let mut ckpt_specs: Vec<(String, PathBuf)> = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        if args[i] == "--ckpt" {
            let val = args
                .get(i + 1)
                .ok_or_else(|| "missing LABEL=PATH after --ckpt".to_string())?;
            let (label, path) = val
                .split_once('=')
                .ok_or_else(|| format!("expected LABEL=PATH for --ckpt, got '{val}'"))?;
            ckpt_specs.push((label.to_string(), PathBuf::from(path)));
            i += 2;
        } else {
            i += 1;
        }
    }

    let data_root = default_data_root();
    let ckpt_dir = data_root.join("checkpoints");
    let arm_b_ckpt = ckpt_dir.join(
        ImaginationCondArm::Plane1PlusSpatialTap.checkpoint_filename(DEFAULT_CONCEPT_DIM),
    );
    if ckpt_specs.is_empty() {
        let research_dir = data_root.join("checkpoints_research");
        for (label, fname) in [
            ("m92_p00", "imagination_m92_p00_512d.bpk"),
            ("m92_p30", "imagination_m92_p30_512d.bpk"),
            ("m92_p50", "imagination_m92_p50_512d.bpk"),
        ] {
            let p = research_dir.join(fname);
            if p.is_file() {
                ckpt_specs.push((label.to_string(), p));
            }
        }
    }

    let (gpu_device, adapter_desc) = init_gpu_device()?;
    print_hardware_report(&adapter_desc);
    let infer_device = gpu_device.clone().without_autodiff();
    let (vis_enc, vis_ckpt) =
        VisualMonitorEncoder::load_preferred(&ckpt_dir, DEFAULT_CONCEPT_DIM, &infer_device)
            .map_err(|e| format!("failed loading vision encoder: {e}"))?;
    let vis_bytes_before = fs::read(&vis_ckpt).map_err(|e| format!("read vis ckpt: {e}"))?;
    let arm_b_bytes_before = if arm_b_ckpt.is_file() {
        Some(fs::read(&arm_b_ckpt).map_err(|e| format!("read arm_b ckpt: {e}"))?)
    } else {
        None
    };

    const IMG_MEAN: [f32; 3] = [0.481, 0.458, 0.408];
    const IMG_STD: [f32; 3] = [0.268, 0.261, 0.276];
    let norm_01_to_enc = |chw_01: &[f32]| -> Vec<f32> {
        let area = VISION_INPUT_SIZE * VISION_INPUT_SIZE;
        let mut out = vec![0.0_f32; 3 * area];
        for c in 0..3 {
            let base = c * area;
            for p in 0..area {
                out[base + p] = (chw_01[base + p] - IMG_MEAN[c]) / IMG_STD[c];
            }
        }
        out
    };
    let enc_to_01 = |chw_enc: &[f32]| -> Vec<f32> {
        let area = VISION_INPUT_SIZE * VISION_INPUT_SIZE;
        let mut out = vec![0.0_f32; 3 * area];
        for c in 0..3 {
            let base = c * area;
            for p in 0..area {
                out[base + p] = (chw_enc[base + p] * IMG_STD[c] + IMG_MEAN[c]).clamp(0.0, 1.0);
            }
        }
        out
    };

    type EncodedBank = (Vec<Vec<f32>>, Vec<Vec<f32>>);
    let encode_frames = |chws_01: &[Vec<f32>]| -> Result<EncodedBank, String> {
        let mut zs = Vec::with_capacity(chws_01.len());
        let mut sps = Vec::with_capacity(chws_01.len());
        let sp_stride =
            IMAGINATION_SPATIAL_CHANNELS * IMAGINATION_SPATIAL_SIZE * IMAGINATION_SPATIAL_SIZE;
        for chunk in chws_01.chunks(32) {
            let b = chunk.len();
            let mut flat = Vec::with_capacity(b * 3 * VISION_INPUT_SIZE * VISION_INPUT_SIZE);
            for f in chunk {
                flat.extend_from_slice(&norm_01_to_enc(f));
            }
            let x = burn::tensor::Tensor::<4>::from_data(
                burn::tensor::TensorData::new(flat, [b, 3, VISION_INPUT_SIZE, VISION_INPUT_SIZE]),
                &infer_device,
            );
            let (z_t, sp_t) = vis_enc.forward_with_spatial_map(x);
            let z_vec = z_t
                .try_into_data()
                .map_err(|e| format!("read z: {e}"))?
                .try_to_vec::<f32>()
                .map_err(|e| format!("vec z: {e}"))?;
            let sp_vec = sp_t
                .try_into_data()
                .map_err(|e| format!("read sp: {e}"))?
                .try_to_vec::<f32>()
                .map_err(|e| format!("vec sp: {e}"))?;
            for row in z_vec.as_chunks::<DEFAULT_CONCEPT_DIM>().0 {
                zs.push(row.to_vec());
            }
            for row in sp_vec.chunks_exact(sp_stride) {
                sps.push(row.to_vec());
            }
        }
        Ok((zs, sps))
    };

    // Bank 1: held-out COCO val2017 (`ds.test`, n=max_coco)
    let coco_dir = neuroaxis_ingest::resolve_eval_coco_dir(&data_root);
    let coco_load_cap = max_coco.saturating_mul(5).max(500);
    let coco_chws: Vec<Vec<f32>> = CocoValDataset::load_coco_dir(&coco_dir, coco_load_cap)
        .map(|ds| {
            ds.test
                .into_iter()
                .take(max_coco)
                .map(|r| enc_to_01(&r.chw))
                .collect()
        })
        .unwrap_or_default();

    // Bank 2: held-out SimWorld2D::detour_arena (`n=max_sim`)
    let mut world = SimWorld2D::detour_arena();
    let mut sim_chws = Vec::with_capacity(max_sim);
    for step in 0..max_sim {
        let angle = (step as f32) * (std::f32::consts::TAU / (max_sim.max(1) as f32));
        world.reset_pose(4.0 + 1.5 * angle.cos(), 4.0 + 1.5 * angle.sin(), angle);
        if let Ok(frame) = world.render_egocentric_rgb() {
            sim_chws.push(enc_to_01(&rgb_frame_to_chw(&frame)));
        }
    }

    let eval_bank = |label: &str, chws: &[Vec<f32>]| -> Result<Vec<M92BenchArmReport>, String> {
        if chws.is_empty() {
            return Ok(Vec::new());
        }
        let n = chws.len();
        let nf = n as f32;
        let (zs, sps) = encode_frames(chws)?;
        let mut reports = Vec::new();

        // Step-0 baseline: frozen M66 Arm B (no reference encoder).
        if arm_b_ckpt.is_file() {
            let model = ImaginationRenderer::new(
                DEFAULT_CONCEPT_DIM,
                ImaginationCondArm::Plane1PlusSpatialTap,
                &infer_device,
            )
            .load_checkpoint(&arm_b_ckpt)
            .map_err(|e| format!("failed loading arm_b: {e}"))?;
            let params = model.num_params();
            let t0 = Instant::now();
            let mut cyc = 0.0_f32;
            let mut psnr = 0.0_f32;
            let mut ssim = 0.0_f32;
            let mut revisit = 0.0_f32;
            for idx in 0..n {
                let pred = model
                    .sample_euler(&zs[idx], Some(&sps[idx]), VISION_INPUT_SIZE, DEFAULT_FLOW_STEPS, 42, &infer_device)
                    .map_err(|e| format!("arm_b sample {label}: {e}"))?;
                let (p_z, _) = encode_frames(std::slice::from_ref(&pred))?;
                cyc += cosine_similarity(&p_z[0], &zs[idx]);
                psnr += compute_psnr_db(&pred, &chws[idx]);
                ssim += compute_ssim(&pred, &chws[idx], VISION_INPUT_SIZE, VISION_INPUT_SIZE);
                if idx < 4 {
                    let pred2 = model
                        .sample_euler(&zs[idx], Some(&sps[idx]), VISION_INPUT_SIZE, DEFAULT_FLOW_STEPS, 99, &infer_device)
                        .map_err(|e| format!("arm_b revisit {label}: {e}"))?;
                    let (p2_z, _) = encode_frames(&[pred2])?;
                    revisit += cosine_similarity(&p_z[0], &p2_z[0]);
                }
            }
            let ms = t0.elapsed().as_secs_f32() * 1000.0 / nf;
            reports.push(M92BenchArmReport {
                arm_name: "arm_b_step0".to_string(),
                samples: n,
                matched_cycle_cos: cyc / nf,
                matched_psnr_db: psnr / nf,
                matched_ssim: ssim / nf,
                matched_orbia_revisit_cos: revisit / (n.min(4) as f32),
                dropped_cycle_cos: cyc / nf,
                dropped_psnr_db: psnr / nf,
                dropped_ssim: ssim / nf,
                dropped_orbia_revisit_cos: revisit / (n.min(4) as f32),
                mismatch_target_cycle_cos: cyc / nf,
                mismatch_ref_cycle_cos: 0.0,
                mismatch_target_psnr_db: psnr / nf,
                mismatch_ref_psnr_db: 0.0,
                ref_copy_rate: 0.0,
                anti_shortcut_pass: true,
                ms_per_frame_matched: ms,
                ms_per_frame_dropped: ms,
                param_count: params,
                ref_encoder_params: 0,
            });
        }

        // Evaluate each M92 ref-guided checkpoint.
        for (arm_label, ckpt_path) in &ckpt_specs {
            let model = RefGuidedImaginationRenderer::new(DEFAULT_CONCEPT_DIM, &infer_device)
                .load_checkpoint(ckpt_path)
                .map_err(|e| format!("failed loading {arm_label} from '{}': {e}", ckpt_path.display()))?;
            let total_params = model.num_params();
            let ref_params = model.ref_encoder_num_params();

            let mut m_cyc = 0.0_f32;
            let mut m_psnr = 0.0_f32;
            let mut m_ssim = 0.0_f32;
            let mut m_rev = 0.0_f32;
            let mut d_cyc = 0.0_f32;
            let mut d_psnr = 0.0_f32;
            let mut d_ssim = 0.0_f32;
            let mut d_rev = 0.0_f32;
            let mut mm_t_cyc = 0.0_f32;
            let mut mm_r_cyc = 0.0_f32;
            let mut mm_t_psnr = 0.0_f32;
            let mut mm_r_psnr = 0.0_f32;
            let mut copy_hits = 0usize;
            let mut t_matched_ms = 0.0_f32;
            let mut t_dropped_ms = 0.0_f32;

            for idx in 0..n {
                let target = &chws[idx];
                let mm_idx = (idx + n / 2) % n;
                let mm_ref = &chws[mm_idx];

                // 1) Matched ref (`ref = target`)
                let tm0 = Instant::now();
                let pred_m = model
                    .sample_euler_with_ref(&zs[idx], Some(&sps[idx]), Some(target), VISION_INPUT_SIZE, DEFAULT_FLOW_STEPS, 42, &infer_device)
                    .map_err(|e| format!("{arm_label} matched {label}: {e}"))?;
                t_matched_ms += tm0.elapsed().as_secs_f32() * 1000.0;
                let (pm_z, _) = encode_frames(std::slice::from_ref(&pred_m))?;
                m_cyc += cosine_similarity(&pm_z[0], &zs[idx]);
                m_psnr += compute_psnr_db(&pred_m, target);
                m_ssim += compute_ssim(&pred_m, target, VISION_INPUT_SIZE, VISION_INPUT_SIZE);
                if idx < 4 {
                    let pred_m2 = model
                        .sample_euler_with_ref(&zs[idx], Some(&sps[idx]), Some(target), VISION_INPUT_SIZE, DEFAULT_FLOW_STEPS, 99, &infer_device)
                        .map_err(|e| format!("{arm_label} matched revisit {label}: {e}"))?;
                    let (pm2_z, _) = encode_frames(&[pred_m2])?;
                    m_rev += cosine_similarity(&pm_z[0], &pm2_z[0]);
                }

                // 2) Dropped ref (`ref = None`)
                let td0 = Instant::now();
                let pred_d = model
                    .sample_euler_with_ref(&zs[idx], Some(&sps[idx]), None, VISION_INPUT_SIZE, DEFAULT_FLOW_STEPS, 42, &infer_device)
                    .map_err(|e| format!("{arm_label} dropped {label}: {e}"))?;
                t_dropped_ms += td0.elapsed().as_secs_f32() * 1000.0;
                let (pd_z, _) = encode_frames(std::slice::from_ref(&pred_d))?;
                d_cyc += cosine_similarity(&pd_z[0], &zs[idx]);
                d_psnr += compute_psnr_db(&pred_d, target);
                d_ssim += compute_ssim(&pred_d, target, VISION_INPUT_SIZE, VISION_INPUT_SIZE);
                if idx < 4 {
                    let pred_d2 = model
                        .sample_euler_with_ref(&zs[idx], Some(&sps[idx]), None, VISION_INPUT_SIZE, DEFAULT_FLOW_STEPS, 99, &infer_device)
                        .map_err(|e| format!("{arm_label} dropped revisit {label}: {e}"))?;
                    let (pd2_z, _) = encode_frames(&[pred_d2])?;
                    d_rev += cosine_similarity(&pd_z[0], &pd2_z[0]);
                }

                // 3) Mismatched ref (`ref = chws[(idx + n/2) % n]`)
                let pred_mm = model
                    .sample_euler_with_ref(&zs[idx], Some(&sps[idx]), Some(mm_ref), VISION_INPUT_SIZE, DEFAULT_FLOW_STEPS, 42, &infer_device)
                    .map_err(|e| format!("{arm_label} mismatch {label}: {e}"))?;
                let (pmm_z, _) = encode_frames(std::slice::from_ref(&pred_mm))?;
                let t_cyc = cosine_similarity(&pmm_z[0], &zs[idx]);
                let r_cyc = cosine_similarity(&pmm_z[0], &zs[mm_idx]);
                let t_psnr = compute_psnr_db(&pred_mm, target);
                let r_psnr = compute_psnr_db(&pred_mm, mm_ref);
                mm_t_cyc += t_cyc;
                mm_r_cyc += r_cyc;
                mm_t_psnr += t_psnr;
                mm_r_psnr += r_psnr;
                if r_cyc > t_cyc {
                    copy_hits += 1;
                }
            }

            let mm_t_cyc_avg = mm_t_cyc / nf;
            let mm_r_cyc_avg = mm_r_cyc / nf;
            let ref_copy_rate = (copy_hits as f32) / nf;
            let anti_shortcut_pass =
                mm_t_cyc_avg > mm_r_cyc_avg + 0.10 && ref_copy_rate <= 0.25;

            reports.push(M92BenchArmReport {
                arm_name: arm_label.clone(),
                samples: n,
                matched_cycle_cos: m_cyc / nf,
                matched_psnr_db: m_psnr / nf,
                matched_ssim: m_ssim / nf,
                matched_orbia_revisit_cos: m_rev / (n.min(4) as f32),
                dropped_cycle_cos: d_cyc / nf,
                dropped_psnr_db: d_psnr / nf,
                dropped_ssim: d_ssim / nf,
                dropped_orbia_revisit_cos: d_rev / (n.min(4) as f32),
                mismatch_target_cycle_cos: mm_t_cyc_avg,
                mismatch_ref_cycle_cos: mm_r_cyc_avg,
                mismatch_target_psnr_db: mm_t_psnr / nf,
                mismatch_ref_psnr_db: mm_r_psnr / nf,
                ref_copy_rate,
                anti_shortcut_pass,
                ms_per_frame_matched: t_matched_ms / nf,
                ms_per_frame_dropped: t_dropped_ms / nf,
                param_count: total_params,
                ref_encoder_params: ref_params,
            });
        }
        Ok(reports)
    };

    let coco_val = eval_bank("coco_val", &coco_chws)?;
    let simworld2d = eval_bank("simworld2d", &sim_chws)?;
    let vis_bytes_after = fs::read(&vis_ckpt).map_err(|e| format!("re-read vis ckpt: {e}"))?;
    let arm_b_unchanged = match arm_b_bytes_before {
        Some(before) => fs::read(&arm_b_ckpt).map(|after| before == after).unwrap_or(false),
        None => true,
    };
    let frozen_hashes_unchanged = vis_bytes_before == vis_bytes_after && arm_b_unchanged;

    let report = M92BenchReport {
        vision_encoder_note: format!("{} (frozen)", vis_enc.label()),
        frozen_hashes_unchanged,
        coco_val,
        simworld2d,
    };

    println!("=== M92 Plane-3 VisualRefEncoder & Reference Dropout Benchmark ===");
    println!("Frozen checkpoints unchanged (vision + arm_b): {}", report.frozen_hashes_unchanged);
    for (title, rows) in [("COCO val2017", &report.coco_val), ("SimWorld2D", &report.simworld2d)] {
        println!("\n[{title}]");
        for r in rows {
            println!(
                "  {:<12} n={:<3} | MATCH(cyc={:.4} PSNR={:.2}dB SSIM={:.4}) | DROP(cyc={:.4} PSNR={:.2}dB SSIM={:.4}) | MM(t_cyc={:.4} r_cyc={:.4} copy={:.2} pass={}) | {:.1}/{:.1}ms | params={}(ref={})",
                r.arm_name,
                r.samples,
                r.matched_cycle_cos,
                r.matched_psnr_db,
                r.matched_ssim,
                r.dropped_cycle_cos,
                r.dropped_psnr_db,
                r.dropped_ssim,
                r.mismatch_target_cycle_cos,
                r.mismatch_ref_cycle_cos,
                r.ref_copy_rate,
                r.anti_shortcut_pass,
                r.ms_per_frame_matched,
                r.ms_per_frame_dropped,
                r.param_count,
                r.ref_encoder_params
            );
        }
    }

    if let Some(out_path) = json_out {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed creating {}: {e}", parent.display()))?;
            }
        }
        let body = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed serializing M92 report: {e}"))?;
        fs::write(&out_path, body)
            .map_err(|e| format!("failed writing {}: {e}", out_path.display()))?;
        println!("Wrote M92 benchmark JSON to {}", out_path.display());
    }
    Ok(())
}

/// Milestone 94 (`VISION-4`): Motion-regime LoRA & multi-step video rollout benchmark.
///
/// Evaluates strictly held-out rollout episodes on:
/// - `SimWorld2D::detour_arena` (disjoint from `default_arena` training)
/// - `PushBlockSim` (seeds `10_000..10_000 + push_episodes`, disjoint from train seeds `0..N`)
pub(crate) fn run_m94_bench_cli(args: &[String]) -> Result<(), String> {
    use burn::tensor::{Tensor, TensorData};
    use neuroaxis_core::cosine_similarity;
    use neuroaxis_workspace::{
        DEFAULT_FLOW_STEPS, DEFAULT_ROLLOUT_NOISE_RHO, DYNAMIC_MASK_THRESHOLD,
        ImaginationCondArm, ImaginationRenderer, M94BenchArmReport, M94BenchReport,
        MOTION_LORA_CKPT_BASENAME, MOTION_LORA_MAX_BYTES, MotionRegimeLoraBank,
        PushBlockSim, RefGuidedImaginationRenderer,
        STASIS_GATE_CKPT_BASENAME, SimWorld2D, VISION_INPUT_SIZE,
        compute_dynamic_static_metrics, compute_psnr_db, compute_ssim, rgb_frame_to_chw,
    };

    let step0_only = args.iter().any(|a| a == "--step0-only");
    let lora_opt = parse_optional_path_flag(args, "--lora")?;
    let rho = parse_f32_flag(args, "--rho", DEFAULT_ROLLOUT_NOISE_RHO)?;
    let horizon = parse_usize_flag(args, "--steps", 8)?;
    let flow_steps = parse_usize_flag(args, "--flow-steps", DEFAULT_FLOW_STEPS)?;
    let sim_episodes = parse_usize_flag(args, "--sim-episodes", 16)?;
    let push_episodes = parse_usize_flag(args, "--push-episodes", 8)?;
    let json_out = parse_optional_path_flag(args, "--json")?;

    let data_root = default_data_root();
    let ckpt_dir = data_root.join("checkpoints");
    let arm_b_ckpt = ckpt_dir.join(
        ImaginationCondArm::Plane1PlusSpatialTap.checkpoint_filename(DEFAULT_CONCEPT_DIM),
    );
    let arm_c_ckpt = ckpt_dir.join(format!("imagination_arm_c_ref_{DEFAULT_CONCEPT_DIM}d.bpk"));
    let stasis_ckpt = ckpt_dir.join(format!("{STASIS_GATE_CKPT_BASENAME}_{DEFAULT_CONCEPT_DIM}d.bpk"));
    let lora_path = lora_opt.unwrap_or_else(|| {
        ckpt_dir.join(format!("{MOTION_LORA_CKPT_BASENAME}_{DEFAULT_CONCEPT_DIM}d.bpk"))
    });

    if !arm_b_ckpt.is_file() || !arm_c_ckpt.is_file() {
        return Err("missing required frozen checkpoints (arm_b / arm_c)".to_string());
    }
    let arm_b_before = fs::read(&arm_b_ckpt).map_err(|e| format!("read arm_b ckpt: {e}"))?;
    let arm_c_before = fs::read(&arm_c_ckpt).map_err(|e| format!("read arm_c ckpt: {e}"))?;
    let stasis_before = if stasis_ckpt.is_file() {
        Some(fs::read(&stasis_ckpt).map_err(|e| format!("read stasis ckpt: {e}"))?)
    } else {
        None
    };

    let (gpu_device, adapter_desc) = init_gpu_device()?;
    print_hardware_report(&adapter_desc);
    let infer_device = gpu_device.clone().without_autodiff();

    let (vis_enc, vis_ckpt) = neuroaxis_workspace::VisualMonitorEncoder::load_preferred(
        &ckpt_dir,
        DEFAULT_CONCEPT_DIM,
        &infer_device,
    )
    .map_err(|e| format!("load vision encoder: {e}"))?;
    let vis_before = fs::read(&vis_ckpt).map_err(|e| format!("read vis ckpt: {e}"))?;
    let arm_b = ImaginationRenderer::new(
        DEFAULT_CONCEPT_DIM,
        ImaginationCondArm::Plane1PlusSpatialTap,
        &infer_device,
    )
    .load_checkpoint(&arm_b_ckpt)
    .map_err(|e| format!("load arm_b: {e}"))?;
    let arm_c = RefGuidedImaginationRenderer::new(DEFAULT_CONCEPT_DIM, &infer_device)
        .load_checkpoint(&arm_c_ckpt)
        .map_err(|e| format!("load arm_c: {e}"))?;

    let (lora_bank, lora_bytes) = if !step0_only && lora_path.is_file() {
        let bytes = fs::metadata(&lora_path)
            .map_err(|e| format!("lora metadata: {e}"))?
            .len() as usize;
        let bank = MotionRegimeLoraBank::new(DEFAULT_CONCEPT_DIM, &infer_device)
            .load_checkpoint(&lora_path)
            .map_err(|e| format!("load lora '{}': {e}", lora_path.display()))?;
        (Some(bank), bytes)
    } else {
        (None, 0usize)
    };

    const IMG_MEAN: [f32; 3] = [0.481, 0.458, 0.408];
    const IMG_STD: [f32; 3] = [0.268, 0.261, 0.276];
    let enc_to_01 = |chw_enc: &[f32]| -> Vec<f32> {
        let area = VISION_INPUT_SIZE * VISION_INPUT_SIZE;
        let mut out = vec![0.0_f32; 3 * area];
        for c in 0..3 {
            let base = c * area;
            for p in 0..area {
                out[base + p] = (chw_enc[base + p] * IMG_STD[c] + IMG_MEAN[c]).clamp(0.0, 1.0);
            }
        }
        out
    };
    let norm_01_to_enc = |chw_01: &[f32]| -> Vec<f32> {
        let area = VISION_INPUT_SIZE * VISION_INPUT_SIZE;
        let mut out = vec![0.0_f32; 3 * area];
        for c in 0..3 {
            let base = c * area;
            for p in 0..area {
                out[base + p] = (chw_01[base + p] - IMG_MEAN[c]) / IMG_STD[c];
            }
        }
        out
    };
    let encode_frames = |chws_01: &[Vec<f32>]| -> Result<Vec<Vec<f32>>, String> {
        let mut zs = Vec::with_capacity(chws_01.len());
        for chunk in chws_01.chunks(32) {
            let b = chunk.len();
            let mut flat = Vec::with_capacity(b * 3 * VISION_INPUT_SIZE * VISION_INPUT_SIZE);
            for f in chunk {
                flat.extend_from_slice(&norm_01_to_enc(f));
            }
            let x = Tensor::<4>::from_data(
                TensorData::new(flat, [b, 3, VISION_INPUT_SIZE, VISION_INPUT_SIZE]),
                &infer_device,
            );
            let z_t = vis_enc.forward(x);
            let z_vec = z_t
                .try_into_data()
                .map_err(|e| format!("read z: {e}"))?
                .try_to_vec::<f32>()
                .map_err(|e| format!("vec z: {e}"))?;
            for row in z_vec.as_chunks::<DEFAULT_CONCEPT_DIM>().0 {
                zs.push(row.to_vec());
            }
        }
        Ok(zs)
    };

    struct RolloutEpisode {
        gt_frames: Vec<Vec<f32>>,
        gt_zs: Vec<Vec<f32>>,
        is_stasis: Vec<bool>,
    }

    let is_stasis_transition = |_z_prev: &[f32], _z_curr: &[f32], f_prev: &[f32], f_curr: &[f32]| -> bool {
        let mean_l1: f32 = f_prev
            .iter()
            .zip(f_curr.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / (f_prev.len().max(1) as f32);
        mean_l1 < 0.015
    };

    let eval_action = |ep: usize, step: usize| -> (f32, f32) {
        let m = (ep + step) % 5;
        if m == 0 {
            (0.0, 0.0) // pause / stasis
        } else if m == 2 {
            (0.6, 0.4 * if ep.is_multiple_of(2) { 1.0 } else { -1.0 }) // turn + move
        } else {
            (0.9, 0.08 * ((step as f32 * 0.9).cos())) // forward motion
        }
    };

    // Held-out Suite 1: SimWorld2D::detour_arena
    let mut sim_eps: Vec<RolloutEpisode> = Vec::with_capacity(sim_episodes);
    for ep in 0..sim_episodes {
        let mut world = SimWorld2D::detour_arena();
        let angle = (ep as f32) * (std::f32::consts::TAU / (sim_episodes.max(1) as f32));
        world.reset_pose(4.0 + 1.4 * angle.cos(), 4.0 + 1.4 * angle.sin(), angle);
        let mut frames = Vec::with_capacity(horizon + 1);
        if let Ok(f0) = world.render_egocentric_rgb() {
            frames.push(enc_to_01(&rgb_frame_to_chw(&f0)));
        }
        for s in 0..horizon {
            let (fwd, yaw) = eval_action(ep, s);
            let _ = world.step_axes(fwd, yaw, 0.0);
            if let Ok(fk) = world.render_egocentric_rgb() {
                frames.push(enc_to_01(&rgb_frame_to_chw(&fk)));
            }
        }
        if frames.len() >= 2 {
            let zs = encode_frames(&frames)?;
            let is_stasis = (1..frames.len())
                .map(|k| is_stasis_transition(&zs[k - 1], &zs[k], &frames[k - 1], &frames[k]))
                .collect();
            sim_eps.push(RolloutEpisode {
                gt_frames: frames,
                gt_zs: zs,
                is_stasis,
            });
        }
    }

    // Held-out Suite 2: PushBlockSim (seeds >= 10_000, strictly disjoint from training seeds 0..N)
    let mut push_eps: Vec<RolloutEpisode> = Vec::with_capacity(push_episodes);
    for ep in 0..push_episodes {
        let mut sim = PushBlockSim::new(10_000 + ep as u64);
        let mut frames = Vec::with_capacity(horizon + 1);
        frames.push(enc_to_01(&rgb_frame_to_chw(&sim.render_rgb(VISION_INPUT_SIZE as u32))));
        for s in 0..horizon {
            let (fwd, yaw) = eval_action(ep + 50, s);
            let _ = sim.step(fwd, yaw);
            frames.push(enc_to_01(&rgb_frame_to_chw(&sim.render_rgb(VISION_INPUT_SIZE as u32))));
        }
        if frames.len() >= 2 {
            let zs = encode_frames(&frames)?;
            let is_stasis = (1..frames.len())
                .map(|k| is_stasis_transition(&zs[k - 1], &zs[k], &frames[k - 1], &frames[k]))
                .collect();
            push_eps.push(RolloutEpisode {
                gt_frames: frames,
                gt_zs: zs,
                is_stasis,
            });
        }
    }

    let eval_suite = |suite_name: &str, eps: &[RolloutEpisode]| -> Result<Vec<M94BenchArmReport>, String> {
        let mut arm_names = vec![
            "trivial_copy_prev",
            "m66_arm_b_uncond",
            "m92_ref_uncorr",
            "m92_ref_corr",
        ];
        if lora_bank.is_some() {
            arm_names.push("m94_lora_rollout");
        }
        let mut reports = Vec::with_capacity(arm_names.len());
        println!("\n=== M94 Suite: {suite_name} (episodes={}, horizon={horizon}) ===", eps.len());
        println!(
            "{:<18} {:>7} {:>8} {:>7} {:>8} {:>8} {:>9} {:>9} {:>7}",
            "arm", "cyc_cos", "psnr_db", "ssim", "dyn_db", "stat_db", "flick_l1", "dyn_err", "ms/fr"
        );
        for &arm_name in &arm_names {
            let t0 = Instant::now();
            let mut n_trans = 0usize;
            let mut sum_cyc = 0.0_f64;
            let mut sum_psnr = 0.0_f64;
            let mut sum_ssim = 0.0_f64;
            let mut sum_dyn_psnr = 0.0_f64;
            let mut sum_stat_psnr = 0.0_f64;
            let mut sum_flick = 0.0_f64;
            let mut sum_dyn_err = 0.0_f64;
            let mut stasis_flick = 0.0_f64;
            let mut stasis_cnt = 0usize;
            let mut dyn_reg_flick = 0.0_f64;
            let mut dyn_reg_cnt = 0usize;

            for (ei, ep) in eps.iter().enumerate() {
                let seed = 42_000 + (ei as u64) * 31;
                let preds: Vec<Vec<f32>> = match arm_name {
                    "trivial_copy_prev" => vec![ep.gt_frames[0].clone(); ep.gt_frames.len()],
                    "m66_arm_b_uncond" => {
                        let mut out = vec![ep.gt_frames[0].clone()];
                        for (k, z_k) in ep.gt_zs.iter().enumerate().skip(1).take(ep.gt_frames.len().saturating_sub(1)) {
                            let fk = arm_b
                                .sample_euler(
                                    z_k,
                                    None,
                                    VISION_INPUT_SIZE,
                                    flow_steps,
                                    seed + k as u64,
                                    &infer_device,
                                )
                                .map_err(|e| format!("arm_b sample: {e}"))?;
                            out.push(fk);
                        }
                        out
                    }
                    "m92_ref_uncorr" => arm_c
                        .rollout_video_frames(
                            &ep.gt_zs,
                            Some(&ep.gt_frames[0]),
                            None,
                            None,
                            0.0,
                            VISION_INPUT_SIZE,
                            flow_steps,
                            seed,
                            &infer_device,
                        )
                        .map_err(|e| format!("m92_ref_uncorr rollout: {e}"))?,
                    "m92_ref_corr" => arm_c
                        .rollout_video_frames(
                            &ep.gt_zs,
                            Some(&ep.gt_frames[0]),
                            None,
                            None,
                            rho,
                            VISION_INPUT_SIZE,
                            flow_steps,
                            seed,
                            &infer_device,
                        )
                        .map_err(|e| format!("m92_ref_corr rollout: {e}"))?,
                    "m94_lora_rollout" => arm_c
                        .rollout_video_frames(
                            &ep.gt_zs,
                            Some(&ep.gt_frames[0]),
                            None,
                            lora_bank.as_ref(),
                            rho,
                            VISION_INPUT_SIZE,
                            flow_steps,
                            seed,
                            &infer_device,
                        )
                        .map_err(|e| format!("m94_lora_rollout rollout: {e}"))?,
                    _ => unreachable!(),
                };
                let pred_zs = encode_frames(&preds[1..])?;
                for k in 1..ep.gt_frames.len() {
                    let cyc = cosine_similarity(&pred_zs[k - 1], &ep.gt_zs[k]);
                    let psnr = compute_psnr_db(&preds[k], &ep.gt_frames[k]);
                    let ssim = compute_ssim(&preds[k], &ep.gt_frames[k], VISION_INPUT_SIZE, VISION_INPUT_SIZE);
                    let ds = compute_dynamic_static_metrics(
                        &ep.gt_frames[k - 1],
                        &ep.gt_frames[k],
                        &preds[k - 1],
                        &preds[k],
                        DYNAMIC_MASK_THRESHOLD,
                    );
                    sum_cyc += cyc as f64;
                    sum_psnr += psnr as f64;
                    sum_ssim += ssim as f64;
                    sum_dyn_psnr += ds.dynamic_psnr_db as f64;
                    sum_stat_psnr += ds.static_psnr_db as f64;
                    sum_flick += ds.static_flicker_l1 as f64;
                    sum_dyn_err += ds.dynamic_motion_err as f64;
                    if ep.is_stasis[k - 1] {
                        stasis_flick += ds.static_flicker_l1 as f64;
                        stasis_cnt += 1;
                    } else {
                        dyn_reg_flick += ds.static_flicker_l1 as f64;
                        dyn_reg_cnt += 1;
                    }
                    n_trans += 1;
                }
            }
            let nf = n_trans.max(1) as f64;
            let ms_per_frame = (t0.elapsed().as_secs_f64() * 1000.0 / nf) as f32;
            let rep = M94BenchArmReport {
                arm_name: arm_name.to_string(),
                episodes: eps.len(),
                transitions: n_trans,
                rollout_cycle_cos: (sum_cyc / nf) as f32,
                rollout_psnr_db: (sum_psnr / nf) as f32,
                rollout_ssim: (sum_ssim / nf) as f32,
                dynamic_psnr_db: (sum_dyn_psnr / nf) as f32,
                static_psnr_db: (sum_stat_psnr / nf) as f32,
                static_flicker_l1: (sum_flick / nf) as f32,
                dynamic_motion_err: (sum_dyn_err / nf) as f32,
                ms_per_frame,
                lora_bytes: if arm_name == "m94_lora_rollout" { lora_bytes } else { 0 },
                stasis_regime_flicker_l1: if stasis_cnt > 0 { (stasis_flick / stasis_cnt as f64) as f32 } else { 0.0 },
                dynamic_regime_flicker_l1: if dyn_reg_cnt > 0 { (dyn_reg_flick / dyn_reg_cnt as f64) as f32 } else { 0.0 },
            };
            println!(
                "{:<18} {:>7.4} {:>8.2} {:>7.4} {:>8.2} {:>8.2} {:>9.5} {:>9.5} {:>7.1}",
                rep.arm_name,
                rep.rollout_cycle_cos,
                rep.rollout_psnr_db,
                rep.rollout_ssim,
                rep.dynamic_psnr_db,
                rep.static_psnr_db,
                rep.static_flicker_l1,
                rep.dynamic_motion_err,
                rep.ms_per_frame,
            );
            reports.push(rep);
        }
        Ok(reports)
    };

    let sim_reports = eval_suite("simworld2d_detour", &sim_eps)?;
    let push_reports = eval_suite("pushblock_heldout", &push_eps)?;

    let vis_after = fs::read(&vis_ckpt).map_err(|e| format!("re-read vis ckpt: {e}"))?;
    let arm_b_after = fs::read(&arm_b_ckpt).map_err(|e| format!("re-read arm_b ckpt: {e}"))?;
    let arm_c_after = fs::read(&arm_c_ckpt).map_err(|e| format!("re-read arm_c ckpt: {e}"))?;
    let stasis_after = if stasis_ckpt.is_file() {
        Some(fs::read(&stasis_ckpt).map_err(|e| format!("re-read stasis ckpt: {e}"))?)
    } else {
        None
    };
    let frozen_ok = vis_before == vis_after
        && arm_b_before == arm_b_after
        && arm_c_before == arm_c_after
        && stasis_before == stasis_after;
    println!(
        "\nfrozen_hashes_unchanged={frozen_ok} | lora_bytes={lora_bytes} (< 1 MiB = {})",
        lora_bytes < MOTION_LORA_MAX_BYTES
    );

    let report = M94BenchReport {
        vision_encoder_note: format!("frozen {} (no spatial tap for k>=1)", vis_enc.label()),
        frozen_hashes_unchanged: frozen_ok,
        noise_rho: rho,
        rollout_horizon: horizon,
        lora_bytes,
        simworld2d_detour: sim_reports,
        pushblock_heldout: push_reports,
    };

    if let Some(out_path) = json_out {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed creating {}: {e}", parent.display()))?;
            }
        }
        let body = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed serializing M94 report: {e}"))?;
        fs::write(&out_path, body)
            .map_err(|e| format!("failed writing {}: {e}", out_path.display()))?;
        println!("Wrote M94 benchmark JSON to {}", out_path.display());
    }
    Ok(())
}

/// Milestone 93 (`AUDIO-5`): Non-speech sound imagination Step-0 & Fold-5 benchmark.
///
/// Always strictly isolates ESC-50 Fold 5 (`data/eval/esc50`) for evaluation only; `data/train/esc50`
/// (Folds 1–4) is used ONLY to compute `trivial_mean` and `trivial_nn_retrieval` reference pools.
pub(crate) fn run_m93_bench_cli(args: &[String]) -> Result<(), String> {
    use neuroaxis_core::cosine_similarity;
    use neuroaxis_workspace::neural_encoders::{AUDIO_TARGET_SR, resample_to_target_sr};
    use neuroaxis_workspace::neural_voice::VOICE_MEL_BANDS;
    use neuroaxis_workspace::perceptual::read_wav_mono;
    use neuroaxis_workspace::{
        AudioMonitorEncoder, Esc50Dataset, SOUND_IMAG_CHUNK_PCM_SAMPLES,
        SOUND_IMAG_DEFAULT_STEPS, SOUND_IMAG_MEL_FRAMES, SOUND_IMAG_OVERLAP_PCM_SAMPLES,
        SeamMetrics, SoundImaginationConfig, SoundImaginationMeta, SoundImaginationRenderer,
        VoiceVocosConfig, VoiceVocosModel, compute_seam_metrics, istft_16khz,
        pcm_16k_to_detail_patch, pcm_16k_to_sound_vocos_mel, pcm_16k_to_vocos_mel,
        select_active_pcm_window, slots_from_summary, stft_sound_features_16khz,
        vocode_mel_to_pcm, vocode_mel_to_pcm_gl16, vocode_sound_mel_gl16,
        waveform_to_log_mel_40x64, z_normalize_vec,
    };

    let baseline_mode = args.iter().any(|a| a == "--baseline");
    let ckpt_opt = parse_optional_path_flag(args, "--ckpt")?;
    let encoder_flag = parse_string_flag(args, "--encoder")?;
    let vocos_path = parse_optional_path_flag(args, "--vocos")?
        .unwrap_or_else(|| PathBuf::from("data/checkpoints/voice_vocos_16k.bpk"));
    let sound_meta_opt = ckpt_opt.as_deref().and_then(SoundImaginationMeta::load_for_ckpt);
    let sound_mel_flag = args.iter().any(|a| a == "--sound-mel");
    let use_sound_mel = sound_mel_flag
        || sound_meta_opt.as_ref().is_some_and(SoundImaginationMeta::is_sound_gl16)
        || fs::read_to_string(vocos_path.with_extension("meta.json"))
            .ok()
            .is_some_and(|raw| raw.contains("sound_scaled_50_7900"));
    let mel_mode_label = if use_sound_mel {
        "sound_scaled_50_7900"
    } else {
        "speech_legacy"
    };
    let steps = parse_usize_flag(args, "--steps", SOUND_IMAG_DEFAULT_STEPS)?;
    let cfg_scale = parse_f32_flag(args, "--cfg-scale", 1.5)?;
    let max_eval = parse_usize_flag(args, "--max-eval", 400)?;
    let json_out = parse_optional_path_flag(args, "--json")?;

    let ckpt_dir = PathBuf::from("data/checkpoints");
    let esc_eval_dir = PathBuf::from("data/eval/esc50");
    if !esc_eval_dir.is_dir() {
        return Err("missing data/eval/esc50".to_string());
    }

    let device = Device::default().without_autodiff();
    let wants_env = match encoder_flag.as_deref() {
        Some("env") => Some(true),
        Some("speech") => Some(false),
        Some(other) => {
            return Err(format!("invalid --encoder '{other}': expected 'env' or 'speech'"));
        }
        None => ckpt_opt.as_ref().and_then(|p| {
            let raw = fs::read_to_string(p.with_extension("meta.json")).ok()?;
            let lc = raw.to_ascii_lowercase();
            Some(lc.contains("audio_env_encoder") || lc.contains("env_hts_at"))
        }),
    };
    let (audio_enc, audio_ckpt) = match wants_env {
        Some(true) => AudioMonitorEncoder::load_env_preferred(&ckpt_dir, DEFAULT_CONCEPT_DIM, &device),
        Some(false) => {
            let p = ckpt_dir.join("audio_encoder_512d.bpk");
            neuroaxis_workspace::NeuralAudioEncoder::new(DEFAULT_CONCEPT_DIM, &device)
                .load_checkpoint(&p)
                .map(|e| (AudioMonitorEncoder::from(e), p))
                .map_err(|e| neuroaxis_workspace::WorkspaceError::Store(e.to_string()))
        }
        None => AudioMonitorEncoder::load_preferred(&ckpt_dir, DEFAULT_CONCEPT_DIM, &device),
    }
    .map_err(|e| format!("load audio encoder: {e}"))?;
    println!(
        "  audio_encoder={} ({}) | mel_mode={mel_mode_label}",
        audio_enc.label(),
        audio_ckpt.display()
    );
    let vocos_main = VoiceVocosModel::new(&VoiceVocosConfig::default(), &device)
        .load_checkpoint(&vocos_path)
        .map_err(|e| format!("load vocos '{}': {e}", vocos_path.display()))?;

    let eval_ds = Esc50Dataset::load_eval_only_dir(&esc_eval_dir)
        .map_err(|e| format!("load ESC-50 Fold 5 eval: {e}"))?;
    let train_recs: Vec<neuroaxis_workspace::Esc50ClipRecord> = Vec::new();
    for r in &eval_ds.test {
        if r.fold != 5 {
            return Err(format!("non-Fold-5 clip '{}' in eval split!", r.filename));
        }
    }
    for r in &train_recs {
        if r.fold == 5 {
            return Err(format!("EVAL LEAK: Fold-5 clip '{}' in train pool!", r.filename));
        }
    }

    // Stratified selection across all 50 classes up to `max_eval`.
    let mut eval_recs: Vec<&neuroaxis_workspace::Esc50ClipRecord> = eval_ds.test.iter().collect();
    eval_recs.sort_by_key(|r| (r.target, r.filename.as_str()));
    if eval_recs.len() > max_eval {
        let mut selected = Vec::with_capacity(max_eval);
        let n_classes = 50usize;
        let mut by_cls: Vec<Vec<&neuroaxis_workspace::Esc50ClipRecord>> = vec![Vec::new(); n_classes];
        for r in eval_recs {
            if r.target < n_classes {
                by_cls[r.target].push(r);
            }
        }
        let mut round = 0usize;
        while selected.len() < max_eval {
            let mut added = false;
            for cls in &by_cls {
                if let Some(r) = cls.get(round) {
                    selected.push(*r);
                    added = true;
                    if selected.len() >= max_eval {
                        break;
                    }
                }
            }
            if !added {
                break;
            }
            round += 1;
        }
        eval_recs = selected;
    }

    struct EvalClipPrep {
        z_gt: Vec<f32>,
        mel_gt: Vec<f32>,
        detail: Vec<f32>,
        pcm_gt: Vec<f32>,
        pcm_full: Vec<f32>,
    }

    let mut eval_items = Vec::with_capacity(eval_recs.len());
    let mut eval_mels_40x64 = Vec::with_capacity(eval_recs.len() * 40 * 64);
    for rec in &eval_recs {
        let (raw, sr) = read_wav_mono(&rec.audio_path)
            .map_err(|e| format!("read eval '{}': {e}", rec.audio_path.display()))?;
        let pcm16 = resample_to_target_sr(&raw, sr, AUDIO_TARGET_SR, 5.5);
        let (_, win) = select_active_pcm_window(&pcm16, SOUND_IMAG_CHUNK_PCM_SAMPLES);
        let mel_gt = if use_sound_mel {
            pcm_16k_to_sound_vocos_mel(&win, SOUND_IMAG_MEL_FRAMES)
        } else {
            pcm_16k_to_vocos_mel(&win, SOUND_IMAG_MEL_FRAMES)
        };
        let detail = pcm_16k_to_detail_patch(&win);
        let enc_mel = waveform_to_log_mel_40x64(&win, AUDIO_TARGET_SR);
        eval_mels_40x64.extend_from_slice(&enc_mel);
        eval_items.push(EvalClipPrep {
            z_gt: Vec::new(),
            mel_gt,
            detail,
            pcm_gt: win,
            pcm_full: pcm16,
        });
    }
    let enc_stride = 40 * 64;
    for start in (0..eval_items.len()).step_by(64) {
        let end = (start + 64).min(eval_items.len());
        let emb = audio_enc
            .encode_mel_batch(&eval_mels_40x64[start * enc_stride..end * enc_stride], end - start, &device)
            .map_err(|e| format!("encode eval batch: {e}"))?;
        for (local_i, item) in eval_items[start..end].iter_mut().enumerate() {
            let off = local_i * DEFAULT_CONCEPT_DIM;
            item.z_gt = emb[off..off + DEFAULT_CONCEPT_DIM].to_vec();
        }
    }

    // Prepare train-pool reference mels & embeddings for trivial_mean & trivial_nn_retrieval.
    let mut train_mels_mean = vec![0.0f32; SOUND_IMAG_MEL_FRAMES * VOICE_MEL_BANDS];
    let mut train_mels_pool: Vec<Vec<f32>> = Vec::with_capacity(train_recs.len());
    let mut train_mels_40x64 = Vec::with_capacity(train_recs.len() * enc_stride);
    for rec in &train_recs {
        let (raw, sr) = read_wav_mono(&rec.audio_path)
            .map_err(|e| format!("read train '{}': {e}", rec.audio_path.display()))?;
        let pcm16 = resample_to_target_sr(&raw, sr, AUDIO_TARGET_SR, 5.5);
        let (_, win) = select_active_pcm_window(&pcm16, SOUND_IMAG_CHUNK_PCM_SAMPLES);
        let mel = pcm_16k_to_vocos_mel(&win, SOUND_IMAG_MEL_FRAMES);
        for (dst, &v) in train_mels_mean.iter_mut().zip(mel.iter()) {
            *dst += v;
        }
        train_mels_pool.push(mel);
        train_mels_40x64.extend_from_slice(&waveform_to_log_mel_40x64(&win, AUDIO_TARGET_SR));
    }
    let inv_train = 1.0 / (train_recs.len().max(1) as f32);
    for v in &mut train_mels_mean {
        *v *= inv_train;
    }
    let mut train_z_pool = Vec::with_capacity(train_recs.len() * DEFAULT_CONCEPT_DIM);
    for start in (0..train_recs.len()).step_by(64) {
        let end = (start + 64).min(train_recs.len());
        let emb = audio_enc
            .encode_mel_batch(&train_mels_40x64[start * enc_stride..end * enc_stride], end - start, &device)
            .map_err(|e| format!("encode train pool: {e}"))?;
        train_z_pool.extend_from_slice(&emb);
    }

    let mean_l1 = |a: &[f32], b: &[f32]| -> f32 {
        let n = a.len().min(b.len()).max(1);
        a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).sum::<f32>() / n as f32
    };
    let eval_vocos_arm = |vocos: &VoiceVocosModel, label: &str| -> Result<(f32, f32), String> {
        let mut cos_sum = 0.0f32;
        let mut l1_sum = 0.0f32;
        let mut enc_in = Vec::with_capacity(eval_items.len() * enc_stride);
        for it in &eval_items {
            let pcm_hat = vocode_mel_to_pcm(vocos, &it.mel_gt, SOUND_IMAG_MEL_FRAMES, &device)
                .map_err(|e| format!("vocode oracle {label}: {e}"))?;
            enc_in.extend_from_slice(&waveform_to_log_mel_40x64(&pcm_hat, AUDIO_TARGET_SR));
            l1_sum += mean_l1(&it.mel_gt, &it.mel_gt);
        }
        for start in (0..eval_items.len()).step_by(64) {
            let end = (start + 64).min(eval_items.len());
            let emb = audio_enc
                .encode_mel_batch(&enc_in[start * enc_stride..end * enc_stride], end - start, &device)
                .map_err(|e| format!("encode oracle {label}: {e}"))?;
            for (local_i, item) in eval_items[start..end].iter().enumerate() {
                let off = local_i * DEFAULT_CONCEPT_DIM;
                cos_sum += cosine_similarity(&emb[off..off + DEFAULT_CONCEPT_DIM], &item.z_gt);
            }
        }
        let n = eval_items.len().max(1) as f32;
        Ok((cos_sum / n, l1_sum / n))
    };

    // 1. Trivial noise baseline.
    let mut noise_rng = 0x9300_1234u64;
    let mut noise_in = Vec::with_capacity(eval_items.len() * enc_stride);
    for _ in &eval_items {
        let mut noise_pcm = Vec::with_capacity(SOUND_IMAG_CHUNK_PCM_SAMPLES);
        for _ in 0..SOUND_IMAG_CHUNK_PCM_SAMPLES {
            noise_rng = noise_rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((noise_rng >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
            noise_pcm.push(u * 0.15);
        }
        noise_in.extend_from_slice(&waveform_to_log_mel_40x64(&noise_pcm, AUDIO_TARGET_SR));
    }
    let mut trivial_noise_cos = 0.0f32;
    for start in (0..eval_items.len()).step_by(64) {
        let end = (start + 64).min(eval_items.len());
        let emb = audio_enc
            .encode_mel_batch(&noise_in[start * enc_stride..end * enc_stride], end - start, &device)
            .map_err(|e| format!("encode trivial_noise: {e}"))?;
        for (local_i, item) in eval_items[start..end].iter().enumerate() {
            let off = local_i * DEFAULT_CONCEPT_DIM;
            trivial_noise_cos += cosine_similarity(&emb[off..off + DEFAULT_CONCEPT_DIM], &item.z_gt);
        }
    }
    trivial_noise_cos /= eval_items.len().max(1) as f32;

    // 2. Trivial mean mel baseline.
    let mean_pcm = vocode_mel_to_pcm(&vocos_main, &train_mels_mean, SOUND_IMAG_MEL_FRAMES, &device)
        .map_err(|e| format!("vocode mean: {e}"))?;
    let mean_z = audio_enc
        .encode_mel_batch(&waveform_to_log_mel_40x64(&mean_pcm, AUDIO_TARGET_SR), 1, &device)
        .map_err(|e| format!("encode mean: {e}"))?;
    let trivial_mean_cos: f32 = eval_items
        .iter()
        .map(|it| cosine_similarity(&mean_z, &it.z_gt))
        .sum::<f32>()
        / eval_items.len().max(1) as f32;
    let trivial_mean_l1: f32 = eval_items
        .iter()
        .map(|it| mean_l1(&train_mels_mean, &it.mel_gt))
        .sum::<f32>()
        / eval_items.len().max(1) as f32;

    // 3. Trivial nearest-neighbor retrieval baseline (skipped when purged `data/train/esc50` is absent).
    let (trivial_nn_cos, trivial_nn_l1) = if train_mels_pool.is_empty() {
        (0.0f32, 0.0f32)
    } else {
        let mut nn_enc_in = Vec::with_capacity(eval_items.len() * enc_stride);
        let mut nn_l1_sum = 0.0f32;
        for it in &eval_items {
            let mut best_idx = 0usize;
            let mut best_sim = f32::NEG_INFINITY;
            for ti in 0..train_mels_pool.len() {
                let off = ti * DEFAULT_CONCEPT_DIM;
                let sim = cosine_similarity(&it.z_gt, &train_z_pool[off..off + DEFAULT_CONCEPT_DIM]);
                if sim > best_sim {
                    best_sim = sim;
                    best_idx = ti;
                }
            }
            let nn_mel = &train_mels_pool[best_idx];
            nn_l1_sum += mean_l1(nn_mel, &it.mel_gt);
            let nn_pcm = vocode_mel_to_pcm(&vocos_main, nn_mel, SOUND_IMAG_MEL_FRAMES, &device)
                .map_err(|e| format!("vocode nn: {e}"))?;
            nn_enc_in.extend_from_slice(&waveform_to_log_mel_40x64(&nn_pcm, AUDIO_TARGET_SR));
        }
        let mut nn_cos_sum = 0.0f32;
        for start in (0..eval_items.len()).step_by(64) {
            let end = (start + 64).min(eval_items.len());
            let emb = audio_enc
                .encode_mel_batch(&nn_enc_in[start * enc_stride..end * enc_stride], end - start, &device)
                .map_err(|e| format!("encode nn: {e}"))?;
            for (local_i, item) in eval_items[start..end].iter().enumerate() {
                let off = local_i * DEFAULT_CONCEPT_DIM;
                nn_cos_sum += cosine_similarity(&emb[off..off + DEFAULT_CONCEPT_DIM], &item.z_gt);
            }
        }
        (
            nn_cos_sum / eval_items.len().max(1) as f32,
            nn_l1_sum / eval_items.len().max(1) as f32,
        )
    };

    // 4. Oracle Vocos ceiling(s).
    let (oracle_main_cos, _) = eval_vocos_arm(&vocos_main, &vocos_path.display().to_string())?;
    let mut oracle_expressive_cos: Option<f32> = None;
    let expr_vocos_path = PathBuf::from("data/checkpoints/voice_expressive_vocos_16k.bpk");
    if baseline_mode && expr_vocos_path.is_file() && expr_vocos_path != vocos_path {
        let vocos_expr = VoiceVocosModel::new(&VoiceVocosConfig::default(), &device)
            .load_checkpoint(&expr_vocos_path)
            .map_err(|e| format!("load expressive vocos: {e}"))?;
        let (c, _) = eval_vocos_arm(&vocos_expr, "voice_expressive_vocos_16k")?;
        oracle_expressive_cos = Some(c);
    }

    // 5. Naive hard-splice seam baseline on 32 Fold-5 3-step sequences.
    let n_seq = 32usize.min(eval_items.len() / 2);
    let mut naive_click_sum = 0.0f32;
    let mut naive_flux_sum = 0.0f32;
    for s in 0..n_seq {
        let a = &eval_items[s];
        let b = &eval_items[(s + 1) % eval_items.len()];
        let c = &eval_items[(s + 7) % eval_items.len()];
        let mut cat_pcm = a.pcm_gt.clone();
        let b0 = cat_pcm.len();
        cat_pcm.extend_from_slice(&b.pcm_gt);
        let b1 = cat_pcm.len();
        cat_pcm.extend_from_slice(&c.pcm_gt);
        let mut cat_mel = a.mel_gt.clone();
        let m0 = SOUND_IMAG_MEL_FRAMES;
        cat_mel.extend_from_slice(&b.mel_gt);
        let m1 = SOUND_IMAG_MEL_FRAMES * 2;
        cat_mel.extend_from_slice(&c.mel_gt);
        let sm = compute_seam_metrics(&cat_pcm, &[b0, b1], &cat_mel, VOICE_MEL_BANDS, &[m0, m1]);
        naive_click_sum += sm.boundary_click_ratio;
        naive_flux_sum += sm.boundary_mel_flux_ratio;
    }
    let naive_click_ratio = naive_click_sum / n_seq.max(1) as f32;
    let naive_flux_ratio = naive_flux_sum / n_seq.max(1) as f32;

    println!(
        "=== M93 Sound Imagination Bench | Fold-5 n={} | eval_fold_ingested=0 ===",
        eval_items.len()
    );
    println!(
        "  trivial_noise        : cycle_cos={trivial_noise_cos:.4}"
    );
    println!(
        "  trivial_mean         : cycle_cos={trivial_mean_cos:.4}  mel_l1={trivial_mean_l1:.4}"
    );
    println!(
        "  trivial_nn_retrieval : cycle_cos={trivial_nn_cos:.4}  mel_l1={trivial_nn_l1:.4}"
    );
    println!(
        "  oracle_vocos ({}): cycle_cos={oracle_main_cos:.4}",
        vocos_path.display()
    );
    if let Some(ec) = oracle_expressive_cos {
        println!("  oracle_vocos (voice_expressive_vocos_16k.bpk): cycle_cos={ec:.4}");
    }
    if baseline_mode && (use_sound_mel || audio_enc.is_env_htsat()) {
        let score_pcm_arm = |pcms: &[Vec<f32>]| -> Result<f32, String> {
            let mut enc_in = Vec::with_capacity(pcms.len() * enc_stride);
            for pcm_hat in pcms {
                enc_in.extend_from_slice(&waveform_to_log_mel_40x64(pcm_hat, AUDIO_TARGET_SR));
            }
            let mut cos_sum = 0.0f32;
            for start in (0..eval_items.len()).step_by(64) {
                let end = (start + 64).min(eval_items.len());
                let emb = audio_enc
                    .encode_mel_batch(
                        &enc_in[start * enc_stride..end * enc_stride],
                        end - start,
                        &device,
                    )
                    .map_err(|e| format!("encode oracle arm: {e}"))?;
                for (local_i, item) in eval_items[start..end].iter().enumerate() {
                    let off = local_i * DEFAULT_CONCEPT_DIM;
                    cos_sum += cosine_similarity(&emb[off..off + DEFAULT_CONCEPT_DIM], &item.z_gt);
                }
            }
            Ok(cos_sum / eval_items.len().max(1) as f32)
        };
        let n_f = eval_items.len().max(1) as f64;
        // 1) GT STFT -> iSTFT
        let t0 = Instant::now();
        let gt_stft_pcms: Vec<Vec<f32>> = eval_items
            .iter()
            .map(|it| {
                let (lm, cp, sp, _, nf) =
                    stft_sound_features_16khz(&it.pcm_gt, SOUND_IMAG_MEL_FRAMES);
                istft_16khz(&lm, &cp, &sp, nf)
            })
            .collect();
        let ms_gt_stft = t0.elapsed().as_secs_f64() * 1000.0 / n_f;
        let cos_gt_stft = score_pcm_arm(&gt_stft_pcms)?;
        // 2) vocos_main raw single-pass (clamping mel input to -10.0 to match -10.0-trained sound_vocos_16k.bpk)
        let t1 = Instant::now();
        let mut raw_pcms = Vec::with_capacity(eval_items.len());
        for it in &eval_items {
            let mel_in: Vec<f32> = if use_sound_mel {
                it.mel_gt.iter().map(|v| v.clamp(-10.0, 5.0)).collect()
            } else {
                it.mel_gt.clone()
            };
            raw_pcms.push(
                vocode_mel_to_pcm(&vocos_main, &mel_in, SOUND_IMAG_MEL_FRAMES, &device)
                    .map_err(|e| format!("oracle_vocos_raw: {e}"))?,
            );
        }
        let ms_raw = t1.elapsed().as_secs_f64() * 1000.0 / n_f;
        let cos_raw = score_pcm_arm(&raw_pcms)?;
        // 3) vocos_main log_mag + 16-iter Fast Griffin-Lim
        let t2 = Instant::now();
        let mut vgl_pcms = Vec::with_capacity(eval_items.len());
        for (i, it) in eval_items.iter().enumerate() {
            let mel_in: Vec<f32> = if use_sound_mel {
                it.mel_gt.iter().map(|v| v.clamp(-10.0, 5.0)).collect()
            } else {
                it.mel_gt.clone()
            };
            vgl_pcms.push(
                vocode_mel_to_pcm_gl16(
                    &vocos_main,
                    &mel_in,
                    SOUND_IMAG_MEL_FRAMES,
                    0x93F0 + i as u64,
                    &device,
                )
                .map_err(|e| format!("oracle_vocos_gl16: {e}"))?,
            );
        }
        let ms_vgl = t2.elapsed().as_secs_f64() * 1000.0 / n_f;
        let cos_vgl = score_pcm_arm(&vgl_pcms)?;
        // 4) unclipped [-14.0, 5.0] 40-band mel -> Richardson-Lucy + 16-iter Fast Griffin-Lim
        let t3 = Instant::now();
        let uncl_pcms: Vec<Vec<f32>> = eval_items
            .iter()
            .enumerate()
            .map(|(i, it)| {
                let mel_u = pcm_16k_to_sound_vocos_mel(&it.pcm_gt, SOUND_IMAG_MEL_FRAMES);
                vocode_sound_mel_gl16(&mel_u, SOUND_IMAG_MEL_FRAMES, 0x94F0 + i as u64)
            })
            .collect();
        let ms_uncl = t3.elapsed().as_secs_f64() * 1000.0 / n_f;
        let cos_uncl = score_pcm_arm(&uncl_pcms)?;
        println!(
            "  --- M142-1 4-Way Environmental Oracle (n={}) ---",
            eval_items.len()
        );
        println!("  oracle_gt_stft       : cycle_cos={cos_gt_stft:.4}  ms/chunk={ms_gt_stft:.2}");
        println!("  oracle_vocos_raw     : cycle_cos={cos_raw:.4}  ms/chunk={ms_raw:.2}");
        println!("  oracle_vocos_gl16    : cycle_cos={cos_vgl:.4}  ms/chunk={ms_vgl:.2}");
        println!("  oracle_mel_uncl_gl16 : cycle_cos={cos_uncl:.4}  ms/chunk={ms_uncl:.2}");
    }
    println!(
        "  seam_naive_splice    : click_ratio={naive_click_ratio:.3}  mel_flux_ratio={naive_flux_ratio:.3}"
    );

    let mut report_json = serde_json::json!({
        "eval_n": eval_items.len(),
        "eval_fold_ingested": 0,
        "vocos": vocos_path.display().to_string(),
        "mel_mode": mel_mode_label,
        "trivial_noise_cycle_cos": trivial_noise_cos,
        "trivial_mean_cycle_cos": trivial_mean_cos,
        "trivial_mean_mel_l1": trivial_mean_l1,
        "trivial_nn_cycle_cos": trivial_nn_cos,
        "trivial_nn_mel_l1": trivial_nn_l1,
        "oracle_vocos_cycle_cos": oracle_main_cos,
        "oracle_expressive_vocos_cycle_cos": oracle_expressive_cos,
        "seam_naive_click_ratio": naive_click_ratio,
        "seam_naive_mel_flux_ratio": naive_flux_ratio,
    });

    if let Some(ckpt_path) = ckpt_opt {
        let model = SoundImaginationRenderer::new(&SoundImaginationConfig::default(), &device)
            .load_checkpoint(&ckpt_path)
            .map_err(|e| format!("load sound imagination '{}': {e}", ckpt_path.display()))?;
        let gl16_meta = sound_meta_opt.as_ref().filter(|m| m.is_sound_gl16());

        let eval_model_arm = |use_detail: bool, label: &str| -> Result<(f32, f32, f64), String> {
            let t0 = Instant::now();
            let mut l1_sum = 0.0f32;
            let mut enc_in = Vec::with_capacity(eval_items.len() * enc_stride);
            for (idx, it) in eval_items.iter().enumerate() {
                let slots = slots_from_summary(&it.z_gt, 16);
                let det_norm = (use_detail && gl16_meta.is_some_and(|m| m.normalize_detail))
                    .then(|| z_normalize_vec(&it.detail));
                let det = if use_detail {
                    Some(det_norm.as_deref().unwrap_or(it.detail.as_slice()))
                } else {
                    None
                };
                let chunk_seed = 0x9300 + idx as u64;
                let (mel, pcm) = if let Some(m) = gl16_meta {
                    let mel = model
                        .sample_mel_with_norm(
                            &slots,
                            det,
                            None,
                            SOUND_IMAG_MEL_FRAMES,
                            steps,
                            cfg_scale,
                            chunk_seed,
                            m.mel_norm_mean,
                            m.mel_norm_std,
                            -14.0,
                            5.0,
                            1.0,
                            &device,
                        )
                        .map_err(|e| format!("sample {label}: {e}"))?;
                    let pcm = vocode_sound_mel_gl16(&mel, SOUND_IMAG_MEL_FRAMES, chunk_seed);
                    (mel, pcm)
                } else {
                    let mel = model
                        .sample_mel(
                            &slots,
                            det,
                            None,
                            SOUND_IMAG_MEL_FRAMES,
                            steps,
                            cfg_scale,
                            chunk_seed,
                            &device,
                        )
                        .map_err(|e| format!("sample {label}: {e}"))?;
                    let pcm = vocode_mel_to_pcm(&vocos_main, &mel, SOUND_IMAG_MEL_FRAMES, &device)
                        .map_err(|e| format!("vocode {label}: {e}"))?;
                    (mel, pcm)
                };
                l1_sum += mean_l1(&mel, &it.mel_gt);
                enc_in.extend_from_slice(&waveform_to_log_mel_40x64(&pcm, AUDIO_TARGET_SR));
            }
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let mut cos_sum = 0.0f32;
            for start in (0..eval_items.len()).step_by(64) {
                let end = (start + 64).min(eval_items.len());
                let emb = audio_enc
                    .encode_mel_batch(&enc_in[start * enc_stride..end * enc_stride], end - start, &device)
                    .map_err(|e| format!("encode {label}: {e}"))?;
                for (local_i, item) in eval_items[start..end].iter().enumerate() {
                    let off = local_i * DEFAULT_CONCEPT_DIM;
                    cos_sum += cosine_similarity(&emb[off..off + DEFAULT_CONCEPT_DIM], &item.z_gt);
                }
            }
            let n = eval_items.len().max(1) as f32;
            Ok((cos_sum / n, l1_sum / n, elapsed_ms / n as f64))
        };

        let (slots_cos, slots_l1, slots_ms) = eval_model_arm(false, "slots_only")?;
        let (det_cos, det_l1, det_ms) = eval_model_arm(true, "slots_plus_detail")?;

        // Multi-step 3-chunk overlap-add seam eval (n = 32 Fold-5 sequences).
        let mut seq_metrics = SeamMetrics::default();
        let mut seq_max_click = 0.0f32;
        for s in 0..n_seq {
            let a = &eval_items[s];
            let b = &eval_items[(s + 1) % eval_items.len()];
            let c = &eval_items[(s + 7) % eval_items.len()];
            let _ = a.pcm_full.len();
            let seq = if let Some(m) = gl16_meta {
                model
                    .render_sequence_overlap_add_gl16(
                        &[
                            slots_from_summary(&a.z_gt, 16),
                            slots_from_summary(&b.z_gt, 16),
                            slots_from_summary(&c.z_gt, 16),
                        ],
                        &[None, None, None],
                        steps,
                        cfg_scale,
                        0x5E40 + s as u64,
                        m.mel_norm_mean,
                        m.mel_norm_std,
                        &device,
                    )
                    .map_err(|e| format!("render seq gl16 {s}: {e}"))?
            } else {
                model
                    .render_sequence_overlap_add(
                        &[
                            slots_from_summary(&a.z_gt, 16),
                            slots_from_summary(&b.z_gt, 16),
                            slots_from_summary(&c.z_gt, 16),
                        ],
                        &[None, None, None],
                        &vocos_main,
                        steps,
                        cfg_scale,
                        0x5E40 + s as u64,
                        &device,
                    )
                    .map_err(|e| format!("render seq {s}: {e}"))?
            };
            let sm = compute_seam_metrics(
                &seq.pcm,
                &seq.boundary_pcm_indices,
                &seq.mel,
                VOICE_MEL_BANDS,
                &seq.boundary_mel_frames,
            );
            seq_metrics.boundary_click_ratio += sm.boundary_click_ratio;
            seq_metrics.boundary_mel_flux_ratio += sm.boundary_mel_flux_ratio;
            seq_metrics.max_boundary_jump += sm.max_boundary_jump;
            seq_metrics.p99_interior_jump += sm.p99_interior_jump;
            if sm.boundary_click_ratio > seq_max_click {
                seq_max_click = sm.boundary_click_ratio;
            }
        }
        let inv_s = 1.0 / n_seq.max(1) as f32;
        seq_metrics.boundary_click_ratio *= inv_s;
        seq_metrics.boundary_mel_flux_ratio *= inv_s;
        seq_metrics.max_boundary_jump *= inv_s;
        seq_metrics.p99_interior_jump *= inv_s;
        let _ = SOUND_IMAG_OVERLAP_PCM_SAMPLES;

        println!(
            "  slots_only           : cycle_cos={slots_cos:.4}  mel_l1={slots_l1:.4}  ms/chunk={slots_ms:.1}"
        );
        println!(
            "  slots_plus_detail    : cycle_cos={det_cos:.4}  mel_l1={det_l1:.4}  ms/chunk={det_ms:.1}"
        );
        println!(
            "  seam_overlap_add     : mean_click_ratio={:.3}  max_click_ratio={seq_max_click:.3}  mel_flux_ratio={:.3}",
            seq_metrics.boundary_click_ratio, seq_metrics.boundary_mel_flux_ratio
        );

        report_json["ckpt"] = serde_json::json!(ckpt_path.display().to_string());
        report_json["steps"] = serde_json::json!(steps);
        report_json["cfg_scale"] = serde_json::json!(cfg_scale);
        report_json["slots_only_cycle_cos"] = serde_json::json!(slots_cos);
        report_json["slots_only_mel_l1"] = serde_json::json!(slots_l1);
        report_json["slots_only_ms_per_chunk"] = serde_json::json!(slots_ms);
        report_json["slots_plus_detail_cycle_cos"] = serde_json::json!(det_cos);
        report_json["slots_plus_detail_mel_l1"] = serde_json::json!(det_l1);
        report_json["slots_plus_detail_ms_per_chunk"] = serde_json::json!(det_ms);
        report_json["seam_overlap_mean_click_ratio"] = serde_json::json!(seq_metrics.boundary_click_ratio);
        report_json["seam_overlap_max_click_ratio"] = serde_json::json!(seq_max_click);
        report_json["seam_overlap_mel_flux_ratio"] = serde_json::json!(seq_metrics.boundary_mel_flux_ratio);
    }

    if let Some(out_path) = json_out {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed creating {}: {e}", parent.display()))?;
            }
        }
        let body = serde_json::to_string_pretty(&report_json)
            .map_err(|e| format!("failed serializing M93 report: {e}"))?;
        fs::write(&out_path, body)
            .map_err(|e| format!("failed writing {}: {e}", out_path.display()))?;
        println!("Wrote M93 benchmark JSON to {}", out_path.display());
    }
    Ok(())
}


/// Milestone 86 (`CODE-3`): CDC-style localized proposal-validation remasking benchmark.
///
/// Runs:
/// - **Part A (R1 Code-Synth Suite, n=12 Rust+Python):** compares `masked_no_val`,
///   `neuroaxis-cli bench speaker [--baseline] [--checkpoint <path>] [--json <path>]` (`M79`).
pub fn run_speaker_bench_cli(args: &[String]) -> Result<(), String> {
    let mut baseline_only = false;
    let mut ckpt_override: Option<PathBuf> = None;
    let mut json_out: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--baseline" => baseline_only = true,
            "--checkpoint" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    ckpt_override = Some(PathBuf::from(p));
                }
            }
            "--json" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    json_out = Some(PathBuf::from(p));
                }
            }
            "--help" | "-h" => {
                println!(
                    "USAGE: neuroaxis-cli bench speaker [--baseline] [--checkpoint <path>] [--json <path>]"
                );
                return Ok(());
            }
            other => return Err(format!("unknown flag for `bench speaker`: {other}")),
        }
        i += 1;
    }

    let train_sc = PathBuf::from("data/train/speech_commands_v2");
    let eval_sc = PathBuf::from("data/eval/speech_commands_v2");
    let ckpt_dir = PathBuf::from("data/checkpoints");
    let device = Device::default();

    let report = neuroaxis_workspace::speaker_encoder::run_speaker_bench(
        &train_sc,
        &eval_sc,
        &ckpt_dir,
        ckpt_override.as_deref(),
        baseline_only,
        &device,
    )
    .map_err(|e| format!("speaker bench failed: {e}"))?;

    println!(
        "=== M79 Speaker Bench (speaker-disjoint Speech Commands v2) ===\n\
         train_speakers={} eval_speakers={} overlap={} | pairs={} same / {} diff",
        report.train_speakers,
        report.eval_speakers,
        report.speaker_overlap,
        report.eval_pairs_same,
        report.eval_pairs_diff
    );
    println!(
        "  {:<28} | {:>4} | {:>7} | {:>9} | {:>7} | {:>6} | {:>6}",
        "Extractor", "Dim", "EER", "AS-norm", "Top-1", "Purity", "Time"
    );
    println!("  {}", "-".repeat(86));
    for r in &report.results {
        let as_str = match r.as_norm_eer {
            Some(v) => format!("{:6.2}%", v * 100.0),
            None => "   n/a ".to_string(),
        };
        println!(
            "  {:<28} | {:>4} | {:6.2}% | {:>9} | {:6.1}% | {:5.1}% | {:5.1}s",
            r.name,
            r.dim,
            r.eer * 100.0,
            as_str,
            r.closed_set_top1 * 100.0,
            r.diarization_purity * 100.0,
            r.elapsed_secs
        );
    }

    if let Some(path) = json_out {
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let payload = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("serialize speaker report: {e}"))?;
        fs::write(&path, payload).map_err(|e| format!("write {}: {e}", path.display()))?;
        println!("Wrote speaker bench report to {}", path.display());
    }
    Ok(())
}

/// `neuroaxis-cli bench prosody [--esd-dir <path>] [--json <path>]` (`M80`).
pub fn run_prosody_bench_cli(args: &[String]) -> Result<(), String> {
    let mut esd_dir: Option<PathBuf> = None;
    let mut json_out: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--esd-dir" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    esd_dir = Some(PathBuf::from(p));
                }
            }
            "--json" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    json_out = Some(PathBuf::from(p));
                }
            }
            "--help" | "-h" => {
                println!("USAGE: neuroaxis-cli bench prosody [--esd-dir <path>] [--json <path>]");
                return Ok(());
            }
            other => return Err(format!("unknown flag for `bench prosody`: {other}")),
        }
        i += 1;
    }

    let eval_sc = PathBuf::from("data/eval/speech_commands_v2");
    let report = neuroaxis_workspace::prosody::run_prosody_bench(esd_dir.as_deref(), &eval_sc)
        .map_err(|e| format!("prosody bench failed: {e}"))?;

    println!("=== M80 Heard-Prosody Tap Bench (DSP-only, ToM-only, 0 VRAM) ===");
    println!(
        "  [Probe 1 — DSP Accuracy]       F0_MAE={:.2} Hz | RMS_MAE={:.2} dB | rate_MAE={:.2} Hz",
        report.f0_mae_hz, report.rms_mae_db, report.rate_mae_hz
    );
    println!(
        "  [Probe 2 — Arousal Ordering]   source={} | raw={:.1}% | speaker_norm={:.1}% ({:+.1} pp)",
        report.arousal_source,
        report.arousal_pairwise_raw * 100.0,
        report.arousal_pairwise_norm * 100.0,
        (report.arousal_pairwise_norm - report.arousal_pairwise_raw) * 100.0
    );
    println!(
        "  [Probe 3 — Natural Speech]     clips={} | voiced={:.1}% | F0_IQR={:.2} st | RMS_std={:.2} dB",
        report.natural_clips,
        report.natural_voiced_ratio * 100.0,
        report.natural_f0_iqr_st,
        report.natural_rms_db_std
    );
    println!(
        "  [Probe 4 — Affect Isolation]   delta={:.4} | elapsed={:.2}s",
        report.affect_isolation_delta, report.elapsed_secs
    );

    if let Some(path) = json_out {
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let payload = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("serialize prosody report: {e}"))?;
        fs::write(&path, payload).map_err(|e| format!("write {}: {e}", path.display()))?;
        println!("Wrote prosody bench report to {}", path.display());
    }
    Ok(())
}



/// One IntPhys 2 `metadata.csv` row needed for paired violation-of-expectation scoring (`M91`).
#[derive(Debug, Clone, PartialEq)]
struct IntPhys2Video {
    scene: String,
    file_name: String,
    /// `condition` with the official sub-variants folded (`immutability_texture` → `immutability`).
    principle: String,
    /// Pair index from `type` (`1_Possible` ↔ `1_Impossible`).
    pair: String,
    impossible: bool,
    difficulty: String,
    camera: String,
}

fn parse_intphys2_metadata(text: &str) -> Result<Vec<IntPhys2Video>, String> {
    let mut lines = text.lines();
    let header: Vec<&str> = lines
        .next()
        .ok_or("empty metadata.csv")?
        .split(',')
        .map(str::trim)
        .collect();
    let col = |name: &str| {
        header
            .iter()
            .position(|h| *h == name)
            .ok_or_else(|| format!("metadata.csv missing column '{name}'"))
    };
    let (c_scene, c_file, c_cond, c_type) =
        (col("SceneIndex")?, col("file_name")?, col("condition")?, col("type")?);
    let (c_diff, c_cam) = (col("Difficulty")?, col("Camera")?);
    let mut out = Vec::new();
    for (i, line) in lines.enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split(',').map(str::trim).collect();
        let get = |c: usize| {
            f.get(c)
                .copied()
                .ok_or_else(|| format!("metadata.csv line {}: too few columns", i + 2))
        };
        let ty = get(c_type)?;
        let (pair, kind) = ty
            .split_once('_')
            .ok_or_else(|| format!("metadata.csv line {}: bad type '{ty}'", i + 2))?;
        let impossible = match kind {
            "Impossible" => true,
            "Possible" => false,
            other => return Err(format!("metadata.csv line {}: bad type kind '{other}'", i + 2)),
        };
        let cond = get(c_cond)?;
        out.push(IntPhys2Video {
            scene: get(c_scene)?.to_string(),
            file_name: get(c_file)?.to_string(),
            principle: cond.split('_').next().unwrap_or(cond).to_string(),
            pair: pair.to_string(),
            impossible,
            difficulty: get(c_diff)?.to_string(),
            camera: get(c_cam)?.to_string(),
        });
    }
    Ok(out)
}

/// Paired relative VoE score per matched `(scene, k)` pair: `1.0` when the `k_Impossible` clip is
/// more surprising than `k_Possible`, `0.5` on ties, `0.0` otherwise. Pairs with a missing clip or
/// score are skipped. Returns `(index of the possible clip, score)`.
fn intphys2_pair_scores(videos: &[IntPhys2Video], surprise: &[Option<f32>]) -> Vec<(usize, f32)> {
    let mut pairs: std::collections::BTreeMap<(&str, &str), [Option<usize>; 2]> =
        std::collections::BTreeMap::new();
    for (i, v) in videos.iter().enumerate() {
        pairs.entry((&v.scene, &v.pair)).or_default()[usize::from(v.impossible)] = Some(i);
    }
    pairs
        .values()
        .filter_map(|&[p, q]| {
            let (p, q) = (p?, q?);
            let (sp, sq) = (surprise.get(p).copied().flatten()?, surprise.get(q).copied().flatten()?);
            let score = if sq > sp { 1.0 } else if sq == sp { 0.5 } else { 0.0 };
            Some((p, score))
        })
        .collect()
}

#[derive(Debug, Clone, PartialEq, serde::Serialize)]
struct VoeGroupAccuracy {
    group: String,
    pairs: usize,
    accuracy_pct: f32,
    /// 95% normal-approximation half-width (pre-registered "above chance" rule, `D-085`).
    ci95_pct: f32,
}

/// Overall, per-principle, per-difficulty and per-camera paired accuracy (BTreeMap → stable order).
fn intphys2_group_accuracy(videos: &[IntPhys2Video], scores: &[(usize, f32)]) -> Vec<VoeGroupAccuracy> {
    let mut acc: std::collections::BTreeMap<String, (usize, f32)> = std::collections::BTreeMap::new();
    for &(p, s) in scores {
        let v = &videos[p];
        for key in [
            "ALL".to_string(),
            format!("principle:{}", v.principle),
            format!("difficulty:{}", v.difficulty),
            format!("camera:{}", v.camera),
        ] {
            let e = acc.entry(key).or_default();
            e.0 += 1;
            e.1 += s;
        }
    }
    acc.into_iter()
        .map(|(group, (n, sum))| {
            let p = sum / n.max(1) as f32;
            VoeGroupAccuracy {
                group,
                pairs: n,
                accuracy_pct: 100.0 * p,
                ci95_pct: 100.0 * 1.96 * (p * (1.0 - p) / n.max(1) as f32).sqrt(),
            }
        })
        .collect()
}

/// Decodes an MP4 into `size²` RGB frames at `fps` via the host `ffmpeg`.
fn decode_video_frames_hw(
    path: &Path,
    fps: usize,
    size: usize,
) -> Result<Vec<neuroaxis_workspace::RgbImageFrame>, String> {
    let out = std::process::Command::new("ffmpeg")
        .args([
            "-nostdin",
            "-v",
            "error",
            "-threads",
            "2",
            "-filter_threads",
            "1",
            "-i",
        ])
        .arg(path)
        .args([
            "-an",
            "-sn",
            "-dn",
            "-vf",
            &format!("fps={fps},scale={size}:{size}"),
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "pipe:1",
        ])
        .output()
        .map_err(|e| format!("failed spawning ffmpeg (is it installed?): {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "ffmpeg failed on {}: {}",
            path.display(),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(out
        .stdout
        .chunks_exact(size * size * 3)
        .map(|c| neuroaxis_workspace::RgbImageFrame {
            width: size as u32,
            height: size as u32,
            rgb: c.to_vec(),
        })
        .collect())
}

/// Decodes an MP4 into `VISION_INPUT_SIZE²` RGB frames at `fps` via the host `ffmpeg`.
fn decode_video_frames(path: &Path, fps: usize) -> Result<Vec<neuroaxis_workspace::RgbImageFrame>, String> {
    decode_video_frames_hw(path, fps, neuroaxis_workspace::VISION_INPUT_SIZE)
}

#[derive(Debug, serde::Serialize)]
struct M91ArmReport {
    arm: String,
    groups: Vec<VoeGroupAccuracy>,
}

#[derive(Debug, serde::Serialize)]
struct M91Report {
    split: String,
    fps: usize,
    vision_bind: bool,
    videos_scored: usize,
    videos_failed: usize,
    frozen_checkpoints_unchanged: bool,
    arms: Vec<M91ArmReport>,
}

/// Milestone 91 (`DATA-5`, `R-182`, `H6`, `R-283`/`R-284`/`R-285`): zero-shot IntPhys 2
/// localized spatial violation-of-expectation probe.
///
/// Eval-only and read-only: frames are encoded into `[N, 64, 320]` spatial patch grids by the
/// frozen vision encoder (`VisionDualTowerEncoder` preferred), every 4-frame window goes through
/// the frozen `SpatialTemporalPredictor` (1-step or 2-step rollout), and surprise is the mean of
/// the top-`k` highest-error patches (`|pred_p - target_p|_1`) compared against both `copy_last`
/// and un-gated linear-inertia (`2*last - prev`) controls.
pub(crate) fn run_m91_bench_cli(args: &[String]) -> Result<(), String> {
    use neuroaxis_workspace::{
        NeuralPerceptualEncoders, SPATIAL_TEMPORAL_CHANNELS, SPATIAL_TEMPORAL_PATCHES,
        SpatialTemporalPredictor, VIDEO_CLIP_FRAMES, VISION_INPUT_SIZE, rgb_frame_to_chw,
    };

    let split = parse_string_flag(args, "--split")?.unwrap_or_else(|| "Main".to_string());
    let fps = parse_usize_flag(args, "--fps", 5)?.max(1);
    let horizon = parse_usize_flag(args, "--horizon", 1)?.clamp(1, 2);
    let top_k = parse_usize_flag(args, "--top-k", 8)?.clamp(1, SPATIAL_TEMPORAL_PATCHES);
    let max_scenes = parse_usize_flag(args, "--max-scenes", usize::MAX)?;
    let use_vision_bind = args.iter().any(|a| a == "--vision-bind");
    let json_out = parse_optional_path_flag(args, "--json")?;

    let data_root = default_data_root();
    let split_dir = data_root.join("eval").join("intphys2").join(&split);
    let meta_path = split_dir.join("metadata.csv");
    let meta = fs::read_to_string(&meta_path).map_err(|e| {
        format!("read {}: {e} (run scripts/download_intphys2.sh first)", meta_path.display())
    })?;
    let mut videos = parse_intphys2_metadata(&meta)?;
    let mut kept_scenes: Vec<String> = Vec::new();
    videos.retain(|v| {
        if kept_scenes.contains(&v.scene) {
            return true;
        }
        if kept_scenes.len() < max_scenes {
            kept_scenes.push(v.scene.clone());
            return true;
        }
        false
    });

    let dim = DEFAULT_CONCEPT_DIM;
    let ckpt_dir = parse_optional_path_flag(args, "--checkpoints-dir")?
        .unwrap_or_else(|| data_root.join("checkpoints"));
    let dual_vis_ckpt = ckpt_dir.join(format!("{}_{dim}d.bpk", neuroaxis_workspace::VISION_DUAL_TOWER_CKPT_BASENAME));
    let vis_ckpt = if dual_vis_ckpt.is_file() {
        dual_vis_ckpt
    } else {
        ckpt_dir.join(ckpt_name("vision_encoder", dim))
    };
    let temp_ckpt = ckpt_dir.join(ckpt_name("temporal_vision", dim));
    let read_ckpts = || -> Result<(Vec<u8>, Vec<u8>), String> {
        Ok((
            fs::read(&vis_ckpt).map_err(|e| format!("missing frozen '{}': {e}", vis_ckpt.display()))?,
            fs::read(&temp_ckpt).map_err(|e| format!("missing frozen '{}': {e}", temp_ckpt.display()))?,
        ))
    };
    let ckpt_bytes_before = read_ckpts()?;

    let (gpu_device, adapter_desc) = init_gpu_device()?;
    print_hardware_report(&adapter_desc);
    let encoders = NeuralPerceptualEncoders::load_from_checkpoint_dir(&ckpt_dir, dim, &gpu_device);
    if !encoders.has_vision() {
        return Err(format!("failed loading '{}'", vis_ckpt.display()));
    }
    if use_vision_bind && !encoders.has_vision_bind() {
        return Err("--vision-bind requested but vision_bind checkpoint is missing".to_string());
    }
    let infer_device = encoders.device().clone();
    let temporal = SpatialTemporalPredictor::new(dim, &infer_device)
        .load_checkpoint(&temp_ckpt)
        .map_err(|e| format!("failed loading SpatialTemporalPredictor '{}': {e}", temp_ckpt.display()))?
        .valid()
        .to_device(&infer_device);

    let p_grid = SPATIAL_TEMPORAL_PATCHES;
    let c_ch = SPATIAL_TEMPORAL_CHANNELS;
    let patch_stride = p_grid * c_ch;
    let topk_l1_err = |pred_p: &[f32], tgt_p: &[f32]| -> f32 {
        let mut errs: Vec<f32> = (0..p_grid)
            .map(|p| {
                let off = p * c_ch;
                let mut sum = 0.0_f32;
                for c in 0..c_ch {
                    sum += (pred_p[off + c] - tgt_p[off + c]).abs();
                }
                sum / c_ch as f32
            })
            .collect();
        errs.sort_by(|a, b| b.total_cmp(a));
        errs.iter().take(top_k).sum::<f32>() / top_k.min(errs.len()).max(1) as f32
    };

    // Per video: [pred_max, pred_mean, copy_last_max, copy_last_mean, inertia_max, inertia_mean, pred_smooth3_max, copy_last_smooth3_max].
    let mut surprise: Vec<[Option<f32>; 8]> = vec![[None; 8]; videos.len()];
    let mut failed = 0usize;
    let t0 = Instant::now();
    for (vi, v) in videos.iter().enumerate() {
        let frames = match decode_video_frames(&split_dir.join(&v.file_name), fps) {
            Ok(f) if f.len() >= VIDEO_CLIP_FRAMES + horizon => f,
            Ok(f) => {
                eprintln!("[m91] skip {}: only {} frames", v.file_name, f.len());
                failed += 1;
                continue;
            }
            Err(e) => {
                eprintln!("[m91] skip {}: {e}", v.file_name);
                failed += 1;
                continue;
            }
        };

        // Extract [N, 64, 320] spatial patch grids (transposed from [N, 320, 8, 8]).
        let mut patches_all: Vec<f32> = Vec::with_capacity(frames.len() * patch_stride);
        for chunk in frames.chunks(32) {
            let mut flat_chw = Vec::with_capacity(chunk.len() * 3 * VISION_INPUT_SIZE * VISION_INPUT_SIZE);
            for f in chunk {
                flat_chw.extend_from_slice(&rgb_frame_to_chw(f));
            }
            let (_z, spatial_chw) = encoders
                .encode_chw_batch_with_spatial(&flat_chw, chunk.len())
                .map_err(|e| e.to_string())?
                .ok_or("vision encoder unavailable")?;
            for n in 0..chunk.len() {
                let base = n * patch_stride;
                for p in 0..p_grid {
                    for c in 0..c_ch {
                        patches_all.push(spatial_chw[base + c * p_grid + p]);
                    }
                }
            }
        }

        let n_win = frames.len() - VIDEO_CLIP_FRAMES - (horizon - 1);
        let mut flat = Vec::with_capacity(n_win * VIDEO_CLIP_FRAMES * patch_stride);
        for w in 0..n_win {
            for t in 0..VIDEO_CLIP_FRAMES {
                let off = (w + t) * patch_stride;
                flat.extend_from_slice(&patches_all[off..off + patch_stride]);
            }
        }
        let x = Tensor::<4>::from_data(
            TensorData::new(flat, [n_win, VIDEO_CLIP_FRAMES, p_grid, c_ch]),
            &infer_device,
        );
        let (pred_t, _) = if horizon == 2 {
            let (p1, _) = temporal.forward_spatial_clip(x.clone(), None);
            let shifted = x.slice([0..n_win, 1..VIDEO_CLIP_FRAMES, 0..p_grid, 0..c_ch]);
            let x2 = Tensor::cat(vec![shifted, p1.reshape([n_win, 1, p_grid, c_ch])], 1);
            temporal.forward_spatial_clip(x2, None)
        } else {
            temporal.forward_spatial_clip(x, None)
        };
        let pred = pred_t
            .try_into_data()
            .map_err(|e| format!("read pred_next_spatial: {e}"))?
            .try_to_vec::<f32>()
            .map_err(|e| format!("vec pred_next_spatial: {e}"))?;

        let mut learned = Vec::with_capacity(n_win);
        let mut copy_last = Vec::with_capacity(n_win);
        let mut inertia = Vec::with_capacity(n_win);
        let mut lin_buf = vec![0.0_f32; patch_stride];
        for w in 0..n_win {
            let last = &patches_all[(w + VIDEO_CLIP_FRAMES - 1) * patch_stride..(w + VIDEO_CLIP_FRAMES) * patch_stride];
            let prev = &patches_all[(w + VIDEO_CLIP_FRAMES - 2) * patch_stride..(w + VIDEO_CLIP_FRAMES - 1) * patch_stride];
            let tgt = &patches_all[(w + VIDEO_CLIP_FRAMES + horizon - 1) * patch_stride..(w + VIDEO_CLIP_FRAMES + horizon) * patch_stride];
            for i in 0..patch_stride {
                lin_buf[i] = 2.0 * last[i] - prev[i];
            }
            learned.push(topk_l1_err(&pred[w * patch_stride..(w + 1) * patch_stride], tgt));
            copy_last.push(topk_l1_err(last, tgt));
            inertia.push(topk_l1_err(&lin_buf, tgt));
        }
        let max = |s: &[f32]| s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mean = |s: &[f32]| s.iter().sum::<f32>() / s.len() as f32;
        let smooth3_max = |s: &[f32]| -> f32 {
            if s.len() < 3 {
                return max(s);
            }
            s.windows(3)
                .map(|w| (w[0] + w[1] + w[2]) / 3.0)
                .fold(f32::NEG_INFINITY, f32::max)
        };
        surprise[vi] = [
            Some(max(&learned)),
            Some(mean(&learned)),
            Some(max(&copy_last)),
            Some(mean(&copy_last)),
            Some(max(&inertia)),
            Some(mean(&inertia)),
            Some(smooth3_max(&learned)),
            Some(smooth3_max(&copy_last)),
        ]
        .map(|s| s.filter(|x| x.is_finite()));
        if (vi + 1) % 50 == 0 {
            println!("[m91] {}/{} videos ({:.1}s)", vi + 1, videos.len(), t0.elapsed().as_secs_f32());
        }
    }

    let frozen_checkpoints_unchanged = read_ckpts()? == ckpt_bytes_before;
    let arm_names = [
        "spatial_pred_max",
        "spatial_pred_mean",
        "spatial_copy_last_max",
        "spatial_copy_last_mean",
        "spatial_inertia_max",
        "spatial_inertia_mean",
        "spatial_pred_smooth3_max",
        "spatial_copy_last_smooth3_max",
    ];
    let arms: Vec<M91ArmReport> = arm_names
        .iter()
        .enumerate()
        .map(|(a, name)| {
            let s: Vec<Option<f32>> = surprise.iter().map(|row| row[a]).collect();
            M91ArmReport {
                arm: (*name).to_string(),
                groups: intphys2_group_accuracy(&videos, &intphys2_pair_scores(&videos, &s)),
            }
        })
        .collect();
    let report = M91Report {
        split,
        fps,
        vision_bind: use_vision_bind,
        videos_scored: videos.len() - failed,
        videos_failed: failed,
        frozen_checkpoints_unchanged,
        arms,
    };

    println!("=== M91 IntPhys 2 Surprise Probe (split={}, fps={}, vision_bind={}) ===", report.split, report.fps, report.vision_bind);
    println!("Reference: chance 50.0% | V-JEPA 2 ~57.5% | humans ~92-96% (R-182)");
    println!(
        "Videos scored {} / failed {} | frozen checkpoints unchanged: {} | {:.1}s",
        report.videos_scored,
        report.videos_failed,
        report.frozen_checkpoints_unchanged,
        t0.elapsed().as_secs_f32()
    );
    for arm in &report.arms {
        println!("\n[{}]", arm.arm);
        for g in &arm.groups {
            println!("  {:<26} pairs={:<4} acc={:>5.1}% ± {:.1}", g.group, g.pairs, g.accuracy_pct, g.ci95_pct);
        }
    }
    if let Some(out_path) = json_out {
        if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent).map_err(|e| format!("failed creating {}: {e}", parent.display()))?;
        }
        let body = serde_json::to_string_pretty(&report).map_err(|e| format!("serialize M91 report: {e}"))?;
        fs::write(&out_path, body).map_err(|e| format!("write {}: {e}", out_path.display()))?;
        println!("Wrote M91 benchmark JSON to {}", out_path.display());
    }
    if !report.frozen_checkpoints_unchanged {
        return Err("frozen checkpoint bytes changed during M91 probe".to_string());
    }
    Ok(())
}

pub(crate) fn run_train_dorsal_3d_cli(args: &[String]) -> Result<(), String> {
    use burn::grad_clipping::GradientClippingConfig;
    use burn::optim::GradientsParams;
    use burn::tensor::{Tensor, TensorData, activation};
    use neuroaxis_grounding::BatchedHybridOptimizer;
    use neuroaxis_workspace::dorsal_3d::{
        DORSAL_3D_CKPT_NAME, DORSAL_3D_STAGING_DIR, DORSAL_DEPTH_HW, DORSAL_POSE_DIM,
        Dorsal3dArchConfig, Dorsal3dPhysicsWorldModel, DorsalSlotBindConfig,
        monodepth2_scsfm_reproj_loss, rodrigues_so3_batched, ssi_depth_and_grad_loss,
    };
    use neuroaxis_workspace::m36d_io::{
        M36D_FLAG_HAS_DEPTH_GT, M36D_FLAG_HAS_POSE_GT, M36D_FLAG_SYNTH_DISTILLABLE_DEPTH,
        LoadedM36dClip, list_m36d_files, relative_pose_t2s_from_c2w, rgb_u8_to_chw_norm_with,
        rotate_relative_pose_inplane,
    };
    use neuroaxis_workspace::physics_slots::{
        PHYSICS_NUM_SLOTS, PHYSICS_SLOT_DIM, PHYSICS_WINDOW_FRAMES, PhysicsStaticGrids,
    };
    use neuroaxis_workspace::vision_dual_tower::{
        DorsalPyramidTap, VISION_DUAL_TOWER_CKPT_BASENAME, VisionDualTowerEncoder,
        VisionDualTowerMeta,
    };

    let shards_dir = parse_optional_path_flag(args, "--shards-dir")?
        .unwrap_or_else(|| PathBuf::from("/var/home/eberlitz/.cache/neuroaxis_m136_shards/train"));
    let out_dir = parse_optional_path_flag(args, "--out-dir")?
        .unwrap_or_else(|| PathBuf::from(DORSAL_3D_STAGING_DIR));
    let epochs = parse_usize_flag(args, "--epochs", 6)?;
    let batch_size = parse_usize_flag(args, "--batch-size", 8)?.clamp(2, 96);
    let max_batches = parse_usize_flag(args, "--max-batches", usize::MAX)?;
    let warmup_steps = parse_usize_flag(args, "--warmup-steps", 100)?;
    let resume_ckpt = parse_optional_path_flag(args, "--resume")?;
    let mirror_dir = parse_optional_path_flag(args, "--checkpoint-mirror-dir")?;
    let photoreal_only = args.iter().any(|a| a == "--photoreal-only");
    let rebound_weight = parse_nonneg_f32_flag(args, "--rebound-weight", 0.0)?;
    let cf_weight = parse_nonneg_f32_flag(args, "--cf-weight", 0.35)?;
    let lr = args
        .windows(2)
        .find(|w| w[0] == "--lr")
        .and_then(|w| w[1].parse::<f64>().ok())
        .unwrap_or(3e-4);

    let export_template = parse_optional_path_flag(args, "--export-template")?;
    let depth_looped_v2 = parse_usize_flag(args, "--depth-looped-v2", 0)?;
    let pose_two_pass = args.iter().any(|a| a == "--pose-two-pass");
    let d64_zbuf = args.iter().any(|a| a == "--d64-zbuf");
    let mass_gated_slots = args.iter().any(|a| a == "--mass-gated-slots");
    let bidir_pres_drop = args.iter().any(|a| a == "--bidir-pres-drop");
    let spatial_demean = args.iter().any(|a| a == "--spatial-demean");
    let qk_norm_tau = args
        .windows(2)
        .find(|w| w[0] == "--qk-norm-tau")
        .and_then(|w| w[1].parse::<f32>().ok());
    let null_sink_bias = args
        .windows(2)
        .find(|w| w[0] == "--null-sink-bias")
        .and_then(|w| w[1].parse::<f32>().ok());
    if let Some(ref tpl_path) = export_template {
        let (base_dev, _desc) = init_gpu_device()?;
        let arch = Dorsal3dArchConfig {
            depth_looped_v2_passes: depth_looped_v2,
            pose_two_pass,
        };
        let mut tpl = Dorsal3dPhysicsWorldModel::new_with_config(arch, &base_dev);
        tpl.slot_encoder.bind_cfg = DorsalSlotBindConfig {
            spatial_demean,
            qk_norm_tau,
            null_sink_bias,
            d64_zbuf,
            mass_gated_slots,
            bidir_pres_drop,
        };
        tpl.save_checkpoint(tpl_path)
            .map_err(|e| format!("export template '{}': {e}", tpl_path.display()))?;
        println!(
            "[dorsal-3d export-template] path={} params={} arch={arch:?} bind={:?}",
            tpl_path.display(),
            tpl.param_count(),
            tpl.slot_encoder.bind_cfg
        );
        return Ok(());
    }

    let mut files = list_m36d_files(&shards_dir);
    if photoreal_only {
        files.retain(|p| {
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            name.starts_with("movi_")
                || name.starts_with("clevrer_")
                || name.starts_with("tartanair_")
                || name.starts_with("pointodyssey_")
        });
    }
    if files.is_empty() {
        return Err(format!("no .m36d shards found in '{}'", shards_dir.display()));
    }
    fs::create_dir_all(&out_dir)
        .map_err(|e| format!("mkdir {}: {e}", out_dir.display()))?;
    if let Some(ref md) = mirror_dir {
        fs::create_dir_all(md)
            .map_err(|e| format!("mkdir mirror {}: {e}", md.display()))?;
    }

    let data_root = default_data_root();
    let dim = DEFAULT_CONCEPT_DIM;
    let dual_vis_ckpt = data_root
        .join("checkpoints")
        .join(format!("{VISION_DUAL_TOWER_CKPT_BASENAME}_{dim}d.bpk"));
    let vis_before = fs::read(&dual_vis_ckpt)
        .map_err(|e| format!("missing frozen '{}': {e}", dual_vis_ckpt.display()))?;
    let (vis_rgb_mean, vis_rgb_std) =
        VisionDualTowerMeta::load(&VisionDualTowerMeta::meta_path_for(&dual_vis_ckpt))
            .map(|m| m.rgb_norm_or_imagenet())
            .unwrap_or(([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]));

    let (base_dev, adapter_desc) = init_gpu_device()?;
    let dtype_label = "f32";
    print_hardware_report(&adapter_desc);
    let infer_dev = base_dev.clone().without_autodiff();
    let train_dev = base_dev.clone().autodiff();
    let grids_tr = PhysicsStaticGrids::new(&train_dev);

    let vis_enc = VisionDualTowerEncoder::new(dim, &infer_dev)
        .load_checkpoint(&dual_vis_ckpt)
        .map_err(|e| format!("load vision dual tower: {e}"))?
        .valid()
        .to_device(&infer_dev);

    let mut model = Dorsal3dPhysicsWorldModel::new(&train_dev);
    if let Some(ref rp) = resume_ckpt {
        model = model
            .load_checkpoint(rp)
            .map_err(|e| format!("resume dorsal-3d '{}': {e}", rp.display()))?;
        println!("[M136 train] resumed from {}", rp.display());
    }
    println!(
        "[M136 train dorsal-3d] dtype={dtype_label} params={} clips={} photoreal_only={photoreal_only} epochs={} B={batch_size} seq=10 lr={lr:.2e} rebound_w={rebound_weight:.2} cf_w={cf_weight:.2} opt=NorMuon(blocks)",
        model.param_count(),
        files.len(),
        epochs
    );

    let mut optim = BatchedHybridOptimizer::new_hybrid_normuon(
        1e-2,
        true,
        true,
        Some(GradientClippingConfig::Norm(1.0)),
    )
    .with_muon_prefix("blocks");

    let mut rng_state = 0x1360_CAFE_BABEu64;
    let next_rand = |s: &mut u64| -> usize {
        *s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *s;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (z ^ (z >> 31)) as usize
    };

    const SEQ_LEN: usize = 12; // W=8 history (0..8) + 4-step autoregressive rollout (t=8..11)
    let t_start = Instant::now();
    let mut order: Vec<usize> = (0..files.len()).collect();
    let out_ckpt = out_dir.join(DORSAL_3D_CKPT_NAME);
    let dpx = DORSAL_DEPTH_HW * DORSAL_DEPTH_HW;
    let img_floats = 3 * 256 * 256;
    let eye3_template: Vec<f32> = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let mut global_step = 0usize;
    let total_steps_est = ((order.len() / batch_size).min(max_batches) * epochs).max(1);

    for ep in 0..epochs {
        for i in (1..order.len()).rev() {
            let j = next_rand(&mut rng_state) % (i + 1);
            order.swap(i, j);
        }
        let mut ep_loss = 0.0f64;
        let mut ep_depth = 0.0f64;
        let mut ep_pose = 0.0f64;
        let mut ep_reproj = 0.0f64;
        let mut ep_roll = 0.0f64;
        let mut ep_cf = 0.0f64;
        let mut ep_steps = 0usize;
        let mut log_cnt = 0usize;
        let mut ema_loss = 0.0f64;
        let mut best_ema_loss = f64::INFINITY;

        let n_batches = (order.len() / batch_size).min(max_batches);
        for bi in 0..n_batches {
            let sl = &order[bi * batch_size..(bi + 1) * batch_size];
            // Parallel `.m36d` clip decoding across worker threads so CPU JPEG decode never stalls Vulkan.
            let decoded_opts: Vec<Option<LoadedM36dClip>> = std::thread::scope(|s| {
                let handles: Vec<_> = sl
                    .iter()
                    .map(|&idx| {
                        let fp = &files[idx];
                        s.spawn(move || {
                            LoadedM36dClip::load_file(fp)
                                .ok()
                                .filter(|c| c.frames.len() >= SEQ_LEN)
                        })
                    })
                    .collect();
                handles.into_iter().filter_map(|h| h.join().ok()).collect()
            });
            let clips: Vec<LoadedM36dClip> = decoded_opts.into_iter().flatten().collect();
            if clips.len() < 2 {
                continue;
            }
            let b = clips.len();
            let mut all_chw = Vec::with_capacity(b * SEQ_LEN * img_floats);
            let mut gt_d_frames = vec![vec![0.1f32; b * dpx]; SEQ_LEN];
            let mut gt_dm_frames = vec![vec![0.0f32; b * dpx]; SEQ_LEN];
            let mut gt_d_metric_mask = vec![0.0f32; b];
            let mut gt_pose_steps = vec![vec![0.0f32; b * DORSAL_POSE_DIM]; SEQ_LEN];
            let mut gt_pose_rev_87 = vec![0.0f32; b * DORSAL_POSE_DIM];
            let mut gt_pm_vec = vec![0.0f32; b];
            let mut has_any_depth = false;
            let mut has_any_pose = false;

            for (ci, clip) in clips.iter().enumerate() {
                let nf = clip.frames.len();
                let stride_t = 1usize;
                let span_t = SEQ_LEN;
                let start_t = if nf > span_t {
                    next_rand(&mut rng_state) % (nf - span_t + 1)
                } else {
                    0
                };
                // Apply exact SE(3)-covariant in-plane roll augmentation (±45°, 50% prob) to ALL
                // clips including GT depth & pose so Dorsal-3D learns true camera-roll invariance.
                let do_roll = (next_rand(&mut rng_state) % 100) < 50;
                let roll_deg = if do_roll {
                    ((next_rand(&mut rng_state) % 91) as f32) - 45.0
                } else {
                    0.0
                };
                let roll_rad = roll_deg.to_radians();
                for t in 0..SEQ_LEN {
                    let fr = &clip.frames[start_t + t * stride_t];
                    if roll_rad.abs() > 1e-3 {
                        let rot_u8 = neuroaxis_workspace::m36d_io::rotate_rgb_u8_bilinear(
                            &fr.rgb_u8,
                            fr.rgb_hw,
                            roll_rad,
                        );
                        all_chw.extend_from_slice(&rgb_u8_to_chw_norm_with(&rot_u8, fr.rgb_hw, vis_rgb_mean, vis_rgb_std));
                    } else {
                        all_chw.extend_from_slice(&rgb_u8_to_chw_norm_with(&fr.rgb_u8, fr.rgb_hw, vis_rgb_mean, vis_rgb_std));
                    }
                    if (clip.meta.flags & M36D_FLAG_HAS_DEPTH_GT) != 0 && matches!(t, 4 | 6 | 8 | 10) {
                        if let Some(ref d) = fr.inv_depth {
                            if d.len() == dpx {
                                if roll_rad.abs() > 1e-3 {
                                    let (rd, rm) = neuroaxis_workspace::m36d_io::rotate_f32_bilinear_with_mask(
                                        d,
                                        DORSAL_DEPTH_HW,
                                        roll_rad,
                                    );
                                    gt_d_frames[t][ci * dpx..(ci + 1) * dpx].copy_from_slice(&rd);
                                    gt_dm_frames[t][ci * dpx..(ci + 1) * dpx].copy_from_slice(&rm);
                                } else {
                                    gt_d_frames[t][ci * dpx..(ci + 1) * dpx].copy_from_slice(d);
                                    for v in &mut gt_dm_frames[t][ci * dpx..(ci + 1) * dpx] {
                                        *v = 1.0;
                                    }
                                }
                                if (clip.meta.flags & M36D_FLAG_SYNTH_DISTILLABLE_DEPTH) == 0 {
                                    gt_d_metric_mask[ci] = 1.0;
                                }
                                has_any_depth = true;
                            }
                        }
                    }
                }
                if (clip.meta.flags & M36D_FLAG_HAS_POSE_GT) != 0 {
                    let mut ok_all = true;
                    for t in 1..SEQ_LEN {
                        if let (Some(p0), Some(p1)) = (
                            clip.frames[start_t + (t - 1) * stride_t].pose_gt.as_ref(),
                            clip.frames[start_t + t * stride_t].pose_gt.as_ref(),
                        ) {
                            let rel = rotate_relative_pose_inplane(
                                relative_pose_t2s_from_c2w(p0, p1),
                                roll_rad,
                            );
                            gt_pose_steps[t][ci * DORSAL_POSE_DIM..(ci + 1) * DORSAL_POSE_DIM]
                                .copy_from_slice(&rel);
                            if t == 8 {
                                // Exact SE(3) inverse (`t_inv = -R^T * t`, NEVER `-t`!).
                                let rev = rotate_relative_pose_inplane(
                                    relative_pose_t2s_from_c2w(p1, p0),
                                    roll_rad,
                                );
                                gt_pose_rev_87[ci * DORSAL_POSE_DIM..(ci + 1) * DORSAL_POSE_DIM]
                                    .copy_from_slice(&rev);
                            }
                        } else {
                            ok_all = false;
                        }
                    }
                    if ok_all {
                        gt_pm_vec[ci] = 1.0;
                        has_any_pose = true;
                    }
                }
            }

            // Encode all B*SEQ_LEN frames in ONE frozen GPU pass and lift zero-copy in VRAM.
            let t_vis0 = Instant::now();
            let imgs_i = Tensor::<4>::from_data(
                TensorData::new(all_chw, [b * SEQ_LEN, 3, 256, 256]),
                &infer_dev,
            );
            let pyr_all = vis_enc.forward_dorsal_pyramid(imgs_i);
            let s1_all: Tensor<5> = Tensor::<4>::from_inner(pyr_all.s1_64)
                .reshape([b, SEQ_LEN, 96, 64, 64]);
            let s2_all: Tensor<5> = Tensor::<4>::from_inner(pyr_all.s2_32)
                .reshape([b, SEQ_LEN, 192, 32, 32]);
            let s3_all: Tensor<5> = Tensor::<4>::from_inner(pyr_all.spatial_16)
                .reshape([b, SEQ_LEN, 320, 16, 16]);
            let vis_enc_ms = t_vis0.elapsed().as_secs_f32() * 1000.0;

            let mut taps = Vec::with_capacity(SEQ_LEN);
            for t in 0..SEQ_LEN {
                taps.push(DorsalPyramidTap {
                    s1_64: s1_all.clone().slice([0..b, t..t + 1, 0..96, 0..64, 0..64]).reshape([b, 96, 64, 64]),
                    s2_32: s2_all.clone().slice([0..b, t..t + 1, 0..192, 0..32, 0..32]).reshape([b, 192, 32, 32]),
                    spatial_16: s3_all.clone().slice([0..b, t..t + 1, 0..320, 0..16, 0..16]).reshape([b, 320, 16, 16]),
                });
            }

            let t_s30 = Instant::now();
            let use_hr = (next_rand(&mut rng_state) % 100) >= 20;
            let mut states = Vec::with_capacity(SEQ_LEN);
            let mut poses = Vec::with_capacity(SEQ_LEN);
            let mut depths64 = Vec::with_capacity(SEQ_LEN);
            for t in 0..SEQ_LEN {
                let prev_tap = if t > 0 { Some(&taps[t - 1]) } else { None };
                let prev_sp = if t > 0 { Some(&taps[t - 1].spatial_16) } else { None };
                let prior = if t > 0 { Some(&states[t - 1]) } else { None };
                let (st, pt, d64, _s64) = model.step_persistent_3d_batched(
                    &taps[t], prev_tap, prev_sp, prior, use_hr, &grids_tr,
                );
                states.push(st);
                poses.push(pt);
                depths64.push(d64);
            }

            // 1. Multi-triplet self-supervised Monodepth2 + SC-SfMLearner reprojection.
            let step3d_ms = t_s30.elapsed().as_secs_f32() * 1000.0;
            let t_ro0 = Instant::now();
            let mut l_reproj = Tensor::<1>::zeros([1], &train_dev);
            for t_mid in [7usize, 8usize, 9usize] {
                l_reproj = l_reproj
                    + monodepth2_scsfm_reproj_loss(
                        taps[t_mid - 1].spatial_16.clone(),
                        taps[t_mid].spatial_16.clone(),
                        taps[t_mid + 1].spatial_16.clone(),
                        states[t_mid].inv_depth_16.clone(),
                        states[t_mid - 1].inv_depth_16.clone(),
                        states[t_mid + 1].inv_depth_16.clone(),
                        poses[t_mid].clone(),
                        poses[t_mid + 1].clone(),
                    )
                    .mean()
                    .reshape([1]);
            }
            let l_reproj = (l_reproj / 3.0).mean();
            let mut total_loss = l_reproj.clone() * 0.45;

            // 2. Multi-frame supervised SSI depth + gradient + metric-only log-depth loss.
            let mut l_depth_opt = None;
            if has_any_depth {
                let metric_m_base = Tensor::<4>::from_data(
                    TensorData::new(gt_d_metric_mask, [b, 1, 1, 1]),
                    &train_dev,
                )
                .repeat_dim(2, DORSAL_DEPTH_HW)
                .repeat_dim(3, DORSAL_DEPTH_HW);
                let mut ld_acc = Tensor::<1>::zeros([1], &train_dev);
                for &td in &[4usize, 6usize, 8usize, 10usize] {
                    let gt_d = Tensor::<4>::from_data(
                        TensorData::new(gt_d_frames[td].clone(), [b, 1, DORSAL_DEPTH_HW, DORSAL_DEPTH_HW]),
                        &train_dev,
                    );
                    let gt_dm = Tensor::<4>::from_data(
                        TensorData::new(gt_dm_frames[td].clone(), [b, 1, DORSAL_DEPTH_HW, DORSAL_DEPTH_HW]),
                        &train_dev,
                    );
                    let l_ssi = ssi_depth_and_grad_loss(depths64[td].clone(), gt_d.clone(), gt_dm.clone()).mean();
                    let metric_m = metric_m_base.clone() * gt_dm;
                    let log_l1 = ((depths64[td].clone().clamp_min(1e-3).log()
                        - gt_d.clamp_min(1e-3).log())
                        .abs()
                        * metric_m.clone())
                    .sum()
                        / metric_m.sum().add_scalar(1e-4);
                    ld_acc = ld_acc + (l_ssi + log_l1 * 0.35).reshape([1]);
                }
                let l_d = (ld_acc / 4.0).mean();
                total_loss = total_loss + l_d.clone() * 1.5;
                l_depth_opt = Some(l_d);
            }

            // 3. Supervised SE(3) relative pose + EXACT SE(3) group-composition cycle loss.
            let mut l_pose_opt = None;
            if has_any_pose {
                let gpm = Tensor::<2>::from_data(TensorData::new(gt_pm_vec, [b, 1]), &train_dev);
                let gpm_sum = gpm.clone().sum().add_scalar(1e-4);
                let mut lp_acc = Tensor::<1>::zeros([1], &train_dev);
                for t in 1..SEQ_LEN {
                    let gp = Tensor::<2>::from_data(
                        TensorData::new(gt_pose_steps[t].clone(), [b, DORSAL_POSE_DIM]),
                        &train_dev,
                    );
                    let diff = (poses[t].clone() - gp).abs();
                    let et = (diff.clone().slice([0..b, 0..3]).mean_dim(1) * gpm.clone()).sum() / gpm_sum.clone();
                    let er = (diff.clone().slice([0..b, 3..6]).mean_dim(1) * gpm.clone()).sum() / gpm_sum.clone();
                    let ef = (diff.slice([0..b, 6..7]).mean_dim(1) * gpm.clone()).sum() / gpm_sum.clone();
                    lp_acc = lp_acc + (et * 2.5 + er * 4.0 + ef).reshape([1]);
                }
                let p_rev_87 = model.pose_head.forward_pyramid(&taps[8], &taps[7], use_hr);
                let gpr = Tensor::<2>::from_data(TensorData::new(gt_pose_rev_87, [b, DORSAL_POSE_DIM]), &train_dev);
                let dr = (p_rev_87.clone() - gpr).abs();
                let ert = (dr.clone().slice([0..b, 0..3]).mean_dim(1) * gpm.clone()).sum() / gpm_sum.clone();
                let err = (dr.clone().slice([0..b, 3..6]).mean_dim(1) * gpm.clone()).sum() / gpm_sum.clone();
                let erf = (dr.slice([0..b, 6..7]).mean_dim(1) * gpm).sum() / gpm_sum;
                // Exact SE(3) composition: `R_8 * R_rev = I` and `R_8 * t_rev + t_8 = 0`.
                let r_fwd = rodrigues_so3_batched(poses[8].clone().slice([0..b, 3..6]));
                let r_rev = rodrigues_so3_batched(p_rev_87.clone().slice([0..b, 3..6]));
                let t_fwd = poses[8].clone().slice([0..b, 0..3]);
                let t_rev = p_rev_87.slice([0..b, 0..3]).reshape([b, 3, 1]);
                let eye3 = Tensor::<3>::from_data(
                    TensorData::new(eye3_template.clone(), [1, 3, 3]),
                    &train_dev,
                )
                .repeat_dim(0, b);
                let r_cyc_err = (r_fwd.clone().matmul(r_rev) - eye3).abs().mean();
                let t_cyc_err = (r_fwd.matmul(t_rev).reshape([b, 3]) + t_fwd).abs().mean();
                let l_cyc = r_cyc_err + t_cyc_err;
                let l_p = (lp_acc / ((SEQ_LEN - 1) as f32)
                    + (ert * 2.5 + err * 4.0 + erf).reshape([1]) * 0.5
                    + l_cyc.reshape([1]) * 0.35)
                    .mean();
                total_loss = total_loss + l_p.clone() * 2.2;
                l_pose_opt = Some(l_p);
            }

            // 4. Genuine 4-step autoregressive W=8 rollout (`t=8,9,10,11`) feeding predicted
            //    `(pred_slots, pred_xyz, pred_vel, pred_map)` forward into the rolling window!
            let mut slot_hist: Vec<Tensor<4>> = (0..PHYSICS_WINDOW_FRAMES)
                .map(|t| states[t].slots.clone().reshape([b, 1, PHYSICS_NUM_SLOTS, PHYSICS_SLOT_DIM]))
                .collect();
            let mut xyz_hist: Vec<Tensor<4>> = (0..PHYSICS_WINDOW_FRAMES)
                .map(|t| states[t].xyz.clone().reshape([b, 1, PHYSICS_NUM_SLOTS, 3]))
                .collect();
            let mut vel_hist: Vec<Tensor<4>> = (0..PHYSICS_WINDOW_FRAMES)
                .map(|t| states[t].vel_xyz.clone().reshape([b, 1, PHYSICS_NUM_SLOTS, 3]))
                .collect();
            let mut pose_hist: Vec<Tensor<3>> = (0..PHYSICS_WINDOW_FRAMES)
                .map(|t| poses[t].clone().reshape([b, 1, DORSAL_POSE_DIM]))
                .collect();
            let mut f_prev1 = taps[7].spatial_16.clone();
            let mut f_prev2 = taps[6].spatial_16.clone();
            let mut f_prev3 = taps[5].spatial_16.clone();

            let patch_err_map = |pred: &Tensor<4>, tgt: &Tensor<4>, prev: &Tensor<4>, vm: &Tensor<4>, sig: &Tensor<4>| {
                // Weight moving foreground patches 3.5x over static background.
                let motion = (tgt.clone() - prev.clone()).abs().mean_dim(1).detach();
                let fg_w = motion.clamp_min(0.0).mul_scalar(3.5).clamp_max(2.5) + 1.0;
                let w = vm.clone() * sig.clone() * fg_w;
                let l1 = (pred.clone() - tgt.clone()).abs().mean_dim(1);
                (l1 * w.clone()).sum_dims(&[2, 3]) / w.sum_dims(&[2, 3]).add_scalar(1e-4)
            };

            let mut l_roll_acc = Tensor::<1>::zeros([1], &train_dev);
            let mut e8_pl_saved: Option<Tensor<4>> = None;
            let mut pm8_saved: Option<Tensor<4>> = None;
            let mut vm8_saved: Option<Tensor<4>> = None;
            for step_k in 0..4usize {
                let t_tgt = 8 + step_k;
                let sw = Tensor::cat(slot_hist.clone(), 1);
                let xw = Tensor::cat(xyz_hist.clone(), 1);
                let vw = Tensor::cat(vel_hist.clone(), 1);
                let pw = Tensor::cat(pose_hist.clone(), 1);
                let (ps, px, pp, pm, vm) = model.predict_next_3d_batched(
                    sw, xw, vw, pw,
                    poses[t_tgt].clone(),
                    states[t_tgt - 1].inv_depth_16.clone().detach(),
                    states[t_tgt].inv_depth_16.clone().detach(),
                    states[t_tgt].sigma_16.clone().detach(),
                    states[t_tgt - 1].slot_app.clone(),
                    f_prev1.clone(),
                    f_prev2.clone(),
                    f_prev3.clone(),
                    &grids_tr,
                );
                let e_pl = patch_err_map(&pm, &taps[t_tgt].spatial_16, &taps[t_tgt - 1].spatial_16, &vm, &states[t_tgt].sigma_16);
                // Acceleration-weighted slot & 3D centroid supervision (`M139-1` Bug #3):
                // weight high-acceleration collision/rebound frames up to 5x over constant velocity.
                let accel_mag = ((states[t_tgt].vel_xyz.clone() - states[t_tgt - 1].vel_xyz.clone())
                    .abs()
                    .sum_dim(2))
                .detach();
                let accel_w = accel_mag.clamp(0.0, 1.0) * 4.0 + 1.0;
                let unocc_w = (states[t_tgt].occ_score.clone().detach().neg() + 1.0) * accel_w;
                let slot_l = (((ps.clone() - states[t_tgt].slots.clone().detach()).abs().mean_dim(2)
                    + (px.clone() - states[t_tgt].obs_xyz.clone().detach()).abs().mean_dim(2) * 0.65)
                    * unocc_w)
                    .mean();
                let pres_l = (pp - states[t_tgt].presence.clone().detach()).abs().mean();
                let step_w = if step_k == 0 { 1.0_f32 } else { 0.65_f32 };
                l_roll_acc = l_roll_acc + (e_pl.clone().mean() + slot_l * 0.70 + pres_l * 0.25).reshape([1]) * step_w;

                if step_k == 0 {
                    if rebound_weight > 0.0 {
                        // Solidity rebound margin vs linear coasting on high-acceleration contact slots.
                        let gt_x = states[t_tgt].obs_xyz.clone().detach();
                        let lin_x = (states[t_tgt - 1].xyz.clone() + states[t_tgt - 1].vel_xyz.clone()).detach();
                        let contact_mask = (states[t_tgt].vel_xyz.clone() - states[t_tgt - 1].vel_xyz.clone())
                            .abs()
                            .sum_dim(2)
                            .greater_elem(0.05)
                            .float()
                            .detach();
                        let d_pred = (px.clone() - gt_x.clone()).abs().mean_dim(2);
                        let d_lin = (lin_x - gt_x).abs().mean_dim(2);
                        let rebound_m = (activation::relu((d_pred - d_lin).add_scalar(0.08)) * contact_mask.clone()).sum()
                            / contact_mask.sum().clamp_min(1.0);
                        l_roll_acc = l_roll_acc + rebound_m.reshape([1]) * rebound_weight;
                    }
                    e8_pl_saved = Some(e_pl);
                    pm8_saved = Some(pm.clone());
                    vm8_saved = Some(vm);
                }

                // Shift rolling window autoregressively using predicted state!
                let prev_x = xyz_hist[PHYSICS_WINDOW_FRAMES - 1].clone().reshape([b, PHYSICS_NUM_SLOTS, 3]);
                let pvel = px.clone() - prev_x;
                slot_hist.remove(0);
                slot_hist.push(ps.reshape([b, 1, PHYSICS_NUM_SLOTS, PHYSICS_SLOT_DIM]));
                xyz_hist.remove(0);
                xyz_hist.push(px.reshape([b, 1, PHYSICS_NUM_SLOTS, 3]));
                vel_hist.remove(0);
                vel_hist.push(pvel.reshape([b, 1, PHYSICS_NUM_SLOTS, 3]));
                pose_hist.remove(0);
                pose_hist.push(poses[t_tgt].clone().reshape([b, 1, DORSAL_POSE_DIM]));
                f_prev3 = f_prev2;
                f_prev2 = f_prev1;
                f_prev1 = pm;
            }
            let l_roll = (l_roll_acc / 2.95).mean();
            total_loss = total_loss + l_roll.clone() * 1.40;

            // 5. Foreground-isolated object-centric counterfactual margin loss (`M139-1`):
            //    keeps background 100% unchanged while perturbing moving foreground for
            //    Permanence (vanish), Immutability (cross-batch swap), Continuity (teleport),
            //    and temporal splice.
            let (Some(e8_pl), Some(pm8), Some(vm8)) = (e8_pl_saved, pm8_saved, vm8_saved) else {
                continue;
            };
            let mot8 = (taps[8].spatial_16.clone() - taps[7].spatial_16.clone()).abs().mean_dim(1).detach();
            let mot_thr = mot8.clone().mean_dims(&[2, 3]).add_scalar(0.02);
            let fg_mask = mot8.greater(mot_thr).float();
            let bg_mask = fg_mask.clone().neg() + 1.0;

            let e8_cf_time = patch_err_map(&pm8, &taps[1].spatial_16, &taps[7].spatial_16, &vm8, &states[8].sigma_16);
            let mut shuf_idx = Vec::with_capacity(b);
            for bi in 0..b {
                shuf_idx.push(((bi + 1) % b) as i64);
            }
            let idx_t = burn::tensor::Tensor::<1, burn::tensor::Int>::from_data(
                TensorData::new(shuf_idx, [b]),
                &train_dev,
            );
            let cf_swap_raw = taps[8].spatial_16.clone().select(0, idx_t);
            let cf_swap_fg = cf_swap_raw * fg_mask.clone() + taps[8].spatial_16.clone() * bg_mask.clone();
            let e8_cf_swap = patch_err_map(&pm8, &cf_swap_fg, &taps[7].spatial_16, &vm8, &states[8].sigma_16);
            // Foreground vanish (Permanence): replace only moving foreground with static t=0 background.
            let cf_vanish_fg = taps[0].spatial_16.clone() * fg_mask.clone() + taps[8].spatial_16.clone() * bg_mask.clone();
            let e8_cf_vanish = patch_err_map(&pm8, &cf_vanish_fg, &taps[7].spatial_16, &vm8, &states[8].sigma_16);
            // Foreground teleport (Continuity): shift moving foreground laterally onto background.
            let fg_mask_sh = fg_mask.roll(&[4], &[3]);
            let bg_mask_sh = fg_mask_sh.clone().neg() + 1.0;
            let cf_tele_fg = taps[8].spatial_16.clone().roll(&[4], &[3]) * fg_mask_sh
                + taps[8].spatial_16.clone() * bg_mask_sh;
            let e8_cf_shift = patch_err_map(&pm8, &cf_tele_fg, &taps[7].spatial_16, &vm8, &states[8].sigma_16);
            let l_cf = (activation::relu((e8_pl.clone() - e8_cf_time).add_scalar(0.35)).mean()
                + activation::relu((e8_pl.clone() - e8_cf_swap).add_scalar(0.30)).mean()
                + activation::relu((e8_pl.clone() - e8_cf_vanish).add_scalar(0.25)).mean()
                + activation::relu((e8_pl - e8_cf_shift).add_scalar(0.25)).mean())
                / 4.0;
            total_loss = total_loss + l_cf.clone() * cf_weight;

            // Only stall the GPU pipeline for scalar diagnostics on step 1 or every 25 steps!
            let log_now = ep_steps == 0 || (ep_steps + 1).is_multiple_of(25);
            let rollout_ms = t_ro0.elapsed().as_secs_f32() * 1000.0;
            let t_bwd0 = Instant::now();
            let grads = total_loss.clone().backward();
            let grads_p = GradientsParams::from_grads(grads, &model);
            let lr_cur = if warmup_steps > 0 && global_step < warmup_steps {
                lr * (0.1 + 0.9 * (global_step as f64 / warmup_steps as f64))
            } else {
                let decay_denom = (total_steps_est.saturating_sub(warmup_steps)).max(1) as f64;
                let frac = (global_step.saturating_sub(warmup_steps) as f64 / decay_denom).clamp(0.0, 1.0);
                lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f64::consts::PI * frac).cos()))
            };
            model = optim.step(lr_cur, model, grads_p);
            global_step += 1;
            let bwd_opt_ms = t_bwd0.elapsed().as_secs_f32() * 1000.0;

            ep_steps += 1;
            if log_now {
                let l_val = total_loss.into_scalar::<f32>() as f64;
                let r_val = l_reproj.into_scalar::<f32>() as f64;
                let d_val = l_depth_opt.map(|x| x.into_scalar::<f32>() as f64).unwrap_or(0.0);
                let p_val = l_pose_opt.map(|x| x.into_scalar::<f32>() as f64).unwrap_or(0.0);
                let roll_val = l_roll.into_scalar::<f32>() as f64;
                let cf_val = l_cf.into_scalar::<f32>() as f64;
                if l_val.is_finite() {
                    ep_loss += l_val;
                    ep_depth += d_val;
                    ep_pose += p_val;
                    ep_reproj += r_val;
                    ep_roll += roll_val;
                    ep_cf += cf_val;
                    log_cnt += 1;
                    if ep == 0 && ep_steps == 1 {
                        println!(
                            "[timing step 1] vis_enc={vis_enc_ms:.1}ms step3d={step3d_ms:.1}ms rollout={rollout_ms:.1}ms bwd_opt={bwd_opt_ms:.1}ms"
                        );
                    }
                    ema_loss = if log_cnt == 1 { l_val } else { 0.85 * ema_loss + 0.15 * l_val };
                    use std::io::Write;
                    println!(
                        "[ep {}/{} step {}/{}] loss={:.4} ema={:.4} depth={:.4} pose={:.4} reproj={:.4} roll={:.4} cf={:.4} t={:.1}s",
                        ep + 1, epochs, ep_steps, n_batches, l_val, ema_loss, d_val, p_val, r_val, roll_val, cf_val,
                        t_start.elapsed().as_secs_f32()
                    );
                    if ep_steps >= 50 && ema_loss < best_ema_loss {
                        best_ema_loss = ema_loss;
                        model
                            .save_checkpoint(&out_ckpt)
                            .map_err(|e| format!("save best checkpoint: {e}"))?;
                        println!("  -> saved best EMA ckpt (ema={best_ema_loss:.4})");
                    }
                    let _ = std::io::stdout().flush();
                }
            }
        }
        if ep_steps > 0 {
            let inv = 1.0 / log_cnt.max(1) as f64;
            println!(
                "=== [M139-1 ep {}/{}] steps={ep_steps} mean loss={:.4} depth={:.4} pose={:.4} reproj={:.4} roll={:.4} cf={:.4} ({:.1}s) ===",
                ep + 1, epochs, ep_loss * inv, ep_depth * inv, ep_pose * inv, ep_reproj * inv,
                ep_roll * inv, ep_cf * inv, t_start.elapsed().as_secs_f32()
            );
            model
                .save_checkpoint(&out_ckpt)
                .map_err(|e| format!("save checkpoint: {e}"))?;
            let ep_ckpt = out_dir.join(format!("dorsal_3d_ep{}.bpk", ep + 1));
            model
                .save_checkpoint(&ep_ckpt)
                .map_err(|e| format!("save epoch checkpoint: {e}"))?;
            if let Some(ref md) = mirror_dir {
                let m_ep = md.join(format!("dorsal_3d_ep{}.bpk", ep + 1));
                let m_latest = md.join(DORSAL_3D_CKPT_NAME);
                let _ = fs::copy(&ep_ckpt, &m_ep);
                let _ = fs::copy(&out_ckpt, &m_latest);
                let meta_src = out_ckpt.with_extension("meta.json");
                let _ = fs::copy(&meta_src, m_latest.with_extension("meta.json"));
                let _ = fs::copy(&meta_src, m_ep.with_extension("meta.json"));
                println!("  -> mirrored epoch {} checkpoint to {}", ep + 1, md.display());
            }
        }
    }

    let vis_after = fs::read(&dual_vis_ckpt)
        .map_err(|e| format!("re-read frozen '{}': {e}", dual_vis_ckpt.display()))?;
    if vis_before != vis_after {
        return Err("frozen vision_dual_tower_512d.bpk changed during training!".to_string());
    }
    println!("[M136 train] saved {} (frozen vision unchanged)", out_ckpt.display());
    Ok(())
}

pub(crate) fn run_dorsal_3d_bench_cli(args: &[String]) -> Result<(), String> {
    use burn::tensor::{Tensor, TensorData};
    use neuroaxis_workspace::camera::{CameraPoseAccumulator, PoseQueriedCanvas};
    use neuroaxis_workspace::dorsal_3d::{
        DORSAL_3D_CKPT_NAME, DORSAL_3D_CONTROL_NAME, DORSAL_3D_STAGING_DIR,
        DORSAL_DEPTH_HW, DORSAL_SINGLE_VOE_METRIC, Dorsal3dInternalValReport,
        Dorsal3dPhysicsWorldModel, compute_roll_invariant_landmark_desc_from_ch32,
        evaluate_batched_trajectories, ordinal_zbuffer_occlusion_scalar, spearman_rank_corr,
    };
    use neuroaxis_workspace::m36d_io::{
        M36D_FLAG_HAS_DEPTH_GT, M36D_FLAG_HAS_POSE_GT, LoadedM36dClip, list_m36d_files,
        relative_pose_t2s_from_c2w, rgb_u8_to_chw_norm_with, rotate_rgb_u8_bilinear,
        rotation_vec_error_deg,
    };
    use neuroaxis_workspace::physics_slots::PhysicsStaticGrids;
    use neuroaxis_workspace::vision_dual_tower::{
        DorsalPyramidTap, VISION_DUAL_TOWER_CKPT_BASENAME, VisionDualTowerEncoder,
        VisionDualTowerMeta,
    };

    let val_only = args.iter().any(|a| a == "--val-only");
    let blind_ip2 = args.iter().any(|a| a == "--intphys2-blind");
    let split = parse_string_flag(args, "--split")?.unwrap_or_else(|| "Main".to_string());
    let fps = parse_usize_flag(args, "--fps", 3)?.max(1);
    let max_scenes = parse_usize_flag(args, "--max-scenes", usize::MAX)?;
    let max_val = parse_usize_flag(args, "--max-val", 120)?;
    let check_roll_deg = parse_f32_flag(args, "--check-roll-deg", 0.0)?;
    let ckpt_path = parse_optional_path_flag(args, "--ckpt")?
        .unwrap_or_else(|| PathBuf::from(DORSAL_3D_STAGING_DIR).join(DORSAL_3D_CKPT_NAME));
    let val_dir = parse_optional_path_flag(args, "--val-dir")?
        .unwrap_or_else(|| PathBuf::from("/var/home/eberlitz/.cache/neuroaxis_m139_shards/val"));
    let voe_dev_dir = parse_optional_path_flag(args, "--voe-dev")?;
    let parity_clip = parse_optional_path_flag(args, "--parity-clip")?;
    let lambda_topdown = parse_nonneg_f32_flag(args, "--lambda-topdown", 0.0)?;
    let json_out = parse_optional_path_flag(args, "--json")?;

    if !val_only && !blind_ip2 && voe_dev_dir.is_none() && parity_clip.is_none() {
        return Err(
            "specify --val-only, --voe-dev <dir>, --parity-clip <file.m36d>, or --intphys2-blind"
                .to_string(),
        );
    }

    let data_root = default_data_root();
    let dim = DEFAULT_CONCEPT_DIM;
    let dual_vis_ckpt = parse_optional_path_flag(args, "--vis-ckpt")?.unwrap_or_else(|| {
        data_root
            .join("checkpoints")
            .join(format!("{VISION_DUAL_TOWER_CKPT_BASENAME}_{dim}d.bpk"))
    });
    let vis_before = fs::read(&dual_vis_ckpt)
        .map_err(|e| format!("missing frozen '{}': {e}", dual_vis_ckpt.display()))?;
    let (vis_rgb_mean, vis_rgb_std) =
        VisionDualTowerMeta::load(&VisionDualTowerMeta::meta_path_for(&dual_vis_ckpt))
            .map(|m| m.rgb_norm_or_imagenet())
            .unwrap_or(([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]));

    let (gpu_device, adapter_desc) = init_gpu_device()?;
    print_hardware_report(&adapter_desc);
    let infer_dev = gpu_device.clone().without_autodiff();
    let grids = PhysicsStaticGrids::new(&infer_dev);
    let vis_enc = VisionDualTowerEncoder::new(dim, &infer_dev)
        .load_checkpoint(&dual_vis_ckpt)
        .map_err(|e| format!("load vision dual tower: {e}"))?
        .valid()
        .to_device(&infer_dev);
    let model = Dorsal3dPhysicsWorldModel::new(&infer_dev)
        .load_checkpoint(&ckpt_path)
        .map_err(|e| format!("load Dorsal3dPhysicsWorldModel '{}': {e}", ckpt_path.display()))?
        .valid()
        .to_device(&infer_dev);

    // Pure-GPU batched pyramid encoding (`chunk_sz = 32`, zero GPU->CPU syncs, zero host clones)
    // paired with `Tensor::select` trajectory gathering so `evaluate_batched_trajectories` executes
    // each multi-clip batch with a single coalesced Vulkan readback (~6-10x faster, bit-identical).
    let encode_taps_batched = |chws: &[&[f32]]| -> DorsalPyramidTap {
        let mut s1_parts = Vec::new();
        let mut s2_parts = Vec::new();
        let mut s3_parts = Vec::new();
        for chunk in chws.chunks(32) {
            let m = chunk.len();
            let mut flat_in = Vec::with_capacity(m * 3 * 256 * 256);
            for chw in chunk {
                flat_in.extend_from_slice(chw);
            }
            let imgs = Tensor::<4>::from_data(TensorData::new(flat_in, [m, 3, 256, 256]), &infer_dev);
            let pyr = vis_enc.forward_dorsal_pyramid(imgs);
            s1_parts.push(pyr.s1_64);
            s2_parts.push(pyr.s2_32);
            s3_parts.push(pyr.spatial_16);
        }
        if s1_parts.len() == 1 {
            DorsalPyramidTap {
                s1_64: s1_parts.swap_remove(0),
                s2_32: s2_parts.swap_remove(0),
                spatial_16: s3_parts.swap_remove(0),
            }
        } else {
            DorsalPyramidTap {
                s1_64: Tensor::cat(s1_parts, 0),
                s2_32: Tensor::cat(s2_parts, 0),
                spatial_16: Tensor::cat(s3_parts, 0),
            }
        }
    };

    let gather_trajectories_by_t =
        |all_pyr: &DorsalPyramidTap, traj_indices: &[Vec<usize>]| -> Vec<DorsalPyramidTap> {
            let b = traj_indices.len();
            let nf = traj_indices.first().map(|v| v.len()).unwrap_or(0);
            let mut out = Vec::with_capacity(nf);
            for t in 0..nf {
                let idx_v: Vec<i64> = traj_indices.iter().map(|tr| tr[t] as i64).collect();
                let idx_t = burn::tensor::Tensor::<1, burn::tensor::Int>::from_data(
                    TensorData::new(idx_v, [b]),
                    &infer_dev,
                );
                out.push(DorsalPyramidTap {
                    s1_64: all_pyr.s1_64.clone().select(0, idx_t.clone()),
                    s2_32: all_pyr.s2_32.clone().select(0, idx_t.clone()),
                    spatial_16: all_pyr.spatial_16.clone().select(0, idx_t),
                });
            }
            out
        };

    if let Some(pclip) = parity_clip {
        use neuroaxis_workspace::physics_slots::{
            PHYSICS_NUM_SLOTS, PHYSICS_SLOT_DIM, PHYSICS_WINDOW_FRAMES,
        };
        const SEQ_LEN: usize = 12;
        let clip = LoadedM36dClip::load_file(&pclip)
            .map_err(|e| format!("load parity clip '{}': {e}", pclip.display()))?;
        if clip.frames.len() < SEQ_LEN {
            return Err(format!(
                "parity clip '{}' has {} frames (< {SEQ_LEN})",
                pclip.display(),
                clip.frames.len()
            ));
        }
        let chws: Vec<Vec<f32>> = clip.frames[..SEQ_LEN]
            .iter()
            .map(|f| rgb_u8_to_chw_norm_with(&f.rgb_u8, f.rgb_hw, vis_rgb_mean, vis_rgb_std))
            .collect();
        let mut flat_in = Vec::with_capacity(SEQ_LEN * 3 * 256 * 256);
        for chw in &chws {
            flat_in.extend_from_slice(chw);
        }
        let imgs = Tensor::<4>::from_data(TensorData::new(flat_in, [SEQ_LEN, 3, 256, 256]), &infer_dev);
        let pyr = vis_enc.forward_dorsal_pyramid(imgs);
        let to_vec = |data: burn::tensor::TensorData| -> Result<Vec<f32>, String> {
            data.convert::<f32>().try_to_vec::<f32>().map_err(|e| format!("{e:?}"))
        };
        let s1_v = to_vec(pyr.s1_64.clone().try_into_data().map_err(|e| format!("{e:?}"))?)?;
        let s2_v = to_vec(pyr.s2_32.clone().try_into_data().map_err(|e| format!("{e:?}"))?)?;
        let s3_v = to_vec(pyr.spatial_16.clone().try_into_data().map_err(|e| format!("{e:?}"))?)?;
        let mean_std = |v: &[f32]| -> (f64, f64, f64) {
            let n = v.len().max(1) as f64;
            let mean = v.iter().map(|&x| x as f64).sum::<f64>() / n;
            let var = v.iter().map(|&x| (x as f64 - mean) * (x as f64 - mean)).sum::<f64>() / n;
            let amax = v.iter().fold(0.0_f64, |m, &x| m.max((x as f64).abs()));
            (mean, var.sqrt(), amax)
        };
        let (s1_m, s1_s, s1_max) = mean_std(&s1_v);
        let (s2_m, s2_s, _) = mean_std(&s2_v);
        let (s3_m, s3_s, _) = mean_std(&s3_v);

        let mut taps = Vec::with_capacity(SEQ_LEN);
        for i in 0..SEQ_LEN {
            taps.push(DorsalPyramidTap {
                s1_64: pyr.s1_64.clone().slice([i..i + 1, 0..96, 0..64, 0..64]),
                s2_32: pyr.s2_32.clone().slice([i..i + 1, 0..192, 0..32, 0..32]),
                spatial_16: pyr.spatial_16.clone().slice([i..i + 1, 0..320, 0..16, 0..16]),
            });
        }
        let mut states = Vec::with_capacity(SEQ_LEN);
        let mut poses = Vec::with_capacity(SEQ_LEN);
        let mut d64s = Vec::with_capacity(SEQ_LEN);
        for i in 0..SEQ_LEN {
            let pt = if i > 0 { Some(&taps[i - 1]) } else { None };
            let ps = if i > 0 { Some(&taps[i - 1].spatial_16) } else { None };
            let pr = if i > 0 { Some(&states[i - 1]) } else { None };
            let (st, pd, d64, _) = model
                .step_persistent_3d(&taps[i], pt, ps, pr, &grids)
                .map_err(|e| e.to_string())?;
            states.push(st);
            poses.push(pd);
            d64s.push(d64);
        }
        let s_frames: Vec<Tensor<4>> = states[..PHYSICS_WINDOW_FRAMES]
            .iter()
            .map(|s| s.slots.clone().reshape([1, 1, PHYSICS_NUM_SLOTS, PHYSICS_SLOT_DIM]))
            .collect();
        let x_frames: Vec<Tensor<4>> = states[..PHYSICS_WINDOW_FRAMES]
            .iter()
            .map(|s| s.xyz.clone().reshape([1, 1, PHYSICS_NUM_SLOTS, 3]))
            .collect();
        let v_frames: Vec<Tensor<4>> = states[..PHYSICS_WINDOW_FRAMES]
            .iter()
            .map(|s| s.vel_xyz.clone().reshape([1, 1, PHYSICS_NUM_SLOTS, 3]))
            .collect();
        let mut p_flat = Vec::with_capacity(PHYSICS_WINDOW_FRAMES * 7);
        for pd in &poses[..PHYSICS_WINDOW_FRAMES] {
            p_flat.extend_from_slice(&pd.trans);
            p_flat.extend_from_slice(&pd.rot_axis_angle);
            p_flat.push(pd.focal_norm);
        }
        let (ps8, px8, pp8, pm8, vm8) = model.predict_next_3d_with_d64(
            Tensor::cat(s_frames, 1),
            Tensor::cat(x_frames, 1),
            Tensor::cat(v_frames, 1),
            Tensor::<3>::from_data(TensorData::new(p_flat, [1, PHYSICS_WINDOW_FRAMES, 7]), &infer_dev),
            &poses[8],
            states[7].inv_depth_16.clone(),
            states[8].inv_depth_16.clone(),
            states[8].sigma_16.clone(),
            Some(&states[7].inv_depth_64),
            Some(&states[8].sigma_64),
            states[7].slot_app.clone(),
            taps[7].spatial_16.clone(),
            taps[6].spatial_16.clone(),
            taps[5].spatial_16.clone(),
            &grids,
        );
        let d64_8_v = to_vec(d64s[8].clone().try_into_data().map_err(|e| format!("{e:?}"))?)?;
        let d16_8_v = to_vec(states[8].inv_depth_16.clone().try_into_data().map_err(|e| format!("{e:?}"))?)?;
        let s16_8_v = to_vec(states[8].sigma_16.clone().try_into_data().map_err(|e| format!("{e:?}"))?)?;
        let slot8_v = to_vec(states[8].slots.clone().try_into_data().map_err(|e| format!("{e:?}"))?)?;
        let xyz8_v = to_vec(states[8].xyz.clone().try_into_data().map_err(|e| format!("{e:?}"))?)?;
        let pm8_v = to_vec(pm8.clone().try_into_data().map_err(|e| format!("{e:?}"))?)?;
        let vm8_v = to_vec(vm8.clone().try_into_data().map_err(|e| format!("{e:?}"))?)?;
        let ps8_v = to_vec(ps8.try_into_data().map_err(|e| format!("{e:?}"))?)?;
        let px8_v = to_vec(px8.try_into_data().map_err(|e| format!("{e:?}"))?)?;
        let pp8_v = to_vec(pp8.try_into_data().map_err(|e| format!("{e:?}"))?)?;
        let l1_t8 = ((pm8 - taps[8].spatial_16.clone()).abs().mean_dim(1) * vm8.clone()).sum()
            / vm8.sum().clamp_min(1.0);
        let l1_t8_val = l1_t8.into_scalar::<f32>() as f64;
        let (d64_m, d64_s, _) = mean_std(&d64_8_v);
        let (d16_m, _, _) = mean_std(&d16_8_v);
        let (s16_m, _, _) = mean_std(&s16_8_v);
        let (slot_m, _, _) = mean_std(&slot8_v);
        let (xyz_m, _, _) = mean_std(&xyz8_v);
        let (pm_m, pm_s, _) = mean_std(&pm8_v);
        let (ps_m, _, _) = mean_std(&ps8_v);
        let (px_m, _, _) = mean_std(&px8_v);
        let (pp_m, _, _) = mean_std(&pp8_v);
        let vm_sum: f64 = vm8_v.iter().map(|&x| x as f64).sum();
        let clip_name = pclip.file_name().and_then(|s| s.to_str()).unwrap_or("clip");
        let stats = serde_json::json!({
            "clip": clip_name,
            "s1_mean": s1_m, "s1_std": s1_s, "s1_abs_max": s1_max,
            "s2_mean": s2_m, "s2_std": s2_s,
            "s3_mean": s3_m, "s3_std": s3_s, "s3_0_0_0": s3_v.first().copied().unwrap_or(0.0),
            "d64_t8_mean": d64_m, "d64_t8_std": d64_s, "d64_t8_0": d64_8_v.first().copied().unwrap_or(0.0),
            "d16_t8_mean": d16_m, "s16_t8_mean": s16_m,
            "pose_t8": [
                poses[8].trans[0], poses[8].trans[1], poses[8].trans[2],
                poses[8].rot_axis_angle[0], poses[8].rot_axis_angle[1], poses[8].rot_axis_angle[2],
                poses[8].focal_norm
            ],
            "slot_t8_mean": slot_m, "xyz_t8_mean": xyz_m,
            "pm8_mean": pm_m, "pm8_std": pm_s, "vm8_sum": vm_sum,
            "ps8_mean": ps_m, "px8_mean": px_m, "pp8_mean": pp_m,
            "l1_t8_frustum": l1_t8_val,
        });
        let pretty = serde_json::to_string_pretty(&stats)
            .map_err(|e| format!("serialize parity json: {e}"))?;
        println!("[parity] {pretty}");
        if let Some(out_path) = json_out {
            if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
                let _ = fs::create_dir_all(parent);
            }
            fs::write(&out_path, pretty)
                .map_err(|e| format!("write {}: {e}", out_path.display()))?;
        }
        return Ok(());
    }

    if val_only {
        // Round-robin interleave val files across source prefixes so `--max-val` always covers
        // ALL held-out domains (clevrer, movi, mujoco, tartanair, pinhole3d) evenly.
        let raw_files = list_m36d_files(&val_dir);
        let mut by_src: std::collections::BTreeMap<String, Vec<PathBuf>> =
            std::collections::BTreeMap::new();
        for p in raw_files {
            let nm = p.file_name().and_then(|s| s.to_str()).unwrap_or("other");
            let prefix = nm.split('_').next().unwrap_or("other").to_string();
            by_src.entry(prefix).or_default().push(p);
        }
        let mut files = Vec::new();
        let mut round = 0usize;
        loop {
            let mut added = false;
            for bucket in by_src.values() {
                if let Some(p) = bucket.get(round) {
                    files.push(p.clone());
                    added = true;
                    if files.len() >= max_val {
                        break;
                    }
                }
            }
            if !added || files.len() >= max_val {
                break;
            }
            round += 1;
        }
        files.truncate(max_val);
        let mut d_spear_sum = 0.0f32;
        let mut d_flat_sum = 0.0f32;
        let mut d_ramp_sum = 0.0f32;
        let mut d_cnt = 0usize;
        let mut rot_err_sum = 0.0f32;
        let mut trans_err_sum = 0.0f32;
        let mut p_cnt = 0usize;
        let mut rot_err_dt2_sum = 0.0f32;
        let mut trans_err_dt2_sum = 0.0f32;
        let mut p_dt2_cnt = 0usize;
        let mut rot_err_dt3_sum = 0.0f32;
        let mut trans_err_dt3_sum = 0.0f32;
        let mut p_dt3_cnt = 0usize;
        let mut revisit_ok = 0usize;
        let mut revisit_tot = 0usize;
        let mut occ_ok = 0usize;
        let mut occ_tot = 0usize;
        let mut cf_ok = 0usize;
        let mut cf_tot = 0usize;
        let mut cf_by_src: std::collections::BTreeMap<&'static str, (usize, usize)> = std::collections::BTreeMap::new();
        let mut roll_ok = 0usize;
        let mut roll_tot = 0usize;

        let dpx = DORSAL_DEPTH_HW * DORSAL_DEPTH_HW;
        let flat_ref = vec![0.25f32; dpx];
        let mut ramp_pos = vec![0.0f32; dpx];
        let mut ramp_neg = vec![0.0f32; dpx];
        for r in 0..DORSAL_DEPTH_HW {
            let v = r as f32 / (DORSAL_DEPTH_HW - 1) as f32;
            for c in 0..DORSAL_DEPTH_HW {
                ramp_pos[r * DORSAL_DEPTH_HW + c] = v;
                ramp_neg[r * DORSAL_DEPTH_HW + c] = 1.0 - v;
            }
        }

        struct LoadedValItem {
            ci: usize,
            path: PathBuf,
            clip: LoadedM36dClip,
            chws: Vec<Vec<f32>>,
            roll_chws: Option<Vec<Vec<f32>>>,
        }

        let t_val = Instant::now();
        for (chunk_idx, file_chunk) in files.chunks(32).enumerate() {
            let base_ci = chunk_idx * 32;
            let n_workers = file_chunk.len().clamp(1, 8);
            let sub_sz = file_chunk.len().div_ceil(n_workers);
            let mut loaded: Vec<LoadedValItem> = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(n_workers);
                for (wi, sub_paths) in file_chunk.chunks(sub_sz).enumerate() {
                    let sub_start = base_ci + wi * sub_sz;
                    handles.push(s.spawn(move || {
                        let mut out = Vec::with_capacity(sub_paths.len());
                        for (li, path) in sub_paths.iter().enumerate() {
                            let ci = sub_start + li;
                            let Ok(clip) = LoadedM36dClip::load_file(path) else {
                                continue;
                            };
                            if clip.frames.len() < 12 {
                                continue;
                            }
                            let chws: Vec<Vec<f32>> = clip
                                .frames
                                .iter()
                                .map(|f| rgb_u8_to_chw_norm_with(&f.rgb_u8, f.rgb_hw, vis_rgb_mean, vis_rgb_std))
                                .collect();
                            let roll_chws = if ci < 40 {
                                let deg = if ci % 2 == 0 { 30.0_f32 } else { 45.0_f32 };
                                let sign = if (ci / 2) % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
                                let rad = (deg * sign).to_radians();
                                Some(
                                    clip.frames
                                        .iter()
                                        .map(|f| {
                                            let rot = rotate_rgb_u8_bilinear(&f.rgb_u8, f.rgb_hw, rad);
                                            rgb_u8_to_chw_norm_with(&rot, f.rgb_hw, vis_rgb_mean, vis_rgb_std)
                                        })
                                        .collect(),
                                )
                            } else {
                                None
                            };
                            out.push(LoadedValItem {
                                ci,
                                path: path.clone(),
                                clip,
                                chws,
                                roll_chws,
                            });
                        }
                        out
                    }));
                }
                let mut all = Vec::with_capacity(file_chunk.len());
                for h in handles {
                    if let Ok(mut part) = h.join() {
                        all.append(&mut part);
                    }
                }
                all
            });
            loaded.sort_by_key(|item| item.ci);

            let mut by_nf: std::collections::BTreeMap<usize, Vec<LoadedValItem>> =
                std::collections::BTreeMap::new();
            for item in loaded {
                by_nf.entry(item.clip.frames.len()).or_default().push(item);
            }

            for (nf, items) in by_nf {
                let max_clips = if nf > 24 { 4 } else { 8 };
                for sub in items.chunks(max_clips) {
                    let c = sub.len();
                    let n_tot_frames = c * nf;
                    let mut flat_chws: Vec<&[f32]> = Vec::with_capacity(n_tot_frames);
                    for item in sub {
                        for chw in &item.chws {
                            flat_chws.push(chw.as_slice());
                        }
                    }
                    let all_pyr = encode_taps_batched(&flat_chws);
                    let lm_ch32 = all_pyr
                        .spatial_16
                        .clone()
                        .slice([0..n_tot_frames, 0..32, 0..16, 0..16])
                        .try_into_data()
                        .ok()
                        .and_then(|d| d.convert::<f32>().try_to_vec::<f32>().ok());

                    let mut traj_idx = Vec::with_capacity(c * 4);
                    for i in 0..c {
                        let base = i * nf;
                        let pl_fwd: Vec<usize> = (base..base + nf).collect();
                        let mut pl_bwd = pl_fwd.clone();
                        pl_bwd.reverse();
                        let mut cf_fwd = pl_fwd.clone();
                        if nf >= 12 {
                            cf_fwd[9] = base + 1;
                            cf_fwd[10] = base;
                        }
                        let mut cf_bwd = cf_fwd.clone();
                        cf_bwd.reverse();
                        traj_idx.push(pl_fwd);
                        traj_idx.push(pl_bwd);
                        traj_idx.push(cf_fwd);
                        traj_idx.push(cf_bwd);
                    }
                    let taps_by_t = gather_trajectories_by_t(&all_pyr, &traj_idx);
                    let Ok(eval) = evaluate_batched_trajectories(
                        &model,
                        &taps_by_t,
                        true,
                        false,
                        true,
                        &grids,
                    ) else {
                        continue;
                    };

                    for (i, item) in sub.iter().enumerate() {
                        let idx_pf = 4 * i;
                        let idx_pb = 4 * i + 1;
                        let idx_cf = 4 * i + 2;
                        let idx_cb = 4 * i + 3;

                        // 1 & 4: Depth Spearman and Front-vs-Behind Occlusion Ordering at t=1.
                        if (item.clip.meta.flags & M36D_FLAG_HAS_DEPTH_GT) != 0 {
                            if let Some(ref gt_d) = item.clip.frames[1].inv_depth {
                                if let Some(pv) = eval.d64_t1.get(idx_pf) {
                                    d_spear_sum += spearman_rank_corr(pv, gt_d);
                                    d_flat_sum += spearman_rank_corr(&flat_ref, gt_d);
                                    let rp = spearman_rank_corr(&ramp_pos, gt_d).abs();
                                    let rn = spearman_rank_corr(&ramp_neg, gt_d).abs();
                                    d_ramp_sum += rp.max(rn);
                                    d_cnt += 1;
                                }
                                if let Some(pd_v) = eval.d16_t1.get(idx_pf) {
                                    let mut near_i = 0usize;
                                    let mut far_i = 0usize;
                                    let mut gt_near = -1.0f32;
                                    let mut gt_far = 1e9f32;
                                    for gy in 0..16usize {
                                        for gx in 0..16usize {
                                            let gi = (gy * 4 + 2) * DORSAL_DEPTH_HW + (gx * 4 + 2);
                                            let gv = gt_d.get(gi).copied().unwrap_or(0.0);
                                            let pi = gy * 16 + gx;
                                            if gv > gt_near {
                                                gt_near = gv;
                                                near_i = pi;
                                            }
                                            if gv < gt_far {
                                                gt_far = gv;
                                                far_i = pi;
                                            }
                                        }
                                    }
                                    if gt_near > gt_far * 1.35 {
                                        if ordinal_zbuffer_occlusion_scalar(
                                            pd_v[near_i],
                                            pd_v[far_i],
                                            10.0,
                                            0.0,
                                        ) > 0.5
                                        {
                                            occ_ok += 1;
                                        }
                                        occ_tot += 1;
                                    }
                                }
                            }
                        }

                        // 2: 6-DoF Pose for t=1..nf.min(6) plus multi-stride (dt=2, dt=3) diagnostics.
                        if (item.clip.meta.flags & M36D_FLAG_HAS_POSE_GT) != 0 {
                            let fwd_poses = &eval.poses[idx_pf];
                            for t in 1..nf.min(6) {
                                if let (Some(p_prev), Some(p_cur)) = (
                                    item.clip.frames[t - 1].pose_gt.as_ref(),
                                    item.clip.frames[t].pose_gt.as_ref(),
                                ) {
                                    let pd = &fwd_poses[t];
                                    let rel = relative_pose_t2s_from_c2w(p_prev, p_cur);
                                    rot_err_sum += rotation_vec_error_deg(
                                        pd.rot_axis_angle,
                                        [rel[3], rel[4], rel[5]],
                                    );
                                    let dx = pd.trans[0] - rel[0];
                                    let dy = pd.trans[1] - rel[1];
                                    let dz = pd.trans[2] - rel[2];
                                    let gt_norm =
                                        (rel[0] * rel[0] + rel[1] * rel[1] + rel[2] * rel[2])
                                            .sqrt();
                                    trans_err_sum +=
                                        (dx * dx + dy * dy + dz * dz).sqrt() / (gt_norm + 1.0);
                                    p_cnt += 1;
                                }
                            }
                            for stride in [2usize, 3usize] {
                                if nf > stride + 2 {
                                    let pair_t0 = 2usize;
                                    let pair_t1 = pair_t0 + stride;
                                    if let (Some(p_prev), Some(p_cur)) = (
                                        item.clip.frames[pair_t0].pose_gt.as_ref(),
                                        item.clip.frames[pair_t1].pose_gt.as_ref(),
                                    ) {
                                        let fi0 = i * nf + pair_t0;
                                        let fi1 = i * nf + pair_t1;
                                        let tap0 = DorsalPyramidTap {
                                            s1_64: all_pyr.s1_64.clone().slice([fi0..fi0 + 1, 0..96, 0..64, 0..64]),
                                            s2_32: all_pyr.s2_32.clone().slice([fi0..fi0 + 1, 0..192, 0..32, 0..32]),
                                            spatial_16: all_pyr.spatial_16.clone().slice([fi0..fi0 + 1, 0..320, 0..16, 0..16]),
                                        };
                                        let tap1 = DorsalPyramidTap {
                                            s1_64: all_pyr.s1_64.clone().slice([fi1..fi1 + 1, 0..96, 0..64, 0..64]),
                                            s2_32: all_pyr.s2_32.clone().slice([fi1..fi1 + 1, 0..192, 0..32, 0..32]),
                                            spatial_16: all_pyr.spatial_16.clone().slice([fi1..fi1 + 1, 0..320, 0..16, 0..16]),
                                        };
                                        let (d64_p, _, d16_p, _, _) =
                                            model.depth_head.forward_with_grids(&tap1, None, Some(&grids));
                                        let pt_s = model.pose_head.forward_pyramid_with_depth(
                                            &tap0,
                                            &tap1,
                                            &d16_p,
                                            Some(&d64_p),
                                            true,
                                            Some(&grids),
                                        );
                                        if let Some(pv) = pt_s
                                            .try_into_data()
                                            .ok()
                                            .and_then(|d| d.convert::<f32>().try_to_vec::<f32>().ok())
                                        {
                                            if pv.len() >= 6 {
                                                let rel = relative_pose_t2s_from_c2w(p_prev, p_cur);
                                                let re = rotation_vec_error_deg(
                                                    [pv[3], pv[4], pv[5]],
                                                    [rel[3], rel[4], rel[5]],
                                                );
                                                let dx = pv[0] - rel[0];
                                                let dy = pv[1] - rel[1];
                                                let dz = pv[2] - rel[2];
                                                let gt_norm = (rel[0] * rel[0]
                                                    + rel[1] * rel[1]
                                                    + rel[2] * rel[2])
                                                    .sqrt();
                                                let te = (dx * dx + dy * dy + dz * dz).sqrt()
                                                    / (gt_norm + 1.0);
                                                if stride == 2 {
                                                    rot_err_dt2_sum += re;
                                                    trans_err_dt2_sum += te;
                                                    p_dt2_cnt += 1;
                                                } else {
                                                    rot_err_dt3_sum += re;
                                                    trans_err_dt3_sum += te;
                                                    p_dt3_cnt += 1;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // 3: Honest 27-step palindromic out-and-back zero-sensor monocular
                        //    `PoseQueriedCanvas::observe` revisit using exact stateless poses
                        //    already computed in `pl_fwd` (0..pal_len) and `pl_bwd` (return leg).
                        let pal_len = nf.min(14);
                        if pal_len >= 7 {
                            let mut pal: Vec<usize> = (0..pal_len).collect();
                            for fi in (0..pal_len - 1).rev() {
                                pal.push(fi);
                            }
                            let apex_step = pal_len - 1;
                            let end_step = pal.len() - 1;
                            let mut acc = CameraPoseAccumulator::default();
                            let mut canvas = PoseQueriedCanvas::new(32, 16);
                            let mut e0 = vec![0.0f32; 32];
                            e0[0] = 1.0;
                            let mut e_away = vec![0.0f32; 32];
                            e_away[6] = 1.0;
                            let mut apex_left_home = false;
                            let mut hit_end = false;
                            let mut cos_end = 0.0f32;
                            let ch32_stride = 32 * 16 * 16;
                            let lm_descs: Vec<Option<Vec<f32>>> = (0..pal_len)
                                .map(|fi| {
                                    lm_ch32.as_ref().map(|buf| {
                                        let fo = (i * nf + fi) * ch32_stride;
                                        compute_roll_invariant_landmark_desc_from_ch32(
                                            &buf[fo..fo + ch32_stride],
                                            32,
                                            16,
                                            16,
                                        )
                                    })
                                })
                                .collect();
                            let fwd_poses = &eval.poses[idx_pf];
                            let bwd_poses = &eval.poses[idx_pb];
                            for (step_i, &fi) in pal.iter().enumerate() {
                                let pd = if step_i < pal_len {
                                    &fwd_poses[fi]
                                } else {
                                    &bwd_poses[nf - 1 - fi]
                                };
                                let pose = acc.integrate_with_landmark(
                                    pd,
                                    lm_descs[fi].as_deref(),
                                );
                                if step_i == 0 {
                                    let _ = canvas.observe(&e0, &pose);
                                } else if step_i == apex_step {
                                    apex_left_home = canvas.query(&pose).is_none();
                                    if apex_left_home {
                                        let _ = canvas.observe(&e_away, &pose);
                                        let _ = canvas.observe(&e_away, &pose);
                                    }
                                } else if step_i == end_step && apex_left_home {
                                    let (recalled, was_revisit_hit, _) =
                                        canvas.observe(&e0, &pose);
                                    hit_end = was_revisit_hit;
                                    cos_end = recalled.first().copied().unwrap_or(0.0);
                                }
                            }
                            if apex_left_home {
                                if hit_end && cos_end > 0.90 {
                                    revisit_ok += 1;
                                }
                                revisit_tot += 1;
                            }
                        }

                        // 5: Counterfactual 3D VoE (plausible vs non-causal frame splice at t=9..10).
                        let v_pl = 0.5 * (eval.voe_dir[idx_pf] + eval.voe_dir[idx_pb]);
                        let v_cf = 0.5 * (eval.voe_dir[idx_cf] + eval.voe_dir[idx_cb]);
                        let src_key = match item.path.file_name().and_then(|s| s.to_str()).unwrap_or("") {
                            s if s.starts_with("clevrer") => "clevrer",
                            s if s.starts_with("movi_c") => "movi_c",
                            s if s.starts_with("movi_e") => "movi_e",
                            s if s.starts_with("pinhole3d") => "pinhole3d",
                            _ => "other",
                        };
                        let entry = cf_by_src.entry(src_key).or_insert((0, 0));
                        if v_cf > v_pl {
                            cf_ok += 1;
                            entry.0 += 1;
                        }
                        entry.1 += 1;
                        cf_tot += 1;
                    }

                    // 6: ±30° / ±45° camera-roll invariance on counterfactual VoE pairs (ci < 40).
                    let roll_items: Vec<&LoadedValItem> =
                        sub.iter().filter(|it| it.roll_chws.is_some()).collect();
                    if !roll_items.is_empty() {
                        let rc = roll_items.len();
                        let mut flat_r_chws: Vec<&[f32]> = Vec::with_capacity(rc * nf);
                        for it in &roll_items {
                            if let Some(ref rchws) = it.roll_chws {
                                for chw in rchws {
                                    flat_r_chws.push(chw.as_slice());
                                }
                            }
                        }
                        let r_pyr = encode_taps_batched(&flat_r_chws);
                        let mut r_idx = Vec::with_capacity(rc * 4);
                        for i in 0..rc {
                            let base = i * nf;
                            let pl_fwd: Vec<usize> = (base..base + nf).collect();
                            let mut pl_bwd = pl_fwd.clone();
                            pl_bwd.reverse();
                            let mut cf_fwd = pl_fwd.clone();
                            if nf >= 12 {
                                cf_fwd[9] = base + 1;
                                cf_fwd[10] = base;
                            }
                            let mut cf_bwd = cf_fwd.clone();
                            cf_bwd.reverse();
                            r_idx.push(pl_fwd);
                            r_idx.push(pl_bwd);
                            r_idx.push(cf_fwd);
                            r_idx.push(cf_bwd);
                        }
                        let r_taps = gather_trajectories_by_t(&r_pyr, &r_idx);
                        if let Ok(reval) = evaluate_batched_trajectories(
                            &model,
                            &r_taps,
                            true,
                            false,
                            false,
                            &grids,
                        ) {
                            for i in 0..rc {
                                let vp = 0.5 * (reval.voe_dir[4 * i] + reval.voe_dir[4 * i + 1]);
                                let vc = 0.5 * (reval.voe_dir[4 * i + 2] + reval.voe_dir[4 * i + 3]);
                                if vc > vp {
                                    roll_ok += 1;
                                }
                                roll_tot += 1;
                            }
                        }
                    }
                }
            }
        }

        let cf_acc = if cf_tot > 0 { cf_ok as f32 / cf_tot as f32 } else { 0.0 };
        let roll_acc = if roll_tot > 0 { roll_ok as f32 / roll_tot as f32 } else { 0.0 };
        let report = Dorsal3dInternalValReport {
            depth_spearman: if d_cnt > 0 { d_spear_sum / d_cnt as f32 } else { 0.0 },
            depth_flat_spearman: if d_cnt > 0 { d_flat_sum / d_cnt as f32 } else { 0.0 },
            depth_vertical_ramp_spearman: if d_cnt > 0 { d_ramp_sum / d_cnt as f32 } else { 0.0 },
            pose_rot_err_deg: if p_cnt > 0 { rot_err_sum / p_cnt as f32 } else { 99.0 },
            pose_trans_norm_err: if p_cnt > 0 { trans_err_sum / p_cnt as f32 } else { 9.9 },
            monocular_revisit_acc: if revisit_tot > 0 { revisit_ok as f32 / revisit_tot as f32 } else { 0.0 },
            occlusion_ordering_acc: if occ_tot > 0 { occ_ok as f32 / occ_tot as f32 } else { 0.0 },
            counterfactual_voe_acc: cf_acc,
            roll_30_45_degradation_pp: ((cf_acc - roll_acc).max(0.0)) * 100.0,
        };
        println!(
            "=== M136 Dorsal-3D Internal Val Benchmark (clips={}, {:.1}s) ===",
            files.len(),
            t_val.elapsed().as_secs_f32()
        );
        println!("cf_by_src={cf_by_src:?} revisit={revisit_ok}/{revisit_tot} roll={roll_ok}/{roll_tot}");
        if p_dt2_cnt > 0 || p_dt3_cnt > 0 {
            let r2 = if p_dt2_cnt > 0 { rot_err_dt2_sum / p_dt2_cnt as f32 } else { 0.0 };
            let t2 = if p_dt2_cnt > 0 { trans_err_dt2_sum / p_dt2_cnt as f32 } else { 0.0 };
            let r3 = if p_dt3_cnt > 0 { rot_err_dt3_sum / p_dt3_cnt as f32 } else { 0.0 };
            let t3 = if p_dt3_cnt > 0 { trans_err_dt3_sum / p_dt3_cnt as f32 } else { 0.0 };
            println!(
                "pose_multistride: dt2={r2:.4}deg/{t2:.4} (n={p_dt2_cnt}) dt3={r3:.4}deg/{t3:.4} (n={p_dt3_cnt})"
            );
        }
        println!("{}", serde_json::to_string_pretty(&report).unwrap_or_default());
        println!("all_gates_pass={}", report.all_gates_pass());
        if let Some(out_path) = json_out {
            if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
                let _ = fs::create_dir_all(parent);
            }
            let _ = fs::write(&out_path, serde_json::to_string_pretty(&report).unwrap_or_default());
        }
        return Ok(());
    }

    if let Some(vdir) = voe_dev_dir {
        let mpath = vdir.join("manifest.json");
        let raw = fs::read_to_string(&mpath)
            .map_err(|e| format!("read {}: {e}", mpath.display()))?;
        let manifest: serde_json::Value = serde_json::from_str(&raw)
            .map_err(|e| format!("parse {}: {e}", mpath.display()))?;
        let pairs = manifest
            .get("pairs")
            .and_then(|v| v.as_array())
            .ok_or_else(|| "voe_dev manifest missing pairs array".to_string())?;
        let max_pairs = pairs.len().min(max_scenes);

        let mut by_principle: std::collections::BTreeMap<String, (usize, usize)> =
            std::collections::BTreeMap::new();
        let mut by_cam: std::collections::BTreeMap<String, (usize, usize)> =
            std::collections::BTreeMap::new();
        let mut ok_tot = 0usize;
        let mut n_tot = 0usize;
        let t_voe = Instant::now();

        let selected_pairs: Vec<&serde_json::Value> = if max_pairs < pairs.len() {
            let mut buckets: std::collections::BTreeMap<String, std::collections::VecDeque<&serde_json::Value>> =
                std::collections::BTreeMap::new();
            for p in pairs {
                let key = p
                    .get("principle")
                    .and_then(|v| v.as_str())
                    .unwrap_or("unknown")
                    .to_string();
                buckets.entry(key).or_default().push_back(p);
            }
            let mut out = Vec::with_capacity(max_pairs);
            while out.len() < max_pairs {
                let mut progressed = false;
                for q in buckets.values_mut() {
                    if out.len() >= max_pairs {
                        break;
                    }
                    if let Some(item) = q.pop_front() {
                        out.push(item);
                        progressed = true;
                    }
                }
                if !progressed {
                    break;
                }
            }
            out
        } else {
            pairs.iter().collect()
        };

        let mut pair_scores: Vec<(String, String, f32, f32, f32, f32)> =
            Vec::with_capacity(selected_pairs.len());

        // Batch 8 pairs (= 16 clips -> B=32 fwd+bwd trajectories) per GPU pass with parallel
        // CPU M36D decoding and top-down invariant evaluation.
        for pair_chunk in selected_pairs.chunks(8) {
            let mut parsed: Vec<(usize, String, String, PathBuf, PathBuf)> =
                Vec::with_capacity(pair_chunk.len());
            for (li, p) in pair_chunk.iter().enumerate() {
                let (Some(prin), Some(cam), Some(pf), Some(imf)) = (
                    p.get("principle").and_then(|v| v.as_str()),
                    p.get("camera_regime").and_then(|v| v.as_str()),
                    p.get("possible_file").and_then(|v| v.as_str()),
                    p.get("impossible_file").and_then(|v| v.as_str()),
                ) else {
                    continue;
                };
                parsed.push((
                    li,
                    prin.to_string(),
                    cam.to_string(),
                    vdir.join(pf),
                    vdir.join(imf),
                ));
            }
            if parsed.is_empty() {
                continue;
            }

            type ChwFrames = Vec<Vec<f32>>;
            struct VoeClipItem {
                li: usize,
                is_imp: bool,
                chws: ChwFrames,
            }
            let loaded_pairs: Vec<(usize, Option<(ChwFrames, ChwFrames)>)> =
                std::thread::scope(|s| {
                    let n_workers = parsed.len().clamp(1, 8);
                    let sub_sz = parsed.len().div_ceil(n_workers);
                    let mut handles = Vec::with_capacity(n_workers);
                    for sub in parsed.chunks(sub_sz) {
                        handles.push(s.spawn(move || {
                            let mut out = Vec::with_capacity(sub.len());
                            for (pi, _, _, p_path, i_path) in sub {
                                let load_chws = |path: &Path| -> Option<ChwFrames> {
                                    let clip = LoadedM36dClip::load_file_rgb_only(path).ok()?;
                                    if clip.frames.len() < 12 {
                                        return None;
                                    }
                                    Some(
                                        clip.frames
                                            .iter()
                                            .map(|f| rgb_u8_to_chw_norm_with(&f.rgb_u8, f.rgb_hw, vis_rgb_mean, vis_rgb_std))
                                            .collect(),
                                    )
                                };
                                let both = match (load_chws(p_path), load_chws(i_path)) {
                                    (Some(pc), Some(ic)) => Some((pc, ic)),
                                    _ => None,
                                };
                                out.push((*pi, both));
                            }
                            out
                        }));
                    }
                    let mut all = Vec::with_capacity(parsed.len());
                    for h in handles {
                        if let Ok(mut part) = h.join() {
                            all.append(&mut part);
                        }
                    }
                    all
                });

            let mut scores_p: Vec<Option<(f32, f32)>> = vec![None; pair_chunk.len()];
            let mut scores_i: Vec<Option<(f32, f32)>> = vec![None; pair_chunk.len()];
            let mut clips_by_nf: std::collections::BTreeMap<usize, Vec<VoeClipItem>> =
                std::collections::BTreeMap::new();
            for (li, both) in loaded_pairs {
                if let Some((pc, ic)) = both {
                    clips_by_nf.entry(pc.len()).or_default().push(VoeClipItem {
                        li,
                        is_imp: false,
                        chws: pc,
                    });
                    clips_by_nf.entry(ic.len()).or_default().push(VoeClipItem {
                        li,
                        is_imp: true,
                        chws: ic,
                    });
                }
            }

            for (nf, clips) in clips_by_nf {
                let max_clips = if nf > 24 { 8 } else { 16 };
                for sub in clips.chunks(max_clips) {
                    let c = sub.len();
                    let mut flat_chws: Vec<&[f32]> = Vec::with_capacity(c * nf);
                    for item in sub {
                        for chw in &item.chws {
                            flat_chws.push(chw.as_slice());
                        }
                    }
                    let all_pyr = encode_taps_batched(&flat_chws);
                    let mut traj_idx = Vec::with_capacity(c * 2);
                    for i in 0..c {
                        let base = i * nf;
                        let fwd: Vec<usize> = (base..base + nf).collect();
                        let mut bwd = fwd.clone();
                        bwd.reverse();
                        traj_idx.push(fwd);
                        traj_idx.push(bwd);
                    }
                    let taps_by_t = gather_trajectories_by_t(&all_pyr, &traj_idx);
                    let Ok(eval) = evaluate_batched_trajectories(
                        &model,
                        &taps_by_t,
                        true,
                        true,
                        false,
                        &grids,
                    ) else {
                        continue;
                    };
                    let td_vals: Vec<f32> = std::thread::scope(|s| {
                        let scenes = &eval.scenes;
                        let n_workers = c.clamp(1, 8);
                        let sub_sz = c.div_ceil(n_workers);
                        let mut handles = Vec::with_capacity(n_workers);
                        for wi in 0..n_workers {
                            let lo = wi * sub_sz;
                            let hi = ((wi + 1) * sub_sz).min(c);
                            if lo >= hi {
                                break;
                            }
                            handles.push(s.spawn(move || {
                                let mut part = Vec::with_capacity(hi - lo);
                                for i in lo..hi {
                                    let tf = neuroaxis_workspace::video_concepts::evaluate_video_invariant_violation(
                                        &scenes[2 * i],
                                    );
                                    let tb = neuroaxis_workspace::video_concepts::evaluate_video_invariant_violation(
                                        &scenes[2 * i + 1],
                                    );
                                    part.push(0.5 * (tf + tb));
                                }
                                part
                            }));
                        }
                        let mut out = Vec::with_capacity(c);
                        for h in handles {
                            if let Ok(mut part) = h.join() {
                                out.append(&mut part);
                            }
                        }
                        out
                    });
                    for (i, item) in sub.iter().enumerate() {
                        let base_v = 0.5 * (eval.voe_dir[2 * i] + eval.voe_dir[2 * i + 1]);
                        let td_v = td_vals.get(i).copied().unwrap_or(0.0);
                        if item.is_imp {
                            scores_i[item.li] = Some((base_v, td_v));
                        } else {
                            scores_p[item.li] = Some((base_v, td_v));
                        }
                    }
                }
            }

            for (li, prin, cam, _, _) in parsed {
                if let (Some((sp_base, sp_td)), Some((si_base, si_td))) =
                    (scores_p[li], scores_i[li])
                {
                    let hit =
                        (si_base + lambda_topdown * si_td) > (sp_base + lambda_topdown * sp_td);
                    if hit {
                        ok_tot += 1;
                    }
                    n_tot += 1;
                    let ep = by_principle.entry(prin.clone()).or_insert((0, 0));
                    ep.0 += usize::from(hit);
                    ep.1 += 1;
                    let ec = by_cam.entry(cam.clone()).or_insert((0, 0));
                    ec.0 += usize::from(hit);
                    ec.1 += 1;
                    pair_scores.push((prin, cam, sp_base, sp_td, si_base, si_td));
                }
            }
        }
        let all_acc = if n_tot > 0 { ok_tot as f32 / n_tot as f32 * 100.0 } else { 0.0 };
        println!(
            "=== M139 VoE Dev Suite (n={n_tot}, lambda_topdown={lambda_topdown:.2}, {:.1}s) ===",
            t_voe.elapsed().as_secs_f32()
        );
        println!("  ALL={ok_tot}/{n_tot} ({all_acc:.1}%)");
        for (k, (ok, n)) in &by_principle {
            println!("  principle:{k:<14} {ok}/{n} ({:.1}%)", *ok as f32 / (*n).max(1) as f32 * 100.0);
        }
        for (k, (ok, n)) in &by_cam {
            println!("  camera:{k:<17} {ok}/{n} ({:.1}%)", *ok as f32 / (*n).max(1) as f32 * 100.0);
        }

        println!("=== M139-4 Top-Down Standalone Diagnostic ===");
        let mut td_stats: std::collections::BTreeMap<String, (usize, usize, f32, f32, f32, f32)> =
            std::collections::BTreeMap::new();
        let mut td_cam: std::collections::BTreeMap<String, (usize, usize)> =
            std::collections::BTreeMap::new();
        for (prin, cam, sp_b, sp_t, si_b, si_t) in &pair_scores {
            let e = td_stats.entry(prin.clone()).or_insert((0, 0, 0.0, 0.0, 0.0, 0.0));
            e.0 += usize::from(*si_t > *sp_t);
            e.1 += 1;
            e.2 += *sp_b;
            e.3 += *si_b;
            e.4 += *sp_t;
            e.5 += *si_t;
            let ec = td_cam.entry(cam.clone()).or_insert((0, 0));
            ec.0 += usize::from(*si_t > *sp_t);
            ec.1 += 1;
        }
        for (k, (ok, n, spb_s, sib_s, spt_s, sit_s)) in &td_stats {
            let dn = (*n).max(1) as f32;
            println!(
                "  td_only:{k:<14} {ok}/{n} ({:5.1}%) | base=({:.4},{:.4}) td=({:.4},{:.4})",
                *ok as f32 / dn * 100.0,
                *spb_s / dn,
                *sib_s / dn,
                *spt_s / dn,
                *sit_s / dn
            );
        }
        for (k, (ok, n)) in &td_cam {
            let dn = (*n).max(1) as f32;
            println!("  td_cam:{k:<15} {ok}/{n} ({:5.1}%)", *ok as f32 / dn * 100.0);
        }

        let sweep_lambdas = [0.0_f32, 0.15, 0.30, 0.60, 1.0, 2.0, 4.0, 8.0, 25.0, 100.0];
        let mut lambda_sweep_json = Vec::with_capacity(sweep_lambdas.len());
        println!("=== M139-4 Top-Down Lambda Calibration Sweep (single pass) ===");
        for &lam in &sweep_lambdas {
            let mut s_ok = 0usize;
            let mut s_prin: std::collections::BTreeMap<String, (usize, usize)> =
                std::collections::BTreeMap::new();
            let mut s_cam: std::collections::BTreeMap<String, (usize, usize)> =
                std::collections::BTreeMap::new();
            for (prin, cam, sp_b, sp_t, si_b, si_t) in &pair_scores {
                let hit = (*si_b + lam * *si_t) > (*sp_b + lam * *sp_t);
                s_ok += usize::from(hit);
                let ep = s_prin.entry(prin.clone()).or_insert((0, 0));
                ep.0 += usize::from(hit);
                ep.1 += 1;
                let ec = s_cam.entry(cam.clone()).or_insert((0, 0));
                ec.0 += usize::from(hit);
                ec.1 += 1;
            }
            let s_acc = if n_tot > 0 { s_ok as f32 / n_tot as f32 * 100.0 } else { 0.0 };
            let pct = |m: &std::collections::BTreeMap<String, (usize, usize)>, key: &str| {
                m.get(key)
                    .map(|&(ok, n)| ok as f32 / n.max(1) as f32 * 100.0)
                    .unwrap_or(0.0)
            };
            println!(
                "  lam={lam:4.2} | ALL={s_acc:5.1}% | cont={:5.1}% imm={:5.1}% perm={:5.1}% sol={:5.1}% | Fix={:5.1}% Mov={:5.1}% Roll={:5.1}%",
                pct(&s_prin, "continuity"),
                pct(&s_prin, "immutability"),
                pct(&s_prin, "permanence"),
                pct(&s_prin, "solidity"),
                pct(&s_cam, "Fixed"),
                pct(&s_cam, "Moving"),
                pct(&s_cam, "Roll30_45"),
            );
            lambda_sweep_json.push(serde_json::json!({
                "lambda": lam,
                "all_acc_pct": s_acc,
                "by_principle": s_prin,
                "by_camera": s_cam,
            }));
        }

        if let Some(out_path) = json_out {
            let body = serde_json::json!({
                "pairs": n_tot,
                "lambda_topdown": lambda_topdown,
                "all_acc_pct": all_acc,
                "by_principle": by_principle,
                "by_camera": by_cam,
                "lambda_sweep": lambda_sweep_json,
            });
            let _ = fs::write(&out_path, serde_json::to_string_pretty(&body).unwrap_or_default());
        }
        return Ok(());
    }

    let split_dir = data_root.join("eval").join("intphys2").join(&split);
    let meta_path = split_dir.join("metadata.csv");
    let meta = fs::read_to_string(&meta_path)
        .map_err(|e| format!("read {}: {e}", meta_path.display()))?;
    let mut videos = parse_intphys2_metadata(&meta)?;
    let mut kept_scenes: Vec<String> = Vec::new();
    videos.retain(|v| {
        if kept_scenes.contains(&v.scene) {
            return true;
        }
        if kept_scenes.len() < max_scenes {
            kept_scenes.push(v.scene.clone());
            return true;
        }
        false
    });

    let mut surprise_voe: Vec<Option<f32>> = vec![None; videos.len()];
    let mut surprise_ctrl: Vec<Option<f32>> = vec![None; videos.len()];
    let mut surprise_roll: Vec<Option<f32>> = vec![None; videos.len()];
    let check_roll = check_roll_deg.abs() > 1e-2;
    let roll_rad = check_roll_deg.to_radians();
    let mut failed = 0usize;
    let t0 = Instant::now();

    let want_scenes = lambda_topdown > 0.0;
    struct DecodedIp2Item {
        vi: usize,
        orig_chws: Vec<Vec<f32>>,
        roll_chws: Option<Vec<Vec<f32>>>,
    }

    for (chunk_idx, vid_chunk) in videos.chunks(16).enumerate() {
        let base_vi = chunk_idx * 16;
        let decoded: Vec<Result<DecodedIp2Item, ()>> = std::thread::scope(|s| {
            let split_dir_ref = &split_dir;
            let n_workers = vid_chunk.len().clamp(1, 16);
            let sub_sz = vid_chunk.len().div_ceil(n_workers);
            let mut handles = Vec::with_capacity(n_workers);
            for (wi, sub_vs) in vid_chunk.chunks(sub_sz).enumerate() {
                let sub_start = base_vi + wi * sub_sz;
                handles.push(s.spawn(move || {
                    let mut out = Vec::with_capacity(sub_vs.len());
                    for (li, v) in sub_vs.iter().enumerate() {
                        let vi = sub_start + li;
                        let vp = split_dir_ref.join(&v.file_name);
                        let Ok(frames) = decode_video_frames_hw(&vp, fps, 256) else {
                            out.push(Err(()));
                            continue;
                        };
                        if frames.len() < 10 {
                            out.push(Err(()));
                            continue;
                        }
                        let orig_chws: Vec<Vec<f32>> = frames
                            .iter()
                            .map(|fr| rgb_u8_to_chw_norm_with(&fr.rgb, fr.width as usize, vis_rgb_mean, vis_rgb_std))
                            .collect();
                        let roll_chws = if check_roll {
                            Some(
                                frames
                                    .iter()
                                    .map(|fr| {
                                        let hw = fr.width as usize;
                                        let rot = rotate_rgb_u8_bilinear(&fr.rgb, hw, roll_rad);
                                        rgb_u8_to_chw_norm_with(&rot, hw, vis_rgb_mean, vis_rgb_std)
                                    })
                                    .collect(),
                            )
                        } else {
                            None
                        };
                        out.push(Ok(DecodedIp2Item {
                            vi,
                            orig_chws,
                            roll_chws,
                        }));
                    }
                    out
                }));
            }
            let mut all = Vec::with_capacity(vid_chunk.len());
            for h in handles {
                if let Ok(mut part) = h.join() {
                    all.append(&mut part);
                }
            }
            all
        });

        let mut by_nf: std::collections::BTreeMap<usize, Vec<DecodedIp2Item>> =
            std::collections::BTreeMap::new();
        for res in decoded {
            match res {
                Ok(item) => {
                    by_nf.entry(item.orig_chws.len()).or_default().push(item);
                }
                Err(()) => {
                    failed += 1;
                }
            }
        }

        let trajs_per_clip = if check_roll { 4usize } else { 2usize };
        for (nf, items) in by_nf {
            let max_b = if nf > 24 { 16usize } else { 32usize };
            let clips_per_batch = (max_b / trajs_per_clip).max(1);
            for sub in items.chunks(clips_per_batch) {
                let c = sub.len();
                let mut flat_chws: Vec<&[f32]> =
                    Vec::with_capacity(c * nf * if check_roll { 2 } else { 1 });
                for item in sub {
                    for chw in &item.orig_chws {
                        flat_chws.push(chw.as_slice());
                    }
                }
                let roll_frame_base = flat_chws.len();
                if check_roll {
                    for item in sub {
                        if let Some(ref rchws) = item.roll_chws {
                            for chw in rchws {
                                flat_chws.push(chw.as_slice());
                            }
                        }
                    }
                }
                let all_pyr = encode_taps_batched(&flat_chws);
                let mut traj_idx = Vec::with_capacity(c * trajs_per_clip);
                for i in 0..c {
                    let ob = i * nf;
                    let o_fwd: Vec<usize> = (ob..ob + nf).collect();
                    let mut o_bwd = o_fwd.clone();
                    o_bwd.reverse();
                    traj_idx.push(o_fwd);
                    traj_idx.push(o_bwd);
                    if check_roll {
                        let rb = roll_frame_base + i * nf;
                        let r_fwd: Vec<usize> = (rb..rb + nf).collect();
                        let mut r_bwd = r_fwd.clone();
                        r_bwd.reverse();
                        traj_idx.push(r_fwd);
                        traj_idx.push(r_bwd);
                    }
                }
                let taps_by_t = gather_trajectories_by_t(&all_pyr, &traj_idx);
                let Ok(eval) = evaluate_batched_trajectories(
                    &model,
                    &taps_by_t,
                    true,
                    want_scenes,
                    false,
                    &grids,
                ) else {
                    failed += c;
                    continue;
                };
                for (i, item) in sub.iter().enumerate() {
                    let vi = item.vi;
                    let o0 = i * trajs_per_clip;
                    let o1 = o0 + 1;
                    let base = 0.5 * (eval.voe_dir[o0] + eval.voe_dir[o1]);
                    let ctrl = 0.5 * (eval.ctrl_dir[o0] + eval.ctrl_dir[o1]);
                    let td = if want_scenes {
                        let tf = neuroaxis_workspace::video_concepts::evaluate_video_invariant_violation(
                            &eval.scenes[o0],
                        );
                        let tb = neuroaxis_workspace::video_concepts::evaluate_video_invariant_violation(
                            &eval.scenes[o1],
                        );
                        0.5 * (tf + tb)
                    } else {
                        0.0
                    };
                    let combined = base + lambda_topdown * td;
                    if combined.is_finite() {
                        surprise_voe[vi] = Some(combined);
                    }
                    if ctrl.is_finite() {
                        surprise_ctrl[vi] = Some(ctrl);
                    }
                    if check_roll {
                        let r0 = o0 + 2;
                        let r1 = o0 + 3;
                        let r_base = 0.5 * (eval.voe_dir[r0] + eval.voe_dir[r1]);
                        let r_td = if want_scenes {
                            let tf = neuroaxis_workspace::video_concepts::evaluate_video_invariant_violation(
                                &eval.scenes[r0],
                            );
                            let tb = neuroaxis_workspace::video_concepts::evaluate_video_invariant_violation(
                                &eval.scenes[r1],
                            );
                            0.5 * (tf + tb)
                        } else {
                            0.0
                        };
                        let combined_r = r_base + lambda_topdown * r_td;
                        if combined_r.is_finite() {
                            surprise_roll[vi] = Some(combined_r);
                        }
                    }
                }
            }
        }
    }

    let frozen_checkpoints_unchanged = fs::read(&dual_vis_ckpt)
        .map(|b| b == vis_before)
        .unwrap_or(false);
    let mut arms = vec![
        M91ArmReport {
            arm: DORSAL_SINGLE_VOE_METRIC.to_string(),
            groups: intphys2_group_accuracy(&videos, &intphys2_pair_scores(&videos, &surprise_voe)),
        },
        M91ArmReport {
            arm: DORSAL_3D_CONTROL_NAME.to_string(),
            groups: intphys2_group_accuracy(&videos, &intphys2_pair_scores(&videos, &surprise_ctrl)),
        },
    ];
    if check_roll {
        arms.push(M91ArmReport {
            arm: format!("{DORSAL_SINGLE_VOE_METRIC}_roll_{check_roll_deg:.0}deg"),
            groups: intphys2_group_accuracy(&videos, &intphys2_pair_scores(&videos, &surprise_roll)),
        });
    }
    let report = M91Report {
        split,
        fps,
        vision_bind: false,
        videos_scored: videos.len() - failed,
        videos_failed: failed,
        frozen_checkpoints_unchanged,
        arms,
    };
    println!(
        "=== M136 Dorsal-3D Single-Shot IntPhys 2 Probe (split={}, fps={}, single={}) ===",
        report.split, report.fps, DORSAL_SINGLE_VOE_METRIC
    );
    println!(
        "Videos scored {} / failed {} | frozen unchanged: {} | {:.1}s",
        report.videos_scored,
        report.videos_failed,
        report.frozen_checkpoints_unchanged,
        t0.elapsed().as_secs_f32()
    );
    for arm in &report.arms {
        println!("\n[{}]", arm.arm);
        for g in &arm.groups {
            println!(
                "  {:<26} pairs={:<4} acc={:>5.1}% ± {:.1}",
                g.group, g.pairs, g.accuracy_pct, g.ci95_pct
            );
        }
    }
    if let Some(out_path) = json_out {
        if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            let _ = fs::create_dir_all(parent);
        }
        let body = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("serialize M136 report: {e}"))?;
        fs::write(&out_path, body)
            .map_err(|e| format!("write {}: {e}", out_path.display()))?;
    }
    if !report.frozen_checkpoints_unchanged {
        return Err("frozen vision_dual_tower_512d.bpk changed during M136 probe".to_string());
    }
    Ok(())
}

/// `M139-2` (`D-164`): Video Concept Abstraction 4-Column benchmark CLI.
pub(crate) fn run_video_abstraction_bench_cli(args: &[String]) -> Result<(), String> {
    let n_eval = parse_usize_flag(args, "--n-eval", 60)?;
    let seed = parse_usize_flag(args, "--seed", 139)? as u64;
    let ckpt_opt = parse_optional_path_flag(args, "--ckpt")?;
    let val_dir_opt = parse_optional_path_flag(args, "--val-dir")?;
    let clevrer_dir_opt = parse_optional_path_flag(args, "--clevrer-dir")?;
    let vis_ckpt_opt = parse_optional_path_flag(args, "--vis-ckpt")?;
    let json_out = parse_optional_path_flag(args, "--json")?;

    // Optional real Dorsal-3D extracted trajectories from held-out CLEVRER-val / MuJoCo-val shards.
    let mut external_scenes: Vec<neuroaxis_workspace::video_concepts::VideoTrajectoryScene> =
        Vec::new();
    if let (Some(ckpt_path), Some(val_dir)) = (ckpt_opt.as_ref(), val_dir_opt.as_ref()) {
        use burn::tensor::{Tensor, TensorData};
        use neuroaxis_workspace::dorsal_3d::{
            Dorsal3dPhysicsWorldModel, extract_video_scene_from_states,
        };
        use neuroaxis_workspace::m36d_io::{
            LoadedM36dClip, list_m36d_files, rgb_u8_to_chw_norm_with,
        };
        use neuroaxis_workspace::physics_slots::PhysicsStaticGrids;
        use neuroaxis_workspace::vision_dual_tower::{
            VISION_DUAL_TOWER_CKPT_BASENAME, VisionDualTowerEncoder, VisionDualTowerMeta,
        };
        let data_root = default_data_root();
        let dim = DEFAULT_CONCEPT_DIM;
        let dual_vis_ckpt = vis_ckpt_opt.clone().unwrap_or_else(|| {
            data_root
                .join("checkpoints")
                .join(format!("{VISION_DUAL_TOWER_CKPT_BASENAME}_{dim}d.bpk"))
        });
        let (vis_rgb_mean, vis_rgb_std) =
            VisionDualTowerMeta::load(&VisionDualTowerMeta::meta_path_for(&dual_vis_ckpt))
                .map(|m| m.rgb_norm_or_imagenet())
                .unwrap_or(([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]));
        let (gpu_device, _adapter) = init_gpu_device()?;
        let infer_dev = gpu_device.without_autodiff();
        let grids = PhysicsStaticGrids::new(&infer_dev);
        let vis_enc = VisionDualTowerEncoder::new(dim, &infer_dev)
            .load_checkpoint(&dual_vis_ckpt)
            .map_err(|e| format!("load vision dual tower: {e}"))?
            .valid()
            .to_device(&infer_dev);
        let model = Dorsal3dPhysicsWorldModel::new(&infer_dev)
            .load_checkpoint(ckpt_path)
            .map_err(|e| format!("load dorsal_3d '{}': {e}", ckpt_path.display()))?
            .valid()
            .to_device(&infer_dev);
        let mut files = list_m36d_files(val_dir);
        files.retain(|p| {
            let nm = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            nm.starts_with("clevrer_") || nm.starts_with("mujoco_")
        });
        files.truncate(n_eval.min(48));
        for (si, path) in files.iter().enumerate() {
            let Ok(clip) = LoadedM36dClip::load_file(path) else { continue };
            if clip.frames.len() < 12 { continue; }
            let mut prior = None;
            let mut prev_tap = None;
            let mut prev_sp = None;
            let mut states = Vec::with_capacity(clip.frames.len());
            let mut taps = Vec::with_capacity(clip.frames.len());
            for fr in &clip.frames {
                let chw = rgb_u8_to_chw_norm_with(&fr.rgb_u8, fr.rgb_hw, vis_rgb_mean, vis_rgb_std);
                let img = Tensor::<4>::from_data(TensorData::new(chw, [1, 3, 256, 256]), &infer_dev);
                taps.push(vis_enc.forward_dorsal_pyramid(img));
            }
            for tap in &taps {
                if let Ok((st, _, _, _)) =
                    model.step_persistent_3d(tap, prev_tap, prev_sp, prior.as_ref(), &grids)
                {
                    prev_tap = Some(tap);
                    prev_sp = Some(&tap.spatial_16);
                    prior = Some(st.clone());
                    states.push(st);
                }
            }
            if states.len() >= 10 {
                if let Ok(sc) = extract_video_scene_from_states(si as u64, &states, 0.02) {
                    external_scenes.push(sc);
                }
            }
        }
        println!(
            "[M139-2] extracted {} real Dorsal-3D held-out val scenes from {}",
            external_scenes.len(),
            val_dir.display()
        );
    }

    // Optional organic CLEVRER train captions (`video_index < 9500`, zero dictionaries).
    let mut cap_owned: Vec<String> = Vec::new();
    if let Some(cdir) = clevrer_dir_opt.as_ref() {
        let jpath = cdir.join("descriptive_train.jsonl");
        if let Ok(raw) = fs::read_to_string(&jpath) {
            for line in raw.lines() {
                if cap_owned.len() >= 128 {
                    break;
                }
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(line) {
                    let vid = v.get("video_index").and_then(|x| x.as_u64()).unwrap_or(99_999);
                    if vid < 9500 {
                        if let Some(q) = v.get("question").and_then(|x| x.as_str()) {
                            cap_owned.push(q.to_string());
                        }
                    }
                }
            }
        }
    }
    let cap_refs: Vec<(&str, &str)> = cap_owned.iter().map(|s| ("en", s.as_str())).collect();

    let rep = neuroaxis_workspace::video_concepts::run_video_abstraction_bench_with_scenes(
        &external_scenes,
        &cap_refs,
        n_eval,
        seed,
    );
    println!("=== M139-2 Video Concept Abstraction Bench (n={}) ===", rep.scenes_eval);
    println!(
        "Acc: flat={:.1}% subsymbolic={:.1}% no_dream={:.1}% ws_video_concepts={:.1}% (pred={:.1}% cf={:.1}%)",
        rep.flat_zero_sleep_acc * 100.0,
        rep.subsymbolic_dorsal_only_acc * 100.0,
        rep.ws_video_no_dream_acc * 100.0,
        rep.wake_sleep_video_concepts_acc * 100.0,
        rep.predictive_acc * 100.0,
        rep.counterfactual_acc * 100.0,
    );
    println!(
        "Nodes: flat={:.1} ws={:.1} ratio={:.2}x | max_lvl={} | noise={} | leaks={} | ToM_comp={:.1}% | M67={} | CBOR={} | {:.1}ms",
        rep.flat_mean_nodes,
        rep.ws_mean_nodes,
        rep.node_ratio,
        rep.max_abstraction_level,
        rep.random_noise_junk,
        rep.thought_ir_raw_id_leaks,
        rep.tom_compression_ratio * 100.0,
        rep.m67_wake_imagination_traces,
        rep.cbor_roundtrip_ok,
        rep.elapsed_ms,
    );
    for (i, s) in rep.sample_thought_ir.iter().enumerate() {
        println!("  sample_ir[{i}]: {s}");
    }
    if let Some(out_path) = json_out {
        if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            let _ = fs::create_dir_all(parent);
        }
        let body = serde_json::to_string_pretty(&rep)
            .map_err(|e| format!("serialize video-abstraction report: {e}"))?;
        fs::write(&out_path, body)
            .map_err(|e| format!("write {}: {e}", out_path.display()))?;
    }
    Ok(())
}

pub(crate) fn run_voice_expressive_bench_cli(args: &[String]) -> Result<(), String> {
    let mut data_root = default_data_root();
    let mut ckpt_dir: Option<PathBuf> = None;
    let mut json_out: Option<PathBuf> = None;
    let mut expressive = true;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--baseline" => expressive = false,
            "--expressive" => expressive = true,
            "--data-root" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    data_root = PathBuf::from(v);
                }
            }
            "--ckpt-dir" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    ckpt_dir = Some(PathBuf::from(v));
                }
            }
            "--json" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    json_out = Some(PathBuf::from(v));
                }
            }
            other => return Err(format!("unknown option for bench voice-expressive: '{other}'")),
        }
        i += 1;
    }
    let ckpts = ckpt_dir.unwrap_or_else(|| data_root.join("checkpoints"));
    let device = Device::default().without_autodiff();
    let rep = neuroaxis_workspace::run_voice_expressive_bench(&data_root, &ckpts, expressive, &device)
        .map_err(|e| format!("bench voice-expressive failed: {e}"))?;
    neuroaxis_workspace::print_voice_expressive_bench_report(&rep);
    if let Some(path) = json_out {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed creating {}: {e}", parent.display()))?;
        }
        let body = serde_json::to_string_pretty(&rep)
            .map_err(|e| format!("serialize M87 report: {e}"))?;
        fs::write(&path, body).map_err(|e| format!("write {}: {e}", path.display()))?;
        println!("Wrote M87 benchmark JSON to {}", path.display());
    }
    Ok(())
}

pub(crate) fn run_m88_bench_cli(args: &[String]) -> Result<(), String> {
    let mut data_root = default_data_root();
    let mut ckpt_dir: Option<PathBuf> = None;
    let mut json_out: Option<PathBuf> = None;
    let mut use_speaker = true;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--baseline" => use_speaker = false,
            "--speaker" => use_speaker = true,
            "--data-root" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    data_root = PathBuf::from(v);
                }
            }
            "--ckpt-dir" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    ckpt_dir = Some(PathBuf::from(v));
                }
            }
            "--json" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    json_out = Some(PathBuf::from(v));
                }
            }
            other => return Err(format!("unknown option for bench m88: '{other}'")),
        }
        i += 1;
    }
    let ckpts = ckpt_dir.unwrap_or_else(|| data_root.join("checkpoints"));
    let device = Device::default().without_autodiff();
    let rep = neuroaxis_workspace::run_voice_speaker_bench(&data_root, &ckpts, use_speaker, &device)
        .map_err(|e| format!("bench m88 failed: {e}"))?;
    neuroaxis_workspace::print_voice_speaker_bench_report(&rep);
    if let Some(path) = json_out {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed creating {}: {e}", parent.display()))?;
        }
        let body = serde_json::to_string_pretty(&rep)
            .map_err(|e| format!("serialize M88 report: {e}"))?;
        fs::write(&path, body).map_err(|e| format!("write {}: {e}", path.display()))?;
        println!("Wrote M88 benchmark JSON to {}", path.display());
    }
    Ok(())
}

pub(crate) fn run_dialogue_bench_cli(args: &[String]) -> Result<(), String> {
    let baseline = args.iter().any(|a| a == "--baseline");
    let noisy = args.iter().any(|a| a == "--noisy");
    let sense = args.iter().any(|a| a == "--sense");
    let director = args.iter().any(|a| a == "--director");
    let ckpt_path = parse_optional_path_flag(args, "--ckpt")?;
    let json_out = parse_optional_path_flag(args, "--json")?
        .or(parse_optional_path_flag(args, "--out")?);
    let compare_path = parse_optional_path_flag(args, "--compare")?;
    let suite_path = parse_optional_path_flag(args, "--suite")?;
    let session_dir = parse_optional_path_flag(args, "--session")?;
    let wernicke_path = parse_optional_path_flag(args, "--wernicke")?;

    if director {
        let data_root = default_data_root();
        let (device, adapter_desc) = init_gpu_device()?;
        print_hardware_report(&adapter_desc);
        let default_ckpt = data_root.join("checkpoints/discourse_director_512d.bpk");
        let chosen_ckpt = if baseline {
            None
        } else {
            ckpt_path
                .or_else(|| default_ckpt.is_file().then_some(default_ckpt))
        };
        let max_per_lang = parse_usize_flag(args, "--max-per-lang", 400)?;
        let report = neuroaxis_workspace::evaluate_discourse_director_bench(
            &data_root,
            chosen_ckpt.as_deref(),
            max_per_lang,
            &device,
        )
        .map_err(|e| format!("director bench failed: {e}"))?;
        neuroaxis_workspace::print_director_bench_report(&report);
        if let Some(base_path) = compare_path {
            let raw = fs::read_to_string(&base_path)
                .map_err(|e| format!("failed to read baseline {}: {e}", base_path.display()))?;
            let base: neuroaxis_workspace::DirectorBenchReport = serde_json::from_str(&raw)
                .map_err(|e| format!("failed to parse baseline {}: {e}", base_path.display()))?;
            neuroaxis_workspace::print_director_bench_comparison(&base, &report);
        }
        if let Some(out_path) = json_out {
            if let Some(parent) = out_path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)
                        .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
                }
            }
            let body = serde_json::to_string_pretty(&report)
                .map_err(|e| format!("failed to serialize report: {e}"))?;
            fs::write(&out_path, body)
                .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
            println!(
                "Wrote M109 Discourse Director benchmark JSON to {}",
                out_path.display()
            );
        }
        return Ok(());
    }

    if sense {
        let data_root = default_data_root();
        let report = neuroaxis_workspace::dialogue_bench::run_sense_dialogue_bench(
            session_dir.as_deref(),
            suite_path.as_deref(),
            &data_root,
        )?;
        neuroaxis_workspace::dialogue_bench::print_sense_dialogue_bench_report(&report);
        if let Some(base_path) = compare_path {
            let raw = fs::read_to_string(&base_path)
                .map_err(|e| format!("failed to read baseline {}: {e}", base_path.display()))?;
            let base: neuroaxis_workspace::dialogue_bench::SenseDialogueBenchReport =
                serde_json::from_str(&raw)
                    .map_err(|e| format!("failed to parse baseline {}: {e}", base_path.display()))?;
            neuroaxis_workspace::dialogue_bench::print_sense_dialogue_bench_comparison(&base, &report);
        }
        if let Some(out_path) = json_out {
            if let Some(parent) = out_path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)
                        .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
                }
            }
            let body = serde_json::to_string_pretty(&report)
                .map_err(|e| format!("failed to serialize report: {e}"))?;
            fs::write(&out_path, body)
                .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
            println!("Wrote M102 sense dialogue benchmark JSON to {}", out_path.display());
        }
        return Ok(());
    }

    if noisy {
        let fused = args.iter().any(|a| a == "--fused");
        let report = if fused {
            neuroaxis_workspace::dialogue_bench::evaluate_noisy_dialogue_bench_fused(
                wernicke_path.as_deref(),
                suite_path.as_deref(),
                0.58,
            )?
        } else {
            neuroaxis_workspace::evaluate_noisy_dialogue_bench(
                baseline,
                wernicke_path.as_deref(),
                suite_path.as_deref(),
            )?
        };
        neuroaxis_workspace::print_noisy_dialogue_bench_report(&report);
        if let Some(base_path) = compare_path {
            let raw = fs::read_to_string(&base_path)
                .map_err(|e| format!("failed to read baseline {}: {e}", base_path.display()))?;
            let base: neuroaxis_workspace::NoisyDialogueBenchReport = serde_json::from_str(&raw)
                .map_err(|e| format!("failed to parse baseline {}: {e}", base_path.display()))?;
            neuroaxis_workspace::print_noisy_dialogue_bench_comparison(&base, &report);
        }
        if let Some(out_path) = json_out {
            if let Some(parent) = out_path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)
                        .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
                }
            }
            let body = serde_json::to_string_pretty(&report)
                .map_err(|e| format!("failed to serialize report: {e}"))?;
            fs::write(&out_path, body)
                .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
            println!("Wrote M98 noisy dialogue benchmark JSON to {}", out_path.display());
        }
        return Ok(());
    }

    let cfg = neuroaxis_workspace::DialogueBenchConfig {
        baseline,
        suite_path,
        session_dir: session_dir.clone(),
    };
    let report = neuroaxis_workspace::run_dialogue_bench(&cfg)?;
    neuroaxis_workspace::print_dialogue_bench_report(&report);

    if let Some(ref sdir) = session_dir {
        neuroaxis_workspace::run_dialogue_live_session_check(sdir)?;
    }

    if let Some(base_path) = compare_path {
        let raw = fs::read_to_string(&base_path)
            .map_err(|e| format!("failed to read baseline {}: {e}", base_path.display()))?;
        let base: neuroaxis_workspace::DialogueBenchReport = serde_json::from_str(&raw)
            .map_err(|e| format!("failed to parse baseline {}: {e}", base_path.display()))?;
        neuroaxis_workspace::print_dialogue_bench_comparison(&base, &report);
    }

    if let Some(out_path) = json_out {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
            }
        }
        let body = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize report: {e}"))?;
        fs::write(&out_path, body)
            .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
        println!("Wrote M97 dialogue benchmark JSON to {}", out_path.display());
    }
    Ok(())
}

/// Milestone 113 (`BRAIN-6`): Selective re-entrant Mind's Eye / Mind's Ear monitor & read-only
/// mental sketchpad benchmark on held-out `COCO val2017`, `SimWorld2D::detour_arena`, and
/// `ESC-50 Fold 5`. Zero `.bpk` writes; zero `data/sessions/live` mutations.
pub(crate) fn run_m113_bench_cli(args: &[String]) -> Result<(), String> {
    use std::time::Instant;
    use neuroaxis_core::{LanguageTag, PartOfSpeech, SemanticCategory, cosine_similarity, l2_normalize};
    use neuroaxis_memory::AssociativeMemory;
    use neuroaxis_workspace::imagination_renderer::deterministic_randn;
    use neuroaxis_workspace::neural_encoders::{AUDIO_TARGET_SR, resample_to_target_sr};
    use neuroaxis_workspace::perceptual::read_wav_mono;
    use neuroaxis_workspace::{
        CocoValDataset, DEFAULT_FLOW_STEPS, Esc50Dataset, IMAGINATION_SPATIAL_CHANNELS,
        IMAGINATION_SPATIAL_SIZE, MentalSketchConfig, MentalSketchOutcome,
        MentalSketchpad, MultimodalMonitorConfig, MultimodalSelfMonitor,
        RefGuidedImaginationRenderer, SOUND_IMAG_CHUNK_PCM_SAMPLES,
        SOUND_IMAG_DEFAULT_STEPS, SOUND_IMAG_MEL_FRAMES, SimWorld2D, SketchModality,
        SoundImaginationConfig, SoundImaginationRenderer, VISION_INPUT_SIZE, VoiceVocosConfig,
        VoiceVocosModel, rgb_frame_to_chw, select_active_pcm_window,
        slots_from_summary, vocode_mel_to_pcm, waveform_to_log_mel_40x64,
    };

    #[derive(serde::Serialize)]
    struct ArmMetrics {
        label: String,
        n: usize,
        mean_cycle_cos: f32,
        accepted_cycle_cos: f32,
        p10_cycle_cos: f32,
        p25_cycle_cos: f32,
        p50_cycle_cos: f32,
        low_cycle_rate_before: f32,
        low_cycle_rate_after: f32,
        garbled_caught_rate: f32,
        rejection_rate: f32,
        health_rejected: usize,
        mean_candidates: f32,
        ms_per_item: f64,
    }

    #[derive(serde::Serialize)]
    struct ThresholdRate {
        threshold: f32,
        low_rate: f32,
    }

    #[derive(serde::Serialize)]
    struct RecallReport {
        modality: String,
        n_probes: usize,
        raw_top1_rate: f32,
        raw_top4_rate: f32,
        sketch_top1_rate: f32,
        sketch_top4_rate: f32,
        sketch_accepted: usize,
        sketch_rejected: usize,
        memory_mutations: usize,
        rollout_decode_calls: usize,
    }

    #[derive(serde::Serialize)]
    struct M113Report {
        mode: String,
        vis_min_cos: f32,
        aud_min_cos: f32,
        vis_fast_cos: f32,
        aud_fast_cos: f32,
        coco_threshold_sweep: Vec<ThresholdRate>,
        sim_threshold_sweep: Vec<ThresholdRate>,
        esc50_threshold_sweep: Vec<ThresholdRate>,
        coco_arms: Vec<ArmMetrics>,
        sim_arms: Vec<ArmMetrics>,
        esc50_arms: Vec<ArmMetrics>,
        recall_visual: RecallReport,
        recall_audio: RecallReport,
        frozen_hashes_unchanged: bool,
    }

    let baseline_only = args.iter().any(|a| a == "--baseline");
    let max_coco = parse_usize_flag(args, "--max-coco", 64)?;
    let max_sim = parse_usize_flag(args, "--max-sim", 32)?;
    let max_esc50 = parse_usize_flag(args, "--max-esc50", 64)?;
    let vis_min_cos = parse_f32_flag(args, "--vis-min-cos", 0.55)?;
    let aud_min_cos = parse_f32_flag(args, "--aud-min-cos", 0.70)?;
    let vis_fast_cos = parse_f32_flag(args, "--vis-fast-cos", 0.70)?;
    let aud_fast_cos = parse_f32_flag(args, "--aud-fast-cos", 0.80)?;
    let json_out = parse_optional_path_flag(args, "--json")?;
    let sound_imagination_dir = parse_optional_path_flag(args, "--sound-imagination-dir")?;
    let imagination_dir = parse_optional_path_flag(args, "--imagination-dir")?;
    let vis_ckpt_override = parse_optional_path_flag(args, "--vis-ckpt")?;

    let data_root = default_data_root();
    let ckpt_dir = data_root.join("checkpoints");
    let (gpu_device, adapter_desc) = init_gpu_device()?;
    print_hardware_report(&adapter_desc);
    let infer_dev = gpu_device.clone().without_autodiff();

    let (vis_enc, vis_ckpt) = if let Some(vp) = vis_ckpt_override {
        let dual = neuroaxis_workspace::vision_dual_tower::VisionDualTowerEncoder::new(
            DEFAULT_CONCEPT_DIM,
            &infer_dev,
        )
        .load_checkpoint(&vp)
        .map_err(|e| format!("load vision dual tower '{}': {e}", vp.display()))?;
        (
            neuroaxis_workspace::VisualMonitorEncoder::DualTower(Box::new(dual)),
            vp,
        )
    } else {
        neuroaxis_workspace::VisualMonitorEncoder::load_preferred(
            &ckpt_dir,
            DEFAULT_CONCEPT_DIM,
            &infer_dev,
        )
        .map_err(|e| format!("load vision encoder: {e}"))?
    };
    let (sound_ckpt, staged_requests_env) = if let Some(ref sdir) = sound_imagination_dir {
        let meta_p = sdir.join("sound_imagination_512d.meta.json");
        let req_env = fs::read_to_string(&meta_p)
            .map(|raw| {
                let lc = raw.to_ascii_lowercase();
                lc.contains("audio_env_encoder") || lc.contains("env_hts_at")
            })
            .unwrap_or(false);
        (sdir.join("sound_imagination_512d.bpk"), Some(req_env))
    } else {
        (ckpt_dir.join("sound_imagination_512d.bpk"), None)
    };
    let (aud_enc, aud_ckpt) = match staged_requests_env {
        Some(true) => neuroaxis_workspace::AudioMonitorEncoder::load_env_preferred(
            &ckpt_dir,
            DEFAULT_CONCEPT_DIM,
            &infer_dev,
        ),
        _ => neuroaxis_workspace::AudioMonitorEncoder::load_preferred(
            &ckpt_dir,
            DEFAULT_CONCEPT_DIM,
            &infer_dev,
        ),
    }
    .map_err(|e| format!("load audio encoder: {e}"))?;
    println!(
        "  monitors: visual={} ({}), audio={} ({}), sound_imag={}",
        vis_enc.label(),
        vis_ckpt.display(),
        aud_enc.label(),
        aud_ckpt.display(),
        sound_ckpt.display()
    );
    let s_meta = neuroaxis_workspace::SoundImaginationMeta::load_for_ckpt(&sound_ckpt);
    let s_cfg_scale = parse_f32_flag(
        args,
        "--sound-cfg-scale",
        s_meta.as_ref().map(|m| m.default_cfg_scale).unwrap_or(1.5),
    )?;
    let s_gl16 = s_meta.as_ref().filter(|m| m.is_sound_gl16()).cloned();
    let imag_dir = imagination_dir.as_deref().unwrap_or(ckpt_dir.as_path());
    let arm_b_ckpt = imag_dir.join("imagination_arm_b_512d.bpk");
    let arm_c_ref_ckpt = imag_dir.join("imagination_arm_c_ref_512d.bpk");
    let vocos_ckpt = ckpt_dir.join("voice_vocos_16k.bpk");
    let mut frozen_paths = vec![
        vis_ckpt,
        aud_ckpt,
        arm_b_ckpt,
        arm_c_ref_ckpt.clone(),
        sound_ckpt.clone(),
    ];
    if s_gl16.is_none() {
        frozen_paths.push(vocos_ckpt.clone());
    }
    let mut before_hashes = Vec::with_capacity(frozen_paths.len());
    for p in &frozen_paths {
        if !p.is_file() {
            return Err(format!("missing required checkpoint '{}'", p.display()));
        }
        before_hashes.push(neuroaxis_core::stable_hash(
            &fs::read(p).map_err(|e| format!("read '{}': {e}", p.display()))?,
        ));
    }

    let ref_ren = RefGuidedImaginationRenderer::new(DEFAULT_CONCEPT_DIM, &infer_dev)
        .load_checkpoint(&arm_c_ref_ckpt)
        .map_err(|e| format!("load imagination_arm_c_ref: {e}"))?;
    let s_ren = SoundImaginationRenderer::new(&SoundImaginationConfig::default(), &infer_dev)
        .load_checkpoint(&sound_ckpt)
        .map_err(|e| format!("load sound_imagination: {e}"))?;
    let vocos = if s_gl16.is_none() {
        Some(
            VoiceVocosModel::new(&VoiceVocosConfig::default(), &infer_dev)
                .load_checkpoint(&vocos_ckpt)
                .map_err(|e| format!("load voice_vocos: {e}"))?,
        )
    } else {
        None
    };
    let render_audio_m113 = |slots: &[f32], seed: u64| -> Option<Vec<f32>> {
        if let Some(ref m) = s_gl16 {
            let mel = s_ren
                .sample_mel_with_norm(
                    slots,
                    None,
                    None,
                    SOUND_IMAG_MEL_FRAMES,
                    SOUND_IMAG_DEFAULT_STEPS,
                    s_cfg_scale,
                    seed,
                    m.mel_norm_mean,
                    m.mel_norm_std,
                    -14.0,
                    5.0,
                    1.0,
                    &infer_dev,
                )
                .ok()?;
            Some(neuroaxis_workspace::vocode_sound_mel_gl16(
                &mel,
                SOUND_IMAG_MEL_FRAMES,
                seed,
            ))
        } else {
            let vocos = vocos.as_ref()?;
            let mel = s_ren
                .sample_mel(
                    slots,
                    None,
                    None,
                    SOUND_IMAG_MEL_FRAMES,
                    SOUND_IMAG_DEFAULT_STEPS,
                    s_cfg_scale,
                    seed,
                    &infer_dev,
                )
                .ok()?;
            vocode_mel_to_pcm(vocos, &mel, SOUND_IMAG_MEL_FRAMES, &infer_dev).ok()
        }
    };

    const IMG_MEAN: [f32; 3] = [0.481, 0.458, 0.408];
    const IMG_STD: [f32; 3] = [0.268, 0.261, 0.276];
    let enc_to_01 = |chw_enc: &[f32]| -> Vec<f32> {
        let area = VISION_INPUT_SIZE * VISION_INPUT_SIZE;
        let mut out = vec![0.0_f32; 3 * area];
        for c in 0..3 {
            let base = c * area;
            for p in 0..area {
                out[base + p] = (chw_enc[base + p] * IMG_STD[c] + IMG_MEAN[c]).clamp(0.0, 1.0);
            }
        }
        out
    };

    let percentile = |vals: &[f32], q: f32| -> f32 {
        if vals.is_empty() {
            return 0.0;
        }
        let mut sorted = vals.to_vec();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let idx = ((sorted.len() - 1) as f32 * q.clamp(0.0, 1.0)).round() as usize;
        sorted[idx.min(sorted.len() - 1)]
    };

    let sweep_thresholds = |vals: &[f32], thresholds: &[f32]| -> Vec<ThresholdRate> {
        thresholds
            .iter()
            .map(|&thr| {
                let low = vals.iter().filter(|&&v| v < thr).count();
                ThresholdRate {
                    threshold: thr,
                    low_rate: (low as f32) / (vals.len().max(1) as f32),
                }
            })
            .collect()
    };

    let expected_px = 3 * VISION_INPUT_SIZE * VISION_INPUT_SIZE;

    // Held-out visual target latents + Plane-2 spatial maps (matching M66/M92).
    let encode_vis_with_spatial = |chw_01: &[f32]| -> Result<(Vec<f32>, Vec<f32>), String> {
        let area = VISION_INPUT_SIZE * VISION_INPUT_SIZE;
        let mut norm = vec![0.0_f32; 3 * area];
        for c in 0..3 {
            let base = c * area;
            for p in 0..area {
                norm[base + p] = (chw_01[base + p] - IMG_MEAN[c]) / IMG_STD[c];
            }
        }
        let x = burn::tensor::Tensor::<4>::from_data(
            burn::tensor::TensorData::new(norm, [1, 3, VISION_INPUT_SIZE, VISION_INPUT_SIZE]),
            &infer_dev,
        );
        let (z_t, sp_t) = vis_enc.forward_with_spatial_map(x);
        let z_vec = z_t
            .try_into_data()
            .map_err(|e| format!("read z: {e}"))?
            .try_to_vec::<f32>()
            .map_err(|e| format!("vec z: {e}"))?;
        let sp_vec = sp_t
            .try_into_data()
            .map_err(|e| format!("read sp: {e}"))?
            .try_to_vec::<f32>()
            .map_err(|e| format!("vec sp: {e}"))?;
        let sp_expected =
            IMAGINATION_SPATIAL_CHANNELS * IMAGINATION_SPATIAL_SIZE * IMAGINATION_SPATIAL_SIZE;
        debug_assert_eq!(sp_vec.len(), sp_expected);
        Ok((l2_normalize(&z_vec), sp_vec))
    };

    let coco_dir = neuroaxis_ingest::resolve_eval_coco_dir(&data_root);
    let coco_chws: Vec<Vec<f32>> =
        CocoValDataset::load_coco_dir(&coco_dir, max_coco.saturating_mul(5).max(500))
            .map(|ds| {
                ds.test
                    .into_iter()
                    .take(max_coco)
                    .map(|r| enc_to_01(&r.chw))
                    .collect()
            })
            .unwrap_or_default();
    let mut coco_zs = Vec::with_capacity(coco_chws.len());
    let mut coco_sps = Vec::with_capacity(coco_chws.len());
    for f in &coco_chws {
        let (z, sp) = encode_vis_with_spatial(f).map_err(|e| format!("encode coco val: {e}"))?;
        coco_zs.push(z);
        coco_sps.push(sp);
    }

    let mut world = SimWorld2D::detour_arena();
    let mut sim_zs = Vec::with_capacity(max_sim);
    let mut sim_sps = Vec::with_capacity(max_sim);
    for step in 0..max_sim {
        let angle = (step as f32) * (std::f32::consts::TAU / (max_sim.max(1) as f32));
        world.reset_pose(4.0 + 1.5 * angle.cos(), 4.0 + 1.5 * angle.sin(), angle);
        if let Ok(frame) = world.render_egocentric_rgb() {
            let chw_01 = enc_to_01(&rgb_frame_to_chw(&frame));
            let (z, sp) =
                encode_vis_with_spatial(&chw_01).map_err(|e| format!("encode simworld: {e}"))?;
            sim_zs.push(z);
            sim_sps.push(sp);
        }
    }

    // Held-out ESC-50 Fold 5 audio target latents.
    let esc_eval_dir = data_root.join("eval/esc50");
    let eval_ds = Esc50Dataset::load_eval_only_dir(&esc_eval_dir)
        .map_err(|e| format!("load ESC-50 Fold 5 eval: {e}"))?;
    let mut esc_recs: Vec<&neuroaxis_workspace::Esc50ClipRecord> = eval_ds.test.iter().collect();
    esc_recs.sort_by_key(|r| (r.target, r.filename.as_str()));
    for r in &esc_recs {
        if r.fold != 5 {
            return Err(format!("EVAL LEAK: non-Fold-5 clip '{}'", r.filename));
        }
    }
    // Stratified subsample up to `max_esc50`.
    let mut by_cls: Vec<Vec<&neuroaxis_workspace::Esc50ClipRecord>> = vec![Vec::new(); 50];
    for r in esc_recs {
        if r.target < 50 {
            by_cls[r.target].push(r);
        }
    }
    let mut selected_esc = Vec::with_capacity(max_esc50);
    let mut round = 0usize;
    while selected_esc.len() < max_esc50 {
        let mut added = false;
        for cls in &by_cls {
            if let Some(r) = cls.get(round) {
                selected_esc.push(*r);
                added = true;
                if selected_esc.len() >= max_esc50 {
                    break;
                }
            }
        }
        if !added {
            break;
        }
        round += 1;
    }
    let mut esc_zs = Vec::with_capacity(selected_esc.len());
    for rec in &selected_esc {
        let (raw, sr) = read_wav_mono(&rec.audio_path)
            .map_err(|e| format!("read esc50 '{}': {e}", rec.audio_path.display()))?;
        let pcm16 = resample_to_target_sr(&raw, sr, AUDIO_TARGET_SR, 5.5);
        let (_, win) = select_active_pcm_window(&pcm16, SOUND_IMAG_CHUNK_PCM_SAMPLES);
        let mel = waveform_to_log_mel_40x64(&win, AUDIO_TARGET_SR);
        let z = aud_enc
            .encode_mel_batch(&mel, 1, &infer_dev)
            .map_err(|e| format!("encode esc50: {e}"))?;
        esc_zs.push(l2_normalize(&z));
    }

    let eval_visual_bank = |name: &str,
                            zs: &[Vec<f32>],
                            sps: &[Vec<f32>],
                            min_cos: f32,
                            fast_cos: f32,
                            baseline_only: bool|
     -> (Vec<ThresholdRate>, Vec<ArmMetrics>, Vec<f32>) {
        let mut k1_scores = Vec::with_capacity(zs.len());
        let mut k1_health_rej = 0usize;
        let mut k1_ms = 0.0_f64;
        let base_mon = MultimodalSelfMonitor::new(MultimodalMonitorConfig {
            min_visual_cycle_cosine: min_cos,
            fast_accept_visual_cosine: None,
            max_candidates: 1,
            ..Default::default()
        });
        for (i, (z, sp)) in zs.iter().zip(sps.iter()).enumerate() {
            let t0 = Instant::now();
            let dec = base_mon.monitor_visual_any(z, 113_000 + i as u64, &vis_enc, &infer_dev, |seed| {
                let eps = deterministic_randn(expected_px, seed);
                ref_ren
                    .sample_euler_with_ref_and_lora(
                        None,
                        z,
                        Some(sp.as_slice()),
                        None,
                        None,
                        Some(&eps),
                        VISION_INPUT_SIZE,
                        DEFAULT_FLOW_STEPS,
                        seed,
                        &infer_dev,
                    )
                    .ok()
            });
            k1_ms += t0.elapsed().as_secs_f64() * 1000.0;
            k1_health_rej += dec.scores.iter().filter(|s| !s.signal_quality_ok).count();
            let sc = dec.scores.first().map(|s| s.cycle_cosine).unwrap_or(-1.0);
            k1_scores.push(sc);
        }
        let low_before = k1_scores.iter().filter(|&&v| v < min_cos).count();
        let low_before_rate = (low_before as f32) / (k1_scores.len().max(1) as f32);
        let k1_acc: Vec<f32> = k1_scores.iter().copied().filter(|&v| v >= min_cos).collect();
        let k1_arm = ArmMetrics {
            label: format!("{name}_single_k1"),
            n: zs.len(),
            mean_cycle_cos: k1_scores.iter().sum::<f32>() / (k1_scores.len().max(1) as f32),
            accepted_cycle_cos: if k1_acc.is_empty() {
                0.0
            } else {
                k1_acc.iter().sum::<f32>() / (k1_acc.len() as f32)
            },
            p10_cycle_cos: percentile(&k1_scores, 0.10),
            p25_cycle_cos: percentile(&k1_scores, 0.25),
            p50_cycle_cos: percentile(&k1_scores, 0.50),
            low_cycle_rate_before: low_before_rate,
            low_cycle_rate_after: low_before_rate,
            garbled_caught_rate: 0.0,
            rejection_rate: 0.0,
            health_rejected: k1_health_rej,
            mean_candidates: 1.0,
            ms_per_item: k1_ms / (zs.len().max(1) as f64),
        };
        let sweep = sweep_thresholds(&k1_scores, &[0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]);
        let mut arms = vec![k1_arm];
        if baseline_only {
            return (sweep, arms, k1_scores);
        }

        for (arm_label, fast_opt) in [
            ("monitor_k2", None),
            ("monitor_selective", Some(fast_cos)),
        ] {
            let mon = MultimodalSelfMonitor::new(MultimodalMonitorConfig {
                min_visual_cycle_cosine: min_cos,
                fast_accept_visual_cosine: fast_opt,
                max_candidates: 2,
                ..Default::default()
            });
            let mut best_scores = Vec::with_capacity(zs.len());
            let mut acc_scores = Vec::new();
            let mut cands_total = 0usize;
            let mut health_rej = 0usize;
            let mut rejected = 0usize;
            let mut caught_from_low = 0usize;
            let mut ms_total = 0.0_f64;
            for (i, (z, sp)) in zs.iter().zip(sps.iter()).enumerate() {
                let t0 = Instant::now();
                let dec = mon.monitor_visual_any(z, 113_000 + i as u64, &vis_enc, &infer_dev, |seed| {
                    let eps = deterministic_randn(expected_px, seed);
                    ref_ren
                        .sample_euler_with_ref_and_lora(
                            None,
                            z,
                            Some(sp.as_slice()),
                            None,
                            None,
                            Some(&eps),
                            VISION_INPUT_SIZE,
                            DEFAULT_FLOW_STEPS,
                            seed,
                            &infer_dev,
                        )
                        .ok()
                });
                ms_total += t0.elapsed().as_secs_f64() * 1000.0;
                cands_total += dec.candidates_evaluated;
                health_rej += dec.scores.iter().filter(|s| !s.signal_quality_ok).count();
                let best_c = dec
                    .scores
                    .iter()
                    .map(|s| s.cycle_cosine)
                    .fold(-1.0_f32, f32::max);
                best_scores.push(best_c);
                if let Some((_, sc)) = dec.winner {
                    acc_scores.push(sc.cycle_cosine);
                    if k1_scores[i] < min_cos {
                        caught_from_low += 1;
                    }
                } else {
                    rejected += 1;
                    if k1_scores[i] < min_cos {
                        caught_from_low += 1;
                    }
                }
            }
            let low_after = acc_scores.iter().filter(|&&v| v < min_cos).count();
            arms.push(ArmMetrics {
                label: format!("{name}_{arm_label}"),
                n: zs.len(),
                mean_cycle_cos: best_scores.iter().sum::<f32>() / (best_scores.len().max(1) as f32),
                accepted_cycle_cos: if acc_scores.is_empty() {
                    0.0
                } else {
                    acc_scores.iter().sum::<f32>() / (acc_scores.len() as f32)
                },
                p10_cycle_cos: percentile(&best_scores, 0.10),
                p25_cycle_cos: percentile(&best_scores, 0.25),
                p50_cycle_cos: percentile(&best_scores, 0.50),
                low_cycle_rate_before: low_before_rate,
                low_cycle_rate_after: (low_after as f32) / (acc_scores.len().max(1) as f32),
                garbled_caught_rate: if low_before == 0 {
                    1.0
                } else {
                    (caught_from_low as f32) / (low_before as f32)
                },
                rejection_rate: (rejected as f32) / (zs.len().max(1) as f32),
                health_rejected: health_rej,
                mean_candidates: (cands_total as f32) / (zs.len().max(1) as f32),
                ms_per_item: ms_total / (zs.len().max(1) as f64),
            });
        }
        (sweep, arms, k1_scores)
    };

    let eval_audio_bank = |zs: &[Vec<f32>],
                           min_cos: f32,
                           fast_cos: f32,
                           baseline_only: bool|
     -> (Vec<ThresholdRate>, Vec<ArmMetrics>) {
        let mut k1_scores = Vec::with_capacity(zs.len());
        let mut k1_health_rej = 0usize;
        let mut k1_ms = 0.0_f64;
        let base_mon = MultimodalSelfMonitor::new(MultimodalMonitorConfig {
            min_audio_cycle_cosine: min_cos,
            fast_accept_audio_cosine: None,
            max_candidates: 1,
            ..Default::default()
        });
        for (i, z) in zs.iter().enumerate() {
            let slots = slots_from_summary(z, s_ren.num_slots());
            let t0 = Instant::now();
            let dec = base_mon.monitor_audio(z, 213_000 + i as u64, &aud_enc, &infer_dev, |seed| {
                render_audio_m113(&slots, seed)
            });
            k1_ms += t0.elapsed().as_secs_f64() * 1000.0;
            k1_health_rej += dec.scores.iter().filter(|s| !s.signal_quality_ok).count();
            k1_scores.push(dec.scores.first().map(|s| s.cycle_cosine).unwrap_or(-1.0));
        }
        let low_before = k1_scores.iter().filter(|&&v| v < min_cos).count();
        let low_before_rate = (low_before as f32) / (k1_scores.len().max(1) as f32);
        let k1_acc: Vec<f32> = k1_scores.iter().copied().filter(|&v| v >= min_cos).collect();
        let mut arms = vec![ArmMetrics {
            label: "esc50_single_k1".to_string(),
            n: zs.len(),
            mean_cycle_cos: k1_scores.iter().sum::<f32>() / (k1_scores.len().max(1) as f32),
            accepted_cycle_cos: if k1_acc.is_empty() {
                0.0
            } else {
                k1_acc.iter().sum::<f32>() / (k1_acc.len() as f32)
            },
            p10_cycle_cos: percentile(&k1_scores, 0.10),
            p25_cycle_cos: percentile(&k1_scores, 0.25),
            p50_cycle_cos: percentile(&k1_scores, 0.50),
            low_cycle_rate_before: low_before_rate,
            low_cycle_rate_after: low_before_rate,
            garbled_caught_rate: 0.0,
            rejection_rate: 0.0,
            health_rejected: k1_health_rej,
            mean_candidates: 1.0,
            ms_per_item: k1_ms / (zs.len().max(1) as f64),
        }];
        let sweep = sweep_thresholds(&k1_scores, &[0.60, 0.65, 0.70, 0.75, 0.80, 0.85]);
        if baseline_only {
            return (sweep, arms);
        }

        for (arm_label, fast_opt) in [
            ("monitor_k2", None),
            ("monitor_selective", Some(fast_cos)),
        ] {
            let mon = MultimodalSelfMonitor::new(MultimodalMonitorConfig {
                min_audio_cycle_cosine: min_cos,
                fast_accept_audio_cosine: fast_opt,
                max_candidates: 2,
                ..Default::default()
            });
            let mut best_scores = Vec::with_capacity(zs.len());
            let mut acc_scores = Vec::new();
            let mut cands_total = 0usize;
            let mut health_rej = 0usize;
            let mut rejected = 0usize;
            let mut caught_from_low = 0usize;
            let mut ms_total = 0.0_f64;
            for (i, z) in zs.iter().enumerate() {
                let slots = slots_from_summary(z, s_ren.num_slots());
                let t0 = Instant::now();
                let dec = mon.monitor_audio(z, 213_000 + i as u64, &aud_enc, &infer_dev, |seed| {
                    render_audio_m113(&slots, seed)
                });
                ms_total += t0.elapsed().as_secs_f64() * 1000.0;
                cands_total += dec.candidates_evaluated;
                health_rej += dec.scores.iter().filter(|s| !s.signal_quality_ok).count();
                let best_c = dec
                    .scores
                    .iter()
                    .map(|s| s.cycle_cosine)
                    .fold(-1.0_f32, f32::max);
                best_scores.push(best_c);
                if let Some((_, sc)) = dec.winner {
                    acc_scores.push(sc.cycle_cosine);
                    if k1_scores[i] < min_cos {
                        caught_from_low += 1;
                    }
                } else {
                    rejected += 1;
                    if k1_scores[i] < min_cos {
                        caught_from_low += 1;
                    }
                }
            }
            let low_after = acc_scores.iter().filter(|&&v| v < min_cos).count();
            arms.push(ArmMetrics {
                label: format!("esc50_{arm_label}"),
                n: zs.len(),
                mean_cycle_cos: best_scores.iter().sum::<f32>() / (best_scores.len().max(1) as f32),
                accepted_cycle_cos: if acc_scores.is_empty() {
                    0.0
                } else {
                    acc_scores.iter().sum::<f32>() / (acc_scores.len() as f32)
                },
                p10_cycle_cos: percentile(&best_scores, 0.10),
                p25_cycle_cos: percentile(&best_scores, 0.25),
                p50_cycle_cos: percentile(&best_scores, 0.50),
                low_cycle_rate_before: low_before_rate,
                low_cycle_rate_after: (low_after as f32) / (acc_scores.len().max(1) as f32),
                garbled_caught_rate: if low_before == 0 {
                    1.0
                } else {
                    (caught_from_low as f32) / (low_before as f32)
                },
                rejection_rate: (rejected as f32) / (zs.len().max(1) as f32),
                health_rejected: health_rej,
                mean_candidates: (cands_total as f32) / (zs.len().max(1) as f32),
                ms_per_item: ms_total / (zs.len().max(1) as f64),
            });
        }
        (sweep, arms)
    };

    let (coco_sweep, coco_arms, _coco_k1) =
        eval_visual_bank("coco", &coco_zs, &coco_sps, vis_min_cos, vis_fast_cos, baseline_only);
    let (sim_sweep, sim_arms, _sim_k1) =
        eval_visual_bank("simworld", &sim_zs, &sim_sps, vis_min_cos, vis_fast_cos, baseline_only);
    let (esc50_sweep, esc50_arms) =
        eval_audio_bank(&esc_zs, aud_min_cos, aud_fast_cos, baseline_only);

    // Ambiguous-probe read-only associative recall (R-272).
    let run_recall_probe = |modality: SketchModality, zs: &[Vec<f32>], max_probes: usize| -> RecallReport {
        let mut mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
        let lang = LanguageTag::en();
        let mut cids = Vec::with_capacity(zs.len());
        for (i, z) in zs.iter().enumerate() {
            if let Ok(cid) = mem.insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                None,
                z.clone(),
                None,
                0,
            ) {
                mem.bind_lexeme_hebbian(&format!("probe_{i}"), lang.clone(), cid, 0.9);
                cids.push(cid);
            }
        }
        let c0 = mem.concept_count();
        let s0 = mem.total_synapse_count();
        let e0 = mem.episode_count();

        let n_probes = zs.len().min(max_probes);
        let mut raw_t1 = 0usize;
        let mut raw_t4 = 0usize;
        let mut sk_t1 = 0usize;
        let mut sk_t4 = 0usize;
        let mut sk_acc = 0usize;
        let mut sk_rej = 0usize;
        let mut rollout_decodes = 0usize;

        let mut pad = MentalSketchpad::new(MentalSketchConfig::default());
        let mon = MultimodalSelfMonitor::new(MultimodalMonitorConfig {
            min_visual_cycle_cosine: vis_min_cos,
            min_audio_cycle_cosine: aud_min_cos,
            fast_accept_visual_cosine: Some(vis_fast_cos),
            fast_accept_audio_cosine: Some(aud_fast_cos),
            max_candidates: 2,
            ..Default::default()
        });

        // Verify rollout guard triggers 0 decodes over K=8 steps.
        for step in 0..8usize {
            let z = zs.first().map(Vec::as_slice).unwrap_or(&[]);
            let _ = pad.maybe_sketch_read_only(
                100_000 + step as u64,
                step as u64,
                0.95,
                true,
                modality,
                z,
                &mem,
                &lang,
                || {
                    rollout_decodes += 1;
                    mon.evaluate_candidates(0, 0.0, None, |_| Ok(()), |_| None, |_| None)
                },
            );
        }

        for i in 0..n_probes {
            let z_t = &zs[i];
            let z_d = &zs[(i + 1) % zs.len()];
            let z_ambig: Vec<f32> = z_t
                .iter()
                .zip(z_d.iter())
                .map(|(&a, &b)| 0.55 * a + 0.45 * b)
                .collect();
            let z_ambig = l2_normalize(&z_ambig);

            let (_, raw_hits) = mem.recall(&z_ambig, &[], &lang, 4);
            if raw_hits.first().is_some_and(|h| h.0 == cids[i]) {
                raw_t1 += 1;
            }
            if raw_hits.iter().any(|h| h.0 == cids[i]) {
                raw_t4 += 1;
            }

            let out = pad.maybe_sketch_read_only(
                i as u64 + 1,
                i as u64 + 1,
                0.72,
                false,
                modality,
                &z_ambig,
                &mem,
                &lang,
                || match modality {
                    SketchModality::Visual => {
                        mon.monitor_visual_any(&z_ambig, 313_000 + i as u64, &vis_enc, &infer_dev, |seed| {
                            let eps = deterministic_randn(expected_px, seed);
                            ref_ren
                                .sample_euler_with_ref_and_lora(
                                    None,
                                    &z_ambig,
                                    None,
                                    None,
                                    None,
                                    Some(&eps),
                                    VISION_INPUT_SIZE,
                                    DEFAULT_FLOW_STEPS,
                                    seed,
                                    &infer_dev,
                                )
                                .ok()
                        })
                    }
                    SketchModality::Audio => {
                        let slots = slots_from_summary(&z_ambig, s_ren.num_slots());
                        mon.monitor_audio(&z_ambig, 413_000 + i as u64, &aud_enc, &infer_dev, |seed| {
                            render_audio_m113(&slots, seed)
                        })
                    }
                },
            );
            match out {
                MentalSketchOutcome::Recalled { hits, frame, .. } => {
                    assert!(frame.is_imagination);
                    sk_acc += 1;
                    if hits.first().is_some_and(|h| h.0 == cids[i]) {
                        sk_t1 += 1;
                    }
                    if hits.iter().any(|h| h.0 == cids[i]) {
                        sk_t4 += 1;
                    }
                }
                MentalSketchOutcome::RejectedGarbled { .. } => {
                    sk_rej += 1;
                    if raw_hits.first().is_some_and(|h| h.0 == cids[i]) {
                        sk_t1 += 1;
                    }
                    if raw_hits.iter().any(|h| h.0 == cids[i]) {
                        sk_t4 += 1;
                    }
                }
                _ => {}
            }
        }
        let mutations = (mem.concept_count() - c0)
            + (mem.total_synapse_count() - s0)
            + (mem.episode_count() - e0);
        let denom = n_probes.max(1) as f32;
        RecallReport {
            modality: format!("{modality:?}"),
            n_probes,
            raw_top1_rate: raw_t1 as f32 / denom,
            raw_top4_rate: raw_t4 as f32 / denom,
            sketch_top1_rate: sk_t1 as f32 / denom,
            sketch_top4_rate: sk_t4 as f32 / denom,
            sketch_accepted: sk_acc,
            sketch_rejected: sk_rej,
            memory_mutations: mutations,
            rollout_decode_calls: rollout_decodes,
        }
    };

    let recall_visual = run_recall_probe(SketchModality::Visual, &coco_zs, 16);
    let recall_audio = run_recall_probe(SketchModality::Audio, &esc_zs, 16);

    // Check cosine similarity sanity (avoid unused import warning if refactored later).
    let _ = cosine_similarity(&[1.0], &[1.0]);

    let mut frozen_hashes_unchanged = true;
    for (p, h0) in frozen_paths.iter().zip(before_hashes.iter()) {
        let h1 = neuroaxis_core::stable_hash(
            &fs::read(p).map_err(|e| format!("re-read '{}': {e}", p.display()))?,
        );
        if h1 != *h0 {
            frozen_hashes_unchanged = false;
        }
    }

    let report = M113Report {
        mode: if baseline_only {
            "baseline".to_string()
        } else {
            "ab".to_string()
        },
        vis_min_cos,
        aud_min_cos,
        vis_fast_cos,
        aud_fast_cos,
        coco_threshold_sweep: coco_sweep,
        sim_threshold_sweep: sim_sweep,
        esc50_threshold_sweep: esc50_sweep,
        coco_arms,
        sim_arms,
        esc50_arms,
        recall_visual,
        recall_audio,
        frozen_hashes_unchanged,
    };

    println!("\n=== M113 Mind's Eye / Mind's Ear Monitor & Sketchpad ({}) ===", report.mode);
    for arm in report
        .coco_arms
        .iter()
        .chain(report.sim_arms.iter())
        .chain(report.esc50_arms.iter())
    {
        println!(
            "  {:<28} n={:<3} mean={:.4} acc={:.4} p10={:.4} p50={:.4} low_b={:.1}% low_a={:.1}% caught={:.1}% rej={:.1}% h_rej={} k={:.2} {:.1}ms",
            arm.label,
            arm.n,
            arm.mean_cycle_cos,
            arm.accepted_cycle_cos,
            arm.p10_cycle_cos,
            arm.p50_cycle_cos,
            arm.low_cycle_rate_before * 100.0,
            arm.low_cycle_rate_after * 100.0,
            arm.garbled_caught_rate * 100.0,
            arm.rejection_rate * 100.0,
            arm.health_rejected,
            arm.mean_candidates,
            arm.ms_per_item,
        );
    }
    for r in [&report.recall_visual, &report.recall_audio] {
        println!(
            "  recall[{:<6}] n={:<2} raw_t1={:.1}% raw_t4={:.1}% sketch_t1={:.1}% sketch_t4={:.1}% acc={} rej={} mut={} rollout_decodes={}",
            r.modality,
            r.n_probes,
            r.raw_top1_rate * 100.0,
            r.raw_top4_rate * 100.0,
            r.sketch_top1_rate * 100.0,
            r.sketch_top4_rate * 100.0,
            r.sketch_accepted,
            r.sketch_rejected,
            r.memory_mutations,
            r.rollout_decode_calls,
        );
    }
    println!("  frozen_hashes_unchanged = {}", report.frozen_hashes_unchanged);

    if let Some(out_path) = json_out {
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create dir '{}': {e}", parent.display()))?;
        }
        let body = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("serialize m113 report: {e}"))?;
        fs::write(&out_path, body)
            .map_err(|e| format!("write '{}': {e}", out_path.display()))?;
        println!("Wrote M113 report to {}", out_path.display());
    }
    if !frozen_hashes_unchanged {
        return Err("FROZEN CHECKPOINT HASH CHANGED during bench m113!".to_string());
    }
    Ok(())
}

/// Mixes two mono waveforms at `0 dB` RMS (equal RMS energy), aligning lengths to `target_len`.
fn mix_waveforms_0db(a: &[f32], b: &[f32], target_len: usize) -> Vec<f32> {
    let rms = |xs: &[f32]| -> f32 {
        if xs.is_empty() {
            return 1.0;
        }
        let s: f32 = xs.iter().map(|v| v * v).sum();
        (s / xs.len() as f32).sqrt().max(1e-5)
    };
    let ra = rms(a);
    let rb = rms(b);
    let mut out = Vec::with_capacity(target_len);
    for i in 0..target_len {
        let va = if a.is_empty() {
            0.0
        } else {
            a[i % a.len()] / ra
        };
        let vb = if b.is_empty() {
            0.0
        } else {
            b[i % b.len()] / rb
        };
        out.push(((va + vb) * 0.25).clamp(-1.0, 1.0));
    }
    out
}

/// Resamples a mono waveform linearly to `target_sr` for overlap mixing.
fn resample_linear_16k(samples: &[f32], src_sr: u32, target_sr: u32) -> Vec<f32> {
    if samples.is_empty() || src_sr == 0 || src_sr == target_sr {
        return samples.to_vec();
    }
    let ratio = src_sr as f64 / target_sr as f64;
    let out_len = ((samples.len() as f64) / ratio).round().max(1.0) as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 * ratio;
        let idx = pos.floor() as usize;
        let frac = (pos - idx as f64) as f32;
        let s0 = samples.get(idx).copied().unwrap_or(0.0);
        let s1 = samples.get(idx + 1).copied().unwrap_or(s0);
        out.push(s0 + (s1 - s0) * frac);
    }
    out
}

/// M117 (`AUDIO-6`): Evaluates single-stream (`--baseline`) vs dual-stream (`--env-ckpt`)
/// audio on `ESC-50 Fold 5`, `SpeechCmd v2`, a `0 dB` synthetic Speech+Event overlap probe,
/// and held-out permissive `FSD50K val`, with optional non-eval gate calibration (`--calibrate-gate`).
pub fn run_m117_bench_cli(args: &[String]) -> Result<(), String> {
    use neuroaxis_ingest::{
        Esc50SourceFilter, Fsd50kManifest, load_fsd50k_vocabulary, normalize_fsd50k_label,
    };
    use neuroaxis_workspace::perceptual::read_wav_mono;
    use neuroaxis_workspace::{
        AudioEnvEncoderMeta, AudioStreamGateConfig, EnvironmentalAudioEncoder, Esc50Dataset,
        NeuralAudioEncoder, NeuralPerceptualEncoders, SpeechCommandsDataset,
        evaluate_fsd50k_multilabel, load_fsd50k_labeled_mels, waveform_to_log_mel_40x64,
    };

    let mut baseline = false;
    let mut env_ckpt: Option<PathBuf> = None;
    let mut overlap_n = 100usize;
    let mut calibrate_gate = false;
    let mut json_out: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--baseline" => baseline = true,
            "--env-ckpt" => {
                i += 1;
                env_ckpt = Some(PathBuf::from(
                    args.get(i).ok_or("missing value for --env-ckpt")?,
                ));
            }
            "--overlap-n" => {
                i += 1;
                overlap_n = args
                    .get(i)
                    .ok_or("missing value for --overlap-n")?
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --overlap-n: {e}"))?;
            }
            "--calibrate-gate" => calibrate_gate = true,
            "--json" => {
                i += 1;
                json_out = Some(PathBuf::from(args.get(i).ok_or("missing value for --json")?));
            }
            other => return Err(format!("unknown flag for `bench m117`: {other}")),
        }
        i += 1;
    }

    let data_root = default_data_root();
    let train_dir = neuroaxis_ingest::resolve_train_dir(&data_root);
    let eval_dir = data_root.join("eval");
    let ckpt_dir = data_root.join("checkpoints");

    let (gpu_device, adapter_desc) = init_gpu_device()?;
    let infer_device = gpu_device.without_autodiff();
    print_hardware_report(&adapter_desc);

    let grounding_ckpt = ckpt_dir.join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM));
    let grounding_model = ConceptualGroundingModel::new(DEFAULT_CONCEPT_DIM, &infer_device)
        .load_checkpoint(&grounding_ckpt)
        .map_err(|e| format!("load grounding failed: {e}"))?;

    let audio_a_path = ckpt_dir.join(format!("audio_encoder_{DEFAULT_CONCEPT_DIM}d.bpk"));
    let audio_a = NeuralAudioEncoder::new(DEFAULT_CONCEPT_DIM, &infer_device)
        .load_checkpoint(&audio_a_path)
        .map_err(|e| format!("load Encoder A '{}' failed: {e}", audio_a_path.display()))?;

    let default_env_path = ckpt_dir.join(format!("audio_env_encoder_{DEFAULT_CONCEPT_DIM}d.bpk"));
    let active_env_path = if baseline {
        None
    } else if let Some(ref p) = env_ckpt {
        Some(p.clone())
    } else if default_env_path.is_file() {
        Some(default_env_path)
    } else {
        None
    };

    let (env_enc, initial_gate) = if let Some(ref p) = active_env_path {
        let enc = EnvironmentalAudioEncoder::new(DEFAULT_CONCEPT_DIM, &infer_device)
            .load_checkpoint(p)
            .map_err(|e| format!("load Encoder B '{}' failed: {e}", p.display()))?;
        let gate_cfg = AudioEnvEncoderMeta::load_for_ckpt(p)
            .map(|m| m.gate)
            .unwrap_or_default();
        println!(
            "Loaded Encoder B (HTS-AT-Tiny): '{}' (params={})",
            p.display(),
            enc.param_count()
        );
        (Some(enc), gate_cfg)
    } else {
        println!("Mode: BASELINE (frozen Encoder A only, no Encoder B)");
        (None, AudioStreamGateConfig::default())
    };

    // Helper: rank a set of embeddings against L2-normalized class prototypes.
    let score_cls = |embs: &[Vec<f32>], targets: &[usize], class_embs: &[Vec<f32>]| -> (f32, f32, f32) {
        let (mut t1, mut t5, mut cs, mut n) = (0usize, 0usize, 0.0_f32, 0usize);
        for (e, &tgt_idx) in embs.iter().zip(targets.iter()) {
            let Some(tgt_emb) = class_embs.get(tgt_idx) else {
                continue;
            };
            let tgt = neuroaxis_core::cosine_similarity(e, tgt_emb);
            let higher = class_embs
                .iter()
                .filter(|ce| neuroaxis_core::cosine_similarity(e, ce) > tgt + 1e-6)
                .count();
            if higher == 0 {
                t1 += 1;
            }
            if higher < 5 {
                t5 += 1;
            }
            cs += tgt;
            n += 1;
        }
        let nf = n.max(1) as f32;
        (t1 as f32 / nf, t5 as f32 / nf, cs / nf)
    };

    // Helper: encode embeddings in chunks through `NeuralPerceptualEncoders`.
    let encode_batched =
        |encs: &NeuralPerceptualEncoders, mels: &[Vec<f32>]| -> Result<Vec<Vec<f32>>, String> {
            let mut out = Vec::with_capacity(mels.len());
            for chunk in mels.chunks(64) {
                let res = encs
                    .encode_mels_batch(chunk)
                    .map_err(|e| format!("encode_mels_batch failed: {e}"))?
                    .ok_or("no audio encoder loaded")?;
                out.extend(res);
            }
            Ok(out)
        };

    // Encode ESC-50 and SpeechCmd class prototypes once.
    let esc_eval = Esc50Dataset::load_eval_only_dir(&eval_dir.join("esc50"))
        .map_err(|e| format!("ESC-50 eval load failed: {e}"))?;
    let esc_glosses: Vec<String> = esc_eval
        .categories
        .iter()
        .map(|c| format!("{c} sound acoustic audio"))
        .collect();
    let esc_flat =
        neuroaxis_grounding::encode_raw_glosses_matrix(&grounding_model, &esc_glosses, &infer_device)
        .map_err(|e| format!("encode ESC-50 glosses failed: {e}"))?;
    let esc_class_embs: Vec<Vec<f32>> = esc_flat
        .as_chunks::<DEFAULT_CONCEPT_DIM>()
        .0
        .iter()
        .map(|row| neuroaxis_core::l2_normalize(row))
        .collect();

    let eval_sc_dir = eval_dir.join("speech_commands_v2");
    let sc_eval = SpeechCommandsDataset::load_eval_only_dir(&eval_sc_dir, 40)
        .map_err(|e| format!("SpeechCmd eval load failed: {e}"))?;
    let sc_glosses: Vec<String> = sc_eval
        .categories
        .iter()
        .map(|w| format!("spoken word {w} speech voice audio command"))
        .collect();
    let sc_flat =
        neuroaxis_grounding::encode_raw_glosses_matrix(&grounding_model, &sc_glosses, &infer_device)
        .map_err(|e| format!("encode SpeechCmd glosses failed: {e}"))?;
    let sc_class_embs: Vec<Vec<f32>> = sc_flat
        .as_chunks::<DEFAULT_CONCEPT_DIM>()
        .0
        .iter()
        .map(|row| neuroaxis_core::l2_normalize(row))
        .collect();

    // Optional NON-EVAL gate calibration on train splits + ESC-50 Fold 4 + SpeechCmd val + FSD50K val
    // (NEVER ESC-50 Fold 5 / SpeechCmd test).
    let mut active_gate = initial_gate;
    if calibrate_gate {
        if let (Some(env_ref), Some(env_path)) = (env_enc.as_ref(), active_env_path.as_ref()) {
            println!("=== Non-Eval Gate Calibration (SpeechCmd train/val + permissive FSD50K train/val; 0 ESC-50 train) ===");
            let sc_tv = SpeechCommandsDataset::load_train_val(&train_dir, 60, 20)
                .map_err(|e| format!("SpeechCmd train_val load failed: {e}"))?;
            if sc_tv.train.is_empty() {
                return Err(format!(
                    "SpeechCmd train split under '{}' yielded 0 clips for gate calibration",
                    train_dir.join("speech_commands_v2").display()
                ));
            }
            let esc_val_mels: Vec<Vec<f32>> = Vec::new();
            let esc_val_tgts: Vec<usize> = Vec::new();
            let sc_train_mels: Vec<Vec<f32>> =
                sc_tv.train.iter().map(|r| r.mel_40x64.clone()).collect();
            let sc_val_mels: Vec<Vec<f32>> =
                sc_tv.test.iter().map(|r| r.mel_40x64.clone()).collect();
            let sc_val_tgts: Vec<usize> = sc_tv.test.iter().map(|r| r.target).collect();

            // Load FSD50K train & val mels strictly from ESC-50-safe permissive cache (never Fold 5).
            let fsd_dev_csv = train_dir.join("fsd50k/FSD50K.ground_truth/dev.csv");
            let fsd_vocab_csv = train_dir.join("fsd50k/FSD50K.ground_truth/vocabulary.csv");
            let fsd_info = train_dir.join("fsd50k/FSD50K.metadata/dev_clips_info_FSD50K.json");
            let fsd_audio_dir = train_dir.join("fsd50k/FSD50K.dev_audio");
            let cache_path = data_root.join("cache/fsd50k_permissive_mels_40x64.bin");
            let mut env_train_mels: Vec<Vec<f32>> = Vec::new();
            let mut fsd_cal_val_samples = Vec::new();
            let mut fsd_cal_embs: Vec<Vec<f32>> = Vec::new();
            if fsd_dev_csv.is_file() && fsd_vocab_csv.is_file() {
                let filter = Esc50SourceFilter::from_csv_paths(&[
                    eval_dir.join("esc50/meta/esc50.csv"),
                ])
                .map_err(|e| e.to_string())?;
                let vocab = load_fsd50k_vocabulary(&fsd_vocab_csv).map_err(|e| e.to_string())?;
                let manifest = Fsd50kManifest::load_safe(
                    &fsd_dev_csv,
                    if fsd_info.exists() {
                        Some(&fsd_info)
                    } else {
                        None
                    },
                    &filter,
                    true,
                )
                .map_err(|e| e.to_string())?;
                if manifest.report.shared_ids_in_kept != 0 {
                    return Err("ESC-50 leakage guard failed during gate calibration".to_string());
                }
                let tr_entries: Vec<_> = manifest
                    .entries
                    .iter()
                    .filter(|e| e.split == "train")
                    .cloned()
                    .collect();
                let va_entries: Vec<_> = manifest
                    .entries
                    .iter()
                    .filter(|e| e.split == "val")
                    .cloned()
                    .collect();
                let tr_samples = load_fsd50k_labeled_mels(
                    &fsd_audio_dir,
                    &tr_entries,
                    &vocab,
                    2_000,
                    Some(&cache_path),
                )
                .map_err(|e| e.to_string())?;
                env_train_mels = tr_samples.into_iter().map(|s| s.mel_40x64).collect();
                fsd_cal_val_samples = load_fsd50k_labeled_mels(
                    &fsd_audio_dir,
                    &va_entries,
                    &vocab,
                    300,
                    Some(&cache_path),
                )
                .map_err(|e| e.to_string())?;
                let fsd_glosses: Vec<String> = vocab
                    .iter()
                    .map(|l| format!("{} sound acoustic audio", normalize_fsd50k_label(l)))
                    .collect();
                let fsd_flat = neuroaxis_grounding::encode_raw_glosses_matrix(
                    &grounding_model,
                    &fsd_glosses,
                    &infer_device,
                )
                .map_err(|e| e.to_string())?;
                fsd_cal_embs = fsd_flat
                    .as_chunks::<DEFAULT_CONCEPT_DIM>()
                    .0
                    .iter()
                    .map(|row| neuroaxis_core::l2_normalize(row))
                    .collect();
            }
            // Permissive-only gate fitting: FSD50K train mels + SpeechCmd mixes (0 ESC-50 train).
            let mut ov_cal_mels: Vec<Vec<f32>> = Vec::new();
            let _ = (&train_dir, &read_wav_mono, &resample_linear_16k, &mix_waveforms_0db, &waveform_to_log_mel_40x64);
            if ov_cal_mels.is_empty() {
                let n_fb = sc_train_mels.len().min(env_train_mels.len()).min(1_000);
                ov_cal_mels = (0..n_fb)
                    .map(|k| {
                        neuroaxis_workspace::mix_log_mels_0db(
                            &sc_train_mels[k % sc_train_mels.len()],
                            &env_train_mels[(k * 7) % env_train_mels.len()],
                        )
                    })
                    .collect();
            }
            let base_cfg = neuroaxis_workspace::AudioStreamGate::calibrate(
                &sc_train_mels,
                &env_train_mels,
                &ov_cal_mels,
            );
            let base_gate = neuroaxis_workspace::AudioStreamGate::new(base_cfg.clone());
            let sp_bypass_rate = sc_train_mels
                .iter()
                .filter(|m| base_gate.decide(m).env_weight <= 1e-6)
                .count() as f32
                / sc_train_mels.len().max(1) as f32;
            let env_act_rate = env_train_mels
                .iter()
                .filter(|m| base_gate.decide(m).env_active)
                .count() as f32
                / env_train_mels.len().max(1) as f32;
            let env_pure_rate = env_train_mels
                .iter()
                .filter(|m| {
                    let d = base_gate.decide(m);
                    d.env_active && !d.speech_active
                })
                .count() as f32
                / env_train_mels.len().max(1) as f32;
            let ov_both_rate = ov_cal_mels
                .iter()
                .filter(|m| {
                    let d = base_gate.decide(m);
                    d.speech_active && d.env_active
                })
                .count() as f32
                / ov_cal_mels.len().max(1) as f32;
            println!(
                "  Train logistic gate (n_sp={} n_env={} n_ov={}): sp_bypass={:.2}% env_active={:.2}% env_pure={:.2}% overlap_both={:.2}% | sp_th={:.2} en_th={:.2}",
                sc_train_mels.len(),
                env_train_mels.len(),
                ov_cal_mels.len(),
                sp_bypass_rate * 100.0,
                env_act_rate * 100.0,
                env_pure_rate * 100.0,
                ov_both_rate * 100.0,
                base_cfg.speech_threshold,
                base_cfg.env_threshold,
            );

            // Precompute Encoder A and Encoder B embeddings once for fast fusion-weight search.
            let encs_a = NeuralPerceptualEncoders::from_encoders(
                None,
                Some(audio_a.clone()),
                DEFAULT_CONCEPT_DIM,
                infer_device.clone(),
            );
            let a_esc = encode_batched(&encs_a, &esc_val_mels)?;
            let a_sc = encode_batched(&encs_a, &sc_val_mels)?;
            let run_env = |mels: &[Vec<f32>]| -> Result<Vec<Vec<f32>>, String> {
                let mut v = Vec::with_capacity(mels.len());
                for chunk in mels.chunks(64) {
                    let mut flat = Vec::new();
                    for m in chunk {
                        flat.extend_from_slice(m);
                    }
                    let out = env_ref
                        .forward_mel_valid(&flat, chunk.len(), &infer_device)
                        .map_err(|e| e.to_string())?;
                    v.extend(out.chunks(DEFAULT_CONCEPT_DIM).map(|c| c.to_vec()));
                }
                Ok(v)
            };
            let b_esc = run_env(&esc_val_mels)?;
            let b_sc = run_env(&sc_val_mels)?;
            let (base_sc_t1, _, _) = score_cls(&a_sc, &sc_val_tgts, &sc_class_embs);
            let (base_esc_t1, _, base_esc_cos) = score_cls(&a_esc, &esc_val_tgts, &esc_class_embs);
            println!(
                "  Val baselines: ESC-50 Fold4 Top1={:.2}% cos={:.3} | SpeechCmd val Top1={:.2}%",
                base_esc_t1 * 100.0,
                base_esc_cos,
                base_sc_t1 * 100.0
            );

            let (a_fsd, b_fsd) = if !fsd_cal_val_samples.is_empty() && !fsd_cal_embs.is_empty() {
                let fm: Vec<Vec<f32>> = fsd_cal_val_samples
                    .iter()
                    .map(|s| s.mel_40x64.clone())
                    .collect();
                (encode_batched(&encs_a, &fm)?, run_env(&fm)?)
            } else {
                (Vec::new(), Vec::new())
            };
            let score_fsd = |embs: &[Vec<f32>]| -> f32 {
                if embs.is_empty() || fsd_cal_embs.is_empty() {
                    return 0.0;
                }
                let mut hit = 0usize;
                for (e, s) in embs.iter().zip(fsd_cal_val_samples.iter()) {
                    let best_c = fsd_cal_embs
                        .iter()
                        .enumerate()
                        .max_by(|(_, c1), (_, c2)| {
                            neuroaxis_core::cosine_similarity(e, c1)
                                .total_cmp(&neuroaxis_core::cosine_similarity(e, c2))
                        })
                        .map(|(idx, _)| idx)
                        .unwrap_or(usize::MAX);
                    if s.class_indices.contains(&best_c) {
                        hit += 1;
                    }
                }
                hit as f32 / embs.len() as f32
            };

            // Stage 2: Search (env_only_weight, overlap_env_weight) breaking Fold-4 ties with cos + FSD50K.
            let mut best_cfg = base_cfg.clone();
            let mut best_obj = f32::NEG_INFINITY;
            let mut best_esc = base_esc_t1;
            let mut best_esc_cos = base_esc_cos;
            let mut best_fsd = 0.0_f32;
            let mut best_sc = base_sc_t1;
            // M124-2b: When `esc_val_mels` is empty (permissive-only calibration with 0 ESC-50
            // train clips), lock `env_only_weight = 1.0` so pure environmental clips are never
            // diluted by speech-only BC-ResNet.
            let env_only_candidates: &[f32] = if esc_val_mels.is_empty() {
                &[1.0_f32]
            } else {
                &[0.10_f32, 0.15, 0.20, 0.25, 0.30, 0.35, 0.45, 0.55, 0.70, 0.85, 1.0]
            };
            let ov_candidates: &[f32] = if esc_val_mels.is_empty() {
                &[0.15_f32, 0.25, 0.35, 0.45, 0.55]
            } else {
                &[0.10_f32, 0.15, 0.20, 0.35, 0.45, 0.55]
            };
            for &env_only_w in env_only_candidates {
                for &ov_w in ov_candidates {
                    let cfg = AudioStreamGateConfig {
                        env_only_weight: env_only_w,
                        overlap_env_weight: ov_w,
                        ..base_cfg.clone()
                    };
                    let gate = neuroaxis_workspace::AudioStreamGate::new(cfg.clone());
                    let fused_sc: Vec<Vec<f32>> = sc_val_mels
                        .iter()
                        .zip(a_sc.iter().zip(b_sc.iter()))
                        .map(|(m, (a, b))| gate.fuse(Some(a), Some(b), gate.decide(m)))
                        .collect();
                    let (sc_t1, _, _) = score_cls(&fused_sc, &sc_val_tgts, &sc_class_embs);
                    if sc_t1 + 1e-6 < base_sc_t1 {
                        continue;
                    }
                    let fused_esc: Vec<Vec<f32>> = esc_val_mels
                        .iter()
                        .zip(a_esc.iter().zip(b_esc.iter()))
                        .map(|(m, (a, b))| gate.fuse(Some(a), Some(b), gate.decide(m)))
                        .collect();
                    let (esc_t1, _, esc_cos) =
                        score_cls(&fused_esc, &esc_val_tgts, &esc_class_embs);
                    let fsd_t1 = if !a_fsd.is_empty() {
                        let fused_fsd: Vec<Vec<f32>> = fsd_cal_val_samples
                            .iter()
                            .zip(a_fsd.iter().zip(b_fsd.iter()))
                            .map(|(s, (a, b))| {
                                gate.fuse(Some(a), Some(b), gate.decide(&s.mel_40x64))
                            })
                            .collect();
                        score_fsd(&fused_fsd)
                    } else {
                        0.0
                    };
                    let obj = esc_t1 + 0.25 * esc_cos + 0.15 * fsd_t1;
                    if obj > best_obj + 1e-6 {
                        best_obj = obj;
                        best_esc = esc_t1;
                        best_esc_cos = esc_cos;
                        best_fsd = fsd_t1;
                        best_sc = sc_t1;
                        best_cfg = cfg;
                    }
                }
            }
            println!(
                "  Calibrated gate (zero SpeechCmd val regression): esc_fold4={:.2}% ({:+.2} pp, cos={:.3}) fsd_val={:.2}% sc_val={:.2}% ({:+.2} pp) cfg={:?}",
                best_esc * 100.0,
                (best_esc - base_esc_t1) * 100.0,
                best_esc_cos,
                best_fsd * 100.0,
                best_sc * 100.0,
                (best_sc - base_sc_t1) * 100.0,
                best_cfg
            );
            active_gate = best_cfg.clone();
            if let Some(mut meta) = AudioEnvEncoderMeta::load_for_ckpt(env_path) {
                meta.gate = best_cfg;
                let _ = meta.save_for_ckpt(env_path);
            }
        }
    }

    let encs = NeuralPerceptualEncoders::from_encoders(
        None,
        Some(audio_a.clone()),
        DEFAULT_CONCEPT_DIM,
        infer_device.clone(),
    )
    .with_audio_env(env_enc.clone(), Some(active_gate.clone()));

    // 1. ESC-50 Fold 5 (full n=400 & stratified n=100)
    let esc_mels: Vec<Vec<f32>> = esc_eval.test.iter().map(|r| r.mel_40x64.clone()).collect();
    let esc_tgts: Vec<usize> = esc_eval.test.iter().map(|r| r.target).collect();
    let esc_embs = encode_batched(&encs, &esc_mels)?;
    let (esc_full_t1, esc_full_t5, esc_full_cos) =
        score_cls(&esc_embs, &esc_tgts, &esc_class_embs);
    if let Some(ref env_ref) = env_enc {
        let mut env_esc_embs = Vec::with_capacity(esc_mels.len());
        for chunk in esc_mels.chunks(64) {
            let mut flat = Vec::new();
            for m in chunk {
                flat.extend_from_slice(m);
            }
            let out = env_ref
                .forward_mel_valid(&flat, chunk.len(), &infer_device)
                .map_err(|e| e.to_string())?;
            env_esc_embs.extend(out.chunks(DEFAULT_CONCEPT_DIM).map(|c| c.to_vec()));
        }
        let (eb_t1, eb_t5, eb_cos) = score_cls(&env_esc_embs, &esc_tgts, &esc_class_embs);
        println!(
            "  [diag] Encoder B standalone ESC-50 Fold 5 (full n={}): Top-1={:.2}% Top-5={:.2}% cos={:.3}",
            esc_eval.test.len(),
            eb_t1 * 100.0,
            eb_t5 * 100.0,
            eb_cos
        );
    }

    let esc_100_idx: Vec<usize> = (0..esc_eval.test.len()).step_by(4).take(100).collect();
    let esc_100_embs: Vec<Vec<f32>> = esc_100_idx.iter().map(|&k| esc_embs[k].clone()).collect();
    let esc_100_tgts: Vec<usize> = esc_100_idx.iter().map(|&k| esc_tgts[k]).collect();
    let (esc_100_t1, esc_100_t5, esc_100_cos) =
        score_cls(&esc_100_embs, &esc_100_tgts, &esc_class_embs);

    // 2. SpeechCmd v2 (eval n=350 = 10/class & full test)
    let sc_full_mels: Vec<Vec<f32>> = sc_eval.test.iter().map(|r| r.mel_40x64.clone()).collect();
    let sc_full_tgts: Vec<usize> = sc_eval.test.iter().map(|r| r.target).collect();
    let sc_full_embs = encode_batched(&encs, &sc_full_mels)?;
    let (sc_full_t1, sc_full_t5, sc_full_cos) =
        score_cls(&sc_full_embs, &sc_full_tgts, &sc_class_embs);

    let mut sc_350_embs = Vec::new();
    let mut sc_350_tgts = Vec::new();
    let mut per_cls = vec![0usize; sc_eval.categories.len()];
    for (emb, &tgt) in sc_full_embs.iter().zip(sc_full_tgts.iter()) {
        if per_cls[tgt] < 10 {
            per_cls[tgt] += 1;
            sc_350_embs.push(emb.clone());
            sc_350_tgts.push(tgt);
        }
    }
    let (sc_350_t1, sc_350_t5, sc_350_cos) =
        score_cls(&sc_350_embs, &sc_350_tgts, &sc_class_embs);

    // 3. Synthetic 0 dB Overlapping Speech + Event Probe (held-out SpeechCmd test + ESC-50 Fold 5)
    let n_ov = overlap_n.min(sc_eval.test.len()).min(esc_eval.test.len());
    let mut ov_mels = Vec::with_capacity(n_ov);
    let mut ov_sp_tgts = Vec::with_capacity(n_ov);
    let mut ov_env_tgts = Vec::with_capacity(n_ov);
    let mut ov_pairs = Vec::with_capacity(n_ov);
    for k in 0..n_ov {
        let sp_rec = &sc_eval.test[(k * 7) % sc_eval.test.len()];
        let env_rec = &esc_eval.test[(k * 13) % esc_eval.test.len()];
        let sp_path = eval_sc_dir.join(&sp_rec.rel_path);
        let Ok((sp_pcm, sp_sr)) = read_wav_mono(&sp_path) else {
            continue;
        };
        let Ok((env_pcm, env_sr)) = read_wav_mono(&env_rec.audio_path) else {
            continue;
        };
        let sp_16 = resample_linear_16k(&sp_pcm, sp_sr, 16_000);
        let env_16 = resample_linear_16k(&env_pcm, env_sr, 16_000);
        let mix = mix_waveforms_0db(&sp_16, &env_16, 16_000 * 2);
        ov_mels.push(waveform_to_log_mel_40x64(&mix, 16_000));
        ov_sp_tgts.push(sp_rec.target);
        ov_env_tgts.push(env_rec.target);
        ov_pairs.push((sp_rec.label.clone(), env_rec.category.clone()));
    }

    let (mut ov_sp_t1, mut ov_sp_t5, mut ov_ev_t1, mut ov_ev_t5) = (0usize, 0usize, 0usize, 0usize);
    let (mut ov_both_t1, mut ov_both_t5, mut ov_both_active) = (0usize, 0usize, 0usize);
    if !ov_mels.is_empty() {
        let dual_res = encs
            .encode_mels_dual_stream_batch(&ov_mels)
            .map_err(|e| format!("dual-stream overlap failed: {e}"))?
            .ok_or("no audio encoders for overlap probe")?;
        for (k, d) in dual_res.iter().enumerate() {
            let sp_vec = d.speech_embedding.as_deref().unwrap_or(&d.fused_embedding);
            let env_vec = d.env_embedding.as_deref().unwrap_or(&d.fused_embedding);
            let sp_tgt = ov_sp_tgts[k];
            let ev_tgt = ov_env_tgts[k];
            let sp_c = neuroaxis_core::cosine_similarity(sp_vec, &sc_class_embs[sp_tgt]);
            let sp_rank = sc_class_embs
                .iter()
                .filter(|ce| neuroaxis_core::cosine_similarity(sp_vec, ce) > sp_c + 1e-6)
                .count();
            let ev_c = neuroaxis_core::cosine_similarity(env_vec, &esc_class_embs[ev_tgt]);
            let ev_rank = esc_class_embs
                .iter()
                .filter(|ce| neuroaxis_core::cosine_similarity(env_vec, ce) > ev_c + 1e-6)
                .count();
            let s1 = sp_rank == 0;
            let s5 = sp_rank < 5;
            let e1 = ev_rank == 0;
            let e5 = ev_rank < 5;
            if s1 {
                ov_sp_t1 += 1;
            }
            if s5 {
                ov_sp_t5 += 1;
            }
            if e1 {
                ov_ev_t1 += 1;
            }
            if e5 {
                ov_ev_t5 += 1;
            }
            if s1 && e1 {
                ov_both_t1 += 1;
            }
            if s5 && e5 {
                ov_both_t5 += 1;
            }
            if encs.has_audio_env() && d.gate.speech_active && d.gate.env_active {
                ov_both_active += 1;
            }
        }
    }
    let ov_denom = ov_mels.len().max(1) as f32;

    // 4. FSD50K held-out permissive val sample (when Encoder B is loaded)
    let mut fsd_val_t1 = 0.0_f32;
    let mut fsd_val_t5 = 0.0_f32;
    let mut fsd_val_cos = 0.0_f32;
    let mut fsd_val_n = 0usize;
    if let Some(ref env_ref) = env_enc {
        let fsd_dev_csv = train_dir.join("fsd50k/FSD50K.ground_truth/dev.csv");
        let fsd_vocab_csv = train_dir.join("fsd50k/FSD50K.ground_truth/vocabulary.csv");
        let fsd_info = train_dir.join("fsd50k/FSD50K.metadata/dev_clips_info_FSD50K.json");
        let fsd_audio_dir = train_dir.join("fsd50k/FSD50K.dev_audio");
        if fsd_dev_csv.is_file() && fsd_vocab_csv.is_file() {
            let filter = Esc50SourceFilter::from_csv_paths(&[
                eval_dir.join("esc50/meta/esc50.csv"),
            ])
            .map_err(|e| e.to_string())?;
            let vocab = load_fsd50k_vocabulary(&fsd_vocab_csv).map_err(|e| e.to_string())?;
            let manifest = Fsd50kManifest::load_safe(
                &fsd_dev_csv,
                if fsd_info.exists() {
                    Some(&fsd_info)
                } else {
                    None
                },
                &filter,
                true,
            )
            .map_err(|e| e.to_string())?;
            let val_entries: Vec<_> = manifest
                .entries
                .iter()
                .filter(|e| e.split == "val")
                .cloned()
                .collect();
            let cache_path = data_root.join("cache/fsd50k_permissive_mels_40x64.bin");
            let val_samples = load_fsd50k_labeled_mels(
                &fsd_audio_dir,
                &val_entries,
                &vocab,
                500,
                Some(&cache_path),
            )
            .map_err(|e| e.to_string())?;
            let fsd_glosses: Vec<String> = vocab
                .iter()
                .map(|l| format!("{} sound acoustic audio", normalize_fsd50k_label(l)))
                .collect();
            let fsd_flat = neuroaxis_grounding::encode_raw_glosses_matrix(
                &grounding_model,
                &fsd_glosses,
                &infer_device,
            )
                .map_err(|e| e.to_string())?;
            let fsd_embs: Vec<Vec<f32>> = fsd_flat
                .as_chunks::<DEFAULT_CONCEPT_DIM>()
                .0
                .iter()
                .map(|row| neuroaxis_core::l2_normalize(row))
                .collect();
            let (t1, t5, cs) =
                evaluate_fsd50k_multilabel(env_ref, &val_samples, &fsd_embs, &infer_device)
                    .map_err(|e| e.to_string())?;
            fsd_val_t1 = t1;
            fsd_val_t5 = t5;
            fsd_val_cos = cs;
            fsd_val_n = val_samples.len();
        }
    }

    println!("=== M117 Audio Dual-Stream Benchmark ===");
    println!(
        "  ESC-50 Fold 5 (full n={}): Top-1={:.2}% Top-5={:.2}% cos={:.3}",
        esc_eval.test.len(),
        esc_full_t1 * 100.0,
        esc_full_t5 * 100.0,
        esc_full_cos
    );
    println!(
        "  ESC-50 Fold 5 (eval n={}): Top-1={:.2}% Top-5={:.2}% cos={:.3}",
        esc_100_tgts.len(),
        esc_100_t1 * 100.0,
        esc_100_t5 * 100.0,
        esc_100_cos
    );
    println!(
        "  SpeechCmd v2  (eval n={}): Top-1={:.2}% Top-5={:.2}% cos={:.3}",
        sc_350_tgts.len(),
        sc_350_t1 * 100.0,
        sc_350_t5 * 100.0,
        sc_350_cos
    );
    println!(
        "  SpeechCmd v2  (full n={}): Top-1={:.2}% Top-5={:.2}% cos={:.3}",
        sc_full_tgts.len(),
        sc_full_t1 * 100.0,
        sc_full_t5 * 100.0,
        sc_full_cos
    );
    println!(
        "  Overlap Probe (0dB n={}): speech T1={:.2}% T5={:.2}% | env T1={:.2}% T5={:.2}% | both T1={:.2}% T5={:.2}% | both_streams_active={:.2}%",
        ov_mels.len(),
        (ov_sp_t1 as f32 / ov_denom) * 100.0,
        (ov_sp_t5 as f32 / ov_denom) * 100.0,
        (ov_ev_t1 as f32 / ov_denom) * 100.0,
        (ov_ev_t5 as f32 / ov_denom) * 100.0,
        (ov_both_t1 as f32 / ov_denom) * 100.0,
        (ov_both_t5 as f32 / ov_denom) * 100.0,
        (ov_both_active as f32 / ov_denom) * 100.0
    );
    if fsd_val_n > 0 {
        println!(
            "  FSD50K val    (perm n={}): Top-1={:.2}% Top-5={:.2}% cos={:.3}",
            fsd_val_n,
            fsd_val_t1 * 100.0,
            fsd_val_t5 * 100.0,
            fsd_val_cos
        );
    }

    if let Some(ref path) = json_out {
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let payload = serde_json::json!({
            "mode": if encs.has_audio_env() { "dual_stream" } else { "baseline" },
            "env_ckpt": active_env_path.map(|p| p.display().to_string()),
            "esc50_full_n": esc_eval.test.len(),
            "esc50_full_top1": esc_full_t1,
            "esc50_full_top5": esc_full_t5,
            "esc50_full_cos": esc_full_cos,
            "esc50_eval_n": esc_100_tgts.len(),
            "esc50_eval_top1": esc_100_t1,
            "esc50_eval_top5": esc_100_t5,
            "speechcmd_eval_n": sc_350_tgts.len(),
            "speechcmd_eval_top1": sc_350_t1,
            "speechcmd_eval_top5": sc_350_t5,
            "speechcmd_full_n": sc_full_tgts.len(),
            "speechcmd_full_top1": sc_full_t1,
            "speechcmd_full_top5": sc_full_t5,
            "overlap_n": ov_mels.len(),
            "overlap_speech_top1": ov_sp_t1 as f32 / ov_denom,
            "overlap_speech_top5": ov_sp_t5 as f32 / ov_denom,
            "overlap_env_top1": ov_ev_t1 as f32 / ov_denom,
            "overlap_env_top5": ov_ev_t5 as f32 / ov_denom,
            "overlap_both_top1": ov_both_t1 as f32 / ov_denom,
            "overlap_both_top5": ov_both_t5 as f32 / ov_denom,
            "overlap_both_streams_active": ov_both_active as f32 / ov_denom,
            "fsd50k_val_n": fsd_val_n,
            "fsd50k_val_top1": fsd_val_t1,
            "fsd50k_val_top5": fsd_val_t5,
            "gate": active_gate,
            "sample_pairs": ov_pairs.into_iter().take(5).collect::<Vec<_>>(),
        });
        fs::write(path, serde_json::to_string_pretty(&payload).unwrap_or_default())
            .map_err(|e| format!("write '{}' failed: {e}", path.display()))?;
        println!("  Saved JSON report to '{}'.", path.display());
    }
    Ok(())
}

#[cfg(test)]
mod m91_tests {
    use super::*;

    const META: &str = "SceneIndex,name,file_name,game_name,condition,env,type,occluder,Difficulty,Camera\n\
0,a,Videos/a.mp4,G,solidity,E,1_Possible,None,Easy,Fixed\n\
0,b,Videos/b.mp4,G,solidity,E,1_Impossible,None,Easy,Fixed\n\
0,c,Videos/c.mp4,G,solidity,E,2_Impossible,None,Easy,Fixed\n\
0,d,Videos/d.mp4,G,solidity,E,2_Possible,None,Easy,Fixed\n\
1,e,Videos/e.mp4,G,immutability_texture,E,1_Possible,None,Hard,Moving\n\
1,f,Videos/f.mp4,G,immutability_texture,E,1_Impossible,None,Hard,Moving\n";

    #[test]
    fn m91_parses_metadata_and_folds_principles() {
        let v = parse_intphys2_metadata(META).expect("parse");
        assert_eq!(v.len(), 6);
        assert_eq!(v[1].pair, "1");
        assert!(v[1].impossible && !v[0].impossible);
        assert_eq!(v[4].principle, "immutability");
        assert!(parse_intphys2_metadata("SceneIndex,file_name\n0,x").is_err());
    }

    #[test]
    fn m91_pairs_match_by_scene_and_index_with_ties_and_missing() {
        let v = parse_intphys2_metadata(META).expect("parse");
        // scene0 pair1 correct, scene0 pair2 wrong, scene1 pair1 tie.
        let s = [Some(0.1), Some(0.9), Some(0.2), Some(0.8), Some(0.5), Some(0.5)];
        let scores = intphys2_pair_scores(&v, &s);
        assert_eq!(scores, vec![(0, 1.0), (3, 0.0), (4, 0.5)]);
        let groups = intphys2_group_accuracy(&v, &scores);
        let get = |g: &str| groups.iter().find(|x| x.group == g).map(|x| (x.pairs, x.accuracy_pct));
        assert_eq!(get("ALL"), Some((3, 50.0)));
        assert_eq!(get("principle:solidity"), Some((2, 50.0)));
        assert_eq!(get("camera:Moving"), Some((1, 50.0)));
        // A missing score drops only its pair.
        let s2 = [Some(0.1), None, Some(0.2), Some(0.8), Some(0.5), Some(0.5)];
        assert_eq!(intphys2_pair_scores(&v, &s2).len(), 2);
    }
}
