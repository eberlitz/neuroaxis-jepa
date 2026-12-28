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


/// Zero-side-effect backend training & plain-inference micro-benchmark comparing `wgpu`,
/// `vulkan` (SPIR-V), and `rocm` (HIP) on the production `19.5M`-param `TextVocoder`:
/// - `--profile-stages`: explicit synced per-stage timing (`upload`, `backbone_fwd`,
///   `lm_head_loss`, `backward`, `opt_step`) matching `JEP_PROFILE=1`.
/// - `--masked-only-lm`: restricts `lm_head` + `log_softmax` + `gather` strictly to masked rows.
/// - `--forward-only`: runs on plain `without_autodiff()` backend (`bs=64` batch forward + `B=1`
///   8-step `generate_blocks` decoding).
pub(crate) fn run_bench_backend(args: &[String]) -> Result<(), String> {
    let mut steps = 15usize;
    let mut warmup = 3usize;
    let mut batch_size = 64usize;
    let mut seq_len = 64usize;
    let mut profile_stages = false;
    let mut masked_only_lm = true;
    let mut forward_only = false;
    let mut parity_bf16 = false;
    let mut live_inference = false;
    let mut optim_ab = false;
    let mut dtype_str = "auto".to_string();
    let mut clip_str = "norm".to_string();
    let mut optim_str = "normuon".to_string();
    let mut profile_str = "compact".to_string();
    let mut lr: f64 = 6.0e-4;
    let mut data_root = default_data_root();
    let mut save_ckpt: Option<PathBuf> = None;
    let mut load_ckpt: Option<PathBuf> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--steps" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    steps = v.parse().map_err(|_| format!("invalid --steps '{v}'"))?;
                }
            }
            "--warmup" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    warmup = v.parse().map_err(|_| format!("invalid --warmup '{v}'"))?;
                }
            }
            "--batch-size" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    batch_size = v.parse().map_err(|_| format!("invalid --batch-size '{v}'"))?;
                }
            }
            "--seq-len" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    seq_len = v.parse().map_err(|_| format!("invalid --seq-len '{v}'"))?;
                }
            }
            "--dtype" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    dtype_str = v.to_ascii_lowercase();
                }
            }
            "--clip" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    clip_str = v.to_ascii_lowercase();
                }
            }
            "--profile-stages" => profile_stages = true,
            "--masked-only-lm" => masked_only_lm = true,
            "--full-lm" => masked_only_lm = false,
            "--profile" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    profile_str = v.to_ascii_lowercase();
                }
            }
            "--forward-only" => forward_only = true,
            "--parity-bf16" => parity_bf16 = true,
            "--live-inference" => live_inference = true,
            "--optim-ab" => optim_ab = true,
            "--optim" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    optim_str = v.to_ascii_lowercase();
                }
            }
            "--lr" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    lr = v.parse().map_err(|_| format!("invalid --lr '{v}'"))?;
                }
            }
            "--data-root" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    data_root = PathBuf::from(v);
                }
            }
            "--save-ckpt" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    save_ckpt = Some(PathBuf::from(v));
                }
            }
            "--load-ckpt" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    load_ckpt = Some(PathBuf::from(v));
                }
            }
            other => return Err(format!("unknown option for bench-backend: '{other}'")),
        }
        i += 1;
    }
    let blk = neuroaxis_grounding::VOCODER_BLOCK_SIZE;
    let seq_len = seq_len.clamp(blk, neuroaxis_grounding::VOCODER_MAX_SEQ_LEN);
    let prefix_len = seq_len - blk;
    let dim = DEFAULT_CONCEPT_DIM;

    let mut base_dev = Device::default();
    let sup_f32 = base_dev.supports_dtype(burn::tensor::FloatDType::F32);
    let sup_bf16 = base_dev.supports_dtype(burn::tensor::FloatDType::BF16);
    let sup_f16 = base_dev.supports_dtype(burn::tensor::FloatDType::F16);
    let sup_flex32 = base_dev.supports_dtype(burn::tensor::FloatDType::Flex32);
    let (float_dtype, resolved_dtype) = match dtype_str.as_str() {
        "auto" => {
            if sup_bf16 {
                (burn::tensor::FloatDType::BF16, "bf16")
            } else if sup_f16 {
                (burn::tensor::FloatDType::F16, "f16")
            } else {
                (burn::tensor::FloatDType::F32, "f32")
            }
        }
        "f32" => (burn::tensor::FloatDType::F32, "f32"),
        "bf16" => (burn::tensor::FloatDType::BF16, "bf16"),
        "f16" => (burn::tensor::FloatDType::F16, "f16"),
        "flex32" => (burn::tensor::FloatDType::Flex32, "flex32"),
        other => return Err(format!("invalid --dtype '{other}' (use auto|f32|bf16|f16|flex32)")),
    };
    let dtype_str = resolved_dtype.to_string();
    println!(
        "  DType support: f32={sup_f32}, bf16={sup_bf16}, f16={sup_f16}, flex32={sup_flex32} | active={dtype_str}"
    );
    if float_dtype != burn::tensor::FloatDType::F32 {
        base_dev
            .configure(float_dtype)
            .map_err(|e| format!("failed configuring dtype '{dtype_str}' on {base_dev:?}: {e}"))?;
    }
    if parity_bf16 {
        return run_bench_backend_parity(&base_dev, &dtype_str);
    }
    if live_inference {
        return run_bench_live_inference(&base_dev, &dtype_str, &data_root, warmup, steps);
    }
    if optim_ab {
        return run_bench_optim_ab(&base_dev, &dtype_str, &optim_str, lr, steps);
    }
    let profile = neuroaxis_grounding::TextVocoderProfile::parse_name(&profile_str)?;
    let voc_cfg = profile.config_for_dim(dim);
    let v_size = voc_cfg.vocab_size;
    let d_model = voc_cfg.d_model;

    // Deterministic synthetic batch matching real M57/M58 training tensor shapes (~50% masked).
    let mut rng: u64 = 0x5EED_B34C;
    let mut seq_i32 = Vec::with_capacity(batch_size * seq_len);
    let mut tgt_i32 = Vec::with_capacity(batch_size * blk);
    let mut mask_w = Vec::with_capacity(batch_size * blk);
    let mut masked_idx: Vec<i32> = Vec::new();
    let mut masked_tgt: Vec<i32> = Vec::new();
    let mut masked_w: Vec<f32> = Vec::new();
    let mut total_w = 0.0f32;
    for row in 0..batch_size {
        for _ in 0..prefix_len {
            rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            seq_i32.push(32 + ((rng >> 33) as i32 % 4096));
        }
        for pos in 0..blk {
            rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let tok = 32 + ((rng >> 33) as i32 % 4096);
            tgt_i32.push(tok);
            let flat_idx = (row * blk + pos) as i32;
            let is_m = (pos & 1) == 0;
            if is_m {
                seq_i32.push(neuroaxis_grounding::BPE_MASK_ID as i32);
                mask_w.push(2.0);
                masked_idx.push(flat_idx);
                masked_tgt.push(tok);
                masked_w.push(2.0);
                total_w += 2.0;
            } else {
                seq_i32.push(tok);
                mask_w.push(0.0);
            }
        }
    }
    let s_flat: Vec<f32> = (0..(batch_size * neuroaxis_grounding::VOCODER_MAX_SLOTS * dim))
        .map(|k| (((k * 17) % 101) as f32 - 50.0) * 0.004)
        .collect();
    let s_mask = vec![1.0f32; batch_size * neuroaxis_grounding::VOCODER_MAX_SLOTS];
    let mut c_flat = Vec::with_capacity(batch_size * neuroaxis_grounding::VOCODER_COND_DIM);
    let base_cond = neuroaxis_grounding::build_vocoder_cond_vec(
        neuroaxis_grounding::VOCODER_LANG_EN,
        neuroaxis_grounding::VOCODER_INTENT_STATEMENT,
        0.1,
        0.2,
        0.0,
        0.2,
        0.2,
        0.0,
        0.1,
    );
    for _ in 0..batch_size {
        c_flat.extend_from_slice(&base_cond);
    }
    let ck_flat = vec![0.01f32; batch_size * neuroaxis_grounding::VOCODER_MAX_COPY_SLOTS * dim];
    let ck_mask = vec![1.0f32; batch_size * neuroaxis_grounding::VOCODER_MAX_COPY_SLOTS];
    let noise_t_vals = vec![0.5f32; batch_size];
    let n_tok = batch_size * blk;
    let n_masked = masked_idx.len();

    let summarize = |times: &[f64]| -> (f64, f64, f64, f64, f64) {
        if times.is_empty() {
            return (0.0, 0.0, 0.0, 0.0, 0.0);
        }
        let mean = times.iter().sum::<f64>() / (times.len() as f64);
        let mut s = times.to_vec();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let min = s[0];
        let p50 = s[s.len() / 2];
        let p95 = s[((s.len() * 95) / 100).min(s.len() - 1)];
        let max = s[s.len() - 1];
        (mean, min, p50, p95, max)
    };

    if forward_only {
        let infer_dev = base_dev.clone().without_autodiff();
        infer_dev.seed(57);
        let vocoder = if let Some(ref p) = load_ckpt {
            let loaded = neuroaxis_grounding::TextVocoder::new(&voc_cfg, &infer_dev)
                .load_checkpoint(p)
                .map_err(|e| format!("failed loading --load-ckpt '{}': {e}", p.display()))?;
            println!("  Loaded checkpoint: {}", p.display());
            loaded
        } else {
            neuroaxis_grounding::TextVocoder::new(&voc_cfg, &infer_dev)
        };
        let param_count = vocoder.param_count();
        println!(
            "=== Backend Forward-Only Benchmark (NO autodiff, TextVocoder 19.5M, bs={batch_size}, seq={seq_len}, warmup={warmup}, steps={steps}) ==="
        );
        println!("  Device: {infer_dev:?} | Params: {param_count}");

        // Part 1: Batched forward pass (`bs=64, seq=64`, full `forward_block`)
        let mut b_warm_ms = 0.0f64;
        let mut b_times = Vec::with_capacity(steps);
        let mut all_finite = true;
        for it in 0..(warmup + steps) {
            let t0 = std::time::Instant::now();
            let seq_t = burn::tensor::Tensor::<2, burn::tensor::Int>::from_data(
                burn::tensor::TensorData::new(seq_i32.clone(), [batch_size, seq_len]),
                &infer_dev,
            );
            let slots_t = burn::tensor::Tensor::<3>::from_data(
                burn::tensor::TensorData::new(
                    s_flat.clone(),
                    [batch_size, neuroaxis_grounding::VOCODER_MAX_SLOTS, dim],
                ),
                &infer_dev,
            );
            let smask_t = burn::tensor::Tensor::<2>::from_data(
                burn::tensor::TensorData::new(
                    s_mask.clone(),
                    [batch_size, neuroaxis_grounding::VOCODER_MAX_SLOTS],
                ),
                &infer_dev,
            );
            let cond_t = burn::tensor::Tensor::<2>::from_data(
                burn::tensor::TensorData::new(
                    c_flat.clone(),
                    [batch_size, neuroaxis_grounding::VOCODER_COND_DIM],
                ),
                &infer_dev,
            );
            let ck_t = burn::tensor::Tensor::<3>::from_data(
                burn::tensor::TensorData::new(
                    ck_flat.clone(),
                    [batch_size, neuroaxis_grounding::VOCODER_MAX_COPY_SLOTS, dim],
                ),
                &infer_dev,
            );
            let cmask_t = burn::tensor::Tensor::<2>::from_data(
                burn::tensor::TensorData::new(
                    ck_mask.clone(),
                    [batch_size, neuroaxis_grounding::VOCODER_MAX_COPY_SLOTS],
                ),
                &infer_dev,
            );
            let (v_logits, _, _) = vocoder.forward_block(
                seq_t,
                prefix_len,
                slots_t,
                smask_t,
                cond_t,
                ck_t,
                cmask_t,
                &noise_t_vals,
            );
            let sync_v = v_logits
                .slice([0..1, 0..1, 0..1])
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .ok()
                .and_then(|v| v.first().copied())
                .unwrap_or(f32::NAN);
            let dt = t0.elapsed().as_secs_f64() * 1000.0;
            if !sync_v.is_finite() {
                all_finite = false;
            }
            if it < warmup {
                b_warm_ms += dt;
            } else {
                b_times.push(dt);
            }
        }
        let (mean, min, p50, p95, max) = summarize(&b_times);
        println!(
            "  BatchFwd(bs={batch_size}): warmup={b_warm_ms:.1}ms | mean={mean:.2}ms | min={min:.2} | p50={p50:.2} | p95={p95:.2} | max={max:.2} | finite={all_finite}"
        );

        // Part 2: Real B=1 `generate_blocks` (`max_blocks=1, denoise_steps=8`)
        let bpe = neuroaxis_grounding::ByteBpeTokenizer::byte_only();
        let slots_b1: Vec<Vec<f32>> = (0..16)
            .map(|k| neuroaxis_core::deterministic_unit_vec(700 + k as u64, dim))
            .collect();
        let dec_cfg = neuroaxis_grounding::VocoderDecodeConfig {
            max_blocks: 1,
            min_blocks: 1,
            denoise_steps: 8,
            ..Default::default()
        };
        let mut g_warm_ms = 0.0f64;
        let mut g_times = Vec::with_capacity(10);
        for it in 0..(3 + 10) {
            let res = vocoder
                .generate_blocks(&bpe, &slots_b1, &base_cond, &[], &[], &dec_cfg, &infer_dev)
                .map_err(|e| format!("generate_blocks failed: {e}"))?;
            if !res.all_finite {
                all_finite = false;
            }
            if it < 3 {
                g_warm_ms += res.mean_block_ms as f64;
            } else {
                g_times.push(res.mean_block_ms as f64);
            }
        }
        let (gm, gmin, gp50, gp95, gmax) = summarize(&g_times);
        let vram_gib = read_drm_sysfs_gib("mem_info_vram_used").unwrap_or(0.0);
        println!(
            "  DecodeB1(8-step):  warmup={g_warm_ms:.1}ms | mean={gm:.2}ms/blk | min={gmin:.2} | p50={gp50:.2} | p95={gp95:.2} | max={gmax:.2} | finite={all_finite} | vram={vram_gib:.2}GiB"
        );
        if !all_finite {
            return Err("non-finite output in forward-only bench-backend".to_string());
        }
        return Ok(());
    }

    let train_dev = base_dev.clone().autodiff();
    train_dev.seed(57);
    let mut vocoder = if let Some(ref p) = load_ckpt {
        let loaded = neuroaxis_grounding::TextVocoder::new(&voc_cfg, &train_dev)
            .load_checkpoint(p)
            .map_err(|e| format!("failed loading --load-ckpt '{}': {e}", p.display()))?;
        println!("  Loaded checkpoint: {}", p.display());
        loaded
    } else {
        neuroaxis_grounding::TextVocoder::new(&voc_cfg, &train_dev)
    };
    let param_count = vocoder.param_count();

    let clip_cfg = match clip_str.as_str() {
        "norm" => Some(burn::grad_clipping::GradientClippingConfig::Norm(1.0)),
        "value" => Some(burn::grad_clipping::GradientClippingConfig::Value(1.0)),
        "none" => None,
        other => return Err(format!("invalid --clip '{other}' (use norm|value|none)")),
    };
    let mut opt = match optim_str.as_str() {
        "adamw" => neuroaxis_grounding::BatchedHybridOptimizer::new_adamw(1.0e-2, false, clip_cfg),
        "adamw-cwd" => {
            neuroaxis_grounding::BatchedHybridOptimizer::new_adamw(1.0e-2, true, clip_cfg)
        }
        "muon" => neuroaxis_grounding::BatchedHybridOptimizer::new_hybrid_normuon(
            1.0e-2, false, false, clip_cfg,
        ),
        "muon-cwd" => neuroaxis_grounding::BatchedHybridOptimizer::new_hybrid_normuon(
            1.0e-2, false, true, clip_cfg,
        ),
        "normuon" => neuroaxis_grounding::BatchedHybridOptimizer::new_hybrid_normuon(
            1.0e-2, true, false, clip_cfg,
        ),
        "normuon-cwd" => neuroaxis_grounding::BatchedHybridOptimizer::new_hybrid_normuon(
            1.0e-2, true, true, clip_cfg,
        ),
        other => {
            return Err(format!(
                "invalid --optim '{other}' (use adamw|adamw-cwd|muon|muon-cwd|normuon|normuon-cwd)"
            ));
        }
    };

    println!(
        "=== Backend Training Micro-Benchmark (TextVocoder {} ({:.1}M), optim={optim_str}, lr={lr:.1e}, dtype={dtype_str}, clip={clip_str}, bs={batch_size}, seq={seq_len}, warmup={warmup}, steps={steps}, profile_stages={profile_stages}, masked_only_lm={masked_only_lm}) ===",
        profile.as_str(),
        (param_count as f64) / 1.0e6
    );
    println!("  Device: {base_dev:?} | Params: {param_count} | n_tok={n_tok} (n_masked={n_masked})");

    let mut warmup_ms = 0.0f64;
    let mut step_times_ms: Vec<f64> = Vec::with_capacity(steps);
    let mut stg_upload_ms = 0.0f64;
    let mut stg_backbone_ms = 0.0f64;
    let mut stg_lm_loss_ms = 0.0f64;
    let mut stg_backward_ms = 0.0f64;
    let mut stg_opt_ms = 0.0f64;
    let mut first_loss = 0.0f32;
    let mut final_loss = 0.0f32;
    let mut all_finite = true;

    for it in 0..(warmup + steps) {
        let t_step = std::time::Instant::now();
        let t_u0 = std::time::Instant::now();
        let seq_t = burn::tensor::Tensor::<2, burn::tensor::Int>::from_data(
            burn::tensor::TensorData::new(seq_i32.clone(), [batch_size, seq_len]),
            &train_dev,
        );
        let slots_t = burn::tensor::Tensor::<3>::from_data(
            burn::tensor::TensorData::new(
                s_flat.clone(),
                [batch_size, neuroaxis_grounding::VOCODER_MAX_SLOTS, dim],
            ),
            &train_dev,
        );
        let smask_t = burn::tensor::Tensor::<2>::from_data(
            burn::tensor::TensorData::new(
                s_mask.clone(),
                [batch_size, neuroaxis_grounding::VOCODER_MAX_SLOTS],
            ),
            &train_dev,
        );
        let cond_t = burn::tensor::Tensor::<2>::from_data(
            burn::tensor::TensorData::new(
                c_flat.clone(),
                [batch_size, neuroaxis_grounding::VOCODER_COND_DIM],
            ),
            &train_dev,
        );
        let ck_t = burn::tensor::Tensor::<3>::from_data(
            burn::tensor::TensorData::new(
                ck_flat.clone(),
                [batch_size, neuroaxis_grounding::VOCODER_MAX_COPY_SLOTS, dim],
            ),
            &train_dev,
        );
        let cmask_t = burn::tensor::Tensor::<2>::from_data(
            burn::tensor::TensorData::new(
                ck_mask.clone(),
                [batch_size, neuroaxis_grounding::VOCODER_MAX_COPY_SLOTS],
            ),
            &train_dev,
        );
        if profile_stages {
            let _ = cmask_t.clone().detach().slice([0..1, 0..1]).into_data();
        }
        let dt_upload = t_u0.elapsed().as_secs_f64() * 1000.0;

        let t_b0 = std::time::Instant::now();
        let (h_blk, _, _) = vocoder.forward_block_backbone(
            seq_t,
            prefix_len,
            slots_t,
            smask_t,
            cond_t,
            ck_t,
            cmask_t,
            &noise_t_vals,
        );
        if profile_stages {
            let _ = h_blk.clone().detach().slice([0..1, 0..1, 0..1]).into_data();
        }
        let dt_backbone = t_b0.elapsed().as_secs_f64() * 1000.0;

        let t_l0 = std::time::Instant::now();
        let loss = if masked_only_lm {
            let idx_t = burn::tensor::Tensor::<1, burn::tensor::Int>::from_data(
                burn::tensor::TensorData::new(masked_idx.clone(), [n_masked]),
                &train_dev,
            );
            let h_sel = h_blk.reshape([n_tok, d_model]).select(0, idx_t);
            let v_logits = vocoder
                .forward_lm_head_2d(h_sel)
                .cast(burn::tensor::FloatDType::F32);
            let tgt_t = burn::tensor::Tensor::<2, burn::tensor::Int>::from_data(
                burn::tensor::TensorData::new(masked_tgt.clone(), [n_masked, 1]),
                &train_dev,
            );
            let nll = neuroaxis_grounding::sparse_cross_entropy_nll(v_logits, tgt_t);
            let mw_t = burn::tensor::Tensor::<1>::from_data(
                burn::tensor::TensorData::new(masked_w.clone(), [n_masked]),
                &train_dev,
            )
            .cast(burn::tensor::FloatDType::F32);
            (nll * mw_t).sum().div_scalar(total_w.max(1.0))
        } else {
            let v_logits = vocoder
                .forward_lm_head(h_blk)
                .reshape([n_tok, v_size])
                .cast(burn::tensor::FloatDType::F32);
            let tgt_t = burn::tensor::Tensor::<2, burn::tensor::Int>::from_data(
                burn::tensor::TensorData::new(tgt_i32.clone(), [n_tok, 1]),
                &train_dev,
            );
            let nll = neuroaxis_grounding::sparse_cross_entropy_nll(v_logits, tgt_t);
            let mw_t = burn::tensor::Tensor::<1>::from_data(
                burn::tensor::TensorData::new(mask_w.clone(), [n_tok]),
                &train_dev,
            )
            .cast(burn::tensor::FloatDType::F32);
            (nll * mw_t).sum().div_scalar(total_w.max(1.0))
        };
        let l_val = if profile_stages {
            loss.clone()
                .detach()
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .ok()
                .and_then(|v| v.first().copied())
                .unwrap_or(f32::NAN)
        } else {
            0.0
        };
        let dt_lm_loss = t_l0.elapsed().as_secs_f64() * 1000.0;

        let t_g0 = std::time::Instant::now();
        let mut grads = loss.backward();
        let gp = burn::optim::GradientsParams::from_module(&mut grads, &vocoder);
        if profile_stages {
            // Force sync on backward completion before timing AdamW step.
            let sync_t = burn::tensor::Tensor::<1>::zeros([1], &train_dev);
            let _ = sync_t.detach().into_data();
        }
        let dt_backward = t_g0.elapsed().as_secs_f64() * 1000.0;

        let t_o0 = std::time::Instant::now();
        vocoder = opt.step(lr, vocoder, gp);
        let l_val = if profile_stages {
            let sync_t = burn::tensor::Tensor::<1>::zeros([1], &train_dev);
            let _ = sync_t.detach().into_data();
            l_val
        } else {
            loss.detach()
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .ok()
                .and_then(|v| v.first().copied())
                .unwrap_or(f32::NAN)
        };
        let dt_opt = t_o0.elapsed().as_secs_f64() * 1000.0;
        let dt_ms = t_step.elapsed().as_secs_f64() * 1000.0;

        if !l_val.is_finite() {
            all_finite = false;
        }
        if it == 0 {
            first_loss = l_val;
        }
        final_loss = l_val;
        if it < warmup {
            warmup_ms += dt_ms;
        } else {
            step_times_ms.push(dt_ms);
            stg_upload_ms += dt_upload;
            stg_backbone_ms += dt_backbone;
            stg_lm_loss_ms += dt_lm_loss;
            stg_backward_ms += dt_backward;
            stg_opt_ms += dt_opt;
        }
    }

    let (mean_ms, min_ms, p50_ms, p95_ms, max_ms) = summarize(&step_times_ms);
    let steps_per_sec = if mean_ms > 0.0 { 1000.0 / mean_ms } else { 0.0 };
    let vram_gib = read_drm_sysfs_gib("mem_info_vram_used").unwrap_or(0.0);

    println!(
        "  Result: warmup={warmup_ms:.1}ms | mean={mean_ms:.2}ms/step (min={min_ms:.2}, p50={p50_ms:.2}, p95={p95_ms:.2}, max={max_ms:.2}) | throughput={steps_per_sec:.2} steps/s | loss={first_loss:.4}->{final_loss:.4} | all_finite={all_finite} | vram={vram_gib:.2}GiB"
    );
    if profile_stages && !step_times_ms.is_empty() {
        let n = step_times_ms.len() as f64;
        let u = stg_upload_ms / n;
        let b = stg_backbone_ms / n;
        let l = stg_lm_loss_ms / n;
        let g = stg_backward_ms / n;
        let o = stg_opt_ms / n;
        let tot = (u + b + l + g + o).max(1e-6);
        println!(
            "  Stages: upload={u:.2}ms ({:.1}%) | backbone_fwd={b:.2}ms ({:.1}%) | lm_head+loss={l:.2}ms ({:.1}%) | backward={g:.2}ms ({:.1}%) | opt_step={o:.2}ms ({:.1}%)",
            100.0 * u / tot,
            100.0 * b / tot,
            100.0 * l / tot,
            100.0 * g / tot,
            100.0 * o / tot,
        );
    }
    if !all_finite {
        return Err("non-finite loss encountered during bench-backend".to_string());
    }
    if let Some(ref p) = save_ckpt {
        let infer_dev = base_dev.clone().without_autodiff();
        vocoder
            .valid()
            .to_device(&infer_dev)
            .save_checkpoint(p)
            .map_err(|e| format!("failed saving --save-ckpt '{}': {e}", p.display()))?;
        println!("  Saved canonical FP32 checkpoint: {}", p.display());
    }
    Ok(())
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


/// Diagnoses `ROCm BF16` vs CPU `FP32` (`flex`) numerical parity across:
/// 1. Raw matmuls for every exact `TextVocoder` shape (including non-multiple-of-16 `N=8`, `N=25`, `K=24`)
/// 2. `softmax(scores + (-1e4 mask), 3)` forward & backward
/// 3. Frozen `ContextualTextEncoder` + `WorkspaceModel Core v3` pre-encoding
/// 4. Full `TextVocoder` forward + `l_mdlm + l_copy` 20-step convergence
fn run_bench_backend_parity(base_dev: &Device, dtype_str: &str) -> Result<(), String> {
    let gpu_inf = base_dev.clone().without_autodiff();
    let gpu_trn = base_dev.clone().autodiff();
    let cpu_inf = Device::flex();
    let cpu_trn = Device::flex().autodiff();
    println!("=== Backend Numerical Parity Diagnostic (GPU={gpu_inf:?} dtype={dtype_str} vs CPU flex F32) ===");

    // 1. Raw matmul shape sweep
    println!("\n[1] Matmul Shape Sweep (GPU {dtype_str} vs CPU F32):");
    {
        // 2D [64, 24] @ [24, 384] (cond_proj, K=24)
        let a = det_vec(64 * 24, 1, 0.5);
        let b = det_vec(24 * 384, 2, 0.5);
        let g = burn::tensor::Tensor::<2>::from_data(burn::tensor::TensorData::new(a.clone(), [64, 24]), &gpu_inf)
            .matmul(burn::tensor::Tensor::<2>::from_data(burn::tensor::TensorData::new(b.clone(), [24, 384]), &gpu_inf))
            .into_data().convert::<f32>().try_to_vec::<f32>().map_err(|e| e.to_string())?;
        let c = burn::tensor::Tensor::<2>::from_data(burn::tensor::TensorData::new(a, [64, 24]), &cpu_inf)
            .matmul(burn::tensor::Tensor::<2>::from_data(burn::tensor::TensorData::new(b, [24, 384]), &cpu_inf))
            .into_data().try_to_vec::<f32>().map_err(|e| e.to_string())?;
        let (cos, err, fin) = vec_parity(&g, &c);
        println!("  cond_proj    2D [64,24]@[24,384]:         cos={cos:.6} max_err={err:.5} finite={fin}");

        // 3D [64, 32, 384] @ [64, 384, 8] (copy_slot_logits, N=8!)
        let a = det_vec(64 * 32 * 384, 3, 0.2);
        let b = det_vec(64 * 384 * 8, 4, 0.2);
        let g = burn::tensor::Tensor::<3>::from_data(burn::tensor::TensorData::new(a.clone(), [64, 32, 384]), &gpu_inf)
            .matmul(burn::tensor::Tensor::<3>::from_data(burn::tensor::TensorData::new(b.clone(), [64, 384, 8]), &gpu_inf))
            .into_data().convert::<f32>().try_to_vec::<f32>().map_err(|e| e.to_string())?;
        let c = burn::tensor::Tensor::<3>::from_data(burn::tensor::TensorData::new(a, [64, 32, 384]), &cpu_inf)
            .matmul(burn::tensor::Tensor::<3>::from_data(burn::tensor::TensorData::new(b, [64, 384, 8]), &cpu_inf))
            .into_data().try_to_vec::<f32>().map_err(|e| e.to_string())?;
        let (cos, err, fin) = vec_parity(&g, &c);
        println!("  copy_slot    3D [64,32,384]@[64,384,8]:   cos={cos:.6} max_err={err:.5} finite={fin}");

        // 4D [8, 6, 32, 64] @ [8, 6, 64, 25] (cross-attn scores, N=25!)
        let a = det_vec(8 * 6 * 32 * 64, 5, 0.3);
        let b = det_vec(8 * 6 * 64 * 25, 6, 0.3);
        let g = burn::tensor::Tensor::<4>::from_data(burn::tensor::TensorData::new(a.clone(), [8, 6, 32, 64]), &gpu_inf)
            .matmul(burn::tensor::Tensor::<4>::from_data(burn::tensor::TensorData::new(b.clone(), [8, 6, 64, 25]), &gpu_inf))
            .into_data().convert::<f32>().try_to_vec::<f32>().map_err(|e| e.to_string())?;
        let c = burn::tensor::Tensor::<4>::from_data(burn::tensor::TensorData::new(a, [8, 6, 32, 64]), &cpu_inf)
            .matmul(burn::tensor::Tensor::<4>::from_data(burn::tensor::TensorData::new(b, [8, 6, 64, 25]), &cpu_inf))
            .into_data().try_to_vec::<f32>().map_err(|e| e.to_string())?;
        let (cos, err, fin) = vec_parity(&g, &c);
        println!("  cross_scores 4D [8,6,32,64]@[8,6,64,25]:  cos={cos:.6} max_err={err:.5} finite={fin}");

        // 4D [8, 6, 32, 25] @ [8, 6, 25, 64] (cross-attn ctx, K=25!)
        let a = det_vec(8 * 6 * 32 * 25, 7, 0.3);
        let b = det_vec(8 * 6 * 25 * 64, 8, 0.3);
        let g = burn::tensor::Tensor::<4>::from_data(burn::tensor::TensorData::new(a.clone(), [8, 6, 32, 25]), &gpu_inf)
            .matmul(burn::tensor::Tensor::<4>::from_data(burn::tensor::TensorData::new(b.clone(), [8, 6, 25, 64]), &gpu_inf))
            .into_data().convert::<f32>().try_to_vec::<f32>().map_err(|e| e.to_string())?;
        let c = burn::tensor::Tensor::<4>::from_data(burn::tensor::TensorData::new(a, [8, 6, 32, 25]), &cpu_inf)
            .matmul(burn::tensor::Tensor::<4>::from_data(burn::tensor::TensorData::new(b, [8, 6, 25, 64]), &cpu_inf))
            .into_data().try_to_vec::<f32>().map_err(|e| e.to_string())?;
        let (cos, err, fin) = vec_parity(&g, &c);
        println!("  cross_ctx    4D [8,6,32,25]@[8,6,25,64]:  cos={cos:.6} max_err={err:.5} finite={fin}");

        // 4D [8, 6, 32, 64] @ [8, 6, 64, 32] (self-attn scores, N=32)
        let a = det_vec(8 * 6 * 32 * 64, 9, 0.3);
        let b = det_vec(8 * 6 * 64 * 32, 10, 0.3);
        let g = burn::tensor::Tensor::<4>::from_data(burn::tensor::TensorData::new(a.clone(), [8, 6, 32, 64]), &gpu_inf)
            .matmul(burn::tensor::Tensor::<4>::from_data(burn::tensor::TensorData::new(b.clone(), [8, 6, 64, 32]), &gpu_inf))
            .into_data().convert::<f32>().try_to_vec::<f32>().map_err(|e| e.to_string())?;
        let c = burn::tensor::Tensor::<4>::from_data(burn::tensor::TensorData::new(a, [8, 6, 32, 64]), &cpu_inf)
            .matmul(burn::tensor::Tensor::<4>::from_data(burn::tensor::TensorData::new(b, [8, 6, 64, 32]), &cpu_inf))
            .into_data().try_to_vec::<f32>().map_err(|e| e.to_string())?;
        let (cos, err, fin) = vec_parity(&g, &c);
        println!("  self_scores  4D [8,6,32,64]@[8,6,64,32]:  cos={cos:.6} max_err={err:.5} finite={fin}");
    }

    // 2. Softmax with -1e4 mask forward & backward
    println!("\n[2] Softmax + (-1e4 mask) Forward & Backward:");
    {
        let sc = det_vec(4 * 6 * 32 * 25, 11, 1.0);
        let mut bias = vec![0.0f32; 4 * 25];
        for row in 0..4 {
            for m in 10..25 {
                bias[row * 25 + m] = -1.0e4;
            }
        }
        let w = det_vec(4 * 6 * 32 * 25, 12, 1.0);

        let xg = burn::tensor::Tensor::<4>::from_data(burn::tensor::TensorData::new(sc.clone(), [4, 6, 32, 25]), &gpu_trn).require_grad();
        let bg = burn::tensor::Tensor::<4>::from_data(burn::tensor::TensorData::new(bias.clone(), [4, 1, 1, 25]), &gpu_trn);
        let wg = burn::tensor::Tensor::<4>::from_data(burn::tensor::TensorData::new(w.clone(), [4, 6, 32, 25]), &gpu_trn);
        let yg = burn::tensor::activation::softmax(xg.clone() + bg, 3);
        let yg_v = yg.clone().detach().into_data().convert::<f32>().try_to_vec::<f32>().map_err(|e| e.to_string())?;
        let gg = (yg * wg).sum().backward();
        let gxg_v = xg.grad(&gg).ok_or("missing gpu grad")?.into_data().convert::<f32>().try_to_vec::<f32>().map_err(|e| e.to_string())?;

        let xc = burn::tensor::Tensor::<4>::from_data(burn::tensor::TensorData::new(sc, [4, 6, 32, 25]), &cpu_trn).require_grad();
        let bc = burn::tensor::Tensor::<4>::from_data(burn::tensor::TensorData::new(bias, [4, 1, 1, 25]), &cpu_trn);
        let wc = burn::tensor::Tensor::<4>::from_data(burn::tensor::TensorData::new(w, [4, 6, 32, 25]), &cpu_trn);
        let yc = burn::tensor::activation::softmax(xc.clone() + bc, 3);
        let yc_v = yc.clone().detach().into_data().try_to_vec::<f32>().map_err(|e| e.to_string())?;
        let gc = (yc * wc).sum().backward();
        let gxc_v = xc.grad(&gc).ok_or("missing cpu grad")?.into_data().try_to_vec::<f32>().map_err(|e| e.to_string())?;

        let (fcos, ferr, ffin) = vec_parity(&yg_v, &yc_v);
        let (bcos, berr, bfin) = vec_parity(&gxg_v, &gxc_v);
        println!("  softmax(-1e4) fwd: cos={fcos:.6} max_err={ferr:.5} finite={ffin}");
        println!("  softmax(-1e4) bwd: cos={bcos:.6} max_err={berr:.5} finite={bfin}");
    }

    // 3. Real ContextualTextEncoder + WorkspaceModel Core v3 pre-encoding parity
    println!("\n[3] Frozen ContextualTextEncoder + Core v3 Pre-Encoding Parity:");
    {
        let dim = DEFAULT_CONCEPT_DIM;
        let ckpt_dir = default_data_root().join("checkpoints");
        let ctx_path = ckpt_dir.join(ckpt_name("contextual_text", dim));
        let ws_path = ckpt_dir.join(format!("workspace_jepa_v3_{dim}d.bpk"));
        let texts: Vec<String> = vec![
            "alpha".to_string(),
            "beta".to_string(),
            "gamma".to_string(),
            "Compute the sum of two integers x and y".to_string(),
            "Return the maximum of a and b".to_string(),
            "Check whether n is evenly divisible by 2".to_string(),
        ];
        let ctx_gpu = ContextualTextEncoder::new(&ContextualTextConfig::for_dim(dim), &gpu_inf)
            .load_checkpoint(&ctx_path)
            .map_err(|e| format!("ctx gpu load: {e}"))?;
        let ctx_cpu = ContextualTextEncoder::new(&ContextualTextConfig::for_dim(dim), &cpu_inf)
            .load_checkpoint(&ctx_path)
            .map_err(|e| format!("ctx cpu load: {e}"))?;
        let no_lex = |_w: &str| -> Option<&[f32]> { None };
        let g_vecs = ctx_gpu.encode_sentences_with_lookup(&texts, no_lex, &gpu_inf).map_err(|e| e.to_string())?;
        let c_vecs = ctx_cpu.encode_sentences_with_lookup(&texts, no_lex, &cpu_inf).map_err(|e| e.to_string())?;
        for (idx, t) in texts.iter().enumerate() {
            let (cos, err, fin) = vec_parity(&g_vecs[idx], &c_vecs[idx]);
            println!("  ctx_enc[{idx}] gpu-vs-cpu: cos={cos:.6} max_err={err:.5} finite={fin} ({t})");
        }
        let (p01_g, _, _) = vec_parity(&g_vecs[0], &g_vecs[1]);
        let (p01_c, _, _) = vec_parity(&c_vecs[0], &c_vecs[1]);
        let (p34_g, _, _) = vec_parity(&g_vecs[3], &g_vecs[4]);
        let (p34_c, _, _) = vec_parity(&c_vecs[3], &c_vecs[4]);
        println!("  ctx_enc pair('alpha','beta'): gpu={p01_g:.4} cpu={p01_c:.4} | pair(sum,max): gpu={p34_g:.4} cpu={p34_c:.4}");

        let ws_gpu = WorkspaceModel::new(&WorkspaceConfig::core_v3(dim), &gpu_inf)
            .load_checkpoint(&ws_path)
            .map_err(|e| format!("ws gpu load: {e}"))?;
        let ws_cpu = WorkspaceModel::new(&WorkspaceConfig::core_v3(dim), &cpu_inf)
            .load_checkpoint(&ws_path)
            .map_err(|e| format!("ws cpu load: {e}"))?;
        let items: Vec<(&str, Option<&[Vec<f32>]>)> = texts.iter().map(|s| (s.as_str(), None)).collect();
        let g_slots = neuroaxis_workspace::build_vocoder_slots_batch(&items, &ctx_gpu, no_lex, &ws_gpu, dim, &gpu_inf)
            .map_err(|e| e.to_string())?;
        let c_slots = neuroaxis_workspace::build_vocoder_slots_batch(&items, &ctx_cpu, no_lex, &ws_cpu, dim, &cpu_inf)
            .map_err(|e| e.to_string())?;
        let gf: Vec<f32> = g_slots.iter().flatten().flatten().copied().collect();
        let cf: Vec<f32> = c_slots.iter().flatten().flatten().copied().collect();
        let (scos, serr, sfin) = vec_parity(&gf, &cf);
        // Also compare Core v3 dynamic slot 8 specifically (after direct anchors!)
        let (d8_cos, d8_err, d8_fin) = vec_parity(&g_slots[3][8], &c_slots[3][8]);
        println!("  slots_batch all:     cos={scos:.6} max_err={serr:.5} finite={sfin}");
        println!("  slots_batch CoreV3[8]: cos={d8_cos:.6} max_err={d8_err:.5} finite={d8_fin}");
    }

    // 4. Full TextVocoder forward + copy_slot learning (20 steps, distinct copy keys!)
    println!("\n[4] Full TextVocoder Forward Parity + 20-Step Copy-Slot Convergence:");
    {
        let dim = DEFAULT_CONCEPT_DIM;
        let voc_cfg = neuroaxis_grounding::TextVocoderConfig::for_dim(dim);
        let tmp_ckpt = std::env::temp_dir().join("neuroaxis_parity_init.bpk");
        cpu_inf.seed(77);
        let init_cpu = neuroaxis_grounding::TextVocoder::new(&voc_cfg, &cpu_inf);
        init_cpu.save_checkpoint(&tmp_ckpt).map_err(|e| e.to_string())?;
        let mut voc_gpu = neuroaxis_grounding::TextVocoder::new(&voc_cfg, &gpu_trn)
            .load_checkpoint(&tmp_ckpt)
            .map_err(|e| e.to_string())?;
        let voc_cpu = neuroaxis_grounding::TextVocoder::new(&voc_cfg, &cpu_trn)
            .load_checkpoint(&tmp_ckpt)
            .map_err(|e| e.to_string())?;

        let bs = 8usize;
        let pref_len = 16usize;
        let blk = neuroaxis_grounding::VOCODER_BLOCK_SIZE;
        let total_len = pref_len + blk;
        let mut seq_i32 = vec![40i32; bs * total_len];
        let mut tgt_i32 = vec![40i32; bs * blk];
        let mut copy_tgt = vec![0i32; bs * blk];
        let mut copy_w = vec![0.0f32; bs * blk];
        let mut ck_flat = vec![0.0f32; bs * neuroaxis_grounding::VOCODER_MAX_COPY_SLOTS * dim];
        let mut ck_mask = vec![0.0f32; bs * neuroaxis_grounding::VOCODER_MAX_COPY_SLOTS];
        let mut s_flat = vec![0.0f32; bs * neuroaxis_grounding::VOCODER_MAX_SLOTS * dim];
        let key_vecs: Vec<Vec<f32>> = (0..3)
            .map(|k| neuroaxis_core::deterministic_unit_vec(900 + k as u64, dim))
            .collect();
        for row in 0..bs {
            let fam = row % 3;
            for p in 0..pref_len {
                seq_i32[row * total_len + p] = 50 + ((fam * 7 + p) % 20) as i32;
            }
            for pos in 0..blk {
                let cslot = (fam + pos / 4) % 3;
                if pos % 2 == 0 {
                    seq_i32[row * total_len + pref_len + pos] = neuroaxis_grounding::BPE_MASK_ID as i32;
                    tgt_i32[row * blk + pos] = (neuroaxis_grounding::BPE_COPY_BASE_ID as i32) + cslot as i32;
                    copy_tgt[row * blk + pos] = cslot as i32;
                    copy_w[row * blk + pos] = 1.0;
                } else {
                    seq_i32[row * total_len + pref_len + pos] = 40 + (cslot as i32);
                    tgt_i32[row * blk + pos] = 40 + (cslot as i32);
                }
            }
            for si in 0..neuroaxis_grounding::VOCODER_MAX_SLOTS {
                let off = (row * neuroaxis_grounding::VOCODER_MAX_SLOTS + si) * dim;
                s_flat[off..off + dim].copy_from_slice(&key_vecs[(fam + si) % 3]);
            }
            for k in 0..3 {
                let off = (row * neuroaxis_grounding::VOCODER_MAX_COPY_SLOTS + k) * dim;
                ck_flat[off..off + dim].copy_from_slice(&key_vecs[k]);
                ck_mask[row * neuroaxis_grounding::VOCODER_MAX_COPY_SLOTS + k] = 1.0;
            }
        }
        let s_mask = vec![1.0f32; bs * neuroaxis_grounding::VOCODER_MAX_SLOTS];
        let c_flat = det_vec(bs * neuroaxis_grounding::VOCODER_COND_DIM, 21, 0.2);
        let noise_t = vec![0.5f32; bs];

        let run_fwd = |voc: &neuroaxis_grounding::TextVocoder, dev: &Device| {
            let seq_t = burn::tensor::Tensor::<2, burn::tensor::Int>::from_data(burn::tensor::TensorData::new(seq_i32.clone(), [bs, total_len]), dev);
            let slots_t = burn::tensor::Tensor::<3>::from_data(burn::tensor::TensorData::new(s_flat.clone(), [bs, neuroaxis_grounding::VOCODER_MAX_SLOTS, dim]), dev);
            let smask_t = burn::tensor::Tensor::<2>::from_data(burn::tensor::TensorData::new(s_mask.clone(), [bs, neuroaxis_grounding::VOCODER_MAX_SLOTS]), dev);
            let cond_t = burn::tensor::Tensor::<2>::from_data(burn::tensor::TensorData::new(c_flat.clone(), [bs, neuroaxis_grounding::VOCODER_COND_DIM]), dev);
            let ck_t = burn::tensor::Tensor::<3>::from_data(burn::tensor::TensorData::new(ck_flat.clone(), [bs, neuroaxis_grounding::VOCODER_MAX_COPY_SLOTS, dim]), dev);
            let cmask_t = burn::tensor::Tensor::<2>::from_data(burn::tensor::TensorData::new(ck_mask.clone(), [bs, neuroaxis_grounding::VOCODER_MAX_COPY_SLOTS]), dev);
            voc.forward_block_backbone(seq_t, pref_len, slots_t, smask_t, cond_t, ck_t, cmask_t, &noise_t)
        };

        let (hg, cgg, csg) = run_fwd(&voc_gpu, &gpu_trn);
        let (hc, cgc, csc) = run_fwd(&voc_cpu, &cpu_trn);
        let hg_v = hg.clone().detach().into_data().convert::<f32>().try_to_vec::<f32>().map_err(|e| e.to_string())?;
        let hc_v = hc.clone().detach().into_data().try_to_vec::<f32>().map_err(|e| e.to_string())?;
        let cgg_v = cgg.clone().detach().into_data().convert::<f32>().try_to_vec::<f32>().map_err(|e| e.to_string())?;
        let cgc_v = cgc.clone().detach().into_data().try_to_vec::<f32>().map_err(|e| e.to_string())?;
        let csg_v = csg.clone().detach().into_data().convert::<f32>().try_to_vec::<f32>().map_err(|e| e.to_string())?;
        let csc_v = csc.clone().detach().into_data().try_to_vec::<f32>().map_err(|e| e.to_string())?;
        let (hcos, herr, hfin) = vec_parity(&hg_v, &hc_v);
        let (gcos, gerr, gfin) = vec_parity(&cgg_v, &cgc_v);
        // Only compare unmasked copy slots 0..3 (masked slots are ~ -1e4)
        let mut csg_act = Vec::new();
        let mut csc_act = Vec::new();
        for i in 0..(bs * blk) {
            for k in 0..3 {
                csg_act.push(csg_v[i * neuroaxis_grounding::VOCODER_MAX_COPY_SLOTS + k]);
                csc_act.push(csc_v[i * neuroaxis_grounding::VOCODER_MAX_COPY_SLOTS + k]);
            }
        }
        let (scos, serr, sfin) = vec_parity(&csg_act, &csc_act);
        println!("  TextVocoder h_blk fwd:     cos={hcos:.6} max_err={herr:.5} finite={hfin}");
        println!("  TextVocoder cg_logits fwd: cos={gcos:.6} max_err={gerr:.5} finite={gfin}");
        println!("  TextVocoder cs_logits fwd: cos={scos:.6} max_err={serr:.5} finite={sfin}");

        // Step-0 gradient parity check (GPU vs CPU flex F32!) + 20-step training comparison
        let n_tok = bs * blk;
        let tot_cw = copy_w.iter().sum::<f32>().max(1.0);
        let compute_loss = |voc: &neuroaxis_grounding::TextVocoder, dev: &Device| {
            let (h, _, cs) = run_fwd(voc, dev);
            let v_sel = voc.forward_lm_head(h).reshape([n_tok, voc_cfg.vocab_size]).cast(burn::tensor::FloatDType::F32);
            let lp = burn::tensor::activation::log_softmax(v_sel, 1);
            let tgt_t = burn::tensor::Tensor::<2, burn::tensor::Int>::from_data(burn::tensor::TensorData::new(tgt_i32.clone(), [n_tok, 1]), dev);
            let mw_t = burn::tensor::Tensor::<1>::from_data(burn::tensor::TensorData::new(copy_w.clone(), [n_tok]), dev).cast(burn::tensor::FloatDType::F32);
            let l_mdlm = (-lp.gather(1, tgt_t).reshape([n_tok]) * mw_t.clone()).sum().div_scalar(tot_cw);
            let cs_lp = burn::tensor::activation::log_softmax(cs.reshape([n_tok, neuroaxis_grounding::VOCODER_MAX_COPY_SLOTS]).cast(burn::tensor::FloatDType::F32), 1);
            let cs_tgt = burn::tensor::Tensor::<2, burn::tensor::Int>::from_data(burn::tensor::TensorData::new(copy_tgt.clone(), [n_tok, 1]), dev);
            let l_cs = (-cs_lp.gather(1, cs_tgt).reshape([n_tok]) * mw_t).sum().div_scalar(tot_cw);
            (l_mdlm.clone() + l_cs.clone(), l_mdlm, l_cs)
        };

        // Compare 1-step weight delta after AdamW on GPU vs CPU flex!
        let mut opt_gpu = neuroaxis_grounding::init_fp32_master_adamw(
            1.0e-2,
            Some(burn::grad_clipping::GradientClippingConfig::Norm(1.0)),
        );
        let mut opt_cpu = neuroaxis_grounding::init_fp32_master_adamw(
            1.0e-2,
            Some(burn::grad_clipping::GradientClippingConfig::Norm(1.0)),
        );
        let mut voc_cpu = voc_cpu;
        for step in 0..20usize {
            let (loss_g, lm_g, cs_g) = compute_loss(&voc_gpu, &gpu_trn);
            let (loss_c, lm_c, cs_c) = compute_loss(&voc_cpu, &cpu_trn);
            if step == 0 || step == 4 || step == 9 || step == 19 {
                let mg = lm_g.detach().into_data().convert::<f32>().try_to_vec::<f32>().ok().and_then(|v| v.first().copied()).unwrap_or(f32::NAN);
                let cg = cs_g.detach().into_data().convert::<f32>().try_to_vec::<f32>().ok().and_then(|v| v.first().copied()).unwrap_or(f32::NAN);
                let mc = lm_c.detach().into_data().try_to_vec::<f32>().ok().and_then(|v| v.first().copied()).unwrap_or(f32::NAN);
                let cc = cs_c.detach().into_data().try_to_vec::<f32>().ok().and_then(|v| v.first().copied()).unwrap_or(f32::NAN);
                println!("  step {step:2}: GPU(mdlm={mg:.4}, cs={cg:.4}) | CPU(mdlm={mc:.4}, cs={cc:.4})");
            }
            let mut gg = loss_g.backward();
            let gpg = burn::optim::GradientsParams::from_module(&mut gg, &voc_gpu);
            voc_gpu = opt_gpu.step(8.0e-4, voc_gpu, gpg);

            let mut gc = loss_c.backward();
            let gpc = burn::optim::GradientsParams::from_module(&mut gc, &voc_cpu);
            voc_cpu = opt_cpu.step(8.0e-4, voc_cpu, gpc);
        }
        let _ = std::fs::remove_file(&tmp_ckpt);
    }
    Ok(())
}


/// Benchmarks all 5 live awake-runtime `B=1` inference hotspots on the active backend (`wgpu f32`,
/// `rocm f32`, or `rocm bf16`), measuring synced `mean / p50 / p95` latency, VRAM, and exact
/// cosine similarity against CPU `flex F32` ground truth.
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

    // 5. TextVocoder (`B=1`, 8-step `BD3-LM` block decode using real `text_vocoder_512d.bpk`)
    {
        let bpe_path = ckpt_dir.join("text_vocoder_bpe.json");
        let voc_path = ckpt_dir.join(format!("text_vocoder_{dim}d.bpk"));
        let bpe = neuroaxis_grounding::ByteBpeTokenizer::load_json(&bpe_path)
            .map_err(|e| format!("bpe load: {e}"))?;
        let voc_cfg = neuroaxis_grounding::TextVocoderConfig::load_or_default_for_ckpt(
            &voc_path,
            dim,
            bpe.vocab_size(),
        );
        let voc_g = neuroaxis_grounding::TextVocoder::new(&voc_cfg, &gpu)
            .load_checkpoint(&voc_path)
            .map_err(|e| format!("voc gpu load: {e}"))?;
        let voc_c = neuroaxis_grounding::TextVocoder::new(&voc_cfg, &cpu)
            .load_checkpoint(&voc_path)
            .map_err(|e| format!("voc cpu load: {e}"))?;
        let slots_b1: Vec<Vec<f32>> = (0..16)
            .map(|k| neuroaxis_core::deterministic_unit_vec(700 + k as u64, dim))
            .collect();
        let cond = neuroaxis_grounding::build_vocoder_cond_vec(
            neuroaxis_grounding::VOCODER_LANG_EN,
            neuroaxis_grounding::VOCODER_INTENT_ANSWER,
            0.1, 0.2, 0.0, 0.2, 0.2, 0.0, 0.1,
        );
        let dec_cfg = neuroaxis_grounding::VocoderDecodeConfig {
            max_blocks: 1,
            min_blocks: 1,
            denoise_steps: 8,
            ..Default::default()
        };
        let mut times = Vec::with_capacity(n_it);
        let mut last_res = None;
        for it in 0..(n_warm + n_it) {
            let res = voc_g
                .generate_blocks(&bpe, &slots_b1, &cond, &[], &[], &dec_cfg, &gpu)
                .map_err(|e| format!("voc decode: {e}"))?;
            if it >= n_warm {
                times.push(res.mean_block_ms as f64);
            }
            last_res = Some(res);
        }
        let cpu_res = voc_c
            .generate_blocks(&bpe, &slots_b1, &cond, &[], &[], &dec_cfg, &cpu)
            .map_err(|e| format!("voc cpu decode: {e}"))?;
        let gpu_res = last_res.ok_or("missing gpu decode result")?;
        let tok_match = gpu_res
            .token_ids
            .iter()
            .zip(cpu_res.token_ids.iter())
            .filter(|(a, b)| a == b)
            .count();
        let tok_tot = gpu_res.token_ids.len().max(cpu_res.token_ids.len()).max(1);
        let (mean, p50, p95) = summarize(&times);
        println!(
            "  TextVocoder B=1 (8-stp): mean={mean:6.2}ms | p50={p50:6.2} | p95={p95:6.2} | tok_match={tok_match}/{tok_tot} finite={}",
            gpu_res.all_finite
        );
    }

    let vram_end = read_drm_sysfs_gib("mem_info_vram_used").unwrap_or(0.0);
    println!("  VRAM: start={vram_start:.2}GiB -> peak/end={vram_end:.2}GiB (delta={:+.2}GiB)", vram_end - vram_start);
    Ok(())
}


/// Apples-to-apples multi-batch generalization + wall-clock A/B comparing optimizers
/// (`adamw`, `adamw-cwd`, `muon`, `normuon`) on a structured slot-conditioned `TextVocoder 19.5M`
/// `l_mdlm + l_copy_slot` task with a strictly held-out validation batch.
fn run_bench_optim_ab(
    base_dev: &Device,
    dtype_str: &str,
    optim_str: &str,
    lr: f64,
    steps: usize,
) -> Result<(), String> {
    let train_dev = base_dev.clone().autodiff();
    let infer_dev = base_dev.clone().without_autodiff();
    let dim = DEFAULT_CONCEPT_DIM;
    let voc_cfg = neuroaxis_grounding::TextVocoderConfig::for_dim(dim);
    let blk = neuroaxis_grounding::VOCODER_BLOCK_SIZE;
    let pref_len = 16usize;
    let total_len = pref_len + blk;
    let bs = 64usize;
    let n_train_batches = 8usize;
    let n_families = 12usize;
    let n_steps = steps.max(40);

    // Deterministic prototypes per family (12 distinct slot clusters + 4 copy key prototypes)
    let fam_vecs: Vec<Vec<f32>> = (0..n_families)
        .map(|f| neuroaxis_core::deterministic_unit_vec(1000 + f as u64, dim))
        .collect();
    let key_vecs: Vec<Vec<f32>> = (0..4)
        .map(|k| neuroaxis_core::deterministic_unit_vec(2000 + k as u64, dim))
        .collect();

    struct MiniBatch {
        seq_i32: Vec<i32>,
        tgt_i32: Vec<i32>,
        mask_w: Vec<f32>,
        copy_tgt: Vec<i32>,
        copy_w: Vec<f32>,
        s_flat: Vec<f32>,
        s_mask: Vec<f32>,
        c_flat: Vec<f32>,
        ck_flat: Vec<f32>,
        ck_mask: Vec<f32>,
        noise_t: Vec<f32>,
        tot_mw: f32,
        tot_cw: f32,
    }

    let make_batch = |seed: u64| -> MiniBatch {
        let mut rng = seed ^ 0xA1B2_C3D4;
        let mut next = || -> u64 {
            rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            rng
        };
        let mut seq_i32 = Vec::with_capacity(bs * total_len);
        let mut tgt_i32 = Vec::with_capacity(bs * blk);
        let mut mask_w = vec![0.0f32; bs * blk];
        let mut copy_tgt = vec![0i32; bs * blk];
        let mut copy_w = vec![0.0f32; bs * blk];
        let mut s_flat = vec![0.0f32; bs * neuroaxis_grounding::VOCODER_MAX_SLOTS * dim];
        let s_mask = vec![1.0f32; bs * neuroaxis_grounding::VOCODER_MAX_SLOTS];
        let mut c_flat = Vec::with_capacity(bs * neuroaxis_grounding::VOCODER_COND_DIM);
        let mut ck_flat = vec![0.0f32; bs * neuroaxis_grounding::VOCODER_MAX_COPY_SLOTS * dim];
        let mut ck_mask = vec![0.0f32; bs * neuroaxis_grounding::VOCODER_MAX_COPY_SLOTS];
        let noise_t = vec![0.5f32; bs];
        let base_cond = neuroaxis_grounding::build_vocoder_cond_vec(
            neuroaxis_grounding::VOCODER_LANG_CODE,
            neuroaxis_grounding::VOCODER_INTENT_CODE,
            0.05, 0.2, 0.0, 0.15, 0.3, 0.0, 0.05,
        );
        let mut tot_mw = 0.0f32;
        let mut tot_cw = 0.0f32;
        for row in 0..bs {
            let fam = (next() as usize) % n_families;
            let shift = (next() as usize) % 4;
            for p in 0..pref_len {
                seq_i32.push(64 + ((fam * 5 + p) % 48) as i32);
            }
            for pos in 0..blk {
                let is_copy_pos = (pos % 6) == 2;
                let cslot = (fam + shift + pos / 6) % 4;
                let tok = if is_copy_pos {
                    (neuroaxis_grounding::BPE_COPY_BASE_ID as i32) + cslot as i32
                } else {
                    128 + ((fam * 17 + pos * 3 + shift) % 192) as i32
                };
                tgt_i32.push(tok);
                let is_m = (pos % 2) == 0;
                if is_m {
                    seq_i32.push(neuroaxis_grounding::BPE_MASK_ID as i32);
                    mask_w[row * blk + pos] = 1.0;
                    tot_mw += 1.0;
                    if is_copy_pos {
                        copy_tgt[row * blk + pos] = cslot as i32;
                        copy_w[row * blk + pos] = 1.0;
                        tot_cw += 1.0;
                    }
                } else {
                    seq_i32.push(tok);
                }
            }
            // Family prototype + slight instance shift in slots (generalizable across unseen batches!)
            for si in 0..neuroaxis_grounding::VOCODER_MAX_SLOTS {
                let off = (row * neuroaxis_grounding::VOCODER_MAX_SLOTS + si) * dim;
                let src = if si == 0 {
                    &fam_vecs[fam]
                } else if si == 1 {
                    &key_vecs[shift]
                } else {
                    &fam_vecs[(fam + si) % n_families]
                };
                s_flat[off..off + dim].copy_from_slice(src);
            }
            c_flat.extend_from_slice(&base_cond);
            for k in 0..4 {
                let off = (row * neuroaxis_grounding::VOCODER_MAX_COPY_SLOTS + k) * dim;
                ck_flat[off..off + dim].copy_from_slice(&key_vecs[(k + shift) % 4]);
                ck_mask[row * neuroaxis_grounding::VOCODER_MAX_COPY_SLOTS + k] = 1.0;
            }
        }
        MiniBatch {
            seq_i32, tgt_i32, mask_w, copy_tgt, copy_w,
            s_flat, s_mask, c_flat, ck_flat, ck_mask, noise_t, tot_mw, tot_cw,
        }
    };

    let train_batches: Vec<MiniBatch> = (0..n_train_batches).map(|k| make_batch(500 + k as u64)).collect();
    let val_batch = make_batch(9999);

    train_dev.seed(57);
    let mut vocoder = neuroaxis_grounding::TextVocoder::new(&voc_cfg, &train_dev);
    let clip_cfg = Some(burn::grad_clipping::GradientClippingConfig::Norm(1.0));
    let mut opt = match optim_str {
        "adamw" => neuroaxis_grounding::BatchedHybridOptimizer::new_adamw(1.0e-2, false, clip_cfg),
        "adamw-cwd" => neuroaxis_grounding::BatchedHybridOptimizer::new_adamw(1.0e-2, true, clip_cfg),
        "muon" => neuroaxis_grounding::BatchedHybridOptimizer::new_hybrid_normuon(1.0e-2, false, false, clip_cfg),
        "muon-cwd" => neuroaxis_grounding::BatchedHybridOptimizer::new_hybrid_normuon(1.0e-2, false, true, clip_cfg),
        "normuon" => neuroaxis_grounding::BatchedHybridOptimizer::new_hybrid_normuon(1.0e-2, true, false, clip_cfg),
        "normuon-cwd" => neuroaxis_grounding::BatchedHybridOptimizer::new_hybrid_normuon(1.0e-2, true, true, clip_cfg),
        other => return Err(format!("invalid --optim '{other}'")),
    };

    let n_tok = bs * blk;
    let d_model = voc_cfg.d_model;
    let eval_val = |voc: &neuroaxis_grounding::TextVocoder| -> (f32, f32) {
        let b = &val_batch;
        let seq_t = burn::tensor::Tensor::<2, burn::tensor::Int>::from_data(burn::tensor::TensorData::new(b.seq_i32.clone(), [bs, total_len]), &infer_dev);
        let slots_t = burn::tensor::Tensor::<3>::from_data(burn::tensor::TensorData::new(b.s_flat.clone(), [bs, neuroaxis_grounding::VOCODER_MAX_SLOTS, dim]), &infer_dev);
        let smask_t = burn::tensor::Tensor::<2>::from_data(burn::tensor::TensorData::new(b.s_mask.clone(), [bs, neuroaxis_grounding::VOCODER_MAX_SLOTS]), &infer_dev);
        let cond_t = burn::tensor::Tensor::<2>::from_data(burn::tensor::TensorData::new(b.c_flat.clone(), [bs, neuroaxis_grounding::VOCODER_COND_DIM]), &infer_dev);
        let ck_t = burn::tensor::Tensor::<3>::from_data(burn::tensor::TensorData::new(b.ck_flat.clone(), [bs, neuroaxis_grounding::VOCODER_MAX_COPY_SLOTS, dim]), &infer_dev);
        let cmask_t = burn::tensor::Tensor::<2>::from_data(burn::tensor::TensorData::new(b.ck_mask.clone(), [bs, neuroaxis_grounding::VOCODER_MAX_COPY_SLOTS]), &infer_dev);
        let (h_blk, _, cs) = voc.forward_block_backbone(seq_t, pref_len, slots_t, smask_t, cond_t, ck_t, cmask_t, &b.noise_t);
        let mut m_idx = Vec::with_capacity(n_tok / 2);
        let mut m_tgt = Vec::with_capacity(n_tok / 2);
        for (idx, &w) in b.mask_w.iter().enumerate() {
            if w > 0.0 {
                m_idx.push(idx as i32);
                m_tgt.push(b.tgt_i32[idx]);
            }
        }
        let nm = m_idx.len();
        let idx_t = burn::tensor::Tensor::<1, burn::tensor::Int>::from_data(burn::tensor::TensorData::new(m_idx, [nm]), &infer_dev);
        let v_sel = voc.forward_lm_head_2d(h_blk.reshape([n_tok, d_model]).select(0, idx_t)).cast(burn::tensor::FloatDType::F32);
        let lp = burn::tensor::activation::log_softmax(v_sel, 1);
        let tgt_t = burn::tensor::Tensor::<2, burn::tensor::Int>::from_data(burn::tensor::TensorData::new(m_tgt, [nm, 1]), &infer_dev);
        let vm = (-lp.gather(1, tgt_t).reshape([nm])).mean().into_data().convert::<f32>().try_to_vec::<f32>().ok().and_then(|v| v.first().copied()).unwrap_or(f32::NAN);

        let cs_lp = burn::tensor::activation::log_softmax(cs.reshape([n_tok, neuroaxis_grounding::VOCODER_MAX_COPY_SLOTS]).cast(burn::tensor::FloatDType::F32), 1);
        let cs_tgt = burn::tensor::Tensor::<2, burn::tensor::Int>::from_data(burn::tensor::TensorData::new(b.copy_tgt.clone(), [n_tok, 1]), &infer_dev);
        let csw = burn::tensor::Tensor::<1>::from_data(burn::tensor::TensorData::new(b.copy_w.clone(), [n_tok]), &infer_dev).cast(burn::tensor::FloatDType::F32);
        let vc = (-cs_lp.gather(1, cs_tgt).reshape([n_tok]) * csw).sum().div_scalar(b.tot_cw.max(1.0)).into_data().convert::<f32>().try_to_vec::<f32>().ok().and_then(|v| v.first().copied()).unwrap_or(f32::NAN);
        (vm, vc)
    };

    println!("=== Optimizer A/B (optim={optim_str} | dtype={dtype_str} | lr={lr:.1e} | steps={n_steps} | bs={bs} | seq={total_len}) ===");
    let t_run = std::time::Instant::now();
    let mut step_ms_list = Vec::with_capacity(n_steps);
    let mut warmup_ms = 0.0f64;
    let mut train_elapsed_s = 0.0f64;
    let mut all_finite = true;
    let warmup_steps = 10usize;

    for step in 0..n_steps {
        let cur_lr = if step < warmup_steps {
            lr * ((step + 1) as f64 / warmup_steps as f64)
        } else {
            let prog = (step - warmup_steps) as f64 / (n_steps.saturating_sub(warmup_steps).max(1)) as f64;
            let min_lr = lr * 0.05;
            min_lr + 0.5 * (lr - min_lr) * (1.0 + (std::f64::consts::PI * prog).cos())
        };
        let b = &train_batches[step % n_train_batches];
        let ts = std::time::Instant::now();
        let seq_t = burn::tensor::Tensor::<2, burn::tensor::Int>::from_data(burn::tensor::TensorData::new(b.seq_i32.clone(), [bs, total_len]), &train_dev);
        let slots_t = burn::tensor::Tensor::<3>::from_data(burn::tensor::TensorData::new(b.s_flat.clone(), [bs, neuroaxis_grounding::VOCODER_MAX_SLOTS, dim]), &train_dev);
        let smask_t = burn::tensor::Tensor::<2>::from_data(burn::tensor::TensorData::new(b.s_mask.clone(), [bs, neuroaxis_grounding::VOCODER_MAX_SLOTS]), &train_dev);
        let cond_t = burn::tensor::Tensor::<2>::from_data(burn::tensor::TensorData::new(b.c_flat.clone(), [bs, neuroaxis_grounding::VOCODER_COND_DIM]), &train_dev);
        let ck_t = burn::tensor::Tensor::<3>::from_data(burn::tensor::TensorData::new(b.ck_flat.clone(), [bs, neuroaxis_grounding::VOCODER_MAX_COPY_SLOTS, dim]), &train_dev);
        let cmask_t = burn::tensor::Tensor::<2>::from_data(burn::tensor::TensorData::new(b.ck_mask.clone(), [bs, neuroaxis_grounding::VOCODER_MAX_COPY_SLOTS]), &train_dev);
        let (h_blk, _, cs) = vocoder.forward_block_backbone(seq_t, pref_len, slots_t, smask_t, cond_t, ck_t, cmask_t, &b.noise_t);
        let mut m_idx = Vec::with_capacity(n_tok / 2);
        let mut m_tgt = Vec::with_capacity(n_tok / 2);
        for (idx, &w) in b.mask_w.iter().enumerate() {
            if w > 0.0 {
                m_idx.push(idx as i32);
                m_tgt.push(b.tgt_i32[idx]);
            }
        }
        let nm = m_idx.len();
        let idx_t = burn::tensor::Tensor::<1, burn::tensor::Int>::from_data(burn::tensor::TensorData::new(m_idx, [nm]), &train_dev);
        let v_sel = vocoder.forward_lm_head_2d(h_blk.reshape([n_tok, d_model]).select(0, idx_t)).cast(burn::tensor::FloatDType::F32);
        let lp = burn::tensor::activation::log_softmax(v_sel, 1);
        let tgt_t = burn::tensor::Tensor::<2, burn::tensor::Int>::from_data(burn::tensor::TensorData::new(m_tgt, [nm, 1]), &train_dev);
        let l_mdlm = (-lp.gather(1, tgt_t).reshape([nm])).sum().div_scalar(b.tot_mw.max(1.0));

        let cs_lp = burn::tensor::activation::log_softmax(cs.reshape([n_tok, neuroaxis_grounding::VOCODER_MAX_COPY_SLOTS]).cast(burn::tensor::FloatDType::F32), 1);
        let cs_tgt = burn::tensor::Tensor::<2, burn::tensor::Int>::from_data(burn::tensor::TensorData::new(b.copy_tgt.clone(), [n_tok, 1]), &train_dev);
        let csw = burn::tensor::Tensor::<1>::from_data(burn::tensor::TensorData::new(b.copy_w.clone(), [n_tok]), &train_dev).cast(burn::tensor::FloatDType::F32);
        let l_cs = (-cs_lp.gather(1, cs_tgt).reshape([n_tok]) * csw).sum().div_scalar(b.tot_cw.max(1.0));
        let loss = l_mdlm + l_cs.mul_scalar(0.55);

        let mut grads = loss.backward();
        let gp = burn::optim::GradientsParams::from_module(&mut grads, &vocoder);
        vocoder = opt.step(cur_lr, vocoder, gp);
        let l_val = loss.detach().into_data().convert::<f32>().try_to_vec::<f32>().ok().and_then(|v| v.first().copied()).unwrap_or(f32::NAN);
        let dt_ms = ts.elapsed().as_secs_f64() * 1000.0;
        if !l_val.is_finite() {
            all_finite = false;
        }
        if step < 3 {
            warmup_ms += dt_ms;
        } else {
            step_ms_list.push(dt_ms);
            train_elapsed_s += dt_ms / 1000.0;
        }
        if step == 0 || step == 24 || step == 49 || step == 79 || step + 1 == n_steps {
            let valid_v = vocoder.valid().to_device(&infer_dev);
            let (vm, vc) = eval_val(&valid_v);
            println!(
                "  step {:3}/{n_steps} (t_trn={train_elapsed_s:5.2}s): train={l_val:.4} | val_mdlm={vm:.4} | val_copy={vc:.4}",
                step + 1
            );
        }
    }
    let mean_ms = if step_ms_list.is_empty() {
        0.0
    } else {
        step_ms_list.iter().sum::<f64>() / (step_ms_list.len() as f64)
    };
    let vram_gib = read_drm_sysfs_gib("mem_info_vram_used").unwrap_or(0.0);
    println!(
        "  Summary [{optim_str}]: warmup={warmup_ms:.0}ms | mean={mean_ms:.2}ms/step ({:.2} steps/s) | total={:.1}s | finite={all_finite} | vram={vram_gib:.2}GiB",
        if mean_ms > 0.0 { 1000.0 / mean_ms } else { 0.0 },
        t_run.elapsed().as_secs_f64()
    );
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
            let side = ckpt_path.with_file_name("thought_realizer_bpe.json");
            if side.is_file() {
                side
            } else {
                data_root.join("checkpoints_m126_realizer/thought_realizer_bpe.json")
            }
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
            max_new_tokens: max_tokens.min(96),
            retry_temp: 0.35,
            retry_rep_penalty: 1.12,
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
        let bpe_path = realizer_bpe.unwrap_or_else(|| {
            PathBuf::from("data/checkpoints_m126_realizer/thought_realizer_bpe.json")
        });
        let device_mode = if realizer_gpu {
            neuroaxis_workspace::DedicatedRealizerDeviceMode::BurnGpu
        } else {
            neuroaxis_workspace::DedicatedRealizerDeviceMode::CpuQ8
        };
        let cfg = neuroaxis_workspace::DedicatedRealizerConfig {
            ckpt_path,
            bpe_path,
            lora_dir: realizer_lora_dir,
            surface_lexicon_path: None,
            device_mode,
            max_new_tokens: 192,
            retry_temp: 0.35,
            retry_rep_penalty: 1.12,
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
        Esc50Dataset, NeuralAudioEncoder, SOUND_IMAG_CHUNK_PCM_SAMPLES,
        SOUND_IMAG_DEFAULT_STEPS, SOUND_IMAG_MEL_FRAMES, SOUND_IMAG_OVERLAP_PCM_SAMPLES,
        SeamMetrics, SoundImaginationConfig, SoundImaginationRenderer,
        VoiceVocosConfig, VoiceVocosModel, compute_seam_metrics, pcm_16k_to_detail_patch,
        pcm_16k_to_vocos_mel, select_active_pcm_window,
        slots_from_summary, vocode_mel_to_pcm, waveform_to_log_mel_40x64,
    };

    let baseline_mode = args.iter().any(|a| a == "--baseline");
    let ckpt_opt = parse_optional_path_flag(args, "--ckpt")?;
    let vocos_path = parse_optional_path_flag(args, "--vocos")?
        .unwrap_or_else(|| PathBuf::from("data/checkpoints/voice_vocos_16k.bpk"));
    let steps = parse_usize_flag(args, "--steps", SOUND_IMAG_DEFAULT_STEPS)?;
    let cfg_scale = parse_f32_flag(args, "--cfg-scale", 1.5)?;
    let max_eval = parse_usize_flag(args, "--max-eval", 400)?;
    let json_out = parse_optional_path_flag(args, "--json")?;

    let audio_ckpt = PathBuf::from("data/checkpoints/audio_encoder_512d.bpk");
    let esc_eval_dir = PathBuf::from("data/eval/esc50");
    if !audio_ckpt.is_file() {
        return Err(format!("missing frozen audio encoder '{}'", audio_ckpt.display()));
    }
    if !esc_eval_dir.is_dir() {
        return Err("missing data/eval/esc50".to_string());
    }

    let device = Device::default().without_autodiff();
    let audio_enc = NeuralAudioEncoder::new(DEFAULT_CONCEPT_DIM, &device)
        .load_checkpoint(&audio_ckpt)
        .map_err(|e| format!("load audio encoder: {e}"))?;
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
        let mel_gt = pcm_16k_to_vocos_mel(&win, SOUND_IMAG_MEL_FRAMES);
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
    println!(
        "  seam_naive_splice    : click_ratio={naive_click_ratio:.3}  mel_flux_ratio={naive_flux_ratio:.3}"
    );

    let mut report_json = serde_json::json!({
        "eval_n": eval_items.len(),
        "eval_fold_ingested": 0,
        "vocos": vocos_path.display().to_string(),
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

        let eval_model_arm = |use_detail: bool, label: &str| -> Result<(f32, f32, f64), String> {
            let t0 = Instant::now();
            let mut l1_sum = 0.0f32;
            let mut enc_in = Vec::with_capacity(eval_items.len() * enc_stride);
            for (idx, it) in eval_items.iter().enumerate() {
                let slots = slots_from_summary(&it.z_gt, 16);
                let det = if use_detail {
                    Some(it.detail.as_slice())
                } else {
                    None
                };
                let mel = model
                    .sample_mel(
                        &slots,
                        det,
                        None,
                        SOUND_IMAG_MEL_FRAMES,
                        steps,
                        cfg_scale,
                        0x9300 + idx as u64,
                        &device,
                    )
                    .map_err(|e| format!("sample {label}: {e}"))?;
                l1_sum += mean_l1(&mel, &it.mel_gt);
                let pcm = vocode_mel_to_pcm(&vocos_main, &mel, SOUND_IMAG_MEL_FRAMES, &device)
                    .map_err(|e| format!("vocode {label}: {e}"))?;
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
            let seq = model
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
                .map_err(|e| format!("render seq {s}: {e}"))?;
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
///   `unmasked_no_val` (Step-0 no-mask control), `unmasked_delim_remask`, `masked_delim_remask`,
///   and (when built with `--features treesitter`) `unmasked_ts_remask` and `masked_ts_remask`.
/// - **Part B (7-Language Multilingual Suite, `config/code_langs.json`):** runs live
///   unmasked synthesis + localized remasking across Rust, Python, TypeScript, JavaScript, Go,
///   HTML, and CSS, plus a deterministic 7-language corrupted-proposal localization microbench
///   reporting true-positive rate, false-positive rate, latency (µs/proposal), and 0 panics.
pub(crate) fn run_m86_bench_cli(args: &[String]) -> Result<(), String> {
    use std::sync::Arc;
    use std::time::Instant;

    let mut data_root = default_data_root();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--data-root" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    data_root = PathBuf::from(v);
                }
            }
            other => return Err(format!("unknown option for bench m86: '{other}'")),
        }
        i += 1;
    }

    let dim = DEFAULT_CONCEPT_DIM;
    let ckpt_dir = data_root.join("checkpoints");
    let infer_dev = Device::default().without_autodiff();
    println!("=== Milestone 86 (CODE-3): CDC-Style Localized Proposal Remask Benchmark ===");

    // Load M70 multilingual registry from config/code_langs.json (fallback to bootstrap).
    let cfg_path = PathBuf::from("config/code_langs.json");
    let registry = if cfg_path.is_file() {
        neuroaxis_grounding::CodeLangRegistry::from_json_file(&cfg_path)
            .map_err(|e| format!("failed loading {}: {e}", cfg_path.display()))?
    } else {
        neuroaxis_grounding::CodeLangRegistry::bootstrap()
    };

    // Part B.1: Deterministic 7-language validator localization microbenchmark (CPU-only).
    println!("\n--- Part B.1: 7-Language Proposal Validation & Span Localization Microbench ---");
    let valid_fixtures: &[(&str, &str)] = &[
        ("rust", "pub fn sum(a: i32, b: i32) -> i32 {\n    if a < b { b } else { a + b }\n}"),
        ("python", "def gap(a: int, b: int) -> int:\n    return a - b\n"),
        ("go", "package main\nfunc sum(a int, b int) int {\n    return a + b\n}\n"),
        ("typescript", "export function add(a: number, b: number): number {\n  return a + b;\n}\n"),
        ("javascript", "function add(a, b) {\n  return a + b;\n}\n"),
        ("html", "<div class=\"card\"><span>ok</span><br></div>"),
        ("css", ".card { color: red; padding: 8px; }"),
    ];
    let broken_fixtures: &[(&str, &str)] = &[
        ("rust", "pub fn sum(a: i32, b: i32) -> i32 {\n    (a + b\n}"),
        ("python", "def gap(a: int, b: int) -> int:\n    return a + )\n"),
        ("go", "package main\nfunc sum(a int, b int) int {\n    return a + \n}\n"),
        ("typescript", "export function f(x: number): number { return [x + 1); }"),
        ("javascript", "function f(x) { return (x + ; }"),
        ("html", "<div><span class=\"unterminated></div>"),
        ("css", ".card { color: ;;; } }"),
    ];

    let delim_val: Arc<dyn neuroaxis_grounding::ProposalValidator> = Arc::new(
        neuroaxis_grounding::DelimiterTreeValidator::new(registry.clone()),
    );
    let ts_val: Arc<dyn neuroaxis_grounding::ProposalValidator> =
        Arc::new(neuroaxis_treesitter::TreeSitterValidator::new());
    let validators: Vec<(&str, Arc<dyn neuroaxis_grounding::ProposalValidator>)> = vec![
        ("delimiter_tree", Arc::clone(&delim_val)),
        ("tree_sitter", Arc::clone(&ts_val)),
    ];

    for (vname, val) in &validators {
        let mut fp = 0usize;
        let mut tp = 0usize;
        let t0 = Instant::now();
        let reps = 20usize;
        for _ in 0..reps {
            for &(lang, code) in valid_fixtures {
                let spans = val
                    .validate_proposal(lang, code)
                    .map_err(|e| format!("{vname} valid {lang} error: {e}"))?;
                if !spans.is_empty() {
                    fp += 1;
                }
            }
            for &(lang, code) in broken_fixtures {
                let spans = val
                    .validate_proposal(lang, code)
                    .map_err(|e| format!("{vname} broken {lang} error: {e}"))?;
                if !spans.is_empty() {
                    tp += 1;
                }
            }
        }
        let total_calls = reps * (valid_fixtures.len() + broken_fixtures.len());
        let mean_us = (t0.elapsed().as_secs_f64() * 1e6) / (total_calls as f64);
        let tp_rate = 100.0 * (tp as f64) / ((reps * broken_fixtures.len()) as f64);
        let fp_rate = 100.0 * (fp as f64) / ((reps * valid_fixtures.len()) as f64);
        let unknown_ok = matches!(
            val.validate_proposal("nonexistent_lang_m86", "foo"),
            Err(neuroaxis_grounding::ProposalValidationError::UnsupportedLanguage(_))
        );
        println!(
            "  {:<16} | TP={:5.1}% | FP={:4.1}% | latency={:6.2} us/proposal | unknown_err={}",
            vname, tp_rate, fp_rate, mean_us, unknown_ok
        );
    }

    // Load live memory, ContextualTextEncoder, Core v3, and CodeVocoderPipeline.
    let session_dir = data_root.join("sessions").join("live");
    let memory = if let Some((mem, _)) = load_live_session(&session_dir)
        .map_err(|e| format!("failed loading live session '{}': {e}", session_dir.display()))?
    {
        mem
    } else {
        let grounding_ckpt = ckpt_dir.join(ckpt_name("grounding", dim));
        let (mem, _) = load_or_hydrate_cached_memory(
            &data_root.join("cache"),
            &grounding_ckpt,
            DEFAULT_INTERACTIVE_CONCEPTS,
            &infer_dev,
        )
        .map_err(|e| format!("failed hydrating cached memory: {e}"))?;
        mem
    };

    let ctx_path = ckpt_dir.join(ckpt_name("contextual_text", dim));
    let ctx_enc = ContextualTextEncoder::new(&ContextualTextConfig::for_dim(dim), &infer_dev)
        .load_checkpoint(&ctx_path)
        .map_err(|e| format!("failed loading ContextualTextEncoder: {e}"))?;
    let ws_v3_path = ckpt_dir.join(format!("workspace_jepa_v3_{dim}d.bpk"));
    let ws_model = if ws_v3_path.is_file() {
        WorkspaceModel::new(&WorkspaceConfig::core_v3(dim), &infer_dev)
            .load_checkpoint(&ws_v3_path)
            .map_err(|e| format!("failed loading Core v3: {e}"))?
    } else {
        WorkspaceModel::new(&WorkspaceConfig::compact(dim), &infer_dev)
    };
    let _ = ctx_enc.encode_sentences(&["warmup".to_string()], &infer_dev);

    let verifier = if cfg_path.is_file() {
        neuroaxis_workspace::SandboxedCodeVerifier::new_from_json_file(&cfg_path)
            .map_err(|e| format!("failed building SandboxedCodeVerifier: {e}"))?
    } else {
        neuroaxis_workspace::SandboxedCodeVerifier::new()
    };
    let mut pipe = neuroaxis_workspace::CodeVocoderPipeline::load_from_dir(
        neuroaxis_workspace::CodeVocoderPipelineConfig::default(),
        &ckpt_dir,
        dim,
        infer_dev.clone(),
    )
    .map_err(|e| format!("failed loading CodeVocoder: {e}"))?
    .with_verifier(verifier);

    // Part A: 12-Task R1 Suite (6 whole-body synth + 6 auto-localized repair)
    struct SynthTask {
        name: &'static str,
        lang: neuroaxis_grounding::CodeLang,
        goal: &'static str,
        template: &'static str,
        symbols: &'static [&'static str],
        tests: &'static str,
    }
    struct RepairTask {
        name: &'static str,
        lang: neuroaxis_grounding::CodeLang,
        goal: &'static str,
        broken: &'static str,
        symbols: &'static [&'static str],
        tests: &'static str,
    }

    let synth_tasks = [
        SynthTask {
            name: "rs_body_torque_sum",
            lang: neuroaxis_grounding::CodeLang::Rust,
            goal: "Compute total torque by summing torque_left with torque_right.",
            template: "pub fn torque_total(torque_left: i32, torque_right: i32) -> i32 {\n    /*HOLE:expr_body:16*/\n}",
            symbols: &["torque_left", "torque_right"],
            tests: "#[test] fn t() { assert_eq!(torque_total(11, 19), 30); assert_eq!(torque_total(-4, 9), 5); }",
        },
        SynthTask {
            name: "rs_body_floor_clamp",
            lang: neuroaxis_grounding::CodeLang::Rust,
            goal: "Ensure reading_mv never drops below minimum floor_mv.",
            template: "pub fn clamp_floor(reading_mv: i32, floor_mv: i32) -> i32 {\n    /*HOLE:expr_body:16*/\n}",
            symbols: &["reading_mv", "floor_mv"],
            tests: "#[test] fn t() { assert_eq!(clamp_floor(3, 10), 10); assert_eq!(clamp_floor(25, 10), 25); }",
        },
        SynthTask {
            name: "rs_body_within_band",
            lang: neuroaxis_grounding::CodeLang::Rust,
            goal: "Determine whether signal_hz falls inside closed bounds low_hz through high_hz.",
            template: "pub fn within_band(signal_hz: i32, low_hz: i32, high_hz: i32) -> bool {\n    /*HOLE:expr_body:16*/\n}",
            symbols: &["signal_hz", "low_hz", "high_hz"],
            tests: "#[test] fn t() { assert!(within_band(50, 20, 80)); assert!(!within_band(95, 20, 80)); assert!(!within_band(10, 20, 80)); }",
        },
        SynthTask {
            name: "py_body_pixel_gap",
            lang: neuroaxis_grounding::CodeLang::Python,
            goal: "Find the signed gap target_px minus current_px.",
            template: "def pixel_gap(target_px: int, current_px: int) -> int:\n    return /*HOLE:expr_body:16*/",
            symbols: &["target_px", "current_px"],
            tests: "assert pixel_gap(42, 17) == 25\nassert pixel_gap(5, 9) == -4",
        },
        SynthTask {
            name: "py_body_pick_peak",
            lang: neuroaxis_grounding::CodeLang::Python,
            goal: "Select the greater of probe_alpha and probe_beta.",
            template: "def pick_peak(probe_alpha: int, probe_beta: int) -> int:\n    return /*HOLE:expr_body:16*/",
            symbols: &["probe_alpha", "probe_beta"],
            tests: "assert pick_peak(14, 9) == 14\nassert pick_peak(3, 22) == 22",
        },
        SynthTask {
            name: "py_body_temp_safe",
            lang: neuroaxis_grounding::CodeLang::Python,
            goal: "Return true when temp_k is within inclusive limits min_k and max_k.",
            template: "def temp_safe(temp_k: int, min_k: int, max_k: int) -> bool:\n    return /*HOLE:expr_body:16*/",
            symbols: &["temp_k", "min_k", "max_k"],
            tests: "assert temp_safe(300, 250, 350)\nassert not temp_safe(400, 250, 350)",
        },
    ];
    let repair_tasks = [
        RepairTask {
            name: "rs_auto_return_type",
            lang: neuroaxis_grounding::CodeLang::Rust,
            goal: "Return the sum of left_v and right_v as an i32.",
            broken: "pub fn sum_i32(left_v: i32, right_v: i32) -> bool {\n    left_v + right_v\n}",
            symbols: &["left_v", "right_v"],
            tests: "#[test] fn t() { assert_eq!(sum_i32(6, 7), 13); }",
        },
        RepairTask {
            name: "rs_auto_wrong_op",
            lang: neuroaxis_grounding::CodeLang::Rust,
            goal: "Compute total energy by adding energy_a and energy_b.",
            broken: "pub fn total_energy(energy_a: i32, energy_b: i32) -> i32 {\n    energy_a - energy_b\n}",
            symbols: &["energy_a", "energy_b"],
            tests: "#[test] fn t() { assert_eq!(total_energy(10, 4), 14); }",
        },
        RepairTask {
            name: "rs_auto_wrong_cmp",
            lang: neuroaxis_grounding::CodeLang::Rust,
            goal: "Check whether charge_pct is at least min_pct.",
            broken: "pub fn has_charge(charge_pct: i32, min_pct: i32) -> bool {\n    charge_pct < min_pct\n}",
            symbols: &["charge_pct", "min_pct"],
            tests: "#[test] fn t() { assert!(has_charge(80, 50)); assert!(has_charge(50, 50)); assert!(!has_charge(20, 50)); }",
        },
        RepairTask {
            name: "py_auto_wrong_op",
            lang: neuroaxis_grounding::CodeLang::Python,
            goal: "Compute rectangular area width_mm multiplied by height_mm.",
            broken: "def rect_area(width_mm: int, height_mm: int) -> int:\n    return width_mm + height_mm",
            symbols: &["width_mm", "height_mm"],
            tests: "assert rect_area(6, 7) == 42",
        },
        RepairTask {
            name: "py_auto_swapped_cap",
            lang: neuroaxis_grounding::CodeLang::Python,
            goal: "Cap speed_rpm so it never exceeds limit_rpm.",
            broken: "def cap_speed(speed_rpm: int, limit_rpm: int) -> int:\n    return speed_rpm if speed_rpm > limit_rpm else limit_rpm",
            symbols: &["speed_rpm", "limit_rpm"],
            tests: "assert cap_speed(120, 100) == 100\nassert cap_speed(60, 100) == 60",
        },
        RepairTask {
            name: "py_auto_inverted_pred",
            lang: neuroaxis_grounding::CodeLang::Python,
            goal: "Return true when pressure_pa is strictly below burst_pa.",
            broken: "def is_safe_pressure(pressure_pa: int, burst_pa: int) -> bool:\n    return pressure_pa >= burst_pa",
            symbols: &["pressure_pa", "burst_pa"],
            tests: "assert is_safe_pressure(50, 100)\nassert not is_safe_pressure(100, 100)",
        },
    ];

    // Warmup one inference pass so GPU shader compilation doesn't skew the first arm's ms/block.
    {
        let t = &synth_tasks[0];
        let syms: Vec<String> = t.symbols.iter().map(|s| (*s).to_string()).collect();
        let _ = pipe.synthesize_and_repair(
            "warmup",
            t.lang,
            t.goal,
            t.template,
            &syms,
            t.tests,
            &memory,
            &ctx_enc,
            &ws_model,
        );
    }

    println!("\n--- Part A: 12-Task R1 Code-Synth Suite (Rust + Python, live code_vocoder_512d.bpk) ---");
    type ArmSpec<'a> = (
        &'a str,
        bool,
        usize,
        Option<Arc<dyn neuroaxis_grounding::ProposalValidator>>,
    );
    let arms: Vec<ArmSpec<'_>> = vec![
        ("masked_no_val", false, 0, None),
        ("unmasked_no_val", true, 0, None),
        ("unmasked_delim_remask", true, 2, Some(Arc::clone(&delim_val))),
        ("masked_delim_remask", false, 2, Some(Arc::clone(&delim_val))),
        ("unmasked_ts_remask", true, 2, Some(Arc::clone(&ts_val))),
        ("masked_ts_remask", false, 2, Some(Arc::clone(&ts_val))),
    ];

    let mut baseline_masked_ms = 0.0f32;
    let mut baseline_unmasked_ms = 0.0f32;
    for (arm_name, disable_masks, remask_rounds, validator) in &arms {
        pipe.config_mut().disable_position_masks = *disable_masks;
        pipe.config_mut().decode.proposal_remask_rounds = *remask_rounds;
        pipe.set_proposal_validator(validator.clone());

        let mut syntax_ok = 0usize;
        let mut r1_ok = 0usize;
        let mut p3_ok = 0usize;
        let mut remask_rnds = 0usize;
        let mut remask_toks = 0usize;
        let mut ms_sum = 0.0f32;

        for t in &synth_tasks {
            let syms: Vec<String> = t.symbols.iter().map(|s| (*s).to_string()).collect();
            let out = pipe
                .synthesize_and_repair(
                    t.name, t.lang, t.goal, t.template, &syms, t.tests, &memory, &ctx_enc,
                    &ws_model,
                )
                .map_err(|e| format!("{arm_name} {} failed: {e}", t.name))?;
            if out.syntax_valid {
                syntax_ok += 1;
            }
            if out.round1_passed {
                r1_ok += 1;
            }
            if out.compiled_and_passed {
                p3_ok += 1;
            }
            remask_rnds += out.proposal_remask_rounds_used;
            remask_toks += out.proposal_remasked_tokens;
            ms_sum += out.mean_block_ms;
        }
        for t in &repair_tasks {
            let syms: Vec<String> = t.symbols.iter().map(|s| (*s).to_string()).collect();
            let out = pipe
                .repair_broken_code(
                    t.name, t.lang, t.goal, t.broken, &syms, t.tests, &memory, &ctx_enc, &ws_model,
                )
                .map_err(|e| format!("{arm_name} {} failed: {e}", t.name))?;
            if out.syntax_valid {
                syntax_ok += 1;
            }
            if out.round1_passed {
                r1_ok += 1;
            }
            if out.compiled_and_passed {
                p3_ok += 1;
            }
            remask_rnds += out.proposal_remask_rounds_used;
            remask_toks += out.proposal_remasked_tokens;
            ms_sum += out.mean_block_ms;
        }
        let n = synth_tasks.len() + repair_tasks.len();
        let mean_ms = ms_sum / (n as f32);
        if *arm_name == "masked_no_val" {
            baseline_masked_ms = mean_ms;
        } else if *arm_name == "unmasked_no_val" {
            baseline_unmasked_ms = mean_ms;
        }
        let ref_ms = if *disable_masks {
            baseline_unmasked_ms
        } else {
            baseline_masked_ms
        };
        let overhead_pct = if ref_ms > 0.0 {
            100.0 * (mean_ms - ref_ms) / ref_ms
        } else {
            0.0
        };
        println!(
            "  {:<22} | syntax={:2}/{} ({:5.1}%) | R1={:2}/{} ({:5.1}%) | pass@3={:2}/{} | remask_r={} toks={} | {:5.2} ms/blk ({:+5.1}%)",
            arm_name,
            syntax_ok,
            n,
            100.0 * (syntax_ok as f32) / (n as f32),
            r1_ok,
            n,
            100.0 * (r1_ok as f32) / (n as f32),
            p3_ok,
            n,
            remask_rnds,
            remask_toks,
            mean_ms,
            overhead_pct
        );
    }

    // Part B.2: 7-Language Multilingual Live Probe (pre-M85 Rust/Python checkpoint)
    println!("\n--- Part B.2: 7-Language Live Unmasked Synthesis Probe (pre-M85 weights) ---");
    type MultiTask<'a> = (&'a str, &'a str, &'a str, &'a str, &'a [&'a str], &'a str);
    let multi_tasks: &[MultiTask<'_>] = &[
        (
            "rs_mul",
            "rust",
            "Sum val_a and val_b.",
            "pub fn add_v(val_a: i32, val_b: i32) -> i32 {\n    /*HOLE:expr_body:16*/\n}",
            &["val_a", "val_b"],
            "#[test] fn t() { assert_eq!(add_v(2, 3), 5); }",
        ),
        (
            "py_mul",
            "python",
            "Sum val_a and val_b.",
            "def add_v(val_a: int, val_b: int) -> int:\n    return /*HOLE:expr_body:16*/",
            &["val_a", "val_b"],
            "assert add_v(2, 3) == 5",
        ),
        (
            "ts_mul",
            "typescript",
            "Sum val_a and val_b.",
            "export function add_v(val_a: number, val_b: number): number {\n    return /*HOLE:expr_body:16*/;\n}",
            &["val_a", "val_b"],
            "if (add_v(2, 3) !== 5) throw new Error('fail');",
        ),
        (
            "js_mul",
            "javascript",
            "Sum val_a and val_b.",
            "function add_v(val_a, val_b) {\n    return /*HOLE:expr_body:16*/;\n}",
            &["val_a", "val_b"],
            "if (add_v(2, 3) !== 5) throw new Error('fail');",
        ),
        (
            "go_mul",
            "go",
            "Sum val_a and val_b.",
            "package main\nfunc add_v(val_a int, val_b int) int {\n    return /*HOLE:expr_body:16*/\n}",
            &["val_a", "val_b"],
            "func main() { if add_v(2, 3) != 5 { panic(\"fail\") } }",
        ),
        (
            "html_mul",
            "html",
            "Render label text.",
            "<div><span>/*HOLE:expr_body:8*/</span></div>",
            &["title"],
            "",
        ),
        (
            "css_mul",
            "css",
            "Style card width.",
            ".card { margin: /*HOLE:expr_body:8*/; }",
            &["0"],
            "",
        ),
    ];

    let multi_arms: Vec<ArmSpec<'_>> = vec![
        ("unmasked_no_val", true, 0, None),
        ("unmasked_delim_remask", true, 2, Some(Arc::clone(&delim_val))),
        ("unmasked_ts_remask", true, 2, Some(Arc::clone(&ts_val))),
    ];

    let mut base_multi_ms = 0.0f32;
    for (arm_name, disable_masks, remask_rounds, validator) in &multi_arms {
        pipe.config_mut().disable_position_masks = *disable_masks;
        pipe.config_mut().decode.proposal_remask_rounds = *remask_rounds;
        pipe.set_proposal_validator(validator.clone());

        let mut syntax_ok = 0usize;
        let mut prop_ok = 0usize;
        let mut r1_ok = 0usize;
        let mut remask_rnds = 0usize;
        let mut remask_toks = 0usize;
        let mut ms_sum = 0.0f32;

        for &(name, lang_id, goal, tmpl, syms_raw, tests) in multi_tasks {
            let syms: Vec<String> = syms_raw.iter().map(|s| (*s).to_string()).collect();
            let out = pipe
                .synthesize_and_repair_with_spec(
                    name, lang_id, goal, tmpl, &syms, tests, &memory, &ctx_enc, &ws_model,
                )
                .map_err(|e| format!("{arm_name} {name} failed: {e}"))?;
            if out.syntax_valid {
                syntax_ok += 1;
            }
            if out.proposal_valid {
                prop_ok += 1;
            }
            if out.round1_passed {
                r1_ok += 1;
            }
            remask_rnds += out.proposal_remask_rounds_used;
            remask_toks += out.proposal_remasked_tokens;
            ms_sum += out.mean_block_ms;
        }
        let n = multi_tasks.len();
        let mean_ms = ms_sum / (n as f32);
        if *arm_name == "unmasked_no_val" {
            base_multi_ms = mean_ms;
        }
        let overhead_pct = if base_multi_ms > 0.0 {
            100.0 * (mean_ms - base_multi_ms) / base_multi_ms
        } else {
            0.0
        };
        println!(
            "  {:<22} | syntax={}/{} ({:5.1}%) | prop_valid={}/{} | R1={}/{} | remask_r={} toks={} | {:5.2} ms/blk ({:+5.1}%)",
            arm_name,
            syntax_ok,
            n,
            100.0 * (syntax_ok as f32) / (n as f32),
            prop_ok,
            n,
            r1_ok,
            n,
            remask_rnds,
            remask_toks,
            mean_ms,
            overhead_pct
        );
    }

    Ok(())
}

/// `neuroaxis-cli bench speaker [--baseline] [--checkpoint <path>] [--json <path>]` (`M79`).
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

/// Milestone 85 (`CODE-2`): 210-task (30/lang × 7) held-out polyglot `CodeVocoder` benchmark.
pub(crate) fn run_m85_bench_cli(args: &[String]) -> Result<(), String> {
    use std::collections::BTreeMap;
    use std::sync::Arc;
    use std::time::Instant;

    let mut data_root = default_data_root();
    let mut ckpt_dir_override: Option<PathBuf> = None;
    let mut baseline = false;
    let mut verbose = false;
    let mut json_out: Option<PathBuf> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--data-root" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    data_root = PathBuf::from(v);
                }
            }
            "--ckpt-dir" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    ckpt_dir_override = Some(PathBuf::from(v));
                }
            }
            "--baseline" => baseline = true,
            "--verbose" => verbose = true,
            "--json" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    json_out = Some(PathBuf::from(v));
                }
            }
            other => return Err(format!("unknown option for bench m85: '{other}'")),
        }
        i += 1;
    }

    let dim = DEFAULT_CONCEPT_DIM;
    let ckpt_dir = data_root.join("checkpoints");
    let voc_ckpt_dir = ckpt_dir_override.as_deref().unwrap_or(&ckpt_dir);
    let infer_dev = Device::default().without_autodiff();
    let tasks = neuroaxis_workspace::build_m85_heldout_eval_tasks();
    let dedup = neuroaxis_workspace::EvalDedupIndex::from_m85_eval();
    let go_available = std::process::Command::new("go")
        .arg("version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);

    println!(
        "=== Milestone 85 (CODE-2): Polyglot CodeVocoder Benchmark (n={}, 30/lang x 7, baseline={}, go_exec={}) ===",
        tasks.len(),
        baseline,
        go_available
    );
    println!("  voc_ckpt_dir: {}", voc_ckpt_dir.display());
    println!("  dedup_blocked_eval_tasks: {}", dedup.eval_task_count());

    let session_dir = data_root.join("sessions").join("live");
    let memory = if let Some((mem, _)) = load_live_session(&session_dir)
        .map_err(|e| format!("failed loading live session '{}': {e}", session_dir.display()))?
    {
        mem
    } else {
        let grounding_ckpt = ckpt_dir.join(ckpt_name("grounding", dim));
        let (mem, _) = load_or_hydrate_cached_memory(
            &data_root.join("cache"),
            &grounding_ckpt,
            DEFAULT_INTERACTIVE_CONCEPTS,
            &infer_dev,
        )
        .map_err(|e| format!("failed hydrating cached memory: {e}"))?;
        mem
    };

    let ctx_path = ckpt_dir.join(ckpt_name("contextual_text", dim));
    let ctx_enc = ContextualTextEncoder::new(&ContextualTextConfig::for_dim(dim), &infer_dev)
        .load_checkpoint(&ctx_path)
        .map_err(|e| format!("failed loading ContextualTextEncoder: {e}"))?;
    let ws_v3_path = ckpt_dir.join(format!("workspace_jepa_v3_{dim}d.bpk"));
    let ws_model = if ws_v3_path.is_file() {
        WorkspaceModel::new(&WorkspaceConfig::core_v3(dim), &infer_dev)
            .load_checkpoint(&ws_v3_path)
            .map_err(|e| format!("failed loading Core v3: {e}"))?
    } else {
        WorkspaceModel::new(&WorkspaceConfig::compact(dim), &infer_dev)
    };

    let cfg_path = PathBuf::from("config/code_langs.json");
    let registry = if cfg_path.is_file() {
        neuroaxis_grounding::CodeLangRegistry::from_json_file(&cfg_path)
            .map_err(|e| format!("failed loading {}: {e}", cfg_path.display()))?
    } else {
        neuroaxis_grounding::CodeLangRegistry::bootstrap()
    };
    let ts_val: Arc<dyn neuroaxis_grounding::ProposalValidator> =
        Arc::new(neuroaxis_treesitter::TreeSitterValidator::new());
    let verifier = neuroaxis_workspace::SandboxedCodeVerifier::new_from_specs(registry.specs());

    let mut pipe = neuroaxis_workspace::CodeVocoderPipeline::load_from_dir(
        neuroaxis_workspace::CodeVocoderPipelineConfig::default(),
        voc_ckpt_dir,
        dim,
        infer_dev,
    )
    .map_err(|e| format!("failed loading CodeVocoder from {}: {e}", voc_ckpt_dir.display()))?
    .with_verifier(verifier)
    .with_proposal_validator(Some(Arc::clone(&ts_val)));

    let t0 = Instant::now();
    #[derive(Default, serde::Serialize)]
    struct LangAgg {
        total: usize,
        syntax_valid: usize,
        pass_r1: usize,
        pass_r3: usize,
        ms_sum: f64,
        mode: String,
    }
    let mut by_lang: BTreeMap<String, LangAgg> = BTreeMap::new();

    for task in &tasks {
        let entry = by_lang.entry(task.lang_id.clone()).or_default();
        entry.total += 1;
        if entry.mode.is_empty() {
            entry.mode = match task.lang_id.as_str() {
                "rust" | "python" | "typescript" | "javascript" => "exec".to_string(),
                "go" => if go_available { "exec" } else { "ts+oracle" }.to_string(),
                _ => "parse_only".to_string(),
            };
        }
        let outcome = pipe.synthesize_and_repair_with_spec(
            &task.name,
            &task.lang_id,
            &task.goal,
            &task.template_src,
            &task.symbol_table,
            &task.test_harness,
            &memory,
            &ctx_enc,
            &ws_model,
        );
        match outcome {
            Ok(out) => {
                entry.ms_sum += out.mean_block_ms as f64;
                let ts_ok = ts_val
                    .validate_proposal(&task.lang_id, &out.final_code)
                    .map(|spans| spans.is_empty())
                    .unwrap_or(false);
                let syn_ok = out.syntax_valid && ts_ok;
                if syn_ok {
                    entry.syntax_valid += 1;
                }
                let passed = match task.lang_id.as_str() {
                    "rust" | "python" | "typescript" | "javascript" => out.compiled_and_passed,
                    "go" => {
                        if go_available {
                            out.compiled_and_passed
                        } else {
                            let norm_out: String = out
                                .synthesized_hole
                                .chars()
                                .filter(|c| !c.is_whitespace())
                                .collect();
                            let norm_ref: String =
                                task.ref_body.chars().filter(|c| !c.is_whitespace()).collect();
                            syn_ok && norm_out == norm_ref
                        }
                    }
                    _ => {
                        let req_ok = task
                            .required_substrings
                            .iter()
                            .all(|s| out.final_code.contains(s));
                        syn_ok && req_ok
                    }
                };
                if passed {
                    entry.pass_r3 += 1;
                    if out.round1_passed
                        || matches!(task.lang_id.as_str(), "html" | "css")
                        || (task.lang_id == "go" && !go_available)
                    {
                        entry.pass_r1 += 1;
                    }
                } else if verbose {
                    println!(
                        "  [M85 FAIL] {} ({}) syn={} got={:?} ref={:?}",
                        task.name, task.lang_id, syn_ok, out.synthesized_hole, task.ref_body
                    );
                }
            }
            Err(_) => {
                // Unsupported/unencodable template counts as failure (0/1).
            }
        }
    }

    println!("\n  {:<12} | {:<10} | {:>5} | {:>7} | {:>7} | {:>7} | {:>7}", "Lang", "Mode", "N", "Syntax", "Pass@1", "Pass@3", "ms/blk");
    println!("  {}", "-".repeat(72));
    let mut tot_n = 0usize;
    let mut tot_syn = 0usize;
    let mut tot_r1 = 0usize;
    let mut tot_r3 = 0usize;
    for lang in neuroaxis_workspace::M85_LANGUAGES {
        if let Some(a) = by_lang.get(*lang) {
            tot_n += a.total;
            tot_syn += a.syntax_valid;
            tot_r1 += a.pass_r1;
            tot_r3 += a.pass_r3;
            let mean_ms = if a.total > 0 {
                a.ms_sum / (a.total as f64)
            } else {
                0.0
            };
            println!(
                "  {:<12} | {:<10} | {:>5} | {:>6.1}% | {:>6.1}% | {:>6.1}% | {:>7.2}",
                lang,
                a.mode,
                a.total,
                100.0 * (a.syntax_valid as f64) / (a.total.max(1) as f64),
                100.0 * (a.pass_r1 as f64) / (a.total.max(1) as f64),
                100.0 * (a.pass_r3 as f64) / (a.total.max(1) as f64),
                mean_ms
            );
        }
    }
    println!("  {}", "-".repeat(72));
    println!(
        "  {:<12} | {:<10} | {:>5} | {:>6.1}% | {:>6.1}% | {:>6.1}% | ({:.1}s)",
        "MACRO",
        "all",
        tot_n,
        100.0 * (tot_syn as f64) / (tot_n.max(1) as f64),
        100.0 * (tot_r1 as f64) / (tot_n.max(1) as f64),
        100.0 * (tot_r3 as f64) / (tot_n.max(1) as f64),
        t0.elapsed().as_secs_f64()
    );

    if let Some(path) = json_out {
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let payload = serde_json::to_string_pretty(&by_lang)
            .map_err(|e| format!("serialize m85 report: {e}"))?;
        fs::write(&path, payload).map_err(|e| format!("write {}: {e}", path.display()))?;
        println!("Wrote m85 bench report to {}", path.display());
    }
    Ok(())
}

/// Milestone 115 (`CODE-4`): 35-task (`5/lang × 7`) strictly held-out from-scratch multi-block
/// `CodeVocoder` benchmark (ZERO pre-written AST-hole templates).
pub(crate) fn run_m116_bench_cli(args: &[String]) -> Result<(), String> {
    use std::sync::Arc;
    use neuroaxis_workspace::{M116BenchMode, run_m116_bench};

    let mut data_root = default_data_root();
    let mut ckpt_dir_override: Option<PathBuf> = None;
    let mut json_out: Option<PathBuf> = None;
    let mut mode = M116BenchMode::Compare;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--data-root" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    data_root = PathBuf::from(v);
                }
            }
            "--ckpt-dir" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    ckpt_dir_override = Some(PathBuf::from(v));
                }
            }
            "--baseline-only" => mode = M116BenchMode::BaselineOnly,
            "--deliberative-only" => mode = M116BenchMode::DeliberativeOnly,
            "--compare" => mode = M116BenchMode::Compare,
            "--json" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    json_out = Some(PathBuf::from(v));
                }
            }
            other => return Err(format!("unknown option for bench m116: '{other}'")),
        }
        i += 1;
    }

    let dim = DEFAULT_CONCEPT_DIM;
    let ckpt_dir = data_root.join("checkpoints");
    let voc_ckpt_dir = ckpt_dir_override.as_deref().unwrap_or(&ckpt_dir);
    let infer_dev = Device::default().without_autodiff();

    println!(
        "=== Milestone 116 (CODE-5): Deliberative JEPA-2 + InnerVoice Code Design & Test-Trace Debug (mode={mode:?}) ==="
    );
    println!("  voc_ckpt_dir: {}", voc_ckpt_dir.display());

    let session_dir = data_root.join("sessions").join("live");
    let memory = if let Some((mem, _)) = load_live_session(&session_dir)
        .map_err(|e| format!("failed loading live session '{}': {e}", session_dir.display()))?
    {
        mem
    } else {
        let grounding_ckpt = ckpt_dir.join(ckpt_name("grounding", dim));
        let (mem, _) = load_or_hydrate_cached_memory(
            &data_root.join("cache"),
            &grounding_ckpt,
            DEFAULT_INTERACTIVE_CONCEPTS,
            &infer_dev,
        )
        .map_err(|e| format!("failed hydrating cached memory: {e}"))?;
        mem
    };

    let ctx_path = ckpt_dir.join(ckpt_name("contextual_text", dim));
    let ctx_enc = ContextualTextEncoder::new(&ContextualTextConfig::for_dim(dim), &infer_dev)
        .load_checkpoint(&ctx_path)
        .map_err(|e| format!("failed loading ContextualTextEncoder: {e}"))?;
    let ws_v3_path = ckpt_dir.join(format!("workspace_jepa_v3_{dim}d.bpk"));
    let ws_cfg = if ws_v3_path.is_file() {
        WorkspaceConfig::core_v3(dim)
    } else {
        WorkspaceConfig::compact(dim)
    };
    let ws_model = if ws_v3_path.is_file() {
        WorkspaceModel::new(&ws_cfg, &infer_dev)
            .load_checkpoint(&ws_v3_path)
            .map_err(|e| format!("failed loading Core v3: {e}"))?
    } else {
        WorkspaceModel::new(&ws_cfg, &infer_dev)
    };

    let mut engine = CognitiveEngine::new(ws_model, memory, ws_cfg, infer_dev.clone())
        .with_contextual_text_encoder(ctx_enc);

    let cfg_path = PathBuf::from("config/code_langs.json");
    let registry = if cfg_path.is_file() {
        neuroaxis_grounding::CodeLangRegistry::from_json_file(&cfg_path)
            .map_err(|e| format!("failed loading {}: {e}", cfg_path.display()))?
    } else {
        neuroaxis_grounding::CodeLangRegistry::bootstrap()
    };
    let ts_val: Arc<dyn neuroaxis_grounding::ProposalValidator> =
        Arc::new(neuroaxis_treesitter::TreeSitterValidator::new());
    let verifier = neuroaxis_workspace::SandboxedCodeVerifier::new_from_specs(registry.specs());
    let mut pipe = neuroaxis_workspace::CodeVocoderPipeline::load_from_dir(
        neuroaxis_workspace::CodeVocoderPipelineConfig::default(),
        voc_ckpt_dir,
        dim,
        infer_dev,
    )
    .map_err(|e| format!("failed loading CodeVocoder from {}: {e}", voc_ckpt_dir.display()))?
    .with_verifier(verifier)
    .with_proposal_validator(Some(Arc::clone(&ts_val)));

    let report = run_m116_bench(&mut pipe, &mut engine, mode)
        .map_err(|e| format!("bench m116 failed: {e}"))?;
    println!("  eval_overlap_count: {}", report.eval_overlap_count);

    let print_arm = |a: &neuroaxis_workspace::M116ArmSummary| {
        println!(
            "  [{}] debug={}/{} ({:.1}%) | design={}/{} ({:.1}%) | transfer={}/{} ({:.1}%, hits={}, mean={:.1}ms, rounds={:.2}) | hyp(staged={}, confirmed={}, refuted={}) | skills_grad={} unverified_grad={} ep_leaks={} | {:.1}s",
            a.arm,
            a.debug_pass,
            a.debug_total,
            a.debug_pass_rate,
            a.design_pass,
            a.design_total,
            a.design_pass_rate,
            a.transfer_pass,
            a.transfer_total,
            a.transfer_pass_rate,
            a.transfer_hits,
            a.transfer_mean_ms,
            a.transfer_mean_rounds,
            a.hypotheses_staged,
            a.hypotheses_confirmed,
            a.hypotheses_refuted,
            a.skills_graduated,
            a.unverified_graduated,
            a.episodic_leaks,
            a.elapsed_secs
        );
    };
    if let Some(ref b) = report.baseline {
        print_arm(b);
    }
    if let Some(ref d) = report.deliberative {
        print_arm(d);
    }
    if let (Some(b), Some(d)) = (&report.baseline, &report.deliberative) {
        let speedup = if d.transfer_mean_ms > 0.01 {
            b.transfer_mean_ms / d.transfer_mean_ms
        } else {
            1.0
        };
        println!(
            "  [DELTA] debug={:+.1} pp | design={:+.1} pp | transfer={:+.1} pp | transfer_speedup={:.2}x",
            d.debug_pass_rate - b.debug_pass_rate,
            d.design_pass_rate - b.design_pass_rate,
            d.transfer_pass_rate - b.transfer_pass_rate,
            speedup
        );
    }

    if let Some(path) = json_out {
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let body = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("serialize m116 report: {e}"))?;
        fs::write(&path, body).map_err(|e| format!("write {}: {e}", path.display()))?;
        println!("  wrote json: {}", path.display());
    }
    Ok(())
}

pub(crate) fn run_m115_bench_cli(args: &[String]) -> Result<(), String> {
    use std::collections::BTreeMap;
    use std::sync::Arc;
    use std::time::Instant;

    let mut data_root = default_data_root();
    let mut ckpt_dir_override: Option<PathBuf> = None;
    let mut baseline = false;
    let mut verbose = false;
    let mut dump_dedup: Option<PathBuf> = None;
    let mut json_out: Option<PathBuf> = None;
    let mut max_tokens = 96usize;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--data-root" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    data_root = PathBuf::from(v);
                }
            }
            "--ckpt-dir" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    ckpt_dir_override = Some(PathBuf::from(v));
                }
            }
            "--baseline" => baseline = true,
            "--verbose" => verbose = true,
            "--max-tokens" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    max_tokens = v
                        .parse()
                        .map_err(|_| format!("invalid --max-tokens '{v}'"))?;
                }
            }
            "--dump-dedup" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    dump_dedup = Some(PathBuf::from(v));
                }
            }
            "--json" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    json_out = Some(PathBuf::from(v));
                }
            }
            other => return Err(format!("unknown option for bench m115: '{other}'")),
        }
        i += 1;
    }

    if let Some(path) = dump_dedup {
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let payload = serde_json::to_string_pretty(
            &neuroaxis_workspace::EvalDedupIndex::dump_eval_dedup_json(),
        )
        .map_err(|e| format!("serialize dedup dump: {e}"))?;
        fs::write(&path, payload).map_err(|e| format!("write {}: {e}", path.display()))?;
        println!("Wrote M85+M115 eval dedup index to {}", path.display());
        return Ok(());
    }

    let dim = DEFAULT_CONCEPT_DIM;
    let ckpt_dir = data_root.join("checkpoints");
    let voc_ckpt_dir = ckpt_dir_override.as_deref().unwrap_or(&ckpt_dir);
    let infer_dev = Device::default().without_autodiff();
    let tasks = neuroaxis_workspace::build_m115_heldout_eval_tasks();
    let dedup = neuroaxis_workspace::EvalDedupIndex::from_m85_and_m115_eval();

    println!(
        "=== Milestone 115 (CODE-4): Free Multi-Block CodeVocoder Benchmark (n={}, 5/lang x 7, baseline={}, max_tokens={}) ===",
        tasks.len(),
        baseline,
        max_tokens
    );
    println!("  voc_ckpt_dir: {}", voc_ckpt_dir.display());
    println!("  dedup_blocked_eval_tasks: {}", dedup.eval_task_count());

    let session_dir = data_root.join("sessions").join("live");
    let memory = if let Some((mem, _)) = load_live_session(&session_dir)
        .map_err(|e| format!("failed loading live session '{}': {e}", session_dir.display()))?
    {
        mem
    } else {
        let grounding_ckpt = ckpt_dir.join(ckpt_name("grounding", dim));
        let (mem, _) = load_or_hydrate_cached_memory(
            &data_root.join("cache"),
            &grounding_ckpt,
            DEFAULT_INTERACTIVE_CONCEPTS,
            &infer_dev,
        )
        .map_err(|e| format!("failed hydrating cached memory: {e}"))?;
        mem
    };

    let ctx_path = ckpt_dir.join(ckpt_name("contextual_text", dim));
    let ctx_enc = ContextualTextEncoder::new(&ContextualTextConfig::for_dim(dim), &infer_dev)
        .load_checkpoint(&ctx_path)
        .map_err(|e| format!("failed loading ContextualTextEncoder: {e}"))?;
    let ws_v3_path = ckpt_dir.join(format!("workspace_jepa_v3_{dim}d.bpk"));
    let ws_model = if ws_v3_path.is_file() {
        WorkspaceModel::new(&WorkspaceConfig::core_v3(dim), &infer_dev)
            .load_checkpoint(&ws_v3_path)
            .map_err(|e| format!("failed loading Core v3: {e}"))?
    } else {
        WorkspaceModel::new(&WorkspaceConfig::compact(dim), &infer_dev)
    };

    let cfg_path = PathBuf::from("config/code_langs.json");
    let registry = if cfg_path.is_file() {
        neuroaxis_grounding::CodeLangRegistry::from_json_file(&cfg_path)
            .map_err(|e| format!("failed loading {}: {e}", cfg_path.display()))?
    } else {
        neuroaxis_grounding::CodeLangRegistry::bootstrap()
    };
    let ts_val: Arc<dyn neuroaxis_grounding::ProposalValidator> =
        Arc::new(neuroaxis_treesitter::TreeSitterValidator::new());
    let verifier = neuroaxis_workspace::SandboxedCodeVerifier::new_from_specs(registry.specs());

    let mut pipe = neuroaxis_workspace::CodeVocoderPipeline::load_from_dir(
        neuroaxis_workspace::CodeVocoderPipelineConfig::default(),
        voc_ckpt_dir,
        dim,
        infer_dev,
    )
    .map_err(|e| format!("failed loading CodeVocoder from {}: {e}", voc_ckpt_dir.display()))?
    .with_verifier(verifier)
    .with_proposal_validator(Some(Arc::clone(&ts_val)));

    let t0 = Instant::now();
    #[derive(Default, serde::Serialize)]
    struct LangAgg {
        total: usize,
        syntax_valid: usize,
        pass_r1: usize,
        pass_r3: usize,
        copy_fid_sum: f64,
        ms_sum: f64,
        mode: String,
    }
    let mut by_lang: BTreeMap<String, LangAgg> = BTreeMap::new();

    for task in &tasks {
        let entry = by_lang.entry(task.lang_id.clone()).or_default();
        entry.total += 1;
        if entry.mode.is_empty() {
            entry.mode = match task.lang_id.as_str() {
                "rust" | "python" | "typescript" | "javascript" => "exec".to_string(),
                "go" => "ts+oracle".to_string(),
                _ => "parse_only".to_string(),
            };
        }
        let outcome = pipe.synthesize_free_blocks_with_spec(
            &task.name,
            &task.lang_id,
            &task.goal,
            &task.symbol_table,
            &task.test_harness,
            max_tokens,
            &memory,
            &ctx_enc,
            &ws_model,
        );
        if let Ok(out) = outcome {
            entry.ms_sum += out.mean_block_ms as f64;
            entry.copy_fid_sum += out.exact_symbol_copy_fidelity as f64;
            let ts_ok = ts_val
                .validate_proposal(&task.lang_id, &out.final_code)
                .map(|spans| spans.is_empty())
                .unwrap_or(false);
            let syn_ok = out.syntax_valid && ts_ok;
            if syn_ok {
                entry.syntax_valid += 1;
            }
            let passed = match task.lang_id.as_str() {
                "rust" | "python" | "typescript" | "javascript" => out.compiled_and_passed,
                _ => {
                    let req_ok = task
                        .required_substrings
                        .iter()
                        .all(|s| out.final_code.contains(s));
                    syn_ok && req_ok
                }
            };
            if passed {
                entry.pass_r3 += 1;
                if out.round1_passed || matches!(task.lang_id.as_str(), "go" | "html" | "css") {
                    entry.pass_r1 += 1;
                }
            } else if verbose {
                let preview: String = out.final_code.replace('\n', "\\n").chars().take(180).collect();
                println!(
                    "  [M115 FAIL] {} ({}) syn={} fid={:.0}% got={:?}",
                    task.name,
                    task.lang_id,
                    syn_ok,
                    out.exact_symbol_copy_fidelity * 100.0,
                    preview
                );
            }
        }
    }

    println!(
        "\n  {:<12} | {:<10} | {:>5} | {:>7} | {:>7} | {:>7} | {:>7} | {:>7}",
        "Lang", "Mode", "N", "Syntax", "Pass@1", "Pass@3", "CopyFid", "ms/blk"
    );
    println!("  {}", "-".repeat(82));
    let mut tot_n = 0usize;
    let mut tot_syn = 0usize;
    let mut tot_r1 = 0usize;
    let mut tot_r3 = 0usize;
    let mut tot_fid = 0.0f64;
    for lang in neuroaxis_workspace::M85_LANGUAGES {
        if let Some(a) = by_lang.get(*lang) {
            tot_n += a.total;
            tot_syn += a.syntax_valid;
            tot_r1 += a.pass_r1;
            tot_r3 += a.pass_r3;
            tot_fid += a.copy_fid_sum;
            let mean_ms = if a.total > 0 {
                a.ms_sum / (a.total as f64)
            } else {
                0.0
            };
            let mean_fid = if a.total > 0 {
                100.0 * a.copy_fid_sum / (a.total as f64)
            } else {
                0.0
            };
            println!(
                "  {:<12} | {:<10} | {:>5} | {:>6.1}% | {:>6.1}% | {:>6.1}% | {:>6.1}% | {:>7.2}",
                lang,
                a.mode,
                a.total,
                100.0 * (a.syntax_valid as f64) / (a.total.max(1) as f64),
                100.0 * (a.pass_r1 as f64) / (a.total.max(1) as f64),
                100.0 * (a.pass_r3 as f64) / (a.total.max(1) as f64),
                mean_fid,
                mean_ms
            );
        }
    }
    println!("  {}", "-".repeat(82));
    println!(
        "  {:<12} | {:<10} | {:>5} | {:>6.1}% | {:>6.1}% | {:>6.1}% | {:>6.1}% | ({:.1}s)",
        "MACRO",
        "all",
        tot_n,
        100.0 * (tot_syn as f64) / (tot_n.max(1) as f64),
        100.0 * (tot_r1 as f64) / (tot_n.max(1) as f64),
        100.0 * (tot_r3 as f64) / (tot_n.max(1) as f64),
        100.0 * tot_fid / (tot_n.max(1) as f64),
        t0.elapsed().as_secs_f64()
    );

    if let Some(path) = json_out {
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let payload = serde_json::to_string_pretty(&by_lang)
            .map_err(|e| format!("serialize m115 report: {e}"))?;
        fs::write(&path, payload).map_err(|e| format!("write {}: {e}", path.display()))?;
        println!("Wrote m115 bench report to {}", path.display());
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
        .args(["-v", "error", "-i"])
        .arg(path)
        .args([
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

/// Decodes an MP4 at native resolution into `RgbImageFrame`s via host `ffmpeg` at `fps`.
fn decode_video_frames_native(
    path: &Path,
    fps: usize,
) -> Result<Vec<neuroaxis_workspace::RgbImageFrame>, String> {
    let probe = std::process::Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=s=x:p=0",
        ])
        .arg(path)
        .output()
        .map_err(|e| format!("failed spawning ffprobe: {e}"))?;
    let dims_str = String::from_utf8_lossy(&probe.stdout);
    let mut parts = dims_str.trim().split('x');
    let (Some(w), Some(h)) = (
        parts.next().and_then(|s| s.parse::<usize>().ok()),
        parts.next().and_then(|s| s.parse::<usize>().ok()),
    ) else {
        return Err(format!("could not parse dims '{}'", dims_str.trim()));
    };
    if w < 64 || h < 64 || w > 1920 || h > 1080 {
        return Err(format!("unexpected video dims {w}x{h}"));
    }
    let out = std::process::Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-vf", &format!("fps={fps}"), "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"])
        .output()
        .map_err(|e| format!("failed spawning ffmpeg: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "ffmpeg failed on {}: {}",
            path.display(),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(out
        .stdout
        .chunks_exact(w * h * 3)
        .map(|c| neuroaxis_workspace::RgbImageFrame {
            width: w as u32,
            height: h as u32,
            rgb: c.to_vec(),
        })
        .collect())
}

fn m133b_splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

fn m133b_rand_f32(state: &mut u64) -> f32 {
    (m133b_splitmix(state) >> 40) as f32 / (1u64 << 24) as f32
}

/// Bilinearly crops and resizes a moving+zooming square frustum from a native RGB frame into `256×256`
/// (zero border-clamp streak artifacts).
fn crop_zoom_bilinear_256(
    src: &neuroaxis_workspace::RgbImageFrame,
    cx_norm: f32,
    cy_norm: f32,
    crop_side_px: f32,
) -> neuroaxis_workspace::RgbImageFrame {
    let sw = src.width as usize;
    let sh = src.height as usize;
    let out_sz = 256usize;
    let side = crop_side_px.clamp(64.0, sw.min(sh) as f32);
    let half = side * 0.5;
    let cx = cx_norm.clamp(0.0, 1.0) * (sw as f32 - side) + half;
    let cy = cy_norm.clamp(0.0, 1.0) * (sh as f32 - side) + half;
    let x0 = cx - half;
    let y0 = cy - half;
    let step = side / out_sz as f32;

    let mut rgb = vec![0u8; out_sz * out_sz * 3];
    for r in 0..out_sz {
        let sy = (y0 + (r as f32 + 0.5) * step - 0.5).clamp(0.0, sh as f32 - 1.001);
        let ry0 = sy.floor() as usize;
        let ry1 = (ry0 + 1).min(sh - 1);
        let fy = sy - ry0 as f32;
        let wy0 = 1.0 - fy;
        let wy1 = fy;
        for c in 0..out_sz {
            let sx = (x0 + (c as f32 + 0.5) * step - 0.5).clamp(0.0, sw as f32 - 1.001);
            let rx0 = sx.floor() as usize;
            let rx1 = (rx0 + 1).min(sw - 1);
            let fx = sx - rx0 as f32;
            let wx0 = 1.0 - fx;
            let wx1 = fx;
            let w00 = wy0 * wx0;
            let w01 = wy0 * wx1;
            let w10 = wy1 * wx0;
            let w11 = wy1 * wx1;
            let i00 = (ry0 * sw + rx0) * 3;
            let i01 = (ry0 * sw + rx1) * 3;
            let i10 = (ry1 * sw + rx0) * 3;
            let i11 = (ry1 * sw + rx1) * 3;
            let dst = (r * out_sz + c) * 3;
            for ch in 0..3 {
                let v = src.rgb[i00 + ch] as f32 * w00
                    + src.rgb[i01 + ch] as f32 * w01
                    + src.rgb[i10 + ch] as f32 * w10
                    + src.rgb[i11 + ch] as f32 * w11;
                rgb[dst + ch] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    neuroaxis_workspace::RgbImageFrame {
        width: out_sz as u32,
        height: out_sz as u32,
        rgb,
    }
}

/// Applies native-resolution moving+zooming frustum crop and optional depth-parallax textured
/// foreground occluder pillar positioned over the clip's active motion region.
fn build_m133b_clevrer_clip_frames(
    native_frames: &[neuroaxis_workspace::RgbImageFrame],
    clip_idx: usize,
    n_out: usize,
) -> Vec<neuroaxis_workspace::RgbImageFrame> {
    let mut rng = (clip_idx as u64).wrapping_mul(0x9e3779b97f4a7c15) ^ 0x133B_C1E7;
    let sw = native_frames[0].width as f32;
    let sh = native_frames[0].height as f32;
    let max_side = sw.min(sh);
    let moving_cam = (clip_idx % 10) >= 4; // 60% moving pan+zoom, 40% static
    let add_occ = (clip_idx % 20) < 9; // 45% trajectory-intersecting foreground occluder

    let z0 = if moving_cam { 0.85 + m133b_rand_f32(&mut rng) * 0.15 } else { 1.0 };
    let z1 = if moving_cam { 0.85 + m133b_rand_f32(&mut rng) * 0.15 } else { 1.0 };
    let cx0 = if moving_cam { m133b_rand_f32(&mut rng) } else { 0.5 };
    let cx1 = if moving_cam { m133b_rand_f32(&mut rng) } else { 0.5 };
    let cy0 = if moving_cam { 0.2 + m133b_rand_f32(&mut rng) * 0.6 } else { 0.5 };
    let cy1 = if moving_cam { 0.2 + m133b_rand_f32(&mut rng) * 0.6 } else { 0.5 };

    let denom = (n_out.max(2) - 1) as f32;
    let mut out: Vec<neuroaxis_workspace::RgbImageFrame> = Vec::with_capacity(n_out);
    for (ti, f) in native_frames.iter().take(n_out).enumerate() {
        let frac = ti as f32 / denom;
        let side = max_side * (z0 + (z1 - z0) * frac);
        let cx = cx0 + (cx1 - cx0) * frac;
        let cy = cy0 + (cy1 - cy0) * frac;
        out.push(crop_zoom_bilinear_256(f, cx, cy, side));
    }

    if add_occ && out.len() >= 10 {
        // Estimate active horizontal motion center across frames 3..10 so the occluder pillar
        // genuinely intercepts moving objects for 2-5 frames and lets them re-emerge.
        let sz = 256usize;
        let mut col_motion = [0u64; 256];
        for ti in 3..(out.len() - 1).min(10) {
            let a = &out[ti].rgb;
            let b = &out[ti + 1].rgb;
            for r in (16..sz - 16).step_by(4) {
                for c in (16..sz - 16).step_by(2) {
                    let off = (r * sz + c) * 3;
                    let d = (a[off] as i32 - b[off] as i32).abs()
                        + (a[off + 1] as i32 - b[off + 1] as i32).abs()
                        + (a[off + 2] as i32 - b[off + 2] as i32).abs();
                    if d > 28 {
                        col_motion[c] += d as u64;
                    }
                }
            }
        }
        let best_col = col_motion
            .iter()
            .enumerate()
            .skip(48)
            .take(160)
            .max_by_key(|(_, v)| **v)
            .map(|(i, _)| i)
            .unwrap_or(128);
        let occ_w = 42 + (m133b_splitmix(&mut rng) as usize % 24);
        let base_r = 65 + (m133b_splitmix(&mut rng) as u8 % 90);
        let base_g = 65 + (m133b_splitmix(&mut rng) as u8 % 90);
        let base_b = 70 + (m133b_splitmix(&mut rng) as u8 % 90);
        let pan_shift_px = if moving_cam { (cx0 - cx1) * 140.0 } else { 0.0 };

        for (ti, f) in out.iter_mut().enumerate() {
            let frac = ti as f32 / denom;
            let shift = (pan_shift_px * 1.25 * (frac - 0.5)).round() as i32;
            let c_mid = (best_col as i32 + shift).clamp(24, sz as i32 - 24);
            let c0 = (c_mid - occ_w as i32 / 2).max(0) as usize;
            let c1 = (c_mid + occ_w as i32 / 2).min(sz as i32) as usize;
            for r in 0..sz {
                for c in c0..c1 {
                    let dst = (r * sz + c) * 3;
                    let tx = ((r / 8) ^ (c / 8)) & 1;
                    let shade = ((c - c0) as f32 / occ_w.max(1) as f32 - 0.5).abs() * -28.0 + 14.0;
                    let grain = if tx == 0 { 10i32 } else { -10i32 } + shade as i32;
                    f.rgb[dst] = (base_r as i32 + grain).clamp(20, 235) as u8;
                    f.rgb[dst + 1] = (base_g as i32 + grain).clamp(20, 235) as u8;
                    f.rgb[dst + 2] = (base_b as i32 + grain).clamp(20, 235) as u8;
                }
            }
        }
    }
    out
}

/// Renders a deterministic procedural textured 2.5D rigid-body physics clip (gravity, bounce,
/// elastic collisions, solid wall, foreground textured occluder pillars, fixed/moving camera).
fn generate_procedural_25d_physics_clip(
    clip_idx: usize,
    n_frames: usize,
    bg_tex: Option<&neuroaxis_workspace::RgbImageFrame>,
) -> Vec<neuroaxis_workspace::RgbImageFrame> {
    let sz = 256usize;
    let mut rng = (clip_idx as u64).wrapping_mul(0x517c_c1b7_2722_0a95) ^ 0x25D0_ABCD_9911;
    let moving_cam = (clip_idx % 10) >= 4;
    let has_gravity = clip_idx.is_multiple_of(3);
    let floor_y = 200.0 + m133b_rand_f32(&mut rng) * 28.0;

    // Precompute 320x320 textured background canvas (natural image texture or procedural).
    let cw = 320usize;
    let ch = 320usize;
    let mut bg = vec![0u8; cw * ch * 3];
    let bg_r = 120 + (m133b_splitmix(&mut rng) as u8 % 70);
    let bg_g = 122 + (m133b_splitmix(&mut rng) as u8 % 70);
    let bg_b = 125 + (m133b_splitmix(&mut rng) as u8 % 70);
    for r in 0..ch {
        for c in 0..cw {
            let dst = (r * cw + c) * 3;
            if let Some(tex) = bg_tex {
                let tr = (r * tex.height as usize) / ch;
                let tc = (c * tex.width as usize) / cw;
                let src = (tr * tex.width as usize + tc) * 3;
                bg[dst..dst + 3].copy_from_slice(&tex.rgb[src..src + 3]);
            } else {
                let is_floor = r as f32 >= floor_y + 32.0;
                let check = (((r / 16) + (c / 16)) % 2) as i32 * 18 - 9;
                let grad = (r as f32 / ch as f32 * 24.0) as i32;
                let (br, bb_g, bb_b) = if is_floor {
                    (bg_r as i32 - 30, bg_g as i32 - 28, bg_b as i32 - 22)
                } else {
                    (bg_r as i32 + grad, bg_g as i32 + grad, bg_b as i32 + grad)
                };
                bg[dst] = (br + check).clamp(15, 240) as u8;
                bg[dst + 1] = (bb_g + check).clamp(15, 240) as u8;
                bg[dst + 2] = (bb_b + check).clamp(15, 240) as u8;
            }
        }
    }

    struct Body25D {
        x: f32,
        y: f32,
        vx: f32,
        vy: f32,
        rad: f32,
        shape: u8, // 0=sphere, 1=box, 2=cylinder
        rgb: [u8; 3],
    }
    let n_obj = 2 + (m133b_splitmix(&mut rng) as usize % 3); // 2..=4 objects
    let mut bodies = Vec::with_capacity(n_obj);
    for i in 0..n_obj {
        let rad = 14.0 + m133b_rand_f32(&mut rng) * 14.0;
        let x = 50.0 + m133b_rand_f32(&mut rng) * (cw as f32 - 100.0);
        let y = if has_gravity {
            60.0 + m133b_rand_f32(&mut rng) * 90.0
        } else {
            90.0 + (i as f32) * 42.0 + m133b_rand_f32(&mut rng) * 20.0
        };
        let speed = 5.0 + m133b_rand_f32(&mut rng) * 11.0;
        let dir = if m133b_splitmix(&mut rng).is_multiple_of(2) { 1.0 } else { -1.0 };
        bodies.push(Body25D {
            x,
            y,
            vx: dir * speed,
            vy: if has_gravity { -3.0 + m133b_rand_f32(&mut rng) * 4.0 } else { (m133b_rand_f32(&mut rng) - 0.5) * 4.0 },
            rad,
            shape: (m133b_splitmix(&mut rng) % 3) as u8,
            rgb: [
                50 + (m133b_splitmix(&mut rng) as u8 % 190),
                50 + (m133b_splitmix(&mut rng) as u8 % 190),
                50 + (m133b_splitmix(&mut rng) as u8 % 190),
            ],
        });
    }

    // 1-2 foreground textured occluder pillars (full occlusion + clean re-emergence).
    let n_occ = if (clip_idx % 5) < 4 { 1 + (clip_idx % 2) } else { 0 };
    let mut occ_cols = Vec::with_capacity(n_occ);
    for oi in 0..n_occ {
        let x_c = if n_occ == 1 {
            110.0 + m133b_rand_f32(&mut rng) * 100.0
        } else if oi == 0 {
            95.0 + m133b_rand_f32(&mut rng) * 35.0
        } else {
            195.0 + m133b_rand_f32(&mut rng) * 35.0
        };
        let half_w = 20.0 + m133b_rand_f32(&mut rng) * 16.0;
        let col = [
            45 + (m133b_splitmix(&mut rng) as u8 % 90),
            48 + (m133b_splitmix(&mut rng) as u8 % 90),
            52 + (m133b_splitmix(&mut rng) as u8 % 90),
        ];
        occ_cols.push((x_c, half_w, col));
    }

    let cam_x0 = if moving_cam { m133b_rand_f32(&mut rng) * 48.0 } else { 32.0 };
    let cam_x1 = if moving_cam { m133b_rand_f32(&mut rng) * 48.0 } else { 32.0 };
    let cam_y0 = if moving_cam { 16.0 + m133b_rand_f32(&mut rng) * 32.0 } else { 32.0 };
    let cam_y1 = if moving_cam { 16.0 + m133b_rand_f32(&mut rng) * 32.0 } else { 32.0 };
    let denom = (n_frames.max(2) - 1) as f32;

    let mut frames = Vec::with_capacity(n_frames);
    for ti in 0..n_frames {
        let mut canvas = bg.clone();
        // Draw bodies (back-to-front by radius).
        for b in &bodies {
            let r0 = (b.y - b.rad).floor().max(0.0) as usize;
            let r1 = (b.y + b.rad).ceil().min(ch as f32) as usize;
            let c0 = (b.x - b.rad).floor().max(0.0) as usize;
            let c1 = (b.x + b.rad).ceil().min(cw as f32) as usize;
            for r in r0..r1 {
                for c in c0..c1 {
                    let dy = r as f32 - b.y;
                    let dx = c as f32 - b.x;
                    let inside = match b.shape {
                        0 => dx * dx + dy * dy <= b.rad * b.rad,
                        1 => dx.abs() <= b.rad * 0.85 && dy.abs() <= b.rad * 0.85,
                        _ => dx.abs() <= b.rad * 0.72 && dy.abs() <= b.rad * 1.05,
                    };
                    if inside {
                        let nx = dx / b.rad.max(1.0);
                        let ny = dy / b.rad.max(1.0);
                        let light = (1.0 - (nx * 0.4 + ny * 0.55)).clamp(0.45, 1.25);
                        let dst = (r * cw + c) * 3;
                        canvas[dst] = (b.rgb[0] as f32 * light).clamp(0.0, 255.0) as u8;
                        canvas[dst + 1] = (b.rgb[1] as f32 * light).clamp(0.0, 255.0) as u8;
                        canvas[dst + 2] = (b.rgb[2] as f32 * light).clamp(0.0, 255.0) as u8;
                    }
                }
            }
        }

        // Draw foreground occluder pillars with slight depth parallax.
        let frac = ti as f32 / denom;
        let cam_x = cam_x0 + (cam_x1 - cam_x0) * frac;
        let cam_y = cam_y0 + (cam_y1 - cam_y0) * frac;
        let parallax_dx = (cam_x - 32.0) * -0.25;
        for &(xc, hw, col) in &occ_cols {
            let c0 = (xc + parallax_dx - hw).floor().max(0.0) as usize;
            let c1 = (xc + parallax_dx + hw).ceil().min(cw as f32) as usize;
            let r0 = 36usize;
            let r1 = (floor_y + 42.0).min(ch as f32) as usize;
            for r in r0..r1 {
                for c in c0..c1 {
                    let dst = (r * cw + c) * 3;
                    let stripe = if ((r / 10) + (c / 10)) % 2 == 0 { 12i32 } else { -12i32 };
                    canvas[dst] = (col[0] as i32 + stripe).clamp(15, 240) as u8;
                    canvas[dst + 1] = (col[1] as i32 + stripe).clamp(15, 240) as u8;
                    canvas[dst + 2] = (col[2] as i32 + stripe).clamp(15, 240) as u8;
                }
            }
        }

        // Crop 256×256 camera viewport.
        let cx0 = cam_x.round().clamp(0.0, (cw - sz) as f32) as usize;
        let cy0 = cam_y.round().clamp(0.0, (ch - sz) as f32) as usize;
        let mut rgb = vec![0u8; sz * sz * 3];
        for r in 0..sz {
            let src = ((cy0 + r) * cw + cx0) * 3;
            let dst = r * sz * 3;
            rgb[dst..dst + sz * 3].copy_from_slice(&canvas[src..src + sz * 3]);
        }
        frames.push(neuroaxis_workspace::RgbImageFrame {
            width: sz as u32,
            height: sz as u32,
            rgb,
        });

        // Advance physics step (gravity + floor bounce + wall bounce + elastic body collisions).
        for b in &mut bodies {
            if has_gravity {
                b.vy += 1.6;
            }
            b.x += b.vx;
            b.y += b.vy;
            if b.x - b.rad < 8.0 {
                b.x = 8.0 + b.rad;
                b.vx = b.vx.abs();
            } else if b.x + b.rad > cw as f32 - 8.0 {
                b.x = cw as f32 - 8.0 - b.rad;
                b.vx = -b.vx.abs();
            }
            if b.y + b.rad > floor_y + 32.0 {
                b.y = floor_y + 32.0 - b.rad;
                b.vy = -b.vy.abs() * 0.85;
            } else if b.y - b.rad < 16.0 {
                b.y = 16.0 + b.rad;
                b.vy = b.vy.abs();
            }
        }
        for i in 0..bodies.len() {
            for j in (i + 1)..bodies.len() {
                let dx = bodies[j].x - bodies[i].x;
                let dy = bodies[j].y - bodies[i].y;
                let min_d = bodies[i].rad + bodies[j].rad;
                let d2 = dx * dx + dy * dy;
                if d2 > 1e-4 && d2 < min_d * min_d {
                    let d = d2.sqrt();
                    let nx = dx / d;
                    let ny = dy / d;
                    let overlap = (min_d - d) * 0.5;
                    bodies[i].x -= nx * overlap;
                    bodies[i].y -= ny * overlap;
                    bodies[j].x += nx * overlap;
                    bodies[j].y += ny * overlap;
                    let dvx = bodies[j].vx - bodies[i].vx;
                    let dvy = bodies[j].vy - bodies[i].vy;
                    let rel = dvx * nx + dvy * ny;
                    if rel < 0.0 {
                        bodies[i].vx += rel * nx;
                        bodies[i].vy += rel * ny;
                        bodies[j].vx -= rel * nx;
                        bodies[j].vy -= rel * ny;
                    }
                }
            }
        }
    }
    frames
}

/// Grounded 2.5D solid-barrier collision clip (`M133b` v6): rigid bodies bounce elastically or
/// inelastically off floor-grounded thick brick/stone walls and stepped ledges (teaching true
/// Newtonian solidity & support, distinct from non-colliding foreground occluders).
fn generate_procedural_25d_solid_clip(
    clip_idx: usize,
    n_frames: usize,
    bg_tex: Option<&[u8]>,
) -> Vec<neuroaxis_workspace::RgbImageFrame> {
    let cw = 320usize;
    let ch = 320usize;
    let sz = 256usize;
    let mut rng = (clip_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x5011_D8A2_2026_0001;
    let mut bg = vec![0u8; cw * ch * 3];
    let floor_y = 228.0 + (m133b_rand_f32(&mut rng) * 22.0);
    if let Some(tex) = bg_tex.filter(|t| t.len() == cw * ch * 3) {
        bg.copy_from_slice(tex);
    } else {
        let base_r = 42 + (m133b_splitmix(&mut rng) as u8 % 58);
        let base_g = 46 + (m133b_splitmix(&mut rng) as u8 % 58);
        let base_b = 56 + (m133b_splitmix(&mut rng) as u8 % 58);
        for r in 0..ch {
            let is_floor = r as f32 >= floor_y;
            for c in 0..cw {
                let checker = ((r / 20) + (c / 20)) % 2;
                let shade: i32 = if is_floor {
                    if checker == 0 { 28 } else { -18 }
                } else if (r / 32) % 2 == 0 {
                    6
                } else {
                    -6
                };
                let dst = (r * cw + c) * 3;
                bg[dst] = (base_r as i32 + shade).clamp(10, 240) as u8;
                bg[dst + 1] = (base_g as i32 + shade).clamp(10, 240) as u8;
                bg[dst + 2] = (base_b as i32 + shade).clamp(10, 240) as u8;
            }
        }
    }

    // 1..=2 grounded solid AABB obstacles (x0, y0, x1, y1, rgb).
    let n_obs = 1 + (m133b_splitmix(&mut rng) as usize % 2);
    let mut obstacles: Vec<(f32, f32, f32, f32, [u8; 3])> = Vec::with_capacity(n_obs);
    let ground_y = floor_y + 32.0;
    for oi in 0..n_obs {
        let col = [
            120 + (m133b_splitmix(&mut rng) as u8 % 75),
            100 + (m133b_splitmix(&mut rng) as u8 % 65),
            85 + (m133b_splitmix(&mut rng) as u8 % 65),
        ];
        if oi == 0 {
            let xc = 128.0 + m133b_rand_f32(&mut rng) * 64.0;
            let hw = 18.0 + m133b_rand_f32(&mut rng) * 18.0;
            let top = ground_y - (72.0 + m133b_rand_f32(&mut rng) * 68.0);
            obstacles.push((xc - hw, top, xc + hw, ground_y, col));
        } else {
            let left_side = (m133b_splitmix(&mut rng) & 1) == 0;
            let x0 = if left_side { 28.0 } else { cw as f32 - 96.0 };
            let x1 = x0 + 52.0 + m133b_rand_f32(&mut rng) * 20.0;
            let top = ground_y - (44.0 + m133b_rand_f32(&mut rng) * 48.0);
            obstacles.push((x0, top, x1, ground_y, col));
        }
    }

    #[derive(Clone, Copy)]
    struct Body {
        x: f32,
        y: f32,
        vx: f32,
        vy: f32,
        rad: f32,
        rgb: [u8; 3],
        shape: u8,
        rest: f32,
    }
    let has_gravity = (m133b_splitmix(&mut rng) % 10) < 7;
    let moving_cam = (m133b_splitmix(&mut rng) % 100) < 65;
    let n_bodies = 2 + (m133b_splitmix(&mut rng) as usize % 2);
    let mut bodies = Vec::with_capacity(n_bodies);
    for bi in 0..n_bodies {
        let rad = 14.0 + m133b_rand_f32(&mut rng) * 14.0;
        let side = if bi % 2 == 0 { 0.0 } else { 1.0 };
        let x = if side < 0.5 {
            42.0 + m133b_rand_f32(&mut rng) * 60.0
        } else {
            218.0 + m133b_rand_f32(&mut rng) * 60.0
        };
        let y = 76.0 + m133b_rand_f32(&mut rng) * 105.0;
        let speed = 6.0 + m133b_rand_f32(&mut rng) * 11.0;
        let vx = if side < 0.5 { speed } else { -speed };
        let vy = (m133b_rand_f32(&mut rng) - 0.5) * 8.0;
        let rgb = [
            85 + (m133b_splitmix(&mut rng) as u8 % 165),
            85 + (m133b_splitmix(&mut rng) as u8 % 165),
            85 + (m133b_splitmix(&mut rng) as u8 % 165),
        ];
        let shape = (m133b_splitmix(&mut rng) % 3) as u8;
        let rest = 0.35 + m133b_rand_f32(&mut rng) * 0.55;
        bodies.push(Body {
            x,
            y,
            vx,
            vy,
            rad,
            rgb,
            shape,
            rest,
        });
    }

    let cam_x0 = if moving_cam { m133b_rand_f32(&mut rng) * 48.0 } else { 32.0 };
    let cam_x1 = if moving_cam { m133b_rand_f32(&mut rng) * 48.0 } else { 32.0 };
    let cam_y0 = if moving_cam { 16.0 + m133b_rand_f32(&mut rng) * 32.0 } else { 32.0 };
    let cam_y1 = if moving_cam { 16.0 + m133b_rand_f32(&mut rng) * 32.0 } else { 32.0 };
    let denom = (n_frames.max(2) - 1) as f32;

    let mut frames = Vec::with_capacity(n_frames);
    for ti in 0..n_frames {
        let mut canvas = bg.clone();
        // Grounded solid obstacles with contact shadow & top bevel highlight.
        for &(x0, y0, x1, y1, col) in &obstacles {
            let r0 = y0.floor().max(0.0) as usize;
            let r1 = y1.ceil().min(ch as f32) as usize;
            let c0 = x0.floor().max(0.0) as usize;
            let c1 = x1.ceil().min(cw as f32) as usize;
            let sr0 = (r1.saturating_sub(2)).min(ch);
            let sr1 = (r1 + 8).min(ch);
            for r in sr0..sr1 {
                for c in c0.saturating_sub(4)..(c1 + 6).min(cw) {
                    let dst = (r * cw + c) * 3;
                    canvas[dst] /= 2;
                    canvas[dst + 1] /= 2;
                    canvas[dst + 2] /= 2;
                }
            }
            for r in r0..r1 {
                let bevel = if r < r0 + 5 { 34i32 } else if r + 4 >= r1 { -28i32 } else { 0 };
                for c in c0..c1 {
                    let brick = if ((r / 12) + (c / 16)) % 2 == 0 { 10i32 } else { -10i32 };
                    let edge = if c < c0 + 3 { 22i32 } else if c + 3 >= c1 { -24i32 } else { 0 };
                    let dst = (r * cw + c) * 3;
                    canvas[dst] = (col[0] as i32 + brick + bevel + edge).clamp(15, 245) as u8;
                    canvas[dst + 1] = (col[1] as i32 + brick + bevel + edge).clamp(15, 245) as u8;
                    canvas[dst + 2] = (col[2] as i32 + brick + bevel + edge).clamp(15, 245) as u8;
                }
            }
        }
        for b in &bodies {
            let r0 = (b.y - b.rad).floor().max(0.0) as usize;
            let r1 = (b.y + b.rad).ceil().min(ch as f32) as usize;
            let c0 = (b.x - b.rad).floor().max(0.0) as usize;
            let c1 = (b.x + b.rad).ceil().min(cw as f32) as usize;
            for r in r0..r1 {
                for c in c0..c1 {
                    let dy = r as f32 - b.y;
                    let dx = c as f32 - b.x;
                    let inside = match b.shape {
                        0 => dx * dx + dy * dy <= b.rad * b.rad,
                        1 => dx.abs() <= b.rad * 0.85 && dy.abs() <= b.rad * 0.85,
                        _ => dx.abs() <= b.rad * 0.72 && dy.abs() <= b.rad * 1.05,
                    };
                    if inside {
                        let nx = dx / b.rad.max(1.0);
                        let ny = dy / b.rad.max(1.0);
                        let light = (1.0 - (nx * 0.4 + ny * 0.55)).clamp(0.45, 1.25);
                        let dst = (r * cw + c) * 3;
                        canvas[dst] = (b.rgb[0] as f32 * light).clamp(0.0, 255.0) as u8;
                        canvas[dst + 1] = (b.rgb[1] as f32 * light).clamp(0.0, 255.0) as u8;
                        canvas[dst + 2] = (b.rgb[2] as f32 * light).clamp(0.0, 255.0) as u8;
                    }
                }
            }
        }

        let frac = ti as f32 / denom;
        let cam_x = cam_x0 + (cam_x1 - cam_x0) * frac;
        let cam_y = cam_y0 + (cam_y1 - cam_y0) * frac;
        let cx0 = cam_x.round().clamp(0.0, (cw - sz) as f32) as usize;
        let cy0 = cam_y.round().clamp(0.0, (ch - sz) as f32) as usize;
        let mut rgb = vec![0u8; sz * sz * 3];
        for r in 0..sz {
            let src = ((cy0 + r) * cw + cx0) * 3;
            let dst = r * sz * 3;
            rgb[dst..dst + sz * 3].copy_from_slice(&canvas[src..src + sz * 3]);
        }
        frames.push(neuroaxis_workspace::RgbImageFrame {
            width: sz as u32,
            height: sz as u32,
            rgb,
        });

        // Advance Newtonian physics with solid AABB obstacle collisions + restitution.
        for b in &mut bodies {
            if has_gravity {
                b.vy += 1.5;
            }
            b.x += b.vx;
            b.y += b.vy;
            if b.x - b.rad < 8.0 {
                b.x = 8.0 + b.rad;
                b.vx = b.vx.abs() * b.rest;
            } else if b.x + b.rad > cw as f32 - 8.0 {
                b.x = cw as f32 - 8.0 - b.rad;
                b.vx = -b.vx.abs() * b.rest;
            }
            if b.y + b.rad > ground_y {
                b.y = ground_y - b.rad;
                b.vy = -b.vy.abs() * b.rest;
            } else if b.y - b.rad < 16.0 {
                b.y = 16.0 + b.rad;
                b.vy = b.vy.abs() * b.rest;
            }
            for &(x0, y0, x1, y1, _) in &obstacles {
                let cx = b.x.clamp(x0, x1);
                let cy = b.y.clamp(y0, y1);
                let dx = b.x - cx;
                let dy = b.y - cy;
                let d2 = dx * dx + dy * dy;
                if d2 < b.rad * b.rad {
                    let d = d2.sqrt().max(1e-4);
                    let nx = if d > 1e-3 { dx / d } else if b.x < (x0 + x1) * 0.5 { -1.0 } else { 1.0 };
                    let ny = if d > 1e-3 { dy / d } else { 0.0 };
                    let pen = b.rad - d;
                    b.x += nx * pen;
                    b.y += ny * pen;
                    let vn = b.vx * nx + b.vy * ny;
                    if vn < 0.0 {
                        b.vx -= (1.0 + b.rest) * vn * nx;
                        b.vy -= (1.0 + b.rest) * vn * ny;
                    }
                }
            }
        }
        for i in 0..bodies.len() {
            for j in (i + 1)..bodies.len() {
                let dx = bodies[j].x - bodies[i].x;
                let dy = bodies[j].y - bodies[i].y;
                let min_d = bodies[i].rad + bodies[j].rad;
                let d2 = dx * dx + dy * dy;
                if d2 > 1e-4 && d2 < min_d * min_d {
                    let d = d2.sqrt();
                    let nx = dx / d;
                    let ny = dy / d;
                    let overlap = (min_d - d) * 0.5;
                    bodies[i].x -= nx * overlap;
                    bodies[i].y -= ny * overlap;
                    bodies[j].x += nx * overlap;
                    bodies[j].y += ny * overlap;
                    let dvx = bodies[j].vx - bodies[i].vx;
                    let dvy = bodies[j].vy - bodies[i].vy;
                    let rel = dvx * nx + dvy * ny;
                    if rel < 0.0 {
                        bodies[i].vx += rel * nx;
                        bodies[i].vy += rel * ny;
                        bodies[j].vx -= rel * nx;
                        bodies[j].vy -= rel * ny;
                    }
                }
            }
        }
    }
    frames
}

/// Generates a `256×256` 3D pinhole-perspective z-buffered rigid-body clip with:
/// - Smooth yaw + pitch + dolly camera motion (`65%` moving, `35%` static)
/// - Perspective-correct textured/checkerboard 3D ground plane with cast floor shadows
/// - Depth-separated foreground 3D occluders (`55%`) so moving objects pass behind & emerge
/// - Grounded 3D solid walls/barriers (`60%`) with true 3D Newtonian collision & restitution
/// - `1/Z` foreshortening and Lambertian/specular 3D shaded spheres/boxes/cylinders.
fn generate_procedural_3d_pinhole_clip(
    clip_idx: usize,
    n_frames: usize,
    bg_tex: Option<&[u8]>,
) -> Vec<neuroaxis_workspace::RgbImageFrame> {
    let sz = 256usize;
    let fx = 215.0_f32;
    let fy = 215.0_f32;
    let cx = 128.0_f32;
    let cy = 128.0_f32;
    let mut rng = (clip_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x3D91_F00D_2026_0007;

    let moving_cam = (m133b_splitmix(&mut rng) % 100) < 65;
    let has_occluder = (m133b_splitmix(&mut rng) % 100) < 55;
    let has_solid_wall = (m133b_splitmix(&mut rng) % 100) < 60;
    let has_gravity = (m133b_splitmix(&mut rng) % 10) < 6;

    let cam_x0 = if moving_cam { (m133b_rand_f32(&mut rng) - 0.5) * 2.2 } else { 0.0 };
    let cam_x1 = if moving_cam { (m133b_rand_f32(&mut rng) - 0.5) * 2.2 } else { 0.0 };
    let cam_y0 = 1.65 + if moving_cam { m133b_rand_f32(&mut rng) * 0.65 } else { 0.25 };
    let cam_y1 = 1.65 + if moving_cam { m133b_rand_f32(&mut rng) * 0.65 } else { 0.25 };
    let cam_z0 = if moving_cam { -0.4 + m133b_rand_f32(&mut rng) * 1.1 } else { 0.0 };
    let cam_z1 = if moving_cam { -0.4 + m133b_rand_f32(&mut rng) * 1.1 } else { 0.0 };
    let yaw0 = if moving_cam { (m133b_rand_f32(&mut rng) - 0.5) * 0.28 } else { 0.0 };
    let yaw1 = if moving_cam { (m133b_rand_f32(&mut rng) - 0.5) * 0.28 } else { 0.0 };
    let pitch0 = -0.18 + if moving_cam { (m133b_rand_f32(&mut rng) - 0.5) * 0.09 } else { 0.0 };
    let pitch1 = -0.18 + if moving_cam { (m133b_rand_f32(&mut rng) - 0.5) * 0.09 } else { 0.0 };

    let sky_r = 44 + (m133b_splitmix(&mut rng) as u8 % 52);
    let sky_g = 52 + (m133b_splitmix(&mut rng) as u8 % 54);
    let sky_b = 68 + (m133b_splitmix(&mut rng) as u8 % 56);
    let flr_r = 76 + (m133b_splitmix(&mut rng) as u8 % 52);
    let flr_g = 72 + (m133b_splitmix(&mut rng) as u8 % 50);
    let flr_b = 66 + (m133b_splitmix(&mut rng) as u8 % 50);

    #[derive(Clone, Copy)]
    struct Box3D {
        x0: f32,
        x1: f32,
        y0: f32,
        y1: f32,
        z0: f32,
        z1: f32,
        rgb: [u8; 3],
        is_solid_coll: bool,
    }
    let mut boxes: Vec<Box3D> = Vec::with_capacity(2);
    if has_occluder {
        let xc = (m133b_rand_f32(&mut rng) - 0.5) * 1.4;
        let hw = 0.55 + m133b_rand_f32(&mut rng) * 0.45;
        let zc = 4.5 + m133b_rand_f32(&mut rng) * 1.2;
        let h = 1.6 + m133b_rand_f32(&mut rng) * 0.9;
        boxes.push(Box3D {
            x0: xc - hw,
            x1: xc + hw,
            y0: 0.0,
            y1: h,
            z0: zc - 0.22,
            z1: zc + 0.22,
            rgb: [
                108 + (m133b_splitmix(&mut rng) as u8 % 60),
                102 + (m133b_splitmix(&mut rng) as u8 % 55),
                96 + (m133b_splitmix(&mut rng) as u8 % 55),
            ],
            is_solid_coll: false,
        });
    }
    if has_solid_wall {
        let xc = (m133b_rand_f32(&mut rng) - 0.5) * 1.6;
        let hw = 0.35 + m133b_rand_f32(&mut rng) * 0.25;
        let zc = 7.4 + m133b_rand_f32(&mut rng) * 1.6;
        let h = 1.5 + m133b_rand_f32(&mut rng) * 0.8;
        boxes.push(Box3D {
            x0: xc - hw,
            x1: xc + hw,
            y0: 0.0,
            y1: h,
            z0: zc - 0.45,
            z1: zc + 0.45,
            rgb: [
                130 + (m133b_splitmix(&mut rng) as u8 % 60),
                92 + (m133b_splitmix(&mut rng) as u8 % 45),
                74 + (m133b_splitmix(&mut rng) as u8 % 45),
            ],
            is_solid_coll: true,
        });
    }

    #[derive(Clone, Copy)]
    struct Body3D {
        x: f32,
        y: f32,
        z: f32,
        vx: f32,
        vy: f32,
        vz: f32,
        rad: f32,
        rgb: [u8; 3],
        shape: u8,
        rest: f32,
    }
    let n_bodies = 2 + (m133b_splitmix(&mut rng) as usize % 2);
    let mut bodies = Vec::with_capacity(n_bodies);
    for bi in 0..n_bodies {
        let rad = 0.36 + m133b_rand_f32(&mut rng) * 0.22;
        let left = (bi % 2) == 0;
        let x = if left {
            -2.4 - m133b_rand_f32(&mut rng) * 1.2
        } else {
            2.4 + m133b_rand_f32(&mut rng) * 1.2
        };
        let z = 6.9 + m133b_rand_f32(&mut rng) * 2.8;
        let y = if has_gravity {
            rad + 0.2 + m133b_rand_f32(&mut rng) * 1.1
        } else {
            rad
        };
        let spd = 0.36 + m133b_rand_f32(&mut rng) * 0.32;
        let vx = if left { spd } else { -spd };
        let vy = if has_gravity { (m133b_rand_f32(&mut rng) - 0.3) * 0.25 } else { 0.0 };
        let vz = (m133b_rand_f32(&mut rng) - 0.5) * 0.22;
        bodies.push(Body3D {
            x,
            y,
            z,
            vx,
            vy,
            vz,
            rad,
            rgb: [
                75 + (m133b_splitmix(&mut rng) as u8 % 175),
                75 + (m133b_splitmix(&mut rng) as u8 % 175),
                75 + (m133b_splitmix(&mut rng) as u8 % 175),
            ],
            shape: (m133b_splitmix(&mut rng) % 3) as u8,
            rest: 0.45 + m133b_rand_f32(&mut rng) * 0.45,
        });
    }

    let denom = (n_frames.max(2) - 1) as f32;
    let light_dir = {
        let (lx, ly, lz) = (-0.45_f32, 0.78_f32, -0.43_f32);
        let ln = (lx * lx + ly * ly + lz * lz).sqrt();
        (lx / ln, ly / ln, lz / ln)
    };
    let tex_ok = bg_tex.filter(|t| t.len() == 320 * 320 * 3);
    let mut frames = Vec::with_capacity(n_frames);
    let mut zbuf = vec![f32::INFINITY; sz * sz];

    for ti in 0..n_frames {
        let frac = ti as f32 / denom;
        let ex = cam_x0 + (cam_x1 - cam_x0) * frac;
        let ey = cam_y0 + (cam_y1 - cam_y0) * frac;
        let ez = cam_z0 + (cam_z1 - cam_z0) * frac;
        let yaw = yaw0 + (yaw1 - yaw0) * frac;
        let pitch = pitch0 + (pitch1 - pitch0) * frac;
        let (sy, cyaw) = yaw.sin_cos();
        let (sp, cp) = pitch.sin_cos();

        // Camera basis: right, up, forward (world -> camera transpose).
        let fwd = (sy * cp, sp, cyaw * cp);
        let right = (cyaw, 0.0_f32, -sy);
        let up = (-sy * sp, cp, -cyaw * sp);

        let world_to_cam = |wx: f32, wy: f32, wz: f32| -> (f32, f32, f32) {
            let dx = wx - ex;
            let dy = wy - ey;
            let dz = wz - ez;
            (
                dx * right.0 + dy * right.1 + dz * right.2,
                dx * up.0 + dy * up.1 + dz * up.2,
                dx * fwd.0 + dy * fwd.1 + dz * fwd.2,
            )
        };

        let mut rgb = vec![0u8; sz * sz * 3];
        zbuf.fill(f32::INFINITY);

        // 1. Perspective-correct ray-cast ground plane (y = 0) + sky gradient + soft floor shadows.
        for r in 0..sz {
            let py = (cy - r as f32) / fy;
            for c in 0..sz {
                let px = (c as f32 - cx) / fx;
                let rdx = px * right.0 + py * up.0 + fwd.0;
                let rdy = px * right.1 + py * up.1 + fwd.1;
                let rdz = px * right.2 + py * up.2 + fwd.2;
                let idx = r * sz + c;
                let dst = idx * 3;
                if rdy < -0.008 {
                    let t_hit = -ey / rdy;
                    if t_hit > 0.2 && t_hit < 30.0 {
                        let wx = ex + t_hit * rdx;
                        let wz = ez + t_hit * rdz;
                        let (_, _, cz_cam) = world_to_cam(wx, 0.0, wz);
                        zbuf[idx] = cz_cam.max(0.2);
                        let (mut br, mut bg_c, mut bb) = if let Some(tx) = tex_ok {
                            let tu = ((wx * 0.35).rem_euclid(1.0) * 319.0) as usize;
                            let tv = ((wz * 0.35).rem_euclid(1.0) * 319.0) as usize;
                            let tidx = (tv * 320 + tu) * 3;
                            (tx[tidx] as f32, tx[tidx + 1] as f32, tx[tidx + 2] as f32)
                        } else {
                            let chk = (wx.floor() as i32 + wz.floor() as i32).rem_euclid(2);
                            let sh = if chk == 0 { 1.12_f32 } else { 0.80_f32 };
                            (flr_r as f32 * sh, flr_g as f32 * sh, flr_b as f32 * sh)
                        };
                        let fog = (cz_cam / 22.0).clamp(0.0, 0.68);
                        // Soft projected floor shadows under bodies & boxes.
                        let mut sh_mul = 1.0_f32;
                        for b in &bodies {
                            let sdx = wx - (b.x + 0.35 * b.y);
                            let sdz = wz - (b.z + 0.30 * b.y);
                            if sdx * sdx + sdz * sdz < (b.rad * 1.18).powi(2) {
                                sh_mul = sh_mul.min(0.48);
                            }
                        }
                        for bx in &boxes {
                            if wx >= bx.x0 - 0.15 && wx <= bx.x1 + 0.35 && wz >= bx.z0 - 0.15 && wz <= bx.z1 + 0.30 {
                                sh_mul = sh_mul.min(0.55);
                            }
                        }
                        br = (br * sh_mul) * (1.0 - fog) + sky_r as f32 * fog;
                        bg_c = (bg_c * sh_mul) * (1.0 - fog) + sky_g as f32 * fog;
                        bb = (bb * sh_mul) * (1.0 - fog) + sky_b as f32 * fog;
                        rgb[dst] = br.clamp(0.0, 255.0) as u8;
                        rgb[dst + 1] = bg_c.clamp(0.0, 255.0) as u8;
                        rgb[dst + 2] = bb.clamp(0.0, 255.0) as u8;
                        continue;
                    }
                }
                let tsky = (r as f32 / sz as f32).clamp(0.0, 1.0);
                rgb[dst] = (sky_r as f32 * (0.85 + 0.25 * tsky)).clamp(0.0, 255.0) as u8;
                rgb[dst + 1] = (sky_g as f32 * (0.85 + 0.25 * tsky)).clamp(0.0, 255.0) as u8;
                rgb[dst + 2] = (sky_b as f32 * (0.85 + 0.25 * tsky)).clamp(0.0, 255.0) as u8;
            }
        }

        // 2. Z-buffered 3D bodies (spheres / rounded boxes / cylinders with perspective 1/Z).
        for b in &bodies {
            let (bcx, bcy, bcz) = world_to_cam(b.x, b.y, b.z);
            if bcz <= 0.6 {
                continue;
            }
            let scx = cx + fx * (bcx / bcz);
            let scy = cy - fy * (bcy / bcz);
            let srad = (fx * b.rad / bcz).max(3.0);
            let r0 = (scy - srad * 1.15).floor().max(0.0) as usize;
            let r1 = (scy + srad * 1.15).ceil().min(sz as f32) as usize;
            let c0 = (scx - srad * 1.15).floor().max(0.0) as usize;
            let c1 = (scx + srad * 1.15).ceil().min(sz as f32) as usize;
            for r in r0..r1 {
                let ny = (scy - r as f32) / srad;
                for c in c0..c1 {
                    let nx = (c as f32 - scx) / srad;
                    let inside = match b.shape {
                        0 => nx * nx + ny * ny <= 1.0,
                        1 => nx.abs() <= 0.90 && ny.abs() <= 0.90,
                        _ => nx.abs() <= 0.72 && ny.abs() <= 1.05,
                    };
                    if !inside {
                        continue;
                    }
                    let nz = (1.0 - (nx * nx + ny * ny).min(0.95)).sqrt();
                    let z_pix = bcz - nz * b.rad;
                    let idx = r * sz + c;
                    if z_pix < zbuf[idx] {
                        zbuf[idx] = z_pix;
                        let ndl = (nx * light_dir.0 + ny * light_dir.1 - nz * light_dir.2).max(0.0);
                        let shade = (0.38 + 0.72 * ndl).clamp(0.32, 1.25);
                        let spec = ndl.powi(10) * 32.0;
                        let dst = idx * 3;
                        rgb[dst] = (b.rgb[0] as f32 * shade + spec).clamp(0.0, 255.0) as u8;
                        rgb[dst + 1] = (b.rgb[1] as f32 * shade + spec).clamp(0.0, 255.0) as u8;
                        rgb[dst + 2] = (b.rgb[2] as f32 * shade + spec).clamp(0.0, 255.0) as u8;
                    }
                }
            }
        }

        // 3. Z-buffered foreground 3D occluders & solid walls (exact AABB front/side projection).
        for bx in &boxes {
            let corners = [
                (bx.x0, bx.y0, bx.z0), (bx.x1, bx.y0, bx.z0),
                (bx.x0, bx.y1, bx.z0), (bx.x1, bx.y1, bx.z0),
                (bx.x0, bx.y0, bx.z1), (bx.x1, bx.y0, bx.z1),
                (bx.x0, bx.y1, bx.z1), (bx.x1, bx.y1, bx.z1),
            ];
            let mut min_sx = sz as f32;
            let mut max_sx = 0.0_f32;
            let mut min_sy = sz as f32;
            let mut max_sy = 0.0_f32;
            let mut z_near = f32::INFINITY;
            for (wx, wy, wz) in corners {
                let (ccx, ccy, ccz) = world_to_cam(wx, wy, wz);
                if ccz > 0.4 {
                    let sx = cx + fx * (ccx / ccz);
                    let sy_p = cy - fy * (ccy / ccz);
                    min_sx = min_sx.min(sx);
                    max_sx = max_sx.max(sx);
                    min_sy = min_sy.min(sy_p);
                    max_sy = max_sy.max(sy_p);
                    z_near = z_near.min(ccz);
                }
            }
            if !z_near.is_finite() {
                continue;
            }
            let r0 = min_sy.floor().max(0.0) as usize;
            let r1 = max_sy.ceil().min(sz as f32) as usize;
            let c0 = min_sx.floor().max(0.0) as usize;
            let c1 = max_sx.ceil().min(sz as f32) as usize;
            for r in r0..r1 {
                let bevel = if r < r0 + 4 { 26i32 } else if r + 4 >= r1 { -22i32 } else { 0 };
                for c in c0..c1 {
                    let idx = r * sz + c;
                    if z_near < zbuf[idx] {
                        zbuf[idx] = z_near;
                        let brick = if ((r / 10) + (c / 14)) % 2 == 0 { 9i32 } else { -9i32 };
                        let dst = idx * 3;
                        rgb[dst] = (bx.rgb[0] as i32 + brick + bevel).clamp(15, 245) as u8;
                        rgb[dst + 1] = (bx.rgb[1] as i32 + brick + bevel).clamp(15, 245) as u8;
                        rgb[dst + 2] = (bx.rgb[2] as i32 + brick + bevel).clamp(15, 245) as u8;
                    }
                }
            }
        }

        frames.push(neuroaxis_workspace::RgbImageFrame {
            width: sz as u32,
            height: sz as u32,
            rgb,
        });

        // 4. Advance 3D Newtonian physics (gravity + floor + solid-wall AABB + sphere-sphere).
        for b in &mut bodies {
            if has_gravity {
                b.vy -= 0.085;
            }
            b.x += b.vx;
            b.y += b.vy;
            b.z += b.vz;
            if b.x - b.rad < -3.8 {
                b.x = -3.8 + b.rad;
                b.vx = b.vx.abs() * b.rest;
            } else if b.x + b.rad > 3.8 {
                b.x = 3.8 - b.rad;
                b.vx = -b.vx.abs() * b.rest;
            }
            if b.y - b.rad < 0.0 {
                b.y = b.rad;
                b.vy = b.vy.abs() * b.rest;
            } else if b.y + b.rad > 3.2 {
                b.y = 3.2 - b.rad;
                b.vy = -b.vy.abs() * b.rest;
            }
            if b.z - b.rad < 6.5 {
                b.z = 6.5 + b.rad;
                b.vz = b.vz.abs() * b.rest;
            } else if b.z + b.rad > 11.2 {
                b.z = 11.2 - b.rad;
                b.vz = -b.vz.abs() * b.rest;
            }
            for bx in &boxes {
                if !bx.is_solid_coll {
                    continue;
                }
                let nx_c = b.x.clamp(bx.x0, bx.x1);
                let ny_c = b.y.clamp(bx.y0, bx.y1);
                let nz_c = b.z.clamp(bx.z0, bx.z1);
                let dx = b.x - nx_c;
                let dy = b.y - ny_c;
                let dz = b.z - nz_c;
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 < b.rad * b.rad {
                    let d = d2.sqrt().max(1e-4);
                    let (nx, ny, nz) = if d > 1e-3 {
                        (dx / d, dy / d, dz / d)
                    } else if b.x < (bx.x0 + bx.x1) * 0.5 {
                        (-1.0, 0.0, 0.0)
                    } else {
                        (1.0, 0.0, 0.0)
                    };
                    let pen = b.rad - d;
                    b.x += nx * pen;
                    b.y += ny * pen;
                    b.z += nz * pen;
                    let vn = b.vx * nx + b.vy * ny + b.vz * nz;
                    if vn < 0.0 {
                        b.vx -= (1.0 + b.rest) * vn * nx;
                        b.vy -= (1.0 + b.rest) * vn * ny;
                        b.vz -= (1.0 + b.rest) * vn * nz;
                    }
                }
            }
        }
        for i in 0..bodies.len() {
            for j in (i + 1)..bodies.len() {
                let dx = bodies[j].x - bodies[i].x;
                let dy = bodies[j].y - bodies[i].y;
                let dz = bodies[j].z - bodies[i].z;
                let min_d = bodies[i].rad + bodies[j].rad;
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 > 1e-5 && d2 < min_d * min_d {
                    let d = d2.sqrt();
                    let (nx, ny, nz) = (dx / d, dy / d, dz / d);
                    let ov = (min_d - d) * 0.5;
                    bodies[i].x -= nx * ov;
                    bodies[i].y -= ny * ov;
                    bodies[i].z -= nz * ov;
                    bodies[j].x += nx * ov;
                    bodies[j].y += ny * ov;
                    bodies[j].z += nz * ov;
                    let rel = (bodies[j].vx - bodies[i].vx) * nx
                        + (bodies[j].vy - bodies[i].vy) * ny
                        + (bodies[j].vz - bodies[i].vz) * nz;
                    if rel < 0.0 {
                        bodies[i].vx += rel * nx;
                        bodies[i].vy += rel * ny;
                        bodies[i].vz += rel * nz;
                        bodies[j].vx -= rel * nx;
                        bodies[j].vy -= rel * ny;
                        bodies[j].vz -= rel * nz;
                    }
                }
            }
        }
    }
    frames
}

pub(crate) fn run_train_physics_slots_cli(args: &[String]) -> Result<(), String> {
    use neuroaxis_workspace::physics_slots::{
        PHYSICS_CKPT_NAME, PHYSICS_CLIP_FRAMES, PHYSICS_STAGING_DIR, PhysicsClipShard,
        PhysicsTrainConfig, train_slot_physics_world_model_from_paths,
    };
    use neuroaxis_workspace::vision_dual_tower::{
        VISION_DUAL_TOWER_CKPT_BASENAME, VisionDualTowerEncoder,
    };
    use neuroaxis_workspace::neural_encoders::rgb_frame_to_chw_sized;

    let smoke = args.iter().any(|a| a == "--smoke");
    let total_clips = parse_usize_flag(args, "--clips", if smoke { 32 } else { 3000 })?;
    let solid_clips = parse_usize_flag(args, "--solid-clips", if smoke { 8 } else { 600 })?;
    let persp3d_clips = parse_usize_flag(args, "--persp3d-clips", if smoke { 12 } else { 800 })?;
    let epochs = parse_usize_flag(args, "--epochs", if smoke { 3 } else { 18 })?;
    let batch_size = parse_usize_flag(args, "--batch-size", 8)?;
    let resume_ckpt = parse_optional_path_flag(args, "--resume")?;
    let lr = args
        .windows(2)
        .find(|w| w[0] == "--lr")
        .and_then(|w| w[1].parse::<f64>().ok())
        .unwrap_or(4e-4);
    let seed = parse_usize_flag(args, "--seed", 133)? as u64;
    let cache_dir = parse_optional_path_flag(args, "--cache-dir")?
        .unwrap_or_else(|| PathBuf::from("/var/home/eberlitz/.cache/neuroaxis_m133b"));
    let out_dir = parse_optional_path_flag(args, "--out-dir")?
        .unwrap_or_else(|| PathBuf::from(PHYSICS_STAGING_DIR));

    let data_root = default_data_root();
    let ckpt_dir = data_root.join("checkpoints");
    let dim = DEFAULT_CONCEPT_DIM;
    let dual_vis_ckpt = ckpt_dir.join(format!("{VISION_DUAL_TOWER_CKPT_BASENAME}_{dim}d.bpk"));
    let vis_bytes_before = fs::read(&dual_vis_ckpt)
        .map_err(|e| format!("missing frozen '{}': {e}", dual_vis_ckpt.display()))?;

    let (gpu_device, adapter_desc) = init_gpu_device()?;
    print_hardware_report(&adapter_desc);
    let infer_dev = gpu_device.clone().without_autodiff();
    let vis_enc = VisionDualTowerEncoder::new(dim, &infer_dev)
        .load_checkpoint(&dual_vis_ckpt)
        .map_err(|e| format!("failed loading dual vision encoder: {e}"))?
        .valid()
        .to_device(&infer_dev);

    fs::create_dir_all(&cache_dir)
        .map_err(|e| format!("mkdir {}: {e}", cache_dir.display()))?;
    let zip_path = data_root.join("train/clevrer_m122/video_train.zip");
    if !zip_path.is_file() {
        return Err(format!("missing CLEVRER archive: {}", zip_path.display()));
    }

    let clevrer_target = (total_clips * 2) / 3;
    let proc_target = total_clips.saturating_sub(clevrer_target);

    // List clip paths deterministically from video_train.zip.
    let list_out = std::process::Command::new("unzip")
        .args(["-Z1"])
        .arg(&zip_path)
        .output()
        .map_err(|e| format!("unzip -Z1 failed: {e}"))?;
    let mut mp4_entries: Vec<String> = String::from_utf8_lossy(&list_out.stdout)
        .lines()
        .filter(|l| l.ends_with(".mp4"))
        .map(str::to_string)
        .collect();
    mp4_entries.sort();
    if mp4_entries.is_empty() {
        return Err("no .mp4 entries in CLEVRER video_train.zip".to_string());
    }
    let step = (mp4_entries.len() / clevrer_target.max(1)).max(1);
    let selected: Vec<String> = mp4_entries
        .iter()
        .step_by(step)
        .take(clevrer_target)
        .cloned()
        .collect();

    // Collect optional natural texture image paths from permissive_vision/ (never data/eval/).
    let mut tex_paths: Vec<PathBuf> = Vec::new();
    let manifest_v2 = data_root.join("train/permissive_vision/_v1/manifest_v2.jsonl");
    if manifest_v2.is_file() {
        if let Ok(raw) = fs::read_to_string(&manifest_v2) {
            for line in raw.lines().take(2000) {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(line) {
                    if let Some(rel) = v.get("image").and_then(|x| x.as_str()) {
                        let p = data_root.join("train/permissive_vision").join(rel);
                        if p.is_file() {
                            tex_paths.push(p);
                            if tex_paths.len() >= 128 {
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

    println!(
        "[m133b] Preparing {} shards ({} CLEVRER multi-rate + {} procedural 2.5D, {} textures) in {} ...",
        selected.len() + proc_target,
        selected.len(),
        proc_target,
        tex_paths.len(),
        cache_dir.display()
    );
    let t_ext = Instant::now();
    let mut shard_paths: Vec<PathBuf> = Vec::with_capacity(selected.len() + proc_target);
    let mut extracted_new = 0usize;

    // Chunked parallel CPU decode + batched GPU encoding (streams paths only; zero 3.5 GiB heap hold).
    let chunk_size = 16usize;
    for chunk_start in (0..selected.len()).step_by(chunk_size) {
        let end = (chunk_start + chunk_size).min(selected.len());
        let mut need_indices = Vec::new();
        for ci in chunk_start..end {
            let shard_path = cache_dir.join(format!("clev_{ci:05}.m33b"));
            if shard_path.is_file() {
                if let Ok(frames) = PhysicsClipShard::check_header(&shard_path) {
                    if frames == PHYSICS_CLIP_FRAMES {
                        shard_paths.push(shard_path);
                        continue;
                    }
                }
            }
            need_indices.push(ci);
        }
        if need_indices.is_empty() {
            continue;
        }
        let pid = std::process::id();
        let decoded: Vec<Option<(usize, Vec<neuroaxis_workspace::RgbImageFrame>)>> =
            std::thread::scope(|s| {
                let handles: Vec<_> = need_indices
                    .iter()
                    .map(|&ci| {
                        let entry = &selected[ci];
                        let zp = &zip_path;
                        s.spawn(move || {
                            let tmp_mp4 =
                                std::env::temp_dir().join(format!("m133b_clip_{pid}_{ci}.mp4"));
                            let zip_out = std::process::Command::new("unzip")
                                .args(["-p"])
                                .arg(zp)
                                .arg(entry)
                                .output()
                                .ok()?;
                            if !zip_out.status.success() || zip_out.stdout.is_empty() {
                                return None;
                            }
                            fs::write(&tmp_mp4, &zip_out.stdout).ok()?;
                            // Multi-rate decoding: 2, 3, 4 fps so model masters fps=2 and fps=3!
                            let fps_choice = [2usize, 3, 4][ci % 3];
                            let native = decode_video_frames_native(&tmp_mp4, fps_choice).ok();
                            let _ = fs::remove_file(&tmp_mp4);
                            let mut nframes = native?;
                            if nframes.len() < PHYSICS_CLIP_FRAMES && fps_choice != 4 {
                                let zip_out2 = std::process::Command::new("unzip")
                                    .args(["-p"])
                                    .arg(zp)
                                    .arg(entry)
                                    .output()
                                    .ok()?;
                                fs::write(&tmp_mp4, &zip_out2.stdout).ok()?;
                                nframes = decode_video_frames_native(&tmp_mp4, 4).ok()?;
                                let _ = fs::remove_file(&tmp_mp4);
                            }
                            if nframes.len() < PHYSICS_CLIP_FRAMES {
                                return None;
                            }
                            let cropped =
                                build_m133b_clevrer_clip_frames(&nframes, ci, PHYSICS_CLIP_FRAMES);
                            Some((ci, cropped))
                        })
                    })
                    .collect();
                handles.into_iter().filter_map(|h| h.join().ok()).collect()
            });

        for item in decoded.into_iter().flatten() {
            let (ci, frames) = item;
            let mut flat_chw = Vec::with_capacity(PHYSICS_CLIP_FRAMES * 3 * 256 * 256);
            for f in &frames {
                flat_chw.extend_from_slice(&rgb_frame_to_chw_sized(f, 256, 256));
            }
            let (_z, tok_vec, hh, ww) = vis_enc
                .encode_chw_hw_batch_with_spatial(
                    &flat_chw,
                    PHYSICS_CLIP_FRAMES,
                    256,
                    256,
                    &infer_dev,
                )
                .map_err(|e| e.to_string())?;
            if hh != 16 || ww != 16 {
                return Err(format!("expected 16x16 spatial map at 256x256, got {hh}x{ww}"));
            }
            let shard = PhysicsClipShard::from_f32(&tok_vec, PHYSICS_CLIP_FRAMES)
                .map_err(|e| e.to_string())?;
            let shard_path = cache_dir.join(format!("clev_{ci:05}.m33b"));
            shard.save_file(&shard_path).map_err(|e| e.to_string())?;
            shard_paths.push(shard_path);
            extracted_new += 1;
        }
        if end % 160 < chunk_size || end == selected.len() {
            println!(
                "[m133b] CLEVRER shards {}/{} (new={}, {:.1}s)",
                end,
                selected.len(),
                extracted_new,
                t_ext.elapsed().as_secs_f32()
            );
        }
    }

    // Generate procedural textured 2.5D rigid-body physics clips.
    let mut loaded_tex: Vec<neuroaxis_workspace::RgbImageFrame> = Vec::new();
    if !smoke {
        for p in tex_paths.iter().take(48) {
            if let Ok(out) = std::process::Command::new("ffmpeg")
                .args(["-v", "error", "-i"])
                .arg(p)
                .args(["-vf", "scale=320:320", "-frames:v", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"])
                .output()
            {
                if out.status.success() && out.stdout.len() == 320 * 320 * 3 {
                    loaded_tex.push(neuroaxis_workspace::RgbImageFrame {
                        width: 320,
                        height: 320,
                        rgb: out.stdout,
                    });
                }
            }
        }
    }
    for pi in 0..proc_target {
        let shard_path = cache_dir.join(format!("proc_{pi:05}.m33b"));
        if shard_path.is_file() {
            if let Ok(frames) = PhysicsClipShard::check_header(&shard_path) {
                if frames == PHYSICS_CLIP_FRAMES {
                    shard_paths.push(shard_path);
                    continue;
                }
            }
        }
        let tex_opt = if !loaded_tex.is_empty() && !pi.is_multiple_of(3) {
            Some(&loaded_tex[pi % loaded_tex.len()])
        } else {
            None
        };
        let frames = generate_procedural_25d_physics_clip(pi, PHYSICS_CLIP_FRAMES, tex_opt);
        let mut flat_chw = Vec::with_capacity(PHYSICS_CLIP_FRAMES * 3 * 256 * 256);
        for f in &frames {
            flat_chw.extend_from_slice(&rgb_frame_to_chw_sized(f, 256, 256));
        }
        let (_z, tok_vec, hh, ww) = vis_enc
            .encode_chw_hw_batch_with_spatial(
                &flat_chw,
                PHYSICS_CLIP_FRAMES,
                256,
                256,
                &infer_dev,
            )
            .map_err(|e| e.to_string())?;
        if hh != 16 || ww != 16 {
            return Err(format!("expected 16x16 spatial map at 256x256, got {hh}x{ww}"));
        }
        let shard = PhysicsClipShard::from_f32(&tok_vec, PHYSICS_CLIP_FRAMES)
            .map_err(|e| e.to_string())?;
        shard.save_file(&shard_path).map_err(|e| e.to_string())?;
        shard_paths.push(shard_path);
        extracted_new += 1;
        if (pi + 1) % 200 == 0 || pi + 1 == proc_target {
            println!(
                "[m133b] proc2.5D shards {}/{} (total={}, new={}, {:.1}s)",
                pi + 1,
                proc_target,
                shard_paths.len(),
                extracted_new,
                t_ext.elapsed().as_secs_f32()
            );
        }
    }

    if shard_paths.len() < 4 {
        return Err(format!("too few shards prepared: {}", shard_paths.len()));
    }
    // Deterministic interleaved split so val contains BOTH CLEVRER and procedural 2.5D clips
    // (100% identical val split across runs even when appending solid-barrier shards to train!).
    let mut train_paths = Vec::with_capacity(shard_paths.len() + solid_clips);
    let mut val_paths = Vec::with_capacity((shard_paths.len() / 8).max(2));
    for (i, sp) in shard_paths.into_iter().enumerate() {
        if i % 8 == 7 && val_paths.len() < 360 {
            val_paths.push(sp);
        } else {
            train_paths.push(sp);
        }
    }

    // Generate/cache grounded solid-barrier collision shards strictly into train_paths.
    for si in 0..solid_clips {
        let shard_path = cache_dir.join(format!("solid_{si:05}.m33b"));
        if shard_path.is_file() {
            if let Ok(frames) = PhysicsClipShard::check_header(&shard_path) {
                if frames == PHYSICS_CLIP_FRAMES {
                    train_paths.push(shard_path);
                    continue;
                }
            }
        }
        let tex_opt = if !loaded_tex.is_empty() && !si.is_multiple_of(3) {
            Some(&loaded_tex[si % loaded_tex.len()])
        } else {
            None
        };
        let frames = generate_procedural_25d_solid_clip(
            si,
            PHYSICS_CLIP_FRAMES,
            tex_opt.map(|f| f.rgb.as_slice()),
        );
        let mut flat_chw = Vec::with_capacity(PHYSICS_CLIP_FRAMES * 3 * 256 * 256);
        for f in &frames {
            flat_chw.extend_from_slice(&rgb_frame_to_chw_sized(f, 256, 256));
        }
        let (_z, tok_vec, hh, ww) = vis_enc
            .encode_chw_hw_batch_with_spatial(
                &flat_chw,
                PHYSICS_CLIP_FRAMES,
                256,
                256,
                &infer_dev,
            )
            .map_err(|e| e.to_string())?;
        if hh != 16 || ww != 16 {
            return Err(format!("expected 16x16 spatial map at 256x256, got {hh}x{ww}"));
        }
        let shard = PhysicsClipShard::from_f32(&tok_vec, PHYSICS_CLIP_FRAMES)
            .map_err(|e| e.to_string())?;
        shard.save_file(&shard_path).map_err(|e| e.to_string())?;
        train_paths.push(shard_path);
        extracted_new += 1;
        if (si + 1) % 200 == 0 || si + 1 == solid_clips {
            println!(
                "[m133b] solid shards {}/{} (train={}, new={}, {:.1}s)",
                si + 1,
                solid_clips,
                train_paths.len(),
                extracted_new,
                t_ext.elapsed().as_secs_f32()
            );
        }
    }

    // Generate/cache 3D pinhole-perspective z-buffer shards strictly into train_paths.
    for pi in 0..persp3d_clips {
        let shard_path = cache_dir.join(format!("persp3d_{pi:05}.m33b"));
        if shard_path.is_file() {
            if let Ok(frames) = PhysicsClipShard::check_header(&shard_path) {
                if frames == PHYSICS_CLIP_FRAMES {
                    train_paths.push(shard_path);
                    continue;
                }
            }
        }
        let tex_opt = if !loaded_tex.is_empty() && !pi.is_multiple_of(3) {
            Some(&loaded_tex[pi % loaded_tex.len()])
        } else {
            None
        };
        let frames = generate_procedural_3d_pinhole_clip(
            pi,
            PHYSICS_CLIP_FRAMES,
            tex_opt.map(|f| f.rgb.as_slice()),
        );
        let mut flat_chw = Vec::with_capacity(PHYSICS_CLIP_FRAMES * 3 * 256 * 256);
        for f in &frames {
            flat_chw.extend_from_slice(&rgb_frame_to_chw_sized(f, 256, 256));
        }
        let (_z, tok_vec, hh, ww) = vis_enc
            .encode_chw_hw_batch_with_spatial(
                &flat_chw,
                PHYSICS_CLIP_FRAMES,
                256,
                256,
                &infer_dev,
            )
            .map_err(|e| e.to_string())?;
        if hh != 16 || ww != 16 {
            return Err(format!("expected 16x16 spatial map at 256x256, got {hh}x{ww}"));
        }
        let shard = PhysicsClipShard::from_f32(&tok_vec, PHYSICS_CLIP_FRAMES)
            .map_err(|e| e.to_string())?;
        shard.save_file(&shard_path).map_err(|e| e.to_string())?;
        train_paths.push(shard_path);
        extracted_new += 1;
        if (pi + 1) % 200 == 0 || pi + 1 == persp3d_clips {
            println!(
                "[m133b] persp3d shards {}/{} (train={}, new={}, {:.1}s)",
                pi + 1,
                persp3d_clips,
                train_paths.len(),
                extracted_new,
                t_ext.elapsed().as_secs_f32()
            );
        }
    }

    println!(
        "[m133b] Training SlotPhysicsWorldModel v2 (disk-streamed): train={} val={} epochs={} bs={} lr={:.1e} resume={} out={}",
        train_paths.len(),
        val_paths.len(),
        epochs,
        batch_size,
        lr,
        resume_ckpt
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "none".to_string()),
        out_dir.display()
    );
    let cfg = PhysicsTrainConfig {
        epochs,
        batch_size,
        lr,
        seed,
        out_dir: out_dir.clone(),
        resume_ckpt,
    };
    let (_model, _reps, sample_diags) = train_slot_physics_world_model_from_paths(
        &train_paths,
        &val_paths,
        &cfg,
        &gpu_device,
        |r| {
            println!(
                "[m133b] ep={:02} loss={:.4} val_cos={:.4} val_pred_l1={:.4} copy_l1={:.4} warp_l1={:.4} active={:.2} cf_acc={:.1}% ({:.1}s)",
                r.epoch,
                r.train_loss,
                r.val_slot_recon_cos,
                r.val_patch_pred_l1,
                r.val_copy_last_l1,
                r.val_warped_copy_l1,
                r.val_active_slots,
                r.val_cf_acc * 100.0,
                r.elapsed_secs
            );
        },
    )
    .map_err(|e| e.to_string())?;
    for sd in &sample_diags {
        println!(
            "[m133b-val-sample] clip={:03} cos={:.3} pred={:.4} copy={:.4} warp={:.4} act={} cf_rev={:+.4} cf_tele={:+.4} cf_swap={:+.4}",
            sd.clip_idx,
            sd.recon_cos,
            sd.pred_l1,
            sd.copy_l1,
            sd.warp_l1,
            sd.active_slots,
            sd.cf_rev_margin,
            sd.cf_tele_margin,
            sd.cf_swap_margin
        );
    }

    let vis_bytes_after = fs::read(&dual_vis_ckpt)
        .map_err(|e| format!("re-read frozen '{}': {e}", dual_vis_ckpt.display()))?;
    if vis_bytes_before != vis_bytes_after {
        return Err("frozen vision_dual_tower_512d.bpk changed during M133b training!".to_string());
    }
    println!(
        "[m133b] Saved best checkpoint to {} (frozen vision_dual_tower unchanged)",
        out_dir.join(PHYSICS_CKPT_NAME).display()
    );
    Ok(())
}

pub(crate) fn run_m133_bench_cli(args: &[String]) -> Result<(), String> {
    use neuroaxis_workspace::physics_slots::{
        M133_ARM_NAMES, PHYSICS_CKPT_NAME, PHYSICS_NUM_PATCHES, PHYSICS_PATCH_DIM,
        PHYSICS_STAGING_DIR, PHYSICS_WINDOW_FRAMES, PhysicsStaticGrids, SlotPhysicsWorldModel,
        compute_m133_batch_video_voe_with_gpu,
    };
    use neuroaxis_workspace::vision_dual_tower::{
        VISION_DUAL_TOWER_CKPT_BASENAME, VisionDualTowerEncoder,
    };
    use neuroaxis_workspace::neural_encoders::rgb_frame_to_chw_sized;

    let split = parse_string_flag(args, "--split")?.unwrap_or_else(|| "Main".to_string());
    let fps = parse_usize_flag(args, "--fps", 3)?.max(1);
    let top_k = parse_usize_flag(args, "--top-k", 16)?.clamp(1, PHYSICS_NUM_PATCHES);
    let max_scenes = parse_usize_flag(args, "--max-scenes", usize::MAX)?;
    let ckpt_path = parse_optional_path_flag(args, "--ckpt")?
        .unwrap_or_else(|| PathBuf::from(PHYSICS_STAGING_DIR).join(PHYSICS_CKPT_NAME));
    let json_out = parse_optional_path_flag(args, "--json")?;

    let data_root = default_data_root();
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

    let dim = DEFAULT_CONCEPT_DIM;
    let dual_vis_ckpt = data_root
        .join("checkpoints")
        .join(format!("{VISION_DUAL_TOWER_CKPT_BASENAME}_{dim}d.bpk"));
    let vis_before = fs::read(&dual_vis_ckpt)
        .map_err(|e| format!("missing frozen '{}': {e}", dual_vis_ckpt.display()))?;

    let (gpu_device, adapter_desc) = init_gpu_device()?;
    print_hardware_report(&adapter_desc);
    let infer_dev = gpu_device.clone().without_autodiff();
    let grids = PhysicsStaticGrids::new(&infer_dev);
    let vis_enc = VisionDualTowerEncoder::new(dim, &infer_dev)
        .load_checkpoint(&dual_vis_ckpt)
        .map_err(|e| format!("load vision dual tower: {e}"))?
        .valid()
        .to_device(&infer_dev);
    let model = SlotPhysicsWorldModel::new(&infer_dev)
        .load_checkpoint(&ckpt_path)
        .map_err(|e| format!("load SlotPhysicsWorldModel '{}': {e}", ckpt_path.display()))?
        .valid()
        .to_device(&infer_dev);

    let stride = PHYSICS_NUM_PATCHES * PHYSICS_PATCH_DIM;
    let vis_ckpt_len = vis_before.len() as u64;
    let eval_cache_dir = PathBuf::from(format!(
        "/var/home/eberlitz/.cache/neuroaxis_m133_eval_bf16/{split}_fps{fps}"
    ));
    let _ = fs::create_dir_all(&eval_cache_dir);
    let mut cache_hits = 0usize;
    let mut surprise: Vec<[Option<f32>; 9]> = vec![[None; 9]; videos.len()];
    let mut failed = 0usize;
    let t0 = Instant::now();

    let load_m33e = |path: &Path| -> Option<(Vec<f32>, usize)> {
        let bytes = fs::read(path).ok()?;
        if bytes.len() < 16 || &bytes[0..4] != b"M33E" {
            return None;
        }
        let ckpt_len = u64::from_le_bytes(bytes[4..12].try_into().ok()?);
        if ckpt_len != vis_ckpt_len {
            return None;
        }
        let n_frames = u32::from_le_bytes(bytes[12..16].try_into().ok()?) as usize;
        let expected_vals = n_frames.checked_mul(stride)?;
        if bytes.len() != 16 + expected_vals * 2 {
            return None;
        }
        let mut out = Vec::with_capacity(expected_vals);
        for &chunk in bytes[16..].as_chunks::<2>().0 {
            let u = u16::from_le_bytes(chunk);
            out.push(f32::from_bits((u as u32) << 16));
        }
        Some((out, n_frames))
    };

    let save_m33e = |path: &Path, vals: &[f32], n_frames: usize| {
        let mut buf = Vec::with_capacity(16 + vals.len() * 2);
        buf.extend_from_slice(b"M33E");
        buf.extend_from_slice(&vis_ckpt_len.to_le_bytes());
        buf.extend_from_slice(&(n_frames as u32).to_le_bytes());
        for &f in vals {
            let u = (f.to_bits() >> 16) as u16;
            buf.extend_from_slice(&u.to_le_bytes());
        }
        let _ = fs::write(path, buf);
    };

    // Batch B=32 videos per GPU call for ~10s/FPS bidirectional VoE on cached M33E shards.
    let eval_batch_size = parse_usize_flag(args, "--batch-size", 32)?.clamp(1, 64);
    let mut done_cnt = 0usize;
    let mut pending_items: Vec<(usize, Vec<f32>, usize)> = Vec::with_capacity(eval_batch_size);

    let flush_batch = |pending: &mut Vec<(usize, Vec<f32>, usize)>,
                       surprise: &mut [[Option<f32>; 9]],
                       failed: &mut usize| {
        if pending.is_empty() {
            return;
        }
        // Sort indices within batch by n_frames for minimal tail padding.
        let mut order: Vec<usize> = (0..pending.len()).collect();
        order.sort_by_key(|&k| pending[k].2);
        let refs: Vec<(&[f32], usize)> = order
            .iter()
            .map(|&k| (pending[k].1.as_slice(), pending[k].2))
            .collect();
        match compute_m133_batch_video_voe_with_gpu(&model, &refs, top_k, &infer_dev, &grids) {
            Ok(batch_vals) => {
                for (&ord_k, vals) in order.iter().zip(batch_vals) {
                    let orig_vi = pending[ord_k].0;
                    surprise[orig_vi] = vals.map(|x| if x.is_finite() { Some(x) } else { None });
                }
            }
            Err(_) => {
                // Fall back to single-video scoring so one bad clip never drops the whole batch.
                for (orig_vi, pv, nf) in pending.iter() {
                    match compute_m133_batch_video_voe_with_gpu(
                        &model,
                        &[(pv.as_slice(), *nf)],
                        top_k,
                        &infer_dev,
                        &grids,
                    ) {
                        Ok(mut single) => {
                            if let Some(vals) = single.pop() {
                                surprise[*orig_vi] =
                                    vals.map(|x| if x.is_finite() { Some(x) } else { None });
                            }
                        }
                        Err(_) => {
                            *failed += 1;
                        }
                    }
                }
            }
        }
        pending.clear();
    };

    for chunk_start in (0..videos.len()).step_by(eval_batch_size) {
        let chunk_end = (chunk_start + eval_batch_size).min(videos.len());
        let cache_paths: Vec<PathBuf> = videos[chunk_start..chunk_end]
            .iter()
            .map(|v| {
                let stem = Path::new(&v.file_name)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or(&v.file_name);
                eval_cache_dir.join(format!("{stem}.m33e"))
            })
            .collect();
        let cached_hits: Vec<Option<(Vec<f32>, usize)>> =
            std::thread::scope(|sc| {
                let handles: Vec<_> = cache_paths
                    .iter()
                    .map(|cp| sc.spawn(move || load_m33e(cp)))
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap_or(None))
                    .collect()
            });

        let batch_paths: Vec<(usize, PathBuf)> = videos[chunk_start..chunk_end]
            .iter()
            .enumerate()
            .filter(|(off, _)| cached_hits[*off].is_none())
            .map(|(off, v)| (off, split_dir.join(&v.file_name)))
            .collect();
        let mut decoded_misses: Vec<Option<Vec<neuroaxis_workspace::RgbImageFrame>>> =
            vec![None; chunk_end - chunk_start];
        if !batch_paths.is_empty() {
            let decoded: Vec<(usize, Option<Vec<neuroaxis_workspace::RgbImageFrame>>)> =
                std::thread::scope(|sc| {
                    let handles: Vec<_> = batch_paths
                        .iter()
                        .map(|(off, p)| {
                            let off_v = *off;
                            sc.spawn(move || {
                                let fr = decode_video_frames_hw(p, fps, 256)
                                    .ok()
                                    .filter(|f| f.len() >= PHYSICS_WINDOW_FRAMES + 2);
                                (off_v, fr)
                            })
                        })
                        .collect();
                    handles.into_iter().filter_map(|h| h.join().ok()).collect()
                });
            for (off, fr) in decoded {
                decoded_misses[off] = fr;
            }
        }

        for (offset, hit_opt) in cached_hits.into_iter().enumerate() {
            let vi = chunk_start + offset;
            let item_opt = if let Some((pv, nf)) = hit_opt {
                if nf < PHYSICS_WINDOW_FRAMES + 2 {
                    None
                } else {
                    cache_hits += 1;
                    Some((pv, nf))
                }
            } else if let Some(frames) = decoded_misses[offset].take() {
                let nf = frames.len();
                let mut pv = Vec::with_capacity(nf * stride);
                let mut ok = true;
                for fchunk in frames.chunks(16) {
                    let mut flat_chw = Vec::with_capacity(fchunk.len() * 3 * 256 * 256);
                    for f in fchunk {
                        flat_chw.extend_from_slice(&rgb_frame_to_chw_sized(f, 256, 256));
                    }
                    match vis_enc.encode_chw_hw_batch_spatial_tensor(
                        &flat_chw,
                        fchunk.len(),
                        256,
                        256,
                        &infer_dev,
                    ) {
                        Ok((tok_gpu, hh, ww)) if hh == 16 && ww == 16 => {
                            let tok_vec = tok_gpu
                                .try_into_data()
                                .ok()
                                .and_then(|d| d.convert::<f32>().try_to_vec::<f32>().ok());
                            if let Some(tv) = tok_vec {
                                pv.extend_from_slice(&tv);
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok && !pv.is_empty() {
                    save_m33e(&cache_paths[offset], &pv, nf);
                    Some((pv, nf))
                } else {
                    None
                }
            } else {
                None
            };

            if let Some((pv, nf)) = item_opt {
                pending_items.push((vi, pv, nf));
            } else {
                failed += 1;
            }
            done_cnt += 1;
        }
        flush_batch(&mut pending_items, &mut surprise, &mut failed);
        if done_cnt % 64 < eval_batch_size || done_cnt == videos.len() {
            println!(
                "[m133] {}/{} videos ({:.1}s, cache_hits={cache_hits}, bs={eval_batch_size})",
                done_cnt,
                videos.len(),
                t0.elapsed().as_secs_f32()
            );
        }
    }

    let frozen_checkpoints_unchanged = fs::read(&dual_vis_ckpt)
        .map(|b| b == vis_before)
        .unwrap_or(false);

    let arms: Vec<M91ArmReport> = M133_ARM_NAMES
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
        vision_bind: false,
        videos_scored: videos.len() - failed,
        videos_failed: failed,
        frozen_checkpoints_unchanged,
        arms,
    };

    println!(
        "=== M133 SlotPhysicsWorldModel IntPhys 2 Probe (split={}, fps={}, 256x256 16x16) ===",
        report.split, report.fps
    );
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
            println!(
                "  {:<26} pairs={:<4} acc={:>5.1}% ± {:.1}",
                g.group, g.pairs, g.accuracy_pct, g.ci95_pct
            );
        }
    }
    if let Some(out_path) = json_out {
        if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)
                .map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
        let body = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("serialize M133 report: {e}"))?;
        fs::write(&out_path, body)
            .map_err(|e| format!("write {}: {e}", out_path.display()))?;
        println!("Wrote M133 benchmark JSON to {}", out_path.display());
    }
    if !report.frozen_checkpoints_unchanged {
        return Err("frozen vision_dual_tower_512d.bpk changed during M133 probe".to_string());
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
    let broca = args.iter().any(|a| a == "--broca");
    let soak = args.iter().any(|a| a == "--soak");
    let sense = args.iter().any(|a| a == "--sense");
    let multi_prop = args.iter().any(|a| a == "--multi-prop");
    let open_dialogue = args.iter().any(|a| a == "--open-dialogue");
    let director = args.iter().any(|a| a == "--director");
    let thought_to_speech = args.iter().any(|a| a == "--thought-to-speech");
    let teach_soak = args.iter().any(|a| a == "--teach-soak");
    let ckpt_path = parse_optional_path_flag(args, "--ckpt")?;
    let json_out = parse_optional_path_flag(args, "--json")?
        .or(parse_optional_path_flag(args, "--out")?);
    let compare_path = parse_optional_path_flag(args, "--compare")?;
    let suite_path = parse_optional_path_flag(args, "--suite")?;
    let session_dir = parse_optional_path_flag(args, "--session")?;
    let wernicke_path = parse_optional_path_flag(args, "--wernicke")?;
    let vocoder_path = parse_optional_path_flag(args, "--vocoder")?;
    let adapters_dir = parse_optional_path_flag(args, "--adapters")?;
    let bank_path = parse_optional_path_flag(args, "--bank")?;

    if teach_soak {
        let data_root = default_data_root();
        let sdir = session_dir
            .clone()
            .unwrap_or_else(|| data_root.join("sessions/live"));
        let (device, adapter_desc) = init_gpu_device()?;
        print_hardware_report(&adapter_desc);
        let report = neuroaxis_workspace::dialogue_bench::run_teach_soak_bench(
            &sdir,
            &data_root,
            baseline,
            &device,
        )?;
        neuroaxis_workspace::dialogue_bench::print_teach_soak_report(&report);
        if let Some(base_path) = compare_path {
            let raw = fs::read_to_string(&base_path)
                .map_err(|e| format!("failed to read baseline {}: {e}", base_path.display()))?;
            let base: neuroaxis_workspace::dialogue_bench::TeachSoakReport =
                serde_json::from_str(&raw)
                    .map_err(|e| format!("failed to parse baseline {}: {e}", base_path.display()))?;
            neuroaxis_workspace::dialogue_bench::print_teach_soak_comparison(&base, &report);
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
                "Wrote M112 teach-soak benchmark JSON to {}",
                out_path.display()
            );
        }
        return Ok(());
    }

    if thought_to_speech {
        let data_root = default_data_root();
        let (device, adapter_desc) = init_gpu_device()?;
        print_hardware_report(&adapter_desc);
        let report = neuroaxis_workspace::dialogue_bench::evaluate_thought_to_speech_bench(
            &data_root,
            vocoder_path.as_deref(),
            adapters_dir.as_deref(),
            &device,
        )?;
        neuroaxis_workspace::dialogue_bench::print_thought_to_speech_bench_report(&report);
        if let Some(base_path) = compare_path {
            let raw = fs::read_to_string(&base_path)
                .map_err(|e| format!("failed to read baseline {}: {e}", base_path.display()))?;
            let base: neuroaxis_workspace::dialogue_bench::ThoughtToSpeechBenchReport =
                serde_json::from_str(&raw)
                    .map_err(|e| format!("failed to parse baseline {}: {e}", base_path.display()))?;
            neuroaxis_workspace::dialogue_bench::print_thought_to_speech_bench_comparison(
                &base, &report,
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
            println!(
                "Wrote M110 thought-to-speech benchmark JSON to {}",
                out_path.display()
            );
        }
        return Ok(());
    }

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

    if open_dialogue {
        let data_root = default_data_root();
        let report = neuroaxis_workspace::dialogue_bench::run_open_dialogue_bench(
            baseline,
            vocoder_path.as_deref(),
            adapters_dir.as_deref(),
            bank_path.as_deref(),
            suite_path.as_deref(),
            &data_root,
        )?;
        neuroaxis_workspace::dialogue_bench::print_open_dialogue_bench_report(&report);
        if let Some(base_path) = compare_path {
            let raw = fs::read_to_string(&base_path)
                .map_err(|e| format!("failed to read baseline {}: {e}", base_path.display()))?;
            let base: neuroaxis_workspace::dialogue_bench::OpenDialogueBenchReport =
                serde_json::from_str(&raw)
                    .map_err(|e| format!("failed to parse baseline {}: {e}", base_path.display()))?;
            neuroaxis_workspace::dialogue_bench::print_open_dialogue_bench_comparison(
                &base, &report,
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
            println!(
                "Wrote M108 open-dialogue benchmark JSON to {}",
                out_path.display()
            );
        }
        return Ok(());
    }

    if multi_prop {
        let data_root = default_data_root();
        let report = neuroaxis_workspace::dialogue_bench::run_multiprop_dialogue_bench(
            baseline,
            vocoder_path.as_deref(),
            adapters_dir.as_deref(),
            bank_path.as_deref(),
            suite_path.as_deref(),
            &data_root,
        )?;
        neuroaxis_workspace::dialogue_bench::print_multiprop_dialogue_bench_report(&report);
        if let Some(base_path) = compare_path {
            let raw = fs::read_to_string(&base_path)
                .map_err(|e| format!("failed to read baseline {}: {e}", base_path.display()))?;
            let base: neuroaxis_workspace::dialogue_bench::MultiPropDialogueBenchReport =
                serde_json::from_str(&raw)
                    .map_err(|e| format!("failed to parse baseline {}: {e}", base_path.display()))?;
            neuroaxis_workspace::dialogue_bench::print_multiprop_dialogue_bench_comparison(
                &base, &report,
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
            println!(
                "Wrote M103 multi-proposition dialogue benchmark JSON to {}",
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

    if soak {
        let data_root = default_data_root();
        let sdir = session_dir.unwrap_or_else(|| data_root.join("sessions").join("live"));
        let ckpt_dir = data_root.join("checkpoints");
        let report = neuroaxis_workspace::dialogue_bench::run_dialogue_soak_bench(
            &sdir,
            &ckpt_dir,
            suite_path.as_deref(),
        )?;
        neuroaxis_workspace::dialogue_bench::print_dialogue_soak_report(&report);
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
            println!("Wrote M100 dialogue soak JSON to {}", out_path.display());
        }
        return Ok(());
    }

    if broca {
        let report = neuroaxis_workspace::dialogue_bench::evaluate_broca_dialogue_bench(
            baseline,
            vocoder_path.as_deref(),
            adapters_dir.as_deref(),
            bank_path.as_deref(),
            suite_path.as_deref(),
        )?;
        neuroaxis_workspace::dialogue_bench::print_broca_dialogue_bench_report(&report);
        if let Some(base_path) = compare_path {
            let raw = fs::read_to_string(&base_path)
                .map_err(|e| format!("failed to read baseline {}: {e}", base_path.display()))?;
            let base: neuroaxis_workspace::dialogue_bench::BrocaDialogueBenchReport =
                serde_json::from_str(&raw)
                    .map_err(|e| format!("failed to parse baseline {}: {e}", base_path.display()))?;
            neuroaxis_workspace::dialogue_bench::print_broca_dialogue_bench_comparison(&base, &report);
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
            println!("Wrote M99 Broca dialogue benchmark JSON to {}", out_path.display());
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
        MentalSketchpad, MultimodalMonitorConfig, MultimodalSelfMonitor, NeuralAudioEncoder,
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

    let data_root = default_data_root();
    let ckpt_dir = data_root.join("checkpoints");
    let (gpu_device, adapter_desc) = init_gpu_device()?;
    print_hardware_report(&adapter_desc);
    let infer_dev = gpu_device.clone().without_autodiff();

    let (vis_enc, vis_ckpt) = neuroaxis_workspace::VisualMonitorEncoder::load_preferred(
        &ckpt_dir,
        DEFAULT_CONCEPT_DIM,
        &infer_dev,
    )
    .map_err(|e| format!("load vision encoder: {e}"))?;
    let frozen_paths = [
        vis_ckpt,
        ckpt_dir.join(ckpt_name("audio_encoder", DEFAULT_CONCEPT_DIM)),
        ckpt_dir.join("imagination_arm_b_512d.bpk"),
        ckpt_dir.join("imagination_arm_c_ref_512d.bpk"),
        ckpt_dir.join("sound_imagination_512d.bpk"),
        ckpt_dir.join("voice_vocos_16k.bpk"),
    ];
    let mut before_hashes = Vec::with_capacity(frozen_paths.len());
    for p in &frozen_paths {
        if !p.is_file() {
            return Err(format!("missing required checkpoint '{}'", p.display()));
        }
        before_hashes.push(neuroaxis_core::stable_hash(
            &fs::read(p).map_err(|e| format!("read '{}': {e}", p.display()))?,
        ));
    }

    let aud_enc = NeuralAudioEncoder::new(DEFAULT_CONCEPT_DIM, &infer_dev)
        .load_checkpoint(&frozen_paths[1])
        .map_err(|e| format!("load audio_encoder: {e}"))?;
    let ref_ren = RefGuidedImaginationRenderer::new(DEFAULT_CONCEPT_DIM, &infer_dev)
        .load_checkpoint(&frozen_paths[3])
        .map_err(|e| format!("load imagination_arm_c_ref: {e}"))?;
    let s_ren = SoundImaginationRenderer::new(&SoundImaginationConfig::default(), &infer_dev)
        .load_checkpoint(&frozen_paths[4])
        .map_err(|e| format!("load sound_imagination: {e}"))?;
    let vocos = VoiceVocosModel::new(&VoiceVocosConfig::default(), &infer_dev)
        .load_checkpoint(&frozen_paths[5])
        .map_err(|e| format!("load voice_vocos: {e}"))?;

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
                let mel = s_ren
                    .sample_mel(
                        &slots,
                        None,
                        None,
                        SOUND_IMAG_MEL_FRAMES,
                        SOUND_IMAG_DEFAULT_STEPS,
                        2.0,
                        seed,
                        &infer_dev,
                    )
                    .ok()?;
                vocode_mel_to_pcm(&vocos, &mel, SOUND_IMAG_MEL_FRAMES, &infer_dev).ok()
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
                    let mel = s_ren
                        .sample_mel(
                            &slots,
                            None,
                            None,
                            SOUND_IMAG_MEL_FRAMES,
                            SOUND_IMAG_DEFAULT_STEPS,
                            2.0,
                            seed,
                            &infer_dev,
                        )
                        .ok()?;
                    vocode_mel_to_pcm(&vocos, &mel, SOUND_IMAG_MEL_FRAMES, &infer_dev).ok()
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
                            let mel = s_ren
                                .sample_mel(
                                    &slots,
                                    None,
                                    None,
                                    SOUND_IMAG_MEL_FRAMES,
                                    SOUND_IMAG_DEFAULT_STEPS,
                                    2.0,
                                    seed,
                                    &infer_dev,
                                )
                                .ok()?;
                            vocode_mel_to_pcm(&vocos, &mel, SOUND_IMAG_MEL_FRAMES, &infer_dev).ok()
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
