//! `neuroaxis-cli` memory commands.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use burn::prelude::*;
use neuroaxis_core::{
    LanguageTag, ModalityId, cosine_similarity, l2_norm,
};
use neuroaxis_grounding::{
    ConceptualGroundingModel,
    DEFAULT_INTERACTIVE_CONCEPTS,
};
use neuroaxis_ingest::{Cifar100Dataset, WordNetCorpus, align_cifar100_to_wordnet, ensure_datasets};
use neuroaxis_memory::WalConfig;
use neuroaxis_workspace::{
    NeuralAudioEncoder, NeuralVisionEncoder, VISION_INPUT_SIZE, save_live_session,
};

use crate::common::*;

pub(crate) fn run_shadow_read(args: &[String]) -> Result<(), String> {
    use neuroaxis_ingest::curriculum::{CurriculumItem, read_tinystories_chunk, read_wiki_jsonl_chunk};
    use neuroaxis_workspace::{merge_shadow_summary_in_sleep, shadow_read_text_shards_with_grammar};

    let data_root = default_data_root();
    let session_dir = parse_string_flag(args, "--session")?
        .map(PathBuf::from)
        .unwrap_or_else(|| data_root.join("sessions").join("live"));
    let file_spec = parse_string_flag(args, "--file")?.ok_or_else(|| {
        "missing required --file PATH[:lang] (e.g. --file data/train/text/ptwiki_pt.jsonl:pt)".to_string()
    })?;
    let (file_path, lang) = split_study_file_spec(&file_spec);
    let max_docs = parse_usize_flag(args, "--max-docs", 5_000)?.max(1);
    let workers = parse_usize_flag(args, "--workers", 4)?.clamp(1, 4);
    let max_concepts = parse_usize_flag(args, "--concepts", DEFAULT_INTERACTIVE_CONCEPTS)?;
    let starter = args.iter().any(|a| a == "--starter");
    let dry_run = args.iter().any(|a| a == "--dry-run");

    if !file_path.is_file() {
        return Err(format!("missing shadow-read file '{}'", file_path.display()));
    }

    let t_read = Instant::now();
    let mut docs: Vec<(LanguageTag, String)> = Vec::with_capacity(max_docs.min(16_384));
    let is_jsonl = file_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("jsonl"));
    if is_jsonl {
        let mut offset = 0u64;
        let mut rec_idx = 0u64;
        while docs.len() < max_docs {
            let want = (max_docs - docs.len()).min(1024);
            let ch = read_wiki_jsonl_chunk(&file_path, &lang, offset, rec_idx, want)
                .map_err(|e| format!("failed reading JSONL '{}': {e}", file_path.display()))?;
            let got = ch.items.len();
            for item in ch.items {
                if let CurriculumItem::TextParagraph { lang: l, text, .. } = item {
                    docs.push((l, text));
                }
            }
            offset = ch.next_byte_offset;
            rec_idx = ch.next_record_index;
            if ch.exhausted || got == 0 {
                break;
            }
        }
    } else {
        let mut offset = 0u64;
        let mut rec_idx = 0u64;
        while docs.len() < max_docs {
            let want = (max_docs - docs.len()).min(1024);
            let ch = read_tinystories_chunk(&file_path, &lang, offset, rec_idx, want)
                .map_err(|e| format!("failed reading text '{}': {e}", file_path.display()))?;
            let got = ch.items.len();
            for item in ch.items {
                if let CurriculumItem::TextParagraph { lang: l, text, .. } = item {
                    docs.push((l, text));
                }
            }
            offset = ch.next_byte_offset;
            rec_idx = ch.next_record_index;
            if ch.exhausted || got == 0 {
                break;
            }
        }
    }
    let read_secs = t_read.elapsed().as_secs_f64();

    let (device, adapter_desc) = init_gpu_device()?;
    print_hardware_report(&adapter_desc);
    let (mut engine, _resumed) = load_engine_for_session(&session_dir, starter, max_concepts, device)?;
    engine.set_host_fast_path(true);

    let t_shard = Instant::now();
    let summary = shadow_read_text_shards_with_grammar(
        engine.memory(),
        &docs,
        workers,
        engine.grammar_rules(),
    );
    let shard_secs = t_shard.elapsed().as_secs_f64();

    let rb_before = engine.retention_rollbacks();
    let syn_before = engine.memory().total_synapse_count();
    let rel_before = engine.memory().relations().len();
    let t_merge = Instant::now();
    let _tel = merge_shadow_summary_in_sleep(&mut engine, &summary)
        .map_err(|e| format!("shadow merge in sleep failed: {e}"))?;
    let merge_secs = t_merge.elapsed().as_secs_f64();
    let rb_after = engine.retention_rollbacks();

    println!(
        "Shadow-read complete: docs={} ({:.2}s IO) | workers={} ({:.2}s shard, {:.0} docs/s) | sleep_merge={:.2}s",
        summary.documents_read,
        read_secs,
        workers,
        shard_secs,
        summary.documents_read as f64 / shard_secs.max(1e-6),
        merge_secs
    );
    println!(
        "  candidates: coactivations={} | relations={} | synapses {} -> {} | relations {} -> {} | rollbacks={}",
        summary.candidate_coactivations.len(),
        summary.candidate_relations.len(),
        syn_before,
        engine.memory().total_synapse_count(),
        rel_before,
        engine.memory().relations().len(),
        rb_after.saturating_sub(rb_before)
    );

    if rb_after > rb_before {
        return Err(format!(
            "SleepRetentionGate triggered {} rollback(s) during shadow-read merge; not saving session",
            rb_after - rb_before
        ));
    }

    if !dry_run {
        save_live_session(&engine, &session_dir)
            .map_err(|e| format!("failed saving session '{}': {e}", session_dir.display()))?;
        println!("Saved shadow-merged session -> {}", session_dir.display());
    }
    Ok(())
}


pub(crate) fn run_specialize_lexicon(args: &[String]) -> Result<(), String> {
    use neuroaxis_grounding::{
        ConceptNetHydrationConfig, compute_wordnet_anchor_embeddings,
        expand_wordnet_multisense_coverage, hydrate_conceptnet_and_collect_features,
        hydrate_wordnet_lexical_relations,
    };
    use neuroaxis_ingest::{OpenWordNetPt, WordNetCorpus};
    use neuroaxis_memory::{AttractRepelConfig, SpectralGeometryConfig};

    let data_root = default_data_root();
    let session_dir = parse_string_flag(args, "--session")?
        .map(PathBuf::from)
        .unwrap_or_else(|| data_root.join("sessions").join("live"));
    let wordnet_dir = parse_string_flag(args, "--wordnet")?
        .map(PathBuf::from)
        .unwrap_or_else(|| data_root.join("cache").join("wordnet30"));
    let iterations = parse_usize_flag(args, "--iterations", 20)?;
    let max_concepts = parse_usize_flag(args, "--concepts", DEFAULT_INTERACTIVE_CONCEPTS)?;
    let expand_wordnet = parse_usize_flag(args, "--expand-wordnet", 0)?;
    let rank = parse_usize_flag(args, "--rank", 128)?;
    let spectral_blend = parse_f32_flag(args, "--spectral-blend", 0.60)?;
    let min_vsp = parse_f32_flag(args, "--min-vsp", 0.50)?;
    let use_conceptnet = args.iter().any(|a| a == "--use-conceptnet");
    let train_dir = neuroaxis_ingest::resolve_train_dir(&data_root);
    let conceptnet_path = match parse_string_flag(args, "--conceptnet")? {
        Some(p) => Some(PathBuf::from(p)),
        None if use_conceptnet => Some(
            train_dir
                .join("conceptnet")
                .join("conceptnet-assertions-5.7.0.csv.gz"),
        ),
        None => None,
    };
    let starter = args.iter().any(|a| a == "--starter");
    let dry_run = args.iter().any(|a| a == "--dry-run");

    if !wordnet_dir.is_dir() {
        return Err(format!(
            "missing WordNet 3.0 directory '{}'.",
            wordnet_dir.display()
        ));
    }
    if let Some(ref cn_path) = conceptnet_path {
        if !cn_path.is_file() {
            return Err(format!(
                "missing ConceptNet archive '{}'. Run `bash scripts/download_train_data.sh` first.",
                cn_path.display()
            ));
        }
    }

    let t0 = Instant::now();
    let wn = WordNetCorpus::load_from_dir(&wordnet_dir)
        .map_err(|e| format!("failed loading WordNet '{}': {e}", wordnet_dir.display()))?;
    let (device, adapter_desc) = init_gpu_device()?;
    print_hardware_report(&adapter_desc);
    let (mut engine, resumed) =
        load_engine_for_session(&session_dir, starter, max_concepts, device.clone())?;

    let dim = engine.memory().dim();
    let infer_device = device.without_autodiff();
    let grounding_ckpt = data_root
        .join("checkpoints")
        .join(format!("grounding_{dim}d.bpk"));
    let grounding_model = if (expand_wordnet > 0 || conceptnet_path.is_some())
        && grounding_ckpt.is_file()
    {
        Some(
            ConceptualGroundingModel::new(dim, &infer_device)
                .load_checkpoint(&grounding_ckpt)
                .map_err(|e| format!("failed loading grounding checkpoint: {e}"))?,
        )
    } else {
        None
    };

    let before_concepts = engine.memory().concept_count();
    if expand_wordnet > 0 {
        let gm = grounding_model.as_ref().ok_or_else(|| {
            format!(
                "--expand-wordnet requires grounding checkpoint '{}'",
                grounding_ckpt.display()
            )
        })?;
        let pt_tab = train_dir
            .join("wordnet_pt")
            .join("wn-data-por.tab");
        let own_pt = if pt_tab.is_file() {
            OpenWordNetPt::load(&pt_tab).ok()
        } else {
            None
        };
        let exp_rep = expand_wordnet_multisense_coverage(
            engine.memory_mut(),
            gm,
            &wn,
            own_pt.as_ref(),
            expand_wordnet,
            &infer_device,
        )
        .map_err(|e| format!("multi-sense WordNet expansion failed: {e}"))?;
        println!(
            "  Multi-sense WordNet expansion: +{} synsets | {} EN lemmas | {} WN rels | {} PT lemmas",
            exp_rep.synsets_added,
            exp_rep.lemmas_bound,
            exp_rep.relations_added,
            exp_rep.pt_lemmas_bound
        );
    }

    let rel_rep = hydrate_wordnet_lexical_relations(engine.memory_mut(), &wn);

    let ar_rep = if let Some(ref cn_path) = conceptnet_path {
        let anchors = if let Some(ref gm) = grounding_model {
            Some(
                compute_wordnet_anchor_embeddings(engine.memory(), gm, &wn, &infer_device)
                    .map_err(|e| format!("anchor embedding computation failed: {e}"))?,
            )
        } else {
            None
        };
        let cn_cfg = ConceptNetHydrationConfig::default();
        let (cn_rep, ppmi_triples) =
            hydrate_conceptnet_and_collect_features(engine.memory_mut(), cn_path, &cn_cfg)
                .map_err(|e| format!("ConceptNet hydration failed: {e}"))?;
        println!(
            "  ConceptNet 5.7: scanned={} | kept={} (en={}, pt={}, xling={}) | rels(sim={}, hyp={}, ant={}, cs={}) | pt_xling={} | disamb={} | ppmi_triples={}",
            cn_rep.stream_stats.lines_scanned,
            cn_rep.stream_stats.edges_kept,
            cn_rep.stream_stats.en_en_edges,
            cn_rep.stream_stats.pt_pt_edges,
            cn_rep.stream_stats.cross_lingual_edges,
            cn_rep.similar_edges_added,
            cn_rep.hypernym_edges_added,
            cn_rep.antonym_edges_added,
            cn_rep.commonsense_edges_added,
            cn_rep.pt_cross_lingual_bindings_added,
            cn_rep.sense_disambiguated_edges,
            cn_rep.ppmi_triples_collected
        );
        let spec_cfg = SpectralGeometryConfig {
            rank,
            spectral_blend,
            attract_repel: AttractRepelConfig {
                iterations,
                min_anchor_cosine: min_vsp,
                vsp_anchor_weight: 0.30,
                ..AttractRepelConfig::default()
            },
            ..SpectralGeometryConfig::default()
        };
        let spec_rep = engine.memory_mut().specialize_with_spectral_features(
            &ppmi_triples,
            anchors.as_ref(),
            &spec_cfg,
        );
        println!(
            "  Spectral PPMI-SVD + Procrustes: concepts={} | features={} | nnz_ppmi={} | mean_proc_cos={:.4}",
            spec_rep.concepts_with_spectral,
            spec_rep.unique_features,
            spec_rep.nnz_ppmi,
            spec_rep.mean_procrustes_cos
        );
        spec_rep.attract_repel
    } else {
        let cfg = AttractRepelConfig {
            iterations,
            min_anchor_cosine: min_vsp,
            ..AttractRepelConfig::default()
        };
        engine.memory_mut().specialize_relational_geometry(&cfg)
    };
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    println!(
        "Relational geometry specialization complete in {elapsed_ms:.1} ms (resumed={resumed}, iterations={iterations}):"
    );
    println!(
        "  concepts={} (delta=+{}) | matched_synsets={} | edges(sim={}, ant={}, hyp={})",
        engine.memory().concept_count(),
        engine.memory().concept_count().saturating_sub(before_concepts),
        rel_rep.concepts_matched,
        rel_rep.similar_edges_added,
        rel_rep.antonym_edges_added,
        rel_rep.hypernym_edges_added
    );
    println!(
        "  Attract-Repel: updated={} | attract_edges={} | repel_edges={} | sim_cos {:.4} -> {:.4} | ant_cos {:.4} -> {:.4} | VSP(min={:.4}, mean={:.4})",
        ar_rep.concepts_updated,
        ar_rep.attract_edges,
        ar_rep.repel_edges,
        ar_rep.mean_similar_cos_before,
        ar_rep.mean_similar_cos_after,
        ar_rep.mean_antonym_cos_before,
        ar_rep.mean_antonym_cos_after,
        ar_rep.min_anchor_vsp_cos,
        ar_rep.mean_anchor_vsp_cos
    );

    if !dry_run {
        save_live_session(&engine, &session_dir)
            .map_err(|e| format!("failed saving session '{}': {e}", session_dir.display()))?;
        println!("Saved specialized session -> {}", session_dir.display());
    }
    Ok(())
}


pub(crate) fn run_swap_encoder(args: &[String]) -> Result<(), String> {
    use neuroaxis_workspace::{AnchorPair, save_incremental_session};
    let modality_str =
        parse_string_flag(args, "--modality")?.unwrap_or_else(|| "audio".to_string());
    let src_dim = parse_usize_flag(args, "--src-dim", 128)?.max(8);
    let embeddings_jsonl = parse_string_flag(args, "--embeddings-jsonl")?.map(PathBuf::from);
    let dry_run = args.iter().any(|a| a == "--dry-run");
    let data_root = default_data_root();
    let session_dir = parse_string_flag(args, "--session")?
        .map(PathBuf::from)
        .unwrap_or_else(|| data_root.join("sessions").join("live"));
    let modality = ModalityId::new(&modality_str);

    let (device, adapter_desc) = init_gpu_device()?;
    print_hardware_report(&adapter_desc);
    let (mut engine, _) =
        load_engine_for_session(&session_dir, false, DEFAULT_INTERACTIVE_CONCEPTS, device)?;
    let hub_dim = engine.workspace_config().dim;

    // Load optional real external sensor feature pairs (`{"source":[...],"target":[...]}`),
    // otherwise synthesize orthogonal-rotated anchor pairs from grounded concepts for calibration.
    let mut anchors = Vec::new();
    if let Some(ref jsonl_path) = embeddings_jsonl {
        #[derive(serde::Deserialize)]
        struct PairRow {
            source: Vec<f32>,
            target: Vec<f32>,
        }
        let raw = std::fs::read_to_string(jsonl_path)
            .map_err(|e| format!("read '{}': {e}", jsonl_path.display()))?;
        for line in raw.lines() {
            if line.trim().is_empty() {
                continue;
            }
            let row: PairRow = serde_json::from_str(line)
                .map_err(|e| format!("parse '{}': {e}", jsonl_path.display()))?;
            if row.target.len() == hub_dim && !row.source.is_empty() {
                anchors.push(AnchorPair {
                    source_vec: neuroaxis_core::l2_normalize(&row.source),
                    target_hub_vec: neuroaxis_core::l2_normalize(&row.target),
                    concept_id: None,
                });
            }
        }
    } else {
        for (idx, &cid) in engine.memory().concept_order().iter().take(64).enumerate() {
            let Some(emb) = engine.memory().concept_embedding(cid) else {
                continue;
            };
            if l2_norm(emb) <= 1e-4 {
                continue;
            }
            let mut src = vec![0.0f32; src_dim];
            for (j, slot) in src.iter_mut().enumerate() {
                let phase = ((idx * 31 + j * 17) as f32) * 0.013;
                *slot = emb[(j + idx) % hub_dim] * phase.cos() + emb[(j * 3 + 1) % hub_dim] * 0.25;
            }
            anchors.push(AnchorPair {
                source_vec: neuroaxis_core::l2_normalize(&src),
                target_hub_vec: emb.to_vec(),
                concept_id: Some(cid),
            });
        }
    }
    if anchors.len() < 8 {
        return Err("insufficient grounded concepts for encoder swap calibration".to_string());
    }
    let (bridge, migrated) = engine
        .hot_swap_encoder(modality.clone(), &anchors, 1e-2)
        .map_err(|e| format!("hot_swap_encoder failed: {e}"))?;
    let mut cos_sum = 0.0f32;
    for a in &anchors {
        if let Ok(proj) = bridge.project(&a.source_vec) {
            cos_sum += cosine_similarity(&proj, &a.target_hub_vec);
        }
    }
    let mean_cos = cos_sum / (anchors.len() as f32);
    println!(
        "Hot-Swap Encoder ({}): {}d -> {}d | anchors={} | fit_cos={:.4} | sdc_migrated={} | detail_bank={} | dry_run={}",
        modality,
        bridge.in_dim,
        bridge.out_dim,
        anchors.len(),
        mean_cos,
        migrated,
        engine.acoustic_detail_bank().len(),
        dry_run
    );
    if !dry_run {
        let _ = save_incremental_session(&mut engine, &session_dir, None, &WalConfig::default())
            .map_err(|e| format!("failed saving swapped encoder session: {e}"))?;
        println!("Saved updated adapter & prototypes to {}", session_dir.display());
    }
    Ok(())
}


fn resize_cifar32_chw_to_128(src_chw: &[u8], out_chw: &mut Vec<f32>) {
    let dst_size = VISION_INPUT_SIZE;
    let src_size = 32usize;
    let plane = src_size * src_size;
    let scale = (src_size as f32) / (dst_size as f32);
    for c in 0..3usize {
        let ch = &src_chw[c * plane..(c + 1) * plane];
        for y in 0..dst_size {
            let sy = ((y as f32 + 0.5) * scale - 0.5).clamp(0.0, (src_size - 1) as f32);
            let y0 = sy.floor() as usize;
            let y1 = (y0 + 1).min(src_size - 1);
            let wy = sy - (y0 as f32);
            for x in 0..dst_size {
                let sx = ((x as f32 + 0.5) * scale - 0.5).clamp(0.0, (src_size - 1) as f32);
                let x0 = sx.floor() as usize;
                let x1 = (x0 + 1).min(src_size - 1);
                let wx = sx - (x0 as f32);
                let v00 = f32::from(ch[y0 * src_size + x0]);
                let v01 = f32::from(ch[y0 * src_size + x1]);
                let v10 = f32::from(ch[y1 * src_size + x0]);
                let v11 = f32::from(ch[y1 * src_size + x1]);
                let top = v00 * (1.0 - wx) + v01 * wx;
                let bot = v10 * (1.0 - wx) + v11 * wx;
                let val = (top * (1.0 - wy) + bot * wy) / 255.0;
                out_chw.push(val);
            }
        }
    }
}


fn resolve_ground_concept_for_label(
    memory: &neuroaxis_memory::AssociativeMemory,
    label: &str,
) -> Option<neuroaxis_core::ConceptId> {
    let en = LanguageTag::en();
    let clean = label.trim().to_ascii_lowercase();
    let candidates = [
        clean.clone(),
        clean.replace('_', " "),
        clean.split('_').next().unwrap_or("").to_string(),
        clean.split('_').next_back().unwrap_or("").to_string(),
    ];
    for cand in candidates {
        if cand.is_empty() {
            continue;
        }
        if let Some(hits) = memory.lookup_lexeme(&en, &cand) {
            if let Some(&(cid, _)) = hits.first() {
                return Some(memory.canonical_id(cid));
            }
        }
    }
    None
}


pub(crate) fn run_refresh_prototypes(args: &[String]) -> Result<(), String> {
    use neuroaxis_workspace::{Esc50Dataset, SpeechCommandsDataset, semantic_drift_compensation};

    let data_root = default_data_root();
    let session_dir = parse_string_flag(args, "--session")?
        .map(PathBuf::from)
        .unwrap_or_else(|| data_root.join("sessions").join("live"));
    let do_backup = args.iter().any(|a| a == "--backup");
    let max_cifar_per_class = parse_usize_flag(args, "--max-cifar-per-class", 64)?.max(8);
    let max_speech_per_class = parse_usize_flag(args, "--max-speech-per-class", 64)?.max(8);

    if do_backup && session_dir.is_dir() {
        let backup_name = format!(
            "{}_pre_m50_refresh_backup",
            session_dir
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("live")
        );
        let backup_dir = session_dir
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(backup_name);
        if backup_dir.exists() {
            println!("[skip] Backup already exists: {}", backup_dir.display());
        } else {
            println!("Backing up '{}' -> '{}'...", session_dir.display(), backup_dir.display());
            copy_dir_recursive_simple(&session_dir, &backup_dir)?;
        }
    }

    let (device, adapter_desc) = init_gpu_device()?;
    print_hardware_report(&adapter_desc);
    let infer_dev = device.clone().without_autodiff();
    let ckpt_dir = data_root.join("checkpoints");
    let cache_dir = data_root.join("cache");
    let datasets_dir = neuroaxis_ingest::resolve_train_dir(&data_root);

    let (mut engine, resumed) =
        load_engine_for_session(&session_dir, false, DEFAULT_INTERACTIVE_CONCEPTS, device)?;
    if !resumed {
        return Err(format!(
            "no saved live session found at '{}'",
            session_dir.display()
        ));
    }
    let dim = engine.workspace_config().dim;
    let concepts_before = engine.memory().concept_count();

    // Build synset_key -> ConceptId index for exact CIFAR-100 -> WordNet alignment.
    let mut synset_to_cid: std::collections::HashMap<String, neuroaxis_core::ConceptId> =
        std::collections::HashMap::new();
    for &cid in engine.memory().concept_order() {
        if let Some(node) = engine.memory().concept(cid) {
            if let Some(ref sk) = node.synset_key {
                synset_to_cid.entry(sk.clone()).or_insert(cid);
            }
        }
    }

    // 1. Refresh Vision prototypes strictly from CIFAR-100 TRAIN split (0% COCO).
    let vis_ckpt = ckpt_dir.join(ckpt_name("vision_encoder", dim));
    let mut vision_direct = 0usize;
    let mut vision_sdc = 0usize;
    if vis_ckpt.is_file() {
        let vis_enc = NeuralVisionEncoder::new(dim, &infer_dev)
            .load_checkpoint(&vis_ckpt)
            .map_err(|e| format!("failed loading M50 vision checkpoint: {e}"))?
            .valid()
            .to_device(&infer_dev);
        let paths = ensure_datasets(&cache_dir).map_err(|e| format!("dataset check failed: {e}"))?;
        let wn = WordNetCorpus::load_from_dir(&paths.wordnet_dir)
            .map_err(|e| format!("WordNet load failed: {e}"))?;
        let cifar = Cifar100Dataset::load_from_dir(&paths.cifar100_dir)
            .map_err(|e| format!("CIFAR-100 load failed: {e}"))?;
        let cifar_keys = align_cifar100_to_wordnet(&cifar, &wn)
            .map_err(|e| format!("CIFAR-WordNet alignment failed: {e}"))?;

        let num_classes = cifar.fine_names.len();
        let mut class_sums = vec![vec![0.0_f32; dim]; num_classes];
        let mut class_counts = vec![0usize; num_classes];
        let mut batch_chw = Vec::with_capacity(64 * 3 * VISION_INPUT_SIZE * VISION_INPUT_SIZE);
        let mut batch_labels = Vec::with_capacity(64);
        let img_bytes = 3 * 32 * 32;

        for idx in 0..cifar.train.num_images {
            let cls = usize::from(cifar.train.fine_labels[idx]);
            if cls >= num_classes || class_counts[cls] >= max_cifar_per_class {
                continue;
            }
            let src = &cifar.train.pixels_chw[idx * img_bytes..(idx + 1) * img_bytes];
            resize_cifar32_chw_to_128(src, &mut batch_chw);
            batch_labels.push(cls);
            class_counts[cls] += 1;

            if batch_labels.len() == 64 {
                let embs = vis_enc
                    .forward_chw_valid(&batch_chw, batch_labels.len(), &infer_dev)
                    .map_err(|e| format!("vision batch encode failed: {e}"))?;
                for (bi, &c) in batch_labels.iter().enumerate() {
                    let row = &embs[bi * dim..(bi + 1) * dim];
                    for (dst, &val) in class_sums[c].iter_mut().zip(row.iter()) {
                        *dst += val;
                    }
                }
                batch_chw.clear();
                batch_labels.clear();
            }
        }
        if !batch_labels.is_empty() {
            let embs = vis_enc
                .forward_chw_valid(&batch_chw, batch_labels.len(), &infer_dev)
                .map_err(|e| format!("vision tail batch encode failed: {e}"))?;
            for (bi, &c) in batch_labels.iter().enumerate() {
                let row = &embs[bi * dim..(bi + 1) * dim];
                for (dst, &val) in class_sums[c].iter_mut().zip(row.iter()) {
                    *dst += val;
                }
            }
        }

        let existing_vis: std::collections::HashMap<neuroaxis_core::ConceptId, Vec<f32>> = engine
            .memory()
            .modality_prototypes_for(&ModalityId::vision())
            .into_iter()
            .collect();
        let mut direct_updates: Vec<(neuroaxis_core::ConceptId, Vec<f32>)> = Vec::new();
        let mut sdc_anchors: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();

        for cls in 0..num_classes {
            if class_counts[cls] == 0 {
                continue;
            }
            let proto = neuroaxis_core::l2_normalize(&class_sums[cls]);
            if proto.iter().any(|v| !v.is_finite()) || neuroaxis_core::l2_norm(&proto) <= 1e-4 {
                continue;
            }
            let cid_opt = cifar_keys
                .get(cls)
                .and_then(|sk| synset_to_cid.get(&sk.to_string()).copied())
                .or_else(|| resolve_ground_concept_for_label(engine.memory(), &cifar.fine_names[cls]));
            if let Some(cid) = cid_opt {
                if let Some(old_p) = existing_vis.get(&cid) {
                    if old_p.len() == dim {
                        sdc_anchors.push((old_p.clone(), proto.clone()));
                    }
                }
                direct_updates.push((cid, proto));
            }
        }

        if sdc_anchors.len() >= 4 {
            let sdc_rep = semantic_drift_compensation(
                engine.memory_mut(),
                &ModalityId::vision(),
                &sdc_anchors,
                0.35,
            )
            .map_err(|e| format!("vision SDC failed: {e}"))?;
            vision_sdc = sdc_rep.prototypes_updated;
        }
        for (cid, proto) in direct_updates {
            engine
                .memory_mut()
                .update_perceptual_embedding(cid, ModalityId::vision(), proto, false)
                .map_err(|e| format!("vision prototype update failed: {e}"))?;
            vision_direct += 1;
        }
    }

    // 2. Refresh Audio prototypes strictly from ESC-50 Folds 1..4 + SpeechCmd v2 TRAIN (0% eval).
    let aud_ckpt = ckpt_dir.join(ckpt_name("audio_encoder", dim));
    let mut audio_direct = 0usize;
    let mut audio_sdc = 0usize;
    if aud_ckpt.is_file() {
        let aud_enc = NeuralAudioEncoder::new(dim, &infer_dev)
            .load_checkpoint(&aud_ckpt)
            .map_err(|e| format!("failed loading M50 audio checkpoint: {e}"))?
            .valid()
            .to_device(&infer_dev);
        let esc = Esc50Dataset::load(&datasets_dir).ok();
        let sc = SpeechCommandsDataset::load(&datasets_dir, max_speech_per_class, 0).ok();

        let existing_aud: std::collections::HashMap<neuroaxis_core::ConceptId, Vec<f32>> = engine
            .memory()
            .modality_prototypes_for(&ModalityId::audio())
            .into_iter()
            .collect();
        let mut direct_updates: Vec<(neuroaxis_core::ConceptId, Vec<f32>)> = Vec::new();
        let mut sdc_anchors: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();

        let mut encode_audio_groups =
            |labels: &[String], samples: &[(usize, &[f32])]| -> Result<(), String> {
                let mut sums = vec![vec![0.0_f32; dim]; labels.len()];
                let mut counts = vec![0usize; labels.len()];
                let mel_len = neuroaxis_workspace::AUDIO_MEL_BANDS * neuroaxis_workspace::AUDIO_TIME_FRAMES;
                let mut batch_mel = Vec::with_capacity(128 * mel_len);
                let mut batch_cls = Vec::with_capacity(128);
                for &(cls, mel) in samples {
                    if cls >= labels.len() || mel.len() != mel_len {
                        continue;
                    }
                    batch_mel.extend_from_slice(mel);
                    batch_cls.push(cls);
                    counts[cls] += 1;
                    if batch_cls.len() == 128 {
                        let embs = aud_enc
                            .forward_mel_valid(&batch_mel, batch_cls.len(), &infer_dev)
                            .map_err(|e| format!("audio batch encode failed: {e}"))?;
                        for (bi, &c) in batch_cls.iter().enumerate() {
                            let row = &embs[bi * dim..(bi + 1) * dim];
                            for (dst, &val) in sums[c].iter_mut().zip(row.iter()) {
                                *dst += val;
                            }
                        }
                        batch_mel.clear();
                        batch_cls.clear();
                    }
                }
                if !batch_cls.is_empty() {
                    let embs = aud_enc
                        .forward_mel_valid(&batch_mel, batch_cls.len(), &infer_dev)
                        .map_err(|e| format!("audio tail encode failed: {e}"))?;
                    for (bi, &c) in batch_cls.iter().enumerate() {
                        let row = &embs[bi * dim..(bi + 1) * dim];
                        for (dst, &val) in sums[c].iter_mut().zip(row.iter()) {
                            *dst += val;
                        }
                    }
                }
                for (cls, label) in labels.iter().enumerate() {
                    if counts[cls] == 0 {
                        continue;
                    }
                    let proto = neuroaxis_core::l2_normalize(&sums[cls]);
                    if proto.iter().any(|v| !v.is_finite()) || neuroaxis_core::l2_norm(&proto) <= 1e-4 {
                        continue;
                    }
                    if let Some(cid) = resolve_ground_concept_for_label(engine.memory(), label) {
                        if let Some(old_p) = existing_aud.get(&cid) {
                            if old_p.len() == dim {
                                sdc_anchors.push((old_p.clone(), proto.clone()));
                            }
                        }
                        direct_updates.push((cid, proto));
                    }
                }
                Ok(())
            };

        if let Some(ref esc_ds) = esc {
            let refs: Vec<(usize, &[f32])> = esc_ds
                .train
                .iter()
                .map(|r| (r.target, r.mel_40x64.as_slice()))
                .collect();
            encode_audio_groups(&esc_ds.categories, &refs)?;
        }
        if let Some(ref sc_ds) = sc {
            let refs: Vec<(usize, &[f32])> = sc_ds
                .train
                .iter()
                .map(|r| (r.target, r.mel_40x64.as_slice()))
                .collect();
            encode_audio_groups(&sc_ds.categories, &refs)?;
        }

        if sdc_anchors.len() >= 4 {
            let sdc_rep = semantic_drift_compensation(
                engine.memory_mut(),
                &ModalityId::audio(),
                &sdc_anchors,
                0.35,
            )
            .map_err(|e| format!("audio SDC failed: {e}"))?;
            audio_sdc = sdc_rep.prototypes_updated;
        }
        for (cid, proto) in direct_updates {
            engine
                .memory_mut()
                .update_perceptual_embedding(cid, ModalityId::audio(), proto, false)
                .map_err(|e| format!("audio prototype update failed: {e}"))?;
            audio_direct += 1;
        }
    }

    // 3. Reset stale pre-M50 vision/audio residual adapters so M50 encoders pass cleanly.
    let mut adapters_reset = 0usize;
    for (mod_id, fname) in [
        (ModalityId::vision(), "perceptual_adapter_vision.bpk"),
        (ModalityId::audio(), "perceptual_adapter_audio.bpk"),
    ] {
        if engine.perceptual_adapters_mut().remove_modality(&mod_id) {
            adapters_reset += 1;
        }
        let stale_path = session_dir.join(fname);
        if stale_path.is_file() {
            let _ = fs::remove_file(&stale_path);
        }
    }

    engine.sync_vram_modified_rows();
    save_live_session(&engine, &session_dir)
        .map_err(|e| format!("failed saving refreshed session '{}': {e}", session_dir.display()))?;
    let concepts_after = engine.memory().concept_count();
    println!(
        "Refreshed live session '{}' ({} -> {} concepts): vision_direct={} vision_sdc={} | audio_direct={} audio_sdc={} | adapters_reset={}",
        session_dir.display(),
        concepts_before,
        concepts_after,
        vision_direct,
        vision_sdc,
        audio_direct,
        audio_sdc,
        adapters_reset
    );
    Ok(())
}

pub(crate) fn run_ingest_atomic2020(args: &[String]) -> Result<(), String> {
    use neuroaxis_grounding::{Atomic2020HydrationConfig, hydrate_atomic2020};

    let data_root = parse_string_flag(args, "--data-root")?
        .map(PathBuf::from)
        .unwrap_or_else(default_data_root);
    let session_dir = parse_string_flag(args, "--session")?
        .map(PathBuf::from)
        .unwrap_or_else(|| data_root.join("sessions").join("live"));
    let train_dir = neuroaxis_ingest::resolve_train_dir(&data_root);
    let eval_dir = neuroaxis_ingest::resolve_eval_dir(&data_root);
    let atomic_path = parse_string_flag(args, "--atomic")?
        .map(PathBuf::from)
        .unwrap_or_else(|| train_dir.join("atomic2020").join("train.tsv"));
    let max_per_kind = parse_usize_flag(args, "--max-per-kind", 12)?;
    let audit_only = args.iter().any(|a| a == "--audit-only");
    let dry_run = audit_only || args.iter().any(|a| a == "--dry-run");

    if !atomic_path.is_file() {
        return Err(format!(
            "missing ATOMIC2020 train split '{}'. Run `bash scripts/download_train_data.sh` first.",
            atomic_path.display()
        ));
    }

    let t0 = Instant::now();
    let (mut mem, _) = neuroaxis_workspace::load_live_session(&session_dir)
        .map_err(|e| format!("failed loading session '{}': {e}", session_dir.display()))?
        .ok_or_else(|| format!("no live session found at '{}'", session_dir.display()))?;

    let cfg = Atomic2020HydrationConfig {
        max_relations_per_concept_kind: max_per_kind,
        edge_weight: 0.72,
        dry_run,
    };
    let rep = hydrate_atomic2020(&mut mem, &atomic_path, Some(&eval_dir), &cfg)
        .map_err(|e| format!("ATOMIC2020 hydration failed: {e}"))?;

    println!(
        "=== Milestone 71: ATOMIC2020 Event-Causality {} ({:.2}s) ===",
        if audit_only {
            "Step-0 Audit (Read-Only)"
        } else if dry_run {
            "Dry-Run"
        } else {
            "Ingestion"
        },
        t0.elapsed().as_secs_f64()
    );
    println!(
        "  Dedup Log:   eval_items_indexed={} | ngrams={} | skipped_eval_overlap={} (piqa={}, csqa={}, arc={}) | eval_items_ingested=0",
        rep.eval_items_indexed,
        rep.eval_ngrams_indexed,
        rep.stream_stats.skipped_eval_overlap,
        rep.stream_stats.piqa_overlaps,
        rep.stream_stats.csqa_overlaps,
        rep.stream_stats.arc_overlaps
    );
    println!(
        "  Stream:      rows_seen={} | rows_emitted={} | skipped_none={} | skipped_empty={}",
        rep.stream_stats.rows_seen,
        rep.stream_stats.rows_emitted,
        rep.stream_stats.skipped_none,
        rep.stream_stats.skipped_empty
    );
    println!(
        "  Relations:   edges_added={} | conceptnet_overlap_edges={} | skipped_unmapped={} | skipped_unresolved={} | skipped_degree_cap={}",
        rep.edges_added,
        rep.conceptnet_overlap_edges,
        rep.skipped_unmapped_relation,
        rep.skipped_unresolved_concepts,
        rep.skipped_degree_cap
    );
    if !rep.edges_by_kind.is_empty() {
        let breakdown: Vec<String> = rep
            .edges_by_kind
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        println!("  By Kind:     {}", breakdown.join(", "));
    }

    if !dry_run {
        let mem_cbor = session_dir.join("memory.cbor");
        let bak_cbor = session_dir.join("memory.cbor.pre_m71.bak");
        if mem_cbor.is_file() && !bak_cbor.is_file() {
            let _ = std::fs::copy(&mem_cbor, &bak_cbor);
            println!("  Backup:      {}", bak_cbor.display());
        }
        mem.save_cbor(&mem_cbor)
            .map_err(|e| format!("failed saving updated memory '{}': {e}", mem_cbor.display()))?;
        println!("  Saved:       {} ({} concepts)", mem_cbor.display(), mem.concept_count());
    }
    Ok(())
}

/// M74: Stream Visual Genome scene-graph triples and attributes into `AssociativeMemory`
/// using bootstrapped prototype binding (zero hardcoded predicate vocabulary, zero new concepts).
pub(crate) fn run_ingest_vg(args: &[String]) -> Result<(), String> {
    use neuroaxis_grounding::{VgHydrationConfig, hydrate_visual_genome};
    use neuroaxis_ingest::load_coco_val_image_ids;
    use neuroaxis_workspace::{
        RgbImageFrame, compute_coco_val_dhashes, compute_rgb_dhash,
    };

    let data_root = parse_string_flag(args, "--data-root")?
        .map(PathBuf::from)
        .unwrap_or_else(default_data_root);
    let session_dir = parse_string_flag(args, "--session")?
        .map(PathBuf::from)
        .unwrap_or_else(|| data_root.join("sessions").join("live"));
    let train_dir = neuroaxis_ingest::resolve_train_dir(&data_root);
    let eval_dir = neuroaxis_ingest::resolve_eval_dir(&data_root);
    let vg_dir = parse_string_flag(args, "--vg-dir")?
        .map(PathBuf::from)
        .unwrap_or_else(|| train_dir.join("visual_genome"));
    let max_per_kind = parse_usize_flag(args, "--max-per-kind", 8)?;
    let min_support = parse_usize_flag(args, "--min-support", 3)?;
    let min_proto_cos = parse_f32_flag(args, "--min-proto-cos", 0.25)?;
    let max_edges = parse_usize_flag(args, "--max-edges", 50_000)?;
    let audit_only = args.iter().any(|a| a == "--audit-only");
    let dry_run = audit_only || args.iter().any(|a| a == "--dry-run");

    if !vg_dir.join("image_data.json").is_file() || !vg_dir.join("relationships.json").is_file() {
        return Err(format!(
            "missing Visual Genome JSON files in '{}'. Run `bash scripts/download_train_data.sh --vg-triples-only` first.",
            vg_dir.display()
        ));
    }

    let t0 = Instant::now();
    let coco_val_dir = eval_dir.join("coco2017").join("val2017");
    let coco_val_ids = load_coco_val_image_ids(&coco_val_dir);

    // Optional 64-bit dHash exclusion whenever raw VG image folders are present on disk.
    let mut dhash_excluded_vg_ids = std::collections::HashSet::new();
    let mut raw_vg_images_checked = 0usize;
    let vg_img_dirs = [vg_dir.join("VG_100K"), vg_dir.join("VG_100K_2")];
    if vg_img_dirs.iter().any(|d| d.is_dir()) {
        let coco_val_hashes = compute_coco_val_dhashes(&coco_val_dir);
        for img_dir in &vg_img_dirs {
            let Ok(rd) = std::fs::read_dir(img_dir) else {
                continue;
            };
            for entry in rd.flatten() {
                let p = entry.path();
                if !p.is_file() {
                    continue;
                }
                let Some(id) = p
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .and_then(|s| s.parse::<u64>().ok())
                else {
                    continue;
                };
                raw_vg_images_checked += 1;
                if let Ok(frame) = RgbImageFrame::from_file(&p) {
                    if coco_val_hashes.contains(&compute_rgb_dhash(&frame)) {
                        dhash_excluded_vg_ids.insert(id);
                    }
                }
            }
        }
    }

    let (mut mem, _) = neuroaxis_workspace::load_live_session(&session_dir)
        .map_err(|e| format!("failed loading session '{}': {e}", session_dir.display()))?
        .ok_or_else(|| format!("no live session found at '{}'", session_dir.display()))?;

    let cfg = VgHydrationConfig {
        max_relations_per_concept_kind: max_per_kind,
        min_pair_support: min_support,
        min_predicate_support: 10,
        min_proto_cos,
        max_total_edges: max_edges,
        edge_weight: 0.68,
        dry_run,
    };
    let rep = hydrate_visual_genome(
        &mut mem,
        &vg_dir,
        &coco_val_ids,
        &dhash_excluded_vg_ids,
        Some(&eval_dir),
        &cfg,
    )
    .map_err(|e| format!("Visual Genome hydration failed: {e}"))?;

    println!(
        "=== Milestone 74: Visual Genome Triple {} ({:.2}s) ===",
        if audit_only {
            "Step-0 Audit (Read-Only)"
        } else if dry_run {
            "Dry-Run"
        } else {
            "Ingestion"
        },
        t0.elapsed().as_secs_f64()
    );
    println!(
        "  COCO Dedup:  coco_val_ids={} | coco_id_overlaps={} | dhash_overlaps={} ({})",
        rep.coco_val_ids_count,
        rep.coco_id_overlaps,
        rep.dhash_overlaps,
        if raw_vg_images_checked == 0 {
            "raw VG images absent".to_string()
        } else {
            format!("checked {raw_vg_images_checked} raw VG images")
        }
    );
    println!(
        "  Eval Dedup:  eval_items_indexed={} | ngrams={} | rel_eval_overlap={} | attr_eval_overlap={}",
        rep.eval_items_indexed,
        rep.eval_ngrams_indexed,
        rep.rel_stats.skipped_eval_overlap,
        rep.attr_stats.skipped_eval_overlap
    );
    println!(
        "  Stream:      rels_seen={} rels_emitted={} (excl_coco_img={}, excl_dhash_img={}) | attrs_seen={} attrs_emitted={}",
        rep.rel_stats.relations_seen,
        rep.rel_stats.relations_emitted,
        rep.rel_stats.images_excluded_coco_id,
        rep.rel_stats.images_excluded_dhash,
        rep.attr_stats.attributes_seen,
        rep.attr_stats.attributes_emitted
    );
    println!(
        "  Prototypes:  kind_protos={} | unique_preds={} | preds_bound={} | attr_bound={:?} (cos={:.3})",
        rep.prototypes_built,
        rep.unique_predicates_seen,
        rep.predicates_bound,
        rep.attr_bound_kind,
        rep.attr_bound_cos
    );
    if !rep.top_predicate_bindings.is_empty() {
        let top: Vec<String> = rep
            .top_predicate_bindings
            .iter()
            .map(|b| format!("'{}'->{:?}(cos={:.3}, n={})", b.predicate, b.kind, b.cosine, b.occurrences))
            .collect();
        println!("  Top Bind:    {}", top.join(", "));
    }
    println!(
        "  Relations:   concepts={} -> {} | edges_added={} | overlap={} | skip_unres={} | skip_stasis_pred={} | skip_stasis_supp={} | skip_deg={} | skip_cap={}",
        rep.concepts_before,
        rep.concepts_after,
        rep.edges_added,
        rep.existing_overlap_edges,
        rep.skipped_unresolved,
        rep.skipped_stasis_predicate,
        rep.skipped_stasis_support,
        rep.skipped_degree_cap,
        rep.skipped_total_cap
    );
    if !rep.edges_by_kind.is_empty() {
        let breakdown: Vec<String> = rep
            .edges_by_kind
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        println!("  By Kind:     {}", breakdown.join(", "));
    }

    if !dry_run {
        let mem_cbor = session_dir.join("memory.cbor");
        let bak_cbor = session_dir.join("memory.cbor.pre_m74.bak");
        if mem_cbor.is_file() && !bak_cbor.is_file() {
            let _ = std::fs::copy(&mem_cbor, &bak_cbor);
            println!("  Backup:      {}", bak_cbor.display());
        }
        mem.save_cbor(&mem_cbor)
            .map_err(|e| format!("failed saving updated memory '{}': {e}", mem_cbor.display()))?;
        println!("  Saved:       {} ({} concepts)", mem_cbor.display(), mem.concept_count());
    }
    Ok(())
}

