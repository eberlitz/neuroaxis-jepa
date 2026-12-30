//! `neuroaxis-cli` train commands.

use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use burn::prelude::*;
use neuroaxis_core::{
    ConceptId, DEFAULT_CONCEPT_DIM,
    LanguageTag, PartOfSpeech, SensoryInput,
    blend_unit_vecs, l2_norm,
};
use neuroaxis_grounding::eval::{encode_concepts_matrix, query_free_text_top_k};
use neuroaxis_grounding::{
    ConceptualGroundingModel, ContextualTextConfig, ContextualTextEncoder,
    DEFAULT_INTERACTIVE_CONCEPTS, GroundingTrainConfig, SelectedLexicon,
    VISUAL_GROUNDING_IMAGE_BYTES, VisualGroundingSplit,
    encode_raw_glosses_matrix, evaluate_grounding, hydrate_grounded_memory,
    load_or_hydrate_cached_memory, train_grounding,
};
use neuroaxis_ingest::{OpenWordNetPt, SynsetKey, WordNetCorpus, ensure_wordnet30};
use neuroaxis_memory::seed_english_lexicon;
use neuroaxis_workspace::{
    ActiveInferencePolicy, AudioClassSample,
    CoAlignConfig, CognitiveEngine,
    ContextualTextTrainConfig, EncoderTrainConfig,
    Esc50Dataset, HostOutputRouterCache, JepaTrainConfig, NUM_SPECIALISTS,
    NeuralAudioEncoder, NeuralVisionEncoder, OutputRouterConfig, OutputRouterModule,
    PolicyConfig, PolicyTrainConfig,
    RimConfig, RimSpecialistBank, RimTrainConfig,
    RouterTrainConfig, VISION_INPUT_SIZE,
    WorkspaceConfig, WorkspaceModel, WorldEpisode,
    build_narrative_episodes, build_policy_training_dataset,
    build_rim_training_episodes, build_router_training_dataset,
    calibrate_contextual_text_encoder,
    evaluate_active_inference_policy,
    evaluate_output_router, evaluate_persistence_probe,
    evaluate_router_counterfactual,
    evaluate_world_model, evaluate_zero_shot_generalization,
    load_live_session,
    train_active_inference_policy, train_contextual_text_encoder,
    train_contextual_text_long_context, train_jepa_bptt,
    train_output_router, train_rim_specialists,
    zero_shot_unseen_test_frames,
};

use crate::common::*;

fn load_permissive_visual_grounding_splits(
    train_dir: &std::path::Path,
    wn: &WordNetCorpus,
    max_classes: usize,
    max_images_per_class: usize,
) -> Result<(Vec<SynsetKey>, VisualGroundingSplit, VisualGroundingSplit), String> {
    use std::collections::HashMap;
    use std::io::{BufRead, BufReader};

    let pv_root = train_dir.join("permissive_vision");
    let manifest_path = pv_root.join("manifest.jsonl");
    if !manifest_path.is_file() {
        return Ok((
            Vec::new(),
            VisualGroundingSplit::empty(),
            VisualGroundingSplit::empty(),
        ));
    }

    #[derive(serde::Deserialize)]
    struct ManifestRow {
        image: String,
        #[serde(default)]
        captions: Vec<String>,
    }

    const STOP: &[&str] = &[
        "image", "shows", "show", "photo", "picture", "view", "scene", "front", "back",
        "middle", "bottom", "top", "left", "right", "side", "close", "background", "foreground",
        "color", "colors", "white", "black", "blue", "green", "yellow", "brown", "gray", "grey",
        "red", "pink", "orange", "purple", "large", "small", "little", "long", "short", "other",
        "there", "their", "these", "those", "wearing", "holding", "standing", "sitting", "looking",
    ];

    let file = fs::File::open(&manifest_path)
        .map_err(|e| format!("failed opening '{}': {e}", manifest_path.display()))?;
    let reader = BufReader::new(file);
    let mut by_synset: HashMap<SynsetKey, Vec<PathBuf>> = HashMap::new();

    for line in reader.lines() {
        let Ok(raw) = line else { continue };
        let Ok(row) = serde_json::from_str::<ManifestRow>(raw.trim()) else {
            continue;
        };
        let Some(cap) = row.captions.first() else {
            continue;
        };
        let img_path = pv_root.join(&row.image);
        if !img_path.is_file() {
            continue;
        }
        let mut matched: Option<SynsetKey> = None;
        for tok in cap.split(|c: char| !c.is_ascii_alphabetic()) {
            if tok.len() < 3 {
                continue;
            }
            let lower = tok.to_ascii_lowercase();
            if STOP.contains(&lower.as_str()) {
                continue;
            }
            if let Some(key) = wn.primary_sense_for_pos(&lower, 'n') {
                matched = Some(key);
                break;
            }
        }
        if let Some(key) = matched {
            let bucket = by_synset.entry(key).or_default();
            if bucket.len() < max_images_per_class {
                bucket.push(img_path);
            }
        }
    }

    let mut ranked: Vec<(SynsetKey, Vec<PathBuf>)> = by_synset
        .into_iter()
        .filter(|(_, paths)| paths.len() >= 4)
        .collect();
    ranked.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.0.cmp(&b.0)));
    ranked.truncate(max_classes);

    let mut visual_keys = Vec::with_capacity(ranked.len());
    let mut train_px = Vec::new();
    let mut train_labels = Vec::new();
    let mut val_px = Vec::new();
    let mut val_labels = Vec::new();

    for (cls_idx, (key, paths)) in ranked.into_iter().enumerate() {
        let cls_u32 = cls_idx as u32;
        let mut loaded_any = false;
        for (i, path) in paths.into_iter().enumerate() {
            let Ok(frame) = neuroaxis_workspace::RgbImageFrame::from_file(&path) else {
                continue;
            };
            let w = frame.width as usize;
            let h = frame.height as usize;
            if w == 0 || h == 0 {
                continue;
            }
            let mut chw = vec![0u8; VISUAL_GROUNDING_IMAGE_BYTES];
            let plane = 32 * 32;
            for dy in 0..32usize {
                let sy = ((dy * h) / 32).min(h - 1);
                for dx in 0..32usize {
                    let sx = ((dx * w) / 32).min(w - 1);
                    let src_off = (sy * w + sx) * 3;
                    let dst = dy * 32 + dx;
                    chw[dst] = frame.rgb[src_off];
                    chw[plane + dst] = frame.rgb[src_off + 1];
                    chw[2 * plane + dst] = frame.rgb[src_off + 2];
                }
            }
            if i % 10 == 0 && i > 0 {
                val_px.extend_from_slice(&chw);
                val_labels.push(cls_u32);
            } else {
                train_px.extend_from_slice(&chw);
                train_labels.push(cls_u32);
            }
            loaded_any = true;
        }
        if loaded_any {
            visual_keys.push(key);
        }
    }

    Ok((
        visual_keys,
        VisualGroundingSplit {
            num_images: train_labels.len(),
            concept_labels: train_labels,
            pixels_chw: train_px,
        },
        VisualGroundingSplit {
            num_images: val_labels.len(),
            concept_labels: val_labels,
            pixels_chw: val_px,
        },
    ))
}

pub(crate) fn run_train_grounding(args: &[String]) -> Result<(), String> {
    let epochs = parse_usize_flag(args, "--epochs", 12)?;
    let max_concepts = parse_usize_flag(args, "--concepts", 4000)?;
    let max_vis_classes = parse_usize_flag(args, "--max-vis-classes", 128)?;
    let max_per_class = parse_usize_flag(args, "--max-per-class", 48)?;
    let data_root = default_data_root();
    let cache_dir = data_root.join("cache");
    let train_dir = neuroaxis_ingest::resolve_train_dir(&data_root);
    let out_dir = parse_string_flag(args, "--out-dir")?
        .map(PathBuf::from)
        .unwrap_or_else(|| data_root.join("checkpoints"));
    fs::create_dir_all(&out_dir)
        .map_err(|e| format!("failed creating out-dir '{}': {e}", out_dir.display()))?;
    let ckpt_path = out_dir.join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM));

    let (gpu_device, adapter_desc) = init_gpu_device()?;
    print_hardware_report(&adapter_desc);

    println!("=== Preparing Permissive Datasets (WordNet 3.0 + openWordnet-PT + permissive_vision) ===");
    println!("Cache directory: {}", cache_dir.display());
    let paths = ensure_wordnet30(&cache_dir).map_err(|e| format!("WordNet setup failed: {e}"))?;

    let wn = WordNetCorpus::load_from_dir(&paths.wordnet_dir)
        .map_err(|e| format!("WordNet parse failed: {e}"))?;
    let (visual_keys, train_split, val_split) =
        load_permissive_visual_grounding_splits(&train_dir, &wn, max_vis_classes, max_per_class)?;
    let lexicon = SelectedLexicon::build(&wn, &visual_keys, max_concepts);

    println!(
        "WordNet 3.0 parsed:   {} synsets, {} unique lemmas, {} irregular exceptions",
        wn.synsets.len(),
        wn.lemma_index.len(),
        wn.exceptions.len()
    );
    let pt_tab = train_dir.join("wordnet_pt").join("wn-data-por.tab");
    if pt_tab.is_file() {
        match OpenWordNetPt::load(&pt_tab) {
            Ok(own_pt) => println!(
                "openWordnet-PT ready: {} synsets (CC BY 4.0) from {}",
                own_pt.synset_count(),
                pt_tab.display()
            ),
            Err(e) => println!("openWordnet-PT skipped: {e}"),
        }
    }
    println!(
        "Permissive Vision:    {} train + {} val images across {} WordNet visual classes",
        train_split.num_images,
        val_split.num_images,
        visual_keys.len()
    );
    println!(
        "Subgraph:             {} visual links | {} curated concepts | {} relation edges",
        lexicon.visual_indices.len(),
        lexicon.concepts.len(),
        lexicon.relation_edges.len()
    );
    println!();

    let cfg = GroundingTrainConfig {
        dim: DEFAULT_CONCEPT_DIM,
        epochs,
        ..GroundingTrainConfig::default()
    };
    let train_device = gpu_device.clone().autodiff();
    train_device.seed(42);
    let model = ConceptualGroundingModel::new(cfg.dim, &train_device);

    println!(
        "=== Training {DEFAULT_CONCEPT_DIM}d Shared Vision + Definition Projector on GPU ({epochs} epochs) ==="
    );
    let (trained_model, _reports) =
        train_grounding(model, &lexicon, &train_split, &cfg, &train_device, |rep| {
            println!(
                "Epoch {:02}/{:02} | loss={:.4} (vis={:.4}, def={:.4}) | lr={:.5} | {:.2}s",
                rep.epoch,
                epochs,
                rep.avg_loss,
                rep.avg_vis_loss,
                rep.avg_def_loss,
                rep.learning_rate,
                rep.elapsed_secs
            );
        })
        .map_err(|e| format!("grounding training failed: {e}"))?;

    trained_model
        .save_checkpoint(&ckpt_path)
        .map_err(|e| format!("checkpoint save failed: {e}"))?;
    println!(
        "\nSaved {DEFAULT_CONCEPT_DIM}d grounding checkpoint: {}",
        ckpt_path.display()
    );

    println!("\n=== Held-Out Validation Evaluation ===");
    let metrics = evaluate_grounding(&trained_model, &lexicon, &val_split, &gpu_device)
        .map_err(|e| format!("evaluation failed: {e}"))?;
    println!(
        "Unseen Val Images ({}):               Top-1 = {:.2}% | Top-5 = {:.2}%",
        metrics.evaluated_images,
        metrics.image_top1 * 100.0,
        metrics.image_top5 * 100.0
    );
    println!(
        "Masked-Headword Raw Gloss (vis):      Top-1 = {:.2}% | Top-5 = {:.2}%",
        metrics.masked_def_100_top1 * 100.0,
        metrics.masked_def_100_top5 * 100.0
    );
    println!(
        "Masked-Headword Raw Gloss ({} all): Top-1 = {:.2}% | Top-5 = {:.2}%",
        metrics.evaluated_concepts,
        metrics.masked_def_all_top1 * 100.0,
        metrics.masked_def_all_top5 * 100.0
    );

    let infer_device = gpu_device.without_autodiff();
    let valid_model = trained_model.valid().to_device(&infer_device);
    let all_refs: Vec<&_> = lexicon.concepts.iter().collect();
    let all_vecs = encode_concepts_matrix(&valid_model, &all_refs, false, &infer_device)
        .map_err(|e| format!("all concept matrix failed: {e}"))?;

    println!("\n=== Qualitative Free-Form Definitions -> Top-5 WordNet Concepts ===");
    for query in [
        "large body of salt water",
        "dense woodland of tall trees",
        "four-legged striped wild predator cat",
        "tall fortified medieval residence with towers",
    ] {
        let top5 = query_free_text_top_k(&valid_model, query, &all_vecs, 5, &infer_device)
            .map_err(|e| format!("text query failed: {e}"))?;
        let labels: Vec<String> = top5
            .iter()
            .map(|&(idx, score)| {
                let syn = &lexicon.concepts[idx];
                format!("{}({:.2})", syn.lemmas[0], score)
            })
            .collect();
        println!("Query \"{query}\" -> [{}]", labels.join(", "));
    }

    Ok(())
}


fn build_visual_episodes_from_memory(
    memory: &neuroaxis_memory::AssociativeMemory,
    episode_len: usize,
    count: usize,
    seed: u64,
) -> Vec<WorldEpisode> {
    let dim = memory.dim();
    let total = memory.concept_count().min(128);
    let mut rng = seed.max(1);
    let mut step_rand = || -> usize {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (rng >> 32) as usize
    };

    let mut out = Vec::with_capacity(count);
    if total < 2 || episode_len < 4 {
        return out;
    }

    for ep_idx in 0..count {
        let c1 = ep_idx % total;
        let c2 = (c1 + 1 + (step_rand() % (total - 1))) % total;
        let Some(cid1) = memory.concept_id_at_row(c1) else { continue };
        let Some(cid2) = memory.concept_id_at_row(c2) else { continue };
        let (Some(emb1), Some(emb2)) =
            (memory.concept_embedding(cid1), memory.concept_embedding(cid2))
        else {
            continue;
        };

        let switch_t = if ep_idx % 4 == 0 {
            episode_len + 1
        } else {
            let min_sw = (episode_len / 3).max(4);
            let max_sw = episode_len.saturating_sub(4).max(min_sw + 1);
            min_sw + (step_rand() % (max_sw - min_sw).max(1))
        };

        let mut sensory_vecs = Vec::with_capacity(episode_len);
        let mut memory_vecs = Vec::with_capacity(episode_len);
        let mut context_targets = Vec::with_capacity(episode_len);
        let mut next_active_mask = Vec::with_capacity(episode_len.saturating_sub(1));

        for t in 0..episode_len {
            let in_second = t >= switch_t;
            let target_emb = if in_second { emb2 } else { emb1 };
            let local_t = if in_second { t - switch_t } else { t };

            let (sensory, mem) = if local_t == 0 || local_t == 1 {
                let mem_vec = if in_second && local_t == 0 {
                    blend_unit_vecs(&[(emb1, 0.75)], dim)
                } else {
                    blend_unit_vecs(&[(target_emb, 0.5)], dim)
                };
                (target_emb.to_vec(), mem_vec)
            } else {
                (vec![0.0; dim], vec![0.0; dim])
            };

            sensory_vecs.push(sensory);
            memory_vecs.push(mem);
            context_targets.push(target_emb.to_vec());
        }

        for t in 0..(episode_len - 1) {
            next_active_mask.push(l2_norm(&sensory_vecs[t + 1]) > 1e-4);
        }

        out.push(WorldEpisode {
            sensory_vecs,
            sensory_entities: Vec::new(),
            memory_vecs,
            context_targets,
            next_active_mask,
            action_conds: Vec::new(),
        });
    }

    out
}


fn resolve_noun_id(mem: &neuroaxis_memory::AssociativeMemory, word: &str) -> Result<ConceptId, String> {
    let en = LanguageTag::en();
    mem.resolve_lexeme_with_hint(&en, word, Some(PartOfSpeech::Noun))
        .first()
        .map(|&(cid, _)| cid)
        .ok_or_else(|| format!("missing grounded noun concept '{word}' in WordNet memory"))
}


pub(crate) fn run_train_jepa(args: &[String]) -> Result<(), String> {
    let core_v3 = !args.iter().any(|a| a == "--core-v2");
    let default_epochs = if core_v3 { 14 } else { 18 };
    let epochs = parse_usize_flag(args, "--epochs", default_epochs)?;
    let max_concepts = parse_usize_flag(args, "--concepts", 4000)?;
    let data_root = default_data_root();
    let cache_dir = data_root.join("cache");
    let ckpt_dir = parse_optional_path_flag(args, "--out-dir")?
        .unwrap_or_else(|| data_root.join("checkpoints"));
    let _ = std::fs::create_dir_all(&ckpt_dir);
    let grounding_ckpt = ckpt_dir.join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM));
    let ws_ckpt_path = if core_v3 {
        ckpt_dir.join(ckpt_name("workspace_jepa_v3", DEFAULT_CONCEPT_DIM))
    } else {
        ckpt_dir.join(ckpt_name("workspace_jepa", DEFAULT_CONCEPT_DIM))
    };

    if !grounding_ckpt.is_file() {
        return Err(format!(
            "missing grounding checkpoint '{}'. Run `neuroaxis-cli train grounding` first.",
            grounding_ckpt.display()
        ));
    }

    let (gpu_device, adapter_desc) = init_gpu_device()?;
    print_hardware_report(&adapter_desc);

    let paths = ensure_wordnet30(&cache_dir).map_err(|e| format!("WordNet error: {e}"))?;
    let wn = WordNetCorpus::load_from_dir(&paths.wordnet_dir)
        .map_err(|e| format!("WordNet parse failed: {e}"))?;
    let lexicon = SelectedLexicon::build(&wn, &[], max_concepts);

    let infer_device = gpu_device.clone().without_autodiff();
    let grounding_model = ConceptualGroundingModel::new(DEFAULT_CONCEPT_DIM, &infer_device)
        .load_checkpoint(&grounding_ckpt)
        .map_err(|e| format!("failed to load grounding checkpoint: {e}"))?;

    println!("=== Hydrating {DEFAULT_CONCEPT_DIM}d WordNet 3.0 Semantic Space ===");
    let mem = hydrate_grounded_memory(&grounding_model, &wn, &lexicon, None, &infer_device)
        .map_err(|e| format!("hydration failed: {e}"))?;
    println!("Hydrated {} real WordNet concepts.\n", mem.concept_count());

    let scenes: Vec<(&str, &[&str])> = vec![
        ("kitchen", &["fridge", "water"]),
        ("forest", &["tree", "river", "water"]),
        ("beach", &["ocean", "sand", "wave", "water"]),
        ("sea", &["ocean", "wave", "water"]),
        ("hospital", &["city", "person"]),
        ("city", &["hospital", "place"]),
        ("river", &["water", "forest", "tree"]),
        ("castle", &["city", "place"]),
        ("mountain", &["forest", "tree"]),
        ("plain", &["tree", "water"]),
        ("bridge", &["river", "city"]),
        ("house", &["kitchen", "fridge"]),
    ];

    let episode_len = if core_v3 { 24usize } else { 32usize };
    let train_narratives = build_narrative_episodes(
        &mem,
        &scenes,
        &["traveler", "he", "person"],
        &["walked", "entered", "went"],
        &["into", "toward", "to"],
        episode_len,
        160,
        101,
    );
    let val_narratives = build_narrative_episodes(
        &mem,
        &scenes,
        &["maria", "she"],
        &["arrived", "traveled", "entered"],
        &["at", "toward", "into"],
        episode_len,
        40,
        202,
    );

    let train_visual = build_visual_episodes_from_memory(&mem, episode_len, 160, 303);
    let val_visual = build_visual_episodes_from_memory(&mem, episode_len, 40, 404);

    let mut train_episodes = Vec::with_capacity(train_narratives.len() + train_visual.len());
    for i in 0..train_narratives.len().max(train_visual.len()) {
        if let Some(ep) = train_narratives.get(i) {
            train_episodes.push(ep.clone());
        }
        if let Some(ep) = train_visual.get(i) {
            train_episodes.push(ep.clone());
        }
    }

    let mut val_episodes = Vec::with_capacity(val_narratives.len() + val_visual.len());
    for i in 0..val_narratives.len().max(val_visual.len()) {
        if let Some(ep) = val_narratives.get(i) {
            val_episodes.push(ep.clone());
        }
        if let Some(ep) = val_visual.get(i) {
            val_episodes.push(ep.clone());
        }
    }

    let (train_episodes, val_episodes) = if core_v3 {
        let ctx_path = ckpt_dir.join(ckpt_name("contextual_text", DEFAULT_CONCEPT_DIM));
        let frozen_ctx = if ctx_path.is_file() {
            ContextualTextEncoder::new(
                &ContextualTextConfig::for_dim(DEFAULT_CONCEPT_DIM),
                &infer_device,
            )
            .load_checkpoint(&ctx_path)
            .ok()
        } else {
            None
        };
        let word_lookup = neuroaxis_workspace::build_word_embedding_lookup(&mem);
        neuroaxis_workspace::build_core_v3_episodes(
            &mem,
            train_episodes,
            val_episodes,
            frozen_ctx.as_ref(),
            Some(&word_lookup),
            &ckpt_dir,
            DEFAULT_CONCEPT_DIM,
            &infer_device,
        )
    } else {
        (train_episodes, val_episodes)
    };

    println!(
        "Constructed {} Train episodes and {} Held-Out Validation episodes (profile={}).",
        train_episodes.len(),
        val_episodes.len(),
        if core_v3 { "CoreV3 (16 slots, T=1..6)" } else { "Compact (8 slots, T=1)" }
    );

    let ws_cfg = if core_v3 {
        WorkspaceConfig::core_v3(DEFAULT_CONCEPT_DIM)
    } else {
        WorkspaceConfig::compact(DEFAULT_CONCEPT_DIM)
    };
    let train_cfg = if core_v3 {
        JepaTrainConfig {
            epochs,
            ..JepaTrainConfig::core_v3()
        }
    } else {
        JepaTrainConfig {
            epochs,
            batch_size: 16,
            chunk_len: 8,
            max_lr: 4.0e-3,
            min_lr: 4.0e-4,
            ..JepaTrainConfig::default()
        }
    };

    let train_device = gpu_device.clone().autodiff();
    train_device.seed(42);
    let raw_ws = WorkspaceModel::new(&ws_cfg, &train_device);
    println!(
        "Initialized WorkspaceModel: profile={:?} | slots={} | max_entities={} | params={}",
        raw_ws.profile(),
        raw_ws.num_slots(),
        raw_ws.max_entities(),
        raw_ws.param_count()
    );

    let (init_vp, init_vc, init_diag) =
        evaluate_world_model(&raw_ws, &ws_cfg, &val_episodes, &train_cfg, &gpu_device)
            .map_err(|e| format!("initial world-model eval failed: {e}"))?;
    println!(
        "Epoch 00/{:02} | val=(pred={:.4}, ctx={:.4}) | sigreg={:.4} disp={:.3} ol={:.4} slot_p={:.4} mh={:.4} prog={:.4} ord={:.1}% min_std={:.3} mean_std={:.3} slot_cos={:.3}",
        epochs,
        init_vp,
        init_vc,
        init_diag.sigreg_loss,
        init_diag.branch_dispersion,
        init_diag.open_loop_loss,
        init_diag.slot_pred_loss,
        init_diag.multi_horizon_loss,
        init_diag.progress_loss,
        init_diag.progress_order_acc * 100.0,
        init_diag.min_dim_std,
        init_diag.mean_dim_std,
        init_diag.mean_inter_slot_cos
    );

    println!("\n=== Training Multi-Timescale JEPA World Model (SIGReg + K-Branch + Open-Loop + Core v2 BPTT on GPU) ===");
    let (trained_ws, _reports) = train_jepa_bptt(
        raw_ws,
        &ws_cfg,
        &train_episodes,
        &val_episodes,
        &train_cfg,
        &gpu_device,
        |rep| {
            println!(
                "Epoch {:02}/{:02} | train={:.4} (pred={:.4}, ctx={:.4}) | val=(pred={:.4}, ctx={:.4}) | sig={:.4} disp={:.3} ol={:.4} slot_p={:.4} mh={:.4} prog={:.4} ord={:.1}% min_std={:.3} slot_cos={:.3} | lr={:.5} | {:.2}s",
                rep.epoch,
                epochs,
                rep.train_loss,
                rep.train_pred_loss,
                rep.train_ctx_loss,
                rep.val_pred_loss,
                rep.val_ctx_loss,
                rep.diag.sigreg_loss,
                rep.diag.branch_dispersion,
                rep.diag.open_loop_loss,
                rep.diag.slot_pred_loss,
                rep.diag.multi_horizon_loss,
                rep.diag.progress_loss,
                rep.diag.progress_order_acc * 100.0,
                rep.diag.min_dim_std,
                rep.diag.mean_inter_slot_cos,
                rep.learning_rate,
                rep.elapsed_secs
            );
        },
    )
    .map_err(|e| format!("JEPA BPTT training failed: {e}"))?;

    trained_ws
        .save_checkpoint(&ws_ckpt_path)
        .map_err(|e| format!("workspace checkpoint save failed: {e}"))?;
    println!(
        "\nSaved {DEFAULT_CONCEPT_DIM}d JEPA World Model checkpoint: {}\n",
        ws_ckpt_path.display()
    );

    // Run 30-Epoch Temporal Persistence Probes in live CognitiveEngine.
    println!("=== 30-Epoch Temporal Persistence & Context-Switch Probes (Live CognitiveEngine) ===");
    let en = LanguageTag::en();
    let kitchen_id = resolve_noun_id(&mem, "kitchen")?;
    let forest_id = resolve_noun_id(&mem, "forest")?;
    let beach_id = resolve_noun_id(&mem, "beach")?;
    let hospital_id = resolve_noun_id(&mem, "hospital")?;
    let sea_cid = resolve_noun_id(&mem, "sea")?;
    let castle_cid = resolve_noun_id(&mem, "castle")?;
    let unseen_sea_vis = mem
        .concept_embedding(sea_cid)
        .ok_or_else(|| "missing sea embedding".to_string())?
        .to_vec();
    let unseen_castle_vis = mem
        .concept_embedding(castle_cid)
        .ok_or_else(|| "missing castle embedding".to_string())?
        .to_vec();

    let mut engine1 = CognitiveEngine::new(trained_ws.clone(), mem.clone(), ws_cfg.clone(), gpu_device.clone());
    let mut follow1 = vec![
        SensoryInput::Utterance {
            lang: en.clone(),
            text: "she opened the fridge".to_string(),
        },
        SensoryInput::Utterance {
            lang: en.clone(),
            text: "she saw water".to_string(),
        },
    ];
    follow1.extend(std::iter::repeat_n(SensoryInput::Idle, 28));
    let probe1 = evaluate_persistence_probe(
        &mut engine1,
        "Narrative 1: maria entered kitchen -> 30 ticks -> forest",
        SensoryInput::Utterance {
            lang: en.clone(),
            text: "maria entered the kitchen".to_string(),
        },
        kitchen_id,
        "kitchen",
        follow1,
        Some((
            SensoryInput::Utterance {
                lang: en.clone(),
                text: "maria walked toward the forest".to_string(),
            },
            forest_id,
            "forest".to_string(),
        )),
    )
    .map_err(|e| format!("probe1 failed: {e}"))?;

    let mut engine2 = CognitiveEngine::new(trained_ws.clone(), mem.clone(), ws_cfg.clone(), gpu_device.clone());
    let mut follow2 = vec![
        SensoryInput::Utterance {
            lang: en.clone(),
            text: "she saw wave".to_string(),
        },
        SensoryInput::Utterance {
            lang: en.clone(),
            text: "she saw ocean".to_string(),
        },
    ];
    follow2.extend(std::iter::repeat_n(SensoryInput::Idle, 28));
    let probe2 = evaluate_persistence_probe(
        &mut engine2,
        "Narrative 2: traveler arrived beach -> 30 ticks -> hospital",
        SensoryInput::Utterance {
            lang: en.clone(),
            text: "the traveler arrived at the beach".to_string(),
        },
        beach_id,
        "beach",
        follow2,
        Some((
            SensoryInput::Utterance {
                lang: en,
                text: "the traveler arrived at the hospital".to_string(),
            },
            hospital_id,
            "hospital".to_string(),
        )),
    )
    .map_err(|e| format!("probe2 failed: {e}"))?;

    let mut engine3 = CognitiveEngine::new(trained_ws, mem, ws_cfg, gpu_device);
    let follow3 = vec![SensoryInput::Idle; 30];
    let probe3 = evaluate_persistence_probe(
        &mut engine3,
        "Visual: unseen CIFAR sea -> 30 Idle ticks -> unseen CIFAR castle",
        SensoryInput::VisualPrototype {
            embedding: unseen_sea_vis,
            label_hint: None,
        },
        sea_cid,
        "sea",
        follow3,
        Some((
            SensoryInput::VisualPrototype {
                embedding: unseen_castle_vis,
                label_hint: None,
            },
            castle_cid,
            "castle".to_string(),
        )),
    )
    .map_err(|e| format!("probe3 failed: {e}"))?;

    for p in [&probe1, &probe2, &probe3] {
        println!("[Probe] {} (target='{}')", p.name, p.target_label);
        println!(
            "        cos@1={:.3} | cos@10={:.3} (top5={}) | cos@20={:.3} (top5={}) | cos@30={:.3} (top5={})",
            p.cos_at_1,
            p.cos_at_10,
            p.top5_at_10,
            p.cos_at_20,
            p.top5_at_20,
            p.cos_at_30,
            p.top5_at_30
        );
        if let (Some((_, ref sw_name)), Some(sw_cos), Some(sw_t5)) =
            (&p.switch_concept, p.post_switch_cos, p.post_switch_top5)
        {
            println!("        switch->'{}': cos={:.3} (top5={})", sw_name, sw_cos, sw_t5);
        }
    }

    Ok(())
}


pub(crate) fn run_train_rim(args: &[String]) -> Result<(), String> {
    let epochs = parse_usize_flag(args, "--epochs", 20)?;
    let max_concepts = parse_usize_flag(args, "--concepts", 4000)?;
    let data_root = default_data_root();
    let cache_dir = data_root.join("cache");
    let ckpt_dir = parse_optional_path_flag(args, "--out-dir")?
        .unwrap_or_else(|| data_root.join("checkpoints"));
    let _ = std::fs::create_dir_all(&ckpt_dir);
    let grounding_ckpt = ckpt_dir.join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM));
    let rim_ckpt_path = ckpt_dir.join(ckpt_name("rim_specialists", DEFAULT_CONCEPT_DIM));

    if !grounding_ckpt.is_file() {
        return Err(format!(
            "missing grounding checkpoint '{}'. Run `neuroaxis-cli train grounding` first.",
            grounding_ckpt.display()
        ));
    }

    let (gpu_device, adapter_desc) = init_gpu_device()?;
    print_hardware_report(&adapter_desc);

    let paths = ensure_wordnet30(&cache_dir).map_err(|e| format!("WordNet error: {e}"))?;
    let wn = WordNetCorpus::load_from_dir(&paths.wordnet_dir)
        .map_err(|e| format!("WordNet parse failed: {e}"))?;
    let lexicon = SelectedLexicon::build(&wn, &[], max_concepts);

    let infer_device = gpu_device.clone().without_autodiff();
    let grounding_model = ConceptualGroundingModel::new(DEFAULT_CONCEPT_DIM, &infer_device)
        .load_checkpoint(&grounding_ckpt)
        .map_err(|e| format!("failed to load grounding checkpoint: {e}"))?;

    println!("=== Hydrating {DEFAULT_CONCEPT_DIM}d WordNet 3.0 Semantic Space ===");
    let mem = hydrate_grounded_memory(&grounding_model, &wn, &lexicon, None, &infer_device)
        .map_err(|e| format!("hydration failed: {e}"))?;
    println!("Hydrated {} real WordNet concepts.\n", mem.concept_count());

    let train_vis_flat: Vec<Vec<f32>> = (0..mem.concept_count().min(200))
        .filter_map(|i| mem.concept_id_at_row(i).and_then(|c| mem.concept_embedding(c)).map(|v| v.to_vec()))
        .collect();
    let val_vis_flat: Vec<Vec<f32>> = train_vis_flat.iter().take(60).cloned().collect();

    let train_eps = build_rim_training_episodes(&mem, Some(&train_vis_flat), 240, 16, 1101);
    let val_eps = build_rim_training_episodes(&mem, Some(&val_vis_flat), 60, 16, 2202);
    println!(
        "Constructed {} Train episodes and {} Held-Out Validation episodes for RIM competition ({NUM_SPECIALISTS} specialists, Top-2 gating).\n",
        train_eps.len(),
        val_eps.len()
    );

    let rim_cfg = RimConfig::for_dim(DEFAULT_CONCEPT_DIM);
    let train_cfg = RimTrainConfig {
        epochs,
        batch_size: 16,
        ..RimTrainConfig::default()
    };

    let train_device = gpu_device.clone().autodiff();
    train_device.seed(42);
    let raw_bank = RimSpecialistBank::new(&rim_cfg, &train_device);

    println!("=== Training 4 Competitive RIM Specialists on Strix Halo GPU ===");
    let (trained_bank, _reports) = train_rim_specialists(
        raw_bank,
        &train_eps,
        &val_eps,
        &train_cfg,
        &gpu_device,
        |rep| {
            println!(
                "Epoch {:02}/{:02} | loss={:.4} | val=(route={:.4}, write={:.4}) | val_top2={:.1}% | usage=[syn={:.0}%, vis={:.0}%, cau={:.0}%, sur={:.0}%] | lr={:.5} | {:.2}s",
                rep.epoch,
                epochs,
                rep.train_loss,
                rep.val_route_loss,
                rep.val_write_loss,
                rep.val_topk_match_rate * 100.0,
                rep.specialist_usage[0] * 100.0,
                rep.specialist_usage[1] * 100.0,
                rep.specialist_usage[2] * 100.0,
                rep.specialist_usage[3] * 100.0,
                rep.learning_rate,
                rep.elapsed_secs
            );
        },
    )
    .map_err(|e| format!("RIM specialist training failed: {e}"))?;

    trained_bank
        .save_checkpoint(&rim_ckpt_path)
        .map_err(|e| format!("RIM checkpoint save failed: {e}"))?;
    println!("\nSaved {DEFAULT_CONCEPT_DIM}d RIM Specialists checkpoint: {}\n", rim_ckpt_path.display());

    println!("=== Held-Out 4-Category Zero-Shot Concept Induction Benchmark ({DEFAULT_CONCEPT_DIM}d WordNet) ===");
    let frames = zero_shot_unseen_test_frames();
    let zs = evaluate_zero_shot_generalization(&mem, &frames)
        .map_err(|e| format!("zero-shot eval failed: {e}"))?;
    println!(
        "Unseen syntactic frames ({}): {}/{} correct ({:.1}%) | mean prototype cosine = {:.3}",
        zs.total_cases,
        zs.correct,
        zs.total_cases,
        zs.overall_accuracy * 100.0,
        zs.mean_prototype_cosine
    );
    for (cat, ok, tot) in zs.per_category {
        println!(
            "  - {:14?}: {}/{} ({:.1}%)",
            cat,
            ok,
            tot,
            (ok as f32 / tot.max(1) as f32) * 100.0
        );
    }
    if !zs.misses.is_empty() {
        println!("Misses:");
        for (frame, exp, got) in &zs.misses {
            println!("  * '{frame}': expected {exp:?}, got {got:?}");
        }
    }

    Ok(())
}


pub(crate) fn run_train_policy(args: &[String]) -> Result<(), String> {
    let epochs = parse_usize_flag(args, "--epochs", 25)?;
    let max_concepts = parse_usize_flag(args, "--concepts", 4000)?;
    let data_root = default_data_root();
    let cache_dir = data_root.join("cache");
    let ckpt_dir = parse_optional_path_flag(args, "--out-dir")?
        .unwrap_or_else(|| data_root.join("checkpoints"));
    let _ = std::fs::create_dir_all(&ckpt_dir);
    let grounding_ckpt = ckpt_dir.join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM));
    let policy_ckpt_path = ckpt_dir.join(ckpt_name("policy", DEFAULT_CONCEPT_DIM));

    let (gpu_device, adapter_desc) = init_gpu_device()?;
    print_hardware_report(&adapter_desc);

    let mem = if grounding_ckpt.is_file() {
        let paths = ensure_wordnet30(&cache_dir).map_err(|e| format!("WordNet error: {e}"))?;
        let wn = WordNetCorpus::load_from_dir(&paths.wordnet_dir)
            .map_err(|e| format!("WordNet parse failed: {e}"))?;
        let lexicon = SelectedLexicon::build(&wn, &[], max_concepts);
        let infer_device = gpu_device.clone().without_autodiff();
        let grounding_model = ConceptualGroundingModel::new(DEFAULT_CONCEPT_DIM, &infer_device)
            .load_checkpoint(&grounding_ckpt)
            .map_err(|e| format!("failed to load grounding checkpoint: {e}"))?;
        hydrate_grounded_memory(&grounding_model, &wn, &lexicon, None, &infer_device)
            .map_err(|e| format!("hydration failed: {e}"))?
    } else {
        println!(
            "grounding_{}d.bpk not found; falling back to {}d starter memory.",
            DEFAULT_CONCEPT_DIM, DEFAULT_CONCEPT_DIM
        );
        seed_english_lexicon(DEFAULT_CONCEPT_DIM)
    };

    println!(
        "Built policy training dataset atop {} concepts ({}d)...",
        mem.concept_count(),
        mem.dim()
    );
    let train_samples = build_policy_training_dataset(&mem, 1200, 101);
    let val_samples = build_policy_training_dataset(&mem, 300, 307);

    let cfg = PolicyConfig::for_dim(mem.dim());
    let train_cfg = PolicyTrainConfig {
        epochs,
        ..PolicyTrainConfig::default()
    };
    let policy = ActiveInferencePolicy::new(&cfg, &gpu_device);
    let (init_ce, init_v, init_acc) =
        evaluate_active_inference_policy(&policy, &val_samples, train_cfg.batch_size, &gpu_device)
            .map_err(|e| format!("initial policy eval failed: {e}"))?;
    println!(
        "Baseline Policy Val: ce_loss={init_ce:.4} | value_mse={init_v:.4} | acc={:.1}%\n",
        init_acc * 100.0
    );

    println!("=== Training Active Inference Policy Head on Strix Halo GPU ({epochs} epochs) ===");
    let (trained_policy, reports) = train_active_inference_policy(
        policy,
        &train_samples,
        &val_samples,
        &train_cfg,
        &gpu_device,
        |rep| {
            if rep.epoch == 1 || rep.epoch.is_multiple_of(5) || rep.epoch == epochs {
                println!(
                    "  [Epoch {:02}/{:02}] train_loss={:.4} | val_ce={:.4} | val_v={:.4} | val_acc={:.1}% | {:.3}s",
                    rep.epoch,
                    epochs,
                    rep.train_loss,
                    rep.val_policy_loss,
                    rep.val_value_loss,
                    rep.val_accuracy * 100.0,
                    rep.elapsed_secs
                );
            }
        },
    )
    .map_err(|e| format!("policy training failed: {e}"))?;

    trained_policy
        .save_checkpoint(&policy_ckpt_path)
        .map_err(|e| format!("failed saving policy checkpoint: {e}"))?;

    if let Some(last) = reports.last() {
        println!(
            "\nFinal Val Metrics: val_ce {:.4} -> {:.4} | val_v {:.4} -> {:.4} | val_acc = {:.1}%",
            init_ce,
            last.val_policy_loss,
            init_v,
            last.val_value_loss,
            last.val_accuracy * 100.0
        );
    }
    println!(
        "Saved trained Active Inference policy checkpoint: {}",
        policy_ckpt_path.display()
    );
    Ok(())
}


#[derive(Clone)]
struct Esc50Encoded {
    train: Vec<AudioClassSample>,
    test: Vec<AudioClassSample>,
    class_embs: Vec<Vec<f32>>,
}


fn encode_esc50_targets(
    grounding_model: &ConceptualGroundingModel,
    esc: &Esc50Dataset,
    device: &Device,
) -> Result<Esc50Encoded, String> {
    let dim = grounding_model.dim();
    let cat_glosses: Vec<String> = esc
        .categories
        .iter()
        .map(|c| format!("{c} sound acoustic audio"))
        .collect();
    let flat_cat = encode_raw_glosses_matrix(grounding_model, &cat_glosses, device)
        .map_err(|e| format!("ESC-50 category encoding failed: {e}"))?;
    let class_embs: Vec<Vec<f32>> = flat_cat.chunks_exact(dim).map(<[f32]>::to_vec).collect();
    let map_clips = |recs: &[neuroaxis_workspace::Esc50ClipRecord]| -> Vec<AudioClassSample> {
        recs.iter()
            .map(|r| AudioClassSample {
                mel_40x64: r.mel_40x64.clone(),
                raw_64: r.raw_64.clone(),
                class_idx: r.target,
            })
            .collect()
    };
    Ok(Esc50Encoded {
        train: map_clips(&esc.train),
        test: map_clips(&esc.test),
        class_embs,
    })
}


/// Copies an existing checkpoint into `<data_root>/checkpoints_prev/<unix_secs>_<filename>`
/// before it is overwritten (best-effort; copy errors are ignored).
fn backup_existing_checkpoint(data_root: &std::path::Path, ckpt: &std::path::Path) {
    if !ckpt.is_file() {
        return;
    }
    let Some(name) = ckpt.file_name().and_then(|n| n.to_str()) else {
        return;
    };
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let dir = data_root.join("checkpoints_prev");
    let _ = fs::create_dir_all(&dir);
    let _ = fs::copy(ckpt, dir.join(format!("{secs}_{name}")));
}

fn encode_flickr_u8_pairs(
    grounding_model: &ConceptualGroundingModel,
    recs: &[neuroaxis_workspace::FlickrImageRecord],
    device: &Device,
) -> Result<Vec<neuroaxis_workspace::VisionTextPairU8>, String> {
    let dim = grounding_model.dim();
    let mut all_caps: Vec<String> = Vec::new();
    let mut spans: Vec<(usize, usize)> = Vec::with_capacity(recs.len());
    for rec in recs {
        let start = all_caps.len();
        all_caps.extend(rec.captions.iter().cloned());
        spans.push((start, all_caps.len()));
    }
    let mut flat_embs: Vec<f32> = Vec::with_capacity(all_caps.len() * dim);
    for chunk in all_caps.chunks(1024) {
        let part = encode_raw_glosses_matrix(grounding_model, chunk, device)
            .map_err(|e| format!("Flickr30k caption encoding failed: {e}"))?;
        flat_embs.extend_from_slice(&part);
    }
    let mut out = Vec::with_capacity(recs.len());
    for (rec, (s, e)) in recs.iter().zip(spans) {
        let mut text_embs = Vec::with_capacity(e - s);
        for idx in s..e {
            let row = &flat_embs[idx * dim..(idx + 1) * dim];
            text_embs.push(row.to_vec());
        }
        out.push(neuroaxis_workspace::VisionTextPairU8 {
            rgb_u8: rec.rgb_u8.clone(),
            text_embs,
        });
    }
    Ok(out)
}


pub(crate) fn run_train_encoders(args: &[String]) -> Result<(), String> {
    use neuroaxis_ingest::{
        Esc50SourceFilter, Fsd50kManifest, load_fsd50k_vocabulary, normalize_fsd50k_label,
    };
    use neuroaxis_workspace::{
        CoAlignBatching, PermissiveVisionDataset, SpeechCommandsDataset, VisualGenomeDataset,
        coalign_multimodal_encoders_m28, compute_coco_val_dhashes, evaluate_audio_subset,
        load_fsd50k_labeled_mels, train_audio_encoder_joint, train_vision_encoder_u8,
    };

    let vision_epochs = parse_usize_flag(args, "--vision-epochs", 16)?;
    let audio_epochs = parse_usize_flag(args, "--audio-epochs", 30)?;
    let coalign_epochs = parse_usize_flag(args, "--coalign-epochs", 8)?;
    let max_vg = parse_usize_flag(args, "--max-vg", 0)?;
    let max_speech_per_class = parse_usize_flag(args, "--max-speech-per-class", 250)?;
    let max_fsd_clips = parse_usize_flag(args, "--max-fsd-clips", 16_000)?;
    let audio_only = args.iter().any(|a| a == "--audio-only");
    let vision_only = args.iter().any(|a| a == "--vision-only");
    let reuse_audio = args.iter().any(|a| a == "--reuse-audio");
    let reuse_vision = args.iter().any(|a| a == "--reuse-vision");
    let use_docci = args.iter().any(|a| a == "--docci");
    let docci_batching_raw = parse_string_flag(args, "--docci-batching")?
        .unwrap_or_else(|| "same-dataset".to_string());
    let docci_batching = match docci_batching_raw.as_str() {
        "mixed" => CoAlignBatching::Mixed,
        "same-dataset" => CoAlignBatching::SameDataset,
        other => {
            return Err(format!(
                "invalid --docci-batching '{other}': expected mixed|same-dataset"
            ));
        }
    };
    let coalign_enc_lr_override = parse_string_flag(args, "--coalign-enc-lr")?
        .map(|s| {
            s.parse::<f64>()
                .map_err(|e| format!("invalid float for --coalign-enc-lr: {e}"))
        })
        .transpose()?;
    let coalign_text_lr_override = parse_string_flag(args, "--coalign-text-lr")?
        .map(|s| {
            s.parse::<f64>()
                .map_err(|e| format!("invalid float for --coalign-text-lr: {e}"))
        })
        .transpose()?;
    let seed = parse_string_flag(args, "--seed")?
        .map(|s| {
            s.parse::<u64>()
                .map_err(|e| format!("invalid integer for --seed: {e}"))
        })
        .transpose()?
        .unwrap_or(42);
    let out_dir = parse_string_flag(args, "--out-dir")?.map(PathBuf::from);

    let data_root = default_data_root();
    let cache_dir = data_root.join("cache");
    let datasets_dir = neuroaxis_ingest::resolve_train_dir(&data_root);
    let ckpt_dir = data_root.join("checkpoints");
    let save_dir = out_dir.clone().unwrap_or_else(|| ckpt_dir.clone());
    if out_dir.is_some() {
        fs::create_dir_all(&save_dir)
            .map_err(|e| format!("failed creating --out-dir '{}': {e}", save_dir.display()))?;
    }
    let ground_ckpt = if save_dir.join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM)).is_file() {
        save_dir.join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM))
    } else {
        ckpt_dir.join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM))
    };
    let vision_ckpt = if save_dir.join(ckpt_name("vision_encoder", DEFAULT_CONCEPT_DIM)).is_file() {
        save_dir.join(ckpt_name("vision_encoder", DEFAULT_CONCEPT_DIM))
    } else {
        ckpt_dir.join(ckpt_name("vision_encoder", DEFAULT_CONCEPT_DIM))
    };
    let audio_ckpt = if save_dir.join(ckpt_name("audio_encoder", DEFAULT_CONCEPT_DIM)).is_file() {
        save_dir.join(ckpt_name("audio_encoder", DEFAULT_CONCEPT_DIM))
    } else {
        ckpt_dir.join(ckpt_name("audio_encoder", DEFAULT_CONCEPT_DIM))
    };
    let save_ground_ckpt = save_dir.join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM));
    let save_vision_ckpt = save_dir.join(ckpt_name("vision_encoder", DEFAULT_CONCEPT_DIM));
    let save_audio_ckpt = save_dir.join(ckpt_name("audio_encoder", DEFAULT_CONCEPT_DIM));

    if !ground_ckpt.is_file() {
        return Err(format!(
            "missing grounding checkpoint '{}'. Run `neuroaxis-cli train grounding` first.",
            ground_ckpt.display()
        ));
    }

    let (gpu_device, adapter_desc) = init_gpu_device()?;
    print_hardware_report(&adapter_desc);
    let infer_device = gpu_device.clone().without_autodiff();
    let mut grounding_model = ConceptualGroundingModel::new(DEFAULT_CONCEPT_DIM, &infer_device)
        .load_checkpoint(&ground_ckpt)
        .map_err(|e| format!("failed to load grounding checkpoint: {e}"))?;

    let train_device = gpu_device.clone().autodiff();

    // 1. Load permissive vision corpus (DOCCI + Open Images CC BY 2.0 + PD12M) — ZERO Flickr30k/CC3M/COCO!
    let mut docci_train: Vec<neuroaxis_workspace::FlickrImageRecord> = Vec::new();
    let (pv_opt, vis_trained_opt) = if !audio_only {
        println!(
            "=== M28/H3: Loading Permissive Vision ({VISION_INPUT_SIZE}x{VISION_INPUT_SIZE} compact u8) ==="
        );
        let t_fl = Instant::now();
        let coco_val_dir = data_root.join("eval").join("coco2017").join("val2017");
        let coco_val_hashes = compute_coco_val_dhashes(&coco_val_dir);

        if use_docci {
            let (recs, excluded) =
                PermissiveVisionDataset::load_docci_train(&datasets_dir, &coco_val_hashes)
                    .map_err(|e| format!("DOCCI train load failed: {e}"))?;
            if recs.is_empty() {
                return Err(
                    "--docci requested, but data/train/permissive_vision/ yielded 0 DOCCI train-split pairs"
                        .to_string(),
                );
            }
            println!(
                "Loaded {} DOCCI train-split pairs (coco_val_dhash_excluded={excluded}).",
                recs.len()
            );
            docci_train = recs;
        }

        let permissive = PermissiveVisionDataset::load(&datasets_dir, &coco_val_hashes)
            .map_err(|e| format!("permissive vision load failed: {e}"))?;
        if permissive.stage1.is_empty() && permissive.stage2.is_empty() {
            return Err(
                "data/train/permissive_vision/ yielded 0 permissive vision pairs".to_string(),
            );
        }
        println!(
            "Permissive vision corpus (seed={seed}): {} Stage-1 + {} Stage-2 (DOCCI) pairs.",
            permissive.stage1.len(),
            permissive.stage2.len()
        );
        let mut stage2 = permissive.stage2.clone();
        stage2.extend(permissive.stage1.iter().take(5000).cloned());
        let stage1_recs = if reuse_vision {
            Vec::new()
        } else {
            permissive.stage1
        };

        if reuse_vision {
            if !vision_ckpt.is_file() {
                return Err(format!(
                    "--reuse-vision requested, but missing vision checkpoint '{}'",
                    vision_ckpt.display()
                ));
            }
            println!(
                "Reusing frozen VisionEncoder{DEFAULT_CONCEPT_DIM}: {} (skipping Stage 1; loaded in {:.2}s, stage2_primary={}, docci={}).",
                vision_ckpt.display(),
                t_fl.elapsed().as_secs_f64(),
                stage2.len(),
                docci_train.len()
            );
            let vis_loaded = NeuralVisionEncoder::new(DEFAULT_CONCEPT_DIM, &infer_device)
                .load_checkpoint(&vision_ckpt)
                .map_err(|e| format!("failed to load vision checkpoint: {e}"))?;
            (Some(stage2), Some(vis_loaded))
        } else {
        let mut flickr_train_pairs = encode_flickr_u8_pairs(&grounding_model, &stage1_recs, &infer_device)?;
        drop(stage1_recs);
        let mut flickr_val_pairs: Vec<neuroaxis_workspace::VisionTextPairU8> = Vec::new();
        if max_vg > 0 {
            let vg_recs = VisualGenomeDataset::load(&datasets_dir, max_vg, 2, &coco_val_hashes)
                .map_err(|e| format!("Visual Genome load failed: {e}"))?;
            if !vg_recs.is_empty() {
                let vg_n = vg_recs.len();
                let vg_pairs = encode_flickr_u8_pairs(&grounding_model, &vg_recs, &infer_device)?;
                flickr_train_pairs.extend(vg_pairs);
                println!("Added {vg_n} deduplicated Visual Genome (whole + region crop) pairs.");
            }
        }
        if flickr_val_pairs.is_empty() && flickr_train_pairs.len() > 100 {
            let holdout = 1000.min(flickr_train_pairs.len() / 10);
            let split_at = flickr_train_pairs.len() - holdout;
            flickr_val_pairs = flickr_train_pairs.split_off(split_at);
        }

        println!(
            "Vision train ready in {:.2}s: corpus=permissive (permissive=true) seed={seed} stage1_pairs={} stage2_pairs={} out_dir={} (ZERO COCO val images).",
            t_fl.elapsed().as_secs_f64(),
            flickr_train_pairs.len(),
            stage2.len(),
            save_dir.display()
        );

        let vis_cfg = EncoderTrainConfig {
            epochs: vision_epochs,
            batch_size: 128,
            max_lr: 2.8e-3,
            min_lr: 2.0e-4,
            seed,
            ..EncoderTrainConfig::default()
        };
        train_device.seed(seed);
        let vis_init = NeuralVisionEncoder::new(DEFAULT_CONCEPT_DIM, &train_device);
        println!(
            "\n=== M28 Stage 1 VisionEncoder{DEFAULT_CONCEPT_DIM} on Flickr30k ({vision_epochs} epochs) ==="
        );
        let (vis_trained, _) = train_vision_encoder_u8(
            vis_init,
            &flickr_train_pairs,
            &flickr_val_pairs,
            &vis_cfg,
            &gpu_device,
            |r| {
                if r.epoch == 1 || r.epoch % 4 == 0 || r.epoch == vision_epochs {
                    println!(
                        "Vision Ep {:02}/{:02} | loss={:.4} (nce={:.4}, pred={:.4}, sig={:.4}) | flickr_val_R@1={:.1}% cos={:.3} | {:.2}s",
                        r.epoch,
                        vision_epochs,
                        r.train_loss,
                        r.train_contrastive,
                        r.train_pred_align,
                        r.train_sigreg,
                        r.val_metric_top1 * 100.0,
                        r.val_mean_pos_cos,
                        r.elapsed_secs
                    );
                }
            },
        )
        .map_err(|e| format!("M28 vision training failed: {e}"))?;
        drop(flickr_train_pairs);
        drop(flickr_val_pairs);
        if out_dir.is_none() {
            backup_existing_checkpoint(&data_root, &save_vision_ckpt);
        }
        vis_trained
            .save_checkpoint(&save_vision_ckpt)
            .map_err(|e| format!("save vision encoder failed: {e}"))?;
        if out_dir.is_none() {
            let bak_dir = data_root.join("checkpoints_pre_m41_backup");
            let _ = fs::create_dir_all(&bak_dir);
            let _ = fs::copy(
                &save_vision_ckpt,
                bak_dir.join(format!("vision_encoder_{DEFAULT_CONCEPT_DIM}d.bpk")),
            );
        }
        println!("Saved Stage 1 VisionEncoder{DEFAULT_CONCEPT_DIM}: {}", save_vision_ckpt.display());
        if vision_only {
            return Ok(());
        }
        (Some(stage2), Some(vis_trained))
        }
    } else {
        (None, None)
    };

    // 2. Load permissive FSD50K (CC0/CC BY 3.0, 0 ESC-50 IDs using eval CSV purely as exclusion filter)
    //    + Google Speech Commands v2 (35 words, speaker-disjoint internal val; test excluded)
    println!("\n=== M28/H3: Loading Permissive FSD50K + Google Speech Commands v2 ===");
    let esc_eval_csv = neuroaxis_ingest::resolve_eval_esc50_dir(&data_root)
        .join("meta")
        .join("esc50.csv");
    let filter = Esc50SourceFilter::from_csv_paths(&[esc_eval_csv])
        .map_err(|e| format!("ESC-50 exclusion filter error: {e}"))?;
    let fsd_dev_csv = datasets_dir.join("fsd50k/FSD50K.ground_truth/dev.csv");
    let fsd_vocab_csv = datasets_dir.join("fsd50k/FSD50K.ground_truth/vocabulary.csv");
    let fsd_info = datasets_dir.join("fsd50k/FSD50K.metadata/dev_clips_info_FSD50K.json");
    let fsd_audio_dir = datasets_dir.join("fsd50k/FSD50K.dev_audio");
    let vocab = load_fsd50k_vocabulary(&fsd_vocab_csv)
        .map_err(|e| format!("FSD50K vocabulary load error: {e}"))?;
    let manifest = Fsd50kManifest::load_safe(
        &fsd_dev_csv,
        fsd_info.exists().then_some(fsd_info.as_path()),
        &filter,
        true,
    )
    .map_err(|e| format!("FSD50K manifest error: {e}"))?;
    if manifest.report.shared_ids_in_kept != 0 {
        return Err("ESC-50 leakage guard failed: shared_ids_in_kept != 0".to_string());
    }
    let fsd_train_entries: Vec<_> = manifest
        .entries
        .iter()
        .filter(|e| e.split == "train")
        .cloned()
        .collect();
    let fsd_val_entries: Vec<_> = manifest
        .entries
        .iter()
        .filter(|e| e.split == "val")
        .cloned()
        .collect();
    let fsd_cache = data_root.join("cache/fsd50k_permissive_mels_40x64.bin");
    let fsd_train_raw = load_fsd50k_labeled_mels(
        &fsd_audio_dir,
        &fsd_train_entries,
        &vocab,
        max_fsd_clips,
        Some(&fsd_cache),
    )
    .map_err(|e| format!("load FSD50K train mels failed: {e}"))?;
    let fsd_val_raw = load_fsd50k_labeled_mels(
        &fsd_audio_dir,
        &fsd_val_entries,
        &vocab,
        max_fsd_clips.min(1000),
        Some(&fsd_cache),
    )
    .map_err(|e| format!("load FSD50K val mels failed: {e}"))?;
    let fsd_glosses: Vec<String> = vocab
        .iter()
        .map(|l| format!("{} sound acoustic audio", normalize_fsd50k_label(l)))
        .collect();
    let fsd_num = fsd_glosses.len();
    let fsd_flat = encode_raw_glosses_matrix(&grounding_model, &fsd_glosses, &infer_device)
        .map_err(|e| format!("FSD50K prompt encoding failed: {e}"))?;
    let fsd_embs: Vec<Vec<f32>> = fsd_flat
        .as_chunks::<DEFAULT_CONCEPT_DIM>()
        .0
        .iter()
        .map(|row| row.to_vec())
        .collect();
    let map_fsd = |recs: &[neuroaxis_workspace::Fsd50kLabeledSample]| -> Vec<AudioClassSample> {
        recs.iter()
            .filter_map(|r| {
                r.class_indices.first().map(|&cls| AudioClassSample {
                    mel_40x64: r.mel_40x64.clone(),
                    raw_64: vec![0.0; 64],
                    class_idx: cls,
                })
            })
            .collect()
    };
    let fsd_train_samples = map_fsd(&fsd_train_raw);
    let fsd_val_samples = map_fsd(&fsd_val_raw);

    let sc = SpeechCommandsDataset::load_train_val(&datasets_dir, max_speech_per_class, 20)
        .map_err(|e| format!("Speech Commands v2 load failed: {e}"))?;
    let sc_glosses: Vec<String> = sc
        .categories
        .iter()
        .map(|w| format!("spoken word {w} speech voice audio command"))
        .collect();
    let sc_flat = encode_raw_glosses_matrix(&grounding_model, &sc_glosses, &infer_device)
        .map_err(|e| format!("Speech Commands prompt encoding failed: {e}"))?;
    let sc_class_embs: Vec<Vec<f32>> = sc_flat
        .as_chunks::<DEFAULT_CONCEPT_DIM>()
        .0
        .iter()
        .map(|row| row.to_vec())
        .collect();

    let mut all_audio_glosses = fsd_glosses.clone();
    all_audio_glosses.extend(sc_glosses.iter().cloned());
    let mut all_audio_embs = fsd_embs.clone();
    all_audio_embs.extend(sc_class_embs.iter().cloned());

    let map_sc = |recs: &[neuroaxis_workspace::SpeechCommandRecord]| -> Vec<AudioClassSample> {
        recs.iter()
            .map(|r| AudioClassSample {
                mel_40x64: r.mel_40x64.clone(),
                raw_64: vec![0.0; 64],
                class_idx: fsd_num + r.target,
            })
            .collect()
    };
    let sc_train_samples = map_sc(&sc.train);
    let sc_test_samples = map_sc(&sc.test);
    println!(
        "Joint Audio ready (100% permissive): FSD50K ({} train / {} val, {} cls, shared_esc50=0) + SpeechCmd ({} train / {} speaker-disjoint val, {} cls) = {} total classes.",
        fsd_train_samples.len(),
        fsd_val_samples.len(),
        fsd_num,
        sc_train_samples.len(),
        sc_test_samples.len(),
        sc.categories.len(),
        all_audio_glosses.len()
    );

    let aud_trained = if reuse_audio && !audio_only {
        if !audio_ckpt.is_file() {
            return Err(format!(
                "--reuse-audio requested, but missing audio checkpoint '{}'",
                audio_ckpt.display()
            ));
        }
        println!("Reusing frozen AudioEncoder{DEFAULT_CONCEPT_DIM}: {}", audio_ckpt.display());
        NeuralAudioEncoder::new(DEFAULT_CONCEPT_DIM, &infer_device)
            .load_checkpoint(&audio_ckpt)
            .map_err(|e| format!("failed to load audio checkpoint: {e}"))?
    } else {
        let aud_cfg = EncoderTrainConfig {
            epochs: audio_epochs,
            batch_size: 128,
            max_lr: 2.5e-3,
            min_lr: 1.0e-4,
            temperature_inv: 32.0,
            seed,
            ..EncoderTrainConfig::default()
        };
        train_device.seed(108);
        let aud_init = NeuralAudioEncoder::new(DEFAULT_CONCEPT_DIM, &train_device);
        println!(
            "\n=== M50/H3 Stage 1 Joint BC-ResNet AudioEncoder{DEFAULT_CONCEPT_DIM} ({audio_epochs} epochs, permissive FSD50K + SpeechCmd) ==="
        );
        let (trained, _) = train_audio_encoder_joint(
            aud_init,
            &fsd_train_samples,
            &sc_train_samples,
            &fsd_val_samples,
            &sc_test_samples,
            &all_audio_embs,
            fsd_num,
            &aud_cfg,
            &gpu_device,
            |r| {
                if r.epoch == 1 || r.epoch % 2 == 0 || r.epoch == audio_epochs {
                    println!(
                        "Audio Ep {:02}/{:02} | loss={:.4} (ce={:.4}, pred={:.4}, sig={:.4}) | joint_val_Top1={:.1}% cos={:.3} | {:.2}s",
                        r.epoch,
                        audio_epochs,
                        r.train_loss,
                        r.train_contrastive,
                        r.train_pred_align,
                        r.train_sigreg,
                        r.val_metric_top1 * 100.0,
                        r.val_mean_pos_cos,
                        r.elapsed_secs
                    );
                }
            },
        )
        .map_err(|e| format!("M28 joint audio training failed: {e}"))?;
        if out_dir.is_none() {
            backup_existing_checkpoint(&data_root, &save_audio_ckpt);
        }
        trained
            .save_checkpoint(&save_audio_ckpt)
            .map_err(|e| format!("save audio encoder failed: {e}"))?;
        trained
    };

    let (e_t1, e_t5, e_cos) = evaluate_audio_subset(
        &aud_trained,
        &fsd_val_samples,
        &all_audio_embs[..fsd_num],
        0,
        &gpu_device,
    )
    .map_err(|e| format!("FSD50K val eval failed: {e}"))?;
    let (s_t1, s_t5, s_cos) = evaluate_audio_subset(
        &aud_trained,
        &sc_test_samples,
        &all_audio_embs[fsd_num..],
        fsd_num,
        &gpu_device,
    )
    .map_err(|e| format!("SpeechCmd eval failed: {e}"))?;
    println!(
        "Stage 1 Audio Internal Val (100% permissive): FSD50K val Top-1={:.2}% Top-5={:.2}% (cos={:.3}) | SpeechCmd val Top-1={:.2}% Top-5={:.2}% (cos={:.3})",
        e_t1 * 100.0,
        e_t5 * 100.0,
        e_cos,
        s_t1 * 100.0,
        s_t5 * 100.0,
        s_cos
    );
    if audio_only {
        println!("Saved BC-ResNet AudioEncoder{DEFAULT_CONCEPT_DIM}: {}", save_audio_ckpt.display());
        return Ok(());
    }
    let (Some(pv_stage2), Some(vis_trained)) = (pv_opt, vis_trained_opt) else {
        return Ok(());
    };

    // 3. Stage 2 Joint Multimodal Co-Alignment with NegCLIP Hard Negatives (ZERO COCO images!)
    if coalign_epochs > 0 {
        let mut anchor_glosses: Vec<String> = Vec::with_capacity(512);
        let mut seen_anc = std::collections::HashSet::new();
        let wordnet_dir = cache_dir.join("wordnet30");
        if wordnet_dir.is_dir() {
            if let Ok(wn) = neuroaxis_ingest::WordNetCorpus::load_from_dir(&wordnet_dir) {
                let mut keys: Vec<_> = wn.synsets.keys().copied().collect();
                keys.sort();
                let stride = (keys.len() / 420).max(1);
                for key in keys.into_iter().step_by(stride) {
                    if anchor_glosses.len() >= 420 {
                        break;
                    }
                    if let Some(syn) = wn.synsets.get(&key) {
                        let g = syn.gloss.trim();
                        if !g.is_empty() && seen_anc.insert(g.to_string()) {
                            anchor_glosses.push(g.to_string());
                        }
                    }
                }
            }
        }
        for g in &all_audio_glosses {
            if anchor_glosses.len() >= 512 {
                break;
            }
            if seen_anc.insert(g.clone()) {
                anchor_glosses.push(g.clone());
            }
        }

        let enc_lr = coalign_enc_lr_override.unwrap_or(if reuse_vision { 3.0e-4 } else { 7.5e-4 });
        let text_lr = coalign_text_lr_override.unwrap_or(if reuse_vision { 8.0e-5 } else { 2.0e-4 });
        let coalign_cfg = CoAlignConfig {
            epochs: coalign_epochs,
            batch_size: 96,
            enc_lr,
            text_lr,
            temperature_inv: 18.0,
            lambda_anchor: 1.8,
            max_anchor_drift: 0.07,
            seed,
            batching: docci_batching,
            ..CoAlignConfig::default()
        };
        println!(
            "\n=== M28 Stage 2 NegCLIP Joint Co-Alignment ({coalign_epochs} epochs, {} WordNet+Audio anchors, docci_pairs={}, batching={docci_batching_raw}, enc_lr={enc_lr:.2e}, text_lr={text_lr:.2e}, ZERO COCO) ===",
            anchor_glosses.len(),
            docci_train.len()
        );
        let empty_esc: &[neuroaxis_workspace::Esc50ClipRecord] = &[];
        let (co_def, co_vis, co_aud, co_rep) = coalign_multimodal_encoders_m28(
            grounding_model.definition.clone(),
            vis_trained.clone(),
            aud_trained.clone(),
            &pv_stage2,
            &docci_train,
            empty_esc,
            &sc.train,
            &all_audio_glosses,
            fsd_num,
            &anchor_glosses,
            &coalign_cfg,
            &gpu_device,
            |r| {
                println!(
                    "CoAlign Ep {:02}/{:02} | loss={:.4} (vis_negclip={:.4}, aud_ce={:.4}, anc={:.4}, sig={:.4}) | anchor_cos={:.4} | {:.2}s",
                    r.epoch,
                    coalign_epochs,
                    r.train_loss,
                    r.vis_con_loss,
                    r.aud_con_loss,
                    r.anchor_loss,
                    r.sigreg_loss,
                    r.anchor_cos,
                    r.elapsed_secs
                );
            },
        )
        .map_err(|e| format!("M28 NegCLIP co-alignment failed: {e}"))?;

        if co_rep.rolled_back {
            println!(
                "Anchor guard triggered rollback (final_anchor_cos={:.4}); keeping Stage 1 checkpoints.",
                co_rep.final_anchor_cos
            );
        } else {
            grounding_model.definition = co_def;
            if out_dir.is_none() {
                backup_existing_checkpoint(&data_root, &save_ground_ckpt);
                backup_existing_checkpoint(&data_root, &save_vision_ckpt);
                backup_existing_checkpoint(&data_root, &save_audio_ckpt);
            }
            grounding_model
                .save_checkpoint(&save_ground_ckpt)
                .map_err(|e| format!("save co-aligned grounding checkpoint failed: {e}"))?;
            co_vis
                .save_checkpoint(&save_vision_ckpt)
                .map_err(|e| format!("save co-aligned vision checkpoint failed: {e}"))?;
            co_aud
                .save_checkpoint(&save_audio_ckpt)
                .map_err(|e| format!("save co-aligned audio checkpoint failed: {e}"))?;

            let flat_all =
                encode_raw_glosses_matrix(&grounding_model, &all_audio_glosses, &infer_device)
                    .map_err(|e| format!("re-encode audio prompts failed: {e}"))?;
            let reenc_audio: Vec<Vec<f32>> = flat_all
                .as_chunks::<DEFAULT_CONCEPT_DIM>()
                .0
                .iter()
                .map(|row| row.to_vec())
                .collect();
            let (pe_t1, pe_t5, pe_cos) = evaluate_audio_subset(
                &co_aud,
                &fsd_val_samples,
                &reenc_audio[..fsd_num],
                0,
                &gpu_device,
            )
            .map_err(|e| format!("post-coalign FSD50K val eval failed: {e}"))?;
            let (ps_t1, ps_t5, ps_cos) = evaluate_audio_subset(
                &co_aud,
                &sc_test_samples,
                &reenc_audio[fsd_num..],
                fsd_num,
                &gpu_device,
            )
            .map_err(|e| format!("post-coalign SpeechCmd eval failed: {e}"))?;
            println!(
                "Post-CoAlign Anchor Cosine: {:.4} | Saved updated grounding + vision + audio checkpoints.",
                co_rep.final_anchor_cos
            );
            println!(
                "Post-CoAlign Internal Val Audio: FSD50K val Top-1={:.2}% Top-5={:.2}% (cos={:.3}) | SpeechCmd val Top-1={:.2}% Top-5={:.2}% (cos={:.3})",
                pe_t1 * 100.0,
                pe_t5 * 100.0,
                pe_cos,
                ps_t1 * 100.0,
                ps_t5 * 100.0,
                ps_cos
            );
        }
    }

    // Run `neuroaxis-cli eval --full` separately to score held-out eval splits (ADR-042).
    Ok(())
}


pub(crate) fn run_train_router(args: &[String]) -> Result<(), String> {
    let epochs = parse_usize_flag(args, "--epochs", 30)?;
    let max_concepts = parse_usize_flag(args, "--concepts", 4000)?;
    let train_count = parse_usize_flag(args, "--train", 2400)?;
    let val_count = parse_usize_flag(args, "--val", 480)?;

    let data_root = default_data_root();
    let cache_dir = data_root.join("cache");
    let ckpt_dir = parse_optional_path_flag(args, "--out-dir")?
        .unwrap_or_else(|| data_root.join("checkpoints"));
    let _ = std::fs::create_dir_all(&ckpt_dir);
    let ground_ckpt_staged = ckpt_dir.join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM));
    let ground_ckpt = if ground_ckpt_staged.is_file() {
        ground_ckpt_staged
    } else {
        data_root
            .join("checkpoints")
            .join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM))
    };
    if !ground_ckpt.is_file() {
        return Err(format!(
            "missing grounding checkpoint '{}'; run `neuroaxis-cli train grounding` first",
            ground_ckpt.display()
        ));
    }

    let (gpu_device, adapter_desc) = init_gpu_device()?;
    print_hardware_report(&adapter_desc);
    let (mem, _cache_hit) = load_or_hydrate_cached_memory(&cache_dir, &ground_ckpt, max_concepts, &gpu_device)
        .map_err(|e| format!("failed hydrating memory: {e}"))?;
    let dim = mem.dim();
    println!(
        "=== Training Sparse OutputRouterModule ({dim}d, train={train_count}, val={val_count}, epochs={epochs}) ==="
    );
    let (train, val) = build_router_training_dataset(&mem, train_count, val_count, 2026);
    let train_device = gpu_device.clone().autodiff();
    train_device.seed(42);

    let cfg = OutputRouterConfig::for_dim(dim);
    let module = OutputRouterModule::new(&cfg, &train_device);
    let base_eval = evaluate_output_router(&module, &val, 32, &train_device)
        .map_err(|e| format!("baseline router eval failed: {e}"))?;
    println!(
        "Baseline untrained val top-1 accuracy: {:.2}%",
        base_eval.top1_acc * 100.0
    );

    let train_cfg = RouterTrainConfig {
        epochs,
        ..RouterTrainConfig::default()
    };
    let (trained, _reports) = train_output_router(
        module,
        &train,
        &val,
        &train_cfg,
        &train_device,
        |rep| {
            if rep.epoch == 1 || rep.epoch % 5 == 0 || rep.epoch == epochs {
                println!(
                    "  [Router Epoch {:02}/{epochs:02}] loss={:.4} | val_acc={:.2}% | lr={:.2e} | {:.2}s",
                    rep.epoch,
                    rep.train_loss,
                    rep.val_acc * 100.0,
                    rep.lr,
                    rep.elapsed_secs
                );
            }
        },
    )
    .map_err(|e| format!("router training failed: {e}"))?;

    let ckpt_path = ckpt_dir.join(ckpt_name("output_router", dim));
    trained
        .save_checkpoint(&ckpt_path)
        .map_err(|e| format!("failed saving router checkpoint: {e}"))?;
    println!("Saved router checkpoint: {}", ckpt_path.display());

    let final_eval = evaluate_output_router(&trained, &val, 32, &train_device)
        .map_err(|e| format!("final router eval failed: {e}"))?;
    let host_cache = HostOutputRouterCache::load_checkpoint(&ckpt_path, dim, &gpu_device)
        .map_err(|e| format!("host cache reload failed: {e}"))?;
    let cf = evaluate_router_counterfactual(&host_cache, &val)
        .map_err(|e| format!("counterfactual router probe failed: {e}"))?;
    println!(
        "Final Val Top-1 = {:.2}% | cue_swap_flip={:.2}% (tv={:.4}, n={}) | semantic_swap_change={:.2}% (tv={:.4}, n={})",
        final_eval.top1_acc * 100.0,
        cf.cue_swap_top1_flip_rate * 100.0,
        cf.cue_swap_tv_dist,
        cf.cue_swap_samples,
        cf.semantic_swap_top1_change_rate * 100.0,
        cf.semantic_swap_tv_dist,
        cf.semantic_swap_pairs
    );
    Ok(())
}


pub(crate) fn run_train_language(args: &[String]) -> Result<(), String> {
    use neuroaxis_grounding::hydrate_openwordnet_lang;
    use neuroaxis_ingest::{OpenWordNetPt, discover_train_text_shards};
    use neuroaxis_workspace::{
        CognitiveEngine, GrammarRuleStore, L3ImmersionConfig, LanguageSelfLearner, SentenceOrder,
        SyntacticFrameLearner, load_wiki_jsonl_all, reorder_sentences, save_live_session,
    };

    let raw_lang = parse_string_flag(args, "--lang")?
        .ok_or_else(|| "missing required `--lang <TAG>` (e.g. `--lang en`, `--lang pt`, `--lang es`)".to_string())?;
    let lang_clean = raw_lang.trim().to_lowercase();
    if lang_clean.is_empty() || !lang_clean.chars().all(|c| c.is_ascii_alphanumeric() || c == '-') {
        return Err(format!("invalid language tag '{raw_lang}'"));
    }
    let lang = LanguageTag::new(lang_clean.clone());

    let corpus_override = parse_string_flag(args, "--corpus")?.map(PathBuf::from);
    let wordnet_override = parse_string_flag(args, "--wordnet")?.map(PathBuf::from);
    let session_override = parse_string_flag(args, "--session")?.map(PathBuf::from);
    let out_dir_override = parse_string_flag(args, "--out-dir")?.map(PathBuf::from);
    let max_articles = parse_usize_flag(args, "--max-articles", 2000)?.max(1);
    let starter = args.iter().any(|a| a == "--starter");
    let order_raw = parse_string_flag(args, "--order")?.unwrap_or_else(|| "default".to_string());
    let seed = parse_string_flag(args, "--seed")?
        .map(|s| {
            s.parse::<u64>()
                .map_err(|e| format!("invalid `--seed` value '{s}': {e}"))
        })
        .transpose()?
        .unwrap_or(42);
    let order = match order_raw.trim().to_lowercase().as_str() {
        "default" => SentenceOrder::Default,
        "simple-first" => SentenceOrder::SimpleFirst,
        "shuffled" => SentenceOrder::Shuffled { seed },
        other => {
            return Err(format!(
                "invalid `--order` value '{other}' (expected default|simple-first|shuffled)"
            ));
        }
    };

    let data_root = default_data_root();
    let out_dir = out_dir_override.unwrap_or_else(|| data_root.join("checkpoints"));
    let read_session_dir = session_override
        .clone()
        .unwrap_or_else(|| data_root.join("sessions").join("live"));

    let t0 = Instant::now();
    let cpu_device = Device::flex();
    let infer_device = cpu_device.clone().without_autodiff();

    // Load grounded AssociativeMemory read-only (NEVER writes to `sessions/live` unless `--session` was explicit!).
    let (mem, mem_origin) = if let Some((m, _)) = load_live_session(&read_session_dir)
        .map_err(|e| format!("failed reading session '{}': {e}", read_session_dir.display()))?
    {
        (m, format!("session:{}", read_session_dir.display()))
    } else if !starter {
        let grounding_ckpt = data_root
            .join("checkpoints")
            .join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM));
        if grounding_ckpt.is_file() {
            let (m, _) = load_or_hydrate_cached_memory(
                &data_root.join("cache"),
                &grounding_ckpt,
                DEFAULT_INTERACTIVE_CONCEPTS,
                &infer_device,
            )
            .map_err(|e| format!("cached memory hydration failed: {e}"))?;
            (m, "cached_grounding".to_string())
        } else {
            (
                seed_english_lexicon(DEFAULT_CONCEPT_DIM),
                "starter_lexicon".to_string(),
            )
        }
    } else {
        (
            seed_english_lexicon(DEFAULT_CONCEPT_DIM),
            "starter_lexicon".to_string(),
        )
    };

    let dim = mem.dim();
    let grammar_out_path = out_dir.join(format!("grammar_rules_{dim}d.json"));
    let learner_out_path = out_dir.join(format!("language_learner_{dim}d.json"));
    let frame_out_path = out_dir.join(format!("frame_learner_{dim}d.json"));

    let grammar_store = GrammarRuleStore::load_checkpoint_or_bootstrap(&grammar_out_path);
    let lang_learner = if learner_out_path.is_file() {
        LanguageSelfLearner::load_json(&learner_out_path)
            .unwrap_or_else(|_| LanguageSelfLearner::new(1.0))
    } else {
        LanguageSelfLearner::new(1.0)
    };
    let frame_learner = if frame_out_path.is_file() {
        SyntacticFrameLearner::load_json(&frame_out_path).unwrap_or_default()
    } else {
        SyntacticFrameLearner::new()
    };

    let ws_cfg = WorkspaceConfig {
        num_slots: 8,
        dim,
        memory_decay: 0.05,
        ..Default::default()
    };
    // Fresh lightweight CPU workspace ONLY for language artifact training — NEVER saves `.bpk` files!
    let ws_model = WorkspaceModel::new(&ws_cfg, &infer_device);
    let mut engine = CognitiveEngine::new(ws_model, mem, ws_cfg, cpu_device)
        .with_grammar_rules(grammar_store)
        .with_frame_learner(frame_learner);
    *engine.language_learner_mut() = lang_learner;

    // Optional OMW `.tab` lexicon hydration for `lang`.
    let mut wordnet_bound = 0usize;
    if let Some(wn_path) = wordnet_override {
        if !wn_path.is_file() {
            return Err(format!("missing --wordnet file '{}'", wn_path.display()));
        }
        let omw = OpenWordNetPt::load(&wn_path)
            .map_err(|e| format!("failed loading WordNet '{}': {e}", wn_path.display()))?;
        let rep = hydrate_openwordnet_lang(engine.memory_mut(), &omw, &lang);
        wordnet_bound = rep.pt_lemmas_bound;
    }

    // Collect training sentences from `--corpus` or automatic train-dir shard discovery (`data/train/text/*_<lang>.jsonl`).
    let mut train_sentences: Vec<String> = Vec::new();
    let mut corpus_sources: Vec<String> = Vec::new();
    if let Some(ref cp) = corpus_override {
        if !cp.is_file() {
            return Err(format!("missing --corpus file '{}'", cp.display()));
        }
        if cp.extension().and_then(|e| e.to_str()) == Some("jsonl") {
            let sents = load_wiki_jsonl_all(cp, max_articles)
                .map_err(|e| format!("failed reading JSONL corpus '{}': {e}", cp.display()))?;
            train_sentences.extend(sents);
        } else {
            let raw = fs::read_to_string(cp)
                .map_err(|e| format!("failed reading text corpus '{}': {e}", cp.display()))?;
            for seg in raw.split(['.', '!', '?', ';', '\n']) {
                let s = seg.trim();
                if s.len() >= 12 && s.len() <= 240 {
                    train_sentences.push(s.to_string());
                }
            }
        }
        corpus_sources.push(cp.display().to_string());
    } else {
        for (shard_lang, shard_path) in discover_train_text_shards(&data_root) {
            if shard_lang == lang {
                if let Ok(sents) = load_wiki_jsonl_all(&shard_path, max_articles) {
                    train_sentences.extend(sents);
                    corpus_sources.push(shard_path.display().to_string());
                }
            }
        }
    }

    if train_sentences.is_empty() {
        return Err(format!(
            "no training sentences loaded for language '{}' (checked {:?}); refusing to write empty language packs",
            lang.as_str(),
            corpus_sources
        ));
    }

    if order != SentenceOrder::Default {
        let pool_cap = train_sentences.len().min(6000);
        train_sentences.truncate(pool_cap);
        reorder_sentences(&mut train_sentences, order);
    }

    let rules_before = engine.grammar_rules().rules_for_lang(&lang).len();
    let candidates: Vec<_> = engine
        .memory()
        .concept_order()
        .iter()
        .copied()
        .filter(|&cid| !engine.memory().is_nameless(cid))
        .take(4000)
        .collect();

    let immersion_rep = if !train_sentences.is_empty() && !candidates.is_empty() {
        let corpus_cap = train_sentences.len().min(6000);
        let cfg = L3ImmersionConfig::for_lang(lang.clone());
        Some(
            engine
                .immerse_l3_corpus(
                    &lang,
                    &train_sentences[..corpus_cap],
                    &candidates,
                    &[],
                    &cfg,
                )
                .map_err(|e| format!("corpus immersion failed for '{}': {e}", lang.as_str()))?,
        )
    } else {
        None
    };

    let frame_cap = train_sentences.len().min(1500);
    let mut frame_examples = 0usize;
    let mut frame_acc = 0.0f32;
    if frame_cap > 0 {
        let sample_slice = train_sentences[..frame_cap].to_vec();
        let mut fl = engine.frame_learner().clone();
        let frep = fl.train_from_corpus(&lang, engine.memory(), &sample_slice, 5);
        frame_examples = frep.examples;
        frame_acc = frep.train_accuracy;
        engine = engine.with_frame_learner(fl);
    }

    fs::create_dir_all(&out_dir)
        .map_err(|e| format!("failed creating out-dir '{}': {e}", out_dir.display()))?;
    engine
        .grammar_rules()
        .save_json(&grammar_out_path)
        .map_err(|e| format!("failed saving grammar rules '{}': {e}", grammar_out_path.display()))?;
    engine
        .language_learner()
        .save_json(&learner_out_path)
        .map_err(|e| format!("failed saving language learner '{}': {e}", learner_out_path.display()))?;
    engine
        .frame_learner()
        .save_json(&frame_out_path)
        .map_err(|e| format!("failed saving frame learner '{}': {e}", frame_out_path.display()))?;

    if let Some(ref explicit_sess) = session_override {
        if wordnet_bound > 0 {
            save_live_session(&engine, explicit_sess)
                .map_err(|e| format!("failed saving session '{}': {e}", explicit_sess.display()))?;
        } else {
            fs::create_dir_all(explicit_sess)
                .map_err(|e| format!("failed creating session dir '{}': {e}", explicit_sess.display()))?;
            engine
                .grammar_rules()
                .save_json(&explicit_sess.join("grammar_rules.json"))
                .map_err(|e| format!("failed saving session grammar rules: {e}"))?;
            engine
                .language_learner()
                .save_json(&explicit_sess.join("language_learner.json"))
                .map_err(|e| format!("failed saving session language learner: {e}"))?;
            engine
                .frame_learner()
                .save_json(&explicit_sess.join("frame_learner.json"))
                .map_err(|e| format!("failed saving session frame learner: {e}"))?;
        }
    }

    let rules_after = engine.grammar_rules().rules_for_lang(&lang).len();
    let suffixes = engine.grammar_rules().morphology_suffixes_for(&lang);
    println!("=== M65b Modular Language Training ('{}') ===", lang.as_str());
    println!("  sentence_order:     {order:?}");
    println!("  memory_source:      {mem_origin} ({} concepts)", engine.memory().concept_count());
    println!("  corpus_sources:     {:?} ({} sentences)", corpus_sources, train_sentences.len());
    if wordnet_bound > 0 {
        println!("  wordnet_bound:      {wordnet_bound} lemmas");
    }
    if let Some(ref rep) = immersion_rep {
        println!(
            "  immersion:          cognate_pivots={} | vecmap_aligned={} | grammar=+{}/{} rules (dets={}, rels={}, neg={})",
            rep.perceptual_pivots_bound,
            rep.vecmap.total_newly_bound,
            rules_after.saturating_sub(rules_before),
            rules_after,
            rep.grammar.determiners,
            rep.grammar.positive_relation_patterns,
            rep.grammar.negation_cues
        );
    } else {
        println!("  grammar_rules:      {rules_after} rules (no matching corpus shards)");
    }
    println!(
        "  frame_learner:      {} examples (train_acc={:.1}%)",
        frame_examples,
        frame_acc * 100.0
    );
    println!("  morphology_suffixes: {:?}", suffixes);
    println!(
        "  saved_artifacts:    {}, {}, {} (zero .bpk writes; {:.2}s)",
        grammar_out_path.display(),
        learner_out_path.display(),
        frame_out_path.display(),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}


pub(crate) fn run_train_text_encoder(args: &[String]) -> Result<(), String> {
    let mut cfg = ContextualTextTrainConfig::default();
    let mut long_cfg = neuroaxis_workspace::LongContextTextTrainConfig::default();
    let mut long_context = false;
    let mut data_root = default_data_root();
    let mut out_dir_opt: Option<PathBuf> = None;
    let mut calibrate_only = false;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--calibrate-only" => calibrate_only = true,
            "--long-context" => long_context = true,
            "--epochs" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    long_cfg.epochs = v.parse().map_err(|_| format!("invalid --epochs '{v}'"))?;
                }
            }
            "--batch-size" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    long_cfg.batch_size = v.parse().map_err(|_| format!("invalid --batch-size '{v}'"))?;
                }
            }
            "--lr" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    long_cfg.lr = v.parse().map_err(|_| format!("invalid --lr '{v}'"))?;
                }
            }
            "--lambda-anchor" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    long_cfg.lambda_anchor =
                        v.parse().map_err(|_| format!("invalid --lambda-anchor '{v}'"))?;
                }
            }
            "--stage1-epochs" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.stage1_epochs = v.parse().map_err(|_| format!("invalid --stage1-epochs '{v}'"))?;
                }
            }
            "--stage2-epochs" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.stage2_epochs = v.parse().map_err(|_| format!("invalid --stage2-epochs '{v}'"))?;
                }
            }
            "--max-jepa" | "--max-wiki" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.max_wiki_sents = v.parse().map_err(|_| format!("invalid --max-wiki '{v}'"))?;
                }
            }
            "--max-vision-captions" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.max_vision_captions = v
                        .parse()
                        .map_err(|_| format!("invalid --max-vision-captions '{v}'"))?;
                }
            }
            "--out-dir" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    out_dir_opt = Some(PathBuf::from(v));
                }
            }
            "--max-gloss" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.max_glosses = v.parse().map_err(|_| format!("invalid --max-gloss '{v}'"))?;
                }
            }
            "--data-root" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    data_root = PathBuf::from(v);
                }
            }
            other => return Err(format!("unknown option for train-text-encoder: '{other}'")),
        }
        i += 1;
    }

    let device = Device::default();
    let infer_device = device.clone().without_autodiff();
    let ckpt_dir = out_dir_opt.unwrap_or_else(|| data_root.join("checkpoints"));
    fs::create_dir_all(&ckpt_dir)
        .map_err(|e| format!("failed creating out-dir '{}': {e}", ckpt_dir.display()))?;
    let datasets_root = neuroaxis_ingest::resolve_train_dir(&data_root);
    let session_dir = data_root.join("sessions").join("live");
    let memory = if let Some((mem, _)) = load_live_session(&session_dir)
        .map_err(|e| format!("failed loading live session '{}': {e}", session_dir.display()))?
    {
        println!(
            "Loaded specialized live session memory ({} concepts) for M41 text training.",
            mem.concept_count()
        );
        mem
    } else {
        let grounding_ckpt = ckpt_dir.join(ckpt_name("grounding", cfg.dim));
        let (mem, _) = load_or_hydrate_cached_memory(
            &data_root.join("cache"),
            &grounding_ckpt,
            DEFAULT_INTERACTIVE_CONCEPTS,
            &infer_device,
        )
        .map_err(|e| format!("failed hydrating cached memory: {e}"))?;
        mem
    };
    if calibrate_only {
        println!(
            "=== M41: Calibrating Plane-1 ContextualTextEncoder ({}d) on {:?} ===",
            cfg.dim, device
        );
        let meta = calibrate_contextual_text_encoder(&memory, &datasets_root, &ckpt_dir, cfg.dim, &device)
            .map_err(|e| format!("calibrate-only failed: {e}"))?;
        println!(
            "Summary: anchor_cos={:.4} | wic_thr={:.4} | wiki_calib={:.1}% | flickr_val_5way={:.1}% | ground_blend={:.2} | jepa_w={:.2}",
            meta.anchor_cos,
            meta.wic_same_threshold,
            meta.wiki_calib_acc * 100.0,
            meta.flickr_val_negclip_acc * 100.0,
            meta.sugarcrepe_ground_blend,
            meta.sugarcrepe_jepa_weight
        );
        return Ok(());
    }
    if long_context {
        println!(
            "=== M56: Additive Long-Context (128-token) ContextualTextEncoder ({}d) on {:?} ===",
            long_cfg.dim, device
        );
        let report = train_contextual_text_long_context(
            &memory,
            &datasets_root,
            &ckpt_dir,
            &long_cfg,
            &device,
        )
        .map_err(|e| format!("train-text-encoder --long-context failed: {e}"))?;
        println!(
            "\nSummary [M56]: jepa={} (cn_chains={}) | yarowsky={} | anchors={} | loss={:.4} | anchor_cos(sent={:.4}, vis={:.4}, tok={:.4}) | wic_thr={:.4} ({:.1}s)",
            report.long_jepa_samples,
            report.cn_chain_samples,
            report.long_yarowsky_triplets,
            report.anchor_samples,
            report.final_loss,
            report.anchor_sent_cos,
            report.anchor_vis_cos,
            report.anchor_tok_cos,
            report.meta.wic_same_threshold,
            report.elapsed_secs
        );
        return Ok(());
    }
    println!(
        "=== M41: Training Plane-1 ContextualTextEncoder ({}d) on {:?} ===",
        cfg.dim, device
    );
    let report = train_contextual_text_encoder(&memory, &datasets_root, &ckpt_dir, &cfg, &device)
        .map_err(|e| format!("train-text-encoder failed: {e}"))?;
    println!(
        "\nSummary: jepa_samples={} | gloss_samples={} | flickr_images={} | calib_pairs={} | s1_loss={:.4} | s2_loss={:.4} | anchor_cos={:.4} | wic_thr={:.4} ({:.1}s)",
        report.text_jepa_samples,
        report.gloss_samples,
        report.flickr_images,
        report.calib_pairs,
        report.final_s1_loss,
        report.final_s2_loss,
        report.anchor_cos,
        report.meta.wic_same_threshold,
        report.elapsed_secs
    );
    Ok(())
}


pub(crate) fn run_train_robotics(args: &[String]) -> Result<(), String> {
    use neuroaxis_workspace::{RoboticsTrainConfig, train_robotics_world_model};

    let mut cfg = RoboticsTrainConfig::default();
    let mut data_root = default_data_root();
    let mut out_dir_opt: Option<PathBuf> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--epochs" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    let n: usize = v
                        .parse()
                        .map_err(|_| format!("invalid --epochs '{v}'"))?;
                    cfg.temporal_epochs = n.max(1);
                    cfg.tactile_epochs = n.max(1);
                    cfg.jepa_epochs = (n / 2).max(2);
                }
            }
            "--data-root" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    data_root = PathBuf::from(v);
                }
            }
            "--out-dir" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    out_dir_opt = Some(PathBuf::from(v));
                }
            }
            "--core-v3" => {
                cfg.core_v3 = true;
            }
            "--jepa-only" => {
                cfg.jepa_only = true;
                cfg.temporal_epochs = 0;
                cfg.tactile_epochs = 0;
            }
            other => return Err(format!("unknown option for train-robotics: '{other}'")),
        }
        i += 1;
    }
    if cfg.jepa_only {
        cfg.jepa_epochs = cfg.jepa_epochs.max(8);
    }

    let (device, adapter_desc) = init_gpu_device()?;
    print_hardware_report(&adapter_desc);
    let infer_device = device.clone().without_autodiff();
    let ckpt_dir = out_dir_opt.unwrap_or_else(|| data_root.join("checkpoints"));
    let _ = std::fs::create_dir_all(&ckpt_dir);
    let robotics_root = data_root.join("cache").join("robotics");
    let session_dir = data_root.join("sessions").join("live");

    let memory = if let Some((mem, _)) = load_live_session(&session_dir)
        .map_err(|e| format!("failed loading live session '{}': {e}", session_dir.display()))?
    {
        println!(
            "Loaded specialized live session memory ({} concepts) for M51 robotics co-training.",
            mem.concept_count()
        );
        mem
    } else {
        let grounding_ckpt = ckpt_dir.join(ckpt_name("grounding", cfg.dim));
        let (mem, _) = load_or_hydrate_cached_memory(
            &data_root.join("cache"),
            &grounding_ckpt,
            DEFAULT_INTERACTIVE_CONCEPTS,
            &infer_device,
        )
        .map_err(|e| format!("failed hydrating cached memory: {e}"))?;
        mem
    };

    println!(
        "=== Milestone 51: Anchored Multimodal Robotics Co-Training ({}d, temporal={}ep, tactile={}ep, jepa={}ep) ===",
        cfg.dim, cfg.temporal_epochs, cfg.tactile_epochs, cfg.jepa_epochs
    );
    let rep = train_robotics_world_model(&memory, &robotics_root, &ckpt_dir, &cfg, &device)
        .map_err(|e| format!("train-robotics failed: {e}"))?;

    println!("\n=== Milestone 51 Held-Out Eval Scorecard ({:.1}s) ===", rep.elapsed_secs);
    println!(
        "  Episodes:   train={} ({} frames) | eval={} ({} frames) | tactile train={} eval={}",
        rep.train_episodes,
        rep.train_frames,
        rep.eval_episodes,
        rep.eval_frames,
        rep.tactile_train_samples,
        rep.tactile_eval_samples
    );
    println!(
        "  JEPA Pred:  dt1 {:.4} -> {:.4} (best-branch {:.4} -> {:.4}) | dt2 {:.4} -> {:.4} | dt4 {:.4} -> {:.4}",
        rep.eval_dt1_cos_before,
        rep.eval_dt1_cos_after,
        rep.eval_dt1_best_branch_cos_before,
        rep.eval_dt1_best_branch_cos_after,
        rep.eval_dt2_cos_before,
        rep.eval_dt2_cos_after,
        rep.eval_dt4_cos_before,
        rep.eval_dt4_cos_after
    );
    println!(
        "  Temporal:   video_order_acc {:.1}% -> {:.1}% | video_lang_cos {:.4} -> {:.4}",
        rep.eval_video_order_acc_before * 100.0,
        rep.eval_video_order_acc_after * 100.0,
        rep.eval_video_lang_cos_before,
        rep.eval_video_lang_cos_after
    );
    println!(
        "  Tactile:    tactile_lang_cos {:.4} -> {:.4} | quasimetric_acc {:.1}% -> {:.1}%",
        rep.eval_tactile_lang_cos_before,
        rep.eval_tactile_lang_cos_after,
        rep.eval_quasimetric_acc_before * 100.0,
        rep.eval_quasimetric_acc_after * 100.0
    );
    println!(
        "  Anchors:    core_anchor_cos {:.4} -> {:.4} (min {:.2}) | saved=(temp={}, tac={}, jepa={})",
        rep.core_anchor_cos_before,
        rep.core_anchor_cos_after,
        cfg.min_core_anchor_cos,
        rep.saved_temporal_vision,
        rep.saved_tactile_adapter,
        rep.saved_workspace_jepa
    );
    Ok(())
}


pub(crate) fn run_train_plausibility(args: &[String]) -> Result<(), String> {
    use neuroaxis_workspace::{PlausibilityTrainConfig, train_plausibility_scorer};

    let mut cfg = PlausibilityTrainConfig::default();
    let mut data_root = default_data_root();
    let mut out_dir_opt: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--epochs" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing value for --epochs".to_string())?;
                cfg.epochs = v
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --epochs '{v}': {e}"))?;
            }
            "--max-atomic2020" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing value for --max-atomic2020".to_string())?;
                cfg.max_atomic2020 = v
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --max-atomic2020 '{v}': {e}"))?;
            }
            "--max-vg" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing value for --max-vg".to_string())?;
                cfg.max_visual_genome = v
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --max-vg '{v}': {e}"))?;
            }
            "--max-common-pile" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing value for --max-common-pile".to_string())?;
                cfg.max_common_pile = v
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --max-common-pile '{v}': {e}"))?;
            }
            "--out-dir" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing value for --out-dir".to_string())?;
                out_dir_opt = Some(PathBuf::from(v));
            }
            "--data-root" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing value for --data-root".to_string())?;
                data_root = PathBuf::from(v);
            }
            other => return Err(format!("unknown option for train-plausibility: '{other}'")),
        }
        i += 1;
    }

    let (device, adapter_desc) = init_gpu_device()?;
    print_hardware_report(&adapter_desc);

    let live_session_dir = data_root.join("sessions").join("live");
    let ckpt_dir = out_dir_opt.unwrap_or_else(|| data_root.join("checkpoints"));
    let datasets_root = neuroaxis_ingest::resolve_train_dir(&data_root);
    let memory = if let Some((mem, _)) = load_live_session(&live_session_dir)
        .map_err(|e| format!("failed loading live session '{}': {e}", live_session_dir.display()))?
    {
        println!(
            "Loaded specialized live session memory ({} concepts) for M53a plausibility training.",
            mem.concept_count()
        );
        mem
    } else {
        seed_english_lexicon(cfg.dim)
    };

    println!(
        "=== Milestone 53a / H2: Permissive Leak-Free PlausibilityScorer Training ({}d, epochs={}) ===",
        cfg.dim, cfg.epochs
    );
    let rep = train_plausibility_scorer(&memory, &datasets_root, &ckpt_dir, &cfg, &device)
        .map_err(|e| format!("train-plausibility failed: {e}"))?;
    println!(
        "\n=== PlausibilityScorer Report ({:.1}s) ===",
        rep.elapsed_secs
    );
    println!(
        "  Triplets:   total={} (train={}, val={}) [vg={}, common_pile={}, wn={}, atomic={} (eval_dropped={})] | unique_texts={}",
        rep.total_triplets,
        rep.train_triplets,
        rep.val_triplets,
        rep.visual_genome_triplets,
        rep.common_pile_triplets,
        rep.wordnet_triplets,
        rep.atomic2020_triplets,
        rep.atomic2020_eval_overlaps_dropped,
        rep.unique_texts_encoded
    );
    println!(
        "  Internal:   val_2way {:.1}% -> {:.1}% | val_4way {:.1}% -> {:.1}% | final_loss={:.4}",
        rep.val_2way_acc_before * 100.0,
        rep.val_2way_acc_after * 100.0,
        rep.val_4way_acc_before * 100.0,
        rep.val_4way_acc_after * 100.0,
        rep.final_loss
    );
    Ok(())
}


/// Milestone 118: `64d` late-interaction text sense head over the frozen contextual encoder.
pub(crate) fn run_train_sense_head(args: &[String]) -> Result<(), String> {
    use neuroaxis_ingest::OpenWordNetPt;
    use neuroaxis_workspace::{SENSE_HEAD_CKPT, SenseHeadTrainConfig, train_sense_head};

    let mut cfg = SenseHeadTrainConfig::default();
    cfg.epochs = parse_usize_flag(args, "--epochs", cfg.epochs)?;
    cfg.max_dialogue_pairs =
        parse_usize_flag(args, "--max-dialogue-pairs", cfg.max_dialogue_pairs)?;
    cfg.include_pt = !args.iter().any(|a| a == "--no-pt");
    cfg.joint_backbone = args.iter().any(|a| a == "--joint-backbone");
    let data_root = parse_string_flag(args, "--data-root")?
        .map_or_else(default_data_root, PathBuf::from);
    cfg.data_root = Some(data_root.clone());
    let session_dir = data_root.join("sessions").join("live");
    let (memory, _) = load_live_session(&session_dir)
        .map_err(|e| format!("failed loading live session '{}': {e}", session_dir.display()))?
        .ok_or_else(|| {
            format!(
                "train sense-head reads word vectors from a live session; none at '{}'",
                session_dir.display()
            )
        })?;
    let wn_dir = data_root.join("cache/wordnet30");
    let wn = WordNetCorpus::load_from_dir(&wn_dir).map_err(|e| {
        format!("failed loading WordNet '{}' (fetched by `train grounding`): {e}", wn_dir.display())
    })?;
    let own_pt = if cfg.include_pt {
        let pt_tab = neuroaxis_ingest::resolve_train_dir(&data_root)
            .join("wordnet_pt/wn-data-por.tab");
        Some(OpenWordNetPt::load(&pt_tab).map_err(|e| {
            format!("failed loading verified CC-BY-4.0 '{}' (pass --no-pt to skip): {e}", pt_tab.display())
        })?)
    } else {
        None
    };
    let out_dir = parse_string_flag(args, "--out-dir")?
        .map_or_else(|| data_root.join("checkpoints_m118"), PathBuf::from);
    std::fs::create_dir_all(&out_dir)
        .map_err(|e| format!("failed creating '{}': {e}", out_dir.display()))?;
    let (device, adapter_desc) = init_gpu_device()?;
    print_hardware_report(&adapter_desc);
    println!(
        "=== M118: training {SENSE_HEAD_CKPT} ({} synsets, include_pt={}, joint_backbone={}) ===",
        wn.synsets.len(),
        cfg.include_pt,
        cfg.joint_backbone
    );
    let upstream_ckpt_dir = if out_dir.join("contextual_text_512d.bpk").is_file() {
        out_dir.clone()
    } else {
        data_root.join("checkpoints")
    };
    let rep = train_sense_head(&memory, &wn, own_pt.as_ref(), &upstream_ckpt_dir, &out_dir, &cfg, &device)
        .map_err(|e| format!("train sense-head failed: {e}"))?;
    println!(
        "Summary: gloss={} (pt={}) ctx_gloss={} ctx_sent={} dialogue={} val={} | dropped_wic=(exact={}, 5g={}) eval_overlap=({}, {}) | loss={:.4} ({:.1}s)",
        rep.train_pairs,
        rep.pt_pairs,
        rep.ctx_gloss_pairs,
        rep.ctx_sent_pairs,
        rep.dialogue_pairs,
        rep.val_pairs,
        rep.dropped_wic_exact,
        rep.dropped_wic_5gram,
        rep.wic_dev_exact_overlap,
        rep.wic_dev_5gram_overlap,
        rep.mean_loss,
        rep.elapsed_secs
    );
    for (name, v) in [
        ("mean-pooled 512d", rep.val_mean_pooled),
        ("raw MaxSim 512d", rep.val_raw_maxsim),
        ("sense head 64d", rep.val_sense_head),
    ] {
        println!("  {name:<17} R@1={:.1}% | own sense over sibling={:.1}%", v.r1 * 100.0, v.sibling_acc * 100.0);
    }
    println!(
        "Contextual WSD (val_keys n={}): 512d={:.1}% | 64d={:.1}% | blend={:.1}% (alpha={:.2}) | align=(mean512={:.5}, std512={:.5}, mean64={:.5}, std64={:.5})",
        rep.ctx_align.val_pairs,
        rep.ctx_align.wsd_acc_512d * 100.0,
        rep.ctx_align.wsd_acc_64d * 100.0,
        rep.ctx_align.wsd_acc_blend * 100.0,
        rep.ctx_align.best_alpha,
        rep.ctx_align.mean_512,
        rep.ctx_align.std_512,
        rep.ctx_align.mean_64,
        rep.ctx_align.std_64,
    );
    if let Some(rc) = rep.rrf_calib {
        println!(
            "RRF Calibration (oasst1 short n={}, long n={}): dense(sR1={:.1}%, sR5={:.1}%, lR5={:.1}%) -> best(w_d={:.2}, w_tri={:.2}, w_ms={:.2} | sR1={:.1}%, sR5={:.1}%, lR5={:.1}%)",
            rc.short_queries,
            rc.long_queries,
            rc.dense_short_r1 * 100.0,
            rc.dense_short_r5 * 100.0,
            rc.dense_long_r5 * 100.0,
            rc.best_w_dense,
            rc.best_w_trigram,
            rc.best_w_maxsim,
            rc.best_short_r1 * 100.0,
            rc.best_short_r5 * 100.0,
            rc.best_long_r5 * 100.0,
        );
    }
    println!("Saved {} (opt-in: copy it into data/checkpoints/ to enable)", out_dir.join(SENSE_HEAD_CKPT).display());
    Ok(())
}

pub(crate) fn run_train_jepa_geom_cli(args: &[String]) -> Result<(), String> {
    let data_root = parse_optional_path_flag(args, "--data-root")?.unwrap_or_else(default_data_root);
    let epochs = parse_usize_flag(args, "--epochs", 12)?;
    let batch_size = parse_usize_flag(args, "--batch-size", 32)?;
    let lr = parse_f32_flag(args, "--lr", 1.2e-4)? as f64;
    let seed = parse_usize_flag(args, "--seed", 59)? as u64;
    let ckpt_dir = parse_optional_path_flag(args, "--out-dir")?
        .unwrap_or_else(|| data_root.join("checkpoints"));
    let _ = std::fs::create_dir_all(&ckpt_dir);
    let robotics_root = data_root.join("cache").join("robotics");
    let session_dir = data_root.join("sessions").join("live");

    let (device, desc) = init_gpu_device()?;
    let infer_device = device.clone().without_autodiff();
    let memory = if let Some((mem, _)) = load_live_session(&session_dir)
        .map_err(|e| format!("failed loading live session '{}': {e}", session_dir.display()))?
    {
        println!(
            "Loaded specialized live session memory ({} concepts) for M59 core anchoring.",
            mem.concept_count()
        );
        mem
    } else {
        let grounding_ckpt = ckpt_dir.join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM));
        let (mem, _) = load_or_hydrate_cached_memory(
            &data_root.join("cache"),
            &grounding_ckpt,
            DEFAULT_INTERACTIVE_CONCEPTS,
            &infer_device,
        )
        .map_err(|e| format!("failed hydrating cached memory: {e}"))?;
        mem
    };

    println!("=== M59 Causal-Geometric Core v3 + StasisGate Training (train-jepa-geom) ===");
    println!("Active Device:   {desc}");
    println!(
        "Config:          epochs={epochs} | batch_size={batch_size} | lr={lr:.1e} | seed={seed} | data_root={}",
        data_root.display()
    );

    let cfg = neuroaxis_workspace::M59TrainConfig {
        epochs,
        batch_size,
        lr,
        seed,
        ..neuroaxis_workspace::M59TrainConfig::default()
    };
    let report = neuroaxis_workspace::train_m59_causal_geometric(
        &memory,
        &robotics_root,
        &ckpt_dir,
        &cfg,
        &device,
    )
    .map_err(|e| format!("train-jepa-geom failed: {e}"))?;
    println!(
        "=== M59 Training Summary ===\n  epochs={} | elapsed={:.1}s | core_anchor_cos={:.4} (gate >= {:.2}) | saved_core_v3={} | saved_stasis_gate={} | rolled_back={}\n  final_loss={:.4} | final_stasis_loss={:.4}",
        report.epochs,
        report.elapsed_secs,
        report.core_anchor_cos,
        cfg.min_core_anchor_cos,
        report.saved_core_v3,
        report.saved_stasis_gate,
        report.rolled_back,
        report.final_loss,
        report.final_stasis_loss,
    );
    if report.saved_core_v3 {
        let core_path = ckpt_dir.join(ckpt_name("workspace_jepa_v3", DEFAULT_CONCEPT_DIM));
        if let Ok(core_mtime) = std::fs::metadata(&core_path).and_then(|m| m.modified()) {
            let downstream = [
                "rim_specialists",
                "policy",
                "tactile_adapter",
                "discourse_director",
                "output_router",
            ];
            let stale: Vec<String> = downstream
                .iter()
                .filter_map(|base| {
                    let p = ckpt_dir.join(ckpt_name(base, DEFAULT_CONCEPT_DIM));
                    let mt = std::fs::metadata(&p).and_then(|m| m.modified()).ok()?;
                    if mt < core_mtime {
                        p.file_name().map(|n| n.to_string_lossy().to_string())
                    } else {
                        None
                    }
                })
                .collect();
            if !stale.is_empty() {
                eprintln!(
                    "[WARNING] '{}' was updated — resync older downstream Stage 2/3 checkpoints: {}",
                    core_path.display(),
                    stale.join(", ")
                );
            }
        }
    }
    Ok(())
}


pub(crate) fn run_train_vision_bind_cli(args: &[String]) -> Result<(), String> {
    let data_root = parse_optional_path_flag(args, "--data-root")?.unwrap_or_else(default_data_root);
    let checkpoints_dir = parse_optional_path_flag(args, "--checkpoints-dir")?;
    let epochs = parse_usize_flag(args, "--epochs", 22)?;
    let batch_size = parse_usize_flag(args, "--batch-size", 32)?;
    let lr = parse_f32_flag(args, "--lr", 7.5e-4)? as f64;
    let max_flickr = parse_usize_flag(args, "--max-flickr", 5000)?;
    let seed = parse_usize_flag(args, "--seed", 60)? as u64;

    let live_session = neuroaxis_workspace::load_live_session(&data_root.join("sessions").join("live"))
        .ok()
        .flatten();
    let word_lookup = live_session
        .as_ref()
        .map(|(mem, _)| neuroaxis_workspace::build_word_embedding_lookup(mem));
    let word_pos = live_session
        .as_ref()
        .map(|(mem, _)| neuroaxis_workspace::build_word_pos_map(mem));
    let (device, desc) = init_gpu_device()?;
    println!("=== M60 Active Foveated Vision + MotionGatedCanvas + SlotAttention Training (train-vision-bind) ===");
    println!("Active Device:   {desc}");
    println!(
        "Config:          epochs={epochs} | batch_size={batch_size} | lr={lr:.1e} | max_flickr={max_flickr} | seed={seed} | words={} | word_pos={} | data_root={} | checkpoints_dir={}",
        word_lookup.as_ref().map(|m| m.len()).unwrap_or(0),
        word_pos.as_ref().map(|m| m.len()).unwrap_or(0),
        data_root.display(),
        checkpoints_dir
            .as_deref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "<data_root>/checkpoints".to_string())
    );

    let cfg = neuroaxis_workspace::M60TrainConfig {
        epochs,
        batch_size,
        lr,
        max_vision_samples: max_flickr,
        seed,
        checkpoints_dir,
        word_lookup,
        word_pos,
        ..neuroaxis_workspace::M60TrainConfig::default()
    };
    let report = neuroaxis_workspace::train_m60_vision_bind(&data_root, &cfg, &device)
        .map_err(|e| format!("train-vision-bind failed: {e}"))?;
    println!(
        "=== M60 Training Summary ===\n  epochs={} | elapsed={:.1}s | pooled_anchor_cos={:.4} (gate >= 0.95) | saved_vision_bind={}\n  final_slot_loss={:.4} | final_fovea_loss={:.4} | final_canvas_loss={:.4}",
        report.epochs,
        report.elapsed_secs,
        report.pooled_anchor_cos,
        report.saved_vision_bind,
        report.final_slot_loss,
        report.final_fovea_loss,
        report.final_canvas_loss,
    );
    Ok(())
}


pub(crate) fn run_train_speech_stream_cli(args: &[String]) -> Result<(), String> {
    let mut cfg = neuroaxis_workspace::SpeechStreamTrainConfig::default();
    let mut data_root = default_data_root();
    let mut out_dir_opt: Option<PathBuf> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--epochs" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.epochs = v.parse().map_err(|_| format!("invalid --epochs '{v}'"))?;
                }
            }
            "--batch-size" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.batch_size = v.parse().map_err(|_| format!("invalid --batch-size '{v}'"))?;
                }
            }
            "--lr" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.lr = v.parse().map_err(|_| format!("invalid --lr '{v}'"))?;
                }
            }
            "--data-root" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    data_root = PathBuf::from(v);
                }
            }
            "--out-dir" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    out_dir_opt = Some(PathBuf::from(v));
                }
            }
            other => return Err(format!("unknown option for `train speech-stream`: '{other}'")),
        }
        i += 1;
    }
    let (device, dtype_label, adapter_desc) = init_training_gpu()?;
    print_hardware_report(&adapter_desc);
    let infer_dev = device.clone().without_autodiff();
    let ckpt_dir = out_dir_opt.unwrap_or_else(|| data_root.join("checkpoints"));
    let _ = std::fs::create_dir_all(&ckpt_dir);
    let datasets_root = neuroaxis_ingest::resolve_train_dir(&data_root);
    let session_dir = data_root.join("sessions").join("live");
    let memory = if let Some((mem, _)) = load_live_session(&session_dir)
        .map_err(|e| format!("failed loading live session: {e}"))?
    {
        mem
    } else {
        let grounding_ckpt = ckpt_dir.join(ckpt_name("grounding", cfg.dim));
        let (mem, _) = load_or_hydrate_cached_memory(
            &data_root.join("cache"),
            &grounding_ckpt,
            DEFAULT_INTERACTIVE_CONCEPTS,
            &infer_dev,
        )
        .map_err(|e| format!("failed hydrating memory: {e}"))?;
        mem
    };
    println!(
        "=== M64: Training Streaming FastConformer-CTC Speech Encoder (dtype={dtype_label}, optim={}, epochs={}) on {:?} ===",
        cfg.optimizer.as_str(),
        cfg.epochs,
        device
    );
    let rep = neuroaxis_workspace::train_streaming_speech_encoder(
        &memory,
        &datasets_root,
        &ckpt_dir,
        &cfg,
        &device,
    )
    .map_err(|e| format!("train speech-stream failed: {e}"))?;
    println!(
        "\nSummary [M64 SpeechStream]: samples={} | ctc={:.4} sem={:.4} | best_val_cer={:.3} best_val_cos={:.3} ({:.1}s)",
        rep.total_samples,
        rep.final_ctc_loss,
        rep.final_sem_loss,
        rep.best_val_cer,
        rep.best_val_sem_cos,
        rep.elapsed_secs
    );
    Ok(())
}


pub(crate) fn run_train_neural_voice_cli(args: &[String]) -> Result<(), String> {
    let mut cfg = neuroaxis_workspace::NeuralVoiceTrainConfig::default();
    let mut exp_cfg = neuroaxis_workspace::ExpressiveVoiceTrainConfig::default();
    let mut spk_cfg = neuroaxis_workspace::SpeakerVoiceTrainConfig::default();
    let mut expressive = false;
    let mut speaker = false;
    let mut out_dir: Option<PathBuf> = None;
    let mut data_root = default_data_root();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--expressive" => expressive = true,
            "--speaker" => speaker = true,
            "--speaker-dropout" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    spk_cfg.speaker_dropout = v.parse().map_err(|_| format!("invalid --speaker-dropout '{v}'"))?;
                }
            }
            "--out-dir" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    out_dir = Some(PathBuf::from(v));
                }
            }
            "--vocos-epochs" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    exp_cfg.vocos_epochs = v.parse().map_err(|_| format!("invalid --vocos-epochs '{v}'"))?;
                }
            }
            "--max-librispeech" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    let n: usize = v.parse().map_err(|_| format!("invalid --max-librispeech '{v}'"))?;
                    exp_cfg.max_librispeech_clips = n;
                    spk_cfg.max_librispeech_clips = n;
                }
            }
            "--max-speechcmd" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    let n: usize = v.parse().map_err(|_| format!("invalid --max-speechcmd '{v}'"))?;
                    cfg.max_speechcmd_clips = n;
                    exp_cfg.max_speechcmd_clips = n;
                    spk_cfg.max_speechcmd_clips = n;
                }
            }
            "--seed" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    let s: u64 = v.parse().map_err(|_| format!("invalid --seed '{v}'"))?;
                    cfg.seed = s;
                    exp_cfg.seed = s;
                    spk_cfg.seed = s;
                }
            }
            "--epochs" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    let e: usize = v.parse().map_err(|_| format!("invalid --epochs '{v}'"))?;
                    cfg.epochs = e;
                    exp_cfg.epochs = e;
                    spk_cfg.epochs = e;
                }
            }
            "--batch-size" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    let b: usize = v.parse().map_err(|_| format!("invalid --batch-size '{v}'"))?;
                    cfg.batch_size = b;
                    exp_cfg.batch_size = b;
                    spk_cfg.batch_size = b;
                }
            }
            "--lr" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    let lr: f64 = v.parse().map_err(|_| format!("invalid --lr '{v}'"))?;
                    cfg.lr = lr;
                    exp_cfg.lr = lr;
                    spk_cfg.lr = lr;
                }
            }
            "--data-root" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    data_root = PathBuf::from(v);
                }
            }
            other => return Err(format!("unknown option for train-neural-voice: '{other}'")),
        }
        i += 1;
    }
    let (device, dtype_label, adapter_desc) = init_training_gpu()?;
    print_hardware_report(&adapter_desc);
    let ckpt_dir = data_root.join("checkpoints");
    if speaker {
        let target_out = out_dir.unwrap_or_else(|| ckpt_dir.clone());
        println!(
            "=== M88: Training Speaker-Conditioned NeuralVoice (FiLM + dropout={:.2}, dtype={dtype_label}, optim={}, epochs={}, bs={}, lr={:.2e}) on {:?} ===",
            spk_cfg.speaker_dropout,
            spk_cfg.optimizer.as_str(),
            spk_cfg.epochs,
            spk_cfg.batch_size,
            spk_cfg.lr,
            device
        );
        let rep = neuroaxis_workspace::train_speaker_neural_voice(
            &data_root,
            &ckpt_dir,
            &target_out,
            &spk_cfg,
            &device,
        )
        .map_err(|e| format!("train-neural-voice --speaker failed: {e}"))?;
        println!(
            "\nSummary [M88 SpeakerVoiceCFM]: clips={} (ls={} sc={}) overlap={} | cfm={:.4} dur={:.3} f0={:.3} en={:.3} ({:.1}s)",
            rep.num_clips,
            rep.librispeech_clips,
            rep.speechcmd_clips,
            rep.speaker_overlap,
            rep.best_cfm_loss,
            rep.best_dur_loss,
            rep.best_f0_loss,
            rep.best_energy_loss,
            rep.elapsed_secs
        );
        return Ok(());
    }
    if expressive {
        let target_out = out_dir.unwrap_or_else(|| ckpt_dir.clone());
        println!(
            "=== M87: Training Expressive NeuralVoice (LibriSpeech + SpeechCmd, dtype={dtype_label}, optim={}, vocos_ep={}, cfm_ep={}, bs={}, lr={:.2e}) on {:?} ===",
            exp_cfg.optimizer.as_str(),
            exp_cfg.vocos_epochs,
            exp_cfg.epochs,
            exp_cfg.batch_size,
            exp_cfg.lr,
            device
        );
        let rep = neuroaxis_workspace::train_expressive_neural_voice(
            &data_root,
            &ckpt_dir,
            &target_out,
            &exp_cfg,
            &device,
        )
        .map_err(|e| format!("train-neural-voice --expressive failed: {e}"))?;
        println!(
            "\nSummary [M87 ExpressiveVoice]: clips={} (ls={} sc={}) | vocos={:.4} cfm={:.4} dur={:.3} f0={:.3} en={:.3} ({:.1}s)",
            rep.num_clips,
            rep.librispeech_clips,
            rep.speechcmd_clips,
            rep.best_vocos_loss,
            rep.best_cfm_loss,
            rep.best_dur_loss,
            rep.best_f0_loss,
            rep.best_energy_loss,
            rep.elapsed_secs
        );
        return Ok(());
    }
    let datasets_root = neuroaxis_ingest::resolve_train_dir(&data_root);
    println!(
        "=== M64: Training Neural Flow-Matching Voice (Matcha-TTS OT-CFM + Vocos, dtype={dtype_label}, optim={}, epochs={}) on {:?} ===",
        cfg.optimizer.as_str(),
        cfg.epochs,
        device
    );
    let rep = neuroaxis_workspace::train_neural_voice(&datasets_root, &ckpt_dir, &cfg, &device)
        .map_err(|e| format!("train-neural-voice failed: {e}"))?;
    println!(
        "\nSummary [M64 NeuralVoice]: clips={} | vocos={:.4} cfm={:.4} | val_mcd={:.2}dB val_sc={:.3} ({:.1}s)",
        rep.num_clips,
        rep.best_vocos_loss,
        rep.best_cfm_loss,
        rep.val_mcd_db,
        rep.val_stft_sc,
        rep.elapsed_secs
    );
    Ok(())
}

/// Trains the detached `M66` Rectified-Flow `x`-prediction `ImaginationRenderer`
/// (`--arm <a|b|ref>`, `--epochs <N>`, `--max-samples <N>`) against a strictly frozen
/// vision encoder (`0` frozen `.bpk` writes, `0` Flickr30k / COCO / `data/eval/` reads).
pub(crate) fn run_train_imagination(args: &[String]) -> Result<(), String> {
    use std::io::Write;
    use burn::optim::GradientsParams;
    use burn::tensor::{Tensor, TensorData};
    use neuroaxis_workspace::{
        ImaginationCondArm, ImaginationRenderer, PermissiveVisionDataset,
        RefGuidedImaginationRenderer, SimWorld2D, compute_coco_val_dhashes, rgb_frame_to_u8_hwc,
    };

    let mut arm = ImaginationCondArm::Plane1PlusSpatialTap;
    let mut use_ref_guided = false;
    let mut i = 0usize;
    while i < args.len() {
        if args[i] == "--arm" {
            let v = args
                .get(i + 1)
                .ok_or_else(|| "missing value after --arm (expected 'a', 'b', or 'ref')".to_string())?;
            match v.to_ascii_lowercase().as_str() {
                "a" | "plane1" => {
                    arm = ImaginationCondArm::Plane1Only;
                    use_ref_guided = false;
                }
                "b" | "spatial" => {
                    arm = ImaginationCondArm::Plane1PlusSpatialTap;
                    use_ref_guided = false;
                }
                "ref" | "c" => {
                    arm = ImaginationCondArm::Plane1PlusSpatialTap;
                    use_ref_guided = true;
                }
                other => {
                    return Err(format!(
                        "invalid --arm '{other}' (expected 'a', 'b', or 'ref')"
                    ));
                }
            }
            i += 2;
        } else {
            i += 1;
        }
    }
    let epochs = parse_usize_flag(args, "--epochs", 12)?;
    let max_samples = parse_usize_flag(args, "--max-samples", 6_000)?;
    let parse_prob_flag = |flag: &str, default: f32| -> Result<f32, String> {
        match parse_string_flag(args, flag)? {
            Some(raw) => {
                let v = raw
                    .parse::<f32>()
                    .map_err(|_| format!("invalid {flag} value '{raw}' (expected float in [0.0, 1.0])"))?;
                if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                    return Err(format!("{flag} must be a finite number in [0.0, 1.0], got {v}"));
                }
                Ok(v)
            }
            None => Ok(default),
        }
    };
    let ref_dropout = parse_prob_flag("--ref-dropout", 0.3_f32)?;
    let ref_mismatch = parse_prob_flag("--ref-mismatch", 0.15_f32)?;
    let init_from_arm_b = args.iter().any(|a| a == "--init-from-arm-b");
    let out_override = parse_optional_path_flag(args, "--out")?;
    let export_simworld_raw = parse_optional_path_flag(args, "--export-simworld-raw")?;
    let batch_size = 32usize;
    let lr_max = if use_ref_guided { 2e-4_f64 } else { 3e-4_f64 };
    let lr_min = if use_ref_guided { 2e-5_f64 } else { 3e-5_f64 };
    let weight_decay = 1e-4_f32;
    let sim_frames = 512usize;

    if let Some(export_path) = export_simworld_raw {
        let mut world = SimWorld2D::default_arena();
        let mut raw = Vec::with_capacity(sim_frames * 3 * VISION_INPUT_SIZE * VISION_INPUT_SIZE);
        let mut exported = 0usize;
        for step in 0..sim_frames {
            let frac = (step as f32) / (sim_frames.max(1) as f32);
            let angle = (step as f32) * 0.37;
            let radius = 1.0 + 2.2 * frac;
            let x = (4.0 + radius * angle.cos()).clamp(1.2, 6.8);
            let y = (4.0 + radius * angle.sin()).clamp(1.2, 6.8);
            world.reset_pose(x, y, angle * 1.7);
            if let Ok(frame) = world.render_egocentric_rgb() {
                raw.extend_from_slice(&rgb_frame_to_u8_hwc(&frame));
                exported += 1;
            }
        }
        if let Some(parent) = export_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("mkdir '{}': {e}", parent.display()))?;
            }
        }
        fs::write(&export_path, &raw)
            .map_err(|e| format!("write '{}': {e}", export_path.display()))?;
        println!(
            "Exported {exported} SimWorld2D::default_arena() frames ({} bytes) to {}",
            raw.len(),
            export_path.display()
        );
        return Ok(());
    }

    let data_root = default_data_root();
    let ckpt_dir = parse_optional_path_flag(args, "--out-dir")?
        .unwrap_or_else(|| data_root.join("checkpoints"));
    let _ = std::fs::create_dir_all(&ckpt_dir);
    let arm_b_ckpt = ckpt_dir.join(ImaginationCondArm::Plane1PlusSpatialTap.checkpoint_filename(DEFAULT_CONCEPT_DIM));
    let arm_b_bytes_before = if use_ref_guided && init_from_arm_b {
        if !arm_b_ckpt.is_file() {
            return Err(format!(
                "missing Arm B checkpoint '{}' for --init-from-arm-b",
                arm_b_ckpt.display()
            ));
        }
        Some(fs::read(&arm_b_ckpt).map_err(|e| format!("read arm_b ckpt: {e}"))?)
    } else {
        None
    };
    let out_ckpt = out_override.unwrap_or_else(|| {
        if use_ref_guided {
            ckpt_dir.join(format!("imagination_arm_c_ref_{DEFAULT_CONCEPT_DIM}d.bpk"))
        } else {
            ckpt_dir.join(arm.checkpoint_filename(DEFAULT_CONCEPT_DIM))
        }
    });
    let datasets_dir = neuroaxis_ingest::resolve_train_dir(&data_root);

    let (gpu_device, adapter_desc) = init_gpu_device()?;
    print_hardware_report(&adapter_desc);

    // 1. Load frozen vision encoder (preferring VisionDualTowerEncoder) on non-autodiff device and snapshot bytes.
    let infer_device = gpu_device.clone().without_autodiff();
    let (vis_enc, vis_ckpt) = neuroaxis_workspace::VisualMonitorEncoder::load_preferred(
        &ckpt_dir,
        DEFAULT_CONCEPT_DIM,
        &infer_device,
    )
    .map_err(|e| format!("failed loading frozen vision encoder: {e}"))?;
    let vis_bytes_before = fs::read(&vis_ckpt).map_err(|e| format!("read vis ckpt: {e}"))?;
    println!("Using frozen vision encoder: {} ({})", vis_enc.label(), vis_ckpt.display());

    // 2. Load real training frames strictly from permissive vision (ZERO Flickr30k / COCO / data/eval/).
    println!(
        "=== M66/H3: Loading Permissive Vision (max={max_samples}) + SimWorld2D::default_arena ({sim_frames}) ==="
    );
    let coco_val_hashes = compute_coco_val_dhashes(&data_root.join("eval").join("coco2017").join("val2017"));
    let pv = PermissiveVisionDataset::load(&datasets_dir, &coco_val_hashes)
        .map_err(|e| format!("permissive vision train load failed: {e}"))?;
    let mut pv_recs = pv.stage2;
    pv_recs.extend(pv.stage1);
    pv_recs.truncate(max_samples);
    let mut frames_u8: Vec<Vec<u8>> = Vec::with_capacity(pv_recs.len() + sim_frames);
    let pv_count = pv_recs.len();
    for rec in pv_recs {
        frames_u8.push(rec.rgb_u8);
    }

    let mut world = SimWorld2D::default_arena();
    let mut sim_loaded = 0usize;
    for step in 0..sim_frames {
        let frac = (step as f32) / (sim_frames.max(1) as f32);
        let angle = (step as f32) * 0.37;
        let radius = 1.0 + 2.2 * frac;
        let x = (4.0 + radius * angle.cos()).clamp(1.2, 6.8);
        let y = (4.0 + radius * angle.sin()).clamp(1.2, 6.8);
        world.reset_pose(x, y, angle * 1.7);
        if let Ok(frame) = world.render_egocentric_rgb() {
            frames_u8.push(rgb_frame_to_u8_hwc(&frame));
            sim_loaded += 1;
        }
    }
    let total_samples = frames_u8.len();
    if total_samples < batch_size {
        return Err(format!(
            "too few training frames ({total_samples} < batch_size {batch_size})"
        ));
    }
    println!(
        "Loaded {total_samples} train frames ({pv_count} permissive vision + {sim_loaded} SimWorld2D default_arena)."
    );

    // 3. Initialize detached ImaginationRenderer (or M92 RefGuidedImaginationRenderer) on autodiff device.
    let train_device = gpu_device.clone().autodiff();
    train_device.seed(66);
    let mut model_base = if !use_ref_guided {
        Some(ImaginationRenderer::new(DEFAULT_CONCEPT_DIM, arm, &train_device))
    } else {
        None
    };
    let mut model_ref = if use_ref_guided {
        let base = if init_from_arm_b {
            ImaginationRenderer::new(DEFAULT_CONCEPT_DIM, ImaginationCondArm::Plane1PlusSpatialTap, &train_device)
                .load_checkpoint(&arm_b_ckpt)
                .map_err(|e| format!("failed loading Arm B checkpoint '{}': {e}", arm_b_ckpt.display()))?
        } else {
            ImaginationRenderer::new(DEFAULT_CONCEPT_DIM, ImaginationCondArm::Plane1PlusSpatialTap, &train_device)
        };
        Some(RefGuidedImaginationRenderer::from_arm_b(base, &train_device))
    } else {
        None
    };
    let mut optim_base = neuroaxis_grounding::init_fp32_master_adamw(weight_decay, None);
    let mut optim_ref = neuroaxis_grounding::init_fp32_master_adamw(weight_decay, None);
    if let Some(m) = &model_ref {
        println!(
            "=== M92: Training ref_guided (total={} params, ref_encoder={} params, init_arm_b={init_from_arm_b}, p_drop={ref_dropout:.2}, p_mismatch={ref_mismatch:.2}, {epochs} epochs, bs={batch_size}) -> {} ===",
            m.num_params(),
            m.ref_encoder_num_params(),
            out_ckpt.display()
        );
    } else if let Some(m) = &model_base {
        println!(
            "=== M66: Training {} ({} params, {epochs} epochs, bs={batch_size}) -> {} ===",
            arm.as_str(),
            m.num_params(),
            out_ckpt.display()
        );
    }

    let area = VISION_INPUT_SIZE * VISION_INPUT_SIZE;
    let img_stride = 3 * area;
    let use_spatial = matches!(arm, ImaginationCondArm::Plane1PlusSpatialTap) || use_ref_guided;
    let inv255 = 1.0_f32 / 255.0;

    let mut enc_flat = Vec::with_capacity(batch_size * img_stride);
    let mut tgt_flat = Vec::with_capacity(batch_size * img_stride);
    let mut indices: Vec<usize> = (0..total_samples).collect();
    let t_total = Instant::now();

    for epoch in 0..epochs {
        let t_ep = Instant::now();
        // Deterministic Fisher-Yates shuffle per epoch.
        let mut rng = 0x9e37_79b9_7f4a_7c15_u64 ^ ((epoch as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9));
        for k in (1..indices.len()).rev() {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            let j = (rng.wrapping_mul(0x2545_f491_4f6c_dd1d) as usize) % (k + 1);
            indices.swap(k, j);
        }

        let cos_frac = if epochs > 1 {
            (epoch as f64) / ((epochs - 1) as f64)
        } else {
            1.0
        };
        let lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + (std::f64::consts::PI * cos_frac).cos());

        let mut loss_sum = 0.0_f64;
        let mut loss_samples = 0usize;
        let num_batches = indices.len() / batch_size;
        let _ = std::io::stdout().flush();
        for (bi, chunk) in indices.chunks_exact(batch_size).enumerate() {
            enc_flat.clear();
            enc_flat.resize(batch_size * img_stride, 0.0);
            tgt_flat.clear();
            tgt_flat.resize(batch_size * img_stride, 0.0);
            const IMG_MEAN: [f32; 3] = [0.481, 0.458, 0.408];
            const IMG_STD: [f32; 3] = [0.268, 0.261, 0.276];
            for (slot, &idx) in chunk.iter().enumerate() {
                let hwc = &frames_u8[idx];
                let enc_dst = &mut enc_flat[slot * img_stride..(slot + 1) * img_stride];
                let dst = &mut tgt_flat[slot * img_stride..(slot + 1) * img_stride];
                if hwc.len() >= 3 * area {
                    for p in 0..area {
                        let base = p * 3;
                        let r = hwc[base] as f32 * inv255;
                        let g = hwc[base + 1] as f32 * inv255;
                        let b = hwc[base + 2] as f32 * inv255;
                        dst[p] = r;
                        dst[area + p] = g;
                        dst[2 * area + p] = b;
                        enc_dst[p] = (r - IMG_MEAN[0]) / IMG_STD[0];
                        enc_dst[area + p] = (g - IMG_MEAN[1]) / IMG_STD[1];
                        enc_dst[2 * area + p] = (b - IMG_MEAN[2]) / IMG_STD[2];
                    }
                }
            }

            // Frozen vision encoder under without_autodiff() -> keep tensors on GPU via to_device().
            let enc_in = Tensor::<4>::from_data(
                TensorData::new(enc_flat.clone(), [batch_size, 3, VISION_INPUT_SIZE, VISION_INPUT_SIZE]),
                &infer_device,
            );
            let (z_t, sp_t) = vis_enc.forward_with_spatial_map(enc_in);
            let z_512 = z_t.to_device(&train_device);
            let sp_opt = if use_spatial {
                Some(sp_t.to_device(&train_device))
            } else {
                None
            };

            let x1_01 = Tensor::<4>::from_data(
                TensorData::new(tgt_flat.clone(), [batch_size, 3, VISION_INPUT_SIZE, VISION_INPUT_SIZE]),
                &train_device,
            );
            let seed = ((epoch as u64) << 32) ^ (bi as u64) ^ 0x66_00_66;
            let should_read_loss = bi % 25 == 0 || bi + 1 == num_batches;
            if let Some(m) = model_ref.take() {
                let loss = m.rectified_flow_loss_with_ref(
                    x1_01,
                    z_512,
                    sp_opt,
                    ref_dropout,
                    ref_mismatch,
                    seed,
                );
                if should_read_loss {
                    let lv = loss.clone().into_scalar::<f32>();
                    if !lv.is_finite() {
                        return Err(format!(
                            "non-finite rectified_flow_loss_with_ref ({lv}) at epoch {} batch {bi}",
                            epoch + 1
                        ));
                    }
                    loss_sum += lv as f64;
                    loss_samples += 1;
                    if epoch == 0 && bi == 50 {
                        println!(
                            "  [ep 01] batch {bi}/{num_batches} | loss={lv:.5} | {:.1}s",
                            t_ep.elapsed().as_secs_f64()
                        );
                        let _ = std::io::stdout().flush();
                    }
                }
                let grads = GradientsParams::from_grads(loss.backward(), &m);
                model_ref = Some(optim_ref.step(lr, m, grads));
            } else if let Some(m) = model_base.take() {
                let loss = m.rectified_flow_loss(x1_01, z_512, sp_opt, seed);
                if should_read_loss {
                    let lv = loss.clone().into_scalar::<f32>();
                    if !lv.is_finite() {
                        return Err(format!(
                            "non-finite rectified_flow_loss ({lv}) at epoch {} batch {bi}",
                            epoch + 1
                        ));
                    }
                    loss_sum += lv as f64;
                    loss_samples += 1;
                    if epoch == 0 && bi == 50 {
                        println!(
                            "  [ep 01] batch {bi}/{num_batches} | loss={lv:.5} | {:.1}s",
                            t_ep.elapsed().as_secs_f64()
                        );
                        let _ = std::io::stdout().flush();
                    }
                }
                let grads = GradientsParams::from_grads(loss.backward(), &m);
                model_base = Some(optim_base.step(lr, m, grads));
            }
        }

        let avg_loss = loss_sum / (loss_samples.max(1) as f64);
        println!(
            "Epoch {:02}/{:02} | loss={:.5} | lr={:.2e} | batches={num_batches} | {:.2}s",
            epoch + 1,
            epochs,
            avg_loss,
            lr,
            t_ep.elapsed().as_secs_f64()
        );
        let _ = std::io::stdout().flush();
    }

    if let Some(parent) = out_ckpt.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed creating {}: {e}", parent.display()))?;
    }
    if let Some(m) = &model_ref {
        m.save_checkpoint(&out_ckpt)
            .map_err(|e| format!("failed saving {}: {e}", out_ckpt.display()))?;
    } else if let Some(m) = &model_base {
        m.save_checkpoint(&out_ckpt)
            .map_err(|e| format!("failed saving {}: {e}", out_ckpt.display()))?;
    }

    let vis_bytes_after = fs::read(&vis_ckpt).map_err(|e| format!("re-read vis ckpt: {e}"))?;
    if vis_bytes_before != vis_bytes_after {
        return Err(format!(
            "INVARIANT VIOLATION: frozen {} changed!",
            vis_enc.label()
        ));
    }
    if let Some(before) = arm_b_bytes_before {
        let after = fs::read(&arm_b_ckpt).map_err(|e| format!("re-read arm_b ckpt: {e}"))?;
        if before != after {
            return Err("INVARIANT VIOLATION: frozen imagination_arm_b_512d.bpk changed!".to_string());
        }
    }
    println!(
        "Saved {} in {:.1}s | frozen {} unchanged=true",
        out_ckpt.display(),
        t_total.elapsed().as_secs_f64(),
        vis_enc.label()
    );
    Ok(())
}

/// `neuroaxis-cli train sound-imagination [--encoder env|speech] [--checkpoints-dir DIR] [--epochs N] [--batch-size B] [--lr F] [--seed S] [--max-clips N] [--bf16] [--out PATH]` (`M93` / `M142-1`).
///
/// Trains a detached `SoundImaginationRenderer` strictly on clean permissive `FSD50K` (`CC0`/`CC BY 3.0`,
/// `0` ESC-50 Freesound IDs using `data/eval/esc50/meta/esc50.csv` purely as exclusion filter) with
/// an uploader-disjoint internal validation split. Defaults to frozen `HTS-AT-Tiny`
/// (`audio_env_encoder_512d.bpk`) and writes a sidecar `.meta.json` declaring the encoder space.
pub fn run_train_sound_imagination(args: &[String]) -> Result<(), String> {
    use burn::optim::GradientsParams;
    use neuroaxis_ingest::{Esc50SourceFilter, Fsd50kManifest};
    use neuroaxis_workspace::neural_encoders::{AUDIO_TARGET_SR, resample_to_target_sr};
    use neuroaxis_workspace::neural_voice::{VOICE_HOP_SIZE, VOICE_MEL_BANDS};
    use neuroaxis_workspace::perceptual::read_wav_mono;
    use neuroaxis_workspace::{
        AudioMonitorEncoder, NeuralAudioEncoder, SOUND_IMAG_CHUNK_PCM_SAMPLES,
        SOUND_IMAG_DETAIL_DIM, SOUND_IMAG_MEL_FRAMES, SOUND_IMAG_NOISE_STD,
        SOUND_IMAG_PREFIX_FRAMES, SoundImaginationConfig, SoundImaginationRenderer,
        pcm_16k_to_detail_patch, pcm_16k_to_sound_vocos_mel, pcm_16k_to_vocos_mel,
        select_active_pcm_window, slots_from_summary, waveform_to_log_mel_40x64, z_normalize_vec,
    };

    let encoder_kind = crate::common::parse_string_flag(args, "--encoder")?
        .unwrap_or_else(|| "env".to_string());
    if encoder_kind != "env" && encoder_kind != "speech" {
        return Err(format!(
            "invalid --encoder '{encoder_kind}': expected 'env' or 'speech'"
        ));
    }
    let epochs = parse_usize_flag(args, "--epochs", 60)?;
    let batch_size = parse_usize_flag(args, "--batch-size", 32)?;
    let lr = parse_f32_flag(args, "--lr", 3e-4)? as f64;
    let detail_keep_prob = parse_f32_flag(args, "--detail-keep-prob", 0.35)?.clamp(0.0, 1.0);
    let seed = parse_usize_flag(args, "--seed", 93)? as u64;
    let max_clips = parse_usize_flag(args, "--max-clips", 2_400)?;
    let data_root = default_data_root();
    let ckpt_dir = parse_optional_path_flag(args, "--checkpoints-dir")?
        .or(parse_optional_path_flag(args, "--out-dir")?)
        .unwrap_or_else(|| data_root.join("checkpoints"));
    let out_ckpt = parse_optional_path_flag(args, "--out")?
        .unwrap_or_else(|| ckpt_dir.join("sound_imagination_512d.bpk"));
    let meta_path = out_ckpt.with_extension("meta.json");
    let expected_audio_ckpt = if encoder_kind == "env" {
        ckpt_dir.join("audio_env_encoder_512d.bpk")
    } else {
        ckpt_dir.join("audio_encoder_512d.bpk")
    };
    if !expected_audio_ckpt.is_file() {
        return Err(format!(
            "missing frozen audio encoder '{}'",
            expected_audio_ckpt.display()
        ));
    }
    let datasets_dir = neuroaxis_ingest::resolve_train_dir(&data_root);
    let fsd_dev_csv = datasets_dir.join("fsd50k/FSD50K.ground_truth/dev.csv");
    let fsd_info = datasets_dir.join("fsd50k/FSD50K.metadata/dev_clips_info_FSD50K.json");
    let fsd_audio_dir = datasets_dir.join("fsd50k/FSD50K.dev_audio");
    if !fsd_dev_csv.is_file() || !fsd_audio_dir.is_dir() {
        return Err(format!(
            "missing permissive FSD50K directory under '{}'",
            datasets_dir.join("fsd50k").display()
        ));
    }
    let esc_eval_csv = neuroaxis_ingest::resolve_eval_esc50_dir(&data_root)
        .join("meta")
        .join("esc50.csv");
    let filter = Esc50SourceFilter::from_csv_paths(&[esc_eval_csv])
        .map_err(|e| format!("ESC-50 exclusion filter error: {e}"))?;
    let manifest = Fsd50kManifest::load_safe(
        &fsd_dev_csv,
        fsd_info.exists().then_some(fsd_info.as_path()),
        &filter,
        true,
    )
    .map_err(|e| format!("FSD50K manifest error: {e}"))?;
    if manifest.report.shared_ids_in_kept != 0 {
        return Err("ESC-50 leakage guard failed: shared_ids_in_kept != 0".to_string());
    }

    let audio_bytes_before =
        fs::read(&expected_audio_ckpt).map_err(|e| format!("read audio ckpt: {e}"))?;
    let t_total = Instant::now();
    // Load frozen teacher in FP32 to match `bench m93` / `bench m113` evaluation precision.
    let (teacher_base_dev, _) = init_gpu_device()?;
    let teacher_dev = teacher_base_dev.without_autodiff();
    let (base_dev, dtype_label, adapter_desc) = init_training_gpu()?;
    print_hardware_report(&adapter_desc);
    let device = base_dev.clone().autodiff();
    let infer_dev = base_dev.without_autodiff();

    let (audio_enc, audio_ckpt) = if encoder_kind == "env" {
        let (enc, path) = AudioMonitorEncoder::load_env_preferred(
            &ckpt_dir,
            DEFAULT_CONCEPT_DIM,
            &teacher_dev,
        )
        .map_err(|e| format!("load env audio encoder: {e}"))?;
        if !enc.is_env_htsat() {
            return Err(format!(
                "requested --encoder env but loaded non-HTS-AT encoder '{}' ({})",
                enc.label(),
                path.display()
            ));
        }
        (enc, path)
    } else {
        let enc = NeuralAudioEncoder::new(DEFAULT_CONCEPT_DIM, &teacher_dev)
            .load_checkpoint(&expected_audio_ckpt)
            .map_err(|e| format!("load audio encoder: {e}"))?;
        (
            AudioMonitorEncoder::from(enc),
            expected_audio_ckpt.clone(),
        )
    };
    let audio_encoder_filename = audio_ckpt
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| {
            if encoder_kind == "env" {
                "audio_env_encoder_512d.bpk".to_string()
            } else {
                "audio_encoder_512d.bpk".to_string()
            }
        });
    let audio_encoder_label = audio_enc.label();

    let use_env_gl16 = encoder_kind == "env";
    let mel_norm_mean = if use_env_gl16 { -7.5f32 } else { 0.0f32 };
    let mel_norm_std = if use_env_gl16 { 3.5f32 } else { 1.0f32 };
    let noise_std = if use_env_gl16 {
        1.0f32
    } else {
        SOUND_IMAG_NOISE_STD
    };
    let mel_mode_str = if use_env_gl16 {
        "sound_scaled_50_7900"
    } else {
        "speech_legacy"
    };
    let vocoder_str = if use_env_gl16 { "gl16" } else { "voice_vocos" };
    println!(
        "=== M93/M142-1 SoundImaginationRenderer (100% permissive FSD50K) | encoder={audio_encoder_label} ({audio_encoder_filename}) mel_mode={mel_mode_str} vocoder={vocoder_str} dtype={dtype_label} teacher=f32 epochs={epochs} bs={batch_size} lr={lr:.2e} detail_p={detail_keep_prob:.2} seed={seed} ==="
    );
    let stratified_pick = |split_name: &str, cap: usize, pick_seed: u64| -> (Vec<PathBuf>, usize) {
        let mut by_cls: std::collections::BTreeMap<String, Vec<PathBuf>> =
            std::collections::BTreeMap::new();
        for e in manifest.entries.iter().filter(|e| e.split == split_name) {
            let p = fsd_audio_dir.join(format!("{}.wav", e.freesound_id));
            if !p.is_file() {
                continue;
            }
            let key = e
                .labels
                .first()
                .cloned()
                .unwrap_or_else(|| "__unknown__".to_string());
            by_cls.entry(key).or_default().push(p);
        }
        let mut rng_s = pick_seed;
        let next_u64 = |s: &mut u64| -> u64 {
            *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = *s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let mut buckets: Vec<Vec<PathBuf>> = by_cls.into_values().collect();
        for b in &mut buckets {
            for i in (1..b.len()).rev() {
                let j = (next_u64(&mut rng_s) as usize) % (i + 1);
                b.swap(i, j);
            }
        }
        let mut selected: Vec<PathBuf> = Vec::with_capacity(cap);
        let mut classes_hit = 0usize;
        let mut round = 0usize;
        while selected.len() < cap {
            let mut added = false;
            for b in &buckets {
                if let Some(p) = b.get(round) {
                    if round == 0 {
                        classes_hit += 1;
                    }
                    selected.push(p.clone());
                    added = true;
                    if selected.len() >= cap {
                        break;
                    }
                }
            }
            if !added {
                break;
            }
            round += 1;
        }
        (selected, classes_hit)
    };
    let (train_paths, unique_train_classes) =
        stratified_pick("train", max_clips, seed ^ 0xA100_0001);
    let (val_paths, unique_val_classes) =
        stratified_pick("val", (max_clips / 5).max(128), seed ^ 0xA100_0002);
    println!(
        "Loaded permissive FSD50K (round-robin stratified): train={} ({unique_train_classes} classes) | val={} ({unique_val_classes} classes) | shared_esc50_ids=0 (strictly isolated)",
        train_paths.len(),
        val_paths.len()
    );

    struct PreparedAudioChunk {
        mel_target: Vec<f32>,
        slots_flat: Vec<f32>,
        detail: Vec<f32>,
    }

    struct PendingAudioChunk {
        mel_target: Vec<f32>,
        detail: Vec<f32>,
    }

    let prepare_split = |paths: &[PathBuf]| -> Result<Vec<PreparedAudioChunk>, String> {
        let mut out = Vec::with_capacity(paths.len());
        let mut mel_batch_40x64 = Vec::with_capacity(paths.len() * 40 * 64);
        let mut pending: Vec<PendingAudioChunk> = Vec::with_capacity(paths.len());

        // Store 1 unique highest-RMS active chunk per clip; prefix conditioning is sampled
        // dynamically with exact crossfade alignment (`p_mel[0..16] = mel_target[0..16]`).
        for audio_path in paths {
            let Ok((raw, sr)) = read_wav_mono(audio_path) else {
                continue;
            };
            let pcm16 = resample_to_target_sr(&raw, sr, AUDIO_TARGET_SR, 5.5);
            let (_best_start, active_win) =
                select_active_pcm_window(&pcm16, SOUND_IMAG_CHUNK_PCM_SAMPLES);
            let mut mel_tgt = if use_env_gl16 {
                pcm_16k_to_sound_vocos_mel(&active_win, SOUND_IMAG_MEL_FRAMES)
            } else {
                pcm_16k_to_vocos_mel(&active_win, SOUND_IMAG_MEL_FRAMES)
            };
            if use_env_gl16 {
                let inv_std = 1.0 / mel_norm_std;
                for v in &mut mel_tgt {
                    *v = (*v - mel_norm_mean) * inv_std;
                }
            }
            let raw_detail = pcm_16k_to_detail_patch(&active_win);
            let detail = if use_env_gl16 {
                z_normalize_vec(&raw_detail)
            } else {
                raw_detail
            };
            let enc_mel = waveform_to_log_mel_40x64(&active_win, AUDIO_TARGET_SR);
            mel_batch_40x64.extend_from_slice(&enc_mel);
            pending.push(PendingAudioChunk {
                mel_target: mel_tgt,
                detail,
            });
        }

        // Batch-encode target latents with frozen AudioEncoder (zero grad).
        let n_items = pending.len();
        let mut z_all = Vec::with_capacity(n_items * DEFAULT_CONCEPT_DIM);
        let enc_bs = 64usize;
        let stride = 40 * 64;
        for start in (0..n_items).step_by(enc_bs) {
            let end = (start + enc_bs).min(n_items);
            let slice = &mel_batch_40x64[start * stride..end * stride];
            let emb = audio_enc
                .encode_mel_batch(slice, end - start, &teacher_dev)
                .map_err(|e| format!("encode audio batch: {e}"))?;
            z_all.extend_from_slice(&emb);
        }

        for (i, p) in pending.into_iter().enumerate() {
            let z = &z_all[i * DEFAULT_CONCEPT_DIM..(i + 1) * DEFAULT_CONCEPT_DIM];
            out.push(PreparedAudioChunk {
                mel_target: p.mel_target,
                slots_flat: slots_from_summary(z, 16),
                detail: p.detail,
            });
        }
        Ok(out)
    };
    let _ = VOICE_HOP_SIZE;

    let t_prep = Instant::now();
    let train_items = prepare_split(&train_paths)?;
    let val_items = prepare_split(&val_paths)?;
    println!(
        "Prepared train_chunks={} val_chunks={} in {:.1}s",
        train_items.len(),
        val_items.len(),
        t_prep.elapsed().as_secs_f64()
    );

    let cfg = SoundImaginationConfig::default();
    let mut model = SoundImaginationRenderer::new(&cfg, &device);
    let mut optim = neuroaxis_grounding::init_fp32_master_adamw(1e-2, None);
    let mut best_val = f32::INFINITY;
    let mut best_epoch = 0usize;
    let mut rng = seed ^ 0x51A0_9300;
    let next_u01 = |s: &mut u64| -> f32 {
        *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 40) as f32 / ((1u32 << 24) as f32)
    };

    if let Some(parent) = out_ckpt.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create dir '{}': {e}", parent.display()))?;
        }
    }

    let write_meta = |best_epoch: usize, best_val_loss: f32| -> Result<(), String> {
        let meta = serde_json::json!({
            "dim": DEFAULT_CONCEPT_DIM,
            "audio_encoder": audio_encoder_filename,
            "audio_encoder_label": audio_encoder_label,
            "mel_mode": mel_mode_str,
            "vocoder": vocoder_str,
            "mel_norm_mean": mel_norm_mean,
            "mel_norm_std": mel_norm_std,
            "normalize_detail": use_env_gl16,
            "default_cfg_scale": 1.5,
            "corpus": "fsd50k_permissive",
            "shared_esc50_ids": 0,
            "train_chunks": train_items.len(),
            "val_chunks": val_items.len(),
            "epochs": epochs,
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "seed": seed,
        });
        let text = serde_json::to_string_pretty(&meta)
            .map_err(|e| format!("serialize sound imagination meta: {e}"))?;
        fs::write(&meta_path, text)
            .map_err(|e| format!("write meta '{}': {e}", meta_path.display()))
    };

    let mut order: Vec<usize> = (0..train_items.len()).collect();
    for ep in 0..epochs {
        let t_ep = Instant::now();
        // Fisher-Yates shuffle.
        for i in (1..order.len()).rev() {
            let j = (next_u01(&mut rng) * (i + 1) as f32) as usize % (i + 1);
            order.swap(i, j);
        }
        // Cosine LR schedule with 5% warmup.
        let prog = (ep as f64) / (epochs.max(1) as f64);
        let warmup = 0.05;
        let cur_lr = if prog < warmup {
            lr * (prog / warmup).max(0.1)
        } else {
            let c = ((prog - warmup) / (1.0 - warmup)).clamp(0.0, 1.0);
            lr * (0.05 + 0.95 * 0.5 * (1.0 + (std::f64::consts::PI * c).cos()))
        };

        let mut train_loss_acc = Tensor::<1>::zeros([1], &device).cast(burn::tensor::FloatDType::F32);
        let mut n_batches = 0usize;
        for start in (0..order.len()).step_by(batch_size) {
            let end = (start + batch_size).min(order.len());
            let bn = end - start;
            let mut mel_b = Vec::with_capacity(bn * SOUND_IMAG_MEL_FRAMES * VOICE_MEL_BANDS);
            let mut pmel_b = Vec::with_capacity(bn * SOUND_IMAG_MEL_FRAMES * VOICE_MEL_BANDS);
            let mut pmask_b = Vec::with_capacity(bn * SOUND_IMAG_MEL_FRAMES);
            let mut slots_b = Vec::with_capacity(bn * cfg.num_slots * cfg.latent_dim);
            let mut det_b = Vec::with_capacity(bn * SOUND_IMAG_DETAIL_DIM);
            let mut dp_b = Vec::with_capacity(bn);
            let mut ck_b = Vec::with_capacity(bn);

            let copy_pref_len = SOUND_IMAG_PREFIX_FRAMES * VOICE_MEL_BANDS;
            for &idx in &order[start..end] {
                let it = &train_items[idx];
                mel_b.extend_from_slice(&it.mel_target);
                // Dynamic seam-aligned prefix conditioning (p = 0.20): matches `crossfade_mel_chunks` overlap.
                if next_u01(&mut rng) < 0.20 {
                    pmel_b.extend_from_slice(&it.mel_target[..copy_pref_len]);
                    pmel_b.extend(std::iter::repeat_n(
                        0.0f32,
                        SOUND_IMAG_MEL_FRAMES * VOICE_MEL_BANDS - copy_pref_len,
                    ));
                    pmask_b.extend(std::iter::repeat_n(1.0f32, SOUND_IMAG_PREFIX_FRAMES));
                    pmask_b.extend(std::iter::repeat_n(
                        0.0f32,
                        SOUND_IMAG_MEL_FRAMES - SOUND_IMAG_PREFIX_FRAMES,
                    ));
                } else {
                    pmel_b.extend(std::iter::repeat_n(
                        0.0f32,
                        SOUND_IMAG_MEL_FRAMES * VOICE_MEL_BANDS,
                    ));
                    pmask_b.extend(std::iter::repeat_n(0.0f32, SOUND_IMAG_MEL_FRAMES));
                }
                slots_b.extend_from_slice(&it.slots_flat);
                let keep_detail = next_u01(&mut rng) < detail_keep_prob;
                if keep_detail {
                    det_b.extend_from_slice(&it.detail);
                    dp_b.push(1.0f32);
                } else {
                    det_b.extend(std::iter::repeat_n(0.0f32, SOUND_IMAG_DETAIL_DIM));
                    dp_b.push(0.0f32);
                }
                let keep_cond = next_u01(&mut rng) >= 0.10;
                ck_b.push(if keep_cond { 1.0f32 } else { 0.0f32 });
            }

            let loss = model.cfm_batch_loss_with_noise_std(
                &mel_b,
                &pmel_b,
                &pmask_b,
                &slots_b,
                &det_b,
                &dp_b,
                &ck_b,
                bn,
                SOUND_IMAG_MEL_FRAMES,
                seed.wrapping_add((ep as u64) * 10_000 + start as u64),
                noise_std,
                &device,
            );
            train_loss_acc = train_loss_acc + loss.clone().detach();
            n_batches += 1;

            let grads = loss.backward();
            let grads_params = GradientsParams::from_grads(grads, &model);
            model = optim.step(cur_lr, model, grads_params);
        }

        let train_loss_sum = train_loss_acc
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| format!("loss scalar: {e}"))?[0];
        if !train_loss_sum.is_finite() {
            return Err(format!("non-finite loss at epoch {}", ep + 1));
        }

        // Fold 4 internal validation (every 5 epochs + first/last epoch).
        let should_val = ep == 0 || (ep + 1) % 5 == 0 || ep + 1 == epochs;
        let train_mean = train_loss_sum / n_batches.max(1) as f32;
        if should_val {
            let eval_model = model.valid().to_device(&infer_dev);
            let mut val_acc = Tensor::<1>::zeros([1], &infer_dev).cast(burn::tensor::FloatDType::F32);
            let mut val_n = 0usize;
            for start in (0..val_items.len()).step_by(batch_size) {
                let end = (start + batch_size).min(val_items.len());
                let bn = end - start;
                let mut mel_b = Vec::with_capacity(bn * SOUND_IMAG_MEL_FRAMES * VOICE_MEL_BANDS);
                let mut pmel_b = Vec::with_capacity(bn * SOUND_IMAG_MEL_FRAMES * VOICE_MEL_BANDS);
                let mut pmask_b = Vec::with_capacity(bn * SOUND_IMAG_MEL_FRAMES);
                let mut slots_b = Vec::with_capacity(bn * cfg.num_slots * cfg.latent_dim);
                let mut det_b = Vec::with_capacity(bn * SOUND_IMAG_DETAIL_DIM);
                let mut dp_b = Vec::with_capacity(bn);
                let mut ck_b = Vec::with_capacity(bn);
                for (bi, it) in val_items[start..end].iter().enumerate() {
                    mel_b.extend_from_slice(&it.mel_target);
                    pmel_b.extend(std::iter::repeat_n(
                        0.0f32,
                        SOUND_IMAG_MEL_FRAMES * VOICE_MEL_BANDS,
                    ));
                    pmask_b.extend(std::iter::repeat_n(0.0f32, SOUND_IMAG_MEL_FRAMES));
                    slots_b.extend_from_slice(&it.slots_flat);
                    // Alternate slots-only and slots+detail deterministically on val.
                    if bi % 2 == 0 {
                        det_b.extend_from_slice(&it.detail);
                        dp_b.push(1.0f32);
                    } else {
                        det_b.extend(std::iter::repeat_n(0.0f32, SOUND_IMAG_DETAIL_DIM));
                        dp_b.push(0.0f32);
                    }
                    ck_b.push(1.0f32);
                }
                let loss = eval_model.cfm_batch_loss_with_noise_std(
                    &mel_b,
                    &pmel_b,
                    &pmask_b,
                    &slots_b,
                    &det_b,
                    &dp_b,
                    &ck_b,
                    bn,
                    SOUND_IMAG_MEL_FRAMES,
                    0x4444_0000 + start as u64,
                    noise_std,
                    &infer_dev,
                );
                val_acc = val_acc + loss;
                val_n += 1;
            }
            let val_sum = val_acc
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .map_err(|e| format!("val loss scalar: {e}"))?[0];
            let val_mean = val_sum / val_n.max(1) as f32;
            let saved_tag = if val_mean < best_val {
                best_val = val_mean;
                best_epoch = ep + 1;
                model
                    .save_checkpoint(&out_ckpt)
                    .map_err(|e| format!("save best checkpoint: {e}"))?;
                write_meta(best_epoch, best_val)?;
                " *BEST*"
            } else {
                ""
            };
            println!(
                "Epoch {:3}/{:3} | lr={cur_lr:.2e} | train_loss={train_mean:.4} | val_loss={val_mean:.4} | {:.1}s{saved_tag}",
                ep + 1,
                epochs,
                t_ep.elapsed().as_secs_f64()
            );
        } else {
            println!(
                "Epoch {:3}/{:3} | lr={cur_lr:.2e} | train_loss={train_mean:.4} | {:.1}s",
                ep + 1,
                epochs,
                t_ep.elapsed().as_secs_f64()
            );
        }
    }

    write_meta(best_epoch, best_val)?;
    let audio_bytes_after = fs::read(&audio_ckpt).map_err(|e| format!("re-read audio ckpt: {e}"))?;
    if audio_bytes_before != audio_bytes_after {
        return Err(format!(
            "INVARIANT VIOLATION: frozen {audio_encoder_filename} changed!"
        ));
    }
    println!(
        "Saved {} + {} (best_epoch={best_epoch}, best_val={best_val:.4}) in {:.1}s | frozen {audio_encoder_filename} unchanged=true",
        out_ckpt.display(),
        meta_path.display(),
        t_total.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Trains a dedicated permissive-FSD50K environmental `VoiceVocosModel` (`sound_vocos_16k.bpk`)
/// using unclipped `50–7900 Hz` scaled-power mel features and anti-cancellation IF/GD phase losses (`M142-1`).
pub fn run_train_sound_vocos(args: &[String]) -> Result<(), String> {
    use burn::optim::GradientsParams;
    use neuroaxis_ingest::{Esc50SourceFilter, Fsd50kManifest};
    use neuroaxis_workspace::neural_encoders::{AUDIO_TARGET_SR, resample_to_target_sr};
    use neuroaxis_workspace::neural_voice::{VOICE_FFT_SIZE, VOICE_MEL_BANDS, VOICE_N_BINS};
    use neuroaxis_workspace::perceptual::read_wav_mono;
    use neuroaxis_workspace::{
        SOUND_IMAG_CHUNK_PCM_SAMPLES, SOUND_IMAG_MEL_FRAMES, VoiceVocosConfig, VoiceVocosModel,
        build_sound_mel_filterbank_40x257, select_active_pcm_window, stft_sound_features_16khz,
    };

    let epochs = parse_usize_flag(args, "--epochs", 40)?;
    let max_clips = parse_usize_flag(args, "--max-clips", 16_000)?;
    let batch_size = parse_usize_flag(args, "--batch-size", 32)?.max(4);
    let lr = parse_f32_flag(args, "--lr", 6e-4)? as f64;
    let seed = parse_usize_flag(args, "--seed", 93)? as u64;
    let out_ckpt = parse_optional_path_flag(args, "--out")?.unwrap_or_else(|| {
        PathBuf::from("/var/home/eberlitz/.cache/neuroaxis_m142_1/sound_vocos_16k.bpk")
    });
    let meta_path = out_ckpt.with_extension("meta.json");

    let data_root = default_data_root();
    let datasets_dir = neuroaxis_ingest::resolve_train_dir(&data_root);
    let fsd_dev_csv = datasets_dir.join("fsd50k/FSD50K.ground_truth/dev.csv");
    let fsd_info = datasets_dir.join("fsd50k/FSD50K.metadata/dev_clips_info_FSD50K.json");
    let fsd_audio_dir = datasets_dir.join("fsd50k/FSD50K.dev_audio");
    if !fsd_dev_csv.is_file() || !fsd_audio_dir.is_dir() {
        return Err(format!(
            "missing permissive FSD50K directory under '{}'",
            datasets_dir.join("fsd50k").display()
        ));
    }
    let esc_eval_csv = neuroaxis_ingest::resolve_eval_esc50_dir(&data_root)
        .join("meta")
        .join("esc50.csv");
    let filter = Esc50SourceFilter::from_csv_paths(&[esc_eval_csv])
        .map_err(|e| format!("ESC-50 exclusion filter error: {e}"))?;
    let manifest = Fsd50kManifest::load_safe(
        &fsd_dev_csv,
        fsd_info.exists().then_some(fsd_info.as_path()),
        &filter,
        true,
    )
    .map_err(|e| format!("FSD50K manifest error: {e}"))?;
    if manifest.report.shared_ids_in_kept != 0 {
        return Err("ESC-50 leakage guard failed: shared_ids_in_kept != 0".to_string());
    }

    let t_total = Instant::now();
    let (base_dev, dtype_label, adapter_desc) = init_training_gpu()?;
    print_hardware_report(&adapter_desc);
    let device = base_dev.clone().autodiff();
    let infer_dev = base_dev.without_autodiff();

    let stratified_pick = |split_name: &str, cap: usize, pick_seed: u64| -> (Vec<PathBuf>, usize) {
        let mut by_cls: std::collections::BTreeMap<String, Vec<PathBuf>> =
            std::collections::BTreeMap::new();
        for e in manifest.entries.iter().filter(|e| e.split == split_name) {
            let p = fsd_audio_dir.join(format!("{}.wav", e.freesound_id));
            if !p.is_file() {
                continue;
            }
            let key = e
                .labels
                .first()
                .cloned()
                .unwrap_or_else(|| "__unknown__".to_string());
            by_cls.entry(key).or_default().push(p);
        }
        let mut rng_s = pick_seed;
        let next_u64 = |s: &mut u64| -> u64 {
            *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = *s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let mut buckets: Vec<Vec<PathBuf>> = by_cls.into_values().collect();
        for b in &mut buckets {
            for i in (1..b.len()).rev() {
                let j = (next_u64(&mut rng_s) as usize) % (i + 1);
                b.swap(i, j);
            }
        }
        let mut selected: Vec<PathBuf> = Vec::with_capacity(cap);
        let mut classes_hit = 0usize;
        let mut round = 0usize;
        while selected.len() < cap {
            let mut added = false;
            for b in &buckets {
                if let Some(p) = b.get(round) {
                    if round == 0 {
                        classes_hit += 1;
                    }
                    selected.push(p.clone());
                    added = true;
                    if selected.len() >= cap {
                        break;
                    }
                }
            }
            if !added {
                break;
            }
            round += 1;
        }
        (selected, classes_hit)
    };
    let (train_paths, train_cls) = stratified_pick("train", max_clips, seed ^ 0x50C0_0001);
    let (val_paths, val_cls) = stratified_pick("val", 1_600, seed ^ 0x50C0_0002);
    println!(
        "=== M142-1 Environmental SoundVocos (100% permissive FSD50K) | mel_mode=sound_scaled_50_7900 dtype={dtype_label} epochs={epochs} bs={batch_size} lr={lr:.2e} seed={seed} ==="
    );
    println!(
        "  train={} ({train_cls} classes) | val={} ({val_cls} classes) | shared_esc50_ids=0",
        train_paths.len(),
        val_paths.len()
    );

    struct SoundVocosItem {
        mel: Vec<f32>,
        log_mag: Vec<f32>,
        cos_p: Vec<f32>,
        sin_p: Vec<f32>,
    }
    let pad_frames = |mut v: Vec<f32>, got: usize, width: usize, fill: f32| -> Vec<f32> {
        let want = SOUND_IMAG_MEL_FRAMES * width;
        if got < SOUND_IMAG_MEL_FRAMES {
            v.resize(want, fill);
        } else if v.len() > want {
            v.truncate(want);
        }
        v
    };
    let prep_split = |paths: &[PathBuf]| -> Vec<SoundVocosItem> {
        let mut out = Vec::with_capacity(paths.len());
        for p in paths {
            let Ok((raw, sr)) = read_wav_mono(p) else {
                continue;
            };
            if raw.len() < 1600 {
                continue;
            }
            let pcm16 = resample_to_target_sr(&raw, sr, AUDIO_TARGET_SR, 5.5);
            let (_, win) = select_active_pcm_window(&pcm16, SOUND_IMAG_CHUNK_PCM_SAMPLES);
            let (lm, cp, sp, mel, n_fr) =
                stft_sound_features_16khz(&win, SOUND_IMAG_MEL_FRAMES);
            if n_fr == 0 {
                continue;
            }
            out.push(SoundVocosItem {
                mel: pad_frames(mel, n_fr, VOICE_MEL_BANDS, -10.0),
                log_mag: pad_frames(lm, n_fr, VOICE_N_BINS, -10.0),
                cos_p: pad_frames(cp, n_fr, VOICE_N_BINS, 1.0),
                sin_p: pad_frames(sp, n_fr, VOICE_N_BINS, 0.0),
            });
        }
        out
    };

    let t_prep = Instant::now();
    let train_items = prep_split(&train_paths);
    let val_items = prep_split(&val_paths);
    if train_items.len() < batch_size || val_items.is_empty() {
        return Err(format!(
            "insufficient FSD50K clips for sound-vocos (train={}, val={})",
            train_items.len(),
            val_items.len()
        ));
    }
    println!(
        "Prepared train_clips={} val_clips={} in {:.1}s",
        train_items.len(),
        val_items.len(),
        t_prep.elapsed().as_secs_f64()
    );

    // Precompute transposed [257, 40] filterbank matrix on GPU for differentiable mel-L1 loss.
    let fb_40x257 = build_sound_mel_filterbank_40x257();
    let mut fb_257x40 = vec![0.0f32; VOICE_N_BINS * VOICE_MEL_BANDS];
    for m in 0..VOICE_MEL_BANDS {
        for k in 0..VOICE_N_BINS {
            fb_257x40[k * VOICE_MEL_BANDS + m] = fb_40x257[m * VOICE_N_BINS + k];
        }
    }
    let fb_train = Tensor::<2>::from_data(
        TensorData::new(fb_257x40.clone(), [VOICE_N_BINS, VOICE_MEL_BANDS]),
        &device,
    )
    .cast(burn::tensor::FloatDType::F32);
    let fb_eval = Tensor::<2>::from_data(
        TensorData::new(fb_257x40, [VOICE_N_BINS, VOICE_MEL_BANDS]),
        &infer_dev,
    )
    .cast(burn::tensor::FloatDType::F32);
    let inv_fft = 1.0f32 / (VOICE_FFT_SIZE as f32);

    let compute_loss = |p_lm: Tensor<3>,
                        p_cp: Tensor<3>,
                        p_sp: Tensor<3>,
                        m_t: Tensor<3>,
                        lm_t: Tensor<3>,
                        cp_t: Tensor<3>,
                        sp_t: Tensor<3>,
                        bn: usize,
                        fb_2d: Tensor<2>|
     -> Tensor<1> {
        let p_lm = p_lm.cast(burn::tensor::FloatDType::F32);
        let p_cp = p_cp.cast(burn::tensor::FloatDType::F32);
        let p_sp = p_sp.cast(burn::tensor::FloatDType::F32);
        let m_t = m_t.cast(burn::tensor::FloatDType::F32);
        let lm_t = lm_t.cast(burn::tensor::FloatDType::F32);
        let cp_t = cp_t.cast(burn::tensor::FloatDType::F32);
        let sp_t = sp_t.cast(burn::tensor::FloatDType::F32);

        let l_mag = (p_lm.clone() - lm_t.clone()).abs().mean();

        let pred_pow = p_lm
            .clamp(-10.0, 5.0)
            .mul_scalar(2.0)
            .exp()
            .mul_scalar(inv_fft);
        let pred_mel = (pred_pow
            .reshape([bn * SOUND_IMAG_MEL_FRAMES, VOICE_N_BINS])
            .matmul(fb_2d)
            .reshape([bn, SOUND_IMAG_MEL_FRAMES, VOICE_MEL_BANDS])
            .add_scalar(1e-6))
        .log()
        .clamp(-10.0, 5.0);
        let l_mel = (pred_mel - m_t).abs().mean();

        // Time-delta instantaneous frequency phase loss (prevents broadband Hann OLA cancellation).
        let t_end = SOUND_IMAG_MEL_FRAMES;
        let p_cp0 = p_cp.clone().slice([0..bn, 0..(t_end - 1), 0..VOICE_N_BINS]);
        let p_cp1 = p_cp.clone().slice([0..bn, 1..t_end, 0..VOICE_N_BINS]);
        let p_sp0 = p_sp.clone().slice([0..bn, 0..(t_end - 1), 0..VOICE_N_BINS]);
        let p_sp1 = p_sp.clone().slice([0..bn, 1..t_end, 0..VOICE_N_BINS]);
        let g_cp0 = cp_t.clone().slice([0..bn, 0..(t_end - 1), 0..VOICE_N_BINS]);
        let g_cp1 = cp_t.clone().slice([0..bn, 1..t_end, 0..VOICE_N_BINS]);
        let g_sp0 = sp_t.clone().slice([0..bn, 0..(t_end - 1), 0..VOICE_N_BINS]);
        let g_sp1 = sp_t.clone().slice([0..bn, 1..t_end, 0..VOICE_N_BINS]);
        let p_dt_c = p_cp1.clone() * p_cp0.clone() + p_sp1.clone() * p_sp0.clone();
        let p_dt_s = p_sp1 * p_cp0 - p_cp1 * p_sp0;
        let g_dt_c = g_cp1.clone() * g_cp0.clone() + g_sp1.clone() * g_sp0.clone();
        let g_dt_s = g_sp1 * g_cp0 - g_cp1 * g_sp0;
        let lm_t0 = lm_t.clone().slice([0..bn, 0..(t_end - 1), 0..VOICE_N_BINS]);
        let lm_t1 = lm_t.clone().slice([0..bn, 1..t_end, 0..VOICE_N_BINS]);
        let w_t = ((lm_t1 + lm_t0).mul_scalar(0.5).add_scalar(6.0))
            .clamp(0.0, 6.0)
            .div_scalar(6.0);
        let l_if = (((p_dt_c * g_dt_c + p_dt_s * g_dt_s).neg().add_scalar(1.0)) * w_t.clone())
            .sum()
            / w_t.sum().add_scalar(1e-5);

        // Freq-delta group delay phase loss.
        let k_end = VOICE_N_BINS;
        let pk_c0 = p_cp.clone().slice([0..bn, 0..t_end, 0..(k_end - 1)]);
        let pk_c1 = p_cp.clone().slice([0..bn, 0..t_end, 1..k_end]);
        let pk_s0 = p_sp.clone().slice([0..bn, 0..t_end, 0..(k_end - 1)]);
        let pk_s1 = p_sp.clone().slice([0..bn, 0..t_end, 1..k_end]);
        let gk_c0 = cp_t.clone().slice([0..bn, 0..t_end, 0..(k_end - 1)]);
        let gk_c1 = cp_t.clone().slice([0..bn, 0..t_end, 1..k_end]);
        let gk_s0 = sp_t.clone().slice([0..bn, 0..t_end, 0..(k_end - 1)]);
        let gk_s1 = sp_t.clone().slice([0..bn, 0..t_end, 1..k_end]);
        let p_dk_c = pk_c1.clone() * pk_c0.clone() + pk_s1.clone() * pk_s0.clone();
        let p_dk_s = pk_s1 * pk_c0 - pk_c1 * pk_s0;
        let g_dk_c = gk_c1.clone() * gk_c0.clone() + gk_s1.clone() * gk_s0.clone();
        let g_dk_s = gk_s1 * gk_c0 - gk_c1 * gk_s0;
        let lm_k0 = lm_t.clone().slice([0..bn, 0..t_end, 0..(k_end - 1)]);
        let lm_k1 = lm_t.slice([0..bn, 0..t_end, 1..k_end]);
        let w_k = ((lm_k1 + lm_k0).mul_scalar(0.5).add_scalar(6.0))
            .clamp(0.0, 6.0)
            .div_scalar(6.0);
        let l_gd = (((p_dk_c * g_dk_c + p_dk_s * g_dk_s).neg().add_scalar(1.0)) * w_k.clone())
            .sum()
            / w_k.sum().add_scalar(1e-5);

        let l_phase_direct = (p_cp * cp_t + p_sp * sp_t).mean().neg().add_scalar(1.0);
        (l_mag + l_mel.mul_scalar(0.50) + l_if.mul_scalar(0.25) + l_gd.mul_scalar(0.15) + l_phase_direct.mul_scalar(0.05))
            .reshape([1])
    };

    if let Some(parent) = out_ckpt.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create dir '{}': {e}", parent.display()))?;
        }
    }
    let write_meta = |best_epoch: usize, best_val_loss: f32| -> Result<(), String> {
        let meta = serde_json::json!({
            "mel_mode": "sound_scaled_50_7900",
            "corpus": "fsd50k_permissive",
            "shared_esc50_ids": 0,
            "train_clips": train_items.len(),
            "val_clips": val_items.len(),
            "epochs": epochs,
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "seed": seed,
        });
        let text = serde_json::to_string_pretty(&meta)
            .map_err(|e| format!("serialize sound-vocos meta: {e}"))?;
        fs::write(&meta_path, text)
            .map_err(|e| format!("write meta '{}': {e}", meta_path.display()))
    };

    let mut vocos = VoiceVocosModel::new(&VoiceVocosConfig::default(), &device);
    let mut optim = neuroaxis_grounding::init_fp32_master_adamw(
        1.0e-2,
        Some(burn::grad_clipping::GradientClippingConfig::Norm(2.0)),
    );
    let mut best_val = f32::INFINITY;
    let mut best_epoch = 0usize;
    let mut rng = seed ^ 0x50C0_9300;
    let next_u01 = |s: &mut u64| -> f32 {
        *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 40) as f32 / ((1u32 << 24) as f32)
    };
    let mut order: Vec<usize> = (0..train_items.len()).collect();

    for ep in 0..epochs {
        let t_ep = Instant::now();
        for i in (1..order.len()).rev() {
            let j = (next_u01(&mut rng) * (i + 1) as f32) as usize % (i + 1);
            order.swap(i, j);
        }
        let prog = (ep as f64) / (epochs.max(1) as f64);
        let warmup = 0.05;
        let cur_lr = if prog < warmup {
            lr * (prog / warmup).max(0.1)
        } else {
            let c = ((prog - warmup) / (1.0 - warmup)).clamp(0.0, 1.0);
            lr * (0.05 + 0.95 * 0.5 * (1.0 + (std::f64::consts::PI * c).cos()))
        };

        let mut train_acc = Tensor::<1>::zeros([1], &device).cast(burn::tensor::FloatDType::F32);
        let mut n_batches = 0usize;
        for start in (0..order.len()).step_by(batch_size) {
            let end = (start + batch_size).min(order.len());
            let bn = end - start;
            let mut m_flat = Vec::with_capacity(bn * SOUND_IMAG_MEL_FRAMES * VOICE_MEL_BANDS);
            let mut lm_flat = Vec::with_capacity(bn * SOUND_IMAG_MEL_FRAMES * VOICE_N_BINS);
            let mut cp_flat = Vec::with_capacity(bn * SOUND_IMAG_MEL_FRAMES * VOICE_N_BINS);
            let mut sp_flat = Vec::with_capacity(bn * SOUND_IMAG_MEL_FRAMES * VOICE_N_BINS);
            for &idx in &order[start..end] {
                let it = &train_items[idx];
                m_flat.extend_from_slice(&it.mel);
                lm_flat.extend_from_slice(&it.log_mag);
                cp_flat.extend_from_slice(&it.cos_p);
                sp_flat.extend_from_slice(&it.sin_p);
            }
            let m_t = Tensor::<3>::from_data(
                TensorData::new(m_flat, [bn, SOUND_IMAG_MEL_FRAMES, VOICE_MEL_BANDS]),
                &device,
            );
            let lm_t = Tensor::<3>::from_data(
                TensorData::new(lm_flat, [bn, SOUND_IMAG_MEL_FRAMES, VOICE_N_BINS]),
                &device,
            );
            let cp_t = Tensor::<3>::from_data(
                TensorData::new(cp_flat, [bn, SOUND_IMAG_MEL_FRAMES, VOICE_N_BINS]),
                &device,
            );
            let sp_t = Tensor::<3>::from_data(
                TensorData::new(sp_flat, [bn, SOUND_IMAG_MEL_FRAMES, VOICE_N_BINS]),
                &device,
            );
            let (p_lm, p_cp, p_sp) = vocos.forward(m_t.clone());
            let loss = compute_loss(p_lm, p_cp, p_sp, m_t, lm_t, cp_t, sp_t, bn, fb_train.clone());
            train_acc = train_acc + loss.clone().detach();
            let grads = GradientsParams::from_grads(loss.backward(), &vocos);
            vocos = optim.step(cur_lr, vocos, grads);
            n_batches += 1;
        }
        let train_sum = train_acc
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| format!("train loss scalar: {e}"))?[0];
        if !train_sum.is_finite() {
            return Err(format!("non-finite sound-vocos loss at epoch {}", ep + 1));
        }
        let train_mean = train_sum / n_batches.max(1) as f32;

        let should_val = ep == 0 || (ep + 1) % 5 == 0 || ep + 1 == epochs;
        if should_val {
            let eval_m = vocos.valid().to_device(&infer_dev);
            let mut val_acc = Tensor::<1>::zeros([1], &infer_dev).cast(burn::tensor::FloatDType::F32);
            let mut val_n = 0usize;
            for start in (0..val_items.len()).step_by(batch_size) {
                let end = (start + batch_size).min(val_items.len());
                let bn = end - start;
                let mut m_flat = Vec::with_capacity(bn * SOUND_IMAG_MEL_FRAMES * VOICE_MEL_BANDS);
                let mut lm_flat = Vec::with_capacity(bn * SOUND_IMAG_MEL_FRAMES * VOICE_N_BINS);
                let mut cp_flat = Vec::with_capacity(bn * SOUND_IMAG_MEL_FRAMES * VOICE_N_BINS);
                let mut sp_flat = Vec::with_capacity(bn * SOUND_IMAG_MEL_FRAMES * VOICE_N_BINS);
                for it in &val_items[start..end] {
                    m_flat.extend_from_slice(&it.mel);
                    lm_flat.extend_from_slice(&it.log_mag);
                    cp_flat.extend_from_slice(&it.cos_p);
                    sp_flat.extend_from_slice(&it.sin_p);
                }
                let m_t = Tensor::<3>::from_data(
                    TensorData::new(m_flat, [bn, SOUND_IMAG_MEL_FRAMES, VOICE_MEL_BANDS]),
                    &infer_dev,
                );
                let lm_t = Tensor::<3>::from_data(
                    TensorData::new(lm_flat, [bn, SOUND_IMAG_MEL_FRAMES, VOICE_N_BINS]),
                    &infer_dev,
                );
                let cp_t = Tensor::<3>::from_data(
                    TensorData::new(cp_flat, [bn, SOUND_IMAG_MEL_FRAMES, VOICE_N_BINS]),
                    &infer_dev,
                );
                let sp_t = Tensor::<3>::from_data(
                    TensorData::new(sp_flat, [bn, SOUND_IMAG_MEL_FRAMES, VOICE_N_BINS]),
                    &infer_dev,
                );
                let (p_lm, p_cp, p_sp) = eval_m.forward(m_t.clone());
                let loss =
                    compute_loss(p_lm, p_cp, p_sp, m_t, lm_t, cp_t, sp_t, bn, fb_eval.clone());
                val_acc = val_acc + loss;
                val_n += 1;
            }
            let val_sum = val_acc
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .map_err(|e| format!("val loss scalar: {e}"))?[0];
            let val_mean = val_sum / val_n.max(1) as f32;
            let saved_tag = if val_mean < best_val {
                best_val = val_mean;
                best_epoch = ep + 1;
                vocos
                    .save_checkpoint(&out_ckpt)
                    .map_err(|e| format!("save sound-vocos checkpoint: {e}"))?;
                write_meta(best_epoch, best_val)?;
                " *BEST*"
            } else {
                ""
            };
            println!(
                "Epoch {:3}/{:3} | lr={cur_lr:.2e} | train_loss={train_mean:.4} | val_loss={val_mean:.4} | {:.1}s{saved_tag}",
                ep + 1,
                epochs,
                t_ep.elapsed().as_secs_f64()
            );
        } else {
            println!(
                "Epoch {:3}/{:3} | lr={cur_lr:.2e} | train_loss={train_mean:.4} | {:.1}s",
                ep + 1,
                epochs,
                t_ep.elapsed().as_secs_f64()
            );
        }
    }
    write_meta(best_epoch, best_val)?;
    println!(
        "Saved {} + {} (best_epoch={best_epoch}, best_val={best_val:.4}) in {:.1}s",
        out_ckpt.display(),
        meta_path.display(),
        t_total.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Milestone 94 (`VISION-4`): Trains a compact `< 1 MiB` [`MotionRegimeLoraBank`] on consecutive
/// `(frame_{k-1}, z_k) -> frame_k` transitions from `SimWorld2D::default_arena` and `PushBlockSim`
/// (seeds `0..push_episodes`, strictly disjoint from `detour_arena` and eval seeds `>= 10_000`).
///
/// Both `vision_encoder_512d.bpk` and `imagination_arm_c_ref_512d.bpk` remain strictly frozen.
pub(crate) fn run_train_imagination_lora(args: &[String]) -> Result<(), String> {
    use std::io::Write;
    use burn::optim::GradientsParams;
    use burn::tensor::{Tensor, TensorData};
    use neuroaxis_workspace::{
        MOTION_LORA_CKPT_BASENAME, MOTION_LORA_MAX_BYTES, MotionRegimeLoraBank,
        PushBlockSim, RefGuidedImaginationRenderer, SimWorld2D, VISION_INPUT_SIZE,
        VisualMonitorEncoder, rgb_frame_to_chw,
    };

    let epochs = parse_usize_flag(args, "--epochs", 15)?;
    let sim_episodes = parse_usize_flag(args, "--sim-episodes", 64)?;
    let push_episodes = parse_usize_flag(args, "--push-episodes", 64)?;
    let horizon = parse_usize_flag(args, "--horizon", 16)?;
    let batch_size = parse_usize_flag(args, "--batch-size", 16)?;
    let lr_max = parse_f32_flag(args, "--lr", 5e-4)? as f64;
    let lr_min = (lr_max * 0.1).max(1e-6);
    let p_drop = parse_f32_flag(args, "--p-drop", 0.15)?;
    let ref_noise = parse_f32_flag(args, "--ref-noise", 0.03)?;
    let dynamic_weight = parse_f32_flag(args, "--dynamic-weight", 2.0)?;
    let out_override = parse_optional_path_flag(args, "--out")?;

    let data_root = default_data_root();
    let ckpt_dir = parse_optional_path_flag(args, "--out-dir")?
        .unwrap_or_else(|| data_root.join("checkpoints"));
    let _ = std::fs::create_dir_all(&ckpt_dir);
    let arm_c_ckpt = ckpt_dir.join(format!("imagination_arm_c_ref_{DEFAULT_CONCEPT_DIM}d.bpk"));
    let out_ckpt = out_override.unwrap_or_else(|| {
        ckpt_dir.join(format!("{MOTION_LORA_CKPT_BASENAME}_{DEFAULT_CONCEPT_DIM}d.bpk"))
    });
    if !arm_c_ckpt.is_file() {
        return Err(format!("missing frozen Arm C checkpoint '{}'", arm_c_ckpt.display()));
    }

    let arm_c_bytes_before = fs::read(&arm_c_ckpt).map_err(|e| format!("read arm_c ckpt: {e}"))?;

    let (gpu_device, adapter_desc) = init_gpu_device()?;
    print_hardware_report(&adapter_desc);
    let infer_device = gpu_device.clone().without_autodiff();
    let train_device = gpu_device.clone().autodiff();

    let (vis_enc, vis_ckpt) =
        VisualMonitorEncoder::load_preferred(&ckpt_dir, DEFAULT_CONCEPT_DIM, &infer_device)
            .map_err(|e| format!("load vision encoder: {e}"))?;
    let vis_bytes_before = fs::read(&vis_ckpt).map_err(|e| format!("read vis ckpt: {e}"))?;
    println!("Using frozen vision encoder: {} ({})", vis_enc.label(), vis_ckpt.display());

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

    // Scripted action schedule mixing pauses (static), smooth turns, and forward motion.
    let scripted_action = |ep: usize, step: usize| -> (f32, f32) {
        let phase = (ep * 5 + step) % 10;
        if phase == 0 || phase == 5 {
            (0.0, 0.0)
        } else if phase.is_multiple_of(3) {
            (0.55, 0.45 * if ep.is_multiple_of(2) { 1.0 } else { -1.0 })
        } else {
            (0.85, 0.12 * ((step as f32 * 0.7 + ep as f32).sin()))
        }
    };

    println!(
        "=== M94: Generating train-only episodes: SimWorld2D::default_arena ({sim_episodes}x{horizon}) + PushBlockSim ({push_episodes}x{horizon}, seeds 0..{push_episodes}) ==="
    );
    // Keep episodes grouped for strict episode-level 90/10 train/val split.
    struct EpData {
        frames_01: Vec<Vec<f32>>,
        zs: Vec<Vec<f32>>,
    }
    let mut all_eps: Vec<EpData> = Vec::with_capacity(sim_episodes + push_episodes);
    for ep in 0..sim_episodes {
        let mut world = SimWorld2D::default_arena();
        let angle = (ep as f32) * (std::f32::consts::TAU / (sim_episodes.max(1) as f32));
        world.reset_pose(
            5.0 + 1.8 * angle.cos(),
            5.0 + 1.8 * angle.sin(),
            angle + 0.5,
        );
        let mut frames = Vec::with_capacity(horizon + 1);
        if let Ok(f0) = world.render_egocentric_rgb() {
            frames.push(enc_to_01(&rgb_frame_to_chw(&f0)));
        }
        for s in 0..horizon {
            let (fwd, yaw) = scripted_action(ep, s);
            let _ = world.step_axes(fwd, yaw, 0.0);
            if let Ok(fk) = world.render_egocentric_rgb() {
                frames.push(enc_to_01(&rgb_frame_to_chw(&fk)));
            }
        }
        if frames.len() >= 2 {
            let zs = encode_frames(&frames)?;
            all_eps.push(EpData {
                frames_01: frames,
                zs,
            });
        }
    }
    for ep in 0..push_episodes {
        // Strictly seed < 10_000 (eval uses 10_000..10_000+N).
        let mut sim = PushBlockSim::new(ep as u64);
        let mut frames = Vec::with_capacity(horizon + 1);
        frames.push(enc_to_01(&rgb_frame_to_chw(&sim.render_rgb(VISION_INPUT_SIZE as u32))));
        for s in 0..horizon {
            let (fwd, yaw) = scripted_action(ep + 1000, s);
            let _ = sim.step(fwd, yaw);
            frames.push(enc_to_01(&rgb_frame_to_chw(&sim.render_rgb(VISION_INPUT_SIZE as u32))));
        }
        if frames.len() >= 2 {
            let zs = encode_frames(&frames)?;
            all_eps.push(EpData {
                frames_01: frames,
                zs,
            });
        }
    }

    let mut train_pairs: Vec<(usize, usize)> = Vec::new();
    let mut val_pairs: Vec<(usize, usize)> = Vec::new();
    for (ei, ep) in all_eps.iter().enumerate() {
        let is_val = ei % 10 == 9;
        for t in 0..(ep.frames_01.len() - 1) {
            if is_val {
                val_pairs.push((ei, t));
            } else {
                train_pairs.push((ei, t));
            }
        }
    }
    println!(
        "Transitions: train={} | val={} (episode-disjoint 90/10 split)",
        train_pairs.len(),
        val_pairs.len()
    );

    // Keep base on autodiff device so grads flow through frozen UNet back to early LoRA adapters,
    // while passing ONLY `GradientsParams::from_grads(grads, &lora)` to the optimizer.
    let base_ref = RefGuidedImaginationRenderer::new(DEFAULT_CONCEPT_DIM, &train_device)
        .load_checkpoint(&arm_c_ckpt)
        .map_err(|e| format!("load arm_c ckpt: {e}"))?;
    let base_ref_valid = base_ref.clone().valid().to_device(&infer_device);
    let mut lora = MotionRegimeLoraBank::new(DEFAULT_CONCEPT_DIM, &train_device);
    println!(
        "MotionRegimeLoraBank: {} experts, {} params ({:.1} KiB FP32)",
        lora.num_experts(),
        lora.num_params(),
        (lora.num_params() * 4) as f32 / 1024.0
    );

    let mut optim = neuroaxis_grounding::init_fp32_master_adamw(1e-4_f32, None);
    let steps_per_epoch = train_pairs.len().div_ceil(batch_size).max(1);
    let total_steps = (epochs * steps_per_epoch).max(1);
    let mut global_step = 0usize;
    let mut best_val = f32::INFINITY;
    let mut best_epoch = 0usize;
    let mut order: Vec<usize> = (0..train_pairs.len()).collect();
    let t_total = Instant::now();

    let build_batch = |pairs: &[(usize, usize)], dev: &Device| -> (Tensor<4>, Tensor<4>, Tensor<2>, Tensor<2>) {
        let b = pairs.len();
        let px = 3 * VISION_INPUT_SIZE * VISION_INPUT_SIZE;
        let mut prev_flat = Vec::with_capacity(b * px);
        let mut next_flat = Vec::with_capacity(b * px);
        let mut zp_flat = Vec::with_capacity(b * DEFAULT_CONCEPT_DIM);
        let mut zn_flat = Vec::with_capacity(b * DEFAULT_CONCEPT_DIM);
        for &(ei, t) in pairs {
            prev_flat.extend_from_slice(&all_eps[ei].frames_01[t]);
            next_flat.extend_from_slice(&all_eps[ei].frames_01[t + 1]);
            zp_flat.extend_from_slice(&all_eps[ei].zs[t]);
            zn_flat.extend_from_slice(&all_eps[ei].zs[t + 1]);
        }
        (
            Tensor::<4>::from_data(TensorData::new(prev_flat, [b, 3, VISION_INPUT_SIZE, VISION_INPUT_SIZE]), dev),
            Tensor::<4>::from_data(TensorData::new(next_flat, [b, 3, VISION_INPUT_SIZE, VISION_INPUT_SIZE]), dev),
            Tensor::<2>::from_data(TensorData::new(zp_flat, [b, DEFAULT_CONCEPT_DIM]), dev),
            Tensor::<2>::from_data(TensorData::new(zn_flat, [b, DEFAULT_CONCEPT_DIM]), dev),
        )
    };

    for ep in 0..epochs {
        let t_ep = Instant::now();
        // Deterministic Fisher-Yates shuffle.
        let mut s = 0x9494_0000_u64.wrapping_add(ep as u64 * 131);
        for i in (1..order.len()).rev() {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let j = ((s >> 32) as usize) % (i + 1);
            order.swap(i, j);
        }

        let mut train_sum = 0.0_f64;
        let mut train_cnt = 0usize;
        for chunk in order.chunks(batch_size) {
            let batch_pairs: Vec<(usize, usize)> = chunk.iter().map(|&idx| train_pairs[idx]).collect();
            let (prev_t, next_t, zp_t, zn_t) = build_batch(&batch_pairs, &train_device);
            let progress = (global_step as f64) / (total_steps as f64);
            let cur_lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + (std::f64::consts::PI * progress).cos());
            let loss = base_ref.rectified_flow_rollout_lora_loss(
                prev_t,
                next_t,
                zp_t,
                zn_t,
                &lora,
                p_drop,
                ref_noise,
                dynamic_weight,
                global_step as u64,
            );
            let lv = loss.clone().into_scalar::<f32>();
            if lv.is_finite() {
                train_sum += lv as f64;
                train_cnt += 1;
            }
            let grads = GradientsParams::from_grads(loss.backward(), &lora);
            lora = optim.step(cur_lr, lora, grads);
            global_step += 1;
        }
        let train_mean = if train_cnt > 0 { (train_sum / train_cnt as f64) as f32 } else { 0.0 };

        // Validation loss (deterministic, non-autodiff, no ref dropout or noise).
        let lora_valid = lora.clone().valid().to_device(&infer_device);
        let mut val_sum = 0.0_f64;
        let mut val_cnt = 0usize;
        for (vi, chunk) in val_pairs.chunks(batch_size).enumerate() {
            let (prev_t, next_t, zp_t, zn_t) = build_batch(chunk, &infer_device);
            let loss = base_ref_valid.rectified_flow_rollout_lora_loss(
                prev_t,
                next_t,
                zp_t,
                zn_t,
                &lora_valid,
                0.0,
                0.0,
                dynamic_weight,
                900_000 + vi as u64,
            );
            let lv = loss.into_scalar::<f32>();
            if lv.is_finite() {
                val_sum += lv as f64;
                val_cnt += 1;
            }
        }
        let val_mean = if val_cnt > 0 { (val_sum / val_cnt as f64) as f32 } else { train_mean };
        let mut saved_tag = "";
        if val_mean < best_val {
            best_val = val_mean;
            best_epoch = ep + 1;
            lora.save_checkpoint(&out_ckpt)
                .map_err(|e| format!("save lora ckpt: {e}"))?;
            saved_tag = " *saved*";
        }
        let cur_lr = lr_min
            + 0.5 * (lr_max - lr_min) * (1.0 + (std::f64::consts::PI * (global_step as f64 / total_steps as f64)).cos());
        println!(
            "Epoch {:2}/{:2} | lr={cur_lr:.2e} | train_loss={train_mean:.4} | val_loss={val_mean:.4} | {:.1}s{saved_tag}",
            ep + 1,
            epochs,
            t_ep.elapsed().as_secs_f64()
        );
        let _ = std::io::stdout().flush();
    }

    let out_bytes = fs::metadata(&out_ckpt)
        .map_err(|e| format!("lora metadata: {e}"))?
        .len() as usize;
    if out_bytes >= MOTION_LORA_MAX_BYTES {
        return Err(format!(
            "M94 GATE VIOLATION: LoRA size {out_bytes} bytes >= 1 MiB ({MOTION_LORA_MAX_BYTES})"
        ));
    }

    let vis_bytes_after = fs::read(&vis_ckpt).map_err(|e| format!("re-read vis ckpt: {e}"))?;
    let arm_c_bytes_after = fs::read(&arm_c_ckpt).map_err(|e| format!("re-read arm_c ckpt: {e}"))?;
    if vis_bytes_before != vis_bytes_after || arm_c_bytes_before != arm_c_bytes_after {
        return Err("INVARIANT VIOLATION: frozen vision_encoder or arm_c checkpoint changed!".to_string());
    }

    println!(
        "Saved {} ({} bytes = {:.2} KiB < 1 MiB, best_epoch={best_epoch}, best_val={best_val:.4}) in {:.1}s | frozen_hashes_unchanged=true",
        out_ckpt.display(),
        out_bytes,
        (out_bytes as f32) / 1024.0,
        t_total.elapsed().as_secs_f64()
    );
    Ok(())
}


/// `neuroaxis-cli train speaker [--epochs N] [--batch-size N] [--lr F] [--max-clips N] [--out <path>]` (`M79`).
pub fn run_train_wernicke_cli(args: &[String]) -> Result<(), String> {
    let mut cfg = neuroaxis_workspace::WernickeTrainConfig::default();
    let mut out_path = PathBuf::from(neuroaxis_workspace::WERNICKE_CHECKPOINT_REL);
    let mut ctx_path = PathBuf::from("data/checkpoints/contextual_text_512d.bpk");
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--epochs" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.epochs = v.parse().map_err(|e| format!("invalid --epochs: {e}"))?;
                }
            }
            "--batch-size" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.batch_size = v
                        .parse()
                        .map_err(|e| format!("invalid --batch-size: {e}"))?;
                }
            }
            "--lr" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.lr = v.parse().map_err(|e| format!("invalid --lr: {e}"))?;
                }
            }
            "--max-massive" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.max_massive_per_lang = v
                        .parse()
                        .map_err(|e| format!("invalid --max-massive: {e}"))?;
                }
            }
            "--synthetic" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.synthetic_per_lang = v
                        .parse()
                        .map_err(|e| format!("invalid --synthetic: {e}"))?;
                }
            }
            "--seed" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.seed = v.parse().map_err(|e| format!("invalid --seed: {e}"))?;
                }
            }
            "--ctx-ckpt" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    ctx_path = PathBuf::from(v);
                }
            }
            "--out" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    out_path = PathBuf::from(v);
                }
            }
            "--out-dir" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    let dir = PathBuf::from(v);
                    let _ = std::fs::create_dir_all(&dir);
                    out_path = dir.join("wernicke_512d.bpk");
                    ctx_path = dir.join("contextual_text_512d.bpk");
                }
            }
            "--help" | "-h" => {
                println!(
                    "USAGE: neuroaxis-cli train wernicke [--epochs N] [--batch-size N] [--lr F] [--max-massive N] [--synthetic N] [--seed N] [--ctx-ckpt PATH] [--out PATH] [--out-dir DIR]"
                );
                return Ok(());
            }
            other => return Err(format!("unknown flag for `train wernicke`: {other}")),
        }
        i += 1;
    }

    let device = Device::default();
    let report = neuroaxis_workspace::train_wernicke(
        ctx_path.is_file().then_some(ctx_path.as_path()),
        &out_path,
        &cfg,
        &device,
    )
    .map_err(|e| format!("train wernicke failed: {e}"))?;

    println!(
        "=== M98 Neural Wernicke Training Complete ===\n\
         params={} | size={:.2} MB | train={} val={} (massive={}, synth={}, eval_overlap={})\n\
         best_val_act_f1={:.2}% | best_val_span_f1={:.2}% | final_loss={:.4} | elapsed={:.1}s | saved={}",
        report.param_count,
        report.checkpoint_bytes as f64 / (1024.0 * 1024.0),
        report.train_samples,
        report.val_samples,
        report.massive_train_count,
        report.synthetic_train_count,
        report.eval_overlap,
        report.best_val_macro_act_f1 * 100.0,
        report.best_val_macro_span_f1 * 100.0,
        report.final_loss,
        report.elapsed_secs,
        report.checkpoint_path
    );
    Ok(())
}

pub fn run_train_discourse_director_cli(args: &[String]) -> Result<(), String> {
    let mut cfg = neuroaxis_workspace::DiscourseDirectorTrainConfig::default();
    let mut out_path = PathBuf::from(neuroaxis_workspace::DISCOURSE_DIRECTOR_CHECKPOINT_REL);
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--epochs" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.epochs = v.parse().map_err(|e| format!("invalid --epochs: {e}"))?;
                }
            }
            "--batch-size" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.batch_size = v
                        .parse()
                        .map_err(|e| format!("invalid --batch-size: {e}"))?;
                }
            }
            "--lr" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.lr = v.parse().map_err(|e| format!("invalid --lr: {e}"))?;
                }
            }
            "--max-per-lang" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.max_per_lang = v
                        .parse()
                        .map_err(|e| format!("invalid --max-per-lang: {e}"))?;
                }
            }
            "--seed" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.seed = v.parse().map_err(|e| format!("invalid --seed: {e}"))?;
                }
            }
            "--out" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    out_path = PathBuf::from(v);
                }
            }
            "--out-dir" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    let dir = PathBuf::from(v);
                    let _ = std::fs::create_dir_all(&dir);
                    out_path = dir.join("discourse_director_512d.bpk");
                }
            }
            "--help" | "-h" => {
                println!(
                    "USAGE: neuroaxis-cli train discourse-director [--epochs N] [--batch-size N] [--lr F] [--max-per-lang N] [--seed N] [--out PATH] [--out-dir DIR]"
                );
                return Ok(());
            }
            other => return Err(format!("unknown flag for `train discourse-director`: {other}")),
        }
        i += 1;
    }

    let (device, adapter_desc) = init_gpu_device()?;
    print_hardware_report(&adapter_desc);
    let data_root = default_data_root();
    let report = neuroaxis_workspace::train_discourse_director(
        &data_root,
        &out_path,
        &cfg,
        &device,
    )
    .map_err(|e| format!("train discourse-director failed: {e}"))?;

    println!(
        "=== M109 JEPA-2 Discourse Director Training Complete ===\n\
         params={} | size={:.2} MiB | train_traj={} val_traj={} train_trans={} val_trans={} eval_overlap={}\n\
         best_val_cos={:.4} | best_val_yield_f1={:.2}% | final_loss={:.4} | elapsed={:.1}s | saved={}",
        report.param_count,
        report.checkpoint_bytes as f64 / (1024.0 * 1024.0),
        report.train_samples,
        report.val_samples,
        report.train_transitions,
        report.val_transitions,
        report.eval_overlap,
        report.best_val_cosine,
        report.best_val_yield_f1 * 100.0,
        report.final_loss,
        report.elapsed_secs,
        report.checkpoint_path
    );
    Ok(())
}

pub fn run_train_speaker_cli(args: &[String]) -> Result<(), String> {
    let mut cfg = neuroaxis_workspace::speaker_encoder::SpeakerTrainConfig::default();
    let mut out_path = PathBuf::from(
        neuroaxis_workspace::speaker_encoder::SPEAKER_ENCODER_CHECKPOINT_REL,
    );
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--epochs" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.epochs = v.parse().map_err(|e| format!("invalid --epochs: {e}"))?;
                }
            }
            "--batch-size" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.batch_size = v
                        .parse()
                        .map_err(|e| format!("invalid --batch-size: {e}"))?;
                }
            }
            "--lr" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.lr = v.parse().map_err(|e| format!("invalid --lr: {e}"))?;
                }
            }
            "--max-clips" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.max_clips_per_speaker = v
                        .parse()
                        .map_err(|e| format!("invalid --max-clips: {e}"))?;
                }
            }
            "--max-speakers" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.max_speakers = v
                        .parse()
                        .map_err(|e| format!("invalid --max-speakers: {e}"))?;
                }
            }
            "--seed" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.seed = v.parse().map_err(|e| format!("invalid --seed: {e}"))?;
                }
            }
            "--out" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    out_path = PathBuf::from(v);
                }
            }
            "--help" | "-h" => {
                println!(
                    "USAGE: neuroaxis-cli train speaker [--epochs N] [--batch-size N] [--lr F] [--max-clips N] [--max-speakers N] [--seed N] [--out <path>]"
                );
                return Ok(());
            }
            other => return Err(format!("unknown flag for `train speaker`: {other}")),
        }
        i += 1;
    }

    let train_sc = PathBuf::from("data/train/speech_commands_v2");
    let device = Device::default();
    let report = neuroaxis_workspace::speaker_encoder::train_speaker_encoder(
        &train_sc,
        &out_path,
        &cfg,
        &device,
    )
    .map_err(|e| format!("train speaker failed: {e}"))?;

    println!(
        "=== M79 SpeakerEncoder Training Complete ===\n\
         params={} | train_spks={} ({} clips) val_spks={} ({} clips)\n\
         best_val_EER={:.2}% (thr={:.3}) | final_loss={:.4} | elapsed={:.1}s | saved={}",
        report.param_count,
        report.train_speakers,
        report.train_clips,
        report.val_speakers,
        report.val_clips,
        report.best_val_eer * 100.0,
        report.best_val_threshold,
        report.final_loss,
        report.elapsed_secs,
        report.checkpoint_path
    );
    Ok(())
}

/// M84: Controlled A/B evaluating ESC-50-safe FSD50K SSL pretraining followed by
/// `train_audio_encoder_joint` fine-tuning vs a matched joint-from-scratch control.
/// Saves Arm A and Arm B strictly under `data/checkpoints_research/` (never overwrites frozen weights).
pub fn run_train_fsd50k(args: &[String]) -> Result<(), String> {
    use neuroaxis_ingest::{Esc50SourceFilter, Fsd50kManifest};
    use neuroaxis_workspace::{
        EncoderTrainConfig, Esc50Dataset, NeuralAudioEncoder, SpeechCommandsDataset,
        evaluate_audio_subset, load_fsd50k_mel_clips, pretrain_audio_encoder_fsd50k_ssl,
        train_audio_encoder_joint,
    };

    let mut max_clips = 16_384usize;
    let mut ssl_epochs = 6usize;
    let mut audio_epochs = 30usize;
    let mut ssl_batch_size = 128usize;
    let mut ssl_lr = 1e-3f64;
    let mut max_speech_per_class = 250usize;
    let mut permissive_only = false;
    let mut skip_arm_a = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--max-clips" => {
                i += 1;
                max_clips = args
                    .get(i)
                    .ok_or("missing value for --max-clips")?
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --max-clips: {e}"))?;
            }
            "--ssl-epochs" => {
                i += 1;
                ssl_epochs = args
                    .get(i)
                    .ok_or("missing value for --ssl-epochs")?
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --ssl-epochs: {e}"))?;
            }
            "--audio-epochs" => {
                i += 1;
                audio_epochs = args
                    .get(i)
                    .ok_or("missing value for --audio-epochs")?
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --audio-epochs: {e}"))?;
            }
            "--ssl-batch-size" => {
                i += 1;
                ssl_batch_size = args
                    .get(i)
                    .ok_or("missing value for --ssl-batch-size")?
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --ssl-batch-size: {e}"))?;
            }
            "--ssl-lr" => {
                i += 1;
                ssl_lr = args
                    .get(i)
                    .ok_or("missing value for --ssl-lr")?
                    .parse::<f64>()
                    .map_err(|e| format!("invalid --ssl-lr: {e}"))?;
            }
            "--max-speech-per-class" => {
                i += 1;
                max_speech_per_class = args
                    .get(i)
                    .ok_or("missing value for --max-speech-per-class")?
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --max-speech-per-class: {e}"))?;
            }
            "--permissive-only" => {
                permissive_only = true;
            }
            "--skip-arm-a" => {
                skip_arm_a = true;
            }
            other => return Err(format!("unknown flag for `train fsd50k`: {other}")),
        }
        i += 1;
    }

    let data_root = default_data_root();
    let datasets_dir = neuroaxis_ingest::resolve_train_dir(&data_root);
    let eval_dir = data_root.join("eval");
    let ckpt_dir = data_root.join("checkpoints");
    let out_dir = data_root.join("checkpoints_research");
    let _ = fs::create_dir_all(&out_dir);

    let esc_train_csv = datasets_dir.join("esc50/meta/esc50.csv");
    let esc_eval_csv = eval_dir.join("esc50/meta/esc50.csv");
    let fsd_dev_csv = datasets_dir.join("fsd50k/FSD50K.ground_truth/dev.csv");
    let fsd_info = datasets_dir.join("fsd50k/FSD50K.metadata/dev_clips_info_FSD50K.json");
    let fsd_audio_dir = datasets_dir.join("fsd50k/FSD50K.dev_audio");

    let filter = Esc50SourceFilter::from_csv_paths(&[esc_train_csv, esc_eval_csv])
        .map_err(|e| format!("ESC-50 filter error: {e}"))?;
    let manifest = Fsd50kManifest::load_safe(
        &fsd_dev_csv,
        if fsd_info.exists() {
            Some(&fsd_info)
        } else {
            None
        },
        &filter,
        permissive_only,
    )
    .map_err(|e| format!("FSD50K manifest error: {e}"))?;

    if manifest.report.shared_ids_in_kept != 0 {
        return Err("ESC-50 leakage guard failed: shared_ids_in_kept != 0".to_string());
    }
    let mut train_ids: Vec<String> = manifest
        .entries
        .iter()
        .filter(|e| e.split == "train")
        .map(|e| e.freesound_id.clone())
        .collect();
    // Deterministic Fisher-Yates shuffle (SplitMix64) so `--max-clips` is class-uniform
    let mut rng = 0x84f5_d50b_2026_1220u64;
    let mut next_rand = || {
        rng = rng.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };
    for idx in (1..train_ids.len()).rev() {
        let j = (next_rand() as usize) % (idx + 1);
        train_ids.swap(idx, j);
    }

    println!(
        "=== M84 FSD50K Safe Manifest ===\n  total_dev={} dropped_esc50={} kept={} safe_train={} excluded_ids={} shared_in_kept={} permissive_only={}",
        manifest.report.total_dev_clips,
        manifest.report.dropped_esc50_overlap,
        manifest.report.kept_clips,
        train_ids.len(),
        manifest.report.excluded_esc50_ids,
        manifest.report.shared_ids_in_kept,
        permissive_only
    );

    let t0 = std::time::Instant::now();
    let fsd_mels = load_fsd50k_mel_clips(&fsd_audio_dir, &train_ids, max_clips)
        .map_err(|e| format!("failed loading FSD50K wav clips: {e}"))?;
    println!(
        "Loaded {} shuffled ESC-50-safe FSD50K train log-mel clips in {:.2}s (max_clips={}).",
        fsd_mels.len(),
        t0.elapsed().as_secs_f64(),
        max_clips
    );

    let (gpu_device, adapter_desc) = init_gpu_device()?;
    print_hardware_report(&adapter_desc);
    let infer_device = gpu_device.clone().without_autodiff();
    let train_device = gpu_device.clone().autodiff();

    let grounding_ckpt = {
        let staged = out_dir.join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM));
        if staged.is_file() {
            staged
        } else {
            ckpt_dir.join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM))
        }
    };
    let grounding_model = ConceptualGroundingModel::new(DEFAULT_CONCEPT_DIM, &infer_device)
        .load_checkpoint(&grounding_ckpt)
        .map_err(|e| format!("load grounding failed: {e}"))?;

    // Load held-out ESC-50 Fold 5 eval + SpeechCmd train/val (zero ESC-50 train reads in H3).
    let esc_eval = Esc50Dataset::load_eval_only_dir(&eval_dir.join("esc50"))
        .map_err(|e| format!("ESC-50 eval_only load failed: {e}"))?;
    let esc_eval_enc = encode_esc50_targets(&grounding_model, &esc_eval, &infer_device)?;
    let esc_enc = esc_eval_enc.clone();
    let esc_num = esc_eval.categories.len();
    let sc = SpeechCommandsDataset::load_train_val(&datasets_dir, max_speech_per_class, 20)
        .map_err(|e| format!("Speech Commands v2 train_val load failed: {e}"))?;
    let sc_glosses: Vec<String> = sc
        .categories
        .iter()
        .map(|w| format!("spoken word {w} speech voice audio command"))
        .collect();
    let sc_flat = encode_raw_glosses_matrix(&grounding_model, &sc_glosses, &infer_device)
        .map_err(|e| format!("Speech Commands prompt encoding failed: {e}"))?;
    let sc_class_embs: Vec<Vec<f32>> = sc_flat
        .as_chunks::<DEFAULT_CONCEPT_DIM>()
        .0
        .iter()
        .map(|row| row.to_vec())
        .collect();

    let mut all_audio_embs = esc_enc.class_embs.clone();
    all_audio_embs.extend(sc_class_embs.iter().cloned());

    let map_sc = |recs: &[neuroaxis_workspace::SpeechCommandRecord]| -> Vec<AudioClassSample> {
        recs.iter()
            .map(|r| AudioClassSample {
                mel_40x64: r.mel_40x64.clone(),
                raw_64: vec![0.0; 64],
                class_idx: esc_num + r.target,
            })
            .collect()
    };
    let sc_train_samples = map_sc(&sc.train);
    let sc_val_samples = map_sc(&sc.test);

    // Load held-out eval sets once for apples-to-apples comparison across all 3 models
    let esc_eval = Esc50Dataset::load_eval_only_dir(&eval_dir.join("esc50"))
        .map_err(|e| format!("ESC-50 eval_only load failed: {e}"))?;
    let esc_eval_enc = encode_esc50_targets(&grounding_model, &esc_eval, &infer_device)?;
    let sc_eval =
        SpeechCommandsDataset::load_eval_only_dir(&eval_dir.join("speech_commands_v2"), 10)
            .map_err(|e| format!("SpeechCmd eval_only load failed: {e}"))?;
    let sc_eval_samples: Vec<AudioClassSample> = sc_eval
        .test
        .iter()
        .map(|r| AudioClassSample {
            mel_40x64: r.mel_40x64.clone(),
            raw_64: vec![0.0; 64],
            class_idx: r.target,
        })
        .collect();

    println!(
        "Splits ready: ESC train={}/val={} / Fold5-eval={} | SpeechCmd train={}/val={}/test={}",
        esc_enc.train.len(),
        esc_enc.test.len(),
        esc_eval_enc.test.len(),
        sc_train_samples.len(),
        sc_val_samples.len(),
        sc_eval_samples.len()
    );

    let eval_model = |label: &str, model: &NeuralAudioEncoder| -> Result<(f32, f32, f32, f32), String> {
        let (e_t1, e_t5, e_cos) = evaluate_audio_subset(
            model,
            &esc_eval_enc.test,
            &esc_eval_enc.class_embs,
            0,
            &infer_device,
        )
        .map_err(|e| format!("ESC-50 eval failed ({label}): {e}"))?;
        let (s_t1, s_t5, s_cos) = evaluate_audio_subset(
            model,
            &sc_eval_samples,
            &sc_class_embs,
            0,
            &infer_device,
        )
        .map_err(|e| format!("SpeechCmd eval failed ({label}): {e}"))?;
        println!(
            "[EVAL] {label}: ESC-50 Fold-5 (n={}) Top-1={:.2}% Top-5={:.2}% cos={:.3} | SpeechCmd (n={}) Top-1={:.2}% Top-5={:.2}% cos={:.3}",
            esc_eval_enc.test.len(),
            e_t1 * 100.0,
            e_t5 * 100.0,
            e_cos,
            sc_eval_samples.len(),
            s_t1 * 100.0,
            s_t5 * 100.0,
            s_cos
        );
        Ok((e_t1, e_t5, s_t1, s_t5))
    };

    // 0. Frozen Step-0 baseline (same evaluate_audio_subset path!)
    let frozen_ckpt = ckpt_dir.join(ckpt_name("audio_encoder", DEFAULT_CONCEPT_DIM));
    let frozen_model = NeuralAudioEncoder::new(DEFAULT_CONCEPT_DIM, &infer_device)
        .load_checkpoint(&frozen_ckpt)
        .map_err(|e| format!("load frozen audio encoder failed: {e}"))?;
    let frozen_res = eval_model("Frozen Step-0 Baseline", &frozen_model)?;
    drop(frozen_model);

    let aud_cfg = EncoderTrainConfig {
        epochs: audio_epochs,
        batch_size: 128,
        max_lr: 2.5e-3,
        min_lr: 1.0e-4,
        temperature_inv: 32.0,
        ..EncoderTrainConfig::default()
    };

    // Arm A: Control (joint training from scratch, same seed/cfg/splits)
    let arm_a_res = if !skip_arm_a {
        let t_a = std::time::Instant::now();
        train_device.seed(108);
        let init_a = NeuralAudioEncoder::new(DEFAULT_CONCEPT_DIM, &train_device);
        println!(
            "\n=== M84 Arm A (Control): Joint BC-ResNet from scratch ({audio_epochs} epochs) ==="
        );
        let (arm_a, _) = train_audio_encoder_joint(
            init_a,
            &esc_enc.train,
            &sc_train_samples,
            &esc_enc.test,
            &sc_val_samples,
            &all_audio_embs,
            esc_num,
            &aud_cfg,
            &gpu_device,
            |r| {
                if r.epoch == 1 || r.epoch % 5 == 0 || r.epoch == audio_epochs {
                    println!(
                        "ArmA Ep {:02}/{:02} | loss={:.4} (ce={:.4}, pred={:.4}, sig={:.4}) | joint_val_Top1={:.1}% cos={:.3} | {:.2}s",
                        r.epoch,
                        audio_epochs,
                        r.train_loss,
                        r.train_contrastive,
                        r.train_pred_align,
                        r.train_sigreg,
                        r.val_metric_top1 * 100.0,
                        r.val_mean_pos_cos,
                        r.elapsed_secs
                    );
                }
            },
        )
        .map_err(|e| format!("Arm A joint training failed: {e}"))?;
        let arm_a_path = out_dir.join(format!("audio_encoder_m84_arm_a_control_{DEFAULT_CONCEPT_DIM}d.bpk"));
        arm_a
            .save_checkpoint(&arm_a_path)
            .map_err(|e| format!("save Arm A failed: {e}"))?;
        println!("Saved Arm A ({:.1}s): {}", t_a.elapsed().as_secs_f64(), arm_a_path.display());
        Some(eval_model("Arm A (Control: Joint from scratch)", &arm_a)?)
    } else {
        None
    };

    // Arm B: M84 FSD50K NT-Xent + isotropic SIGReg SSL -> Joint fine-tune (same seed/cfg/splits)
    let t_b = std::time::Instant::now();
    train_device.seed(108);
    let init_b = NeuralAudioEncoder::new(DEFAULT_CONCEPT_DIM, &train_device);
    println!(
        "\n=== M84 Arm B: FSD50K NT-Xent+SIGReg SSL ({ssl_epochs} ep, bs={ssl_batch_size}, lr={ssl_lr:.2e}) -> Joint ({audio_epochs} ep) ==="
    );
    let ssl_pretrained = pretrain_audio_encoder_fsd50k_ssl(
        init_b,
        &fsd_mels,
        ssl_epochs,
        ssl_batch_size,
        ssl_lr,
        &gpu_device,
        |ep, nce, sig, secs| {
            println!("ArmB-SSL Ep {ep:02}/{ssl_epochs:02} | nce={nce:.4} sig={sig:.4} | {secs:.2}s");
        },
    )
    .map_err(|e| format!("Arm B SSL pretraining failed: {e}"))?;
    let (arm_b, _) = train_audio_encoder_joint(
        ssl_pretrained,
        &esc_enc.train,
        &sc_train_samples,
        &esc_enc.test,
        &sc_val_samples,
        &all_audio_embs,
        esc_num,
        &aud_cfg,
        &gpu_device,
        |r| {
            if r.epoch == 1 || r.epoch % 5 == 0 || r.epoch == audio_epochs {
                println!(
                    "ArmB-Joint Ep {:02}/{:02} | loss={:.4} (ce={:.4}, pred={:.4}, sig={:.4}) | joint_val_Top1={:.1}% cos={:.3} | {:.2}s",
                    r.epoch,
                    audio_epochs,
                    r.train_loss,
                    r.train_contrastive,
                    r.train_pred_align,
                    r.train_sigreg,
                    r.val_metric_top1 * 100.0,
                    r.val_mean_pos_cos,
                    r.elapsed_secs
                );
            }
        },
    )
    .map_err(|e| format!("Arm B joint fine-tuning failed: {e}"))?;
    let arm_b_path = out_dir.join(format!("audio_encoder_m84_arm_b_fsd50k_{DEFAULT_CONCEPT_DIM}d.bpk"));
    arm_b
        .save_checkpoint(&arm_b_path)
        .map_err(|e| format!("save Arm B failed: {e}"))?;
    println!("Saved Arm B ({:.1}s): {}", t_b.elapsed().as_secs_f64(), arm_b_path.display());
    let arm_b_res = eval_model("Arm B (M84: FSD50K-SSL -> Joint)", &arm_b)?;

    println!("\n=== M84 Controlled A/B Summary (Apples-to-Apples evaluate_audio_subset) ===");
    println!(
        "  Frozen Step-0 : ESC-50 Top-1={:.2}% Top-5={:.2}% | SpeechCmd Top-1={:.2}% Top-5={:.2}%",
        frozen_res.0 * 100.0,
        frozen_res.1 * 100.0,
        frozen_res.2 * 100.0,
        frozen_res.3 * 100.0
    );
    if let Some(a) = arm_a_res {
        println!(
            "  Arm A Control : ESC-50 Top-1={:.2}% Top-5={:.2}% | SpeechCmd Top-1={:.2}% Top-5={:.2}%",
            a.0 * 100.0,
            a.1 * 100.0,
            a.2 * 100.0,
            a.3 * 100.0
        );
        println!(
            "  Arm B M84     : ESC-50 Top-1={:.2}% Top-5={:.2}% | SpeechCmd Top-1={:.2}% Top-5={:.2}%",
            arm_b_res.0 * 100.0,
            arm_b_res.1 * 100.0,
            arm_b_res.2 * 100.0,
            arm_b_res.3 * 100.0
        );
        println!(
            "  Delta (B - A) : ESC-50 Top-1={:+.2} pp Top-5={:+.2} pp | SpeechCmd Top-1={:+.2} pp Top-5={:+.2} pp",
            (arm_b_res.0 - a.0) * 100.0,
            (arm_b_res.1 - a.1) * 100.0,
            (arm_b_res.2 - a.2) * 100.0,
            (arm_b_res.3 - a.3) * 100.0
        );
    } else {
        println!(
            "  Arm B M84     : ESC-50 Top-1={:.2}% Top-5={:.2}% | SpeechCmd Top-1={:.2}% Top-5={:.2}%",
            arm_b_res.0 * 100.0,
            arm_b_res.1 * 100.0,
            arm_b_res.2 * 100.0,
            arm_b_res.3 * 100.0
        );
    }
    println!(
        "  Delta (B - F) : ESC-50 Top-1={:+.2} pp Top-5={:+.2} pp | SpeechCmd Top-1={:+.2} pp Top-5={:+.2} pp",
        (arm_b_res.0 - frozen_res.0) * 100.0,
        (arm_b_res.1 - frozen_res.1) * 100.0,
        (arm_b_res.2 - frozen_res.2) * 100.0,
        (arm_b_res.3 - frozen_res.3) * 100.0
    );
    Ok(())
}

/// M117 (`AUDIO-6`): Trains the dedicated compact `HTS-AT-Tiny` (~8.1M) environmental audio
/// encoder (`Encoder B`) on the clean permissive ESC-50-safe `FSD50K` dev split using
/// multi-label SigLIP + semantic centroid + `BYOL-A` (`R-273`) + isotropic `SIGReg`.
pub fn run_train_audio_env(args: &[String]) -> Result<(), String> {
    use neuroaxis_ingest::{
        Esc50SourceFilter, Fsd50kManifest, load_fsd50k_vocabulary, normalize_fsd50k_label,
    };
    use neuroaxis_workspace::{
        AUDIO_ENV_CKPT_BASENAME, AudioEnvEncoderMeta, AudioStreamGate, EnvAudioTrainConfig,
        EnvironmentalAudioEncoder, SpeechCommandsDataset,
        load_fsd50k_labeled_mels, mix_log_mels_0db, train_environmental_audio_encoder,
    };

    let mut epochs = 35usize;
    let mut batch_size = 128usize;
    let mut max_lr = 5e-4_f64;
    let mut min_lr = 2e-5_f64;
    let mut max_clips = 0usize;
    let mut out_dir = PathBuf::from("data/checkpoints");
    let mut warm_start: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--epochs" => {
                i += 1;
                epochs = args
                    .get(i)
                    .ok_or("missing value for --epochs")?
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --epochs: {e}"))?;
            }
            "--batch-size" => {
                i += 1;
                batch_size = args
                    .get(i)
                    .ok_or("missing value for --batch-size")?
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --batch-size: {e}"))?;
            }
            "--lr" => {
                i += 1;
                max_lr = args
                    .get(i)
                    .ok_or("missing value for --lr")?
                    .parse::<f64>()
                    .map_err(|e| format!("invalid --lr: {e}"))?;
            }
            "--min-lr" => {
                i += 1;
                min_lr = args
                    .get(i)
                    .ok_or("missing value for --min-lr")?
                    .parse::<f64>()
                    .map_err(|e| format!("invalid --min-lr: {e}"))?;
            }
            "--max-clips" => {
                i += 1;
                max_clips = args
                    .get(i)
                    .ok_or("missing value for --max-clips")?
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --max-clips: {e}"))?;
            }
            "--out-dir" => {
                i += 1;
                out_dir = PathBuf::from(args.get(i).ok_or("missing value for --out-dir")?);
            }
            "--warm-start" => {
                i += 1;
                warm_start = Some(PathBuf::from(
                    args.get(i).ok_or("missing value for --warm-start")?,
                ));
            }
            other => return Err(format!("unknown flag for `train audio-env`: {other}")),
        }
        i += 1;
    }

    let data_root = default_data_root();
    let datasets_dir = neuroaxis_ingest::resolve_train_dir(&data_root);
    let eval_dir = data_root.join("eval");
    let ckpt_dir = data_root.join("checkpoints");
    fs::create_dir_all(&out_dir)
        .map_err(|e| format!("create out-dir '{}' failed: {e}", out_dir.display()))?;

    let esc_eval_csv = eval_dir.join("esc50/meta/esc50.csv");
    let fsd_dev_csv = datasets_dir.join("fsd50k/FSD50K.ground_truth/dev.csv");
    let fsd_vocab_csv = datasets_dir.join("fsd50k/FSD50K.ground_truth/vocabulary.csv");
    let fsd_info = datasets_dir.join("fsd50k/FSD50K.metadata/dev_clips_info_FSD50K.json");
    let fsd_audio_dir = datasets_dir.join("fsd50k/FSD50K.dev_audio");

    let filter = Esc50SourceFilter::from_csv_paths(&[esc_eval_csv])
        .map_err(|e| format!("ESC-50 exclusion filter error: {e}"))?;
    let vocab = load_fsd50k_vocabulary(&fsd_vocab_csv)
        .map_err(|e| format!("FSD50K vocabulary load error: {e}"))?;
    // Strictly permissive (`CC0 1.0` + `CC BY 3.0`) and zero ESC-50 Freesound-ID overlap.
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
    .map_err(|e| format!("FSD50K manifest error: {e}"))?;
    if manifest.report.shared_ids_in_kept != 0 {
        return Err("ESC-50 leakage guard failed: shared_ids_in_kept != 0".to_string());
    }

    let train_entries: Vec<_> = manifest
        .entries
        .iter()
        .filter(|e| e.split == "train")
        .cloned()
        .collect();
    let val_entries: Vec<_> = manifest
        .entries
        .iter()
        .filter(|e| e.split == "val")
        .cloned()
        .collect();

    println!(
        "=== M117 Permissive FSD50K Manifest ===\n  total_dev={} dropped_esc50={} kept_permissive={} train={} val={} vocab={} shared_in_kept={}",
        manifest.report.total_dev_clips,
        manifest.report.dropped_esc50_overlap,
        manifest.report.kept_clips,
        train_entries.len(),
        val_entries.len(),
        vocab.len(),
        manifest.report.shared_ids_in_kept
    );

    let cache_path = data_root.join("cache/fsd50k_permissive_mels_40x64.bin");
    let t_load = std::time::Instant::now();
    let mut train_samples = load_fsd50k_labeled_mels(
        &fsd_audio_dir,
        &train_entries,
        &vocab,
        max_clips,
        Some(&cache_path),
    )
    .map_err(|e| format!("load FSD50K train mels failed: {e}"))?;
    let val_samples = load_fsd50k_labeled_mels(
        &fsd_audio_dir,
        &val_entries,
        &vocab,
        if max_clips == 0 { 0 } else { max_clips.min(1000) },
        Some(&cache_path),
    )
    .map_err(|e| format!("load FSD50K val mels failed: {e}"))?;
    println!(
        "Loaded {} train / {} val permissive FSD50K log-mel clips in {:.2}s (cache={}).",
        train_samples.len(),
        val_samples.len(),
        t_load.elapsed().as_secs_f64(),
        cache_path.display()
    );

    // Load SpeechCommands v2 train split strictly (no val/test) for gate calibration & overlap aug.
    let sc_tv = SpeechCommandsDataset::load_train_val(&datasets_dir, 12, 0)
        .map_err(|e| format!("SpeechCmd train load for gate calibration failed: {e}"))?;
    let speech_gate_mels: Vec<Vec<f32>> =
        sc_tv.train.iter().map(|r| r.mel_40x64.clone()).collect();
    if speech_gate_mels.is_empty() {
        return Err(format!(
            "SpeechCmd train split under '{}' yielded 0 clips for gate calibration",
            datasets_dir.join("speech_commands_v2").display()
        ));
    }

    let (train_device, train_dtype_label, adapter_desc) = init_training_gpu()?;
    let infer_device = train_device.clone().without_autodiff();
    print_hardware_report(&adapter_desc);
    println!("  Training precision: {train_dtype_label}");

    let grounding_ckpt = {
        let staged = out_dir.join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM));
        if staged.is_file() {
            staged
        } else {
            ckpt_dir.join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM))
        }
    };
    let grounding_model = ConceptualGroundingModel::new(DEFAULT_CONCEPT_DIM, &infer_device)
        .load_checkpoint(&grounding_ckpt)
        .map_err(|e| format!("load grounding failed: {e}"))?;

    let glosses: Vec<String> = vocab
        .iter()
        .map(|l| format!("{} sound acoustic audio", normalize_fsd50k_label(l)))
        .collect();
    let _ = &mut train_samples;
    let flat_embs = encode_raw_glosses_matrix(&grounding_model, &glosses, &infer_device)
        .map_err(|e| format!("encode audio vocabulary failed: {e}"))?;
    let class_embs: Vec<Vec<f32>> = flat_embs
        .as_chunks::<DEFAULT_CONCEPT_DIM>()
        .0
        .iter()
        .map(|row| row.to_vec())
        .collect();
    drop(grounding_model);

    let mut model = EnvironmentalAudioEncoder::new(DEFAULT_CONCEPT_DIM, &train_device);
    if let Some(ref ws) = warm_start {
        model = model
            .load_checkpoint(ws)
            .map_err(|e| format!("warm-start load '{}' failed: {e}", ws.display()))?;
        println!("Warm-started EnvironmentalAudioEncoder from '{}'.", ws.display());
    }
    let param_count = model.param_count();
    println!(
        "EnvironmentalAudioEncoder (HTS-AT-Tiny): params={} ({:.2} MiB FP32) epochs={} bs={} lr={:.2e}->{:.2e}",
        param_count,
        (param_count as f64 * 4.0) / (1024.0 * 1024.0),
        epochs,
        batch_size,
        max_lr,
        min_lr
    );

    let out_ckpt = out_dir.join(format!("{AUDIO_ENV_CKPT_BASENAME}_{DEFAULT_CONCEPT_DIM}d.bpk"));
    let cfg = EnvAudioTrainConfig {
        epochs,
        batch_size,
        max_lr,
        min_lr,
        save_best_path: Some(out_ckpt.clone()),
        overlap_speech_mels: speech_gate_mels.clone(),
        overlap_speech_prob: 0.25,
        eval_class_limit: None,
        keep_final_epoch: false,
        ..EnvAudioTrainConfig::default()
    };

    let t_train = std::time::Instant::now();
    let (trained, reports) = train_environmental_audio_encoder(
        model,
        &train_samples,
        &val_samples,
        &class_embs,
        &cfg,
        &train_device,
        |r| {
            println!(
                "  Ep {:02}/{:02} | loss={:.4} (siglip={:.4} cent={:.4} byol={:.4} sigreg={:.4}) | val Top1={:.2}% Top5={:.2}% cos={:.3} | lr={:.2e} | {:.1}s",
                r.epoch,
                epochs,
                r.total_loss,
                r.siglip_loss,
                r.centroid_loss,
                r.byol_loss,
                r.sigreg_loss,
                r.val_top1 * 100.0,
                r.val_top5 * 100.0,
                r.val_cos,
                r.lr,
                r.elapsed_secs
            );
        },
    )
    .map_err(|e| format!("M117 training failed: {e}"))?;

    let best = reports
        .iter()
        .max_by(|a, b| {
            (a.val_top1 + 0.25 * a.val_top5)
                .partial_cmp(&(b.val_top1 + 0.25 * b.val_top5))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    let (best_val_top1, best_val_top5) = best
        .map(|r| (r.val_top1, r.val_top5))
        .unwrap_or((0.0, 0.0));

    // Calibrate AudioStreamGate strictly on SpeechCommands train + env train + 0 dB mixes.
    let env_gate_mels: Vec<Vec<f32>> = train_samples
        .iter()
        .take(speech_gate_mels.len().max(256))
        .map(|s| s.mel_40x64.clone())
        .collect();
    let n_ov = speech_gate_mels.len().min(env_gate_mels.len()).min(256);
    let overlap_gate_mels: Vec<Vec<f32>> = (0..n_ov)
        .map(|k| {
            mix_log_mels_0db(
                &speech_gate_mels[k % speech_gate_mels.len()],
                &env_gate_mels[(k * 7) % env_gate_mels.len()],
            )
        })
        .collect();
    let calibrated_gate =
        AudioStreamGate::calibrate(&speech_gate_mels, &env_gate_mels, &overlap_gate_mels);
    println!(
        "Calibrated AudioStreamGate (train-only speech={} env={} overlap={}): {:?}",
        speech_gate_mels.len(),
        env_gate_mels.len(),
        overlap_gate_mels.len(),
        calibrated_gate
    );

    trained
        .save_checkpoint(&out_ckpt)
        .map_err(|e| format!("save checkpoint '{}' failed: {e}", out_ckpt.display()))?;
    let meta = AudioEnvEncoderMeta {
        param_count,
        dim: DEFAULT_CONCEPT_DIM,
        gate: calibrated_gate,
        best_val_top1,
        best_val_top5,
        fsd50k_train_clips: train_samples.len(),
        fsd50k_val_clips: val_samples.len(),
        shared_esc50_ids: manifest.report.shared_ids_in_kept,
        permissive_only: true,
    };
    meta.save_for_ckpt(&out_ckpt)
        .map_err(|e| format!("save meta failed: {e}"))?;
    println!(
        "=== M117 Training Complete ({:.1}s) ===\n  saved: {}\n  best_val: Top1={:.2}% Top5={:.2}%",
        t_train.elapsed().as_secs_f64(),
        out_ckpt.display(),
        best_val_top1 * 100.0,
        best_val_top5 * 100.0
    );
    Ok(())
}

fn realizer_flag<'a>(args: &'a [String], key: &str) -> Option<&'a str> {
    args.windows(2).find_map(|w| if w[0] == key { Some(w[1].as_str()) } else { None })
}

/// `M126` (`D-155`): Dedicated `136.5M` Serial `ThoughtIR -> Text` Realizer data/import/eval CLI.
pub(crate) fn run_train_realizer_cli(args: &[String]) -> Result<(), String> {
    let data_root = PathBuf::from(realizer_flag(args, "--data-root").unwrap_or("data"));
    let stage_dir = data_root.join("checkpoints_m126_realizer");
    let bpe_path = PathBuf::from(
        realizer_flag(args, "--bpe")
            .unwrap_or("data/checkpoints_m126_realizer/thought_realizer_bpe.json"),
    );

    if args.iter().any(|a| a == "--build-bpe") {
        let vocab_size = realizer_flag(args, "--vocab-size")
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(neuroaxis_grounding::REALIZER_DEFAULT_VOCAB_SIZE);
        let t0 = Instant::now();
        let tok = neuroaxis_workspace::build_m126_bpe_tokenizer(&data_root, &bpe_path, vocab_size)
            .map_err(|e| format!("build-bpe failed: {e}"))?;
        println!(
            "Built M126 polyglot+code BPE: vocab={} merges={} saved={} ({:.1}s)",
            tok.vocab_size(),
            tok.num_merges(),
            bpe_path.display(),
            t0.elapsed().as_secs_f64()
        );
        return Ok(());
    }

    if args.iter().any(|a| a == "--emit-candidates") {
        let count = realizer_flag(args, "--count")
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(115_000);
        let seed = realizer_flag(args, "--seed")
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(126_2026);
        let out_path = PathBuf::from(
            realizer_flag(args, "--out")
                .unwrap_or("data/checkpoints_m126_realizer/dataset/m126_candidate_irs.jsonl"),
        );
        let t0 = Instant::now();
        let cands = neuroaxis_workspace::generate_m126_candidate_irs(&data_root, count, seed)
            .map_err(|e| format!("emit-candidates failed: {e}"))?;
        let cf_n = cands.iter().filter(|c| c.is_counterfactual).count();
        let jab_n = cands.iter().filter(|c| c.is_jabberwocky).count();
        neuroaxis_workspace::write_candidate_irs_jsonl(&cands, &out_path)
            .map_err(|e| format!("write candidates failed: {e}"))?;
        println!(
            "Emitted {} candidate ThoughtIRs (cf={} jab={} -> {}) in {:.1}s",
            cands.len(),
            cf_n,
            jab_n,
            out_path.display(),
            t0.elapsed().as_secs_f64()
        );
        return Ok(());
    }

    if args.iter().any(|a| a == "--build-m138-candidates") {
        let count = realizer_flag(args, "--count")
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(130_000);
        let seed = realizer_flag(args, "--seed")
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(138_2026);
        let out_path = PathBuf::from(
            realizer_flag(args, "--out")
                .unwrap_or("data/checkpoints_m138_realizer/m138_candidates.jsonl"),
        );
        let t0 = Instant::now();
        let cands =
            neuroaxis_workspace::generate_m138_conversational_candidates(&data_root, count, seed)
                .map_err(|e| format!("build-m138-candidates failed: {e}"))?;
        let cf_n = cands.iter().filter(|c| c.is_counterfactual).count();
        let jab_n = cands.iter().filter(|c| c.is_jabberwocky).count();
        let ctx_n = cands.iter().filter(|c| c.ctx_prefix.is_some()).count();
        neuroaxis_workspace::write_m138_candidates_jsonl(&cands, &out_path)
            .map_err(|e| format!("write m138 candidates failed: {e}"))?;
        println!(
            "Emitted {} M138 SpeakIntent candidates (cf={} jab={} with_ctx={} -> {}) in {:.1}s",
            cands.len(),
            cf_n,
            jab_n,
            ctx_n,
            out_path.display(),
            t0.elapsed().as_secs_f64()
        );
        return Ok(());
    }

    if let Some(raw_in) = realizer_flag(args, "--filter-m138-sft") {
        let out_dir = realizer_flag(args, "--out-dir")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("data/checkpoints_m138_realizer/dataset"));
        let report = neuroaxis_workspace::filter_m138_distilled_pairs(
            std::path::Path::new(raw_in),
            &data_root,
            &out_dir,
        )
        .map_err(|e| format!("filter-m138-sft failed: {e}"))?;
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
        return Ok(());
    }

    if let Some(raw_in) = realizer_flag(args, "--filter-distilled") {
        let out_dir = realizer_flag(args, "--out-dir")
            .map(PathBuf::from)
            .unwrap_or_else(|| stage_dir.join("dataset"));
        let report = neuroaxis_workspace::filter_m126_distilled_pairs(
            std::path::Path::new(raw_in),
            &data_root,
            &out_dir,
        )
        .map_err(|e| format!("filter-distilled failed: {e}"))?;
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
        return Ok(());
    }

    if args.iter().any(|a| a == "--pack-stage1") {
        let max_tokens = realizer_flag(args, "--max-tokens")
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(60_000_000);
        let seed = realizer_flag(args, "--seed")
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(126_1001);
        let out_bin = PathBuf::from(
            realizer_flag(args, "--out")
                .unwrap_or("data/checkpoints_m126_realizer/dataset/m126_stage1_packed.bin"),
        );
        let t0 = Instant::now();
        let (seqs, toks) = neuroaxis_workspace::build_m126_stage1_content_given_pack(
            &data_root, &bpe_path, &out_bin, max_tokens, seed,
        )
        .map_err(|e| format!("pack-stage1 failed: {e}"))?;
        println!(
            "Packed Stage-1 Content-Given corpus: seqs={seqs} tokens={toks} out={} ({:.1}s)",
            out_bin.display(),
            t0.elapsed().as_secs_f64()
        );
        return Ok(());
    }

    if let Some(canon) = realizer_flag(args, "--import-canonical-fp32") {
        let out_bpk = PathBuf::from(
            realizer_flag(args, "--out")
                .unwrap_or("data/checkpoints_m126_realizer/thought_realizer_136m.bpk"),
        );
        let prof_name = realizer_flag(args, "--profile").unwrap_or("primary136m");
        let profile = neuroaxis_grounding::ThoughtRealizerProfile::parse_name(prof_name)
            .ok_or_else(|| format!("unknown profile '{prof_name}'"))?;
        let parity_json = realizer_flag(args, "--parity-json").map(PathBuf::from);
        let stage1_toks = realizer_flag(args, "--stage1-tokens")
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(0);
        let stage2_pairs = realizer_flag(args, "--stage2-pairs")
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(0);
        let val_loss = realizer_flag(args, "--val-loss").and_then(|s| s.parse::<f32>().ok());
        neuroaxis_workspace::import_canonical_fp32_to_bpk(
            std::path::Path::new(canon),
            &out_bpk,
            profile,
            parity_json.as_deref(),
            stage1_toks,
            stage2_pairs,
            val_loss,
        )
        .map_err(|e| format!("import canonical fp32 failed: {e}"))?;
        println!(
            "Imported canonical FP32 -> {} (profile={})",
            out_bpk.display(),
            profile.as_str()
        );
        return Ok(());
    }

    if args.iter().any(|a| a == "--eval-bench") {
        let ckpt = PathBuf::from(
            realizer_flag(args, "--ckpt")
                .unwrap_or("data/checkpoints_m126_realizer/thought_realizer_136m.bpk"),
        );
        let lora_dir = realizer_flag(args, "--lora-dir").map(PathBuf::from);
        let cpu_q8 = args.iter().any(|a| a == "--cpu-q8");
        let cpu_flex = args.iter().any(|a| a == "--cpu-flex");
        let show_samples = args.iter().any(|a| a == "--show-samples");
        let compare = realizer_flag(args, "--compare").map(PathBuf::from);
        let json_out = realizer_flag(args, "--json").map(PathBuf::from);
        let lex_path = data_root.join("checkpoints/surface_lexicon.tsv");
        let surface_lexicon_path = lex_path.is_file().then_some(lex_path);
        let device_mode = if cpu_q8 {
            neuroaxis_workspace::DedicatedRealizerDeviceMode::CpuQ8
        } else if cpu_flex {
            neuroaxis_workspace::DedicatedRealizerDeviceMode::BurnCpuFlex
        } else {
            neuroaxis_workspace::DedicatedRealizerDeviceMode::BurnGpu
        };
        let dcfg = neuroaxis_workspace::DedicatedRealizerConfig {
            ckpt_path: ckpt.clone(),
            bpe_path,
            lora_dir,
            surface_lexicon_path: surface_lexicon_path.clone(),
            device_mode,
            max_new_tokens: 160,
            deterministic: true,
            ..Default::default()
        };
        let realizer = neuroaxis_workspace::DedicatedNeuralRealizer::load(&dcfg)
            .map_err(|e| format!("load DedicatedNeuralRealizer failed: {e}"))?;
        let iso = Box::new(
            neuroaxis_workspace::DedicatedNeuralRealizer::load(&dcfg)
                .map_err(|e| format!("load isolation realizer failed: {e}"))?,
        );
        let bcfg = neuroaxis_workspace::RealizerBenchConfig {
            seed: 126,
            warmup_runs: 1,
            model_id: realizer.model_id().to_string(),
            endpoint_or_ckpt: ckpt.display().to_string(),
            model_size_mib: Some(realizer.model_size_mib()),
            surface_lexicon_path,
        };
        let mut report = neuroaxis_workspace::run_realizer_bench(&realizer, Some(iso), &bcfg);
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
        if show_samples {
            println!("CF-Parity samples:");
            for s in &cf_rep.samples {
                println!(
                    "  [{}] {} ({}, {}): {}",
                    if s.faithful { "OK" } else { "WARN" },
                    s.id,
                    s.lang,
                    s.category,
                    s.realized_text
                );
            }
            println!("Jabber-Parity samples:");
            for s in &jab_rep.samples {
                println!(
                    "  [{}] {} ({}): {}",
                    if s.faithful { "OK" } else { "WARN" },
                    s.id,
                    s.lang,
                    s.realized_text
                );
            }
        }
        report.cf_parity = Some(cf_rep);
        report.jabber_parity = Some(jab_rep);
        neuroaxis_workspace::print_realizer_bench_report(&report, show_samples);
        if let Some(base_p) = compare {
            let raw = fs::read_to_string(&base_p).map_err(|e| e.to_string())?;
            let base: neuroaxis_workspace::RealizerBenchReport =
                serde_json::from_str(&raw).map_err(|e| e.to_string())?;
            neuroaxis_workspace::print_realizer_bench_comparison(&base, &report);
        }
        if let Some(out_p) = json_out {
            if let Some(parent) = out_p.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                }
            }
            let body = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
            fs::write(&out_p, body).map_err(|e| e.to_string())?;
            println!("Saved M126 report to {}", out_p.display());
        }
        return Ok(());
    }

    Err("usage: neuroaxis-cli train realizer <--build-bpe | --emit-candidates | --filter-distilled <RAW> | --pack-stage1 | --import-canonical-fp32 <BIN> | --eval-bench> [flags]".into())
}

/// `M126-4` / `M134-3` Tier-2: train an on-demand per-language `r=8..16` LoRA pack against the frozen trunk.
pub(crate) fn run_train_realizer_lang_cli(args: &[String]) -> Result<(), String> {
    let code_lang_arg = realizer_flag(args, "--code-lang");
    let lang = realizer_flag(args, "--lang")
        .or(code_lang_arg)
        .ok_or_else(|| "missing --lang <TAG> or --code-lang <TAG>".to_string())?;
    let promoted_trunk = PathBuf::from("data/checkpoints/thought_realizer_136m_m138.bpk");
    let use_promoted = promoted_trunk.is_file();
    let trunk_ckpt = realizer_flag(args, "--trunk-ckpt")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            if use_promoted {
                promoted_trunk.clone()
            } else {
                PathBuf::from("data/checkpoints_m126_realizer/thought_realizer_136m.bpk")
            }
        });
    let bpe_path = realizer_flag(args, "--bpe")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            if use_promoted {
                PathBuf::from("data/checkpoints/thought_realizer_bpe.json")
            } else {
                PathBuf::from("data/checkpoints_m126_realizer/thought_realizer_bpe.json")
            }
        });
    let pairs_jsonl = PathBuf::from(
        realizer_flag(args, "--pairs")
            .ok_or_else(|| "missing --pairs <JSONL>".to_string())?,
    );
    let out_ckpt = realizer_flag(args, "--out")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            if use_promoted {
                PathBuf::from(format!("data/checkpoints/loras/realizer_lora_{lang}.bpk"))
            } else if code_lang_arg.is_some() {
                PathBuf::from(format!(
                    "data/checkpoints_m134_realizer/loras/realizer_lora_{lang}.bpk"
                ))
            } else {
                PathBuf::from(format!(
                    "data/checkpoints_m126_realizer/loras/realizer_lora_{lang}.bpk"
                ))
            }
        });
    let rank = realizer_flag(args, "--rank")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(8);
    let alpha = realizer_flag(args, "--alpha")
        .and_then(|s| s.parse::<f32>().ok())
        .unwrap_or((rank * 2) as f32);
    let lr = realizer_flag(args, "--lr")
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(2e-4);
    let steps = realizer_flag(args, "--steps")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(200);
    let use_cpu = args.iter().any(|a| a == "--cpu-flex");
    let last_loss = neuroaxis_workspace::train_realizer_lora_pack(
        &trunk_ckpt,
        &bpe_path,
        &pairs_jsonl,
        &out_ckpt,
        lang,
        rank,
        alpha,
        lr,
        steps,
        use_cpu,
    )
    .map_err(|e| format!("train realizer-lang failed: {e}"))?;
    println!(
        "Trained M126 LoRA pack '{lang}' (rank={rank}, steps={steps}, last_loss={last_loss:.4}) -> {}",
        out_ckpt.display()
    );
    Ok(())
}

/// `M143-2` (`R-377`): Merge compatible `RealizerLoraPack`s in a shared `KnOTS` joint-SVD basis
/// with `TIES` sign election and rank-`r` re-factorization. Enforces the specialist code-LoRA
/// hot-swap guardrail unless `--allow-code-merge` is passed explicitly.
pub(crate) fn run_train_realizer_merge_cli(args: &[String]) -> Result<(), String> {
    use neuroaxis_grounding::{KnotsMergeConfig, RealizerLoraConfig, RealizerLoraMeta, RealizerLoraPack};

    let mut inputs: Vec<PathBuf> = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        if args[i] == "--in" {
            let val = args
                .get(i + 1)
                .ok_or_else(|| "missing value after --in".to_string())?;
            inputs.push(PathBuf::from(val));
            i += 2;
        } else {
            i += 1;
        }
    }
    if inputs.is_empty() {
        return Err(
            "usage: neuroaxis-cli train realizer-merge --in <PATH> [--in <PATH> ...] [--weights <CSV>] --out <PATH> [--tag <TAG>] [--rank <R>] [--alpha <A>] [--density <D>] [--allow-code-merge]".into(),
        );
    }

    let out_path = PathBuf::from(
        realizer_flag(args, "--out").ok_or_else(|| "missing --out <PATH>".to_string())?,
    );
    let tag = realizer_flag(args, "--tag").unwrap_or("merged");
    let rank = realizer_flag(args, "--rank")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(8);
    let alpha = realizer_flag(args, "--alpha")
        .and_then(|s| s.parse::<f32>().ok())
        .unwrap_or((rank * 2) as f32);
    let density = realizer_flag(args, "--density")
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(0.5);
    let allow_code_merge = args.iter().any(|a| a == "--allow-code-merge");

    let weights: Vec<f64> = if let Some(csv) = realizer_flag(args, "--weights") {
        let mut ws = Vec::new();
        for tok in csv.split(',') {
            let t = tok.trim();
            if t.is_empty() {
                continue;
            }
            let w = t
                .parse::<f64>()
                .map_err(|e| format!("invalid weight '{t}': {e}"))?;
            if !w.is_finite() || w <= 0.0 {
                return Err(format!("weight must be finite and > 0, got {w}"));
            }
            ws.push(w);
        }
        if ws.len() != inputs.len() {
            return Err(format!(
                "--weights count ({}) does not match --in count ({})",
                ws.len(),
                inputs.len()
            ));
        }
        ws
    } else {
        vec![1.0; inputs.len()]
    };

    const CODE_TAGS: &[&str] = &[
        "zig",
        "rust",
        "rs",
        "ts",
        "typescript",
        "js",
        "javascript",
        "python",
        "py",
        "go",
        "c",
        "cpp",
    ];

    let cpu_device = Device::flex();
    let mut loaded_metas: Vec<RealizerLoraMeta> = Vec::with_capacity(inputs.len());
    let mut loaded_packs: Vec<RealizerLoraPack> = Vec::with_capacity(inputs.len());

    for path in &inputs {
        let meta = RealizerLoraMeta::load_for_ckpt(path)
            .map_err(|e| format!("load meta for {}: {e}", path.display()))?;
        if inputs.len() > 1 && !allow_code_merge {
            let lower = meta.lang_tag.trim().to_ascii_lowercase();
            if CODE_TAGS.contains(&lower.as_str()) {
                return Err(format!(
                    "R-377 guardrail: refusing to merge specialist code LoRA '{}' ({}). Keep domain-disjoint code LoRAs hot-swapped per language (pass --allow-code-merge only to override intentionally).",
                    meta.lang_tag,
                    path.display()
                ));
            }
        }
        if let Some(first) = loaded_metas.first() {
            let a = &first.config;
            let b = &meta.config;
            if a.d_model != b.d_model
                || a.q_dim != b.q_dim
                || a.kv_dim != b.kv_dim
                || a.d_ff != b.d_ff
                || a.n_layers != b.n_layers
            {
                return Err(format!(
                    "shape mismatch between '{}' ({:?}) and '{}' ({:?})",
                    inputs[0].display(),
                    a,
                    path.display(),
                    b
                ));
            }
        }
        let pack = RealizerLoraPack::new(&meta.config, &cpu_device)
            .load_checkpoint(path)
            .map_err(|e| format!("load LoRA checkpoint {}: {e}", path.display()))?;
        loaded_metas.push(meta);
        loaded_packs.push(pack);
    }

    let merge_inputs: Vec<(&RealizerLoraPack, f64)> = loaded_packs
        .iter()
        .zip(weights.iter().copied())
        .collect();
    let merge_cfg = KnotsMergeConfig {
        target_rank: rank,
        target_alpha: alpha,
        trim_density: density,
    };
    let (merged, report) = RealizerLoraPack::merge_knots_ties(&merge_inputs, &merge_cfg, &cpu_device)
        .map_err(|e| format!("merge_knots_ties failed: {e}"))?;

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("create output dir: {e}"))?;
        }
    }
    merged
        .save_checkpoint(&out_path)
        .map_err(|e| format!("save merged LoRA {}: {e}", out_path.display()))?;

    let base_cfg = &loaded_metas[0].config;
    let out_cfg = RealizerLoraConfig {
        rank,
        alpha,
        d_model: base_cfg.d_model,
        q_dim: base_cfg.q_dim,
        kv_dim: base_cfg.kv_dim,
        d_ff: base_cfg.d_ff,
        n_layers: base_cfg.n_layers,
    };
    let in_desc: Vec<String> = loaded_metas
        .iter()
        .zip(weights.iter())
        .map(|(m, w)| format!("{}:w={w:.3}", m.lang_tag))
        .collect();
    let meta = RealizerLoraMeta {
        version: 1,
        lang_tag: tag.to_string(),
        param_count: out_cfg.expected_params(),
        config: out_cfg,
        source_note: format!(
            "M143-2 KnOTS+TIES merge [{}] rank={rank} alpha={alpha:.1} density={density:.3} mean_recon_err={:.3e} max_recon_err={:.3e} min_ret={:.4} mean_ret={:.4}",
            in_desc.join(","),
            report.mean_recon_rel_err,
            report.max_recon_rel_err,
            report.min_guardrail_retention,
            report.mean_guardrail_retention
        ),
    };
    meta.save_for_ckpt(&out_path)
        .map_err(|e| format!("save merged LoRA meta: {e}"))?;

    println!(
        "Merged {} LoRA pack(s) -> {} (tag='{tag}', rank={rank}, alpha={alpha:.1}, density={density:.3}, matrices={}, mean_recon_rel_err={:.3e}, max_recon_rel_err={:.3e}, mean_guardrail_retention={:.4}, min_guardrail_retention={:.4})",
        report.num_packs,
        out_path.display(),
        report.total_matrices,
        report.mean_recon_rel_err,
        report.max_recon_rel_err,
        report.mean_guardrail_retention,
        report.min_guardrail_retention
    );
    Ok(())
}

/// `M143-4` (`R-378`): Train a likelihood-locked `Antidoom` FTPO guardrail LoRA from quarantined
/// `FtpoFailureExample` JSONL records produced by `MouthCycleMonitor` / `bench dialogue-stress`.
pub(crate) fn run_train_realizer_ftpo_cli(args: &[String]) -> Result<(), String> {
    let ftpo_path = PathBuf::from(
        realizer_flag(args, "--ftpo-jsonl")
            .ok_or_else(|| "missing --ftpo-jsonl <PATH>".to_string())?,
    );
    let out_ckpt = PathBuf::from(
        realizer_flag(args, "--out").ok_or_else(|| "missing --out <PATH>".to_string())?,
    );
    let trunk_ckpt = realizer_flag(args, "--trunk-ckpt")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("data/checkpoints/thought_realizer_136m_m138.bpk"));
    let bpe_path = realizer_flag(args, "--bpe")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("data/checkpoints/thought_realizer_bpe.json"));

    let raw = fs::read_to_string(&ftpo_path)
        .map_err(|e| format!("read {}: {e}", ftpo_path.display()))?;
    let mut examples: Vec<neuroaxis_workspace::FtpoFailureExample> = Vec::new();
    for (ln, line) in raw.lines().enumerate() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let ex: neuroaxis_workspace::FtpoFailureExample = serde_json::from_str(t)
            .map_err(|e| format!("parse {}:{} failed: {e}", ftpo_path.display(), ln + 1))?;
        examples.push(ex);
    }

    let rank = realizer_flag(args, "--rank")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(8);
    let alpha = realizer_flag(args, "--alpha")
        .and_then(|s| s.parse::<f32>().ok())
        .unwrap_or((rank * 2) as f32);
    let beta = realizer_flag(args, "--beta")
        .and_then(|s| s.parse::<f32>().ok())
        .unwrap_or(0.2);
    let nll_anchor_alpha = realizer_flag(args, "--nll-alpha")
        .and_then(|s| s.parse::<f32>().ok())
        .unwrap_or(0.5);
    let kl_weight = realizer_flag(args, "--kl-weight")
        .and_then(|s| s.parse::<f32>().ok())
        .unwrap_or(0.05);
    let ches_max_cos = realizer_flag(args, "--ches-max")
        .and_then(|s| s.parse::<f32>().ok())
        .unwrap_or(0.85);
    let epochs = realizer_flag(args, "--epochs")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(3);
    let lr = realizer_flag(args, "--lr")
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(1e-4);
    let max_anchor_ppl_ratio = realizer_flag(args, "--max-anchor-ppl-ratio")
        .and_then(|s| s.parse::<f32>().ok())
        .unwrap_or(1.03);
    let use_cpu_flex = !args.iter().any(|a| a == "--gpu");

    let cfg = neuroaxis_workspace::FtpoTrainConfig {
        rank,
        alpha,
        beta,
        nll_anchor_alpha,
        kl_weight,
        ches_max_cos,
        epochs,
        lr,
        max_anchor_ppl_ratio,
        use_cpu_flex,
        ..Default::default()
    };

    let rep = neuroaxis_workspace::train_ftpo_guardrail_lora(
        &trunk_ckpt,
        &bpe_path,
        &examples,
        &out_ckpt,
        &cfg,
    )
    .map_err(|e| format!("train realizer-ftpo failed: {e}"))?;

    println!(
        "=== M143-4 Antidoom FTPO Report (committed={} rolled_back={}) ===",
        rep.committed, rep.rolled_back
    );
    println!(
        "  examples: input={} kept={} ches_filtered={} invalid={} anchors={} (ratio={:.3})",
        rep.input_examples,
        rep.kept_examples,
        rep.filtered_high_ches,
        rep.filtered_invalid,
        rep.anchor_replay_count,
        rep.anchor_replay_ratio
    );
    println!(
        "  anchor_ppl: pre={:.4} post={:.4} ratio={:.4} (gate<={:.4})",
        rep.pre_anchor_ppl, rep.post_anchor_ppl, rep.anchor_ppl_ratio, cfg.max_anchor_ppl_ratio
    );
    println!(
        "  fail_pos_margin: pre={:.4} post={:.4} | mean_pos_logp_delta={:+.4} | bytes={} elapsed={:.0}ms",
        rep.pre_fail_pos_margin,
        rep.post_fail_pos_margin,
        rep.mean_pos_logp_delta,
        rep.adapter_bytes,
        rep.elapsed_ms
    );
    if let Some(reason) = rep.rollback_reason {
        return Err(format!("FTPO guardrail ROLLED BACK atomically: {reason}"));
    }
    println!("Saved guardrail LoRA -> {}", out_ckpt.display());
    Ok(())
}
