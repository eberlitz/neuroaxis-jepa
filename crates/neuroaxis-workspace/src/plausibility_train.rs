//! Milestone 53a / H2: Strictly Leak-Free Permissive Trainer for [`PlausibilityScorer`] (`train-plausibility`).
//!
//! Trains an additive `< 5 MiB` `PlausibilityScorer` (`data/checkpoints/plausibility_{dim}d.bpk`)
//! over frozen `ContextualTextEncoder` (`512d`) sentence representations using ONLY four permissive
//! leak-free knowledge sources (0% `PIQA`, 0% `CommonsenseQA`, 0% `WinoGrande`, 0% `ARC`,
//! 0% Share-Alike / NC data):
//! 1. **ATOMIC 2020** (`train.tsv`, `CC BY 4.0`): verbalized causal/social commonsense edges.
//! 2. **Visual Genome scene graphs** (`relationships.json`, `attributes.json`, `CC BY 4.0`).
//! 3. **Common Pile / Cosmopedia** (`common_pile_m122` + `cosmopedia_m122`, `art_idx % 10 != 0`):
//!    consecutive sentence pairs `(S_t, S_{t+1})` with cross-article hard negatives.
//! 4. **WordNet 3.0** clean glosses from `AssociativeMemory` (stripped at `;`) with same-POS hard negatives.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::time::Instant;

use burn::nn::loss::CrossEntropyLossConfig;
use burn::optim::{AdamWConfig, GradientsParams};
use burn::prelude::*;
use burn::tensor::{Int, TensorData, activation};
use neuroaxis_core::{LanguageTag, l2_normalize};
use neuroaxis_grounding::{
    ContextualTextConfig, ContextualTextEncoder, PlausibilityConfig, PlausibilityScorer,
};
use neuroaxis_ingest::{
    EvalLeakIndex, load_coco_val_image_ids, stream_vg_attributes, stream_vg_relationships,
};
use neuroaxis_memory::AssociativeMemory;

use crate::declarative_index::ensure_permissive_commonsense_cache;
use crate::model::WorkspaceError;
use crate::text_train::build_word_embedding_lookup;

/// Hyperparameters for [`train_plausibility_scorer`].
#[derive(Debug, Clone)]
pub struct PlausibilityTrainConfig {
    pub dim: usize,
    pub epochs: usize,
    pub batch_size: usize,
    pub max_visual_genome: usize,
    pub max_common_pile: usize,
    pub max_wordnet: usize,
    pub max_atomic2020: usize,
    pub lr: f64,
    pub seed: u64,
}

impl Default for PlausibilityTrainConfig {
    fn default() -> Self {
        Self {
            dim: neuroaxis_core::DEFAULT_CONCEPT_DIM,
            epochs: 14,
            batch_size: 256,
            max_visual_genome: 10_000,
            max_common_pile: 16_000,
            max_wordnet: 4_000,
            max_atomic2020: 14_000,
            lr: 1.5e-3,
            seed: 53,
        }
    }
}

/// Summary report emitted by [`train_plausibility_scorer`].
#[derive(Debug, Clone)]
pub struct PlausibilityTrainReport {
    pub total_triplets: usize,
    pub train_triplets: usize,
    pub val_triplets: usize,
    pub visual_genome_triplets: usize,
    pub common_pile_triplets: usize,
    pub wordnet_triplets: usize,
    pub atomic2020_triplets: usize,
    pub atomic2020_eval_overlaps_dropped: usize,
    pub unique_texts_encoded: usize,
    pub final_loss: f32,
    pub val_2way_acc_before: f32,
    pub val_2way_acc_after: f32,
    pub val_4way_acc_before: f32,
    pub val_4way_acc_after: f32,
    pub elapsed_secs: f64,
}

#[derive(Clone)]
struct TextTriplet {
    premise: String,
    pos_choice: String,
    neg_choice: String,
}

#[derive(Clone, Copy)]
struct IndexedTriplet {
    p_idx: usize,
    pos_c_idx: usize,
    pos_pc_idx: usize,
    neg_c_idx: usize,
    neg_pc_idx: usize,
}

fn shuffle_deterministic<T>(items: &mut [T], seed: u64) {
    let n = items.len();
    if n < 2 {
        return;
    }
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    for i in (1..n).rev() {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let j = ((state >> 33) as usize) % (i + 1);
        items.swap(i, j);
    }
}

fn split_sentences_clean(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw in text.split(['.', '!', '?', '\n']) {
        let s = raw.trim();
        let wc = s.split_whitespace().count();
        if (5..=96).contains(&wc) && s.len() <= 640 {
            out.push(s.to_string());
        }
    }
    out
}

fn collect_visual_genome_triplets(
    vg_dir: &Path,
    eval_dir: Option<&Path>,
    max_triplets: usize,
    seed: u64,
) -> Vec<TextTriplet> {
    if !vg_dir.is_dir() || max_triplets == 0 {
        return Vec::new();
    }
    let eval_dedup = eval_dir
        .filter(|d| d.is_dir())
        .and_then(|d| EvalLeakIndex::from_eval_dir(d).ok());
    let coco_val_ids = eval_dir
        .map(|ed| load_coco_val_image_ids(&ed.join("coco2017").join("annotations").join("captions_val2017.json")))
        .unwrap_or_default();
    let empty_dhash = HashSet::new();
    let cap_raw = max_triplets.saturating_mul(2);

    let mut pairs: Vec<(u8, String, String)> = Vec::new();
    let rels_path = vg_dir.join("relationships.json");
    if rels_path.is_file() {
        let _ = stream_vg_relationships(&rels_path, &coco_val_ids, &empty_dhash, eval_dedup.as_ref(), |t| {
            if pairs.len() >= cap_raw {
                return;
            }
            let s = t.subject.trim();
            let p = t.predicate.trim();
            let o = t.object.trim();
            if s.len() >= 2 && p.len() >= 2 && o.len() >= 2 && !s.eq_ignore_ascii_case(o) {
                pairs.push((0, format!("Where is {s} {p}?"), o.to_string()));
            }
        });
    }
    let attrs_path = vg_dir.join("attributes.json");
    if attrs_path.is_file() {
        let attr_cap = pairs.len().saturating_add(max_triplets);
        let _ = stream_vg_attributes(&attrs_path, &coco_val_ids, &empty_dhash, eval_dedup.as_ref(), |a| {
            if pairs.len() >= attr_cap {
                return;
            }
            let o = a.object.trim();
            let attr = a.attribute.trim();
            if o.len() >= 2 && attr.len() >= 2 && !o.eq_ignore_ascii_case(attr) {
                pairs.push((1, format!("What property describes {o}?"), attr.to_string()));
            }
        });
    }
    shuffle_deterministic(&mut pairs, seed ^ 0x5647);
    let mut out = Vec::with_capacity(max_triplets.min(pairs.len()));
    let n = pairs.len();
    if n >= 4 {
        for i in 0..n.min(max_triplets) {
            let (grp, ref prem, ref pos) = pairs[i];
            for step in 1..=12 {
                let j = (i + step * 7) % n;
                if pairs[j].0 == grp && !pairs[j].2.eq_ignore_ascii_case(pos) {
                    out.push(TextTriplet {
                        premise: prem.clone(),
                        pos_choice: pos.clone(),
                        neg_choice: pairs[j].2.clone(),
                    });
                    break;
                }
            }
        }
    }
    out
}

fn collect_common_pile_triplets(
    train_dir: &Path,
    max_triplets: usize,
    seed: u64,
) -> Vec<TextTriplet> {
    if max_triplets == 0 {
        return Vec::new();
    }
    let candidates = [
        train_dir.join("common_pile_m122").join("libretexts.jsonl"),
        train_dir.join("common_pile_m122").join("pressbooks.jsonl"),
        train_dir.join("common_pile_m122").join("oercommons.jsonl"),
        train_dir.join("cosmopedia_m122").join("openstax.jsonl"),
        train_dir.join("cosmopedia_m122").join("khanacademy.jsonl"),
        train_dir.join("cosmopedia_m122").join("wikihow.jsonl"),
    ];
    let per_file_cap = (max_triplets * 2 / candidates.len().max(1)).max(500);
    let mut raw_pairs: Vec<(usize, String, String)> = Vec::new();
    let mut doc_id = 0usize;

    for path in &candidates {
        if !path.is_file() {
            continue;
        }
        let Ok(file) = File::open(path) else { continue };
        let reader = BufReader::new(file);
        let mut from_file = 0usize;
        for (art_idx, line) in reader.lines().map_while(Result::ok).enumerate() {
            if art_idx.is_multiple_of(10) {
                continue;
            }
            let Ok(val) = serde_json::from_str::<serde_json::Value>(&line) else {
                continue;
            };
            let text = val
                .get("text")
                .or_else(|| val.get("content"))
                .or_else(|| val.get("body"))
                .and_then(|v| v.as_str());
            let Some(text) = text else { continue };
            let sents = split_sentences_clean(text);
            if sents.len() < 2 {
                continue;
            }
            doc_id += 1;
            let take_pairs = (sents.len() - 1).min(4);
            for i in 0..take_pairs {
                raw_pairs.push((doc_id, sents[i].clone(), sents[i + 1].clone()));
                from_file += 1;
                if from_file >= per_file_cap {
                    break;
                }
            }
            if from_file >= per_file_cap {
                break;
            }
        }
    }

    shuffle_deterministic(&mut raw_pairs, seed ^ 0x4350);
    let n = raw_pairs.len();
    let mut out = Vec::with_capacity(max_triplets.min(n));
    if n >= 4 {
        for i in 0..n.min(max_triplets) {
            let (art_i, ref prem, ref pos) = raw_pairs[i];
            for step in 1..=8 {
                let j = (i + step * 13) % n;
                if raw_pairs[j].0 != art_i && raw_pairs[j].2 != *pos && raw_pairs[j].2 != *prem {
                    out.push(TextTriplet {
                        premise: prem.clone(),
                        pos_choice: pos.clone(),
                        neg_choice: raw_pairs[j].2.clone(),
                    });
                    break;
                }
            }
        }
    }
    out
}

fn collect_wordnet_gloss_triplets(
    memory: &AssociativeMemory,
    max_triplets: usize,
    seed: u64,
) -> Vec<TextTriplet> {
    if max_triplets == 0 {
        return Vec::new();
    }
    let en = LanguageTag::en();
    let mut pairs: Vec<(String, String)> = Vec::new();
    for &cid in memory.concept_order() {
        let Some(node) = memory.concept(cid) else {
            continue;
        };
        if node.provisional || node.nameless || memory.is_quarantined(cid) {
            continue;
        }
        let Some(def) = node.definition.as_deref() else {
            continue;
        };
        let clean = def.split(';').next().unwrap_or("").trim();
        let wc = clean.split_whitespace().count();
        if !(3..=24).contains(&wc) {
            continue;
        }
        let lbl = memory.label_for(cid, &en);
        let lbl_clean = lbl.replace('_', " ");
        if lbl_clean.len() < 3 {
            continue;
        }
        pairs.push((format!("What is {clean}?"), lbl_clean));
        if pairs.len() >= max_triplets * 3 {
            break;
        }
    }
    shuffle_deterministic(&mut pairs, seed ^ 0x4444);
    let n = pairs.len();
    let mut out = Vec::new();
    if n >= 4 {
        for i in 0..n.min(max_triplets) {
            let neg_idx = (i + 1 + (i % (n - 2))) % n;
            if !pairs[neg_idx].1.eq_ignore_ascii_case(&pairs[i].1) {
                out.push(TextTriplet {
                    premise: pairs[i].0.clone(),
                    pos_choice: pairs[i].1.clone(),
                    neg_choice: pairs[neg_idx].1.clone(),
                });
            }
        }
    }
    out
}

fn eval_plausibility_val(
    model: &PlausibilityScorer,
    val: &[IndexedTriplet],
    emb_bank: &[Vec<f32>],
    infer_dev: &Device,
) -> Result<(f32, f32), WorkspaceError> {
    if val.len() < 4 {
        return Ok((0.5, 0.25));
    }
    let n = val.len();
    let mut hp_pos = Vec::with_capacity(n);
    let mut hc_pos = Vec::with_capacity(n);
    let mut hpc_pos = Vec::with_capacity(n);
    let mut hc_neg = Vec::with_capacity(n);
    let mut hpc_neg = Vec::with_capacity(n);
    let mut hc_n2 = Vec::with_capacity(n);
    let mut hpc_n2 = Vec::with_capacity(n);
    let mut hc_n3 = Vec::with_capacity(n);
    let mut hpc_n3 = Vec::with_capacity(n);

    for (i, tr) in val.iter().enumerate() {
        let j2 = (i + 7) % n;
        let j3 = (i + 19) % n;
        hp_pos.push(emb_bank[tr.p_idx].clone());
        hc_pos.push(emb_bank[tr.pos_c_idx].clone());
        hpc_pos.push(emb_bank[tr.pos_pc_idx].clone());
        hc_neg.push(emb_bank[tr.neg_c_idx].clone());
        hpc_neg.push(emb_bank[tr.neg_pc_idx].clone());
        hc_n2.push(emb_bank[val[j2].pos_c_idx].clone());
        hpc_n2.push(emb_bank[val[j2].pos_pc_idx].clone());
        hc_n3.push(emb_bank[val[j3].pos_c_idx].clone());
        hpc_n3.push(emb_bank[val[j3].pos_pc_idx].clone());
    }

    let s_pos = model
        .score_pairs_batch(&hp_pos, &hc_pos, &hpc_pos, infer_dev)
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;
    let s_neg = model
        .score_pairs_batch(&hp_pos, &hc_neg, &hpc_neg, infer_dev)
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;
    let s_n2 = model
        .score_pairs_batch(&hp_pos, &hc_n2, &hpc_n2, infer_dev)
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;
    let s_n3 = model
        .score_pairs_batch(&hp_pos, &hc_n3, &hpc_n3, infer_dev)
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;

    let mut hit2 = 0usize;
    let mut hit4 = 0usize;
    for i in 0..n {
        if s_pos[i] > s_neg[i] {
            hit2 += 1;
            if s_pos[i] > s_n2[i] && s_pos[i] > s_n3[i] {
                hit4 += 1;
            }
        }
    }
    Ok((hit2 as f32 / n as f32, hit4 as f32 / n as f32))
}

/// Trains and saves the additive leak-free [`PlausibilityScorer`] (`plausibility_{dim}d.bpk`).
pub fn train_plausibility_scorer(
    memory: &AssociativeMemory,
    datasets_root: &Path,
    ckpt_dir: &Path,
    cfg: &PlausibilityTrainConfig,
    device: &Device,
) -> Result<PlausibilityTrainReport, WorkspaceError> {
    let t0 = Instant::now();
    let dim = cfg.dim;
    let infer_dev = device.clone().without_autodiff();
    let train_dev = device.clone().autodiff();
    train_dev.seed(cfg.seed);

    let ctx_path = ckpt_dir.join(format!("contextual_text_{dim}d.bpk"));
    if !ctx_path.is_file() {
        return Err(WorkspaceError::InvalidConfig(format!(
            "missing required frozen encoder '{}'; run `train-text-encoder` first",
            ctx_path.display()
        )));
    }
    let ctx_enc = ContextualTextEncoder::new(&ContextualTextConfig::for_dim(dim), &infer_dev)
        .load_checkpoint(&ctx_path)
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;
    let word_lookup = build_word_embedding_lookup(memory);

    let eval_dir = datasets_root.parent().map(|p| p.join("eval"));
    let wordnet_dir = datasets_root.parent().map(|p| p.join("cache").join("wordnet30"));
    let cs_cache_tsv = ckpt_dir.join("permissive_commonsense_en.tsv");
    let _ = ensure_permissive_commonsense_cache(
        datasets_root,
        wordnet_dir.as_deref().filter(|p| p.is_dir()),
        eval_dir.as_deref().filter(|p| p.is_dir()),
        &cs_cache_tsv,
    );

    let vg_triplets = collect_visual_genome_triplets(
        &datasets_root.join("visual_genome"),
        eval_dir.as_deref(),
        cfg.max_visual_genome,
        cfg.seed,
    );
    let cp_triplets = collect_common_pile_triplets(datasets_root, cfg.max_common_pile, cfg.seed);
    let wn_triplets = collect_wordnet_gloss_triplets(memory, cfg.max_wordnet, cfg.seed);
    let atomic_path = datasets_root.join("atomic2020").join("train.tsv");
    let (atomic_triplets, atomic_stats) = if cfg.max_atomic2020 > 0 && atomic_path.is_file() {
        collect_atomic2020_triplets(&atomic_path, eval_dir.as_deref(), cfg.max_atomic2020, cfg.seed)
    } else {
        (Vec::new(), neuroaxis_ingest::Atomic2020StreamStats::default())
    };

    let visual_genome_triplets = vg_triplets.len();
    let common_pile_triplets = cp_triplets.len();
    let wordnet_triplets_n = wn_triplets.len();
    let atomic2020_triplets = atomic_triplets.len();
    let atomic2020_eval_overlaps_dropped = atomic_stats.skipped_eval_overlap;

    let mut all_triplets = Vec::with_capacity(
        visual_genome_triplets + common_pile_triplets + wordnet_triplets_n + atomic2020_triplets,
    );
    all_triplets.extend(vg_triplets);
    all_triplets.extend(cp_triplets);
    all_triplets.extend(wn_triplets);
    all_triplets.extend(atomic_triplets);
    if all_triplets.len() < 16 {
        return Err(WorkspaceError::InvalidConfig(
            "too few leak-free triplets collected for train-plausibility".to_string(),
        ));
    }
    shuffle_deterministic(&mut all_triplets, cfg.seed ^ 0x5353);

    // Deduplicate all unique texts so each string is encoded ONCE on Vulkan
    let mut text_to_id: HashMap<String, usize> = HashMap::new();
    let mut unique_texts: Vec<String> = Vec::new();
    let mut intern = |s: String| -> usize {
        if let Some(&id) = text_to_id.get(&s) {
            id
        } else {
            let id = unique_texts.len();
            unique_texts.push(s.clone());
            text_to_id.insert(s, id);
            id
        }
    };

    let mut indexed: Vec<IndexedTriplet> = Vec::with_capacity(all_triplets.len());
    for tr in &all_triplets {
        let p_idx = intern(tr.premise.clone());
        let pos_c_idx = intern(tr.pos_choice.clone());
        let pos_pc_idx = intern(format!("{} {}", tr.premise, tr.pos_choice));
        let neg_c_idx = intern(tr.neg_choice.clone());
        let neg_pc_idx = intern(format!("{} {}", tr.premise, tr.neg_choice));
        indexed.push(IndexedTriplet {
            p_idx,
            pos_c_idx,
            pos_pc_idx,
            neg_c_idx,
            neg_pc_idx,
        });
    }

    let unique_texts_encoded = unique_texts.len();
    let mut emb_bank: Vec<Vec<f32>> = Vec::with_capacity(unique_texts_encoded);
    let lookup_fn = |w: &str| word_lookup.get(w).map(Vec::as_slice);
    for chunk in unique_texts.chunks(256) {
        let chunk_vec = chunk.to_vec();
        let vecs = ctx_enc
            .encode_sentences_with_lookup(&chunk_vec, lookup_fn, &infer_dev)
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
        emb_bank.extend(vecs.into_iter().map(|v| l2_normalize(&v)));
    }

    let val_count = (indexed.len() / 10).clamp(4, 3_600);
    let split = indexed.len().saturating_sub(val_count);
    let (train_slice, val_slice) = indexed.split_at(split);
    let mut train_set = train_slice.to_vec();

    let p_cfg = PlausibilityConfig::for_dim(dim);
    let mut model = PlausibilityScorer::new(&p_cfg, &train_dev);
    let (val_2way_acc_before, val_4way_acc_before) =
        eval_plausibility_val(&model, val_slice, &emb_bank, &infer_dev)?;

    let mut optim = AdamWConfig::new().with_weight_decay(1e-4).init();
    let ce_loss = CrossEntropyLossConfig::new().init(&train_dev);
    let bs = cfg.batch_size.clamp(8, 256).min(train_set.len());
    let mut final_loss = 0.0_f32;

    for ep in 0..cfg.epochs.max(1) {
        shuffle_deterministic(&mut train_set, cfg.seed.wrapping_add((ep as u64 + 1) * 97));
        let frac = (ep as f64) / (cfg.epochs.max(1) as f64);
        let lr = cfg.lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f64::consts::PI * frac).cos()));

        for start in (0..train_set.len()).step_by(bs) {
            let end = (start + bs).min(train_set.len());
            let n = end - start;
            if n < 4 {
                continue;
            }
            let batch = &train_set[start..end];
            let mut p_flat = Vec::with_capacity(n * dim);
            let mut cp_flat = Vec::with_capacity(n * dim);
            let mut pcp_flat = Vec::with_capacity(n * dim);
            let mut cn_flat = Vec::with_capacity(n * dim);
            let mut pcn_flat = Vec::with_capacity(n * dim);
            let mut cs_flat = Vec::with_capacity(n * dim);
            let mut pcs_flat = Vec::with_capacity(n * dim);

            for (i, tr) in batch.iter().enumerate() {
                let sh = &batch[(i + 1) % n];
                p_flat.extend_from_slice(&emb_bank[tr.p_idx]);
                cp_flat.extend_from_slice(&emb_bank[tr.pos_c_idx]);
                pcp_flat.extend_from_slice(&emb_bank[tr.pos_pc_idx]);
                cn_flat.extend_from_slice(&emb_bank[tr.neg_c_idx]);
                pcn_flat.extend_from_slice(&emb_bank[tr.neg_pc_idx]);
                cs_flat.extend_from_slice(&emb_bank[sh.pos_c_idx]);
                pcs_flat.extend_from_slice(&emb_bank[sh.pos_pc_idx]);
            }

            let hp = Tensor::<2>::from_data(TensorData::new(p_flat, [n, dim]), &train_dev);
            let hcp = Tensor::<2>::from_data(TensorData::new(cp_flat, [n, dim]), &train_dev);
            let hpcp = Tensor::<2>::from_data(TensorData::new(pcp_flat, [n, dim]), &train_dev);
            let hcn = Tensor::<2>::from_data(TensorData::new(cn_flat, [n, dim]), &train_dev);
            let hpcn = Tensor::<2>::from_data(TensorData::new(pcn_flat, [n, dim]), &train_dev);
            let hcs = Tensor::<2>::from_data(TensorData::new(cs_flat, [n, dim]), &train_dev);
            let hpcs = Tensor::<2>::from_data(TensorData::new(pcs_flat, [n, dim]), &train_dev);

            let (pred_c, pos_logits) = model.forward_scores(hp.clone(), hcp.clone(), hpcp);
            let neg1_logits = model.forward_pair_logit(hp.clone(), hcn.clone(), hpcn);
            let neg2_logits = model.forward_pair_logit(hp, hcs, hpcs);

            // Loss 1: Asymmetric Premise -> Consequence JEPA InfoNCE (with hard negs appended)
            let cands = Tensor::cat(vec![hcp, hcn], 0); // [2n, dim]
            let sim_mat = pred_c.matmul(cands.transpose()).mul_scalar(14.0); // [n, 2n]
            let targets = Tensor::<1, Int>::from_data(
                TensorData::new((0..n as i32).collect::<Vec<i32>>(), [n]),
                &train_dev,
            );
            let loss_jepa = ce_loss.forward(sim_mat, targets);

            // Loss 2: Hard-negative BCE + margin ranking loss
            let bce_pos = activation::softplus(pos_logits.clone().mul_scalar(-1.0), 1.0).mean();
            let bce_n1 = activation::softplus(neg1_logits.clone(), 1.0).mean();
            let bce_n2 = activation::softplus(neg2_logits.clone(), 1.0).mean();
            let rank_n1 = activation::softplus(neg1_logits - pos_logits.clone() + 0.6, 1.0).mean();
            let rank_n2 = activation::softplus(neg2_logits - pos_logits + 0.6, 1.0).mean();
            let loss_pair = (bce_pos + (bce_n1 + bce_n2).mul_scalar(0.5))
                + (rank_n1 + rank_n2).mul_scalar(0.35);

            let total = loss_jepa.mul_scalar(0.50) + loss_pair;
            if ep + 1 == cfg.epochs && end == train_set.len() {
                final_loss = total.clone().into_scalar::<f32>();
            }
            let grads = GradientsParams::from_grads(total.backward(), &model);
            model = optim.step(lr, model, grads);
        }
    }

    let (val_2way_acc_after, val_4way_acc_after) =
        eval_plausibility_val(&model, val_slice, &emb_bank, &infer_dev)?;
    let out_path = ckpt_dir.join(format!("plausibility_{dim}d.bpk"));
    if out_path.is_file() {
        if let Some(parent) = ckpt_dir.parent() {
            let prev_dir = parent.join("checkpoints_prev");
            if std::fs::create_dir_all(&prev_dir).is_ok() {
                let ts = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0);
                let bak = prev_dir.join(format!("{ts}_plausibility_{dim}d.bpk"));
                let _ = std::fs::copy(&out_path, &bak);
            }
        }
    }
    model
        .save_checkpoint(&out_path)
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;

    Ok(PlausibilityTrainReport {
        total_triplets: indexed.len(),
        train_triplets: train_set.len(),
        val_triplets: val_slice.len(),
        visual_genome_triplets,
        common_pile_triplets,
        wordnet_triplets: wordnet_triplets_n,
        atomic2020_triplets,
        atomic2020_eval_overlaps_dropped,
        unique_texts_encoded,
        final_loss,
        val_2way_acc_before,
        val_2way_acc_after,
        val_4way_acc_before,
        val_4way_acc_after,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

fn verbalize_atomic2020(rel: &str, head: &str, tail: &str) -> Option<(String, String, u8)> {
    let h = neuroaxis_ingest::clean_atomic_text(head);
    let t = neuroaxis_ingest::clean_atomic_text(tail);
    let h = h.trim();
    let t = t.trim();
    if h.len() < 3 || t.len() < 2 || h.eq_ignore_ascii_case(t) {
        return None;
    }
    let (premise, group) = match rel.trim() {
        "ObjectUse" => (format!("What is {h} used for?"), 0u8),
        "AtLocation" => (format!("Where would you find {h}?"), 1u8),
        "MadeUpOf" => (format!("What is {h} made of?"), 2u8),
        "HasProperty" | "xAttr" => (format!("What property describes {h}?"), 3u8),
        "CapableOf" => (format!("What is {h} capable of doing?"), 4u8),
        "Causes" | "xEffect" | "oEffect" | "isAfter" => {
            (format!("What happens as a result of {h}?"), 5u8)
        }
        "xNeed" | "isBefore" | "HasSubEvent" => (format!("What is needed before {h}?"), 6u8),
        "xReason" | "xIntent" => (format!("Why would {h} happen?"), 7u8),
        "xReact" | "oReact" | "xWant" | "oWant" | "Desires" => {
            (format!("What does {h} make someone feel or want?"), 8u8)
        }
        _ => return None,
    };
    Some((premise, t.to_string(), group))
}

fn collect_atomic2020_triplets(
    path: &Path,
    eval_dir: Option<&Path>,
    max_triplets: usize,
    seed: u64,
) -> (Vec<TextTriplet>, neuroaxis_ingest::Atomic2020StreamStats) {
    if max_triplets == 0 || !path.is_file() {
        return (Vec::new(), neuroaxis_ingest::Atomic2020StreamStats::default());
    }
    let dedup = eval_dir
        .filter(|d| d.is_dir())
        .and_then(|d| neuroaxis_ingest::EvalLeakIndex::from_eval_dir(d).ok());

    let mut per_group: [Vec<(String, String)>; 9] = Default::default();
    let cap_per_group = (max_triplets / 9).max(64) * 2;
    let stats = neuroaxis_ingest::stream_atomic2020_edges(path, dedup.as_ref(), |edge| {
        if let Some((premise, pos, grp)) = verbalize_atomic2020(&edge.relation, &edge.head, &edge.tail) {
            let bucket = &mut per_group[grp as usize];
            if bucket.len() < cap_per_group {
                bucket.push((premise, pos));
            }
        }
    })
    .unwrap_or_default();

    let mut out = Vec::with_capacity(max_triplets);
    for (g_idx, bucket) in per_group.iter_mut().enumerate() {
        if bucket.len() < 2 {
            continue;
        }
        shuffle_deterministic(bucket, seed ^ ((g_idx as u64 + 1) * 0x9E37));
        let n = bucket.len();
        for i in 0..n {
            if out.len() >= max_triplets {
                break;
            }
            let (ref premise, ref pos) = bucket[i];
            let mut neg_opt = None;
            for offset in 1..=8.min(n - 1) {
                let cand = &bucket[(i + offset) % n].1;
                if !cand.eq_ignore_ascii_case(pos) {
                    neg_opt = Some(cand.clone());
                    break;
                }
            }
            if let Some(neg) = neg_opt {
                out.push(TextTriplet {
                    premise: premise.clone(),
                    pos_choice: pos.clone(),
                    neg_choice: neg,
                });
            }
        }
    }
    shuffle_deterministic(&mut out, seed ^ 0xA701);
    out.truncate(max_triplets);
    (out, stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn m71_collect_atomic2020_triplets_dedups_eval_and_builds_hard_negatives() {
        let dir = std::env::temp_dir().join(format!("neuroaxis_m71_plaus_{}", std::process::id()));
        let piqa_dir = dir.join("eval").join("piqa");
        std::fs::create_dir_all(&piqa_dir).expect("mkdir piqa");
        std::fs::write(
            piqa_dir.join("valid.jsonl"),
            r#"{"goal":"Remove soap scum from shower door.","sol1":"Rub hard with dryer sheets.","sol2":"Rub hard with bed sheets."}"#,
        )
        .expect("write piqa");

        let tsv = dir.join("train.tsv");
        {
            let mut f = std::fs::File::create(&tsv).expect("create tsv");
            writeln!(f, "head\trelation\ttail").expect("w");
            writeln!(f, "hammer\tObjectUse\tdrive nails").expect("w");
            writeln!(f, "wrench\tObjectUse\ttighten bolts").expect("w");
            writeln!(f, "scissors\tObjectUse\tcut paper").expect("w");
            writeln!(f, "PersonX drops glass\txEffect\tglass shatters").expect("w");
            writeln!(f, "PersonX touches fire\txEffect\tgets burned").expect("w");
            writeln!(f, "Remove soap scum from shower door\txNeed\tdryer sheets").expect("w");
        }

        let (triplets, stats) =
            collect_atomic2020_triplets(&tsv, Some(&dir.join("eval")), 16, 42);
        let _ = std::fs::remove_dir_all(&dir);

        assert_eq!(stats.skipped_eval_overlap, 1);
        assert!(triplets.len() >= 4, "expected >=4 triplets, got {}", triplets.len());
        for tr in &triplets {
            assert!(!tr.premise.to_ascii_lowercase().contains("soap scum"));
            assert_ne!(tr.pos_choice, tr.neg_choice);
        }
    }
}
