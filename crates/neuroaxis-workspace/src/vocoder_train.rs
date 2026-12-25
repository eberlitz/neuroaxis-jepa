//! Leak-Free Additive Bilingual Trainer for [`TextVocoder`] (`M57`, `R-090`/`R-091`/`R-078`).
//!
//! Strictly additive & leak-free:
//! - Keeps `VisionEncoder512`, `AudioEncoder512`, `TemporalVisionEncoder`, `TactileAdapter`,
//!   `ContextualTextEncoder`, `WorkspaceModel Core v3`, and `AssociativeMemory` 100% FROZEN.
//! - Trains a pure-Rust invertible `8,192`-token `ByteBpeTokenizer` (`text_vocoder_bpe.json`)
//!   and `~19.3M`-param `BD3-LM` `TextVocoder` (`text_vocoder_512d.bpk`) on:
//!   1. `SimpleWiki EN` (`art_idx % 10 != 0` strictly train split) multi-block paragraphs
//!   2. `PtWiki PT` multi-block paragraphs
//!   3. `TinyStories` multi-block narrative continuations (`>= 96` tokens)
//!   4. Grounded bilingual (`EN`/`PT`) `AssociativeMemory` concept/relation realizations +
//!      Affect/Intent conditioning + diverse zero-shot Plane-3 Pointer-Copy examples.

use std::collections::HashSet;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::time::Instant;

use burn::grad_clipping::GradientClippingConfig;
use burn::optim::GradientsParams;
use burn::prelude::*;
use burn::tensor::{FloatDType, Int, TensorData, activation};
use neuroaxis_core::{
    DEFAULT_CONCEPT_DIM, LanguageTag, SemanticRelationKind, l2_norm, l2_normalize,
};
use neuroaxis_grounding::{
    BPE_COPY_BASE_ID, BPE_EOS_ID, BPE_MASK_ID, BPE_MAX_COPY_SLOTS, BPE_PAD_ID, ByteBpeTokenizer,
    ContextualTextConfig, ContextualTextEncoder, TextVocoder, TextVocoderProfile,
    VOCODER_BLOCK_SIZE, VOCODER_COND_DIM, VOCODER_INTENT_ANSWER,
    VOCODER_INTENT_ASK_CLARIFICATION, VOCODER_INTENT_EXPRESS_JOY, VOCODER_INTENT_EXPRESS_PAIN,
    VOCODER_INTENT_REFUSAL, VOCODER_INTENT_REPORT_FACT,
    VOCODER_INTENT_STATEMENT, VOCODER_LANG_EN, VOCODER_LANG_OTHER, VOCODER_LANG_PT,
    VOCODER_MAX_COPY_SLOTS, VOCODER_MAX_SLOTS, VocoderBucketMasks, VocoderOptimizerKind,
    build_vocoder_cond_vec, sparse_cross_entropy_nll,
};
use neuroaxis_memory::AssociativeMemory;

use crate::model::{WorkspaceConfig, WorkspaceError, WorkspaceModel};
use crate::text_planes::extract_verbatim_spans;
use crate::text_train::build_word_embedding_lookup;
use crate::vocoder_pipeline::build_vocoder_slots_batch;

/// Training hyperparameters for [`train_text_vocoder`].
#[derive(Debug, Clone)]
pub struct TextVocoderTrainConfig {
    pub dim: usize,
    pub profile: TextVocoderProfile,
    pub vocab_size: usize,
    pub block_size: usize,
    pub out_ckpt: Option<std::path::PathBuf>,
    pub epochs: usize,
    pub batch_size: usize,
    pub lr: f64,
    pub max_wiki_en: usize,
    pub max_wiki_pt: usize,
    pub max_stories: usize,
    pub max_grounded_pairs: usize,
    pub max_dialogue_pairs: usize,
    pub max_oasst_per_lang: usize,
    pub warm_start: bool,
    pub optimizer: VocoderOptimizerKind,
    pub seed: u64,
    /// M110: Optional path to balanced childhood-scale clause corpus (`en`/`pt`/`es`/`de`).
    /// When set, activates inverted-comprehension chunked streaming training.
    pub childhood_corpus_dir: Option<PathBuf>,
    /// M110: Approximate target BPE token budget per language (`~9M` -> `~36M` total).
    pub max_tokens_per_lang: usize,
    /// M110: Classifier-free conditioning dropout probability (`R-267`).
    pub p_uncond: f32,
    /// M110: Number of clauses materialized into `QuantizedSlots` per streaming chunk.
    pub chunk_clauses: usize,
    /// M110: Clause-level block horizon (`1..=4` blocks of `B=8`, i.e., `8..=32` tokens).
    pub max_blocks: usize,
    /// M110: Optional explicit warm-start checkpoint path (defaults to `text_vocoder_<dim>d.bpk`).
    pub warm_start_ckpt: Option<PathBuf>,
    /// M110: Starting chunk index for deterministic corpus continuation.
    pub start_chunk: usize,
    /// M110: Optional maximum number of chunks to train in this run (for cosine LR annealing).
    pub max_chunks: Option<usize>,
    /// Pre-flight probe mode: run exactly 1 chunk and emit throughput summary.
    pub probe_only: bool,
}

impl Default for TextVocoderTrainConfig {
    fn default() -> Self {
        let profile = TextVocoderProfile::Desktop60M;
        let p_cfg = profile.config_for_dim(DEFAULT_CONCEPT_DIM);
        Self {
            dim: DEFAULT_CONCEPT_DIM,
            profile,
            vocab_size: p_cfg.vocab_size,
            block_size: 16,
            out_ckpt: None,
            epochs: 10,
            batch_size: 64,
            lr: 6.0e-4,
            max_wiki_en: 6_000,
            max_wiki_pt: 6_000,
            max_stories: 2_000,
            max_grounded_pairs: 20_000,
            max_dialogue_pairs: 6_000,
            max_oasst_per_lang: 4_500,
            warm_start: false,
            optimizer: VocoderOptimizerKind::default(),
            seed: 64,
            childhood_corpus_dir: None,
            max_tokens_per_lang: 9_000_000,
            p_uncond: 0.12,
            chunk_clauses: 32_768,
            max_blocks: 3,
            warm_start_ckpt: None,
            start_chunk: 0,
            max_chunks: None,
            probe_only: false,
        }
    }
}

/// Summary report emitted by [`train_text_vocoder`].
#[derive(Debug, Clone)]
pub struct TextVocoderTrainReport {
    pub vocab_size: usize,
    pub bpe_merges: usize,
    pub param_count: usize,
    pub total_blocks: usize,
    pub copy_annotated_blocks: usize,
    pub final_loss: f32,
    pub final_mdlm_loss: f32,
    pub final_copy_loss: f32,
    pub best_val_mdlm_loss: f32,
    pub best_val_ppl: f32,
    pub elapsed_secs: f64,
}

/// Compact `i8`-quantized `16 × dim` slot buffer (`8 KiB` per sample vs `32 KiB` `f32`).
struct QuantizedSlots {
    n_active: u8,
    scales: Vec<f32>,
    data: Vec<i8>,
}

impl QuantizedSlots {
    fn from_vecs(vecs: &[Vec<f32>], max_slots: usize, dim: usize) -> Self {
        let n = vecs.len().min(max_slots);
        let mut scales = Vec::with_capacity(n);
        let mut data = Vec::with_capacity(n * dim);
        for v in vecs.iter().take(n) {
            let max_abs = v.iter().map(|x| x.abs()).fold(0.0f32, f32::max).max(1e-6);
            let scale = max_abs / 127.0;
            scales.push(scale);
            let inv = 1.0 / scale;
            for &x in v.iter().take(dim) {
                data.push((x * inv).round().clamp(-127.0, 127.0) as i8);
            }
            if v.len() < dim {
                data.extend(std::iter::repeat_n(0i8, dim - v.len()));
            }
        }
        Self {
            n_active: n as u8,
            scales,
            data,
        }
    }

    fn dequantize_into(&self, max_slots: usize, dim: usize, dst: &mut Vec<f32>, mask: &mut Vec<f32>) {
        let n = (self.n_active as usize).min(max_slots);
        for i in 0..max_slots {
            if i < n {
                let s = self.scales[i];
                let row = &self.data[i * dim..(i + 1) * dim];
                dst.extend(row.iter().map(|&q| (q as f32) * s));
                mask.push(1.0);
            } else {
                dst.extend(std::iter::repeat_n(0.0f32, dim));
                mask.push(0.0);
            }
        }
    }
}

struct PreparedVocoderBatch {
    bi: usize,
    total_len: usize,
    seq_i32: Vec<i32>,
    tgt_i32: Vec<i32>,
    mask_w: Vec<f32>,
    masked_idx: Vec<i32>,
    masked_tgt: Vec<i32>,
    masked_w: Vec<f32>,
    n_masked: usize,
    padded_m: usize,
    total_masked_w: f32,
    copy_gate_tgt: Vec<f32>,
    valid_mask_f: Vec<f32>,
    valid_cnt: f32,
    copy_slot_tgt: Vec<i32>,
    copy_slot_w: Vec<f32>,
    total_copy_pos: f32,
    noise_t_vals: Vec<f32>,
    s_flat: Vec<f32>,
    s_mask: Vec<f32>,
    c_flat: Vec<f32>,
    ck_flat: Vec<f32>,
    ck_mask: Vec<f32>,
}

#[allow(clippy::too_many_arguments)]
fn prepare_vocoder_batch(
    bi: usize,
    slice: &[VocoderBlockSample],
    slot_bank: &[QuantizedSlots],
    copy_bank: &[QuantizedSlots],
    blk: usize,
    dim: usize,
    p_uncond: f32,
    rng: &mut u64,
    valid_positions: &mut Vec<usize>,
) -> PreparedVocoderBatch {
    let bs = slice.len();
    let pref_len = bi * blk;
    let total_len = pref_len + blk;
    let n_tok = bs * blk;

    let mut seq_i32 = Vec::with_capacity(bs * total_len);
    let mut tgt_i32 = Vec::with_capacity(n_tok);
    let mut mask_w = vec![0.0f32; n_tok];
    let mut copy_gate_tgt = vec![0.0f32; n_tok];
    let mut copy_slot_tgt = vec![0i32; n_tok];
    let mut copy_slot_w = vec![0.0f32; n_tok];
    let mut noise_t_vals = Vec::with_capacity(bs);
    let mut s_flat = Vec::with_capacity(bs * VOCODER_MAX_SLOTS * dim);
    let mut s_mask = Vec::with_capacity(bs * VOCODER_MAX_SLOTS);
    let mut c_flat = Vec::with_capacity(bs * VOCODER_COND_DIM);
    let mut ck_flat = Vec::with_capacity(bs * VOCODER_MAX_COPY_SLOTS * dim);
    let mut ck_mask = Vec::with_capacity(bs * VOCODER_MAX_COPY_SLOTS);

    let mut total_masked_w = 0.0f32;
    let mut total_copy_pos = 0.0f32;

    let u0_t = ((splitmix64_next(rng) >> 33) as f32) / (u32::MAX as f32);
    let inv_bs = 1.0f32 / (bs.max(1) as f32);
    for (row, samp) in slice.iter().enumerate() {
        let u = (u0_t + (row as f32) * inv_bs).fract();
        let t = if u < 0.15 { 1.0 } else { 0.08 + 0.92 * u };
        noise_t_vals.push(t);
        let rb_w = (1.0 / t.clamp(0.18, 1.0)).min(5.5);

        let is_uncond = if p_uncond > 0.0 {
            let drop_r = ((splitmix64_next(rng) >> 33) as f32) / (u32::MAX as f32);
            drop_r < p_uncond
        } else {
            false
        };

        for &pid in &samp.prefix {
            seq_i32.push(pid as i32);
        }

        valid_positions.clear();
        for (pos, &tok) in samp.target_block.iter().enumerate() {
            if tok != BPE_PAD_ID {
                valid_positions.push(pos);
            }
        }
        let force_pos = if valid_positions.is_empty() {
            0
        } else {
            let r_fp = splitmix64_next(rng);
            valid_positions[(r_fp as usize) % valid_positions.len()]
        };

        for (pos, &tok) in samp.target_block.iter().enumerate() {
            tgt_i32.push(tok as i32);
            let r_p = splitmix64_next(rng);
            let p_draw = ((r_p >> 33) as f32) / (u32::MAX as f32);
            let is_m = (t >= 0.999 || p_draw < t) || pos == force_pos;
            if is_m {
                seq_i32.push(BPE_MASK_ID as i32);
                let tok_w = if tok == BPE_PAD_ID {
                    rb_w * 0.25
                } else if tok == BPE_EOS_ID {
                    rb_w * 2.0
                } else {
                    rb_w
                };
                mask_w[row * blk + pos] = tok_w;
                total_masked_w += tok_w;
                if !is_uncond
                    && tok >= BPE_COPY_BASE_ID
                    && tok < BPE_COPY_BASE_ID + (BPE_MAX_COPY_SLOTS as u16)
                {
                    let cslot = (tok - BPE_COPY_BASE_ID) as i32;
                    copy_gate_tgt[row * blk + pos] = 1.0;
                    copy_slot_tgt[row * blk + pos] = cslot;
                    copy_slot_w[row * blk + pos] = 1.0;
                    total_copy_pos += 1.0;
                }
            } else {
                seq_i32.push(tok as i32);
            }
        }

        if is_uncond {
            s_flat.extend(std::iter::repeat_n(0.0f32, VOCODER_MAX_SLOTS * dim));
            s_mask.extend(std::iter::repeat_n(0.0f32, VOCODER_MAX_SLOTS));
            c_flat.extend(std::iter::repeat_n(0.0f32, VOCODER_COND_DIM));
            ck_flat.extend(std::iter::repeat_n(0.0f32, VOCODER_MAX_COPY_SLOTS * dim));
            ck_mask.extend(std::iter::repeat_n(0.0f32, VOCODER_MAX_COPY_SLOTS));
        } else {
            slot_bank[samp.slots_idx].dequantize_into(
                VOCODER_MAX_SLOTS,
                dim,
                &mut s_flat,
                &mut s_mask,
            );
            c_flat.extend_from_slice(&samp.cond);
            if let Some(cidx) = samp.copy_keys_idx {
                copy_bank[cidx].dequantize_into(
                    VOCODER_MAX_COPY_SLOTS,
                    dim,
                    &mut ck_flat,
                    &mut ck_mask,
                );
            } else {
                ck_flat.extend(std::iter::repeat_n(0.0f32, VOCODER_MAX_COPY_SLOTS * dim));
                ck_mask.extend(std::iter::repeat_n(0.0f32, VOCODER_MAX_COPY_SLOTS));
            }
        }
    }

    let mut masked_idx = Vec::with_capacity(n_tok);
    let mut masked_tgt = Vec::with_capacity(n_tok);
    let mut masked_w = Vec::with_capacity(n_tok);
    let mut valid_mask_f = Vec::with_capacity(n_tok);
    let mut valid_cnt = 0.0f32;
    for (idx, &w) in mask_w.iter().enumerate() {
        if w > 0.0 {
            masked_idx.push(idx as i32);
            masked_tgt.push(tgt_i32[idx]);
            masked_w.push(w);
            valid_mask_f.push(1.0);
            valid_cnt += 1.0;
        } else {
            valid_mask_f.push(0.0);
        }
    }
    let n_masked = masked_idx.len();
    let padded_m = if n_masked > 0 {
        let pm = (n_masked.div_ceil(64) * 64).max(64);
        masked_idx.resize(pm, 0);
        masked_tgt.resize(pm, 0);
        masked_w.resize(pm, 0.0);
        pm
    } else {
        0
    };

    PreparedVocoderBatch {
        bi,
        total_len,
        seq_i32,
        tgt_i32,
        mask_w,
        masked_idx,
        masked_tgt,
        masked_w,
        n_masked,
        padded_m,
        total_masked_w,
        copy_gate_tgt,
        valid_mask_f,
        valid_cnt: valid_cnt.max(1.0),
        copy_slot_tgt,
        copy_slot_w,
        total_copy_pos,
        noise_t_vals,
        s_flat,
        s_mask,
        c_flat,
        ck_flat,
        ck_mask,
    }
}

#[derive(Clone)]
struct RawVocoderDoc {
    text: String,
    cond: [f32; VOCODER_COND_DIM],
    copy_spans: Vec<String>,
    /// Optional explicit concept vectors (for grounded bilingual pairs sharing identical slots).
    explicit_slots: Option<Vec<Vec<f32>>>,
    is_grounded: bool,
}

struct VocoderBlockSample {
    prefix: Vec<u16>,
    target_block: Vec<u16>,
    slots_idx: usize,
    cond: [f32; VOCODER_COND_DIM],
    copy_keys_idx: Option<usize>,
    n_copy: u8,
    is_grounded: bool,
}

/// Full-avalanche 64-bit SplitMix64 PRNG (eliminates low-bit Knuth LCG periodicity).
#[inline]
fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn deterministic_shuffle<T>(items: &mut [T], seed: u64) {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    for i in (1..items.len()).rev() {
        let r = splitmix64_next(&mut state);
        let j = (r as usize) % (i + 1);
        items.swap(i, j);
    }
}

fn clean_paragraph(raw: &str, max_chars: usize) -> Option<String> {
    let collapsed: String = raw
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if collapsed.len() < 32 {
        return None;
    }
    if collapsed.len() <= max_chars {
        return Some(collapsed);
    }
    let mut cut = max_chars;
    while cut > 0 && !collapsed.is_char_boundary(cut) {
        cut -= 1;
    }
    let sub = &collapsed[..cut];
    if let Some(dot) = sub.rfind('.') {
        if dot >= 40 {
            return Some(sub[..=dot].trim().to_string());
        }
    }
    if let Some(sp) = sub.rfind(' ') {
        if sp >= 40 {
            return Some(sub[..sp].trim().to_string());
        }
    }
    Some(sub.trim().to_string())
}

/// Loads permissive educational/dialogue prose JSONLs (`common_pile_m122`, `cosmopedia_m122`,
/// `childhood_m110`) with strict `art_idx % 10 != 0` holdout and optional 13-gram `EvalLeakIndex`
/// deduplication.
fn load_permissive_prose_docs(
    path: &Path,
    lang_id: usize,
    intent_id: usize,
    max_docs: usize,
    eval_dedup: Option<&neuroaxis_ingest::EvalLeakIndex>,
) -> Vec<RawVocoderDoc> {
    let Ok(file) = File::open(path) else {
        return Vec::new();
    };
    let reader = BufReader::new(file);
    let mut out = Vec::with_capacity(max_docs.min(4096));
    let cond = build_vocoder_cond_vec(lang_id, intent_id, 0.15, 0.20, 0.0, 0.20, 0.15, 0.0, 0.08);
    for (idx, line) in reader.lines().map_while(Result::ok).enumerate() {
        if out.len() >= max_docs {
            break;
        }
        if idx.is_multiple_of(10) {
            continue;
        }
        let Ok(val) = serde_json::from_str::<serde_json::Value>(line.trim()) else {
            continue;
        };
        let raw_text = val
            .get("text")
            .or_else(|| val.get("content"))
            .or_else(|| val.get("body"))
            .and_then(|v| v.as_str());
        let Some(raw) = raw_text else {
            continue;
        };
        if let Some(clean) = clean_paragraph(raw, 540) {
            if clean.len() < 120 {
                continue;
            }
            if let Some(dedup) = eval_dedup {
                if dedup.check_overlap(&clean, "").is_some() {
                    continue;
                }
            }
            out.push(RawVocoderDoc {
                text: clean,
                cond,
                copy_spans: Vec::new(),
                explicit_slots: None,
                is_grounded: false,
            });
        }
    }
    out
}

/// Builds grounded bilingual (`EN`/`PT`) concept-slot pairs + Affect/Intent conditioned utterances
/// and diverse zero-shot Plane-3 Pointer-Copy examples so `TextVocoder` realizes identical `16 × 512d`
/// slots fluently in both languages, responds to Affect/Intent, and copies arbitrary unseen spans.
fn build_grounded_bilingual_and_copy_docs(
    memory: &AssociativeMemory,
    dim: usize,
    max_pairs: usize,
    seed: u64,
) -> Vec<RawVocoderDoc> {
    let en = LanguageTag::en();
    let pt = LanguageTag::pt();
    let mut out = Vec::with_capacity(max_pairs);

    // 1. Paired EN/PT concept realizations sharing IDENTICAL `16 × 512d` slots.
    let mut bilingual_cids = Vec::new();
    for &cid in memory.concept_order() {
        let Some(node) = memory.concept(cid) else {
            continue;
        };
        if node.provisional || node.nameless || memory.is_quarantined(cid) {
            continue;
        }
        let Some(emb) = memory.concept_embedding(cid) else {
            continue;
        };
        if emb.len() != dim || l2_norm(emb) < 1e-4 {
            continue;
        }
        let en_lbl = memory.canonical_label(cid, &en);
        let pt_lbl = memory.canonical_label(cid, &pt);
        if en_lbl.is_some() && pt_lbl.is_some() {
            bilingual_cids.push(cid);
        }
    }
    // Prioritize the highest-connectivity everyday bilingual concepts (by semantic graph degree)
    // instead of diluting across 10k+ rare one-shot WordNet synsets.
    bilingual_cids.sort_by(|&a, &b| {
        let deg_a = memory.relations_for(a).len();
        let deg_b = memory.relations_for(b).len();
        deg_b.cmp(&deg_a).then_with(|| a.0.cmp(&b.0))
    });

    let max_bi = 2_400usize.min(bilingual_cids.len());
    for (idx, &cid) in bilingual_cids.iter().take(max_bi).enumerate() {
        let Some(en_lbl) = memory.canonical_label(cid, &en) else {
            continue;
        };
        let Some(pt_lbl) = memory.canonical_label(cid, &pt) else {
            continue;
        };
        let Some(emb) = memory.concept_embedding(cid) else {
            continue;
        };
        let clean_en = en_lbl.replace('_', " ");
        let clean_pt = pt_lbl.replace('_', " ");
        let clean_def = memory
            .concept(cid)
            .and_then(|n| n.definition.as_deref())
            .map(|d| {
                d.split(';')
                    .next()
                    .unwrap_or("")
                    .split_whitespace()
                    .take(10)
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .filter(|d| d.len() >= 8);

        let mut rel_slots: Vec<Vec<f32>> = vec![l2_normalize(emb)];
        let mut en_rel_text: Option<String> = None;
        let mut pt_rel_text: Option<String> = None;
        let mut en_rel_targets: Vec<String> = Vec::new();
        let mut pt_rel_targets: Vec<String> = Vec::new();
        let mut en_multi_clauses: Vec<String> = Vec::new();
        let mut pt_multi_clauses: Vec<String> = Vec::new();
        for (rk, tgt, _) in memory.relations_for(cid).iter().take(6) {
            let tcanon = memory.canonical_id(*tgt);
            if let Some(temb) = memory.concept_embedding(tcanon) {
                if temb.len() == dim && l2_norm(temb) > 1e-4 {
                    rel_slots.push(l2_normalize(temb));
                }
            }
            if let (Some(te), Some(tp)) = (
                memory.canonical_label(tcanon, &en),
                memory.canonical_label(tcanon, &pt),
            ) {
                let te_c = te.replace('_', " ");
                let tp_c = tp.replace('_', " ");
                let clause_pair = match rk {
                    SemanticRelationKind::Hypernym => Some((
                        format!("{clean_en} is a kind of {te_c}."),
                        format!("{clean_pt} é um tipo de {tp_c}."),
                    )),
                    SemanticRelationKind::LocatedIn => Some((
                        format!("{clean_en} is located in {te_c}."),
                        format!("{clean_pt} está localizado em {tp_c}."),
                    )),
                    SemanticRelationKind::UsedFor => Some((
                        format!("{clean_en} is used for {te_c}."),
                        format!("{clean_pt} é usado para {tp_c}."),
                    )),
                    SemanticRelationKind::HasProperty => Some((
                        format!("{clean_en} has the property {te_c}."),
                        format!("{clean_pt} tem a propriedade {tp_c}."),
                    )),
                    SemanticRelationKind::PartOf => Some((
                        format!("{clean_en} is part of {te_c}."),
                        format!("{clean_pt} faz parte de {tp_c}."),
                    )),
                    _ => None,
                };
                if let Some((ec, pc)) = clause_pair {
                    if en_rel_text.is_none() {
                        en_rel_text = Some(ec.clone());
                        pt_rel_text = Some(pc.clone());
                    }
                    if en_rel_targets.len() < 5 && !en_rel_targets.contains(&te_c) && te_c != clean_en {
                        en_rel_targets.push(te_c);
                        pt_rel_targets.push(tp_c);
                        en_multi_clauses.push(ec);
                        pt_multi_clauses.push(pc);
                    }
                }
            }
        }

        // Plane-3 target-language lexical binding tables for this concept cluster (`[COPY_0..7]`).
        let mut en_spans = vec![clean_en.clone()];
        for t in &en_rel_targets {
            if en_spans.len() < BPE_MAX_COPY_SLOTS && !en_spans.contains(t) {
                en_spans.push(t.clone());
            }
        }
        let mut pt_spans = vec![clean_pt.clone()];
        for t in &pt_rel_targets {
            if pt_spans.len() < BPE_MAX_COPY_SLOTS && !pt_spans.contains(t) {
                pt_spans.push(t.clone());
            }
        }

        // Emit 3 distinct modes per core concept (covering all 6 intents evenly across both languages),
        // routing target-language lexical surface labels via Plane-3 `[COPY_0..7]`.
        for m in 0..3usize {
            let mode = (idx * 3 + m) % 6;
            let (en_text, pt_text, en_cond, pt_cond) = match mode {
                0 => {
                    let et = if let Some(ref r) = en_rel_text {
                        if let Some(ref d) = clean_def {
                            format!("{r} Specifically, {clean_en} means {d}.")
                        } else {
                            r.clone()
                        }
                    } else if let Some(ref d) = clean_def {
                        format!("{clean_en} means {d}.")
                    } else {
                        format!("The concept {clean_en} is active in memory.")
                    };
                    let pt_t = if let Some(ref r) = pt_rel_text {
                        r.clone()
                    } else {
                        format!("O conceito {clean_pt} está ativo na memória.")
                    };
                    (
                        et,
                        pt_t,
                        build_vocoder_cond_vec(VOCODER_LANG_EN, VOCODER_INTENT_ANSWER, 0.1, 0.2, 0.0, 0.2, 0.3, 0.0, 0.1),
                        build_vocoder_cond_vec(VOCODER_LANG_PT, VOCODER_INTENT_ANSWER, 0.1, 0.2, 0.0, 0.2, 0.3, 0.0, 0.1),
                    )
                }
                1 => (
                    format!("What is the relation of {clean_en} in this context?"),
                    format!("Qual é a relação de {clean_pt} neste contexto?"),
                    build_vocoder_cond_vec(VOCODER_LANG_EN, VOCODER_INTENT_ASK_CLARIFICATION, 0.0, 0.4, 0.0, 0.1, 0.85, 0.0, 0.65),
                    build_vocoder_cond_vec(VOCODER_LANG_PT, VOCODER_INTENT_ASK_CLARIFICATION, 0.0, 0.4, 0.0, 0.1, 0.85, 0.0, 0.65),
                ),
                2 => (
                    format!("I am glad to learn clearly about {clean_en}!"),
                    format!("Fico feliz em aprender claramente sobre {clean_pt}!"),
                    build_vocoder_cond_vec(VOCODER_LANG_EN, VOCODER_INTENT_EXPRESS_JOY, 0.85, 0.65, 0.0, 0.90, 0.60, 0.0, 0.10),
                    build_vocoder_cond_vec(VOCODER_LANG_PT, VOCODER_INTENT_EXPRESS_JOY, 0.85, 0.65, 0.0, 0.90, 0.60, 0.0, 0.10),
                ),
                3 => (
                    format!("Warning: high friction and pain detected around {clean_en}."),
                    format!("Alerta: alto atrito e dor detectados em torno de {clean_pt}."),
                    build_vocoder_cond_vec(VOCODER_LANG_EN, VOCODER_INTENT_EXPRESS_PAIN, -0.85, 0.80, 0.90, 0.0, 0.10, 0.65, 0.55),
                    build_vocoder_cond_vec(VOCODER_LANG_PT, VOCODER_INTENT_EXPRESS_PAIN, -0.85, 0.80, 0.90, 0.0, 0.10, 0.65, 0.55),
                ),
                4 => (
                    en_rel_text
                        .clone()
                        .unwrap_or_else(|| format!("Observed fact: {clean_en} is grounded.")),
                    pt_rel_text
                        .clone()
                        .unwrap_or_else(|| format!("Fato observado: {clean_pt} está aterrado.")),
                    build_vocoder_cond_vec(VOCODER_LANG_EN, VOCODER_INTENT_REPORT_FACT, 0.05, 0.20, 0.0, 0.15, 0.25, 0.0, 0.05),
                    build_vocoder_cond_vec(VOCODER_LANG_PT, VOCODER_INTENT_REPORT_FACT, 0.05, 0.20, 0.0, 0.15, 0.25, 0.0, 0.05),
                ),
                _ => (
                    format!("I do not have enough grounded evidence about {clean_en} yet."),
                    format!("Ainda não tenho evidências suficientes sobre {clean_pt}."),
                    build_vocoder_cond_vec(VOCODER_LANG_EN, VOCODER_INTENT_REFUSAL, -0.10, 0.20, 0.05, 0.0, 0.50, 0.0, 0.80),
                    build_vocoder_cond_vec(VOCODER_LANG_PT, VOCODER_INTENT_REFUSAL, -0.10, 0.20, 0.05, 0.0, 0.50, 0.0, 0.80),
                ),
            };

            out.push(RawVocoderDoc {
                text: en_text,
                cond: en_cond,
                copy_spans: en_spans.clone(),
                explicit_slots: Some(rel_slots.clone()),
                is_grounded: true,
            });
            out.push(RawVocoderDoc {
                text: pt_text,
                cond: pt_cond,
                copy_spans: pt_spans.clone(),
                explicit_slots: Some(rel_slots.clone()),
                is_grounded: true,
            });
        }

        // Emit grounded multi-block (3-4 blocks, >= 96 tokens) EN/PT knowledge paragraphs for
        // the first 2,400 multi-relation concepts across 4 varied EN & 4 varied PT narrative
        // templates (SplitMix64 selection) so multi-block continuations stay fluent & grounded!
        if idx < 2_400 && en_multi_clauses.len() >= 2 {
            let mut para_rng = seed ^ ((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let tpl = (splitmix64_next(&mut para_rng) as usize) % 4;
            let def_en = clean_def
                .as_deref()
                .map(|d| format!("{clean_en} is defined as {d}."))
                .unwrap_or_else(|| format!("{clean_en} is a grounded concept with verified relations."));
            let joined_en = en_multi_clauses.join(" ");
            let joined_pt = pt_multi_clauses.join(" ");
            let en_para = match tpl {
                0 => format!(
                    "In semantic memory, {def_en} {joined_en} These verified relations connect {clean_en} across active working memory slots without relying on an external language model. When queried in new contexts, {clean_en} retains consistent links to its category, properties, and usage while keeping low epistemic dispersion across blocks."
                ),
                1 => format!(
                    "Concept overview for {clean_en}: {def_en} Looking at its structural neighborhood, {joined_en} Across multi-step reasoning, {clean_en} remains anchored to its semantic neighbors and lexical bindings so every continuation preserves factual consistency."
                ),
                2 => format!(
                    "What we know about {clean_en} starts with its core meaning: {def_en} Beyond its definition, {joined_en} In associative recall, {clean_en} links directly to these related concepts and stays coherent across longer explanations."
                ),
                _ => format!(
                    "Grounded entry for {clean_en}. {def_en} Its primary relations in memory include the following: {joined_en} Together, these facts keep {clean_en} well-situated within its conceptual cluster across multiple sentences."
                ),
            };
            let pt_para = match tpl {
                0 => format!(
                    "Na memória semântica, {clean_pt} é um conceito aterrado com relações verificadas. {joined_pt} Essas relações verificadas conectam {clean_pt} nos espaços ativos da memória de trabalho sem depender de um modelo de linguagem externo. Em novos contextos, {clean_pt} mantém vínculos consistentes com sua categoria, propriedades e uso."
                ),
                1 => format!(
                    "Resumo conceitual de {clean_pt}: trata-se de um conceito ligado à sua rede associativa. {joined_pt} Ao longo de raciocínios em vários passos, {clean_pt} permanece ancorado aos seus vizinhos semânticos e rótulos lexicais com coerência."
                ),
                2 => format!(
                    "O que sabemos sobre {clean_pt} envolve sua posição na memória associativa. {joined_pt} Na evocação contextual, {clean_pt} se conecta diretamente a esses conceitos relacionados e preserva consistência em explicações mais longas."
                ),
                _ => format!(
                    "Registro aterrado para {clean_pt}. Suas relações principais na memória incluem: {joined_pt} Em conjunto, esses fatos mantêm {clean_pt} bem situado em seu agrupamento conceitual ao longo de múltiplas frases."
                ),
            };
            let cond_en_stmt = build_vocoder_cond_vec(
                VOCODER_LANG_EN,
                VOCODER_INTENT_STATEMENT,
                0.05,
                0.15,
                0.0,
                0.10,
                0.20,
                0.0,
                0.10,
            );
            let cond_pt_stmt = build_vocoder_cond_vec(
                VOCODER_LANG_PT,
                VOCODER_INTENT_STATEMENT,
                0.05,
                0.15,
                0.0,
                0.10,
                0.20,
                0.0,
                0.10,
            );
            out.push(RawVocoderDoc {
                text: en_para,
                cond: cond_en_stmt,
                copy_spans: en_spans,
                explicit_slots: Some(rel_slots.clone()),
                is_grounded: true,
            });
            out.push(RawVocoderDoc {
                text: pt_para,
                cond: cond_pt_stmt,
                copy_spans: pt_spans,
                explicit_slots: Some(rel_slots),
                is_grounded: true,
            });
        }
    }

    // 2. Diverse synthetic Plane-3 Pointer-Copy supervision (teaching 100% zero-shot verbatim copy
    //    for arbitrary novel proper names, numbers, dates, versions, and code identifiers, with
    //    `explicit_slots: None` so `build_vocoder_slots_batch` encodes real semantic + Core v3 slots).
    let n_copy_docs = max_pairs.saturating_sub(out.len()).max(3_600);
    let mut rng = seed ^ 0xC091_5757;
    let prefixes_name = ["Ael", "Kor", "Vel", "Zor", "Tyn", "Mar", "Sol", "Dra", "Nyx", "Cal"];
    let suffixes_name = ["en", "os", "ra", "ix", "on", "is", "um", "ar", "el", "or"];
    let prefixes_id = ["sensor", "module", "node", "kernel", "buffer", "valve", "motor", "relay"];
    for i in 0..n_copy_docs {
        let r = splitmix64_next(&mut rng);
        let p1 = prefixes_name[(r as usize) % prefixes_name.len()];
        let s1 = suffixes_name[((r >> 8) as usize) % suffixes_name.len()];
        let p2 = prefixes_name[((r >> 16) as usize) % prefixes_name.len()];
        let s2 = suffixes_name[((r >> 24) as usize) % suffixes_name.len()];
        let name = format!("{p1}{s1}-{p2}{s2}");
        let num = format!("{}.{:03}", 10 + ((r >> 32) % 890), (r >> 42) % 1000);
        let date = format!(
            "20{:02}-{:02}-{:02}",
            24 + ((r >> 12) % 15),
            1 + ((r >> 20) % 12),
            1 + ((r >> 28) % 28)
        );
        let ident = format!(
            "{}_unit_v{}",
            prefixes_id[((r >> 36) as usize) % prefixes_id.len()],
            1 + ((r >> 48) % 9)
        );
        let variant = i % 6;
        let (text, lang_id) = match variant {
            0 => (
                format!("Report from {name} measured {num} on {date} for {ident}."),
                VOCODER_LANG_EN,
            ),
            1 => (
                format!("O registro de {name} mediu {num} em {date} no módulo {ident}."),
                VOCODER_LANG_PT,
            ),
            2 => (
                format!("On {date}, {name} logged value {num} from component {ident}."),
                VOCODER_LANG_EN,
            ),
            3 => (
                format!("Em {date}, {name} registrou o valor {num} no componente {ident}."),
                VOCODER_LANG_PT,
            ),
            4 => (
                format!("Verified reading {num} for {ident} by {name} on {date}."),
                VOCODER_LANG_EN,
            ),
            _ => (
                format!("Leitura verificada {num} para {ident} por {name} em {date}."),
                VOCODER_LANG_PT,
            ),
        };
        let spans = vec![name, num, date, ident];
        let cond = build_vocoder_cond_vec(
            lang_id,
            VOCODER_INTENT_REPORT_FACT,
            0.05,
            0.25,
            0.0,
            0.15,
            0.20,
            0.0,
            0.05,
        );
        out.push(RawVocoderDoc {
            text,
            cond,
            copy_spans: spans,
            explicit_slots: None,
            is_grounded: true,
        });
    }
    out
}

/// Concepts strictly withheld from `build_conversational_dialogue_docs` so `m64-bench` Probe 1
/// evaluates genuine zero-overlap conversational generalization (`AGENTS.md` Invariant #7).
pub const M64_DIALOGUE_HOLDOUT_EN: &[&str] = &[
    "river", "mountain", "bridge", "magnet", "shadow", "lantern", "compass", "glacier", "orchard",
    "harbor",
];

fn build_conversational_dialogue_docs(
    memory: &AssociativeMemory,
    dim: usize,
    max_docs: usize,
    seed: u64,
) -> Vec<RawVocoderDoc> {
    if max_docs == 0 {
        return Vec::new();
    }
    let en_tag = LanguageTag::en();
    let pt_tag = LanguageTag::pt();
    let mut out = Vec::with_capacity(max_docs);
    let mut rng = seed ^ 0xD1A1_0664;

    let mut cids = memory.concept_order().to_vec();
    cids.sort_by_key(|c| c.0);
    for cid in cids {
        if out.len() >= max_docs {
            break;
        }
        let canon = memory.canonical_id(cid);
        let (Some(en_l), Some(pt_l), Some(emb)) = (
            memory.canonical_label(canon, &en_tag),
            memory.canonical_label(canon, &pt_tag),
            memory.concept_embedding(canon),
        ) else {
            continue;
        };
        if emb.len() != dim || l2_norm(emb) <= 1e-4 {
            continue;
        }
        let clean_en = en_l.replace('_', " ");
        let clean_pt = pt_l.replace('_', " ");
        let en_lo = clean_en.to_ascii_lowercase();
        if M64_DIALOGUE_HOLDOUT_EN.contains(&en_lo.as_str()) {
            continue;
        }
        let rels = memory.relations_for(canon);
        if rels.is_empty() {
            continue;
        }
        let mut slots = vec![l2_normalize(emb)];
        let mut en_spans = vec![clean_en.clone()];
        let mut pt_spans = vec![clean_pt.clone()];
        let mut en_rel_desc: Option<String> = None;
        let mut pt_rel_desc: Option<String> = None;
        for (kind, tgt, _) in rels.iter().take(5) {
            let tcanon = memory.canonical_id(*tgt);
            if let Some(te) = memory.concept_embedding(tcanon) {
                if te.len() == dim && l2_norm(te) > 1e-4 && slots.len() < 8 {
                    slots.push(l2_normalize(te));
                }
            }
            if let (Some(ten), Some(tpt)) = (
                memory.canonical_label(tcanon, &en_tag),
                memory.canonical_label(tcanon, &pt_tag),
            ) {
                let ten_c = ten.replace('_', " ");
                let tpt_c = tpt.replace('_', " ");
                if en_spans.len() < BPE_MAX_COPY_SLOTS && !en_spans.contains(&ten_c) {
                    en_spans.push(ten_c.clone());
                }
                if pt_spans.len() < BPE_MAX_COPY_SLOTS && !pt_spans.contains(&tpt_c) {
                    pt_spans.push(tpt_c.clone());
                }
                if en_rel_desc.is_none() {
                    let (ek, pk) = match kind {
                        SemanticRelationKind::Hypernym => ("is a type of", "é um tipo de"),
                        SemanticRelationKind::PartOf => ("is part of", "faz parte de"),
                        SemanticRelationKind::LocatedIn => ("is found near", "é encontrado em"),
                        SemanticRelationKind::UsedFor => ("is used for", "é usado para"),
                        SemanticRelationKind::Causes => ("can cause", "pode causar"),
                        SemanticRelationKind::HasProperty => ("has the property", "tem a propriedade"),
                        _ => ("is linked to", "está ligado a"),
                    };
                    en_rel_desc = Some(format!("{clean_en} {ek} {ten_c}"));
                    pt_rel_desc = Some(format!("{clean_pt} {pk} {tpt_c}"));
                }
            }
        }
        let Some(erel) = en_rel_desc else {
            continue;
        };
        let Some(prel) = pt_rel_desc else {
            continue;
        };
        let def_snip = memory
            .concept(canon)
            .and_then(|n| n.definition.as_deref())
            .map(|d| d.split(';').next().unwrap_or("").trim().to_string())
            .filter(|d| d.len() >= 8 && d.len() <= 110);

        let style = (splitmix64_next(&mut rng) as usize) % 6;
        let (en_dlg, pt_dlg, intent_id) = match style {
            0 => {
                let extra = def_snip
                    .as_deref()
                    .map(|d| format!(" More concretely, it refers to {d}."))
                    .unwrap_or_default();
                (
                    format!("Sure, let me explain {clean_en} clearly: {erel}.{extra} Let me know if you want to explore its related concepts."),
                    format!("Claro, posso explicar {clean_pt} de forma direta: {prel}. Posso detalhar as relações ligadas a esse conceito se quiser."),
                    VOCODER_INTENT_ANSWER,
                )
            }
            1 => (
                format!("Based on what I have observed so far, {erel}. Does that match the context you are thinking about, or should we check another angle?"),
                format!("Com base no que observei até agora, {prel}. Isso combina com o contexto que você tem em mente ou prefere verificar outro aspecto?"),
                VOCODER_INTENT_ASK_CLARIFICATION,
            ),
            2 => (
                format!("Good question about {clean_en}. From my grounded memory, {erel}, which helps connect this topic to neighboring facts without guessing."),
                format!("Boa pergunta sobre {clean_pt}. Na minha memória aterrada, {prel}, o que ajuda a conectar esse tema aos fatos vizinhos sem inventar."),
                VOCODER_INTENT_ANSWER,
            ),
            3 => (
                format!("If we update our view on {clean_en}, the grounded link to keep in mind is that {erel}. I will revise this immediately if new evidence contradicts it."),
                format!("Se atualizarmos nossa visão sobre {clean_pt}, o vínculo aterrado mais importante é que {prel}. Posso revisar isso imediatamente se surgir nova evidência."),
                VOCODER_INTENT_REPORT_FACT,
            ),
            4 => (
                format!("I am happy to walk through {clean_en} with you! The key grounded connection is that {erel}, and it fits cleanly into the current conversation."),
                format!("Fico feliz em conversar sobre {clean_pt} com você! A conexão aterrada principal é que {prel}, e ela se encaixa bem no diálogo atual."),
                VOCODER_INTENT_EXPRESS_JOY,
            ),
            _ => (
                format!("I know that {erel}, though I do not have enough direct observations to claim more about {clean_en} beyond that verified link."),
                format!("Eu sei que {prel}, mas ainda não tenho observações diretas suficientes para afirmar mais sobre {clean_pt} além desse vínculo verificado."),
                VOCODER_INTENT_REFUSAL,
            ),
        };
        let cond_en = build_vocoder_cond_vec(
            VOCODER_LANG_EN,
            intent_id,
            0.15,
            0.25,
            0.0,
            if intent_id == VOCODER_INTENT_EXPRESS_JOY { 0.85 } else { 0.25 },
            0.40,
            0.0,
            if intent_id == VOCODER_INTENT_REFUSAL { 0.70 } else { 0.12 },
        );
        let cond_pt = build_vocoder_cond_vec(
            VOCODER_LANG_PT,
            intent_id,
            0.15,
            0.25,
            0.0,
            if intent_id == VOCODER_INTENT_EXPRESS_JOY { 0.85 } else { 0.25 },
            0.40,
            0.0,
            if intent_id == VOCODER_INTENT_REFUSAL { 0.70 } else { 0.12 },
        );
        out.push(RawVocoderDoc {
            text: en_dlg,
            cond: cond_en,
            copy_spans: en_spans,
            explicit_slots: Some(slots.clone()),
            is_grounded: true,
        });
        if out.len() < max_docs {
            out.push(RawVocoderDoc {
                text: pt_dlg,
                cond: cond_pt,
                copy_spans: pt_spans,
                explicit_slots: Some(slots),
                is_grounded: true,
            });
        }
    }
    out
}

fn load_oasst1_dialogue_docs(
    datasets_root: &Path,
    max_per_lang: usize,
    only_lang: Option<&str>,
) -> Vec<RawVocoderDoc> {
    use neuroaxis_grounding::{VOCODER_LANG_DE, VOCODER_LANG_ES};
    let oasst_dir = datasets_root.join("oasst1");
    if !oasst_dir.is_dir() || max_per_lang == 0 {
        return Vec::new();
    }
    #[derive(serde::Deserialize)]
    struct OasstRow {
        #[serde(default)]
        user_text: String,
        #[serde(default)]
        assistant_text: String,
        #[serde(default)]
        prev_turns: Vec<String>,
    }
    let mut out = Vec::new();
    for (lang, lang_id) in [
        ("en", VOCODER_LANG_EN),
        ("pt", VOCODER_LANG_PT),
        ("es", VOCODER_LANG_ES),
        ("de", VOCODER_LANG_DE),
    ] {
        if let Some(target) = only_lang {
            if !target.eq_ignore_ascii_case(lang) {
                continue;
            }
        }
        let path = oasst_dir.join(format!("{lang}.jsonl"));
        let Ok(file) = std::fs::File::open(&path) else {
            continue;
        };
        let reader = std::io::BufReader::new(file);
        let mut taken = 0usize;
        for line in reader.lines().map_while(Result::ok) {
            if taken >= max_per_lang {
                break;
            }
            let Ok(row) = serde_json::from_str::<OasstRow>(&line) else {
                continue;
            };
            let text = row.assistant_text.trim();
            if text.len() < 16 || text.len() > 220 {
                continue;
            }
            // Extract up to 2 short content terms from the user prompt for Plane-3 grounding.
            let mut copy_spans: Vec<String> = Vec::new();
            for tok in row.user_text.split(|c: char| !c.is_alphanumeric()) {
                let low = tok.to_lowercase();
                if low.len() >= 5 && text.to_lowercase().contains(&low) && !copy_spans.contains(&low) {
                    copy_spans.push(tok.to_string());
                    if copy_spans.len() >= 2 {
                        break;
                    }
                }
            }
            let intent_id = if !row.prev_turns.is_empty() {
                neuroaxis_grounding::VOCODER_INTENT_FOLLOWUP
            } else if row.user_text.contains('?') {
                VOCODER_INTENT_ANSWER
            } else {
                VOCODER_INTENT_STATEMENT
            };
            let cond = build_vocoder_cond_vec(lang_id, intent_id, 0.1, 0.25, 0.0, 0.15, 0.35, 0.0, 0.18);
            out.push(RawVocoderDoc {
                text: text.to_string(),
                cond,
                copy_spans,
                explicit_slots: None,
                is_grounded: true,
            });
            taken += 1;
        }
    }
    out
}

/// Trains `ByteBpeTokenizer` (`text_vocoder_bpe.json`) and `TextVocoder` (`text_vocoder_512d.bpk`)
/// additively on Vulkan/ROCm against 100% frozen `512d` encoders and `WorkspaceModel Core v3`.
pub fn train_text_vocoder(
    memory: &AssociativeMemory,
    datasets_root: &Path,
    ckpt_dir: &Path,
    cfg: &TextVocoderTrainConfig,
    device: &Device,
) -> Result<TextVocoderTrainReport, WorkspaceError> {
    if cfg.childhood_corpus_dir.is_some() {
        return train_text_vocoder_childhood(memory, ckpt_dir, cfg, device);
    }
    let t0 = Instant::now();
    let train_dev = device.clone().autodiff();
    let infer_dev = device.clone().without_autodiff();

    // 1. Load frozen `ContextualTextEncoder` and frozen `WorkspaceModel Core v3` (NEVER modified).
    let ctx_path = ckpt_dir.join(format!("contextual_text_{}d.bpk", cfg.dim));
    let ctx_enc = ContextualTextEncoder::new(&ContextualTextConfig::for_dim(cfg.dim), &infer_dev)
        .load_checkpoint(&ctx_path)
        .map_err(|e| WorkspaceError::Store(format!("failed loading frozen ContextualTextEncoder: {e}")))?;

    let ws_v3_path = ckpt_dir.join(format!("workspace_jepa_v3_{}d.bpk", cfg.dim));
    let ws_v2_path = ckpt_dir.join(format!("workspace_jepa_{}d.bpk", cfg.dim));
    let ws_model = if ws_v3_path.is_file() {
        WorkspaceModel::new(&WorkspaceConfig::core_v3(cfg.dim), &infer_dev)
            .load_checkpoint(&ws_v3_path)?
    } else if ws_v2_path.is_file() {
        WorkspaceModel::new(&WorkspaceConfig::compact(cfg.dim), &infer_dev)
            .load_checkpoint(&ws_v2_path)?
    } else {
        WorkspaceModel::new(&WorkspaceConfig::core_v3(cfg.dim), &infer_dev)
    };
    let ws_slots = ws_model.num_slots().min(VOCODER_MAX_SLOTS);

    // 2. Collect strictly permissive leak-free multilingual + dialogue documents (`H4`).
    let eval_dir = datasets_root.parent().map(|p| p.join("eval"));
    let eval_dedup = eval_dir
        .as_deref()
        .filter(|d| d.is_dir())
        .and_then(|d| neuroaxis_ingest::EvalLeakIndex::from_eval_dir(d).ok());

    let mut docs = Vec::new();
    for (fname, lang_id, limit) in [
        ("en.jsonl", VOCODER_LANG_EN, cfg.max_wiki_en),
        ("pt.jsonl", VOCODER_LANG_PT, cfg.max_wiki_pt),
        ("es.jsonl", neuroaxis_grounding::VOCODER_LANG_ES, cfg.max_wiki_pt),
        ("de.jsonl", neuroaxis_grounding::VOCODER_LANG_DE, cfg.max_wiki_pt),
    ] {
        let p = datasets_root.join("childhood_m110").join(fname);
        if p.is_file() {
            docs.extend(load_permissive_prose_docs(
                &p,
                lang_id,
                VOCODER_INTENT_REPORT_FACT,
                limit,
                eval_dedup.as_ref(),
            ));
        }
    }
    for rel in [
        "cosmopedia_m122/openstax.jsonl",
        "cosmopedia_m122/khanacademy.jsonl",
        "cosmopedia_m122/wikihow.jsonl",
        "cosmopedia_m122/stories.jsonl",
        "common_pile_m122/libretexts.jsonl",
        "common_pile_m122/pressbooks.jsonl",
        "common_pile_m122/oercommons.jsonl",
        "common_pile_m122/dpi.jsonl",
    ] {
        let p = datasets_root.join(rel);
        if p.is_file() {
            let loaded = load_permissive_prose_docs(
                &p,
                VOCODER_LANG_EN,
                VOCODER_INTENT_ANSWER,
                (cfg.max_stories / 4).max(1_500),
                eval_dedup.as_ref(),
            );
            println!("[H4 Data] loaded {} permissive docs from {rel}", loaded.len());
            docs.extend(loaded);
        }
    }
    let oasst_docs = load_oasst1_dialogue_docs(datasets_root, cfg.max_oasst_per_lang, None);
    println!(
        "[M99 Data] loaded {} OpenAssistant oasst1 (Apache-2.0) short dialogue turns",
        oasst_docs.len()
    );
    docs.extend(oasst_docs);
    docs.extend(build_grounded_bilingual_and_copy_docs(
        memory,
        cfg.dim,
        cfg.max_grounded_pairs,
        cfg.seed,
    ));
    let (blocked_utts, blocked_subjects) = crate::dialogue_bench::dialogue_eval_dedup_terms();
    for (lang, lang_id, cap) in [("en", VOCODER_LANG_EN, 1_500usize), ("pt", VOCODER_LANG_PT, 1_500usize)] {
        let (mr, _) = build_multirel_adapter_docs(memory, cfg.dim, lang, lang_id, cap, cfg.seed, &blocked_subjects);
        docs.extend(mr);
    }
    for (lang, lang_id, fname) in [
        ("es", neuroaxis_grounding::VOCODER_LANG_ES, "es.jsonl"),
        ("de", neuroaxis_grounding::VOCODER_LANG_DE, "de.jsonl"),
    ] {
        let sp = datasets_root.join("childhood_m110").join(fname);
        let (dd, _) = load_definitional_wiki_sentences(&sp, lang, lang_id, false, 800, &blocked_utts);
        docs.extend(dd);
    }
    docs.extend(build_conversational_dialogue_docs(
        memory,
        cfg.dim,
        cfg.max_dialogue_pairs.min(2_000),
        cfg.seed ^ 0x6400,
    ));
    if docs.len() < cfg.batch_size {
        return Err(WorkspaceError::Store(format!(
            "insufficient M57 training documents ({})",
            docs.len()
        )));
    }

    // 3. Load existing or train pure-Rust invertible byte-level BPE tokenizer (`vocab_size = 8_192`).
    let bpe_t0 = Instant::now();
    let bpe_path = ckpt_dir.join("text_vocoder_bpe.json");
    let ckpt_path = cfg
        .out_ckpt
        .clone()
        .unwrap_or_else(|| ckpt_dir.join(format!("text_vocoder_{}d.bpk", cfg.dim)));
    let warm_src = cfg
        .warm_start_ckpt
        .clone()
        .unwrap_or_else(|| ckpt_dir.join(format!("text_vocoder_{}d.bpk", cfg.dim)));
    let bpe = if cfg.warm_start && bpe_path.is_file() {
        let loaded = ByteBpeTokenizer::load_json(&bpe_path)
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
        println!(
            "[M57 BPE] reused existing vocab={} (merges={}) from {} ({:.1}s)",
            loaded.vocab_size(),
            loaded.num_merges(),
            bpe_path.display(),
            bpe_t0.elapsed().as_secs_f64()
        );
        loaded
    } else {
        let bpe_texts: Vec<String> = docs.iter().map(|d| d.text.clone()).collect();
        let trained = ByteBpeTokenizer::train_from_texts(&bpe_texts, cfg.vocab_size);
        trained
            .save_json(&bpe_path)
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
        println!(
            "[M57 BPE] trained vocab={} (merges={}) -> {} ({:.1}s)",
            trained.vocab_size(),
            trained.num_merges(),
            bpe_path.display(),
            bpe_t0.elapsed().as_secs_f64()
        );
        trained
    };

    // 4. Pre-encode unified lossless `16 × 512d` slots (direct semantic anchors + frozen Core v3)
    //    & Plane-3 copy keys via FROZEN encoders — identical to inference!
    let enc_t0 = Instant::now();
    let word_lookup = build_word_embedding_lookup(memory);
    let lookup_fn = |w: &str| word_lookup.get(w).map(Vec::as_slice);

    let slot_inputs: Vec<(&str, Option<&[Vec<f32>]>)> = docs
        .iter()
        .map(|d| (d.text.as_str(), d.explicit_slots.as_deref()))
        .collect();
    let raw_slot_vecs = build_vocoder_slots_batch(
        &slot_inputs,
        &ctx_enc,
        lookup_fn,
        &ws_model,
        cfg.dim,
        &infer_dev,
    )?;
    let slot_bank: Vec<QuantizedSlots> = raw_slot_vecs
        .iter()
        .map(|row| QuantizedSlots::from_vecs(row, VOCODER_MAX_SLOTS, cfg.dim))
        .collect();
    drop(raw_slot_vecs);
    let _ = ws_slots;

    // Encode Plane-3 copy span keys (quantized) for docs that have verbatim spans.
    let mut copy_bank: Vec<QuantizedSlots> = Vec::new();
    let mut doc_copy_idx: Vec<Option<usize>> = vec![None; docs.len()];
    let mut span_texts: Vec<String> = Vec::new();
    let mut span_owners: Vec<(usize, usize)> = Vec::new(); // (doc_idx, n_spans)
    for (di, d) in docs.iter().enumerate() {
        if !d.copy_spans.is_empty() {
            span_owners.push((di, d.copy_spans.len().min(BPE_MAX_COPY_SLOTS)));
            for sp in d.copy_spans.iter().take(BPE_MAX_COPY_SLOTS) {
                span_texts.push(sp.clone());
            }
        }
    }
    if !span_texts.is_empty() {
        let span_vecs = ctx_enc
            .encode_sentences_with_lookup(&span_texts, lookup_fn, &infer_dev)
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
        let mut cursor = 0usize;
        for (di, cnt) in span_owners {
            let slice: Vec<Vec<f32>> = span_vecs[cursor..cursor + cnt]
                .iter()
                .map(|v| l2_normalize(v))
                .collect();
            cursor += cnt;
            doc_copy_idx[di] = Some(copy_bank.len());
            copy_bank.push(QuantizedSlots::from_vecs(&slice, VOCODER_MAX_COPY_SLOTS, cfg.dim));
        }
    }

    // 5. Slice documents into strict 95% train / 5% held-out validation `BD3-LM` buckets.
    let mut voc_cfg = cfg.profile.config_for_dim(cfg.dim);
    voc_cfg.vocab_size = bpe.vocab_size();
    let blk = cfg.block_size.clamp(4, VOCODER_BLOCK_SIZE);
    voc_cfg.block_size = blk;
    let n_buckets = (voc_cfg.max_seq_len / blk).clamp(4, 12);
    let train_max_seq_len = n_buckets * blk;
    let mut buckets: Vec<Vec<VocoderBlockSample>> = (0..n_buckets).map(|_| Vec::new()).collect();
    let mut val_buckets: Vec<Vec<VocoderBlockSample>> =
        (0..n_buckets).map(|_| Vec::new()).collect();
    let mut copy_annotated_blocks = 0usize;
    for (di, doc) in docs.iter().enumerate() {
        let is_val = (di % 20) == 0;
        let mut ids = bpe.encode_with_copy_spans(&doc.text, &doc.copy_spans);
        ids.push(BPE_EOS_ID);
        ids.truncate(train_max_seq_len);
        let n_blocks = ids.len().div_ceil(blk).min(n_buckets);
        let target_buckets = if is_val { &mut val_buckets } else { &mut buckets };
        for (bi, bucket) in target_buckets.iter_mut().enumerate().take(n_blocks) {
            let pref_len = bi * blk;
            let prefix = ids[..pref_len].to_vec();
            let mut target_block = vec![BPE_PAD_ID; blk];
            let end = (pref_len + blk).min(ids.len());
            let mut has_copy = false;
            for (k, &tok) in ids[pref_len..end].iter().enumerate() {
                target_block[k] = tok;
                if tok >= BPE_COPY_BASE_ID
                    && tok < BPE_COPY_BASE_ID + (BPE_MAX_COPY_SLOTS as u16)
                {
                    has_copy = true;
                }
            }
            if has_copy && !is_val {
                copy_annotated_blocks += 1;
            }
            bucket.push(VocoderBlockSample {
                prefix,
                target_block,
                slots_idx: di,
                cond: doc.cond,
                copy_keys_idx: doc_copy_idx[di],
                n_copy: doc.copy_spans.len().min(BPE_MAX_COPY_SLOTS) as u8,
                is_grounded: doc.is_grounded,
            });
        }
    }
    for (bi, vbkt) in val_buckets.iter_mut().enumerate() {
        deterministic_shuffle(vbkt, cfg.seed ^ (0x5A1E + bi as u64));
    }
    let total_blocks: usize = buckets.iter().map(Vec::len).sum();
    let total_val_blocks: usize = val_buckets.iter().map(Vec::len).sum();
    let bkt_summary: Vec<String> = buckets
        .iter()
        .enumerate()
        .map(|(i, b)| format!("b{i}={}", b.len()))
        .collect();
    println!(
        "[M64 Data] pre-encoded {} docs -> train={} [{}] | val={} (copy_blocks={}) ({:.1}s)",
        docs.len(),
        total_blocks,
        bkt_summary.join(", "),
        total_val_blocks,
        copy_annotated_blocks,
        enc_t0.elapsed().as_secs_f64()
    );

    // 6. Initialize (or warm-start) `TextVocoder` and train with Rao-Blackwellized `BD3-LM` + masked-PAD.
    voc_cfg.training_mode = Some("m57_autoencoder".to_string());
    let mut vocoder = TextVocoder::new(&voc_cfg, &train_dev);
    if cfg.warm_start && warm_src.is_file() {
        match vocoder.clone().load_checkpoint(&warm_src) {
            Ok(loaded) => {
                vocoder = loaded;
                println!("[M64 Model] warm-started from {}", warm_src.display());
            }
            Err(e) => {
                println!("[M64 Model] warm-start skipped ({e}); training from fresh init");
            }
        }
    }
    let param_count = vocoder.param_count();
    println!(
        "[M64 Model] TextVocoder profile={} params={} ({:.2} MiB FP32) d={} L={} ff={} V={} seq={} | epochs={} bs={} lr={:.1e} optim={}",
        cfg.profile.as_str(),
        param_count,
        (param_count as f64) * 4.0 / (1024.0 * 1024.0),
        voc_cfg.d_model,
        voc_cfg.n_layers,
        voc_cfg.d_ff,
        voc_cfg.vocab_size,
        voc_cfg.max_seq_len,
        cfg.epochs,
        cfg.batch_size,
        cfg.lr,
        cfg.optimizer.as_str()
    );

    let mut opt = cfg
        .optimizer
        .init_optimizer(1.0e-2, Some(GradientClippingConfig::Norm(1.0)));

    let bs = cfg.batch_size.max(8);
    let steps_per_epoch: usize = buckets.iter().map(|b| b.len() / bs).sum();
    if steps_per_epoch == 0 {
        return Err(WorkspaceError::Store(
            "no full batches available for M57 TextVocoder training".to_string(),
        ));
    }
    let total_steps = (cfg.epochs * steps_per_epoch).max(1);
    let warmup_steps = ((total_steps * 5) / 100).max(1);
    let mut global_step = 0usize;
    let mut rng = cfg.seed ^ 0xD1FF_0057;
    let mut final_loss = 0.0f32;
    let mut final_mdlm_loss = 0.0f32;
    let mut final_copy_loss = 0.0f32;
    let mut best_val_score = f32::INFINITY;
    let mut best_val_mdlm_loss = f32::INFINITY;
    let v_size = voc_cfg.vocab_size;
    let blk = voc_cfg.block_size;
    let bucket_masks: Vec<VocoderBucketMasks> = (0..n_buckets)
        .map(|bi| VocoderBucketMasks::new(bi * blk + blk, bi * blk, &train_dev))
        .collect();

    for ep in 0..cfg.epochs {
        let ep_t0 = Instant::now();
        for (bi, bkt) in buckets.iter_mut().enumerate() {
            deterministic_shuffle(bkt, cfg.seed.wrapping_add((ep as u64) * 9973 + bi as u64));
        }

        // Build interleaved schedule of `(bucket_idx, batch_offset)` across all 4 prefix lengths.
        let mut schedule: Vec<(usize, usize)> = Vec::with_capacity(steps_per_epoch);
        for (bi, bkt) in buckets.iter().enumerate() {
            let nb = bkt.len() / bs;
            for k in 0..nb {
                schedule.push((bi, k * bs));
            }
        }
        deterministic_shuffle(&mut schedule, cfg.seed.wrapping_add((ep as u64) * 4099));

        let mut loss_sum = 0.0f32;
        let mut mdlm_sum = 0.0f32;
        let mut copy_sum = 0.0f32;
        let mut step_cnt = 0usize;

        let buckets_ref = &buckets;
        let slot_bank_ref = &slot_bank;
        let copy_bank_ref = &copy_bank;
        let schedule_ref = &schedule;
        let dim = cfg.dim;
        let mut ep_err: Option<WorkspaceError> = None;
        let (next_vocoder, next_rng) = std::thread::scope(|s| {
            let mut vocoder = vocoder;
            let mut loss_acc = Tensor::<1>::zeros([1], &train_dev).cast(FloatDType::F32);
            let mut mdlm_acc = Tensor::<1>::zeros([1], &train_dev).cast(FloatDType::F32);
            let mut copy_acc = Tensor::<1>::zeros([1], &train_dev).cast(FloatDType::F32);
            let mut acc_steps = 0usize;
            let (tx, rx) = std::sync::mpsc::sync_channel::<PreparedVocoderBatch>(4);
            let producer = s.spawn(move || {
                let mut worker_rng = rng;
                let mut valid_positions = Vec::with_capacity(blk);
                for &(bi, off) in schedule_ref {
                    let batch = prepare_vocoder_batch(
                        bi,
                        &buckets_ref[bi][off..off + bs],
                        slot_bank_ref,
                        copy_bank_ref,
                        blk,
                        dim,
                        0.0,
                        &mut worker_rng,
                        &mut valid_positions,
                    );
                    if tx.send(batch).is_err() {
                        break;
                    }
                }
                worker_rng
            });

            while let Ok(batch) = rx.recv() {
                global_step += 1;
                let lr = if global_step <= warmup_steps {
                    cfg.lr * (global_step as f64 / warmup_steps as f64)
                } else {
                    let prog = (global_step - warmup_steps) as f64
                        / (total_steps.saturating_sub(warmup_steps).max(1)) as f64;
                    let min_lr = cfg.lr * 0.05;
                    min_lr + 0.5 * (cfg.lr - min_lr) * (1.0 + (std::f64::consts::PI * prog).cos())
                };

                let seq_t = Tensor::<2, Int>::from_data(
                    TensorData::new(batch.seq_i32, [bs, batch.total_len]),
                    &train_dev,
                );
                let slots_t = Tensor::<3>::from_data(
                    TensorData::new(batch.s_flat, [bs, VOCODER_MAX_SLOTS, dim]),
                    &train_dev,
                );
                let smask_t = Tensor::<2>::from_data(
                    TensorData::new(batch.s_mask, [bs, VOCODER_MAX_SLOTS]),
                    &train_dev,
                );
                let cond_t = Tensor::<2>::from_data(
                    TensorData::new(batch.c_flat, [bs, VOCODER_COND_DIM]),
                    &train_dev,
                );
                let ck_t = Tensor::<3>::from_data(
                    TensorData::new(batch.ck_flat, [bs, VOCODER_MAX_COPY_SLOTS, dim]),
                    &train_dev,
                );
                let cmask_t = Tensor::<2>::from_data(
                    TensorData::new(batch.ck_mask, [bs, VOCODER_MAX_COPY_SLOTS]),
                    &train_dev,
                );

                let (h_blk, cg_logits, cs_logits) = vocoder.forward_block_backbone_cached(
                    seq_t,
                    &bucket_masks[batch.bi],
                    slots_t,
                    smask_t,
                    cond_t,
                    ck_t,
                    cmask_t,
                    &batch.noise_t_vals,
                );

                let n_tok = bs * blk;
                let l_mdlm = if batch.n_masked > 0 {
                    let d_model = voc_cfg.d_model;
                    let idx_t = Tensor::<1, Int>::from_data(
                        TensorData::new(batch.masked_idx, [batch.padded_m]),
                        &train_dev,
                    );
                    let h_sel = h_blk.reshape([n_tok, d_model]).select(0, idx_t);
                    let v_sel = vocoder.forward_lm_head_2d(h_sel).cast(FloatDType::F32);
                    let tgt_t = Tensor::<2, Int>::from_data(
                        TensorData::new(batch.masked_tgt, [batch.padded_m, 1]),
                        &train_dev,
                    );
                    let nll = sparse_cross_entropy_nll(v_sel, tgt_t);
                    let mw_t = Tensor::<1>::from_data(
                        TensorData::new(batch.masked_w, [batch.padded_m]),
                        &train_dev,
                    )
                    .cast(FloatDType::F32);
                    (nll * mw_t).sum().div_scalar(batch.total_masked_w.max(1.0))
                } else {
                    let v_flat = vocoder
                        .forward_lm_head(h_blk)
                        .reshape([n_tok, v_size])
                        .cast(FloatDType::F32);
                    let tgt_t = Tensor::<2, Int>::from_data(
                        TensorData::new(batch.tgt_i32, [n_tok, 1]),
                        &train_dev,
                    );
                    let nll = sparse_cross_entropy_nll(v_flat, tgt_t);
                    let mw_t = Tensor::<1>::from_data(
                        TensorData::new(batch.mask_w, [n_tok]),
                        &train_dev,
                    )
                    .cast(FloatDType::F32);
                    (nll * mw_t).sum().div_scalar(batch.total_masked_w.max(1.0))
                };

                let cg_flat = cg_logits.reshape([n_tok]).cast(FloatDType::F32);
                let cg_tgt_t = Tensor::<1>::from_data(
                    TensorData::new(batch.copy_gate_tgt, [n_tok]),
                    &train_dev,
                )
                .cast(FloatDType::F32);
                let bce = activation::relu(cg_flat.clone())
                    - cg_flat.clone() * cg_tgt_t
                    + (cg_flat.abs().neg().exp() + 1.0).log();
                let vm_t = Tensor::<1>::from_data(
                    TensorData::new(batch.valid_mask_f, [n_tok]),
                    &train_dev,
                )
                .cast(FloatDType::F32);
                let l_copy_gate = (bce * vm_t).sum().div_scalar(batch.valid_cnt);

                let l_copy = if batch.total_copy_pos > 0.5 {
                    let cs_flat = cs_logits
                        .reshape([n_tok, VOCODER_MAX_COPY_SLOTS])
                        .cast(FloatDType::F32);
                    let cs_lp = activation::log_softmax(cs_flat, 1);
                    let cs_tgt_t = Tensor::<2, Int>::from_data(
                        TensorData::new(batch.copy_slot_tgt, [n_tok, 1]),
                        &train_dev,
                    );
                    let cs_nll = -cs_lp.gather(1, cs_tgt_t).reshape([n_tok]);
                    let csw_t = Tensor::<1>::from_data(
                        TensorData::new(batch.copy_slot_w, [n_tok]),
                        &train_dev,
                    )
                    .cast(FloatDType::F32);
                    let l_copy_slot = (cs_nll * csw_t).sum().div_scalar(batch.total_copy_pos);
                    l_copy_gate.mul_scalar(0.35) + l_copy_slot.mul_scalar(0.50)
                } else {
                    l_copy_gate.mul_scalar(0.35)
                };

                let total_loss = l_mdlm.clone() + l_copy.clone();
                loss_acc = loss_acc + total_loss.clone().detach();
                mdlm_acc = mdlm_acc + l_mdlm.detach();
                copy_acc = copy_acc + l_copy.detach();
                acc_steps += 1;
                step_cnt += 1;

                let mut grads = total_loss.backward();
                let gp = GradientsParams::from_module(&mut grads, &vocoder);
                vocoder = opt.step(lr, vocoder, gp);

                if acc_steps >= 64 {
                    let packed = Tensor::cat(vec![loss_acc, mdlm_acc, copy_acc], 0)
                        .into_data()
                        .convert::<f32>()
                        .try_to_vec::<f32>()
                        .unwrap_or_default();
                    let l_chunk = packed.first().copied().unwrap_or(f32::NAN);
                    if !l_chunk.is_finite() {
                        ep_err = Some(WorkspaceError::Store(format!(
                            "non-finite loss ({l_chunk}) in M57 TextVocoder epoch {} step {}",
                            ep + 1,
                            step_cnt
                        )));
                        drop(rx);
                        return (vocoder, producer.join().unwrap_or(rng));
                    }
                    loss_sum += l_chunk;
                    mdlm_sum += packed.get(1).copied().unwrap_or(0.0);
                    copy_sum += packed.get(2).copied().unwrap_or(0.0);
                    loss_acc = Tensor::<1>::zeros([1], &train_dev).cast(FloatDType::F32);
                    mdlm_acc = Tensor::<1>::zeros([1], &train_dev).cast(FloatDType::F32);
                    copy_acc = Tensor::<1>::zeros([1], &train_dev).cast(FloatDType::F32);
                    acc_steps = 0;
                }
            }
            if acc_steps > 0 && ep_err.is_none() {
                let packed = Tensor::cat(vec![loss_acc, mdlm_acc, copy_acc], 0)
                    .into_data()
                    .convert::<f32>()
                    .try_to_vec::<f32>()
                    .unwrap_or_default();
                let l_chunk = packed.first().copied().unwrap_or(f32::NAN);
                if !l_chunk.is_finite() {
                    ep_err = Some(WorkspaceError::Store(format!(
                        "non-finite loss ({l_chunk}) in M57 TextVocoder epoch {} step {}",
                        ep + 1,
                        step_cnt
                    )));
                } else {
                    loss_sum += l_chunk;
                    mdlm_sum += packed.get(1).copied().unwrap_or(0.0);
                    copy_sum += packed.get(2).copied().unwrap_or(0.0);
                }
            }
            (vocoder, producer.join().unwrap_or(rng))
        });
        vocoder = next_vocoder;
        rng = next_rng;
        if let Some(err) = ep_err {
            return Err(err);
        }

        let denom = step_cnt.max(1) as f32;
        final_loss = loss_sum / denom;
        final_mdlm_loss = mdlm_sum / denom;
        final_copy_loss = copy_sum / denom;

        // Strict held-out 5% validation pass split into grounded (`val_gnd`) vs open-domain prose (`val_prose`).
        let eval_voc = vocoder.valid();
        let eval_bucket_masks: Vec<VocoderBucketMasks> = (0..n_buckets)
            .map(|bi| VocoderBucketMasks::new(bi * blk + blk, bi * blk, &infer_dev))
            .collect();
        let mut gnd_loss_sum = 0.0f32;
        let mut gnd_w_sum = 0.0f32;
        let mut prose_loss_sum = 0.0f32;
        let mut prose_w_sum = 0.0f32;
        let mut val_copy_sum = 0.0f32;
        let mut val_batches = 0usize;
        let mut vrng = cfg.seed ^ 0x5A1E_5757;
        for (vbi, vbkt) in val_buckets.iter().enumerate() {
            let v_nb = (vbkt.len() / bs).min(16);
            for k in 0..v_nb {
                if val_batches >= 64 {
                    break;
                }
                let vslice = &vbkt[k * bs..(k + 1) * bs];
                let vpref_len = vbi * blk;
                let vtotal_len = vpref_len + blk;
                let mut vseq_i32 = Vec::with_capacity(bs * vtotal_len);
                let mut vtgt_i32 = Vec::with_capacity(bs * blk);
                let mut vmask_w = vec![0.0f32; bs * blk];
                let mut vgnd_w = vec![0.0f32; bs * blk];
                let mut vprose_w = vec![0.0f32; bs * blk];
                let mut vcg_tgt = vec![0.0f32; bs * blk];
                let mut vnoise_t = Vec::with_capacity(bs);
                let mut vs_flat = Vec::with_capacity(bs * VOCODER_MAX_SLOTS * cfg.dim);
                let mut vs_mask = Vec::with_capacity(bs * VOCODER_MAX_SLOTS);
                let mut vc_flat = Vec::with_capacity(bs * VOCODER_COND_DIM);
                let mut vck_flat = Vec::with_capacity(bs * VOCODER_MAX_COPY_SLOTS * cfg.dim);
                let mut vck_mask = Vec::with_capacity(bs * VOCODER_MAX_COPY_SLOTS);
                let mut vtot_w = 0.0f32;
                let mut batch_gnd_w = 0.0f32;
                let mut batch_prose_w = 0.0f32;

                for (row, samp) in vslice.iter().enumerate() {
                    let rv_t = splitmix64_next(&mut vrng);
                    let u = ((rv_t >> 33) as f32) / (u32::MAX as f32);
                    let t = 0.15 + 0.85 * u;
                    vnoise_t.push(t);
                    for &pid in &samp.prefix {
                        vseq_i32.push(pid as i32);
                    }
                    for (pos, &tok) in samp.target_block.iter().enumerate() {
                        vtgt_i32.push(tok as i32);
                        let rv_p = splitmix64_next(&mut vrng);
                        let p_draw = ((rv_p >> 33) as f32) / (u32::MAX as f32);
                        let is_m = p_draw < t;
                        if is_m {
                            vseq_i32.push(BPE_MASK_ID as i32);
                            if tok != BPE_PAD_ID {
                                vmask_w[row * blk + pos] = 1.0;
                                vtot_w += 1.0;
                                if samp.is_grounded {
                                    vgnd_w[row * blk + pos] = 1.0;
                                    batch_gnd_w += 1.0;
                                } else {
                                    vprose_w[row * blk + pos] = 1.0;
                                    batch_prose_w += 1.0;
                                }
                                if tok >= BPE_COPY_BASE_ID
                                    && tok < BPE_COPY_BASE_ID + (BPE_MAX_COPY_SLOTS as u16)
                                {
                                    vcg_tgt[row * blk + pos] = 1.0;
                                }
                            }
                        } else {
                            vseq_i32.push(tok as i32);
                        }
                    }
                    slot_bank[samp.slots_idx].dequantize_into(
                        VOCODER_MAX_SLOTS,
                        cfg.dim,
                        &mut vs_flat,
                        &mut vs_mask,
                    );
                    vc_flat.extend_from_slice(&samp.cond);
                    if let Some(cidx) = samp.copy_keys_idx {
                        copy_bank[cidx].dequantize_into(
                            VOCODER_MAX_COPY_SLOTS,
                            cfg.dim,
                            &mut vck_flat,
                            &mut vck_mask,
                        );
                    } else {
                        vck_flat.extend(std::iter::repeat_n(0.0f32, VOCODER_MAX_COPY_SLOTS * cfg.dim));
                        vck_mask.extend(std::iter::repeat_n(0.0f32, VOCODER_MAX_COPY_SLOTS));
                    }
                }
                if vtot_w < 1.0 {
                    continue;
                }
                let seq_t = Tensor::<2, Int>::from_data(
                    TensorData::new(vseq_i32, [bs, vtotal_len]),
                    &infer_dev,
                );
                let slots_t = Tensor::<3>::from_data(
                    TensorData::new(vs_flat, [bs, VOCODER_MAX_SLOTS, cfg.dim]),
                    &infer_dev,
                );
                let smask_t = Tensor::<2>::from_data(
                    TensorData::new(vs_mask, [bs, VOCODER_MAX_SLOTS]),
                    &infer_dev,
                );
                let cond_t = Tensor::<2>::from_data(
                    TensorData::new(vc_flat, [bs, VOCODER_COND_DIM]),
                    &infer_dev,
                );
                let ck_t = Tensor::<3>::from_data(
                    TensorData::new(vck_flat, [bs, VOCODER_MAX_COPY_SLOTS, cfg.dim]),
                    &infer_dev,
                );
                let cmask_t = Tensor::<2>::from_data(
                    TensorData::new(vck_mask, [bs, VOCODER_MAX_COPY_SLOTS]),
                    &infer_dev,
                );
                let (h_blk, cg_logits, _) = eval_voc.forward_block_backbone_cached(
                    seq_t,
                    &eval_bucket_masks[vbi],
                    slots_t,
                    smask_t,
                    cond_t,
                    ck_t,
                    cmask_t,
                    &vnoise_t,
                );
                let n_tok = bs * blk;
                let mut vmasked_idx: Vec<i32> = Vec::with_capacity(n_tok);
                let mut vmasked_tgt: Vec<i32> = Vec::with_capacity(n_tok);
                let mut vmasked_gnd_w: Vec<f32> = Vec::with_capacity(n_tok);
                let mut vmasked_prose_w: Vec<f32> = Vec::with_capacity(n_tok);
                for (idx, &w) in vmask_w.iter().enumerate() {
                    if w > 0.0 {
                        vmasked_idx.push(idx as i32);
                        vmasked_tgt.push(vtgt_i32[idx]);
                        vmasked_gnd_w.push(vgnd_w[idx]);
                        vmasked_prose_w.push(vprose_w[idx]);
                    }
                }
                let vn_masked = vmasked_idx.len();
                let d_model = voc_cfg.d_model;
                let idx_t = Tensor::<1, Int>::from_data(
                    TensorData::new(vmasked_idx, [vn_masked]),
                    &infer_dev,
                );
                let h_sel = h_blk.reshape([n_tok, d_model]).select(0, idx_t);
                let v_sel = eval_voc.forward_lm_head_2d(h_sel).cast(FloatDType::F32);
                let tgt_t = Tensor::<2, Int>::from_data(
                    TensorData::new(vmasked_tgt, [vn_masked, 1]),
                    &infer_dev,
                );
                let nll = sparse_cross_entropy_nll(v_sel, tgt_t);
                if batch_gnd_w > 0.5 {
                    let gw_t = Tensor::<1>::from_data(
                        TensorData::new(vmasked_gnd_w, [vn_masked]),
                        &infer_dev,
                    )
                    .cast(FloatDType::F32);
                    let gl = (nll.clone() * gw_t)
                        .sum()
                        .into_data()
                        .convert::<f32>()
                        .try_to_vec::<f32>()
                        .ok()
                        .and_then(|v| v.first().copied())
                        .unwrap_or(0.0);
                    gnd_loss_sum += gl;
                    gnd_w_sum += batch_gnd_w;
                }
                if batch_prose_w > 0.5 {
                    let pw_t = Tensor::<1>::from_data(
                        TensorData::new(vmasked_prose_w, [vn_masked]),
                        &infer_dev,
                    )
                    .cast(FloatDType::F32);
                    let pl = (nll * pw_t)
                        .sum()
                        .into_data()
                        .convert::<f32>()
                        .try_to_vec::<f32>()
                        .ok()
                        .and_then(|v| v.first().copied())
                        .unwrap_or(0.0);
                    prose_loss_sum += pl;
                    prose_w_sum += batch_prose_w;
                }
                let mw_t = Tensor::<1>::from_data(TensorData::new(vmask_w, [n_tok]), &infer_dev)
                    .cast(FloatDType::F32);
                let cg_flat = cg_logits.reshape([n_tok]).cast(FloatDType::F32);
                let cg_tgt_t = Tensor::<1>::from_data(TensorData::new(vcg_tgt, [n_tok]), &infer_dev)
                    .cast(FloatDType::F32);
                let bce = activation::relu(cg_flat.clone())
                    - cg_flat.clone() * cg_tgt_t
                    + (cg_flat.abs().neg().exp() + 1.0).log();
                let vc_loss = (bce * mw_t)
                    .sum()
                    .div_scalar(vtot_w)
                    .into_data()
                    .convert::<f32>()
                    .try_to_vec::<f32>()
                    .ok()
                    .and_then(|v| v.first().copied())
                    .unwrap_or(0.0);
                val_copy_sum += vc_loss;
                val_batches += 1;
            }
        }
        let val_gnd = if gnd_w_sum > 0.5 {
            gnd_loss_sum / gnd_w_sum
        } else {
            final_mdlm_loss
        };
        let val_prose = if prose_w_sum > 0.5 {
            prose_loss_sum / prose_w_sum
        } else {
            final_mdlm_loss
        };
        let val_copy = if val_batches > 0 {
            val_copy_sum / (val_batches as f32)
        } else {
            final_copy_loss
        };
        let val_score = 0.6 * val_gnd + 0.4 * val_prose;
        let mut saved_mark = "";
        if val_score < best_val_score {
            best_val_score = val_score;
            best_val_mdlm_loss = val_gnd;
            eval_voc
                .to_device(&infer_dev)
                .save_checkpoint(&ckpt_path)
                .map_err(|e| WorkspaceError::Store(e.to_string()))?;
            voc_cfg
                .save_meta_for_ckpt(&ckpt_path)
                .map_err(|e| WorkspaceError::Store(e.to_string()))?;
            saved_mark = " *best*";
        }
        println!(
            "  [M57 ep {}/{}] steps={} train={:.4} (mdlm={:.4}, copy={:.4}) | val_gnd={:.4} (ppl={:.2}) | val_prose={:.4} (ppl={:.2}) | vcopy={:.4}{saved_mark} ({:.1}s)",
            ep + 1,
            cfg.epochs,
            step_cnt,
            final_loss,
            final_mdlm_loss,
            final_copy_loss,
            val_gnd,
            val_gnd.min(12.0).exp(),
            val_prose,
            val_prose.min(12.0).exp(),
            val_copy,
            ep_t0.elapsed().as_secs_f64()
        );
    }

    if !best_val_mdlm_loss.is_finite() {
        best_val_mdlm_loss = final_mdlm_loss;
        vocoder
            .valid()
            .to_device(&infer_dev)
            .save_checkpoint(&ckpt_path)
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
        voc_cfg
            .save_meta_for_ckpt(&ckpt_path)
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
    }
    let best_val_ppl = best_val_mdlm_loss.min(12.0).exp();
    println!(
        "[M57] saved best {} (best_val_mdlm={:.4}, ppl={:.2}) ({:.1}s total)",
        ckpt_path.display(),
        best_val_mdlm_loss,
        best_val_ppl,
        t0.elapsed().as_secs_f64()
    );

    Ok(TextVocoderTrainReport {
        vocab_size: bpe.vocab_size(),
        bpe_merges: bpe.num_merges(),
        param_count,
        total_blocks,
        copy_annotated_blocks,
        final_loss,
        final_mdlm_loss,
        final_copy_loss,
        best_val_mdlm_loss,
        best_val_ppl,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

// ---------------------------------------------------------------------------
// M99: Per-Language Tiny Residual Adapter Trainer (frozen core TextVocoder)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct VocoderAdapterTrainConfig {
    pub dim: usize,
    pub epochs: usize,
    pub batch_size: usize,
    pub lr: f64,
    pub langs: Vec<String>,
    pub max_oasst_per_lang: usize,
    pub max_massive_per_lang: usize,
    pub max_multi_rel_per_lang: usize,
    pub max_wiki_per_lang: usize,
    pub out_dir: Option<PathBuf>,
    pub seed: u64,
}

impl Default for VocoderAdapterTrainConfig {
    fn default() -> Self {
        Self {
            dim: DEFAULT_CONCEPT_DIM,
            epochs: 8,
            batch_size: 32,
            lr: 1.5e-4,
            langs: vec!["en".into(), "pt".into(), "es".into(), "de".into()],
            max_oasst_per_lang: 1_500,
            max_massive_per_lang: 1_500,
            max_multi_rel_per_lang: 1_500,
            max_wiki_per_lang: 1_000,
            out_dir: None,
            seed: 104,
        }
    }
}

#[derive(Debug, Clone)]
pub struct VocoderAdapterTrainReport {
    pub per_lang: Vec<(String, usize, f32, f32, f64)>, // (lang, params, final_loss, best_val_loss, secs)
    pub bank_entries: usize,
}

fn norm_utt_for_dedup(s: &str) -> String {
    s.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

fn is_eval_blocked_text(text: &str, blocked_utts: &HashSet<String>) -> bool {
    let n = norm_utt_for_dedup(text);
    !n.is_empty() && blocked_utts.contains(&n)
}

fn is_eval_blocked_subject(label: &str, blocked_subjects: &HashSet<String>) -> bool {
    let n = norm_utt_for_dedup(label).replace(' ', "");
    !n.is_empty() && blocked_subjects.contains(&n)
}

fn is_wiki_bio_or_stub_header(sent: &str) -> bool {
    let low = sent.to_lowercase();
    sent.contains("(*")
        || sent.contains("(;")
        || sent.contains("* ")
        || sent.contains("†")
        || sent.contains("[[")
        || sent.contains("==")
        || low.contains(" born ")
        || low.contains("(born ")
        || low.contains(" geboren")
        || low.contains(" nascid")
        || low.contains(" nacido")
        || low.contains(" nacida")
        || low.contains("isbn ")
        || low.contains("http")
}

/// Loads clean, complete short declarative sentences (`24..=96` chars, `4..=14` words) from a
/// local Wikipedia JSONL shard, dropping bio/stub headers and eval-suite overlaps.
fn load_short_wiki_sentences(
    path: &Path,
    lang_id: usize,
    skip_mod10_zero: bool,
    max_docs: usize,
    blocked_utts: &HashSet<String>,
) -> (Vec<RawVocoderDoc>, usize) {
    if max_docs == 0 {
        return (Vec::new(), 0);
    }
    let Ok(file) = File::open(path) else {
        return (Vec::new(), 0);
    };
    let reader = BufReader::new(file);
    let mut out = Vec::with_capacity(max_docs);
    let mut seen = HashSet::new();
    let mut dedup_dropped = 0usize;
    let cond = build_vocoder_cond_vec(
        lang_id,
        VOCODER_INTENT_STATEMENT,
        0.05,
        0.15,
        0.0,
        0.10,
        0.20,
        0.0,
        0.10,
    );
    for (idx, line) in reader.lines().enumerate() {
        if out.len() >= max_docs {
            break;
        }
        if skip_mod10_zero && idx % 10 == 0 {
            continue;
        }
        let Ok(raw) = line else {
            continue;
        };
        let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
            continue;
        };
        let Some(text) = val.get("text").and_then(|v| v.as_str()) else {
            continue;
        };
        let mut taken_from_art = 0usize;
        for chunk in text.split_inclusive(['.', '!', '?']) {
            if out.len() >= max_docs || taken_from_art >= 2 {
                break;
            }
            let sent = chunk.trim();
            if !(24..=96).contains(&sent.len()) {
                continue;
            }
            if !sent.ends_with(['.', '!', '?']) || is_wiki_bio_or_stub_header(sent) {
                continue;
            }
            let first = sent.chars().next().unwrap_or(' ');
            if !first.is_alphabetic() {
                continue;
            }
            let words = sent.split_whitespace().count();
            if !(4..=14).contains(&words) {
                continue;
            }
            if is_eval_blocked_text(sent, blocked_utts) {
                dedup_dropped += 1;
                continue;
            }
            let key = norm_utt_for_dedup(sent);
            if !seen.insert(key) {
                continue;
            }
            let mut spans: Vec<String> = extract_verbatim_spans(sent)
                .into_iter()
                .map(|s| s.text)
                .filter(|s| s.len() >= 3 && s.len() <= 24)
                .collect();
            spans.sort();
            spans.dedup();
            spans.truncate(2);
            out.push(RawVocoderDoc {
                text: sent.to_string(),
                cond,
                copy_spans: spans,
                explicit_slots: None,
                is_grounded: false,
            });
            taken_from_art += 1;
        }
    }
    (out, dedup_dropped)
}

/// Loads strictly `partition == "train"` utterances from `MASSIVE` (`CC BY 4.0`, Permissive),
/// filtered to short conversational turns that fit inside `block_size=16`.
fn load_massive_dialogue_docs(
    datasets_root: &Path,
    lang: &str,
    lang_id: usize,
    max_docs: usize,
    blocked_utts: &HashSet<String>,
) -> (Vec<RawVocoderDoc>, usize) {
    if max_docs == 0 {
        return (Vec::new(), 0);
    }
    let path = datasets_root.join("massive").join(format!("{lang}.jsonl"));
    let Ok(file) = File::open(&path) else {
        return (Vec::new(), 0);
    };
    #[derive(serde::Deserialize)]
    struct MassiveRow {
        #[serde(default)]
        partition: String,
        #[serde(default)]
        intent: String,
        #[serde(default)]
        utt: String,
    }
    let reader = BufReader::new(file);
    let mut out = Vec::with_capacity(max_docs);
    let mut seen = HashSet::new();
    let mut dedup_dropped = 0usize;
    for line in reader.lines().map_while(Result::ok) {
        if out.len() >= max_docs {
            break;
        }
        let Ok(row) = serde_json::from_str::<MassiveRow>(&line) else {
            continue;
        };
        // CRITICAL: strictly train split only; NEVER dev or test.
        if row.partition != "train" {
            continue;
        }
        let text = row.utt.trim();
        if !(12..=110).contains(&text.len()) {
            continue;
        }
        let words = text.split_whitespace().count();
        if !(3..=14).contains(&words) {
            continue;
        }
        if is_eval_blocked_text(text, blocked_utts) {
            dedup_dropped += 1;
            continue;
        }
        let key = norm_utt_for_dedup(text);
        if !seen.insert(key) {
            continue;
        }
        let intent_id = if row.intent.contains("query") || text.contains('?') {
            VOCODER_INTENT_ANSWER
        } else if row.intent.starts_with("general_") {
            neuroaxis_grounding::VOCODER_INTENT_FOLLOWUP
        } else {
            VOCODER_INTENT_STATEMENT
        };
        let mut copy_spans: Vec<String> = Vec::new();
        for tok in text.split(|c: char| !c.is_alphanumeric()) {
            if tok.len() >= 5 {
                let s = tok.to_string();
                if !copy_spans.iter().any(|x| x.eq_ignore_ascii_case(&s)) {
                    copy_spans.push(s);
                    if copy_spans.len() >= 2 {
                        break;
                    }
                }
            }
        }
        let cond = build_vocoder_cond_vec(lang_id, intent_id, 0.08, 0.20, 0.0, 0.12, 0.30, 0.0, 0.15);
        out.push(RawVocoderDoc {
            text: text.to_string(),
            cond,
            copy_spans,
            explicit_slots: None,
            is_grounded: true,
        });
    }
    (out, dedup_dropped)
}

/// Generates diverse, complete, short grounded multi-relation discourse clauses from
/// `AssociativeMemory` matching `M101`–`M103` copula/connective infilling, strictly excluding
/// all held-out dialogue suite subjects.
fn build_multirel_adapter_docs(
    memory: &AssociativeMemory,
    dim: usize,
    lang: &str,
    lang_id: usize,
    max_docs: usize,
    seed: u64,
    blocked_subjects: &HashSet<String>,
) -> (Vec<RawVocoderDoc>, usize) {
    if max_docs == 0 {
        return (Vec::new(), 0);
    }
    let tag = LanguageTag::new(lang);
    let en_tag = LanguageTag::en();
    let mut cids = Vec::new();
    for &cid in memory.concept_order() {
        let Some(node) = memory.concept(cid) else {
            continue;
        };
        if node.provisional || node.nameless || memory.is_quarantined(cid) {
            continue;
        }
        let Some(emb) = memory.concept_embedding(cid) else {
            continue;
        };
        if emb.len() != dim || l2_norm(emb) < 1e-4 {
            continue;
        }
        if memory.canonical_label(cid, &tag).is_some() && !memory.relations_for(cid).is_empty() {
            cids.push(cid);
        }
    }
    cids.sort_by(|&a, &b| {
        let da = memory.relations_for(a).len();
        let db = memory.relations_for(b).len();
        db.cmp(&da).then_with(|| a.0.cmp(&b.0))
    });
    let mut rng = seed ^ ((lang_id as u64 + 17) * 0x9E37_79B9);
    let mut out = Vec::with_capacity(max_docs);
    let mut dedup_dropped = 0usize;
    for &cid in &cids {
        if out.len() >= max_docs {
            break;
        }
        let Some(subj_raw) = memory.canonical_label(cid, &tag) else {
            continue;
        };
        if is_eval_blocked_subject(subj_raw, blocked_subjects)
            || memory
                .canonical_label(cid, &en_tag)
                .is_some_and(|e| is_eval_blocked_subject(e, blocked_subjects))
        {
            dedup_dropped += 1;
            continue;
        }
        let Some(subj_emb) = memory.concept_embedding(cid) else {
            continue;
        };
        let subj = subj_raw.replace('_', " ");
        let subj_norm = l2_normalize(subj_emb);
        for (rk, tgt, _) in memory.relations_for(cid).iter().take(4) {
            if out.len() >= max_docs {
                break;
            }
            let tcanon = memory.canonical_id(*tgt);
            let Some(obj_raw) = memory.canonical_label(tcanon, &tag) else {
                continue;
            };
            if is_eval_blocked_subject(obj_raw, blocked_subjects) {
                dedup_dropped += 1;
                continue;
            }
            let Some(obj_emb) = memory.concept_embedding(tcanon) else {
                continue;
            };
            if obj_emb.len() != dim || l2_norm(obj_emb) < 1e-4 {
                continue;
            }
            let obj = obj_raw.replace('_', " ");
            let v = (splitmix64_next(&mut rng) % 3) as usize;
            let text = match (lang, rk, v) {
                ("en", SemanticRelationKind::Hypernym, 0) => format!("{subj} is a kind of {obj}."),
                ("en", SemanticRelationKind::Hypernym, 1) => format!("In memory, {subj} is a {obj}."),
                ("en", SemanticRelationKind::Hypernym, _) => format!("Specifically, {subj} is a {obj}."),
                ("en", SemanticRelationKind::HasProperty, 0) => format!("Also, {subj} is {obj}."),
                ("en", SemanticRelationKind::HasProperty, 1) => format!("Notably, {subj} is {obj}."),
                ("en", SemanticRelationKind::HasProperty, _) => format!("It is notably {obj}."),
                ("en", SemanticRelationKind::LocatedIn, 0) => format!("{subj} is found in {obj}."),
                ("en", SemanticRelationKind::LocatedIn, 1) => format!("In habitat, it lives in {obj}."),
                ("en", SemanticRelationKind::LocatedIn, _) => format!("It is located in {obj}."),
                ("en", SemanticRelationKind::UsedFor, 0) => format!("{subj} is useful for {obj}."),
                ("en", SemanticRelationKind::UsedFor, 1) => format!("Also, {subj} is used for {obj}."),
                ("en", SemanticRelationKind::UsedFor, _) => format!("It helps with {obj}."),
                ("en", SemanticRelationKind::PartOf, _) => format!("{subj} is part of {obj}."),
                ("en", SemanticRelationKind::Causes, _) => format!("Also, {subj} leads to {obj}."),
                ("pt", SemanticRelationKind::Hypernym, 0) => format!("{subj} é um tipo de {obj}."),
                ("pt", SemanticRelationKind::Hypernym, 1) => format!("Na memória, {subj} é {obj}."),
                ("pt", SemanticRelationKind::Hypernym, _) => format!("Isto é, {subj} é um {obj}."),
                ("pt", SemanticRelationKind::HasProperty, 0) => format!("Além disso, {subj} é {obj}."),
                ("pt", SemanticRelationKind::HasProperty, 1) => format!("Também se destaca como {obj}."),
                ("pt", SemanticRelationKind::HasProperty, _) => format!("É conhecido por ser {obj}."),
                ("pt", SemanticRelationKind::LocatedIn, 0) => format!("É encontrado em {obj}."),
                ("pt", SemanticRelationKind::LocatedIn, 1) => format!("{subj} fica em {obj}."),
                ("pt", SemanticRelationKind::LocatedIn, _) => format!("Também ocorre em {obj}."),
                ("pt", SemanticRelationKind::UsedFor, 0) => format!("É útil para {obj}."),
                ("pt", SemanticRelationKind::UsedFor, 1) => format!("Também, {subj} serve para {obj}."),
                ("pt", SemanticRelationKind::UsedFor, _) => format!("{subj} é usado para {obj}."),
                ("pt", SemanticRelationKind::PartOf, _) => format!("{subj} faz parte de {obj}."),
                ("pt", SemanticRelationKind::Causes, _) => format!("Além disso, {subj} causa {obj}."),
                ("es", SemanticRelationKind::Hypernym, 0) => format!("{subj} es un tipo de {obj}."),
                ("es", SemanticRelationKind::Hypernym, 1) => format!("En memoria, {subj} es {obj}."),
                ("es", SemanticRelationKind::Hypernym, _) => format!("Es decir, {subj} es un {obj}."),
                ("es", SemanticRelationKind::HasProperty, 0) => format!("Además, {subj} es {obj}."),
                ("es", SemanticRelationKind::HasProperty, 1) => format!("También destaca por ser {obj}."),
                ("es", SemanticRelationKind::HasProperty, _) => format!("Es notablemente {obj}."),
                ("es", SemanticRelationKind::LocatedIn, 0) => format!("{subj} se encuentra en {obj}."),
                ("es", SemanticRelationKind::LocatedIn, _) => format!("También vive en {obj}."),
                ("es", SemanticRelationKind::UsedFor, 0) => format!("{subj} sirve para {obj}."),
                ("es", SemanticRelationKind::UsedFor, _) => format!("Es útil para {obj}."),
                ("es", SemanticRelationKind::PartOf, _) => format!("{subj} es parte de {obj}."),
                ("es", SemanticRelationKind::Causes, _) => format!("Además, {subj} causa {obj}."),
                ("de", SemanticRelationKind::Hypernym, 0) => format!("{subj} ist eine Art {obj}."),
                ("de", SemanticRelationKind::Hypernym, 1) => format!("Im Gedächtnis ist {subj} ein {obj}."),
                ("de", SemanticRelationKind::Hypernym, _) => format!("Kurz gesagt, {subj} ist {obj}."),
                ("de", SemanticRelationKind::HasProperty, 0) => format!("Außerdem ist {subj} {obj}."),
                ("de", SemanticRelationKind::HasProperty, 1) => format!("Bemerkenswert ist {obj}."),
                ("de", SemanticRelationKind::HasProperty, _) => format!("Es ist besonders {obj}."),
                ("de", SemanticRelationKind::LocatedIn, 0) => format!("{subj} befindet sich in {obj}."),
                ("de", SemanticRelationKind::LocatedIn, _) => format!("Es kommt in {obj} vor."),
                ("de", SemanticRelationKind::UsedFor, 0) => format!("{subj} dient für {obj}."),
                ("de", SemanticRelationKind::UsedFor, _) => format!("Es ist nützlich für {obj}."),
                ("de", SemanticRelationKind::PartOf, _) => format!("{subj} ist Teil von {obj}."),
                ("de", SemanticRelationKind::Causes, _) => format!("Außerdem führt {subj} zu {obj}."),
                _ => continue,
            };
            if text.split_whitespace().count() > 14 {
                continue;
            }
            let intent_id = if matches!(rk, SemanticRelationKind::Hypernym) {
                VOCODER_INTENT_REPORT_FACT
            } else {
                neuroaxis_grounding::VOCODER_INTENT_FOLLOWUP
            };
            let cond = build_vocoder_cond_vec(lang_id, intent_id, 0.05, 0.15, 0.0, 0.10, 0.40, 0.0, 0.10);
            out.push(RawVocoderDoc {
                text,
                cond,
                copy_spans: vec![subj.clone(), obj],
                explicit_slots: Some(vec![subj_norm.clone(), l2_normalize(obj_emb)]),
                is_grounded: true,
            });
        }
    }
    (out, dedup_dropped)
}

/// Mines clean short definitional/relational sentences from a local Wikipedia shard as a
/// language-agnostic fallback when `AssociativeMemory` lacks canonical labels (e.g. `es`/`de`).
fn load_definitional_wiki_sentences(
    path: &Path,
    lang: &str,
    lang_id: usize,
    skip_mod10_zero: bool,
    max_docs: usize,
    blocked_utts: &HashSet<String>,
) -> (Vec<RawVocoderDoc>, usize) {
    if max_docs == 0 {
        return (Vec::new(), 0);
    }
    let Ok(file) = File::open(path) else {
        return (Vec::new(), 0);
    };
    let cues: &[&str] = match lang {
        "de" => &[" ist ein ", " ist eine ", " befindet sich ", " liegt in ", " dient ", " gehört zu ", " sind "],
        "es" => &[" es un ", " es una ", " se encuentra ", " está en ", " sirve para ", " pertenece a ", " son "],
        "pt" => &[" é um ", " é uma ", " fica em ", " é usado para ", " faz parte de "],
        _ => &[" is a ", " is an ", " is located in ", " is used for ", " is part of "],
    };
    let reader = BufReader::new(file);
    let mut out = Vec::with_capacity(max_docs);
    let mut seen = HashSet::new();
    let mut dedup_dropped = 0usize;
    let cond = build_vocoder_cond_vec(
        lang_id,
        VOCODER_INTENT_REPORT_FACT,
        0.05,
        0.15,
        0.0,
        0.10,
        0.35,
        0.0,
        0.10,
    );
    for (idx, line) in reader.lines().enumerate() {
        if out.len() >= max_docs {
            break;
        }
        if skip_mod10_zero && idx % 10 == 0 {
            continue;
        }
        let Ok(raw) = line else {
            continue;
        };
        let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
            continue;
        };
        let Some(text) = val.get("text").and_then(|v| v.as_str()) else {
            continue;
        };
        for chunk in text.split_inclusive('.') {
            if out.len() >= max_docs {
                break;
            }
            let sent = chunk.trim();
            if !(24..=96).contains(&sent.len())
                || !sent.ends_with('.')
                || sent.contains(')')
                || is_wiki_bio_or_stub_header(sent)
            {
                continue;
            }
            let low = sent.to_lowercase();
            if low.contains("dies ist eine liste")
                || low.contains("esta es una lista")
                || low.contains("this is a list")
                || low.contains("esta é uma lista")
                || !cues.iter().any(|c| low.contains(c))
            {
                continue;
            }
            let first = sent.chars().next().unwrap_or(' ');
            if !first.is_alphabetic() {
                continue;
            }
            let words = sent.split_whitespace().count();
            if !(4..=14).contains(&words) {
                continue;
            }
            if is_eval_blocked_text(sent, blocked_utts) {
                dedup_dropped += 1;
                continue;
            }
            let key = norm_utt_for_dedup(sent);
            if !seen.insert(key) {
                continue;
            }
            let mut spans: Vec<String> = extract_verbatim_spans(sent)
                .into_iter()
                .map(|s| s.text)
                .filter(|s| s.len() >= 3 && s.len() <= 24)
                .collect();
            spans.sort();
            spans.dedup();
            spans.truncate(2);
            out.push(RawVocoderDoc {
                text: sent.to_string(),
                cond,
                copy_spans: spans,
                explicit_slots: None,
                is_grounded: true,
            });
        }
    }
    (out, dedup_dropped)
}

/// Trains detached per-language residual adapters (`<= 20 MB` FP32 each) on top of a strictly
/// frozen `TextVocoder` checkpoint using a balanced, strictly eval-deduped multilingual mixture
/// (`oasst1` + `MASSIVE` train-only + grounded multi-relation clauses + short clean Wiki sentences).
pub fn train_vocoder_lang_adapters(
    memory: &AssociativeMemory,
    datasets_root: &Path,
    ckpt_dir: &Path,
    cfg: &VocoderAdapterTrainConfig,
    device: &Device,
) -> Result<VocoderAdapterTrainReport, WorkspaceError> {
    use burn::optim::GradientsParams;
    use neuroaxis_grounding::{TextVocoderConfig, TextVocoderLangAdapter, TextVocoderLangAdapterConfig};
    use crate::construction_bank::{DEFAULT_CONSTRUCTION_BANK_REL, EpisodicConstructionBank};

    let train_dev = device.clone().autodiff();
    let infer_dev = device.clone().without_autodiff();

    let ctx_path = ckpt_dir.join(format!("contextual_text_{}d.bpk", cfg.dim));
    let ctx_enc = ContextualTextEncoder::new(&ContextualTextConfig::for_dim(cfg.dim), &infer_dev)
        .load_checkpoint(&ctx_path)
        .map_err(|e| WorkspaceError::Store(format!("failed loading frozen ContextualTextEncoder: {e}")))?;
    let ws_v3_path = ckpt_dir.join(format!("workspace_jepa_v3_{}d.bpk", cfg.dim));
    let ws_model = if ws_v3_path.is_file() {
        WorkspaceModel::new(&WorkspaceConfig::core_v3(cfg.dim), &infer_dev)
            .load_checkpoint(&ws_v3_path)?
    } else {
        WorkspaceModel::new(&WorkspaceConfig::core_v3(cfg.dim), &infer_dev)
    };

    let bpe_path = ckpt_dir.join("text_vocoder_bpe.json");
    let voc_path = ckpt_dir.join(format!("text_vocoder_{}d.bpk", cfg.dim));
    let bpe = ByteBpeTokenizer::load_json(&bpe_path)
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;
    let voc_cfg = TextVocoderConfig::load_or_default_for_ckpt(&voc_path, cfg.dim, bpe.vocab_size());
    let frozen_voc = TextVocoder::new(&voc_cfg, &infer_dev)
        .load_checkpoint(&voc_path)
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;
    let blk = voc_cfg.block_size;
    let _ = voc_cfg.vocab_size;
    let word_lookup = build_word_embedding_lookup(memory);
    let lookup_fn = |w: &str| word_lookup.get(w).map(Vec::as_slice);
    let shards: Vec<(neuroaxis_core::LanguageTag, PathBuf)> = ["en", "pt", "es", "de"]
        .into_iter()
        .map(|l| (neuroaxis_core::LanguageTag::new(l), datasets_root.join("childhood_m110").join(format!("{l}.jsonl"))))
        .filter(|(_, p)| p.is_file())
        .collect();

    let (blocked_utts, blocked_subjects) = crate::dialogue_bench::dialogue_eval_dedup_terms();
    let target_dir = cfg.out_dir.as_deref().unwrap_or(ckpt_dir);
    std::fs::create_dir_all(target_dir).map_err(|e| {
        WorkspaceError::Store(format!(
            "failed creating adapter out_dir '{}': {e}",
            target_dir.display()
        ))
    })?;

    let mut per_lang = Vec::new();
    for lang in &cfg.langs {
        let lt0 = Instant::now();
        let short = lang.trim().to_ascii_lowercase();
        let lang_id = match short.as_str() {
            "en" => VOCODER_LANG_EN,
            "pt" => VOCODER_LANG_PT,
            "es" => neuroaxis_grounding::VOCODER_LANG_ES,
            "de" => neuroaxis_grounding::VOCODER_LANG_DE,
            _ => VOCODER_LANG_OTHER,
        };
        let mut dedup_dropped = 0usize;
        let mut oasst_docs: Vec<RawVocoderDoc> =
            load_oasst1_dialogue_docs(datasets_root, cfg.max_oasst_per_lang, Some(&short))
                .into_iter()
                .filter(|d| {
                    if is_eval_blocked_text(&d.text, &blocked_utts) {
                        dedup_dropped += 1;
                        false
                    } else {
                        true
                    }
                })
                .collect();
        let (mut mrel_docs, mr_drop) = build_multirel_adapter_docs(
            memory,
            cfg.dim,
            &short,
            lang_id,
            cfg.max_multi_rel_per_lang,
            cfg.seed,
            &blocked_subjects,
        );
        dedup_dropped += mr_drop;

        // Fallback: top up definitional/relational clauses from Wiki shards when the graph lacks
        // canonical labels in this language (e.g. `es`/`de`).
        if mrel_docs.len() < cfg.max_multi_rel_per_lang {
            let need = cfg.max_multi_rel_per_lang - mrel_docs.len();
            for (st, sp) in &shards {
                if st.as_str().eq_ignore_ascii_case(&short) {
                    let (def_docs, d_drop) = load_definitional_wiki_sentences(
                        sp,
                        &short,
                        lang_id,
                        short == "en",
                        need.saturating_sub(mrel_docs.len().saturating_sub(cfg.max_multi_rel_per_lang - need)),
                        &blocked_utts,
                    );
                    mrel_docs.extend(def_docs);
                    dedup_dropped += d_drop;
                    if mrel_docs.len() >= cfg.max_multi_rel_per_lang {
                        break;
                    }
                }
            }
            mrel_docs.truncate(cfg.max_multi_rel_per_lang);
        }
        let mrel_seen: HashSet<String> = mrel_docs
            .iter()
            .map(|d| norm_utt_for_dedup(&d.text))
            .collect();

        // Target balanced examples per language without overriding an explicit `--max-massive 0`.
        let target_total = cfg.max_oasst_per_lang + cfg.max_massive_per_lang + cfg.max_multi_rel_per_lang;
        let shortfall = target_total.saturating_sub(oasst_docs.len() + mrel_docs.len() + cfg.max_massive_per_lang + cfg.max_wiki_per_lang);
        let massive_cap = if cfg.max_massive_per_lang == 0 {
            0
        } else {
            cfg.max_massive_per_lang + shortfall.div_ceil(2)
        };
        let wiki_cap = if cfg.max_massive_per_lang == 0 {
            cfg.max_wiki_per_lang + shortfall
        } else {
            cfg.max_wiki_per_lang + shortfall / 2
        };

        let (mut massive_docs, ms_drop) =
            load_massive_dialogue_docs(datasets_root, &short, lang_id, massive_cap, &blocked_utts);
        dedup_dropped += ms_drop;

        let mut wiki_docs = Vec::new();
        for (st, sp) in &shards {
            if st.as_str().eq_ignore_ascii_case(&short) {
                let (wd, w_drop) = load_short_wiki_sentences(
                    sp,
                    lang_id,
                    short == "en",
                    wiki_cap.saturating_sub(wiki_docs.len()),
                    &blocked_utts,
                );
                wiki_docs.extend(
                    wd.into_iter()
                        .filter(|d| !mrel_seen.contains(&norm_utt_for_dedup(&d.text))),
                );
                dedup_dropped += w_drop;
            }
        }
        let n_oasst = oasst_docs.len();
        let n_massive = massive_docs.len();
        let n_mrel = mrel_docs.len();
        let n_wiki = wiki_docs.len();

        // Deterministic per-source shuffle for stratified 90/10 train/val split.
        let split_seed = cfg.seed ^ ((lang_id as u64 + 1) * 0x51F7_2026);
        deterministic_shuffle(&mut oasst_docs, split_seed ^ 11);
        deterministic_shuffle(&mut massive_docs, split_seed ^ 23);
        deterministic_shuffle(&mut mrel_docs, split_seed ^ 37);
        deterministic_shuffle(&mut wiki_docs, split_seed ^ 53);

        let mut docs: Vec<(RawVocoderDoc, bool)> = Vec::with_capacity(n_oasst + n_massive + n_mrel + n_wiki);
        for src in [oasst_docs, massive_docs, mrel_docs, wiki_docs] {
            for (si, d) in src.into_iter().enumerate() {
                docs.push((d, si % 10 == 0));
            }
        }
        if docs.len() < cfg.batch_size {
            println!("[M104 Adapter:{short}] skipped (only {} docs)", docs.len());
            continue;
        }
        let slot_inputs: Vec<(&str, Option<&[Vec<f32>]>)> = docs
            .iter()
            .map(|(d, _)| (d.text.as_str(), d.explicit_slots.as_deref()))
            .collect();
        let raw_slots = build_vocoder_slots_batch(
            &slot_inputs,
            &ctx_enc,
            lookup_fn,
            &ws_model,
            cfg.dim,
            &infer_dev,
        )?;
        let slot_bank: Vec<QuantizedSlots> = raw_slots
            .iter()
            .map(|r| QuantizedSlots::from_vecs(r, VOCODER_MAX_SLOTS, cfg.dim))
            .collect();
        drop(raw_slots);

        let mut train_samps = Vec::new();
        let mut val_samps = Vec::new();
        for (di, (doc, is_val)) in docs.iter().enumerate() {
            let mut ids = bpe.encode_with_copy_spans(&doc.text, &doc.copy_spans);
            ids.push(BPE_EOS_ID);
            ids.truncate(blk);
            let mut tb = vec![BPE_PAD_ID; blk];
            for (k, &t) in ids.iter().enumerate() {
                tb[k] = t;
            }
            let samp = VocoderBlockSample {
                prefix: Vec::new(),
                target_block: tb,
                slots_idx: di,
                cond: doc.cond,
                copy_keys_idx: None,
                n_copy: 0,
                is_grounded: doc.is_grounded,
            };
            if *is_val {
                val_samps.push(samp);
            } else {
                train_samps.push(samp);
            }
        }

        let adp_cfg = TextVocoderLangAdapterConfig::for_vocoder(&short, &voc_cfg);
        let adp_path = target_dir.join(format!("text_vocoder_adapter_{short}_{}d.bpk", cfg.dim));
        let mut adapter = TextVocoderLangAdapter::new(&adp_cfg, &train_dev);
        let params = adapter.param_count();
        let mut optim = neuroaxis_grounding::init_fp32_master_adamw(
            2e-2,
            Some(GradientClippingConfig::Norm(1.0)),
        );

        let mut rng = cfg.seed ^ ((lang_id as u64 + 1) * 0xA1B2_C3D4);
        let bs = cfg.batch_size.min(train_samps.len()).max(4);
        let mut best_val = f32::INFINITY;
        let mut last_loss = 0.0f32;
        println!(
            "[M104 Adapter:{short}] params={} ({:.2} MiB FP32) train={} val={} blk={blk} | oasst={n_oasst} massive={n_massive} multi_rel={n_mrel} wiki={n_wiki} eval_dedup_dropped={dedup_dropped}",
            params,
            (params as f64) * 4.0 / (1024.0 * 1024.0),
            train_samps.len(),
            val_samps.len()
        );

        let voc_ad = TextVocoder::new(&voc_cfg, &train_dev)
            .load_checkpoint(&voc_path)
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
        let adp_train_masks = VocoderBucketMasks::new(blk, 0, &train_dev);
        let adp_eval_masks = VocoderBucketMasks::new(blk, 0, &infer_dev);
        let d_model = voc_cfg.d_model;
        let nb_per_ep = train_samps.len() / bs;
        let total_steps = (cfg.epochs * nb_per_ep).max(1);
        let warmup_steps = ((total_steps as f64) * 0.05).round().max(1.0) as usize;
        let mut global_step = 0usize;
        for ep in 0..cfg.epochs {
            deterministic_shuffle(&mut train_samps, rng ^ (ep as u64 * 997));
            let nb = train_samps.len() / bs;
            let mut ep_loss_acc = Tensor::<1>::zeros([1], &train_dev).cast(FloatDType::F32);
            for bidx in 0..nb {
                global_step += 1;
                let step_lr = if global_step <= warmup_steps {
                    cfg.lr * (global_step as f64) / (warmup_steps as f64)
                } else {
                    let rem = (total_steps.saturating_sub(warmup_steps)).max(1) as f64;
                    let prog = ((global_step - warmup_steps) as f64 / rem).min(1.0);
                    cfg.lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f64::consts::PI * prog).cos()))
                };
                let slice = &train_samps[bidx * bs..(bidx + 1) * bs];
                let mut seq_i32 = Vec::with_capacity(bs * blk);
                let mut tgt_i32 = Vec::with_capacity(bs * blk);
                let mut mask_w = Vec::with_capacity(bs * blk);
                let mut s_flat = Vec::with_capacity(bs * VOCODER_MAX_SLOTS * cfg.dim);
                let mut s_mask = Vec::with_capacity(bs * VOCODER_MAX_SLOTS);
                let mut c_flat = Vec::with_capacity(bs * VOCODER_COND_DIM);
                let mut t_vals = Vec::with_capacity(bs);
                let mut m_cnt = 0.0f32;
                let u0_t = ((splitmix64_next(&mut rng) >> 33) as f32) / (u32::MAX as f32);
                let inv_bs = 1.0f32 / (bs.max(1) as f32);
                for (row, samp) in slice.iter().enumerate() {
                    // M104: stratified partial-mask density `t in [0.12, 0.42]` matching M101-M103 canvas infilling.
                    let u = (u0_t + (row as f32) * inv_bs).fract();
                    let t = 0.12 + 0.30 * u;
                    t_vals.push(t);
                    let mut row_masked = false;
                    let start_idx = tgt_i32.len();
                    for &tok in &samp.target_block {
                        let p = ((splitmix64_next(&mut rng) >> 33) as f32) / (u32::MAX as f32);
                        let is_m = p < t && tok != BPE_PAD_ID && tok != BPE_EOS_ID;
                        seq_i32.push(if is_m { BPE_MASK_ID as i32 } else { tok as i32 });
                        tgt_i32.push(tok as i32);
                        if is_m {
                            mask_w.push(1.0f32);
                            m_cnt += 1.0;
                            row_masked = true;
                        } else {
                            mask_w.push(0.0f32);
                        }
                    }
                    if !row_masked {
                        seq_i32[start_idx] = BPE_MASK_ID as i32;
                        mask_w[start_idx] = 1.0;
                        m_cnt += 1.0;
                    }
                    slot_bank[samp.slots_idx].dequantize_into(
                        VOCODER_MAX_SLOTS,
                        cfg.dim,
                        &mut s_flat,
                        &mut s_mask,
                    );
                    c_flat.extend_from_slice(&samp.cond);
                }
                let seq_t = Tensor::<2, Int>::from_data(TensorData::new(seq_i32, [bs, blk]), &train_dev);
                let slots_t = Tensor::<3>::from_data(
                    TensorData::new(s_flat, [bs, VOCODER_MAX_SLOTS, cfg.dim]),
                    &train_dev,
                );
                let smask_t = Tensor::<2>::from_data(
                    TensorData::new(s_mask, [bs, VOCODER_MAX_SLOTS]),
                    &train_dev,
                );
                let cond_t = Tensor::<2>::from_data(
                    TensorData::new(c_flat, [bs, VOCODER_COND_DIM]),
                    &train_dev,
                );
                let ck_t = Tensor::<3>::zeros([bs, VOCODER_MAX_COPY_SLOTS, cfg.dim], &train_dev);
                let cm_t = Tensor::<2>::zeros([bs, VOCODER_MAX_COPY_SLOTS], &train_dev);

                let (h_blk, _, _) = voc_ad.forward_block_backbone_with_adapter_cached(
                    seq_t,
                    &adp_train_masks,
                    slots_t,
                    smask_t,
                    cond_t,
                    ck_t,
                    cm_t,
                    &t_vals,
                    Some(&adapter),
                );
                let n_tok = bs * blk;
                let mut m_idx = Vec::with_capacity(n_tok);
                let mut m_tgt = Vec::with_capacity(n_tok);
                let mut m_w = Vec::with_capacity(n_tok);
                for (i_tok, &w) in mask_w.iter().enumerate() {
                    if w > 0.0 {
                        m_idx.push(i_tok as i32);
                        m_tgt.push(tgt_i32[i_tok]);
                        m_w.push(w);
                    }
                }
                let padded_m = (m_idx.len().div_ceil(64) * 64).max(64);
                m_idx.resize(padded_m, 0);
                m_tgt.resize(padded_m, 0);
                m_w.resize(padded_m, 0.0);
                let idx_t = Tensor::<1, Int>::from_data(TensorData::new(m_idx, [padded_m]), &train_dev);
                let h_sel = h_blk.reshape([n_tok, d_model]).select(0, idx_t);
                let logits = voc_ad
                    .forward_lm_head_2d_with_adapter(h_sel, Some(&adapter))
                    .cast(FloatDType::F32);
                let tgt_2d = Tensor::<2, Int>::from_data(TensorData::new(m_tgt, [padded_m, 1]), &train_dev);
                let mw_t = Tensor::<1>::from_data(TensorData::new(m_w, [padded_m]), &train_dev)
                    .cast(FloatDType::F32);
                let nll = sparse_cross_entropy_nll(logits, tgt_2d);
                let loss = (nll * mw_t).sum().div_scalar(m_cnt.max(1.0));
                ep_loss_acc = ep_loss_acc + loss.clone().detach();
                let grads = loss.backward();
                let gp = GradientsParams::from_grads(grads, &adapter);
                adapter = optim.step(step_lr, adapter, gp);
            }
            let ep_sum = ep_loss_acc
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .ok()
                .and_then(|v| v.first().copied())
                .unwrap_or(0.0);
            last_loss = if nb > 0 { ep_sum / (nb as f32) } else { 0.0 };
            let val_loss = {
                let eval_adp = adapter.valid().to_device(&infer_dev);
                let vbs = bs.min(val_samps.len()).max(1);
                let vn = val_samps.len() / vbs;
                let mut vs_acc = Tensor::<1>::zeros([1], &infer_dev).cast(FloatDType::F32);
                let mut val_rng = cfg.seed ^ 0x5A17_0035 ^ (lang_id as u64);
                let val_batches = vn.min(24);
                for vi in 0..val_batches {
                    let slice = &val_samps[vi * vbs..(vi + 1) * vbs];
                    let mut seq_i32 = Vec::with_capacity(vbs * blk);
                    let mut tgt_i32 = Vec::with_capacity(vbs * blk);
                    let mut mask_w = Vec::with_capacity(vbs * blk);
                    let mut s_flat = Vec::with_capacity(vbs * VOCODER_MAX_SLOTS * cfg.dim);
                    let mut s_mask = Vec::with_capacity(vbs * VOCODER_MAX_SLOTS);
                    let mut c_flat = Vec::with_capacity(vbs * VOCODER_COND_DIM);
                    let mut vm_cnt = 0.0f32;
                    for samp in slice {
                        let start_idx = tgt_i32.len();
                        let mut row_masked = false;
                        for &tok in &samp.target_block {
                            let p = ((splitmix64_next(&mut val_rng) >> 33) as f32) / (u32::MAX as f32);
                            let is_m = p < 0.28 && tok != BPE_PAD_ID && tok != BPE_EOS_ID;
                            seq_i32.push(if is_m { BPE_MASK_ID as i32 } else { tok as i32 });
                            tgt_i32.push(tok as i32);
                            if is_m {
                                mask_w.push(1.0f32);
                                vm_cnt += 1.0;
                                row_masked = true;
                            } else {
                                mask_w.push(0.0f32);
                            }
                        }
                        if !row_masked {
                            seq_i32[start_idx] = BPE_MASK_ID as i32;
                            mask_w[start_idx] = 1.0;
                            vm_cnt += 1.0;
                        }
                        slot_bank[samp.slots_idx].dequantize_into(
                            VOCODER_MAX_SLOTS,
                            cfg.dim,
                            &mut s_flat,
                            &mut s_mask,
                        );
                        c_flat.extend_from_slice(&samp.cond);
                    }
                    let seq_t = Tensor::<2, Int>::from_data(TensorData::new(seq_i32, [vbs, blk]), &infer_dev);
                    let slots_t = Tensor::<3>::from_data(
                        TensorData::new(s_flat, [vbs, VOCODER_MAX_SLOTS, cfg.dim]),
                        &infer_dev,
                    );
                    let smask_t = Tensor::<2>::from_data(
                        TensorData::new(s_mask, [vbs, VOCODER_MAX_SLOTS]),
                        &infer_dev,
                    );
                    let cond_t = Tensor::<2>::from_data(
                        TensorData::new(c_flat, [vbs, VOCODER_COND_DIM]),
                        &infer_dev,
                    );
                    let ck_t = Tensor::<3>::zeros([vbs, VOCODER_MAX_COPY_SLOTS, cfg.dim], &infer_dev);
                    let cm_t = Tensor::<2>::zeros([vbs, VOCODER_MAX_COPY_SLOTS], &infer_dev);
                    let (h_blk, _, _) = frozen_voc.forward_block_backbone_with_adapter_cached(
                        seq_t,
                        &adp_eval_masks,
                        slots_t,
                        smask_t,
                        cond_t,
                        ck_t,
                        cm_t,
                        &vec![0.28f32; vbs],
                        Some(&eval_adp),
                    );
                    let vn_tok = vbs * blk;
                    let mut vm_idx = Vec::with_capacity(vn_tok);
                    let mut vm_tgt = Vec::with_capacity(vn_tok);
                    let mut vm_w = Vec::with_capacity(vn_tok);
                    for (i_tok, &w) in mask_w.iter().enumerate() {
                        if w > 0.0 {
                            vm_idx.push(i_tok as i32);
                            vm_tgt.push(tgt_i32[i_tok]);
                            vm_w.push(w);
                        }
                    }
                    let padded_vm = (vm_idx.len().div_ceil(64) * 64).max(64);
                    vm_idx.resize(padded_vm, 0);
                    vm_tgt.resize(padded_vm, 0);
                    vm_w.resize(padded_vm, 0.0);
                    let vidx_t = Tensor::<1, Int>::from_data(TensorData::new(vm_idx, [padded_vm]), &infer_dev);
                    let vh_sel = h_blk.reshape([vn_tok, d_model]).select(0, vidx_t);
                    let logits = frozen_voc
                        .forward_lm_head_2d_with_adapter(vh_sel, Some(&eval_adp))
                        .cast(FloatDType::F32);
                    let tgt_2d = Tensor::<2, Int>::from_data(TensorData::new(vm_tgt, [padded_vm, 1]), &infer_dev);
                    let vmw_t = Tensor::<1>::from_data(TensorData::new(vm_w, [padded_vm]), &infer_dev)
                        .cast(FloatDType::F32);
                    let nll = sparse_cross_entropy_nll(logits, tgt_2d);
                    vs_acc = vs_acc + (nll * vmw_t).sum().div_scalar(vm_cnt.max(1.0));
                }
                let vs = vs_acc
                    .into_data()
                    .convert::<f32>()
                    .try_to_vec::<f32>()
                    .ok()
                    .and_then(|v| v.first().copied())
                    .unwrap_or(0.0);
                if val_batches > 0 { vs / (val_batches as f32) } else { last_loss }
            };
            let mark = if val_loss < best_val {
                best_val = val_loss;
                adapter
                    .valid()
                    .to_device(&infer_dev)
                    .save_checkpoint(&adp_path)
                    .map_err(|e| WorkspaceError::Store(e.to_string()))?;
                adp_cfg
                    .save_meta_for_ckpt(&adp_path)
                    .map_err(|e| WorkspaceError::Store(e.to_string()))?;
                " *best*"
            } else {
                ""
            };
            println!(
                "  [M104 Adapter:{short} ep {}/{}] train={last_loss:.4} val={val_loss:.4}{mark}",
                ep + 1,
                cfg.epochs
            );
        }
        per_lang.push((short, params, last_loss, best_val, lt0.elapsed().as_secs_f64()));
    }

    let bank_entries = if cfg.out_dir.is_none() {
        let bank_path = ckpt_dir.join("construction_bank.json");
        let bank = EpisodicConstructionBank::load_or_default(&bank_path);
        bank.entries.len()
    } else {
        0
    };
    let _ = DEFAULT_CONSTRUCTION_BANK_REL;
    Ok(VocoderAdapterTrainReport {
        per_lang,
        bank_entries,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitmix64_and_shuffle_avoid_low_bit_periodicity() {
        let mut state = 0x5757_1234u64;
        let mut counts = [0usize; 8];
        for _ in 0..800 {
            let v = splitmix64_next(&mut state);
            counts[(v as usize) % 8] += 1;
        }
        for (bucket, &c) in counts.iter().enumerate() {
            assert!(
                (65..=135).contains(&c),
                "bucket {bucket} skewed: {c}/800 (counts={counts:?})"
            );
        }

        let mut items: Vec<usize> = (0..64).collect();
        deterministic_shuffle(&mut items, 57);
        assert_ne!(items, (0..64).collect::<Vec<_>>());
        let mut sorted = items.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..64).collect::<Vec<_>>());
    }

    #[test]
    fn m104_short_wiki_sentences_reject_bio_headers_and_keep_clean_clauses() {
        let dir = std::env::temp_dir().join("neuroaxis_m104_wiki_test");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("de_sample.jsonl");
        let raw = r#"{"title":"Ang Lee","text":"Ang Lee (; * 23. Oktober 1954 in Taiwan) ist ein taiwanischer Regisseur. Der Wald bietet vielen Tieren einen sicheren Lebensraum. Die Sonne scheint im Sommer oft sehr warm."}"#;
        std::fs::write(&path, format!("{raw}\n")).expect("write temp wiki shard");
        let blocked = HashSet::new();
        let (docs, dropped) =
            load_short_wiki_sentences(&path, neuroaxis_grounding::VOCODER_LANG_DE, false, 10, &blocked);
        assert_eq!(dropped, 0);
        assert_eq!(docs.len(), 2, "expected 2 clean sentences, got: {:?}", docs.iter().map(|d| &d.text).collect::<Vec<_>>());
        assert!(docs.iter().all(|d| !d.text.contains("Ang Lee") && !d.text.contains("* ")));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn m104_eval_dedup_blocklist_filters_held_out_subjects_and_utterances() {
        let (utts, subjs) = crate::dialogue_bench::dialogue_eval_dedup_terms();
        assert!(!utts.is_empty(), "expected embedded dialogue utterances in blocklist");
        assert!(!subjs.is_empty(), "expected embedded dialogue subjects in blocklist");
        assert!(
            is_eval_blocked_subject("falcon", &subjs),
            "expected multiprop held-out subject 'falcon' to be blocked"
        );
        assert!(
            is_eval_blocked_subject("granito", &subjs),
            "expected multiprop held-out subject 'granito' to be blocked"
        );
        assert!(!is_eval_blocked_text("This is a completely unrelated clean training sentence.", &utts));
    }

    #[test]
    fn m110_inverted_comprehension_slots_have_zero_target_leak() {
        let dev = Device::flex();
        let dim = 64usize;
        let ctx_enc = ContextualTextEncoder::new(&ContextualTextConfig::for_dim(dim), &dev);
        let ws = WorkspaceModel::new(&WorkspaceConfig::core_v3(dim), &dev);
        let empty_lookup = |_w: &str| None::<&[f32]>;
        let row_a = ChildhoodClauseRow {
            lang: "en".to_string(),
            source: "oasst2".to_string(),
            user_text: "What is photosynthesis?".to_string(),
            prev_clause: "Plants absorb sunlight.".to_string(),
            target_clause: "They convert water and carbon dioxide into glucose.".to_string(),
            frame_terms: Vec::new(),
            copy_spans: Vec::new(),
            intent_id: VOCODER_INTENT_ANSWER,
        };
        let mut row_b = row_a.clone();
        row_b.target_clause = "Completely unrelated quantum gravity sentence about black holes.".to_string();
        let s_a = build_inverted_comprehension_slots_batch(
            &[row_a],
            &ctx_enc,
            empty_lookup,
            &ws,
            dim,
            0.0,
            42,
            &dev,
        )
        .expect("slots a");
        let s_b = build_inverted_comprehension_slots_batch(
            &[row_b],
            &ctx_enc,
            empty_lookup,
            &ws,
            dim,
            0.0,
            42,
            &dev,
        )
        .expect("slots b");
        assert_eq!(s_a.len(), s_b.len());
        assert_eq!(s_a[0].n_active, s_b[0].n_active);
        assert_eq!(s_a[0].data, s_b[0].data, "target_clause leaked into input slots!");
    }

    #[test]
    fn m110_conditioning_dropout_is_finite() {
        let dev = Device::flex();
        let mut voc_cfg = neuroaxis_grounding::TextVocoderConfig::tiny_for_test();
        voc_cfg.block_size = 8;
        voc_cfg.max_seq_len = 24;
        let voc = TextVocoder::new(&voc_cfg, &dev);
        let masks = VocoderBucketMasks::new(8, 0, &dev);
        let bs = 2usize;
        let seq_t = Tensor::<2, Int>::from_data(
            TensorData::new(vec![BPE_MASK_ID as i32; bs * 8], [bs, 8]),
            &dev,
        );
        let slots_t = Tensor::<3>::zeros([bs, voc_cfg.max_slots, voc_cfg.slot_dim], &dev);
        let smask_t = Tensor::<2>::zeros([bs, voc_cfg.max_slots], &dev);
        let cond_t = Tensor::<2>::zeros([bs, VOCODER_COND_DIM], &dev);
        let ck_t = Tensor::<3>::zeros([bs, voc_cfg.max_copy_slots, voc_cfg.slot_dim], &dev);
        let cmask_t = Tensor::<2>::zeros([bs, voc_cfg.max_copy_slots], &dev);
        let (h_blk, cg, cs) = voc.forward_block_backbone_cached(
            seq_t,
            &masks,
            slots_t,
            smask_t,
            cond_t,
            ck_t,
            cmask_t,
            &[0.5, 1.0],
        );
        let hv = h_blk.into_data().convert::<f32>().try_to_vec::<f32>().expect("h");
        let cgv = cg.into_data().convert::<f32>().try_to_vec::<f32>().expect("cg");
        let csv = cs.into_data().convert::<f32>().try_to_vec::<f32>().expect("cs");
        assert!(hv.iter().all(|v| v.is_finite()), "NaN/Inf in h_blk under p_uncond");
        assert!(cgv.iter().all(|v| v.is_finite()), "NaN/Inf in copy_gate under p_uncond");
        assert!(csv.iter().all(|v| v.is_finite()), "NaN/Inf in copy_slot under p_uncond");
    }
}

// =============================================================================
// M110 — Childhood-Scale Inverted-Comprehension Thought-to-Speech Trainer
// =============================================================================

#[derive(Debug, Clone, serde::Deserialize)]
struct ChildhoodClauseRow {
    #[serde(default)]
    lang: String,
    #[serde(default)]
    #[allow(dead_code)]
    source: String,
    #[serde(default)]
    user_text: String,
    #[serde(default)]
    prev_clause: String,
    #[serde(default)]
    target_clause: String,
    #[serde(default)]
    frame_terms: Vec<String>,
    #[serde(default)]
    copy_spans: Vec<String>,
    #[serde(default)]
    intent_id: usize,
}

fn childhood_lang_id(lang: &str) -> usize {
    match lang {
        "en" => VOCODER_LANG_EN,
        "pt" => VOCODER_LANG_PT,
        "es" => neuroaxis_grounding::VOCODER_LANG_ES,
        "de" => neuroaxis_grounding::VOCODER_LANG_DE,
        _ => VOCODER_LANG_OTHER,
    }
}

/// Builds `QuantizedSlots` strictly from `(user_text, prev_clause, unordered frame_terms)`.
///
/// **Zero target-text leak invariant:** `target_clause` is NEVER passed to `ctx_enc` or `ws_model`.
#[allow(clippy::too_many_arguments)]
fn build_inverted_comprehension_slots_batch<'a, F>(
    rows: &[ChildhoodClauseRow],
    ctx_enc: &ContextualTextEncoder,
    lookup: F,
    ws_model: &WorkspaceModel,
    dim: usize,
    frame_drop_prob: f32,
    seed: u64,
    device: &Device,
) -> Result<Vec<QuantizedSlots>, WorkspaceError>
where
    F: Fn(&str) -> Option<&'a [f32]>,
{
    if rows.is_empty() {
        return Ok(Vec::new());
    }
    let infer_dev = device.clone().without_autodiff();
    let mut rng = seed ^ 0x110C_A057;
    let mut query_texts: Vec<String> = Vec::with_capacity(rows.len() * 3);
    let mut row_ranges: Vec<(usize, usize)> = Vec::with_capacity(rows.len());

    for r in rows {
        let start = query_texts.len();
        if !r.user_text.trim().is_empty() {
            query_texts.push(r.user_text.trim().to_string());
        }
        if !r.prev_clause.trim().is_empty() {
            query_texts.push(r.prev_clause.trim().to_string());
        }
        let drop_u = ((splitmix64_next(&mut rng) >> 33) as f32) / (u32::MAX as f32);
        if drop_u >= frame_drop_prob {
            for t in r.frame_terms.iter().take(3) {
                let tt = t.trim();
                if !tt.is_empty() {
                    query_texts.push(tt.to_string());
                }
            }
        }
        row_ranges.push((start, query_texts.len()));
    }

    // Encode in sub-batches of 512 to keep peak GPU/CPU memory flat.
    let mut encoded: Vec<Vec<f32>> = Vec::with_capacity(query_texts.len());
    for chunk in query_texts.chunks(512) {
        let part = ctx_enc
            .encode_sentences_with_lookup(chunk, &lookup, &infer_dev)
            .map_err(|e| WorkspaceError::Store(format!("M110 ctx_enc encode failed: {e}")))?;
        encoded.extend(part);
    }

    let mut explicit_lists: Vec<Vec<Vec<f32>>> = Vec::with_capacity(rows.len());
    for (start, end) in row_ranges {
        let mut anchors: Vec<Vec<f32>> = Vec::with_capacity(8);
        for v in encoded[start..end].iter().take(8) {
            if v.len() == dim && l2_norm(v) > 1e-6 {
                anchors.push(l2_normalize(v));
            }
        }
        if anchors.is_empty() {
            anchors.push(vec![0.0f32; dim]);
        }
        explicit_lists.push(anchors);
    }
    drop(encoded);
    drop(query_texts);

    let items: Vec<(&str, Option<&[Vec<f32>]>)> = explicit_lists
        .iter()
        .map(|v| ("", Some(v.as_slice())))
        .collect();
    let raw_slots =
        build_vocoder_slots_batch(&items, ctx_enc, lookup, ws_model, dim, &infer_dev)?;
    Ok(raw_slots
        .iter()
        .map(|row| QuantizedSlots::from_vecs(row, VOCODER_MAX_SLOTS, dim))
        .collect())
}

fn load_childhood_jsonl_rows(
    path: &Path,
    lang: &str,
    max_rows: usize,
) -> Vec<ChildhoodClauseRow> {
    let Ok(file) = File::open(path) else {
        return Vec::new();
    };
    let reader = BufReader::new(file);
    let mut out = Vec::new();
    for line in reader.lines().map_while(Result::ok) {
        if out.len() >= max_rows {
            break;
        }
        if let Ok(mut row) = serde_json::from_str::<ChildhoodClauseRow>(&line) {
            if !row.target_clause.trim().is_empty() {
                if row.lang.is_empty() {
                    row.lang = lang.to_string();
                }
                out.push(row);
            }
        }
    }
    out
}

fn train_text_vocoder_childhood(
    memory: &AssociativeMemory,
    ckpt_dir: &Path,
    cfg: &TextVocoderTrainConfig,
    device: &Device,
) -> Result<TextVocoderTrainReport, WorkspaceError> {
    let t0 = Instant::now();
    let train_dev = device.clone().autodiff();
    let infer_dev = device.clone().without_autodiff();
    let corpus_dir = cfg
        .childhood_corpus_dir
        .as_deref()
        .ok_or_else(|| WorkspaceError::Store("missing childhood_corpus_dir".to_string()))?;

    // 1. Load frozen encoders (`ContextualTextEncoder` + `WorkspaceModel Core v3`).
    let ctx_path = ckpt_dir.join(format!("contextual_text_{}d.bpk", cfg.dim));
    let ctx_enc = ContextualTextEncoder::new(&ContextualTextConfig::for_dim(cfg.dim), &infer_dev)
        .load_checkpoint(&ctx_path)
        .map_err(|e| WorkspaceError::Store(format!("failed loading ContextualTextEncoder: {e}")))?;
    let ws_v3_path = ckpt_dir.join(format!("workspace_jepa_v3_{}d.bpk", cfg.dim));
    let ws_model = WorkspaceModel::new(&WorkspaceConfig::core_v3(cfg.dim), &infer_dev)
        .load_checkpoint(&ws_v3_path)?;

    // 2. Reuse existing BPE (`vocab_size = 16_384`).
    let bpe_path = ckpt_dir.join("text_vocoder_bpe.json");
    let bpe = ByteBpeTokenizer::load_json(&bpe_path)
        .map_err(|e| WorkspaceError::Store(format!("failed loading BPE {}: {e}", bpe_path.display())))?;

    // 3. Load balanced childhood train rows & held-out val rows across EN/PT/ES/DE.
    let approx_clauses_per_lang = (cfg.max_tokens_per_lang / 14).max(1_000);
    let mut per_lang_rows: Vec<Vec<ChildhoodClauseRow>> = Vec::new();
    let mut val_rows_all: Vec<ChildhoodClauseRow> = Vec::new();
    let mut total_rows_loaded = 0usize;
    for lang in ["en", "pt", "es", "de"] {
        let tr_path = corpus_dir.join(format!("{lang}.jsonl"));
        let mut tr = load_childhood_jsonl_rows(&tr_path, lang, approx_clauses_per_lang);
        deterministic_shuffle(&mut tr, cfg.seed ^ (childhood_lang_id(lang) as u64 * 7919));
        let va_path = corpus_dir.join(format!("val_{lang}.jsonl"));
        let va = load_childhood_jsonl_rows(&va_path, lang, 128);
        println!(
            "[M110 Data] {lang}: train_clauses={} val_clauses={}",
            tr.len(),
            va.len()
        );
        total_rows_loaded += tr.len();
        per_lang_rows.push(tr);
        val_rows_all.extend(va);
    }
    if total_rows_loaded < cfg.batch_size {
        return Err(WorkspaceError::Store(format!(
            "insufficient M110 childhood clauses ({total_rows_loaded}) in {}",
            corpus_dir.display()
        )));
    }

    // Interleave languages evenly so every streaming chunk is balanced EN/PT/ES/DE.
    let mut interleaved: Vec<ChildhoodClauseRow> = Vec::with_capacity(total_rows_loaded);
    let max_len = per_lang_rows.iter().map(Vec::len).max().unwrap_or(0);
    for i in 0..max_len {
        for lang_vec in &per_lang_rows {
            if let Some(r) = lang_vec.get(i) {
                interleaved.push(r.clone());
            }
        }
    }
    drop(per_lang_rows);

    // Load grounded bilingual + multi-relation Plane-3 copy docs (mixed ~10% per chunk).
    let (blocked_utts, blocked_subjects) = crate::dialogue_bench::dialogue_eval_dedup_terms();
    let mut gnd_docs = build_grounded_bilingual_and_copy_docs(memory, cfg.dim, 6_000, cfg.seed);
    for (lang, lang_id, cap) in [("en", VOCODER_LANG_EN, 1_500usize), ("pt", VOCODER_LANG_PT, 1_500usize)] {
        let (mr, _) = build_multirel_adapter_docs(memory, cfg.dim, lang, lang_id, cap, cfg.seed, &blocked_subjects);
        gnd_docs.extend(mr);
    }
    let m124_frame_docs = build_m111_disjoint_frame_docs(cfg.dim, 1_000, cfg.seed ^ 0x111F_0001)?;
    gnd_docs.extend(m124_frame_docs);
    let _ = blocked_utts;
    deterministic_shuffle(&mut gnd_docs, cfg.seed ^ 0x6401);
    let word_lookup = build_word_embedding_lookup(memory);
    let lookup_fn = |w: &str| word_lookup.get(w).map(Vec::as_slice);
    let empty_lookup = |_w: &str| None::<&[f32]>;

    // Pre-encode held-out validation set (STRICT zero-target-leak response-conditioned).
    let val_slot_bank = build_inverted_comprehension_slots_batch(
        &val_rows_all,
        &ctx_enc,
        empty_lookup,
        &ws_model,
        cfg.dim,
        1.0, // frame_drop_prob = 1.0 -> pure response-conditioned zero-target-leak val!
        cfg.seed ^ 0x7A11,
        &infer_dev,
    )?;

    let blk = cfg.block_size.clamp(4, 16);
    let n_buckets = cfg.max_blocks.clamp(1, 4);
    let train_max_seq_len = n_buckets * blk;
    let mut val_buckets: Vec<Vec<VocoderBlockSample>> = (0..n_buckets).map(|_| Vec::new()).collect();
    for (di, r) in val_rows_all.iter().enumerate() {
        let mut ids = bpe.encode(&r.target_clause);
        ids.push(BPE_EOS_ID);
        ids.truncate(train_max_seq_len);
        let nb = ids.len().div_ceil(blk).min(n_buckets);
        let cond = build_vocoder_cond_vec(
            childhood_lang_id(&r.lang),
            r.intent_id,
            0.1,
            0.25,
            0.0,
            0.15,
            0.35,
            0.0,
            0.18,
        );
        for (bi, bkt) in val_buckets.iter_mut().enumerate().take(nb) {
            let pref_len = bi * blk;
            let prefix = ids[..pref_len].to_vec();
            let mut target_block = vec![BPE_PAD_ID; blk];
            let end = (pref_len + blk).min(ids.len());
            target_block[..end - pref_len].copy_from_slice(&ids[pref_len..end]);
            bkt.push(VocoderBlockSample {
                prefix,
                target_block,
                slots_idx: di,
                cond,
                copy_keys_idx: None,
                n_copy: 0,
                is_grounded: false,
            });
        }
    }

    // 4. Initialize or warm-start `TextVocoder`.
    let mut voc_cfg = cfg.profile.config_for_dim(cfg.dim);
    voc_cfg.vocab_size = bpe.vocab_size();
    voc_cfg.block_size = blk;
    voc_cfg.training_mode = Some("childhood_m110".to_string());
    let ckpt_path = cfg
        .out_ckpt
        .clone()
        .unwrap_or_else(|| ckpt_dir.join(format!("text_vocoder_{}d.bpk", cfg.dim)));
    let warm_src = cfg
        .warm_start_ckpt
        .clone()
        .unwrap_or_else(|| ckpt_dir.join(format!("text_vocoder_{}d.bpk", cfg.dim)));

    if cfg.warm_start && warm_src.is_file() {
        if let Some(existing) = neuroaxis_grounding::TextVocoderConfig::load_meta_for_ckpt(&warm_src) {
            voc_cfg
                .validate_warm_start_compat(&existing)
                .map_err(|e| WorkspaceError::Store(e.to_string()))?;
        }
    }
    let mut vocoder = TextVocoder::new(&voc_cfg, &train_dev);
    if cfg.warm_start && warm_src.is_file() {
        match vocoder.clone().load_checkpoint(&warm_src) {
            Ok(loaded) => {
                vocoder = loaded;
                println!("[M110 Model] warm-started from {}", warm_src.display());
            }
            Err(e) => {
                println!("[M110 Model] warm-start skipped ({e}); training from fresh init");
            }
        }
    }
    let param_count = vocoder.param_count();
    let p_uncond = cfg.p_uncond.clamp(0.0, 0.5);
    let bs = cfg.batch_size.max(8);
    let chunk_size = cfg.chunk_clauses.clamp(4_096, 65_536);
    let n_chunks = interleaved.len().div_ceil(chunk_size);
    let start_ci = cfg.start_chunk.min(n_chunks);
    let end_ci = if cfg.probe_only {
        (start_ci + 1).min(n_chunks)
    } else {
        cfg.max_chunks
            .map(|m| start_ci.saturating_add(m).min(n_chunks))
            .unwrap_or(n_chunks)
    };
    let active_chunks = end_ci.saturating_sub(start_ci).max(1);
    let total_chunks = active_chunks * cfg.epochs.max(1);
    let est_steps_per_chunk = (chunk_size * 2) / bs;
    let est_total_steps = (total_chunks * est_steps_per_chunk).max(1);
    let warmup_steps = ((est_total_steps * 4) / 100).max(1);

    println!(
        "[M110 Model] profile={} params={} ({:.2} MiB) blk={} max_blk={} p_uncond={:.2} clauses={} chunks={}..{}/{} ({}x{}) bs={} lr={:.1e} optim={}",
        cfg.profile.as_str(),
        param_count,
        (param_count as f64) * 4.0 / (1024.0 * 1024.0),
        blk,
        n_buckets,
        p_uncond,
        interleaved.len(),
        start_ci,
        end_ci,
        n_chunks,
        active_chunks,
        cfg.epochs.max(1),
        bs,
        cfg.lr,
        cfg.optimizer.as_str()
    );

    let mut opt = cfg
        .optimizer
        .init_optimizer(1.0e-2, Some(GradientClippingConfig::Norm(1.0)));
    let bucket_masks: Vec<VocoderBucketMasks> = (0..n_buckets)
        .map(|bi| VocoderBucketMasks::new(bi * blk + blk, bi * blk, &train_dev))
        .collect();

    let mut rng = cfg.seed ^ 0x110D_1FF0;
    let mut global_step = 0usize;
    let mut total_blocks_seen = 0usize;
    let mut total_copy_blocks = 0usize;
    let mut total_bpe_tokens = 0usize;
    let mut final_loss = 0.0f32;
    let mut final_mdlm_loss = 0.0f32;
    let mut final_copy_loss = 0.0f32;
    let mut best_val_mdlm = f32::INFINITY;
    let mut gnd_cursor = 0usize;
    let mut chunk_global_idx = 0usize;

    let eval_interval = (total_chunks / 6).max(1);

    for ep in 0..cfg.epochs.max(1) {
        for ci in start_ci..end_ci {
            chunk_global_idx += 1;
            let ch_t0 = Instant::now();
            let start = ci * chunk_size;
            let end = (start + chunk_size).min(interleaved.len());
            let ch_rows = &interleaved[start..end];

            // Build inverted-comprehension slots for this chunk (ZERO target_clause leak!).
            let mut slot_bank = build_inverted_comprehension_slots_batch(
                ch_rows,
                &ctx_enc,
                empty_lookup,
                &ws_model,
                cfg.dim,
                0.25, // drop frame_terms 25% of the time so model generalizes to pure dialogue!
                cfg.seed.wrapping_add(chunk_global_idx as u64 * 997),
                &infer_dev,
            )?;

            // Mix ~10% grounded bilingual + multi-relation copy docs for Plane-3 retention.
            let gnd_take = (ch_rows.len() / 10).min(gnd_docs.len()).min(2_500);
            let mut ch_gnd: Vec<RawVocoderDoc> = Vec::with_capacity(gnd_take);
            for _ in 0..gnd_take {
                ch_gnd.push(gnd_docs[gnd_cursor % gnd_docs.len()].clone());
                gnd_cursor = gnd_cursor.wrapping_add(1);
            }
            let gnd_base_slot = slot_bank.len();
            let mut copy_bank: Vec<QuantizedSlots> = Vec::new();
            let mut gnd_copy_idx: Vec<Option<usize>> = vec![None; ch_gnd.len()];
            if !ch_gnd.is_empty() {
                let gnd_cues: Vec<String> = ch_gnd
                    .iter()
                    .map(|d| {
                        if d.explicit_slots.is_none() && d.is_grounded {
                            if !d.copy_spans.is_empty() {
                                d.copy_spans.join(" ")
                            } else {
                                "hello greeting feeling today".to_string()
                            }
                        } else {
                            d.text.clone()
                        }
                    })
                    .collect();
                let gnd_slot_inputs: Vec<(&str, Option<&[Vec<f32>]>)> = ch_gnd
                    .iter()
                    .zip(gnd_cues.iter())
                    .map(|(d, cue)| (cue.as_str(), d.explicit_slots.as_deref()))
                    .collect();
                let raw_g = build_vocoder_slots_batch(
                    &gnd_slot_inputs,
                    &ctx_enc,
                    lookup_fn,
                    &ws_model,
                    cfg.dim,
                    &infer_dev,
                )?;
                for row in &raw_g {
                    slot_bank.push(QuantizedSlots::from_vecs(row, VOCODER_MAX_SLOTS, cfg.dim));
                }
                let mut span_texts: Vec<String> = Vec::new();
                let mut span_owners: Vec<(usize, usize)> = Vec::new();
                for (gi, d) in ch_gnd.iter().enumerate() {
                    if !d.copy_spans.is_empty() {
                        let cnt = d.copy_spans.len().min(BPE_MAX_COPY_SLOTS);
                        span_owners.push((gi, cnt));
                        for sp in d.copy_spans.iter().take(cnt) {
                            span_texts.push(sp.clone());
                        }
                    }
                }
                if !span_texts.is_empty() {
                    let svecs = ctx_enc
                        .encode_sentences_with_lookup(&span_texts, lookup_fn, &infer_dev)
                        .map_err(|e| WorkspaceError::Store(e.to_string()))?;
                    let mut cur = 0usize;
                    for (gi, cnt) in span_owners {
                        let sl: Vec<Vec<f32>> = svecs[cur..cur + cnt]
                            .iter()
                            .map(|v| l2_normalize(v))
                            .collect();
                        cur += cnt;
                        gnd_copy_idx[gi] = Some(copy_bank.len());
                        copy_bank.push(QuantizedSlots::from_vecs(&sl, VOCODER_MAX_COPY_SLOTS, cfg.dim));
                    }
                }
            }

            // Encode copy spans for childhood rows that have user/prev overlap spans.
            let mut ch_copy_idx: Vec<Option<usize>> = vec![None; ch_rows.len()];
            let mut ch_span_texts: Vec<String> = Vec::new();
            let mut ch_span_owners: Vec<(usize, usize)> = Vec::new();
            for (ri, r) in ch_rows.iter().enumerate() {
                if !r.copy_spans.is_empty() {
                    let cnt = r.copy_spans.len().min(BPE_MAX_COPY_SLOTS);
                    ch_span_owners.push((ri, cnt));
                    for sp in r.copy_spans.iter().take(cnt) {
                        ch_span_texts.push(sp.clone());
                    }
                }
            }
            for owner_chunk in ch_span_owners.chunks(256) {
                let mut batch_texts = Vec::new();
                for &(ri, cnt) in owner_chunk {
                    for sp in ch_rows[ri].copy_spans.iter().take(cnt) {
                        batch_texts.push(sp.clone());
                    }
                }
                if batch_texts.is_empty() {
                    continue;
                }
                let svecs = ctx_enc
                    .encode_sentences_with_lookup(&batch_texts, empty_lookup, &infer_dev)
                    .map_err(|e| WorkspaceError::Store(e.to_string()))?;
                let mut cur = 0usize;
                for &(ri, cnt) in owner_chunk {
                    let sl: Vec<Vec<f32>> = svecs[cur..cur + cnt]
                        .iter()
                        .map(|v| l2_normalize(v))
                        .collect();
                    cur += cnt;
                    ch_copy_idx[ri] = Some(copy_bank.len());
                    copy_bank.push(QuantizedSlots::from_vecs(&sl, VOCODER_MAX_COPY_SLOTS, cfg.dim));
                }
            }
            drop(ch_span_texts);

            // Slice chunk rows into block buckets (b0..b{n_buckets}).
            let mut buckets: Vec<Vec<VocoderBlockSample>> =
                (0..n_buckets).map(|_| Vec::new()).collect();
            for (ri, r) in ch_rows.iter().enumerate() {
                let mut ids = if r.copy_spans.is_empty() {
                    bpe.encode(&r.target_clause)
                } else {
                    bpe.encode_with_copy_spans(&r.target_clause, &r.copy_spans)
                };
                ids.push(BPE_EOS_ID);
                ids.truncate(train_max_seq_len);
                total_bpe_tokens += ids.len();
                let nb = ids.len().div_ceil(blk).min(n_buckets);
                let cond = build_vocoder_cond_vec(
                    childhood_lang_id(&r.lang),
                    r.intent_id,
                    0.1,
                    0.25,
                    0.0,
                    0.15,
                    0.35,
                    0.0,
                    0.18,
                );
                for (bi, bkt) in buckets.iter_mut().enumerate().take(nb) {
                    let pref_len = bi * blk;
                    let prefix = ids[..pref_len].to_vec();
                    let mut target_block = vec![BPE_PAD_ID; blk];
                    let end_p = (pref_len + blk).min(ids.len());
                    let mut has_copy = false;
                    for (k, &tk) in ids[pref_len..end_p].iter().enumerate() {
                        target_block[k] = tk;
                        if tk >= BPE_COPY_BASE_ID
                            && tk < BPE_COPY_BASE_ID + (BPE_MAX_COPY_SLOTS as u16)
                        {
                            has_copy = true;
                        }
                    }
                    if has_copy {
                        total_copy_blocks += 1;
                    }
                    bkt.push(VocoderBlockSample {
                        prefix,
                        target_block,
                        slots_idx: ri,
                        cond,
                        copy_keys_idx: ch_copy_idx[ri],
                        n_copy: r.copy_spans.len().min(BPE_MAX_COPY_SLOTS) as u8,
                        is_grounded: false,
                    });
                }
            }
            for (gi, d) in ch_gnd.iter().enumerate() {
                let mut ids = bpe.encode_with_copy_spans(&d.text, &d.copy_spans);
                ids.push(BPE_EOS_ID);
                ids.truncate(train_max_seq_len);
                let nb = ids.len().div_ceil(blk).min(n_buckets);
                for (bi, bkt) in buckets.iter_mut().enumerate().take(nb) {
                    let pref_len = bi * blk;
                    let prefix = ids[..pref_len].to_vec();
                    let mut target_block = vec![BPE_PAD_ID; blk];
                    let end_p = (pref_len + blk).min(ids.len());
                    let mut has_copy = false;
                    for (k, &tk) in ids[pref_len..end_p].iter().enumerate() {
                        target_block[k] = tk;
                        if tk >= BPE_COPY_BASE_ID
                            && tk < BPE_COPY_BASE_ID + (BPE_MAX_COPY_SLOTS as u16)
                        {
                            has_copy = true;
                        }
                    }
                    if has_copy {
                        total_copy_blocks += 1;
                    }
                    bkt.push(VocoderBlockSample {
                        prefix,
                        target_block,
                        slots_idx: gnd_base_slot + gi,
                        cond: d.cond,
                        copy_keys_idx: gnd_copy_idx[gi],
                        n_copy: d.copy_spans.len().min(BPE_MAX_COPY_SLOTS) as u8,
                        is_grounded: true,
                    });
                }
            }

            let ch_blocks: usize = buckets.iter().map(Vec::len).sum();
            total_blocks_seen += ch_blocks;

            for (bi, bkt) in buckets.iter_mut().enumerate() {
                deterministic_shuffle(bkt, cfg.seed.wrapping_add(chunk_global_idx as u64 * 9973 + bi as u64));
            }
            let mut schedule: Vec<(usize, usize)> = Vec::new();
            for (bi, bkt) in buckets.iter().enumerate() {
                let nb = bkt.len() / bs;
                for k in 0..nb {
                    schedule.push((bi, k * bs));
                }
            }
            deterministic_shuffle(&mut schedule, cfg.seed.wrapping_add(chunk_global_idx as u64 * 4099));

            let mut loss_sum = 0.0f32;
            let mut mdlm_sum = 0.0f32;
            let mut copy_sum = 0.0f32;
            let mut step_cnt = 0usize;

            let buckets_ref = &buckets;
            let slot_bank_ref = &slot_bank;
            let copy_bank_ref = &copy_bank;
            let schedule_ref = &schedule;
            let dim = cfg.dim;
            let mut ch_err: Option<WorkspaceError> = None;
            let (next_vocoder, next_rng) = std::thread::scope(|s| {
                let mut vocoder = vocoder;
                let mut loss_acc = Tensor::<1>::zeros([1], &train_dev).cast(FloatDType::F32);
                let mut mdlm_acc = Tensor::<1>::zeros([1], &train_dev).cast(FloatDType::F32);
                let mut copy_acc = Tensor::<1>::zeros([1], &train_dev).cast(FloatDType::F32);
                let mut acc_steps = 0usize;
                let (tx, rx) = std::sync::mpsc::sync_channel::<PreparedVocoderBatch>(4);
                let producer = s.spawn(move || {
                    let mut worker_rng = rng;
                    let mut valid_positions = Vec::with_capacity(blk);
                    for &(bi, off) in schedule_ref {
                        let batch = prepare_vocoder_batch(
                            bi,
                            &buckets_ref[bi][off..off + bs],
                            slot_bank_ref,
                            copy_bank_ref,
                            blk,
                            dim,
                            p_uncond,
                            &mut worker_rng,
                            &mut valid_positions,
                        );
                        if tx.send(batch).is_err() {
                            break;
                        }
                    }
                    worker_rng
                });

                while let Ok(batch) = rx.recv() {
                    global_step += 1;
                    let lr = if global_step <= warmup_steps {
                        cfg.lr * (global_step as f64 / warmup_steps as f64)
                    } else {
                        let prog = (global_step - warmup_steps) as f64
                            / (est_total_steps.saturating_sub(warmup_steps).max(1)) as f64;
                        let prog = prog.clamp(0.0, 1.0);
                        let min_lr = cfg.lr * 0.05;
                        min_lr + 0.5 * (cfg.lr - min_lr) * (1.0 + (std::f64::consts::PI * prog).cos())
                    };

                    if batch.n_masked == 0 {
                        continue;
                    }

                    let seq_t = Tensor::<2, Int>::from_data(
                        TensorData::new(batch.seq_i32, [bs, batch.total_len]),
                        &train_dev,
                    );
                    let slots_t = Tensor::<3>::from_data(
                        TensorData::new(batch.s_flat, [bs, VOCODER_MAX_SLOTS, dim]),
                        &train_dev,
                    );
                    let smask_t = Tensor::<2>::from_data(
                        TensorData::new(batch.s_mask, [bs, VOCODER_MAX_SLOTS]),
                        &train_dev,
                    );
                    let cond_t = Tensor::<2>::from_data(
                        TensorData::new(batch.c_flat, [bs, VOCODER_COND_DIM]),
                        &train_dev,
                    );
                    let ck_t = Tensor::<3>::from_data(
                        TensorData::new(batch.ck_flat, [bs, VOCODER_MAX_COPY_SLOTS, dim]),
                        &train_dev,
                    );
                    let cmask_t = Tensor::<2>::from_data(
                        TensorData::new(batch.ck_mask, [bs, VOCODER_MAX_COPY_SLOTS]),
                        &train_dev,
                    );

                    let (h_blk, cg_logits, cs_logits) = vocoder.forward_block_backbone_cached(
                        seq_t,
                        &bucket_masks[batch.bi],
                        slots_t,
                        smask_t,
                        cond_t,
                        ck_t,
                        cmask_t,
                        &batch.noise_t_vals,
                    );

                    let n_tok = bs * blk;
                    let d_model = voc_cfg.d_model;
                    let idx_t = Tensor::<1, Int>::from_data(
                        TensorData::new(batch.masked_idx, [batch.padded_m]),
                        &train_dev,
                    );
                    let h_sel = h_blk.reshape([n_tok, d_model]).select(0, idx_t);
                    let v_sel = vocoder.forward_lm_head_2d(h_sel).cast(FloatDType::F32);
                    let tgt_t = Tensor::<2, Int>::from_data(
                        TensorData::new(batch.masked_tgt, [batch.padded_m, 1]),
                        &train_dev,
                    );
                    let nll = sparse_cross_entropy_nll(v_sel, tgt_t);
                    let mw_t = Tensor::<1>::from_data(
                        TensorData::new(batch.masked_w, [batch.padded_m]),
                        &train_dev,
                    )
                    .cast(FloatDType::F32);
                    let l_mdlm = (nll * mw_t).sum().div_scalar(batch.total_masked_w.max(1.0));

                    let cg_flat = cg_logits.reshape([n_tok]).cast(FloatDType::F32);
                    let cg_tgt_t = Tensor::<1>::from_data(
                        TensorData::new(batch.copy_gate_tgt, [n_tok]),
                        &train_dev,
                    )
                    .cast(FloatDType::F32);
                    let bce = activation::relu(cg_flat.clone())
                        - cg_flat.clone() * cg_tgt_t
                        + (cg_flat.abs().neg().exp() + 1.0).log();
                    let vm_t = Tensor::<1>::from_data(
                        TensorData::new(batch.valid_mask_f, [n_tok]),
                        &train_dev,
                    )
                    .cast(FloatDType::F32);
                    let l_copy_gate = (bce * vm_t).sum().div_scalar(batch.valid_cnt);

                    let l_copy = if batch.total_copy_pos > 0.5 {
                        let cs_flat = cs_logits
                            .reshape([n_tok, VOCODER_MAX_COPY_SLOTS])
                            .cast(FloatDType::F32);
                        let cs_lp = activation::log_softmax(cs_flat, 1);
                        let cs_tgt_t = Tensor::<2, Int>::from_data(
                            TensorData::new(batch.copy_slot_tgt, [n_tok, 1]),
                            &train_dev,
                        );
                        let cs_nll = -cs_lp.gather(1, cs_tgt_t).reshape([n_tok]);
                        let csw_t = Tensor::<1>::from_data(
                            TensorData::new(batch.copy_slot_w, [n_tok]),
                            &train_dev,
                        )
                        .cast(FloatDType::F32);
                        let l_copy_slot = (cs_nll * csw_t).sum().div_scalar(batch.total_copy_pos);
                        l_copy_gate.mul_scalar(0.35) + l_copy_slot.mul_scalar(0.50)
                    } else {
                        l_copy_gate.mul_scalar(0.35)
                    };

                    let total_loss = l_mdlm.clone() + l_copy.clone();
                    loss_acc = loss_acc + total_loss.clone().detach();
                    mdlm_acc = mdlm_acc + l_mdlm.detach();
                    copy_acc = copy_acc + l_copy.detach();
                    acc_steps += 1;
                    step_cnt += 1;

                    let mut grads = total_loss.backward();
                    let gp = GradientsParams::from_module(&mut grads, &vocoder);
                    vocoder = opt.step(lr, vocoder, gp);

                    if acc_steps >= 64 {
                        let packed = Tensor::cat(vec![loss_acc, mdlm_acc, copy_acc], 0)
                            .into_data()
                            .convert::<f32>()
                            .try_to_vec::<f32>()
                            .unwrap_or_default();
                        let l_chunk = packed.first().copied().unwrap_or(f32::NAN);
                        if !l_chunk.is_finite() {
                            ch_err = Some(WorkspaceError::Store(format!(
                                "non-finite loss ({l_chunk}) in M110 chunk {chunk_global_idx} step {step_cnt}"
                            )));
                            drop(rx);
                            return (vocoder, producer.join().unwrap_or(rng));
                        }
                        loss_sum += l_chunk;
                        mdlm_sum += packed.get(1).copied().unwrap_or(0.0);
                        copy_sum += packed.get(2).copied().unwrap_or(0.0);
                        loss_acc = Tensor::<1>::zeros([1], &train_dev).cast(FloatDType::F32);
                        mdlm_acc = Tensor::<1>::zeros([1], &train_dev).cast(FloatDType::F32);
                        copy_acc = Tensor::<1>::zeros([1], &train_dev).cast(FloatDType::F32);
                        acc_steps = 0;
                    }
                }
                if acc_steps > 0 && ch_err.is_none() {
                    let packed = Tensor::cat(vec![loss_acc, mdlm_acc, copy_acc], 0)
                        .into_data()
                        .convert::<f32>()
                        .try_to_vec::<f32>()
                        .unwrap_or_default();
                    let l_chunk = packed.first().copied().unwrap_or(f32::NAN);
                    if !l_chunk.is_finite() {
                        ch_err = Some(WorkspaceError::Store(format!(
                            "non-finite loss ({l_chunk}) in M110 chunk {chunk_global_idx}"
                        )));
                    } else {
                        loss_sum += l_chunk;
                        mdlm_sum += packed.get(1).copied().unwrap_or(0.0);
                        copy_sum += packed.get(2).copied().unwrap_or(0.0);
                    }
                }
                (vocoder, producer.join().unwrap_or(rng))
            });
            vocoder = next_vocoder;
            rng = next_rng;
            if let Some(err) = ch_err {
                return Err(err);
            }
            let denom = step_cnt.max(1) as f32;
            final_loss = loss_sum / denom;
            final_mdlm_loss = mdlm_sum / denom;
            final_copy_loss = copy_sum / denom;

            // Periodic held-out zero-target-leak validation & atomic best checkpoint save.
            let should_eval = chunk_global_idx == 1
                || chunk_global_idx == total_chunks
                || chunk_global_idx.is_multiple_of(eval_interval);
            let mut val_note = String::new();
            if should_eval {
                let eval_voc = vocoder.valid();
                let mut v_ls = 0.0f32;
                let mut v_ws = 0.0f32;
                let mut vrng = cfg.seed ^ 0x110E_5757;
                for (vbi, vbkt) in val_buckets.iter().enumerate() {
                    let vpref = vbi * blk;
                    let vtot = vpref + blk;
                    for vslice in vbkt.chunks(32) {
                        let vbs = vslice.len();
                        let mut vseq = Vec::with_capacity(vbs * vtot);
                        let mut vtgt = Vec::with_capacity(vbs * blk);
                        let mut vw = vec![0.0f32; vbs * blk];
                        let mut vnt = Vec::with_capacity(vbs);
                        let mut vsf = Vec::with_capacity(vbs * VOCODER_MAX_SLOTS * cfg.dim);
                        let mut vsm = Vec::with_capacity(vbs * VOCODER_MAX_SLOTS);
                        let mut vcf = Vec::with_capacity(vbs * VOCODER_COND_DIM);
                        let vckf = vec![0.0f32; vbs * VOCODER_MAX_COPY_SLOTS * cfg.dim];
                        let vckm = vec![0.0f32; vbs * VOCODER_MAX_COPY_SLOTS];
                        for (row, samp) in vslice.iter().enumerate() {
                            let u = ((splitmix64_next(&mut vrng) >> 33) as f32) / (u32::MAX as f32);
                            let t = 0.15 + 0.85 * u;
                            vnt.push(t);
                            for &pid in &samp.prefix {
                                vseq.push(pid as i32);
                            }
                            for (pos, &tk) in samp.target_block.iter().enumerate() {
                                vtgt.push(tk as i32);
                                let pd = ((splitmix64_next(&mut vrng) >> 33) as f32) / (u32::MAX as f32);
                                if pd < t {
                                    vseq.push(BPE_MASK_ID as i32);
                                    if tk != BPE_PAD_ID {
                                        vw[row * blk + pos] = 1.0;
                                    }
                                } else {
                                    vseq.push(tk as i32);
                                }
                            }
                            val_slot_bank[samp.slots_idx].dequantize_into(
                                VOCODER_MAX_SLOTS,
                                cfg.dim,
                                &mut vsf,
                                &mut vsm,
                            );
                            vcf.extend_from_slice(&samp.cond);
                        }
                        let mut vmi = Vec::new();
                        let mut vmt = Vec::new();
                        for (idx, &w) in vw.iter().enumerate() {
                            if w > 0.0 {
                                vmi.push(idx as i32);
                                vmt.push(vtgt[idx]);
                            }
                        }
                        if vmi.is_empty() {
                            continue;
                        }
                        let (h_blk, _, _) = eval_voc.forward_block_backbone(
                            Tensor::<2, Int>::from_data(TensorData::new(vseq, [vbs, vtot]), &infer_dev),
                            vpref,
                            Tensor::<3>::from_data(TensorData::new(vsf, [vbs, VOCODER_MAX_SLOTS, cfg.dim]), &infer_dev),
                            Tensor::<2>::from_data(TensorData::new(vsm, [vbs, VOCODER_MAX_SLOTS]), &infer_dev),
                            Tensor::<2>::from_data(TensorData::new(vcf, [vbs, VOCODER_COND_DIM]), &infer_dev),
                            Tensor::<3>::from_data(TensorData::new(vckf, [vbs, VOCODER_MAX_COPY_SLOTS, cfg.dim]), &infer_dev),
                            Tensor::<2>::from_data(TensorData::new(vckm, [vbs, VOCODER_MAX_COPY_SLOTS]), &infer_dev),
                            &vnt,
                        );
                        let vn = vmi.len();
                        let d_model = voc_cfg.d_model;
                        let h_sel = h_blk
                            .reshape([vbs * blk, d_model])
                            .select(0, Tensor::<1, Int>::from_data(TensorData::new(vmi, [vn]), &infer_dev));
                        let v_sel = eval_voc.forward_lm_head_2d(h_sel).cast(FloatDType::F32);
                        let nll = sparse_cross_entropy_nll(
                            v_sel,
                            Tensor::<2, Int>::from_data(TensorData::new(vmt, [vn, 1]), &infer_dev),
                        );
                        if let Some(bl) = nll
                            .sum()
                            .into_data()
                            .convert::<f32>()
                            .try_to_vec::<f32>()
                            .ok()
                            .and_then(|v| v.first().copied())
                        {
                            if bl.is_finite() {
                                v_ls += bl;
                                v_ws += vn as f32;
                            }
                        }
                    }
                }
                let val_mdlm = if v_ws > 0.0 { v_ls / v_ws } else { final_mdlm_loss };
                let mark = if val_mdlm < best_val_mdlm {
                    best_val_mdlm = val_mdlm;
                    eval_voc
                        .to_device(&infer_dev)
                        .save_checkpoint(&ckpt_path)
                        .map_err(|e| WorkspaceError::Store(e.to_string()))?;
                    voc_cfg.val_response_ppl_x100 =
                        Some((val_mdlm.min(12.0).exp() * 100.0).round() as u32);
                    voc_cfg
                        .save_meta_for_ckpt(&ckpt_path)
                        .map_err(|e| WorkspaceError::Store(e.to_string()))?;
                    " *best*"
                } else {
                    ""
                };
                val_note = format!(
                    " | val_resp={val_mdlm:.4} (ppl={:.2}){mark}",
                    val_mdlm.min(12.0).exp()
                );
            }
            let ch_secs = ch_t0.elapsed().as_secs_f64();
            println!(
                "  [M110 ep {} ch {}/{} ({}/{})] steps={} toks={} train={:.4} (mdlm={:.4}, copy={:.4}){val_note} ({:.1}s)",
                ep + 1,
                ci + 1,
                n_chunks,
                chunk_global_idx,
                total_chunks,
                step_cnt,
                total_bpe_tokens,
                final_loss,
                final_mdlm_loss,
                final_copy_loss,
                ch_secs
            );
            if cfg.probe_only {
                let warn = if bs < 128 {
                    " [WARN: bs < 128 may under-utilize >= 24 GiB GPUs]"
                } else {
                    ""
                };
                println!(
                    "[PROBE] chunk=1 elapsed={ch_secs:.1}s steps={step_cnt} ({:.2} steps/s) tok/s={:.0} bs={bs}{warn}",
                    step_cnt as f64 / ch_secs.max(1e-6),
                    total_bpe_tokens as f64 / ch_secs.max(1e-6)
                );
            }
        }
    }

    if !best_val_mdlm.is_finite() {
        best_val_mdlm = final_mdlm_loss;
        vocoder
            .valid()
            .to_device(&infer_dev)
            .save_checkpoint(&ckpt_path)
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
        voc_cfg
            .save_meta_for_ckpt(&ckpt_path)
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
    }
    let best_val_ppl = best_val_mdlm.min(12.0).exp();
    println!(
        "[M110] saved best {} (val_resp_mdlm={:.4}, ppl={:.2}, bpe_tokens={}) ({:.1}s total)",
        ckpt_path.display(),
        best_val_mdlm,
        best_val_ppl,
        total_bpe_tokens,
        t0.elapsed().as_secs_f64()
    );

    Ok(TextVocoderTrainReport {
        vocab_size: bpe.vocab_size(),
        bpe_merges: bpe.num_merges(),
        param_count,
        total_blocks: total_blocks_seen,
        copy_annotated_blocks: total_copy_blocks,
        final_loss,
        final_mdlm_loss,
        final_copy_loss,
        best_val_mdlm_loss: best_val_mdlm,
        best_val_ppl,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

/// M111 (`DIALOGUE-15`): Builds strictly disjoint multilingual `EventPragmaticFrame` calibration
/// clauses across `en`/`pt`/`es`/`de` (all 7 conversational moves), programmatically verifying
/// `0` overlap against `m108-open-v1` (`EMBEDDED_OPEN_DIALOGUE_SUITE_JSON`) and `M97`–`M107`.
fn build_m111_disjoint_frame_docs(
    _dim: usize,
    per_lang_cap: usize,
    seed: u64,
) -> Result<Vec<RawVocoderDoc>, WorkspaceError> {
    let (_blocked_utts, blocked_subjects) = crate::dialogue_bench::dialogue_eval_dedup_terms();
    let open_json = crate::dialogue_bench::EMBEDDED_OPEN_DIALOGUE_SUITE_JSON.to_lowercase();
    let is_disjoint = |word: &str| -> bool {
        let w = word.to_lowercase();
        !blocked_subjects.contains(&w) && !open_json.contains(&format!("\"{w}\""))
    };

    type CalibTuple = (&'static str, &'static str, &'static str, &'static str, &'static str, &'static str, &'static str, &'static str, &'static str);
    // Strictly disjoint concept pairs (subj1, subj2, shared_hypernym, contrast_prop, cause, effect, prop, loc, use).
    let vocab: &[(&str, &[CalibTuple])] = &[
        (
            "en",
            &[
                ("violin", "cello", "instrument", "wooden", "humidity", "warping", "resonant", "orchestra", "melody"),
                ("skillet", "kettle", "cookware", "heavy", "simmering", "steam", "sturdy", "kitchen", "cooking"),
                ("bicycle", "scooter", "vehicle", "manual", "friction", "braking", "nimble", "pavement", "commuting"),
                ("apricot", "plum", "fruit", "sweet", "sunlight", "ripening", "juicy", "orchard", "baking"),
                ("notebook", "journal", "stationery", "lined", "writing", "notes", "compact", "desk", "planning"),
                ("sailboat", "canoe", "vessel", "winged", "breeze", "drift", "buoyant", "bay", "crossing"),
                ("compass", "sextant", "gauge", "handheld", "drift", "offset", "reliable", "cabin", "charting"),
                ("sweater", "scarf", "garment", "knitted", "cold", "shivering", "cozy", "closet", "warmth"),
                ("hammer", "chisel", "tool", "steel", "impact", "dent", "solid", "workshop", "carving"),
                ("cedar", "maple", "timber", "dense", "moisture", "swelling", "fragrant", "forest", "joinery"),
                ("lantern", "candle", "lamp", "portable", "heat", "smoke", "bright", "porch", "lighting"),
                ("sparrow", "finches", "songbird", "feathered", "autumn", "migration", "agile", "meadow", "singing"),
                ("ceramic", "porcelain", "pottery", "glazed", "kiln", "hardening", "smooth", "shelf", "serving"),
                ("bridge", "viaduct", "structure", "arched", "traffic", "vibration", "strong", "valley", "crossing"),
            ],
        ),
        (
            "pt",
            &[
                ("violino", "violoncelo", "instrumento", "amadeirado", "umidade", "empeno", "sonoro", "orquestra", "melodia"),
                ("frigideira", "chaleira", "panela", "pesado", "fervura", "vapor", "robusto", "cozinha", "preparo"),
                ("bicicleta", "patinete", "veiculo", "manual", "atrito", "frenagem", "leve", "calcada", "passeio"),
                ("damasco", "ameixa", "fruta", "doce", "sol", "maturacao", "suculento", "pomar", "sobremesa"),
                ("caderno", "diario", "papelaria", "pautado", "escrita", "anotacao", "compacto", "escrivaninha", "estudo"),
                ("veleiro", "canoa", "barco", "alado", "brisa", "correnteza", "flutuante", "baia", "travessia"),
                ("bussola", "sextante", "medidor", "manual", "desvio", "atraso", "confiavel", "cabine", "orientacao"),
                ("sueter", "cachecol", "roupa", "tricotado", "frio", "arrepio", "aconchegante", "armario", "abrigo"),
                ("martelo", "formao", "ferramenta", "aco", "impacto", "marca", "solido", "oficina", "entalhe"),
                ("cedro", "carvalho", "madeira", "denso", "chuva", "inchaco", "perfumado", "floresta", "marcenaria"),
                ("lanterna", "vela", "luz", "portatil", "calor", "fumaca", "claro", "varanda", "sinal"),
                ("pardal", "canario", "ave", "penado", "outono", "viagem", "agil", "campo", "canto"),
                ("ceramica", "porcelana", "louca", "esmaltado", "forno", "dureza", "liso", "estante", "mesa"),
                ("ponte", "viaduto", "estrutura", "arqueado", "peso", "vibracao", "forte", "vale", "passagem"),
            ],
        ),
        (
            "es",
            &[
                ("violin", "violonchelo", "instrumento", "madera", "humedad", "alabeo", "sonoro", "orquesta", "melodia"),
                ("sarten", "tetera", "utensilio", "pesado", "hervor", "vapor", "robusto", "cocina", "guiso"),
                ("bicicleta", "patinete", "vehiculo", "manual", "roce", "frenado", "agil", "acera", "traslado"),
                ("albaricoque", "ciruela", "fruta", "dulce", "sol", "madurez", "jugoso", "huerto", "postre"),
                ("cuaderno", "diario", "papeleria", "rayado", "escritura", "apunte", "compacto", "escritorio", "estudio"),
                ("velero", "canoa", "barco", "alado", "brisa", "deriva", "flotante", "bahia", "travesia"),
                ("brujula", "sextante", "medidor", "manual", "desvio", "demora", "fiable", "camarote", "rumbo"),
                ("sueter", "bufanda", "prenda", "tejido", "frio", "escalofrio", "calido", "armario", "abrigo"),
                ("martillo", "cincel", "herramienta", "acero", "golpe", "marca", "solido", "taller", "tallado"),
                ("cedro", "roble", "madera", "denso", "lluvia", "hinchazon", "fragante", "bosque", "mueble"),
                ("linterna", "vela", "lampara", "portatil", "calor", "humo", "claro", "porche", "senal"),
                ("gorrion", "canario", "ave", "alado", "otono", "vuelo", "agil", "prado", "canto"),
                ("ceramica", "porcelana", "vasija", "esmaltado", "horno", "dureza", "liso", "estante", "mesa"),
                ("puente", "viaducto", "estructura", "arqueado", "carga", "vibracion", "fuerte", "valle", "cruce"),
            ],
        ),
        (
            "de",
            &[
                ("geige", "cello", "instrument", "holzig", "feuchte", "verzug", "klangvoll", "orchester", "melodie"),
                ("pfanne", "kessel", "kochgeschirr", "schwer", "hitze", "dampf", "robust", "kuche", "kochen"),
                ("fahrrad", "roller", "fahrzeug", "wendig", "reibung", "bremsen", "flott", "strasse", "pendeln"),
                ("aprikose", "pflaume", "obst", "suss", "sonne", "reife", "saftig", "garten", "backen"),
                ("heft", "tagebuch", "papierware", "liniert", "schreiben", "notiz", "handlich", "schreibtisch", "planen"),
                ("segelboot", "kanu", "boot", "windig", "brise", "drift", "schwimmend", "bucht", "fahrt"),
                ("kompass", "sextant", "messgerat", "tragbar", "abweichung", "verzug", "treu", "kajute", "kurs"),
                ("pullover", "schal", "kleidung", "gestrickt", "kalte", "frost", "warm", "schrank", "schutz"),
                ("hammer", "meissel", "werkzeug", "stahl", "schlag", "delle", "fest", "werkstatt", "schnitzen"),
                ("zeder", "eiche", "holz", "dicht", "regen", "quellen", "duftend", "wald", "bau"),
                ("laterne", "kerze", "lampe", "tragbar", "warme", "rauch", "hell", "terrasse", "licht"),
                ("spatz", "fink", "vogel", "gefiedert", "herbst", "zug", "flink", "wiese", "gesang"),
                ("keramik", "porzellan", "geschirr", "glasiert", "ofen", "harte", "glatt", "regal", "tisch"),
                ("brucke", "viadukt", "bauwerk", "gewolbt", "verkehr", "schwingung", "stark", "tal", "querung"),
            ],
        ),
    ];

    let mut out = Vec::new();
    let mut rng = seed ^ 0x111F_4A3E;
    let mut next_u = || -> usize {
        splitmix64_next(&mut rng) as usize
    };
    let mk_cond = |lang: &str, intent: usize, val: f32, joy: f32, pain: f32| {
        build_vocoder_cond_vec(
            childhood_lang_id(lang),
            intent,
            val,
            pain.max(joy),
            pain,
            joy,
            0.2,
            0.0,
            0.12,
        )
    };

    for &(lang, items) in vocab {
        let clean_items: Vec<CalibTuple> = items
            .iter()
            .copied()
            .filter(|&(s1, s2, hyp, con, cau, eff, prop, loc, use_t)| {
                [s1, s2, hyp, con, cau, eff, prop, loc, use_t]
                    .iter()
                    .all(|w| is_disjoint(w))
            })
            .collect();
        if clean_items.len() < 4 {
            return Err(WorkspaceError::Store(format!(
                "M111 calibration ({lang}) has only {} disjoint tuples after eval dedup",
                clean_items.len()
            )));
        }
        let items = clean_items.as_slice();
        let mut lang_docs = Vec::with_capacity(per_lang_cap);
        let social_calm: &[&str] = match lang {
            "pt" => &[
                "Olá! Estou calmo e pronto para conversar.",
                "Oi! Sigo tranquilo e atento para ajudar você.",
                "Olá! Tudo bem por aqui, estou pronto para ouvir.",
                "Oi! Estou sereno e disponível para conversarmos.",
            ],
            "es" => &[
                "¡Hola! Estoy tranquilo y listo para conversar.",
                "Hola, me siento sereno y atento para ayudarte.",
                "¡Hola! Todo bien por aquí, estoy listo para hablar.",
                "Hola, estoy en calma y dispuesto a conversar.",
            ],
            "de" => &[
                "Hallo! Mir geht es ruhig und ich bin bereit für unser Gespräch.",
                "Hallo! Ich bin entspannt und aufmerksam für dich da.",
                "Guten Tag! Ich fühle mich ruhig und höre dir gerne zu.",
                "Hallo! Alles ist ruhig bei mir, lass uns sprechen.",
            ],
            _ => &[
                "Hello! I am calm, steady, and ready to talk.",
                "Hi there! I feel steady and attentive to help you.",
                "Hello! I am doing well and ready to listen.",
                "Hi! Everything feels calm and clear on my side.",
            ],
        };
        let social_strain: &[&str] = match lang {
            "pt" => &[
                "Olá! Estou um pouco sobrecarregado, mas atento para conversar.",
                "Oi! Sinto alguma tensão, mas estou aqui com você.",
            ],
            "es" => &[
                "¡Hola! Estoy algo tensionado, pero atento para ayudarte.",
                "Hola, noto algo de carga, pero sigo listo para conversar.",
            ],
            "de" => &[
                "Hallo! Ich bin etwas angespannt, aber aufmerksam für dich da.",
                "Hallo! Es ist gerade etwas viel, aber ich höre dir zu.",
            ],
            _ => &[
                "Hello! I feel a bit strained, but I am attentive and here with you.",
                "Hi! Things feel slightly tense, yet I am ready to talk.",
            ],
        };

        while lang_docs.len() < per_lang_cap {
            use crate::discourse_planner::CommunicativeMove;
            use crate::vocoder_pipeline::vocoder_intent_for_move;
            let bucket = lang_docs.len() % 7;
            let (s1, s2, hyp, con, cau, eff, prop, loc, use_t) = items[next_u() % items.len()];
            let doc = match bucket {
                0 => {
                    // SocialGreeting / ExpressAffect (encoded from realistic cues via ctx_enc)
                    let steady = (next_u() % 3) != 0;
                    let text = if steady {
                        social_calm[next_u() % social_calm.len()].to_string()
                    } else {
                        social_strain[next_u() % social_strain.len()].to_string()
                    };
                    let intent_id = vocoder_intent_for_move(
                        CommunicativeMove::ExpressAffect,
                        None,
                        if steady { 0.45 } else { 0.05 },
                        if steady { 0.0 } else { 0.45 },
                    );
                    RawVocoderDoc {
                        text,
                        copy_spans: Vec::new(),
                        explicit_slots: None,
                        cond: if steady {
                            mk_cond(lang, intent_id, 0.35, 0.45, 0.0)
                        } else {
                            mk_cond(lang, intent_id, -0.35, 0.05, 0.45)
                        },
                        is_grounded: true,
                    }
                }
                1 => {
                    // CompareEntities Clause 1: 3-span shared-feature single clauses matching live pipeline
                    let text = match (lang, next_u() % 2) {
                        ("pt", 0) => format!("Tanto {s1} quanto {s2} compartilham {hyp}."),
                        ("pt", _) => format!("{s1} e {s2} são ambos {hyp}."),
                        ("es", 0) => format!("Tanto {s1} como {s2} comparten {hyp}."),
                        ("es", _) => format!("{s1} y {s2} son ambos {hyp}."),
                        ("de", 0) => format!("Sowohl {s1} als auch {s2} teilen {hyp}."),
                        ("de", _) => format!("{s1} und {s2} sind beide {hyp}."),
                        (_, 0) => format!("Both {s1} and {s2} share {hyp}."),
                        (_, _) => format!("{s1} and {s2} are both {hyp}."),
                    };
                    let intent_id =
                        vocoder_intent_for_move(CommunicativeMove::CompareEntities, None, 0.2, 0.0);
                    RawVocoderDoc {
                        text,
                        copy_spans: vec![s1.to_string(), s2.to_string(), hyp.to_string()],
                        explicit_slots: None,
                        cond: mk_cond(lang, intent_id, 0.1, 0.2, 0.0),
                        is_grounded: true,
                    }
                }
                2 => {
                    // ExplainCause (orthogonal VOCODER_INTENT_FOLLOWUP; preserve `cau` -> `eff` order)
                    let text = match (lang, next_u() % 2) {
                        ("pt", 0) => format!("{cau} causa {eff}."),
                        ("pt", _) => format!("{cau} provoca {eff}."),
                        ("es", 0) => format!("{cau} causa {eff}."),
                        ("es", _) => format!("{cau} provoca {eff}."),
                        ("de", 0) => format!("{cau} verursacht {eff}."),
                        ("de", _) => format!("{cau} führt zu {eff}."),
                        (_, 0) => format!("{cau} causes {eff}."),
                        (_, _) => format!("{cau} leads to {eff}."),
                    };
                    let intent_id =
                        vocoder_intent_for_move(CommunicativeMove::ExplainCause, None, 0.15, 0.0);
                    RawVocoderDoc {
                        text,
                        copy_spans: vec![cau.to_string(), eff.to_string()],
                        explicit_slots: None,
                        cond: mk_cond(lang, intent_id, 0.05, 0.15, 0.0),
                        is_grounded: true,
                    }
                }
                3 => {
                    // RecallEpisode (orthogonal VOCODER_INTENT_NARRATIVE; strictly 1-span matching live recalls)
                    let variant = next_u() % 2;
                    let text = match (lang, variant) {
                        ("pt", 0) => format!("Vi recentemente {s1}."),
                        ("pt", _) => format!("Lembro de ter visto {s1} antes."),
                        ("es", 0) => format!("Antes vi {s1}."),
                        ("es", _) => format!("Recuerdo haber visto {s1}."),
                        ("de", 0) => format!("Vorhin habe ich {s1} gesehen."),
                        ("de", _) => format!("Ich erinnere mich an {s1}."),
                        (_, 0) => format!("Earlier I saw {s1}."),
                        (_, _) => format!("I remember seeing {s1} earlier."),
                    };
                    let intent_id =
                        vocoder_intent_for_move(CommunicativeMove::RecallEpisode, None, 0.2, 0.0);
                    RawVocoderDoc {
                        text,
                        copy_spans: vec![s1.to_string()],
                        explicit_slots: None,
                        cond: mk_cond(lang, intent_id, 0.1, 0.2, 0.0),
                        is_grounded: true,
                    }
                }
                4 => {
                    // VerifyPolarity (split true -> ANSWER, false -> REFUSAL; strictly 3 spans matching live pipeline)
                    let pol = (next_u() % 2) == 0;
                    let alt_neg = !pol && (next_u() % 2) == 0;
                    let pword = match (lang, pol) {
                        ("pt", true) => "Sim",
                        ("pt", false) => "Não",
                        ("es", true) => "Sí",
                        ("es", false) => "No",
                        ("de", true) => "Ja",
                        ("de", false) => "Nein",
                        (_, true) => "Yes",
                        (_, false) => "No",
                    };
                    let text = match (lang, pol, alt_neg) {
                        ("pt", true, _) => format!("{pword}, {s1} é {hyp}."),
                        ("pt", false, false) => format!("{pword}, {s1} não é {s2}."),
                        ("pt", false, true) => format!("{pword}, {s1} não é um {s2}."),
                        ("es", true, _) => format!("{pword}, {s1} es {hyp}."),
                        ("es", false, false) => format!("{pword}, {s1} no es {s2}."),
                        ("es", false, true) => format!("{pword}, {s1} no es un {s2}."),
                        ("de", true, _) => format!("{pword}, {s1} ist {hyp}."),
                        ("de", false, false) => format!("{pword}, {s1} ist kein {s2}."),
                        ("de", false, true) => format!("{pword}, {s1} ist nicht {s2}."),
                        (_, true, _) => format!("{pword}, {s1} is {hyp}."),
                        (_, false, false) => format!("{pword}, {s1} is not {s2}."),
                        (_, false, true) => format!("{pword}, {s1} is not a {s2}."),
                    };
                    let copy_spans = if pol {
                        vec![pword.to_string(), s1.to_string(), hyp.to_string()]
                    } else {
                        vec![pword.to_string(), s1.to_string(), s2.to_string()]
                    };
                    let intent_id = vocoder_intent_for_move(
                        CommunicativeMove::VerifyPolarity,
                        Some(pol),
                        0.15,
                        0.0,
                    );
                    RawVocoderDoc {
                        text,
                        copy_spans,
                        explicit_slots: None,
                        cond: mk_cond(lang, intent_id, 0.1, 0.15, 0.0),
                        is_grounded: true,
                    }
                }
                5 => {
                    // ExplainConcept + Compare Clause 2 contrast (orthogonal VOCODER_INTENT_REPORT_FACT)
                    let text = match (lang, next_u() % 5) {
                        ("pt", 0) => format!("{s1} é um tipo de {hyp}."),
                        ("pt", 1) => format!("{s1} é {con}."),
                        ("pt", 2) => format!("{s1} tem a característica de ser {prop}."),
                        ("pt", 3) => format!("{s1} é encontrado em {loc}."),
                        ("pt", _) => format!("{s1} é usado para {use_t}."),
                        ("es", 0) => format!("{s1} es un tipo de {hyp}."),
                        ("es", 1) => format!("{s1} es {con}."),
                        ("es", 2) => format!("{s1} suele ser {prop}."),
                        ("es", 3) => format!("{s1} se encuentra en {loc}."),
                        ("es", _) => format!("{s1} se usa para {use_t}."),
                        ("de", 0) => format!("{s1} ist eine Art von {hyp}."),
                        ("de", 1) => format!("{s1} ist {con}."),
                        ("de", 2) => format!("{s1} ist typischerweise {prop}."),
                        ("de", 3) => format!("{s1} findet sich in {loc}."),
                        ("de", _) => format!("{s1} wird für {use_t} genutzt."),
                        (_, 0) => format!("{s1} is a kind of {hyp}."),
                        (_, 1) => format!("{s1} is {con}."),
                        (_, 2) => format!("{s1} is typically {prop}."),
                        (_, 3) => format!("{s1} is found in {loc}."),
                        (_, _) => format!("{s1} is used for {use_t}."),
                    };
                    let second = if text.contains(con) {
                        con
                    } else if text.contains(hyp) {
                        hyp
                    } else if text.contains(prop) {
                        prop
                    } else if text.contains(loc) {
                        loc
                    } else {
                        use_t
                    };
                    let intent_id =
                        vocoder_intent_for_move(CommunicativeMove::ExplainConcept, None, 0.2, 0.0);
                    RawVocoderDoc {
                        text,
                        copy_spans: vec![s1.to_string(), second.to_string()],
                        explicit_slots: None,
                        cond: mk_cond(lang, intent_id, 0.1, 0.2, 0.0),
                        is_grounded: true,
                    }
                }
                _ => {
                    // AcknowledgeTeach (orthogonal VOCODER_INTENT_REPAIR)
                    let text = match lang {
                        "pt" => format!("Entendido: {s1} está ligado a {hyp}."),
                        "es" => format!("Entendido: {s1} está relacionado con {hyp}."),
                        "de" => format!("Verstanden: {s1} gehört zu {hyp}."),
                        _ => format!("Got it: {s1} relates to {hyp}."),
                    };
                    let intent_id = vocoder_intent_for_move(
                        CommunicativeMove::AcknowledgeTeach,
                        None,
                        0.25,
                        0.0,
                    );
                    RawVocoderDoc {
                        text,
                        copy_spans: vec![s1.to_string(), hyp.to_string()],
                        explicit_slots: None,
                        cond: mk_cond(lang, intent_id, 0.15, 0.25, 0.0),
                        is_grounded: true,
                    }
                }
            };
            lang_docs.push(doc);
        }
        out.extend(lang_docs);
    }
    deterministic_shuffle(&mut out, seed ^ 0x111E_5EED);
    Ok(out)
}

/// Rejects M111 frame calibration on an M57 autoencoder or catastrophically high-PPL (`> 500`) base.
fn validate_m111_calib_base_meta(
    meta: &neuroaxis_grounding::TextVocoderConfig,
) -> Result<(), WorkspaceError> {
    if meta.training_mode.as_deref() == Some("m57_autoencoder") {
        return Err(WorkspaceError::Store(
            "refusing --m111-frame-calibrate on m57_autoencoder base; retrain with --childhood-corpus data/train/childhood_m110 first".to_string(),
        ));
    }
    if let Some(ppl_x100) = meta.val_response_ppl_x100 {
        if ppl_x100 > 50_000 {
            return Err(WorkspaceError::Store(format!(
                "refusing --m111-frame-calibrate on high-PPL base (val_response_ppl={:.2} > 500.00)",
                ppl_x100 as f64 / 100.0
            )));
        }
    }
    Ok(())
}

/// M111 (`DIALOGUE-15`): Light `rocm-dev` BF16 frame-realization calibration warm-starting from
/// `base_ckpt` (`M110` `text_vocoder_512d.bpk`). Trains on 50% `M110` anchor replay + 50% strictly
/// disjoint multilingual `EventPragmaticFrame` clauses (`0` eval overlap), writing strictly to `out_ckpt`.
pub fn train_text_vocoder_m111_frame_calibrate(
    base_ckpt: &Path,
    childhood_dir: &Path,
    ckpt_dir: &Path,
    out_ckpt: &Path,
    cfg: &TextVocoderTrainConfig,
    device: &Device,
) -> Result<TextVocoderTrainReport, WorkspaceError> {
    let t0 = Instant::now();
    let train_dev = device.clone().autodiff();
    let infer_dev = device.clone().without_autodiff();
    let dim = cfg.dim;
    let blk = cfg.block_size.clamp(4, 16);
    let n_buckets = cfg.max_blocks.clamp(1, 4);
    let train_max_seq_len = n_buckets * blk;

    let ctx_path = ckpt_dir.join(format!("contextual_text_{dim}d.bpk"));
    let ctx_enc = ContextualTextEncoder::new(&ContextualTextConfig::for_dim(dim), &infer_dev)
        .load_checkpoint(&ctx_path)
        .map_err(|e| WorkspaceError::Store(format!("load ContextualTextEncoder: {e}")))?;
    let ws_v3_path = ckpt_dir.join(format!("workspace_jepa_v3_{dim}d.bpk"));
    let ws_model = WorkspaceModel::new(&WorkspaceConfig::core_v3(dim), &infer_dev)
        .load_checkpoint(&ws_v3_path)?;
    let bpe_path = ckpt_dir.join("text_vocoder_bpe.json");
    let bpe = ByteBpeTokenizer::load_json(&bpe_path)
        .map_err(|e| WorkspaceError::Store(format!("load BPE: {e}")))?;

    // 1. 50% M110 anchor replay (2,000 real prose clauses/lang = 8,000 total).
    let mut anchor_rows = Vec::with_capacity(8_000);
    for lang in ["en", "pt", "es", "de"] {
        let tr_path = childhood_dir.join(format!("{lang}.jsonl"));
        let mut tr = load_childhood_jsonl_rows(&tr_path, lang, 2_000);
        deterministic_shuffle(&mut tr, cfg.seed ^ (childhood_lang_id(lang) as u64 * 4099));
        anchor_rows.extend(tr.into_iter().take(2_000));
    }
    let empty_lookup = |_w: &str| None::<&[f32]>;
    let mut slot_bank = build_inverted_comprehension_slots_batch(
        &anchor_rows,
        &ctx_enc,
        empty_lookup,
        &ws_model,
        dim,
        0.25,
        cfg.seed ^ 0x111A_0C01,
        &infer_dev,
    )?;

    // 2. 50% strictly disjoint multilingual EventPragmaticFrame clauses (2,000/lang)
    //    with orthogonal communicative-move intent IDs (`M124-4`).
    let frame_docs = build_m111_disjoint_frame_docs(dim, 2_000, cfg.seed ^ 0x111F_0001)?;
    let frame_slot_items: Vec<(String, Option<Vec<Vec<f32>>>)> = frame_docs
        .iter()
        .map(|d| {
            let cue = if !d.copy_spans.is_empty() {
                d.copy_spans.join(" ")
            } else if d.cond[VOCODER_LANG_PT] > 0.5 {
                "oi como voce esta hoje".to_string()
            } else if d.cond[22] > 0.5 {
                "hola como te sientes hoy".to_string()
            } else if d.cond[23] > 0.5 {
                "hallo wie geht es dir".to_string()
            } else {
                "hi how are you feeling".to_string()
            };
            (cue, d.explicit_slots.clone())
        })
        .collect();
    let frame_slot_refs: Vec<(&str, Option<&[Vec<f32>]>)> = frame_slot_items
        .iter()
        .map(|(t, h)| (t.as_str(), h.as_deref()))
        .collect();
    let frame_slots = build_vocoder_slots_batch(
        &frame_slot_refs,
        &ctx_enc,
        empty_lookup,
        &ws_model,
        dim,
        &infer_dev,
    )?;
    let frame_base_slot = slot_bank.len();
    for svec in &frame_slots {
        slot_bank.push(QuantizedSlots::from_vecs(svec, VOCODER_MAX_SLOTS, dim));
    }

    // Encode copy keys for frame docs (unordered span embeddings — zero target-text leak!).
    let mut copy_key_bank: Vec<Vec<Vec<f32>>> = Vec::new();
    let anchor_copy_idx = copy_key_bank.len();
    copy_key_bank.push(Vec::new());
    let mut frame_copy_idxs = Vec::with_capacity(frame_docs.len());
    for d in &frame_docs {
        if d.copy_spans.is_empty() {
            frame_copy_idxs.push(anchor_copy_idx);
        } else {
            let enc_vecs = ctx_enc
                .encode_sentences_with_lookup(&d.copy_spans, empty_lookup, &infer_dev)
                .unwrap_or_default();
            let normed: Vec<Vec<f32>> = enc_vecs
                .into_iter()
                .map(|v| {
                    if l2_norm(&v) > 1e-6 {
                        l2_normalize(&v)
                    } else {
                        v
                    }
                })
                .collect();
            let idx = copy_key_bank.len();
            copy_key_bank.push(normed);
            frame_copy_idxs.push(idx);
        }
    }

    // Build block buckets.
    let mut buckets: Vec<Vec<VocoderBlockSample>> = (0..n_buckets).map(|_| Vec::new()).collect();
    let mut total_blocks_seen = 0usize;
    let mut total_copy_blocks = 0usize;
    for (ri, r) in anchor_rows.iter().enumerate() {
        let mut ids = bpe.encode(&r.target_clause);
        ids.push(BPE_EOS_ID);
        ids.truncate(train_max_seq_len);
        let nb = ids.len().div_ceil(blk).min(n_buckets);
        let cond = build_vocoder_cond_vec(
            childhood_lang_id(&r.lang),
            r.intent_id,
            0.1,
            0.25,
            0.0,
            0.15,
            0.35,
            0.0,
            0.18,
        );
        for (bi, bkt) in buckets.iter_mut().enumerate().take(nb) {
            let pref_len = bi * blk;
            let prefix = ids[..pref_len].to_vec();
            let mut target_block = vec![BPE_PAD_ID; blk];
            let end_p = (pref_len + blk).min(ids.len());
            for (k, &tk) in ids[pref_len..end_p].iter().enumerate() {
                target_block[k] = tk;
            }
            bkt.push(VocoderBlockSample {
                prefix,
                target_block,
                slots_idx: ri,
                cond,
                copy_keys_idx: None,
                n_copy: 0,
                is_grounded: false,
            });
            total_blocks_seen += 1;
        }
    }
    for (gi, d) in frame_docs.iter().enumerate() {
        let mut ids = bpe.encode_with_copy_spans(&d.text, &d.copy_spans);
        ids.push(BPE_EOS_ID);
        ids.truncate(train_max_seq_len);
        let nb = ids.len().div_ceil(blk).min(n_buckets);
        for (bi, bkt) in buckets.iter_mut().enumerate().take(nb) {
            let pref_len = bi * blk;
            let prefix = ids[..pref_len].to_vec();
            let mut target_block = vec![BPE_PAD_ID; blk];
            let end_p = (pref_len + blk).min(ids.len());
            let mut has_copy = false;
            for (k, &tk) in ids[pref_len..end_p].iter().enumerate() {
                target_block[k] = tk;
                if tk >= BPE_COPY_BASE_ID && tk < BPE_COPY_BASE_ID + (BPE_MAX_COPY_SLOTS as u16) {
                    has_copy = true;
                }
            }
            if has_copy {
                total_copy_blocks += 1;
            }
            bkt.push(VocoderBlockSample {
                prefix,
                target_block,
                slots_idx: frame_base_slot + gi,
                cond: d.cond,
                copy_keys_idx: Some(frame_copy_idxs[gi]),
                n_copy: d.copy_spans.len().min(BPE_MAX_COPY_SLOTS) as u8,
                is_grounded: true,
            });
            total_blocks_seen += 1;
        }
    }

    // Load warm-start base checkpoint.
    if let Some(existing) = neuroaxis_grounding::TextVocoderConfig::load_meta_for_ckpt(base_ckpt) {
        validate_m111_calib_base_meta(&existing)?;
    }
    let mut voc_cfg =
        neuroaxis_grounding::TextVocoderConfig::load_or_default_for_ckpt(base_ckpt, dim, bpe.vocab_size());
    let mut vocoder = TextVocoder::new(&voc_cfg, &train_dev)
        .load_checkpoint(base_ckpt)
        .map_err(|e| WorkspaceError::Store(format!("load base vocoder {}: {e}", base_ckpt.display())))?;
    let param_count = vocoder.num_params();
    let mut opt = cfg
        .optimizer
        .init_optimizer(1.0e-2, Some(GradientClippingConfig::Norm(1.0)));
    let bucket_masks: Vec<VocoderBucketMasks> = (0..n_buckets)
        .map(|bi| VocoderBucketMasks::new(bi * blk + blk, bi * blk, &train_dev))
        .collect();

    let bs = cfg.batch_size.max(8);
    let epochs = cfg.epochs.max(1);
    let p_uncond = cfg.p_uncond.clamp(0.0, 0.5);
    let mut rng = cfg.seed ^ 0x111C_A11B;
    let mut final_loss = 0.0f32;
    let mut final_mdlm_loss = 0.0f32;
    let mut final_copy_loss = 0.0f32;

    println!(
        "[M111 Calibrate] base={} params={} anchors={} frames={} blocks={} (copy={}) epochs={} bs={} lr={:.1e}",
        base_ckpt.display(),
        param_count,
        anchor_rows.len(),
        frame_docs.len(),
        total_blocks_seen,
        total_copy_blocks,
        epochs,
        bs,
        cfg.lr
    );

    for ep in 0..epochs {
        for (bi, bkt) in buckets.iter_mut().enumerate() {
            deterministic_shuffle(bkt, cfg.seed.wrapping_add(ep as u64 * 997 + bi as u64));
        }
        let mut schedule: Vec<(usize, usize)> = Vec::new();
        for (bi, bkt) in buckets.iter().enumerate() {
            let mut off = 0usize;
            while off + bs <= bkt.len() {
                schedule.push((bi, off));
                off += bs;
            }
        }
        deterministic_shuffle(&mut schedule, cfg.seed.wrapping_add(ep as u64 * 131 + 17));

        let mut loss_sum = 0.0f32;
        let mut mdlm_sum = 0.0f32;
        let mut copy_sum = 0.0f32;
        let mut loss_acc = Tensor::<1>::zeros([1], &train_dev).cast(FloatDType::F32);
        let mut mdlm_acc = Tensor::<1>::zeros([1], &train_dev).cast(FloatDType::F32);
        let mut copy_acc = Tensor::<1>::zeros([1], &train_dev).cast(FloatDType::F32);
        let mut acc_steps = 0usize;
        let mut step_cnt = 0usize;
        let total_steps = schedule.len().max(1);

        for (si, (bi, off)) in schedule.into_iter().enumerate() {
            let frac = (ep * total_steps + si) as f64 / ((epochs * total_steps).max(1) as f64);
            let lr = cfg.lr * (0.15 + 0.85 * 0.5 * (1.0 + (std::f64::consts::PI * frac).cos()));

            let slice = &buckets[bi][off..off + bs];
            let pref_len = bi * blk;
            let total_len = pref_len + blk;
            let mut seq_i32 = Vec::with_capacity(bs * total_len);
            let mut tgt_i32 = Vec::with_capacity(bs * blk);
            let mut mask_w = vec![0.0f32; bs * blk];
            let mut copy_gate_tgt = vec![0.0f32; bs * blk];
            let mut copy_slot_tgt = vec![0i32; bs * blk];
            let mut copy_slot_w = vec![0.0f32; bs * blk];
            let mut noise_t_vals = Vec::with_capacity(bs);
            let mut s_flat = Vec::with_capacity(bs * VOCODER_MAX_SLOTS * dim);
            let mut s_mask = Vec::with_capacity(bs * VOCODER_MAX_SLOTS);
            let mut c_flat = Vec::with_capacity(bs * VOCODER_COND_DIM);
            let mut ck_flat = Vec::with_capacity(bs * VOCODER_MAX_COPY_SLOTS * dim);
            let mut ck_mask = Vec::with_capacity(bs * VOCODER_MAX_COPY_SLOTS);
            let mut total_masked_w = 0.0f32;
            let mut total_copy_pos = 0.0f32;

            let u0_t = ((splitmix64_next(&mut rng) >> 33) as f32) / (u32::MAX as f32);
            let inv_bs = 1.0f32 / (bs.max(1) as f32);
            for (row, samp) in slice.iter().enumerate() {
                let u = (u0_t + (row as f32) * inv_bs).fract();
                let t = if u < 0.20 { 1.0 } else { 0.08 + 0.92 * u };
                noise_t_vals.push(t);
                let rb_w = (1.0 / t.clamp(0.18, 1.0)).min(5.5);
                let drop_r = ((splitmix64_next(&mut rng) >> 33) as f32) / (u32::MAX as f32);
                let is_uncond = drop_r < p_uncond;

                for &pid in &samp.prefix {
                    seq_i32.push(pid as i32);
                }
                let valid_positions: Vec<usize> = samp
                    .target_block
                    .iter()
                    .enumerate()
                    .filter(|(_, &tok)| tok != BPE_PAD_ID)
                    .map(|(p, _)| p)
                    .collect();
                let force_pos = if valid_positions.is_empty() {
                    0
                } else {
                    valid_positions[(splitmix64_next(&mut rng) as usize) % valid_positions.len()]
                };
                for (pos, &tok) in samp.target_block.iter().enumerate() {
                    tgt_i32.push(tok as i32);
                    let p_draw = ((splitmix64_next(&mut rng) >> 33) as f32) / (u32::MAX as f32);
                    let is_m = (t >= 0.999 || p_draw < t) || pos == force_pos;
                    if is_m {
                        seq_i32.push(BPE_MASK_ID as i32);
                        let tok_w = if tok == BPE_PAD_ID {
                            rb_w * 0.25
                        } else if tok == BPE_EOS_ID {
                            rb_w * 2.0
                        } else {
                            rb_w
                        };
                        mask_w[row * blk + pos] = tok_w;
                        total_masked_w += tok_w;
                        if !is_uncond
                            && tok >= BPE_COPY_BASE_ID
                            && tok < BPE_COPY_BASE_ID + (BPE_MAX_COPY_SLOTS as u16)
                        {
                            copy_gate_tgt[row * blk + pos] = 1.0;
                            copy_slot_tgt[row * blk + pos] = (tok - BPE_COPY_BASE_ID) as i32;
                            copy_slot_w[row * blk + pos] = 1.0;
                            total_copy_pos += 1.0;
                        }
                    } else {
                        seq_i32.push(tok as i32);
                    }
                }
                if is_uncond {
                    s_flat.extend(std::iter::repeat_n(0.0f32, VOCODER_MAX_SLOTS * dim));
                    s_mask.extend(std::iter::repeat_n(0.0f32, VOCODER_MAX_SLOTS));
                    c_flat.extend(std::iter::repeat_n(0.0f32, VOCODER_COND_DIM));
                    ck_flat.extend(std::iter::repeat_n(0.0f32, VOCODER_MAX_COPY_SLOTS * dim));
                    ck_mask.extend(std::iter::repeat_n(0.0f32, VOCODER_MAX_COPY_SLOTS));
                } else {
                    slot_bank[samp.slots_idx].dequantize_into(
                        VOCODER_MAX_SLOTS,
                        dim,
                        &mut s_flat,
                        &mut s_mask,
                    );
                    c_flat.extend_from_slice(&samp.cond);
                    let ckeys = samp
                        .copy_keys_idx
                        .and_then(|idx| copy_key_bank.get(idx))
                        .map(Vec::as_slice)
                        .unwrap_or(&[]);
                    for ci in 0..VOCODER_MAX_COPY_SLOTS {
                        if ci < samp.n_copy as usize {
                            if let Some(kv) = ckeys.get(ci) {
                                ck_flat.extend_from_slice(kv);
                                ck_mask.push(1.0);
                                continue;
                            }
                        }
                        ck_flat.extend(std::iter::repeat_n(0.0f32, dim));
                        ck_mask.push(0.0);
                    }
                }
            }

            let seq_t = Tensor::<2, Int>::from_data(TensorData::new(seq_i32, [bs, total_len]), &train_dev);
            let s_t = Tensor::<3>::from_data(TensorData::new(s_flat, [bs, VOCODER_MAX_SLOTS, dim]), &train_dev);
            let sm_t = Tensor::<2>::from_data(TensorData::new(s_mask, [bs, VOCODER_MAX_SLOTS]), &train_dev);
            let c_t = Tensor::<2>::from_data(TensorData::new(c_flat, [bs, VOCODER_COND_DIM]), &train_dev);
            let ck_t = Tensor::<3>::from_data(TensorData::new(ck_flat, [bs, VOCODER_MAX_COPY_SLOTS, dim]), &train_dev);
            let cm_t = Tensor::<2>::from_data(TensorData::new(ck_mask, [bs, VOCODER_MAX_COPY_SLOTS]), &train_dev);

            let (h_blk, cg_logits, cs_logits) = vocoder.forward_block_backbone_cached(
                seq_t,
                &bucket_masks[bi],
                s_t,
                sm_t,
                c_t,
                ck_t,
                cm_t,
                &noise_t_vals,
            );
            let n_tok = bs * blk;
            let mut masked_idx = Vec::new();
            let mut masked_tgt = Vec::new();
            let mut masked_w = Vec::new();
            for i in 0..n_tok {
                if mask_w[i] > 0.0 {
                    masked_idx.push(i as i32);
                    masked_tgt.push(tgt_i32[i]);
                    masked_w.push(mask_w[i]);
                }
            }
            if masked_idx.is_empty() {
                continue;
            }
            let raw_m = masked_idx.len();
            let padded_m = (raw_m.div_ceil(64) * 64).max(64);
            while masked_idx.len() < padded_m {
                masked_idx.push(masked_idx[0]);
                masked_tgt.push(tgt_i32[masked_idx[0] as usize]);
                masked_w.push(0.0);
            }
            let d_m = voc_cfg.d_model;
            let h_2d = h_blk.reshape([n_tok, d_m]);
            let sel_t = Tensor::<1, Int>::from_data(TensorData::new(masked_idx, [padded_m]), &train_dev);
            let h_sel = h_2d.select(0, sel_t);
            let v_sel = vocoder.forward_lm_head_2d(h_sel).cast(FloatDType::F32);
            let tgt_t = Tensor::<2, Int>::from_data(TensorData::new(masked_tgt, [padded_m, 1]), &train_dev);
            let nll = sparse_cross_entropy_nll(v_sel, tgt_t);
            let mw_t = Tensor::<1>::from_data(TensorData::new(masked_w, [padded_m]), &train_dev).cast(FloatDType::F32);
            let l_mdlm = (nll * mw_t).sum().div_scalar(total_masked_w.max(1.0));

            let cg_flat = cg_logits.reshape([n_tok]).cast(FloatDType::F32);
            let cg_tgt_t = Tensor::<1>::from_data(TensorData::new(copy_gate_tgt, [n_tok]), &train_dev).cast(FloatDType::F32);
            let bce = activation::relu(cg_flat.clone())
                - cg_flat.clone() * cg_tgt_t
                + (cg_flat.abs().neg().exp() + 1.0).log();
            let valid_mask_f: Vec<f32> = mask_w.iter().map(|&w| if w > 0.0 { 1.0 } else { 0.0 }).collect();
            let valid_cnt = valid_mask_f.iter().sum::<f32>().max(1.0);
            let vm_t = Tensor::<1>::from_data(TensorData::new(valid_mask_f, [n_tok]), &train_dev).cast(FloatDType::F32);
            let l_copy_gate = (bce * vm_t).sum().div_scalar(valid_cnt);

            let l_copy = if total_copy_pos > 0.5 {
                let cs_flat = cs_logits.reshape([n_tok, VOCODER_MAX_COPY_SLOTS]).cast(FloatDType::F32);
                let cs_lp = activation::log_softmax(cs_flat, 1);
                let cs_tgt_t = Tensor::<2, Int>::from_data(TensorData::new(copy_slot_tgt, [n_tok, 1]), &train_dev);
                let cs_nll = -cs_lp.gather(1, cs_tgt_t).reshape([n_tok]);
                let csw_t = Tensor::<1>::from_data(TensorData::new(copy_slot_w, [n_tok]), &train_dev).cast(FloatDType::F32);
                let l_copy_slot = (cs_nll * csw_t).sum().div_scalar(total_copy_pos);
                l_copy_gate.mul_scalar(0.50) + l_copy_slot.mul_scalar(0.80)
            } else {
                l_copy_gate.mul_scalar(0.50)
            };

            let total_loss = l_mdlm.clone() + l_copy.clone();
            loss_acc = loss_acc + total_loss.clone().detach();
            mdlm_acc = mdlm_acc + l_mdlm.detach();
            copy_acc = copy_acc + l_copy.detach();
            acc_steps += 1;
            step_cnt += 1;

            let mut grads = total_loss.backward();
            let gp = GradientsParams::from_module(&mut grads, &vocoder);
            vocoder = opt.step(lr, vocoder, gp);

            if acc_steps >= 64 {
                let packed = Tensor::cat(vec![loss_acc, mdlm_acc, copy_acc], 0)
                    .into_data()
                    .convert::<f32>()
                    .try_to_vec::<f32>()
                    .unwrap_or_default();
                let l_chunk = packed.first().copied().unwrap_or(f32::NAN);
                if !l_chunk.is_finite() {
                    return Err(WorkspaceError::Store(format!(
                        "non-finite loss ({l_chunk}) in M111 calibrate ep {} step {}",
                        ep + 1,
                        si + 1
                    )));
                }
                loss_sum += l_chunk;
                mdlm_sum += packed.get(1).copied().unwrap_or(0.0);
                copy_sum += packed.get(2).copied().unwrap_or(0.0);
                loss_acc = Tensor::<1>::zeros([1], &train_dev).cast(FloatDType::F32);
                mdlm_acc = Tensor::<1>::zeros([1], &train_dev).cast(FloatDType::F32);
                copy_acc = Tensor::<1>::zeros([1], &train_dev).cast(FloatDType::F32);
                acc_steps = 0;
            }
        }
        if acc_steps > 0 {
            let packed = Tensor::cat(vec![loss_acc, mdlm_acc, copy_acc], 0)
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .unwrap_or_default();
            let l_chunk = packed.first().copied().unwrap_or(f32::NAN);
            if !l_chunk.is_finite() {
                return Err(WorkspaceError::Store(format!(
                    "non-finite loss ({l_chunk}) in M111 calibrate ep {}",
                    ep + 1
                )));
            }
            loss_sum += l_chunk;
            mdlm_sum += packed.get(1).copied().unwrap_or(0.0);
            copy_sum += packed.get(2).copied().unwrap_or(0.0);
        }
        let d = step_cnt.max(1) as f32;
        final_loss = loss_sum / d;
        final_mdlm_loss = mdlm_sum / d;
        final_copy_loss = copy_sum / d;
        println!(
            "  [M111 ep {}/{}] steps={} train={:.4} (mdlm={:.4}, copy={:.4}) ({:.1}s)",
            ep + 1,
            epochs,
            step_cnt,
            final_loss,
            final_mdlm_loss,
            final_copy_loss,
            t0.elapsed().as_secs_f64()
        );
    }

    vocoder
        .valid()
        .to_device(&infer_dev)
        .save_checkpoint(out_ckpt)
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;
    voc_cfg.training_mode = Some("childhood_m110_m111_calibrated".to_string());
    voc_cfg
        .save_meta_for_ckpt(out_ckpt)
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;
    println!(
        "[M111] saved calibrated candidate {} ({:.1}s total)",
        out_ckpt.display(),
        t0.elapsed().as_secs_f64()
    );

    Ok(TextVocoderTrainReport {
        vocab_size: bpe.vocab_size(),
        bpe_merges: bpe.num_merges(),
        param_count,
        total_blocks: total_blocks_seen,
        copy_annotated_blocks: total_copy_blocks,
        final_loss,
        final_mdlm_loss,
        final_copy_loss,
        best_val_mdlm_loss: final_mdlm_loss,
        best_val_ppl: final_mdlm_loss.min(12.0).exp(),
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

#[cfg(test)]
mod m124_4_tests {
    use super::*;

    #[test]
    fn m124_4_frame_docs_use_orthogonal_intents_matching_pipeline() {
        let docs = build_m111_disjoint_frame_docs(512, 56, 42).expect("build frame docs");
        assert_eq!(docs.len(), 56 * 4);
        let mut distinct_intent_slots = std::collections::HashSet::new();
        for d in &docs {
            // Check one-hot intent bits in cond[4..12] | cond[19..22]
            let active: Vec<usize> = (4..12)
                .chain(19..22)
                .filter(|&i| d.cond[i] > 0.5)
                .collect();
            assert_eq!(active.len(), 1, "expected exactly 1 intent bit for '{}': {:?}", d.text, active);
            distinct_intent_slots.insert(active[0]);
        }
        assert!(
            distinct_intent_slots.len() >= 7,
            "expected >= 7 distinct orthogonal intent slots, got {:?}",
            distinct_intent_slots
        );
    }

    #[test]
    fn m124_m111_calib_rejects_m57_autoencoder_or_high_ppl_base() {
        let mut m57 = neuroaxis_grounding::TextVocoderConfig::desktop_60m(512);
        m57.training_mode = Some("m57_autoencoder".to_string());
        assert!(validate_m111_calib_base_meta(&m57).is_err());

        let mut bad_ppl = neuroaxis_grounding::TextVocoderConfig::desktop_60m(512);
        bad_ppl.training_mode = Some("childhood_m110".to_string());
        bad_ppl.val_response_ppl_x100 = Some(1_033_961);
        assert!(validate_m111_calib_base_meta(&bad_ppl).is_err());

        let mut good = neuroaxis_grounding::TextVocoderConfig::desktop_60m(512);
        good.training_mode = Some("childhood_m110".to_string());
        good.val_response_ppl_x100 = Some(24_334);
        assert!(validate_m111_calib_base_meta(&good).is_ok());
    }
}
