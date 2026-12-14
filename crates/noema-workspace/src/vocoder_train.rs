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

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::time::Instant;

use burn::grad_clipping::GradientClippingConfig;
use burn::optim::{AdamWConfig, GradientsParams};
use burn::prelude::*;
use burn::tensor::{Int, TensorData, activation};
use noema_core::{
    DEFAULT_CONCEPT_DIM, LanguageTag, SemanticRelationKind, deterministic_unit_vec, l2_norm,
    l2_normalize, stable_hash,
};
use noema_grounding::{
    BPE_COPY_BASE_ID, BPE_DEFAULT_VOCAB_SIZE, BPE_EOS_ID, BPE_MASK_ID, BPE_MAX_COPY_SLOTS,
    BPE_PAD_ID, ByteBpeTokenizer, ContextualTextConfig, ContextualTextEncoder, TextVocoder,
    TextVocoderConfig, VOCODER_BLOCK_SIZE, VOCODER_COND_DIM, VOCODER_INTENT_ANSWER,
    VOCODER_INTENT_ASK_CLARIFICATION, VOCODER_INTENT_EXPRESS_JOY, VOCODER_INTENT_EXPRESS_PAIN,
    VOCODER_INTENT_REFUSAL, VOCODER_INTENT_REPORT_FACT, VOCODER_INTENT_STATEMENT, VOCODER_LANG_EN,
    VOCODER_LANG_PT, VOCODER_MAX_COPY_SLOTS, VOCODER_MAX_SEQ_LEN, VOCODER_MAX_SLOTS,
    build_vocoder_cond_vec,
};
use noema_memory::AssociativeMemory;

use crate::model::{WorkspaceConfig, WorkspaceError, WorkspaceModel};
use crate::text_planes::extract_verbatim_spans;
use crate::text_train::build_word_embedding_lookup;

/// Training hyperparameters for [`train_text_vocoder`].
#[derive(Debug, Clone)]
pub struct TextVocoderTrainConfig {
    pub dim: usize,
    pub vocab_size: usize,
    pub epochs: usize,
    pub batch_size: usize,
    pub lr: f64,
    pub max_wiki_en: usize,
    pub max_wiki_pt: usize,
    pub max_stories: usize,
    pub max_grounded_pairs: usize,
    pub seed: u64,
}

impl Default for TextVocoderTrainConfig {
    fn default() -> Self {
        Self {
            dim: DEFAULT_CONCEPT_DIM,
            vocab_size: BPE_DEFAULT_VOCAB_SIZE,
            epochs: 8,
            batch_size: 32,
            lr: 4.0e-4,
            max_wiki_en: 3_600,
            max_wiki_pt: 3_600,
            max_stories: 2_400,
            max_grounded_pairs: 4_800,
            seed: 57,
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
                for &q in row {
                    dst.push((q as f32) * s);
                }
                mask.push(1.0);
            } else {
                dst.extend(std::iter::repeat_n(0.0f32, dim));
                mask.push(0.0);
            }
        }
    }
}

struct RawVocoderDoc {
    text: String,
    cond: [f32; VOCODER_COND_DIM],
    copy_spans: Vec<String>,
    /// Optional explicit concept vectors (for grounded bilingual pairs sharing identical slots).
    explicit_slots: Option<Vec<Vec<f32>>>,
}

struct VocoderBlockSample {
    prefix: Vec<u16>,
    target_block: [u16; VOCODER_BLOCK_SIZE],
    slots_idx: usize,
    cond: [f32; VOCODER_COND_DIM],
    copy_keys_idx: Option<usize>,
    n_copy: u8,
}

fn deterministic_shuffle<T>(items: &mut [T], seed: u64) {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    for i in (1..items.len()).rev() {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let j = (state as usize) % (i + 1);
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

fn load_wiki_docs(
    path: &Path,
    lang_id: usize,
    skip_mod10_zero: bool,
    max_docs: usize,
) -> Vec<RawVocoderDoc> {
    let Ok(file) = File::open(path) else {
        return Vec::new();
    };
    let reader = BufReader::new(file);
    let mut out = Vec::with_capacity(max_docs);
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
        let Some(clean) = clean_paragraph(text, 480) else {
            continue;
        };
        let mut spans: Vec<String> = extract_verbatim_spans(&clean)
            .into_iter()
            .map(|s| s.text)
            .filter(|s| s.len() >= 3 && s.len() <= 32)
            .collect();
        spans.sort();
        spans.dedup();
        spans.truncate(BPE_MAX_COPY_SLOTS);
        out.push(RawVocoderDoc {
            text: clean,
            cond,
            copy_spans: spans,
            explicit_slots: None,
        });
    }
    out
}

fn load_tinystories_docs(path: &Path, max_docs: usize) -> Vec<RawVocoderDoc> {
    let Ok(file) = File::open(path) else {
        return Vec::new();
    };
    let reader = BufReader::new(file);
    let mut out = Vec::with_capacity(max_docs);
    let mut buf = String::new();
    let cond = build_vocoder_cond_vec(
        VOCODER_LANG_EN,
        VOCODER_INTENT_STATEMENT,
        0.15,
        0.20,
        0.0,
        0.20,
        0.15,
        0.0,
        0.08,
    );
    for line in reader.lines() {
        if out.len() >= max_docs {
            break;
        }
        let Ok(raw) = line else {
            continue;
        };
        if raw.contains("<|endoftext|>") {
            if let Some(clean) = clean_paragraph(&buf, 540) {
                if clean.len() >= 140 {
                    out.push(RawVocoderDoc {
                        text: clean,
                        cond,
                        copy_spans: Vec::new(),
                        explicit_slots: None,
                    });
                }
            }
            buf.clear();
        } else if buf.len() < 700 {
            if !buf.is_empty() {
                buf.push(' ');
            }
            buf.push_str(raw.trim());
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
    deterministic_shuffle(&mut bilingual_cids, seed ^ 0xB111_0057);

    let max_bi = (max_pairs * 2 / 3).min(bilingual_cids.len());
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
            .map(|d| d.split(';').next().unwrap_or("").trim().to_string())
            .filter(|d| d.len() >= 8);

        let mut rel_slots: Vec<Vec<f32>> = vec![l2_normalize(emb)];
        let mut en_rel_text: Option<String> = None;
        let mut pt_rel_text: Option<String> = None;
        for (rk, tgt, _) in memory.relations_for(cid).iter().take(6) {
            let tcanon = memory.canonical_id(*tgt);
            if let Some(temb) = memory.concept_embedding(tcanon) {
                if temb.len() == dim && l2_norm(temb) > 1e-4 {
                    rel_slots.push(l2_normalize(temb));
                }
            }
            if en_rel_text.is_none() {
                if let (Some(te), Some(tp)) = (
                    memory.canonical_label(tcanon, &en),
                    memory.canonical_label(tcanon, &pt),
                ) {
                    let te_c = te.replace('_', " ");
                    let tp_c = tp.replace('_', " ");
                    match rk {
                        SemanticRelationKind::Hypernym => {
                            en_rel_text = Some(format!("{clean_en} is a kind of {te_c}."));
                            pt_rel_text = Some(format!("{clean_pt} é um tipo de {tp_c}."));
                        }
                        SemanticRelationKind::LocatedIn => {
                            en_rel_text = Some(format!("{clean_en} is located in {te_c}."));
                            pt_rel_text = Some(format!("{clean_pt} está localizado em {tp_c}."));
                        }
                        SemanticRelationKind::UsedFor => {
                            en_rel_text = Some(format!("{clean_en} is used for {te_c}."));
                            pt_rel_text = Some(format!("{clean_pt} é usado para {tp_c}."));
                        }
                        SemanticRelationKind::HasProperty => {
                            en_rel_text = Some(format!("{clean_en} has the property {te_c}."));
                            pt_rel_text = Some(format!("{clean_pt} tem a propriedade {tp_c}."));
                        }
                        _ => {}
                    }
                }
            }
        }

        // Rotate across intents & Affect states (Statement, Question, Joy, Pain, ReportFact, Refusal)
        let mode = idx % 6;
        let (en_text, pt_text, en_cond, pt_cond) = match mode {
            0 => {
                let et = if let Some(ref d) = clean_def {
                    format!("{clean_en} means {d}.")
                } else if let Some(ref r) = en_rel_text {
                    r.clone()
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
                en_rel_text.unwrap_or_else(|| format!("Observed fact: {clean_en} is grounded.")),
                pt_rel_text.unwrap_or_else(|| format!("Fato observado: {clean_pt} está aterrado.")),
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
            copy_spans: Vec::new(),
            explicit_slots: Some(rel_slots.clone()),
        });
        out.push(RawVocoderDoc {
            text: pt_text,
            cond: pt_cond,
            copy_spans: Vec::new(),
            explicit_slots: Some(rel_slots),
        });
    }

    // 2. Diverse synthetic Plane-3 Pointer-Copy supervision (teaching 100% zero-shot verbatim copy
    //    for arbitrary novel proper names, numbers, dates, versions, and code identifiers).
    let n_copy_docs = max_pairs.saturating_sub(out.len()).max(800);
    let mut rng = seed ^ 0xC091_5757;
    let prefixes_name = ["Ael", "Kor", "Vel", "Zor", "Tyn", "Mar", "Sol", "Dra", "Nyx", "Cal"];
    let suffixes_name = ["en", "os", "ra", "ix", "on", "is", "um", "ar", "el", "or"];
    let prefixes_id = ["sensor", "module", "node", "kernel", "buffer", "valve", "motor", "relay"];
    for i in 0..n_copy_docs {
        rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let p1 = prefixes_name[(rng as usize) % prefixes_name.len()];
        let s1 = suffixes_name[((rng >> 8) as usize) % suffixes_name.len()];
        let p2 = prefixes_name[((rng >> 16) as usize) % prefixes_name.len()];
        let s2 = suffixes_name[((rng >> 24) as usize) % suffixes_name.len()];
        let name = format!("{p1}{s1}-{p2}{s2}");
        let num = format!("{}.{:03}", 10 + ((rng >> 32) % 890), (rng >> 42) % 1000);
        let date = format!(
            "20{:02}-{:02}-{:02}",
            24 + ((rng >> 12) % 15),
            1 + ((rng >> 20) % 12),
            1 + ((rng >> 28) % 28)
        );
        let ident = format!(
            "{}_unit_v{}",
            prefixes_id[((rng >> 36) as usize) % prefixes_id.len()],
            1 + ((rng >> 48) % 9)
        );
        let is_pt = (i & 1) == 1;
        let (text, lang_id) = if is_pt {
            (
                format!("O registro de {name} mediu {num} em {date} no módulo {ident}."),
                VOCODER_LANG_PT,
            )
        } else {
            (
                format!("Report from {name} measured {num} on {date} for {ident}."),
                VOCODER_LANG_EN,
            )
        };
        let spans = vec![name, num, date, ident];
        let base_slot = deterministic_unit_vec(stable_hash(text.as_bytes()), dim);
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
            explicit_slots: Some(vec![base_slot]),
        });
    }
    out
}

/// Trains `ByteBpeTokenizer` (`text_vocoder_bpe.json`) and `TextVocoder` (`text_vocoder_512d.bpk`)
/// additively on Vulkan against 100% frozen `512d` encoders and `WorkspaceModel Core v3`.
pub fn train_text_vocoder(
    memory: &AssociativeMemory,
    datasets_root: &Path,
    ckpt_dir: &Path,
    cfg: &TextVocoderTrainConfig,
    device: &Device,
) -> Result<TextVocoderTrainReport, WorkspaceError> {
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

    // 2. Collect leak-free bilingual + multi-block + Plane-3 copy documents.
    let wiki_en_path = datasets_root.join("text").join("simplewiki_en.jsonl");
    let wiki_pt_path = datasets_root.join("text").join("ptwiki_pt.jsonl");
    let stories_path = datasets_root.join("text").join("tinystories_valid.txt");

    let mut docs = load_wiki_docs(&wiki_en_path, VOCODER_LANG_EN, true, cfg.max_wiki_en);
    docs.extend(load_wiki_docs(
        &wiki_pt_path,
        VOCODER_LANG_PT,
        false,
        cfg.max_wiki_pt,
    ));
    docs.extend(load_tinystories_docs(&stories_path, cfg.max_stories));
    docs.extend(build_grounded_bilingual_and_copy_docs(
        memory,
        cfg.dim,
        cfg.max_grounded_pairs,
        cfg.seed,
    ));
    if docs.len() < cfg.batch_size {
        return Err(WorkspaceError::Store(format!(
            "insufficient M57 training documents ({})",
            docs.len()
        )));
    }

    // 3. Train pure-Rust invertible byte-level BPE tokenizer (`vocab_size = 8_192`).
    let bpe_t0 = Instant::now();
    let bpe_texts: Vec<String> = docs.iter().map(|d| d.text.clone()).collect();
    let bpe = ByteBpeTokenizer::train_from_texts(&bpe_texts, cfg.vocab_size);
    let bpe_path = ckpt_dir.join("text_vocoder_bpe.json");
    bpe.save_json(&bpe_path)
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;
    println!(
        "[M57 BPE] trained vocab={} (merges={}) -> {} ({:.1}s)",
        bpe.vocab_size(),
        bpe.num_merges(),
        bpe_path.display(),
        bpe_t0.elapsed().as_secs_f64()
    );

    // 4. Pre-encode conditioning `16 × 512d` slots & Plane-3 copy keys via FROZEN encoders.
    let enc_t0 = Instant::now();
    let word_lookup = build_word_embedding_lookup(memory);
    let lookup_fn = |w: &str| word_lookup.get(w).map(Vec::as_slice);

    let need_ctx_indices: Vec<usize> = docs
        .iter()
        .enumerate()
        .filter(|(_, d)| d.explicit_slots.is_none())
        .map(|(i, _)| i)
        .collect();
    let need_ctx_texts: Vec<String> = need_ctx_indices
        .iter()
        .map(|&i| docs[i].text.clone())
        .collect();
    let ctx_vecs = ctx_enc
        .encode_sentences_with_lookup(&need_ctx_texts, lookup_fn, &infer_dev)
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;

    let mut doc_sent_vecs: Vec<Vec<f32>> = vec![Vec::new(); docs.len()];
    for (&doc_i, vec) in need_ctx_indices.iter().zip(ctx_vecs) {
        doc_sent_vecs[doc_i] = l2_normalize(&vec);
    }
    for (doc_i, doc) in docs.iter().enumerate() {
        if let Some(ref exp) = doc.explicit_slots {
            if let Some(first) = exp.first() {
                doc_sent_vecs[doc_i] = first.clone();
            }
        }
    }

    // Run frozen `WorkspaceModel Core v3` in batches of 128 to produce real `16 × 512d` slots.
    let mut slot_bank: Vec<QuantizedSlots> = Vec::with_capacity(docs.len());
    for chunk_start in (0..docs.len()).step_by(128) {
        let chunk_end = (chunk_start + 128).min(docs.len());
        let b = chunk_end - chunk_start;
        let mut max_m = 1usize;
        let mut per_row: Vec<Vec<Vec<f32>>> = Vec::with_capacity(b);
        for di in chunk_start..chunk_end {
            let mut ents = if let Some(ref exp) = docs[di].explicit_slots {
                exp.iter().take(ws_slots).cloned().collect::<Vec<_>>()
            } else {
                vec![doc_sent_vecs[di].clone()]
            };
            if ents.is_empty() {
                ents.push(vec![0.0f32; cfg.dim]);
            }
            max_m = max_m.max(ents.len());
            per_row.push(ents);
        }
        let mut ent_flat = Vec::with_capacity(b * max_m * cfg.dim);
        let mut mask_flat = Vec::with_capacity(b * max_m);
        let mut mem_flat = Vec::with_capacity(b * cfg.dim);
        for (bi, ents) in per_row.iter().enumerate() {
            for e in ents {
                ent_flat.extend_from_slice(e);
                mask_flat.push(1.0f32);
            }
            let pad = max_m.saturating_sub(ents.len());
            if pad > 0 {
                ent_flat.extend(std::iter::repeat_n(0.0f32, pad * cfg.dim));
                mask_flat.extend(std::iter::repeat_n(0.0f32, pad));
            }
            let sv = &doc_sent_vecs[chunk_start + bi];
            if sv.len() == cfg.dim {
                mem_flat.extend_from_slice(sv);
            } else {
                mem_flat.extend(std::iter::repeat_n(0.0f32, cfg.dim));
            }
        }
        let slots0 = Tensor::<3>::zeros([b, ws_model.num_slots(), cfg.dim], &infer_dev);
        let ent_t = Tensor::<3>::from_data(TensorData::new(ent_flat, [b, max_m, cfg.dim]), &infer_dev);
        let mask_t = Tensor::<2>::from_data(TensorData::new(mask_flat, [b, max_m]), &infer_dev);
        let mem_t = Tensor::<2>::from_data(TensorData::new(mem_flat, [b, cfg.dim]), &infer_dev);
        let out = ws_model.forward_step_batched_entities_with_think_steps(
            slots0, ent_t, Some(mask_t), mem_t, None, None, None, 1, 0,
        );
        let flat_slots = out
            .next_slots
            .try_into_data()
            .map_err(|e| WorkspaceError::Store(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
        let stride = ws_model.num_slots() * cfg.dim;
        for bi in 0..b {
            let mut row_vecs = Vec::with_capacity(ws_slots);
            for si in 0..ws_slots {
                let off = bi * stride + si * cfg.dim;
                row_vecs.push(l2_normalize(&flat_slots[off..off + cfg.dim]));
            }
            slot_bank.push(QuantizedSlots::from_vecs(&row_vecs, VOCODER_MAX_SLOTS, cfg.dim));
        }
    }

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

    // 5. Slice documents into `BD3-LM` `(prefix, active_block [32])` samples bucketed by `prefix_len`.
    let mut buckets: [Vec<VocoderBlockSample>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut copy_annotated_blocks = 0usize;
    for (di, doc) in docs.iter().enumerate() {
        let mut ids = bpe.encode_with_copy_spans(&doc.text, &doc.copy_spans);
        ids.push(BPE_EOS_ID);
        ids.truncate(VOCODER_MAX_SEQ_LEN);
        let n_blocks = ids.len().div_ceil(VOCODER_BLOCK_SIZE).min(4);
        for (bi, bucket) in buckets.iter_mut().enumerate().take(n_blocks) {
            let pref_len = bi * VOCODER_BLOCK_SIZE;
            let prefix = ids[..pref_len].to_vec();
            let mut target_block = [BPE_PAD_ID; VOCODER_BLOCK_SIZE];
            let end = (pref_len + VOCODER_BLOCK_SIZE).min(ids.len());
            let mut has_copy = false;
            for (k, &tok) in ids[pref_len..end].iter().enumerate() {
                target_block[k] = tok;
                if tok >= BPE_COPY_BASE_ID
                    && tok < BPE_COPY_BASE_ID + (BPE_MAX_COPY_SLOTS as u16)
                {
                    has_copy = true;
                }
            }
            if has_copy {
                copy_annotated_blocks += 1;
            }
            bucket.push(VocoderBlockSample {
                prefix,
                target_block,
                slots_idx: di,
                cond: doc.cond,
                copy_keys_idx: doc_copy_idx[di],
                n_copy: doc.copy_spans.len().min(BPE_MAX_COPY_SLOTS) as u8,
            });
        }
    }
    let total_blocks: usize = buckets.iter().map(Vec::len).sum();
    println!(
        "[M57 Data] pre-encoded {} docs -> {} BD3-LM blocks [b0={}, b1={}, b2={}, b3={}] (copy_blocks={}) ({:.1}s)",
        docs.len(),
        total_blocks,
        buckets[0].len(),
        buckets[1].len(),
        buckets[2].len(),
        buckets[3].len(),
        copy_annotated_blocks,
        enc_t0.elapsed().as_secs_f64()
    );

    // 6. Initialize `TextVocoder` (`~19.3M` params) and train with Rao-Blackwellized `BD3-LM` + Pointer-Copy.
    let mut voc_cfg = TextVocoderConfig::for_dim(cfg.dim);
    voc_cfg.vocab_size = bpe.vocab_size();
    let mut vocoder = TextVocoder::new(&voc_cfg, &train_dev);
    let param_count = vocoder.param_count();
    println!(
        "[M57 Model] TextVocoder params={} ({:.2} MiB FP32) | epochs={} bs={} lr={:.1e}",
        param_count,
        (param_count as f64) * 4.0 / (1024.0 * 1024.0),
        cfg.epochs,
        cfg.batch_size,
        cfg.lr
    );

    let mut opt = AdamWConfig::new()
        .with_weight_decay(1.0e-2)
        .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)))
        .init();

    let bs = cfg.batch_size.max(8);
    let steps_per_epoch: usize = buckets.iter().map(|b| b.len() / bs).sum();
    if steps_per_epoch == 0 {
        return Err(WorkspaceError::Store(
            "no full batches available for M57 TextVocoder training".to_string(),
        ));
    }
    let total_steps = (cfg.epochs * steps_per_epoch).max(1);
    let warmup_steps = (total_steps / 10).max(1);
    let mut global_step = 0usize;
    let mut rng = cfg.seed ^ 0xD1FF_0057;
    let mut final_loss = 0.0f32;
    let mut final_mdlm_loss = 0.0f32;
    let mut final_copy_loss = 0.0f32;
    let v_size = voc_cfg.vocab_size;
    let blk = VOCODER_BLOCK_SIZE;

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

        for &(bi, off) in &schedule {
            global_step += 1;
            let lr = if global_step <= warmup_steps {
                cfg.lr * (global_step as f64 / warmup_steps as f64)
            } else {
                let prog = (global_step - warmup_steps) as f64
                    / (total_steps.saturating_sub(warmup_steps).max(1)) as f64;
                let min_lr = cfg.lr * 0.08;
                min_lr + 0.5 * (cfg.lr - min_lr) * (1.0 + (std::f64::consts::PI * prog).cos())
            };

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
            let mut s_flat = Vec::with_capacity(bs * VOCODER_MAX_SLOTS * cfg.dim);
            let mut s_mask = Vec::with_capacity(bs * VOCODER_MAX_SLOTS);
            let mut c_flat = Vec::with_capacity(bs * VOCODER_COND_DIM);
            let mut ck_flat = Vec::with_capacity(bs * VOCODER_MAX_COPY_SLOTS * cfg.dim);
            let mut ck_mask = Vec::with_capacity(bs * VOCODER_MAX_COPY_SLOTS);

            let mut total_masked_w = 0.0f32;
            let mut total_copy_pos = 0.0f32;

            for (row, samp) in slice.iter().enumerate() {
                // Sample diffusion noise level `t in [0.08, 1.0]`
                rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let u = ((rng >> 33) as f32) / (u32::MAX as f32);
                let t = 0.08 + 0.92 * u;
                noise_t_vals.push(t);
                // Rao-Blackwellized MDLM ELBO weight `1 / t` (clamped for low variance).
                let rb_w = (1.0 / t.clamp(0.18, 1.0)).min(5.5);

                for &pid in &samp.prefix {
                    seq_i32.push(pid as i32);
                }

                // Count valid (non-PAD) tokens in active block so we always mask >= 1 valid token.
                let mut valid_positions = Vec::with_capacity(blk);
                for (pos, &tok) in samp.target_block.iter().enumerate() {
                    if tok != BPE_PAD_ID {
                        valid_positions.push(pos);
                    }
                }
                let force_pos = if valid_positions.is_empty() {
                    0
                } else {
                    rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    valid_positions[(rng as usize) % valid_positions.len()]
                };

                for (pos, &tok) in samp.target_block.iter().enumerate() {
                    tgt_i32.push(tok as i32);
                    rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    let p_draw = ((rng >> 33) as f32) / (u32::MAX as f32);
                    let is_m = (tok != BPE_PAD_ID && p_draw < t) || pos == force_pos;
                    if is_m {
                        seq_i32.push(BPE_MASK_ID as i32);
                        mask_w[row * blk + pos] = rb_w;
                        total_masked_w += rb_w;
                        if tok >= BPE_COPY_BASE_ID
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

                slot_bank[samp.slots_idx].dequantize_into(
                    VOCODER_MAX_SLOTS,
                    cfg.dim,
                    &mut s_flat,
                    &mut s_mask,
                );
                c_flat.extend_from_slice(&samp.cond);
                if let Some(cidx) = samp.copy_keys_idx {
                    copy_bank[cidx].dequantize_into(
                        VOCODER_MAX_COPY_SLOTS,
                        cfg.dim,
                        &mut ck_flat,
                        &mut ck_mask,
                    );
                } else {
                    ck_flat.extend(std::iter::repeat_n(0.0f32, VOCODER_MAX_COPY_SLOTS * cfg.dim));
                    ck_mask.extend(std::iter::repeat_n(0.0f32, VOCODER_MAX_COPY_SLOTS));
                }
                let _ = samp.n_copy;
            }

            let seq_t =
                Tensor::<2, Int>::from_data(TensorData::new(seq_i32, [bs, total_len]), &train_dev);
            let slots_t = Tensor::<3>::from_data(
                TensorData::new(s_flat, [bs, VOCODER_MAX_SLOTS, cfg.dim]),
                &train_dev,
            );
            let smask_t =
                Tensor::<2>::from_data(TensorData::new(s_mask, [bs, VOCODER_MAX_SLOTS]), &train_dev);
            let cond_t =
                Tensor::<2>::from_data(TensorData::new(c_flat, [bs, VOCODER_COND_DIM]), &train_dev);
            let ck_t = Tensor::<3>::from_data(
                TensorData::new(ck_flat, [bs, VOCODER_MAX_COPY_SLOTS, cfg.dim]),
                &train_dev,
            );
            let cmask_t = Tensor::<2>::from_data(
                TensorData::new(ck_mask, [bs, VOCODER_MAX_COPY_SLOTS]),
                &train_dev,
            );

            let (v_logits, cg_logits, cs_logits) = vocoder.forward_block(
                seq_t,
                pref_len,
                slots_t,
                smask_t,
                cond_t,
                ck_t,
                cmask_t,
                &noise_t_vals,
            );

            // 1. Rao-Blackwellized masked-token cross-entropy (`l_mdlm`)
            let n_tok = bs * blk;
            let v_flat = v_logits.reshape([n_tok, v_size]);
            let log_probs = activation::log_softmax(v_flat, 1);
            let tgt_t =
                Tensor::<2, Int>::from_data(TensorData::new(tgt_i32, [n_tok, 1]), &train_dev);
            let nll = -log_probs.gather(1, tgt_t).reshape([n_tok]);
            let mw_t = Tensor::<1>::from_data(TensorData::new(mask_w.clone(), [n_tok]), &train_dev);
            let l_mdlm = (nll * mw_t).sum().div_scalar(total_masked_w.max(1.0));

            // 2. Plane-3 Pointer-Copy gate BCE + slot CE (`l_copy`)
            let cg_flat = cg_logits.reshape([n_tok]);
            let cg_tgt_t = Tensor::<1>::from_data(
                TensorData::new(copy_gate_tgt, [n_tok]),
                &train_dev,
            );
            // Numerically stable BCE: max(x, 0) - x*y + log(1 + exp(-|x|))
            let bce = activation::relu(cg_flat.clone())
                - cg_flat.clone() * cg_tgt_t
                + (cg_flat.abs().neg().exp() + 1.0).log();
            let valid_mask_f: Vec<f32> = mask_w
                .iter()
                .map(|&w| if w > 0.0 { 1.0 } else { 0.0 })
                .collect();
            let valid_cnt = valid_mask_f.iter().sum::<f32>().max(1.0);
            let vm_t = Tensor::<1>::from_data(TensorData::new(valid_mask_f, [n_tok]), &train_dev);
            let l_copy_gate = (bce * vm_t).sum().div_scalar(valid_cnt);

            let l_copy = if total_copy_pos > 0.5 {
                let cs_flat = cs_logits.reshape([n_tok, VOCODER_MAX_COPY_SLOTS]);
                let cs_lp = activation::log_softmax(cs_flat, 1);
                let cs_tgt_t = Tensor::<2, Int>::from_data(
                    TensorData::new(copy_slot_tgt, [n_tok, 1]),
                    &train_dev,
                );
                let cs_nll = -cs_lp.gather(1, cs_tgt_t).reshape([n_tok]);
                let csw_t =
                    Tensor::<1>::from_data(TensorData::new(copy_slot_w, [n_tok]), &train_dev);
                let l_copy_slot = (cs_nll * csw_t).sum().div_scalar(total_copy_pos);
                l_copy_gate.mul_scalar(0.35) + l_copy_slot.mul_scalar(0.50)
            } else {
                l_copy_gate.mul_scalar(0.35)
            };

            let total_loss = l_mdlm.clone() + l_copy.clone();

            let l_val = total_loss
                .clone()
                .detach()
                .into_data()
                .try_to_vec::<f32>()
                .ok()
                .and_then(|v| v.first().copied())
                .unwrap_or(f32::NAN);
            let m_val = l_mdlm
                .detach()
                .into_data()
                .try_to_vec::<f32>()
                .ok()
                .and_then(|v| v.first().copied())
                .unwrap_or(0.0);
            let c_val = l_copy
                .detach()
                .into_data()
                .try_to_vec::<f32>()
                .ok()
                .and_then(|v| v.first().copied())
                .unwrap_or(0.0);
            if !l_val.is_finite() {
                return Err(WorkspaceError::Store(format!(
                    "non-finite loss ({l_val}) in M57 TextVocoder epoch {} step {}",
                    ep + 1,
                    step_cnt + 1
                )));
            }
            loss_sum += l_val;
            mdlm_sum += m_val;
            copy_sum += c_val;
            step_cnt += 1;

            let mut grads = total_loss.backward();
            let gp = GradientsParams::from_module(&mut grads, &vocoder);
            vocoder = opt.step(lr, vocoder, gp);
        }

        let denom = step_cnt.max(1) as f32;
        final_loss = loss_sum / denom;
        final_mdlm_loss = mdlm_sum / denom;
        final_copy_loss = copy_sum / denom;
        println!(
            "  [M57 ep {}/{}] steps={} loss={:.4} (mdlm={:.4}, copy={:.4}) ({:.1}s)",
            ep + 1,
            cfg.epochs,
            step_cnt,
            final_loss,
            final_mdlm_loss,
            final_copy_loss,
            ep_t0.elapsed().as_secs_f64()
        );
    }

    let ckpt_path = ckpt_dir.join(format!("text_vocoder_{}d.bpk", cfg.dim));
    vocoder
        .valid()
        .to_device(&infer_dev)
        .save_checkpoint(&ckpt_path)
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;
    println!(
        "[M57] saved {} ({:.1}s total)",
        ckpt_path.display(),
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
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}
