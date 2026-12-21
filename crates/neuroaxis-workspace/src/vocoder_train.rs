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
    VOCODER_INTENT_NARRATIVE, VOCODER_INTENT_REFUSAL, VOCODER_INTENT_REPORT_FACT,
    VOCODER_INTENT_STATEMENT, VOCODER_LANG_EN, VOCODER_LANG_OTHER, VOCODER_LANG_PT,
    VOCODER_MAX_COPY_SLOTS, VOCODER_MAX_SLOTS, VocoderOptimizerKind, build_vocoder_cond_vec,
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
            is_grounded: false,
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
        VOCODER_INTENT_NARRATIVE,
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
                        is_grounded: false,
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

    // 2. Collect leak-free multilingual + multi-block + Plane-3 copy documents dynamically.
    let text_dir = datasets_root.join("text");
    let stories_path = text_dir.join("tinystories_valid.txt");

    let mut docs = Vec::new();
    for (lang_tag, wiki_path) in neuroaxis_ingest::discover_text_shards_in_dir(&text_dir) {
        let (lang_id, skip_mod10_zero, limit) = match lang_tag.as_str() {
            "en" => (VOCODER_LANG_EN, true, cfg.max_wiki_en),
            "pt" => (VOCODER_LANG_PT, false, cfg.max_wiki_pt),
            "es" => (neuroaxis_grounding::VOCODER_LANG_ES, false, cfg.max_wiki_pt),
            "de" => (neuroaxis_grounding::VOCODER_LANG_DE, false, cfg.max_wiki_pt),
            _ => (VOCODER_LANG_OTHER, false, cfg.max_wiki_pt),
        };
        docs.extend(load_wiki_docs(&wiki_path, lang_id, skip_mod10_zero, limit));
    }
    let oasst_docs = load_oasst1_dialogue_docs(datasets_root, cfg.max_oasst_per_lang, None);
    println!(
        "[M99 Data] loaded {} OpenAssistant oasst1 (Apache-2.0) short dialogue turns",
        oasst_docs.len()
    );
    docs.extend(oasst_docs);
    docs.extend(load_tinystories_docs(&stories_path, cfg.max_stories));
    docs.extend(build_grounded_bilingual_and_copy_docs(
        memory,
        cfg.dim,
        cfg.max_grounded_pairs,
        cfg.seed,
    ));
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
    let warm_src = ckpt_dir.join(format!("text_vocoder_{}d.bpk", cfg.dim));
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
    let blk = cfg.block_size.clamp(8, VOCODER_BLOCK_SIZE);
    voc_cfg.block_size = blk;
    let n_buckets = (voc_cfg.max_seq_len / blk).clamp(4, 6);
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
                let min_lr = cfg.lr * 0.05;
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
                // Sample diffusion noise level `t in [0.08, 1.0]`, with 15% full-block `t = 1.0`
                // cold-start supervision matching inference step 0.
                let r_t = splitmix64_next(&mut rng);
                let u = ((r_t >> 33) as f32) / (u32::MAX as f32);
                let t = if u < 0.15 { 1.0 } else { 0.08 + 0.92 * u };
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
                    let r_fp = splitmix64_next(&mut rng);
                    valid_positions[(r_fp as usize) % valid_positions.len()]
                };

                for (pos, &tok) in samp.target_block.iter().enumerate() {
                    tgt_i32.push(tok as i32);
                    let r_p = splitmix64_next(&mut rng);
                    let p_draw = ((r_p >> 33) as f32) / (u32::MAX as f32);
                    // Textbook LLaDA/BD3-LM masked-PAD: mask ALL 32 positions including BPE_PAD_ID
                    // so the model learns exact length termination from (slots, cond) instead of
                    // reading unmasked PAD boundaries.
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

            let (h_blk, cg_logits, cs_logits) = vocoder.forward_block_backbone(
                seq_t,
                pref_len,
                slots_t,
                smask_t,
                cond_t,
                ck_t,
                cmask_t,
                &noise_t_vals,
            );

            // 1. Rao-Blackwellized masked-token cross-entropy (`l_mdlm`), restricting the expensive
            //    `[n_tok, d_model] -> [n_tok, vocab_size]` projection strictly to masked positions.
            let n_tok = bs * blk;
            let mut masked_idx: Vec<i32> = Vec::with_capacity(n_tok);
            let mut masked_tgt: Vec<i32> = Vec::with_capacity(n_tok);
            let mut masked_w: Vec<f32> = Vec::with_capacity(n_tok);
            for (idx, &w) in mask_w.iter().enumerate() {
                if w > 0.0 {
                    masked_idx.push(idx as i32);
                    masked_tgt.push(tgt_i32[idx]);
                    masked_w.push(w);
                }
            }
            let n_masked = masked_idx.len();
            let l_mdlm = if n_masked > 0 {
                let d_model = voc_cfg.d_model;
                let idx_t = Tensor::<1, Int>::from_data(
                    TensorData::new(masked_idx, [n_masked]),
                    &train_dev,
                );
                let h_sel = h_blk.reshape([n_tok, d_model]).select(0, idx_t);
                let v_sel = vocoder.forward_lm_head_2d(h_sel).cast(FloatDType::F32);
                let log_probs = activation::log_softmax(v_sel, 1);
                let tgt_t = Tensor::<2, Int>::from_data(
                    TensorData::new(masked_tgt, [n_masked, 1]),
                    &train_dev,
                );
                let nll = -log_probs.gather(1, tgt_t).reshape([n_masked]);
                let mw_t =
                    Tensor::<1>::from_data(TensorData::new(masked_w, [n_masked]), &train_dev)
                        .cast(FloatDType::F32);
                (nll * mw_t).sum().div_scalar(total_masked_w.max(1.0))
            } else {
                let v_flat = vocoder
                    .forward_lm_head(h_blk)
                    .reshape([n_tok, v_size])
                    .cast(FloatDType::F32);
                let log_probs = activation::log_softmax(v_flat, 1);
                let tgt_t =
                    Tensor::<2, Int>::from_data(TensorData::new(tgt_i32, [n_tok, 1]), &train_dev);
                let nll = -log_probs.gather(1, tgt_t).reshape([n_tok]);
                let mw_t =
                    Tensor::<1>::from_data(TensorData::new(mask_w.clone(), [n_tok]), &train_dev)
                        .cast(FloatDType::F32);
                (nll * mw_t).sum().div_scalar(total_masked_w.max(1.0))
            };

            // 2. Plane-3 Pointer-Copy gate BCE + slot CE (`l_copy`, computed in FP32 for BF16 parity)
            let cg_flat = cg_logits.reshape([n_tok]).cast(FloatDType::F32);
            let cg_tgt_t = Tensor::<1>::from_data(
                TensorData::new(copy_gate_tgt, [n_tok]),
                &train_dev,
            )
            .cast(FloatDType::F32);
            // Numerically stable BCE: max(x, 0) - x*y + log(1 + exp(-|x|))
            let bce = activation::relu(cg_flat.clone())
                - cg_flat.clone() * cg_tgt_t
                + (cg_flat.abs().neg().exp() + 1.0).log();
            let valid_mask_f: Vec<f32> = mask_w
                .iter()
                .map(|&w| if w > 0.0 { 1.0 } else { 0.0 })
                .collect();
            let valid_cnt = valid_mask_f.iter().sum::<f32>().max(1.0);
            let vm_t = Tensor::<1>::from_data(TensorData::new(valid_mask_f, [n_tok]), &train_dev)
                .cast(FloatDType::F32);
            let l_copy_gate = (bce * vm_t).sum().div_scalar(valid_cnt);

            let l_copy = if total_copy_pos > 0.5 {
                let cs_flat = cs_logits
                    .reshape([n_tok, VOCODER_MAX_COPY_SLOTS])
                    .cast(FloatDType::F32);
                let cs_lp = activation::log_softmax(cs_flat, 1);
                let cs_tgt_t = Tensor::<2, Int>::from_data(
                    TensorData::new(copy_slot_tgt, [n_tok, 1]),
                    &train_dev,
                );
                let cs_nll = -cs_lp.gather(1, cs_tgt_t).reshape([n_tok]);
                let csw_t =
                    Tensor::<1>::from_data(TensorData::new(copy_slot_w, [n_tok]), &train_dev)
                        .cast(FloatDType::F32);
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
                .convert::<f32>()
                .try_to_vec::<f32>()
                .ok()
                .and_then(|v| v.first().copied())
                .unwrap_or(f32::NAN);
            let m_val = l_mdlm
                .detach()
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .ok()
                .and_then(|v| v.first().copied())
                .unwrap_or(0.0);
            let c_val = l_copy
                .detach()
                .into_data()
                .convert::<f32>()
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

        // Strict held-out 5% validation pass split into grounded (`val_gnd`) vs open-domain prose (`val_prose`).
        let eval_voc = vocoder.valid();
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
                let (h_blk, cg_logits, _) = eval_voc.forward_block_backbone(
                    seq_t,
                    vpref_len,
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
                let log_probs = activation::log_softmax(v_sel, 1);
                let tgt_t = Tensor::<2, Int>::from_data(
                    TensorData::new(vmasked_tgt, [vn_masked, 1]),
                    &infer_dev,
                );
                let nll = -log_probs.gather(1, tgt_t).reshape([vn_masked]);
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
    pub max_wiki_per_lang: usize,
    pub seed: u64,
}

impl Default for VocoderAdapterTrainConfig {
    fn default() -> Self {
        Self {
            dim: DEFAULT_CONCEPT_DIM,
            epochs: 6,
            batch_size: 32,
            lr: 2.0e-4,
            langs: vec!["en".into(), "pt".into(), "es".into(), "de".into()],
            max_oasst_per_lang: 3_000,
            max_wiki_per_lang: 2_000,
            seed: 99,
        }
    }
}

#[derive(Debug, Clone)]
pub struct VocoderAdapterTrainReport {
    pub per_lang: Vec<(String, usize, f32, f32, f64)>, // (lang, params, final_loss, best_val_loss, secs)
    pub bank_entries: usize,
}

/// Trains detached per-language residual adapters (`<= 20 MB` FP32 each) on top of a strictly
/// frozen `TextVocoder` checkpoint, and writes `construction_bank.json`.
pub fn train_vocoder_lang_adapters(
    memory: &AssociativeMemory,
    datasets_root: &Path,
    ckpt_dir: &Path,
    cfg: &VocoderAdapterTrainConfig,
    device: &Device,
) -> Result<VocoderAdapterTrainReport, WorkspaceError> {
    use burn::nn::loss::CrossEntropyLossConfig;
    use burn::optim::{AdamWConfig, GradientsParams};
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
    let v_size = voc_cfg.vocab_size;
    let word_lookup = build_word_embedding_lookup(memory);
    let lookup_fn = |w: &str| word_lookup.get(w).map(Vec::as_slice);
    let text_dir = datasets_root.join("text");
    let shards = neuroaxis_ingest::discover_text_shards_in_dir(&text_dir);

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
        let mut docs = load_oasst1_dialogue_docs(datasets_root, cfg.max_oasst_per_lang, Some(&short));
        for (st, sp) in &shards {
            if st.as_str().eq_ignore_ascii_case(&short) {
                docs.extend(load_wiki_docs(sp, lang_id, short == "en", cfg.max_wiki_per_lang));
            }
        }
        if docs.len() < cfg.batch_size {
            println!("[M99 Adapter:{short}] skipped (only {} docs)", docs.len());
            continue;
        }
        let slot_inputs: Vec<(&str, Option<&[Vec<f32>]>)> = docs
            .iter()
            .map(|d| (d.text.as_str(), d.explicit_slots.as_deref()))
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
        for (di, doc) in docs.iter().enumerate() {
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
                is_grounded: true,
            };
            if di % 10 == 0 {
                val_samps.push(samp);
            } else {
                train_samps.push(samp);
            }
        }

        let adp_cfg = TextVocoderLangAdapterConfig::for_vocoder(&short, &voc_cfg);
        let adp_path = ckpt_dir.join(format!("text_vocoder_adapter_{short}_{}d.bpk", cfg.dim));
        let mut adapter = TextVocoderLangAdapter::new(&adp_cfg, &train_dev);
        let params = adapter.param_count();
        let mut optim = AdamWConfig::new().with_weight_decay(1e-2).init();
        let ce = CrossEntropyLossConfig::new().init(&train_dev);

        let mut rng = cfg.seed ^ ((lang_id as u64 + 1) * 0xA1B2_C3D4);
        let bs = cfg.batch_size.min(train_samps.len()).max(4);
        let mut best_val = f32::INFINITY;
        let mut last_loss = 0.0f32;
        println!(
            "[M99 Adapter:{short}] params={} ({:.2} MiB FP32) train={} val={} blk={blk}",
            params,
            (params as f64) * 4.0 / (1024.0 * 1024.0),
            train_samps.len(),
            val_samps.len()
        );

        let voc_ad = TextVocoder::new(&voc_cfg, &train_dev)
            .load_checkpoint(&voc_path)
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
        let nb_per_ep = train_samps.len() / bs;
        let total_steps = (cfg.epochs * nb_per_ep).max(1);
        let mut global_step = 0usize;
        for ep in 0..cfg.epochs {
            deterministic_shuffle(&mut train_samps, rng ^ (ep as u64 * 997));
            let nb = train_samps.len() / bs;
            let mut ep_sum = 0.0f32;
            for bidx in 0..nb {
                global_step += 1;
                let prog = ((global_step - 1) as f64) / (total_steps as f64);
                let step_lr = cfg.lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f64::consts::PI * prog).cos()));
                let slice = &train_samps[bidx * bs..(bidx + 1) * bs];
                let mut seq_i32 = Vec::with_capacity(bs * blk);
                let mut tgt_i32 = Vec::with_capacity(bs * blk);
                let mut mask_w = Vec::with_capacity(bs * blk);
                let mut s_flat = Vec::with_capacity(bs * VOCODER_MAX_SLOTS * cfg.dim);
                let mut s_mask = Vec::with_capacity(bs * VOCODER_MAX_SLOTS);
                let mut c_flat = Vec::with_capacity(bs * VOCODER_COND_DIM);
                let mut t_vals = Vec::with_capacity(bs);
                let mut m_cnt = 0.0f32;
                for samp in slice {
                    // M99b: realistic partial-mask canvas infilling `t in [0.15, 0.55]` (masked-only loss).
                    let u = ((splitmix64_next(&mut rng) >> 33) as f32) / (u32::MAX as f32);
                    let t = 0.15 + 0.40 * u;
                    t_vals.push(t);
                    let mut row_masked = false;
                    let start_idx = tgt_i32.len();
                    for &tok in &samp.target_block {
                        let p = ((splitmix64_next(&mut rng) >> 33) as f32) / (u32::MAX as f32);
                        let is_m = p < t && tok != BPE_PAD_ID;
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
                let tgt_t = Tensor::<1, Int>::from_data(TensorData::new(tgt_i32, [bs * blk]), &train_dev);
                let mw_t = Tensor::<1>::from_data(TensorData::new(mask_w, [bs * blk]), &train_dev);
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

                let (h_blk, _, _) = voc_ad.forward_block_backbone_with_adapter(
                    seq_t,
                    0,
                    slots_t,
                    smask_t,
                    cond_t,
                    ck_t,
                    cm_t,
                    &t_vals,
                    Some(&adapter),
                );
                let logits = voc_ad
                    .forward_lm_head_with_adapter(h_blk, Some(&adapter))
                    .reshape([bs * blk, v_size]);
                let log_p = burn::tensor::activation::log_softmax(logits, 1);
                let tgt_2d = tgt_t.reshape([bs * blk, 1]);
                let nll = log_p.gather(1, tgt_2d).squeeze_dim::<1>(1).neg();
                let loss = (nll * mw_t).sum().div_scalar(m_cnt.max(1.0));
                let _ = &ce;
                let lv = loss
                    .clone()
                    .into_data()
                    .convert::<f32>()
                    .try_to_vec::<f32>()
                    .ok()
                    .and_then(|v| v.first().copied())
                    .unwrap_or(0.0);
                if lv.is_finite() {
                    ep_sum += lv;
                    let grads = loss.backward();
                    let gp = GradientsParams::from_grads(grads, &adapter);
                    adapter = optim.step(step_lr, adapter, gp);
                }
            }
            last_loss = if nb > 0 { ep_sum / (nb as f32) } else { 0.0 };
            let val_loss = {
                let eval_adp = adapter.valid().to_device(&infer_dev);
                let ce_eval = CrossEntropyLossConfig::new().init(&infer_dev);
                let vbs = bs.min(val_samps.len()).max(1);
                let vn = val_samps.len() / vbs;
                let mut vs = 0.0f32;
                let mut val_rng = cfg.seed ^ 0x5A17_0035 ^ (lang_id as u64);
                for vi in 0..vn.min(8) {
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
                            let is_m = p < 0.35 && tok != BPE_PAD_ID;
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
                    let tgt_t = Tensor::<1, Int>::from_data(TensorData::new(tgt_i32, [vbs * blk]), &infer_dev);
                    let vmw_t = Tensor::<1>::from_data(TensorData::new(mask_w, [vbs * blk]), &infer_dev);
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
                    let (h_blk, _, _) = frozen_voc.forward_block_backbone_with_adapter(
                        seq_t,
                        0,
                        slots_t,
                        smask_t,
                        cond_t,
                        ck_t,
                        cm_t,
                        &vec![0.35f32; vbs],
                        Some(&eval_adp),
                    );
                    let logits = frozen_voc
                        .forward_lm_head_with_adapter(h_blk, Some(&eval_adp))
                        .reshape([vbs * blk, v_size]);
                    let log_p = burn::tensor::activation::log_softmax(logits, 1);
                    let tgt_2d = tgt_t.reshape([vbs * blk, 1]);
                    let nll = log_p.gather(1, tgt_2d).squeeze_dim::<1>(1).neg();
                    let vl = (nll * vmw_t)
                        .sum()
                        .div_scalar(vm_cnt.max(1.0))
                        .into_data()
                        .convert::<f32>()
                        .try_to_vec::<f32>()
                        .ok()
                        .and_then(|v| v.first().copied())
                        .unwrap_or(0.0);
                    let _ = &ce_eval;
                    vs += vl;
                }
                if vn.min(8) > 0 { vs / (vn.min(8) as f32) } else { last_loss }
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
                "  [M99 Adapter:{short} ep {}/{}] train={last_loss:.4} val={val_loss:.4}{mark}",
                ep + 1,
                cfg.epochs
            );
        }
        per_lang.push((short, params, last_loss, best_val, lt0.elapsed().as_secs_f64()));
    }

    let bank = EpisodicConstructionBank::default_multilingual();
    let bank_path = ckpt_dir.join("construction_bank.json");
    let _ = bank.save_json(&bank_path);
    let _ = DEFAULT_CONSTRUCTION_BANK_REL;
    Ok(VocoderAdapterTrainReport {
        per_lang,
        bank_entries: bank.entries.len(),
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
}
