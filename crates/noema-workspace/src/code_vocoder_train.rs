//! Leak-Free Additive Rust & Python Trainer for [`TextVocoder`] (`CodeVocoder`, `M58`, `D-044`, `R-092`).
//!
//! Strictly additive & leak-free:
//! - Reuses the exact shared `~19.5M` (`74.40 MiB` FP32) `BD3-LM` + Plane-3 Pointer-Copy
//!   architecture (`code_vocoder_512d.bpk` + `code_vocoder_bpe.json`).
//! - Keeps ALL M50/M51/M55/M56/M57 checkpoints 100% FROZEN (`0` core or encoder writes).
//! - Trains on local open Rust/Python shards + diverse procedural scoped Rust & Python
//!   algorithmic & AST-hole synthesis examples (strictly disjoint from all held-out
//!   `code-synth-demo` function/variable names & specs), mixing 60% Rao-Blackwellized `MDLM`
//!   noise masks with 40% contiguous AST-hole masks + Plane-3 symbol-table copy supervision.

use std::fs;
use std::path::Path;
use std::time::Instant;

use burn::grad_clipping::GradientClippingConfig;
use burn::optim::{AdamWConfig, GradientsParams};
use burn::prelude::*;
use burn::tensor::{Int, TensorData, activation};
use noema_core::{DEFAULT_CONCEPT_DIM, l2_normalize};
use noema_grounding::{
    BPE_COPY_BASE_ID, BPE_DEFAULT_VOCAB_SIZE, BPE_EOS_ID, BPE_MASK_ID, BPE_MAX_COPY_SLOTS,
    BPE_PAD_ID, ByteBpeTokenizer, ContextualTextConfig, ContextualTextEncoder, TextVocoder,
    TextVocoderConfig, VOCODER_BLOCK_SIZE, VOCODER_COND_DIM, VOCODER_INTENT_CODE,
    VOCODER_LANG_CODE, VOCODER_MAX_COPY_SLOTS, VOCODER_MAX_SEQ_LEN, VOCODER_MAX_SLOTS,
    build_vocoder_cond_vec,
};
use noema_memory::AssociativeMemory;

use crate::model::{WorkspaceConfig, WorkspaceError, WorkspaceModel};
use crate::text_train::build_word_embedding_lookup;

/// Training hyperparameters for [`train_code_vocoder`].
#[derive(Debug, Clone)]
pub struct CodeVocoderTrainConfig {
    pub dim: usize,
    pub vocab_size: usize,
    pub epochs: usize,
    pub batch_size: usize,
    pub lr: f64,
    pub num_procedural_samples: usize,
    pub seed: u64,
}

impl Default for CodeVocoderTrainConfig {
    fn default() -> Self {
        Self {
            dim: DEFAULT_CONCEPT_DIM,
            vocab_size: BPE_DEFAULT_VOCAB_SIZE,
            epochs: 8,
            batch_size: 32,
            lr: 4.0e-4,
            num_procedural_samples: 10_000,
            seed: 58,
        }
    }
}

/// Summary report emitted by [`train_code_vocoder`].
#[derive(Debug, Clone)]
pub struct CodeVocoderTrainReport {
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

    fn dequantize_into(
        &self,
        max_slots: usize,
        dim: usize,
        dst: &mut Vec<f32>,
        mask: &mut Vec<f32>,
    ) {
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

struct RawCodeDoc {
    goal: String,
    code: String,
    symbols: Vec<String>,
    cond: [f32; VOCODER_COND_DIM],
}

struct CodeBlockSample {
    prefix: Vec<u16>,
    target_block: [u16; VOCODER_BLOCK_SIZE],
    slots_idx: usize,
    cond: [f32; VOCODER_COND_DIM],
    copy_keys_idx: Option<usize>,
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

/// Harvests short, clean non-test Rust/Python functions from local workspace shards (`crates/noema-core/src`
/// and `scripts/`) as additional real code syntax examples.
fn harvest_local_code_shards(workspace_root: &Path) -> Vec<RawCodeDoc> {
    let mut out = Vec::new();
    let cond = build_vocoder_cond_vec(
        VOCODER_LANG_CODE,
        VOCODER_INTENT_CODE,
        0.05,
        0.20,
        0.0,
        0.15,
        0.30,
        0.0,
        0.05,
    );

    // 1. Short non-test Rust functions from `crates/noema-core/src/*.rs`
    let core_src = workspace_root.join("crates").join("noema-core").join("src");
    if let Ok(entries) = fs::read_dir(&core_src) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) != Some("rs") {
                continue;
            }
            let Ok(content) = fs::read_to_string(&p) else {
                continue;
            };
            let cut = content.find("#[cfg(test)]").unwrap_or(content.len());
            let lines: Vec<&str> = content[..cut].lines().collect();
            let mut i = 0usize;
            while i < lines.len() {
                let trim = lines[i].trim();
                if (trim.starts_with("pub fn ") || trim.starts_with("fn ")) && trim.contains('{') {
                    let mut depth = 0i32;
                    let mut block = Vec::new();
                    let mut j = i;
                    while j < lines.len() && block.len() < 12 {
                        let ln = lines[j];
                        for ch in ln.chars() {
                            if ch == '{' {
                                depth += 1;
                            } else if ch == '}' {
                                depth -= 1;
                            }
                        }
                        block.push(ln);
                        j += 1;
                        if depth <= 0 {
                            break;
                        }
                    }
                    if depth == 0 && block.len() >= 2 && block.len() <= 10 {
                        let code = block.join("\n");
                        if code.len() <= 360 {
                            out.push(RawCodeDoc {
                                goal: format!("Rust helper function: {}", trim),
                                code,
                                symbols: Vec::new(),
                                cond,
                            });
                        }
                    }
                    i = j;
                } else {
                    i += 1;
                }
            }
        }
    }

    // 2. Short Python helper functions from `scripts/*.py`
    let scripts_dir = workspace_root.join("scripts");
    if let Ok(entries) = fs::read_dir(&scripts_dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) != Some("py") {
                continue;
            }
            let Ok(content) = fs::read_to_string(&p) else {
                continue;
            };
            let lines: Vec<&str> = content.lines().collect();
            let mut i = 0usize;
            while i < lines.len() {
                let trim = lines[i].trim();
                if trim.starts_with("def ") && trim.ends_with(':') {
                    let mut block = vec![lines[i]];
                    let mut j = i + 1;
                    while j < lines.len() && block.len() < 10 {
                        let ln = lines[j];
                        if !ln.trim().is_empty() && !ln.starts_with(' ') && !ln.starts_with('\t') {
                            break;
                        }
                        block.push(ln);
                        j += 1;
                    }
                    if block.len() >= 2 && block.len() <= 9 {
                        let code = block.join("\n");
                        if code.len() <= 360 {
                            out.push(RawCodeDoc {
                                goal: format!("Python helper function: {}", trim),
                                code,
                                symbols: Vec::new(),
                                cond,
                            });
                        }
                    }
                    i = j;
                } else {
                    i += 1;
                }
            }
        }
    }
    out
}

/// Generates diverse leak-free procedural Rust & Python scoped functions with randomized
/// fresh Plane-3 symbol tables (strictly disjoint from all held-out `code-synth-demo` tasks!).
fn build_procedural_code_docs(count: usize, seed: u64) -> Vec<RawCodeDoc> {
    let mut out = Vec::with_capacity(count);
    let cond = build_vocoder_cond_vec(
        VOCODER_LANG_CODE,
        VOCODER_INTENT_CODE,
        0.05,
        0.20,
        0.0,
        0.15,
        0.30,
        0.0,
        0.05,
    );
    let var_a_pool = ["x_in", "lhs", "raw_v", "cur_x", "base_n", "src_a", "val_p", "item_x"];
    let var_b_pool = ["y_in", "rhs", "step_k", "lim_y", "span_m", "dst_b", "val_q", "bound_y"];
    let var_c_pool = ["z_in", "bias_c", "hi_cap", "off_w", "top_r", "lim_hi", "floor_k", "gain_z"];
    let fn_pool = ["calc", "eval", "proc", "apply", "check", "map", "fold", "solve"];

    let mut rng = seed ^ 0xC0DE_5858;
    for i in 0..count {
        rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let va = var_a_pool[(rng as usize) % var_a_pool.len()];
        let vb = var_b_pool[((rng >> 8) as usize) % var_b_pool.len()];
        let vc = var_c_pool[((rng >> 16) as usize) % var_c_pool.len()];
        let fp = fn_pool[((rng >> 24) as usize) % fn_pool.len()];
        let tag = ((rng >> 32) % 97) + 1;
        let fname = format!("{fp}_{tag}");
        let syms2 = vec![va.to_string(), vb.to_string()];
        let syms3 = vec![va.to_string(), vb.to_string(), vc.to_string()];

        let pattern = i % 16;
        let (goal, code, symbols) = match pattern {
            // --- Rust arithmetic & affine ---
            0 => (
                format!("Rust function returning the sum of {va} and {vb} as i32."),
                format!("pub fn {fname}({va}: i32, {vb}: i32) -> i32 {{\n    {va} + {vb}\n}}"),
                syms2,
            ),
            1 => (
                format!("Rust function returning the difference {va} minus {vb} as i32."),
                format!("pub fn {fname}({va}: i32, {vb}: i32) -> i32 {{\n    {va} - {vb}\n}}"),
                syms2,
            ),
            2 => (
                format!("Rust function returning the product of {va} multiplied by {vb} as i32."),
                format!("pub fn {fname}({va}: i32, {vb}: i32) -> i32 {{\n    {va} * {vb}\n}}"),
                syms2,
            ),
            3 => (
                format!("Rust function computing linear scale {va} * {vb} + {vc} as i32."),
                format!("pub fn {fname}({va}: i32, {vb}: i32, {vc}: i32) -> i32 {{\n    {va} * {vb} + {vc}\n}}"),
                syms3,
            ),
            // --- Rust clamping & min/max ---
            4 => (
                format!("Rust function returning the maximum of {va} and {vb}."),
                format!("pub fn {fname}({va}: i32, {vb}: i32) -> i32 {{\n    if {va} >= {vb} {{ {va} }} else {{ {vb} }}\n}}"),
                syms2,
            ),
            5 => (
                format!("Rust function returning the minimum of {va} and {vb}."),
                format!("pub fn {fname}({va}: i32, {vb}: i32) -> i32 {{\n    if {va} <= {vb} {{ {va} }} else {{ {vb} }}\n}}"),
                syms2,
            ),
            6 => (
                format!("Rust function clamping {va} to be at least lower bound {vb}."),
                format!("pub fn {fname}({va}: i32, {vb}: i32) -> i32 {{\n    if {va} < {vb} {{ {vb} }} else {{ {va} }}\n}}"),
                syms2,
            ),
            // --- Rust predicates & range checks ---
            7 => (
                format!("Rust predicate returning true when {va} is strictly less than {vb}."),
                format!("pub fn {fname}({va}: i32, {vb}: i32) -> bool {{\n    {va} < {vb}\n}}"),
                syms2,
            ),
            8 => (
                format!("Rust predicate returning true when {va} is at least {vb} and at most {vc}."),
                format!("pub fn {fname}({va}: i32, {vb}: i32, {vc}: i32) -> bool {{\n    {va} >= {vb} && {va} <= {vc}\n}}"),
                syms3,
            ),
            9 => (
                format!("Rust predicate returning true when {va} is greater than or equal to {vb}."),
                format!("pub fn {fname}({va}: i32, {vb}: i32) -> bool {{\n    {va} >= {vb}\n}}"),
                syms2,
            ),
            // --- Python arithmetic, comparison, min/max & range ---
            10 => (
                format!("Python function returning the sum of {va} and {vb}."),
                format!("def {fname}({va}: int, {vb}: int) -> int:\n    return {va} + {vb}"),
                syms2,
            ),
            11 => (
                format!("Python function returning the difference {va} minus {vb}."),
                format!("def {fname}({va}: int, {vb}: int) -> int:\n    return {va} - {vb}"),
                syms2,
            ),
            12 => (
                format!("Python function returning the product of {va} and {vb}."),
                format!("def {fname}({va}: int, {vb}: int) -> int:\n    return {va} * {vb}"),
                syms2,
            ),
            13 => (
                format!("Python function returning the larger of {va} and {vb}."),
                format!("def {fname}({va}: int, {vb}: int) -> int:\n    return {va} if {va} >= {vb} else {vb}"),
                syms2,
            ),
            14 => (
                format!("Python predicate returning True when {va} is between {vb} and {vc} inclusive."),
                format!("def {fname}({va}: int, {vb}: int, {vc}: int) -> bool:\n    return {va} >= {vb} and {va} <= {vc}"),
                syms3,
            ),
            _ => (
                format!("Python function clamping {va} to upper cap {vb}."),
                format!("def {fname}({va}: int, {vb}: int) -> int:\n    return {vb} if {va} > {vb} else {va}"),
                syms2,
            ),
        };
        out.push(RawCodeDoc {
            goal,
            code,
            symbols,
            cond,
        });
    }
    out
}

/// Trains `code_vocoder_bpe.json` and `code_vocoder_512d.bpk` additively on Vulkan against
/// 100% frozen `512d` encoders and `WorkspaceModel Core v3`.
pub fn train_code_vocoder(
    memory: &AssociativeMemory,
    workspace_root: &Path,
    ckpt_dir: &Path,
    cfg: &CodeVocoderTrainConfig,
    device: &Device,
) -> Result<CodeVocoderTrainReport, WorkspaceError> {
    let t0 = Instant::now();
    let train_dev = device.clone().autodiff();
    let infer_dev = device.clone().without_autodiff();

    // 1. Load frozen `ContextualTextEncoder` & frozen `WorkspaceModel Core v3`.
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

    // 2. Assemble leak-free Rust/Python training corpus.
    let mut docs = harvest_local_code_shards(workspace_root);
    docs.extend(build_procedural_code_docs(
        cfg.num_procedural_samples,
        cfg.seed,
    ));
    if docs.len() < cfg.batch_size {
        return Err(WorkspaceError::Store(format!(
            "insufficient M58 code training docs ({})",
            docs.len()
        )));
    }

    // 3. Train pure-Rust invertible Byte-BPE tokenizer (`code_vocoder_bpe.json`), seeding
    //    high-frequency operator/type tokens so all formal grammar productions are single-token!
    let bpe_t0 = Instant::now();
    let mut bpe_texts: Vec<String> = Vec::with_capacity(docs.len() + 64);
    for d in &docs {
        bpe_texts.push(d.code.clone());
    }
    let grammar_seed = " + - * / % < <= > >= == != && || and or i32 i64 usize f32 f64 bool int float str 0 1 2 0.0 1.0 true false True False -> : { } ( ) return if else def pub fn ";
    for _ in 0..80 {
        bpe_texts.push(grammar_seed.to_string());
    }
    let bpe = ByteBpeTokenizer::train_from_texts(&bpe_texts, cfg.vocab_size);
    let bpe_path = ckpt_dir.join("code_vocoder_bpe.json");
    bpe.save_json(&bpe_path)
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;
    println!(
        "[M58 BPE] trained vocab={} (merges={}) -> {} ({:.1}s)",
        bpe.vocab_size(),
        bpe.num_merges(),
        bpe_path.display(),
        bpe_t0.elapsed().as_secs_f64()
    );

    // 4. Pre-encode goal conditioning `16 × 512d` `Core v3` slots & Plane-3 symbol keys.
    let enc_t0 = Instant::now();
    let word_lookup = build_word_embedding_lookup(memory);
    let lookup_fn = |w: &str| word_lookup.get(w).map(Vec::as_slice);
    let goal_texts: Vec<String> = docs.iter().map(|d| d.goal.clone()).collect();
    let goal_vecs = ctx_enc
        .encode_sentences_with_lookup(&goal_texts, lookup_fn, &infer_dev)
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;

    let mut slot_bank: Vec<QuantizedSlots> = Vec::with_capacity(docs.len());
    for chunk_start in (0..docs.len()).step_by(128) {
        let chunk_end = (chunk_start + 128).min(docs.len());
        let b = chunk_end - chunk_start;
        let mut ent_flat = Vec::with_capacity(b * cfg.dim);
        for gv in &goal_vecs[chunk_start..chunk_end] {
            ent_flat.extend_from_slice(&l2_normalize(gv));
        }
        let slots0 = Tensor::<3>::zeros([b, ws_model.num_slots(), cfg.dim], &infer_dev);
        let ent_t =
            Tensor::<3>::from_data(TensorData::new(ent_flat.clone(), [b, 1, cfg.dim]), &infer_dev);
        let mask_t = Tensor::<2>::ones([b, 1], &infer_dev);
        let mem_t = Tensor::<2>::from_data(TensorData::new(ent_flat, [b, cfg.dim]), &infer_dev);
        let out = ws_model.forward_step_batched_entities_with_think_steps(
            slots0,
            ent_t,
            Some(mask_t),
            mem_t,
            None,
            None,
            None,
            1,
            0,
        );
        let flat_slots = out
            .next_slots
            .try_into_data()
            .map_err(|e| WorkspaceError::Store(e.to_string()))?
            .convert::<f32>()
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

    let mut copy_bank: Vec<QuantizedSlots> = Vec::new();
    let mut doc_copy_idx: Vec<Option<usize>> = vec![None; docs.len()];
    let mut sym_texts: Vec<String> = Vec::new();
    let mut sym_owners: Vec<(usize, usize)> = Vec::new();
    for (di, d) in docs.iter().enumerate() {
        if !d.symbols.is_empty() {
            let cnt = d.symbols.len().min(BPE_MAX_COPY_SLOTS);
            sym_owners.push((di, cnt));
            for s in d.symbols.iter().take(cnt) {
                sym_texts.push(s.clone());
            }
        }
    }
    if !sym_texts.is_empty() {
        let sym_vecs = ctx_enc
            .encode_sentences_with_lookup(&sym_texts, lookup_fn, &infer_dev)
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
        let mut cursor = 0usize;
        for (di, cnt) in sym_owners {
            let slice: Vec<Vec<f32>> = sym_vecs[cursor..cursor + cnt]
                .iter()
                .map(|v| l2_normalize(v))
                .collect();
            cursor += cnt;
            doc_copy_idx[di] = Some(copy_bank.len());
            copy_bank.push(QuantizedSlots::from_vecs(
                &slice,
                VOCODER_MAX_COPY_SLOTS,
                cfg.dim,
            ));
        }
    }

    // 5. Slice code docs into `BD3-LM` blocks bucketed by `prefix_len`.
    let mut buckets: [Vec<CodeBlockSample>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut copy_annotated_blocks = 0usize;
    for (di, doc) in docs.iter().enumerate() {
        let mut ids = bpe.encode_with_copy_spans(&doc.code, &doc.symbols);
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
            bucket.push(CodeBlockSample {
                prefix,
                target_block,
                slots_idx: di,
                cond: doc.cond,
                copy_keys_idx: doc_copy_idx[di],
            });
        }
    }
    let total_blocks: usize = buckets.iter().map(Vec::len).sum();
    println!(
        "[M58 Data] pre-encoded {} code docs -> {} BD3-LM blocks [b0={}, b1={}, b2={}, b3={}] (copy_blocks={}) ({:.1}s)",
        docs.len(),
        total_blocks,
        buckets[0].len(),
        buckets[1].len(),
        buckets[2].len(),
        buckets[3].len(),
        copy_annotated_blocks,
        enc_t0.elapsed().as_secs_f64()
    );

    // 6. Initialize shared `TextVocoder` (`~19.5M` params) and train 60% MDLM + 40% AST-Hole masks.
    let mut voc_cfg = TextVocoderConfig::for_dim(cfg.dim);
    voc_cfg.vocab_size = bpe.vocab_size();
    let mut vocoder = TextVocoder::new(&voc_cfg, &train_dev);
    let param_count = vocoder.param_count();
    println!(
        "[M58 Model] CodeVocoder params={} ({:.2} MiB FP32) | epochs={} bs={} lr={:.1e}",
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
            "no full batches available for M58 CodeVocoder training".to_string(),
        ));
    }
    let total_steps = (cfg.epochs * steps_per_epoch).max(1);
    let warmup_steps = (total_steps / 10).max(1);
    let mut global_step = 0usize;
    let mut rng = cfg.seed ^ 0xC0DE_D1FF;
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
                rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let use_ast_hole = (rng % 100) < 40;
                let mut valid_len = 0usize;
                for (pos, &tok) in samp.target_block.iter().enumerate() {
                    if tok != BPE_PAD_ID {
                        valid_len = pos + 1;
                    }
                }
                let valid_len = valid_len.max(1);

                let (t, hole_range) = if use_ast_hole {
                    rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    let hlen = (1 + ((rng >> 16) as usize % 5)).min(valid_len);
                    let hstart = ((rng >> 24) as usize) % (valid_len.saturating_sub(hlen) + 1);
                    let t_eff = (hlen as f32 / valid_len as f32).clamp(0.08, 1.0);
                    (t_eff, Some((hstart, hstart + hlen)))
                } else {
                    let u = ((rng >> 33) as f32) / (u32::MAX as f32);
                    (0.08 + 0.92 * u, None)
                };
                noise_t_vals.push(t);
                let rb_w = (1.0 / t.clamp(0.18, 1.0)).min(5.5);

                for &pid in &samp.prefix {
                    seq_i32.push(pid as i32);
                }

                rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let force_pos = (rng as usize) % valid_len;

                for (pos, &tok) in samp.target_block.iter().enumerate() {
                    tgt_i32.push(tok as i32);
                    let is_m = if let Some((hs, he)) = hole_range {
                        pos >= hs && pos < he
                    } else {
                        rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                        let p_draw = ((rng >> 33) as f32) / (u32::MAX as f32);
                        (tok != BPE_PAD_ID && p_draw < t) || pos == force_pos
                    };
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
                let v_sel = vocoder.forward_lm_head_2d(h_sel);
                let log_probs = activation::log_softmax(v_sel, 1);
                let tgt_t = Tensor::<2, Int>::from_data(
                    TensorData::new(masked_tgt, [n_masked, 1]),
                    &train_dev,
                );
                let nll = -log_probs.gather(1, tgt_t).reshape([n_masked]);
                let mw_t =
                    Tensor::<1>::from_data(TensorData::new(masked_w, [n_masked]), &train_dev);
                (nll * mw_t).sum().div_scalar(total_masked_w.max(1.0))
            } else {
                let v_flat = vocoder.forward_lm_head(h_blk).reshape([n_tok, v_size]);
                let log_probs = activation::log_softmax(v_flat, 1);
                let tgt_t =
                    Tensor::<2, Int>::from_data(TensorData::new(tgt_i32, [n_tok, 1]), &train_dev);
                let nll = -log_probs.gather(1, tgt_t).reshape([n_tok]);
                let mw_t =
                    Tensor::<1>::from_data(TensorData::new(mask_w.clone(), [n_tok]), &train_dev);
                (nll * mw_t).sum().div_scalar(total_masked_w.max(1.0))
            };

            let cg_flat = cg_logits.reshape([n_tok]);
            let cg_tgt_t =
                Tensor::<1>::from_data(TensorData::new(copy_gate_tgt, [n_tok]), &train_dev);
            let bce = activation::relu(cg_flat.clone()) - cg_flat.clone() * cg_tgt_t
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
                    "non-finite loss ({l_val}) in M58 CodeVocoder epoch {} step {}",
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
            "  [M58 ep {}/{}] steps={} loss={:.4} (mdlm={:.4}, copy={:.4}) ({:.1}s)",
            ep + 1,
            cfg.epochs,
            step_cnt,
            final_loss,
            final_mdlm_loss,
            final_copy_loss,
            ep_t0.elapsed().as_secs_f64()
        );
    }

    let ckpt_path = ckpt_dir.join(format!("code_vocoder_{}d.bpk", cfg.dim));
    vocoder
        .valid()
        .to_device(&infer_dev)
        .save_checkpoint(&ckpt_path)
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;
    println!(
        "[M58] saved {} ({:.1}s total)",
        ckpt_path.display(),
        t0.elapsed().as_secs_f64()
    );

    Ok(CodeVocoderTrainReport {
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
