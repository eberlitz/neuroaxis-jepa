//! Leak-Free Additive Rust & Python Trainer for [`TextVocoder`] (`CodeVocoder`, `M58b`, `D-044`, `D-049`, `R-092`).
//!
//! Strictly additive & leak-free:
//! - Reuses the exact shared `~19.5M` (`74.40 MiB` FP32) `BD3-LM` + Plane-3 Pointer-Copy
//!   architecture (`code_vocoder_512d.bpk` + `code_vocoder_bpe.json`).
//! - Keeps ALL M50/M51/M55/M56/M57b checkpoints 100% FROZEN (`0` core or encoder writes).
//! - Uses unified lossless `16 × 512d` [`build_vocoder_slots_batch`] (exact train/inference parity).
//! - Trains on local open Rust/Python shards (`neuroaxis-core`, `neuroaxis-memory`, `neuroaxis-ingest`, `scripts`)
//!   and `18,000` procedural scoped Rust & Python samples across `20` algorithmic families with `6+`
//!   randomized natural-language paraphrases & variable pools strictly disjoint from `code-synth-demo`.
//! - Mixes `50%` whole-body `ExprBody` canvas masking (exact `16`-token masked body + locked head/tail
//!   and masked `PAD` padding, plus Rust return-type hole masking) with `50%` Rao-Blackwellized `MDLM`
//!   masking (textbook masked-`PAD`), and tracks a strict `5%` doc-level validation split saving the
//!   best checkpoint.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use burn::grad_clipping::GradientClippingConfig;
use burn::optim::GradientsParams;
use burn::prelude::*;
use burn::tensor::{FloatDType, Int, TensorData, activation};
use neuroaxis_core::{DEFAULT_CONCEPT_DIM, l2_normalize};
use neuroaxis_grounding::{
    BPE_COPY_BASE_ID, BPE_DEFAULT_VOCAB_SIZE, BPE_EOS_ID, BPE_MASK_ID, BPE_MAX_COPY_SLOTS,
    BPE_PAD_ID, ByteBpeTokenizer, ContextualTextConfig, ContextualTextEncoder, TextVocoder,
    TextVocoderConfig, VOCODER_BLOCK_SIZE, VOCODER_COND_DIM, VOCODER_INTENT_CODE,
    VOCODER_LANG_CODE, VOCODER_MAX_COPY_SLOTS, VOCODER_MAX_SEQ_LEN, VOCODER_MAX_SLOTS,
    VocoderBucketMasks, VocoderOptimizerKind, build_vocoder_cond_vec,
    canonicalize_code_goal_for_lang,
};
use neuroaxis_memory::AssociativeMemory;

use crate::model::{WorkspaceConfig, WorkspaceError, WorkspaceModel};
use crate::text_train::build_word_embedding_lookup;
use crate::vocoder_pipeline::build_vocoder_slots_batch;

/// Default multi-token `ExprBody` canvas length matching `compile_ast_template` / `auto_mask_failing_line`.
const EXPR_BODY_CANVAS_LEN: usize = 16;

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
    pub warm_start: bool,
    pub optimizer: VocoderOptimizerKind,
    /// Milestone 85: enable polyglot 7-language training + Rosetta Code (GFDL-1.2) slice.
    pub polyglot: bool,
    /// Optional output directory for `code_vocoder_{dim}d.bpk` & `code_vocoder_bpe.json`
    /// (defaults to `ckpt_dir`; set for isolated Arm A/B or research-tier checkpoints).
    pub out_dir: Option<PathBuf>,
    /// Optional path to `data/train/polyglot_code/rosetta_code.jsonl`.
    pub rosetta_path: Option<PathBuf>,
    /// Number of procedural polyglot `ExprBody` samples per language when `polyglot = true`.
    pub polyglot_samples_per_lang: usize,
}

impl Default for CodeVocoderTrainConfig {
    fn default() -> Self {
        Self {
            dim: DEFAULT_CONCEPT_DIM,
            vocab_size: BPE_DEFAULT_VOCAB_SIZE,
            epochs: 14,
            batch_size: 64,
            lr: 5.5e-4,
            num_procedural_samples: 24_000,
            seed: 58,
            warm_start: false,
            optimizer: VocoderOptimizerKind::default(),
            polyglot: false,
            out_dir: None,
            rosetta_path: None,
            polyglot_samples_per_lang: 4_000,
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
    pub best_val_mdlm: f32,
    pub val_body_tok_acc: f32,
    pub val_copy_loss: f32,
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

pub struct RawCodeDoc {
    pub lang_id: String,
    pub goal: String,
    pub code: String,
    /// Optional `(head, body, tail)` decomposition for exact `ExprBody` whole-body canvas training.
    pub body_parts: Option<(String, String, String)>,
    pub symbols: Vec<String>,
    pub cond: [f32; VOCODER_COND_DIM],
}

#[derive(Clone)]
struct CodeBlockSample {
    prefix: Vec<u16>,
    target_block: [u16; VOCODER_BLOCK_SIZE],
    /// For `ExprBody` / `Type` canvas samples: explicit `(start, end)` hole range inside `target_block`.
    /// When `None`, standard Rao-Blackwellized `MDLM` masking (including masked `PAD`) is used.
    fixed_hole: Option<(usize, usize)>,
    slots_idx: usize,
    cond: [f32; VOCODER_COND_DIM],
    copy_keys_idx: Option<usize>,
}

#[inline]
pub(crate) fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn splitmix64_unit_f32(state: &mut u64) -> f32 {
    ((splitmix64_next(state) >> 40) as f32) / ((1u32 << 24) as f32)
}

fn deterministic_shuffle<T>(items: &mut [T], seed: u64) {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    for i in (1..items.len()).rev() {
        let j = (splitmix64_next(&mut state) as usize) % (i + 1);
        items.swap(i, j);
    }
}

/// Harvests short, clean non-test Rust/Python functions from local workspace crates
/// (`neuroaxis-core`, `neuroaxis-memory`, `neuroaxis-ingest`, and `scripts/*.py`) while strictly excluding
/// `code_vocoder_*`, `code_grammar.rs`, and `main.rs`.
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

    let rust_dirs = [
        workspace_root.join("crates").join("neuroaxis-core").join("src"),
        workspace_root.join("crates").join("neuroaxis-memory").join("src"),
        workspace_root.join("crates").join("neuroaxis-ingest").join("src"),
    ];
    for src_dir in &rust_dirs {
        let Ok(entries) = fs::read_dir(src_dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) != Some("rs") {
                continue;
            }
            let fname = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if fname.starts_with("code_vocoder")
                || fname == "code_grammar.rs"
                || fname == "main.rs"
            {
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
                                lang_id: "rust".to_string(),
                                goal: format!("Rust helper function: {trim}"),
                                code,
                                body_parts: None,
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
                                lang_id: "python".to_string(),
                                goal: format!("Python helper function: {trim}"),
                                code,
                                body_parts: None,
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

/// Generates diverse leak-free procedural Rust & Python scoped functions across `20` algorithmic
/// families (`6+` randomized natural-language paraphrases each) with fresh Plane-3 symbol tables
/// strictly disjoint from all held-out `code-synth-demo` tasks.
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
    // Pools strictly disjoint from held-out `code-synth-demo` identifiers & function names.
    let var_a_pool = [
        "x_in", "lhs", "raw_v", "cur_x", "base_n", "src_a", "val_p", "item_x", "num_a", "arg_u",
    ];
    let var_b_pool = [
        "y_in", "rhs", "step_k", "lim_y", "span_m", "dst_b", "val_q", "bound_y", "num_b", "arg_v",
    ];
    let var_c_pool = [
        "z_in", "bias_c", "hi_cap", "off_w", "top_r", "lim_hi", "floor_k", "gain_z", "num_c",
        "arg_w",
    ];
    let fn_frags = [
        "calc", "eval", "proc", "apply", "check", "map", "fold", "solve", "run", "step",
        "gate", "trim", "mix", "shift", "norm", "clip", "wrap", "bind", "pick", "test",
        "meas", "scan", "read", "form", "diff", "span", "lim", "cap", "val", "num",
        "raw", "net", "out", "mid", "top", "low", "hi", "lo", "cur", "ref",
        "sig", "vec", "box", "idx", "key", "bit", "aux", "sub",
    ];
    let openers = [
        "",
        "Compute: ",
        "Return: ",
        "Helper to ",
        "Determine: ",
        "Calculate: ",
        "Function: ",
        "Evaluate: ",
    ];

    let num_verbs = [
        "Return",
        "Compute",
        "Calculate",
        "Evaluate",
        "Find",
        "Obtain",
        "Produce",
        "Determine",
        "Yield",
        "Give",
    ];
    let pred_verbs = [
        "Return true if",
        "Return true when",
        "True when",
        "True only when",
        "Check whether",
        "Check if",
        "Verify that",
        "Test whether",
        "Determine whether",
        "Returns true when",
    ];
    let nouns = [
        "value",
        "quantity",
        "metric",
        "scalar",
        "amount",
        "sample",
        "level",
        "number",
        "measure",
        "output",
        "score",
        "rate",
        "load",
        "weight",
        "count",
        "budget",
        "offset",
        "margin",
    ];
    let domain_ctxs = [
        "For sensor telemetry: ",
        "In control loop: ",
        "Given scalar budget: ",
        "For audio channel: ",
        "In physics step: ",
        "Given meter metric: ",
        "For numeric sample: ",
        "In filter stage: ",
        "Given vector index: ",
        "For timing offset: ",
        "In power monitor: ",
        "Given flow rate: ",
    ];

    let mut rng = seed ^ 0xC0DE_5858;

    for i in 0..count {
        let r1 = splitmix64_next(&mut rng);
        let r2 = splitmix64_next(&mut rng);
        let r3 = splitmix64_next(&mut rng);
        let r4 = splitmix64_next(&mut rng);
        let r5 = splitmix64_next(&mut rng);
        let va = var_a_pool[(r1 as usize) % var_a_pool.len()];
        let vb = var_b_pool[((r1 >> 16) as usize) % var_b_pool.len()];
        let vc = var_c_pool[((r1 >> 32) as usize) % var_c_pool.len()];
        // Diverse 1-to-3 segment snake_case function names so BPE splits into 1..9 tokens
        // (eliminating absolute pos_embed overfitting to single-token names!).
        let n_segs = 1 + ((r3 as usize) % 3);
        let f0 = fn_frags[((r1 >> 48) as usize) % fn_frags.len()];
        let f1 = fn_frags[((r3 >> 16) as usize) % fn_frags.len()];
        let f2 = fn_frags[((r3 >> 32) as usize) % fn_frags.len()];
        let tag = ((r3 >> 48) % 97) + 1;
        let fname = match n_segs {
            1 => format!("{f0}_{tag}"),
            2 => format!("{f0}_{f1}"),
            _ => format!("{f0}_{f1}_{f2}"),
        };
        let p_idx = (r2 as usize) % 8;
        let opener = if ((r2 >> 8) % 10) < 4 {
            openers[((r2 >> 16) as usize) % openers.len()]
        } else {
            ""
        };
        let include_lang = ((r2 >> 32) & 1) == 0;
        let domain_ctx = if r4.is_multiple_of(4) {
            domain_ctxs[((r4 >> 16) as usize) % domain_ctxs.len()]
        } else {
            ""
        };
        let verb = num_verbs[(r5 as usize) % num_verbs.len()];
        let pverb = pred_verbs[((r5 >> 16) as usize) % pred_verbs.len()];
        let noun = nouns[((r5 >> 32) as usize) % nouns.len()];
        let is_rust = (i % 2) == 0;
        let family = (i / 2) % 20;

        let syms2 = vec![va.to_string(), vb.to_string()];
        let syms3 = vec![va.to_string(), vb.to_string(), vc.to_string()];
        let lang_lbl = if include_lang {
            if is_rust { "Rust" } else { "Python" }
        } else {
            "scoped"
        };

        let (goal, ret_rs, ret_py, body_rs, body_py, symbols) = match family {
            // 0: sum
            0 => {
                let g = match p_idx {
                    0 => format!("{verb} the sum of {va} and {vb}."),
                    1 => format!("{verb} combined {noun} of {va} plus {vb}."),
                    2 => format!("{verb} total {noun} by adding {va} and {vb}."),
                    3 => format!("{verb} total {noun} by summing {va} with {vb}."),
                    4 => format!("Add {va} and {vb} to get the total {noun} ({lang_lbl})."),
                    5 => format!("Combined {noun} from {va} plus {vb}."),
                    6 => format!("{lang_lbl} function summing {va} and {vb}."),
                    _ => format!("Sum of {va} plus {vb} ({lang_lbl})."),
                };
                (g, "i32", "int", format!("{va} + {vb}"), format!("{va} + {vb}"), syms2)
            }
            // 1: diff
            1 => {
                let g = match p_idx {
                    0 => format!("{verb} the difference {va} minus {vb}."),
                    1 => format!("{verb} the signed gap between {va} and {vb}."),
                    2 => format!("Subtract {vb} from {va} for the signed {noun}."),
                    3 => format!("{verb} the delta {va} minus {vb}."),
                    4 => format!("Signed gap of {va} minus {vb} ({lang_lbl})."),
                    5 => format!("How far {va} lies above {vb} ({va} minus {vb})."),
                    6 => format!("{lang_lbl} function subtracting {vb} from {va}."),
                    _ => format!("{verb} {va} minus {vb} ({lang_lbl})."),
                };
                (g, "i32", "int", format!("{va} - {vb}"), format!("{va} - {vb}"), syms2)
            }
            // 2: product
            2 => {
                let g = match p_idx {
                    0 => format!("{verb} the product of {va} and {vb}."),
                    1 => format!("{verb} {noun} from {va} times {vb}."),
                    2 => format!("Multiply {va} by {vb} to obtain the {noun}."),
                    3 => format!("Product of {va} multiplied by {vb}."),
                    4 => format!("Scale {va} by factor {vb} ({lang_lbl})."),
                    5 => format!("{verb} {va} multiplied by {vb}."),
                    6 => format!("{lang_lbl} helper multiplying {va} and {vb}."),
                    _ => format!("Combined {noun} from {va} times {vb}."),
                };
                (g, "i32", "int", format!("{va} * {vb}"), format!("{va} * {vb}"), syms2)
            }
            // 3: affine a * b + c
            3 => {
                let g = match p_idx {
                    0 => format!("{verb} linear affine {noun} {va} * {vb} + {vc}."),
                    1 => format!("Multiply {va} by {vb} then add offset {vc} ({lang_lbl})."),
                    2 => format!("{verb} fused multiply-add of {va} times {vb} plus {vc}."),
                    3 => format!("Scale {va} by {vb} and shift by {vc} for {noun}."),
                    4 => format!("{verb} {va} multiplied by {vb} plus bias {vc}."),
                    5 => format!("Affine {noun}: product of {va} and {vb} plus {vc}."),
                    6 => format!("{lang_lbl} affine transform {va} * {vb} + {vc}."),
                    _ => format!("{verb} scaled {noun} {va} times {vb} added to {vc}."),
                };
                (
                    g,
                    "i32",
                    "int",
                    format!("{va} * {vb} + {vc}"),
                    format!("{va} * {vb} + {vc}"),
                    syms3,
                )
            }
            // 4: scaled_diff (a - b) * c
            4 => {
                let g = match p_idx {
                    0 => format!("{verb} scaled {noun} ({va} - {vb}) * {vc}."),
                    1 => format!("Subtract {vb} from {va} and multiply the difference by {vc}."),
                    2 => format!("Scale the difference between {va} and {vb} by factor {vc}."),
                    3 => format!("{verb} the delta {va} minus {vb} multiplied by {vc}."),
                    4 => format!("{verb} ({va} minus {vb}) times {vc} ({lang_lbl})."),
                    5 => format!("Scaled gap of {va} minus {vb} times {vc} for {noun}."),
                    6 => format!("{lang_lbl} helper multiplying ({va} - {vb}) by gain {vc}."),
                    _ => format!("Multiply difference {va} minus {vb} by {vc}."),
                };
                (
                    g,
                    "i32",
                    "int",
                    format!("({va} - {vb}) * {vc}"),
                    format!("({va} - {vb}) * {vc}"),
                    syms3,
                )
            }
            // 5: abs_diff
            5 => {
                let g = match p_idx {
                    0 => format!("{verb} the absolute difference between {va} and {vb}."),
                    1 => format!("{verb} the non-negative distance between {va} and {vb}."),
                    2 => format!("{verb} the magnitude of {va} minus {vb} ({lang_lbl})."),
                    3 => format!("{verb} abs({va} - {vb}) for {noun}."),
                    4 => format!("{verb} the unsigned gap between {va} and {vb}."),
                    5 => format!("Absolute {noun} distance separating {va} from {vb}."),
                    6 => format!("{lang_lbl} helper returning absolute value of {va} minus {vb}."),
                    _ => format!("Non-negative {noun} gap of {va} minus {vb}."),
                };
                (
                    g,
                    "i32",
                    "int",
                    format!("({va} - {vb}).abs()"),
                    format!("abs({va} - {vb})"),
                    syms2,
                )
            }
            // 6: clamp_min (lower bound)
            6 => {
                let g = match p_idx {
                    0 => format!("Ensure {va} stays at least lower bound {vb}."),
                    1 => format!("Keep {va} from dropping below minimum {vb}."),
                    2 => format!("Clamp {va} from below at floor {vb} ({lang_lbl})."),
                    3 => format!("{verb} {va} raised to {vb} when {va} falls below {vb}."),
                    4 => format!("Enforce lower floor {vb} on {noun} {va}."),
                    5 => format!("Prevent {va} from going under minimum {vb}."),
                    6 => format!("Never let {va} drop below minimum {vb}."),
                    _ => format!("{lang_lbl} lower-bound clamp of {va} at {vb}."),
                };
                (
                    g,
                    "i32",
                    "int",
                    format!("if {va} < {vb} {{ {vb} }} else {{ {va} }}"),
                    format!("{vb} if {va} < {vb} else {va}"),
                    syms2,
                )
            }
            // 7: clamp_max (upper bound)
            7 => {
                let g = match p_idx {
                    0 => format!("Cap {va} so it never exceeds upper limit {vb}."),
                    1 => format!("Limit {va} so it stays at most ceiling {vb}."),
                    2 => format!("Restrict {va} from above by maximum {vb} ({lang_lbl})."),
                    3 => format!("{verb} {va} clamped at upper bound {vb}."),
                    4 => format!("Enforce ceiling {vb} so {noun} {va} never exceeds {vb}."),
                    5 => format!("Keep {va} at or below upper cap {vb}."),
                    6 => format!("If {va} exceeds {vb} return {vb}, otherwise {va}."),
                    _ => format!("{lang_lbl} upper-bound clamp of {va} at {vb}."),
                };
                (
                    g,
                    "i32",
                    "int",
                    format!("if {va} > {vb} {{ {vb} }} else {{ {va} }}"),
                    format!("{vb} if {va} > {vb} else {va}"),
                    syms2,
                )
            }
            // 8: clamp_range [b, c]
            8 => {
                let g = match p_idx {
                    0 => format!("{verb} {va} clamped into closed range [{vb}, {vc}]."),
                    1 => format!("Restrict {va} between lower bound {vb} and upper bound {vc}."),
                    2 => format!("Bound {noun} {va} between minimum {vb} and maximum {vc}."),
                    3 => format!("Clamp {va} to at least {vb} and at most {vc} ({lang_lbl})."),
                    4 => format!("{verb} {va} saturated within [{vb}, {vc}]."),
                    5 => format!("Keep {va} inside lower floor {vb} and upper ceiling {vc}."),
                    6 => format!("{lang_lbl} range clamp of {va} using floor {vb} and ceiling {vc}."),
                    _ => format!("Saturate {noun} {va} into bounds {vb} through {vc}."),
                };
                (
                    g,
                    "i32",
                    "int",
                    format!("{va}.max({vb}).min({vc})"),
                    format!("min(max({va}, {vb}), {vc})"),
                    syms3,
                )
            }
            // 9: min2
            9 => {
                let g = match p_idx {
                    0 => format!("{verb} the minimum of {va} and {vb}."),
                    1 => format!("Choose whichever of {va} or {vb} is smaller."),
                    2 => format!("Pick the lesser {noun} between {va} and {vb}."),
                    3 => format!("Select the smaller of {va} and {vb} ({lang_lbl})."),
                    4 => format!("{verb} min of {va} and {vb}."),
                    5 => format!("Whichever {noun} of {va} or {vb} is lesser."),
                    6 => format!("{lang_lbl} helper returning the smaller of {va} and {vb}."),
                    _ => format!("{verb} the lower of inputs {va} and {vb}."),
                };
                (
                    g,
                    "i32",
                    "int",
                    format!("if {va} <= {vb} {{ {va} }} else {{ {vb} }}"),
                    format!("{va} if {va} <= {vb} else {vb}"),
                    syms2,
                )
            }
            // 10: max2
            10 => {
                let g = match p_idx {
                    0 => format!("{verb} the maximum of {va} and {vb}."),
                    1 => format!("Choose whichever of {va} or {vb} is larger."),
                    2 => format!("Pick the greater {noun} between {va} and {vb}."),
                    3 => format!("Select the larger of {va} and {vb} ({lang_lbl})."),
                    4 => format!("{verb} max of {va} and {vb}."),
                    5 => format!("Whichever {noun} of {va} or {vb} is bigger."),
                    6 => format!("{lang_lbl} helper returning the larger of {va} and {vb}."),
                    _ => format!("{verb} the higher of inputs {va} and {vb}."),
                };
                (
                    g,
                    "i32",
                    "int",
                    format!("if {va} >= {vb} {{ {va} }} else {{ {vb} }}"),
                    format!("{va} if {va} >= {vb} else {vb}"),
                    syms2,
                )
            }
            // 11: in_range_inclusive
            11 => {
                let g = match p_idx {
                    0 => format!("{pverb} {va} lies inside closed interval [{vb}, {vc}]."),
                    1 => format!("{pverb} {va} falls inside closed bounds {vb} through {vc}."),
                    2 => format!("{pverb} {va} stays inside inclusive bounds {vb} to {vc}."),
                    3 => format!("{pverb} {va} is between {vb} and {vc} inclusive."),
                    4 => format!("{pverb} {va} is at least {vb} and at most {vc}."),
                    5 => format!("{pverb} {noun} {va} remains within inclusive range {vb} to {vc}."),
                    6 => format!("Test inclusive bounds {vb} <= {va} <= {vc} ({lang_lbl})."),
                    _ => format!("{lang_lbl} closed-range predicate for {va} in [{vb}, {vc}]."),
                };
                (
                    g,
                    "bool",
                    "bool",
                    format!("{va} >= {vb} && {va} <= {vc}"),
                    format!("{va} >= {vb} and {va} <= {vc}"),
                    syms3,
                )
            }
            // 12: in_range_strict
            12 => {
                let g = match p_idx {
                    0 => format!("{pverb} {va} is strictly between {vb} and {vc}."),
                    1 => format!("{pverb} {va} lies inside open interval ({vb}, {vc})."),
                    2 => format!("{pverb} {va} is strictly above {vb} and strictly below {vc}."),
                    3 => format!("Test strict open bounds {vb} < {va} < {vc} ({lang_lbl})."),
                    4 => format!("{pverb} {noun} {va} stays strictly inside ({vb}, {vc})."),
                    5 => format!("{pverb} {va} exceeds {vb} and stays under {vc}."),
                    6 => format!("{lang_lbl} exclusive range check for {va} between {vb} and {vc}."),
                    _ => format!("Open-interval predicate for {va} strictly between {vb} and {vc}."),
                };
                (
                    g,
                    "bool",
                    "bool",
                    format!("{va} > {vb} && {va} < {vc}"),
                    format!("{va} > {vb} and {va} < {vc}"),
                    syms3,
                )
            }
            // 13: threshold_ge
            13 => {
                let g = match p_idx {
                    0 => format!("{pverb} {va} is greater than or equal to {vb}."),
                    1 => format!("{pverb} {va} meets or exceeds {vb}."),
                    2 => format!("{pverb} {va} reaches or surpasses {vb}."),
                    3 => format!("{pverb} {va} is at least {vb}."),
                    4 => format!("{pverb} {noun} {va} reaches or exceeds minimum {vb}."),
                    5 => format!("{pverb} {va} stays at or above {vb}."),
                    6 => format!("Test {va} >= {vb} ({lang_lbl})."),
                    _ => format!("{lang_lbl} threshold check {va} at least {vb}."),
                };
                (g, "bool", "bool", format!("{va} >= {vb}"), format!("{va} >= {vb}"), syms2)
            }
            // 14: threshold_lt
            14 => {
                let g = match p_idx {
                    0 => format!("{pverb} {va} is strictly less than {vb}."),
                    1 => format!("{pverb} {va} remains strictly below {vb}."),
                    2 => format!("{pverb} {va} falls strictly below {vb}."),
                    3 => format!("{pverb} {va} stays strictly under {vb}."),
                    4 => format!("{pverb} {noun} {va} is smaller than {vb}."),
                    5 => format!("{pverb} {va} lies strictly beneath {vb}."),
                    6 => format!("Test {va} < {vb} ({lang_lbl})."),
                    _ => format!("{lang_lbl} strict upper-limit check {va} below {vb}."),
                };
                (g, "bool", "bool", format!("{va} < {vb}"), format!("{va} < {vb}"), syms2)
            }
            // 15: eq_check
            15 => {
                let g = match p_idx {
                    0 => format!("{pverb} {va} equals {vb}."),
                    1 => format!("{pverb} {va} and {vb} are equal."),
                    2 => format!("{pverb} {va} matches {vb} exactly."),
                    3 => format!("Test equality {va} == {vb} ({lang_lbl})."),
                    4 => format!("{pverb} {noun} {va} has the same value as {vb}."),
                    5 => format!("{pverb} {va} is identical to {vb}."),
                    6 => format!("{lang_lbl} equality check comparing {va} and {vb}."),
                    _ => format!("Equality predicate for {va} == {vb}."),
                };
                (g, "bool", "bool", format!("{va} == {vb}"), format!("{va} == {vb}"), syms2)
            }
            // 16: both_positive
            16 => {
                let g = match p_idx {
                    0 => format!("{pverb} both {va} and {vb} are strictly positive."),
                    1 => format!("{pverb} {va} > 0 and {vb} > 0."),
                    2 => format!("{pverb} both inputs {va} and {vb} exceed zero."),
                    3 => format!("{pverb} {va} and {vb} are both greater than zero ({lang_lbl})."),
                    4 => format!("{pverb} {noun} {va} is positive and {vb} is positive."),
                    5 => format!("{pverb} both {va} and {vb} stay above zero."),
                    6 => format!("{lang_lbl} predicate checking both {va} and {vb} above zero."),
                    _ => format!("Test {va} > 0 and {vb} > 0 ({lang_lbl})."),
                };
                (
                    g,
                    "bool",
                    "bool",
                    format!("{va} > 0 && {vb} > 0"),
                    format!("{va} > 0 and {vb} > 0"),
                    syms2,
                )
            }
            // 17: either_zero
            17 => {
                let g = match p_idx {
                    0 => format!("{pverb} either {va} or {vb} is zero."),
                    1 => format!("{pverb} {va} == 0 or {vb} == 0."),
                    2 => format!("{pverb} at least one of {va} or {vb} equals zero."),
                    3 => format!("{pverb} {va} is zero or {vb} is zero ({lang_lbl})."),
                    4 => format!("{pverb} either {noun} {va} or {vb} vanishes to zero."),
                    5 => format!("{pverb} {va} or {vb} equals 0."),
                    6 => format!("{lang_lbl} predicate detecting if {va} or {vb} is zero."),
                    _ => format!("Test {va} == 0 or {vb} == 0 ({lang_lbl})."),
                };
                (
                    g,
                    "bool",
                    "bool",
                    format!("{va} == 0 || {vb} == 0"),
                    format!("{va} == 0 or {vb} == 0"),
                    syms2,
                )
            }
            // 18: relu_step
            18 => {
                let g = match p_idx {
                    0 => format!("{verb} ReLU of {va}: {va} if positive, otherwise 0."),
                    1 => format!("Rectify {noun} {va} to zero when {va} is non-positive."),
                    2 => format!("Clamp {va} below at zero: {va} if {va} > 0 else 0."),
                    3 => format!("{verb} {va} when above zero, else return 0 ({lang_lbl})."),
                    4 => format!("{verb} rectified linear activation on {va}."),
                    5 => format!("Zero out negative {noun} {va}, keeping positive {va}."),
                    6 => format!("{lang_lbl} helper zeroing negative {va} values."),
                    _ => format!("Rectified {noun}: {va} if {va} > 0 else 0."),
                };
                (
                    g,
                    "i32",
                    "int",
                    format!("if {va} > 0 {{ {va} }} else {{ 0 }}"),
                    format!("{va} if {va} > 0 else 0"),
                    vec![va.to_string()],
                )
            }
            // 19: weighted_sum a * 2 + b
            _ => {
                let g = match p_idx {
                    0 => format!("{verb} twice {va} plus {vb}."),
                    1 => format!("Double {va} and add {vb} for {noun}."),
                    2 => format!("{verb} {va} * 2 + {vb} ({lang_lbl})."),
                    3 => format!("{verb} two times {va} added to {vb}."),
                    4 => format!("Multiply {va} by 2 then add {vb}."),
                    5 => format!("Weighted {noun} returning 2 * {va} plus {vb}."),
                    6 => format!("{lang_lbl} weighted sum returning 2 * {va} plus {vb}."),
                    _ => format!("{verb} doubled {va} plus {vb}."),
                };
                (
                    g,
                    "i32",
                    "int",
                    format!("{va} * 2 + {vb}"),
                    format!("{va} * 2 + {vb}"),
                    syms2,
                )
            }
        };

        let (head, body, tail) = if is_rust {
            let params = match symbols.len() {
                1 => format!("{va}: i32"),
                2 => format!("{va}: i32, {vb}: i32"),
                _ => format!("{va}: i32, {vb}: i32, {vc}: i32"),
            };
            (
                format!("pub fn {fname}({params}) -> {ret_rs} {{\n    "),
                body_rs,
                "\n}".to_string(),
            )
        } else {
            let params = match symbols.len() {
                1 => format!("{va}: int"),
                2 => format!("{va}: int, {vb}: int"),
                _ => format!("{va}: int, {vb}: int, {vc}: int"),
            };
            (
                format!("def {fname}({params}) -> {ret_py}:\n    return "),
                body_py,
                String::new(),
            )
        };
        let code = format!("{head}{body}{tail}");
        let goal = format!("{domain_ctx}{opener}{goal}");
        out.push(RawCodeDoc {
            lang_id: if is_rust {
                "rust".to_string()
            } else {
                "python".to_string()
            },
            goal,
            code,
            body_parts: Some((head, body, tail)),
            symbols,
            cond,
        });
    }
    out
}

/// Constructs an exact canonical fixed-alignment `ExprBody` canvas block matching
/// `compile_ast_template` bit-for-bit (`pref_len = 16` left-padded with `BPE_PAD_ID`,
/// `block[0..14]` = 14 tokens before body, `block[14..30]` = 16-token `ExprBody` hole at
/// `abs_pos 30..46`, `block[30..32]` = up to 2 tail tokens `\n}` at `abs_pos 46..48`).
fn build_expr_body_sample(
    bpe: &ByteBpeTokenizer,
    doc: &RawCodeDoc,
    slots_idx: usize,
    copy_keys_idx: Option<usize>,
) -> Option<(usize, CodeBlockSample)> {
    let (head, body, tail) = doc.body_parts.as_ref()?;
    let head_ids = bpe.encode_with_copy_spans(head, &doc.symbols);
    let body_ids = bpe.encode_with_copy_spans(body, &doc.symbols);
    let tail_ids = bpe.encode_with_copy_spans(tail, &doc.symbols);

    if head_ids.len() < 14 || body_ids.is_empty() || body_ids.len() > EXPR_BODY_CANVAS_LEN {
        return None;
    }

    let blk_head_start = head_ids.len() - 14;
    let pref_src = &head_ids[blk_head_start.saturating_sub(16)..blk_head_start];
    let mut prefix = vec![BPE_PAD_ID; 16 - pref_src.len()];
    prefix.extend_from_slice(pref_src);

    let mut target_block = [BPE_PAD_ID; VOCODER_BLOCK_SIZE];
    target_block[..14].copy_from_slice(&head_ids[blk_head_start..]);
    for (k, &tok) in body_ids.iter().enumerate() {
        target_block[14 + k] = tok;
    }
    let in_blk_tail = tail_ids.len().min(2);
    target_block[30..(30 + in_blk_tail)].copy_from_slice(&tail_ids[..in_blk_tail]);

    // Bucket index 4 (`train_buckets[8]`, `pref_len = 16`) holds all canonical ExprBody samples.
    Some((
        4usize,
        CodeBlockSample {
            prefix,
            target_block,
            fixed_hole: Some((14, 30)),
            slots_idx,
            cond: doc.cond,
            copy_keys_idx,
        },
    ))
}

/// Constructs a Rust return-type hole sample (`fn ... ->/*HOLE:type*/ { body }`) aligned to
/// `pref_len ∈ {0, 4, 8, 12, 16}` so `E0308` auto-localized signature repair is supervised across
/// all function-name lengths.
fn build_rust_return_type_sample(
    bpe: &ByteBpeTokenizer,
    doc: &RawCodeDoc,
    slots_idx: usize,
    copy_keys_idx: Option<usize>,
) -> Option<(usize, CodeBlockSample)> {
    let arrow = doc.code.find("-> ")?;
    let brace = doc.code[arrow..].find('{')? + arrow;
    let before = &doc.code[..arrow + 2]; // up to "->"
    let ty_tok = &doc.code[arrow + 2..brace - 1]; // e.g. " i32" or " bool"
    let after = &doc.code[brace - 1..]; // " {\n ..."
    let ty_ids = bpe.encode(ty_tok);
    if ty_ids.len() != 1 {
        return None;
    }
    let b_ids = bpe.encode_with_copy_spans(before, &doc.symbols);
    let a_ids = bpe.encode_with_copy_spans(after, &doc.symbols);
    let hole_pos = b_ids.len();
    let mut seq = Vec::with_capacity(b_ids.len() + 1 + a_ids.len());
    seq.extend_from_slice(&b_ids);
    seq.push(ty_ids[0]);
    seq.extend_from_slice(&a_ids);

    let mut chosen: Option<usize> = None;
    for bkt in 0..5usize {
        let p = bkt * 4;
        if p <= hole_pos && seq.len() <= p + VOCODER_BLOCK_SIZE {
            chosen = Some(bkt);
            break;
        }
    }
    if chosen.is_none() {
        for bkt in 0..5usize {
            let p = bkt * 4;
            if p <= hole_pos && hole_pos < p + VOCODER_BLOCK_SIZE {
                chosen = Some(bkt);
                break;
            }
        }
    }
    let pref_bucket = chosen?;
    let pref_len = pref_bucket * 4;
    let prefix = seq[..pref_len].to_vec();
    let mut target_block = [BPE_PAD_ID; VOCODER_BLOCK_SIZE];
    let end = (pref_len + VOCODER_BLOCK_SIZE).min(seq.len());
    for (k, &tok) in seq[pref_len..end].iter().enumerate() {
        target_block[k] = tok;
    }
    let local_hole = hole_pos - pref_len;
    Some((
        pref_bucket,
        CodeBlockSample {
            prefix,
            target_block,
            fixed_hole: Some((local_hole, local_hole + 1)),
            slots_idx,
            cond: doc.cond,
            copy_keys_idx,
        },
    ))
}

/// Trains `code_vocoder_bpe.json` and `code_vocoder_512d.bpk` additively against 100% frozen
/// `512d` encoders and `WorkspaceModel Core v3`.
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

    // 2. Assemble leak-free training corpus (Rust/Python control OR M85 polyglot + replay).
    let out_dir = cfg.out_dir.as_deref().unwrap_or(ckpt_dir);
    let _ = fs::create_dir_all(out_dir);
    let mut docs = harvest_local_code_shards(workspace_root);
    let n_local = docs.len();
    docs.extend(build_procedural_code_docs(
        cfg.num_procedural_samples,
        cfg.seed,
    ));
    if cfg.polyglot {
        let dedup = crate::code_vocoder_polyglot::EvalDedupIndex::from_m85_eval();
        let poly_docs = crate::code_vocoder_polyglot::build_polyglot_procedural_docs(
            cfg.polyglot_samples_per_lang,
            cfg.seed,
            &dedup,
        );
        let n_poly = poly_docs.len();
        docs.extend(poly_docs);
        if let Some(ref rosetta_p) = cfg.rosetta_path {
            let (rdocs, rstats) = crate::code_vocoder_polyglot::load_rosetta_code_docs(
                rosetta_p,
                None,
                &dedup,
            );
            println!(
                "[M85 Data] Rosetta Code (GFDL-1.2): loaded={} dropped_dedup={} dropped_len={} per_lang={:?}",
                rstats.loaded, rstats.dropped_dedup, rstats.dropped_len, rstats.per_lang
            );
            docs.extend(rdocs);
        }
        println!(
            "[M85 Data] polyglot enabled: {} procedural polyglot docs added ({} total docs)",
            n_poly,
            docs.len()
        );
    }
    if docs.len() < cfg.batch_size {
        return Err(WorkspaceError::Store(format!(
            "insufficient M58b/M85 code training docs ({})",
            docs.len()
        )));
    }
    deterministic_shuffle(&mut docs, cfg.seed ^ 0x58B0_1234);

    // 3. Load existing BPE on `--warm-start` (preserving exact token IDs!) or train fresh BPE.
    let bpe_t0 = Instant::now();
    let bpe_path = out_dir.join("code_vocoder_bpe.json");
    let ckpt_path = out_dir.join(format!("code_vocoder_{}d.bpk", cfg.dim));
    let can_warm_start = cfg.warm_start && bpe_path.is_file() && ckpt_path.is_file();
    let bpe = if can_warm_start {
        let loaded = ByteBpeTokenizer::load_json(&bpe_path)
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
        println!(
            "[M58b BPE] warm-start loaded vocab={} (merges={}) from {} ({:.1}s)",
            loaded.vocab_size(),
            loaded.num_merges(),
            bpe_path.display(),
            bpe_t0.elapsed().as_secs_f64()
        );
        loaded
    } else {
        let mut bpe_texts: Vec<String> = Vec::with_capacity(docs.len() + 192);
        for d in &docs {
            if let Some((_, ref body, _)) = d.body_parts {
                bpe_texts.push(body.clone());
            } else {
                bpe_texts.push(d.code.clone());
            }
        }
        let grammar_seed = if cfg.polyglot {
            " + - * / % < <= > >= == != === && || and or not abs min max i32 i64 usize f32 f64 bool int float str number boolean string 0 1 2 3 10 100 0.0 1.0 true false True False -> : ; ? { } ( ) , . \" return if else def pub fn func function export const let div span p section article header footer nav button li class id color background display padding margin width height gap position overflow flex grid block auto hidden relative absolute red blue white black px rem \n    "
        } else {
            " + - * / % < <= > >= == != && || and or not abs min max i32 i64 usize f32 f64 bool int float str 0 1 2 3 10 0.0 1.0 true false True False -> : { } ( ) , . return if else def pub fn \n    "
        };
        for _ in 0..160 {
            bpe_texts.push(grammar_seed.to_string());
        }
        let trained = ByteBpeTokenizer::train_from_texts(&bpe_texts, cfg.vocab_size);
        trained
            .save_json(&bpe_path)
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
        println!(
            "[M58b BPE] trained vocab={} (merges={}) from {} local + {} procedural docs -> {} ({:.1}s)",
            trained.vocab_size(),
            trained.num_merges(),
            n_local,
            docs.len() - n_local,
            bpe_path.display(),
            bpe_t0.elapsed().as_secs_f64()
        );
        trained
    };

    // 4. Pre-encode α-canonicalized goal conditioning `16 × 512d` slots via unified
    //    `build_vocoder_slots_batch` (EXACT 100% parity with `CodeVocoderPipeline` inference!)
    //    + Plane-3 symbol keys.
    let enc_t0 = Instant::now();
    let word_lookup = build_word_embedding_lookup(memory);
    let lookup_fn = |w: &str| word_lookup.get(w).map(Vec::as_slice);
    let canon_goals: Vec<String> = docs
        .iter()
        .map(|d| canonicalize_code_goal_for_lang(&d.lang_id, &d.goal, &d.symbols))
        .collect();
    let slot_items: Vec<(&str, Option<&[Vec<f32>]>)> =
        canon_goals.iter().map(|g| (g.as_str(), None)).collect();
    let raw_slots = build_vocoder_slots_batch(
        &slot_items,
        &ctx_enc,
        lookup_fn,
        &ws_model,
        cfg.dim,
        &infer_dev,
    )?;
    let slot_bank: Vec<QuantizedSlots> = raw_slots
        .iter()
        .map(|s| QuantizedSlots::from_vecs(s, VOCODER_MAX_SLOTS, cfg.dim))
        .collect();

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

    // 5. Strict 5% doc-level validation split (zero doc leakage!) and bucketed block assembly:
    //    Buckets 0..4: standard MDLM blocks (`pref_len = 0, 32, 64, 96`)
    //    Buckets 4..9: whole-body `ExprBody` canvas blocks (`pref_len = 0, 4, 8, 12, 16`) + Rust type holes.
    let n_val_docs = (docs.len() / 20).max(64).min(docs.len() / 5);
    let train_doc_end = docs.len() - n_val_docs;

    let mut train_buckets: [Vec<CodeBlockSample>; 9] = std::array::from_fn(|_| Vec::new());
    let mut val_mdlm_bucket: Vec<CodeBlockSample> = Vec::new();
    let mut val_expr_buckets: [Vec<CodeBlockSample>; 5] = std::array::from_fn(|_| Vec::new());
    let mut copy_annotated_blocks = 0usize;

    for (di, doc) in docs.iter().enumerate() {
        let is_val = di >= train_doc_end;

        // A. Whole-body `ExprBody` canvas sample (for procedural docs).
        if let Some((eb_idx, eb_sample)) =
            build_expr_body_sample(&bpe, doc, di, doc_copy_idx[di])
        {
            if is_val {
                val_expr_buckets[eb_idx].push(eb_sample);
            } else {
                train_buckets[4 + eb_idx].push(eb_sample);
                copy_annotated_blocks += 1;
            }
        }
        // B. Rust return-type hole supervision (~33% of Rust procedural docs, covering all 20 families).
        if !is_val && di % 3 == 0 && doc.code.starts_with("pub fn ") {
            if let Some((ty_idx, ty_sample)) =
                build_rust_return_type_sample(&bpe, doc, di, doc_copy_idx[di])
            {
                train_buckets[4 + ty_idx].push(ty_sample);
            }
        }

        // C. Standard `BD3-LM` MDLM blocks (for procedural docs, only block 0 since `ExprBody`
        //    buckets already supervise the full body + tail, giving a crisp 50/50 split!).
        let mut ids = bpe.encode_with_copy_spans(&doc.code, &doc.symbols);
        ids.push(BPE_EOS_ID);
        ids.truncate(VOCODER_MAX_SEQ_LEN);
        let max_mdlm_blocks = if doc.body_parts.is_some() { 1 } else { 4 };
        let n_blocks = ids.len().div_ceil(VOCODER_BLOCK_SIZE).min(max_mdlm_blocks);
        for (bi, bucket) in train_buckets.iter_mut().enumerate().take(n_blocks) {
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
            let samp = CodeBlockSample {
                prefix,
                target_block,
                fixed_hole: None,
                slots_idx: di,
                cond: doc.cond,
                copy_keys_idx: doc_copy_idx[di],
            };
            if is_val {
                if bi == 0 {
                    val_mdlm_bucket.push(samp);
                }
            } else {
                if has_copy {
                    copy_annotated_blocks += 1;
                }
                bucket.push(samp);
            }
        }
    }

    let total_blocks: usize = train_buckets.iter().map(Vec::len).sum();
    let total_val_expr: usize = val_expr_buckets.iter().map(Vec::len).sum();
    println!(
        "[M58b Data] pre-encoded {} docs (train={}, val={}) -> {} train blocks [mdlm={}/{}/{}/{}, expr={}/{}/{}/{}/{}] | val=[mdlm={}, expr={}] ({:.1}s)",
        docs.len(),
        train_doc_end,
        n_val_docs,
        total_blocks,
        train_buckets[0].len(),
        train_buckets[1].len(),
        train_buckets[2].len(),
        train_buckets[3].len(),
        train_buckets[4].len(),
        train_buckets[5].len(),
        train_buckets[6].len(),
        train_buckets[7].len(),
        train_buckets[8].len(),
        val_mdlm_bucket.len(),
        total_val_expr,
        enc_t0.elapsed().as_secs_f64()
    );

    // 6. Initialize (or warm-start load) shared `TextVocoder` (`~19.5M` params) and train.
    let mut voc_cfg = TextVocoderConfig::for_dim(cfg.dim);
    voc_cfg.vocab_size = bpe.vocab_size();
    let mut vocoder = if can_warm_start {
        println!("[M58b Model] warm-starting from {}", ckpt_path.display());
        TextVocoder::new(&voc_cfg, &train_dev)
            .load_checkpoint(&ckpt_path)
            .map_err(|e| WorkspaceError::Store(format!("warm-start load failed: {e}")))?
    } else {
        TextVocoder::new(&voc_cfg, &train_dev)
    };
    let param_count = vocoder.param_count();
    println!(
        "[M58b Model] CodeVocoder params={} ({:.2} MiB FP32) | warm_start={} epochs={} bs={} lr={:.1e} optim={}",
        param_count,
        (param_count as f64) * 4.0 / (1024.0 * 1024.0),
        can_warm_start,
        cfg.epochs,
        cfg.batch_size,
        cfg.lr,
        cfg.optimizer.as_str()
    );

    let mut opt = cfg
        .optimizer
        .init_optimizer(1.0e-2, Some(GradientClippingConfig::Norm(1.0)));

    let bs = cfg.batch_size.max(8);
    let steps_per_epoch: usize = train_buckets
        .iter()
        .enumerate()
        .map(|(bi, b)| {
            if bi == 0 {
                (b.len() / bs) / 2
            } else {
                b.len() / bs
            }
        })
        .sum();
    if steps_per_epoch == 0 {
        return Err(WorkspaceError::Store(
            "no full batches available for M58b CodeVocoder training".to_string(),
        ));
    }
    let total_steps = (cfg.epochs * steps_per_epoch).max(1);
    let warmup_steps = if can_warm_start {
        (total_steps / 20).max(1)
    } else {
        (total_steps / 10).max(1)
    };
    let mut global_step = 0usize;
    let mut rng = cfg.seed ^ if can_warm_start { 0xC0DE_58BB } else { 0xC0DE_D1FF };
    let mut final_loss = 0.0f32;
    let mut final_mdlm_loss = 0.0f32;
    let mut final_copy_loss = 0.0f32;
    let mut best_val_mdlm = f32::INFINITY;
    let mut best_val_body_acc = 0.0f32;
    let mut best_val_copy = 0.0f32;
    let v_size = voc_cfg.vocab_size;
    let blk = VOCODER_BLOCK_SIZE;
    let mut bucket_masks_cache: std::collections::HashMap<(usize, usize), VocoderBucketMasks> =
        std::collections::HashMap::new();

    for ep in 0..cfg.epochs {
        let ep_t0 = Instant::now();
        for (bi, bkt) in train_buckets.iter_mut().enumerate() {
            deterministic_shuffle(bkt, cfg.seed.wrapping_add((ep as u64) * 9973 + bi as u64));
        }
        let mut schedule: Vec<(usize, usize)> = Vec::with_capacity(steps_per_epoch);
        for (bi, bkt) in train_buckets.iter().enumerate() {
            let nb = if bi == 0 {
                (bkt.len() / bs) / 2
            } else {
                bkt.len() / bs
            };
            for k in 0..nb {
                schedule.push((bi, k * bs));
            }
        }
        deterministic_shuffle(&mut schedule, cfg.seed.wrapping_add((ep as u64) * 4099));

        let mut loss_sum = 0.0f32;
        let mut mdlm_sum = 0.0f32;
        let mut copy_sum = 0.0f32;
        let mut loss_acc = Tensor::<1>::zeros([1], &train_dev).cast(FloatDType::F32);
        let mut mdlm_acc = Tensor::<1>::zeros([1], &train_dev).cast(FloatDType::F32);
        let mut copy_acc = Tensor::<1>::zeros([1], &train_dev).cast(FloatDType::F32);
        let mut acc_steps = 0usize;
        let mut step_cnt = 0usize;

        for &(bi, off) in &schedule {
            global_step += 1;
            let lr = if global_step <= warmup_steps {
                cfg.lr * (global_step as f64 / warmup_steps as f64)
            } else {
                let prog = (global_step - warmup_steps) as f64
                    / (total_steps.saturating_sub(warmup_steps).max(1)) as f64;
                let min_lr = cfg.lr * 0.06;
                min_lr + 0.5 * (cfg.lr - min_lr) * (1.0 + (std::f64::consts::PI * prog).cos())
            };

            let slice = &train_buckets[bi][off..off + bs];
            let pref_len = slice[0].prefix.len();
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
                let (t, rb_w) = if let Some((hs, he)) = samp.fixed_hole {
                    let hlen = he.saturating_sub(hs).max(1);
                    let t_eff = (hlen as f32 / blk as f32).clamp(0.10, 1.0);
                    // Also occasionally partially-unmask fixed ExprBody holes so
                    // iterative multi-step diffusion denoising sees realistic intermediate states!
                    (t_eff, 1.0f32)
                } else {
                    let u = splitmix64_unit_f32(&mut rng);
                    let t_val = 0.08 + 0.92 * u;
                    (t_val, (1.0 / t_val.clamp(0.18, 1.0)).min(5.5))
                };
                let partial_hole_ratio = if samp.fixed_hole.is_some() {
                    if (splitmix64_next(&mut rng) % 100) < 45 {
                        0.08 + 0.90 * splitmix64_unit_f32(&mut rng)
                    } else {
                        1.0
                    }
                } else {
                    1.0
                };
                noise_t_vals.push((t * partial_hole_ratio).clamp(0.08, 1.0));

                for &pid in &samp.prefix {
                    seq_i32.push(pid as i32);
                }

                let mut valid_len = 0usize;
                for (pos, &tok) in samp.target_block.iter().enumerate() {
                    if tok != BPE_PAD_ID {
                        valid_len = pos + 1;
                    }
                }
                let valid_len = valid_len.max(1);
                let force_draw = splitmix64_next(&mut rng) as usize;
                let force_pos = if let Some((hs, he)) = samp.fixed_hole {
                    hs + (force_draw % he.saturating_sub(hs).max(1))
                } else {
                    force_draw % valid_len
                };

                for (pos, &tok) in samp.target_block.iter().enumerate() {
                    tgt_i32.push(tok as i32);
                    let is_m = if let Some((hs, he)) = samp.fixed_hole {
                        if pos >= hs && pos < he {
                            if partial_hole_ratio >= 0.999 || pos == force_pos {
                                true
                            } else {
                                splitmix64_unit_f32(&mut rng) < partial_hole_ratio
                            }
                        } else {
                            false
                        }
                    } else {
                        let p_draw = splitmix64_unit_f32(&mut rng);
                        // Textbook LLaDA/BD3-LM masked-PAD: PAD tokens also participate in masking!
                        p_draw < t || pos == force_pos
                    };

                    if is_m {
                        seq_i32.push(BPE_MASK_ID as i32);
                        let tok_w = if tok == BPE_PAD_ID {
                            if samp.fixed_hole.is_some() {
                                rb_w * 0.45
                            } else {
                                rb_w * 0.25
                            }
                        } else if tok == BPE_EOS_ID {
                            rb_w * 1.5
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

                let row_slot_off = s_mask.len();
                slot_bank[samp.slots_idx].dequantize_into(
                    VOCODER_MAX_SLOTS,
                    cfg.dim,
                    &mut s_flat,
                    &mut s_mask,
                );
                // Smooth annealed per-slot dropout on slots `1..VOCODER_MAX_SLOTS` (never dropping
                // slot 0): 8% during main epochs, 0% on the final 3 cosine-tail epochs.
                let slot_drop_pct = if ep + 3 >= cfg.epochs { 0 } else { 8 };
                for si in 1..VOCODER_MAX_SLOTS {
                    if s_mask[row_slot_off + si] > 0.5
                        && (splitmix64_next(&mut rng) % 100) < slot_drop_pct
                    {
                        s_mask[row_slot_off + si] = 0.0;
                    }
                }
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

            let masks = bucket_masks_cache
                .entry((total_len, pref_len))
                .or_insert_with(|| VocoderBucketMasks::new(total_len, pref_len, &train_dev));
            let (h_blk, cg_logits, cs_logits) = vocoder.forward_block_backbone_cached(
                seq_t,
                masks,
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
                let padded_m = (n_masked.div_ceil(64) * 64).max(64);
                masked_idx.resize(padded_m, 0);
                masked_tgt.resize(padded_m, 0);
                masked_w.resize(padded_m, 0.0);
                let idx_t = Tensor::<1, Int>::from_data(
                    TensorData::new(masked_idx, [padded_m]),
                    &train_dev,
                );
                let h_sel = h_blk.reshape([n_tok, d_model]).select(0, idx_t);
                let v_sel = vocoder.forward_lm_head_2d(h_sel).cast(FloatDType::F32);
                let log_probs = activation::log_softmax(v_sel, 1);
                let tgt_t = Tensor::<2, Int>::from_data(
                    TensorData::new(masked_tgt, [padded_m, 1]),
                    &train_dev,
                );
                let nll = -log_probs.gather(1, tgt_t).reshape([padded_m]);
                let mw_t =
                    Tensor::<1>::from_data(TensorData::new(masked_w, [padded_m]), &train_dev)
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

            let cg_flat = cg_logits.reshape([n_tok]).cast(FloatDType::F32);
            let cg_tgt_t =
                Tensor::<1>::from_data(TensorData::new(copy_gate_tgt, [n_tok]), &train_dev)
                    .cast(FloatDType::F32);
            let bce = activation::relu(cg_flat.clone()) - cg_flat.clone() * cg_tgt_t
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
                l_copy_gate.mul_scalar(0.35) + l_copy_slot.mul_scalar(0.55)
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
                    return Err(WorkspaceError::Store(format!(
                        "non-finite loss ({l_chunk}) in M58b CodeVocoder epoch {} step {}",
                        ep + 1,
                        step_cnt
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
                    "non-finite loss ({l_chunk}) in M58b CodeVocoder epoch {} step {}",
                    ep + 1,
                    step_cnt
                )));
            }
            loss_sum += l_chunk;
            mdlm_sum += packed.get(1).copied().unwrap_or(0.0);
            copy_sum += packed.get(2).copied().unwrap_or(0.0);
        }

        // Strict held-out validation pass (ExprBody 1-shot token & exact-match accuracy + MDLM loss).
        let valid_model = vocoder.valid().to_device(&infer_dev);
        let (val_mdlm, val_body_acc, val_body_exact, val_copy) = evaluate_code_vocoder_val(
            &valid_model,
            &val_mdlm_bucket,
            &val_expr_buckets,
            &slot_bank,
            &copy_bank,
            cfg.dim,
            voc_cfg.d_model,
            &infer_dev,
        );

        let denom = step_cnt.max(1) as f32;
        final_loss = loss_sum / denom;
        final_mdlm_loss = mdlm_sum / denom;
        final_copy_loss = copy_sum / denom;

        let improved = val_mdlm < best_val_mdlm;
        if improved {
            best_val_mdlm = val_mdlm;
            best_val_body_acc = val_body_acc;
            best_val_copy = val_copy;
            valid_model
                .save_checkpoint(&ckpt_path)
                .map_err(|e| WorkspaceError::Store(e.to_string()))?;
        }
        println!(
            "  [M58b ep {}/{}] steps={} train={:.4} (mdlm={:.4}, copy={:.4}) | val_mdlm={:.4} (ppl={:.2}) val_body_acc={:.1}% exact={:.1}% val_copy={:.4}{} ({:.1}s)",
            ep + 1,
            cfg.epochs,
            step_cnt,
            final_loss,
            final_mdlm_loss,
            final_copy_loss,
            val_mdlm,
            val_mdlm.exp().min(9999.0),
            val_body_acc * 100.0,
            val_body_exact * 100.0,
            val_copy,
            if improved { " *best*" } else { "" },
            ep_t0.elapsed().as_secs_f64()
        );
    }

    if !best_val_mdlm.is_finite() {
        vocoder
            .valid()
            .to_device(&infer_dev)
            .save_checkpoint(&ckpt_path)
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
        best_val_mdlm = final_mdlm_loss;
    }

    println!(
        "[M58b] saved best {} (val_mdlm={:.4}, val_body_acc={:.1}%, {:.1}s total)",
        ckpt_path.display(),
        best_val_mdlm,
        best_val_body_acc * 100.0,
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
        best_val_mdlm,
        val_body_tok_acc: best_val_body_acc,
        val_copy_loss: best_val_copy,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

#[allow(clippy::too_many_arguments)]
fn evaluate_code_vocoder_val(
    vocoder: &TextVocoder,
    val_mdlm_bucket: &[CodeBlockSample],
    val_expr_buckets: &[Vec<CodeBlockSample>; 5],
    slot_bank: &[QuantizedSlots],
    copy_bank: &[QuantizedSlots],
    dim: usize,
    d_model: usize,
    device: &Device,
) -> (f32, f32, f32, f32) {
    let blk = VOCODER_BLOCK_SIZE;
    let eval_bs = 32usize;
    let mut nll_sum = 0.0f64;
    let mut nll_cnt = 0usize;
    let mut body_correct = 0usize;
    let mut body_total = 0usize;
    let mut body_exact_ok = 0usize;
    let mut body_exact_total = 0usize;
    let mut copy_loss_sum = 0.0f64;
    let mut copy_cnt = 0usize;

    let mut run_slice = |slice: &[CodeBlockSample], is_expr: bool| {
        if slice.is_empty() {
            return;
        }
        let b = slice.len();
        let pref_len = slice[0].prefix.len();
        let total_len = pref_len + blk;
        let mut seq_i32 = Vec::with_capacity(b * total_len);
        let mut masked_idx = Vec::new();
        let mut masked_tgt = Vec::new();
        let mut s_flat = Vec::with_capacity(b * VOCODER_MAX_SLOTS * dim);
        let mut s_mask = Vec::with_capacity(b * VOCODER_MAX_SLOTS);
        let mut c_flat = Vec::with_capacity(b * VOCODER_COND_DIM);
        let mut ck_flat = Vec::with_capacity(b * VOCODER_MAX_COPY_SLOTS * dim);
        let mut ck_mask = Vec::with_capacity(b * VOCODER_MAX_COPY_SLOTS);
        let mut noise_t = Vec::with_capacity(b);
        let mut copy_targets: Vec<(usize, usize)> = Vec::new();

        for (row, samp) in slice.iter().enumerate() {
            for &pid in &samp.prefix {
                seq_i32.push(pid as i32);
            }
            noise_t.push(0.50);
            for (pos, &tok) in samp.target_block.iter().enumerate() {
                let is_m = if let Some((hs, he)) = samp.fixed_hole {
                    pos >= hs && pos < he
                } else {
                    (row + pos) % 2 == 0
                };
                if is_m {
                    seq_i32.push(BPE_MASK_ID as i32);
                    let flat_i = row * blk + pos;
                    masked_idx.push(flat_i as i32);
                    masked_tgt.push(tok as i32);
                    if tok >= BPE_COPY_BASE_ID
                        && tok < BPE_COPY_BASE_ID + (BPE_MAX_COPY_SLOTS as u16)
                    {
                        copy_targets.push((flat_i, (tok - BPE_COPY_BASE_ID) as usize));
                    }
                } else {
                    seq_i32.push(tok as i32);
                }
            }
            slot_bank[samp.slots_idx].dequantize_into(VOCODER_MAX_SLOTS, dim, &mut s_flat, &mut s_mask);
            c_flat.extend_from_slice(&samp.cond);
            if let Some(cidx) = samp.copy_keys_idx {
                copy_bank[cidx].dequantize_into(VOCODER_MAX_COPY_SLOTS, dim, &mut ck_flat, &mut ck_mask);
            } else {
                ck_flat.extend(std::iter::repeat_n(0.0f32, VOCODER_MAX_COPY_SLOTS * dim));
                ck_mask.extend(std::iter::repeat_n(0.0f32, VOCODER_MAX_COPY_SLOTS));
            }
        }
        if masked_idx.is_empty() {
            return;
        }
        let seq_t = Tensor::<2, Int>::from_data(TensorData::new(seq_i32, [b, total_len]), device);
        let slots_t = Tensor::<3>::from_data(TensorData::new(s_flat, [b, VOCODER_MAX_SLOTS, dim]), device);
        let smask_t = Tensor::<2>::from_data(TensorData::new(s_mask, [b, VOCODER_MAX_SLOTS]), device);
        let cond_t = Tensor::<2>::from_data(TensorData::new(c_flat, [b, VOCODER_COND_DIM]), device);
        let ck_t = Tensor::<3>::from_data(TensorData::new(ck_flat, [b, VOCODER_MAX_COPY_SLOTS, dim]), device);
        let cmask_t = Tensor::<2>::from_data(TensorData::new(ck_mask, [b, VOCODER_MAX_COPY_SLOTS]), device);

        let (h_blk, _cg, cs_logits) = vocoder.forward_block_backbone(
            seq_t, pref_len, slots_t, smask_t, cond_t, ck_t, cmask_t, &noise_t,
        );
        let n_m = masked_idx.len();
        let idx_t = Tensor::<1, Int>::from_data(TensorData::new(masked_idx, [n_m]), device);
        let h_sel = h_blk.reshape([b * blk, d_model]).select(0, idx_t);
        let v_sel = vocoder.forward_lm_head_2d(h_sel).cast(FloatDType::F32);
        let lp = activation::log_softmax(v_sel.clone(), 1);
        let tgt_t = Tensor::<2, Int>::from_data(TensorData::new(masked_tgt.clone(), [n_m, 1]), device);
        let nll_t = -lp.gather(1, tgt_t).reshape([n_m]);
        if let Ok(v) = nll_t
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
        {
            for x in v {
                if x.is_finite() {
                    nll_sum += x as f64;
                    nll_cnt += 1;
                }
            }
        }
        if is_expr {
            if let Ok(preds) = v_sel
                .argmax(1)
                .reshape([n_m])
                .into_data()
                .convert::<i32>()
                .try_to_vec::<i32>()
            {
                for (&p, &t) in preds.iter().zip(masked_tgt.iter()) {
                    body_total += 1;
                    if p == t {
                        body_correct += 1;
                    }
                }
                // Check whole-body 16-token exact match per sample in the batch.
                if preds.len() == b * EXPR_BODY_CANVAS_LEN {
                    for row in 0..b {
                        body_exact_total += 1;
                        let s = row * EXPR_BODY_CANVAS_LEN;
                        if preds[s..s + EXPR_BODY_CANVAS_LEN]
                            == masked_tgt[s..s + EXPR_BODY_CANVAS_LEN]
                        {
                            body_exact_ok += 1;
                        }
                    }
                }
            }
        }
        if !copy_targets.is_empty() {
            let cs_lp = activation::log_softmax(
                cs_logits
                    .reshape([b * blk, VOCODER_MAX_COPY_SLOTS])
                    .cast(FloatDType::F32),
                1,
            );
            if let Ok(cs_vec) = cs_lp
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
            {
                for &(flat_i, cslot) in &copy_targets {
                    if let Some(&val) = cs_vec.get(flat_i * VOCODER_MAX_COPY_SLOTS + cslot) {
                        if val.is_finite() {
                            copy_loss_sum += (-val) as f64;
                            copy_cnt += 1;
                        }
                    }
                }
            }
        }
    };

    for chunk in val_mdlm_bucket.chunks(eval_bs).take(8) {
        run_slice(chunk, false);
    }
    for eb in val_expr_buckets {
        for chunk in eb.chunks(eval_bs).take(8) {
            run_slice(chunk, true);
        }
    }

    let val_mdlm = if nll_cnt > 0 {
        (nll_sum / nll_cnt as f64) as f32
    } else {
        f32::INFINITY
    };
    let val_body_acc = if body_total > 0 {
        body_correct as f32 / body_total as f32
    } else {
        0.0
    };
    let val_body_exact = if body_exact_total > 0 {
        body_exact_ok as f32 / body_exact_total as f32
    } else {
        0.0
    };
    let val_copy = if copy_cnt > 0 {
        (copy_loss_sum / copy_cnt as f64) as f32
    } else {
        0.0
    };
    (val_mdlm, val_body_acc, val_body_exact, val_copy)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn procedural_docs_splitmix_uniformity() {
        let docs = build_procedural_code_docs(4000, 58);
        assert_eq!(docs.len(), 4000);

        let mut goals_by_fam_lang: Vec<HashSet<String>> = vec![HashSet::new(); 40];
        let mut rust_has_x_in = false;
        let mut rust_has_lhs = false;
        let mut py_has_x_in = false;
        let mut py_has_lhs = false;

        for (i, d) in docs.iter().enumerate() {
            let is_rust = d.lang_id == "rust";
            let fam = (i / 2) % 20;
            let bucket = fam * 2 + if is_rust { 0 } else { 1 };
            let cg = canonicalize_code_goal_for_lang(&d.lang_id, &d.goal, &d.symbols);
            goals_by_fam_lang[bucket].insert(cg);
            if let Some(first_sym) = d.symbols.first() {
                if is_rust {
                    if first_sym == "x_in" {
                        rust_has_x_in = true;
                    }
                    if first_sym == "lhs" {
                        rust_has_lhs = true;
                    }
                } else {
                    if first_sym == "x_in" {
                        py_has_x_in = true;
                    }
                    if first_sym == "lhs" {
                        py_has_lhs = true;
                    }
                }
            }
        }

        for (bucket, set) in goals_by_fam_lang.iter().enumerate() {
            assert!(
                set.len() >= 40,
                "family={} lang={} only saw {} distinct canonical goals (expected >= 40)",
                bucket / 2,
                if bucket % 2 == 0 { "Rust" } else { "Python" },
                set.len()
            );
        }
        assert!(rust_has_x_in && rust_has_lhs, "Rust must sample both even and odd var_a_pool entries");
        assert!(py_has_x_in && py_has_lhs, "Python must sample both even and odd var_a_pool entries");
    }
}
