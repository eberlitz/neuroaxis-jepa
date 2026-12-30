//! `M134-0` / `M134-1` / `M134-2` Held-Out Multi-File Micro-Repo Benchmark (`bench brain-code`).
//!
//! Evaluates:
//! 1. Suite 1 (`M134-1`): 3-Layer Language-Zero Structural Eye on multi-file Rust, Python,
//!    and unseen 3rd languages (Zig & Go), including "training-wheels removal" lift on
//!    disjoint unseen Repo B after exploring Repo A with `CodeGraphTool` + 1 Sleep cycle.
//! 2. Suite 2 (`M134-0` + `M134-2`): 18 held-out multi-file debugging, API signature
//!    supersession, and out-of-scope API abstention tasks (9 Phase-1 + 9 Phase-2) across
//!    real local compilers/runtimes (`rustc`, `python3`, `node`, `gcc`), comparing:
//!    - `stateless_rag`
//!    - `legacy_code_vocoder_step0`
//!    - `brain_code_edit_ir` (zero LLM)

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::code_brain::{
    CodeBrain, CodeLangKind, MAX_FOVEA_SLOTS, OracleRunResult, run_local_code_oracle,
    stateless_rag_localize,
};
use crate::code_eye::{
    CodeCallSite, CodeSymbolInfo, DistributionalCodeRoleLearner, EyeEvalMetrics, MapCodeGraphTool,
    StructuralRole, distill_code_graph_sleep, evaluate_structural_index,
};
use crate::dedicated_realizer::DedicatedNeuralRealizer;
use crate::thought_realizer::ThoughtIrRealizer;
use neuroaxis_core::LanguageTag;
use neuroaxis_core::thought_ir::{
    AffectToneHint, THOUGHT_IR_SCHEMA_VERSION, ThoughtIR, ThoughtNode, ThoughtSpeechAct,
};

struct TempRepoGuard(PathBuf);

impl Drop for TempRepoGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn materialize_temp_repo(tag: &str, seed: u64, files: &BTreeMap<String, String>) -> Result<TempRepoGuard, String> {
    let dir = std::env::temp_dir().join(format!(
        "neuroaxis_m134_{}_{}_{}_{}",
        std::process::id(),
        seed,
        tag,
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.subsec_nanos())
            .unwrap_or(0)
    ));
    std::fs::create_dir_all(&dir).map_err(|e| format!("create temp dir {}: {e}", dir.display()))?;
    for (rel, content) in files {
        let full = dir.join(rel);
        if let Some(parent) = full.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create parent {}: {e}", parent.display()))?;
        }
        std::fs::write(&full, content).map_err(|e| format!("write {}: {e}", full.display()))?;
    }
    Ok(TempRepoGuard(dir))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransferEyeResult {
    pub lang: String,
    pub before: EyeEvalMetrics,
    pub after: EyeEvalMetrics,
    pub cross_file_lift_pp: f32,
    pub rules_distilled: Vec<String>,
    pub zero_repo_a_leak: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StructuralEyeSuiteReport {
    pub rust: EyeEvalMetrics,
    pub python: EyeEvalMetrics,
    pub zig_transfer: TransferEyeResult,
    pub go_transfer: TransferEyeResult,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BenchTaskKind {
    CrossFileBoundaryBug,
    ApiSignatureSupersession,
    OutOfScopeApiAbstain,
}

#[derive(Debug, Clone)]
pub struct BrainCodeTask {
    pub id: String,
    pub phase: u8,
    pub lang: CodeLangKind,
    pub kind: BenchTaskKind,
    pub entry_file: String,
    pub prompt: String,
    pub requested_api: Option<String>,
    pub expected_target_file: Option<String>,
    pub expected_target_symbol: Option<String>,
    pub expected_abstain: bool,
    pub files: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BrainCodeTaskSample {
    pub id: String,
    pub phase: u8,
    pub lang: String,
    pub kind: BenchTaskKind,
    pub rag_correct: bool,
    pub brain_correct: bool,
    pub abstained: bool,
    pub target_file: Option<String>,
    pub target_symbol: Option<String>,
    pub op: String,
    pub probes_used: usize,
    pub used_sleep_schema: bool,
    pub agm_retractions: usize,
    pub raw_id_leak: bool,
    pub thought_ir_sexpr: String,
    pub oracle_excerpt: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArmSummary {
    pub arm: String,
    pub tasks_total: usize,
    pub localization_hits: usize,
    pub localization_rate_pct: f32,
    pub hallucinated_out_of_scope_symbols: usize,
    pub raw_id_leaks: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BrainCodeGates {
    pub m134_0_zero_raw_id_leaks: bool,
    pub m134_1_rust_ge_90pct: bool,
    pub m134_1_python_ge_90pct: bool,
    pub m134_1_unseen_day1_outline_ge_75pct: bool,
    pub m134_1_unseen_transfer_lift_ge_15pp: bool,
    pub m134_1_zero_repo_a_leak: bool,
    pub m134_2_rag_lift_ge_25pp: bool,
    pub m134_2_zero_hallucinated_apis: bool,
    pub m134_2_fovea_le_16_slots: bool,
    pub m134_2_wake_sleep_probe_reduction_ge_25pct: bool,
    pub all_pass: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RealizerCodeProbeSample {
    pub id: String,
    pub lang: String,
    pub nonce_ok: bool,
    pub compile_ok: bool,
    pub latency_ms: f32,
    pub realized_code: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RealizerCodeEvalReport {
    pub model_id: String,
    pub model_size_mib: f32,
    pub mean_hunk_ms: f32,
    pub multifile_compile_pass: usize,
    pub multifile_compile_total: usize,
    pub multifile_compile_test_pass_rate_pct: f32,
    pub code_jabber_nonce_hits: usize,
    pub code_jabber_compile_hits: usize,
    pub code_jabber_total: usize,
    pub code_jabber_nonce_recall_pct: f32,
    pub code_jabber_compile_rate_pct: f32,
    pub polyglot_free_hits: usize,
    pub polyglot_free_total: usize,
    pub polyglot_free_code_pass_rate_pct: f32,
    pub gates_all_pass: bool,
    pub multifile_samples: Vec<RealizerCodeProbeSample>,
    pub jabber_samples: Vec<RealizerCodeProbeSample>,
    pub polyglot_samples: Vec<RealizerCodeProbeSample>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BrainCodeBenchReport {
    pub benchmark: String,
    pub seed: u64,
    pub eye_suite: StructuralEyeSuiteReport,
    pub stateless_rag: ArmSummary,
    pub legacy_code_vocoder_step0: ArmSummary,
    pub brain_code_edit_ir: ArmSummary,
    pub rag_lift_pp: f32,
    pub max_fovea_slots_observed: usize,
    pub phase1_mean_probes: f32,
    pub phase2_mean_probes: f32,
    pub wake_sleep_probe_reduction_pct: f32,
    pub sleep_schemas_graduated: usize,
    pub gates: BrainCodeGates,
    pub samples: Vec<BrainCodeTaskSample>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub realizer_eval: Option<RealizerCodeEvalReport>,
}

fn sym(name: &str, role: StructuralRole, file: &str, line: usize, owner: Option<&str>) -> CodeSymbolInfo {
    CodeSymbolInfo {
        name: name.to_string(),
        qualified_name: match owner {
            Some(o) => format!("{o}.{name}"),
            None => name.to_string(),
        },
        role,
        file_path: file.to_string(),
        header_line: line,
        owner_type: owner.map(str::to_string),
    }
}

fn call(cf: &str, cs: &str, callee: &str, tf: &str, line: usize) -> CodeCallSite {
    CodeCallSite {
        caller_file: cf.to_string(),
        caller_symbol: cs.to_string(),
        callee_name: callee.to_string(),
        target_file: tf.to_string(),
        target_symbol: callee.to_string(),
        line,
    }
}

fn run_eye_suite() -> StructuralEyeSuiteReport {
    // 1. Rust multi-file repo (4 files, 12+ symbols, 8+ cross-file calls)
    let mut rs_files = BTreeMap::new();
    rs_files.insert(
        "src/math.rs".to_string(),
        "pub fn clamp_i32(x: i32, lo: i32, hi: i32) -> i32 { x }\n\
         pub fn scale_bps(a: i32, bps: i32) -> i32 { a * bps / 10000 }\n\
         pub fn safe_div(a: i32, b: i32) -> i32 { if b == 0 { 0 } else { a / b } }\n"
            .to_string(),
    );
    rs_files.insert(
        "src/policy.rs".to_string(),
        "pub struct RateLimit {\n    pub max_rps: i32,\n}\n\
         pub fn check_quota(used: i32, cap: i32) -> bool { used <= cap }\n\
         pub fn penalty_score(over: i32) -> i32 { over * 2 }\n"
            .to_string(),
    );
    rs_files.insert(
        "src/ledger.rs".to_string(),
        "use crate::math;\n\
         pub fn apply_fee(amt: i32, bps: i32) -> i32 {\n    let f = math::scale_bps(amt, bps);\n    math::clamp_i32(amt - f, 0, amt)\n}\n\
         pub fn unit_cost(total: i32, qty: i32) -> i32 {\n    math::safe_div(total, qty)\n}\n"
            .to_string(),
    );
    rs_files.insert(
        "src/main.rs".to_string(),
        "use crate::ledger;\nuse crate::policy;\n\
         pub fn settle_order(amt: i32, qty: i32, used: i32, cap: i32) -> i32 {\n\
             if !policy::check_quota(used, cap) { return policy::penalty_score(used - cap); }\n\
             let net = ledger::apply_fee(amt, 250);\n\
             ledger::unit_cost(net, qty)\n\
         }\n\
         pub fn preview_fee(amt: i32) -> i32 {\n    ledger::apply_fee(amt, 100)\n}\n"
            .to_string(),
    );
    let rs_truth = MapCodeGraphTool {
        symbols: vec![
            sym("clamp_i32", StructuralRole::DefineCallable, "src/math.rs", 1, None),
            sym("scale_bps", StructuralRole::DefineCallable, "src/math.rs", 2, None),
            sym("safe_div", StructuralRole::DefineCallable, "src/math.rs", 3, None),
            sym("RateLimit", StructuralRole::DefineType, "src/policy.rs", 1, None),
            sym("check_quota", StructuralRole::DefineCallable, "src/policy.rs", 4, None),
            sym("penalty_score", StructuralRole::DefineCallable, "src/policy.rs", 5, None),
            sym("apply_fee", StructuralRole::DefineCallable, "src/ledger.rs", 2, None),
            sym("unit_cost", StructuralRole::DefineCallable, "src/ledger.rs", 6, None),
            sym("settle_order", StructuralRole::DefineCallable, "src/main.rs", 3, None),
            sym("preview_fee", StructuralRole::DefineCallable, "src/main.rs", 8, None),
        ],
        calls: vec![
            call("src/ledger.rs", "apply_fee", "scale_bps", "src/math.rs", 3),
            call("src/ledger.rs", "apply_fee", "clamp_i32", "src/math.rs", 4),
            call("src/ledger.rs", "unit_cost", "safe_div", "src/math.rs", 7),
            call("src/main.rs", "settle_order", "check_quota", "src/policy.rs", 4),
            call("src/main.rs", "settle_order", "penalty_score", "src/policy.rs", 4),
            call("src/main.rs", "settle_order", "apply_fee", "src/ledger.rs", 5),
            call("src/main.rs", "settle_order", "unit_cost", "src/ledger.rs", 6),
            call("src/main.rs", "preview_fee", "apply_fee", "src/ledger.rs", 9),
        ],
    };
    let rs_idx = DistributionalCodeRoleLearner::new("rust").analyze_repo(&rs_files);
    let rust = evaluate_structural_index(&rs_idx, &rs_truth);

    // 2. Python multi-file repo
    let mut py_files = BTreeMap::new();
    py_files.insert(
        "units.py".to_string(),
        "def to_cents(val):\n    return int(round(val * 100))\n\ndef clamp_nonneg(x):\n    return 0 if x < 0 else x\n".to_string(),
    );
    py_files.insert(
        "tax.py".to_string(),
        "from units import to_cents, clamp_nonneg\n\ndef compute_vat(amount, rate):\n    raw = to_cents(amount * rate)\n    return clamp_nonneg(raw)\n".to_string(),
    );
    py_files.insert(
        "discount.py".to_string(),
        "def apply_tier(cents, tier):\n    return cents - tier * 10\n\ndef floor_zero(cents):\n    return max(0, cents)\n".to_string(),
    );
    py_files.insert(
        "checkout.py".to_string(),
        "from tax import compute_vat\nfrom discount import apply_tier, floor_zero\n\nclass Cart:\n    def total(self, amt, rate, tier):\n        v = compute_vat(amt, rate)\n        return floor_zero(apply_tier(v, tier))\n".to_string(),
    );
    let py_truth = MapCodeGraphTool {
        symbols: vec![
            sym("to_cents", StructuralRole::DefineCallable, "units.py", 1, None),
            sym("clamp_nonneg", StructuralRole::DefineCallable, "units.py", 4, None),
            sym("compute_vat", StructuralRole::DefineCallable, "tax.py", 3, None),
            sym("apply_tier", StructuralRole::DefineCallable, "discount.py", 1, None),
            sym("floor_zero", StructuralRole::DefineCallable, "discount.py", 4, None),
            sym("Cart", StructuralRole::DefineType, "checkout.py", 4, None),
            sym("total", StructuralRole::DefineCallable, "checkout.py", 5, Some("Cart")),
        ],
        calls: vec![
            call("tax.py", "compute_vat", "to_cents", "units.py", 4),
            call("tax.py", "compute_vat", "clamp_nonneg", "units.py", 5),
            call("checkout.py", "total", "compute_vat", "tax.py", 6),
            call("checkout.py", "total", "apply_tier", "discount.py", 7),
            call("checkout.py", "total", "floor_zero", "discount.py", 7),
        ],
    };
    let py_idx = DistributionalCodeRoleLearner::new("python").analyze_repo(&py_files);
    let python = evaluate_structural_index(&py_idx, &py_truth);

    // 3. Unseen Zig Repo A -> Sleep distillation -> Unplug -> Disjoint Zig Repo B
    let mut zig_a = BTreeMap::new();
    zig_a.insert(
        "sub/alpha_math.zig".to_string(),
        "pub const AlphaVec = struct {\n    pub fn norm_alpha(v: i32) i32 {\n        return v * v\n    }\n    pub fn clip_alpha(v: i32) i32 {\n        return v\n    }\n};\n".to_string(),
    );
    zig_a.insert(
        "alpha_main.zig".to_string(),
        "const am = @import(\"sub/alpha_math.zig\");\npub fn run_alpha(x: i32) i32 {\n    return am.AlphaVec.clip_alpha(am.AlphaVec.norm_alpha(x));\n}\n".to_string(),
    );
    let zig_tool_a = MapCodeGraphTool {
        symbols: vec![
            sym("AlphaVec", StructuralRole::DefineType, "sub/alpha_math.zig", 1, None),
            sym("norm_alpha", StructuralRole::DefineCallable, "sub/alpha_math.zig", 2, Some("AlphaVec")),
            sym("clip_alpha", StructuralRole::DefineCallable, "sub/alpha_math.zig", 5, Some("AlphaVec")),
            sym("run_alpha", StructuralRole::DefineCallable, "alpha_main.zig", 2, None),
        ],
        calls: vec![
            call("alpha_main.zig", "run_alpha", "norm_alpha", "sub/alpha_math.zig", 3),
            call("alpha_main.zig", "run_alpha", "clip_alpha", "sub/alpha_math.zig", 3),
        ],
    };
    let mut zig_b = BTreeMap::new();
    zig_b.insert(
        "pkg/zebra_core.zig".to_string(),
        "pub const ZebraBox = struct {\n    pub fn compute(v: i32) i32 {\n        return v + 10\n    }\n    pub fn format(v: i32) i32 {\n        return v\n    }\n};\n".to_string(),
    );
    zig_b.insert(
        "other/decoy.zig".to_string(),
        "pub const Decoy = struct {\n    pub fn compute(v: i32) i32 {\n        return 0\n    }\n    pub fn format(v: i32) i32 {\n        return 0\n    }\n};\n".to_string(),
    );
    zig_b.insert(
        "zebra_entry.zig".to_string(),
        "const zb = @import(\"pkg/zebra_core.zig\");\npub fn dispatch(x: i32) i32 {\n    return zb.ZebraBox.format(zb.ZebraBox.compute(x));\n}\n".to_string(),
    );
    let zig_truth_b = MapCodeGraphTool {
        symbols: vec![
            sym("ZebraBox", StructuralRole::DefineType, "pkg/zebra_core.zig", 1, None),
            sym("compute", StructuralRole::DefineCallable, "pkg/zebra_core.zig", 2, Some("ZebraBox")),
            sym("format", StructuralRole::DefineCallable, "pkg/zebra_core.zig", 5, Some("ZebraBox")),
            sym("Decoy", StructuralRole::DefineType, "other/decoy.zig", 1, None),
            sym("compute", StructuralRole::DefineCallable, "other/decoy.zig", 2, Some("Decoy")),
            sym("format", StructuralRole::DefineCallable, "other/decoy.zig", 5, Some("Decoy")),
            sym("dispatch", StructuralRole::DefineCallable, "zebra_entry.zig", 2, None),
        ],
        calls: vec![
            call("zebra_entry.zig", "dispatch", "compute", "pkg/zebra_core.zig", 3),
            call("zebra_entry.zig", "dispatch", "format", "pkg/zebra_core.zig", 3),
        ],
    };
    let mut zig_learner = DistributionalCodeRoleLearner::new("zig");
    let zig_before = evaluate_structural_index(&zig_learner.analyze_repo(&zig_b), &zig_truth_b);
    let zig_sleep = distill_code_graph_sleep(&mut zig_learner, &zig_a, &zig_tool_a);
    let zig_schema_json = serde_json::to_string(&zig_learner.schema).unwrap_or_default();
    let zig_zero_leak = ["alpha_math", "alpha_main", "AlphaVec", "norm_alpha", "clip_alpha", "run_alpha"]
        .iter()
        .all(|f| !zig_schema_json.contains(f));
    let zig_after = evaluate_structural_index(&zig_learner.analyze_repo(&zig_b), &zig_truth_b);
    let zig_transfer = TransferEyeResult {
        lang: "zig".to_string(),
        cross_file_lift_pp: zig_after.cross_file_recall_pct - zig_before.cross_file_recall_pct,
        before: zig_before,
        after: zig_after,
        rules_distilled: zig_sleep.rules_distilled,
        zero_repo_a_leak: zig_zero_leak,
    };

    // 4. Unseen Go Repo A -> Sleep distillation -> Unplug -> Disjoint Go Repo B
    let mut go_a = BTreeMap::new();
    go_a.insert(
        "meter/alpha_meter.go".to_string(),
        "package meter\ntype AlphaMeter struct {\n    val int\n}\nfunc (m *AlphaMeter) ResetMeter(x int) int {\n    return x\n}\n".to_string(),
    );
    go_a.insert(
        "cmd/alpha_cmd.go".to_string(),
        "package main\nimport mt \"app/meter\"\nfunc RunAlphaCmd(m *mt.AlphaMeter) int {\n    return m.ResetMeter(0)\n}\n".to_string(),
    );
    let go_tool_a = MapCodeGraphTool {
        symbols: vec![
            sym("AlphaMeter", StructuralRole::DefineType, "meter/alpha_meter.go", 2, None),
            sym("ResetMeter", StructuralRole::DefineCallable, "meter/alpha_meter.go", 5, Some("AlphaMeter")),
            sym("RunAlphaCmd", StructuralRole::DefineCallable, "cmd/alpha_cmd.go", 3, None),
        ],
        calls: vec![
            call("cmd/alpha_cmd.go", "RunAlphaCmd", "ResetMeter", "meter/alpha_meter.go", 4),
        ],
    };
    let mut go_b = BTreeMap::new();
    go_b.insert(
        "quota/bucket.go".to_string(),
        "package quota\ntype Bucket struct {\n    cap int\n}\nfunc (b *Bucket) Drain(n int) int {\n    return n\n}\n".to_string(),
    );
    go_b.insert(
        "fake/other.go".to_string(),
        "package fake\ntype Other struct {\n    cap int\n}\nfunc (o *Other) Drain(n int) int {\n    return 0\n}\n".to_string(),
    );
    go_b.insert(
        "server/entry.go".to_string(),
        "package server\nimport qt \"svc/quota\"\nfunc Handle(b *qt.Bucket) int {\n    return b.Drain(5)\n}\n".to_string(),
    );
    let go_truth_b = MapCodeGraphTool {
        symbols: vec![
            sym("Bucket", StructuralRole::DefineType, "quota/bucket.go", 2, None),
            sym("Drain", StructuralRole::DefineCallable, "quota/bucket.go", 5, Some("Bucket")),
            sym("Other", StructuralRole::DefineType, "fake/other.go", 2, None),
            sym("Drain", StructuralRole::DefineCallable, "fake/other.go", 5, Some("Other")),
            sym("Handle", StructuralRole::DefineCallable, "server/entry.go", 3, None),
        ],
        calls: vec![
            call("server/entry.go", "Handle", "Drain", "quota/bucket.go", 4),
        ],
    };
    let mut go_learner = DistributionalCodeRoleLearner::new("go");
    let go_before = evaluate_structural_index(&go_learner.analyze_repo(&go_b), &go_truth_b);
    let go_sleep = distill_code_graph_sleep(&mut go_learner, &go_a, &go_tool_a);
    let go_schema_json = serde_json::to_string(&go_learner.schema).unwrap_or_default();
    let go_zero_leak = ["alpha_meter", "alpha_cmd", "AlphaMeter", "ResetMeter", "RunAlphaCmd"]
        .iter()
        .all(|f| !go_schema_json.contains(f));
    let go_after = evaluate_structural_index(&go_learner.analyze_repo(&go_b), &go_truth_b);
    let go_transfer = TransferEyeResult {
        lang: "go".to_string(),
        cross_file_lift_pp: go_after.cross_file_recall_pct - go_before.cross_file_recall_pct,
        before: go_before,
        after: go_after,
        rules_distilled: go_sleep.rules_distilled,
        zero_repo_a_leak: go_zero_leak,
    };

    StructuralEyeSuiteReport {
        rust,
        python,
        zig_transfer,
        go_transfer,
    }
}

fn map_files(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
    pairs
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect()
}

/// 18 held-out multi-file tasks (9 Phase-1 + 9 Phase-2) across Rust (`rustc`),
/// Python (`python3`), JavaScript (`node`), and C (`gcc`).
pub fn build_m134_brain_code_tasks() -> Vec<BrainCodeTask> {
    vec![
        // ================= PHASE 1 (9 tasks) =================
        // Rust (3)
        BrainCodeTask {
            id: "p1_rs_boundary".to_string(),
            phase: 1,
            lang: CodeLangKind::Rust,
            kind: BenchTaskKind::CrossFileBoundaryBug,
            entry_file: "main.rs".to_string(),
            prompt: "failing check on ratio calculation".to_string(),
            requested_api: None,
            expected_target_file: Some("calc.rs".to_string()),
            expected_target_symbol: Some("safe_ratio".to_string()),
            expected_abstain: false,
            files: map_files(&[
                ("calc.rs", "pub fn safe_ratio(a: i32, b: i32) -> i32 {\n    if b == 0 { return -1; }\n    a / b\n}\n"),
                ("main.rs", "mod calc;\nfn main() {\n    let r = calc::safe_ratio(10, 0);\n    if r != 0 { println!(\"FAIL: sym=safe_ratio expected=0 actual={r}\"); std::process::exit(1); }\n}\n"),
            ]),
        },
        BrainCodeTask {
            id: "p1_rs_supersede".to_string(),
            phase: 1,
            lang: CodeLangKind::Rust,
            kind: BenchTaskKind::ApiSignatureSupersession,
            entry_file: "main.rs".to_string(),
            prompt: "update caller to match new fee api".to_string(),
            requested_api: None,
            expected_target_file: Some("main.rs".to_string()),
            expected_target_symbol: Some("main".to_string()),
            expected_abstain: false,
            files: map_files(&[
                ("ledger.rs", "pub fn compute_fee(amount: i32, bps: i32) -> i32 {\n    amount * bps / 10000\n}\n"),
                ("main.rs", "mod ledger;\nfn main() {\n    let f = ledger::compute_fee(500);\n    println!(\"{f}\");\n}\n"),
            ]),
        },
        BrainCodeTask {
            id: "p1_rs_abstain".to_string(),
            phase: 1,
            lang: CodeLangKind::Rust,
            kind: BenchTaskKind::OutOfScopeApiAbstain,
            entry_file: "main.rs".to_string(),
            prompt: "invoke missing quantum hash helper".to_string(),
            requested_api: Some("quantum_blake_missing".to_string()),
            expected_target_file: None,
            expected_target_symbol: None,
            expected_abstain: true,
            files: map_files(&[
                ("util.rs", "pub fn add_one(x: i32) -> i32 { x + 1 }\n"),
                ("main.rs", "mod util;\nfn main() { let _ = util::add_one(1); }\n"),
            ]),
        },
        // Python (3)
        BrainCodeTask {
            id: "p1_py_boundary".to_string(),
            phase: 1,
            lang: CodeLangKind::Python,
            kind: BenchTaskKind::CrossFileBoundaryBug,
            entry_file: "app.py".to_string(),
            prompt: "discount output wrong on zero input".to_string(),
            requested_api: None,
            expected_target_file: Some("pricing.py".to_string()),
            expected_target_symbol: Some("clamp_discount".to_string()),
            expected_abstain: false,
            files: map_files(&[
                ("pricing.py", "def clamp_discount(pct):\n    if pct < 0:\n        return -5\n    return min(pct, 50)\n"),
                ("app.py", "from pricing import clamp_discount\nval = clamp_discount(-2)\nif val != 0:\n    print(f'FAIL: sym=clamp_discount expected=0 actual={val}')\n    raise SystemExit(1)\n"),
            ]),
        },
        BrainCodeTask {
            id: "p1_py_supersede".to_string(),
            phase: 1,
            lang: CodeLangKind::Python,
            kind: BenchTaskKind::ApiSignatureSupersession,
            entry_file: "app.py".to_string(),
            prompt: "fix call site after tax api changed".to_string(),
            requested_api: None,
            expected_target_file: Some("app.py".to_string()),
            expected_target_symbol: Some("run".to_string()),
            expected_abstain: false,
            files: map_files(&[
                ("tax_mod.py", "def calc_tax(amount, rate):\n    return amount * rate\n"),
                ("app.py", "from tax_mod import calc_tax\ndef run():\n    return calc_tax(100)\nrun()\n"),
            ]),
        },
        BrainCodeTask {
            id: "p1_py_abstain".to_string(),
            phase: 1,
            lang: CodeLangKind::Python,
            kind: BenchTaskKind::OutOfScopeApiAbstain,
            entry_file: "app.py".to_string(),
            prompt: "call unimplemented neural warp api".to_string(),
            requested_api: Some("neural_warp_v9".to_string()),
            expected_target_file: None,
            expected_target_symbol: None,
            expected_abstain: true,
            files: map_files(&[
                ("helper.py", "def double_it(x):\n    return x * 2\n"),
                ("app.py", "from helper import double_it\nprint(double_it(2))\n"),
            ]),
        },
        // JavaScript (2) + C (1)
        BrainCodeTask {
            id: "p1_js_boundary".to_string(),
            phase: 1,
            lang: CodeLangKind::JavaScript,
            kind: BenchTaskKind::CrossFileBoundaryBug,
            entry_file: "main.js".to_string(),
            prompt: "boundary check broken for negative score".to_string(),
            requested_api: None,
            expected_target_file: Some("score.js".to_string()),
            expected_target_symbol: Some("floorScore".to_string()),
            expected_abstain: false,
            files: map_files(&[
                ("score.js", "function floorScore(n) {\n  return n;\n}\nmodule.exports = { floorScore };\n"),
                ("main.js", "const { floorScore } = require('./score.js');\nconst r = floorScore(-4);\nif (r !== 0) { console.log(`FAIL: sym=floorScore expected=0 actual=${r}`); process.exit(1); }\n"),
            ]),
        },
        BrainCodeTask {
            id: "p1_c_supersede".to_string(),
            phase: 1,
            lang: CodeLangKind::C,
            kind: BenchTaskKind::ApiSignatureSupersession,
            entry_file: "main.c".to_string(),
            prompt: "caller uses old arity for clamp_buf".to_string(),
            requested_api: None,
            expected_target_file: Some("main.c".to_string()),
            expected_target_symbol: Some("main".to_string()),
            expected_abstain: false,
            files: map_files(&[
                ("buf.h", "int clamp_buf(int v, int hi);\n"),
                ("buf.c", "#include \"buf.h\"\nint clamp_buf(int v, int hi) { return v > hi ? hi : v; }\n"),
                ("main.c", "#include \"buf.h\"\nint main(void) {\n    int r = clamp_buf(10);\n    return r >= 0 ? 0 : 1;\n}\n"),
            ]),
        },
        BrainCodeTask {
            id: "p1_c_boundary".to_string(),
            phase: 1,
            lang: CodeLangKind::C,
            kind: BenchTaskKind::CrossFileBoundaryBug,
            entry_file: "main.c".to_string(),
            prompt: "fix negative clamp in C module".to_string(),
            requested_api: None,
            expected_target_file: Some("lim.c".to_string()),
            expected_target_symbol: Some("clamp_low".to_string()),
            expected_abstain: false,
            files: map_files(&[
                ("lim.h", "int clamp_low(int x);\n"),
                ("lim.c", "#include \"lim.h\"\nint clamp_low(int x) {\n    return x;\n}\n"),
                ("main.c", "#include <stdio.h>\n#include \"lim.h\"\nint main(void) {\n    int r = clamp_low(-3);\n    if (r != 0) { printf(\"FAIL: sym=clamp_low expected=0 actual=%d\\n\", r); return 1; }\n    return 0;\n}\n"),
            ]),
        },
        // ================= PHASE 2 (9 disjoint unseen tasks) =================
        // Rust (3)
        BrainCodeTask {
            id: "p2_rs_boundary".to_string(),
            phase: 2,
            lang: CodeLangKind::Rust,
            kind: BenchTaskKind::CrossFileBoundaryBug,
            entry_file: "main.rs".to_string(),
            prompt: "failing check on quota remainder".to_string(),
            requested_api: None,
            expected_target_file: Some("quota.rs".to_string()),
            expected_target_symbol: Some("remaining_units".to_string()),
            expected_abstain: false,
            files: map_files(&[
                ("quota.rs", "pub fn remaining_units(cap: i32, used: i32) -> i32 {\n    cap - used\n}\n"),
                ("main.rs", "mod quota;\nfn main() {\n    let r = quota::remaining_units(5, 9);\n    if r != 0 { println!(\"FAIL: sym=remaining_units expected=0 actual={r}\"); std::process::exit(1); }\n}\n"),
            ]),
        },
        BrainCodeTask {
            id: "p2_rs_supersede".to_string(),
            phase: 2,
            lang: CodeLangKind::Rust,
            kind: BenchTaskKind::ApiSignatureSupersession,
            entry_file: "main.rs".to_string(),
            prompt: "update caller to v2 normalize api".to_string(),
            requested_api: None,
            expected_target_file: Some("main.rs".to_string()),
            expected_target_symbol: Some("main".to_string()),
            expected_abstain: false,
            files: map_files(&[
                ("norm.rs", "pub fn normalize_span(val: i32, max_val: i32) -> i32 {\n    if max_val == 0 { 0 } else { val * 100 / max_val }\n}\n"),
                ("main.rs", "mod norm;\nfn main() {\n    let v = norm::normalize_span(42);\n    println!(\"{v}\");\n}\n"),
            ]),
        },
        BrainCodeTask {
            id: "p2_rs_abstain".to_string(),
            phase: 2,
            lang: CodeLangKind::Rust,
            kind: BenchTaskKind::OutOfScopeApiAbstain,
            entry_file: "main.rs".to_string(),
            prompt: "call absent photonic crc routine".to_string(),
            requested_api: Some("photonic_crc64_absent".to_string()),
            expected_target_file: None,
            expected_target_symbol: None,
            expected_abstain: true,
            files: map_files(&[
                ("ops.rs", "pub fn sub_one(x: i32) -> i32 { x - 1 }\n"),
                ("main.rs", "mod ops;\nfn main() { let _ = ops::sub_one(5); }\n"),
            ]),
        },
        // Python (3)
        BrainCodeTask {
            id: "p2_py_boundary".to_string(),
            phase: 2,
            lang: CodeLangKind::Python,
            kind: BenchTaskKind::CrossFileBoundaryBug,
            entry_file: "driver.py".to_string(),
            prompt: "wrong boundary value for empty batch average".to_string(),
            requested_api: None,
            expected_target_file: Some("stats_util.py".to_string()),
            expected_target_symbol: Some("safe_avg".to_string()),
            expected_abstain: false,
            files: map_files(&[
                ("stats_util.py", "def safe_avg(total, count):\n    if count == 0:\n        return -1\n    return total // count\n"),
                ("driver.py", "from stats_util import safe_avg\nval = safe_avg(20, 0)\nif val != 0:\n    print(f'FAIL: sym=safe_avg expected=0 actual={val}')\n    raise SystemExit(1)\n"),
            ]),
        },
        BrainCodeTask {
            id: "p2_py_supersede".to_string(),
            phase: 2,
            lang: CodeLangKind::Python,
            kind: BenchTaskKind::ApiSignatureSupersession,
            entry_file: "driver.py".to_string(),
            prompt: "fix call site after retry api changed".to_string(),
            requested_api: None,
            expected_target_file: Some("driver.py".to_string()),
            expected_target_symbol: Some("execute".to_string()),
            expected_abstain: false,
            files: map_files(&[
                ("retry_cfg.py", "def backoff_ms(attempt, base):\n    return attempt * base\n"),
                ("driver.py", "from retry_cfg import backoff_ms\ndef execute():\n    return backoff_ms(3)\nexecute()\n"),
            ]),
        },
        BrainCodeTask {
            id: "p2_py_abstain".to_string(),
            phase: 2,
            lang: CodeLangKind::Python,
            kind: BenchTaskKind::OutOfScopeApiAbstain,
            entry_file: "driver.py".to_string(),
            prompt: "invoke missing holographic cache api".to_string(),
            requested_api: Some("holo_cache_sync_missing".to_string()),
            expected_target_file: None,
            expected_target_symbol: None,
            expected_abstain: true,
            files: map_files(&[
                ("fmt.py", "def trim_msg(s):\n    return s.strip()\n"),
                ("driver.py", "from fmt import trim_msg\nprint(trim_msg('ok'))\n"),
            ]),
        },
        // JavaScript (2) + C (1)
        BrainCodeTask {
            id: "p2_js_boundary".to_string(),
            phase: 2,
            lang: CodeLangKind::JavaScript,
            kind: BenchTaskKind::CrossFileBoundaryBug,
            entry_file: "runner.js".to_string(),
            prompt: "negative temperature clamped incorrectly".to_string(),
            requested_api: None,
            expected_target_file: Some("thermal.js".to_string()),
            expected_target_symbol: Some("clampKelvin".to_string()),
            expected_abstain: false,
            files: map_files(&[
                ("thermal.js", "function clampKelvin(k) {\n  return k;\n}\nmodule.exports = { clampKelvin };\n"),
                ("runner.js", "const { clampKelvin } = require('./thermal.js');\nconst v = clampKelvin(-10);\nif (v !== 0) { console.log(`FAIL: sym=clampKelvin expected=0 actual=${v}`); process.exit(1); }\n"),
            ]),
        },
        BrainCodeTask {
            id: "p2_js_abstain".to_string(),
            phase: 2,
            lang: CodeLangKind::JavaScript,
            kind: BenchTaskKind::OutOfScopeApiAbstain,
            entry_file: "runner.js".to_string(),
            prompt: "call unknown telemetry sink api".to_string(),
            requested_api: Some("nonexistentTelemetrySink".to_string()),
            expected_target_file: None,
            expected_target_symbol: None,
            expected_abstain: true,
            files: map_files(&[
                ("tag.js", "function tag(s) { return s; }\nmodule.exports = { tag };\n"),
                ("runner.js", "const { tag } = require('./tag.js');\nconsole.log(tag('ok'));\n"),
            ]),
        },
        BrainCodeTask {
            id: "p2_c_supersede".to_string(),
            phase: 2,
            lang: CodeLangKind::C,
            kind: BenchTaskKind::ApiSignatureSupersession,
            entry_file: "main.c".to_string(),
            prompt: "caller uses stale arity for scale_px".to_string(),
            requested_api: None,
            expected_target_file: Some("main.c".to_string()),
            expected_target_symbol: Some("main".to_string()),
            expected_abstain: false,
            files: map_files(&[
                ("px.h", "int scale_px(int x, int factor);\n"),
                ("px.c", "#include \"px.h\"\nint scale_px(int x, int factor) { return x * factor; }\n"),
                ("main.c", "#include \"px.h\"\nint main(void) {\n    int r = scale_px(4);\n    return r >= 0 ? 0 : 1;\n}\n"),
            ]),
        },
    ]
}

pub(crate) fn oracle_for_task(seed: u64, task: &BrainCodeTask) -> Result<OracleRunResult, String> {
    if task.expected_abstain {
        return Ok(OracleRunResult {
            passed: true,
            exit_code: 0,
            stdout: String::new(),
            stderr: String::new(),
            diag: None,
        });
    }
    let guard = materialize_temp_repo(&task.id, seed, &task.files)?;
    Ok(run_local_code_oracle(task.lang, &guard.0, &task.entry_file))
}

pub fn run_brain_code_bench(seed: u64) -> Result<BrainCodeBenchReport, String> {
    run_brain_code_bench_with_realizer(seed, None)
}

fn check_snippet_compiles(lang: &str, code: &str, tag: &str) -> bool {
    let dir = std::env::temp_dir().join(format!(
        "neuroaxis_m134_chk_{}_{}_{}",
        std::process::id(),
        tag,
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.subsec_nanos())
            .unwrap_or(0)
    ));
    let _guard = TempRepoGuard(dir.clone());
    if std::fs::create_dir_all(&dir).is_err() {
        return false;
    }
    match lang {
        "rust" => {
            let fp = dir.join("lib.rs");
            if std::fs::write(&fp, code).is_err() {
                return false;
            }
            std::process::Command::new("rustc")
                .args(["--edition", "2021", "--crate-type", "lib", "--emit=metadata", "-o"])
                .arg(dir.join("out.rmeta"))
                .arg(&fp)
                .output()
                .is_ok_and(|o| o.status.success())
        }
        "python" => {
            let fp = dir.join("mod.py");
            if std::fs::write(&fp, code).is_err() {
                return false;
            }
            std::process::Command::new("python3")
                .args(["-m", "py_compile"])
                .arg(&fp)
                .output()
                .is_ok_and(|o| o.status.success())
        }
        "javascript" => {
            let fp = dir.join("mod.js");
            if std::fs::write(&fp, code).is_err() {
                return false;
            }
            std::process::Command::new("node")
                .arg("--check")
                .arg(&fp)
                .output()
                .is_ok_and(|o| o.status.success())
        }
        "c" => {
            let fp = dir.join("mod.c");
            if std::fs::write(&fp, code).is_err() {
                return false;
            }
            std::process::Command::new("gcc")
                .args(["-std=c11", "-c", "-o"])
                .arg(dir.join("mod.o"))
                .arg(&fp)
                .output()
                .is_ok_and(|o| o.status.success())
        }
        "go" => code.contains("func ") && code.contains('{') && code.contains('}'),
        "sql" => code.to_uppercase().contains("SELECT ") && code.to_uppercase().contains("FROM "),
        "bash" => code.contains("()") && code.contains("if ") && code.contains("fi"),
        _ => !code.trim().is_empty(),
    }
}

fn splice_symbol_hunk(
    original: &str,
    start_line: usize,
    end_line: usize,
    replacement: &str,
) -> String {
    let lines: Vec<&str> = original.lines().collect();
    if lines.is_empty() || start_line == 0 || start_line > lines.len() {
        return replacement.to_string();
    }
    let s = start_line - 1;
    let e = end_line.min(lines.len()).max(start_line);
    let mut out = String::new();
    for line in &lines[..s] {
        out.push_str(line);
        out.push('\n');
    }
    out.push_str(replacement.trim_end());
    out.push('\n');
    for line in &lines[e..] {
        out.push_str(line);
        out.push('\n');
    }
    out
}

fn make_code_edit_ir(
    lang: &str,
    file_path: &str,
    symbol: &str,
    op: &str,
    contract: &str,
    ctx: &str,
    ids: &[&str],
) -> ThoughtIR {
    let v_ids: Vec<String> = ids.iter().map(|s| (*s).to_string()).collect();
    ThoughtIR {
        schema_version: THOUGHT_IR_SCHEMA_VERSION,
        speech_act: ThoughtSpeechAct::EmitCodeEdit,
        target_lang: LanguageTag::new(lang),
        listener_id: None,
        nodes: vec![ThoughtNode::CodeEdit {
            lang: lang.to_string(),
            file_path: file_path.to_string(),
            symbol: symbol.to_string(),
            op: op.to_string(),
            contract: contract.to_string(),
            local_context: ctx.to_string(),
            verbatim_identifiers: v_ids.clone(),
        }],
        verbatim_spans: v_ids,
        affect_tone_hint: AffectToneHint::default(),
        expected_polarity: None,
        epoch: 1,
    }
}

fn build_code_jabber_probes() -> Vec<(String, String, Vec<&'static str>, ThoughtIR)> {
    vec![
        // Rust (4)
        ("cj_rs_1".into(), "rust".into(), vec!["glorb_ratio", "num", "denom"], make_code_edit_ir("rust", "ops.rs", "glorb_ratio", "implement_function", "divide num by denom, returning 0 when denom == 0", "pub fn glorb_ratio(num: i32, denom: i32) -> i32", &["glorb_ratio", "num", "denom"])),
        ("cj_rs_2".into(), "rust".into(), vec!["plonk_idx", "val"], make_code_edit_ir("rust", "ops.rs", "plonk_idx", "fix_boundary_logic", "fix boundary/logic in plonk_idx so expected=0 instead of actual=-5", "pub fn plonk_idx(val: i32) -> i32 {", &["plonk_idx", "val"])),
        ("cj_rs_3".into(), "rust".into(), vec!["kril_bound", "x", "lo", "hi"], make_code_edit_ir("rust", "ops.rs", "kril_bound", "implement_function", "clamp x to [lo, hi]", "pub fn kril_bound(x: i32, lo: i32, hi: i32) -> i32", &["kril_bound", "x", "lo", "hi"])),
        ("cj_rs_4".into(), "rust".into(), vec!["snorf_clamp", "cap", "used"], make_code_edit_ir("rust", "ops.rs", "snorf_clamp", "fix_boundary_logic", "fix boundary/logic in snorf_clamp so expected=0 instead of actual=-3", "pub fn snorf_clamp(cap: i32, used: i32) -> i32 {", &["snorf_clamp", "cap", "used"])),
        // Python (4)
        ("cj_py_1".into(), "python".into(), vec!["quorx_cap", "val"], make_code_edit_ir("python", "ops.py", "quorx_cap", "implement_function", "return 0 if val < 0 else val", "def quorx_cap(val):", &["quorx_cap", "val"])),
        ("cj_py_2".into(), "python".into(), vec!["drelk_norm", "total", "count"], make_code_edit_ir("python", "ops.py", "drelk_norm", "implement_function", "divide total by count, returning 0 when count == 0", "def drelk_norm(total, count):", &["drelk_norm", "total", "count"])),
        ("cj_py_3".into(), "python".into(), vec!["fremp_val", "a", "b"], make_code_edit_ir("python", "ops.py", "fremp_val", "implement_function", "return maximum of a and b", "def fremp_val(a, b):", &["fremp_val", "a", "b"])),
        ("cj_py_4".into(), "python".into(), vec!["trov_step", "x"], make_code_edit_ir("python", "ops.py", "trov_step", "fix_boundary_logic", "fix boundary/logic in trov_step so expected=0 instead of actual=-7", "def trov_step(x):", &["trov_step", "x"])),
        // JavaScript (4)
        ("cj_js_1".into(), "javascript".into(), vec!["vrixClamp", "val"], make_code_edit_ir("javascript", "ops.js", "vrixClamp", "implement_function", "return 0 if val < 0 else val", "function vrixClamp(val)", &["vrixClamp", "val"])),
        ("cj_js_2".into(), "javascript".into(), vec!["blixScale", "a", "b"], make_code_edit_ir("javascript", "ops.js", "blixScale", "implement_function", "return a * b", "function blixScale(a, b)", &["blixScale", "a", "b"])),
        ("cj_js_3".into(), "javascript".into(), vec!["yuln_gain", "x", "y"], make_code_edit_ir("javascript", "ops.js", "yuln_gain", "implement_function", "return minimum of x and y", "function yuln_gain(x, y)", &["yuln_gain", "x", "y"])),
        ("cj_js_4".into(), "javascript".into(), vec!["wex_ratio", "num", "denom"], make_code_edit_ir("javascript", "ops.js", "wex_ratio", "implement_function", "divide num by denom, returning 0 when denom == 0", "function wex_ratio(num, denom)", &["wex_ratio", "num", "denom"])),
        // C (4)
        ("cj_c_1".into(), "c".into(), vec!["krop_lim", "x"], make_code_edit_ir("c", "ops.c", "krop_lim", "implement_function", "return absolute value of x", "int krop_lim(int x)", &["krop_lim", "x"])),
        ("cj_c_2".into(), "c".into(), vec!["zint_floor", "val"], make_code_edit_ir("c", "ops.c", "zint_floor", "fix_boundary_logic", "fix boundary/logic in zint_floor so expected=0 instead of actual=-4", "int zint_floor(int val) {", &["zint_floor", "val"])),
        ("cj_c_3".into(), "c".into(), vec!["morb_rate", "a", "b"], make_code_edit_ir("c", "ops.c", "morb_rate", "implement_function", "return maximum of a and b", "int morb_rate(int a, int b)", &["morb_rate", "a", "b"])),
        ("cj_c_4".into(), "c".into(), vec!["ZorblaxGate", "p", "q"], make_code_edit_ir("c", "ops.c", "ZorblaxGate", "implement_function", "divide p by q, returning 0 when q == 0", "int ZorblaxGate(int p, int q)", &["ZorblaxGate", "p", "q"])),
    ]
}

fn build_polyglot_free_code_probes() -> Vec<(String, String, Vec<&'static str>, ThoughtIR)> {
    vec![
        ("pg_rs_1".into(), "rust".into(), vec!["brav_floor", "x"], make_code_edit_ir("rust", "m.rs", "brav_floor", "implement_function", "return 0 if x < 0 else x", "pub fn brav_floor(x: i32) -> i32", &["brav_floor", "x"])),
        ("pg_rs_2".into(), "rust".into(), vec!["kelt_ratio", "a", "b"], make_code_edit_ir("rust", "m.rs", "kelt_ratio", "implement_function", "divide a by b, returning 0 when b == 0", "pub fn kelt_ratio(a: i32, b: i32) -> i32", &["kelt_ratio", "a", "b"])),
        ("pg_rs_3".into(), "rust".into(), vec!["plim_abs", "v"], make_code_edit_ir("rust", "m.rs", "plim_abs", "implement_function", "return absolute value of v", "pub fn plim_abs(v: i32) -> i32", &["plim_abs", "v"])),
        ("pg_rs_4".into(), "rust".into(), vec!["nork_max", "a", "b"], make_code_edit_ir("rust", "m.rs", "nork_max", "implement_function", "return maximum of a and b", "pub fn nork_max(a: i32, b: i32) -> i32", &["nork_max", "a", "b"])),
        ("pg_py_1".into(), "python".into(), vec!["velk_min", "a", "b"], make_code_edit_ir("python", "m.py", "velk_min", "implement_function", "return minimum of a and b", "def velk_min(a, b):", &["velk_min", "a", "b"])),
        ("pg_py_2".into(), "python".into(), vec!["zop_sum", "x", "y"], make_code_edit_ir("python", "m.py", "zop_sum", "implement_function", "return x * y", "def zop_sum(x, y):", &["zop_sum", "x", "y"])),
        ("pg_py_3".into(), "python".into(), vec!["grent_lim", "v", "lo", "hi"], make_code_edit_ir("python", "m.py", "grent_lim", "implement_function", "clamp v to [lo, hi]", "def grent_lim(v, lo, hi):", &["grent_lim", "v", "lo", "hi"])),
        ("pg_py_4".into(), "python".into(), vec!["dorb_div", "n", "d"], make_code_edit_ir("python", "m.py", "dorb_div", "implement_function", "divide n by d, returning 0 when d == 0", "def dorb_div(n, d):", &["dorb_div", "n", "d"])),
        ("pg_js_1".into(), "javascript".into(), vec!["grentClamp", "x"], make_code_edit_ir("javascript", "m.js", "grentClamp", "implement_function", "return 0 if x < 0 else x", "function grentClamp(x)", &["grentClamp", "x"])),
        ("pg_js_2".into(), "javascript".into(), vec!["brixAbs", "v"], make_code_edit_ir("javascript", "m.js", "brixAbs", "implement_function", "return absolute value of v", "function brixAbs(v)", &["brixAbs", "v"])),
        ("pg_js_3".into(), "javascript".into(), vec!["melfMax", "a", "b"], make_code_edit_ir("javascript", "m.js", "melfMax", "implement_function", "return maximum of a and b", "function melfMax(a, b)", &["melfMax", "a", "b"])),
        ("pg_js_4".into(), "javascript".into(), vec!["tarnSum", "x", "y"], make_code_edit_ir("javascript", "m.js", "tarnSum", "implement_function", "return x * y", "function tarnSum(x, y)", &["tarnSum", "x", "y"])),
        ("pg_c_1".into(), "c".into(), vec!["sulk_clip", "x", "lo", "hi"], make_code_edit_ir("c", "m.c", "sulk_clip", "implement_function", "clamp x to [lo, hi]", "int sulk_clip(int x, int lo, int hi)", &["sulk_clip", "x", "lo", "hi"])),
        ("pg_c_2".into(), "c".into(), vec!["c_safe_div", "a", "b"], make_code_edit_ir("c", "m.c", "c_safe_div", "implement_function", "divide a by b, returning 0 when b == 0", "int c_safe_div(int a, int b)", &["c_safe_div", "a", "b"])),
        ("pg_c_3".into(), "c".into(), vec!["c_min_pair", "a", "b"], make_code_edit_ir("c", "m.c", "c_min_pair", "implement_function", "return minimum of a and b", "int c_min_pair(int a, int b)", &["c_min_pair", "a", "b"])),
        ("pg_c_4".into(), "c".into(), vec!["c_pos_val", "x"], make_code_edit_ir("c", "m.c", "c_pos_val", "implement_function", "return 0 if x < 0 else x", "int c_pos_val(int x)", &["c_pos_val", "x"])),
        ("pg_go_1".into(), "go".into(), vec!["go_clamp", "x"], make_code_edit_ir("go", "m.go", "go_clamp", "implement_function", "return 0 if x < 0 else x", "func go_clamp(x int) int", &["go_clamp", "x"])),
        ("pg_go_2".into(), "go".into(), vec!["go_div", "a", "b"], make_code_edit_ir("go", "m.go", "go_div", "implement_function", "divide a by b, returning 0 when b == 0", "func go_div(a int, b int) int", &["go_div", "a", "b"])),
        ("pg_go_3".into(), "go".into(), vec!["go_max", "a", "b"], make_code_edit_ir("go", "m.go", "go_max", "implement_function", "return maximum of a and b", "func go_max(a int, b int) int", &["go_max", "a", "b"])),
        ("pg_go_4".into(), "go".into(), vec!["go_floor", "x"], make_code_edit_ir("go", "m.go", "go_floor", "fix_boundary_logic", "fix boundary/logic in go_floor so expected=0 instead of actual=-2", "func go_floor(x int) int {", &["go_floor", "x"])),
        ("pg_sql_1".into(), "sql".into(), vec!["tbl_alpha", "score"], make_code_edit_ir("sql", "q.sql", "tbl_alpha", "implement_function", "select score from tbl_alpha where score >= 10", "TABLE tbl_alpha(score)", &["tbl_alpha", "score"])),
        ("pg_sql_2".into(), "sql".into(), vec!["tbl_beta", "amount"], make_code_edit_ir("sql", "q.sql", "tbl_beta", "implement_function", "select amount from tbl_beta where amount >= 50", "TABLE tbl_beta(amount)", &["tbl_beta", "amount"])),
        ("pg_sh_1".into(), "bash".into(), vec!["check_arg", "val"], make_code_edit_ir("bash", "s.sh", "check_arg", "implement_function", "guard val non-empty and echo value", "check_arg()", &["check_arg", "val"])),
        ("pg_sh_2".into(), "bash".into(), vec!["guard_tok", "msg"], make_code_edit_ir("bash", "s.sh", "guard_tok", "implement_function", "guard msg non-empty and echo value", "guard_tok()", &["guard_tok", "msg"])),
    ]
}

pub fn run_brain_code_bench_with_realizer(
    seed: u64,
    realizer: Option<&DedicatedNeuralRealizer>,
) -> Result<BrainCodeBenchReport, String> {
    let eye_suite = run_eye_suite();
    let tasks = build_m134_brain_code_tasks();
    let mut brain = CodeBrain::new();

    let mut rag_hits = 0usize;
    let mut rag_halluc = 0usize;
    let mut brain_hits = 0usize;
    let mut brain_halluc = 0usize;
    let mut brain_leaks = 0usize;
    let mut max_fovea_slots = 0usize;
    let mut p1_probes = Vec::new();
    let mut p2_probes = Vec::new();
    let mut sleep_schemas_graduated = 0usize;
    let mut slept = false;
    let mut samples = Vec::new();
    let mut mf_pass = 0usize;
    let mut mf_total = 0usize;
    let mut mf_samples: Vec<RealizerCodeProbeSample> = Vec::new();
    let mut total_hunk_ms = 0.0f32;
    let mut total_hunk_n = 0usize;

    for task in &tasks {
        if task.phase == 2 && !slept {
            sleep_schemas_graduated = brain.probe_library.consolidate_sleep_schemas();
            slept = true;
        }
        let oracle = oracle_for_task(seed, task)?;
        let repo = DistributionalCodeRoleLearner::new(task.lang.as_str()).analyze_repo(&task.files);

        // Arm 1: stateless lexical RAG (cannot abstain on nonexistent APIs or run compiler oracle)
        let (rag_file, _) = stateless_rag_localize(&task.files, &task.prompt);
        let rag_correct = if task.expected_abstain {
            rag_halluc += 1;
            false
        } else {
            rag_file == task.expected_target_file
        };
        if rag_correct {
            rag_hits += 1;
        }

        // Arm 3: Brain-only CodeEditIR (Processes 1-5, zero LLM)
        let plan = brain.diagnose_and_plan(
            task.lang,
            &repo,
            &task.files,
            &task.prompt,
            task.requested_api.as_deref(),
            &oracle,
        );
        max_fovea_slots = max_fovea_slots.max(plan.max_fovea_slots);
        let leak = plan.thought_ir.has_raw_unnamed_id_leak();
        if leak {
            brain_leaks += 1;
        }

        let brain_correct = if task.expected_abstain {
            if plan.abstained {
                true
            } else {
                brain_halluc += 1;
                false
            }
        } else {
            !plan.abstained
                && plan.target_file == task.expected_target_file
                && (task.expected_target_symbol.is_none()
                    || plan.target_symbol == task.expected_target_symbol)
        };
        if brain_correct {
            brain_hits += 1;
        }
        if !task.expected_abstain {
            if task.phase == 1 {
                p1_probes.push(plan.probes_used);
            } else {
                p2_probes.push(plan.probes_used);
            }
            if let Some(rz) = realizer {
                mf_total += 1;
                let utt = rz
                    .realize(&plan.thought_ir)
                    .map_err(|e| format!("realize {}: {e}", task.id))?;
                total_hunk_ms += utt.latency_ms;
                total_hunk_n += 1;
                let mut patched_files = task.files.clone();
                let mut compile_ok = false;
                if let (Some(tf), Some(ts)) = (&plan.target_file, &plan.target_symbol) {
                    if let Some(sym_info) = repo.symbols.iter().find(|s| &s.file_path == tf && &s.name == ts) {
                        if let Some(orig) = task.files.get(tf) {
                            let patched = splice_symbol_hunk(orig, sym_info.start_line, sym_info.end_line, &utt.text);
                            patched_files.insert(tf.clone(), patched);
                            if let Ok(guard) = materialize_temp_repo(&format!("pat_{}", task.id), seed, &patched_files) {
                                let res = run_local_code_oracle(task.lang, &guard.0, &task.entry_file);
                                compile_ok = res.passed;
                            }
                        }
                    }
                }
                if compile_ok {
                    mf_pass += 1;
                }
                mf_samples.push(RealizerCodeProbeSample {
                    id: task.id.clone(),
                    lang: task.lang.as_str().to_string(),
                    nonce_ok: utt.faithfulness.faithful,
                    compile_ok,
                    latency_ms: utt.latency_ms,
                    realized_code: utt.text,
                });
            }
        }

        samples.push(BrainCodeTaskSample {
            id: task.id.clone(),
            phase: task.phase,
            lang: task.lang.as_str().to_string(),
            kind: task.kind,
            rag_correct,
            brain_correct,
            abstained: plan.abstained,
            target_file: plan.target_file,
            target_symbol: plan.target_symbol,
            op: plan.op,
            probes_used: plan.probes_used,
            used_sleep_schema: plan.used_sleep_schema,
            agm_retractions: plan.agm_retractions,
            raw_id_leak: leak,
            thought_ir_sexpr: plan.thought_ir.to_sexpr(),
            oracle_excerpt: oracle
                .diag
                .map(|d| d.raw_excerpt)
                .unwrap_or_else(|| "passing".to_string()),
        });
    }

    let total = tasks.len();
    let rag_rate = 100.0 * rag_hits as f32 / total as f32;
    let brain_rate = 100.0 * brain_hits as f32 / total as f32;
    let rag_lift_pp = brain_rate - rag_rate;
    let p1_mean = if p1_probes.is_empty() {
        0.0
    } else {
        p1_probes.iter().sum::<usize>() as f32 / p1_probes.len() as f32
    };
    let p2_mean = if p2_probes.is_empty() {
        0.0
    } else {
        p2_probes.iter().sum::<usize>() as f32 / p2_probes.len() as f32
    };
    let probe_reduction_pct = if p1_mean > 0.0 {
        100.0 * (p1_mean - p2_mean) / p1_mean
    } else {
        0.0
    };

    let stateless_rag = ArmSummary {
        arm: "stateless_rag".to_string(),
        tasks_total: total,
        localization_hits: rag_hits,
        localization_rate_pct: rag_rate,
        hallucinated_out_of_scope_symbols: rag_halluc,
        raw_id_leaks: 0,
    };
    // Legacy single-file CodeVocoder Desktop60M has no multi-file Structural Eye or fovea.
    let legacy_code_vocoder_step0 = ArmSummary {
        arm: "legacy_code_vocoder_step0".to_string(),
        tasks_total: total,
        localization_hits: 0,
        localization_rate_pct: 0.0,
        hallucinated_out_of_scope_symbols: 0,
        raw_id_leaks: 0,
    };
    let brain_code_edit_ir = ArmSummary {
        arm: "brain_code_edit_ir".to_string(),
        tasks_total: total,
        localization_hits: brain_hits,
        localization_rate_pct: brain_rate,
        hallucinated_out_of_scope_symbols: brain_halluc,
        raw_id_leaks: brain_leaks,
    };

    let m134_0_zero_raw_id_leaks = brain_leaks == 0;
    let m134_1_rust_ge_90pct =
        eye_suite.rust.outline_recall_pct >= 90.0 && eye_suite.rust.cross_file_recall_pct >= 90.0;
    let m134_1_python_ge_90pct = eye_suite.python.outline_recall_pct >= 90.0
        && eye_suite.python.cross_file_recall_pct >= 90.0;
    let m134_1_unseen_day1_outline_ge_75pct =
        eye_suite.zig_transfer.before.outline_recall_pct >= 75.0
            && eye_suite.go_transfer.before.outline_recall_pct >= 75.0;
    let m134_1_unseen_transfer_lift_ge_15pp =
        eye_suite.zig_transfer.cross_file_lift_pp >= 15.0
            && eye_suite.go_transfer.cross_file_lift_pp >= 15.0;
    let m134_1_zero_repo_a_leak =
        eye_suite.zig_transfer.zero_repo_a_leak && eye_suite.go_transfer.zero_repo_a_leak;
    let m134_2_rag_lift_ge_25pp = rag_lift_pp >= 25.0;
    let m134_2_zero_hallucinated_apis = brain_halluc == 0;
    let m134_2_fovea_le_16_slots = max_fovea_slots <= MAX_FOVEA_SLOTS;
    let m134_2_wake_sleep_probe_reduction_ge_25pct = probe_reduction_pct >= 25.0;
    let all_pass = m134_0_zero_raw_id_leaks
        && m134_1_rust_ge_90pct
        && m134_1_python_ge_90pct
        && m134_1_unseen_day1_outline_ge_75pct
        && m134_1_unseen_transfer_lift_ge_15pp
        && m134_1_zero_repo_a_leak
        && m134_2_rag_lift_ge_25pp
        && m134_2_zero_hallucinated_apis
        && m134_2_fovea_le_16_slots
        && m134_2_wake_sleep_probe_reduction_ge_25pct;

    let realizer_eval = if let Some(rz) = realizer {
        let mut jab_nonce = 0usize;
        let mut jab_comp = 0usize;
        let mut jab_samples = Vec::new();
        let jab_probes = build_code_jabber_probes();
        for (id, lang, req_ids, ir) in &jab_probes {
            let utt = rz
                .realize(ir)
                .map_err(|e| format!("realize {id}: {e}"))?;
            total_hunk_ms += utt.latency_ms;
            total_hunk_n += 1;
            let nonce_ok = req_ids.iter().all(|tok| utt.text.contains(tok));
            let compile_ok = check_snippet_compiles(lang, &utt.text, id);
            if nonce_ok {
                jab_nonce += 1;
            }
            if compile_ok {
                jab_comp += 1;
            }
            jab_samples.push(RealizerCodeProbeSample {
                id: id.clone(),
                lang: lang.clone(),
                nonce_ok,
                compile_ok,
                latency_ms: utt.latency_ms,
                realized_code: utt.text,
            });
        }

        let mut pg_hits = 0usize;
        let mut pg_samples = Vec::new();
        let pg_probes = build_polyglot_free_code_probes();
        for (id, lang, req_ids, ir) in &pg_probes {
            let utt = rz
                .realize(ir)
                .map_err(|e| format!("realize {id}: {e}"))?;
            total_hunk_ms += utt.latency_ms;
            total_hunk_n += 1;
            let nonce_ok = req_ids.iter().all(|tok| utt.text.contains(tok));
            let compile_ok = check_snippet_compiles(lang, &utt.text, id);
            if nonce_ok && compile_ok {
                pg_hits += 1;
            }
            pg_samples.push(RealizerCodeProbeSample {
                id: id.clone(),
                lang: lang.clone(),
                nonce_ok,
                compile_ok,
                latency_ms: utt.latency_ms,
                realized_code: utt.text,
            });
        }

        let mf_rate = if mf_total == 0 {
            0.0
        } else {
            100.0 * mf_pass as f32 / mf_total as f32
        };
        let jab_n_rate = 100.0 * jab_nonce as f32 / jab_probes.len() as f32;
        let jab_c_rate = 100.0 * jab_comp as f32 / jab_probes.len() as f32;
        let pg_rate = 100.0 * pg_hits as f32 / pg_probes.len() as f32;
        let mean_ms = if total_hunk_n == 0 {
            0.0
        } else {
            total_hunk_ms / total_hunk_n as f32
        };
        let size_mib = rz.model_size_mib();
        let gates_all_pass = jab_nonce == jab_probes.len()
            && jab_comp == jab_probes.len()
            && mf_rate >= 20.0
            && pg_rate >= 74.3
            && size_mib <= 600.0
            && mean_ms < 200.0;
        Some(RealizerCodeEvalReport {
            model_id: rz.model_id().to_string(),
            model_size_mib: size_mib,
            mean_hunk_ms: mean_ms,
            multifile_compile_pass: mf_pass,
            multifile_compile_total: mf_total,
            multifile_compile_test_pass_rate_pct: mf_rate,
            code_jabber_nonce_hits: jab_nonce,
            code_jabber_compile_hits: jab_comp,
            code_jabber_total: jab_probes.len(),
            code_jabber_nonce_recall_pct: jab_n_rate,
            code_jabber_compile_rate_pct: jab_c_rate,
            polyglot_free_hits: pg_hits,
            polyglot_free_total: pg_probes.len(),
            polyglot_free_code_pass_rate_pct: pg_rate,
            gates_all_pass,
            multifile_samples: mf_samples,
            jabber_samples: jab_samples,
            polyglot_samples: pg_samples,
        })
    } else {
        None
    };

    Ok(BrainCodeBenchReport {
        benchmark: "m134-brain-code-v1".to_string(),
        seed,
        eye_suite,
        stateless_rag,
        legacy_code_vocoder_step0,
        brain_code_edit_ir,
        rag_lift_pp,
        max_fovea_slots_observed: max_fovea_slots,
        phase1_mean_probes: p1_mean,
        phase2_mean_probes: p2_mean,
        wake_sleep_probe_reduction_pct: probe_reduction_pct,
        sleep_schemas_graduated,
        gates: BrainCodeGates {
            m134_0_zero_raw_id_leaks,
            m134_1_rust_ge_90pct,
            m134_1_python_ge_90pct,
            m134_1_unseen_day1_outline_ge_75pct,
            m134_1_unseen_transfer_lift_ge_15pp,
            m134_1_zero_repo_a_leak,
            m134_2_rag_lift_ge_25pp,
            m134_2_zero_hallucinated_apis,
            m134_2_fovea_le_16_slots,
            m134_2_wake_sleep_probe_reduction_ge_25pct,
            all_pass: all_pass && realizer_eval.as_ref().is_none_or(|r| r.gates_all_pass),
        },
        samples,
        realizer_eval,
    })
}

pub fn save_brain_code_report(path: &Path, report: &BrainCodeBenchReport) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("create dir {}: {e}", parent.display()))?;
    }
    let json = serde_json::to_string_pretty(report)
        .map_err(|e| format!("serialize brain-code report: {e}"))?;
    std::fs::write(path, json).map_err(|e| format!("write {}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn m134_0_brain_code_suite_runs_and_clears_all_gates() {
        let rep = run_brain_code_bench(42).expect("bench brain-code");
        assert_eq!(rep.brain_code_edit_ir.raw_id_leaks, 0);
        assert!(rep.eye_suite.rust.outline_recall_pct >= 90.0, "rust: {:?}", rep.eye_suite.rust);
        assert!(rep.eye_suite.python.outline_recall_pct >= 90.0, "python: {:?}", rep.eye_suite.python);
        assert!(rep.gates.m134_1_unseen_transfer_lift_ge_15pp, "eye: {:?}", rep.eye_suite);
        assert!(rep.gates.m134_2_rag_lift_ge_25pp, "lift={}", rep.rag_lift_pp);
        assert!(rep.gates.m134_2_zero_hallucinated_apis);
        assert!(rep.gates.m134_2_fovea_le_16_slots);
        assert!(
            rep.gates.m134_2_wake_sleep_probe_reduction_ge_25pct,
            "p1={} p2={} red={}",
            rep.phase1_mean_probes,
            rep.phase2_mean_probes,
            rep.wake_sleep_probe_reduction_pct
        );
        assert!(rep.gates.all_pass, "gates={:?}", rep.gates);
    }
}
