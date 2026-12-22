//! Milestone 85 (`CODE-2`): Polyglot `CodeVocoder` Data, Eval-Dedup Index,
//! Rosetta Code (GFDL-1.2) loader, and 210-task Held-Out Multilingual Eval Suite
//! (`30` tasks/language × `7` languages: `rust`, `python`, `go`, `typescript`,
//! `javascript`, `html`, `css`).

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::Path;

use neuroaxis_grounding::{
    ByteBpeTokenizer, VOCODER_INTENT_CODE, VOCODER_LANG_CODE, build_vocoder_cond_vec,
};
use serde::{Deserialize, Serialize};

use crate::code_vocoder_train::{RawCodeDoc, splitmix64_next};

/// Canonical M85 language order (matches `config/code_langs.json`).
pub const M85_LANGUAGES: &[&str] = &[
    "rust",
    "python",
    "go",
    "typescript",
    "javascript",
    "html",
    "css",
];

/// Canonical HumanEval / MultiPL-E task/function names excluded from all M85 training data.
const HUMANEVAL_MULTIPLE_BLOCKLIST: &[&str] = &[
    "has_close_elements",
    "separate_paren_groups",
    "truncate_number",
    "below_zero",
    "mean_absolute_deviation",
    "intersperse",
    "parse_nested_parens",
    "filter_by_substring",
    "sum_product",
    "rolling_max",
    "make_palindrome",
    "string_xor",
    "longest",
    "greatest_common_divisor",
    "all_prefixes",
    "string_sequence",
    "count_distinct_characters",
    "parse_music",
    "how_many_times",
    "sort_numbers",
    "find_closest_elements",
    "rescale_to_unit",
    "filter_integers",
    "strlen",
    "largest_divisor",
    "factorize",
    "remove_duplicates",
    "flip_case",
    "concatenate",
    "filter_by_prefix",
    "get_positive",
    "is_prime",
    "find_zero",
    "sort_third",
    "unique",
    "max_element",
    "fizz_buzz",
    "sort_even",
    "prime_fib",
    "triples_sum_to_zero",
    "car_race_collision",
    "incr_list",
    "pairs_sum_to_zero",
    "change_base",
    "triangle_area",
    "fib4",
    "median",
    "is_palindrome",
    "modp",
    "same_chars",
    "fib",
    "monotonic",
    "common",
    "largest_prime_factor",
    "sum_to_n",
    "correct_bracketing",
    "derivative",
    "vowels_count",
    "circular_shift",
    "digit_sum",
    "fruit_distribution",
    "pluck",
    "search",
    "strange_sort_list",
    "smallest_change",
    "total_match",
    "is_multiply_prime",
    "iscube",
    "hex_key",
    "decimal_to_binary",
    "is_happy",
    "numerical_letter_grade",
    "prime_length",
    "starts_one_ends",
    "solve",
    "add",
    "anti_shuffle",
    "sort_array",
    "encrypt",
    "next_smallest",
    "is_bored",
    "any_int",
    "encode",
    "skjkasdkd",
    "check_dict_case",
    "count_up_to",
    "multiply",
    "count_upper",
    "closest_integer",
    "make_a_pile",
    "words_string",
    "choose_num",
    "rounded_avg",
    "unique_digits",
    "by_length",
    "f",
    "even_odd_palindrome",
    "count_nums",
    "move_one_ball",
    "exchange",
    "histogram",
    "reverse_delete",
    "odd_count",
    "min_sub_array_sum",
    "max_fill",
    "select_words",
    "get_closest_vowel",
    "match_parens",
    "maximum",
    "solution",
    "add_elements",
    "get_odd_collatz",
    "valid_date",
    "split_words",
    "is_sorted",
    "intersection",
    "prod_signs",
    "min_path",
    "tri",
    "digits",
    "is_nested",
    "sum_squares",
    "check_if_last_char_is_a_letter",
    "can_arrange",
    "largest_smallest_integers",
    "compare_one",
    "is_equal_to_sum_even",
    "special_factorial",
    "fix_spaces",
    "file_name_check",
    "words_in_sentence",
    "simplify",
    "order_by_points",
    "special_filter",
    "get_max_triples",
    "bf",
    "sorted_list_sum",
    "x_or_y",
    "double_the_difference",
    "compare",
    "strongest_extension",
    "cycpattern_check",
    "even_odd_count",
    "int_to_mini_roman",
    "right_angle_triangle",
    "find_max",
    "eat",
    "do_algebra",
    "string_to_md5",
    "generate_integers",
];

fn normalize_name(name: &str) -> String {
    name.trim()
        .to_ascii_lowercase()
        .replace(['-', ' ', '.'], "_")
}

fn fnv1a_64_normalized(text: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for ch in text.chars() {
        if ch.is_whitespace() {
            continue;
        }
        for b in ch.to_ascii_lowercase().to_string().as_bytes() {
            hash ^= *b as u64;
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
    }
    hash
}

/// Returns `true` if `name` matches a canonical HumanEval / MultiPL-E task/function name.
pub fn is_humaneval_or_multiple_name(name: &str) -> bool {
    let norm = normalize_name(name);
    HUMANEVAL_MULTIPLE_BLOCKLIST.contains(&norm.as_str())
}

/// Computes normalized whitespace-token 13-gram FNV-1a hashes for strict eval dedup (`M115`).
fn collect_13gram_hashes(text: &str, out: &mut HashSet<u64>) {
    let toks: Vec<String> = text
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|s| !s.is_empty())
        .map(|s| s.to_ascii_lowercase())
        .collect();
    if toks.len() < 13 {
        return;
    }
    for win in toks.windows(13) {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for (i, t) in win.iter().enumerate() {
            if i > 0 {
                h ^= 0x20;
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
            for b in t.bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        }
        out.insert(h);
    }
}

/// Leakage-prevention index blocking held-out M85/M115 eval tasks and HumanEval/MultiPL-E names.
#[derive(Debug, Clone, Default)]
pub struct EvalDedupIndex {
    blocked_names: HashSet<String>,
    blocked_body_hashes: HashSet<u64>,
    blocked_13grams: HashSet<u64>,
}

impl EvalDedupIndex {
    /// Builds a dedup index from the canonical 210-task M85 held-out eval suite.
    pub fn from_m85_eval() -> Self {
        let mut idx = Self::default();
        for task in build_m85_heldout_eval_tasks() {
            idx.blocked_names.insert(normalize_name(&task.name));
            idx.blocked_body_hashes
                .insert(fnv1a_64_normalized(&task.ref_body));
            collect_13gram_hashes(&task.ref_body, &mut idx.blocked_13grams);
        }
        idx
    }

    /// Builds a combined dedup index covering HumanEval/MultiPL-E, all 210 M85 tasks,
    /// and all 35 M115 from-scratch multi-block held-out tasks.
    pub fn from_m85_and_m115_eval() -> Self {
        let mut idx = Self::from_m85_eval();
        for task in build_m115_heldout_eval_tasks() {
            idx.blocked_names.insert(normalize_name(&task.name));
            idx.blocked_body_hashes
                .insert(fnv1a_64_normalized(&task.ref_code));
            collect_13gram_hashes(&task.ref_code, &mut idx.blocked_13grams);
        }
        idx
    }

    pub fn is_leaked(&self, name: &str, body: &str) -> bool {
        if is_humaneval_or_multiple_name(name) {
            return true;
        }
        let norm = normalize_name(name);
        if self.blocked_names.contains(&norm) {
            return true;
        }
        if self.blocked_body_hashes.contains(&fnv1a_64_normalized(body)) {
            return true;
        }
        if !self.blocked_13grams.is_empty() {
            let mut tmp = HashSet::new();
            collect_13gram_hashes(body, &mut tmp);
            if tmp.iter().any(|h| self.blocked_13grams.contains(h)) {
                return true;
            }
        }
        false
    }

    pub fn eval_task_count(&self) -> usize {
        self.blocked_names.len()
    }

    /// Exports all blocked names & normalized reference texts as JSON for offline shell scripts.
    pub fn dump_eval_dedup_json() -> serde_json::Value {
        let mut names: Vec<String> = HUMANEVAL_MULTIPLE_BLOCKLIST
            .iter()
            .map(|s| normalize_name(s))
            .collect();
        let mut texts: Vec<String> = Vec::new();
        for t in build_m85_heldout_eval_tasks() {
            names.push(normalize_name(&t.name));
            texts.push(t.ref_body);
        }
        for t in build_m115_heldout_eval_tasks() {
            names.push(normalize_name(&t.name));
            texts.push(t.ref_code);
        }
        names.sort();
        names.dedup();
        serde_json::json!({
            "blocked_names": names,
            "blocked_texts": texts,
        })
    }
}

/// A single strictly held-out from-scratch multi-block evaluation task (`M115`, `CODE-4`).
/// Unlike `PolyglotEvalTask`, there is ZERO pre-written AST-hole template.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FreeCodeEvalTask {
    pub name: String,
    pub lang_id: String,
    pub goal: String,
    pub symbol_table: Vec<String>,
    pub test_harness: String,
    /// Reference multi-line / multi-function solution used ONLY for self-test & eval dedup.
    pub ref_code: String,
    /// Optional structural/semantic substrings required for parse-only (`go`/`html`/`css`) checks.
    pub required_substrings: Vec<String>,
}

/// A single strictly held-out multilingual evaluation task (`M85`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolyglotEvalTask {
    pub name: String,
    pub lang_id: String,
    pub goal: String,
    pub template_src: String,
    pub symbol_table: Vec<String>,
    pub test_harness: String,
    /// Reference body used only for eval-dedup hashing and self-test verification.
    pub ref_body: String,
    /// Optional substring tokens that must appear in parse-only (`html`/`css`) outputs.
    pub required_substrings: Vec<String>,
}

/// Statistics returned by [`load_rosetta_code_docs`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RosettaLoadStats {
    pub loaded: usize,
    pub dropped_dedup: usize,
    pub dropped_len: usize,
    pub per_lang: BTreeMap<String, usize>,
}

#[derive(Debug, Deserialize)]
struct RosettaRecord {
    task: String,
    lang: String,
    code: String,
    #[serde(default)]
    source: String,
    #[serde(default)]
    license: String,
}

/// Loads Rosetta Code (GFDL-1.2) snippets from JSONL, filtering to `<= 32` BPE tokens
/// and dropping any item matching `dedup` or `is_humaneval_or_multiple_name`.
pub fn load_rosetta_code_docs(
    path: &Path,
    bpe: Option<&ByteBpeTokenizer>,
    dedup: &EvalDedupIndex,
) -> (Vec<RawCodeDoc>, RosettaLoadStats) {
    let mut docs = Vec::new();
    let mut stats = RosettaLoadStats::default();
    let Ok(content) = fs::read_to_string(path) else {
        return (docs, stats);
    };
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
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(rec) = serde_json::from_str::<RosettaRecord>(trimmed) else {
            continue;
        };
        let lang_id = rec.lang.trim().to_ascii_lowercase();
        if !M85_LANGUAGES.contains(&lang_id.as_str()) {
            continue;
        }
        let code = rec.code.trim().to_string();
        if code.is_empty() {
            continue;
        }
        if dedup.is_leaked(&rec.task, &code) {
            stats.dropped_dedup += 1;
            continue;
        }
        let too_long = match bpe {
            Some(tok) => tok.encode(&code).len() > 32,
            None => code.len() > 200,
        };
        if too_long {
            stats.dropped_len += 1;
            continue;
        }
        let src_tag = if rec.source.is_empty() {
            "rosetta_code"
        } else {
            rec.source.as_str()
        };
        let lic_tag = if rec.license.is_empty() {
            "GFDL-1.2"
        } else {
            rec.license.as_str()
        };
        docs.push(RawCodeDoc {
            lang_id: lang_id.clone(),
            goal: format!("Task ({src_tag}, {lic_tag}): {}", rec.task),
            code,
            body_parts: None,
            symbols: Vec::new(),
            cond,
        });
        *stats.per_lang.entry(lang_id).or_insert(0) += 1;
        stats.loaded += 1;
    }
    (docs, stats)
}

/// Builds the strictly held-out 210-task M85 multilingual eval suite (`30` tasks/language × `7` langs).
/// Uses domain identifiers completely disjoint from `build_polyglot_procedural_docs` and
/// `build_procedural_code_docs`.
pub fn build_m85_heldout_eval_tasks() -> Vec<PolyglotEvalTask> {
    let mut tasks = Vec::with_capacity(210);

    // 10 semantic families × 3 domain variants = 30 tasks per imperative language.
    struct Family {
        slug: &'static str,
        goal_fmt: &'static str,
        rs_body: &'static str,
        py_body: &'static str,
        go_body: &'static str,
        ts_body: &'static str,
        js_body: &'static str,
        // 3 deterministic test inputs (a, b) and expected int/bool output
        t_a: i32,
        t_b: i32,
        is_bool: bool,
        expected_int: i32,
        expected_bool: bool,
    }

    let families: &[Family] = &[
        Family {
            slug: "sum",
            goal_fmt: "Return the sum of {a} and {b}.",
            rs_body: "{a} + {b}",
            py_body: "return {a} + {b}",
            go_body: "return {a} + {b}",
            ts_body: "return {a} + {b};",
            js_body: "return {a} + {b};",
            t_a: 7,
            t_b: 12,
            is_bool: false,
            expected_int: 19,
            expected_bool: false,
        },
        Family {
            slug: "diff",
            goal_fmt: "Return the difference {a} minus {b}.",
            rs_body: "{a} - {b}",
            py_body: "return {a} - {b}",
            go_body: "return {a} - {b}",
            ts_body: "return {a} - {b};",
            js_body: "return {a} - {b};",
            t_a: 20,
            t_b: 8,
            is_bool: false,
            expected_int: 12,
            expected_bool: false,
        },
        Family {
            slug: "prod",
            goal_fmt: "Return the product of {a} and {b}.",
            rs_body: "{a} * {b}",
            py_body: "return {a} * {b}",
            go_body: "return {a} * {b}",
            ts_body: "return {a} * {b};",
            js_body: "return {a} * {b};",
            t_a: 6,
            t_b: 7,
            is_bool: false,
            expected_int: 42,
            expected_bool: false,
        },
        Family {
            slug: "max2",
            goal_fmt: "Return the maximum of {a} and {b}.",
            rs_body: "if {a} > {b} { {a} } else { {b} }",
            py_body: "return {a} if {a} > {b} else {b}",
            go_body: "return max({a}, {b})",
            ts_body: "return {a} > {b} ? {a} : {b};",
            js_body: "return {a} > {b} ? {a} : {b};",
            t_a: 9,
            t_b: 15,
            is_bool: false,
            expected_int: 15,
            expected_bool: false,
        },
        Family {
            slug: "min2",
            goal_fmt: "Return the minimum of {a} and {b}.",
            rs_body: "if {a} < {b} { {a} } else { {b} }",
            py_body: "return {a} if {a} < {b} else {b}",
            go_body: "return min({a}, {b})",
            ts_body: "return {a} < {b} ? {a} : {b};",
            js_body: "return {a} < {b} ? {a} : {b};",
            t_a: 9,
            t_b: 15,
            is_bool: false,
            expected_int: 9,
            expected_bool: false,
        },
        Family {
            slug: "gt",
            goal_fmt: "Return true if {a} is greater than {b}.",
            rs_body: "{a} > {b}",
            py_body: "return {a} > {b}",
            go_body: "return {a} > {b}",
            ts_body: "return {a} > {b};",
            js_body: "return {a} > {b};",
            t_a: 14,
            t_b: 5,
            is_bool: true,
            expected_int: 0,
            expected_bool: true,
        },
        Family {
            slug: "lt",
            goal_fmt: "Return true if {a} is less than {b}.",
            rs_body: "{a} < {b}",
            py_body: "return {a} < {b}",
            go_body: "return {a} < {b}",
            ts_body: "return {a} < {b};",
            js_body: "return {a} < {b};",
            t_a: 3,
            t_b: 11,
            is_bool: true,
            expected_int: 0,
            expected_bool: true,
        },
        Family {
            slug: "eq",
            goal_fmt: "Return true if {a} equals {b}.",
            rs_body: "{a} == {b}",
            py_body: "return {a} == {b}",
            go_body: "return {a} == {b}",
            ts_body: "return {a} === {b};",
            js_body: "return {a} === {b};",
            t_a: 8,
            t_b: 8,
            is_bool: true,
            expected_int: 0,
            expected_bool: true,
        },
        Family {
            slug: "double_plus",
            goal_fmt: "Return twice {a} plus {b}.",
            rs_body: "{a} * 2 + {b}",
            py_body: "return {a} * 2 + {b}",
            go_body: "return {a} * 2 + {b}",
            ts_body: "return {a} * 2 + {b};",
            js_body: "return {a} * 2 + {b};",
            t_a: 5,
            t_b: 4,
            is_bool: false,
            expected_int: 14,
            expected_bool: false,
        },
        Family {
            slug: "plus_double_b",
            goal_fmt: "Return {a} plus twice {b}.",
            rs_body: "{a} + {b} * 2",
            py_body: "return {a} + {b} * 2",
            go_body: "return {a} + {b} * 2",
            ts_body: "return {a} + {b} * 2;",
            js_body: "return {a} + {b} * 2;",
            t_a: 4,
            t_b: 13,
            is_bool: false,
            expected_int: 30,
            expected_bool: false,
        },
    ];

    let domains: &[(&str, &str, &str)] = &[
        ("beacon", "flux_a", "flux_b"),
        ("prism", "node_p", "node_q"),
        ("orbit", "volt_m", "volt_n"),
    ];

    for fam in families {
        for (dom, va, vb) in domains {
            let fn_name = format!("{dom}_{}", fam.slug);
            let goal = fam.goal_fmt.replace("{a}", va).replace("{b}", vb);

            // Rust
            {
                let ret_ty = if fam.is_bool { "bool" } else { "i32" };
                let exp = if fam.is_bool {
                    fam.expected_bool.to_string()
                } else {
                    fam.expected_int.to_string()
                };
                tasks.push(PolyglotEvalTask {
                    name: format!("m85_rs_{fn_name}"),
                    lang_id: "rust".to_string(),
                    goal: goal.clone(),
                    template_src: format!(
                        "pub fn {fn_name}({va}: i32, {vb}: i32) -> {ret_ty} {{\n    /*HOLE:expr_body:16*/\n}}"
                    ),
                    symbol_table: vec![va.to_string(), vb.to_string()],
                    test_harness: format!(
                        "#[test] fn t() {{ assert_eq!({fn_name}({}, {}), {exp}); }}",
                        fam.t_a, fam.t_b
                    ),
                    ref_body: fam.rs_body.replace("{a}", va).replace("{b}", vb),
                    required_substrings: Vec::new(),
                });
            }

            // Python
            {
                let ret_ty = if fam.is_bool { "bool" } else { "int" };
                let exp = if fam.is_bool {
                    if fam.expected_bool { "True" } else { "False" }.to_string()
                } else {
                    fam.expected_int.to_string()
                };
                tasks.push(PolyglotEvalTask {
                    name: format!("m85_py_{fn_name}"),
                    lang_id: "python".to_string(),
                    goal: goal.clone(),
                    template_src: format!(
                        "def {fn_name}({va}: int, {vb}: int) -> {ret_ty}:\n    /*HOLE:expr_body:16*/\n"
                    ),
                    symbol_table: vec![va.to_string(), vb.to_string()],
                    test_harness: format!(
                        "assert {fn_name}({}, {}) == {exp}",
                        fam.t_a, fam.t_b
                    ),
                    ref_body: fam.py_body.replace("{a}", va).replace("{b}", vb),
                    required_substrings: Vec::new(),
                });
            }

            // Go
            {
                let ret_ty = if fam.is_bool { "bool" } else { "int" };
                let exp = if fam.is_bool {
                    fam.expected_bool.to_string()
                } else {
                    fam.expected_int.to_string()
                };
                tasks.push(PolyglotEvalTask {
                    name: format!("m85_go_{fn_name}"),
                    lang_id: "go".to_string(),
                    goal: goal.clone(),
                    template_src: format!(
                        "package main\nfunc {fn_name}({va} int, {vb} int) {ret_ty} {{\n    /*HOLE:expr_body:16*/\n}}\n"
                    ),
                    symbol_table: vec![va.to_string(), vb.to_string()],
                    test_harness: format!(
                        "func main() {{ if {fn_name}({}, {}) != {exp} {{ panic(\"fail\") }} }}",
                        fam.t_a, fam.t_b
                    ),
                    ref_body: fam.go_body.replace("{a}", va).replace("{b}", vb),
                    required_substrings: Vec::new(),
                });
            }

            // TypeScript
            {
                let ret_ty = if fam.is_bool { "boolean" } else { "number" };
                let exp = if fam.is_bool {
                    fam.expected_bool.to_string()
                } else {
                    fam.expected_int.to_string()
                };
                tasks.push(PolyglotEvalTask {
                    name: format!("m85_ts_{fn_name}"),
                    lang_id: "typescript".to_string(),
                    goal: goal.clone(),
                    template_src: format!(
                        "export function {fn_name}({va}: number, {vb}: number): {ret_ty} {{\n  /*HOLE:expr_body:16*/\n}}\n"
                    ),
                    symbol_table: vec![va.to_string(), vb.to_string()],
                    test_harness: format!(
                        "if ({fn_name}({}, {}) !== {exp}) {{ throw new Error('fail'); }}",
                        fam.t_a, fam.t_b
                    ),
                    ref_body: fam.ts_body.replace("{a}", va).replace("{b}", vb),
                    required_substrings: Vec::new(),
                });
            }

            // JavaScript
            {
                let exp = if fam.is_bool {
                    fam.expected_bool.to_string()
                } else {
                    fam.expected_int.to_string()
                };
                tasks.push(PolyglotEvalTask {
                    name: format!("m85_js_{fn_name}"),
                    lang_id: "javascript".to_string(),
                    goal: goal.clone(),
                    template_src: format!(
                        "/* js helper */\nexport function {fn_name}({va}, {vb}) {{\n  /*HOLE:expr_body:16*/\n}}\n"
                    ),
                    symbol_table: vec![va.to_string(), vb.to_string()],
                    test_harness: format!(
                        "if ({fn_name}({}, {}) !== {exp}) {{ throw new Error('fail'); }}",
                        fam.t_a, fam.t_b
                    ),
                    ref_body: fam.js_body.replace("{a}", va).replace("{b}", vb),
                    required_substrings: Vec::new(),
                });
            }
        }
    }

    // HTML: 30 held-out parse-only markup tasks (10 tags/patterns × 3 classes)
    let html_tags = [
        ("div", "card"),
        ("span", "badge"),
        ("p", "text"),
        ("section", "row"),
        ("article", "item"),
        ("header", "title"),
        ("footer", "label"),
        ("nav", "list"),
        ("button", "btn"),
        ("li", "active"),
    ];
    let html_labels = ["ok", "text", "item"];
    for (ti, (tag, cls)) in html_tags.iter().enumerate() {
        for (li, lbl) in html_labels.iter().enumerate() {
            let ref_body = format!("<{tag} class=\"{cls}\">{lbl}</{tag}>");
            tasks.push(PolyglotEvalTask {
                name: format!("m85_html_{tag}_{cls}_{ti}_{li}"),
                lang_id: "html".to_string(),
                goal: format!("Render an HTML {tag} element with class {cls} containing {lbl}."),
                template_src: format!(
                    "<!-- html slot -->\n<section class=\"container\" id=\"slot_{ti}_{li}\">\n  <!--HOLE:expr_body:16-->\n</section>"
                ),
                symbol_table: vec![(*tag).to_string(), (*cls).to_string(), (*lbl).to_string()],
                test_harness: String::new(),
                ref_body,
                required_substrings: vec![format!("<{tag}"), format!("</{tag}>")],
            });
        }
    }

    // CSS: 30 held-out parse-only rule tasks (10 properties × 3 values)
    let css_props: &[(&str, &[&str])] = &[
        ("color", &["red", "blue", "white"]),
        ("background", &["black", "white", "blue"]),
        ("display", &["flex", "grid", "block"]),
        ("padding", &["1px", "2px", "10px"]),
        ("margin", &["0", "auto", "10px"]),
        ("width", &["100px", "10rem", "auto"]),
        ("height", &["10px", "2rem", "auto"]),
        ("gap", &["1px", "2px", "10px"]),
        ("position", &["relative", "absolute", "block"]),
        ("overflow", &["hidden", "auto", "none"]),
    ];
    for (pi, (prop, vals)) in css_props.iter().enumerate() {
        for (vi, val) in vals.iter().enumerate() {
            let ref_body = format!("{prop}: {val};");
            tasks.push(PolyglotEvalTask {
                name: format!("m85_css_{prop}_{vi}_{pi}"),
                lang_id: "css".to_string(),
                goal: format!("Set CSS property {prop} to {val}."),
                template_src: format!(
                    "/* component style rule */\n.widget-box-{pi}-{vi} {{\n  /*HOLE:expr_body:16*/\n}}"
                ),
                symbol_table: vec![(*prop).to_string(), (*val).to_string()],
                test_harness: String::new(),
                ref_body,
                required_substrings: vec![(*prop).to_string(), ":".to_string(), ";".to_string()],
            });
        }
    }

    tasks
}

/// Generates strictly permissive, eval-deduped multi-line / multi-function free-generation docs
/// across all 7 languages (`M115`, `CODE-4`) — zero `GFDL-1.2` Rosetta Code.
/// Teaches `(goal + Plane-3 symbols) → complete multi-block code` (conditionals, loops,
/// helper+caller pairs, HTML components, and CSS rules).
pub fn build_polyglot_free_multiblock_docs(
    samples_per_lang: usize,
    seed: u64,
    dedup: &EvalDedupIndex,
) -> Vec<RawCodeDoc> {
    let mut out = Vec::with_capacity(samples_per_lang * M85_LANGUAGES.len());
    let mut rng = seed ^ 0x115F_BEEF_CAFE_0042;
    let next_u64 = |s: &mut u64| -> u64 {
        *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let code_cond = build_vocoder_cond_vec(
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
    let nouns = [
        "node", "item", "rate", "temp", "volt", "gain", "bias", "edge", "span", "slot",
        "step", "cost", "mass", "load", "flux", "band", "peak", "drop", "rank", "mark",
        "unit", "term", "cell", "tick", "zone", "port", "lane", "page", "card", "chip",
    ];
    let params_a = ["a", "x", "p", "v", "val", "cur", "lhs", "num", "raw", "src", "first"];
    let params_b = ["b", "y", "q", "w", "lim", "ref_v", "rhs", "off", "alt", "dst", "second"];
    let params_lo = ["lo", "min_v", "low", "floor_x", "start_v"];
    let params_hi = ["hi", "max_v", "high", "ceil_x", "end_v"];
    let acc_names = ["acc", "total", "sum_v", "res", "count"];
    let helper_verbs = ["double", "square", "bump", "half", "negate", "inc"];

    for _ in 0..samples_per_lang {
        let noun = nouns[(next_u64(&mut rng) as usize) % nouns.len()];
        let pa = params_a[(next_u64(&mut rng) as usize) % params_a.len()];
        let pb = params_b[(next_u64(&mut rng) as usize) % params_b.len()];
        let plo = params_lo[(next_u64(&mut rng) as usize) % params_lo.len()];
        let phi = params_hi[(next_u64(&mut rng) as usize) % params_hi.len()];
        let acc = acc_names[(next_u64(&mut rng) as usize) % acc_names.len()];
        let hv = helper_verbs[(next_u64(&mut rng) as usize) % helper_verbs.len()];
        let kind = (next_u64(&mut rng) as usize) % 12;
        let suffix = (next_u64(&mut rng) as usize) % 97;

        let mut push_if_clean = |lang: &str, goal: String, code: String, syms: Vec<String>| {
            if !dedup.is_leaked(&syms.first().cloned().unwrap_or_default(), &code) {
                out.push(RawCodeDoc {
                    lang_id: lang.to_string(),
                    goal,
                    code,
                    body_parts: None,
                    symbols: syms,
                    cond: code_cond,
                });
            }
        };

        // --- Rust (12 diverse multi-line & helper+caller families, disjoint from bench m115) ---
        {
            let fn_name = format!("{noun}_rs_{suffix}");
            let h_name = format!("{hv}_rs_{suffix}");
            let (goal, code, syms) = match kind {
                0 => (
                    format!("write rust fn {fn_name}({pa}: i32) -> i32 returning signum (-1, 0, or 1)"),
                    format!("pub fn {fn_name}({pa}: i32) -> i32 {{\n    if {pa} < 0 {{\n        -1\n    }} else if {pa} > 0 {{\n        1\n    }} else {{\n        0\n    }}\n}}"),
                    vec![fn_name, pa.to_string()],
                ),
                1 => (
                    format!("write rust fn {fn_name}({pa}: i32, {pb}: i32) -> i32 computing repeated addition product with a loop"),
                    format!("pub fn {fn_name}({pa}: i32, {pb}: i32) -> i32 {{\n    let mut {acc} = 0;\n    let mut k = 0;\n    while k < {pb} {{\n        {acc} += {pa};\n        k += 1;\n    }}\n    {acc}\n}}"),
                    vec![fn_name, pa.to_string(), pb.to_string(), acc.to_string()],
                ),
                2 => (
                    format!("write rust helper {h_name}(x: i32) -> i32 and {fn_name}({pa}: i32, {pb}: i32) -> i32"),
                    format!("fn {h_name}(x: i32) -> i32 {{\n    x + 1\n}}\n\npub fn {fn_name}({pa}: i32, {pb}: i32) -> i32 {{\n    {h_name}({pa}) * {pb}\n}}"),
                    vec![h_name, fn_name, pa.to_string(), pb.to_string()],
                ),
                3 => (
                    format!("write rust fn {fn_name}({pa}: i32, {plo}: i32, {phi}: i32) -> i32 returning minimum of three values"),
                    format!("pub fn {fn_name}({pa}: i32, {plo}: i32, {phi}: i32) -> i32 {{\n    let mut m = {pa};\n    if {plo} < m {{\n        m = {plo};\n    }}\n    if {phi} < m {{\n        m = {phi};\n    }}\n    m\n}}"),
                    vec![fn_name, pa.to_string(), plo.to_string(), phi.to_string()],
                ),
                4 => (
                    format!("write rust helper {h_name}(v: i32) -> i32 and {fn_name}({pa}: i32, {pb}: i32) -> i32"),
                    format!("fn {h_name}(v: i32) -> i32 {{\n    v - 1\n}}\n\npub fn {fn_name}({pa}: i32, {pb}: i32) -> i32 {{\n    {h_name}({pa}) - {pb}\n}}"),
                    vec![h_name, fn_name, pa.to_string(), pb.to_string()],
                ),
                5 => (
                    format!("write rust fn {fn_name}({pa}: i32, {plo}: i32, {phi}: i32) -> i32 restricting {pa} between {plo} and {phi}"),
                    format!("pub fn {fn_name}({pa}: i32, {plo}: i32, {phi}: i32) -> i32 {{\n    if {pa} < {plo} {{\n        {plo}\n    }} else if {pa} > {phi} {{\n        {phi}\n    }} else {{\n        {pa}\n    }}\n}}"),
                    vec![fn_name, pa.to_string(), plo.to_string(), phi.to_string()],
                ),
                6 => (
                    format!("write rust fn {fn_name}({pa}: i32) -> i32 accumulating integers from 1 to {pa} with a while loop"),
                    format!("pub fn {fn_name}({pa}: i32) -> i32 {{\n    let mut {acc} = 0;\n    let mut i = 1;\n    while i <= {pa} {{\n        {acc} += i;\n        i += 1;\n    }}\n    {acc}\n}}"),
                    vec![fn_name, pa.to_string(), acc.to_string()],
                ),
                7 => (
                    format!("write rust helper {h_name}(x: i32) -> i32 returning square and {fn_name}({pa}: i32, {pb}: i32) -> i32"),
                    format!("fn {h_name}(x: i32) -> i32 {{\n    x * x\n}}\n\npub fn {fn_name}({pa}: i32, {pb}: i32) -> i32 {{\n    {h_name}({pa} - {pb})\n}}"),
                    vec![h_name, fn_name, pa.to_string(), pb.to_string()],
                ),
                8 => (
                    format!("write rust fn {fn_name}({pa}: i32, {pb}: i32) -> i32 returning magnitude of difference"),
                    format!("pub fn {fn_name}({pa}: i32, {pb}: i32) -> i32 {{\n    let d = {pa} - {pb};\n    if d < 0 {{\n        -d\n    }} else {{\n        d\n    }}\n}}"),
                    vec![fn_name, pa.to_string(), pb.to_string()],
                ),
                9 => (
                    format!("write rust helper {h_name}(v: i32) -> i32 doubling input and {fn_name}({pa}: i32, {pb}: i32) -> i32"),
                    format!("fn {h_name}(v: i32) -> i32 {{\n    v * 2\n}}\n\npub fn {fn_name}({pa}: i32, {pb}: i32) -> i32 {{\n    {h_name}({pa}) + {pb}\n}}"),
                    vec![h_name, fn_name, pa.to_string(), pb.to_string()],
                ),
                10 => (
                    format!("write rust fn {fn_name}({pa}: i32, {pb}: i32) -> i32 returning maximum of two values"),
                    format!("pub fn {fn_name}({pa}: i32, {pb}: i32) -> i32 {{\n    if {pa} >= {pb} {{\n        {pa}\n    }} else {{\n        {pb}\n    }}\n}}"),
                    vec![fn_name, pa.to_string(), pb.to_string()],
                ),
                _ => (
                    format!("write rust fn {fn_name}({pa}: i32) -> i32 checking whether {pa} is even"),
                    format!("pub fn {fn_name}({pa}: i32) -> bool {{\n    {pa} % 2 == 0\n}}"),
                    vec![fn_name, pa.to_string()],
                ),
            };
            push_if_clean("rust", goal, code, syms);
        }

        // --- Python (12 diverse multi-line & helper+caller families, disjoint from bench m115) ---
        {
            let fn_name = format!("{noun}_py_{suffix}");
            let h_name = format!("{hv}_py_{suffix}");
            let (goal, code, syms) = match kind {
                0 => (
                    format!("write python def {fn_name}({pa}) returning signum -1, 0, or 1"),
                    format!("def {fn_name}({pa}):\n    if {pa} < 0:\n        return -1\n    if {pa} > 0:\n        return 1\n    return 0"),
                    vec![fn_name, pa.to_string()],
                ),
                1 => (
                    format!("write python def {fn_name}({pa}, {pb}) counting items strictly below {pb}"),
                    format!("def {fn_name}({pa}, {pb}):\n    {acc} = 0\n    for x in {pa}:\n        if x < {pb}:\n            {acc} += 1\n    return {acc}"),
                    vec![fn_name, pa.to_string(), pb.to_string(), acc.to_string()],
                ),
                2 => (
                    format!("write python helper {h_name}(n) and {fn_name}({pa}, {pb}) returning {h_name}({pa}) - {pb}"),
                    format!("def {h_name}(n):\n    return n + 3\n\ndef {fn_name}({pa}, {pb}):\n    return {h_name}({pa}) - {pb}"),
                    vec![h_name, fn_name, pa.to_string(), pb.to_string()],
                ),
                3 => (
                    format!("write python def {fn_name}({pa}) computing product of items in {pa}"),
                    format!("def {fn_name}({pa}):\n    {acc} = 1\n    for v in {pa}:\n        {acc} *= v\n    return {acc}"),
                    vec![fn_name, pa.to_string(), acc.to_string()],
                ),
                4 => (
                    format!("write python def {fn_name}({pa}, {plo}, {phi}) returning maximum of three values"),
                    format!("def {fn_name}({pa}, {plo}, {phi}):\n    best = {pa}\n    if {plo} > best:\n        best = {plo}\n    if {phi} > best:\n        best = {phi}\n    return best"),
                    vec![fn_name, pa.to_string(), plo.to_string(), phi.to_string()],
                ),
                5 => (
                    format!("write python def {fn_name}({pa}, {plo}, {phi}) bounding {pa} inside [{plo}, {phi}]"),
                    format!("def {fn_name}({pa}, {plo}, {phi}):\n    if {pa} < {plo}:\n        return {plo}\n    if {pa} > {phi}:\n        return {phi}\n    return {pa}"),
                    vec![fn_name, pa.to_string(), plo.to_string(), phi.to_string()],
                ),
                6 => (
                    format!("write python def {fn_name}({pa}) counting values above zero"),
                    format!("def {fn_name}({pa}):\n    {acc} = 0\n    for x in {pa}:\n        if x > 0:\n            {acc} += 1\n    return {acc}"),
                    vec![fn_name, pa.to_string(), acc.to_string()],
                ),
                7 => (
                    format!("write python helper {h_name}(n) doubling n and {fn_name}({pa}, {pb})"),
                    format!("def {h_name}(n):\n    return n * 2\n\ndef {fn_name}({pa}, {pb}):\n    return {h_name}({pa}) + {pb}"),
                    vec![h_name, fn_name, pa.to_string(), pb.to_string()],
                ),
                8 => (
                    format!("write python def {fn_name}({pa}) totaling all even integers"),
                    format!("def {fn_name}({pa}):\n    {acc} = 0\n    for v in {pa}:\n        if v % 2 == 0:\n            {acc} += v\n    return {acc}"),
                    vec![fn_name, pa.to_string(), acc.to_string()],
                ),
                9 => (
                    format!("write python def {fn_name}({pa}, {pb}) returning non-negative gap"),
                    format!("def {fn_name}({pa}, {pb}):\n    diff = {pa} - {pb}\n    if diff < 0:\n        return -diff\n    return diff"),
                    vec![fn_name, pa.to_string(), pb.to_string()],
                ),
                10 => (
                    format!("write python def {fn_name}({pa}) totaling all odd integers"),
                    format!("def {fn_name}({pa}):\n    {acc} = 0\n    for v in {pa}:\n        if v % 2 != 0:\n            {acc} += v\n    return {acc}"),
                    vec![fn_name, pa.to_string(), acc.to_string()],
                ),
                _ => (
                    format!("write python def {fn_name}({pa}, {pb}) returning smaller of two numbers"),
                    format!("def {fn_name}({pa}, {pb}):\n    if {pa} <= {pb}:\n        return {pa}\n    return {pb}"),
                    vec![fn_name, pa.to_string(), pb.to_string()],
                ),
            };
            push_if_clean("python", goal, code, syms);
        }

        // --- TypeScript (12 diverse multi-line & helper+caller families) ---
        {
            let fn_name = format!("{noun}Ts{suffix}");
            let h_name = format!("{hv}Ts{suffix}");
            let (goal, code, syms) = match kind {
                0 => (
                    format!("write typescript function {fn_name}({pa}: number): number returning sign"),
                    format!("export function {fn_name}({pa}: number): number {{\n  if ({pa} < 0) return -1;\n  if ({pa} > 0) return 1;\n  return 0;\n}}"),
                    vec![fn_name, pa.to_string()],
                ),
                1 => (
                    format!("write typescript function {fn_name}({pa}: number, {pb}: number): number computing power loop"),
                    format!("export function {fn_name}({pa}: number, {pb}: number): number {{\n  let {acc} = 1;\n  for (let i = 0; i < {pb}; i++) {{\n    {acc} *= {pa};\n  }}\n  return {acc};\n}}"),
                    vec![fn_name, pa.to_string(), pb.to_string(), acc.to_string()],
                ),
                2 => (
                    format!("write typescript helper {h_name}(x: number): number and {fn_name}({pa}: number, {pb}: number): number"),
                    format!("function {h_name}(x: number): number {{\n  return x + 1;\n}}\n\nexport function {fn_name}({pa}: number, {pb}: number): number {{\n  return {h_name}({pa}) * {pb};\n}}"),
                    vec![h_name, fn_name, pa.to_string(), pb.to_string()],
                ),
                3 => (
                    format!("write typescript function {fn_name}({pa}: number, {plo}: number, {phi}: number): number returning min of three"),
                    format!("export function {fn_name}({pa}: number, {plo}: number, {phi}: number): number {{\n  return Math.min({pa}, Math.min({plo}, {phi}));\n}}"),
                    vec![fn_name, pa.to_string(), plo.to_string(), phi.to_string()],
                ),
                4 => (
                    format!("write typescript helper {h_name}(n: number): number and {fn_name}({pa}: number, {pb}: number): number"),
                    format!("function {h_name}(n: number): number {{\n  return n - 1;\n}}\n\nexport function {fn_name}({pa}: number, {pb}: number): number {{\n  return {h_name}({pa}) + {pb};\n}}"),
                    vec![h_name, fn_name, pa.to_string(), pb.to_string()],
                ),
                5 => (
                    format!("write typescript function {fn_name}({pa}: number, {plo}: number, {phi}: number): number limiting {pa} to [{plo}, {phi}]"),
                    format!("export function {fn_name}({pa}: number, {plo}: number, {phi}: number): number {{\n  if ({pa} < {plo}) return {plo};\n  if ({pa} > {phi}) return {phi};\n  return {pa};\n}}"),
                    vec![fn_name, pa.to_string(), plo.to_string(), phi.to_string()],
                ),
                6 => (
                    format!("write typescript function {fn_name}({pa}: number): number adding integers 1 to {pa}"),
                    format!("export function {fn_name}({pa}: number): number {{\n  let {acc} = 0;\n  for (let i = 1; i <= {pa}; i++) {{\n    {acc} += i;\n  }}\n  return {acc};\n}}"),
                    vec![fn_name, pa.to_string(), acc.to_string()],
                ),
                7 => (
                    format!("write typescript helper {h_name}(x: number): number squaring x and {fn_name}({pa}: number, {pb}: number): number"),
                    format!("function {h_name}(x: number): number {{\n  return x * x;\n}}\n\nexport function {fn_name}({pa}: number, {pb}: number): number {{\n  return {h_name}({pa} - {pb});\n}}"),
                    vec![h_name, fn_name, pa.to_string(), pb.to_string()],
                ),
                8 => (
                    format!("write typescript function {fn_name}({pa}: number, {pb}: number): number returning magnitude of difference"),
                    format!("export function {fn_name}({pa}: number, {pb}: number): number {{\n  const d = {pa} - {pb};\n  return d < 0 ? -d : d;\n}}"),
                    vec![fn_name, pa.to_string(), pb.to_string()],
                ),
                9 => (
                    format!("write typescript helper {h_name}(n: number): number doubling n and {fn_name}({pa}: number, {pb}: number): number"),
                    format!("function {h_name}(n: number): number {{\n  return n * 2;\n}}\n\nexport function {fn_name}({pa}: number, {pb}: number): number {{\n  return {h_name}({pa}) + {pb};\n}}"),
                    vec![h_name, fn_name, pa.to_string(), pb.to_string()],
                ),
                10 => (
                    format!("write typescript function {fn_name}({pa}: number, {pb}: number): number returning larger number"),
                    format!("export function {fn_name}({pa}: number, {pb}: number): number {{\n  return {pa} >= {pb} ? {pa} : {pb};\n}}"),
                    vec![fn_name, pa.to_string(), pb.to_string()],
                ),
                _ => (
                    format!("write typescript function {fn_name}({pa}: number): boolean checking evenness"),
                    format!("export function {fn_name}({pa}: number): boolean {{\n  return {pa} % 2 === 0;\n}}"),
                    vec![fn_name, pa.to_string()],
                ),
            };
            push_if_clean("typescript", goal, code, syms);
        }

        // --- JavaScript (12 diverse multi-line & helper+caller families) ---
        {
            let fn_name = format!("{noun}Js{suffix}");
            let h_name = format!("{hv}Js{suffix}");
            let (goal, code, syms) = match kind {
                0 => (
                    format!("write javascript function {fn_name}({pa}) returning step indicator 1 if positive else 0"),
                    format!("function {fn_name}({pa}) {{\n  if ({pa} > 0) return 1;\n  return 0;\n}}"),
                    vec![fn_name, pa.to_string()],
                ),
                1 => (
                    format!("write javascript function {fn_name}({pa}, {pb}) summing values strictly below {pb}"),
                    format!("function {fn_name}({pa}, {pb}) {{\n  let {acc} = 0;\n  for (const item of {pa}) {{\n    if (item < {pb}) {acc} += item;\n  }}\n  return {acc};\n}}"),
                    vec![fn_name, pa.to_string(), pb.to_string(), acc.to_string()],
                ),
                2 => (
                    format!("write javascript helper {h_name}(v) and {fn_name}({pa}, {pb})"),
                    format!("function {h_name}(v) {{\n  return v + 2;\n}}\n\nfunction {fn_name}({pa}, {pb}) {{\n  return {h_name}({pa}) - {pb};\n}}"),
                    vec![h_name, fn_name, pa.to_string(), pb.to_string()],
                ),
                3 => (
                    format!("write javascript function {fn_name}({pa}) computing product of all values"),
                    format!("function {fn_name}({pa}) {{\n  let {acc} = 1;\n  for (const n of {pa}) {{\n    {acc} *= n;\n  }}\n  return {acc};\n}}"),
                    vec![fn_name, pa.to_string(), acc.to_string()],
                ),
                4 => (
                    format!("write javascript function {fn_name}({pa}, {pb}) returning smaller value"),
                    format!("function {fn_name}({pa}, {pb}) {{\n  if ({pa} <= {pb}) {{\n    return {pa};\n  }}\n  return {pb};\n}}"),
                    vec![fn_name, pa.to_string(), pb.to_string()],
                ),
                5 => (
                    format!("write javascript function {fn_name}({pa}, {plo}, {phi}) bounding {pa} into [{plo}, {phi}]"),
                    format!("function {fn_name}({pa}, {plo}, {phi}) {{\n  if ({pa} < {plo}) return {plo};\n  if ({pa} > {phi}) return {phi};\n  return {pa};\n}}"),
                    vec![fn_name, pa.to_string(), plo.to_string(), phi.to_string()],
                ),
                6 => (
                    format!("write javascript function {fn_name}({pa}, {pb}) tallying items above {pb}"),
                    format!("function {fn_name}({pa}, {pb}) {{\n  let count = 0;\n  for (const item of {pa}) {{\n    if (item > {pb}) count += 1;\n  }}\n  return count;\n}}"),
                    vec![fn_name, pa.to_string(), pb.to_string()],
                ),
                7 => (
                    format!("write javascript helper {h_name}(v) squaring v and {fn_name}({pa}, {pb})"),
                    format!("function {h_name}(v) {{\n  return v * v;\n}}\n\nfunction {fn_name}({pa}, {pb}) {{\n  return {h_name}({pa} - {pb});\n}}"),
                    vec![h_name, fn_name, pa.to_string(), pb.to_string()],
                ),
                8 => (
                    format!("write javascript function {fn_name}({pa}) totaling odd values"),
                    format!("function {fn_name}({pa}) {{\n  let {acc} = 0;\n  for (const n of {pa}) {{\n    if (n % 2 !== 0) {acc} += n;\n  }}\n  return {acc};\n}}"),
                    vec![fn_name, pa.to_string(), acc.to_string()],
                ),
                9 => (
                    format!("write javascript function {fn_name}({pa}, {pb}) returning larger value"),
                    format!("function {fn_name}({pa}, {pb}) {{\n  if ({pa} >= {pb}) {{\n    return {pa};\n  }}\n  return {pb};\n}}"),
                    vec![fn_name, pa.to_string(), pb.to_string()],
                ),
                10 => (
                    format!("write javascript function {fn_name}({pa}) totaling even values"),
                    format!("function {fn_name}({pa}) {{\n  let {acc} = 0;\n  for (const n of {pa}) {{\n    if (n % 2 === 0) {acc} += n;\n  }}\n  return {acc};\n}}"),
                    vec![fn_name, pa.to_string(), acc.to_string()],
                ),
                _ => (
                    format!("write javascript function {fn_name}({pa}, {pb}) returning absolute gap"),
                    format!("function {fn_name}({pa}, {pb}) {{\n  const d = {pa} - {pb};\n  return d < 0 ? -d : d;\n}}"),
                    vec![fn_name, pa.to_string(), pb.to_string()],
                ),
            };
            push_if_clean("javascript", goal, code, syms);
        }

        // --- Go (12 diverse multi-line & helper+caller families) ---
        {
            let fn_name = format!("{noun}Go{suffix}");
            let h_name = format!("{hv}Go{suffix}");
            let (goal, code, syms) = match kind {
                0 => (
                    format!("write go func {fn_name}({pa} int) int returning sign"),
                    format!("package main\n\nfunc {fn_name}({pa} int) int {{\n\tif {pa} < 0 {{\n\t\treturn -1\n\t}}\n\tif {pa} > 0 {{\n\t\treturn 1\n\t}}\n\treturn 0\n}}"),
                    vec![fn_name, pa.to_string()],
                ),
                1 => (
                    format!("write go func {fn_name}({pa} int, {pb} int) int computing repeated addition"),
                    format!("package main\n\nfunc {fn_name}({pa} int, {pb} int) int {{\n\t{acc} := 0\n\tfor i := 0; i < {pb}; i++ {{\n\t\t{acc} += {pa}\n\t}}\n\treturn {acc}\n}}"),
                    vec![fn_name, pa.to_string(), pb.to_string(), acc.to_string()],
                ),
                2 => (
                    format!("write go helper {h_name}(x int) int and {fn_name}({pa} int, {pb} int) int"),
                    format!("package main\n\nfunc {h_name}(x int) int {{\n\treturn x + 1\n}}\n\nfunc {fn_name}({pa} int, {pb} int) int {{\n\treturn {h_name}({pa}) * {pb}\n}}"),
                    vec![h_name, fn_name, pa.to_string(), pb.to_string()],
                ),
                3 => (
                    format!("write go func {fn_name}({pa} int, {pb} int) int returning minimum"),
                    format!("package main\n\nfunc {fn_name}({pa} int, {pb} int) int {{\n\tif {pa} < {pb} {{\n\t\treturn {pa}\n\t}}\n\treturn {pb}\n}}"),
                    vec![fn_name, pa.to_string(), pb.to_string()],
                ),
                4 => (
                    format!("write go func {fn_name}({pa} int, {pb} int) int returning {pa} + ({pb} + 1)"),
                    format!("package main\n\nfunc {fn_name}({pa} int, {pb} int) int {{\n\tstep := {pb} + 1\n\treturn {pa} + step\n}}"),
                    vec![fn_name, pa.to_string(), pb.to_string()],
                ),
                5 => (
                    format!("write go func {fn_name}({pa} int, {plo} int, {phi} int) int bounding {pa} into [{plo}, {phi}]"),
                    format!("package main\n\nfunc {fn_name}({pa} int, {plo} int, {phi} int) int {{\n\tif {pa} < {plo} {{\n\t\treturn {plo}\n\t}}\n\tif {pa} > {phi} {{\n\t\treturn {phi}\n\t}}\n\treturn {pa}\n}}"),
                    vec![fn_name, pa.to_string(), plo.to_string(), phi.to_string()],
                ),
                6 => (
                    format!("write go func {fn_name}({pa} int) int totaling integers 1 to {pa}"),
                    format!("package main\n\nfunc {fn_name}({pa} int) int {{\n\t{acc} := 0\n\tfor i := 1; i <= {pa}; i++ {{\n\t\t{acc} += i\n\t}}\n\treturn {acc}\n}}"),
                    vec![fn_name, pa.to_string(), acc.to_string()],
                ),
                7 => (
                    format!("write go helper {h_name}(x int) int squaring x and {fn_name}({pa} int, {pb} int) int"),
                    format!("package main\n\nfunc {h_name}(x int) int {{\n\treturn x * x\n}}\n\nfunc {fn_name}({pa} int, {pb} int) int {{\n\treturn {h_name}({pa} - {pb})\n}}"),
                    vec![h_name, fn_name, pa.to_string(), pb.to_string()],
                ),
                8 => (
                    format!("write go func {fn_name}({pa} int) int returning absolute magnitude"),
                    format!("package main\n\nfunc {fn_name}({pa} int) int {{\n\tif {pa} < 0 {{\n\t\treturn -{pa}\n\t}}\n\treturn {pa}\n}}"),
                    vec![fn_name, pa.to_string()],
                ),
                9 => (
                    format!("write go func {fn_name}({pa} int, {pb} int) int doubling {pa} and adding {pb}"),
                    format!("package main\n\nfunc {fn_name}({pa} int, {pb} int) int {{\n\tscaled := {pa} * 2\n\treturn scaled + {pb}\n}}"),
                    vec![fn_name, pa.to_string(), pb.to_string()],
                ),
                10 => (
                    format!("write go func {fn_name}({pa} int, {pb} int) int returning maximum"),
                    format!("package main\n\nfunc {fn_name}({pa} int, {pb} int) int {{\n\tif {pa} >= {pb} {{\n\t\treturn {pa}\n\t}}\n\treturn {pb}\n}}"),
                    vec![fn_name, pa.to_string(), pb.to_string()],
                ),
                _ => (
                    format!("write go func {fn_name}({pa} int) bool checking evenness"),
                    format!("package main\n\nfunc {fn_name}({pa} int) bool {{\n\treturn {pa}%2 == 0\n}}"),
                    vec![fn_name, pa.to_string()],
                ),
            };
            push_if_clean("go", goal, code, syms);
        }

        // --- HTML (12 diverse semantic containers) ---
        {
            let cls = format!("{noun}_box_{suffix}");
            let (goal, code, syms) = match kind {
                0 => (
                    format!("write html main container with class {cls} containing h1 and paragraph"),
                    format!("<main class=\"{cls}\">\n  <h1>Overview</h1>\n  <p>Summary</p>\n</main>"),
                    vec![cls],
                ),
                1 => (
                    format!("write html div with class {cls} containing label and input"),
                    format!("<div class=\"{cls}\">\n  <label>Name</label>\n  <input type=\"text\" />\n</div>"),
                    vec![cls],
                ),
                2 => (
                    format!("write html aside with class {cls} containing h4 and list"),
                    format!("<aside class=\"{cls}\">\n  <h4>Links</h4>\n  <ul><li>One</li></ul>\n</aside>"),
                    vec![cls],
                ),
                3 => (
                    format!("write html form with id {cls} containing input and submit button"),
                    format!("<form id=\"{cls}\">\n  <input type=\"text\" />\n  <button type=\"submit\">Send</button>\n</form>"),
                    vec![cls],
                ),
                4 => (
                    format!("write html figure with class {cls} containing figcaption"),
                    format!("<figure class=\"{cls}\">\n  <figcaption>Caption</figcaption>\n</figure>"),
                    vec![cls],
                ),
                5 => (
                    format!("write html section with class {cls} having h2 title and p body"),
                    format!("<section class=\"{cls}\">\n  <h2>Info</h2>\n  <p>Content</p>\n</section>"),
                    vec![cls],
                ),
                6 => (
                    format!("write html nav with class {cls} having ul list of two links"),
                    format!("<nav class=\"{cls}\">\n  <ul>\n    <li><a href=\"#one\">One</a></li>\n    <li><a href=\"#two\">Two</a></li>\n  </ul>\n</nav>"),
                    vec![cls],
                ),
                7 => (
                    format!("write html header with class {cls} having h1 heading and button"),
                    format!("<header class=\"{cls}\">\n  <h1>Panel</h1>\n  <button type=\"button\">Go</button>\n</header>"),
                    vec![cls],
                ),
                8 => (
                    format!("write html article with id {cls} having h3 heading and span tag"),
                    format!("<article id=\"{cls}\">\n  <h3>Item</h3>\n  <span>Ok</span>\n</article>"),
                    vec![cls],
                ),
                9 => (
                    format!("write html footer with class {cls} having small label"),
                    format!("<footer class=\"{cls}\">\n  <small>Footer</small>\n</footer>"),
                    vec![cls],
                ),
                10 => (
                    format!("write html section with id {cls} containing button and span"),
                    format!("<section id=\"{cls}\">\n  <button type=\"button\">Run</button>\n  <span>Idle</span>\n</section>"),
                    vec![cls],
                ),
                _ => (
                    format!("write html div with id {cls} containing h2 and link"),
                    format!("<div id=\"{cls}\">\n  <h2>Title</h2>\n  <a href=\"#top\">Top</a>\n</div>"),
                    vec![cls],
                ),
            };
            push_if_clean("html", goal, code, syms);
        }

        // --- CSS (12 diverse layout, color, spacing, border rules) ---
        {
            let cls = format!("{noun}_css_{suffix}");
            let (goal, code, syms) = match kind {
                0 => (
                    format!("write css rule for .{cls} with align-items center, justify-content space-between, and border"),
                    format!(".{cls} {{\n  align-items: center;\n  justify-content: space-between;\n  border: 1px solid #ccc;\n}}"),
                    vec![cls],
                ),
                1 => (
                    format!("write css rule for .{cls} with opacity, border-radius, and font-size"),
                    format!(".{cls} {{\n  opacity: 0.9;\n  border-radius: 6px;\n  font-size: 14px;\n}}"),
                    vec![cls],
                ),
                2 => (
                    format!("write css rule for .{cls} with text-align center, min-height, and line-height"),
                    format!(".{cls} {{\n  text-align: center;\n  min-height: 40px;\n  line-height: 1.4;\n}}"),
                    vec![cls],
                ),
                3 => (
                    format!("write css rule for .{cls} with box-sizing border-box, max-width, and cursor pointer"),
                    format!(".{cls} {{\n  box-sizing: border-box;\n  max-width: 640px;\n  cursor: pointer;\n}}"),
                    vec![cls],
                ),
                4 => (
                    format!("write css rule for .{cls} with font-weight bold, letter-spacing, and border-bottom"),
                    format!(".{cls} {{\n  font-weight: bold;\n  letter-spacing: 0.02em;\n  border-bottom: 1px solid #222;\n}}"),
                    vec![cls],
                ),
                5 => (
                    format!("write css rule for .{cls} using flex column layout, padding, and gap"),
                    format!(".{cls} {{\n  display: flex;\n  flex-direction: column;\n  padding: 12px;\n  gap: 6px;\n}}"),
                    vec![cls],
                ),
                6 => (
                    format!("write css rule for .{cls} setting color, background, and padding"),
                    format!(".{cls} {{\n  color: #ffffff;\n  background: #2563eb;\n  padding: 8px 16px;\n}}"),
                    vec![cls],
                ),
                7 => (
                    format!("write css rule for .{cls} using grid layout, width, and gap"),
                    format!(".{cls} {{\n  display: grid;\n  width: 100%;\n  gap: 10px;\n}}"),
                    vec![cls],
                ),
                8 => (
                    format!("write css rule for .{cls} setting inline-block display, padding, and margin"),
                    format!(".{cls} {{\n  display: inline-block;\n  padding: 4px 8px;\n  margin: 2px;\n}}"),
                    vec![cls],
                ),
                9 => (
                    format!("write css rule for .{cls} using flex display, position relative, and overflow hidden"),
                    format!(".{cls} {{\n  display: flex;\n  position: relative;\n  overflow: hidden;\n}}"),
                    vec![cls],
                ),
                10 => (
                    format!("write css rule for .{cls} with margin auto, width, and padding"),
                    format!(".{cls} {{\n  margin: auto;\n  width: 80%;\n  padding: 16px;\n}}"),
                    vec![cls],
                ),
                _ => (
                    format!("write css rule for .{cls} with display block, color, and border"),
                    format!(".{cls} {{\n  display: block;\n  color: #111111;\n  border: 1px solid #ddd;\n}}"),
                    vec![cls],
                ),
            };
            push_if_clean("css", goal, code, syms);
        }
    }

    out
}

/// Generates `SplitMix64`-shuffled polyglot procedural `ExprBody` docs for all 7 languages,
/// strictly filtered through `EvalDedupIndex`.
pub fn build_polyglot_procedural_docs(
    per_lang: usize,
    seed: u64,
    dedup: &EvalDedupIndex,
) -> Vec<RawCodeDoc> {
    let mut out = Vec::with_capacity(per_lang * M85_LANGUAGES.len());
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
    let mut rng = seed ^ 0x85C0_DE02_F00D_BABEu64;

    // Training identifier pools strictly disjoint from held-out M85 eval (`beacon`/`prism`/`orbit`, `flux_a`/`node_p`/`volt_m`).
    let var_a_pool = ["x_in", "lhs", "raw_v", "cur_x", "base_n", "src_a", "val_p", "num_a"];
    let var_b_pool = ["y_in", "rhs", "step_k", "lim_y", "span_m", "dst_b", "val_q", "num_b"];
    let fn_frags = [
        "calc", "eval", "proc", "apply", "check", "step", "gate", "trim", "mix", "shift",
        "norm", "clip", "wrap", "bind", "pick", "meas", "scan", "form", "diff", "span",
    ];
    let html_tags = ["div", "span", "p", "section", "article", "header", "footer", "nav", "button", "li"];
    let html_classes = ["card", "badge", "text", "row", "item", "title", "label", "list", "btn", "active"];
    let html_texts = ["ok", "text", "item", "row", "title", "label", "badge", "list"];
    let css_props = [
        "color",
        "background",
        "display",
        "padding",
        "margin",
        "width",
        "height",
        "gap",
        "position",
        "overflow",
    ];
    let css_vals = ["red", "blue", "white", "black", "flex", "grid", "block", "auto", "hidden", "10px", "1rem"];

    for lang_id in M85_LANGUAGES {
        for _ in 0..per_lang {
            let r1 = splitmix64_next(&mut rng) as usize;
            let r2 = splitmix64_next(&mut rng) as usize;
            let r3 = splitmix64_next(&mut rng) as usize;
            let va = var_a_pool[r1 % var_a_pool.len()];
            let vb = var_b_pool[r2 % var_b_pool.len()];
            let fn_name = format!("{}_{}", fn_frags[r1 % fn_frags.len()], fn_frags[r3 % fn_frags.len()]);
            let fam = r3 % 10;

            if *lang_id == "html" {
                let tag = html_tags[r1 % html_tags.len()];
                let cls = html_classes[r2 % html_classes.len()];
                let txt = html_texts[r3 % html_texts.len()];
                let head = format!(
                    "<!-- html slot -->\n<section class=\"container\" id=\"wrap_{}_{}\">\n  ",
                    r1 % 9,
                    r2 % 9
                );
                let body = format!("<{tag} class=\"{cls}\">{txt}</{tag}>");
                let tail = "\n</section>".to_string();
                let name = format!("poly_html_{tag}_{cls}_{}", r1 % 97);
                if dedup.is_leaked(&name, &body) {
                    continue;
                }
                let code = format!("{head}{body}{tail}");
                out.push(RawCodeDoc {
                    lang_id: "html".to_string(),
                    goal: format!("Render an HTML {tag} element with class {cls} containing {txt}."),
                    code,
                    body_parts: Some((head, body, tail)),
                    symbols: vec![tag.to_string(), cls.to_string(), txt.to_string()],
                    cond,
                });
                continue;
            }

            if *lang_id == "css" {
                let prop = css_props[r1 % css_props.len()];
                let val = css_vals[r2 % css_vals.len()];
                let head = format!(
                    "/* component style rule */\n.widget-rule-{}-{} {{\n  ",
                    r1 % 9,
                    r2 % 9
                );
                let body = format!("{prop}: {val};");
                let tail = "\n}".to_string();
                let name = format!("poly_css_{prop}_{}", r2 % 97);
                if dedup.is_leaked(&name, &body) {
                    continue;
                }
                let code = format!("{head}{body}{tail}");
                out.push(RawCodeDoc {
                    lang_id: "css".to_string(),
                    goal: format!("Set CSS property {prop} to {val}."),
                    code,
                    body_parts: Some((head, body, tail)),
                    symbols: vec![prop.to_string(), val.to_string()],
                    cond,
                });
                continue;
            }

            let is_bool = matches!(fam, 5..=7);
            let goal = match fam {
                0 => format!("Return the sum of {va} and {vb}."),
                1 => format!("Return the difference {va} minus {vb}."),
                2 => format!("Return the product of {va} and {vb}."),
                3 => format!("Return the maximum of {va} and {vb}."),
                4 => format!("Return the minimum of {va} and {vb}."),
                5 => format!("Return true if {va} is greater than {vb}."),
                6 => format!("Return true if {va} is less than {vb}."),
                7 => format!("Return true if {va} equals {vb}."),
                8 => format!("Return twice {va} plus {vb}."),
                _ => format!("Return {va} plus twice {vb}."),
            };

            let (head, body, tail) = match *lang_id {
                "rust" => {
                    let rt = if is_bool { "bool" } else { "i32" };
                    let h = format!("pub fn {fn_name}({va}: i32, {vb}: i32) -> {rt} {{\n    ");
                    let b = match fam {
                        0 => format!("{va} + {vb}"),
                        1 => format!("{va} - {vb}"),
                        2 => format!("{va} * {vb}"),
                        3 => format!("if {va} > {vb} {{ {va} }} else {{ {vb} }}"),
                        4 => format!("if {va} < {vb} {{ {va} }} else {{ {vb} }}"),
                        5 => format!("{va} > {vb}"),
                        6 => format!("{va} < {vb}"),
                        7 => format!("{va} == {vb}"),
                        8 => format!("{va} * 2 + {vb}"),
                        _ => format!("{va} + {vb} * 2"),
                    };
                    (h, b, "\n}".to_string())
                }
                "python" => {
                    let rt = if is_bool { "bool" } else { "int" };
                    let h = format!("def {fn_name}({va}: int, {vb}: int) -> {rt}:\n    ");
                    let b = match fam {
                        0 => format!("return {va} + {vb}"),
                        1 => format!("return {va} - {vb}"),
                        2 => format!("return {va} * {vb}"),
                        3 => format!("return {va} if {va} > {vb} else {vb}"),
                        4 => format!("return {va} if {va} < {vb} else {vb}"),
                        5 => format!("return {va} > {vb}"),
                        6 => format!("return {va} < {vb}"),
                        7 => format!("return {va} == {vb}"),
                        8 => format!("return {va} * 2 + {vb}"),
                        _ => format!("return {va} + {vb} * 2"),
                    };
                    (h, b, "\n".to_string())
                }
                "go" => {
                    let rt = if is_bool { "bool" } else { "int" };
                    let h = format!("package main\nfunc {fn_name}({va} int, {vb} int) {rt} {{\n    ");
                    let b = match fam {
                        0 => format!("return {va} + {vb}"),
                        1 => format!("return {va} - {vb}"),
                        2 => format!("return {va} * {vb}"),
                        3 => format!("return max({va}, {vb})"),
                        4 => format!("return min({va}, {vb})"),
                        5 => format!("return {va} > {vb}"),
                        6 => format!("return {va} < {vb}"),
                        7 => format!("return {va} == {vb}"),
                        8 => format!("return {va} * 2 + {vb}"),
                        _ => format!("return {va} + {vb} * 2"),
                    };
                    (h, b, "\n}".to_string())
                }
                "typescript" => {
                    let rt = if is_bool { "boolean" } else { "number" };
                    let h = format!(
                        "export function {fn_name}({va}: number, {vb}: number): {rt} {{\n  "
                    );
                    let b = match fam {
                        0 => format!("return {va} + {vb};"),
                        1 => format!("return {va} - {vb};"),
                        2 => format!("return {va} * {vb};"),
                        3 => format!("return {va} > {vb} ? {va} : {vb};"),
                        4 => format!("return {va} < {vb} ? {va} : {vb};"),
                        5 => format!("return {va} > {vb};"),
                        6 => format!("return {va} < {vb};"),
                        7 => format!("return {va} === {vb};"),
                        8 => format!("return {va} * 2 + {vb};"),
                        _ => format!("return {va} + {vb} * 2;"),
                    };
                    (h, b, "\n}".to_string())
                }
                _ => {
                    // javascript
                    let h = format!("/* js helper */\nexport function {fn_name}({va}, {vb}) {{\n  ");
                    let b = match fam {
                        0 => format!("return {va} + {vb};"),
                        1 => format!("return {va} - {vb};"),
                        2 => format!("return {va} * {vb};"),
                        3 => format!("return {va} > {vb} ? {va} : {vb};"),
                        4 => format!("return {va} < {vb} ? {va} : {vb};"),
                        5 => format!("return {va} > {vb};"),
                        6 => format!("return {va} < {vb};"),
                        7 => format!("return {va} === {vb};"),
                        8 => format!("return {va} * 2 + {vb};"),
                        _ => format!("return {va} + {vb} * 2;"),
                    };
                    (h, b, "\n}".to_string())
                }
            };

            if dedup.is_leaked(&fn_name, &body) {
                continue;
            }
            let code = format!("{head}{body}{tail}");
            out.push(RawCodeDoc {
                lang_id: (*lang_id).to_string(),
                goal,
                code,
                body_parts: Some((head, body, tail)),
                symbols: vec![va.to_string(), vb.to_string()],
                cond,
            });
        }
    }
    out
}

#[cfg(test)]
#[allow(clippy::items_after_test_module)]
mod tests {
    use super::*;
    use neuroaxis_grounding::canonicalize_code_goal_for_lang;

    #[test]
    fn m85_canonicalize_code_goal_prefixes_all_languages() {
        let syms = vec!["flux_a".to_string(), "flux_b".to_string()];
        let expected = [
            ("rust", "Rust: "),
            ("python", "Python: "),
            ("go", "Go: "),
            ("typescript", "TypeScript: "),
            ("javascript", "JavaScript: "),
            ("html", "HTML: "),
            ("css", "CSS: "),
        ];
        for (lang, prefix) in expected {
            let out = canonicalize_code_goal_for_lang(lang, "Sum flux_a and flux_b", &syms);
            assert!(
                out.starts_with(prefix),
                "expected '{out}' to start with '{prefix}'"
            );
            assert!(out.contains("arg_0") && out.contains("arg_1"));
            // Idempotent when already prefixed
            let out2 = canonicalize_code_goal_for_lang(lang, &out, &syms);
            assert_eq!(out, out2);
        }
        let custom = canonicalize_code_goal_for_lang("zig", "Add flux_a and flux_b", &syms);
        assert!(custom.starts_with("zig: "));
    }

    #[test]
    fn m85_dedup_rejects_humaneval_and_heldout_eval_overlaps() {
        let dedup = EvalDedupIndex::from_m85_eval();
        assert_eq!(dedup.eval_task_count(), 210);
        assert!(is_humaneval_or_multiple_name("has_close_elements"));
        assert!(is_humaneval_or_multiple_name("Has-Close-Elements"));
        assert!(!is_humaneval_or_multiple_name("beacon_sum"));

        let eval_tasks = build_m85_heldout_eval_tasks();
        assert_eq!(eval_tasks.len(), 210);
        for task in &eval_tasks {
            assert!(dedup.is_leaked(&task.name, "unrelated body"));
            assert!(dedup.is_leaked("unrelated_name", &task.ref_body));
        }

        let train_docs = build_polyglot_procedural_docs(64, 85, &dedup);
        assert!(!train_docs.is_empty());
        for doc in &train_docs {
            let body = doc
                .body_parts
                .as_ref()
                .map(|(_, b, _)| b.as_str())
                .unwrap_or(doc.code.as_str());
            assert!(
                !dedup.is_leaked(&doc.goal, body),
                "leaked doc in lang={}: {}",
                doc.lang_id,
                body
            );
        }
    }

    #[test]
    fn m85_heldout_eval_suite_reference_solutions_all_pass() {
        let tasks = build_m85_heldout_eval_tasks();
        assert_eq!(tasks.len(), 210);
        let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
        for t in &tasks {
            *counts.entry(t.lang_id.as_str()).or_insert(0) += 1;
            let full = t
                .template_src
                .replace("/*HOLE:expr_body:16*/", &t.ref_body)
                .replace("<!--HOLE:expr_body:16-->", &t.ref_body);
            assert!(
                !full.contains("HOLE:"),
                "template hole not replaced for {}",
                t.name
            );
            for sub in &t.required_substrings {
                assert!(
                    full.contains(sub),
                    "reference solution missing '{sub}' for {}",
                    t.name
                );
            }
        }
        for lang in M85_LANGUAGES {
            assert_eq!(counts.get(lang).copied().unwrap_or(0), 30, "lang={lang}");
        }
    }

    #[test]
    fn m85_all_languages_hit_canonical_expr_body_alignment() {
        let dedup = EvalDedupIndex::from_m85_eval();
        let docs = build_polyglot_procedural_docs(20, 85, &dedup);
        let bpe_texts: Vec<String> = docs.iter().map(|d| d.code.clone()).collect();
        let bpe = ByteBpeTokenizer::train_from_texts(
            &bpe_texts,
            neuroaxis_grounding::BPE_DEFAULT_VOCAB_SIZE,
        );

        for d in &docs {
            let (head, body, _) = d.body_parts.as_ref().expect("body_parts");
            let head_ids = bpe.encode_with_copy_spans(head, &d.symbols);
            let body_ids = bpe.encode_with_copy_spans(body, &d.symbols);
            assert!(
                head_ids.len() >= 14,
                "train lang={} head too short ({} < 14): {:?}",
                d.lang_id,
                head_ids.len(),
                head
            );
            assert!(
                !body_ids.is_empty() && body_ids.len() <= 16,
                "train lang={} body len={} out of [1..16]: {:?}",
                d.lang_id,
                body_ids.len(),
                body
            );
        }

        for t in build_m85_heldout_eval_tasks() {
            let head = t
                .template_src
                .split("/*HOLE:")
                .next()
                .unwrap_or(&t.template_src)
                .split("<!--HOLE:")
                .next()
                .unwrap_or(&t.template_src);
            let head_ids = bpe.encode_with_copy_spans(head, &t.symbol_table);
            let body_ids = bpe.encode_with_copy_spans(&t.ref_body, &t.symbol_table);
            assert!(
                head_ids.len() >= 14,
                "eval task={} head too short ({} < 14): {:?}",
                t.name,
                head_ids.len(),
                head
            );
            assert!(
                !body_ids.is_empty() && body_ids.len() <= 16,
                "eval task={} body len={} out of [1..16]: {:?}",
                t.name,
                body_ids.len(),
                t.ref_body
            );
        }
    }

    #[test]
    fn m115_dedup_rejects_m115_and_m85_overlaps() {
        let dedup = EvalDedupIndex::from_m85_and_m115_eval();
        let m85 = build_m85_heldout_eval_tasks();
        let m115 = build_m115_heldout_eval_tasks();
        assert_eq!(m115.len(), 35);
        for t in &m85 {
            assert!(dedup.is_leaked(&t.name, "unrelated"), "missed m85 name {}", t.name);
        }
        for t in &m115 {
            assert!(dedup.is_leaked(&t.name, "unrelated"), "missed m115 name {}", t.name);
            assert!(dedup.is_leaked("fresh_unrelated_fn", &t.ref_code), "missed m115 body {}", t.name);
        }
        assert!(!dedup.is_leaked("totally_unique_helper_991", "let z = 42; z + 1"));
    }

    #[test]
    fn m115_heldout_eval_suite_reference_solutions_all_pass() {
        let cfg_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../config/code_langs.json");
        let reg = neuroaxis_grounding::CodeLangRegistry::from_json_file(&cfg_path)
            .expect("load config/code_langs.json");
        let verifier = crate::code_vocoder_pipeline::SandboxedCodeVerifier::new_from_specs(reg.specs());
        let ts = neuroaxis_grounding::default_proposal_validator(reg);
        let tasks = build_m115_heldout_eval_tasks();
        assert_eq!(tasks.len(), 35);
        for t in &tasks {
            let syn = ts
                .validate_proposal(&t.lang_id, &t.ref_code)
                .map(|s| s.is_empty())
                .unwrap_or(false);
            let ver = verifier.verify_lang_id(&t.lang_id, &t.ref_code, &t.test_harness);
            assert!(
                ver.syntax_valid && syn,
                "m115 ref {} ({}) syntax failed: {}",
                t.name,
                t.lang_id,
                ver.stderr
            );
            match t.lang_id.as_str() {
                "rust" | "python" | "typescript" | "javascript" => assert!(
                    ver.tests_passed,
                    "m115 ref {} ({}) tests failed: {} {}",
                    t.name,
                    t.lang_id,
                    ver.stdout,
                    ver.stderr
                ),
                _ => {
                    for req in &t.required_substrings {
                        assert!(
                            t.ref_code.contains(req),
                            "m115 ref {} missing required substring {:?}",
                            t.name,
                            req
                        );
                    }
                }
            }
        }
    }
}

/// Builds the 35 strictly held-out from-scratch multi-block evaluation tasks (`5/lang × 7`, `M115`).
/// ZERO pre-written AST-hole templates; disjoint from `HumanEval`/`MultiPL-E` and all 210 `M85` tasks.
pub fn build_m115_heldout_eval_tasks() -> Vec<FreeCodeEvalTask> {
    let mut tasks = Vec::with_capacity(35);
    let mut push = |name: &str,
                    lang: &str,
                    goal: &str,
                    syms: &[&str],
                    harness: &str,
                    ref_code: &str,
                    reqs: &[&str]| {
        tasks.push(FreeCodeEvalTask {
            name: name.to_string(),
            lang_id: lang.to_string(),
            goal: goal.to_string(),
            symbol_table: syms.iter().map(|s| s.to_string()).collect(),
            test_harness: harness.to_string(),
            ref_code: ref_code.to_string(),
            required_substrings: reqs.iter().map(|s| s.to_string()).collect(),
        });
    };

    // --- Rust (5 executable multi-line / multi-function tasks) ---
    push(
        "m115_rs_clamp_band",
        "rust",
        "write rust fn clamp_band(val: i32, lo: i32, hi: i32) -> i32 clamping val into [lo, hi]",
        &["clamp_band", "val", "lo", "hi"],
        "fn main() { assert_eq!(clamp_band(-5, 0, 10), 0); assert_eq!(clamp_band(4, 0, 10), 4); assert_eq!(clamp_band(25, 0, 10), 10); }",
        "pub fn clamp_band(val: i32, lo: i32, hi: i32) -> i32 {\n    if val < lo {\n        lo\n    } else if val > hi {\n        hi\n    } else {\n        val\n    }\n}",
        &["fn clamp_band"],
    );
    push(
        "m115_rs_sum_upto",
        "rust",
        "write rust fn sum_upto(n: i32) -> i32 summing integers 1 through n using a loop",
        &["sum_upto", "n", "acc"],
        "fn main() { assert_eq!(sum_upto(0), 0); assert_eq!(sum_upto(5), 15); assert_eq!(sum_upto(10), 55); }",
        "pub fn sum_upto(n: i32) -> i32 {\n    let mut acc = 0;\n    let mut k = 1;\n    while k <= n {\n        acc += k;\n        k += 1;\n    }\n    acc\n}",
        &["fn sum_upto"],
    );
    push(
        "m115_rs_pair_diff_sq",
        "rust",
        "write rust helper square_i32(x: i32) -> i32 and pair_diff_sq(a: i32, b: i32) -> i32 returning (a - b)^2",
        &["square_i32", "pair_diff_sq", "a", "b"],
        "fn main() { assert_eq!(pair_diff_sq(7, 3), 16); assert_eq!(pair_diff_sq(2, 5), 9); }",
        "fn square_i32(x: i32) -> i32 {\n    x * x\n}\n\npub fn pair_diff_sq(a: i32, b: i32) -> i32 {\n    square_i32(a - b)\n}",
        &["fn square_i32", "fn pair_diff_sq"],
    );
    push(
        "m115_rs_abs_delta",
        "rust",
        "write rust fn abs_delta(left: i32, right: i32) -> i32 returning absolute difference",
        &["abs_delta", "left", "right"],
        "fn main() { assert_eq!(abs_delta(9, 4), 5); assert_eq!(abs_delta(4, 9), 5); assert_eq!(abs_delta(-3, 2), 5); }",
        "pub fn abs_delta(left: i32, right: i32) -> i32 {\n    let d = left - right;\n    if d < 0 {\n        -d\n    } else {\n        d\n    }\n}",
        &["fn abs_delta"],
    );
    push(
        "m115_rs_weighted_step",
        "rust",
        "write rust helper scale_two(v: i32) -> i32 and weighted_step(a: i32, b: i32) -> i32 returning scale_two(a) + b",
        &["scale_two", "weighted_step", "a", "b"],
        "fn main() { assert_eq!(weighted_step(3, 4), 10); assert_eq!(weighted_step(-1, 5), 3); }",
        "fn scale_two(v: i32) -> i32 {\n    v * 2\n}\n\npub fn weighted_step(a: i32, b: i32) -> i32 {\n    scale_two(a) + b\n}",
        &["fn scale_two", "fn weighted_step"],
    );

    // --- Python (5 executable multi-line / multi-function tasks) ---
    push(
        "m115_py_clip_value",
        "python",
        "write python def clip_value(v, low, high) clamping v between low and high",
        &["clip_value", "v", "low", "high"],
        "assert clip_value(-2, 0, 5) == 0\nassert clip_value(3, 0, 5) == 3\nassert clip_value(9, 0, 5) == 5",
        "def clip_value(v, low, high):\n    if v < low:\n        return low\n    if v > high:\n        return high\n    return v",
        &["def clip_value"],
    );
    push(
        "m115_py_count_pos",
        "python",
        "write python def count_pos(items) counting strictly positive numbers in items",
        &["count_pos", "items", "total"],
        "assert count_pos([-1, 0, 2, 5, -3, 1]) == 3\nassert count_pos([]) == 0",
        "def count_pos(items):\n    total = 0\n    for x in items:\n        if x > 0:\n            total += 1\n    return total",
        &["def count_pos"],
    );
    push(
        "m115_py_norm_sum_pair",
        "python",
        "write python helper dbl_val(n) and norm_sum_pair(x, y) returning dbl_val(x) + y",
        &["dbl_val", "norm_sum_pair", "x", "y"],
        "assert norm_sum_pair(4, 3) == 11\nassert norm_sum_pair(0, 5) == 5",
        "def dbl_val(n):\n    return n * 2\n\ndef norm_sum_pair(x, y):\n    return dbl_val(x) + y",
        &["def dbl_val", "def norm_sum_pair"],
    );
    push(
        "m115_py_sum_evens",
        "python",
        "write python def sum_evens(nums) returning the sum of even numbers in nums",
        &["sum_evens", "nums", "acc"],
        "assert sum_evens([1, 2, 3, 4, 5, 6]) == 12\nassert sum_evens([1, 3]) == 0",
        "def sum_evens(nums):\n    acc = 0\n    for v in nums:\n        if v % 2 == 0:\n            acc += v\n    return acc",
        &["def sum_evens"],
    );
    push(
        "m115_py_gap_mag",
        "python",
        "write python def gap_mag(a, b) returning absolute difference between a and b",
        &["gap_mag", "a", "b"],
        "assert gap_mag(10, 3) == 7\nassert gap_mag(3, 10) == 7",
        "def gap_mag(a, b):\n    diff = a - b\n    if diff < 0:\n        return -diff\n    return diff",
        &["def gap_mag"],
    );

    // --- TypeScript (5 executable multi-line / multi-function tasks) ---
    push(
        "m115_ts_bound_num",
        "typescript",
        "write typescript function boundNum(v: number, lo: number, hi: number): number clamping v into [lo, hi]",
        &["boundNum", "v", "lo", "hi"],
        "if (boundNum(-4, 0, 8) !== 0 || boundNum(5, 0, 8) !== 5 || boundNum(20, 0, 8) !== 8) { throw new Error('fail'); }",
        "export function boundNum(v: number, lo: number, hi: number): number {\n  if (v < lo) return lo;\n  if (v > hi) return hi;\n  return v;\n}",
        &["function boundNum"],
    );
    push(
        "m115_ts_sum_range",
        "typescript",
        "write typescript function sumRange(n: number): number summing 1 to n with a for loop",
        &["sumRange", "n", "acc"],
        "if (sumRange(0) !== 0 || sumRange(4) !== 10 || sumRange(6) !== 21) { throw new Error('fail'); }",
        "export function sumRange(n: number): number {\n  let acc = 0;\n  for (let i = 1; i <= n; i++) {\n    acc += i;\n  }\n  return acc;\n}",
        &["function sumRange"],
    );
    push(
        "m115_ts_diff_sq",
        "typescript",
        "write typescript helper sqVal(x: number): number and diffSq(a: number, b: number): number",
        &["sqVal", "diffSq", "a", "b"],
        "if (diffSq(6, 2) !== 16 || diffSq(1, 4) !== 9) { throw new Error('fail'); }",
        "function sqVal(x: number): number {\n  return x * x;\n}\n\nexport function diffSq(a: number, b: number): number {\n  return sqVal(a - b);\n}",
        &["function sqVal", "function diffSq"],
    );
    push(
        "m115_ts_abs_gap",
        "typescript",
        "write typescript function absGap(x: number, y: number): number returning absolute difference",
        &["absGap", "x", "y"],
        "if (absGap(9, 2) !== 7 || absGap(2, 9) !== 7) { throw new Error('fail'); }",
        "export function absGap(x: number, y: number): number {\n  const d = x - y;\n  return d < 0 ? -d : d;\n}",
        &["function absGap"],
    );
    push(
        "m115_ts_blend_pair",
        "typescript",
        "write typescript helper twiceNum(n: number): number and blendPair(a: number, b: number): number returning twiceNum(a) + b",
        &["twiceNum", "blendPair", "a", "b"],
        "if (blendPair(3, 5) !== 11 || blendPair(0, 7) !== 7) { throw new Error('fail'); }",
        "function twiceNum(n: number): number {\n  return n * 2;\n}\n\nexport function blendPair(a: number, b: number): number {\n  return twiceNum(a) + b;\n}",
        &["function twiceNum", "function blendPair"],
    );

    // --- JavaScript (5 executable multi-line / multi-function tasks) ---
    push(
        "m115_js_clamp_val",
        "javascript",
        "write javascript function clampVal(x, lo, hi) clamping x between lo and hi",
        &["clampVal", "x", "lo", "hi"],
        "if (clampVal(-1, 0, 5) !== 0 || clampVal(3, 0, 5) !== 3 || clampVal(9, 0, 5) !== 5) { throw new Error('fail'); }",
        "function clampVal(x, lo, hi) {\n  if (x < lo) return lo;\n  if (x > hi) return hi;\n  return x;\n}",
        &["function clampVal"],
    );
    push(
        "m115_js_count_gt",
        "javascript",
        "write javascript function countGt(arr, limit) counting elements strictly greater than limit",
        &["countGt", "arr", "limit"],
        "if (countGt([1, 5, 2, 8, 3], 3) !== 2 || countGt([], 0) !== 0) { throw new Error('fail'); }",
        "function countGt(arr, limit) {\n  let count = 0;\n  for (const item of arr) {\n    if (item > limit) count += 1;\n  }\n  return count;\n}",
        &["function countGt"],
    );
    push(
        "m115_js_sq_diff",
        "javascript",
        "write javascript helper sqItem(v) and sqDiff(a, b) returning (a - b) * (a - b)",
        &["sqItem", "sqDiff", "a", "b"],
        "if (sqDiff(5, 2) !== 9 || sqDiff(2, 6) !== 16) { throw new Error('fail'); }",
        "function sqItem(v) {\n  return v * v;\n}\n\nfunction sqDiff(a, b) {\n  return sqItem(a - b);\n}",
        &["function sqItem", "function sqDiff"],
    );
    push(
        "m115_js_sum_odd",
        "javascript",
        "write javascript function sumOdd(nums) summing all odd integers in nums",
        &["sumOdd", "nums", "total"],
        "if (sumOdd([1, 2, 3, 4, 5]) !== 9 || sumOdd([2, 4]) !== 0) { throw new Error('fail'); }",
        "function sumOdd(nums) {\n  let total = 0;\n  for (const n of nums) {\n    if (n % 2 !== 0) total += n;\n  }\n  return total;\n}",
        &["function sumOdd"],
    );
    push(
        "m115_js_max_pair",
        "javascript",
        "write javascript function maxPair(a, b) returning the larger of a and b",
        &["maxPair", "a", "b"],
        "if (maxPair(3, 8) !== 8 || maxPair(10, 4) !== 10) { throw new Error('fail'); }",
        "function maxPair(a, b) {\n  if (a >= b) {\n    return a;\n  }\n  return b;\n}",
        &["function maxPair"],
    );

    // --- Go (5 tree-sitter + structural oracle tasks) ---
    push(
        "m115_go_clamp_int",
        "go",
        "write go func clampInt(v int, lo int, hi int) int clamping v into [lo, hi]",
        &["clampInt", "v", "lo", "hi"],
        "",
        "package main\n\nfunc clampInt(v int, lo int, hi int) int {\n\tif v < lo {\n\t\treturn lo\n\t}\n\tif v > hi {\n\t\treturn hi\n\t}\n\treturn v\n}",
        &["func clampInt", "if", "return"],
    );
    push(
        "m115_go_sum_to",
        "go",
        "write go func sumTo(n int) int summing 1 through n using a for loop",
        &["sumTo", "n", "acc"],
        "",
        "package main\n\nfunc sumTo(n int) int {\n\tacc := 0\n\tfor i := 1; i <= n; i++ {\n\t\tacc += i\n\t}\n\treturn acc\n}",
        &["func sumTo", "for", "return"],
    );
    push(
        "m115_go_pair_sq",
        "go",
        "write go helper sqGo(x int) int and pairSq(a int, b int) int",
        &["sqGo", "pairSq", "a", "b"],
        "",
        "package main\n\nfunc sqGo(x int) int {\n\treturn x * x\n}\n\nfunc pairSq(a int, b int) int {\n\treturn sqGo(a - b)\n}",
        &["func sqGo", "func pairSq", "return"],
    );
    push(
        "m115_go_abs_int",
        "go",
        "write go func absInt(x int) int returning absolute value",
        &["absInt", "x"],
        "",
        "package main\n\nfunc absInt(x int) int {\n\tif x < 0 {\n\t\treturn -x\n\t}\n\treturn x\n}",
        &["func absInt", "if", "return"],
    );
    push(
        "m115_go_blend_int",
        "go",
        "write go func blendInt(a int, b int) int returning a*2 + b",
        &["blendInt", "a", "b"],
        "",
        "package main\n\nfunc blendInt(a int, b int) int {\n\tscaled := a * 2\n\treturn scaled + b\n}",
        &["func blendInt", "return"],
    );

    // --- HTML (5 parse-only structural oracle tasks) ---
    push(
        "m115_html_card_box",
        "html",
        "write html section with class card_box containing heading and paragraph",
        &["card_box"],
        "",
        "<section class=\"card_box\">\n  <h2>Status</h2>\n  <p>Ready</p>\n</section>",
        &["<section", "card_box", "<h2>", "<p>", "</section>"],
    );
    push(
        "m115_html_nav_bar",
        "html",
        "write html nav with class nav_bar containing two links inside ul",
        &["nav_bar"],
        "",
        "<nav class=\"nav_bar\">\n  <ul>\n    <li><a href=\"#home\">Home</a></li>\n    <li><a href=\"#docs\">Docs</a></li>\n  </ul>\n</nav>",
        &["<nav", "nav_bar", "<ul>", "<li", "</nav>"],
    );
    push(
        "m115_html_hero_panel",
        "html",
        "write html header with class hero_panel containing h1 and button",
        &["hero_panel"],
        "",
        "<header class=\"hero_panel\">\n  <h1>Welcome</h1>\n  <button type=\"button\">Start</button>\n</header>",
        &["<header", "hero_panel", "<h1>", "<button", "</header>"],
    );
    push(
        "m115_html_info_article",
        "html",
        "write html article with id info_article containing h3 and span",
        &["info_article"],
        "",
        "<article id=\"info_article\">\n  <h3>Note</h3>\n  <span>Active</span>\n</article>",
        &["<article", "info_article", "<h3>", "<span>", "</article>"],
    );
    push(
        "m115_html_foot_meta",
        "html",
        "write html footer with class foot_meta containing small copyright text",
        &["foot_meta"],
        "",
        "<footer class=\"foot_meta\">\n  <small>Neuroaxis</small>\n</footer>",
        &["<footer", "foot_meta", "<small>", "</footer>"],
    );

    // --- CSS (5 parse-only structural oracle tasks) ---
    push(
        "m115_css_panel_card",
        "css",
        "write css rule for .panel_card with flex column display, padding, and gap",
        &["panel_card"],
        "",
        ".panel_card {\n  display: flex;\n  flex-direction: column;\n  padding: 16px;\n  gap: 8px;\n}",
        &[".panel_card", "display:", "padding:", "gap:"],
    );
    push(
        "m115_css_btn_primary",
        "css",
        "write css rule for .btn_primary with color, background, and padding",
        &["btn_primary"],
        "",
        ".btn_primary {\n  color: #ffffff;\n  background: #1d4ed8;\n  padding: 8px 16px;\n}",
        &[".btn_primary", "color:", "background:", "padding:"],
    );
    push(
        "m115_css_grid_shell",
        "css",
        "write css rule for .grid_shell with grid display, width, and gap",
        &["grid_shell"],
        "",
        ".grid_shell {\n  display: grid;\n  width: 100%;\n  gap: 12px;\n}",
        &[".grid_shell", "display:", "width:", "gap:"],
    );
    push(
        "m115_css_badge_pill",
        "css",
        "write css rule for .badge_pill with inline-block display, padding, and margin",
        &["badge_pill"],
        "",
        ".badge_pill {\n  display: inline-block;\n  padding: 4px 8px;\n  margin: 2px;\n}",
        &[".badge_pill", "display:", "padding:", "margin:"],
    );
    push(
        "m115_css_header_row",
        "css",
        "write css rule for .header_row with flex display, position relative, and overflow hidden",
        &["header_row"],
        "",
        ".header_row {\n  display: flex;\n  position: relative;\n  overflow: hidden;\n}",
        &[".header_row", "display:", "position:", "overflow:"],
    );

    tasks
}
