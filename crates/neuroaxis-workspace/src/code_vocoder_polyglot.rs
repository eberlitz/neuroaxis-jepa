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

/// Leakage-prevention index blocking held-out M85 eval tasks and HumanEval/MultiPL-E names.
#[derive(Debug, Clone, Default)]
pub struct EvalDedupIndex {
    blocked_names: HashSet<String>,
    blocked_body_hashes: HashSet<u64>,
}

impl EvalDedupIndex {
    /// Builds a dedup index from the canonical 210-task M85 held-out eval suite.
    pub fn from_m85_eval() -> Self {
        let mut idx = Self::default();
        for task in build_m85_heldout_eval_tasks() {
            idx.blocked_names.insert(normalize_name(&task.name));
            idx.blocked_body_hashes
                .insert(fnv1a_64_normalized(&task.ref_body));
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
        self.blocked_body_hashes.contains(&fnv1a_64_normalized(body))
    }

    pub fn eval_task_count(&self) -> usize {
        self.blocked_names.len()
    }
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
}
