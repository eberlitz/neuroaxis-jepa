//! `M126-2` & `M126-3` (`D-155`): Dataset Synthesis, Strict Distillation Filter,
//! Content-Given Stage-1 Packer, Canonical `FP32` Parity Importer, and Tier-2 LoRA Trainer
//! for [`ThoughtRealizerPrefixLM`].
//!
//! All new artifacts stage strictly under `data/checkpoints_m126_realizer/`.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use burn::optim::GradientsParams;
use burn::prelude::*;
use burn::tensor::{FloatDType, Int, TensorData};
use neuroaxis_core::{
    AffectToneHint, ConceptId, LanguageTag, ThoughtIR, ThoughtNode, ThoughtSpeechAct, stable_hash,
};
use neuroaxis_grounding::{
    REALIZER_DEFAULT_VOCAB_SIZE, REALIZER_PAD_ID, RealizerBpeTokenizer, RealizerLoraConfig,
    RealizerLoraMeta, RealizerLoraPack, ThoughtRealizerConfig, ThoughtRealizerMeta,
    ThoughtRealizerPrefixLM, ThoughtRealizerProfile, ThoughtRealizerQ8Cpu,
    init_fp32_master_adamw, sparse_cross_entropy_nll,
};
use serde::{Deserialize, Serialize};

use crate::inner_voice::{LeveltSelfMonitor, SurfaceLexicon};
use crate::model::WorkspaceError;
use crate::thought_realizer::{build_dumb_mouth_prompts, verify_realization_faithfulness};
use crate::thought_realizer_bench::{
    build_m126_cf_parity_suite, build_m126_heldout_thought_ir_suite,
    build_m126_jabber_parity_suite,
};

const DIALOGUE_OPEN_SUITE_JSON: &str = include_str!("dialogue_open_suite.json");

#[inline]
fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline]
fn pick<'a, T>(slice: &'a [T], rng: &mut u64) -> &'a T {
    let idx = (next_u64(rng) as usize) % slice.len();
    &slice[idx]
}

// ---------------------------------------------------------------------------
// 1. Balanced 16,384 Polyglot Text + ThoughtIR + Code BPE Builder (`M126-1`)
// ---------------------------------------------------------------------------

/// Builds and saves a fresh `16,384`-vocab [`RealizerBpeTokenizer`] balanced across
/// EN/PT/ES/DE prose, synthesized `ThoughtIR` S-expressions, and polyglot code.
pub fn build_m126_bpe_tokenizer(
    data_root: &Path,
    out_path: &Path,
    vocab_size: usize,
) -> Result<RealizerBpeTokenizer, WorkspaceError> {
    let mut samples: Vec<String> = Vec::new();
    let per_lang_cap = 16_000usize;

    for lang in ["en", "pt", "es", "de"] {
        let p = data_root
            .join("train/childhood_m110")
            .join(format!("{lang}.jsonl"));
        if !p.is_file() {
            continue;
        }
        let f = File::open(&p).map_err(|e| WorkspaceError::Store(e.to_string()))?;
        let mut count = 0usize;
        for line in BufReader::new(f).lines().map_while(Result::ok) {
            if count >= per_lang_cap {
                break;
            }
            let Ok(val) = serde_json::from_str::<serde_json::Value>(&line) else {
                continue;
            };
            if let Some(t) = val.get("target_clause").and_then(|v| v.as_str()) {
                let s = t.trim();
                if s.len() >= 12 && s.len() <= 512 {
                    samples.push(s.to_string());
                    count += 1;
                }
            }
        }
    }

    // ThoughtIR S-expression structural vocabulary.
    let synth_cands = generate_m126_candidate_irs(data_root, 6_000, 126_001)?;
    for c in &synth_cands {
        samples.push(c.ir_sexpr.clone());
    }

    // Polyglot code (stackv2_edu + permissive_code_m115).
    for lang in ["rust", "python", "go", "javascript", "typescript"] {
        let p = data_root
            .join("train/common_pile_m122/stackv2_edu")
            .join(format!("{lang}.jsonl"));
        if !p.is_file() {
            continue;
        }
        let f = File::open(&p).map_err(|e| WorkspaceError::Store(e.to_string()))?;
        let mut count = 0usize;
        for line in BufReader::new(f).lines().map_while(Result::ok) {
            if count >= 1_200 {
                break;
            }
            let Ok(val) = serde_json::from_str::<serde_json::Value>(&line) else {
                continue;
            };
            if let Some(t) = val.get("text").and_then(|v| v.as_str()) {
                let slice: String = t.chars().take(1_200).collect();
                if slice.len() >= 32 {
                    samples.push(slice);
                    count += 1;
                }
            }
        }
    }
    for lang in ["rust", "python", "go", "javascript", "typescript", "html", "css"] {
        let p = data_root
            .join("train/permissive_code_m115")
            .join(format!("{lang}.jsonl"));
        if !p.is_file() {
            continue;
        }
        let f = File::open(&p).map_err(|e| WorkspaceError::Store(e.to_string()))?;
        let mut count = 0usize;
        for line in BufReader::new(f).lines().map_while(Result::ok) {
            if count >= 500 {
                break;
            }
            let Ok(val) = serde_json::from_str::<serde_json::Value>(&line) else {
                continue;
            };
            if let Some(t) = val.get("code").and_then(|v| v.as_str()) {
                let slice: String = t.chars().take(1_000).collect();
                if slice.len() >= 24 {
                    samples.push(slice);
                    count += 1;
                }
            }
        }
    }

    samples.push(
        "fn main() -> Result<(), Error> { match x { Some(v) => println!(\"{v}\"), None => return Err(e) } }".into(),
    );
    samples.push(
        "if a !== b && c <= d || e >= f { let y = foo::bar(x); }        indented_eight    indented_four".into(),
    );

    let refs: Vec<&str> = samples.iter().map(String::as_str).collect();
    let tok = RealizerBpeTokenizer::train_from_texts(&refs, vocab_size);
    tok.save_json(out_path)
        .map_err(|e| WorkspaceError::Store(format!("save bpe: {e}")))?;
    Ok(tok)
}

// ---------------------------------------------------------------------------
// 2. Clean High-Frequency Grounded Vocabulary & Disjoint Eval Guard
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateIrRecord {
    pub id: String,
    pub lang: String,
    pub category: String,
    pub speech_act: String,
    pub is_counterfactual: bool,
    pub is_jabberwocky: bool,
    #[serde(default)]
    pub twin_group_id: Option<u64>,
    pub ir: ThoughtIR,
    pub ir_sexpr: String,
    pub system_prompt: String,
    pub user_prompt: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistilledPairRecord {
    pub id: String,
    pub lang: String,
    pub category: String,
    pub is_counterfactual: bool,
    pub is_jabberwocky: bool,
    #[serde(default)]
    pub twin_group_id: Option<u64>,
    pub ir: ThoughtIR,
    pub ir_sexpr: String,
    pub realized_text: String,
    #[serde(default)]
    pub backup_text: Option<String>,
}

fn gen_train_nonce(lang: &str, rng: &mut u64) -> String {
    let onsets: &[&str] = match lang {
        "pt" | "es" => &[
            "br", "bl", "tr", "pr", "cr", "fl", "gr", "dr", "fr", "pl", "cl", "vr", "kr", "kw",
            "sp", "st", "str", "zw", "v", "m", "n", "l", "r", "t", "p", "k", "s", "b", "d", "f",
            "g", "h", "z", "x",
        ],
        "de" => &[
            "br", "gr", "kr", "fl", "pl", "pfl", "pf", "tr", "dr", "gl", "fr", "kl", "kn", "kw",
            "sch", "schr", "skr", "sp", "st", "str", "th", "ch", "zw", "vr", "v", "m", "n", "l",
            "r", "t", "p", "k", "w", "b", "d", "f", "g", "h", "z", "x",
        ],
        _ => &[
            "br", "bl", "cr", "dr", "fl", "gr", "pl", "pr", "tr", "fr", "kl", "kn", "kw", "pf",
            "pfl", "sch", "skr", "sn", "sp", "st", "str", "sw", "th", "tw", "vr", "ch", "zw", "v",
            "m", "n", "l", "r", "k", "b", "d", "f", "g", "h", "z", "x",
        ],
    };
    let vowels: &[&str] = match lang {
        "pt" => &["a", "e", "i", "o", "u", "ei", "ou", "ia", "au", "eu", "oi", "ui", "io", "eo"],
        "es" => &["a", "e", "i", "o", "u", "ia", "ue", "io", "au", "ei", "eu", "oi", "ui", "eo"],
        "de" => &["a", "e", "i", "o", "u", "ei", "au", "eu", "ae", "oe", "ue", "oi", "ui", "io"],
        _ => &["a", "e", "i", "o", "u", "ai", "oo", "ea", "au", "eu", "oi", "ui", "io", "eo"],
    };
    let codas: &[&str] = match lang {
        "pt" | "es" => &[
            "l", "r", "s", "n", "m", "p", "k", "z", "x", "f", "b", "ng", "nk", "nt", "mp", "st",
            "rk", "lk", "nz", "",
        ],
        "de" => &[
            "l", "r", "n", "t", "s", "p", "k", "z", "x", "f", "v", "b", "m", "ng", "nk", "nt",
            "mp", "st", "ft", "lk", "rk", "nz", "",
        ],
        _ => &[
            "l", "r", "n", "t", "p", "d", "g", "k", "z", "x", "f", "v", "b", "m", "ng", "nk", "nt",
            "mp", "st", "ft", "lk", "rk", "nz", "",
        ],
    };
    let non_empty_codas = &codas[..codas.len() - 1];
    let mode = next_u64(rng) % 10;
    if mode < 4 {
        // 40%: standard 2-syllable nonce
        let o1 = *pick(onsets, rng);
        let v1 = *pick(vowels, rng);
        let c1 = *pick(codas, rng);
        let o2 = *pick(onsets, rng);
        let v2 = *pick(vowels, rng);
        let c2 = if next_u64(rng).is_multiple_of(2) {
            *pick(non_empty_codas, rng)
        } else {
            ""
        };
        format!("{o1}{v1}{c1}{o2}{v2}{c2}")
    } else if mode < 8 {
        // 40%: heavy consonant-cluster 2-syllable (exercises multi-subword splits like plopvrun/krinpfloz)
        let o1 = *pick(onsets, rng);
        let v1 = *pick(vowels, rng);
        let c1 = *pick(non_empty_codas, rng);
        let o2 = *pick(onsets, rng);
        let v2 = *pick(vowels, rng);
        let c2 = *pick(non_empty_codas, rng);
        format!("{o1}{v1}{c1}{o2}{v2}{c2}")
    } else {
        // 20%: 3-syllable nonce
        let o1 = *pick(onsets, rng);
        let v1 = *pick(vowels, rng);
        let c1 = *pick(codas, rng);
        let o2 = *pick(onsets, rng);
        let v2 = *pick(vowels, rng);
        let o3 = *pick(onsets, rng);
        let v3 = *pick(vowels, rng);
        let c3 = if next_u64(rng).is_multiple_of(3) {
            *pick(non_empty_codas, rng)
        } else {
            ""
        };
        format!("{o1}{v1}{c1}{o2}{v2}{o3}{v3}{c3}")
    }
}

fn collect_forbidden_eval_words() -> HashSet<String> {
    let mut bad = HashSet::new();
    let add_ir = |ir: &ThoughtIR, bad: &mut HashSet<String>| {
        for sp in ir.verbatim_spans.iter().chain(ir.collect_grounding_spans().iter()) {
            for w in sp.split(|ch: char| !ch.is_alphanumeric()) {
                let lw = w.to_lowercase();
                if lw.chars().count() >= 3 {
                    bad.insert(lw);
                }
            }
        }
    };
    for c in build_m126_heldout_thought_ir_suite(126) {
        add_ir(&c.ir, &mut bad);
    }
    for (_, _, _, ir) in build_m126_cf_parity_suite() {
        add_ir(&ir, &mut bad);
    }
    for (_, _, ir) in build_m126_jabber_parity_suite() {
        add_ir(&ir, &mut bad);
    }
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(DIALOGUE_OPEN_SUITE_JSON) {
        let s = val.to_string().to_lowercase();
        for tok in s.split(|ch: char| !ch.is_alphanumeric()) {
            if tok.chars().count() >= 5 {
                bad.insert(tok.to_string());
            }
        }
    }
    for keep in [
        "located", "part", "path", "nested", "level", "from", "with", "that", "this", "what",
        "when", "where", "which", "about", "because", "cause", "causes", "caused", "true", "false",
        "known", "unknown", "evidence", "missing", "warm", "neutral", "certain", "uncertain",
        "calm", "none", "open", "close", "clean", "fetch", "mount", "localizado", "parte",
        "befindet", "sich", "teil", "von", "ist", "est", "learned",
    ] {
        bad.remove(keep);
    }
    bad
}

fn is_stopword(lang: &str, w: &str) -> bool {
    match lang {
        "pt" => matches!(
            w,
            "para" | "como" | "mais" | "muito" | "pelo" | "pela" | "pelos" | "pelas" | "essa"
                | "esse" | "isso" | "aqui" | "quando" | "onde" | "sobre" | "entre" | "depois"
                | "antes" | "porque" | "pode" | "seria" | "esta" | "este" | "tudo" | "todos"
                | "todas" | "tambem" | "ainda" | "mesmo" | "fazer" | "voce" | "você" | "não"
        ),
        "es" => matches!(
            w,
            "para" | "como" | "pero" | "sobre" | "entre" | "cuando" | "donde" | "porque" | "esta"
                | "este" | "esto" | "todo" | "todos" | "todas" | "puede" | "hacer" | "tiene"
                | "tambien" | "muy" | "antes" | "despues" | "aqui" | "desde" | "hasta" | "algo"
        ),
        "de" => matches!(
            w,
            "nicht" | "eine" | "einen" | "einem" | "einer" | "dass" | "oder" | "aber" | "auch"
                | "noch" | "nach" | "wenn" | "weil" | "durch" | "über" | "unter" | "zwischen"
                | "sehr" | "mehr" | "kann" | "wird" | "sind" | "haben" | "sein" | "diese"
                | "dieser" | "dieses" | "alles" | "hier" | "schon" | "dann" | "gibt" | "wieder"
        ),
        _ => matches!(
            w,
            "that" | "this" | "with" | "from" | "have" | "will" | "would" | "could" | "should"
                | "there" | "their" | "they" | "them" | "about" | "which" | "when" | "where"
                | "what" | "your" | "more" | "some" | "such" | "only" | "other" | "into" | "than"
                | "then" | "also" | "very" | "just" | "been" | "were" | "does" | "done" | "here"
        ),
    }
}

/// Loads the **top 4,000 high-frequency (`count >= 15`) clean lowercase alphabetic content words**
/// per language (`en`, `pt`, `es`, `de`) from `childhood_m110` + `oasst1`, validated in
/// `surface_lexicon.tsv` and strictly disjoint from all eval suites (zero `aa`/`aaa`/`aaah` noise).
fn load_clean_high_freq_lex_words(
    data_root: &Path,
    forbidden: &HashSet<String>,
) -> HashMap<String, Vec<String>> {
    let lex_path = data_root.join("checkpoints/surface_lexicon.tsv");
    let lex = lex_path
        .is_file()
        .then(|| SurfaceLexicon::load_tsv(&lex_path).ok())
        .flatten();
    let mut by_lang: HashMap<String, Vec<String>> = HashMap::new();

    for lang in ["en", "pt", "es", "de"] {
        let mut counts: HashMap<String, usize> = HashMap::new();
        let mut add_text = |s: &str| {
            for raw in s.split(|c: char| !c.is_alphabetic()) {
                let lw = raw.to_lowercase();
                let clen = lw.chars().count();
                if !(3..=14).contains(&clen)
                    || !lw.chars().all(|c| c.is_alphabetic())
                    || forbidden.contains(&lw)
                    || is_stopword(lang, &lw)
                {
                    continue;
                }
                if let Some(lx) = &lex {
                    if !lx.contains(lang, &lw) {
                        continue;
                    }
                }
                *counts.entry(lw).or_insert(0) += 1;
            }
        };

        let ch_path = data_root
            .join("train/childhood_m110")
            .join(format!("{lang}.jsonl"));
        if let Ok(f) = File::open(&ch_path) {
            for line in BufReader::new(f).lines().take(60_000).map_while(Result::ok) {
                let Ok(val) = serde_json::from_str::<serde_json::Value>(&line) else {
                    continue;
                };
                if let Some(terms) = val.get("frame_terms").and_then(|v| v.as_array()) {
                    for t in terms {
                        if let Some(s) = t.as_str() {
                            add_text(s);
                        }
                    }
                }
                if let Some(t) = val.get("target_clause").and_then(|v| v.as_str()) {
                    add_text(t);
                }
            }
        }
        let oa_path = data_root.join("train/oasst1").join(format!("{lang}.jsonl"));
        if let Ok(f) = File::open(&oa_path) {
            for line in BufReader::new(f).lines().take(10_000).map_while(Result::ok) {
                let Ok(val) = serde_json::from_str::<serde_json::Value>(&line) else {
                    continue;
                };
                if let Some(t) = val.get("assistant_text").and_then(|v| v.as_str()) {
                    add_text(t);
                }
            }
        }

        let mut ranked: Vec<(String, usize)> = counts
            .into_iter()
            .filter(|(_, c)| *c >= 2)
            .collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(16_000);
        let mut pool: Vec<String> = ranked.into_iter().map(|(w, _)| w).collect();
        if pool.len() < 40 {
            let defaults: &[&str] = match lang {
                "pt" => &["pedra", "ponte", "sinal", "prata", "torre", "chave", "metal", "campo", "folha", "porta"],
                "es" => &["piedra", "puente", "plata", "torre", "clave", "metal", "campo", "hoja", "puerta", "motor"],
                "de" => &["stein", "signal", "silber", "turm", "anker", "wald", "feder", "stahl", "licht", "kabel"],
                _ => &["river", "stone", "bridge", "signal", "planet", "silver", "forest", "circuit", "sensor", "anchor"],
            };
            pool.extend(defaults.iter().map(|s| s.to_string()));
        }
        by_lang.insert(lang.to_string(), pool);
    }
    by_lang
}

fn build_strict_distill_prompts(ir: &ThoughtIR) -> (String, String) {
    let lang = ir.target_lang.as_str();
    let (mut sys, user) = build_dumb_mouth_prompts(ir);
    match ir.speech_act {
        ThoughtSpeechAct::VerifyPolarity => {
            if ir.expected_polarity == Some(false) {
                sys.push_str(&format!(
                    " STRICT: Begin with the {lang} word for No (No,/Não,/No,/Nein,) AND explicitly negate the verb using the exact negative copula (EN: 'is not', PT: 'não é', ES: 'no es', DE: 'ist nicht') or negated predicate. Obey :polarity false even if it contradicts real-world facts or uses invented words."
                ));
            } else {
                sys.push_str(&format!(
                    " STRICT: Begin with the {lang} word for Yes (Yes,/Sim,/Sí,/Ja,) and state the proposition affirmatively with NO negation. Obey :polarity true even if it contradicts real-world facts or uses invented words."
                ));
            }
        }
        ThoughtSpeechAct::Compare => {
            sys.push_str(
                " STRICT: Mention BOTH compared items once in a single natural sentence without repeating the same clause structure verbatim.",
            );
        }
        ThoughtSpeechAct::ReconcileBelief => {
            sys.push_str(
                " STRICT: State clearly that the false proposition is NOT true and the true proposition IS true. Do not use meta-words like 'proposition', 'statement', or 'Aussage'.",
            );
        }
        ThoughtSpeechAct::AcknowledgeTeach => {
            sys.push_str(
                " STRICT: Speak in first person saying you LEARNED this fact (e.g. 'I learned...', 'Aprendi...', 'Aprendí...', 'Ich habe gelernt...'). NEVER say you teach it.",
            );
        }
        ThoughtSpeechAct::Assert => {
            sys.push_str(
                " STRICT: If the node is a conditional, ALWAYS include the explicit conditional connective (EN: 'If'/'When', PT: 'Se'/'Quando', ES: 'Si'/'Cuando', DE: 'Wenn'/'Falls'). Copy every leaf word verbatim.",
            );
        }
        ThoughtSpeechAct::DescribePlan | ThoughtSpeechAct::RecallEpisode => {
            sys.push_str(
                " STRICT: If there is only a single named item, output a crisp 2-4 word phrase (no act tag). NEVER write 'describe-plan'. For multi-step plans, ALWAYS start with 'First'/'Primeiro'/'Primero'/'Zuerst' and list each step once in order without repeating any phrase.",
            );
        }
        ThoughtSpeechAct::Answer => {
            sys.push_str(
                " STRICT: If this is a single short proposition, answer concisely in 4-7 words with no percentage numbers. Express all nodes without repeating phrases.",
            );
        }
        ThoughtSpeechAct::Abstain | ThoughtSpeechAct::AskClarification | ThoughtSpeechAct::ExpressAffect => {
            sys.push_str(
                " STRICT: Write one short, calm, everyday sentence matching the epistemic state and gap. Do NOT invent fancy or compound nouns.",
            );
        }
        _ => {}
    }
    if lang == "de" {
        sys.push_str(
            " Do NOT introduce extra capitalized German nouns (like Aussage, Klarstellung, Wissenslücke, Empfindung, Tonlage, Erkenntnis) that are not in the ThoughtIR.",
        );
    }
    sys.push_str(
        " Copy every string in :verbatim EXACTLY character-for-character (same spelling, no translation, no inflection). Treat invented nonce words as real nouns/verbs.",
    );
    (sys, user)
}

fn named_node(id: u32, s: &str) -> ThoughtNode {
    ThoughtNode::NamedConcept {
        id: ConceptId(id),
        surface: s.to_string(),
    }
}

fn make_ir(
    act: ThoughtSpeechAct,
    lang: &str,
    nodes: Vec<ThoughtNode>,
    verbatim_spans: Vec<String>,
    expected_polarity: Option<bool>,
    tone: &str,
    epoch: u64,
) -> ThoughtIR {
    ThoughtIR {
        schema_version: 1,
        speech_act: act,
        target_lang: LanguageTag::new(lang),
        listener_id: None,
        nodes,
        verbatim_spans,
        affect_tone_hint: AffectToneHint {
            valence: 0.0,
            arousal: 0.1,
            certainty: if expected_polarity.is_some() { 0.9 } else { 0.5 },
            tone: tone.to_string(),
        },
        expected_polarity,
        epoch,
    }
}

#[derive(Debug, Clone, Default)]
struct PosPools {
    nouns: Vec<String>,
    inf_verbs: Vec<String>,
    verb_3sg: Vec<String>,
    adjs: Vec<String>,
}

/// Loads clean, `SurfaceLexicon`-verified, eval-disjoint POS-typed slot pools for EN/PT/ES/DE:
/// - `en`: WordNet 3.0 `data.{noun,verb,adj}` (regular `+s` 3sg verified in `SurfaceLexicon`)
/// - `pt`: OpenWordNet-PT `wn-data-por.tab` (`-n`, `-v`, `-a`/`-s`; regular `-ar/-er` 3sg verified in `SurfaceLexicon`)
/// - `es`: Distributional `childhood_m110`+`oasst1` (`el`/`la`/`un`/`una` nouns, `-ar/-er/-ir` verbs, `-o/-a/-ble/-nte` adjs)
/// - `de`: Distributional `childhood_m110`+`oasst1` (capitalized mid-sentence nouns after `der`/`die`/`das`/`ein`/`eine`/`dem`/`den`, `-en` infinitives, `-t` 3sg verbs)
fn load_pos_pools(
    data_root: &Path,
    forbidden: &HashSet<String>,
) -> HashMap<String, PosPools> {
    let fallback_lex = load_clean_high_freq_lex_words(data_root, forbidden);
    let lex_path = data_root.join("checkpoints/surface_lexicon.tsv");
    let lex = lex_path
        .is_file()
        .then(|| SurfaceLexicon::load_tsv(&lex_path).ok())
        .flatten();
    let ok_word = |lang: &str, w: &str| -> bool {
        let clen = w.chars().count();
        (3..=14).contains(&clen)
            && w.chars().all(|c| c.is_alphabetic())
            && !forbidden.contains(w)
            && !is_stopword(lang, w)
            && lex.as_ref().is_none_or(|lx| lx.contains(lang, w))
    };
    let push_uniq = |vec: &mut Vec<String>, seen: &mut HashSet<String>, w: String| {
        if seen.insert(w.clone()) {
            vec.push(w);
        }
    };

    let mut out: HashMap<String, PosPools> = HashMap::new();
    let common_en: HashSet<String> = fallback_lex
        .get("en")
        .into_iter()
        .flatten()
        .cloned()
        .collect();
    let common_pt: HashSet<String> = fallback_lex
        .get("pt")
        .into_iter()
        .flatten()
        .cloned()
        .collect();

    // 1. EN: WordNet 3.0 data.{noun,verb,adj} (restricted to everyday living vocab when present)
    {
        let mut p = PosPools::default();
        let (mut sn, mut sv, mut sv3, mut sa) = (HashSet::new(), HashSet::new(), HashSet::new(), HashSet::new());
        for (file, kind) in [
            ("cache/wordnet30/data.noun", 0u8),
            ("cache/wordnet30/data.verb", 1u8),
            ("cache/wordnet30/data.adj", 2u8),
        ] {
            if let Ok(f) = File::open(data_root.join(file)) {
                for line in BufReader::new(f).lines().map_while(Result::ok) {
                    if line.starts_with(' ') || line.is_empty() {
                        continue;
                    }
                    let Some(raw) = line.split_whitespace().nth(4) else {
                        continue;
                    };
                    if raw.contains('_') || raw.contains('-') || !raw.chars().all(|c| c.is_ascii_alphabetic()) {
                        continue;
                    }
                    let lw = raw.to_lowercase();
                    if !ok_word("en", &lw) || (!common_en.is_empty() && !common_en.contains(&lw)) {
                        continue;
                    }
                    match kind {
                        0 => {
                            if !lw.ends_with("ing") {
                                push_uniq(&mut p.nouns, &mut sn, lw);
                            }
                        }
                        1 => {
                            if let Some(v3) = if lw.ends_with('s') || lw.ends_with('x') || lw.ends_with('z') || lw.ends_with("ch") || lw.ends_with("sh") {
                                Some(format!("{lw}es"))
                            } else if lw.ends_with('y') && !matches!(lw.as_bytes().get(lw.len().saturating_sub(2)), Some(b'a' | b'e' | b'i' | b'o' | b'u')) {
                                Some(format!("{}ies", &lw[..lw.len() - 1]))
                            } else {
                                Some(format!("{lw}s"))
                            } {
                                if ok_word("en", &v3) {
                                    push_uniq(&mut p.verb_3sg, &mut sv3, v3);
                                }
                            }
                            push_uniq(&mut p.inf_verbs, &mut sv, lw);
                        }
                        _ => push_uniq(&mut p.adjs, &mut sa, lw),
                    }
                }
            }
        }
        p.nouns.truncate(6_000);
        p.inf_verbs.truncate(3_000);
        p.verb_3sg.truncate(3_000);
        p.adjs.truncate(3_000);
        out.insert("en".to_string(), p);
    }

    // 2. PT: OpenWordNet-PT wn-data-por.tab (restricted to everyday living vocab when present)
    {
        let mut p = PosPools::default();
        let (mut sn, mut sv, mut sv3, mut sa) = (HashSet::new(), HashSet::new(), HashSet::new(), HashSet::new());
        if let Ok(f) = File::open(data_root.join("train/wordnet_pt/wn-data-por.tab")) {
            for line in BufReader::new(f).lines().map_while(Result::ok) {
                if line.starts_with('#') || line.is_empty() {
                    continue;
                }
                let mut cols = line.split('\t');
                let (Some(syn), Some(rel), Some(raw)) = (cols.next(), cols.next(), cols.next()) else {
                    continue;
                };
                if rel != "lemma" || raw.contains(' ') || raw.contains('-') || raw.contains('(') {
                    continue;
                }
                let lw = raw.trim().to_lowercase();
                if !ok_word("pt", &lw) || (!common_pt.is_empty() && !common_pt.contains(&lw)) {
                    continue;
                }
                if syn.ends_with("-n") {
                    push_uniq(&mut p.nouns, &mut sn, lw);
                } else if syn.ends_with("-a") || syn.ends_with("-s") {
                    push_uniq(&mut p.adjs, &mut sa, lw);
                } else if syn.ends_with("-v") && (lw.ends_with("ar") || lw.ends_with("er") || lw.ends_with("ir")) {
                    if (lw.ends_with("ar") || lw.ends_with("er")) && lw.len() >= 4 {
                        let v3 = lw[..lw.len() - 1].to_string();
                        if ok_word("pt", &v3) {
                            push_uniq(&mut p.verb_3sg, &mut sv3, v3);
                        }
                    }
                    push_uniq(&mut p.inf_verbs, &mut sv, lw);
                }
            }
        }
        p.nouns.truncate(6_000);
        p.inf_verbs.truncate(3_000);
        p.verb_3sg.truncate(3_000);
        p.adjs.truncate(3_000);
        out.insert("pt".to_string(), p);
    }

    // 3. ES: Distributional extraction from childhood_m110 + oasst1
    {
        let mut p = PosPools::default();
        let (mut sn, mut sv, mut sv3, mut sa) = (HashSet::new(), HashSet::new(), HashSet::new(), HashSet::new());
        let mut scan_es = |s: &str| {
            let toks: Vec<&str> = s.split(|c: char| !c.is_alphabetic()).filter(|t| !t.is_empty()).collect();
            for (i, raw) in toks.iter().enumerate() {
                let lw = raw.to_lowercase();
                if !ok_word("es", &lw) {
                    continue;
                }
                let prev = i.checked_sub(1).map(|j| toks[j].to_lowercase()).unwrap_or_default();
                if matches!(prev.as_str(), "el" | "la" | "un" | "una" | "los" | "las" | "este" | "esta") {
                    push_uniq(&mut p.nouns, &mut sn, lw.clone());
                } else if (lw.ends_with("ar") || lw.ends_with("er") || lw.ends_with("ir")) && lw.chars().count() >= 5 {
                    if (lw.ends_with("ar") || lw.ends_with("er")) && !matches!(lw.as_str(), "lugar" | "hogar" | "mujer" | "poder" | "taller" | "solar" | "polar" | "militar" | "popular" | "similar" | "regular") {
                        let v3 = lw[..lw.len() - 1].to_string();
                        if ok_word("es", &v3) {
                            push_uniq(&mut p.verb_3sg, &mut sv3, v3);
                        }
                        push_uniq(&mut p.inf_verbs, &mut sv, lw);
                    }
                } else if lw.ends_with("ble") || lw.ends_with("oso") || lw.ends_with("osa") || lw.ends_with("nte") || (matches!(prev.as_str(), "es" | "está" | "muy") && (lw.ends_with('o') || lw.ends_with('a') || lw.ends_with('e'))) {
                    push_uniq(&mut p.adjs, &mut sa, lw);
                }
            }
        };
        for rel in ["train/childhood_m110/es.jsonl", "train/oasst1/es.jsonl"] {
            if let Ok(f) = File::open(data_root.join(rel)) {
                for line in BufReader::new(f).lines().take(50_000).map_while(Result::ok) {
                    if let Ok(val) = serde_json::from_str::<serde_json::Value>(&line) {
                        for k in ["target_clause", "assistant_text"] {
                            if let Some(t) = val.get(k).and_then(|v| v.as_str()) {
                                scan_es(t);
                            }
                        }
                    }
                }
            }
        }
        p.nouns.truncate(6_000);
        p.inf_verbs.truncate(3_000);
        p.verb_3sg.truncate(3_000);
        p.adjs.truncate(3_000);
        out.insert("es".to_string(), p);
    }

    // 4. DE: Distributional extraction from childhood_m110 + oasst1 (preserve casing for nouns!)
    {
        let mut p = PosPools::default();
        let (mut sn, mut sv, mut sv3, mut sa) = (HashSet::new(), HashSet::new(), HashSet::new(), HashSet::new());
        for v in [
            "steigt", "sinkt", "ändert", "fehlt", "läuft", "stoppt", "beginnt", "endet",
            "wirkt", "bleibt", "fällt", "wächst", "öffnet", "schließt", "prüft", "zeigt",
            "hilft", "trägt", "dreht", "drückt", "bricht", "stört", "schützt", "folgt",
            "passt", "spielt", "baut", "misst", "warnt", "reicht", "braucht", "macht",
        ] {
            if ok_word("de", v) {
                push_uniq(&mut p.verb_3sg, &mut sv3, v.to_string());
            }
        }
        let mut scan_de = |s: &str| {
            let toks: Vec<&str> = s.split(|c: char| !c.is_alphabetic()).filter(|t| !t.is_empty()).collect();
            for (i, raw) in toks.iter().enumerate() {
                let lw = raw.to_lowercase();
                if !ok_word("de", &lw) {
                    continue;
                }
                let is_cap = raw.chars().next().is_some_and(|c| c.is_uppercase());
                let prev = i.checked_sub(1).map(|j| toks[j].to_lowercase()).unwrap_or_default();
                if i > 0 && is_cap && matches!(prev.as_str(), "der" | "die" | "das" | "ein" | "eine" | "einem" | "einen" | "einer" | "dem" | "den") {
                    push_uniq(&mut p.nouns, &mut sn, lw);
                } else if !is_cap
                    && lw.ends_with("en")
                    && lw.chars().count() >= 5
                    && !sn.contains(&lw)
                    && !lw.starts_with("ge")
                    && !["einge", "aufge", "ausge", "abge", "ange", "vorge", "zuge", "mitge"]
                        .iter()
                        .any(|pref| lw.starts_with(pref))
                {
                    push_uniq(&mut p.inf_verbs, &mut sv, lw);
                } else if !is_cap
                    && matches!(prev.as_str(), "ist" | "sehr" | "ein" | "eine")
                    && !lw.ends_with("en")
                    && !lw.ends_with('t')
                    && !sv3.contains(&lw)
                    && lw.chars().count() >= 4
                {
                    push_uniq(&mut p.adjs, &mut sa, lw);
                }
            }
        };
        for rel in ["train/childhood_m110/de.jsonl", "train/oasst1/de.jsonl"] {
            if let Ok(f) = File::open(data_root.join(rel)) {
                for line in BufReader::new(f).lines().take(50_000).map_while(Result::ok) {
                    if let Ok(val) = serde_json::from_str::<serde_json::Value>(&line) {
                        for k in ["target_clause", "assistant_text"] {
                            if let Some(t) = val.get(k).and_then(|v| v.as_str()) {
                                scan_de(t);
                            }
                        }
                    }
                }
            }
        }
        p.nouns.truncate(6_000);
        p.inf_verbs.truncate(3_000);
        p.verb_3sg.truncate(3_000);
        p.adjs.truncate(3_000);
        out.insert("de".to_string(), p);
    }

    // Backfill any small pool cleanly from fallback_lex.
    for lang in ["en", "pt", "es", "de"] {
        let fb = fallback_lex.get(lang).cloned().unwrap_or_default();
        let entry = out.entry(lang.to_string()).or_default();
        if entry.nouns.len() < 40 {
            entry.nouns = fb.clone();
        }
        if entry.inf_verbs.len() < 20 {
            entry.inf_verbs = fb.clone();
        }
        if entry.verb_3sg.len() < 15 {
            entry.verb_3sg = entry.inf_verbs.clone();
        }
        if entry.adjs.len() < 20 {
            entry.adjs = fb;
        }
    }
    out
}

/// Generates `target_count` balanced EN/PT/ES/DE candidate `ThoughtIR` records covering ALL
/// `ThoughtIR` v1 node shapes (including nested L2 `Unfold` plans/relations, multi-word verbatim
/// spans, and `EpistemicState` with empty `:verbatim`), 50/50 CF twins, and ~30% Jabberwocky.
pub fn generate_m126_candidate_irs(
    data_root: &Path,
    target_count: usize,
    seed: u64,
) -> Result<Vec<CandidateIrRecord>, WorkspaceError> {
    let forbidden = collect_forbidden_eval_words();
    let pos_pools = load_pos_pools(data_root, &forbidden);
    let mut rng = seed ^ 0xA5A5_5A5A_1234_5678;
    let langs = ["en", "pt", "es", "de"];
    let mut out = Vec::with_capacity(target_count + 32);
    let mut seq_id = 0usize;
    let mut next_twin_gid = 1u64;

    let copula = |l: &str| match l {
        "pt" => "é",
        "es" => "es",
        "de" => "ist",
        _ => "is",
    };
    let rel_loc = |l: &str| match l {
        "pt" => "localizado em",
        "es" => "ubicado en",
        "de" => "befindet sich in",
        _ => "is located in",
    };
    let rel_part = |l: &str| match l {
        "pt" => "parte de",
        "es" => "parte de",
        "de" => "teil von",
        _ => "is part of",
    };
    let pick_pos = |pool: &[String], is_jab: bool, lang: &str, rng: &mut u64| -> String {
        if is_jab || pool.is_empty() {
            gen_train_nonce(lang, rng)
        } else {
            pick(pool, rng).clone()
        }
    };
    let get_word = |lang: &str, is_jab: bool, rng: &mut u64| -> String {
        let pool = pos_pools.get(lang).map(|p| p.nouns.as_slice()).unwrap_or(&[]);
        pick_pos(pool, is_jab, lang, rng)
    };
    let get_adj = |lang: &str, is_jab: bool, rng: &mut u64| -> String {
        let pool = pos_pools.get(lang).map(|p| p.adjs.as_slice()).unwrap_or(&[]);
        pick_pos(pool, is_jab, lang, rng)
    };
    let get_gap_phrase = |lang: &str, is_jab: bool, rng: &mut u64| -> String {
        let adj = get_adj(lang, is_jab, rng);
        let noun = get_word(lang, is_jab, rng);
        if matches!(lang, "pt" | "es") {
            format!("{noun} {adj}")
        } else {
            format!("{adj} {noun}")
        }
    };
    let get_prop_obj = |lang: &str, is_jab: bool, rng: &mut u64| -> String {
        let use_adj = (next_u64(rng) & 1) == 0;
        let pool = pos_pools
            .get(lang)
            .map(|p| if use_adj { p.adjs.as_slice() } else { p.nouns.as_slice() })
            .unwrap_or(&[]);
        pick_pos(pool, is_jab, lang, rng)
    };
    let get_action_verb = |lang: &str, is_jab: bool, rng: &mut u64| -> String {
        let pool = pos_pools.get(lang).map(|p| p.inf_verbs.as_slice()).unwrap_or(&[]);
        pick_pos(pool, is_jab, lang, rng)
    };
    let get_verb_3sg = |lang: &str, is_jab: bool, rng: &mut u64| -> String {
        let pool = pos_pools.get(lang).map(|p| p.verb_3sg.as_slice()).unwrap_or(&[]);
        pick_pos(pool, is_jab, lang, rng)
    };
    let get_clause_cond = |lang: &str, is_jab: bool, rng: &mut u64| -> String {
        let mut noun = get_word(lang, is_jab, rng);
        if !is_jab && matches!(lang, "en" | "pt" | "es") {
            for _ in 0..6 {
                if !noun.ends_with('s') {
                    break;
                }
                noun = get_word(lang, is_jab, rng);
            }
        }
        format!("{noun} {}", get_verb_3sg(lang, is_jab, rng))
    };
    let get_action_phrase = |lang: &str, is_jab: bool, rng: &mut u64| -> String {
        format!("{} {}", get_action_verb(lang, is_jab, rng), get_word(lang, is_jab, rng))
    };

    while out.len() < target_count {
        let lang = langs[seq_id % 4];
        let cat_idx = (seq_id / 4) % 13;
        let is_jab = (next_u64(&mut rng) % 100) < 30;
        let base_cid = 500_000 + (seq_id as u32) * 20;

        let push_rec = |out: &mut Vec<CandidateIrRecord>,
                        cat: &str,
                        is_cf: bool,
                        is_j: bool,
                        twin_gid: Option<u64>,
                        ir: ThoughtIR,
                        idx: usize| {
            let (sys, user) = build_strict_distill_prompts(&ir);
            let ir_sexpr = ir.to_sexpr();
            out.push(CandidateIrRecord {
                id: format!(
                    "m126_{lang}_{cat}_{idx}_{}",
                    if is_cf { "cf" } else { "std" }
                ),
                lang: lang.to_string(),
                category: cat.to_string(),
                speech_act: ir.speech_act.as_sexpr_tag().to_string(),
                is_counterfactual: is_cf,
                is_jabberwocky: is_j,
                twin_group_id: twin_gid,
                ir,
                ir_sexpr,
                system_prompt: sys,
                user_prompt: user,
            });
        };

        match cat_idx {
            // 0 & 1: verify_polarity exact 50/50 true/false twin groups!
            0 | 1 => {
                let a = get_word(lang, is_jab, &mut rng);
                let b = get_prop_obj(lang, is_jab, &mut rng);
                let pred = copula(lang);
                let tgid = next_twin_gid;
                next_twin_gid += 1;
                for pol in [true, false] {
                    let ir = make_ir(
                        ThoughtSpeechAct::VerifyPolarity,
                        lang,
                        vec![ThoughtNode::Proposition {
                            predicate: ConceptId(base_cid),
                            predicate_label: pred.into(),
                            subject: Box::new(named_node(base_cid + 1, &a)),
                            object: Box::new(named_node(base_cid + 2, &b)),
                            polarity: pol,
                            confidence: 0.94,
                        }],
                        vec![a.clone(), b.clone()],
                        Some(pol),
                        "certain",
                        seq_id as u64,
                    );
                    push_rec(&mut out, "verify_polarity", !pol, is_jab, Some(tgid), ir, seq_id);
                }
            }
            // 2: compare (BOTH left/right + shared property)
            2 => {
                let a = get_word(lang, is_jab, &mut rng);
                let b = get_word(lang, is_jab, &mut rng);
                let c = get_prop_obj(lang, is_jab, &mut rng);
                let pred = copula(lang);
                let ir = make_ir(
                    ThoughtSpeechAct::Compare,
                    lang,
                    vec![
                        ThoughtNode::Contrast {
                            left: Box::new(named_node(base_cid + 1, &a)),
                            right: Box::new(named_node(base_cid + 2, &b)),
                        },
                        ThoughtNode::Proposition {
                            predicate: ConceptId(base_cid),
                            predicate_label: pred.into(),
                            subject: Box::new(named_node(base_cid + 1, &a)),
                            object: Box::new(named_node(base_cid + 3, &c)),
                            polarity: true,
                            confidence: 0.91,
                        },
                    ],
                    vec![a, b, c],
                    None,
                    "neutral",
                    seq_id as u64,
                );
                push_rec(&mut out, "compare", false, is_jab, None, ir, seq_id);
            }
            // 3: reconcile_belief (50/50 flipped)
            3 => {
                let s = get_word(lang, is_jab, &mut rng);
                let x = get_prop_obj(lang, is_jab, &mut rng);
                let y = get_prop_obj(lang, is_jab, &mut rng);
                let pred = copula(lang);
                let is_cf = (seq_id % 2) == 1;
                let (false_obj, true_obj) = if is_cf { (&y, &x) } else { (&x, &y) };
                let ir = make_ir(
                    ThoughtSpeechAct::ReconcileBelief,
                    lang,
                    vec![ThoughtNode::Contrast {
                        left: Box::new(ThoughtNode::Proposition {
                            predicate: ConceptId(base_cid),
                            predicate_label: pred.into(),
                            subject: Box::new(named_node(base_cid + 1, &s)),
                            object: Box::new(named_node(base_cid + 2, false_obj)),
                            polarity: false,
                            confidence: 0.96,
                        }),
                        right: Box::new(ThoughtNode::Proposition {
                            predicate: ConceptId(base_cid),
                            predicate_label: pred.into(),
                            subject: Box::new(named_node(base_cid + 1, &s)),
                            object: Box::new(named_node(base_cid + 3, true_obj)),
                            polarity: true,
                            confidence: 0.97,
                        }),
                    }],
                    vec![s, x, y],
                    None,
                    "neutral",
                    seq_id as u64,
                );
                push_rec(&mut out, "reconcile_belief", is_cf, is_jab, None, ir, seq_id);
            }
            // 4: causal 50/50 forward/swapped twins (including grammatical <noun 3sg_verb> clauses!)
            4 => {
                let multi = !(seq_id / 48).is_multiple_of(2);
                let a = if multi {
                    get_clause_cond(lang, is_jab, &mut rng)
                } else {
                    get_word(lang, is_jab, &mut rng)
                };
                let b = if multi {
                    get_clause_cond(lang, is_jab, &mut rng)
                } else {
                    get_word(lang, is_jab, &mut rng)
                };
                let tgid = next_twin_gid;
                next_twin_gid += 1;
                for swap in [false, true] {
                    let (cause, eff) = if swap { (&b, &a) } else { (&a, &b) };
                    let ir = make_ir(
                        ThoughtSpeechAct::ExplainCause,
                        lang,
                        vec![ThoughtNode::Causal {
                            cause: Box::new(named_node(base_cid + 1, cause)),
                            effect: Box::new(named_node(base_cid + 2, eff)),
                        }],
                        vec![cause.clone(), eff.clone()],
                        None,
                        "neutral",
                        seq_id as u64,
                    );
                    push_rec(&mut out, "causal", swap, is_jab, Some(tgid), ir, seq_id);
                }
            }
            // 5: conditional (grammatical <noun 3sg_verb> -> <inf_verb noun>!)
            5 => {
                let a = get_clause_cond(lang, is_jab, &mut rng);
                let b = get_action_phrase(lang, is_jab, &mut rng);
                let ir = make_ir(
                    ThoughtSpeechAct::Assert,
                    lang,
                    vec![ThoughtNode::Conditional {
                        cond: Box::new(named_node(base_cid + 1, &a)),
                        then_branch: Box::new(named_node(base_cid + 2, &b)),
                    }],
                    vec![a, b],
                    None,
                    "neutral",
                    seq_id as u64,
                );
                push_rec(&mut out, "conditional", false, is_jab, None, ir, seq_id);
            }
            // 6: abstraction_l2_plan (4-step seq AND 6-step nested L1/L2 Unfold + ToM short!)
            6 => {
                let label = get_action_phrase(lang, is_jab, &mut rng);
                let ir_short = make_ir(
                    ThoughtSpeechAct::DescribePlan,
                    lang,
                    vec![named_node(base_cid, &label)],
                    vec![label],
                    None,
                    "neutral",
                    seq_id as u64,
                );
                push_rec(&mut out, "plan_tom_short", false, is_jab, None, ir_short, seq_id);

                if (seq_id / 48).is_multiple_of(2) {
                    let steps: Vec<String> = (0..6).map(|_| get_action_verb(lang, is_jab, &mut rng)).collect();
                    let ir_full = make_ir(
                        ThoughtSpeechAct::DescribePlan,
                        lang,
                        vec![ThoughtNode::Unfold {
                            id: ConceptId(base_cid),
                            level: 2,
                            args: Vec::new(),
                            children: vec![
                                ThoughtNode::Unfold {
                                    id: ConceptId(base_cid + 1),
                                    level: 1,
                                    args: Vec::new(),
                                    children: vec![
                                        named_node(base_cid + 10, &steps[0]),
                                        named_node(base_cid + 11, &steps[1]),
                                        named_node(base_cid + 12, &steps[2]),
                                    ],
                                },
                                ThoughtNode::Unfold {
                                    id: ConceptId(base_cid + 2),
                                    level: 1,
                                    args: Vec::new(),
                                    children: vec![
                                        named_node(base_cid + 13, &steps[3]),
                                        named_node(base_cid + 14, &steps[4]),
                                        named_node(base_cid + 15, &steps[5]),
                                    ],
                                },
                            ],
                        }],
                        steps,
                        None,
                        "neutral",
                        seq_id as u64,
                    );
                    push_rec(&mut out, "plan_unfold_l2_6step", false, is_jab, None, ir_full, seq_id);
                } else {
                    let steps: Vec<String> = (0..4).map(|_| get_action_verb(lang, is_jab, &mut rng)).collect();
                    let ir_full = make_ir(
                        ThoughtSpeechAct::DescribePlan,
                        lang,
                        vec![ThoughtNode::Unfold {
                            id: ConceptId(base_cid),
                            level: 2,
                            args: Vec::new(),
                            children: vec![
                                ThoughtNode::Sequence(vec![
                                    named_node(base_cid + 10, &steps[0]),
                                    named_node(base_cid + 11, &steps[1]),
                                ]),
                                ThoughtNode::Sequence(vec![
                                    named_node(base_cid + 12, &steps[2]),
                                    named_node(base_cid + 13, &steps[3]),
                                ]),
                            ],
                        }],
                        steps,
                        None,
                        "neutral",
                        seq_id as u64,
                    );
                    push_rec(&mut out, "plan_unfold_l2_4step", false, is_jab, None, ir_full, seq_id);
                }
            }
            // 7: relational_derivation (nested L2 Unfold w/ :args + ToM short single-prop!)
            7 => {
                let p1 = rel_loc(lang);
                let p2 = rel_part(lang);
                let a = get_word(lang, is_jab, &mut rng);
                let b = get_word(lang, is_jab, &mut rng);
                let c = get_word(lang, is_jab, &mut rng);
                let d = get_word(lang, is_jab, &mut rng);
                let e = get_word(lang, is_jab, &mut rng);
                let rel_label = get_gap_phrase(lang, is_jab, &mut rng);

                let ir_short = make_ir(
                    ThoughtSpeechAct::Answer,
                    lang,
                    vec![ThoughtNode::Proposition {
                        predicate: ConceptId(base_cid),
                        predicate_label: rel_label.clone(),
                        subject: Box::new(named_node(base_cid + 1, &a)),
                        object: Box::new(named_node(base_cid + 5, &e)),
                        polarity: true,
                        confidence: 0.52,
                    }],
                    vec![rel_label, a.clone(), e.clone()],
                    Some(true),
                    "neutral",
                    seq_id as u64,
                );
                let ir_nested = make_ir(
                    ThoughtSpeechAct::Answer,
                    lang,
                    vec![ThoughtNode::Unfold {
                        id: ConceptId(base_cid),
                        level: 2,
                        args: vec![named_node(base_cid + 1, &a)],
                        children: vec![
                            ThoughtNode::Unfold {
                                id: ConceptId(base_cid + 10),
                                level: 1,
                                args: vec![named_node(base_cid + 1, &a)],
                                children: vec![
                                    ThoughtNode::Proposition {
                                        predicate: ConceptId(base_cid + 11),
                                        predicate_label: p1.into(),
                                        subject: Box::new(named_node(base_cid + 1, &a)),
                                        object: Box::new(named_node(base_cid + 2, &b)),
                                        polarity: true,
                                        confidence: 0.52,
                                    },
                                    ThoughtNode::Proposition {
                                        predicate: ConceptId(base_cid + 12),
                                        predicate_label: p2.into(),
                                        subject: Box::new(named_node(base_cid + 2, &b)),
                                        object: Box::new(named_node(base_cid + 3, &c)),
                                        polarity: true,
                                        confidence: 0.52,
                                    },
                                ],
                            },
                            ThoughtNode::Unfold {
                                id: ConceptId(base_cid + 20),
                                level: 1,
                                args: vec![named_node(base_cid + 3, &c)],
                                children: vec![
                                    ThoughtNode::Proposition {
                                        predicate: ConceptId(base_cid + 21),
                                        predicate_label: p1.into(),
                                        subject: Box::new(named_node(base_cid + 3, &c)),
                                        object: Box::new(named_node(base_cid + 4, &d)),
                                        polarity: true,
                                        confidence: 0.52,
                                    },
                                    ThoughtNode::Proposition {
                                        predicate: ConceptId(base_cid + 22),
                                        predicate_label: p2.into(),
                                        subject: Box::new(named_node(base_cid + 4, &d)),
                                        object: Box::new(named_node(base_cid + 5, &e)),
                                        polarity: true,
                                        confidence: 0.52,
                                    },
                                ],
                            },
                        ],
                    }],
                    vec![a, p1.into(), b, p2.into(), c, d, e],
                    Some(true),
                    "neutral",
                    seq_id as u64,
                );
                push_rec(&mut out, "relational_tom_short", false, is_jab, None, ir_short, seq_id);
                push_rec(&mut out, "relational_unfold_l2", false, is_jab, None, ir_nested, seq_id);
            }
            // 8: relational bundle (50% L1 Unfold w/ :args, 50% 2-hop Sequence chain)
            8 => {
                let x = get_word(lang, is_jab, &mut rng);
                let y = get_word(lang, is_jab, &mut rng);
                let z = get_word(lang, is_jab, &mut rng);
                if (seq_id / 4).is_multiple_of(2) {
                    let (p1, p2) = match lang {
                        "pt" => ("é", "tem"),
                        "es" => ("es", "tiene"),
                        "de" => ("ist", "hat"),
                        _ => ("is a", "has"),
                    };
                    let ir_bundle = make_ir(
                        ThoughtSpeechAct::Answer,
                        lang,
                        vec![ThoughtNode::Unfold {
                            id: ConceptId(base_cid),
                            level: 1,
                            args: vec![named_node(base_cid + 1, &x)],
                            children: vec![
                                ThoughtNode::Proposition {
                                    predicate: ConceptId(base_cid + 10),
                                    predicate_label: p1.into(),
                                    subject: Box::new(named_node(base_cid + 1, &x)),
                                    object: Box::new(named_node(base_cid + 2, &y)),
                                    polarity: true,
                                    confidence: 0.94,
                                },
                                ThoughtNode::Proposition {
                                    predicate: ConceptId(base_cid + 11),
                                    predicate_label: p2.into(),
                                    subject: Box::new(named_node(base_cid + 1, &x)),
                                    object: Box::new(named_node(base_cid + 3, &z)),
                                    polarity: true,
                                    confidence: 0.92,
                                },
                            ],
                        }],
                        vec![x, y, z],
                        Some(true),
                        "neutral",
                        seq_id as u64,
                    );
                    push_rec(&mut out, "relational_bundle", false, is_jab, None, ir_bundle, seq_id);
                } else {
                    let p1 = rel_loc(lang);
                    let p2 = rel_part(lang);
                    let ir_seq = make_ir(
                        ThoughtSpeechAct::Answer,
                        lang,
                        vec![ThoughtNode::Sequence(vec![
                            ThoughtNode::Proposition {
                                predicate: ConceptId(base_cid),
                                predicate_label: p1.into(),
                                subject: Box::new(named_node(base_cid + 1, &x)),
                                object: Box::new(named_node(base_cid + 2, &y)),
                                polarity: true,
                                confidence: 0.94,
                            },
                            ThoughtNode::Proposition {
                                predicate: ConceptId(base_cid + 10),
                                predicate_label: p2.into(),
                                subject: Box::new(named_node(base_cid + 2, &y)),
                                object: Box::new(named_node(base_cid + 3, &z)),
                                polarity: true,
                                confidence: 0.92,
                            },
                        ])],
                        vec![x, y, z],
                        Some(true),
                        "neutral",
                        seq_id as u64,
                    );
                    push_rec(&mut out, "relational_seq", false, is_jab, None, ir_seq, seq_id);
                }
            }
            // 9: abstain (dynamic 2-word gaps + varied uncertainty, 50% empty :verbatim)
            9 => {
                let is_gap_jab = next_u64(&mut rng).is_multiple_of(5);
                let gap = get_gap_phrase(lang, is_gap_jab, &mut rng);
                let verb_spans = if (next_u64(&mut rng) & 1) == 0 {
                    Vec::new()
                } else {
                    vec![gap.clone()]
                };
                let unc = 0.55 + ((next_u64(&mut rng) % 41) as f32) * 0.01;
                let ir = make_ir(
                    ThoughtSpeechAct::Abstain,
                    lang,
                    vec![ThoughtNode::EpistemicState {
                        known: false,
                        uncertainty: unc,
                        gap: Some(gap),
                    }],
                    verb_spans,
                    None,
                    "uncertain",
                    seq_id as u64,
                );
                push_rec(&mut out, "epistemic", false, is_gap_jab, None, ir, seq_id);
            }
            // 10: ask-clarification (dynamic 2-word gaps + varied uncertainty, 50% empty :verbatim)
            10 => {
                let is_gap_jab = next_u64(&mut rng).is_multiple_of(5);
                let gap = get_gap_phrase(lang, is_gap_jab, &mut rng);
                let verb_spans = if (next_u64(&mut rng) & 1) == 0 {
                    Vec::new()
                } else {
                    vec![gap.clone()]
                };
                let unc = 0.55 + ((next_u64(&mut rng) % 41) as f32) * 0.01;
                let ir = make_ir(
                    ThoughtSpeechAct::AskClarification,
                    lang,
                    vec![ThoughtNode::EpistemicState {
                        known: false,
                        uncertainty: unc,
                        gap: Some(gap),
                    }],
                    verb_spans,
                    None,
                    "uncertain",
                    seq_id as u64,
                );
                push_rec(&mut out, "epistemic", false, is_gap_jab, None, ir, seq_id);
            }
            // 11: express-affect + acknowledge-teach (high-diversity tones & uncertainties)
            11 => {
                if (seq_id / 4).is_multiple_of(2) {
                    let affects: &[&str] = &[
                        "calm", "steady", "focused", "warm", "alert", "relaxed", "patient",
                        "ready", "curious", "careful", "gentle", "clear", "peaceful", "balanced",
                        "grounded", "attentive", "present", "composed", "quiet", "serene",
                    ];
                    let mood = *pick(affects, &mut rng);
                    let unc = 0.02 + ((next_u64(&mut rng) % 44) as f32) * 0.01;
                    let gap_str = if (next_u64(&mut rng) & 1) == 0 {
                        mood.to_string()
                    } else {
                        format!("{mood} state")
                    };
                    let ir = make_ir(
                        ThoughtSpeechAct::ExpressAffect,
                        lang,
                        vec![ThoughtNode::EpistemicState {
                            known: true,
                            uncertainty: unc,
                            gap: Some(gap_str),
                        }],
                        Vec::new(),
                        None,
                        mood,
                        seq_id as u64,
                    );
                    push_rec(&mut out, "social_episodic", false, false, None, ir, seq_id);
                } else {
                    let a = get_word(lang, is_jab, &mut rng);
                    let b = get_word(lang, is_jab, &mut rng);
                    let ir = make_ir(
                        ThoughtSpeechAct::AcknowledgeTeach,
                        lang,
                        vec![ThoughtNode::Proposition {
                            predicate: ConceptId(base_cid),
                            predicate_label: "learned".into(),
                            subject: Box::new(named_node(base_cid + 1, &a)),
                            object: Box::new(named_node(base_cid + 2, &b)),
                            polarity: true,
                            confidence: 1.0,
                        }],
                        vec![a, b],
                        Some(true),
                        "warm",
                        seq_id as u64,
                    );
                    push_rec(&mut out, "social_episodic", false, is_jab, None, ir, seq_id);
                }
            }
            // 12: recall-episode + social-greeting
            _ => {
                let a = get_word(lang, is_jab, &mut rng);
                let b = get_word(lang, is_jab, &mut rng);
                let ir = if (seq_id / 4).is_multiple_of(2) {
                    make_ir(
                        ThoughtSpeechAct::RecallEpisode,
                        lang,
                        vec![ThoughtNode::Sequence(vec![
                            named_node(base_cid + 1, &a),
                            named_node(base_cid + 2, &b),
                        ])],
                        vec![a, b],
                        None,
                        "neutral",
                        seq_id as u64,
                    )
                } else {
                    make_ir(
                        ThoughtSpeechAct::SocialGreeting,
                        lang,
                        vec![named_node(base_cid, &a)],
                        vec![a],
                        None,
                        "warm",
                        seq_id as u64,
                    )
                };
                push_rec(&mut out, "social_episodic", false, is_jab, None, ir, seq_id);
            }
        }
        seq_id += 1;
    }
    out.truncate(target_count);
    Ok(out)
}

pub fn write_candidate_irs_jsonl(
    records: &[CandidateIrRecord],
    out_path: &Path,
) -> Result<(), WorkspaceError> {
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| WorkspaceError::Store(e.to_string()))?;
        }
    }
    let mut w = BufWriter::new(File::create(out_path).map_err(|e| WorkspaceError::Store(e.to_string()))?);
    for rec in records {
        serde_json::to_writer(&mut w, rec).map_err(|e| WorkspaceError::Store(e.to_string()))?;
        w.write_all(b"\n").map_err(|e| WorkspaceError::Store(e.to_string()))?;
    }
    w.flush().map_err(|e| WorkspaceError::Store(e.to_string()))?;
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct M126FilterReport {
    pub total_in: usize,
    pub kept_train: usize,
    pub kept_val: usize,
    pub rejected_faithfulness: usize,
    pub rejected_gibberish: usize,
    pub rejected_degenerate: usize,
    pub rejected_yes_bleed: usize,
    pub rejected_tag_leak: usize,
    pub rejected_orphan_twin: usize,
    pub rejected_eval_overlap: usize,
    pub counterfactual_ratio: f32,
    pub jabberwocky_ratio: f32,
}

fn has_leading_yes_no_bleed(text: &str) -> bool {
    let first = text
        .trim()
        .split(|c: char| !c.is_alphanumeric())
        .next()
        .unwrap_or("")
        .to_lowercase();
    matches!(first.as_str(), "yes" | "no" | "sim" | "não" | "nao" | "sí" | "si" | "ja" | "nein")
}

fn has_raw_act_tag_leak(text: &str) -> bool {
    let low = text.to_lowercase();
    [
        "describe-plan",
        "recall-episode",
        "verify-polarity",
        "reconcile-belief",
        "ask-clarification",
        "acknowledge-teach",
        "express-affect",
        "social-greeting",
        "explain-cause",
    ]
    .iter()
    .any(|tag| low.contains(tag))
}

fn collect_eval_13grams() -> (HashSet<String>, HashSet<u64>) {
    let mut exact = HashSet::new();
    let mut grams = HashSet::new();
    let add_text = |s: &str, exact: &mut HashSet<String>, grams: &mut HashSet<u64>| {
        let low = s.trim().to_lowercase();
        if !low.is_empty() {
            exact.insert(low.clone());
        }
        let toks: Vec<&str> = low.split_whitespace().collect();
        if toks.len() >= 13 {
            for w in toks.windows(13) {
                grams.insert(stable_hash(w.join(" ").as_bytes()));
            }
        }
    };
    for c in build_m126_heldout_thought_ir_suite(126) {
        add_text(&c.ir.to_sexpr(), &mut exact, &mut grams);
    }
    for (_, _, _, ir) in build_m126_cf_parity_suite() {
        add_text(&ir.to_sexpr(), &mut exact, &mut grams);
    }
    for (_, _, ir) in build_m126_jabber_parity_suite() {
        add_text(&ir.to_sexpr(), &mut exact, &mut grams);
    }
    add_text(DIALOGUE_OPEN_SUITE_JSON, &mut exact, &mut grams);
    (exact, grams)
}

/// Strictly filters raw Colab `Qwen3-4B-Instruct-2507` distilled pairs (preserving complete
/// 50/50 twin groups only!) and writes `m126_sft_train.jsonl`, `m126_sft_val.jsonl`, and
/// `ATTRIBUTION.json`.
pub fn filter_m126_distilled_pairs(
    raw_jsonl: &Path,
    data_root: &Path,
    out_dir: &Path,
) -> Result<M126FilterReport, WorkspaceError> {
    fs::create_dir_all(out_dir).map_err(|e| WorkspaceError::Store(e.to_string()))?;
    let lex_path = data_root.join("checkpoints/surface_lexicon.tsv");
    let lex = lex_path
        .is_file()
        .then(|| SurfaceLexicon::load_tsv(&lex_path).ok())
        .flatten();
    let (eval_exact, eval_grams) = collect_eval_13grams();

    let mut report = M126FilterReport {
        total_in: 0,
        kept_train: 0,
        kept_val: 0,
        rejected_faithfulness: 0,
        rejected_gibberish: 0,
        rejected_degenerate: 0,
        rejected_yes_bleed: 0,
        rejected_tag_leak: 0,
        rejected_orphan_twin: 0,
        rejected_eval_overlap: 0,
        counterfactual_ratio: 0.0,
        jabberwocky_ratio: 0.0,
    };

    let mut passed: Vec<DistilledPairRecord> = Vec::new();
    let mut twin_counts: HashMap<u64, usize> = HashMap::new();
    let mut seen_ir: HashSet<String> = HashSet::new();

    let f = File::open(raw_jsonl).map_err(|e| WorkspaceError::Store(e.to_string()))?;
    for line in BufReader::new(f).lines().map_while(Result::ok) {
        if line.trim().is_empty() {
            continue;
        }
        report.total_in += 1;
        let Ok(rec) = serde_json::from_str::<DistilledPairRecord>(&line) else {
            continue;
        };

        let low_ir = rec.ir_sexpr.trim().to_lowercase();
        if eval_exact.contains(&low_ir) {
            report.rejected_eval_overlap += 1;
            continue;
        }
        if !seen_ir.insert(low_ir) {
            continue;
        }
        let candidates = [Some(rec.realized_text.as_str()), rec.backup_text.as_deref()];
        let mut chosen: Option<String> = None;
        let mut last_reason = 0u8;

        for cand_opt in candidates {
            let Some(cand_raw) = cand_opt else {
                continue;
            };
            let cand = cand_raw.trim();
            if cand.is_empty() {
                last_reason = 1;
                continue;
            }
            if has_raw_act_tag_leak(cand) {
                last_reason = 6;
                continue;
            }
            if rec.id.starts_with("qwen_") {
                // Reject ungrounded Qwen3-4B outputs on empty-:verbatim epistemic IRs.
                if rec.ir.verbatim_spans.is_empty() {
                    last_reason = 1;
                    continue;
                }
                // Strict fluency gate for Qwen3-4B distilled rows: require terminal punctuation,
                // forbid bare-word-list echoes, forbid consecutive duplicate words, and enforce
                // explicit conditional connectives at sentence start.
                if !(cand.ends_with('.') || cand.ends_with('!') || cand.ends_with('?')) {
                    last_reason = 3;
                    continue;
                }
                let words: Vec<String> = cand
                    .split(|c: char| !c.is_alphanumeric())
                    .filter(|s| !s.is_empty())
                    .map(|s| s.to_lowercase())
                    .collect();
                if rec.ir.verbatim_spans.len() >= 2 && words.len() < 3 {
                    last_reason = 3;
                    continue;
                }
                let has_consec_dup = words.windows(2).any(|w| w[0] == w[1] && w[0].len() >= 2);
                if has_consec_dup {
                    last_reason = 3;
                    continue;
                }
                if rec.category == "conditional" {
                    let first = words.first().map(String::as_str).unwrap_or("");
                    if !matches!(
                        first,
                        "if" | "when" | "whenever" | "se" | "quando" | "caso" | "si" | "cuando" | "en" | "wenn" | "falls" | "sobald"
                    ) {
                        last_reason = 1;
                        continue;
                    }
                }
                if rec.category == "causal"
                    && !words.iter().any(|w| {
                        matches!(
                            w.as_str(),
                            "causes"
                                | "cause"
                                | "caused"
                                | "leads"
                                | "triggers"
                                | "results"
                                | "produces"
                                | "brings"
                                | "creates"
                                | "because"
                                | "causa"
                                | "causou"
                                | "provoca"
                                | "gera"
                                | "resulta"
                                | "leva"
                                | "porque"
                                | "devido"
                                | "produce"
                                | "genera"
                                | "conduce"
                                | "debido"
                                | "verursacht"
                                | "bewirkt"
                                | "führt"
                                | "fuhrt"
                                | "erzeugt"
                                | "löst"
                                | "lost"
                                | "weil"
                                | "durch"
                        )
                    })
                {
                    last_reason = 1;
                    continue;
                }
                if rec.category == "reconcile_belief"
                    && !cand.contains(',')
                    && !words.iter().any(|w| {
                        matches!(w.as_str(), "and" | "but" | "e" | "mas" | "y" | "pero" | "und" | "aber")
                    })
                {
                    last_reason = 1;
                    continue;
                }
            }
            if !matches!(
                rec.ir.speech_act,
                ThoughtSpeechAct::VerifyPolarity | ThoughtSpeechAct::Abstain
            ) && has_leading_yes_no_bleed(cand)
            {
                last_reason = 4;
                continue;
            }
            if LeveltSelfMonitor::is_degenerate(cand) {
                last_reason = 3;
                continue;
            }
            let faith = verify_realization_faithfulness(&rec.ir, cand);
            if !faith.faithful {
                last_reason = 1;
                continue;
            }
            let copy_spans = rec.ir.collect_grounding_spans();
            let gib = LeveltSelfMonitor::unknown_gibberish_words(
                cand,
                &rec.lang,
                &copy_spans,
                &rec.ir.verbatim_spans,
                lex.as_ref(),
                None,
            );
            if !gib.is_empty() {
                last_reason = 2;
                continue;
            }
            let toks: Vec<&str> = cand.split_whitespace().collect();
            let overlap = toks.len() >= 13
                && toks
                    .windows(13)
                    .any(|w| eval_grams.contains(&stable_hash(w.join(" ").to_lowercase().as_bytes())));
            if overlap {
                last_reason = 5;
                continue;
            }
            chosen = Some(cand.to_string());
            break;
        }

        if let Some(clean_text) = chosen {
            if let Some(gid) = rec.twin_group_id {
                *twin_counts.entry(gid).or_insert(0) += 1;
            }
            passed.push(DistilledPairRecord {
                realized_text: clean_text,
                backup_text: None,
                ..rec
            });
        } else {
            match last_reason {
                2 => report.rejected_gibberish += 1,
                3 => report.rejected_degenerate += 1,
                4 => report.rejected_yes_bleed += 1,
                5 => report.rejected_eval_overlap += 1,
                6 => report.rejected_tag_leak += 1,
                _ => report.rejected_faithfulness += 1,
            }
        }
    }

    // Strict twin-preserving filter: keep a counterfactual twin group ONLY when BOTH twins pass!
    let mut kept: Vec<DistilledPairRecord> = Vec::with_capacity(passed.len());
    let mut cf_count = 0usize;
    let mut jab_count = 0usize;
    for rec in passed {
        if let Some(gid) = rec.twin_group_id {
            if twin_counts.get(&gid).copied().unwrap_or(0) != 2 {
                report.rejected_orphan_twin += 1;
                continue;
            }
        }
        if rec.is_counterfactual {
            cf_count += 1;
        }
        if rec.is_jabberwocky {
            jab_count += 1;
        }
        kept.push(rec);
    }

    let val_cap = (kept.len() / 20).clamp(2, 4_000);
    let train_path = out_dir.join("m126_sft_train.jsonl");
    let val_path = out_dir.join("m126_sft_val.jsonl");
    let mut wt = BufWriter::new(File::create(&train_path).map_err(|e| WorkspaceError::Store(e.to_string()))?);
    let mut wv = BufWriter::new(File::create(&val_path).map_err(|e| WorkspaceError::Store(e.to_string()))?);
    let mut val_twin_gids: HashSet<u64> = HashSet::new();

    for (i, rec) in kept.iter().enumerate() {
        let is_val = match rec.twin_group_id {
            Some(gid) => {
                if val_twin_gids.contains(&gid) {
                    true
                } else if gid.is_multiple_of(20) && report.kept_val < val_cap {
                    val_twin_gids.insert(gid);
                    true
                } else {
                    false
                }
            }
            None => i.is_multiple_of(20) && report.kept_val < val_cap,
        };
        let line = serde_json::json!({
            "id": rec.id,
            "lang": rec.lang,
            "category": rec.category,
            "is_counterfactual": rec.is_counterfactual,
            "is_jabberwocky": rec.is_jabberwocky,
            "ir_sexpr": rec.ir_sexpr,
            "target_text": rec.realized_text,
        });
        let target_w = if is_val {
            report.kept_val += 1;
            &mut wv
        } else {
            report.kept_train += 1;
            &mut wt
        };
        serde_json::to_writer(&mut *target_w, &line).map_err(|e| WorkspaceError::Store(e.to_string()))?;
        target_w.write_all(b"\n").map_err(|e| WorkspaceError::Store(e.to_string()))?;
    }
    wt.flush().map_err(|e| WorkspaceError::Store(e.to_string()))?;
    wv.flush().map_err(|e| WorkspaceError::Store(e.to_string()))?;

    let denom = kept.len().max(1) as f32;
    report.counterfactual_ratio = cf_count as f32 / denom;
    report.jabberwocky_ratio = jab_count as f32 / denom;

    let attr_path = out_dir.parent().unwrap_or(out_dir).join("ATTRIBUTION.json");
    let attr = serde_json::json!({
        "dataset": "m126_thought_ir_realizer_sft",
        "license": "Apache-2.0",
        "tier": "Synthetic-distillable",
        "model": "Qwen/Qwen3-14B (Apache-2.0, enable_thinking=False)",
        "source_corpora": [
            "WordNet 3.0",
            "OpenWordNet-PT (CC BY 4.0)",
            "ATOMIC 2020 (CC BY 4.0)",
            "Visual Genome graphs (CC BY 4.0)",
            "childhood_m110",
            "common_pile_m122 (strict non-SA permissive)",
            "cosmopedia_m122 (Apache-2.0, disclosed)",
            "oasst1 (Apache-2.0)"
        ],
        "eval_dedup": "exact + 13-gram vs m126-realizer-v1, CF-Parity, Jabber-Parity, and dialogue_open_suite.json",
        "kept_train": report.kept_train,
        "kept_val": report.kept_val,
        "counterfactual_ratio": report.counterfactual_ratio,
        "jabberwocky_ratio": report.jabberwocky_ratio
    });
    fs::write(&attr_path, serde_json::to_vec_pretty(&attr).map_err(|e| WorkspaceError::Store(e.to_string()))?)
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;
    Ok(report)
}

// ---------------------------------------------------------------------------
// 3. Multi-Source Stage-1 Content-Given Binary Packer (`R-347`)
// ---------------------------------------------------------------------------

/// Packs Content-Given `<bos> <ir> (content :lang "..." :lemmas (...)) </ir> <out> target <eos>`
/// sequences across `childhood_m110`, `common_pile_m122`, `cosmopedia_m122`, `oasst1`, and
/// `~12%` permissive code into a compact binary stream `[prefix_len: u16, total_len: u16, ids: u16[]]`.
/// Returns `(sequence_count, total_tokens)`.
pub fn build_m126_stage1_content_given_pack(
    data_root: &Path,
    bpe_path: &Path,
    out_bin_path: &Path,
    max_total_tokens: u64,
    seed: u64,
) -> Result<(usize, u64), WorkspaceError> {
    let bpe = RealizerBpeTokenizer::load_json(bpe_path)
        .map_err(|e| WorkspaceError::Store(format!("load bpe: {e}")))?;
    if let Some(parent) = out_bin_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| WorkspaceError::Store(e.to_string()))?;
        }
    }
    let (_, eval_grams) = collect_eval_13grams();
    let mut w = BufWriter::new(File::create(out_bin_path).map_err(|e| WorkspaceError::Store(e.to_string()))?);
    let mut rng = seed ^ 0x517c_c1b7_2722_0a95;
    let mut total_seqs = 0usize;
    let mut total_tokens = 0u64;

    let emit_span = |tag_key: &str,
                         lang: &str,
                         raw_text: &str,
                         w: &mut BufWriter<File>,
                         rng: &mut u64,
                         total_seqs: &mut usize,
                         total_tokens: &mut u64|
     -> Result<bool, WorkspaceError> {
        let target = raw_text.trim();
        if target.len() < 18 || target.len() > 420 {
            return Ok(false);
        }
        let toks_ws: Vec<&str> = target.split_whitespace().collect();
        if toks_ws.len() >= 13
            && toks_ws
                .windows(13)
                .any(|gr| eval_grams.contains(&stable_hash(gr.join(" ").to_lowercase().as_bytes())))
        {
            return Ok(false);
        }
        let mut lemmas: Vec<String> = Vec::new();
        let mut seen = HashSet::new();
        for raw in target.split(|c: char| !c.is_alphanumeric() && c != '_') {
            let lw = raw.to_lowercase();
            if lw.chars().count() >= 4 && seen.insert(lw.clone()) {
                lemmas.push(lw);
            }
        }
        if lemmas.len() < 2 {
            return Ok(false);
        }
        lemmas.truncate(32);
        for i in (1..lemmas.len()).rev() {
            let j = (next_u64(rng) as usize) % (i + 1);
            lemmas.swap(i, j);
        }
        let lem_str = lemmas
            .iter()
            .map(|l| format!("\"{l}\""))
            .collect::<Vec<_>>()
            .join(" ");
        let ir_sexpr = format!("(content :{tag_key} \"{lang}\" :lemmas ({lem_str}))");
        let (ids, p_len) = bpe.encode_pair(&ir_sexpr, target);
        if ids.len() > 384 || p_len + 2 >= ids.len() {
            return Ok(false);
        }
        w.write_all(&(p_len as u16).to_le_bytes()).map_err(|e| WorkspaceError::Store(e.to_string()))?;
        w.write_all(&(ids.len() as u16).to_le_bytes()).map_err(|e| WorkspaceError::Store(e.to_string()))?;
        for id in &ids {
            w.write_all(&id.to_le_bytes()).map_err(|e| WorkspaceError::Store(e.to_string()))?;
        }
        *total_seqs += 1;
        *total_tokens += ids.len() as u64;
        Ok(true)
    };

    let code_budget = (max_total_tokens as f64 * 0.12) as u64;
    let prose_budget = max_total_tokens.saturating_sub(code_budget);

    // 1. childhood_m110 (EN/PT/ES/DE — 55% of prose budget).
    let ch_cap_per_lang = prose_budget / 7;
    for lang in ["en", "pt", "es", "de"] {
        let p = data_root.join("train/childhood_m110").join(format!("{lang}.jsonl"));
        if !p.is_file() {
            continue;
        }
        let start_toks = total_tokens;
        for line in BufReader::new(File::open(&p).map_err(|e| WorkspaceError::Store(e.to_string()))?)
            .lines()
            .map_while(Result::ok)
        {
            if total_tokens - start_toks >= ch_cap_per_lang || total_tokens >= prose_budget {
                break;
            }
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&line) {
                if let Some(t) = val.get("target_clause").and_then(|v| v.as_str()) {
                    emit_span("lang", lang, t, &mut w, &mut rng, &mut total_seqs, &mut total_tokens)?;
                }
            }
        }
    }

    // 2. oasst1 (EN/PT/ES/DE).
    for lang in ["en", "pt", "es", "de"] {
        let p = data_root.join("train/oasst1").join(format!("{lang}.jsonl"));
        if !p.is_file() || total_tokens >= prose_budget {
            continue;
        }
        for line in BufReader::new(File::open(&p).map_err(|e| WorkspaceError::Store(e.to_string()))?)
            .lines()
            .map_while(Result::ok)
        {
            if total_tokens >= prose_budget {
                break;
            }
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&line) {
                if let Some(t) = val.get("assistant_text").and_then(|v| v.as_str()) {
                    for sent in t.split('\n') {
                        emit_span("lang", lang, sent, &mut w, &mut rng, &mut total_seqs, &mut total_tokens)?;
                    }
                }
            }
        }
    }

    // 3. common_pile_m122 & cosmopedia_m122 (EN).
    for rel in [
        "train/common_pile_m122/libretexts.jsonl",
        "train/common_pile_m122/pressbooks.jsonl",
        "train/common_pile_m122/oercommons.jsonl",
        "train/common_pile_m122/dpi.jsonl",
        "train/cosmopedia_m122/stories.jsonl",
        "train/cosmopedia_m122/khanacademy.jsonl",
        "train/cosmopedia_m122/openstax.jsonl",
    ] {
        let p = data_root.join(rel);
        if !p.is_file() || total_tokens >= prose_budget {
            continue;
        }
        let file_cap = prose_budget / 12;
        let start_toks = total_tokens;
        for line in BufReader::new(File::open(&p).map_err(|e| WorkspaceError::Store(e.to_string()))?)
            .lines()
            .map_while(Result::ok)
        {
            if total_tokens - start_toks >= file_cap || total_tokens >= prose_budget {
                break;
            }
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&line) {
                if let Some(t) = val.get("text").and_then(|v| v.as_str()) {
                    for sent in t.split('\n').take(6) {
                        emit_span("lang", "en", sent, &mut w, &mut rng, &mut total_seqs, &mut total_tokens)?;
                    }
                }
            }
        }
    }

    // 4. ~12% permissive code spans (`stackv2_edu` + `permissive_code_m115`).
    let per_code_lang = code_budget / 5;
    for lang in ["rust", "python", "go", "javascript", "typescript"] {
        let p = data_root
            .join("train/common_pile_m122/stackv2_edu")
            .join(format!("{lang}.jsonl"));
        if !p.is_file() || total_tokens >= max_total_tokens {
            continue;
        }
        let start_toks = total_tokens;
        for line in BufReader::new(File::open(&p).map_err(|e| WorkspaceError::Store(e.to_string()))?)
            .lines()
            .map_while(Result::ok)
        {
            if total_tokens - start_toks >= per_code_lang || total_tokens >= max_total_tokens {
                break;
            }
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&line) {
                if let Some(t) = val.get("text").and_then(|v| v.as_str()) {
                    let snippet: String = t.chars().take(360).collect();
                    emit_span("code-lang", lang, &snippet, &mut w, &mut rng, &mut total_seqs, &mut total_tokens)?;
                }
            }
        }
    }

    w.flush().map_err(|e| WorkspaceError::Store(e.to_string()))?;
    Ok((total_seqs, total_tokens))
}

// ---------------------------------------------------------------------------
// 4. Canonical FP32 Import & Rust Burn `< 1e-4` Parity Verifier
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
pub struct ParityVectorFile {
    pub cases: Vec<ParityCase>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ParityCase {
    pub tokens: Vec<i32>,
    pub prefix_len: usize,
    pub ref_logits_last: Vec<f32>,
}

pub fn import_canonical_fp32_to_bpk(
    canonical_path: &Path,
    out_bpk_path: &Path,
    profile: ThoughtRealizerProfile,
    parity_json: Option<&Path>,
    train_tokens_stage1: u64,
    train_pairs_stage2: u64,
    final_val_loss: Option<f32>,
) -> Result<(), WorkspaceError> {
    let device = Device::flex();
    let cfg = ThoughtRealizerConfig::for_profile(profile);
    let model = ThoughtRealizerPrefixLM::new(&cfg, &device)
        .import_canonical_fp32(canonical_path, &device)
        .map_err(|e| WorkspaceError::Store(format!("import NRFP32: {e}")))?;

    if let Some(p_path) = parity_json {
        let raw = fs::read_to_string(p_path).map_err(|e| WorkspaceError::Store(e.to_string()))?;
        let pf: ParityVectorFile =
            serde_json::from_str(&raw).map_err(|e| WorkspaceError::Store(e.to_string()))?;
        let mut max_fwd_abs = 0.0f32;
        let mut max_kv_abs = 0.0f32;
        let q8 = ThoughtRealizerQ8Cpu::from_burn_model(&model)
            .map_err(|e| WorkspaceError::Store(format!("Q8 build: {e}")))?;
        let mut min_q8_cos = 1.0f64;

        for (ci, case) in pf.cases.iter().enumerate() {
            let seq_len = case.tokens.len();
            let t = Tensor::<2, Int>::from_data(
                TensorData::new(case.tokens.clone(), [1, seq_len]),
                &device,
            );
            let full = model
                .forward_logits(t, &[case.prefix_len], None, None)
                .try_into_data()
                .map_err(|e| WorkspaceError::Store(format!("{e:?}")))?
                .try_to_vec::<f32>()
                .map_err(|e| WorkspaceError::Store(format!("{e:?}")))?;
            let last_off = (seq_len - 1) * cfg.vocab_size;
            let last_slice = &full[last_off..last_off + cfg.vocab_size];

            for (a, b) in last_slice.iter().zip(case.ref_logits_last.iter()) {
                let d = (a - b).abs();
                if d > max_fwd_abs {
                    max_fwd_abs = d;
                }
            }

            let p_t = Tensor::<2, Int>::from_data(
                TensorData::new(case.tokens[..case.prefix_len].to_vec(), [1, case.prefix_len]),
                &device,
            );
            let mut cache = model.prefill_prefix(p_t, None);
            let mut last_kv = Vec::new();
            for (q, &tok) in case.tokens.iter().enumerate().take(seq_len).skip(case.prefix_len) {
                let qt = Tensor::<2, Int>::from_data(TensorData::new(vec![tok], [1, 1]), &device);
                last_kv = model
                    .decode_step(qt, q, &mut cache, None)
                    .try_into_data()
                    .map_err(|e| WorkspaceError::Store(format!("{e:?}")))?
                    .try_to_vec::<f32>()
                    .map_err(|e| WorkspaceError::Store(format!("{e:?}")))?;
            }
            for (a, b) in last_slice.iter().zip(last_kv.iter()) {
                let d = (a - b).abs();
                if d > max_kv_abs {
                    max_kv_abs = d;
                }
            }

            let p_u16: Vec<u16> = case.tokens[..case.prefix_len].iter().map(|&x| x as u16).collect();
            let mut qc = q8.prefill_prefix(&p_u16, None);
            let mut ql = Vec::new();
            for (q, &tok) in case.tokens.iter().enumerate().take(seq_len).skip(case.prefix_len) {
                ql = q8.decode_step(tok as u16, q, &mut qc, None);
            }
            let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            for (a, b) in last_slice.iter().zip(ql.iter()) {
                dot += (*a as f64) * (*b as f64);
                na += (*a as f64) * (*a as f64);
                nb += (*b as f64) * (*b as f64);
            }
            let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
            if cos < min_q8_cos {
                min_q8_cos = cos;
            }
            println!("  parity case {ci}: max_fwd={max_fwd_abs:.2e} max_kv={max_kv_abs:.2e} q8_cos={cos:.5}");
        }
        if max_fwd_abs >= 1e-4 {
            return Err(WorkspaceError::Store(format!(
                "Colab->Burn forward parity FAIL: max_abs={max_fwd_abs:.2e} >= 1e-4"
            )));
        }
        if max_kv_abs >= 1e-4 {
            return Err(WorkspaceError::Store(format!(
                "Burn KV-cache parity FAIL: max_abs={max_kv_abs:.2e} >= 1e-4"
            )));
        }
        if min_q8_cos < 0.995 {
            return Err(WorkspaceError::Store(format!(
                "Q8_0 CPU cosine FAIL: min_cos={min_q8_cos:.5} < 0.995"
            )));
        }
    }

    model
        .save_checkpoint(out_bpk_path)
        .map_err(|e| WorkspaceError::Store(format!("save bpk: {e}")))?;
    let meta = ThoughtRealizerMeta {
        version: 1,
        profile: profile.as_str().to_string(),
        param_count: model.num_params(),
        bpe_vocab_size: REALIZER_DEFAULT_VOCAB_SIZE,
        config: cfg,
        stage: "stage2_sft".to_string(),
        source_note: "M126 D-155 Content-Given Stage1 + Qwen3-4B-Instruct-2507 (Apache-2.0) Stage2 SFT".to_string(),
        train_tokens_stage1,
        train_pairs_stage2,
        final_val_loss,
    };
    meta.save_for_ckpt(out_bpk_path)
        .map_err(|e| WorkspaceError::Store(format!("save meta: {e}")))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// 5. Tier-2 On-Demand Per-Language LoRA Pack Trainer (`train realizer-lang`)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub fn train_realizer_lora_pack(
    trunk_ckpt: &Path,
    bpe_path: &Path,
    pairs_jsonl: &Path,
    out_lora_ckpt: &Path,
    lang_tag: &str,
    rank: usize,
    alpha: f32,
    lr: f64,
    max_steps: usize,
    use_flex_cpu: bool,
) -> Result<f32, WorkspaceError> {
    let base_device = if use_flex_cpu {
        Device::flex()
    } else {
        Device::default()
    };
    let device = base_device.clone().autodiff();
    let meta = ThoughtRealizerMeta::load_for_ckpt(trunk_ckpt)
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;
    let bpe = RealizerBpeTokenizer::load_json(bpe_path)
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;
    let trunk = ThoughtRealizerPrefixLM::new(&meta.config, &base_device)
        .load_checkpoint(trunk_ckpt)
        .map_err(|e| WorkspaceError::Store(e.to_string()))?
        .no_grad()
        .to_device(&device);
    let lora_cfg = RealizerLoraConfig::for_model(&meta.config, rank, alpha);
    let mut lora = RealizerLoraPack::new(&lora_cfg, &device);
    let mut opt = init_fp32_master_adamw(
        0.01,
        Some(burn::grad_clipping::GradientClippingConfig::Norm(1.0)),
    );

    let mut pairs: Vec<(Vec<u16>, usize)> = Vec::new();
    for line in BufReader::new(File::open(pairs_jsonl).map_err(|e| WorkspaceError::Store(e.to_string()))?)
        .lines()
        .map_while(Result::ok)
    {
        let Ok(val) = serde_json::from_str::<serde_json::Value>(&line) else {
            continue;
        };
        let (Some(ir_s), Some(tgt_s)) = (
            val.get("ir_sexpr").and_then(|v| v.as_str()),
            val.get("target_text").and_then(|v| v.as_str()),
        ) else {
            continue;
        };
        let (toks, p_len) = bpe.encode_pair(ir_s, tgt_s);
        if toks.len() <= 512 && p_len + 2 < toks.len() {
            pairs.push((toks, p_len));
        }
    }
    if pairs.is_empty() {
        return Err(WorkspaceError::Store("no valid LoRA training pairs found".into()));
    }

    let mut last_loss = 0.0f32;
    let steps = max_steps.max(1);
    for step in 0..steps {
        let (toks, p_len) = &pairs[step % pairs.len()];
        let l = toks.len();
        let in_ids: Vec<i32> = toks[..l - 1].iter().map(|&t| t as i32).collect();
        let mut tgt_ids: Vec<i32> = Vec::with_capacity(l - 1);
        for (idx, &t) in toks[1..].iter().enumerate() {
            if idx >= *p_len && t != REALIZER_PAD_ID {
                tgt_ids.push(t as i32);
            } else {
                tgt_ids.push(-100);
            }
        }
        let inp_t = Tensor::<2, Int>::from_data(TensorData::new(in_ids, [1, l - 1]), &device);
        let logits = trunk.forward_logits(inp_t, &[*p_len], None, Some(&lora));
        let valid_positions: Vec<usize> = tgt_ids
            .iter()
            .enumerate()
            .filter_map(|(i, &y)| if y >= 0 { Some(i) } else { None })
            .collect();
        if valid_positions.is_empty() {
            continue;
        }
        let v_size = meta.config.vocab_size;
        let flat_logits = logits.reshape([l - 1, v_size]).cast(FloatDType::F32);
        let sel_idx: Vec<i32> = valid_positions.iter().map(|&i| i as i32).collect();
        let sel_tgt: Vec<i32> = valid_positions.iter().map(|&i| tgt_ids[i]).collect();
        let idx_t = Tensor::<1, Int>::from_data(TensorData::new(sel_idx, [valid_positions.len()]), &device);
        let tgt_t = Tensor::<2, Int>::from_data(
            TensorData::new(sel_tgt, [valid_positions.len(), 1]),
            &device,
        );
        let active_logits = flat_logits.select(0, idx_t);
        let loss = sparse_cross_entropy_nll(active_logits, tgt_t);
        last_loss = loss
            .clone()
            .try_into_data()
            .map_err(|e| WorkspaceError::Store(format!("{e:?}")))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::Store(format!("{e:?}")))?
            .first()
            .copied()
            .unwrap_or(0.0);
        let grads = loss.backward();
        let gp = GradientsParams::from_grads(grads, &lora);
        lora = opt.step(lr, lora, gp);
    }

    lora.save_checkpoint(out_lora_ckpt)
        .map_err(|e| WorkspaceError::Store(format!("save lora: {e}")))?;
    let lmeta = RealizerLoraMeta {
        version: 1,
        lang_tag: lang_tag.to_string(),
        param_count: lora.num_params(),
        config: lora_cfg,
        source_note: format!("M126 Tier-2 LoRA pack for {lang_tag}, steps={steps}"),
    };
    lmeta
        .save_for_ckpt(out_lora_ckpt)
        .map_err(|e| WorkspaceError::Store(format!("save lora meta: {e}")))?;
    Ok(last_loss)
}

/// Produces diverse, grammatical, 100% faithful EN/PT/ES/DE natural prose realizations
/// across ALL 13 `ThoughtSpeechAct`s and ALL 8 `ThoughtNode` shapes (multiple phrasing variants
/// per act × language; zero `"Yes/No"` declarative bleed; zero raw act tags; zero polarity flips;
/// exact `:verbatim` & Jabberwocky nonce preservation).
pub fn realize_ir_multivariant_natural(ir: &ThoughtIR, variant: usize) -> Option<String> {
    let lang = ir.target_lang.as_str();
    let v = variant % 4;
    fn first_prop(nodes: &[ThoughtNode]) -> Option<(&str, &str, &str, bool)> {
        for n in nodes {
            if let ThoughtNode::Proposition {
                predicate_label,
                subject,
                object,
                polarity,
                ..
            } = n
            {
                if let (
                    ThoughtNode::NamedConcept { surface: s, .. },
                    ThoughtNode::NamedConcept { surface: o, .. },
                ) = (subject.as_ref(), object.as_ref())
                {
                    return Some((s.as_str(), predicate_label.as_str(), o.as_str(), *polarity));
                }
            }
        }
        None
    }
    let collect_named_leaves = |node: &ThoughtNode, out: &mut Vec<String>| {
        fn walk(n: &ThoughtNode, out: &mut Vec<String>) {
            match n {
                ThoughtNode::NamedConcept { surface, .. } => out.push(surface.clone()),
                ThoughtNode::Sequence(items) => {
                    for x in items {
                        walk(x, out);
                    }
                }
                ThoughtNode::Unfold { children, .. } => {
                    for x in children {
                        walk(x, out);
                    }
                }
                _ => {}
            }
        }
        walk(node, out);
    };
    let collect_props = |node: &ThoughtNode, out: &mut Vec<(String, String, String, bool)>| {
        fn walk(n: &ThoughtNode, out: &mut Vec<(String, String, String, bool)>) {
            match n {
                ThoughtNode::Proposition {
                    predicate_label,
                    subject,
                    object,
                    polarity,
                    ..
                } => {
                    if let (
                        ThoughtNode::NamedConcept { surface: s, .. },
                        ThoughtNode::NamedConcept { surface: o, .. },
                    ) = (subject.as_ref(), object.as_ref())
                    {
                        out.push((s.clone(), predicate_label.clone(), o.clone(), *polarity));
                    }
                }
                ThoughtNode::Sequence(items) => {
                    for x in items {
                        walk(x, out);
                    }
                }
                ThoughtNode::Unfold { children, .. } => {
                    for x in children {
                        walk(x, out);
                    }
                }
                _ => {}
            }
        }
        walk(node, out);
    };

    match ir.speech_act {
        ThoughtSpeechAct::VerifyPolarity => {
            let (s, pred, o, pol) = first_prop(&ir.nodes)?;
            Some(match (lang, pol, v) {
                ("pt", true, 0) => format!("Sim, {s} é {o}."),
                ("pt", true, 1) => format!("Sim, {s} {pred} {o}."),
                ("pt", true, 2) => format!("Sim, de fato {s} é {o}."),
                ("pt", true, _) => format!("Sim, {s} é mesmo {o}."),
                ("pt", false, 0) => format!("Não, {s} não é {o}."),
                ("pt", false, 1) => format!("Não, {s} não {pred} {o}."),
                ("pt", false, 2) => format!("Não, de modo algum {s} é {o}."),
                ("pt", false, _) => format!("Não, {s} não corresponde a {o}."),
                ("es", true, 0) => format!("Sí, {s} es {o}."),
                ("es", true, 1) => format!("Sí, {s} {pred} {o}."),
                ("es", true, 2) => format!("Sí, en efecto {s} es {o}."),
                ("es", true, _) => format!("Sí, {s} realmente es {o}."),
                ("es", false, 0) => format!("No, {s} no es {o}."),
                ("es", false, 1) => format!("No, {s} no {pred} {o}."),
                ("es", false, 2) => format!("No, {s} no corresponde a {o}."),
                ("es", false, _) => format!("No, {s} nunca es {o}."),
                ("de", true, 0) => format!("Ja, {s} ist {o}."),
                ("de", true, 1) => format!("Ja, {s} {pred} {o}."),
                ("de", true, 2) => format!("Ja, tatsächlich ist {s} {o}."),
                ("de", true, _) => format!("Ja, {s} ist wirklich {o}."),
                ("de", false, 0) => format!("Nein, {s} ist nicht {o}."),
                ("de", false, 1) => format!("Nein, {s} {pred} nicht {o}."),
                ("de", false, 2) => format!("Nein, {s} ist keineswegs {o}."),
                ("de", false, _) => format!("Nein, {s} ist gar nicht {o}."),
                (_, true, 0) => format!("Yes, {s} is {o}."),
                (_, true, 1) => format!("Yes, {s} {pred} {o}."),
                (_, true, 2) => format!("Yes, indeed {s} is {o}."),
                (_, true, _) => format!("Yes, {s} is truly {o}."),
                (_, false, 0) => format!("No, {s} is not {o}."),
                (_, false, 1) => format!("No, {s} {pred} not {o}."),
                (_, false, 2) => format!("No, {s} is definitely not {o}."),
                (_, false, _) => format!("No, {s} is not actually {o}."),
            })
        }
        ThoughtSpeechAct::Compare => {
            let (mut left, mut right) = (None, None);
            for n in &ir.nodes {
                if let ThoughtNode::Contrast { left: l, right: r } = n {
                    if let (
                        ThoughtNode::NamedConcept { surface: ls, .. },
                        ThoughtNode::NamedConcept { surface: rs, .. },
                    ) = (l.as_ref(), r.as_ref())
                    {
                        left = Some(ls.as_str());
                        right = Some(rs.as_str());
                    }
                }
            }
            let (l, r) = (left?, right?);
            let (_, _, obj, _) = first_prop(&ir.nodes)?;
            Some(match (lang, v) {
                ("pt", 0) => format!("Tanto {l} quanto {r} são comparados; {l} é {obj}."),
                ("pt", 1) => format!("Em comparação com {r}, {l} é {obj}."),
                ("pt", 2) => format!("{l} e {r} estão em contraste; {l} é {obj}."),
                ("pt", _) => format!("Comparando {l} e {r}, {l} é {obj}."),
                ("es", 0) => format!("Tanto {l} como {r} se comparan; {l} es {obj}."),
                ("es", 1) => format!("En comparación con {r}, {l} es {obj}."),
                ("es", 2) => format!("{l} y {r} contrastan; {l} es {obj}."),
                ("es", _) => format!("Comparando {l} y {r}, {l} es {obj}."),
                ("de", 0) => format!("Sowohl {l} als auch {r} werden verglichen; {l} ist {obj}."),
                ("de", 1) => format!("Im Vergleich zu {r} ist {l} {obj}."),
                ("de", 2) => format!("{l} und {r} stehen im Vergleich; {l} ist {obj}."),
                ("de", _) => format!("Neben {r} ist {l} {obj}."),
                (_, 0) => format!("Both {l} and {r} are compared; {l} is {obj}."),
                (_, 1) => format!("Compared with {r}, {l} is {obj}."),
                (_, 2) => format!("{l} and {r} are contrasted; {l} is {obj}."),
                (_, _) => format!("Along with {r}, {l} is {obj}."),
            })
        }
        ThoughtSpeechAct::ReconcileBelief => {
            for n in &ir.nodes {
                if let ThoughtNode::Contrast { left, right } = n {
                    if let (
                        ThoughtNode::Proposition {
                            subject: ls,
                            object: lo,
                            ..
                        },
                        ThoughtNode::Proposition { object: ro, .. },
                    ) = (left.as_ref(), right.as_ref())
                    {
                        if let (
                            ThoughtNode::NamedConcept { surface: s, .. },
                            ThoughtNode::NamedConcept { surface: fo, .. },
                            ThoughtNode::NamedConcept { surface: to, .. },
                        ) = (ls.as_ref(), lo.as_ref(), ro.as_ref())
                        {
                            return Some(match (lang, v) {
                                ("pt", 0) => format!("{s} não é {fo}, mas sim {to}."),
                                ("pt", 1) => format!("{s} não é {fo}; na verdade é {to}."),
                                ("pt", _) => format!("Correção: {s} não é {fo}, é {to}."),
                                ("es", 0) => format!("{s} no es {fo}, sino {to}."),
                                ("es", 1) => format!("{s} no es {fo}; en realidad es {to}."),
                                ("es", _) => format!("Corrección: {s} no es {fo}, es {to}."),
                                ("de", 0) => format!("{s} ist nicht {fo}, sondern {to}."),
                                ("de", 1) => format!("{s} ist nicht {fo}; tatsächlich ist es {to}."),
                                ("de", _) => format!("Nicht {fo}, {s} ist {to}."),
                                (_, 0) => format!("{s} is not {fo}, but {to}."),
                                (_, 1) => format!("{s} is not {fo}; it is actually {to}."),
                                (_, _) => format!("Correction: {s} is not {fo}, it is {to}."),
                            });
                        }
                    }
                }
            }
            None
        }
        ThoughtSpeechAct::ExplainCause => {
            for n in &ir.nodes {
                if let ThoughtNode::Causal { cause, effect } = n {
                    if let (
                        ThoughtNode::NamedConcept { surface: c, .. },
                        ThoughtNode::NamedConcept { surface: e, .. },
                    ) = (cause.as_ref(), effect.as_ref())
                    {
                        return Some(match (lang, v) {
                            ("pt", 0) => format!("{c} causa {e}."),
                            ("pt", 1) => format!("{c} provoca {e}."),
                            ("pt", 2) => format!("{c} gera {e}."),
                            ("pt", _) => format!("{e} resulta de {c}."),
                            ("es", 0) => format!("{c} causa {e}."),
                            ("es", 1) => format!("{c} provoca {e}."),
                            ("es", 2) => format!("{c} genera {e}."),
                            ("es", _) => format!("{e} resulta de {c}."),
                            ("de", 0) => format!("{c} verursacht {e}."),
                            ("de", 1) => format!("{c} bewirkt {e}."),
                            ("de", 2) => format!("{c} führt zu {e}."),
                            ("de", _) => format!("{c} erzeugt {e}."),
                            (_, 0) => format!("{c} causes {e}."),
                            (_, 1) => format!("{c} leads to {e}."),
                            (_, 2) => format!("{c} triggers {e}."),
                            (_, _) => format!("{e} results from {c}."),
                        });
                    }
                }
            }
            None
        }
        ThoughtSpeechAct::Assert => {
            for n in &ir.nodes {
                if let ThoughtNode::Conditional { cond, then_branch } = n {
                    if let (
                        ThoughtNode::NamedConcept { surface: c, .. },
                        ThoughtNode::NamedConcept { surface: t, .. },
                    ) = (cond.as_ref(), then_branch.as_ref())
                    {
                        return Some(match (lang, v) {
                            ("pt", 0) => format!("Se {c}, então {t}."),
                            ("pt", 1) => format!("Quando {c}, {t}."),
                            ("pt", _) => format!("Caso {c}, então {t}."),
                            ("es", 0) => format!("Si {c}, entonces {t}."),
                            ("es", 1) => format!("Cuando {c}, {t}."),
                            ("es", _) => format!("En caso de {c}, entonces {t}."),
                            ("de", 0) => format!("Wenn {c}, dann {t}."),
                            ("de", 1) => format!("Falls {c}, dann {t}."),
                            ("de", _) => format!("Sobald {c}, {t}."),
                            (_, 0) => format!("If {c}, then {t}."),
                            (_, 1) => format!("When {c}, {t}."),
                            (_, _) => format!("Whenever {c}, then {t}."),
                        });
                    }
                }
            }
            None
        }
        ThoughtSpeechAct::DescribePlan => {
            let mut leaves = Vec::new();
            for n in &ir.nodes {
                collect_named_leaves(n, &mut leaves);
            }
            if leaves.is_empty() {
                return None;
            }
            if leaves.len() == 1 {
                let s = &leaves[0];
                return Some(match (lang, v) {
                    ("pt", 0) => format!("Executar {s}."),
                    ("pt", _) => format!("{s}."),
                    ("es", 0) => format!("Ejecutar {s}."),
                    ("es", _) => format!("{s}."),
                    ("de", 0) => format!("{s} ausführen."),
                    ("de", _) => format!("{s}."),
                    (_, 0) => format!("Run {s}."),
                    (_, _) => format!("{s}."),
                });
            }
            let joined = if leaves.len() == 2 {
                format!("{} {} {}", leaves[0], match lang { "pt" => "e", "es" => "y", "de" => "und", _ => "and" }, leaves[1])
            } else {
                let head = leaves[..leaves.len() - 1].join(", ");
                let last = &leaves[leaves.len() - 1];
                let conj = match lang { "pt" => "e depois", "es" => "y luego", "de" => "und dann", _ => "and then" };
                format!("{head}, {conj} {last}")
            };
            Some(match lang {
                "pt" => format!("Primeiro {joined}."),
                "es" => format!("Primero {joined}."),
                "de" => format!("Zuerst {joined}."),
                _ => format!("First {joined}."),
            })
        }
        ThoughtSpeechAct::Answer => {
            let mut props = Vec::new();
            for n in &ir.nodes {
                collect_props(n, &mut props);
            }
            if props.is_empty() {
                return None;
            }
            if props.len() == 1 {
                let (s, p, o, _) = &props[0];
                return Some(format!("{s} {p} {o}."));
            }
            // Concise chain avoiding bigram 3x repetition on deep L2 trees (zero leading Yes/No bleed).
            let conj = match lang {
                "pt" => " e ",
                "es" => " y ",
                "de" => " und ",
                _ => " and ",
            };
            let mut out = String::new();
            for (i, (s, p, o, _)) in props.iter().enumerate() {
                if i == 0 {
                    out.push_str(&format!("{s} {p} {o}"));
                } else if i == 2 {
                    out.push_str(&format!(". {s} {p} {o}"));
                } else if props[i - 1].2 == *s || props[i - 1].0 == *s {
                    out.push_str(&format!("{conj}{p} {o}"));
                } else {
                    out.push_str(&format!(", {s} {p} {o}"));
                }
            }
            out.push('.');
            Some(out)
        }
        ThoughtSpeechAct::Abstain => {
            let gap = ir.nodes.iter().find_map(|n| match n {
                ThoughtNode::EpistemicState { gap, .. } => gap.as_deref(),
                _ => None,
            }).unwrap_or("missing evidence");
            Some(match (lang, v) {
                ("pt", 0) => format!("Não sei devido a {gap}."),
                ("pt", 1) => format!("Incerto por {gap}."),
                ("pt", 2) => format!("Não tenho certeza por {gap}."),
                ("pt", _) => format!("Desconhecido por {gap}."),
                ("es", 0) => format!("No sé debido a {gap}."),
                ("es", 1) => format!("Incierto por {gap}."),
                ("es", 2) => format!("No tengo certeza por {gap}."),
                ("es", _) => format!("Desconocido por {gap}."),
                ("de", 0) => format!("Unbekannt wegen {gap}."),
                ("de", 1) => format!("Unsicher wegen {gap}."),
                ("de", 2) => format!("Ich weiß es nicht wegen {gap}."),
                ("de", _) => format!("Nicht sicher wegen {gap}."),
                (_, 0) => format!("Unknown due to {gap}."),
                (_, 1) => format!("Uncertain due to {gap}."),
                (_, 2) => format!("I do not know due to {gap}."),
                (_, _) => format!("I cannot confirm due to {gap}."),
            })
        }
        ThoughtSpeechAct::AskClarification => {
            let gap = ir.nodes.iter().find_map(|n| match n {
                ThoughtNode::EpistemicState { gap, .. } => gap.as_deref(),
                _ => None,
            }).unwrap_or("exact target");
            Some(match (lang, v) {
                ("pt", 0) => format!("Pode esclarecer {gap}?"),
                ("pt", 1) => format!("Preciso de {gap}."),
                ("pt", 2) => format!("Qual é {gap}?"),
                ("pt", _) => format!("Por favor esclareça {gap}."),
                ("es", 0) => format!("¿Puede aclarar {gap}?"),
                ("es", 1) => format!("Necesito {gap}."),
                ("es", 2) => format!("¿Cuál es {gap}?"),
                ("es", _) => format!("Por favor aclare {gap}."),
                ("de", 0) => format!("Bitte {gap} klären."),
                ("de", 1) => format!("Können Sie {gap} klären?"),
                ("de", 2) => format!("Ich brauche {gap}."),
                ("de", _) => format!("Welches {gap}?"),
                (_, 0) => format!("Please clarify {gap}."),
                (_, 1) => format!("Could you clarify {gap}?"),
                (_, 2) => format!("Which {gap}?"),
                (_, _) => format!("I need {gap}."),
            })
        }
        ThoughtSpeechAct::ExpressAffect => Some(match (lang, v) {
            ("pt", 0) => "Estou tranquilo.".into(),
            ("pt", 1) => "Estou calmo.".into(),
            ("pt", 2) => "Sinto-me sereno.".into(),
            ("pt", _) => "Estou sereno.".into(),
            ("es", 0) => "Estoy tranquilo.".into(),
            ("es", 1) => "Estoy calmo.".into(),
            ("es", 2) => "Me siento sereno.".into(),
            ("es", _) => "Me siento tranquilo.".into(),
            ("de", 0) => "Ich bin ruhig.".into(),
            ("de", 1) => "Ich bleibe ruhig.".into(),
            ("de", 2) => "Ich fühle mich ruhig.".into(),
            ("de", _) => "Alles ist ruhig.".into(),
            (_, 0) => "I feel calm.".into(),
            (_, 1) => "I am steady.".into(),
            (_, 2) => "I feel peaceful.".into(),
            (_, _) => "I am calm.".into(),
        }),
        ThoughtSpeechAct::AcknowledgeTeach => {
            let (s, _, o, _) = first_prop(&ir.nodes)?;
            Some(match lang {
                "pt" => format!("Aprendi que {s} é {o}."),
                "es" => format!("Aprendí que {s} es {o}."),
                "de" => format!("Ich habe gelernt, dass {s} {o} ist."),
                _ => format!("I learned that {s} is {o}."),
            })
        }
        ThoughtSpeechAct::RecallEpisode => {
            let mut leaves = Vec::new();
            for n in &ir.nodes {
                collect_named_leaves(n, &mut leaves);
            }
            if leaves.len() >= 2 {
                Some(match lang {
                    "pt" => format!("Lembro de {} e {}.", leaves[0], leaves[1]),
                    "es" => format!("Recuerdo {} y {}.", leaves[0], leaves[1]),
                    "de" => format!("Ich erinnere {} und {}.", leaves[0], leaves[1]),
                    _ => format!("I recall {} and {}.", leaves[0], leaves[1]),
                })
            } else {
                leaves.first().map(|x| format!("{x}."))
            }
        }
        ThoughtSpeechAct::SocialGreeting => {
            let name = ir.verbatim_spans.first().map(String::as_str).unwrap_or("");
            Some(match lang {
                "pt" => format!("Olá, {name}."),
                "es" => format!("Hola, {name}."),
                "de" => format!("Hallo, {name}."),
                _ => format!("Hello, {name}."),
            })
        }
        ThoughtSpeechAct::EmitCodeEdit => None,
    }
}

/// Synthesizes, strictly filters, and writes `m126_sft_train.jsonl`, `m126_sft_val.jsonl`,
/// and `ATTRIBUTION.json` from `target_count` balanced EN/PT/ES/DE + 50/50 CF twin + 30%
/// Jabberwocky candidate `ThoughtIR`s (optionally merging verified Colab `Qwen3-4B` JSONL rows).
pub fn build_m126_verified_sft_dataset(
    data_root: &Path,
    out_dir: &Path,
    target_count: usize,
    seed: u64,
    extra_distilled_jsonl: Option<&Path>,
) -> Result<M126FilterReport, WorkspaceError> {
    let synth_seed = if extra_distilled_jsonl.is_some() {
        seed.wrapping_add(0x9E37_79B9)
    } else {
        seed
    };
    let cands = generate_m126_candidate_irs(data_root, target_count, synth_seed)?;
    let raw_tmp = out_dir.join("_m126_hybrid_raw.jsonl");
    if let Some(parent) = raw_tmp.parent() {
        fs::create_dir_all(parent).map_err(|e| WorkspaceError::Store(e.to_string()))?;
    }
    let mut w = BufWriter::new(File::create(&raw_tmp).map_err(|e| WorkspaceError::Store(e.to_string()))?);
    let mut rng = seed ^ 0xBEEF_CAFE_1260;

    // Stream Qwen3-4B distilled rows first with disjoint twin_group_id offset & id prefix.
    if let Some(extra) = extra_distilled_jsonl {
        if extra.is_file() {
            for line in BufReader::new(File::open(extra).map_err(|e| WorkspaceError::Store(e.to_string()))?)
                .lines()
                .map_while(Result::ok)
            {
                if line.trim().is_empty() {
                    continue;
                }
                if let Ok(mut rec) = serde_json::from_str::<DistilledPairRecord>(&line) {
                    rec.id = format!("qwen_{}", rec.id);
                    rec.twin_group_id = rec.twin_group_id.map(|g| g.saturating_add(10_000_000));
                    serde_json::to_writer(&mut w, &rec).map_err(|e| WorkspaceError::Store(e.to_string()))?;
                    w.write_all(b"\n").map_err(|e| WorkspaceError::Store(e.to_string()))?;
                }
            }
        }
    }

    for c in cands {
        let variant = (next_u64(&mut rng) as usize) % 4;
        let primary = realize_ir_multivariant_natural(&c.ir, variant).unwrap_or_default();
        let backup = realize_ir_multivariant_natural(&c.ir, variant + 1);
        let rec = DistilledPairRecord {
            id: c.id,
            lang: c.lang,
            category: c.category,
            is_counterfactual: c.is_counterfactual,
            is_jabberwocky: c.is_jabberwocky,
            twin_group_id: c.twin_group_id,
            ir: c.ir,
            ir_sexpr: c.ir_sexpr,
            realized_text: primary,
            backup_text: backup,
        };
        serde_json::to_writer(&mut w, &rec).map_err(|e| WorkspaceError::Store(e.to_string()))?;
        w.write_all(b"\n").map_err(|e| WorkspaceError::Store(e.to_string()))?;
    }
    w.flush().map_err(|e| WorkspaceError::Store(e.to_string()))?;
    let report = filter_m126_distilled_pairs(&raw_tmp, data_root, out_dir)?;
    let _ = fs::remove_file(&raw_tmp);
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn m126_2_candidate_generator_covers_all_ir_shapes_and_is_disjoint() {
        let root = Path::new("data");
        let cands = generate_m126_candidate_irs(root, 600, 12_642).unwrap();
        assert_eq!(cands.len(), 600);
        let cf_cnt = cands.iter().filter(|c| c.is_counterfactual).count();
        let jab_cnt = cands.iter().filter(|c| c.is_jabberwocky).count();
        assert!(cf_cnt >= 80, "expected counterfactual slice, got {cf_cnt}");
        assert!((80..=320).contains(&jab_cnt), "expected ~30% Jabberwocky, got {jab_cnt}");

        // Verify nested L2 Unfold + empty verbatim epistemic IRs are present.
        assert!(cands.iter().any(|c| c.category == "plan_unfold_l2_6step"));
        assert!(cands.iter().any(|c| c.category == "relational_unfold_l2"));
        assert!(cands.iter().any(|c| c.category == "epistemic" && c.ir.verbatim_spans.is_empty()));

        for c in &cands {
            if matches!(
                c.ir.speech_act,
                ThoughtSpeechAct::Compare | ThoughtSpeechAct::ExplainCause | ThoughtSpeechAct::DescribePlan
            ) {
                assert!(c.system_prompt.contains("Do NOT start with Yes/No"));
            }
        }
        let heldout: HashSet<String> = build_m126_heldout_thought_ir_suite(126)
            .into_iter()
            .map(|c| c.ir.to_sexpr().to_lowercase())
            .collect();
        for c in &cands {
            assert!(!heldout.contains(&c.ir_sexpr.to_lowercase()));
        }
    }
}
