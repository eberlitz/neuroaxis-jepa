//! Milestone `M138` (`dialogue-fluid`): deterministic 24-scenario live multi-turn EN/PT/ES/DE
//! conversational fluidity & Brain-vs-Broca split benchmark (`m138-dialogue-fluid-v1`).
//!
//! Runs strictly on a snapshotted engine (`EngineEvalSnapshot` rollback after every scenario),
//! never mutates `data/sessions/live/`, and reports BOTH Brain-side `ThoughtIR` / `SpeakPlan`
//! structural metrics AND Realizer-side faithfulness / diversity / latency metrics (`EVAL_CHARTER.md`
//! Pillar 5).

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::time::Instant;

use neuroaxis_core::{LanguageTag, ThoughtNode, ThoughtSpeechAct};
use serde::{Deserialize, Serialize};

use crate::discourse::segment_clauses;
use crate::engine::CognitiveEngine;
use crate::inner_voice::LeveltSelfMonitor;
use crate::thought_realizer::ThoughtIrRealizer;

pub const M138_DIALOGUE_FLUID_SUITE_VERSION: &str = "m138-dialogue-fluid-v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DialogueFluidCategory {
    CompoundGreetingAffect,
    QaFollowup,
    ContrastCorrection,
    Comparison,
    PersonalStatement,
    MetaDialogue,
    SpeakerSelfFact,
    UnknownAbstain,
}

impl DialogueFluidCategory {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::CompoundGreetingAffect => "compound_greeting_affect",
            Self::QaFollowup => "qa_followup",
            Self::ContrastCorrection => "contrast_correction",
            Self::Comparison => "comparison",
            Self::PersonalStatement => "personal_statement",
            Self::MetaDialogue => "meta_dialogue",
            Self::SpeakerSelfFact => "speaker_self_fact",
            Self::UnknownAbstain => "unknown_abstain",
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DialogueFluidTurnSpec {
    pub user_text: String,
    #[serde(default)]
    pub expect_followup_novel: bool,
    #[serde(default)]
    pub expect_affect_strained: bool,
    #[serde(default)]
    pub expect_correction: bool,
    #[serde(default)]
    pub expect_compare_split: bool,
    #[serde(default)]
    pub expect_personal_move: bool,
    #[serde(default)]
    pub expect_meta_recall: bool,
    #[serde(default)]
    pub expect_speaker_fact_contains: Option<String>,
    #[serde(default)]
    pub expect_clean_gap: bool,
    #[serde(default)]
    pub expect_greeting_and_affect: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DialogueFluidScenario {
    pub id: String,
    pub lang: String,
    pub category: DialogueFluidCategory,
    #[serde(default)]
    pub inject_strain_before_start: bool,
    pub turns: Vec<DialogueFluidTurnSpec>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DialogueFluidTurnResult {
    pub scenario_id: String,
    pub lang: String,
    pub category: DialogueFluidCategory,
    pub turn_idx: usize,
    pub user_text: String,
    pub ir_sexprs: Vec<String>,
    pub sentences: Vec<String>,
    pub reply: String,
    pub faithful: bool,
    pub fluent_faithful: bool,
    pub polarity_ok: bool,
    pub extra_entity_count: usize,
    pub gibberish_words: Vec<String>,
    pub degenerate: bool,
    pub tag_leak: bool,
    pub empty_ir: bool,
    pub sentence_gap: bool,
    pub raw_id_leak: bool,
    pub cross_lang_gloss_leak: bool,
    pub followup_repeat: bool,
    pub wordnet_fallback: bool,
    pub affect_mismatch: bool,
    pub ttfs_ms: f32,
    pub total_ms: f32,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DialogueFluidBrainMetrics {
    pub total_turns: usize,
    pub empty_speak_intents: usize,
    pub sentence_gaps: usize,
    pub raw_id_leaks: usize,
    pub cross_lang_gloss_leaks: usize,
    pub wordnet_fallbacks: usize,
    pub followup_turns: usize,
    pub followup_repeats: usize,
    pub followup_repeat_rate: f32,
    pub compound_greeting_affect_hits: usize,
    pub compound_greeting_affect_total: usize,
    pub compound_greeting_affect_pct: f32,
    pub contrast_correction_hits: usize,
    pub contrast_correction_total: usize,
    pub contrast_correction_pct: f32,
    pub compare_split_hits: usize,
    pub compare_split_total: usize,
    pub compare_split_pct: f32,
    pub personal_stmt_hits: usize,
    pub personal_stmt_total: usize,
    pub personal_stmt_pct: f32,
    pub meta_dialogue_hits: usize,
    pub meta_dialogue_total: usize,
    pub meta_dialogue_pct: f32,
    pub affect_alignment_hits: usize,
    pub affect_alignment_total: usize,
    pub affect_alignment_pct: f32,
    pub speaker_fact_hits: usize,
    pub speaker_fact_total: usize,
    pub speaker_fact_pct: f32,
    pub clean_gap_hits: usize,
    pub clean_gap_total: usize,
    pub clean_gap_pct: f32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DialogueFluidRealizerMetrics {
    pub total_sentences: usize,
    pub faithful_turns: usize,
    pub faithful_pct: f32,
    pub fluent_faithful_turns: usize,
    pub fluent_faithful_pct: f32,
    pub polarity_inversions: usize,
    pub extra_entity_cases: usize,
    pub gibberish_tokens: usize,
    pub degenerate_cases: usize,
    pub tag_leaks: usize,
    pub distinct_2: f32,
    pub repeated_opener_pct: f32,
    pub ttfs_ms: f32,
    pub mean_ms_per_sentence: f32,
    pub p95_ms_per_sentence: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DialogueFluidBenchReport {
    pub suite_version: String,
    pub model_id: String,
    pub endpoint_or_ckpt: String,
    pub brain_only: bool,
    pub scenario_count: usize,
    pub turn_count: usize,
    pub model_size_mib: f32,
    pub vram_mib: f32,
    pub zero_mem_writes: bool,
    pub brain: DialogueFluidBrainMetrics,
    pub realizer: DialogueFluidRealizerMetrics,
    pub by_lang: BTreeMap<String, f32>,
    pub by_category: BTreeMap<String, f32>,
    pub turns: Vec<DialogueFluidTurnResult>,
}

/// Builds the fixed 24-scenario EN/PT/ES/DE live conversational fluidity suite.
pub fn build_m138_dialogue_fluid_suite() -> Vec<DialogueFluidScenario> {
    vec![
        // 1–4: Compound greetings + affect (EN/PT/ES/DE, 2 baseline + 2 strained)
        DialogueFluidScenario {
            id: "greet_affect_en_calm".to_string(),
            lang: "en".to_string(),
            category: DialogueFluidCategory::CompoundGreetingAffect,
            inject_strain_before_start: false,
            turns: vec![DialogueFluidTurnSpec {
                user_text: "Hi! How are you doing today?".to_string(),
                expect_greeting_and_affect: true,
                ..Default::default()
            }],
        },
        DialogueFluidScenario {
            id: "greet_affect_pt_strained".to_string(),
            lang: "pt".to_string(),
            category: DialogueFluidCategory::CompoundGreetingAffect,
            inject_strain_before_start: true,
            turns: vec![DialogueFluidTurnSpec {
                user_text: "Oi! Como você está hoje?".to_string(),
                expect_greeting_and_affect: true,
                expect_affect_strained: true,
                ..Default::default()
            }],
        },
        DialogueFluidScenario {
            id: "greet_affect_es_calm".to_string(),
            lang: "es".to_string(),
            category: DialogueFluidCategory::CompoundGreetingAffect,
            inject_strain_before_start: false,
            turns: vec![DialogueFluidTurnSpec {
                user_text: "¡Hola! ¿Cómo estás hoy?".to_string(),
                expect_greeting_and_affect: true,
                ..Default::default()
            }],
        },
        DialogueFluidScenario {
            id: "greet_affect_de_strained".to_string(),
            lang: "de".to_string(),
            category: DialogueFluidCategory::CompoundGreetingAffect,
            inject_strain_before_start: true,
            turns: vec![DialogueFluidTurnSpec {
                user_text: "Hallo! Wie geht es dir heute?".to_string(),
                expect_greeting_and_affect: true,
                expect_affect_strained: true,
                ..Default::default()
            }],
        },
        // 5–8: Q&A + "Tell me more" follow-ups (EN/PT/ES/DE)
        DialogueFluidScenario {
            id: "qa_followup_en_water".to_string(),
            lang: "en".to_string(),
            category: DialogueFluidCategory::QaFollowup,
            inject_strain_before_start: false,
            turns: vec![
                DialogueFluidTurnSpec {
                    user_text: "What is water?".to_string(),
                    ..Default::default()
                },
                DialogueFluidTurnSpec {
                    user_text: "Tell me more about it.".to_string(),
                    expect_followup_novel: true,
                    ..Default::default()
                },
                DialogueFluidTurnSpec {
                    user_text: "Tell me more.".to_string(),
                    expect_followup_novel: true,
                    ..Default::default()
                },
            ],
        },
        DialogueFluidScenario {
            id: "qa_followup_pt_agua".to_string(),
            lang: "pt".to_string(),
            category: DialogueFluidCategory::QaFollowup,
            inject_strain_before_start: false,
            turns: vec![
                DialogueFluidTurnSpec {
                    user_text: "O que é água?".to_string(),
                    ..Default::default()
                },
                DialogueFluidTurnSpec {
                    user_text: "Me conte mais sobre isso.".to_string(),
                    expect_followup_novel: true,
                    ..Default::default()
                },
            ],
        },
        DialogueFluidScenario {
            id: "qa_followup_es_agua".to_string(),
            lang: "es".to_string(),
            category: DialogueFluidCategory::QaFollowup,
            inject_strain_before_start: false,
            turns: vec![
                DialogueFluidTurnSpec {
                    user_text: "¿Qué es el agua?".to_string(),
                    ..Default::default()
                },
                DialogueFluidTurnSpec {
                    user_text: "Cuéntame más sobre eso.".to_string(),
                    expect_followup_novel: true,
                    ..Default::default()
                },
            ],
        },
        DialogueFluidScenario {
            id: "qa_followup_de_wasser".to_string(),
            lang: "de".to_string(),
            category: DialogueFluidCategory::QaFollowup,
            inject_strain_before_start: false,
            turns: vec![
                DialogueFluidTurnSpec {
                    user_text: "Was ist Wasser?".to_string(),
                    ..Default::default()
                },
                DialogueFluidTurnSpec {
                    user_text: "Erzähl mir mehr darüber.".to_string(),
                    expect_followup_novel: true,
                    ..Default::default()
                },
            ],
        },
        // 9–11: Contrast belief corrections (EN/PT/ES)
        DialogueFluidScenario {
            id: "contrast_corr_en_whale".to_string(),
            lang: "en".to_string(),
            category: DialogueFluidCategory::ContrastCorrection,
            inject_strain_before_start: false,
            turns: vec![
                DialogueFluidTurnSpec {
                    user_text: "Is a whale a fish?".to_string(),
                    ..Default::default()
                },
                DialogueFluidTurnSpec {
                    user_text: "Actually, a whale is a mammal, not a fish.".to_string(),
                    expect_correction: true,
                    ..Default::default()
                },
                DialogueFluidTurnSpec {
                    user_text: "Is a whale a mammal?".to_string(),
                    ..Default::default()
                },
            ],
        },
        DialogueFluidScenario {
            id: "contrast_corr_pt_baleia".to_string(),
            lang: "pt".to_string(),
            category: DialogueFluidCategory::ContrastCorrection,
            inject_strain_before_start: false,
            turns: vec![
                DialogueFluidTurnSpec {
                    user_text: "Uma baleia é um peixe?".to_string(),
                    ..Default::default()
                },
                DialogueFluidTurnSpec {
                    user_text: "Na verdade, uma baleia é um mamífero, não um peixe.".to_string(),
                    expect_correction: true,
                    ..Default::default()
                },
                DialogueFluidTurnSpec {
                    user_text: "Uma baleia é um mamífero?".to_string(),
                    ..Default::default()
                },
            ],
        },
        DialogueFluidScenario {
            id: "contrast_corr_es_ballena".to_string(),
            lang: "es".to_string(),
            category: DialogueFluidCategory::ContrastCorrection,
            inject_strain_before_start: false,
            turns: vec![
                DialogueFluidTurnSpec {
                    user_text: "¿Una ballena es un pez?".to_string(),
                    ..Default::default()
                },
                DialogueFluidTurnSpec {
                    user_text: "En realidad, una ballena es un mamífero, no un pez.".to_string(),
                    expect_correction: true,
                    ..Default::default()
                },
            ],
        },
        // 12–14: Shared + contrasting comparisons (EN/PT/DE)
        DialogueFluidScenario {
            id: "compare_en_cat_dog".to_string(),
            lang: "en".to_string(),
            category: DialogueFluidCategory::Comparison,
            inject_strain_before_start: false,
            turns: vec![DialogueFluidTurnSpec {
                user_text: "Compare a cat and a dog.".to_string(),
                expect_compare_split: true,
                ..Default::default()
            }],
        },
        DialogueFluidScenario {
            id: "compare_pt_gato_cachorro".to_string(),
            lang: "pt".to_string(),
            category: DialogueFluidCategory::Comparison,
            inject_strain_before_start: false,
            turns: vec![DialogueFluidTurnSpec {
                user_text: "Compare um gato e um cachorro.".to_string(),
                expect_compare_split: true,
                ..Default::default()
            }],
        },
        DialogueFluidScenario {
            id: "compare_de_katze_hund".to_string(),
            lang: "de".to_string(),
            category: DialogueFluidCategory::Comparison,
            inject_strain_before_start: false,
            turns: vec![DialogueFluidTurnSpec {
                user_text: "Vergleiche eine Katze und einen Hund.".to_string(),
                expect_compare_split: true,
                ..Default::default()
            }],
        },
        // 15–17: Personal / emotional statements (EN/PT/ES)
        DialogueFluidScenario {
            id: "personal_en_tired".to_string(),
            lang: "en".to_string(),
            category: DialogueFluidCategory::PersonalStatement,
            inject_strain_before_start: false,
            turns: vec![DialogueFluidTurnSpec {
                user_text: "I am tired after working all day on my project.".to_string(),
                expect_personal_move: true,
                ..Default::default()
            }],
        },
        DialogueFluidScenario {
            id: "personal_pt_cansado".to_string(),
            lang: "pt".to_string(),
            category: DialogueFluidCategory::PersonalStatement,
            inject_strain_before_start: false,
            turns: vec![DialogueFluidTurnSpec {
                user_text: "Estou cansado depois de trabalhar o dia todo no meu projeto.".to_string(),
                expect_personal_move: true,
                ..Default::default()
            }],
        },
        DialogueFluidScenario {
            id: "personal_es_cansado".to_string(),
            lang: "es".to_string(),
            category: DialogueFluidCategory::PersonalStatement,
            inject_strain_before_start: false,
            turns: vec![DialogueFluidTurnSpec {
                user_text: "Estoy cansado después de trabajar todo el día en mi proyecto.".to_string(),
                expect_personal_move: true,
                ..Default::default()
            }],
        },
        // 18–19: Meta-dialogue recap (EN/PT)
        DialogueFluidScenario {
            id: "meta_recap_en".to_string(),
            lang: "en".to_string(),
            category: DialogueFluidCategory::MetaDialogue,
            inject_strain_before_start: false,
            turns: vec![
                DialogueFluidTurnSpec {
                    user_text: "Water is essential for life.".to_string(),
                    ..Default::default()
                },
                DialogueFluidTurnSpec {
                    user_text: "What did we just talk about?".to_string(),
                    expect_meta_recall: true,
                    ..Default::default()
                },
            ],
        },
        DialogueFluidScenario {
            id: "meta_recap_pt".to_string(),
            lang: "pt".to_string(),
            category: DialogueFluidCategory::MetaDialogue,
            inject_strain_before_start: false,
            turns: vec![
                DialogueFluidTurnSpec {
                    user_text: "Água é essencial para a vida.".to_string(),
                    ..Default::default()
                },
                DialogueFluidTurnSpec {
                    user_text: "Sobre o que acabamos de falar?".to_string(),
                    expect_meta_recall: true,
                    ..Default::default()
                },
            ],
        },
        // 20–21: Speaker self-facts (EN/PT)
        DialogueFluidScenario {
            id: "speaker_fact_en".to_string(),
            lang: "en".to_string(),
            category: DialogueFluidCategory::SpeakerSelfFact,
            inject_strain_before_start: false,
            turns: vec![
                DialogueFluidTurnSpec {
                    user_text: "My name is Eduardo and I live in Germany.".to_string(),
                    ..Default::default()
                },
                DialogueFluidTurnSpec {
                    user_text: "Where do I live?".to_string(),
                    expect_speaker_fact_contains: Some("germany".to_string()),
                    ..Default::default()
                },
                DialogueFluidTurnSpec {
                    user_text: "What is my name?".to_string(),
                    expect_speaker_fact_contains: Some("eduardo".to_string()),
                    ..Default::default()
                },
            ],
        },
        DialogueFluidScenario {
            id: "speaker_fact_pt".to_string(),
            lang: "pt".to_string(),
            category: DialogueFluidCategory::SpeakerSelfFact,
            inject_strain_before_start: false,
            turns: vec![
                DialogueFluidTurnSpec {
                    user_text: "Meu nome é Eduardo e eu moro na Alemanha.".to_string(),
                    ..Default::default()
                },
                DialogueFluidTurnSpec {
                    user_text: "Onde eu moro?".to_string(),
                    expect_speaker_fact_contains: Some("alemanha".to_string()),
                    ..Default::default()
                },
            ],
        },
        // 22–24: Unknown entities & abstentions (EN/DE/ES)
        DialogueFluidScenario {
            id: "unknown_en_glorpvex".to_string(),
            lang: "en".to_string(),
            category: DialogueFluidCategory::UnknownAbstain,
            inject_strain_before_start: false,
            turns: vec![DialogueFluidTurnSpec {
                user_text: "What is glorpvex?".to_string(),
                expect_clean_gap: true,
                ..Default::default()
            }],
        },
        DialogueFluidScenario {
            id: "unknown_de_zynthor".to_string(),
            lang: "de".to_string(),
            category: DialogueFluidCategory::UnknownAbstain,
            inject_strain_before_start: false,
            turns: vec![DialogueFluidTurnSpec {
                user_text: "Mein Freund Zynthor arbeitet hier.".to_string(),
                expect_clean_gap: true,
                ..Default::default()
            }],
        },
        DialogueFluidScenario {
            id: "abstain_es_cousin".to_string(),
            lang: "es".to_string(),
            category: DialogueFluidCategory::UnknownAbstain,
            inject_strain_before_start: false,
            turns: vec![DialogueFluidTurnSpec {
                user_text: "¿Dónde vive mi primo?".to_string(),
                expect_clean_gap: true,
                ..Default::default()
            }],
        },
    ]
}

/// Exported corpus strings for strict `M138-3` SFT 13-gram deduplication against
/// `m138-dialogue-fluid-v1`.
pub fn dialogue_fluid_eval_dedup_texts() -> Vec<String> {
    let mut out = Vec::new();
    for sc in build_m138_dialogue_fluid_suite() {
        for t in sc.turns {
            out.push(t.user_text);
        }
    }
    out
}

fn is_sentence_gap(gap: &str) -> bool {
    let g = gap.trim();
    g.split_whitespace().count() >= 4 || g.contains('?') || g.contains("don't know")
}

fn is_cross_lang_gloss_leak(lang: &str, ir_sexpr: &str) -> bool {
    if lang.eq_ignore_ascii_case("en") {
        return false;
    }
    let lc = ir_sexpr.to_lowercase();
    lc.contains("\"é um(a)\"")
        || lc.contains("\"binary compound\"")
        || lc.contains("\"faz parte de\"")
}

fn has_leaked_tag(text: &str) -> bool {
    let lc = text.to_lowercase();
    [
        "(thought",
        "(speak",
        ":act ",
        ":link ",
        ":reg ",
        ":strict-verbatim",
        "</ir>",
        "<ir>",
        "</ctx>",
        "<ctx>",
    ]
    .iter()
    .any(|tok| lc.contains(tok))
}

fn is_degenerate(text: &str) -> bool {
    let t = text.trim();
    if t.is_empty() {
        return true;
    }
    let toks: Vec<&str> = t.split_whitespace().collect();
    if toks.len() >= 8 {
        let unique: BTreeSet<String> = toks.iter().map(|w| w.to_lowercase()).collect();
        if (unique.len() as f32 / toks.len() as f32) < 0.35 {
            return true;
        }
    }
    toks.windows(3).any(|w| {
        w[0].eq_ignore_ascii_case(w[1]) && w[1].eq_ignore_ascii_case(w[2])
    })
}

fn compute_distinct_2(texts: &[String]) -> f32 {
    let mut total = 0usize;
    let mut unique: BTreeSet<(String, String)> = BTreeSet::new();
    for text in texts {
        let toks: Vec<String> = text
            .to_lowercase()
            .split_whitespace()
            .map(|t| t.trim_matches(|c: char| !c.is_alphanumeric()).to_string())
            .filter(|t| !t.is_empty())
            .collect();
        for w in toks.windows(2) {
            total += 1;
            unique.insert((w[0].clone(), w[1].clone()));
        }
    }
    if total == 0 {
        0.0
    } else {
        unique.len() as f32 / total as f32
    }
}

fn compute_repeated_opener_pct(replies: &[String]) -> f32 {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut total = 0usize;
    for r in replies {
        let opener: String = r
            .to_lowercase()
            .split_whitespace()
            .take(2)
            .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()))
            .filter(|w| !w.is_empty())
            .collect::<Vec<_>>()
            .join(" ");
        if !opener.is_empty() {
            *counts.entry(opener).or_insert(0) += 1;
            total += 1;
        }
    }
    if total == 0 {
        return 0.0;
    }
    let repeats: usize = counts.values().filter(|&&c| c > 1).map(|&c| c - 1).sum();
    (repeats as f32 / total as f32) * 100.0
}

fn percentile_sorted(sorted: &[f32], p: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f32 * p).ceil() as usize)
        .saturating_sub(1)
        .min(sorted.len() - 1);
    sorted[idx]
}

fn is_fluent_reply(text: &str, faithful: bool, gib_count: usize, degen: bool, tag_leak: bool) -> bool {
    faithful
        && gib_count == 0
        && !degen
        && !tag_leak
        && text.split_whitespace().count() >= 3
        && !text.trim().is_empty()
}

/// Runs the 24-scenario live multi-turn `dialogue-fluid` benchmark against `engine` and an
/// optional `realizer` (pass `None` for `--brain-only`).
///
/// Always restores `EngineEvalSnapshot` after every scenario so caller state is untouched.
pub fn run_dialogue_fluid_bench(
    engine: &mut CognitiveEngine,
    realizer: Option<&dyn ThoughtIrRealizer>,
    model_id: &str,
    endpoint_or_ckpt: &str,
    model_size_mib: f32,
    vram_mib: f32,
    surface_lexicon_path: Option<&Path>,
) -> Result<DialogueFluidBenchReport, String> {
    let surface_lexicon = surface_lexicon_path
        .filter(|p| p.is_file())
        .and_then(|p| crate::inner_voice::SurfaceLexicon::load_tsv(p).ok());

    let base_snap = engine.snapshot_for_eval();
    let mem_counts_before = (
        engine.memory().concept_count(),
        engine.memory().relations().len(),
        engine.memory().episodes().len(),
        engine.memory().concept_programs().procedural_skill_count(),
    );
    let brain_only = realizer.is_none();
    let scenarios = build_m138_dialogue_fluid_suite();

    let mut turn_results = Vec::new();
    let mut brain = DialogueFluidBrainMetrics::default();
    let mut realizer_m = DialogueFluidRealizerMetrics::default();
    let mut sent_latencies = Vec::new();
    let mut all_sentences = Vec::new();
    let mut all_replies = Vec::new();
    let mut by_lang_acc: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut by_cat_acc: BTreeMap<String, (usize, usize)> = BTreeMap::new();

    for sc in &scenarios {
        engine.restore_from_eval_snapshot(base_snap.clone());
        let lang = LanguageTag::new(&sc.lang);
        engine.set_preferred_lang(lang.clone());

        if sc.inject_strain_before_start {
            // Public objective external cue only (Invariant 4 — never mutates private affect state).
            engine.report_affect_external(1.0, -1.0, 0.0);
        }

        let mut prev_ir_props: BTreeSet<String> = BTreeSet::new();
        for (turn_idx, turn_spec) in sc.turns.iter().enumerate() {
            let tel = engine
                .step_user_turn(&lang, &turn_spec.user_text)
                .map_err(|e| format!("step_user_turn failed ({}): {e}", sc.id))?;
            let _ = &segment_clauses;
            let plan = tel.turn_speech_plan.clone().unwrap_or_else(|| {
                let ir = tel.thought_ir.clone().unwrap_or_else(|| {
                    engine.build_thought_ir(
                        &tel,
                        &turn_spec.user_text,
                        engine.discourse_memory().current_speaker().map(|(id, _)| *id),
                    )
                });
                neuroaxis_core::TurnSpeechPlan {
                    steps: vec![
                        neuroaxis_core::ThoughtStepAction::Speak(
                            neuroaxis_core::SpeakIntent::from_thought_ir(&ir),
                        ),
                        neuroaxis_core::ThoughtStepAction::Yield,
                    ],
                }
            });
            let intents: Vec<&neuroaxis_core::SpeakIntent> = plan.speak_intents().collect();
            let ir_sexprs: Vec<String> = intents.iter().map(|it| it.to_sexpr()).collect();
            let ir_sexpr = ir_sexprs.join(" | ");
            let empty_ir = intents.is_empty()
                || intents.iter().any(|it| {
                    it.nodes.is_empty() && it.act != neuroaxis_core::SpeakAct::Greet
                });
            let raw_id_leak = plan.has_raw_unnamed_id_leak();
            let cross_lang_gloss_leak = is_cross_lang_gloss_leak(&sc.lang, &ir_sexpr);
            let sentence_gap = intents.iter().any(|it| {
                it.nodes.iter().any(|n| match n {
                    ThoughtNode::EpistemicState { gap, .. } => {
                        gap.as_deref().is_some_and(is_sentence_gap)
                    }
                    _ => false,
                })
            });
            let wordnet_fallback = (turn_spec.expect_personal_move
                || turn_spec.expect_meta_recall)
                && intents.iter().any(|it| {
                    it.nodes.iter().any(|n| {
                        matches!(n, ThoughtNode::Proposition { predicate_label, .. } if predicate_label == "is a" || predicate_label == "is-a")
                    })
                });

            // Track props for follow-up repetition detection.
            let mut cur_props: BTreeSet<String> = BTreeSet::new();
            for it in &intents {
                for n in &it.nodes {
                    if let ThoughtNode::Proposition {
                        subject,
                        predicate_label,
                        object,
                        ..
                    } = n
                    {
                        cur_props.insert(format!(
                            "{}|{}|{}",
                            subject.to_sexpr().to_lowercase(),
                            predicate_label.to_lowercase(),
                            object.to_sexpr().to_lowercase()
                        ));
                    }
                }
            }
            let followup_repeat = turn_spec.expect_followup_novel
                && !cur_props.is_empty()
                && cur_props.iter().all(|p| prev_ir_props.contains(p));
            prev_ir_props.extend(cur_props);

            brain.total_turns += 1;
            if empty_ir {
                brain.empty_speak_intents += 1;
            }
            if sentence_gap {
                brain.sentence_gaps += 1;
            }
            if raw_id_leak {
                brain.raw_id_leaks += 1;
            }
            if cross_lang_gloss_leak {
                brain.cross_lang_gloss_leaks += 1;
            }
            if wordnet_fallback {
                brain.wordnet_fallbacks += 1;
            }
            if turn_spec.expect_followup_novel {
                brain.followup_turns += 1;
                if followup_repeat {
                    brain.followup_repeats += 1;
                }
            }
            if turn_spec.expect_greeting_and_affect {
                brain.compound_greeting_affect_total += 1;
                let has_greet = intents.iter().any(|it| it.act == neuroaxis_core::SpeakAct::Greet);
                let has_aff = intents.iter().any(|it| it.act == neuroaxis_core::SpeakAct::ShareAffect);
                if has_greet && has_aff {
                    brain.compound_greeting_affect_hits += 1;
                }
            }
            if turn_spec.expect_correction {
                brain.contrast_correction_total += 1;
                if !empty_ir
                    && intents
                        .iter()
                        .any(|it| it.act == neuroaxis_core::SpeakAct::AcknowledgeCorrection)
                {
                    brain.contrast_correction_hits += 1;
                }
            }
            if turn_spec.expect_compare_split {
                brain.compare_split_total += 1;
                let has_diff = intents
                    .iter()
                    .any(|it| it.act == neuroaxis_core::SpeakAct::CompareDifference);
                let has_contrast = intents.iter().any(|it| {
                    it.nodes.iter().any(|n| matches!(n, ThoughtNode::Contrast { .. }))
                });
                if has_diff && has_contrast {
                    brain.compare_split_hits += 1;
                }
            }
            if turn_spec.expect_personal_move {
                brain.personal_stmt_total += 1;
                if !wordnet_fallback
                    && intents.iter().any(|it| {
                        matches!(
                            it.act,
                            neuroaxis_core::SpeakAct::Empathize
                                | neuroaxis_core::SpeakAct::AcknowledgeStatement
                        )
                    })
                {
                    brain.personal_stmt_hits += 1;
                }
            }
            if turn_spec.expect_meta_recall {
                brain.meta_dialogue_total += 1;
                if !wordnet_fallback
                    && intents
                        .iter()
                        .any(|it| it.act == neuroaxis_core::SpeakAct::RecallEpisode)
                {
                    brain.meta_dialogue_hits += 1;
                }
            }
            if let Some(ref needle) = turn_spec.expect_speaker_fact_contains {
                brain.speaker_fact_total += 1;
                if ir_sexpr.to_lowercase().contains(&needle.to_lowercase()) {
                    brain.speaker_fact_hits += 1;
                }
            }
            if turn_spec.expect_clean_gap {
                brain.clean_gap_total += 1;
                if !sentence_gap {
                    brain.clean_gap_hits += 1;
                }
            }
            let _ = ThoughtSpeechAct::SocialGreeting;

            let mut reply = String::new();
            let mut sentences = Vec::new();
            let mut faithful = !empty_ir && !raw_id_leak && !sentence_gap && !cross_lang_gloss_leak;
            let mut polarity_ok = true;
            let mut extra_entity_count = 0usize;
            let mut gibberish_words = Vec::new();
            let mut degenerate = false;
            let mut tag_leak = false;
            let mut ttfs_ms = 0.0f32;
            let mut total_ms = 0.0f32;
            let mut warnings = Vec::new();
            let mut affect_mismatch = false;

            if let Some(r) = realizer {
                let t_turn = Instant::now();
                let mut first_sent_ms: Option<f32> = None;
                let mut turn_faithful = !empty_ir;
                let mut turn_pol_ok = true;
                let mut turn_extra = 0usize;
                let mut turn_gib: Vec<String> = Vec::new();
                let mut turn_degen = false;
                let mut turn_tag_leak = false;
                let mut turn_warnings: Vec<String> = Vec::new();
                let mut streamed_texts: Vec<String> = Vec::new();
                let mut on_sent = |idx: usize, cur_intent: &neuroaxis_core::SpeakIntent, ut: &crate::thought_realizer::RealizedUtterance| {
                    let elapsed = t_turn.elapsed().as_secs_f32() * 1000.0;
                    if idx == 0 && first_sent_ms.is_none() {
                        first_sent_ms = Some(elapsed);
                    }
                    sent_latencies.push(ut.latency_ms);
                    realizer_m.total_sentences += 1;
                    streamed_texts.push(ut.text.clone());
                    all_sentences.push(ut.text.clone());
                    let rep = crate::thought_realizer::verify_speak_intent_faithfulness(
                        cur_intent, &ut.text,
                    );
                    if !rep.faithful {
                        turn_faithful = false;
                    }
                    if !rep.polarity_ok {
                        turn_pol_ok = false;
                    }
                    turn_extra += rep.extra_entities.len();
                    turn_warnings.extend(rep.warnings);
                    let copy_spans = cur_intent.collect_grounding_spans();
                    let gib = LeveltSelfMonitor::unknown_gibberish_words(
                        &ut.text,
                        &sc.lang,
                        &copy_spans,
                        &cur_intent.strict_verbatim,
                        surface_lexicon.as_ref(),
                        Some(engine.memory()),
                    );
                    turn_gib.extend(gib);
                    if is_degenerate(&ut.text) {
                        turn_degen = true;
                    }
                    if has_leaked_tag(&ut.text) {
                        turn_tag_leak = true;
                    }
                };
                let plan_is_direct_ack = plan.speak_intents().any(|it| {
                    matches!(
                        it.act,
                        neuroaxis_core::SpeakAct::AcknowledgeTeach
                            | neuroaxis_core::SpeakAct::AcknowledgeCorrection
                    )
                });
                if engine.discourse_director().is_some()
                    && !plan_is_direct_ack
                    && engine.last_qa_result().is_some()
                {
                    let thought = neuroaxis_core::ThoughtState {
                        epoch: tel.epoch,
                        elapsed_ms: 0,
                        step_latency_ms: 0.0,
                        preferred_lang: lang.clone(),
                        is_idle: false,
                        idle_streak: 0,
                        sleep_cycles: 0,
                        telemetry: tel.clone(),
                        context_state: engine.context_state().to_vec(),
                        memory_stats: neuroaxis_core::RuntimeMemoryStats::default(),
                    };
                    let _ = crate::discourse_planner::plan_and_realize_turn_reentrant_readonly(
                        engine,
                        &thought,
                        &turn_spec.user_text,
                        None,
                        None,
                        None,
                        r,
                        &mut on_sent,
                    )
                    .map_err(|e| format!("plan_and_realize_turn_reentrant_readonly failed ({} t{turn_idx}): {e}", sc.id))?;
                } else {
                    let _ = r
                        .realize_speak_plan_streaming(&plan, &mut on_sent)
                        .map_err(|e| format!("realize_speak_plan_streaming failed ({} t{turn_idx}): {e}", sc.id))?;
                }
                total_ms = t_turn.elapsed().as_secs_f32() * 1000.0;
                ttfs_ms = first_sent_ms.unwrap_or(total_ms);
                reply = streamed_texts.join(" ");
                sentences = streamed_texts;
                all_replies.push(reply.clone());
                faithful = turn_faithful;
                polarity_ok = turn_pol_ok;
                extra_entity_count = turn_extra;
                gibberish_words = turn_gib;
                degenerate = turn_degen;
                tag_leak = turn_tag_leak;
                warnings = turn_warnings;
                if !polarity_ok {
                    realizer_m.polarity_inversions += 1;
                }
                if extra_entity_count > 0 {
                    realizer_m.extra_entity_cases += 1;
                }
                realizer_m.gibberish_tokens += gibberish_words.len();
                if degenerate {
                    realizer_m.degenerate_cases += 1;
                }
                if tag_leak {
                    realizer_m.tag_leaks += 1;
                }
            }

            if turn_spec.expect_affect_strained {
                brain.affect_alignment_total += 1;
                let expected_mood = neuroaxis_core::honest_affect_mood_label(&tel.affect);
                let lc_reply = reply.to_lowercase();
                let lc_ir = ir_sexpr.to_lowercase();
                let ir_is_strained = expected_mood != "calm"
                    && lc_ir.contains(&format!("\"{expected_mood}\""));
                let reply_says_calm_when_strained = lc_reply.contains("i am calm")
                    || lc_reply.contains("estou calm")
                    || lc_reply.contains("ich bin ruhig")
                    || lc_reply.contains("estoy tranquilo");
                affect_mismatch = !ir_is_strained || reply_says_calm_when_strained;
                if affect_mismatch {
                    warnings.push(format!(
                        "expected_mood={expected_mood} affect_snap pain={:.2} overload={:.2} hazard={:.2} val={:.2} fatigue={:.2}",
                        tel.affect.pain,
                        tel.affect.overload_pain,
                        tel.affect.hazard_pain,
                        tel.affect.valence,
                        tel.affect.fatigue,
                    ));
                }
                if !affect_mismatch {
                    brain.affect_alignment_hits += 1;
                }
            }

            let fluent_faithful = if brain_only {
                faithful && !followup_repeat && !wordnet_fallback && !affect_mismatch
            } else {
                is_fluent_reply(&reply, faithful, gibberish_words.len(), degenerate, tag_leak)
            };

            if faithful {
                realizer_m.faithful_turns += 1;
            }
            if fluent_faithful {
                realizer_m.fluent_faithful_turns += 1;
            }

            let le = by_lang_acc.entry(sc.lang.clone()).or_insert((0, 0));
            le.1 += 1;
            if fluent_faithful {
                le.0 += 1;
            }
            let ce = by_cat_acc
                .entry(sc.category.as_str().to_string())
                .or_insert((0, 0));
            ce.1 += 1;
            if fluent_faithful {
                ce.0 += 1;
            }

            turn_results.push(DialogueFluidTurnResult {
                scenario_id: sc.id.clone(),
                lang: sc.lang.clone(),
                category: sc.category,
                turn_idx,
                user_text: turn_spec.user_text.clone(),
                ir_sexprs,
                sentences,
                reply,
                faithful,
                fluent_faithful,
                polarity_ok,
                extra_entity_count,
                gibberish_words,
                degenerate,
                tag_leak,
                empty_ir,
                sentence_gap,
                raw_id_leak,
                cross_lang_gloss_leak,
                followup_repeat,
                wordnet_fallback,
                affect_mismatch,
                ttfs_ms,
                total_ms,
                warnings,
            });
        }
    }

    engine.restore_from_eval_snapshot(base_snap);
    let mem_counts_after = (
        engine.memory().concept_count(),
        engine.memory().relations().len(),
        engine.memory().episodes().len(),
        engine.memory().concept_programs().procedural_skill_count(),
    );
    let zero_mem_writes = mem_counts_before == mem_counts_after;

    let pct = |h: usize, t: usize| if t == 0 { 100.0 } else { (h as f32 / t as f32) * 100.0 };
    brain.followup_repeat_rate = if brain.followup_turns == 0 {
        0.0
    } else {
        brain.followup_repeats as f32 / brain.followup_turns as f32
    };
    brain.compound_greeting_affect_pct =
        pct(brain.compound_greeting_affect_hits, brain.compound_greeting_affect_total);
    brain.contrast_correction_pct =
        pct(brain.contrast_correction_hits, brain.contrast_correction_total);
    brain.compare_split_pct = pct(brain.compare_split_hits, brain.compare_split_total);
    brain.personal_stmt_pct = pct(brain.personal_stmt_hits, brain.personal_stmt_total);
    brain.meta_dialogue_pct = pct(brain.meta_dialogue_hits, brain.meta_dialogue_total);
    brain.affect_alignment_pct = pct(brain.affect_alignment_hits, brain.affect_alignment_total);
    brain.speaker_fact_pct = pct(brain.speaker_fact_hits, brain.speaker_fact_total);
    brain.clean_gap_pct = pct(brain.clean_gap_hits, brain.clean_gap_total);

    realizer_m.faithful_pct = pct(realizer_m.faithful_turns, brain.total_turns);
    realizer_m.fluent_faithful_pct = pct(realizer_m.fluent_faithful_turns, brain.total_turns);
    realizer_m.distinct_2 = compute_distinct_2(&all_sentences);
    realizer_m.repeated_opener_pct = compute_repeated_opener_pct(&all_replies);
    if !sent_latencies.is_empty() {
        let sum: f32 = sent_latencies.iter().sum();
        realizer_m.mean_ms_per_sentence = sum / sent_latencies.len() as f32;
        let ttfs_vals: Vec<f32> = turn_results.iter().filter(|t| t.ttfs_ms > 0.0).map(|t| t.ttfs_ms).collect();
        realizer_m.ttfs_ms = if ttfs_vals.is_empty() {
            realizer_m.mean_ms_per_sentence
        } else {
            ttfs_vals.iter().sum::<f32>() / ttfs_vals.len() as f32
        };
        let mut sorted = sent_latencies.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        realizer_m.p95_ms_per_sentence = percentile_sorted(&sorted, 0.95);
    }

    let by_lang = by_lang_acc
        .into_iter()
        .map(|(k, (h, t))| (k, pct(h, t)))
        .collect();
    let by_category = by_cat_acc
        .into_iter()
        .map(|(k, (h, t))| (k, pct(h, t)))
        .collect();

    Ok(DialogueFluidBenchReport {
        suite_version: M138_DIALOGUE_FLUID_SUITE_VERSION.to_string(),
        model_id: model_id.to_string(),
        endpoint_or_ckpt: endpoint_or_ckpt.to_string(),
        brain_only,
        scenario_count: scenarios.len(),
        turn_count: brain.total_turns,
        model_size_mib,
        vram_mib,
        zero_mem_writes,
        brain,
        realizer: realizer_m,
        by_lang,
        by_category,
        turns: turn_results,
    })
}

pub fn print_dialogue_fluid_report(report: &DialogueFluidBenchReport, show_samples: bool) {
    println!(
        "=== M138 Dialogue Fluidity Benchmark ({}) ===",
        report.suite_version
    );
    println!(
        "Model: {} ({}) | mode={} | scenarios={} turns={} | zero_mem_writes={}",
        report.model_id,
        report.endpoint_or_ckpt,
        if report.brain_only { "brain-only" } else { "end-to-end" },
        report.scenario_count,
        report.turn_count,
        report.zero_mem_writes,
    );
    let b = &report.brain;
    println!(
        "Brain SpeakPlan:\n  empty_ir={} sentence_gaps={} raw_id_leaks={} cross_lang_gloss_leaks={} wordnet_fallbacks={}\n  followup_repeat={:.1}% ({}/{}) | compound_greet_affect={:.1}% | contrast_corr={:.1}% | compare_split={:.1}%\n  personal_stmt={:.1}% | meta_dialogue={:.1}% | speaker_fact={:.1}% | clean_gap={:.1}% | affect_align={:.1}%",
        b.empty_speak_intents,
        b.sentence_gaps,
        b.raw_id_leaks,
        b.cross_lang_gloss_leaks,
        b.wordnet_fallbacks,
        b.followup_repeat_rate * 100.0,
        b.followup_repeats,
        b.followup_turns,
        b.compound_greeting_affect_pct,
        b.contrast_correction_pct,
        b.compare_split_pct,
        b.personal_stmt_pct,
        b.meta_dialogue_pct,
        b.speaker_fact_pct,
        b.clean_gap_pct,
        b.affect_alignment_pct,
    );
    if !report.brain_only {
        let r = &report.realizer;
        println!(
            "Realizer:\n  faithful={:.1}% ({}/{}) | fluent_faithful={:.1}% ({}/{})\n  pol_inv={} extra_ent={} gib_tok={} degen={} tag_leaks={}\n  distinct_2={:.3} repeated_opener={:.1}% | ttfs={:.1}ms mean={:.1}ms/sent p95={:.1}ms | size={:.1}MiB vram={:.1}MiB",
            r.faithful_pct,
            r.faithful_turns,
            report.turn_count,
            r.fluent_faithful_pct,
            r.fluent_faithful_turns,
            report.turn_count,
            r.polarity_inversions,
            r.extra_entity_cases,
            r.gibberish_tokens,
            r.degenerate_cases,
            r.tag_leaks,
            r.distinct_2,
            r.repeated_opener_pct,
            r.ttfs_ms,
            r.mean_ms_per_sentence,
            r.p95_ms_per_sentence,
            report.model_size_mib,
            report.vram_mib,
        );
    }
    if show_samples {
        println!("\n--- Sample Live Transcripts ---");
        for t in &report.turns {
            let status = if t.fluent_faithful { "PASS" } else { "FAIL" };
            println!(
                "[{status}] {} ({}) t{}: U: \"{}\"",
                t.scenario_id, t.lang, t.turn_idx, t.user_text
            );
            for s in &t.ir_sexprs {
                println!("   IR: {s}");
            }
            if !report.brain_only {
                println!("   A : \"{}\"", t.reply);
            }
            if !t.warnings.is_empty() || t.empty_ir || t.sentence_gap || t.followup_repeat || t.wordnet_fallback || t.affect_mismatch || t.cross_lang_gloss_leak {
                println!(
                    "   FLAGS: empty={} gap={} gloss_leak={} repeat={} wn_fb={} affect_mis={} warnings={}",
                    t.empty_ir,
                    t.sentence_gap,
                    t.cross_lang_gloss_leak,
                    t.followup_repeat,
                    t.wordnet_fallback,
                    t.affect_mismatch,
                    t.warnings.join("; "),
                );
            }
        }
    }
}

pub fn print_dialogue_fluid_comparison(
    base: &DialogueFluidBenchReport,
    cand: &DialogueFluidBenchReport,
) {
    println!("\n=== M138 Dialogue Fluidity Delta vs Baseline ===");
    println!(
        "  faithful:        {:.1}% -> {:.1}% ({:+.1} pp)",
        base.realizer.faithful_pct,
        cand.realizer.faithful_pct,
        cand.realizer.faithful_pct - base.realizer.faithful_pct,
    );
    println!(
        "  fluent_faithful: {:.1}% -> {:.1}% ({:+.1} pp)",
        base.realizer.fluent_faithful_pct,
        cand.realizer.fluent_faithful_pct,
        cand.realizer.fluent_faithful_pct - base.realizer.fluent_faithful_pct,
    );
    println!(
        "  empty_ir:        {} -> {}",
        base.brain.empty_speak_intents, cand.brain.empty_speak_intents
    );
    println!(
        "  sentence_gaps:   {} -> {}",
        base.brain.sentence_gaps, cand.brain.sentence_gaps
    );
    println!(
        "  distinct_2:      {:.3} -> {:.3}",
        base.realizer.distinct_2, cand.realizer.distinct_2
    );
    println!(
        "  repeated_opener: {:.1}% -> {:.1}%",
        base.realizer.repeated_opener_pct, cand.realizer.repeated_opener_pct
    );
    println!(
        "  mean_ms/sent:    {:.1}ms -> {:.1}ms",
        base.realizer.mean_ms_per_sentence, cand.realizer.mean_ms_per_sentence
    );
}
