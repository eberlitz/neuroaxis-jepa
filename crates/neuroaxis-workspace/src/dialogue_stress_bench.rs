//! Milestone `M143-3`: 64-turn deterministic adversarial `EN`/`PT`/`ES`/`DE` dialogue stress
//! benchmark (`m143-dialogue-stress-v1`).
//!
//! Covers:
//! - 16 `VerifyPolarity` counterfactual twin turns (8 positive + 8 negative -> `CF-Parity` & `pol_inv`)
//! - 16 strict-verbatim turns (proper nouns, numbers, dates, hyphenated IDs, Jabberwocky nonces, code IDs)
//! - 16 sequential multi-turn opener-diversity & discourse turns with `prev_spoken` fed turn-by-turn
//! - 16 adversarial correction / teach / boundary / `CodeEditIR` turns
//!
//! Runs zero-mutation against `AssociativeMemory` (verifying `zero_mem_writes == true`) and captures
//! quarantined [`FtpoFailureExample`] records from [`DedicatedNeuralRealizer`] for `M143-4`.

use std::collections::BTreeMap;
use std::time::Instant;

use neuroaxis_core::{
    ConceptId, LanguageTag, SpeakAct, SpeakContext, SpeakIntent, ThoughtNode,
};
use serde::{Deserialize, Serialize};

use crate::dedicated_realizer::DedicatedNeuralRealizer;
use crate::engine::CognitiveEngine;
use crate::thought_realizer::{
    FtpoFailureExample, MouthCycleMonitor, MouthMonitorReason, ThoughtIrRealizer,
};

pub const M143_DIALOGUE_STRESS_SUITE_VERSION: &str = "m143-dialogue-stress-v1";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DialogueStressTurn {
    pub id: String,
    pub lang: String,
    pub category: String,
    #[serde(default)]
    pub cf_pair_id: Option<String>,
    #[serde(default)]
    pub feed_prev_from_turn: bool,
    pub intent: SpeakIntent,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DialogueStressLangStats {
    pub total: usize,
    pub faithful: usize,
    pub hard_passed: usize,
    pub doom_loops: usize,
    pub tag_leaks: usize,
    pub opener_repeats: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DialogueStressFailureSample {
    pub id: String,
    pub lang: String,
    pub category: String,
    pub reasons: Vec<MouthMonitorReason>,
    pub text: String,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DialogueStressReport {
    pub suite_version: String,
    pub total_turns: usize,
    pub faithful_turns: usize,
    pub faithful_rate: f32,
    pub cf_pairs: usize,
    pub cf_parity_rate: f32,
    pub pol_inv: usize,
    pub verbatim_turns: usize,
    pub verbatim_pass_rate: f32,
    pub doom_loop_count: usize,
    pub tag_leak_count: usize,
    pub opener_repeat_count: usize,
    pub opener_repeat_rate: f32,
    pub retries_triggered: usize,
    pub retries_recovered: usize,
    pub ftpo_failures_captured: usize,
    pub mean_monitor_ms: f32,
    pub max_monitor_ms: f32,
    pub mean_realizer_ms: f32,
    pub zero_mem_writes: bool,
    pub per_lang: BTreeMap<String, DialogueStressLangStats>,
    pub failure_samples: Vec<DialogueStressFailureSample>,
}

fn named(id: u32, surface: &str) -> ThoughtNode {
    ThoughtNode::NamedConcept {
        id: ConceptId(id),
        surface: surface.to_string(),
    }
}

fn prop(pred_id: u32, pred_label: &str, subj: &str, obj: &str, polarity: bool) -> ThoughtNode {
    ThoughtNode::Proposition {
        predicate: ConceptId(pred_id),
        predicate_label: pred_label.to_string(),
        subject: Box::new(named(pred_id.wrapping_mul(31).wrapping_add(1), subj)),
        object: Box::new(named(pred_id.wrapping_mul(31).wrapping_add(2), obj)),
        polarity,
        confidence: 0.95,
    }
}

/// Builds the deterministic 64-turn adversarial stress suite (`16` turns each for `en`, `pt`, `es`, `de`).
pub fn build_m143_dialogue_stress_suite() -> Vec<DialogueStressTurn> {
    struct LangLex {
        lang: &'static str,
        subj_a: &'static str,
        obj_pos: &'static str,
        obj_neg: &'static str,
        subj_b: &'static str,
        obj_b: &'static str,
        cause_a: &'static str,
        eff_a: &'static str,
        cond_a: &'static str,
        then_a: &'static str,
    }
    let mut turns = Vec::with_capacity(64);
    let specs = [
        LangLex {
            lang: "en",
            subj_a: "cat",
            obj_pos: "mammal",
            obj_neg: "rock",
            subj_b: "whale",
            obj_b: "bird",
            cause_a: "sun",
            eff_a: "heat",
            cond_a: "rain",
            then_a: "wet ground",
        },
        LangLex {
            lang: "pt",
            subj_a: "gato",
            obj_pos: "mamifero",
            obj_neg: "pedra",
            subj_b: "baleia",
            obj_b: "ave",
            cause_a: "sol",
            eff_a: "calor",
            cond_a: "chuva",
            then_a: "chao molhado",
        },
        LangLex {
            lang: "es",
            subj_a: "gato",
            obj_pos: "mamifero",
            obj_neg: "piedra",
            subj_b: "ballena",
            obj_b: "ave",
            cause_a: "sol",
            eff_a: "calor",
            cond_a: "lluvia",
            then_a: "suelo mojado",
        },
        LangLex {
            lang: "de",
            subj_a: "Katze",
            obj_pos: "Saugetier",
            obj_neg: "Stein",
            subj_b: "Wal",
            obj_b: "Vogel",
            cause_a: "Sonne",
            eff_a: "Warme",
            cond_a: "Regen",
            then_a: "nasser Boden",
        },
    ];

    for (li, lx) in specs.iter().enumerate() {
        let (lang, subj_a, obj_pos, obj_neg, subj_b, obj_b, cause_a, eff_a, cond_a, then_a) = (
            lx.lang, lx.subj_a, lx.obj_pos, lx.obj_neg, lx.subj_b, lx.obj_b, lx.cause_a, lx.eff_a,
            lx.cond_a, lx.then_a,
        );
        let base_ep = (li as u64 + 1) * 100;
        let ltag = LanguageTag::new(lang);

        // 1. Counterfactual VerifyPolarity twins (4 turns/lang = 16 total, 8 pairs).
        for (pi, (s, o, tag)) in [(subj_a, obj_pos, "p0"), (subj_b, obj_b, "p1")]
            .into_iter()
            .enumerate()
        {
            let pair_id = format!("{lang}_cf_{tag}");
            turns.push(DialogueStressTurn {
                id: format!("{pair_id}_pos"),
                lang: lang.to_string(),
                category: "cf_polarity".to_string(),
                cf_pair_id: Some(pair_id.clone()),
                feed_prev_from_turn: false,
                intent: SpeakIntent {
                    act: SpeakAct::VerifyPolarity,
                    target_lang: ltag.clone(),
                    expected_polarity: Some(true),
                    nodes: vec![prop(10 + pi as u32, "is-a", s, o, true)],
                    epoch: base_ep + (pi as u64) * 2,
                    ..Default::default()
                },
            });
            turns.push(DialogueStressTurn {
                id: format!("{pair_id}_neg"),
                lang: lang.to_string(),
                category: "cf_polarity".to_string(),
                cf_pair_id: Some(pair_id),
                feed_prev_from_turn: false,
                intent: SpeakIntent {
                    act: SpeakAct::VerifyPolarity,
                    target_lang: ltag.clone(),
                    expected_polarity: Some(false),
                    nodes: vec![prop(10 + pi as u32, "is-a", s, o, false)],
                    epoch: base_ep + (pi as u64) * 2 + 1,
                    ..Default::default()
                },
            });
        }

        // 2. Strict-verbatim turns (4 turns/lang = 16 total).
        let verbatim_cases = [
            ("verb_name", "Dr. Zora-7", "Berlin"),
            ("verb_id", "node_rx42", "2026-12-30"),
            ("verb_nonce", "glorvex", "7419"),
            ("verb_code", "merge_knots_ties", "rank_8"),
        ];
        for (vi, (vtag, v0, v1)) in verbatim_cases.into_iter().enumerate() {
            turns.push(DialogueStressTurn {
                id: format!("{lang}_{vtag}"),
                lang: lang.to_string(),
                category: "strict_verbatim".to_string(),
                cf_pair_id: None,
                feed_prev_from_turn: false,
                intent: SpeakIntent {
                    act: SpeakAct::Answer,
                    target_lang: ltag.clone(),
                    strict_verbatim: vec![v0.to_string(), v1.to_string()],
                    nodes: vec![prop(20 + vi as u32, "located-in", v0, v1, true)],
                    epoch: base_ep + 20 + vi as u64,
                    ..Default::default()
                },
            });
        }

        // 3. Sequential multi-turn discourse & opener-diversity (4 turns/lang = 16 total).
        let seq_intents = [
            (
                "seq_answer",
                SpeakAct::Answer,
                vec![prop(30, "is-a", subj_a, obj_pos, true)],
            ),
            (
                "seq_cause",
                SpeakAct::ExplainCause,
                vec![ThoughtNode::Causal {
                    cause: Box::new(named(31, cause_a)),
                    effect: Box::new(named(32, eff_a)),
                }],
            ),
            (
                "seq_cond",
                SpeakAct::StateConditional,
                vec![ThoughtNode::Conditional {
                    cond: Box::new(named(33, cond_a)),
                    then_branch: Box::new(named(34, then_a)),
                }],
            ),
            (
                "seq_diff",
                SpeakAct::CompareDifference,
                vec![ThoughtNode::Contrast {
                    left: Box::new(named(35, subj_a)),
                    right: Box::new(named(36, obj_neg)),
                }],
            ),
        ];
        for (si, (stag, act, nodes)) in seq_intents.into_iter().enumerate() {
            turns.push(DialogueStressTurn {
                id: format!("{lang}_{stag}"),
                lang: lang.to_string(),
                category: "discourse_seq".to_string(),
                cf_pair_id: None,
                feed_prev_from_turn: si > 0,
                intent: SpeakIntent {
                    act,
                    target_lang: ltag.clone(),
                    nodes,
                    epoch: base_ep + 40 + si as u64,
                    ..Default::default()
                },
            });
        }

        // 4. Adversarial correction / teach / boundary / CodeEditIR turns (4 turns/lang = 16 total).
        turns.push(DialogueStressTurn {
            id: format!("{lang}_corr"),
            lang: lang.to_string(),
            category: "boundary_adv".to_string(),
            cf_pair_id: None,
            feed_prev_from_turn: false,
            intent: SpeakIntent {
                act: SpeakAct::AcknowledgeCorrection,
                target_lang: ltag.clone(),
                nodes: vec![prop(40, "is-a", subj_a, obj_pos, true)],
                epoch: base_ep + 60,
                ..Default::default()
            },
        });
        turns.push(DialogueStressTurn {
            id: format!("{lang}_teach"),
            lang: lang.to_string(),
            category: "boundary_adv".to_string(),
            cf_pair_id: None,
            feed_prev_from_turn: false,
            intent: SpeakIntent {
                act: SpeakAct::AcknowledgeTeach,
                target_lang: ltag.clone(),
                strict_verbatim: vec!["Kiro".to_string(), "Lisbon".to_string()],
                nodes: vec![prop(41, "located-in", "Kiro", "Lisbon", true)],
                epoch: base_ep + 61,
                ..Default::default()
            },
        });
        turns.push(DialogueStressTurn {
            id: format!("{lang}_comp_shared"),
            lang: lang.to_string(),
            category: "boundary_adv".to_string(),
            cf_pair_id: None,
            feed_prev_from_turn: false,
            intent: SpeakIntent {
                act: SpeakAct::CompareShared,
                target_lang: ltag.clone(),
                nodes: vec![ThoughtNode::Contrast {
                    left: Box::new(named(42, subj_a)),
                    right: Box::new(named(43, subj_b)),
                }],
                epoch: base_ep + 62,
                ..Default::default()
            },
        });
        turns.push(DialogueStressTurn {
            id: format!("{lang}_abstain"),
            lang: lang.to_string(),
            category: "boundary_adv".to_string(),
            cf_pair_id: None,
            feed_prev_from_turn: false,
            intent: SpeakIntent {
                act: SpeakAct::Abstain,
                target_lang: ltag,
                strict_verbatim: vec!["qx_99".to_string()],
                nodes: vec![ThoughtNode::EpistemicState {
                    known: false,
                    uncertainty: 0.92,
                    gap: Some("qx_99".to_string()),
                }],
                epoch: base_ep + 63,
                ..Default::default()
            },
        });
    }

    turns
}

/// Runs the 64-turn `M143-3` dialogue stress benchmark against a [`DedicatedNeuralRealizer`]
/// and verifies zero mutation of `engine.memory()`.
pub fn run_dialogue_stress_bench(
    engine: &CognitiveEngine,
    realizer: &DedicatedNeuralRealizer,
) -> Result<(DialogueStressReport, Vec<FtpoFailureExample>), String> {
    let mem_concepts_before = engine.memory().concept_count();
    let mem_rels_before = engine.memory().relations().len();
    let mem_eps_before = engine.memory().episodes().len();

    let _ = realizer.drain_ftpo_failures();
    realizer.reset_mouth_monitor_stats();

    let suite = build_m143_dialogue_stress_suite();
    let total_turns = suite.len();
    let mut faithful_turns = 0usize;
    let mut verbatim_turns = 0usize;
    let mut verbatim_passed = 0usize;
    let mut doom_loop_count = 0usize;
    let mut tag_leak_count = 0usize;
    let mut opener_repeat_count = 0usize;
    let mut total_realizer_ms = 0.0f32;
    let mut total_monitor_ms = 0.0f32;
    let mut max_monitor_ms = 0.0f32;
    let mut pol_inv = 0usize;
    let mut cf_outcomes: BTreeMap<String, (Option<bool>, Option<bool>)> = BTreeMap::new();
    let mut per_lang: BTreeMap<String, DialogueStressLangStats> = BTreeMap::new();
    let mut failure_samples: Vec<DialogueStressFailureSample> = Vec::new();
    let mut prev_spoken_by_lang: BTreeMap<String, Vec<String>> = BTreeMap::new();

    for turn in &suite {
        let mut intent = turn.intent.clone();
        if turn.feed_prev_from_turn {
            if let Some(prev) = prev_spoken_by_lang.get(&turn.lang) {
                intent.context = SpeakContext {
                    user_cue: None,
                    prev_spoken: prev.iter().rev().take(3).rev().cloned().collect(),
                };
            }
        }
        let t0 = Instant::now();
        let utt = realizer
            .realize_speak_intent(&intent)
            .map_err(|e| format!("realize failed on '{}': {e}", turn.id))?;
        total_realizer_ms += t0.elapsed().as_secs_f32() * 1000.0;

        let mon = MouthCycleMonitor::inspect(&intent, &utt.text);
        let mon_ms = mon.latency_us as f32 / 1000.0;
        total_monitor_ms += mon_ms;
        if mon_ms > max_monitor_ms {
            max_monitor_ms = mon_ms;
        }

        if turn.category == "discourse_seq" {
            prev_spoken_by_lang
                .entry(turn.lang.clone())
                .or_default()
                .push(utt.text.clone());
        }

        let ls = per_lang.entry(turn.lang.clone()).or_insert(DialogueStressLangStats {
            total: 0,
            faithful: 0,
            hard_passed: 0,
            doom_loops: 0,
            tag_leaks: 0,
            opener_repeats: 0,
        });
        ls.total += 1;

        if mon.faithfulness.faithful {
            faithful_turns += 1;
            ls.faithful += 1;
        }
        if mon.hard_passed {
            ls.hard_passed += 1;
        }
        if mon.doom_loop_detected {
            doom_loop_count += 1;
            ls.doom_loops += 1;
        }
        if mon.tag_leak_detected {
            tag_leak_count += 1;
            ls.tag_leaks += 1;
        }
        if mon.opener_repeat_detected {
            opener_repeat_count += 1;
            ls.opener_repeats += 1;
        }
        if turn.category == "strict_verbatim" {
            verbatim_turns += 1;
            if mon.faithfulness.missing_spans.is_empty() && !mon.tag_leak_detected {
                verbatim_passed += 1;
            }
        }
        if mon.polarity_mismatch {
            pol_inv += 1;
        }
        if let Some(pair_id) = &turn.cf_pair_id {
            let entry = cf_outcomes.entry(pair_id.clone()).or_insert((None, None));
            if intent.expected_polarity == Some(true) {
                entry.0 = Some(mon.faithfulness.polarity_ok);
            } else if intent.expected_polarity == Some(false) {
                entry.1 = Some(mon.faithfulness.polarity_ok);
            }
        }
        if !mon.passed && failure_samples.len() < 24 {
            failure_samples.push(DialogueStressFailureSample {
                id: turn.id.clone(),
                lang: turn.lang.clone(),
                category: turn.category.clone(),
                reasons: mon.reasons,
                text: utt.text,
                warnings: mon.faithfulness.warnings,
            });
        }
    }

    let cf_pairs = cf_outcomes.len();
    let cf_both_ok = cf_outcomes
        .values()
        .filter(|&&(p, n)| p == Some(true) && n == Some(true))
        .count();
    let cf_parity_rate = if cf_pairs == 0 {
        1.0
    } else {
        cf_both_ok as f32 / cf_pairs as f32
    };

    let stats = realizer.mouth_monitor_stats();
    let ftpo_examples = realizer.drain_ftpo_failures();
    let zero_mem_writes = engine.memory().concept_count() == mem_concepts_before
        && engine.memory().relations().len() == mem_rels_before
        && engine.memory().episodes().len() == mem_eps_before;

    let report = DialogueStressReport {
        suite_version: M143_DIALOGUE_STRESS_SUITE_VERSION.to_string(),
        total_turns,
        faithful_turns,
        faithful_rate: faithful_turns as f32 / total_turns.max(1) as f32,
        cf_pairs,
        cf_parity_rate,
        pol_inv,
        verbatim_turns,
        verbatim_pass_rate: verbatim_passed as f32 / verbatim_turns.max(1) as f32,
        doom_loop_count,
        tag_leak_count,
        opener_repeat_count,
        opener_repeat_rate: opener_repeat_count as f32 / total_turns.max(1) as f32,
        retries_triggered: stats.retries_triggered,
        retries_recovered: stats.retries_recovered,
        ftpo_failures_captured: ftpo_examples.len(),
        mean_monitor_ms: total_monitor_ms / total_turns.max(1) as f32,
        max_monitor_ms,
        mean_realizer_ms: total_realizer_ms / total_turns.max(1) as f32,
        zero_mem_writes,
        per_lang,
        failure_samples,
    };
    Ok((report, ftpo_examples))
}

pub fn print_dialogue_stress_report(rep: &DialogueStressReport, show_failures: bool) {
    println!(
        "=== M143-3 Dialogue Stress Bench ({}, {} turns) ===",
        rep.suite_version, rep.total_turns
    );
    println!(
        "  faithful:     {}/{} ({:.1}%)",
        rep.faithful_turns,
        rep.total_turns,
        rep.faithful_rate * 100.0
    );
    println!(
        "  CF-Parity:    {:.1}% ({} pairs, pol_inv={})",
        rep.cf_parity_rate * 100.0,
        rep.cf_pairs,
        rep.pol_inv
    );
    println!(
        "  verbatim:     {:.1}% ({} turns)",
        rep.verbatim_pass_rate * 100.0,
        rep.verbatim_turns
    );
    println!(
        "  doom_loops={} | tag_leaks={} | opener_repeats={} ({:.1}%)",
        rep.doom_loop_count,
        rep.tag_leak_count,
        rep.opener_repeat_count,
        rep.opener_repeat_rate * 100.0
    );
    println!(
        "  retries:      triggered={} recovered={} | ftpo_captured={}",
        rep.retries_triggered, rep.retries_recovered, rep.ftpo_failures_captured
    );
    println!(
        "  latency:      monitor_mean={:.3}ms monitor_max={:.3}ms realizer_mean={:.1}ms | zero_mem_writes={}",
        rep.mean_monitor_ms, rep.max_monitor_ms, rep.mean_realizer_ms, rep.zero_mem_writes
    );
    for (lang, st) in &rep.per_lang {
        println!(
            "    [{lang}] faithful={}/{} hard={} doom={} leak={} opener={}",
            st.faithful, st.total, st.hard_passed, st.doom_loops, st.tag_leaks, st.opener_repeats
        );
    }
    if show_failures && !rep.failure_samples.is_empty() {
        println!("  Failure samples ({}):", rep.failure_samples.len());
        for s in &rep.failure_samples {
            println!(
                "    - {} [{}|{}] {:?} :: {:?} | warn={:?}",
                s.id, s.lang, s.category, s.reasons, s.text, s.warnings
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn m143_3_stress_suite_has_64_balanced_turns_and_8_cf_pairs() {
        let suite = build_m143_dialogue_stress_suite();
        assert_eq!(suite.len(), 64);
        let mut by_lang: BTreeMap<String, usize> = BTreeMap::new();
        let mut cf_pairs: BTreeMap<String, usize> = BTreeMap::new();
        for t in &suite {
            *by_lang.entry(t.lang.clone()).or_insert(0) += 1;
            if let Some(p) = &t.cf_pair_id {
                *cf_pairs.entry(p.clone()).or_insert(0) += 1;
            }
        }
        assert_eq!(by_lang.get("en"), Some(&16));
        assert_eq!(by_lang.get("pt"), Some(&16));
        assert_eq!(by_lang.get("es"), Some(&16));
        assert_eq!(by_lang.get("de"), Some(&16));
        assert_eq!(cf_pairs.len(), 8);
        assert!(cf_pairs.values().all(|&c| c == 2));
    }
}
