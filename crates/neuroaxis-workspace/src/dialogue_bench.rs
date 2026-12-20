//! Milestone 97 `bench dialogue`: held-out multilingual (`EN`/`PT`/`ES`/`DE`) diagnostic suite for
//! spurious concept minting on typos/pronouns, lexical mirroring, clarification on unknown words,
//! and lexical/factual repair (`DIALOGUE-1`, `R-242`, `R-244`).
//!
//! Every dialogue runs on a fresh [`EngineEvalSnapshot`](crate::engine) and is rolled back
//! afterwards, so the suite never contaminates the live session (Invariant 7).

use std::collections::BTreeMap;
use std::time::Instant;

use neuroaxis_core::{CognitiveAction, ConceptId, LanguageTag, SensoryInput, normalize_token};
use neuroaxis_memory::{AssociativeMemory, RelationSource};
use serde::{Deserialize, Serialize};

use crate::engine::CognitiveEngine;
use crate::model::WorkspaceError;

/// Embedded hand-built suite (`60` dialogues, `15` per language). Kept in-repo because `data/`
/// is git-ignored and the suite must be reproducible across machines.
const SUITE_JSONL: &str = include_str!("dialogue_bench_suite.jsonl");

/// Minimum relation weight counted as a held belief by relation probes (HumanDirect AGM
/// contraction multiplies weight by `0.25`).
const PROBE_RELATION_MIN_WEIGHT: f32 = 0.30;

#[derive(Debug, Clone, Deserialize)]
struct DialogueCase {
    id: String,
    lang: String,
    category: String,
    turns: Vec<TurnSpec>,
    #[serde(default)]
    probes: Vec<Probe>,
}

#[derive(Debug, Clone, Deserialize)]
struct TurnSpec {
    text: String,
    /// Surfaces that must neither be minted, newly bound, nor activate their pre-existing
    /// (lexically ambiguous) concepts in this turn.
    #[serde(default)]
    no_mint: Vec<String>,
    /// `Some(true)`: turn must ask for clarification; `Some(false)`: must not.
    #[serde(default)]
    clarify: Option<bool>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum Probe {
    Label {
        surface: String,
        expect: String,
    },
    Relation {
        subject: String,
        target: String,
        present: bool,
    },
}

/// Pass/total counter.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq)]
pub struct Tally {
    pub hits: usize,
    pub total: usize,
}

impl Tally {
    fn add(&mut self, hit: bool) {
        self.total += 1;
        if hit {
            self.hits += 1;
        }
    }

    /// Hit rate in percent (`0.0` when empty).
    pub fn pct(&self) -> f32 {
        if self.total == 0 {
            0.0
        } else {
            100.0 * self.hits as f32 / self.total as f32
        }
    }
}

/// Per-scope (overall or per-language) dialogue metrics.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq)]
pub struct DialogueMetrics {
    /// Hits = spurious mints on `no_mint` surfaces (lower is better).
    pub spurious_mint: Tally,
    /// Hits = clarification asked on turns expecting one.
    pub clarify_on_unknown: Tally,
    /// Hits = clarification asked on teach-control turns that must not clarify (lower is better).
    pub over_clarify: Tally,
    /// Hits = `label_for` mirrors the partner's surface form.
    pub lexical_mirror: Tally,
    /// Hits = lexical/factual correction probes satisfied.
    pub repair: Tally,
    /// Hits = teach-control relation probes satisfied (guards against over-gating).
    pub teach_control: Tally,
}

/// Full `bench dialogue` report.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DialogueBenchReport {
    pub dialogues: usize,
    pub turns: usize,
    pub overall: DialogueMetrics,
    pub per_lang: BTreeMap<String, DialogueMetrics>,
    /// Probes skipped because their surfaces were unknown before the dialogue (a mirror or
    /// repair probe on a word the system never knew would only measure minting).
    pub skipped_probes: usize,
    pub failures: Vec<String>,
    pub elapsed_secs: f64,
}

impl DialogueBenchReport {
    pub fn spurious_concept_mint_rate(&self) -> f32 {
        self.overall.spurious_mint.pct()
    }
    pub fn lexical_mirror_rate(&self) -> f32 {
        self.overall.lexical_mirror.pct()
    }
    pub fn clarify_on_unknown_pct(&self) -> f32 {
        self.overall.clarify_on_unknown.pct()
    }
    pub fn repair_accuracy(&self) -> f32 {
        self.overall.repair.pct()
    }
}

fn parse_suite() -> Result<Vec<DialogueCase>, WorkspaceError> {
    SUITE_JSONL
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            serde_json::from_str::<DialogueCase>(l)
                .map_err(|e| WorkspaceError::Store(format!("dialogue suite parse error: {e}")))
        })
        .collect()
}

/// Returns `true` when `action` asks the dialogue partner for clarification.
fn is_clarification(action: &CognitiveAction) -> bool {
    matches!(
        action,
        CognitiveAction::AskQuestion { .. } | CognitiveAction::Clarify { .. }
    )
}

fn candidates(mem: &AssociativeMemory, lang: &LanguageTag, surface: &str) -> Vec<ConceptId> {
    mem.resolve_lexeme(lang, surface)
        .into_iter()
        .map(|(c, _)| mem.canonical_id(c))
        .collect()
}

fn relation_held(mem: &AssociativeMemory, lang: &LanguageTag, subj: &str, tgt: &str) -> bool {
    let targets = candidates(mem, lang, tgt);
    candidates(mem, lang, subj).into_iter().any(|s| {
        mem.relations_for(s)
            .into_iter()
            .any(|(_, t, w)| w >= PROBE_RELATION_MIN_WEIGHT && targets.contains(&t))
    })
}

/// Runs the embedded suite against `engine`, rolling back after every dialogue.
pub fn run_dialogue_bench(
    engine: &mut CognitiveEngine,
) -> Result<DialogueBenchReport, WorkspaceError> {
    let cases = parse_suite()?;
    let t0 = Instant::now();
    let mut report = DialogueBenchReport {
        dialogues: cases.len(),
        ..DialogueBenchReport::default()
    };
    for case in &cases {
        let lang = LanguageTag::new(&case.lang);
        let known_before: Vec<bool> = case
            .probes
            .iter()
            .map(|p| match p {
                Probe::Label { surface, .. } => {
                    !candidates(engine.memory(), &lang, surface).is_empty()
                }
                Probe::Relation {
                    subject, target, ..
                } => {
                    case.category == "teach_control"
                        || [subject, target]
                            .iter()
                            .all(|s| !candidates(engine.memory(), &lang, s).is_empty())
                }
            })
            .collect();
        let snap = engine.snapshot_for_eval();
        engine.clear_discourse_memory();
        engine.set_preferred_lang(lang.clone());
        let mut m = DialogueMetrics::default();
        for (ti, turn) in case.turns.iter().enumerate() {
            report.turns += 1;
            let before: Vec<(String, Vec<ConceptId>)> = turn
                .no_mint
                .iter()
                .map(|s| (normalize_token(s), candidates(engine.memory(), &lang, s)))
                .collect();
            let tel = engine.step_with_source(
                SensoryInput::Utterance {
                    lang: lang.clone(),
                    text: turn.text.clone(),
                },
                RelationSource::HumanDirect,
            )?;
            for (surf, prev) in &before {
                let induced = tel.actions.iter().any(|a| {
                    matches!(a, CognitiveAction::InduceConcept { surface, .. } if normalize_token(surface) == *surf)
                });
                let grew = candidates(engine.memory(), &lang, surf)
                    .iter()
                    .any(|c| !prev.contains(c));
                let hits: Vec<&str> = tel
                    .active_concepts
                    .iter()
                    .filter(|(c, _, _)| prev.contains(&engine.memory().canonical_id(*c)))
                    .map(|(_, l, _)| l.as_str())
                    .collect();
                let activated = !hits.is_empty();
                let spurious = induced || grew || activated;
                m.spurious_mint.add(spurious);
                if spurious {
                    report.failures.push(format!(
                        "{}#{ti}: spurious mint/activation of '{surf}' (induced={induced}, grew={grew}, activated={hits:?})",
                        case.id
                    ));
                }
            }
            if let Some(want) = turn.clarify {
                let asked = tel.actions.iter().any(is_clarification);
                if want {
                    m.clarify_on_unknown.add(asked);
                    if !asked {
                        report
                            .failures
                            .push(format!("{}#{ti}: expected clarification", case.id));
                    }
                } else {
                    m.over_clarify.add(asked);
                    if asked {
                        report
                            .failures
                            .push(format!("{}#{ti}: unexpected clarification", case.id));
                    }
                }
            }
        }
        for (probe, known) in case.probes.iter().zip(known_before) {
            if !known {
                report.skipped_probes += 1;
                continue;
            }
            let mem = engine.memory();
            let (ok, desc) = match probe {
                Probe::Label { surface, expect } => {
                    let got = candidates(mem, &lang, surface)
                        .first()
                        .map(|&c| mem.label_for(c, &lang));
                    (
                        got.as_deref() == Some(normalize_token(expect).as_str()),
                        format!("label('{surface}') = {got:?}, want '{expect}'"),
                    )
                }
                Probe::Relation {
                    subject,
                    target,
                    present,
                } => {
                    let held = relation_held(mem, &lang, subject, target);
                    (
                        held == *present,
                        format!("relation {subject} -> {target} held={held}, want {present}"),
                    )
                }
            };
            match case.category.as_str() {
                "mirror" => m.lexical_mirror.add(ok),
                "lexical_correction" | "factual_correction" => m.repair.add(ok),
                "teach_control" => m.teach_control.add(ok),
                _ => {}
            }
            if !ok {
                report.failures.push(format!("{}: {desc}", case.id));
            }
        }
        engine.restore_from_eval_snapshot(snap);
        merge(&mut report.overall, &m);
        merge(report.per_lang.entry(case.lang.clone()).or_default(), &m);
    }
    report.elapsed_secs = t0.elapsed().as_secs_f64();
    Ok(report)
}

fn merge(dst: &mut DialogueMetrics, src: &DialogueMetrics) {
    for (d, s) in [
        (&mut dst.spurious_mint, src.spurious_mint),
        (&mut dst.clarify_on_unknown, src.clarify_on_unknown),
        (&mut dst.over_clarify, src.over_clarify),
        (&mut dst.lexical_mirror, src.lexical_mirror),
        (&mut dst.repair, src.repair),
        (&mut dst.teach_control, src.teach_control),
    ] {
        d.hits += s.hits;
        d.total += s.total;
    }
}

fn metrics_row(scope: &str, m: &DialogueMetrics) -> String {
    let f = |t: Tally| format!("{:5.1}% ({}/{})", t.pct(), t.hits, t.total);
    format!(
        "{scope:<8} | mint {} | clarify {} | over-clarify {} | mirror {} | repair {} | teach {}",
        f(m.spurious_mint),
        f(m.clarify_on_unknown),
        f(m.over_clarify),
        f(m.lexical_mirror),
        f(m.repair),
        f(m.teach_control)
    )
}

/// Prints a human-readable summary of `report`.
pub fn print_dialogue_bench_report(report: &DialogueBenchReport) {
    println!(
        "=== M97 bench dialogue: {} dialogues, {} turns, {} probes skipped (unknown pre-dialogue), {:.1}s ===",
        report.dialogues, report.turns, report.skipped_probes, report.elapsed_secs
    );
    println!("{}", metrics_row("overall", &report.overall));
    for (lang, m) in &report.per_lang {
        println!("{}", metrics_row(lang, m));
    }
    println!(
        "spurious_concept_mint_rate={:.1}% lexical_mirror_rate={:.1}% clarify_on_unknown={:.1}% repair_accuracy={:.1}%",
        report.spurious_concept_mint_rate(),
        report.lexical_mirror_rate(),
        report.clarify_on_unknown_pct(),
        report.repair_accuracy()
    );
    for f in &report.failures {
        println!("  FAIL {f}");
    }
}

/// Prints `cur - base` deltas for the headline metrics.
pub fn print_dialogue_bench_comparison(base: &DialogueBenchReport, cur: &DialogueBenchReport) {
    let rows = [
        (
            "spurious_concept_mint_rate",
            base.spurious_concept_mint_rate(),
            cur.spurious_concept_mint_rate(),
        ),
        (
            "lexical_mirror_rate",
            base.lexical_mirror_rate(),
            cur.lexical_mirror_rate(),
        ),
        (
            "clarify_on_unknown",
            base.clarify_on_unknown_pct(),
            cur.clarify_on_unknown_pct(),
        ),
        (
            "over_clarify",
            base.overall.over_clarify.pct(),
            cur.overall.over_clarify.pct(),
        ),
        (
            "repair_accuracy",
            base.repair_accuracy(),
            cur.repair_accuracy(),
        ),
        (
            "teach_control",
            base.overall.teach_control.pct(),
            cur.overall.teach_control.pct(),
        ),
    ];
    println!("=== bench dialogue A/B (base -> cur) ===");
    for (name, b, c) in rows {
        println!("{name:<28} {b:6.1}% -> {c:6.1}% ({:+.1} pp)", c - b);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_suite_has_60_balanced_dialogues() {
        let cases = parse_suite().expect("suite parses");
        assert_eq!(cases.len(), 60);
        for lang in ["en", "pt", "es", "de"] {
            assert_eq!(
                cases.iter().filter(|c| c.lang == lang).count(),
                15,
                "{lang}"
            );
        }
        let mut ids: Vec<&str> = cases.iter().map(|c| c.id.as_str()).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), 60, "dialogue ids must be unique");
    }
}
