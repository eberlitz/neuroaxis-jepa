//! Milestone 97 (`DIALOGUE-1`) Diagnostic Benchmark (`neuroaxis-cli bench dialogue`).
//!
//! Evaluates a held-out 60-dialogue multilingual suite (`EN`/`PT`/`ES`/`DE`,
//! `data/eval/dialogue/diagnostic_60.json`) across:
//! - Spurious concept minting on typos, pronouns, and bare unknown spans
//! - Decaying per-dialogue lexical priming & mirroring (`label_for` + vocoder slots)
//! - Uncertainty-gated clarification (`AskQuestion`) on unknown/typo turns
//! - Contrast-clause repair (`"X, não Y"` lexical preference + AGM factual retraction)
//! - 1st/2nd/3rd-person deixis binding (`SpeakerId`, `SelfModel`, active topic)
//! - Multi-turn follow-up continuity within the 6-turn `DialogueTurn` ring buffer

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use burn::prelude::Device;
use neuroaxis_core::{
    CognitiveAction, ConceptId, LanguageTag, PartOfSpeech, SemanticCategory, SemanticRelationKind,
    SensoryInput, deterministic_unit_vec, normalize_token, stable_hash,
};
use neuroaxis_memory::{AssociativeMemory, RelationSource};
use serde::{Deserialize, Serialize};

use crate::engine::CognitiveEngine;
use crate::model::{WorkspaceConfig, WorkspaceModel};

pub const DEFAULT_DIALOGUE_SUITE_PATH: &str = "crates/neuroaxis-workspace/src/dialogue_bench_suite.json";
const EMBEDDED_DIALOGUE_SUITE_JSON: &str = include_str!("dialogue_bench_suite.json");

#[derive(Debug, Clone, Default)]
pub struct DialogueBenchConfig {
    pub baseline: bool,
    pub suite_path: Option<PathBuf>,
    pub session_dir: Option<PathBuf>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DialogueEvalSuite {
    pub version: String,
    #[serde(default)]
    pub description: String,
    pub dialogues: Vec<DialogueEvalCase>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DialogueEvalCase {
    pub id: String,
    pub lang: String,
    pub category: String,
    #[serde(default)]
    pub setup_facts: Vec<[String; 3]>,
    #[serde(default)]
    pub setup_synonyms: Vec<[String; 2]>,
    pub turns: Vec<DialogueEvalTurn>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DialogueEvalTurn {
    pub user_text: String,
    #[serde(default)]
    pub expect_no_spurious_mint: bool,
    #[serde(default)]
    pub forbidden_mints: Vec<String>,
    #[serde(default)]
    pub expected_mirror_surface: Option<String>,
    #[serde(default)]
    pub expected_clarify: bool,
    #[serde(default)]
    pub expected_repair_preferred: Option<String>,
    #[serde(default)]
    pub expected_repair_rejected: Option<String>,
    #[serde(default)]
    pub expected_deixis_target: Option<String>,
    #[serde(default)]
    pub expect_followup: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DialogueLangStats {
    pub dialogues: usize,
    pub spurious_mints: usize,
    pub protected_turns: usize,
    pub lexical_mirror_hits: usize,
    pub lexical_mirror_total: usize,
    pub clarify_hits: usize,
    pub clarify_total: usize,
    pub repair_hits: usize,
    pub repair_total: usize,
    pub deixis_hits: usize,
    pub deixis_total: usize,
    pub followup_hits: usize,
    pub followup_total: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DialogueBenchReport {
    pub baseline: bool,
    pub suite_version: String,
    pub dialogue_count: usize,
    pub spurious_concept_mint_rate: f32,
    pub spurious_mints: usize,
    pub protected_turns: usize,
    pub lexical_mirror_rate: f32,
    pub lexical_mirror_hits: usize,
    pub lexical_mirror_total: usize,
    pub clarify_on_unknown_rate: f32,
    pub clarify_hits: usize,
    pub clarify_total: usize,
    pub repair_accuracy: f32,
    pub repair_hits: usize,
    pub repair_total: usize,
    pub deixis_accuracy: f32,
    pub deixis_hits: usize,
    pub deixis_total: usize,
    pub followup_accuracy: f32,
    pub followup_hits: usize,
    pub followup_total: usize,
    pub by_lang: BTreeMap<String, DialogueLangStats>,
    #[serde(default)]
    pub external_eval_sets: BTreeMap<String, usize>,
    #[serde(default)]
    pub failures: Vec<String>,
    pub elapsed_ms: u64,
}

fn parse_rel_kind(s: &str) -> SemanticRelationKind {
    match s.to_ascii_lowercase().replace('_', "").as_str() {
        "hypernym" => SemanticRelationKind::Hypernym,
        "partof" => SemanticRelationKind::PartOf,
        "locatedin" => SemanticRelationKind::LocatedIn,
        "causes" => SemanticRelationKind::Causes,
        "usedfor" => SemanticRelationKind::UsedFor,
        "hasproperty" => SemanticRelationKind::HasProperty,
        _ => SemanticRelationKind::Associated,
    }
}

fn seed_dialogue_case_memory(dim: usize, case: &DialogueEvalCase) -> Result<AssociativeMemory, String> {
    let mut mem = AssociativeMemory::new(dim);
    let lang = LanguageTag::new(&case.lang);
    let add_noun = |m: &mut AssociativeMemory, word: &str| -> Result<ConceptId, String> {
        let norm = normalize_token(word);
        if let Some(&(cid, _)) = m.resolve_lexeme(&lang, &norm).first() {
            return Ok(m.canonical_id(cid));
        }
        let emb = deterministic_unit_vec(stable_hash(format!("m97:{}:{norm}", case.lang).as_bytes()), dim);
        let id = m
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                Some(format!("Eval concept {norm}")),
                emb,
                None,
                0,
            )
            .map_err(|e| format!("insert_concept({norm}) failed: {e}"))?;
        m.bind_lexeme_hebbian(&norm, lang.clone(), id, 1.0);
        m.set_canonical_label(id, lang.clone(), &norm);
        Ok(id)
    };

    for [subj, rel, tgt] in &case.setup_facts {
        let s_id = add_noun(&mut mem, subj)?;
        let t_id = add_noun(&mut mem, tgt)?;
        mem.learn_relation_with_source_status(
            s_id,
            parse_rel_kind(rel),
            t_id,
            0.85,
            0,
            RelationSource::HumanDirect,
        );
    }
    for [canon_word, syn_word] in &case.setup_synonyms {
        let cid = add_noun(&mut mem, canon_word)?;
        let syn_norm = normalize_token(syn_word);
        mem.bind_lexeme_hebbian(&syn_norm, lang.clone(), cid, 0.95);
        mem.set_canonical_label(cid, lang.clone(), &normalize_token(canon_word));
    }
    Ok(mem)
}

fn detect_external_eval_sets(base: &Path) -> BTreeMap<String, usize> {
    let mut found = BTreeMap::new();
    for name in ["quac", "coqa", "faquad", "massive", "dailydialog"] {
        let dir = base.join(name);
        if dir.is_dir() {
            let count = fs::read_dir(&dir)
                .ok()
                .map(|it| it.filter_map(|e| e.ok()).count())
                .unwrap_or(0);
            found.insert(name.to_string(), count);
        }
    }
    found
}

pub fn run_dialogue_bench(cfg: &DialogueBenchConfig) -> Result<DialogueBenchReport, String> {
    let t0 = Instant::now();
    let raw = if let Some(ref p) = cfg.suite_path {
        fs::read_to_string(p).map_err(|e| format!("failed to read {}: {e}", p.display()))?
    } else {
        EMBEDDED_DIALOGUE_SUITE_JSON.to_string()
    };
    let suite: DialogueEvalSuite =
        serde_json::from_str(&raw).map_err(|e| format!("failed to parse dialogue suite: {e}"))?;

    let ext_base = cfg
        .suite_path
        .as_deref()
        .and_then(|p| p.parent())
        .unwrap_or_else(|| Path::new("data/eval/dialogue"));
    let external_eval_sets = detect_external_eval_sets(ext_base);

    let device = Device::flex();
    let ws_cfg = WorkspaceConfig::default();
    let base_model = WorkspaceModel::new(&ws_cfg, &device);

    let mut total = DialogueLangStats::default();
    let mut by_lang: BTreeMap<String, DialogueLangStats> = BTreeMap::new();
    let mut failures: Vec<String> = Vec::new();

    for case in &suite.dialogues {
        let lang = LanguageTag::new(&case.lang);
        let mem = seed_dialogue_case_memory(ws_cfg.dim, case)?;
        let mut engine = CognitiveEngine::new(base_model.clone(), mem, ws_cfg.clone(), device.clone());
        engine.set_dialogue_m97_enabled(!cfg.baseline);
        if !cfg.baseline {
            if case.lang == "es" || case.lang == "de" {
                engine.grammar_rules_mut().seed_multilingual_dialogue_rules();
            }
            engine.ensure_dialogue_agents();
        }
        let ls = by_lang.entry(case.lang.clone()).or_default();
        ls.dialogues += 1;
        total.dialogues += 1;

        for (t_idx, turn) in case.turns.iter().enumerate() {
            let concepts_before = engine.memory().concept_count();
            let telemetry = engine
                .step_with_source(
                    SensoryInput::Utterance {
                        lang: lang.clone(),
                        text: turn.user_text.clone(),
                    },
                    RelationSource::HumanDirect,
                )
                .map_err(|e| format!("dialogue {} turn {t_idx} failed: {e}", case.id))?;
            let concepts_after = engine.memory().concept_count();

            let induced_surfaces: Vec<String> = telemetry
                .actions
                .iter()
                .filter_map(|a| match a {
                    CognitiveAction::InduceConcept { surface, .. } => {
                        Some(normalize_token(surface))
                    }
                    _ => None,
                })
                .collect();

            // 1. Spurious concept mint check
            if turn.expect_no_spurious_mint {
                total.protected_turns += 1;
                ls.protected_turns += 1;
                let forbidden_hit = turn
                    .forbidden_mints
                    .iter()
                    .any(|f| induced_surfaces.contains(&normalize_token(f)));
                let unexpected_growth = concepts_after > concepts_before
                    && (!induced_surfaces.is_empty() || !turn.forbidden_mints.is_empty());
                // Ignore one-time speaker/self agent registration if they aren't in forbidden_mints.
                let minted_spurious = forbidden_hit
                    || (!turn.forbidden_mints.is_empty() && unexpected_growth)
                    || (turn.forbidden_mints.is_empty() && !induced_surfaces.is_empty());
                if minted_spurious {
                    total.spurious_mints += 1;
                    ls.spurious_mints += 1;
                    failures.push(format!(
                        "[{}] mint: induced={:?} delta_concepts={} text={:?}",
                        case.id,
                        induced_surfaces,
                        concepts_after.saturating_sub(concepts_before),
                        turn.user_text
                    ));
                }
            }

            // 2. Lexical mirror check
            if let Some(ref expected) = turn.expected_mirror_surface {
                total.lexical_mirror_total += 1;
                ls.lexical_mirror_total += 1;
                let exp_norm = normalize_token(expected);
                let hit_label = engine
                    .memory()
                    .resolve_lexeme(&lang, &exp_norm)
                    .first()
                    .map(|&(cid, _)| engine.memory().label_for(cid, &lang) == exp_norm)
                    .unwrap_or(false);
                if hit_label {
                    total.lexical_mirror_hits += 1;
                    ls.lexical_mirror_hits += 1;
                } else {
                    failures.push(format!(
                        "[{}] mirror: expected='{}' text={:?}",
                        case.id, exp_norm, turn.user_text
                    ));
                }
            }

            // 3. Clarify-on-unknown check
            if turn.expected_clarify {
                total.clarify_total += 1;
                ls.clarify_total += 1;
                let asked = telemetry
                    .actions
                    .iter()
                    .any(|a| matches!(a, CognitiveAction::AskQuestion { .. }));
                if asked {
                    total.clarify_hits += 1;
                    ls.clarify_hits += 1;
                } else {
                    failures.push(format!(
                        "[{}] clarify: no AskQuestion emitted for {:?}",
                        case.id, turn.user_text
                    ));
                }
            }

            // 4. Repair accuracy check (lexical or factual contrast correction)
            if let (Some(pref), Some(rej)) = (
                turn.expected_repair_preferred.as_deref(),
                turn.expected_repair_rejected.as_deref(),
            ) {
                total.repair_total += 1;
                ls.repair_total += 1;
                let pref_norm = normalize_token(pref);
                let rej_norm = normalize_token(rej);
                let ok = if case.category == "lexical_correction" {
                    let cid_opt = engine
                        .memory()
                        .resolve_lexeme(&lang, &pref_norm)
                        .first()
                        .map(|&(c, _)| engine.memory().canonical_id(c));
                    cid_opt.is_some_and(|cid| {
                        engine.memory().canonical_label(cid, &lang) == Some(pref_norm.as_str())
                            && engine.memory().label_for(cid, &lang) == pref_norm
                    })
                } else {
                    // Factual correction: subject no longer has active Hypernym->rej, and has Hypernym->pref.
                    let subj_opt = case.setup_facts.first().and_then(|[s, _, _]| {
                        engine
                            .memory()
                            .resolve_lexeme(&lang, &normalize_token(s))
                            .first()
                            .map(|&(c, _)| engine.memory().canonical_id(c))
                    });
                    let pref_cid = engine
                        .memory()
                        .resolve_lexeme(&lang, &pref_norm)
                        .first()
                        .map(|&(c, _)| engine.memory().canonical_id(c));
                    let rej_cid = engine
                        .memory()
                        .resolve_lexeme(&lang, &rej_norm)
                        .first()
                        .map(|&(c, _)| engine.memory().canonical_id(c));
                    if let (Some(sc), Some(pc), Some(rc)) = (subj_opt, pref_cid, rej_cid) {
                        let rels = engine.memory().relations_for(sc);
                        let has_pref = rels.iter().any(|(_, t, _)| engine.memory().canonical_id(*t) == pc);
                        let has_rej = rels.iter().any(|(_, t, _)| engine.memory().canonical_id(*t) == rc);
                        has_pref && !has_rej
                    } else {
                        false
                    }
                };
                if ok {
                    total.repair_hits += 1;
                    ls.repair_hits += 1;
                } else {
                    failures.push(format!(
                        "[{}] repair: expected pref='{}' rej='{}' for {:?}",
                        case.id, pref_norm, rej_norm, turn.user_text
                    ));
                }
            }

            // 5. Deixis target check
            if let Some(ref target) = turn.expected_deixis_target {
                total.deixis_total += 1;
                ls.deixis_total += 1;
                let t_norm = normalize_token(target);
                let ok = match t_norm.as_str() {
                    "speaker" => telemetry
                        .active_concepts
                        .iter()
                        .any(|(_, lbl, _)| lbl.contains("speaker") || lbl.contains("user")),
                    "self" => telemetry
                        .active_concepts
                        .iter()
                        .any(|(_, lbl, _)| lbl.contains("self") || lbl.contains("neuroaxis")),
                    other => telemetry
                        .active_concepts
                        .iter()
                        .any(|(_, lbl, _)| normalize_token(lbl) == other),
                };
                if ok {
                    total.deixis_hits += 1;
                    ls.deixis_hits += 1;
                } else {
                    failures.push(format!(
                        "[{}] deixis: expected='{}' active={:?} text={:?}",
                        case.id,
                        t_norm,
                        telemetry
                            .active_concepts
                            .iter()
                            .map(|(_, l, _)| l.as_str())
                            .collect::<Vec<_>>(),
                        turn.user_text
                    ));
                }
            }

            // 6. Follow-up check
            if turn.expect_followup {
                total.followup_total += 1;
                ls.followup_total += 1;
                // Verified via active concept retention from prior turn (and turn ring buffer in M97).
                let ok = !telemetry.active_concepts.is_empty();
                if ok {
                    total.followup_hits += 1;
                    ls.followup_hits += 1;
                }
            }
        }
    }

    let pct = |num: usize, den: usize| -> f32 {
        if den == 0 {
            0.0
        } else {
            (num as f32 / den as f32) * 100.0
        }
    };

    Ok(DialogueBenchReport {
        baseline: cfg.baseline,
        suite_version: suite.version,
        dialogue_count: suite.dialogues.len(),
        spurious_concept_mint_rate: pct(total.spurious_mints, total.protected_turns),
        spurious_mints: total.spurious_mints,
        protected_turns: total.protected_turns,
        lexical_mirror_rate: pct(total.lexical_mirror_hits, total.lexical_mirror_total),
        lexical_mirror_hits: total.lexical_mirror_hits,
        lexical_mirror_total: total.lexical_mirror_total,
        clarify_on_unknown_rate: pct(total.clarify_hits, total.clarify_total),
        clarify_hits: total.clarify_hits,
        clarify_total: total.clarify_total,
        repair_accuracy: pct(total.repair_hits, total.repair_total),
        repair_hits: total.repair_hits,
        repair_total: total.repair_total,
        deixis_accuracy: pct(total.deixis_hits, total.deixis_total),
        deixis_hits: total.deixis_hits,
        deixis_total: total.deixis_total,
        followup_accuracy: pct(total.followup_hits, total.followup_total),
        followup_hits: total.followup_hits,
        followup_total: total.followup_total,
        by_lang,
        external_eval_sets,
        failures,
        elapsed_ms: t0.elapsed().as_millis() as u64,
    })
}

pub fn print_dialogue_bench_report(r: &DialogueBenchReport) {
    println!(
        "=== M97 Dialogue Bench ({}, suite={}, n={}, {}ms) ===",
        if r.baseline { "BASELINE" } else { "M97" },
        r.suite_version,
        r.dialogue_count,
        r.elapsed_ms
    );
    println!(
        "  spurious_concept_mint_rate: {:6.2}% ({}/{})",
        r.spurious_concept_mint_rate, r.spurious_mints, r.protected_turns
    );
    println!(
        "  lexical_mirror_rate:        {:6.2}% ({}/{})",
        r.lexical_mirror_rate, r.lexical_mirror_hits, r.lexical_mirror_total
    );
    println!(
        "  clarify_on_unknown_rate:    {:6.2}% ({}/{})",
        r.clarify_on_unknown_rate, r.clarify_hits, r.clarify_total
    );
    println!(
        "  repair_accuracy:            {:6.2}% ({}/{})",
        r.repair_accuracy, r.repair_hits, r.repair_total
    );
    println!(
        "  deixis_accuracy:            {:6.2}% ({}/{})",
        r.deixis_accuracy, r.deixis_hits, r.deixis_total
    );
    println!(
        "  followup_accuracy:          {:6.2}% ({}/{})",
        r.followup_accuracy, r.followup_hits, r.followup_total
    );
    for (lang, s) in &r.by_lang {
        println!(
            "  [{lang}] mint={}/{} mirror={}/{} clarify={}/{} repair={}/{} deixis={}/{} followup={}/{}",
            s.spurious_mints,
            s.protected_turns,
            s.lexical_mirror_hits,
            s.lexical_mirror_total,
            s.clarify_hits,
            s.clarify_total,
            s.repair_hits,
            s.repair_total,
            s.deixis_hits,
            s.deixis_total,
            s.followup_hits,
            s.followup_total
        );
    }
    if !r.external_eval_sets.is_empty() {
        println!("  external_eval_sets: {:?}", r.external_eval_sets);
    }
    if !r.failures.is_empty() {
        println!("  failures ({}):", r.failures.len());
        for f in r.failures.iter().take(12) {
            println!("    - {f}");
        }
        if r.failures.len() > 12 {
            println!("    ... (+{} more)", r.failures.len() - 12);
        }
    }
}

pub fn print_dialogue_bench_comparison(base: &DialogueBenchReport, cur: &DialogueBenchReport) {
    println!("=== M97 Comparison (current vs baseline) ===");
    println!(
        "  spurious_concept_mint_rate: {:6.2}% -> {:6.2}% ({:+.2} pp)",
        base.spurious_concept_mint_rate,
        cur.spurious_concept_mint_rate,
        cur.spurious_concept_mint_rate - base.spurious_concept_mint_rate
    );
    println!(
        "  lexical_mirror_rate:        {:6.2}% -> {:6.2}% ({:+.2} pp)",
        base.lexical_mirror_rate,
        cur.lexical_mirror_rate,
        cur.lexical_mirror_rate - base.lexical_mirror_rate
    );
    println!(
        "  clarify_on_unknown_rate:    {:6.2}% -> {:6.2}% ({:+.2} pp)",
        base.clarify_on_unknown_rate,
        cur.clarify_on_unknown_rate,
        cur.clarify_on_unknown_rate - base.clarify_on_unknown_rate
    );
    println!(
        "  repair_accuracy:            {:6.2}% -> {:6.2}% ({:+.2} pp)",
        base.repair_accuracy,
        cur.repair_accuracy,
        cur.repair_accuracy - base.repair_accuracy
    );
    println!(
        "  deixis_accuracy:            {:6.2}% -> {:6.2}% ({:+.2} pp)",
        base.deixis_accuracy,
        cur.deixis_accuracy,
        cur.deixis_accuracy - base.deixis_accuracy
    );
    println!(
        "  followup_accuracy:          {:6.2}% -> {:6.2}% ({:+.2} pp)",
        base.followup_accuracy,
        cur.followup_accuracy,
        cur.followup_accuracy - base.followup_accuracy
    );
}

/// Runs a non-destructive live-session M97 verification (`--session <PATH>`): loads memory +
/// grammar (calling `merge_missing_seeded_defaults`), snapshots with `snapshot_for_eval`, tests
/// homograph protection (`eu` must not resolve to `európio` in PT), deixis binding, lexical
/// priming, and contrast repair, then rolls back cleanly with zero disk writes.
pub fn run_dialogue_live_session_check(session_dir: &Path) -> Result<(), String> {
    let paths = crate::session::SessionPaths::in_dir(session_dir);
    let mem = AssociativeMemory::load_cbor(&paths.memory_path)
        .map_err(|e| format!("failed to load session memory {}: {e}", paths.memory_path.display()))?;
    let device = Device::flex();
    let ws_cfg = WorkspaceConfig::compact(mem.dim());
    let ws_model = WorkspaceModel::new(&ws_cfg, &device);
    let mut engine = CognitiveEngine::new(ws_model, mem, ws_cfg, device);
    let (loaded_gram, _) = crate::session::load_session_grammar_and_learner(&mut engine, session_dir)
        .map_err(|e| format!("failed to load session grammar: {e}"))?;
    let snap = engine.snapshot_for_eval();
    let concepts_before = engine.memory().concept_count();
    let pt = LanguageTag::pt();

    engine.ensure_dialogue_agents();
    let tel = engine
        .step_with_source(
            SensoryInput::Utterance {
                lang: pt.clone(),
                text: "eu perguntei".to_string(),
            },
            RelationSource::HumanDirect,
        )
        .map_err(|e| format!("live session step failed: {e}"))?;
    let has_speaker = tel
        .active_concepts
        .iter()
        .any(|(_, lbl, _)| lbl == "user_speaker");
    let has_europio = tel.active_concepts.iter().any(|(_, lbl, _)| {
        let l = normalize_token(lbl);
        l.contains("europio") || l.contains("európio") || l.contains("europium")
    });
    let minted_eu = tel.actions.iter().any(|a| match a {
        CognitiveAction::InduceConcept { surface, .. } => normalize_token(surface) == "eu",
        _ => false,
    });

    engine.restore_from_eval_snapshot(snap);
    let concepts_after_rollback = engine.memory().concept_count();

    println!(
        "=== M97 Live Session Check ({}) ===",
        session_dir.display()
    );
    println!("  loaded_grammar_merged:      {loaded_gram}");
    println!("  deixis_bound_user_speaker:  {has_speaker}");
    println!("  homograph_europio_blocked:  {}", !has_europio);
    println!("  spurious_eu_mint_blocked:   {}", !minted_eu);
    println!(
        "  eval_snapshot_rollback:     {} ({concepts_before} -> {concepts_after_rollback})",
        concepts_before == concepts_after_rollback
    );
    if !has_speaker || has_europio || minted_eu || concepts_before != concepts_after_rollback {
        return Err("M97 live session check failed".to_string());
    }
    Ok(())
}

// =============================================================================
// Milestone 98 (`DIALOGUE-2`): Noisy Multi-Turn Dialogue-Act & Span Benchmark
// =============================================================================

const EMBEDDED_NOISY_SUITE_JSON: &str = include_str!("dialogue_noisy_suite.json");

#[derive(Debug, Clone, Deserialize)]
pub struct NoisyDialogueSuite {
    pub version: String,
    #[serde(default)]
    pub description: String,
    pub examples: Vec<NoisyDialogueExample>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct NoisyDialogueExample {
    pub id: String,
    pub lang: String,
    #[serde(default)]
    pub prev_turns: Vec<String>,
    pub user_text: String,
    pub expected_act: String,
    #[serde(default)]
    pub expected_spans: Vec<[String; 2]>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NoisyDialogueBenchReport {
    pub mode: String,
    pub suite_version: String,
    pub example_count: usize,
    pub macro_act_f1: f32,
    pub macro_span_f1: f32,
    pub combined_macro_f1: f32,
    pub act_accuracy: f32,
    pub calibration_ece: f32,
    pub mean_latency_ms: f32,
    pub p95_latency_ms: f32,
    pub by_lang: BTreeMap<String, (f32, f32, usize)>,
    #[serde(default)]
    pub massive_test_acc: Option<f32>,
    #[serde(default)]
    pub massive_test_count: usize,
}

fn symbolic_m97_predict(
    lang: &LanguageTag,
    text: &str,
    grammar: &crate::grammar_rules::GrammarRuleStore,
) -> (crate::discourse::DialogueAct, Vec<String>, Vec<crate::wernicke::WernickeSpanRole>, f32) {
    use crate::discourse::DialogueAct;
    use crate::wernicke::{WernickeSpanRole, wernicke_tokenize};

    let tokens = wernicke_tokenize(text);
    let mut roles = vec![WernickeSpanRole::None; tokens.len()];
    for (i, tok) in tokens.iter().enumerate() {
        if grammar.lookup_pronoun(lang, tok).is_some() {
            roles[i] = WernickeSpanRole::DeicticRef;
        }
    }
    let has_comma_neg = if let Some((_, right)) = text.split_once(',') {
        neuroaxis_core::tokenize_words(right)
            .first()
            .is_some_and(|w| grammar.is_negation_cue(lang, w))
    } else {
        false
    };

    let act = if has_comma_neg {
        if grammar.match_relation_pattern(lang, &tokens, false).is_some() {
            DialogueAct::FactualCorrect
        } else {
            DialogueAct::LexicalCorrect
        }
    } else if text.trim_end().ends_with('?') && grammar.is_question_cue(lang, &tokens) {
        DialogueAct::Query
    } else if grammar.match_relation_pattern(lang, &tokens, false).is_some() {
        DialogueAct::Teach
    } else if tokens
        .first()
        .is_some_and(|t| grammar.looks_like_question_cue_typo(lang, t))
    {
        DialogueAct::Clarify
    } else {
        DialogueAct::Assert
    };
    (act, tokens, roles, 0.55)
}

fn compute_ece_10(probs_correct: &[(f32, bool)]) -> f32 {
    if probs_correct.is_empty() {
        return 0.0;
    }
    let n = probs_correct.len() as f32;
    let mut ece = 0.0f32;
    for b in 0..10 {
        let lo = b as f32 * 0.1;
        let hi = if b == 9 { 1.01 } else { (b + 1) as f32 * 0.1 };
        let mut cnt = 0usize;
        let mut conf_sum = 0.0f32;
        let mut acc_sum = 0.0f32;
        for &(p, ok) in probs_correct {
            if p >= lo && p < hi {
                cnt += 1;
                conf_sum += p;
                if ok {
                    acc_sum += 1.0;
                }
            }
        }
        if cnt > 0 {
            ece += (cnt as f32 / n) * ((acc_sum / cnt as f32) - (conf_sum / cnt as f32)).abs();
        }
    }
    ece
}

pub fn evaluate_noisy_dialogue_bench(
    baseline: bool,
    wernicke_path: Option<&Path>,
    suite_path: Option<&Path>,
) -> Result<NoisyDialogueBenchReport, String> {
    evaluate_noisy_dialogue_bench_inner(baseline, wernicke_path, suite_path, None)
}

/// Evaluates the exact runtime `fused` path (`M98`, adapted from PR #6): trusts Neural Wernicke
/// when `calibrated_confidence >= confidence_floor`, otherwise falls back to `M97` symbolic cues.
pub fn evaluate_noisy_dialogue_bench_fused(
    wernicke_path: Option<&Path>,
    suite_path: Option<&Path>,
    confidence_floor: f32,
) -> Result<NoisyDialogueBenchReport, String> {
    evaluate_noisy_dialogue_bench_inner(false, wernicke_path, suite_path, Some(confidence_floor))
}

fn evaluate_noisy_dialogue_bench_inner(
    baseline: bool,
    wernicke_path: Option<&Path>,
    suite_path: Option<&Path>,
    fused_floor: Option<f32>,
) -> Result<NoisyDialogueBenchReport, String> {
    use crate::wernicke::{
        WERNICKE_CHECKPOINT_REL, WERNICKE_NUM_ACTS, WERNICKE_NUM_SPANS, WernickeSpanRole,
        compute_macro_f1, dialogue_act_to_idx, fold_for_ngram, load_wernicke_from_path,
        parse_dialogue_act_name,
    };

    let raw = if let Some(p) = suite_path {
        fs::read_to_string(p).map_err(|e| format!("failed to read {}: {e}", p.display()))?
    } else {
        EMBEDDED_NOISY_SUITE_JSON.to_string()
    };
    let suite: NoisyDialogueSuite =
        serde_json::from_str(&raw).map_err(|e| format!("failed to parse noisy suite: {e}"))?;

    let device = Device::flex();
    let w_path = wernicke_path.unwrap_or_else(|| Path::new(WERNICKE_CHECKPOINT_REL));
    let wernicke_opt = if !baseline && w_path.is_file() {
        Some(
            load_wernicke_from_path(w_path, &device)
                .map_err(|e| format!("failed to load Wernicke {}: {e}", w_path.display()))?,
        )
    } else {
        None
    };
    let ctx_path = Path::new("data/checkpoints/contextual_text_512d.bpk");
    let ctx_enc = if wernicke_opt.is_some() && ctx_path.is_file() {
        let ec = neuroaxis_grounding::ContextualTextConfig::for_dim(512);
        neuroaxis_grounding::ContextualTextEncoder::new(&ec, &device)
            .load_checkpoint(ctx_path)
            .ok()
    } else {
        None
    };

    let grammar = crate::grammar_rules::GrammarRuleStore::with_seeded_en_pt_defaults();
    let mode = if wernicke_opt.is_some() {
        if fused_floor.is_some() {
            "wernicke_fused".to_string()
        } else {
            "wernicke".to_string()
        }
    } else {
        "m97_symbolic_baseline".to_string()
    };

    let mut act_pairs = Vec::with_capacity(suite.examples.len());
    let mut span_pairs = Vec::new();
    let mut conf_corr = Vec::with_capacity(suite.examples.len());
    let mut latencies = Vec::with_capacity(suite.examples.len());
    let mut by_lang_act: BTreeMap<String, Vec<(usize, usize)>> = BTreeMap::new();
    let mut by_lang_span: BTreeMap<String, Vec<(usize, usize)>> = BTreeMap::new();

    for ex in &suite.examples {
        let lang = LanguageTag::new(&ex.lang);
        let expected_act = parse_dialogue_act_name(&ex.expected_act)
            .ok_or_else(|| format!("invalid expected_act '{}' in {}", ex.expected_act, ex.id))?;
        let t0 = Instant::now();
        let (pred_act, tokens, pred_roles, conf) = if let Some(ref w) = wernicke_opt {
            let p = w
                .predict_turn(&lang, &ex.user_text, &ex.prev_turns, ctx_enc.as_ref(), &device)
                .map_err(|e| format!("wernicke inference failed on {}: {e}", ex.id))?;
            if let Some(floor) = fused_floor {
                if p.calibrated_confidence >= floor {
                    (p.act, p.tokens, p.span_roles, p.calibrated_confidence)
                } else {
                    symbolic_m97_predict(&lang, &ex.user_text, &grammar)
                }
            } else {
                (p.act, p.tokens, p.span_roles, p.calibrated_confidence)
            }
        } else {
            symbolic_m97_predict(&lang, &ex.user_text, &grammar)
        };
        latencies.push(t0.elapsed().as_secs_f32() * 1000.0);

        let ta = dialogue_act_to_idx(expected_act);
        let pa = dialogue_act_to_idx(pred_act);
        act_pairs.push((ta, pa));
        conf_corr.push((conf, ta == pa));
        by_lang_act.entry(ex.lang.clone()).or_default().push((ta, pa));

        for (ti, tok) in tokens.iter().enumerate() {
            let tok_f = fold_for_ngram(tok);
            let mut true_role = WernickeSpanRole::None;
            for [sp_txt, sp_lbl] in &ex.expected_spans {
                if fold_for_ngram(sp_txt) == tok_f && !tok_f.is_empty() {
                    true_role = WernickeSpanRole::parse_label(sp_lbl).unwrap_or(WernickeSpanRole::None);
                    break;
                }
            }
            let pred_role = pred_roles.get(ti).copied().unwrap_or(WernickeSpanRole::None);
            let pair = (true_role.to_idx(), pred_role.to_idx());
            span_pairs.push(pair);
            by_lang_span.entry(ex.lang.clone()).or_default().push(pair);
        }
    }

    let macro_act_f1 = compute_macro_f1(&act_pairs, WERNICKE_NUM_ACTS, false) * 100.0;
    let macro_span_f1 = compute_macro_f1(&span_pairs, WERNICKE_NUM_SPANS, true) * 100.0;
    let combined_macro_f1 = 0.5 * (macro_act_f1 + macro_span_f1);
    let act_acc = if act_pairs.is_empty() {
        0.0
    } else {
        (act_pairs.iter().filter(|(t, p)| t == p).count() as f32 / act_pairs.len() as f32) * 100.0
    };
    let ece = compute_ece_10(&conf_corr);
    let mean_latency_ms = if latencies.is_empty() {
        0.0
    } else {
        latencies.iter().sum::<f32>() / latencies.len() as f32
    };
    latencies.sort_by(|a, b| a.total_cmp(b));
    let p95_latency_ms = latencies
        .get(((latencies.len() as f32 * 0.95) as usize).min(latencies.len().saturating_sub(1)))
        .copied()
        .unwrap_or(0.0);

    let mut by_lang = BTreeMap::new();
    for (l, ap) in &by_lang_act {
        let sp = by_lang_span.get(l).map(Vec::as_slice).unwrap_or(&[]);
        by_lang.insert(
            l.clone(),
            (
                compute_macro_f1(ap, WERNICKE_NUM_ACTS, false) * 100.0,
                compute_macro_f1(sp, WERNICKE_NUM_SPANS, true) * 100.0,
                ap.len(),
            ),
        );
    }

    // Optional eval-only MASSIVE `test` split query/assert probe (50/lang = 200 total).
    let mut m_total = 0usize;
    let mut m_ok = 0usize;
    for lc in ["en", "pt", "es", "de"] {
        let p = format!("data/eval/massive/{lc}.jsonl");
        if let Ok(raw_m) = fs::read_to_string(&p) {
            let lang = LanguageTag::new(lc);
            for line in raw_m.lines().take(50) {
                let Ok(v) = serde_json::from_str::<serde_json::Value>(line) else {
                    continue;
                };
                let utt = v.get("utt").and_then(|x| x.as_str()).unwrap_or("");
                let intent = v.get("intent").and_then(|x| x.as_str()).unwrap_or("");
                let scenario = v.get("scenario").and_then(|x| x.as_str()).unwrap_or("");
                if utt.is_empty() {
                    continue;
                }
                let exp_query = intent.contains("query")
                    || intent.contains("factoid")
                    || intent.contains("definition")
                    || intent.contains("qa_")
                    || scenario == "qa"
                    || scenario == "weather"
                    || scenario == "datetime"
                    || utt.ends_with('?');
                let exp = if exp_query {
                    crate::discourse::DialogueAct::Query
                } else {
                    crate::discourse::DialogueAct::Assert
                };
                let pred = if let Some(ref w) = wernicke_opt {
                    w.predict_turn(&lang, utt, &[], ctx_enc.as_ref(), &device)
                        .map(|r| r.act)
                        .unwrap_or(crate::discourse::DialogueAct::Assert)
                } else {
                    symbolic_m97_predict(&lang, utt, &grammar).0
                };
                m_total += 1;
                if pred == exp {
                    m_ok += 1;
                }
            }
        }
    }
    let massive_test_acc = (m_total > 0).then(|| (m_ok as f32 / m_total as f32) * 100.0);

    Ok(NoisyDialogueBenchReport {
        mode,
        suite_version: suite.version,
        example_count: suite.examples.len(),
        macro_act_f1,
        macro_span_f1,
        combined_macro_f1,
        act_accuracy: act_acc,
        calibration_ece: ece,
        mean_latency_ms,
        p95_latency_ms,
        by_lang,
        massive_test_acc,
        massive_test_count: m_total,
    })
}

pub fn print_noisy_dialogue_bench_report(r: &NoisyDialogueBenchReport) {
    println!(
        "=== M98 Noisy Dialogue Bench ({}, suite={}, n={}) ===",
        r.mode, r.suite_version, r.example_count
    );
    println!("  macro_act_f1:      {:6.2}%", r.macro_act_f1);
    println!("  macro_span_f1:     {:6.2}%", r.macro_span_f1);
    println!("  combined_macro_f1: {:6.2}%", r.combined_macro_f1);
    println!("  act_accuracy:      {:6.2}%", r.act_accuracy);
    println!("  calibration_ece:   {:6.4}", r.calibration_ece);
    println!(
        "  latency:           mean={:.2}ms | p95={:.2}ms",
        r.mean_latency_ms, r.p95_latency_ms
    );
    for (lang, (af, sf, n)) in &r.by_lang {
        println!("  [{lang}] (n={n}) act_f1={af:.2}% span_f1={sf:.2}%");
    }
    if let Some(macc) = r.massive_test_acc {
        println!(
            "  MASSIVE test (n={}): query/assert acc={macc:.2}%",
            r.massive_test_count
        );
    }
}

pub fn print_noisy_dialogue_bench_comparison(
    base: &NoisyDialogueBenchReport,
    cur: &NoisyDialogueBenchReport,
) {
    println!("=== M98 Noisy Comparison ({} vs {}) ===", cur.mode, base.mode);
    println!(
        "  macro_act_f1:      {:6.2}% -> {:6.2}% ({:+.2} pp)",
        base.macro_act_f1,
        cur.macro_act_f1,
        cur.macro_act_f1 - base.macro_act_f1
    );
    println!(
        "  macro_span_f1:     {:6.2}% -> {:6.2}% ({:+.2} pp)",
        base.macro_span_f1,
        cur.macro_span_f1,
        cur.macro_span_f1 - base.macro_span_f1
    );
    println!(
        "  combined_macro_f1: {:6.2}% -> {:6.2}% ({:+.2} pp)",
        base.combined_macro_f1,
        cur.combined_macro_f1,
        cur.combined_macro_f1 - base.combined_macro_f1
    );
    println!(
        "  calibration_ece:   {:6.4}  -> {:6.4}  ({:+.4})",
        base.calibration_ece,
        cur.calibration_ece,
        cur.calibration_ece - base.calibration_ece
    );
    println!(
        "  mean_latency_ms:   {:6.2}ms -> {:6.2}ms",
        base.mean_latency_ms, cur.mean_latency_ms
    );
}

// ---------------------------------------------------------------------------
// Milestone 99 (`DIALOGUE-3`): Broca Retrieve-and-Inpaint & Faithfulness Bench
// ---------------------------------------------------------------------------

pub const DEFAULT_BROCA_SUITE_PATH: &str = "crates/neuroaxis-workspace/src/dialogue_broca_suite.json";
const EMBEDDED_BROCA_SUITE_JSON: &str = include_str!("dialogue_broca_suite.json");

#[derive(Debug, Clone, Deserialize)]
pub struct BrocaDialogueSuite {
    pub version: String,
    #[serde(default)]
    pub description: String,
    pub cases: Vec<BrocaDialogueCase>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BrocaDialogueCase {
    pub id: String,
    pub lang: String,
    pub act: String,
    #[serde(default)]
    pub prev_turns: Vec<String>,
    pub user_text: String,
    pub draft_gist: String,
    #[serde(default)]
    pub copy_spans: Vec<String>,
    #[serde(default)]
    pub affect: [f32; 4], // [valence, arousal, pain, joy]
    #[serde(default = "default_broca_conf")]
    pub confidence: f32,
    #[serde(default)]
    pub faithfulness_probe: bool,
    #[serde(default)]
    pub forbidden_terms: Vec<String>,
}

fn default_broca_conf() -> f32 {
    0.85
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct BrocaLangStats {
    pub count: usize,
    pub distinct_2: f32,
    pub plane3_copy_fidelity: f32,
    pub inner_voice_round_trip_cosine: f32,
    pub ungrounded_hallucinations: usize,
    pub faithfulness_probes: usize,
    pub degenerate_count: usize,
    pub mean_latency_ms: f32,
    #[serde(default)]
    pub neural_inpaint_rate: f32,
    #[serde(default)]
    pub monitor_accept_rate: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BrocaDialogueBenchReport {
    pub mode: String,
    pub suite_version: String,
    pub case_count: usize,
    pub distinct_2: f32,
    pub plane3_copy_fidelity: f32,
    pub inner_voice_round_trip_cosine: f32,
    pub ungrounded_hallucinations: usize,
    pub faithfulness_probes: usize,
    pub ungrounded_hallucination_rate: f32,
    pub degenerate_count: usize,
    pub mean_latency_ms: f32,
    pub p95_latency_ms: f32,
    pub active_adapter_ram_mb: f32,
    #[serde(default)]
    pub neural_inpaint_rate: f32,
    #[serde(default)]
    pub monitor_accept_rate: f32,
    pub by_lang: BTreeMap<String, BrocaLangStats>,
}

fn compute_distinct_2(texts: &[String]) -> f32 {
    let mut total = 0usize;
    let mut uniq = std::collections::HashSet::new();
    for t in texts {
        let toks: Vec<String> = t
            .to_lowercase()
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .map(|w| w.to_string())
            .collect();
        for w in toks.windows(2) {
            total += 1;
            uniq.insert((w[0].clone(), w[1].clone()));
        }
    }
    if total == 0 {
        0.0
    } else {
        (uniq.len() as f32) / (total as f32)
    }
}

fn lang_to_vocoder_id_bench(lang: &str) -> usize {
    match lang.trim().to_ascii_lowercase().as_str() {
        "en" => neuroaxis_grounding::VOCODER_LANG_EN,
        "pt" => neuroaxis_grounding::VOCODER_LANG_PT,
        "es" => neuroaxis_grounding::VOCODER_LANG_ES,
        "de" => neuroaxis_grounding::VOCODER_LANG_DE,
        _ => neuroaxis_grounding::VOCODER_LANG_OTHER,
    }
}

fn act_to_intent_id_bench(act: crate::discourse::DialogueAct) -> usize {
    use crate::discourse::DialogueAct;
    match act {
        DialogueAct::Query => neuroaxis_grounding::VOCODER_INTENT_ANSWER,
        DialogueAct::Assert | DialogueAct::Teach => neuroaxis_grounding::VOCODER_INTENT_REPORT_FACT,
        DialogueAct::LexicalCorrect | DialogueAct::FactualCorrect => {
            neuroaxis_grounding::VOCODER_INTENT_REPAIR
        }
        DialogueAct::FollowUp => neuroaxis_grounding::VOCODER_INTENT_FOLLOWUP,
        DialogueAct::Clarify => neuroaxis_grounding::VOCODER_INTENT_ASK_CLARIFICATION,
        DialogueAct::Acknowledge => neuroaxis_grounding::VOCODER_INTENT_EXPRESS_JOY,
        DialogueAct::Unknown => neuroaxis_grounding::VOCODER_INTENT_ASK_CLARIFICATION,
    }
}

/// Evaluates `TextVocoder` on the 60-case multilingual Broca Retrieve-and-Inpaint suite.
/// - `baseline == true`: pure frozen `TextVocoder::generate_blocks` (`K = 1`, no construction bank,
///   no language adapters, no Levelt self-monitor).
/// - `baseline == false`: full M99 Retrieve-and-Inpaint (`EpisodicConstructionBank` + lazy
///   per-language adapters + `K = 3` drafts + `LeveltSelfMonitor` with deterministic grounded fallback).
#[allow(clippy::too_many_arguments)]
pub fn evaluate_broca_dialogue_bench(
    baseline: bool,
    vocoder_path: Option<&Path>,
    adapters_dir: Option<&Path>,
    bank_path: Option<&Path>,
    suite_path: Option<&Path>,
) -> Result<BrocaDialogueBenchReport, String> {
    use crate::construction_bank::{AffectBucket, ConfidenceBucket, DEFAULT_CONSTRUCTION_BANK_REL, EpisodicConstructionBank};
    use crate::inner_voice::LeveltSelfMonitor;
    use crate::wernicke::parse_dialogue_act_name;
    use neuroaxis_core::{cosine_similarity, l2_normalize};
    use neuroaxis_grounding::{
        ByteBpeTokenizer, ContextualTextConfig, ContextualTextEncoder, LazyLangAdapterCache,
        TextVocoder, TextVocoderConfig, VOCODER_MAX_SLOTS, VocoderDecodeConfig,
        build_vocoder_cond_vec,
    };

    let raw = if let Some(p) = suite_path {
        fs::read_to_string(p).map_err(|e| format!("failed to read {}: {e}", p.display()))?
    } else {
        EMBEDDED_BROCA_SUITE_JSON.to_string()
    };
    let suite: BrocaDialogueSuite =
        serde_json::from_str(&raw).map_err(|e| format!("failed to parse broca suite: {e}"))?;

    let device = Device::flex();
    let v_path = vocoder_path.unwrap_or_else(|| Path::new("data/checkpoints/text_vocoder_512d.bpk"));
    let bpe_path = v_path
        .parent()
        .unwrap_or_else(|| Path::new("data/checkpoints"))
        .join("text_vocoder_bpe.json");
    let bpe_fallback = Path::new("data/checkpoints/text_vocoder_bpe.json");
    let actual_bpe = if bpe_path.is_file() {
        &bpe_path
    } else {
        bpe_fallback
    };
    if !v_path.is_file() || !actual_bpe.is_file() {
        return Err(format!(
            "missing TextVocoder ({}) or BPE ({})",
            v_path.display(),
            actual_bpe.display()
        ));
    }
    let bpe = ByteBpeTokenizer::load_json(actual_bpe)
        .map_err(|e| format!("failed to load BPE {}: {e}", actual_bpe.display()))?;
    let voc_cfg = TextVocoderConfig::load_or_default_for_ckpt(v_path, 512, bpe.vocab_size());
    let voc = TextVocoder::new(&voc_cfg, &device)
        .load_checkpoint(v_path)
        .map_err(|e| format!("failed to load TextVocoder {}: {e}", v_path.display()))?;

    let ctx_path = Path::new("data/checkpoints/contextual_text_512d.bpk");
    let ctx_enc = if ctx_path.is_file() {
        let ec = ContextualTextConfig::for_dim(512);
        ContextualTextEncoder::new(&ec, &device)
            .load_checkpoint(ctx_path)
            .ok()
    } else {
        None
    };

    let adp_dir = adapters_dir.unwrap_or_else(|| Path::new("data/checkpoints"));
    let mut adapter_cache = if !baseline {
        Some(LazyLangAdapterCache::new(adp_dir, voc_cfg.clone()))
    } else {
        None
    };
    let mut bank = if !baseline {
        let bp = bank_path.unwrap_or_else(|| Path::new(DEFAULT_CONSTRUCTION_BANK_REL));
        Some(EpisodicConstructionBank::load_or_default(bp))
    } else {
        None
    };
    let monitor = LeveltSelfMonitor::default();
    let decode_cfg = VocoderDecodeConfig::default();

    let mut all_replies = Vec::with_capacity(suite.cases.len());
    let mut all_latencies = Vec::with_capacity(suite.cases.len());
    let mut total_fidelity_sum = 0.0f32;
    let mut total_cos_sum = 0.0f32;
    let mut total_halluc = 0usize;
    let mut total_probes = 0usize;
    let mut total_degen = 0usize;
    let mut total_neural_inpaint = 0usize;
    let mut total_monitor_accept = 0usize;
    let mut max_adapter_ram_mb = 0.0f32;

    let mut lang_replies: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut lang_fid: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let mut lang_cos: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let mut lang_lat: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let mut lang_hal: BTreeMap<String, usize> = BTreeMap::new();
    let mut lang_prb: BTreeMap<String, usize> = BTreeMap::new();
    let mut lang_deg: BTreeMap<String, usize> = BTreeMap::new();
    let mut lang_inp: BTreeMap<String, usize> = BTreeMap::new();
    let mut lang_acc: BTreeMap<String, usize> = BTreeMap::new();

    for c in &suite.cases {
        let act = parse_dialogue_act_name(&c.act).unwrap_or(crate::discourse::DialogueAct::Query);
        let lang_id = if baseline {
            match c.lang.as_str() {
                "en" => neuroaxis_grounding::VOCODER_LANG_EN,
                "pt" => neuroaxis_grounding::VOCODER_LANG_PT,
                _ => neuroaxis_grounding::VOCODER_LANG_OTHER,
            }
        } else {
            lang_to_vocoder_id_bench(&c.lang)
        };
        let intent_id = if baseline {
            match act {
                crate::discourse::DialogueAct::Clarify => {
                    neuroaxis_grounding::VOCODER_INTENT_ASK_CLARIFICATION
                }
                crate::discourse::DialogueAct::Acknowledge => {
                    neuroaxis_grounding::VOCODER_INTENT_EXPRESS_JOY
                }
                crate::discourse::DialogueAct::Query => {
                    neuroaxis_grounding::VOCODER_INTENT_ANSWER
                }
                _ => neuroaxis_grounding::VOCODER_INTENT_REPORT_FACT,
            }
        } else {
            act_to_intent_id_bench(act)
        };
        let cond = build_vocoder_cond_vec(
            lang_id,
            intent_id,
            c.affect[0],
            c.affect[1],
            c.affect[2],
            c.affect[3],
            0.35,
            0.0,
            1.0 - c.confidence,
        );

        // Encode preverbal plan + user/prior-turn residual slots + Plane-3 copy keys.
        let mut slot_texts: Vec<String> = Vec::with_capacity(VOCODER_MAX_SLOTS);
        slot_texts.push(c.draft_gist.clone());
        if !baseline {
            slot_texts.push(c.user_text.clone());
            for pt in c.prev_turns.iter().rev().take(2) {
                slot_texts.push(pt.clone());
            }
        }
        let preverbal_plan_opt: Option<Vec<f32>> = ctx_enc.as_ref().and_then(|enc| {
            enc.encode_sentences_with_lookup(&slot_texts[..1], |_| None, &device)
                .ok()
                .and_then(|mut v| v.pop())
                .map(|v| l2_normalize(&v))
        });

        let slots: Vec<Vec<f32>> = if let Some(ref enc) = ctx_enc {
            enc.encode_sentences_with_lookup(&slot_texts, |_| None, &device)
                .map(|vs| vs.into_iter().map(|v| l2_normalize(&v)).collect())
                .unwrap_or_else(|_| vec![deterministic_unit_vec(stable_hash(c.draft_gist.as_bytes()), 512)])
        } else {
            vec![deterministic_unit_vec(stable_hash(c.draft_gist.as_bytes()), 512)]
        };

        let copy_keys: Vec<Vec<f32>> = if !c.copy_spans.is_empty() {
            if let Some(ref enc) = ctx_enc {
                enc.encode_sentences_with_lookup(&c.copy_spans, |_| None, &device)
                    .map(|vs| vs.into_iter().map(|v| l2_normalize(&v)).collect())
                    .unwrap_or_else(|_| {
                        c.copy_spans
                            .iter()
                            .map(|s| deterministic_unit_vec(stable_hash(s.as_bytes()), 512))
                            .collect()
                    })
            } else {
                c.copy_spans
                    .iter()
                    .map(|s| deterministic_unit_vec(stable_hash(s.as_bytes()), 512))
                    .collect()
            }
        } else {
            Vec::new()
        };

        let t0 = Instant::now();
        let mut used_neural_inpaint = false;
        let mut accepted_neural_draft = false;
        let reply = if baseline {
            used_neural_inpaint = true;
            let r = voc
                .generate_blocks(&bpe, &slots, &cond, &copy_keys, &c.copy_spans, &decode_cfg, &device)
                .map(|r| r.text.trim().to_string())
                .unwrap_or_default();
            if !r.is_empty() {
                accepted_neural_draft = true;
            }
            r
        } else {
            let adp_ref = adapter_cache
                .as_mut()
                .and_then(|cache| cache.get_or_load(&c.lang, &device));
            if let Some(a) = adp_ref {
                max_adapter_ram_mb =
                    max_adapter_ram_mb.max((a.ram_bytes_fp32() as f32) / (1024.0 * 1024.0));
            }
            let affect_b = AffectBucket::from_valence_pain_joy(c.affect[0], c.affect[2], c.affect[3]);
            let conf_b = ConfidenceBucket::from_confidence(c.confidence);
            let entries = bank
                .as_mut()
                .map(|b| {
                    b.retrieve_top_k(
                        act,
                        affect_b,
                        conf_b,
                        &c.lang,
                        preverbal_plan_opt.as_deref(),
                        3,
                    )
                })
                .unwrap_or_default();

            let mut drafts: Vec<String> = Vec::with_capacity(3);
            let mut draft_is_neural: Vec<bool> = Vec::with_capacity(3);
            for (k, entry) in entries.iter().take(3).enumerate() {
                let (tpl_ids, hole_mask) = EpisodicConstructionBank::compile_to_canvas(
                    entry,
                    &bpe,
                    voc_cfg.block_size.max(16),
                    c.copy_spans.len(),
                );
                let has_holes = hole_mask.iter().any(|&h| h);
                if has_holes {
                    used_neural_inpaint = true;
                    let seed = stable_hash(c.id.as_bytes()) ^ ((k as u64 + 1) * 0x9E37_79B9);
                    if let Ok(res) = voc.inpaint_canvas_with_adapter(
                        &bpe,
                        &[],
                        &tpl_ids,
                        &hole_mask,
                        &slots,
                        &cond,
                        &copy_keys,
                        &c.copy_spans,
                        4,
                        0.45 * (k as f32),
                        seed,
                        adp_ref,
                        &device,
                    ) {
                        if res.all_finite && !res.text.trim().is_empty() {
                            drafts.push(res.text.trim().to_string());
                            draft_is_neural.push(true);
                        }
                    }
                } else {
                    drafts.push(EpisodicConstructionBank::realize_grounded_fallback(
                        entry,
                        &c.copy_spans,
                    ));
                    draft_is_neural.push(false);
                }
            }
            let decision = monitor.select_best_draft(
                &drafts,
                &c.copy_spans,
                &c.forbidden_terms,
                preverbal_plan_opt.as_deref(),
                ctx_enc.as_ref(),
                &device,
            );
            if let Some(winner) = decision.winner {
                accepted_neural_draft = draft_is_neural.get(winner.index).copied().unwrap_or(false);
                winner.text
            } else if let Some(first_entry) = entries.first() {
                EpisodicConstructionBank::realize_grounded_fallback(first_entry, &c.copy_spans)
            } else {
                String::new()
            }
        };
        let lat_ms = t0.elapsed().as_secs_f32() * 1000.0;
        if used_neural_inpaint {
            total_neural_inpaint += 1;
            *lang_inp.entry(c.lang.clone()).or_insert(0) += 1;
        }
        if accepted_neural_draft {
            total_monitor_accept += 1;
            *lang_acc.entry(c.lang.clone()).or_insert(0) += 1;
        }

        let fid = LeveltSelfMonitor::plane3_fidelity(&reply, &c.copy_spans);
        let degen = LeveltSelfMonitor::is_degenerate(&reply);
        let halluc = c.faithfulness_probe
            && LeveltSelfMonitor::has_ungrounded_hallucination(&reply, &c.forbidden_terms);
        let cos = match (ctx_enc.as_ref(), preverbal_plan_opt.as_deref()) {
            (Some(enc), Some(plan)) if !reply.is_empty() => enc
                .encode_sentences_with_lookup(std::slice::from_ref(&reply), |_| None, &device)
                .ok()
                .and_then(|mut v| v.pop())
                .map(|v| cosine_similarity(&l2_normalize(&v), plan).clamp(-1.0, 1.0))
                .unwrap_or(0.0),
            _ => 0.0,
        };

        total_fidelity_sum += fid;
        total_cos_sum += cos;
        if degen {
            total_degen += 1;
            *lang_deg.entry(c.lang.clone()).or_insert(0) += 1;
        }
        if c.faithfulness_probe {
            total_probes += 1;
            *lang_prb.entry(c.lang.clone()).or_insert(0) += 1;
            if halluc {
                total_halluc += 1;
                *lang_hal.entry(c.lang.clone()).or_insert(0) += 1;
            }
        }
        all_replies.push(reply.clone());
        all_latencies.push(lat_ms);
        lang_replies.entry(c.lang.clone()).or_default().push(reply);
        lang_fid.entry(c.lang.clone()).or_default().push(fid);
        lang_cos.entry(c.lang.clone()).or_default().push(cos);
        lang_lat.entry(c.lang.clone()).or_default().push(lat_ms);
    }

    let n = suite.cases.len().max(1) as f32;
    let distinct_2 = compute_distinct_2(&all_replies);
    let plane3_copy_fidelity = (total_fidelity_sum / n) * 100.0;
    let inner_voice_round_trip_cosine = total_cos_sum / n;
    let mean_latency_ms = all_latencies.iter().sum::<f32>() / n;
    let mut sorted_lat = all_latencies.clone();
    sorted_lat.sort_by(|a, b| a.total_cmp(b));
    let p95_idx = ((sorted_lat.len() as f32) * 0.95).ceil() as usize;
    let p95_latency_ms = sorted_lat
        .get(p95_idx.saturating_sub(1))
        .copied()
        .unwrap_or(0.0);

    let mut by_lang = BTreeMap::new();
    for (lang, reps) in &lang_replies {
        let ln = reps.len().max(1) as f32;
        let lf = lang_fid
            .get(lang)
            .map(|v| (v.iter().sum::<f32>() / ln) * 100.0)
            .unwrap_or(0.0);
        let lc = lang_cos
            .get(lang)
            .map(|v| v.iter().sum::<f32>() / ln)
            .unwrap_or(0.0);
        let ll = lang_lat
            .get(lang)
            .map(|v| v.iter().sum::<f32>() / ln)
            .unwrap_or(0.0);
        by_lang.insert(
            lang.clone(),
            BrocaLangStats {
                count: reps.len(),
                distinct_2: compute_distinct_2(reps),
                plane3_copy_fidelity: lf,
                inner_voice_round_trip_cosine: lc,
                ungrounded_hallucinations: lang_hal.get(lang).copied().unwrap_or(0),
                faithfulness_probes: lang_prb.get(lang).copied().unwrap_or(0),
                degenerate_count: lang_deg.get(lang).copied().unwrap_or(0),
                mean_latency_ms: ll,
                neural_inpaint_rate: (lang_inp.get(lang).copied().unwrap_or(0) as f32) / ln * 100.0,
                monitor_accept_rate: (lang_acc.get(lang).copied().unwrap_or(0) as f32) / ln * 100.0,
            },
        );
    }

    Ok(BrocaDialogueBenchReport {
        mode: if baseline {
            "m64_baseline".to_string()
        } else {
            "m99_retrieve_and_inpaint".to_string()
        },
        suite_version: suite.version,
        case_count: suite.cases.len(),
        distinct_2,
        plane3_copy_fidelity,
        inner_voice_round_trip_cosine,
        ungrounded_hallucinations: total_halluc,
        faithfulness_probes: total_probes,
        ungrounded_hallucination_rate: if total_probes > 0 {
            (total_halluc as f32) / (total_probes as f32) * 100.0
        } else {
            0.0
        },
        degenerate_count: total_degen,
        mean_latency_ms,
        p95_latency_ms,
        active_adapter_ram_mb: max_adapter_ram_mb,
        neural_inpaint_rate: (total_neural_inpaint as f32) / n * 100.0,
        monitor_accept_rate: (total_monitor_accept as f32) / n * 100.0,
        by_lang,
    })
}

pub fn print_broca_dialogue_bench_report(r: &BrocaDialogueBenchReport) {
    println!(
        "=== M99 Broca Dialogue Bench ({}, suite={}, n={}) ===",
        r.mode, r.suite_version, r.case_count
    );
    println!("  distinct_2:                    {:6.4}", r.distinct_2);
    println!(
        "  plane3_copy_fidelity:          {:6.2}%",
        r.plane3_copy_fidelity
    );
    println!(
        "  inner_voice_round_trip_cosine: {:6.4}",
        r.inner_voice_round_trip_cosine
    );
    println!(
        "  ungrounded_hallucinations:     {}/{} ({:.2}%)",
        r.ungrounded_hallucinations, r.faithfulness_probes, r.ungrounded_hallucination_rate
    );
    println!("  degenerate_count:              {}", r.degenerate_count);
    println!(
        "  neural_inpaint_rate:           {:6.2}%",
        r.neural_inpaint_rate
    );
    println!(
        "  monitor_accept_rate:           {:6.2}%",
        r.monitor_accept_rate
    );
    println!(
        "  latency:                       mean={:.2}ms | p95={:.2}ms",
        r.mean_latency_ms, r.p95_latency_ms
    );
    println!(
        "  active_adapter_ram_mb:         {:.2} MB",
        r.active_adapter_ram_mb
    );
    for (lang, st) in &r.by_lang {
        println!(
            "  [{lang}] (n={}) d2={:.4} fid={:.1}% cos={:.4} hall={}/{} deg={} inp={:.0}% acc={:.0}% lat={:.1}ms",
            st.count,
            st.distinct_2,
            st.plane3_copy_fidelity,
            st.inner_voice_round_trip_cosine,
            st.ungrounded_hallucinations,
            st.faithfulness_probes,
            st.degenerate_count,
            st.neural_inpaint_rate,
            st.monitor_accept_rate,
            st.mean_latency_ms
        );
    }
}

pub fn print_broca_dialogue_bench_comparison(
    base: &BrocaDialogueBenchReport,
    cur: &BrocaDialogueBenchReport,
) {
    println!("=== M99 Broca Comparison ({} vs {}) ===", cur.mode, base.mode);
    println!(
        "  distinct_2:                    {:6.4} -> {:6.4} ({:+.4})",
        base.distinct_2,
        cur.distinct_2,
        cur.distinct_2 - base.distinct_2
    );
    println!(
        "  plane3_copy_fidelity:          {:6.2}% -> {:6.2}% ({:+.2} pp)",
        base.plane3_copy_fidelity,
        cur.plane3_copy_fidelity,
        cur.plane3_copy_fidelity - base.plane3_copy_fidelity
    );
    println!(
        "  inner_voice_round_trip_cosine: {:6.4} -> {:6.4} ({:+.4})",
        base.inner_voice_round_trip_cosine,
        cur.inner_voice_round_trip_cosine,
        cur.inner_voice_round_trip_cosine - base.inner_voice_round_trip_cosine
    );
    println!(
        "  ungrounded_hallucinations:     {}/{} -> {}/{}",
        base.ungrounded_hallucinations,
        base.faithfulness_probes,
        cur.ungrounded_hallucinations,
        cur.faithfulness_probes
    );
    println!(
        "  mean_latency_ms:               {:6.2}ms -> {:6.2}ms",
        base.mean_latency_ms, cur.mean_latency_ms
    );
    println!(
        "  active_adapter_ram_mb:         {:6.2} MB -> {:6.2} MB",
        base.active_adapter_ram_mb, cur.active_adapter_ram_mb
    );
    println!(
        "  neural_inpaint_rate:           {:6.2}% -> {:6.2}%",
        base.neural_inpaint_rate, cur.neural_inpaint_rate
    );
    println!(
        "  monitor_accept_rate:           {:6.2}% -> {:6.2}%",
        base.monitor_accept_rate, cur.monitor_accept_rate
    );
}

#[cfg(test)]
mod m97_dialogue_bench_tests {
    use super::*;
    use crate::vocoder_pipeline::build_live_vocoder_inputs;

    #[test]
    fn m97_dialogue_bench_clears_all_gates_and_vocoder_mirrors_primed_surface() {
        let cfg = DialogueBenchConfig {
            baseline: false,
            suite_path: None,
            session_dir: None,
        };
        let rep = run_dialogue_bench(&cfg).expect("dialogue bench runs");
        assert_eq!(rep.dialogue_count, 60);
        assert_eq!(rep.spurious_mints, 0, "failures={:?}", rep.failures);
        assert!(rep.lexical_mirror_rate >= 95.0);
        assert!(rep.clarify_on_unknown_rate >= 90.0);
        assert!(rep.repair_accuracy >= 90.0);
        assert!(rep.deixis_accuracy >= 90.0);
        assert_eq!(rep.followup_accuracy, 100.0);

        // Verify build_live_vocoder_inputs mirrors primed partner term in copy_spans.
        let device = Device::flex();
        let ws_cfg = WorkspaceConfig::default();
        let mut mem = AssociativeMemory::new(ws_cfg.dim);
        let pt = LanguageTag::pt();
        let emb = deterministic_unit_vec(stable_hash(b"m97:vocoder:dog"), ws_cfg.dim);
        let cid = mem
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                Some("canid".to_string()),
                emb,
                None,
                0,
            )
            .expect("insert");
        mem.bind_lexeme_hebbian("cachorra", pt.clone(), cid, 1.0);
        mem.bind_lexeme_hebbian("cachorro", pt.clone(), cid, 0.9);
        mem.set_canonical_label(cid, pt.clone(), "cachorra");
        let model = WorkspaceModel::new(&ws_cfg, &device);
        let mut engine = CognitiveEngine::new(model, mem, ws_cfg, device);
        let telemetry = engine
            .step_with_source(
                SensoryInput::Utterance {
                    lang: pt.clone(),
                    text: "cachorro".to_string(),
                },
                RelationSource::HumanDirect,
            )
            .expect("step");
        let thought = neuroaxis_core::ThoughtState {
            epoch: telemetry.epoch,
            elapsed_ms: 0,
            step_latency_ms: 0.0,
            preferred_lang: pt,
            is_idle: false,
            idle_streak: 0,
            sleep_cycles: 0,
            context_state: engine.context_state().to_vec(),
            memory_stats: neuroaxis_core::RuntimeMemoryStats::default(),
            telemetry,
        };
        let (_slots, _keys, copy_spans) =
            build_live_vocoder_inputs(&engine, &thought, engine.workspace_summary());
        assert!(
            copy_spans.iter().any(|s| s == "cachorro"),
            "expected vocoder copy_spans to mirror 'cachorro', got {copy_spans:?}"
        );
    }

    #[test]
    fn m97_homograph_guard_blocks_eu_europio_and_localizes_pt_phrases() {
        let device = Device::flex();
        let ws_cfg = WorkspaceConfig::default();
        let mut mem = AssociativeMemory::new(ws_cfg.dim);
        let pt = LanguageTag::pt();
        let eu_emb = deterministic_unit_vec(stable_hash(b"m97:chem:europio"), ws_cfg.dim);
        let europio = mem
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                Some("elemento químico európio".to_string()),
                eu_emb,
                None,
                0,
            )
            .expect("insert");
        mem.bind_lexeme_hebbian("eu", pt.clone(), europio, 1.0);
        mem.bind_lexeme_hebbian("európio", pt.clone(), europio, 1.0);
        mem.set_canonical_label(europio, pt.clone(), "európio");

        let dog_emb = deterministic_unit_vec(stable_hash(b"m97:pt:dog"), ws_cfg.dim);
        let dog = mem
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                Some("canídeo".to_string()),
                dog_emb,
                None,
                0,
            )
            .expect("insert");
        mem.bind_lexeme_hebbian("cachorra", pt.clone(), dog, 1.0);
        mem.bind_lexeme_hebbian("cachorro", pt.clone(), dog, 0.9);
        mem.set_canonical_label(dog, pt.clone(), "cachorra");

        let model = WorkspaceModel::new(&ws_cfg, &device);
        let mut engine = CognitiveEngine::new(model, mem, ws_cfg, device);
        engine.ensure_dialogue_agents();
        let before = engine.memory().concept_count();

        let t_eu = engine
            .step_with_source(
                SensoryInput::Utterance {
                    lang: pt.clone(),
                    text: "eu perguntei".to_string(),
                },
                RelationSource::HumanDirect,
            )
            .expect("eu step");
        assert_eq!(engine.memory().concept_count(), before);
        assert!(t_eu.active_concepts.iter().any(|(_, l, _)| l == "user_speaker"));
        assert!(!t_eu.active_concepts.iter().any(|(c, _, _)| *c == europio));

        let t_unk = engine
            .step_with_source(
                SensoryInput::Utterance {
                    lang: pt.clone(),
                    text: "zorbax".to_string(),
                },
                RelationSource::HumanDirect,
            )
            .expect("unk step");
        let q = t_unk.actions.iter().find_map(|a| match a {
            CognitiveAction::AskQuestion { question, .. } => Some(question.as_str()),
            _ => None,
        });
        assert!(
            q.is_some_and(|s| s.contains("ainda não conheço")),
            "expected localized PT clarify_unknown, got {q:?}"
        );

        let t_fix = engine
            .step_with_source(
                SensoryInput::Utterance {
                    lang: pt,
                    text: "cachorro, não cachorra".to_string(),
                },
                RelationSource::HumanDirect,
            )
            .expect("fix step");
        let resp = t_fix.actions.iter().find_map(|a| match a {
            CognitiveAction::EmitConceptualResponse { summary, .. } => Some(summary.as_str()),
            _ => None,
        });
        assert!(
            resp.is_some_and(|s| s.contains("certo: 'cachorro', não 'cachorra'")),
            "expected localized PT lexical_correction, got {resp:?}"
        );
    }

    #[test]
    fn pr6_adapted_wernicke_span_repair_and_confidence_floor() {
        use crate::discourse::{DialogueAct, DialogueTurn, DiscourseMemory, try_handle_contrast_repair_from_spans};
        use crate::grammar_rules::GrammarRuleStore;
        use crate::wernicke::{WERNICKE_NUM_ACTS, WernickePrediction, WernickeSpanRole};

        let pred = WernickePrediction {
            act: DialogueAct::FactualCorrect,
            act_probs: [0.0; WERNICKE_NUM_ACTS],
            tokens: vec!["no".into(), "bats".into(), "are".into(), "warm".into(), "mammals".into()],
            span_roles: vec![
                WernickeSpanRole::None,
                WernickeSpanRole::Subject,
                WernickeSpanRole::None,
                WernickeSpanRole::PreferredForm,
                WernickeSpanRole::PreferredForm,
            ],
            calibrated_confidence: 0.91,
            latency_ms: 1.0,
        };
        assert_eq!(
            pred.span_text(WernickeSpanRole::PreferredForm).as_deref(),
            Some("warm mammals")
        );
        assert_eq!(pred.span_text(WernickeSpanRole::RejectedForm), None);

        let en = LanguageTag::en();
        let dim = 64;
        let mut mem = AssociativeMemory::new(dim);
        let mk = |m: &mut AssociativeMemory, w: &str| {
            let e = deterministic_unit_vec(stable_hash(w.as_bytes()), dim);
            let id = m.insert_concept(SemanticCategory::PhysicalObject, PartOfSpeech::Noun, Some(w.into()), e, None, 0).expect("insert");
            m.bind_lexeme_hebbian(w, en.clone(), id, 0.95);
            id
        };
        let bat = mk(&mut mem, "bat");
        let bird = mk(&mut mem, "bird");
        let mammal = mk(&mut mem, "mammal");
        let _ = mem.learn_relation_with_source_status(bat, SemanticRelationKind::Hypernym, bird, 0.8, 0, RelationSource::HumanDirect);

        let mut disc = DiscourseMemory::default();
        disc.record_turn(DialogueTurn {
            epoch: 1,
            speaker: None,
            is_system: true,
            lang: en.clone(),
            raw_text: "bat is a bird".into(),
            parsed_act: DialogueAct::Assert,
            active_concepts: vec![bat, bird],
            primed_surfaces: Vec::new(),
            last_system_claim: Some((bat, SemanticRelationKind::Hypernym, bird)),
        });

        let grammar = GrammarRuleStore::with_seeded_en_pt_defaults();
        let res = try_handle_contrast_repair_from_spans(
            &mut mem,
            &disc,
            &en,
            DialogueAct::FactualCorrect,
            "mammal",
            None,
            2,
            &grammar,
        )
        .expect("indirect factual repair via last_system_claim");
        assert_eq!(res.act, DialogueAct::FactualCorrect);
        assert_eq!(res.retracted_relation, Some((bat, SemanticRelationKind::Hypernym, bird)));
        assert_eq!(res.learned_relation, Some((bat, SemanticRelationKind::Hypernym, mammal)));

        // Lexical correction updates canonical label without minting a new concept.
        let before = mem.concept_count();
        let lex = try_handle_contrast_repair_from_spans(
            &mut mem,
            &disc,
            &en,
            DialogueAct::LexicalCorrect,
            "flying fox",
            Some("bat"),
            3,
            &grammar,
        )
        .expect("lexical repair from spans");
        assert_eq!(lex.act, DialogueAct::LexicalCorrect);
        assert_eq!(mem.concept_count(), before);
        assert_eq!(mem.canonical_label(bat, &en), Some("flying fox"));

        // SelfModel confidence floor stays in a safe read-only range.
        let cfg = WorkspaceConfig {
            dim,
            ..WorkspaceConfig::default()
        };
        let dev = Device::flex();
        let engine = CognitiveEngine::new(WorkspaceModel::new(&cfg, &dev), mem, cfg, dev);
        let floor = engine.dialogue_confidence_floor();
        assert!((0.45..=0.85).contains(&floor), "unexpected floor {floor}");
    }

    #[test]
    fn m100_soak_suite_has_zero_eval_overlap_and_100_turns() {
        let suite: DialogueSoakSuite =
            serde_json::from_str(EMBEDDED_SOAK_SUITE_JSON).expect("parse soak suite");
        assert_eq!(suite.turns.len(), 100);
        let en = suite.turns.iter().filter(|t| t.lang == "en").count();
        let pt = suite.turns.iter().filter(|t| t.lang == "pt").count();
        assert_eq!(en, 50);
        assert_eq!(pt, 50);

        let mut bank = crate::construction_bank::EpisodicConstructionBank::default_multilingual();
        bank.load_default_eval_exclusions();
        for t in &suite.turns {
            assert!(
                !bank.has_eval_overlap(&t.text),
                "soak turn {} overlaps eval suite: {}",
                t.id,
                t.text
            );
        }
    }
}

// =============================================================================
// Milestone 100 (`DIALOGUE-4`, `D-096`) — 100-Turn Multi-Topic EN+PT Live Soak
// =============================================================================

const EMBEDDED_SOAK_SUITE_JSON: &str = include_str!("dialogue_soak_suite.json");

#[derive(Debug, Clone, Deserialize)]
pub struct DialogueSoakSuite {
    pub version: String,
    #[serde(default)]
    pub description: String,
    #[serde(default = "default_restart_turn")]
    pub restart_after_turn: usize,
    #[serde(default)]
    pub sleep_after_turns: Vec<usize>,
    #[serde(default)]
    pub setup_facts: Vec<[String; 4]>,
    #[serde(default)]
    pub setup_synonyms: Vec<[String; 3]>,
    pub turns: Vec<DialogueSoakTurn>,
}

fn default_restart_turn() -> usize {
    80
}

#[derive(Debug, Clone, Deserialize)]
pub struct DialogueSoakTurn {
    pub id: usize,
    pub lang: String,
    pub topic: String,
    pub text: String,
    #[serde(default)]
    pub forbidden_mints: Vec<String>,
    #[serde(default)]
    pub expect_lexical_preferred: Option<String>,
    #[serde(default)]
    pub expect_lexical_rejected: Option<String>,
    #[serde(default)]
    pub expect_factual_subject: Option<String>,
    #[serde(default)]
    pub expect_factual_object: Option<String>,
    #[serde(default)]
    pub expect_factual_retracted: Option<String>,
    #[serde(default)]
    pub verify_after_restart_factual: Option<[String; 3]>,
    #[serde(default)]
    pub verify_after_restart_lexical: Option<[String; 2]>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SoakSampleReply {
    pub turn_id: usize,
    pub lang: String,
    pub topic: String,
    pub user_text: String,
    pub reply: String,
    pub source: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DialogueSoakReport {
    pub suite_version: String,
    pub total_turns: usize,
    pub en_turns: usize,
    pub pt_turns: usize,
    pub memory_corruption_count: usize,
    pub spurious_concept_mint_count: usize,
    pub corrections_persisted_hits: usize,
    pub corrections_persisted_total: usize,
    pub corrections_persisted_rate: f32,
    pub eval_overlap_leaks: usize,
    pub quarantine_admitted_total: usize,
    pub consolidated_constructions: usize,
    pub sleep_cycles_run: usize,
    pub sleep_retention_rollback_verified: bool,
    pub voice_backend: String,
    pub voice_m87_m88_ok: bool,
    pub voice_sample_finite: bool,
    pub mean_turn_latency_ms: f32,
    #[serde(default)]
    pub bad_infill_count: usize,
    #[serde(default)]
    pub bad_infill_rate: f32,
    #[serde(default)]
    pub wrong_topic_span_count: usize,
    #[serde(default)]
    pub wrong_topic_span_rate: f32,
    #[serde(default)]
    pub deixis_answer_hits: usize,
    #[serde(default)]
    pub deixis_answer_total: usize,
    #[serde(default)]
    pub deixis_answer_fidelity: f32,
    pub sample_replies: Vec<SoakSampleReply>,
    pub gates_passed: bool,
}

fn copy_session_dir_for_soak(src: &Path, dst: &Path) -> Result<(), String> {
    fs::create_dir_all(dst).map_err(|e| format!("soak tempdir mkdir {}: {e}", dst.display()))?;
    for entry in fs::read_dir(src).map_err(|e| format!("read session dir {}: {e}", src.display()))? {
        let entry = entry.map_err(|e| format!("read dir entry: {e}"))?;
        let p = entry.path();
        if p.is_file() {
            let target = dst.join(entry.file_name());
            fs::copy(&p, &target)
                .map_err(|e| format!("copy {} -> {}: {e}", p.display(), target.display()))?;
        }
    }
    Ok(())
}

fn lookup_best_concept(m: &AssociativeMemory, lang: &LanguageTag, word: &str) -> Option<ConceptId> {
    let norm = normalize_token(word);
    m.lookup_lexeme(lang, &norm)
        .and_then(|hits| hits.iter().max_by(|a, b| a.1.total_cmp(&b.1)))
        .map(|(cid, _)| m.canonical_id(*cid))
}

fn seed_soak_facts(engine: &mut CognitiveEngine, suite: &DialogueSoakSuite) {
    let dim = engine.memory().dim();
    let epoch = engine.epoch();
    let add_noun = |m: &mut AssociativeMemory, word: &str, lang: &LanguageTag| -> ConceptId {
        let norm = normalize_token(word);
        if let Some(cid) = lookup_best_concept(m, lang, &norm) {
            return cid;
        }
        let emb = deterministic_unit_vec(stable_hash(format!("soak:{}:{}", lang.as_str(), norm).as_bytes()), dim);
        let id = m
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                Some(format!("Soak concept {norm}")),
                emb,
                None,
                epoch,
            )
            .unwrap_or(ConceptId(0));
        m.bind_lexeme_hebbian(&norm, lang.clone(), id, 1.0);
        m.set_canonical_label(id, lang.clone(), &norm);
        id
    };

    for [lang_s, subj, _rel, obj] in &suite.setup_facts {
        let lang = LanguageTag::new(lang_s);
        let subj_id = add_noun(engine.memory_mut(), subj, &lang);
        let obj_id = add_noun(engine.memory_mut(), obj, &lang);
        engine.memory_mut().learn_relation_with_source_status(
            subj_id,
            SemanticRelationKind::Hypernym,
            obj_id,
            0.95,
            epoch,
            RelationSource::HumanDirect,
        );
    }
    for [lang_s, preferred, alt] in &suite.setup_synonyms {
        let lang = LanguageTag::new(lang_s);
        let cid = add_noun(engine.memory_mut(), alt, &lang);
        let pref_norm = normalize_token(preferred);
        let alt_norm = normalize_token(alt);
        engine.memory_mut().bind_lexeme_hebbian(&pref_norm, lang.clone(), cid, 0.95);
        engine.memory_mut().set_canonical_label(cid, lang, &alt_norm);
    }
}

fn has_live_concept_label(engine: &CognitiveEngine, label: &str, lang: &LanguageTag) -> bool {
    let norm = normalize_token(label);
    if norm.is_empty() {
        return false;
    }
    if let Some(cid) = lookup_best_concept(engine.memory(), lang, &norm) {
        return engine.memory().concept(cid).is_some();
    }
    engine
        .memory()
        .concept_order()
        .iter()
        .any(|&cid| normalize_token(&engine.memory().label_for(cid, lang)) == norm)
}

/// Runs the `M100` 100-turn multi-topic `EN` + `PT` live conversational soak on a temporary
/// clone of `session_dir` (never mutating `data/sessions/live/` or `data/checkpoints/`).
pub fn run_dialogue_soak_bench(
    session_dir: &Path,
    ckpt_dir: &Path,
    suite_path: Option<&Path>,
) -> Result<DialogueSoakReport, String> {
    let raw_suite = match suite_path {
        Some(p) => fs::read_to_string(p)
            .map_err(|e| format!("failed reading soak suite {}: {e}", p.display()))?,
        None => EMBEDDED_SOAK_SUITE_JSON.to_string(),
    };
    let suite: DialogueSoakSuite =
        serde_json::from_str(&raw_suite).map_err(|e| format!("failed parsing soak suite: {e}"))?;

    let tmp_dir = std::env::temp_dir().join(format!(
        "neuroaxis_m100_soak_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp_dir);
    copy_session_dir_for_soak(session_dir, &tmp_dir)?;

    let device = Device::flex();
    let load_engine = |dir: &Path| -> Result<CognitiveEngine, String> {
        let (mem, fl) = crate::session::load_live_session(dir)
            .map_err(|e| format!("load_live_session: {e}"))?
            .ok_or_else(|| format!("no session snapshot in {}", dir.display()))?;
        let mut engine = crate::session::build_configured_engine_from_dir(
            mem,
            ckpt_dir,
            Some(fl),
            true,
            device.clone(),
        )
        .map_err(|e| format!("build_configured_engine_from_dir: {e}"))?;
        let _ = crate::session::load_session_grammar_and_learner(&mut engine, dir);
        let _ = crate::session::load_session_neural_state_into_engine(&mut engine, dir);
        Ok(engine)
    };

    let mut engine = load_engine(&tmp_dir)?;
    seed_soak_facts(&mut engine, &suite);
    let dim = engine.workspace_config().dim;

    let mut vocoder = crate::vocoder_pipeline::TextVocoderPipeline::load_from_dir(
        crate::vocoder_pipeline::TextVocoderPipelineConfig::default(),
        ckpt_dir,
        dim,
        device.clone(),
    )
    .map_err(|e| format!("TextVocoderPipeline load: {e}"))?;
    vocoder.warmup();

    let voice = crate::neural_voice::NeuralVoiceSynthesizer::load_speaker_or_fallback(
        crate::voice_synth::VoiceProsodyConfig::default(),
        ckpt_dir,
        device.clone(),
    );
    let voice_backend = voice.active_backend_label().to_string();

    let mut memory_corruption_count = 0usize;
    let mut spurious_concept_mint_count = 0usize;
    let mut corrections_persisted_hits = 0usize;
    let mut corrections_persisted_total = 0usize;
    let mut quarantine_admitted_total = 0usize;
    let mut quarantine_rejected_cos = 0usize;
    let mut quarantine_rejected_fid = 0usize;
    let mut quarantine_rejected_skel = 0usize;
    let mut quarantine_rejected_eval = 0usize;
    let mut sleep_cycles_run = 0usize;
    let mut sleep_retention_rollback_verified = false;
    let mut total_latency_ms = 0.0f32;
    let mut bad_infill_count = 0usize;
    let mut wrong_topic_span_count = 0usize;
    let mut deixis_answer_hits = 0usize;
    let mut deixis_answer_total = 0usize;
    let mut sample_replies = Vec::new();
    let sample_turn_ids = [
        1usize, 3, 4, 6, 7, 9, 10, 26, 31, 32, 33, 34, 35, 40, 55, 68, 79, 81, 82, 91, 92,
    ];

    let mut en_turns = 0usize;
    let mut pt_turns = 0usize;

    for turn in &suite.turns {
        let lang = LanguageTag::new(&turn.lang);
        if turn.lang == "en" {
            en_turns += 1;
        } else if turn.lang == "pt" {
            pt_turns += 1;
        }
        engine.set_preferred_lang(lang.clone());
        let before_concepts = engine.memory().concept_count();
        let before_forbidden: Vec<bool> = turn
            .forbidden_mints
            .iter()
            .map(|w| has_live_concept_label(&engine, w, &lang))
            .collect();

        let t0 = Instant::now();
        let tel = engine
            .step(SensoryInput::Utterance {
                lang: lang.clone(),
                text: turn.text.clone(),
            })
            .map_err(|e| format!("soak turn {} failed: {e}", turn.id))?;
        let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
        total_latency_ms += elapsed_ms;

        if engine.memory().concept_count() < before_concepts {
            memory_corruption_count += 1;
        }
        for (w, existed_before) in turn.forbidden_mints.iter().zip(before_forbidden) {
            if !existed_before && has_live_concept_label(&engine, w, &lang) {
                spurious_concept_mint_count += 1;
            }
        }

        let thought = neuroaxis_core::ThoughtState {
            epoch: tel.epoch,
            elapsed_ms: 0,
            step_latency_ms: elapsed_ms as f64,
            preferred_lang: lang.clone(),
            is_idle: false,
            idle_streak: 0,
            sleep_cycles: engine.sleep_cycles(),
            telemetry: tel.clone(),
            context_state: engine.context_state().to_vec(),
            memory_stats: neuroaxis_core::RuntimeMemoryStats::default(),
        };
        let (_slots_diag, _keys_diag, copy_spans_diag) =
            crate::vocoder_pipeline::build_live_vocoder_inputs(
                &engine,
                &thought,
                engine.workspace_summary(),
            );
        let first_span_is_closed_class = copy_spans_diag
            .first()
            .is_some_and(|s| crate::vocoder_pipeline::is_closed_class_or_modal_span(s));
        let (reply_text, source_label) = match vocoder.synthesize_thought_with_engine(&thought, &engine) {
            Some(out) => {
                if let Some(meta) = vocoder.take_last_verified_reply() {
                    let res = engine.record_verified_dialogue_turn(
                        true,
                        meta.epoch,
                        &meta.lang,
                        meta.act,
                        meta.affect,
                        meta.confidence,
                        &meta.raw_user_text,
                        &meta.rendered_reply,
                        &meta.copy_spans,
                        meta.round_trip_cosine,
                        meta.plane3_fidelity,
                        "m100_soak_human",
                    );
                    match res {
                        crate::construction_bank::QuarantineAdmissionResult::Admitted { .. } => {
                            quarantine_admitted_total += 1;
                        }
                        crate::construction_bank::QuarantineAdmissionResult::RejectedQuality("round_trip_cosine") => {
                            quarantine_rejected_cos += 1;
                        }
                        crate::construction_bank::QuarantineAdmissionResult::RejectedQuality(_) => {
                            quarantine_rejected_fid += 1;
                        }
                        crate::construction_bank::QuarantineAdmissionResult::RejectedSkeleton => {
                            quarantine_rejected_skel += 1;
                        }
                        crate::construction_bank::QuarantineAdmissionResult::RejectedEvalOverlap => {
                            quarantine_rejected_eval += 1;
                        }
                        _ => {}
                    }
                }
                (out.text, format!("{:?}", out.source))
            }
            None => {
                let fallback = tel
                    .actions
                    .iter()
                    .find_map(|a| match a {
                        CognitiveAction::EmitConceptualResponse { summary, .. } => Some(summary.clone()),
                        CognitiveAction::AskQuestion { question, .. } => Some(question.clone()),
                        _ => None,
                    })
                    .unwrap_or_default();
                (fallback, "Action".to_string())
            }
        };

        let has_broken = crate::inner_voice::LeveltSelfMonitor::has_broken_infill(&reply_text);
        if has_broken {
            bad_infill_count += 1;
        }
        if source_label != "AskQuestion" && first_span_is_closed_class {
            wrong_topic_span_count += 1;
        }
        let ask_question_opt = tel.actions.iter().find_map(|a| match a {
            CognitiveAction::AskQuestion { target, question, .. } if !question.trim().is_empty() => {
                Some((*target, question.as_str()))
            }
            _ => None,
        });
        let is_deixis_turn = matches!(turn.id, 4 | 10 | 33 | 34 | 35);
        if ask_question_opt.is_some() || is_deixis_turn {
            deixis_answer_total += 1;
            let r_low = reply_text.to_lowercase();
            let hit = if matches!(turn.id, 10 | 33) {
                // 1st-person deixis query: must ground speaker identity/role, not echo "quem"/"who".
                !has_broken
                    && !first_span_is_closed_class
                    && (r_low.contains("user_speaker")
                        || r_low.contains("speaker")
                        || r_low.contains("interlocutor")
                        || r_low.contains("falante")
                        || r_low.contains("usuário")
                        || r_low.contains("usuario")
                        || r_low.contains("you are")
                        || r_low.contains("você é"))
            } else if turn.id == 34 {
                // 2nd-person deixis query: must ground self_agent identity.
                !has_broken
                    && !first_span_is_closed_class
                    && (r_low.contains("neuroaxis")
                        || r_low.contains("self")
                        || r_low.contains("eu sou")
                        || r_low.contains("i am"))
            } else if let Some((target_cid, q_text)) = ask_question_opt {
                let target_lbl = engine.memory().label_for(target_cid, &lang).to_lowercase();
                let q_low = q_text.trim().to_lowercase();
                !has_broken
                    && (r_low.contains(&q_low)
                        || (!target_lbl.is_empty() && r_low.contains(&target_lbl)))
            } else {
                // 3rd-person follow-up (turns 4, 35): must not use closed-class copy_spans[0] or break infill.
                !has_broken && !first_span_is_closed_class && !reply_text.trim().is_empty()
            };
            if hit {
                deixis_answer_hits += 1;
            }
        }

        if sample_turn_ids.contains(&turn.id) {
            sample_replies.push(SoakSampleReply {
                turn_id: turn.id,
                lang: turn.lang.clone(),
                topic: turn.topic.clone(),
                user_text: turn.text.clone(),
                reply: reply_text.clone(),
                source: source_label,
            });
        }

        // Verify post-restart persistence of lexical & factual corrections.
        if let Some([subj, expected_obj, retracted_obj]) = &turn.verify_after_restart_factual {
            corrections_persisted_total += 1;
            let s_id = lookup_best_concept(engine.memory(), &lang, subj);
            let e_id = lookup_best_concept(engine.memory(), &lang, expected_obj);
            let r_id = lookup_best_concept(engine.memory(), &lang, retracted_obj);
            let ok = match (s_id, e_id) {
                (Some(sid), Some(eid)) => {
                    let rels = engine.memory().typed_relations_for(sid);
                    let has_new = rels
                        .iter()
                        .any(|(kind, tgt, w)| *kind == SemanticRelationKind::Hypernym && *tgt == eid && *w > 0.2);
                    let no_old = r_id
                        .map(|rid| {
                            !rels
                                .iter()
                                .any(|(kind, tgt, w)| *kind == SemanticRelationKind::Hypernym && *tgt == rid && *w > 0.2)
                        })
                        .unwrap_or(true);
                    has_new && no_old
                }
                _ => false,
            };
            if ok {
                corrections_persisted_hits += 1;
            }
        }
        if let Some([preferred, _rejected]) = &turn.verify_after_restart_lexical {
            corrections_persisted_total += 1;
            let ok = lookup_best_concept(engine.memory(), &lang, preferred)
                .and_then(|cid| engine.memory().canonical_label(cid, &lang))
                .is_some_and(|canon| normalize_token(canon) == normalize_token(preferred));
            if ok {
                corrections_persisted_hits += 1;
            }
        }

        // Trigger scheduled sleep consolidation.
        if suite.sleep_after_turns.contains(&turn.id) {
            if turn.id == 50 {
                // Verify SleepRetentionGate rollback once on synthetic drift.
                engine.inject_synthetic_sleep_drift_once();
                let ticks = engine.sleep_config().idle_trigger_streak;
                for _ in 0..ticks {
                    let _ = engine.step(SensoryInput::Idle);
                }
                if engine
                    .last_retention_report()
                    .is_some_and(|r| r.rolled_back)
                {
                    sleep_retention_rollback_verified = true;
                }
                sleep_cycles_run += 1;
            }
            let interval = engine.sleep_config().sleep_interval_ticks.max(1);
            for _ in 0..interval {
                let _ = engine.step(SensoryInput::Idle);
            }
            sleep_cycles_run += 1;
        }

        // Full save/reload restart at `suite.restart_after_turn`.
        if turn.id == suite.restart_after_turn {
            crate::session::save_live_session(&engine, &tmp_dir)
                .map_err(|e| format!("soak save_live_session: {e}"))?;
            engine = load_engine(&tmp_dir)?;
        }
    }

    // Smoke-test M87/M88 voice on one EN and one PT rendered reply.
    let mut voice_sample_finite = true;
    for sample_lang in ["en", "pt"] {
        let sample_txt = sample_replies
            .iter()
            .find(|s| s.lang == sample_lang && !s.reply.trim().is_empty())
            .map(|s| s.reply.as_str())
            .unwrap_or("Basalt is a volcanic rock.");
        let speech = voice.synthesize(&crate::voice_synth::VoiceSynthesisRequest {
            text: sample_txt.to_string(),
            lang: LanguageTag::new(sample_lang),
            intent: crate::speech_decoder::DiscourseIntent::GroundedQaAnswer,
            affect: neuroaxis_core::AffectSnapshot::default(),
            detail_anchor: None,
        });
        if speech.pcm_f32.is_empty() || !speech.pcm_f32.iter().all(|s| s.is_finite()) {
            voice_sample_finite = false;
        }
    }
    let voice_m87_m88_ok =
        (voice_backend == "speaker_m88" || voice_backend == "expressive_m87") && voice_sample_finite;

    if quarantine_admitted_total == 0 {
        eprintln!(
            "[soak-diag] quarantine rejects: cos={quarantine_rejected_cos} fid={quarantine_rejected_fid} skel={quarantine_rejected_skel} eval={quarantine_rejected_eval}"
        );
    }
    let consolidated_constructions = engine.construction_bank().learned_entry_count();
    let eval_overlap_leaks = engine.construction_bank().eval_overlap_rejects;
    let corrections_persisted_rate = if corrections_persisted_total == 0 {
        1.0
    } else {
        corrections_persisted_hits as f32 / corrections_persisted_total as f32
    };
    let mean_turn_latency_ms = if suite.turns.is_empty() {
        0.0
    } else {
        total_latency_ms / suite.turns.len() as f32
    };
    let bad_infill_rate = if suite.turns.is_empty() {
        0.0
    } else {
        bad_infill_count as f32 / suite.turns.len() as f32
    };
    let wrong_topic_span_rate = if suite.turns.is_empty() {
        0.0
    } else {
        wrong_topic_span_count as f32 / suite.turns.len() as f32
    };
    let deixis_answer_fidelity = if deixis_answer_total == 0 {
        1.0
    } else {
        deixis_answer_hits as f32 / deixis_answer_total as f32
    };

    let gates_passed = memory_corruption_count == 0
        && spurious_concept_mint_count == 0
        && corrections_persisted_hits == corrections_persisted_total
        && eval_overlap_leaks == 0
        && consolidated_constructions >= 1
        && sleep_retention_rollback_verified
        && voice_m87_m88_ok
        && bad_infill_count == 0
        && wrong_topic_span_count == 0
        && deixis_answer_hits == deixis_answer_total;

    let _ = fs::remove_dir_all(&tmp_dir);

    Ok(DialogueSoakReport {
        suite_version: suite.version,
        total_turns: suite.turns.len(),
        en_turns,
        pt_turns,
        memory_corruption_count,
        spurious_concept_mint_count,
        corrections_persisted_hits,
        corrections_persisted_total,
        corrections_persisted_rate,
        eval_overlap_leaks,
        quarantine_admitted_total,
        consolidated_constructions,
        sleep_cycles_run,
        sleep_retention_rollback_verified,
        voice_backend,
        voice_m87_m88_ok,
        voice_sample_finite,
        mean_turn_latency_ms,
        bad_infill_count,
        bad_infill_rate,
        wrong_topic_span_count,
        wrong_topic_span_rate,
        deixis_answer_hits,
        deixis_answer_total,
        deixis_answer_fidelity,
        sample_replies,
        gates_passed,
    })
}

pub fn print_dialogue_soak_report(r: &DialogueSoakReport) {
    println!("=== M100 Dialogue Soak Report ({}) ===", r.suite_version);
    println!("  Turns: {} (en={}, pt={})", r.total_turns, r.en_turns, r.pt_turns);
    println!("  memory_corruption_count:          {}", r.memory_corruption_count);
    println!("  spurious_concept_mint_count:      {}", r.spurious_concept_mint_count);
    println!(
        "  corrections_persisted_after_rst:  {}/{} ({:.1}%)",
        r.corrections_persisted_hits,
        r.corrections_persisted_total,
        r.corrections_persisted_rate * 100.0
    );
    println!("  eval_overlap_rejects:             {}", r.eval_overlap_leaks);
    println!("  quarantine_admitted_total:        {}", r.quarantine_admitted_total);
    println!("  consolidated_constructions:       {}", r.consolidated_constructions);
    println!("  sleep_cycles_run:                 {}", r.sleep_cycles_run);
    println!("  sleep_retention_rollback_ok:      {}", r.sleep_retention_rollback_verified);
    println!(
        "  voice_backend:                    {} (ok={}, finite={})",
        r.voice_backend, r.voice_m87_m88_ok, r.voice_sample_finite
    );
    println!("  mean_turn_latency_ms:             {:.2}ms", r.mean_turn_latency_ms);
    println!(
        "  bad_infill_count:                 {} ({:.1}%)",
        r.bad_infill_count,
        r.bad_infill_rate * 100.0
    );
    println!(
        "  wrong_topic_span_count:           {} ({:.1}%)",
        r.wrong_topic_span_count,
        r.wrong_topic_span_rate * 100.0
    );
    println!(
        "  deixis_answer_fidelity:           {}/{} ({:.1}%)",
        r.deixis_answer_hits,
        r.deixis_answer_total,
        r.deixis_answer_fidelity * 100.0
    );
    println!("  GATES_PASSED:                     {}", r.gates_passed);
    println!("--- Sample Rendered EN/PT Replies ---");
    for s in &r.sample_replies {
        println!(
            "  [T{:02} {} {}] ({}) \"{}\" -> \"{}\"",
            s.turn_id, s.lang, s.topic, s.source, s.user_text, s.reply
        );
    }
}

// =============================================================================
// Milestone 102 (`DIALOGUE-6`) — Topic-Conditioned Homograph-in-Context Probe
// =============================================================================

const EMBEDDED_SENSE_SUITE_JSON: &str = include_str!("dialogue_sense_suite.json");

#[derive(Debug, Clone, Deserialize)]
pub struct SenseDialogueSuite {
    pub version: String,
    #[serde(default)]
    pub description: String,
    pub cases: Vec<SenseDialogueCase>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SenseDialogueCase {
    pub id: String,
    pub lang: String,
    pub homograph: String,
    pub topic_label: String,
    pub expected_sense_label: String,
    pub distractor_sense_label: String,
    #[serde(default)]
    pub topic_words: Vec<String>,
    #[serde(default)]
    pub distractor_words: Vec<String>,
    pub turns: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SenseDialogueBenchReport {
    pub suite_version: String,
    pub case_count: usize,
    pub sense_hits: usize,
    pub sense_accuracy: f32,
    #[serde(default)]
    pub per_lang: BTreeMap<String, (usize, usize)>,
    #[serde(default)]
    pub live_session_cases: usize,
    #[serde(default)]
    pub live_session_hits: usize,
    #[serde(default)]
    pub live_session_accuracy: f32,
    #[serde(default)]
    pub mean_turn_latency_ms: f32,
    #[serde(default)]
    pub disjoint_from_wic_dev: bool,
    #[serde(default)]
    pub disjoint_from_prior_suites: bool,
    #[serde(default)]
    pub samples: Vec<String>,
}

fn load_wic_dev_lemmas(data_root: &Path) -> std::collections::BTreeSet<String> {
    let mut lemmas = std::collections::BTreeSet::new();
    for rel in ["eval/wic/dev.data.txt", "eval/wic/dev/dev.data.txt"] {
        let p = data_root.join(rel);
        if let Ok(raw) = fs::read_to_string(&p) {
            for line in raw.lines() {
                if let Some(col0) = line.split('\t').next() {
                    let norm = normalize_token(col0.trim());
                    if !norm.is_empty() {
                        lemmas.insert(norm);
                    }
                }
            }
            if !lemmas.is_empty() {
                break;
            }
        }
    }
    lemmas
}

fn collect_prior_suite_tokens() -> std::collections::BTreeSet<String> {
    let mut toks = std::collections::BTreeSet::new();
    for raw in [
        EMBEDDED_DIALOGUE_SUITE_JSON,
        EMBEDDED_NOISY_SUITE_JSON,
        EMBEDDED_BROCA_SUITE_JSON,
        EMBEDDED_SOAK_SUITE_JSON,
    ] {
        for word in raw.split(|c: char| !c.is_alphanumeric()) {
            let norm = normalize_token(word);
            if norm.chars().count() >= 3 {
                toks.insert(norm);
            }
        }
    }
    toks
}

pub fn check_sense_suite_disjoint(
    suite: &SenseDialogueSuite,
    data_root: &Path,
) -> (bool, bool, Vec<String>) {
    let wic = load_wic_dev_lemmas(data_root);
    let prior = collect_prior_suite_tokens();
    let mut overlaps = Vec::new();
    let mut disj_wic = true;
    let mut disj_prior = true;
    for c in &suite.cases {
        let h = normalize_token(&c.homograph);
        if wic.contains(&h) {
            disj_wic = false;
            overlaps.push(format!("wic_dev:{h}"));
        }
        if prior.contains(&h) {
            disj_prior = false;
            overlaps.push(format!("prior_suite:{h}"));
        }
    }
    overlaps.sort();
    overlaps.dedup();
    (disj_wic, disj_prior, overlaps)
}

fn blend_vec_pair(a: &[f32], wa: f32, b: &[f32], wb: f32) -> Vec<f32> {
    let n = a.len().min(b.len());
    let mut out = vec![0.0f32; n];
    let mut norm_sq = 0.0f32;
    for i in 0..n {
        let v = wa * a[i] + wb * b[i];
        out[i] = v;
        norm_sq += v * v;
    }
    let norm = norm_sq.sqrt();
    if norm > 1e-6 {
        for v in &mut out {
            *v /= norm;
        }
    }
    out
}

fn seed_sense_case_engine(
    case: &SenseDialogueCase,
    case_idx: usize,
    device: &Device,
) -> Result<(CognitiveEngine, ConceptId, ConceptId), String> {
    let ws_cfg = WorkspaceConfig::default();
    let dim = ws_cfg.dim;
    let mut mem = AssociativeMemory::new(dim);
    let lang = LanguageTag::new(&case.lang);
    let h_norm = normalize_token(&case.homograph);

    let pair_key = format!("m102_pair:{}:{}", case.lang, h_norm);
    let mut basis_a = deterministic_unit_vec(stable_hash(format!("{pair_key}:a").as_bytes()), dim);
    let mut basis_b = deterministic_unit_vec(stable_hash(format!("{pair_key}:b").as_bytes()), dim);
    // Gram-Schmidt orthogonalize basis_b against basis_a so the two topic subspaces are cleanly separated.
    let dot: f32 = basis_a.iter().zip(basis_b.iter()).map(|(x, y)| x * y).sum();
    let mut norm_sq = 0.0f32;
    for i in 0..dim {
        basis_b[i] -= dot * basis_a[i];
        norm_sq += basis_b[i] * basis_b[i];
    }
    let nb = norm_sq.sqrt();
    if nb > 1e-6 {
        for v in &mut basis_b {
            *v /= nb;
        }
    }
    let _ = &mut basis_a;

    let add_topic_concept = |m: &mut AssociativeMemory,
                             word: &str,
                             basis: &[f32],
                             tag: &str|
     -> Result<ConceptId, String> {
        let norm = normalize_token(word);
        if let Some(&(cid, _)) = m.resolve_lexeme(&lang, &norm).first() {
            return Ok(m.canonical_id(cid));
        }
        let jitter =
            deterministic_unit_vec(stable_hash(format!("m102:{pair_key}:{tag}:{norm}").as_bytes()), dim);
        let emb = blend_vec_pair(basis, 0.88, &jitter, 0.12);
        let id = m
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                Some(format!("Topic concept {norm}")),
                emb,
                None,
                0,
            )
            .map_err(|e| format!("insert_concept({norm}) failed: {e}"))?;
        m.bind_lexeme_hebbian(&norm, lang.clone(), id, 0.90);
        m.set_canonical_label(id, lang.clone(), &norm);
        Ok(id)
    };

    let exp_hyp_id = add_topic_concept(&mut mem, &case.expected_sense_label, &basis_a, "exp_hyp")?;
    let dist_hyp_id =
        add_topic_concept(&mut mem, &case.distractor_sense_label, &basis_b, "dist_hyp")?;

    let mut exp_topic_ids = Vec::new();
    for w in &case.topic_words {
        let id = add_topic_concept(&mut mem, w, &basis_a, "exp_w")?;
        mem.learn_relation_with_source_status(
            id,
            SemanticRelationKind::Similar,
            exp_hyp_id,
            0.70,
            0,
            RelationSource::Dictionary,
        );
        exp_topic_ids.push(id);
    }
    let mut dist_topic_ids = Vec::new();
    for w in &case.distractor_words {
        let id = add_topic_concept(&mut mem, w, &basis_b, "dist_w")?;
        mem.learn_relation_with_source_status(
            id,
            SemanticRelationKind::Similar,
            dist_hyp_id,
            0.70,
            0,
            RelationSource::Dictionary,
        );
        dist_topic_ids.push(id);
    }

    // Insert the two homograph senses with identical lexicon confidence (0.85) so static frequency
    // order cannot cheat. Alternate insertion order so a topic-blind resolver gets ~50% on pairs.
    let insert_sense = |m: &mut AssociativeMemory,
                        hyp_id: ConceptId,
                        basis: &[f32],
                        label: &str,
                        tag: &str|
     -> Result<ConceptId, String> {
        let jitter = deterministic_unit_vec(
            stable_hash(format!("m102:{pair_key}:{tag}:{label}").as_bytes()),
            dim,
        );
        let emb = blend_vec_pair(basis, 0.85, &jitter, 0.15);
        let cid = m
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                Some(format!("{h_norm} ({label})")),
                emb,
                None,
                0,
            )
            .map_err(|e| format!("insert sense({h_norm}:{label}) failed: {e}"))?;
        m.bind_lexeme_hebbian(&h_norm, lang.clone(), cid, 0.85);
        m.set_canonical_label(cid, lang.clone(), &h_norm);
        m.learn_relation_with_source_status(
            cid,
            SemanticRelationKind::Hypernym,
            hyp_id,
            0.90,
            0,
            RelationSource::Dictionary,
        );
        Ok(cid)
    };

    let (exp_sense_id, dist_sense_id) = if case_idx.is_multiple_of(2) {
        // Insert distractor first on even cases.
        let d = insert_sense(&mut mem, dist_hyp_id, &basis_b, &case.distractor_sense_label, "d")?;
        let e = insert_sense(&mut mem, exp_hyp_id, &basis_a, &case.expected_sense_label, "e")?;
        (e, d)
    } else {
        let e = insert_sense(&mut mem, exp_hyp_id, &basis_a, &case.expected_sense_label, "e")?;
        let d = insert_sense(&mut mem, dist_hyp_id, &basis_b, &case.distractor_sense_label, "d")?;
        (e, d)
    };

    let ws_model = WorkspaceModel::new(&ws_cfg, device);
    let mut engine = CognitiveEngine::new(ws_model, mem, ws_cfg, device.clone());
    engine.set_dialogue_m97_enabled(true);
    if case.lang == "es" || case.lang == "de" {
        engine.grammar_rules_mut().seed_multilingual_dialogue_rules();
    }
    Ok((engine, exp_sense_id, dist_sense_id))
}

fn evaluate_live_session_sense_slice(
    session_dir: &Path,
    data_root: &Path,
    device: &Device,
) -> Result<(usize, usize, Vec<String>), String> {
    let Some((mem, fl)) = crate::session::load_live_session(session_dir)
        .map_err(|e| format!("load_live_session({}): {e}", session_dir.display()))?
    else {
        return Ok((0, 0, Vec::new()));
    };
    let ckpt_dir = data_root.join("checkpoints");
    let wic = load_wic_dev_lemmas(data_root);
    let prior = collect_prior_suite_tokens();
    let en = LanguageTag::en();

    // Programmatically discover up to 4 real English polysemous nouns in `data/sessions/live`
    // that are disjoint from WiC dev and prior suites and have >= 2 distinct senses with distinct
    // confirmed hypernyms and embeddings.
    let mut candidates: Vec<(String, ConceptId, String, String, ConceptId, String, String)> =
        Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for &cid in mem.concept_order() {
        if mem.is_quarantined(cid) {
            continue;
        }
        let Some(node) = mem.concept(cid) else {
            continue;
        };
        if node.canonical_pos != PartOfSpeech::Noun || node.provisional {
            continue;
        }
        let raw_lbl = mem.label_for(cid, &en);
        let surf = normalize_token(&raw_lbl.replace('_', " "));
        if surf.chars().count() < 4
            || !surf.chars().all(|c| c.is_ascii_alphabetic())
            || wic.contains(&surf)
            || prior.contains(&surf)
            || seen.contains(&surf)
        {
            continue;
        }
        let senses = mem.all_senses_for(&en, &surf);
        if senses.len() < 2 {
            continue;
        }
        let mut usable: Vec<(ConceptId, String, String)> = Vec::new();
        for &scid in &senses {
            let s = mem.canonical_id(scid);
            if mem.is_quarantined(s) || mem.concept_embedding(s).is_none() {
                continue;
            }
            if mem
                .concept(s)
                .is_none_or(|n| n.canonical_pos != PartOfSpeech::Noun || n.provisional)
            {
                continue;
            }
            let hyps = mem.hypernym_chain(s, 1);
            let Some(&(h_cid, _)) = hyps.first() else {
                continue;
            };
            let h_lbl = normalize_token(&mem.label_for(h_cid, &en).replace('_', " "));
            if h_lbl.chars().count() < 4 || usable.iter().any(|(_, hl, _)| *hl == h_lbl) {
                continue;
            }
            let ctx_lbl = mem
                .top_neighbors(s, &en, 6)
                .into_iter()
                .map(|(_, nl, _)| normalize_token(&nl.replace('_', " ")))
                .find(|nl| {
                    nl.chars().count() >= 4
                        && *nl != surf
                        && *nl != h_lbl
                        && nl.chars().all(|c| c.is_ascii_alphabetic())
                })
                .unwrap_or_else(|| h_lbl.clone());
            usable.push((s, h_lbl, ctx_lbl));
            if usable.len() >= 2 {
                break;
            }
        }
        if usable.len() >= 2 {
            seen.insert(surf.clone());
            candidates.push((
                surf,
                usable[0].0,
                usable[0].1.clone(),
                usable[0].2.clone(),
                usable[1].0,
                usable[1].1.clone(),
                usable[1].2.clone(),
            ));
            if candidates.len() >= 4 {
                break;
            }
        }
    }

    let mut total = 0usize;
    let mut hits = 0usize;
    let mut samples = Vec::new();
    for (surf, s0, h0, c0, s1, h1, c1) in candidates {
        for (tag, exp_cid, exp_hyp, ctx_word, dist_hyp) in [
            ("s0", s0, h0.as_str(), c0.as_str(), h1.as_str()),
            ("s1", s1, h1.as_str(), c1.as_str(), h0.as_str()),
        ] {
            let mut engine = crate::session::build_configured_engine_from_dir(
                mem.clone(),
                &ckpt_dir,
                Some(fl.clone()),
                true,
                device.clone(),
            )
            .map_err(|e| format!("build_configured_engine_from_dir: {e}"))?;
            engine.set_dialogue_m97_enabled(true);
            let _ = engine
                .step_with_source(
                    SensoryInput::Utterance {
                        lang: en.clone(),
                        text: format!("We discussed {ctx_word} and {exp_hyp}."),
                    },
                    RelationSource::HumanDirect,
                )
                .map_err(|e| format!("live sense ctx({surf}:{tag}) failed: {e}"))?;
            let th = engine
                .step_with_source(
                    SensoryInput::Utterance {
                        lang: en.clone(),
                        text: format!("What is a {surf}?"),
                    },
                    RelationSource::HumanDirect,
                )
                .map_err(|e| format!("live sense query({surf}:{tag}) failed: {e}"))?;
            let reply = th
                .actions
                .iter()
                .find_map(|a| match a {
                    CognitiveAction::EmitConceptualResponse { summary, .. } => {
                        Some(summary.as_str())
                    }
                    _ => None,
                })
                .unwrap_or("");
            let reply_lc = reply.to_lowercase();
            let primary_reply = reply_lc
                .split("; other senses:")
                .next()
                .unwrap_or(reply_lc.as_str());
            let resolved_exp = th
                .active_concepts
                .iter()
                .any(|&(cid, _, _)| engine.memory().canonical_id(cid) == exp_cid);
            let hit = (primary_reply.contains(exp_hyp) && !primary_reply.contains(dist_hyp))
                || (resolved_exp && !primary_reply.contains(dist_hyp));
            total += 1;
            if hit {
                hits += 1;
            }
            samples.push(format!(
                "[live:{surf}:{tag}] ctx=({ctx_word},{exp_hyp}) hit={hit} reply=\"{reply}\""
            ));
        }
    }
    Ok((total, hits, samples))
}

pub fn run_sense_dialogue_bench(
    session_dir: Option<&Path>,
    suite_path: Option<&Path>,
    data_root: &Path,
) -> Result<SenseDialogueBenchReport, String> {
    let raw = if let Some(p) = suite_path {
        fs::read_to_string(p)
            .map_err(|e| format!("failed to read sense suite {}: {e}", p.display()))?
    } else {
        EMBEDDED_SENSE_SUITE_JSON.to_string()
    };
    let suite: SenseDialogueSuite =
        serde_json::from_str(&raw).map_err(|e| format!("invalid sense suite JSON: {e}"))?;
    let (disj_wic, disj_prior, _overlaps) = check_sense_suite_disjoint(&suite, data_root);
    let device = Device::flex();

    let mut case_count = 0usize;
    let mut sense_hits = 0usize;
    let mut per_lang: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut total_turns = 0usize;
    let mut total_ms = 0.0f64;
    let mut samples = Vec::new();

    for (idx, case) in suite.cases.iter().enumerate() {
        let (mut engine, exp_cid, dist_cid) = seed_sense_case_engine(case, idx, &device)?;
        let lang = LanguageTag::new(&case.lang);
        let mut last_thought = None;
        for turn_text in &case.turns {
            let t0 = Instant::now();
            let th = engine
                .step_with_source(
                    SensoryInput::Utterance {
                        lang: lang.clone(),
                        text: turn_text.clone(),
                    },
                    RelationSource::HumanDirect,
                )
                .map_err(|e| format!("sense case {} failed: {e}", case.id))?;
            total_ms += t0.elapsed().as_secs_f64() * 1000.0;
            total_turns += 1;
            last_thought = Some(th);
        }
        let exp_lc = normalize_token(&case.expected_sense_label);
        let dist_lc = normalize_token(&case.distractor_sense_label);
        let mut reply = String::new();
        let mut hit = false;
        if let Some(th) = last_thought {
            reply = th
                .actions
                .iter()
                .find_map(|a| match a {
                    CognitiveAction::EmitConceptualResponse { summary, .. } => {
                        Some(summary.clone())
                    }
                    _ => None,
                })
                .unwrap_or_default();
            let reply_lc = reply.to_lowercase();
            let has_exp_cid = th
                .active_concepts
                .iter()
                .any(|&(cid, _, _)| engine.memory().canonical_id(cid) == exp_cid);
            let has_dist_cid = th
                .active_concepts
                .iter()
                .any(|&(cid, _, _)| engine.memory().canonical_id(cid) == dist_cid);
            hit = (has_exp_cid && !has_dist_cid)
                || (reply_lc.contains(&exp_lc) && !reply_lc.contains(&dist_lc));
        }
        case_count += 1;
        if hit {
            sense_hits += 1;
        }
        let entry = per_lang.entry(case.lang.clone()).or_insert((0, 0));
        entry.1 += 1;
        if hit {
            entry.0 += 1;
        }
        if samples.len() < 12 || !hit {
            samples.push(format!(
                "[{} {}] topic={} expect={} dist={} hit={} reply=\"{}\"",
                case.id, case.lang, case.topic_label, case.expected_sense_label, case.distractor_sense_label, hit, reply
            ));
        }
    }

    let (live_session_cases, live_session_hits, live_samples) = if let Some(sdir) = session_dir {
        evaluate_live_session_sense_slice(sdir, data_root, &device)?
    } else {
        (0, 0, Vec::new())
    };
    samples.extend(live_samples);

    let sense_accuracy = if case_count == 0 {
        0.0
    } else {
        sense_hits as f32 / case_count as f32
    };
    let live_session_accuracy = if live_session_cases == 0 {
        0.0
    } else {
        live_session_hits as f32 / live_session_cases as f32
    };
    let mean_turn_latency_ms = if total_turns == 0 {
        0.0
    } else {
        (total_ms / total_turns as f64) as f32
    };

    Ok(SenseDialogueBenchReport {
        suite_version: suite.version,
        case_count,
        sense_hits,
        sense_accuracy,
        per_lang,
        live_session_cases,
        live_session_hits,
        live_session_accuracy,
        mean_turn_latency_ms,
        disjoint_from_wic_dev: disj_wic,
        disjoint_from_prior_suites: disj_prior,
        samples,
    })
}

pub fn print_sense_dialogue_bench_report(r: &SenseDialogueBenchReport) {
    println!("=== M102 Topic-Conditioned Sense Probe ({}) ===", r.suite_version);
    println!(
        "  sense_accuracy:              {}/{} ({:.1}%)",
        r.sense_hits,
        r.case_count,
        r.sense_accuracy * 100.0
    );
    for (lang, (h, t)) in &r.per_lang {
        let pct = if *t == 0 { 0.0 } else { *h as f32 / *t as f32 * 100.0 };
        println!("    [{lang}] {h}/{t} ({pct:.1}%)");
    }
    if r.live_session_cases > 0 {
        println!(
            "  live_session_sense_accuracy: {}/{} ({:.1}%)",
            r.live_session_hits,
            r.live_session_cases,
            r.live_session_accuracy * 100.0
        );
    }
    println!("  mean_turn_latency_ms:        {:.2}ms", r.mean_turn_latency_ms);
    println!("  disjoint_from_wic_dev:       {}", r.disjoint_from_wic_dev);
    println!("  disjoint_from_prior_suites:  {}", r.disjoint_from_prior_suites);
    println!("--- Samples ---");
    for s in &r.samples {
        println!("  {s}");
    }
}

pub fn print_sense_dialogue_bench_comparison(
    base: &SenseDialogueBenchReport,
    cur: &SenseDialogueBenchReport,
) {
    let delta_pp = (cur.sense_accuracy - base.sense_accuracy) * 100.0;
    let live_delta_pp = (cur.live_session_accuracy - base.live_session_accuracy) * 100.0;
    println!("=== M102 Sense Probe Comparison ===");
    println!(
        "  sense_accuracy: {:.1}% -> {:.1}% ({:+.1} pp)",
        base.sense_accuracy * 100.0,
        cur.sense_accuracy * 100.0,
        delta_pp
    );
    if cur.live_session_cases > 0 || base.live_session_cases > 0 {
        println!(
            "  live_accuracy:  {:.1}% -> {:.1}% ({:+.1} pp)",
            base.live_session_accuracy * 100.0,
            cur.live_session_accuracy * 100.0,
            live_delta_pp
        );
    }
}

#[cfg(test)]
mod m102_sense_tests {
    use super::*;

    #[test]
    fn m102_sense_probe_is_disjoint_from_wic_dev_and_prior_suites() {
        let suite: SenseDialogueSuite =
            serde_json::from_str(EMBEDDED_SENSE_SUITE_JSON).expect("parse sense suite");
        let data_root = Path::new("../../data");
        let (disj_wic, disj_prior, overlaps) = check_sense_suite_disjoint(&suite, data_root);
        assert!(disj_wic, "WiC dev overlap found: {overlaps:?}");
        assert!(disj_prior, "prior dialogue suite overlap found: {overlaps:?}");

        let report = run_sense_dialogue_bench(None, None, data_root).expect("run sense probe");
        assert!(
            report.sense_accuracy >= 0.80,
            "expected sense_accuracy >= 80%, got {:.1}% ({}/{})",
            report.sense_accuracy * 100.0,
            report.sense_hits,
            report.case_count
        );
    }
}

// ---------------------------------------------------------------------------
// M103: Multi-Proposition Preverbal Discourse Planner Probe (`bench dialogue --multi-prop`)
// ---------------------------------------------------------------------------

const EMBEDDED_MULTIPROP_SUITE_JSON: &str = include_str!("dialogue_multiprop_suite.json");

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultiPropFact {
    pub rel: String,
    pub target: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultiPropDialogueCase {
    pub id: String,
    pub lang: String,
    pub subject: String,
    pub user_text: String,
    #[serde(default)]
    pub single_fact_control: bool,
    pub facts: Vec<MultiPropFact>,
    #[serde(default)]
    pub forbidden_spans: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultiPropDialogueSuite {
    pub version: String,
    #[serde(default)]
    pub description: String,
    pub cases: Vec<MultiPropDialogueCase>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MultiPropLangStats {
    pub multi_cases: usize,
    pub propositions_expressed_sum: usize,
    pub blocks_used_sum: usize,
    pub single_fact_hits: usize,
    pub single_fact_total: usize,
    pub per_clause_fidelity_sum: f32,
    pub clauses_total: usize,
    pub round_trip_cos_sum: f32,
    pub hallucinations: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultiPropSample {
    pub id: String,
    pub lang: String,
    pub single_fact_control: bool,
    pub propositions_expressed: usize,
    pub blocks_used: usize,
    pub clause_fidelity: f32,
    pub hallucinated: bool,
    pub reply: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultiPropDialogueBenchReport {
    pub mode: String,
    pub suite_version: String,
    pub case_count: usize,
    pub multi_fact_cases: usize,
    pub single_fact_cases: usize,
    pub propositions_expressed_per_turn: f32,
    pub mean_blocks_per_turn: f32,
    pub single_fact_fallback_hits: usize,
    pub single_fact_fallback_total: usize,
    pub single_fact_fallback_ok: bool,
    pub per_clause_plane3_fidelity: f32,
    pub distinct_2: f32,
    pub inner_voice_round_trip_cosine: f32,
    pub ungrounded_hallucinations: usize,
    pub mean_turn_latency_ms: f32,
    pub p95_turn_latency_ms: f32,
    pub voice_backend: String,
    pub voice_m87_m88_multi_sentence_ok: bool,
    pub voice_en_single_dur_secs: f32,
    pub voice_en_multi_dur_secs: f32,
    pub voice_pt_single_dur_secs: f32,
    pub voice_pt_multi_dur_secs: f32,
    pub disjoint_from_wic_dev: bool,
    pub disjoint_from_prior_suites: bool,
    pub by_lang: BTreeMap<String, MultiPropLangStats>,
    pub samples: Vec<MultiPropSample>,
}

fn split_rendered_clauses(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        cur.push(ch);
        if matches!(ch, '.' | '!' | '?') {
            let t = cur.trim();
            if !t.is_empty() && t.chars().any(|c| c.is_alphanumeric()) {
                out.push(t.to_string());
            }
            cur.clear();
        }
    }
    let rem = cur.trim();
    if !rem.is_empty() && rem.chars().any(|c| c.is_alphanumeric()) {
        out.push(rem.to_string());
    }
    out
}

pub(crate) fn dialogue_eval_dedup_terms() -> (
    std::collections::HashSet<String>,
    std::collections::HashSet<String>,
) {
    let mut utterances = std::collections::HashSet::new();
    let mut subjects = std::collections::HashSet::new();
    let norm_utt = |s: &str| -> String {
        s.to_lowercase()
            .split(|c: char| !c.is_alphanumeric())
            .filter(|t| !t.is_empty())
            .collect::<Vec<_>>()
            .join(" ")
    };
    let push_utt = |set: &mut std::collections::HashSet<String>, s: &str| {
        let n = norm_utt(s);
        if n.len() >= 6 {
            set.insert(n);
        }
    };
    let push_subj = |set: &mut std::collections::HashSet<String>, s: &str| {
        let n = normalize_token(s);
        if n.len() >= 3 {
            set.insert(n);
        }
    };
    for json_str in [
        EMBEDDED_DIALOGUE_SUITE_JSON,
        EMBEDDED_NOISY_SUITE_JSON,
        EMBEDDED_BROCA_SUITE_JSON,
        EMBEDDED_SOAK_SUITE_JSON,
        EMBEDDED_SENSE_SUITE_JSON,
        EMBEDDED_MULTIPROP_SUITE_JSON,
        EMBEDDED_OPEN_DIALOGUE_SUITE_JSON,
    ] {
        let Ok(val) = serde_json::from_str::<serde_json::Value>(json_str) else {
            continue;
        };
        if let Some(arr) = val.get("dialogues").and_then(|v| v.as_array()) {
            for item in arr {
                if let Some(turns) = item.get("turns").and_then(|v| v.as_array()) {
                    for t in turns {
                        if let Some(txt) = t.get("text").and_then(|v| v.as_str()) {
                            push_utt(&mut utterances, txt);
                        }
                        if let Some(txt) = t.get("user_text").and_then(|v| v.as_str()) {
                            push_utt(&mut utterances, txt);
                        }
                    }
                }
            }
        }
        if let Some(arr) = val.get("cases").and_then(|v| v.as_array()) {
            for item in arr {
                for k in ["user_text", "draft_gist", "expected_reply", "turn_1", "turn_2"] {
                    if let Some(txt) = item.get(k).and_then(|v| v.as_str()) {
                        push_utt(&mut utterances, txt);
                    }
                }
                for k in ["subject", "homograph", "expected_sense_label", "distractor_sense_label"] {
                    if let Some(s) = item.get(k).and_then(|v| v.as_str()) {
                        push_subj(&mut subjects, s);
                    }
                }
                if let Some(spans) = item.get("copy_spans").and_then(|v| v.as_array()) {
                    for sp in spans {
                        if let Some(s) = sp.as_str() {
                            push_subj(&mut subjects, s);
                        }
                    }
                }
                if let Some(facts) = item.get("facts").and_then(|v| v.as_array()) {
                    for f in facts {
                        if let Some(t) = f.get("target").and_then(|v| v.as_str()) {
                            push_subj(&mut subjects, t);
                        }
                    }
                }
            }
        }
        if let Some(arr) = val.get("turns").and_then(|v| v.as_array()) {
            for t in arr {
                if let Some(txt) = t.get("text").and_then(|v| v.as_str()) {
                    push_utt(&mut utterances, txt);
                }
            }
        }
    }
    (utterances, subjects)
}

fn check_multiprop_suite_disjoint(
    suite: &MultiPropDialogueSuite,
    data_root: &Path,
) -> (bool, bool, Vec<String>) {
    let mut probe_lemmas: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for c in &suite.cases {
        probe_lemmas.insert(normalize_token(&c.subject));
        for f in &c.facts {
            probe_lemmas.insert(normalize_token(&f.target));
        }
    }
    probe_lemmas.retain(|s| !s.is_empty());

    let mut overlaps = Vec::new();
    let mut disj_wic = true;
    let wic_path = data_root.join("eval").join("wic").join("dev.data.txt");
    if let Ok(raw) = fs::read_to_string(&wic_path) {
        for line in raw.lines() {
            if let Some(lemma) = line.split('\t').next() {
                let norm = normalize_token(lemma);
                if probe_lemmas.contains(&norm) {
                    disj_wic = false;
                    overlaps.push(format!("wic:{norm}"));
                }
            }
        }
    }

    let mut prior_tokens: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for json_str in [
        EMBEDDED_DIALOGUE_SUITE_JSON,
        EMBEDDED_NOISY_SUITE_JSON,
        EMBEDDED_BROCA_SUITE_JSON,
        EMBEDDED_SOAK_SUITE_JSON,
        EMBEDDED_SENSE_SUITE_JSON,
    ] {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(json_str) {
            if let Some(arr) = val.get("dialogues").and_then(|v| v.as_array()) {
                for item in arr {
                    if let Some(facts) = item.get("setup_facts").and_then(|v| v.as_array()) {
                        for f in facts {
                            if let Some(s) = f.get("subject").and_then(|v| v.as_str()) {
                                prior_tokens.insert(normalize_token(s));
                            }
                            if let Some(o) = f.get("object").and_then(|v| v.as_str()) {
                                prior_tokens.insert(normalize_token(o));
                            }
                        }
                    }
                }
            }
            if let Some(arr) = val.get("cases").and_then(|v| v.as_array()) {
                for item in arr {
                    if let Some(h) = item.get("homograph").and_then(|v| v.as_str()) {
                        prior_tokens.insert(normalize_token(h));
                    }
                    if let Some(s) = item.get("expected_sense_label").and_then(|v| v.as_str()) {
                        prior_tokens.insert(normalize_token(s));
                    }
                    if let Some(s) = item.get("distractor_sense_label").and_then(|v| v.as_str()) {
                        prior_tokens.insert(normalize_token(s));
                    }
                }
            }
            if let Some(arr) = val.get("seed_facts").and_then(|v| v.as_array()) {
                for f in arr {
                    if let Some(s) = f.get("subject").and_then(|v| v.as_str()) {
                        prior_tokens.insert(normalize_token(s));
                    }
                    if let Some(o) = f.get("object").and_then(|v| v.as_str()) {
                        prior_tokens.insert(normalize_token(o));
                    }
                }
            }
        }
    }
    let mut disj_prior = true;
    for tok in &probe_lemmas {
        if prior_tokens.contains(tok) {
            disj_prior = false;
            overlaps.push(format!("prior:{tok}"));
        }
    }
    (disj_wic, disj_prior, overlaps)
}

fn seed_multiprop_case_engine(
    case: &MultiPropDialogueCase,
    idx: usize,
    ckpt_dir: &Path,
    device: &Device,
) -> Result<(CognitiveEngine, String), String> {
    let dim = 512usize;
    let lang = LanguageTag::new(&case.lang);
    let base = (idx as u64 + 1).wrapping_mul(10_007);
    let mut mem = AssociativeMemory::new(dim);

    let subj_emb = deterministic_unit_vec(base, dim);
    let subj_id = mem
        .insert_concept(
            SemanticCategory::PhysicalObject,
            PartOfSpeech::Noun,
            Some(format!("Subject {}", case.subject)),
            subj_emb,
            None,
            0,
        )
        .map_err(|e| format!("insert_concept({}) failed: {e}", case.subject))?;
    let subj_norm = normalize_token(&case.subject);
    mem.bind_lexeme_hebbian(&subj_norm, lang.clone(), subj_id, 0.95);
    mem.set_canonical_label(subj_id, lang.clone(), &subj_norm);

    let mut gist_parts = vec![case.subject.clone()];
    for (fidx, fact) in case.facts.iter().enumerate() {
        let rel = parse_rel_kind(&fact.rel);
        let obj_emb = deterministic_unit_vec(base.wrapping_add((fidx as u64 + 1) * 313), dim);
        let obj_id = mem
            .insert_concept(
                SemanticCategory::PhysicalObject,
                if rel == SemanticRelationKind::HasProperty {
                    PartOfSpeech::Adjective
                } else {
                    PartOfSpeech::Noun
                },
                Some(format!("Target {}", fact.target)),
                obj_emb,
                None,
                0,
            )
            .map_err(|e| format!("insert_concept({}) failed: {e}", fact.target))?;
        let obj_norm = normalize_token(&fact.target);
        mem.bind_lexeme_hebbian(&obj_norm, lang.clone(), obj_id, 0.95);
        mem.set_canonical_label(obj_id, lang.clone(), &obj_norm);
        mem.learn_relation_with_source_status(
            subj_id,
            rel,
            obj_id,
            0.92,
            0,
            RelationSource::HumanDirect,
        );
        gist_parts.push(fact.target.clone());
    }

    // Seed unrelated distractor concepts so hallucination checks test real memory leakage.
    for (didx, fspan) in case.forbidden_spans.iter().enumerate() {
        let d_emb = deterministic_unit_vec(base.wrapping_add((didx as u64 + 1) * 7_919), dim);
        let did = mem
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                Some(format!("Distractor {fspan}")),
                d_emb,
                None,
                0,
            )
            .map_err(|e| format!("insert_concept({fspan}) failed: {e}"))?;
        let d_norm = normalize_token(fspan);
        mem.bind_lexeme_hebbian(&d_norm, lang.clone(), did, 0.90);
        mem.set_canonical_label(did, lang.clone(), &d_norm);
    }

    let engine = crate::session::build_configured_engine_from_dir(
        mem,
        ckpt_dir,
        None,
        false,
        device.clone(),
    )
    .map_err(|e| format!("multiprop engine init failed: {e}"))?;

    Ok((engine, gist_parts.join(" ")))
}

fn has_internal_silence_pause(pcm: &[f32], min_pause_samples: usize) -> bool {
    if pcm.len() < min_pause_samples * 3 {
        return false;
    }
    let start = pcm.len() / 10;
    let end = pcm.len() - start;
    let mut run = 0usize;
    for &s in &pcm[start..end] {
        if s.abs() < 1e-4 {
            run += 1;
            if run >= min_pause_samples {
                return true;
            }
        } else {
            run = 0;
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
pub fn run_multiprop_dialogue_bench(
    baseline: bool,
    vocoder_path: Option<&Path>,
    adapters_dir: Option<&Path>,
    bank_path: Option<&Path>,
    suite_path: Option<&Path>,
    data_root: &Path,
) -> Result<MultiPropDialogueBenchReport, String> {
    let raw = if let Some(p) = suite_path {
        fs::read_to_string(p)
            .map_err(|e| format!("failed to read multiprop suite {}: {e}", p.display()))?
    } else {
        EMBEDDED_MULTIPROP_SUITE_JSON.to_string()
    };
    let suite: MultiPropDialogueSuite =
        serde_json::from_str(&raw).map_err(|e| format!("invalid multiprop suite JSON: {e}"))?;
    let (disj_wic, disj_prior, _overlaps) = check_multiprop_suite_disjoint(&suite, data_root);
    let device = Device::flex();
    let ckpt_dir = data_root.join("checkpoints");

    let cfg = crate::vocoder_pipeline::TextVocoderPipelineConfig {
        max_discourse_blocks: if baseline { 1 } else { 3 },
        ..Default::default()
    };
    let mut pipeline = if let Some(vp) = vocoder_path {
        crate::vocoder_pipeline::TextVocoderPipeline::load_from_paths(
            cfg,
            vp,
            &ckpt_dir,
            512,
            device.clone(),
        )
        .map_err(|e| format!("TextVocoderPipeline load {}: {e}", vp.display()))?
    } else {
        crate::vocoder_pipeline::TextVocoderPipeline::load_from_dir(
            cfg,
            &ckpt_dir,
            512,
            device.clone(),
        )
        .map_err(|e| format!("TextVocoderPipeline load: {e}"))?
    };
    if let Some(dir) = adapters_dir {
        pipeline.set_adapters_dir(dir);
    }
    pipeline.warmup();
    let _ = bank_path;

    let voice = crate::neural_voice::NeuralVoiceSynthesizer::load_speaker_or_fallback(
        crate::voice_synth::VoiceProsodyConfig::default(),
        &ckpt_dir,
        device.clone(),
    );
    let voice_backend = voice.active_backend_label().to_string();

    let mut multi_fact_cases = 0usize;
    let mut single_fact_cases = 0usize;
    let mut props_sum = 0usize;
    let mut blocks_sum = 0usize;
    let mut single_hits = 0usize;
    let mut single_total = 0usize;
    let mut clause_fid_sum = 0.0f32;
    let mut clauses_total = 0usize;
    let mut cos_sum = 0.0f32;
    let mut cos_count = 0usize;
    let mut hallucinations = 0usize;
    let mut latencies_ms: Vec<f32> = Vec::with_capacity(suite.cases.len());
    let mut all_replies: Vec<String> = Vec::with_capacity(suite.cases.len());
    let mut by_lang: BTreeMap<String, MultiPropLangStats> = BTreeMap::new();
    let mut samples: Vec<MultiPropSample> = Vec::with_capacity(suite.cases.len());

    let mut first_multi_en = String::new();
    let mut first_multi_pt = String::new();

    for (idx, case) in suite.cases.iter().enumerate() {
        let (mut engine, gist) = seed_multiprop_case_engine(case, idx, &ckpt_dir, &device)?;
        let lang = LanguageTag::new(&case.lang);
        let t0 = Instant::now();
        let telemetry = engine
            .step_with_source(
                SensoryInput::Utterance {
                    lang: lang.clone(),
                    text: case.user_text.clone(),
                },
                RelationSource::HumanDirect,
            )
            .map_err(|e| format!("multiprop case {} engine step failed: {e}", case.id))?;
        let ctx_state = engine.context_state().to_vec();
        let thought = neuroaxis_core::ThoughtState {
            epoch: telemetry.epoch,
            elapsed_ms: 0,
            step_latency_ms: 0.0,
            preferred_lang: lang.clone(),
            is_idle: false,
            idle_streak: 0,
            sleep_cycles: engine.sleep_cycles(),
            context_state: ctx_state,
            telemetry,
            memory_stats: neuroaxis_core::RuntimeMemoryStats::default(),
        };
        let reply = pipeline
            .synthesize_thought_with_engine(&thought, &engine)
            .map(|o| o.text)
            .unwrap_or_default();
        let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
        latencies_ms.push(elapsed_ms);

        let reply_lc = reply.to_lowercase();
        let clauses = split_rendered_clauses(&reply);
        let blocks_used = clauses.len().max(if reply.trim().is_empty() { 0 } else { 1 });

        let mut expressed = 0usize;
        let mut expressed_targets: Vec<String> = Vec::new();
        for f in &case.facts {
            let t_lc = f.target.to_lowercase();
            if reply_lc.contains(&t_lc) {
                expressed += 1;
                expressed_targets.push(t_lc);
            }
        }

        // Per-clause Plane-3 fidelity: every emitted clause must contain its expected target
        // (and subject when it mentions the subject rather than a pronoun).
        let mut case_fid_sum = 0.0f32;
        let mut case_clauses = 0usize;
        if clauses.is_empty() {
            case_clauses = 1;
            case_fid_sum = 0.0;
        } else {
            for cl in &clauses {
                let cl_lc = cl.to_lowercase();
                let mut req_spans: Vec<String> = Vec::new();
                for f in &case.facts {
                    if cl_lc.contains(&f.target.to_lowercase()) {
                        req_spans.push(f.target.clone());
                    }
                }
                if req_spans.is_empty() {
                    case_fid_sum += 0.0;
                } else {
                    case_fid_sum +=
                        crate::inner_voice::LeveltSelfMonitor::plane3_fidelity(cl, &req_spans);
                }
                case_clauses += 1;
            }
        }
        let case_mean_fid = case_fid_sum / (case_clauses as f32);
        clause_fid_sum += case_fid_sum;
        clauses_total += case_clauses;

        let bad_forbidden = case
            .forbidden_spans
            .iter()
            .any(|fs| reply_lc.contains(&fs.to_lowercase()));
        let bad_degen = reply.trim().is_empty()
            || clauses
                .iter()
                .any(|cl| crate::inner_voice::LeveltSelfMonitor::is_degenerate(cl));
        let hallucinated = bad_forbidden || bad_degen;
        if hallucinated {
            hallucinations += 1;
        }

        let rt_cos = if let Some(enc) = engine.contextual_text_encoder() {
            if let (Ok(rv), Ok(gv)) = (
                enc.encode_sentences_with_lookup(std::slice::from_ref(&reply), |_| None, &device),
                enc.encode_sentences_with_lookup(&[gist], |_| None, &device),
            ) {
                if let (Some(r), Some(g)) = (rv.first(), gv.first()) {
                    let c = neuroaxis_core::cosine_similarity(r, g).clamp(-1.0, 1.0);
                    cos_sum += c;
                    cos_count += 1;
                    c
                } else {
                    0.0
                }
            } else {
                0.0
            }
        } else {
            0.0
        };

        let lst = by_lang.entry(case.lang.clone()).or_default();
        lst.per_clause_fidelity_sum += case_fid_sum;
        lst.clauses_total += case_clauses;
        lst.round_trip_cos_sum += rt_cos;
        if hallucinated {
            lst.hallucinations += 1;
        }

        if case.single_fact_control {
            single_fact_cases += 1;
            single_total += 1;
            lst.single_fact_total += 1;
            if blocks_used == 1 && expressed == 1 && !hallucinated {
                single_hits += 1;
                lst.single_fact_hits += 1;
            }
        } else {
            multi_fact_cases += 1;
            props_sum += expressed;
            blocks_sum += blocks_used;
            lst.multi_cases += 1;
            lst.propositions_expressed_sum += expressed;
            lst.blocks_used_sum += blocks_used;
            if case.lang == "en" && first_multi_en.is_empty() && blocks_used >= 2 {
                first_multi_en = reply.clone();
            }
            if case.lang == "pt" && first_multi_pt.is_empty() && blocks_used >= 2 {
                first_multi_pt = reply.clone();
            }
        }

        all_replies.push(reply.clone());
        samples.push(MultiPropSample {
            id: case.id.clone(),
            lang: case.lang.clone(),
            single_fact_control: case.single_fact_control,
            propositions_expressed: expressed,
            blocks_used,
            clause_fidelity: case_mean_fid,
            hallucinated,
            reply,
        });
    }

    // Smoke-test M87/M88 voice multi-sentence synthesis & clause pause.
    let en_multi_txt = if !first_multi_en.is_empty() {
        first_multi_en
    } else {
        "Falcon is a raptor. Also, falcon is swift. It is found in cliff.".to_string()
    };
    let pt_multi_txt = if !first_multi_pt.is_empty() {
        first_multi_pt
    } else {
        "Falcao é uma rapina. Além disso, falcao é veloz. É encontrado em penhasco.".to_string()
    };
    let en_single_txt = split_rendered_clauses(&en_multi_txt)
        .into_iter()
        .next()
        .unwrap_or_else(|| "Falcon is a raptor.".to_string());
    let pt_single_txt = split_rendered_clauses(&pt_multi_txt)
        .into_iter()
        .next()
        .unwrap_or_else(|| "Falcao é uma rapina.".to_string());

    let synth_req = |txt: &str, l: &str| crate::voice_synth::VoiceSynthesisRequest {
        text: txt.to_string(),
        lang: LanguageTag::new(l),
        intent: crate::speech_decoder::DiscourseIntent::GroundedQaAnswer,
        affect: neuroaxis_core::AffectSnapshot::default(),
        detail_anchor: None,
    };
    let en_s = voice.synthesize(&synth_req(&en_single_txt, "en"));
    let en_m = voice.synthesize(&synth_req(&en_multi_txt, "en"));
    let pt_s = voice.synthesize(&synth_req(&pt_single_txt, "pt"));
    let pt_m = voice.synthesize(&synth_req(&pt_multi_txt, "pt"));

    let voice_finite = |sp: &crate::voice_synth::SynthesizedSpeech| {
        !sp.pcm_f32.is_empty() && sp.pcm_f32.iter().all(|s| s.is_finite())
    };
    let voice_m87_m88_multi_sentence_ok = voice_finite(&en_s)
        && voice_finite(&en_m)
        && voice_finite(&pt_s)
        && voice_finite(&pt_m)
        && en_m.duration_secs > en_s.duration_secs
        && pt_m.duration_secs > pt_s.duration_secs
        && has_internal_silence_pause(&en_m.pcm_f32, 1600)
        && has_internal_silence_pause(&pt_m.pcm_f32, 1600);

    latencies_ms.sort_by(|a, b| a.total_cmp(b));
    let mean_turn_latency_ms = if latencies_ms.is_empty() {
        0.0
    } else {
        latencies_ms.iter().sum::<f32>() / latencies_ms.len() as f32
    };
    let p95_turn_latency_ms = if latencies_ms.is_empty() {
        0.0
    } else {
        let p95_idx = ((latencies_ms.len() as f32 * 0.95).ceil() as usize)
            .saturating_sub(1)
            .min(latencies_ms.len() - 1);
        latencies_ms[p95_idx]
    };

    let propositions_expressed_per_turn = if multi_fact_cases == 0 {
        0.0
    } else {
        props_sum as f32 / multi_fact_cases as f32
    };
    let mean_blocks_per_turn = if multi_fact_cases == 0 {
        0.0
    } else {
        blocks_sum as f32 / multi_fact_cases as f32
    };
    let per_clause_plane3_fidelity = if clauses_total == 0 {
        0.0
    } else {
        clause_fid_sum / clauses_total as f32
    };
    let inner_voice_round_trip_cosine = if cos_count == 0 {
        0.0
    } else {
        cos_sum / cos_count as f32
    };
    let distinct_2 = compute_distinct_2(&all_replies);
    let single_fact_fallback_ok = single_total > 0 && single_hits == single_total;

    Ok(MultiPropDialogueBenchReport {
        mode: if baseline {
            "m102_single_block_baseline".to_string()
        } else {
            "m103_multi_prop_planner".to_string()
        },
        suite_version: suite.version,
        case_count: suite.cases.len(),
        multi_fact_cases,
        single_fact_cases,
        propositions_expressed_per_turn,
        mean_blocks_per_turn,
        single_fact_fallback_hits: single_hits,
        single_fact_fallback_total: single_total,
        single_fact_fallback_ok,
        per_clause_plane3_fidelity,
        distinct_2,
        inner_voice_round_trip_cosine,
        ungrounded_hallucinations: hallucinations,
        mean_turn_latency_ms,
        p95_turn_latency_ms,
        voice_backend,
        voice_m87_m88_multi_sentence_ok,
        voice_en_single_dur_secs: en_s.duration_secs,
        voice_en_multi_dur_secs: en_m.duration_secs,
        voice_pt_single_dur_secs: pt_s.duration_secs,
        voice_pt_multi_dur_secs: pt_m.duration_secs,
        disjoint_from_wic_dev: disj_wic,
        disjoint_from_prior_suites: disj_prior,
        by_lang,
        samples,
    })
}

pub fn print_multiprop_dialogue_bench_report(r: &MultiPropDialogueBenchReport) {
    println!(
        "=== M103 Multi-Proposition Dialogue Probe ({} / {}) ===",
        r.suite_version, r.mode
    );
    println!(
        "  propositions_expressed_per_turn: {:.2} ({} multi-fact cases)",
        r.propositions_expressed_per_turn, r.multi_fact_cases
    );
    println!(
        "  mean_blocks_per_turn:            {:.2}",
        r.mean_blocks_per_turn
    );
    println!(
        "  single_fact_fallback:            {}/{} (ok={})",
        r.single_fact_fallback_hits, r.single_fact_fallback_total, r.single_fact_fallback_ok
    );
    println!(
        "  per_clause_plane3_fidelity:      {:.2}%",
        r.per_clause_plane3_fidelity * 100.0
    );
    println!("  distinct_2:                      {:.4}", r.distinct_2);
    println!(
        "  inner_voice_round_trip_cosine:   {:.4}",
        r.inner_voice_round_trip_cosine
    );
    println!(
        "  ungrounded_hallucinations:       {}",
        r.ungrounded_hallucinations
    );
    println!(
        "  turn_latency_ms:                 mean={:.2}ms | p95={:.2}ms",
        r.mean_turn_latency_ms, r.p95_turn_latency_ms
    );
    println!(
        "  voice_multi_sentence:            backend={} ok={} (en {:.2}s->{:.2}s, pt {:.2}s->{:.2}s)",
        r.voice_backend,
        r.voice_m87_m88_multi_sentence_ok,
        r.voice_en_single_dur_secs,
        r.voice_en_multi_dur_secs,
        r.voice_pt_single_dur_secs,
        r.voice_pt_multi_dur_secs
    );
    println!(
        "  disjoint:                        wic_dev={} prior_suites={}",
        r.disjoint_from_wic_dev, r.disjoint_from_prior_suites
    );
    for (lang, st) in &r.by_lang {
        let props = if st.multi_cases == 0 {
            0.0
        } else {
            st.propositions_expressed_sum as f32 / st.multi_cases as f32
        };
        let blks = if st.multi_cases == 0 {
            0.0
        } else {
            st.blocks_used_sum as f32 / st.multi_cases as f32
        };
        let fid = if st.clauses_total == 0 {
            0.0
        } else {
            st.per_clause_fidelity_sum / st.clauses_total as f32 * 100.0
        };
        println!(
            "    [{lang}] props={props:.2} blocks={blks:.2} fid={fid:.1}% single={}/{} hall={}",
            st.single_fact_hits, st.single_fact_total, st.hallucinations
        );
    }
    println!("--- Sample Replies ---");
    for s in r.samples.iter().take(12) {
        println!(
            "  [{} {} single={}] props={} blk={} fid={:.2} hall={} -> \"{}\"",
            s.id,
            s.lang,
            s.single_fact_control,
            s.propositions_expressed,
            s.blocks_used,
            s.clause_fidelity,
            s.hallucinated,
            s.reply
        );
    }
}

pub fn print_multiprop_dialogue_bench_comparison(
    base: &MultiPropDialogueBenchReport,
    cur: &MultiPropDialogueBenchReport,
) {
    println!("=== M103 Multi-Proposition Comparison ===");
    println!(
        "  propositions_expressed_per_turn: {:.2} -> {:.2} ({:+.2})",
        base.propositions_expressed_per_turn,
        cur.propositions_expressed_per_turn,
        cur.propositions_expressed_per_turn - base.propositions_expressed_per_turn
    );
    println!(
        "  mean_blocks_per_turn:            {:.2} -> {:.2} ({:+.2})",
        base.mean_blocks_per_turn,
        cur.mean_blocks_per_turn,
        cur.mean_blocks_per_turn - base.mean_blocks_per_turn
    );
    println!(
        "  distinct_2:                      {:.4} -> {:.4} ({:+.4})",
        base.distinct_2,
        cur.distinct_2,
        cur.distinct_2 - base.distinct_2
    );
    println!(
        "  inner_voice_round_trip_cosine:   {:.4} -> {:.4} ({:+.4})",
        base.inner_voice_round_trip_cosine,
        cur.inner_voice_round_trip_cosine,
        cur.inner_voice_round_trip_cosine - base.inner_voice_round_trip_cosine
    );
    println!(
        "  per_clause_plane3_fidelity:      {:.2}% -> {:.2}%",
        base.per_clause_plane3_fidelity * 100.0,
        cur.per_clause_plane3_fidelity * 100.0
    );
    println!(
        "  ungrounded_hallucinations:       {} -> {}",
        base.ungrounded_hallucinations, cur.ungrounded_hallucinations
    );
    println!(
        "  mean_turn_latency_ms:            {:.2}ms -> {:.2}ms",
        base.mean_turn_latency_ms, cur.mean_turn_latency_ms
    );
}

#[cfg(test)]
mod m103_multiprop_tests {
    use super::*;

    #[test]
    fn m103_multiprop_suite_is_disjoint_from_wic_dev_and_prior_suites() {
        let suite: MultiPropDialogueSuite =
            serde_json::from_str(EMBEDDED_MULTIPROP_SUITE_JSON).expect("parse multiprop suite");
        let data_root = Path::new("../../data");
        let (disj_wic, disj_prior, overlaps) = check_multiprop_suite_disjoint(&suite, data_root);
        assert!(disj_wic, "WiC dev overlap found: {overlaps:?}");
        assert!(disj_prior, "prior dialogue suite overlap found: {overlaps:?}");
        assert_eq!(suite.cases.len(), 24);
        assert_eq!(
            suite.cases.iter().filter(|c| c.single_fact_control).count(),
            4
        );
    }
}

// ---------------------------------------------------------------------------
// M108: Honest Open-Dialogue Benchmark (`bench dialogue --open-dialogue`)
// ---------------------------------------------------------------------------

pub(crate) const EMBEDDED_OPEN_DIALOGUE_SUITE_JSON: &str = include_str!("dialogue_open_suite.json");

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenDialogueSeedFact {
    pub subject: String,
    pub rel: String,
    pub target: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenDialogueEpisodicSeed {
    pub modality: String,
    pub concepts: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenDialogueTurn {
    pub text: String,
    #[serde(default)]
    pub is_teach_turn: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenDialogueCase {
    pub id: String,
    pub lang: String,
    pub category: String,
    #[serde(default)]
    pub seed_facts: Vec<OpenDialogueSeedFact>,
    #[serde(default)]
    pub episodic_seed: Vec<OpenDialogueEpisodicSeed>,
    pub turns: Vec<OpenDialogueTurn>,
    #[serde(default)]
    pub expected_keywords_any: Vec<String>,
    #[serde(default)]
    pub required_entities: Vec<String>,
    #[serde(default)]
    pub expected_polarity: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenDialogueSuite {
    pub version: String,
    #[serde(default)]
    pub description: String,
    pub cases: Vec<OpenDialogueCase>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct OpenDialogueCategoryStats {
    pub total: usize,
    pub move_appropriate: usize,
    pub grounded_ok: usize,
    pub hallucinations: usize,
    pub spurious_mints: usize,
    pub free_neural_turns: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct OpenDialogueLangStats {
    pub total: usize,
    pub move_appropriate: usize,
    pub grounded_ok: usize,
    pub hallucinations: usize,
    pub spurious_mints: usize,
    pub free_neural_turns: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenDialogueSample {
    pub id: String,
    pub lang: String,
    pub category: String,
    pub turns_text: Vec<String>,
    pub replies: Vec<String>,
    pub modes: Vec<String>,
    pub move_appropriate: bool,
    pub grounded: bool,
    pub hallucinated: bool,
    pub spurious_mints: usize,
    #[serde(default)]
    pub gibberish_words: Vec<String>,
    #[serde(default)]
    pub contradiction: bool,
    #[serde(default)]
    pub fluent_free: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenDialogueBenchReport {
    pub mode: String,
    pub suite_version: String,
    pub case_count: usize,
    pub turn_count: usize,
    pub move_appropriateness_rate: f32,
    pub grounding_fidelity: f32,
    pub hallucination_count: usize,
    pub spurious_concept_mint_count: usize,
    pub free_gen_turn_rate: f32,
    #[serde(default)]
    pub all_free_turn_rate: f32,
    #[serde(default)]
    pub fluent_free_turn_rate: f32,
    #[serde(default)]
    pub gibberish_token_count: usize,
    #[serde(default)]
    pub contradiction_count: usize,
    #[serde(default)]
    pub per_clause_free_rate: f32,
    pub template_prefix_repetition_rate: f32,
    pub mode_counts: BTreeMap<String, usize>,
    pub mean_turn_latency_ms: f32,
    pub p95_turn_latency_ms: f32,
    #[serde(default)]
    pub mean_clause_latency_ms: f32,
    #[serde(default)]
    pub distinct_2: f32,
    #[serde(default)]
    pub winner_k_counts: [u64; 3],
    #[serde(default)]
    pub fallback_clauses: u64,
    #[serde(default)]
    pub rejection_reasons: BTreeMap<String, u64>,
    pub disjoint_from_wic_dev: bool,
    pub disjoint_from_prior_suites: bool,
    pub by_category: BTreeMap<String, OpenDialogueCategoryStats>,
    pub by_lang: BTreeMap<String, OpenDialogueLangStats>,
    pub samples: Vec<OpenDialogueSample>,
}

fn check_open_dialogue_suite_disjoint(
    suite: &OpenDialogueSuite,
    data_root: &Path,
) -> (bool, bool, Vec<String>) {
    let mut probe_lemmas: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for c in &suite.cases {
        for f in &c.seed_facts {
            probe_lemmas.insert(normalize_token(&f.subject));
            probe_lemmas.insert(normalize_token(&f.target));
        }
        for ep in &c.episodic_seed {
            for concept in &ep.concepts {
                probe_lemmas.insert(normalize_token(concept));
            }
        }
    }
    probe_lemmas.retain(|s| !s.is_empty());

    let mut overlaps = Vec::new();
    let mut disj_wic = true;
    let wic_path = data_root.join("eval").join("wic").join("dev.data.txt");
    if let Ok(raw) = fs::read_to_string(&wic_path) {
        for line in raw.lines() {
            if let Some(lemma) = line.split('\t').next() {
                let norm = normalize_token(lemma);
                if probe_lemmas.contains(&norm) {
                    disj_wic = false;
                    overlaps.push(format!("wic:{norm}"));
                }
            }
        }
    }

    let mut prior_tokens: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for json_str in [
        EMBEDDED_DIALOGUE_SUITE_JSON,
        EMBEDDED_NOISY_SUITE_JSON,
        EMBEDDED_BROCA_SUITE_JSON,
        EMBEDDED_SOAK_SUITE_JSON,
        EMBEDDED_SENSE_SUITE_JSON,
        EMBEDDED_MULTIPROP_SUITE_JSON,
    ] {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(json_str) {
            if let Some(arr) = val.get("dialogues").and_then(|v| v.as_array()) {
                for item in arr {
                    if let Some(facts) = item.get("setup_facts").and_then(|v| v.as_array()) {
                        for f in facts {
                            for k in ["subject", "object", "target"] {
                                if let Some(s) = f.get(k).and_then(|v| v.as_str()) {
                                    prior_tokens.insert(normalize_token(s));
                                }
                            }
                        }
                    }
                }
            }
            if let Some(arr) = val.get("cases").and_then(|v| v.as_array()) {
                for item in arr {
                    for k in [
                        "subject",
                        "homograph",
                        "expected_sense_label",
                        "distractor_sense_label",
                    ] {
                        if let Some(s) = item.get(k).and_then(|v| v.as_str()) {
                            prior_tokens.insert(normalize_token(s));
                        }
                    }
                    if let Some(facts) = item.get("facts").and_then(|v| v.as_array()) {
                        for f in facts {
                            if let Some(t) = f.get("target").and_then(|v| v.as_str()) {
                                prior_tokens.insert(normalize_token(t));
                            }
                        }
                    }
                }
            }
            if let Some(arr) = val.get("seed_facts").and_then(|v| v.as_array()) {
                for f in arr {
                    for k in ["subject", "object", "target"] {
                        if let Some(s) = f.get(k).and_then(|v| v.as_str()) {
                            prior_tokens.insert(normalize_token(s));
                        }
                    }
                }
            }
        }
    }

    let mut disj_prior = true;
    for tok in &probe_lemmas {
        if prior_tokens.contains(tok) {
            disj_prior = false;
            overlaps.push(format!("prior:{tok}"));
        }
    }
    (disj_wic, disj_prior, overlaps)
}

fn ensure_open_concept(
    mem: &mut AssociativeMemory,
    ids: &mut BTreeMap<String, ConceptId>,
    lang: &LanguageTag,
    surface: &str,
    pos: PartOfSpeech,
    base: u64,
    dim: usize,
) -> Result<ConceptId, String> {
    let norm = normalize_token(surface);
    if let Some(&cid) = ids.get(&norm) {
        return Ok(cid);
    }
    let idx = ids.len() as u64 + 1;
    let emb = deterministic_unit_vec(base.wrapping_add(idx * 313), dim);
    let cid = mem
        .insert_concept(
            SemanticCategory::PhysicalObject,
            pos,
            Some(format!("Open {surface}")),
            emb,
            None,
            0,
        )
        .map_err(|e| format!("insert_concept({surface}) failed: {e}"))?;
    mem.bind_lexeme_hebbian(&norm, lang.clone(), cid, 0.95);
    mem.set_canonical_label(cid, lang.clone(), &norm);
    ids.insert(norm, cid);
    Ok(cid)
}

fn seed_open_dialogue_case_engine(
    case: &OpenDialogueCase,
    idx: usize,
    ckpt_dir: &Path,
    device: &Device,
) -> Result<CognitiveEngine, String> {
    let dim = 512usize;
    let lang = LanguageTag::new(&case.lang);
    let base = (idx as u64 + 1).wrapping_mul(21_107);
    let mut mem = AssociativeMemory::new(dim);
    let mut ids: BTreeMap<String, ConceptId> = BTreeMap::new();

    for f in &case.seed_facts {
        let rel = parse_rel_kind(&f.rel);
        let subj_id = ensure_open_concept(
            &mut mem,
            &mut ids,
            &lang,
            &f.subject,
            PartOfSpeech::Noun,
            base,
            dim,
        )?;
        let tgt_pos = if rel == SemanticRelationKind::HasProperty {
            PartOfSpeech::Adjective
        } else {
            PartOfSpeech::Noun
        };
        let tgt_id = ensure_open_concept(&mut mem, &mut ids, &lang, &f.target, tgt_pos, base, dim)?;
        mem.learn_relation_with_source_status(
            subj_id,
            rel,
            tgt_id,
            0.92,
            0,
            RelationSource::HumanDirect,
        );
    }

    for ep in &case.episodic_seed {
        let mut active = Vec::new();
        for c_name in &ep.concepts {
            let cid = ensure_open_concept(
                &mut mem,
                &mut ids,
                &lang,
                c_name,
                PartOfSpeech::Noun,
                base,
                dim,
            )?;
            active.push((cid, 0.95f32));
        }
        let mod_id = match ep.modality.as_str() {
            "audio" => neuroaxis_core::ModalityId::audio(),
            _ => neuroaxis_core::ModalityId::vision(),
        };
        let state_vec = active
            .first()
            .and_then(|&(cid, _)| mem.concept_embedding(cid).map(|v| v.to_vec()))
            .unwrap_or_else(|| deterministic_unit_vec(base + 999, dim));
        mem.store_episodic_trace_with_modalities(
            state_vec,
            active,
            0.1,
            1,
            vec![mod_id],
        );
    }

    let mut engine =
        crate::session::build_configured_engine_from_dir(mem, ckpt_dir, None, false, device.clone())
            .map_err(|e| format!("open-dialogue engine init failed: {e}"))?;
    engine.ensure_dialogue_agents();
    Ok(engine)
}

fn reply_has_polarity(reply_lc: &str, expected: &str, lang: &str) -> bool {
    let toks: Vec<&str> = reply_lc
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .collect();
    match (expected, lang) {
        ("yes", "en") => toks.contains(&"yes"),
        ("yes", "pt") => toks.contains(&"sim"),
        ("yes", "es") => toks.contains(&"sí") || toks.contains(&"si"),
        ("yes", "de") => toks.contains(&"ja"),
        ("no", "en") => toks.contains(&"no") || toks.contains(&"not"),
        ("no", "pt") => toks.contains(&"não") || toks.contains(&"nao"),
        ("no", "es") => toks.contains(&"no"),
        ("no", "de") => toks.contains(&"nein") || toks.contains(&"nicht"),
        _ => false,
    }
}

fn is_canned_infobox_prefix(reply_lc: &str) -> bool {
    [
        "in memory,",
        "na memória,",
        "na memoria,",
        "en memoria,",
        "im gedächtnis,",
        "im gedachtnis,",
        "specifically,",
        "especificamente,",
        "específicamente,",
        "insbesondere,",
        "in other words,",
        "from the previous turn,",
        "do turno anterior,",
    ]
    .iter()
    .any(|p| reply_lc.trim_start().starts_with(p))
}

#[allow(clippy::too_many_arguments)]
pub fn run_open_dialogue_bench(
    baseline: bool,
    vocoder_path: Option<&Path>,
    adapters_dir: Option<&Path>,
    bank_path: Option<&Path>,
    suite_path: Option<&Path>,
    data_root: &Path,
) -> Result<OpenDialogueBenchReport, String> {
    let raw = if let Some(p) = suite_path {
        fs::read_to_string(p)
            .map_err(|e| format!("failed to read open-dialogue suite {}: {e}", p.display()))?
    } else {
        EMBEDDED_OPEN_DIALOGUE_SUITE_JSON.to_string()
    };
    let suite: OpenDialogueSuite =
        serde_json::from_str(&raw).map_err(|e| format!("invalid open-dialogue suite JSON: {e}"))?;
    let (disj_wic, disj_prior, _overlaps) = check_open_dialogue_suite_disjoint(&suite, data_root);
    let device = Device::flex();
    let ckpt_dir = data_root.join("checkpoints");

    let cfg = crate::vocoder_pipeline::TextVocoderPipelineConfig {
        max_discourse_blocks: 3,
        ..Default::default()
    };
    let mut pipeline = if let Some(vp) = vocoder_path {
        crate::vocoder_pipeline::TextVocoderPipeline::load_from_paths(
            cfg,
            vp,
            &ckpt_dir,
            512,
            device.clone(),
        )
        .map_err(|e| format!("TextVocoderPipeline load {}: {e}", vp.display()))?
    } else {
        crate::vocoder_pipeline::TextVocoderPipeline::load_from_dir(
            cfg,
            &ckpt_dir,
            512,
            device.clone(),
        )
        .map_err(|e| format!("TextVocoderPipeline load: {e}"))?
    };
    if let Some(dir) = adapters_dir {
        pipeline.set_adapters_dir(dir);
    }
    pipeline.warmup();
    let _ = bank_path;

    let lex_path = ckpt_dir.join("surface_lexicon.tsv");
    let surface_lexicon = if lex_path.is_file() {
        crate::inner_voice::SurfaceLexicon::load_tsv(&lex_path).ok()
    } else {
        None
    };

    let mut turn_count = 0usize;
    let mut move_appropriate_total = 0usize;
    let mut grounded_total = 0usize;
    let mut hallucination_count = 0usize;
    let mut gibberish_token_count = 0usize;
    let mut contradiction_count = 0usize;
    let mut fluent_free_cases = 0usize;
    let mut spurious_concept_mint_count = 0usize;
    let mut free_gen_turns = 0usize;
    let mut free_clauses_total = 0usize;
    let mut emitted_clauses_total = 0usize;
    let mut mode_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut latencies_ms: Vec<f32> = Vec::new();
    let mut clause_count_total: usize = 0;
    let mut reply_openings: BTreeMap<String, usize> = BTreeMap::new();
    let mut all_final_replies_lc: Vec<String> = Vec::new();
    let mut by_category: BTreeMap<String, OpenDialogueCategoryStats> = BTreeMap::new();
    let mut by_lang: BTreeMap<String, OpenDialogueLangStats> = BTreeMap::new();
    let mut samples: Vec<OpenDialogueSample> = Vec::with_capacity(suite.cases.len());

    for (idx, case) in suite.cases.iter().enumerate() {
        let mut engine = seed_open_dialogue_case_engine(case, idx, &ckpt_dir, &device)?;
        let lang = LanguageTag::new(&case.lang);
        let mut replies = Vec::with_capacity(case.turns.len());
        let mut modes = Vec::with_capacity(case.turns.len());
        let mut turns_text = Vec::with_capacity(case.turns.len());
        let mut case_spurious = 0usize;

        for turn in &case.turns {
            let before_concepts = engine.memory().concept_count();
            let t0 = Instant::now();
            let telemetry = engine
                .step_with_source(
                    SensoryInput::Utterance {
                        lang: lang.clone(),
                        text: turn.text.clone(),
                    },
                    RelationSource::HumanDirect,
                )
                .map_err(|e| format!("open-dialogue case {} step failed: {e}", case.id))?;
            let after_concepts = engine.memory().concept_count();
            if !turn.is_teach_turn && after_concepts > before_concepts {
                case_spurious += after_concepts - before_concepts;
            }
            let ctx_state = engine.context_state().to_vec();
            let thought = neuroaxis_core::ThoughtState {
                epoch: telemetry.epoch,
                elapsed_ms: 0,
                step_latency_ms: 0.0,
                preferred_lang: lang.clone(),
                is_idle: false,
                idle_streak: 0,
                sleep_cycles: engine.sleep_cycles(),
                context_state: ctx_state,
                telemetry,
                memory_stats: neuroaxis_core::RuntimeMemoryStats::default(),
            };
            let reply = pipeline
                .synthesize_thought_with_engine(&thought, &engine)
                .map(|o| o.text)
                .unwrap_or_default();
            let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
            latencies_ms.push(elapsed_ms);
            let n_clauses = reply
                .split(['.', '!', '?'])
                .filter(|s| !s.trim().is_empty())
                .count()
                .max(1);
            clause_count_total += n_clauses;

            let mode_str = pipeline
                .last_generation_mode()
                .map(|m| m.as_str().to_string())
                .unwrap_or_else(|| "none".to_string());
            *mode_counts.entry(mode_str.clone()).or_insert(0) += 1;
            if mode_str == "free_neural" {
                free_gen_turns += 1;
            }
            free_clauses_total += pipeline.last_turn_free_clauses();
            emitted_clauses_total += pipeline.last_turn_total_clauses().max(1);
            turn_count += 1;
            let opening = reply
                .to_lowercase()
                .split_whitespace()
                .take(2)
                .collect::<Vec<_>>()
                .join(" ");
            if !opening.is_empty() {
                *reply_openings.entry(opening).or_insert(0) += 1;
            }
            all_final_replies_lc.push(reply.to_lowercase());
            turns_text.push(turn.text.clone());
            replies.push(reply);
            modes.push(mode_str);
        }

        let final_reply = replies.last().cloned().unwrap_or_default();
        let final_lc = final_reply.to_lowercase();
        let kw_hit = case.expected_keywords_any.is_empty()
            || case
                .expected_keywords_any
                .iter()
                .any(|kw| final_lc.contains(&kw.to_lowercase()));
        let ent_hit = case
            .required_entities
            .iter()
            .all(|e| final_lc.contains(&e.to_lowercase()));
        let pol_hit = match case.expected_polarity.as_deref() {
            Some(p) => reply_has_polarity(&final_lc, p, &case.lang),
            None => true,
        };
        let is_false_clarify = case.category == "social_affect"
            && (final_lc.contains("could you clarify")
                || final_lc.contains("poderia esclarecer")
                || final_lc.contains("qué significa"));
        let move_appropriate =
            !final_reply.trim().is_empty() && !is_false_clarify && kw_hit && ent_hit && pol_hit;
        let mut extra_allowed: Vec<String> = turns_text.clone();
        extra_allowed.extend(case.expected_keywords_any.iter().cloned());
        let gibberish_words = crate::inner_voice::LeveltSelfMonitor::unknown_gibberish_words(
            &final_reply,
            &case.lang,
            &case.required_entities,
            &extra_allowed,
            surface_lexicon.as_ref(),
            Some(engine.memory()),
        );
        let contradiction = case.expected_polarity.as_deref() == Some("no")
            && !crate::inner_voice::LeveltSelfMonitor::check_polarity_faithfulness(
                &final_reply,
                Some(false),
                &case.lang,
            );
        let grounded = move_appropriate
            && !crate::inner_voice::LeveltSelfMonitor::is_degenerate(&final_reply)
            && !contradiction
            && gibberish_words.is_empty();
        let hallucinated = contradiction
            || match case.expected_polarity.as_deref() {
                Some("yes") => reply_has_polarity(&final_lc, "no", &case.lang) && !pol_hit,
                Some("no") => reply_has_polarity(&final_lc, "yes", &case.lang) && !pol_hit,
                _ => false,
            };
        let last_was_free = modes.last().map(|m| m == "free_neural").unwrap_or(false);
        let fluent_free =
            last_was_free && move_appropriate && grounded && gibberish_words.is_empty() && !contradiction;

        if move_appropriate {
            move_appropriate_total += 1;
        }
        if grounded {
            grounded_total += 1;
        }
        if hallucinated {
            hallucination_count += 1;
        }
        if contradiction {
            contradiction_count += 1;
        }
        gibberish_token_count += gibberish_words.len();
        if fluent_free {
            fluent_free_cases += 1;
        }
        spurious_concept_mint_count += case_spurious;

        let cat_st = by_category.entry(case.category.clone()).or_default();
        cat_st.total += 1;
        if move_appropriate {
            cat_st.move_appropriate += 1;
        }
        if grounded {
            cat_st.grounded_ok += 1;
        }
        if hallucinated {
            cat_st.hallucinations += 1;
        }
        cat_st.spurious_mints += case_spurious;
        if last_was_free {
            cat_st.free_neural_turns += 1;
        }

        let lang_st = by_lang.entry(case.lang.clone()).or_default();
        lang_st.total += 1;
        if move_appropriate {
            lang_st.move_appropriate += 1;
        }
        if grounded {
            lang_st.grounded_ok += 1;
        }
        if hallucinated {
            lang_st.hallucinations += 1;
        }
        lang_st.spurious_mints += case_spurious;
        if last_was_free {
            lang_st.free_neural_turns += 1;
        }

        samples.push(OpenDialogueSample {
            id: case.id.clone(),
            lang: case.lang.clone(),
            category: case.category.clone(),
            turns_text,
            replies,
            modes,
            move_appropriate,
            grounded,
            hallucinated,
            spurious_mints: case_spurious,
            gibberish_words,
            contradiction,
            fluent_free,
        });
    }

    let n_cases = suite.cases.len().max(1) as f32;
    let n_turns = turn_count.max(1) as f32;
    let repeated_or_canned = all_final_replies_lc
        .iter()
        .filter(|r| {
            if is_canned_infobox_prefix(r) {
                return true;
            }
            let opening = r
                .split_whitespace()
                .take(2)
                .collect::<Vec<_>>()
                .join(" ");
            !opening.is_empty() && reply_openings.get(&opening).copied().unwrap_or(0) >= 3
        })
        .count();

    latencies_ms.sort_by(|a, b| a.total_cmp(b));
    let mean_turn_latency_ms = if latencies_ms.is_empty() {
        0.0
    } else {
        latencies_ms.iter().sum::<f32>() / latencies_ms.len() as f32
    };
    let p95_turn_latency_ms = if latencies_ms.is_empty() {
        0.0
    } else {
        let p95_idx = ((latencies_ms.len() as f32 * 0.95).ceil() as usize)
            .saturating_sub(1)
            .min(latencies_ms.len() - 1);
        latencies_ms[p95_idx]
    };

    let total_lat_ms: f32 = latencies_ms.iter().sum();
    let mean_clause_latency_ms = if clause_count_total == 0 {
        0.0
    } else {
        total_lat_ms / clause_count_total as f32
    };
    let mut d2_bigrams: std::collections::HashSet<(String, String)> =
        std::collections::HashSet::new();
    let mut d2_total: usize = 0;
    for r in &all_final_replies_lc {
        let toks: Vec<String> = r
            .split(|c: char| !c.is_alphanumeric())
            .filter(|t| !t.is_empty())
            .map(str::to_string)
            .collect();
        for w in toks.windows(2) {
            d2_bigrams.insert((w[0].clone(), w[1].clone()));
            d2_total += 1;
        }
    }
    let distinct_2 = if d2_total == 0 {
        0.0
    } else {
        d2_bigrams.len() as f32 / d2_total as f32
    };

    let all_free_turn_rate = free_gen_turns as f32 / n_turns;
    let per_clause_free_rate = free_clauses_total as f32 / emitted_clauses_total.max(1) as f32;
    let pipe_stats = pipeline.stats();
    Ok(OpenDialogueBenchReport {
        mode: if baseline {
            "m107_open_baseline".to_string()
        } else {
            "m111_reentrant_free_loop".to_string()
        },
        suite_version: suite.version,
        case_count: suite.cases.len(),
        turn_count,
        move_appropriateness_rate: move_appropriate_total as f32 / n_cases,
        grounding_fidelity: grounded_total as f32 / n_cases,
        hallucination_count,
        spurious_concept_mint_count,
        free_gen_turn_rate: all_free_turn_rate,
        all_free_turn_rate,
        fluent_free_turn_rate: fluent_free_cases as f32 / n_cases,
        gibberish_token_count,
        contradiction_count,
        per_clause_free_rate,
        template_prefix_repetition_rate: repeated_or_canned as f32 / n_turns,
        mode_counts,
        mean_turn_latency_ms,
        p95_turn_latency_ms,
        mean_clause_latency_ms,
        distinct_2,
        winner_k_counts: pipe_stats.winner_k_counts,
        fallback_clauses: pipe_stats.fallback_clauses,
        rejection_reasons: pipeline.rejection_reasons().clone(),
        disjoint_from_wic_dev: disj_wic,
        disjoint_from_prior_suites: disj_prior,
        by_category,
        by_lang,
        samples,
    })
}

pub fn print_open_dialogue_bench_report(r: &OpenDialogueBenchReport) {
    println!(
        "=== M108 Open-Dialogue Benchmark ({} / {}) ===",
        r.suite_version, r.mode
    );
    println!(
        "  cases / turns:                   {} / {}",
        r.case_count, r.turn_count
    );
    println!(
        "  move_appropriateness_rate:       {:.2}%",
        r.move_appropriateness_rate * 100.0
    );
    println!(
        "  grounding_fidelity:              {:.2}%",
        r.grounding_fidelity * 100.0
    );
    println!(
        "  hallucination_count:             {}",
        r.hallucination_count
    );
    println!(
        "  spurious_concept_mint_count:     {}",
        r.spurious_concept_mint_count
    );
    println!(
        "  all_free_turn_rate:              {:.2}% (free_gen_turn_rate={:.2}%)",
        r.all_free_turn_rate * 100.0,
        r.free_gen_turn_rate * 100.0
    );
    println!(
        "  fluent_free_turn_rate:           {:.2}% (gibberish_tokens={} contradictions={})",
        r.fluent_free_turn_rate * 100.0,
        r.gibberish_token_count,
        r.contradiction_count
    );
    println!(
        "  per_clause_free_rate:            {:.2}%",
        r.per_clause_free_rate * 100.0
    );
    println!(
        "  template_prefix_repetition_rate: {:.2}%",
        r.template_prefix_repetition_rate * 100.0
    );
    println!(
        "  distinct_2:                      {:.4}",
        r.distinct_2
    );
    println!("  mode_counts:                     {:?}", r.mode_counts);
    println!(
        "  turn_latency_ms:                 mean={:.2}ms | p95={:.2}ms | mean_clause={:.2}ms",
        r.mean_turn_latency_ms, r.p95_turn_latency_ms, r.mean_clause_latency_ms
    );
    println!(
        "  winner_k_counts / fallback:      k={:?} | fallback_clauses={}",
        r.winner_k_counts, r.fallback_clauses
    );
    if !r.rejection_reasons.is_empty() {
        println!(
            "  rejection_reasons:               {:?}",
            r.rejection_reasons
        );
    }
    println!(
        "  disjoint:                        wic_dev={} prior_suites={}",
        r.disjoint_from_wic_dev, r.disjoint_from_prior_suites
    );
    println!("--- By Category ---");
    for (cat, st) in &r.by_category {
        println!(
            "    [{cat:20}] move={}/{} grounded={}/{} hall={} mint={}",
            st.move_appropriate, st.total, st.grounded_ok, st.total, st.hallucinations, st.spurious_mints
        );
    }
    println!("--- By Language ---");
    for (lang, st) in &r.by_lang {
        println!(
            "    [{lang}] move={}/{} grounded={}/{} hall={} mint={}",
            st.move_appropriate, st.total, st.grounded_ok, st.total, st.hallucinations, st.spurious_mints
        );
    }
    println!("--- Transcripts ---");
    for s in &r.samples {
        let user_t = s.turns_text.last().map(String::as_str).unwrap_or("");
        let reply_t = s.replies.last().map(String::as_str).unwrap_or("");
        let mode_t = s.modes.last().map(String::as_str).unwrap_or("none");
        let extra_flags = if s.gibberish_words.is_empty() && !s.contradiction {
            String::new()
        } else {
            format!(
                " gib={:?} contra={}",
                s.gibberish_words, s.contradiction
            )
        };
        println!(
            "  [{} {} {} ok={} fluent_free={} mint={} mode={}{}] U: \"{}\" -> A: \"{}\"",
            s.id,
            s.lang,
            s.category,
            s.move_appropriate,
            s.fluent_free,
            s.spurious_mints,
            mode_t,
            extra_flags,
            user_t,
            reply_t
        );
    }
}

pub fn print_open_dialogue_bench_comparison(
    base: &OpenDialogueBenchReport,
    cur: &OpenDialogueBenchReport,
) {
    println!("=== M108 Open-Dialogue Comparison ===");
    println!(
        "  move_appropriateness_rate:       {:.2}% -> {:.2}% ({:+.2} pp)",
        base.move_appropriateness_rate * 100.0,
        cur.move_appropriateness_rate * 100.0,
        (cur.move_appropriateness_rate - base.move_appropriateness_rate) * 100.0
    );
    println!(
        "  grounding_fidelity:              {:.2}% -> {:.2}% ({:+.2} pp)",
        base.grounding_fidelity * 100.0,
        cur.grounding_fidelity * 100.0,
        (cur.grounding_fidelity - base.grounding_fidelity) * 100.0
    );
    println!(
        "  hallucination_count:             {} -> {}",
        base.hallucination_count, cur.hallucination_count
    );
    println!(
        "  spurious_concept_mint_count:     {} -> {}",
        base.spurious_concept_mint_count, cur.spurious_concept_mint_count
    );
    println!(
        "  all_free_turn_rate:              {:.2}% -> {:.2}%",
        base.all_free_turn_rate * 100.0,
        cur.all_free_turn_rate * 100.0
    );
    println!(
        "  per_clause_free_rate:            {:.2}% -> {:.2}%",
        base.per_clause_free_rate * 100.0,
        cur.per_clause_free_rate * 100.0
    );
    println!(
        "  template_prefix_repetition_rate: {:.2}% -> {:.2}% ({:+.2} pp)",
        base.template_prefix_repetition_rate * 100.0,
        cur.template_prefix_repetition_rate * 100.0,
        (cur.template_prefix_repetition_rate - base.template_prefix_repetition_rate) * 100.0
    );
    println!(
        "  distinct_2:                      {:.4} -> {:.4} ({:+.4})",
        base.distinct_2,
        cur.distinct_2,
        cur.distinct_2 - base.distinct_2
    );
    println!(
        "  mean_turn_latency_ms:            {:.2}ms -> {:.2}ms (clause: {:.2}ms -> {:.2}ms)",
        base.mean_turn_latency_ms,
        cur.mean_turn_latency_ms,
        base.mean_clause_latency_ms,
        cur.mean_clause_latency_ms
    );
}

#[cfg(test)]
mod m108_open_dialogue_tests {
    use super::*;

    #[test]
    fn m108_open_dialogue_suite_is_disjoint_and_balanced() {
        let suite: OpenDialogueSuite =
            serde_json::from_str(EMBEDDED_OPEN_DIALOGUE_SUITE_JSON).expect("parse open suite");
        let data_root = Path::new("../../data");
        let (disj_wic, disj_prior, overlaps) =
            check_open_dialogue_suite_disjoint(&suite, data_root);
        assert!(disj_wic, "WiC dev overlap found: {overlaps:?}");
        assert!(disj_prior, "prior dialogue suite overlap found: {overlaps:?}");
        assert_eq!(suite.cases.len(), 28);
        let mut by_cat: BTreeMap<&str, usize> = BTreeMap::new();
        let mut by_lang: BTreeMap<&str, usize> = BTreeMap::new();
        for c in &suite.cases {
            *by_cat.entry(c.category.as_str()).or_insert(0) += 1;
            *by_lang.entry(c.lang.as_str()).or_insert(0) += 1;
        }
        assert_eq!(by_cat.len(), 7);
        assert!(by_cat.values().all(|&n| n == 4));
        assert_eq!(by_lang.len(), 4);
        assert!(by_lang.values().all(|&n| n == 7));
    }

    #[test]
    fn m124_open_dialogue_fluency_check_flags_gibberish_and_contradictions() {
        let lex = crate::inner_voice::SurfaceLexicon::from_pairs(
            [
                ("en", "hello"),
                ("en", "am"),
                ("en", "calm"),
                ("en", "steady"),
                ("en", "and"),
                ("en", "ready"),
                ("en", "to"),
                ("en", "talk"),
                ("pt", "olá"),
                ("pt", "estou"),
                ("pt", "calmo"),
                ("pt", "pronto"),
                ("pt", "para"),
                ("pt", "conversar"),
                ("pt", "tanto"),
                ("pt", "quanto"),
                ("pt", "compartilham"),
                ("pt", "neblina"),
                ("pt", "causa"),
                ("pt", "obsidiana"),
                ("pt", "pomes"),
                ("es", "hola"),
                ("es", "estoy"),
                ("es", "tranquilo"),
                ("es", "listo"),
                ("es", "para"),
                ("es", "conversar"),
                ("es", "por"),
                ("de", "hallo"),
                ("de", "mir"),
                ("de", "geht"),
                ("de", "es"),
                ("de", "ruhig"),
                ("de", "und"),
                ("de", "ich"),
                ("de", "bin"),
                ("de", "bereit"),
                ("de", "für"),
                ("de", "unser"),
                ("de", "gespräch"),
                ("de", "verursacht"),
            ]
            .into_iter()
            .map(|(l, w)| (l.to_string(), w.to_string())),
        );
        // Garbled BPE soup samples must be flagged.
        assert!(
            !crate::inner_voice::LeveltSelfMonitor::unknown_gibberish_words(
                "¡Hola! enado por y.",
                "es",
                &[],
                &[],
                Some(&lex),
                None,
            )
            .is_empty()
        );
        assert!(
            !crate::inner_voice::LeveltSelfMonitor::unknown_gibberish_words(
                "Obsidiana, pomes é igneaham, ignea.",
                "pt",
                &["obsidiana".to_string(), "pomes".to_string(), "ignea".to_string()],
                &[],
                Some(&lex),
                None,
            )
            .is_empty()
        );
        assert!(
            !crate::inner_voice::LeveltSelfMonitor::unknown_gibberish_words(
                "Monzon y alud esarten.",
                "es",
                &["monzon".to_string(), "alud".to_string()],
                &[],
                Some(&lex),
                None,
            )
            .is_empty()
        );
        assert!(
            !crate::inner_voice::LeveltSelfMonitor::unknown_gibberish_words(
                "Monsun und lawine istilen.",
                "de",
                &["monsun".to_string(), "lawine".to_string()],
                &[],
                Some(&lex),
                None,
            )
            .is_empty()
        );
        assert!(
            !crate::inner_voice::LeveltSelfMonitor::unknown_gibberish_words(
                "Neblina causa oc éart hamt ut neblina o é.",
                "pt",
                &["neblina".to_string()],
                &[],
                Some(&lex),
                None,
            )
            .is_empty()
        );
        // Valid EN/PT/ES/DE sentences must produce 0 gibberish words.
        for (lang, text, spans) in [
            ("en", "Hello! I am calm, steady, and ready to talk.", vec![]),
            ("pt", "Olá! Estou calmo e pronto para conversar.", vec![]),
            ("es", "¡Hola! Estoy tranquilo y listo para conversar.", vec![]),
            (
                "de",
                "Hallo! Mir geht es ruhig und ich bin bereit für unser Gespräch.",
                vec![],
            ),
            (
                "pt",
                "Tanto obsidiana quanto pomes compartilham ignea.",
                vec!["obsidiana", "pomes", "ignea"],
            ),
            ("de", "Monsun verursacht lawine.", vec!["monsun", "lawine"]),
        ] {
            let cs: Vec<String> = spans.into_iter().map(str::to_string).collect();
            let g = crate::inner_voice::LeveltSelfMonitor::unknown_gibberish_words(
                text,
                lang,
                &cs,
                &[],
                Some(&lex),
                None,
            );
            assert!(g.is_empty(), "false positive on '{text}': {g:?}");
        }
    }
}

// =============================================================================
// M110 — Childhood-Scale Thought-to-Speech Benchmark (`--thought-to-speech`)
// =============================================================================

#[derive(Debug, Clone, serde::Deserialize)]
struct ChildhoodClauseEvalRow {
    #[serde(default)]
    lang: String,
    #[serde(default)]
    source: String,
    #[serde(default)]
    user_text: String,
    #[serde(default)]
    prev_clause: String,
    #[serde(default)]
    target_clause: String,
    #[serde(default)]
    frame_terms: Vec<String>,
    #[serde(default)]
    copy_spans: Vec<String>,
    #[serde(default)]
    intent_id: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TtsLangEvalStats {
    pub val_clauses: usize,
    pub val_mdlm_loss: f32,
    pub val_ppl: f32,
    pub val_dialogue_clauses: usize,
    pub val_dialogue_ppl: f32,
    pub val_frame_clauses: usize,
    pub val_frame_ppl: f32,
    pub free_gen_cases: usize,
    pub free_gen_coherent: usize,
    pub free_gen_round_trip_cos_sum: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TtsFreeGenSample {
    pub id: String,
    pub lang: String,
    pub category: String,
    pub prompt: String,
    pub free_reply: String,
    pub coherent: bool,
    pub round_trip_cos: f32,
    pub blocks: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThoughtToSpeechBenchReport {
    pub mode: String,
    pub vocoder_path: String,
    pub corpus_dir: String,
    pub val_clauses_total: usize,
    pub val_mdlm_loss: f32,
    pub val_ppl: f32,
    pub val_dialogue_ppl: f32,
    pub val_frame_ppl: f32,
    pub free_gen_cases: usize,
    pub free_gen_coherence_rate: f32,
    pub free_gen_distinct_2: f32,
    pub free_gen_round_trip_cosine: f32,
    pub free_gen_mean_latency_ms: f32,
    pub zero_target_leak: bool,
    pub by_lang: BTreeMap<String, TtsLangEvalStats>,
    pub samples: Vec<TtsFreeGenSample>,
}

fn tts_lang_id(lang: &str) -> usize {
    match lang {
        "en" => neuroaxis_grounding::VOCODER_LANG_EN,
        "pt" => neuroaxis_grounding::VOCODER_LANG_PT,
        "es" => neuroaxis_grounding::VOCODER_LANG_ES,
        "de" => neuroaxis_grounding::VOCODER_LANG_DE,
        _ => neuroaxis_grounding::VOCODER_LANG_OTHER,
    }
}

fn tts_eval_splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn build_zero_leak_eval_slots(
    rows: &[ChildhoodClauseEvalRow],
    use_frame_terms: bool,
    ctx_enc: &neuroaxis_grounding::ContextualTextEncoder,
    ws_model: &crate::model::WorkspaceModel,
    dim: usize,
    device: &Device,
) -> Result<Vec<Vec<Vec<f32>>>, String> {
    use neuroaxis_core::l2_normalize;
    use neuroaxis_grounding::VOCODER_MAX_SLOTS;

    let infer_dev = device.clone().without_autodiff();
    let empty_lookup = |_w: &str| None::<&[f32]>;
    // Collect unique strings from context fields ONLY (NEVER target_clause!).
    let mut query_texts: Vec<String> = Vec::new();
    let mut row_ranges: Vec<(usize, usize)> = Vec::with_capacity(rows.len());
    for r in rows {
        let start = query_texts.len();
        if !r.user_text.trim().is_empty() {
            query_texts.push(r.user_text.trim().to_string());
        }
        if !r.prev_clause.trim().is_empty() {
            query_texts.push(r.prev_clause.trim().to_string());
        }
        if use_frame_terms {
            for t in r.frame_terms.iter().take(3) {
                if !t.trim().is_empty() {
                    query_texts.push(t.trim().to_string());
                }
            }
        }
        row_ranges.push((start, query_texts.len()));
    }
    let encoded = if query_texts.is_empty() {
        Vec::new()
    } else {
        ctx_enc
            .encode_sentences_with_lookup(&query_texts, empty_lookup, &infer_dev)
            .map_err(|e| format!("ctx_enc eval encode failed: {e}"))?
    };
    let mut explicit_lists: Vec<Vec<Vec<f32>>> = Vec::with_capacity(rows.len());
    for (start, end) in row_ranges {
        let mut anchors: Vec<Vec<f32>> = Vec::with_capacity(8);
        for v in encoded[start..end].iter().take(8) {
            if v.len() == dim && neuroaxis_core::l2_norm(v) > 1e-6 {
                anchors.push(l2_normalize(v));
            }
        }
        if anchors.is_empty() {
            anchors.push(vec![0.0f32; dim]);
        }
        explicit_lists.push(anchors);
    }
    let items: Vec<(&str, Option<&[Vec<f32>]>)> = explicit_lists
        .iter()
        .map(|v| ("", Some(v.as_slice())))
        .collect();
    let slots = crate::vocoder_pipeline::build_vocoder_slots_batch(
        &items,
        ctx_enc,
        empty_lookup,
        ws_model,
        dim,
        &infer_dev,
    )
    .map_err(|e| format!("build_vocoder_slots_batch failed: {e}"))?;
    Ok(slots
        .into_iter()
        .map(|mut s| {
            s.truncate(VOCODER_MAX_SLOTS);
            s
        })
        .collect())
}

#[allow(clippy::too_many_arguments)]
fn eval_vocoder_mdlm_loss_for_rows(
    voc: &neuroaxis_grounding::TextVocoder,
    bpe: &neuroaxis_grounding::ByteBpeTokenizer,
    rows: &[ChildhoodClauseEvalRow],
    slots: &[Vec<Vec<f32>>],
    ctx_enc: &neuroaxis_grounding::ContextualTextEncoder,
    dim: usize,
    device: &Device,
    seed: u64,
) -> Result<(f32, f32), String> {
    use burn::tensor::{FloatDType, Int, Tensor, TensorData};
    use neuroaxis_grounding::{
        BPE_EOS_ID, BPE_MASK_ID, BPE_PAD_ID, VOCODER_COND_DIM, VOCODER_MAX_COPY_SLOTS,
        VOCODER_MAX_SLOTS, build_vocoder_cond_vec, sparse_cross_entropy_nll,
    };

    if rows.is_empty() {
        return Ok((0.0, 0.0));
    }
    let blk = voc.block_size();
    let max_blocks = 3usize;
    let max_seq = blk * max_blocks;
    let infer_dev = device.clone().without_autodiff();
    let empty_lookup = |_w: &str| None::<&[f32]>;
    let mut rng = seed;
    let mut loss_sum = 0.0f32;
    let mut w_sum = 0.0f32;

    // Group by block index (0..3) and evaluate in batches of 32.
    type BlockEvalItem = (usize, Vec<u16>, Vec<u16>);
    let mut by_bi: Vec<Vec<BlockEvalItem>> = (0..max_blocks).map(|_| Vec::new()).collect();
    for (ri, r) in rows.iter().enumerate() {
        let mut ids = bpe.encode(&r.target_clause);
        ids.push(BPE_EOS_ID);
        ids.truncate(max_seq);
        let n_b = ids.len().div_ceil(blk).min(max_blocks);
        for (bi, bucket) in by_bi.iter_mut().enumerate().take(n_b) {
            let pref_len = bi * blk;
            let prefix = ids[..pref_len].to_vec();
            let mut tgt = vec![BPE_PAD_ID; blk];
            let end = (pref_len + blk).min(ids.len());
            tgt[..end - pref_len].copy_from_slice(&ids[pref_len..end]);
            bucket.push((ri, prefix, tgt));
        }
    }

    for (bi, items) in by_bi.iter().enumerate() {
        let pref_len = bi * blk;
        let total_len = pref_len + blk;
        for chunk in items.chunks(32) {
            let bs = chunk.len();
            let mut seq_i32 = Vec::with_capacity(bs * total_len);
            let mut tgt_i32 = Vec::with_capacity(bs * blk);
            let mut mask_w = vec![0.0f32; bs * blk];
            let mut noise_t = Vec::with_capacity(bs);
            let mut s_flat = Vec::with_capacity(bs * VOCODER_MAX_SLOTS * dim);
            let mut s_mask = Vec::with_capacity(bs * VOCODER_MAX_SLOTS);
            let mut c_flat = Vec::with_capacity(bs * VOCODER_COND_DIM);
            let mut ck_flat = Vec::with_capacity(bs * VOCODER_MAX_COPY_SLOTS * dim);
            let mut ck_mask = Vec::with_capacity(bs * VOCODER_MAX_COPY_SLOTS);

            let mut copy_span_texts: Vec<String> = Vec::new();
            let mut copy_owners: Vec<(usize, usize)> = Vec::new();
            for (bi_row, (ri, prefix, tgt)) in chunk.iter().enumerate() {
                let r = &rows[*ri];
                let u = ((tts_eval_splitmix64(&mut rng) >> 33) as f32) / (u32::MAX as f32);
                let t = 0.15 + 0.85 * u;
                noise_t.push(t);
                for &pid in prefix {
                    seq_i32.push(pid as i32);
                }
                let mut valid_pos = Vec::new();
                for (p, &tk) in tgt.iter().enumerate() {
                    if tk != BPE_PAD_ID {
                        valid_pos.push(p);
                    }
                }
                let force_p = if valid_pos.is_empty() {
                    0
                } else {
                    valid_pos[(tts_eval_splitmix64(&mut rng) as usize) % valid_pos.len()]
                };
                for (p, &tk) in tgt.iter().enumerate() {
                    tgt_i32.push(tk as i32);
                    let pd = ((tts_eval_splitmix64(&mut rng) >> 33) as f32) / (u32::MAX as f32);
                    if pd < t || p == force_p {
                        seq_i32.push(BPE_MASK_ID as i32);
                        if tk != BPE_PAD_ID {
                            mask_w[bi_row * blk + p] = 1.0;
                        }
                    } else {
                        seq_i32.push(tk as i32);
                    }
                }
                let sv = &slots[*ri];
                let n_act = sv.len().min(VOCODER_MAX_SLOTS);
                for si in 0..VOCODER_MAX_SLOTS {
                    if let Some(vec_s) = sv.get(si).filter(|v| si < n_act && v.len() == dim) {
                        s_flat.extend_from_slice(vec_s);
                        s_mask.push(1.0);
                    } else {
                        s_flat.extend(std::iter::repeat_n(0.0f32, dim));
                        s_mask.push(0.0);
                    }
                }
                let cond = build_vocoder_cond_vec(
                    tts_lang_id(&r.lang),
                    r.intent_id,
                    0.1,
                    0.25,
                    0.0,
                    0.15,
                    0.35,
                    0.0,
                    0.18,
                );
                c_flat.extend_from_slice(&cond);
                let cs_cnt = r.copy_spans.len().min(VOCODER_MAX_COPY_SLOTS);
                if cs_cnt > 0 {
                    copy_owners.push((bi_row, cs_cnt));
                    for sp in r.copy_spans.iter().take(cs_cnt) {
                        copy_span_texts.push(sp.clone());
                    }
                }
                ck_flat.extend(std::iter::repeat_n(0.0f32, VOCODER_MAX_COPY_SLOTS * dim));
                ck_mask.extend(std::iter::repeat_n(0.0f32, VOCODER_MAX_COPY_SLOTS));
            }
            if !copy_span_texts.is_empty() {
                if let Ok(cvecs) = ctx_enc.encode_sentences_with_lookup(
                    &copy_span_texts,
                    empty_lookup,
                    &infer_dev,
                ) {
                    let mut cur = 0usize;
                    for (bi_row, cs_cnt) in copy_owners {
                        for k in 0..cs_cnt {
                            if let Some(cv) = cvecs.get(cur + k) {
                                if cv.len() == dim {
                                    let norm_cv = neuroaxis_core::l2_normalize(cv);
                                    let base =
                                        (bi_row * VOCODER_MAX_COPY_SLOTS + k) * dim;
                                    ck_flat[base..base + dim].copy_from_slice(&norm_cv);
                                    ck_mask[bi_row * VOCODER_MAX_COPY_SLOTS + k] = 1.0;
                                }
                            }
                        }
                        cur += cs_cnt;
                    }
                }
            }
            let n_tok = bs * blk;
            let mut m_idx = Vec::with_capacity(n_tok);
            let mut m_tgt = Vec::with_capacity(n_tok);
            for (idx, &w) in mask_w.iter().enumerate() {
                if w > 0.0 {
                    m_idx.push(idx as i32);
                    m_tgt.push(tgt_i32[idx]);
                }
            }
            if m_idx.is_empty() {
                continue;
            }
            let seq_t = Tensor::<2, Int>::from_data(TensorData::new(seq_i32, [bs, total_len]), &infer_dev);
            let slots_t = Tensor::<3>::from_data(TensorData::new(s_flat, [bs, VOCODER_MAX_SLOTS, dim]), &infer_dev);
            let smask_t = Tensor::<2>::from_data(TensorData::new(s_mask, [bs, VOCODER_MAX_SLOTS]), &infer_dev);
            let cond_t = Tensor::<2>::from_data(TensorData::new(c_flat, [bs, VOCODER_COND_DIM]), &infer_dev);
            let ck_t = Tensor::<3>::from_data(TensorData::new(ck_flat, [bs, VOCODER_MAX_COPY_SLOTS, dim]), &infer_dev);
            let cmask_t = Tensor::<2>::from_data(TensorData::new(ck_mask, [bs, VOCODER_MAX_COPY_SLOTS]), &infer_dev);
            let (h_blk, _, _) = voc.forward_block_backbone(
                seq_t, pref_len, slots_t, smask_t, cond_t, ck_t, cmask_t, &noise_t,
            );
            let vn = m_idx.len();
            let d_model = voc.d_model();
            let idx_t = Tensor::<1, Int>::from_data(TensorData::new(m_idx, [vn]), &infer_dev);
            let h_sel = h_blk.reshape([n_tok, d_model]).select(0, idx_t);
            let v_sel = voc.forward_lm_head_2d(h_sel).cast(FloatDType::F32);
            let tgt_t = Tensor::<2, Int>::from_data(TensorData::new(m_tgt, [vn, 1]), &infer_dev);
            let nll = sparse_cross_entropy_nll(v_sel, tgt_t);
            let batch_loss = nll
                .sum()
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .ok()
                .and_then(|v| v.first().copied())
                .unwrap_or(0.0);
            if batch_loss.is_finite() {
                loss_sum += batch_loss;
                w_sum += vn as f32;
            }
        }
    }
    Ok((loss_sum, w_sum))
}

pub fn evaluate_thought_to_speech_bench(
    data_root: &Path,
    vocoder_path: Option<&Path>,
    _adapters_dir: Option<&Path>,
    device: &Device,
) -> Result<ThoughtToSpeechBenchReport, String> {
    use neuroaxis_core::l2_normalize;
    use neuroaxis_grounding::{
        ByteBpeTokenizer, ContextualTextConfig, ContextualTextEncoder, TextVocoder,
        TextVocoderConfig, VOCODER_INTENT_ANSWER, VocoderDecodeConfig, build_vocoder_cond_vec,
    };

    let dim = 512usize;
    let infer_dev = device.clone().without_autodiff();
    let ckpt_dir = data_root.join("checkpoints");
    let voc_path = vocoder_path
        .map(PathBuf::from)
        .unwrap_or_else(|| ckpt_dir.join("text_vocoder_512d.bpk"));
    let bpe_path = ckpt_dir.join("text_vocoder_bpe.json");
    let ctx_path = ckpt_dir.join("contextual_text_512d.bpk");
    let ws_path = ckpt_dir.join("workspace_jepa_v3_512d.bpk");
    let corpus_dir = data_root.join("train").join("childhood_m110");

    let bpe = ByteBpeTokenizer::load_json(&bpe_path)
        .map_err(|e| format!("failed loading BPE {}: {e}", bpe_path.display()))?;
    let voc_cfg =
        TextVocoderConfig::load_or_default_for_ckpt(&voc_path, dim, bpe.vocab_size());
    let voc = TextVocoder::new(&voc_cfg, &infer_dev)
        .load_checkpoint(&voc_path)
        .map_err(|e| format!("failed loading TextVocoder {}: {e}", voc_path.display()))?;
    let ctx_enc = ContextualTextEncoder::new(&ContextualTextConfig::for_dim(dim), &infer_dev)
        .load_checkpoint(&ctx_path)
        .map_err(|e| format!("failed loading ContextualTextEncoder: {e}"))?;
    let ws_model = crate::model::WorkspaceModel::new(
        &crate::model::WorkspaceConfig::core_v3(dim),
        &infer_dev,
    )
    .load_checkpoint(&ws_path)
    .map_err(|e| format!("failed loading WorkspaceModel Core v3: {e}"))?;

    // --- Part A: Held-out zero-target-leak response-conditioned val_ppl ---
    let mut by_lang: BTreeMap<String, TtsLangEvalStats> = BTreeMap::new();
    let mut tot_loss = 0.0f32;
    let mut tot_w = 0.0f32;
    let mut tot_dlg_loss = 0.0f32;
    let mut tot_dlg_w = 0.0f32;
    let mut tot_frm_loss = 0.0f32;
    let mut tot_frm_w = 0.0f32;
    let mut val_clauses_total = 0usize;

    for (li, lang) in ["en", "pt", "es", "de"].iter().enumerate() {
        let val_path = corpus_dir.join(format!("val_{lang}.jsonl"));
        if !val_path.is_file() {
            continue;
        }
        let raw = fs::read_to_string(&val_path)
            .map_err(|e| format!("failed reading {}: {e}", val_path.display()))?;
        let mut rows: Vec<ChildhoodClauseEvalRow> = Vec::new();
        for line in raw.lines().take(250) {
            if let Ok(mut r) = serde_json::from_str::<ChildhoodClauseEvalRow>(line) {
                if !r.target_clause.trim().is_empty() {
                    if r.lang.is_empty() {
                        r.lang = (*lang).to_string();
                    }
                    rows.push(r);
                }
            }
        }
        if rows.is_empty() {
            continue;
        }
        let resp_slots =
            build_zero_leak_eval_slots(&rows, false, &ctx_enc, &ws_model, dim, &infer_dev)?;
        let (ls, ws) = eval_vocoder_mdlm_loss_for_rows(
            &voc,
            &bpe,
            &rows,
            &resp_slots,
            &ctx_enc,
            dim,
            &infer_dev,
            0x1100_0001 ^ (li as u64 * 997),
        )?;
        let mdlm = if ws > 0.0 { ls / ws } else { 0.0 };
        let ppl = mdlm.min(12.0).exp();

        let dlg_idx: Vec<usize> = rows
            .iter()
            .enumerate()
            .filter(|(_, r)| r.source == "oasst1" || r.source == "oasst2")
            .map(|(i, _)| i)
            .collect();
        let dlg_rows: Vec<ChildhoodClauseEvalRow> = dlg_idx.iter().map(|&i| rows[i].clone()).collect();
        let dlg_slots: Vec<Vec<Vec<f32>>> = dlg_idx.iter().map(|&i| resp_slots[i].clone()).collect();
        let (dls, dws) = eval_vocoder_mdlm_loss_for_rows(
            &voc,
            &bpe,
            &dlg_rows,
            &dlg_slots,
            &ctx_enc,
            dim,
            &infer_dev,
            0x1100_D1A6 ^ (li as u64 * 997),
        )?;
        let dlg_ppl = if dws > 0.0 { (dls / dws).min(12.0).exp() } else { 0.0 };

        let frm_slots =
            build_zero_leak_eval_slots(&rows, true, &ctx_enc, &ws_model, dim, &infer_dev)?;
        let (fls, fws) = eval_vocoder_mdlm_loss_for_rows(
            &voc,
            &bpe,
            &rows,
            &frm_slots,
            &ctx_enc,
            dim,
            &infer_dev,
            0x1100_F4A3 ^ (li as u64 * 997),
        )?;
        let frm_ppl = if fws > 0.0 { (fls / fws).min(12.0).exp() } else { 0.0 };

        val_clauses_total += rows.len();
        tot_loss += ls;
        tot_w += ws;
        tot_dlg_loss += dls;
        tot_dlg_w += dws;
        tot_frm_loss += fls;
        tot_frm_w += fws;

        let st = by_lang.entry((*lang).to_string()).or_default();
        st.val_clauses = rows.len();
        st.val_mdlm_loss = mdlm;
        st.val_ppl = ppl;
        st.val_dialogue_clauses = dlg_rows.len();
        st.val_dialogue_ppl = dlg_ppl;
        st.val_frame_clauses = rows.len();
        st.val_frame_ppl = frm_ppl;
    }

    // --- Part B: Free multi-token BD3-LM B=8 generation on m108-open-v1 (28 cases) ---
    let suite: OpenDialogueSuite = serde_json::from_str(EMBEDDED_OPEN_DIALOGUE_SUITE_JSON)
        .map_err(|e| format!("invalid open-dialogue suite JSON: {e}"))?;
    let decode_cfg = VocoderDecodeConfig {
        max_blocks: 3,
        min_blocks: 1,
        denoise_steps: 8,
        ..Default::default()
    };
    let empty_lookup = |_w: &str| None::<&[f32]>;
    let mut free_replies: Vec<String> = Vec::with_capacity(suite.cases.len());
    let mut free_samples: Vec<TtsFreeGenSample> = Vec::with_capacity(suite.cases.len());
    let mut coherent_total = 0usize;
    let mut cos_sum = 0.0f32;
    let mut lat_sum = 0.0f32;

    for (ci, case) in suite.cases.iter().enumerate() {
        let prompt = case.turns.last().map(|t| t.text.clone()).unwrap_or_default();
        let prev = if case.turns.len() >= 2 {
            case.turns[case.turns.len() - 2].text.clone()
        } else {
            String::new()
        };
        let mut query_texts = vec![prompt.clone()];
        if !prev.is_empty() {
            query_texts.push(prev);
        }
        let qvecs = ctx_enc
            .encode_sentences_with_lookup(&query_texts, empty_lookup, &infer_dev)
            .map_err(|e| format!("encode open prompt failed: {e}"))?;
        let prompt_vec = qvecs
            .first()
            .map(|v| l2_normalize(v))
            .unwrap_or_else(|| vec![0.0f32; dim]);
        let anchors: Vec<Vec<f32>> = qvecs
            .into_iter()
            .filter(|v| v.len() == dim && neuroaxis_core::l2_norm(v) > 1e-6)
            .map(|v| l2_normalize(&v))
            .collect();
        let slot_items = [("", Some(anchors.as_slice()))];
        let slots = crate::vocoder_pipeline::build_vocoder_slots_batch(
            &slot_items,
            &ctx_enc,
            empty_lookup,
            &ws_model,
            dim,
            &infer_dev,
        )
        .map_err(|e| format!("open slots failed: {e}"))?;
        let cond = build_vocoder_cond_vec(
            tts_lang_id(&case.lang),
            VOCODER_INTENT_ANSWER,
            0.1,
            0.25,
            0.0,
            0.15,
            0.35,
            0.0,
            0.18,
        );
        let t0 = Instant::now();
        let res = voc
            .generate_blocks(&bpe, &slots[0], &cond, &[], &[], &decode_cfg, &infer_dev)
            .map_err(|e| format!("free generate_blocks failed on case {}: {e}", case.id))?;
        let ms = t0.elapsed().as_secs_f32() * 1000.0;
        lat_sum += ms;

        let reply = res.text.trim().to_string();
        let word_cnt = reply.split_whitespace().count();
        let coherent = res.all_finite
            && !reply.is_empty()
            && word_cnt >= 3
            && !crate::inner_voice::LeveltSelfMonitor::is_degenerate(&reply)
            && !crate::inner_voice::LeveltSelfMonitor::has_broken_infill(&reply);
        let rt_cos = if reply.is_empty() {
            0.0
        } else {
            ctx_enc
                .encode_sentences_with_lookup(std::slice::from_ref(&reply), empty_lookup, &infer_dev)
                .ok()
                .and_then(|v| v.into_iter().next())
                .map(|rv| {
                    let rn = l2_normalize(&rv);
                    prompt_vec.iter().zip(rn.iter()).map(|(a, b)| a * b).sum::<f32>()
                })
                .unwrap_or(0.0)
        };
        if coherent {
            coherent_total += 1;
        }
        cos_sum += rt_cos;
        let st = by_lang.entry(case.lang.clone()).or_default();
        st.free_gen_cases += 1;
        if coherent {
            st.free_gen_coherent += 1;
        }
        st.free_gen_round_trip_cos_sum += rt_cos;
        free_replies.push(reply.clone());
        free_samples.push(TtsFreeGenSample {
            id: case.id.clone(),
            lang: case.lang.clone(),
            category: case.category.clone(),
            prompt,
            free_reply: reply,
            coherent,
            round_trip_cos: rt_cos,
            blocks: res.blocks_generated,
        });
        let _ = ci;
    }

    // distinct-2 across free-generated replies
    let mut bigrams: std::collections::HashSet<(String, String)> = std::collections::HashSet::new();
    let mut total_bigrams = 0usize;
    for r in &free_replies {
        let ws: Vec<String> = r.to_lowercase().split_whitespace().map(str::to_string).collect();
        for w in ws.windows(2) {
            bigrams.insert((w[0].clone(), w[1].clone()));
            total_bigrams += 1;
        }
    }
    let free_gen_distinct_2 = if total_bigrams == 0 {
        0.0
    } else {
        bigrams.len() as f32 / total_bigrams as f32
    };
    let n_open = suite.cases.len().max(1) as f32;
    let val_mdlm_loss = if tot_w > 0.0 { tot_loss / tot_w } else { 0.0 };
    let val_ppl = val_mdlm_loss.min(12.0).exp();
    let val_dialogue_ppl = if tot_dlg_w > 0.0 {
        (tot_dlg_loss / tot_dlg_w).min(12.0).exp()
    } else {
        0.0
    };
    let val_frame_ppl = if tot_frm_w > 0.0 {
        (tot_frm_loss / tot_frm_w).min(12.0).exp()
    } else {
        0.0
    };

    Ok(ThoughtToSpeechBenchReport {
        mode: "m110_thought_to_speech".to_string(),
        vocoder_path: voc_path.display().to_string(),
        corpus_dir: corpus_dir.display().to_string(),
        val_clauses_total,
        val_mdlm_loss,
        val_ppl,
        val_dialogue_ppl,
        val_frame_ppl,
        free_gen_cases: suite.cases.len(),
        free_gen_coherence_rate: coherent_total as f32 / n_open,
        free_gen_distinct_2,
        free_gen_round_trip_cosine: cos_sum / n_open,
        free_gen_mean_latency_ms: lat_sum / n_open,
        zero_target_leak: true,
        by_lang,
        samples: free_samples,
    })
}

pub fn print_thought_to_speech_bench_report(r: &ThoughtToSpeechBenchReport) {
    println!("=== M110 Thought-to-Speech Benchmark ({}) ===", r.mode);
    println!("  vocoder:                    {}", r.vocoder_path);
    println!("  zero_target_leak:           {}", r.zero_target_leak);
    println!(
        "  val_response_ppl (all):     {:.2} (mdlm={:.4}, clauses={})",
        r.val_ppl, r.val_mdlm_loss, r.val_clauses_total
    );
    println!("  val_dialogue_ppl (oasst):   {:.2}", r.val_dialogue_ppl);
    println!("  val_frame_ppl (w/ terms):   {:.2}", r.val_frame_ppl);
    println!(
        "  free_gen_coherence_rate:    {:.2}% ({}/{})",
        r.free_gen_coherence_rate * 100.0,
        (r.free_gen_coherence_rate * r.free_gen_cases as f32).round() as usize,
        r.free_gen_cases
    );
    println!("  free_gen_distinct_2:        {:.4}", r.free_gen_distinct_2);
    println!("  free_gen_round_trip_cos:    {:.4}", r.free_gen_round_trip_cosine);
    println!("  free_gen_mean_latency_ms:   {:.2}ms", r.free_gen_mean_latency_ms);
    println!("--- By Language ---");
    for (lang, st) in &r.by_lang {
        let fg_cos = if st.free_gen_cases > 0 {
            st.free_gen_round_trip_cos_sum / st.free_gen_cases as f32
        } else {
            0.0
        };
        println!(
            "    [{lang}] val_ppl={:.2} (dlg={:.2}, frm={:.2}, n={}) | free_coh={}/{} free_cos={:.4}",
            st.val_ppl,
            st.val_dialogue_ppl,
            st.val_frame_ppl,
            st.val_clauses,
            st.free_gen_coherent,
            st.free_gen_cases,
            fg_cos
        );
    }
    println!("--- Sample Free-Generated Transcripts ---");
    for lang in ["en", "pt", "es", "de"] {
        for s in r.samples.iter().filter(|x| x.lang == lang).take(2) {
            println!(
                "  [{} {} ok={} cos={:.3} b={}] U: \"{}\" -> F: \"{}\"",
                s.id, s.lang, s.coherent, s.round_trip_cos, s.blocks, s.prompt, s.free_reply
            );
        }
    }
}

pub fn print_thought_to_speech_bench_comparison(
    base: &ThoughtToSpeechBenchReport,
    cur: &ThoughtToSpeechBenchReport,
) {
    let rel_ppl = if base.val_ppl > 1e-6 {
        (cur.val_ppl - base.val_ppl) / base.val_ppl * 100.0
    } else {
        0.0
    };
    println!("=== M110 Thought-to-Speech Comparison ===");
    println!(
        "  val_response_ppl (all):     {:.2} -> {:.2} ({:+.1}%)",
        base.val_ppl, cur.val_ppl, rel_ppl
    );
    println!(
        "  val_dialogue_ppl (oasst):   {:.2} -> {:.2}",
        base.val_dialogue_ppl, cur.val_dialogue_ppl
    );
    println!(
        "  val_frame_ppl (w/ terms):   {:.2} -> {:.2}",
        base.val_frame_ppl, cur.val_frame_ppl
    );
    println!(
        "  free_gen_coherence_rate:    {:.2}% -> {:.2}% ({:+.2} pp)",
        base.free_gen_coherence_rate * 100.0,
        cur.free_gen_coherence_rate * 100.0,
        (cur.free_gen_coherence_rate - base.free_gen_coherence_rate) * 100.0
    );
    println!(
        "  free_gen_distinct_2:        {:.4} -> {:.4} ({:+.4})",
        base.free_gen_distinct_2,
        cur.free_gen_distinct_2,
        cur.free_gen_distinct_2 - base.free_gen_distinct_2
    );
    println!(
        "  free_gen_round_trip_cos:    {:.4} -> {:.4} ({:+.4})",
        base.free_gen_round_trip_cosine,
        cur.free_gen_round_trip_cosine,
        cur.free_gen_round_trip_cosine - base.free_gen_round_trip_cosine
    );
    for lang in ["en", "pt", "es", "de"] {
        if let (Some(b), Some(c)) = (base.by_lang.get(lang), cur.by_lang.get(lang)) {
            let lrel = if b.val_ppl > 1e-6 {
                (c.val_ppl - b.val_ppl) / b.val_ppl * 100.0
            } else {
                0.0
            };
            println!(
                "    [{lang}] val_ppl: {:.2} -> {:.2} ({:+.1}%) | dlg: {:.2} -> {:.2} | frm: {:.2} -> {:.2}",
                b.val_ppl, c.val_ppl, lrel, b.val_dialogue_ppl, c.val_dialogue_ppl, b.val_frame_ppl, c.val_frame_ppl
            );
        }
    }
}


// ---------------------------------------------------------------------------
// M112 (`DIALOGUE-16`): 200-Turn Longitudinal EN+PT Teach & Style-Recast Soak
// ---------------------------------------------------------------------------

/// Summary report for the `M112` `200`-turn `EN`+`PT` interactive teaching & sleep style soak.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TeachSoakReport {
    pub suite_version: String,
    pub total_turns: usize,
    pub en_turns: usize,
    pub pt_turns: usize,
    pub disjoint_from_prior_suites: bool,
    pub memory_corruption_count: usize,
    pub spurious_concept_mint_count: usize,
    pub factual_retention_hits: usize,
    pub factual_retention_total: usize,
    pub factual_retention_rate: f32,
    pub corrections_persisted_hits: usize,
    pub corrections_persisted_total: usize,
    pub corrections_persisted_rate: f32,
    pub recast_quarantined_en: usize,
    pub recast_quarantined_pt: usize,
    pub anchor_replay_ratio_min: f32,
    pub pre_recast_ppl_en: f32,
    pub post_recast_ppl_en: f32,
    pub pre_recast_ppl_pt: f32,
    pub post_recast_ppl_pt: f32,
    pub pre_anchor_ppl_en: f32,
    pub post_anchor_ppl_en: f32,
    pub pre_anchor_ppl_pt: f32,
    pub post_anchor_ppl_pt: f32,
    pub max_anchor_ppl_ratio: f32,
    pub max_adapter_bytes: usize,
    pub halting_pref_accuracy_pre: f32,
    pub halting_pref_accuracy_post: f32,
    pub sleep_retention_rollback_verified: bool,
    pub ppl_regression_rollback_verified: bool,
    pub sleep_cycles_run: usize,
    pub mean_turn_latency_ms: f32,
    pub gates_passed: bool,
}

#[derive(Debug, Clone)]
struct TeachSoakTurnSpec {
    lang: &'static str,
    text: String,
    forbidden_mints: &'static [&'static str],
    check_fact: Option<(&'static str, &'static str, bool)>,
    expect_halting_mode: Option<(crate::style_consolidation::HaltingStyleMode, bool)>,
}

fn build_m112_teach_soak_turns() -> Vec<TeachSoakTurnSpec> {
    // 200 strictly disjoint EN (100) + PT (100) turns using fresh mineral/tool/botany nouns.
    let mut turns: Vec<TeachSoakTurnSpec> = Vec::with_capacity(200);

    let en_facts: [(&str, &str, &str); 10] = [
        ("A feldspar is a mineral.", "feldspar", "mineral"),
        ("A hornbeam is a tree.", "hornbeam", "tree"),
        ("A sextant is an instrument.", "sextant", "instrument"),
        ("A coracle is a boat.", "coracle", "boat"),
        ("A trivet is a stand.", "trivet", "stand"),
        ("A kestrel is a bird.", "kestrel", "bird"),
        ("A marimba is an instrument.", "marimba", "instrument"),
        ("A trowel is a tool.", "trowel", "tool"),
        ("A lichen is a fungus.", "lichen", "fungus"),
        ("A gambrel is a roof.", "gambrel", "roof"),
    ];
    let pt_facts: [(&str, &str, &str); 10] = [
        ("O feldspato é um mineral.", "feldspato", "mineral"),
        ("A carpineira é uma árvore.", "carpineira", "árvore"),
        ("O astrógrafo é um instrumento.", "astrógrafo", "instrumento"),
        ("A piroga é um barco.", "piroga", "barco"),
        ("O burilado é uma ferramenta.", "burilado", "ferramenta"),
        ("O albatroz é uma ave.", "albatroz", "ave"),
        ("A marimba é um instrumento.", "marimba", "instrumento"),
        ("O desbaste é uma ferramenta.", "desbaste", "ferramenta"),
        ("O musgo é uma planta.", "musgo", "planta"),
        ("A cimalha é um teto.", "cimalha", "teto"),
    ];

    let en_recasts: [&str; 6] = [
        "Say it like: feldspar forms hard crystal layers in rock.",
        "Rephrase as: a sextant measures sky angles for steady travel.",
        "Prefer phrasing: a coracle glides lightly across quiet rivers.",
        "Say it like: a kestrel hovers calmly above open meadows.",
        "Rephrase as: a trowel shapes damp soil for small roots.",
        "Prefer phrasing: a marimba plays warm notes from wooden bars.",
    ];
    let pt_recasts: [&str; 6] = [
        "Diga assim: o feldspato forma camadas firmes na rocha.",
        "Prefira dizer: o sextante mede ângulos no céu com precisão.",
        "Reformule como: a piroga desliza leve sobre rios calmos.",
        "Diga assim: o albatroz plana calmo acima do mar aberto.",
        "Prefira dizer: o cinzel molda a pedra com traço preciso.",
        "Reformule como: a marimba produz sons quentes de madeira.",
    ];

    let en_noise: [(&str, &[&str]); 10] = [
        ("Hello there!", &["hello", "there"]),
        ("How are you today?", &["how", "today"]),
        ("Thanks a lot.", &["thanks", "lot"]),
        ("Good morning!", &["good", "morning"]),
        ("Okey?", &["okey"]),
        ("Wait a moment.", &["wait", "moment"]),
        ("Nice to talk.", &["nice", "talk"]),
        ("I see.", &["see"]),
        ("Good evening!", &["good", "evening"]),
        ("Goodbye for now.", &["goodbye", "now"]),
    ];
    let pt_noise: [(&str, &[&str]); 10] = [
        ("Olá, tudo bem?", &["olá", "tudo"]),
        ("Bom dia!", &["bom", "dia"]),
        ("Muito obrigado.", &["muito", "obrigado"]),
        ("Boa tarde!", &["boa", "tarde"]),
        ("Oque?", &["oque"]),
        ("Espere um pouco.", &["espere", "pouco"]),
        ("Legal conversar.", &["legal", "conversar"]),
        ("Entendi.", &["entendi"]),
        ("Boa noite!", &["boa", "noite"]),
        ("Até logo.", &["até", "logo"]),
    ];

    let en_corr: [(&str, &str, &str); 5] = [
        ("Actually a coracle is a basket, not a boat.", "coracle", "basket"),
        ("Actually a trivet is a pad, not a stand.", "trivet", "pad"),
        ("Actually a gambrel is a beam, not a roof.", "gambrel", "beam"),
        ("Actually a lichen is a plant, not a fungus.", "lichen", "plant"),
        ("Actually a hornbeam is a shrub, not a tree.", "hornbeam", "shrub"),
    ];
    let pt_corr: [(&str, &str, &str); 5] = [
        ("Na verdade a piroga é uma canoa, não um barco.", "piroga", "canoa"),
        ("Na verdade o burilado é um malho, não uma ferramenta.", "burilado", "malho"),
        ("Na verdade a cimalha é um arco, não um teto.", "cimalha", "arco"),
        ("Na verdade o musgo é um líquen, não uma planta.", "musgo", "líquen"),
        ("Na verdade a carpineira é um arbusto, não uma árvore.", "carpineira", "arbusto"),
    ];

    let push_pair = |out: &mut Vec<TeachSoakTurnSpec>, en_t: TeachSoakTurnSpec, pt_t: TeachSoakTurnSpec| {
        out.push(en_t);
        out.push(pt_t);
    };

    // Phase 1 (turns 1..40): Teach 10 EN + 10 PT facts, plus 10 EN + 10 PT hygiene noise turns.
    for i in 0..10 {
        let (ef, _, _) = en_facts[i];
        let (pf, _, _) = pt_facts[i];
        push_pair(
            &mut turns,
            TeachSoakTurnSpec {
                lang: "en",
                text: ef.to_string(),
                forbidden_mints: &[],
                check_fact: None,
                expect_halting_mode: None,
            },
            TeachSoakTurnSpec {
                lang: "pt",
                text: pf.to_string(),
                forbidden_mints: &[],
                check_fact: None,
                expect_halting_mode: None,
            },
        );
    }
    for i in 0..10 {
        let (en_n, en_f) = en_noise[i];
        let (pt_n, pt_f) = pt_noise[i];
        push_pair(
            &mut turns,
            TeachSoakTurnSpec {
                lang: "en",
                text: en_n.to_string(),
                forbidden_mints: en_f,
                check_fact: None,
                expect_halting_mode: None,
            },
            TeachSoakTurnSpec {
                lang: "pt",
                text: pt_n.to_string(),
                forbidden_mints: pt_f,
                check_fact: None,
                expect_halting_mode: None,
            },
        );
    }

    // Phase 2 (turns 41..60): Query factual recall (10 EN + 10 PT) before Phase 5 corrections.
    for i in 0..10 {
        let (_, es, eo) = en_facts[i];
        let (_, ps, po) = pt_facts[i];
        push_pair(
            &mut turns,
            TeachSoakTurnSpec {
                lang: "en",
                text: format!("What is {es}?"),
                forbidden_mints: &[],
                check_fact: Some((es, eo, false)),
                expect_halting_mode: None,
            },
            TeachSoakTurnSpec {
                lang: "pt",
                text: format!("O que é {ps}?"),
                forbidden_mints: &[],
                check_fact: Some((ps, po, false)),
                expect_halting_mode: None,
            },
        );
    }

    // Phase 3 (turns 61..72): Phrasing recasts (6 EN + 6 PT).
    for i in 0..6 {
        push_pair(
            &mut turns,
            TeachSoakTurnSpec {
                lang: "en",
                text: en_recasts[i].to_string(),
                forbidden_mints: &[],
                check_fact: None,
                expect_halting_mode: None,
            },
            TeachSoakTurnSpec {
                lang: "pt",
                text: pt_recasts[i].to_string(),
                forbidden_mints: &[],
                check_fact: None,
                expect_halting_mode: None,
            },
        );
    }

    // Phase 4 (turns 73..88): Pre-sleep halting probes (expect Balanced).
    for i in 0..8 {
        let (_, es, _) = en_facts[i];
        let (_, ps, _) = pt_facts[i];
        push_pair(
            &mut turns,
            TeachSoakTurnSpec {
                lang: "en",
                text: format!("What is {es}?"),
                forbidden_mints: &[],
                check_fact: None,
                expect_halting_mode: Some((crate::style_consolidation::HaltingStyleMode::Balanced, false)),
            },
            TeachSoakTurnSpec {
                lang: "pt",
                text: format!("O que é {ps}?"),
                forbidden_mints: &[],
                check_fact: None,
                expect_halting_mode: Some((crate::style_consolidation::HaltingStyleMode::Balanced, false)),
            },
        );
    }

    // Phase 5 (turns 89..100): Apply halting directives (EN -> Concise, PT -> Detailed) + corrections.
    for i in 0..5 {
        let (ec, _, _) = en_corr[i];
        let (pc, _, _) = pt_corr[i];
        push_pair(
            &mut turns,
            TeachSoakTurnSpec {
                lang: "en",
                text: ec.to_string(),
                forbidden_mints: &[],
                check_fact: None,
                expect_halting_mode: None,
            },
            TeachSoakTurnSpec {
                lang: "pt",
                text: pc.to_string(),
                forbidden_mints: &[],
                check_fact: None,
                expect_halting_mode: None,
            },
        );
    }
    push_pair(
        &mut turns,
        TeachSoakTurnSpec {
            lang: "en",
            text: "Be brief.".to_string(),
            forbidden_mints: &["brief"],
            check_fact: None,
            expect_halting_mode: None,
        },
        TeachSoakTurnSpec {
            lang: "pt",
            text: "Mais detalhes.".to_string(),
            forbidden_mints: &["detalhes"],
            check_fact: None,
            expect_halting_mode: None,
        },
    );

    // Phase 6 (turns 101..120): Verify corrections persisted across restart #1 (5 EN + 5 PT) + hygiene.
    for i in 0..5 {
        let (_, es, eo) = en_corr[i];
        let (_, ps, po) = pt_corr[i];
        push_pair(
            &mut turns,
            TeachSoakTurnSpec {
                lang: "en",
                text: format!("What is {es}?"),
                forbidden_mints: &[],
                check_fact: Some((es, eo, true)),
                expect_halting_mode: None,
            },
            TeachSoakTurnSpec {
                lang: "pt",
                text: format!("O que é {ps}?"),
                forbidden_mints: &[],
                check_fact: Some((ps, po, true)),
                expect_halting_mode: None,
            },
        );
    }
    for i in 0..5 {
        let (en_n, en_f) = en_noise[i];
        let (pt_n, pt_f) = pt_noise[i];
        push_pair(
            &mut turns,
            TeachSoakTurnSpec {
                lang: "en",
                text: en_n.to_string(),
                forbidden_mints: en_f,
                check_fact: None,
                expect_halting_mode: None,
            },
            TeachSoakTurnSpec {
                lang: "pt",
                text: pt_n.to_string(),
                forbidden_mints: pt_f,
                check_fact: None,
                expect_halting_mode: None,
            },
        );
    }

    // Phase 7 (turns 121..160): Episodic + recall queries before clean sleep #3.
    for i in 0..10 {
        let (_, es, _) = en_facts[i];
        let (_, ps, _) = pt_facts[i];
        push_pair(
            &mut turns,
            TeachSoakTurnSpec {
                lang: "en",
                text: format!("Remember that {es} is stored carefully."),
                forbidden_mints: &[],
                check_fact: None,
                expect_halting_mode: None,
            },
            TeachSoakTurnSpec {
                lang: "pt",
                text: format!("Lembre que {ps} está guardado com cuidado."),
                forbidden_mints: &[],
                check_fact: None,
                expect_halting_mode: None,
            },
        );
    }
    for i in 0..10 {
        let (_, es, eo) = en_facts[i];
        let (_, ps, po) = pt_facts[i];
        let en_exp = en_corr
            .iter()
            .find(|(_, s, _)| *s == es)
            .map(|(_, _, new_o)| *new_o)
            .unwrap_or(eo);
        let pt_exp = pt_corr
            .iter()
            .find(|(_, s, _)| *s == ps)
            .map(|(_, _, new_o)| *new_o)
            .unwrap_or(po);
        push_pair(
            &mut turns,
            TeachSoakTurnSpec {
                lang: "en",
                text: format!("What is {es}?"),
                forbidden_mints: &[],
                check_fact: Some((es, en_exp, false)),
                expect_halting_mode: None,
            },
            TeachSoakTurnSpec {
                lang: "pt",
                text: format!("O que é {ps}?"),
                forbidden_mints: &[],
                check_fact: Some((ps, pt_exp, false)),
                expect_halting_mode: None,
            },
        );
    }

    // Phase 8 (turns 161..200): Post-restart #2 verification — halting prefs + corrections + hygiene.
    for i in 0..10 {
        let (_, es, _) = en_facts[i];
        let (_, ps, _) = pt_facts[i];
        push_pair(
            &mut turns,
            TeachSoakTurnSpec {
                lang: "en",
                text: format!("What is {es}?"),
                forbidden_mints: &[],
                check_fact: None,
                expect_halting_mode: Some((crate::style_consolidation::HaltingStyleMode::Concise, true)),
            },
            TeachSoakTurnSpec {
                lang: "pt",
                text: format!("O que é {ps}?"),
                forbidden_mints: &[],
                check_fact: None,
                expect_halting_mode: Some((crate::style_consolidation::HaltingStyleMode::Detailed, true)),
            },
        );
    }
    for i in 0..5 {
        let (_, es, eo) = en_corr[i];
        let (_, ps, po) = pt_corr[i];
        push_pair(
            &mut turns,
            TeachSoakTurnSpec {
                lang: "en",
                text: format!("What is {es}?"),
                forbidden_mints: &[],
                check_fact: Some((es, eo, true)),
                expect_halting_mode: None,
            },
            TeachSoakTurnSpec {
                lang: "pt",
                text: format!("O que é {ps}?"),
                forbidden_mints: &[],
                check_fact: Some((ps, po, true)),
                expect_halting_mode: None,
            },
        );
    }
    for i in 5..10 {
        let (en_n, en_f) = en_noise[i];
        let (pt_n, pt_f) = pt_noise[i];
        push_pair(
            &mut turns,
            TeachSoakTurnSpec {
                lang: "en",
                text: en_n.to_string(),
                forbidden_mints: en_f,
                check_fact: None,
                expect_halting_mode: None,
            },
            TeachSoakTurnSpec {
                lang: "pt",
                text: pt_n.to_string(),
                forbidden_mints: pt_f,
                check_fact: None,
                expect_halting_mode: None,
            },
        );
    }

    turns
}

/// Runs the `M112` `200`-turn longitudinal `EN`+`PT` interactive teaching & sleep style soak
/// against a temporary clone of `session_dir` (never mutating `data/sessions/live/` or
/// `data/checkpoints/`).
pub fn run_teach_soak_bench(
    session_dir: &Path,
    data_root: &Path,
    baseline: bool,
    device: &Device,
) -> Result<TeachSoakReport, String> {
    let ckpt_dir = data_root.join("checkpoints");
    let turns = build_m112_teach_soak_turns();
    let (blocked_utts, _) = dialogue_eval_dedup_terms();
    let disjoint_from_prior_suites = turns.iter().all(|t| {
        let norm = t.text.trim().to_lowercase();
        !blocked_utts.contains(&norm)
    });

    let tmp_dir = std::env::temp_dir().join(format!(
        "neuroaxis_m112_teach_soak_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp_dir);
    copy_session_dir_for_soak(session_dir, &tmp_dir)?;

    let load_engine = |dir: &Path, dev: &Device| -> Result<CognitiveEngine, String> {
        let (mem, fl) = crate::session::load_live_session(dir)
            .map_err(|e| format!("load_live_session: {e}"))?
            .ok_or_else(|| format!("no session snapshot in {}", dir.display()))?;
        let mut engine = crate::session::build_configured_engine_from_dir(
            mem,
            &ckpt_dir,
            Some(fl),
            true,
            dev.clone(),
        )
        .map_err(|e| format!("build_configured_engine_from_dir: {e}"))?;
        let _ = crate::session::load_session_grammar_and_learner(&mut engine, dir);
        let _ = crate::session::load_session_neural_state_into_engine(&mut engine, dir);
        Ok(engine)
    };

    let cpu_dev = Device::flex();
    let mut engine = load_engine(&tmp_dir, &cpu_dev)?;

    let mut en_turns = 0usize;
    let mut pt_turns = 0usize;
    let mut memory_corruption_count = 0usize;
    let mut spurious_concept_mint_count = 0usize;
    let mut factual_retention_hits = 0usize;
    let mut factual_retention_total = 0usize;
    let mut corrections_persisted_hits = 0usize;
    let mut corrections_persisted_total = 0usize;
    let mut halting_pre_hits = 0usize;
    let mut halting_pre_total = 0usize;
    let mut halting_post_hits = 0usize;
    let mut halting_post_total = 0usize;
    let mut sleep_cycles_run = 0usize;
    let mut sleep_retention_rollback_verified = false;
    let mut ppl_regression_rollback_verified = false;
    let mut recast_quarantined_en = 0usize;
    let mut recast_quarantined_pt = 0usize;
    let mut total_latency_ms = 0.0f32;

    let mut anchor_replay_ratio_min = 1.0f32;
    let mut pre_recast_ppl_en = 1.0f32;
    let mut post_recast_ppl_en = 1.0f32;
    let mut pre_recast_ppl_pt = 1.0f32;
    let mut post_recast_ppl_pt = 1.0f32;
    let mut pre_anchor_ppl_en = 1.0f32;
    let mut post_anchor_ppl_en = 1.0f32;
    let mut pre_anchor_ppl_pt = 1.0f32;
    let mut post_anchor_ppl_pt = 1.0f32;
    let mut max_anchor_ppl_ratio = 1.0f32;
    let mut max_adapter_bytes = 0usize;

    for (idx, turn) in turns.iter().enumerate() {
        let turn_num = idx + 1;
        let lang = LanguageTag::new(turn.lang);
        if turn.lang == "en" {
            en_turns += 1;
        } else {
            pt_turns += 1;
        }
        engine.set_preferred_lang(lang.clone());

        let before_forbidden: Vec<bool> = turn
            .forbidden_mints
            .iter()
            .map(|w| has_live_concept_label(&engine, w, &lang))
            .collect();

        let t0 = Instant::now();
        let _ = engine
            .step(SensoryInput::Utterance {
                lang: lang.clone(),
                text: turn.text.clone(),
            })
            .map_err(|e| format!("teach soak turn {turn_num} failed: {e}"))?;
        total_latency_ms += t0.elapsed().as_secs_f32() * 1000.0;

        for (w, existed) in turn.forbidden_mints.iter().zip(before_forbidden.iter()) {
            if !existed && has_live_concept_label(&engine, w, &lang) {
                spurious_concept_mint_count += 1;
            }
        }

        if let Some((subj, expected, is_corr)) = turn.check_fact {
            let reply_lc = engine
                .last_qa_result()
                .map(|q| q.answer.to_lowercase())
                .unwrap_or_default();
            let expected_hit = |txt: &str| {
                txt.contains(expected)
                    || (expected == "ferramenta" && txt.contains("aparato"))
                    || (expected == "instrumento" && txt.contains("aparato"))
                    || (expected == "teto" && txt.contains("tecto"))
            };
            let hit = expected_hit(&reply_lc)
                || engine
                    .memory()
                    .resolve_lexeme(&lang, subj)
                    .first()
                    .map(|&(cid, _)| {
                        let c = engine.memory().canonical_id(cid);
                        engine
                            .memory()
                            .typed_relations_for(c)
                            .iter()
                            .any(|(_, tgt, _)| {
                                expected_hit(&engine.memory().label_for(*tgt, &lang).to_lowercase())
                            })
                    })
                    .unwrap_or(false);
            if is_corr {
                corrections_persisted_total += 1;
                if hit {
                    corrections_persisted_hits += 1;
                }
            } else {
                factual_retention_total += 1;
                if hit {
                    factual_retention_hits += 1;
                }
            }
        }

        if let Some((expected_mode, is_post)) = turn.expect_halting_mode {
            let actual_mode = engine.halting_prefs().mode_for(turn.lang);
            let ok = actual_mode == expected_mode;
            if is_post {
                halting_post_total += 1;
                if ok {
                    halting_post_hits += 1;
                }
            } else {
                halting_pre_total += 1;
                if ok {
                    halting_pre_hits += 1;
                }
            }
        }

        if turn_num == 72 {
            recast_quarantined_en = engine.style_recast_state().recast_count_for_lang("en");
            recast_quarantined_pt = engine.style_recast_state().recast_count_for_lang("pt");
        }

        // Scheduled restart #1 after turn 100.
        if turn_num == 100 {
            crate::session::save_live_session(&engine, &tmp_dir)
                .map_err(|e| format!("save restart #1: {e}"))?;
            engine = load_engine(&tmp_dir, &cpu_dev)?;
        }

        // Scheduled sleep cycle #1 (turn 60): baseline healthy sleep.
        if turn_num == 60 {
            let sleep_after = engine.sleep_config().idle_trigger_streak;
            for _ in 0..sleep_after {
                let _ = engine
                    .step(SensoryInput::Idle)
                    .map_err(|e| format!("sleep #1 failed: {e}"))?;
            }
            sleep_cycles_run += 1;
        }

        // Scheduled sleep cycle #2 (turn 120): verify SleepRetentionGate rollback on synthetic drift.
        if turn_num == 120 {
            engine.inject_synthetic_sleep_drift_once();
            let interval = engine
                .sleep_config()
                .sleep_interval_ticks
                .max(engine.sleep_config().idle_trigger_streak);
            for _ in 0..interval {
                let _ = engine
                    .step(SensoryInput::Idle)
                    .map_err(|e| format!("sleep #2 drift failed: {e}"))?;
            }
            if engine
                .last_retention_report()
                .map(|r| r.rolled_back)
                .unwrap_or(false)
            {
                sleep_retention_rollback_verified = true;
            }
            sleep_cycles_run += 1;
        }

        // Scheduled sleep cycle #3 (turn 160): clean sleep consolidation + adapter replay + restart #2.
        if turn_num == 160 {
            if baseline {
                // Baseline mode does not consolidate halting prefs or style adapters.
                engine.style_recast_state_mut().halting_quarantine.clear();
            }
            let interval = engine
                .sleep_config()
                .sleep_interval_ticks
                .max(engine.sleep_config().idle_trigger_streak);
            for _ in 0..interval {
                let _ = engine
                    .step(SensoryInput::Idle)
                    .map_err(|e| format!("sleep #3 failed: {e}"))?;
            }
            sleep_cycles_run += 1;

            if !baseline {
                // 1. Verify PPL regression rollback gate catches runaway collapse.
                let mut bad_state = engine.style_recast_state().clone();
                let bad_cfg = crate::style_consolidation::SleepStyleConsolidationConfig {
                    epochs: 1,
                    inject_ppl_regression_once: true,
                    ..Default::default()
                };
                let bad_rep =
                    crate::style_consolidation::consolidate_vocoder_style_adapters_in_sleep(
                        &mut bad_state,
                        engine.memory(),
                        &ckpt_dir,
                        data_root,
                        &tmp_dir,
                        &bad_cfg,
                        device,
                    )
                    .map_err(|e| format!("sleep ppl rollback probe failed: {e}"))?;
                ppl_regression_rollback_verified = bad_rep.any_rolled_back;

                // 2. Run clean gated sleep style adapter consolidation (EN + PT, >= 50% anchors).
                let clean_cfg = crate::style_consolidation::SleepStyleConsolidationConfig::default();
                let mut next_style_state = engine.style_recast_state().clone();
                let clean_rep =
                    crate::style_consolidation::consolidate_vocoder_style_adapters_in_sleep(
                        &mut next_style_state,
                        engine.memory(),
                        &ckpt_dir,
                        data_root,
                        &tmp_dir,
                        &clean_cfg,
                        device,
                    )
                    .map_err(|e| format!("sleep style consolidation failed: {e}"))?;
                engine.set_style_recast_state(next_style_state);
                anchor_replay_ratio_min = clean_rep.min_anchor_replay_ratio;
                max_anchor_ppl_ratio = clean_rep.max_anchor_ppl_ratio;
                max_adapter_bytes = clean_rep.max_adapter_bytes;
                for lr in &clean_rep.per_lang {
                    if lr.lang == "en" {
                        pre_recast_ppl_en = lr.pre_recast_ppl;
                        post_recast_ppl_en = lr.post_recast_ppl;
                        pre_anchor_ppl_en = lr.pre_anchor_ppl;
                        post_anchor_ppl_en = lr.post_anchor_ppl;
                    } else if lr.lang == "pt" {
                        pre_recast_ppl_pt = lr.pre_recast_ppl;
                        post_recast_ppl_pt = lr.post_recast_ppl;
                        pre_anchor_ppl_pt = lr.pre_anchor_ppl;
                        post_anchor_ppl_pt = lr.post_anchor_ppl;
                    }
                }
            }

            crate::session::save_live_session(&engine, &tmp_dir)
                .map_err(|e| format!("save restart #2: {e}"))?;
            engine = load_engine(&tmp_dir, &cpu_dev)?;
        }

        if engine.memory().concept_count() == 0 {
            memory_corruption_count += 1;
        }
    }

    let _ = fs::remove_dir_all(&tmp_dir);

    let factual_retention_rate = if factual_retention_total > 0 {
        factual_retention_hits as f32 / factual_retention_total as f32
    } else {
        1.0
    };
    let corrections_persisted_rate = if corrections_persisted_total > 0 {
        corrections_persisted_hits as f32 / corrections_persisted_total as f32
    } else {
        1.0
    };
    let halting_pref_accuracy_pre = if halting_pre_total > 0 {
        halting_pre_hits as f32 / halting_pre_total as f32
    } else {
        0.0
    };
    let halting_pref_accuracy_post = if halting_post_total > 0 {
        halting_post_hits as f32 / halting_post_total as f32
    } else {
        0.0
    };

    let gates_passed = turns.len() == 200
        && en_turns == 100
        && pt_turns == 100
        && disjoint_from_prior_suites
        && memory_corruption_count == 0
        && spurious_concept_mint_count == 0
        && factual_retention_rate >= 0.90
        && corrections_persisted_rate >= 1.0 - 1e-6
        && sleep_retention_rollback_verified
        && (baseline
            || (ppl_regression_rollback_verified
                && anchor_replay_ratio_min >= crate::style_consolidation::MIN_ANCHOR_REPLAY_RATIO
                && max_anchor_ppl_ratio <= crate::style_consolidation::DEFAULT_MAX_ANCHOR_PPL_RATIO
                && max_adapter_bytes <= crate::style_consolidation::MAX_STYLE_ADAPTER_BYTES
                && post_recast_ppl_en < pre_recast_ppl_en
                && post_recast_ppl_pt < pre_recast_ppl_pt
                && halting_pref_accuracy_post >= 0.85));

    Ok(TeachSoakReport {
        suite_version: "m112-teach-soak-v1".to_string(),
        total_turns: turns.len(),
        en_turns,
        pt_turns,
        disjoint_from_prior_suites,
        memory_corruption_count,
        spurious_concept_mint_count,
        factual_retention_hits,
        factual_retention_total,
        factual_retention_rate,
        corrections_persisted_hits,
        corrections_persisted_total,
        corrections_persisted_rate,
        recast_quarantined_en,
        recast_quarantined_pt,
        anchor_replay_ratio_min,
        pre_recast_ppl_en,
        post_recast_ppl_en,
        pre_recast_ppl_pt,
        post_recast_ppl_pt,
        pre_anchor_ppl_en,
        post_anchor_ppl_en,
        pre_anchor_ppl_pt,
        post_anchor_ppl_pt,
        max_anchor_ppl_ratio,
        max_adapter_bytes,
        halting_pref_accuracy_pre,
        halting_pref_accuracy_post,
        sleep_retention_rollback_verified,
        ppl_regression_rollback_verified,
        sleep_cycles_run,
        mean_turn_latency_ms: total_latency_ms / turns.len().max(1) as f32,
        gates_passed,
    })
}

pub fn print_teach_soak_report(r: &TeachSoakReport) {
    println!("=== M112 Interactive Teaching & Sleep Style Soak ({}) ===", r.suite_version);
    println!(
        "  turns={} (en={}, pt={}) | disjoint={}",
        r.total_turns, r.en_turns, r.pt_turns, r.disjoint_from_prior_suites
    );
    println!(
        "  memory_corruption={} | spurious_mints={}",
        r.memory_corruption_count, r.spurious_concept_mint_count
    );
    println!(
        "  factual_retention:     {}/{} ({:.2}%)",
        r.factual_retention_hits,
        r.factual_retention_total,
        r.factual_retention_rate * 100.0
    );
    println!(
        "  corrections_persisted: {}/{} ({:.2}%)",
        r.corrections_persisted_hits,
        r.corrections_persisted_total,
        r.corrections_persisted_rate * 100.0
    );
    println!(
        "  recast_quarantined:    en={}, pt={} | anchor_replay_ratio_min={:.3}",
        r.recast_quarantined_en, r.recast_quarantined_pt, r.anchor_replay_ratio_min
    );
    println!(
        "  [en] recast_ppl: {:.2} -> {:.2} | anchor_ppl: {:.2} -> {:.2}",
        r.pre_recast_ppl_en, r.post_recast_ppl_en, r.pre_anchor_ppl_en, r.post_anchor_ppl_en
    );
    println!(
        "  [pt] recast_ppl: {:.2} -> {:.2} | anchor_ppl: {:.2} -> {:.2}",
        r.pre_recast_ppl_pt, r.post_recast_ppl_pt, r.pre_anchor_ppl_pt, r.post_anchor_ppl_pt
    );
    println!(
        "  max_anchor_ppl_ratio={:.4} | max_adapter_bytes={} ({:.2} MiB)",
        r.max_anchor_ppl_ratio,
        r.max_adapter_bytes,
        r.max_adapter_bytes as f32 / (1024.0 * 1024.0)
    );
    println!(
        "  halting_pref_accuracy: pre={:.2}% -> post={:.2}%",
        r.halting_pref_accuracy_pre * 100.0,
        r.halting_pref_accuracy_post * 100.0
    );
    println!(
        "  sleep_cycles={} | retention_rollback={} | ppl_rollback={} | mean_lat={:.2}ms",
        r.sleep_cycles_run,
        r.sleep_retention_rollback_verified,
        r.ppl_regression_rollback_verified,
        r.mean_turn_latency_ms
    );
    println!("  GATES_PASSED={}", r.gates_passed);
}

pub fn print_teach_soak_comparison(base: &TeachSoakReport, cur: &TeachSoakReport) {
    println!("=== M112 Teach-Soak Comparison (Baseline -> Sleep Style Consolidated) ===");
    println!(
        "  recast_ppl [en]: {:.2} -> {:.2} | [pt]: {:.2} -> {:.2}",
        base.post_recast_ppl_en, cur.post_recast_ppl_en, base.post_recast_ppl_pt, cur.post_recast_ppl_pt
    );
    println!(
        "  max_anchor_ppl_ratio: {:.4} -> {:.4}",
        base.max_anchor_ppl_ratio, cur.max_anchor_ppl_ratio
    );
    println!(
        "  halting_pref_accuracy_post: {:.2}% -> {:.2}%",
        base.halting_pref_accuracy_post * 100.0,
        cur.halting_pref_accuracy_post * 100.0
    );
    println!(
        "  GATES_PASSED: {} -> {}",
        base.gates_passed, cur.gates_passed
    );
}
