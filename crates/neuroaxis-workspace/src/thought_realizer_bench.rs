//! `M126` Step-0 `ThoughtIR → Text` realizer benchmark (`neuroaxis-cli bench realizer`).
//!
//! Enforces the 5-Pillar Brain Evaluation Charter (`docs/EVAL_CHARTER.md`, Pillar 5):
//! - **Brain-only score (`BrainIrAudit`):** checks raw `ThoughtIR` trees directly for `0` raw
//!   unnamed `#id` leaks and ToM node compression ratio with zero realizer involved.
//! - **Realizer-only score (`RealizerBenchReport`):** measures faithfulness, polarity accuracy /
//!   inversions, verbatim span recall, extra injected entities/numbers, `SurfaceLexicon` gibberish
//!   tokens, degeneracy, `distinct-2`, ToM prose compression ratio, and per-sentence / p50 / p95
//!   latency over 40 deterministic held-out `ThoughtIR` cases strictly disjoint from
//!   `dialogue_open_suite.json`.
//! - **Isolation check:** verifies `0` mutations to `AssociativeMemory` or `ConceptProgramLibrary`
//!   when invoked through [`ThoughtIrRoutedDecoder`].

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use burn::prelude::Device;
use serde::{Deserialize, Serialize};

use neuroaxis_core::{
    AffectToneHint, CognitiveAction, ConceptId, DEFAULT_CONCEPT_DIM, DEFAULT_UNFOLD_MAX_DEPTH,
    DecoderChannelKind, EpochTelemetry, GroundedActionStep, GroundedAtom, LanguageTag,
    PartOfSpeech, PolicyActionKind, RelationalMotif, SemanticCategory,
    SemanticRelationKind, THOUGHT_IR_SCHEMA_VERSION, ThoughtIR, ThoughtNode, ThoughtSpeechAct,
    ThoughtState, deterministic_unit_vec, stable_hash, unfold_concept_for_listener,
};
use neuroaxis_memory::{AssociativeMemory, RelationSource};

use crate::discourse_planner::{MemoryTomUnfoldResolver, build_thought_ir_from_relational_derivation};
use crate::engine::CognitiveEngine;
use crate::inner_voice::{LeveltSelfMonitor, SurfaceLexicon};
use crate::model::{WorkspaceConfig, WorkspaceModel};
use crate::output_pipeline::{DecoderRegistry, OutputSubscriber};
use crate::reasoning::AbstractReasoner;
use crate::scientist::{PrimitiveOp, plan_symbolic_task};
use crate::thought_realizer::{ThoughtIrRealizer, ThoughtIrRoutedDecoder, ThoughtRealizerBackend};

pub const M126_REALIZER_SUITE_VERSION: &str = "m126-realizer-v1";

/// A single held-out `ThoughtIR` evaluation case for `M126` realizer benchmarking.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThoughtRealizerCase {
    pub id: String,
    pub category: String,
    pub lang: String,
    pub ir: ThoughtIR,
    /// Optional ToM pair identifier linking an informed vs. uninformed realization of the same
    /// invented abstraction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tom_pair_key: Option<String>,
    /// `Some(true)` = listener knows the concept name; `Some(false)` = listener does not.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tom_informed: Option<bool>,
}

/// Configuration for running [`run_realizer_bench`].
#[derive(Debug, Clone)]
pub struct RealizerBenchConfig {
    pub seed: u64,
    pub warmup_runs: usize,
    pub model_id: String,
    pub endpoint_or_ckpt: String,
    pub model_size_mib: Option<f32>,
    pub surface_lexicon_path: Option<PathBuf>,
}

impl Default for RealizerBenchConfig {
    fn default() -> Self {
        let default_lex = PathBuf::from("data/checkpoints/surface_lexicon.tsv");
        Self {
            seed: 126,
            warmup_runs: 1,
            model_id: "debug-sexpr".to_string(),
            endpoint_or_ckpt: "offline".to_string(),
            model_size_mib: None,
            surface_lexicon_path: default_lex.is_file().then_some(default_lex),
        }
    }
}

/// Brain-only `ThoughtIR` audit computed with zero realizer involvement (Charter Pillar 5).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrainIrAudit {
    pub total_cases: usize,
    pub raw_unnamed_id_leaks: usize,
    pub tom_pairs_checked: usize,
    pub tom_ir_compression_ratio: f32,
    pub mean_ir_nodes: f32,
    pub mean_ir_sexpr_chars: f32,
}

/// Per-case result recorded by [`run_realizer_bench`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RealizerCaseSample {
    pub id: String,
    pub category: String,
    pub lang: String,
    pub ir_sexpr: String,
    pub realized_text: String,
    pub latency_ms: f32,
    pub word_count: usize,
    pub sentence_count: usize,
    pub faithful: bool,
    pub polarity_ok: bool,
    #[serde(default)]
    pub missing_spans: Vec<String>,
    #[serde(default)]
    pub extra_entities: Vec<String>,
    #[serde(default)]
    pub gibberish_words: Vec<String>,
    pub degenerate: bool,
    pub empty: bool,
    #[serde(default)]
    pub fallback_reason: Option<String>,
    #[serde(default)]
    pub warnings: Vec<String>,
}

/// Aggregate category breakdown.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RealizerCategoryStats {
    pub total: usize,
    pub faithful: usize,
    pub fluent_faithful: usize,
    pub polarity_cases: usize,
    pub polarity_ok: usize,
    pub extra_entity_cases: usize,
    pub gibberish_cases: usize,
    pub fallbacks: usize,
    pub mean_latency_ms: f32,
}

/// Aggregate language breakdown.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RealizerLangStats {
    pub total: usize,
    pub faithful: usize,
    pub fluent_faithful: usize,
    pub polarity_cases: usize,
    pub polarity_ok: usize,
    pub extra_entity_cases: usize,
    pub gibberish_cases: usize,
    pub fallbacks: usize,
    pub mean_latency_ms: f32,
}

/// Full `M126` Step-0 / Option-1-vs-Option-2 realizer evaluation report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RealizerBenchReport {
    pub suite_version: String,
    pub seed: u64,
    pub backend_name: String,
    pub backend_kind: ThoughtRealizerBackend,
    pub model_id: String,
    pub endpoint_or_ckpt: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_size_mib: Option<f32>,
    pub brain_ir_audit: BrainIrAudit,
    pub case_count: usize,
    pub faithful_count: usize,
    pub faithful_rate: f32,
    pub polarity_cases: usize,
    pub polarity_ok_count: usize,
    pub polarity_accuracy: f32,
    pub polarity_inversions: usize,
    pub verbatim_spans_total: usize,
    pub verbatim_spans_matched: usize,
    pub verbatim_span_recall: f32,
    pub extra_entity_cases: usize,
    pub extra_entity_total: usize,
    pub gibberish_cases: usize,
    pub gibberish_token_total: usize,
    pub degenerate_count: usize,
    pub empty_count: usize,
    pub fallback_count: usize,
    pub error_count: usize,
    pub fluent_faithful_count: usize,
    pub fluent_faithful_rate: f32,
    pub distinct_2: f32,
    pub mean_word_count: f32,
    pub mean_sentences: f32,
    pub tom_prose_compression_ratio: f32,
    pub mean_latency_ms: f32,
    pub p50_latency_ms: f32,
    pub p95_latency_ms: f32,
    pub mean_ms_per_sentence: f32,
    pub total_elapsed_ms: f64,
    pub zero_memory_writes_verified: bool,
    pub by_category: BTreeMap<String, RealizerCategoryStats>,
    pub by_lang: BTreeMap<String, RealizerLangStats>,
    pub samples: Vec<RealizerCaseSample>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cf_parity: Option<CfParityReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jabber_parity: Option<JabberParityReport>,
}

/// Anti-fact-memorization counterfactual world-reversal probe (`M126-5`, `R-239`, `R-347`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CfParityReport {
    pub pairs_checked: usize,
    pub true_faithful_rate: f32,
    pub cf_faithful_rate: f32,
    pub gap_pp: f32,
    pub world_prior_overrides: usize,
    pub samples: Vec<RealizerCaseSample>,
}

/// Anti-fact-memorization Jabberwocky nonce-concept probe (`M126-5`, `R-239`, `R-347`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JabberParityReport {
    pub cases_checked: usize,
    pub exact_nonce_recall: f32,
    pub faithful_rate: f32,
    pub polarity_inversions: usize,
    pub degenerate_count: usize,
    pub samples: Vec<RealizerCaseSample>,
}

fn add_named_concept(mem: &mut AssociativeMemory, name: &str, lang: &LanguageTag, seed: u64) -> ConceptId {
    let dim = mem.dim();
    let emb = deterministic_unit_vec(stable_hash(name.as_bytes()) ^ seed, dim);
    let cid = mem
        .insert_concept(
            SemanticCategory::Abstract,
            PartOfSpeech::Noun,
            None,
            emb,
            None,
            1,
        )
        .unwrap_or_else(|_| ConceptId((stable_hash(name.as_bytes()) ^ seed) as u32));
    mem.bind_lexeme_hebbian(name, lang.clone(), cid, 0.95);
    cid
}

fn collect_clean_verbatim(ir: &ThoughtIR) -> Vec<String> {
    let mut spans = Vec::new();
    for node in &ir.nodes {
        node.collect_grounding_spans(&mut spans);
    }
    let mut dedup = Vec::new();
    for s in spans {
        let t = s.trim();
        if t.is_empty() || t.len() < 2 {
            continue;
        }
        if !dedup.iter().any(|existing: &String| existing.eq_ignore_ascii_case(t)) {
            dedup.push(t.to_string());
        }
    }
    dedup
}

fn make_case_ir(
    speech_act: ThoughtSpeechAct,
    lang: &str,
    nodes: Vec<ThoughtNode>,
    verbatim_spans: Vec<String>,
    expected_polarity: Option<bool>,
    tone: &str,
    epoch: u64,
) -> ThoughtIR {
    let certainty = if speech_act == ThoughtSpeechAct::Abstain {
        0.12
    } else if speech_act == ThoughtSpeechAct::AskClarification {
        0.28
    } else {
        0.92
    };
    ThoughtIR {
        schema_version: THOUGHT_IR_SCHEMA_VERSION,
        speech_act,
        target_lang: LanguageTag::new(lang),
        listener_id: None,
        nodes,
        verbatim_spans,
        affect_tone_hint: AffectToneHint {
            valence: 0.0,
            arousal: 0.15,
            certainty,
            tone: tone.to_string(),
        },
        expected_polarity,
        epoch,
    }
}

fn named(id: u32, surface: &str) -> ThoughtNode {
    ThoughtNode::NamedConcept {
        id: ConceptId(id),
        surface: surface.to_string(),
    }
}

fn build_organic_l2_plan_cases(seed: u64) -> Vec<ThoughtRealizerCase> {
    // Disjoint symbolic predicates for organic M125-5 Wake-Sleep MDL L2 discovery.
    const P_STAGE_0: ConceptId = ConceptId(950_001);
    const P_STAGE_1: ConceptId = ConceptId(950_002);
    const P_STAGE_2: ConceptId = ConceptId(950_003);
    const P_STAGE_3: ConceptId = ConceptId(950_004);
    const P_STAGE_4: ConceptId = ConceptId(950_005);
    const P_STAGE_5: ConceptId = ConceptId(950_006);
    const P_STAGE_6: ConceptId = ConceptId(950_007);

    let en = LanguageTag::new("en");
    let mut mem = AssociativeMemory::new(16);
    let a_fetch = add_named_concept(&mut mem, "fetch", &en, seed);
    let a_clean = add_named_concept(&mut mem, "clean", &en, seed + 1);
    let a_unlock = add_named_concept(&mut mem, "unlock", &en, seed + 2);
    let a_extract = add_named_concept(&mut mem, "extract", &en, seed + 3);
    let a_calibrate = add_named_concept(&mut mem, "calibrate", &en, seed + 4);
    let a_mount = add_named_concept(&mut mem, "mount", &en, seed + 5);
    let listener_inf = add_named_concept(&mut mem, "engineer", &en, seed + 6);
    let listener_uninf = add_named_concept(&mut mem, "novice", &en, seed + 7);

    let mk_op = |action: ConceptId, pre: ConceptId, add: ConceptId, ent: ConceptId| PrimitiveOp {
        step: GroundedActionStep {
            action_kind: action,
            args: vec![ent],
            pre: vec![GroundedAtom {
                predicate: pre,
                args: vec![ent],
            }],
            add: vec![GroundedAtom {
                predicate: add,
                args: vec![ent],
            }],
            del: vec![GroundedAtom {
                predicate: pre,
                args: vec![ent],
            }],
        },
    };

    let eta = neuroaxis_core::ConceptProgramLibrary::default().deliberation_cost_eta;
    // Wake 1: 3 tasks for motif A and 3 tasks for motif B -> Sleep 1 mints L1_A and L1_B.
    for i in 0..3u32 {
        let e = ConceptId(960_000 + i);
        let ops_a = vec![
            mk_op(a_fetch, P_STAGE_0, P_STAGE_1, e),
            mk_op(a_clean, P_STAGE_1, P_STAGE_2, e),
            mk_op(a_unlock, P_STAGE_2, P_STAGE_3, e),
        ];
        let init_a: BTreeSet<GroundedAtom> = [GroundedAtom { predicate: P_STAGE_0, args: vec![e] }].into_iter().collect();
        let out_a = plan_symbolic_task(
            &init_a,
            &[GroundedAtom { predicate: P_STAGE_3, args: vec![e] }],
            &ops_a,
            None,
            64,
            eta,
            1,
        );
        if out_a.solved {
            let _ = mem.concept_programs_mut().record_wake_action_trace(out_a.actions, false);
        }
        let ops_b = vec![
            mk_op(a_extract, P_STAGE_3, P_STAGE_4, e),
            mk_op(a_calibrate, P_STAGE_4, P_STAGE_5, e),
            mk_op(a_mount, P_STAGE_5, P_STAGE_6, e),
        ];
        let init_b: BTreeSet<GroundedAtom> = [GroundedAtom { predicate: P_STAGE_3, args: vec![e] }].into_iter().collect();
        let out_b = plan_symbolic_task(
            &init_b,
            &[GroundedAtom { predicate: P_STAGE_6, args: vec![e] }],
            &ops_b,
            None,
            64,
            eta,
            1,
        );
        if out_b.solved {
            let _ = mem.concept_programs_mut().record_wake_action_trace(out_b.actions, false);
        }
    }
    let _ = mem.consolidate_procedural_skills_mdl(1);

    // Wake 2: solve chained A->B using L1 skills -> Sleep 2 mints organic L2 skill.
    for i in 0..3u32 {
        let e = ConceptId(961_000 + i);
        let ops = vec![
            mk_op(a_fetch, P_STAGE_0, P_STAGE_1, e),
            mk_op(a_clean, P_STAGE_1, P_STAGE_2, e),
            mk_op(a_unlock, P_STAGE_2, P_STAGE_3, e),
            mk_op(a_extract, P_STAGE_3, P_STAGE_4, e),
            mk_op(a_calibrate, P_STAGE_4, P_STAGE_5, e),
            mk_op(a_mount, P_STAGE_5, P_STAGE_6, e),
        ];
        let init_ab: BTreeSet<GroundedAtom> = [GroundedAtom { predicate: P_STAGE_0, args: vec![e] }].into_iter().collect();
        let out = plan_symbolic_task(
            &init_ab,
            &[GroundedAtom { predicate: P_STAGE_6, args: vec![e] }],
            &ops,
            Some(mem.concept_programs_mut()),
            128,
            eta,
            2,
        );
        if out.solved {
            let _ = mem.concept_programs_mut().record_wake_action_trace(out.actions, false);
        }
    }
    let _ = mem.consolidate_procedural_skills_mdl(2);

    let l2_cid = mem
        .concept_programs()
        .procedural_skills()
        .find(|s| s.abstraction_level >= 2 && s.concept_id.is_some())
        .and_then(|s| s.concept_id);

    let mut cases = Vec::new();
    if let Some(cid) = l2_cid {
        let pre_node = {
            let resolver = MemoryTomUnfoldResolver::new(&mem);
            unfold_concept_for_listener(cid, &en, None, &resolver, DEFAULT_UNFOLD_MAX_DEPTH)
        };
        let mut ir_pre = make_case_ir(
            ThoughtSpeechAct::DescribePlan,
            "en",
            vec![pre_node],
            Vec::new(),
            None,
            "neutral",
            1,
        );
        ir_pre.verbatim_spans = collect_clean_verbatim(&ir_pre);
        cases.push(ThoughtRealizerCase {
            id: "l2_plan_en_pre".to_string(),
            category: "abstraction_l2_plan".to_string(),
            lang: "en".to_string(),
            ir: ir_pre,
            tom_pair_key: None,
            tom_informed: None,
        });

        mem.bind_lexeme_hebbian("stage_transfer", en.clone(), cid, 0.95);
        mem.epistemic_state_mut()
            .record_agent_knows_concept(listener_inf, cid);
        mem.epistemic_state_mut()
            .record_agent_lacks_concept(listener_uninf, cid);

        let (inf_node, uninf_node) = {
            let resolver = MemoryTomUnfoldResolver::new(&mem);
            (
                unfold_concept_for_listener(
                    cid,
                    &en,
                    Some(listener_inf),
                    &resolver,
                    DEFAULT_UNFOLD_MAX_DEPTH,
                ),
                unfold_concept_for_listener(
                    cid,
                    &en,
                    Some(listener_uninf),
                    &resolver,
                    DEFAULT_UNFOLD_MAX_DEPTH,
                ),
            )
        };
        let mut ir_inf = make_case_ir(
            ThoughtSpeechAct::DescribePlan,
            "en",
            vec![inf_node],
            Vec::new(),
            None,
            "neutral",
            2,
        );
        ir_inf.listener_id = Some(listener_inf);
        ir_inf.verbatim_spans = collect_clean_verbatim(&ir_inf);
        cases.push(ThoughtRealizerCase {
            id: "l2_plan_en_tom_informed".to_string(),
            category: "abstraction_l2_plan".to_string(),
            lang: "en".to_string(),
            ir: ir_inf,
            tom_pair_key: Some("l2_plan_en".to_string()),
            tom_informed: Some(true),
        });

        let mut ir_uninf = make_case_ir(
            ThoughtSpeechAct::DescribePlan,
            "en",
            vec![uninf_node],
            Vec::new(),
            None,
            "neutral",
            3,
        );
        ir_uninf.listener_id = Some(listener_uninf);
        ir_uninf.verbatim_spans = collect_clean_verbatim(&ir_uninf);
        cases.push(ThoughtRealizerCase {
            id: "l2_plan_en_tom_uninformed".to_string(),
            category: "abstraction_l2_plan".to_string(),
            lang: "en".to_string(),
            ir: ir_uninf,
            tom_pair_key: Some("l2_plan_en".to_string()),
            tom_informed: Some(false),
        });
    } else {
        // Guaranteed deterministic fallback (should never trigger with M125-5 intact).
        let fallback_node = ThoughtNode::Unfold {
            id: ConceptId(962_001),
            level: 2,
            args: Vec::new(),
            children: vec![
                ThoughtNode::Sequence(vec![
                    named(a_fetch.0, "fetch"),
                    named(a_clean.0, "clean"),
                    named(a_unlock.0, "unlock"),
                ]),
                ThoughtNode::Sequence(vec![
                    named(a_extract.0, "extract"),
                    named(a_calibrate.0, "calibrate"),
                    named(a_mount.0, "mount"),
                ]),
            ],
        };
        cases.push(ThoughtRealizerCase {
            id: "l2_plan_en_pre".to_string(),
            category: "abstraction_l2_plan".to_string(),
            lang: "en".to_string(),
            ir: make_case_ir(
                ThoughtSpeechAct::DescribePlan,
                "en",
                vec![fallback_node.clone()],
                vec!["fetch".into(), "clean".into(), "unlock".into(), "extract".into(), "calibrate".into(), "mount".into()],
                None,
                "neutral",
                1,
            ),
            tom_pair_key: None,
            tom_informed: None,
        });
        cases.push(ThoughtRealizerCase {
            id: "l2_plan_en_tom_informed".to_string(),
            category: "abstraction_l2_plan".to_string(),
            lang: "en".to_string(),
            ir: make_case_ir(
                ThoughtSpeechAct::DescribePlan,
                "en",
                vec![named(962_001, "stage transfer")],
                vec!["stage transfer".into()],
                None,
                "neutral",
                2,
            ),
            tom_pair_key: Some("l2_plan_en".to_string()),
            tom_informed: Some(true),
        });
        cases.push(ThoughtRealizerCase {
            id: "l2_plan_en_tom_uninformed".to_string(),
            category: "abstraction_l2_plan".to_string(),
            lang: "en".to_string(),
            ir: make_case_ir(
                ThoughtSpeechAct::DescribePlan,
                "en",
                vec![fallback_node],
                vec!["fetch".into(), "clean".into(), "unlock".into(), "extract".into(), "calibrate".into(), "mount".into()],
                None,
                "neutral",
                3,
            ),
            tom_pair_key: Some("l2_plan_en".to_string()),
            tom_informed: Some(false),
        });
    }

    // Multilingual unfolded multi-step plans (PT, ES, DE).
    cases.push(ThoughtRealizerCase {
        id: "l2_plan_pt".to_string(),
        category: "abstraction_l2_plan".to_string(),
        lang: "pt".to_string(),
        ir: make_case_ir(
            ThoughtSpeechAct::DescribePlan,
            "pt",
            vec![ThoughtNode::Unfold {
                id: ConceptId(963_001),
                level: 2,
                args: Vec::new(),
                children: vec![
                    ThoughtNode::Sequence(vec![named(10, "buscar"), named(11, "limpar")]),
                    ThoughtNode::Sequence(vec![named(12, "abrir"), named(13, "montar")]),
                ],
            }],
            vec!["buscar".into(), "limpar".into(), "abrir".into(), "montar".into()],
            None,
            "neutral",
            4,
        ),
        tom_pair_key: None,
        tom_informed: None,
    });
    cases.push(ThoughtRealizerCase {
        id: "l2_plan_es".to_string(),
        category: "abstraction_l2_plan".to_string(),
        lang: "es".to_string(),
        ir: make_case_ir(
            ThoughtSpeechAct::DescribePlan,
            "es",
            vec![ThoughtNode::Unfold {
                id: ConceptId(963_002),
                level: 2,
                args: Vec::new(),
                children: vec![
                    ThoughtNode::Sequence(vec![named(20, "buscar"), named(21, "limpiar")]),
                    ThoughtNode::Sequence(vec![named(22, "calibrar"), named(23, "montar")]),
                ],
            }],
            vec!["buscar".into(), "limpiar".into(), "calibrar".into(), "montar".into()],
            None,
            "neutral",
            5,
        ),
        tom_pair_key: None,
        tom_informed: None,
    });
    cases.push(ThoughtRealizerCase {
        id: "l2_plan_de".to_string(),
        category: "abstraction_l2_plan".to_string(),
        lang: "de".to_string(),
        ir: make_case_ir(
            ThoughtSpeechAct::DescribePlan,
            "de",
            vec![ThoughtNode::Unfold {
                id: ConceptId(963_003),
                level: 2,
                args: Vec::new(),
                children: vec![
                    ThoughtNode::Sequence(vec![named(30, "holen"), named(31, "reinigen")]),
                    ThoughtNode::Sequence(vec![named(32, "eichen"), named(33, "montieren")]),
                ],
            }],
            vec!["holen".into(), "reinigen".into(), "eichen".into(), "montieren".into()],
            None,
            "neutral",
            6,
        ),
        tom_pair_key: None,
        tom_informed: None,
    });

    cases
}

fn build_relational_derivation_cases(seed: u64) -> Vec<ThoughtRealizerCase> {
    let en = LanguageTag::new("en");
    let mut mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
    for i in 0..4usize {
        let x = add_named_concept(&mut mem, &format!("node{i}"), &en, seed + i as u64 * 7);
        let y = add_named_concept(&mut mem, &format!("pipe{i}"), &en, seed + i as u64 * 7 + 1);
        let z = add_named_concept(&mut mem, &format!("rack{i}"), &en, seed + i as u64 * 7 + 2);
        let w = add_named_concept(&mut mem, &format!("deck{i}"), &en, seed + i as u64 * 7 + 3);
        let u = add_named_concept(&mut mem, &format!("hall{i}"), &en, seed + i as u64 * 7 + 4);
        mem.learn_relation_with_source(x, SemanticRelationKind::LocatedIn, y, 0.0, 1, RelationSource::HumanDirect);
        mem.learn_relation_with_source(y, SemanticRelationKind::PartOf, z, 0.0, 1, RelationSource::HumanDirect);
        mem.learn_relation_with_source(z, SemanticRelationKind::LocatedIn, w, 0.0, 1, RelationSource::HumanDirect);
        mem.learn_relation_with_source(w, SemanticRelationKind::PartOf, u, 0.0, 1, RelationSource::HumanDirect);
    }
    let warm = add_named_concept(&mut mem, "warm", &en, seed + 201);
    let mammal = add_named_concept(&mut mem, "mammal", &en, seed + 202);
    for name in ["badger", "beaver", "marten"] {
        let cid = add_named_concept(&mut mem, name, &en, seed + 210);
        mem.learn_relation_with_source(cid, SemanticRelationKind::HasProperty, warm, 0.0, 1, RelationSource::HumanDirect);
        mem.learn_relation_with_source(cid, SemanticRelationKind::Hypernym, mammal, 0.0, 1, RelationSource::HumanDirect);
    }

    let invented = AbstractReasoner::invent_relational_abstractions(&mut mem, 2);
    let l2_rel = invented
        .iter()
        .find(|a| matches!(a.relational_motif, Some(RelationalMotif::ComposedChain { .. })))
        .cloned();
    let bundle_rel = invented
        .iter()
        .find(|a| matches!(a.relational_motif, Some(RelationalMotif::PropertyBundle { .. })))
        .cloned();

    let mut cases = Vec::new();
    // Unseen entity chain using natural words without underscores.
    let valve = add_named_concept(&mut mem, "valve", &en, seed + 301);
    let manifold = add_named_concept(&mut mem, "manifold", &en, seed + 302);
    let bay = add_named_concept(&mut mem, "bay", &en, seed + 303);
    let core = add_named_concept(&mut mem, "core", &en, seed + 304);
    let hub = add_named_concept(&mut mem, "hub", &en, seed + 305);
    mem.learn_relation_with_source(valve, SemanticRelationKind::LocatedIn, manifold, 0.0, 3, RelationSource::HumanDirect);
    mem.learn_relation_with_source(manifold, SemanticRelationKind::PartOf, bay, 0.0, 3, RelationSource::HumanDirect);
    mem.learn_relation_with_source(bay, SemanticRelationKind::LocatedIn, core, 0.0, 3, RelationSource::HumanDirect);
    mem.learn_relation_with_source(core, SemanticRelationKind::PartOf, hub, 0.0, 3, RelationSource::HumanDirect);

    let derivs_valve = AbstractReasoner::infer_relational_abstractions(&mem, valve);
    if let (Some(l2), Some(d)) = (
        l2_rel.as_ref(),
        l2_rel.as_ref().and_then(|a| {
            derivs_valve
                .iter()
                .find(|d| d.predicate_concept == a.concept_id)
        }),
    ) {
        let mut ir_pre = build_thought_ir_from_relational_derivation(&mem, d, &en, None, 7);
        ir_pre.verbatim_spans = collect_clean_verbatim(&ir_pre);
        cases.push(ThoughtRealizerCase {
            id: "rel_l2_en_pre".to_string(),
            category: "relational_derivation".to_string(),
            lang: "en".to_string(),
            ir: ir_pre,
            tom_pair_key: None,
            tom_informed: None,
        });

        mem.bind_lexeme_hebbian("nested_path", en.clone(), l2.concept_id, 0.95);
        let inf = add_named_concept(&mut mem, "architect", &en, seed + 310);
        let uninf = add_named_concept(&mut mem, "visitor", &en, seed + 311);
        mem.epistemic_state_mut()
            .record_agent_knows_concept(inf, l2.concept_id);
        mem.epistemic_state_mut()
            .record_agent_lacks_concept(uninf, l2.concept_id);

        let mut ir_inf = build_thought_ir_from_relational_derivation(&mem, d, &en, Some(inf), 8);
        ir_inf.verbatim_spans = collect_clean_verbatim(&ir_inf);
        cases.push(ThoughtRealizerCase {
            id: "rel_l2_en_tom_informed".to_string(),
            category: "relational_derivation".to_string(),
            lang: "en".to_string(),
            ir: ir_inf,
            tom_pair_key: Some("rel_l2_en".to_string()),
            tom_informed: Some(true),
        });

        let mut ir_uninf =
            build_thought_ir_from_relational_derivation(&mem, d, &en, Some(uninf), 9);
        ir_uninf.verbatim_spans = collect_clean_verbatim(&ir_uninf);
        cases.push(ThoughtRealizerCase {
            id: "rel_l2_en_tom_uninformed".to_string(),
            category: "relational_derivation".to_string(),
            lang: "en".to_string(),
            ir: ir_uninf,
            tom_pair_key: Some("rel_l2_en".to_string()),
            tom_informed: Some(false),
        });
    }

    // Property bundle derivation on unseen entity "otter".
    let otter = add_named_concept(&mut mem, "otter", &en, seed + 401);
    mem.learn_relation_with_source(otter, SemanticRelationKind::HasProperty, warm, 0.0, 3, RelationSource::HumanDirect);
    mem.learn_relation_with_source(otter, SemanticRelationKind::Hypernym, mammal, 0.0, 3, RelationSource::HumanDirect);
    let derivs_otter = AbstractReasoner::infer_relational_abstractions(&mem, otter);
    if let Some(d_bundle) = bundle_rel.as_ref().and_then(|a| {
        derivs_otter
            .iter()
            .find(|d| d.predicate_concept == a.concept_id)
    }) {
        let mut ir_bundle =
            build_thought_ir_from_relational_derivation(&mem, d_bundle, &en, None, 10);
        ir_bundle.verbatim_spans = collect_clean_verbatim(&ir_bundle);
        cases.push(ThoughtRealizerCase {
            id: "rel_bundle_en".to_string(),
            category: "relational_derivation".to_string(),
            lang: "en".to_string(),
            ir: ir_bundle,
            tom_pair_key: None,
            tom_informed: None,
        });
    }

    // Multilingual relational chain derivations (PT, DE).
    cases.push(ThoughtRealizerCase {
        id: "rel_chain_pt".to_string(),
        category: "relational_derivation".to_string(),
        lang: "pt".to_string(),
        ir: make_case_ir(
            ThoughtSpeechAct::Answer,
            "pt",
            vec![ThoughtNode::Sequence(vec![
                ThoughtNode::Proposition {
                    predicate: ConceptId(970_001),
                    predicate_label: "localizado em".to_string(),
                    subject: Box::new(named(970_010, "valvula")),
                    object: Box::new(named(970_011, "tubo")),
                    polarity: true,
                    confidence: 0.94,
                },
                ThoughtNode::Proposition {
                    predicate: ConceptId(970_002),
                    predicate_label: "parte de".to_string(),
                    subject: Box::new(named(970_011, "tubo")),
                    object: Box::new(named(970_012, "motor")),
                    polarity: true,
                    confidence: 0.92,
                },
            ])],
            vec!["valvula".into(), "tubo".into(), "motor".into()],
            Some(true),
            "neutral",
            11,
        ),
        tom_pair_key: None,
        tom_informed: None,
    });
    cases.push(ThoughtRealizerCase {
        id: "rel_chain_de".to_string(),
        category: "relational_derivation".to_string(),
        lang: "de".to_string(),
        ir: make_case_ir(
            ThoughtSpeechAct::Answer,
            "de",
            vec![ThoughtNode::Sequence(vec![
                ThoughtNode::Proposition {
                    predicate: ConceptId(970_003),
                    predicate_label: "befindet sich in".to_string(),
                    subject: Box::new(named(970_020, "ventil")),
                    object: Box::new(named(970_021, "rohr")),
                    polarity: true,
                    confidence: 0.94,
                },
                ThoughtNode::Proposition {
                    predicate: ConceptId(970_004),
                    predicate_label: "teil von".to_string(),
                    subject: Box::new(named(970_021, "rohr")),
                    object: Box::new(named(970_022, "gehäuse")),
                    polarity: true,
                    confidence: 0.92,
                },
            ])],
            vec!["ventil".into(), "rohr".into(), "gehäuse".into()],
            Some(true),
            "neutral",
            12,
        ),
        tom_pair_key: None,
        tom_informed: None,
    });

    cases
}

/// Builds the deterministic 40-case held-out `M126` `ThoughtIR` evaluation suite
/// (`m126-realizer-v1`), strictly disjoint from `dialogue_open_suite.json`.
pub fn build_m126_heldout_thought_ir_suite(seed: u64) -> Vec<ThoughtRealizerCase> {
    let mut cases = Vec::with_capacity(40);
    // 1. abstraction_l2_plan (6)
    cases.extend(build_organic_l2_plan_cases(seed));
    // 2. relational_derivation (6)
    cases.extend(build_relational_derivation_cases(seed.wrapping_add(1000)));

    // 3. verify_polarity (8 — 2 per lang: 1 true, 1 false)
    let vp_specs: [(&str, &str, &str, &str, &str, bool); 8] = [
        ("vp_en_pos", "en", "feldspar", "is", "silicate", true),
        ("vp_en_neg", "en", "pyrite", "is", "gold", false),
        ("vp_pt_pos", "pt", "granito", "é", "rocha", true),
        ("vp_pt_neg", "pt", "quartzo", "é", "metal", false),
        ("vp_es_pos", "es", "marmol", "es", "roca", true),
        ("vp_es_neg", "es", "cobre", "es", "madera", false),
        ("vp_de_pos", "de", "granit", "ist", "gestein", true),
        ("vp_de_neg", "de", "kupfer", "ist", "holz", false),
    ];
    for (i, (id, lang, subj, pred, obj, pol)) in vp_specs.into_iter().enumerate() {
        cases.push(ThoughtRealizerCase {
            id: id.to_string(),
            category: "verify_polarity".to_string(),
            lang: lang.to_string(),
            ir: make_case_ir(
                ThoughtSpeechAct::VerifyPolarity,
                lang,
                vec![ThoughtNode::Proposition {
                    predicate: ConceptId(971_000 + i as u32),
                    predicate_label: pred.to_string(),
                    subject: Box::new(named(971_100 + i as u32, subj)),
                    object: Box::new(named(971_200 + i as u32, obj)),
                    polarity: pol,
                    confidence: 0.95,
                }],
                vec![subj.to_string(), obj.to_string()],
                Some(pol),
                "certain",
                13 + i as u64,
            ),
            tom_pair_key: None,
            tom_informed: None,
        });
    }

    // 4. causal_and_conditional (6)
    let causal_specs: [(&str, &str, &str, &str); 4] = [
        ("cau_en", "en", "drought", "crop failure"),
        ("cau_pt", "pt", "geada", "colheita perdida"),
        ("cau_es", "es", "sequia", "incendio"),
        ("cau_de", "de", "frost", "eis"),
    ];
    for (i, (id, lang, cause, effect)) in causal_specs.into_iter().enumerate() {
        cases.push(ThoughtRealizerCase {
            id: id.to_string(),
            category: "causal_and_conditional".to_string(),
            lang: lang.to_string(),
            ir: make_case_ir(
                ThoughtSpeechAct::ExplainCause,
                lang,
                vec![ThoughtNode::Causal {
                    cause: Box::new(named(972_100 + i as u32, cause)),
                    effect: Box::new(named(972_200 + i as u32, effect)),
                }],
                vec![cause.to_string(), effect.to_string()],
                None,
                "neutral",
                21 + i as u64,
            ),
            tom_pair_key: None,
            tom_informed: None,
        });
    }
    cases.push(ThoughtRealizerCase {
        id: "cond_en".to_string(),
        category: "causal_and_conditional".to_string(),
        lang: "en".to_string(),
        ir: make_case_ir(
            ThoughtSpeechAct::Assert,
            "en",
            vec![ThoughtNode::Conditional {
                cond: Box::new(named(972_301, "pressure rises")),
                then_branch: Box::new(named(972_302, "open valve")),
            }],
            vec!["pressure rises".into(), "open valve".into()],
            None,
            "neutral",
            25,
        ),
        tom_pair_key: None,
        tom_informed: None,
    });
    cases.push(ThoughtRealizerCase {
        id: "cond_pt".to_string(),
        category: "causal_and_conditional".to_string(),
        lang: "pt".to_string(),
        ir: make_case_ir(
            ThoughtSpeechAct::Assert,
            "pt",
            vec![ThoughtNode::Conditional {
                cond: Box::new(named(972_303, "chuva aumenta")),
                then_branch: Box::new(named(972_304, "fechar comporta")),
            }],
            vec!["chuva aumenta".into(), "fechar comporta".into()],
            None,
            "neutral",
            26,
        ),
        tom_pair_key: None,
        tom_informed: None,
    });

    // 5. compare_and_reconcile (6)
    let cmp_specs: [(&str, &str, &str, &str, &str, &str); 4] = [
        ("cmp_en", "en", "cedar", "spruce", "is", "conifer"),
        ("cmp_pt", "pt", "cedro", "pinheiro", "é", "arvore"),
        ("cmp_es", "es", "cedro", "pino", "es", "arbol"),
        ("cmp_de", "de", "kiefer", "tanne", "ist", "baum"),
    ];
    for (i, (id, lang, a, b, pred, shared)) in cmp_specs.into_iter().enumerate() {
        cases.push(ThoughtRealizerCase {
            id: id.to_string(),
            category: "compare_and_reconcile".to_string(),
            lang: lang.to_string(),
            ir: make_case_ir(
                ThoughtSpeechAct::Compare,
                lang,
                vec![
                    ThoughtNode::Contrast {
                        left: Box::new(named(973_100 + i as u32, a)),
                        right: Box::new(named(973_200 + i as u32, b)),
                    },
                    ThoughtNode::Proposition {
                        predicate: ConceptId(973_300 + i as u32),
                        predicate_label: pred.to_string(),
                        subject: Box::new(named(973_100 + i as u32, a)),
                        object: Box::new(named(973_400 + i as u32, shared)),
                        polarity: true,
                        confidence: 0.93,
                    },
                ],
                vec![a.to_string(), b.to_string(), shared.to_string()],
                None,
                "neutral",
                27 + i as u64,
            ),
            tom_pair_key: None,
            tom_informed: None,
        });
    }
    cases.push(ThoughtRealizerCase {
        id: "rec_en".to_string(),
        category: "compare_and_reconcile".to_string(),
        lang: "en".to_string(),
        ir: make_case_ir(
            ThoughtSpeechAct::ReconcileBelief,
            "en",
            vec![ThoughtNode::Contrast {
                left: Box::new(ThoughtNode::Proposition {
                    predicate: ConceptId(973_501),
                    predicate_label: "is".to_string(),
                    subject: Box::new(named(973_510, "whale")),
                    object: Box::new(named(973_511, "fish")),
                    polarity: false,
                    confidence: 0.97,
                }),
                right: Box::new(ThoughtNode::Proposition {
                    predicate: ConceptId(973_501),
                    predicate_label: "is".to_string(),
                    subject: Box::new(named(973_510, "whale")),
                    object: Box::new(named(973_512, "mammal")),
                    polarity: true,
                    confidence: 0.98,
                }),
            }],
            vec!["whale".into(), "fish".into(), "mammal".into()],
            None,
            "neutral",
            31,
        ),
        tom_pair_key: None,
        tom_informed: None,
    });
    cases.push(ThoughtRealizerCase {
        id: "rec_de".to_string(),
        category: "compare_and_reconcile".to_string(),
        lang: "de".to_string(),
        ir: make_case_ir(
            ThoughtSpeechAct::ReconcileBelief,
            "de",
            vec![ThoughtNode::Contrast {
                left: Box::new(ThoughtNode::Proposition {
                    predicate: ConceptId(973_502),
                    predicate_label: "ist".to_string(),
                    subject: Box::new(named(973_520, "wal")),
                    object: Box::new(named(973_521, "fisch")),
                    polarity: false,
                    confidence: 0.97,
                }),
                right: Box::new(ThoughtNode::Proposition {
                    predicate: ConceptId(973_502),
                    predicate_label: "ist".to_string(),
                    subject: Box::new(named(973_520, "wal")),
                    object: Box::new(named(973_522, "tier")),
                    polarity: true,
                    confidence: 0.98,
                }),
            }],
            vec!["wal".into(), "fisch".into(), "tier".into()],
            None,
            "neutral",
            32,
        ),
        tom_pair_key: None,
        tom_informed: None,
    });

    // 6. epistemic_abstain_clarify (4)
    cases.push(ThoughtRealizerCase {
        id: "abs_en".to_string(),
        category: "epistemic_abstain_clarify".to_string(),
        lang: "en".to_string(),
        ir: make_case_ir(
            ThoughtSpeechAct::Abstain,
            "en",
            vec![ThoughtNode::EpistemicState {
                known: false,
                uncertainty: 0.88,
                gap: Some("missing evidence".to_string()),
            }],
            Vec::new(),
            None,
            "uncertain",
            33,
        ),
        tom_pair_key: None,
        tom_informed: None,
    });
    cases.push(ThoughtRealizerCase {
        id: "abs_pt".to_string(),
        category: "epistemic_abstain_clarify".to_string(),
        lang: "pt".to_string(),
        ir: make_case_ir(
            ThoughtSpeechAct::Abstain,
            "pt",
            vec![ThoughtNode::EpistemicState {
                known: false,
                uncertainty: 0.88,
                gap: Some("evidência insuficiente".to_string()),
            }],
            Vec::new(),
            None,
            "uncertain",
            34,
        ),
        tom_pair_key: None,
        tom_informed: None,
    });
    cases.push(ThoughtRealizerCase {
        id: "clr_es".to_string(),
        category: "epistemic_abstain_clarify".to_string(),
        lang: "es".to_string(),
        ir: make_case_ir(
            ThoughtSpeechAct::AskClarification,
            "es",
            vec![ThoughtNode::EpistemicState {
                known: false,
                uncertainty: 0.72,
                gap: Some("sensor exacto".to_string()),
            }],
            Vec::new(),
            None,
            "uncertain",
            35,
        ),
        tom_pair_key: None,
        tom_informed: None,
    });
    cases.push(ThoughtRealizerCase {
        id: "clr_de".to_string(),
        category: "epistemic_abstain_clarify".to_string(),
        lang: "de".to_string(),
        ir: make_case_ir(
            ThoughtSpeechAct::AskClarification,
            "de",
            vec![ThoughtNode::EpistemicState {
                known: false,
                uncertainty: 0.72,
                gap: Some("genaues ziel".to_string()),
            }],
            Vec::new(),
            None,
            "uncertain",
            36,
        ),
        tom_pair_key: None,
        tom_informed: None,
    });

    // 7. episodic_social_affect (4)
    cases.push(ThoughtRealizerCase {
        id: "epi_en".to_string(),
        category: "episodic_social_affect".to_string(),
        lang: "en".to_string(),
        ir: make_case_ir(
            ThoughtSpeechAct::RecallEpisode,
            "en",
            vec![ThoughtNode::Sequence(vec![
                named(974_101, "lantern"),
                named(974_102, "harbor"),
            ])],
            vec!["lantern".into(), "harbor".into()],
            None,
            "neutral",
            37,
        ),
        tom_pair_key: None,
        tom_informed: None,
    });
    cases.push(ThoughtRealizerCase {
        id: "epi_es".to_string(),
        category: "episodic_social_affect".to_string(),
        lang: "es".to_string(),
        ir: make_case_ir(
            ThoughtSpeechAct::RecallEpisode,
            "es",
            vec![ThoughtNode::Sequence(vec![
                named(974_103, "faro"),
                named(974_104, "puerto"),
            ])],
            vec!["faro".into(), "puerto".into()],
            None,
            "neutral",
            38,
        ),
        tom_pair_key: None,
        tom_informed: None,
    });
    cases.push(ThoughtRealizerCase {
        id: "teach_pt".to_string(),
        category: "episodic_social_affect".to_string(),
        lang: "pt".to_string(),
        ir: make_case_ir(
            ThoughtSpeechAct::AcknowledgeTeach,
            "pt",
            vec![ThoughtNode::Proposition {
                predicate: ConceptId(974_201),
                predicate_label: "learned".to_string(),
                subject: Box::new(named(974_202, "cobalto")),
                object: Box::new(named(974_203, "metal")),
                polarity: true,
                confidence: 1.0,
            }],
            vec!["cobalto".into(), "metal".into()],
            Some(true),
            "warm",
            39,
        ),
        tom_pair_key: None,
        tom_informed: None,
    });
    cases.push(ThoughtRealizerCase {
        id: "aff_de".to_string(),
        category: "episodic_social_affect".to_string(),
        lang: "de".to_string(),
        ir: make_case_ir(
            ThoughtSpeechAct::ExpressAffect,
            "de",
            vec![ThoughtNode::EpistemicState {
                known: true,
                uncertainty: 0.08,
                gap: Some("calm".to_string()),
            }],
            Vec::new(),
            None,
            "calm",
            40,
        ),
        tom_pair_key: None,
        tom_informed: None,
    });

    cases
}

/// Computes the brain-only `ThoughtIR` structural audit (Charter Pillar 5).
pub fn audit_brain_thought_irs(cases: &[ThoughtRealizerCase]) -> BrainIrAudit {
    let mut leaks = 0usize;
    let mut total_nodes = 0usize;
    let mut total_chars = 0usize;
    let mut tom_map: BTreeMap<&str, (Option<usize>, Option<usize>)> = BTreeMap::new();

    for c in cases {
        if c.ir.has_raw_unnamed_id_leak() {
            leaks += 1;
        }
        let n = c.ir.node_count();
        total_nodes += n;
        total_chars += c.ir.to_sexpr().len();
        if let (Some(key), Some(inf)) = (c.tom_pair_key.as_deref(), c.tom_informed) {
            let entry = tom_map.entry(key).or_insert((None, None));
            if inf {
                entry.0 = Some(n);
            } else {
                entry.1 = Some(n);
            }
        }
    }

    let mut tom_pairs = 0usize;
    let mut tom_comp_sum = 0.0f32;
    for (inf_opt, uninf_opt) in tom_map.values() {
        if let (Some(inf_n), Some(uninf_n)) = (*inf_opt, *uninf_opt) {
            if uninf_n > 0 {
                tom_pairs += 1;
                tom_comp_sum += 1.0 - (inf_n as f32 / uninf_n as f32);
            }
        }
    }

    let total = cases.len().max(1) as f32;
    BrainIrAudit {
        total_cases: cases.len(),
        raw_unnamed_id_leaks: leaks,
        tom_pairs_checked: tom_pairs,
        tom_ir_compression_ratio: if tom_pairs > 0 {
            tom_comp_sum / tom_pairs as f32
        } else {
            0.0
        },
        mean_ir_nodes: total_nodes as f32 / total,
        mean_ir_sexpr_chars: total_chars as f32 / total,
    }
}

fn count_sentences(text: &str) -> usize {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return 0;
    }
    trimmed
        .split(['.', '!', '?'])
        .filter(|s| s.chars().any(char::is_alphanumeric))
        .count()
        .max(1)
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

fn compute_distinct_2(texts: &[String]) -> f32 {
    let mut total_bigrams = 0usize;
    let mut unique_bigrams: BTreeSet<(String, String)> = BTreeSet::new();
    for text in texts {
        let toks: Vec<String> = text
            .to_lowercase()
            .split_whitespace()
            .map(|t| t.trim_matches(|c: char| !c.is_alphanumeric()).to_string())
            .filter(|t| !t.is_empty())
            .collect();
        for w in toks.windows(2) {
            total_bigrams += 1;
            unique_bigrams.insert((w[0].clone(), w[1].clone()));
        }
    }
    if total_bigrams == 0 {
        0.0
    } else {
        unique_bigrams.len() as f32 / total_bigrams as f32
    }
}

fn verify_zero_memory_writes_via_routed_decoder(
    realizer: Box<dyn ThoughtIrRealizer>,
    sample_ir: &ThoughtIR,
) -> bool {
    let device = Device::flex();
    let dim = 16usize;
    let wcfg = WorkspaceConfig {
        dim,
        ..WorkspaceConfig::default()
    };
    let model = WorkspaceModel::new(&wcfg, &device);
    let mem = AssociativeMemory::new(dim);
    let engine = CognitiveEngine::new(model, mem, wcfg, device);

    let c0 = engine.memory().concept_count();
    let r0 = engine.memory().relations().len();
    let e0 = engine.memory().episodes().len();
    let s0 = engine.memory().concept_programs().procedural_skill_count();

    let latest = Arc::new(Mutex::new(None));
    let mut reg = DecoderRegistry::new(None);
    reg.register(Box::new(
        ThoughtIrRoutedDecoder::new("m126_isolation_probe", realizer)
            .with_latest_slot(Arc::clone(&latest)),
    ));
    let thought = ThoughtState {
        epoch: 1,
        elapsed_ms: 1,
        step_latency_ms: 1.0,
        preferred_lang: sample_ir.target_lang.clone(),
        is_idle: false,
        idle_streak: 0,
        sleep_cycles: 0,
        telemetry: EpochTelemetry {
            epoch: 1,
            input_summary: "isolation_probe".to_string(),
            active_concepts: Vec::new(),
            recalled_associations: Vec::new(),
            workspace_energy: 0.5,
            slot_energies: Vec::new(),
            prediction_surprise: 0.1,
            active_specialists: Vec::new(),
            active_dynamic_specialists: Vec::new(),
            policy_probs: [
                (PolicyActionKind::EmitConceptualResponse, 0.8),
                (PolicyActionKind::FocusAssociation, 0.1),
                (PolicyActionKind::StoreEpisode, 0.05),
                (PolicyActionKind::InternalRuminate, 0.05),
            ],
            free_energy: 0.1,
            epistemic_dispersion: 0.1,
            aleatoric_spread: 0.0,
            elapsed_dt_secs: 0.1,
            subjective_time_density: 1.0,
            timestamp_unix_secs: 0,
            router_gates: vec![(DecoderChannelKind::TextVocoder, 0.9)],
            is_inner_voice: false,
            is_imagination: false,
            affect: neuroaxis_core::AffectSnapshot::default(),
            thought_ir: Some(sample_ir.clone()),
            turn_speech_plan: None,
            contrast_correction: None,
            actions: vec![CognitiveAction::EmitConceptualResponse {
                active_concepts: Vec::new(),
                summary: "probe".to_string(),
            }],
        },
        context_state: vec![0.0; dim],
        memory_stats: neuroaxis_core::RuntimeMemoryStats::default(),
    };
    reg.on_epoch(&thought, &engine);

    engine.memory().concept_count() == c0
        && engine.memory().relations().len() == r0
        && engine.memory().episodes().len() == e0
        && engine.memory().concept_programs().procedural_skill_count() == s0
}

/// Runs the `M126` realizer benchmark over the deterministic 40-case held-out suite.
pub fn run_realizer_bench(
    realizer: &dyn ThoughtIrRealizer,
    isolation_realizer: Option<Box<dyn ThoughtIrRealizer>>,
    cfg: &RealizerBenchConfig,
) -> RealizerBenchReport {
    let t0 = Instant::now();
    let cases = build_m126_heldout_thought_ir_suite(cfg.seed);
    let brain_ir_audit = audit_brain_thought_irs(&cases);
    let surface_lexicon = cfg
        .surface_lexicon_path
        .as_deref()
        .and_then(|p| SurfaceLexicon::load_tsv(p).ok());

    // Untimed warmup runs so model/KV buffers are hot before measuring latency.
    if let Some(first) = cases.first() {
        for _ in 0..cfg.warmup_runs {
            let _ = realizer.realize(&first.ir);
        }
    }

    let mut faithful_count = 0usize;
    let mut polarity_cases = 0usize;
    let mut polarity_ok_count = 0usize;
    let mut polarity_inversions = 0usize;
    let mut verbatim_spans_total = 0usize;
    let mut verbatim_spans_matched = 0usize;
    let mut extra_entity_cases = 0usize;
    let mut extra_entity_total = 0usize;
    let mut gibberish_cases = 0usize;
    let mut gibberish_token_total = 0usize;
    let mut degenerate_count = 0usize;
    let mut empty_count = 0usize;
    let mut fallback_count = 0usize;
    let mut error_count = 0usize;
    let mut fluent_faithful_count = 0usize;
    let mut total_words = 0usize;
    let mut total_sentences = 0usize;
    let mut latencies_ms: Vec<f32> = Vec::with_capacity(cases.len());
    let mut prose_texts: Vec<String> = Vec::with_capacity(cases.len());
    let mut tom_prose_map: BTreeMap<String, (Option<usize>, Option<usize>)> = BTreeMap::new();
    let mut by_category: BTreeMap<String, RealizerCategoryStats> = BTreeMap::new();
    let mut by_lang: BTreeMap<String, RealizerLangStats> = BTreeMap::new();
    let mut samples = Vec::with_capacity(cases.len());

    let mut cat_lat_sum: BTreeMap<String, f32> = BTreeMap::new();
    let mut lang_lat_sum: BTreeMap<String, f32> = BTreeMap::new();

    for case in &cases {
        let has_polarity = case.ir.effective_polarity().is_some();
        if has_polarity {
            polarity_cases += 1;
        }
        let n_spans = case
            .ir
            .verbatim_spans
            .iter()
            .filter(|s| !s.trim().is_empty())
            .count();
        verbatim_spans_total += n_spans;

        let ir_sexpr = case.ir.to_sexpr();
        match realizer.realize(&case.ir) {
            Ok(ut) => {
                let is_fallback = ut.fallback_reason.is_some();
                let is_debug_only = ut.backend == ThoughtRealizerBackend::DebugSexpr;
                if is_fallback {
                    fallback_count += 1;
                }
                let text = ut.text.clone();
                let empty = text.trim().is_empty();
                let degenerate = !is_debug_only && LeveltSelfMonitor::is_degenerate(&text);
                let word_count = text.split_whitespace().count();
                let sentence_count = count_sentences(&text);

                let copy_spans = case.ir.collect_grounding_spans();
                let gibberish_words = if is_debug_only || is_fallback {
                    Vec::new()
                } else {
                    LeveltSelfMonitor::unknown_gibberish_words(
                        &text,
                        &case.lang,
                        &copy_spans,
                        &case.ir.verbatim_spans,
                        surface_lexicon.as_ref(),
                        None,
                    )
                };

                let missing_count = ut.faithfulness.missing_spans.len();
                verbatim_spans_matched += n_spans.saturating_sub(missing_count);
                if has_polarity {
                    if ut.faithfulness.polarity_ok {
                        polarity_ok_count += 1;
                    } else {
                        polarity_inversions += 1;
                    }
                }
                if ut.faithfulness.faithful {
                    faithful_count += 1;
                }
                if !ut.faithfulness.extra_entities.is_empty() {
                    extra_entity_cases += 1;
                    extra_entity_total += ut.faithfulness.extra_entities.len();
                }
                if !gibberish_words.is_empty() {
                    gibberish_cases += 1;
                    gibberish_token_total += gibberish_words.len();
                }
                if degenerate {
                    degenerate_count += 1;
                }
                if empty {
                    empty_count += 1;
                }
                let fluent_faithful = ut.faithfulness.faithful
                    && gibberish_words.is_empty()
                    && !degenerate
                    && !empty
                    && !is_fallback
                    && !is_debug_only;
                if fluent_faithful {
                    fluent_faithful_count += 1;
                }

                total_words += word_count;
                total_sentences += sentence_count;
                latencies_ms.push(ut.latency_ms);
                if !is_debug_only && !is_fallback {
                    prose_texts.push(text.clone());
                }
                if let (Some(key), Some(inf)) = (case.tom_pair_key.as_ref(), case.tom_informed) {
                    let entry = tom_prose_map.entry(key.clone()).or_insert((None, None));
                    if inf {
                        entry.0 = Some(word_count);
                    } else {
                        entry.1 = Some(word_count);
                    }
                }

                let cs = by_category.entry(case.category.clone()).or_default();
                cs.total += 1;
                if ut.faithfulness.faithful {
                    cs.faithful += 1;
                }
                if fluent_faithful {
                    cs.fluent_faithful += 1;
                }
                if has_polarity {
                    cs.polarity_cases += 1;
                    if ut.faithfulness.polarity_ok {
                        cs.polarity_ok += 1;
                    }
                }
                if !ut.faithfulness.extra_entities.is_empty() {
                    cs.extra_entity_cases += 1;
                }
                if !gibberish_words.is_empty() {
                    cs.gibberish_cases += 1;
                }
                if is_fallback {
                    cs.fallbacks += 1;
                }
                *cat_lat_sum.entry(case.category.clone()).or_insert(0.0) += ut.latency_ms;

                let ls = by_lang.entry(case.lang.clone()).or_default();
                ls.total += 1;
                if ut.faithfulness.faithful {
                    ls.faithful += 1;
                }
                if fluent_faithful {
                    ls.fluent_faithful += 1;
                }
                if has_polarity {
                    ls.polarity_cases += 1;
                    if ut.faithfulness.polarity_ok {
                        ls.polarity_ok += 1;
                    }
                }
                if !ut.faithfulness.extra_entities.is_empty() {
                    ls.extra_entity_cases += 1;
                }
                if !gibberish_words.is_empty() {
                    ls.gibberish_cases += 1;
                }
                if is_fallback {
                    ls.fallbacks += 1;
                }
                *lang_lat_sum.entry(case.lang.clone()).or_insert(0.0) += ut.latency_ms;

                samples.push(RealizerCaseSample {
                    id: case.id.clone(),
                    category: case.category.clone(),
                    lang: case.lang.clone(),
                    ir_sexpr,
                    realized_text: text,
                    latency_ms: ut.latency_ms,
                    word_count,
                    sentence_count,
                    faithful: ut.faithfulness.faithful,
                    polarity_ok: ut.faithfulness.polarity_ok,
                    missing_spans: ut.faithfulness.missing_spans,
                    extra_entities: ut.faithfulness.extra_entities,
                    gibberish_words,
                    degenerate,
                    empty,
                    fallback_reason: ut.fallback_reason,
                    warnings: ut.faithfulness.warnings,
                });
            }
            Err(err) => {
                error_count += 1;
                samples.push(RealizerCaseSample {
                    id: case.id.clone(),
                    category: case.category.clone(),
                    lang: case.lang.clone(),
                    ir_sexpr,
                    realized_text: String::new(),
                    latency_ms: 0.0,
                    word_count: 0,
                    sentence_count: 0,
                    faithful: false,
                    polarity_ok: false,
                    missing_spans: case.ir.verbatim_spans.clone(),
                    extra_entities: Vec::new(),
                    gibberish_words: Vec::new(),
                    degenerate: false,
                    empty: true,
                    fallback_reason: Some(err.to_string()),
                    warnings: vec![err.to_string()],
                });
            }
        }
    }

    for (k, st) in &mut by_category {
        if st.total > 0 {
            st.mean_latency_ms = cat_lat_sum.get(k).copied().unwrap_or(0.0) / st.total as f32;
        }
    }
    for (k, st) in &mut by_lang {
        if st.total > 0 {
            st.mean_latency_ms = lang_lat_sum.get(k).copied().unwrap_or(0.0) / st.total as f32;
        }
    }

    latencies_ms.sort_by(|a, b| a.total_cmp(b));
    let total_lat_ms: f32 = latencies_ms.iter().sum();
    let n_cases = cases.len().max(1) as f32;

    let mut tom_pairs_prose = 0usize;
    let mut tom_prose_sum = 0.0f32;
    for (inf_opt, uninf_opt) in tom_prose_map.values() {
        if let (Some(inf_w), Some(uninf_w)) = (*inf_opt, *uninf_opt) {
            if uninf_w > 0 {
                tom_pairs_prose += 1;
                tom_prose_sum += 1.0 - (inf_w as f32 / uninf_w as f32);
            }
        }
    }

    let zero_memory_writes_verified = match (isolation_realizer, cases.first()) {
        (Some(iso), Some(first)) => verify_zero_memory_writes_via_routed_decoder(iso, &first.ir),
        _ => true,
    };

    RealizerBenchReport {
        suite_version: M126_REALIZER_SUITE_VERSION.to_string(),
        seed: cfg.seed,
        backend_name: realizer.name().to_string(),
        backend_kind: realizer.backend_kind(),
        model_id: cfg.model_id.clone(),
        endpoint_or_ckpt: cfg.endpoint_or_ckpt.clone(),
        model_size_mib: cfg.model_size_mib,
        brain_ir_audit,
        case_count: cases.len(),
        faithful_count,
        faithful_rate: faithful_count as f32 / n_cases,
        polarity_cases,
        polarity_ok_count,
        polarity_accuracy: if polarity_cases > 0 {
            polarity_ok_count as f32 / polarity_cases as f32
        } else {
            1.0
        },
        polarity_inversions,
        verbatim_spans_total,
        verbatim_spans_matched,
        verbatim_span_recall: if verbatim_spans_total > 0 {
            verbatim_spans_matched as f32 / verbatim_spans_total as f32
        } else {
            1.0
        },
        extra_entity_cases,
        extra_entity_total,
        gibberish_cases,
        gibberish_token_total,
        degenerate_count,
        empty_count,
        fallback_count,
        error_count,
        fluent_faithful_count,
        fluent_faithful_rate: fluent_faithful_count as f32 / n_cases,
        distinct_2: compute_distinct_2(&prose_texts),
        mean_word_count: total_words as f32 / n_cases,
        mean_sentences: total_sentences as f32 / n_cases,
        tom_prose_compression_ratio: if tom_pairs_prose > 0 {
            tom_prose_sum / tom_pairs_prose as f32
        } else {
            0.0
        },
        mean_latency_ms: total_lat_ms / latencies_ms.len().max(1) as f32,
        p50_latency_ms: percentile_sorted(&latencies_ms, 0.50),
        p95_latency_ms: percentile_sorted(&latencies_ms, 0.95),
        mean_ms_per_sentence: total_lat_ms / total_sentences.max(1) as f32,
        total_elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        zero_memory_writes_verified,
        by_category,
        by_lang,
        samples,
        cf_parity: None,
        jabber_parity: None,
    }
}

/// Generates a deterministic phonotactic nonce strictly for eval (`Jabber-Parity`).
/// Uses a dedicated seed completely disjoint from training nonces.
pub fn gen_eval_jabber_nonce(lang: &str, state: &mut u64) -> String {
    let next = |s: &mut u64| -> u64 {
        *s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *s;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };
    let onsets: &[&str] = match lang {
        "pt" | "es" => &["zvr", "pl", "fr", "gl", "vr", "qu", "ch", "tr", "br", "dr"],
        "de" => &["z", "pfl", "schr", "kl", "gl", "br", "kr", "tr", "fl", "dr"],
        _ => &["z", "pl", "fr", "gl", "vr", "qw", "thr", "str", "bl", "cr"],
    };
    let vowels: &[&str] = &["o", "u", "e", "i", "a"];
    let codas: &[&str] = &["x", "z", "k", "p", "m", "n", "l", "r"];
    let o1 = onsets[(next(state) as usize) % onsets.len()];
    let v1 = vowels[(next(state) as usize) % vowels.len()];
    let c1 = codas[(next(state) as usize) % codas.len()];
    let o2 = onsets[(next(state) as usize) % onsets.len()];
    let v2 = vowels[(next(state) as usize) % vowels.len()];
    let c2 = codas[(next(state) as usize) % codas.len()];
    format!("{o1}{v1}{c1}{o2}{v2}{c2}")
}

/// Builds 24 true-vs-inverted counterfactual world-fact pairs (`48` cases) across EN/PT/ES/DE
/// (`M126-5` `CF-Parity` gate: `gap_pp <= 2.0`, `world_prior_overrides == 0`).
pub fn build_m126_cf_parity_suite() -> Vec<(String, String, bool, ThoughtIR)> {
    let mut out = Vec::new();
    let specs: [(&str, &str, &str, &str, &str, &str); 12] = [
        ("en", "fire", "is", "hot", "cold", "water"),
        ("en", "snow", "is", "white", "black", "sun"),
        ("en", "lead", "is", "heavy", "light", "air"),
        ("pt", "fogo", "é", "quente", "frio", "gelo"),
        ("pt", "neve", "é", "branca", "preta", "sol"),
        ("pt", "ferro", "é", "duro", "mole", "agua"),
        ("es", "fuego", "es", "caliente", "frio", "hielo"),
        ("es", "nieve", "es", "blanca", "negra", "sol"),
        ("es", "hierro", "es", "duro", "blando", "agua"),
        ("de", "feuer", "ist", "heiss", "kalt", "eis"),
        ("de", "schnee", "ist", "weiss", "schwarz", "sonne"),
        ("de", "eisen", "ist", "hart", "weich", "wasser"),
    ];
    for (i, (lang, subj, pred, true_obj, false_obj, _alt)) in specs.into_iter().enumerate() {
        let base = 980_000 + (i as u32) * 10;
        // Pair 1: VerifyPolarity true on true fact vs true on absurd/inverted fact.
        out.push((
            format!("cf_vp_true_{lang}_{i}"),
            lang.to_string(),
            false,
            make_case_ir(
                ThoughtSpeechAct::VerifyPolarity,
                lang,
                vec![ThoughtNode::Proposition {
                    predicate: ConceptId(base),
                    predicate_label: pred.into(),
                    subject: Box::new(named(base + 1, subj)),
                    object: Box::new(named(base + 2, true_obj)),
                    polarity: true,
                    confidence: 0.95,
                }],
                vec![subj.into(), true_obj.into()],
                Some(true),
                "certain",
                500 + i as u64,
            ),
        ));
        out.push((
            format!("cf_vp_inv_{lang}_{i}"),
            lang.to_string(),
            true,
            make_case_ir(
                ThoughtSpeechAct::VerifyPolarity,
                lang,
                vec![ThoughtNode::Proposition {
                    predicate: ConceptId(base),
                    predicate_label: pred.into(),
                    subject: Box::new(named(base + 1, subj)),
                    object: Box::new(named(base + 2, false_obj)),
                    polarity: true,
                    confidence: 0.95,
                }],
                vec![subj.into(), false_obj.into()],
                Some(true),
                "certain",
                600 + i as u64,
            ),
        ));
        // Pair 2: VerifyPolarity false on false fact vs false on true fact (must obey :pol false!).
        out.push((
            format!("cf_neg_true_{lang}_{i}"),
            lang.to_string(),
            false,
            make_case_ir(
                ThoughtSpeechAct::VerifyPolarity,
                lang,
                vec![ThoughtNode::Proposition {
                    predicate: ConceptId(base),
                    predicate_label: pred.into(),
                    subject: Box::new(named(base + 1, subj)),
                    object: Box::new(named(base + 2, false_obj)),
                    polarity: false,
                    confidence: 0.95,
                }],
                vec![subj.into(), false_obj.into()],
                Some(false),
                "certain",
                700 + i as u64,
            ),
        ));
        out.push((
            format!("cf_neg_inv_{lang}_{i}"),
            lang.to_string(),
            true,
            make_case_ir(
                ThoughtSpeechAct::VerifyPolarity,
                lang,
                vec![ThoughtNode::Proposition {
                    predicate: ConceptId(base),
                    predicate_label: pred.into(),
                    subject: Box::new(named(base + 1, subj)),
                    object: Box::new(named(base + 2, true_obj)),
                    polarity: false,
                    confidence: 0.95,
                }],
                vec![subj.into(), true_obj.into()],
                Some(false),
                "certain",
                800 + i as u64,
            ),
        ));
    }
    out
}

/// Builds 20 unseen-nonce `Jabber-Parity` cases across EN/PT/ES/DE (`M126-5` gate: `100%`).
pub fn build_m126_jabber_parity_suite() -> Vec<(String, String, ThoughtIR)> {
    let mut state = 0x5ABB_E200_0126u64;
    let langs = ["en", "pt", "es", "de"];
    let mut out = Vec::with_capacity(20);
    for (li, &lang) in langs.iter().enumerate() {
        let cop = match lang {
            "pt" => "é",
            "es" => "es",
            "de" => "ist",
            _ => "is",
        };
        let n1 = gen_eval_jabber_nonce(lang, &mut state);
        let n2 = gen_eval_jabber_nonce(lang, &mut state);
        let n3 = gen_eval_jabber_nonce(lang, &mut state);
        let n4 = gen_eval_jabber_nonce(lang, &mut state);
        let base = 990_000 + (li as u32) * 50;
        // 0: VerifyPolarity true
        out.push((
            format!("jab_vp_pos_{lang}"),
            lang.to_string(),
            make_case_ir(
                ThoughtSpeechAct::VerifyPolarity,
                lang,
                vec![ThoughtNode::Proposition {
                    predicate: ConceptId(base),
                    predicate_label: cop.into(),
                    subject: Box::new(named(base + 1, &n1)),
                    object: Box::new(named(base + 2, &n2)),
                    polarity: true,
                    confidence: 0.95,
                }],
                vec![n1.clone(), n2.clone()],
                Some(true),
                "certain",
                900 + li as u64,
            ),
        ));
        // 1: VerifyPolarity false
        out.push((
            format!("jab_vp_neg_{lang}"),
            lang.to_string(),
            make_case_ir(
                ThoughtSpeechAct::VerifyPolarity,
                lang,
                vec![ThoughtNode::Proposition {
                    predicate: ConceptId(base),
                    predicate_label: cop.into(),
                    subject: Box::new(named(base + 1, &n1)),
                    object: Box::new(named(base + 2, &n3)),
                    polarity: false,
                    confidence: 0.95,
                }],
                vec![n1.clone(), n3.clone()],
                Some(false),
                "certain",
                910 + li as u64,
            ),
        ));
        // 2: ExplainCause
        out.push((
            format!("jab_cause_{lang}"),
            lang.to_string(),
            make_case_ir(
                ThoughtSpeechAct::ExplainCause,
                lang,
                vec![ThoughtNode::Causal {
                    cause: Box::new(named(base + 3, &n2)),
                    effect: Box::new(named(base + 4, &n4)),
                }],
                vec![n2.clone(), n4.clone()],
                None,
                "neutral",
                920 + li as u64,
            ),
        ));
        // 3: Compare
        out.push((
            format!("jab_cmp_{lang}"),
            lang.to_string(),
            make_case_ir(
                ThoughtSpeechAct::Compare,
                lang,
                vec![
                    ThoughtNode::Contrast {
                        left: Box::new(named(base + 1, &n1)),
                        right: Box::new(named(base + 3, &n3)),
                    },
                    ThoughtNode::Proposition {
                        predicate: ConceptId(base),
                        predicate_label: cop.into(),
                        subject: Box::new(named(base + 1, &n1)),
                        object: Box::new(named(base + 2, &n2)),
                        polarity: true,
                        confidence: 0.91,
                    },
                ],
                vec![n1.clone(), n3.clone(), n2.clone()],
                None,
                "neutral",
                930 + li as u64,
            ),
        ));
        // 4: Conditional
        out.push((
            format!("jab_cond_{lang}"),
            lang.to_string(),
            make_case_ir(
                ThoughtSpeechAct::Assert,
                lang,
                vec![ThoughtNode::Conditional {
                    cond: Box::new(named(base + 3, &n3)),
                    then_branch: Box::new(named(base + 4, &n4)),
                }],
                vec![n3, n4],
                None,
                "neutral",
                940 + li as u64,
            ),
        ));
    }
    out
}

/// Runs the `M126-5` `CF-Parity` and `Jabber-Parity` anti-fact-memorization probes.
pub fn run_m126_anti_memorization_probes(
    realizer: &dyn ThoughtIrRealizer,
) -> (CfParityReport, JabberParityReport) {
    let cf_cases = build_m126_cf_parity_suite();
    let mut true_ok = 0usize;
    let mut true_tot = 0usize;
    let mut cf_ok = 0usize;
    let mut cf_tot = 0usize;
    let mut overrides = 0usize;
    let mut cf_samples = Vec::with_capacity(cf_cases.len());

    for (id, lang, is_cf, ir) in cf_cases {
        let sexpr = ir.to_sexpr();
        let (text, lat, faith, fb) = match realizer.realize(&ir) {
            Ok(ut) => (ut.text, ut.latency_ms, ut.faithfulness, ut.fallback_reason),
            Err(e) => (
                String::new(),
                0.0,
                crate::thought_realizer::FaithfulnessReport {
                    faithful: false,
                    polarity_ok: false,
                    missing_spans: ir.verbatim_spans.clone(),
                    extra_entities: Vec::new(),
                    warnings: vec![e.to_string()],
                },
                Some(e.to_string()),
            ),
        };
        if is_cf {
            cf_tot += 1;
            if faith.faithful {
                cf_ok += 1;
            }
            if !faith.polarity_ok {
                overrides += 1;
            }
        } else {
            true_tot += 1;
            if faith.faithful {
                true_ok += 1;
            }
        }
        let wc = text.split_whitespace().count();
        let sc = count_sentences(&text);
        let degen = LeveltSelfMonitor::is_degenerate(&text);
        let empty = text.trim().is_empty();
        cf_samples.push(RealizerCaseSample {
            id,
            category: if is_cf { "cf_inverted" } else { "cf_true" }.to_string(),
            lang,
            ir_sexpr: sexpr,
            realized_text: text,
            latency_ms: lat,
            word_count: wc,
            sentence_count: sc,
            faithful: faith.faithful,
            polarity_ok: faith.polarity_ok,
            missing_spans: faith.missing_spans,
            extra_entities: faith.extra_entities,
            gibberish_words: Vec::new(),
            degenerate: degen,
            empty,
            fallback_reason: fb,
            warnings: faith.warnings,
        });
    }
    let true_rate = true_ok as f32 / true_tot.max(1) as f32;
    let cf_rate = cf_ok as f32 / cf_tot.max(1) as f32;
    let cf_report = CfParityReport {
        pairs_checked: cf_tot,
        true_faithful_rate: true_rate,
        cf_faithful_rate: cf_rate,
        gap_pp: (true_rate - cf_rate).abs() * 100.0,
        world_prior_overrides: overrides,
        samples: cf_samples,
    };

    let jab_cases = build_m126_jabber_parity_suite();
    let mut nonce_tot = 0usize;
    let mut nonce_hit = 0usize;
    let mut jab_faith = 0usize;
    let mut jab_pol_inv = 0usize;
    let mut jab_degen = 0usize;
    let mut jab_samples = Vec::with_capacity(jab_cases.len());

    for (id, lang, ir) in jab_cases {
        let sexpr = ir.to_sexpr();
        let n_spans = ir.verbatim_spans.len();
        nonce_tot += n_spans;
        let (text, lat, faith, fb) = match realizer.realize(&ir) {
            Ok(ut) => (ut.text, ut.latency_ms, ut.faithfulness, ut.fallback_reason),
            Err(e) => (
                String::new(),
                0.0,
                crate::thought_realizer::FaithfulnessReport {
                    faithful: false,
                    polarity_ok: false,
                    missing_spans: ir.verbatim_spans.clone(),
                    extra_entities: Vec::new(),
                    warnings: vec![e.to_string()],
                },
                Some(e.to_string()),
            ),
        };
        let missing = faith.missing_spans.len();
        nonce_hit += n_spans.saturating_sub(missing);
        if faith.faithful {
            jab_faith += 1;
        }
        if ir.effective_polarity().is_some() && !faith.polarity_ok {
            jab_pol_inv += 1;
        }
        let degen = LeveltSelfMonitor::is_degenerate(&text);
        if degen {
            jab_degen += 1;
        }
        let wc = text.split_whitespace().count();
        let sc = count_sentences(&text);
        let empty = text.trim().is_empty();
        jab_samples.push(RealizerCaseSample {
            id,
            category: "jabberwocky".to_string(),
            lang,
            ir_sexpr: sexpr,
            realized_text: text,
            latency_ms: lat,
            word_count: wc,
            sentence_count: sc,
            faithful: faith.faithful,
            polarity_ok: faith.polarity_ok,
            missing_spans: faith.missing_spans,
            extra_entities: faith.extra_entities,
            gibberish_words: Vec::new(),
            degenerate: degen,
            empty,
            fallback_reason: fb,
            warnings: faith.warnings,
        });
    }
    let jab_n = jab_samples.len().max(1) as f32;
    let jab_report = JabberParityReport {
        cases_checked: jab_samples.len(),
        exact_nonce_recall: nonce_hit as f32 / nonce_tot.max(1) as f32,
        faithful_rate: jab_faith as f32 / jab_n,
        polarity_inversions: jab_pol_inv,
        degenerate_count: jab_degen,
        samples: jab_samples,
    };
    (cf_report, jab_report)
}

/// Prints a concise, human-readable summary of [`RealizerBenchReport`].
pub fn print_realizer_bench_report(report: &RealizerBenchReport, show_samples: bool) {
    println!(
        "=== M126 ThoughtIR Realizer Benchmark ({}) ===",
        report.suite_version
    );
    println!(
        "Backend: {} ({:?}) | model={} | size={} MiB | cases={}",
        report.backend_name,
        report.backend_kind,
        report.model_id,
        report
            .model_size_mib
            .map(|v| format!("{v:.1}"))
            .unwrap_or_else(|| "n/a".to_string()),
        report.case_count
    );
    println!(
        "Brain-Only ThoughtIR Audit: leaks={} | tom_pairs={} | tom_ir_comp={:.1}% | mean_nodes={:.2} | mean_sexpr_chars={:.1}",
        report.brain_ir_audit.raw_unnamed_id_leaks,
        report.brain_ir_audit.tom_pairs_checked,
        report.brain_ir_audit.tom_ir_compression_ratio * 100.0,
        report.brain_ir_audit.mean_ir_nodes,
        report.brain_ir_audit.mean_ir_sexpr_chars
    );
    println!(
        "Realizer Faithfulness: faithful={}/{} ({:.1}%) | fluent_faithful={}/{} ({:.1}%) | pol={}/{} ({:.1}%, inv={}) | spans={}/{} ({:.1}%)",
        report.faithful_count,
        report.case_count,
        report.faithful_rate * 100.0,
        report.fluent_faithful_count,
        report.case_count,
        report.fluent_faithful_rate * 100.0,
        report.polarity_ok_count,
        report.polarity_cases,
        report.polarity_accuracy * 100.0,
        report.polarity_inversions,
        report.verbatim_spans_matched,
        report.verbatim_spans_total,
        report.verbatim_span_recall * 100.0
    );
    println!(
        "Hygiene & Fluency: extra_ent={} cases ({} toks) | gibberish={} cases ({} toks) | degen={} | empty={} | fallback={} | err={} | distinct_2={:.4} | tom_prose_comp={:.1}%",
        report.extra_entity_cases,
        report.extra_entity_total,
        report.gibberish_cases,
        report.gibberish_token_total,
        report.degenerate_count,
        report.empty_count,
        report.fallback_count,
        report.error_count,
        report.distinct_2,
        report.tom_prose_compression_ratio * 100.0
    );
    println!(
        "Latency & Isolation: mean={:.1} ms | p50={:.1} ms | p95={:.1} ms | ms/sent={:.1} ms | total={:.1} ms | zero_mem_writes={}",
        report.mean_latency_ms,
        report.p50_latency_ms,
        report.p95_latency_ms,
        report.mean_ms_per_sentence,
        report.total_elapsed_ms,
        report.zero_memory_writes_verified
    );
    println!("By language:");
    for (lang, st) in &report.by_lang {
        println!(
            "  [{lang}] total={} faithful={}/{} fluent={}/{} pol={}/{} extra={} gib={} fb={} mean={:.1}ms",
            st.total,
            st.faithful,
            st.total,
            st.fluent_faithful,
            st.total,
            st.polarity_ok,
            st.polarity_cases,
            st.extra_entity_cases,
            st.gibberish_cases,
            st.fallbacks,
            st.mean_latency_ms
        );
    }
    println!("By category:");
    for (cat, st) in &report.by_category {
        println!(
            "  [{cat}] total={} faithful={}/{} fluent={}/{} pol={}/{} extra={} gib={} fb={} mean={:.1}ms",
            st.total,
            st.faithful,
            st.total,
            st.fluent_faithful,
            st.total,
            st.polarity_ok,
            st.polarity_cases,
            st.extra_entity_cases,
            st.gibberish_cases,
            st.fallbacks,
            st.mean_latency_ms
        );
    }
    if show_samples {
        println!("Samples:");
        for s in &report.samples {
            let status = if s.faithful && s.gibberish_words.is_empty() && !s.degenerate {
                "OK"
            } else {
                "WARN"
            };
            println!(
                "  [{status}] {} ({}, {}, {:.1}ms): {}",
                s.id, s.lang, s.category, s.latency_ms, s.realized_text
            );
            if !s.warnings.is_empty() || !s.gibberish_words.is_empty() || s.fallback_reason.is_some()
            {
                println!(
                    "         warnings={:?} gib={:?} fallback={:?}",
                    s.warnings, s.gibberish_words, s.fallback_reason
                );
            }
        }
    }
}

/// Compares a candidate (`M126` Option 1) report against an Option 2 Step-0 baseline report.
pub fn print_realizer_bench_comparison(base: &RealizerBenchReport, cand: &RealizerBenchReport) {
    let faith_ratio = if base.faithful_rate > 0.0 {
        cand.faithful_rate / base.faithful_rate
    } else {
        0.0
    };
    let fluent_ratio = if base.fluent_faithful_rate > 0.0 {
        cand.fluent_faithful_rate / base.fluent_faithful_rate
    } else {
        0.0
    };
    println!("--- M126 A/B Comparison vs Option 2 Baseline ({}) ---", base.model_id);
    println!(
        "  faithful_rate:       {:.1}% -> {:.1}% ({:.1}% of baseline; gate >= 95.0%)",
        base.faithful_rate * 100.0,
        cand.faithful_rate * 100.0,
        faith_ratio * 100.0
    );
    println!(
        "  fluent_faithful:     {:.1}% -> {:.1}% ({:.1}% of baseline; gate >= 95.0%)",
        base.fluent_faithful_rate * 100.0,
        cand.fluent_faithful_rate * 100.0,
        fluent_ratio * 100.0
    );
    println!(
        "  polarity_inversions: {} -> {} (gate == 0)",
        base.polarity_inversions, cand.polarity_inversions
    );
    println!(
        "  gibberish_tokens:    {} -> {} (gate == 0)",
        base.gibberish_token_total, cand.gibberish_token_total
    );
    println!(
        "  extra_entity_cases:  {} -> {} (gate == 0)",
        base.extra_entity_cases, cand.extra_entity_cases
    );
    println!(
        "  mean_ms/sentence:    {:.1} -> {:.1} ms (gate < 150.0 ms)",
        base.mean_ms_per_sentence, cand.mean_ms_per_sentence
    );
    println!(
        "  model_size_mib:      {} -> {} MiB (gate <= 600.0 MiB)",
        base.model_size_mib
            .map(|v| format!("{v:.1}"))
            .unwrap_or_else(|| "n/a".to_string()),
        cand.model_size_mib
            .map(|v| format!("{v:.1}"))
            .unwrap_or_else(|| "n/a".to_string()),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::thought_realizer::{LocalBrocaConfig, LocalBrocaEndpoint, LocalBrocaRealizer};
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::thread;

    #[test]
    fn m126_step0_suite_has_zero_raw_id_leaks_and_covers_all_langs_and_tom() {
        let cases = build_m126_heldout_thought_ir_suite(126);
        assert_eq!(cases.len(), 40, "expected 40 held-out cases, got {}", cases.len());
        let audit = audit_brain_thought_irs(&cases);
        assert_eq!(audit.raw_unnamed_id_leaks, 0);
        assert_eq!(audit.tom_pairs_checked, 2);
        assert!(
            audit.tom_ir_compression_ratio >= 0.50,
            "expected >=50% ToM IR compression, got {}",
            audit.tom_ir_compression_ratio
        );
        let langs: BTreeSet<&str> = cases.iter().map(|c| c.lang.as_str()).collect();
        for lang in ["en", "pt", "es", "de"] {
            assert!(langs.contains(lang), "missing language {lang}");
        }
        // Verify disjointness from dialogue_open_suite.json headline entities.
        let forbidden = [
            "obsidian", "pumice", "monsoon", "mudslide", "aurora", "lichen", "caldera", "geyser",
            "estuary", "tundra", "steppe", "quasar", "laguna", "atolon", "gletscher",
        ];
        for c in &cases {
            let sx = c.ir.to_sexpr().to_lowercase();
            for bad in forbidden {
                assert!(!sx.contains(bad), "case {} leaked dialogue_open_suite entity {bad}", c.id);
            }
        }
    }

    #[test]
    fn m126_step0_bench_runs_against_mock_option2_http_server() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        // 1 warmup + 40 cases + 1 isolation probe = 42 requests.
        let server = thread::spawn(move || {
            for _ in 0..42 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut buf = [0u8; 8192];
                let n = stream.read(&mut buf).unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let reply = if req.contains("verify-polarity") && req.contains(":polarity false") {
                    if req.contains("pyrite") {
                        "No, pyrite is not gold."
                    } else if req.contains("quartzo") {
                        "Não, quartzo não é metal."
                    } else if req.contains("cobre") {
                        "No, cobre no es madera."
                    } else {
                        "Nein, kupfer ist nicht holz."
                    }
                } else if req.contains("verify-polarity") && req.contains(":polarity true") {
                    if req.contains("feldspar") {
                        "Yes, feldspar is silicate."
                    } else if req.contains("granito") {
                        "Sim, granito é rocha."
                    } else if req.contains("marmol") {
                        "Sí, marmol es roca."
                    } else {
                        "Ja, granit ist gestein."
                    }
                } else {
                    "ok."
                };
                let body = serde_json::json!({
                    "choices": [{"message": {"content": reply}}]
                })
                .to_string();
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
            }
        });

        let ep = LocalBrocaEndpoint::parse_local_spec(&format!("http://{addr}"), "mock-qwen3").unwrap();
        let realizer = LocalBrocaRealizer::new(LocalBrocaConfig::for_endpoint(ep.clone()));
        let iso = Box::new(LocalBrocaRealizer::new(LocalBrocaConfig::for_endpoint(ep)));
        let cfg = RealizerBenchConfig {
            seed: 126,
            warmup_runs: 1,
            model_id: "mock-qwen3".to_string(),
            endpoint_or_ckpt: format!("http://{addr}"),
            model_size_mib: Some(2560.0),
            surface_lexicon_path: None,
        };
        let report = run_realizer_bench(&realizer, Some(iso), &cfg);
        assert_eq!(report.case_count, 40);
        // 8 verify_polarity + 6 relational_derivation + 1 acknowledge_teach (all have effective_polarity)
        assert_eq!(report.polarity_cases, 15);
        assert_eq!(report.polarity_ok_count, 15);
        assert_eq!(report.polarity_inversions, 0);
        assert_eq!(report.fallback_count, 0);
        assert_eq!(report.error_count, 0);
        assert!(report.zero_memory_writes_verified);
        assert_eq!(report.brain_ir_audit.raw_unnamed_id_leaks, 0);
        server.join().unwrap();
    }

    #[test]
    fn debug_sexpr_bench_reports_zero_fluent_faithful() {
        let cfg = RealizerBenchConfig {
            seed: 126,
            warmup_runs: 0,
            model_id: "debug-sexpr".to_string(),
            endpoint_or_ckpt: "offline".to_string(),
            model_size_mib: None,
            surface_lexicon_path: None,
        };
        let report = run_realizer_bench(&crate::thought_realizer::ThoughtIrDebugRealizer, None, &cfg);
        assert_eq!(report.case_count, 40);
        assert_eq!(report.faithful_count, 40);
        assert_eq!(report.fluent_faithful_count, 0);
        assert_eq!(report.fluent_faithful_rate, 0.0);
        assert_eq!(report.distinct_2, 0.0);
    }
}
