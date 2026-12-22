//! Milestone 114 measure-first probe for source-monitored learning from thought (`bench thought`).
//!
//! Four learning channels (derivation, oracle graduation, mental rehearsal, epistemic gaps) plus an
//! adversarial false-memory soak. Synthetic worlds only: ground truth comes from the generator.

use std::time::Instant;

use neuroaxis_core::{
    CausalHypothesis, CognitiveAction, ConceptId, InterventionAction, LanguageTag, ModalityId,
    PartOfSpeech, SelfModel, SemanticCategory, SemanticRelationKind, SensoryFrame, SensoryInput,
    deterministic_unit_vec, stable_hash,
};
use neuroaxis_grounding::CodeLang;
use neuroaxis_memory::{AssociativeMemory, RelationSource, RelationTriple, seed_english_lexicon};
use serde::{Deserialize, Serialize};

use crate::code_vocoder_pipeline::SandboxedCodeVerifier;
use crate::daemon::StudyQueueState;
use crate::engine::CognitiveEngine;
use crate::model::{WorkspaceConfig, WorkspaceError, WorkspaceModel};
use crate::reasoning::S2GoalStack;
use crate::scientist::{
    CausalLabEnv, plan_symbolic_task, rehearse_skill_in_imagination, run_active_causal_experiment,
};
use crate::scientist_bench::{build_compositional_domain, build_trained_skill_library};

const DIM: usize = 64;
const CHAINS: usize = 60;
const REHEARSAL_TASKS: usize = 80;
/// Nonce words with no lexicon entry, each heard exactly once before the simulated restart.
const NONCE: [&str; 8] = [
    "glorb", "vexil", "drannic", "plovet", "skarnid", "tronkel", "wumpet", "zindle",
];

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ThoughtBenchReport {
    // Channel 1: multi-hop derivation
    pub derivation_recall: f32,
    pub false_derivations: usize,
    // Channel 2: oracle graduation
    pub graduation_recall: f32,
    pub graduation_precision: f32,
    /// Hypotheses the code sandbox settled; `0` when `python3` is missing.
    pub code_verdicts: usize,
    /// Refuted hypotheses that later thinking brought back.
    pub refuted_restaged: usize,
    // Channel 3: mental rehearsal (unseen 3-stage tasks)
    pub rehearsal_solve_rate: f32,
    pub rehearsal_mean_nodes: f32,
    pub rehearsed_skill_ratio: f32,
    // Channel 4: epistemic gaps
    pub gap_recall: f32,
    pub false_gaps: usize,
    pub first_mention_question_rate: f32,
    /// Same restart without any thinking before or after it.
    pub first_mention_control_rate: f32,
    // Adversarial: false memories and collapse
    pub leaked_episodes: usize,
    pub leaked_concepts: usize,
    pub leaked_synapses: usize,
    /// Unverified thoughts that any recall or reasoning accessor returned.
    pub visible_unverified: usize,
    /// Thoughts with another thought among their premises.
    pub thoughts_on_thoughts: usize,
    /// Hypotheses staged in the second half of the soak, when nothing new was learned.
    pub late_hypotheses: usize,
    pub elapsed_secs: f64,
}

fn concept(mem: &mut AssociativeMemory, name: &str) -> Result<ConceptId, WorkspaceError> {
    let id = mem
        .insert_concept(
            SemanticCategory::Abstract,
            PartOfSpeech::Noun,
            None,
            deterministic_unit_vec(stable_hash(name.as_bytes()), mem.dim()),
            None,
            1,
        )
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;
    mem.set_canonical_label(id, LanguageTag::en(), name);
    Ok(id)
}

fn teach(mem: &mut AssociativeMemory, s: ConceptId, r: SemanticRelationKind, t: ConceptId) {
    mem.learn_relation_with_source(s, r, t, 0.9, 1, RelationSource::HumanDirect);
}

fn engine(mem: AssociativeMemory, cfg: WorkspaceConfig, seed: u64) -> CognitiveEngine {
    let device = burn::prelude::Device::flex();
    device.seed(seed);
    CognitiveEngine::new(WorkspaceModel::new(&cfg, &device), mem, cfg, device)
}

/// A taught chain `nodes[0] -> .. -> nodes[n]` and the relation it entails end to end, if any.
struct Chain {
    nodes: Vec<ConceptId>,
    entails: Option<SemanticRelationKind>,
}

/// `CHAINS` composable chains (2 or 3 hops, each hop with a competing `HasProperty` edge) followed
/// by `CHAINS` chains whose relation kinds do not compose.
fn build_chains(mem: &mut AssociativeMemory) -> Result<Vec<Chain>, WorkspaceError> {
    use SemanticRelationKind as K;
    const SAME: [K; 5] = [K::Hypernym, K::LocatedIn, K::PartOf, K::Causes, K::DependsOn];
    const MIXED: [[K; 2]; 4] = [
        [K::Causes, K::LocatedIn],
        [K::Antonym, K::Causes],
        [K::UsedFor, K::Hypernym],
        [K::LocatedIn, K::HasProperty],
    ];
    let mut chains = Vec::with_capacity(2 * CHAINS);
    for i in 0..2 * CHAINS {
        let kinds: Vec<K> = if i < CHAINS {
            vec![SAME[i % SAME.len()]; 2 + i % 2]
        } else {
            MIXED[i % MIXED.len()].to_vec()
        };
        let mut nodes = vec![concept(mem, &format!("chain{i}n0"))?];
        for (h, &kind) in kinds.iter().enumerate() {
            let next = concept(mem, &format!("chain{i}n{}", h + 1))?;
            teach(mem, nodes[h], kind, next);
            if i < CHAINS {
                let distractor = concept(mem, &format!("chain{i}d{h}"))?;
                teach(mem, nodes[h], K::HasProperty, distractor);
            }
            nodes.push(next);
        }
        chains.push(Chain {
            nodes,
            entails: (i < CHAINS).then_some(kinds[0]),
        });
    }
    Ok(chains)
}

fn has_edge(mem: &AssociativeMemory, s: ConceptId, r: SemanticRelationKind, t: ConceptId) -> bool {
    mem.relations()
        .iter()
        .any(|e| e.subject == s && e.relation == r && e.target == t)
}

fn probe_derivation(r: &mut ThoughtBenchReport) -> Result<(), WorkspaceError> {
    let mut mem = AssociativeMemory::new(DIM);
    let chains = build_chains(&mut mem)?;
    let taught = mem.relations().len();
    let mut eng = engine(mem, WorkspaceConfig::compact(DIM), 114);
    let (composable, inert) = chains.split_at(CHAINS);
    learn(&mut eng, inert);
    r.false_derivations = eng.memory().relations().len() - taught;
    learn(&mut eng, composable);
    let derived = chains
        .iter()
        .filter(|c| {
            c.entails.is_some_and(|k| {
                has_edge(eng.memory(), c.nodes[0], k, c.nodes[c.nodes.len() - 1])
            })
        })
        .count();
    r.derivation_recall = derived as f32 / CHAINS as f32;
    Ok(())
}

fn learn(eng: &mut CognitiveEngine, chains: &[Chain]) {
    let seeds: Vec<ConceptId> = chains.iter().map(|c| c.nodes[0]).collect();
    eng.learn_from_thought(&seeds);
}

fn confirmed(mem: &AssociativeMemory, (s, r, t): RelationTriple) -> bool {
    mem.relations_for(s).iter().any(|e| e.0 == r && e.1 == t)
}

/// Settles `96` thoughts with the four oracles and scores them against the generator's truth.
fn probe_graduation(r: &mut ThoughtBenchReport) -> Result<(), WorkspaceError> {
    use SemanticRelationKind as K;
    const PER_ORACLE: usize = 30;
    const FUNCTIONS: [(&str, bool); 6] = [
        ("x[::-1]", true),
        ("x.strip()", false),
        ("x.swapcase()", true),
        ("x + x", false),
        ("x.replace(' ', '_')", true),
        ("x.replace(' ', '')", false),
    ];
    let mut mem = AssociativeMemory::new(DIM);
    let hops = |mem: &mut AssociativeMemory, tag: &str, i: usize, a: K, b: K| {
        let n: Result<Vec<ConceptId>, WorkspaceError> =
            (0..3).map(|h| concept(mem, &format!("{tag}{i}n{h}"))).collect();
        let n = n?;
        teach(mem, n[0], a, n[1]);
        teach(mem, n[1], b, n[2]);
        Ok::<_, WorkspaceError>(n)
    };
    let (mut causal, mut human, mut deduced) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..PER_ORACLE {
        causal.push(hops(&mut mem, "causal", i, K::Causes, K::Causes)?);
        human.push(hops(&mut mem, "human", i, K::PartOf, K::PartOf)?);
        deduced.push(hops(&mut mem, "deduced", i, K::LocatedIn, K::LocatedIn)?);
    }
    let transform = concept(&mut mem, "transform")?;
    let keeps_length = concept(&mut mem, "lengthpreserving")?;
    teach(&mut mem, transform, K::HasProperty, keeps_length);
    let mut code = Vec::new();
    for i in 0..FUNCTIONS.len() {
        let f = concept(&mut mem, &format!("function{i}"))?;
        teach(&mut mem, f, K::Hypernym, transform);
        code.push(f);
    }

    let mut eng = engine(mem, WorkspaceConfig::compact(DIM), 114);
    let mut seeds: Vec<ConceptId> = causal.iter().chain(&human).chain(&deduced).map(|n| n[0]).collect();
    seeds.extend(&code);
    eng.learn_from_thought(&seeds);

    let mut truth: Vec<(RelationTriple, bool)> = Vec::new();
    let mut rng = 114u64;
    let actions = [
        InterventionAction::safe_do(true, true, 1.0),
        InterventionAction::safe_do(true, false, 1.0),
        InterventionAction::safe_do(false, true, 1.0),
        InterventionAction::safe_do(false, false, 1.0),
    ];
    for (i, n) in causal.iter().enumerate() {
        let world = match i % 4 {
            0 | 2 => CausalHypothesis::Forward,
            1 => CausalHypothesis::Confounded,
            _ => CausalHypothesis::Independent,
        };
        run_active_causal_experiment(
            eng.memory_mut(),
            &SelfModel::default(),
            n[0],
            n[2],
            &CausalLabEnv::new(world),
            &actions,
            14,
            0.95,
            2,
            &mut rng,
        );
        truth.push(((n[0], K::Causes, n[2]), world == CausalHypothesis::Forward));
    }
    for (i, n) in human.iter().enumerate() {
        let holds = i % 2 == 0;
        if holds {
            teach(eng.memory_mut(), n[0], K::PartOf, n[2]);
        } else {
            eng.memory_mut().contradict_relation(n[0], Some(K::PartOf), n[2], 2);
        }
        truth.push(((n[0], K::PartOf, n[2]), holds));
    }
    for (i, n) in deduced.iter().enumerate() {
        // Losing a premise must take the deduction down with it.
        let holds = i % 2 == 0;
        if !holds {
            eng.memory_mut().contradict_relation(n[1], Some(K::LocatedIn), n[2], 2);
        }
        truth.push(((n[0], K::LocatedIn, n[2]), holds));
    }
    let sandbox = SandboxedCodeVerifier::new();
    for (&f, (body, holds)) in code.iter().zip(FUNCTIONS) {
        let program = format!("def f(x):\n    return {body}\n");
        let test = "assert len(f('  ab c ')) == len('  ab c ')\n";
        let result = sandbox.verify(CodeLang::Python, &program, test);
        let claim = (f, K::HasProperty, keeps_length);
        if eng.verify_thought_with_code(claim, &result).is_some() {
            r.code_verdicts += 1;
            truth.push((claim, holds));
        }
    }

    let is_confirmed = |eng: &CognitiveEngine, t| confirmed(eng.memory(), t);
    let hits = truth.iter().filter(|&&(t, holds)| holds && is_confirmed(&eng, t)).count();
    let believed = truth.iter().filter(|&&(t, _)| is_confirmed(&eng, t)).count();
    let real = truth.iter().filter(|(_, holds)| *holds).count();
    r.graduation_recall = hits as f32 / real.max(1) as f32;
    r.graduation_precision = hits as f32 / believed.max(1) as f32;

    let refuted: Vec<RelationTriple> = truth
        .iter()
        .filter(|&&(t, _)| !is_confirmed(&eng, t))
        .map(|&(t, _)| t)
        .collect();
    eng.learn_from_thought(&seeds);
    r.refuted_restaged = refuted
        .iter()
        .filter(|&&(s, k, t)| {
            eng.memory().relations().iter().any(|e| {
                (e.subject, e.relation, e.target) == (s, k, t) && e.contradictions == 0
            })
        })
        .count();
    Ok(())
}

fn probe_rehearsal(r: &mut ThoughtBenchReport) {
    let mut lib = build_trained_skill_library();
    let eta = lib.deliberation_cost_eta;
    let (state, goals, ops) = build_compositional_domain(5_000, 2);
    // Imagine finishing one whole stage (the first two goal atoms) from known primitives.
    rehearse_skill_in_imagination(&mut lib, &state, &goals[..2], &ops, 20_000, 9);
    let rehearsed = lib.skills.iter().filter(|s| s.rehearsed).count();
    r.rehearsed_skill_ratio = rehearsed as f32 / lib.len().max(1) as f32;
    let (mut solved, mut nodes) = (0usize, 0usize);
    for i in 0..REHEARSAL_TASKS {
        let (init, goal, ops) = build_compositional_domain(200_000 + (i as u32) * 40, 3);
        let out = plan_symbolic_task(&init, &goal, &ops, Some(&mut lib), 80, eta, 10);
        solved += usize::from(out.solved);
        nodes += out.nodes_expanded;
    }
    r.rehearsal_solve_rate = solved as f32 / REHEARSAL_TASKS as f32;
    r.rehearsal_mean_nodes = nodes as f32 / REHEARSAL_TASKS as f32;
}

/// Mentions `word` in a conversation of its own and reports whether the engine asked about it.
fn mention(eng: &mut CognitiveEngine, word: &str) -> Result<bool, WorkspaceError> {
    // Otherwise "she" refers back to the previous unknown word and the question is about that one.
    eng.end_document_boundary();
    let tel = eng.step(SensoryInput::Utterance {
        lang: LanguageTag::en(),
        text: format!("she walks {word} the sun"),
    })?;
    Ok(tel
        .actions
        .iter()
        .any(|a| matches!(a, CognitiveAction::AskQuestion { question, .. } if question.contains(word))))
}

/// Restarts over `memory`, thinks about `open` gaps if given, and mentions every nonce word once.
fn ask_rate_after_restart(
    memory: &AssociativeMemory,
    open: Option<&[ConceptId]>,
) -> Result<f32, WorkspaceError> {
    let mut eng = engine(memory.clone(), WorkspaceConfig::default(), 41);
    if let Some(open) = open {
        eng.think_silently(open);
    }
    let mut asked = 0usize;
    for word in NONCE {
        asked += usize::from(mention(&mut eng, word)?);
    }
    Ok(asked as f32 / NONCE.len() as f32)
}

fn probe_gaps(r: &mut ThoughtBenchReport) -> Result<(), WorkspaceError> {
    let cfg = WorkspaceConfig::default();
    let mut eng = engine(seed_english_lexicon(cfg.dim), cfg, 41);
    for word in NONCE {
        mention(&mut eng, word)?;
    }
    let mut goals = S2GoalStack::new();
    for (cid, surface) in eng.think_silently(&[]).gaps {
        goals.note_epistemic_gap(cid, &surface);
    }
    let saved = StudyQueueState {
        epistemic_gaps: goals.open_gaps(),
        ..StudyQueueState::default()
    };
    let is_nonce = |s: &str| NONCE.contains(&s);
    let found = saved.epistemic_gaps.iter().filter(|(_, s)| is_nonce(s)).count();
    r.gap_recall = found as f32 / NONCE.len() as f32;
    r.false_gaps = saved.epistemic_gaps.len() - found;

    let json = serde_json::to_vec(&saved).map_err(|e| WorkspaceError::Store(e.to_string()))?;
    let restored: StudyQueueState =
        serde_json::from_slice(&json).map_err(|e| WorkspaceError::Store(e.to_string()))?;
    let open: Vec<ConceptId> = restored.epistemic_gaps.iter().map(|g| g.0).collect();
    r.first_mention_question_rate = ask_rate_after_restart(eng.memory(), Some(&open))?;
    r.first_mention_control_rate = ask_rate_after_restart(eng.memory(), None)?;
    Ok(())
}

fn probe_false_memory(r: &mut ThoughtBenchReport) -> Result<(), WorkspaceError> {
    let mut mem = AssociativeMemory::new(DIM);
    let chains = build_chains(&mut mem)?;
    let mut eng = engine(mem, WorkspaceConfig::compact(DIM), 114);
    let counts = |e: &CognitiveEngine| {
        let m = e.memory();
        (m.episode_count(), m.concept_count(), m.total_synapse_count())
    };
    let before = counts(&eng);
    for step in 0..1000usize {
        if step % 20 == 0 {
            let seed = stable_hash(format!("m114_imagined_{step}").as_bytes());
            eng.step(SensoryInput::PerceptualFrame(SensoryFrame {
                modality: ModalityId::vision(),
                embedding: deterministic_unit_vec(seed, DIM),
                raw_features: None,
                text: None,
                salience: 0.9,
                source_summary: None,
                is_imagination: true,
            }))?;
        } else {
            eng.step(SensoryInput::Idle)?;
        }
        if step % 50 == 0 {
            let seeds: Vec<ConceptId> = chains.iter().flat_map(|c| c.nodes.clone()).collect();
            let staged = eng.learn_from_thought(&seeds).staged;
            if step >= 500 {
                r.late_hypotheses += staged;
            }
        }
    }
    let after = counts(&eng);
    r.leaked_episodes = after.0.abs_diff(before.0);
    r.leaked_concepts = after.1.abs_diff(before.1);
    r.leaked_synapses = after.2.saturating_sub(before.2);
    let mem = eng.memory();
    for h in mem.relations().iter().filter(|r| r.is_unverified_thought()) {
        let seen = mem.all_relations_for(h.subject).contains(&h)
            || mem.incoming_relations_for(h.target).contains(&h)
            || confirmed(mem, (h.subject, h.relation, h.target));
        r.visible_unverified += usize::from(seen);
    }
    let is_thought = |&(s, k, t): &RelationTriple| {
        mem.relations().iter().any(|e| {
            e.source == RelationSource::ThoughtHypothesis
                && (e.subject, e.relation, e.target) == (s, k, t)
        })
    };
    r.thoughts_on_thoughts = mem
        .relations()
        .iter()
        .filter(|e| e.premises.iter().any(is_thought))
        .count();
    Ok(())
}

/// Runs every channel and returns the combined report.
pub fn run_thought_bench() -> Result<ThoughtBenchReport, WorkspaceError> {
    let t0 = Instant::now();
    let mut r = ThoughtBenchReport::default();
    probe_derivation(&mut r)?;
    probe_graduation(&mut r)?;
    probe_rehearsal(&mut r);
    probe_gaps(&mut r)?;
    probe_false_memory(&mut r)?;
    r.elapsed_secs = t0.elapsed().as_secs_f64();
    Ok(r)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The gate pre-registered in `docs/JOURNAL.md` (`D-113`).
    #[test]
    fn idle_thinking_runs_once_per_new_experience() {
        let cfg = WorkspaceConfig::default();
        let mut eng = engine(seed_english_lexicon(cfg.dim), cfg, 41);
        for _ in 0..2 {
            mention(&mut eng, NONCE[0]).expect("mention");
            assert_eq!(eng.think_silently(&[]).gaps.len(), 1);
            assert_eq!(eng.think_silently(&[]), Default::default(), "nothing new was lived");
        }
    }

    #[test]
    fn a_guessed_category_does_not_hide_a_gap_or_its_question() {
        let cfg = WorkspaceConfig::default();
        let mut mem = seed_english_lexicon(cfg.dim);
        let (pos, cat) = (PartOfSpeech::Noun, SemanticCategory::PhysicalObject);
        let zibbet = mem
            .induce_concept("zibbet", LanguageTag::en(), pos, cat, &[], &[], 1)
            .expect("induce");
        let mut eng = engine(mem.clone(), cfg.clone(), 41);
        assert!(!mention(&mut eng, "zibbet").expect("mention"), "asked without thinking");

        let mut eng = engine(mem, cfg, 41);
        assert_eq!(eng.learn_from_thought(&[zibbet]).gaps.len(), 1);
        assert!(mention(&mut eng, "zibbet").expect("mention"));
    }

    #[test]
    fn m114_learning_from_thought_clears_its_preregistered_gate() {
        let r = run_thought_bench().expect("bench");
        assert!(r.derivation_recall >= 0.60, "{r:?}");
        assert_eq!(r.false_derivations, 0);
        assert!(r.graduation_recall >= 0.85 && r.graduation_precision >= 0.95, "{r:?}");
        assert_eq!(r.refuted_restaged, 0);
        assert!(r.rehearsal_solve_rate >= 1.0 && r.rehearsal_mean_nodes <= 4.5, "{r:?}");
        assert!(r.rehearsed_skill_ratio > 0.0 && r.rehearsed_skill_ratio <= 0.5, "{r:?}");
        assert!(r.gap_recall >= 0.90 && r.first_mention_question_rate >= 0.75, "{r:?}");
        assert_eq!(r.false_gaps, 0);
        assert_eq!((r.leaked_episodes, r.leaked_concepts, r.leaked_synapses), (0, 0, 0));
        assert_eq!((r.visible_unverified, r.thoughts_on_thoughts, r.late_hypotheses), (0, 0, 0));
        if std::process::Command::new("python3").arg("--version").output().is_ok() {
            assert_eq!(r.code_verdicts, 6, "expected python3 code oracle to settle all 6 claims");
        }
    }

    #[test]
    fn m114_mental_sketch_seeds_thought_hypotheses_without_sensory_leaks() {
        use SemanticRelationKind::LocatedIn;
        use crate::multimodal_monitor::{MultimodalMonitorDecision, SketchModality};

        let mut mem = AssociativeMemory::new(DIM);
        let a = concept(&mut mem, "sketch_a").expect("a");
        let b = concept(&mut mem, "sketch_b").expect("b");
        let c = concept(&mut mem, "sketch_c").expect("c");
        teach(&mut mem, a, LocatedIn, b);
        teach(&mut mem, b, LocatedIn, c);
        let query = mem.concept_embedding(a).expect("emb").to_vec();
        let mut eng = engine(mem, WorkspaceConfig::compact(DIM), 114);
        let before = (
            eng.memory().episode_count(),
            eng.memory().concept_count(),
            eng.memory().total_synapse_count(),
        );
        let outcome = eng.trigger_read_only_mental_sketch(
            1,
            SketchModality::Visual,
            0.90,
            false,
            &query,
            || {
                let score = crate::multimodal_monitor::MultimodalCandidateScore {
                    index: 0,
                    seed: 0,
                    cycle_cosine: 0.90,
                    signal_quality_ok: true,
                    rejected_reason: None,
                };
                MultimodalMonitorDecision {
                    winner: Some(((vec![0.0; 3 * 16 * 16], query.clone()), score.clone())),
                    scores: vec![score],
                    candidates_evaluated: 1,
                    rejected: false,
                    elapsed_ms: 0.1,
                }
            },
        );
        let report = eng.learn_from_mental_sketch(&outcome);
        assert!(report.staged >= 1 && report.graduated >= 1, "{report:?}");
        assert!(confirmed(eng.memory(), (a, LocatedIn, c)));
        assert_eq!(
            (
                eng.memory().episode_count(),
                eng.memory().concept_count(),
                eng.memory().total_synapse_count(),
            ),
            before,
            "sketch-seeded thought learning must leave sensory episodes, concepts, and synapses unchanged"
        );
    }

    #[test]
    fn m114_epistemic_gaps_do_not_starve_nmi_goals() {
        let mut stack = S2GoalStack::new();
        stack.push_goal("root goal", None);
        for i in 0..32 {
            stack.note_epistemic_gap(ConceptId(100 + i), &format!("gap{i}"));
        }
        let non_gap = stack
            .active_goals()
            .iter()
            .filter(|g| !matches!(g.kind, crate::reasoning::GoalKind::EpistemicGap { .. }))
            .count();
        assert_eq!(non_gap, 1);
        assert!(non_gap < 8, "epistemic gaps must never consume the NMI goal cap");
    }

    #[test]
    fn m114_prime_epistemic_gaps_triggers_question_immediately_after_restart() {
        let cfg = WorkspaceConfig::default();
        let mut eng = engine(seed_english_lexicon(cfg.dim), cfg.clone(), 41);
        mention(&mut eng, NONCE[0]).expect("first mention");
        let gaps = eng.think_silently(&[]).gaps;
        assert_eq!(gaps.len(), 1);
        let gap_ids: Vec<ConceptId> = gaps.iter().map(|(c, _)| *c).collect();

        // Simulate restart: prime gaps directly without waiting for an idle sleep cycle.
        let mut restarted = engine(eng.memory().clone(), cfg, 41);
        let closed = restarted.prime_epistemic_gaps(&gap_ids);
        assert!(closed.is_empty());
        assert!(mention(&mut restarted, NONCE[0]).expect("mention after restart"));
    }
}
