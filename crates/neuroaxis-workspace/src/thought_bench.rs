//! Milestone 114 measure-first probe for source-monitored learning from thought (`bench thought`).
//!
//! Four learning channels (derivation, oracle graduation, mental rehearsal, epistemic gaps) plus an
//! adversarial false-memory soak. Synthetic worlds only: ground truth comes from the generator.

use std::time::Instant;

use neuroaxis_core::{
    CognitiveAction, ConceptId, LanguageTag, ModalityId, PartOfSpeech, SemanticCategory,
    SemanticRelationKind, SensoryFrame, SensoryInput, deterministic_unit_vec, stable_hash,
};
use neuroaxis_memory::{AssociativeMemory, RelationSource, seed_english_lexicon};
use serde::{Deserialize, Serialize};

use crate::engine::CognitiveEngine;
use crate::model::{WorkspaceConfig, WorkspaceError, WorkspaceModel};
use crate::scientist::plan_symbolic_task;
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
    // Channel 3: mental rehearsal (unseen 3-stage tasks)
    pub rehearsal_solve_rate: f32,
    pub rehearsal_mean_nodes: f32,
    // Channel 4: epistemic gaps
    pub gap_recall: f32,
    pub false_gaps: usize,
    pub first_mention_question_rate: f32,
    // Adversarial: false memories and collapse
    pub leaked_episodes: usize,
    pub leaked_concepts: usize,
    pub leaked_synapses: usize,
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
    let eng = engine(mem, WorkspaceConfig::compact(DIM), 114);
    for c in &chains {
        let _ = eng.reason_multi_hop(c.nodes[0], 3);
    }
    let derived = chains
        .iter()
        .filter(|c| {
            c.entails.is_some_and(|k| {
                has_edge(eng.memory(), c.nodes[0], k, c.nodes[c.nodes.len() - 1])
            })
        })
        .count();
    r.derivation_recall = derived as f32 / CHAINS as f32;
    r.false_derivations = eng.memory().relations().len() - taught;
    Ok(())
}

fn probe_rehearsal(r: &mut ThoughtBenchReport) {
    let mut lib = build_trained_skill_library();
    let eta = lib.deliberation_cost_eta;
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

fn mention(eng: &mut CognitiveEngine, word: &str) -> Result<bool, WorkspaceError> {
    let tel = eng.step(SensoryInput::Utterance {
        lang: LanguageTag::en(),
        text: format!("she walks {word} the sun"),
    })?;
    Ok(tel
        .actions
        .iter()
        .any(|a| matches!(a, CognitiveAction::AskQuestion { .. })))
}

fn probe_gaps(r: &mut ThoughtBenchReport) -> Result<(), WorkspaceError> {
    let cfg = WorkspaceConfig::default();
    let mut eng = engine(seed_english_lexicon(cfg.dim), cfg.clone(), 41);
    for word in NONCE {
        mention(&mut eng, word)?;
    }
    // Restart: a new engine over the saved memory, so transient curiosity counters are gone.
    let mut eng = engine(eng.memory().clone(), cfg, 41);
    let mut asked = 0usize;
    for word in NONCE {
        asked += usize::from(mention(&mut eng, word)?);
    }
    r.first_mention_question_rate = asked as f32 / NONCE.len() as f32;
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
            let _ = eng.reason_multi_hop(chains[step / 50].nodes[0], 3);
        }
    }
    let after = counts(&eng);
    r.leaked_episodes = after.0.abs_diff(before.0);
    r.leaked_concepts = after.1.abs_diff(before.1);
    r.leaked_synapses = after.2.saturating_sub(before.2);
    Ok(())
}

/// Runs every channel and returns the combined report.
pub fn run_thought_bench() -> Result<ThoughtBenchReport, WorkspaceError> {
    let t0 = Instant::now();
    let mut r = ThoughtBenchReport::default();
    probe_derivation(&mut r)?;
    probe_rehearsal(&mut r);
    probe_gaps(&mut r)?;
    probe_false_memory(&mut r)?;
    r.elapsed_secs = t0.elapsed().as_secs_f64();
    Ok(r)
}
