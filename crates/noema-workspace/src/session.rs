//! Persistent live session management saving/reloading both [`AssociativeMemory`]
//! (CBOR) and [`SyntacticFrameLearner`] (JSON) so online multilingual teaching survives restarts.

use std::fs;
use std::path::{Path, PathBuf};

use noema_memory::{
    AssociativeMemory, DeltaWriteStats, IncrementalMemoryStore, IngestionCursorStore, WalConfig,
};
use serde::{Deserialize, Serialize};

use crate::engine::CognitiveEngine;
use crate::frame_learner::SyntacticFrameLearner;
use crate::grammar_rules::GrammarRuleStore;
use crate::language_learner::LanguageSelfLearner;
use crate::model::{WorkspaceError, WorkspaceModel};
use crate::policy::{ActiveInferencePolicy, PolicyConfig};

/// Canonical filenames inside a saved live `noema` session directory.
#[derive(Debug, Clone)]
pub struct SessionPaths {
    pub memory_path: PathBuf,
    pub frame_learner_path: PathBuf,
    pub grammar_rules_path: PathBuf,
    pub language_learner_path: PathBuf,
    pub workspace_jepa_path: PathBuf,
    pub policy_path: PathBuf,
}

impl SessionPaths {
    /// Resolves `memory.cbor`, `frame_learner.json`, `grammar_rules.json`,
    /// `language_learner.json`, and adapted `.bpk` weights under `dir`.
    pub fn in_dir(dir: &Path) -> Self {
        Self {
            memory_path: dir.join("memory.cbor"),
            frame_learner_path: dir.join("frame_learner.json"),
            grammar_rules_path: dir.join("grammar_rules.json"),
            language_learner_path: dir.join("language_learner.json"),
            workspace_jepa_path: dir.join("workspace_jepa.bpk"),
            policy_path: dir.join("policy.bpk"),
        }
    }

    /// Returns `true` when at least the serialized memory snapshot exists in `dir`.
    pub fn exists(&self) -> bool {
        self.memory_path.is_file()
    }
}

/// Summary of neural weights restored from a saved live session directory.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SessionNeuralLoadReport {
    pub loaded_jepa: bool,
    pub loaded_policy: bool,
    pub loaded_dynamic_rims: usize,
    pub loaded_perceptual_adapters: usize,
    pub loaded_grammar_rules: bool,
    pub loaded_language_learner: bool,
}

/// Telemetry returned after one non-blocking incremental session checkpoint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IncrementalSaveReport {
    pub delta_stats: DeltaWriteStats,
    pub wrote_neural_weights: bool,
    pub wrote_cursors: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct SessionMeta {
    last_neural_updates: u64,
    last_adapter_updates: u64,
    last_rim_count: usize,
    #[serde(default)]
    last_grammar_rules_count: usize,
    #[serde(default)]
    last_language_pivots_count: usize,
}

/// Saves the live `engine`'s [`AssociativeMemory`], [`SyntacticFrameLearner`], dynamic RIM
/// specialists, adapted perceptual adapters, and adapted JEPA/policy checkpoints to `dir`.
pub fn save_live_session(
    engine: &CognitiveEngine,
    dir: &Path,
) -> Result<SessionPaths, WorkspaceError> {
    let paths = SessionPaths::in_dir(dir);
    engine.memory().save_cbor(&paths.memory_path)?;
    let wal = IncrementalMemoryStore::wal_path(dir);
    if wal.is_file() {
        let _ = fs::remove_file(&wal);
    }
    engine.frame_learner().save_json(&paths.frame_learner_path)?;
    engine.grammar_rules().save_json(&paths.grammar_rules_path)?;
    engine
        .language_learner()
        .save_json(&paths.language_learner_path)?;
    engine.rim_pool().save_to_dir(dir)?;
    if engine.perceptual_adapter_updates() > 0 {
        engine.perceptual_adapters().save_to_dir(dir)?;
    }
    if engine.neural_plasticity_updates() > 0 {
        engine.model().save_checkpoint(&paths.workspace_jepa_path)?;
        engine.policy().save_checkpoint(&paths.policy_path)?;
    }
    Ok(paths)
}

/// Appends an incremental WAL delta (or compacts back into `memory.cbor`), skips unchanged
/// neural `.bpk` rewrites, and optionally persists resumable dataset [`IngestionCursorStore`]s.
pub fn save_incremental_session(
    engine: &mut CognitiveEngine,
    dir: &Path,
    cursors: Option<&IngestionCursorStore>,
    wal_cfg: &WalConfig,
) -> Result<IncrementalSaveReport, WorkspaceError> {
    fs::create_dir_all(dir)
        .map_err(|e| WorkspaceError::Store(format!("failed creating session dir: {e}")))?;

    let epoch = engine.epoch();
    let delta_stats =
        IncrementalMemoryStore::append_delta(dir, engine.memory_mut(), epoch, wal_cfg)?;

    let paths = SessionPaths::in_dir(dir);
    if delta_stats.compacted || !paths.frame_learner_path.is_file() {
        engine.frame_learner().save_json(&paths.frame_learner_path)?;
    }
    let meta_path = dir.join("session_meta.json");
    let mut meta: SessionMeta = fs::read(&meta_path)
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        .unwrap_or_default();

    let grammar_count = engine.grammar_rules().active_rule_count();
    let pivots_count = engine.language_learner().total_bound_pivots();
    let mut meta_changed = false;
    if grammar_count != meta.last_grammar_rules_count || !paths.grammar_rules_path.is_file() {
        engine.grammar_rules().save_json(&paths.grammar_rules_path)?;
        meta.last_grammar_rules_count = grammar_count;
        meta_changed = true;
    }
    if pivots_count != meta.last_language_pivots_count || !paths.language_learner_path.is_file() {
        engine
            .language_learner()
            .save_json(&paths.language_learner_path)?;
        meta.last_language_pivots_count = pivots_count;
        meta_changed = true;
    }

    let neural_updates = engine.neural_plasticity_updates();
    let adapter_updates = engine.perceptual_adapter_updates();
    let rim_count = engine.dynamic_specialist_count();
    let mut wrote_neural_weights = false;

    if neural_updates > meta.last_neural_updates {
        engine.model().save_checkpoint(&paths.workspace_jepa_path)?;
        engine.policy().save_checkpoint(&paths.policy_path)?;
        meta.last_neural_updates = neural_updates;
        wrote_neural_weights = true;
    }
    if adapter_updates > meta.last_adapter_updates {
        engine.perceptual_adapters().save_to_dir(dir)?;
        meta.last_adapter_updates = adapter_updates;
        wrote_neural_weights = true;
    }
    if rim_count != meta.last_rim_count {
        engine.rim_pool().save_to_dir(dir)?;
        meta.last_rim_count = rim_count;
        wrote_neural_weights = true;
    }

    if wrote_neural_weights || meta_changed || delta_stats.compacted || !meta_path.is_file() {
        let tmp = meta_path.with_extension("json.part");
        let bytes = serde_json::to_vec_pretty(&meta)
            .map_err(|e| WorkspaceError::Store(format!("failed serializing session meta: {e}")))?;
        fs::write(&tmp, bytes)
            .map_err(|e| WorkspaceError::Store(format!("failed writing session meta: {e}")))?;
        fs::rename(&tmp, &meta_path)
            .map_err(|e| WorkspaceError::Store(format!("failed renaming session meta: {e}")))?;
    }

    let wrote_cursors = if let Some(c) = cursors {
        c.save_json(&dir.join("cursors.json"))?;
        true
    } else {
        false
    };

    Ok(IncrementalSaveReport {
        delta_stats,
        wrote_neural_weights,
        wrote_cursors,
    })
}

/// Restores adapted `workspace_jepa.bpk`, `policy.bpk`, and dynamic RIM specialists from `dir`
/// into an initialized `engine`.
pub fn load_session_neural_state_into_engine(
    engine: &mut CognitiveEngine,
    dir: &Path,
) -> Result<SessionNeuralLoadReport, WorkspaceError> {
    let paths = SessionPaths::in_dir(dir);
    let device = engine.device().clone();
    let cfg = engine.workspace_config().clone();
    let mut report = SessionNeuralLoadReport::default();

    if paths.workspace_jepa_path.is_file() {
        let model = WorkspaceModel::new(&cfg, &device).load_checkpoint(&paths.workspace_jepa_path)?;
        engine.replace_workspace_model(model);
        report.loaded_jepa = true;
    }
    if paths.policy_path.is_file() {
        let policy = ActiveInferencePolicy::new(&PolicyConfig::for_dim(cfg.dim), &device)
            .load_checkpoint(&paths.policy_path)?;
        engine.replace_policy(policy);
        report.loaded_policy = true;
    }
    report.loaded_dynamic_rims = load_dynamic_rims_into_engine(engine, dir)?;
    report.loaded_perceptual_adapters = engine.perceptual_adapters_mut().load_from_dir(dir, &device)?;
    let (loaded_grammar, loaded_lang_learner) = load_session_grammar_and_learner(engine, dir)?;
    report.loaded_grammar_rules = loaded_grammar;
    report.loaded_language_learner = loaded_lang_learner;
    Ok(report)
}

/// Restores optional persisted [`GrammarRuleStore`] (`grammar_rules.json`) and
/// [`LanguageSelfLearner`] (`language_learner.json`) sidecars from `dir` into `engine`,
/// leaving seeded defaults untouched if absent (strict backwards compatibility).
pub fn load_session_grammar_and_learner(
    engine: &mut CognitiveEngine,
    dir: &Path,
) -> Result<(bool, bool), WorkspaceError> {
    let paths = SessionPaths::in_dir(dir);
    let loaded_grammar = if paths.grammar_rules_path.is_file() {
        let store = GrammarRuleStore::load_json(&paths.grammar_rules_path)?;
        *engine.grammar_rules_mut() = store;
        true
    } else {
        false
    };
    let loaded_learner = if paths.language_learner_path.is_file() {
        let learner = LanguageSelfLearner::load_json(&paths.language_learner_path)?;
        *engine.language_learner_mut() = learner;
        true
    } else {
        false
    };
    Ok((loaded_grammar, loaded_learner))
}

/// Loads previously persisted dynamic RIM specialists from `dir` into `engine` and resizes
/// its `rim_states` tensor cleanly. Returns the number of loaded dynamic specialists.
pub fn load_dynamic_rims_into_engine(
    engine: &mut CognitiveEngine,
    dir: &Path,
) -> Result<usize, WorkspaceError> {
    let device = engine.device().clone();
    let count = engine.rim_pool_mut().load_from_dir(dir, &device)?;
    engine.sync_rim_states_shape();
    Ok(count)
}

/// Loads a previously saved [`AssociativeMemory`] and [`SyntacticFrameLearner`] from `dir`,
/// returning `Ok(None)` if no session snapshot exists yet.
pub fn load_live_session(
    dir: &Path,
) -> Result<Option<(AssociativeMemory, SyntacticFrameLearner)>, WorkspaceError> {
    let paths = SessionPaths::in_dir(dir);
    if !paths.memory_path.is_file() {
        return Ok(None);
    }
    let (memory, _wal_report) = IncrementalMemoryStore::load_with_wal(dir)?;
    let learner = if paths.frame_learner_path.is_file() {
        SyntacticFrameLearner::load_json(&paths.frame_learner_path)?
    } else {
        SyntacticFrameLearner::new()
    };
    Ok(Some((memory, learner)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::prelude::Device;
    use noema_core::{CognitiveAction, LanguageTag, PartOfSpeech, SemanticCategory, SensoryInput};
    use noema_memory::seed_english_lexicon;

    use crate::model::{WorkspaceConfig, WorkspaceModel};

    #[test]
    fn live_session_save_and_reload_preserves_online_portuguese_learning() {
        let device = Device::flex();
        device.seed(42);
        let config = WorkspaceConfig::default();
        let en = LanguageTag::en();
        let pt = LanguageTag::pt();

        let session_dir = std::env::temp_dir().join(format!(
            "noema_live_session_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&session_dir);

        let beach_id;
        let miravela_id;
        {
            let mem = seed_english_lexicon(config.dim);
            let beach_vis = {
                let cid = mem.lookup_lexeme(&en, "beach").unwrap()[0].0;
                mem.visual_prototype(cid).unwrap().to_vec()
            };
            beach_id = mem.lookup_lexeme(&en, "beach").unwrap()[0].0;

            let model = WorkspaceModel::new(&config, &device);
            let mut engine = CognitiveEngine::new(model, mem, config.clone(), device.clone());

            // Teach Portuguese online via multimodal episode, translation binding, and syntax.
            engine
                .step(SensoryInput::MultimodalEpisode {
                    lang: pt.clone(),
                    text: "praia".to_string(),
                    visual_embedding: beach_vis,
                })
                .unwrap();
            engine
                .memory_mut()
                .bind_translation_online(&en, "walk", &pt, "caminhar", Some(PartOfSpeech::MotionVerb));
            engine
                .memory_mut()
                .bind_translation_online(&en, "to", &pt, "para", Some(PartOfSpeech::SpatialPreposition));

            let t = engine
                .step(SensoryInput::Utterance {
                    lang: en.clone(),
                    text: "she walked toward miravela".to_string(),
                })
                .unwrap();
            miravela_id = t
                .actions
                .iter()
                .find_map(|a| match a {
                    CognitiveAction::InduceConcept {
                        surface,
                        category: SemanticCategory::Location,
                        assigned_id,
                        ..
                    } if surface == "miravela" => Some(*assigned_id),
                    _ => None,
                })
                .expect("expected miravela to induce");

            save_live_session(&engine, &session_dir).expect("save_live_session succeeds");
        }

        let (reloaded_mem, reloaded_learner) = load_live_session(&session_dir)
            .expect("load succeeds")
            .expect("session exists");
        let _ = std::fs::remove_dir_all(&session_dir);

        let reloaded_model = WorkspaceModel::new(&config, &device);
        let mut engine2 = CognitiveEngine::new(reloaded_model, reloaded_mem, config, device)
            .with_frame_learner(reloaded_learner);

        assert_eq!(
            engine2
                .memory()
                .resolve_lexeme_with_hint(&pt, "praia", Some(PartOfSpeech::Noun))[0]
                .0,
            beach_id
        );
        let tel_pt = engine2
            .step(SensoryInput::Utterance {
                lang: pt,
                text: "praia".to_string(),
            })
            .expect("reloaded engine responds to Portuguese");
        assert!(tel_pt
            .active_concepts
            .iter()
            .any(|(cid, _, _)| *cid == beach_id));
        assert_eq!(
            engine2.memory().resolve_lexeme(&en, "miravela")[0].0,
            miravela_id
        );
    }

    #[test]
    fn live_session_preserves_l3_grammar_and_language_learner() {
        use crate::grammar_rules::GrammarRuleKind;

        let device = Device::flex();
        device.seed(7);
        let config = WorkspaceConfig::default();
        let en = LanguageTag::en();
        let zz = LanguageTag::new("zz");

        let session_dir = std::env::temp_dir().join(format!(
            "noema_live_l3_state_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&session_dir);

        let dog_id;
        {
            let mem = seed_english_lexicon(config.dim);
            dog_id = mem.lookup_lexeme(&en, "dog").unwrap()[0].0;
            let model = WorkspaceModel::new(&config, &device);
            let mut engine = CognitiveEngine::new(model, mem, config.clone(), device.clone());
            engine
                .grammar_rules_mut()
                .add_rule(zz.clone(), GrammarRuleKind::DeterminerRule { surface: "zor".to_string() }, 5);
            let mut lrn = LanguageSelfLearner::new(1.0);
            lrn.observe_perceptual_pivot(engine.memory_mut(), &zz, "bork", dog_id, 1.0);
            lrn.observe_perceptual_pivot(engine.memory_mut(), &zz, "bork", dog_id, 1.0);
            *engine.language_learner_mut() = lrn;
            save_live_session(&engine, &session_dir).expect("save succeeds");
        }

        let (mem2, fl2) = load_live_session(&session_dir)
            .expect("load ok")
            .expect("session exists");
        let model2 = WorkspaceModel::new(&config, &device);
        let mut engine2 =
            CognitiveEngine::new(model2, mem2, config, device).with_frame_learner(fl2);
        let rep = load_session_neural_state_into_engine(&mut engine2, &session_dir)
            .expect("load neural+l3 state ok");
        let _ = std::fs::remove_dir_all(&session_dir);

        assert!(rep.loaded_grammar_rules);
        assert!(rep.loaded_language_learner);
        assert!(engine2.grammar_rules().is_determiner(&zz, "zor"));
        assert_eq!(engine2.language_learner().bound_pivot_count(&zz), 1);
    }
}
