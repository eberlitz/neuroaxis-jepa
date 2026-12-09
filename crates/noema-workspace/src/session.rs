//! Persistent live session management saving/reloading both [`AssociativeMemory`]
//! (CBOR) and [`SyntacticFrameLearner`] (JSON) so online multilingual teaching survives restarts.

use std::path::{Path, PathBuf};

use noema_memory::AssociativeMemory;

use crate::engine::CognitiveEngine;
use crate::frame_learner::SyntacticFrameLearner;
use crate::model::{WorkspaceError, WorkspaceModel};
use crate::policy::{ActiveInferencePolicy, PolicyConfig};

/// Canonical filenames inside a saved live `noema` session directory.
#[derive(Debug, Clone)]
pub struct SessionPaths {
    pub memory_path: PathBuf,
    pub frame_learner_path: PathBuf,
    pub workspace_jepa_path: PathBuf,
    pub policy_path: PathBuf,
}

impl SessionPaths {
    /// Resolves `memory.cbor`, `frame_learner.json`, and adapted `.bpk` weights under `dir`.
    pub fn in_dir(dir: &Path) -> Self {
        Self {
            memory_path: dir.join("memory.cbor"),
            frame_learner_path: dir.join("frame_learner.json"),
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
}

/// Saves the live `engine`'s [`AssociativeMemory`], [`SyntacticFrameLearner`], dynamic RIM
/// specialists, adapted perceptual adapters, and adapted JEPA/policy checkpoints to `dir`.
pub fn save_live_session(
    engine: &CognitiveEngine,
    dir: &Path,
) -> Result<SessionPaths, WorkspaceError> {
    let paths = SessionPaths::in_dir(dir);
    engine.memory().save_cbor(&paths.memory_path)?;
    engine.frame_learner().save_json(&paths.frame_learner_path)?;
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
    Ok(report)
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
    let memory = AssociativeMemory::load_cbor(&paths.memory_path)?;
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
}
