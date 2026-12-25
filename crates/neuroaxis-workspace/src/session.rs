//! Persistent live session management saving/reloading both [`AssociativeMemory`]
//! (CBOR) and [`SyntacticFrameLearner`] (JSON) so online multilingual teaching survives restarts.

use std::fs;
use std::path::{Path, PathBuf};

use burn::prelude::Device;
use neuroaxis_core::DEFAULT_CONCEPT_DIM;
use neuroaxis_memory::{
    AssociativeMemory, DeltaWriteStats, IncrementalMemoryStore, IngestionCursorStore, WalConfig,
};
use serde::{Deserialize, Serialize};

use neuroaxis_grounding::{
    ContextualTextConfig, ContextualTextEncoder, PlausibilityConfig, PlausibilityScorer, SenseHead,
};

use crate::engine::CognitiveEngine;
use crate::frame_learner::SyntacticFrameLearner;
use crate::grammar_rules::GrammarRuleStore;
use crate::jepa_geom::{STASIS_GATE_CKPT_BASENAME, StasisGateModule};
use crate::language_learner::LanguageSelfLearner;
use crate::model::{WorkspaceConfig, WorkspaceError, WorkspaceModel, load_workspace_auto};
use crate::output_router::HostOutputRouterCache;
use crate::policy::{ActiveInferencePolicy, PolicyConfig};
use crate::rim::{RimConfig, RimSpecialistBank};
use crate::sense_head_train::SENSE_HEAD_CKPT;
use crate::speech_decoder::HostSpeechDecoderCache;

/// Canonical filenames inside a saved live `neuroaxis` session directory.
#[derive(Debug, Clone)]
pub struct SessionPaths {
    pub memory_path: PathBuf,
    pub frame_learner_path: PathBuf,
    pub grammar_rules_path: PathBuf,
    pub language_learner_path: PathBuf,
    pub construction_bank_path: PathBuf,
    pub style_recast_state_path: PathBuf,
    pub style_adapters_dir: PathBuf,
    pub workspace_jepa_path: PathBuf,
    pub workspace_jepa_v3_path: PathBuf,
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
            construction_bank_path: dir.join("construction_bank.json"),
            style_recast_state_path: dir.join(crate::style_consolidation::STYLE_RECAST_STATE_FILENAME),
            style_adapters_dir: dir.join(crate::style_consolidation::STYLE_ADAPTERS_DIRNAME),
            workspace_jepa_path: dir.join("workspace_jepa.bpk"),
            workspace_jepa_v3_path: dir.join("workspace_jepa_v3.bpk"),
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

fn workspace_checkpoint_path<'a>(engine: &CognitiveEngine, paths: &'a SessionPaths) -> &'a Path {
    if engine.workspace_config().profile == crate::model::WorkspaceProfile::CoreV3 {
        &paths.workspace_jepa_v3_path
    } else {
        &paths.workspace_jepa_path
    }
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
    engine
        .construction_bank()
        .save_json(&paths.construction_bank_path)
        .map_err(WorkspaceError::Store)?;
    engine
        .style_recast_state()
        .save_json(&paths.style_recast_state_path)?;
    engine.rim_pool().save_to_dir(dir)?;
    if engine.perceptual_adapter_updates() > 0 {
        engine.perceptual_adapters().save_to_dir(dir)?;
    }
    if engine.neural_plasticity_updates() > 0 {
        engine
            .model()
            .save_checkpoint(workspace_checkpoint_path(engine, &paths))?;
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
    if delta_stats.compacted
        || !paths.construction_bank_path.is_file()
        || engine.construction_bank().learned_entry_count() > 0
        || engine.construction_bank().quarantine_len() > 0
    {
        engine
            .construction_bank()
            .save_json(&paths.construction_bank_path)
            .map_err(WorkspaceError::Store)?;
    }
    if delta_stats.compacted
        || !engine.style_recast_state().recast_quarantine.is_empty()
        || !engine.style_recast_state().halting_quarantine.is_empty()
        || engine.style_recast_state().halting_prefs.consolidated_updates > 0
        || engine.style_recast_state().consolidated_recast_count > 0
    {
        engine
            .style_recast_state()
            .save_json(&paths.style_recast_state_path)?;
    }

    let neural_updates = engine.neural_plasticity_updates();
    let adapter_updates = engine.perceptual_adapter_updates();
    let rim_count = engine.dynamic_specialist_count();
    let mut wrote_neural_weights = false;

    if neural_updates > meta.last_neural_updates {
        engine
            .model()
            .save_checkpoint(workspace_checkpoint_path(engine, &paths))?;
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

    if cfg.profile == crate::model::WorkspaceProfile::CoreV3 {
        if paths.workspace_jepa_v3_path.is_file() {
            let model =
                WorkspaceModel::new(&cfg, &device).load_checkpoint(&paths.workspace_jepa_v3_path)?;
            engine.replace_workspace_model(model);
            report.loaded_jepa = true;
        }
    } else if paths.workspace_jepa_path.is_file() {
        let model =
            WorkspaceModel::new(&cfg, &device).load_checkpoint(&paths.workspace_jepa_path)?;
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
        let mut store = GrammarRuleStore::load_json(&paths.grammar_rules_path)?;
        // Merge newly seeded EN/PT defaults (e.g. M97 deixis, M124-7 pragmatic cues) into older sessions.
        store.merge_missing_seeded_defaults();
        store.merge_missing_multilingual_dialogue_rules();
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
    if paths.construction_bank_path.is_file() {
        if let Ok(bank) =
            crate::construction_bank::EpisodicConstructionBank::load_json(&paths.construction_bank_path)
        {
            engine.set_construction_bank(bank);
        }
    }
    if paths.style_recast_state_path.is_file() {
        if let Ok(style_state) =
            crate::style_consolidation::StyleRecastState::load_json(&paths.style_recast_state_path)
        {
            engine.set_style_recast_state(style_state);
        }
    }
    Ok((loaded_grammar, loaded_learner))
}

/// Builds a [`CognitiveEngine`] from pre-trained checkpoints in `ckpt_dir` (`JEPA-2 Core v3` by
/// default via [`load_workspace_auto`], `RIM`, `Policy`, `SpeechDecoder`, `OutputRouter`,
/// `ContextualTextEncoder`, `StasisGate`, `PlausibilityScorer`, `SyntacticFrameLearner`, and
/// modular `M65b` language packs), registering core self-model capabilities.
pub fn build_configured_engine_from_dir(
    mem: AssociativeMemory,
    ckpt_dir: &Path,
    session_frame_learner: Option<SyntacticFrameLearner>,
    prefer_core_v3: bool,
    device: Device,
) -> Result<CognitiveEngine, WorkspaceError> {
    let dim = mem.dim();
    let infer_device = device.clone().without_autodiff();
    let (ws_model, ws_cfg) = if dim == DEFAULT_CONCEPT_DIM {
        load_workspace_auto(ckpt_dir, dim, prefer_core_v3, &infer_device)
    } else {
        let cfg = if prefer_core_v3 {
            WorkspaceConfig::core_v3(dim)
        } else {
            WorkspaceConfig::compact(dim)
        };
        (WorkspaceModel::new(&cfg, &infer_device), cfg)
    };

    let mut engine = CognitiveEngine::new(ws_model, mem, ws_cfg, device);
    if dim == DEFAULT_CONCEPT_DIM {
        let rim_p = ckpt_dir.join(format!("rim_specialists_{dim}d.bpk"));
        if rim_p.is_file() {
            let rim = RimSpecialistBank::new(&RimConfig::for_dim(dim), &infer_device)
                .load_checkpoint(&rim_p)?;
            engine = engine.with_rim_bank(rim);
        }
        let pol_p = ckpt_dir.join(format!("policy_{dim}d.bpk"));
        if pol_p.is_file() {
            let pol = ActiveInferencePolicy::new(&PolicyConfig::for_dim(dim), &infer_device)
                .load_checkpoint(&pol_p)?;
            engine = engine.with_policy(pol);
        }
        let speech_p = ckpt_dir.join(format!("speech_decoder_{dim}d.bpk"));
        if speech_p.is_file() {
            let dec = HostSpeechDecoderCache::load_checkpoint(&speech_p, dim, &infer_device)?;
            engine = engine.with_speech_decoder(dec);
        }
        let router_p = ckpt_dir.join(format!("output_router_{dim}d.bpk"));
        if router_p.is_file() {
            let router = HostOutputRouterCache::load_checkpoint(&router_p, dim, &infer_device)?;
            engine = engine.with_output_router(router);
        }
        let ctx_text_p = ckpt_dir.join(format!("contextual_text_{dim}d.bpk"));
        if ctx_text_p.is_file() {
            if let Ok(ctx_enc) =
                ContextualTextEncoder::new(&ContextualTextConfig::for_dim(dim), &infer_device)
                    .load_checkpoint(&ctx_text_p)
            {
                engine = engine.with_contextual_text_encoder(ctx_enc);
            }
        }
        // M124-3: Keep `SenseHead` auto-loading aligned with `EvalConfig::default().use_sense_head`
        // (false until `M124-8` clears A/B). Opt in explicitly via `NEUROAXIS_USE_SENSE_HEAD=1`.
        if std::env::var("NEUROAXIS_USE_SENSE_HEAD").ok().as_deref() == Some("1") {
            let sense_p = ckpt_dir.join(SENSE_HEAD_CKPT);
            if sense_p.is_file() {
                if let Ok(head) = SenseHead::new(dim, &infer_device).load_checkpoint(&sense_p) {
                    engine = engine.with_sense_head(head);
                }
            }
        }
        let wernicke_p = ckpt_dir.join(format!("wernicke_{dim}d.bpk"));
        if wernicke_p.is_file() {
            if let Ok(w) = crate::wernicke::load_wernicke_from_path(&wernicke_p, &infer_device) {
                engine = engine.with_wernicke(w);
            }
        }
        let director_p = ckpt_dir.join(format!("discourse_director_{dim}d.bpk"));
        if director_p.is_file() {
            if let Ok(dir) = crate::discourse_director::load_discourse_director_from_path(
                &director_p,
                &infer_device,
            ) {
                engine = engine.with_discourse_director(dir);
            }
        }
        if let Ok(Some(fh)) =
            crate::fusion_hygiene::HostFusionHygieneCache::load_from_checkpoint(
                ckpt_dir,
                &infer_device,
            )
        {
            engine = engine.with_fusion_hygiene(fh);
        }
        let stasis_p = ckpt_dir.join(format!("{STASIS_GATE_CKPT_BASENAME}_{dim}d.bpk"));
        if stasis_p.is_file() {
            if let Ok(sg) = StasisGateModule::new(dim, &infer_device).load_checkpoint(&stasis_p) {
                engine = engine.with_stasis_gate(sg);
            }
        }
        let plaus_p = ckpt_dir.join(format!("plausibility_{dim}d.bpk"));
        if plaus_p.is_file() {
            if let Ok(pl) =
                PlausibilityScorer::new(&PlausibilityConfig::for_dim(dim), &infer_device)
                    .load_checkpoint(&plaus_p)
            {
                engine = engine.with_plausibility_scorer(pl);
            }
        }
    }

    if let Some(fl) = session_frame_learner {
        engine = engine.with_frame_learner(fl);
    } else {
        let frame_p = ckpt_dir.join(format!("frame_learner_{dim}d.json"));
        if frame_p.is_file() {
            let fl = SyntacticFrameLearner::load_json(&frame_p)?;
            engine = engine.with_frame_learner(fl);
        }
    }

    // Load modular M65b language packs as defaults before any session-local override.
    let grammar_p = ckpt_dir.join(format!("grammar_rules_{dim}d.json"));
    if grammar_p.is_file() {
        if let Ok(mut store) = GrammarRuleStore::load_json(&grammar_p) {
            store.merge_missing_seeded_defaults();
            store.merge_missing_multilingual_dialogue_rules();
            *engine.grammar_rules_mut() = store;
        }
    }
    let learner_p = ckpt_dir.join(format!("language_learner_{dim}d.json"));
    if learner_p.is_file() {
        if let Ok(ll) = LanguageSelfLearner::load_json(&learner_p) {
            *engine.language_learner_mut() = ll;
        }
    }
    let bank_p = ckpt_dir.join("construction_bank.json");
    if bank_p.is_file() {
        let bank = crate::construction_bank::EpisodicConstructionBank::load_or_default(&bank_p);
        engine.set_construction_bank(bank);
    }

    let ep = engine.epoch();
    engine
        .self_model_mut()
        .set_capability("text_io", true, ep, "active interactive text pipeline");
    Ok(engine)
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
    use neuroaxis_core::{CognitiveAction, LanguageTag, PartOfSpeech, SemanticCategory, SensoryInput};
    use neuroaxis_memory::seed_english_lexicon;

    use crate::model::{WorkspaceConfig, WorkspaceModel};

    #[test]
    fn live_session_save_and_reload_preserves_online_portuguese_learning() {
        let device = Device::flex();
        device.seed(42);
        let config = WorkspaceConfig::default();
        let en = LanguageTag::en();
        let pt = LanguageTag::pt();

        let session_dir = std::env::temp_dir().join(format!(
            "neuroaxis_live_session_test_{}",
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
            "neuroaxis_live_l3_state_test_{}",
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

    #[test]
    fn build_configured_engine_loads_discourse_director_and_fusion_hygiene_and_ruminates() {
        use crate::discourse_director::{
            DiscourseDirector, DiscourseDirectorConfig, DiscourseDirectorMeta,
            save_discourse_director_meta,
        };
        use crate::fusion_hygiene::{
            FUSION_HYGIENE_CKPT_BASENAME, FUSION_HYGIENE_META_BASENAME, FusionHygieneAdapter,
            FusionHygieneConfig,
        };

        let device = Device::flex();
        device.seed(11);
        let dim = DEFAULT_CONCEPT_DIM;
        let ckpt_dir = std::env::temp_dir().join(format!(
            "neuroaxis_session_m109_m119_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&ckpt_dir);
        fs::create_dir_all(&ckpt_dir).expect("mkdir ckpt_dir");

        let dd_cfg = DiscourseDirectorConfig {
            dim,
            num_slots: WorkspaceConfig::compact(dim).num_slots,
            hidden_dim: 32,
            max_horizon: 3,
            num_actions: 3,
        };
        let dd = DiscourseDirector::new(&dd_cfg, &device);
        dd.save_checkpoint(&ckpt_dir.join(format!("discourse_director_{dim}d.bpk")))
            .expect("save director ckpt");
        save_discourse_director_meta(
            &DiscourseDirectorMeta {
                config: dd_cfg,
                ..Default::default()
            },
            &ckpt_dir.join(format!("discourse_director_{dim}d.meta.json")),
        )
        .expect("save director meta");

        let fh_cfg = FusionHygieneConfig {
            dim,
            private_dim: 16,
            hidden_dim: 32,
            num_streams: 3,
            ..Default::default()
        };
        let fh = FusionHygieneAdapter::new(&fh_cfg, &device);
        fh.save_checkpoint(&ckpt_dir.join(FUSION_HYGIENE_CKPT_BASENAME))
            .expect("save fusion hygiene ckpt");
        let fh_meta = fh.build_meta(&fh_cfg, 1, 7, 0.5).expect("build fh meta");
        fs::write(
            ckpt_dir.join(FUSION_HYGIENE_META_BASENAME),
            serde_json::to_string(&fh_meta).expect("serialize fh meta"),
        )
        .expect("write fh meta");

        let mem = AssociativeMemory::new(dim);
        let before_concepts = mem.concept_count();
        let before_episodes = mem.episode_count();
        let before_synapses = mem.total_synapse_count();

        let mut engine = build_configured_engine_from_dir(mem, &ckpt_dir, None, false, device)
            .expect("build_configured_engine_from_dir ok");
        let _ = fs::remove_dir_all(&ckpt_dir);

        assert!(engine.discourse_director().is_some());
        assert!(engine.fusion_hygiene().is_some());

        let traj = engine
            .ruminate_discourse_background(&LanguageTag::en(), "obsidian")
            .expect("background rumination succeeds with loaded director");
        assert!(traj.is_imagination);
        assert_eq!(engine.memory().concept_count(), before_concepts);
        assert_eq!(engine.memory().episode_count(), before_episodes);
        assert_eq!(engine.memory().total_synapse_count(), before_synapses);
    }
}
