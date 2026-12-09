//! Burn-powered Global Workspace loop, JEPA latent world-model predictor,
//! competitive RIM specialists, and VRAM associative index.

pub mod engine;
pub mod model;
pub mod rim;
pub mod specialists;
pub mod vram_memory;
pub mod world_model;

pub use engine::CognitiveEngine;
pub use model::{WorkspaceConfig, WorkspaceError, WorkspaceModel, train_jepa_steps};
pub use rim::{
    NUM_SPECIALISTS, RIM_CUE_DIM, RimConfig, RimCueFeatures, RimEpochReport, RimSpecialistBank,
    RimStepOutput, RimTrainConfig, RimTrainingEpisode, build_rim_training_episodes,
    evaluate_rim_specialists, train_rim_specialists,
};
pub use specialists::{
    CausalTemporalSpecialist, InductionPrediction, MultimodalLanguageSpecialist,
    SpatialVisualSpecialist, SurpriseDetectorSpecialist, SyntacticLocationSpecialist,
    SyntacticRelationalSpecialist, UtteranceAnalysis, ZeroShotBenchmarkReport, ZeroShotTestCase,
    evaluate_zero_shot_generalization, zero_shot_unseen_test_frames,
};
pub use vram_memory::VramMemoryIndex;
pub use world_model::{
    PersistenceProbe, VicRegDiagnostics, VicRegJepaConfig, WorldEpisode, WorldModelEpochReport,
    build_narrative_episodes, evaluate_persistence_probe, evaluate_world_model, train_jepa_bptt,
};
