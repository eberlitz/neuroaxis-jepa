//! Burn-powered Global Workspace loop, JEPA latent world-model predictor,
//! competitive RIM specialists, and VRAM associative index.

pub mod curriculum_pt;
pub mod engine;
pub mod frame_learner;
pub mod model;
pub mod rim;
pub mod specialists;
pub mod vram_memory;
pub mod world_model;

pub use curriculum_pt::{
    BilingualEvaluationReport, EnglishBaselineSnapshot, PortugueseCurriculumReport,
    capture_english_baseline, evaluate_bilingual_transfer, portuguese_zero_shot_unseen_test_frames,
    run_portuguese_curriculum,
};
pub use engine::CognitiveEngine;
pub use frame_learner::{
    FrameTrainReport, LanguageFrameModel, SyntacticFrameLearner, TARGET_CATEGORIES,
    extract_frame_features,
};
pub use model::{WorkspaceConfig, WorkspaceError, WorkspaceModel, train_jepa_steps};
pub use rim::{
    NUM_SPECIALISTS, RIM_CUE_DIM, RimConfig, RimCueFeatures, RimEpochReport, RimSpecialistBank,
    RimStepOutput, RimTrainConfig, RimTrainingEpisode, build_rim_training_episodes,
    evaluate_rim_specialists, train_rim_specialists,
};
pub use specialists::{
    CausalTemporalSpecialist, InductionPrediction, MultimodalLanguageSpecialist, ResolvedUtterance,
    SpatialVisualSpecialist, SurpriseDetectorSpecialist, SyntacticLocationSpecialist,
    SyntacticRelationalSpecialist, UtteranceAnalysis, ZeroShotBenchmarkReport, ZeroShotTestCase,
    evaluate_zero_shot_generalization, evaluate_zero_shot_with_learner,
    zero_shot_unseen_test_frames,
};
pub use vram_memory::VramMemoryIndex;
pub use world_model::{
    PersistenceProbe, VicRegDiagnostics, VicRegJepaConfig, WorldEpisode, WorldModelEpochReport,
    build_narrative_episodes, evaluate_persistence_probe, evaluate_world_model, train_jepa_bptt,
};
