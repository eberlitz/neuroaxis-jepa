//! Burn-powered Global Workspace loop, JEPA latent world-model predictor,
//! and modular cognitive specialists.

pub mod engine;
pub mod model;
pub mod specialists;
pub mod vram_memory;
pub mod world_model;

pub use engine::CognitiveEngine;
pub use model::{WorkspaceConfig, WorkspaceError, WorkspaceModel, train_jepa_steps};
pub use specialists::{MultimodalLanguageSpecialist, SyntacticLocationSpecialist};
pub use vram_memory::VramMemoryIndex;
pub use world_model::{
    PersistenceProbe, VicRegDiagnostics, VicRegJepaConfig, WorldEpisode, WorldModelEpochReport,
    build_narrative_episodes, evaluate_persistence_probe, evaluate_world_model, train_jepa_bptt,
};
