//! Burn-powered Global Workspace loop, JEPA latent world-model predictor,
//! and modular cognitive specialists.

pub mod engine;
pub mod model;
pub mod specialists;
pub mod vram_memory;

pub use engine::CognitiveEngine;
pub use model::{WorkspaceConfig, WorkspaceError, WorkspaceModel, train_jepa_steps};
pub use specialists::{MultimodalLanguageSpecialist, SyntacticLocationSpecialist};
pub use vram_memory::VramMemoryIndex;
