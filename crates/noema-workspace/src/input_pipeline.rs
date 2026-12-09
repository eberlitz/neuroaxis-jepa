//! Symmetric per-modality input pipelines mapping heterogeneous raw sensory channels
//! (`text`, `vision`, `audio`, `motor`, `sensor`, ...) into uniform [`SensoryFrame`] packets
//! and nameless [`ConceptId`] representations in [`AssociativeMemory`].

use noema_core::{
    CognitiveAction, ConceptId, LanguageTag, ModalityId, SensoryFrame, deterministic_unit_vec,
    l2_norm, l2_normalize, stable_hash,
};
use noema_memory::AssociativeMemory;

use crate::model::WorkspaceError;

/// Shared 4-stage front-end contract implemented independently by each sensory modality:
/// preprocess -> encode `dim`-vector -> match/induce nameless concept -> emit [`SensoryFrame`].
pub trait InputPipeline {
    type RawInput;

    fn modality(&self) -> ModalityId;

    fn encode_frame(&self, raw: Self::RawInput, dim: usize) -> Result<SensoryFrame, WorkspaceError>;
}

/// Outcome of Stage 3+4 resolution for one non-verbal perceptual frame against [`AssociativeMemory`].
#[derive(Debug, Clone)]
pub struct PerceptualFrameOutcome {
    pub concept_id: ConceptId,
    pub similarity: f32,
    pub was_induced: bool,
    pub modality_vec: Vec<f32>,
    pub actions: Vec<CognitiveAction>,
}

/// Default cosine similarity threshold above which a repeated stimulus hits an existing
/// modality prototype instead of minting a new nameless concept.
pub fn default_match_threshold(modality: &ModalityId) -> f32 {
    if modality.as_str() == "vision" || modality.as_str() == "video" {
        0.58
    } else {
        0.68
    }
}

/// Locality-preserving Johnson-Lindenstrauss projection from raw numeric bands/telemetry into a
/// unit-normalized `dim`-dimensional conceptual space vector.
pub fn project_numeric_bands(
    modality: &ModalityId,
    values: &[f32],
    dim: usize,
) -> Result<Vec<f32>, WorkspaceError> {
    if dim == 0 || values.is_empty() {
        return Err(WorkspaceError::InvalidConfig(format!(
            "cannot encode empty values or zero dim for modality '{}'",
            modality
        )));
    }
    let norm_in = l2_normalize(values);
    if l2_norm(&norm_in) <= 1e-6 {
        return Err(WorkspaceError::InvalidConfig(format!(
            "zero-energy numeric signal cannot be projected for modality '{}'",
            modality
        )));
    }

    let mut out = vec![0.0f32; dim];
    for (idx, &v) in norm_in.iter().enumerate() {
        if !v.is_finite() || v.abs() <= 1e-6 {
            continue;
        }
        let mut key = Vec::with_capacity(modality.as_str().len() + 16);
        key.extend_from_slice(b"noema:mod_proj:v1:");
        key.extend_from_slice(modality.as_str().as_bytes());
        key.push(b':');
        key.extend_from_slice(&(idx as u64).to_le_bytes());
        let basis = deterministic_unit_vec(stable_hash(&key), dim);
        for (dst, &b) in out.iter_mut().zip(basis.iter()) {
            *dst += v * b;
        }
    }
    let unit = l2_normalize(&out);
    if l2_norm(&unit) <= 1e-6 {
        return Err(WorkspaceError::InvalidConfig(format!(
            "degenerate projected vector for modality '{}'",
            modality
        )));
    }
    Ok(unit)
}

/// Text front-end pipeline wrapping raw utterances in `default_lang` into [`SensoryFrame`].
#[derive(Debug, Clone)]
pub struct TextInputPipeline {
    pub default_lang: LanguageTag,
}

impl TextInputPipeline {
    pub fn new(default_lang: LanguageTag) -> Self {
        Self { default_lang }
    }
}

impl InputPipeline for TextInputPipeline {
    type RawInput = String;

    fn modality(&self) -> ModalityId {
        ModalityId::text()
    }

    fn encode_frame(&self, raw: Self::RawInput, dim: usize) -> Result<SensoryFrame, WorkspaceError> {
        let trimmed = raw.trim().to_string();
        if trimmed.is_empty() {
            return Err(WorkspaceError::InvalidConfig(
                "text input pipeline received empty utterance".to_string(),
            ));
        }
        Ok(SensoryFrame {
            modality: ModalityId::text(),
            embedding: vec![0.0; dim],
            raw_features: None,
            text: Some((self.default_lang.clone(), trimmed.clone())),
            salience: 1.0,
            source_summary: Some(format!("TextFrame({}): \"{}\"", self.default_lang, trimmed)),
        })
    }
}

/// Vision front-end pipeline normalizing dense visual feature vectors into [`SensoryFrame`].
#[derive(Debug, Clone, Default)]
pub struct VisionInputPipeline;

impl VisionInputPipeline {
    pub fn new() -> Self {
        Self
    }

    /// Optional text label caption helper (`Some((lang, caption))`) when training/teaching visually.
    pub fn encode_captioned(
        &self,
        embedding: Vec<f32>,
        caption: Option<(LanguageTag, String)>,
        dim: usize,
    ) -> Result<SensoryFrame, WorkspaceError> {
        if embedding.len() != dim || l2_norm(&embedding) <= 1e-4 {
            return Err(WorkspaceError::InvalidConfig(format!(
                "vision frame expected non-zero {dim}d vector (got len={})",
                embedding.len()
            )));
        }
        Ok(SensoryFrame {
            modality: ModalityId::vision(),
            embedding: l2_normalize(&embedding),
            raw_features: None,
            text: caption,
            salience: 1.0,
            source_summary: Some(format!("VisionFrame(dim={dim})")),
        })
    }
}

impl InputPipeline for VisionInputPipeline {
    type RawInput = Vec<f32>;

    fn modality(&self) -> ModalityId {
        ModalityId::vision()
    }

    fn encode_frame(&self, raw: Self::RawInput, dim: usize) -> Result<SensoryFrame, WorkspaceError> {
        self.encode_captioned(raw, None, dim)
    }
}

/// Audio front-end pipeline projecting raw frequency-band energies into `256d` perceptual frames.
#[derive(Debug, Clone, Default)]
pub struct AudioInputPipeline;

impl AudioInputPipeline {
    pub fn new() -> Self {
        Self
    }
}

impl InputPipeline for AudioInputPipeline {
    type RawInput = Vec<f32>;

    fn modality(&self) -> ModalityId {
        ModalityId::audio()
    }

    fn encode_frame(&self, raw: Self::RawInput, dim: usize) -> Result<SensoryFrame, WorkspaceError> {
        let emb = project_numeric_bands(&ModalityId::audio(), &raw, dim)?;
        Ok(SensoryFrame {
            modality: ModalityId::audio(),
            embedding: emb,
            raw_features: None,
            text: None,
            salience: 1.0,
            source_summary: Some(format!("AudioFrame(bands={})", raw.len())),
        })
    }
}

/// Generic numeric telemetry pipeline supporting electronics sensors, IMUs, or motor feedback.
#[derive(Debug, Clone)]
pub struct SensorInputPipeline {
    modality: ModalityId,
}

impl SensorInputPipeline {
    pub fn new(modality: ModalityId) -> Self {
        Self { modality }
    }

    pub fn sensor() -> Self {
        Self::new(ModalityId::sensor())
    }

    pub fn motor() -> Self {
        Self::new(ModalityId::motor())
    }
}

impl InputPipeline for SensorInputPipeline {
    type RawInput = Vec<f32>;

    fn modality(&self) -> ModalityId {
        self.modality.clone()
    }

    fn encode_frame(&self, raw: Self::RawInput, dim: usize) -> Result<SensoryFrame, WorkspaceError> {
        let emb = project_numeric_bands(&self.modality, &raw, dim)?;
        Ok(SensoryFrame {
            modality: self.modality.clone(),
            embedding: emb,
            raw_features: None,
            text: None,
            salience: 1.0,
            source_summary: Some(format!("{}Frame(channels={})", self.modality, raw.len())),
        })
    }
}

/// Resolves a perceptual [`SensoryFrame`] against [`AssociativeMemory`], reusing an existing
/// modality prototype above threshold or minting a brand-new nameless concept when unfamiliar.
pub fn process_perceptual_frame(
    memory: &mut AssociativeMemory,
    frame: &SensoryFrame,
    active_neighbors: &[(ConceptId, f32)],
    epoch: u64,
) -> Result<PerceptualFrameOutcome, WorkspaceError> {
    let threshold = default_match_threshold(&frame.modality);
    let (concept_id, similarity, was_induced) = memory.match_or_induce_perceptual_concept(
        frame.modality.clone(),
        &frame.embedding,
        threshold,
        active_neighbors,
        epoch,
    )?;

    let modality_vec = memory
        .concept_embedding(concept_id)
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| l2_normalize(&frame.embedding));
    let mut actions = Vec::new();
    if was_induced {
        actions.push(CognitiveAction::InducePerceptualConcept {
            modality: frame.modality.clone(),
            assigned_id: concept_id,
        });
    }

    Ok(PerceptualFrameOutcome {
        concept_id,
        similarity,
        was_induced,
        modality_vec,
        actions,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use noema_memory::seed_english_lexicon;

    #[test]
    fn audio_and_sensor_pipelines_mint_and_reidentify_nameless_concepts() {
        let mut mem = seed_english_lexicon(256);
        let audio_pipe = AudioInputPipeline::new();
        let sensor_pipe = SensorInputPipeline::sensor();

        // Novel audio pattern mints a nameless audio concept.
        let bark_a = audio_pipe
            .encode_frame(vec![0.1, 0.85, 0.72, 0.25, 0.1, 0.4, 0.15, 0.05], 256)
            .expect("audio frame encodes");
        let out1 = process_perceptual_frame(&mut mem, &bark_a, &[], 1)
            .expect("first audio frame succeeds");
        assert!(out1.was_induced);
        assert!(mem.is_nameless(out1.concept_id));
        assert_eq!(out1.actions.len(), 1);

        // Noisy repeat of the same audio signature re-identifies the SAME nameless concept.
        let bark_b = audio_pipe
            .encode_frame(vec![0.12, 0.81, 0.75, 0.22, 0.12, 0.38, 0.14, 0.06], 256)
            .expect("noisy repeat audio encodes");
        let out2 = process_perceptual_frame(&mut mem, &bark_b, &[], 2)
            .expect("repeat audio resolves");
        assert!(!out2.was_induced);
        assert_eq!(out2.concept_id, out1.concept_id);
        assert!(out2.similarity > 0.75);

        // Distinct sensor signal mints a separate nameless sensor concept.
        let sens_a = sensor_pipe
            .encode_frame(vec![0.95, 0.05, 0.02, 0.88], 256)
            .expect("sensor frame encodes");
        let out_s = process_perceptual_frame(&mut mem, &sens_a, &[], 3)
            .expect("sensor frame succeeds");
        assert!(out_s.was_induced);
        assert_ne!(out_s.concept_id, out1.concept_id);
        assert!(mem.is_nameless(out_s.concept_id));
        assert_eq!(
            mem.concept_modalities(out_s.concept_id),
            vec![ModalityId::sensor()]
        );
    }
}
