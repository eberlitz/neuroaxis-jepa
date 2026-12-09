//! Continuous stream-of-consciousness cognitive loop (`CognitiveEngine`).

use std::collections::HashMap;

use burn::prelude::*;
use burn::tensor::TensorData;
use noema_core::{
    CognitiveAction, ConceptId, EpochTelemetry, LanguageTag, SensoryInput, blend_unit_vecs,
    l2_distance, l2_norm, l2_normalize,
};
use noema_memory::AssociativeMemory;

use crate::model::{WorkspaceConfig, WorkspaceError, WorkspaceModel};
use crate::specialists::{MultimodalLanguageSpecialist, SyntacticLocationSpecialist};

/// Continuous epoch-driven cognitive engine pairing a `burn` Global Workspace
/// with a live Hebbian + Modern Hopfield associative memory.
pub struct CognitiveEngine {
    model: WorkspaceModel,
    memory: AssociativeMemory,
    config: WorkspaceConfig,
    slots: Tensor<2>,
    last_predicted_latent: Tensor<2>,
    working_activations: HashMap<ConceptId, f32>,
    preferred_lang: LanguageTag,
    epoch: u64,
    device: Device,
}

impl CognitiveEngine {
    /// Creates a new cognitive engine on `device` (converted to inference mode without autodiff
    /// so continuous loops of thousands of epochs consume constant memory).
    pub fn new(
        model: WorkspaceModel,
        memory: AssociativeMemory,
        config: WorkspaceConfig,
        device: Device,
    ) -> Self {
        let infer_device = device.without_autodiff();
        let valid_model = model.valid().to_device(&infer_device);
        let slots = Tensor::<2>::zeros([config.num_slots, config.dim], &infer_device);
        let last_predicted_latent = Tensor::<2>::zeros([1, config.dim], &infer_device);

        Self {
            model: valid_model,
            memory,
            config,
            slots,
            last_predicted_latent,
            working_activations: HashMap::new(),
            preferred_lang: LanguageTag::en(),
            epoch: 0,
            device: infer_device,
        }
    }

    /// Current epoch counter.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Immutable access to associative memory.
    pub fn memory(&self) -> &AssociativeMemory {
        &self.memory
    }

    /// Mutable access to associative memory.
    pub fn memory_mut(&mut self) -> &mut AssociativeMemory {
        &mut self.memory
    }

    /// Active inference device.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Advances the stream of consciousness by one epoch.
    pub fn step(&mut self, input: SensoryInput) -> Result<EpochTelemetry, WorkspaceError> {
        self.epoch = self.epoch.saturating_add(1);
        let dim = self.config.dim;

        // 1. Read workspace summary and previous JEPA prediction from device.
        let workspace_summary = self
            .slots
            .clone()
            .mean_dim(0)
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;

        let prev_pred_vec = self
            .last_predicted_latent
            .clone()
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;

        // Decay short-term working activations over time.
        self.working_activations.retain(|_, v| {
            *v *= 0.72;
            *v >= 0.12
        });

        let mut actions: Vec<CognitiveAction> = Vec::new();
        let mut direct_active: Vec<(ConceptId, f32)> = Vec::new();
        let mut is_idle = false;
        let input_summary: String;
        let mut visual_part: Option<Vec<f32>> = None;

        match &input {
            SensoryInput::Idle => {
                is_idle = true;
                input_summary = "Idle (stream tick)".to_string();
            }
            SensoryInput::Utterance { lang, text } => {
                self.preferred_lang = lang.clone();
                input_summary = format!("Utterance({}): \"{}\"", lang, text);
                let analysis = SyntacticLocationSpecialist::analyze(
                    &mut self.memory,
                    lang,
                    text,
                    &workspace_summary,
                    self.epoch,
                )?;
                direct_active.extend(analysis.active_concepts);
                actions.extend(analysis.actions);
            }
            SensoryInput::VisualPrototype {
                embedding,
                label_hint,
            } => {
                input_summary = format!("VisualPrototype(dim={})", embedding.len());
                let vis_norm = l2_normalize(embedding);
                let matches = self.memory.match_visual_prototype(&vis_norm, 0.25);
                for &(cid, sim) in matches.iter().take(3) {
                    direct_active.push((cid, sim));
                }
                if let (Some((lang, word)), Some(&(cid, sim))) = (label_hint, matches.first()) {
                    let conf = self
                        .memory
                        .bind_lexeme_hebbian(word, lang.clone(), cid, 0.85 * sim);
                    actions.push(CognitiveAction::BindLexeme {
                        surface: word.clone(),
                        lang: lang.clone(),
                        concept: cid,
                        confidence: conf,
                    });
                }
                visual_part = Some(vis_norm);
            }
            SensoryInput::MultimodalEpisode {
                lang,
                text,
                visual_embedding,
            } => {
                self.preferred_lang = lang.clone();
                input_summary = format!(
                    "MultimodalEpisode({}, \"{}\", vis_dim={})",
                    lang,
                    text,
                    visual_embedding.len()
                );
                let vis_norm = l2_normalize(visual_embedding);
                let mm = MultimodalLanguageSpecialist::ground(
                    &mut self.memory,
                    lang,
                    text,
                    &vis_norm,
                );
                direct_active.extend(mm.active_concepts);
                actions.extend(mm.actions);

                let syn = SyntacticLocationSpecialist::analyze(
                    &mut self.memory,
                    lang,
                    text,
                    &workspace_summary,
                    self.epoch,
                )?;
                direct_active.extend(syn.active_concepts);
                actions.extend(syn.actions);
                visual_part = Some(vis_norm);
            }
        }

        // Boost short-term working activations with directly observed concepts.
        for &(cid, w) in &direct_active {
            let entry = self.working_activations.entry(cid).or_insert(0.0);
            *entry = (*entry + w).clamp(0.0, 1.0);
        }

        let mut working_list: Vec<(ConceptId, f32)> = self
            .working_activations
            .iter()
            .map(|(&cid, &w)| (cid, w))
            .collect();
        working_list.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        // Build sensory vector z_t in conceptual space.
        let sensory_vec = if is_idle {
            vec![0.0; dim]
        } else {
            let mut vec_parts: Vec<(&[f32], f32)> = Vec::new();
            for &(cid, w) in &direct_active {
                if let Some(emb) = self.memory.concept_embedding(cid) {
                    vec_parts.push((emb, w));
                }
            }
            if let Some(ref vis) = visual_part {
                if vis.len() == dim {
                    vec_parts.push((vis.as_slice(), 1.0));
                }
            }
            blend_unit_vecs(&vec_parts, dim)
        };

        // 2. JEPA latent prediction surprise.
        let prediction_surprise = if self.epoch > 1 && !is_idle && l2_norm(&sensory_vec) > 1e-4 {
            l2_distance(&prev_pred_vec, &sensory_vec)
        } else {
            0.0
        };

        // 3. Associative recall (Hebbian spreading + semantic cosine + Hopfield episodic).
        let (memory_vec, recalled_associations) = self.memory.recall(
            &workspace_summary,
            &working_list,
            &self.preferred_lang,
            5,
        );

        // 4. Online Hebbian consolidation & episodic trace storage.
        if direct_active.len() >= 2 {
            self.memory.strengthen_hebbian(&direct_active, 0.08, 0.01);
        }
        if !is_idle && l2_norm(&sensory_vec) > 1e-4 {
            self.memory.store_episode(sensory_vec.clone());
        }

        // 5. Advance burn Global Workspace on device.
        let sensory_t =
            Tensor::<2>::from_data(TensorData::new(sensory_vec, [1, dim]), &self.device);
        let memory_t =
            Tensor::<2>::from_data(TensorData::new(memory_vec, [1, dim]), &self.device);

        let (next_slots, next_pred) =
            self.model
                .forward_step(self.slots.clone(), sensory_t, memory_t);

        let slot_vals = next_slots
            .clone()
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;

        let mut slot_norm_sum = 0.0f32;
        for chunk in slot_vals.chunks_exact(dim) {
            slot_norm_sum += l2_norm(chunk);
        }
        let workspace_energy = slot_norm_sum / (self.config.num_slots.max(1) as f32);

        self.slots = next_slots;
        self.last_predicted_latent = next_pred;

        // 6. Select cognitive actions for telemetry.
        let active_concepts: Vec<(ConceptId, String, f32)> = working_list
            .iter()
            .take(6)
            .map(|&(cid, w)| (cid, self.memory.label_for(cid, &self.preferred_lang), w))
            .collect();

        if is_idle {
            actions.push(CognitiveAction::InternalRuminate);
            if let Some(&(top_rec, _, strength)) = recalled_associations.first() {
                if strength > 0.30 {
                    actions.push(CognitiveAction::FocusAssociation {
                        target: top_rec,
                        strength,
                    });
                }
            }
        } else {
            if let Some(&(top_rec, _, strength)) = recalled_associations.first() {
                actions.push(CognitiveAction::FocusAssociation {
                    target: top_rec,
                    strength,
                });
            }
            if !active_concepts.is_empty() {
                let summary_words: Vec<&str> = active_concepts
                    .iter()
                    .map(|(_, label, _)| label.as_str())
                    .collect();
                let ids: Vec<ConceptId> = active_concepts.iter().map(|(id, _, _)| *id).collect();
                actions.push(CognitiveAction::EmitConceptualResponse {
                    active_concepts: ids,
                    summary: format!("[{}]", summary_words.join(", ")),
                });
            }
        }

        Ok(EpochTelemetry {
            epoch: self.epoch,
            input_summary,
            active_concepts,
            recalled_associations,
            workspace_energy,
            prediction_surprise,
            actions,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use noema_core::{SemanticCategory, cosine_similarity};
    use noema_memory::seed_english_lexicon;

    #[test]
    fn idle_stream_stability_1000_epochs() {
        let device = Device::flex();
        device.seed(11);
        let config = WorkspaceConfig::default();
        let model = WorkspaceModel::new(&config, &device);
        let mem = seed_english_lexicon(config.dim);
        let mut engine = CognitiveEngine::new(model, mem, config, device);

        let first = engine
            .step(SensoryInput::Utterance {
                lang: LanguageTag::en(),
                text: "the traveler walked to the beach".to_string(),
            })
            .expect("initial utterance succeeds");
        assert!(first.workspace_energy.is_finite());

        let mut last_energy = first.workspace_energy;
        for _ in 0..1000 {
            let t = engine
                .step(SensoryInput::Idle)
                .expect("idle tick succeeds");
            assert!(
                t.workspace_energy.is_finite() && t.workspace_energy < 100.0,
                "workspace energy diverged at epoch {}: {}",
                t.epoch,
                t.workspace_energy
            );
            last_energy = t.workspace_energy;
        }
        assert!(last_energy.is_finite() && last_energy > 0.0);
    }

    #[test]
    fn zero_shot_location_induction_from_syntax() {
        let device = Device::flex();
        let config = WorkspaceConfig::default();
        let model = WorkspaceModel::new(&config, &device);
        let mem = seed_english_lexicon(config.dim);
        let mut engine = CognitiveEngine::new(model, mem, config, device);

        let telemetry = engine
            .step(SensoryInput::Utterance {
                lang: LanguageTag::en(),
                text: "she walked toward valdris".to_string(),
            })
            .expect("utterance succeeds");

        let induced = telemetry.actions.iter().find_map(|a| match a {
            CognitiveAction::InduceConcept {
                surface,
                category,
                assigned_id,
                ..
            } if surface == "valdris" => Some((*category, *assigned_id)),
            _ => None,
        });

        assert_eq!(
            induced.map(|(cat, _)| cat),
            Some(SemanticCategory::Location),
            "expected 'valdris' to be induced as Location, actions={:?}",
            telemetry.actions
        );

        let cid = induced.unwrap().1;
        let emb = engine.memory().concept_embedding(cid).unwrap();
        let sim_loc = cosine_similarity(emb, engine.memory().location_prototype());
        assert!(
            sim_loc > 0.5,
            "induced embedding should align with Location prototype, sim={sim_loc}"
        );
    }

    #[test]
    fn cross_lingual_portuguese_binding() {
        let device = Device::flex();
        let config = WorkspaceConfig::default();
        let model = WorkspaceModel::new(&config, &device);
        let mem = seed_english_lexicon(config.dim);
        let mut engine = CognitiveEngine::new(model, mem, config, device);

        let en = LanguageTag::en();
        let pt = LanguageTag::pt();
        let beach_id = engine.memory().lookup_lexeme(&en, "beach").unwrap()[0].0;
        let beach_visual = engine.memory().visual_prototype(beach_id).unwrap().to_vec();

        // Feed multimodal episode pairing visual beach prototype with Portuguese word "praia".
        let ep1 = engine
            .step(SensoryInput::MultimodalEpisode {
                lang: pt.clone(),
                text: "praia".to_string(),
                visual_embedding: beach_visual,
            })
            .expect("multimodal grounding succeeds");

        assert!(
            ep1.actions.iter().any(|a| matches!(
                a,
                CognitiveAction::BindLexeme { surface, concept, .. }
                    if surface == "praia" && *concept == beach_id
            )),
            "expected 'praia' to bind to beach ConceptId {}, actions={:?}",
            beach_id,
            ep1.actions
        );

        // Clear working memory with idle ticks, then query with Portuguese text ONLY.
        for _ in 0..25 {
            engine.step(SensoryInput::Idle).expect("idle tick");
        }

        let ep_pt = engine
            .step(SensoryInput::Utterance {
                lang: pt,
                text: "praia".to_string(),
            })
            .expect("Portuguese utterance succeeds");

        assert!(
            ep_pt.active_concepts.iter().any(|(cid, _, _)| *cid == beach_id),
            "expected 'praia' alone to activate grounded beach concept {}, got {:?}",
            beach_id,
            ep_pt.active_concepts
        );
        let recalled_ids: Vec<ConceptId> = ep_pt
            .recalled_associations
            .iter()
            .map(|(cid, _, _)| *cid)
            .collect();
        let ocean_id = engine.memory().lookup_lexeme(&en, "ocean").unwrap()[0].0;
        assert!(
            recalled_ids.contains(&ocean_id),
            "expected 'praia' to recall grounded 'ocean' cluster concept {}, got {:?}",
            ocean_id,
            ep_pt.recalled_associations
        );
    }
}
