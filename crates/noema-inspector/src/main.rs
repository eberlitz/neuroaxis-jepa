//! Live visual EEG Inspector (`egui` + `wgpu`) and interactive bilingual trainer for `noema`.
//!
//! Displays real-time Global Workspace slot energies, RIM Top-2 specialist activations,
//! Active Inference action posteriors & free energy, scrolling EEG sparklines, an
//! interactive Hebbian activation graph, multimodal image stimulation, and online
//! multilingual lexical teaching with CBOR + JSON session persistence.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use burn::prelude::*;
use burn::tensor::DeviceKind;
use eframe::egui;
use noema_core::{
    CategoryId, CognitiveAction, ConceptId, DEFAULT_CONCEPT_DIM, EpochTelemetry, LanguageTag,
    ModalityId, PolicyActionKind, SemanticCategory, SemanticRelationKind, SensoryInput,
};
use noema_grounding::{ConceptualGroundingModel, SelectedLexicon, hydrate_grounded_memory};
use noema_ingest::{Cifar100Dataset, WordNetCorpus, align_cifar100_to_wordnet, ensure_datasets};
use noema_memory::seed_english_lexicon;
use noema_workspace::{
    ActiveInferencePolicy, AudioInputPipeline, CognitiveEngine, InputPipeline, PolicyConfig,
    RimConfig, RimSpecialistBank, SensorInputPipeline, SyntacticFrameLearner, WorkspaceConfig,
    WorkspaceModel, load_live_session, load_session_neural_state_into_engine, save_live_session,
};

const HISTORY_CAPACITY: usize = 80;

struct EpochLogEntry {
    epoch: u64,
    input: String,
    response: Option<String>,
    policy_summary: String,
    rim_summary: String,
    actions_note: String,
}

struct InspectorApp {
    engine: CognitiveEngine,
    session_dir: PathBuf,
    history: VecDeque<EpochTelemetry>,
    log_entries: VecDeque<EpochLogEntry>,
    visual_labels: Vec<(ConceptId, String)>,
    selected_visual_idx: usize,
    visual_filter: String,
    visual_caption: String,
    utterance_input: String,
    teach_lang: String,
    teach_target_word: String,
    teach_en_word: String,
    sense_modality: String,
    sense_bands: String,
    unify_a: String,
    unify_b: String,
    auto_stream_idle: bool,
    last_auto_tick: Instant,
    last_step_ms: f64,
    status_banner: String,
    dirty: bool,
}

impl InspectorApp {
    fn new(engine: CognitiveEngine, session_dir: PathBuf, initial_banner: String) -> Self {
        let lang = engine.preferred_lang().clone();
        let visual_labels = engine.memory().visual_concept_labels(&lang);
        Self {
            engine,
            session_dir,
            history: VecDeque::with_capacity(HISTORY_CAPACITY),
            log_entries: VecDeque::with_capacity(HISTORY_CAPACITY),
            visual_labels,
            selected_visual_idx: 0,
            visual_filter: String::new(),
            visual_caption: String::new(),
            utterance_input: String::new(),
            teach_lang: "pt".to_string(),
            teach_target_word: String::new(),
            teach_en_word: String::new(),
            sense_modality: "audio".to_string(),
            sense_bands: "0.2, 0.9, 0.4, 0.1".to_string(),
            unify_a: String::new(),
            unify_b: String::new(),
            auto_stream_idle: false,
            last_auto_tick: Instant::now(),
            last_step_ms: 0.0,
            status_banner: initial_banner,
            dirty: false,
        }
    }

    fn refresh_visual_labels(&mut self) {
        let lang = self.engine.preferred_lang().clone();
        self.visual_labels = self.engine.memory().visual_concept_labels(&lang);
        if self.selected_visual_idx >= self.visual_labels.len() {
            self.selected_visual_idx = 0;
        }
    }

    fn record_telemetry(&mut self, t: EpochTelemetry) {
        let response = t.actions.iter().find_map(|a| match a {
            CognitiveAction::EmitConceptualResponse { summary, .. } => Some(summary.clone()),
            _ => None,
        });
        let policy_summary = t
            .policy_probs
            .iter()
            .take(2)
            .map(|(k, p)| format!("{}={:.2}", k.label(), p))
            .collect::<Vec<_>>()
            .join(", ");
        let mut rim_parts: Vec<String> = t
            .active_specialists
            .iter()
            .map(|(k, w)| format!("{}={:.2}", k.label(), w))
            .collect();
        for (sid, sname, w) in &t.active_dynamic_specialists {
            rim_parts.push(format!("{sid}({sname})={w:.2}"));
        }
        let rim_summary = rim_parts.join(", ");
        let mut notes = Vec::new();
        for a in &t.actions {
            match a {
                CognitiveAction::InduceConcept {
                    surface, category, ..
                } => notes.push(format!("+Induce('{surface}': {category:?})")),
                CognitiveAction::InducePerceptualConcept {
                    modality,
                    assigned_id,
                } => notes.push(format!("+Perceptual({modality}->{assigned_id})")),
                CognitiveAction::UnifyConcepts {
                    keep,
                    absorbed,
                    keep_label,
                    ..
                } => notes.push(format!("+Unify({absorbed}->{keep}:'{keep_label}')")),
                CognitiveAction::BindLexeme { surface, lang, .. } => {
                    notes.push(format!("+Bind({lang}:'{surface}')"))
                }
                CognitiveAction::ConsolidateSleep {
                    replayed_episodes,
                    synapses_strengthened,
                    ..
                } => notes.push(format!(
                    "+Sleep(rep={replayed_episodes}, syn=+{synapses_strengthened})"
                )),
                CognitiveAction::LearnRelation {
                    subject_surface,
                    target_surface,
                    revised_provisional,
                    ..
                } => notes.push(format!(
                    "+Rel('{subject_surface}' IsA '{target_surface}'{})",
                    if *revised_provisional { "*" } else { "" }
                )),
                CognitiveAction::MaterializeCategory {
                    name,
                    member_count,
                    ..
                } => notes.push(format!("+NewCat('{name}', n={member_count})")),
                CognitiveAction::SpawnSpecialist {
                    specialist_id,
                    name,
                    cluster_size,
                    ..
                } => notes.push(format!(
                    "+SpawnRim({specialist_id}:'{name}', n={cluster_size})"
                )),
                CognitiveAction::PruneSpecialist {
                    specialist_id,
                    name,
                    reason,
                    ..
                } => notes.push(format!(
                    "-PruneRim({specialist_id}:'{name}', {reason})"
                )),
                CognitiveAction::ConsolidateNeuralWeights {
                    jepa_windows,
                    policy_samples,
                    explicit_feedback_count,
                    ..
                } => notes.push(format!(
                    "+NeuralSleep(jepa={jepa_windows}, pol={policy_samples}, fb={explicit_feedback_count})"
                )),
                CognitiveAction::StoreEpisode { .. } => notes.push("+StoreEp".to_string()),
                _ => {}
            }
        }
        if self.log_entries.len() >= HISTORY_CAPACITY {
            self.log_entries.pop_front();
        }
        self.log_entries.push_back(EpochLogEntry {
            epoch: t.epoch,
            input: t.input_summary.clone(),
            response,
            policy_summary,
            rim_summary,
            actions_note: notes.join(" "),
        });
        if self.history.len() >= HISTORY_CAPACITY {
            self.history.pop_front();
        }
        self.history.push_back(t);
    }

    fn step_input(&mut self, input: SensoryInput) {
        let t0 = Instant::now();
        match self.engine.step(input) {
            Ok(tel) => {
                self.last_step_ms = t0.elapsed().as_secs_f64() * 1000.0;
                self.dirty = true;
                self.record_telemetry(tel);
            }
            Err(err) => {
                self.status_banner = format!("Engine step error: {err}");
            }
        }
    }

    fn step_sleep(&mut self) {
        for _ in 0..12 {
            self.step_input(SensoryInput::Idle);
        }
        self.status_banner = format!(
            "Sleep cycle complete (total sleep_cycles={}).",
            self.engine.sleep_cycles()
        );
    }

    fn bind_translation(&mut self) {
        let tgt_lang = self.teach_lang.trim().to_string();
        let tgt_word = self.teach_target_word.trim().to_string();
        let src_word = self.teach_en_word.trim().to_string();
        if tgt_lang.is_empty() || tgt_word.is_empty() || src_word.is_empty() {
            self.status_banner = "Fill target language, new word, and English concept.".to_string();
            return;
        }
        match self.engine.memory_mut().bind_translation_online(
            &LanguageTag::en(),
            &src_word,
            &LanguageTag::new(&tgt_lang),
            &tgt_word,
            None,
        ) {
            Some(cid) => {
                self.dirty = true;
                self.refresh_visual_labels();
                self.status_banner =
                    format!("Bound ({tgt_lang}) '{tgt_word}' -> {cid} ('{src_word}').");
                self.teach_target_word.clear();
            }
            None => {
                self.status_banner = format!("English concept '{src_word}' not found.");
            }
        }
    }

    fn send_perceptual_frame(&mut self) {
        let mod_name = self.sense_modality.trim().to_ascii_lowercase();
        if mod_name.is_empty() {
            self.status_banner = "Enter a modality (audio, sensor, motor, or custom).".to_string();
            return;
        }
        let mut vals = Vec::new();
        for tok in self
            .sense_bands
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter(|s| !s.is_empty())
        {
            match tok.parse::<f32>() {
                Ok(v) if v.is_finite() => vals.push(v),
                _ => {
                    self.status_banner = format!("Invalid numeric band value '{tok}'.");
                    return;
                }
            }
        }
        if vals.is_empty() {
            self.status_banner = "Provide comma-separated numeric values for perceptual frame.".to_string();
            return;
        }
        let dim = self.engine.workspace_config().dim;
        let frame_res = match mod_name.as_str() {
            "audio" => AudioInputPipeline::new().encode_frame(vals, dim),
            "sensor" => SensorInputPipeline::sensor().encode_frame(vals, dim),
            "motor" => SensorInputPipeline::motor().encode_frame(vals, dim),
            other => SensorInputPipeline::new(ModalityId::new(other)).encode_frame(vals, dim),
        };
        match frame_res {
            Ok(frame) => {
                self.step_input(SensoryInput::PerceptualFrame(frame));
                self.refresh_visual_labels();
            }
            Err(err) => {
                self.status_banner = format!("Perceptual frame encode error: {err}");
            }
        }
    }

    fn teach_identity_online(&mut self) {
        let a_raw = self.unify_a.trim().to_string();
        let b_raw = self.unify_b.trim().to_string();
        if a_raw.is_empty() || b_raw.is_empty() {
            self.status_banner = "Enter two concepts (C<id> or word) to unify on sleep.".to_string();
            return;
        }
        let cur_lang = self.engine.preferred_lang().clone();
        let resolve_ref = |raw: &str| -> Option<ConceptId> {
            let clean = raw.trim().trim_start_matches('C').trim_start_matches('c');
            if let Ok(num) = clean.parse::<u32>() {
                let cid = ConceptId(num);
                if self.engine.memory().concept(cid).is_some() {
                    return Some(cid);
                }
            }
            self.engine
                .memory()
                .resolve_lexeme(&cur_lang, raw)
                .first()
                .copied()
                .or_else(|| {
                    self.engine
                        .memory()
                        .resolve_lexeme(&LanguageTag::en(), raw)
                        .first()
                        .copied()
                })
                .map(|(cid, _)| cid)
        };
        let Some(ca) = resolve_ref(&a_raw) else {
            self.status_banner = format!("Concept '{a_raw}' not found.");
            return;
        };
        let Some(cb) = resolve_ref(&b_raw) else {
            self.status_banner = format!("Concept '{b_raw}' not found.");
            return;
        };
        if self.engine.teach_identity(ca, cb) {
            self.dirty = true;
            self.status_banner = format!("Linked {ca} <-> {cb} for sleep unification (click Sleep).");
        } else {
            self.status_banner = format!("Could not link {ca} and {cb} for unification.");
        }
    }

    fn save_session_now(&mut self) {
        match save_live_session(&self.engine, &self.session_dir) {
            Ok(paths) => {
                self.dirty = false;
                self.status_banner = format!("Saved session to {}", paths.memory_path.display());
            }
            Err(err) => {
                self.status_banner = format!("Session save error: {err}");
            }
        }
    }
}

fn category_color(cat: SemanticCategory) -> egui::Color32 {
    match cat {
        SemanticCategory::Location => egui::Color32::from_rgb(76, 175, 240),
        SemanticCategory::PhysicalObject => egui::Color32::from_rgb(245, 166, 66),
        SemanticCategory::Action => egui::Color32::from_rgb(98, 212, 134),
        SemanticCategory::Property => egui::Color32::from_rgb(214, 122, 232),
        SemanticCategory::LivingBeing => egui::Color32::from_rgb(242, 108, 128),
        SemanticCategory::SpatialRelation => egui::Color32::from_rgb(238, 214, 86),
        SemanticCategory::Abstract => egui::Color32::from_rgb(150, 162, 180),
        SemanticCategory::Unknown => egui::Color32::from_rgb(224, 132, 106),
    }
}

fn emergent_color(id: CategoryId) -> egui::Color32 {
    const PALETTE: [(u8, u8, u8); 4] = [
        (64, 230, 200),
        (255, 128, 210),
        (170, 235, 92),
        (120, 185, 255),
    ];
    let idx = (id.0.saturating_sub(1) as usize) % PALETTE.len();
    let (r, g, b) = PALETTE[idx];
    egui::Color32::from_rgb(r, g, b)
}

fn node_visual_style(engine: &CognitiveEngine, cid: ConceptId) -> (egui::Color32, bool, bool) {
    let Some(node) = engine.memory().concept(cid) else {
        return (category_color(SemanticCategory::Unknown), false, false);
    };
    if let Some(ec_id) = node.emergent_category {
        return (emergent_color(ec_id), false, true);
    }
    if node.nameless {
        return (egui::Color32::from_rgb(72, 224, 232), true, false);
    }
    if node.provisional {
        return (category_color(SemanticCategory::Unknown), true, false);
    }
    (category_color(node.category), false, false)
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    let count = text.chars().count();
    if count <= max_chars {
        text.to_string()
    } else {
        let mut s: String = text.chars().take(max_chars.saturating_sub(3)).collect();
        s.push_str("...");
        s
    }
}

fn draw_sparkline(
    ui: &mut egui::Ui,
    title: &str,
    values: &[f32],
    color: egui::Color32,
) {
    let latest = values.last().copied().unwrap_or(0.0);
    ui.label(format!("{title}: {latest:.3}"));
    let desired = egui::vec2(ui.available_width().max(120.0), 42.0);
    let (response, painter) = ui.allocate_painter(desired, egui::Sense::hover());
    let rect = response.rect;
    painter.rect_filled(rect, 4.0, egui::Color32::from_rgb(24, 27, 34));
    if values.len() < 2 {
        return;
    }
    let min_v = values.iter().copied().fold(f32::INFINITY, f32::min);
    let max_v = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let span = (max_v - min_v).max(1e-3);
    let pad = 4.0;
    let w = (rect.width() - pad * 2.0).max(1.0);
    let h = (rect.height() - pad * 2.0).max(1.0);
    let denom = (values.len() - 1) as f32;
    let pts: Vec<egui::Pos2> = values
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let x = rect.left() + pad + (i as f32 / denom) * w;
            let norm = (v - min_v) / span;
            let y = rect.bottom() - pad - norm * h;
            egui::pos2(x, y)
        })
        .collect();
    painter.line(pts, egui::Stroke::new(1.8, color));
}

fn draw_hebbian_graph(
    ui: &mut egui::Ui,
    engine: &CognitiveEngine,
    latest: Option<&EpochTelemetry>,
) {
    let avail = ui.available_size();
    let desired = egui::vec2(avail.x.max(240.0), avail.y.max(240.0));
    let (response, painter) = ui.allocate_painter(desired, egui::Sense::hover());
    let rect = response.rect;
    painter.rect_filled(rect, 6.0, egui::Color32::from_rgb(18, 21, 28));

    let Some(tel) = latest else {
        painter.text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            "Send an utterance, visual prototype, or Idle step to observe live activations.",
            egui::FontId::proportional(14.0),
            egui::Color32::from_gray(170),
        );
        return;
    };

    let lang = engine.preferred_lang();
    let center = rect.center();
    let radius_outer = (rect.width().min(rect.height()) * 0.37).max(70.0);
    let radius_inner = radius_outer * 0.45;

    let mut positions: HashMap<ConceptId, egui::Pos2> = HashMap::new();
    let mut nodes: Vec<(ConceptId, String, f32, bool, bool, bool, egui::Color32)> = Vec::new();

    let n_active = tel.active_concepts.len().max(1);
    for (idx, &(cid, ref label, w)) in tel.active_concepts.iter().enumerate() {
        let angle = (idx as f32 / n_active as f32) * std::f32::consts::TAU - std::f32::consts::FRAC_PI_2;
        let r = if n_active == 1 { 0.0 } else { radius_inner };
        let pos = center + egui::vec2(r * angle.cos(), r * angle.sin());
        positions.insert(cid, pos);
        let (color, is_prov, is_emerg) = node_visual_style(engine, cid);
        nodes.push((cid, label.clone(), w, true, is_prov, is_emerg, color));
    }

    let mut outer_candidates: Vec<(ConceptId, String, f32)> = Vec::new();
    for &(cid, ref label, w) in &tel.recalled_associations {
        if !positions.contains_key(&cid) {
            outer_candidates.push((cid, label.clone(), w));
        }
    }
    for &(active_cid, _, _) in tel.active_concepts.iter().take(4) {
        for (rel, tgt_cid, rw) in engine.memory().relations_for(active_cid) {
            if rel == SemanticRelationKind::Hypernym
                && !positions.contains_key(&tgt_cid)
                && !outer_candidates.iter().any(|(c, _, _)| *c == tgt_cid)
            {
                let lbl = engine.memory().label_for(tgt_cid, lang);
                outer_candidates.push((tgt_cid, lbl, rw));
            }
        }
    }
    if let Some(&(primary_cid, _, _)) = tel.active_concepts.first() {
        for (nid, nlabel, nw) in engine.memory().top_neighbors(primary_cid, lang, 5) {
            if !positions.contains_key(&nid) && !outer_candidates.iter().any(|(c, _, _)| *c == nid) {
                outer_candidates.push((nid, nlabel, nw));
            }
        }
    }
    outer_candidates.truncate(12);

    let n_outer = outer_candidates.len().max(1);
    for (idx, (cid, label, w)) in outer_candidates.into_iter().enumerate() {
        let angle = (idx as f32 / n_outer as f32) * std::f32::consts::TAU + 0.35;
        let pos = center + egui::vec2(radius_outer * angle.cos(), radius_outer * angle.sin());
        positions.insert(cid, pos);
        let (color, is_prov, is_emerg) = node_visual_style(engine, cid);
        nodes.push((cid, label, w, false, is_prov, is_emerg, color));
    }

    // Draw edges between displayed nodes (synapses, hypernym IsA relations, and recall links).
    for i in 0..nodes.len() {
        for j in (i + 1)..nodes.len() {
            let ci = nodes[i].0;
            let cj = nodes[j].0;
            let is_hypernym = engine.memory().relations().iter().any(|r| {
                r.relation == SemanticRelationKind::Hypernym
                    && ((r.subject == ci && r.target == cj) || (r.subject == cj && r.target == ci))
            });
            let syn_w = engine.memory().synapse_weight(ci, cj);
            let fallback_assoc = if nodes[i].3 && !nodes[j].3 && i == 0 {
                0.28
            } else {
                0.0
            };
            let w = syn_w.max(fallback_assoc);
            let min_vis = if nodes[i].3 || nodes[j].3 { 0.015 } else { 0.05 };
            if let (Some(&pi), Some(&pj)) = (positions.get(&ci), positions.get(&cj)) {
                if is_hypernym {
                    let stroke = egui::Stroke::new(2.6, egui::Color32::from_rgb(108, 235, 185));
                    painter.line_segment([pi, pj], stroke);
                    let mid = egui::pos2((pi.x + pj.x) * 0.5, (pi.y + pj.y) * 0.5 - 7.0);
                    painter.text(
                        mid,
                        egui::Align2::CENTER_CENTER,
                        "is-a",
                        egui::FontId::proportional(10.0),
                        egui::Color32::from_rgb(150, 245, 205),
                    );
                } else if w > min_vis {
                    let alpha = (55.0 + w * 180.0).clamp(55.0, 235.0) as u8;
                    let stroke = egui::Stroke::new(
                        (1.0 + w * 3.0).clamp(1.0, 4.2),
                        egui::Color32::from_rgba_unmultiplied(150, 195, 255, alpha),
                    );
                    painter.line_segment([pi, pj], stroke);
                }
            }
        }
    }

    // Draw nodes and labels, tracking radii for interactive hover tooltips.
    let mut node_radii: HashMap<ConceptId, f32> = HashMap::new();
    for (cid, label, weight, is_active, is_prov, is_emerg, fill) in &nodes {
        let Some(&pos) = positions.get(cid) else {
            continue;
        };
        let r = if *is_active {
            (11.0 + *weight * 8.0).clamp(11.0, 19.0)
        } else {
            (8.0 + *weight * 5.0).clamp(8.0, 14.0)
        };
        node_radii.insert(*cid, r);
        if *is_active {
            painter.circle_filled(
                pos,
                r + 3.0,
                egui::Color32::from_rgba_unmultiplied(255, 255, 255, 45),
            );
        }
        if *is_emerg {
            painter.circle_stroke(pos, r + 4.5, egui::Stroke::new(1.8, *fill));
        } else if *is_prov {
            painter.circle_stroke(
                pos,
                r + 4.0,
                egui::Stroke::new(1.6, egui::Color32::from_rgb(245, 160, 120)),
            );
        }
        painter.circle_filled(pos, r, *fill);
        let short_label = label.replace('_', " ");
        let tag = if *is_prov { "?" } else { "" };
        painter.text(
            pos + egui::vec2(0.0, -(r + 9.0)),
            egui::Align2::CENTER_CENTER,
            format!("{short_label}{tag} ({weight:.2})"),
            egui::FontId::proportional(11.5),
            egui::Color32::from_gray(235),
        );
    }

    // Render interactive hover tooltip with category, POS, definition, relations, and neighbors.
    if let Some(hover_pos) = response.hover_pos() {
        let hovered = nodes.iter().find_map(|(cid, label, _, _, _, _, color)| {
            let pos = positions.get(cid)?;
            let r = node_radii.get(cid).copied().unwrap_or(12.0);
            if pos.distance(hover_pos) <= r + 8.0 {
                Some((*cid, label.clone(), *color))
            } else {
                None
            }
        });
        if let Some((cid, label, border_color)) = hovered {
            let mem = engine.memory();
            let cat_name = mem.category_display_name(cid);
            let node = mem.concept(cid);
            let pos_str = node
                .map(|c| format!("{:?}", c.canonical_pos))
                .unwrap_or_else(|| "Unknown".to_string());
            let def_str = node
                .and_then(|c| c.definition.as_deref())
                .map(|d| truncate_chars(d, 52))
                .unwrap_or_else(|| "(none)".to_string());
            let mut lines = vec![
                format!("{} ({cid})", label.replace('_', " ")),
                format!("Category: {cat_name} | POS: {pos_str}"),
                format!("Def: {def_str}"),
            ];
            if let Some(node) = mem.concept(cid) {
                if node.nameless {
                    let origin = node
                        .origin_modality
                        .as_ref()
                        .map(|m| m.as_str())
                        .unwrap_or("perceptual");
                    lines.push(format!("Nameless Perceptual Concept (origin: {origin})"));
                }
            }
            let modalities = mem.concept_modalities(cid);
            if !modalities.is_empty() {
                let mod_list = modalities
                    .iter()
                    .map(|m| m.to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                lines.push(format!("Modalities: {mod_list}"));
            }
            let rels = mem.relations_for(cid);
            if !rels.is_empty() {
                let rel_names: Vec<String> = rels
                    .iter()
                    .take(3)
                    .map(|(_, tgt, _)| format!("is-a {}", mem.label_for(*tgt, lang)))
                    .collect();
                lines.push(format!("Relations: {}", rel_names.join(", ")));
            }
            let nbrs = mem.top_neighbors(cid, lang, 3);
            if !nbrs.is_empty() {
                let nbr_strs: Vec<String> = nbrs
                    .iter()
                    .map(|(_, lbl, w)| format!("{} ({:.2})", lbl.replace('_', " "), w))
                    .collect();
                lines.push(format!("Edges: {}", nbr_strs.join(", ")));
            }

            let box_w = 310.0f32.min((rect.width() - 16.0).max(160.0));
            let line_h = 16.0f32;
            let box_h = 12.0 + (lines.len() as f32) * line_h;
            let box_x = (hover_pos.x + 14.0).clamp(rect.left() + 8.0, (rect.right() - box_w - 8.0).max(rect.left() + 8.0));
            let box_y = (hover_pos.y + 12.0).clamp(rect.top() + 8.0, (rect.bottom() - box_h - 8.0).max(rect.top() + 8.0));
            let tip_rect = egui::Rect::from_min_size(egui::pos2(box_x, box_y), egui::vec2(box_w, box_h));
            painter.rect_filled(
                tip_rect,
                5.0,
                egui::Color32::from_rgba_unmultiplied(14, 18, 26, 240),
            );
            painter.rect_stroke(
                tip_rect,
                5.0,
                egui::Stroke::new(1.2, border_color),
                egui::StrokeKind::Inside,
            );
            for (li, line) in lines.iter().enumerate() {
                let color = if li == 0 {
                    border_color
                } else {
                    egui::Color32::from_gray(225)
                };
                painter.text(
                    egui::pos2(tip_rect.left() + 8.0, tip_rect.top() + 7.0 + (li as f32) * line_h),
                    egui::Align2::LEFT_TOP,
                    line,
                    egui::FontId::proportional(11.5),
                    color,
                );
            }
        }
    }
}

impl eframe::App for InspectorApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        if self.auto_stream_idle {
            let now = Instant::now();
            if now.duration_since(self.last_auto_tick) >= Duration::from_millis(500) {
                self.last_auto_tick = now;
                self.step_input(SensoryInput::Idle);
            }
            ui.ctx().request_repaint_after(Duration::from_millis(250));
        }

        // Top bar: stream control, language toggle, persistence, and live graph counters.
        egui::Panel::top("top_controls").show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.heading("noema EEG Inspector");
                ui.separator();
                ui.checkbox(&mut self.auto_stream_idle, "Auto-stream Idle (2 Hz)");
                if ui.button("Step Idle").clicked() {
                    self.step_input(SensoryInput::Idle);
                }
                if ui.button("Sleep (12x Idle)").clicked() {
                    self.step_sleep();
                }
                ui.separator();
                let cur_pt = self.engine.preferred_lang().as_str() == "pt";
                if ui.selectable_label(!cur_pt, "EN").clicked() {
                    self.engine.set_preferred_lang(LanguageTag::en());
                    self.refresh_visual_labels();
                }
                if ui.selectable_label(cur_pt, "PT").clicked() {
                    self.engine.set_preferred_lang(LanguageTag::pt());
                    self.refresh_visual_labels();
                }
                ui.separator();
                if ui.button("Save Session").clicked() {
                    self.save_session_now();
                }
                ui.separator();
                let mem = self.engine.memory();
                ui.label(format!(
                    "epoch={} | concepts={} (nameless={}, merged={}) | synapses={} (max_deg={}) | sleep={} | emergent_cats={} | dyn_rims={} | step={:.2}ms{}",
                    self.engine.epoch(),
                    mem.concept_count(),
                    mem.nameless_concept_count(),
                    mem.merged_alias_count(),
                    mem.total_synapse_count(),
                    mem.max_synapse_degree(),
                    self.engine.sleep_cycles(),
                    mem.emergent_categories().len(),
                    self.engine.dynamic_specialist_count(),
                    self.last_step_ms,
                    if self.dirty { " *" } else { "" }
                ));
            });
            if !self.status_banner.is_empty() {
                ui.small(&self.status_banner);
            }
        });

        // Bottom bar: utterance prompt + quick test buttons.
        egui::Panel::bottom("utterance_bar").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(format!("Input [{}]:", self.engine.preferred_lang()));
                let resp = ui.add(
                    egui::TextEdit::singleline(&mut self.utterance_input)
                        .desired_width((ui.available_width() - 340.0).max(200.0))
                        .hint_text("Type an English or Portuguese sentence (e.g. 'ela caminhou para valdris')"),
                );
                let enter_pressed =
                    resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                if (ui.button("Send").clicked() || enter_pressed)
                    && !self.utterance_input.trim().is_empty()
                {
                    let txt = self.utterance_input.trim().to_string();
                    let lang = self.engine.preferred_lang().clone();
                    self.utterance_input.clear();
                    self.step_input(SensoryInput::Utterance { lang, text: txt });
                }
                if ui.button("EN: valdris").clicked() {
                    self.step_input(SensoryInput::Utterance {
                        lang: LanguageTag::en(),
                        text: "the traveler walked toward valdris".to_string(),
                    });
                }
                if ui.button("PT: floresta").clicked() {
                    self.step_input(SensoryInput::Utterance {
                        lang: LanguageTag::pt(),
                        text: "ela entrou na floresta brumosa".to_string(),
                    });
                }
            });
        });

        // Left EEG panel: Workspace slots, RIM gauges, Active Inference policy probs, and sparklines.
        egui::Panel::left("eeg_panel")
            .resizable(true)
            .default_size(310.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.heading("Workspace & Neural Telemetry");
                    ui.separator();

                    let latest = self.history.back();
                    let slot_energies: Vec<f32> = latest
                        .map(|t| t.slot_energies.clone())
                        .unwrap_or_else(|| self.engine.last_slot_energies().to_vec());
                    ui.strong("Global Workspace Slots (8)");
                    for (idx, e) in slot_energies.iter().enumerate() {
                        let frac = (*e / 20.0).clamp(0.0, 1.0);
                        ui.add(
                            egui::ProgressBar::new(frac)
                                .text(format!("slot {idx}: {e:.2}")),
                        );
                    }

                    ui.add_space(6.0);
                    ui.strong("RIM Top-2 Specialists");
                    if let Some(tel) = latest {
                        for (kind, w) in &tel.active_specialists {
                            ui.add(
                                egui::ProgressBar::new(w.clamp(0.0, 1.0))
                                    .text(format!("{}: {:.2}", kind.label(), w)),
                            );
                        }
                        for (sid, sname, w) in &tel.active_dynamic_specialists {
                            ui.add(
                                egui::ProgressBar::new(w.clamp(0.0, 1.0))
                                    .fill(egui::Color32::from_rgb(64, 230, 200))
                                    .text(format!("[DYN] {sid}({sname}): {w:.2}")),
                            );
                        }
                    } else {
                        ui.weak("No step executed yet.");
                    }
                    let dyn_pool = self.engine.dynamic_specialist_summaries();
                    if !dyn_pool.is_empty() {
                        ui.add_space(4.0);
                        ui.small(format!("Dynamic RIM Pool ({})", dyn_pool.len()));
                        for ds in &dyn_pool {
                            ui.small(format!(
                                "  {} '{}': acts={}, idle_sleeps={}",
                                ds.id, ds.name, ds.total_activations, ds.idle_sleep_cycles
                            ));
                        }
                    }

                    ui.add_space(6.0);
                    let fe_val = latest.map(|t| t.free_energy).unwrap_or(0.0);
                    ui.strong(format!("Active Inference Policy (F = {fe_val:.3})"));
                    if let Some(tel) = latest {
                        for kind in PolicyActionKind::ALL {
                            let p = tel
                                .policy_probs
                                .iter()
                                .find(|(k, _)| *k == kind)
                                .map(|(_, v)| *v)
                                .unwrap_or(0.0);
                            ui.add(
                                egui::ProgressBar::new(p.clamp(0.0, 1.0))
                                    .text(format!("{}: {:.2}", kind.label(), p)),
                            );
                        }
                    } else {
                        ui.weak("Waiting for epoch 1.");
                    }
                    ui.horizontal_wrapped(|ui| {
                        let mut record_fb = |pref: Option<PolicyActionKind>, rew: f32, msg: &str| {
                            if self.engine.record_policy_feedback(pref, rew) {
                                self.dirty = true;
                                self.status_banner = msg.to_string();
                            }
                        };
                        if ui.small_button("Good").clicked() {
                            record_fb(None, 1.0, "Queued +1.0 policy feedback for sleep.");
                        }
                        if ui.small_button("Bad").clicked() {
                            record_fb(None, -1.0, "Queued -1.0 policy penalty for sleep.");
                        }
                        if ui.small_button("Focus").clicked() {
                            record_fb(
                                Some(PolicyActionKind::FocusAssociation),
                                1.0,
                                "Queued FocusAssociation preference for sleep.",
                            );
                        }
                        if ui.small_button("Store").clicked() {
                            record_fb(
                                Some(PolicyActionKind::StoreEpisode),
                                1.0,
                                "Queued StoreEpisode preference for sleep.",
                            );
                        }
                        if ui.small_button("Respond").clicked() {
                            record_fb(
                                Some(PolicyActionKind::EmitConceptualResponse),
                                1.0,
                                "Queued EmitConceptualResponse preference for sleep.",
                            );
                        }
                    });
                    let ps = self.engine.plasticity_stats();
                    ui.small(format!(
                        "Sleep Plasticity: JEPA={}, Policy={} (win={}, fb={})",
                        ps.jepa_updates,
                        ps.policy_updates,
                        ps.pending_jepa_windows,
                        ps.pending_explicit_feedback
                    ));

                    ui.add_space(8.0);
                    let energies: Vec<f32> =
                        self.history.iter().map(|t| t.workspace_energy).collect();
                    let surprises: Vec<f32> =
                        self.history.iter().map(|t| t.prediction_surprise).collect();
                    let fes: Vec<f32> = self.history.iter().map(|t| t.free_energy).collect();
                    draw_sparkline(
                        ui,
                        "Workspace Energy",
                        &energies,
                        egui::Color32::from_rgb(88, 188, 255),
                    );
                    draw_sparkline(
                        ui,
                        "JEPA Surprise",
                        &surprises,
                        egui::Color32::from_rgb(255, 168, 76),
                    );
                    draw_sparkline(
                        ui,
                        "Free Energy F",
                        &fes,
                        egui::Color32::from_rgb(132, 224, 152),
                    );
                });
            });

        // Right panel: Compositional responses, Multimodal visual grounding, and online translation teaching.
        egui::Panel::right("teaching_panel")
            .resizable(true)
            .default_size(360.0)
            .show(ui, |ui| {
                ui.strong("Visual / Multimodal Stimulus");
                ui.horizontal(|ui| {
                    ui.label("Filter:");
                    ui.text_edit_singleline(&mut self.visual_filter);
                });
                let filter_lc = self.visual_filter.to_lowercase();
                let filtered: Vec<(usize, ConceptId, &str)> = self
                    .visual_labels
                    .iter()
                    .enumerate()
                    .filter(|(_, (_, l))| {
                        filter_lc.is_empty() || l.to_lowercase().contains(&filter_lc)
                    })
                    .map(|(idx, (cid, l))| (idx, *cid, l.as_str()))
                    .collect();

                let cur_label = self
                    .visual_labels
                    .get(self.selected_visual_idx)
                    .map(|(_, l)| l.clone())
                    .unwrap_or_else(|| "(none)".to_string());
                egui::ComboBox::from_id_salt("visual_proto_combo")
                    .selected_text(&cur_label)
                    .show_ui(ui, |ui| {
                        for (orig_idx, cid, lbl) in filtered.iter().take(60) {
                            let selected = *orig_idx == self.selected_visual_idx;
                            if ui.selectable_label(selected, format!("{lbl} ({cid})")).clicked() {
                                self.selected_visual_idx = *orig_idx;
                            }
                        }
                    });
                ui.horizontal(|ui| {
                    ui.label("Caption:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.visual_caption)
                            .hint_text("optional word to bind in active lang"),
                    );
                });
                if ui.button("Send Visual / Multimodal Episode").clicked() {
                    if let Some(&(cid, _)) = self.visual_labels.get(self.selected_visual_idx) {
                        if let Some(vis) = self.engine.memory().visual_prototype(cid).map(ToOwned::to_owned) {
                            let cap = self.visual_caption.trim().to_string();
                            let input = if cap.is_empty() {
                                SensoryInput::VisualPrototype {
                                    embedding: vis,
                                    label_hint: None,
                                }
                            } else {
                                SensoryInput::MultimodalEpisode {
                                    lang: self.engine.preferred_lang().clone(),
                                    text: cap,
                                    visual_embedding: vis,
                                }
                            };
                            self.visual_caption.clear();
                            self.step_input(input);
                            self.refresh_visual_labels();
                        }
                    }
                }

                ui.separator();
                ui.strong("Perceptual Frame (Audio / Sensor / Motor)");
                ui.horizontal(|ui| {
                    ui.label("Mod:");
                    ui.add(egui::TextEdit::singleline(&mut self.sense_modality).desired_width(60.0));
                    ui.label("Bands:");
                    ui.add(egui::TextEdit::singleline(&mut self.sense_bands).desired_width(145.0));
                    if ui.button("Sense").clicked() {
                        self.send_perceptual_frame();
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Unify:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.unify_a)
                            .desired_width(70.0)
                            .hint_text("C123"),
                    );
                    ui.label("<->");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.unify_b)
                            .desired_width(90.0)
                            .hint_text("word/C#"),
                    );
                    if ui.button("Link").clicked() {
                        self.teach_identity_online();
                    }
                });

                ui.separator();
                ui.strong("Bind Translation Online (0 duplicates)");
                ui.horizontal(|ui| {
                    ui.label("Lang:");
                    ui.add(egui::TextEdit::singleline(&mut self.teach_lang).desired_width(36.0));
                    ui.label("Word:");
                    ui.add(egui::TextEdit::singleline(&mut self.teach_target_word).desired_width(90.0));
                });
                ui.horizontal(|ui| {
                    ui.label("= EN concept:");
                    ui.add(egui::TextEdit::singleline(&mut self.teach_en_word).desired_width(110.0));
                    if ui.button("Bind").clicked() {
                        self.bind_translation();
                    }
                });

                ui.separator();
                ui.strong("Stream & Compositional Responses");
                egui::ScrollArea::vertical()
                    .stick_to_bottom(true)
                    .show(ui, |ui| {
                        for entry in &self.log_entries {
                            ui.group(|ui| {
                                ui.small(format!("[Epoch {}] {}", entry.epoch, entry.input));
                                if let Some(ref resp) = entry.response {
                                    ui.strong(format!("-> {resp}"));
                                }
                                ui.small(format!(
                                    "Policy: [{}] | RIM: [{}]",
                                    entry.policy_summary, entry.rim_summary
                                ));
                                if !entry.actions_note.is_empty() {
                                    ui.colored_label(
                                        egui::Color32::from_rgb(132, 224, 152),
                                        &entry.actions_note,
                                    );
                                }
                            });
                        }
                    });
            });

        // Center Hebbian graph canvas.
        egui::CentralPanel::default().show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.heading("Live Hebbian & Associative Graph");
                ui.separator();
                ui.colored_label(category_color(SemanticCategory::Location), "Location");
                ui.colored_label(category_color(SemanticCategory::PhysicalObject), "Object");
                ui.colored_label(category_color(SemanticCategory::Action), "Action");
                ui.colored_label(category_color(SemanticCategory::Property), "Property");
                ui.colored_label(category_color(SemanticCategory::LivingBeing), "Living");
                ui.colored_label(category_color(SemanticCategory::SpatialRelation), "SpatialRel");
                ui.colored_label(category_color(SemanticCategory::Abstract), "Abstract");
                ui.colored_label(category_color(SemanticCategory::Unknown), "Provisional");
                ui.colored_label(egui::Color32::from_rgb(72, 224, 232), "Nameless");
                for ec in self.engine.memory().emergent_categories() {
                    ui.colored_label(
                        emergent_color(ec.id),
                        format!("Emergent({}: {})", ec.name, ec.members.len()),
                    );
                }
            });
            let latest = self.history.back();
            draw_hebbian_graph(ui, &self.engine, latest);
        });
    }
}

fn default_data_root() -> PathBuf {
    if let Ok(custom) = std::env::var("NOEMA_DATA_DIR") {
        return PathBuf::from(custom);
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .map(|root| root.join("data"))
        .unwrap_or_else(|| PathBuf::from("data"))
}

fn parse_string_flag(args: &[String], flag: &str) -> Result<Option<String>, String> {
    let mut i = 0usize;
    while i < args.len() {
        if args[i] == flag {
            let val = args
                .get(i + 1)
                .ok_or_else(|| format!("missing value after {flag}"))?;
            return Ok(Some(val.clone()));
        }
        i += 1;
    }
    Ok(None)
}

fn init_device(smoke_test: bool) -> Result<(Device, String), String> {
    if smoke_test {
        if let Ok((dev, setup)) = Device::wgpu_options()
            .device_kind(DeviceKind::IntegratedGpu(0))
            .init_with_setup()
        {
            let info = setup.adapter.get_info();
            return Ok((dev, format!("{} ({:?})", info.name, info.backend)));
        }
        return Ok((Device::flex(), "CPU Flex fallback".to_string()));
    }
    match Device::wgpu_options()
        .device_kind(DeviceKind::IntegratedGpu(0))
        .init_with_setup()
    {
        Ok((dev, setup)) => {
            let info = setup.adapter.get_info();
            Ok((dev, format!("{} ({:?})", info.name, info.backend)))
        }
        Err(first_err) => {
            let (dev, setup) = Device::wgpu_options()
                .device_kind(DeviceKind::DefaultDevice)
                .init_with_setup()
                .map_err(|second_err| format!("WGPU init failed: {first_err}; {second_err}"))?;
            let info = setup.adapter.get_info();
            Ok((dev, format!("{} ({:?})", info.name, info.backend)))
        }
    }
}

fn build_engine(
    session_dir: &Path,
    use_starter: bool,
    device: Device,
) -> Result<(CognitiveEngine, String), String> {
    let data_root = default_data_root();
    let infer_device = device.clone().without_autodiff();

    let loaded_session = load_live_session(session_dir)
        .map_err(|e| format!("failed loading session '{}': {e}", session_dir.display()))?;
    let resumed = loaded_session.is_some();

    let (mem, opt_learner, banner) = if let Some((mem, learner)) = loaded_session {
        let msg = format!(
            "Resumed session from '{}' ({} concepts, {} synapses).",
            session_dir.display(),
            mem.concept_count(),
            mem.total_synapse_count()
        );
        (mem, Some(learner), msg)
    } else if use_starter {
        let mem = seed_english_lexicon(64);
        let msg = format!("Loaded 64d starter lexicon ({} concepts).", mem.concept_count());
        (mem, None, msg)
    } else {
        let grounding_ckpt = data_root.join("checkpoints").join("grounding_256d.bpk");
        if grounding_ckpt.is_file() {
            let paths =
                ensure_datasets(&data_root.join("cache")).map_err(|e| format!("dataset error: {e}"))?;
            let wn = WordNetCorpus::load_from_dir(&paths.wordnet_dir)
                .map_err(|e| format!("WordNet parse failed: {e}"))?;
            let cifar = Cifar100Dataset::load_from_dir(&paths.cifar100_dir)
                .map_err(|e| format!("CIFAR-100 parse failed: {e}"))?;
            let cifar_keys = align_cifar100_to_wordnet(&cifar, &wn)
                .map_err(|e| format!("alignment failed: {e}"))?;
            let lexicon = SelectedLexicon::build(&wn, &cifar_keys, 4000);
            let grounding_model = ConceptualGroundingModel::new(DEFAULT_CONCEPT_DIM, &infer_device)
                .load_checkpoint(&grounding_ckpt)
                .map_err(|e| format!("failed loading grounding checkpoint: {e}"))?;
            let mem = hydrate_grounded_memory(
                &grounding_model,
                &wn,
                &lexicon,
                &cifar.train,
                &infer_device,
            )
            .map_err(|e| format!("hydration failed: {e}"))?;
            let msg = format!("Hydrated {} WordNet 256d concepts.", mem.concept_count());
            (mem, None, msg)
        } else {
            let mem = seed_english_lexicon(64);
            let msg = format!(
                "No 256d grounding checkpoint; using 64d starter ({} concepts).",
                mem.concept_count()
            );
            (mem, None, msg)
        }
    };

    let dim = mem.dim();
    let ws_cfg = WorkspaceConfig {
        num_slots: 8,
        dim,
        memory_decay: 0.05,
    };
    let ws_model = if dim == DEFAULT_CONCEPT_DIM {
        let p = data_root.join("checkpoints").join("workspace_jepa_256d.bpk");
        if p.is_file() {
            WorkspaceModel::new(&ws_cfg, &infer_device)
                .load_checkpoint(&p)
                .map_err(|e| format!("failed loading workspace checkpoint: {e}"))?
        } else {
            WorkspaceModel::new(&ws_cfg, &infer_device)
        }
    } else {
        WorkspaceModel::new(&ws_cfg, &infer_device)
    };

    let mut engine = CognitiveEngine::new(ws_model, mem, ws_cfg, device);
    if dim == DEFAULT_CONCEPT_DIM {
        let rim_p = data_root.join("checkpoints").join("rim_specialists_256d.bpk");
        if rim_p.is_file() {
            let rim = RimSpecialistBank::new(&RimConfig::for_dim(dim), &infer_device)
                .load_checkpoint(&rim_p)
                .map_err(|e| format!("failed loading RIM checkpoint: {e}"))?;
            engine = engine.with_rim_bank(rim);
        }
        let pol_p = data_root.join("checkpoints").join("policy_256d.bpk");
        if pol_p.is_file() {
            let pol = ActiveInferencePolicy::new(&PolicyConfig::for_dim(dim), &infer_device)
                .load_checkpoint(&pol_p)
                .map_err(|e| format!("failed loading policy checkpoint: {e}"))?;
            engine = engine.with_policy(pol);
        }
    }

    if let Some(learner) = opt_learner {
        engine = engine.with_frame_learner(learner);
    } else {
        let frame_p = data_root
            .join("checkpoints")
            .join("frame_learner_bilingual.json");
        if frame_p.is_file() {
            let fl = SyntacticFrameLearner::load_json(&frame_p)
                .map_err(|e| format!("failed loading frame learner: {e}"))?;
            engine = engine.with_frame_learner(fl);
        }
    }

    if resumed {
        let _ = load_session_neural_state_into_engine(&mut engine, session_dir)
            .map_err(|e| format!("failed loading neural session state: {e}"))?;
    }

    Ok((engine, banner))
}

fn run_smoke_test(explicit_session: Option<PathBuf>, use_starter: bool) -> Result<(), String> {
    let temp_dir = std::env::temp_dir().join(format!(
        "noema_inspector_smoke_{}",
        std::process::id()
    ));
    let cleanup_temp = explicit_session.is_none();
    let session_dir = explicit_session.unwrap_or_else(|| temp_dir.clone());
    if cleanup_temp {
        let _ = std::fs::remove_dir_all(&session_dir);
    }

    let (device, adapter) = init_device(true)?;
    let (engine, banner) = build_engine(&session_dir, use_starter, device.clone())?;
    let mut app = InspectorApp::new(engine, session_dir.clone(), banner.clone());
    println!("Inspector smoke-test initialized on {adapter}: {banner}");

    // Epoch 1: EN narrative
    app.step_input(SensoryInput::Utterance {
        lang: LanguageTag::en(),
        text: "the traveler walked toward the forest".to_string(),
    });
    // Epoch 2: EN zero-shot location induction
    app.step_input(SensoryInput::Utterance {
        lang: LanguageTag::en(),
        text: "she arrived at the valdris".to_string(),
    });
    // Epoch 3: Multimodal PT grounding from first available visual prototype
    let en = LanguageTag::en();
    let pt = LanguageTag::pt();
    let forest_vis = app
        .engine
        .memory()
        .resolve_lexeme_with_hint(&en, "forest", Some(noema_core::PartOfSpeech::Noun))
        .first()
        .and_then(|&(cid, _)| app.engine.memory().visual_prototype(cid).map(ToOwned::to_owned))
        .ok_or_else(|| "missing visual prototype for 'forest'".to_string())?;
    app.step_input(SensoryInput::MultimodalEpisode {
        lang: pt.clone(),
        text: "floresta".to_string(),
        visual_embedding: forest_vis,
    });
    // Epoch 4: Online /teach binding
    app.teach_lang = "pt".to_string();
    app.teach_target_word = "oceano".to_string();
    app.teach_en_word = "ocean".to_string();
    app.bind_translation();
    // Epoch 5: PT utterance query
    app.engine.set_preferred_lang(pt);
    app.step_input(SensoryInput::Utterance {
        lang: LanguageTag::pt(),
        text: "floresta".to_string(),
    });
    app.engine.set_preferred_lang(en.clone());
    // Epoch 6–12: Milestone 7 provisional + natural-language relational grounding + sleep emergent category
    for utt in [
        "she walks towards the sun",
        "towards is a direction",
        "she walks northward the sun",
        "northward is a direction",
        "she walks ahead the sun",
        "ahead is a direction",
    ] {
        app.step_input(SensoryInput::Utterance {
            lang: en.clone(),
            text: utt.to_string(),
        });
    }
    app.step_sleep();
    assert!(
        app.engine
            .memory()
            .emergent_categories()
            .iter()
            .any(|ec| ec.name == "direction" && ec.members.len() >= 3),
        "expected sleep to materialize Emergent(direction) with >= 3 members"
    );
    app.step_input(SensoryInput::Utterance {
        lang: en,
        text: "she walks zentrix the sun".to_string(),
    });

    assert!(app.history.len() >= 5, "expected recorded telemetry epochs");
    let last_tel = app.history.back().ok_or("missing final telemetry")?;
    println!(
        "Smoke-test complete: last_F={:.3}, slots={}, emergent_cats={}, step_ms={:.2}ms",
        last_tel.free_energy,
        last_tel.slot_energies.len(),
        app.engine.memory().emergent_categories().len(),
        app.last_step_ms
    );
    for entry in &app.log_entries {
        if let Some(ref resp) = entry.response {
            println!("  [Epoch {:02}] response: {resp}", entry.epoch);
        }
    }

    app.save_session_now();
    let reloaded = load_live_session(&session_dir)
        .map_err(|e| format!("session reload failed: {e}"))?
        .ok_or_else(|| "expected saved session files to exist".to_string())?;
    assert!(
        reloaded
            .0
            .emergent_categories()
            .iter()
            .any(|ec| ec.name == "direction" && ec.members.len() >= 3),
        "expected CBOR reload to preserve Emergent(direction)"
    );
    if cleanup_temp {
        let _ = std::fs::remove_dir_all(&session_dir);
    }
    println!(
        "Inspector session persistence verified ({} concepts, {} emergent categories reloaded).",
        reloaded.0.concept_count(),
        reloaded.0.emergent_categories().len()
    );
    let _ = device;
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let smoke = args.iter().any(|a| a == "--smoke-test");
    let starter = args.iter().any(|a| a == "--starter");
    let session_arg = match parse_string_flag(&args[1..], "--session") {
        Ok(s) => s.map(PathBuf::from),
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::FAILURE;
        }
    };

    if smoke {
        return match run_smoke_test(session_arg, starter) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("smoke-test error: {err}");
                ExitCode::FAILURE
            }
        };
    }

    let session_dir = session_arg.unwrap_or_else(|| default_data_root().join("sessions").join("live"));
    let (device, adapter) = match init_device(false) {
        Ok(res) => res,
        Err(err) => {
            eprintln!("GPU init error: {err}");
            return ExitCode::FAILURE;
        }
    };
    let (engine, banner) = match build_engine(&session_dir, starter, device) {
        Ok(res) => res,
        Err(err) => {
            eprintln!("Inspector init error: {err}");
            return ExitCode::FAILURE;
        }
    };

    let app = InspectorApp::new(engine, session_dir, format!("{adapter} | {banner}"));
    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1360.0, 840.0])
            .with_min_inner_size([960.0, 620.0]),
        ..Default::default()
    };

    if let Err(err) = eframe::run_native(
        "noema — Cognitive EEG Inspector",
        native_options,
        Box::new(|_cc| Ok(Box::new(app))),
    ) {
        eprintln!("eframe error: {err}");
        return ExitCode::FAILURE;
    }

    ExitCode::SUCCESS
}
