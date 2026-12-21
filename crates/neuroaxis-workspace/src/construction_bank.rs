//! Milestone 99 (`DIALOGUE-3`, `R-247`, `R-248`): Episodic Construction Bank.
//!
//! Stores grounded conversational phrasing skeletons keyed by
//! `(DialogueAct, AffectBucket, ConfidenceBucket, Lang)` with optional `512d` prototype vectors.
//! At inference time, the top-k matching skeletons are compiled into masked `BD3-LM` canvases
//! where `{SLOT_k}` tokens map to locked `Plane-3` copy tokens (`BPE_COPY_BASE_ID + k`) and
//! `[MASK]` tokens mark open infilling holes for neural realization.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use neuroaxis_core::cosine_similarity;
use neuroaxis_grounding::{BPE_COPY_BASE_ID, BPE_MASK_ID, BPE_PAD_ID, ByteBpeTokenizer};
use serde::{Deserialize, Serialize};

use crate::discourse::DialogueAct;

pub const DEFAULT_CONSTRUCTION_BANK_REL: &str = "data/checkpoints/construction_bank.json";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AffectBucket {
    Negative,
    Neutral,
    Positive,
}

impl AffectBucket {
    pub fn from_valence_pain_joy(valence: f32, pain: f32, joy: f32) -> Self {
        if pain >= 0.40 || valence <= -0.25 {
            Self::Negative
        } else if joy >= 0.40 || valence >= 0.25 {
            Self::Positive
        } else {
            Self::Neutral
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ConfidenceBucket {
    Low,
    Medium,
    High,
}

impl ConfidenceBucket {
    pub fn from_confidence(c: f32) -> Self {
        if c < 0.45 {
            Self::Low
        } else if c < 0.78 {
            Self::Medium
        } else {
            Self::High
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConstructionEntry {
    pub id: String,
    pub act: DialogueAct,
    pub affect: AffectBucket,
    pub confidence: ConfidenceBucket,
    pub lang: String,
    /// Phrasing template containing `{SLOT_0}`, `{SLOT_1}`, ... and optional `[MASK]` holes.
    pub template: String,
    #[serde(default)]
    pub prototype_key: Option<Vec<f32>>,
    #[serde(default)]
    pub source: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct EpisodicConstructionBank {
    pub version: String,
    pub entries: Vec<ConstructionEntry>,
    #[serde(skip)]
    recent_ids: Vec<String>,
}

fn normalize_lang(lang: &str) -> String {
    lang.trim()
        .to_ascii_lowercase()
        .split(['-', '_'])
        .next()
        .unwrap_or("en")
        .to_string()
}

fn act_match_score(a: DialogueAct, b: DialogueAct) -> f32 {
    if a == b {
        1.0
    } else if matches!(
        (a, b),
        (DialogueAct::Query, DialogueAct::Assert)
            | (DialogueAct::Assert, DialogueAct::Query)
            | (DialogueAct::Query, DialogueAct::FollowUp)
            | (DialogueAct::FollowUp, DialogueAct::Query)
            | (DialogueAct::LexicalCorrect, DialogueAct::FactualCorrect)
            | (DialogueAct::FactualCorrect, DialogueAct::LexicalCorrect)
    ) {
        0.45
    } else {
        0.0
    }
}

impl EpisodicConstructionBank {
    /// Builds the default grounded multilingual (`en`, `pt`, `es`, `de`) construction bank
    /// covering all 8 `DialogueAct`s with multiple distinct natural phrasings per act/language.
    pub fn default_multilingual() -> Self {
        let mut entries = Vec::new();
        let mut push = |id: &str,
                        act: DialogueAct,
                        affect: AffectBucket,
                        confidence: ConfidenceBucket,
                        lang: &str,
                        template: &str| {
            entries.push(ConstructionEntry {
                id: id.to_string(),
                act,
                affect,
                confidence,
                lang: lang.to_string(),
                template: template.to_string(),
                prototype_key: None,
                source: "m99_default".to_string(),
            });
        };

        // ---- ENGLISH (en) ----
        push("en_q_1", DialogueAct::Query, AffectBucket::Neutral, ConfidenceBucket::High, "en",
            "{SLOT_0} relates directly to {SLOT_1}.");
        push("en_q_2", DialogueAct::Query, AffectBucket::Neutral, ConfidenceBucket::High, "en",
            "In my grounded memory, {SLOT_0} involves {SLOT_1}.");
        push("en_q_3", DialogueAct::Query, AffectBucket::Positive, ConfidenceBucket::High, "en",
            "Here is what I know: {SLOT_0} connects with {SLOT_1}.");
        push("en_q_4", DialogueAct::Query, AffectBucket::Neutral, ConfidenceBucket::Medium, "en",
            "From current context, {SLOT_0} is associated with {SLOT_1}.");
        push("en_q_5", DialogueAct::Query, AffectBucket::Neutral, ConfidenceBucket::High, "en",
            "Specifically, {SLOT_0} links to {SLOT_1} [MASK].");

        push("en_a_1", DialogueAct::Assert, AffectBucket::Neutral, ConfidenceBucket::High, "en",
            "Noted: {SLOT_0} matches {SLOT_1}.");
        push("en_a_2", DialogueAct::Assert, AffectBucket::Neutral, ConfidenceBucket::High, "en",
            "I see {SLOT_0} grounded with {SLOT_1}.");
        push("en_a_3", DialogueAct::Assert, AffectBucket::Positive, ConfidenceBucket::High, "en",
            "Right, {SLOT_0} fits clearly with {SLOT_1}.");

        push("en_t_1", DialogueAct::Teach, AffectBucket::Neutral, ConfidenceBucket::High, "en",
            "Learned: {SLOT_0} maps to {SLOT_1}.");
        push("en_t_2", DialogueAct::Teach, AffectBucket::Positive, ConfidenceBucket::High, "en",
            "Thanks, I will remember {SLOT_0} alongside {SLOT_1}.");

        push("en_lc_1", DialogueAct::LexicalCorrect, AffectBucket::Neutral, ConfidenceBucket::High, "en",
            "Understood, I will use {SLOT_0} instead of {SLOT_1}.");
        push("en_lc_2", DialogueAct::LexicalCorrect, AffectBucket::Neutral, ConfidenceBucket::High, "en",
            "Switching my phrasing to {SLOT_0} rather than {SLOT_1}.");

        push("en_fc_1", DialogueAct::FactualCorrect, AffectBucket::Neutral, ConfidenceBucket::High, "en",
            "Updated: {SLOT_0} is actually {SLOT_1}.");
        push("en_fc_2", DialogueAct::FactualCorrect, AffectBucket::Neutral, ConfidenceBucket::High, "en",
            "Got it, revising my belief so {SLOT_0} aligns with {SLOT_1}.");

        push("en_fu_1", DialogueAct::FollowUp, AffectBucket::Neutral, ConfidenceBucket::High, "en",
            "Continuing on {SLOT_0}, it also ties to {SLOT_1}.");
        push("en_fu_2", DialogueAct::FollowUp, AffectBucket::Positive, ConfidenceBucket::High, "en",
            "Following that thread, {SLOT_0} connects to {SLOT_1}.");
        push("en_fu_3", DialogueAct::FollowUp, AffectBucket::Neutral, ConfidenceBucket::Medium, "en",
            "Building on the previous turn, {SLOT_0} points to {SLOT_1}.");

        push("en_cl_1", DialogueAct::Clarify, AffectBucket::Neutral, ConfidenceBucket::Low, "en",
            "I am not sure about {SLOT_0} yet. Could you clarify what it refers to?");
        push("en_cl_2", DialogueAct::Clarify, AffectBucket::Neutral, ConfidenceBucket::Low, "en",
            "I do not have enough grounded context for {SLOT_0}. Can you tell me more?");

        push("en_ak_1", DialogueAct::Acknowledge, AffectBucket::Positive, ConfidenceBucket::High, "en",
            "Confirmed: {SLOT_0} and {SLOT_1} are saved in context.");
        push("en_ak_2", DialogueAct::Acknowledge, AffectBucket::Neutral, ConfidenceBucket::High, "en",
            "Acknowledged, keeping {SLOT_0} tied to {SLOT_1}.");

        // ---- PORTUGUESE (pt) ----
        push("pt_q_1", DialogueAct::Query, AffectBucket::Neutral, ConfidenceBucket::High, "pt",
            "{SLOT_0} se relaciona diretamente com {SLOT_1}.");
        push("pt_q_2", DialogueAct::Query, AffectBucket::Neutral, ConfidenceBucket::High, "pt",
            "Na minha memória aterrada, {SLOT_0} envolve {SLOT_1}.");
        push("pt_q_3", DialogueAct::Query, AffectBucket::Positive, ConfidenceBucket::High, "pt",
            "Pelo que sei, {SLOT_0} conecta-se a {SLOT_1}.");
        push("pt_q_4", DialogueAct::Query, AffectBucket::Neutral, ConfidenceBucket::Medium, "pt",
            "No contexto atual, {SLOT_0} aparece ligado a {SLOT_1}.");
        push("pt_q_5", DialogueAct::Query, AffectBucket::Neutral, ConfidenceBucket::High, "pt",
            "Mais precisamente, {SLOT_0} corresponde a {SLOT_1} [MASK].");

        push("pt_a_1", DialogueAct::Assert, AffectBucket::Neutral, ConfidenceBucket::High, "pt",
            "Anotado: {SLOT_0} corresponde a {SLOT_1}.");
        push("pt_a_2", DialogueAct::Assert, AffectBucket::Neutral, ConfidenceBucket::High, "pt",
            "Registro {SLOT_0} aterrado em {SLOT_1}.");
        push("pt_a_3", DialogueAct::Assert, AffectBucket::Positive, ConfidenceBucket::High, "pt",
            "Certo, {SLOT_0} se encaixa bem com {SLOT_1}.");

        push("pt_t_1", DialogueAct::Teach, AffectBucket::Neutral, ConfidenceBucket::High, "pt",
            "Aprendido: {SLOT_0} mapeia para {SLOT_1}.");
        push("pt_t_2", DialogueAct::Teach, AffectBucket::Positive, ConfidenceBucket::High, "pt",
            "Obrigado, vou lembrar de {SLOT_0} junto com {SLOT_1}.");

        push("pt_lc_1", DialogueAct::LexicalCorrect, AffectBucket::Neutral, ConfidenceBucket::High, "pt",
            "Entendido, vou usar {SLOT_0} em vez de {SLOT_1}.");
        push("pt_lc_2", DialogueAct::LexicalCorrect, AffectBucket::Neutral, ConfidenceBucket::High, "pt",
            "Ajustando meu vocabulário para {SLOT_0}, não {SLOT_1}.");

        push("pt_fc_1", DialogueAct::FactualCorrect, AffectBucket::Neutral, ConfidenceBucket::High, "pt",
            "Atualizado: {SLOT_0} é na verdade {SLOT_1}.");
        push("pt_fc_2", DialogueAct::FactualCorrect, AffectBucket::Neutral, ConfidenceBucket::High, "pt",
            "Corrigindo minha crença: {SLOT_0} alinha-se com {SLOT_1}.");

        push("pt_fu_1", DialogueAct::FollowUp, AffectBucket::Neutral, ConfidenceBucket::High, "pt",
            "Continuando sobre {SLOT_0}, isso também envolve {SLOT_1}.");
        push("pt_fu_2", DialogueAct::FollowUp, AffectBucket::Positive, ConfidenceBucket::High, "pt",
            "Seguindo esse ponto, {SLOT_0} liga-se a {SLOT_1}.");
        push("pt_fu_3", DialogueAct::FollowUp, AffectBucket::Neutral, ConfidenceBucket::Medium, "pt",
            "A partir do turno anterior, {SLOT_0} aponta para {SLOT_1}.");

        push("pt_cl_1", DialogueAct::Clarify, AffectBucket::Neutral, ConfidenceBucket::Low, "pt",
            "Ainda não tenho certeza sobre {SLOT_0}. Pode esclarecer a que se refere?");
        push("pt_cl_2", DialogueAct::Clarify, AffectBucket::Neutral, ConfidenceBucket::Low, "pt",
            "Falta contexto aterrado para {SLOT_0}. Pode explicar melhor?");

        push("pt_ak_1", DialogueAct::Acknowledge, AffectBucket::Positive, ConfidenceBucket::High, "pt",
            "Confirmado: {SLOT_0} e {SLOT_1} estão registrados no contexto.");
        push("pt_ak_2", DialogueAct::Acknowledge, AffectBucket::Neutral, ConfidenceBucket::High, "pt",
            "Combinado, mantendo {SLOT_0} vinculado a {SLOT_1}.");

        // ---- SPANISH (es) ----
        push("es_q_1", DialogueAct::Query, AffectBucket::Neutral, ConfidenceBucket::High, "es",
            "{SLOT_0} se relaciona directamente con {SLOT_1}.");
        push("es_q_2", DialogueAct::Query, AffectBucket::Neutral, ConfidenceBucket::High, "es",
            "En mi memoria fundamentada, {SLOT_0} implica {SLOT_1}.");
        push("es_q_3", DialogueAct::Query, AffectBucket::Positive, ConfidenceBucket::High, "es",
            "Según lo registrado, {SLOT_0} conecta con {SLOT_1}.");
        push("es_q_4", DialogueAct::Query, AffectBucket::Neutral, ConfidenceBucket::Medium, "es",
            "En este contexto, {SLOT_0} se asocia con {SLOT_1}.");

        push("es_a_1", DialogueAct::Assert, AffectBucket::Neutral, ConfidenceBucket::High, "es",
            "Anotado: {SLOT_0} corresponde a {SLOT_1}.");
        push("es_a_2", DialogueAct::Assert, AffectBucket::Neutral, ConfidenceBucket::High, "es",
            "Registro {SLOT_0} vinculado con {SLOT_1}.");

        push("es_t_1", DialogueAct::Teach, AffectBucket::Neutral, ConfidenceBucket::High, "es",
            "Aprendido: {SLOT_0} se asocia con {SLOT_1}.");

        push("es_lc_1", DialogueAct::LexicalCorrect, AffectBucket::Neutral, ConfidenceBucket::High, "es",
            "Entendido, usaré {SLOT_0} en lugar de {SLOT_1}.");
        push("es_lc_2", DialogueAct::LexicalCorrect, AffectBucket::Neutral, ConfidenceBucket::High, "es",
            "Cambio mi término a {SLOT_0} y no {SLOT_1}.");

        push("es_fc_1", DialogueAct::FactualCorrect, AffectBucket::Neutral, ConfidenceBucket::High, "es",
            "Actualizado: {SLOT_0} es en realidad {SLOT_1}.");
        push("es_fc_2", DialogueAct::FactualCorrect, AffectBucket::Neutral, ConfidenceBucket::High, "es",
            "Corrigiendo el dato: {SLOT_0} corresponde a {SLOT_1}.");

        push("es_fu_1", DialogueAct::FollowUp, AffectBucket::Neutral, ConfidenceBucket::High, "es",
            "Siguiendo con {SLOT_0}, también se relaciona con {SLOT_1}.");
        push("es_fu_2", DialogueAct::FollowUp, AffectBucket::Positive, ConfidenceBucket::High, "es",
            "Continuando ese hilo, {SLOT_0} apunta a {SLOT_1}.");

        push("es_cl_1", DialogueAct::Clarify, AffectBucket::Neutral, ConfidenceBucket::Low, "es",
            "No tengo suficiente contexto sobre {SLOT_0}. ¿Puedes aclararlo?");
        push("es_cl_2", DialogueAct::Clarify, AffectBucket::Neutral, ConfidenceBucket::Low, "es",
            "Aún no conozco bien {SLOT_0}. ¿Me das más detalles?");

        push("es_ak_1", DialogueAct::Acknowledge, AffectBucket::Positive, ConfidenceBucket::High, "es",
            "Confirmado: {SLOT_0} y {SLOT_1} quedan guardados.");
        push("es_ak_2", DialogueAct::Acknowledge, AffectBucket::Neutral, ConfidenceBucket::High, "es",
            "Entendido, mantengo {SLOT_0} ligado a {SLOT_1}.");

        // ---- GERMAN (de) ----
        push("de_q_1", DialogueAct::Query, AffectBucket::Neutral, ConfidenceBucket::High, "de",
            "{SLOT_0} hängt direkt mit {SLOT_1} zusammen.");
        push("de_q_2", DialogueAct::Query, AffectBucket::Neutral, ConfidenceBucket::High, "de",
            "In meinem verankerten Gedächtnis betrifft {SLOT_0} {SLOT_1}.");
        push("de_q_3", DialogueAct::Query, AffectBucket::Positive, ConfidenceBucket::High, "de",
            "Nach aktuellem Stand verbindet sich {SLOT_0} mit {SLOT_1}.");
        push("de_q_4", DialogueAct::Query, AffectBucket::Neutral, ConfidenceBucket::Medium, "de",
            "In diesem Kontext gehört {SLOT_0} zu {SLOT_1}.");

        push("de_a_1", DialogueAct::Assert, AffectBucket::Neutral, ConfidenceBucket::High, "de",
            "Vermerkt: {SLOT_0} entspricht {SLOT_1}.");
        push("de_a_2", DialogueAct::Assert, AffectBucket::Neutral, ConfidenceBucket::High, "de",
            "Ich halte {SLOT_0} zusammen mit {SLOT_1} fest.");

        push("de_t_1", DialogueAct::Teach, AffectBucket::Neutral, ConfidenceBucket::High, "de",
            "Gelernt: {SLOT_0} gehört zu {SLOT_1}.");

        push("de_lc_1", DialogueAct::LexicalCorrect, AffectBucket::Neutral, ConfidenceBucket::High, "de",
            "Verstanden, ich verwende {SLOT_0} statt {SLOT_1}.");
        push("de_lc_2", DialogueAct::LexicalCorrect, AffectBucket::Neutral, ConfidenceBucket::High, "de",
            "Ich wechsle meine Wortwahl zu {SLOT_0} statt {SLOT_1}.");

        push("de_fc_1", DialogueAct::FactualCorrect, AffectBucket::Neutral, ConfidenceBucket::High, "de",
            "Aktualisiert: {SLOT_0} ist tatsächlich {SLOT_1}.");
        push("de_fc_2", DialogueAct::FactualCorrect, AffectBucket::Neutral, ConfidenceBucket::High, "de",
            "Korrigiert: {SLOT_0} steht nun mit {SLOT_1} im Einklang.");

        push("de_fu_1", DialogueAct::FollowUp, AffectBucket::Neutral, ConfidenceBucket::High, "de",
            "Weiter zu {SLOT_0}: Es bezieht sich auch auf {SLOT_1}.");
        push("de_fu_2", DialogueAct::FollowUp, AffectBucket::Positive, ConfidenceBucket::High, "de",
            "Anknüpfend daran verbindet sich {SLOT_0} mit {SLOT_1}.");

        push("de_cl_1", DialogueAct::Clarify, AffectBucket::Neutral, ConfidenceBucket::Low, "de",
            "Ich bin mir bei {SLOT_0} noch unsicher. Kannst du das näher erläutern?");
        push("de_cl_2", DialogueAct::Clarify, AffectBucket::Neutral, ConfidenceBucket::Low, "de",
            "Mir fehlt Kontext zu {SLOT_0}. Was genau ist gemeint?");

        push("de_ak_1", DialogueAct::Acknowledge, AffectBucket::Positive, ConfidenceBucket::High, "de",
            "Bestätigt: {SLOT_0} und {SLOT_1} sind im Kontext gespeichert.");
        push("de_ak_2", DialogueAct::Acknowledge, AffectBucket::Neutral, ConfidenceBucket::High, "de",
            "Alles klar, {SLOT_0} bleibt mit {SLOT_1} verknüpft.");

        Self {
            version: "m99-bank-v1".to_string(),
            entries,
            recent_ids: Vec::new(),
        }
    }

    pub fn insert(&mut self, entry: ConstructionEntry) {
        if !self.entries.iter().any(|e| e.id == entry.id) {
            self.entries.push(entry);
        }
    }

    /// Retrieves top-`k` grounded skeletons matching `(act, affect, confidence, lang)` and optional
    /// semantic `query_vec`, applying a mild recency penalty so consecutive turns rotate phrasing.
    pub fn retrieve_top_k(
        &mut self,
        act: DialogueAct,
        affect: AffectBucket,
        confidence: ConfidenceBucket,
        lang: &str,
        query_vec: Option<&[f32]>,
        k: usize,
    ) -> Vec<ConstructionEntry> {
        let short = normalize_lang(lang);
        let mut scored: Vec<(f32, usize)> = Vec::new();
        for (idx, e) in self.entries.iter().enumerate() {
            if normalize_lang(&e.lang) != short {
                continue;
            }
            let mut s = act_match_score(act, e.act) * 3.0;
            if e.affect == affect {
                s += 0.6;
            }
            if e.confidence == confidence {
                s += 0.6;
            }
            if let (Some(qv), Some(pk)) = (query_vec, e.prototype_key.as_deref()) {
                if qv.len() == pk.len() && !qv.is_empty() {
                    s += cosine_similarity(qv, pk).clamp(-1.0, 1.0) * 1.2;
                }
            }
            if let Some(pos) = self.recent_ids.iter().rev().position(|id| id == &e.id) {
                s -= 1.2 / ((pos + 1) as f32);
            }
            scored.push((s, idx));
        }
        if scored.is_empty() {
            // Fallback to English if an unseeded language is queried.
            for (idx, e) in self.entries.iter().enumerate() {
                if e.lang == "en" {
                    scored.push((act_match_score(act, e.act) * 3.0, idx));
                }
            }
        }
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        let out: Vec<ConstructionEntry> = scored
            .into_iter()
            .take(k.max(1))
            .map(|(_, idx)| self.entries[idx].clone())
            .collect();
        if let Some(first) = out.first() {
            self.recent_ids.push(first.id.clone());
            if self.recent_ids.len() > 8 {
                self.recent_ids.remove(0);
            }
        }
        out
    }

    /// Compiles a `ConstructionEntry` into a fixed-length `(template_ids, hole_mask)` canvas
    /// ready for `TextVocoder::inpaint_canvas_with_adapter`.
    /// `{SLOT_k}` becomes a locked `BPE_COPY_BASE_ID + k` token when `k < n_copy_slots`.
    /// `[MASK]` becomes a masked hole (`hole_mask[p] == true`).
    pub fn compile_to_canvas(
        entry: &ConstructionEntry,
        bpe: &ByteBpeTokenizer,
        block_size: usize,
        n_copy_slots: usize,
    ) -> (Vec<u16>, Vec<bool>) {
        let mut ids: Vec<u16> = Vec::with_capacity(block_size);
        let mut holes: Vec<bool> = Vec::with_capacity(block_size);
        let mut rest = entry.template.as_str();
        while !rest.is_empty() && ids.len() < block_size {
            let next_slot = rest.find("{SLOT_");
            let next_mask = rest.find("[MASK]");
            let next_tok = match (next_slot, next_mask) {
                (Some(a), Some(b)) => {
                    if a <= b {
                        Some((a, true))
                    } else {
                        Some((b, false))
                    }
                }
                (Some(a), None) => Some((a, true)),
                (None, Some(b)) => Some((b, false)),
                (None, None) => None,
            };
            let Some((pos, is_slot)) = next_tok else {
                for tid in bpe.encode(rest) {
                    if ids.len() >= block_size {
                        break;
                    }
                    ids.push(tid);
                    holes.push(false);
                }
                break;
            };
            if pos > 0 {
                for tid in bpe.encode(&rest[..pos]) {
                    if ids.len() >= block_size {
                        break;
                    }
                    ids.push(tid);
                    holes.push(false);
                }
            }
            if ids.len() >= block_size {
                break;
            }
            if is_slot {
                let after = &rest[pos + 6..];
                if let Some(close) = after.find('}') {
                    if let Ok(slot_idx) = after[..close].parse::<usize>() {
                        if slot_idx < n_copy_slots {
                            ids.push(BPE_COPY_BASE_ID + slot_idx as u16);
                            holes.push(false);
                        } else {
                            ids.push(BPE_MASK_ID);
                            holes.push(true);
                        }
                    }
                    rest = &after[close + 1..];
                    continue;
                }
                rest = after;
            } else {
                ids.push(BPE_MASK_ID);
                holes.push(true);
                rest = &rest[pos + 6..];
            }
        }
        while ids.len() < block_size {
            ids.push(BPE_PAD_ID);
            holes.push(false);
        }
        ids.truncate(block_size);
        holes.truncate(block_size);
        (ids, holes)
    }

    /// Deterministic 100%-faithful realization filling `{SLOT_k}` directly from `copy_spans`
    /// and stripping any unfilled `[MASK]` marker cleanly.
    pub fn realize_grounded_fallback(entry: &ConstructionEntry, copy_spans: &[String]) -> String {
        let mut s = entry.template.clone();
        for (idx, sp) in copy_spans.iter().enumerate() {
            let ph = format!("{{SLOT_{idx}}}");
            s = s.replace(&ph, sp.trim());
        }
        // If a template referenced {SLOT_1} and only 1 span exists, fold cleanly.
        if s.contains("{SLOT_1}") {
            let fallback = copy_spans
                .first()
                .map(|x| x.trim())
                .unwrap_or("this topic");
            s = s.replace("{SLOT_1}", fallback);
        }
        if s.contains("{SLOT_0}") {
            s = s.replace("{SLOT_0}", "this");
        }
        s = s.replace("[MASK]", "");
        // Append any extra required copy spans beyond SLOT_1 so Plane-3 fidelity stays 100%.
        let mut lower = s.to_lowercase();
        let missing: Vec<&str> = copy_spans
            .iter()
            .skip(2)
            .map(|x| x.trim())
            .filter(|x| !x.is_empty() && !lower.contains(&x.to_lowercase()))
            .collect();
        if !missing.is_empty() {
            let base = s.trim_end_matches(['.', '!', '?']).trim();
            let joiner = match normalize_lang(&entry.lang).as_str() {
                "pt" => "e",
                "es" => "y",
                "de" => "und",
                _ => "and",
            };
            s = format!("{base} ({} {}).", joiner, missing.join(", "));
            lower = s.to_lowercase();
            let _ = lower;
        }
        let cleaned = s.split_whitespace().collect::<Vec<_>>().join(" ");
        cleaned.replace(" .", ".").replace(" ,", ",").replace(" ?", "?")
    }

    /// Count entries per language (for diagnostics).
    pub fn counts_by_lang(&self) -> HashMap<String, usize> {
        let mut m = HashMap::new();
        for e in &self.entries {
            *m.entry(normalize_lang(&e.lang)).or_insert(0) += 1;
        }
        m
    }

    pub fn save_json(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("construction bank mkdir {}: {e}", parent.display()))?;
            }
        }
        let body = serde_json::to_string_pretty(self)
            .map_err(|e| format!("construction bank serialize: {e}"))?;
        fs::write(path, body)
            .map_err(|e| format!("construction bank write {}: {e}", path.display()))
    }

    pub fn load_json(path: &Path) -> Result<Self, String> {
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("construction bank read {}: {e}", path.display()))?;
        serde_json::from_str(&raw).map_err(|e| format!("construction bank parse: {e}"))
    }

    pub fn load_or_default(path: &Path) -> Self {
        if path.is_file() {
            Self::load_json(path).unwrap_or_else(|_| Self::default_multilingual())
        } else {
            Self::default_multilingual()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neuroaxis_grounding::BPE_DEFAULT_VOCAB_SIZE;

    #[test]
    fn construction_bank_retrieves_rotates_compiles_and_persists() {
        let mut bank = EpisodicConstructionBank::default_multilingual();
        let first = bank.retrieve_top_k(
            DialogueAct::Query,
            AffectBucket::Neutral,
            ConfidenceBucket::High,
            "pt",
            None,
            2,
        );
        assert_eq!(first.len(), 2);
        let second = bank.retrieve_top_k(
            DialogueAct::Query,
            AffectBucket::Neutral,
            ConfidenceBucket::High,
            "pt",
            None,
            1,
        );
        assert_ne!(first[0].id, second[0].id, "recency penalty should rotate phrasing");

        let bpe = ByteBpeTokenizer::train_from_texts(&["hello world".to_string()], BPE_DEFAULT_VOCAB_SIZE);
        let entry = ConstructionEntry {
            id: "t1".into(),
            act: DialogueAct::Query,
            affect: AffectBucket::Neutral,
            confidence: ConfidenceBucket::High,
            lang: "en".into(),
            template: "{SLOT_0} is [MASK] {SLOT_1}.".into(),
            prototype_key: None,
            source: "test".into(),
        };
        let (ids, holes) = EpisodicConstructionBank::compile_to_canvas(&entry, &bpe, 16, 2);
        assert_eq!(ids.len(), 16);
        assert_eq!(holes.len(), 16);
        assert!(ids.contains(&BPE_COPY_BASE_ID));
        assert!(ids.contains(&(BPE_COPY_BASE_ID + 1)));
        assert!(holes.iter().any(|&h| h));

        let realized = EpisodicConstructionBank::realize_grounded_fallback(
            &entry,
            &["obsidian".into(), "volcanic glass".into(), "dark".into()],
        );
        assert!(realized.contains("obsidian"));
        assert!(realized.contains("volcanic glass"));
        assert!(realized.contains("dark"));
        assert!(!realized.contains("[MASK]"));

        let tmp = std::env::temp_dir().join("m99_bank_test.json");
        bank.save_json(&tmp).expect("save bank");
        let loaded = EpisodicConstructionBank::load_json(&tmp).expect("load bank");
        assert_eq!(loaded.entries.len(), bank.entries.len());
        let _ = fs::remove_file(&tmp);
    }
}
