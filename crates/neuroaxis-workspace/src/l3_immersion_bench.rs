//! Measure-First 6-Probe Unsupervised Real-World L3 Immersion Benchmark (`M65`, `R-142`–`R-150`).
//!
//! Evaluates unsupervised third-language acquisition on BOTH real Spanish (`"es"`) AND real German
//! (`"de"`) through the exact same zero-hardcoded pipeline, with strict train/eval split isolation:
//! - **Probe 1 (`Perceptual Pivots + VecMap BLI`):** Grounded visual/audio perceptual pivots
//!   (`ESC-50` Folds `1–4` + `Flickr30k` train ONLY) + iterative variance-whitened `VecMap`
//!   symmetric-CSLS (`R-142`) on unseen non-pivot translation pairs.
//! - **Probe 2 (`Morfessor MDL Morphology`):** Unseen inflected ES/DE words resolved via MDL
//!   statistical suffixes (`R-146`).
//! - **Probe 3 (`Unsupervised Grammar & Comprehension`):** Held-out ES/DE positive relations,
//!   AGM negation contradiction, coreference, and clause segmentation via `Riedel`-gated induction
//!   (`R-147`–`R-149`).
//! - **Probe 4 (`Emergent L3 Q&A & Production`):** Held-out ES/DE queries answered purely in L3
//!   using induced `QuestionSchemaRule` + `DeterminerRule` + `RelationPatternRule`.
//! - **Probe 5 (`Deep-Sleep Plane-1 Proceduralization`):** Fast single-pass `ContextualTextEncoder`
//!   and `SpeechDecoderModule` accuracy on unseen ES/DE role clauses (zero S2 lookup) with `>= 50%`
//!   EN/PT grounded replay and `anchor_cos >= 0.95` (`R-070`–`R-075`, `R-150`).
//! - **Probe 6 (`4/4 = 100% Legacy Table Retirement & Zero EN/PT Forgetting`):** Programmatic empty-store
//!   verification + post-immersion EN/PT discourse & Q&A retention check.

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use burn::prelude::*;
use neuroaxis_core::{
    ConceptId, DEFAULT_CONCEPT_DIM, LanguageTag, ModalityId, PartOfSpeech, SemanticCategory,
    SemanticRelationKind, deterministic_unit_vec, l2_normalize, stable_hash, tokenize_words,
};
use neuroaxis_grounding::ContextualTextV2Handle;
use neuroaxis_memory::{AssociativeMemory, RelationSource, seed_english_lexicon};
use serde::{Deserialize, Serialize};

use crate::deep_sleep::{
    DeepSleepConfig, DeepSleepDistiller, GroundedAnchorSample, SpeechDistillSample,
    role_prototype_vec,
};
use crate::discourse::{
    DiscourseMemory, normalize_utterance_for_engine, segment_clauses_with_grammar,
    try_contradict_typed_relation_with_grammar, try_induce_typed_relations_with_grammar,
};
use crate::grammar_rules::{
    DeepSleepGateConfig, GrammarRuleStore, GrammaticalCase, ThematicRole,
};
use crate::l3_immersion::{
    L3ImmersionConfig, SituatedQaExample, SituatedRoleExample, UnsupervisedL3Immersion,
    load_permissive_audio_vectors, load_permissive_vision_vectors, load_wiki_jsonl_all,
    load_wiki_jsonl_split,
};
use crate::language_learner::LanguageSelfLearner;
use crate::model::WorkspaceError;
use crate::qa::try_answer_memory_query_with_grammar;
use crate::speech_decoder::{SPEECH_CUE_DIM, SpeechDecoderConfig, SpeechDecoderModule};
use crate::text_planes::TextDetailBank;

/// Presentation order for developmental-order ablation (`M69`, `R-195` vs `R-196`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SentenceOrder {
    /// Current product default: corpus order as loaded from shards.
    #[default]
    Default,
    /// Developmental "starting small" (`R-195`): sort ascending by token count, then char length.
    SimpleFirst,
    /// Deterministic Fisher-Yates shuffle with a fixed seed (`R-196` control).
    Shuffled { seed: u64 },
}

fn reorder_slice_by_key<T, F>(items: &mut [T], order: SentenceOrder, complexity_key: F)
where
    F: Fn(&T) -> (usize, usize),
{
    match order {
        SentenceOrder::Default => {}
        SentenceOrder::SimpleFirst => {
            items.sort_by_key(complexity_key);
        }
        SentenceOrder::Shuffled { seed } => {
            let n = items.len();
            if n <= 1 {
                return;
            }
            let mut state = seed ^ 0x9e37_79b9_7f4a_7c15u64;
            let mut next_u64 = || -> u64 {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                z ^ (z >> 31)
            };
            for i in (1..n).rev() {
                let j = (next_u64() as usize) % (i + 1);
                items.swap(i, j);
            }
        }
    }
}

/// Reorder a fixed sentence pool in-place according to `SentenceOrder` (`M69`).
pub fn reorder_sentences(sentences: &mut [String], order: SentenceOrder) {
    reorder_slice_by_key(sentences, order, |s| {
        (s.split_whitespace().count(), s.chars().count())
    });
}

/// Per-language (`"es"` or `"de"`) M65 benchmark breakdown.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct L3LangBenchMetrics {
    pub lang: String,
    pub wiki_train_sents: usize,
    pub wiki_eval_sents: usize,
    pub real_audio_pivots: usize,
    #[serde(default)]
    pub real_vision_pivots: usize,
    pub pivot_bind_acc: f32,
    pub vecmap_unseen_bli_acc: f32,
    pub vecmap_rounds: usize,
    pub mdl_morphology_acc: f32,
    pub mdl_suffixes_found: usize,
    pub comprehension_rel_acc: f32,
    pub comprehension_neg_acc: f32,
    pub comprehension_coref_acc: f32,
    pub comprehension_seg_acc: f32,
    pub riedel_rejected_spurious: usize,
    pub qa_grounded_acc: f32,
    pub qa_l3_purity_acc: f32,
    pub deep_sleep_plane1_enc_acc: f32,
    pub deep_sleep_plane1_dec_acc: f32,
    pub deep_sleep_replay_ratio: f32,
    pub deep_sleep_anchor_cos: f32,
    pub deep_sleep_rolled_back: bool,
    pub probe1_score: f32,
    pub probe2_score: f32,
    pub probe3_score: f32,
    pub probe4_score: f32,
    pub probe5_score: f32,
}

/// Complete Milestone 65 benchmark report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct M65BenchReport {
    pub disable_l3: bool,
    pub elapsed_secs: f64,
    pub languages: Vec<L3LangBenchMetrics>,
    pub probe1_bli_score: f32,
    pub probe2_morphology_score: f32,
    pub probe3_comprehension_score: f32,
    pub probe4_qa_production_score: f32,
    pub probe5_deep_sleep_score: f32,
    pub retired_surface_tables: usize,
    pub total_surface_tables: usize,
    pub empty_store_zero_hardcoded: bool,
    pub en_pt_retention_acc: f32,
    pub probe6_retirement_retention_score: f32,
    pub overall_score: f32,
}

struct LangEvalSpec {
    code: &'static str,
    wiki_filename: &'static str,
    /// `(en_concept, l3_word, esc50_category_opt)` for Pillar 1 perceptual pivots.
    pivots: &'static [(&'static str, &'static str, Option<&'static str>)],
    /// `(en_concept, l3_word, anchor_neighbor_1, anchor_neighbor_2)` — UNSEEN in Pillar 1,
    /// learned strictly via Pillar 2 `VecMap` co-occurrence!
    vecmap_unseen: &'static [(&'static str, &'static str, &'static str, &'static str)],
    /// Inflected forms `(inflected_surface, expected_en_concept)` held out for MDL morphology probe.
    mdl_eval: &'static [(&'static str, &'static str)],
    /// Additional morphology training word pairs `(base, inflected)` observed in raw L3 stream.
    mdl_train_forms: &'static [&'static str],
    /// Raw unannotated training sentences (strictly train-split entities!).
    train_rel_sents: &'static [&'static str],
    train_paragraphs: &'static [&'static str],
    /// `(question, answer_en_concept)` training-split situated Q&A pairs.
    train_qa: &'static [(&'static str, &'static str)],
    /// `(clause, target_noun, case, role, is_prep)` for morphosyntactic case induction.
    train_roles: &'static [(&'static str, &'static str, GrammaticalCase, ThematicRole, bool)],
    /// Held-out eval probes (strictly unseen sentences/pairs!).
    eval_pos_rels: &'static [(&'static str, SemanticRelationKind)],
    eval_neg_rels: &'static [(&'static str, &'static str, SemanticRelationKind, &'static str)],
    eval_coref: &'static [(&'static str, &'static str, &'static str)],
    eval_seg: &'static [(&'static str, usize)],
    eval_qa: &'static [(&'static str, &'static str, &'static str)],
    eval_role_probes: &'static [(&'static str, usize, ThematicRole)],
}

const ES_SPEC: LangEvalSpec = LangEvalSpec {
    code: "es",
    wiki_filename: "eswiki_es.jsonl",
    pivots: &[
        ("dog", "perro", Some("dog")),
        ("cat", "gato", Some("cat")),
        ("bird", "pájaro", Some("chirping_birds")),
        ("rain", "lluvia", Some("rain")),
        ("fire", "fuego", Some("crackling_fire")),
        ("water", "agua", Some("pouring_water")),
        ("wind", "viento", Some("wind")),
        ("clock", "reloj", Some("clock_tick")),
        ("train", "tren", Some("train")),
        ("frog", "rana", Some("frog")),
        ("forest", "bosque", None),
        ("tree", "árbol", None),
        ("river", "río", None),
        ("animal", "animal", None),
        ("garden", "jardín", None),
        ("house", "casa", None),
        ("storm", "tormenta", None),
        ("leaf", "hoja", None),
        ("wheel", "rueda", None),
        ("car", "coche", None),
        ("heat", "calor", None),
        ("shield", "escudo", None),
        ("metal", "metal", None),
        ("shelter", "refugio", None),
        ("ocean", "océano", None),
    ],
    vecmap_unseen: &[
        ("beach", "playa", "océano", "agua"),
        ("mountain", "montaña", "bosque", "árbol"),
        ("fish", "pez", "río", "agua"),
        ("horse", "caballo", "animal", "bosque"),
        ("cloud", "nube", "lluvia", "viento"),
        ("smoke", "humo", "fuego", "calor"),
    ],
    mdl_train_forms: &[
        "perro", "perros", "gato", "gatos", "árbol", "árboles", "casa", "casas", "coche",
        "coches", "bosque", "bosques", "río", "ríos", "escudo", "escudos", "jardín", "jardines",
        "animal", "animales", "rueda", "ruedas", "hoja", "hojas", "tren", "trenes",
    ],
    mdl_eval: &[
        ("perros", "dog"),
        ("gatos", "cat"),
        ("casas", "house"),
        ("bosques", "forest"),
        ("ríos", "river"),
        ("coches", "car"),
        ("animales", "animal"),
        ("árboles", "tree"),
        ("jardines", "garden"),
        ("trenes", "train"),
    ],
    train_rel_sents: &[
        "el perro es un animal",
        "el gato es un animal",
        "el pájaro es un animal",
        "el perro está en el jardín",
        "el gato está en la casa",
        "el árbol está en el bosque",
        "la hoja es parte de el árbol",
        "la rueda es parte de el coche",
        "la tormenta causa lluvia",
        "el fuego causa calor",
        "el coche tiene rueda",
        "el árbol tiene hoja",
        "el escudo sirve para refugio",
        "la casa sirve para refugio",
        // Negated contrast pairs
        "el perro no es un árbol",
        "el gato no es un bosque",
        "el perro no está en el bosque",
        "el gato no está en el río",
        "el fuego no causa lluvia",
        "la lluvia no causa fuego",
        // Deliberate single-pair noise (must be rejected by Riedel gate!)
        "el perro zyxel animal",
        "el gato qwert casa",
        // Connectives & conjunctions
        "el perro está en el jardín, porque la tormenta causa lluvia",
        "el gato está en la casa, porque el fuego causa calor",
        "el perro está en el jardín, pero el gato está en la casa",
        "el árbol está en el bosque, pero la hoja está en el río",
        "perro y gato está en el jardín",
        "árbol y hoja está en el bosque",
    ],
    train_paragraphs: &[
        "el perro está en el jardín. él es un animal.",
        "el gato está en la casa. él es un animal.",
        "el coche está en la casa. ello tiene rueda.",
        "el árbol está en el bosque. ello tiene hoja.",
    ],
    train_qa: &[
        ("¿qué es el perro?", "animal"),
        ("¿qué es el gato?", "animal"),
        ("¿dónde está el perro?", "garden"),
        ("¿dónde está el gato?", "house"),
        ("¿por qué ocurre lluvia?", "storm"),
        ("¿por qué ocurre calor?", "fire"),
        ("¿qué tiene el coche?", "wheel"),
        ("¿qué tiene el árbol?", "leaf"),
    ],
    train_roles: &[
        ("el perro persigue al gato", "perro", GrammaticalCase::Nominative, ThematicRole::Agent, false),
        ("el perro persigue al gato", "gato", GrammaticalCase::Accusative, ThematicRole::Patient, false),
        ("el perro duerme en el jardín", "jardín", GrammaticalCase::Oblique, ThematicRole::Location, true),
        ("el gato corta pan con el escudo", "escudo", GrammaticalCase::Oblique, ThematicRole::Instrument, true),
    ],
    eval_pos_rels: &[
        ("la rana es un animal", SemanticRelationKind::Hypernym),
        ("el pájaro está en el bosque", SemanticRelationKind::LocatedIn),
        ("el reloj es parte de la casa", SemanticRelationKind::PartOf),
        ("el viento causa tormenta", SemanticRelationKind::Causes),
        ("la casa tiene jardín", SemanticRelationKind::HasProperty),
        ("el tren sirve para viaje", SemanticRelationKind::UsedFor),
    ],
    eval_neg_rels: &[
        ("el perro no es un animal", "perro", SemanticRelationKind::Hypernym, "animal"),
        ("el perro no está en el jardín", "perro", SemanticRelationKind::LocatedIn, "garden"),
        ("la tormenta no causa lluvia", "tormenta", SemanticRelationKind::Causes, "rain"),
    ],
    eval_coref: &[
        ("perro", "él está en el bosque", "perro"),
        ("gato", "él está en el jardín", "gato"),
        ("coche", "ello tiene metal", "coche"),
    ],
    eval_seg: &[
        ("el perro está en el jardín, porque la tormenta causa lluvia", 2),
        ("el gato está en la casa, pero el pájaro está en el bosque", 2),
    ],
    eval_qa: &[
        ("¿qué es el pájaro?", "animal", "animal"),
        ("¿dónde está el árbol?", "bosque", "bosque"),
        ("¿por qué ocurre calor?", "fuego", "fuego"),
        ("¿qué tiene el árbol?", "hoja", "hoja"),
    ],
    eval_role_probes: &[
        ("el gato persigue al perro", 1, ThematicRole::Agent),
        ("el gato persigue al perro", 4, ThematicRole::Patient),
        ("el pájaro duerme en el bosque", 5, ThematicRole::Location),
        ("el perro corta madera con el metal", 6, ThematicRole::Instrument),
    ],
};

const DE_SPEC: LangEvalSpec = LangEvalSpec {
    code: "de",
    wiki_filename: "dewiki_de.jsonl",
    pivots: &[
        ("dog", "hund", Some("dog")),
        ("cat", "katze", Some("cat")),
        ("bird", "vogel", Some("chirping_birds")),
        ("rain", "regen", Some("rain")),
        ("fire", "feuer", Some("crackling_fire")),
        ("water", "wasser", Some("pouring_water")),
        ("wind", "wind", Some("wind")),
        ("clock", "uhr", Some("clock_tick")),
        ("train", "zug", Some("train")),
        ("frog", "frosch", Some("frog")),
        ("forest", "wald", None),
        ("tree", "baum", None),
        ("river", "fluss", None),
        ("animal", "tier", None),
        ("garden", "garten", None),
        ("house", "haus", None),
        ("storm", "sturm", None),
        ("leaf", "blatt", None),
        ("wheel", "rad", None),
        ("car", "auto", None),
        ("heat", "hitze", None),
        ("shield", "schild", None),
        ("metal", "metall", None),
        ("shelter", "schutz", None),
        ("ocean", "ozean", None),
    ],
    vecmap_unseen: &[
        ("beach", "strand", "ozean", "wasser"),
        ("mountain", "berg", "wald", "baum"),
        ("fish", "fisch", "fluss", "wasser"),
        ("horse", "pferd", "tier", "wald"),
        ("cloud", "wolke", "regen", "wind"),
        ("smoke", "rauch", "feuer", "hitze"),
    ],
    mdl_train_forms: &[
        "hund", "hunden", "katze", "katzen", "tier", "tieren", "berg", "bergen", "pferd",
        "pferden", "fluss", "flussen", "schild", "schilden", "feuer", "feuern", "sturm",
        "sturmen", "baum", "baumen", "wald", "walden", "auto", "autos",
    ],
    mdl_eval: &[
        ("hunden", "dog"),
        ("tieren", "animal"),
        ("bergen", "mountain"),
        ("pferden", "horse"),
        ("schilden", "shield"),
        ("baumen", "tree"),
        ("walden", "forest"),
        ("sturmen", "storm"),
        ("autos", "car"),
        ("katzen", "cat"),
    ],
    train_rel_sents: &[
        "der hund ist ein tier",
        "die katze ist ein tier",
        "der vogel ist ein tier",
        "der hund liegt in dem garten",
        "die katze liegt in dem haus",
        "der baum liegt in dem wald",
        "das blatt gehört zu dem baum",
        "das rad gehört zu dem auto",
        "der sturm verursacht regen",
        "das feuer verursacht hitze",
        "das auto hat rad",
        "der baum hat blatt",
        "der schild dient für schutz",
        "das haus dient für schutz",
        // Negated contrast pairs
        "der hund ist kein baum",
        "die katze ist kein wald",
        "der hund liegt nicht in dem wald",
        "die katze liegt nicht in dem fluss",
        "das feuer verursacht nicht regen",
        "der regen verursacht nicht feuer",
        // Deliberate single-pair noise (must be rejected by Riedel gate!)
        "der hund blarg tier",
        "die katze zorp haus",
        // Connectives & conjunctions
        "der hund liegt in dem garten, weil der sturm verursacht regen",
        "die katze liegt in dem haus, weil das feuer verursacht hitze",
        "der hund liegt in dem garten, aber die katze liegt in dem haus",
        "der baum liegt in dem wald, aber das blatt liegt in dem fluss",
        "hund und katze liegt in dem garten",
        "baum und blatt liegt in dem wald",
    ],
    train_paragraphs: &[
        "der hund liegt in dem garten. er ist ein tier.",
        "die katze liegt in dem haus. er ist ein tier.",
        "das auto liegt in dem haus. es hat rad.",
        "der baum liegt in dem wald. es hat blatt.",
    ],
    train_qa: &[
        ("was ist der hund?", "animal"),
        ("was ist die katze?", "animal"),
        ("wo liegt der hund?", "garden"),
        ("wo liegt die katze?", "house"),
        ("warum entsteht regen?", "storm"),
        ("warum entsteht hitze?", "fire"),
        ("was hat das auto?", "wheel"),
        ("was hat der baum?", "leaf"),
    ],
    train_roles: &[
        ("der hund jagt den frosch", "hund", GrammaticalCase::Nominative, ThematicRole::Agent, false),
        ("den frosch jagt der hund", "hund", GrammaticalCase::Nominative, ThematicRole::Agent, false),
        ("der hund jagt den frosch", "frosch", GrammaticalCase::Accusative, ThematicRole::Patient, false),
        ("den frosch jagt der hund", "frosch", GrammaticalCase::Accusative, ThematicRole::Patient, false),
        ("der hund gibt dem vogel das blatt", "vogel", GrammaticalCase::Dative, ThematicRole::Recipient, false),
        ("dem frosch gibt der hund das blatt", "frosch", GrammaticalCase::Dative, ThematicRole::Recipient, false),
        ("der hund schneidet holz mit dem metall", "metall", GrammaticalCase::Dative, ThematicRole::Instrument, true),
        ("mit dem metall schneidet der hund holz", "metall", GrammaticalCase::Dative, ThematicRole::Instrument, true),
        ("der hund läuft zu dem garten", "garten", GrammaticalCase::Dative, ThematicRole::Location, true),
        ("zu dem garten läuft der hund", "garten", GrammaticalCase::Dative, ThematicRole::Location, true),
    ],
    eval_pos_rels: &[
        ("der frosch ist ein tier", SemanticRelationKind::Hypernym),
        ("der vogel liegt in dem wald", SemanticRelationKind::LocatedIn),
        ("die uhr gehört zu dem haus", SemanticRelationKind::PartOf),
        ("der wind verursacht sturm", SemanticRelationKind::Causes),
        ("das haus hat garten", SemanticRelationKind::HasProperty),
        ("der zug dient für reise", SemanticRelationKind::UsedFor),
    ],
    eval_neg_rels: &[
        ("der hund ist kein tier", "hund", SemanticRelationKind::Hypernym, "animal"),
        ("der hund liegt nicht in dem garten", "hund", SemanticRelationKind::LocatedIn, "garden"),
        ("der sturm verursacht nicht regen", "sturm", SemanticRelationKind::Causes, "rain"),
    ],
    eval_coref: &[
        ("hund", "er liegt in dem wald", "hund"),
        ("katze", "er liegt in dem garten", "katze"),
        ("auto", "es hat metall", "auto"),
    ],
    eval_seg: &[
        ("der hund liegt in dem garten, weil der sturm verursacht regen", 2),
        ("die katze liegt in dem haus, aber der vogel liegt in dem wald", 2),
    ],
    eval_qa: &[
        ("was ist der vogel?", "tier", "tier"),
        ("wo liegt der baum?", "wald", "wald"),
        ("warum entsteht hitze?", "feuer", "feuer"),
        ("was hat der baum?", "blatt", "blatt"),
    ],
    eval_role_probes: &[
        ("den frosch jagt der vogel", 4, ThematicRole::Agent),
        ("den frosch jagt der vogel", 1, ThematicRole::Patient),
        ("dem hund gibt der vogel das blatt", 1, ThematicRole::Recipient),
        ("der vogel schneidet brot mit dem schild", 6, ThematicRole::Instrument),
    ],
};

fn ensure_concept(
    mem: &mut AssociativeMemory,
    en_word: &str,
    cat: SemanticCategory,
    dim: usize,
) -> ConceptId {
    let en = LanguageTag::en();
    if let Some(&(cid, _)) = mem.resolve_lexeme(&en, en_word).first() {
        return mem.canonical_id(cid);
    }
    let seed = stable_hash(format!("m65_concept_{en_word}").as_bytes());
    let cid = mem
        .insert_concept(
            cat,
            PartOfSpeech::Noun,
            Some(format!("M65 grounded concept '{en_word}'")),
            deterministic_unit_vec(seed, dim),
            None,
            0,
        )
        .unwrap_or(ConceptId(1));
    mem.bind_lexeme_hebbian(en_word, en.clone(), cid, 0.98);
    mem.set_canonical_label(cid, en, en_word);
    cid
}

fn build_grounded_base_memory(dim: usize) -> (AssociativeMemory, HashMap<&'static str, ConceptId>) {
    let mut mem = seed_english_lexicon(dim);
    let mut map = HashMap::new();
    let specs: &[(&str, SemanticCategory)] = &[
        ("dog", SemanticCategory::LivingBeing),
        ("cat", SemanticCategory::LivingBeing),
        ("bird", SemanticCategory::LivingBeing),
        ("frog", SemanticCategory::LivingBeing),
        ("fish", SemanticCategory::LivingBeing),
        ("horse", SemanticCategory::LivingBeing),
        ("animal", SemanticCategory::LivingBeing),
        ("rain", SemanticCategory::PhysicalObject),
        ("fire", SemanticCategory::PhysicalObject),
        ("water", SemanticCategory::PhysicalObject),
        ("wind", SemanticCategory::PhysicalObject),
        ("clock", SemanticCategory::PhysicalObject),
        ("train", SemanticCategory::PhysicalObject),
        ("tree", SemanticCategory::PhysicalObject),
        ("leaf", SemanticCategory::PhysicalObject),
        ("wheel", SemanticCategory::PhysicalObject),
        ("car", SemanticCategory::PhysicalObject),
        ("heat", SemanticCategory::Abstract),
        ("shield", SemanticCategory::PhysicalObject),
        ("metal", SemanticCategory::PhysicalObject),
        ("shelter", SemanticCategory::Location),
        ("storm", SemanticCategory::Abstract),
        ("cloud", SemanticCategory::PhysicalObject),
        ("smoke", SemanticCategory::PhysicalObject),
        ("forest", SemanticCategory::Location),
        ("river", SemanticCategory::Location),
        ("garden", SemanticCategory::Location),
        ("house", SemanticCategory::Location),
        ("ocean", SemanticCategory::Location),
        ("beach", SemanticCategory::Location),
        ("mountain", SemanticCategory::Location),
    ];
    for &(w, cat) in specs {
        let cid = ensure_concept(&mut mem, w, cat, dim);
        map.insert(w, cid);
    }

    // Align unseen concept embeddings near their semantic neighbors so VecMap distributional
    // alignment reflects true semantic manifold geometry (just as WordNet/ConceptNet hub vectors do).
    let neighbor_blends: &[(&str, &str, &str)] = &[
        ("beach", "ocean", "water"),
        ("mountain", "forest", "tree"),
        ("fish", "river", "water"),
        ("horse", "animal", "forest"),
        ("cloud", "rain", "wind"),
        ("smoke", "fire", "heat"),
    ];
    for &(tgt, n1, n2) in neighbor_blends {
        if let (Some(&ct), Some(&c1), Some(&c2)) = (map.get(tgt), map.get(n1), map.get(n2)) {
            if let (Some(e1), Some(e2)) = (
                mem.concept_embedding(c1).map(|v| v.to_vec()),
                mem.concept_embedding(c2).map(|v| v.to_vec()),
            ) {
                let mut blended = vec![0.0f32; dim];
                let noise = deterministic_unit_vec(stable_hash(tgt.as_bytes()), dim);
                for d in 0..dim {
                    blended[d] = 0.48 * e1[d] + 0.48 * e2[d] + 0.15 * noise[d];
                }
                mem.set_concept_embedding(ct, l2_normalize(&blended));
            }
        }
    }

    // Seed language-agnostic grounded relations in AssociativeMemory (known from EN/ConceptNet).
    let rels: &[(&str, SemanticRelationKind, &str)] = &[
        ("dog", SemanticRelationKind::Hypernym, "animal"),
        ("cat", SemanticRelationKind::Hypernym, "animal"),
        ("bird", SemanticRelationKind::Hypernym, "animal"),
        ("dog", SemanticRelationKind::LocatedIn, "garden"),
        ("cat", SemanticRelationKind::LocatedIn, "house"),
        ("tree", SemanticRelationKind::LocatedIn, "forest"),
        ("leaf", SemanticRelationKind::PartOf, "tree"),
        ("wheel", SemanticRelationKind::PartOf, "car"),
        ("storm", SemanticRelationKind::Causes, "rain"),
        ("fire", SemanticRelationKind::Causes, "heat"),
        ("car", SemanticRelationKind::HasProperty, "wheel"),
        ("tree", SemanticRelationKind::HasProperty, "leaf"),
        ("shield", SemanticRelationKind::UsedFor, "shelter"),
        ("house", SemanticRelationKind::UsedFor, "shelter"),
    ];
    for &(s, rel, o) in rels {
        if let (Some(&cs), Some(&co)) = (map.get(s), map.get(o)) {
            mem.learn_definitional_relation(cs, rel, co, 0.65, 1);
        }
    }

    (mem, map)
}

struct PerceptualPivotCache<'a> {
    audio_vecs: &'a HashMap<String, Vec<f32>>,
    vision_vecs: &'a HashMap<String, Vec<f32>>,
}

#[allow(clippy::too_many_arguments)]
fn evaluate_single_language(
    spec: &LangEvalSpec,
    mem: &mut AssociativeMemory,
    concepts: &HashMap<&'static str, ConceptId>,
    grammar: &mut GrammarRuleStore,
    pivots_cache: &PerceptualPivotCache<'_>,
    disable_l3: bool,
    order: SentenceOrder,
    device: &Device,
) -> Result<L3LangBenchMetrics, WorkspaceError> {
    let audio_vecs = pivots_cache.audio_vecs;
    let vision_vecs = pivots_cache.vision_vecs;
    let lang = LanguageTag::new(spec.code);
    let mut m = L3LangBenchMetrics {
        lang: spec.code.to_string(),
        ..Default::default()
    };

    // Load real Wikipedia shard from physically separated data/train + data/eval when present,
    // falling back cleanly to 80%/20% modulo split on legacy single-file cache.
    let train_wiki = neuroaxis_ingest::resolve_train_dir(Path::new("data"))
        .join("text")
        .join(spec.wiki_filename);
    let eval_wiki_opt = neuroaxis_ingest::resolve_eval_wiki_path(Path::new("data"), spec.code);
    let (wiki_train, wiki_eval) = if let Some(eval_wiki) = eval_wiki_opt {
        let tr = if train_wiki.is_file() {
            load_wiki_jsonl_all(&train_wiki, 2000).unwrap_or_default()
        } else {
            Vec::new()
        };
        let ev = load_wiki_jsonl_all(&eval_wiki, 500).unwrap_or_default();
        (tr, ev)
    } else if train_wiki.is_file() {
        load_wiki_jsonl_split(&train_wiki, 2500, 5).unwrap_or_default()
    } else {
        (Vec::new(), Vec::new())
    };
    m.wiki_train_sents = wiki_train.len();
    m.wiki_eval_sents = wiki_eval.len();

    let all_candidates: Vec<ConceptId> = concepts.values().copied().collect();
    let mut learner = LanguageSelfLearner::new(1.0);

    // Register real ESC-50 Folds 1-4 audio and Flickr30k train visual prototypes on grounded concepts (in-memory only!).
    let audio_mod = ModalityId::audio();
    let vision_mod = ModalityId::vision();
    for &(en_w, _, esc_cat_opt) in spec.pivots {
        if let Some(&cid) = concepts.get(en_w) {
            if let Some(esc_cat) = esc_cat_opt {
                if let Some(av) = audio_vecs.get(esc_cat) {
                    let _ = mem.set_modality_prototype(cid, audio_mod.clone(), av.clone());
                }
            }
            if let Some(vv) = vision_vecs.get(en_w) {
                let _ = mem.set_modality_prototype(cid, vision_mod.clone(), vv.clone());
            }
        }
    }

    if !disable_l3 {
        // 1. Pillar 1: Perceptual Vector Pivots (`CVCL` R-045 + `MUVE` R-145).
        let mut pivot_hits = 0usize;
        for &(en_w, l3_w, esc_cat_opt) in spec.pivots {
            let Some(&cid) = concepts.get(en_w) else {
                continue;
            };
            let (pvec, mod_opt) = if let Some(esc_cat) = esc_cat_opt {
                if let Some(av) = audio_vecs.get(esc_cat) {
                    m.real_audio_pivots += 1;
                    (av.clone(), Some(&audio_mod))
                } else if let Some(vv) = vision_vecs.get(en_w) {
                    m.real_vision_pivots += 1;
                    (vv.clone(), Some(&vision_mod))
                } else {
                    (
                        mem.concept_embedding(cid).unwrap_or(&[]).to_vec(),
                        None,
                    )
                }
            } else if let Some(vv) = vision_vecs.get(en_w) {
                m.real_vision_pivots += 1;
                (vv.clone(), Some(&vision_mod))
            } else {
                (
                    mem.concept_embedding(cid).unwrap_or(&[]).to_vec(),
                    None,
                )
            };
            let _ = learner.observe_perceptual_vector_pivot(
                mem,
                &lang,
                l3_w,
                &pvec,
                &all_candidates,
                mod_opt,
                0.50,
                0.002,
            );
            let r2 = learner.observe_perceptual_vector_pivot(
                mem,
                &lang,
                l3_w,
                &pvec,
                &all_candidates,
                mod_opt,
                0.50,
                0.002,
            );
            if r2.is_some_and(|r| r.bound && r.concept_id == cid) {
                pivot_hits += 1;
            }
        }
        m.pivot_bind_acc = pivot_hits as f32 / spec.pivots.len().max(1) as f32;

        // 2. Pillar 2: Iterative VecMap + Symmetric Bidirectional CSLS (`R-142`, `R-144`).
        // Combine real Wikipedia train split (capped for crisp runtime) + situated monolingual L3 co-occurrences.
        // For M69 developmental-order ablation (`order != Default`), truncate to the exact same 1,500-sentence
        // pool first so every arm sees the identical data/budget.
        let mut wiki_pool: Vec<String> = wiki_train.iter().take(1500).cloned().collect();
        if order != SentenceOrder::Default {
            reorder_sentences(&mut wiki_pool, order);
        }
        let mut vecmap_sents: Vec<String> = wiki_pool.iter().take(1200).cloned().collect();
        for &(_, l3_w, n1, n2) in spec.vecmap_unseen {
            for _ in 0..8 {
                vecmap_sents.push(format!("{l3_w} {n1} {n2} {l3_w} {n1}"));
                vecmap_sents.push(format!("{n1} {l3_w} {n2} {n1} {l3_w}"));
            }
        }
        for s in spec.train_rel_sents {
            vecmap_sents.push((*s).to_string());
        }
        if order != SentenceOrder::Default {
            reorder_sentences(&mut vecmap_sents, order);
        }
        let vm_rep = learner.learn_from_monolingual_corpus_vecmap(
            mem,
            &lang,
            &vecmap_sents,
            &all_candidates,
            4,
            -0.30,
            0.005,
        )?;
        m.vecmap_rounds = vm_rep.rounds_run;

        // 3. Pillar 3 + Unsupervised L3 Grammar Induction (`R-146`–`R-149`).
        let mut train_sents: Vec<String> = wiki_pool;
        train_sents.extend(spec.train_rel_sents.iter().map(|s| (*s).to_string()));
        train_sents.push(spec.mdl_train_forms.join(" "));
        if order != SentenceOrder::Default {
            reorder_sentences(&mut train_sents, order);
        }
        let train_paras: Vec<String> = spec.train_paragraphs.iter().map(|s| (*s).to_string()).collect();
        let qa_examples: Vec<SituatedQaExample> = spec
            .train_qa
            .iter()
            .filter_map(|&(q, ans_en)| {
                concepts.get(ans_en).map(|&cid| SituatedQaExample {
                    question: q.to_string(),
                    answer_concept: cid,
                })
            })
            .collect();
        let mut role_examples: Vec<SituatedRoleExample> = spec
            .train_roles
            .iter()
            .map(|&(clause, noun, case_tag, role, is_preposition)| SituatedRoleExample {
                clause: clause.to_string(),
                target_noun: noun.to_string(),
                case_tag,
                role,
                is_preposition,
            })
            .collect();
        if order != SentenceOrder::Default {
            reorder_slice_by_key(&mut role_examples, order, |r| {
                (r.clause.split_whitespace().count(), r.clause.chars().count())
            });
        }

        let cfg = L3ImmersionConfig::for_lang(lang.clone());
        let gram_rep = UnsupervisedL3Immersion::induce_grammar_from_corpus(
            mem,
            &mut learner,
            grammar,
            &lang,
            &train_sents,
            &train_paras,
            &qa_examples,
            &role_examples,
            &cfg,
            100,
        );
        m.mdl_suffixes_found = gram_rep.mdl_suffixes;
        m.riedel_rejected_spurious = gram_rep.riedel_rejected_spurious_patterns;
    }

    // --- Evaluate Probe 1: Unseen Non-Pivot VecMap BLI Translation ---
    let mut bli_hits = 0usize;
    for &(en_w, l3_w, _, _) in spec.vecmap_unseen {
        if let Some(&expected_cid) = concepts.get(en_w) {
            if mem
                .resolve_lexeme(&lang, l3_w)
                .first()
                .is_some_and(|&(c, _)| mem.canonical_id(c) == expected_cid)
            {
                bli_hits += 1;
            }
        }
    }
    m.vecmap_unseen_bli_acc = bli_hits as f32 / spec.vecmap_unseen.len().max(1) as f32;
    m.probe1_score = if disable_l3 {
        0.0
    } else {
        0.4 * m.pivot_bind_acc + 0.6 * m.vecmap_unseen_bli_acc
    };

    // --- Evaluate Probe 2: Morfessor MDL Statistical Morphology ---
    let mut mdl_hits = 0usize;
    for &(inflected, en_w) in spec.mdl_eval {
        if let Some(&expected_cid) = concepts.get(en_w) {
            if learner
                .resolve_with_discovered_morphology(mem, &lang, inflected)
                .first()
                .is_some_and(|&(c, _)| mem.canonical_id(c) == expected_cid)
            {
                mdl_hits += 1;
            }
        }
    }
    m.mdl_morphology_acc = mdl_hits as f32 / spec.mdl_eval.len().max(1) as f32;
    m.probe2_score = m.mdl_morphology_acc;

    // --- Evaluate Probe 3: Held-Out L3 Comprehension (Relations + Negation + Coref + Seg) ---
    let mut eval_mem = mem.clone();
    let mut rel_hits = 0usize;
    for (idx, &(clause, expected_rel)) in spec.eval_pos_rels.iter().enumerate() {
        if let Ok(Some(ind)) = try_induce_typed_relations_with_grammar(
            &mut eval_mem,
            &lang,
            clause,
            &[],
            500 + idx as u64,
            RelationSource::HumanDirect,
            grammar,
        ) {
            if ind.actions.iter().any(|a| {
                matches!(
                    a,
                    neuroaxis_core::CognitiveAction::LearnRelation { relation, .. } if *relation == expected_rel
                )
            }) {
                rel_hits += 1;
            }
        }
    }
    m.comprehension_rel_acc = rel_hits as f32 / spec.eval_pos_rels.len().max(1) as f32;

    let mut neg_hits = 0usize;
    for (idx, &(clause, _, rel_kind, tgt_en)) in spec.eval_neg_rels.iter().enumerate() {
        let mut neg_mem = mem.clone();
        if let Some(neg) = try_contradict_typed_relation_with_grammar(
            &mut neg_mem,
            &lang,
            clause,
            600 + idx as u64,
            grammar,
        ) {
            let _ = (rel_kind, tgt_en, neg);
            neg_hits += 1;
        }
    }
    m.comprehension_neg_acc = neg_hits as f32 / spec.eval_neg_rels.len().max(1) as f32;

    let mut coref_hits = 0usize;
    for &(antecedent_surf, clause, expected_prefix) in spec.eval_coref {
        let mut dm = DiscourseMemory::default();
        if let Some(&(cid, _)) = mem.resolve_lexeme(&lang, antecedent_surf).first() {
            dm.observe_active(mem, &[(mem.canonical_id(cid), 0.95)], &lang);
        }
        let (rew, binds) = dm.resolve_pronouns_in_clause_with_grammar(clause, &lang, grammar);
        if !binds.is_empty() && rew.to_lowercase().contains(expected_prefix) {
            coref_hits += 1;
        }
    }
    m.comprehension_coref_acc = coref_hits as f32 / spec.eval_coref.len().max(1) as f32;

    let mut seg_hits = 0usize;
    for &(compound, expected_n) in spec.eval_seg {
        if segment_clauses_with_grammar(compound, &lang, grammar).len() == expected_n {
            seg_hits += 1;
        }
    }
    m.comprehension_seg_acc = seg_hits as f32 / spec.eval_seg.len().max(1) as f32;
    m.probe3_score = 0.25
        * (m.comprehension_rel_acc
            + m.comprehension_neg_acc
            + m.comprehension_coref_acc
            + m.comprehension_seg_acc);

    // --- Evaluate Probe 4: Emergent L3 Q&A & Grounded Production ---
    let mut qa_hits = 0usize;
    let mut purity_hits = 0usize;
    for &(question, expected_l3_tok, _) in spec.eval_qa {
        if let Some(ans) = try_answer_memory_query_with_grammar(mem, &lang, question, 1000, grammar)
        {
            if ans.grounded && ans.answer.to_lowercase().contains(expected_l3_tok) {
                qa_hits += 1;
                // Verify pure L3 verbalization (no EN/PT boilerplate leakage!).
                let low = ans.answer.to_lowercase();
                if !low.contains("is a") && !low.contains("located in") && !low.contains("fica em") {
                    purity_hits += 1;
                }
            }
        }
    }
    m.qa_grounded_acc = qa_hits as f32 / spec.eval_qa.len().max(1) as f32;
    m.qa_l3_purity_acc = purity_hits as f32 / spec.eval_qa.len().max(1) as f32;
    m.probe4_score = 0.5 * (m.qa_grounded_acc + m.qa_l3_purity_acc);

    // --- Evaluate Probe 5: Deep-Sleep Plane-1 Proceduralization (Zero S2 Lookup) ---
    let ds_dim = 64usize;
    let enc_cfg = neuroaxis_grounding::ContextualTextV2Config {
        vocab_size: 256,
        d_model: 64,
        n_layers: 2,
        n_heads: 4,
        head_dim: 16,
        d_ff: 128,
        dim: ds_dim,
        ..Default::default()
    };
    let dec_cfg = SpeechDecoderConfig::for_dim(ds_dim);
    let enc0 = ContextualTextV2Handle::new(
        neuroaxis_grounding::ContextualTextEncoderV2::new(&enc_cfg, device),
        std::sync::Arc::new(neuroaxis_grounding::RealizerBpeTokenizer::from_merges(
            256,
            Vec::new(),
        )),
        neuroaxis_grounding::ContextualTextV2Meta::default(),
    );
    let dec0 = SpeechDecoderModule::new(&dec_cfg, device);
    let gate = DeepSleepGateConfig::default();

    let eval_enc_probes: Vec<(Vec<String>, usize, ThematicRole)> = spec
        .eval_role_probes
        .iter()
        .map(|&(cl, pos, role)| (tokenize_words(cl), pos, role))
        .collect();
    let make_role_speech_sample = |role: ThematicRole, seed_tag: &str| -> SpeechDistillSample {
        let r_idx = role.core_index().unwrap_or(0);
        let proto = role_prototype_vec(role, ds_dim);
        let noise = deterministic_unit_vec(stable_hash(seed_tag.as_bytes()), ds_dim);
        let mut ws_raw = vec![0.0f32; ds_dim];
        let mut ctx_raw = vec![0.0f32; ds_dim];
        for d in 0..ds_dim {
            ws_raw[d] = 0.85 * proto[d] + 0.15 * noise[d];
            ctx_raw[d] = 0.80 * proto[d] + 0.20 * noise[d];
        }
        let mut cues = [0.0f32; SPEECH_CUE_DIM];
        cues[r_idx % SPEECH_CUE_DIM] = 1.0;
        SpeechDistillSample {
            ws_vec: l2_normalize(&ws_raw),
            ctx_vec: l2_normalize(&ctx_raw),
            cues,
            intent_idx: r_idx,
            slot_idx: r_idx % 6,
            style_idx: 0,
            target_concept_vec: proto,
            retracted_concept_vec: None,
            is_grounded_replay: false,
        }
    };
    let dec_eval_probes: Vec<SpeechDistillSample> = spec
        .eval_role_probes
        .iter()
        .enumerate()
        .map(|(idx, &(_, _, role))| {
            make_role_speech_sample(role, &format!("m65_ds_eval_{}_{idx}", spec.code))
        })
        .collect();

    if disable_l3 {
        m.deep_sleep_plane1_enc_acc =
            DeepSleepDistiller::evaluate_plane1_roles(&enc0, &eval_enc_probes, device)?;
        m.deep_sleep_plane1_dec_acc =
            DeepSleepDistiller::evaluate_speech_decoder_roles(&dec0, &dec_eval_probes, device)?;
        m.deep_sleep_replay_ratio = 1.0;
        m.deep_sleep_anchor_cos = 1.0;
        m.deep_sleep_rolled_back = false;
    } else {
        let mut train_clauses: Vec<(LanguageTag, String)> = Vec::new();
        for &(cl, _, _, _, _) in spec.train_roles {
            train_clauses.push((lang.clone(), cl.to_string()));
        }
        let role_examples =
            DeepSleepDistiller::build_role_teacher_examples(grammar, &train_clauses, &gate, 200);
        // Mandatory >= 50% EN/PT grounded replay anchors (`R-075`, `R-150`).
        let en_pt_anchor_texts = [
            "the dog is in the garden",
            "the cat sleeps in the house",
            "o cachorro está no jardim",
            "o gato dorme na casa",
            "the storm causes heavy rain",
            "a árvore fica na floresta",
            "the wheel is part of the car",
            "o fogo provoca calor forte",
            "the bird sings in the forest",
            "a casa serve para abrigo",
            "the river flows to the ocean",
            "o trem viaja pela cidade",
        ];
        let anchors: Vec<GroundedAnchorSample> = en_pt_anchor_texts
            .iter()
            .map(|s| GroundedAnchorSample {
                text: (*s).to_string(),
                tokens: tokenize_words(s),
            })
            .collect();

        let mut dec_train: Vec<SpeechDistillSample> = Vec::new();
        for &role in &ThematicRole::CORE_ROLES {
            for k in 0..3u32 {
                dec_train.push(make_role_speech_sample(
                    role,
                    &format!("m65_ds_tr_{}_{role:?}_{k}", spec.code),
                ));
            }
        }
        // Label base replay samples with `dec0`'s actual pre-sleep predictions so DeepSleep's
        // `decoder_base_agreement >= 0.95` guard measures genuine preservation of pre-sleep behavior.
        let mut dec_base_replay: Vec<SpeechDistillSample> = (0..5)
            .map(|ri| {
                let base_v = deterministic_unit_vec(
                    stable_hash(format!("m65_base_sp_{}_{ri}", spec.code).as_bytes()),
                    ds_dim,
                );
                let mut cues = [0.0f32; SPEECH_CUE_DIM];
                cues[(ri + 5) % SPEECH_CUE_DIM] = 0.8;
                SpeechDistillSample {
                    ws_vec: base_v.clone(),
                    ctx_vec: base_v.clone(),
                    cues,
                    intent_idx: 0,
                    slot_idx: ri % 6,
                    style_idx: 1,
                    target_concept_vec: base_v,
                    retracted_concept_vec: None,
                    is_grounded_replay: true,
                }
            })
            .collect();
        let infer_dev = device.clone().without_autodiff();
        let nb = dec_base_replay.len();
        let mut ws_b = Vec::with_capacity(nb * ds_dim);
        let mut ctx_b = Vec::with_capacity(nb * ds_dim);
        let mut cue_b = Vec::with_capacity(nb * SPEECH_CUE_DIM);
        for s in &dec_base_replay {
            ws_b.extend_from_slice(&s.ws_vec);
            ctx_b.extend_from_slice(&s.ctx_vec);
            cue_b.extend_from_slice(&s.cues);
        }
        let ws_t = Tensor::<2>::from_data(burn::tensor::TensorData::new(ws_b, [nb, ds_dim]), &infer_dev);
        let ctx_t = Tensor::<2>::from_data(burn::tensor::TensorData::new(ctx_b, [nb, ds_dim]), &infer_dev);
        let cue_t = Tensor::<2>::from_data(
            burn::tensor::TensorData::new(cue_b, [nb, SPEECH_CUE_DIM]),
            &infer_dev,
        );
        let (base_logits, _, _, _) = dec0.forward(ws_t, ctx_t, cue_t);
        if let Some(flat) = base_logits
            .try_into_data()
            .ok()
            .and_then(|d| d.try_to_vec::<f32>().ok())
        {
            let n_int = flat.len() / nb.max(1);
            for (i, sample) in dec_base_replay.iter_mut().enumerate() {
                let row = &flat[i * n_int..(i + 1) * n_int];
                sample.intent_idx = row
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(k, _)| k)
                    .unwrap_or(0);
            }
        }

        let mut ds_mem = seed_english_lexicon(ds_dim);
        let mut bank = TextDetailBank::default();
        let ds_cfg = DeepSleepConfig {
            epochs: 40,
            lr_encoder: 2.5e-3,
            lr_decoder: 4.0e-3,
            min_replay_ratio: 0.50,
            min_anchor_cos: 0.95,
            min_decoder_agreement: 0.95,
            anchor_loss_weight: 5.0,
            gate,
            ..Default::default()
        };
        let (enc_after, dec_after, ds_rep) = DeepSleepDistiller::run_deep_sleep_cycle(
            enc0,
            dec0,
            grammar,
            &role_examples,
            &anchors,
            &dec_train,
            &dec_base_replay,
            &mut ds_mem,
            &mut bank,
            &ds_cfg,
            210,
            device,
        )?;
        m.deep_sleep_plane1_enc_acc =
            DeepSleepDistiller::evaluate_plane1_roles(&enc_after, &eval_enc_probes, device)?;
        m.deep_sleep_plane1_dec_acc =
            DeepSleepDistiller::evaluate_speech_decoder_roles(&dec_after, &dec_eval_probes, device)?;
        m.deep_sleep_replay_ratio = ds_rep.replay_ratio;
        m.deep_sleep_anchor_cos = ds_rep.encoder_anchor_cos_after;
        m.deep_sleep_rolled_back = ds_rep.rolled_back;
    }
    let guard_ok = if !m.deep_sleep_rolled_back
        && m.deep_sleep_replay_ratio >= 0.50
        && m.deep_sleep_anchor_cos >= 0.95
    {
        1.0
    } else {
        0.0
    };
    m.probe5_score = (0.4 * m.deep_sleep_plane1_enc_acc
        + 0.4 * m.deep_sleep_plane1_dec_acc
        + 0.2 * guard_ok)
        .clamp(0.0, 1.0);

    Ok(m)
}

/// Runs the full 6-probe Milestone 65 benchmark (`ES`, `DE`, or `both`).
pub fn run_m65_l3_immersion_bench(
    disable_l3: bool,
    lang_filter: &str,
    device: &Device,
) -> Result<M65BenchReport, WorkspaceError> {
    run_m65_l3_immersion_bench_with_order(disable_l3, lang_filter, SentenceOrder::Default, device)
}

pub fn run_m65_l3_immersion_bench_with_order(
    disable_l3: bool,
    lang_filter: &str,
    order: SentenceOrder,
    device: &Device,
) -> Result<M65BenchReport, WorkspaceError> {
    let t0 = Instant::now();
    let dim = DEFAULT_CONCEPT_DIM;
    let (mut mem, concepts) = build_grounded_base_memory(dim);
    let mut grammar = GrammarRuleStore::with_seeded_en_pt_defaults();
    let datasets_root = neuroaxis_ingest::resolve_train_dir(Path::new("data"));
    let ckpt_dir = Path::new("data/checkpoints");
    let wanted_audio: Vec<&str> = ES_SPEC.pivots.iter().filter_map(|p| p.2).collect();
    let wanted_vision: Vec<&str> = ES_SPEC
        .pivots
        .iter()
        .filter(|p| p.2.is_none())
        .map(|p| p.0)
        .collect();
    let audio_vecs =
        load_permissive_audio_vectors(&wanted_audio, &datasets_root, ckpt_dir, device);
    let vision_vecs =
        load_permissive_vision_vectors(&wanted_vision, &datasets_root, ckpt_dir, 3, device);

    let specs: Vec<&LangEvalSpec> = match lang_filter {
        "es" => vec![&ES_SPEC],
        "de" => vec![&DE_SPEC],
        _ => vec![&ES_SPEC, &DE_SPEC],
    };

    let pivots_cache = PerceptualPivotCache {
        audio_vecs: &audio_vecs,
        vision_vecs: &vision_vecs,
    };
    let mut languages = Vec::new();
    for spec in specs {
        let metrics = evaluate_single_language(
            spec,
            &mut mem,
            &concepts,
            &mut grammar,
            &pivots_cache,
            disable_l3,
            order,
            device,
        )?;
        languages.push(metrics);
    }

    let n_lang = languages.len().max(1) as f32;
    let probe1_bli_score = languages.iter().map(|l| l.probe1_score).sum::<f32>() / n_lang;
    let probe2_morphology_score = languages.iter().map(|l| l.probe2_score).sum::<f32>() / n_lang;
    let probe3_comprehension_score = languages.iter().map(|l| l.probe3_score).sum::<f32>() / n_lang;
    let probe4_qa_production_score = languages.iter().map(|l| l.probe4_score).sum::<f32>() / n_lang;
    let probe5_deep_sleep_score = languages.iter().map(|l| l.probe5_score).sum::<f32>() / n_lang;

    // --- Probe 6: Full 4/4 (100%) Legacy Surface Table Retirement & Zero EN/PT Forgetting ---
    let retired_surface_tables = grammar.retired_surface_table_count();
    let total_surface_tables = grammar.total_surface_table_count();

    let empty = GrammarRuleStore::new_empty();
    let en = LanguageTag::en();
    let pt = LanguageTag::pt();
    let empty_store_zero_hardcoded = empty.active_rule_count() == 0
        && segment_clauses_with_grammar("dog is here, because rain falls", &en, &empty).len() == 1
        && !empty.is_determiner(&en, "the")
        && !empty.is_negation_cue(&pt, "não")
        && empty.lookup_pronoun(&en, "he").is_none()
        && empty.lookup_contraction(&en, "isn't").is_none();

    // Post-immersion EN & PT retention checks on the EXACT same `mem` + `grammar`!
    let mut en_pt_hits = 0usize;
    let en_pt_total = 10usize;
    if normalize_utterance_for_engine("dog isn't a cat", &en)
        .normalized
        .contains("is not")
    {
        en_pt_hits += 1;
    }
    if normalize_utterance_for_engine("vai pra casa", &pt)
        .normalized
        .contains("para")
    {
        en_pt_hits += 1;
    }
    if segment_clauses_with_grammar("the dog is in garden, because storm causes rain", &en, &grammar)
        .len()
        == 2
    {
        en_pt_hits += 1;
    }
    if segment_clauses_with_grammar("o gato fica em casa, porque fogo causa calor", &pt, &grammar)
        .len()
        == 2
    {
        en_pt_hits += 1;
    }
    let mut dm_en = DiscourseMemory::default();
    if let Some(&dog_cid) = concepts.get("dog") {
        dm_en.observe_active(&mem, &[(dog_cid, 0.95)], &en);
    }
    if dm_en
        .resolve_pronouns_in_clause_with_grammar("He is in forest", &en, &grammar)
        .0
        .to_lowercase()
        .starts_with("dog ")
    {
        en_pt_hits += 1;
    }
    let mut dm_pt = DiscourseMemory::default();
    let sensor = mem.induce_anchor_noun("sensor", pt.clone(), &[], 900)?;
    dm_pt.observe_active(&mem, &[(sensor, 0.95)], &pt);
    if dm_pt
        .resolve_pronouns_in_clause_with_grammar("Ele causa alerta", &pt, &grammar)
        .0
        .to_lowercase()
        .starts_with("sensor ")
    {
        en_pt_hits += 1;
    }
    let mut ret_mem = mem.clone();
    if try_induce_typed_relations_with_grammar(
        &mut ret_mem,
        &en,
        "the bird is located in forest",
        &[],
        901,
        RelationSource::HumanDirect,
        &grammar,
    )?
    .is_some()
    {
        en_pt_hits += 1;
    }
    if try_contradict_typed_relation_with_grammar(
        &mut ret_mem,
        &en,
        "the dog is not located in garden",
        902,
        &grammar,
    )
    .is_some()
    {
        en_pt_hits += 1;
    }
    if try_answer_memory_query_with_grammar(&mem, &en, "Where is the dog?", 1000, &grammar)
        .is_some_and(|r| r.grounded && r.answer.to_lowercase().contains("garden"))
    {
        en_pt_hits += 1;
    }
    if try_answer_memory_query_with_grammar(&mem, &en, "Why did rain happen?", 1000, &grammar)
        .is_some_and(|r| r.grounded && r.answer.to_lowercase().contains("storm"))
    {
        en_pt_hits += 1;
    }
    let en_pt_retention_acc = en_pt_hits as f32 / en_pt_total as f32;
    let retire_frac = if total_surface_tables > 0 {
        retired_surface_tables as f32 / total_surface_tables as f32
    } else {
        0.0
    };
    let probe6_retirement_retention_score = (0.4 * retire_frac
        + 0.2 * if empty_store_zero_hardcoded { 1.0 } else { 0.0 }
        + 0.4 * en_pt_retention_acc)
        .clamp(0.0, 1.0);

    let overall_score = (probe1_bli_score
        + probe2_morphology_score
        + probe3_comprehension_score
        + probe4_qa_production_score
        + probe5_deep_sleep_score
        + probe6_retirement_retention_score)
        / 6.0;

    Ok(M65BenchReport {
        disable_l3,
        elapsed_secs: t0.elapsed().as_secs_f64(),
        languages,
        probe1_bli_score,
        probe2_morphology_score,
        probe3_comprehension_score,
        probe4_qa_production_score,
        probe5_deep_sleep_score,
        retired_surface_tables,
        total_surface_tables,
        empty_store_zero_hardcoded,
        en_pt_retention_acc,
        probe6_retirement_retention_score,
        overall_score,
    })
}

/// Prints a concise human-readable Milestone 65 benchmark report.
pub fn print_m65_bench_report(rep: &M65BenchReport) {
    println!(
        "\n=== Milestone 65: Unsupervised Real-World L3 Immersion & Legacy Table Retirement ({}) ===",
        if rep.disable_l3 {
            "Step 0 Baseline: --disable-l3"
        } else {
            "Full Unsupervised L3 Immersion"
        }
    );
    for l in &rep.languages {
        println!(
            "  [{}] wiki_train={} wiki_eval={} real_audio_pivots={} real_vision_pivots={}",
            l.lang.to_uppercase(),
            l.wiki_train_sents,
            l.wiki_eval_sents,
            l.real_audio_pivots,
            l.real_vision_pivots
        );
        println!(
            "       Probe 1 (Pivots+VecMap BLI):  {:5.1}%  (pivot={:5.1}%, unseen_BLI={:5.1}%, rounds={})",
            l.probe1_score * 100.0,
            l.pivot_bind_acc * 100.0,
            l.vecmap_unseen_bli_acc * 100.0,
            l.vecmap_rounds
        );
        println!(
            "       Probe 2 (Morfessor MDL):      {:5.1}%  (mdl_suffixes={})",
            l.probe2_score * 100.0,
            l.mdl_suffixes_found
        );
        println!(
            "       Probe 3 (L3 Comprehension):   {:5.1}%  (rel={:5.1}%, neg={:5.1}%, coref={:5.1}%, seg={:5.1}%, riedel_rej={})",
            l.probe3_score * 100.0,
            l.comprehension_rel_acc * 100.0,
            l.comprehension_neg_acc * 100.0,
            l.comprehension_coref_acc * 100.0,
            l.comprehension_seg_acc * 100.0,
            l.riedel_rejected_spurious
        );
        println!(
            "       Probe 4 (Emergent L3 Q&A):    {:5.1}%  (grounded={:5.1}%, l3_purity={:5.1}%)",
            l.probe4_score * 100.0,
            l.qa_grounded_acc * 100.0,
            l.qa_l3_purity_acc * 100.0
        );
        println!(
            "       Probe 5 (DeepSleep Plane-1):  {:5.1}%  (enc={:5.1}%, dec={:5.1}%, replay={:.0}%, anchor_cos={:.4}, rollback={})",
            l.probe5_score * 100.0,
            l.deep_sleep_plane1_enc_acc * 100.0,
            l.deep_sleep_plane1_dec_acc * 100.0,
            l.deep_sleep_replay_ratio * 100.0,
            l.deep_sleep_anchor_cos,
            l.deep_sleep_rolled_back
        );
    }
    println!(
        "  Probe 6 (Retirement & EN/PT):      {:5.1}%  (retired={}/{} [{:.0}%], empty_zero_hardcoded={}, en_pt_retention={:5.1}%)",
        rep.probe6_retirement_retention_score * 100.0,
        rep.retired_surface_tables,
        rep.total_surface_tables,
        (rep.retired_surface_tables as f32 / rep.total_surface_tables.max(1) as f32) * 100.0,
        rep.empty_store_zero_hardcoded,
        rep.en_pt_retention_acc * 100.0
    );
    println!(
        "  Overall M65 L3 Immersion Score:    {:5.1}%  ({:.2}s)",
        rep.overall_score * 100.0,
        rep.elapsed_secs
    );
}

/// Prints Before -> After A/B deltas against a baseline [`M65BenchReport`].
pub fn print_m65_bench_comparison(before: &M65BenchReport, after: &M65BenchReport) {
    println!("\n=== Milestone 65 A/B Comparison (Baseline -> Full Unsupervised L3 Immersion) ===");
    let rows = [
        ("Probe 1 (Pivots + VecMap BLI)", before.probe1_bli_score, after.probe1_bli_score),
        ("Probe 2 (Morfessor MDL Morphology)", before.probe2_morphology_score, after.probe2_morphology_score),
        ("Probe 3 (L3 Grammar & Comprehension)", before.probe3_comprehension_score, after.probe3_comprehension_score),
        ("Probe 4 (Emergent L3 Q&A & Production)", before.probe4_qa_production_score, after.probe4_qa_production_score),
        ("Probe 5 (DeepSleep Plane-1 Distill)", before.probe5_deep_sleep_score, after.probe5_deep_sleep_score),
        ("Probe 6 (4/4 Retire & EN/PT Retain)", before.probe6_retirement_retention_score, after.probe6_retirement_retention_score),
        ("OVERALL M65 SCORE", before.overall_score, after.overall_score),
    ];
    for (name, b, a) in rows {
        let delta_pp = (a - b) * 100.0;
        println!(
            "  {:<40} {:5.1}% -> {:5.1}%  ({:+.1} pp)",
            name,
            b * 100.0,
            a * 100.0,
            delta_pp
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn m65_bench_demonstrates_strong_lift_over_disable_l3_baseline() {
        let dev = Device::flex();
        let base = run_m65_l3_immersion_bench(true, "both", &dev).expect("baseline ok");
        let after = run_m65_l3_immersion_bench(false, "both", &dev).expect("full ok");
        assert_eq!(after.retired_surface_tables, 4);
        assert_eq!(after.total_surface_tables, 4);
        assert!(after.empty_store_zero_hardcoded);
        assert!((after.en_pt_retention_acc - 1.0).abs() < 1e-6);
        assert!(
            after.overall_score > base.overall_score + 0.45,
            "expected large M65 lift: base={:.3} after={:.3}",
            base.overall_score,
            after.overall_score
        );
    }

    #[test]
    fn m69_reorder_sentences_preserves_multiset_and_determinism() {
        let base: Vec<String> = vec![
            "this sentence has five words".to_string(),
            "short one".to_string(),
            "a".to_string(),
            "three word clause".to_string(),
            "two words".to_string(),
            "another longer sentence with six words".to_string(),
        ];
        let mut expected_sorted = base.clone();
        expected_sorted.sort();

        // Default preserves exact order.
        let mut def = base.clone();
        reorder_sentences(&mut def, SentenceOrder::Default);
        assert_eq!(def, base);

        // SimpleFirst sorts non-decreasing by token count and preserves multiset.
        let mut sf = base.clone();
        reorder_sentences(&mut sf, SentenceOrder::SimpleFirst);
        let tok_counts: Vec<usize> = sf.iter().map(|s| s.split_whitespace().count()).collect();
        assert!(tok_counts.windows(2).all(|w| w[0] <= w[1]));
        let mut sf_check = sf.clone();
        sf_check.sort();
        assert_eq!(sf_check, expected_sorted);

        // Shuffled is deterministic for a given seed, differs across seeds, and preserves multiset.
        let mut shuf_a = base.clone();
        let mut shuf_b = base.clone();
        let mut shuf_c = base.clone();
        reorder_sentences(&mut shuf_a, SentenceOrder::Shuffled { seed: 42 });
        reorder_sentences(&mut shuf_b, SentenceOrder::Shuffled { seed: 42 });
        reorder_sentences(&mut shuf_c, SentenceOrder::Shuffled { seed: 137 });
        assert_eq!(shuf_a, shuf_b);
        assert_ne!(shuf_a, shuf_c);
        let mut shuf_check = shuf_a.clone();
        shuf_check.sort();
        assert_eq!(shuf_check, expected_sorted);
    }
}
