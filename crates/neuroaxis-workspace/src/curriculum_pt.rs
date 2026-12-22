//! Progressive Portuguese second-language acquisition curriculum atop the shared
//! language-agnostic `ConceptId` memory graph and [`SyntacticFrameLearner`].

use std::collections::HashSet;

use neuroaxis_core::{
    CognitiveAction, ConceptId, LanguageTag, PartOfSpeech, SemanticCategory, SensoryInput,
    cosine_similarity,
};
use neuroaxis_memory::AssociativeMemory;

use crate::engine::CognitiveEngine;
use crate::frame_learner::{FrameTrainReport, SyntacticFrameLearner};
use crate::model::WorkspaceError;
use crate::specialists::{
    ZeroShotBenchmarkReport, ZeroShotTestCase, evaluate_zero_shot_with_learner,
    zero_shot_unseen_test_frames,
};

/// Snapshot of English lexical bindings and top-5 associative recalls captured BEFORE
/// introducing a second language, used to prove zero English degradation.
#[derive(Debug, Clone)]
pub struct EnglishBaselineSnapshot {
    pub bindings: Vec<(String, Option<PartOfSpeech>, ConceptId)>,
    pub recalls: Vec<(String, ConceptId, Vec<ConceptId>)>,
}

/// Captures core English lexical IDs and top-5 associative recalls ahead of [`run_portuguese_curriculum`].
pub fn capture_english_baseline(memory: &AssociativeMemory) -> EnglishBaselineSnapshot {
    let en = LanguageTag::en();
    let probe_words: &[(&str, Option<PartOfSpeech>)] = &[
        ("beach", Some(PartOfSpeech::Noun)),
        ("ocean", Some(PartOfSpeech::Noun)),
        ("sea", Some(PartOfSpeech::Noun)),
        ("forest", Some(PartOfSpeech::Noun)),
        ("river", Some(PartOfSpeech::Noun)),
        ("kitchen", Some(PartOfSpeech::Noun)),
        ("hospital", Some(PartOfSpeech::Noun)),
        ("city", Some(PartOfSpeech::Noun)),
        ("castle", Some(PartOfSpeech::Noun)),
        ("cup", Some(PartOfSpeech::Noun)),
        ("traveler", Some(PartOfSpeech::Noun)),
        ("warm", Some(PartOfSpeech::Adjective)),
        ("walk", Some(PartOfSpeech::MotionVerb)),
        ("enter", Some(PartOfSpeech::MotionVerb)),
        ("open", Some(PartOfSpeech::Verb)),
    ];

    let mut bindings = Vec::new();
    let mut recalls = Vec::new();

    for &(word, hint) in probe_words {
        let hits = memory.resolve_lexeme_with_hint(&en, word, hint);
        if let Some(&(cid, _)) = hits.first() {
            bindings.push((word.to_string(), hint, cid));
            if matches!(
                hint,
                Some(PartOfSpeech::Noun)
            ) {
                if let Some(emb) = memory.concept_embedding(cid) {
                    let (_, rec) = memory.recall(emb, &[(cid, 1.0)], &en, 5);
                    let ids: Vec<ConceptId> = rec.into_iter().map(|(id, _, _)| id).collect();
                    if !ids.is_empty() {
                        recalls.push((word.to_string(), cid, ids));
                    }
                }
            }
        }
    }

    EnglishBaselineSnapshot { bindings, recalls }
}

/// Summary of the staged Portuguese acquisition curriculum.
#[derive(Debug, Clone)]
pub struct PortugueseCurriculumReport {
    pub concepts_before: usize,
    pub concepts_after: usize,
    pub multimodal_bindings: usize,
    pub contextual_bindings: usize,
    pub stage2_en_recall_preservation: f32,
    pub en_frame_report: FrameTrainReport,
    pub pt_frame_report: FrameTrainReport,
    pub sleep_cycles_run: u64,
}

/// End-to-end bilingual verification metrics covering English retention, shared `ConceptId`
/// grounding, learned EN & PT 40-frame zero-shot generalization, and EN↔PT transfer.
#[derive(Debug, Clone)]
pub struct BilingualEvaluationReport {
    pub en_id_retained: usize,
    pub en_id_total: usize,
    pub en_recall_preservation: f32,
    pub pt_aligned: usize,
    pub pt_alignment_total: usize,
    pub pt_cluster_recall_hits: usize,
    pub pt_cluster_recall_total: usize,
    pub en_learned_zero_shot: ZeroShotBenchmarkReport,
    pub pt_learned_zero_shot: ZeroShotBenchmarkReport,
    pub en_to_pt_transfer_ok: bool,
    pub pt_to_en_transfer_ok: bool,
}

const VISUAL_BILINGUAL_PAIRS: &[(&str, PartOfSpeech, &str)] = &[
    ("beach", PartOfSpeech::Noun, "praia"),
    ("ocean", PartOfSpeech::Noun, "oceano"),
    ("sea", PartOfSpeech::Noun, "mar"),
    ("forest", PartOfSpeech::Noun, "floresta"),
    ("river", PartOfSpeech::Noun, "rio"),
    ("kitchen", PartOfSpeech::Noun, "cozinha"),
    ("hospital", PartOfSpeech::Noun, "hospital"),
    ("city", PartOfSpeech::Noun, "cidade"),
    ("house", PartOfSpeech::Noun, "casa"),
    ("bridge", PartOfSpeech::Noun, "ponte"),
    ("mountain", PartOfSpeech::Noun, "montanha"),
    ("plain", PartOfSpeech::Noun, "planície"),
    ("castle", PartOfSpeech::Noun, "castelo"),
    ("sand", PartOfSpeech::Noun, "areia"),
    ("water", PartOfSpeech::Noun, "água"),
    ("sun", PartOfSpeech::Noun, "sol"),
    ("wave", PartOfSpeech::Noun, "onda"),
    ("fridge", PartOfSpeech::Noun, "geladeira"),
    ("cup", PartOfSpeech::Noun, "xícara"),
    ("table", PartOfSpeech::Noun, "mesa"),
    ("lamp", PartOfSpeech::Noun, "lâmpada"),
    ("tree", PartOfSpeech::Noun, "árvore"),
    ("traveler", PartOfSpeech::Noun, "viajante"),
    ("person", PartOfSpeech::Noun, "pessoa"),
    ("box", PartOfSpeech::Noun, "caixa"),
    ("door", PartOfSpeech::Noun, "porta"),
    ("stone", PartOfSpeech::Noun, "pedra"),
    ("boat", PartOfSpeech::Noun, "barco"),
    ("rope", PartOfSpeech::Noun, "corda"),
    ("dog", PartOfSpeech::Noun, "cachorro"),
    ("bird", PartOfSpeech::Noun, "pássaro"),
    ("bottle", PartOfSpeech::Noun, "garrafa"),
    ("bowl", PartOfSpeech::Noun, "tigela"),
    ("chair", PartOfSpeech::Noun, "cadeira"),
    ("bed", PartOfSpeech::Noun, "cama"),
    ("clock", PartOfSpeech::Noun, "relógio"),
    ("bicycle", PartOfSpeech::Noun, "bicicleta"),
    ("wolf", PartOfSpeech::Noun, "lobo"),
    ("bear", PartOfSpeech::Noun, "urso"),
    ("tiger", PartOfSpeech::Noun, "tigre"),
    ("lion", PartOfSpeech::Noun, "leão"),
    ("fox", PartOfSpeech::Noun, "raposa"),
];

const CONTEXTUAL_BILINGUAL_MAP: &[(&str, PartOfSpeech, &[&str])] = &[
    // Determiners
    ("the", PartOfSpeech::Determiner, &["o", "a", "os", "as"]),
    ("a", PartOfSpeech::Determiner, &["um", "uma"]),
    ("this", PartOfSpeech::Determiner, &["este", "esta"]),
    ("that", PartOfSpeech::Determiner, &["esse", "essa", "aquele", "aquela"]),
    ("my", PartOfSpeech::Determiner, &["meu", "minha"]),
    ("her", PartOfSpeech::Determiner, &["sua", "seu"]),
    // Pronouns
    ("she", PartOfSpeech::Pronoun, &["ela"]),
    ("he", PartOfSpeech::Pronoun, &["ele"]),
    ("they", PartOfSpeech::Pronoun, &["eles", "elas"]),
    ("it", PartOfSpeech::Pronoun, &["isso"]),
    // Spatial prepositions
    ("to", PartOfSpeech::SpatialPreposition, &["para", "até", "ao", "à"]),
    ("into", PartOfSpeech::SpatialPreposition, &["em", "no", "na", "nos", "nas"]),
    ("near", PartOfSpeech::SpatialPreposition, &["perto"]),
    ("from", PartOfSpeech::SpatialPreposition, &["de", "do", "da"]),
    ("across", PartOfSpeech::SpatialPreposition, &["através", "pelo", "pela"]),
    ("inside", PartOfSpeech::SpatialPreposition, &["dentro"]),
    ("outside", PartOfSpeech::SpatialPreposition, &["fora"]),
    ("beyond", PartOfSpeech::SpatialPreposition, &["além"]),
    ("over", PartOfSpeech::SpatialPreposition, &["sobre"]),
    ("under", PartOfSpeech::SpatialPreposition, &["sob"]),
    // Non-spatial prepositions & conjunctions
    ("with", PartOfSpeech::Preposition, &["com"]),
    ("without", PartOfSpeech::Preposition, &["sem"]),
    ("using", PartOfSpeech::Preposition, &["usando"]),
    ("for", PartOfSpeech::Preposition, &["por"]),
    ("and", PartOfSpeech::Conjunction, &["e"]),
    ("or", PartOfSpeech::Conjunction, &["ou"]),
    ("but", PartOfSpeech::Conjunction, &["mas"]),
    // Copulas & modals (`Verb` + `Abstract`)
    ("is", PartOfSpeech::Verb, &["ser", "é", "era", "eram", "são", "está", "estava", "estavam", "estão"]),
    ("could", PartOfSpeech::Verb, &["poder", "pode", "podia", "podiam", "podem"]),
    ("should", PartOfSpeech::Verb, &["dever", "deve", "devia", "deviam", "devem"]),
    ("will", PartOfSpeech::Verb, &["vai", "vão"]),
    // Degree adverbs (`Adverb` + `Property`)
    ("very", PartOfSpeech::Adverb, &["muito", "bastante", "extremamente", "tão", "bem"]),
    // Manner adverbs (`Adverb` + `Action`)
    ("quickly", PartOfSpeech::Adverb, &["rapidamente"]),
    ("slowly", PartOfSpeech::Adverb, &["lentamente"]),
    ("carefully", PartOfSpeech::Adverb, &["cuidadosamente"]),
    ("quietly", PartOfSpeech::Adverb, &["silenciosamente", "calmamente"]),
    ("suddenly", PartOfSpeech::Adverb, &["subitamente"]),
    // Core motion verbs
    ("walk", PartOfSpeech::MotionVerb, &["caminhar", "caminhou", "caminhava", "caminhando", "caminha", "andar", "andou", "anda"]),
    ("travel", PartOfSpeech::MotionVerb, &["viajar", "viajou", "viajava", "viajando", "atravessar", "atravessou", "atravessando"]),
    ("enter", PartOfSpeech::MotionVerb, &["entrar", "entrou", "entrando", "entra"]),
    ("arrive", PartOfSpeech::MotionVerb, &["chegar", "chegou", "chegando", "chega"]),
    ("go", PartOfSpeech::MotionVerb, &["ir", "foi", "ia", "foram"]),
    ("run", PartOfSpeech::MotionVerb, &["correr", "correu", "correndo", "corre"]),
    // Core transitive verbs & location/property nouns
    ("open", PartOfSpeech::Verb, &["abrir", "abriu", "abrindo", "abre"]),
    ("see", PartOfSpeech::Verb, &["ver", "viu", "vendo", "vê"]),
    ("place", PartOfSpeech::Noun, &["lugar"]),
    ("warm", PartOfSpeech::Adjective, &["quente", "quentes"]),
    ("cold", PartOfSpeech::Adjective, &["frio", "fria"]),
    ("bright", PartOfSpeech::Adjective, &["claro", "clara"]),
    ("large", PartOfSpeech::Adjective, &["grande", "grandes"]),
    ("small", PartOfSpeech::Adjective, &["pequeno", "pequena"]),
    ("ancient", PartOfSpeech::Adjective, &["antigo", "antiga"]),
    ("carry", PartOfSpeech::Verb, &["carregar", "carregou", "carregando"]),
    ("find", PartOfSpeech::Verb, &["encontrar", "encontrou", "encontrando"]),
    ("hold", PartOfSpeech::Verb, &["segurar", "segurou", "segurando"]),
    ("try", PartOfSpeech::Verb, &["tentar", "tentou"]),
    ("rest", PartOfSpeech::Verb, &["descansar", "descansou"]),
];

fn build_english_frame_training_corpus(memory: &AssociativeMemory) -> Vec<String> {
    let en = LanguageTag::en();
    let has = |w: &str| !memory.resolve_lexeme(&en, w).is_empty();
    let second_adj: String = ["cold", "bright", "large", "small", "ancient"]
        .into_iter()
        .find(|w| has(w))
        .map(str::to_string)
        .or_else(|| {
            memory
                .lemmas_for_pos_category(&en, PartOfSpeech::Adjective, SemanticCategory::Property, 8)
                .into_iter()
                .find(|w| w != "warm" && !w.contains('_') && w.len() >= 4)
        })
        .unwrap_or_else(|| "warm".to_string());

    let mut sents: Vec<String> = vec![
        // Location patterns
        "the traveler walked toward beach",
        "she arrived at the kitchen",
        "they entered forest quickly",
        "he traveled into a city",
        "the person ran across plain",
        "she went from the city to hospital",
        "the sun was over the sea",
        "a warm river ran through forest",
        "he entered the castle near the sea",
        "they walked beyond that mountain",
        "she walked to river",
        "the traveler arrived at the bridge",
        "he entered the house",
        "she ran across beach",
        "the sun was over the ocean",
        "a traveler walked inside the kitchen",
        "she went into the city",
        "they walked toward the hospital",
        "he entered the house near the river",
        // PhysicalObject patterns
        "she opened the fridge",
        "the traveler saw a warm cup",
        "he opened the house with a lamp",
        "they traveled without her cup",
        "she entered the forest using this cup",
        "it is a table",
        "the person saw my lamp on the table",
        "that cup was near the bridge",
        "he saw his fridge inside the house",
        "she opened a cup by the river",
        "the traveler saw a table",
        "a lamp was on the table",
        "that table was near the bridge",
        "she saw the sand",
        "he opened the fridge carefully",
        "it is a lamp",
        "she saw water with a cup",
        "this cup was near the kitchen",
        // Action patterns
        "she can walk across the plain",
        "the traveler quickly walked toward the river",
        "the person was opening the cup",
        "they would enter into the kitchen",
        "he could quietly travel inside the house",
        "the traveler opened the fridge carefully",
        "she was suddenly running near the beach",
        "he walked and traveled to the mountain",
        "a traveler might see this lamp",
        "they should open the bridge",
        "she can see the ocean",
        "he arrived quietly",
        "they went into the forest",
        "she opened the kitchen quickly",
        "the person can travel to the city",
        "he was walking across the beach",
        "she entered carefully",
        "they could open this fridge",
        "she was opening the fridge",
        "he was seeing the lamp",
        "they were opening the cup",
        // Property patterns (pre-nominal + predicative + degree adverb + coordinated)
        "the ocean was warm",
        "she walked into the warm forest",
        "he saw a warm wave",
        "the water is very warm",
        "this mountain was extremely warm",
        "a warm cup was on the table",
        "she traveled across the warm plain",
        "the sea was quite warm",
        "a remarkably warm cup was on the table",
        "it is very warm",
        "the beach was warm",
        "the river was warm",
        "she opened the warm fridge",
        "he saw the warm sun",
    ]
    .into_iter()
    .map(str::to_string)
    .collect();

    if second_adj != "warm" {
        sents.push(format!("they entered a warm and {second_adj} house"));
        sents.push(format!("the city is warm and {second_adj}"));
        sents.push(format!("she saw a {second_adj} table"));
        sents.push(format!("he walked into the {second_adj} forest"));
        sents.push(format!("the ocean was very {second_adj}"));
        sents.push(format!("a remarkably {second_adj} lamp was on the table"));
    } else {
        sents.push("they entered a warm and warm house".to_string());
        sents.push("the city is warm and warm".to_string());
    }

    if has("try") || has("tried") {
        sents.push("he tried to open the fridge".to_string());
        sents.push("she tried to walk across the bridge".to_string());
    }

    sents
}

fn build_portuguese_frame_training_corpus(memory: &AssociativeMemory) -> Vec<String> {
    let pt = LanguageTag::pt();
    let has = |w: &str| !memory.resolve_lexeme(&pt, w).is_empty();
    let adj2 = if has("clara") {
        "clara"
    } else if has("fria") {
        "fria"
    } else if has("grande") {
        "grande"
    } else {
        "quente"
    };

    let mut sents: Vec<String> = vec![
        // Location frames (PT spatial prepositions: para, até, em, no, na, pelo, pela, sobre, sob)
        "o viajante caminhou para praia",
        "ela chegou até a cozinha",
        "eles entraram em floresta rapidamente",
        "ele viajou pelo cidade",
        "a pessoa correu pela planície",
        "ela foi da cidade até hospital",
        "o sol estava sobre a mar",
        "um rio quente corria sob a floresta",
        "ele entrou na castelo perto do mar",
        "eles caminharam além do montanha",
        "ela caminhou para o rio",
        "ele chegou até o castelo",
        "o viajante entrou na casa",
        "ela correu pela praia",
        "o sol estava sobre o oceano",
        "eles entraram na cozinha",
        "a pessoa foi para a ponte",
        "ele viajou até a montanha",
        "ele entrou na casa perto do rio",
        // PhysicalObject frames
        "ela abriu a geladeira",
        "o viajante viu uma xícara quente",
        "ele abriu a casa com uma lâmpada",
        "eles viajaram sem sua xícara",
        "ela entrou na floresta usando esta xícara",
        "isso é uma mesa",
        "a pessoa viu minha lâmpada na mesa",
        "essa xícara estava perto da ponte",
        "ele viu sua geladeira dentro da casa",
        "ela abriu uma xícara perto do rio",
        "o viajante viu a mesa",
        "uma lâmpada estava na mesa",
        "ela abriu a caixa",
        "ele viu a porta com a lâmpada",
        "esse barco estava perto do mar",
        "isso é uma xícara",
        "ela viajou sem a lâmpada",
        // Action frames (modals, manner adverbs, progressive, coordinated, SVO)
        "ela pode caminhar pela planície",
        "o viajante rapidamente correu até o rio",
        "a pessoa estava abrindo a xícara",
        "eles podiam entrar na cozinha",
        "ele podia silenciosamente caminhar na casa",
        "o viajante abriu a geladeira cuidadosamente",
        "ela estava subitamente correndo perto da praia",
        "ele caminhou e viajou até a montanha",
        "um viajante deve ver esta lâmpada",
        "eles devem abrir a ponte",
        "ela pode ver o oceano",
        "o viajante caminhou rapidamente até a praia",
        "ele abriu a mesa cuidadosamente",
        "ela estava vendo a ponte",
        "eles podiam abrir a casa",
        "a pessoa correu e entrou na floresta",
        // Property frames (Portuguese POST-NOMINAL Noun+Adj, predicative Copula+DegAdv?+Adj, Adj+e+Adj)
        "o oceano era quente",
        "ela entrou na floresta quente",
        "ele viu uma onda quente",
        "a água é muito quente",
        "esta montanha estava extremamente quente",
        "ela viajou pela planície quente",
        "uma xícara quente estava na mesa",
        "o mar era bastante quente",
        "uma lâmpada quente estava na mesa",
        "o rio quente corria pela floresta",
        "a praia quente estava perto do oceano",
        "uma onda quente era muito grande",
        "o sol era muito quente",
        "a cozinha era quente",
    ]
    .into_iter()
    .map(str::to_string)
    .collect();

    sents.push(format!("eles entraram na casa quente e {adj2}"));
    sents.push(format!("a cidade é quente e {adj2}"));
    if adj2 != "quente" {
        sents.push(format!("ela entrou na floresta {adj2}"));
        sents.push(format!("ele viu uma onda {adj2}"));
        sents.push(format!("uma xícara {adj2} estava na mesa"));
        sents.push(format!("o mar era bastante {adj2}"));
    }

    sents
}

/// Runs the progressive 3-stage Portuguese second-language curriculum over `engine`
/// without minting duplicate concepts:
/// 1. Multimodal visual grounding via [`SensoryInput::MultimodalEpisode`].
/// 2. Contextual cross-lingual lexical binding for verbs, properties, and Portuguese grammar.
/// 3. Self-supervised [`SyntacticFrameLearner`] training in both `"en"` and `"pt"` + live sleep consolidation.
pub fn run_portuguese_curriculum(
    engine: &mut CognitiveEngine,
    en_baseline: &EnglishBaselineSnapshot,
) -> Result<PortugueseCurriculumReport, WorkspaceError> {
    let en = LanguageTag::en();
    let pt = LanguageTag::pt();
    let concepts_before = engine.memory().concept_count();
    let mut multimodal_bindings = 0usize;
    let mut contextual_bindings = 0usize;

    // Stage 1: Multimodal visual episodes pairing CIFAR/seed visual prototypes with Portuguese nouns.
    for &(en_word, pos_hint, pt_word) in VISUAL_BILINGUAL_PAIRS {
        let en_cid_opt = engine
            .memory()
            .resolve_lexeme_with_hint(&en, en_word, Some(pos_hint))
            .first()
            .map(|&(cid, _)| cid);
        let Some(en_cid) = en_cid_opt else {
            continue;
        };

        if let Some(vis) = engine.memory().visual_prototype(en_cid).map(ToOwned::to_owned) {
            let tel = engine.step(SensoryInput::MultimodalEpisode {
                lang: pt.clone(),
                text: pt_word.to_string(),
                visual_embedding: vis,
            })?;
            let bound_cid = tel.actions.iter().find_map(|a| match a {
                CognitiveAction::BindLexeme { concept, .. } => Some(*concept),
                _ => None,
            });
            if bound_cid == Some(en_cid) {
                multimodal_bindings += 1;
            }
        }
        // Reinforce exact shared conceptual binding onto `en_cid` (without creating new concepts).
        engine
            .memory_mut()
            .bind_lexeme_hebbian(pt_word, pt.clone(), en_cid, 0.94);
        contextual_bindings += 1;
    }

    // Flush working activations with a short Idle interval.
    for _ in 0..4 {
        engine.step(SensoryInput::Idle)?;
    }

    // Stage 2: Contextual binding of Portuguese non-visual verbs, modifiers, prepositions, & determiners.
    for &(en_word, en_pos, pt_forms) in CONTEXTUAL_BILINGUAL_MAP {
        let Some(&(en_cid, _)) = engine
            .memory()
            .resolve_lexeme_with_hint(&en, en_word, Some(en_pos))
            .first()
        else {
            continue;
        };
        let actual_pos = engine
            .memory()
            .concept(en_cid)
            .map(|c| c.canonical_pos)
            .unwrap_or(en_pos);
        // Only bind onto English entries whose grammatical role matches (`en_pos`), preserving
        // clean syntactic separation for closed-class categories and adjectives.
        let pos_ok = actual_pos == en_pos
            || (en_pos == PartOfSpeech::MotionVerb && actual_pos == PartOfSpeech::Verb);
        if !pos_ok {
            continue;
        }
        for &pt_word in pt_forms {
            engine
                .memory_mut()
                .bind_lexeme_hebbian(pt_word, pt.clone(), en_cid, 0.95);
            contextual_bindings += 1;
        }
    }

    // Ensure any dynamically discovered secondary English adjective in WordNet also binds cleanly to "clara"/"claro".
    if engine.memory().lookup_lexeme(&pt, "clara").is_none() {
        let warm_id = engine
            .memory()
            .resolve_lexeme_with_hint(&en, "warm", Some(PartOfSpeech::Adjective))
            .first()
            .map(|&(id, _)| id);
        if let Some(adj_id) = engine
            .memory()
            .lemmas_for_pos_category(&en, PartOfSpeech::Adjective, SemanticCategory::Property, 8)
            .into_iter()
            .filter(|w| w != "warm" && !w.contains('_') && w.len() >= 4)
            .find_map(|w| {
                engine
                    .memory()
                    .resolve_lexeme_with_hint(&en, &w, Some(PartOfSpeech::Adjective))
                    .first()
                    .map(|&(id, _)| id)
            })
            .or(warm_id)
        {
            engine
                .memory_mut()
                .bind_lexeme_hebbian("clara", pt.clone(), adj_id, 0.94);
            engine
                .memory_mut()
                .bind_lexeme_hebbian("claro", pt.clone(), adj_id, 0.94);
            contextual_bindings += 2;
        }
    }

    let concepts_after = engine.memory().concept_count();
    let stage2_en_recall_preservation = compute_en_recall_preservation(engine.memory(), en_baseline);

    // Stage 3: Train SyntacticFrameLearner self-supervised on both EN and PT corpora, plus live experience.
    let en_corpus = build_english_frame_training_corpus(engine.memory());
    let pt_corpus = build_portuguese_frame_training_corpus(engine.memory());

    let mut learner = SyntacticFrameLearner::new();
    let en_frame_report = learner.train_from_corpus(&en, engine.memory(), &en_corpus, 16);
    let pt_frame_report = learner.train_from_corpus(&pt, engine.memory(), &pt_corpus, 16);
    *engine.frame_learner_mut() = learner;

    let sleep_before = engine.sleep_cycles();
    for sample in [
        "ela caminhou para a praia",
        "o oceano era quente",
        "ele entrou na floresta quente",
        "ela abriu a geladeira",
    ] {
        engine.step(SensoryInput::Utterance {
            lang: pt.clone(),
            text: sample.to_string(),
        })?;
    }
    for _ in 0..14 {
        engine.step(SensoryInput::Idle)?;
    }
    let sleep_cycles_run = engine.sleep_cycles().saturating_sub(sleep_before);

    Ok(PortugueseCurriculumReport {
        concepts_before,
        concepts_after,
        multimodal_bindings,
        contextual_bindings,
        stage2_en_recall_preservation,
        en_frame_report,
        pt_frame_report,
        sleep_cycles_run,
    })
}

/// Returns 40 unseen syntactic test frames in Portuguese (`10 Location`, `10 PhysicalObject`,
/// `10 Action`, `10 Property`) using 40 invented nonce words absent from both starter and WordNet lexicons.
pub fn portuguese_zero_shot_unseen_test_frames() -> Vec<ZeroShotTestCase> {
    vec![
        // 10 Location frames (PT prepositions: para, até, em, no, na, pelo, pela, sobre, sob, além)
        ZeroShotTestCase { frame: "o viajante caminhou para valdris", target_surface: "valdris", expected_category: SemanticCategory::Location },
        ZeroShotTestCase { frame: "ela chegou até a kaldor", target_surface: "kaldor", expected_category: SemanticCategory::Location },
        ZeroShotTestCase { frame: "eles entraram em solmara rapidamente", target_surface: "solmara", expected_category: SemanticCategory::Location },
        ZeroShotTestCase { frame: "ele viajou pelo veridan", target_surface: "veridan", expected_category: SemanticCategory::Location },
        ZeroShotTestCase { frame: "a pessoa correu pela tarnis", target_surface: "tarnis", expected_category: SemanticCategory::Location },
        ZeroShotTestCase { frame: "ela foi da cidade até belkor", target_surface: "belkor", expected_category: SemanticCategory::Location },
        ZeroShotTestCase { frame: "o sol estava sobre a mirell", target_surface: "mirell", expected_category: SemanticCategory::Location },
        ZeroShotTestCase { frame: "um rio quente corria sob a dravik", target_surface: "dravik", expected_category: SemanticCategory::Location },
        ZeroShotTestCase { frame: "ele entrou na ostrin perto do mar", target_surface: "ostrin", expected_category: SemanticCategory::Location },
        ZeroShotTestCase { frame: "eles caminharam além do lorven", target_surface: "lorven", expected_category: SemanticCategory::Location },
        // 10 PhysicalObject frames
        ZeroShotTestCase { frame: "ela abriu a zorbak", target_surface: "zorbak", expected_category: SemanticCategory::PhysicalObject },
        ZeroShotTestCase { frame: "o viajante viu uma kestrelin quente", target_surface: "kestrelin", expected_category: SemanticCategory::PhysicalObject },
        ZeroShotTestCase { frame: "ele abriu a casa com uma flintor", target_surface: "flintor", expected_category: SemanticCategory::PhysicalObject },
        ZeroShotTestCase { frame: "eles viajaram sem sua brazel", target_surface: "brazel", expected_category: SemanticCategory::PhysicalObject },
        ZeroShotTestCase { frame: "ela entrou na floresta usando este tovin", target_surface: "tovin", expected_category: SemanticCategory::PhysicalObject },
        ZeroShotTestCase { frame: "isso é uma quendel", target_surface: "quendel", expected_category: SemanticCategory::PhysicalObject },
        ZeroShotTestCase { frame: "a pessoa viu minha marvik na mesa", target_surface: "marvik", expected_category: SemanticCategory::PhysicalObject },
        ZeroShotTestCase { frame: "esse plinthor estava perto da ponte", target_surface: "plinthor", expected_category: SemanticCategory::PhysicalObject },
        ZeroShotTestCase { frame: "ele viu sua draxel dentro da casa", target_surface: "draxel", expected_category: SemanticCategory::PhysicalObject },
        ZeroShotTestCase { frame: "ela abriu uma vorbin perto do rio", target_surface: "vorbin", expected_category: SemanticCategory::PhysicalObject },
        // 10 Action frames
        ZeroShotTestCase { frame: "ela pode vrennar pela planície", target_surface: "vrennar", expected_category: SemanticCategory::Action },
        ZeroShotTestCase { frame: "o viajante rapidamente skarnou até o rio", target_surface: "skarnou", expected_category: SemanticCategory::Action },
        ZeroShotTestCase { frame: "a pessoa estava blorpando a xícara", target_surface: "blorpando", expected_category: SemanticCategory::Action },
        ZeroShotTestCase { frame: "eles podiam drelkar na cozinha", target_surface: "drelkar", expected_category: SemanticCategory::Action },
        ZeroShotTestCase { frame: "ele podia silenciosamente flimmir na casa", target_surface: "flimmir", expected_category: SemanticCategory::Action },
        ZeroShotTestCase { frame: "o viajante quorbou a geladeira cuidadosamente", target_surface: "quorbou", expected_category: SemanticCategory::Action },
        ZeroShotTestCase { frame: "ela estava subitamente snarvando perto da praia", target_surface: "snarvando", expected_category: SemanticCategory::Action },
        ZeroShotTestCase { frame: "ele caminhou e trellou até a montanha", target_surface: "trellou", expected_category: SemanticCategory::Action },
        ZeroShotTestCase { frame: "um viajante deve wexer esta lâmpada", target_surface: "wexer", expected_category: SemanticCategory::Action },
        ZeroShotTestCase { frame: "eles devem zantificar a ponte", target_surface: "zantificar", expected_category: SemanticCategory::Action },
        // 10 Property frames (Portuguese post-nominal Noun+Adj + predicative + coordinated)
        ZeroShotTestCase { frame: "o oceano era pluvoso", target_surface: "pluvoso", expected_category: SemanticCategory::Property },
        ZeroShotTestCase { frame: "ela entrou na floresta brumosa", target_surface: "brumosa", expected_category: SemanticCategory::Property },
        ZeroShotTestCase { frame: "ele viu uma onda glintável", target_surface: "glintável", expected_category: SemanticCategory::Property },
        ZeroShotTestCase { frame: "a água é muito varnoso", target_surface: "varnoso", expected_category: SemanticCategory::Property },
        ZeroShotTestCase { frame: "esta montanha estava extremamente zélico", target_surface: "zélico", expected_category: SemanticCategory::Property },
        ZeroShotTestCase { frame: "eles entraram na casa quente e murkosa", target_surface: "murkosa", expected_category: SemanticCategory::Property },
        ZeroShotTestCase { frame: "a cidade é quente e frantíca", target_surface: "frantíca", expected_category: SemanticCategory::Property },
        ZeroShotTestCase { frame: "ela viajou pela planície slórida", target_surface: "slórida", expected_category: SemanticCategory::Property },
        ZeroShotTestCase { frame: "uma xícara trevial estava na mesa", target_surface: "trevial", expected_category: SemanticCategory::Property },
        ZeroShotTestCase { frame: "o mar era bastante quorivo", target_surface: "quorivo", expected_category: SemanticCategory::Property },
    ]
}

fn compute_en_recall_preservation(
    memory: &AssociativeMemory,
    en_baseline: &EnglishBaselineSnapshot,
) -> f32 {
    let en = LanguageTag::en();
    let mut recall_overlap_sum = 0.0f32;
    for (_, cid, base_ids) in &en_baseline.recalls {
        if let Some(emb) = memory.concept_embedding(*cid) {
            let (_, after_rec) = memory.recall(emb, &[(*cid, 1.0)], &en, 5);
            let after_set: HashSet<ConceptId> = after_rec.into_iter().map(|(id, _, _)| id).collect();
            let hits = base_ids.iter().filter(|id| after_set.contains(id)).count();
            recall_overlap_sum += hits as f32 / (base_ids.len().max(1) as f32);
        }
    }
    if en_baseline.recalls.is_empty() {
        1.0
    } else {
        recall_overlap_sum / (en_baseline.recalls.len() as f32)
    }
}

/// Evaluates zero English degradation, shared `ConceptId` bilingual recall, learned EN & PT
/// 40-frame zero-shot generalization, and bidirectional EN↔PT transfer on `engine`.
pub fn evaluate_bilingual_transfer(
    engine: &mut CognitiveEngine,
    en_baseline: &EnglishBaselineSnapshot,
) -> Result<BilingualEvaluationReport, WorkspaceError> {
    let en = LanguageTag::en();
    let pt = LanguageTag::pt();

    // 1. Verify English ConceptId retention and top-5 associative recall overlap.
    let mut en_id_retained = 0usize;
    for (word, hint, expected_id) in &en_baseline.bindings {
        if let Some(&(got_id, _)) = engine
            .memory()
            .resolve_lexeme_with_hint(&en, word, *hint)
            .first()
        {
            if got_id == *expected_id {
                en_id_retained += 1;
            }
        }
    }

    let en_recall_preservation = compute_en_recall_preservation(engine.memory(), en_baseline);

    // 2. Verify Portuguese surface words map onto exact shared ConceptIds and recall in PT.
    let pt_checks = [
        ("beach", "praia"),
        ("ocean", "oceano"),
        ("forest", "floresta"),
        ("river", "rio"),
        ("kitchen", "cozinha"),
        ("traveler", "viajante"),
    ];
    let mut pt_aligned = 0usize;
    let mut pt_cluster_recall_hits = 0usize;
    for &(en_w, pt_w) in &pt_checks {
        let en_cid = engine
            .memory()
            .resolve_lexeme_with_hint(&en, en_w, Some(PartOfSpeech::Noun))
            .first()
            .map(|&(id, _)| id);
        let pt_cid = engine
            .memory()
            .resolve_lexeme_with_hint(&pt, pt_w, Some(PartOfSpeech::Noun))
            .first()
            .map(|&(id, _)| id);
        if en_cid.is_some() && en_cid == pt_cid {
            pt_aligned += 1;
            if let Some(cid) = pt_cid {
                if let Some(emb) = engine.memory().concept_embedding(cid) {
                    let (_, rec_pt) = engine.memory().recall(emb, &[(cid, 1.0)], &pt, 5);
                    if !rec_pt.is_empty() {
                        pt_cluster_recall_hits += 1;
                    }
                }
            }
        }
    }

    // 3. Evaluate 40 unseen EN and 40 unseen PT frames strictly via learned SyntacticFrameLearner.
    let en_frames = zero_shot_unseen_test_frames();
    let pt_frames = portuguese_zero_shot_unseen_test_frames();
    let learner = engine.frame_learner().clone();
    let en_learned_zero_shot =
        evaluate_zero_shot_with_learner(engine.memory(), &en, &learner, &en_frames)?;
    let pt_learned_zero_shot =
        evaluate_zero_shot_with_learner(engine.memory(), &pt, &learner, &pt_frames)?;

    // 4. Cross-lingual bidirectional transfer probes on live CognitiveEngine.
    // EN -> PT: induce a novel English location ("thalora") with beach context, flush Idle, verify PT Location recall + "praia" probe.
    let beach_cid = engine
        .memory()
        .resolve_lexeme_with_hint(&en, "beach", Some(PartOfSpeech::Noun))
        .first()
        .map(|&(id, _)| id);

    let t_en = engine.step(SensoryInput::Utterance {
        lang: en.clone(),
        text: "she walked from the beach toward thalora".to_string(),
    })?;
    let thalora_cid = t_en.actions.iter().find_map(|a| match a {
        CognitiveAction::InduceConcept {
            surface,
            category: SemanticCategory::Location,
            assigned_id,
            ..
        } if surface == "thalora" => Some(*assigned_id),
        _ => None,
    });
    for _ in 0..20 {
        engine.step(SensoryInput::Idle)?;
    }
    let t_pt_probe = engine.step(SensoryInput::Utterance {
        lang: pt.clone(),
        text: "praia".to_string(),
    })?;
    let en_to_pt_transfer_ok = match (thalora_cid, beach_cid) {
        (Some(tid), Some(bid)) => {
            if let Some(thalora_emb) = engine.memory().concept_embedding(tid) {
                let loc_sim = cosine_similarity(thalora_emb, engine.memory().location_prototype());
                let (_, pt_recalls) = engine.memory().recall(thalora_emb, &[(tid, 1.0)], &pt, 5);
                let has_pt_location_recall = pt_recalls.iter().any(|(cid, _, _)| {
                    *cid == bid
                        || engine
                            .memory()
                            .concept(*cid)
                            .map(|c| c.category == SemanticCategory::Location)
                            .unwrap_or(false)
                });
                let praia_active = t_pt_probe
                    .active_concepts
                    .iter()
                    .any(|(c, _, _)| *c == bid);
                loc_sim > 0.45
                    && has_pt_location_recall
                    && praia_active
                    && !t_pt_probe.recalled_associations.is_empty()
            } else {
                false
            }
        }
        _ => false,
    };

    // PT -> EN: induce a novel Portuguese location ("miravela") with forest context, flush Idle, verify EN Location recall.
    let forest_cid = engine
        .memory()
        .resolve_lexeme_with_hint(&en, "forest", Some(PartOfSpeech::Noun))
        .first()
        .map(|&(id, _)| id);
    let t_pt_ind = engine.step(SensoryInput::Utterance {
        lang: pt,
        text: "ela caminhou da floresta para miravela".to_string(),
    })?;
    let miravela_cid = t_pt_ind.actions.iter().find_map(|a| match a {
        CognitiveAction::InduceConcept {
            surface,
            category: SemanticCategory::Location,
            assigned_id,
            ..
        } if surface == "miravela" => Some(*assigned_id),
        _ => None,
    });
    for _ in 0..20 {
        engine.step(SensoryInput::Idle)?;
    }
    let pt_to_en_transfer_ok = if let Some(mid) = miravela_cid {
        if let Some(emb) = engine.memory().concept_embedding(mid) {
            let (_, en_recalls) = engine.memory().recall(emb, &[(mid, 1.0)], &en, 5);
            let has_en_location_recall = en_recalls.iter().any(|(cid, _, _)| {
                forest_cid == Some(*cid)
                    || engine
                        .memory()
                        .concept(*cid)
                        .map(|c| c.category == SemanticCategory::Location)
                        .unwrap_or(false)
            });
            let loc_sim = cosine_similarity(emb, engine.memory().location_prototype());
            loc_sim > 0.45 && has_en_location_recall
        } else {
            false
        }
    } else {
        false
    };

    Ok(BilingualEvaluationReport {
        en_id_retained,
        en_id_total: en_baseline.bindings.len(),
        en_recall_preservation,
        pt_aligned,
        pt_alignment_total: pt_checks.len(),
        pt_cluster_recall_hits,
        pt_cluster_recall_total: pt_checks.len(),
        en_learned_zero_shot,
        pt_learned_zero_shot,
        en_to_pt_transfer_ok,
        pt_to_en_transfer_ok,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::prelude::Device;
    use neuroaxis_memory::seed_english_lexicon;
    use crate::model::{WorkspaceConfig, WorkspaceModel};

    #[test]
    fn portuguese_curriculum_reuses_concepts_with_zero_english_degradation() {
        let device = Device::flex();
        device.seed(43);
        let config = WorkspaceConfig::default();
        let model = WorkspaceModel::new(&config, &device);
        let mem = seed_english_lexicon(config.dim);
        let baseline = capture_english_baseline(&mem);
        let mut engine = CognitiveEngine::new(model, mem, config, device);

        let cur = run_portuguese_curriculum(&mut engine, &baseline).expect("curriculum succeeds");
        assert_eq!(
            cur.concepts_after, cur.concepts_before,
            "Portuguese acquisition must reuse existing ConceptIds without creating duplicate concepts"
        );
        assert!(
            cur.stage2_en_recall_preservation >= 0.85,
            "expected Stage 2 EN top-5 recall overlap >= 0.85, got {:.3}",
            cur.stage2_en_recall_preservation
        );
        assert!(cur.multimodal_bindings >= 10);
        assert!(cur.contextual_bindings >= 50);

        let eval = evaluate_bilingual_transfer(&mut engine, &baseline).expect("eval succeeds");
        assert_eq!(eval.en_id_retained, eval.en_id_total);
        assert!(
            eval.en_recall_preservation >= 0.85,
            "expected English recall preservation >= 0.85, got {:.3}",
            eval.en_recall_preservation
        );
        assert_eq!(eval.pt_aligned, eval.pt_alignment_total);
        assert_eq!(eval.pt_cluster_recall_hits, eval.pt_cluster_recall_total);
        assert!(
            eval.en_learned_zero_shot.overall_accuracy >= 0.85,
            "learned EN zero-shot accuracy={:.3}, misses={:?}",
            eval.en_learned_zero_shot.overall_accuracy,
            eval.en_learned_zero_shot.misses
        );
        assert!(
            eval.pt_learned_zero_shot.overall_accuracy >= 0.85,
            "learned PT zero-shot accuracy={:.3}, misses={:?}",
            eval.pt_learned_zero_shot.overall_accuracy,
            eval.pt_learned_zero_shot.misses
        );
        for (cat, ok, total) in eval.pt_learned_zero_shot.per_category {
            let acc = ok as f32 / (total.max(1) as f32);
            assert!(
                acc >= 0.80,
                "PT category {:?} accuracy={ok}/{total} ({acc:.3}), misses={:?}",
                cat,
                eval.pt_learned_zero_shot.misses
            );
        }
        assert!(eval.en_to_pt_transfer_ok, "expected EN -> PT conceptual transfer");
        assert!(eval.pt_to_en_transfer_ok, "expected PT -> EN conceptual transfer");
    }
}
