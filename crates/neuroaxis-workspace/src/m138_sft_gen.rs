//! `M138-3`: Template-Free Conversational `SpeakIntent` Candidate Generator & Strict Filter.
//!
//! Generates diverse, balanced EN/PT/ES/DE `(<ctx>, <ir>)` records matching live `CognitiveEngine`
//! [`SpeakIntent`] v2 distributions for distillation via `Qwen/Qwen3-14B` (`Apache-2.0`,
//! `enable_thinking=False`). Zero hardcoded prose templates (`Invariant 6`).

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use neuroaxis_core::{
    AffectToneHint, ConceptId, DiscourseLink, LanguageTag, SpeakAct, SpeakContext, SpeakIntent,
    SpeechRegister, ThoughtNode, stable_hash,
};
use serde::{Deserialize, Serialize};

use crate::dialogue_fluid_bench::dialogue_fluid_eval_dedup_texts;
use crate::inner_voice::{LeveltSelfMonitor, SurfaceLexicon};
use crate::model::WorkspaceError;
use crate::thought_realizer::verify_speak_intent_faithfulness;
use crate::thought_realizer_bench::{
    build_m126_cf_parity_suite, build_m126_heldout_thought_ir_suite,
    build_m126_jabber_parity_suite,
};

const DIALOGUE_OPEN_SUITE_JSON: &str = include_str!("dialogue_open_suite.json");

#[inline]
fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline]
fn pick<'a, T>(slice: &'a [T], rng: &mut u64) -> &'a T {
    let idx = (next_u64(rng) as usize) % slice.len();
    &slice[idx]
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct M138CandidateSpeakRecord {
    pub id: String,
    pub lang: String,
    pub act: String,
    pub link: String,
    pub register: String,
    pub style_hint: String,
    pub is_counterfactual: bool,
    pub is_jabberwocky: bool,
    #[serde(default)]
    pub twin_group_id: Option<u64>,
    #[serde(default)]
    pub ctx_prefix: Option<String>,
    pub intent: SpeakIntent,
    pub ir_sexpr: String,
    pub system_prompt: String,
    pub user_prompt: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct M138DistilledSpeakRecord {
    pub id: String,
    pub lang: String,
    pub act: String,
    pub link: String,
    pub register: String,
    pub is_counterfactual: bool,
    pub is_jabberwocky: bool,
    #[serde(default)]
    pub twin_group_id: Option<u64>,
    #[serde(default)]
    pub ctx_prefix: Option<String>,
    pub intent: SpeakIntent,
    pub ir_sexpr: String,
    pub realized_text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct M138FilterReport {
    pub input_rows: usize,
    pub passed_single: usize,
    pub kept_train: usize,
    pub kept_val: usize,
    pub dropped_empty: usize,
    pub dropped_faithfulness: usize,
    pub dropped_gibberish: usize,
    pub dropped_degenerate: usize,
    pub dropped_eval_overlap: usize,
    pub dropped_twin_incomplete: usize,
    pub kept_cf: usize,
    pub kept_jabberwocky: usize,
    pub by_lang: HashMap<String, usize>,
    pub by_act: HashMap<String, usize>,
    pub train_path: String,
    pub val_path: String,
}

fn gen_nonce(lang: &str, rng: &mut u64) -> String {
    let onsets: &[&str] = match lang {
        "pt" | "es" => &[
            "br", "bl", "tr", "pr", "cr", "fl", "gr", "dr", "fr", "pl", "cl", "vr", "kr", "kw",
            "sp", "st", "str", "zw", "v", "m", "n", "l", "r", "t", "p", "k", "s", "b", "d", "f",
        ],
        "de" => &[
            "br", "gr", "kr", "fl", "pl", "pf", "tr", "dr", "gl", "fr", "kl", "kn", "kw", "sch",
            "skr", "sp", "st", "str", "th", "ch", "zw", "vr", "v", "m", "n", "l", "r", "t", "k",
        ],
        _ => &[
            "br", "bl", "cr", "dr", "fl", "gr", "pl", "pr", "tr", "fr", "kl", "kn", "kw", "pf",
            "sch", "skr", "sn", "sp", "st", "str", "sw", "th", "tw", "vr", "zw", "v", "m", "n",
        ],
    };
    let vowels: &[&str] = match lang {
        "pt" | "es" => &["a", "e", "i", "o", "u", "ei", "ou", "ia", "au", "oi", "ui", "eo"],
        "de" => &["a", "e", "i", "o", "u", "ei", "au", "eu", "oi", "ui", "io"],
        _ => &["a", "e", "i", "o", "u", "ai", "oo", "ea", "au", "oi", "ui", "eo"],
    };
    let codas: &[&str] = &["l", "r", "n", "t", "s", "p", "k", "z", "x", "f", "m", "ng", "nk", "nt", "st", "rk", "lk"];
    let o1 = *pick(onsets, rng);
    let v1 = *pick(vowels, rng);
    let c1 = *pick(codas, rng);
    let o2 = *pick(onsets, rng);
    let v2 = *pick(vowels, rng);
    let c2 = if next_u64(rng).is_multiple_of(2) { *pick(codas, rng) } else { "" };
    format!("{o1}{v1}{c1}{o2}{v2}{c2}")
}

fn nouns_for(lang: &str) -> &'static [&'static str] {
    match lang {
        "pt" => &[
            "rio", "nuvem", "ponte", "árvore", "janela", "martelo", "pedra", "metal", "vidro",
            "ferramenta", "navio", "montanha", "floresta", "motor", "semente", "estrela", "deserto",
            "barco", "fogo", "chuva", "lago", "jardim", "música", "tempo", "relógio", "livro",
            "porta", "mesa", "vento", "neve", "praia", "vulcão", "estrada", "moeda", "chave",
            "tecido", "madeira", "cobre", "prata", "ouro", "areia", "tijolo", "telhado", "canal",
            "lâmpada", "bateria", "sensor", "válvula", "pistão", "engrenagem", "folha", "raiz",
            "galho", "fruto", "pássaro", "peixe", "baleia", "lobo", "raposa", "urso", "cão", "gato",
            "cavalo", "águia", "abelha", "formiga", "coruja", "leão", "tartaruga", "cobra", "golfinho",
            "planeta", "cometa", "oceano", "ilha", "caverna", "cachoeira", "geada", "tempestade",
        ],
        "es" => &[
            "río", "nube", "puente", "árbol", "ventana", "martillo", "piedra", "metal", "vidrio",
            "herramienta", "barco", "montaña", "bosque", "motor", "semilla", "estrella", "desierto",
            "fuego", "lluvia", "lago", "jardín", "música", "tiempo", "reloj", "libro", "puerta",
            "mesa", "viento", "nieve", "playa", "volcán", "camino", "moneda", "llave", "tela",
            "madera", "cobre", "plata", "oro", "arena", "ladrillo", "techo", "canal", "lámpara",
            "batería", "sensor", "válvula", "pistón", "engranaje", "hoja", "raíz", "rama", "fruta",
            "pájaro", "pez", "ballena", "lobo", "zorro", "oso", "perro", "gato", "caballo", "águila",
            "abeja", "hormiga", "búho", "león", "tortuga", "serpiente", "delfín", "planeta", "cometa",
            "océano", "isla", "cueva", "cascada", "escarcha", "tormenta", "rueda", "cuerda",
        ],
        "de" => &[
            "Fluss", "Wolke", "Brücke", "Baum", "Fenster", "Hammer", "Stein", "Metall", "Glas",
            "Werkzeug", "Schiff", "Berg", "Wald", "Motor", "Samen", "Stern", "Wüste", "Feuer",
            "Regen", "See", "Garten", "Musik", "Zeit", "Uhr", "Buch", "Tür", "Tisch", "Wind",
            "Schnee", "Strand", "Vulkan", "Straße", "Münze", "Schlüssel", "Stoff", "Holz", "Kupfer",
            "Silber", "Gold", "Sand", "Ziegel", "Dach", "Kanal", "Lampe", "Batterie", "Sensor",
            "Ventil", "Kolben", "Zahnrad", "Blatt", "Wurzel", "Ast", "Frucht", "Vogel", "Fisch",
            "Wal", "Wolf", "Fuchs", "Bär", "Hund", "Katze", "Pferd", "Adler", "Biene", "Ameise",
            "Eule", "Löwe", "Schildkröte", "Schlange", "Delfin", "Planet", "Komet", "Ozean", "Insel",
            "Höhle", "Wasserfall", "Frost", "Sturm", "Rad", "Seil",
        ],
        _ => &[
            "river", "cloud", "bridge", "tree", "window", "hammer", "stone", "metal", "glass",
            "tool", "ship", "mountain", "forest", "engine", "seed", "star", "desert", "fire",
            "rain", "lake", "garden", "music", "time", "clock", "book", "door", "table", "wind",
            "snow", "beach", "volcano", "road", "coin", "key", "fabric", "wood", "copper", "silver",
            "gold", "sand", "brick", "roof", "canal", "lamp", "battery", "sensor", "valve", "piston",
            "gear", "leaf", "root", "branch", "fruit", "bird", "fish", "whale", "wolf", "fox", "bear",
            "dog", "cat", "horse", "eagle", "bee", "ant", "owl", "lion", "turtle", "snake", "dolphin",
            "planet", "comet", "ocean", "island", "cave", "waterfall", "frost", "storm", "wheel", "rope",
        ],
    }
}

fn proper_names() -> &'static [&'static str] {
    &[
        "Lukas", "Sofia", "Mateo", "Helena", "Clara", "Rafael", "Jonas", "Ines", "Bruno",
        "Marta", "Hannah", "Diego", "Nora", "Tomas", "Amelie", "Henrique", "Camila", "Felix",
        "Lisbon", "Vienna", "Curitiba", "Madrid", "Munich", "Porto", "Zurich", "Seville",
        "Patagonia", "Alps", "Danube", "Tagus", "Andes", "Baltic",
    ]
}

fn adjectives_for(lang: &str) -> &'static [&'static str] {
    match lang {
        "pt" => &["pesado", "leve", "quente", "frio", "rápido", "lento", "alto", "pequeno", "macio", "duro", "brilhante", "seco", "úmido", "verde", "azul", "escuro", "calmo", "firme"],
        "es" => &["pesado", "ligero", "caliente", "frío", "rápido", "lento", "alto", "pequeño", "suave", "duro", "brillante", "seco", "húmedo", "verde", "azul", "oscuro", "firme", "ligera"],
        "de" => &["schwer", "leicht", "warm", "kalt", "schnell", "langsam", "hoch", "klein", "weich", "hart", "hell", "trocken", "feucht", "grün", "blau", "dunkel", "fest", "glatt"],
        _ => &["heavy", "light", "warm", "cold", "fast", "slow", "tall", "small", "soft", "hard", "bright", "dry", "wet", "green", "blue", "dark", "solid", "smooth"],
    }
}

fn verbs_or_uses_for(lang: &str) -> &'static [&'static str] {
    match lang {
        "pt" => &["medir", "cortar", "aquecer", "resfriar", "iluminar", "carregar", "proteger", "conectar", "mover", "construir", "guardar", "filtrar"],
        "es" => &["medir", "cortar", "calentar", "enfriar", "iluminar", "cargar", "proteger", "conectar", "mover", "construir", "guardar", "filtrar"],
        "de" => &["messen", "schneiden", "wärmen", "kühlen", "leuchten", "tragen", "schützen", "verbinden", "bewegen", "bauen", "lagern", "filtern"],
        _ => &["measure", "cut", "warm", "cool", "light", "carry", "protect", "connect", "move", "build", "store", "filter"],
    }
}

fn build_prompts(intent: &SpeakIntent, style_hint: &str) -> (String, String) {
    let lang_name = match intent.target_lang.as_str() {
        "pt" => "Portuguese",
        "es" => "Spanish",
        "de" => "German",
        _ => "English",
    };
    let mut rules = vec![
        "You are the speech-realization module (Broca) of a cognitive system.".to_string(),
        format!("Turn the (speak ...) intent into EXACTLY ONE natural, idiomatic, fluent sentence in {lang_name}."),
        format!("Style: {style_hint}."),
        "Use proper articles, contractions, capitalization, and natural gender/case/plural inflection on ordinary nouns and verbs.".to_string(),
        "Connect smoothly to prev: in <ctx> when present (using pronouns or natural transitions).".to_string(),
        "Copy ONLY strings listed in :strict-verbatim EXACTLY character-for-character (keep their exact spelling and casing).".to_string(),
        "Obey :pol and every per-proposition :pol strictly even if the statement sounds surprising or counterfactual.".to_string(),
        "Never add extra proper nouns, numbers, or facts not present in the intent or <ctx>.".to_string(),
        "Match :tone and :gap honestly (if :gap is \"strained\" or \"fatigued\", NEVER say calm, fine, or relaxed).".to_string(),
        "Output ONLY the single sentence with no tags, quotes, markdown, or explanations.".to_string(),
    ];
    if intent.act == SpeakAct::VerifyPolarity {
        rules.push("Start clearly with Yes/No (or target-language equivalent: Sim/Não, Sí/No, Ja/Nein) matching :pol.".to_string());
    } else if matches!(
        intent.act,
        SpeakAct::CompareShared
            | SpeakAct::CompareDifference
            | SpeakAct::ExplainCause
            | SpeakAct::DescribePlan
            | SpeakAct::Answer
            | SpeakAct::Elaborate
    ) {
        rules.push("Do NOT start with Yes/No.".to_string());
    }
    if intent.act == SpeakAct::AcknowledgeCorrection && intent.link == DiscourseLink::Start {
        rules.push("Acknowledge the correction naturally, noting what is false and what is true.".to_string());
    }
    if intent.link == DiscourseLink::Restate {
        rules.push("State ONLY the asserted proposition(s) in this intent; do not repeat rejected claims from user:.".to_string());
    }
    let has_unfold_l0 = intent
        .nodes
        .iter()
        .any(|n| matches!(n, ThoughtNode::Unfold { level: 0, .. }));
    let has_unfold_deep = intent
        .nodes
        .iter()
        .any(|n| matches!(n, ThoughtNode::Unfold { level, .. } if *level >= 1));
    if has_unfold_l0 && !has_unfold_deep {
        rules.push("Keep it brief and direct (4–9 words) since the listener already knows this concept.".to_string());
    } else if has_unfold_deep {
        rules.push("Explain every unfolded child relation or step clearly in one complete sentence.".to_string());
    } else {
        rules.push("Mention every concept and relationship present in the intent naturally (do not drop any attribute or step).".to_string());
    }
    let system = rules.join(" ");
    let mut user = String::new();
    if let Some(ctx) = intent.context.to_ctx_prefix() {
        user.push_str(&format!("<ctx> {ctx} </ctx>\n"));
    }
    user.push_str(&format!("<ir> {} </ir>", intent.to_sexpr()));
    (system, user)
}

fn canonical_prop(pred: &str, subj: &str, obj: &str, pol: bool, conf: f32) -> ThoughtNode {
    ThoughtNode::Proposition {
        predicate: ConceptId(0),
        predicate_label: pred.to_string(),
        subject: Box::new(ThoughtNode::NamedConcept {
            id: ConceptId(0),
            surface: subj.to_string(),
        }),
        object: Box::new(ThoughtNode::NamedConcept {
            id: ConceptId(0),
            surface: obj.to_string(),
        }),
        polarity: pol,
        confidence: conf,
    }
}

fn make_tone(mood: &str, conf: f32) -> AffectToneHint {
    AffectToneHint {
        valence: match mood {
            "positive" | "warm" => 0.65,
            "curious" => 0.25,
            "strained" | "fatigued" => -0.55,
            _ => 0.05,
        },
        arousal: match mood {
            "strained" => 0.85,
            "positive" | "curious" => 0.55,
            "fatigued" => 0.15,
            _ => 0.30,
        },
        certainty: conf.clamp(0.0, 1.0),
        tone: mood.to_string(),
    }
}

fn pick_user_cue(lang: &str, act: SpeakAct, subj: &str, obj: &str, rng: &mut u64) -> Option<String> {
    if next_u64(rng).is_multiple_of(5) {
        return None;
    }
    let s = match (lang, act) {
        ("pt", SpeakAct::Greet) => "Oi!",
        ("es", SpeakAct::Greet) => "¡Hola!",
        ("de", SpeakAct::Greet) => "Hallo!",
        (_, SpeakAct::Greet) => "Hi there!",
        ("pt", SpeakAct::ShareAffect) => "Como você está hoje?",
        ("es", SpeakAct::ShareAffect) => "¿Cómo estás hoy?",
        ("de", SpeakAct::ShareAffect) => "Wie geht es dir?",
        (_, SpeakAct::ShareAffect) => "How are you doing?",
        ("pt", SpeakAct::Elaborate) => "Me conte mais sobre isso.",
        ("es", SpeakAct::Elaborate) => "Cuéntame más sobre eso.",
        ("de", SpeakAct::Elaborate) => "Erzähl mir mehr darüber.",
        (_, SpeakAct::Elaborate) => "Tell me more about it.",
        ("pt", SpeakAct::RecallEpisode) => "Sobre o que falamos?",
        ("es", SpeakAct::RecallEpisode) => "¿De qué hablamos?",
        ("de", SpeakAct::RecallEpisode) => "Worüber haben wir gesprochen?",
        (_, SpeakAct::RecallEpisode) => "What did we just talk about?",
        ("pt", SpeakAct::Empathize) => return Some(format!("Estou cansado por causa de {subj}.")),
        ("es", SpeakAct::Empathize) => return Some(format!("Estoy cansado por {subj}.")),
        ("de", SpeakAct::Empathize) => return Some(format!("Ich bin müde wegen {subj}.")),
        (_, SpeakAct::Empathize) => return Some(format!("I feel {subj} after dealing with {obj}.")),
        ("pt", SpeakAct::VerifyPolarity) => return Some(format!("{subj} é {obj}?")),
        ("es", SpeakAct::VerifyPolarity) => return Some(format!("¿{subj} es {obj}?")),
        ("de", SpeakAct::VerifyPolarity) => return Some(format!("Ist {subj} {obj}?")),
        (_, SpeakAct::VerifyPolarity) => return Some(format!("Is {subj} {obj}?")),
        ("pt", SpeakAct::CompareShared | SpeakAct::CompareDifference) => {
            return Some(format!("Compare {subj} e {obj}."));
        }
        ("es", SpeakAct::CompareShared | SpeakAct::CompareDifference) => {
            return Some(format!("Compara {subj} y {obj}."));
        }
        ("de", SpeakAct::CompareShared | SpeakAct::CompareDifference) => {
            return Some(format!("Vergleiche {subj} und {obj}."));
        }
        (_, SpeakAct::CompareShared | SpeakAct::CompareDifference) => {
            return Some(format!("Compare {subj} and {obj}."));
        }
        ("pt", SpeakAct::Answer) => return Some(format!("O que é {subj}?")),
        ("es", SpeakAct::Answer) => return Some(format!("¿Qué es {subj}?")),
        ("de", SpeakAct::Answer) => return Some(format!("Was ist {subj}?")),
        (_, SpeakAct::Answer) => return Some(format!("What can you tell me about {subj}?")),
        _ => return Some(subj.to_string()),
    };
    Some(s.to_string())
}

fn eval_dedup_set() -> (HashSet<String>, HashSet<String>) {
    let mut exact = HashSet::new();
    let mut ngrams13 = HashSet::new();
    let mut add = |s: &str| {
        let low = s.trim().to_lowercase();
        if low.is_empty() {
            return;
        }
        exact.insert(low.clone());
        let toks: Vec<&str> = low.split_whitespace().collect();
        if toks.len() >= 13 {
            for w in toks.windows(13) {
                ngrams13.insert(w.join(" "));
            }
        }
    };
    for c in build_m126_heldout_thought_ir_suite(126) {
        add(&c.ir.to_sexpr());
    }
    for (_, _, _, ir) in build_m126_cf_parity_suite() {
        add(&ir.to_sexpr());
    }
    for (_, _, ir) in build_m126_jabber_parity_suite() {
        add(&ir.to_sexpr());
    }
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(DIALOGUE_OPEN_SUITE_JSON) {
        if let Some(arr) = val.get("cases").and_then(|v| v.as_array()) {
            for item in arr {
                for key in ["input", "prompt", "user_text", "expected"] {
                    if let Some(s) = item.get(key).and_then(|v| v.as_str()) {
                        add(s);
                    }
                }
            }
        }
    }
    for s in dialogue_fluid_eval_dedup_texts() {
        add(&s);
    }
    (exact, ngrams13)
}

fn overlaps_eval(text: &str, exact: &HashSet<String>, ngrams13: &HashSet<String>) -> bool {
    let low = text.trim().to_lowercase();
    if low.is_empty() {
        return false;
    }
    if exact.contains(&low) {
        return true;
    }
    let toks: Vec<&str> = low.split_whitespace().collect();
    if toks.len() >= 13 {
        for w in toks.windows(13) {
            if ngrams13.contains(&w.join(" ")) {
                return true;
            }
        }
    }
    false
}

/// Generates `target_count` diverse EN/PT/ES/DE conversational `SpeakIntent` candidates (`M138-3`).
/// Zero hardcoded prose templates: only structured `(ctx, ir)` + distillation prompts.
pub fn generate_m138_conversational_candidates(
    _data_root: &Path,
    target_count: usize,
    seed: u64,
) -> Result<Vec<M138CandidateSpeakRecord>, WorkspaceError> {
    let (eval_exact, eval_13) = eval_dedup_set();
    let mut rng = seed ^ 0x0138_0000_0000_0000u64.wrapping_add(0xD157_1113);
    let langs = ["en", "pt", "es", "de"];
    let styles = ["warm conversational", "natural everyday", "concise direct"];
    let registers = [
        SpeechRegister::Conversational,
        SpeechRegister::Conversational,
        SpeechRegister::Conversational,
        SpeechRegister::Concise,
        SpeechRegister::Technical,
    ];
    let moods = ["calm", "positive", "warm", "curious", "strained", "fatigued"];
    let rels = ["is-a", "has", "part-of", "located-in", "used-for", "causes", "related-to"];
    let acts = [
        SpeakAct::Greet,
        SpeakAct::ShareAffect,
        SpeakAct::Answer,
        SpeakAct::Answer,
        SpeakAct::Answer,
        SpeakAct::Elaborate,
        SpeakAct::Elaborate,
        SpeakAct::VerifyPolarity,
        SpeakAct::VerifyPolarity,
        SpeakAct::VerifyPolarity,
        SpeakAct::CompareShared,
        SpeakAct::CompareDifference,
        SpeakAct::ExplainCause,
        SpeakAct::StateConditional,
        SpeakAct::AcknowledgeTeach,
        SpeakAct::AcknowledgeCorrection,
        SpeakAct::AcknowledgeStatement,
        SpeakAct::Empathize,
        SpeakAct::RecallEpisode,
        SpeakAct::DescribePlan,
        SpeakAct::AskClarification,
        SpeakAct::Abstain,
    ];
    let links = [
        DiscourseLink::Start,
        DiscourseLink::Continue,
        DiscourseLink::Elaborate,
        DiscourseLink::Contrast,
        DiscourseLink::Cause,
        DiscourseLink::Restate,
        DiscourseLink::Conclude,
    ];

    let mut out = Vec::with_capacity(target_count);
    let mut twin_id: u64 = 1;
    let mut idx: usize = 0;

    let push_rec = |out: &mut Vec<M138CandidateSpeakRecord>,
                    id: String,
                    intent: SpeakIntent,
                    style_hint: &str,
                    is_cf: bool,
                    is_jab: bool,
                    tg: Option<u64>| {
        let ir_sexpr = intent.to_sexpr();
        if overlaps_eval(&ir_sexpr, &eval_exact, &eval_13) {
            return false;
        }
        let ctx_prefix = intent.context.to_ctx_prefix();
        let (system_prompt, user_prompt) = build_prompts(&intent, style_hint);
        out.push(M138CandidateSpeakRecord {
            id,
            lang: intent.target_lang.as_str().to_string(),
            act: intent.act.as_sexpr_tag().to_string(),
            link: intent.link.as_sexpr_tag().to_string(),
            register: intent.register.as_sexpr_tag().to_string(),
            style_hint: style_hint.to_string(),
            is_counterfactual: is_cf,
            is_jabberwocky: is_jab,
            twin_group_id: tg,
            ctx_prefix,
            intent,
            ir_sexpr,
            system_prompt,
            user_prompt,
        });
        true
    };

    while out.len() < target_count {
        let lang = langs[idx % langs.len()];
        let act = *pick(&acts, &mut rng);
        let reg = *pick(&registers, &mut rng);
        let style = *pick(&styles, &mut rng);
        let mood = *pick(&moods, &mut rng);
        let is_jab = (next_u64(&mut rng) % 100) < 28;
        let nouns = nouns_for(lang);
        let adjs = adjectives_for(lang);
        let uses = verbs_or_uses_for(lang);
        let conf_band = match next_u64(&mut rng) % 6 {
            0 => 0.12 + ((next_u64(&mut rng) % 20) as f32) * 0.01, // low hedge 0.12..0.31
            1 => 0.40 + ((next_u64(&mut rng) % 25) as f32) * 0.01, // mid 0.40..0.64
            _ => 0.78 + ((next_u64(&mut rng) % 21) as f32) * 0.01, // high 0.78..0.98
        };

        let pick_entity = |r: &mut u64, allow_jab: bool| -> (String, bool) {
            if allow_jab {
                (gen_nonce(lang, r), true)
            } else if next_u64(r).is_multiple_of(10) {
                ((*pick(proper_names(), r)).to_string(), true)
            } else {
                ((*pick(nouns, r)).to_string(), false)
            }
        };

        let (a, a_strict) = pick_entity(&mut rng, is_jab);
        let b_jab = is_jab && next_u64(&mut rng).is_multiple_of(2);
        let (mut b, mut b_strict) = pick_entity(&mut rng, b_jab);
        if b.eq_ignore_ascii_case(&a) {
            let (b2, s2) = pick_entity(&mut rng, false);
            b = b2;
            b_strict = s2;
        }
        let adj = (*pick(adjs, &mut rng)).to_string();
        let use_v = (*pick(uses, &mut rng)).to_string();
        let rel = *pick(&rels, &mut rng);
        let mut strict = Vec::new();
        if a_strict {
            strict.push(a.clone());
        }
        if b_strict && !strict.iter().any(|x| x.eq_ignore_ascii_case(&b)) {
            strict.push(b.clone());
        }

        let prev_spoken = if matches!(act, SpeakAct::Elaborate | SpeakAct::CompareDifference)
            || (next_u64(&mut rng).is_multiple_of(3) && act != SpeakAct::Greet)
        {
            vec![match lang {
                "pt" => format!("{a} é um conceito relevante."),
                "es" => format!("{a} es un concepto relevante."),
                "de" => format!("{a} ist ein wichtiger Begriff."),
                _ => format!("{a} is something we were just discussing."),
            }]
        } else {
            Vec::new()
        };
        let user_cue = pick_user_cue(lang, act, &a, &b, &mut rng);
        let link = if !prev_spoken.is_empty() {
            match act {
                SpeakAct::Elaborate => DiscourseLink::Elaborate,
                SpeakAct::CompareDifference => DiscourseLink::Contrast,
                SpeakAct::ExplainCause => DiscourseLink::Cause,
                SpeakAct::ShareAffect => DiscourseLink::Continue,
                _ => *pick(&links, &mut rng),
            }
        } else {
            DiscourseLink::Start
        };

        // 50/50 Counterfactual Twin Generation for propositional acts.
        if matches!(
            act,
            SpeakAct::VerifyPolarity | SpeakAct::Answer | SpeakAct::AcknowledgeTeach
        ) && out.len() + 2 <= target_count
            && (next_u64(&mut rng) % 100) < 42
        {
            let tg = twin_id;
            twin_id += 1;
            let obj = if rel == "used-for" { use_v.clone() } else if rel == "has" { adj.clone() } else { b.clone() };
            let mut twin_strict = strict.clone();
            if rel != "used-for" && rel != "has" && b_strict && !twin_strict.iter().any(|x| x.eq_ignore_ascii_case(&obj)) {
                twin_strict.push(obj.clone());
            }
            let pos_intent = SpeakIntent {
                act,
                link,
                target_lang: LanguageTag::new(lang),
                register: reg,
                nodes: vec![canonical_prop(rel, &a, &obj, true, conf_band)],
                strict_verbatim: twin_strict.clone(),
                affect_tone_hint: make_tone(mood, conf_band),
                expected_polarity: Some(true),
                epoch: idx as u64,
                context: SpeakContext {
                    user_cue: user_cue.clone(),
                    prev_spoken: prev_spoken.clone(),
                },
                ..SpeakIntent::default()
            };
            let neg_pol = act == SpeakAct::VerifyPolarity || next_u64(&mut rng).is_multiple_of(2);
            let neg_intent = if neg_pol {
                SpeakIntent {
                    act,
                    link,
                    target_lang: LanguageTag::new(lang),
                    register: reg,
                    nodes: vec![canonical_prop(rel, &a, &obj, false, conf_band)],
                    strict_verbatim: twin_strict,
                    affect_tone_hint: make_tone(mood, conf_band),
                    expected_polarity: Some(false),
                    epoch: idx as u64,
                    context: SpeakContext {
                        user_cue,
                        prev_spoken,
                    },
                    ..SpeakIntent::default()
                }
            } else {
                // Role-swapped CF twin (b -> a)
                SpeakIntent {
                    act,
                    link,
                    target_lang: LanguageTag::new(lang),
                    register: reg,
                    nodes: vec![canonical_prop(rel, &obj, &a, true, conf_band)],
                    strict_verbatim: twin_strict,
                    affect_tone_hint: make_tone(mood, conf_band),
                    expected_polarity: Some(true),
                    epoch: idx as u64,
                    context: SpeakContext {
                        user_cue,
                        prev_spoken,
                    },
                    ..SpeakIntent::default()
                }
            };
            let ok1 = push_rec(&mut out, format!("m138_{idx:06}_a"), pos_intent, style, false, is_jab, Some(tg));
            let ok2 = push_rec(&mut out, format!("m138_{idx:06}_b"), neg_intent, style, true, is_jab, Some(tg));
            if !ok1 || !ok2 {
                // Drop incomplete pair immediately.
                out.retain(|r| r.twin_group_id != Some(tg));
            }
            idx += 1;
            continue;
        }

        let intent = match act {
            SpeakAct::Greet => SpeakIntent {
                act,
                link: DiscourseLink::Start,
                target_lang: LanguageTag::new(lang),
                register: reg,
                nodes: vec![ThoughtNode::NamedConcept {
                    id: ConceptId(0),
                    surface: "greeting".to_string(),
                }],
                affect_tone_hint: make_tone(mood, 0.92),
                epoch: idx as u64,
                context: SpeakContext { user_cue, prev_spoken: Vec::new() },
                ..SpeakIntent::default()
            },
            SpeakAct::ShareAffect => SpeakIntent {
                act,
                link: if prev_spoken.is_empty() { DiscourseLink::Start } else { DiscourseLink::Continue },
                target_lang: LanguageTag::new(lang),
                register: reg,
                nodes: vec![ThoughtNode::EpistemicState {
                    known: true,
                    uncertainty: if mood == "strained" || mood == "fatigued" { 0.45 } else { 0.10 },
                    gap: Some(mood.to_string()),
                }],
                affect_tone_hint: make_tone(mood, 0.90),
                gap_kind: Some("affect-state".to_string()),
                epoch: idx as u64,
                context: SpeakContext { user_cue, prev_spoken },
                ..SpeakIntent::default()
            },
            SpeakAct::CompareShared => SpeakIntent {
                act,
                link: DiscourseLink::Start,
                target_lang: LanguageTag::new(lang),
                register: reg,
                nodes: vec![
                    canonical_prop("is-a", &a, &b, true, 0.90),
                    ThoughtNode::NamedConcept {
                        id: ConceptId(0),
                        surface: adj.clone(),
                    },
                ],
                strict_verbatim: strict,
                affect_tone_hint: make_tone(mood, 0.90),
                epoch: idx as u64,
                context: SpeakContext { user_cue, prev_spoken: Vec::new() },
                ..SpeakIntent::default()
            },
            SpeakAct::CompareDifference => {
                let (c1, c1s) = pick_entity(&mut rng, false);
                let (c2, c2s) = pick_entity(&mut rng, false);
                if c1s && !strict.iter().any(|x| x.eq_ignore_ascii_case(&c1)) { strict.push(c1.clone()); }
                if c2s && !strict.iter().any(|x| x.eq_ignore_ascii_case(&c2)) { strict.push(c2.clone()); }
                SpeakIntent {
                    act,
                    link: DiscourseLink::Contrast,
                    target_lang: LanguageTag::new(lang),
                    register: reg,
                    nodes: vec![ThoughtNode::Contrast {
                        left: Box::new(canonical_prop("is-a", &a, &c1, true, 0.88)),
                        right: Box::new(canonical_prop("is-a", &b, &c2, true, 0.88)),
                    }],
                    strict_verbatim: strict,
                    affect_tone_hint: make_tone(mood, 0.88),
                    epoch: idx as u64,
                    context: SpeakContext { user_cue, prev_spoken },
                    ..SpeakIntent::default()
                }
            }
            SpeakAct::ExplainCause => SpeakIntent {
                act,
                link: if prev_spoken.is_empty() { DiscourseLink::Start } else { DiscourseLink::Cause },
                target_lang: LanguageTag::new(lang),
                register: reg,
                nodes: vec![ThoughtNode::Causal {
                    cause: Box::new(ThoughtNode::NamedConcept { id: ConceptId(0), surface: a }),
                    effect: Box::new(ThoughtNode::NamedConcept { id: ConceptId(0), surface: b }),
                }],
                strict_verbatim: strict,
                affect_tone_hint: make_tone(mood, conf_band),
                epoch: idx as u64,
                context: SpeakContext { user_cue, prev_spoken },
                ..SpeakIntent::default()
            },
            SpeakAct::StateConditional => SpeakIntent {
                act,
                link,
                target_lang: LanguageTag::new(lang),
                register: reg,
                nodes: vec![ThoughtNode::Conditional {
                    cond: Box::new(ThoughtNode::NamedConcept { id: ConceptId(0), surface: a }),
                    then_branch: Box::new(ThoughtNode::NamedConcept { id: ConceptId(0), surface: b }),
                }],
                strict_verbatim: strict,
                affect_tone_hint: make_tone(mood, conf_band),
                epoch: idx as u64,
                context: SpeakContext { user_cue, prev_spoken },
                ..SpeakIntent::default()
            },
            SpeakAct::AcknowledgeCorrection => {
                let (c_true, cs) = pick_entity(&mut rng, false);
                if cs && !strict.iter().any(|x| x.eq_ignore_ascii_case(&c_true)) { strict.push(c_true.clone()); }
                SpeakIntent {
                    act,
                    link: DiscourseLink::Start,
                    target_lang: LanguageTag::new(lang),
                    register: reg,
                    nodes: vec![
                        canonical_prop("is-a", &a, &b, false, 0.95),
                        canonical_prop("is-a", &a, &c_true, true, 0.95),
                    ],
                    strict_verbatim: strict,
                    affect_tone_hint: make_tone("warm", 0.95),
                    expected_polarity: None,
                    epoch: idx as u64,
                    context: SpeakContext { user_cue, prev_spoken: Vec::new() },
                    ..SpeakIntent::default()
                }
            }
            SpeakAct::AcknowledgeStatement => SpeakIntent {
                act,
                link: DiscourseLink::Start,
                target_lang: LanguageTag::new(lang),
                register: reg,
                nodes: vec![canonical_prop("related-to", &a, &b, true, 0.92)],
                strict_verbatim: strict,
                affect_tone_hint: make_tone("warm", 0.92),
                epoch: idx as u64,
                context: SpeakContext { user_cue, prev_spoken: Vec::new() },
                ..SpeakIntent::default()
            },
            SpeakAct::Empathize => {
                let feeling = *pick(&["tired", "stressed", "happy", "curious", "sad", "excited", "frustrated"], &mut rng);
                SpeakIntent {
                    act,
                    link: DiscourseLink::Start,
                    target_lang: LanguageTag::new(lang),
                    register: reg,
                    nodes: vec![
                        ThoughtNode::EpistemicState {
                            known: true,
                            uncertainty: 0.10,
                            gap: Some(feeling.to_string()),
                        },
                        ThoughtNode::NamedConcept {
                            id: ConceptId(0),
                            surface: a.clone(),
                        },
                    ],
                    strict_verbatim: if a_strict { vec![a.clone()] } else { Vec::new() },
                    affect_tone_hint: make_tone("warm", 0.90),
                    gap_kind: Some("user-affect".to_string()),
                    topic: Some(a),
                    epoch: idx as u64,
                    context: SpeakContext { user_cue, prev_spoken: Vec::new() },
                    ..SpeakIntent::default()
                }
            }
            SpeakAct::RecallEpisode => {
                let (c3, s3) = pick_entity(&mut rng, false);
                if s3 && !strict.iter().any(|x| x.eq_ignore_ascii_case(&c3)) { strict.push(c3.clone()); }
                SpeakIntent {
                    act,
                    link: DiscourseLink::Start,
                    target_lang: LanguageTag::new(lang),
                    register: reg,
                    nodes: vec![ThoughtNode::Sequence(vec![
                        ThoughtNode::NamedConcept { id: ConceptId(0), surface: a },
                        ThoughtNode::NamedConcept { id: ConceptId(0), surface: b },
                        ThoughtNode::NamedConcept { id: ConceptId(0), surface: c3 },
                    ])],
                    strict_verbatim: strict,
                    affect_tone_hint: make_tone("warm", 0.88),
                    epoch: idx as u64,
                    context: SpeakContext { user_cue, prev_spoken: Vec::new() },
                    ..SpeakIntent::default()
                }
            }
            SpeakAct::DescribePlan => {
                let (c3, s3) = pick_entity(&mut rng, false);
                if s3 && !strict.iter().any(|x| x.eq_ignore_ascii_case(&c3)) { strict.push(c3.clone()); }
                let (c4, s4) = pick_entity(&mut rng, false);
                if s4 && !strict.iter().any(|x| x.eq_ignore_ascii_case(&c4)) { strict.push(c4.clone()); }
                let roll = next_u64(&mut rng) % 10;
                let nodes = if roll < 2 {
                    // Informed listener compact Unfold (level 0)
                    vec![ThoughtNode::Unfold {
                        id: ConceptId(0),
                        level: 0,
                        args: vec![],
                        children: vec![ThoughtNode::NamedConcept { id: ConceptId(0), surface: a }],
                    }]
                } else if roll < 5 {
                    // Uninformed listener nested Unfold (level 2) with 4-step Sequence
                    vec![ThoughtNode::Unfold {
                        id: ConceptId(0),
                        level: 2,
                        args: vec![],
                        children: vec![ThoughtNode::Sequence(vec![
                            ThoughtNode::NamedConcept { id: ConceptId(0), surface: a },
                            ThoughtNode::NamedConcept { id: ConceptId(0), surface: b },
                            ThoughtNode::NamedConcept { id: ConceptId(0), surface: c3 },
                            ThoughtNode::NamedConcept { id: ConceptId(0), surface: c4 },
                        ])],
                    }]
                } else {
                    vec![ThoughtNode::Sequence(vec![
                        ThoughtNode::NamedConcept { id: ConceptId(0), surface: a },
                        ThoughtNode::NamedConcept { id: ConceptId(0), surface: b },
                        ThoughtNode::NamedConcept { id: ConceptId(0), surface: c3 },
                    ])]
                };
                SpeakIntent {
                    act,
                    link: DiscourseLink::Start,
                    target_lang: LanguageTag::new(lang),
                    register: SpeechRegister::Technical,
                    nodes,
                    strict_verbatim: strict,
                    affect_tone_hint: make_tone("calm", 0.86),
                    epoch: idx as u64,
                    context: SpeakContext { user_cue, prev_spoken: Vec::new() },
                    ..SpeakIntent::default()
                }
            }
            SpeakAct::AskClarification => SpeakIntent {
                act,
                link: DiscourseLink::Start,
                target_lang: LanguageTag::new(lang),
                register: reg,
                nodes: vec![ThoughtNode::EpistemicState {
                    known: false,
                    uncertainty: 0.85,
                    gap: Some(a.clone()),
                }],
                strict_verbatim: if a_strict { vec![a.clone()] } else { Vec::new() },
                affect_tone_hint: make_tone("curious", 0.25),
                gap_kind: Some("unknown-entity".to_string()),
                topic: Some(a),
                epoch: idx as u64,
                context: SpeakContext { user_cue, prev_spoken: Vec::new() },
                ..SpeakIntent::default()
            },
            SpeakAct::Abstain => {
                let kind = *pick(&["missing-fact", "exhausted-topic"], &mut rng);
                SpeakIntent {
                    act,
                    link: DiscourseLink::Start,
                    target_lang: LanguageTag::new(lang),
                    register: reg,
                    nodes: vec![ThoughtNode::EpistemicState {
                        known: false,
                        uncertainty: 0.90,
                        gap: Some(a.clone()),
                    }],
                    strict_verbatim: if a_strict { vec![a.clone()] } else { Vec::new() },
                    affect_tone_hint: make_tone("uncertain", 0.15),
                    gap_kind: Some(kind.to_string()),
                    topic: Some(a),
                    epoch: idx as u64,
                    context: SpeakContext { user_cue, prev_spoken },
                    ..SpeakIntent::default()
                }
            }
            SpeakAct::Elaborate | SpeakAct::Answer | SpeakAct::VerifyPolarity | SpeakAct::AcknowledgeTeach => {
                let pol = act != SpeakAct::VerifyPolarity || next_u64(&mut rng).is_multiple_of(2);
                // ~12% of Answer intents exercise ToM Unfold (L0 informed vs L1/L2 uninformed).
                let unfold_roll = if act == SpeakAct::Answer { next_u64(&mut rng) % 100 } else { 99 };
                let nodes = if unfold_roll < 6 {
                    vec![ThoughtNode::Unfold {
                        id: ConceptId(0),
                        level: 0,
                        args: vec![],
                        children: vec![ThoughtNode::NamedConcept { id: ConceptId(0), surface: a }],
                    }]
                } else if unfold_roll < 12 {
                    vec![ThoughtNode::Unfold {
                        id: ConceptId(0),
                        level: 1,
                        args: vec![],
                        children: vec![
                            canonical_prop(rel, &a, &b, true, conf_band),
                            canonical_prop("has", &a, &adj, true, conf_band),
                        ],
                    }]
                } else {
                    // 15% of Answer intents carry 2 propositions; 5% carry 3 props (handles multi-prop cleanly).
                    let n_props = if act == SpeakAct::Answer {
                        match next_u64(&mut rng) % 20 {
                            0 => 3,
                            1..=3 => 2,
                            _ => 1,
                        }
                    } else {
                        1
                    };
                    let mut ns = vec![canonical_prop(rel, &a, &b, pol, conf_band)];
                    if n_props >= 2 {
                        ns.push(canonical_prop("has", &a, &adj, true, conf_band));
                    }
                    if n_props >= 3 {
                        ns.push(canonical_prop("used-for", &a, &use_v, true, conf_band));
                    }
                    ns
                };
                SpeakIntent {
                    act,
                    link,
                    target_lang: LanguageTag::new(lang),
                    register: reg,
                    nodes,
                    strict_verbatim: strict,
                    affect_tone_hint: make_tone(mood, conf_band),
                    expected_polarity: Some(pol),
                    epoch: idx as u64,
                    context: SpeakContext { user_cue, prev_spoken },
                    ..SpeakIntent::default()
                }
            }
            SpeakAct::EmitCodeEdit => continue,
        };

        push_rec(
            &mut out,
            format!("m138_{idx:06}"),
            intent,
            style,
            false,
            is_jab,
            None,
        );
        idx += 1;
    }

    Ok(out)
}

pub fn write_m138_candidates_jsonl(
    cands: &[M138CandidateSpeakRecord],
    out_path: &Path,
) -> Result<(), WorkspaceError> {
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).map_err(|e| WorkspaceError::Store(e.to_string()))?;
    }
    let mut w = BufWriter::new(File::create(out_path).map_err(|e| WorkspaceError::Store(e.to_string()))?);
    for c in cands {
        serde_json::to_writer(&mut w, c).map_err(|e| WorkspaceError::Store(e.to_string()))?;
        w.write_all(b"\n").map_err(|e| WorkspaceError::Store(e.to_string()))?;
    }
    w.flush().map_err(|e| WorkspaceError::Store(e.to_string()))?;
    Ok(())
}

/// Strictly filters `Qwen/Qwen3-14B`-distilled `M138` pairs (`verify_speak_intent_faithfulness`,
/// `LeveltSelfMonitor`, twin-group survival, and 13-gram eval dedup) and writes
/// `m138_sft_train.jsonl`, `m138_sft_val.jsonl`, and `m138_filter_report.json`.
pub fn filter_m138_distilled_pairs(
    raw_jsonl: &Path,
    data_root: &Path,
    out_dir: &Path,
) -> Result<M138FilterReport, WorkspaceError> {
    fs::create_dir_all(out_dir).map_err(|e| WorkspaceError::Store(e.to_string()))?;
    let lex_path = data_root.join("checkpoints/surface_lexicon.tsv");
    let _lex = lex_path.is_file().then(|| SurfaceLexicon::load_tsv(&lex_path).ok()).flatten();
    let (eval_exact, eval_13) = eval_dedup_set();

    let mut report = M138FilterReport {
        input_rows: 0,
        passed_single: 0,
        kept_train: 0,
        kept_val: 0,
        dropped_empty: 0,
        dropped_faithfulness: 0,
        dropped_gibberish: 0,
        dropped_degenerate: 0,
        dropped_eval_overlap: 0,
        dropped_twin_incomplete: 0,
        kept_cf: 0,
        kept_jabberwocky: 0,
        by_lang: HashMap::new(),
        by_act: HashMap::new(),
        train_path: out_dir.join("m138_sft_train.jsonl").display().to_string(),
        val_path: out_dir.join("m138_sft_val.jsonl").display().to_string(),
    };

    let mut passed: Vec<M138DistilledSpeakRecord> = Vec::new();
    let mut twin_counts: HashMap<u64, usize> = HashMap::new();
    let f = File::open(raw_jsonl).map_err(|e| WorkspaceError::Store(e.to_string()))?;

    for line in BufReader::new(f).lines().map_while(Result::ok) {
        if line.trim().is_empty() {
            continue;
        }
        let Ok(rec) = serde_json::from_str::<M138DistilledSpeakRecord>(&line) else {
            continue;
        };
        report.input_rows += 1;
        let txt = rec.realized_text.trim();
        if txt.is_empty() || txt.len() < 3 || txt.contains("<think>") {
            report.dropped_empty += 1;
            continue;
        }
        if overlaps_eval(txt, &eval_exact, &eval_13) {
            report.dropped_eval_overlap += 1;
            continue;
        }
        if LeveltSelfMonitor::is_degenerate(txt) {
            report.dropped_degenerate += 1;
            continue;
        }
        let faith = verify_speak_intent_faithfulness(&rec.intent, txt);
        if !faith.faithful {
            report.dropped_faithfulness += 1;
            continue;
        }
        let copy_spans = rec.intent.to_thought_ir().collect_grounding_spans();
        // Verify every content concept span (>= 3 chars, non-meta) appears by 4-char stem.
        let txt_folded = txt
            .to_lowercase()
            .chars()
            .map(|c| match c {
                'á' | 'à' | 'â' | 'ã' | 'ä' => 'a',
                'é' | 'è' | 'ê' | 'ë' => 'e',
                'í' | 'ì' | 'î' | 'ï' => 'i',
                'ó' | 'ò' | 'ô' | 'õ' | 'ö' => 'o',
                'ú' | 'ù' | 'û' | 'ü' => 'u',
                'ç' => 'c',
                'ñ' => 'n',
                'ß' => 's',
                other => other,
            })
            .collect::<String>();
        let missing_concept = copy_spans.iter().any(|sp| {
            let low = sp.trim().to_lowercase();
            if low.chars().count() < 3 {
                return false;
            }
            if matches!(
                low.as_str(),
                "greeting" | "calm" | "positive" | "warm" | "curious" | "strained" | "fatigued"
                    | "tired" | "stressed" | "happy" | "sad" | "excited" | "frustrated"
                    | "is-a" | "used-for" | "located-in" | "part-of" | "related-to"
                    | "name-is" | "has" | "causes"
            ) {
                return false;
            }
            let folded: String = low
                .chars()
                .map(|c| match c {
                    'á' | 'à' | 'â' | 'ã' | 'ä' => 'a',
                    'é' | 'è' | 'ê' | 'ë' => 'e',
                    'í' | 'ì' | 'î' | 'ï' => 'i',
                    'ó' | 'ò' | 'ô' | 'õ' | 'ö' => 'o',
                    'ú' | 'ù' | 'û' | 'ü' => 'u',
                    'ç' => 'c',
                    'ñ' => 'n',
                    'ß' => 's',
                    other => other,
                })
                .collect();
            let stem_len = folded.chars().count().min(4);
            let stem: String = folded.chars().take(stem_len).collect();
            !txt_folded.contains(&stem)
        });
        if missing_concept {
            report.dropped_faithfulness += 1;
            continue;
        }
        let gib = LeveltSelfMonitor::unknown_gibberish_words(
            txt,
            rec.intent.target_lang.as_str(),
            &copy_spans,
            &rec.intent.strict_verbatim,
            None,
            None,
        );
        if !gib.is_empty() {
            report.dropped_gibberish += 1;
            continue;
        }
        // Honest affect guard: never allow "calm" when mood gap is strained/fatigued.
        if rec.intent.act == SpeakAct::ShareAffect {
            let gap = rec.intent.nodes.iter().find_map(|n| match n {
                ThoughtNode::EpistemicState { gap, .. } => gap.as_deref(),
                _ => None,
            });
            if matches!(gap, Some("strained" | "fatigued")) {
                let low = txt.to_lowercase();
                if ["i am calm", "i'm calm", "estou calmo", "estoy tranquilo", "ich bin ruhig"]
                    .iter()
                    .any(|bad| low.contains(bad))
                {
                    report.dropped_faithfulness += 1;
                    continue;
                }
            }
        }
        if let Some(tg) = rec.twin_group_id {
            *twin_counts.entry(tg).or_insert(0) += 1;
        }
        report.passed_single += 1;
        passed.push(rec);
    }

    // Strict twin-group survival: drop any CF pair unless BOTH twins passed!
    let mut final_rows: Vec<M138DistilledSpeakRecord> = Vec::with_capacity(passed.len());
    for rec in passed {
        if let Some(tg) = rec.twin_group_id {
            if twin_counts.get(&tg).copied().unwrap_or(0) != 2 {
                report.dropped_twin_incomplete += 1;
                continue;
            }
        }
        final_rows.push(rec);
    }

    let train_p = out_dir.join("m138_sft_train.jsonl");
    let val_p = out_dir.join("m138_sft_val.jsonl");
    let mut tw = BufWriter::new(File::create(&train_p).map_err(|e| WorkspaceError::Store(e.to_string()))?);
    let mut vw = BufWriter::new(File::create(&val_p).map_err(|e| WorkspaceError::Store(e.to_string()))?);

    for rec in final_rows {
        let bucket = if let Some(tg) = rec.twin_group_id {
            stable_hash(&tg.to_le_bytes()) % 100
        } else {
            stable_hash(rec.id.as_bytes()) % 100
        };
        let is_val = bucket < 3 && report.kept_val < 2_500;
        let out_obj = serde_json::json!({
            "id": rec.id,
            "lang": rec.lang,
            "act": rec.act,
            "link": rec.link,
            "register": rec.register,
            "is_code": false,
            "is_counterfactual": rec.is_counterfactual,
            "is_jabberwocky": rec.is_jabberwocky,
            "ctx_prefix": rec.ctx_prefix,
            "ir_sexpr": rec.ir_sexpr,
            "target_text": rec.realized_text,
        });
        let w = if is_val {
            report.kept_val += 1;
            &mut vw
        } else {
            report.kept_train += 1;
            &mut tw
        };
        if rec.is_counterfactual { report.kept_cf += 1; }
        if rec.is_jabberwocky { report.kept_jabberwocky += 1; }
        *report.by_lang.entry(rec.lang.clone()).or_insert(0) += 1;
        *report.by_act.entry(rec.act.clone()).or_insert(0) += 1;
        serde_json::to_writer(&mut *w, &out_obj).map_err(|e| WorkspaceError::Store(e.to_string()))?;
        w.write_all(b"\n").map_err(|e| WorkspaceError::Store(e.to_string()))?;
    }
    tw.flush().map_err(|e| WorkspaceError::Store(e.to_string()))?;
    vw.flush().map_err(|e| WorkspaceError::Store(e.to_string()))?;
    let rep_p = out_dir.join("m138_filter_report.json");
    fs::write(
        &rep_p,
        serde_json::to_string_pretty(&report).map_err(|e| WorkspaceError::Store(e.to_string()))?,
    )
    .map_err(|e| WorkspaceError::Store(e.to_string()))?;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn m138_candidate_generator_covers_all_acts_links_moods_and_is_disjoint() {
        let cands = generate_m138_conversational_candidates(Path::new("data"), 1_200, 138_001)
            .expect("generate m138");
        assert_eq!(cands.len(), 1_200);
        let acts: HashSet<&str> = cands.iter().map(|c| c.act.as_str()).collect();
        assert!(acts.len() >= 15, "expected broad SpeakAct coverage, got {acts:?}");
        let langs: HashSet<&str> = cands.iter().map(|c| c.lang.as_str()).collect();
        assert_eq!(langs.len(), 4);
        assert!(cands.iter().any(|c| c.is_counterfactual));
        assert!(cands.iter().any(|c| c.is_jabberwocky));
        assert!(cands.iter().any(|c| c.ctx_prefix.is_some()));
        let (ex, ng) = eval_dedup_set();
        for c in &cands {
            assert!(!overlaps_eval(&c.ir_sexpr, &ex, &ng));
        }
    }
}
