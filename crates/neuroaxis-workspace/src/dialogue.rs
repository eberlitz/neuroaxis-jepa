//! Milestone 97 dialogue gate (`DIALOGUE-1`, `R-242`, `R-244`): 1st/2nd-person deixis binding,
//! contrast-clause repair (`"X, não Y"`), and uncertainty-gated clarification that replaces
//! spurious concept minting on typos, unknown words in questions, unparsed languages, and
//! low-confidence frame predictions.
//!
//! Every surface decision is data-driven: deixis, negation, determiners and question cues come
//! from [`GrammarRuleStore`] rules, typo candidates from the live lexicon (Invariant 1).

use std::collections::BTreeSet;

use neuroaxis_core::{CognitiveAction, ConceptId, LanguageTag, normalize_token, tokenize_words};
use neuroaxis_memory::{AssociativeMemory, RelationSource};

use crate::discourse::{DialogueAct, DialogueClaim};
use crate::frame_learner::SyntacticFrameLearner;
use crate::grammar_rules::{GrammarRuleStore, PronounReferentClass};
use crate::specialists::SyntacticRelationalSpecialist;

/// Per-user-turn multiplicative decay of dialogue lexical primes.
pub const LEXICAL_PRIME_DECAY: f32 = 0.6;

/// Pull strength for relations learned from an explicit factual correction.
const CORRECTION_PULL_ALPHA: f32 = 0.45;

/// Removes 1st/2nd-person deictic tokens from `text`, returning the remaining text and the
/// stripped `(surface, class)` pairs, so deixis is never induced as a concept nor resolved to a
/// homograph (`eu` -> *európio*, `I` -> *iodine*).
pub fn strip_deixis(
    grammar: &GrammarRuleStore,
    lang: &LanguageTag,
    text: &str,
) -> (String, Vec<(String, PronounReferentClass)>) {
    let mut kept = Vec::new();
    let mut deixis = Vec::new();
    for piece in text.split_whitespace() {
        let tok = normalize_token(piece);
        match grammar.deictic_class(lang, &tok) {
            Some(class) => deixis.push((tok, class)),
            None => kept.push(piece),
        }
    }
    (kept.join(" "), deixis)
}

/// `true` when `raw` is a question (trailing `?` or a grammar question cue).
pub fn is_interrogative(grammar: &GrammarRuleStore, lang: &LanguageTag, raw: &str) -> bool {
    raw.trim_end().ends_with('?') || grammar.is_question_cue(lang, &tokenize_words(raw))
}

/// A contrast-clause correction `"<preferred>, <neg> <rejected>"`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContrastCorrection {
    pub preferred: String,
    pub rejected: String,
}

/// Parses `"X, não Y"` / `"X, not Y"` (negation cue from the grammar store, determiners
/// dropped, each side `1..=3` tokens).
pub fn parse_contrast(
    grammar: &GrammarRuleStore,
    lang: &LanguageTag,
    text: &str,
) -> Option<ContrastCorrection> {
    let (left, right) = text.split_once(',')?;
    let content = |s: &str| -> Vec<String> {
        tokenize_words(s)
            .into_iter()
            .filter(|t| !grammar.is_determiner(lang, t))
            .collect()
    };
    let lt = content(left);
    let rt = content(right);
    let (neg, rest) = rt.split_first()?;
    if !grammar.is_negation_cue(lang, neg) || right.contains(',') {
        return None;
    }
    let ok = |v: &[String]| (1..=3).contains(&v.len());
    (ok(&lt) && ok(rest)).then(|| ContrastCorrection {
        preferred: lt.join(" "),
        rejected: rest.join(" "),
    })
}

/// Outcome of a successfully applied contrast repair.
#[derive(Debug, Clone)]
pub struct RepairOutcome {
    pub act: DialogueAct,
    pub summary: String,
    pub active: Vec<(ConceptId, f32)>,
    pub claim: Option<DialogueClaim>,
}

fn candidates(memory: &AssociativeMemory, lang: &LanguageTag, surface: &str) -> Vec<ConceptId> {
    memory
        .resolve_lexeme(lang, surface)
        .into_iter()
        .map(|(c, _)| memory.canonical_id(c))
        .collect()
}

fn phrase(grammar: &GrammarRuleStore, lang: &LanguageTag, key: &str) -> Option<String> {
    grammar
        .status_phrase(lang, key)
        .or_else(|| grammar.status_phrase(&LanguageTag::en(), key))
        .map(str::to_string)
}

/// Applies a contrast correction: a **lexical** correction when both sides name the same concept
/// (or the rejected side is its current label) updates the user-preferred canonical label and
/// primes it; a **factual** correction when the rejected side is the target of the latest
/// dialogue claim contracts that claim (`M37` AGM) and learns the preferred target instead.
#[allow(clippy::too_many_arguments)]
pub fn apply_contrast_repair(
    memory: &mut AssociativeMemory,
    grammar: &GrammarRuleStore,
    lang: &LanguageTag,
    c: &ContrastCorrection,
    last_claim: Option<DialogueClaim>,
    speaker: Option<ConceptId>,
    epoch: u64,
) -> Option<RepairOutcome> {
    let cx = candidates(memory, lang, &c.preferred);
    let cy = candidates(memory, lang, &c.rejected);
    let rejected_norm = normalize_token(&c.rejected);
    let lexical = cx
        .iter()
        .copied()
        .find(|x| cy.contains(x) || normalize_token(&memory.label_for(*x, lang)) == rejected_norm);
    if let Some(cid) = lexical {
        memory.set_canonical_label(cid, lang.clone(), &c.preferred);
        memory.prime_surface(cid, lang, &c.preferred, 1.0);
        let summary = phrase(grammar, lang, "lexical_correction")
            .map(|t| {
                t.replace("{preferred}", &c.preferred)
                    .replace("{rejected}", &c.rejected)
            })
            .unwrap_or_else(|| format!("{} != {}", c.preferred, c.rejected));
        return Some(RepairOutcome {
            act: DialogueAct::LexicalCorrect,
            summary,
            active: vec![(cid, 1.0)],
            claim: None,
        });
    }
    let claim = last_claim.filter(|cl| cy.contains(&memory.canonical_id(cl.target)))?;
    memory.contradict_relation(claim.subject, Some(claim.relation), claim.target, epoch);
    let mut active = vec![(claim.subject, 1.0)];
    let mut new_claim = None;
    if let Some(&nx) = cx.first() {
        memory.learn_relation_with_source(
            claim.subject,
            claim.relation,
            nx,
            CORRECTION_PULL_ALPHA,
            epoch,
            RelationSource::HumanDirect,
        );
        if let Some(sp) = speaker {
            memory.epistemic_state_mut().observe_testimony(
                sp,
                None,
                claim.subject,
                claim.relation,
                nx,
                epoch,
                false,
            );
        }
        active.push((nx, 0.9));
        new_claim = Some(DialogueClaim {
            target: nx,
            ..claim
        });
    }
    let subj = memory.label_for(claim.subject, lang);
    let summary = phrase(grammar, lang, "factual_correction")
        .map(|t| {
            t.replace("{subj}", &subj)
                .replace("{new}", &c.preferred)
                .replace("{old}", &c.rejected)
        })
        .unwrap_or_else(|| format!("{subj}: {} != {}", c.preferred, c.rejected));
    Some(RepairOutcome {
        act: DialogueAct::FactualCorrect,
        summary,
        active,
        claim: new_claim,
    })
}

/// A clarification the system should ask instead of minting a concept for `surface`.
#[derive(Debug, Clone, PartialEq)]
pub struct ClarifyRequest {
    pub surface: String,
    pub suggestion: Option<String>,
    pub uncertainty: f32,
    /// Already-known concepts of the turn, kept active (without minting) so coreference and
    /// the reply still track what was understood.
    pub known: Vec<(ConceptId, f32)>,
}

fn is_known(
    memory: &AssociativeMemory,
    grammar: &GrammarRuleStore,
    lang: &LanguageTag,
    w: &str,
) -> bool {
    !memory.resolve_lexeme(lang, w).is_empty()
        || grammar.is_determiner(lang, w)
        || grammar.is_negation_cue(lang, w)
        || grammar.is_pronoun_or_interrogative(lang, w)
        || grammar.is_question_cue_token(lang, w)
}

/// Finds a lexicon word one edit away from `surf` (split into two known words, deletion,
/// adjacent transposition, insertion or substitution over the utterance's own alphabet, so no
/// script-specific alphabet is hardcoded).
pub fn typo_correction(
    memory: &AssociativeMemory,
    grammar: &GrammarRuleStore,
    lang: &LanguageTag,
    surf: &str,
    utterance_tokens: &[String],
) -> Option<String> {
    let chars: Vec<char> = surf.chars().collect();
    let n = chars.len();
    if n < 3 {
        return None;
    }
    let s = |v: &[char]| v.iter().collect::<String>();
    for k in 1..n {
        let (a, b) = (s(&chars[..k]), s(&chars[k..]));
        if is_known(memory, grammar, lang, &a) && is_known(memory, grammar, lang, &b) {
            return Some(format!("{a} {b}"));
        }
    }
    let lexical = |w: &str| w.chars().count() >= 3 && !memory.resolve_lexeme(lang, w).is_empty();
    for i in 0..n - 1 {
        let mut t = chars.clone();
        t.swap(i, i + 1);
        let w = s(&t);
        if w != surf && lexical(&w) {
            return Some(w);
        }
    }
    // Shorter words have too many 1-edit neighbours to be a reliable typo signal.
    if n < 4 {
        return None;
    }
    for i in 0..n {
        let mut t = chars.clone();
        t.remove(i);
        let w = s(&t);
        if lexical(&w) {
            return Some(w);
        }
    }
    let alphabet: BTreeSet<char> = utterance_tokens
        .iter()
        .flat_map(|t| t.chars())
        .filter(|c| c.is_alphabetic())
        .collect();
    for i in 0..=n {
        for &c in &alphabet {
            let mut t = chars.clone();
            t.insert(i, c);
            let w = s(&t);
            if lexical(&w) {
                return Some(w);
            }
        }
    }
    for i in 0..n {
        for &c in &alphabet {
            if chars[i] == c {
                continue;
            }
            let mut t = chars.clone();
            t[i] = c;
            let w = s(&t);
            if lexical(&w) {
                return Some(w);
            }
        }
    }
    None
}

/// Uncertainty gate (`R-244`): returns a clarification for the first unknown span of a user
/// turn that is a likely typo, appears in a question, cannot be parsed in `lang` at all (no frame
/// model, heuristic or relation pattern), or whose frame prediction falls below
/// `confidence_floor` (from `SelfModel`). `None` lets declarative induction proceed.
pub fn clarify_gate(
    memory: &AssociativeMemory,
    grammar: &GrammarRuleStore,
    learner: &SyntacticFrameLearner,
    lang: &LanguageTag,
    text: &str,
    is_question: bool,
    confidence_floor: f32,
) -> Option<ClarifyRequest> {
    let r = SyntacticRelationalSpecialist::resolve_tokens_bidirectional(memory, lang, text);
    let learner_ready = learner.is_ready(lang);
    // Mirrors the specialist: only EN has a heuristic fallback when no frame model is trained.
    let can_classify = learner_ready || lang.as_str() == "en";
    let has_pattern = grammar
        .match_relation_pattern(lang, &r.tokens, false)
        .is_some();
    for (i, surf) in r.tokens.iter().enumerate() {
        if !r.is_unknown[i]
            || is_known(memory, grammar, lang, surf)
            || surf.chars().count() < 2
            || surf.chars().any(|c| c.is_ascii_digit())
            || neuroaxis_memory::is_noise_like_surface(surf)
            || neuroaxis_memory::is_non_inducible_function_word(surf)
        {
            continue;
        }
        let req = |suggestion: Option<String>, uncertainty: f32| ClarifyRequest {
            surface: surf.clone(),
            suggestion,
            uncertainty,
            known: r.resolved_ids.iter().flatten().copied().collect(),
        };
        if let Some(fix) = typo_correction(memory, grammar, lang, surf, &r.tokens) {
            return Some(req(Some(fix), 0.80));
        }
        if is_question {
            return Some(req(None, 0.90));
        }
        if !can_classify && !has_pattern {
            return Some(req(None, 0.85));
        }
        if learner_ready && !has_pattern {
            if let Some(p) = learner.predict_unknown(
                lang,
                &r.tokens,
                &r.resolved_pos,
                &r.resolved_cat,
                &r.is_unknown,
                i,
                None,
            ) {
                if p.emergent_category.is_none() && p.confidence < confidence_floor {
                    return Some(req(None, 1.0 - p.confidence));
                }
            }
        }
    }
    None
}

/// Renders the clarification question from grammar status phrases (`clarify_typo` /
/// `clarify_unknown`), falling back to EN templates for languages without one.
pub fn compose_clarify_question(
    grammar: &GrammarRuleStore,
    lang: &LanguageTag,
    req: &ClarifyRequest,
) -> String {
    let key = if req.suggestion.is_some() {
        "clarify_typo"
    } else {
        "clarify_unknown"
    };
    let fix = req.suggestion.as_deref().unwrap_or_default();
    phrase(grammar, lang, key)
        .map(|t| t.replace("{surf}", &req.surface).replace("{fix}", fix))
        .unwrap_or_else(|| format!("{}? {fix}", req.surface))
}

/// Strongest held relation from `subject` to one of `active` (claim of a grounded answer).
pub fn claim_from_answer(
    memory: &AssociativeMemory,
    subject: ConceptId,
    active: &[(ConceptId, f32)],
) -> Option<DialogueClaim> {
    let subject = memory.canonical_id(subject);
    let act: Vec<ConceptId> = active
        .iter()
        .map(|(c, _)| memory.canonical_id(*c))
        .collect();
    memory
        .relations_for(subject)
        .into_iter()
        .filter(|(_, t, _)| *t != subject && act.contains(t))
        .max_by(|a, b| a.2.total_cmp(&b.2))
        .map(|(relation, target, _)| DialogueClaim {
            subject,
            relation,
            target,
        })
}

/// Dialogue claim from the last `LearnRelation` in `actions`.
pub fn claim_from_actions(actions: &[CognitiveAction]) -> Option<DialogueClaim> {
    actions.iter().rev().find_map(|a| match a {
        CognitiveAction::LearnRelation {
            subject,
            relation,
            target,
            ..
        } => Some(DialogueClaim {
            subject: *subject,
            relation: *relation,
            target: *target,
        }),
        _ => None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use neuroaxis_core::SemanticRelationKind;
    use neuroaxis_memory::seed_english_lexicon;

    fn grammar() -> GrammarRuleStore {
        GrammarRuleStore::with_seeded_en_pt_defaults()
    }

    #[test]
    fn strips_first_and_second_person_deixis() {
        let g = grammar();
        let (t, d) = strip_deixis(&g, &LanguageTag::pt(), "Eu gosto do meu gato.");
        assert_eq!(t, "gosto do gato.");
        let words: Vec<&str> = d.iter().map(|(w, _)| w.as_str()).collect();
        assert_eq!(words, ["eu", "meu"]);
        assert!(d.iter().all(|(_, c)| *c == PronounReferentClass::Speaker));
        let (t, d) = strip_deixis(&g, &LanguageTag::en(), "Do you know the dog?");
        assert_eq!(t, "Do know the dog?");
        assert_eq!(d[0].1, PronounReferentClass::Addressee);
    }

    #[test]
    fn parses_contrast_only_with_negated_right_side() {
        let g = grammar();
        let pt = LanguageTag::pt();
        assert_eq!(
            parse_contrast(&g, &pt, "cachorro, não cachorra"),
            Some(ContrastCorrection {
                preferred: "cachorro".into(),
                rejected: "cachorra".into()
            })
        );
        assert!(parse_contrast(&g, &LanguageTag::en(), "well, the dog is here").is_none());
        assert!(parse_contrast(&g, &pt, "sim, eu acho").is_none());
    }

    #[test]
    fn finds_typos_by_split_and_single_edit() {
        let mem = seed_english_lexicon(64);
        let g = grammar();
        let en = LanguageTag::en();
        let toks = tokenize_words("what is a dgo near the beachh");
        assert_eq!(
            typo_correction(&mem, &g, &en, "dgo", &toks).as_deref(),
            Some("dog")
        );
        assert_eq!(
            typo_correction(&mem, &g, &en, "beachh", &toks).as_deref(),
            Some("beach")
        );
        assert_eq!(
            typo_correction(&mem, &g, &en, "thedog", &toks).as_deref(),
            Some("the dog")
        );
        assert_eq!(typo_correction(&mem, &g, &en, "zorblat", &toks), None);
    }

    #[test]
    fn lexical_and_factual_contrast_repair() {
        let mut mem = seed_english_lexicon(64);
        let g = grammar();
        let en = LanguageTag::en();
        let id = |m: &AssociativeMemory, w: &str| m.lookup_lexeme(&en, w).expect(w)[0].0;
        let (dog, beach, ocean) = (id(&mem, "dog"), id(&mem, "beach"), id(&mem, "ocean"));
        mem.bind_lexeme_hebbian("pup", en.clone(), dog, 0.1);
        let lex = ContrastCorrection {
            preferred: "pup".into(),
            rejected: "dog".into(),
        };
        let rep = apply_contrast_repair(&mut mem, &g, &en, &lex, None, None, 1).expect("lexical");
        assert_eq!(rep.act, DialogueAct::LexicalCorrect);
        mem.decay_lexical_primes(0.0);
        assert_eq!(
            mem.label_for(dog, &en),
            "pup",
            "preference persists after the prime decays"
        );

        mem.learn_relation_with_source(
            dog,
            SemanticRelationKind::Hypernym,
            beach,
            0.45,
            2,
            RelationSource::HumanDirect,
        );
        let claim = DialogueClaim {
            subject: dog,
            relation: SemanticRelationKind::Hypernym,
            target: beach,
        };
        let fact = ContrastCorrection {
            preferred: "ocean".into(),
            rejected: "beach".into(),
        };
        let rep =
            apply_contrast_repair(&mut mem, &g, &en, &fact, Some(claim), None, 3).expect("factual");
        assert_eq!(rep.act, DialogueAct::FactualCorrect);
        let rels = mem.relations_for(dog);
        assert!(
            !rels
                .iter()
                .any(|&(k, t, w)| k == SemanticRelationKind::Hypernym && t == beach && w >= 0.3)
        );
        assert!(
            rels.iter()
                .any(|&(k, t, _)| k == SemanticRelationKind::Hypernym && t == ocean)
        );
        // No claim on the rejected side: nothing to repair.
        assert!(apply_contrast_repair(&mut mem, &g, &en, &fact, None, None, 4).is_none());
    }
}
