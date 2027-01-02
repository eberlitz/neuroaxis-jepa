//! `M146-1`: Python-parity WiC scorer for [`ContextualTextEncoderV2`].
//!
//! Mirrors `scripts/eval_wic_supersense_v2.py` / `train_contextual_text_v2_pytorch.py` exactly:
//! - WordNet 3.0 sense inventory parsed from `data.{noun,verb}` + `index.{noun,verb}` (case-preserving
//!   synonyms, `lex_filenum`, `@`/`@i` hypernyms, `&`/`$` similar/verb-group pointers).
//! - `build_clean_profile` sense-profile text (first gloss clause, <= 4 synonyms, <= 3 hypernym heads,
//!   fail-closed WiC-dev exact/6-gram guard).
//! - Three score components per target pair: `ctx` (target-span cosine, mask-blended), `fine`
//!   (cosine of candidate-sense posteriors) and `ss` (posteriors aggregated into WordNet lexname /
//!   supersense bins, `sum_l P1(l) P2(l)`), combined with weights calibrated strictly on a leak-free
//!   WiC-shaped internal split (never on WiC dev labels).

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

use burn::prelude::*;
use neuroaxis_grounding::contextual_text_v2::{ContextualTextEncoderV2, ContextualTextV2Meta};
use neuroaxis_grounding::prefix_realizer::RealizerBpeTokenizer;

use crate::model::WorkspaceError;

/// Max BPE tokens of a sense profile (`[BOS] + encode(profile)[:96] + [EOS]`).
pub const WIC_V2_PROFILE_MAX_TOKENS: usize = 96;

#[derive(Debug, Clone)]
struct WnSyn {
    lexfn: u8,
    words: Vec<String>,
    gloss: String,
    #[cfg_attr(not(test), allow(dead_code))]
    examples: Vec<String>,
    hypers: Vec<String>,
    sims: Vec<String>,
}

/// WordNet 3.0 noun/verb sense inventory with Python-parity profile construction.
#[derive(Debug, Clone, Default)]
pub struct WnSenseInventory {
    synsets: HashMap<String, WnSyn>,
    cands: HashMap<(String, char), Vec<String>>,
}

/// Fail-closed WiC-dev exact-sentence and 6-gram guard (`build_wic_dedup_sets`).
#[derive(Debug, Clone, Default)]
pub struct WicDedup {
    exact: HashSet<String>,
    grams: HashSet<String>,
}

/// One WiC dev row (`load_wic_dev`).
#[derive(Debug, Clone)]
pub struct WicV2Row {
    pub target: String,
    pub pos: char,
    pub toks1: Vec<String>,
    pub idx1: usize,
    pub toks2: Vec<String>,
    pub idx2: usize,
    pub s1: String,
    pub s2: String,
    pub gold: bool,
}

/// Per-pair score components for a set of WiC rows.
#[derive(Debug, Clone, Default)]
pub struct WicV2Components {
    pub ctx: Vec<f32>,
    pub fine: Vec<f32>,
    pub ss: Vec<f32>,
    pub multi_lex: Vec<bool>,
}

/// Aggregate WiC dev accuracy for the calibrated V2 scorer.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct WicV2Stats {
    pub total: usize,
    pub accuracy: f32,
    pub multi_lex_pairs: usize,
    pub multi_lex_accuracy: f32,
    pub single_lex_accuracy: f32,
    pub plain_ctx_oracle_accuracy: f32,
    pub predicted_true_rate: f32,
}

/// `" ".join(re.findall(r"[a-z0-9]+", s.lower()))`.
pub fn norm_sent(s: &str) -> String {
    ascii_word_runs(&s.to_lowercase()).join(" ")
}

fn ascii_word_runs(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for c in s.chars() {
        if c.is_ascii_lowercase() || c.is_ascii_digit() {
            cur.push(c);
        } else if !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Word 6-grams over `[a-z0-9]+` runs (`sixgrams`).
pub fn sixgrams(s: &str) -> Vec<String> {
    let toks = ascii_word_runs(&s.to_lowercase());
    if toks.len() < 6 {
        return Vec::new();
    }
    (0..=toks.len() - 6).map(|i| toks[i..i + 6].join(" ")).collect()
}

impl WicDedup {
    pub fn from_rows(rows: &[WicV2Row]) -> Self {
        let mut d = Self::default();
        for r in rows {
            for s in [&r.s1, &r.s2] {
                let ns = norm_sent(s);
                if !ns.is_empty() {
                    d.exact.insert(ns);
                }
                d.grams.extend(sixgrams(s));
            }
        }
        d
    }

    pub fn blocks(&self, text: &str) -> bool {
        let ns = norm_sent(text);
        self.exact.contains(&ns) || sixgrams(text).iter().any(|g| self.grams.contains(g))
    }
}

/// Parses `dev.data.txt` + `dev.gold.txt` (`load_wic_dev`).
pub fn load_wic_dev_rows(wic_dir: &Path) -> Result<Vec<WicV2Row>, WorkspaceError> {
    let data = fs::read_to_string(wic_dir.join("dev.data.txt"))
        .map_err(|e| WorkspaceError::Store(format!("read WiC dev data: {e}")))?;
    let gold = fs::read_to_string(wic_dir.join("dev.gold.txt"))
        .map_err(|e| WorkspaceError::Store(format!("read WiC dev gold: {e}")))?;
    let mut rows = Vec::new();
    for (dl, gl) in data.lines().zip(gold.lines()) {
        let cols: Vec<&str> = dl.split('\t').collect();
        let g = gl.trim();
        if cols.len() < 5 || (g != "T" && g != "F") {
            continue;
        }
        let Some((i1, i2)) = cols[2].trim().split_once('-') else {
            continue;
        };
        let (Ok(idx1), Ok(idx2)) = (i1.parse::<usize>(), i2.parse::<usize>()) else {
            continue;
        };
        let s1 = cols[3].trim().to_string();
        let s2 = cols[4].trim().to_string();
        rows.push(WicV2Row {
            target: cols[0].trim().to_lowercase(),
            pos: cols[1].trim().to_lowercase().chars().next().unwrap_or('n'),
            toks1: s1.split_whitespace().map(str::to_string).collect(),
            idx1,
            toks2: s2.split_whitespace().map(str::to_string).collect(),
            idx2,
            s1,
            s2,
            gold: g == "T",
        });
    }
    Ok(rows)
}

impl WnSenseInventory {
    /// Loads noun/verb synsets and `index.*` sense orderings from a WordNet 3.0 `dict/` directory.
    pub fn load(wn_dir: &Path) -> Result<Self, WorkspaceError> {
        let mut inv = Self::default();
        for (name, pcode) in [("noun", 'n'), ("verb", 'v')] {
            let p = wn_dir.join(format!("data.{name}"));
            let bytes = fs::read(&p)
                .map_err(|e| WorkspaceError::Store(format!("read {}: {e}", p.display())))?;
            for line in String::from_utf8_lossy(&bytes).lines() {
                inv.parse_data_line(line, pcode);
            }
        }
        for (name, pcode) in [("noun", 'n'), ("verb", 'v')] {
            let p = wn_dir.join(format!("index.{name}"));
            let bytes = fs::read(&p)
                .map_err(|e| WorkspaceError::Store(format!("read {}: {e}", p.display())))?;
            for line in String::from_utf8_lossy(&bytes).lines() {
                inv.parse_index_line(line, pcode);
            }
        }
        Ok(inv)
    }

    fn parse_data_line(&mut self, line: &str, pcode: char) {
        if line.is_empty() || line.starts_with(' ') {
            return;
        }
        let (head, gloss_raw) = match line.split_once(" | ") {
            Some((h, g)) => (h, g),
            None => (line, ""),
        };
        let parts: Vec<&str> = head.split_whitespace().collect();
        if parts.len() < 5 {
            return;
        }
        let sid = format!("{}-{pcode}", parts[0]);
        let lexfn = parts[1].parse::<u8>().unwrap_or(0);
        let Ok(w_cnt) = usize::from_str_radix(parts[3], 16) else {
            return;
        };
        let mut idx = 4usize;
        let mut words = Vec::with_capacity(w_cnt);
        for _ in 0..w_cnt {
            let Some(w) = parts.get(idx) else {
                return;
            };
            words.push(w.replace('_', " "));
            idx += 2;
        }
        let Some(p_cnt) = parts.get(idx).and_then(|s| s.parse::<usize>().ok()) else {
            return;
        };
        idx += 1;
        let mut hypers = Vec::new();
        let mut sims = Vec::new();
        for _ in 0..p_cnt {
            let (Some(sym), Some(off), Some(tp)) =
                (parts.get(idx), parts.get(idx + 1), parts.get(idx + 2))
            else {
                break;
            };
            let tp = if *tp == "s" { "a" } else { tp };
            let tid = format!("{off}-{tp}");
            match *sym {
                "@" | "@i" => hypers.push(tid),
                "&" | "$" => sims.push(tid),
                _ => {}
            }
            idx += 4;
        }
        let mut def_parts: Vec<&str> = Vec::new();
        let mut examples: Vec<String> = Vec::new();
        for sg in gloss_raw.split(';').map(str::trim) {
            let quoted = sg.starts_with('"') && sg.ends_with('"') && sg.chars().count() >= 5;
            if quoted {
                let inner = sg.trim_matches('"').trim();
                if !inner.is_empty() {
                    examples.push(inner.to_string());
                }
            } else if !sg.is_empty() {
                def_parts.push(sg);
            }
        }
        let gloss = def_parts.join("; ").trim().to_string();
        self.synsets.insert(
            sid,
            WnSyn {
                lexfn,
                words,
                gloss,
                examples,
                hypers,
                sims,
            },
        );
    }

    fn parse_index_line(&mut self, line: &str, pcode: char) {
        if line.is_empty() || line.starts_with(' ') {
            return;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() < 6 || parts[1].len() != 1 || !parts[1].starts_with(pcode) {
            return;
        }
        let lem = parts[0].replace('_', " ").to_lowercase();
        let (Ok(syn_cnt), Ok(p_cnt)) = (parts[2].parse::<usize>(), parts[3].parse::<usize>())
        else {
            return;
        };
        let tsc_idx = 4 + p_cnt + 1;
        if parts.get(tsc_idx).and_then(|s| s.parse::<usize>().ok()).is_none() {
            return;
        }
        let end = (tsc_idx + 1 + syn_cnt).min(parts.len());
        let sids: Vec<String> = parts[(tsc_idx + 1).min(end)..end]
            .iter()
            .map(|off| format!("{off}-{pcode}"))
            .filter(|sid| self.synsets.contains_key(sid))
            .collect();
        if lem.contains(' ') || lem.chars().count() < 2 || sids.len() < 2 {
            return;
        }
        self.cands.insert((lem, pcode), sids);
    }

    /// Ordered candidate synsets of `(lemma, pos)` (empty when `< 2` senses or multi-word).
    pub fn candidates(&self, lemma: &str, pos: char) -> &[String] {
        self.cands
            .get(&(lemma.to_lowercase(), pos.to_ascii_lowercase()))
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    pub fn lexfn(&self, sid: &str) -> u8 {
        self.synsets.get(sid).map(|s| s.lexfn).unwrap_or(0)
    }

    /// Exact port of `build_clean_profile(sid, exclude_word, pt_mode=False)`.
    pub fn clean_profile(&self, sid: &str, exclude_word: Option<&str>, dedup: &WicDedup) -> String {
        let Some(rec) = self.synsets.get(sid) else {
            return String::new();
        };
        let excl = exclude_word.map(str::to_lowercase);
        let first = rec.gloss.split(';').next().unwrap_or("").trim();
        let mut clause: String = first.chars().take(150).collect();
        if clause.is_empty() {
            clause = rec.gloss.chars().take(150).collect();
        }
        let mut alts: Vec<String> = Vec::new();
        for w in &rec.words {
            let wl = w.to_lowercase();
            if excl.as_deref() == Some(wl.as_str()) {
                continue;
            }
            if !alts.contains(&wl) {
                alts.push(w.clone());
            }
            if alts.len() >= 4 {
                break;
            }
        }
        let head_word = |ids: &[String], take: usize, out: &mut Vec<String>| {
            for hid in ids.iter().take(take) {
                let Some(h) = self.synsets.get(hid) else {
                    continue;
                };
                if let Some(hw) = h.words.first() {
                    if excl.as_deref() != Some(hw.to_lowercase().as_str()) && !out.contains(hw) {
                        out.push(hw.clone());
                    }
                }
            }
        };
        let mut hyps: Vec<String> = Vec::new();
        head_word(&rec.hypers, 3, &mut hyps);
        if hyps.is_empty() {
            head_word(&rec.sims, 2, &mut hyps);
        }
        let mut parts = vec![clause.clone()];
        if !alts.is_empty() {
            parts.push(format!("synonyms: {}", alts.join(", ")));
        }
        if !hyps.is_empty() {
            parts.push(format!("type of: {}", hyps.join(", ")));
        }
        let txt = parts.join("; ");
        if dedup.blocks(&txt) { clause } else { txt }
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (na * nb).max(1e-8)
}

fn softmax_scaled(logits: &[f32]) -> Vec<f32> {
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = logits.iter().map(|&x| (x - m).exp()).collect();
    let s: f32 = e.iter().sum::<f32>().max(1e-30);
    e.into_iter().map(|x| x / s).collect()
}

/// Computes `(ctx, fine, ss)` for each WiC row with the V2 encoder.
#[allow(clippy::too_many_arguments)]
pub fn score_wic_v2_components(
    enc: &ContextualTextEncoderV2,
    tok: &RealizerBpeTokenizer,
    inv: &WnSenseInventory,
    dedup: &WicDedup,
    rows: &[WicV2Row],
    mask_blend: f32,
    beta: f32,
    abtt_tok: Option<(&[f32], &[Vec<f32>])>,
    abtt_sent: Option<(&[f32], &[Vec<f32>])>,
    device: &Device,
) -> Result<WicV2Components, WorkspaceError> {
    let items: Vec<(Vec<String>, usize)> = rows
        .iter()
        .flat_map(|r| [(r.toks1.clone(), r.idx1), (r.toks2.clone(), r.idx2)])
        .collect();
    let wv = enc
        .encode_wic_blended(tok, &items, mask_blend, abtt_tok, device)
        .map_err(|e| WorkspaceError::Store(format!("encode WiC targets: {e}")))?;

    let mut prof_idx: HashMap<(String, String), usize> = HashMap::new();
    let mut prof_txt: Vec<String> = Vec::new();
    let mut cinfo: Vec<(Vec<usize>, Vec<u8>)> = Vec::with_capacity(rows.len());
    for r in rows {
        let mut idxs = Vec::new();
        let mut lex = Vec::new();
        for sid in inv.candidates(&r.target, r.pos) {
            let key = (sid.clone(), r.target.to_lowercase());
            let next = prof_txt.len();
            let pi = *prof_idx.entry(key).or_insert_with(|| {
                prof_txt.push(inv.clean_profile(sid, Some(&r.target), dedup));
                next
            });
            idxs.push(pi);
            lex.push(inv.lexfn(sid));
        }
        cinfo.push((idxs, lex));
    }
    let pmat = enc
        .encode_sentences_raw_capped(tok, &prof_txt, false, abtt_sent, WIC_V2_PROFILE_MAX_TOKENS, device)
        .map_err(|e| WorkspaceError::Store(format!("encode sense profiles: {e}")))?;

    let mut out = WicV2Components::default();
    for (i, (idxs, lex)) in cinfo.iter().enumerate() {
        let v1 = &wv[2 * i];
        let v2 = &wv[2 * i + 1];
        let ctx = v1.iter().zip(v2.iter()).map(|(a, b)| a * b).sum::<f32>();
        let mut fine = ctx;
        let mut ss = ctx;
        let mut uniq_lex: Vec<u8> = lex.clone();
        uniq_lex.sort_unstable();
        uniq_lex.dedup();
        if idxs.len() >= 2 {
            let l1: Vec<f32> = idxs.iter().map(|&k| beta * dot(&pmat[k], v1)).collect();
            let l2: Vec<f32> = idxs.iter().map(|&k| beta * dot(&pmat[k], v2)).collect();
            let p1 = softmax_scaled(&l1);
            let p2 = softmax_scaled(&l2);
            fine = cosine(&p1, &p2);
            ss = if uniq_lex.len() == 1 {
                1.0
            } else {
                uniq_lex
                    .iter()
                    .map(|&b| {
                        let q1: f32 = lex.iter().zip(&p1).filter(|(l, _)| **l == b).map(|(_, p)| *p).sum();
                        let q2: f32 = lex.iter().zip(&p2).filter(|(l, _)| **l == b).map(|(_, p)| *p).sum();
                        q1 * q2
                    })
                    .sum()
            };
        }
        out.ctx.push(ctx);
        out.fine.push(fine);
        out.ss.push(ss);
        out.multi_lex.push(uniq_lex.len() >= 2);
    }
    Ok(out)
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn abtt_pair<'a>(mean: &'a [f32], pcs: &'a [Vec<f32>]) -> Option<(&'a [f32], &'a [Vec<f32>])> {
    (!mean.is_empty() || !pcs.is_empty()).then_some((mean, pcs))
}

/// Evaluates WiC dev with the calibrated V2 scorer stored in `meta` (`wic_*` fields).
pub fn eval_wic_v2(
    enc: &ContextualTextEncoderV2,
    meta: &ContextualTextV2Meta,
    tok: &RealizerBpeTokenizer,
    wn_dir: &Path,
    wic_dir: &Path,
    device: &Device,
) -> Result<WicV2Stats, WorkspaceError> {
    let rows = load_wic_dev_rows(wic_dir)?;
    if rows.is_empty() {
        return Err(WorkspaceError::InvalidConfig("empty WiC dev".into()));
    }
    let dedup = WicDedup::from_rows(&rows);
    let inv = WnSenseInventory::load(wn_dir)?;
    let (tok_abtt, sent_abtt) = if meta.abtt_k > 0 {
        (
            abtt_pair(&meta.abtt_tok_mean, &meta.abtt_tok_pcs),
            abtt_pair(&meta.abtt_sent_mean, &meta.abtt_sent_pcs),
        )
    } else {
        (None, None)
    };
    let c = score_wic_v2_components(
        enc,
        tok,
        &inv,
        &dedup,
        &rows,
        meta.wic_mask_blend,
        meta.wic_bienc_beta,
        tok_abtt,
        sent_abtt,
        device,
    )?;
    Ok(summarize_wic_v2(&c, &rows, meta))
}

/// Applies the calibrated weights/threshold and summarises accuracy (overall & lexname subsets).
pub fn summarize_wic_v2(c: &WicV2Components, rows: &[WicV2Row], meta: &ContextualTextV2Meta) -> WicV2Stats {
    let n = rows.len().max(1);
    let mut correct = 0usize;
    let mut pred_t = 0usize;
    let (mut mc, mut mt, mut sc, mut st) = (0usize, 0usize, 0usize, 0usize);
    for (i, r) in rows.iter().enumerate() {
        let s = meta.wic_ctx_weight * c.ctx[i]
            + meta.wic_sense_weight * c.fine[i]
            + meta.wic_lex_weight * c.ss[i];
        let pred = s >= meta.wic_same_threshold;
        let ok = pred == r.gold;
        correct += usize::from(ok);
        pred_t += usize::from(pred);
        if c.multi_lex[i] {
            mt += 1;
            mc += usize::from(ok);
        } else {
            st += 1;
            sc += usize::from(ok);
        }
    }
    let mut oracle = 0.0f32;
    let mut sorted = c.ctx.clone();
    sorted.sort_by(f32::total_cmp);
    for t in sorted.iter().step_by((sorted.len() / 200).max(1)) {
        let acc = rows
            .iter()
            .zip(&c.ctx)
            .filter(|(r, s)| (**s >= *t) == r.gold)
            .count() as f32
            / n as f32;
        oracle = oracle.max(acc);
    }
    WicV2Stats {
        total: rows.len(),
        accuracy: correct as f32 / n as f32,
        multi_lex_pairs: mt,
        multi_lex_accuracy: mc as f32 / mt.max(1) as f32,
        single_lex_accuracy: sc as f32 / st.max(1) as f32,
        plain_ctx_oracle_accuracy: oracle,
        predicted_true_rate: pred_t as f32 / n as f32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wic_v2_norm_sent_sixgrams_and_profile_match_python_rules() {
        assert_eq!(norm_sent("The Bank's  flooded, 2x!"), "the bank s flooded 2x");
        assert_eq!(sixgrams("a b c d e f g").len(), 2);
        let mut inv = WnSenseInventory::default();
        inv.parse_data_line(
            "00000001 03 n 02 Bank 0 depository_financial_institution 0 001 @ 00000002 n 0000 | a financial institution; \"he cashed a check at the bank\"  ",
            'n',
        );
        inv.parse_data_line("00000002 03 n 01 institution 0 000 | an organization  ", 'n');
        let p = inv.clean_profile("00000001-n", Some("bank"), &WicDedup::default());
        assert_eq!(
            p,
            "a financial institution; synonyms: depository financial institution; type of: institution"
        );
        assert_eq!(inv.lexfn("00000001-n"), 3);
    }

    /// Optional parity check against a Python dump (`eval_wic_supersense_v2.py --dump-components`).
    #[test]
    #[ignore = "requires trained V2 checkpoint + Python component dump"]
    fn wic_v2_components_match_python_dump() {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let ckpt = root.join("data/checkpoints/contextual_text_v2_512d.bpk");
        let dump = root.join("data/checkpoints/contextual_text_v2_512d.wic_components.json");
        if !ckpt.is_file() || !dump.is_file() {
            return;
        }
        let device = Device::flex();
        let meta = ContextualTextV2Meta::load_json(&ckpt.with_extension("meta.json")).expect("meta");
        let enc = ContextualTextEncoderV2::load_checkpoint(&meta.arch, &ckpt, &device).expect("ckpt");
        let tok = RealizerBpeTokenizer::load_json(&root.join("data/checkpoints/thought_realizer_bpe.json"))
            .expect("bpe");
        let rows = load_wic_dev_rows(&root.join("data/eval/wic")).expect("rows");
        let dedup = WicDedup::from_rows(&rows);
        let inv = WnSenseInventory::load(&root.join("data/cache/wordnet30")).expect("wn");
        let (tok_abtt, sent_abtt) = if meta.abtt_k > 0 {
            (
                abtt_pair(&meta.abtt_tok_mean, &meta.abtt_tok_pcs),
                abtt_pair(&meta.abtt_sent_mean, &meta.abtt_sent_pcs),
            )
        } else {
            (None, None)
        };
        let c = score_wic_v2_components(
            &enc,
            &tok,
            &inv,
            &dedup,
            &rows,
            meta.wic_mask_blend,
            meta.wic_bienc_beta,
            tok_abtt,
            sent_abtt,
            &device,
        )
        .expect("score");
        let py: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&dump).expect("dump")).expect("json");
        for key in ["ctx", "fine", "ss"] {
            let ours = match key {
                "ctx" => &c.ctx,
                "fine" => &c.fine,
                _ => &c.ss,
            };
            let theirs: Vec<f32> = py[key]
                .as_array()
                .expect("arr")
                .iter()
                .map(|v| v.as_f64().unwrap_or(0.0) as f32)
                .collect();
            let max_d = ours
                .iter()
                .zip(&theirs)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            println!("wic_v2 parity {key}: max_abs_diff={max_d:.6e}");
            assert!(max_d < 1e-3, "{key} parity max_abs_diff={max_d}");
        }
        let st = summarize_wic_v2(&c, &rows, &meta);
        println!(
            "wic_v2 Rust dev: acc={:.2}% (n={}, multi-lex n={}: {:.2}%, single-lex n={}: {:.2}%, predT={:.3})",
            st.accuracy * 100.0,
            st.total,
            st.multi_lex_pairs,
            st.multi_lex_accuracy * 100.0,
            st.total.saturating_sub(st.multi_lex_pairs),
            st.single_lex_accuracy * 100.0,
            st.predicted_true_rate
        );
        assert!((st.accuracy - 0.661442).abs() < 0.002, "acc mismatch: {}", st.accuracy);
    }

    /// Evaluates `/tmp/m146_s2v4/contextual_text_v2_512d.{nrfp32,meta.json}` purely in Rust
    /// with leak-free WiC-shaped internal calibration (`[plain]`, `[fine]`, `[full]`).
    #[test]
    #[ignore = "requires staged /tmp/m146_s2v4/contextual_text_v2_512d.{nrfp32,meta.json}"]
    fn eval_staged_v4c_supersense_wic_dev() {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let nrfp = std::path::Path::new("/tmp/m146_s2v4/contextual_text_v2_512d.nrfp32");
        let meta_p = std::path::Path::new("/tmp/m146_s2v4/contextual_text_v2_512d.meta.json");
        assert!(nrfp.is_file() && meta_p.is_file(), "missing /tmp/m146_s2v4 artifacts");

        let device = Device::flex();
        let meta = ContextualTextV2Meta::load_json(meta_p).expect("load meta");
        let enc = ContextualTextEncoderV2::new(&meta.arch, &device)
            .import_canonical_fp32(nrfp, &device)
            .expect("import NRFP32");
        println!(
            "NRFP32 import OK: variant={} params={} tok_head={}",
            meta.variant, meta.params, meta.arch.tok_head
        );

        let tok =
            RealizerBpeTokenizer::load_json(&root.join("data/checkpoints/thought_realizer_bpe.json"))
                .expect("bpe");
        let dev_rows = load_wic_dev_rows(&root.join("data/eval/wic")).expect("wic dev");
        let dedup = WicDedup::from_rows(&dev_rows);
        let inv = WnSenseInventory::load(&root.join("data/cache/wordnet30")).expect("wn");

        // Build deterministic leak-free WiC-shaped internal split from WN3.0 examples.
        let find_tok = |ex: &str, lem: &str| -> Option<(Vec<String>, usize)> {
            let toks: Vec<String> = ex.split_whitespace().map(str::to_string).collect();
            let pos = toks.iter().position(|t| {
                let c: String = t
                    .chars()
                    .filter(|ch| ch.is_ascii_alphabetic())
                    .collect::<String>()
                    .to_ascii_lowercase();
                c == lem
                    || (lem.len() >= 3
                        && c.starts_with(lem)
                        && matches!(
                            &c[lem.len()..],
                            "s" | "es" | "ed" | "d" | "ing"
                        ))
            })?;
            Some((toks, pos))
        };
        let related = |a: &str, b: &str| -> bool {
            let (Some(ra), Some(rb)) = (inv.synsets.get(a), inv.synsets.get(b)) else {
                return false;
            };
            ra.hypers.iter().any(|x| x == b)
                || ra.sims.iter().any(|x| x == b)
                || rb.hypers.iter().any(|x| x == a)
                || rb.sims.iter().any(|x| x == a)
        };
        let mut keys: Vec<(&String, &char)> = inv.cands.keys().map(|(l, p)| (l, p)).collect();
        keys.sort();
        let mut pos_l: Vec<WicV2Row> = Vec::new();
        let mut neg_l: Vec<WicV2Row> = Vec::new();
        type SynHit = (Vec<String>, usize, String);
        for (lem, &pcode) in keys {
            let sids = &inv.cands[&(lem.clone(), pcode)];
            let mut per_syn: Vec<(&str, Vec<SynHit>)> = Vec::new();
            for sid in sids {
                let Some(syn) = inv.synsets.get(sid) else {
                    continue;
                };
                let mut hits = Vec::new();
                for ex in &syn.examples {
                    if dedup.blocks(ex) {
                        continue;
                    }
                    if let Some((t, i)) = find_tok(ex, lem) {
                        hits.push((t, i, ex.clone()));
                    }
                }
                if !hits.is_empty() {
                    per_syn.push((sid.as_str(), hits));
                }
            }
            for (sid, hits) in &per_syn {
                if hits.len() >= 2 && pos_l.len() < 1200 {
                    let (t1, i1, s1) = &hits[0];
                    let (t2, i2, s2) = &hits[1];
                    pos_l.push(WicV2Row {
                        target: lem.clone(),
                        pos: pcode,
                        toks1: t1.clone(),
                        idx1: *i1,
                        toks2: t2.clone(),
                        idx2: *i2,
                        s1: s1.clone(),
                        s2: s2.clone(),
                        gold: true,
                    });
                    let _ = sid;
                }
            }
            if per_syn.len() >= 2 && neg_l.len() < 1200 {
                'neg: for a in 0..per_syn.len() {
                    for b in (a + 1)..per_syn.len() {
                        let (sa, ha) = &per_syn[a];
                        let (sb, hb) = &per_syn[b];
                        if inv.lexfn(sa) != inv.lexfn(sb) && !related(sa, sb) {
                            let (t1, i1, s1) = &ha[0];
                            let (t2, i2, s2) = &hb[0];
                            neg_l.push(WicV2Row {
                                target: lem.clone(),
                                pos: pcode,
                                toks1: t1.clone(),
                                idx1: *i1,
                                toks2: t2.clone(),
                                idx2: *i2,
                                s1: s1.clone(),
                                s2: s2.clone(),
                                gold: false,
                            });
                            break 'neg;
                        }
                    }
                }
            }
        }
        let n_bal = pos_l.len().min(neg_l.len()).min(450);
        let mut internal: Vec<WicV2Row> = Vec::with_capacity(n_bal * 2);
        internal.extend(pos_l.into_iter().take(n_bal));
        internal.extend(neg_l.into_iter().take(n_bal));
        println!(
            "Internal WiC-shaped leak-free split: n={} ({} pos / {} neg)",
            internal.len(),
            n_bal,
            n_bal
        );

        let best_thr = |scores: &[f32], rows: &[WicV2Row]| -> (f32, f32) {
            let mut sorted = scores.to_vec();
            sorted.sort_by(f32::total_cmp);
            let mut best_t = 0.5f32;
            let mut best_a = -1.0f32;
            for t in sorted.iter().step_by((sorted.len() / 120).max(1)) {
                let ok = rows
                    .iter()
                    .zip(scores)
                    .filter(|(r, s)| (**s >= *t) == r.gold)
                    .count() as f32
                    / rows.len().max(1) as f32;
                if ok > best_a {
                    best_a = ok;
                    best_t = *t;
                }
            }
            (best_t, best_a)
        };

        let mut best_plain = (-1.0f32, 0.0f32, 8.0f32, 0.5f32);
        let mut best_fine = (-1.0f32, 0.0f32, 8.0f32, 1.0f32, 0.0f32, 0.0f32, 0.5f32);
        let mut best_full = (-1.0f32, 0.0f32, 8.0f32, 0.0f32, 0.0f32, 1.0f32, 0.5f32);

        for mb in [0.0f32, 0.15, 0.25, 0.35] {
            for beta in [8.0f32, 10.0, 14.0, 20.0] {
                let ci = score_wic_v2_components(
                    &enc, &tok, &inv, &dedup, &internal, mb, beta, None, None, &device,
                )
                .expect("score internal");
                let (tp, ap) = best_thr(&ci.ctx, &internal);
                if ap > best_plain.0 {
                    best_plain = (ap, mb, beta, tp);
                }
                for wc_i in 0..=10 {
                    let wc = wc_i as f32 * 0.1;
                    for wf_i in 0..=(10 - wc_i) {
                        let wf = wf_i as f32 * 0.1;
                        let wl = (10 - wc_i - wf_i) as f32 * 0.1;
                        let s: Vec<f32> = (0..internal.len())
                            .map(|k| wc * ci.ctx[k] + wf * ci.fine[k] + wl * ci.ss[k])
                            .collect();
                        let (t, a) = best_thr(&s, &internal);
                        if wl <= 1e-6 {
                            if a > best_fine.0 {
                                best_fine = (a, mb, beta, wc, wf, wl, t);
                            }
                        } else if a > best_full.0 {
                            best_full = (a, mb, beta, wc, wf, wl, t);
                        }
                    }
                }
            }
        }

        let eval_cfg = |label: &str, a_int: f32, mb: f32, beta: f32, wc: f32, wf: f32, wl: f32, thr: f32| {
            let cd = score_wic_v2_components(
                &enc, &tok, &inv, &dedup, &dev_rows, mb, beta, None, None, &device,
            )
            .expect("score dev");
            let mut m = meta.clone();
            m.wic_mask_blend = mb;
            m.wic_bienc_beta = beta;
            m.wic_ctx_weight = wc;
            m.wic_sense_weight = wf;
            m.wic_lex_weight = wl;
            m.wic_same_threshold = thr;
            let st = summarize_wic_v2(&cd, &dev_rows, &m);
            let s_vec: Vec<f32> = (0..dev_rows.len())
                .map(|k| wc * cd.ctx[k] + wf * cd.fine[k] + wl * cd.ss[k])
                .collect();
            let (_, orc) = best_thr(&s_vec, &dev_rows);
            println!(
                "[{label:5}] int={:.2}% | WiC dev={:.2}% (n={}, multi-lex n={}: {:.2}%, single-lex: {:.2}%, orc={:.2}%, predT={:.3}) mb={mb:.2} beta={beta:.0} w=({wc:.1},{wf:.1},{wl:.1}) thr={thr:.3}",
                a_int * 100.0,
                st.accuracy * 100.0,
                st.total,
                st.multi_lex_pairs,
                st.multi_lex_accuracy * 100.0,
                st.single_lex_accuracy * 100.0,
                orc * 100.0,
                st.predicted_true_rate,
            );
        };
        eval_cfg("plain", best_plain.0, best_plain.1, best_plain.2, 1.0, 0.0, 0.0, best_plain.3);
        eval_cfg("fine", best_fine.0, best_fine.1, best_fine.2, best_fine.3, best_fine.4, best_fine.5, best_fine.6);
        eval_cfg("full", best_full.0, best_full.1, best_full.2, best_full.3, best_full.4, best_full.5, best_full.6);
    }
}
