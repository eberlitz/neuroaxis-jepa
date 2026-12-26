//! Pure-Rust DCT-anchored temporal resolution (`R-318`), morphological inflection normalization,
//! expected-answer-type (EAT) sharp extractive `ThoughtIR` span extraction (`R-317`, `R-320`),
//! and bi-temporal implicit workspace belief scanning (`R-314`, `R-319`, `R-301`).
//!
//! Zero dataset-specific vocabularies, zero LLM calls, zero panics outside `#[cfg(test)]`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::Path;

use neuroaxis_core::thought_ir::{
    AffectToneHint, ConceptUnfoldDefinition, ConceptUnfoldResolver, THOUGHT_IR_SCHEMA_VERSION,
    ThoughtIR, ThoughtNode, ThoughtSpeechAct, unfold_concept_for_listener,
};
use neuroaxis_core::{ConceptId, LanguageTag, SemanticRelationKind};
use neuroaxis_memory::AssociativeMemory;

// ---------------------------------------------------------------------------
// 1. Gregorian Calendar & DCT-Anchored Temporal Resolution (`R-318`)
// ---------------------------------------------------------------------------

const MONTH_NAMES: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CalendarDate {
    pub year: i32,
    pub month: u8,
    pub day: u8,
}

impl CalendarDate {
    pub fn new(year: i32, month: u8, day: u8) -> Option<Self> {
        if !(1..=12).contains(&month) || day < 1 {
            return None;
        }
        let max_d = days_in_month(year, month);
        if day > max_d {
            return None;
        }
        Some(Self { year, month, day })
    }

    /// Exact Howard Hinnant `days_from_civil` (days since 1970-01-01).
    pub fn days_from_civil(self) -> i64 {
        let y = self.year as i64 - i64::from(self.month <= 2);
        let era = if y >= 0 { y } else { y - 399 } / 400;
        let yoe = (y - era * 400) as u64;
        let m = self.month as u64;
        let d = self.day as u64;
        let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
        let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
        era * 146_097 + doe as i64 - 719_468
    }

    /// Exact Howard Hinnant `civil_from_days` (inverse of `days_from_civil`).
    pub fn civil_from_days(z: i64) -> Self {
        let z = z + 719_468;
        let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
        let doe = (z - era * 146_097) as u64;
        let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
        let y = yoe as i64 + era * 400;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let d = doy - (153 * mp + 2) / 5 + 1;
        let m = if mp < 10 { mp + 3 } else { mp - 9 };
        let year = (y + i64::from(m <= 2)) as i32;
        Self {
            year,
            month: m as u8,
            day: d as u8,
        }
    }

    /// Day of week: `0 = Sunday .. 6 = Saturday` (`1970-01-01` is `4 = Thursday`).
    pub fn weekday(self) -> u8 {
        let d = self.days_from_civil() + 4;
        d.rem_euclid(7) as u8
    }

    pub fn add_days(self, delta: i64) -> Self {
        Self::civil_from_days(self.days_from_civil() + delta)
    }

    pub fn add_months(self, delta: i32) -> Self {
        let total = self.year * 12 + (self.month as i32 - 1) + delta;
        let new_year = total.div_euclid(12);
        let new_month = (total.rem_euclid(12) + 1) as u8;
        let max_d = days_in_month(new_year, new_month);
        Self {
            year: new_year,
            month: new_month,
            day: self.day.min(max_d),
        }
    }

    pub fn format_dmy(self) -> String {
        let m = MONTH_NAMES
            .get((self.month.saturating_sub(1)) as usize)
            .copied()
            .unwrap_or("January");
        format!("{} {m} {}", self.day, self.year)
    }

    pub fn format_my(self) -> String {
        let m = MONTH_NAMES
            .get((self.month.saturating_sub(1)) as usize)
            .copied()
            .unwrap_or("January");
        format!("{m} {}", self.year)
    }

    pub fn format_year(self) -> String {
        self.year.to_string()
    }
}

fn is_leap_year(year: i32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

fn days_in_month(year: i32, month: u8) -> u8 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => 30,
    }
}

fn parse_month_name(tok: &str) -> Option<u8> {
    let lower = tok
        .trim_matches(|c: char| !c.is_alphabetic())
        .to_ascii_lowercase();
    match lower.as_str() {
        "jan" | "january" => Some(1),
        "feb" | "february" => Some(2),
        "mar" | "march" => Some(3),
        "apr" | "april" => Some(4),
        "may" => Some(5),
        "jun" | "june" => Some(6),
        "jul" | "july" => Some(7),
        "aug" | "august" => Some(8),
        "sep" | "sept" | "september" => Some(9),
        "oct" | "october" => Some(10),
        "nov" | "november" => Some(11),
        "dec" | "december" => Some(12),
        _ => None,
    }
}

fn parse_weekday_name(tok: &str) -> Option<u8> {
    let lower = tok
        .trim_matches(|c: char| !c.is_alphabetic())
        .to_ascii_lowercase();
    match lower.as_str() {
        "sun" | "sunday" => Some(0),
        "mon" | "monday" => Some(1),
        "tue" | "tues" | "tuesday" => Some(2),
        "wed" | "wednesday" => Some(3),
        "thu" | "thur" | "thurs" | "thursday" => Some(4),
        "fri" | "friday" => Some(5),
        "sat" | "saturday" => Some(6),
        _ => None,
    }
}

/// Parses digits and common English number words (`a`/`an` -> 1, `one`..`twenty`, `thirty`..`sixty`,
/// `couple` -> 2, `few` -> 3).
pub fn parse_spelled_number(tok: &str) -> Option<i64> {
    let clean = tok
        .trim_matches(|c: char| !c.is_alphanumeric() && c != '-')
        .to_ascii_lowercase();
    if let Ok(n) = clean.parse::<i64>() {
        return Some(n);
    }
    match clean.as_str() {
        "a" | "an" | "one" => Some(1),
        "two" | "couple" => Some(2),
        "three" | "few" => Some(3),
        "four" => Some(4),
        "five" => Some(5),
        "six" => Some(6),
        "seven" => Some(7),
        "eight" => Some(8),
        "nine" => Some(9),
        "ten" => Some(10),
        "eleven" => Some(11),
        "twelve" => Some(12),
        "thirteen" => Some(13),
        "fourteen" => Some(14),
        "fifteen" => Some(15),
        "sixteen" => Some(16),
        "seventeen" => Some(17),
        "eighteen" => Some(18),
        "nineteen" => Some(19),
        "twenty" => Some(20),
        "thirty" => Some(30),
        "forty" => Some(40),
        "fifty" => Some(50),
        "sixty" => Some(60),
        _ => {
            if let Some((tens_s, ones_s)) = clean.split_once('-') {
                let tens = match tens_s {
                    "twenty" => 20,
                    "thirty" => 30,
                    "forty" => 40,
                    "fifty" => 50,
                    "sixty" => 60,
                    _ => return None,
                };
                let ones = match ones_s {
                    "one" => 1,
                    "two" => 2,
                    "three" => 3,
                    "four" => 4,
                    "five" => 5,
                    "six" => 6,
                    "seven" => 7,
                    "eight" => 8,
                    "nine" => 9,
                    _ => return None,
                };
                Some(tens + ones)
            } else {
                None
            }
        }
    }
}

fn parse_day_digits(tok: &str) -> Option<u8> {
    let trimmed = tok.trim_matches(|c: char| !c.is_alphanumeric()).to_ascii_lowercase();
    let digits = trimmed
        .strip_suffix("st")
        .or_else(|| trimmed.strip_suffix("nd"))
        .or_else(|| trimmed.strip_suffix("rd"))
        .or_else(|| trimmed.strip_suffix("th"))
        .unwrap_or(&trimmed);
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let val = digits.parse::<u8>().ok()?;
    (1..=31).contains(&val).then_some(val)
}

fn parse_year_digits(tok: &str) -> Option<i32> {
    let digits = tok.trim_matches(|c: char| !c.is_ascii_digit());
    if digits.len() != 4 {
        return None;
    }
    let y = digits.parse::<i32>().ok()?;
    (1950..=2100).contains(&y).then_some(y)
}

/// Parses ISO `YYYY-MM-DD`, `YYYY/MM/DD`, `YYYY_MM_DD`, `DD Month[,] YYYY`, and `Month DD[,] YYYY`.
pub fn parse_calendar_date(text: &str) -> Option<CalendarDate> {
    // 1. Scan for ISO-style YYYY[-/_]MM[-/_]DD anywhere in `text`.
    let bytes = text.as_bytes();
    if bytes.len() >= 10 {
        for i in 0..=(bytes.len() - 10) {
            let sep1 = bytes[i + 4];
            let sep2 = bytes[i + 7];
            if !matches!(sep1, b'-' | b'/' | b'_') || sep1 != sep2 {
                continue;
            }
            let prev_ok = i == 0 || !bytes[i - 1].is_ascii_digit();
            let next_ok = i + 10 == bytes.len() || !bytes[i + 10].is_ascii_digit();
            if !prev_ok || !next_ok {
                continue;
            }
            let ys = &text[i..i + 4];
            let ms = &text[i + 5..i + 7];
            let ds = &text[i + 8..i + 10];
            if ys.bytes().all(|b| b.is_ascii_digit())
                && ms.bytes().all(|b| b.is_ascii_digit())
                && ds.bytes().all(|b| b.is_ascii_digit())
            {
                if let (Ok(y), Ok(m), Ok(d)) = (ys.parse::<i32>(), ms.parse::<u8>(), ds.parse::<u8>())
                {
                    if (1950..=2100).contains(&y) {
                        if let Some(cd) = CalendarDate::new(y, m, d) {
                            return Some(cd);
                        }
                    }
                }
            }
        }
    }

    // 2. Token-based `DD Month[,] YYYY` and `Month DD[,] YYYY`.
    let toks: Vec<&str> = text
        .split(|c: char| c.is_whitespace() || c == '[' || c == ']' || c == '(' || c == ')')
        .filter(|t| !t.is_empty())
        .collect();
    for w in toks.windows(3) {
        if let (Some(d), Some(m), Some(y)) = (
            parse_day_digits(w[0]),
            parse_month_name(w[1]),
            parse_year_digits(w[2]),
        ) {
            if let Some(cd) = CalendarDate::new(y, m, d) {
                return Some(cd);
            }
        }
        if let (Some(m), Some(d), Some(y)) = (
            parse_month_name(w[0]),
            parse_day_digits(w[1]),
            parse_year_digits(w[2]),
        ) {
            if let Some(cd) = CalendarDate::new(y, m, d) {
                return Some(cd);
            }
        }
    }
    None
}

enum ResolvedGranularity {
    Day(CalendarDate),
    Month(CalendarDate),
    Year(i32),
}

fn format_resolved_date(res: ResolvedGranularity, ql: &str) -> String {
    let asks_year = ql.contains("what year") || ql.contains("which year");
    let asks_month = ql.contains("what month") || ql.contains("which month");
    match res {
        ResolvedGranularity::Year(y) => y.to_string(),
        ResolvedGranularity::Month(cd) => {
            if asks_year {
                cd.format_year()
            } else {
                cd.format_my()
            }
        }
        ResolvedGranularity::Day(cd) => {
            if asks_year {
                cd.format_year()
            } else if asks_month {
                cd.format_my()
            } else {
                cd.format_dmy()
            }
        }
    }
}

fn extract_explicit_date_in_text(text: &str, ql: &str) -> Option<ResolvedGranularity> {
    if let Some(cd) = parse_calendar_date(text) {
        return Some(ResolvedGranularity::Day(cd));
    }
    let toks: Vec<&str> = text.split_whitespace().collect();
    for w in toks.windows(2) {
        if let (Some(m), Some(y)) = (parse_month_name(w[0]), parse_year_digits(w[1])) {
            if let Some(cd) = CalendarDate::new(y, m, 1) {
                return Some(ResolvedGranularity::Month(cd));
            }
        }
    }
    if ql.contains("what year") || ql.contains("which year") {
        for t in &toks {
            if let Some(y) = parse_year_digits(t) {
                return Some(ResolvedGranularity::Year(y));
            }
        }
    }
    for w in toks.windows(2) {
        let p = w[0]
            .trim_matches(|c: char| !c.is_alphabetic())
            .to_ascii_lowercase();
        if matches!(p.as_str(), "in" | "since" | "during" | "by" | "from") {
            if let Some(y) = parse_year_digits(w[1]) {
                return Some(ResolvedGranularity::Year(y));
            }
        }
    }
    None
}

fn resolve_relative_expr(text: &str, doc_date: CalendarDate, ql: &str) -> Option<ResolvedGranularity> {
    let words: Vec<String> = text
        .split_whitespace()
        .map(|w| {
            w.trim_matches(|c: char| !c.is_alphanumeric() && c != '-')
                .to_ascii_lowercase()
        })
        .filter(|w| !w.is_empty())
        .collect();
    if words.is_empty() {
        return None;
    }

    // Check multi-word anchored patterns first (most specific to least specific).
    for i in 0..words.len() {
        let w0 = words[i].as_str();
        let w1 = words.get(i + 1).map(String::as_str).unwrap_or("");
        let w2 = words.get(i + 2).map(String::as_str).unwrap_or("");
        let w3 = words.get(i + 3).map(String::as_str).unwrap_or("");

        // "a couple of days/weeks/months/years ago"
        if w0 == "couple" && w1 == "of" && w3 == "ago" {
            match w2 {
                "days" | "day" => return Some(ResolvedGranularity::Day(doc_date.add_days(-2))),
                "weeks" | "week" => return Some(ResolvedGranularity::Day(doc_date.add_days(-14))),
                "months" | "month" => return Some(ResolvedGranularity::Month(doc_date.add_months(-2))),
                "years" | "year" => return Some(ResolvedGranularity::Year(doc_date.year - 2)),
                _ => {}
            }
        }
        // "<N> days/weeks/months/years ago"
        if w2 == "ago" {
            if let Some(n) = parse_spelled_number(w0) {
                match w1 {
                    "day" | "days" => return Some(ResolvedGranularity::Day(doc_date.add_days(-n))),
                    "week" | "weeks" => {
                        return Some(ResolvedGranularity::Day(doc_date.add_days(-7 * n)));
                    }
                    "month" | "months" => {
                        return Some(ResolvedGranularity::Month(doc_date.add_months(-(n as i32))));
                    }
                    "year" | "years" => {
                        return Some(ResolvedGranularity::Year(doc_date.year - n as i32));
                    }
                    _ => {}
                }
            }
        }
        // "in <N> days/weeks/months/years" or "<N> days later"
        if w0 == "in" {
            if let Some(n) = parse_spelled_number(w1) {
                match w2 {
                    "day" | "days" => return Some(ResolvedGranularity::Day(doc_date.add_days(n))),
                    "week" | "weeks" => {
                        return Some(ResolvedGranularity::Day(doc_date.add_days(7 * n)));
                    }
                    "month" | "months" => {
                        return Some(ResolvedGranularity::Month(doc_date.add_months(n as i32)));
                    }
                    "year" | "years" => {
                        return Some(ResolvedGranularity::Year(doc_date.year + n as i32));
                    }
                    _ => {}
                }
            }
        }
        if w2 == "later" {
            if let Some(n) = parse_spelled_number(w0) {
                if matches!(w1, "day" | "days") {
                    return Some(ResolvedGranularity::Day(doc_date.add_days(n)));
                }
            }
        }
        if w0 == "the" && w1 == "day" && w2 == "before" {
            return Some(ResolvedGranularity::Day(doc_date.add_days(-1)));
        }
        if w0 == "the" && w1 == "next" && w2 == "day" {
            return Some(ResolvedGranularity::Day(doc_date.add_days(1)));
        }
        if w0 == "the" && w1 == "week" && w2 == "before" {
            return Some(ResolvedGranularity::Day(doc_date.add_days(-7)));
        }
        if w0 == "this" && w1 == "past" {
            if let Some(target_wd) = parse_weekday_name(w2) {
                let cur_wd = doc_date.weekday();
                let mut diff = (cur_wd as i64 - target_wd as i64).rem_euclid(7);
                if diff == 0 {
                    diff = 7;
                }
                return Some(ResolvedGranularity::Day(doc_date.add_days(-diff)));
            }
        }
        if w0 == "last" {
            if let Some(target_wd) = parse_weekday_name(w1) {
                let cur_wd = doc_date.weekday();
                let mut diff = (cur_wd as i64 - target_wd as i64).rem_euclid(7);
                if diff == 0 {
                    diff = 7;
                }
                return Some(ResolvedGranularity::Day(doc_date.add_days(-diff)));
            }
            match w1 {
                "week" => return Some(ResolvedGranularity::Day(doc_date.add_days(-7))),
                "month" => return Some(ResolvedGranularity::Month(doc_date.add_months(-1))),
                "year" => return Some(ResolvedGranularity::Year(doc_date.year - 1)),
                "weekend" => {
                    let cur_wd = doc_date.weekday();
                    let mut diff = (cur_wd as i64 - 6).rem_euclid(7);
                    if diff == 0 {
                        diff = 7;
                    }
                    return Some(ResolvedGranularity::Day(doc_date.add_days(-diff)));
                }
                _ => {}
            }
        }
        if w0 == "next" {
            if let Some(target_wd) = parse_weekday_name(w1) {
                let cur_wd = doc_date.weekday();
                let mut diff = (target_wd as i64 - cur_wd as i64).rem_euclid(7);
                if diff == 0 {
                    diff = 7;
                }
                return Some(ResolvedGranularity::Day(doc_date.add_days(diff)));
            }
            match w1 {
                "week" => return Some(ResolvedGranularity::Day(doc_date.add_days(7))),
                "month" => return Some(ResolvedGranularity::Month(doc_date.add_months(1))),
                "year" => return Some(ResolvedGranularity::Year(doc_date.year + 1)),
                _ => {}
            }
        }
        if w0 == "this" {
            match w1 {
                "weekend" => {
                    let cur_wd = doc_date.weekday();
                    let diff = (cur_wd as i64 - 6).rem_euclid(7);
                    return Some(ResolvedGranularity::Day(doc_date.add_days(-diff)));
                }
                "year" => return Some(ResolvedGranularity::Year(doc_date.year)),
                "morning" | "afternoon" | "evening" => {
                    return Some(ResolvedGranularity::Day(doc_date));
                }
                _ => {}
            }
        }
        if w0 == "earlier" && w1 == "today" {
            return Some(ResolvedGranularity::Day(doc_date));
        }
        if w0 == "on" {
            if let Some(target_wd) = parse_weekday_name(w1) {
                let cur_wd = doc_date.weekday();
                let mut diff = (cur_wd as i64 - target_wd as i64).rem_euclid(7);
                if diff == 0 {
                    diff = 7;
                }
                return Some(ResolvedGranularity::Day(doc_date.add_days(-diff)));
            }
        }
        if w0 == "in" {
            if let Some(mo) = parse_month_name(w1) {
                let past_q = ql.starts_with("when did")
                    || ql.contains("when was")
                    || ql.contains("last ");
                let y = if past_q && mo > doc_date.month {
                    doc_date.year - 1
                } else {
                    doc_date.year
                };
                if let Some(cd) = CalendarDate::new(y, mo, 1) {
                    return Some(ResolvedGranularity::Month(cd));
                }
            }
        }
        match w0 {
            "yesterday" => return Some(ResolvedGranularity::Day(doc_date.add_days(-1))),
            "tomorrow" => return Some(ResolvedGranularity::Day(doc_date.add_days(1))),
            "today" | "tonight" => return Some(ResolvedGranularity::Day(doc_date)),
            _ => {}
        }
    }
    None
}

fn resolved_to_calendar_date(res: &ResolvedGranularity) -> CalendarDate {
    match *res {
        ResolvedGranularity::Day(cd) => cd,
        ResolvedGranularity::Month(cd) => cd,
        ResolvedGranularity::Year(y) => CalendarDate {
            year: y,
            month: 1,
            day: 1,
        },
    }
}

/// Resolves an explicit or DCT-anchored relative temporal answer from `clause` (falling back to
/// `full_turn_body` for relative cues, and finally `doc_date` when known).
pub fn resolve_temporal_answer(
    clause: &str,
    full_turn_body: &str,
    doc_date: Option<CalendarDate>,
    question: &str,
    question_date: Option<CalendarDate>,
) -> Option<String> {
    let ql = question.to_ascii_lowercase();
    let asks_how_many_ago = ql.contains("how many days ago")
        || ql.contains("how many weeks ago")
        || ql.contains("how many months ago");

    let resolved = extract_explicit_date_in_text(clause, &ql)
        .or_else(|| doc_date.and_then(|dd| resolve_relative_expr(clause, dd, &ql)))
        .or_else(|| doc_date.and_then(|dd| resolve_relative_expr(full_turn_body, dd, &ql)))
        .or_else(|| doc_date.map(ResolvedGranularity::Day));

    let res = resolved?;
    if asks_how_many_ago {
        if let Some(qd) = question_date {
            let ev_d = resolved_to_calendar_date(&res);
            let diff_days = (qd.days_from_civil() - ev_d.days_from_civil()).abs();
            if ql.contains("how many weeks ago") {
                return Some(format!("{} weeks ago", (diff_days + 3) / 7));
            } else if ql.contains("how many months ago") {
                return Some(format!("{} months ago", (diff_days + 15) / 30));
            } else {
                return Some(format!("{diff_days} days ago"));
            }
        }
    }
    Some(format_resolved_date(res, &ql))
}

// ---------------------------------------------------------------------------
// 2. Morphological Inflection Normalizer (`stem_en_lite`)
// ---------------------------------------------------------------------------

fn is_consonant(b: u8) -> bool {
    matches!(
        b,
        b'b' | b'c'
            | b'd'
            | b'f'
            | b'g'
            | b'h'
            | b'j'
            | b'k'
            | b'l'
            | b'm'
            | b'n'
            | b'p'
            | b'q'
            | b'r'
            | b's'
            | b't'
            | b'v'
            | b'w'
            | b'x'
            | b'y'
            | b'z'
    )
}

fn strip_trailing_silent_e(s: &str) -> String {
    let bytes = s.as_bytes();
    if bytes.len() >= 4
        && bytes[bytes.len() - 1] == b'e'
        && is_consonant(bytes[bytes.len() - 2])
        && !s.ends_with("ee")
        && !s.ends_with("ie")
        && !s.ends_with("oe")
        && !s.ends_with("ye")
    {
        s[..s.len() - 1].to_string()
    } else {
        s.to_string()
    }
}

fn undouble_consonant(s: &str) -> String {
    let bytes = s.as_bytes();
    if bytes.len() >= 4 {
        let last = bytes[bytes.len() - 1];
        let prev = bytes[bytes.len() - 2];
        if last == prev && is_consonant(last) && !matches!(last, b'l' | b's' | b'z' | b'f') {
            return s[..s.len() - 1].to_string();
        }
    }
    s.to_string()
}

/// Lightweight, deterministic English inflection normalizer (plurals, `-ed`, `-ing`, canonical `-e`).
/// Leaves numbers and tokens shorter than 4 chars untouched.
pub fn stem_en_lite(tok: &str) -> String {
    if tok.len() < 4 || !tok.bytes().all(|b| b.is_ascii_alphabetic()) {
        return tok.to_string();
    }
    let lower = tok.to_ascii_lowercase();
    let mut s = lower.as_str();
    let owned: String;

    if s.len() >= 5 && s.ends_with("ies") {
        owned = format!("{}y", &s[..s.len() - 3]);
        s = &owned;
    } else if s.len() >= 5
        && (s.ends_with("sses")
            || s.ends_with("shes")
            || s.ends_with("ches")
            || s.ends_with("xes")
            || s.ends_with("zes"))
    {
        owned = s[..s.len() - 2].to_string();
        s = &owned;
    } else if s.len() >= 4
        && s.ends_with('s')
        && !s.ends_with("ss")
        && !s.ends_with("us")
        && !s.ends_with("is")
    {
        owned = s[..s.len() - 1].to_string();
        s = &owned;
    }

    if s.len() >= 5 && s.ends_with("ied") {
        return format!("{}y", &s[..s.len() - 3]);
    }
    if s.len() >= 5 && s.ends_with("ing") {
        let base = &s[..s.len() - 3];
        if base.len() >= 3 {
            let undoubled = undouble_consonant(base);
            return strip_trailing_silent_e(&undoubled);
        }
    }
    if s.len() >= 5 && s.ends_with("ed") {
        let base = &s[..s.len() - 2];
        if base.len() >= 3 {
            let undoubled = undouble_consonant(base);
            return strip_trailing_silent_e(&undoubled);
        }
    }
    strip_trailing_silent_e(s)
}

fn is_qa_stopword(tok: &str) -> bool {
    matches!(
        tok,
        "the" | "and" | "for" | "are" | "but" | "not" | "you" | "all" | "any" | "can" | "had"
            | "her" | "was" | "one" | "our" | "out" | "day" | "get" | "has" | "him" | "his"
            | "how" | "its" | "may" | "new" | "now" | "old" | "see" | "two" | "who" | "boy"
            | "did" | "she" | "use" | "way" | "many" | "then" | "them" | "these" | "some"
            | "would" | "make" | "like" | "time" | "just" | "know" | "take" | "into" | "your"
            | "good" | "could" | "other" | "than" | "that" | "this" | "with" | "have" | "from"
            | "they" | "will" | "what" | "when" | "where" | "which" | "while" | "about" | "after"
            | "also" | "been" | "before" | "being" | "both" | "does" | "doing" | "each" | "even"
            | "here" | "last" | "more" | "most" | "much" | "need" | "only" | "over" | "said"
            | "same" | "such" | "tell" | "their" | "there" | "very" | "were" | "give" | "gave"
            | "going" | "want" | "think" | "really" | "actually" | "something" | "anything"
            | "ever" | "again" | "still" | "back" | "made" | "well" | "sure" | "yeah" | "okay"
            | "thanks" | "thank" | "please" | "user" | "assistant" | "say" | "says" | "told"
            | "ask" | "asked" | "mention" | "mentioned" | "remember"
    )
}

/// Tokenizes and applies `stem_en_lite`, keeping alphanumeric digits and content words (`len >= 3`).
pub fn extract_stemmed_tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let flush = |buf: &mut String, dst: &mut Vec<String>| {
        if !buf.is_empty() {
            if buf.len() >= 2 && !is_qa_stopword(buf) {
                let is_num = buf.bytes().all(|b| b.is_ascii_digit());
                if is_num || buf.len() >= 3 {
                    dst.push(stem_en_lite(buf));
                }
            }
            buf.clear();
        }
    };
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                cur.push(lc);
            }
        } else {
            flush(&mut cur, &mut out);
        }
    }
    flush(&mut cur, &mut out);
    out
}

// ---------------------------------------------------------------------------
// 3. Expected-Answer-Type (EAT) Sharp Extractive ThoughtIR Span Extractor (`R-317`, `R-320`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuestionAnswerType {
    TemporalDate,
    DurationOrQuantity,
    Location,
    PersonOrOrg,
    ChoiceOrYesNo,
    EntityOrNominal,
}

/// Lightweight interrogative classifier based purely on English question syntax (`R-317`).
pub fn classify_question_eat(question: &str) -> QuestionAnswerType {
    let ql = question.trim().to_ascii_lowercase();
    if ql.starts_with("when ")
        || ql.contains("what date")
        || ql.contains("which date")
        || ql.contains("what year")
        || ql.contains("which year")
        || ql.contains("what month")
        || ql.contains("which month")
        || ql.contains("what day ")
        || ql.contains("how many days ago")
        || ql.contains("how many weeks ago")
        || ql.contains("how many months ago")
    {
        return QuestionAnswerType::TemporalDate;
    }
    if ql.starts_with("how long")
        || ql.starts_with("how many")
        || ql.starts_with("how much")
        || ql.starts_with("how old")
        || ql.starts_with("how far")
        || ql.starts_with("how often")
        || ql.contains("what price")
        || ql.contains("what cost")
        || ql.contains("what percentage")
    {
        return QuestionAnswerType::DurationOrQuantity;
    }
    if ql.starts_with("where ")
        || ql.contains("which city")
        || ql.contains("what city")
        || ql.contains("which country")
        || ql.contains("what country")
        || ql.contains("which state")
        || ql.contains("what state")
        || ql.contains("which place")
        || ql.contains("what place")
        || ql.contains("which store")
        || ql.contains("what store")
        || ql.contains("which shop")
        || ql.contains("which restaurant")
        || ql.contains("what restaurant")
        || ql.contains("which venue")
        || ql.contains("which hotel")
        || ql.contains("which park")
    {
        return QuestionAnswerType::Location;
    }
    if ql.starts_with("who ") || ql.starts_with("whose ") || ql.starts_with("whom ") {
        return QuestionAnswerType::PersonOrOrg;
    }
    let first = ql.split_whitespace().next().unwrap_or("");
    if matches!(
        first,
        "did" | "does" | "do" | "is" | "are" | "was" | "were" | "has" | "have" | "can" | "would"
    ) {
        return QuestionAnswerType::ChoiceOrYesNo;
    }
    QuestionAnswerType::EntityOrNominal
}

pub struct GroundedEvidenceTurn<'a> {
    pub text: &'a str,
    pub doc_date: Option<CalendarDate>,
    pub speaker: Option<&'a str>,
    pub is_user: bool,
    pub rank_score: f32,
}

struct ReadOnlyMemResolver<'a> {
    mem: &'a AssociativeMemory,
}

impl ConceptUnfoldResolver for ReadOnlyMemResolver<'_> {
    fn listener_known_surface(
        &self,
        id: ConceptId,
        lang: &LanguageTag,
        _listener_id: Option<ConceptId>,
    ) -> Option<String> {
        let lbl = self.mem.label_for(id, lang);
        (!lbl.is_empty() && !lbl.starts_with("unnamed") && !lbl.starts_with("concept_"))
            .then_some(lbl)
    }

    fn concept_definition(
        &self,
        _id: ConceptId,
        _lang: &LanguageTag,
    ) -> Option<ConceptUnfoldDefinition> {
        None
    }
}

fn strip_header_with_date(turn: &str) -> (Option<CalendarDate>, Option<&str>, &str) {
    let trimmed = turn.trim();
    let (doc_date, rest) = if let Some(after_open) = trimmed.strip_prefix('[') {
        if let Some(close) = after_open.find(']') {
            let raw_date = after_open[..close].trim();
            let cd = parse_calendar_date(raw_date);
            (cd, after_open[close + 1..].trim_start())
        } else {
            (None, trimmed)
        }
    } else {
        (None, trimmed)
    };
    let (spk, body) = if let Some(colon) = rest.find(':') {
        let prefix = rest[..colon].trim();
        let word_count = prefix.split_whitespace().count();
        if !prefix.is_empty()
            && word_count <= 3
            && prefix
                .chars()
                .all(|c| c.is_alphanumeric() || c.is_whitespace() || c == '\'' || c == '-')
        {
            (Some(prefix), rest[colon + 1..].trim_start())
        } else {
            (None, rest)
        }
    } else {
        (None, rest)
    };
    (doc_date, spk, body)
}

fn split_discourse_clauses(text: &str) -> Vec<&str> {
    let mut primary = Vec::new();
    let mut start = 0usize;
    for (i, ch) in text.char_indices() {
        if matches!(ch, '.' | '!' | '?' | '\n' | ';') {
            let seg = text[start..i].trim();
            if seg.chars().count() >= 6 {
                primary.push(seg);
            }
            start = i + ch.len_utf8();
        }
    }
    let tail = text[start..].trim();
    if tail.chars().count() >= 6 {
        primary.push(tail);
    }
    if primary.is_empty() && !text.trim().is_empty() {
        primary.push(text.trim());
    }

    // Also expose sub-clauses split on subordinate discourse markers without losing the full sentence.
    let mut out = primary.clone();
    const MARKERS: [&str; 7] = [
        ", which ",
        ", because ",
        ", since ",
        ", while ",
        ", although ",
        " - ",
        " — ",
    ];
    for seg in primary {
        for m in MARKERS {
            if let Some(pos) = seg.find(m) {
                let left = seg[..pos].trim();
                let right = seg[pos + m.len()..].trim();
                if left.split_whitespace().count() >= 3 {
                    out.push(left);
                }
                if right.split_whitespace().count() >= 3 {
                    out.push(right);
                }
            }
        }
    }
    out
}

fn is_sentence_leadin_word(w: &str) -> bool {
    let c = w
        .trim_matches(|ch: char| !ch.is_alphanumeric() && ch != '\'')
        .to_ascii_lowercase();
    matches!(
        c.as_str(),
        "yeah" | "yes" | "no" | "well" | "actually" | "oh" | "hey" | "hi" | "sure" | "okay"
            | "so" | "and" | "but" | "i've" | "i'm" | "i'd" | "i'll" | "i"
    )
}

fn clean_span_edges(raw: &str) -> String {
    let mut words: Vec<&str> = raw.split_whitespace().collect();
    while let Some(&first) = words.first() {
        let low = first
            .trim_matches(|c: char| !c.is_alphanumeric() && c != '\'')
            .to_ascii_lowercase();
        if matches!(
            low.as_str(),
            "a" | "an" | "the" | "at" | "in" | "to" | "of" | "for" | "with" | "on" | "by"
                | "from" | "yeah" | "yes" | "no" | "well" | "actually" | "oh" | "and" | "but"
                | "is" | "was" | "are" | "were" | "been" | "that" | "which" | "who"
        ) {
            words.remove(0);
        } else {
            break;
        }
    }
    while let Some(&last) = words.last() {
        let low = last
            .trim_matches(|c: char| !c.is_alphanumeric() && c != '\'')
            .to_ascii_lowercase();
        if matches!(
            low.as_str(),
            "and" | "or" | "but" | "the" | "a" | "an" | "to" | "in" | "at" | "of" | "for"
                | "with" | "that" | "which" | "because" | "since" | "so" | "while" | "when"
        ) {
            words.pop();
        } else {
            break;
        }
    }
    words
        .join(" ")
        .trim_matches(|c: char| matches!(c, ',' | '.' | ';' | ':' | '!' | '?' | '"' | '\'' | '(' | ')'))
        .trim()
        .to_string()
}

fn is_clause_boundary_word(lower: &str) -> bool {
    matches!(
        lower,
        "and" | "but" | "which" | "that" | "because" | "since" | "while" | "when" | "where"
            | "for" | "with" | "so" | "on" | "by" | "although" | "though" | "after" | "before"
            | "until" | "unless" | "to" | "from"
    )
}

fn is_proper_cap_token(tok: &str, idx: usize) -> bool {
    let cleaned = tok.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'' && c != '-');
    let mut chars = cleaned.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !first.is_ascii_uppercase() {
        return false;
    }
    let low = cleaned.to_ascii_lowercase();
    if low.len() <= 2
        && matches!(
            low.as_str(),
            "i" | "a" | "an" | "as" | "at" | "be" | "by" | "do" | "go" | "he" | "if" | "in"
                | "is" | "it" | "me" | "my" | "no" | "of" | "oh" | "ok" | "on" | "or" | "so"
                | "to" | "up" | "us" | "we"
        )
    {
        return false;
    }
    if low.starts_with("i'") {
        return false;
    }
    if parse_weekday_name(&low).is_some() || parse_month_name(&low).is_some() {
        return false;
    }
    if idx == 0 && (is_qa_stopword(&low) || is_sentence_leadin_word(&low)) {
        return false;
    }
    cleaned.len() >= 2
}

fn find_anchor_positions(words: &[&str], q_stems: &HashSet<String>) -> Vec<usize> {
    let mut hits = Vec::new();
    for (i, w) in words.iter().enumerate() {
        let low = w
            .trim_matches(|c: char| !c.is_alphanumeric())
            .to_ascii_lowercase();
        if low.len() >= 2 && !is_qa_stopword(&low) && q_stems.contains(&stem_en_lite(&low)) {
            hits.push(i);
        }
    }
    hits
}

fn min_dist_to_anchor(pos: usize, anchors: &[usize]) -> usize {
    anchors
        .iter()
        .map(|&a| pos.abs_diff(a))
        .min()
        .unwrap_or(pos)
}

fn extract_quoted_spans(clause: &str) -> Vec<(usize, String)> {
    let mut spans = Vec::new();
    let mut in_q = false;
    let mut start = 0usize;
    let mut word_idx = 0usize;
    let mut q_word_idx = 0usize;
    let mut prev_ws = true;
    for (i, ch) in clause.char_indices() {
        if ch.is_whitespace() {
            prev_ws = true;
        } else {
            if prev_ws {
                word_idx += 1;
            }
            prev_ws = false;
        }
        if ch == '"' {
            if !in_q {
                in_q = true;
                start = i + 1;
                q_word_idx = word_idx.saturating_sub(1);
            } else {
                let inner = clause[start..i].trim();
                let wc = inner.split_whitespace().count();
                if (1..=6).contains(&wc) {
                    spans.push((q_word_idx, inner.to_string()));
                }
                in_q = false;
            }
        }
    }
    spans
}

fn extract_proper_noun_spans(
    words: &[&str],
    q_stems: &HashSet<String>,
    skip_words: &HashSet<String>,
) -> Vec<(usize, String, bool)> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < words.len() {
        let cleaned = words[i].trim_matches(|c: char| !c.is_alphanumeric() && c != '\'' && c != '-');
        let low = cleaned.to_ascii_lowercase();
        if is_proper_cap_token(words[i], i) && !skip_words.contains(&low) {
            let start = i;
            let mut end = i + 1;
            let mut has_novel = !q_stems.contains(&stem_en_lite(&low));
            while end < words.len() && end - start < 5 {
                let nxt = words[end];
                let nxt_clean = nxt.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'' && c != '-');
                let nxt_low = nxt_clean.to_ascii_lowercase();
                if words[end - 1].ends_with([',', '.', ';', ':', '!', '?']) {
                    break;
                }
                if is_proper_cap_token(nxt, end) && !skip_words.contains(&nxt_low) {
                    if !q_stems.contains(&stem_en_lite(&nxt_low)) {
                        has_novel = true;
                    }
                    end += 1;
                } else {
                    break;
                }
            }
            let span = words[start..end]
                .join(" ")
                .trim_matches(|c: char| matches!(c, ',' | '.' | ';' | ':' | '!' | '?' | '"' | '(' | ')'))
                .to_string();
            if !span.is_empty() {
                out.push((start, span, has_novel));
            }
            i = end;
        } else {
            i += 1;
        }
    }
    out
}

fn is_unit_or_rate_word(low: &str) -> bool {
    matches!(
        low,
        "minute" | "minutes" | "min" | "mins" | "hour" | "hours" | "hr" | "hrs" | "day" | "days"
            | "week" | "weeks" | "month" | "months" | "year" | "years" | "second" | "seconds"
            | "mile" | "miles" | "km" | "kilometer" | "kilometers" | "meter" | "meters" | "feet"
            | "foot" | "inch" | "inches" | "pound" | "pounds" | "lb" | "lbs" | "kg" | "gram"
            | "grams" | "oz" | "dollar" | "dollars" | "buck" | "bucks" | "percent" | "times"
            | "time" | "each" | "way" | "per" | "a" | "twice" | "once" | "cup" | "cups"
            | "bottle" | "bottles" | "book" | "books" | "episode" | "episodes" | "page" | "pages"
            | "step" | "steps" | "calorie" | "calories" | "degree" | "degrees"
    )
}

fn extract_duration_or_quantity_span(words: &[&str], anchors: &[usize]) -> Option<String> {
    let mut best: Option<(i32, String)> = None;
    for i in 0..words.len() {
        let raw = words[i];
        let clean = raw.trim_matches(|c: char| !c.is_alphanumeric() && c != '$' && c != '%' && c != '.');
        let low = clean.to_ascii_lowercase();
        let has_digit = clean.bytes().any(|b| b.is_ascii_digit());
        let is_spelled = !matches!(low.as_str(), "a" | "an" | "one") && parse_spelled_number(&low).is_some();
        let is_freq = matches!(low.as_str(), "once" | "twice" | "daily" | "weekly" | "monthly");
        if !has_digit && !is_spelled && !is_freq {
            continue;
        }
        // Skip bare 4-digit calendar years for duration/quantity unless explicitly accompanied by units.
        if clean.len() == 4 && clean.bytes().all(|b| b.is_ascii_digit()) {
            if let Ok(y) = clean.parse::<i32>() {
                if (1950..=2100).contains(&y) {
                    continue;
                }
            }
        }
        let mut end = i + 1;
        while end < words.len() && end - i < 5 {
            if words[end - 1].ends_with([',', '.', ';', ':', '!', '?']) {
                break;
            }
            let nw = words[end]
                .trim_matches(|c: char| !c.is_alphanumeric() && c != '$')
                .to_ascii_lowercase();
            if is_unit_or_rate_word(&nw)
                || (nw == "a" && end + 1 < words.len())
                || nw.bytes().any(|b| b.is_ascii_digit())
            {
                end += 1;
            } else {
                break;
            }
        }
        let span = words[i..end]
            .join(" ")
            .trim_matches(|c: char| matches!(c, ',' | '.' | ';' | ':' | '!' | '?' | '"' | '(' | ')'))
            .trim()
            .to_string();
        if span.is_empty() {
            continue;
        }
        let dist = min_dist_to_anchor(i, anchors) as i32;
        let len_bonus = (end - i).min(4) as i32 * 2;
        let digit_bonus = if has_digit { 4 } else { 1 };
        let money_bonus = if raw.contains('$') || raw.contains('%') { 3 } else { 0 };
        let sc = digit_bonus + len_bonus + money_bonus - dist;
        if best.as_ref().is_none_or(|&(bsc, _)| sc > bsc) {
            best = Some((sc, span));
        }
    }
    best.map(|(_, s)| s)
}

fn extract_location_span(
    words: &[&str],
    anchors: &[usize],
    q_stems: &HashSet<String>,
) -> Option<String> {
    let mut best: Option<(i32, String)> = None;
    for i in 0..words.len() {
        let low = words[i]
            .trim_matches(|c: char| !c.is_alphanumeric())
            .to_ascii_lowercase();
        let is_loc_prep = matches!(low.as_str(), "at" | "in" | "to" | "from" | "near" | "inside");
        let is_loc_verb = matches!(low.as_str(), "visited" | "visit");
        if !is_loc_prep && !is_loc_verb {
            continue;
        }
        let mut start = i + 1;
        while start < words.len()
            && matches!(
                words[start]
                    .trim_matches(|c: char| !c.is_alphanumeric())
                    .to_ascii_lowercase()
                    .as_str(),
                "a" | "an" | "the" | "my" | "our"
            )
        {
            start += 1;
        }
        if start >= words.len() {
            continue;
        }
        let mut end = start;
        let mut has_cap = false;
        let mut has_novel = false;
        while end < words.len() && end - start < 5 {
            if end > start && words[end - 1].ends_with([',', '.', ';', ':', '!', '?']) {
                break;
            }
            let nw = words[end]
                .trim_matches(|c: char| !c.is_alphanumeric() && c != '\'' && c != '-')
                .to_ascii_lowercase();
            if nw.is_empty() || (end > start && is_clause_boundary_word(&nw)) {
                break;
            }
            if is_proper_cap_token(words[end], end) {
                has_cap = true;
            }
            if !is_qa_stopword(&nw) && !q_stems.contains(&stem_en_lite(&nw)) {
                has_novel = true;
            }
            end += 1;
        }
        if end == start || !has_novel {
            continue;
        }
        let cand = clean_span_edges(&words[start..end].join(" "));
        if cand.is_empty() {
            continue;
        }
        let dist = min_dist_to_anchor(i, anchors) as i32;
        let sc = (if has_cap { 8 } else { 3 }) - dist;
        if best.as_ref().is_none_or(|&(bsc, _)| sc > bsc) {
            best = Some((sc, cand));
        }
    }
    best.map(|(_, s)| s)
}

fn extract_tight_novel_window(words: &[&str], anchors: &[usize], q_stems: &HashSet<String>) -> String {
    let mut trimmed = words;
    while let Some(&first) = trimmed.first() {
        if is_sentence_leadin_word(first) {
            trimmed = &trimmed[1..];
        } else {
            break;
        }
    }
    if trimmed.is_empty() {
        trimmed = words;
    }
    const WIN: usize = 6;
    if trimmed.len() <= WIN {
        let s = clean_span_edges(&trimmed.join(" "));
        return if s.is_empty() { trimmed.join(" ") } else { s };
    }
    let mut best_start = 0usize;
    let mut best_sc = f32::NEG_INFINITY;
    let offset = words.len() - trimmed.len();
    for start in 0..=(trimmed.len() - WIN) {
        let mut sc = 0.0f32;
        for (k, w) in trimmed[start..start + WIN].iter().enumerate() {
            let low = w
                .trim_matches(|c: char| !c.is_alphanumeric())
                .to_ascii_lowercase();
            let stem = stem_en_lite(&low);
            if is_proper_cap_token(w, offset + start + k) && !q_stems.contains(&stem) {
                sc += 1.4;
            } else if w.bytes().any(|b| b.is_ascii_digit()) {
                sc += 1.1;
            } else if !low.is_empty() && !is_qa_stopword(&low) && !q_stems.contains(&stem) {
                sc += 0.8;
            } else if q_stems.contains(&stem) {
                sc += 0.25;
            }
        }
        let center_dist = min_dist_to_anchor(offset + start + WIN / 2, anchors) as f32;
        sc -= center_dist * 0.15;
        if sc > best_sc {
            best_sc = sc;
            best_start = start;
        }
    }
    let raw = trimmed[best_start..best_start + WIN].join(" ");
    let cleaned = clean_span_edges(&raw);
    if cleaned.is_empty() { raw } else { cleaned }
}

fn extract_choice_or_yesno_span(question: &str, clause: &str, q_stems: &HashSet<String>) -> Option<String> {
    let ql = question.to_ascii_lowercase();
    // Handle explicit "A or B?" binary choice questions.
    if let Some(or_pos) = ql.find(" or ") {
        let left_tail_raw: Vec<&str> = ql[..or_pos]
            .split_whitespace()
            .rev()
            .take(3)
            .collect();
        let mut left_words: Vec<&str> = Vec::new();
        for (idx, &w) in left_tail_raw.iter().enumerate() {
            if idx > 0
                && (is_qa_stopword(w)
                    || matches!(
                        w,
                        "i" | "my" | "me" | "we" | "our" | "you" | "he" | "she" | "they"
                            | "prefer" | "like" | "love" | "want" | "need" | "choose" | "picked"
                            | "pick" | "buy" | "bought" | "take" | "took" | "use" | "used"
                            | "eat" | "ate" | "drink" | "drank" | "go" | "went" | "is" | "are"
                            | "was" | "were" | "do" | "does" | "did"
                    ))
            {
                break;
            }
            left_words.push(w);
        }
        left_words.reverse();
        let left_tail = left_words.join(" ");
        let right_head_raw = ql[or_pos + 4..].trim_end_matches('?');
        let right_head = right_head_raw
            .split_whitespace()
            .take(3)
            .take_while(|&w| !matches!(w, "better" | "more" | "instead" | "now" | "today" | "first"))
            .collect::<Vec<_>>()
            .join(" ");
        let c_stems: HashSet<String> = extract_stemmed_tokens(clause).into_iter().collect();
        let l_hits = extract_stemmed_tokens(&left_tail)
            .iter()
            .filter(|t| c_stems.contains(*t))
            .count();
        let r_hits = extract_stemmed_tokens(&right_head)
            .iter()
            .filter(|t| c_stems.contains(*t))
            .count();
        if l_hits > r_hits && l_hits > 0 {
            return Some(left_tail);
        }
        if r_hits > l_hits && r_hits > 0 {
            return Some(right_head);
        }
    }
    // Pure yes/no question: detect explicit negation near question stems.
    let cl = clause.to_ascii_lowercase();
    let has_neg = cl.contains(" not ")
        || cl.contains("n't")
        || cl.contains(" never ")
        || cl.starts_with("no,")
        || cl.starts_with("no ");
    let has_aff = cl.starts_with("yes,") || cl.starts_with("yes ") || cl.starts_with("yeah");
    let words: Vec<&str> = clause.split_whitespace().collect();
    let anchors = find_anchor_positions(&words, q_stems);
    if !anchors.is_empty() || has_neg || has_aff {
        if has_neg {
            return Some("No".to_string());
        }
        return Some("Yes".to_string());
    }
    None
}

fn extract_entity_nominal_span(
    clause: &str,
    words: &[&str],
    anchors: &[usize],
    q_stems: &HashSet<String>,
) -> String {
    // 1. Quoted span closest to anchor.
    let quotes = extract_quoted_spans(clause);
    if let Some((_, qs)) = quotes
        .into_iter()
        .min_by_key(|(pos, _)| min_dist_to_anchor(*pos, anchors))
    {
        return qs;
    }

    // 2. Novel TitleCase / proper-noun phrase closest to anchor.
    let skip: HashSet<String> = HashSet::new();
    let props = extract_proper_noun_spans(words, q_stems, &skip);
    if let Some((_, ps, _)) = props
        .into_iter()
        .filter(|&(_, _, has_novel)| has_novel)
        .min_by_key(|(pos, _, _)| min_dist_to_anchor(*pos, anchors))
    {
        return ps;
    }

    // 3. Tight predicate-object NP following anchor + copula/preposition.
    let mut best_np: Option<(i32, String)> = None;
    for &anc in anchors {
        let mut start = anc + 1;
        if start >= words.len() {
            continue;
        }
        // Advance past copula / preposition / article connector.
        let mut jumped = false;
        while start < words.len() && start <= anc + 3 {
            let low = words[start]
                .trim_matches(|c: char| !c.is_alphanumeric())
                .to_ascii_lowercase();
            if matches!(
                low.as_str(),
                "is" | "was" | "are" | "were" | "in" | "of" | "with" | "for" | "to" | "at"
                    | "a" | "an" | "the" | "my" | "our" | "called" | "named" | "by"
            ) {
                start += 1;
                jumped = true;
            } else {
                break;
            }
        }
        if !jumped || start >= words.len() {
            continue;
        }
        let mut end = start;
        let mut has_novel = false;
        while end < words.len() && end - start < 6 {
            if end > start && words[end - 1].ends_with([',', '.', ';', ':', '!', '?']) {
                break;
            }
            let nw = words[end]
                .trim_matches(|c: char| !c.is_alphanumeric() && c != '\'' && c != '-')
                .to_ascii_lowercase();
            if end > start && is_clause_boundary_word(&nw) {
                break;
            }
            if !nw.is_empty() && !is_qa_stopword(&nw) && !q_stems.contains(&stem_en_lite(&nw)) {
                has_novel = true;
            }
            end += 1;
        }
        if has_novel && end > start {
            let np = clean_span_edges(&words[start..end].join(" "));
            if !np.is_empty() {
                let wc = np.split_whitespace().count() as i32;
                let sc = 10 - (wc - 2).abs();
                if best_np.as_ref().is_none_or(|&(bsc, _)| sc > bsc) {
                    best_np = Some((sc, np));
                }
            }
        }
    }
    if let Some((_, np)) = best_np {
        return np;
    }

    // 4. Adaptive 3-6 word novel window centered near the anchor.
    extract_tight_novel_window(words, anchors, q_stems)
}

/// Sharp, EAT-guided extractive `ThoughtIR` answer builder (`R-317`, `R-318`, `R-320`).
/// Guarantees zero raw `#id` leaks and never mutates `AssociativeMemory`.
#[allow(clippy::too_many_arguments)]
pub fn extract_sharp_thought_ir_answer(
    mem: &AssociativeMemory,
    lang: &LanguageTag,
    question: &str,
    question_date: Option<CalendarDate>,
    evidence: &[GroundedEvidenceTurn<'_>],
    df_stemmed: &HashMap<String, usize>,
    n_docs: f32,
    pred_abstain: bool,
    uncertainty: f32,
    confidence: f32,
    epoch: u64,
) -> (ThoughtIR, String) {
    if pred_abstain {
        let ir = ThoughtIR {
            schema_version: THOUGHT_IR_SCHEMA_VERSION,
            speech_act: ThoughtSpeechAct::Abstain,
            target_lang: lang.clone(),
            listener_id: None,
            nodes: vec![ThoughtNode::EpistemicState {
                known: false,
                uncertainty: uncertainty.clamp(0.0, 1.0),
                gap: Some("insufficient_grounded_evidence".to_string()),
            }],
            verbatim_spans: Vec::new(),
            affect_tone_hint: AffectToneHint::default(),
            expected_polarity: None,
            epoch,
        };
        return (ir, String::new());
    }

    let eat = classify_question_eat(question);
    let q_stems_vec = extract_stemmed_tokens(question);
    let q_stems: HashSet<String> = q_stems_vec.iter().cloned().collect();
    let ql = question.to_ascii_lowercase();
    let has_first_person_q = question.split_whitespace().any(|w| {
        let c = w
            .trim_matches(|ch: char| !ch.is_alphanumeric())
            .to_ascii_lowercase();
        matches!(c.as_str(), "i" | "my" | "me" | "we" | "our")
    });
    let max_turns = if has_first_person_q && evidence.first().is_some_and(|e| !e.is_user) {
        evidence.len().min(4)
    } else {
        evidence.len().min(3)
    };

    let mut best_clause = evidence
        .first()
        .map(|e| strip_header_with_date(e.text).2)
        .unwrap_or("");
    let mut best_body = best_clause;
    let mut best_doc_date: Option<CalendarDate> = evidence
        .first()
        .and_then(|e| e.doc_date.or_else(|| strip_header_with_date(e.text).0));
    let mut best_speaker: Option<&str> = evidence.first().and_then(|e| e.speaker);
    let mut best_score = f32::NEG_INFINITY;
    let active_spk_targets: Vec<String> = if has_first_person_q {
        let pred_rel = match eat {
            QuestionAnswerType::Location => SemanticRelationKind::LocatedIn,
            QuestionAnswerType::TemporalDate => SemanticRelationKind::PartOf,
            _ => SemanticRelationKind::HasProperty,
        };
        mem.resolve_lexeme(lang, "speaker")
            .first()
            .map(|&(spk_cid, _)| {
                let spk_canon = mem.canonical_id(spk_cid);
                mem.relations_for(spk_canon)
                    .into_iter()
                    .filter(|&(k, _, _)| k == pred_rel)
                    .filter_map(|(_, t, _)| {
                        let lbl = mem.label_for(t, lang).to_ascii_lowercase();
                        (!lbl.is_empty() && !lbl.starts_with("unnamed") && !lbl.starts_with("concept_"))
                            .then_some(lbl)
                    })
                    .collect()
            })
            .unwrap_or_default()
    } else {
        Vec::new()
    };

    for (ti, ev) in evidence.iter().take(max_turns).enumerate() {
        let rank_bonus = match ti {
            0 => 0.60,
            1 => 0.20,
            _ => 0.0,
        };
        let (hdr_date, hdr_spk, body) = strip_header_with_date(ev.text);
        let doc_date = ev.doc_date.or(hdr_date);
        let spk = ev.speaker.or(hdr_spk);
        let user_bonus = if has_first_person_q && ev.is_user {
            0.25
        } else {
            0.0
        };
        let spk_bonus = if spk.is_some_and(|s| !s.is_empty() && ql.contains(&s.to_ascii_lowercase())) {
            0.25
        } else {
            0.0
        };
        for clause in split_discourse_clauses(body) {
            let c_stems = extract_stemmed_tokens(clause);
            if c_stems.is_empty() {
                continue;
            }
            let mut idf_ov = 0.0f32;
            let mut seen_ov: HashSet<&str> = HashSet::new();
            let mut novel_cnt = 0usize;
            for st in &c_stems {
                if q_stems.contains(st.as_str()) {
                    if seen_ov.insert(st.as_str()) {
                        let d = df_stemmed.get(st.as_str()).copied().unwrap_or(0) as f32;
                        idf_ov += ((n_docs + 1.0) / (d + 1.0)).ln().max(0.25);
                    }
                } else {
                    novel_cnt += 1;
                }
            }
            let mut sc = idf_ov * 0.65 + rank_bonus + user_bonus + spk_bonus;
            if !active_spk_targets.is_empty() {
                let c_lc = clause.to_ascii_lowercase();
                if active_spk_targets.iter().any(|t| c_lc.contains(t)) {
                    sc += 0.55;
                }
            }
            if novel_cnt == 0 {
                sc -= 0.75; // avoid echoing question-only lines
            } else {
                sc += (novel_cnt.min(3) as f32) * 0.05;
            }
            match eat {
                QuestionAnswerType::DurationOrQuantity => {
                    if clause.bytes().any(|b| b.is_ascii_digit()) {
                        sc += 0.90;
                    }
                }
                QuestionAnswerType::TemporalDate => {
                    let cl = clause.to_ascii_lowercase();
                    if clause.bytes().any(|b| b.is_ascii_digit())
                        || cl.contains("yesterday")
                        || cl.contains("last ")
                        || cl.contains("ago")
                        || cl.contains("today")
                        || cl.contains("next ")
                    {
                        sc += 0.90;
                    }
                }
                QuestionAnswerType::Location => {
                    let cl = format!(" {} ", clause.to_ascii_lowercase());
                    if cl.contains(" at ") || cl.contains(" in ") || cl.contains(" to ") {
                        sc += 0.50;
                    }
                }
                QuestionAnswerType::PersonOrOrg => {
                    let w: Vec<&str> = clause.split_whitespace().collect();
                    let skip: HashSet<String> = HashSet::new();
                    if extract_proper_noun_spans(&w, &q_stems, &skip)
                        .iter()
                        .any(|&(_, _, nov)| nov)
                    {
                        sc += 0.40;
                    }
                }
                QuestionAnswerType::EntityOrNominal => {
                    if clause.contains('"') {
                        sc += 0.40;
                    } else {
                        let w: Vec<&str> = clause.split_whitespace().collect();
                        let skip: HashSet<String> = HashSet::new();
                        if extract_proper_noun_spans(&w, &q_stems, &skip)
                            .iter()
                            .any(|&(_, _, nov)| nov)
                        {
                            sc += 0.35;
                        }
                    }
                }
                QuestionAnswerType::ChoiceOrYesNo => {}
            }
            if sc > best_score {
                best_score = sc;
                best_clause = clause;
                best_body = body;
                best_doc_date = doc_date;
                best_speaker = spk;
            }
        }
    }

    let words: Vec<&str> = best_clause.split_whitespace().collect();
    let anchors = find_anchor_positions(&words, &q_stems);

    let span_text: String = match eat {
        QuestionAnswerType::TemporalDate => resolve_temporal_answer(
            best_clause,
            best_body,
            best_doc_date,
            question,
            question_date,
        )
        .unwrap_or_else(|| extract_tight_novel_window(&words, &anchors, &q_stems)),
        QuestionAnswerType::DurationOrQuantity => {
            extract_duration_or_quantity_span(&words, &anchors)
                .unwrap_or_else(|| extract_tight_novel_window(&words, &anchors, &q_stems))
        }
        QuestionAnswerType::Location => extract_location_span(&words, &anchors, &q_stems)
            .unwrap_or_else(|| extract_entity_nominal_span(best_clause, &words, &anchors, &q_stems)),
        QuestionAnswerType::PersonOrOrg => {
            let mut skip: HashSet<String> = HashSet::new();
            if let Some(sp) = best_speaker {
                let sp_lc = sp.to_ascii_lowercase();
                if ql.contains(&sp_lc) {
                    skip.insert(sp_lc);
                }
            }
            let props = extract_proper_noun_spans(&words, &q_stems, &skip);
            if let Some((_, ps, _)) = props
                .into_iter()
                .filter(|&(_, _, nov)| nov)
                .min_by_key(|(pos, _, _)| min_dist_to_anchor(*pos, &anchors))
            {
                ps
            } else if let Some(sp) = best_speaker {
                sp.to_string()
            } else {
                extract_tight_novel_window(&words, &anchors, &q_stems)
            }
        }
        QuestionAnswerType::ChoiceOrYesNo => {
            extract_choice_or_yesno_span(question, best_clause, &q_stems)
                .unwrap_or_else(|| extract_tight_novel_window(&words, &anchors, &q_stems))
        }
        QuestionAnswerType::EntityOrNominal => {
            extract_entity_nominal_span(best_clause, &words, &anchors, &q_stems)
        }
    };

    // Grounded ThoughtIR node construction (zero raw `#id` leaks).
    let pred_rel = match eat {
        QuestionAnswerType::Location => SemanticRelationKind::LocatedIn,
        QuestionAnswerType::TemporalDate => SemanticRelationKind::PartOf,
        _ => SemanticRelationKind::HasProperty,
    };
    let mut subj_opt: Option<(ConceptId, String)> = None;
    let mut obj_opt: Option<(ConceptId, String)> = None;
    let mut extra_nodes: Vec<ThoughtNode> = Vec::new();
    for tok in extract_stemmed_tokens(&span_text) {
        if let Some(&(cid, _)) = mem.resolve_lexeme(lang, &tok).first() {
            let canon = mem.canonical_id(cid);
            if q_stems.contains(&tok) && subj_opt.is_none() {
                subj_opt = Some((canon, tok));
            } else if !q_stems.contains(&tok) && obj_opt.is_none() {
                obj_opt = Some((canon, tok));
            } else if extra_nodes.len() < 4 {
                extra_nodes.push(ThoughtNode::NamedConcept {
                    id: canon,
                    surface: tok,
                });
            }
        }
    }

    // Only build a speaker relation Proposition when the target matches `best_clause` AND the
    // clause shares an anchor with the question (prevents unrelated `HasProperty` hijacking).
    let mut prop_node: Option<ThoughtNode> = None;
    if has_first_person_q && !anchors.is_empty() {
        if let Some(&(spk_cid, _)) = mem.resolve_lexeme(lang, "speaker").first() {
            let spk_canon = mem.canonical_id(spk_cid);
            let clause_lc = best_clause.to_ascii_lowercase();
            if let Some((_, tgt_cid, _)) = mem
                .relations_for(spk_canon)
                .into_iter()
                .filter(|&(k, _, _)| k == pred_rel)
                .find(|&(_, t, _)| {
                    let lbl = mem.label_for(t, lang).to_ascii_lowercase();
                    !lbl.is_empty() && !lbl.starts_with("unnamed") && clause_lc.contains(&lbl)
                })
            {
                let tgt_lbl = mem.label_for(tgt_cid, lang);
                prop_node = Some(ThoughtNode::Proposition {
                    predicate: spk_canon,
                    predicate_label: pred_rel.label_en().to_string(),
                    subject: Box::new(ThoughtNode::NamedConcept {
                        id: spk_canon,
                        surface: "speaker".to_string(),
                    }),
                    object: Box::new(ThoughtNode::NamedConcept {
                        id: tgt_cid,
                        surface: tgt_lbl,
                    }),
                    polarity: true,
                    confidence: confidence.clamp(0.0, 1.0),
                });
            }
        }
    }

    if prop_node.is_none() {
        if let Some((subj_cid, _)) = subj_opt {
            let resolver = ReadOnlyMemResolver { mem };
            let subj_unfold = unfold_concept_for_listener(subj_cid, lang, None, &resolver, 2);
            if let Some((_, tgt_cid, _)) = mem
                .relations_for(subj_cid)
                .into_iter()
                .find(|&(k, _, _)| k == pred_rel)
            {
                let tgt_unfold = unfold_concept_for_listener(tgt_cid, lang, None, &resolver, 2);
                prop_node = Some(ThoughtNode::Proposition {
                    predicate: subj_cid,
                    predicate_label: pred_rel.label_en().to_string(),
                    subject: Box::new(subj_unfold),
                    object: Box::new(tgt_unfold),
                    polarity: true,
                    confidence: confidence.clamp(0.0, 1.0),
                });
            } else if let Some((obj_cid, _)) = obj_opt {
                let obj_unfold = unfold_concept_for_listener(obj_cid, lang, None, &resolver, 2);
                prop_node = Some(ThoughtNode::Proposition {
                    predicate: subj_cid,
                    predicate_label: pred_rel.label_en().to_string(),
                    subject: Box::new(subj_unfold),
                    object: Box::new(obj_unfold),
                    polarity: true,
                    confidence: confidence.clamp(0.0, 1.0),
                });
            }
        }
    }

    let nodes = if let Some(pn) = prop_node {
        vec![pn]
    } else if !extra_nodes.is_empty() {
        vec![ThoughtNode::Sequence(extra_nodes)]
    } else if let Some((cid, surf)) = obj_opt.or(subj_opt) {
        vec![ThoughtNode::NamedConcept {
            id: cid,
            surface: surf,
        }]
    } else {
        vec![ThoughtNode::EpistemicState {
            known: true,
            uncertainty: (1.0 - confidence).clamp(0.0, 1.0),
            gap: None,
        }]
    };

    let ir = ThoughtIR {
        schema_version: THOUGHT_IR_SCHEMA_VERSION,
        speech_act: ThoughtSpeechAct::Answer,
        target_lang: lang.clone(),
        listener_id: None,
        nodes,
        verbatim_spans: vec![span_text.clone()],
        affect_tone_hint: AffectToneHint::default(),
        expected_polarity: Some(true),
        epoch,
    };
    (ir, span_text)
}

// ---------------------------------------------------------------------------
// 4. General Bi-Temporal Workspace Belief Scanner (`R-314`, `R-319`, `R-301`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DatedBeliefObservation {
    pub entity: String,
    pub field: String,
    pub value: String,
    pub effective_days: i64,
    pub source_rel_path: String,
    pub line_no: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedWorkspaceBelief {
    pub latest: DatedBeliefObservation,
    pub has_conflict: bool,
    pub superseded_values: Vec<String>,
}

fn parse_week_number(text: &str) -> Option<i64> {
    let lower = text.to_ascii_lowercase();
    for pat in ["week ", "week_", "week-", "week"] {
        let mut search_from = 0usize;
        while let Some(rel) = lower[search_from..].find(pat) {
            let after = search_from + rel + pat.len();
            let digits: String = lower[after..]
                .chars()
                .take_while(|c| c.is_ascii_digit())
                .collect();
            if !digits.is_empty() {
                if let Ok(n) = digits.parse::<i64>() {
                    if (1..=99).contains(&n) {
                        return Some(n);
                    }
                }
            }
            search_from = after;
        }
    }
    None
}

/// Extracts an effective date/timestamp (preferring ISO calendar dates over Week-N fallback).
/// Returns days-from-epoch for calendar dates, or `1..=99` for week-number fallback.
pub fn parse_effective_timestamp(rel_path: &str, text: &str, line: Option<&str>) -> i64 {
    if let Some(ln) = line {
        if let Some(cd) = parse_calendar_date(ln) {
            return cd.days_from_civil();
        }
    }
    for header_ln in text.lines().take(5) {
        if let Some(cd) = parse_calendar_date(header_ln) {
            return cd.days_from_civil();
        }
    }
    if let Some(cd) = parse_calendar_date(rel_path) {
        return cd.days_from_civil();
    }
    if let Some(ln) = line {
        if let Some(wk) = parse_week_number(ln) {
            return wk;
        }
    }
    for header_ln in text.lines().take(5) {
        if let Some(wk) = parse_week_number(header_ln) {
            return wk;
        }
    }
    if let Some(wk) = parse_week_number(rel_path) {
        return wk;
    }
    1
}

fn clean_belief_value(raw: &str) -> Option<String> {
    let before_paren = raw.split('(').next().unwrap_or(raw).trim();
    let val = before_paren
        .split_whitespace()
        .next()
        .unwrap_or("")
        .trim_matches(|c: char| matches!(c, '"' | '\'' | '`' | ',' | ';' | '.' | ':' | ')'));
    if val.is_empty() {
        None
    } else {
        Some(val.to_string())
    }
}

fn is_standalone_token(haystack: &str, needle: &str) -> bool {
    let mut from = 0usize;
    while let Some(pos) = haystack[from..].find(needle) {
        let abs = from + pos;
        let end = abs + needle.len();
        let prev_ok = abs == 0
            || !haystack.as_bytes()[abs - 1].is_ascii_alphanumeric()
                && haystack.as_bytes()[abs - 1] != b'_';
        let next_ok = end == haystack.len()
            || !haystack.as_bytes()[end].is_ascii_alphanumeric()
                && haystack.as_bytes()[end] != b'_';
        if prev_ok && next_ok {
            return true;
        }
        from = end;
    }
    false
}

fn parse_doc_entity_header(rel_path: &str, text: &str) -> Option<String> {
    for ln in text.lines().take(4) {
        let t = ln.trim();
        if let Some(rest) = t.strip_prefix("# Service ") {
            let name = rest.trim().trim_matches('`').trim_matches('"').trim();
            if !name.is_empty() {
                return Some(name.to_string());
            }
        }
    }
    let stem = Path::new(rel_path).file_stem()?.to_str()?;
    // Only treat as single-entity doc if the doc is inside `docs/` and not a multi-entity note.
    if rel_path.starts_with("docs/") && !stem.starts_with("adr") && !stem.contains("changelog") {
        Some(stem.to_string())
    } else {
        None
    }
}

fn parse_multi_entity_kv(line: &str) -> Option<(String, String, String)> {
    // Strip leading markdown bullet / timestamp brackets `[2026-01-12]`.
    let mut s = line.trim();
    if let Some(rest) = s.strip_prefix("- ") {
        s = rest.trim_start();
    } else if let Some(rest) = s.strip_prefix("* ") {
        s = rest.trim_start();
    }
    if let Some(after) = s.strip_prefix('[') {
        if let Some(close) = after.find(']') {
            s = after[close + 1..].trim_start();
        }
    }
    if s.is_empty() || s.starts_with('#') || s.starts_with("MOVED ") {
        return None;
    }
    let toks: Vec<&str> = s.split_whitespace().collect();
    if toks.len() < 3 {
        return None;
    }
    // Locate entity identifier token (e.g. `svc_21` or identifier containing `_` / digits).
    let mut ent_idx = None;
    for (i, tok) in toks.iter().enumerate() {
        let clean = tok.trim_matches(|c: char| matches!(c, '`' | '"' | '\'' | ',' | ':' | ';'));
        if clean.len() >= 3
            && (clean.contains('_'))
            && clean
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_')
            && !matches!(clean, "max_retries" | "timeout_ms" | "scale_multiplier")
            && clean.bytes().any(|b| b.is_ascii_digit())
        {
            ent_idx = Some((i, clean));
            break;
        }
    }
    let (ei, entity) = ent_idx?;
    // Scan right of entity for field token + assignment cue (`=`, `:`, `set to`, `to`, `is`, `now`).
    let mut j = ei + 1;
    while j < toks.len() {
        let raw_f = toks[j].trim_matches(|c: char| matches!(c, '`' | '"' | '\'' | ','));
        let low_f = raw_f.to_ascii_lowercase();
        if matches!(
            low_f.as_str(),
            "now" | "uses" | "use" | "using" | "updated" | "changed" | "for" | "has" | "runs"
                | "with" | "on" | "service"
        ) {
            j += 1;
            continue;
        }
        // `field: value`
        if let Some(f_name) = raw_f.strip_suffix(':') {
            if !f_name.is_empty() && j + 1 < toks.len() {
                if let Some(val) = clean_belief_value(toks[j + 1]) {
                    return Some((entity.to_string(), f_name.to_string(), val));
                }
            }
            break;
        }
        // `field = value`
        if j + 2 < toks.len() && toks[j + 1] == "=" {
            if let Some(val) = clean_belief_value(toks[j + 2]) {
                return Some((entity.to_string(), raw_f.to_string(), val));
            }
        }
        // `field set to value`
        if j + 3 < toks.len()
            && toks[j + 1].eq_ignore_ascii_case("set")
            && toks[j + 2].eq_ignore_ascii_case("to")
        {
            if let Some(val) = clean_belief_value(toks[j + 3]) {
                return Some((entity.to_string(), raw_f.to_string(), val));
            }
        }
        // `field to|is|now value`
        if j + 2 < toks.len()
            && matches!(
                toks[j + 1].to_ascii_lowercase().as_str(),
                "to" | "is" | "now"
            )
        {
            if let Some(val) = clean_belief_value(toks[j + 2]) {
                return Some((entity.to_string(), raw_f.to_string(), val));
            }
        }
        j += 1;
    }
    None
}

fn collect_text_files_recursive(
    base: &Path,
    dir: &Path,
    exclude_dirs: &[&str],
    out: &mut Vec<(String, String)>,
) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<_> = entries.filter_map(Result::ok).map(|e| e.path()).collect();
    paths.sort();
    for path in paths {
        let Ok(rel) = path.strip_prefix(base) else {
            continue;
        };
        let rel_str = rel.to_string_lossy().replace('\\', "/");
        if path.is_dir() {
            let first = rel_str.split('/').next().unwrap_or("");
            if exclude_dirs.contains(&first) {
                continue;
            }
            collect_text_files_recursive(base, &path, exclude_dirs, out);
        } else if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext == "md" || ext == "txt")
        {
            if let Ok(text) = fs::read_to_string(&path) {
                out.push((rel_str, text));
            }
        }
    }
}

/// Pre-scanned index of bi-temporal `(entity, field)` beliefs across workspace docs & notes.
/// Uses ZERO hardcoded filenames and ZERO explicit `"SUPERSEDES"` markers.
#[derive(Debug, Default, Clone)]
pub struct WorkspaceBeliefCache {
    beliefs: BTreeMap<(String, String), ResolvedWorkspaceBelief>,
    entities_with_conflict: HashSet<String>,
}

impl WorkspaceBeliefCache {
    pub fn build(root: &Path, exclude_dirs: &[&str]) -> Self {
        let mut files = Vec::new();
        collect_text_files_recursive(root, root, exclude_dirs, &mut files);

        let mut grouped: BTreeMap<(String, String), Vec<DatedBeliefObservation>> = BTreeMap::new();
        for (rel_path, text) in files {
            if let Some(doc_entity) = parse_doc_entity_header(&rel_path, &text) {
                let doc_ts = parse_effective_timestamp(&rel_path, &text, None);
                for (ln_idx, line) in text.lines().enumerate() {
                    let t = line.trim();
                    if t.is_empty() || t.starts_with('#') {
                        continue;
                    }
                    if let Some((f, rest)) = t.split_once(':') {
                        let field = f.trim();
                        if !field.is_empty()
                            && field
                                .bytes()
                                .all(|b| b.is_ascii_alphanumeric() || b == b'_')
                            && !matches!(field, "date" | "updated" | "effective" | "domain")
                        {
                            if let Some(val) = clean_belief_value(rest) {
                                grouped
                                    .entry((doc_entity.clone(), field.to_string()))
                                    .or_default()
                                    .push(DatedBeliefObservation {
                                        entity: doc_entity.clone(),
                                        field: field.to_string(),
                                        value: val,
                                        effective_days: parse_effective_timestamp(
                                            &rel_path,
                                            &text,
                                            Some(line),
                                        )
                                        .max(doc_ts),
                                        source_rel_path: rel_path.clone(),
                                        line_no: ln_idx + 1,
                                    });
                            }
                        }
                    }
                }
            } else {
                for (ln_idx, line) in text.lines().enumerate() {
                    if let Some((entity, field, value)) = parse_multi_entity_kv(line) {
                        if !is_standalone_token(line, &entity) {
                            continue;
                        }
                        let ts = parse_effective_timestamp(&rel_path, &text, Some(line));
                        grouped
                            .entry((entity.clone(), field.clone()))
                            .or_default()
                            .push(DatedBeliefObservation {
                                entity,
                                field,
                                value,
                                effective_days: ts,
                                source_rel_path: rel_path.clone(),
                                line_no: ln_idx + 1,
                            });
                    }
                }
            }
        }

        let mut beliefs = BTreeMap::new();
        let mut entities_with_conflict = HashSet::new();
        for ((ent, fld), mut obs) in grouped {
            obs.sort_by(|a, b| {
                a.effective_days
                    .cmp(&b.effective_days)
                    .then_with(|| a.source_rel_path.cmp(&b.source_rel_path))
                    .then_with(|| a.line_no.cmp(&b.line_no))
            });
            let Some(latest) = obs.last().cloned() else {
                continue;
            };
            let mut superseded_values = Vec::new();
            let mut has_conflict = false;
            for o in &obs[..obs.len().saturating_sub(1)] {
                if o.effective_days < latest.effective_days && o.value != latest.value {
                    has_conflict = true;
                    if !superseded_values.contains(&o.value) {
                        superseded_values.push(o.value.clone());
                    }
                }
            }
            if has_conflict {
                entities_with_conflict.insert(ent.clone());
            }
            beliefs.insert(
                (ent, fld),
                ResolvedWorkspaceBelief {
                    latest,
                    has_conflict,
                    superseded_values,
                },
            );
        }

        Self {
            beliefs,
            entities_with_conflict,
        }
    }

    pub fn resolve(&self, entity: &str, field: &str) -> Option<&ResolvedWorkspaceBelief> {
        self.beliefs.get(&(entity.to_string(), field.to_string()))
    }

    pub fn has_any_conflict(&self, entity: &str) -> bool {
        self.entities_with_conflict.contains(entity)
    }
}

pub fn scan_workspace_beliefs(
    root: &Path,
    exclude_dirs: &[&str],
    entity: &str,
    field: &str,
) -> Option<ResolvedWorkspaceBelief> {
    WorkspaceBeliefCache::build(root, exclude_dirs)
        .resolve(entity, field)
        .cloned()
}

pub fn scan_workspace_any_conflict(root: &Path, exclude_dirs: &[&str], entity: &str) -> bool {
    WorkspaceBeliefCache::build(root, exclude_dirs).has_any_conflict(entity)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn m132c_1_calendar_arithmetic_and_relative_date_resolution() {
        // Leap year & round-trip identity.
        let leap = CalendarDate::new(2024, 2, 29).expect("valid leap day");
        assert_eq!(CalendarDate::civil_from_days(leap.days_from_civil()), leap);
        assert!(CalendarDate::new(2023, 2, 29).is_none());
        assert_eq!(CalendarDate::new(1970, 1, 1).expect("epoch").weekday(), 4);

        // Parse LongMemEval & LoCoMo date strings.
        let lme_d = parse_calendar_date("2023/05/20 (Sat) 02:21").expect("lme date");
        assert_eq!(lme_d, CalendarDate { year: 2023, month: 5, day: 20 });
        let loc_d = parse_calendar_date("1:56 pm on 8 May, 2023").expect("locomo date");
        assert_eq!(loc_d, CalendarDate { year: 2023, month: 5, day: 8 });
        assert_eq!(loc_d.weekday(), 1); // Monday

        // Yesterday, last year, N weeks ago, last Friday, last month, today.
        assert_eq!(
            resolve_temporal_answer(
                "I went to a support group yesterday",
                "",
                Some(loc_d),
                "When did Caroline go to the support group?",
                None
            )
            .as_deref(),
            Some("7 May 2023")
        );
        assert_eq!(
            resolve_temporal_answer(
                "I painted that sunrise last year",
                "",
                Some(loc_d),
                "When did Melanie paint a sunrise?",
                None
            )
            .as_deref(),
            Some("2022")
        );
        assert_eq!(
            resolve_temporal_answer(
                "We finished two weeks ago",
                "",
                Some(lme_d),
                "When did we finish?",
                None
            )
            .as_deref(),
            Some("6 May 2023")
        );
        assert_eq!(
            resolve_temporal_answer(
                "I called her last Friday",
                "",
                Some(lme_d),
                "When did I call her?",
                None
            )
            .as_deref(),
            Some("19 May 2023")
        );
        assert_eq!(
            resolve_temporal_answer(
                "We moved last month",
                "",
                Some(lme_d),
                "When did we move?",
                None
            )
            .as_deref(),
            Some("April 2023")
        );
        assert_eq!(
            resolve_temporal_answer(
                "It happened today",
                "",
                Some(lme_d),
                "When did it happen?",
                None
            )
            .as_deref(),
            Some("20 May 2023")
        );
        // Explicit date overrides doc_date.
        assert_eq!(
            resolve_temporal_answer(
                "I graduated on 15 March 2021",
                "",
                Some(lme_d),
                "When did I graduate?",
                None
            )
            .as_deref(),
            Some("15 March 2021")
        );
        // Relative "how many days ago".
        assert_eq!(
            resolve_temporal_answer(
                "I ran a race yesterday",
                "",
                Some(CalendarDate { year: 2023, month: 5, day: 10 }),
                "How many days ago did I run a race?",
                Some(CalendarDate { year: 2023, month: 5, day: 20 })
            )
            .as_deref(),
            Some("11 days ago")
        );
    }

    #[test]
    fn m132c_2_morphological_stemming_and_eat_sharp_span_extraction() {
        assert_eq!(stem_en_lite("graduate"), stem_en_lite("graduated"));
        assert_eq!(stem_en_lite("graduate"), stem_en_lite("graduating"));
        assert_eq!(stem_en_lite("paint"), stem_en_lite("painted"));
        assert_eq!(stem_en_lite("paint"), stem_en_lite("painting"));
        assert_eq!(stem_en_lite("redeem"), stem_en_lite("redeemed"));
        assert_eq!(stem_en_lite("move"), stem_en_lite("moved"));
        assert_eq!(stem_en_lite("move"), stem_en_lite("moving"));
        assert_eq!(stem_en_lite("live"), stem_en_lite("lived"));
        assert_eq!(stem_en_lite("live"), stem_en_lite("living"));
        assert_eq!(stem_en_lite("run"), stem_en_lite("running"));
        assert_eq!(stem_en_lite("study"), stem_en_lite("studied"));
        assert_eq!(stem_en_lite("switch"), stem_en_lite("switched"));
        assert_eq!(stem_en_lite("change"), stem_en_lite("changed"));
        assert_eq!(stem_en_lite("upgrade"), stem_en_lite("upgraded"));

        let mem = AssociativeMemory::new(16);
        let en = LanguageTag::en();
        let df = HashMap::new();

        // EntityOrNominal TitleCase
        let (ir, ans) = extract_sharp_thought_ir_answer(
            &mem,
            &en,
            "What degree did I graduate with?",
            None,
            &[GroundedEvidenceTurn {
                text: "[2023/05/01] user: I graduated with a degree in Business Administration last spring.",
                doc_date: parse_calendar_date("2023/05/01"),
                speaker: Some("user"),
                is_user: true,
                rank_score: 0.9,
            }],
            &df,
            10.0,
            false,
            0.1,
            0.9,
            1,
        );
        assert_eq!(ans, "Business Administration");
        assert!(!ir.to_sexpr().contains("unnamed_"));

        // DurationOrQuantity
        let (_, ans_dur) = extract_sharp_thought_ir_answer(
            &mem,
            &en,
            "How long is my daily commute to work?",
            None,
            &[GroundedEvidenceTurn {
                text: "I've been listening to audiobooks during my daily commute, which takes 45 minutes each way.",
                doc_date: None,
                speaker: Some("user"),
                is_user: true,
                rank_score: 0.9,
            }],
            &df,
            10.0,
            false,
            0.1,
            0.9,
            2,
        );
        assert_eq!(ans_dur, "45 minutes each way");

        // Location
        let (_, ans_loc) = extract_sharp_thought_ir_answer(
            &mem,
            &en,
            "Where did I redeem a $5 coupon on coffee creamer?",
            None,
            &[GroundedEvidenceTurn {
                text: "I redeemed a $5 coupon on coffee creamer at Target on Sunday, which was nice.",
                doc_date: None,
                speaker: Some("user"),
                is_user: true,
                rank_score: 0.9,
            }],
            &df,
            10.0,
            false,
            0.1,
            0.9,
            3,
        );
        assert_eq!(ans_loc, "Target");

        // Quoted EntityOrNominal
        let (_, ans_q) = extract_sharp_thought_ir_answer(
            &mem,
            &en,
            "What book did I finish reading?",
            None,
            &[GroundedEvidenceTurn {
                text: "I finally finished reading \"The Quiet River\" yesterday afternoon.",
                doc_date: None,
                speaker: Some("user"),
                is_user: true,
                rank_score: 0.9,
            }],
            &df,
            10.0,
            false,
            0.1,
            0.9,
            4,
        );
        assert_eq!(ans_q, "The Quiet River");

        // ChoiceOrYesNo
        let (_, ans_ch) = extract_sharp_thought_ir_answer(
            &mem,
            &en,
            "Do I prefer tea or coffee?",
            None,
            &[GroundedEvidenceTurn {
                text: "I switched completely and definitely prefer tea in the mornings.",
                doc_date: None,
                speaker: Some("user"),
                is_user: true,
                rank_score: 0.9,
            }],
            &df,
            10.0,
            false,
            0.1,
            0.9,
            5,
        );
        assert_eq!(ans_ch, "tea");

        // TemporalDate via DCT resolution
        let (_, ans_t) = extract_sharp_thought_ir_answer(
            &mem,
            &en,
            "When did Caroline go to the LGBTQ support group?",
            None,
            &[GroundedEvidenceTurn {
                text: "[1:56 pm on 8 May, 2023] Caroline: I went to a LGBTQ support group yesterday and it was so powerful.",
                doc_date: parse_calendar_date("1:56 pm on 8 May, 2023"),
                speaker: Some("Caroline"),
                is_user: true,
                rank_score: 0.9,
            }],
            &df,
            10.0,
            false,
            0.1,
            0.9,
            6,
        );
        assert_eq!(ans_t, "7 May 2023");
    }

    #[test]
    fn m130b_1_implicit_bitemporal_belief_scanner_no_supersedes_markers() {
        let dir = std::env::temp_dir().join(format!(
            "neuroaxis_m130b_scanner_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("docs")).expect("mkdir docs");
        fs::create_dir_all(dir.join("notes")).expect("mkdir notes");

        fs::write(
            dir.join("docs/svc_21.md"),
            "# Service `svc_21`\ndate: 2026-01-05\ndomain: billing\nport: 8147\n",
        )
        .expect("write doc");
        // Majority stale doc dilution (R-301 ConflictBank), zero SUPERSEDES markers.
        fs::write(
            dir.join("notes/onboarding_2026_01_06.md"),
            "# Onboarding Snapshot\ndate: 2026-01-06\n- svc_21 port = 8147\n",
        )
        .expect("write onboarding");
        fs::write(
            dir.join("notes/ops_sync_2026_01_12.md"),
            "# Ops Sync\ndate: 2026-01-12\n- updated svc_21 port to 9001\n",
        )
        .expect("write sync");
        fs::write(
            dir.join("notes/incident_2026_01_26.md"),
            "# Incident Notes\ndate: 2026-01-26\n- svc_21 now uses port = 9163\n",
        )
        .expect("write incident");

        let resolved = scan_workspace_beliefs(&dir, &["tests", "config", "src", "services"], "svc_21", "port")
            .expect("should resolve belief");
        assert_eq!(resolved.latest.value, "9163");
        assert!(resolved.has_conflict);
        assert!(resolved.superseded_values.contains(&"8147".to_string()));
        assert!(resolved.superseded_values.contains(&"9001".to_string()));
        assert!(scan_workspace_any_conflict(&dir, &["tests", "config", "src", "services"], "svc_21"));

        let _ = fs::remove_dir_all(&dir);
    }
}
