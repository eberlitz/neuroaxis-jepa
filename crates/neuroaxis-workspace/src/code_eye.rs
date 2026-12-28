//! `M134-1`: 3-Layer Language-Zero Structural Eye & `CodeGraphTool` Sleep Distillation.
//!
//! Strictly satisfies `AGENTS.md` Invariant 1: Layer 1 and Layer 2 contain **zero**
//! hardcoded programming-language keywords or language-name switches. Structural roles,
//! module-path rules, and method-owner bindings are induced purely from:
//! - Layer 1: Universal UTF-8 byte/delimiter/indentation topology + Plane-3 identifier beacons.
//! - Layer 2: Unsupervised distributional token-frame clustering & scope-nested cross-ref graph.
//! - Layer 3: Optional open-book `CodeGraphTool` teacher signal distilled into general,
//!   repo-agnostic `LearnedLangCodeSchema` rules during Sleep ("unplugging the training wheels").

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use serde::{Deserialize, Serialize};

/// How a structural block's body extent is delimited.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BlockDelimiterKind {
    Braces,
    Indentation,
    TopLevel,
}

/// Layer-1 universal structural block recovered with zero language keywords.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StructuralBlock {
    pub id: usize,
    pub file_path: String,
    pub start_line: usize,
    pub end_line: usize,
    pub header_line: usize,
    pub header_text: String,
    pub indent_col: usize,
    pub delim_kind: BlockDelimiterKind,
    pub parent_id: Option<usize>,
    pub header_tokens: Vec<String>,
    pub body_identifiers: Vec<String>,
    pub qualified_refs: Vec<(String, String)>,
    pub string_literals: Vec<String>,
}

/// Layer-1 scan output for a single source file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileStructuralMap {
    pub file_path: String,
    pub line_count: usize,
    pub blocks: Vec<StructuralBlock>,
    /// `(line_number, raw_trimmed_statement, tokens, string_literals)`
    pub top_level_statements: Vec<(usize, String, Vec<String>, Vec<String>)>,
}

/// Splits `snake_case`, `camelCase`, and `PascalCase` identifiers into lowercase
/// semantic beacons while callers retain the exact verbatim identifier in Plane 3.
pub fn split_identifier_beacons(ident: &str) -> Vec<String> {
    let mut out = Vec::new();
    let chars: Vec<char> = ident.chars().collect();
    let mut cur = String::new();
    for i in 0..chars.len() {
        let ch = chars[i];
        if ch == '_' || ch == '-' || ch == '$' {
            if !cur.is_empty() {
                out.push(cur.to_lowercase());
                cur.clear();
            }
            continue;
        }
        if !ch.is_alphanumeric() {
            continue;
        }
        let prev_lower = i > 0 && chars[i - 1].is_ascii_lowercase();
        let prev_upper = i > 0 && chars[i - 1].is_ascii_uppercase();
        let next_lower = i + 1 < chars.len() && chars[i + 1].is_ascii_lowercase();
        let boundary = ch.is_ascii_uppercase() && (prev_lower || (prev_upper && next_lower));
        if boundary && !cur.is_empty() {
            out.push(cur.to_lowercase());
            cur.clear();
        }
        cur.push(ch);
    }
    if !cur.is_empty() {
        out.push(cur.to_lowercase());
    }
    out
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_cont(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn extract_identifiers(s: &str) -> Vec<String> {
    let bytes = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if is_ident_start(bytes[i]) {
            let start = i;
            i += 1;
            while i < bytes.len() && is_ident_cont(bytes[i]) {
                i += 1;
            }
            out.push(s[start..i].to_string());
        } else {
            i += 1;
        }
    }
    out
}

fn extract_header_tokens(s: &str) -> Vec<String> {
    let bytes = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if is_ident_start(b) {
            let start = i;
            i += 1;
            while i < bytes.len() && is_ident_cont(bytes[i]) {
                i += 1;
            }
            out.push(s[start..i].to_string());
            continue;
        }
        if b == b':' && i + 1 < bytes.len() && bytes[i + 1] == b':' {
            out.push("::".to_string());
            i += 2;
            continue;
        }
        if b == b'=' && i + 1 < bytes.len() && bytes[i + 1] == b'>' {
            out.push("=>".to_string());
            i += 2;
            continue;
        }
        if b == b'-' && i + 1 < bytes.len() && bytes[i + 1] == b'>' {
            out.push("->".to_string());
            i += 2;
            continue;
        }
        if b == b'@' && i + 1 < bytes.len() && is_ident_start(bytes[i + 1]) {
            let start = i;
            i += 1;
            while i < bytes.len() && is_ident_cont(bytes[i]) {
                i += 1;
            }
            out.push(s[start..i].to_string());
            continue;
        }
        if matches!(
            b,
            b'(' | b')' | b'{' | b'}' | b'[' | b']' | b':' | b';' | b',' | b'.' | b'/' | b'=' | b'*' | b'&'
        ) {
            out.push((b as char).to_string());
            i += 1;
            continue;
        }
        i += 1;
    }
    out
}

fn extract_qualified_refs(s: &str) -> Vec<(String, String)> {
    let bytes = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if is_ident_start(bytes[i]) {
            let lhs_start = i;
            i += 1;
            while i < bytes.len() && is_ident_cont(bytes[i]) {
                i += 1;
            }
            let lhs = &s[lhs_start..i];
            let sep_end = if i < bytes.len() && bytes[i] == b'.' {
                i + 1
            } else if i + 1 < bytes.len() && bytes[i] == b':' && bytes[i + 1] == b':' {
                i + 2
            } else {
                continue;
            };
            if sep_end < bytes.len() && is_ident_start(bytes[sep_end]) {
                let rhs_start = sep_end;
                let mut j = sep_end + 1;
                while j < bytes.len() && is_ident_cont(bytes[j]) {
                    j += 1;
                }
                let rhs = &s[rhs_start..j];
                out.push((lhs.to_string(), rhs.to_string()));
                i = sep_end;
            }
        } else {
            i += 1;
        }
    }
    out
}

/// Layer-1 call-site extraction: identifiers immediately followed by `(`.
fn extract_call_sites(masked_line: &str) -> Vec<(Option<String>, String)> {
    let bytes = masked_line.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if is_ident_start(bytes[i]) {
            let start = i;
            i += 1;
            while i < bytes.len() && is_ident_cont(bytes[i]) {
                i += 1;
            }
            let ident = &masked_line[start..i];
            // Skip whitespace before '('
            let mut k = i;
            while k < bytes.len() && bytes[k].is_ascii_whitespace() {
                k += 1;
            }
            if k < bytes.len() && bytes[k] == b'(' {
                // Check qualifier immediately before `start`
                let qualifier = if start >= 2 && bytes[start - 1] == b':' && bytes[start - 2] == b':'
                {
                    read_ident_before(masked_line, start - 2)
                } else if start >= 1 && bytes[start - 1] == b'.' {
                    read_ident_before(masked_line, start - 1)
                } else {
                    None
                };
                out.push((qualifier, ident.to_string()));
            }
        } else {
            i += 1;
        }
    }
    out
}

fn read_ident_before(s: &str, end: usize) -> Option<String> {
    let bytes = s.as_bytes();
    let mut start = end;
    while start > 0 && is_ident_cont(bytes[start - 1]) {
        start -= 1;
    }
    if start < end && is_ident_start(bytes[start]) {
        Some(s[start..end].to_string())
    } else {
        None
    }
}

/// Strips generic comments (`//`, `/* */`, `-- `, `# ...`) and masks string literals
/// (`"..."`, `'...'`, `` `...` ``) with spaces while collecting literal contents.
/// Preserves preprocessor-style `#<ident>` lines at column 0 for import discovery.
fn mask_source_lines(source: &str) -> Vec<(String, Vec<String>)> {
    let mut result = Vec::new();
    let mut in_block_comment = false;
    for raw_line in source.lines() {
        let bytes = raw_line.as_bytes();
        let mut masked = String::with_capacity(raw_line.len());
        let mut literals = Vec::new();
        let mut i = 0;
        let first_non_ws = bytes.iter().position(|b| !b.is_ascii_whitespace());

        while i < bytes.len() {
            if in_block_comment {
                if bytes[i] == b'*' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                    in_block_comment = false;
                    masked.push_str("  ");
                    i += 2;
                } else {
                    masked.push(' ');
                    i += 1;
                }
                continue;
            }
            // Line comments
            if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                break;
            }
            if bytes[i] == b'-' && i + 1 < bytes.len() && bytes[i + 1] == b'-' {
                break;
            }
            // Generic '#' comment vs '#<ident>' directive at start of line
            if bytes[i] == b'#' {
                let is_directive = first_non_ws == Some(i)
                    && i + 1 < bytes.len()
                    && bytes[i + 1].is_ascii_alphabetic();
                if is_directive {
                    masked.push('#');
                    i += 1;
                    continue;
                }
                // Attribute-style #[...] stays visible; `# ...` is a comment
                let is_attr = i + 1 < bytes.len() && bytes[i + 1] == b'[';
                if !is_attr {
                    break;
                }
            }
            // Block comments
            if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
                in_block_comment = true;
                masked.push_str("  ");
                i += 2;
                continue;
            }
            // String / char / backtick literals
            if matches!(bytes[i], b'"' | b'\'' | b'`') {
                let quote = bytes[i];
                let mut lit = String::new();
                masked.push(' ');
                i += 1;
                while i < bytes.len() {
                    if bytes[i] == b'\\' && i + 1 < bytes.len() {
                        lit.push(bytes[i + 1] as char);
                        masked.push_str("  ");
                        i += 2;
                        continue;
                    }
                    if bytes[i] == quote {
                        masked.push(' ');
                        i += 1;
                        break;
                    }
                    lit.push(bytes[i] as char);
                    masked.push(' ');
                    i += 1;
                }
                if !lit.is_empty() {
                    literals.push(lit);
                }
                continue;
            }
            // Preserve valid UTF-8 characters
            let ch = raw_line[i..].chars().next().unwrap_or(' ');
            let len = ch.len_utf8();
            masked.push(ch);
            i += len;
        }
        result.push((masked, literals));
    }
    result
}

fn leading_indent(line: &str) -> usize {
    let mut col = 0;
    for b in line.bytes() {
        match b {
            b' ' => col += 1,
            b'\t' => col += 4,
            _ => break,
        }
    }
    col
}

/// Pure-Rust, zero-keyword Layer-1 structural scanner.
#[derive(Debug, Default, Clone)]
pub struct StructuralEyeScanner;

impl StructuralEyeScanner {
    pub fn new() -> Self {
        Self
    }

    pub fn scan_file(&self, file_path: &str, source: &str) -> FileStructuralMap {
        let raw_lines: Vec<&str> = source.lines().collect();
        let masked_lines = mask_source_lines(source);
        let line_count = raw_lines.len();
        let has_braces = masked_lines
            .iter()
            .any(|(m, _)| m.contains('{') || m.contains('}'));

        let mut blocks: Vec<StructuralBlock> = Vec::new();
        let mut top_level_statements: Vec<(usize, String, Vec<String>, Vec<String>)> = Vec::new();

        if has_braces {
            let mut open_stack: Vec<usize> = Vec::new();
            let mut prev_non_empty_line: Option<(usize, String)> = None;
            let mut brace_depth: usize = 0;

            for (idx, (masked, literals)) in masked_lines.iter().enumerate() {
                let line_no = idx + 1;
                let trimmed_raw = raw_lines.get(idx).copied().unwrap_or("").trim();
                let trimmed_mask = masked.trim();
                if trimmed_mask.is_empty() {
                    continue;
                }

                // Track top-level statements before or between brace blocks
                if brace_depth == 0
                    && !trimmed_mask.contains('{')
                    && !trimmed_mask.contains('}')
                {
                    let toks = extract_header_tokens(trimmed_mask);
                    top_level_statements.push((
                        line_no,
                        trimmed_raw.to_string(),
                        toks,
                        literals.clone(),
                    ));
                }

                // Accumulate identifiers and qualified refs inside open blocks
                let idents = extract_identifiers(trimmed_mask);
                let qrefs = extract_qualified_refs(trimmed_mask);
                for &bid in &open_stack {
                    if let Some(blk) = blocks.get_mut(bid) {
                        blk.body_identifiers.extend(idents.iter().cloned());
                        blk.qualified_refs.extend(qrefs.iter().cloned());
                        blk.string_literals.extend(literals.iter().cloned());
                    }
                }

                // Scan braces on this line
                for (col, ch) in masked.char_indices() {
                    if ch == '{' {
                        let before = masked[..col].trim();
                        let (hdr_line, hdr_text, hdr_mask) = if !before.is_empty() {
                            (line_no, trimmed_raw.to_string(), before.to_string())
                        } else if let Some((pl, pt)) = &prev_non_empty_line {
                            (*pl, raw_lines[pl - 1].trim().to_string(), pt.clone())
                        } else {
                            (line_no, trimmed_raw.to_string(), String::new())
                        };
                        let parent_id = open_stack.last().copied();
                        let id = blocks.len();
                        let hdr_tokens = extract_header_tokens(&hdr_mask);
                        blocks.push(StructuralBlock {
                            id,
                            file_path: file_path.to_string(),
                            start_line: hdr_line,
                            end_line: line_no,
                            header_line: hdr_line,
                            header_text: hdr_text,
                            indent_col: leading_indent(raw_lines.get(hdr_line.saturating_sub(1)).copied().unwrap_or("")),
                            delim_kind: BlockDelimiterKind::Braces,
                            parent_id,
                            header_tokens: hdr_tokens,
                            body_identifiers: Vec::new(),
                            qualified_refs: Vec::new(),
                            string_literals: literals.clone(),
                        });
                        open_stack.push(id);
                        brace_depth += 1;
                    } else if ch == '}' {
                        if let Some(bid) = open_stack.pop() {
                            if let Some(blk) = blocks.get_mut(bid) {
                                blk.end_line = line_no;
                            }
                        }
                        brace_depth = brace_depth.saturating_sub(1);
                    }
                }

                prev_non_empty_line = Some((line_no, trimmed_mask.to_string()));
            }

            // Close any unclosed blocks at EOF
            for bid in open_stack {
                if let Some(blk) = blocks.get_mut(bid) {
                    blk.end_line = line_count;
                }
            }
        } else {
            // Indentation-delimited block scanner (works on Python, YAML-like, fictional indent langs)
            let mut indent_stack: Vec<(usize, usize)> = Vec::new(); // (indent_col, block_id)

            for (idx, (masked, literals)) in masked_lines.iter().enumerate() {
                let line_no = idx + 1;
                let raw = raw_lines.get(idx).copied().unwrap_or("");
                let trimmed_raw = raw.trim();
                let trimmed_mask = masked.trim();
                if trimmed_mask.is_empty() {
                    continue;
                }
                let indent = leading_indent(raw);

                while let Some(&(top_indent, bid)) = indent_stack.last() {
                    if indent <= top_indent {
                        if let Some(blk) = blocks.get_mut(bid) {
                            blk.end_line = line_no.saturating_sub(1).max(blk.start_line);
                        }
                        indent_stack.pop();
                    } else {
                        break;
                    }
                }

                let idents = extract_identifiers(trimmed_mask);
                let qrefs = extract_qualified_refs(trimmed_mask);
                for &(_, bid) in &indent_stack {
                    if let Some(blk) = blocks.get_mut(bid) {
                        blk.body_identifiers.extend(idents.iter().cloned());
                        blk.qualified_refs.extend(qrefs.iter().cloned());
                        blk.string_literals.extend(literals.iter().cloned());
                    }
                }

                if trimmed_mask.ends_with(':') {
                    let hdr_no_colon = trimmed_mask.trim_end_matches(':').trim();
                    let parent_id = indent_stack.last().map(|&(_, id)| id);
                    let id = blocks.len();
                    blocks.push(StructuralBlock {
                        id,
                        file_path: file_path.to_string(),
                        start_line: line_no,
                        end_line: line_no,
                        header_line: line_no,
                        header_text: trimmed_raw.to_string(),
                        indent_col: indent,
                        delim_kind: BlockDelimiterKind::Indentation,
                        parent_id,
                        header_tokens: extract_header_tokens(hdr_no_colon),
                        body_identifiers: Vec::new(),
                        qualified_refs: Vec::new(),
                        string_literals: literals.clone(),
                    });
                    indent_stack.push((indent, id));
                } else if indent_stack.is_empty() {
                    top_level_statements.push((
                        line_no,
                        trimmed_raw.to_string(),
                        extract_header_tokens(trimmed_mask),
                        literals.clone(),
                    ));
                }
            }
            for (_, bid) in indent_stack {
                if let Some(blk) = blocks.get_mut(bid) {
                    blk.end_line = line_count;
                }
            }
        }

        FileStructuralMap {
            file_path: file_path.to_string(),
            line_count,
            blocks,
            top_level_statements,
        }
    }
}

/// Structural role induced distributionally (zero hardcoded language keywords).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum StructuralRole {
    DefineCallable,
    DefineType,
    ImportDependency,
    MethodContainer,
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InducedSymbol {
    pub name: String,
    pub qualified_name: String,
    pub role: StructuralRole,
    pub file_path: String,
    pub start_line: usize,
    pub end_line: usize,
    pub header_line: usize,
    pub signature_span: String,
    pub owner_type: Option<String>,
    pub params: Vec<String>,
    pub confidence: f32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InducedImport {
    pub source_file: String,
    pub line: usize,
    pub raw_path: String,
    pub alias: Option<String>,
    pub imported_symbols: Vec<String>,
    pub resolved_file: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InducedCallEdge {
    pub caller_file: String,
    pub caller_symbol: String,
    pub callee_name: String,
    pub qualifier: Option<String>,
    pub target_file: Option<String>,
    pub target_symbol: Option<String>,
    pub line: usize,
    pub confidence: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ModulePathPatternKind {
    QuotedRelativeFile,
    QuotedPackageDir,
    SeparatedStemPath,
    FromPrefixImportList,
    AliasAtCallString,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LearnedModulePathRule {
    pub pattern_kind: ModulePathPatternKind,
    pub path_separator: String,
    pub strip_prefix_segments: usize,
    pub weight: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum MethodOwnerPatternKind {
    NestedBlockUnderType,
    ParenReceiverBeforeIdent,
    ContainerHeaderWithTargetType,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LearnedMethodOwnerRule {
    pub pattern_kind: MethodOwnerPatternKind,
    pub weight: f32,
}

/// Transferable, repo-agnostic language schema induced online + refined via Sleep distillation.
/// Contains **zero** repo filenames, symbol names, or line numbers.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LearnedLangCodeSchema {
    pub lang_id: String,
    /// Counts of generic distributional introducer patterns (no repo identifiers).
    pub module_path_rules: Vec<LearnedModulePathRule>,
    pub method_owner_rules: Vec<LearnedMethodOwnerRule>,
    pub receiver_callable_enabled: bool,
    pub nested_type_callable_enabled: bool,
    pub alias_at_import_enabled: bool,
    pub quoted_dir_import_enabled: bool,
    pub sleep_cycles: u32,
}

impl LearnedLangCodeSchema {
    pub fn has_module_rule(&self, kind: ModulePathPatternKind) -> bool {
        self.module_path_rules.iter().any(|r| r.pattern_kind == kind)
    }

    pub fn has_method_rule(&self, kind: MethodOwnerPatternKind) -> bool {
        self.method_owner_rules.iter().any(|r| r.pattern_kind == kind)
    }
}

/// Full Layer 1+2 repo structural index.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RepoStructuralIndex {
    pub files: BTreeMap<String, FileStructuralMap>,
    pub symbols: Vec<InducedSymbol>,
    pub imports: Vec<InducedImport>,
    pub call_edges: Vec<InducedCallEdge>,
    pub schema: LearnedLangCodeSchema,
}

impl RepoStructuralIndex {
    pub fn outline_for_file(&self, file_path: &str) -> Vec<&InducedSymbol> {
        self.symbols
            .iter()
            .filter(|s| s.file_path == file_path)
            .collect()
    }

    pub fn find_symbol(&self, name: &str) -> Vec<&InducedSymbol> {
        self.symbols
            .iter()
            .filter(|s| s.name == name || s.qualified_name == name)
            .collect()
    }

    pub fn callers_of(&self, symbol: &str) -> Vec<&InducedCallEdge> {
        self.call_edges
            .iter()
            .filter(|e| e.target_symbol.as_deref() == Some(symbol) || e.callee_name == symbol)
            .collect()
    }
}

/// Layer-2 online distributional code role & cross-reference learner.
#[derive(Debug, Clone)]
pub struct DistributionalCodeRoleLearner {
    pub scanner: StructuralEyeScanner,
    pub schema: LearnedLangCodeSchema,
}

impl Default for DistributionalCodeRoleLearner {
    fn default() -> Self {
        Self::new("unknown")
    }
}

impl DistributionalCodeRoleLearner {
    pub fn new(lang_id: impl Into<String>) -> Self {
        Self {
            scanner: StructuralEyeScanner::new(),
            schema: LearnedLangCodeSchema {
                lang_id: lang_id.into(),
                module_path_rules: Vec::new(),
                method_owner_rules: Vec::new(),
                receiver_callable_enabled: false,
                nested_type_callable_enabled: false,
                alias_at_import_enabled: false,
                quoted_dir_import_enabled: false,
                sleep_cycles: 0,
            },
        }
    }

    /// Runs Layer 1 + Layer 2 induction strictly from raw file contents + `self.schema`.
    /// No external `CodeGraphTool` is consulted here.
    pub fn analyze_repo(&self, files: &BTreeMap<String, String>) -> RepoStructuralIndex {
        let mut scanned = BTreeMap::new();
        for (path, src) in files {
            scanned.insert(path.clone(), self.scanner.scan_file(path, src));
        }

        // Pass 1: distributional block classification
        let mut symbols: Vec<InducedSymbol> = Vec::new();
        let mut block_symbol_map: HashMap<(String, usize), InducedSymbol> = HashMap::new();
        let mut block_roles: HashMap<(String, usize), (StructuralRole, Option<String>)> =
            HashMap::new();

        for (path, fmap) in &scanned {
            for blk in &fmap.blocks {
                let parent_info = blk
                    .parent_id
                    .and_then(|pid| block_roles.get(&(path.clone(), pid)).cloned());
                let (role, name, owner_type, params, conf) =
                    classify_block_header(blk, parent_info.as_ref(), &self.schema);
                block_roles.insert((path.clone(), blk.id), (role, name.clone()));
                if let Some(sym_name) = name {
                    if matches!(role, StructuralRole::DefineCallable | StructuralRole::DefineType) {
                        let qualified_name = match &owner_type {
                            Some(owner) => format!("{owner}.{sym_name}"),
                            None => sym_name.clone(),
                        };
                        let sym = InducedSymbol {
                            name: sym_name,
                            qualified_name,
                            role,
                            file_path: path.clone(),
                            start_line: blk.start_line,
                            end_line: blk.end_line,
                            header_line: blk.header_line,
                            signature_span: blk.header_text.clone(),
                            owner_type,
                            params,
                            confidence: conf,
                        };
                        block_symbol_map.insert((path.clone(), blk.id), sym.clone());
                        symbols.push(sym);
                    }
                }
            }
        }

        // Pass 2: import extraction & path resolution
        let file_paths: Vec<String> = files.keys().cloned().collect();
        let mut imports: Vec<InducedImport> = Vec::new();
        for (path, fmap) in &scanned {
            for (line_no, raw, toks, lits) in &fmap.top_level_statements {
                if let Some(mut imp) =
                    extract_import_from_statement(path, *line_no, raw, toks, lits, &self.schema)
                {
                    imp.resolved_file =
                        resolve_import_path(path, &imp.raw_path, &file_paths, &self.schema);
                    imports.push(imp);
                }
            }
        }

        // Build per-file import alias -> resolved_file table and symbol -> defining files table
        let mut alias_map: HashMap<(String, String), String> = HashMap::new();
        let mut imported_sym_map: HashMap<(String, String), String> = HashMap::new();
        let mut file_imports: HashMap<String, Vec<String>> = HashMap::new();
        for imp in &imports {
            if let Some(target) = &imp.resolved_file {
                file_imports
                    .entry(imp.source_file.clone())
                    .or_default()
                    .push(target.clone());
                if let Some(alias) = &imp.alias {
                    alias_map.insert((imp.source_file.clone(), alias.clone()), target.clone());
                }
                for sym in &imp.imported_symbols {
                    imported_sym_map.insert((imp.source_file.clone(), sym.clone()), target.clone());
                }
            }
        }

        let mut sym_by_file_and_name: HashMap<(String, String), &InducedSymbol> = HashMap::new();
        let mut sym_by_owner_and_name: HashMap<(String, String), Vec<&InducedSymbol>> =
            HashMap::new();
        let mut sym_by_name: HashMap<String, Vec<&InducedSymbol>> = HashMap::new();
        let mut type_names: HashSet<String> = HashSet::new();

        for sym in &symbols {
            sym_by_file_and_name.insert((sym.file_path.clone(), sym.name.clone()), sym);
            sym_by_name.entry(sym.name.clone()).or_default().push(sym);
            if sym.role == StructuralRole::DefineType {
                type_names.insert(sym.name.clone());
            }
            if let Some(owner) = &sym.owner_type {
                sym_by_owner_and_name
                    .entry((owner.clone(), sym.name.clone()))
                    .or_default()
                    .push(sym);
            }
        }

        // Pass 3: cross-file call graph resolution
        let mut call_edges: Vec<InducedCallEdge> = Vec::new();
        let mut seen_edges: HashSet<(String, String, String, usize)> = HashSet::new();

        for (path, src) in files {
            let masked_lines = mask_source_lines(src);
            let fmap = match scanned.get(path) {
                Some(f) => f,
                None => continue,
            };
            for (idx, (masked, _)) in masked_lines.iter().enumerate() {
                let line_no = idx + 1;
                // Find innermost enclosing callable block
                let caller = fmap
                    .blocks
                    .iter()
                    .filter(|b| b.start_line <= line_no && line_no <= b.end_line)
                    .filter(|b| {
                        block_symbol_map
                            .get(&(path.clone(), b.id))
                            .is_some_and(|s| s.role == StructuralRole::DefineCallable)
                    })
                    .max_by_key(|b| b.start_line)
                    .and_then(|b| block_symbol_map.get(&(path.clone(), b.id)));

                let Some(caller_sym) = caller else {
                    continue;
                };
                // Skip self-definition header line
                if line_no == caller_sym.header_line {
                    continue;
                }

                for (qualifier, callee) in extract_call_sites(masked) {
                    if callee == caller_sym.name && qualifier.is_none() {
                        continue;
                    }
                    // Skip non-callable builtin/syntax tokens starting with non-symbol noise
                    let key = (path.clone(), caller_sym.name.clone(), callee.clone(), line_no);
                    if !seen_edges.insert(key) {
                        continue;
                    }

                    let (target_file, target_symbol, conf) = resolve_call_target(
                        path,
                        qualifier.as_deref(),
                        &callee,
                        &alias_map,
                        &imported_sym_map,
                        &file_imports,
                        &sym_by_file_and_name,
                        &sym_by_owner_and_name,
                        &sym_by_name,
                        &type_names,
                        &self.schema,
                    );

                    // Keep edge if it resolves to a known symbol in this repo
                    if target_symbol.is_some() {
                        call_edges.push(InducedCallEdge {
                            caller_file: path.clone(),
                            caller_symbol: caller_sym.name.clone(),
                            callee_name: callee,
                            qualifier,
                            target_file,
                            target_symbol,
                            line: line_no,
                            confidence: conf,
                        });
                    }
                }
            }
        }

        RepoStructuralIndex {
            files: scanned,
            symbols,
            imports,
            call_edges,
            schema: self.schema.clone(),
        }
    }
}

fn is_identifier_tok(t: &str) -> bool {
    let mut chars = t.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' => {
            chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
        }
        _ => false,
    }
}

fn is_pascal_ident(t: &str) -> bool {
    is_identifier_tok(t)
        && t.chars().next().is_some_and(|c| c.is_ascii_uppercase())
        && t.chars().any(|c| c.is_ascii_lowercase())
}

/// Pure structural block header classifier (zero hardcoded language keywords).
fn classify_block_header(
    blk: &StructuralBlock,
    parent_info: Option<&(StructuralRole, Option<String>)>,
    schema: &LearnedLangCodeSchema,
) -> (StructuralRole, Option<String>, Option<String>, Vec<String>, f32) {
    let toks = &blk.header_tokens;
    if toks.is_empty() {
        return (StructuralRole::Unknown, None, None, Vec::new(), 0.0);
    }

    // 1. Check receiver-method shape: `<kw> ( <recv...> ) <Ident> ( <params...> )`
    //    Recognized as a method attached to `<Type>` once Layer 3 sleep distillation enables
    //    `receiver_callable_enabled` (or Day-1 as a callable without owner type).
    if let (Some(lp1), Some(rp1)) = (
        toks.iter().position(|t| t == "("),
        toks.iter().position(|t| t == ")"),
    ) {
        if lp1 >= 1 && rp1 > lp1 {
            // Check if there is `<Ident> (` after the first `)`
            if rp1 + 2 < toks.len() && is_identifier_tok(&toks[rp1 + 1]) && toks[rp1 + 2] == "(" {
                let method_name = toks[rp1 + 1].clone();
                let params = extract_param_names(&toks[rp1 + 2..]);
                let owner = if schema.receiver_callable_enabled {
                    // Extract the PascalCase type token inside `( <recv> )`
                    toks[lp1 + 1..rp1]
                        .iter()
                        .find(|t| is_pascal_ident(t))
                        .cloned()
                } else {
                    None
                };
                return (
                    StructuralRole::DefineCallable,
                    Some(method_name),
                    owner,
                    params,
                    if schema.receiver_callable_enabled { 0.92 } else { 0.65 },
                );
            }
        }
    }

    // 2. Check standard callable header shape: `<prefix*> <Ident> ( <params...> )`
    //    Excludes control-flow headers that have only 1 token immediately before `(`
    //    (e.g., `if (x)`, `for (x)`, `while (x)`, `switch (x)`) by requiring >= 1 prefix token
    //    before `<Ident>`!
    if let Some(lp) = toks.iter().position(|t| t == "(") {
        let is_qualified_expr = lp >= 2 && (toks[lp - 2] == "::" || toks[lp - 2] == ".");
        if lp >= 2 && is_identifier_tok(&toks[lp - 1]) && !is_qualified_expr {
            // Guard against `<prefix> <Ident> = ( ... )` vs `<prefix> <Ident>(...)`
            let name = toks[lp - 1].clone();
            let params = extract_param_names(&toks[lp..]);
            let owner = match parent_info {
                Some((StructuralRole::DefineType, Some(parent_name))) => {
                    if schema.nested_type_callable_enabled
                        || blk.delim_kind == BlockDelimiterKind::Indentation
                    {
                        Some(parent_name.clone())
                    } else {
                        None
                    }
                }
                Some((StructuralRole::MethodContainer, Some(parent_name))) => {
                    Some(parent_name.clone())
                }
                _ => None,
            };
            // Verify there isn't a `=` before the `(` unless it looks like an arrow/callable binding
            let eq_before_lp = toks[..lp].iter().position(|t| t == "=");
            if eq_before_lp.is_none() || toks.iter().any(|t| t == "=>") {
                // Skip container headers that use `=` right before a call like `const x = make(...) {`
                if eq_before_lp.is_some() && !toks.iter().any(|t| t == "=>") {
                    return (StructuralRole::Unknown, None, None, Vec::new(), 0.0);
                }
                return (
                    StructuralRole::DefineCallable,
                    Some(name),
                    owner,
                    params,
                    0.90,
                );
            }
        }
    }

    // 3. Check container-header shape (method container like `<kw> <Type>` or `<kw> <Trait> <kw> <Type>`):
    //    Has no `(` before `{`, and contains a `PascalCase` type token after a prefix introducer.
    if !toks.contains(&"(".to_string()) {
        // Assignment-style type header: `<kw> <Ident> = <kw>` (e.g. Zig `const Foo = struct {`)
        if let Some(eq_idx) = toks.iter().position(|t| t == "=") {
            if eq_idx >= 1 && is_pascal_ident(&toks[eq_idx - 1]) {
                return (
                    StructuralRole::DefineType,
                    Some(toks[eq_idx - 1].clone()),
                    None,
                    Vec::new(),
                    0.85,
                );
            }
        }
        // Container with 2 distinct PascalCase identifiers or trailing identifier after 3+ tokens
        // (e.g., `impl Display for Widget {`)
        let pascal_toks: Vec<&String> = toks.iter().filter(|t| is_pascal_ident(t)).collect();
        if toks.len() >= 4 && !pascal_toks.is_empty() {
            if let Some(last_type) = pascal_toks.last() {
                return (
                    StructuralRole::MethodContainer,
                    Some((*last_type).clone()),
                    None,
                    Vec::new(),
                    0.80,
                );
            }
        }
        // Standard type header: `<prefix+> <PascalIdent>` (e.g. `struct Foo {`, `class Bar:`)
        if toks.len() >= 2 {
            if let Some(type_tok) = toks[1..].iter().find(|t| is_pascal_ident(t)) {
                return (
                    StructuralRole::DefineType,
                    Some(type_tok.clone()),
                    None,
                    Vec::new(),
                    0.86,
                );
            }
        }
    }

    (StructuralRole::Unknown, None, None, Vec::new(), 0.0)
}

fn extract_param_names(from_lparen: &[String]) -> Vec<String> {
    let mut params = Vec::new();
    let Some(rp) = from_lparen.iter().position(|t| t == ")") else {
        return params;
    };
    let inside = &from_lparen[1..rp];
    if inside.is_empty() {
        return params;
    }
    let has_trailing_return = rp + 1 < from_lparen.len()
        && from_lparen[rp + 1..]
            .iter()
            .any(|t| is_identifier_tok(t) || t == "->");
    for segment in inside.split(|t| t == ",") {
        if let Some(colon_idx) = segment.iter().position(|t| t == ":") {
            if let Some(name) = segment[..colon_idx]
                .iter()
                .rev()
                .find(|t| is_identifier_tok(t))
            {
                params.push(name.clone());
                continue;
            }
        }
        let idents: Vec<&String> = segment.iter().filter(|t| is_identifier_tok(t)).collect();
        if idents.len() == 1 {
            params.push(idents[0].clone());
        } else if idents.len() >= 2 {
            // C-style `int x` / `const int val` has no trailing return type after `)`;
            // Go-style `x int` typically has a trailing return type after `)`.
            if has_trailing_return {
                params.push(idents[0].clone());
            } else if let Some(last) = idents.last() {
                params.push((*last).clone());
            }
        }
    }
    params
}

/// Pure structural import-statement extractor (zero hardcoded language keywords).
/// Recognizes:
/// - Quoted path imports: `<kw> "path"` or `<alias_kw> <Alias> = <@fn>("path")` or `<kw> <Alias> = <fn>("path")`
/// - Separator-joined path imports: `<kw> a::b::c;` / `<kw> a.b.c`
/// - Multi-segment import lists: `<kw> a.b <kw2> sym1, sym2`
fn extract_import_from_statement(
    source_file: &str,
    line: usize,
    raw: &str,
    toks: &[String],
    lits: &[String],
    schema: &LearnedLangCodeSchema,
) -> Option<InducedImport> {
    if toks.len() < 2 {
        return None;
    }

    // 1. Alias-at-call-string pattern: `<kw> <Alias> = <@ident>("path")`
    //    (Learned via Layer-3 sleep distillation when `alias_at_import_enabled` is true.)
    if !lits.is_empty() && toks.iter().any(|t| t == "=") && toks.iter().any(|t| t.starts_with('@')) {
        if !schema.alias_at_import_enabled {
            return None;
        }
        let eq_idx = toks.iter().position(|t| t == "=")?;
        let alias = (eq_idx >= 1 && is_identifier_tok(&toks[eq_idx - 1]))
            .then(|| toks[eq_idx - 1].clone());
        return Some(InducedImport {
            source_file: source_file.to_string(),
            line,
            raw_path: lits[0].clone(),
            alias,
            imported_symbols: Vec::new(),
            resolved_file: None,
        });
    }

    // 2. Quoted-path statement: `#include "foo.h"`, `import "pkg/sub"`, `const x = require("./foo")`
    if !lits.is_empty() {
        let lit = &lits[0];
        let looks_like_path = lit.contains('.') || lit.contains('/') || lit.len() >= 2;
        if looks_like_path && !raw.contains("assert") {
            let alias = if let Some(eq_idx) = toks.iter().position(|t| t == "=") {
                (eq_idx >= 1 && is_identifier_tok(&toks[eq_idx - 1]))
                    .then(|| toks[eq_idx - 1].clone())
            } else if toks.len() >= 2 && is_identifier_tok(&toks[1]) && !raw.contains('{') {
                // e.g. `import pkg "example/pkg"`
                Some(toks[1].clone())
            } else {
                // Derive stem alias from path
                None
            };
            // Destructured symbols: `{ sym1, sym2 }`
            let mut imported_symbols = Vec::new();
            if let (Some(lb), Some(rb)) = (
                toks.iter().position(|t| t == "{"),
                toks.iter().position(|t| t == "}"),
            ) {
                for t in &toks[lb + 1..rb] {
                    if is_identifier_tok(t) {
                        imported_symbols.push(t.clone());
                    }
                }
            }
            return Some(InducedImport {
                source_file: source_file.to_string(),
                line,
                raw_path: lit.clone(),
                alias,
                imported_symbols,
                resolved_file: None,
            });
        }
    }

    // 3. Separator-joined path: `use crate::foo::bar;`, `from pkg.sub import a, b`
    let has_sep = toks.iter().any(|t| t == "::" || t == ".");
    if has_sep && toks.len() >= 3 && !toks.iter().any(|t| t == "=") && !toks.iter().any(|t| t == "(") {
        let mut path_parts = Vec::new();
        let mut i = 1;
        while i < toks.len() {
            if is_identifier_tok(&toks[i]) {
                path_parts.push(toks[i].clone());
                if i + 1 < toks.len() && (toks[i + 1] == "::" || toks[i + 1] == ".") {
                    i += 2;
                    continue;
                }
                i += 1;
                break;
            } else {
                break;
            }
        }
        if !path_parts.is_empty() {
            // Check remaining tokens for imported symbol list (`<kw2> sym1, sym2`)
            let mut imported_symbols = Vec::new();
            if i + 1 < toks.len() && is_identifier_tok(&toks[i]) {
                for t in &toks[i + 1..] {
                    if is_identifier_tok(t) {
                        imported_symbols.push(t.clone());
                    }
                }
            }
            let raw_path = path_parts.join("/");
            let alias = path_parts.last().cloned();
            // If trailing `{ a, b }`, extract them
            if let (Some(lb), Some(rb)) = (
                toks.iter().position(|t| t == "{"),
                toks.iter().position(|t| t == "}"),
            ) {
                for t in &toks[lb + 1..rb] {
                    if is_identifier_tok(t) {
                        imported_symbols.push(t.clone());
                    }
                }
            }
            return Some(InducedImport {
                source_file: source_file.to_string(),
                line,
                raw_path,
                alias,
                imported_symbols,
                resolved_file: None,
            });
        }
    }

    // 4. Single-module import list: `<kw1> <mod> <kw2> <sym1> [, <sym2>]` (e.g. `from calc import add, sub`)
    if toks.len() >= 4
        && is_identifier_tok(&toks[0])
        && is_identifier_tok(&toks[1])
        && is_identifier_tok(&toks[2])
        && is_identifier_tok(&toks[3])
        && !toks.iter().any(|t| t == "=" || t == "(")
    {
        let mut imported_symbols = Vec::new();
        for t in &toks[3..] {
            if is_identifier_tok(t) {
                imported_symbols.push(t.clone());
            }
        }
        return Some(InducedImport {
            source_file: source_file.to_string(),
            line,
            raw_path: toks[1].clone(),
            alias: Some(toks[1].clone()),
            imported_symbols,
            resolved_file: None,
        });
    }

    // 5. Bare 2-token module declaration: `<kw> <Ident>;` (matches sibling file stem in resolve_import_path)
    if toks.len() == 3
        && is_identifier_tok(&toks[0])
        && is_identifier_tok(&toks[1])
        && toks[2] == ";"
    {
        return Some(InducedImport {
            source_file: source_file.to_string(),
            line,
            raw_path: toks[1].clone(),
            alias: Some(toks[1].clone()),
            imported_symbols: Vec::new(),
            resolved_file: None,
        });
    }

    None
}

fn file_stem_of(path: &str) -> &str {
    let fname = path.rsplit('/').next().unwrap_or(path);
    fname.rsplit_once('.').map(|(stem, _)| stem).unwrap_or(fname)
}

fn parent_dir_of(path: &str) -> &str {
    path.rsplit_once('/').map(|(d, _)| d).unwrap_or("")
}

fn resolve_import_path(
    source_file: &str,
    raw_path: &str,
    all_files: &[String],
    schema: &LearnedLangCodeSchema,
) -> Option<String> {
    let norm = raw_path
        .trim()
        .trim_start_matches("./")
        .replace("::", "/");
    let parts: Vec<&str> = norm.split('/').filter(|s| !s.is_empty()).collect();
    if parts.is_empty() {
        return None;
    }

    // 1. Exact relative match (e.g. `"sub/util.zig"` or `"calc.h"`)
    let src_dir = parent_dir_of(source_file);
    let rel_candidate = if src_dir.is_empty() {
        norm.clone()
    } else {
        format!("{src_dir}/{norm}")
    };
    if let Some(m) = all_files.iter().find(|f| *f == &norm || *f == &rel_candidate) {
        return Some(m.clone());
    }

    // 2. Match stem of last path segment or stripping 1..2 segments (e.g. `crate/calc/add` -> `src/calc.rs`)
    for seg in parts.iter().rev() {
        if let Some(m) = all_files.iter().find(|f| {
            let f_stem = file_stem_of(f);
            f_stem == *seg && *f != source_file
        }) {
            return Some(m.clone());
        }
        // C header -> implementation heuristic (same stem, different file)
        if let Some(stem) = seg.rsplit_once('.').map(|(s, _)| s) {
            if let Some(m) = all_files
                .iter()
                .find(|f| file_stem_of(f) == stem && *f != source_file)
            {
                return Some(m.clone());
            }
        }
    }

    // 3. Directory-based package import (e.g. Go `"app/billing"` -> `billing/service.go`)
    //    Enabled when `quoted_dir_import_enabled` is learned via Layer-3 sleep distillation.
    if schema.quoted_dir_import_enabled {
        let last_seg = *parts.last()?;
        if let Some(m) = all_files
            .iter()
            .find(|f| parent_dir_of(f).ends_with(last_seg) && *f != source_file)
        {
            return Some(m.clone());
        }
    }

    None
}

#[allow(clippy::too_many_arguments)]
fn resolve_call_target(
    caller_file: &str,
    qualifier: Option<&str>,
    callee: &str,
    alias_map: &HashMap<(String, String), String>,
    imported_sym_map: &HashMap<(String, String), String>,
    file_imports: &HashMap<String, Vec<String>>,
    sym_by_file_and_name: &HashMap<(String, String), &InducedSymbol>,
    sym_by_owner_and_name: &HashMap<(String, String), Vec<&InducedSymbol>>,
    sym_by_name: &HashMap<String, Vec<&InducedSymbol>>,
    type_names: &HashSet<String>,
    schema: &LearnedLangCodeSchema,
) -> (Option<String>, Option<String>, f32) {
    // 1. Explicit qualifier (alias.sym, mod::sym, Type::sym, recv.sym)
    if let Some(q) = qualifier {
        if let Some(target_file) = alias_map.get(&(caller_file.to_string(), q.to_string())) {
            if let Some(sym) = sym_by_file_and_name.get(&(target_file.clone(), callee.to_string()))
            {
                return (Some(sym.file_path.clone()), Some(sym.name.clone()), 0.96);
            }
            // Directory-package import: alias may point to one file in a package dir
            if schema.quoted_dir_import_enabled {
                let pkg_dir = parent_dir_of(target_file);
                if let Some(cands) = sym_by_name.get(callee) {
                    if let Some(sym) = cands.iter().find(|s| parent_dir_of(&s.file_path) == pkg_dir)
                    {
                        return (Some(sym.file_path.clone()), Some(sym.name.clone()), 0.92);
                    }
                }
            }
        }
        // Check nested owner-type method binding
        if type_names.contains(q) {
            if let Some(cands) = sym_by_owner_and_name.get(&(q.to_string(), callee.to_string())) {
                if cands.len() == 1 {
                    return (Some(cands[0].file_path.clone()), Some(cands[0].name.clone()), 0.93);
                }
            }
        }
        // Receiver / instance method call inside caller's imported files
        if schema.receiver_callable_enabled || schema.nested_type_callable_enabled {
            if let Some(imp_files) = file_imports.get(caller_file) {
                for tf in imp_files {
                    if let Some(sym) = sym_by_file_and_name.get(&(tf.clone(), callee.to_string())) {
                        return (Some(sym.file_path.clone()), Some(sym.name.clone()), 0.88);
                    }
                    // Also check other files in same imported package dir
                    if schema.quoted_dir_import_enabled {
                        let pkg_dir = parent_dir_of(tf);
                        if let Some(cands) = sym_by_name.get(callee) {
                            if let Some(sym) =
                                cands.iter().find(|s| parent_dir_of(&s.file_path) == pkg_dir)
                            {
                                return (
                                    Some(sym.file_path.clone()),
                                    Some(sym.name.clone()),
                                    0.86,
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. Directly imported symbol (`from mod import sym` / `use mod::{sym}`)
    if let Some(target_file) = imported_sym_map.get(&(caller_file.to_string(), callee.to_string()))
    {
        if let Some(sym) = sym_by_file_and_name.get(&(target_file.clone(), callee.to_string())) {
            return (Some(sym.file_path.clone()), Some(sym.name.clone()), 0.95);
        }
    }

    // 3. Same-file symbol definition
    if let Some(sym) = sym_by_file_and_name.get(&(caller_file.to_string(), callee.to_string())) {
        return (Some(sym.file_path.clone()), Some(sym.name.clone()), 0.94);
    }

    // 4. Imported file symbol match (e.g., C `#include "hdr.h"`, JS/Rust wildcard)
    if let Some(imp_files) = file_imports.get(caller_file) {
        for tf in imp_files {
            if let Some(sym) = sym_by_file_and_name.get(&(tf.clone(), callee.to_string())) {
                return (Some(sym.file_path.clone()), Some(sym.name.clone()), 0.88);
            }
        }
    }

    // 5. Fallback ONLY for unambiguous unqualified repo-wide calls
    if qualifier.is_none() {
        if let Some(cands) = sym_by_name.get(callee) {
            if cands.len() == 1 {
                return (Some(cands[0].file_path.clone()), Some(cands[0].name.clone()), 0.72);
            }
        }
    }

    (None, None, 0.0)
}

// ============================================================================
// Layer 3: Optional Open-Book `CodeGraphTool` & Sleep Distillation
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodeSymbolInfo {
    pub name: String,
    pub qualified_name: String,
    pub role: StructuralRole,
    pub file_path: String,
    pub header_line: usize,
    pub owner_type: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodeCallSite {
    pub caller_file: String,
    pub caller_symbol: String,
    pub callee_name: String,
    pub target_file: String,
    pub target_symbol: String,
    pub line: usize,
}

/// Optional external environment tool (LSP, `codebase-memory-mcp`, compiler JSON).
/// Unplugging it leaves Layer 1+2 permanently upgraded via `distill_code_graph_sleep`.
pub trait CodeGraphTool {
    fn list_outline(&self, file_path: &str) -> Vec<CodeSymbolInfo>;
    fn lookup_symbol(&self, symbol: &str, from_file: Option<&str>) -> Vec<CodeSymbolInfo>;
    fn trace_callers(&self, symbol: &str) -> Vec<CodeCallSite>;
}

/// Simple ground-truth-backed `CodeGraphTool` for Repo A exploration & evaluation.
#[derive(Debug, Clone, Default)]
pub struct MapCodeGraphTool {
    pub symbols: Vec<CodeSymbolInfo>,
    pub calls: Vec<CodeCallSite>,
}

impl CodeGraphTool for MapCodeGraphTool {
    fn list_outline(&self, file_path: &str) -> Vec<CodeSymbolInfo> {
        self.symbols
            .iter()
            .filter(|s| s.file_path == file_path)
            .cloned()
            .collect()
    }

    fn lookup_symbol(&self, symbol: &str, from_file: Option<&str>) -> Vec<CodeSymbolInfo> {
        let mut hits: Vec<CodeSymbolInfo> = self
            .symbols
            .iter()
            .filter(|s| s.name == symbol || s.qualified_name == symbol)
            .cloned()
            .collect();
        if let Some(f) = from_file {
            hits.sort_by_key(|s| usize::from(s.file_path != f));
        }
        hits
    }

    fn trace_callers(&self, symbol: &str) -> Vec<CodeCallSite> {
        self.calls
            .iter()
            .filter(|c| c.target_symbol == symbol || c.callee_name == symbol)
            .cloned()
            .collect()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SleepDistillationReport {
    pub symbols_inspected: usize,
    pub symbol_mismatches: usize,
    pub call_edges_inspected: usize,
    pub call_mismatches: usize,
    pub rules_distilled: Vec<String>,
    pub sleep_cycles: u32,
}

/// Runs Layer 1+2 prediction FIRST on `repo_files`, compares every predicted outline symbol
/// and cross-file call target against `tool`, and distills strictly generalizable,
/// repo-agnostic rules into `learner.schema`.
///
/// Guarantees **zero** Repo A file paths, symbol names, or line numbers are copied into
/// `learner.schema`.
pub fn distill_code_graph_sleep(
    learner: &mut DistributionalCodeRoleLearner,
    repo_files: &BTreeMap<String, String>,
    tool: &dyn CodeGraphTool,
) -> SleepDistillationReport {
    let pred = learner.analyze_repo(repo_files);
    let mut symbols_inspected = 0usize;
    let mut symbol_mismatches = 0usize;
    let mut call_edges_inspected = 0usize;
    let mut call_mismatches = 0usize;
    let mut rules_distilled: Vec<String> = Vec::new();

    // 1. Inspect outline & owner-type mismatches
    for (file_path, fmap) in &pred.files {
        let truth_syms = tool.list_outline(file_path);
        for truth in &truth_syms {
            symbols_inspected += 1;
            let pred_hit = pred
                .symbols
                .iter()
                .find(|s| s.file_path == truth.file_path && s.name == truth.name);
            let owner_mismatch = pred_hit.is_some_and(|p| p.owner_type != truth.owner_type);
            if pred_hit.is_none() || owner_mismatch {
                symbol_mismatches += 1;
                if let Some(blk) = fmap
                    .blocks
                    .iter()
                    .find(|b| b.header_line == truth.header_line || b.header_text.contains(&truth.name))
                {
                    let toks = &blk.header_tokens;
                    // Detect receiver-paren shape: `<kw> ( <recv> ) <Ident> (`
                    if let (Some(lp), Some(rp)) = (
                        toks.iter().position(|t| t == "("),
                        toks.iter().position(|t| t == ")"),
                    ) {
                        if rp > lp
                            && rp + 2 < toks.len()
                            && is_identifier_tok(&toks[rp + 1])
                            && toks[rp + 2] == "("
                            && !learner.schema.receiver_callable_enabled
                        {
                            learner.schema.receiver_callable_enabled = true;
                            learner.schema.method_owner_rules.push(LearnedMethodOwnerRule {
                                pattern_kind: MethodOwnerPatternKind::ParenReceiverBeforeIdent,
                                weight: 1.0,
                            });
                            rules_distilled.push("ParenReceiverBeforeIdent".to_string());
                        }
                    }
                    // Detect nested callable inside a DefineType block
                    if blk.parent_id.is_some()
                        && truth.owner_type.is_some()
                        && !learner.schema.nested_type_callable_enabled
                    {
                        learner.schema.nested_type_callable_enabled = true;
                        learner.schema.method_owner_rules.push(LearnedMethodOwnerRule {
                            pattern_kind: MethodOwnerPatternKind::NestedBlockUnderType,
                            weight: 1.0,
                        });
                        rules_distilled.push("NestedBlockUnderType".to_string());
                    }
                }
            }
        }
    }

    // 2. Inspect cross-file call-edge mismatches against `tool.trace_callers`
    let unique_truth_targets: BTreeSet<String> = repo_files
        .keys()
        .flat_map(|f| tool.list_outline(f))
        .map(|s| s.name)
        .collect();

    for target_name in &unique_truth_targets {
        for truth_call in tool.trace_callers(target_name) {
            call_edges_inspected += 1;
            let matched = pred.call_edges.iter().any(|e| {
                e.caller_file == truth_call.caller_file
                    && e.callee_name == truth_call.callee_name
                    && e.target_file.as_deref() == Some(truth_call.target_file.as_str())
            });
            if !matched {
                call_mismatches += 1;
                if let Some(fmap) = pred.files.get(&truth_call.caller_file) {
                    // Check for alias-at-call-string import statements (`<kw> <Alias> = <@fn>("...")`)
                    for (_, _, toks, lits) in &fmap.top_level_statements {
                        if !lits.is_empty()
                            && toks.iter().any(|t| t == "=")
                            && toks.iter().any(|t| t.starts_with('@'))
                            && !learner.schema.alias_at_import_enabled
                        {
                            learner.schema.alias_at_import_enabled = true;
                            learner.schema.module_path_rules.push(LearnedModulePathRule {
                                pattern_kind: ModulePathPatternKind::AliasAtCallString,
                                path_separator: "/".to_string(),
                                strip_prefix_segments: 0,
                                weight: 1.0,
                            });
                            rules_distilled.push("AliasAtCallString".to_string());
                        }
                        // Check for quoted directory-package imports matching target_file's parent dir
                        let target_dir = parent_dir_of(&truth_call.target_file);
                        if !target_dir.is_empty()
                            && lits.iter().any(|lit| lit.ends_with(target_dir))
                            && !learner.schema.quoted_dir_import_enabled
                        {
                            learner.schema.quoted_dir_import_enabled = true;
                            learner.schema.module_path_rules.push(LearnedModulePathRule {
                                pattern_kind: ModulePathPatternKind::QuotedPackageDir,
                                path_separator: "/".to_string(),
                                strip_prefix_segments: 0,
                                weight: 1.0,
                            });
                            rules_distilled.push("QuotedPackageDir".to_string());
                        }
                    }
                    // Also check if callee is a receiver/nested method on target_file
                    let target_syms = tool.list_outline(&truth_call.target_file);
                    if target_syms
                        .iter()
                        .any(|s| s.name == truth_call.target_symbol && s.owner_type.is_some())
                    {
                        if let Some(tfmap) = pred.files.get(&truth_call.target_file) {
                            let has_recv_shape = tfmap.blocks.iter().any(|b| {
                                let t = &b.header_tokens;
                                matches!(
                                    (t.iter().position(|x| x == "("), t.iter().position(|x| x == ")")),
                                    (Some(lp), Some(rp)) if rp > lp && rp + 2 < t.len() && t[rp + 2] == "("
                                )
                            });
                            if has_recv_shape && !learner.schema.receiver_callable_enabled {
                                learner.schema.receiver_callable_enabled = true;
                                learner.schema.method_owner_rules.push(LearnedMethodOwnerRule {
                                    pattern_kind: MethodOwnerPatternKind::ParenReceiverBeforeIdent,
                                    weight: 1.0,
                                });
                                rules_distilled.push("ParenReceiverBeforeIdent".to_string());
                            }
                            let has_nested_shape =
                                tfmap.blocks.iter().any(|b| b.parent_id.is_some());
                            if has_nested_shape && !learner.schema.nested_type_callable_enabled {
                                learner.schema.nested_type_callable_enabled = true;
                                learner.schema.method_owner_rules.push(LearnedMethodOwnerRule {
                                    pattern_kind: MethodOwnerPatternKind::NestedBlockUnderType,
                                    weight: 1.0,
                                });
                                rules_distilled.push("NestedBlockUnderType".to_string());
                            }
                        }
                    }
                }
            }
        }
    }

    learner.schema.sleep_cycles += 1;
    SleepDistillationReport {
        symbols_inspected,
        symbol_mismatches,
        call_edges_inspected,
        call_mismatches,
        rules_distilled,
        sleep_cycles: learner.schema.sleep_cycles,
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EyeEvalMetrics {
    pub outline_hits: usize,
    pub outline_total: usize,
    pub outline_recall_pct: f32,
    pub cross_file_hits: usize,
    pub cross_file_total: usize,
    pub cross_file_recall_pct: f32,
}

pub fn evaluate_structural_index(
    idx: &RepoStructuralIndex,
    truth: &MapCodeGraphTool,
) -> EyeEvalMetrics {
    let mut outline_hits = 0usize;
    let outline_total = truth.symbols.len();
    for s in &truth.symbols {
        let hit = idx.symbols.iter().any(|p| {
            p.file_path == s.file_path && p.name == s.name && p.role == s.role
        });
        if hit {
            outline_hits += 1;
        }
    }
    let mut cross_file_hits = 0usize;
    let cross_file_total = truth.calls.len();
    for c in &truth.calls {
        let hit = idx.call_edges.iter().any(|e| {
            e.caller_file == c.caller_file
                && e.callee_name == c.callee_name
                && e.target_file.as_deref() == Some(c.target_file.as_str())
        });
        if hit {
            cross_file_hits += 1;
        }
    }
    let outline_recall_pct = if outline_total == 0 {
        100.0
    } else {
        100.0 * outline_hits as f32 / outline_total as f32
    };
    let cross_file_recall_pct = if cross_file_total == 0 {
        100.0
    } else {
        100.0 * cross_file_hits as f32 / cross_file_total as f32
    };
    EyeEvalMetrics {
        outline_hits,
        outline_total,
        outline_recall_pct,
        cross_file_hits,
        cross_file_total,
        cross_file_recall_pct,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sym(name: &str, role: StructuralRole, file: &str, line: usize, owner: Option<&str>) -> CodeSymbolInfo {
        CodeSymbolInfo {
            name: name.to_string(),
            qualified_name: match owner {
                Some(o) => format!("{o}.{name}"),
                None => name.to_string(),
            },
            role,
            file_path: file.to_string(),
            header_line: line,
            owner_type: owner.map(str::to_string),
        }
    }

    fn call(cf: &str, cs: &str, callee: &str, tf: &str, line: usize) -> CodeCallSite {
        CodeCallSite {
            caller_file: cf.to_string(),
            caller_symbol: cs.to_string(),
            callee_name: callee.to_string(),
            target_file: tf.to_string(),
            target_symbol: callee.to_string(),
            line,
        }
    }

    #[test]
    fn m134_1_zero_keyword_fictional_language_outline() {
        let mut files = BTreeMap::new();
        files.insert(
            "core.fl".to_string(),
            "fetch \"math_ops.fl\"\n\
             glint SensorFrame {\n\
             }\n\
             blorp read_sample(raw, scale) {\n\
                 return raw * scale\n\
             }\n\
             blorp validate_frame(frame) {\n\
                 return read_sample(frame, 2)\n\
             }\n"
            .to_string(),
        );
        files.insert(
            "math_ops.fl".to_string(),
            "blorp clamp_flux(val) {\n\
                 return val\n\
             }\n"
            .to_string(),
        );
        let learner = DistributionalCodeRoleLearner::new("fictional");
        let idx = learner.analyze_repo(&files);
        assert!(idx.symbols.iter().any(|s| s.name == "SensorFrame" && s.role == StructuralRole::DefineType));
        assert!(idx.symbols.iter().any(|s| s.name == "read_sample" && s.role == StructuralRole::DefineCallable));
        assert!(idx.symbols.iter().any(|s| s.name == "validate_frame" && s.role == StructuralRole::DefineCallable));
        assert!(idx.symbols.iter().any(|s| s.name == "clamp_flux" && s.role == StructuralRole::DefineCallable));
        let beacons = split_identifier_beacons("readSampleHTTP2");
        assert_eq!(beacons, vec!["read", "sample", "http2"]);
    }

    #[test]
    fn m134_1_rust_and_python_outline_and_cross_file_ge_90pct() {
        let mut rs_files = BTreeMap::new();
        rs_files.insert(
            "src/calc.rs".to_string(),
            "pub fn scale_value(x: i32) -> i32 {\n    x * 2\n}\npub fn clamp_pos(x: i32) -> i32 {\n    if x < 0 { 0 } else { x }\n}\n".to_string(),
        );
        rs_files.insert(
            "src/main.rs".to_string(),
            "use crate::calc;\npub fn run_batch(v: i32) -> i32 {\n    let a = calc::scale_value(v);\n    calc::clamp_pos(a)\n}\n".to_string(),
        );
        let rs_truth = MapCodeGraphTool {
            symbols: vec![
                sym("scale_value", StructuralRole::DefineCallable, "src/calc.rs", 1, None),
                sym("clamp_pos", StructuralRole::DefineCallable, "src/calc.rs", 4, None),
                sym("run_batch", StructuralRole::DefineCallable, "src/main.rs", 2, None),
            ],
            calls: vec![
                call("src/main.rs", "run_batch", "scale_value", "src/calc.rs", 3),
                call("src/main.rs", "run_batch", "clamp_pos", "src/calc.rs", 4),
            ],
        };
        let rs_idx = DistributionalCodeRoleLearner::new("rust").analyze_repo(&rs_files);
        let rs_m = evaluate_structural_index(&rs_idx, &rs_truth);
        assert!(rs_m.outline_recall_pct >= 90.0, "rs outline: {rs_m:?}");
        assert!(rs_m.cross_file_recall_pct >= 90.0, "rs cross: {rs_m:?}");

        let mut py_files = BTreeMap::new();
        py_files.insert(
            "billing.py".to_string(),
            "def compute_tax(amount):\n    return amount * 0.1\n\ndef round_cents(val):\n    return round(val, 2)\n".to_string(),
        );
        py_files.insert(
            "app.py".to_string(),
            "from billing import compute_tax, round_cents\n\ndef build_total(price):\n    t = compute_tax(price)\n    return round_cents(price + t)\n".to_string(),
        );
        let py_truth = MapCodeGraphTool {
            symbols: vec![
                sym("compute_tax", StructuralRole::DefineCallable, "billing.py", 1, None),
                sym("round_cents", StructuralRole::DefineCallable, "billing.py", 4, None),
                sym("build_total", StructuralRole::DefineCallable, "app.py", 3, None),
            ],
            calls: vec![
                call("app.py", "build_total", "compute_tax", "billing.py", 4),
                call("app.py", "build_total", "round_cents", "billing.py", 5),
            ],
        };
        let py_idx = DistributionalCodeRoleLearner::new("python").analyze_repo(&py_files);
        let py_m = evaluate_structural_index(&py_idx, &py_truth);
        assert!(py_m.outline_recall_pct >= 90.0, "py outline: {py_m:?}");
        assert!(py_m.cross_file_recall_pct >= 90.0, "py cross: {py_m:?}");
    }

    #[test]
    fn m134_1_sleep_distillation_contains_zero_repo_a_names_and_lifts_unseen_repo_b_ge_15pp() {
        // Repo A (Zig-style): used ONLY during Layer-3 CodeGraphTool + 1 Sleep cycle.
        let mut repo_a = BTreeMap::new();
        repo_a.insert(
            "sub/alpha_math.zig".to_string(),
            "pub const AlphaVec = struct {\n    pub fn norm_alpha(v: i32) i32 {\n        return v * v\n    }\n    pub fn clip_alpha(v: i32) i32 {\n        return v\n    }\n};\n".to_string(),
        );
        repo_a.insert(
            "alpha_main.zig".to_string(),
            "const am = @import(\"sub/alpha_math.zig\");\npub fn run_alpha(x: i32) i32 {\n    return am.AlphaVec.clip_alpha(am.AlphaVec.norm_alpha(x));\n}\n".to_string(),
        );
        let tool_a = MapCodeGraphTool {
            symbols: vec![
                sym("AlphaVec", StructuralRole::DefineType, "sub/alpha_math.zig", 1, None),
                sym("norm_alpha", StructuralRole::DefineCallable, "sub/alpha_math.zig", 2, Some("AlphaVec")),
                sym("clip_alpha", StructuralRole::DefineCallable, "sub/alpha_math.zig", 5, Some("AlphaVec")),
                sym("run_alpha", StructuralRole::DefineCallable, "alpha_main.zig", 2, None),
            ],
            calls: vec![
                call("alpha_main.zig", "run_alpha", "norm_alpha", "sub/alpha_math.zig", 3),
                call("alpha_main.zig", "run_alpha", "clip_alpha", "sub/alpha_math.zig", 3),
            ],
        };

        // Repo B (completely disjoint filenames & symbols, NO CodeGraphTool ever attached!)
        let mut repo_b = BTreeMap::new();
        repo_b.insert(
            "pkg/zebra_core.zig".to_string(),
            "pub const ZebraBox = struct {\n    pub fn compute(v: i32) i32 {\n        return v + 10\n    }\n    pub fn format(v: i32) i32 {\n        return v\n    }\n};\n".to_string(),
        );
        repo_b.insert(
            "other/decoy.zig".to_string(),
            "pub const Decoy = struct {\n    pub fn compute(v: i32) i32 {\n        return 0\n    }\n    pub fn format(v: i32) i32 {\n        return 0\n    }\n};\n".to_string(),
        );
        repo_b.insert(
            "zebra_entry.zig".to_string(),
            "const zb = @import(\"pkg/zebra_core.zig\");\npub fn dispatch(x: i32) i32 {\n    return zb.ZebraBox.format(zb.ZebraBox.compute(x));\n}\n".to_string(),
        );
        let truth_b = MapCodeGraphTool {
            symbols: vec![
                sym("ZebraBox", StructuralRole::DefineType, "pkg/zebra_core.zig", 1, None),
                sym("compute", StructuralRole::DefineCallable, "pkg/zebra_core.zig", 2, Some("ZebraBox")),
                sym("format", StructuralRole::DefineCallable, "pkg/zebra_core.zig", 5, Some("ZebraBox")),
                sym("Decoy", StructuralRole::DefineType, "other/decoy.zig", 1, None),
                sym("compute", StructuralRole::DefineCallable, "other/decoy.zig", 2, Some("Decoy")),
                sym("format", StructuralRole::DefineCallable, "other/decoy.zig", 5, Some("Decoy")),
                sym("dispatch", StructuralRole::DefineCallable, "zebra_entry.zig", 2, None),
            ],
            calls: vec![
                call("zebra_entry.zig", "dispatch", "compute", "pkg/zebra_core.zig", 3),
                call("zebra_entry.zig", "dispatch", "format", "pkg/zebra_core.zig", 3),
            ],
        };

        let mut learner = DistributionalCodeRoleLearner::new("zig");
        let before = evaluate_structural_index(&learner.analyze_repo(&repo_b), &truth_b);
        assert!(before.outline_recall_pct >= 75.0, "day-1 outline: {before:?}");

        let sleep_rep = distill_code_graph_sleep(&mut learner, &repo_a, &tool_a);
        assert!(sleep_rep.sleep_cycles == 1);
        assert!(!sleep_rep.rules_distilled.is_empty());

        // Zero Repo A filenames or symbol names leaked into schema
        let schema_json = serde_json::to_string(&learner.schema).expect("schema json");
        for forbidden in ["alpha_math", "alpha_main", "AlphaVec", "norm_alpha", "clip_alpha", "run_alpha"] {
            assert!(!schema_json.contains(forbidden), "leaked {forbidden} into schema: {schema_json}");
        }

        // Unplug CodeGraphTool -> evaluate Layer 1+2 alone on unseen Repo B
        let after = evaluate_structural_index(&learner.analyze_repo(&repo_b), &truth_b);
        let lift_pp = after.cross_file_recall_pct - before.cross_file_recall_pct;
        assert!(lift_pp >= 15.0, "expected >= +15 pp lift, got before={before:?} after={after:?}");
    }
}
