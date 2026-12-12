//! Zero-dependency local Document/Code RAG indexer and safe local Coding Agent tools.
//!
//! Powers `bitnet-tryte rag <path> "<question>"` and `bitnet-tryte agent "<task>"`
//! using 0 external crates.

use crate::chain::{ModelChain, VaultChunk};
use crate::gguf_model::GgufBitnetModel;
use crate::json::parse_json;
use crate::tmac::TmacPool;
use crate::vision::extract_pdf_text;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Component, Path, PathBuf};

/// A single indexed text chunk with exact 1-based line numbers for `[source:L1-L18]` citations.
#[derive(Clone, Debug)]
pub struct DocChunk {
    pub source: String,
    pub start_line: usize,
    pub end_line: usize,
    pub text: String,
    pub embedding: Vec<f32>,
    pub tokens: HashSet<String>,
}

/// Ranked retrieval result from [`RagIndex::search`].
#[derive(Clone, Debug)]
pub struct RagHit {
    pub chunk: DocChunk,
    pub score: f32,
    pub cosine: f32,
    pub lexical: f32,
}

/// Hybrid dense + IDF lexical local document index.
#[derive(Clone, Debug)]
pub struct RagIndex {
    pub chunks: Vec<DocChunk>,
    pub file_count: usize,
    pub idf: HashMap<String, f32>,
}

const SKIP_DIRS: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    "dist",
    "build",
    ".next",
    ".cache",
];

const TEXT_EXTS: &[&str] = &[
    "txt", "md", "markdown", "rs", "py", "js", "mjs", "cjs", "ts", "tsx", "jsx", "json", "toml",
    "yaml", "yml", "csv", "c", "h", "cpp", "hpp", "cc", "go", "java", "kt", "swift", "sh", "ps1",
    "html", "css", "sql", "xml", "ini", "cfg", "env", "tex", "lean", "v", "sv", "wgsl", "cff",
    "pdf",
];

/// Tokenize text into lowercase alphanumeric words (>= 2 chars) for lexical IDF scoring.
pub fn tokenize_words(text: &str) -> HashSet<String> {
    let mut out = HashSet::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            cur.push(ch.to_ascii_lowercase());
        } else if !cur.is_empty() {
            if cur.len() >= 2 {
                out.insert(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
    }
    if cur.len() >= 2 {
        out.insert(cur);
    }
    out
}

fn is_likely_text_file(path: &Path) -> bool {
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        let lower = ext.to_ascii_lowercase();
        if TEXT_EXTS.contains(&lower.as_str()) {
            return true;
        }
        return false;
    }
    // Allow extensionless README / LICENSE / Dockerfile / Makefile
    if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
        let upper = name.to_ascii_uppercase();
        return matches!(upper.as_str(), "README" | "LICENSE" | "MAKEFILE" | "DOCKERFILE");
    }
    false
}

/// Recursively collect up to `max_files` text files from a file or directory path.
pub fn collect_text_files(path: &Path, max_files: usize) -> Result<Vec<PathBuf>, String> {
    if !path.exists() {
        return Err(format!("path does not exist: {}", path.display()));
    }
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    let mut files = Vec::new();
    let mut stack = vec![path.to_path_buf()];
    while let Some(dir) = stack.pop() {
        if files.len() >= max_files {
            break;
        }
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        let mut sub_entries: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|x| x.path())).collect();
        sub_entries.sort();
        for entry in sub_entries {
            if files.len() >= max_files {
                break;
            }
            if entry.is_dir() {
                if let Some(name) = entry.file_name().and_then(|n| n.to_str()) {
                    if SKIP_DIRS.contains(&name) || name.starts_with('.') {
                        continue;
                    }
                }
                stack.push(entry);
            } else if entry.is_file() && is_likely_text_file(&entry) {
                if let Ok(md) = fs::metadata(&entry) {
                    if md.len() > 0 && md.len() <= 1_048_576 {
                        files.push(entry);
                    }
                }
            }
        }
    }
    Ok(files)
}

/// Split file contents into overlapping line-bounded chunks preserving 1-based line numbers.
pub fn chunk_lines(
    source: &str,
    content: &str,
    max_chars: usize,
    overlap_lines: usize,
) -> Vec<DocChunk> {
    let lines: Vec<&str> = content.lines().collect();
    if lines.is_empty() {
        return Vec::new();
    }
    let max_c = max_chars.max(120);
    let mut out = Vec::new();
    let mut idx = 0usize;
    while idx < lines.len() {
        let start = idx;
        let mut chars = 0usize;
        let mut buf = String::new();
        while idx < lines.len() {
            let line = lines[idx];
            if !buf.is_empty() && chars + line.len() + 1 > max_c {
                break;
            }
            if !buf.is_empty() {
                buf.push('\n');
                chars += 1;
            }
            buf.push_str(line);
            chars += line.len();
            idx += 1;
            if chars >= max_c {
                break;
            }
        }
        let trimmed = buf.trim();
        if !trimmed.is_empty() {
            out.push(DocChunk {
                source: source.to_string(),
                start_line: start + 1,
                end_line: idx,
                text: trimmed.to_string(),
                embedding: Vec::new(),
                tokens: tokenize_words(trimmed),
            });
        }
        if idx >= lines.len() {
            break;
        }
        let step_back = overlap_lines.min(idx.saturating_sub(start).saturating_sub(1));
        idx -= step_back;
    }
    out
}

fn compute_idf(chunks: &[DocChunk]) -> HashMap<String, f32> {
    let n = chunks.len().max(1) as f32;
    let mut df: HashMap<String, usize> = HashMap::new();
    for c in chunks {
        for tok in &c.tokens {
            *df.entry(tok.clone()).or_insert(0) += 1;
        }
    }
    df.into_iter()
        .map(|(k, d)| (k, ((n + 1.0) / (d as f32 + 1.0)).ln() + 1.0))
        .collect()
}

fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn lexical_idf_score(query_tokens: &HashSet<String>, chunk: &DocChunk, idf: &HashMap<String, f32>) -> f32 {
    if query_tokens.is_empty() {
        return 0.0;
    }
    let mut denom = 0.0f32;
    let mut num = 0.0f32;
    for q in query_tokens {
        let w = *idf.get(q).unwrap_or(&1.5);
        denom += w;
        if chunk.tokens.contains(q) {
            num += w;
        }
    }
    if denom > 0.0 {
        num / denom
    } else {
        0.0
    }
}

fn read_file_text_or_pdf(path: &Path) -> Option<String> {
    let bytes = fs::read(path).ok()?;
    let is_pdf = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.eq_ignore_ascii_case("pdf"))
        .unwrap_or(false);
    if is_pdf {
        extract_pdf_text(&bytes).ok().filter(|t| !t.trim().is_empty())
    } else {
        if bytes.iter().take(512).any(|&b| b == 0) {
            return None;
        }
        Some(String::from_utf8_lossy(&bytes).into_owned())
    }
}

impl RagIndex {
    /// Convert all chunks into portable `.tchain` `VaultChunk`s.
    pub fn to_vault_chunks(&self) -> Vec<VaultChunk> {
        self.chunks
            .iter()
            .map(|c| VaultChunk {
                source: c.source.clone(),
                start_line: c.start_line,
                end_line: c.end_line,
                text: c.text.clone(),
                embedding: c.embedding.clone(),
            })
            .collect()
    }

    /// Reconstruct a live [`RagIndex`] directly from verified `.tchain` `RAG_VAULT` chunks (instant, 0 re-indexing!).
    pub fn from_vault_chunks(vchunks: Vec<VaultChunk>) -> Self {
        let mut files = HashSet::new();
        let chunks: Vec<DocChunk> = vchunks
            .into_iter()
            .map(|vc| {
                files.insert(vc.source.clone());
                let tokens = tokenize_words(&vc.text);
                DocChunk {
                    source: vc.source,
                    start_line: vc.start_line,
                    end_line: vc.end_line,
                    text: vc.text,
                    embedding: vc.embedding,
                    tokens,
                }
            })
            .collect();
        let idf = compute_idf(&chunks);
        Self {
            chunks,
            file_count: files.len(),
            idf,
        }
    }

    /// Two-stage hybrid RAG over a local file or directory (including `.pdf`!):
    /// 1. Instant IDF/lexical pre-filter across up to `max_chunks` chunks (zero LLM overhead).
    /// 2. Full dense `model.embed_text()` reranking on the top candidate pool + query.
    pub fn build_for_query(
        path: &Path,
        query: &str,
        model: &GgufBitnetModel,
        pool: &TmacPool,
        max_chunks: usize,
        rerank_k: usize,
        mut on_progress: impl FnMut(usize, usize),
    ) -> Result<(Self, Vec<RagHit>), String> {
        let files = collect_text_files(path, 128)?;
        if files.is_empty() {
            return Err(format!("no supported text/code files found in {}", path.display()));
        }
        let base_dir = if path.is_dir() {
            path.to_path_buf()
        } else {
            path.parent().unwrap_or_else(|| Path::new(".")).to_path_buf()
        };
        let mut raw_chunks = Vec::new();
        for f in &files {
            if raw_chunks.len() >= max_chunks {
                break;
            }
            let Some(content) = read_file_text_or_pdf(f) else {
                continue;
            };
            let rel = f
                .strip_prefix(&base_dir)
                .unwrap_or(f)
                .to_string_lossy()
                .replace('\\', "/");
            let file_chunks = chunk_lines(&rel, &content, 520, 2);
            for ch in file_chunks {
                if raw_chunks.len() >= max_chunks {
                    break;
                }
                raw_chunks.push(ch);
            }
        }
        if raw_chunks.is_empty() {
            return Err("no indexable text chunks found".into());
        }
        let idf = compute_idf(&raw_chunks);
        let q_toks = tokenize_words(query);

        // Stage 1: Instant IDF lexical shortlist
        let mut lex_order: Vec<(usize, f32)> = raw_chunks
            .iter()
            .enumerate()
            .map(|(i, c)| (i, lexical_idf_score(&q_toks, c, &idf)))
            .collect();
        lex_order.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let k_embed = rerank_k.max(4).min(raw_chunks.len());
        let candidate_indices: Vec<usize> = lex_order.iter().take(k_embed).map(|(i, _)| *i).collect();

        // Stage 2: Dense neural embeddings on shortlisted candidates + query
        let total = candidate_indices.len();
        for (done, &ci) in candidate_indices.iter().enumerate() {
            raw_chunks[ci].embedding = model.embed_text(&raw_chunks[ci].text, pool).0;
            on_progress(done + 1, total);
        }
        let (q_emb, _) = model.embed_text(query, pool);

        let mut hits: Vec<RagHit> = candidate_indices
            .iter()
            .map(|&ci| {
                let c = &raw_chunks[ci];
                let cosine = dot_f32(&q_emb, &c.embedding).max(0.0);
                let lexical = lexical_idf_score(&q_toks, c, &idf);
                let score = 0.55 * cosine + 0.45 * lexical;
                RagHit {
                    chunk: c.clone(),
                    score,
                    cosine,
                    lexical,
                }
            })
            .collect();
        hits.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let idx = Self {
            chunks: raw_chunks,
            file_count: files.len(),
            idf,
        };
        Ok((idx, hits))
    }

    /// Build a full dense + lexical RAG index over a local file or directory.
    pub fn build(
        path: &Path,
        model: &GgufBitnetModel,
        pool: &TmacPool,
        max_chunks: usize,
        mut on_progress: impl FnMut(usize, usize),
    ) -> Result<Self, String> {
        let files = collect_text_files(path, 96)?;
        if files.is_empty() {
            return Err(format!("no supported text/code files found in {}", path.display()));
        }
        let base_dir = if path.is_dir() {
            path.to_path_buf()
        } else {
            path.parent().unwrap_or_else(|| Path::new(".")).to_path_buf()
        };
        let mut raw_chunks = Vec::new();
        for f in &files {
            if raw_chunks.len() >= max_chunks {
                break;
            }
            let Some(content) = read_file_text_or_pdf(f) else {
                continue;
            };
            let rel = f
                .strip_prefix(&base_dir)
                .unwrap_or(f)
                .to_string_lossy()
                .replace('\\', "/");
            let file_chunks = chunk_lines(&rel, &content, 520, 2);
            for ch in file_chunks {
                if raw_chunks.len() >= max_chunks {
                    break;
                }
                raw_chunks.push(ch);
            }
        }
        if raw_chunks.is_empty() {
            return Err("no indexable text chunks found".into());
        }
        let total = raw_chunks.len();
        for (i, ch) in raw_chunks.iter_mut().enumerate() {
            ch.embedding = model.embed_text(&ch.text, pool).0;
            on_progress(i + 1, total);
        }
        let idf = compute_idf(&raw_chunks);
        Ok(Self {
            chunks: raw_chunks,
            file_count: files.len(),
            idf,
        })
    }

    /// Rank indexed chunks for `query` using hybrid `0.55 * dense_cosine + 0.45 * idf_lexical`.
    pub fn search(
        &self,
        query: &str,
        model: &GgufBitnetModel,
        pool: &TmacPool,
        top_k: usize,
    ) -> Vec<RagHit> {
        let (q_emb, _) = model.embed_text(query, pool);
        let q_toks = tokenize_words(query);
        self.rank_with_embedding(&q_emb, &q_toks, top_k)
    }

    pub fn rank_with_embedding(
        &self,
        q_emb: &[f32],
        q_toks: &HashSet<String>,
        top_k: usize,
    ) -> Vec<RagHit> {
        let mut hits: Vec<RagHit> = self
            .chunks
            .iter()
            .map(|c| {
                let cosine = dot_f32(q_emb, &c.embedding).max(0.0);
                let lexical = lexical_idf_score(q_toks, c, &self.idf);
                let score = 0.55 * cosine + 0.45 * lexical;
                RagHit {
                    chunk: c.clone(),
                    score,
                    cosine,
                    lexical,
                }
            })
            .collect();
        hits.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        hits.truncate(top_k.max(1));
        hits
    }
}

// ============================================================================
// Safe Local Coding Agent Tool Suite (`bitnet-tryte agent`)
// ============================================================================

/// Resolve a relative path strictly inside `root`, blocking `..` escapes and absolute paths.
pub fn resolve_safe_path(root: &Path, rel: &str) -> Result<PathBuf, String> {
    let trimmed = rel.trim();
    if trimmed.is_empty() || trimmed == "." {
        return Ok(root.to_path_buf());
    }
    let p = Path::new(trimmed);
    if p.is_absolute() {
        return Err(format!("absolute path denied for safety: {trimmed}"));
    }
    let mut clean = PathBuf::new();
    for comp in p.components() {
        match comp {
            Component::Normal(seg) => clean.push(seg),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(format!("path traversal denied: {trimmed}"));
            }
        }
    }
    Ok(root.join(clean))
}

/// Pure-Rust zero-dependency recursive-descent arithmetic evaluator (`+ - * / ^ ( )`).
pub fn eval_calc(expr: &str) -> Result<f64, String> {
    #[derive(Clone, Debug)]
    enum Tok {
        Num(f64),
        Plus,
        Minus,
        Star,
        Slash,
        Caret,
        LParen,
        RParen,
    }
    let mut toks = Vec::new();
    let bytes = expr.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        match b {
            b'+' => { toks.push(Tok::Plus); i += 1; }
            b'-' => { toks.push(Tok::Minus); i += 1; }
            b'*' => { toks.push(Tok::Star); i += 1; }
            b'/' => { toks.push(Tok::Slash); i += 1; }
            b'^' => { toks.push(Tok::Caret); i += 1; }
            b'(' => { toks.push(Tok::LParen); i += 1; }
            b')' => { toks.push(Tok::RParen); i += 1; }
            b'0'..=b'9' | b'.' => {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                    i += 1;
                }
                let s = &expr[start..i];
                let n: f64 = s.parse().map_err(|_| format!("invalid number: {s}"))?;
                toks.push(Tok::Num(n));
            }
            _ => return Err(format!("unexpected character '{}' in expression", b as char)),
        }
    }
    if toks.is_empty() {
        return Err("empty expression".into());
    }

    struct Parser<'a> {
        toks: &'a [Tok],
        pos: usize,
    }
    impl<'a> Parser<'a> {
        fn peek(&self) -> Option<&Tok> {
            self.toks.get(self.pos)
        }
        fn parse_expr(&mut self) -> Result<f64, String> {
            let mut v = self.parse_term()?;
            loop {
                match self.peek() {
                    Some(Tok::Plus) => { self.pos += 1; v += self.parse_term()?; }
                    Some(Tok::Minus) => { self.pos += 1; v -= self.parse_term()?; }
                    _ => break,
                }
            }
            Ok(v)
        }
        fn parse_term(&mut self) -> Result<f64, String> {
            let mut v = self.parse_pow()?;
            loop {
                match self.peek() {
                    Some(Tok::Star) => { self.pos += 1; v *= self.parse_pow()?; }
                    Some(Tok::Slash) => {
                        self.pos += 1;
                        let rhs = self.parse_pow()?;
                        if rhs.abs() < 1e-15 {
                            return Err("division by zero".into());
                        }
                        v /= rhs;
                    }
                    _ => break,
                }
            }
            Ok(v)
        }
        fn parse_pow(&mut self) -> Result<f64, String> {
            let base = self.parse_unary()?;
            if matches!(self.peek(), Some(Tok::Caret)) {
                self.pos += 1;
                let exp = self.parse_pow()?;
                Ok(base.powf(exp))
            } else {
                Ok(base)
            }
        }
        fn parse_unary(&mut self) -> Result<f64, String> {
            match self.peek() {
                Some(Tok::Plus) => { self.pos += 1; self.parse_unary() }
                Some(Tok::Minus) => { self.pos += 1; Ok(-self.parse_unary()?) }
                _ => self.parse_primary(),
            }
        }
        fn parse_primary(&mut self) -> Result<f64, String> {
            match self.peek().cloned() {
                Some(Tok::Num(n)) => { self.pos += 1; Ok(n) }
                Some(Tok::LParen) => {
                    self.pos += 1;
                    let v = self.parse_expr()?;
                    if !matches!(self.peek(), Some(Tok::RParen)) {
                        return Err("missing closing ')'".into());
                    }
                    self.pos += 1;
                    Ok(v)
                }
                other => Err(format!("unexpected token: {other:?}")),
            }
        }
    }

    let mut p = Parser { toks: &toks, pos: 0 };
    let val = p.parse_expr()?;
    if p.pos != p.toks.len() {
        return Err("trailing tokens in expression".into());
    }
    Ok(val)
}

/// System prompt describing the built-in zero-dep local agent tools.
pub fn agent_system_prompt(root: &Path, chain_hint: Option<&str>) -> String {
    let chain_note = chain_hint
        .map(|c| format!("\nActive .tchain path: {c}"))
        .unwrap_or_default();
    format!(
        "You are a local zero-dependency coding & research agent operating inside workspace '{}'.{}\n\
Available tools (reply ONLY with valid JSON {{\"name\":\"<tool>\",\"arguments\":{{...}}}}):\n\
- list_files({{\"path\":\".\"}}): List files and directories inside the workspace.\n\
- read_file({{\"path\":\"file.rs\",\"start_line\":1,\"end_line\":60}}): Read lines from a workspace file.\n\
- search_text({{\"query\":\"pattern\"}}): Case-insensitive substring search across workspace text files.\n\
- calc({{\"expression\":\"(42 * 17) + 19\"}}): Evaluate exact arithmetic expressions.\n\
- verify_tchain({{\"path\":\"models.tchain\"}}): Cryptographically verify a .tchain blockchain (SHA-256, PoW, Merkle, Ed25519).\n\
- final_answer({{\"answer\":\"...\"}}): Deliver your concise, verified final answer to the user once you have enough tool evidence.\n\
Always pick one tool per turn and respond ONLY with a JSON object.",
        root.display(),
        chain_note
    )
}

/// Allowed tool names for `extract_tool_calls` in `bitnet-tryte agent`.
pub fn agent_allowed_tools() -> Vec<String> {
    vec![
        "list_files".into(),
        "read_file".into(),
        "search_text".into(),
        "calc".into(),
        "verify_tchain".into(),
        "final_answer".into(),
    ]
}

/// Execute one of the local workspace tools safely and return a bounded text result.
pub fn execute_agent_tool(root: &Path, name: &str, args_json: &str) -> Result<String, String> {
    let args = parse_json(args_json).unwrap_or(crate::json::JsonValue::Object(Vec::new()));
    match name {
        "list_files" => {
            let rel = args.get("path").and_then(|v| v.as_str()).unwrap_or(".");
            let target = resolve_safe_path(root, rel)?;
            let entries = fs::read_dir(&target).map_err(|e| format!("cannot read dir {}: {e}", target.display()))?;
            let mut items = Vec::new();
            for e in entries.flatten() {
                let fname = e.file_name().to_string_lossy().to_string();
                if SKIP_DIRS.contains(&fname.as_str()) {
                    continue;
                }
                let is_dir = e.path().is_dir();
                let size = e.metadata().map(|m| m.len()).unwrap_or(0);
                if is_dir {
                    items.push(format!("{fname}/"));
                } else {
                    items.push(format!("{fname} ({size} B)"));
                }
            }
            items.sort();
            if items.len() > 60 {
                items.truncate(60);
                items.push("... (truncated)".into());
            }
            Ok(if items.is_empty() {
                "(empty directory)".into()
            } else {
                items.join("\n")
            })
        }
        "read_file" => {
            let rel = args
                .get("path")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "missing required argument 'path'".to_string())?;
            let start = args.get("start_line").and_then(|v| v.as_f64()).unwrap_or(1.0).max(1.0) as usize;
            let end = args
                .get("end_line")
                .and_then(|v| v.as_f64())
                .unwrap_or((start + 79) as f64)
                .max(start as f64) as usize;
            let capped_end = end.min(start + 119);
            let target = resolve_safe_path(root, rel)?;
            let content = fs::read_to_string(&target)
                .map_err(|e| format!("cannot read file {}: {e}", target.display()))?;
            let lines: Vec<&str> = content.lines().collect();
            let total = lines.len();
            let lo = start.saturating_sub(1).min(total);
            let hi = capped_end.min(total);
            let mut out = vec![format!("File: {rel} (showing L{start}-L{hi} of {total})")];
            for (idx, line) in lines[lo..hi].iter().enumerate() {
                out.push(format!("{:>4}: {line}", lo + idx + 1));
            }
            Ok(out.join("\n"))
        }
        "search_text" => {
            let query = args
                .get("query")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "missing required argument 'query'".to_string())?;
            let q_lower = query.to_ascii_lowercase();
            if q_lower.is_empty() {
                return Err("search query cannot be empty".into());
            }
            let mut search_patterns = vec![q_lower.clone()];
            let collapsed: String = q_lower.chars().filter(|c| !c.is_ascii_whitespace()).collect();
            if collapsed != q_lower && collapsed.len() >= 4 {
                search_patterns.push(collapsed);
            }
            let files = collect_text_files(root, 128)?;
            let mut hits = Vec::new();
            for pat in &search_patterns {
                for f in &files {
                    let Ok(content) = fs::read_to_string(f) else {
                        continue;
                    };
                    let rel = f
                        .strip_prefix(root)
                        .unwrap_or(f)
                        .to_string_lossy()
                        .replace('\\', "/");
                    for (ln, line) in content.lines().enumerate() {
                        if line.to_ascii_lowercase().contains(pat.as_str()) {
                            let snippet: String = line.trim().chars().take(120).collect();
                            hits.push(format!("{rel}:{}: {snippet}", ln + 1));
                            if hits.len() >= 25 {
                                break;
                            }
                        }
                    }
                    if hits.len() >= 25 {
                        break;
                    }
                }
                if !hits.is_empty() {
                    break;
                }
            }
            Ok(if hits.is_empty() {
                format!("No matches for '{query}'")
            } else {
                hits.join("\n")
            })
        }
        "calc" => {
            let expr = args
                .get("expression")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "missing required argument 'expression'".to_string())?;
            let val = eval_calc(expr)?;
            if val.fract().abs() < 1e-12 && val.abs() < 1e15 {
                Ok(format!("{expr} = {}", val.round() as i64))
            } else {
                Ok(format!("{expr} = {val:.6}"))
            }
        }
        "verify_tchain" => {
            let rel = args
                .get("path")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "missing required argument 'path'".to_string())?;
            let p = if Path::new(rel).exists() {
                PathBuf::from(rel)
            } else {
                resolve_safe_path(root, rel)?
            };
            let chain = ModelChain::load_file(&p).map_err(|e| e.to_string())?;
            let rep = chain.verify();
            Ok(format!(
                "valid={} blocks={} models={} receipts={} signed_models={} signed_receipts={} tip={} errors={:?}",
                rep.valid,
                rep.block_count,
                rep.model_count,
                rep.receipt_count,
                rep.signed_models,
                rep.signed_receipts,
                &rep.tip_hash[..rep.tip_hash.len().min(16)],
                rep.errors
            ))
        }
        other => Err(format!("unknown tool: {other}")),
    }
}

/// Build an extended coding-assistant system prompt including `edit_file`, `run_cmd`,
/// and any dynamically discovered remote MCP server tools (`v0.22.0`).
pub fn agent_system_prompt_extended(extra_mcp_tools: &[(String, String)]) -> String {
    let mut s = String::from(
        "You are bitnet-tryte, a local zero-dependency coding and audit assistant.\n\
         You may call tools by responding ONLY with a compact JSON object:\n\
         {\"tool\":\"<name>\",\"args\":{...}}\n\
         When you have the final answer, respond with:\n\
         {\"final\":\"<clear concise answer>\"}\n\
         Available tools:\n\
         - list_files: {\"path\":\".\"}\n\
         - read_file: {\"path\":\"src/main.rs\",\"start_line\":1,\"end_line\":60}\n\
         - search_text: {\"query\":\"symbol_name\"}\n\
         - edit_file: {\"path\":\"file.rs\",\"target\":\"old exact text\",\"replacement\":\"new text\"}\n\
         - run_cmd: {\"cmd\":\"cargo check\"} (allowlisted safe commands: cargo test/check/build, git status/diff/log)\n\
         - calc: {\"expression\":\"(42 * 17) + 19\"}\n\
         - verify_tchain: {\"path\":\"models.tchain\"}\n",
    );
    for (name, desc) in extra_mcp_tools {
        s.push_str(&format!("- mcp:{name}: {desc}\n"));
    }
    s
}

/// Format a compact unified-style diff preview between `target` and `replacement`.
pub fn format_edit_diff_preview(rel_path: &str, target: &str, replacement: &str) -> String {
    let mut out = format!("--- a/{rel_path}\n+++ b/{rel_path}\n");
    for line in target.lines() {
        out.push_str(&format!("-{line}\n"));
    }
    for line in replacement.lines() {
        out.push_str(&format!("+{line}\n"));
    }
    out
}

/// Execute coding-agent tools (`edit_file`, `run_cmd`, plus all read/audit tools) with workspace
/// sandboxing, diff preview, and optional interactive confirmation (`v0.22.0`).
pub fn execute_agent_tool_coding(
    root: &Path,
    name: &str,
    args_json: &str,
    auto_approve: bool,
) -> Result<String, String> {
    match name {
        "edit_file" => {
            let args = parse_json(args_json).map_err(|e| format!("invalid JSON args: {e}"))?;
            let rel = args
                .get("path")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "missing required argument 'path'".to_string())?;
            let target = args
                .get("target")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "missing required argument 'target'".to_string())?;
            let replacement = args
                .get("replacement")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "missing required argument 'replacement'".to_string())?;
            if target.is_empty() {
                return Err("'target' cannot be empty".into());
            }
            let file_path = resolve_safe_path(root, rel)?;
            let original = fs::read_to_string(&file_path)
                .map_err(|e| format!("cannot read {}: {e}", file_path.display()))?;
            let occurrences = original.matches(target).count();
            if occurrences == 0 {
                return Err(format!("target text not found in '{rel}'"));
            }
            let diff = format_edit_diff_preview(rel, target, replacement);
            if !auto_approve {
                eprint!("\n[edit_file preview]\n{diff}Apply edit to '{rel}' ({occurrences} match)? [y/N]: ");
                let _ = std::io::Write::flush(&mut std::io::stderr());
                let mut ans = String::new();
                let _ = std::io::stdin().read_line(&mut ans);
                let a = ans.trim().to_ascii_lowercase();
                if a != "y" && a != "yes" {
                    return Ok(format!("Edit declined by user for '{rel}'."));
                }
            }
            let updated = original.replacen(target, replacement, 1);
            fs::write(&file_path, updated)
                .map_err(|e| format!("cannot write {}: {e}", file_path.display()))?;
            Ok(format!("Applied edit to '{rel}' (1 of {occurrences} match replaced).\n{diff}"))
        }
        "run_cmd" => {
            let args = parse_json(args_json).map_err(|e| format!("invalid JSON args: {e}"))?;
            let cmd_str = args
                .get("cmd")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "missing required argument 'cmd'".to_string())?
                .trim();
            if cmd_str.is_empty() {
                return Err("empty command".into());
            }
            // Reject shell metacharacters to guarantee no command injection!
            for bad in [';', '|', '&', '>', '<', '`', '$', '\n', '\r'] {
                if cmd_str.contains(bad) {
                    return Err(format!("disallowed shell metacharacter '{bad}' in run_cmd"));
                }
            }
            let parts: Vec<&str> = cmd_str.split_whitespace().collect();
            let prog = parts[0];
            let sub = parts.get(1).copied().unwrap_or("");
            let allowed = match prog {
                "cargo" => matches!(sub, "check" | "test" | "build" | "fmt" | "clippy" | "--version"),
                "git" => matches!(sub, "status" | "diff" | "log" | "branch" | "show"),
                "rustc" => sub == "--version",
                _ => false,
            };
            if !allowed {
                return Err(format!(
                    "command '{cmd_str}' blocked by safe allowlist (allowed: cargo check/test/build, git status/diff/log/show)"
                ));
            }
            if !auto_approve {
                eprint!("\n[run_cmd] Execute `{cmd_str}` in {}? [y/N]: ", root.display());
                let _ = std::io::Write::flush(&mut std::io::stderr());
                let mut ans = String::new();
                let _ = std::io::stdin().read_line(&mut ans);
                let a = ans.trim().to_ascii_lowercase();
                if a != "y" && a != "yes" {
                    return Ok(format!("Command '{cmd_str}' declined by user."));
                }
            }
            let out = std::process::Command::new(prog)
                .args(&parts[1..])
                .current_dir(root)
                .output()
                .map_err(|e| format!("failed to spawn '{prog}': {e}"))?;
            let code = out.status.code().unwrap_or(-1);
            let mut combined = String::from_utf8_lossy(&out.stdout).into_owned();
            if !out.stderr.is_empty() {
                if !combined.is_empty() {
                    combined.push('\n');
                }
                combined.push_str(&String::from_utf8_lossy(&out.stderr));
            }
            if combined.len() > 3000 {
                combined.truncate(3000);
                combined.push_str("\n... (truncated)");
            }
            Ok(format!("exit_code={code}\n{combined}"))
        }
        _ => execute_agent_tool(root, name, args_json),
    }
}

/// Persistent JSON session memory for `bitnet-tryte agent --session <file.json>` (`v0.22.0`).
#[derive(Debug, Clone, Default)]
pub struct AgentSession {
    pub turns: Vec<(String, String)>,
}

impl AgentSession {
    pub fn load_file(path: &Path) -> Self {
        let Ok(raw) = fs::read_to_string(path) else {
            return Self::default();
        };
        let Ok(v) = parse_json(&raw) else {
            return Self::default();
        };
        let mut turns = Vec::new();
        if let Some(arr) = v.get("turns").and_then(|x| x.as_array()) {
            for item in arr {
                let u = item.get("user").and_then(|x| x.as_str()).unwrap_or("");
                let a = item.get("assistant").and_then(|x| x.as_str()).unwrap_or("");
                if !u.is_empty() || !a.is_empty() {
                    turns.push((u.to_string(), a.to_string()));
                }
            }
        }
        Self { turns }
    }

    pub fn save_file(&self, path: &Path) -> std::io::Result<()> {
        let mut json = String::from("{\"version\":1,\"turns\":[\n");
        for (i, (u, a)) in self.turns.iter().enumerate() {
            if i > 0 {
                json.push_str(",\n");
            }
            json.push_str(&format!(
                "  {{\"user\":{},\"assistant\":{}}}",
                crate::json::json_escape(u),
                crate::json::json_escape(a)
            ));
        }
        json.push_str("\n]}\n");
        fs::write(path, json)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_calc_evaluator() {
        assert!((eval_calc("(42 * 17) + 19").unwrap() - 733.0).abs() < 1e-9);
        assert!((eval_calc("2 ^ 10 - 24").unwrap() - 1000.0).abs() < 1e-9);
        assert!((eval_calc("-5.5 * 2 + 11").unwrap() - 0.0).abs() < 1e-9);
        assert!(eval_calc("10 / 0").is_err());
    }

    #[test]
    fn test_chunk_lines_preserves_line_numbers() {
        let doc = (1..=30)
            .map(|i| format!("Line {i}: balanced ternary computing with trytes and zero crates."))
            .collect::<Vec<_>>()
            .join("\n");
        let chunks = chunk_lines("spec.md", &doc, 220, 1);
        assert!(chunks.len() >= 3);
        assert_eq!(chunks[0].start_line, 1);
        assert!(chunks[0].end_line > 1);
        assert_eq!(chunks.last().unwrap().end_line, 30);
    }

    #[test]
    fn test_safe_path_blocks_traversal() {
        let root = Path::new(".");
        assert!(resolve_safe_path(root, "../secret.txt").is_err());
        assert!(resolve_safe_path(root, "docs/index.html").is_ok());
    }

    #[test]
    fn test_hybrid_rag_ranking() {
        let c1 = DocChunk {
            source: "a.md".into(),
            start_line: 1,
            end_line: 3,
            text: "Project Aurora lead architect is Dr. Elena Vance at 48.5 MHz.".into(),
            embedding: vec![0.9, 0.1, 0.0],
            tokens: tokenize_words("Project Aurora lead architect is Dr. Elena Vance at 48.5 MHz."),
        };
        let c2 = DocChunk {
            source: "b.md".into(),
            start_line: 1,
            end_line: 3,
            text: "Bananas grow in tropical climates with abundant sunlight.".into(),
            embedding: vec![0.0, 0.1, 0.9],
            tokens: tokenize_words("Bananas grow in tropical climates with abundant sunlight."),
        };
        let chunks = vec![c1, c2];
        let idf = compute_idf(&chunks);
        let idx = RagIndex { chunks, file_count: 2, idf };
        let hits = idx.rank_with_embedding(&[0.92, 0.08, 0.0], &tokenize_words("Who is Aurora lead architect?"), 1);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].chunk.source, "a.md");
        assert!(hits[0].score > 0.5);
    }

    #[test]
    fn test_agent_tool_calc_and_list() {
        let root = Path::new(".");
        let res = execute_agent_tool(root, "calc", r#"{"expression":"(42 * 17) + 19"}"#).unwrap();
        assert!(res.contains("733"));
        let listed = execute_agent_tool(root, "list_files", r#"{"path":"."}"#).unwrap();
        assert!(listed.contains("Cargo.toml"));
    }

    #[test]
    fn test_agent_edit_file_run_cmd_and_session() {
        let tmp = std::env::temp_dir().join(format!("bitnet_tryte_agent_test_{}", std::process::id()));
        let _ = fs::create_dir_all(&tmp);
        let sample = tmp.join("demo.txt");
        fs::write(&sample, "hello world\nsecond line\n").unwrap();

        // 1. edit_file with auto_approve replaces target and emits unified diff
        let res = execute_agent_tool_coding(
            &tmp,
            "edit_file",
            r#"{"path":"demo.txt","target":"hello world","replacement":"hello tryte"}"#,
            true,
        )
        .unwrap();
        assert!(res.contains("-hello world") && res.contains("+hello tryte"));
        assert_eq!(fs::read_to_string(&sample).unwrap(), "hello tryte\nsecond line\n");

        // 2. Path traversal in edit_file MUST fail!
        assert!(execute_agent_tool_coding(
            &tmp,
            "edit_file",
            r#"{"path":"../escape.txt","target":"a","replacement":"b"}"#,
            true,
        )
        .is_err());

        // 3. run_cmd blocks shell injection & non-allowlisted commands, allows rustc --version
        assert!(execute_agent_tool_coding(&tmp, "run_cmd", r#"{"cmd":"rm -rf /"}"#, true).is_err());
        assert!(execute_agent_tool_coding(&tmp, "run_cmd", r#"{"cmd":"cargo check; whoami"}"#, true).is_err());
        let ok_cmd = execute_agent_tool_coding(&tmp, "run_cmd", r#"{"cmd":"rustc --version"}"#, true).unwrap();
        assert!(ok_cmd.contains("exit_code=0"));

        // 4. Persistent AgentSession JSON round-trip
        let sess_path = tmp.join("session.json");
        let sess = AgentSession {
            turns: vec![("Summarize Cargo.toml".into(), "Zero external crates!".into())],
        };
        sess.save_file(&sess_path).unwrap();
        let back = AgentSession::load_file(&sess_path);
        assert_eq!(back.turns.len(), 1);
        assert_eq!(back.turns[0].1, "Zero external crates!");

        let _ = fs::remove_dir_all(&tmp);
    }
}
