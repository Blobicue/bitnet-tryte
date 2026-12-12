//! Zero-dependency pure-Rust Model Context Protocol (MCP) JSON-RPC 2.0 stdio server.
//!
//! Exposes `bitnet-tryte`'s local `.tchain` Knowledge Vaults, hybrid RAG search,
//! Ed25519 blockchain verifier, multimodal Vision (`SmolVLM`), Whisper speech-to-text,
//! workspace search, and exact calculator as native MCP tools for Antigravity,
//! Claude Code, Cursor, and VS Code — with 0 external crates.

use crate::chain::{hex_encode, sha256, ModelChain};
use crate::ed25519::Ed25519Keypair;
use crate::gguf_model::{
    sample_token, ForwardScratch, GgufBitnetModel, GgufKvCache, KvQuantMode, LoadOptions,
    SamplerConfig,
};
use crate::hub::{download_cached_asset, mmproj_spec_for_preset, resolve_model_arg};
use crate::json::{json_escape, parse_json, JsonValue};
use crate::rag::{execute_agent_tool, resolve_safe_path, tokenize_words, RagIndex};
use crate::tmac::TmacPool;
use crate::vision::{format_smolvlm_image_prompt, ClipVisionModel, RgbImage};
use crate::whisper::{WhisperModel, WHISPER_TINY_EN_FILENAME, WHISPER_TINY_EN_URL};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};

/// Mutable session context for an MCP stdio server process (lazily loads heavy models on demand).
pub struct McpContext {
    pub root_dir: PathBuf,
    pub vault_path: Option<PathBuf>,
    pub chain_path: Option<PathBuf>,
    pub signing_key: Option<Ed25519Keypair>,
    pub model_spec: String,
    pub whisper_path: Option<PathBuf>,
    pub threads: usize,
    pub pool: TmacPool,
    loaded_vault: Option<(PathBuf, RagIndex)>,
    loaded_llm: Option<GgufBitnetModel>,
    loaded_whisper: Option<WhisperModel>,
    loaded_vision: Option<(ClipVisionModel, GgufBitnetModel)>,
}

impl McpContext {
    pub fn new(
        root_dir: PathBuf,
        vault_path: Option<PathBuf>,
        model_spec: String,
        whisper_path: Option<PathBuf>,
        threads: usize,
    ) -> Self {
        let t = threads.max(1);
        Self {
            root_dir,
            vault_path,
            chain_path: None,
            signing_key: None,
            model_spec,
            whisper_path,
            threads: t,
            pool: TmacPool::new(t),
            loaded_vault: None,
            loaded_llm: None,
            loaded_whisper: None,
            loaded_vision: None,
        }
    }

    pub fn with_provenance(mut self, chain_path: Option<PathBuf>, signing_key: Option<Ed25519Keypair>) -> Self {
        self.chain_path = chain_path;
        self.signing_key = signing_key;
        self
    }

    fn record_provenance(
        &self,
        model_id: &str,
        prompt_desc: &str,
        output_text: &str,
        in_tokens: usize,
        out_tokens: usize,
    ) -> Option<String> {
        let cp = self.chain_path.as_ref()?;
        let mut chain = if cp.exists() {
            ModelChain::load_file(cp).unwrap_or_else(|_| ModelChain::new(4, "bitnet-tryte mcp provenance"))
        } else {
            ModelChain::new(4, "bitnet-tryte mcp provenance")
        };
        let merkle = format!("external:{}", hex_encode(&sha256(model_id.as_bytes())));
        let rc = chain.record_inference_receipt_signed(
            model_id,
            &merkle,
            prompt_desc,
            output_text,
            0,
            0.0,
            in_tokens,
            out_tokens,
            self.signing_key.as_ref(),
        );
        chain.save_file(cp).ok()?;
        Some(format!(
            " | .tchain blk #{} ({}.., Ed25519={})",
            rc.block_height,
            &rc.block_hash[..12],
            rc.signature.is_some()
        ))
    }

    fn ensure_llm(&mut self) -> Result<&GgufBitnetModel, String> {
        if self.loaded_llm.is_none() {
            let (path, _) = resolve_model_arg(&self.model_spec, true)
                .map_err(|e| format!("failed to resolve model '{}': {e}", self.model_spec))?;
            let model = GgufBitnetModel::load_with_options(&path, LoadOptions { q8_head: true })
                .map_err(|e| format!("failed to load GGUF: {e}"))?;
            self.loaded_llm = Some(model);
        }
        Ok(self.loaded_llm.as_ref().unwrap())
    }

    fn ensure_whisper(&mut self) -> Result<&WhisperModel, String> {
        if self.loaded_whisper.is_none() {
            let path = if let Some(ref p) = self.whisper_path {
                p.clone()
            } else {
                download_cached_asset(
                    WHISPER_TINY_EN_URL,
                    WHISPER_TINY_EN_FILENAME,
                    "Whisper Tiny.en (Q8_0)",
                    Some(44),
                )
                .map_err(|e| format!("failed to fetch Whisper model: {e}"))?
            };
            let w = WhisperModel::load(&path)
                .map_err(|e| format!("failed to load Whisper GGML '{}': {e}", path.display()))?;
            self.loaded_whisper = Some(w);
        }
        Ok(self.loaded_whisper.as_ref().unwrap())
    }

    fn ensure_vision(&mut self) -> Result<(&ClipVisionModel, &GgufBitnetModel), String> {
        if self.loaded_vision.is_none() {
            let vlm_alias = "smolvlm-256m";
            let (lm_path, _) = resolve_model_arg(vlm_alias, true)
                .map_err(|e| format!("failed to resolve VLM '{vlm_alias}': {e}"))?;
            let mm_spec = mmproj_spec_for_preset(vlm_alias)
                .ok_or_else(|| "missing mmproj preset for smolvlm-256m".to_string())?;
            let (mm_path, _) = resolve_model_arg(mm_spec, true)
                .map_err(|e| format!("failed to resolve mmproj '{mm_spec}': {e}"))?;
            let vis = ClipVisionModel::load(&mm_path)
                .map_err(|e| format!("failed to load mmproj: {e}"))?;
            let lm = GgufBitnetModel::load_with_options(&lm_path, LoadOptions { q8_head: false })
                .map_err(|e| format!("failed to load SmolVLM text backbone: {e}"))?;
            self.loaded_vision = Some((vis, lm));
        }
        let (vis, lm) = self.loaded_vision.as_ref().unwrap();
        Ok((vis, lm))
    }

    fn load_vault_index(&mut self, vault_path: &Path) -> Result<&RagIndex, String> {
        let needs_load = match &self.loaded_vault {
            Some((p, _)) => p != vault_path,
            None => true,
        };
        if needs_load {
            let chain = ModelChain::load_file(vault_path).map_err(|e| e.to_string())?;
            let (_info, chunks) = chain.extract_rag_vault(None).map_err(|e| e.to_string())?;
            let idx = RagIndex::from_vault_chunks(chunks);
            self.loaded_vault = Some((vault_path.to_path_buf(), idx));
        }
        Ok(&self.loaded_vault.as_ref().unwrap().1)
    }
}

fn format_id_json(id: Option<&JsonValue>) -> String {
    match id {
        Some(JsonValue::Num(n)) => {
            if n.fract() == 0.0 && n.abs() < 1e15 {
                format!("{}", *n as i64)
            } else {
                format!("{n}")
            }
        }
        Some(JsonValue::Str(s)) => json_escape(s),
        _ => "null".to_string(),
    }
}

fn jsonrpc_ok(id: Option<&JsonValue>, result_json: &str) -> String {
    format!("{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{result_json}}}", format_id_json(id))
}

fn jsonrpc_err(id: Option<&JsonValue>, code: i32, msg: &str) -> String {
    format!(
        "{{\"jsonrpc\":\"2.0\",\"id\":{},\"error\":{{\"code\":{code},\"message\":{}}}}}",
        format_id_json(id),
        json_escape(msg)
    )
}

fn tool_text_result(text: &str, is_error: bool) -> String {
    format!(
        "{{\"content\":[{{\"type\":\"text\",\"text\":{}}}],\"isError\":{is_error}}}",
        json_escape(text)
    )
}

fn tools_list_json() -> &'static str {
    concat!(
        r#"{"tools":["#,
        r#"{"name":"rag_search","description":"Search a signed .tchain Knowledge Vault or local folder/file using zero-dep hybrid IDF + dense retrieval with [file:Lstart-Lend] citations.","inputSchema":{"type":"object","properties":{"query":{"type":"string","description":"Natural language search query"},"vault":{"type":"string","description":"Optional path to a .tchain RAG Vault file"},"path":{"type":"string","description":"Optional local folder or file path to search if no vault is specified"},"top_k":{"type":"integer","description":"Number of citations to return (default 4)"},"dense":{"type":"boolean","description":"Use neural dense embeddings in addition to lexical IDF (default false for instant lookup, true when model embedding is desired)"}},"required":["query"]}},"#,
        r#"{"name":"verify_tchain","description":"Cryptographically audit a .tchain Model Blockchain or Knowledge Vault (SHA-256, PoW, Merkle roots, Ed25519 signatures).","inputSchema":{"type":"object","properties":{"path":{"type":"string","description":"Path to the .tchain file"}},"required":["path"]}},"#,
        r#"{"name":"vision_describe","description":"Describe or answer a question about a local JPEG, PNG, BMP, or PPM image using zero-crate SigLIP + SmolVLM.","inputSchema":{"type":"object","properties":{"image_path":{"type":"string","description":"Path to local image file (.jpg, .png, .bmp, .ppm)"},"question":{"type":"string","description":"Question about the image (default: Describe this image concisely.)"},"max_tokens":{"type":"integer","description":"Maximum tokens to generate (default 96)"}},"required":["image_path"]}},"#,
        r#"{"name":"transcribe_wav","description":"Transcribe a local .wav speech audio file to text using zero-crate Whisper-Tiny (ggml-tiny.en-q8_0.bin).","inputSchema":{"type":"object","properties":{"wav_path":{"type":"string","description":"Path to local .wav file"}},"required":["wav_path"]}},"#,
        r#"{"name":"search_workspace","description":"Read-only local workspace exploration: list_files, read_file, or search_text.","inputSchema":{"type":"object","properties":{"action":{"type":"string","enum":["list_files","read_file","search_text"],"description":"Workspace action"},"path":{"type":"string","description":"Relative file or folder path (for list_files / read_file)"},"query":{"type":"string","description":"Substring to search for (for search_text)"},"start_line":{"type":"integer","description":"1-based start line for read_file"},"end_line":{"type":"integer","description":"1-based end line for read_file"}},"required":["action"]}},"#,
        r#"{"name":"calc","description":"Evaluate an exact arithmetic expression (+ - * / ^ parentheses) in pure Rust.","inputSchema":{"type":"object","properties":{"expression":{"type":"string","description":"Arithmetic expression, e.g. (42 * 17) + 19"}},"required":["expression"]}}"#,
        r#"]}"#
    )
}

fn dispatch_tool_call(name: &str, args: &JsonValue, ctx: &mut McpContext) -> Result<String, String> {
    match name {
        "calc" => {
            let expr = args
                .get("expression")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "missing required argument 'expression'".to_string())?;
            let j = format!("{{\"expression\":{}}}", json_escape(expr));
            execute_agent_tool(&ctx.root_dir, "calc", &j)
        }
        "verify_tchain" => {
            let path = args
                .get("path")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "missing required argument 'path'".to_string())?;
            let j = format!("{{\"path\":{}}}", json_escape(path));
            execute_agent_tool(&ctx.root_dir, "verify_tchain", &j)
        }
        "search_workspace" => {
            let action = args
                .get("action")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "missing required argument 'action'".to_string())?;
            match action {
                "list_files" => {
                    let p = args.get("path").and_then(|v| v.as_str()).unwrap_or(".");
                    let j = format!("{{\"path\":{}}}", json_escape(p));
                    execute_agent_tool(&ctx.root_dir, "list_files", &j)
                }
                "read_file" => {
                    let p = args
                        .get("path")
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| "missing 'path' for read_file".to_string())?;
                    let s = args.get("start_line").and_then(|v| v.as_f64()).unwrap_or(1.0) as usize;
                    let e = args.get("end_line").and_then(|v| v.as_f64()).unwrap_or((s + 79) as f64) as usize;
                    let j = format!("{{\"path\":{},\"start_line\":{s},\"end_line\":{e}}}", json_escape(p));
                    execute_agent_tool(&ctx.root_dir, "read_file", &j)
                }
                "search_text" => {
                    let q = args
                        .get("query")
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| "missing 'query' for search_text".to_string())?;
                    let j = format!("{{\"query\":{}}}", json_escape(q));
                    execute_agent_tool(&ctx.root_dir, "search_text", &j)
                }
                other => Err(format!("unsupported search_workspace action '{other}'")),
            }
        }
        "rag_search" => {
            let query = args
                .get("query")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "missing required argument 'query'".to_string())?;
            let top_k = args.get("top_k").and_then(|v| v.as_f64()).unwrap_or(4.0).clamp(1.0, 12.0) as usize;
            let use_dense = args.get("dense").and_then(|v| v.as_bool()).unwrap_or(false);
            let vault_opt = args
                .get("vault")
                .and_then(|v| v.as_str())
                .map(PathBuf::from)
                .or_else(|| ctx.vault_path.clone());

            if let Some(vp) = vault_opt {
                let resolved_vp = if vp.exists() {
                    vp
                } else {
                    resolve_safe_path(&ctx.root_dir, &vp.to_string_lossy())?
                };
                if use_dense {
                    let _ = ctx.ensure_llm()?;
                    let _ = ctx.load_vault_index(&resolved_vp)?;
                    let model = ctx.loaded_llm.as_ref().unwrap();
                    let idx = &ctx.loaded_vault.as_ref().unwrap().1;
                    let hits = idx.search(query, model, &ctx.pool, top_k);
                    let mut out = format!("Vault: {} ({} chunks, dense+IDF)\n", resolved_vp.display(), idx.chunks.len());
                    for (i, h) in hits.iter().enumerate() {
                        out.push_str(&format!(
                            "[{}] {}:L{}-L{} (score={:.3} cos={:.3} lex={:.3})\n{}\n\n",
                            i + 1,
                            h.chunk.source,
                            h.chunk.start_line,
                            h.chunk.end_line,
                            h.score,
                            h.cosine,
                            h.lexical,
                            h.chunk.text
                        ));
                    }
                    return Ok(out);
                } else {
                    let idx = ctx.load_vault_index(&resolved_vp)?;
                    let q_toks = tokenize_words(query);
                    let hits = idx.rank_with_embedding(&[], &q_toks, top_k);
                    let mut out = format!("Vault: {} ({} chunks, instant IDF)\n", resolved_vp.display(), idx.chunks.len());
                    for (i, h) in hits.iter().enumerate() {
                        out.push_str(&format!(
                            "[{}] {}:L{}-L{} (lex={:.3})\n{}\n\n",
                            i + 1,
                            h.chunk.source,
                            h.chunk.start_line,
                            h.chunk.end_line,
                            h.lexical,
                            h.chunk.text
                        ));
                    }
                    return Ok(out);
                }
            }

            let target_rel = args.get("path").and_then(|v| v.as_str()).unwrap_or(".");
            let target_path = if Path::new(target_rel).exists() {
                PathBuf::from(target_rel)
            } else {
                resolve_safe_path(&ctx.root_dir, target_rel)?
            };
            if use_dense {
                let _ = ctx.ensure_llm()?;
                let model = ctx.loaded_llm.as_ref().unwrap();
                let (_idx, mut hits) = RagIndex::build_for_query(
                    &target_path,
                    query,
                    model,
                    &ctx.pool,
                    480,
                    top_k.max(4) * 2,
                    |_, _| {},
                )?;
                hits.truncate(top_k);
                let mut out = format!("RAG Folder: {} (hybrid dense+IDF)\n", target_path.display());
                for (i, h) in hits.iter().enumerate() {
                    out.push_str(&format!(
                        "[{}] {}:L{}-L{} (score={:.3} cos={:.3} lex={:.3})\n{}\n\n",
                        i + 1,
                        h.chunk.source,
                        h.chunk.start_line,
                        h.chunk.end_line,
                        h.score,
                        h.cosine,
                        h.lexical,
                        h.chunk.text
                    ));
                }
                Ok(out)
            } else {
                let j = format!("{{\"query\":{}}}", json_escape(query));
                execute_agent_tool(&target_path, "search_text", &j)
            }
        }
        "vision_describe" => {
            let img_rel = args
                .get("image_path")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "missing required argument 'image_path'".to_string())?;
            let question = args
                .get("question")
                .and_then(|v| v.as_str())
                .unwrap_or("Describe this image concisely.");
            let max_tokens = args.get("max_tokens").and_then(|v| v.as_f64()).unwrap_or(96.0).clamp(8.0, 256.0) as usize;
            let img_path = if Path::new(img_rel).exists() {
                PathBuf::from(img_rel)
            } else {
                resolve_safe_path(&ctx.root_dir, img_rel)?
            };
            let img_bytes = std::fs::read(&img_path)
                .map_err(|e| format!("failed to read image '{}': {e}", img_path.display()))?;
            let img_sha = hex_encode(&sha256(&img_bytes));
            let img = RgbImage::decode_bytes(&img_bytes)?;
            let _ = ctx.ensure_vision()?;
            let (vis, lm) = ctx.loaded_vision.as_ref().unwrap();
            let (vis_embs, n_vis, _dim) = vis.encode_image(&img, &ctx.pool);
            let (prefix_ids, suffix_ids) = format_smolvlm_image_prompt(&lm.tokenizer, question);
            let mut cache = GgufKvCache::new_with_mode(lm.cfg.n_layers, KvQuantMode::Q8);
            let mut sc = ForwardScratch::new(&lm.cfg);
            lm.forward_batch_pooled(&prefix_ids, 0, &mut cache, &mut sc, &ctx.pool, false);
            lm.forward_embeddings_prefill(&vis_embs, n_vis, &mut cache, &mut sc, &ctx.pool, false);
            let suf_base = cache.tokens.len();
            let mut off = 0usize;
            while off < suffix_ids.len() {
                let chunk = (suffix_ids.len() - off).min(16);
                let is_last = off + chunk == suffix_ids.len();
                lm.forward_batch_pooled(&suffix_ids[off..off + chunk], suf_base + off, &mut cache, &mut sc, &ctx.pool, is_last);
                off += chunk;
            }
            let sampler = SamplerConfig { temperature: 0.0, top_k: 40, top_p: 0.9, repeat_penalty: 1.08, seed: 42 };
            let mut rng = 42u64;
            let mut recent = suffix_ids.clone();
            let mut pos = cache.tokens.len();
            let mut next_tok = sample_token(&sc.logits, &recent, &sampler, &mut rng);
            let mut answer = String::new();
            let mut gen_n = 0usize;
            for step in 0..max_tokens {
                if lm.tokenizer.is_stop_token(next_tok) {
                    break;
                }
                answer.push_str(&lm.tokenizer.decode_token(next_tok));
                recent.push(next_tok);
                gen_n += 1;
                if step + 1 >= max_tokens {
                    break;
                }
                lm.forward_token_pooled(next_tok, pos, &mut cache, &mut sc, &ctx.pool, true);
                pos += 1;
                let ws = recent.len().saturating_sub(64);
                next_tok = sample_token(&sc.logits, &recent[ws..], &sampler, &mut rng);
            }
            let trimmed = answer.trim().to_string();
            let prov = ctx
                .record_provenance(
                    "smolvlm-256m",
                    &format!("image_sha256:{img_sha} | {question}"),
                    &trimmed,
                    prefix_ids.len() + n_vis + suffix_ids.len(),
                    gen_n,
                )
                .unwrap_or_default();
            Ok(format!("{trimmed}\n[image_sha256={}..{prov}]", &img_sha[..16]))
        }
        "transcribe_wav" => {
            let wav_rel = args
                .get("wav_path")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "missing required argument 'wav_path'".to_string())?;
            let wav_path = if Path::new(wav_rel).exists() {
                PathBuf::from(wav_rel)
            } else {
                resolve_safe_path(&ctx.root_dir, wav_rel)?
            };
            let wav_bytes = std::fs::read(&wav_path)
                .map_err(|e| format!("failed to read WAV '{}': {e}", wav_path.display()))?;
            let audio_sha = hex_encode(&sha256(&wav_bytes));
            let _ = ctx.ensure_whisper()?;
            let whisper = ctx.loaded_whisper.as_ref().unwrap();
            let res = whisper.transcribe_wav_bytes(&wav_bytes, &ctx.pool)?;
            let prov = ctx
                .record_provenance(
                    "whisper-tiny.en",
                    &format!("audio_sha256:{audio_sha} ({:.2}s)", res.audio_sec),
                    &res.text,
                    (res.audio_sec * 100.0) as usize,
                    res.tokens.len(),
                )
                .unwrap_or_default();
            Ok(format!(
                "{}\n[audio={:.2}s | encode={:.0}ms | decode={:.0}ms | tokens={} | audio_sha256={}..{prov}]",
                res.text, res.audio_sec, res.encode_ms, res.decode_ms, res.tokens.len(), &audio_sha[..16]
            ))
        }
        other => Err(format!("unknown MCP tool '{other}'")),
    }
}

/// Process a single JSON-RPC 2.0 MCP message and return an optional JSON response string.
/// Returns `None` for notifications (requests without `"id"` or `notifications/*`).
pub fn handle_mcp_message(raw_json: &str, ctx: &mut McpContext) -> Option<String> {
    let req = match parse_json(raw_json) {
        Ok(v) => v,
        Err(e) => return Some(jsonrpc_err(None, -32700, &format!("Parse error: {e}"))),
    };
    let id = req.get("id");
    let method = match req.get("method").and_then(|v| v.as_str()) {
        Some(m) => m,
        None => {
            if id.is_some() {
                return Some(jsonrpc_err(id, -32600, "Invalid Request: missing 'method'"));
            }
            return None;
        }
    };

    if method.starts_with("notifications/") {
        return None;
    }

    let response = match method {
        "initialize" => {
            let ver = env!("CARGO_PKG_VERSION");
            let res = format!(
                "{{\"protocolVersion\":\"2024-11-05\",\"capabilities\":{{\"tools\":{{\"listChanged\":false}}}},\"serverInfo\":{{\"name\":\"bitnet-tryte\",\"version\":{}}}}}",
                json_escape(ver)
            );
            jsonrpc_ok(id, &res)
        }
        "ping" => jsonrpc_ok(id, "{}"),
        "tools/list" => jsonrpc_ok(id, tools_list_json()),
        "tools/call" => {
            let params = req.get("params");
            let name = params
                .and_then(|p| p.get("name"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let empty_args = JsonValue::Object(Vec::new());
            let args = params
                .and_then(|p| p.get("arguments"))
                .unwrap_or(&empty_args);
            match dispatch_tool_call(name, args, ctx) {
                Ok(text) => jsonrpc_ok(id, &tool_text_result(&text, false)),
                Err(err) => jsonrpc_ok(id, &tool_text_result(&err, true)),
            }
        }
        "resources/list" => jsonrpc_ok(id, r#"{"resources":[]}"#),
        "prompts/list" => jsonrpc_ok(id, r#"{"prompts":[]}"#),
        other => jsonrpc_err(id, -32601, &format!("Method not found: {other}")),
    };
    Some(response)
}

/// Generate ready-to-paste MCP client configuration JSON for Antigravity, Claude Desktop,
/// Cursor, and VS Code (`bitnet-tryte mcp config`).
pub fn format_mcp_client_config(
    exe_path: &Path,
    root_dir: &Path,
    vault_path: Option<&Path>,
    chain_path: Option<&Path>,
    key_path: Option<&Path>,
) -> String {
    let mut args_list = vec![
        "mcp".to_string(),
        "--dir".to_string(),
        root_dir.display().to_string(),
    ];
    if let Some(vp) = vault_path {
        args_list.push("--vault".into());
        args_list.push(vp.display().to_string());
    }
    if let Some(cp) = chain_path {
        args_list.push("--chain".into());
        args_list.push(cp.display().to_string());
    }
    if let Some(kp) = key_path {
        args_list.push("--key".into());
        args_list.push(kp.display().to_string());
    }
    let args_json: Vec<String> = args_list.iter().map(|a| json_escape(a)).collect();
    format!(
        "{{\n  \"mcpServers\": {{\n    \"bitnet-tryte\": {{\n      \"command\": {},\n      \"args\": [{}]\n    }}\n  }}\n}}",
        json_escape(&exe_path.display().to_string()),
        args_json.join(", ")
    )
}

/// Run the zero-dependency JSON-RPC 2.0 MCP server over `stdin`/`stdout`.
/// Automatically supports both newline-delimited JSON (MCP spec) and `Content-Length` framing.
pub fn run_mcp_stdio(ctx: &mut McpContext) -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut out = stdout.lock();
    let mut line = String::new();

    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim().trim_start_matches('\u{FEFF}');
        if trimmed.is_empty() {
            continue;
        }

        // Support optional Content-Length: N framing (LSP / legacy MCP clients)
        let (payload, use_content_length) = if let Some(rest) = trimmed
            .strip_prefix("Content-Length:")
            .or_else(|| trimmed.strip_prefix("content-length:"))
        {
            let content_len: usize = rest.trim().parse().unwrap_or(0);
            // Consume remaining header lines until blank line
            loop {
                line.clear();
                let hn = reader.read_line(&mut line)?;
                if hn == 0 || line.trim().is_empty() {
                    break;
                }
            }
            if content_len == 0 {
                continue;
            }
            let mut body = vec![0u8; content_len];
            reader.read_exact(&mut body)?;
            (String::from_utf8_lossy(&body).into_owned(), true)
        } else {
            (trimmed.to_string(), false)
        };

        if let Some(resp) = handle_mcp_message(&payload, ctx) {
            if use_content_length {
                write!(out, "Content-Length: {}\r\n\r\n{}", resp.len(), resp)?;
            } else {
                writeln!(out, "{resp}")?;
            }
            out.flush()?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Zero-Crate JSON-RPC 2.0 Stdio MCP Client (v0.22.0)
// ---------------------------------------------------------------------------
// Allows `bitnet-tryte agent --mcp-server "<cmd> [args...]"` to connect to ANY
// external MCP server, discover its tools (`tools/list`), and invoke them (`tools/call`).

#[derive(Debug, Clone)]
pub struct McpRemoteTool {
    pub name: String,
    pub description: String,
}

pub struct McpClient {
    child: std::process::Child,
    stdin: std::process::ChildStdin,
    stdout: BufReader<std::process::ChildStdout>,
    next_id: u64,
    pub server_name: String,
    pub tools: Vec<McpRemoteTool>,
}

impl McpClient {
    pub fn connect(cmd_line: &str) -> Result<Self, String> {
        let parts: Vec<&str> = cmd_line.split_whitespace().collect();
        if parts.is_empty() {
            return Err("empty --mcp-server command".into());
        }
        let mut child = std::process::Command::new(parts[0])
            .args(&parts[1..])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .spawn()
            .map_err(|e| format!("failed to spawn MCP server '{}': {e}", parts[0]))?;
        let stdin = child.stdin.take().ok_or_else(|| "MCP child stdin unavailable".to_string())?;
        let stdout = BufReader::new(
            child.stdout.take().ok_or_else(|| "MCP child stdout unavailable".to_string())?,
        );
        let mut client = Self {
            child,
            stdin,
            stdout,
            next_id: 1,
            server_name: parts[0].to_string(),
            tools: Vec::new(),
        };
        let init_res = client.request(
            "initialize",
            r#"{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"bitnet-tryte-agent","version":"0.22.0"}}"#,
        )?;
        if let Some(sn) = init_res
            .get("serverInfo")
            .and_then(|s| s.get("name"))
            .and_then(|n| n.as_str())
        {
            client.server_name = sn.to_string();
        }
        client.notify("notifications/initialized", "{}")?;
        client.tools = client.fetch_tools()?;
        Ok(client)
    }

    fn notify(&mut self, method: &str, params_json: &str) -> Result<(), String> {
        let msg = format!(
            "{{\"jsonrpc\":\"2.0\",\"method\":{},\"params\":{params_json}}}\n",
            json_escape(method)
        );
        self.stdin
            .write_all(msg.as_bytes())
            .and_then(|_| self.stdin.flush())
            .map_err(|e| format!("MCP notify write failed: {e}"))
    }

    fn request(&mut self, method: &str, params_json: &str) -> Result<JsonValue, String> {
        let id = self.next_id;
        self.next_id += 1;
        let msg = format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"method\":{},\"params\":{params_json}}}\n",
            json_escape(method)
        );
        self.stdin
            .write_all(msg.as_bytes())
            .and_then(|_| self.stdin.flush())
            .map_err(|e| format!("MCP request write failed: {e}"))?;

        let mut line = String::new();
        loop {
            line.clear();
            let n = self
                .stdout
                .read_line(&mut line)
                .map_err(|e| format!("MCP stdout read failed: {e}"))?;
            if n == 0 {
                return Err("MCP server closed stdout unexpectedly".into());
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let body = if let Some(rest) = trimmed
                .strip_prefix("Content-Length:")
                .or_else(|| trimmed.strip_prefix("content-length:"))
            {
                let clen: usize = rest.trim().parse().unwrap_or(0);
                loop {
                    line.clear();
                    let hn = self.stdout.read_line(&mut line).map_err(|e| e.to_string())?;
                    if hn == 0 || line.trim().is_empty() {
                        break;
                    }
                }
                let mut buf = vec![0u8; clen];
                self.stdout.read_exact(&mut buf).map_err(|e| e.to_string())?;
                String::from_utf8_lossy(&buf).into_owned()
            } else {
                trimmed.to_string()
            };
            let v = parse_json(&body).map_err(|e| format!("invalid JSON from MCP server: {e}"))?;
            if let Some(err) = v.get("error") {
                let emsg = err.get("message").and_then(|m| m.as_str()).unwrap_or("MCP error");
                return Err(format!("MCP error: {emsg}"));
            }
            if let Some(res) = v.get("result") {
                return Ok(res.clone());
            }
        }
    }

    fn fetch_tools(&mut self) -> Result<Vec<McpRemoteTool>, String> {
        let res = self.request("tools/list", "{}")?;
        let mut out = Vec::new();
        if let Some(arr) = res.get("tools").and_then(|t| t.as_array()) {
            for item in arr {
                if let Some(name) = item.get("name").and_then(|n| n.as_str()) {
                    let desc = item
                        .get("description")
                        .and_then(|d| d.as_str())
                        .unwrap_or("")
                        .to_string();
                    out.push(McpRemoteTool {
                        name: name.to_string(),
                        description: desc,
                    });
                }
            }
        }
        Ok(out)
    }

    pub fn call_tool(&mut self, name: &str, args_json: &str) -> Result<String, String> {
        let clean_args = if args_json.trim().is_empty() { "{}" } else { args_json.trim() };
        let params = format!("{{\"name\":{},\"arguments\":{clean_args}}}", json_escape(name));
        let res = self.request("tools/call", &params)?;
        let mut texts = Vec::new();
        if let Some(arr) = res.get("content").and_then(|c| c.as_array()) {
            for item in arr {
                if let Some(t) = item.get("text").and_then(|s| s.as_str()) {
                    texts.push(t.to_string());
                }
            }
        }
        let joined = texts.join("\n");
        if res.get("isError").and_then(|b| b.as_bool()).unwrap_or(false) {
            Err(joined)
        } else {
            Ok(joined)
        }
    }
}

impl Drop for McpClient {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mcp_initialize_list_and_tool_calls() {
        let mut ctx = McpContext::new(PathBuf::from("."), None, "qwen2.5-0.5b".into(), None, 1);

        let init_resp = handle_mcp_message(
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"test","version":"1.0"}}}"#,
            &mut ctx,
        )
        .unwrap();
        let v = parse_json(&init_resp).unwrap();
        assert_eq!(v.get("id").and_then(|x| x.as_f64()), Some(1.0));
        assert_eq!(
            v.get("result").and_then(|r| r.get("serverInfo")).and_then(|s| s.get("name")).and_then(|n| n.as_str()),
            Some("bitnet-tryte")
        );

        // Notification produces no response
        assert!(handle_mcp_message(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#, &mut ctx).is_none());

        // tools/list returns all 6 tools
        let list_resp = handle_mcp_message(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#, &mut ctx).unwrap();
        let lv = parse_json(&list_resp).unwrap();
        let tools = lv.get("result").and_then(|r| r.get("tools")).and_then(|t| t.as_array()).unwrap();
        assert_eq!(tools.len(), 6);

        // tools/call calc
        let calc_resp = handle_mcp_message(
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"calc","arguments":{"expression":"(42 * 17) + 19"}}}"#,
            &mut ctx,
        )
        .unwrap();
        assert!(calc_resp.contains("733"));
        assert!(calc_resp.contains(r#""isError":false"#));

        // tools/call search_workspace list_files
        let ws_resp = handle_mcp_message(
            r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"search_workspace","arguments":{"action":"list_files","path":"."}}}"#,
            &mut ctx,
        )
        .unwrap();
        assert!(ws_resp.contains("Cargo.toml"));

        // Unknown method returns JSON-RPC -32601
        let err_resp = handle_mcp_message(r#"{"jsonrpc":"2.0","id":5,"method":"nope/foo"}"#, &mut ctx).unwrap();
        assert!(err_resp.contains("-32601"));
    }
}
