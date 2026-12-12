//! Zero-dependency pure-Rust OpenAI-compatible HTTP/1.1 + SSE streaming server (`bitnet-tryte serve`)
//! powered strictly by `std::net::TcpListener` (`0` external crates!).
//!
//! Endpoints:
//! - `GET  /`                     — Embedded offline dark-mode Web Chat UI + `.tchain` Ledger (`src/web_ui.html`)
//! - `GET  /health`               — Instant non-blocking server/model health & KV length
//! - `GET  /v1/models`            — OpenAI model list + `bitnet_tryte` hardware telemetry
//! - `POST /v1/models/switch`     — Hot-swap active model (preset, `.gguf`, `hf:...`, or `chain:<id>`)
//! - `POST /v1/chat/completions`  — OpenAI Chat Completions (`stream`, `response_format`, `tools`/`tool_calls`, signed `.tchain` receipts)
//! - `POST /v1/completions`       — OpenAI Legacy Completions (`stream: true|false`)
//! - `POST /v1/embeddings`        — OpenAI L2-normalized dense text embeddings
//! - `POST /v1/audio/transcriptions` — OpenAI Whisper-compatible STT (multipart/form-data or raw WAV + signed `.tchain` receipt)
//! - `GET  /v1/chain/status`      — Live `.tchain` ledger status, embedded models & recent signed receipts
//! - `GET  /v1/chain/verify`      — Full cryptographic SHA-256 + Merkle + Ed25519 verification audit
//! - `GET  /v1/chain/report`      — Standalone offline-verifiable HTML cryptographic audit report
//! - `GET  /v1/mesh/status`       — Multi-node `.tchain` mesh topology, live peer health, trust anchors & vault stats
//! - `POST /v1/mesh/sync`         — Pull & cryptographically verify blocks/models/vaults/receipts from peers
//! - `POST /v1/vault/query`       — Grounded top-k Knowledge Vault RAG retrieval + Ed25519-signed answer
//! - `GET  /chain/info|block|raw` — Native P2P `.tchain` mesh sync protocol served directly by `serve --chain`
//! - `GET  /api/tags`             — Ollama-compatible model list
//! - `POST /api/chat`             — Ollama-compatible chat (NDJSON streaming + non-streaming)
//! - `POST /api/generate`         — Ollama-compatible completion
//! - `POST /api/embeddings`       — Ollama-compatible dense embeddings (`/api/embed` alias)
//! - `POST /v1/reset`             — Clear KV cache cleanly

use crate::chain::{hex_encode, sha256, InferenceReceiptInfo, ModelChain};
use crate::chain_net::{
    announce_and_discover_peers, build_chain_info_json, probe_peer_status,
    sync_chain_from_peer_trusted,
};
use crate::ed25519::Ed25519Keypair;
use crate::gguf::GgufFile;
use crate::gguf_model::{
    sample_token, ForwardScratch, GgufBitnetModel, GgufKvCache, KvQuantMode, LoadOptions,
    PrefixKvPool, SamplerConfig,
};
use crate::hub::{download_cached_asset, find_local_preset, resolve_model_arg, PRESETS};
use crate::json::{json_escape, parse_json, JsonObjectState, JsonValue};
use crate::rag::RagIndex;
use crate::tmac::{TmacMatrix, TmacPool};
use crate::tts::synthesize_wav;
use crate::vision::{
    base64_decode, format_multimodal_images_prompt, ClipVisionModel, RgbImage,
};
use crate::vulkan::VulkanTransformer;
use crate::whisper::{WhisperModel, WHISPER_TINY_EN_FILENAME, WHISPER_TINY_EN_URL};
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const WEB_UI_HTML: &str = include_str!("web_ui.html");

pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub threads: usize,
    pub kv_mode: KvQuantMode,
    pub q8_head: bool,
    pub initial_alias: String,
    pub mmproj_path: Option<PathBuf>,
    pub whisper_path: Option<PathBuf>,
    pub chain_path: Option<PathBuf>,
    pub signing_key: Option<Ed25519Keypair>,
    pub trusted_pubkeys: Option<Vec<[u8; 32]>>,
    pub peers: Vec<String>,
    pub vault_index: Option<RagIndex>,
    pub vault_label: Option<String>,
    pub default_system: String,
    pub load_ms: f64,
    pub use_gpu: bool,
    pub gpu_q8: bool,
}

struct EngineState {
    model: GgufBitnetModel,
    vk: Option<VulkanTransformer>,
    vision: Option<ClipVisionModel>,
    whisper: Option<WhisperModel>,
    model_id: String,
    active_alias: String,
    load_ms: f64,
    cache: GgufKvCache,
    prefix_pool: PrefixKvPool,
    scratch: ForwardScratch,
    pool: TmacPool,
}

struct SharedServer {
    kv_mode: KvQuantMode,
    q8_head: bool,
    use_gpu: bool,
    gpu_q8: bool,
    whisper_path: Option<PathBuf>,
    chain_path: Option<PathBuf>,
    signing_key: Option<Ed25519Keypair>,
    trusted_pubkeys: Option<Vec<[u8; 32]>>,
    self_url: String,
    peers: Mutex<Vec<String>>,
    vault_index: Mutex<Option<RagIndex>>,
    vault_label: Mutex<Option<String>>,
    chain_lock: Mutex<()>,
    default_system: String,
    threads: usize,
    kv_len: AtomicUsize,
    req_counter: AtomicU64,
    engine: Mutex<EngineState>,
}

struct HttpRequest {
    method: String,
    path: String,
    content_type: String,
    body: String,
    raw_body: Vec<u8>,
}

fn unix_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn read_http_request(stream: &mut TcpStream) -> io::Result<Option<HttpRequest>> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
    let header_end;
    loop {
        let n = stream.read(&mut tmp)?;
        if n == 0 {
            if buf.is_empty() {
                return Ok(None);
            }
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated HTTP headers"));
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            header_end = pos + 4;
            break;
        }
        if buf.len() > 65_536 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "HTTP headers too large"));
        }
    }

    let hdr_str = std::str::from_utf8(&buf[..header_end])
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid UTF-8 headers"))?;
    let mut lines = hdr_str.lines();
    let req_line = lines.next().unwrap_or("");
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("GET").to_string();
    let raw_path = parts.next().unwrap_or("/");
    let path = raw_path.split('?').next().unwrap_or("/").to_string();

    let mut content_length = 0usize;
    let mut content_type = String::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse().unwrap_or(0);
            } else if k.eq_ignore_ascii_case("content-type") {
                content_type = v.trim().to_string();
            }
        }
    }
    if content_length > 32 * 1024 * 1024 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "HTTP body too large"));
    }

    let mut body_bytes = Vec::with_capacity(content_length);
    if buf.len() > header_end {
        let take = (buf.len() - header_end).min(content_length);
        body_bytes.extend_from_slice(&buf[header_end..header_end + take]);
    }
    while body_bytes.len() < content_length {
        let need = (content_length - body_bytes.len()).min(tmp.len());
        let n = stream.read(&mut tmp[..need])?;
        if n == 0 {
            break;
        }
        body_bytes.extend_from_slice(&tmp[..n]);
    }
    let body = if path == "/v1/audio/transcriptions" {
        String::new()
    } else {
        String::from_utf8_lossy(&body_bytes).into_owned()
    };
    Ok(Some(HttpRequest { method, path, content_type, body, raw_body: body_bytes }))
}

fn send_response_with_headers(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    extra_headers: &[(&str, String)],
    body: &[u8],
) -> io::Result<()> {
    let mut extra = String::new();
    for (k, v) in extra_headers {
        extra.push_str(k);
        extra.push_str(": ");
        extra.push_str(v);
        extra.push_str("\r\n");
    }
    let hdr = format!(
        "HTTP/1.1 {status}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Headers: Content-Type, Authorization\r\n\
         Access-Control-Expose-Headers: X-Tchain-Receipt-Hash, X-Tchain-Block-Height, X-Tchain-Output-Sha256, X-Tchain-Ed25519-Pubkey, X-Tchain-Ed25519-Signature\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         {extra}\
         Connection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(hdr.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

fn send_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &[u8],
) -> io::Result<()> {
    send_response_with_headers(stream, status, content_type, &[], body)
}

fn send_json(stream: &mut TcpStream, status: &str, json: &str) -> io::Result<()> {
    send_response(stream, status, "application/json; charset=utf-8", json.as_bytes())
}

fn send_json_with_headers(
    stream: &mut TcpStream,
    status: &str,
    extra_headers: &[(&str, String)],
    json: &str,
) -> io::Result<()> {
    send_response_with_headers(stream, status, "application/json; charset=utf-8", extra_headers, json.as_bytes())
}

fn send_ndjson_headers(stream: &mut TcpStream) -> io::Result<()> {
    let hdr = "HTTP/1.1 200 OK\r\n\
               Content-Type: application/x-ndjson; charset=utf-8\r\n\
               Cache-Control: no-cache\r\n\
               Access-Control-Allow-Origin: *\r\n\
               Access-Control-Allow-Headers: Content-Type, Authorization\r\n\
               Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
               Connection: close\r\n\r\n";
    stream.write_all(hdr.as_bytes())?;
    stream.flush()
}

fn send_sse_headers(stream: &mut TcpStream) -> io::Result<()> {
    let hdr = "HTTP/1.1 200 OK\r\n\
               Content-Type: text/event-stream; charset=utf-8\r\n\
               Cache-Control: no-cache\r\n\
               X-Accel-Buffering: no\r\n\
               Access-Control-Allow-Origin: *\r\n\
               Access-Control-Allow-Headers: Content-Type, Authorization\r\n\
               Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
               Connection: close\r\n\r\n";
    stream.write_all(hdr.as_bytes())?;
    stream.flush()
}

fn send_sse_data(stream: &mut TcpStream, payload: &str) -> io::Result<()> {
    stream.write_all(b"data: ")?;
    stream.write_all(payload.as_bytes())?;
    stream.write_all(b"\n\n")?;
    stream.flush()
}

fn extract_content_text(val: &JsonValue) -> String {
    if let Some(s) = val.as_str() {
        return s.to_string();
    }
    if let Some(arr) = val.as_array() {
        let mut out = String::new();
        for item in arr {
            if let Some(t) = item.get("text").and_then(|x| x.as_str()) {
                out.push_str(t);
            }
        }
        return out;
    }
    String::new()
}

/// Serialize a `JsonValue` back into compact canonical JSON (used for OpenAI `tools` schemas & `arguments`).
fn json_value_to_string(v: &JsonValue) -> String {
    match v {
        JsonValue::Null => "null".to_string(),
        JsonValue::Bool(b) => if *b { "true".to_string() } else { "false".to_string() },
        JsonValue::Num(n) => {
            if n.fract() == 0.0 && n.abs() < 9e15 {
                format!("{}", *n as i64)
            } else {
                format!("{n}")
            }
        }
        JsonValue::Str(s) => json_escape(s),
        JsonValue::Array(arr) => {
            let inner: Vec<String> = arr.iter().map(json_value_to_string).collect();
            format!("[{}]", inner.join(","))
        }
        JsonValue::Object(map) => {
            let inner: Vec<String> = map
                .iter()
                .map(|(k, val)| format!("{}:{}", json_escape(k), json_value_to_string(val)))
                .collect();
            format!("{{{}}}", inner.join(","))
        }
    }
}

/// Format an OpenAI `tools` array into compact prompt instructions + return declared function names.
pub fn format_tools_instruction(tools: &[JsonValue]) -> (String, Vec<String>) {
    let mut names = Vec::new();
    let mut defs = Vec::new();
    for t in tools {
        let f = t.get("function").unwrap_or(t);
        let Some(name) = f.get("name").and_then(|v| v.as_str()) else {
            continue;
        };
        names.push(name.to_string());
        let desc = f.get("description").and_then(|v| v.as_str()).unwrap_or("");
        let params = f.get("parameters").map(json_value_to_string).unwrap_or_else(|| "{}".to_string());
        defs.push(format!("- {name}({params}): {desc}"));
    }
    if names.is_empty() {
        return (String::new(), names);
    }
    let inst = format!(
        "\n\nAvailable tools:\n{}\nTo call a tool, respond ONLY with valid JSON: {{\"name\":\"<tool_name>\",\"arguments\":{{...}}}}",
        defs.join("\n")
    );
    (inst, names)
}

/// Extract OpenAI-compatible `(call_id, fn_name, arguments_json)` tool calls from model output.
pub fn extract_tool_calls(
    text: &str,
    allowed_names: &[String],
    req_id: u64,
) -> Option<Vec<(String, String, String)>> {
    if allowed_names.is_empty() {
        return None;
    }
    let mut calls = Vec::new();
    let mut search = text;
    let mut idx = 0usize;
    while let Some(start) = search.find("<tool_call>") {
        let after = &search[start + "<tool_call>".len()..];
        let body = if let Some(end) = after.find("</tool_call>") {
            search = &after[end + "</tool_call>".len()..];
            after[..end].trim()
        } else {
            search = "";
            after.trim()
        };
        if let Ok(obj) = parse_json(body) {
            if let Some(name) = obj.get("name").and_then(|v| v.as_str()) {
                if allowed_names.iter().any(|n| n == name) {
                    let args = obj
                        .get("arguments")
                        .map(|a| {
                            if let Some(s) = a.as_str() {
                                s.to_string()
                            } else {
                                json_value_to_string(a)
                            }
                        })
                        .unwrap_or_else(|| "{}".to_string());
                    idx += 1;
                    calls.push((format!("call_tryte_{req_id}_{idx}"), name.to_string(), args));
                }
            }
        }
    }
    if calls.is_empty() {
        // Fallback: detect raw JSON `{"name":"...","arguments":{...}}` anywhere in output
        if let (Some(lb), Some(rb)) = (text.find('{'), text.rfind('}')) {
            if rb > lb {
                if let Ok(obj) = parse_json(&text[lb..=rb]) {
                    if let Some(name) = obj.get("name").and_then(|v| v.as_str()) {
                        if allowed_names.iter().any(|n| n == name) {
                            let args = obj
                                .get("arguments")
                                .map(|a| {
                                    if let Some(s) = a.as_str() {
                                        s.to_string()
                                    } else {
                                        json_value_to_string(a)
                                    }
                                })
                                .unwrap_or_else(|| "{}".to_string());
                            calls.push((format!("call_tryte_{req_id}_1"), name.to_string(), args));
                        }
                    }
                }
            }
        }
    }
    if calls.is_empty() { None } else { Some(calls) }
}

/// Convert OpenAI `messages` array into a formatted chat prompt string matching `BpeTokenizer::format_chat_prompt`.
pub fn format_openai_messages(
    srv_default_system: &str,
    messages: &[JsonValue],
    model: &GgufBitnetModel,
) -> Result<String, String> {
    format_openai_messages_with_tools(srv_default_system, messages, &[], model).map(|(p, _)| p)
}

fn format_openai_messages_with_tools(
    srv_default_system: &str,
    messages: &[JsonValue],
    tools: &[JsonValue],
    model: &GgufBitnetModel,
) -> Result<(String, Vec<String>), String> {
    let mut system = srv_default_system.to_string();
    let mut turns: Vec<(String, String)> = Vec::new();
    let mut pending_user: Option<String> = None;

    for msg in messages {
        let role = msg.get("role").and_then(|r| r.as_str()).unwrap_or("user");
        let content = msg.get("content").map(extract_content_text).unwrap_or_default();
        match role {
            "system" | "developer" => {
                system = content;
            }
            "user" => {
                if let Some(prev_u) = pending_user.take() {
                    turns.push((prev_u, String::new()));
                }
                pending_user = Some(content);
            }
            "tool" => {
                let tname = msg.get("name").and_then(|v| v.as_str()).unwrap_or("tool");
                let formatted = format!("[Tool result ({tname})]: {content}");
                if let Some(prev_u) = pending_user.take() {
                    turns.push((prev_u, String::new()));
                }
                pending_user = Some(formatted);
            }
            "assistant" => {
                if let Some(u) = pending_user.take() {
                    turns.push((u, content));
                }
            }
            _ => {}
        }
    }

    let (tool_inst, tool_names) = format_tools_instruction(tools);
    if !tool_inst.is_empty() {
        system.push_str(&tool_inst);
    }

    let user_msg = pending_user.ok_or_else(|| "messages must end with a user or tool message".to_string())?;
    Ok((model.tokenizer.format_chat_prompt(&system, &turns, &user_msg), tool_names))
}

fn parse_sampler_and_limits(body: &JsonValue) -> (SamplerConfig, usize, bool, Vec<String>, bool) {
    let mut sampler = SamplerConfig {
        temperature: body.get("temperature").and_then(|v| v.as_f64()).unwrap_or(0.6) as f32,
        top_k: body.get("top_k").and_then(|v| v.as_f64()).unwrap_or(40.0).max(1.0) as usize,
        top_p: body.get("top_p").and_then(|v| v.as_f64()).unwrap_or(0.9).clamp(0.01, 1.0) as f32,
        repeat_penalty: body.get("repeat_penalty").and_then(|v| v.as_f64()).unwrap_or(1.1) as f32,
        seed: body
            .get("seed")
            .and_then(|v| v.as_f64())
            .map(|n| n as u64)
            .unwrap_or_else(|| unix_ts() ^ 0xB17_158),
    };
    if sampler.temperature < 0.0 {
        sampler.temperature = 0.0;
    }
    let max_tokens = body
        .get("max_tokens")
        .or_else(|| body.get("max_completion_tokens"))
        .and_then(|v| v.as_f64())
        .unwrap_or(512.0)
        .clamp(1.0, 4096.0) as usize;
    let stream_mode = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let json_mode = body
        .get("response_format")
        .and_then(|rf| rf.get("type"))
        .and_then(|t| t.as_str())
        .map(|s| s == "json_object" || s == "json_schema")
        .unwrap_or(false);

    let mut stops = Vec::new();
    if let Some(sv) = body.get("stop") {
        if let Some(s) = sv.as_str() {
            if !s.is_empty() {
                stops.push(s.to_string());
            }
        } else if let Some(arr) = sv.as_array() {
            for item in arr {
                if let Some(s) = item.as_str() {
                    if !s.is_empty() {
                        stops.push(s.to_string());
                    }
                }
            }
        }
    }
    (sampler, max_tokens, stream_mode, stops, json_mode)
}

/// Sample the next token constrained to valid RFC-8259 JSON object continuations (`response_format`).
/// Scans the top-128 logits first (~0.15 ms) and only falls back to a full-vocab scan when needed.
pub fn sample_token_json(
    logits: &[f32],
    recent_ids: &[u32],
    sampler: &SamplerConfig,
    rng_state: &mut u64,
    model: &GgufBitnetModel,
    json_st: &JsonObjectState,
) -> (u32, Option<JsonObjectState>) {
    if json_st.is_complete() {
        return (model.tokenizer.eos_id, None);
    }
    let mut top: Vec<(usize, f32)> = Vec::with_capacity(129);
    let mut min_top = f32::NEG_INFINITY;
    for (i, &raw) in logits.iter().enumerate() {
        let mut v = raw;
        if sampler.repeat_penalty > 1.0001 && recent_ids.contains(&(i as u32)) {
            v = if v > 0.0 { v / sampler.repeat_penalty } else { v * sampler.repeat_penalty };
        }
        if top.len() < 128 || v > min_top {
            top.push((i, v));
            if top.len() > 128 {
                top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                top.truncate(128);
                min_top = top[127].1;
            }
        }
    }
    top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

    let mut valid: Vec<(usize, f32, JsonObjectState)> = Vec::new();
    for (idx, score) in top {
        let tid = idx as u32;
        if model.tokenizer.is_stop_token(tid) {
            continue;
        }
        let piece = model.tokenizer.decode_token(tid);
        if piece.contains('\u{FFFD}') {
            continue;
        }
        if let Some(next_st) = json_st.try_advance(piece.as_bytes()) {
            valid.push((idx, score, next_st));
            if sampler.temperature <= 1e-6 {
                return (tid, Some(valid.pop().unwrap().2));
            }
            if valid.len() >= sampler.top_k.clamp(1, 32) {
                break;
            }
        }
    }

    if valid.is_empty() {
        // Fallback: full-vocab scan for the highest-logit valid JSON token (e.g. step 0 `{`)
        let mut best: Option<(u32, f32, JsonObjectState)> = None;
        for (i, &raw) in logits.iter().enumerate() {
            let tid = i as u32;
            if model.tokenizer.is_stop_token(tid) {
                continue;
            }
            if let Some((_, best_v, _)) = &best {
                if raw <= *best_v {
                    continue;
                }
            }
            let piece = model.tokenizer.decode_token(tid);
            if piece.is_empty() || piece.contains('\u{FFFD}') {
                continue;
            }
            if let Some(next_st) = json_st.try_advance(piece.as_bytes()) {
                best = Some((tid, raw, next_st));
            }
        }
        return match best {
            Some((tid, _, st)) => (tid, Some(st)),
            None => (model.tokenizer.eos_id, None),
        };
    }

    if sampler.temperature <= 1e-6 || valid.len() == 1 {
        let (idx, _, st) = valid.remove(0);
        return (idx as u32, Some(st));
    }
    let inv_t = 1.0 / sampler.temperature;
    let max_l = valid[0].1;
    let mut probs: Vec<(usize, f32, JsonObjectState)> = valid
        .into_iter()
        .map(|(i, l, st)| (i, ((l - max_l) * inv_t).exp(), st))
        .collect();
    let sum: f32 = probs.iter().map(|x| x.1).sum();
    for x in &mut probs {
        x.1 /= sum.max(1e-12);
    }
    let mut cum = 0.0f32;
    let mut cutoff = probs.len();
    for (k, x) in probs.iter().enumerate() {
        cum += x.1;
        if cum >= sampler.top_p {
            cutoff = k + 1;
            break;
        }
    }
    probs.truncate(cutoff.max(1));
    let renorm: f32 = probs.iter().map(|x| x.1).sum();
    let mut x = if *rng_state == 0 { 0x9E37_79B9_7F4A_7C15 } else { *rng_state };
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    *rng_state = x;
    let r = ((x >> 11) as f64 / ((1u64 << 53) as f64)) as f32 * renorm;
    let mut acc = 0.0f32;
    for (idx, p, st) in probs.into_iter() {
        acc += p;
        if acc >= r {
            return (idx as u32, Some(st));
        }
    }
    (model.tokenizer.eos_id, None)
}

fn switch_model_if_needed(
    srv: &SharedServer,
    engine: &mut EngineState,
    requested: Option<&str>,
) -> Result<bool, String> {
    let Some(raw) = requested.map(|s| s.trim()).filter(|s| !s.is_empty()) else {
        return Ok(false);
    };
    if raw.eq_ignore_ascii_case("default")
        || raw.eq_ignore_ascii_case(&engine.active_alias)
        || raw == engine.model_id
    {
        return Ok(false);
    }
    let t0 = Instant::now();
    let (new_model, new_alias) = if let Some(chain_id) = raw.strip_prefix("chain:") {
        let chain_path = srv
            .chain_path
            .as_ref()
            .ok_or_else(|| "no .tchain attached (start server with --chain <file.tchain>)".to_string())?;
        let chain = ModelChain::load_file(chain_path).map_err(|e| format!("failed to load .tchain: {e}"))?;
        if let Some(tkeys) = &srv.trusted_pubkeys {
            chain.verify_trusted_publishers(tkeys)?;
        }
        let (_info, raw_gguf) = chain
            .extract_model_bytes(chain_id)
            .map_err(|e| format!("chain model '{chain_id}' failed: {e}"))?;
        let gguf = GgufFile::parse(&raw_gguf).map_err(|e| e.to_string())?;
        let m = GgufBitnetModel::from_gguf_with_options(&gguf, LoadOptions { q8_head: srv.q8_head })
            .map_err(|e| e.to_string())?;
        (m, format!("chain:{chain_id}"))
    } else {
        let (path, preset) = resolve_model_arg(raw, true).map_err(|e| e.to_string())?;
        let use_q8 = preset.map(|p| p.recommend_q8_head).unwrap_or(srv.q8_head);
        let alias = preset.map(|p| p.alias.to_string()).unwrap_or_else(|| raw.to_string());
        let m = GgufBitnetModel::load_with_options(&path, LoadOptions { q8_head: use_q8 })
            .map_err(|e| e.to_string())?;
        (m, alias)
    };
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let new_id = if new_model.model_name.is_empty() {
        new_alias.clone()
    } else {
        new_model.model_name.clone()
    };
    engine.scratch = ForwardScratch::new(&new_model.cfg);
    engine.cache = GgufKvCache::new_with_mode(new_model.cfg.n_layers, srv.kv_mode);
    engine.prefix_pool.clear();
    engine.vk = if srv.use_gpu {
        match VulkanTransformer::from_model(&new_model, !srv.gpu_q8, 2048) {
            Ok(vk) => Some(vk),
            Err(e) => {
                eprintln!("[serve] Vulkan GPU fallback to CPU for {new_alias}: {e}");
                None
            }
        }
    } else {
        None
    };
    engine.model = new_model;
    engine.model_id = new_id;
    engine.active_alias = new_alias;
    engine.load_ms = load_ms;
    srv.kv_len.store(0, Ordering::Relaxed);
    eprintln!(
        "[router] hot-swapped active model -> '{}' ({}) in {:.1} ms",
        engine.active_alias, engine.model_id, load_ms
    );
    Ok(true)
}

fn handle_models_json(srv: &SharedServer) -> String {
    let st = srv.engine.lock().unwrap();
    let tmac_mb = st.model.tmac_weight_bytes() as f64 / (1024.0 * 1024.0);
    let emb_mb = st.model.embedding_bytes() as f64 / (1024.0 * 1024.0);
    let total_mb = tmac_mb + emb_mb;
    let kv = srv.kv_len.load(Ordering::Relaxed);
    let now = unix_ts();
    let mut entries = Vec::new();
    entries.push(format!(
        "{{\"id\":{},\"alias\":{},\"object\":\"model\",\"created\":{now},\"owned_by\":\"bitnet-tryte\",\"active\":true,\"cached\":true,\"bitnet_tryte\":{{\"version\":{},\"arch\":{},\"layers\":{},\"d_model\":{},\"d_ff\":{},\"heads\":{},\"kv_heads\":{},\"vocab_size\":{},\"simd_backend\":{},\"head_mode\":{},\"kv_mode\":{},\"threads\":{},\"tmac_mb\":{:.1},\"embd_mb\":{:.1},\"total_mb\":{:.1},\"load_ms\":{:.1},\"kv_len\":{}}}}}",
        json_escape(&st.active_alias),
        json_escape(&st.model_id),
        json_escape(env!("CARGO_PKG_VERSION")),
        json_escape(&st.model.cfg.arch),
        st.model.cfg.n_layers,
        st.model.cfg.d_model,
        st.model.cfg.d_ff,
        st.model.cfg.n_heads,
        st.model.cfg.n_kv_heads,
        st.model.cfg.vocab_size,
        json_escape(TmacMatrix::simd_backend_name()),
        json_escape(st.model.head_mode_name()),
        json_escape(srv.kv_mode.as_str()),
        srv.threads,
        tmac_mb,
        emb_mb,
        total_mb,
        st.load_ms,
        kv,
    ));

    if let Some(cp) = &srv.chain_path {
        if let Ok(chain) = ModelChain::load_file(cp) {
            for m in chain.list_models() {
                let cid = format!("chain:{}", m.model_id);
                if cid == st.active_alias {
                    continue;
                }
                entries.push(format!(
                    "{{\"id\":{},\"object\":\"model\",\"created\":{now},\"owned_by\":\"tchain\",\"active\":false,\"cached\":true,\"size_mb\":{:.1}}}",
                    json_escape(&cid),
                    m.total_bytes as f64 / 1_048_576.0,
                ));
            }
        }
    }

    for p in PRESETS {
        if p.alias == st.active_alias {
            continue;
        }
        let cached = find_local_preset(p).is_some();
        entries.push(format!(
            "{{\"id\":{},\"object\":\"model\",\"created\":{now},\"owned_by\":\"huggingface\",\"active\":false,\"cached\":{cached},\"size_mb\":{}}}",
            json_escape(p.alias),
            p.size_mb,
        ));
    }
    format!("{{\"object\":\"list\",\"data\":[{}]}}", entries.join(","))
}

fn record_api_receipt(
    srv: &SharedServer,
    model_alias: &str,
    prompt: &str,
    output: &str,
    seed: u64,
    temp: f32,
    prompt_tokens: usize,
    gen_tokens: usize,
) -> Option<InferenceReceiptInfo> {
    let cp = srv.chain_path.as_ref()?;
    let _guard = srv.chain_lock.lock().unwrap();
    let mut chain = if cp.is_file() {
        ModelChain::load_file(cp).ok()?
    } else {
        ModelChain::new(8, "bitnet-tryte live API receipt ledger")
    };
    let bare_id = model_alias.strip_prefix("chain:").unwrap_or(model_alias);
    let merkle_root = chain
        .list_models()
        .into_iter()
        .find(|m| m.model_id == bare_id)
        .map(|m| m.merkle_root)
        .unwrap_or_else(|| format!("external:{}", hex_encode(&sha256(model_alias.as_bytes()))));
    let rc = chain.record_inference_receipt_signed(
        model_alias,
        &merkle_root,
        prompt,
        output,
        seed,
        temp,
        prompt_tokens,
        gen_tokens,
        srv.signing_key.as_ref(),
    );
    if chain.save_file(cp).is_ok() {
        Some(rc)
    } else {
        None
    }
}

fn receipt_to_json(rc: &InferenceReceiptInfo) -> String {
    let pub_s = rc
        .signer_pubkey
        .as_deref()
        .map(json_escape)
        .unwrap_or_else(|| "null".to_string());
    let sig_s = rc
        .signature
        .as_deref()
        .map(json_escape)
        .unwrap_or_else(|| "null".to_string());
    format!(
        "{{\"block_height\":{},\"block_hash\":{},\"model_id\":{},\"model_merkle_root\":{},\"prompt_sha256\":{},\"output_sha256\":{},\"signer_pubkey\":{pub_s},\"signature\":{sig_s}}}",
        rc.block_height,
        json_escape(&rc.block_hash),
        json_escape(&rc.model_id),
        json_escape(&rc.model_merkle_root),
        json_escape(&rc.prompt_sha256),
        json_escape(&rc.output_sha256),
    )
}

fn receipt_http_headers(rc: &InferenceReceiptInfo) -> Vec<(&'static str, String)> {
    let mut h = vec![
        ("X-Tchain-Receipt-Hash", rc.block_hash.clone()),
        ("X-Tchain-Block-Height", rc.block_height.to_string()),
        ("X-Tchain-Output-Sha256", rc.output_sha256.clone()),
    ];
    if let Some(pk) = &rc.signer_pubkey {
        h.push(("X-Tchain-Ed25519-Pubkey", pk.clone()));
    }
    if let Some(sig) = &rc.signature {
        h.push(("X-Tchain-Ed25519-Signature", sig.clone()));
    }
    h
}

fn handle_chain_status_json(srv: &SharedServer, full_verify: bool) -> String {
    let Some(cp) = &srv.chain_path else {
        return r#"{"attached":false,"valid":false,"block_count":0,"models":[],"recent_receipts":[]}"#.to_string();
    };
    let _guard = srv.chain_lock.lock().unwrap();
    let chain = match ModelChain::load_file(cp) {
        Ok(c) => c,
        Err(e) => {
            return format!(
                "{{\"attached\":true,\"valid\":false,\"error\":{}}}",
                json_escape(&e.to_string())
            );
        }
    };
    let rep = chain.verify();
    let models_json: Vec<String> = chain
        .list_models()
        .into_iter()
        .map(|m| {
            format!(
                "{{\"model_id\":{},\"arch\":{},\"size_mb\":{:.2},\"shards\":{},\"merkle_root\":{},\"signed\":{}}}",
                json_escape(&m.model_id),
                json_escape(&m.arch),
                m.total_bytes as f64 / 1_048_576.0,
                m.shard_count,
                json_escape(&m.merkle_root),
                m.signature.is_some(),
            )
        })
        .collect();
    let receipts = chain.list_receipts();
    let recent_json: Vec<String> = receipts
        .iter()
        .rev()
        .take(12)
        .map(|r| {
            format!(
                "{{\"block_height\":{},\"block_hash\":{},\"model_id\":{},\"output_sha256\":{},\"tokens\":{},\"signed\":{},\"preview\":{}}}",
                r.block_height,
                json_escape(&r.block_hash),
                json_escape(&r.model_id),
                json_escape(&r.output_sha256),
                r.prompt_tokens + r.generated_tokens,
                r.signature.is_some(),
                json_escape(&r.output_preview),
            )
        })
        .collect();
    let err_json: Vec<String> = rep.errors.iter().map(|e| json_escape(e)).collect();
    let signer_pub = srv
        .signing_key
        .as_ref()
        .map(|k| json_escape(&k.public_hex()))
        .unwrap_or_else(|| "null".to_string());
    let mode = if full_verify { "full_cryptographic_audit" } else { "status" };
    format!(
        "{{\"attached\":true,\"mode\":{},\"file\":{},\"valid\":{},\"block_count\":{},\"tip_hash\":{},\"model_count\":{},\"receipt_count\":{},\"signed_models\":{},\"signed_receipts\":{},\"node_pubkey\":{signer_pub},\"errors\":[{}],\"models\":[{}],\"recent_receipts\":[{}]}}",
        json_escape(mode),
        json_escape(&cp.display().to_string()),
        rep.valid,
        rep.block_count,
        json_escape(&rep.tip_hash),
        rep.model_count,
        rep.receipt_count,
        rep.signed_models,
        rep.signed_receipts,
        err_json.join(","),
        models_json.join(","),
        recent_json.join(","),
    )
}

fn try_reload_vault_from_chain(srv: &SharedServer) {
    let Some(cp) = &srv.chain_path else { return; };
    let Ok(chain) = ModelChain::load_file(cp) else { return; };
    if let Ok((vinfo, chunks)) = chain.extract_rag_vault(None) {
        let idx = RagIndex::from_vault_chunks(chunks);
        *srv.vault_index.lock().unwrap() = Some(idx);
        *srv.vault_label.lock().unwrap() = Some(format!(
            "{} (blk #{}, {} chunks)",
            vinfo.vault_id, vinfo.block_height, vinfo.chunk_count
        ));
    }
}

fn handle_mesh_status_json(srv: &SharedServer) -> String {
    let peer_urls: Vec<String> = srv.peers.lock().unwrap().clone();
    let peer_json: Vec<String> = peer_urls
        .iter()
        .map(|u| {
            let ps = probe_peer_status(u);
            let err_s = ps
                .error
                .as_deref()
                .map(json_escape)
                .unwrap_or_else(|| "null".to_string());
            format!(
                "{{\"url\":{},\"online\":{},\"blocks\":{},\"tip_hash\":{},\"valid\":{},\"signed_models\":{},\"signed_receipts\":{},\"latency_ms\":{:.1},\"error\":{err_s}}}",
                json_escape(&ps.url),
                ps.online,
                ps.blocks,
                json_escape(&ps.tip_hash),
                ps.valid,
                ps.signed_models,
                ps.signed_receipts,
                ps.latency_ms,
            )
        })
        .collect();
    let node_pub = srv
        .signing_key
        .as_ref()
        .map(|k| json_escape(&k.public_hex()))
        .unwrap_or_else(|| "null".to_string());
    let trust_keys: Vec<String> = srv
        .trusted_pubkeys
        .as_ref()
        .map(|ks| ks.iter().map(|k| json_escape(&hex_encode(k))).collect())
        .unwrap_or_default();
    let (vault_attached, vault_chunks, vault_files) = {
        let g = srv.vault_index.lock().unwrap();
        match g.as_ref() {
            Some(v) => (true, v.chunks.len(), v.file_count),
            None => (false, 0, 0),
        }
    };
    let vault_lbl = srv
        .vault_label
        .lock()
        .unwrap()
        .as_deref()
        .map(json_escape)
        .unwrap_or_else(|| "null".to_string());
    let (chain_attached, blocks, tip, valid, signed_models, signed_receipts, vault_blocks) =
        if let Some(cp) = &srv.chain_path {
            let _guard = srv.chain_lock.lock().unwrap();
            if let Ok(ch) = ModelChain::load_file(cp) {
                let rep = ch.verify();
                let vb = ch.list_rag_vaults().len();
                (true, rep.block_count, rep.tip_hash, rep.valid, rep.signed_models, rep.signed_receipts, vb)
            } else {
                (true, 0, String::new(), true, 0, 0, 0)
            }
        } else {
            (false, 0, String::new(), false, 0, 0, 0)
        };
    format!(
        "{{\"version\":{},\"self_url\":{},\"node_pubkey\":{node_pub},\"chain_attached\":{chain_attached},\"blocks\":{blocks},\"tip_hash\":{},\"valid\":{valid},\"signed_models\":{signed_models},\"signed_receipts\":{signed_receipts},\"vault_blocks\":{vault_blocks},\"trusted_keys\":[{}],\"vault\":{{\"attached\":{vault_attached},\"chunks\":{vault_chunks},\"files\":{vault_files},\"label\":{vault_lbl}}},\"peers\":[{}]}}",
        json_escape(env!("CARGO_PKG_VERSION")),
        json_escape(&srv.self_url),
        json_escape(&tip),
        trust_keys.join(","),
        peer_json.join(","),
    )
}

fn handle_mesh_sync(srv: &SharedServer, body: &str) -> (String, String) {
    let Some(cp) = &srv.chain_path else {
        return (
            "400 Bad Request".to_string(),
            r#"{"error":{"message":"no --chain ledger attached on this node"}}"#.to_string(),
        );
    };
    let mut targets: Vec<String> = Vec::new();
    if !body.trim().is_empty() {
        if let Ok(v) = parse_json(body) {
            if let Some(p) = v.get("peer").and_then(|x| x.as_str()) {
                let clean = p.trim().trim_end_matches('/').to_string();
                if clean.starts_with("http://") || clean.starts_with("https://") {
                    targets.push(clean.clone());
                    let mut pg = srv.peers.lock().unwrap();
                    if clean != srv.self_url && !pg.contains(&clean) && pg.len() < 64 {
                        pg.push(clean);
                    }
                }
            }
        }
    }
    if targets.is_empty() {
        targets = srv.peers.lock().unwrap().clone();
    }
    if targets.is_empty() {
        return (
            "400 Bad Request".to_string(),
            r#"{"error":{"message":"no peers configured (pass --peers http://host:port or POST {\"peer\":\"http://...\"})"}}"#.to_string(),
        );
    }

    let mut results = Vec::new();
    let mut total_fetched = 0usize;
    let mut any_ok = false;
    {
        let _guard = srv.chain_lock.lock().unwrap();
        for peer in &targets {
            match sync_chain_from_peer_trusted(cp, peer, srv.trusted_pubkeys.as_deref(), |_, _| {}) {
                Ok(rep) => {
                    any_ok = true;
                    total_fetched += rep.fetched_blocks;
                    results.push(format!(
                        "{{\"peer\":{},\"ok\":true,\"local_before\":{},\"peer_blocks\":{},\"fetched_blocks\":{},\"tip_hash\":{},\"signed_models\":{},\"signed_receipts\":{}}}",
                        json_escape(peer),
                        rep.local_before,
                        rep.peer_blocks,
                        rep.fetched_blocks,
                        json_escape(&rep.tip_hash),
                        rep.signed_models,
                        rep.signed_receipts,
                    ));
                }
                Err(e) => {
                    results.push(format!(
                        "{{\"peer\":{},\"ok\":false,\"error\":{}}}",
                        json_escape(peer),
                        json_escape(&e.to_string()),
                    ));
                }
            }
        }
    }
    if total_fetched > 0 {
        try_reload_vault_from_chain(srv);
    }
    let status = if any_ok { "200 OK" } else { "502 Bad Gateway" };
    let out = format!(
        "{{\"ok\":{any_ok},\"total_fetched\":{total_fetched},\"results\":[{}]}}",
        results.join(",")
    );
    (status.to_string(), out)
}

fn handle_vault_query(srv: &SharedServer, stream: &mut TcpStream, body: &str) -> io::Result<()> {
    let parsed = match parse_json(body) {
        Ok(v) => v,
        Err(e) => {
            let msg = format!("{{\"error\":{{\"message\":{}}}}}", json_escape(&e));
            return send_json(stream, "400 Bad Request", &msg);
        }
    };
    let question = match parsed.get("question").and_then(|v| v.as_str()) {
        Some(q) if !q.trim().is_empty() => q.trim().to_string(),
        _ => {
            return send_json(
                stream,
                "400 Bad Request",
                r#"{"error":{"message":"missing non-empty 'question' string"}}"#,
            );
        }
    };
    let top_k = parsed
        .get("top_k")
        .and_then(|v| v.as_f64())
        .map(|x| (x as usize).clamp(1, 12))
        .unwrap_or(4);
    let max_tokens = parsed
        .get("max_tokens")
        .and_then(|v| v.as_f64())
        .map(|x| (x as usize).clamp(16, 1024))
        .unwrap_or(160);
    let temp = parsed
        .get("temperature")
        .and_then(|v| v.as_f64())
        .map(|x| (x as f32).clamp(0.0, 1.5))
        .unwrap_or(0.0);

    if srv.vault_index.lock().unwrap().is_none() {
        try_reload_vault_from_chain(srv);
    }
    let index_opt = srv.vault_index.lock().unwrap().clone();
    let Some(index) = index_opt else {
        return send_json(
            stream,
            "400 Bad Request",
            r#"{"error":{"message":"no Knowledge Vault attached (start with `bitnet-tryte vault <folder>` or `serve --vault <path|vault.tchain>`)"}}"#,
        );
    };

    let mut st = srv.engine.lock().unwrap();
    let engine = &mut *st;
    let t_ret = Instant::now();
    let hits = index.search(&question, &engine.model, &engine.pool, top_k);
    let ret_ms = t_ret.elapsed().as_secs_f64() * 1000.0;

    let mut ctx_parts = Vec::new();
    let mut cites_json = Vec::new();
    for h in &hits {
        let cite = format!("{}:L{}-L{}", h.chunk.source, h.chunk.start_line, h.chunk.end_line);
        let preview: String = h.chunk.text.replace('\n', " ").chars().take(160).collect();
        ctx_parts.push(format!("[{cite}]\n{}", h.chunk.text));
        cites_json.push(format!(
            "{{\"citation\":{},\"source\":{},\"start_line\":{},\"end_line\":{},\"score\":{:.4},\"cosine\":{:.4},\"lexical\":{:.4},\"preview\":{}}}",
            json_escape(&cite),
            json_escape(&h.chunk.source),
            h.chunk.start_line,
            h.chunk.end_line,
            h.score,
            h.cosine,
            h.lexical,
            json_escape(&preview),
        ));
    }

    let system = "You are a precise, grounded offline Knowledge Vault assistant. Answer concisely using ONLY the provided excerpts and cite sources as [file:Lstart-Lend].";
    let user_msg = format!("Verified excerpts:\n{}\n\nQuestion: {}", ctx_parts.join("\n\n"), question);
    let prompt_str = engine.model.tokenizer.format_chat_prompt(system, &[], &user_msg);
    let prompt_ids = engine.model.tokenizer.encode(&prompt_str, true);

    let t_pre = Instant::now();
    if let Some(vk) = engine.vk.as_mut() {
        let _ = vk.prefill_incremental(&engine.model, &prompt_ids, &mut engine.scratch.logits);
    } else {
        engine.model.prefill_incremental(
            &prompt_ids,
            &mut engine.cache,
            &mut engine.scratch,
            &engine.pool,
        );
    }
    let pre_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

    let sampler = SamplerConfig {
        temperature: temp,
        top_k: 40,
        top_p: 0.9,
        repeat_penalty: 1.08,
        seed: 42,
    };
    let mut rng = 42u64;
    let mut recent = prompt_ids.clone();
    let mut pos = prompt_ids.len();
    let mut next_tok = sample_token(&engine.scratch.logits, &recent, &sampler, &mut rng);
    let mut answer = String::new();
    let mut gen_tokens = 0usize;
    let t_dec = Instant::now();
    for step in 0..max_tokens {
        if engine.model.tokenizer.is_stop_token(next_tok) {
            break;
        }
        answer.push_str(&engine.model.tokenizer.decode_token(next_tok));
        recent.push(next_tok);
        gen_tokens += 1;
        if step + 1 >= max_tokens {
            break;
        }
        if let Some(vk) = engine.vk.as_mut() {
            if vk
                .forward_token(&engine.model, next_tok, pos, true, &mut engine.scratch.logits)
                .is_err()
            {
                break;
            }
        } else {
            engine.model.forward_token_pooled(
                next_tok,
                pos,
                &mut engine.cache,
                &mut engine.scratch,
                &engine.pool,
                true,
            );
        }
        pos += 1;
        let ws = recent.len().saturating_sub(64);
        next_tok = sample_token(&engine.scratch.logits, &recent[ws..], &sampler, &mut rng);
    }
    let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let dec_tps = gen_tokens as f64 / (dec_ms / 1000.0).max(1e-6);
    let active_alias = engine.active_alias.clone();
    drop(st);

    let receipt = record_api_receipt(
        srv,
        &format!("vault:{active_alias}"),
        &format!("vault_question={question} | citations={}", hits.len()),
        answer.trim(),
        42,
        temp,
        prompt_ids.len(),
        gen_tokens,
    );
    let extra_headers = receipt.as_ref().map(receipt_http_headers).unwrap_or_default();
    let rc_field = receipt
        .as_ref()
        .map(|r| format!(",\"tchain_receipt\":{}", receipt_to_json(r)))
        .unwrap_or_default();

    let out = format!(
        "{{\"question\":{},\"answer\":{},\"model\":{},\"citations\":[{}],\"timings\":{{\"retrieve_ms\":{:.1},\"prefill_ms\":{:.1},\"decode_ms\":{:.1},\"prompt_tokens\":{},\"decode_tokens\":{},\"decode_tps\":{:.1}}}{rc_field}}}",
        json_escape(&question),
        json_escape(answer.trim()),
        json_escape(&active_alias),
        cites_json.join(","),
        ret_ms,
        pre_ms,
        dec_ms,
        prompt_ids.len(),
        gen_tokens,
        dec_tps,
    );
    send_json_with_headers(stream, "200 OK", &extra_headers, &out)
}

fn handle_ollama_tags_json(srv: &SharedServer) -> String {
    let st = srv.engine.lock().unwrap();
    let mut items = Vec::new();
    let total_bytes = (st.model.tmac_weight_bytes() + st.model.embedding_bytes()) as u64;
    items.push(format!(
        "{{\"name\":{},\"model\":{},\"size\":{total_bytes},\"details\":{{\"family\":{},\"format\":\"gguf\",\"quantization_level\":{}}}}}",
        json_escape(&st.active_alias),
        json_escape(&st.active_alias),
        json_escape(&st.model.cfg.arch),
        json_escape(st.model.head_mode_name()),
    ));
    if let Some(cp) = &srv.chain_path {
        if let Ok(chain) = ModelChain::load_file(cp) {
            for m in chain.list_models() {
                let cid = format!("chain:{}", m.model_id);
                if cid == st.active_alias {
                    continue;
                }
                items.push(format!(
                    "{{\"name\":{},\"model\":{},\"size\":{},\"details\":{{\"family\":{},\"format\":\"tchain\",\"quantization_level\":\"merkle\"}}}}",
                    json_escape(&cid),
                    json_escape(&cid),
                    m.total_bytes,
                    json_escape(&m.arch),
                ));
            }
        }
    }
    for p in PRESETS {
        if p.alias == st.active_alias {
            continue;
        }
        if find_local_preset(p).is_some() {
            items.push(format!(
                "{{\"name\":{},\"model\":{},\"size\":{},\"details\":{{\"family\":{},\"format\":\"gguf\",\"quantization_level\":{}}}}}",
                json_escape(p.alias),
                json_escape(p.alias),
                (p.size_mb as u64) * 1_048_576,
                json_escape(p.category),
                json_escape(p.quant_summary),
            ));
        }
    }
    format!("{{\"models\":[{}]}}", items.join(","))
}

fn handle_embeddings(
    srv: &SharedServer,
    stream: &mut TcpStream,
    parsed: &JsonValue,
    ollama_style: bool,
) -> io::Result<()> {
    let req_model = parsed.get("model").and_then(|v| v.as_str());
    let mut inputs: Vec<String> = Vec::new();
    if let Some(inp) = parsed.get("input").or_else(|| parsed.get("prompt")) {
        if let Some(s) = inp.as_str() {
            inputs.push(s.to_string());
        } else if let Some(arr) = inp.as_array() {
            for item in arr {
                if let Some(s) = item.as_str() {
                    inputs.push(s.to_string());
                }
            }
        }
    }
    if inputs.is_empty() {
        return send_json(stream, "400 Bad Request", r#"{"error":{"message":"missing 'input' (or 'prompt') string/array"}}"#);
    }
    let mut st = srv.engine.lock().unwrap();
    if let Err(e) = switch_model_if_needed(srv, &mut st, req_model) {
        let msg = format!("{{\"error\":{{\"message\":{}}}}}", json_escape(&e));
        return send_json(stream, "400 Bad Request", &msg);
    }
    let model_name = st.active_alias.clone();
    let mut vecs: Vec<Vec<f32>> = Vec::with_capacity(inputs.len());
    let mut total_toks = 0usize;
    for text in &inputs {
        let (v, nt) = st.model.embed_text(text, &st.pool);
        vecs.push(v);
        total_toks += nt;
    }
    let fmt_vec = |v: &[f32]| -> String {
        let mut s = String::with_capacity(v.len() * 10);
        s.push('[');
        for (i, &x) in v.iter().enumerate() {
            if i > 0 { s.push(','); }
            s.push_str(&format!("{x:.6}"));
        }
        s.push(']');
        s
    };
    if ollama_style {
        if vecs.len() == 1 {
            let body = format!(
                "{{\"model\":{},\"embedding\":{},\"embeddings\":[{}]}}",
                json_escape(&model_name),
                fmt_vec(&vecs[0]),
                fmt_vec(&vecs[0]),
            );
            send_json(stream, "200 OK", &body)
        } else {
            let all: Vec<String> = vecs.iter().map(|v| fmt_vec(v)).collect();
            let body = format!(
                "{{\"model\":{},\"embeddings\":[{}]}}",
                json_escape(&model_name),
                all.join(","),
            );
            send_json(stream, "200 OK", &body)
        }
    } else {
        let data: Vec<String> = vecs
            .iter()
            .enumerate()
            .map(|(i, v)| format!("{{\"object\":\"embedding\",\"index\":{i},\"embedding\":{}}}", fmt_vec(v)))
            .collect();
        let body = format!(
            "{{\"object\":\"list\",\"data\":[{}],\"model\":{},\"usage\":{{\"prompt_tokens\":{total_toks},\"total_tokens\":{total_toks}}}}}",
            data.join(","),
            json_escape(&model_name),
        );
        send_json(stream, "200 OK", &body)
    }
}

/// Extract raw WAV bytes and optional `response_format` from OpenAI `POST /v1/audio/transcriptions`
/// (supports standard `multipart/form-data` as well as direct raw `audio/wav` binary POST bodies).
fn extract_audio_payload(content_type: &str, raw: &[u8]) -> Result<(Vec<u8>, String), String> {
    if raw.len() >= 12 && &raw[0..4] == b"RIFF" && &raw[8..12] == b"WAVE" {
        return Ok((raw.to_vec(), "json".to_string()));
    }
    let ct_lower = content_type.to_ascii_lowercase();
    if let Some(b_pos) = ct_lower.find("boundary=") {
        let raw_b = &content_type[b_pos + 9..];
        let boundary = raw_b
            .split(';')
            .next()
            .unwrap_or("")
            .trim()
            .trim_matches('"');
        if boundary.is_empty() {
            return Err("empty multipart boundary".into());
        }
        let delim = format!("--{boundary}");
        let delim_bytes = delim.as_bytes();
        let mut positions = Vec::new();
        let mut search = 0usize;
        while search + delim_bytes.len() <= raw.len() {
            if let Some(rel) = raw[search..].windows(delim_bytes.len()).position(|w| w == delim_bytes) {
                positions.push(search + rel);
                search += rel + delim_bytes.len();
            } else {
                break;
            }
        }
        let mut wav_data: Option<Vec<u8>> = None;
        let mut resp_fmt = "json".to_string();
        for w in positions.windows(2) {
            let mut p_start = w[0] + delim_bytes.len();
            if raw.get(p_start..p_start + 2) == Some(b"--") {
                break;
            }
            if raw.get(p_start..p_start + 2) == Some(b"\r\n") {
                p_start += 2;
            } else if raw.get(p_start) == Some(&b'\n') {
                p_start += 1;
            }
            let mut p_end = w[1];
            if p_end >= 2 && &raw[p_end - 2..p_end] == b"\r\n" {
                p_end -= 2;
            } else if p_end >= 1 && raw[p_end - 1] == b'\n' {
                p_end -= 1;
            }
            if p_start >= p_end {
                continue;
            }
            let part = &raw[p_start..p_end];
            let (hdr_bytes, body_bytes) = if let Some(sep) = part.windows(4).position(|x| x == b"\r\n\r\n") {
                (&part[..sep], &part[sep + 4..])
            } else if let Some(sep) = part.windows(2).position(|x| x == b"\n\n") {
                (&part[..sep], &part[sep + 2..])
            } else {
                continue;
            };
            let hdr_str = String::from_utf8_lossy(hdr_bytes).to_ascii_lowercase();
            if hdr_str.contains("name=\"file\"") || hdr_str.contains("filename=") {
                wav_data = Some(body_bytes.to_vec());
            } else if hdr_str.contains("name=\"response_format\"") {
                resp_fmt = String::from_utf8_lossy(body_bytes).trim().to_ascii_lowercase();
            }
        }
        if let Some(bytes) = wav_data {
            return Ok((bytes, resp_fmt));
        }
        return Err("multipart/form-data missing 'file' audio part".into());
    }
    Err("expected RIFF WAVE audio body or multipart/form-data with 'file'".into())
}

fn handle_audio_transcriptions(
    srv: &SharedServer,
    stream: &mut TcpStream,
    req: &HttpRequest,
) -> io::Result<()> {
    let (wav_bytes, resp_fmt) = match extract_audio_payload(&req.content_type, &req.raw_body) {
        Ok(v) => v,
        Err(e) => {
            let msg = format!("{{\"error\":{{\"message\":{}}}}}", json_escape(&e));
            return send_json(stream, "400 Bad Request", &msg);
        }
    };
    let audio_sha = hex_encode(&sha256(&wav_bytes));
    let mut st = srv.engine.lock().unwrap();
    if st.whisper.is_none() {
        let wpath = if let Some(ref p) = srv.whisper_path {
            p.clone()
        } else {
            match download_cached_asset(
                WHISPER_TINY_EN_URL,
                WHISPER_TINY_EN_FILENAME,
                "Whisper Tiny.en (Q8_0)",
                Some(44),
            ) {
                Ok(p) => p,
                Err(e) => {
                    let msg = format!("{{\"error\":{{\"message\":{}}}}}", json_escape(&format!("Whisper download failed: {e}")));
                    return send_json(stream, "500 Internal Server Error", &msg);
                }
            }
        };
        match WhisperModel::load(&wpath) {
            Ok(w) => st.whisper = Some(w),
            Err(e) => {
                let msg = format!("{{\"error\":{{\"message\":{}}}}}", json_escape(&format!("Whisper load failed: {e}")));
                return send_json(stream, "500 Internal Server Error", &msg);
            }
        }
    }
    let engine = &*st;
    let whisper = engine.whisper.as_ref().unwrap();
    let tr = match whisper.transcribe_wav_bytes(&wav_bytes, &engine.pool) {
        Ok(r) => r,
        Err(e) => {
            let msg = format!("{{\"error\":{{\"message\":{}}}}}", json_escape(&format!("WAV transcription failed: {e}")));
            return send_json(stream, "400 Bad Request", &msg);
        }
    };
    drop(st);

    let receipt = record_api_receipt(
        srv,
        "whisper-tiny.en",
        &format!("audio_sha256:{audio_sha} ({:.2}s)", tr.audio_sec),
        &tr.text,
        0,
        0.0,
        (tr.audio_sec * 100.0) as usize,
        tr.tokens.len(),
    );
    let extra_headers: Vec<(&'static str, String)> = receipt
        .as_ref()
        .map(receipt_http_headers)
        .unwrap_or_default();

    if resp_fmt == "text" {
        return send_response_with_headers(
            stream,
            "200 OK",
            "text/plain; charset=utf-8",
            &extra_headers,
            tr.text.as_bytes(),
        );
    }
    let rc_json = receipt
        .as_ref()
        .map(|r| format!(",\"tchain_receipt\":{}", receipt_to_json(r)))
        .unwrap_or_default();
    let body = format!(
        "{{\"text\":{},\"model\":\"whisper-tiny.en\",\"duration\":{:.3},\"audio_sha256\":{},\"timings\":{{\"mel_ms\":{:.1},\"encode_ms\":{:.1},\"decode_ms\":{:.1},\"tokens\":{}}}{rc_json}}}",
        json_escape(&tr.text),
        tr.audio_sec,
        json_escape(&audio_sha),
        tr.mel_ms,
        tr.encode_ms,
        tr.decode_ms,
        tr.tokens.len(),
    );
    send_response_with_headers(stream, "200 OK", "application/json", &extra_headers, body.as_bytes())
}

/// Extract ALL attached images from OpenAI `messages[].content[].image_url.url`
/// (`data:image/...;base64,...`) or Ollama `messages[].images[]` base64 payloads (multi-image!).
fn extract_images_from_messages(messages: &[JsonValue]) -> Option<(Result<Vec<RgbImage>, String>, String)> {
    let mut last_user_text = String::new();
    let mut found: Vec<RgbImage> = Vec::new();
    for msg in messages {
        if msg.get("role").and_then(|v| v.as_str()) != Some("user") {
            continue;
        }
        last_user_text = msg.get("content").map(extract_content_text).unwrap_or_default();
        if let Some(arr) = msg.get("content").and_then(|c| c.as_array()) {
            for part in arr {
                if part.get("type").and_then(|v| v.as_str()) == Some("image_url") {
                    let url = part
                        .get("image_url")
                        .and_then(|iu| iu.get("url").and_then(|u| u.as_str()).or_else(|| iu.as_str()))
                        .unwrap_or("");
                    let decoded = if let Some((_, b64)) = url.split_once(";base64,") {
                        base64_decode(b64).and_then(|raw| RgbImage::decode_bytes(&raw))
                    } else if !url.is_empty() && std::path::Path::new(url).is_file() {
                        RgbImage::load_file(std::path::Path::new(url))
                    } else {
                        continue;
                    };
                    match decoded {
                        Ok(im) => found.push(im),
                        Err(e) => return Some((Err(e), last_user_text)),
                    }
                }
            }
        }
        if let Some(imgs) = msg.get("images").and_then(|v| v.as_array()) {
            for entry in imgs {
                if let Some(b64) = entry.as_str() {
                    match base64_decode(b64).and_then(|raw| RgbImage::decode_bytes(&raw)) {
                        Ok(im) => found.push(im),
                        Err(e) => return Some((Err(e), last_user_text)),
                    }
                }
            }
        }
    }
    if found.is_empty() { None } else { Some((Ok(found), last_user_text)) }
}

#[allow(clippy::too_many_arguments)]
fn run_generation(
    srv: &SharedServer,
    stream: &mut TcpStream,
    requested_model: Option<&str>,
    chat_messages: Option<&[JsonValue]>,
    tools: &[JsonValue],
    raw_prompt: Option<&str>,
    is_chat: bool,
    ollama_mode: bool,
    sampler: &SamplerConfig,
    max_tokens: usize,
    stream_mode: bool,
    stops: &[String],
    json_mode: bool,
) -> io::Result<()> {
    let req_id = srv.req_counter.fetch_add(1, Ordering::Relaxed) + 1;
    let id_str = if is_chat { format!("chatcmpl-tryte-{req_id}") } else { format!("cmpl-tryte-{req_id}") };
    let created = unix_ts();

    let mut st = srv.engine.lock().unwrap();
    if let Err(e) = switch_model_if_needed(srv, &mut st, requested_model) {
        let msg = format!("{{\"error\":{{\"message\":{}}}}}", json_escape(&e));
        return send_json(stream, "400 Bad Request", &msg);
    }
    let (prompt_owned, tool_names) = if let Some(msgs) = chat_messages {
        match format_openai_messages_with_tools(&srv.default_system, msgs, tools, &st.model) {
            Ok(p) => p,
            Err(e) => {
                let msg = format!("{{\"error\":{{\"message\":{}}}}}", json_escape(&e));
                return send_json(stream, "400 Bad Request", &msg);
            }
        }
    } else {
        (raw_prompt.unwrap_or("").to_string(), Vec::new())
    };
    let engine = &mut *st;
    let resp_model_id = engine.active_alias.clone();

    // Multimodal OpenAI `image_url` / Ollama `images` path when `mmproj` vision encoder is loaded!
    let mut multimodal_used = false;
    let mut prompt_ids: Vec<u32> = Vec::new();
    let mut reused_toks = 0usize;
    let mut new_prefill_toks = 0usize;
    let t_pre = Instant::now();

    if let Some(msgs) = chat_messages {
        if let Some((imgs_res, user_q)) = extract_images_from_messages(msgs) {
            let imgs = match imgs_res {
                Ok(im) => im,
                Err(e) => {
                    let msg = format!("{{\"error\":{{\"message\":{}}}}}", json_escape(&format!("image decode failed: {e}")));
                    return send_json(stream, "400 Bad Request", &msg);
                }
            };
            let Some(vision) = engine.vision.as_ref() else {
                return send_json(
                    stream,
                    "400 Bad Request",
                    r#"{"error":{"message":"image_url received but server has no mmproj vision encoder loaded (launch with `bitnet-tryte serve smolvlm-256m` or `--mmproj <file.gguf>`)"}}"#,
                );
            };
            let encoded = vision.encode_images(&imgs, &engine.pool);
            for (_, _, proj_dim) in &encoded {
                if *proj_dim != engine.model.cfg.d_model {
                    return send_json(
                        stream,
                        "400 Bad Request",
                        r#"{"error":{"message":"mmproj projection dim does not match active text model d_model"}}"#,
                    );
                }
            }
            let q_clean = if user_q.trim().is_empty() {
                if imgs.len() > 1 { "Compare and describe these images concisely." } else { "Describe this image concisely." }
            } else {
                user_q.trim()
            };
            let (prefix_ids, between_ids, suffix_ids) = format_multimodal_images_prompt(&engine.model.tokenizer, q_clean);
            engine.cache.clear();
            let mut total_vis = 0usize;
            if !prefix_ids.is_empty() {
                engine.model.forward_batch_pooled(&prefix_ids, 0, &mut engine.cache, &mut engine.scratch, &engine.pool, false);
            }
            for (idx, (vis_embs, n_vis, _)) in encoded.iter().enumerate() {
                if idx > 0 && !between_ids.is_empty() {
                    let pos = engine.cache.tokens.len();
                    engine.model.forward_batch_pooled(&between_ids, pos, &mut engine.cache, &mut engine.scratch, &engine.pool, false);
                }
                engine.model.forward_embeddings_prefill(vis_embs, *n_vis, &mut engine.cache, &mut engine.scratch, &engine.pool, false);
                total_vis += *n_vis;
            }
            let suf_base = engine.cache.tokens.len();
            let mut off = 0usize;
            while off < suffix_ids.len() {
                let chunk = (suffix_ids.len() - off).min(16);
                let is_last = off + chunk == suffix_ids.len();
                engine.model.forward_batch_pooled(
                    &suffix_ids[off..off + chunk],
                    suf_base + off,
                    &mut engine.cache,
                    &mut engine.scratch,
                    &engine.pool,
                    is_last,
                );
                off += chunk;
            }
            new_prefill_toks = prefix_ids.len() + total_vis + between_ids.len() * encoded.len().saturating_sub(1) + suffix_ids.len();
            prompt_ids = suffix_ids;
            multimodal_used = true;
        }
    }

    let mut use_vk_turn = false;
    if !multimodal_used {
        prompt_ids = engine.model.tokenizer.encode(&prompt_owned, true);
        if prompt_ids.is_empty() {
            return send_json(stream, "400 Bad Request", r#"{"error":{"message":"empty prompt"}}"#);
        }
        if engine.vk.is_some() && prompt_ids.len() < engine.vk.as_ref().unwrap().max_seq() {
            let EngineState { model, vk, scratch, .. } = &mut *engine;
            if let Some(vk_eng) = vk.as_mut() {
                match vk_eng.prefill_incremental(model, &prompt_ids, &mut scratch.logits) {
                    Ok((r_t, n_t)) => {
                        reused_toks = r_t;
                        new_prefill_toks = n_t;
                        use_vk_turn = true;
                    }
                    Err(e) => {
                        eprintln!("[serve] Vulkan prefill fallback to CPU: {e}");
                    }
                }
            }
        }
        if !use_vk_turn {
            let _ = engine.prefix_pool.checkout_best(&prompt_ids, &mut engine.cache);
            let (r_t, n_t) = engine.model.prefill_incremental(
                &prompt_ids,
                &mut engine.cache,
                &mut engine.scratch,
                &engine.pool,
            );
            if prompt_ids.len() >= 8 {
                engine.prefix_pool.save_snapshot(&engine.cache);
            }
            reused_toks = r_t;
            new_prefill_toks = n_t;
        }
    }
    let prefill_s = t_pre.elapsed().as_secs_f64();
    let prefill_tps = new_prefill_toks as f64 / prefill_s.max(1e-9);
    let active_kv_len = if use_vk_turn {
        engine.vk.as_ref().map(|v| v.seq_len()).unwrap_or(0)
    } else {
        engine.cache.seq_len()
    };
    srv.kv_len.store(active_kv_len, Ordering::Relaxed);

    if stream_mode {
        if ollama_mode {
            send_ndjson_headers(stream)?;
        } else {
            send_sse_headers(stream)?;
            if is_chat {
                let role_chunk = format!(
                    "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\"}},\"finish_reason\":null}}]}}",
                    json_escape(&id_str),
                    created,
                    json_escape(&resp_model_id),
                );
                if send_sse_data(stream, &role_chunk).is_err() {
                    return Ok(());
                }
            }
        }
    }

    let mut rng = sampler.seed;
    let mut recent = prompt_ids.clone();
    let mut pos = engine.cache.seq_len();
    let mut json_st = if json_mode { Some(JsonObjectState::new()) } else { None };
    let mut next_tok = if let Some(jst) = &json_st {
        let (tok, nst) = sample_token_json(&engine.scratch.logits, &recent, sampler, &mut rng, &engine.model, jst);
        json_st = nst;
        tok
    } else {
        sample_token(&engine.scratch.logits, &recent, sampler, &mut rng)
    };

    let t_dec = Instant::now();
    let mut full_text = String::new();
    let mut gen_tokens = 0usize;
    let mut finish_reason = "length";

    for step in 0..max_tokens {
        if engine.model.tokenizer.is_stop_token(next_tok) {
            finish_reason = "stop";
            break;
        }
        let piece = engine.model.tokenizer.decode_token(next_tok);
        full_text.push_str(&piece);
        gen_tokens += 1;
        recent.push(next_tok);

        let hit_stop = stops.iter().any(|st_seq| full_text.ends_with(st_seq));
        if hit_stop {
            if let Some(matched) = stops.iter().find(|st_seq| full_text.ends_with(*st_seq)) {
                let keep = full_text.len().saturating_sub(matched.len());
                full_text.truncate(keep);
            }
            finish_reason = "stop";
            break;
        }

        if stream_mode {
            if ollama_mode {
                let line = if is_chat {
                    format!(
                        "{{\"model\":{},\"created_at\":{},\"message\":{{\"role\":\"assistant\",\"content\":{}}},\"done\":false}}\n",
                        json_escape(&resp_model_id),
                        created,
                        json_escape(&piece),
                    )
                } else {
                    format!(
                        "{{\"model\":{},\"created_at\":{},\"response\":{},\"done\":false}}\n",
                        json_escape(&resp_model_id),
                        created,
                        json_escape(&piece),
                    )
                };
                if stream.write_all(line.as_bytes()).is_err() || stream.flush().is_err() {
                    srv.kv_len.store(engine.cache.seq_len(), Ordering::Relaxed);
                    return Ok(());
                }
            } else {
                let chunk = if is_chat {
                    format!(
                        "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{}}},\"finish_reason\":null}}]}}",
                        json_escape(&id_str),
                        created,
                        json_escape(&resp_model_id),
                        json_escape(&piece),
                    )
                } else {
                    format!(
                        "{{\"id\":{},\"object\":\"text_completion\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"text\":{},\"finish_reason\":null}}]}}",
                        json_escape(&id_str),
                        created,
                        json_escape(&resp_model_id),
                        json_escape(&piece),
                    )
                };
                if send_sse_data(stream, &chunk).is_err() {
                    srv.kv_len.store(engine.cache.seq_len(), Ordering::Relaxed);
                    return Ok(());
                }
            }
        }

        if step + 1 >= max_tokens {
            break;
        }
        if json_mode && json_st.as_ref().map_or(true, |s| s.is_complete()) {
            finish_reason = "stop";
            break;
        }
        if use_vk_turn {
            let EngineState { model, vk, scratch, .. } = &mut *engine;
            if let Some(vk_eng) = vk.as_mut() {
                if let Err(e) = vk_eng.forward_token(model, next_tok, pos, true, &mut scratch.logits) {
                    eprintln!("[serve] Vulkan decode error: {e}");
                    break;
                }
                pos += 1;
                srv.kv_len.store(vk_eng.seq_len(), Ordering::Relaxed);
            }
        } else {
            engine.model.forward_token_pooled(
                next_tok,
                pos,
                &mut engine.cache,
                &mut engine.scratch,
                &engine.pool,
                true,
            );
            pos += 1;
            srv.kv_len.store(engine.cache.seq_len(), Ordering::Relaxed);
        }
        let ws = recent.len().saturating_sub(64);
        next_tok = if let Some(jst) = &json_st {
            let (tok, nst) = sample_token_json(&engine.scratch.logits, &recent[ws..], sampler, &mut rng, &engine.model, jst);
            json_st = nst;
            tok
        } else {
            sample_token(&engine.scratch.logits, &recent[ws..], sampler, &mut rng)
        };
    }

    let decode_s = t_dec.elapsed().as_secs_f64();
    let decode_tps = if gen_tokens > 1 {
        (gen_tokens - 1) as f64 / decode_s.max(1e-9)
    } else {
        gen_tokens as f64 / decode_s.max(1e-9)
    };
    let kv_seq_len = engine.cache.seq_len();
    if !multimodal_used && engine.cache.tokens.len() >= 8 {
        engine.prefix_pool.save_snapshot(&engine.cache);
    }
    srv.kv_len.store(kv_seq_len, Ordering::Relaxed);

    let timings_json = format!(
        "{{\"kv_reused_tokens\":{},\"prefix_cache_slots\":{},\"prefill_tokens\":{},\"prefill_ms\":{:.1},\"prefill_tps\":{:.2},\"decode_tokens\":{},\"decode_ms\":{:.1},\"decode_tps\":{:.2},\"kv_seq_len\":{}}}",
        reused_toks,
        engine.prefix_pool.slot_count(),
        new_prefill_toks,
        prefill_s * 1000.0,
        prefill_tps,
        gen_tokens,
        decode_s * 1000.0,
        decode_tps,
        kv_seq_len,
    );
    let usage_json = format!(
        "{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}}}}",
        prompt_ids.len(),
        gen_tokens,
        prompt_ids.len() + gen_tokens,
        reused_toks,
    );

    let receipt = record_api_receipt(
        srv,
        &resp_model_id,
        &prompt_owned,
        full_text.trim_start_matches('\n'),
        sampler.seed,
        sampler.temperature,
        prompt_ids.len(),
        gen_tokens,
    );
    let receipt_field = receipt
        .as_ref()
        .map(|r| format!(",\"tchain_receipt\":{}", receipt_to_json(r)))
        .unwrap_or_default();
    let mut extra_headers = receipt
        .as_ref()
        .map(receipt_http_headers)
        .unwrap_or_default();
    extra_headers.push(("X-Bitnet-Prefix-Cache-Hits", reused_toks.to_string()));
    extra_headers.push(("X-Bitnet-Prefill-Ms", format!("{:.1}", prefill_s * 1000.0)));

    let detected_tools = if is_chat && !tool_names.is_empty() {
        extract_tool_calls(&full_text, &tool_names, req_id)
    } else {
        None
    };
    if detected_tools.is_some() {
        finish_reason = "tool_calls";
    }

    if stream_mode {
        if ollama_mode {
            let done_line = if is_chat {
                format!(
                    "{{\"model\":{},\"created_at\":{},\"message\":{{\"role\":\"assistant\",\"content\":\"\"}},\"done\":true,\"done_reason\":{},\"prompt_eval_count\":{},\"eval_count\":{}{receipt_field}}}\n",
                    json_escape(&resp_model_id),
                    created,
                    json_escape(finish_reason),
                    prompt_ids.len(),
                    gen_tokens,
                )
            } else {
                format!(
                    "{{\"model\":{},\"created_at\":{},\"response\":\"\",\"done\":true,\"done_reason\":{},\"prompt_eval_count\":{},\"eval_count\":{}{receipt_field}}}\n",
                    json_escape(&resp_model_id),
                    created,
                    json_escape(finish_reason),
                    prompt_ids.len(),
                    gen_tokens,
                )
            };
            let _ = stream.write_all(done_line.as_bytes());
            let _ = stream.flush();
            return Ok(());
        }
        let final_chunk = if is_chat {
            format!(
                "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":{}}}],\"usage\":{},\"timings\":{}{receipt_field}}}",
                json_escape(&id_str),
                created,
                json_escape(&resp_model_id),
                json_escape(finish_reason),
                usage_json,
                timings_json,
            )
        } else {
            format!(
                "{{\"id\":{},\"object\":\"text_completion\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"text\":\"\",\"finish_reason\":{}}}],\"usage\":{},\"timings\":{}{receipt_field}}}",
                json_escape(&id_str),
                created,
                json_escape(&resp_model_id),
                json_escape(finish_reason),
                usage_json,
                timings_json,
            )
        };
        let _ = send_sse_data(stream, &final_chunk);
        let _ = send_sse_data(stream, "[DONE]");
        Ok(())
    } else if ollama_mode {
        let body = if is_chat {
            format!(
                "{{\"model\":{},\"created_at\":{},\"message\":{{\"role\":\"assistant\",\"content\":{}}},\"done\":true,\"done_reason\":{},\"prompt_eval_count\":{},\"eval_count\":{}{receipt_field}}}",
                json_escape(&resp_model_id),
                created,
                json_escape(full_text.trim_start_matches('\n')),
                json_escape(finish_reason),
                prompt_ids.len(),
                gen_tokens,
            )
        } else {
            format!(
                "{{\"model\":{},\"created_at\":{},\"response\":{},\"done\":true,\"done_reason\":{},\"prompt_eval_count\":{},\"eval_count\":{}{receipt_field}}}",
                json_escape(&resp_model_id),
                created,
                json_escape(full_text.trim_start_matches('\n')),
                json_escape(finish_reason),
                prompt_ids.len(),
                gen_tokens,
            )
        };
        send_json_with_headers(stream, "200 OK", &extra_headers, &body)
    } else {
        let resp = if is_chat {
            let msg_json = if let Some(calls) = detected_tools {
                let tc_arr: Vec<String> = calls
                    .into_iter()
                    .map(|(cid, fname, fargs)| {
                        format!(
                            "{{\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}",
                            json_escape(&cid),
                            json_escape(&fname),
                            json_escape(&fargs),
                        )
                    })
                    .collect();
                format!(
                    "{{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{}]}}",
                    tc_arr.join(",")
                )
            } else {
                format!(
                    "{{\"role\":\"assistant\",\"content\":{}}}",
                    json_escape(full_text.trim_start_matches('\n')),
                )
            };
            format!(
                "{{\"id\":{},\"object\":\"chat.completion\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"message\":{msg_json},\"finish_reason\":{}}}],\"usage\":{},\"timings\":{}{receipt_field}}}",
                json_escape(&id_str),
                created,
                json_escape(&resp_model_id),
                json_escape(finish_reason),
                usage_json,
                timings_json,
            )
        } else {
            format!(
                "{{\"id\":{},\"object\":\"text_completion\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"text\":{},\"finish_reason\":{}}}],\"usage\":{},\"timings\":{}{receipt_field}}}",
                json_escape(&id_str),
                created,
                json_escape(&resp_model_id),
                json_escape(&full_text),
                json_escape(finish_reason),
                usage_json,
                timings_json,
            )
        };
        send_json_with_headers(stream, "200 OK", &extra_headers, &resp)
    }
}

fn handle_client(mut stream: TcpStream, srv: Arc<SharedServer>) {
    let req = match read_http_request(&mut stream) {
        Ok(Some(r)) => r,
        _ => return,
    };

    if req.method == "OPTIONS" {
        let _ = send_response(&mut stream, "204 No Content", "text/plain", b"");
        return;
    }

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/") | ("GET", "/index.html") => {
            let _ = send_response(&mut stream, "200 OK", "text/html; charset=utf-8", WEB_UI_HTML.as_bytes());
        }
        ("GET", "/health") => {
            let kv = srv.kv_len.load(Ordering::Relaxed);
            let (mid, head) = {
                let st = srv.engine.lock().unwrap();
                (st.active_alias.clone(), st.model.head_mode_name())
            };
            let body = format!(
                "{{\"status\":\"ok\",\"version\":{},\"model\":{},\"head_mode\":{},\"kv_len\":{}}}",
                json_escape(env!("CARGO_PKG_VERSION")),
                json_escape(&mid),
                json_escape(head),
                kv,
            );
            let _ = send_json(&mut stream, "200 OK", &body);
        }
        ("GET", "/v1/models") => {
            let body = handle_models_json(&srv);
            let _ = send_json(&mut stream, "200 OK", &body);
        }
        ("GET", "/v1/chain/status") => {
            let body = handle_chain_status_json(&srv, false);
            let _ = send_json(&mut stream, "200 OK", &body);
        }
        ("GET", "/v1/chain/verify") => {
            let body = handle_chain_status_json(&srv, true);
            let _ = send_json(&mut stream, "200 OK", &body);
        }
        ("GET", "/v1/chain/report") => {
            let Some(cp) = &srv.chain_path else {
                let _ = send_json(&mut stream, "400 Bad Request", r#"{"error":{"message":"no --chain ledger attached"}}"#);
                return;
            };
            let _guard = srv.chain_lock.lock().unwrap();
            match ModelChain::load_file(cp) {
                Ok(chain) => {
                    let html = chain.generate_audit_report_html(
                        &cp.display().to_string(),
                        srv.trusted_pubkeys.as_deref(),
                    );
                    let _ = send_response(&mut stream, "200 OK", "text/html; charset=utf-8", html.as_bytes());
                }
                Err(e) => {
                    let msg = format!("{{\"error\":{{\"message\":{}}}}}", json_escape(&e.to_string()));
                    let _ = send_json(&mut stream, "404 Not Found", &msg);
                }
            }
        }
        ("GET", "/v1/mesh/status") => {
            let body = handle_mesh_status_json(&srv);
            let _ = send_json(&mut stream, "200 OK", &body);
        }
        ("POST", "/v1/mesh/sync") => {
            let (status, body) = handle_mesh_sync(&srv, &req.body);
            let _ = send_json(&mut stream, &status, &body);
        }
        ("POST", "/v1/vault/query") => {
            let _ = handle_vault_query(&srv, &mut stream, &req.body);
        }
        ("GET", "/chain/info") => {
            let Some(cp) = &srv.chain_path else {
                let _ = send_json(&mut stream, "404 Not Found", r#"{"error":"no .tchain attached"}"#);
                return;
            };
            let _guard = srv.chain_lock.lock().unwrap();
            match ModelChain::load_file(cp) {
                Ok(ch) => {
                    let body = build_chain_info_json(&ch);
                    let _ = send_json(&mut stream, "200 OK", &body);
                }
                Err(e) => {
                    let msg = format!("{{\"error\":{}}}", json_escape(&e.to_string()));
                    let _ = send_json(&mut stream, "404 Not Found", &msg);
                }
            }
        }
        ("GET", "/chain/raw") => {
            let Some(cp) = &srv.chain_path else {
                let _ = send_json(&mut stream, "404 Not Found", r#"{"error":"no .tchain attached"}"#);
                return;
            };
            let _guard = srv.chain_lock.lock().unwrap();
            match std::fs::read(cp) {
                Ok(raw) => { let _ = send_response(&mut stream, "200 OK", "application/octet-stream", &raw); }
                Err(e) => {
                    let msg = format!("{{\"error\":{}}}", json_escape(&e.to_string()));
                    let _ = send_json(&mut stream, "404 Not Found", &msg);
                }
            }
        }
        ("GET", "/chain/peers") => {
            let list: Vec<String> = srv.peers.lock().unwrap().iter().map(|p| json_escape(p)).collect();
            let out = format!(
                "{{\"self_url\":{},\"peer_count\":{},\"peers\":[{}]}}",
                json_escape(&srv.self_url),
                list.len(),
                list.join(","),
            );
            let _ = send_json(&mut stream, "200 OK", &out);
        }
        ("POST", "/chain/peers/announce") => {
            let peer_cand = parse_json(&req.body)
                .ok()
                .and_then(|v| v.get("peer").and_then(|p| p.as_str()).map(|s| s.to_string()))
                .unwrap_or_default();
            let clean = peer_cand.trim().trim_end_matches('/').to_string();
            let mut added = false;
            if (clean.starts_with("http://") || clean.starts_with("https://"))
                && clean != srv.self_url
            {
                let mut pg = srv.peers.lock().unwrap();
                if !pg.contains(&clean) && pg.len() < 64 {
                    pg.push(clean);
                    added = true;
                }
            }
            let list: Vec<String> = srv.peers.lock().unwrap().iter().map(|p| json_escape(p)).collect();
            let out = format!(
                "{{\"ok\":true,\"added\":{added},\"self_url\":{},\"peers\":[{}]}}",
                json_escape(&srv.self_url),
                list.join(","),
            );
            let _ = send_json(&mut stream, "200 OK", &out);
        }
        ("GET", p) if p.starts_with("/chain/block/") => {
            let Some(cp) = &srv.chain_path else {
                let _ = send_json(&mut stream, "404 Not Found", r#"{"error":"no .tchain attached"}"#);
                return;
            };
            if let Some(Ok(h)) = p.strip_prefix("/chain/block/").map(|s| s.parse::<usize>()) {
                let _guard = srv.chain_lock.lock().unwrap();
                if let Ok(ch) = ModelChain::load_file(cp) {
                    if let Some(blk) = ch.blocks.get(h) {
                        let wire = blk.to_wire_bytes();
                        let _ = send_response(&mut stream, "200 OK", "application/octet-stream", &wire);
                        return;
                    }
                }
            }
            let _ = send_json(&mut stream, "404 Not Found", r#"{"error":"block not found"}"#);
        }
        ("GET", "/api/version") => {
            let body = format!("{{\"version\":{}}}", json_escape(env!("CARGO_PKG_VERSION")));
            let _ = send_json(&mut stream, "200 OK", &body);
        }
        ("GET", "/api/tags") => {
            let body = handle_ollama_tags_json(&srv);
            let _ = send_json(&mut stream, "200 OK", &body);
        }
        ("POST", "/v1/embeddings") => {
            match parse_json(&req.body) {
                Ok(v) => { let _ = handle_embeddings(&srv, &mut stream, &v, false); }
                Err(e) => {
                    let msg = format!("{{\"error\":{{\"message\":{}}}}}", json_escape(&e));
                    let _ = send_json(&mut stream, "400 Bad Request", &msg);
                }
            }
        }
        ("POST", "/api/embeddings") | ("POST", "/api/embed") => {
            match parse_json(&req.body) {
                Ok(v) => { let _ = handle_embeddings(&srv, &mut stream, &v, true); }
                Err(e) => {
                    let msg = format!("{{\"error\":{{\"message\":{}}}}}", json_escape(&e));
                    let _ = send_json(&mut stream, "400 Bad Request", &msg);
                }
            }
        }
        ("POST", "/v1/models/switch") | ("POST", "/api/switch") => {
            let parsed = match parse_json(&req.body) {
                Ok(v) => v,
                Err(e) => {
                    let msg = format!("{{\"error\":{{\"message\":{}}}}}", json_escape(&e));
                    let _ = send_json(&mut stream, "400 Bad Request", &msg);
                    return;
                }
            };
            let target = parsed.get("model").and_then(|v| v.as_str());
            let mut st = srv.engine.lock().unwrap();
            match switch_model_if_needed(&srv, &mut st, target) {
                Ok(switched) => {
                    let body = format!(
                        "{{\"status\":\"ok\",\"switched\":{switched},\"model\":{},\"load_ms\":{:.1}}}",
                        json_escape(&st.active_alias),
                        st.load_ms
                    );
                    let _ = send_json(&mut stream, "200 OK", &body);
                }
                Err(e) => {
                    let msg = format!("{{\"error\":{{\"message\":{}}}}}", json_escape(&e));
                    let _ = send_json(&mut stream, "400 Bad Request", &msg);
                }
            }
        }
        ("POST", "/v1/reset") => {
            let mut st = srv.engine.lock().unwrap();
            st.cache.clear();
            st.prefix_pool.clear();
            if let Some(vk) = st.vk.as_mut() {
                vk.reset_kv();
            }
            srv.kv_len.store(0, Ordering::Relaxed);
            let _ = send_json(&mut stream, "200 OK", r#"{"status":"cleared","kv_len":0,"prefix_cache_slots":0}"#);
        }
        ("POST", "/v1/chat/completions") => {
            let parsed = match parse_json(&req.body) {
                Ok(v) => v,
                Err(e) => {
                    let msg = format!("{{\"error\":{{\"message\":{}}}}}", json_escape(&e));
                    let _ = send_json(&mut stream, "400 Bad Request", &msg);
                    return;
                }
            };
            let msgs = match parsed.get("messages").and_then(|v| v.as_array()) {
                Some(m) => m,
                None => {
                    let _ = send_json(&mut stream, "400 Bad Request", r#"{"error":{"message":"missing 'messages' array"}}"#);
                    return;
                }
            };
            let tools_slice = parsed.get("tools").and_then(|v| v.as_array()).unwrap_or(&[]);
            let req_model = parsed.get("model").and_then(|v| v.as_str());
            let (sampler, max_tokens, stream_mode, stops, mut json_mode) = parse_sampler_and_limits(&parsed);
            let tool_choice_required = !tools_slice.is_empty()
                && parsed
                    .get("tool_choice")
                    .map(|tc| tc.as_str() == Some("required") || tc.get("function").is_some())
                    .unwrap_or(false);
            if tool_choice_required {
                json_mode = true;
            }
            let _ = run_generation(
                &srv,
                &mut stream,
                req_model,
                Some(msgs),
                tools_slice,
                None,
                true,
                false,
                &sampler,
                max_tokens,
                stream_mode,
                &stops,
                json_mode,
            );
        }
        ("POST", "/api/chat") => {
            let parsed = match parse_json(&req.body) {
                Ok(v) => v,
                Err(e) => {
                    let msg = format!("{{\"error\":{{\"message\":{}}}}}", json_escape(&e));
                    let _ = send_json(&mut stream, "400 Bad Request", &msg);
                    return;
                }
            };
            let msgs = match parsed.get("messages").and_then(|v| v.as_array()) {
                Some(m) => m,
                None => {
                    let _ = send_json(&mut stream, "400 Bad Request", r#"{"error":{"message":"missing 'messages' array"}}"#);
                    return;
                }
            };
            let tools_slice = parsed.get("tools").and_then(|v| v.as_array()).unwrap_or(&[]);
            let req_model = parsed.get("model").and_then(|v| v.as_str());
            let opt_src = parsed.get("options").unwrap_or(&parsed);
            let (mut sampler, mut max_tokens, _, stops, json_mode) = parse_sampler_and_limits(opt_src);
            if let Some(np) = opt_src.get("num_predict").and_then(|v| v.as_f64()) {
                if np > 0.0 { max_tokens = np.clamp(1.0, 4096.0) as usize; }
            }
            if let Some(t) = parsed.get("temperature").and_then(|v| v.as_f64()) {
                sampler.temperature = (t as f32).max(0.0);
            }
            let stream_mode = parsed.get("stream").and_then(|v| v.as_bool()).unwrap_or(true);
            let _ = run_generation(
                &srv,
                &mut stream,
                req_model,
                Some(msgs),
                tools_slice,
                None,
                true,
                true,
                &sampler,
                max_tokens,
                stream_mode,
                &stops,
                json_mode,
            );
        }
        ("POST", "/api/generate") => {
            let parsed = match parse_json(&req.body) {
                Ok(v) => v,
                Err(e) => {
                    let msg = format!("{{\"error\":{{\"message\":{}}}}}", json_escape(&e));
                    let _ = send_json(&mut stream, "400 Bad Request", &msg);
                    return;
                }
            };
            let prompt = match parsed.get("prompt").and_then(|v| v.as_str()) {
                Some(p) => p,
                None => {
                    let _ = send_json(&mut stream, "400 Bad Request", r#"{"error":{"message":"missing 'prompt' string"}}"#);
                    return;
                }
            };
            let req_model = parsed.get("model").and_then(|v| v.as_str());
            let opt_src = parsed.get("options").unwrap_or(&parsed);
            let (sampler, mut max_tokens, _, stops, json_mode) = parse_sampler_and_limits(opt_src);
            if let Some(np) = opt_src.get("num_predict").and_then(|v| v.as_f64()) {
                if np > 0.0 { max_tokens = np.clamp(1.0, 4096.0) as usize; }
            }
            let stream_mode = parsed.get("stream").and_then(|v| v.as_bool()).unwrap_or(true);
            let _ = run_generation(
                &srv,
                &mut stream,
                req_model,
                None,
                &[],
                Some(prompt),
                false,
                true,
                &sampler,
                max_tokens,
                stream_mode,
                &stops,
                json_mode,
            );
        }
        ("POST", "/v1/audio/transcriptions") => {
            let _ = handle_audio_transcriptions(&srv, &mut stream, &req);
        }
        ("POST", "/v1/completions") => {
            let parsed = match parse_json(&req.body) {
                Ok(v) => v,
                Err(e) => {
                    let msg = format!("{{\"error\":{{\"message\":{}}}}}", json_escape(&e));
                    let _ = send_json(&mut stream, "400 Bad Request", &msg);
                    return;
                }
            };
            let prompt = match parsed.get("prompt").and_then(|v| v.as_str()) {
                Some(p) => p,
                None => {
                    let _ = send_json(&mut stream, "400 Bad Request", r#"{"error":{"message":"missing 'prompt' string"}}"#);
                    return;
                }
            };
            let req_model = parsed.get("model").and_then(|v| v.as_str());
            let (sampler, max_tokens, stream_mode, stops, json_mode) = parse_sampler_and_limits(&parsed);
            let _ = run_generation(
                &srv,
                &mut stream,
                req_model,
                None,
                &[],
                Some(prompt),
                false,
                false,
                &sampler,
                max_tokens,
                stream_mode,
                &stops,
                json_mode,
            );
        }
        ("POST", "/v1/audio/speech") => {
            let parsed = match parse_json(&req.body) {
                Ok(v) => v,
                Err(e) => {
                    let msg = format!("{{\"error\":{{\"message\":{}}}}}", json_escape(&e));
                    let _ = send_json(&mut stream, "400 Bad Request", &msg);
                    return;
                }
            };
            let input = match parsed.get("input").and_then(|v| v.as_str()) {
                Some(s) if !s.trim().is_empty() => s,
                _ => {
                    let _ = send_json(&mut stream, "400 Bad Request", r#"{"error":{"message":"missing non-empty 'input' text"}}"#);
                    return;
                }
            };
            let voice = parsed.get("voice").and_then(|v| v.as_str()).unwrap_or("alloy");
            let speed = parsed.get("speed").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
            let (wav_bytes, st) = synthesize_wav(input, voice, speed);
            let audio_sha = hex_encode(&sha256(&wav_bytes));
            let receipt = record_api_receipt(
                &srv,
                "tts-1-formant",
                input,
                &format!("audio/wav sha256={audio_sha} voice={} dur={:.2}s", st.voice, st.duration_s),
                0,
                0.0,
                st.phonemes,
                st.samples,
            );
            let mut hdr = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: audio/wav\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nX-Bitnet-Tts-Voice: {}\r\nX-Bitnet-Tts-Duration-S: {:.3}\r\nX-Tchain-Audio-Sha256: {}\r\n",
                wav_bytes.len(),
                st.voice,
                st.duration_s,
                audio_sha,
            );
            if let Some(ref r) = receipt {
                for (k, v) in receipt_http_headers(r) {
                    hdr.push_str(&format!("{k}: {v}\r\n"));
                }
            }
            hdr.push_str("Connection: close\r\n\r\n");
            let _ = stream.write_all(hdr.as_bytes());
            let _ = stream.write_all(&wav_bytes);
            let _ = stream.flush();
        }
        _ => {
            let _ = send_json(&mut stream, "404 Not Found", r#"{"error":{"message":"route not found"}}"#);
        }
    }
}

/// Start the blocking zero-dependency OpenAI-compatible Multi-Model Router HTTP + SSE server.
pub fn run_server(model: GgufBitnetModel, cfg: ServerConfig) -> io::Result<()> {
    let addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = TcpListener::bind(&addr)?;
    let model_id = if model.model_name.is_empty() {
        model.cfg.arch.clone()
    } else {
        model.model_name.clone()
    };
    let active_alias = if cfg.initial_alias.is_empty() {
        model_id.clone()
    } else {
        cfg.initial_alias.clone()
    };
    let tmac_mb = model.tmac_weight_bytes() as f64 / (1024.0 * 1024.0);
    let emb_mb = model.embedding_bytes() as f64 / (1024.0 * 1024.0);
    let cached_presets = PRESETS.iter().filter(|p| find_local_preset(p).is_some()).count();

    println!("=== bitnet-tryte v{} Multi-Model OpenAI Router ===", env!("CARGO_PKG_VERSION"));
    println!("  Web UI   : http://{addr}/");
    println!("  OpenAI   : http://{addr}/v1/chat/completions  (/v1/audio/speech + /v1/audio/transcriptions + /v1/embeddings + image_url + tools)");
    println!("  Ollama   : http://{addr}/api/tags  (/api/chat + /api/generate + /api/embeddings)");
    println!("  Models   : http://{addr}/v1/models  ({cached_presets}/{} cached HF presets + dynamic pull)", PRESETS.len());
    if let Some(cp) = &cfg.chain_path {
        if cp.is_file() {
            if let Some(tkeys) = &cfg.trusted_pubkeys {
                let ch = ModelChain::load_file(cp)?;
                ch.verify_trusted_publishers(tkeys)
                    .map_err(|e| io::Error::new(io::ErrorKind::PermissionDenied, e))?;
            }
        }
        let sig_tag = if cfg.signing_key.is_some() { " + Ed25519 signed X-Tchain-Receipt headers" } else { " + SHA-256 receipts" };
        let trust_tag = cfg.trusted_pubkeys.as_ref().map(|k| format!(" + {} trusted publisher key(s) enforced", k.len())).unwrap_or_default();
        println!("  .tchain  : {} (/v1/chain/status, /v1/chain/verify, /v1/chain/report, /v1/mesh/status{sig_tag}{trust_tag})", cp.display());
    }
    if !cfg.peers.is_empty() {
        println!("  Mesh     : {} peer(s) ({}) · POST /v1/mesh/sync", cfg.peers.len(), cfg.peers.join(", "));
    }
    if let Some(ref vi) = cfg.vault_index {
        println!(
            "  Vault    : {} chunk(s) across {} file(s) · POST /v1/vault/query",
            vi.chunks.len(),
            vi.file_count
        );
    }
    println!("  Active   : {active_alias} ({}, {} layers, d={}, vocab={})", model.cfg.arch, model.cfg.n_layers, model.cfg.d_model, model.cfg.vocab_size);
    println!("  Backend  : {} ({} threads) | Head: {} | KV: {}", TmacMatrix::simd_backend_name(), cfg.threads, model.head_mode_name(), cfg.kv_mode.as_str());
    println!("  Memory   : loaded in {:.1} ms | T-MAC: {:.1} MB + Embd: {:.1} MB = {:.1} MB total", cfg.load_ms, tmac_mb, emb_mb, tmac_mb + emb_mb);
    println!("  Ready    : listening on http://{addr} (Ctrl+C to stop)\n");

    let vision = match &cfg.mmproj_path {
        Some(mp) => match ClipVisionModel::load(mp) {
            Ok(v) => {
                println!(
                    "  Vision   : {} ({}x{} -> {} visual tokens, OpenAI `image_url` ready!)",
                    v.cfg.name,
                    v.cfg.image_size,
                    v.cfg.image_size,
                    (v.cfg.image_size / v.cfg.patch_size / v.cfg.scale_factor.max(1)).pow(2)
                );
                Some(v)
            }
            Err(e) => {
                eprintln!("Warning: failed to load mmproj {}: {e}", mp.display());
                None
            }
        },
        None => None,
    };
    let vk = if cfg.use_gpu {
        let t_vk = Instant::now();
        match VulkanTransformer::from_model(&model, !cfg.gpu_q8, 2048) {
            Ok(v) => {
                println!(
                    "  GPU      : {} ({}, {:.1} MB VRAM, uploaded in {:.0} ms, 1 vkQueueSubmit/tok!)",
                    v.device_name(),
                    v.quant_label(),
                    v.vram_bytes() as f64 / (1024.0 * 1024.0),
                    t_vk.elapsed().as_secs_f64() * 1000.0
                );
                Some(v)
            }
            Err(e) => {
                eprintln!("  GPU      : Vulkan unavailable ({e}) — falling back to CPU T-MAC");
                None
            }
        }
    } else {
        None
    };
    let scratch = ForwardScratch::new(&model.cfg);
    let cache = GgufKvCache::new_with_mode(model.cfg.n_layers, cfg.kv_mode);
    let pool = TmacPool::new(cfg.threads);
    let self_url = format!("http://{addr}");
    let clean_peers: Vec<String> = cfg
        .peers
        .iter()
        .map(|p| p.trim().trim_end_matches('/').to_string())
        .filter(|p| (p.starts_with("http://") || p.starts_with("https://")) && p != &self_url)
        .collect();
    // Best-effort 1-hop peer gossip announce on startup
    for p in &clean_peers {
        let _ = announce_and_discover_peers(p, &self_url);
    }
    let shared = Arc::new(SharedServer {
        kv_mode: cfg.kv_mode,
        q8_head: cfg.q8_head,
        use_gpu: cfg.use_gpu,
        gpu_q8: cfg.gpu_q8,
        whisper_path: cfg.whisper_path,
        chain_path: cfg.chain_path,
        signing_key: cfg.signing_key,
        trusted_pubkeys: cfg.trusted_pubkeys,
        self_url,
        peers: Mutex::new(clean_peers),
        vault_index: Mutex::new(cfg.vault_index),
        vault_label: Mutex::new(cfg.vault_label),
        chain_lock: Mutex::new(()),
        default_system: cfg.default_system,
        threads: cfg.threads,
        kv_len: AtomicUsize::new(0),
        req_counter: AtomicU64::new(0),
        engine: Mutex::new(EngineState {
            model,
            vk,
            vision,
            whisper: None,
            model_id,
            active_alias,
            load_ms: cfg.load_ms,
            cache,
            prefix_pool: PrefixKvPool::new(4),
            scratch,
            pool,
        }),
    });
    if shared.vault_index.lock().unwrap().is_none() {
        try_reload_vault_from_chain(&shared);
    }

    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                let s = Arc::clone(&shared);
                std::thread::spawn(move || handle_client(stream, s));
            }
            Err(e) => eprintln!("accept error: {e}"),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn openai_tools_instruction_and_call_extraction() {
        let tools_json = parse_json(
            r#"[{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]"#,
        )
        .unwrap();
        let (inst, names) = format_tools_instruction(tools_json.as_array().unwrap());
        assert_eq!(names, vec!["get_weather"]);
        assert!(inst.contains("get_weather") && inst.contains("arguments"));

        let out = r#"<tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>"#;
        let calls = extract_tool_calls(out, &names, 7).unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].1, "get_weather");
        assert!(calls[0].2.contains("Paris"));

        // Raw JSON fallback also works!
        let bare = r#"{"name":"get_weather","arguments":{"city":"Tokyo"}}"#;
        let calls2 = extract_tool_calls(bare, &names, 8).unwrap();
        assert_eq!(calls2[0].1, "get_weather");
        assert!(calls2[0].2.contains("Tokyo"));
    }

    #[test]
    fn multipart_audio_parser_extracts_wav_and_format() {
        let mut body = Vec::new();
        body.extend_from_slice(b"--BOUND123\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper-1\r\n");
        body.extend_from_slice(b"--BOUND123\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\njson\r\n");
        body.extend_from_slice(b"--BOUND123\r\nContent-Disposition: form-data; name=\"file\"; filename=\"speech.wav\"\r\nContent-Type: audio/wav\r\n\r\nRIFF\x24\x00\x00\x00WAVEfmt \r\n");
        body.extend_from_slice(b"--BOUND123--\r\n");
        let (wav, fmt) = extract_audio_payload("multipart/form-data; boundary=BOUND123", &body).unwrap();
        assert_eq!(fmt, "json");
        assert!(wav.starts_with(b"RIFF"));
        assert_eq!(wav.len(), 16);
    }
}
