//! Zero-dependency pure-Rust OpenAI-compatible HTTP/1.1 + SSE streaming server (`bitnet-tryte serve`)
//! powered strictly by `std::net::TcpListener` (`0` external crates!).
//!
//! Endpoints:
//! - `GET  /`                     — Embedded offline dark-mode Web Chat UI (`src/web_ui.html`)
//! - `GET  /health`               — Instant non-blocking server/model health & KV length
//! - `GET  /v1/models`            — OpenAI model list + `bitnet_tryte` hardware telemetry
//! - `POST /v1/chat/completions`  — OpenAI Chat Completions (`stream: true|false`, incremental KV reuse)
//! - `POST /v1/completions`       — OpenAI Legacy Completions (`stream: true|false`)
//! - `POST /v1/reset`             — Clear KV cache cleanly

use crate::chain::ModelChain;
use crate::gguf::GgufFile;
use crate::gguf_model::{
    sample_token, ForwardScratch, GgufBitnetModel, GgufKvCache, KvQuantMode, LoadOptions,
    SamplerConfig,
};
use crate::hub::{find_local_preset, resolve_model_arg, PRESETS};
use crate::json::{json_escape, parse_json, JsonObjectState, JsonValue};
use crate::tmac::{TmacMatrix, TmacPool};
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
    pub chain_path: Option<PathBuf>,
    pub default_system: String,
    pub load_ms: f64,
}

struct EngineState {
    model: GgufBitnetModel,
    model_id: String,
    active_alias: String,
    load_ms: f64,
    cache: GgufKvCache,
    scratch: ForwardScratch,
    pool: TmacPool,
}

struct SharedServer {
    kv_mode: KvQuantMode,
    q8_head: bool,
    chain_path: Option<PathBuf>,
    default_system: String,
    threads: usize,
    kv_len: AtomicUsize,
    req_counter: AtomicU64,
    engine: Mutex<EngineState>,
}

struct HttpRequest {
    method: String,
    path: String,
    body: String,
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
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse().unwrap_or(0);
            }
        }
    }
    if content_length > 16 * 1024 * 1024 {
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
    let body = String::from_utf8_lossy(&body_bytes).into_owned();
    Ok(Some(HttpRequest { method, path, body }))
}

fn send_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &[u8],
) -> io::Result<()> {
    let hdr = format!(
        "HTTP/1.1 {status}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Headers: Content-Type, Authorization\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(hdr.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

fn send_json(stream: &mut TcpStream, status: &str, json: &str) -> io::Result<()> {
    send_response(stream, status, "application/json; charset=utf-8", json.as_bytes())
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

/// Convert OpenAI `messages` array into a formatted chat prompt string matching `BpeTokenizer::format_chat_prompt`.
pub fn format_openai_messages(
    srv_default_system: &str,
    messages: &[JsonValue],
    model: &GgufBitnetModel,
) -> Result<String, String> {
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
            "assistant" => {
                if let Some(u) = pending_user.take() {
                    turns.push((u, content));
                }
            }
            _ => {}
        }
    }

    let user_msg = pending_user.ok_or_else(|| "messages must end with a user message".to_string())?;
    Ok(model.tokenizer.format_chat_prompt(&system, &turns, &user_msg))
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

#[allow(clippy::too_many_arguments)]
fn run_generation(
    srv: &SharedServer,
    stream: &mut TcpStream,
    requested_model: Option<&str>,
    chat_messages: Option<&[JsonValue]>,
    raw_prompt: Option<&str>,
    is_chat: bool,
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
    let prompt_owned = if let Some(msgs) = chat_messages {
        match format_openai_messages(&srv.default_system, msgs, &st.model) {
            Ok(p) => p,
            Err(e) => {
                let msg = format!("{{\"error\":{{\"message\":{}}}}}", json_escape(&e));
                return send_json(stream, "400 Bad Request", &msg);
            }
        }
    } else {
        raw_prompt.unwrap_or("").to_string()
    };
    let prompt_ids = st.model.tokenizer.encode(&prompt_owned, true);
    if prompt_ids.is_empty() {
        return send_json(stream, "400 Bad Request", r#"{"error":{"message":"empty prompt"}}"#);
    }

    let engine = &mut *st;
    let resp_model_id = engine.active_alias.clone();
    let t_pre = Instant::now();
    let (reused_toks, new_prefill_toks) = engine.model.prefill_incremental(
        &prompt_ids,
        &mut engine.cache,
        &mut engine.scratch,
        &engine.pool,
    );
    let prefill_s = t_pre.elapsed().as_secs_f64();
    let prefill_tps = new_prefill_toks as f64 / prefill_s.max(1e-9);
    srv.kv_len.store(engine.cache.seq_len(), Ordering::Relaxed);

    if stream_mode {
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

    let mut rng = sampler.seed;
    let mut recent = prompt_ids.clone();
    let mut pos = prompt_ids.len();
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

        if step + 1 >= max_tokens {
            break;
        }
        if json_mode && json_st.as_ref().map_or(true, |s| s.is_complete()) {
            finish_reason = "stop";
            break;
        }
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
    srv.kv_len.store(kv_seq_len, Ordering::Relaxed);

    let timings_json = format!(
        "{{\"kv_reused_tokens\":{},\"prefill_tokens\":{},\"prefill_ms\":{:.1},\"prefill_tps\":{:.2},\"decode_tokens\":{},\"decode_ms\":{:.1},\"decode_tps\":{:.2},\"kv_seq_len\":{}}}",
        reused_toks,
        new_prefill_toks,
        prefill_s * 1000.0,
        prefill_tps,
        gen_tokens,
        decode_s * 1000.0,
        decode_tps,
        kv_seq_len,
    );
    let usage_json = format!(
        "{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}",
        prompt_ids.len(),
        gen_tokens,
        prompt_ids.len() + gen_tokens,
    );

    if stream_mode {
        let final_chunk = if is_chat {
            format!(
                "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":{}}}],\"usage\":{},\"timings\":{}}}",
                json_escape(&id_str),
                created,
                json_escape(&resp_model_id),
                json_escape(finish_reason),
                usage_json,
                timings_json,
            )
        } else {
            format!(
                "{{\"id\":{},\"object\":\"text_completion\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"text\":\"\",\"finish_reason\":{}}}],\"usage\":{},\"timings\":{}}}",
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
    } else {
        let resp = if is_chat {
            format!(
                "{{\"id\":{},\"object\":\"chat.completion\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{}}},\"finish_reason\":{}}}],\"usage\":{},\"timings\":{}}}",
                json_escape(&id_str),
                created,
                json_escape(&resp_model_id),
                json_escape(full_text.trim_start_matches('\n')),
                json_escape(finish_reason),
                usage_json,
                timings_json,
            )
        } else {
            format!(
                "{{\"id\":{},\"object\":\"text_completion\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"text\":{},\"finish_reason\":{}}}],\"usage\":{},\"timings\":{}}}",
                json_escape(&id_str),
                created,
                json_escape(&resp_model_id),
                json_escape(&full_text),
                json_escape(finish_reason),
                usage_json,
                timings_json,
            )
        };
        send_json(stream, "200 OK", &resp)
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
            srv.kv_len.store(0, Ordering::Relaxed);
            let _ = send_json(&mut stream, "200 OK", r#"{"status":"cleared","kv_len":0}"#);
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
            let req_model = parsed.get("model").and_then(|v| v.as_str());
            let (sampler, max_tokens, stream_mode, stops, json_mode) = parse_sampler_and_limits(&parsed);
            let _ = run_generation(
                &srv,
                &mut stream,
                req_model,
                Some(msgs),
                None,
                true,
                &sampler,
                max_tokens,
                stream_mode,
                &stops,
                json_mode,
            );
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
                Some(prompt),
                false,
                &sampler,
                max_tokens,
                stream_mode,
                &stops,
                json_mode,
            );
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
    println!("  OpenAI   : http://{addr}/v1/chat/completions  (dynamic `model` hot-swapping + SSE)");
    println!("  Models   : http://{addr}/v1/models  ({cached_presets}/{} cached HF presets + dynamic pull)", PRESETS.len());
    if let Some(cp) = &cfg.chain_path {
        println!("  .tchain  : {} (address via `model: \"chain:<id>\"`)", cp.display());
    }
    println!("  Active   : {active_alias} ({}, {} layers, d={}, vocab={})", model.cfg.arch, model.cfg.n_layers, model.cfg.d_model, model.cfg.vocab_size);
    println!("  Backend  : {} ({} threads) | Head: {} | KV: {}", TmacMatrix::simd_backend_name(), cfg.threads, model.head_mode_name(), cfg.kv_mode.as_str());
    println!("  Memory   : loaded in {:.1} ms | T-MAC: {:.1} MB + Embd: {:.1} MB = {:.1} MB total", cfg.load_ms, tmac_mb, emb_mb, tmac_mb + emb_mb);
    println!("  Ready    : listening on http://{addr} (Ctrl+C to stop)\n");

    let scratch = ForwardScratch::new(&model.cfg);
    let cache = GgufKvCache::new_with_mode(model.cfg.n_layers, cfg.kv_mode);
    let pool = TmacPool::new(cfg.threads);
    let shared = Arc::new(SharedServer {
        kv_mode: cfg.kv_mode,
        q8_head: cfg.q8_head,
        chain_path: cfg.chain_path,
        default_system: cfg.default_system,
        threads: cfg.threads,
        kv_len: AtomicUsize::new(0),
        req_counter: AtomicU64::new(0),
        engine: Mutex::new(EngineState {
            model,
            model_id,
            active_alias,
            load_ms: cfg.load_ms,
            cache,
            scratch,
            pool,
        }),
    });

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
