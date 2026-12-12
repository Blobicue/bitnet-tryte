//! Zero-dependency HTTP/1.1 **`.tchain` P2P Sync Server & Incremental Sync Client** (`v0.11.0`):
//! - `bitnet-tryte chain serve <file.tchain> [--host 127.0.0.1] [--port 8090]`
//!   Serves `.tchain` headers, raw `TBLK` binary blocks, `O(log N)` Merkle shard inclusion proofs,
//!   and full `.tchain` downloads with full CORS headers (so browser Tab 4 can sync live!).
//! - `bitnet-tryte chain sync <local.tchain> <peer_url>`
//!   Incrementally pulls ONLY missing blocks (`local_height..peer_height`), cryptographically
//!   verifies every block header, PoW target, Merkle root, and Ed25519 signature before saving.

use crate::chain::{hex_encode, ChainBlock, ModelChain};
use crate::json::{json_escape, parse_json};
use std::collections::BTreeSet;
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Shared `.tchain` P2P node state holding the immutable chain + live gossip peer registry.
pub struct MeshNodeState {
    pub chain: ModelChain,
    pub self_url: String,
    pub peers: Mutex<BTreeSet<String>>,
}

impl MeshNodeState {
    pub fn new(chain: ModelChain, self_url: String, seed_peers: &[String]) -> Self {
        let mut set = BTreeSet::new();
        for p in seed_peers {
            let clean = p.trim().trim_end_matches('/').to_string();
            if (clean.starts_with("http://") || clean.starts_with("https://")) && clean != self_url {
                set.insert(clean);
            }
        }
        Self { chain, self_url, peers: Mutex::new(set) }
    }
}

pub fn build_chain_info_json(chain: &ModelChain) -> String {
    let rep = chain.verify();
    let models = chain.list_models();
    let receipts = chain.list_receipts();
    let m_json: Vec<String> = models
        .iter()
        .map(|m| {
            format!(
                "{{\"model_id\":{},\"arch\":{},\"storage\":{},\"bytes\":{},\"shards\":{},\"manifest_height\":{},\"merkle_root\":{},\"signed\":{},\"publisher_pubkey\":{}}}",
                json_escape(&m.model_id),
                json_escape(&m.arch),
                json_escape(&m.storage_mode),
                m.total_bytes,
                m.shard_count,
                m.manifest_height,
                json_escape(&m.merkle_root),
                m.signature.is_some(),
                json_escape(m.publisher_pubkey.as_deref().unwrap_or("")),
            )
        })
        .collect();
    let r_json: Vec<String> = receipts
        .iter()
        .map(|r| {
            format!(
                "{{\"height\":{},\"model_id\":{},\"output_sha256\":{},\"signed\":{},\"signer_pubkey\":{}}}",
                r.block_height,
                json_escape(&r.model_id),
                json_escape(&r.output_sha256),
                r.signature.is_some(),
                json_escape(r.signer_pubkey.as_deref().unwrap_or("")),
            )
        })
        .collect();
    format!(
        "{{\"version\":{},\"blocks\":{},\"difficulty\":{},\"tip_hash\":{},\"valid\":{},\"signed_models\":{},\"signed_receipts\":{},\"models\":[{}],\"receipts\":[{}]}}",
        json_escape(env!("CARGO_PKG_VERSION")),
        rep.block_count,
        chain.default_difficulty,
        json_escape(&rep.tip_hash),
        rep.valid,
        rep.signed_models,
        rep.signed_receipts,
        m_json.join(","),
        r_json.join(","),
    )
}

fn send_http(stream: &mut TcpStream, status: &str, content_type: &str, body: &[u8]) -> io::Result<()> {
    let hdr = format!(
        "HTTP/1.1 {status}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Access-Control-Allow-Headers: Content-Type\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(hdr.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

pub fn handle_mesh_connection(mut stream: TcpStream, node: Arc<MeshNodeState>) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let mut buf = [0u8; 8192];
    let n = match stream.read(&mut buf) {
        Ok(n) if n > 0 => n,
        _ => return,
    };
    let req = String::from_utf8_lossy(&buf[..n]);
    let first = req.lines().next().unwrap_or("");
    let mut parts = first.split_whitespace();
    let method = parts.next().unwrap_or("");
    let raw_path = parts.next().unwrap_or("/");
    let path = raw_path.split('?').next().unwrap_or("/");
    let body_str = req.split_once("\r\n\r\n").map(|(_, b)| b.trim()).unwrap_or("");

    if method == "OPTIONS" {
        let _ = send_http(&mut stream, "204 No Content", "text/plain", &[]);
        return;
    }

    if method == "POST" && path == "/chain/peers/announce" {
        let peer_candidate = parse_json(body_str)
            .ok()
            .and_then(|v| v.get("peer").and_then(|p| p.as_str()).map(|s| s.to_string()))
            .unwrap_or_else(|| body_str.trim_matches('"').to_string());
        let clean = peer_candidate.trim().trim_end_matches('/').to_string();
        let mut added = false;
        if (clean.starts_with("http://") || clean.starts_with("https://"))
            && clean.len() <= 256
            && clean != node.self_url
        {
            let mut guard = node.peers.lock().unwrap();
            if guard.len() < 128 {
                added = guard.insert(clean.clone());
            }
        }
        let peers_list: Vec<String> = node.peers.lock().unwrap().iter().map(|p| json_escape(p)).collect();
        let out = format!(
            "{{\"ok\":true,\"added\":{added},\"self_url\":{},\"peers\":[{}]}}",
            json_escape(&node.self_url),
            peers_list.join(","),
        );
        let _ = send_http(&mut stream, "200 OK", "application/json; charset=utf-8", out.as_bytes());
        return;
    }

    if method != "GET" {
        let _ = send_http(&mut stream, "405 Method Not Allowed", "application/json", br#"{"error":"GET or POST /chain/peers/announce only"}"#);
        return;
    }

    let chain = &node.chain;
    if path == "/chain/peers" {
        let peers_list: Vec<String> = node.peers.lock().unwrap().iter().map(|p| json_escape(p)).collect();
        let out = format!(
            "{{\"self_url\":{},\"peer_count\":{},\"peers\":[{}]}}",
            json_escape(&node.self_url),
            peers_list.len(),
            peers_list.join(","),
        );
        let _ = send_http(&mut stream, "200 OK", "application/json; charset=utf-8", out.as_bytes());
        return;
    }
    if let Some(h_str) = path.strip_prefix("/chain/delta/") {
        if let Ok(from_h) = h_str.parse::<usize>() {
            let total = chain.blocks.len();
            let avail = total.saturating_sub(from_h);
            let rep = chain.verify();
            let from_u64 = from_h as u64;
            let new_models: Vec<String> = chain
                .list_models()
                .into_iter()
                .filter(|m| m.manifest_height >= from_u64)
                .map(|m| {
                    format!(
                        "{{\"model_id\":{},\"manifest_height\":{},\"merkle_root\":{},\"signed\":{}}}",
                        json_escape(&m.model_id),
                        m.manifest_height,
                        json_escape(&m.merkle_root),
                        m.signature.is_some(),
                    )
                })
                .collect();
            let new_receipts = chain.list_receipts().into_iter().filter(|r| r.block_height >= from_u64).count();
            let out = format!(
                "{{\"from\":{from_h},\"to\":{total},\"blocks_available\":{avail},\"tip_hash\":{},\"valid\":{},\"delta_models\":[{}],\"delta_receipts\":{new_receipts}}}",
                json_escape(&rep.tip_hash),
                rep.valid,
                new_models.join(","),
            );
            let _ = send_http(&mut stream, "200 OK", "application/json; charset=utf-8", out.as_bytes());
            return;
        }
    }
    if path == "/" || path == "/chain/info" {
        let body = build_chain_info_json(chain);
        let _ = send_http(&mut stream, "200 OK", "application/json; charset=utf-8", body.as_bytes());
        return;
    }
    if path == "/chain/raw" {
        let raw = chain.to_bytes();
        let _ = send_http(&mut stream, "200 OK", "application/octet-stream", &raw);
        return;
    }
    if let Some(h_str) = path.strip_prefix("/chain/block/") {
        if let Ok(h) = h_str.parse::<usize>() {
            if let Some(blk) = chain.blocks.get(h) {
                let wire = blk.to_wire_bytes();
                let _ = send_http(&mut stream, "200 OK", "application/octet-stream", &wire);
                return;
            }
        }
        let _ = send_http(&mut stream, "404 Not Found", "application/json", br#"{"error":"block not found"}"#);
        return;
    }
    if let Some(rest) = path.strip_prefix("/chain/proof/") {
        if let Some((model_id, idx_str)) = rest.rsplit_once('/') {
            if let Ok(idx) = idx_str.parse::<usize>() {
                if let Ok((info, proof)) = chain.prove_shard(model_id, idx) {
                    let steps_j: Vec<String> = proof
                        .steps
                        .iter()
                        .map(|(h, right)| {
                            format!("{{\"sibling\":{},\"is_right\":{right}}}", json_escape(&hex_encode(h)))
                        })
                        .collect();
                    let body = format!(
                        "{{\"model_id\":{},\"shard_index\":{},\"merkle_root\":{},\"leaf_hash\":{},\"steps\":[{}]}}",
                        json_escape(&info.model_id),
                        proof.leaf_index,
                        json_escape(&info.merkle_root),
                        json_escape(&hex_encode(&proof.leaf_hash)),
                        steps_j.join(","),
                    );
                    let _ = send_http(&mut stream, "200 OK", "application/json; charset=utf-8", body.as_bytes());
                    return;
                }
            }
        }
        let _ = send_http(&mut stream, "404 Not Found", "application/json", br#"{"error":"proof not found"}"#);
        return;
    }
    let _ = send_http(&mut stream, "404 Not Found", "application/json", br#"{"error":"not found"}"#);
}

pub fn handle_chain_connection(stream: TcpStream, chain: Arc<ModelChain>) {
    let node = Arc::new(MeshNodeState::new((*chain).clone(), String::new(), &[]));
    handle_mesh_connection(stream, node);
}

/// Announce `self_url` to a peer `.tchain` node (`POST /chain/peers/announce`) and return its known peers.
pub fn announce_and_discover_peers(peer_url: &str, self_url: &str) -> io::Result<Vec<String>> {
    let base = peer_url.trim_end_matches('/');
    let (host, port, _) = parse_http_url(base)?;
    let mut stream = TcpStream::connect((host.as_str(), port))?;
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    let body = format!("{{\"peer\":{}}}", json_escape(self_url));
    let req = format!(
        "POST /chain/peers/announce HTTP/1.1\r\nHost: {host}:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(req.as_bytes())?;
    stream.flush()?;
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw)?;
    let hdr_end = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "malformed HTTP response"))?;
    let text = std::str::from_utf8(&raw[hdr_end + 4..])
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let val = parse_json(text).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let mut out = Vec::new();
    if let Some(arr) = val.get("peers").and_then(|v| v.as_array()) {
        for p in arr {
            if let Some(s) = p.as_str() {
                out.push(s.to_string());
            }
        }
    }
    Ok(out)
}

/// Serve a verified `.tchain` file with P2P mesh gossip discovery (`--peers`), delta verification, and full CORS!
pub fn serve_chain_with_peers(chain: ModelChain, host: &str, port: u16, seed_peers: &[String]) -> io::Result<()> {
    let addr = format!("{host}:{port}");
    let self_url = format!("http://{addr}");
    let listener = TcpListener::bind(&addr)?;
    let node = Arc::new(MeshNodeState::new(chain, self_url.clone(), seed_peers));
    // 1-hop gossip handshake with seed peers on startup
    for seed in seed_peers {
        if let Ok(discovered) = announce_and_discover_peers(seed, &self_url) {
            let mut guard = node.peers.lock().unwrap();
            for p in discovered {
                if p != self_url {
                    guard.insert(p);
                }
            }
        }
    }
    let peer_cnt = node.peers.lock().unwrap().len();
    println!("Listening on http://{addr}/chain/info (Mesh P2P gossip ready: {peer_cnt} peers, /chain/peers, /chain/delta/<h>, CORS enabled)");
    for stream in listener.incoming().flatten() {
        let st = Arc::clone(&node);
        std::thread::spawn(move || handle_mesh_connection(stream, st));
    }
    Ok(())
}

/// Serve a verified `.tchain` file over HTTP/1.1 (`0` external crates, CORS-enabled).
pub fn serve_chain(chain: ModelChain, host: &str, port: u16) -> io::Result<()> {
    serve_chain_with_peers(chain, host, port, &[])
}

// ============================================================================
// Zero-Dep HTTP/1.1 Sync Client (pure TcpStream for http://, curl fallback for https://)
// ============================================================================

fn parse_http_url(url: &str) -> io::Result<(String, u16, String)> {
    let rest = url.strip_prefix("http://").ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidInput, "expected http:// URL")
    })?;
    let (host_port, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    let (host, port) = match host_port.rsplit_once(':') {
        Some((h, p)) => (
            h.to_string(),
            p.parse::<u16>().map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid port"))?,
        ),
        None => (host_port.to_string(), 80u16),
    };
    Ok((host, port, path.to_string()))
}

fn http_get_bytes_with_timeout(url: &str, timeout_secs: u64) -> io::Result<Vec<u8>> {
    if url.starts_with("https://") {
        let curl_bin = if cfg!(windows) { "curl.exe" } else { "curl" };
        let out = std::process::Command::new(curl_bin)
            .args(["-sSL", "--fail", "--max-time", &timeout_secs.to_string(), url])
            .output()?;
        if !out.status.success() {
            return Err(io::Error::new(io::ErrorKind::Other, format!("HTTPS GET failed: {url}")));
        }
        return Ok(out.stdout);
    }
    let (host, port, path) = parse_http_url(url)?;
    let mut stream = TcpStream::connect((host.as_str(), port))?;
    stream.set_read_timeout(Some(Duration::from_secs(timeout_secs)))?;
    stream.set_write_timeout(Some(Duration::from_secs(timeout_secs)))?;
    let req = format!(
        "GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\nUser-Agent: bitnet-tryte\r\n\r\n"
    );
    stream.write_all(req.as_bytes())?;
    stream.flush()?;

    let mut raw = Vec::new();
    stream.read_to_end(&mut raw)?;
    let hdr_end = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "malformed HTTP response"))?;
    let hdr_text = String::from_utf8_lossy(&raw[..hdr_end]);
    let status_line = hdr_text.lines().next().unwrap_or("");
    if !status_line.contains(" 200 ") {
        return Err(io::Error::new(
            io::ErrorKind::Other,
            format!("HTTP error from {url}: {status_line}"),
        ));
    }
    Ok(raw[hdr_end + 4..].to_vec())
}

fn http_get_bytes(url: &str) -> io::Result<Vec<u8>> {
    http_get_bytes_with_timeout(url, 30)
}

#[derive(Debug, Clone)]
pub struct PeerStatus {
    pub url: String,
    pub online: bool,
    pub blocks: usize,
    pub tip_hash: String,
    pub valid: bool,
    pub signed_models: usize,
    pub signed_receipts: usize,
    pub latency_ms: f64,
    pub error: Option<String>,
}

/// Probe a remote `.tchain` mesh peer (`GET /chain/info`) with a short timeout.
pub fn probe_peer_status(peer_url: &str) -> PeerStatus {
    let base = peer_url.trim().trim_end_matches('/').to_string();
    let t0 = std::time::Instant::now();
    match http_get_bytes_with_timeout(&format!("{base}/chain/info"), 4) {
        Ok(bytes) => {
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            let text = String::from_utf8_lossy(&bytes);
            match parse_json(&text) {
                Ok(v) => PeerStatus {
                    url: base,
                    online: true,
                    blocks: v.get("blocks").and_then(|x| x.as_f64()).unwrap_or(0.0) as usize,
                    tip_hash: v.get("tip_hash").and_then(|x| x.as_str()).unwrap_or("").to_string(),
                    valid: v.get("valid").and_then(|x| x.as_bool()).unwrap_or(false),
                    signed_models: v.get("signed_models").and_then(|x| x.as_f64()).unwrap_or(0.0) as usize,
                    signed_receipts: v.get("signed_receipts").and_then(|x| x.as_f64()).unwrap_or(0.0) as usize,
                    latency_ms: ms,
                    error: None,
                },
                Err(e) => PeerStatus {
                    url: base,
                    online: false,
                    blocks: 0,
                    tip_hash: String::new(),
                    valid: false,
                    signed_models: 0,
                    signed_receipts: 0,
                    latency_ms: ms,
                    error: Some(format!("invalid JSON: {e}")),
                },
            }
        }
        Err(e) => PeerStatus {
            url: base,
            online: false,
            blocks: 0,
            tip_hash: String::new(),
            valid: false,
            signed_models: 0,
            signed_receipts: 0,
            latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
            error: Some(e.to_string()),
        },
    }
}

#[derive(Debug, Clone)]
pub struct SyncReport {
    pub local_before: usize,
    pub peer_blocks: usize,
    pub fetched_blocks: usize,
    pub tip_hash: String,
    pub signed_models: usize,
    pub signed_receipts: usize,
}

/// Incrementally sync a local `.tchain` file from a peer HTTP/HTTPS `.tchain` node,
/// verifying every downloaded block's PoW, SHA-256 chain links, Merkle roots, Ed25519 signatures,
/// and optional Publisher Trust-Anchor allowlist (`trusted_pubkeys`) BEFORE saving to disk!
pub fn sync_chain_from_peer_trusted<F: FnMut(usize, usize)>(
    local_path: &Path,
    peer_url: &str,
    trusted_pubkeys: Option<&[[u8; 32]]>,
    mut on_block: F,
) -> io::Result<SyncReport> {
    let base = peer_url.trim_end_matches('/');
    let info_bytes = http_get_bytes(&format!("{base}/chain/info"))?;
    let info_str = std::str::from_utf8(&info_bytes)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let info_val = parse_json(info_str).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let peer_blocks = info_val.get("blocks").and_then(|v| v.as_f64()).unwrap_or(0.0) as usize;
    let peer_diff = info_val.get("difficulty").and_then(|v| v.as_f64()).unwrap_or(8.0) as u32;

    let mut chain = if local_path.is_file() {
        ModelChain::load_file(local_path)?
    } else {
        ModelChain { default_difficulty: peer_diff, blocks: Vec::new() }
    };
    let local_before = chain.blocks.len();

    if local_before > peer_blocks {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("local chain ({local_before} blocks) is already ahead of peer ({peer_blocks} blocks)"),
        ));
    }
    // Check common-ancestor tip match to prevent silent fork mixing
    if local_before > 0 {
        let peer_prev_wire = http_get_bytes(&format!("{base}/chain/block/{}", local_before - 1))?;
        let peer_prev = ChainBlock::from_wire_bytes(&peer_prev_wire)?;
        if peer_prev.block_hash != chain.blocks[local_before - 1].block_hash {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "fork detected: local tip hash does not match peer block at same height",
            ));
        }
    }

    let missing = peer_blocks - local_before;
    for (idx, h) in (local_before..peer_blocks).enumerate() {
        let wire = http_get_bytes(&format!("{base}/chain/block/{h}"))?;
        let blk = ChainBlock::from_wire_bytes(&wire)?;
        chain.append_verified_block(blk)?;
        on_block(idx + 1, missing);
    }

    let rep = chain.verify();
    if !rep.valid {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("synced chain failed cryptographic audit: {}", rep.errors.join("; ")),
        ));
    }
    if let Some(tkeys) = trusted_pubkeys {
        chain
            .verify_trusted_publishers(tkeys)
            .map_err(|e| io::Error::new(io::ErrorKind::PermissionDenied, e))?;
    }
    if missing > 0 || !local_path.is_file() {
        chain.save_file(local_path)?;
    }

    Ok(SyncReport {
        local_before,
        peer_blocks,
        fetched_blocks: missing,
        tip_hash: rep.tip_hash,
        signed_models: rep.signed_models,
        signed_receipts: rep.signed_receipts,
    })
}

/// Incrementally sync a local `.tchain` file from a peer HTTP/HTTPS `.tchain` node,
/// verifying every downloaded block's PoW, SHA-256 chain links, Merkle roots, and Ed25519 signatures.
pub fn sync_chain_from_peer<F: FnMut(usize, usize)>(
    local_path: &Path,
    peer_url: &str,
    on_block: F,
) -> io::Result<SyncReport> {
    sync_chain_from_peer_trusted(local_path, peer_url, None, on_block)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ed25519::Ed25519Keypair;
    use crate::gguf_model::build_demo_bitnet_gguf_bytes;

    #[test]
    fn http_p2p_chain_serve_and_incremental_sync_with_ed25519_signatures() {
        let kp = Ed25519Keypair::from_seed([0x42u8; 32]);
        let demo = build_demo_bitnet_gguf_bytes();
        let mut src = ModelChain::new(4, "p2p-sync-test");
        let m = src
            .embed_model_bytes_signed("signed-demo", &demo, 64 * 1024, Some(&kp), |_, _| {})
            .unwrap();
        src.record_inference_receipt_signed(
            "signed-demo",
            &m.merkle_root,
            "Tryte",
            "BitNet",
            42,
            0.0,
            2,
            2,
            Some(&kp),
        );
        let src_rep = src.verify();
        assert!(src_rep.valid, "source chain invalid: {:?}", src_rep.errors);
        assert_eq!(src_rep.signed_models, 1);
        assert_eq!(src_rep.signed_receipts, 1);

        // Bind ephemeral localhost port & serve a finite number of requests in background thread
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let shared = Arc::new(src.clone());
        let expected_reqs = src.blocks.len() + 4; // info + blocks + proof + incremental check
        let srv_handle = std::thread::spawn(move || {
            for stream in listener.incoming().take(expected_reqs).flatten() {
                handle_chain_connection(stream, Arc::clone(&shared));
            }
        });

        let tmp_path = std::env::temp_dir().join(format!("bitnet_tryte_p2p_test_{port}.tchain"));
        let _ = std::fs::remove_file(&tmp_path);
        let peer_url = format!("http://127.0.0.1:{port}");

        // 1. Fresh sync pulls all blocks & verifies Ed25519 + Merkle roots
        let rep = sync_chain_from_peer(&tmp_path, &peer_url, |_, _| {}).unwrap();
        assert_eq!(rep.local_before, 0);
        assert_eq!(rep.fetched_blocks, src.blocks.len());
        assert_eq!(rep.signed_models, 1);
        assert_eq!(rep.signed_receipts, 1);
        assert_eq!(rep.tip_hash, src_rep.tip_hash);

        // 2. Second sync is an instant 0-block incremental no-op!
        let rep2 = sync_chain_from_peer(&tmp_path, &peer_url, |_, _| {}).unwrap();
        assert_eq!(rep2.fetched_blocks, 0);

        // 3. Verify remote Merkle inclusion proof endpoint
        let proof_bytes = http_get_bytes(&format!("{peer_url}/chain/proof/signed-demo/1")).unwrap();
        let proof_str = std::str::from_utf8(&proof_bytes).unwrap();
        assert!(proof_str.contains(&m.merkle_root));

        // 4. Verify extracted model from synced .tchain is bit-identical to original demo GGUF!
        let synced_chain = ModelChain::load_file(&tmp_path).unwrap();
        let (_, extracted) = synced_chain.extract_model_bytes("signed-demo").unwrap();
        assert_eq!(extracted, demo);

        // Clean up listener & temp file
        let _ = http_get_bytes(&format!("{peer_url}/chain/info"));
        let _ = srv_handle.join();
        let _ = std::fs::remove_file(&tmp_path);
    }

    #[test]
    fn mesh_peer_gossip_announce_and_delta_endpoint() {
        let demo = build_demo_bitnet_gguf_bytes();
        let mut src = ModelChain::new(4, "mesh-gossip-test");
        src.embed_model_bytes("mesh-demo", &demo, 64 * 1024).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let self_url = format!("http://127.0.0.1:{port}");
        let node = Arc::new(MeshNodeState::new(src, self_url.clone(), &["http://127.0.0.1:18099".into()]));
        let n_srv = Arc::clone(&node);
        let h = std::thread::spawn(move || {
            for stream in listener.incoming().take(3).flatten() {
                handle_mesh_connection(stream, Arc::clone(&n_srv));
            }
        });
        let peers = announce_and_discover_peers(&self_url, "http://127.0.0.1:18098").unwrap();
        assert!(peers.contains(&"http://127.0.0.1:18099".to_string()));
        assert!(peers.contains(&"http://127.0.0.1:18098".to_string()));
        let peers_raw = http_get_bytes(&format!("{self_url}/chain/peers")).unwrap();
        assert!(std::str::from_utf8(&peers_raw).unwrap().contains("18098"));
        let delta_raw = http_get_bytes(&format!("{self_url}/chain/delta/1")).unwrap();
        let delta_str = std::str::from_utf8(&delta_raw).unwrap();
        assert!(delta_str.contains("\"mesh-demo\""));
        assert!(delta_str.contains("\"valid\":true"));
        let _ = h.join();
    }

    #[test]
    fn trusted_mesh_sync_enforces_publisher_allowlist_and_probes_peer() {
        let kp_good = Ed25519Keypair::from_seed([0x77u8; 32]);
        let kp_other = Ed25519Keypair::from_seed([0x88u8; 32]);
        let demo = build_demo_bitnet_gguf_bytes();
        let mut src = ModelChain::new(4, "trusted-mesh-test");
        let m = src
            .embed_model_bytes_signed("trusted-demo", &demo, 64 * 1024, Some(&kp_good), |_, _| {})
            .unwrap();
        src.record_inference_receipt_signed(
            "trusted-demo",
            &m.merkle_root,
            "q",
            "a",
            1,
            0.0,
            2,
            2,
            Some(&kp_good),
        );
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let peer_url = format!("http://127.0.0.1:{port}");
        let shared = Arc::new(src.clone());
        let expected = 1 + (src.blocks.len() + 1) * 2;
        let srv_h = std::thread::spawn(move || {
            for stream in listener.incoming().take(expected).flatten() {
                handle_chain_connection(stream, Arc::clone(&shared));
            }
        });

        let st = probe_peer_status(&peer_url);
        assert!(st.online && st.valid && st.blocks == src.blocks.len());
        assert_eq!(st.signed_models, 1);
        assert_eq!(st.signed_receipts, 1);

        let tmp_bad = std::env::temp_dir().join(format!("bitnet_tryte_trust_bad_{port}.tchain"));
        let _ = std::fs::remove_file(&tmp_bad);
        let err = sync_chain_from_peer_trusted(&tmp_bad, &peer_url, Some(&[kp_other.public_key]), |_, _| {});
        assert!(err.is_err(), "untrusted publisher key must be rejected");
        assert!(!tmp_bad.exists(), "rejected chain must not be written to disk");

        let tmp_ok = std::env::temp_dir().join(format!("bitnet_tryte_trust_ok_{port}.tchain"));
        let _ = std::fs::remove_file(&tmp_ok);
        let rep = sync_chain_from_peer_trusted(&tmp_ok, &peer_url, Some(&[kp_good.public_key]), |_, _| {}).unwrap();
        assert_eq!(rep.fetched_blocks, src.blocks.len());
        assert!(tmp_ok.exists());
        let _ = std::fs::remove_file(&tmp_ok);
        let _ = srv_h.join();
    }
}
