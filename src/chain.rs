//! Zero-dependency pure-Rust **Model Blockchain (`.tchain`)** (`v0.10.0`):
//! - **FIPS 180-4 SHA-256** (pure Rust, verified against NIST test vectors, `0` crates)
//! - **Domain-Separated Binary Merkle Trees** (`0x00` leaves / `0x01` internal nodes) + `O(log N)` inclusion proofs
//! - **Hybrid Model Storage**:
//!   - Small 1.58-bit models / LoRAs (`<= chunk_size`) embed directly inside a single **`ModelInline`** block.
//!   - Larger quantized GGUFs (`SmolLM2-135M`, `Qwen2.5-0.5B`, `Gemma-3-1B`, `Llama-3.2-1B`, `BitNet-2B`)
//!     are split into **`ModelShard`** blocks and sealed by a **`ModelManifest`** block carrying the exact
//!     Merkle root and per-shard cryptographic commitments.
//! - **Verifiable Inference Receipts (`InferenceReceipt` blocks)** record `(model_merkle_root, prompt_sha256,
//!   output_sha256, seed, temp, token counts)` directly on the chain tip.

use crate::ed25519::{hex_decode_64, verify_signature, Ed25519Keypair};
use crate::gguf::GgufFile;
use crate::json::{json_escape, parse_json, JsonValue};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::Path;
#[cfg(not(target_arch = "wasm32"))]
use std::time::{SystemTime, UNIX_EPOCH};

pub const CHAIN_MAGIC: &[u8; 4] = b"TCHN";
pub const BLOCK_MAGIC: &[u8; 4] = b"TBLK";
pub const CHAIN_FORMAT_VERSION: u32 = 1;
pub const DEFAULT_CHUNK_BYTES: usize = 4 * 1024 * 1024; // 4 MiB per shard block
pub const DEFAULT_DIFFICULTY: u32 = 8; // 8 leading zero bits (~256 hashes, ~0.2 ms)

// ============================================================================
// Pure-Rust FIPS 180-4 SHA-256 (0 external dependencies)
// ============================================================================

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

#[derive(Clone)]
pub struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bits: u64,
}

impl Sha256 {
    pub fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bits: 0,
        }
    }

    #[inline]
    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(SHA256_K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64) * 8);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let blk = self.buf;
                self.compress(&blk);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let blk: &[u8; 64] = data[..64].try_into().unwrap();
            self.compress(blk);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            for b in &mut self.buf[self.buf_len..64] {
                *b = 0;
            }
            let blk = self.buf;
            self.compress(&blk);
            self.buf_len = 0;
        }
        for b in &mut self.buf[self.buf_len..56] {
            *b = 0;
        }
        self.buf[56..64].copy_from_slice(&self.total_bits.to_be_bytes());
        let blk = self.buf;
        self.compress(&blk);

        let mut out = [0u8; 32];
        for (i, &v) in self.state.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&v.to_be_bytes());
        }
        out
    }
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0F) as usize] as char);
    }
    s
}

pub fn hex_decode_32(s: &str) -> io::Result<[u8; 32]> {
    let b = s.as_bytes();
    if b.len() != 64 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "expected 64-char hex hash"));
    }
    let hex_val = |c: u8| -> io::Result<u8> {
        match c {
            b'0'..=b'9' => Ok(c - b'0'),
            b'a'..=b'f' => Ok(c - b'a' + 10),
            b'A'..=b'F' => Ok(c - b'A' + 10),
            _ => Err(io::Error::new(io::ErrorKind::InvalidData, "invalid hex character")),
        }
    };
    let mut out = [0u8; 32];
    for i in 0..32 {
        out[i] = (hex_val(b[i * 2])? << 4) | hex_val(b[i * 2 + 1])?;
    }
    Ok(out)
}

#[inline]
pub fn leading_zero_bits(hash: &[u8; 32]) -> u32 {
    let mut bits = 0u32;
    for &b in hash {
        if b == 0 {
            bits += 8;
        } else {
            bits += b.leading_zeros();
            break;
        }
    }
    bits
}

// ============================================================================
// Domain-Separated Binary Merkle Tree & Inclusion Proofs
// ============================================================================

fn merkle_leaf(raw_hash: &[u8; 32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(&[0x00]);
    h.update(raw_hash);
    h.finalize()
}

fn merkle_node(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(&[0x01]);
    h.update(left);
    h.update(right);
    h.finalize()
}

pub fn merkle_root(leaf_hashes: &[[u8; 32]]) -> [u8; 32] {
    if leaf_hashes.is_empty() {
        return sha256(&[]);
    }
    let mut level: Vec<[u8; 32]> = leaf_hashes.iter().map(merkle_leaf).collect();
    while level.len() > 1 {
        let mut next = Vec::with_capacity(level.len().div_ceil(2));
        let mut i = 0;
        while i < level.len() {
            let l = &level[i];
            let r = if i + 1 < level.len() { &level[i + 1] } else { l };
            next.push(merkle_node(l, r));
            i += 2;
        }
        level = next;
    }
    level[0]
}

#[derive(Debug, Clone)]
pub struct MerkleProof {
    pub leaf_index: usize,
    pub leaf_hash: [u8; 32],
    /// `(sibling_hash, sibling_is_right)` bottom-up from leaf to root.
    pub steps: Vec<([u8; 32], bool)>,
}

impl MerkleProof {
    pub fn build(leaf_hashes: &[[u8; 32]], leaf_index: usize) -> Option<Self> {
        if leaf_index >= leaf_hashes.len() {
            return None;
        }
        let mut level: Vec<[u8; 32]> = leaf_hashes.iter().map(merkle_leaf).collect();
        let mut idx = leaf_index;
        let mut steps = Vec::new();
        while level.len() > 1 {
            let is_right_child = (idx % 2) == 1;
            let sib_idx = if is_right_child {
                idx - 1
            } else if idx + 1 < level.len() {
                idx + 1
            } else {
                idx
            };
            steps.push((level[sib_idx], !is_right_child));
            let mut next = Vec::with_capacity(level.len().div_ceil(2));
            let mut i = 0;
            while i < level.len() {
                let l = &level[i];
                let r = if i + 1 < level.len() { &level[i + 1] } else { l };
                next.push(merkle_node(l, r));
                i += 2;
            }
            level = next;
            idx /= 2;
        }
        Some(Self { leaf_index, leaf_hash: leaf_hashes[leaf_index], steps })
    }

    pub fn verify(&self, expected_root: &[u8; 32]) -> bool {
        let mut cur = merkle_leaf(&self.leaf_hash);
        for &(sib, sib_is_right) in &self.steps {
            cur = if sib_is_right {
                merkle_node(&cur, &sib)
            } else {
                merkle_node(&sib, &cur)
            };
        }
        &cur == expected_root
    }
}

// ============================================================================
// Block & Model Blockchain Structures
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum BlockKind {
    Genesis = 0,
    ModelInline = 1,
    ModelShard = 2,
    ModelManifest = 3,
    InferenceReceipt = 4,
    RagVault = 5,
    ExecReceipt = 6,
}

impl BlockKind {
    pub fn from_u32(v: u32) -> io::Result<Self> {
        match v {
            0 => Ok(Self::Genesis),
            1 => Ok(Self::ModelInline),
            2 => Ok(Self::ModelShard),
            3 => Ok(Self::ModelManifest),
            4 => Ok(Self::InferenceReceipt),
            5 => Ok(Self::RagVault),
            6 => Ok(Self::ExecReceipt),
            other => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unknown block kind {other}"),
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Genesis => "GENESIS",
            Self::ModelInline => "MODEL_INLINE",
            Self::ModelShard => "MODEL_SHARD",
            Self::ModelManifest => "MODEL_MANIFEST",
            Self::InferenceReceipt => "INFER_RECEIPT",
            Self::RagVault => "RAG_VAULT",
            Self::ExecReceipt => "EXEC_RECEIPT",
        }
    }
}

/// Portable chunk stored inside a `.tchain` `RAG_VAULT` knowledge block.
#[derive(Debug, Clone)]
pub struct VaultChunk {
    pub source: String,
    pub start_line: usize,
    pub end_line: usize,
    pub text: String,
    pub embedding: Vec<f32>,
}

/// Summary metadata of a `RAG_VAULT` block inside a `.tchain`.
#[derive(Debug, Clone)]
pub struct RagVaultInfo {
    pub block_height: u64,
    pub vault_id: String,
    pub model_id: String,
    pub embed_dim: usize,
    pub chunk_count: usize,
    pub vault_sha256: String,
    pub signer_pubkey: Option<String>,
    pub signature: Option<String>,
}

fn rag_vault_signing_message(
    vault_id: &str,
    model_id: &str,
    embed_dim: usize,
    chunk_count: usize,
    vault_sha256: &str,
) -> String {
    format!("TCHN-RAG-VAULT-v1|{vault_id}|{model_id}|{embed_dim}|{chunk_count}|{vault_sha256}")
}

fn encode_vault_chunks(chunks: &[VaultChunk]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
    for c in chunks {
        let sb = c.source.as_bytes();
        out.extend_from_slice(&(sb.len() as u32).to_le_bytes());
        out.extend_from_slice(sb);
        out.extend_from_slice(&(c.start_line as u32).to_le_bytes());
        out.extend_from_slice(&(c.end_line as u32).to_le_bytes());
        let tb = c.text.as_bytes();
        out.extend_from_slice(&(tb.len() as u32).to_le_bytes());
        out.extend_from_slice(tb);
        out.extend_from_slice(&(c.embedding.len() as u32).to_le_bytes());
        for &v in &c.embedding {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

fn decode_vault_chunks(raw: &[u8]) -> io::Result<Vec<VaultChunk>> {
    let mut pos = 0usize;
    let read_u32 = |p: &mut usize| -> io::Result<u32> {
        if *p + 4 > raw.len() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated RAG vault"));
        }
        let v = u32::from_le_bytes([raw[*p], raw[*p + 1], raw[*p + 2], raw[*p + 3]]);
        *p += 4;
        Ok(v)
    };
    let count = read_u32(&mut pos)? as usize;
    let mut out = Vec::with_capacity(count.min(4096));
    for _ in 0..count {
        let slen = read_u32(&mut pos)? as usize;
        if pos + slen > raw.len() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated vault source"));
        }
        let source = String::from_utf8_lossy(&raw[pos..pos + slen]).into_owned();
        pos += slen;
        let start_line = read_u32(&mut pos)? as usize;
        let end_line = read_u32(&mut pos)? as usize;
        let tlen = read_u32(&mut pos)? as usize;
        if pos + tlen > raw.len() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated vault text"));
        }
        let text = String::from_utf8_lossy(&raw[pos..pos + tlen]).into_owned();
        pos += tlen;
        let vlen = read_u32(&mut pos)? as usize;
        if pos + vlen * 4 > raw.len() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated vault embedding"));
        }
        let mut embedding = Vec::with_capacity(vlen);
        for _ in 0..vlen {
            let f = f32::from_le_bytes([raw[pos], raw[pos + 1], raw[pos + 2], raw[pos + 3]]);
            pos += 4;
            embedding.push(f);
        }
        out.push(VaultChunk { source, start_line, end_line, text, embedding });
    }
    Ok(out)
}

#[derive(Debug, Clone)]
pub struct ChainBlock {
    pub height: u64,
    pub timestamp_unix: u64,
    pub prev_hash: [u8; 32],
    pub payload_hash: [u8; 32],
    pub kind: BlockKind,
    pub difficulty: u32,
    pub nonce: u64,
    pub block_hash: [u8; 32],
    pub payload: Vec<u8>,
}

impl ChainBlock {
    pub fn header_bytes(&self) -> [u8; 100] {
        let mut out = [0u8; 100];
        out[0..8].copy_from_slice(&self.height.to_le_bytes());
        out[8..16].copy_from_slice(&self.timestamp_unix.to_le_bytes());
        out[16..48].copy_from_slice(&self.prev_hash);
        out[48..80].copy_from_slice(&self.payload_hash);
        out[80..84].copy_from_slice(&(self.kind as u32).to_le_bytes());
        out[84..88].copy_from_slice(&self.difficulty.to_le_bytes());
        out[88..96].copy_from_slice(&self.nonce.to_le_bytes());
        out[96..100].copy_from_slice(&(self.payload.len() as u32).to_le_bytes());
        out
    }

    pub fn compute_hash(&self) -> [u8; 32] {
        sha256(&self.header_bytes())
    }

    pub fn mine(
        height: u64,
        timestamp_unix: u64,
        prev_hash: [u8; 32],
        kind: BlockKind,
        difficulty: u32,
        payload: Vec<u8>,
    ) -> Self {
        let payload_hash = sha256(&payload);
        let eff_diff = difficulty.min(24);
        let mut blk = Self {
            height,
            timestamp_unix,
            prev_hash,
            payload_hash,
            kind,
            difficulty: eff_diff,
            nonce: 0,
            block_hash: [0u8; 32],
            payload,
        };
        loop {
            let h = blk.compute_hash();
            if leading_zero_bits(&h) >= eff_diff {
                blk.block_hash = h;
                return blk;
            }
            blk.nonce = blk.nonce.wrapping_add(1);
        }
    }

    pub fn to_wire_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(4 + 100 + 32 + self.payload.len());
        let _ = self.write_to(&mut out);
        out
    }

    pub fn from_wire_bytes(bytes: &[u8]) -> io::Result<Self> {
        let mut cur = io::Cursor::new(bytes);
        Self::read_from(&mut cur)?.ok_or_else(|| {
            io::Error::new(io::ErrorKind::UnexpectedEof, "empty block wire payload")
        })
    }

    fn write_to<W: Write>(&self, w: &mut W) -> io::Result<()> {
        w.write_all(BLOCK_MAGIC)?;
        w.write_all(&self.header_bytes())?;
        w.write_all(&self.block_hash)?;
        w.write_all(&self.payload)?;
        Ok(())
    }

    fn read_from<R: Read>(r: &mut R) -> io::Result<Option<Self>> {
        let mut magic = [0u8; 4];
        match r.read_exact(&mut magic) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
            Err(e) => return Err(e),
        }
        if &magic != BLOCK_MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "corrupt block magic (expected TBLK)"));
        }
        let mut hdr = [0u8; 100];
        r.read_exact(&mut hdr)?;
        let height = u64::from_le_bytes(hdr[0..8].try_into().unwrap());
        let timestamp_unix = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
        let mut prev_hash = [0u8; 32];
        prev_hash.copy_from_slice(&hdr[16..48]);
        let mut payload_hash = [0u8; 32];
        payload_hash.copy_from_slice(&hdr[48..80]);
        let kind = BlockKind::from_u32(u32::from_le_bytes(hdr[80..84].try_into().unwrap()))?;
        let difficulty = u32::from_le_bytes(hdr[84..88].try_into().unwrap());
        let nonce = u64::from_le_bytes(hdr[88..96].try_into().unwrap());
        let payload_len = u32::from_le_bytes(hdr[96..100].try_into().unwrap()) as usize;

        let mut block_hash = [0u8; 32];
        r.read_exact(&mut block_hash)?;
        let mut payload = vec![0u8; payload_len];
        r.read_exact(&mut payload)?;

        Ok(Some(Self {
            height,
            timestamp_unix,
            prev_hash,
            payload_hash,
            kind,
            difficulty,
            nonce,
            block_hash,
            payload,
        }))
    }
}

#[derive(Debug, Clone)]
pub struct EmbeddedModelInfo {
    pub model_id: String,
    pub arch: String,
    pub display_name: String,
    pub format: String,
    pub storage_mode: String, // "inline" or "sharded"
    pub total_bytes: usize,
    pub chunk_size: usize,
    pub shard_count: usize,
    pub manifest_height: u64,
    pub shard_heights: Vec<u64>,
    pub shard_hashes: Vec<String>,
    pub merkle_root: String,
    pub file_sha256: String,
    pub publisher_pubkey: Option<String>,
    pub signature: Option<String>,
}

#[derive(Debug, Clone)]
pub struct InferenceReceiptInfo {
    pub block_height: u64,
    pub block_hash: String,
    pub model_id: String,
    pub model_merkle_root: String,
    pub prompt_sha256: String,
    pub output_sha256: String,
    pub seed: u64,
    pub temp: f32,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub output_preview: String,
    pub signer_pubkey: Option<String>,
    pub signature: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ExecReceiptInfo {
    pub block_height: u64,
    pub block_hash: String,
    pub tool: String,
    pub command_preview: String,
    pub receipt_sha256: String,
    pub pre_fs_root: String,
    pub post_fs_root: String,
    pub exit_code: i32,
    pub instructions_used: u64,
    pub signer_pubkey: Option<String>,
    pub signature: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ChainVerifyReport {
    pub valid: bool,
    pub block_count: usize,
    pub model_count: usize,
    pub receipt_count: usize,
    pub exec_receipt_count: usize,
    pub signed_models: usize,
    pub signed_receipts: usize,
    pub signed_exec_receipts: usize,
    pub tip_hash: String,
    pub total_model_bytes: usize,
    pub errors: Vec<String>,
}

pub fn model_signing_message(model_id: &str, merkle_root: &str, file_sha256: &str) -> String {
    format!("bitnet-tryte-model-v1:{model_id}:{merkle_root}:{file_sha256}")
}

pub fn receipt_signing_message(
    model_id: &str,
    model_merkle_root: &str,
    prompt_sha256: &str,
    output_sha256: &str,
) -> String {
    format!("bitnet-tryte-receipt-v1:{model_id}:{model_merkle_root}:{prompt_sha256}:{output_sha256}")
}

pub fn is_valid_exec_tool_name(tool: &str) -> bool {
    !tool.is_empty()
        && tool.len() <= 64
        && tool
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

pub fn exec_receipt_signing_message(
    tool: &str,
    receipt_sha256: &str,
    pre_fs_root: &str,
    post_fs_root: &str,
    exit_code: i32,
    instructions_used: u64,
) -> String {
    format!(
        "bitnet-tryte-exec-receipt-v1:{tool}:{receipt_sha256}:{pre_fs_root}:{post_fs_root}:{exit_code}:{instructions_used}"
    )
}

fn now_unix() -> u64 {
    #[cfg(target_arch = "wasm32")]
    {
        1_796_980_000
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0)
    }
}

fn encode_inline_payload(meta_json: &str, raw_model: &[u8]) -> Vec<u8> {
    let mb = meta_json.as_bytes();
    let mut out = Vec::with_capacity(4 + mb.len() + raw_model.len());
    out.extend_from_slice(&(mb.len() as u32).to_le_bytes());
    out.extend_from_slice(mb);
    out.extend_from_slice(raw_model);
    out
}

fn decode_inline_payload(payload: &[u8]) -> io::Result<(&str, &[u8])> {
    if payload.len() < 4 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "truncated ModelInline payload"));
    }
    let meta_len = u32::from_le_bytes(payload[0..4].try_into().unwrap()) as usize;
    if 4 + meta_len > payload.len() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "ModelInline meta_len out of bounds"));
    }
    let meta = std::str::from_utf8(&payload[4..4 + meta_len])
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    Ok((meta, &payload[4 + meta_len..]))
}

fn encode_shard_payload(model_id: &str, shard_idx: u32, total_shards: u32, chunk: &[u8]) -> Vec<u8> {
    let idb = model_id.as_bytes();
    let mut out = Vec::with_capacity(12 + idb.len() + chunk.len());
    out.extend_from_slice(&(idb.len() as u32).to_le_bytes());
    out.extend_from_slice(idb);
    out.extend_from_slice(&shard_idx.to_le_bytes());
    out.extend_from_slice(&total_shards.to_le_bytes());
    out.extend_from_slice(chunk);
    out
}

fn decode_shard_payload(payload: &[u8]) -> io::Result<(&str, u32, u32, &[u8])> {
    if payload.len() < 12 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "truncated ModelShard payload"));
    }
    let id_len = u32::from_le_bytes(payload[0..4].try_into().unwrap()) as usize;
    if 12 + id_len > payload.len() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "ModelShard id_len out of bounds"));
    }
    let id = std::str::from_utf8(&payload[4..4 + id_len])
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let off = 4 + id_len;
    let shard_idx = u32::from_le_bytes(payload[off..off + 4].try_into().unwrap());
    let total_shards = u32::from_le_bytes(payload[off + 4..off + 8].try_into().unwrap());
    Ok((id, shard_idx, total_shards, &payload[off + 8..]))
}

fn detect_model_meta(raw: &[u8], fallback_id: &str) -> (String, String, String) {
    if raw.len() >= 4 && &raw[0..4] == b"GGUF" {
        if let Ok(g) = GgufFile::parse_header_only(raw) {
            let arch = g
                .metadata
                .get("general.architecture")
                .and_then(|v| v.as_str())
                .unwrap_or("gguf")
                .to_string();
            let name = g
                .metadata
                .get("general.name")
                .and_then(|v| v.as_str())
                .unwrap_or(fallback_id)
                .to_string();
            return (arch, name, "GGUF".to_string());
        }
    }
    if raw.len() >= 4 && &raw[0..4] == b"TRYT" {
        return ("tryte-1.58b".to_string(), fallback_id.to_string(), "TRYT".to_string());
    }
    ("binary".to_string(), fallback_id.to_string(), "RAW".to_string())
}

fn parse_manifest_json(json_str: &str, manifest_height: u64, storage_mode: &str) -> io::Result<EmbeddedModelInfo> {
    let val = parse_json(json_str).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let get_s = |k: &str| val.get(k).and_then(|v| v.as_str()).unwrap_or("").to_string();
    let get_u = |k: &str| val.get(k).and_then(|v| v.as_f64()).unwrap_or(0.0) as usize;
    let shard_heights: Vec<u64> = val
        .get("shard_heights")
        .and_then(|v| match v {
            JsonValue::Array(arr) => Some(arr.iter().filter_map(|x| x.as_f64().map(|n| n as u64)).collect()),
            _ => None,
        })
        .unwrap_or_default();
    let shard_hashes: Vec<String> = val
        .get("shard_hashes")
        .and_then(|v| match v {
            JsonValue::Array(arr) => Some(arr.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()),
            _ => None,
        })
        .unwrap_or_default();
    Ok(EmbeddedModelInfo {
        model_id: get_s("model_id"),
        arch: get_s("arch"),
        display_name: get_s("name"),
        format: get_s("format"),
        storage_mode: storage_mode.to_string(),
        total_bytes: get_u("total_bytes"),
        chunk_size: get_u("chunk_size"),
        shard_count: get_u("total_shards").max(1),
        manifest_height,
        shard_heights,
        shard_hashes,
        merkle_root: get_s("merkle_root"),
        file_sha256: get_s("file_sha256"),
        publisher_pubkey: val.get("publisher_pubkey").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).map(|s| s.to_string()),
        signature: val.get("signature").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).map(|s| s.to_string()),
    })
}

#[derive(Debug, Clone)]
pub struct ModelChain {
    pub default_difficulty: u32,
    pub blocks: Vec<ChainBlock>,
}

impl ModelChain {
    /// Create a fresh `.tchain` blockchain with a mined Genesis block (`height = 0`).
    pub fn new(difficulty: u32, note: &str) -> Self {
        let diff = difficulty.min(24);
        let payload = format!(
            "{{\"chain\":\"bitnet-tryte-tchain\",\"format_version\":{},\"note\":{}}}",
            CHAIN_FORMAT_VERSION,
            json_escape(note)
        )
        .into_bytes();
        let genesis = ChainBlock::mine(0, now_unix(), [0u8; 32], BlockKind::Genesis, diff, payload);
        Self { default_difficulty: diff, blocks: vec![genesis] }
    }

    pub fn tip_hash(&self) -> [u8; 32] {
        self.blocks.last().map(|b| b.block_hash).unwrap_or([0u8; 32])
    }

    pub fn next_height(&self) -> u64 {
        self.blocks.len() as u64
    }

    /// Embed a model (`GGUF`, `TRYT`, or LoRA bytes) using Hybrid Storage:
    /// - `<= chunk_size`: single `ModelInline` block
    /// - `> chunk_size`: Merkle-linked `ModelShard` blocks + sealing `ModelManifest` block
    pub fn embed_model_bytes(
        &mut self,
        model_id: &str,
        raw_bytes: &[u8],
        chunk_size: usize,
    ) -> io::Result<EmbeddedModelInfo> {
        self.embed_model_bytes_with_progress(model_id, raw_bytes, chunk_size, |_, _| {})
    }

    /// Same as `embed_model_bytes`, invoking `on_shard(done, total)` after each mined shard.
    pub fn embed_model_bytes_with_progress<F: FnMut(usize, usize)>(
        &mut self,
        model_id: &str,
        raw_bytes: &[u8],
        chunk_size: usize,
        on_shard: F,
    ) -> io::Result<EmbeddedModelInfo> {
        self.embed_model_bytes_signed(model_id, raw_bytes, chunk_size, None, on_shard)
    }

    /// Embed a model with optional **RFC 8032 Ed25519 publisher signature** + progress callback.
    pub fn embed_model_bytes_signed<F: FnMut(usize, usize)>(
        &mut self,
        model_id: &str,
        raw_bytes: &[u8],
        chunk_size: usize,
        signer: Option<&Ed25519Keypair>,
        mut on_shard: F,
    ) -> io::Result<EmbeddedModelInfo> {
        if model_id.trim().is_empty() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "model_id cannot be empty"));
        }
        let eff_chunk = chunk_size.max(4096);
        let (arch, display_name, format) = detect_model_meta(raw_bytes, model_id);
        let file_hash = sha256(raw_bytes);
        let file_sha_hex = hex_encode(&file_hash);

        if raw_bytes.len() <= eff_chunk {
            let root_hex = hex_encode(&merkle_root(&[file_hash]));
            let (pub_opt, sig_opt, sig_fields) = if let Some(kp) = signer {
                let msg = model_signing_message(model_id, &root_hex, &file_sha_hex);
                let sig_hex = hex_encode(&kp.sign(msg.as_bytes()));
                let pk_hex = kp.public_hex();
                let fields = format!(
                    ",\"publisher_pubkey\":{},\"signature\":{}",
                    json_escape(&pk_hex),
                    json_escape(&sig_hex)
                );
                (Some(pk_hex), Some(sig_hex), fields)
            } else {
                (None, None, String::new())
            };
            let meta_json = format!(
                "{{\"model_id\":{},\"arch\":{},\"name\":{},\"format\":{},\"storage\":\"inline\",\"total_bytes\":{},\"chunk_size\":{},\"total_shards\":1,\"merkle_root\":{},\"file_sha256\":{}{sig_fields}}}",
                json_escape(model_id),
                json_escape(&arch),
                json_escape(&display_name),
                json_escape(&format),
                raw_bytes.len(),
                eff_chunk,
                json_escape(&root_hex),
                json_escape(&file_sha_hex),
            );
            let payload = encode_inline_payload(&meta_json, raw_bytes);
            let h = self.next_height();
            let blk = ChainBlock::mine(h, now_unix(), self.tip_hash(), BlockKind::ModelInline, self.default_difficulty, payload);
            self.blocks.push(blk);
            on_shard(1, 1);
            Ok(EmbeddedModelInfo {
                model_id: model_id.to_string(),
                arch,
                display_name,
                format,
                storage_mode: "inline".to_string(),
                total_bytes: raw_bytes.len(),
                chunk_size: eff_chunk,
                shard_count: 1,
                manifest_height: h,
                shard_heights: vec![h],
                shard_hashes: vec![file_sha_hex.clone()],
                merkle_root: root_hex,
                file_sha256: file_sha_hex,
                publisher_pubkey: pub_opt,
                signature: sig_opt,
            })
        } else {
            let total_shards = raw_bytes.len().div_ceil(eff_chunk);
            let mut shard_heights = Vec::with_capacity(total_shards);
            let mut shard_raw_hashes = Vec::with_capacity(total_shards);
            let mut shard_hexes = Vec::with_capacity(total_shards);
            for (idx, chunk) in raw_bytes.chunks(eff_chunk).enumerate() {
                let ch = sha256(chunk);
                shard_raw_hashes.push(ch);
                shard_hexes.push(hex_encode(&ch));
                let payload = encode_shard_payload(model_id, idx as u32, total_shards as u32, chunk);
                let h = self.next_height();
                let blk = ChainBlock::mine(h, now_unix(), self.tip_hash(), BlockKind::ModelShard, self.default_difficulty, payload);
                shard_heights.push(h);
                self.blocks.push(blk);
                on_shard(idx + 1, total_shards);
            }
            let root = merkle_root(&shard_raw_hashes);
            let root_hex = hex_encode(&root);
            let (pub_opt, sig_opt, sig_fields) = if let Some(kp) = signer {
                let msg = model_signing_message(model_id, &root_hex, &file_sha_hex);
                let sig_hex = hex_encode(&kp.sign(msg.as_bytes()));
                let pk_hex = kp.public_hex();
                let fields = format!(
                    ",\"publisher_pubkey\":{},\"signature\":{}",
                    json_escape(&pk_hex),
                    json_escape(&sig_hex)
                );
                (Some(pk_hex), Some(sig_hex), fields)
            } else {
                (None, None, String::new())
            };
            let heights_json: String = shard_heights.iter().map(|h| h.to_string()).collect::<Vec<_>>().join(",");
            let hashes_json: String = shard_hexes.iter().map(|h| json_escape(h)).collect::<Vec<_>>().join(",");
            let manifest_json = format!(
                "{{\"model_id\":{},\"arch\":{},\"name\":{},\"format\":{},\"storage\":\"sharded\",\"total_bytes\":{},\"chunk_size\":{},\"total_shards\":{},\"merkle_root\":{},\"file_sha256\":{},\"shard_heights\":[{heights_json}],\"shard_hashes\":[{hashes_json}]{sig_fields}}}",
                json_escape(model_id),
                json_escape(&arch),
                json_escape(&display_name),
                json_escape(&format),
                raw_bytes.len(),
                eff_chunk,
                total_shards,
                json_escape(&root_hex),
                json_escape(&file_sha_hex),
            );
            let mh = self.next_height();
            let mblk = ChainBlock::mine(
                mh,
                now_unix(),
                self.tip_hash(),
                BlockKind::ModelManifest,
                self.default_difficulty,
                manifest_json.into_bytes(),
            );
            self.blocks.push(mblk);
            Ok(EmbeddedModelInfo {
                model_id: model_id.to_string(),
                arch,
                display_name,
                format,
                storage_mode: "sharded".to_string(),
                total_bytes: raw_bytes.len(),
                chunk_size: eff_chunk,
                shard_count: total_shards,
                manifest_height: mh,
                shard_heights,
                shard_hashes: shard_hexes,
                merkle_root: root_hex,
                file_sha256: file_sha_hex,
                publisher_pubkey: pub_opt,
                signature: sig_opt,
            })
        }
    }

    /// Record an immutable verifiable inference receipt on the chain tip.
    #[allow(clippy::too_many_arguments)]
    pub fn record_inference_receipt(
        &mut self,
        model_id: &str,
        model_merkle_root: &str,
        prompt: &str,
        output: &str,
        seed: u64,
        temp: f32,
        prompt_tokens: usize,
        generated_tokens: usize,
    ) -> InferenceReceiptInfo {
        self.record_inference_receipt_signed(
            model_id,
            model_merkle_root,
            prompt,
            output,
            seed,
            temp,
            prompt_tokens,
            generated_tokens,
            None,
        )
    }

    /// Record an immutable inference receipt with optional **RFC 8032 Ed25519 node attestation signature**.
    #[allow(clippy::too_many_arguments)]
    pub fn record_inference_receipt_signed(
        &mut self,
        model_id: &str,
        model_merkle_root: &str,
        prompt: &str,
        output: &str,
        seed: u64,
        temp: f32,
        prompt_tokens: usize,
        generated_tokens: usize,
        signer: Option<&Ed25519Keypair>,
    ) -> InferenceReceiptInfo {
        let prompt_sha256 = hex_encode(&sha256(prompt.as_bytes()));
        let output_sha256 = hex_encode(&sha256(output.as_bytes()));
        let preview: String = output.chars().take(160).collect();
        let (pub_opt, sig_opt, sig_fields) = if let Some(kp) = signer {
            let msg = receipt_signing_message(model_id, model_merkle_root, &prompt_sha256, &output_sha256);
            let sig_hex = hex_encode(&kp.sign(msg.as_bytes()));
            let pk_hex = kp.public_hex();
            let fields = format!(
                ",\"signer_pubkey\":{},\"signature\":{}",
                json_escape(&pk_hex),
                json_escape(&sig_hex)
            );
            (Some(pk_hex), Some(sig_hex), fields)
        } else {
            (None, None, String::new())
        };
        let json = format!(
            "{{\"model_id\":{},\"model_merkle_root\":{},\"prompt_sha256\":{},\"output_sha256\":{},\"seed\":{seed},\"temp\":{temp:.4},\"prompt_tokens\":{prompt_tokens},\"generated_tokens\":{generated_tokens},\"output_preview\":{}{sig_fields}}}",
            json_escape(model_id),
            json_escape(model_merkle_root),
            json_escape(&prompt_sha256),
            json_escape(&output_sha256),
            json_escape(&preview),
        );
        let h = self.next_height();
        let blk = ChainBlock::mine(
            h,
            now_unix(),
            self.tip_hash(),
            BlockKind::InferenceReceipt,
            self.default_difficulty,
            json.into_bytes(),
        );
        let block_hash = hex_encode(&blk.block_hash);
        self.blocks.push(blk);
        InferenceReceiptInfo {
            block_height: h,
            block_hash,
            model_id: model_id.to_string(),
            model_merkle_root: model_merkle_root.to_string(),
            prompt_sha256,
            output_sha256,
            seed,
            temp,
            prompt_tokens,
            generated_tokens,
            output_preview: preview,
            signer_pubkey: pub_opt,
            signature: sig_opt,
        }
    }

    /// Record an immutable trytebox Linux sandbox execution receipt (`BlockKind::ExecReceipt = 6`)
    /// with optional **RFC 8032 Ed25519 node attestation signature**.
    #[allow(clippy::too_many_arguments)]
    pub fn record_exec_receipt_signed(
        &mut self,
        tool: &str,
        command_preview: &str,
        receipt_sha256: &str,
        pre_fs_root: &str,
        post_fs_root: &str,
        exit_code: i32,
        instructions_used: u64,
        signer: Option<&Ed25519Keypair>,
    ) -> ExecReceiptInfo {
        let preview: String = command_preview.chars().take(160).collect();
        let (pub_opt, sig_opt, sig_fields) = if let Some(kp) = signer {
            let msg = exec_receipt_signing_message(
                tool,
                receipt_sha256,
                pre_fs_root,
                post_fs_root,
                exit_code,
                instructions_used,
            );
            let sig_hex = hex_encode(&kp.sign(msg.as_bytes()));
            let pk_hex = kp.public_hex();
            let fields = format!(
                ",\"signer_pubkey\":{},\"signature\":{}",
                json_escape(&pk_hex),
                json_escape(&sig_hex)
            );
            (Some(pk_hex), Some(sig_hex), fields)
        } else {
            (None, None, String::new())
        };
        let json = format!(
            "{{\"tool\":{},\"command_preview\":{},\"receipt_sha256\":{},\"pre_fs_root\":{},\"post_fs_root\":{},\"exit_code\":{exit_code},\"instructions_used\":{instructions_used}{sig_fields}}}",
            json_escape(tool),
            json_escape(&preview),
            json_escape(receipt_sha256),
            json_escape(pre_fs_root),
            json_escape(post_fs_root),
        );
        let h = self.next_height();
        let blk = ChainBlock::mine(
            h,
            now_unix(),
            self.tip_hash(),
            BlockKind::ExecReceipt,
            self.default_difficulty,
            json.into_bytes(),
        );
        let block_hash = hex_encode(&blk.block_hash);
        self.blocks.push(blk);
        ExecReceiptInfo {
            block_height: h,
            block_hash,
            tool: tool.to_string(),
            command_preview: preview,
            receipt_sha256: receipt_sha256.to_string(),
            pre_fs_root: pre_fs_root.to_string(),
            post_fs_root: post_fs_root.to_string(),
            exit_code,
            instructions_used,
            signer_pubkey: pub_opt,
            signature: sig_opt,
        }
    }

    /// Embed a verifiable RAG vector knowledge vault (`RAG_VAULT` block) into the `.tchain`,
    /// optionally signed with an RFC 8032 Ed25519 keypair!
    pub fn embed_rag_vault_signed(
        &mut self,
        vault_id: &str,
        model_id: &str,
        embed_dim: usize,
        chunks: &[VaultChunk],
        signer: Option<&Ed25519Keypair>,
    ) -> RagVaultInfo {
        let bin = encode_vault_chunks(chunks);
        let vault_sha256 = hex_encode(&sha256(&bin));
        let (pub_opt, sig_opt) = if let Some(kp) = signer {
            let msg = rag_vault_signing_message(vault_id, model_id, embed_dim, chunks.len(), &vault_sha256);
            let sig = kp.sign(msg.as_bytes());
            (Some(hex_encode(&kp.public_key)), Some(hex_encode(&sig)))
        } else {
            (None, None)
        };
        let mut sig_fields = String::new();
        if let (Some(pk), Some(sg)) = (&pub_opt, &sig_opt) {
            sig_fields = format!(",\"signer_pubkey\":{},\"signature\":{}", json_escape(pk), json_escape(sg));
        }
        let hdr = format!(
            "{{\"vault_id\":{},\"model_id\":{},\"embed_dim\":{},\"chunk_count\":{},\"vault_sha256\":{}{}}}",
            json_escape(vault_id),
            json_escape(model_id),
            embed_dim,
            chunks.len(),
            json_escape(&vault_sha256),
            sig_fields,
        );
        let hdr_bytes = hdr.as_bytes();
        let mut payload = Vec::with_capacity(4 + hdr_bytes.len() + bin.len());
        payload.extend_from_slice(&(hdr_bytes.len() as u32).to_le_bytes());
        payload.extend_from_slice(hdr_bytes);
        payload.extend_from_slice(&bin);

        let h = self.blocks.len() as u64;
        let blk = ChainBlock::mine(
            h,
            now_unix(),
            self.tip_hash(),
            BlockKind::RagVault,
            self.default_difficulty,
            payload,
        );
        self.blocks.push(blk);
        RagVaultInfo {
            block_height: h,
            vault_id: vault_id.to_string(),
            model_id: model_id.to_string(),
            embed_dim,
            chunk_count: chunks.len(),
            vault_sha256,
            signer_pubkey: pub_opt,
            signature: sig_opt,
        }
    }

    /// List all `RAG_VAULT` knowledge vaults stored in this `.tchain`.
    pub fn list_rag_vaults(&self) -> Vec<RagVaultInfo> {
        let mut out = Vec::new();
        for blk in &self.blocks {
            if blk.kind != BlockKind::RagVault {
                continue;
            }
            if let Ok((hdr_str, _)) = decode_inline_payload(&blk.payload) {
                if let Ok(hdr) = parse_json(hdr_str) {
                    out.push(RagVaultInfo {
                        block_height: blk.height,
                        vault_id: hdr.get("vault_id").and_then(|v| v.as_str()).unwrap_or("vault").to_string(),
                        model_id: hdr.get("model_id").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                        embed_dim: hdr.get("embed_dim").and_then(|v| v.as_f64()).unwrap_or(0.0) as usize,
                        chunk_count: hdr.get("chunk_count").and_then(|v| v.as_f64()).unwrap_or(0.0) as usize,
                        vault_sha256: hdr.get("vault_sha256").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                        signer_pubkey: hdr.get("signer_pubkey").and_then(|v| v.as_str()).map(|s| s.to_string()),
                        signature: hdr.get("signature").and_then(|v| v.as_str()).map(|s| s.to_string()),
                    });
                }
            }
        }
        out
    }

    /// Verify and extract a `RAG_VAULT` block (`vault_id = None` loads the latest vault on chain).
    pub fn extract_rag_vault(&self, vault_id: Option<&str>) -> io::Result<(RagVaultInfo, Vec<VaultChunk>)> {
        let rep = self.verify();
        if !rep.valid {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("chain verification failed: {}", rep.errors.join("; ")),
            ));
        }
        let vaults = self.list_rag_vaults();
        let chosen = match vault_id {
            Some(id) => vaults.into_iter().rev().find(|v| v.vault_id == id),
            None => vaults.into_iter().last(),
        }
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "no matching RAG_VAULT block found in .tchain"))?;
        let blk = self.blocks.get(chosen.block_height as usize).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "vault block height out of range")
        })?;
        let (_, bin) = decode_inline_payload(&blk.payload)?;
        let chunks = decode_vault_chunks(bin)?;
        Ok((chosen, chunks))
    }

    /// Cryptographically validate a single incoming block from a peer and append it to the chain tip.
    pub fn append_verified_block(&mut self, blk: ChainBlock) -> io::Result<()> {
        let expected_h = self.blocks.len() as u64;
        if blk.height != expected_h {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unexpected block height {} (expected {expected_h})", blk.height),
            ));
        }
        let expected_prev = if expected_h == 0 {
            if blk.kind != BlockKind::Genesis {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "block 0 must be GENESIS"));
            }
            [0u8; 32]
        } else {
            self.blocks[self.blocks.len() - 1].block_hash
        };
        if blk.prev_hash != expected_prev {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "incoming block prev_hash mismatch"));
        }
        if sha256(&blk.payload) != blk.payload_hash {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "incoming block payload SHA-256 mismatch"));
        }
        let calc_hdr = blk.compute_hash();
        if calc_hdr != blk.block_hash {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "incoming block header hash mismatch"));
        }
        if leading_zero_bits(&calc_hdr) < blk.difficulty {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "incoming block failed PoW difficulty"));
        }
        self.blocks.push(blk);
        Ok(())
    }

    /// List all embedded models in the chain (latest manifest per `model_id`).
    pub fn list_models(&self) -> Vec<EmbeddedModelInfo> {
        let mut by_id: BTreeMap<String, EmbeddedModelInfo> = BTreeMap::new();
        for blk in &self.blocks {
            match blk.kind {
                BlockKind::ModelInline => {
                    if let Ok((meta_str, _)) = decode_inline_payload(&blk.payload) {
                        if let Ok(mut info) = parse_manifest_json(meta_str, blk.height, "inline") {
                            info.shard_heights = vec![blk.height];
                            by_id.insert(info.model_id.clone(), info);
                        }
                    }
                }
                BlockKind::ModelManifest => {
                    if let Ok(s) = std::str::from_utf8(&blk.payload) {
                        if let Ok(info) = parse_manifest_json(s, blk.height, "sharded") {
                            by_id.insert(info.model_id.clone(), info);
                        }
                    }
                }
                _ => {}
            }
        }
        by_id.into_values().collect()
    }

    /// List all verifiable inference receipts recorded on the chain.
    pub fn list_receipts(&self) -> Vec<InferenceReceiptInfo> {
        let mut out = Vec::new();
        for blk in &self.blocks {
            if blk.kind != BlockKind::InferenceReceipt {
                continue;
            }
            if let Ok(s) = std::str::from_utf8(&blk.payload) {
                if let Ok(val) = parse_json(s) {
                    let get_s = |k: &str| val.get(k).and_then(|v| v.as_str()).unwrap_or("").to_string();
                    let get_f = |k: &str| val.get(k).and_then(|v| v.as_f64()).unwrap_or(0.0);
                    out.push(InferenceReceiptInfo {
                        block_height: blk.height,
                        block_hash: hex_encode(&blk.block_hash),
                        model_id: get_s("model_id"),
                        model_merkle_root: get_s("model_merkle_root"),
                        prompt_sha256: get_s("prompt_sha256"),
                        output_sha256: get_s("output_sha256"),
                        seed: get_f("seed") as u64,
                        temp: get_f("temp") as f32,
                        prompt_tokens: get_f("prompt_tokens") as usize,
                        generated_tokens: get_f("generated_tokens") as usize,
                        output_preview: get_s("output_preview"),
                        signer_pubkey: val.get("signer_pubkey").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).map(|s| s.to_string()),
                        signature: val.get("signature").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).map(|s| s.to_string()),
                    });
                }
            }
        }
        out
    }

    /// List all verifiable trytebox Linux sandbox execution receipts (`BlockKind::ExecReceipt = 6`).
    pub fn list_exec_receipts(&self) -> Vec<ExecReceiptInfo> {
        let mut out = Vec::new();
        for blk in &self.blocks {
            if blk.kind != BlockKind::ExecReceipt {
                continue;
            }
            if let Ok(s) = std::str::from_utf8(&blk.payload) {
                if let Ok(val) = parse_json(s) {
                    let get_s = |k: &str| val.get(k).and_then(|v| v.as_str()).unwrap_or("").to_string();
                    let get_f = |k: &str| val.get(k).and_then(|v| v.as_f64()).unwrap_or(0.0);
                    out.push(ExecReceiptInfo {
                        block_height: blk.height,
                        block_hash: hex_encode(&blk.block_hash),
                        tool: get_s("tool"),
                        command_preview: get_s("command_preview"),
                        receipt_sha256: get_s("receipt_sha256"),
                        pre_fs_root: get_s("pre_fs_root"),
                        post_fs_root: get_s("post_fs_root"),
                        exit_code: get_f("exit_code") as i32,
                        instructions_used: get_f("instructions_used") as u64,
                        signer_pubkey: val.get("signer_pubkey").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).map(|s| s.to_string()),
                        signature: val.get("signature").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).map(|s| s.to_string()),
                    });
                }
            }
        }
        out
    }

    /// Full cryptographic audit: checks genesis, prev-hash links, SHA-256 block headers, PoW difficulty,
    /// payload digests, every inline/sharded model's Merkle root + full file SHA-256, and receipt anchors!
    pub fn verify(&self) -> ChainVerifyReport {
        let mut errors = Vec::new();
        if self.blocks.is_empty() {
            errors.push("empty chain (missing genesis block)".into());
        }
        for (i, blk) in self.blocks.iter().enumerate() {
            if blk.height != i as u64 {
                errors.push(format!("block {i}: height mismatch (found {})", blk.height));
            }
            if i == 0 {
                if blk.kind != BlockKind::Genesis {
                    errors.push("block 0 must be GENESIS".into());
                }
                if blk.prev_hash != [0u8; 32] {
                    errors.push("block 0 prev_hash must be all-zero".into());
                }
            } else if blk.prev_hash != self.blocks[i - 1].block_hash {
                errors.push(format!("block {i}: prev_hash link broken"));
            }
            let calc_payload = sha256(&blk.payload);
            if calc_payload != blk.payload_hash {
                errors.push(format!("block {i}: payload SHA-256 mismatch (tampered payload!)"));
            }
            let calc_hdr = blk.compute_hash();
            if calc_hdr != blk.block_hash {
                errors.push(format!("block {i}: header hash mismatch (tampered header!)"));
            }
            if leading_zero_bits(&calc_hdr) < blk.difficulty {
                errors.push(format!(
                    "block {i}: PoW failed ({} < {} zero bits)",
                    leading_zero_bits(&calc_hdr),
                    blk.difficulty
                ));
            }
        }

        let models = self.list_models();
        let mut known_roots = std::collections::HashSet::new();
        let mut total_model_bytes = 0usize;
        let mut signed_models = 0usize;
        for m in &models {
            total_model_bytes += m.total_bytes;
            known_roots.insert(m.merkle_root.clone());
            match self.verify_and_assemble_model(m) {
                Ok(_) => {}
                Err(e) => errors.push(format!("model '{}': {e}", m.model_id)),
            }
            if m.publisher_pubkey.is_some() || m.signature.is_some() {
                match (&m.publisher_pubkey, &m.signature) {
                    (Some(pk_hex), Some(sig_hex)) => {
                        let msg = model_signing_message(&m.model_id, &m.merkle_root, &m.file_sha256);
                        match (hex_decode_32(pk_hex), hex_decode_64(sig_hex)) {
                            (Ok(pk), Ok(sig)) if verify_signature(&pk, msg.as_bytes(), &sig) => {
                                signed_models += 1;
                            }
                            _ => errors.push(format!("model '{}': Ed25519 publisher signature INVALID", m.model_id)),
                        }
                    }
                    _ => errors.push(format!("model '{}': incomplete Ed25519 signature fields", m.model_id)),
                }
            }
        }

        let receipts = self.list_receipts();
        let mut signed_receipts = 0usize;
        for rc in &receipts {
            let is_external = rc.model_merkle_root.starts_with("external:");
            if !is_external && !known_roots.contains(&rc.model_merkle_root) {
                errors.push(format!(
                    "receipt at block {}: unknown model_merkle_root {}",
                    rc.block_height, rc.model_merkle_root
                ));
            }
            if rc.signer_pubkey.is_some() || rc.signature.is_some() {
                match (&rc.signer_pubkey, &rc.signature) {
                    (Some(pk_hex), Some(sig_hex)) => {
                        let msg = receipt_signing_message(
                            &rc.model_id,
                            &rc.model_merkle_root,
                            &rc.prompt_sha256,
                            &rc.output_sha256,
                        );
                        match (hex_decode_32(pk_hex), hex_decode_64(sig_hex)) {
                            (Ok(pk), Ok(sig)) if verify_signature(&pk, msg.as_bytes(), &sig) => {
                                signed_receipts += 1;
                            }
                            _ => errors.push(format!("receipt at block {}: Ed25519 signature INVALID", rc.block_height)),
                        }
                    }
                    _ => errors.push(format!("receipt at block {}: incomplete Ed25519 signature fields", rc.block_height)),
                }
            }
        }

        // Verify any RAG_VAULT knowledge blocks (SHA-256 payload digest + optional Ed25519 signature)
        for blk in &self.blocks {
            if blk.kind != BlockKind::RagVault {
                continue;
            }
            match decode_inline_payload(&blk.payload)
                .and_then(|(s, b)| parse_json(s).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e)).map(|j| (j, b)))
            {
                Ok((hdr_json, bin_chunks)) => {
                    let actual_sha = hex_encode(&sha256(bin_chunks));
                    let expected_sha = hdr_json.get("vault_sha256").and_then(|v| v.as_str()).unwrap_or("");
                    let vault_id = hdr_json.get("vault_id").and_then(|v| v.as_str()).unwrap_or("vault");
                    let model_id = hdr_json.get("model_id").and_then(|v| v.as_str()).unwrap_or("");
                    let embed_dim = hdr_json.get("embed_dim").and_then(|v| v.as_f64()).unwrap_or(0.0) as usize;
                    let chunk_count = hdr_json.get("chunk_count").and_then(|v| v.as_f64()).unwrap_or(0.0) as usize;
                    if actual_sha != expected_sha {
                        errors.push(format!("rag vault '{vault_id}' at block {}: payload SHA-256 mismatch", blk.height));
                    }
                    if decode_vault_chunks(bin_chunks).map(|v| v.len()).unwrap_or(usize::MAX) != chunk_count {
                        errors.push(format!("rag vault '{vault_id}' at block {}: chunk count mismatch", blk.height));
                    }
                    let pk_opt = hdr_json.get("signer_pubkey").and_then(|v| v.as_str());
                    let sig_opt = hdr_json.get("signature").and_then(|v| v.as_str());
                    if pk_opt.is_some() || sig_opt.is_some() {
                        match (pk_opt, sig_opt) {
                            (Some(pk_hex), Some(sig_hex)) => {
                                let msg = rag_vault_signing_message(vault_id, model_id, embed_dim, chunk_count, expected_sha);
                                match (hex_decode_32(pk_hex), hex_decode_64(sig_hex)) {
                                    (Ok(pk), Ok(sig)) if verify_signature(&pk, msg.as_bytes(), &sig) => {}
                                    _ => errors.push(format!("rag vault '{vault_id}' at block {}: Ed25519 signature INVALID", blk.height)),
                                }
                            }
                            _ => errors.push(format!("rag vault '{vault_id}' at block {}: incomplete Ed25519 signature fields", blk.height)),
                        }
                    }
                }
                Err(e) => errors.push(format!("rag vault at block {}: corrupt payload ({e})", blk.height)),
            }
        }

        // Verify any trytebox EXEC_RECEIPT blocks (payload JSON integrity + Ed25519 signature)
        let mut exec_receipt_count = 0usize;
        let mut signed_exec_receipts = 0usize;
        for blk in &self.blocks {
            if blk.kind != BlockKind::ExecReceipt {
                continue;
            }
            exec_receipt_count += 1;
            let parsed = std::str::from_utf8(&blk.payload)
                .map_err(|e| format!("invalid UTF-8: {e}"))
                .and_then(|s| parse_json(s).map_err(|e| e.to_string()));
            match parsed {
                Ok(val) => {
                    let tool = val.get("tool").and_then(|v| v.as_str()).unwrap_or("");
                    let receipt_sha256 = val.get("receipt_sha256").and_then(|v| v.as_str()).unwrap_or("");
                    let pre_fs_root = val.get("pre_fs_root").and_then(|v| v.as_str()).unwrap_or("");
                    let post_fs_root = val.get("post_fs_root").and_then(|v| v.as_str()).unwrap_or("");
                    let exit_f = val.get("exit_code").and_then(|v| v.as_f64()).unwrap_or(f64::NAN);
                    let insns_f = val.get("instructions_used").and_then(|v| v.as_f64()).unwrap_or(f64::NAN);
                    let exit_code = exit_f as i32;
                    let instructions_used = insns_f as u64;
                    if !is_valid_exec_tool_name(tool) {
                        errors.push(format!("exec receipt at block {}: invalid tool name", blk.height));
                    }
                    if hex_decode_32(receipt_sha256).is_err()
                        || hex_decode_32(pre_fs_root).is_err()
                        || hex_decode_32(post_fs_root).is_err()
                    {
                        errors.push(format!("exec receipt at block {}: invalid 64-hex SHA-256 digest field", blk.height));
                    }
                    if !exit_f.is_finite()
                        || !insns_f.is_finite()
                        || insns_f < 0.0
                        || insns_f > 9_007_199_254_740_991.0
                    {
                        errors.push(format!("exec receipt at block {}: invalid numeric receipt field", blk.height));
                    }
                    let pk_opt = val.get("signer_pubkey").and_then(|v| v.as_str()).filter(|s| !s.is_empty());
                    let sig_opt = val.get("signature").and_then(|v| v.as_str()).filter(|s| !s.is_empty());
                    if pk_opt.is_some() || sig_opt.is_some() {
                        match (pk_opt, sig_opt) {
                            (Some(pk_hex), Some(sig_hex)) => {
                                let msg = exec_receipt_signing_message(
                                    tool,
                                    receipt_sha256,
                                    pre_fs_root,
                                    post_fs_root,
                                    exit_code,
                                    instructions_used,
                                );
                                match (hex_decode_32(pk_hex), hex_decode_64(sig_hex)) {
                                    (Ok(pk), Ok(sig)) if verify_signature(&pk, msg.as_bytes(), &sig) => {
                                        signed_exec_receipts += 1;
                                    }
                                    _ => errors.push(format!("exec receipt at block {}: Ed25519 signature INVALID", blk.height)),
                                }
                            }
                            _ => errors.push(format!("exec receipt at block {}: incomplete Ed25519 signature fields", blk.height)),
                        }
                    }
                }
                Err(e) => errors.push(format!("exec receipt at block {}: corrupt payload ({e})", blk.height)),
            }
        }

        ChainVerifyReport {
            valid: errors.is_empty(),
            block_count: self.blocks.len(),
            model_count: models.len(),
            receipt_count: receipts.len(),
            exec_receipt_count,
            signed_models,
            signed_receipts,
            signed_exec_receipts,
            tip_hash: hex_encode(&self.tip_hash()),
            total_model_bytes,
            errors,
        }
    }

    fn verify_and_assemble_model(&self, info: &EmbeddedModelInfo) -> io::Result<Vec<u8>> {
        let expected_root = hex_decode_32(&info.merkle_root)?;
        let expected_file = hex_decode_32(&info.file_sha256)?;
        if info.storage_mode == "inline" {
            let blk = self.blocks.get(info.manifest_height as usize).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "inline block height out of range")
            })?;
            if blk.kind != BlockKind::ModelInline {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "expected ModelInline block"));
            }
            let (_, raw) = decode_inline_payload(&blk.payload)?;
            if raw.len() != info.total_bytes {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "inline model byte length mismatch"));
            }
            let fh = sha256(raw);
            if fh != expected_file {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "inline model SHA-256 mismatch"));
            }
            if merkle_root(&[fh]) != expected_root {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "inline model Merkle root mismatch"));
            }
            return Ok(raw.to_vec());
        }

        if info.shard_heights.len() != info.shard_count || info.shard_hashes.len() != info.shard_count {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "manifest shard count mismatch"));
        }
        let mut assembled = Vec::with_capacity(info.total_bytes);
        let mut leaf_hashes = Vec::with_capacity(info.shard_count);
        for (expected_idx, &h) in info.shard_heights.iter().enumerate() {
            let blk = self.blocks.get(h as usize).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, format!("shard block {h} missing"))
            })?;
            if blk.kind != BlockKind::ModelShard {
                return Err(io::Error::new(io::ErrorKind::InvalidData, format!("block {h} is not ModelShard")));
            }
            let (mid, sidx, stotal, chunk) = decode_shard_payload(&blk.payload)?;
            if mid != info.model_id || sidx as usize != expected_idx || stotal as usize != info.shard_count {
                return Err(io::Error::new(io::ErrorKind::InvalidData, format!("shard {expected_idx} metadata mismatch")));
            }
            let ch = sha256(chunk);
            let exp_ch = hex_decode_32(&info.shard_hashes[expected_idx])?;
            if ch != exp_ch {
                return Err(io::Error::new(io::ErrorKind::InvalidData, format!("shard {expected_idx} hash mismatch")));
            }
            leaf_hashes.push(ch);
            assembled.extend_from_slice(chunk);
        }
        if merkle_root(&leaf_hashes) != expected_root {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "sharded model Merkle root mismatch"));
        }
        if assembled.len() != info.total_bytes || sha256(&assembled) != expected_file {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "reassembled model SHA-256 mismatch"));
        }
        Ok(assembled)
    }

    /// Cryptographically verify the chain & Merkle root and extract a model's raw `.gguf` bytes in memory.
    pub fn extract_model_bytes(&self, model_id: &str) -> io::Result<(EmbeddedModelInfo, Vec<u8>)> {
        let rep = self.verify();
        if !rep.valid {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("chain verification failed: {}", rep.errors.join("; ")),
            ));
        }
        let info = self
            .list_models()
            .into_iter()
            .find(|m| m.model_id.eq_ignore_ascii_case(model_id))
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("model '{model_id}' not found in blockchain"),
                )
            })?;
        let raw = self.verify_and_assemble_model(&info)?;
        Ok((info, raw))
    }

    /// Generate a Merkle inclusion proof for shard `shard_index` of an embedded model.
    pub fn prove_shard(&self, model_id: &str, shard_index: usize) -> io::Result<(EmbeddedModelInfo, MerkleProof)> {
        let info = self
            .list_models()
            .into_iter()
            .find(|m| m.model_id.eq_ignore_ascii_case(model_id))
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("model '{model_id}' not found")))?;
        let mut leaves = Vec::with_capacity(info.shard_hashes.len());
        for hex in &info.shard_hashes {
            leaves.push(hex_decode_32(hex)?);
        }
        let proof = MerkleProof::build(&leaves, shard_index).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "shard_index out of range")
        })?;
        Ok((info, proof))
    }

    /// Enforce an enterprise/government Trust-Anchor Allowlist (`--trusted-keys`, v0.22.0).
    ///
    /// First runs full chain integrity + Merkle + Ed25519 signature verification (`verify()`),
    /// then asserts that EVERY embedded model, RAG vault, and inference receipt carries a valid
    /// RFC 8032 Ed25519 signature from a public key listed in `trusted_pubkeys`.
    pub fn verify_trusted_publishers(&self, trusted_pubkeys: &[[u8; 32]]) -> Result<usize, String> {
        if trusted_pubkeys.is_empty() {
            return Err("trusted key allowlist is empty".to_string());
        }
        let rep = self.verify();
        if !rep.valid {
            return Err(format!("chain integrity failed: {}", rep.errors.join("; ")));
        }
        let allow: Vec<String> = trusted_pubkeys.iter().map(|k| hex_encode(k)).collect();
        let is_allowed = |pk_hex: &str| allow.iter().any(|a| a.eq_ignore_ascii_case(pk_hex));

        let mut verified = 0usize;
        for m in self.list_models() {
            match (&m.publisher_pubkey, &m.signature) {
                (Some(pk), Some(_)) if is_allowed(pk) => verified += 1,
                (Some(pk), Some(_)) => {
                    return Err(format!(
                        "trust-anchor violation: model '{}' at block #{} signed by untrusted key {}..",
                        m.model_id,
                        m.manifest_height,
                        &pk[..pk.len().min(16)]
                    ));
                }
                _ => {
                    return Err(format!(
                        "trust-anchor violation: model '{}' at block #{} is UNSIGNED",
                        m.model_id, m.manifest_height
                    ));
                }
            }
        }
        for v in self.list_rag_vaults() {
            match (&v.signer_pubkey, &v.signature) {
                (Some(pk), Some(_)) if is_allowed(pk) => verified += 1,
                (Some(pk), Some(_)) => {
                    return Err(format!(
                        "trust-anchor violation: RAG vault '{}' at block #{} signed by untrusted key {}..",
                        v.vault_id,
                        v.block_height,
                        &pk[..pk.len().min(16)]
                    ));
                }
                _ => {
                    return Err(format!(
                        "trust-anchor violation: RAG vault '{}' at block #{} is UNSIGNED",
                        v.vault_id, v.block_height
                    ));
                }
            }
        }
        for r in self.list_receipts() {
            match (&r.signer_pubkey, &r.signature) {
                (Some(pk), Some(_)) if is_allowed(pk) => verified += 1,
                (Some(pk), Some(_)) => {
                    return Err(format!(
                        "trust-anchor violation: receipt #{} (model '{}') signed by untrusted key {}..",
                        r.block_height,
                        r.model_id,
                        &pk[..pk.len().min(16)]
                    ));
                }
                _ => {
                    return Err(format!(
                        "trust-anchor violation: receipt #{} (model '{}') is UNSIGNED",
                        r.block_height, r.model_id
                    ));
                }
            }
        }
        Ok(verified)
    }

    /// Generate a 100% self-contained, zero-CDN offline HTML/Print-to-PDF cryptographic audit
    /// report for `.tchain` provenance review (`bitnet-tryte chain report`, v0.22.0).
    pub fn generate_audit_report_html(
        &self,
        source_label: &str,
        trusted_pubkeys: Option<&[[u8; 32]]>,
    ) -> String {
        let rep = self.verify();
        let trust_res = trusted_pubkeys.map(|ks| self.verify_trusted_publishers(ks));
        let models = self.list_models();
        let vaults = self.list_rag_vaults();
        let receipts = self.list_receipts();
        let genesis_hex = self
            .blocks
            .first()
            .map(|b| hex_encode(&b.block_hash))
            .unwrap_or_else(|| "none".to_string());
        let html_esc = |s: &str| -> String {
            s.replace('&', "&amp;")
                .replace('<', "&lt;")
                .replace('>', "&gt;")
                .replace('"', "&quot;")
        };

        let verdict_badge = match (&rep.valid, &trust_res) {
            (true, Some(Ok(n))) => format!(
                "<span class='badge ok'>VERIFIED &amp; TRUST-ANCHORED ({n} signed artifacts)</span>"
            ),
            (true, Some(Err(e))) => format!(
                "<span class='badge bad'>TRUST-ANCHOR VIOLATION: {}</span>",
                html_esc(e)
            ),
            (true, None) => "<span class='badge ok'>CHAIN INTEGRITY VALID</span>".to_string(),
            (false, _) => format!(
                "<span class='badge bad'>INTEGRITY FAILED ({} errors)</span>",
                rep.errors.len()
            ),
        };

        let mut model_rows = String::new();
        for m in &models {
            let sig_badge = match (&m.publisher_pubkey, &m.signature) {
                (Some(pk), Some(_)) => format!(
                    "<span class='badge ok'>Ed25519 {}..</span>",
                    html_esc(&pk[..pk.len().min(16)])
                ),
                _ => "<span class='badge warn'>UNSIGNED</span>".to_string(),
            };
            model_rows.push_str(&format!(
                "<tr><td><b>{}</b><div class='sub'>{} · {}</div></td><td>{:.2} MiB ({} shards)</td><td class='mono'>{}</td><td class='mono'>{}</td><td>{}</td></tr>\n",
                html_esc(&m.model_id),
                html_esc(&m.arch),
                html_esc(&m.storage_mode),
                m.total_bytes as f64 / 1_048_576.0,
                m.shard_count,
                html_esc(&m.merkle_root),
                html_esc(&m.file_sha256),
                sig_badge
            ));
        }
        if model_rows.is_empty() {
            model_rows.push_str("<tr><td colspan='5' class='sub'>No embedded models in this chain.</td></tr>\n");
        }

        let mut vault_rows = String::new();
        for v in &vaults {
            let sig_badge = match (&v.signer_pubkey, &v.signature) {
                (Some(pk), Some(_)) => format!(
                    "<span class='badge ok'>Ed25519 {}..</span>",
                    html_esc(&pk[..pk.len().min(16)])
                ),
                _ => "<span class='badge warn'>UNSIGNED</span>".to_string(),
            };
            vault_rows.push_str(&format!(
                "<tr><td>#{}</td><td><b>{}</b></td><td>{} ({} chunks · d={})</td><td class='mono'>{}</td><td>{}</td></tr>\n",
                v.block_height,
                html_esc(&v.vault_id),
                html_esc(&v.model_id),
                v.chunk_count,
                v.embed_dim,
                html_esc(&v.vault_sha256),
                sig_badge
            ));
        }
        if vault_rows.is_empty() {
            vault_rows.push_str("<tr><td colspan='5' class='sub'>No embedded RAG vaults in this chain.</td></tr>\n");
        }

        let mut receipt_rows = String::new();
        for r in &receipts {
            let sig_badge = match (&r.signer_pubkey, &r.signature) {
                (Some(pk), Some(_)) => format!(
                    "<span class='badge ok'>Ed25519 {}..</span>",
                    html_esc(&pk[..pk.len().min(16)])
                ),
                _ => "<span class='badge warn'>UNSIGNED</span>".to_string(),
            };
            receipt_rows.push_str(&format!(
                "<tr><td>#{}</td><td><b>{}</b><div class='sub'>tok={}+{} · seed={}</div></td><td class='mono'>prompt: {}<br>output: {}<br>model: {}</td><td>{}</td><td>{}</td></tr>\n",
                r.block_height,
                html_esc(&r.model_id),
                r.prompt_tokens,
                r.generated_tokens,
                r.seed,
                html_esc(&r.prompt_sha256),
                html_esc(&r.output_sha256),
                html_esc(&r.model_merkle_root),
                html_esc(&r.output_preview),
                sig_badge
            ));
        }
        if receipt_rows.is_empty() {
            receipt_rows.push_str("<tr><td colspan='5' class='sub'>No inference receipts recorded yet.</td></tr>\n");
        }

        let trusted_keys_html = match trusted_pubkeys {
            Some(ks) if !ks.is_empty() => ks
                .iter()
                .map(|k| format!("<li><code>{}</code></li>", hex_encode(k)))
                .collect::<Vec<_>>()
                .join("\n"),
            _ => "<li class='sub'>No trust-anchor allowlist supplied (pass --trusted-keys to enforce publisher pinning).</li>".to_string(),
        };

        let manifest_summary = format!(
            "bitnet-tryte-audit-v1|source={}|blocks={}|tip={}|models={}|vaults={}|receipts={}|valid={}",
            source_label,
            rep.block_count,
            rep.tip_hash,
            rep.model_count,
            vaults.len(),
            rep.receipt_count,
            rep.valid
        );
        let manifest_sha = hex_encode(&sha256(manifest_summary.as_bytes()));

        format!(
r#"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>bitnet-tryte Cryptographic Audit Report — {title}</title>
<style>
  :root {{ --bg:#0b1020; --panel:#12192d; --border:#26324f; --text:#e6edf7; --muted:#95a5c6; --ok:#22c55e; --bad:#ef4444; --warn:#f59e0b; --cyan:#38bdf8; }}
  @media print {{ body {{ background:#fff; color:#111; }} .card {{ background:#fff; border:1px solid #ccc; }} .no-print {{ display:none; }} }}
  body {{ margin:0; padding:28px; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); line-height:1.45; }}
  .wrap {{ max-width:1180px; margin:0 auto; }}
  h1 {{ margin:0 0 6px; font-size:24px; }}
  h2 {{ margin:0 0 12px; font-size:16px; color:var(--cyan); }}
  .sub {{ font-size:12px; color:var(--muted); }}
  .card {{ background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:18px; margin:16px 0; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:12px; }}
  .kpi {{ background:rgba(255,255,255,0.03); border:1px solid var(--border); border-radius:8px; padding:10px 12px; }}
  .kpi .v {{ font-size:20px; font-weight:700; margin-top:2px; }}
  .badge {{ display:inline-block; padding:3px 9px; border-radius:999px; font-size:11.5px; font-weight:700; }}
  .badge.ok {{ background:rgba(34,197,94,0.16); color:#4ade80; border:1px solid rgba(34,197,94,0.45); }}
  .badge.bad {{ background:rgba(239,68,68,0.16); color:#f87171; border:1px solid rgba(239,68,68,0.45); }}
  .badge.warn {{ background:rgba(245,158,11,0.16); color:#fbbf24; border:1px solid rgba(245,158,11,0.45); }}
  table {{ width:100%; border-collapse:collapse; font-size:12px; }}
  th, td {{ text-align:left; padding:8px 10px; border-bottom:1px solid var(--border); vertical-align:top; }}
  th {{ color:var(--muted); font-weight:600; }}
  .mono {{ font-family:ui-monospace,SFMono-Regular,Consolas,monospace; font-size:11px; word-break:break-all; }}
  button {{ background:#0ea5e9; color:#06121f; border:none; border-radius:8px; padding:7px 14px; font-weight:700; cursor:pointer; margin-right:8px; }}
</style>
</head>
<body>
<div class="wrap">
  <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:12px;">
    <div>
      <h1>bitnet-tryte Cryptographic Provenance Audit Report</h1>
      <div class="sub">Source: <code>{title}</code> · Generated offline by <code>bitnet-tryte v0.22.0</code> (0 external crates · FIPS 180-4 SHA-256 · RFC 8032 Ed25519 · Binary Merkle Tree)</div>
      <div style="margin-top:8px;">{verdict_badge}</div>
    </div>
    <div class="no-print">
      <button onclick="verifyOfflineDigest()">Re-Verify Manifest SHA-256</button>
      <button onclick="window.print()">Print / Save PDF</button>
    </div>
  </div>

  <div class="card">
    <h2>1. Ledger Integrity &amp; Chain Anchors</h2>
    <div class="grid">
      <div class="kpi"><div class="sub">Total Blocks</div><div class="v">{blocks}</div></div>
      <div class="kpi"><div class="sub">Embedded Models</div><div class="v">{n_models} ({signed_models} signed)</div></div>
      <div class="kpi"><div class="sub">RAG Knowledge Vaults</div><div class="v">{n_vaults}</div></div>
      <div class="kpi"><div class="sub">Inference Receipts</div><div class="v">{n_receipts} ({signed_receipts} signed)</div></div>
    </div>
    <p class="mono" style="margin-top:12px;">
      <b>Genesis Block Hash:</b> {genesis}<br/>
      <b>Chain Tip Hash:</b> {tip}<br/>
      <b>Audit Manifest SHA-256:</b> <span id="expected-sha">{manifest_sha}</span>
      <span id="offline-check" class="sub"></span>
    </p>
    <div class="sub"><b>Pinned Trust-Anchor Publisher Keys:</b></div>
    <ul style="margin:6px 0 0 18px;padding:0;" class="mono">{trusted_keys_html}</ul>
  </div>

  <div class="card">
    <h2>2. Embedded Models (Merkle Roots &amp; Ed25519 Publisher Attestations)</h2>
    <table>
      <thead><tr><th>Model ID / Arch</th><th>Size</th><th>Merkle Root (SHA-256)</th><th>Full GGUF SHA-256</th><th>Signature</th></tr></thead>
      <tbody>{model_rows}</tbody>
    </table>
  </div>

  <div class="card">
    <h2>3. Embedded RAG Knowledge Vaults</h2>
    <table>
      <thead><tr><th>Block</th><th>Vault ID</th><th>Embedding Model</th><th>Vault Payload SHA-256</th><th>Signature</th></tr></thead>
      <tbody>{vault_rows}</tbody>
    </table>
  </div>

  <div class="card">
    <h2>4. Verifiable Inference &amp; Multimodal Receipts</h2>
    <table>
      <thead><tr><th>Block</th><th>Model / Params</th><th>Cryptographic Digests (SHA-256)</th><th>Output Preview</th><th>Signature</th></tr></thead>
      <tbody>{receipt_rows}</tbody>
    </table>
  </div>
</div>
<script id="audit-manifest" type="text/plain">{manifest_summary}</script>
<script>
async function verifyOfflineDigest() {{
  const el = document.getElementById('offline-check');
  try {{
    const text = document.getElementById('audit-manifest').textContent;
    const expected = document.getElementById('expected-sha').textContent.trim();
    const buf = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(text));
    const got = Array.from(new Uint8Array(buf)).map(b => b.toString(16).padStart(2, '0')).join('');
    el.innerHTML = got === expected
      ? ' <span class="badge ok">OFFLINE WEBCRYPTO SHA-256 MATCH</span>'
      : ' <span class="badge bad">MANIFEST TAMPERED</span>';
  }} catch (e) {{
    el.textContent = ' (WebCrypto unavailable: ' + e + ')';
  }}
}}
</script>
</body>
</html>
"#,
            title = html_esc(source_label),
            verdict_badge = verdict_badge,
            blocks = rep.block_count,
            n_models = rep.model_count,
            signed_models = rep.signed_models,
            n_vaults = vaults.len(),
            n_receipts = rep.receipt_count,
            signed_receipts = rep.signed_receipts,
            genesis = html_esc(&genesis_hex),
            tip = html_esc(&rep.tip_hash),
            manifest_sha = manifest_sha,
            trusted_keys_html = trusted_keys_html,
            model_rows = model_rows,
            vault_rows = vault_rows,
            receipt_rows = receipt_rows,
            manifest_summary = html_esc(&manifest_summary),
        )
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(CHAIN_MAGIC);
        out.extend_from_slice(&CHAIN_FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&self.default_difficulty.to_le_bytes());
        for blk in &self.blocks {
            let _ = blk.write_to(&mut out);
        }
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> io::Result<Self> {
        let mut cursor = io::Cursor::new(bytes);
        Self::read_from(&mut cursor)
    }

    pub fn read_from<R: Read>(r: &mut R) -> io::Result<Self> {
        let mut hdr = [0u8; 12];
        r.read_exact(&mut hdr)?;
        if &hdr[0..4] != CHAIN_MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid .tchain magic (expected TCHN)"));
        }
        let ver = u32::from_le_bytes(hdr[4..8].try_into().unwrap());
        if ver != CHAIN_FORMAT_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported .tchain version {ver}"),
            ));
        }
        let default_difficulty = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
        let mut blocks = Vec::new();
        while let Some(blk) = ChainBlock::read_from(r)? {
            blocks.push(blk);
        }
        Ok(Self { default_difficulty, blocks })
    }

    pub fn save_file(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let mut f = io::BufWriter::new(File::create(path)?);
        f.write_all(CHAIN_MAGIC)?;
        f.write_all(&CHAIN_FORMAT_VERSION.to_le_bytes())?;
        f.write_all(&self.default_difficulty.to_le_bytes())?;
        for blk in &self.blocks {
            blk.write_to(&mut f)?;
        }
        f.flush()
    }

    pub fn load_file(path: &Path) -> io::Result<Self> {
        let mut f = io::BufReader::new(File::open(path)?);
        Self::read_from(&mut f)
    }
}

/// Parse a `--trusted-keys` specification: either a path to a newline-delimited `.pub`/`.txt`
/// allowlist file (ignoring `#` comments and blank lines) or comma/whitespace-separated 64-hex
/// Ed25519 public keys (`v0.22.0`).
pub fn parse_trusted_keys_spec(spec: &str) -> Result<Vec<[u8; 32]>, String> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err("empty --trusted-keys specification".to_string());
    }
    let raw = if Path::new(trimmed).is_file() {
        std::fs::read_to_string(trimmed)
            .map_err(|e| format!("failed to read trusted keys file '{trimmed}': {e}"))?
    } else {
        trimmed.to_string()
    };
    let mut keys = Vec::new();
    for line in raw.lines() {
        let clean = line.split('#').next().unwrap_or("").trim();
        if clean.is_empty() {
            continue;
        }
        for tok in clean.split(|c: char| c == ',' || c.is_whitespace()) {
            let t = tok.trim().trim_start_matches("0x");
            if t.is_empty() {
                continue;
            }
            let pk = hex_decode_32(t)
                .map_err(|_| format!("invalid 64-hex Ed25519 public key: '{t}'"))?;
            if !keys.contains(&pk) {
                keys.push(pk);
            }
        }
    }
    if keys.is_empty() {
        return Err("no valid 64-hex Ed25519 public keys found in --trusted-keys".to_string());
    }
    Ok(keys)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf_model::build_demo_bitnet_gguf_bytes;

    #[test]
    fn sha256_matches_nist_fips_180_4_vectors() {
        assert_eq!(
            hex_encode(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex_encode(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hex_encode(&sha256(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn hybrid_model_chain_embed_verify_merkle_proof_and_tamper_detection() {
        let demo_gguf = build_demo_bitnet_gguf_bytes();
        let mut chain = ModelChain::new(6, "unit-test-chain");

        // 1. Embed inline (chunk_size > demo_gguf.len())
        let m_inline = chain.embed_model_bytes("demo-inline", &demo_gguf, 4 * 1024 * 1024).unwrap();
        assert_eq!(m_inline.storage_mode, "inline");
        assert_eq!(m_inline.arch, "bitnet");
        assert_eq!(m_inline.shard_count, 1);

        // 2. Embed sharded (chunk_size = 64 KiB -> multiple Merkle-linked shard blocks + manifest)
        let m_sharded = chain.embed_model_bytes("demo-sharded", &demo_gguf, 64 * 1024).unwrap();
        assert_eq!(m_sharded.storage_mode, "sharded");
        assert!(m_sharded.shard_count >= 5, "expected >= 5 shards, got {}", m_sharded.shard_count);

        // 3. Record an inference receipt anchored to the sharded model's Merkle root
        let rec = chain.record_inference_receipt(
            "demo-sharded",
            &m_sharded.merkle_root,
            "Tryte BitNet",
            "BitNetBitNet",
            42,
            0.0,
            5,
            4,
        );
        assert_eq!(rec.model_merkle_root, m_sharded.merkle_root);

        // 4. Round-trip serialize/deserialize + full cryptographic verification
        let raw_chain = chain.to_bytes();
        let loaded = ModelChain::from_bytes(&raw_chain).unwrap();
        let rep = loaded.verify();
        assert!(rep.valid, "chain verification failed: {:?}", rep.errors);
        assert_eq!(rep.model_count, 2);
        assert_eq!(rep.receipt_count, 1);

        // 5. Extract both inline & sharded models and verify bit-exact equality with original GGUF!
        let (_, back_inline) = loaded.extract_model_bytes("demo-inline").unwrap();
        let (_, back_sharded) = loaded.extract_model_bytes("demo-sharded").unwrap();
        assert_eq!(back_inline, demo_gguf);
        assert_eq!(back_sharded, demo_gguf);

        // 6. Verify O(log N) Merkle inclusion proof for shard #2
        let (mi, proof) = loaded.prove_shard("demo-sharded", 2).unwrap();
        let root32 = hex_decode_32(&mi.merkle_root).unwrap();
        assert!(proof.verify(&root32));

        // 7. Flip ONE SINGLE BIT in a weight shard and confirm verify() catches it!
        let mut tampered = loaded.clone();
        let shard_blk = &mut tampered.blocks[m_sharded.shard_heights[1] as usize];
        let last_idx = shard_blk.payload.len() - 1;
        shard_blk.payload[last_idx] ^= 0x01;
        let trep = tampered.verify();
        assert!(!trep.valid, "1-bit weight tamper MUST fail verification!");
        assert!(!trep.errors.is_empty());
    }

    #[test]
    fn rag_vault_ed25519_roundtrip_and_tamper() {
        let kp = Ed25519Keypair::from_seed([0x33u8; 32]);
        let mut chain = ModelChain::new(4, "rag vault test");
        let chunks = vec![
            VaultChunk {
                source: "aurora.md".into(),
                start_line: 1,
                end_line: 4,
                text: "Lead architect Dr. Elena Vance, clock 48.5 MHz.".into(),
                embedding: vec![0.6, 0.8, 0.0],
            },
            VaultChunk {
                source: "spec.pdf".into(),
                start_line: 1,
                end_line: 2,
                text: "Quorum requires 7 of 9 Ed25519 signers.".into(),
                embedding: vec![0.0, 0.6, 0.8],
            },
        ];
        let info = chain.embed_rag_vault_signed("aurora-vault", "qwen2.5-0.5b", 3, &chunks, Some(&kp));
        assert_eq!(info.chunk_count, 2);
        assert!(info.signature.is_some());

        let raw = chain.to_bytes();
        let loaded = ModelChain::from_bytes(&raw).unwrap();
        assert!(loaded.verify().valid);
        let (vinfo, vchunks) = loaded.extract_rag_vault(Some("aurora-vault")).unwrap();
        assert_eq!(vinfo.embed_dim, 3);
        assert_eq!(vchunks.len(), 2);
        assert_eq!(vchunks[0].source, "aurora.md");
        assert!((vchunks[0].embedding[1] - 0.8).abs() < 1e-6);

        let mut bad = loaded.clone();
        let last = bad.blocks.last_mut().unwrap();
        let idx = last.payload.len() - 1;
        last.payload[idx] ^= 0x01;
        assert!(!bad.verify().valid);
    }

    #[test]
    fn trusted_keys_allowlist_and_audit_report_html() {
        let kp_trusted = Ed25519Keypair::from_seed([0x41u8; 32]);
        let kp_rogue = Ed25519Keypair::from_seed([0x99u8; 32]);

        let mut chain = ModelChain::new(4, "trusted allowlist test");
        let demo = build_demo_bitnet_gguf_bytes();
        let mi = chain
            .embed_model_bytes_signed(
                "trusted-model",
                &demo,
                128 * 1024,
                Some(&kp_trusted),
                |_, _| {},
            )
            .unwrap();
        chain.record_inference_receipt_signed(
            "trusted-model",
            &mi.merkle_root,
            "prompt",
            "Paris.",
            42,
            0.0,
            4,
            2,
            Some(&kp_trusted),
        );

        // 1. Trusted key passes allowlist
        let ok_cnt = chain.verify_trusted_publishers(&[kp_trusted.public_key]).unwrap();
        assert_eq!(ok_cnt, 2);

        // 2. Rogue key allowlist MUST reject!
        let err = chain.verify_trusted_publishers(&[kp_rogue.public_key]).unwrap_err();
        assert!(err.contains("untrusted key"), "expected untrusted key rejection, got: {err}");

        // 3. Unsigned receipt MUST be rejected under allowlist!
        let mut chain_unsigned = chain.clone();
        chain_unsigned.record_inference_receipt(
            "trusted-model",
            &mi.merkle_root,
            "p2",
            "out2",
            1,
            0.0,
            2,
            1,
        );
        let err_u = chain_unsigned
            .verify_trusted_publishers(&[kp_trusted.public_key])
            .unwrap_err();
        assert!(err_u.contains("UNSIGNED"), "expected UNSIGNED rejection, got: {err_u}");

        // 4. parse_trusted_keys_spec accepts comma-separated hex keys
        let spec = format!("{}, {}", hex_encode(&kp_trusted.public_key), hex_encode(&kp_rogue.public_key));
        let parsed = parse_trusted_keys_spec(&spec).unwrap();
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0], kp_trusted.public_key);

        // 5. Self-contained offline HTML audit report contains verdict, Merkle root, and WebCrypto check
        let html = chain.generate_audit_report_html("unit-test.tchain", Some(&[kp_trusted.public_key]));
        assert!(html.contains("VERIFIED &amp; TRUST-ANCHORED"));
        assert!(html.contains("trusted-model"));
        assert!(html.contains("verifyOfflineDigest"));
        assert!(!html.contains("https://"), "audit report must be 100% offline with zero external CDN URLs");
    }
}
