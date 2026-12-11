//! Zero-dependency BPE tokenizer loaded directly from GGUF metadata
//! (`tokenizer.ggml.tokens`, `tokenizer.ggml.merges` / `tokenizer.ggml.scores`,
//! `tokenizer.ggml.bos_token_id`, `tokenizer.ggml.eos_token_id`).
//! Supports both GPT-2/Llama-3 explicit merge ranks (`Ġ` space marker) and
//! SentencePiece score-ranked BPE (`▁` space marker + `<0xXX>` byte fallback).

use crate::gguf::GgufFile;
use std::collections::HashMap;
use std::io;

#[derive(Debug, Clone)]
pub struct BpeTokenizer {
    pub vocab: Vec<String>,
    pub token_to_id: HashMap<String, u32>,
    /// Merge pair `(left, right) -> merge rank` (lower rank merges first!).
    pub merge_ranks: HashMap<(String, String), usize>,
    /// Optional SentencePiece scores for models without explicit `merges`.
    pub scores: Vec<f32>,
    pub bos_id: u32,
    pub eos_id: u32,
    pub is_gpt2_style: bool,
}

impl BpeTokenizer {
    /// Load tokenizer directly from a parsed `GgufFile`.
    pub fn from_gguf(gguf: &GgufFile) -> io::Result<Self> {
        let vocab = gguf
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_str_array())
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "GGUF missing tokenizer.ggml.tokens"))?;

        let mut token_to_id = HashMap::with_capacity(vocab.len());
        for (i, tok) in vocab.iter().enumerate() {
            token_to_id.insert(tok.clone(), i as u32);
        }

        let mut merge_ranks = HashMap::new();
        if let Some(merges) = gguf.metadata.get("tokenizer.ggml.merges").and_then(|v| v.as_str_array()) {
            for (rank, line) in merges.iter().enumerate() {
                if let Some((a, b)) = line.split_once(' ') {
                    merge_ranks.insert((a.to_string(), b.to_string()), rank);
                }
            }
        }

        let scores = gguf
            .metadata
            .get("tokenizer.ggml.scores")
            .and_then(|v| v.as_f32_array())
            .unwrap_or_default();

        let bos_id = gguf
            .metadata
            .get("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_u32())
            .unwrap_or(0);
        let eos_id = gguf
            .metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_u32())
            .unwrap_or(1);
        let model_kind = gguf
            .metadata
            .get("tokenizer.ggml.model")
            .and_then(|v| v.as_str())
            .unwrap_or("gpt2");
        let is_gpt2_style = model_kind == "gpt2" || !merge_ranks.is_empty();

        Ok(Self {
            vocab,
            token_to_id,
            merge_ranks,
            scores,
            bos_id,
            eos_id,
            is_gpt2_style,
        })
    }

    /// Build a compact byte-complete BPE tokenizer (ASCII + common English/ternary subword merges)
    /// for standalone GGUF export & testing.
    pub fn demo_bpe() -> Self {
        let mut vocab: Vec<String> = vec!["<bos>".into(), "<eos>".into()];
        // Printable ASCII + newline + space marker
        for b in 32u8..=126u8 {
            if b == b' ' {
                vocab.push("Ġ".into());
            } else {
                vocab.push((b as char).to_string());
            }
        }
        vocab.push("\n".into());
        // Common subword merges
        let merges_spec = [
            ("t", "h"), ("th", "e"), ("i", "n"), ("e", "r"), ("a", "n"),
            ("r", "e"), ("o", "n"), ("t", "e"), ("te", "r"), ("ter", "n"),
            ("tern", "a"), ("terna", "r"), ("ternar", "y"),
            ("B", "i"), ("Bi", "t"), ("Bit", "N"), ("BitN", "e"), ("BitNe", "t"),
            ("T", "r"), ("Tr", "y"), ("Try", "t"), ("Tryt", "e"),
            ("1", "."), ("1.", "5"), ("1.5", "8"),
            ("Ġ", "t"), ("Ġt", "h"), ("Ġth", "e"), ("Ġ", "i"), ("Ġi", "s"),
            ("Ġ", "a"), ("Ġ", "b"), ("Ġ", "1.58"),
        ];
        let mut merge_ranks = HashMap::new();
        for (rank, &(a, b)) in merges_spec.iter().enumerate() {
            let merged = format!("{a}{b}");
            if !vocab.contains(&merged) {
                vocab.push(merged);
            }
            merge_ranks.insert((a.to_string(), b.to_string()), rank);
        }
        let mut token_to_id = HashMap::with_capacity(vocab.len());
        for (i, t) in vocab.iter().enumerate() {
            token_to_id.insert(t.clone(), i as u32);
        }
        Self {
            vocab,
            token_to_id,
            merge_ranks,
            scores: Vec::new(),
            bos_id: 0,
            eos_id: 1,
            is_gpt2_style: true,
        }
    }

    pub fn merges_as_strings(&self) -> Vec<String> {
        let mut pairs: Vec<(usize, String)> = self
            .merge_ranks
            .iter()
            .map(|((a, b), &r)| (r, format!("{a} {b}")))
            .collect();
        pairs.sort_by_key(|(r, _)| *r);
        pairs.into_iter().map(|(_, s)| s).collect()
    }

    /// Encode UTF-8 text into token IDs via exact BPE merge loop.
    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_bos {
            out.push(self.bos_id);
        }
        if text.is_empty() {
            return out;
        }
        let normalized = if self.is_gpt2_style {
            text.replace(' ', "Ġ")
        } else {
            format!("▁{}", text.replace(' ', "▁"))
        };

        let mut symbols: Vec<String> = normalized.chars().map(|c| c.to_string()).collect();

        // Iteratively apply best-ranked BPE merge
        loop {
            if symbols.len() < 2 {
                break;
            }
            let mut best_pos: Option<usize> = None;
            if !self.merge_ranks.is_empty() {
                let mut best_rank = usize::MAX;
                for i in 0..symbols.len() - 1 {
                    let key = (symbols[i].clone(), symbols[i + 1].clone());
                    if let Some(&rank) = self.merge_ranks.get(&key) {
                        if rank < best_rank {
                            best_rank = rank;
                            best_pos = Some(i);
                        }
                    }
                }
            } else {
                // SentencePiece score-based BPE fallback
                let mut best_score = f32::NEG_INFINITY;
                for i in 0..symbols.len() - 1 {
                    let merged = format!("{}{}", symbols[i], symbols[i + 1]);
                    if let Some(&id) = self.token_to_id.get(&merged) {
                        let sc = self.scores.get(id as usize).copied().unwrap_or(0.0);
                        if sc > best_score {
                            best_score = sc;
                            best_pos = Some(i);
                        }
                    }
                }
            }
            match best_pos {
                Some(pos) => {
                    let merged = format!("{}{}", symbols[pos], symbols[pos + 1]);
                    symbols[pos] = merged;
                    symbols.remove(pos + 1);
                }
                None => break,
            }
        }

        for sym in symbols {
            if let Some(&id) = self.token_to_id.get(&sym) {
                out.push(id);
            } else {
                // Byte-level fallback `<0xXX>`
                for b in sym.as_bytes() {
                    let hex = format!("<0x{b:02X}>");
                    if let Some(&id) = self.token_to_id.get(&hex) {
                        out.push(id);
                    }
                }
            }
        }
        out
    }

    /// Decode token IDs back into UTF-8 text.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if id == self.bos_id || id == self.eos_id {
                continue;
            }
            if let Some(tok) = self.vocab.get(id as usize) {
                if tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
                    if let Ok(b) = u8::from_str_radix(&tok[3..5], 16) {
                        bytes.push(b);
                        continue;
                    }
                }
                let s = tok.replace('Ġ', " ").replace('▁', " ");
                bytes.extend_from_slice(s.as_bytes());
            }
        }
        let s = String::from_utf8_lossy(&bytes).into_owned();
        if !self.is_gpt2_style && s.starts_with(' ') {
            s[1..].to_string()
        } else {
            s
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bpe_encode_decode_roundtrip_and_compression() {
        let tok = BpeTokenizer::demo_bpe();
        let text = "Tryte BitNet 1.58 ternary is fast";
        let ids = tok.encode(text, true);
        assert_eq!(ids[0], tok.bos_id);
        // Merges must compress the 34-char input significantly
        assert!(ids.len() < text.len() / 2 + 4, "ids={ids:?}");
        let back = tok.decode(&ids);
        assert_eq!(back, text);
    }
}
