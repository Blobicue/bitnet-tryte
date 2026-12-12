//! Zero-dependency BPE tokenizer loaded directly from GGUF metadata
//! (`tokenizer.ggml.tokens`, `tokenizer.ggml.merges` / `tokenizer.ggml.scores`,
//! `tokenizer.ggml.bos_token_id`, `tokenizer.ggml.eos_token_id`, `tokenizer.ggml.token_type`).
//!
//! Supports:
//! - Full **GPT-2 / Llama-3 / BitNet-b1.58** 256-entry byte-level BPE (`Ġ` space, `Ċ` newline,
//!   UTF-8 multibyte lossless round-trip, and `<|...|>` special-token splitting)
//! - **SentencePiece** score-ranked BPE (`▁` space marker + `<0xXX>` byte fallback)
//! - Official BitNet-b1.58 / Llama-3 chat prompt formatting + single-token streaming decode

use crate::gguf::GgufFile;
use std::collections::HashMap;
use std::io;

/// Build the canonical GPT-2 / Llama-3 256-entry byte <-> Unicode char mapping.
fn build_gpt2_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut b2u = ['\0'; 256];
    let mut u2b = HashMap::with_capacity(256);
    let mut is_direct = [false; 256];
    is_direct[33..=126].fill(true);
    is_direct[161..=172].fill(true);
    is_direct[174..=255].fill(true);
    let mut next_cp = 256u32;
    for b in 0usize..256 {
        let ch = if is_direct[b] {
            char::from_u32(b as u32).unwrap()
        } else {
            let c = char::from_u32(next_cp).unwrap();
            next_cp += 1;
            c
        };
        b2u[b] = ch;
        u2b.insert(ch, b as u8);
    }
    (b2u, u2b)
}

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
    pub eot_id: Option<u32>,
    pub add_bos_default: bool,
    pub add_space_prefix: bool,
    pub is_gpt2_style: bool,
    /// True when `tokenizer.chat_template` explicitly selects ChatML (`<|im_start|>`) over Llama-3 headers
    /// (e.g. Dolphin-3.0-Llama-3.2, Hermes-3-Llama-3.2).
    pub prefer_chatml: bool,
    /// Recognized special/control tokens (e.g. `<|begin_of_text|>`, `<|start_header_id|>`, `<|eot_id|>`).
    pub special_tokens: Vec<(String, u32)>,
    byte_to_unicode: [char; 256],
    unicode_to_byte: HashMap<char, u8>,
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
            merge_ranks.reserve(merges.len());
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
        let chat_template = gguf
            .metadata
            .get("tokenizer.chat_template")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let prefer_chatml = chat_template.contains("<|im_start|>")
            && token_to_id.contains_key("<|im_start|>")
            && token_to_id.contains_key("<|im_end|>");
        let eot_id = if prefer_chatml {
            token_to_id.get("<|im_end|>").copied()
        } else {
            token_to_id
                .get("<|eot_id|>")
                .copied()
                .or_else(|| token_to_id.get("<end_of_turn>").copied())
                .or_else(|| token_to_id.get("[|endofturn|]").copied())
                .or_else(|| token_to_id.get("<|end|>").copied())
                .or_else(|| token_to_id.get("<｜end▁of▁sentence｜>").copied())
                .or_else(|| {
                    let im_end = token_to_id.get("<|im_end|>").copied();
                    if im_end.is_some() && im_end != Some(eos_id) {
                        im_end
                    } else {
                        token_to_id
                            .get("<|end_of_text|>")
                            .or_else(|| token_to_id.get("<|endoftext|>"))
                            .copied()
                            .filter(|&id| id != eos_id)
                            .or(im_end)
                    }
                })
        };
        let has_gemma_turns = token_to_id.contains_key("<start_of_turn>")
            && token_to_id.contains_key("<end_of_turn>");
        let has_chatml_only = token_to_id.contains_key("<|im_start|>")
            && token_to_id.contains_key("<|im_end|>")
            && !token_to_id.contains_key("<|start_header_id|>");
        let add_bos_default = match gguf.metadata.get("tokenizer.ggml.add_bos_token") {
            Some(crate::gguf::GgufValue::Bool(b)) => *b,
            _ => !has_chatml_only,
        };
        let add_space_prefix = match gguf.metadata.get("tokenizer.ggml.add_space_prefix") {
            Some(crate::gguf::GgufValue::Bool(b)) => *b,
            _ => !has_gemma_turns,
        };
        let model_kind = gguf
            .metadata
            .get("tokenizer.ggml.model")
            .and_then(|v| v.as_str())
            .unwrap_or("gpt2");
        let is_gpt2_style = model_kind == "gpt2" || (!merge_ranks.is_empty() && model_kind != "llama");

        // Collect special control tokens (`<|...|>`, `[|...|]`, `<｜...｜>`, Gemma, Mistral `[INST]`, `<s>`/`</s>`)
        let mut special_tokens: Vec<(String, u32)> = Vec::new();
        for (i, tok) in vocab.iter().enumerate() {
            let is_pipe_special = tok.len() >= 5 && tok.starts_with("<|") && tok.ends_with("|>");
            let is_exaone_special = tok.len() >= 5 && tok.starts_with("[|") && tok.ends_with("|]");
            let is_deepseek_special = tok.starts_with("<｜") && tok.ends_with("｜>");
            let is_known_special = matches!(
                tok.as_str(),
                "<start_of_turn>" | "<end_of_turn>" | "<bos>" | "<eos>" | "<s>" | "</s>" | "[INST]" | "[/INST]"
            );
            if is_pipe_special || is_exaone_special || is_deepseek_special || is_known_special {
                special_tokens.push((tok.clone(), i as u32));
            }
        }
        special_tokens.sort_by_key(|a| std::cmp::Reverse(a.0.len()));

        let (byte_to_unicode, unicode_to_byte) = build_gpt2_byte_tables();
        Ok(Self {
            vocab,
            token_to_id,
            merge_ranks,
            scores,
            bos_id,
            eos_id,
            eot_id,
            add_bos_default,
            add_space_prefix,
            is_gpt2_style,
            prefer_chatml,
            special_tokens,
            byte_to_unicode,
            unicode_to_byte,
        })
    }

    /// Build a compact byte-complete BPE tokenizer (ASCII + common English/ternary subword merges)
    /// for standalone GGUF export & testing.
    pub fn demo_bpe() -> Self {
        let (byte_to_unicode, unicode_to_byte) = build_gpt2_byte_tables();
        let mut vocab: Vec<String> = vec!["<bos>".into(), "<eos>".into()];
        // Printable ASCII + space (`Ġ`) + newline (`Ċ`)
        for b in 32u8..=126u8 {
            vocab.push(byte_to_unicode[b as usize].to_string());
        }
        vocab.push(byte_to_unicode[b'\n' as usize].to_string());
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
            eot_id: None,
            add_bos_default: true,
            add_space_prefix: false,
            is_gpt2_style: true,
            prefer_chatml: false,
            special_tokens: Vec::new(),
            byte_to_unicode,
            unicode_to_byte,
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

    /// True if `id` is an end-of-sequence / end-of-turn stop token (`eos_id` or `<|eot_id|>`).
    #[inline]
    pub fn is_stop_token(&self, id: u32) -> bool {
        id == self.eos_id || self.eot_id == Some(id)
    }

    /// Format a multi-turn conversation using Llama-3 / BitNet-b1.58-2B-4T header tokens
    /// when present in vocab, or clean `Human:/Assistant:` fallback otherwise.
    pub fn format_chat_prompt(
        &self,
        system: &str,
        history: &[(String, String)],
        user_msg: &str,
    ) -> String {
        let has_llama3_headers = self.token_to_id.contains_key("<|start_header_id|>")
            && self.token_to_id.contains_key("<|end_header_id|>")
            && self.token_to_id.contains_key("<|eot_id|>");
        let has_chatml_headers = self.token_to_id.contains_key("<|im_start|>")
            && self.token_to_id.contains_key("<|im_end|>");
        let has_gemma_turns = self.token_to_id.contains_key("<start_of_turn>")
            && self.token_to_id.contains_key("<end_of_turn>");
        let has_granite_roles = self.token_to_id.contains_key("<|start_of_role|>")
            && self.token_to_id.contains_key("<|end_of_role|>");
        let has_deepseek_turns = self.token_to_id.contains_key("<｜User｜>")
            && self.token_to_id.contains_key("<｜Assistant｜>");
        let has_phi3_turns = self.token_to_id.contains_key("<|user|>")
            && self.token_to_id.contains_key("<|assistant|>")
            && self.token_to_id.contains_key("<|end|>");
        let has_exaone_turns = self.token_to_id.contains_key("[|user|]")
            && self.token_to_id.contains_key("[|assistant|]")
            && self.token_to_id.contains_key("[|endofturn|]");
        let has_zephyr_turns = self.token_to_id.contains_key("<|user|>")
            && self.token_to_id.contains_key("<|assistant|>");
        let has_mistral_inst = self.token_to_id.contains_key("[INST]")
            && self.token_to_id.contains_key("[/INST]");

        let mut s = String::new();
        if self.prefer_chatml && has_chatml_headers {
            if !system.is_empty() {
                s.push_str("<|im_start|>system\n");
                s.push_str(system);
                s.push_str("<|im_end|>\n");
            }
            for (u, a) in history {
                s.push_str("<|im_start|>user\n");
                s.push_str(u);
                s.push_str("<|im_end|>\n<|im_start|>assistant\n");
                s.push_str(a);
                s.push_str("<|im_end|>\n");
            }
            s.push_str("<|im_start|>user\n");
            s.push_str(user_msg);
            s.push_str("<|im_end|>\n<|im_start|>assistant\n");
        } else if has_llama3_headers {
            if !system.is_empty() {
                s.push_str("<|start_header_id|>system<|end_header_id|>\n\n");
                s.push_str(system);
                s.push_str("<|eot_id|>");
            }
            for (u, a) in history {
                s.push_str("<|start_header_id|>user<|end_header_id|>\n\n");
                s.push_str(u);
                s.push_str("<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n");
                s.push_str(a);
                s.push_str("<|eot_id|>");
            }
            s.push_str("<|start_header_id|>user<|end_header_id|>\n\n");
            s.push_str(user_msg);
            s.push_str("<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n");
        } else if has_gemma_turns {
            let mut sys_pending = !system.is_empty();
            for (u, a) in history {
                s.push_str("<start_of_turn>user\n");
                if sys_pending {
                    s.push_str(system);
                    s.push_str("\n\n");
                    sys_pending = false;
                }
                s.push_str(u);
                s.push_str("<end_of_turn>\n<start_of_turn>model\n");
                s.push_str(a);
                s.push_str("<end_of_turn>\n");
            }
            s.push_str("<start_of_turn>user\n");
            if sys_pending {
                s.push_str(system);
                s.push_str("\n\n");
            }
            s.push_str(user_msg);
            s.push_str("<end_of_turn>\n<start_of_turn>model\n");
        } else if has_granite_roles {
            if !system.is_empty() {
                s.push_str("<|start_of_role|>system<|end_of_role|>");
                s.push_str(system);
                s.push_str("<|end_of_text|>\n");
            }
            for (u, a) in history {
                s.push_str("<|start_of_role|>user<|end_of_role|>");
                s.push_str(u);
                s.push_str("<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>");
                s.push_str(a);
                s.push_str("<|end_of_text|>\n");
            }
            s.push_str("<|start_of_role|>user<|end_of_role|>");
            s.push_str(user_msg);
            s.push_str("<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>");
        } else if has_deepseek_turns {
            if !system.is_empty() {
                s.push_str(system);
            }
            for (u, a) in history {
                s.push_str("<｜User｜>");
                s.push_str(u);
                s.push_str("<｜Assistant｜>");
                s.push_str(a);
                s.push_str("<｜end▁of▁sentence｜>");
            }
            s.push_str("<｜User｜>");
            s.push_str(user_msg);
            s.push_str("<｜Assistant｜>");
        } else if has_phi3_turns {
            if !system.is_empty() && self.token_to_id.contains_key("<|system|>") {
                s.push_str("<|system|>\n");
                s.push_str(system);
                s.push_str("<|end|>\n");
            }
            for (u, a) in history {
                s.push_str("<|user|>\n");
                s.push_str(u);
                s.push_str("<|end|>\n<|assistant|>\n");
                s.push_str(a);
                s.push_str("<|end|>\n");
            }
            s.push_str("<|user|>\n");
            s.push_str(user_msg);
            s.push_str("<|end|>\n<|assistant|>\n");
        } else if has_chatml_headers {
            if !system.is_empty() {
                s.push_str("<|im_start|>system\n");
                s.push_str(system);
                s.push_str("<|im_end|>\n");
            }
            for (u, a) in history {
                s.push_str("<|im_start|>user\n");
                s.push_str(u);
                s.push_str("<|im_end|>\n<|im_start|>assistant\n");
                s.push_str(a);
                s.push_str("<|im_end|>\n");
            }
            s.push_str("<|im_start|>user\n");
            s.push_str(user_msg);
            s.push_str("<|im_end|>\n<|im_start|>assistant\n");
        } else if has_exaone_turns {
            if !system.is_empty() && self.token_to_id.contains_key("[|system|]") {
                s.push_str("[|system|]");
                s.push_str(system);
                s.push_str("[|endofturn|]\n");
            }
            for (u, a) in history {
                s.push_str("[|user|]");
                s.push_str(u);
                s.push_str("\n[|assistant|]");
                s.push_str(a);
                s.push_str("[|endofturn|]\n");
            }
            s.push_str("[|user|]");
            s.push_str(user_msg);
            s.push_str("\n[|assistant|]");
        } else if has_zephyr_turns {
            let has_s_end = self.token_to_id.contains_key("</s>");
            let eot = if has_s_end {
                "</s>"
            } else if self.token_to_id.contains_key("<|endoftext|>") {
                "<|endoftext|>"
            } else {
                ""
            };
            if !system.is_empty() && self.token_to_id.contains_key("<|system|>") {
                s.push_str("<|system|>\n");
                s.push_str(system);
                if has_s_end { s.push_str(eot); }
                s.push('\n');
            }
            for (u, a) in history {
                s.push_str("<|user|>\n");
                s.push_str(u);
                if has_s_end { s.push_str(eot); }
                s.push_str("\n<|assistant|>\n");
                s.push_str(a);
                s.push_str(eot);
                s.push('\n');
            }
            s.push_str("<|user|>\n");
            s.push_str(user_msg);
            if has_s_end { s.push_str(eot); }
            s.push_str("\n<|assistant|>\n");
        } else if has_mistral_inst {
            let mut sys_pending = !system.is_empty();
            for (u, a) in history {
                s.push_str("[INST] ");
                if sys_pending {
                    s.push_str(system);
                    s.push_str("\n\n");
                    sys_pending = false;
                }
                s.push_str(u);
                s.push_str(" [/INST] ");
                s.push_str(a);
                s.push_str("</s> ");
            }
            s.push_str("[INST] ");
            if sys_pending {
                s.push_str(system);
                s.push_str("\n\n");
            }
            s.push_str(user_msg);
            s.push_str(" [/INST]");
        } else {
            if !system.is_empty() {
                s.push_str(system);
                s.push_str("\n\n");
            }
            for (u, a) in history {
                s.push_str("Human: ");
                s.push_str(u);
                s.push_str("\n\nAssistant: ");
                s.push_str(a);
                s.push_str("\n\n");
            }
            s.push_str("Human: ");
            s.push_str(user_msg);
            s.push_str("\n\nAssistant:");
        }
        s
    }

    /// GPT-2 / Llama-3 style pre-tokenizer: splits plain text into word/number/punctuation/newline chunks
    /// so BPE merges match Llama-3's regex boundaries closely without external regex crates.
    fn pretokenize_gpt2(text: &str) -> Vec<&str> {
        let bytes = text.as_bytes();
        let n = bytes.len();
        let mut chunks = Vec::new();
        let mut i = 0usize;
        while i < n {
            // 1. Newline runs (`\r\n` or `\n+`)
            if bytes[i] == b'\r' || bytes[i] == b'\n' {
                let start = i;
                while i < n && (bytes[i] == b'\r' || bytes[i] == b'\n') {
                    i += 1;
                }
                chunks.push(&text[start..i]);
                continue;
            }
            // 2. Leading single space attached to word or punctuation, OR multi-space run
            let start = i;
            if bytes[i] == b' ' {
                let mut sp_end = i;
                while sp_end < n && bytes[sp_end] == b' ' {
                    sp_end += 1;
                }
                if sp_end - i > 1 {
                    // Attach last space to following non-whitespace if present
                    if sp_end < n && bytes[sp_end] != b'\n' && bytes[sp_end] != b'\r' {
                        chunks.push(&text[start..sp_end - 1]);
                        i = sp_end - 1;
                    } else {
                        chunks.push(&text[start..sp_end]);
                        i = sp_end;
                    }
                    continue;
                }
                i += 1; // Consume single leading space into following token
                if i >= n {
                    chunks.push(&text[start..i]);
                    break;
                }
            }
            // 3. Classify next character
            let ch = text[i..].chars().next().unwrap();
            if ch.is_alphabetic() {
                while i < n {
                    let c = text[i..].chars().next().unwrap();
                    if c.is_alphabetic() {
                        i += c.len_utf8();
                    } else {
                        break;
                    }
                }
            } else if ch.is_ascii_digit() {
                // Llama-3 groups up to 3 digits per BPE chunk (`\p{N}{1,3}`)
                let mut digits = 0;
                while i < n && digits < 3 && bytes[i].is_ascii_digit() {
                    i += 1;
                    digits += 1;
                }
            } else if ch == '\'' && i + 1 < n {
                // Contractions ('s, 't, 're, 've, 'm, 'll, 'd)
                i += 1;
                let rem = &text[i..];
                if rem.starts_with("re") || rem.starts_with("ve") || rem.starts_with("ll")
                    || rem.starts_with("RE") || rem.starts_with("VE") || rem.starts_with("LL")
                {
                    i += 2;
                } else if rem.starts_with('s') || rem.starts_with('t') || rem.starts_with('m')
                    || rem.starts_with('d') || rem.starts_with('S') || rem.starts_with('T')
                    || rem.starts_with('M') || rem.starts_with('D')
                {
                    i += 1;
                }
            } else {
                // Punctuation or symbol (consume one UTF-8 char)
                i += ch.len_utf8();
            }
            chunks.push(&text[start..i]);
        }
        chunks
    }

    /// Run exact rank-ordered BPE merge loop over one pre-tokenized piece.
    fn encode_piece(&self, piece: &str, out: &mut Vec<u32>) {
        if piece.is_empty() {
            return;
        }
        let mut symbols: Vec<String> = if self.is_gpt2_style {
            piece
                .as_bytes()
                .iter()
                .map(|&b| self.byte_to_unicode[b as usize].to_string())
                .collect()
        } else {
            piece.chars().map(|c| c.to_string()).collect()
        };

        // Fast path: if the whole piece is already a single vocab token, emit directly!
        if symbols.len() > 1 {
            let whole: String = symbols.concat();
            if let Some(&id) = self.token_to_id.get(&whole) {
                // Only shortcut when BPE wouldn't split it differently? Actually in Llama-3,
                // standard BPE merges bottom-up; run the merge loop for exact parity.
                let _ = id;
            }
        }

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
                for b in sym.as_bytes() {
                    let hex = format!("<0x{b:02X}>");
                    if let Some(&id) = self.token_to_id.get(&hex) {
                        out.push(id);
                    }
                }
            }
        }
    }

    /// Encode UTF-8 text into token IDs, handling `<|...|>` special tokens and exact byte-level BPE.
    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_bos && self.add_bos_default {
            out.push(self.bos_id);
        }
        if text.is_empty() {
            return out;
        }

        // Split around special tokens (`<|start_header_id|>`, `<start_of_turn>`, `<end_of_turn>`, etc.)
        let mut rest = text;
        let mut is_first_chunk = true;
        while !rest.is_empty() {
            let mut earliest: Option<(usize, usize, u32)> = None;
            if !self.special_tokens.is_empty() && (rest.contains('<') || rest.contains('[')) {
                for (st, id) in &self.special_tokens {
                    if let Some(pos) = rest.find(st.as_str()) {
                        if earliest.map_or(true, |(ep, _, _)| pos < ep) {
                            earliest = Some((pos, st.len(), *id));
                            if pos == 0 {
                                break;
                            }
                        }
                    }
                }
            }
            let (plain, special_after) = match earliest {
                Some((pos, len, id)) => (&rest[..pos], Some((len, id))),
                None => (rest, None),
            };

            if !plain.is_empty() {
                if self.is_gpt2_style {
                    for chunk in Self::pretokenize_gpt2(plain) {
                        self.encode_piece(chunk, &mut out);
                    }
                } else {
                    let normalized = if self.add_space_prefix && is_first_chunk {
                        format!("▁{}", plain.replace(' ', "▁"))
                    } else {
                        plain.replace(' ', "▁")
                    };
                    self.encode_piece(&normalized, &mut out);
                }
            }

            if let Some((len, id)) = special_after {
                out.push(id);
                rest = &rest[plain.len() + len..];
                is_first_chunk = false;
            } else {
                break;
            }
        }
        out
    }

    /// Decode a single token ID into UTF-8 text for live token-by-token streaming.
    pub fn decode_token(&self, id: u32) -> String {
        if id == self.bos_id || self.is_stop_token(id) {
            return String::new();
        }
        let Some(tok) = self.vocab.get(id as usize) else {
            return String::new();
        };
        if (tok.starts_with("<|") && tok.ends_with("|>"))
            || (tok.starts_with("<｜") && tok.ends_with("｜>"))
            || matches!(tok.as_str(), "<start_of_turn>" | "<end_of_turn>" | "<bos>" | "<eos>" | "<s>" | "</s>")
        {
            return String::new();
        }
        if tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
            if let Ok(b) = u8::from_str_radix(&tok[3..5], 16) {
                return String::from_utf8_lossy(&[b]).into_owned();
            }
        }
        if self.is_gpt2_style {
            let mut bytes = Vec::with_capacity(tok.len());
            for ch in tok.chars() {
                if let Some(&b) = self.unicode_to_byte.get(&ch) {
                    bytes.push(b);
                } else {
                    let mut buf = [0u8; 4];
                    bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
            String::from_utf8_lossy(&bytes).into_owned()
        } else {
            tok.replace('▁', " ")
        }
    }

    /// Decode a full sequence of token IDs back into UTF-8 text.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if id == self.bos_id || self.is_stop_token(id) {
                continue;
            }
            let Some(tok) = self.vocab.get(id as usize) else {
                continue;
            };
            if (tok.starts_with("<|") && tok.ends_with("|>"))
                || matches!(tok.as_str(), "<start_of_turn>" | "<end_of_turn>" | "<bos>" | "<eos>")
            {
                continue;
            }
            if tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
                if let Ok(b) = u8::from_str_radix(&tok[3..5], 16) {
                    bytes.push(b);
                    continue;
                }
            }
            if self.is_gpt2_style {
                for ch in tok.chars() {
                    if let Some(&b) = self.unicode_to_byte.get(&ch) {
                        bytes.push(b);
                    } else {
                        let mut buf = [0u8; 4];
                        bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
            } else {
                bytes.extend_from_slice(tok.replace('▁', " ").as_bytes());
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
        let text = "Tryte BitNet 1.58 ternary is fast\nline 2";
        let ids = tok.encode(text, true);
        assert_eq!(ids[0], tok.bos_id);
        assert!(ids.len() < text.len() * 3 / 4, "ids={ids:?}");
        let back = tok.decode(&ids);
        assert_eq!(back, text);
    }

    #[test]
    fn gpt2_special_tokens_split_cleanly() {
        let mut tok = BpeTokenizer::demo_bpe();
        let s_id = tok.vocab.len() as u32;
        tok.vocab.push("<|start_header_id|>".into());
        tok.token_to_id.insert("<|start_header_id|>".into(), s_id);
        tok.special_tokens.push(("<|start_header_id|>".into(), s_id));
        let e_id = tok.vocab.len() as u32;
        tok.vocab.push("<|eot_id|>".into());
        tok.token_to_id.insert("<|eot_id|>".into(), e_id);
        tok.special_tokens.push(("<|eot_id|>".into(), e_id));
        tok.eot_id = Some(e_id);

        let ids = tok.encode("<|start_header_id|>user<|eot_id|>", true);
        assert_eq!(ids[0], tok.bos_id);
        assert_eq!(ids[1], s_id);
        assert_eq!(*ids.last().unwrap(), e_id);
        assert!(tok.is_stop_token(e_id));
        assert_eq!(tok.decode(&ids), "user");
    }

    #[test]
    fn chatml_template_overrides_llama3_vocab_headers() {
        let mut tok = BpeTokenizer::demo_bpe();
        for s in ["<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>", "<|im_start|>", "<|im_end|>"] {
            let id = tok.vocab.len() as u32;
            tok.vocab.push(s.into());
            tok.token_to_id.insert(s.into(), id);
            tok.special_tokens.push((s.into(), id));
        }
        tok.prefer_chatml = true;
        tok.eot_id = tok.token_to_id.get("<|im_end|>").copied();
        let formatted = tok.format_chat_prompt("Sys", &[], "Hi");
        assert!(formatted.starts_with("<|im_start|>system\nSys<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"));
        assert!(!formatted.contains("<|start_header_id|>"));
    }
}
