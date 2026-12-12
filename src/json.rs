//! Minimal zero-dependency RFC-8259 JSON parser & serializer for the OpenAI-compatible
//! `bitnet-tryte serve` HTTP/SSE server (zero external crates!).

use std::fmt::Write as _;

#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        if let JsonValue::Object(entries) = self {
            for (k, v) in entries {
                if k == key {
                    return Some(v);
                }
            }
        }
        None
    }

    pub fn as_str(&self) -> Option<&str> {
        if let JsonValue::Str(s) = self { Some(s.as_str()) } else { None }
    }

    pub fn as_f64(&self) -> Option<f64> {
        if let JsonValue::Num(n) = self { Some(*n) } else { None }
    }

    pub fn as_bool(&self) -> Option<bool> {
        if let JsonValue::Bool(b) = self { Some(*b) } else { None }
    }

    pub fn as_array(&self) -> Option<&[JsonValue]> {
        if let JsonValue::Array(a) = self { Some(a.as_slice()) } else { None }
    }

    pub fn has_duplicate_keys(&self) -> bool {
        if let JsonValue::Object(entries) = self {
            for i in 0..entries.len() {
                for j in (i + 1)..entries.len() {
                    if entries[i].0 == entries[j].0 {
                        return true;
                    }
                }
            }
        }
        false
    }
}

/// Escape an arbitrary UTF-8 string into a JSON string literal (including surrounding quotes).
pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\x08' => out.push_str("\\b"),
            '\x0C' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

const MAX_JSON_DEPTH: usize = 64;

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> Parser<'a> {
    fn new(input: &'a str) -> Self {
        Self { bytes: input.as_bytes(), pos: 0, depth: 0 }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<JsonValue, String> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_object(),
            Some(b'[') => self.parse_array(),
            Some(b'"') => self.parse_string().map(JsonValue::Str),
            Some(b't') => self.expect_lit(b"true", JsonValue::Bool(true)),
            Some(b'f') => self.expect_lit(b"false", JsonValue::Bool(false)),
            Some(b'n') => self.expect_lit(b"null", JsonValue::Null),
            Some(b'-') | Some(b'0'..=b'9') => self.parse_number(),
            Some(c) => Err(format!("unexpected byte '{}' at offset {}", c as char, self.pos)),
            None => Err("unexpected EOF in JSON".into()),
        }
    }

    fn expect_lit(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue, String> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(format!("invalid JSON literal at offset {}", self.pos))
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.bytes.len() {
            return Err("truncated \\uXXXX escape".into());
        }
        let s = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
            .map_err(|_| "invalid utf8 in \\u escape".to_string())?;
        self.pos += 4;
        u16::from_str_radix(s, 16).map_err(|_| format!("invalid hex escape \\u{s}"))
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err(format!("expected '\"' at offset {}", self.pos));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                if self.pos >= self.bytes.len() {
                    return Err("unterminated escape".into());
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0C'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if self.bytes[self.pos..].starts_with(b"\\u") {
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if (0xDC00..=0xDFFF).contains(&low) {
                                    let cp = 0x10000
                                        + (((code as u32 - 0xD800) << 10)
                                            | (low as u32 - 0xDC00));
                                    if let Some(c) = char::from_u32(cp) {
                                        out.push(c);
                                    }
                                }
                            }
                        } else if let Some(c) = char::from_u32(code as u32) {
                            out.push(c);
                        }
                    }
                    other => return Err(format!("invalid escape \\{}", other as char)),
                }
            } else {
                // Fast-copy valid UTF-8 chunk up to next quote or backslash
                let start = self.pos;
                while self.pos < self.bytes.len()
                    && self.bytes[self.pos] != b'"'
                    && self.bytes[self.pos] != b'\\'
                {
                    self.pos += 1;
                }
                let chunk = std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|_| "invalid UTF-8 inside JSON string".to_string())?;
                out.push_str(chunk);
            }
        }
        Err("unterminated JSON string".into())
    }

    fn parse_number(&mut self) -> Result<JsonValue, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while let Some(b'0'..=b'9') = self.peek() {
            self.pos += 1;
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            while let Some(b'0'..=b'9') = self.peek() {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e') | Some(b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+') | Some(b'-')) {
                self.pos += 1;
            }
            while let Some(b'0'..=b'9') = self.peek() {
                self.pos += 1;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "invalid utf8 in number".to_string())?;
        let n: f64 = s.parse().map_err(|_| format!("invalid JSON number '{s}'"))?;
        Ok(JsonValue::Num(n))
    }

    fn parse_array(&mut self) -> Result<JsonValue, String> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err("JSON nesting too deep".into());
        }
        self.depth += 1;
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => return Err(format!("expected ',' or ']' at offset {}", self.pos)),
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue, String> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err("JSON nesting too deep".into());
        }
        self.depth += 1;
        self.pos += 1; // '{'
        let mut entries = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonValue::Object(entries));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("expected ':' at offset {}", self.pos));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            entries.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JsonValue::Object(entries));
                }
                _ => return Err(format!("expected ',' or '}}' at offset {}", self.pos)),
            }
        }
    }
}

pub fn parse_json(input: &str) -> Result<JsonValue, String> {
    let mut p = Parser::new(input);
    let val = p.parse_value()?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err(format!("trailing garbage at offset {}", p.pos));
    }
    Ok(val)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Container {
    Obj,
    Arr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Expect {
    RootObjOpen,
    ObjKeyOrEnd,
    ObjKey,
    ObjColon,
    Value,
    ArrValOrEnd,
    AfterValue,
    Done,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TokenMode {
    Normal,
    InString { is_key: bool, escaped: bool, unicode_rem: u8 },
    InNum { has_dot: bool, has_exp: bool, need_digit: bool, leading_zero: bool, exp_sign_ok: bool },
    InLit { target: &'static [u8], matched: usize },
}

/// Incremental RFC-8259 JSON object grammar state machine for constrained token sampling
/// (`response_format: { "type": "json_object" }`).
#[derive(Debug, Clone)]
pub struct JsonObjectState {
    stack: Vec<Container>,
    expect: Expect,
    mode: TokenMode,
    ws_run: u8,
}

impl Default for JsonObjectState {
    fn default() -> Self {
        Self::new()
    }
}

impl JsonObjectState {
    pub fn new() -> Self {
        Self {
            stack: Vec::with_capacity(8),
            expect: Expect::RootObjOpen,
            mode: TokenMode::Normal,
            ws_run: 0,
        }
    }

    #[inline]
    pub fn is_complete(&self) -> bool {
        self.mode == TokenMode::Normal && self.expect == Expect::Done && self.stack.is_empty()
    }

    fn feed_normal_byte(&mut self, b: u8) -> bool {
        if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
            // Allow normal pretty-printing whitespace while preventing infinite blank-line loops
            if self.ws_run >= 8 {
                return false;
            }
            self.ws_run += 1;
            return true;
        }
        self.ws_run = 0;
        match self.expect {
            Expect::RootObjOpen => {
                if b == b'{' {
                    self.stack.push(Container::Obj);
                    self.expect = Expect::ObjKeyOrEnd;
                    true
                } else {
                    false
                }
            }
            Expect::ObjKeyOrEnd => match b {
                b'}' => {
                    self.stack.pop();
                    self.expect = if self.stack.is_empty() { Expect::Done } else { Expect::AfterValue };
                    true
                }
                b'"' => {
                    self.mode = TokenMode::InString { is_key: true, escaped: false, unicode_rem: 0 };
                    true
                }
                _ => false,
            },
            Expect::ObjKey => {
                if b == b'"' {
                    self.mode = TokenMode::InString { is_key: true, escaped: false, unicode_rem: 0 };
                    true
                } else {
                    false
                }
            }
            Expect::ObjColon => {
                if b == b':' {
                    self.expect = Expect::Value;
                    true
                } else {
                    false
                }
            }
            Expect::Value | Expect::ArrValOrEnd => {
                if self.expect == Expect::ArrValOrEnd && b == b']' {
                    self.stack.pop();
                    self.expect = if self.stack.is_empty() { Expect::Done } else { Expect::AfterValue };
                    return true;
                }
                match b {
                    b'{' if self.stack.len() < 16 => {
                        self.stack.push(Container::Obj);
                        self.expect = Expect::ObjKeyOrEnd;
                        true
                    }
                    b'[' if self.stack.len() < 16 => {
                        self.stack.push(Container::Arr);
                        self.expect = Expect::ArrValOrEnd;
                        true
                    }
                    b'"' => {
                        self.mode = TokenMode::InString { is_key: false, escaped: false, unicode_rem: 0 };
                        true
                    }
                    b'-' => {
                        self.mode = TokenMode::InNum {
                            has_dot: false,
                            has_exp: false,
                            need_digit: true,
                            leading_zero: false,
                            exp_sign_ok: false,
                        };
                        true
                    }
                    b'0' => {
                        self.mode = TokenMode::InNum {
                            has_dot: false,
                            has_exp: false,
                            need_digit: false,
                            leading_zero: true,
                            exp_sign_ok: false,
                        };
                        true
                    }
                    b'1'..=b'9' => {
                        self.mode = TokenMode::InNum {
                            has_dot: false,
                            has_exp: false,
                            need_digit: false,
                            leading_zero: false,
                            exp_sign_ok: false,
                        };
                        true
                    }
                    b't' => {
                        self.mode = TokenMode::InLit { target: b"true", matched: 1 };
                        true
                    }
                    b'f' => {
                        self.mode = TokenMode::InLit { target: b"false", matched: 1 };
                        true
                    }
                    b'n' => {
                        self.mode = TokenMode::InLit { target: b"null", matched: 1 };
                        true
                    }
                    _ => false,
                }
            }
            Expect::AfterValue => match b {
                b',' => match self.stack.last() {
                    Some(Container::Obj) => {
                        self.expect = Expect::ObjKey;
                        true
                    }
                    Some(Container::Arr) => {
                        self.expect = Expect::Value;
                        true
                    }
                    None => false,
                },
                b'}' if self.stack.last() == Some(&Container::Obj) => {
                    self.stack.pop();
                    self.expect = if self.stack.is_empty() { Expect::Done } else { Expect::AfterValue };
                    true
                }
                b']' if self.stack.last() == Some(&Container::Arr) => {
                    self.stack.pop();
                    self.expect = if self.stack.is_empty() { Expect::Done } else { Expect::AfterValue };
                    true
                }
                _ => false,
            },
            Expect::Done => false,
        }
    }

    fn feed_byte(&mut self, b: u8) -> bool {
        match self.mode {
            TokenMode::Normal => self.feed_normal_byte(b),
            TokenMode::InString { is_key, escaped, unicode_rem } => {
                self.ws_run = 0;
                if unicode_rem > 0 {
                    if b.is_ascii_hexdigit() {
                        self.mode = TokenMode::InString { is_key, escaped: false, unicode_rem: unicode_rem - 1 };
                        true
                    } else {
                        false
                    }
                } else if escaped {
                    match b {
                        b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                            self.mode = TokenMode::InString { is_key, escaped: false, unicode_rem: 0 };
                            true
                        }
                        b'u' => {
                            self.mode = TokenMode::InString { is_key, escaped: false, unicode_rem: 4 };
                            true
                        }
                        _ => false,
                    }
                } else if b == b'"' {
                    self.mode = TokenMode::Normal;
                    self.expect = if is_key { Expect::ObjColon } else { Expect::AfterValue };
                    true
                } else if b == b'\\' {
                    self.mode = TokenMode::InString { is_key, escaped: true, unicode_rem: 0 };
                    true
                } else {
                    b >= 0x20
                }
            }
            TokenMode::InNum { has_dot, has_exp, need_digit, leading_zero, exp_sign_ok } => {
                self.ws_run = 0;
                if b.is_ascii_digit() {
                    if leading_zero && !has_dot && !has_exp {
                        return false;
                    }
                    let lz = need_digit && !has_dot && !has_exp && b == b'0';
                    self.mode = TokenMode::InNum {
                        has_dot,
                        has_exp,
                        need_digit: false,
                        leading_zero: lz,
                        exp_sign_ok: false,
                    };
                    true
                } else if b == b'.' && !has_dot && !has_exp && !need_digit {
                    self.mode = TokenMode::InNum {
                        has_dot: true,
                        has_exp: false,
                        need_digit: true,
                        leading_zero: false,
                        exp_sign_ok: false,
                    };
                    true
                } else if (b == b'e' || b == b'E') && !has_exp && !need_digit {
                    self.mode = TokenMode::InNum {
                        has_dot,
                        has_exp: true,
                        need_digit: true,
                        leading_zero: false,
                        exp_sign_ok: true,
                    };
                    true
                } else if (b == b'+' || b == b'-') && exp_sign_ok {
                    self.mode = TokenMode::InNum {
                        has_dot,
                        has_exp,
                        need_digit: true,
                        leading_zero: false,
                        exp_sign_ok: false,
                    };
                    true
                } else if !need_digit {
                    self.mode = TokenMode::Normal;
                    self.expect = Expect::AfterValue;
                    self.feed_normal_byte(b)
                } else {
                    false
                }
            }
            TokenMode::InLit { target, matched } => {
                self.ws_run = 0;
                if b == target[matched] {
                    if matched + 1 == target.len() {
                        self.mode = TokenMode::Normal;
                        self.expect = Expect::AfterValue;
                    } else {
                        self.mode = TokenMode::InLit { target, matched: matched + 1 };
                    }
                    true
                } else {
                    false
                }
            }
        }
    }

    /// Test whether appending `chunk` preserves a valid RFC-8259 JSON object prefix,
    /// returning the updated state if valid.
    pub fn try_advance(&self, chunk: &[u8]) -> Option<Self> {
        if chunk.is_empty() {
            return None;
        }
        let mut next = self.clone();
        for &b in chunk {
            if !next.feed_byte(b) {
                return None;
            }
        }
        Some(next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_parse_openai_chat_request_and_escape_roundtrip() {
        let req = r#"{
            "model": "bitnet-b1.58-2B-4T",
            "stream": true,
            "temperature": 0.65,
            "max_tokens": 128,
            "stop": ["<|eot_id|>", "\nUser:"],
            "messages": [
                {"role": "system", "content": "Be concise.\nUse \"ternary\"."},
                {"role": "user", "content": "Hi \u03c6 \uD83D\uDE80"}
            ]
        }"#;
        let v = parse_json(req).unwrap();
        assert_eq!(v.get("model").and_then(|x| x.as_str()), Some("bitnet-b1.58-2B-4T"));
        assert_eq!(v.get("stream").and_then(|x| x.as_bool()), Some(true));
        assert!((v.get("temperature").and_then(|x| x.as_f64()).unwrap() - 0.65).abs() < 1e-9);
        let msgs = v.get("messages").and_then(|x| x.as_array()).unwrap();
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].get("content").and_then(|x| x.as_str()), Some("Be concise.\nUse \"ternary\"."));
        assert_eq!(msgs[1].get("content").and_then(|x| x.as_str()), Some("Hi φ 🚀"));

        let s = "Line1\n\"quoted\"\\tab\tφ";
        let esc = json_escape(s);
        let reparsed = parse_json(&esc).unwrap();
        assert_eq!(reparsed.as_str(), Some(s));
    }

    #[test]
    fn json_object_grammar_state_machine_accepts_valid_and_rejects_invalid() {
        let mut st = JsonObjectState::new();
        assert!(st.try_advance(b"Sure! ").is_none());
        assert!(st.try_advance(b"[1, 2]").is_none());
        for tok in [
            b"{\"" as &[u8],
            b"answer",
            b"\": ",
            b"42.5, ",
            b"\"ok\": true, ",
            b"\"items\": [\"a\\nb\", null, -3e+2]",
            b"}",
        ] {
            st = st.try_advance(tok).expect("valid JSON token rejected");
        }
        assert!(st.is_complete());
        assert!(st.try_advance(b"extra").is_none());

        // Reject raw unescaped newline inside string and trailing comma
        let s1 = JsonObjectState::new().try_advance(b"{\"k\":\"hi").unwrap();
        assert!(s1.try_advance(b"\n").is_none());
        let s2 = JsonObjectState::new().try_advance(b"{\"k\":1,").unwrap();
        assert!(s2.try_advance(b"}").is_none());
    }
}
