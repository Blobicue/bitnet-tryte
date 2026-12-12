//! Zero-dependency pure-Rust Multimodal Vision (`VLM` / `mmproj`), PNG/BMP/PPM image decoder,
//! RFC 1950/1951 Zlib+DEFLATE inflator, and PDF text extractor (`0` external crates).
//!
//! Compiles on BOTH native targets (`aarch64`, `x86_64`) and `wasm32-unknown-unknown`!

use crate::gguf::{GgufFile, GgufValue};
use crate::tmac::{LinearLayer, TmacPool};
use crate::tokenizer::BpeTokenizer;
use std::io;
use std::path::Path;

// ============================================================================
// 1. Pure-Rust RFC 1951 DEFLATE & RFC 1950 Zlib Inflator (0 crates)
// ============================================================================

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u32,
    bit_cnt: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, byte_pos: 0, bit_buf: 0, bit_cnt: 0 }
    }

    #[inline]
    fn ensure(&mut self, n: u32) -> Result<(), String> {
        while self.bit_cnt < n {
            if self.byte_pos >= self.data.len() {
                return Err("unexpected EOF in DEFLATE stream".into());
            }
            self.bit_buf |= (self.data[self.byte_pos] as u32) << self.bit_cnt;
            self.byte_pos += 1;
            self.bit_cnt += 8;
        }
        Ok(())
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        self.ensure(n)?;
        let v = self.bit_buf & ((1u32 << n) - 1);
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        Ok(v)
    }

    fn align_byte(&mut self) {
        let drop = self.bit_cnt & 7;
        self.bit_buf >>= drop;
        self.bit_cnt -= drop;
    }

    fn read_u16_aligned(&mut self) -> Result<u16, String> {
        self.align_byte();
        let lo = self.read_bits(8)?;
        let hi = self.read_bits(8)?;
        Ok((lo | (hi << 8)) as u16)
    }
}

struct HuffTable {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffTable {
    fn from_lengths(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0u16; 16];
        for &len in lengths {
            if len > 15 {
                return Err("invalid Huffman code length > 15".into());
            }
            if len > 0 {
                counts[len as usize] += 1;
            }
        }
        let mut offs = [0u16; 16];
        let mut sum = 0u16;
        for bits in 1..=15 {
            offs[bits] = sum;
            sum = sum.checked_add(counts[bits]).ok_or("Huffman table overflow")?;
        }
        let mut symbols = vec![0u16; sum as usize];
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let idx = offs[len as usize] as usize;
                symbols[idx] = sym as u16;
                offs[len as usize] += 1;
            }
        }
        Ok(Self { counts, symbols })
    }

    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16, String> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for bits in 1..=15 {
            code |= br.read_bits(1)? as i32;
            let count = self.counts[bits] as i32;
            if code - count < first {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("invalid Huffman symbol in DEFLATE stream".into())
    }
}

const LEN_BASE: [usize; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [u32; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [usize; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u32; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
const CL_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

fn decode_huffman_block(
    br: &mut BitReader<'_>,
    lit_tbl: &HuffTable,
    dist_tbl: &HuffTable,
    out: &mut Vec<u8>,
    max_out: usize,
) -> Result<(), String> {
    loop {
        let sym = lit_tbl.decode(br)?;
        if sym < 256 {
            if out.len() >= max_out {
                return Err("DEFLATE output exceeded safety cap".into());
            }
            out.push(sym as u8);
        } else if sym == 256 {
            break;
        } else {
            let li = (sym as usize).saturating_sub(257);
            if li >= 29 {
                return Err(format!("invalid DEFLATE length symbol {sym}"));
            }
            let len = LEN_BASE[li] + br.read_bits(LEN_EXTRA[li])? as usize;
            let di = dist_tbl.decode(br)? as usize;
            if di >= 30 {
                return Err(format!("invalid DEFLATE distance symbol {di}"));
            }
            let dist = DIST_BASE[di] + br.read_bits(DIST_EXTRA[di])? as usize;
            if dist == 0 || dist > out.len() {
                return Err("invalid DEFLATE back-reference distance".into());
            }
            if out.len() + len > max_out {
                return Err("DEFLATE output exceeded safety cap".into());
            }
            for _ in 0..len {
                let b = out[out.len() - dist];
                out.push(b);
            }
        }
    }
    Ok(())
}

/// Decompress a raw RFC 1951 DEFLATE stream (`0` external crates).
pub fn inflate_raw(data: &[u8]) -> Result<Vec<u8>, String> {
    const MAX_OUT: usize = 64 * 1024 * 1024;
    let mut br = BitReader::new(data);
    let mut out = Vec::new();

    let fixed_lit = {
        let mut lens = [0u8; 288];
        for x in &mut lens[0..144] { *x = 8; }
        for x in &mut lens[144..256] { *x = 9; }
        for x in &mut lens[256..280] { *x = 7; }
        for x in &mut lens[280..288] { *x = 8; }
        HuffTable::from_lengths(&lens)?
    };
    let fixed_dist = HuffTable::from_lengths(&[5u8; 32])?;

    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                let len = br.read_u16_aligned()? as usize;
                let nlen = br.read_u16_aligned()?;
                if (len as u16) != !nlen {
                    return Err("DEFLATE stored block length mismatch".into());
                }
                if out.len() + len > MAX_OUT {
                    return Err("DEFLATE output exceeded safety cap".into());
                }
                for _ in 0..len {
                    out.push(br.read_bits(8)? as u8);
                }
            }
            1 => {
                decode_huffman_block(&mut br, &fixed_lit, &fixed_dist, &mut out, MAX_OUT)?;
            }
            2 => {
                let hlit = br.read_bits(5)? as usize + 257;
                let hdist = br.read_bits(5)? as usize + 1;
                let hclen = br.read_bits(4)? as usize + 4;
                let mut cl_lens = [0u8; 19];
                for i in 0..hclen {
                    cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8;
                }
                let cl_tbl = HuffTable::from_lengths(&cl_lens)?;
                let mut all_lens = Vec::with_capacity(hlit + hdist);
                while all_lens.len() < hlit + hdist {
                    let s = cl_tbl.decode(&mut br)?;
                    if s < 16 {
                        all_lens.push(s as u8);
                    } else if s == 16 {
                        let prev = *all_lens.last().ok_or("DEFLATE repeat with empty prev")?;
                        let rep = br.read_bits(2)? as usize + 3;
                        for _ in 0..rep {
                            all_lens.push(prev);
                        }
                    } else if s == 17 {
                        let rep = br.read_bits(3)? as usize + 3;
                        for _ in 0..rep {
                            all_lens.push(0);
                        }
                    } else if s == 18 {
                        let rep = br.read_bits(7)? as usize + 11;
                        for _ in 0..rep {
                            all_lens.push(0);
                        }
                    } else {
                        return Err("invalid code-length symbol".into());
                    }
                }
                if all_lens.len() > hlit + hdist {
                    all_lens.truncate(hlit + hdist);
                }
                let lit_tbl = HuffTable::from_lengths(&all_lens[..hlit])?;
                let dist_tbl = HuffTable::from_lengths(&all_lens[hlit..])?;
                decode_huffman_block(&mut br, &lit_tbl, &dist_tbl, &mut out, MAX_OUT)?;
            }
            _ => return Err("invalid DEFLATE block type 3".into()),
        }
        if bfinal != 0 {
            break;
        }
    }
    Ok(out)
}

/// Decompress an RFC 1950 zlib-wrapped DEFLATE stream (used by PNG `IDAT` and PDF `/FlateDecode`).
pub fn inflate_zlib(data: &[u8]) -> Result<Vec<u8>, String> {
    if data.len() < 6 {
        return Err("zlib stream too short".into());
    }
    let cmf = data[0];
    let flg = data[1];
    if (cmf & 0x0F) != 8 {
        return Err(format!("unsupported zlib compression method {}", cmf & 0x0F));
    }
    if (((cmf as u16) << 8) | (flg as u16)) % 31 != 0 {
        return Err("invalid zlib header checksum".into());
    }
    let mut start = 2usize;
    if (flg & 0x20) != 0 {
        start += 4; // FDICT
    }
    if start >= data.len() {
        return Err("truncated zlib header".into());
    }
    inflate_raw(&data[start..])
}

// ============================================================================
// 2. Pure-Rust PNG, BMP & PPM Image Decoder + Bilinear Resizer (0 crates)
// ============================================================================

/// Packed 8-bit sRGB image (`data.len() == width * height * 3`, row-major RGB).
#[derive(Clone, Debug)]
pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let (a, b, c) = (a as i32, b as i32, c as i32);
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

impl RgbImage {
    pub fn from_rgb_bytes(width: usize, height: usize, rgb: Vec<u8>) -> Result<Self, String> {
        if width == 0 || height == 0 || rgb.len() != width * height * 3 {
            return Err("invalid RGB buffer dimensions".into());
        }
        Ok(Self { width, height, data: rgb })
    }

    pub fn load_file(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        Self::decode_bytes(&bytes)
    }

    /// Decode PNG, Baseline JPEG, BMP (24/32-bit), or PPM (`P6`/`P3`) from raw bytes (`0` crates).
    pub fn decode_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() >= 8 && &bytes[0..8] == b"\x89PNG\r\n\x1a\n" {
            Self::decode_png(bytes)
        } else if bytes.len() >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 {
            Self::decode_jpeg(bytes)
        } else if bytes.len() >= 54 && &bytes[0..2] == b"BM" {
            Self::decode_bmp(bytes)
        } else if bytes.len() >= 3 && (&bytes[0..2] == b"P6" || &bytes[0..2] == b"P3") {
            Self::decode_ppm(bytes)
        } else {
            Err("unsupported image format (supported natively: JPEG, PNG, BMP, PPM)".into())
        }
    }

    /// Pure-Rust zero-crate Baseline DCT JPEG (`SOF0`) decoder (YCbCr 4:4:4, 4:2:2, 4:2:0 & Grayscale).
    fn decode_jpeg(bytes: &[u8]) -> Result<Self, String> {
        const ZIGZAG: [usize; 64] = [
            0, 1, 8, 16, 9, 2, 3, 10,
            17, 24, 32, 25, 18, 11, 4, 5,
            12, 19, 26, 33, 40, 48, 41, 34,
            27, 20, 13, 6, 7, 14, 21, 28,
            35, 42, 49, 56, 57, 50, 43, 36,
            29, 22, 15, 23, 30, 37, 44, 51,
            58, 59, 52, 45, 38, 31, 39, 46,
            53, 60, 61, 54, 47, 55, 62, 63,
        ];

        #[derive(Clone, Default)]
        struct JpegHuff {
            symbols: Vec<u8>,
            max_code: [i32; 16],
            val_offset: [i32; 16],
            valid: bool,
        }
        impl JpegHuff {
            fn build(counts: [u8; 16], symbols: Vec<u8>) -> Self {
                let mut max_code = [-1i32; 16];
                let mut val_offset = [0i32; 16];
                let mut code = 0i32;
                let mut idx = 0i32;
                for i in 0..16 {
                    let cnt = counts[i] as i32;
                    if cnt > 0 {
                        val_offset[i] = idx - code;
                        idx += cnt;
                        code += cnt;
                        max_code[i] = code - 1;
                    }
                    code <<= 1;
                }
                Self { symbols, max_code, val_offset, valid: true }
            }
        }

        #[derive(Clone, Copy, Default)]
        struct Comp {
            id: u8,
            h_samp: usize,
            v_samp: usize,
            qt_id: usize,
            dc_id: usize,
            ac_id: usize,
            dc_pred: i32,
        }

        let mut qtables = [[1u16; 64]; 4];
        let mut dc_huff: [JpegHuff; 4] = Default::default();
        let mut ac_huff: [JpegHuff; 4] = Default::default();
        let mut width = 0usize;
        let mut height = 0usize;
        let mut comps: Vec<Comp> = Vec::new();
        let mut restart_interval = 0usize;
        let mut pos = 2usize;

        while pos + 1 < bytes.len() {
            if bytes[pos] != 0xFF {
                pos += 1;
                continue;
            }
            while pos < bytes.len() && bytes[pos] == 0xFF {
                pos += 1;
            }
            if pos >= bytes.len() {
                break;
            }
            let marker = bytes[pos];
            pos += 1;
            if marker == 0xD9 {
                break; // EOI
            }
            if marker == 0x00 || (0xD0..=0xD7).contains(&marker) || marker == 0x01 {
                continue;
            }
            if pos + 2 > bytes.len() {
                return Err("truncated JPEG marker length".into());
            }
            let seg_len = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
            if seg_len < 2 || pos + seg_len > bytes.len() {
                return Err("invalid JPEG segment length".into());
            }
            let seg = &bytes[pos + 2..pos + seg_len];
            pos += seg_len;

            match marker {
                0xDB => {
                    // DQT
                    let mut p = 0;
                    while p < seg.len() {
                        let pq_tq = seg[p];
                        p += 1;
                        let prec = pq_tq >> 4;
                        let tq = (pq_tq & 0x0F) as usize;
                        if tq >= 4 {
                            return Err("invalid JPEG DQT id".into());
                        }
                        if prec == 0 {
                            if p + 64 > seg.len() { return Err("truncated DQT".into()); }
                            for i in 0..64 {
                                qtables[tq][i] = seg[p + i] as u16;
                            }
                            p += 64;
                        } else {
                            if p + 128 > seg.len() { return Err("truncated 16-bit DQT".into()); }
                            for i in 0..64 {
                                qtables[tq][i] = u16::from_be_bytes([seg[p + i * 2], seg[p + i * 2 + 1]]);
                            }
                            p += 128;
                        }
                    }
                }
                0xC4 => {
                    // DHT
                    let mut p = 0;
                    while p < seg.len() {
                        let tc_th = seg[p];
                        p += 1;
                        let tc = tc_th >> 4;
                        let th = (tc_th & 0x0F) as usize;
                        if th >= 4 || p + 16 > seg.len() {
                            return Err("invalid JPEG DHT".into());
                        }
                        let mut counts = [0u8; 16];
                        counts.copy_from_slice(&seg[p..p + 16]);
                        p += 16;
                        let total: usize = counts.iter().map(|&c| c as usize).sum();
                        if p + total > seg.len() {
                            return Err("truncated JPEG DHT symbols".into());
                        }
                        let tbl = JpegHuff::build(counts, seg[p..p + total].to_vec());
                        p += total;
                        if tc == 0 { dc_huff[th] = tbl; } else { ac_huff[th] = tbl; }
                    }
                }
                0xDD => {
                    if seg.len() >= 2 {
                        restart_interval = u16::from_be_bytes([seg[0], seg[1]]) as usize;
                    }
                }
                0xC0 | 0xC1 => {
                    // SOF0 Baseline DCT (and SOF1 Extended Sequential)
                    if seg.len() < 6 { return Err("truncated JPEG SOF".into()); }
                    let prec = seg[0];
                    if prec != 8 { return Err(format!("JPEG {prec}-bit precision unsupported")); }
                    height = u16::from_be_bytes([seg[1], seg[2]]) as usize;
                    width = u16::from_be_bytes([seg[3], seg[4]]) as usize;
                    let ncomp = seg[5] as usize;
                    if (ncomp != 1 && ncomp != 3) || seg.len() < 6 + ncomp * 3 {
                        return Err(format!("unsupported JPEG component count {ncomp}"));
                    }
                    comps.clear();
                    for c in 0..ncomp {
                        let id = seg[6 + c * 3];
                        let hv = seg[6 + c * 3 + 1];
                        let qt_id = (seg[6 + c * 3 + 2] as usize).min(3);
                        comps.push(Comp {
                            id,
                            h_samp: ((hv >> 4) as usize).max(1),
                            v_samp: ((hv & 0x0F) as usize).max(1),
                            qt_id,
                            dc_id: 0,
                            ac_id: 0,
                            dc_pred: 0,
                        });
                    }
                }
                0xC2 => return Err("progressive JPEG (SOF2) not supported natively (convert to baseline JPEG or PNG)".into()),
                0xDA => {
                    // SOS -> decode scan!
                    if width == 0 || height == 0 || comps.is_empty() {
                        return Err("JPEG SOS before SOF0".into());
                    }
                    let ns = seg[0] as usize;
                    if seg.len() < 1 + ns * 2 {
                        return Err("truncated JPEG SOS".into());
                    }
                    for i in 0..ns {
                        let cid = seg[1 + i * 2];
                        let td_ta = seg[2 + i * 2];
                        if let Some(c) = comps.iter_mut().find(|x| x.id == cid) {
                            c.dc_id = ((td_ta >> 4) as usize).min(3);
                            c.ac_id = ((td_ta & 0x0F) as usize).min(3);
                        }
                    }

                    struct JpegBits<'a> {
                        data: &'a [u8],
                        pos: usize,
                        buf: u32,
                        cnt: i32,
                    }
                    impl<'a> JpegBits<'a> {
                        fn fill(&mut self, n: i32) {
                            while self.cnt < n {
                                let b = if self.pos < self.data.len() {
                                    let v = self.data[self.pos];
                                    self.pos += 1;
                                    if v == 0xFF {
                                        if self.pos < self.data.len() && self.data[self.pos] == 0x00 {
                                            self.pos += 1;
                                            0xFF
                                        } else {
                                            // Marker encountered — rewind and pad with zeros
                                            self.pos = self.pos.saturating_sub(1);
                                            0x00
                                        }
                                    } else {
                                        v
                                    }
                                } else {
                                    0
                                };
                                self.buf = (self.buf << 8) | (b as u32);
                                self.cnt += 8;
                            }
                        }
                        fn read_bits(&mut self, n: i32) -> i32 {
                            if n == 0 { return 0; }
                            self.fill(n);
                            self.cnt -= n;
                            ((self.buf >> self.cnt) & ((1u32 << n) - 1)) as i32
                        }
                        fn decode_huff(&mut self, h: &JpegHuff) -> Result<u8, String> {
                            if !h.valid { return Err("missing JPEG Huffman table".into()); }
                            let mut code = 0i32;
                            for i in 0..16 {
                                code = (code << 1) | self.read_bits(1);
                                if h.max_code[i] >= 0 && code <= h.max_code[i] {
                                    let idx = (code + h.val_offset[i]) as usize;
                                    return h.symbols.get(idx).copied().ok_or_else(|| "JPEG huff idx OOB".into());
                                }
                            }
                            Err("invalid JPEG Huffman code".into())
                        }
                        fn extend(val: i32, bits: i32) -> i32 {
                            if bits == 0 { return 0; }
                            let half = 1 << (bits - 1);
                            if val < half { val - ((1 << bits) - 1) } else { val }
                        }
                        fn skip_restart(&mut self) {
                            self.buf = 0;
                            self.cnt = 0;
                            while self.pos + 1 < self.data.len() {
                                if self.data[self.pos] == 0xFF && (0xD0..=0xD7).contains(&self.data[self.pos + 1]) {
                                    self.pos += 2;
                                    break;
                                }
                                if self.data[self.pos] != 0xFF {
                                    break;
                                }
                                self.pos += 1;
                            }
                        }
                    }

                    // Precompute 8x8 cosine table for exact separable IDCT
                    let mut cos_tbl = [[0.0f32; 8]; 8];
                    for u in 0..8 {
                        let cu = if u == 0 { std::f32::consts::FRAC_1_SQRT_2 } else { 1.0 };
                        for x in 0..8 {
                            cos_tbl[u][x] = 0.5 * cu * (((2 * x + 1) * u) as f32 * std::f32::consts::PI / 16.0).cos();
                        }
                    }
                    let idct_8x8 = |coeff: &[f32; 64], out: &mut [f32; 64]| {
                        let mut tmp = [0.0f32; 64];
                        for y in 0..8 {
                            for x in 0..8 {
                                let mut s = 0.0f32;
                                for u in 0..8 {
                                    s += coeff[y * 8 + u] * cos_tbl[u][x];
                                }
                                tmp[y * 8 + x] = s;
                            }
                        }
                        for x in 0..8 {
                            for y in 0..8 {
                                let mut s = 0.0f32;
                                for v in 0..8 {
                                    s += tmp[v * 8 + x] * cos_tbl[v][y];
                                }
                                out[y * 8 + x] = (s + 128.0).clamp(0.0, 255.0);
                            }
                        }
                    };

                    let max_h = comps.iter().map(|c| c.h_samp).max().unwrap_or(1);
                    let max_v = comps.iter().map(|c| c.v_samp).max().unwrap_or(1);
                    let mcu_w = max_h * 8;
                    let mcu_h = max_v * 8;
                    let mcu_cols = width.div_ceil(mcu_w);
                    let mcu_rows = height.div_ceil(mcu_h);

                    let mut jb = JpegBits { data: bytes, pos, buf: 0, cnt: 0 };
                    let mut rgb = vec![0u8; width * height * 3];
                    let mut mcu_count = 0usize;

                    for my in 0..mcu_rows {
                        for mx in 0..mcu_cols {
                            if restart_interval > 0 && mcu_count > 0 && (mcu_count % restart_interval) == 0 {
                                jb.skip_restart();
                                for c in &mut comps {
                                    c.dc_pred = 0;
                                }
                            }
                            let mut comp_planes: Vec<Vec<f32>> = Vec::with_capacity(comps.len());
                            for ci in 0..comps.len() {
                                let hs = comps[ci].h_samp;
                                let vs = comps[ci].v_samp;
                                let qt = &qtables[comps[ci].qt_id];
                                let mut plane = vec![128.0f32; hs * 8 * vs * 8];
                                for by in 0..vs {
                                    for bx in 0..hs {
                                        let mut zz = [0i32; 64];
                                        let dc_len = jb.decode_huff(&dc_huff[comps[ci].dc_id])? as i32;
                                        let diff = JpegBits::extend(jb.read_bits(dc_len), dc_len);
                                        comps[ci].dc_pred += diff;
                                        zz[0] = comps[ci].dc_pred;

                                        let mut k = 1usize;
                                        while k < 64 {
                                            let rs = jb.decode_huff(&ac_huff[comps[ci].ac_id])?;
                                            if rs == 0x00 {
                                                break; // EOB
                                            }
                                            let run = (rs >> 4) as usize;
                                            let size = (rs & 0x0F) as i32;
                                            if rs == 0xF0 {
                                                k += 16;
                                                continue;
                                            }
                                            k += run;
                                            if k >= 64 {
                                                break;
                                            }
                                            zz[k] = JpegBits::extend(jb.read_bits(size), size);
                                            k += 1;
                                        }
                                        let mut deq = [0.0f32; 64];
                                        for i in 0..64 {
                                            deq[ZIGZAG[i]] = (zz[i] * (qt[i] as i32)) as f32;
                                        }
                                        let mut block = [0.0f32; 64];
                                        idct_8x8(&deq, &mut block);
                                        for py in 0..8 {
                                            let dst_off = (by * 8 + py) * (hs * 8) + bx * 8;
                                            plane[dst_off..dst_off + 8].copy_from_slice(&block[py * 8..py * 8 + 8]);
                                        }
                                    }
                                }
                                comp_planes.push(plane);
                            }

                            // Write MCU pixels into output RGB
                            for dy in 0..mcu_h {
                                let y = my * mcu_h + dy;
                                if y >= height { continue; }
                                for dx in 0..mcu_w {
                                    let x = mx * mcu_w + dx;
                                    if x >= width { continue; }
                                    let o = (y * width + x) * 3;
                                    if comps.len() == 1 {
                                        let v = comp_planes[0][dy * (comps[0].h_samp * 8) + dx].round().clamp(0.0, 255.0) as u8;
                                        rgb[o] = v; rgb[o + 1] = v; rgb[o + 2] = v;
                                    } else {
                                        let sample = |ci: usize| -> f32 {
                                            let hs = comps[ci].h_samp;
                                            let vs = comps[ci].v_samp;
                                            let sx = (dx * hs) / max_h;
                                            let sy = (dy * vs) / max_v;
                                            comp_planes[ci][sy * (hs * 8) + sx]
                                        };
                                        let yv = sample(0);
                                        let cb = sample(1) - 128.0;
                                        let cr = sample(2) - 128.0;
                                        rgb[o] = (yv + 1.402 * cr).round().clamp(0.0, 255.0) as u8;
                                        rgb[o + 1] = (yv - 0.344_136 * cb - 0.714_136 * cr).round().clamp(0.0, 255.0) as u8;
                                        rgb[o + 2] = (yv + 1.772 * cb).round().clamp(0.0, 255.0) as u8;
                                    }
                                }
                            }
                            mcu_count += 1;
                        }
                    }
                    return Ok(Self { width, height, data: rgb });
                }
                _ => {}
            }
        }
        Err("JPEG missing SOS scan data".into())
    }

    fn decode_png(bytes: &[u8]) -> Result<Self, String> {
        let mut pos = 8usize;
        let mut width = 0usize;
        let mut height = 0usize;
        let mut bit_depth = 0u8;
        let mut color_type = 0u8;
        let mut interlace = 0u8;
        let mut palette: Vec<[u8; 3]> = Vec::new();
        let mut idat = Vec::new();

        while pos + 12 <= bytes.len() {
            let len = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]) as usize;
            let ctype = &bytes[pos + 4..pos + 8];
            let data_start = pos + 8;
            let data_end = data_start + len;
            if data_end + 4 > bytes.len() {
                break;
            }
            let chunk = &bytes[data_start..data_end];
            match ctype {
                b"IHDR" if chunk.len() >= 13 => {
                    width = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as usize;
                    height = u32::from_be_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]) as usize;
                    bit_depth = chunk[8];
                    color_type = chunk[9];
                    interlace = chunk[12];
                }
                b"PLTE" => {
                    for rgb in chunk.chunks_exact(3) {
                        palette.push([rgb[0], rgb[1], rgb[2]]);
                    }
                }
                b"IDAT" => idat.extend_from_slice(chunk),
                b"IEND" => break,
                _ => {}
            }
            pos = data_end + 4;
        }
        if width == 0 || height == 0 {
            return Err("PNG missing IHDR".into());
        }
        if bit_depth != 8 {
            return Err(format!("PNG bit_depth={bit_depth} unsupported (only 8-bit supported)"));
        }
        if interlace != 0 {
            return Err("interlaced Adam7 PNG not supported".into());
        }
        let bpp = match color_type {
            0 => 1usize, // Grayscale
            2 => 3usize, // RGB
            3 => 1usize, // Indexed palette
            4 => 2usize, // Grayscale + Alpha
            6 => 4usize, // RGBA
            _ => return Err(format!("unsupported PNG color_type {color_type}")),
        };
        let raw = inflate_zlib(&idat)?;
        let stride = width * bpp;
        if raw.len() < height * (1 + stride) {
            return Err("PNG decompressed IDAT truncated".into());
        }

        let mut prev = vec![0u8; stride];
        let mut cur = vec![0u8; stride];
        let mut rgb = Vec::with_capacity(width * height * 3);
        for y in 0..height {
            let row = &raw[y * (1 + stride)..(y + 1) * (1 + stride)];
            let filter = row[0];
            let src = &row[1..];
            for i in 0..stride {
                let left = if i >= bpp { cur[i - bpp] } else { 0 };
                let up = prev[i];
                let ul = if i >= bpp { prev[i - bpp] } else { 0 };
                cur[i] = match filter {
                    0 => src[i],
                    1 => src[i].wrapping_add(left),
                    2 => src[i].wrapping_add(up),
                    3 => src[i].wrapping_add((((left as u16) + (up as u16)) >> 1) as u8),
                    4 => src[i].wrapping_add(paeth_predictor(left, up, ul)),
                    _ => return Err(format!("invalid PNG filter type {filter}")),
                };
            }
            match color_type {
                0 => {
                    for &g in &cur {
                        rgb.extend_from_slice(&[g, g, g]);
                    }
                }
                2 => rgb.extend_from_slice(&cur),
                3 => {
                    for &idx in &cur {
                        let p = palette.get(idx as usize).copied().unwrap_or([0, 0, 0]);
                        rgb.extend_from_slice(&p);
                    }
                }
                4 => {
                    for px in cur.chunks_exact(2) {
                        rgb.extend_from_slice(&[px[0], px[0], px[0]]);
                    }
                }
                6 => {
                    for px in cur.chunks_exact(4) {
                        rgb.extend_from_slice(&[px[0], px[1], px[2]]);
                    }
                }
                _ => unreachable!(),
            }
            std::mem::swap(&mut prev, &mut cur);
        }
        Ok(Self { width, height, data: rgb })
    }

    fn decode_bmp(bytes: &[u8]) -> Result<Self, String> {
        let data_off = u32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]) as usize;
        let width = i32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]);
        let height_raw = i32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]);
        let bpp = u16::from_le_bytes([bytes[28], bytes[29]]);
        if width <= 0 || height_raw == 0 || (bpp != 24 && bpp != 32) {
            return Err(format!("unsupported BMP ({width}x{height_raw}, {bpp}bpp)"));
        }
        let w = width as usize;
        let h = height_raw.unsigned_abs() as usize;
        let top_down = height_raw < 0;
        let bytes_pp = (bpp / 8) as usize;
        let row_stride = (w * bytes_pp + 3) & !3;
        if data_off + row_stride * h > bytes.len() {
            return Err("BMP pixel data truncated".into());
        }
        let mut rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            let src_y = if top_down { y } else { h - 1 - y };
            let row = &bytes[data_off + src_y * row_stride..];
            for x in 0..w {
                let b = row[x * bytes_pp];
                let g = row[x * bytes_pp + 1];
                let r = row[x * bytes_pp + 2];
                let dst = (y * w + x) * 3;
                rgb[dst] = r;
                rgb[dst + 1] = g;
                rgb[dst + 2] = b;
            }
        }
        Ok(Self { width: w, height: h, data: rgb })
    }

    fn decode_ppm(bytes: &[u8]) -> Result<Self, String> {
        let binary = &bytes[0..2] == b"P6";
        let mut i = 2usize;
        let next_tok = |idx: &mut usize| -> Option<String> {
            while *idx < bytes.len() {
                if bytes[*idx].is_ascii_whitespace() {
                    *idx += 1;
                } else if bytes[*idx] == b'#' {
                    while *idx < bytes.len() && bytes[*idx] != b'\n' {
                        *idx += 1;
                    }
                } else {
                    break;
                }
            }
            let start = *idx;
            while *idx < bytes.len() && !bytes[*idx].is_ascii_whitespace() && bytes[*idx] != b'#' {
                *idx += 1;
            }
            if *idx > start {
                Some(String::from_utf8_lossy(&bytes[start..*idx]).into_owned())
            } else {
                None
            }
        };
        let w: usize = next_tok(&mut i).ok_or("PPM missing width")?.parse().map_err(|_| "bad PPM width")?;
        let h: usize = next_tok(&mut i).ok_or("PPM missing height")?.parse().map_err(|_| "bad PPM height")?;
        let maxv: usize = next_tok(&mut i).ok_or("PPM missing maxval")?.parse().map_err(|_| "bad PPM maxval")?;
        if w == 0 || h == 0 || maxv == 0 {
            return Err("invalid PPM dimensions".into());
        }
        if binary {
            if i < bytes.len() {
                i += 1; // single whitespace byte after maxval
            }
            if i + w * h * 3 > bytes.len() {
                return Err("PPM P6 pixel payload truncated".into());
            }
            Ok(Self { width: w, height: h, data: bytes[i..i + w * h * 3].to_vec() })
        } else {
            let mut rgb = Vec::with_capacity(w * h * 3);
            for _ in 0..(w * h * 3) {
                let v: usize = next_tok(&mut i).ok_or("PPM P3 truncated")?.parse().map_err(|_| "bad P3 val")?;
                rgb.push(((v * 255) / maxv).min(255) as u8);
            }
            Ok(Self { width: w, height: h, data: rgb })
        }
    }

    /// Bilinear resize to `(dst_w, dst_h)` matching standard vision encoder preprocessing.
    pub fn resize_bilinear(&self, dst_w: usize, dst_h: usize) -> Self {
        if self.width == dst_w && self.height == dst_h {
            return self.clone();
        }
        let mut out = vec![0u8; dst_w * dst_h * 3];
        let scale_x = self.width as f32 / dst_w as f32;
        let scale_y = self.height as f32 / dst_h as f32;
        for y in 0..dst_h {
            let fy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (self.height - 1) as f32);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(self.height - 1);
            let wy = fy - y0 as f32;
            for x in 0..dst_w {
                let fx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (self.width - 1) as f32);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(self.width - 1);
                let wx = fx - x0 as f32;
                let o = (y * dst_w + x) * 3;
                for c in 0..3 {
                    let p00 = self.data[(y0 * self.width + x0) * 3 + c] as f32;
                    let p01 = self.data[(y0 * self.width + x1) * 3 + c] as f32;
                    let p10 = self.data[(y1 * self.width + x0) * 3 + c] as f32;
                    let p11 = self.data[(y1 * self.width + x1) * 3 + c] as f32;
                    let top = p00 * (1.0 - wx) + p01 * wx;
                    let bot = p10 * (1.0 - wx) + p11 * wx;
                    out[o + c] = (top * (1.0 - wy) + bot * wy).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        Self { width: dst_w, height: dst_h, data: out }
    }
}

// ============================================================================
// 3. Pure-Rust Zero-Crate PDF Text Extractor (Uncompressed & /FlateDecode)
// ============================================================================

fn parse_pdf_content_stream(stream: &[u8], out: &mut String) {
    let mut i = 0usize;
    let n = stream.len();
    let mut in_text = false;
    while i < n {
        if !in_text {
            if i + 2 <= n && &stream[i..i + 2] == b"BT"
                && (i == 0 || stream[i - 1].is_ascii_whitespace())
                && (i + 2 == n || stream[i + 2].is_ascii_whitespace())
            {
                in_text = true;
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }
        if i + 2 <= n && &stream[i..i + 2] == b"ET"
            && (i == 0 || stream[i - 1].is_ascii_whitespace())
            && (i + 2 == n || stream[i + 2].is_ascii_whitespace())
        {
            in_text = false;
            if !out.ends_with('\n') && !out.is_empty() {
                out.push('\n');
            }
            i += 2;
            continue;
        }
        let b = stream[i];
        if b == b'(' {
            i += 1;
            let mut depth = 1i32;
            while i < n && depth > 0 {
                let c = stream[i];
                if c == b'\\' && i + 1 < n {
                    i += 1;
                    match stream[i] {
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'(' => out.push('('),
                        b')' => out.push(')'),
                        b'\\' => out.push('\\'),
                        d @ b'0'..=b'7' => {
                            let mut oct = (d - b'0') as u32;
                            for _ in 0..2 {
                                if i + 1 < n && (b'0'..=b'7').contains(&stream[i + 1]) {
                                    i += 1;
                                    oct = oct * 8 + (stream[i] - b'0') as u32;
                                } else {
                                    break;
                                }
                            }
                            if (0x20..=0x7E).contains(&oct) {
                                out.push(oct as u8 as char);
                            }
                        }
                        other => out.push(other as char),
                    }
                    i += 1;
                } else if c == b'(' {
                    depth += 1;
                    out.push('(');
                    i += 1;
                } else if c == b')' {
                    depth -= 1;
                    if depth > 0 {
                        out.push(')');
                    }
                    i += 1;
                } else {
                    if c >= 0x20 && c <= 0x7E {
                        out.push(c as char);
                    } else if c == b'\n' || c == b'\r' || c == b'\t' {
                        out.push(' ');
                    }
                    i += 1;
                }
            }
        } else if b == b'<' && i + 1 < n && stream[i + 1] != b'<' {
            i += 1;
            let start = i;
            while i < n && stream[i] != b'>' {
                i += 1;
            }
            let hex: Vec<u8> = stream[start..i]
                .iter()
                .copied()
                .filter(|c| c.is_ascii_hexdigit())
                .collect();
            for pair in hex.chunks(2) {
                let hi = (pair[0] as char).to_digit(16).unwrap_or(0);
                let lo = pair.get(1).and_then(|c| (*c as char).to_digit(16)).unwrap_or(0);
                let val = ((hi << 4) | lo) as u8;
                if (0x20..=0x7E).contains(&val) {
                    out.push(val as char);
                }
            }
            if i < n {
                i += 1;
            }
        } else if (b == b'T' && i + 1 < n && matches!(stream[i + 1], b'd' | b'D' | b'*'))
            || (b == b'\'' && (i + 1 == n || stream[i + 1].is_ascii_whitespace()))
        {
            if !out.ends_with('\n') && !out.is_empty() {
                out.push('\n');
            }
            i += if b == b'T' { 2 } else { 1 };
        } else {
            i += 1;
        }
    }
}

/// Extract readable text from a PDF byte buffer (`0` crates, handles uncompressed & `/FlateDecode`).
pub fn extract_pdf_text(bytes: &[u8]) -> Result<String, String> {
    if bytes.len() < 8 || !bytes[..bytes.len().min(1024)].windows(5).any(|w| w == b"%PDF-") {
        return Err("not a valid PDF file".into());
    }
    let mut out = String::new();
    let mut pos = 0usize;
    while pos + 6 < bytes.len() {
        let Some(rel) = bytes[pos..].windows(6).position(|w| w == b"stream") else {
            break;
        };
        let st_kw = pos + rel;
        // Skip "endstream" false match
        if st_kw >= 3 && &bytes[st_kw - 3..st_kw] == b"end" {
            pos = st_kw + 6;
            continue;
        }
        let dict_start = st_kw.saturating_sub(512);
        let dict_hdr = &bytes[dict_start..st_kw];
        let is_flate = dict_hdr.windows(12).any(|w| w == b"/FlateDecode");

        let mut data_start = st_kw + 6;
        if data_start < bytes.len() && bytes[data_start] == b'\r' {
            data_start += 1;
        }
        if data_start < bytes.len() && bytes[data_start] == b'\n' {
            data_start += 1;
        }
        let Some(end_rel) = bytes[data_start..].windows(9).position(|w| w == b"endstream") else {
            break;
        };
        let mut data_end = data_start + end_rel;
        while data_end > data_start && matches!(bytes[data_end - 1], b'\r' | b'\n') {
            data_end -= 1;
        }
        let slice = &bytes[data_start..data_end];
        if is_flate {
            if let Ok(decompressed) = inflate_zlib(slice) {
                parse_pdf_content_stream(&decompressed, &mut out);
            }
        } else {
            parse_pdf_content_stream(slice, &mut out);
        }
        pos = data_start + end_rel + 9;
    }
    let cleaned: Vec<&str> = out.lines().map(|l| l.trim()).filter(|l| !l.is_empty()).collect();
    if cleaned.is_empty() {
        // Fallback: scan whole PDF directly for literal BT..ET if no stream wrapper
        let mut direct = String::new();
        parse_pdf_content_stream(bytes, &mut direct);
        let fallback: Vec<&str> = direct.lines().map(|l| l.trim()).filter(|l| !l.is_empty()).collect();
        return Ok(fallback.join("\n"));
    }
    Ok(cleaned.join("\n"))
}

// ============================================================================
// 4. Pure-Rust GGUF `mmproj` SigLIP / CLIP Vision Encoder (SmolVLM / LLaVA)
// ============================================================================

#[derive(Clone, Debug)]
pub struct VisionConfig {
    pub name: String,
    pub projector_type: String,
    pub image_size: usize,
    pub patch_size: usize,
    pub n_layers: usize,
    pub d_model: usize,
    pub d_ff: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub ln_eps: f32,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub scale_factor: usize,
    pub projection_dim: usize,
    pub use_gelu: bool,
}

struct VisionLayer {
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    wq: LinearLayer,
    bq: Option<Vec<f32>>,
    wk: LinearLayer,
    bk: Option<Vec<f32>>,
    wv: LinearLayer,
    bv: Option<Vec<f32>>,
    wo: LinearLayer,
    bo: Option<Vec<f32>>,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    fc1: LinearLayer, // d_model -> d_ff (llama.cpp names this `ffn_down` in clip!)
    fc1_b: Option<Vec<f32>>,
    fc2: LinearLayer, // d_ff -> d_model (llama.cpp names this `ffn_up` in clip!)
    fc2_b: Option<Vec<f32>>,
}

enum VisionProjector {
    /// Idefics3 / SmolVLM pixel-shuffle (`scale_factor = 4`) + single linear `mm.model.fc.weight`.
    Idefics3 {
        fc: LinearLayer,
        fc_b: Option<Vec<f32>>,
    },
    /// Standard 2-layer LLaVA MLP (`mm.0` + GELU + `mm.2`).
    Mlp2 {
        w0: LinearLayer,
        b0: Option<Vec<f32>>,
        w2: LinearLayer,
        b2: Option<Vec<f32>>,
    },
    /// Google Gemma-3 Vision (`mm.soft_emb_norm.weight` RMSNorm + `4×4` avg-pool + `mm.input_projection.weight`).
    Gemma3 {
        soft_emb_norm: Vec<f32>,
        input_proj: LinearLayer,
    },
}

/// Complete pure-Rust SigLIP / CLIP `mmproj` Vision Encoder loaded directly from GGUF (`0` crates).
pub struct ClipVisionModel {
    pub cfg: VisionConfig,
    /// `[d_model, 3, patch_size, patch_size]` row-major (`out_ch` outer, `rgb`, `ky`, `kx` inner).
    patch_w: Vec<f32>,
    patch_q8: Option<LinearLayer>,
    patch_b: Option<Vec<f32>>,
    pos_emb: Vec<f32>,
    class_emb: Option<Vec<f32>>,
    layers: Vec<VisionLayer>,
    post_ln_w: Option<Vec<f32>>,
    post_ln_b: Option<Vec<f32>>,
    projector: VisionProjector,
}

fn layer_norm_vec(x: &[f32], w: &[f32], b: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let inv_n = 1.0 / (n as f32);
    let mut mean = 0.0f32;
    for &v in x {
        mean += v;
    }
    mean *= inv_n;
    let mut var = 0.0f32;
    for &v in x {
        let d = v - mean;
        var += d * d;
    }
    let inv_std = 1.0 / (var * inv_n + eps).sqrt();
    for i in 0..n {
        out[i] = (x[i] - mean) * inv_std * w[i] + b[i];
    }
}

#[inline]
fn gelu_tanh_f32(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_56;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x)).tanh())
}

#[inline]
fn quick_gelu_f32(x: f32) -> f32 {
    x / (1.0 + (-1.702 * x).exp())
}

/// Idefics3 / SmolVLM pixel-shuffle: `(grid_h, grid_w, d)` -> `(grid_h/s, grid_w/s, d*s*s)`.
pub fn pixel_shuffle_idefics3(
    x: &[f32],
    grid_h: usize,
    grid_w: usize,
    d: usize,
    scale_factor: usize,
) -> Vec<f32> {
    let s = scale_factor.max(1);
    if s == 1 {
        return x.to_vec();
    }
    let out_h = grid_h / s;
    let out_w = grid_w / s;
    let out_d = d * s * s;
    let mut out = vec![0.0f32; out_h * out_w * out_d];
    for bh in 0..out_h {
        for bw in 0..out_w {
            let tok_idx = bh * out_w + bw;
            let dst_base = tok_idx * out_d;
            for dh in 0..s {
                for dw in 0..s {
                    let src_tok = (bh * s + dh) * grid_w + (bw * s + dw);
                    let sub_off = (dh * s + dw) * d;
                    out[dst_base + sub_off..dst_base + sub_off + d]
                        .copy_from_slice(&x[src_tok * d..(src_tok + 1) * d]);
                }
            }
        }
    }
    out
}

/// Google Gemma-3 2D spatial average pooling: `(grid_h, grid_w, d)` -> `(grid_h/s, grid_w/s, d)`.
pub fn avg_pool_2d_gemma3(
    x: &[f32],
    grid_h: usize,
    grid_w: usize,
    d: usize,
    scale_factor: usize,
) -> Vec<f32> {
    let s = scale_factor.max(1);
    if s == 1 {
        return x.to_vec();
    }
    let out_h = grid_h / s;
    let out_w = grid_w / s;
    let inv = 1.0f32 / ((s * s) as f32);
    let mut out = vec![0.0f32; out_h * out_w * d];
    for bh in 0..out_h {
        for bw in 0..out_w {
            let dst = &mut out[(bh * out_w + bw) * d..(bh * out_w + bw + 1) * d];
            for dh in 0..s {
                for dw in 0..s {
                    let src_tok = (bh * s + dh) * grid_w + (bw * s + dw);
                    let src = &x[src_tok * d..(src_tok + 1) * d];
                    for c in 0..d {
                        dst[c] += src[c];
                    }
                }
            }
            for c in 0..d {
                dst[c] *= inv;
            }
        }
    }
    out
}

impl ClipVisionModel {
    pub fn load(path: &Path) -> io::Result<Self> {
        let bytes = std::fs::read(path)?;
        let gguf = GgufFile::parse(&bytes)?;
        Self::from_gguf(&gguf)
    }

    pub fn from_gguf(gguf: &GgufFile) -> io::Result<Self> {
        let get_u32 = |key: &str, def: usize| -> usize {
            match gguf.metadata.get(key) {
                Some(GgufValue::U32(v)) => *v as usize,
                Some(GgufValue::I32(v)) => (*v).max(0) as usize,
                Some(GgufValue::U64(v)) => *v as usize,
                _ => def,
            }
        };
        let get_f32 = |key: &str, def: f32| -> f32 {
            match gguf.metadata.get(key) {
                Some(GgufValue::F32(v)) => *v,
                Some(GgufValue::F64(v)) => *v as f32,
                _ => def,
            }
        };
        let get_f32_3 = |key: &str, def: [f32; 3]| -> [f32; 3] {
            if let Some(GgufValue::Array(_, arr)) = gguf.metadata.get(key) {
                if arr.len() >= 3 {
                    let ext = |v: &GgufValue, fb: f32| match v {
                        GgufValue::F32(x) => *x,
                        GgufValue::F64(x) => *x as f32,
                        _ => fb,
                    };
                    return [ext(&arr[0], def[0]), ext(&arr[1], def[1]), ext(&arr[2], def[2])];
                }
            }
            def
        };

        let name = match gguf.metadata.get("general.name") {
            Some(GgufValue::Str(s)) => s.clone(),
            _ => "clip-vision".into(),
        };
        let projector_type = match gguf.metadata.get("clip.projector_type") {
            Some(GgufValue::Str(s)) => s.clone(),
            _ => "idefics3".into(),
        };
        let image_size = get_u32("clip.vision.image_size", 512);
        let patch_size = get_u32("clip.vision.patch_size", 16);
        let d_model = get_u32("clip.vision.embedding_length", 768);
        let d_ff = get_u32("clip.vision.feed_forward_length", 3072);
        let n_layers = get_u32("clip.vision.block_count", 12);
        let n_heads = get_u32("clip.vision.attention.head_count", 12);
        let head_dim = d_model / n_heads.max(1);
        let ln_eps = get_f32("clip.vision.attention.layer_norm_epsilon", 1e-6);
        let image_mean = get_f32_3("clip.vision.image_mean", [0.5, 0.5, 0.5]);
        let image_std = get_f32_3("clip.vision.image_std", [0.5, 0.5, 0.5]);
        let scale_factor = get_u32("clip.vision.projector.scale_factor", 1);
        let projection_dim = get_u32("clip.vision.projection_dim", d_model);
        let use_gelu = match gguf.metadata.get("clip.use_gelu") {
            Some(GgufValue::Bool(b)) => *b,
            _ => true,
        };

        let cfg = VisionConfig {
            name,
            projector_type,
            image_size,
            patch_size,
            n_layers,
            d_model,
            d_ff,
            n_heads,
            head_dim,
            ln_eps,
            image_mean,
            image_std,
            scale_factor,
            projection_dim,
            use_gelu,
        };

        let patch_w = gguf.read_tensor_f32("v.patch_embd.weight")?;
        let patch_in_dim = 3 * patch_size * patch_size;
        let patch_q8 = if patch_in_dim % 32 == 0 && patch_w.len() == d_model * patch_in_dim {
            Some(LinearLayer::Q8(crate::tmac::Q8Matrix::from_f32(&patch_w, d_model, patch_in_dim)))
        } else {
            None
        };
        let patch_b = gguf.read_tensor_f32("v.patch_embd.bias").ok();
        let pos_emb = gguf.read_tensor_f32("v.position_embd.weight")?;
        let class_emb = gguf.read_tensor_f32("v.class_embd").ok();

        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let pfx = format!("v.blk.{l}");
            // Note: llama.cpp CLIP mmproj names `d_model -> d_ff` as `ffn_down` and `d_ff -> d_model` as `ffn_up`.
            // Inspect actual tensor row count to bind fc1 (`rows == d_ff`) & fc2 (`rows == d_model`) unambiguously!
            let down_name = format!("{pfx}.ffn_down.weight");
            let up_name = format!("{pfx}.ffn_up.weight");
            let down_is_fc1 = gguf
                .tensor_info(&down_name)
                .map(|ti| ti.dims.get(1).copied().unwrap_or(0) as usize == d_ff)
                .unwrap_or(true);
            let (fc1_w_name, fc1_b_name, fc2_w_name, fc2_b_name) = if down_is_fc1 {
                (
                    down_name,
                    format!("{pfx}.ffn_down.bias"),
                    up_name,
                    format!("{pfx}.ffn_up.bias"),
                )
            } else {
                (
                    up_name,
                    format!("{pfx}.ffn_up.bias"),
                    down_name,
                    format!("{pfx}.ffn_down.bias"),
                )
            };

            layers.push(VisionLayer {
                ln1_w: gguf.read_tensor_f32(&format!("{pfx}.ln1.weight"))?,
                ln1_b: gguf.read_tensor_f32(&format!("{pfx}.ln1.bias"))?,
                wq: LinearLayer::from_gguf_tensor(gguf, &format!("{pfx}.attn_q.weight"), false)?,
                bq: gguf.read_tensor_f32(&format!("{pfx}.attn_q.bias")).ok(),
                wk: LinearLayer::from_gguf_tensor(gguf, &format!("{pfx}.attn_k.weight"), false)?,
                bk: gguf.read_tensor_f32(&format!("{pfx}.attn_k.bias")).ok(),
                wv: LinearLayer::from_gguf_tensor(gguf, &format!("{pfx}.attn_v.weight"), false)?,
                bv: gguf.read_tensor_f32(&format!("{pfx}.attn_v.bias")).ok(),
                wo: LinearLayer::from_gguf_tensor(gguf, &format!("{pfx}.attn_out.weight"), false)?,
                bo: gguf.read_tensor_f32(&format!("{pfx}.attn_out.bias")).ok(),
                ln2_w: gguf.read_tensor_f32(&format!("{pfx}.ln2.weight"))?,
                ln2_b: gguf.read_tensor_f32(&format!("{pfx}.ln2.bias"))?,
                fc1: LinearLayer::from_gguf_tensor(gguf, &fc1_w_name, false)?,
                fc1_b: gguf.read_tensor_f32(&fc1_b_name).ok(),
                fc2: LinearLayer::from_gguf_tensor(gguf, &fc2_w_name, false)?,
                fc2_b: gguf.read_tensor_f32(&fc2_b_name).ok(),
            });
        }

        let post_ln_w = gguf.read_tensor_f32("v.post_ln.weight").ok();
        let post_ln_b = gguf.read_tensor_f32("v.post_ln.bias").ok();

        let projector = if gguf.tensor_info("mm.model.fc.weight").is_some() {
            VisionProjector::Idefics3 {
                fc: LinearLayer::from_gguf_tensor(gguf, "mm.model.fc.weight", false)?,
                fc_b: gguf.read_tensor_f32("mm.model.fc.bias").ok(),
            }
        } else if gguf.tensor_info("mm.0.weight").is_some() && gguf.tensor_info("mm.2.weight").is_some() {
            VisionProjector::Mlp2 {
                w0: LinearLayer::from_gguf_tensor(gguf, "mm.0.weight", false)?,
                b0: gguf.read_tensor_f32("mm.0.bias").ok(),
                w2: LinearLayer::from_gguf_tensor(gguf, "mm.2.weight", false)?,
                b2: gguf.read_tensor_f32("mm.2.bias").ok(),
            }
        } else if gguf.tensor_info("mm.input_projection.weight").is_some() {
            let soft_emb_norm = gguf
                .read_tensor_f32("mm.soft_emb_norm.weight")
                .unwrap_or_else(|_| vec![1.0f32; d_model]);
            let info = gguf.tensor_info("mm.input_projection.weight").unwrap();
            let input_proj = if info.dims.len() == 2 && info.dims[0] as usize != d_model && info.dims[1] as usize == d_model {
                let raw_f32 = gguf.read_tensor_f32("mm.input_projection.weight")?;
                let proj_dim = info.dims[0] as usize;
                let mut trans = vec![0.0f32; proj_dim * d_model];
                for c in 0..d_model {
                    for r in 0..proj_dim {
                        trans[r * d_model + c] = raw_f32[c * proj_dim + r];
                    }
                }
                LinearLayer::Q8(crate::tmac::Q8Matrix::from_f32(&trans, proj_dim, d_model))
            } else {
                LinearLayer::from_gguf_tensor(gguf, "mm.input_projection.weight", false)?
            };
            VisionProjector::Gemma3 { soft_emb_norm, input_proj }
        } else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unsupported mmproj projector tensors (expected mm.model.fc.weight, mm.input_projection.weight, or mm.0/mm.2)",
            ));
        };

        Ok(Self {
            cfg,
            patch_w,
            patch_q8,
            patch_b,
            pos_emb,
            class_emb,
            layers,
            post_ln_w,
            post_ln_b,
            projector,
        })
    }

    /// Encode an [`RgbImage`] into projected LLM visual embeddings `(flat_f32, n_tokens, proj_dim)`.
    pub fn encode_image(&self, img: &RgbImage, pool: &TmacPool) -> (Vec<f32>, usize, usize) {
        let size = self.cfg.image_size;
        let ps = self.cfg.patch_size;
        let grid = size / ps;
        let n_patches = grid * grid;
        let d = self.cfg.d_model;
        let d_ff = self.cfg.d_ff;
        let n_heads = self.cfg.n_heads;
        let head_dim = self.cfg.head_dim;

        let resized = img.resize_bilinear(size, size);
        // Normalize RGB to CHW float planes `[3][size * size]`
        let mut planes = vec![0.0f32; 3 * size * size];
        for y in 0..size {
            for x in 0..size {
                let src = (y * size + x) * 3;
                let pix = y * size + x;
                for c in 0..3 {
                    let v = (resized.data[src + c] as f32) / 255.0;
                    planes[c * size * size + pix] = (v - self.cfg.image_mean[c]) / self.cfg.image_std[c];
                }
            }
        }

        // 1. Patch convolution `[16, 16, 3, d_model]` + bias + optional CLS + position embeddings
        let has_cls = self.class_emb.is_some();
        let n_seq = n_patches + usize::from(has_cls);
        let mut x = vec![0.0f32; n_seq * d];
        if let Some(cls) = &self.class_emb {
            x[0..d].copy_from_slice(&cls[..d]);
        }
        let patch_area = ps * ps;
        let patch_in_dim = 3 * patch_area;
        if let Some(ref pq) = self.patch_q8 {
            let mut patch_mat = vec![0.0f32; n_patches * patch_in_dim];
            for py in 0..grid {
                for px in 0..grid {
                    let row_dst = &mut patch_mat[(py * grid + px) * patch_in_dim..(py * grid + px + 1) * patch_in_dim];
                    for c in 0..3 {
                        let c_base = c * size * size;
                        let dst_c = c * patch_area;
                        for ky in 0..ps {
                            let row_off = c_base + (py * ps + ky) * size + px * ps;
                            row_dst[dst_c + ky * ps..dst_c + (ky + 1) * ps]
                                .copy_from_slice(&planes[row_off..row_off + ps]);
                        }
                    }
                }
            }
            let cls_off = usize::from(has_cls) * d;
            pool.linear_gemm_batched(pq, &patch_mat, &mut x[cls_off..], n_patches);
            if let Some(pb) = &self.patch_b {
                for t in 0..n_patches {
                    let dst = &mut x[cls_off + t * d..cls_off + (t + 1) * d];
                    for oc in 0..d {
                        dst[oc] += pb[oc];
                    }
                }
            }
        } else {
            let mut patch_vec = vec![0.0f32; patch_in_dim];
            for py in 0..grid {
                for px in 0..grid {
                    for c in 0..3 {
                        let c_base = c * size * size;
                        let dst_c = c * patch_area;
                        for ky in 0..ps {
                            let row_off = c_base + (py * ps + ky) * size + px * ps;
                            patch_vec[dst_c + ky * ps..dst_c + (ky + 1) * ps]
                                .copy_from_slice(&planes[row_off..row_off + ps]);
                        }
                    }
                    let tok_idx = usize::from(has_cls) + py * grid + px;
                    let dst = &mut x[tok_idx * d..(tok_idx + 1) * d];
                    for oc in 0..d {
                        let w_row = &self.patch_w[oc * patch_in_dim..(oc + 1) * patch_in_dim];
                        let mut sum = self.patch_b.as_ref().map(|b| b[oc]).unwrap_or(0.0);
                        for k in 0..patch_in_dim {
                            sum += w_row[k] * patch_vec[k];
                        }
                        dst[oc] = sum;
                    }
                }
            }
        }
        // Add position embeddings
        let pos_len = (n_seq * d).min(self.pos_emb.len());
        for i in 0..pos_len {
            x[i] += self.pos_emb[i];
        }

        // 2. Vision Transformer blocks (batched GEMM + bidirectional multi-head self-attention!)
        let mut xn = vec![0.0f32; n_seq * d];
        let mut q = vec![0.0f32; n_seq * d];
        let mut k = vec![0.0f32; n_seq * d];
        let mut v = vec![0.0f32; n_seq * d];
        let mut attn = vec![0.0f32; n_seq * d];
        let mut proj = vec![0.0f32; n_seq * d];
        let mut ffn_h = vec![0.0f32; n_seq * d_ff];
        let attn_scale = 1.0 / (head_dim as f32).sqrt();

        for layer in &self.layers {
            for t in 0..n_seq {
                layer_norm_vec(
                    &x[t * d..(t + 1) * d],
                    &layer.ln1_w,
                    &layer.ln1_b,
                    self.cfg.ln_eps,
                    &mut xn[t * d..(t + 1) * d],
                );
            }
            pool.linear_gemm_batched(&layer.wq, &xn, &mut q, n_seq);
            pool.linear_gemm_batched(&layer.wk, &xn, &mut k, n_seq);
            pool.linear_gemm_batched(&layer.wv, &xn, &mut v, n_seq);
            if let Some(bq) = &layer.bq {
                for t in 0..n_seq {
                    for i in 0..d { q[t * d + i] += bq[i]; }
                }
            }
            if let Some(bk) = &layer.bk {
                for t in 0..n_seq {
                    for i in 0..d { k[t * d + i] += bk[i]; }
                }
            }
            if let Some(bv) = &layer.bv {
                for t in 0..n_seq {
                    for i in 0..d { v[t * d + i] += bv[i]; }
                }
            }

            // Bidirectional full multi-head attention across all `n_seq` visual patches
            // (parallelized across heads on native via std::thread::scope!)
            let run_head_range = |h_start: usize, h_end: usize, attn_ptr: usize| {
                let mut scores = vec![0.0f32; n_seq];
                for h in h_start..h_end {
                    let h_off = h * head_dim;
                    for ti in 0..n_seq {
                        let q_vec = &q[ti * d + h_off..ti * d + h_off + head_dim];
                        let mut max_s = f32::NEG_INFINITY;
                        for tj in 0..n_seq {
                            let k_vec = &k[tj * d + h_off..tj * d + h_off + head_dim];
                            let mut dot = 0.0f32;
                            for c in 0..head_dim {
                                dot += q_vec[c] * k_vec[c];
                            }
                            let s = dot * attn_scale;
                            scores[tj] = s;
                            if s > max_s {
                                max_s = s;
                            }
                        }
                        let mut sum_e = 0.0f32;
                        for s in scores.iter_mut() {
                            *s = (*s - max_s).exp();
                            sum_e += *s;
                        }
                        let inv_e = 1.0 / sum_e.max(1e-12);
                        let mut acc = [0.0f32; 128];
                        for tj in 0..n_seq {
                            let w = scores[tj] * inv_e;
                            let v_vec = &v[tj * d + h_off..tj * d + h_off + head_dim];
                            for c in 0..head_dim {
                                acc[c] += w * v_vec[c];
                            }
                        }
                        unsafe {
                            let dst = std::slice::from_raw_parts_mut(
                                (attn_ptr as *mut f32).add(ti * d + h_off),
                                head_dim,
                            );
                            dst.copy_from_slice(&acc[..head_dim]);
                        }
                    }
                }
            };
            #[cfg(not(target_arch = "wasm32"))]
            {
                let nt = pool.num_threads().min(n_heads).max(1);
                let attn_ptr = attn.as_mut_ptr() as usize;
                if nt > 1 {
                    let hpt = n_heads.div_ceil(nt);
                    std::thread::scope(|sc| {
                        for t in 0..nt {
                            let hs = t * hpt;
                            let he = (hs + hpt).min(n_heads);
                            if hs < he {
                                sc.spawn(move || run_head_range(hs, he, attn_ptr));
                            }
                        }
                    });
                } else {
                    run_head_range(0, n_heads, attn_ptr);
                }
            }
            #[cfg(target_arch = "wasm32")]
            {
                run_head_range(0, n_heads, attn.as_mut_ptr() as usize);
            }

            pool.linear_gemm_batched(&layer.wo, &attn, &mut proj, n_seq);
            if let Some(bo) = &layer.bo {
                for t in 0..n_seq {
                    for i in 0..d {
                        x[t * d + i] += proj[t * d + i] + bo[i];
                    }
                }
            } else {
                for i in 0..n_seq * d {
                    x[i] += proj[i];
                }
            }

            for t in 0..n_seq {
                layer_norm_vec(
                    &x[t * d..(t + 1) * d],
                    &layer.ln2_w,
                    &layer.ln2_b,
                    self.cfg.ln_eps,
                    &mut xn[t * d..(t + 1) * d],
                );
            }
            pool.linear_gemm_batched(&layer.fc1, &xn, &mut ffn_h, n_seq);
            if let Some(b1) = &layer.fc1_b {
                for t in 0..n_seq {
                    for i in 0..d_ff {
                        let v = ffn_h[t * d_ff + i] + b1[i];
                        ffn_h[t * d_ff + i] = if self.cfg.use_gelu { gelu_tanh_f32(v) } else { quick_gelu_f32(v) };
                    }
                }
            } else {
                for v in ffn_h.iter_mut() {
                    *v = if self.cfg.use_gelu { gelu_tanh_f32(*v) } else { quick_gelu_f32(*v) };
                }
            }
            pool.linear_gemm_batched(&layer.fc2, &ffn_h, &mut proj, n_seq);
            if let Some(b2) = &layer.fc2_b {
                for t in 0..n_seq {
                    for i in 0..d {
                        x[t * d + i] += proj[t * d + i] + b2[i];
                    }
                }
            } else {
                for i in 0..n_seq * d {
                    x[i] += proj[i];
                }
            }
        }

        // 3. Post-LayerNorm
        if let (Some(pw), Some(pb)) = (&self.post_ln_w, &self.post_ln_b) {
            for t in 0..n_seq {
                layer_norm_vec(
                    &x[t * d..(t + 1) * d],
                    pw,
                    pb,
                    self.cfg.ln_eps,
                    &mut xn[t * d..(t + 1) * d],
                );
            }
            std::mem::swap(&mut x, &mut xn);
        }

        // Drop CLS token if present before spatial projection
        let patch_feats = if has_cls { &x[d..] } else { &x[..] };

        // 4. Pixel shuffle & multimodal projection into LLM embedding space
        match &self.projector {
            VisionProjector::Idefics3 { fc, fc_b } => {
                let shuffled = pixel_shuffle_idefics3(patch_feats, grid, grid, d, self.cfg.scale_factor);
                let out_grid = grid / self.cfg.scale_factor.max(1);
                let n_out = out_grid * out_grid;
                let proj_dim = fc.rows();
                let mut out = vec![0.0f32; n_out * proj_dim];
                pool.linear_gemm_batched(fc, &shuffled, &mut out, n_out);
                if let Some(b) = fc_b {
                    for t in 0..n_out {
                        for i in 0..proj_dim {
                            out[t * proj_dim + i] += b[i];
                        }
                    }
                }
                (out, n_out, proj_dim)
            }
            VisionProjector::Mlp2 { w0, b0, w2, b2 } => {
                let n_out = n_patches;
                let mid = w0.rows();
                let proj_dim = w2.rows();
                let mut h = vec![0.0f32; n_out * mid];
                pool.linear_gemm_batched(w0, patch_feats, &mut h, n_out);
                for t in 0..n_out {
                    for i in 0..mid {
                        let v = h[t * mid + i] + b0.as_ref().map(|b| b[i]).unwrap_or(0.0);
                        h[t * mid + i] = gelu_tanh_f32(v);
                    }
                }
                let mut out = vec![0.0f32; n_out * proj_dim];
                pool.linear_gemm_batched(w2, &h, &mut out, n_out);
                if let Some(b) = b2 {
                    for t in 0..n_out {
                        for i in 0..proj_dim {
                            out[t * proj_dim + i] += b[i];
                        }
                    }
                }
                (out, n_out, proj_dim)
            }
            VisionProjector::Gemma3 { soft_emb_norm, input_proj } => {
                let sf = if self.cfg.scale_factor > 1 { self.cfg.scale_factor } else { 4 };
                let mut pooled = avg_pool_2d_gemma3(patch_feats, grid, grid, d, sf);
                let out_grid = grid / sf.max(1);
                let n_out = out_grid * out_grid;
                for t in 0..n_out {
                    let sl = &mut pooled[t * d..(t + 1) * d];
                    let ss: f32 = sl.iter().map(|v| v * v).sum::<f32>() / (d as f32);
                    let inv = 1.0f32 / (ss + 1e-6).sqrt();
                    for i in 0..d {
                        sl[i] = sl[i] * inv * soft_emb_norm[i];
                    }
                }
                let proj_dim = input_proj.rows();
                let mut out = vec![0.0f32; n_out * proj_dim];
                pool.linear_gemm_batched(input_proj, &pooled, &mut out, n_out);
                (out, n_out, proj_dim)
            }
        }
    }

    /// Encode multiple images sequentially into a list of `(flat_f32, n_tokens, proj_dim)`.
    pub fn encode_images(&self, imgs: &[RgbImage], pool: &TmacPool) -> Vec<(Vec<f32>, usize, usize)> {
        imgs.iter().map(|img| self.encode_image(img, pool)).collect()
    }

    /// Stage 1 of split Vision encoding (powers WebGPU SigLIP acceleration!):
    /// bilinear resize + normalize + patch convolution + `pos_emb`, returning `(x[n_seq*d], n_seq)`.
    pub fn embed_patches(&self, img: &RgbImage) -> (Vec<f32>, usize) {
        let size = self.cfg.image_size;
        let ps = self.cfg.patch_size;
        let grid = size / ps;
        let n_patches = grid * grid;
        let has_cls = self.class_emb.is_some();
        let n_seq = n_patches + usize::from(has_cls);
        let d = self.cfg.d_model;

        let resized = img.resize_bilinear(size, size);
        let mut planes = vec![0.0f32; 3 * size * size];
        for y in 0..size {
            for x in 0..size {
                let p = (y * size + x) * 3;
                for c in 0..3 {
                    let v = (resized.data[p + c] as f32) / 255.0;
                    planes[c * size * size + y * size + x] =
                        (v - self.cfg.image_mean[c]) / self.cfg.image_std[c];
                }
            }
        }
        let mut x = vec![0.0f32; n_seq * d];
        if let Some(cls) = &self.class_emb {
            x[0..d].copy_from_slice(&cls[..d]);
        }
        let patch_area = ps * ps;
        let patch_in_dim = 3 * patch_area;
        let mut patch_vec = vec![0.0f32; patch_in_dim];
        for py in 0..grid {
            for px in 0..grid {
                for c in 0..3 {
                    let c_base = c * size * size;
                    let dst_c = c * patch_area;
                    for ky in 0..ps {
                        let row_off = c_base + (py * ps + ky) * size + px * ps;
                        patch_vec[dst_c + ky * ps..dst_c + (ky + 1) * ps]
                            .copy_from_slice(&planes[row_off..row_off + ps]);
                    }
                }
                let tok_idx = usize::from(has_cls) + py * grid + px;
                let dst = &mut x[tok_idx * d..(tok_idx + 1) * d];
                for oc in 0..d {
                    let w_row = &self.patch_w[oc * patch_in_dim..(oc + 1) * patch_in_dim];
                    let mut sum = self.patch_b.as_ref().map(|b| b[oc]).unwrap_or(0.0);
                    for k in 0..patch_in_dim {
                        sum += w_row[k] * patch_vec[k];
                    }
                    dst[oc] = sum;
                }
            }
        }
        let pos_len = (n_seq * d).min(self.pos_emb.len());
        for i in 0..pos_len {
            x[i] += self.pos_emb[i];
        }
        (x, n_seq)
    }

    /// Stage 3 of split Vision encoding: takes GPU-encoded hidden states `[n_seq * d]`,
    /// applies optional `post_ln`, pixel-shuffle, and multimodal projection into LLM embedding space.
    pub fn project_features(&self, x_in: &[f32], n_seq: usize, pool: &TmacPool) -> (Vec<f32>, usize, usize) {
        let size = self.cfg.image_size;
        let ps = self.cfg.patch_size;
        let grid = size / ps;
        let n_patches = grid * grid;
        let has_cls = self.class_emb.is_some();
        let d = self.cfg.d_model;
        let mut x = x_in[..n_seq * d].to_vec();
        if let (Some(pw), Some(pb)) = (&self.post_ln_w, &self.post_ln_b) {
            let mut xn = vec![0.0f32; n_seq * d];
            for t in 0..n_seq {
                layer_norm_vec(&x[t * d..(t + 1) * d], pw, pb, self.cfg.ln_eps, &mut xn[t * d..(t + 1) * d]);
            }
            x = xn;
        }
        let patch_feats = if has_cls { &x[d..] } else { &x[..] };
        match &self.projector {
            VisionProjector::Idefics3 { fc, fc_b } => {
                let shuffled = pixel_shuffle_idefics3(patch_feats, grid, grid, d, self.cfg.scale_factor);
                let out_grid = grid / self.cfg.scale_factor.max(1);
                let n_out = out_grid * out_grid;
                let proj_dim = fc.rows();
                let mut out = vec![0.0f32; n_out * proj_dim];
                pool.linear_gemm_batched(fc, &shuffled, &mut out, n_out);
                if let Some(b) = fc_b {
                    for t in 0..n_out {
                        for i in 0..proj_dim {
                            out[t * proj_dim + i] += b[i];
                        }
                    }
                }
                (out, n_out, proj_dim)
            }
            VisionProjector::Mlp2 { w0, b0, w2, b2 } => {
                let n_out = n_patches;
                let mid = w0.rows();
                let proj_dim = w2.rows();
                let mut h = vec![0.0f32; n_out * mid];
                pool.linear_gemm_batched(w0, patch_feats, &mut h, n_out);
                for t in 0..n_out {
                    for i in 0..mid {
                        let v = h[t * mid + i] + b0.as_ref().map(|b| b[i]).unwrap_or(0.0);
                        h[t * mid + i] = gelu_tanh_f32(v);
                    }
                }
                let mut out = vec![0.0f32; n_out * proj_dim];
                pool.linear_gemm_batched(w2, &h, &mut out, n_out);
                if let Some(b) = b2 {
                    for t in 0..n_out {
                        for i in 0..proj_dim {
                            out[t * proj_dim + i] += b[i];
                        }
                    }
                }
                (out, n_out, proj_dim)
            }
            VisionProjector::Gemma3 { soft_emb_norm, input_proj } => {
                let sf = if self.cfg.scale_factor > 1 { self.cfg.scale_factor } else { 4 };
                let mut pooled = avg_pool_2d_gemma3(patch_feats, grid, grid, d, sf);
                let out_grid = grid / sf.max(1);
                let n_out = out_grid * out_grid;
                for t in 0..n_out {
                    let sl = &mut pooled[t * d..(t + 1) * d];
                    let ss: f32 = sl.iter().map(|v| v * v).sum::<f32>() / (d as f32);
                    let inv = 1.0f32 / (ss + 1e-6).sqrt();
                    for i in 0..d {
                        sl[i] = sl[i] * inv * soft_emb_norm[i];
                    }
                }
                let proj_dim = input_proj.rows();
                let mut out = vec![0.0f32; n_out * proj_dim];
                pool.linear_gemm_batched(input_proj, &pooled, &mut out, n_out);
                (out, n_out, proj_dim)
            }
        }
    }

    /// Fast raw patch gather for GPU patch convolution (`[n_patches * (3*ps*ps)]`, ~8 ms in WASM!).
    pub fn gather_raw_patches(&self, img: &RgbImage) -> (Vec<f32>, usize, usize) {
        let size = self.cfg.image_size;
        let ps = self.cfg.patch_size;
        let grid = size / ps;
        let n_patches = grid * grid;
        let patch_area = ps * ps;
        let patch_in_dim = 3 * patch_area;
        let resized = img.resize_bilinear(size, size);
        let mut planes = vec![0.0f32; 3 * size * size];
        for y in 0..size {
            for x in 0..size {
                let p = (y * size + x) * 3;
                for c in 0..3 {
                    let v = (resized.data[p + c] as f32) / 255.0;
                    planes[c * size * size + y * size + x] =
                        (v - self.cfg.image_mean[c]) / self.cfg.image_std[c];
                }
            }
        }
        let mut patch_mat = vec![0.0f32; n_patches * patch_in_dim];
        for py in 0..grid {
            for px in 0..grid {
                let row_dst = &mut patch_mat[(py * grid + px) * patch_in_dim..(py * grid + px + 1) * patch_in_dim];
                for c in 0..3 {
                    let c_base = c * size * size;
                    let dst_c = c * patch_area;
                    for ky in 0..ps {
                        let row_off = c_base + (py * ps + ky) * size + px * ps;
                        row_dst[dst_c + ky * ps..dst_c + (ky + 1) * ps]
                            .copy_from_slice(&planes[row_off..row_off + ps]);
                    }
                }
            }
        }
        (patch_mat, n_patches, patch_in_dim)
    }

    pub fn has_gpu_patch_conv(&self) -> bool {
        self.patch_q8.is_some() && self.class_emb.is_none()
    }

    /// Export a vision layer's linear matrix (`slot`: 0=wq, 1=wk, 2=wv, 3=wo, 4=fc1, 5=fc2, 6=patch_q8)
    /// as packed `Q8_32` `(quants_u32, scales_f32, rows, cols)` for WebGPU WGSL execution.
    pub fn export_layer_q8_32(&self, layer_idx: usize, slot: u32) -> Option<(Vec<u32>, Vec<f32>, usize, usize)> {
        if slot == 6 {
            let mat = self.patch_q8.as_ref()?;
            let mut q = Vec::new();
            let mut s = Vec::new();
            mat.export_q8_32_range(0, mat.rows(), &mut q, &mut s);
            return Some((q, s, mat.rows(), mat.cols()));
        }
        let l = self.layers.get(layer_idx)?;
        let mat = match slot {
            0 => &l.wq,
            1 => &l.wk,
            2 => &l.wv,
            3 => &l.wo,
            4 => &l.fc1,
            5 => &l.fc2,
            _ => return None,
        };
        let mut q = Vec::new();
        let mut s = Vec::new();
        mat.export_q8_32_range(0, mat.rows(), &mut q, &mut s);
        Some((q, s, mat.rows(), mat.cols()))
    }

    /// Export a vision layer's `f32` vector (`kind`: 0=ln1_w, 1=ln1_b, 2=bq, 3=bk, 4=bv, 5=bo,
    /// 6=ln2_w, 7=ln2_b, 8=fc1_b, 9=fc2_b, 10=patch_b, 11=pos_emb).
    pub fn export_layer_vec_f32(&self, layer_idx: usize, kind: u32) -> Vec<f32> {
        let d = self.cfg.d_model;
        if kind == 10 {
            return self.patch_b.clone().unwrap_or_else(|| vec![0.0; d]);
        }
        if kind == 11 {
            return self.pos_emb.clone();
        }
        let Some(l) = self.layers.get(layer_idx) else { return Vec::new(); };
        let d_ff = self.cfg.d_ff;
        match kind {
            0 => l.ln1_w.clone(),
            1 => l.ln1_b.clone(),
            2 => l.bq.clone().unwrap_or_else(|| vec![0.0; d]),
            3 => l.bk.clone().unwrap_or_else(|| vec![0.0; d]),
            4 => l.bv.clone().unwrap_or_else(|| vec![0.0; d]),
            5 => l.bo.clone().unwrap_or_else(|| vec![0.0; d]),
            6 => l.ln2_w.clone(),
            7 => l.ln2_b.clone(),
            8 => l.fc1_b.clone().unwrap_or_else(|| vec![0.0; d_ff]),
            9 => l.fc2_b.clone().unwrap_or_else(|| vec![0.0; d]),
            _ => Vec::new(),
        }
    }
}

/// Zero-dependency RFC 4648 Base64 decoder (used for OpenAI `data:image/...;base64,...` URLs).
pub fn base64_decode(input: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for b in input.bytes() {
        let val = match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a' + 26) as u32,
            b'0'..=b'9' => (b - b'0' + 52) as u32,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' | b'\r' | b'\n' | b' ' | b'\t' => continue,
            _ => return Err(format!("invalid base64 byte 0x{b:02X}")),
        };
        buf = (buf << 6) | val;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Ok(out)
}

/// Format exact multimodal prompt token IDs `(prefix_ids, between_ids, suffix_ids)` supporting
/// BOTH **SmolVLM / Idefics3** (`<fake_token_around_image><global-img>`) and **Google Gemma-3 Vision**
/// (`<start_of_image>`/`<end_of_image>`), for 1 or multiple attached images!
pub fn format_multimodal_images_prompt(
    tok: &BpeTokenizer,
    question: &str,
) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let find_tok = |s: &str| -> Option<u32> {
        tok.vocab.iter().position(|t| t == s).map(|i| i as u32)
    };
    if let (Some(sot), Some(eot), Some(soi), Some(eoi)) = (
        find_tok("<start_of_turn>"),
        find_tok("<end_of_turn>"),
        find_tok("<start_of_image>"),
        find_tok("<end_of_image>"),
    ) {
        let mut prefix = vec![tok.bos_id, sot];
        prefix.extend(tok.encode("user\n", false));
        prefix.push(soi);

        let mut between = vec![eoi];
        between.extend(tok.encode("\n", false));
        between.push(soi);

        let mut suffix = vec![eoi];
        suffix.extend(tok.encode(&format!("\n{}", question.trim()), false));
        suffix.push(eot);
        suffix.extend(tok.encode("\n", false));
        suffix.push(sot);
        suffix.extend(tok.encode("model\n", false));
        return (prefix, between, suffix);
    }

    let mut prefix = Vec::new();
    if let Some(im_start) = find_tok("<|im_start|>") {
        prefix.push(im_start);
    } else {
        prefix.push(tok.bos_id);
    }
    prefix.extend(tok.encode("User:", false));
    if let Some(fake) = find_tok("<fake_token_around_image>") {
        prefix.push(fake);
    }
    if let Some(gimg) = find_tok("<global-img>") {
        prefix.push(gimg);
    }

    let mut between = Vec::new();
    if let Some(fake) = find_tok("<fake_token_around_image>") {
        between.push(fake);
    }
    if let Some(gimg) = find_tok("<global-img>") {
        between.push(gimg);
    }

    let mut suffix = Vec::new();
    if let Some(fake) = find_tok("<fake_token_around_image>") {
        suffix.push(fake);
    }
    suffix.extend(tok.encode(question.trim(), false));
    if let Some(eou) = find_tok("<end_of_utterance>") {
        suffix.push(eou);
    }
    suffix.extend(tok.encode("\nAssistant:", false));
    (prefix, between, suffix)
}

/// Format exact SmolVLM / Gemma-3 single-image prompt token IDs `(prefix_ids, suffix_ids)`.
pub fn format_smolvlm_image_prompt(tok: &BpeTokenizer, question: &str) -> (Vec<u32>, Vec<u32>) {
    let (prefix, _between, suffix) = format_multimodal_images_prompt(tok, question);
    (prefix, suffix)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn adler32(data: &[u8]) -> u32 {
        let (mut a, mut b) = (1u32, 0u32);
        for &x in data {
            a = (a + x as u32) % 65521;
            b = (b + a) % 65521;
        }
        (b << 16) | a
    }

    fn zlib_stored(data: &[u8]) -> Vec<u8> {
        let mut out = vec![0x78, 0x01]; // zlib header
        let len = data.len() as u16;
        out.push(0x01); // BFINAL=1, BTYPE=00 (stored)
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(!len).to_le_bytes());
        out.extend_from_slice(data);
        out.extend_from_slice(&adler32(data).to_be_bytes());
        out
    }

    fn build_test_png(w: u32, h: u32, rgb: &[u8]) -> Vec<u8> {
        let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
        let push_chunk = |buf: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]| {
            buf.extend_from_slice(&(payload.len() as u32).to_be_bytes());
            buf.extend_from_slice(tag);
            buf.extend_from_slice(payload);
            buf.extend_from_slice(&0u32.to_be_bytes()); // CRC placeholder (not checked by decoder)
        };
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&w.to_be_bytes());
        ihdr.extend_from_slice(&h.to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit RGB
        push_chunk(&mut out, b"IHDR", &ihdr);
        let mut raw = Vec::new();
        for y in 0..h as usize {
            raw.push(0); // Filter None
            raw.extend_from_slice(&rgb[y * (w as usize) * 3..(y + 1) * (w as usize) * 3]);
        }
        let z = zlib_stored(&raw);
        push_chunk(&mut out, b"IDAT", &z);
        push_chunk(&mut out, b"IEND", &[]);
        out
    }

    #[test]
    fn test_zlib_inflate_stored_and_png_roundtrip() {
        let msg = b"Zero-dependency pure-Rust DEFLATE & PNG!";
        let z = zlib_stored(msg);
        assert_eq!(inflate_zlib(&z).unwrap(), msg);

        let pixels = vec![
            255, 0, 0, 0, 255, 0,
            0, 0, 255, 255, 255, 0,
        ];
        let png = build_test_png(2, 2, &pixels);
        let img = RgbImage::decode_bytes(&png).unwrap();
        assert_eq!((img.width, img.height), (2, 2));
        assert_eq!(img.data, pixels);

        let big = img.resize_bilinear(4, 4);
        assert_eq!(big.data.len(), 4 * 4 * 3);
    }

    #[test]
    fn test_pdf_text_extraction_uncompressed_and_flate() {
        let content = b"BT /F1 12 Tf 72 720 Td (Hello Tryte Vision 0.17!) Tj T* (Zero external crates.) Tj ET";
        let z = zlib_stored(content);
        let mut pdf = b"%PDF-1.4\n1 0 obj\n<< /Filter /FlateDecode >>\nstream\n".to_vec();
        pdf.extend_from_slice(&z);
        pdf.extend_from_slice(b"\nendstream\nendobj\n%%EOF");
        let text = extract_pdf_text(&pdf).unwrap();
        assert!(text.contains("Hello Tryte Vision 0.17!"), "got: {text}");
        assert!(text.contains("Zero external crates."), "got: {text}");
    }

    #[test]
    fn test_pixel_shuffle_exact_layout() {
        // 4x4 grid, d=2, scale=2 -> 2x2 output tokens of dim 8
        let mut x = vec![0.0f32; 16 * 2];
        for h in 0..4 {
            for w in 0..4 {
                x[(h * 4 + w) * 2] = (h * 10 + w) as f32;
                x[(h * 4 + w) * 2 + 1] = 100.0 + (h * 10 + w) as f32;
            }
        }
        let y = pixel_shuffle_idefics3(&x, 4, 4, 2, 2);
        assert_eq!(y.len(), 4 * 8);
        // Output token (0,0) gathers (0,0), (0,1), (1,0), (1,1)
        assert_eq!(&y[0..8], &[0.0, 100.0, 1.0, 101.0, 10.0, 110.0, 11.0, 111.0]);
        // Output token (1,1) gathers (2,2), (2,3), (3,2), (3,3)
        assert_eq!(&y[24..32], &[22.0, 122.0, 23.0, 123.0, 32.0, 132.0, 33.0, 133.0]);
    }

    #[test]
    fn test_base64_and_jpeg_minimal_baseline_decode() {
        assert_eq!(base64_decode("SGVsbG8gVHJ5dGUh").unwrap(), b"Hello Tryte!");
        // Minimal valid 8x8 grayscale Baseline DCT JPEG (SOI + DQT + SOF0 + DHT + SOS + EOI)
        let mut jpg = vec![0xFF, 0xD8];
        // DQT table 0: all 1s
        jpg.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]);
        jpg.extend_from_slice(&[1u8; 64]);
        // SOF0: 8-bit, 8x8, 1 component (id=1, 1x1, qt=0)
        jpg.extend_from_slice(&[0xFF, 0xC0, 0x00, 0x0B, 8, 0, 8, 0, 8, 1, 1, 0x11, 0]);
        // DHT DC table 0: 1 symbol (0x00) of bit-length 1 (code '0')
        jpg.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x14, 0x00, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00]);
        // DHT AC table 0: 1 symbol (0x00 = EOB) of bit-length 1 (code '0')
        jpg.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x14, 0x10, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00]);
        // SOS: 1 component id=1, dc=0 ac=0, Ss=0 Se=63 AhAl=0, scan data 0x00 (DC=0 + AC EOB) + EOI
        jpg.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x08, 1, 1, 0x00, 0, 63, 0, 0x00, 0xFF, 0xD9]);
        let img = RgbImage::decode_bytes(&jpg).unwrap();
        assert_eq!((img.width, img.height), (8, 8));
        // DC=0 -> level-shifted 128 gray across all 64 pixels!
        assert_eq!(img.data[0], 128);
        assert_eq!(img.data[191], 128);
    }

    #[test]
    fn test_gemma3_avg_pool_and_multi_image_prompt() {
        // 4x4 grid, d=2, scale=2 -> 2x2 avg-pooled tokens
        let mut x = vec![0.0f32; 16 * 2];
        for h in 0..4 {
            for w in 0..4 {
                x[(h * 4 + w) * 2] = (h * 4 + w) as f32;
                x[(h * 4 + w) * 2 + 1] = 10.0;
            }
        }
        let y = avg_pool_2d_gemma3(&x, 4, 4, 2, 2);
        assert_eq!(y.len(), 4 * 2);
        // Top-left 2x2 block indices: 0, 1, 4, 5 -> avg = 2.5
        assert!((y[0] - 2.5).abs() < 1e-5);
        assert!((y[1] - 10.0).abs() < 1e-5);
        // Gemma-3 multi-image prompt markers
        let mut tok = BpeTokenizer::demo_bpe();
        for s in ["<start_of_turn>", "<end_of_turn>", "<start_of_image>", "<end_of_image>"] {
            let id = tok.vocab.len() as u32;
            tok.vocab.push(s.into());
            tok.token_to_id.insert(s.into(), id);
        }
        let (pre, btw, suf) = format_multimodal_images_prompt(&tok, "Compare");
        assert!(pre.contains(&tok.token_to_id["<start_of_image>"]));
        assert!(btw.contains(&tok.token_to_id["<end_of_image>"]));
        assert!(btw.contains(&tok.token_to_id["<start_of_image>"]));
        assert!(suf.contains(&tok.token_to_id["<end_of_image>"]));
    }

    #[test]
    fn test_gemma3_mmproj_gguf_multi_image_e2e() {
        use crate::gguf::{GgmlType, GgufFile, GgufValue, GgufWriter};
        use crate::tmac::TmacPool;

        // Build a compact Gemma-3-4B-architecture mmproj GGUF (image=16, patch=4 -> 4x4=16 patches, scale=2 -> 2x2=4 visual tokens!)
        let d_vis = 32usize;
        let d_ff = 64usize;
        let d_llm = 32usize;
        let ps = 4usize;
        let img_sz = 16usize;
        let n_patches = (img_sz / ps) * (img_sz / ps); // 16

        let f32_bytes = |v: &[f32]| -> Vec<u8> {
            let mut out = Vec::with_capacity(v.len() * 4);
            for &x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
            out
        };
        let mat = |n: usize, seed: usize| -> Vec<f32> {
            (0..n).map(|i| (((i * 19 + seed * 7) % 13) as f32 - 6.0) * 0.04).collect()
        };
        let ones = vec![1.0f32; d_vis];
        let zeros = vec![0.0f32; d_vis];

        let mut w = GgufWriter::new();
        w.add_kv("general.architecture", GgufValue::Str("clip".into()));
        w.add_kv("clip.projector_type", GgufValue::Str("gemma3".into()));
        w.add_kv("clip.vision.block_count", GgufValue::U32(1));
        w.add_kv("clip.vision.embedding_length", GgufValue::U32(d_vis as u32));
        w.add_kv("clip.vision.feed_forward_length", GgufValue::U32(d_ff as u32));
        w.add_kv("clip.vision.attention.head_count", GgufValue::U32(2));
        w.add_kv("clip.vision.image_size", GgufValue::U32(img_sz as u32));
        w.add_kv("clip.vision.patch_size", GgufValue::U32(ps as u32));
        w.add_kv("clip.vision.projection_dim", GgufValue::U32(d_llm as u32));
        w.add_kv("clip.vision.projector.scale_factor", GgufValue::U32(2));
        w.add_kv("clip.vision.attention.layer_norm_epsilon", GgufValue::F32(1e-6));

        w.add_tensor("v.patch_embd.weight", vec![ps as u64, ps as u64, 3, d_vis as u64], GgmlType::F32, f32_bytes(&mat(ps * ps * 3 * d_vis, 1)));
        w.add_tensor("v.patch_embd.bias", vec![d_vis as u64], GgmlType::F32, f32_bytes(&zeros));
        w.add_tensor("v.position_embd.weight", vec![d_vis as u64, n_patches as u64], GgmlType::F32, f32_bytes(&mat(n_patches * d_vis, 2)));
        w.add_tensor("v.post_ln.weight", vec![d_vis as u64], GgmlType::F32, f32_bytes(&ones));
        w.add_tensor("v.post_ln.bias", vec![d_vis as u64], GgmlType::F32, f32_bytes(&zeros));

        w.add_tensor("v.blk.0.ln1.weight", vec![d_vis as u64], GgmlType::F32, f32_bytes(&ones));
        w.add_tensor("v.blk.0.ln1.bias", vec![d_vis as u64], GgmlType::F32, f32_bytes(&zeros));
        w.add_tensor("v.blk.0.ln2.weight", vec![d_vis as u64], GgmlType::F32, f32_bytes(&ones));
        w.add_tensor("v.blk.0.ln2.bias", vec![d_vis as u64], GgmlType::F32, f32_bytes(&zeros));
        w.add_tensor("v.blk.0.attn_q.weight", vec![d_vis as u64, d_vis as u64], GgmlType::F32, f32_bytes(&mat(d_vis * d_vis, 3)));
        w.add_tensor("v.blk.0.attn_k.weight", vec![d_vis as u64, d_vis as u64], GgmlType::F32, f32_bytes(&mat(d_vis * d_vis, 4)));
        w.add_tensor("v.blk.0.attn_v.weight", vec![d_vis as u64, d_vis as u64], GgmlType::F32, f32_bytes(&mat(d_vis * d_vis, 5)));
        w.add_tensor("v.blk.0.attn_out.weight", vec![d_vis as u64, d_vis as u64], GgmlType::F32, f32_bytes(&mat(d_vis * d_vis, 6)));
        w.add_tensor("v.blk.0.ffn_down.weight", vec![d_vis as u64, d_ff as u64], GgmlType::F32, f32_bytes(&mat(d_ff * d_vis, 7)));
        w.add_tensor("v.blk.0.ffn_up.weight", vec![d_ff as u64, d_vis as u64], GgmlType::F32, f32_bytes(&mat(d_vis * d_ff, 8)));

        // Gemma-3 multimodal projector tensors
        w.add_tensor("mm.soft_emb_norm.weight", vec![d_vis as u64], GgmlType::F32, f32_bytes(&ones));
        w.add_tensor("mm.input_projection.weight", vec![d_vis as u64, d_llm as u64], GgmlType::F32, f32_bytes(&mat(d_llm * d_vis, 9)));

        let gguf = GgufFile::parse(&w.to_bytes()).unwrap();
        let vm = ClipVisionModel::from_gguf(&gguf).unwrap();
        assert_eq!(vm.cfg.projector_type, "gemma3");
        assert!(matches!(vm.projector, VisionProjector::Gemma3 { .. }));

        let img1 = RgbImage { width: 16, height: 16, data: vec![200u8; 16 * 16 * 3] };
        let img2 = RgbImage { width: 16, height: 16, data: vec![40u8; 16 * 16 * 3] };
        let pool = TmacPool::new(2);
        let embs = vm.encode_images(&[img1, img2], &pool);
        assert_eq!(embs.len(), 2);
        assert_eq!(embs[0].0.len(), 4 * d_llm, "4x4 grid avg-pooled by 2x2 must emit 4 visual tokens");
        assert_eq!(embs[1].0.len(), 4 * d_llm);
        assert!(embs[0].0.iter().all(|x| x.is_finite()));
        assert!(embs[1].0.iter().all(|x| x.is_finite()));
        // Distinct images must yield distinct projected embeddings!
        let diff: f32 = embs[0].0.iter().zip(embs[1].0.iter()).map(|(a, b)| (a - b).abs()).sum();
        assert!(diff > 1e-3, "distinct images produced identical Gemma-3 embeddings");
    }
}
