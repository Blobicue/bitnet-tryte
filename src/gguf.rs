//! Zero-dependency GGUF v2/v3 binary parser, writer, and `llama.cpp`-exact tensor decoders:
//! - `F32` (0), `F16` (1), `Q8_0` (8), `BF16` (30)
//! - **`TQ1_0` (34)**: exact `block_tq1_0` (`48 qs + 4 qh + f16 d = 54 B / 256 weights = 1.6875 bpw`)
//! - **`TQ2_0` (35)**: exact `block_tq2_0` (`64 qs + f16 d = 66 B / 256 weights = 2.0625 bpw`)
//! - **`I2_S` (36)**: exact Microsoft `bitnet.cpp` 128-element interleaved 2-bit ternary + 32B `f32` scale trailer (`n/4 + 32` B)

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;

pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";
pub const GGUF_VERSION: u32 = 3;
pub const QK_K: usize = 256;

/// GGML tensor quantization type IDs matching `ggml.h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    IQ4_NL = 20,
    BF16 = 30,
    TQ1_0 = 34,
    TQ2_0 = 35,
    I2_S = 36,
    Unknown(u32),
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            10 => Self::Q2_K,
            11 => Self::Q3_K,
            12 => Self::Q4_K,
            13 => Self::Q5_K,
            14 => Self::Q6_K,
            20 => Self::IQ4_NL,
            30 => Self::BF16,
            34 => Self::TQ1_0,
            35 => Self::TQ2_0,
            36 => Self::I2_S,
            other => Self::Unknown(other),
        }
    }

    pub fn to_u32(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q4_1 => 3,
            Self::Q5_0 => 6,
            Self::Q5_1 => 7,
            Self::Q8_0 => 8,
            Self::Q2_K => 10,
            Self::Q3_K => 11,
            Self::Q4_K => 12,
            Self::Q5_K => 13,
            Self::Q6_K => 14,
            Self::IQ4_NL => 20,
            Self::BF16 => 30,
            Self::TQ1_0 => 34,
            Self::TQ2_0 => 35,
            Self::I2_S => 36,
            Self::Unknown(v) => v,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q2_K => "Q2_K",
            Self::Q3_K => "Q3_K",
            Self::Q4_K => "Q4_K",
            Self::Q5_K => "Q5_K",
            Self::Q6_K => "Q6_K",
            Self::IQ4_NL => "IQ4_NL",
            Self::BF16 => "BF16",
            Self::TQ1_0 => "TQ1_0",
            Self::TQ2_0 => "TQ2_0",
            Self::I2_S => "I2_S",
            Self::Unknown(_) => "UNKNOWN",
        }
    }

    /// Block element count and byte size per block (for uniform block-structured types).
    pub fn block_layout(self) -> Option<(usize, usize)> {
        match self {
            Self::F32 => Some((1, 4)),
            Self::F16 => Some((1, 2)),
            Self::Q4_0 => Some((32, 18)),
            Self::Q4_1 => Some((32, 20)),
            Self::Q5_0 => Some((32, 22)),
            Self::Q5_1 => Some((32, 24)),
            Self::Q8_0 => Some((32, 34)),
            Self::Q2_K => Some((256, 84)),
            Self::Q3_K => Some((256, 110)),
            Self::Q4_K => Some((256, 144)),
            Self::Q5_K => Some((256, 176)),
            Self::Q6_K => Some((256, 210)),
            Self::IQ4_NL => Some((32, 18)),
            Self::BF16 => Some((1, 2)),
            Self::TQ1_0 => Some((256, 54)),
            Self::TQ2_0 => Some((256, 66)),
            Self::I2_S => None, // Special tensor-level 32-byte scale trailer
            Self::Unknown(_) => None,
        }
    }

    pub fn byte_size(self, n_elements: usize) -> Option<usize> {
        if self == Self::I2_S {
            if n_elements % 4 != 0 {
                return None;
            }
            return Some(n_elements / 4 + 32);
        }
        let (blck, sz) = self.block_layout()?;
        if n_elements % blck != 0 {
            return None;
        }
        Some((n_elements / blck) * sz)
    }

    /// Byte size of one row of `cols` elements when rows are independently sliceable (`None` for `I2_S`).
    pub fn row_byte_size(self, cols: usize) -> Option<usize> {
        let (blck, sz) = self.block_layout()?;
        if cols % blck != 0 {
            return None;
        }
        Some((cols / blck) * sz)
    }
}

/// IEEE-754 half-precision (`f16`) -> `f32` conversion (zero dependencies).
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x3FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal
        let mut m = mant;
        let mut e = 127 - 14;
        while (m & 0x400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x3FF;
        return f32::from_bits(sign | (e << 23) | (m << 13));
    } else if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    let e = exp + (127 - 15);
    f32::from_bits(sign | (e << 23) | (mant << 13))
}

/// `f32` -> IEEE-754 `f16` (round-to-nearest-even).
#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (14 - new_exp);
        return sign | (m as u16);
    }
    let rounded = (mant + 0x0000_1000) >> 13;
    if rounded >= 0x400 {
        return sign | (((new_exp as u16) + 1) << 10);
    }
    sign | ((new_exp as u16) << 10) | (rounded as u16)
}

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

const POW3: [u8; 5] = [1, 3, 9, 27, 81];

/// Encode a slice of `256`-multiple FP32 weights into `llama.cpp`-exact `GGML_TYPE_TQ1_0` bytes
/// (`54 bytes / 256 weights = 1.6875 bits/weight`).
pub fn quantize_row_tq1_0(src: &[f32]) -> Vec<u8> {
    assert_eq!(src.len() % QK_K, 0, "TQ1_0 requires length multiple of 256");
    let nb = src.len() / QK_K;
    let mut out = Vec::with_capacity(nb * 54);
    for b in 0..nb {
        let blk = &src[b * QK_K..(b + 1) * QK_K];
        let mut amax = 0.0f32;
        for &v in blk {
            amax = amax.max(v.abs());
        }
        let id = if amax > 0.0 { 1.0 / amax } else { 0.0 };
        let d_f16 = f32_to_f16(amax);
        let mut qs = [0u8; 48];
        let mut qh = [0u8; 4];

        // First 32 bytes: 5*32 = 160 elements
        for m in 0..32 {
            let mut q: u16 = 0;
            for n in 0..5 {
                let xi = ((blk[m + n * 32] * id).round().clamp(-1.0, 1.0) as i32 + 1) as u16;
                q = q * 3 + xi;
            }
            qs[m] = ((q * 256 + 242) / 243) as u8;
        }
        // Next 16 bytes: 5*16 = 80 elements (offset 160)
        for m in 0..16 {
            let mut q: u16 = 0;
            for n in 0..5 {
                let xi = ((blk[160 + m + n * 16] * id).round().clamp(-1.0, 1.0) as i32 + 1) as u16;
                q = q * 3 + xi;
            }
            qs[32 + m] = ((q * 256 + 242) / 243) as u8;
        }
        // Tail 4 bytes: 4*4 = 16 elements (offset 240)
        for m in 0..4 {
            let mut q: u16 = 0;
            for n in 0..4 {
                let xi = ((blk[240 + m + n * 4] * id).round().clamp(-1.0, 1.0) as i32 + 1) as u16;
                q = q * 3 + xi;
            }
            qh[m] = ((q * 256 + 80) / 81) as u8;
        }
        out.extend_from_slice(&qs);
        out.extend_from_slice(&qh);
        out.extend_from_slice(&d_f16.to_le_bytes());
    }
    out
}

/// Encode explicit trits `{-1, 0, +1}` + per-tensor scale `d` into `llama.cpp`-exact `TQ1_0` bytes.
pub fn pack_trits_tq1_0(trits: &[i8], d: f32) -> Vec<u8> {
    assert_eq!(trits.len() % QK_K, 0, "TQ1_0 requires length multiple of 256");
    let nb = trits.len() / QK_K;
    let d_f16 = f32_to_f16(d);
    let mut out = Vec::with_capacity(nb * 54);
    for b in 0..nb {
        let blk = &trits[b * QK_K..(b + 1) * QK_K];
        let mut qs = [0u8; 48];
        let mut qh = [0u8; 4];
        for m in 0..32 {
            let mut q: u16 = 0;
            for n in 0..5 {
                let xi = (blk[m + n * 32] as i32 + 1) as u16;
                q = q * 3 + xi;
            }
            qs[m] = ((q * 256 + 242) / 243) as u8;
        }
        for m in 0..16 {
            let mut q: u16 = 0;
            for n in 0..5 {
                let xi = (blk[160 + m + n * 16] as i32 + 1) as u16;
                q = q * 3 + xi;
            }
            qs[32 + m] = ((q * 256 + 242) / 243) as u8;
        }
        for m in 0..4 {
            let mut q: u16 = 0;
            for n in 0..4 {
                let xi = (blk[240 + m + n * 4] as i32 + 1) as u16;
                q = q * 3 + xi;
            }
            qh[m] = ((q * 256 + 80) / 81) as u8;
        }
        out.extend_from_slice(&qs);
        out.extend_from_slice(&qh);
        out.extend_from_slice(&d_f16.to_le_bytes());
    }
    out
}

/// Decode `llama.cpp`-exact `TQ1_0` bytes into `(trits, per_block_scales_f32)`.
pub fn unpack_tq1_0(bytes: &[u8], n_elements: usize) -> (Vec<i8>, Vec<f32>) {
    assert_eq!(n_elements % QK_K, 0);
    let nb = n_elements / QK_K;
    assert_eq!(bytes.len(), nb * 54);
    let mut trits = vec![0i8; n_elements];
    let mut scales = Vec::with_capacity(nb);
    for b in 0..nb {
        let raw = &bytes[b * 54..(b + 1) * 54];
        let qs = &raw[0..48];
        let qh = &raw[48..52];
        let d = f16_to_f32(u16::from_le_bytes([raw[52], raw[53]]));
        scales.push(d);
        let dst = &mut trits[b * QK_K..(b + 1) * QK_K];
        let mut idx = 0usize;
        for n in 0..5 {
            for m in 0..32 {
                let q = qs[m].wrapping_mul(POW3[n]);
                let xi = (((q as u16) * 3) >> 8) as i8 - 1;
                dst[idx] = xi;
                idx += 1;
            }
        }
        for n in 0..5 {
            for m in 0..16 {
                let q = qs[32 + m].wrapping_mul(POW3[n]);
                let xi = (((q as u16) * 3) >> 8) as i8 - 1;
                dst[idx] = xi;
                idx += 1;
            }
        }
        for n in 0..4 {
            for m in 0..4 {
                let q = qh[m].wrapping_mul(POW3[n]);
                let xi = (((q as u16) * 3) >> 8) as i8 - 1;
                dst[idx] = xi;
                idx += 1;
            }
        }
    }
    (trits, scales)
}

/// Dequantize `TQ1_0` bytes directly to `Vec<f32>`.
pub fn dequantize_tq1_0(bytes: &[u8], n_elements: usize) -> Vec<f32> {
    let (trits, scales) = unpack_tq1_0(bytes, n_elements);
    let mut out = Vec::with_capacity(n_elements);
    for (bi, &d) in scales.iter().enumerate() {
        for &t in &trits[bi * QK_K..(bi + 1) * QK_K] {
            out.push((t as f32) * d);
        }
    }
    out
}

/// Pack explicit trits `{-1, 0, +1}` + scale `d` into `llama.cpp`-exact `TQ2_0` bytes
/// (`66 bytes / 256 weights = 2.0625 bits/weight`).
pub fn pack_trits_tq2_0(trits: &[i8], d: f32) -> Vec<u8> {
    assert_eq!(trits.len() % QK_K, 0);
    let nb = trits.len() / QK_K;
    let d_f16 = f32_to_f16(d);
    let mut out = Vec::with_capacity(nb * 66);
    for b in 0..nb {
        let blk = &trits[b * QK_K..(b + 1) * QK_K];
        let mut qs = [0u8; 64];
        for half in 0..2 {
            let base = half * 128;
            for m in 0..32 {
                let mut q = 0u8;
                for l in 0..4 {
                    let xi = (blk[base + m + l * 32] + 1) as u8;
                    q |= (xi & 3) << (2 * l);
                }
                qs[half * 32 + m] = q;
            }
        }
        out.extend_from_slice(&qs);
        out.extend_from_slice(&d_f16.to_le_bytes());
    }
    out
}

/// Decode `llama.cpp`-exact `TQ2_0` bytes into `(trits, per_block_scales_f32)`.
pub fn unpack_tq2_0(bytes: &[u8], n_elements: usize) -> (Vec<i8>, Vec<f32>) {
    assert_eq!(n_elements % QK_K, 0);
    let nb = n_elements / QK_K;
    assert_eq!(bytes.len(), nb * 66);
    let mut trits = vec![0i8; n_elements];
    let mut scales = Vec::with_capacity(nb);
    for b in 0..nb {
        let raw = &bytes[b * 66..(b + 1) * 66];
        let qs = &raw[0..64];
        let d = f16_to_f32(u16::from_le_bytes([raw[64], raw[65]]));
        scales.push(d);
        let dst = &mut trits[b * QK_K..(b + 1) * QK_K];
        let mut idx = 0usize;
        for half in 0..2 {
            for l in 0..4 {
                for m in 0..32 {
                    let q = ((qs[half * 32 + m] >> (l * 2)) & 3) as i8;
                    dst[idx] = q - 1;
                    idx += 1;
                }
            }
        }
    }
    (trits, scales)
}

pub fn dequantize_tq2_0(bytes: &[u8], n_elements: usize) -> Vec<f32> {
    let (trits, scales) = unpack_tq2_0(bytes, n_elements);
    let mut out = Vec::with_capacity(n_elements);
    for (bi, &d) in scales.iter().enumerate() {
        for &t in &trits[bi * QK_K..(bi + 1) * QK_K] {
            out.push((t as f32) * d);
        }
    }
    out
}

/// Pack explicit trits `{-1, 0, +1}` + tensor-level `scale` into Microsoft `bitnet.cpp`-exact
/// `GGML_TYPE_I2_S` bytes (`n/4 + 32` bytes: 128-weight interleaved 32-byte blocks + 32B tail).
pub fn pack_trits_i2_s(trits: &[i8], scale: f32) -> Vec<u8> {
    assert_eq!(trits.len() % 4, 0, "I2_S requires length multiple of 4");
    let n = trits.len();
    let packed_size = n / 4;
    let mut out = vec![0u8; packed_size + 32];
    let n_blocks = n.div_ceil(128);
    for blk in 0..n_blocks {
        let base_w = blk * 128;
        let base_b = blk * 32;
        for pos in 0..32 {
            let mut byte = 0u8;
            for grp in 0..4 {
                let idx = base_w + grp * 32 + pos;
                let q = if idx < n { (trits[idx].clamp(-1, 1) + 1) as u8 } else { 1u8 };
                byte |= (q & 3) << (6 - 2 * grp);
            }
            if base_b + pos < packed_size {
                out[base_b + pos] = byte;
            }
        }
    }
    out[packed_size..packed_size + 4].copy_from_slice(&scale.to_le_bytes());
    out
}

/// Decode Microsoft `bitnet.cpp`-exact `GGML_TYPE_I2_S` bytes (`n/4 + 32` bytes) into
/// `(trits in {-1, 0, +1}, tensor_scale_f32)`.
pub fn unpack_i2_s(bytes: &[u8], n_elements: usize) -> (Vec<i8>, f32) {
    assert_eq!(n_elements % 4, 0, "I2_S requires length multiple of 4");
    let packed_size = n_elements / 4;
    assert!(
        bytes.len() >= packed_size + 4,
        "I2_S buffer too small: {} < {}",
        bytes.len(),
        packed_size + 4
    );
    let scale = f32::from_le_bytes(bytes[packed_size..packed_size + 4].try_into().unwrap());
    let mut trits = vec![0i8; n_elements];
    let n_blocks = n_elements.div_ceil(128);
    for blk in 0..n_blocks {
        let base_w = blk * 128;
        let base_b = blk * 32;
        for pos in 0..32 {
            if base_b + pos >= packed_size {
                break;
            }
            let byte = bytes[base_b + pos];
            for grp in 0..4 {
                let idx = base_w + grp * 32 + pos;
                if idx < n_elements {
                    let q = ((byte >> (6 - 2 * grp)) & 3) as i8;
                    trits[idx] = q - 1;
                }
            }
        }
    }
    (trits, scale)
}

pub fn dequantize_i2_s(bytes: &[u8], n_elements: usize) -> Vec<f32> {
    let (trits, scale) = unpack_i2_s(bytes, n_elements);
    trits.into_iter().map(|t| (t as f32) * scale).collect()
}

/// Encode a `32`-multiple `f32` slice into `llama.cpp`-exact `GGML_TYPE_Q4_0` bytes
/// (`18 bytes / 32 weights = 4.5 bpw`: `f16 d` + 16 split-half nibble bytes).
pub fn quantize_row_q4_0(src: &[f32]) -> Vec<u8> {
    assert_eq!(src.len() % 32, 0, "Q4_0 requires length multiple of 32");
    let nb = src.len() / 32;
    let mut out = Vec::with_capacity(nb * 18);
    for b in 0..nb {
        let blk = &src[b * 32..(b + 1) * 32];
        let mut amax = 0.0f32;
        let mut max_v = 0.0f32;
        for &v in blk {
            if v.abs() > amax {
                amax = v.abs();
                max_v = v;
            }
        }
        let d = max_v / -8.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        for j in 0..16 {
            let x0 = (blk[j] * id + 8.5).floor().clamp(0.0, 15.0) as u8;
            let x1 = (blk[j + 16] * id + 8.5).floor().clamp(0.0, 15.0) as u8;
            out.push((x0 & 0x0F) | ((x1 & 0x0F) << 4));
        }
    }
    out
}

/// Dequantize `llama.cpp`-exact `GGML_TYPE_Q4_0` bytes (`18 B / 32 weights`) into `Vec<f32>`.
pub fn dequantize_q4_0(bytes: &[u8], n_elements: usize) -> Vec<f32> {
    assert_eq!(n_elements % 32, 0);
    let nb = n_elements / 32;
    assert_eq!(bytes.len(), nb * 18);
    let mut out = vec![0.0f32; n_elements];
    for b in 0..nb {
        let raw = &bytes[b * 18..(b + 1) * 18];
        let d = f16_to_f32(u16::from_le_bytes([raw[0], raw[1]]));
        let dst = &mut out[b * 32..(b + 1) * 32];
        for j in 0..16 {
            let byte = raw[2 + j];
            dst[j] = (((byte & 0x0F) as i8) - 8) as f32 * d;
            dst[j + 16] = (((byte >> 4) as i8) - 8) as f32 * d;
        }
    }
    out
}

/// Encode a `32`-multiple `f32` slice into `llama.cpp`-exact `GGML_TYPE_Q5_0` bytes
/// (`22 bytes / 32 weights = 5.50 bpw`: `f16 d` + 4B `qh` high bits + 16B split-half low nibbles).
pub fn quantize_row_q5_0(src: &[f32]) -> Vec<u8> {
    assert_eq!(src.len() % 32, 0, "Q5_0 requires length multiple of 32");
    let nb = src.len() / 32;
    let mut out = Vec::with_capacity(nb * 22);
    for b in 0..nb {
        let blk = &src[b * 32..(b + 1) * 32];
        let mut amax = 0.0f32;
        let mut max_v = 0.0f32;
        for &v in blk {
            if v.abs() > amax {
                amax = v.abs();
                max_v = v;
            }
        }
        let d = max_v / -16.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        let mut qh = 0u32;
        let mut qs = [0u8; 16];
        for j in 0..16 {
            let x0 = (blk[j] * id + 16.5).floor().clamp(0.0, 31.0) as u8;
            let x1 = (blk[j + 16] * id + 16.5).floor().clamp(0.0, 31.0) as u8;
            qs[j] = (x0 & 0x0F) | ((x1 & 0x0F) << 4);
            qh |= (((x0 >> 4) & 1) as u32) << j;
            qh |= (((x1 >> 4) & 1) as u32) << (j + 16);
        }
        out.extend_from_slice(&qh.to_le_bytes());
        out.extend_from_slice(&qs);
    }
    out
}

/// Dequantize `llama.cpp`-exact `GGML_TYPE_Q5_0` bytes (`22 B / 32 weights`) into `Vec<f32>`.
pub fn dequantize_q5_0(bytes: &[u8], n_elements: usize) -> Vec<f32> {
    assert_eq!(n_elements % 32, 0);
    let nb = n_elements / 32;
    assert_eq!(bytes.len(), nb * 22);
    let mut out = vec![0.0f32; n_elements];
    for b in 0..nb {
        let raw = &bytes[b * 22..(b + 1) * 22];
        let d = f16_to_f32(u16::from_le_bytes([raw[0], raw[1]]));
        let qh = u32::from_le_bytes([raw[2], raw[3], raw[4], raw[5]]);
        let qs = &raw[6..22];
        let dst = &mut out[b * 32..(b + 1) * 32];
        for j in 0..16 {
            let xh0 = (((qh >> j) & 1) << 4) as u8;
            let xh1 = (((qh >> (j + 16)) & 1) << 4) as u8;
            let q0 = (((qs[j] & 0x0F) | xh0) as i8) - 16;
            let q1 = (((qs[j] >> 4) | xh1) as i8) - 16;
            dst[j] = (q0 as f32) * d;
            dst[j + 16] = (q1 as f32) * d;
        }
    }
    out
}

/// Encode a `32`-multiple `f32` slice into `llama.cpp`-exact `GGML_TYPE_Q8_0` bytes
/// (`34 bytes / 32 weights = 8.5 bpw`: `f16 d` + 32 signed `i8` values).
pub fn quantize_row_q8_0(src: &[f32]) -> Vec<u8> {
    assert_eq!(src.len() % 32, 0, "Q8_0 requires length multiple of 32");
    let nb = src.len() / 32;
    let mut out = Vec::with_capacity(nb * 34);
    for b in 0..nb {
        let blk = &src[b * 32..(b + 1) * 32];
        let mut amax = 0.0f32;
        for &v in blk {
            amax = amax.max(v.abs());
        }
        let d = amax / 127.0;
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        for &v in blk {
            let q = (v * id).round().clamp(-127.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    out
}

pub fn dequantize_q8_0(bytes: &[u8], n_elements: usize) -> Vec<f32> {
    assert_eq!(n_elements % 32, 0);
    let nb = n_elements / 32;
    assert_eq!(bytes.len(), nb * 34);
    let mut out = Vec::with_capacity(n_elements);
    for b in 0..nb {
        let raw = &bytes[b * 34..(b + 1) * 34];
        let d = f16_to_f32(u16::from_le_bytes([raw[0], raw[1]]));
        for &q in &raw[2..34] {
            out.push((q as i8) as f32 * d);
        }
    }
    out
}

/// Unpack 6-bit `(scale, min)` pair `j in 0..8` from `llama.cpp` `block_q4_K.scales[12]`.
#[inline]
pub fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (d, m)
    }
}

/// Encode a `256`-multiple `f32` slice into `llama.cpp`-exact `GGML_TYPE_Q4_K` bytes
/// (`144 bytes / 256 weights = 4.50 bpw`).
pub fn quantize_row_q4_k(src: &[f32]) -> Vec<u8> {
    assert_eq!(src.len() % QK_K, 0, "Q4_K requires length multiple of 256");
    let nb = src.len() / QK_K;
    let mut out = Vec::with_capacity(nb * 144);
    for b in 0..nb {
        let blk = &src[b * QK_K..(b + 1) * QK_K];
        let mut sc_f = [0.0f32; 8];
        let mut mn_f = [0.0f32; 8];
        let mut max_sc = 0.0f32;
        let mut max_mn = 0.0f32;
        for j in 0..8 {
            let sub = &blk[j * 32..(j + 1) * 32];
            let mut lo = 0.0f32;
            let mut hi = 0.0f32;
            for &v in sub {
                if v < lo { lo = v; }
                if v > hi { hi = v; }
            }
            let min_pos = -lo;
            let scale = (hi - lo) / 15.0;
            sc_f[j] = scale;
            mn_f[j] = min_pos;
            max_sc = max_sc.max(scale);
            max_mn = max_mn.max(min_pos);
        }
        let d = max_sc / 63.0;
        let dmin = max_mn / 63.0;
        let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
        let inv_dm = if dmin > 0.0 { 1.0 / dmin } else { 0.0 };

        let mut sc_q = [0u8; 8];
        let mut mn_q = [0u8; 8];
        for j in 0..8 {
            sc_q[j] = (sc_f[j] * inv_d).round().clamp(0.0, 63.0) as u8;
            mn_q[j] = (mn_f[j] * inv_dm).round().clamp(0.0, 63.0) as u8;
        }

        let mut scales = [0u8; 12];
        for j in 0..4 {
            scales[j] = (sc_q[j] & 63) | ((sc_q[j + 4] >> 4) << 6);
            scales[j + 4] = (mn_q[j] & 63) | ((mn_q[j + 4] >> 4) << 6);
            scales[j + 8] = (sc_q[j + 4] & 0x0F) | ((mn_q[j + 4] & 0x0F) << 4);
        }

        let d_f16 = f32_to_f16(d);
        let dmin_f16 = f32_to_f16(dmin);
        let d_eff = f16_to_f32(d_f16);
        let dm_eff = f16_to_f32(dmin_f16);

        let mut qs = [0u8; 128];
        for chunk in 0..4 {
            let is = chunk * 2;
            let d1 = d_eff * (sc_q[is] as f32);
            let m1 = dm_eff * (mn_q[is] as f32);
            let d2 = d_eff * (sc_q[is + 1] as f32);
            let m2 = dm_eff * (mn_q[is + 1] as f32);
            let id1 = if d1 > 0.0 { 1.0 / d1 } else { 0.0 };
            let id2 = if d2 > 0.0 { 1.0 / d2 } else { 0.0 };
            for l in 0..32 {
                let q1 = ((blk[chunk * 64 + l] + m1) * id1).round().clamp(0.0, 15.0) as u8;
                let q2 = ((blk[chunk * 64 + 32 + l] + m2) * id2).round().clamp(0.0, 15.0) as u8;
                qs[chunk * 32 + l] = (q1 & 0x0F) | ((q2 & 0x0F) << 4);
            }
        }
        out.extend_from_slice(&d_f16.to_le_bytes());
        out.extend_from_slice(&dmin_f16.to_le_bytes());
        out.extend_from_slice(&scales);
        out.extend_from_slice(&qs);
    }
    out
}

/// Unpack 16 signed 6-bit scales (`-32..=31`) from `llama.cpp` `block_q3_K.scales[12]`.
#[inline]
pub fn unpack_q3_k_scales(scales: &[u8]) -> [i8; 16] {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    let a0 = u32::from_le_bytes([scales[0], scales[1], scales[2], scales[3]]);
    let a1 = u32::from_le_bytes([scales[4], scales[5], scales[6], scales[7]]);
    let tmp = u32::from_le_bytes([scales[8], scales[9], scales[10], scales[11]]);
    let aux = [
        (a0 & KMASK2) | ((tmp & KMASK1) << 4),
        (a1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4),
        ((a0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4),
        ((a1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4),
    ];
    let mut out = [0i8; 16];
    for i in 0..4 {
        let b = aux[i].to_le_bytes();
        for j in 0..4 {
            out[i * 4 + j] = (b[j] as i8).wrapping_sub(32);
        }
    }
    out
}

/// Encode a `256`-multiple `f32` slice into `llama.cpp`-exact `GGML_TYPE_Q3_K` bytes
/// (`110 bytes / 256 weights = 3.4375 bpw`).
pub fn quantize_row_q3_k(src: &[f32]) -> Vec<u8> {
    assert_eq!(src.len() % QK_K, 0, "Q3_K requires length multiple of 256");
    let nb = src.len() / QK_K;
    let mut out = Vec::with_capacity(nb * 110);
    for b in 0..nb {
        let blk = &src[b * QK_K..(b + 1) * QK_K];
        let mut sc_f = [0.0f32; 16];
        let mut max_sc = 0.0f32;
        for j in 0..16 {
            let sub = &blk[j * 16..(j + 1) * 16];
            let mut amax = 0.0f32;
            for &v in sub {
                amax = amax.max(v.abs());
            }
            sc_f[j] = amax / 3.5;
            max_sc = max_sc.max(sc_f[j]);
        }
        let d = max_sc / 31.0;
        let d_f16 = f32_to_f16(d);
        let d_eff = f16_to_f32(d_f16);
        let inv_d = if d_eff > 0.0 { 1.0 / d_eff } else { 0.0 };

        let mut sc_i = [0i8; 16];
        for j in 0..16 {
            sc_i[j] = (sc_f[j] * inv_d).round().clamp(-32.0, 31.0) as i8;
        }
        let mut scales = [0u8; 12];
        for j in 0..16 {
            let s = (sc_i[j] as i16 + 32) as u8;
            if j < 8 {
                scales[j] |= s & 0x0F;
            } else {
                scales[j - 8] |= (s & 0x0F) << 4;
            }
            scales[8 + (j % 4)] |= ((s >> 4) & 3) << (2 * (j / 4));
        }

        let mut hmask = [0u8; 32];
        let mut qs = [0u8; 64];
        for half in 0..2 {
            let mut m = 1u8 << (half * 4);
            for sh_i in 0..4 {
                let shift = sh_i * 2;
                let base = half * 128 + sh_i * 32;
                let is_base = half * 8 + sh_i * 2;
                for l in 0..32 {
                    let is = is_base + (l / 16);
                    let dl = d_eff * (sc_i[is] as f32);
                    let q = if dl.abs() > 1e-12 {
                        (blk[base + l] / dl).round().clamp(-4.0, 3.0) as i8
                    } else {
                        0
                    };
                    let uq = (q + 4) as u8; // 0..=7
                    qs[half * 32 + l] |= (uq & 3) << shift;
                    if (uq & 4) != 0 {
                        hmask[l] |= m;
                    }
                }
                m <<= 1;
            }
        }
        out.extend_from_slice(&hmask);
        out.extend_from_slice(&qs);
        out.extend_from_slice(&scales);
        out.extend_from_slice(&d_f16.to_le_bytes());
    }
    out
}

/// Dequantize `llama.cpp`-exact `GGML_TYPE_Q3_K` bytes (`110 B / 256 weights`) into `Vec<f32>`.
pub fn dequantize_q3_k(bytes: &[u8], n_elements: usize) -> Vec<f32> {
    assert_eq!(n_elements % QK_K, 0);
    let nb = n_elements / QK_K;
    assert_eq!(bytes.len(), nb * 110);
    let mut out = vec![0.0f32; n_elements];
    for b in 0..nb {
        let raw = &bytes[b * 110..(b + 1) * 110];
        let hmask = &raw[0..32];
        let qs = &raw[32..96];
        let sc = unpack_q3_k_scales(&raw[96..108]);
        let d = f16_to_f32(u16::from_le_bytes([raw[108], raw[109]]));
        let dst = &mut out[b * QK_K..(b + 1) * QK_K];
        for half in 0..2 {
            let mut m = 1u8 << (half * 4);
            let q = &qs[half * 32..(half + 1) * 32];
            for sh_i in 0..4 {
                let shift = sh_i * 2;
                let base = half * 128 + sh_i * 32;
                let is_base = half * 8 + sh_i * 2;
                for l in 0..32 {
                    let is = is_base + (l / 16);
                    let dl = d * (sc[is] as f32);
                    let q3 = (((q[l] >> shift) & 3) as i8) - if (hmask[l] & m) != 0 { 0 } else { 4 };
                    dst[base + l] = dl * (q3 as f32);
                }
                m <<= 1;
            }
        }
    }
    out
}

/// Encode a `256`-multiple `f32` slice into `llama.cpp`-exact `GGML_TYPE_Q5_K` bytes
/// (`176 bytes / 256 weights = 5.50 bpw`).
pub fn quantize_row_q5_k(src: &[f32]) -> Vec<u8> {
    assert_eq!(src.len() % QK_K, 0, "Q5_K requires length multiple of 256");
    let nb = src.len() / QK_K;
    let mut out = Vec::with_capacity(nb * 176);
    for b in 0..nb {
        let blk = &src[b * QK_K..(b + 1) * QK_K];
        let mut sc_f = [0.0f32; 8];
        let mut mn_f = [0.0f32; 8];
        let mut max_sc = 0.0f32;
        let mut max_mn = 0.0f32;
        for j in 0..8 {
            let sub = &blk[j * 32..(j + 1) * 32];
            let mut lo = 0.0f32;
            let mut hi = 0.0f32;
            for &v in sub {
                if v < lo { lo = v; }
                if v > hi { hi = v; }
            }
            let min_pos = -lo;
            let scale = (hi - lo) / 31.0;
            sc_f[j] = scale;
            mn_f[j] = min_pos;
            max_sc = max_sc.max(scale);
            max_mn = max_mn.max(min_pos);
        }
        let d = max_sc / 63.0;
        let dmin = max_mn / 63.0;
        let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
        let inv_dm = if dmin > 0.0 { 1.0 / dmin } else { 0.0 };
        let mut sc_q = [0u8; 8];
        let mut mn_q = [0u8; 8];
        for j in 0..8 {
            sc_q[j] = (sc_f[j] * inv_d).round().clamp(0.0, 63.0) as u8;
            mn_q[j] = (mn_f[j] * inv_dm).round().clamp(0.0, 63.0) as u8;
        }
        let mut scales = [0u8; 12];
        for j in 0..4 {
            scales[j] = (sc_q[j] & 63) | ((sc_q[j + 4] >> 4) << 6);
            scales[j + 4] = (mn_q[j] & 63) | ((mn_q[j + 4] >> 4) << 6);
            scales[j + 8] = (sc_q[j + 4] & 0x0F) | ((mn_q[j + 4] & 0x0F) << 4);
        }
        let d_f16 = f32_to_f16(d);
        let dmin_f16 = f32_to_f16(dmin);
        let d_eff = f16_to_f32(d_f16);
        let dm_eff = f16_to_f32(dmin_f16);
        let mut qh = [0u8; 32];
        let mut qs = [0u8; 128];
        for chunk in 0..4 {
            let is = chunk * 2;
            let d1 = d_eff * (sc_q[is] as f32);
            let m1 = dm_eff * (mn_q[is] as f32);
            let d2 = d_eff * (sc_q[is + 1] as f32);
            let m2 = dm_eff * (mn_q[is + 1] as f32);
            let id1 = if d1 > 0.0 { 1.0 / d1 } else { 0.0 };
            let id2 = if d2 > 0.0 { 1.0 / d2 } else { 0.0 };
            let u1 = 1u8 << (chunk * 2);
            let u2 = 1u8 << (chunk * 2 + 1);
            for l in 0..32 {
                let q1 = ((blk[chunk * 64 + l] + m1) * id1).round().clamp(0.0, 31.0) as u8;
                let q2 = ((blk[chunk * 64 + 32 + l] + m2) * id2).round().clamp(0.0, 31.0) as u8;
                qs[chunk * 32 + l] = (q1 & 0x0F) | ((q2 & 0x0F) << 4);
                if (q1 & 16) != 0 { qh[l] |= u1; }
                if (q2 & 16) != 0 { qh[l] |= u2; }
            }
        }
        out.extend_from_slice(&d_f16.to_le_bytes());
        out.extend_from_slice(&dmin_f16.to_le_bytes());
        out.extend_from_slice(&scales);
        out.extend_from_slice(&qh);
        out.extend_from_slice(&qs);
    }
    out
}

/// Dequantize `llama.cpp`-exact `GGML_TYPE_Q5_K` bytes (`176 B / 256 weights`) into `Vec<f32>`.
pub fn dequantize_q5_k(bytes: &[u8], n_elements: usize) -> Vec<f32> {
    assert_eq!(n_elements % QK_K, 0);
    let nb = n_elements / QK_K;
    assert_eq!(bytes.len(), nb * 176);
    let mut out = vec![0.0f32; n_elements];
    for b in 0..nb {
        let raw = &bytes[b * 176..(b + 1) * 176];
        let d = f16_to_f32(u16::from_le_bytes([raw[0], raw[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([raw[2], raw[3]]));
        let scales = &raw[4..16];
        let qh = &raw[16..48];
        let qs = &raw[48..176];
        let dst = &mut out[b * QK_K..(b + 1) * QK_K];
        for chunk in 0..4 {
            let is = chunk * 2;
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d1 = d * (sc1 as f32);
            let min1 = dmin * (m1 as f32);
            let d2 = d * (sc2 as f32);
            let min2 = dmin * (m2 as f32);
            let u1 = 1u8 << (chunk * 2);
            let u2 = 1u8 << (chunk * 2 + 1);
            let q = &qs[chunk * 32..(chunk + 1) * 32];
            for l in 0..32 {
                let hi1 = if (qh[l] & u1) != 0 { 16 } else { 0 };
                let hi2 = if (qh[l] & u2) != 0 { 16 } else { 0 };
                dst[chunk * 64 + l] = d1 * (((q[l] & 0x0F) + hi1) as f32) - min1;
                dst[chunk * 64 + 32 + l] = d2 * (((q[l] >> 4) + hi2) as f32) - min2;
            }
        }
    }
    out
}

/// Encode a `256`-multiple `f32` slice into `llama.cpp`-exact `GGML_TYPE_Q2_K` bytes
/// (`84 bytes / 256 weights = 2.625 bpw`).
pub fn quantize_row_q2_k(src: &[f32]) -> Vec<u8> {
    assert_eq!(src.len() % QK_K, 0, "Q2_K requires length multiple of 256");
    let nb = src.len() / QK_K;
    let mut out = Vec::with_capacity(nb * 84);
    for b in 0..nb {
        let blk = &src[b * QK_K..(b + 1) * QK_K];
        let mut sub_s = [0.0f32; 16];
        let mut sub_m = [0.0f32; 16];
        let mut max_s = 0.0f32;
        let mut max_m = 0.0f32;
        for ib in 0..16 {
            let mut mn = f32::INFINITY;
            let mut mx = f32::NEG_INFINITY;
            for i in 0..16 {
                let v = blk[ib * 16 + i];
                mn = mn.min(v);
                mx = mx.max(v);
            }
            let min_neg = (-mn).max(0.0);
            let scale = (mx + min_neg) / 3.0;
            sub_s[ib] = scale;
            sub_m[ib] = min_neg;
            max_s = max_s.max(scale);
            max_m = max_m.max(min_neg);
        }
        let d = max_s / 15.0;
        let dmin = max_m / 15.0;
        let d_f16 = f32_to_f16(d);
        let dmin_f16 = f32_to_f16(dmin);
        let d_eff = f16_to_f32(d_f16);
        let dm_eff = f16_to_f32(dmin_f16);
        let inv_d = if d_eff > 0.0 { 1.0 / d_eff } else { 0.0 };
        let inv_dm = if dm_eff > 0.0 { 1.0 / dm_eff } else { 0.0 };

        let mut scales = [0u8; 16];
        let mut q_all = [0u8; 256];
        for ib in 0..16 {
            let sc = (sub_s[ib] * inv_d).round().clamp(0.0, 15.0) as u8;
            let m = (sub_m[ib] * inv_dm).round().clamp(0.0, 15.0) as u8;
            scales[ib] = (sc & 0x0F) | ((m & 0x0F) << 4);
            let dl = d_eff * (sc as f32);
            let ml = dm_eff * (m as f32);
            let inv_dl = if dl > 0.0 { 1.0 / dl } else { 0.0 };
            for i in 0..16 {
                q_all[ib * 16 + i] = ((blk[ib * 16 + i] + ml) * inv_dl).round().clamp(0.0, 3.0) as u8;
            }
        }

        let mut qs = [0u8; 64];
        for half in 0..2 {
            let q = &mut qs[half * 32..(half + 1) * 32];
            for j in 0..4 {
                let shift = j * 2;
                let base0 = half * 128 + j * 32;
                for l in 0..16 {
                    q[l] |= (q_all[base0 + l] & 3) << shift;
                    q[l + 16] |= (q_all[base0 + 16 + l] & 3) << shift;
                }
            }
        }
        out.extend_from_slice(&scales);
        out.extend_from_slice(&qs);
        out.extend_from_slice(&d_f16.to_le_bytes());
        out.extend_from_slice(&dmin_f16.to_le_bytes());
    }
    out
}

/// Dequantize `llama.cpp`-exact `GGML_TYPE_Q4_1` bytes (`20 B / 32 weights = 5.0 bpw`) into `Vec<f32>`.
pub fn dequantize_q4_1(bytes: &[u8], n_elements: usize) -> Vec<f32> {
    assert_eq!(n_elements % 32, 0);
    let nb = n_elements / 32;
    assert_eq!(bytes.len(), nb * 20);
    let mut out = vec![0.0f32; n_elements];
    for b in 0..nb {
        let raw = &bytes[b * 20..(b + 1) * 20];
        let d = f16_to_f32(u16::from_le_bytes([raw[0], raw[1]]));
        let m = f16_to_f32(u16::from_le_bytes([raw[2], raw[3]]));
        let qs = &raw[4..20];
        let dst = &mut out[b * 32..(b + 1) * 32];
        for j in 0..16 {
            let x0 = (qs[j] & 0x0F) as f32;
            let x1 = (qs[j] >> 4) as f32;
            dst[j] = x0 * d + m;
            dst[j + 16] = x1 * d + m;
        }
    }
    out
}

/// Dequantize `llama.cpp`-exact `GGML_TYPE_Q5_1` bytes (`24 B / 32 weights = 6.0 bpw`) into `Vec<f32>`.
pub fn dequantize_q5_1(bytes: &[u8], n_elements: usize) -> Vec<f32> {
    assert_eq!(n_elements % 32, 0);
    let nb = n_elements / 32;
    assert_eq!(bytes.len(), nb * 24);
    let mut out = vec![0.0f32; n_elements];
    for b in 0..nb {
        let raw = &bytes[b * 24..(b + 1) * 24];
        let d = f16_to_f32(u16::from_le_bytes([raw[0], raw[1]]));
        let m = f16_to_f32(u16::from_le_bytes([raw[2], raw[3]]));
        let qh = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
        let qs = &raw[8..24];
        let dst = &mut out[b * 32..(b + 1) * 32];
        for j in 0..16 {
            let hi0 = ((qh >> j) & 1) << 4;
            let hi1 = ((qh >> (j + 16)) & 1) << 4;
            let x0 = ((qs[j] & 0x0F) as u32 | hi0) as f32;
            let x1 = ((qs[j] >> 4) as u32 | hi1) as f32;
            dst[j] = x0 * d + m;
            dst[j + 16] = x1 * d + m;
        }
    }
    out
}

/// Exact `llama.cpp` non-linear 4-bit centroid table for `GGML_TYPE_IQ4_NL`.
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Dequantize `llama.cpp`-exact `GGML_TYPE_IQ4_NL` bytes (`18 B / 32 weights = 4.5 bpw`) into `Vec<f32>`.
pub fn dequantize_iq4_nl(bytes: &[u8], n_elements: usize) -> Vec<f32> {
    assert_eq!(n_elements % 32, 0);
    let nb = n_elements / 32;
    assert_eq!(bytes.len(), nb * 18);
    let mut out = vec![0.0f32; n_elements];
    for b in 0..nb {
        let raw = &bytes[b * 18..(b + 1) * 18];
        let d = f16_to_f32(u16::from_le_bytes([raw[0], raw[1]]));
        let qs = &raw[2..18];
        let dst = &mut out[b * 32..(b + 1) * 32];
        for j in 0..16 {
            let x0 = KVALUES_IQ4NL[(qs[j] & 0x0F) as usize] as f32;
            let x1 = KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32;
            dst[j] = x0 * d;
            dst[j + 16] = x1 * d;
        }
    }
    out
}

/// Dequantize `llama.cpp`-exact `GGML_TYPE_Q2_K` bytes (`84 B / 256 weights`) into `Vec<f32>`.
pub fn dequantize_q2_k(bytes: &[u8], n_elements: usize) -> Vec<f32> {
    assert_eq!(n_elements % QK_K, 0);
    let nb = n_elements / QK_K;
    assert_eq!(bytes.len(), nb * 84);
    let mut out = vec![0.0f32; n_elements];
    for b in 0..nb {
        let raw = &bytes[b * 84..(b + 1) * 84];
        let scales = &raw[0..16];
        let qs = &raw[16..80];
        let d = f16_to_f32(u16::from_le_bytes([raw[80], raw[81]]));
        let dmin = f16_to_f32(u16::from_le_bytes([raw[82], raw[83]]));
        let dst = &mut out[b * QK_K..(b + 1) * QK_K];
        let mut is = 0usize;
        let mut pos = 0usize;
        for half in 0..2 {
            let q = &qs[half * 32..(half + 1) * 32];
            for j in 0..4 {
                let shift = j * 2;
                let sc0 = scales[is];
                is += 1;
                let dl0 = d * ((sc0 & 0x0F) as f32);
                let ml0 = dmin * ((sc0 >> 4) as f32);
                for l in 0..16 {
                    dst[pos] = dl0 * (((q[l] >> shift) & 3) as f32) - ml0;
                    pos += 1;
                }
                let sc1 = scales[is];
                is += 1;
                let dl1 = d * ((sc1 & 0x0F) as f32);
                let ml1 = dmin * ((sc1 >> 4) as f32);
                for l in 0..16 {
                    dst[pos] = dl1 * (((q[l + 16] >> shift) & 3) as f32) - ml1;
                    pos += 1;
                }
            }
        }
    }
    out
}

/// Dequantize `llama.cpp`-exact `GGML_TYPE_Q4_K` bytes (`144 B / 256 weights`) into `Vec<f32>`.
pub fn dequantize_q4_k(bytes: &[u8], n_elements: usize) -> Vec<f32> {
    assert_eq!(n_elements % QK_K, 0);
    let nb = n_elements / QK_K;
    assert_eq!(bytes.len(), nb * 144);
    let mut out = vec![0.0f32; n_elements];
    for b in 0..nb {
        let raw = &bytes[b * 144..(b + 1) * 144];
        let d = f16_to_f32(u16::from_le_bytes([raw[0], raw[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([raw[2], raw[3]]));
        let scales = &raw[4..16];
        let qs = &raw[16..144];
        let dst = &mut out[b * QK_K..(b + 1) * QK_K];
        for chunk in 0..4 {
            let is = chunk * 2;
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d1 = d * (sc1 as f32);
            let min1 = dmin * (m1 as f32);
            let d2 = d * (sc2 as f32);
            let min2 = dmin * (m2 as f32);
            let q = &qs[chunk * 32..(chunk + 1) * 32];
            for l in 0..32 {
                dst[chunk * 64 + l] = d1 * ((q[l] & 0x0F) as f32) - min1;
                dst[chunk * 64 + 32 + l] = d2 * ((q[l] >> 4) as f32) - min2;
            }
        }
    }
    out
}

/// Encode a `256`-multiple `f32` slice into `llama.cpp`-exact `GGML_TYPE_Q6_K` bytes
/// (`210 bytes / 256 weights = 6.5625 bpw`).
pub fn quantize_row_q6_k(src: &[f32]) -> Vec<u8> {
    assert_eq!(src.len() % QK_K, 0, "Q6_K requires length multiple of 256");
    let nb = src.len() / QK_K;
    let mut out = Vec::with_capacity(nb * 210);
    for b in 0..nb {
        let blk = &src[b * QK_K..(b + 1) * QK_K];
        let mut sub_scales = [0.0f32; 16];
        let mut max_abs_s = 0.0f32;
        for ib in 0..16 {
            let mut amax = 0.0f32;
            for i in 0..16 {
                amax = amax.max(blk[ib * 16 + i].abs());
            }
            let s = amax / 31.0;
            sub_scales[ib] = s;
            max_abs_s = max_abs_s.max(s);
        }
        let d = max_abs_s / 127.0;
        let d_f16 = f32_to_f16(d);
        let d_eff = f16_to_f32(d_f16);
        let inv_d = if d_eff > 0.0 { 1.0 / d_eff } else { 0.0 };

        let mut scales = [0i8; 16];
        let mut q_all = [0u8; 256];
        for ib in 0..16 {
            let sc = (sub_scales[ib] * inv_d).round().clamp(-127.0, 127.0) as i8;
            scales[ib] = sc;
            let eff = d_eff * (sc as f32);
            let inv_e = if eff != 0.0 { 1.0 / eff } else { 0.0 };
            for i in 0..16 {
                let q = ((blk[ib * 16 + i] * inv_e).round().clamp(-32.0, 31.0) as i32 + 32) as u8;
                q_all[ib * 16 + i] = q;
            }
        }

        let mut ql = [0u8; 128];
        let mut qh = [0u8; 64];
        for half in 0..2 {
            let n = half * 128;
            let ql_off = half * 64;
            let qh_off = half * 32;
            for l in 0..32 {
                let q1 = q_all[n + l];
                let q2 = q_all[n + l + 32];
                let q3 = q_all[n + l + 64];
                let q4 = q_all[n + l + 96];
                ql[ql_off + l] = (q1 & 0x0F) | ((q3 & 0x0F) << 4);
                ql[ql_off + l + 32] = (q2 & 0x0F) | ((q4 & 0x0F) << 4);
                qh[qh_off + l] = ((q1 >> 4) & 3)
                    | (((q2 >> 4) & 3) << 2)
                    | (((q3 >> 4) & 3) << 4)
                    | (((q4 >> 4) & 3) << 6);
            }
        }
        out.extend_from_slice(&ql);
        out.extend_from_slice(&qh);
        for &s in &scales {
            out.push(s as u8);
        }
        out.extend_from_slice(&d_f16.to_le_bytes());
    }
    out
}

/// Dequantize `llama.cpp`-exact `GGML_TYPE_Q6_K` bytes (`210 B / 256 weights`) into `Vec<f32>`.
pub fn dequantize_q6_k(bytes: &[u8], n_elements: usize) -> Vec<f32> {
    assert_eq!(n_elements % QK_K, 0);
    let nb = n_elements / QK_K;
    assert_eq!(bytes.len(), nb * 210);
    let mut out = vec![0.0f32; n_elements];
    for b in 0..nb {
        let raw = &bytes[b * 210..(b + 1) * 210];
        let ql = &raw[0..128];
        let qh = &raw[128..192];
        let scales = &raw[192..208];
        let d = f16_to_f32(u16::from_le_bytes([raw[208], raw[209]]));
        let dst = &mut out[b * QK_K..(b + 1) * QK_K];
        for half in 0..2 {
            let n = half * 128;
            let ql_h = &ql[half * 64..(half + 1) * 64];
            let qh_h = &qh[half * 32..(half + 1) * 32];
            let sc_h = &scales[half * 8..(half + 1) * 8];
            for l in 0..32 {
                let is = l / 16;
                let q1 = (((ql_h[l] & 0x0F) | (((qh_h[l]) & 3) << 4)) as i8) - 32;
                let q2 = (((ql_h[l + 32] & 0x0F) | (((qh_h[l] >> 2) & 3) << 4)) as i8) - 32;
                let q3 = (((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 3) << 4)) as i8) - 32;
                let q4 = (((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 3) << 4)) as i8) - 32;
                dst[n + l] = d * (sc_h[is] as i8 as f32) * (q1 as f32);
                dst[n + l + 32] = d * (sc_h[is + 2] as i8 as f32) * (q2 as f32);
                dst[n + l + 64] = d * (sc_h[is + 4] as i8 as f32) * (q3 as f32);
                dst[n + l + 96] = d * (sc_h[is + 6] as i8 as f32) * (q4 as f32);
            }
        }
    }
    out
}

// ============================================================================
// GGUF v2/v3 Metadata Values, Tensor Descriptors & Container Parser/Writer
// ============================================================================

#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    Array(u32, Vec<GgufValue>),
}

impl GgufValue {
    pub fn type_id(&self) -> u32 {
        match self {
            Self::U8(_) => 0,
            Self::I8(_) => 1,
            Self::U16(_) => 2,
            Self::I16(_) => 3,
            Self::U32(_) => 4,
            Self::I32(_) => 5,
            Self::F32(_) => 6,
            Self::Bool(_) => 7,
            Self::Str(_) => 8,
            Self::Array(_, _) => 9,
            Self::U64(_) => 10,
            Self::I64(_) => 11,
            Self::F64(_) => 12,
        }
    }

    pub fn as_u32(&self) -> Option<u32> {
        match *self {
            Self::U32(v) => Some(v),
            Self::I32(v) if v >= 0 => Some(v as u32),
            Self::U64(v) => u32::try_from(v).ok(),
            Self::I64(v) if v >= 0 => u32::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_str_array(&self) -> Option<Vec<String>> {
        match self {
            Self::Array(8, items) => items.iter().map(|v| v.as_str().map(|s| s.to_string())).collect(),
            _ => None,
        }
    }

    pub fn as_f32_array(&self) -> Option<Vec<f32>> {
        match self {
            Self::Array(6, items) => items.iter().map(|v| v.as_f32()).collect(),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    /// GGML dimensions (`dims[0]` = innermost/cols, `dims[1]` = rows for 2D weight `[out, in]`!).
    pub dims: Vec<u64>,
    pub dtype: GgmlType,
    pub offset: u64,
}

impl GgufTensorInfo {
    pub fn n_elements(&self) -> usize {
        self.dims.iter().fold(1usize, |acc, &d| acc * (d as usize))
    }

    pub fn byte_size(&self) -> Option<usize> {
        self.dtype.byte_size(self.n_elements())
    }
}

/// Complete parsed GGUF file in memory.
#[derive(Debug, Clone)]
pub struct GgufFile {
    pub version: u32,
    pub alignment: usize,
    pub metadata: BTreeMap<String, GgufValue>,
    pub tensors: Vec<GgufTensorInfo>,
    pub data_offset: usize,
    pub raw_data: Vec<u8>,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn read_bytes(&mut self, n: usize) -> io::Result<&'a [u8]> {
        if self.pos + n > self.buf.len() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated GGUF stream"));
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u8(&mut self) -> io::Result<u8> { Ok(self.read_bytes(1)?[0]) }
    fn i8(&mut self) -> io::Result<i8> { Ok(self.u8()? as i8) }
    fn u16(&mut self) -> io::Result<u16> { Ok(u16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap())) }
    fn i16(&mut self) -> io::Result<i16> { Ok(i16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap())) }
    fn u32(&mut self) -> io::Result<u32> { Ok(u32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap())) }
    fn i32(&mut self) -> io::Result<i32> { Ok(i32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap())) }
    fn u64(&mut self) -> io::Result<u64> { Ok(u64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap())) }
    fn i64(&mut self) -> io::Result<i64> { Ok(i64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap())) }
    fn f32(&mut self) -> io::Result<f32> { Ok(f32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap())) }
    fn f64(&mut self) -> io::Result<f64> { Ok(f64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap())) }
    fn str(&mut self) -> io::Result<String> {
        let len = self.u64()? as usize;
        let b = self.read_bytes(len)?;
        Ok(String::from_utf8_lossy(b).into_owned())
    }
    fn value(&mut self, ty: u32) -> io::Result<GgufValue> {
        match ty {
            0 => Ok(GgufValue::U8(self.u8()?)),
            1 => Ok(GgufValue::I8(self.i8()?)),
            2 => Ok(GgufValue::U16(self.u16()?)),
            3 => Ok(GgufValue::I16(self.i16()?)),
            4 => Ok(GgufValue::U32(self.u32()?)),
            5 => Ok(GgufValue::I32(self.i32()?)),
            6 => Ok(GgufValue::F32(self.f32()?)),
            7 => Ok(GgufValue::Bool(self.u8()? != 0)),
            8 => Ok(GgufValue::Str(self.str()?)),
            9 => {
                let elem_ty = self.u32()?;
                let len = self.u64()? as usize;
                let mut items = Vec::with_capacity(len.min(65536));
                for _ in 0..len {
                    items.push(self.value(elem_ty)?);
                }
                Ok(GgufValue::Array(elem_ty, items))
            }
            10 => Ok(GgufValue::U64(self.u64()?)),
            11 => Ok(GgufValue::I64(self.i64()?)),
            12 => Ok(GgufValue::F64(self.f64()?)),
            other => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unknown GGUF metadata type {other}"),
            )),
        }
    }
}

impl GgufFile {
    /// Load and parse a `.gguf` file (v2 or v3) from disk without doubling RAM for the tensor payload.
    pub fn load(path: &Path) -> io::Result<Self> {
        let mut f = File::open(path)?;
        let file_len = f.metadata()?.len() as usize;
        // Read header chunk first (expands automatically if metadata > 24 MiB)
        let mut head_cap = file_len.min(24 * 1024 * 1024);
        loop {
            f.seek(SeekFrom::Start(0))?;
            let mut head = vec![0u8; head_cap];
            f.read_exact(&mut head)?;
            match Self::parse_header(&head) {
                Ok((version, alignment, metadata, tensors, data_offset)) => {
                    if data_offset > file_len {
                        return Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            "truncated GGUF tensor section",
                        ));
                    }
                    let payload_len = file_len - data_offset;
                    let mut raw_data = vec![0u8; payload_len];
                    f.seek(SeekFrom::Start(data_offset as u64))?;
                    f.read_exact(&mut raw_data)?;
                    return Ok(Self {
                        version,
                        alignment,
                        metadata,
                        tensors,
                        data_offset,
                        raw_data,
                    });
                }
                Err(e) if e.kind() == io::ErrorKind::UnexpectedEof && head_cap < file_len => {
                    head_cap = (head_cap * 2).min(file_len);
                }
                Err(e) => return Err(e),
            }
        }
    }

    fn parse_header(
        buf: &[u8],
    ) -> io::Result<(u32, usize, BTreeMap<String, GgufValue>, Vec<GgufTensorInfo>, usize)> {
        let mut c = Cursor { buf, pos: 0 };
        if c.read_bytes(4)? != GGUF_MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid GGUF magic"));
        }
        let version = c.u32()?;
        if version != 2 && version != 3 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported GGUF version {version} (expected 2 or 3)"),
            ));
        }
        let n_tensors = c.u64()? as usize;
        let n_kv = c.u64()? as usize;

        let mut metadata = BTreeMap::new();
        for _ in 0..n_kv {
            let key = c.str()?;
            let ty = c.u32()?;
            let val = c.value(ty)?;
            metadata.insert(key, val);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_u32())
            .map(|v| v as usize)
            .unwrap_or(32)
            .max(1);

        let mut tensors = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = c.str()?;
            let n_dims = c.u32()? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(c.u64()?);
            }
            let dtype = GgmlType::from_u32(c.u32()?);
            let offset = c.u64()?;
            tensors.push(GgufTensorInfo { name, dims, dtype, offset });
        }

        let rem = c.pos % alignment;
        let data_offset = if rem == 0 { c.pos } else { c.pos + (alignment - rem) };
        Ok((version, alignment, metadata, tensors, data_offset))
    }

    /// Parse a GGUF v2/v3 byte buffer.
    pub fn parse(buf: &[u8]) -> io::Result<Self> {
        let (version, alignment, metadata, tensors, data_offset) = Self::parse_header(buf)?;
        if data_offset > buf.len() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated GGUF tensor section"));
        }
        let raw_data = buf[data_offset..].to_vec();
        Ok(Self { version, alignment, metadata, tensors, data_offset, raw_data })
    }

    /// Parse ONLY the GGUF v2/v3 metadata + tensor descriptors from a leading header slice
    /// (allowing multi-GB `.gguf` inspection in WASM from just the first few MB!).
    pub fn parse_header_only(buf: &[u8]) -> io::Result<Self> {
        let (version, alignment, metadata, tensors, data_offset) = Self::parse_header(buf)?;
        Ok(Self { version, alignment, metadata, tensors, data_offset, raw_data: Vec::new() })
    }

    pub fn tensor_info(&self, name: &str) -> Option<&GgufTensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    pub fn tensor_bytes(&self, info: &GgufTensorInfo) -> io::Result<&[u8]> {
        let sz = info.byte_size().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported dtype {:?} for tensor {}", info.dtype, info.name),
            )
        })?;
        let start = info.offset as usize;
        let end = start + sz;
        if end > self.raw_data.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("tensor {} out of bounds", info.name),
            ));
        }
        Ok(&self.raw_data[start..end])
    }

    /// Decode any raw GGUF tensor byte slice into `Vec<f32>` (used by both full-file and streaming loaders).
    pub fn dequantize_raw_f32(raw: &[u8], dtype: GgmlType, n: usize) -> io::Result<Vec<f32>> {
        match dtype {
            GgmlType::F32 => Ok(raw
                .chunks_exact(4)
                .take(n)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect()),
            GgmlType::F16 => Ok(raw
                .chunks_exact(2)
                .take(n)
                .map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]])))
                .collect()),
            GgmlType::BF16 => Ok(raw
                .chunks_exact(2)
                .take(n)
                .map(|b| bf16_to_f32(u16::from_le_bytes([b[0], b[1]])))
                .collect()),
            GgmlType::Q4_0 => Ok(dequantize_q4_0(raw, n)),
            GgmlType::Q4_1 => Ok(dequantize_q4_1(raw, n)),
            GgmlType::Q5_0 => Ok(dequantize_q5_0(raw, n)),
            GgmlType::Q5_1 => Ok(dequantize_q5_1(raw, n)),
            GgmlType::Q8_0 => Ok(dequantize_q8_0(raw, n)),
            GgmlType::Q2_K => Ok(dequantize_q2_k(raw, n)),
            GgmlType::Q3_K => Ok(dequantize_q3_k(raw, n)),
            GgmlType::Q4_K => Ok(dequantize_q4_k(raw, n)),
            GgmlType::Q5_K => Ok(dequantize_q5_k(raw, n)),
            GgmlType::Q6_K => Ok(dequantize_q6_k(raw, n)),
            GgmlType::IQ4_NL => Ok(dequantize_iq4_nl(raw, n)),
            GgmlType::TQ1_0 => Ok(dequantize_tq1_0(raw, n)),
            GgmlType::TQ2_0 => Ok(dequantize_tq2_0(raw, n)),
            GgmlType::I2_S => Ok(dequantize_i2_s(raw, n)),
            GgmlType::Unknown(id) => Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!("unsupported GGUF tensor dtype {id}"),
            )),
        }
    }

    /// Decode any supported tensor (`F32`, `F16`, `BF16`, `Q8_0`, `TQ1_0`, `TQ2_0`, ...) into `Vec<f32>`.
    pub fn read_tensor_f32(&self, name: &str) -> io::Result<Vec<f32>> {
        let info = self.tensor_info(name).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("missing GGUF tensor: {name}"))
        })?;
        let raw = self.tensor_bytes(info)?;
        Self::dequantize_raw_f32(raw, info.dtype, info.n_elements())
    }

    /// Read any supported tensor directly as compact IEEE-754 `f16` bits (`Vec<u16>`),
    /// keeping `F16` embeddings at 2 bytes/elem (656 MB for 128k × 2560 instead of 1.31 GB FP32).
    pub fn read_tensor_f16_bits(&self, name: &str) -> io::Result<Vec<u16>> {
        let info = self.tensor_info(name).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("missing GGUF tensor: {name}"))
        })?;
        let raw = self.tensor_bytes(info)?;
        match info.dtype {
            GgmlType::F16 => Ok(raw
                .chunks_exact(2)
                .map(|b| u16::from_le_bytes([b[0], b[1]]))
                .collect()),
            _ => {
                let f = self.read_tensor_f32(name)?;
                Ok(f.into_iter().map(f32_to_f16).collect())
            }
        }
    }
}

/// Zero-dependency GGUF v3 binary builder for exporting BitNet `TQ1_0`/`TQ2_0`/`F32`/`F16` checkpoints.
pub struct GgufWriter {
    pub alignment: usize,
    pub metadata: Vec<(String, GgufValue)>,
    pub tensors: Vec<(String, Vec<u64>, GgmlType, Vec<u8>)>,
}

impl GgufWriter {
    pub fn new() -> Self {
        Self { alignment: 32, metadata: Vec::new(), tensors: Vec::new() }
    }

    pub fn add_kv(&mut self, key: impl Into<String>, val: GgufValue) {
        self.metadata.push((key.into(), val));
    }

    pub fn add_tensor(&mut self, name: impl Into<String>, dims: Vec<u64>, dtype: GgmlType, data: Vec<u8>) {
        self.tensors.push((name.into(), dims, dtype, data));
    }

    fn write_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn write_val(out: &mut Vec<u8>, val: &GgufValue) {
        match val {
            GgufValue::U8(v) => out.push(*v),
            GgufValue::I8(v) => out.push(*v as u8),
            GgufValue::U16(v) => out.extend_from_slice(&v.to_le_bytes()),
            GgufValue::I16(v) => out.extend_from_slice(&v.to_le_bytes()),
            GgufValue::U32(v) => out.extend_from_slice(&v.to_le_bytes()),
            GgufValue::I32(v) => out.extend_from_slice(&v.to_le_bytes()),
            GgufValue::F32(v) => out.extend_from_slice(&v.to_le_bytes()),
            GgufValue::Bool(v) => out.push(if *v { 1 } else { 0 }),
            GgufValue::Str(s) => Self::write_str(out, s),
            GgufValue::U64(v) => out.extend_from_slice(&v.to_le_bytes()),
            GgufValue::I64(v) => out.extend_from_slice(&v.to_le_bytes()),
            GgufValue::F64(v) => out.extend_from_slice(&v.to_le_bytes()),
            GgufValue::Array(elem_ty, items) => {
                out.extend_from_slice(&elem_ty.to_le_bytes());
                out.extend_from_slice(&(items.len() as u64).to_le_bytes());
                for item in items {
                    Self::write_val(out, item);
                }
            }
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(GGUF_MAGIC);
        out.extend_from_slice(&GGUF_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.metadata.len() as u64).to_le_bytes());

        for (k, v) in &self.metadata {
            Self::write_str(&mut out, k);
            out.extend_from_slice(&v.type_id().to_le_bytes());
            Self::write_val(&mut out, v);
        }

        let align = self.alignment.max(1);
        let mut offset = 0usize;
        let mut offsets = Vec::with_capacity(self.tensors.len());
        for (_, _, _, data) in &self.tensors {
            let rem = offset % align;
            if rem != 0 {
                offset += align - rem;
            }
            offsets.push(offset);
            offset += data.len();
        }

        for ((name, dims, dtype, _), &off) in self.tensors.iter().zip(offsets.iter()) {
            Self::write_str(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&dtype.to_u32().to_le_bytes());
            out.extend_from_slice(&(off as u64).to_le_bytes());
        }

        let rem = out.len() % align;
        if rem != 0 {
            out.resize(out.len() + (align - rem), 0);
        }
        let data_start = out.len();
        for ((_, _, _, data), &off) in self.tensors.iter().zip(offsets.iter()) {
            let target = data_start + off;
            if out.len() < target {
                out.resize(target, 0);
            }
            out.extend_from_slice(data);
        }
        out
    }

    pub fn save(&self, path: &Path) -> io::Result<usize> {
        let bytes = self.to_bytes();
        let mut f = File::create(path)?;
        f.write_all(&bytes)?;
        Ok(bytes.len())
    }
}

impl Default for GgufWriter {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tq1_0_and_tq2_0_exact_roundtrip() {
        let mut trits = Vec::with_capacity(512);
        for i in 0..512 {
            trits.push(((i * 7 + 3) % 3) as i8 - 1);
        }
        let p1 = pack_trits_tq1_0(&trits, 0.25);
        assert_eq!(p1.len(), 108); // 2 * 54 bytes = 1.6875 bpw
        let (u1, s1) = unpack_tq1_0(&p1, 512);
        assert_eq!(u1, trits);
        assert!((s1[0] - 0.25).abs() < 1e-3);

        let p2 = pack_trits_tq2_0(&trits, 0.5);
        assert_eq!(p2.len(), 132); // 2 * 66 bytes = 2.0625 bpw
        let (u2, s2) = unpack_tq2_0(&p2, 512);
        assert_eq!(u2, trits);
        assert!((s2[0] - 0.5).abs() < 1e-3);

        let pi2 = pack_trits_i2_s(&trits, 1.21885);
        assert_eq!(pi2.len(), 512 / 4 + 32);
        let (ui2, si2) = unpack_i2_s(&pi2, 512);
        assert_eq!(ui2, trits);
        assert!((si2 - 1.21885).abs() < 1e-5);

        // Verify Q4_0 and Q8_0 roundtrip cosine parity > 0.995 / 0.9999
        let wf: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.13).sin() * 0.8).collect();
        let q4 = quantize_row_q4_0(&wf);
        assert_eq!(q4.len(), 8 * 18);
        let dq4 = dequantize_q4_0(&q4, 256);
        let q8 = quantize_row_q8_0(&wf);
        assert_eq!(q8.len(), 8 * 34);
        let dq8 = dequantize_q8_0(&q8, 256);
        let cos = |a: &[f32], b: &[f32]| {
            let mut d = 0.0f64; let mut n1 = 0.0f64; let mut n2 = 0.0f64;
            for (x, y) in a.iter().zip(b.iter()) { d += (*x as f64)*(*y as f64); n1 += (*x as f64).powi(2); n2 += (*y as f64).powi(2); }
            d / (n1.sqrt() * n2.sqrt())
        };
        assert!(cos(&wf, &dq4) > 0.995, "Q4_0 cosine too low");
        let q5 = quantize_row_q5_0(&wf);
        assert_eq!(q5.len(), 8 * 22);
        let dq5 = dequantize_q5_0(&q5, 256);
        assert!(cos(&wf, &dq5) > 0.999, "Q5_0 cosine too low: {}", cos(&wf, &dq5));
        assert!(cos(&wf, &dq8) > 0.9999, "Q8_0 cosine too low");

        // Verify Q4_K (144 B / 256) and Q6_K (210 B / 256) exact layout & cosine parity!
        let q4k = quantize_row_q4_k(&wf);
        assert_eq!(q4k.len(), 144);
        let dq4k = dequantize_q4_k(&q4k, 256);
        assert!(cos(&wf, &dq4k) > 0.997, "Q4_K cosine too low: {}", cos(&wf, &dq4k));

        let q6k = quantize_row_q6_k(&wf);
        assert_eq!(q6k.len(), 210);
        let dq6k = dequantize_q6_k(&q6k, 256);
        assert!(cos(&wf, &dq6k) > 0.9997, "Q6_K cosine too low: {}", cos(&wf, &dq6k));
    }

    #[test]
    fn gguf_v3_write_and_parse_roundtrip() {
        let mut w = GgufWriter::new();
        w.add_kv("general.architecture", GgufValue::Str("bitnet".into()));
        w.add_kv("bitnet.block_count", GgufValue::U32(2));
        w.add_kv("tokenizer.ggml.tokens", GgufValue::Array(8, vec![
            GgufValue::Str("<bos>".into()),
            GgufValue::Str("hello".into()),
        ]));
        let trits: Vec<i8> = (0..256).map(|i| (i % 3) as i8 - 1).collect();
        let tq1 = pack_trits_tq1_0(&trits, 0.125);
        w.add_tensor("blk.0.attn_q.weight", vec![256, 1], GgmlType::TQ1_0, tq1);

        let bytes = w.to_bytes();
        let parsed = GgufFile::parse(&bytes).unwrap();
        assert_eq!(parsed.version, 3);
        assert_eq!(parsed.metadata.get("general.architecture").unwrap().as_str(), Some("bitnet"));
        assert_eq!(parsed.metadata.get("bitnet.block_count").unwrap().as_u32(), Some(2));
        let dq = parsed.read_tensor_f32("blk.0.attn_q.weight").unwrap();
        assert_eq!(dq.len(), 256);
        for (i, &v) in dq.iter().enumerate() {
            let expected = (trits[i] as f32) * 0.125;
            assert!((v - expected).abs() < 1e-4);
        }
    }

    #[test]
    fn q4_1_q5_1_and_iq4_nl_dequantize_exact() {
        // Q4_1: d=0.5, m=-1.0, qs[j] = (j as u8) | (((15 - j) as u8) << 4)
        let mut q4_1 = Vec::with_capacity(20);
        q4_1.extend_from_slice(&f32_to_f16(0.5).to_le_bytes());
        q4_1.extend_from_slice(&f32_to_f16(-1.0).to_le_bytes());
        for j in 0..16u8 {
            q4_1.push(j | ((15 - j) << 4));
        }
        let dq41 = dequantize_q4_1(&q4_1, 32);
        for j in 0..16 {
            assert!((dq41[j] - (0.5 * (j as f32) - 1.0)).abs() < 1e-4);
            assert!((dq41[j + 16] - (0.5 * ((15 - j) as f32) - 1.0)).abs() < 1e-4);
        }

        // Q5_1: d=0.25, m=0.5, qh sets high bit on elements 1 and 17
        let mut q5_1 = Vec::with_capacity(24);
        q5_1.extend_from_slice(&f32_to_f16(0.25).to_le_bytes());
        q5_1.extend_from_slice(&f32_to_f16(0.5).to_le_bytes());
        let qh: u32 = (1 << 1) | (1 << 17);
        q5_1.extend_from_slice(&qh.to_le_bytes());
        for j in 0..16u8 {
            q5_1.push(j | ((j & 7) << 4));
        }
        let dq51 = dequantize_q5_1(&q5_1, 32);
        assert!((dq51[0] - 0.5).abs() < 1e-4);
        assert!((dq51[1] - (0.25 * 17.0 + 0.5)).abs() < 1e-4);
        assert!((dq51[17] - (0.25 * 17.0 + 0.5)).abs() < 1e-4);

        // IQ4_NL: d=0.01, maps nibbles through KVALUES_IQ4NL
        let mut iq4 = Vec::with_capacity(18);
        iq4.extend_from_slice(&f32_to_f16(0.01).to_le_bytes());
        for j in 0..16u8 {
            iq4.push(j | ((15 - j) << 4));
        }
        let dqiq = dequantize_iq4_nl(&iq4, 32);
        let d_eff = f16_to_f32(f32_to_f16(0.01));
        for j in 0..16 {
            assert!((dqiq[j] - (KVALUES_IQ4NL[j] as f32) * d_eff).abs() < 1e-4);
            assert!((dqiq[j + 16] - (KVALUES_IQ4NL[15 - j] as f32) * d_eff).abs() < 1e-4);
        }
    }
}
