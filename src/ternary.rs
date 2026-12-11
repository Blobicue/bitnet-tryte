//! Core balanced-ternary (`{-1, 0, +1}`) types and dense bit-packed weight codecs:
//! - **Tryte-6** (`6 trits / tryte`, signed `[-364, +364]`): bit-for-bit identical to
//!   `TryteVm.ZvsBitnetMlp.pack6Weights` / `unpack6Weights` in `tryte-vm-lean`.
//! - **Byte-5** (`5 trits / byte`, `3^5 = 243 <= 256`, `1.60 bits/weight`): dense
//!   GGUF `TQ1_0`-class byte packing with a compile-time `243 × 5` LUT for zero-div decode.

pub const TRYTE_MIN: i32 = -364;
pub const TRYTE_MAX: i32 = 364;
pub const TRYTE_MOD: i32 = 729;

/// Wrap an arbitrary signed integer into balanced-ternary 6-trit tryte range `[-364, +364]`,
/// matching `TryteVm.Ternary.wrap` exactly.
#[inline]
pub fn wrap_tryte(v: i32) -> i32 {
    let m = (v - TRYTE_MIN).rem_euclid(TRYTE_MOD);
    m + TRYTE_MIN
}

/// Pack 6 balanced-ternary weights `w[0..6] ∈ {-1, 0, +1}` into a single signed 6-trit tryte
/// `w0 + 3*w1 + 9*w2 + 27*w3 + 81*w4 + 243*w5 ∈ [-364, +364]`.
#[inline]
pub fn pack_tryte6(w: [i8; 6]) -> i16 {
    let mut acc: i32 = 0;
    let mut p: i32 = 1;
    for &t in &w {
        debug_assert!((-1..=1).contains(&t), "trit out of range: {t}");
        acc += (t as i32) * p;
        p *= 3;
    }
    acc as i16
}

/// Unpack a signed 6-trit tryte back into its 6 balanced-ternary weights `w[0..6] ∈ {-1, 0, +1}`.
#[inline]
pub fn unpack_tryte6(word: i16) -> [i8; 6] {
    let mut v = wrap_tryte(word as i32);
    let mut out = [0i8; 6];
    for slot in &mut out {
        let mut r = v.rem_euclid(3);
        if r == 2 {
            r = -1;
        }
        *slot = r as i8;
        v = (v - r) / 3;
    }
    out
}

/// Pack 5 balanced-ternary weights `w[0..5] ∈ {-1, 0, +1}` into a single `u8` in `0..243`
/// (`1.60 bits/weight` — `20×` smaller than FP32!).
#[inline]
pub fn pack_byte5(w: [i8; 5]) -> u8 {
    let mut acc: i32 = 0;
    let mut p: i32 = 1;
    for &t in &w {
        debug_assert!((-1..=1).contains(&t), "trit out of range: {t}");
        acc += (t as i32 + 1) * p; // shift {-1, 0, +1} -> {0, 1, 2}
        p *= 3;
    }
    acc as u8
}

/// Compile-time `243 × 5` LUT decoding any packed `Byte5` byte into 5 signed trits with zero divisions.
pub const BYTE5_LUT: [[i8; 5]; 243] = {
    let mut lut = [[0i8; 5]; 243];
    let mut b = 0usize;
    while b < 243 {
        let mut x = b;
        let mut i = 0usize;
        while i < 5 {
            lut[b][i] = (x % 3) as i8 - 1;
            x /= 3;
            i += 1;
        }
        b += 1;
    }
    lut
};

/// Unpack one `Byte5` byte (`0..243`) into 5 balanced-ternary weights via `BYTE5_LUT`.
#[inline]
pub fn unpack_byte5(byte: u8) -> [i8; 5] {
    debug_assert!((byte as usize) < 243, "invalid byte5 code: {byte}");
    BYTE5_LUT[byte as usize]
}

/// Packing format for serialized `.tryt` tensors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackLayout {
    /// 5 trits per byte (`1.60 bits/weight`, `243` states/byte).
    Byte5 = 1,
    /// 6 trits per signed 16-bit tryte (`[-364, +364]`, Tryte-VM SRAM format).
    Tryte6 = 2,
}

/// A quantized 1.58-bit balanced-ternary weight matrix `W ∈ {-1, 0, +1}^{rows × cols}`
/// with absmean scale `gamma`, packed `Byte5` payload, optional `Tryte6` SRAM image,
/// and CSR-style zero-skip index lists (`pos_cols`, `neg_cols`) per row.
#[derive(Debug, Clone)]
pub struct TernaryMatrix {
    pub rows: usize,
    pub cols: usize,
    pub gamma: f32,
    pub byte5_stride: usize,
    pub byte5_data: Vec<u8>,
    pub tryte6_stride: usize,
    pub tryte6_data: Vec<i16>,
    /// Per-row indices `j` where `W[r, j] == +1` (for zero-skip, multiplication-free GEMV/GEMM).
    pub pos_offsets: Vec<usize>,
    pub pos_cols: Vec<u32>,
    /// Per-row indices `j` where `W[r, j] == -1`.
    pub neg_offsets: Vec<usize>,
    pub neg_cols: Vec<u32>,
    pub zero_count: usize,
}

impl TernaryMatrix {
    /// Construct a `TernaryMatrix` from explicit row-major trits `{-1, 0, +1}` and scale `gamma`.
    pub fn from_trits(rows: usize, cols: usize, gamma: f32, trits: &[i8]) -> Self {
        assert_eq!(trits.len(), rows * cols, "trit buffer length mismatch");
        let byte5_stride = cols.div_ceil(5);
        let tryte6_stride = cols.div_ceil(6);
        let mut byte5_data = Vec::with_capacity(rows * byte5_stride);
        let mut tryte6_data = Vec::with_capacity(rows * tryte6_stride);
        let mut pos_offsets = Vec::with_capacity(rows + 1);
        let mut neg_offsets = Vec::with_capacity(rows + 1);
        let mut pos_cols = Vec::new();
        let mut neg_cols = Vec::new();
        let mut zero_count = 0usize;

        pos_offsets.push(0);
        neg_offsets.push(0);

        for r in 0..rows {
            let row = &trits[r * cols..(r + 1) * cols];
            for (c, &w) in row.iter().enumerate() {
                match w {
                    1 => pos_cols.push(c as u32),
                    -1 => neg_cols.push(c as u32),
                    0 => zero_count += 1,
                    _ => panic!("non-ternary trit {w} at ({r}, {c})"),
                }
            }
            pos_offsets.push(pos_cols.len());
            neg_offsets.push(neg_cols.len());

            for chunk_idx in 0..byte5_stride {
                let mut g = [0i8; 5];
                for k in 0..5 {
                    let c = chunk_idx * 5 + k;
                    if c < cols {
                        g[k] = row[c];
                    }
                }
                byte5_data.push(pack_byte5(g));
            }
            for chunk_idx in 0..tryte6_stride {
                let mut g = [0i8; 6];
                for k in 0..6 {
                    let c = chunk_idx * 6 + k;
                    if c < cols {
                        g[k] = row[c];
                    }
                }
                tryte6_data.push(pack_tryte6(g));
            }
        }

        Self {
            rows,
            cols,
            gamma,
            byte5_stride,
            byte5_data,
            tryte6_stride,
            tryte6_data,
            pos_offsets,
            pos_cols,
            neg_offsets,
            neg_cols,
            zero_count,
        }
    }

    /// Reconstruct a `TernaryMatrix` directly from packed `Byte5` bytes.
    pub fn from_byte5(rows: usize, cols: usize, gamma: f32, byte5_data: &[u8]) -> Self {
        let byte5_stride = cols.div_ceil(5);
        assert_eq!(byte5_data.len(), rows * byte5_stride, "byte5 payload size mismatch");
        let mut trits = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            let row_bytes = &byte5_data[r * byte5_stride..(r + 1) * byte5_stride];
            for (bi, &b) in row_bytes.iter().enumerate() {
                let g = unpack_byte5(b);
                for (k, &t) in g.iter().enumerate() {
                    if bi * 5 + k < cols {
                        trits.push(t);
                    }
                }
            }
        }
        Self::from_trits(rows, cols, gamma, &trits)
    }

    /// Reconstruct a `TernaryMatrix` directly from packed Tryte-VM `Tryte6` words (`[-364, +364]`).
    pub fn from_tryte6(rows: usize, cols: usize, gamma: f32, tryte6_data: &[i16]) -> Self {
        let tryte6_stride = cols.div_ceil(6);
        assert_eq!(tryte6_data.len(), rows * tryte6_stride, "tryte6 payload size mismatch");
        let mut trits = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            let row_words = &tryte6_data[r * tryte6_stride..(r + 1) * tryte6_stride];
            for (wi, &w) in row_words.iter().enumerate() {
                let g = unpack_tryte6(w);
                for (k, &t) in g.iter().enumerate() {
                    if wi * 6 + k < cols {
                        trits.push(t);
                    }
                }
            }
        }
        Self::from_trits(rows, cols, gamma, &trits)
    }

    /// Unpack all weights to flat row-major `Vec<i8>`.
    pub fn to_trits(&self) -> Vec<i8> {
        let mut out = Vec::with_capacity(self.rows * self.cols);
        for r in 0..self.rows {
            let row_bytes = &self.byte5_data[r * self.byte5_stride..(r + 1) * self.byte5_stride];
            for (bi, &b) in row_bytes.iter().enumerate() {
                let g = unpack_byte5(b);
                for (k, &t) in g.iter().enumerate() {
                    if bi * 5 + k < self.cols {
                        out.push(t);
                    }
                }
            }
        }
        out
    }

    #[inline]
    pub fn total_weights(&self) -> usize {
        self.rows * self.cols
    }

    #[inline]
    pub fn nonzero_count(&self) -> usize {
        self.total_weights() - self.zero_count
    }

    #[inline]
    pub fn sparsity(&self) -> f64 {
        if self.total_weights() == 0 {
            0.0
        } else {
            self.zero_count as f64 / self.total_weights() as f64
        }
    }

    /// Dense FP32 storage bytes vs packed `Byte5` storage bytes.
    pub fn compression_ratio_vs_f32(&self) -> f64 {
        let fp32_bytes = (self.total_weights() * 4) as f64;
        fp32_bytes / (self.byte5_data.len().max(1) as f64)
    }

    /// Dequantize to dense FP32 (`gamma * w`) for verification and benchmarking.
    pub fn dequantize_f32(&self) -> Vec<f32> {
        self.to_trits()
            .into_iter()
            .map(|t| (t as f32) * self.gamma)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tryte6_roundtrip_exhaustive_729() {
        for word in TRYTE_MIN..=TRYTE_MAX {
            let trits = unpack_tryte6(word as i16);
            assert_eq!(pack_tryte6(trits) as i32, word);
        }
    }

    #[test]
    fn byte5_roundtrip_exhaustive_243() {
        for b in 0u8..243u8 {
            let trits = unpack_byte5(b);
            assert_eq!(pack_byte5(trits), b);
        }
    }

    #[test]
    fn wrap_tryte_matches_balanced_mod_729() {
        assert_eq!(wrap_tryte(0), 0);
        assert_eq!(wrap_tryte(364), 364);
        assert_eq!(wrap_tryte(365), -364);
        assert_eq!(wrap_tryte(-365), 364);
        assert_eq!(wrap_tryte(729), 0);
        assert_eq!(wrap_tryte(-729), 0);
    }

    #[test]
    fn matrix_roundtrip_both_codecs() {
        let trits: Vec<i8> = vec![
            1, 0, -1, 1, 0, 0, 1,
            -1, 1, 0, -1, 1, -1, 0,
        ];
        let m = TernaryMatrix::from_trits(2, 7, 0.25, &trits);
        assert_eq!(m.to_trits(), trits);
        assert_eq!(TernaryMatrix::from_byte5(2, 7, 0.25, &m.byte5_data).to_trits(), trits);
        assert_eq!(TernaryMatrix::from_tryte6(2, 7, 0.25, &m.tryte6_data).to_trits(), trits);
        assert_eq!(m.zero_count, 5);
    }
}
