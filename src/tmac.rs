//! **T-MAC 16-Byte Register LUT SIMD Kernels (`TL1`, 2.0 bits/weight)**:
//! - **ARM64 NEON (`aarch64`)**: 1-cycle `vqtbl1q_s8` 16-byte register table lookup + `vaddl_s8`
//!   processing `32` output rows × `4` columns = **128 ternary MACs per loop step** (`0` multiplies!).
//! - **x86_64 AVX2 (`x86_64`)**: 1-cycle `vpshufb` (`_mm256_shuffle_epi8`) dual-lane 16-byte register
//!   table lookup with runtime `is_x86_feature_detected!("avx2")` dispatch.
//! - **Multi-core `std::thread::scope`**: zero-dependency parallel row-tile execution across CPU cores.
//! - **Exact `QK_K = 256` block-scale support**: handles both uniform BitNet b1.58 `gamma` and
//!   per-256-weight `GGML_TYPE_TQ1_0` / `TQ2_0` block scales natively.

use crate::gguf::{
    f16_to_f32, get_scale_min_k4, unpack_i2_s, unpack_q3_k_scales, unpack_tq1_0, unpack_tq2_0,
    GgmlType, GgufFile, QK_K,
};
use crate::ternary::TernaryMatrix;
use std::cell::UnsafeCell;
use std::io;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

/// Precomputed 65,536-entry `f16 -> f32` table (256 KiB, fits in L2 cache) for branchless
/// high-throughput `lm_head` F16 matrix-vector multiplication.
fn f16_lut() -> &'static [f32; 65536] {
    static LUT: OnceLock<Box<[f32; 65536]>> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut v = vec![0.0f32; 65536].into_boxed_slice();
        for i in 0..65536usize {
            v[i] = f16_to_f32(i as u16);
        }
        v.try_into().unwrap()
    })
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
unsafe fn eval_f16_row_range_neon_fp16(
    weights_f16: &[u16],
    cols: usize,
    x: &[f32],
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    use std::arch::aarch64::*;
    let chunks16 = cols / 16;
    let rem_start = chunks16 * 16;
    let lut = f16_lut();
    let x_ptr = x.as_ptr();
    for r in row_start..row_end {
        let mut w_ptr = weights_f16.as_ptr().add(r * cols);
        let mut xp = x_ptr;
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut acc2 = vdupq_n_f32(0.0);
        let mut acc3 = vdupq_n_f32(0.0);
        let mut n = chunks16;
        while n > 0 {
            let raw0 = vld1q_u16(w_ptr);
            let raw1 = vld1q_u16(w_ptr.add(8));
            let w0: float32x4_t;
            let w1: float32x4_t;
            let w2: float32x4_t;
            let w3: float32x4_t;
            std::arch::asm!(
                "fcvtl  {w0:v}.4s, {r0:v}.4h",
                "fcvtl2 {w1:v}.4s, {r0:v}.8h",
                "fcvtl  {w2:v}.4s, {r1:v}.4h",
                "fcvtl2 {w3:v}.4s, {r1:v}.8h",
                r0 = in(vreg) raw0,
                r1 = in(vreg) raw1,
                w0 = out(vreg) w0,
                w1 = out(vreg) w1,
                w2 = out(vreg) w2,
                w3 = out(vreg) w3,
                options(pure, nomem, nostack)
            );
            acc0 = vfmaq_f32(acc0, w0, vld1q_f32(xp));
            acc1 = vfmaq_f32(acc1, w1, vld1q_f32(xp.add(4)));
            acc2 = vfmaq_f32(acc2, w2, vld1q_f32(xp.add(8)));
            acc3 = vfmaq_f32(acc3, w3, vld1q_f32(xp.add(12)));
            w_ptr = w_ptr.add(16);
            xp = xp.add(16);
            n -= 1;
        }
        let mut sum = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
        let row = &weights_f16[r * cols..(r + 1) * cols];
        let mut c = rem_start;
        while c < cols {
            sum += *lut.get_unchecked(*row.get_unchecked(c) as usize) * *x.get_unchecked(c);
            c += 1;
        }
        out[r - row_start] = sum;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "f16c", enable = "fma")]
unsafe fn eval_f16_row_range_avx2_f16c(
    weights_f16: &[u16],
    cols: usize,
    x: &[f32],
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    use std::arch::x86_64::*;
    let chunks16 = cols / 16;
    let rem_start = chunks16 * 16;
    let lut = f16_lut();
    let x_ptr = x.as_ptr();
    for r in row_start..row_end {
        let mut w_ptr = weights_f16.as_ptr().add(r * cols);
        let mut xp = x_ptr;
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut n = chunks16;
        while n > 0 {
            let w0 = _mm256_cvtph_ps(_mm_loadu_si128(w_ptr as *const __m128i));
            let w1 = _mm256_cvtph_ps(_mm_loadu_si128(w_ptr.add(8) as *const __m128i));
            acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp), acc0);
            acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp.add(8)), acc1);
            w_ptr = w_ptr.add(16);
            xp = xp.add(16);
            n -= 1;
        }
        let s256 = _mm256_add_ps(acc0, acc1);
        let lo = _mm256_castps256_ps128(s256);
        let hi = _mm256_extractf128_ps(s256, 1);
        let s128 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(s128);
        let sums = _mm_add_ps(s128, shuf);
        let shuf2 = _mm_movehl_ps(shuf, sums);
        let mut sum = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
        let row = &weights_f16[r * cols..(r + 1) * cols];
        let mut c = rem_start;
        while c < cols {
            sum += *lut.get_unchecked(*row.get_unchecked(c) as usize) * *x.get_unchecked(c);
            c += 1;
        }
        out[r - row_start] = sum;
    }
}

#[inline]
fn eval_f16_row_range(
    weights_f16: &[u16],
    cols: usize,
    x: &[f32],
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("fp16") {
            unsafe {
                eval_f16_row_range_neon_fp16(weights_f16, cols, x, out, row_start, row_end);
            }
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("f16c")
            && is_x86_feature_detected!("fma")
        {
            unsafe {
                eval_f16_row_range_avx2_f16c(weights_f16, cols, x, out, row_start, row_end);
            }
            return;
        }
    }
    let lut = f16_lut();
    let chunks8 = cols / 8;
    let rem_start = chunks8 * 8;
    for r in row_start..row_end {
        let row = &weights_f16[r * cols..(r + 1) * cols];
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        let mut s4 = 0.0f32;
        let mut s5 = 0.0f32;
        let mut s6 = 0.0f32;
        let mut s7 = 0.0f32;
        let mut c = 0usize;
        while c < rem_start {
            unsafe {
                s0 += *lut.get_unchecked(*row.get_unchecked(c) as usize) * *x.get_unchecked(c);
                s1 += *lut.get_unchecked(*row.get_unchecked(c + 1) as usize) * *x.get_unchecked(c + 1);
                s2 += *lut.get_unchecked(*row.get_unchecked(c + 2) as usize) * *x.get_unchecked(c + 2);
                s3 += *lut.get_unchecked(*row.get_unchecked(c + 3) as usize) * *x.get_unchecked(c + 3);
                s4 += *lut.get_unchecked(*row.get_unchecked(c + 4) as usize) * *x.get_unchecked(c + 4);
                s5 += *lut.get_unchecked(*row.get_unchecked(c + 5) as usize) * *x.get_unchecked(c + 5);
                s6 += *lut.get_unchecked(*row.get_unchecked(c + 6) as usize) * *x.get_unchecked(c + 6);
                s7 += *lut.get_unchecked(*row.get_unchecked(c + 7) as usize) * *x.get_unchecked(c + 7);
            }
            c += 8;
        }
        let mut sum = (s0 + s1) + (s2 + s3) + (s4 + s5) + (s6 + s7);
        while c < cols {
            sum += lut[row[c] as usize] * x[c];
            c += 1;
        }
        out[r - row_start] = sum;
    }
}

/// Block size (`64` elements) for symmetric per-block `Q8` quantized embeddings (`--q8-head`).
/// Cuts `128,256 × 2560` `lm_head` RAM from `656.7 MB` (`F16`) down to `348.9 MB` (`-46.9%`)
/// and unlocks hardware ARM64 NEON `SDOT` (`vdotq_s32`) / x86_64 AVX2 integer dot products!
pub const Q8_BLOCK: usize = 64;

pub struct Q8EmbeddingTable {
    pub rows: usize,
    pub cols: usize,
    pub cols_padded: usize,
    pub blocks_per_row: usize,
    /// Row-major `i8` quantized values `[rows * cols_padded]`.
    pub quants: Vec<i8>,
    /// Per-64-element symmetric scale `[rows * blocks_per_row]`.
    pub scales: Vec<f32>,
}

impl Q8EmbeddingTable {
    /// Quantize a flat `F16` embedding matrix `[rows * cols]` into per-64-element `Q8` blocks
    /// in parallel across CPU cores (~120 ms for 128k × 2560!).
    pub fn from_f16_bits(f16_bits: &[u16], rows: usize, cols: usize) -> Self {
        assert_eq!(f16_bits.len(), rows * cols);
        let lut = f16_lut();
        let blocks_per_row = cols.div_ceil(Q8_BLOCK);
        let cols_padded = blocks_per_row * Q8_BLOCK;
        let mut quants = vec![0i8; rows * cols_padded];
        let mut scales = vec![0.0f32; rows * blocks_per_row];

        let quant_chunk = |r0: usize, rc: usize, q_chunk: &mut [i8], sc_chunk: &mut [f32]| {
            let mut buf = [0.0f32; Q8_BLOCK];
            for lr in 0..rc {
                let gr = r0 + lr;
                let src_row = &f16_bits[gr * cols..(gr + 1) * cols];
                let dst_q = &mut q_chunk[lr * cols_padded..(lr + 1) * cols_padded];
                let dst_s = &mut sc_chunk[lr * blocks_per_row..(lr + 1) * blocks_per_row];
                for b in 0..blocks_per_row {
                    let c0 = b * Q8_BLOCK;
                    let len = (cols - c0).min(Q8_BLOCK);
                    let mut amax = 0.0f32;
                    for i in 0..len {
                        let v = lut[src_row[c0 + i] as usize];
                        buf[i] = v;
                        amax = amax.max(v.abs());
                    }
                    for item in buf.iter_mut().skip(len) {
                        *item = 0.0;
                    }
                    let scale = amax / 127.0;
                    let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                    dst_s[b] = scale;
                    let qb = &mut dst_q[c0..c0 + Q8_BLOCK];
                    for i in 0..len {
                        qb[i] = (buf[i] * inv).round().clamp(-127.0, 127.0) as i8;
                    }
                }
            }
        };

        #[cfg(target_arch = "wasm32")]
        {
            quant_chunk(0, rows, &mut quants, &mut scales);
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let n_workers = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .min(rows.max(1));
            let rpt = rows.div_ceil(n_workers);

            std::thread::scope(|s| {
                let mut q_rem = quants.as_mut_slice();
                let mut sc_rem = scales.as_mut_slice();
                let mut r0 = 0usize;
                while r0 < rows {
                    let r1 = (r0 + rpt).min(rows);
                    let rc = r1 - r0;
                    let (q_chunk, q_next) = q_rem.split_at_mut(rc * cols_padded);
                    let (sc_chunk, sc_next) = sc_rem.split_at_mut(rc * blocks_per_row);
                    q_rem = q_next;
                    sc_rem = sc_next;
                    s.spawn(move || quant_chunk(r0, rc, q_chunk, sc_chunk));
                    r0 = r1;
                }
            });
        }

        Self { rows, cols, cols_padded, blocks_per_row, quants, scales }
    }

    pub fn byte_size(&self) -> usize {
        self.quants.len() + self.scales.len() * 4
    }

    /// Dequantize a single token row into `out[..self.cols]` for input embedding lookup.
    pub fn dequant_row(&self, row: usize, out: &mut [f32]) {
        let q_row = &self.quants[row * self.cols_padded..(row + 1) * self.cols_padded];
        let s_row = &self.scales[row * self.blocks_per_row..(row + 1) * self.blocks_per_row];
        for (b, &sc) in s_row.iter().enumerate() {
            let c0 = b * Q8_BLOCK;
            let len = (self.cols - c0).min(Q8_BLOCK);
            for i in 0..len {
                out[c0 + i] = (q_row[c0 + i] as f32) * sc;
            }
        }
    }

    /// Export rows `[row_start..row_end]` into uniform GPU `Q8_32` (`32`-element blocks, zero loss!).
    pub fn export_q8_32_range(
        &self,
        row_start: usize,
        row_end: usize,
        dst_qs: &mut Vec<u32>,
        dst_scales: &mut Vec<f32>,
    ) -> (usize, usize) {
        let r0 = row_start.min(self.rows);
        let r1 = row_end.min(self.rows).max(r0);
        let n_rows = r1 - r0;
        let bpr32 = self.cols.div_ceil(Q32_BLOCK);
        dst_qs.clear();
        dst_scales.clear();
        dst_qs.reserve(n_rows * bpr32 * 8);
        dst_scales.reserve(n_rows * bpr32);
        let mut q = [0i8; 32];
        for r in r0..r1 {
            let q_row = &self.quants[r * self.cols_padded..(r + 1) * self.cols_padded];
            let s_row = &self.scales[r * self.blocks_per_row..(r + 1) * self.blocks_per_row];
            for b32 in 0..bpr32 {
                let c0 = b32 * 32;
                let sc = s_row[b32 / 2];
                for i in 0..32 {
                    q[i] = if c0 + i < self.cols { q_row[c0 + i] } else { 0 };
                }
                dst_scales.push(sc);
                pack_i8_block32(&q, dst_qs);
            }
        }
        (n_rows, bpr32 * Q32_BLOCK)
    }
}

struct Q8InputVec {
    quants: Vec<i8>,
    scales: Vec<f32>,
}

impl Q8InputVec {
    fn build(x: &[f32], blocks_per_row: usize) -> Self {
        let cols = x.len();
        let mut quants = vec![0i8; blocks_per_row * Q8_BLOCK];
        let mut scales = vec![0.0f32; blocks_per_row];
        for (b, sc_slot) in scales.iter_mut().enumerate() {
            let c0 = b * Q8_BLOCK;
            let len = cols.saturating_sub(c0).min(Q8_BLOCK);
            let mut amax = 0.0f32;
            for i in 0..len {
                amax = amax.max(x[c0 + i].abs());
            }
            *sc_slot = amax / 127.0;
            let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
            for i in 0..len {
                quants[c0 + i] = (x[c0 + i] * inv).round().clamp(-127.0, 127.0) as i8;
            }
        }
        Self { quants, scales }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn eval_q8_row_range_neon_dotprod(
    emb: &Q8EmbeddingTable,
    xin: &Q8InputVec,
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    use std::arch::aarch64::*;
    let bpr = emb.blocks_per_row;
    let cp = emb.cols_padded;
    let xq_base = xin.quants.as_ptr();
    let xs_base = xin.scales.as_ptr();
    let mut r = row_start;
    while r + 2 <= row_end {
        let mut wp0 = emb.quants.as_ptr().add(r * cp);
        let mut wp1 = wp0.add(cp);
        let ws0 = emb.scales.as_ptr().add(r * bpr);
        let ws1 = ws0.add(bpr);
        let mut xp = xq_base;
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        for b in 0..bpr {
            let x0 = vld1q_s8(xp);
            let x1 = vld1q_s8(xp.add(16));
            let x2 = vld1q_s8(xp.add(32));
            let x3 = vld1q_s8(xp.add(48));

            let mut a0 = vdupq_n_s32(0);
            let mut a1 = vdupq_n_s32(0);

            a0 = vdotq_s32(a0, vld1q_s8(wp0), x0);
            a1 = vdotq_s32(a1, vld1q_s8(wp1), x0);
            a0 = vdotq_s32(a0, vld1q_s8(wp0.add(16)), x1);
            a1 = vdotq_s32(a1, vld1q_s8(wp1.add(16)), x1);
            a0 = vdotq_s32(a0, vld1q_s8(wp0.add(32)), x2);
            a1 = vdotq_s32(a1, vld1q_s8(wp1.add(32)), x2);
            a0 = vdotq_s32(a0, vld1q_s8(wp0.add(48)), x3);
            a1 = vdotq_s32(a1, vld1q_s8(wp1.add(48)), x3);

            let p = vpaddq_s32(a0, a1);
            let p2 = vpaddq_s32(p, p);
            let xs = *xs_base.add(b);
            s0 += (vgetq_lane_s32::<0>(p2) as f32) * (*ws0.add(b) * xs);
            s1 += (vgetq_lane_s32::<1>(p2) as f32) * (*ws1.add(b) * xs);

            wp0 = wp0.add(64);
            wp1 = wp1.add(64);
            xp = xp.add(64);
        }
        let o = r - row_start;
        out[o] = s0;
        out[o + 1] = s1;
        r += 2;
    }
    while r < row_end {
        let mut wp = emb.quants.as_ptr().add(r * cp);
        let ws = emb.scales.as_ptr().add(r * bpr);
        let mut xp = xq_base;
        let mut sum = 0.0f32;
        for b in 0..bpr {
            let mut acc = vdupq_n_s32(0);
            acc = vdotq_s32(acc, vld1q_s8(wp), vld1q_s8(xp));
            acc = vdotq_s32(acc, vld1q_s8(wp.add(16)), vld1q_s8(xp.add(16)));
            acc = vdotq_s32(acc, vld1q_s8(wp.add(32)), vld1q_s8(xp.add(32)));
            acc = vdotq_s32(acc, vld1q_s8(wp.add(48)), vld1q_s8(xp.add(48)));
            sum += (vaddvq_s32(acc) as f32) * (*ws.add(b) * *xs_base.add(b));
            wp = wp.add(64);
            xp = xp.add(64);
        }
        out[r - row_start] = sum;
        r += 1;
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn eval_q8_row_range_neon_basic(
    emb: &Q8EmbeddingTable,
    xin: &Q8InputVec,
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    use std::arch::aarch64::*;
    let bpr = emb.blocks_per_row;
    let cp = emb.cols_padded;
    let xq_base = xin.quants.as_ptr();
    let xs_base = xin.scales.as_ptr();
    for r in row_start..row_end {
        let mut wp = emb.quants.as_ptr().add(r * cp);
        let ws = emb.scales.as_ptr().add(r * bpr);
        let mut xp = xq_base;
        let mut sum = 0.0f32;
        for b in 0..bpr {
            let mut acc32 = vdupq_n_s32(0);
            for k in 0..4 {
                let wv = vld1q_s8(wp.add(k * 16));
                let xv = vld1q_s8(xp.add(k * 16));
                let lo = vmull_s8(vget_low_s8(wv), vget_low_s8(xv));
                let hi = vmull_high_s8(wv, xv);
                acc32 = vpadalq_s16(acc32, lo);
                acc32 = vpadalq_s16(acc32, hi);
            }
            let idot = vaddvq_s32(acc32);
            sum += (idot as f32) * (*ws.add(b) * *xs_base.add(b));
            wp = wp.add(64);
            xp = xp.add(64);
        }
        out[r - row_start] = sum;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn eval_q8_row_range_avx2(
    emb: &Q8EmbeddingTable,
    xin: &Q8InputVec,
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    use std::arch::x86_64::*;
    let bpr = emb.blocks_per_row;
    let cp = emb.cols_padded;
    let xq_base = xin.quants.as_ptr();
    let xs_base = xin.scales.as_ptr();
    for r in row_start..row_end {
        let mut wp = emb.quants.as_ptr().add(r * cp);
        let ws = emb.scales.as_ptr().add(r * bpr);
        let mut xp = xq_base;
        let mut sum = 0.0f32;
        for b in 0..bpr {
            let mut acc = _mm256_setzero_si256();
            for k in 0..4 {
                let w16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(wp.add(k * 16) as *const __m128i));
                let x16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(k * 16) as *const __m128i));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(w16, x16));
            }
            let lo = _mm256_castsi256_si128(acc);
            let hi = _mm256_extracti128_si256(acc, 1);
            let s128 = _mm_add_epi32(lo, hi);
            let s64 = _mm_add_epi32(s128, _mm_unpackhi_epi64(s128, s128));
            let s32 = _mm_add_epi32(s64, _mm_shuffle_epi32(s64, 1));
            let idot = _mm_cvtsi128_si32(s32);
            sum += (idot as f32) * (*ws.add(b) * *xs_base.add(b));
            wp = wp.add(64);
            xp = xp.add(64);
        }
        out[r - row_start] = sum;
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
unsafe fn hsum_i32x4_wasm(v: core::arch::wasm32::v128) -> i32 {
    use core::arch::wasm32::*;
    i32x4_extract_lane::<0>(v)
        + i32x4_extract_lane::<1>(v)
        + i32x4_extract_lane::<2>(v)
        + i32x4_extract_lane::<3>(v)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
unsafe fn dot16_i8_wasm_acc(
    acc: core::arch::wasm32::v128,
    w: core::arch::wasm32::v128,
    x: core::arch::wasm32::v128,
) -> core::arch::wasm32::v128 {
    use core::arch::wasm32::*;
    let lo = i32x4_dot_i16x8(i16x8_extend_low_i8x16(w), i16x8_extend_low_i8x16(x));
    let hi = i32x4_dot_i16x8(i16x8_extend_high_i8x16(w), i16x8_extend_high_i8x16(x));
    i32x4_add(acc, i32x4_add(lo, hi))
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
unsafe fn eval_q8_row_range_wasm_simd128(
    emb: &Q8EmbeddingTable,
    xin: &Q8InputVec,
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    use core::arch::wasm32::*;
    let bpr = emb.blocks_per_row;
    let cp = emb.cols_padded;
    let xq_base = xin.quants.as_ptr();
    let xs_base = xin.scales.as_ptr();
    for r in row_start..row_end {
        let mut wp = emb.quants.as_ptr().add(r * cp);
        let ws = emb.scales.as_ptr().add(r * bpr);
        let mut xp = xq_base;
        let mut sum = 0.0f32;
        for b in 0..bpr {
            let mut acc = i32x4_splat(0);
            acc = dot16_i8_wasm_acc(acc, v128_load(wp as *const v128), v128_load(xp as *const v128));
            acc = dot16_i8_wasm_acc(acc, v128_load(wp.add(16) as *const v128), v128_load(xp.add(16) as *const v128));
            acc = dot16_i8_wasm_acc(acc, v128_load(wp.add(32) as *const v128), v128_load(xp.add(32) as *const v128));
            acc = dot16_i8_wasm_acc(acc, v128_load(wp.add(48) as *const v128), v128_load(xp.add(48) as *const v128));
            sum += (hsum_i32x4_wasm(acc) as f32) * (*ws.add(b) * *xs_base.add(b));
            wp = wp.add(64);
            xp = xp.add(64);
        }
        out[r - row_start] = sum;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256_epi32(acc: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let s128 = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    let s64 = _mm_add_epi32(s128, _mm_unpackhi_epi64(s128, s128));
    _mm_cvtsi128_si32(_mm_add_epi32(s64, _mm_shuffle_epi32(s64, 1)))
}

fn eval_q8_row_range(
    emb: &Q8EmbeddingTable,
    xin: &Q8InputVec,
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            unsafe { eval_q8_row_range_neon_dotprod(emb, xin, out, row_start, row_end); }
            return;
        }
        unsafe { eval_q8_row_range_neon_basic(emb, xin, out, row_start, row_end); }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe { eval_q8_row_range_avx2(emb, xin, out, row_start, row_end); }
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        unsafe { eval_q8_row_range_wasm_simd128(emb, xin, out, row_start, row_end); }
        return;
    }
    #[allow(unreachable_code)]
    {
        let bpr = emb.blocks_per_row;
        let cp = emb.cols_padded;
        for r in row_start..row_end {
            let q_row = &emb.quants[r * cp..(r + 1) * cp];
            let s_row = &emb.scales[r * bpr..(r + 1) * bpr];
            let mut sum = 0.0f32;
            for b in 0..bpr {
                let c0 = b * Q8_BLOCK;
                let mut idot = 0i32;
                for i in 0..Q8_BLOCK {
                    idot += (q_row[c0 + i] as i32) * (xin.quants[c0 + i] as i32);
                }
                sum += (idot as f32) * (s_row[b] * xin.scales[b]);
            }
            out[r - row_start] = sum;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn eval_q8_emb_row_range_batched_neon_dotprod(
    emb: &Q8EmbeddingTable,
    xins: &[Q8InputVec],
    out_ptr: *mut f32,
    row_start: usize,
    row_end: usize,
) {
    use std::arch::aarch64::*;
    let batch = xins.len();
    debug_assert!(batch <= 16);
    let bpr = emb.blocks_per_row;
    let cp = emb.cols_padded;
    for r in row_start..row_end {
        let mut sums = [0.0f32; 16];
        let q_row = emb.quants.as_ptr().add(r * cp);
        let s_row = emb.scales.as_ptr().add(r * bpr);
        for b in 0..bpr {
            let c0 = b * Q8_BLOCK;
            let ws = *s_row.add(b);
            let wp = q_row.add(c0);
            let w0 = vld1q_s8(wp);
            let w1 = vld1q_s8(wp.add(16));
            let w2 = vld1q_s8(wp.add(32));
            let w3 = vld1q_s8(wp.add(48));
            for k in 0..batch {
                let xin = xins.get_unchecked(k);
                let xp = xin.quants.as_ptr().add(c0);
                let mut acc = vdupq_n_s32(0);
                acc = vdotq_s32(acc, w0, vld1q_s8(xp));
                acc = vdotq_s32(acc, w1, vld1q_s8(xp.add(16)));
                acc = vdotq_s32(acc, w2, vld1q_s8(xp.add(32)));
                acc = vdotq_s32(acc, w3, vld1q_s8(xp.add(48)));
                sums[k] += (vaddvq_s32(acc) as f32) * (ws * *xin.scales.get_unchecked(b));
            }
        }
        for k in 0..batch {
            *out_ptr.add(k * emb.rows + r) = sums[k];
        }
    }
}

unsafe fn eval_q8_emb_row_range_batched(
    emb: &Q8EmbeddingTable,
    xins: &[Q8InputVec],
    out_ptr: *mut f32,
    row_start: usize,
    row_end: usize,
) {
    let batch = xins.len();
    debug_assert!(batch <= 16);
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        eval_q8_emb_row_range_batched_neon_dotprod(emb, xins, out_ptr, row_start, row_end);
        return;
    }
    let bpr = emb.blocks_per_row;
    let cp = emb.cols_padded;
    for r in row_start..row_end {
        let mut sums = [0.0f32; 16];
        let q_row = &emb.quants[r * cp..(r + 1) * cp];
        let s_row = &emb.scales[r * bpr..(r + 1) * bpr];
        for b in 0..bpr {
            let c0 = b * Q8_BLOCK;
            let ws = s_row[b];
            for k in 0..batch {
                let xin = &xins[k];
                let mut idot = 0i32;
                for i in 0..Q8_BLOCK {
                    idot += (q_row[c0 + i] as i32) * (xin.quants[c0 + i] as i32);
                }
                sums[k] += (idot as f32) * (ws * xin.scales[b]);
            }
        }
        for k in 0..batch {
            *out_ptr.add(k * emb.rows + r) = sums[k];
        }
    }
}

/// Block size (`32` elements) for `llama.cpp`-exact `Q4_0` and `Q8_0` universal GGUF layers.
pub const Q32_BLOCK: usize = 32;

/// Native 4-bit `GGML_TYPE_Q4_0` weight matrix (`18 B / 32 weights` unpacked to split-half `qs`
/// `[rows * blocks * 16]` + `scales` `[rows * blocks]`) for Llama-3 / Qwen / Phi / Mistral GGUFs.
#[derive(Debug, Clone)]
pub struct Q4Matrix {
    pub rows: usize,
    pub cols: usize,
    pub blocks_per_row: usize,
    /// Split-half packed 4-bit nibbles (`lo = elem 0..16`, `hi = elem 16..32`, offset by `+8`).
    pub qs: Vec<u8>,
    pub scales: Vec<f32>,
}

impl Q4Matrix {
    pub fn from_q4_0_bytes(raw: &[u8], rows: usize, cols: usize) -> Self {
        assert_eq!(cols % Q32_BLOCK, 0, "Q4_0 requires cols multiple of 32");
        let bpr = cols / Q32_BLOCK;
        let nb = rows * bpr;
        assert_eq!(raw.len(), nb * 18);
        let mut qs = vec![0u8; nb * 16];
        let mut scales = Vec::with_capacity(nb);
        for b in 0..nb {
            let blk = &raw[b * 18..(b + 1) * 18];
            scales.push(f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])));
            qs[b * 16..(b + 1) * 16].copy_from_slice(&blk[2..18]);
        }
        Self { rows, cols, blocks_per_row: bpr, qs, scales }
    }

    pub fn packed_bytes(&self) -> usize {
        self.qs.len() + self.scales.len() * 4
    }
}

/// Native 8-bit `GGML_TYPE_Q8_0` (or quantized `F16`/`F32`) weight matrix (`32`-element blocks).
#[derive(Debug, Clone)]
pub struct Q8Matrix {
    pub rows: usize,
    pub cols: usize,
    pub blocks_per_row: usize,
    pub qs: Vec<i8>,
    pub scales: Vec<f32>,
}

impl Q8Matrix {
    pub fn from_q8_0_bytes(raw: &[u8], rows: usize, cols: usize) -> Self {
        assert_eq!(cols % Q32_BLOCK, 0, "Q8_0 requires cols multiple of 32");
        let bpr = cols / Q32_BLOCK;
        let nb = rows * bpr;
        assert_eq!(raw.len(), nb * 34);
        let mut qs = vec![0i8; rows * cols];
        let mut scales = Vec::with_capacity(nb);
        for b in 0..nb {
            let blk = &raw[b * 34..(b + 1) * 34];
            scales.push(f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])));
            let dst = &mut qs[b * 32..(b + 1) * 32];
            for i in 0..32 {
                dst[i] = blk[2 + i] as i8;
            }
        }
        Self { rows, cols, blocks_per_row: bpr, qs, scales }
    }

    pub fn from_f32(src: &[f32], rows: usize, cols: usize) -> Self {
        assert_eq!(cols % Q32_BLOCK, 0, "Q8Matrix requires cols multiple of 32");
        let bpr = cols / Q32_BLOCK;
        let nb = rows * bpr;
        let mut qs = vec![0i8; rows * cols];
        let mut scales = vec![0.0f32; nb];
        for b in 0..nb {
            let off = b * 32;
            let mut amax = 0.0f32;
            for i in 0..32 {
                amax = amax.max(src[off + i].abs());
            }
            scales[b] = amax / 127.0;
            let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
            for i in 0..32 {
                qs[off + i] = (src[off + i] * inv).round().clamp(-127.0, 127.0) as i8;
            }
        }
        Self { rows, cols, blocks_per_row: bpr, qs, scales }
    }

    /// Dequantize a single `Q8_0` row (`cols` elements) into `dst`.
    pub fn dequant_row(&self, row: usize, dst: &mut [f32]) {
        let base_blk = row * self.blocks_per_row;
        let base_q = row * self.cols;
        for b in 0..self.blocks_per_row {
            let s = self.scales[base_blk + b];
            let q = &self.qs[base_q + b * 32..base_q + (b + 1) * 32];
            let out = &mut dst[b * 32..(b + 1) * 32];
            for i in 0..32 {
                out[i] = (q[i] as f32) * s;
            }
        }
    }

    pub fn packed_bytes(&self) -> usize {
        self.qs.len() + self.scales.len() * 4
    }
}

struct Q32InputVec {
    quants: Vec<i8>,
    scales: Vec<f32>,
    /// Exact float sum of each 32-element activation block (for `Q4_K` `- min * sum(x)` term).
    sums: Vec<f32>,
    /// Exact `i32` sum of each 16-element quantized activation sub-block (for `Q2_K` `- dmin * m * sum(q_x)`).
    q_sums_16: Vec<i32>,
}

impl Q32InputVec {
    fn build(x: &[f32]) -> Self {
        let nb = x.len() / Q32_BLOCK;
        let mut quants = vec![0i8; x.len()];
        let mut scales = vec![0.0f32; nb];
        let mut sums = vec![0.0f32; nb];
        let mut q_sums_16 = vec![0i32; nb * 2];
        for b in 0..nb {
            let off = b * 32;
            let mut amax = 0.0f32;
            let mut s = 0.0f32;
            for i in 0..32 {
                let v = x[off + i];
                amax = amax.max(v.abs());
                s += v;
            }
            sums[b] = s;
            scales[b] = amax / 127.0;
            let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
            let mut qs0 = 0i32;
            for i in 0..16 {
                let q = (x[off + i] * inv).round().clamp(-127.0, 127.0) as i8;
                quants[off + i] = q;
                qs0 += q as i32;
            }
            let mut qs1 = 0i32;
            for i in 16..32 {
                let q = (x[off + i] * inv).round().clamp(-127.0, 127.0) as i8;
                quants[off + i] = q;
                qs1 += q as i32;
            }
            q_sums_16[b * 2] = qs0;
            q_sums_16[b * 2 + 1] = qs1;
        }
        Self { quants, scales, sums, q_sums_16 }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn eval_q4_row_range_neon_dotprod(
    mat: &Q4Matrix,
    xin: &Q32InputVec,
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    use std::arch::aarch64::*;
    let bpr = mat.blocks_per_row;
    let mask0f = vdupq_n_u8(0x0F);
    let eight = vdupq_n_s8(8);
    let xq_base = xin.quants.as_ptr();
    let xs_base = xin.scales.as_ptr();
    for r in row_start..row_end {
        let mut qp = mat.qs.as_ptr().add(r * bpr * 16);
        let ws = mat.scales.as_ptr().add(r * bpr);
        let mut xp = xq_base;
        let mut sum = 0.0f32;
        for b in 0..bpr {
            let raw = vld1q_u8(qp);
            let w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask0f)), eight);
            let w1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw)), eight);
            let mut acc = vdupq_n_s32(0);
            acc = vdotq_s32(acc, w0, vld1q_s8(xp));
            acc = vdotq_s32(acc, w1, vld1q_s8(xp.add(16)));
            sum += (vaddvq_s32(acc) as f32) * (*ws.add(b) * *xs_base.add(b));
            qp = qp.add(16);
            xp = xp.add(32);
        }
        out[r - row_start] = sum;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn eval_q4_row_range_batched_neon_dotprod(
    mat: &Q4Matrix,
    xins: &[Q32InputVec],
    out_ptr: *mut f32,
    row_start: usize,
    row_end: usize,
) {
    use std::arch::aarch64::*;
    let batch = xins.len();
    debug_assert!(batch <= 16);
    let bpr = mat.blocks_per_row;
    let mask0f = vdupq_n_u8(0x0F);
    let eight = vdupq_n_s8(8);
    for r in row_start..row_end {
        let mut sums = [0.0f32; 16];
        let mut qp = mat.qs.as_ptr().add(r * bpr * 16);
        let ws = mat.scales.as_ptr().add(r * bpr);
        for b in 0..bpr {
            let raw = vld1q_u8(qp);
            let w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask0f)), eight);
            let w1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw)), eight);
            let w_sc = *ws.add(b);
            let x_off = b * 32;
            for k in 0..batch {
                let xin = xins.get_unchecked(k);
                let xp = xin.quants.as_ptr().add(x_off);
                let mut acc = vdupq_n_s32(0);
                acc = vdotq_s32(acc, w0, vld1q_s8(xp));
                acc = vdotq_s32(acc, w1, vld1q_s8(xp.add(16)));
                sums[k] += (vaddvq_s32(acc) as f32) * (w_sc * *xin.scales.get_unchecked(b));
            }
            qp = qp.add(16);
        }
        for k in 0..batch {
            *out_ptr.add(k * mat.rows + r) = sums[k];
        }
    }
}

unsafe fn eval_q4_row_range_batched(
    mat: &Q4Matrix,
    xins: &[Q32InputVec],
    out_ptr: *mut f32,
    row_start: usize,
    row_end: usize,
) {
    let batch = xins.len();
    debug_assert!(batch <= 16);
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        eval_q4_row_range_batched_neon_dotprod(mat, xins, out_ptr, row_start, row_end);
        return;
    }
    let bpr = mat.blocks_per_row;
    for r in row_start..row_end {
        let mut sums = [0.0f32; 16];
        let q_row = &mat.qs[r * bpr * 16..(r + 1) * bpr * 16];
        let s_row = &mat.scales[r * bpr..(r + 1) * bpr];
        for b in 0..bpr {
            let qb = &q_row[b * 16..(b + 1) * 16];
            let w_sc = s_row[b];
            let x_off = b * 32;
            for k in 0..batch {
                let xin = &xins[k];
                let mut idot = 0i32;
                for i in 0..16 {
                    let lo = ((qb[i] & 0x0F) as i32) - 8;
                    let hi = ((qb[i] >> 4) as i32) - 8;
                    idot += lo * (xin.quants[x_off + i] as i32);
                    idot += hi * (xin.quants[x_off + 16 + i] as i32);
                }
                sums[k] += (idot as f32) * (w_sc * xin.scales[b]);
            }
        }
        for k in 0..batch {
            *out_ptr.add(k * mat.rows + r) = sums[k];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn eval_q4_row_range_avx2(
    mat: &Q4Matrix,
    xin: &Q32InputVec,
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    use std::arch::x86_64::*;
    let bpr = mat.blocks_per_row;
    let mask0f = _mm_set1_epi8(0x0F);
    let eight = _mm_set1_epi8(8);
    let xq_base = xin.quants.as_ptr();
    let xs_base = xin.scales.as_ptr();
    for r in row_start..row_end {
        let mut qp = mat.qs.as_ptr().add(r * bpr * 16);
        let ws = mat.scales.as_ptr().add(r * bpr);
        let mut xp = xq_base;
        let mut sum = 0.0f32;
        for b in 0..bpr {
            let raw = _mm_loadu_si128(qp as *const __m128i);
            let w0 = _mm_sub_epi8(_mm_and_si128(raw, mask0f), eight);
            let w1 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask0f), eight);
            let w0_16 = _mm256_cvtepi8_epi16(w0);
            let w1_16 = _mm256_cvtepi8_epi16(w1);
            let x0_16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(xp as *const __m128i));
            let x1_16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(16) as *const __m128i));
            let acc = _mm256_add_epi32(_mm256_madd_epi16(w0_16, x0_16), _mm256_madd_epi16(w1_16, x1_16));
            let s128 = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
            let s64 = _mm_add_epi32(s128, _mm_unpackhi_epi64(s128, s128));
            let idot = _mm_cvtsi128_si32(_mm_add_epi32(s64, _mm_shuffle_epi32(s64, 1)));
            sum += (idot as f32) * (*ws.add(b) * *xs_base.add(b));
            qp = qp.add(16);
            xp = xp.add(32);
        }
        out[r - row_start] = sum;
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
unsafe fn eval_q4_row_range_wasm_simd128(
    mat: &Q4Matrix,
    xin: &Q32InputVec,
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    use core::arch::wasm32::*;
    let bpr = mat.blocks_per_row;
    let mask0f = u8x16_splat(0x0F);
    let eight = i8x16_splat(8);
    let xq_base = xin.quants.as_ptr();
    let xs_base = xin.scales.as_ptr();
    for r in row_start..row_end {
        let mut qp = mat.qs.as_ptr().add(r * bpr * 16);
        let ws = mat.scales.as_ptr().add(r * bpr);
        let mut xp = xq_base;
        let mut sum = 0.0f32;
        for b in 0..bpr {
            let raw = v128_load(qp as *const v128);
            let w0 = i8x16_sub(v128_and(raw, mask0f), eight);
            let w1 = i8x16_sub(u8x16_shr(raw, 4), eight);
            let acc = dot16_i8_wasm_acc(
                dot16_i8_wasm_acc(i32x4_splat(0), w0, v128_load(xp as *const v128)),
                w1,
                v128_load(xp.add(16) as *const v128),
            );
            sum += (hsum_i32x4_wasm(acc) as f32) * (*ws.add(b) * *xs_base.add(b));
            qp = qp.add(16);
            xp = xp.add(32);
        }
        out[r - row_start] = sum;
    }
}

fn eval_q4_row_range(
    mat: &Q4Matrix,
    xin: &Q32InputVec,
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            unsafe { eval_q4_row_range_neon_dotprod(mat, xin, out, row_start, row_end); }
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe { eval_q4_row_range_avx2(mat, xin, out, row_start, row_end); }
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        unsafe { eval_q4_row_range_wasm_simd128(mat, xin, out, row_start, row_end); }
        return;
    }
    #[allow(unreachable_code)]
    {
        let bpr = mat.blocks_per_row;
        for r in row_start..row_end {
            let q_row = &mat.qs[r * bpr * 16..(r + 1) * bpr * 16];
            let s_row = &mat.scales[r * bpr..(r + 1) * bpr];
            let mut sum = 0.0f32;
            for b in 0..bpr {
                let qb = &q_row[b * 16..(b + 1) * 16];
                let xb = &xin.quants[b * 32..(b + 1) * 32];
                let mut idot = 0i32;
                for j in 0..16 {
                    let w0 = ((qb[j] & 0x0F) as i32) - 8;
                    let w1 = ((qb[j] >> 4) as i32) - 8;
                    idot += w0 * (xb[j] as i32) + w1 * (xb[j + 16] as i32);
                }
                sum += (idot as f32) * (s_row[b] * xin.scales[b]);
            }
            out[r - row_start] = sum;
        }
    }
}

/// Native 5-bit `GGML_TYPE_Q5_0` weight matrix (`22 B / 32 weights = 5.50 bpw`),
/// used heavily by `SmolLM2-135M` and `Qwen2.5-0.5B` `Q4_K_M` checkpoints where `cols % 256 != 0`.
#[derive(Debug, Clone)]
pub struct Q5Matrix {
    pub rows: usize,
    pub cols: usize,
    pub blocks_per_row: usize,
    /// Raw `llama.cpp` `block_q5_0` bytes (`rows * blocks_per_row * 22`).
    pub raw: Vec<u8>,
}

impl Q5Matrix {
    pub fn from_q5_0_bytes(raw: &[u8], rows: usize, cols: usize) -> Self {
        assert_eq!(cols % Q32_BLOCK, 0, "Q5_0 requires cols multiple of 32");
        let bpr = cols / Q32_BLOCK;
        assert_eq!(raw.len(), rows * bpr * 22);
        Self { rows, cols, blocks_per_row: bpr, raw: raw.to_vec() }
    }

    pub fn packed_bytes(&self) -> usize {
        self.raw.len()
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn eval_q5_row_range_neon_dotprod(
    mat: &Q5Matrix,
    xin: &Q32InputVec,
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    use std::arch::aarch64::*;
    let bpr = mat.blocks_per_row;
    let mask0f = vdupq_n_u8(0x0F);
    let bit16 = vdupq_n_u8(0x10);
    let c16 = vdupq_n_s8(16);
    let bitmask_arr: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    let bitmask = vld1q_u8(bitmask_arr.as_ptr());
    let xq_base = xin.quants.as_ptr();
    let xs_base = xin.scales.as_ptr();
    let lut = f16_lut();
    for r in row_start..row_end {
        let mut bp = mat.raw.as_ptr().add(r * bpr * 22);
        let mut xp = xq_base;
        let mut sum = 0.0f32;
        for b in 0..bpr {
            let d = *lut.get_unchecked(u16::from_le_bytes([*bp, *bp.add(1)]) as usize);
            let qh0 = vcombine_u8(vdup_n_u8(*bp.add(2)), vdup_n_u8(*bp.add(3)));
            let qh1 = vcombine_u8(vdup_n_u8(*bp.add(4)), vdup_n_u8(*bp.add(5)));
            let hi0 = vandq_u8(vtstq_u8(qh0, bitmask), bit16);
            let hi1 = vandq_u8(vtstq_u8(qh1, bitmask), bit16);
            let qs = vld1q_u8(bp.add(6));
            let w0 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qs, mask0f), hi0)), c16);
            let w1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(qs), hi1)), c16);
            let mut acc = vdupq_n_s32(0);
            acc = vdotq_s32(acc, w0, vld1q_s8(xp));
            acc = vdotq_s32(acc, w1, vld1q_s8(xp.add(16)));
            sum += (vaddvq_s32(acc) as f32) * (d * *xs_base.add(b));
            bp = bp.add(22);
            xp = xp.add(32);
        }
        out[r - row_start] = sum;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn eval_q5_row_range_avx2(
    mat: &Q5Matrix,
    xin: &Q32InputVec,
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    use std::arch::x86_64::*;
    let bpr = mat.blocks_per_row;
    let mask0f = _mm_set1_epi8(0x0F);
    let bit16 = _mm_set1_epi8(0x10);
    let c16 = _mm_set1_epi8(16);
    let bitmask = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128);
    let xq_base = xin.quants.as_ptr();
    let xs_base = xin.scales.as_ptr();
    let lut = f16_lut();
    for r in row_start..row_end {
        let mut bp = mat.raw.as_ptr().add(r * bpr * 22);
        let mut xp = xq_base;
        let mut sum = 0.0f32;
        for b in 0..bpr {
            let d = *lut.get_unchecked(u16::from_le_bytes([*bp, *bp.add(1)]) as usize);
            let b2 = *bp.add(2) as i8;
            let b3 = *bp.add(3) as i8;
            let b4 = *bp.add(4) as i8;
            let b5 = *bp.add(5) as i8;
            let qh0 = _mm_setr_epi8(b2, b2, b2, b2, b2, b2, b2, b2, b3, b3, b3, b3, b3, b3, b3, b3);
            let qh1 = _mm_setr_epi8(b4, b4, b4, b4, b4, b4, b4, b4, b5, b5, b5, b5, b5, b5, b5, b5);
            let hi0 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh0, bitmask), bitmask), bit16);
            let hi1 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh1, bitmask), bitmask), bit16);
            let qs = _mm_loadu_si128(bp.add(6) as *const __m128i);
            let w0 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(qs, mask0f), hi0), c16);
            let w1 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(qs, 4), mask0f), hi1), c16);
            let acc = _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_cvtepi8_epi16(w0), _mm256_cvtepi8_epi16(_mm_loadu_si128(xp as *const __m128i))),
                _mm256_madd_epi16(_mm256_cvtepi8_epi16(w1), _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(16) as *const __m128i))),
            );
            sum += (hsum256_epi32(acc) as f32) * (d * *xs_base.add(b));
            bp = bp.add(22);
            xp = xp.add(32);
        }
        out[r - row_start] = sum;
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
unsafe fn eval_q5_row_range_wasm_simd128(
    mat: &Q5Matrix,
    xin: &Q32InputVec,
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    use core::arch::wasm32::*;
    let bpr = mat.blocks_per_row;
    let mask0f = u8x16_splat(0x0F);
    let bit16 = u8x16_splat(0x10);
    let c16 = i8x16_splat(16);
    let bitmask = u8x16(1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128);
    let xq_base = xin.quants.as_ptr();
    let xs_base = xin.scales.as_ptr();
    let lut = f16_lut();
    for r in row_start..row_end {
        let mut bp = mat.raw.as_ptr().add(r * bpr * 22);
        let mut xp = xq_base;
        let mut sum = 0.0f32;
        for b in 0..bpr {
            let d = *lut.get_unchecked(u16::from_le_bytes([*bp, *bp.add(1)]) as usize);
            let b2 = *bp.add(2);
            let b3 = *bp.add(3);
            let b4 = *bp.add(4);
            let b5 = *bp.add(5);
            let qh0 = u8x16(b2, b2, b2, b2, b2, b2, b2, b2, b3, b3, b3, b3, b3, b3, b3, b3);
            let qh1 = u8x16(b4, b4, b4, b4, b4, b4, b4, b4, b5, b5, b5, b5, b5, b5, b5, b5);
            let hi0 = v128_and(u8x16_eq(v128_and(qh0, bitmask), bitmask), bit16);
            let hi1 = v128_and(u8x16_eq(v128_and(qh1, bitmask), bitmask), bit16);
            let qs = v128_load(bp.add(6) as *const v128);
            let w0 = i8x16_sub(v128_or(v128_and(qs, mask0f), hi0), c16);
            let w1 = i8x16_sub(v128_or(u8x16_shr(qs, 4), hi1), c16);
            let acc = dot16_i8_wasm_acc(
                dot16_i8_wasm_acc(i32x4_splat(0), w0, v128_load(xp as *const v128)),
                w1,
                v128_load(xp.add(16) as *const v128),
            );
            sum += (hsum_i32x4_wasm(acc) as f32) * (d * *xs_base.add(b));
            bp = bp.add(22);
            xp = xp.add(32);
        }
        out[r - row_start] = sum;
    }
}

fn eval_q5_row_range(
    mat: &Q5Matrix,
    xin: &Q32InputVec,
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            unsafe { eval_q5_row_range_neon_dotprod(mat, xin, out, row_start, row_end); }
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe { eval_q5_row_range_avx2(mat, xin, out, row_start, row_end); }
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        unsafe { eval_q5_row_range_wasm_simd128(mat, xin, out, row_start, row_end); }
        return;
    }
    #[allow(unreachable_code)]
    {
        let bpr = mat.blocks_per_row;
        let lut = f16_lut();
        for r in row_start..row_end {
            let row_raw = &mat.raw[r * bpr * 22..(r + 1) * bpr * 22];
            let mut sum = 0.0f32;
            for b in 0..bpr {
                let raw = &row_raw[b * 22..(b + 1) * 22];
                let d = lut[u16::from_le_bytes([raw[0], raw[1]]) as usize];
                let qh = u32::from_le_bytes([raw[2], raw[3], raw[4], raw[5]]);
                let qs = &raw[6..22];
                let xb = &xin.quants[b * 32..(b + 1) * 32];
                let mut idot = 0i32;
                for j in 0..16 {
                    let xh0 = (((qh >> j) & 1) << 4) as u8;
                    let xh1 = (((qh >> (j + 16)) & 1) << 4) as u8;
                    let w0 = (((qs[j] & 0x0F) | xh0) as i32) - 16;
                    let w1 = (((qs[j] >> 4) | xh1) as i32) - 16;
                    idot += w0 * (xb[j] as i32) + w1 * (xb[j + 16] as i32);
                }
                sum += (idot as f32) * (d * xin.scales[b]);
            }
            out[r - row_start] = sum;
        }
    }
}

/// Batched `Q5_0` GEMM (`B <= 16`): unpacks each `block_q5_0` ONCE across all `B` prompt tokens!
unsafe fn eval_q5_row_range_batched(
    mat: &Q5Matrix,
    xins: &[Q32InputVec],
    out_ptr: *mut f32,
    row_start: usize,
    row_end: usize,
) {
    let batch = xins.len();
    debug_assert!(batch <= 16);
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        eval_q5_row_range_batched_neon_dotprod(mat, xins, out_ptr, row_start, row_end);
        return;
    }
    let bpr = mat.blocks_per_row;
    let lut = f16_lut();
    let mut w_buf = [0i8; 32];
    for r in row_start..row_end {
        let mut sums = [0.0f32; 16];
        let row_raw = &mat.raw[r * bpr * 22..(r + 1) * bpr * 22];
        for b in 0..bpr {
            let raw = &row_raw[b * 22..(b + 1) * 22];
            let d = lut[u16::from_le_bytes([raw[0], raw[1]]) as usize];
            let qh = u32::from_le_bytes([raw[2], raw[3], raw[4], raw[5]]);
            let qs = &raw[6..22];
            for j in 0..16 {
                let xh0 = (((qh >> j) & 1) << 4) as u8;
                let xh1 = (((qh >> (j + 16)) & 1) << 4) as u8;
                w_buf[j] = (((qs[j] & 0x0F) | xh0) as i8) - 16;
                w_buf[j + 16] = (((qs[j] >> 4) | xh1) as i8) - 16;
            }
            for k in 0..batch {
                let xb = &xins[k].quants[b * 32..(b + 1) * 32];
                let mut idot = 0i32;
                for i in 0..32 {
                    idot += (w_buf[i] as i32) * (xb[i] as i32);
                }
                sums[k] += (idot as f32) * (d * xins[k].scales[b]);
            }
        }
        for k in 0..batch {
            *out_ptr.add(k * mat.rows + r) = sums[k];
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn eval_q5_row_range_batched_neon_dotprod(
    mat: &Q5Matrix,
    xins: &[Q32InputVec],
    out_ptr: *mut f32,
    row_start: usize,
    row_end: usize,
) {
    use std::arch::aarch64::*;
    let batch = xins.len();
    let bpr = mat.blocks_per_row;
    let mask0f = vdupq_n_u8(0x0F);
    let bit16 = vdupq_n_u8(0x10);
    let c16 = vdupq_n_s8(16);
    let bitmask_arr: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    let bitmask = vld1q_u8(bitmask_arr.as_ptr());
    let lut = f16_lut();
    for r in row_start..row_end {
        let mut sums = [0.0f32; 16];
        let mut bp = mat.raw.as_ptr().add(r * bpr * 22);
        for b in 0..bpr {
            let d = *lut.get_unchecked(u16::from_le_bytes([*bp, *bp.add(1)]) as usize);
            let qh0 = vcombine_u8(vdup_n_u8(*bp.add(2)), vdup_n_u8(*bp.add(3)));
            let qh1 = vcombine_u8(vdup_n_u8(*bp.add(4)), vdup_n_u8(*bp.add(5)));
            let hi0 = vandq_u8(vtstq_u8(qh0, bitmask), bit16);
            let hi1 = vandq_u8(vtstq_u8(qh1, bitmask), bit16);
            let qs = vld1q_u8(bp.add(6));
            let w0 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qs, mask0f), hi0)), c16);
            let w1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(qs), hi1)), c16);
            let off = b * 32;
            for k in 0..batch {
                let xp = xins.get_unchecked(k).quants.as_ptr().add(off);
                let mut acc = vdupq_n_s32(0);
                acc = vdotq_s32(acc, w0, vld1q_s8(xp));
                acc = vdotq_s32(acc, w1, vld1q_s8(xp.add(16)));
                sums[k] += (vaddvq_s32(acc) as f32) * (d * *xins.get_unchecked(k).scales.get_unchecked(b));
            }
            bp = bp.add(22);
        }
        for k in 0..batch {
            *out_ptr.add(k * mat.rows + r) = sums[k];
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn eval_q8_mat_row_range_neon_dotprod(
    mat: &Q8Matrix,
    xin: &Q32InputVec,
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    use std::arch::aarch64::*;
    let bpr = mat.blocks_per_row;
    let cols = mat.cols;
    let xq_base = xin.quants.as_ptr();
    let xs_base = xin.scales.as_ptr();
    let mut r = row_start;
    while r + 2 <= row_end {
        let mut wp0 = mat.qs.as_ptr().add(r * cols);
        let mut wp1 = wp0.add(cols);
        let ws0 = mat.scales.as_ptr().add(r * bpr);
        let ws1 = ws0.add(bpr);
        let mut xp = xq_base;
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        for b in 0..bpr {
            let x0 = vld1q_s8(xp);
            let x1 = vld1q_s8(xp.add(16));

            let mut a0 = vdupq_n_s32(0);
            let mut a1 = vdupq_n_s32(0);

            a0 = vdotq_s32(a0, vld1q_s8(wp0), x0);
            a1 = vdotq_s32(a1, vld1q_s8(wp1), x0);
            a0 = vdotq_s32(a0, vld1q_s8(wp0.add(16)), x1);
            a1 = vdotq_s32(a1, vld1q_s8(wp1.add(16)), x1);

            let p = vpaddq_s32(a0, a1);
            let p2 = vpaddq_s32(p, p);
            let xs = *xs_base.add(b);
            s0 += (vgetq_lane_s32::<0>(p2) as f32) * (*ws0.add(b) * xs);
            s1 += (vgetq_lane_s32::<1>(p2) as f32) * (*ws1.add(b) * xs);

            wp0 = wp0.add(32);
            wp1 = wp1.add(32);
            xp = xp.add(32);
        }
        let o = r - row_start;
        out[o] = s0;
        out[o + 1] = s1;
        r += 2;
    }
    while r < row_end {
        let mut wp = mat.qs.as_ptr().add(r * cols);
        let ws = mat.scales.as_ptr().add(r * bpr);
        let mut xp = xq_base;
        let mut sum = 0.0f32;
        for b in 0..bpr {
            let mut acc = vdupq_n_s32(0);
            acc = vdotq_s32(acc, vld1q_s8(wp), vld1q_s8(xp));
            acc = vdotq_s32(acc, vld1q_s8(wp.add(16)), vld1q_s8(xp.add(16)));
            sum += (vaddvq_s32(acc) as f32) * (*ws.add(b) * *xs_base.add(b));
            wp = wp.add(32);
            xp = xp.add(32);
        }
        out[r - row_start] = sum;
        r += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn eval_q8_mat_row_range_avx2(
    mat: &Q8Matrix,
    xin: &Q32InputVec,
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    use std::arch::x86_64::*;
    let bpr = mat.blocks_per_row;
    let xq_base = xin.quants.as_ptr();
    let xs_base = xin.scales.as_ptr();
    for r in row_start..row_end {
        let mut wp = mat.qs.as_ptr().add(r * mat.cols);
        let ws = mat.scales.as_ptr().add(r * bpr);
        let mut xp = xq_base;
        let mut sum = 0.0f32;
        for b in 0..bpr {
            let acc = _mm256_add_epi32(
                _mm256_madd_epi16(
                    _mm256_cvtepi8_epi16(_mm_loadu_si128(wp as *const __m128i)),
                    _mm256_cvtepi8_epi16(_mm_loadu_si128(xp as *const __m128i)),
                ),
                _mm256_madd_epi16(
                    _mm256_cvtepi8_epi16(_mm_loadu_si128(wp.add(16) as *const __m128i)),
                    _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(16) as *const __m128i)),
                ),
            );
            sum += (hsum256_epi32(acc) as f32) * (*ws.add(b) * *xs_base.add(b));
            wp = wp.add(32);
            xp = xp.add(32);
        }
        out[r - row_start] = sum;
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
unsafe fn eval_q8_mat_row_range_wasm_simd128(
    mat: &Q8Matrix,
    xin: &Q32InputVec,
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    use core::arch::wasm32::*;
    let bpr = mat.blocks_per_row;
    let xq_base = xin.quants.as_ptr();
    let xs_base = xin.scales.as_ptr();
    for r in row_start..row_end {
        let mut wp = mat.qs.as_ptr().add(r * mat.cols);
        let ws = mat.scales.as_ptr().add(r * bpr);
        let mut xp = xq_base;
        let mut sum = 0.0f32;
        for b in 0..bpr {
            let acc = dot16_i8_wasm_acc(
                dot16_i8_wasm_acc(i32x4_splat(0), v128_load(wp as *const v128), v128_load(xp as *const v128)),
                v128_load(wp.add(16) as *const v128),
                v128_load(xp.add(16) as *const v128),
            );
            sum += (hsum_i32x4_wasm(acc) as f32) * (*ws.add(b) * *xs_base.add(b));
            wp = wp.add(32);
            xp = xp.add(32);
        }
        out[r - row_start] = sum;
    }
}

fn eval_q8_mat_row_range(
    mat: &Q8Matrix,
    xin: &Q32InputVec,
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            unsafe { eval_q8_mat_row_range_neon_dotprod(mat, xin, out, row_start, row_end); }
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe { eval_q8_mat_row_range_avx2(mat, xin, out, row_start, row_end); }
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        unsafe { eval_q8_mat_row_range_wasm_simd128(mat, xin, out, row_start, row_end); }
        return;
    }
    #[allow(unreachable_code)]
    {
        let bpr = mat.blocks_per_row;
        for r in row_start..row_end {
            let q_row = &mat.qs[r * mat.cols..(r + 1) * mat.cols];
            let s_row = &mat.scales[r * bpr..(r + 1) * bpr];
            let mut sum = 0.0f32;
            for b in 0..bpr {
                let off = b * 32;
                let mut idot = 0i32;
                for i in 0..32 {
                    idot += (q_row[off + i] as i32) * (xin.quants[off + i] as i32);
                }
                sum += (idot as f32) * (s_row[b] * xin.scales[b]);
            }
            out[r - row_start] = sum;
        }
    }
}

/// Batched `Q8_0` GEMM (`B <= 16`): loads each 32-weight `Q8_0` block ONCE across all `B` tokens!
unsafe fn eval_q8_mat_row_range_batched(
    mat: &Q8Matrix,
    xins: &[Q32InputVec],
    out_ptr: *mut f32,
    row_start: usize,
    row_end: usize,
) {
    let batch = xins.len();
    debug_assert!(batch <= 16);
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        eval_q8_mat_row_range_batched_neon_dotprod(mat, xins, out_ptr, row_start, row_end);
        return;
    }
    let bpr = mat.blocks_per_row;
    for r in row_start..row_end {
        let mut sums = [0.0f32; 16];
        let q_row = &mat.qs[r * mat.cols..(r + 1) * mat.cols];
        let s_row = &mat.scales[r * bpr..(r + 1) * bpr];
        for b in 0..bpr {
            let off = b * 32;
            let ws = s_row[b];
            for k in 0..batch {
                let xb = &xins[k].quants[off..off + 32];
                let mut idot = 0i32;
                for i in 0..32 {
                    idot += (q_row[off + i] as i32) * (xb[i] as i32);
                }
                sums[k] += (idot as f32) * (ws * xins[k].scales[b]);
            }
        }
        for k in 0..batch {
            *out_ptr.add(k * mat.rows + r) = sums[k];
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn eval_q8_mat_row_range_batched_neon_dotprod(
    mat: &Q8Matrix,
    xins: &[Q32InputVec],
    out_ptr: *mut f32,
    row_start: usize,
    row_end: usize,
) {
    use std::arch::aarch64::*;
    let batch = xins.len();
    let bpr = mat.blocks_per_row;
    for r in row_start..row_end {
        let mut sums = [0.0f32; 16];
        let mut wp = mat.qs.as_ptr().add(r * mat.cols);
        let ws_ptr = mat.scales.as_ptr().add(r * bpr);
        for b in 0..bpr {
            let w0 = vld1q_s8(wp);
            let w1 = vld1q_s8(wp.add(16));
            let ws = *ws_ptr.add(b);
            let off = b * 32;
            for k in 0..batch {
                let xp = xins.get_unchecked(k).quants.as_ptr().add(off);
                let mut acc = vdupq_n_s32(0);
                acc = vdotq_s32(acc, w0, vld1q_s8(xp));
                acc = vdotq_s32(acc, w1, vld1q_s8(xp.add(16)));
                sums[k] += (vaddvq_s32(acc) as f32) * (ws * *xins.get_unchecked(k).scales.get_unchecked(b));
            }
            wp = wp.add(32);
        }
        for k in 0..batch {
            *out_ptr.add(k * mat.rows + r) = sums[k];
        }
    }
}

/// Native K-quant `GGML_TYPE_Q2_K` weight matrix (`84 B / 256 weights = 2.625 bpw`).
#[derive(Debug, Clone)]
pub struct Q2KMatrix {
    pub rows: usize,
    pub cols: usize,
    pub super_blocks_per_row: usize,
    /// Raw `llama.cpp` `block_q2_K` bytes (`rows * super_blocks_per_row * 84`).
    pub raw: Vec<u8>,
}

impl Q2KMatrix {
    pub fn from_q2_k_bytes(raw: &[u8], rows: usize, cols: usize) -> Self {
        assert_eq!(cols % QK_K, 0, "Q2_K requires cols multiple of 256");
        let sbpr = cols / QK_K;
        assert_eq!(raw.len(), rows * sbpr * 84);
        Self { rows, cols, super_blocks_per_row: sbpr, raw: raw.to_vec() }
    }

    pub fn packed_bytes(&self) -> usize {
        self.raw.len()
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn eval_q2k_row_range_neon_dotprod(
    mat: &Q2KMatrix,
    xin: &Q32InputVec,
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    use std::arch::aarch64::*;
    let sbpr = mat.super_blocks_per_row;
    let lut = f16_lut();
    let mask3 = vdupq_n_u8(3);
    let zero = vdupq_n_s32(0);
    let xq_base = xin.quants.as_ptr();
    let xs_base = xin.scales.as_ptr();
    let xsum_base = xin.q_sums_16.as_ptr();
    let row_bytes = sbpr * 84;
    let mut r = row_start;
    while r + 2 <= row_end {
        let mut bp0 = mat.raw.as_ptr().add(r * row_bytes);
        let mut bp1 = bp0.add(row_bytes);
        let mut xp = xq_base;
        let mut xsp = xs_base;
        let mut xsump = xsum_base;
        let mut sum0 = 0.0f32;
        let mut sum1 = 0.0f32;
        for _sb in 0..sbpr {
            let scales0 = bp0;
            let qp0 = bp0.add(16);
            let d0 = *lut.get_unchecked(u16::from_le_bytes([*bp0.add(80), *bp0.add(81)]) as usize);
            let dmin0 = *lut.get_unchecked(u16::from_le_bytes([*bp0.add(82), *bp0.add(83)]) as usize);

            let scales1 = bp1;
            let qp1 = bp1.add(16);
            let d1 = *lut.get_unchecked(u16::from_le_bytes([*bp1.add(80), *bp1.add(81)]) as usize);
            let dmin1 = *lut.get_unchecked(u16::from_le_bytes([*bp1.add(82), *bp1.add(83)]) as usize);

            let mut is = 0usize;
            let mut d_acc0 = 0.0f32;
            let mut m_acc0 = 0.0f32;
            let mut d_acc1 = 0.0f32;
            let mut m_acc1 = 0.0f32;
            for half in 0..2 {
                let mut q0_a = vld1q_u8(qp0.add(half * 32));
                let mut q0_b = vld1q_u8(qp0.add(half * 32 + 16));
                let mut q1_a = vld1q_u8(qp1.add(half * 32));
                let mut q1_b = vld1q_u8(qp1.add(half * 32 + 16));
                for _j in 0..4 {
                    let sc0_0 = *scales0.add(is);
                    let sc0_1 = *scales0.add(is + 1);
                    let sc1_0 = *scales1.add(is);
                    let sc1_1 = *scales1.add(is + 1);
                    is += 2;
                    let x0 = vld1q_s8(xp);
                    let x1 = vld1q_s8(xp.add(16));

                    let a0_0 = vdotq_s32(zero, vreinterpretq_s8_u8(vandq_u8(q0_a, mask3)), x0);
                    let a0_1 = vdotq_s32(zero, vreinterpretq_s8_u8(vandq_u8(q0_b, mask3)), x1);
                    let a1_0 = vdotq_s32(zero, vreinterpretq_s8_u8(vandq_u8(q1_a, mask3)), x0);
                    let a1_1 = vdotq_s32(zero, vreinterpretq_s8_u8(vandq_u8(q1_b, mask3)), x1);

                    let p = vpaddq_s32(vpaddq_s32(a0_0, a0_1), vpaddq_s32(a1_0, a1_1));
                    let xsum0 = *xsump;
                    let xsum1 = *xsump.add(1);
                    let xs_b = *xsp;

                    let id0_0 = vgetq_lane_s32::<0>(p);
                    let id0_1 = vgetq_lane_s32::<1>(p);
                    let id1_0 = vgetq_lane_s32::<2>(p);
                    let id1_1 = vgetq_lane_s32::<3>(p);

                    d_acc0 += ((id0_0 * ((sc0_0 & 0x0F) as i32) + id0_1 * ((sc0_1 & 0x0F) as i32)) as f32) * xs_b;
                    m_acc0 += ((xsum0 * ((sc0_0 >> 4) as i32) + xsum1 * ((sc0_1 >> 4) as i32)) as f32) * xs_b;
                    d_acc1 += ((id1_0 * ((sc1_0 & 0x0F) as i32) + id1_1 * ((sc1_1 & 0x0F) as i32)) as f32) * xs_b;
                    m_acc1 += ((xsum0 * ((sc1_0 >> 4) as i32) + xsum1 * ((sc1_1 >> 4) as i32)) as f32) * xs_b;

                    q0_a = vshrq_n_u8::<2>(q0_a);
                    q0_b = vshrq_n_u8::<2>(q0_b);
                    q1_a = vshrq_n_u8::<2>(q1_a);
                    q1_b = vshrq_n_u8::<2>(q1_b);
                    xp = xp.add(32);
                    xsp = xsp.add(1);
                    xsump = xsump.add(2);
                }
            }
            sum0 += d0 * d_acc0 - dmin0 * m_acc0;
            sum1 += d1 * d_acc1 - dmin1 * m_acc1;
            bp0 = bp0.add(84);
            bp1 = bp1.add(84);
        }
        let o = r - row_start;
        out[o] = sum0;
        out[o + 1] = sum1;
        r += 2;
    }
    while r < row_end {
        let mut bp = mat.raw.as_ptr().add(r * row_bytes);
        let mut xp = xq_base;
        let mut xsp = xs_base;
        let mut xsump = xsum_base;
        let mut sum = 0.0f32;
        for _sb in 0..sbpr {
            let scales = bp;
            let qp = bp.add(16);
            let d = *lut.get_unchecked(u16::from_le_bytes([*bp.add(80), *bp.add(81)]) as usize);
            let dmin = *lut.get_unchecked(u16::from_le_bytes([*bp.add(82), *bp.add(83)]) as usize);
            let mut is = 0usize;
            let mut d_acc = 0.0f32;
            let mut m_acc = 0.0f32;
            for half in 0..2 {
                let mut q0 = vld1q_u8(qp.add(half * 32));
                let mut q1 = vld1q_u8(qp.add(half * 32 + 16));
                for _j in 0..4 {
                    let sc0 = *scales.add(is);
                    let sc1 = *scales.add(is + 1);
                    is += 2;
                    let w0 = vreinterpretq_s8_u8(vandq_u8(q0, mask3));
                    let w1 = vreinterpretq_s8_u8(vandq_u8(q1, mask3));
                    let x0 = vld1q_s8(xp);
                    let x1 = vld1q_s8(xp.add(16));
                    let idot0 = vaddvq_s32(vdotq_s32(zero, w0, x0));
                    let idot1 = vaddvq_s32(vdotq_s32(zero, w1, x1));
                    let xsum0 = *xsump;
                    let xsum1 = *xsump.add(1);
                    let xs_b = *xsp;
                    d_acc += ((idot0 * ((sc0 & 0x0F) as i32) + idot1 * ((sc1 & 0x0F) as i32)) as f32) * xs_b;
                    m_acc += ((xsum0 * ((sc0 >> 4) as i32) + xsum1 * ((sc1 >> 4) as i32)) as f32) * xs_b;
                    q0 = vshrq_n_u8::<2>(q0);
                    q1 = vshrq_n_u8::<2>(q1);
                    xp = xp.add(32);
                    xsp = xsp.add(1);
                    xsump = xsump.add(2);
                }
            }
            sum += d * d_acc - dmin * m_acc;
            bp = bp.add(84);
        }
        out[r - row_start] = sum;
        r += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn eval_q2k_row_range_avx2(
    mat: &Q2KMatrix,
    xin: &Q32InputVec,
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    use std::arch::x86_64::*;
    let sbpr = mat.super_blocks_per_row;
    let lut = f16_lut();
    let mask3 = _mm_set1_epi8(3);
    let xq_base = xin.quants.as_ptr();
    let xs_base = xin.scales.as_ptr();
    let xsum_base = xin.q_sums_16.as_ptr();
    for r in row_start..row_end {
        let mut bp = mat.raw.as_ptr().add(r * sbpr * 84);
        let mut xp = xq_base;
        let mut xsp = xs_base;
        let mut xsump = xsum_base;
        let mut sum = 0.0f32;
        for _sb in 0..sbpr {
            let scales = bp;
            let qp = bp.add(16);
            let d = *lut.get_unchecked(u16::from_le_bytes([*bp.add(80), *bp.add(81)]) as usize);
            let dmin = *lut.get_unchecked(u16::from_le_bytes([*bp.add(82), *bp.add(83)]) as usize);
            let mut is = 0usize;
            let mut d_acc = 0.0f32;
            let mut m_acc = 0.0f32;
            for half in 0..2 {
                let mut q0 = _mm_loadu_si128(qp.add(half * 32) as *const __m128i);
                let mut q1 = _mm_loadu_si128(qp.add(half * 32 + 16) as *const __m128i);
                for _j in 0..4 {
                    let sc0 = *scales.add(is);
                    let sc1 = *scales.add(is + 1);
                    is += 2;
                    let w0 = _mm256_cvtepu8_epi16(_mm_and_si128(q0, mask3));
                    let w1 = _mm256_cvtepu8_epi16(_mm_and_si128(q1, mask3));
                    let x0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(xp as *const __m128i));
                    let x1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(16) as *const __m128i));
                    let idot0 = hsum256_epi32(_mm256_madd_epi16(w0, x0));
                    let idot1 = hsum256_epi32(_mm256_madd_epi16(w1, x1));
                    let xsum0 = *xsump;
                    let xsum1 = *xsump.add(1);
                    let xs_b = *xsp;
                    d_acc += ((idot0 * ((sc0 & 0x0F) as i32) + idot1 * ((sc1 & 0x0F) as i32)) as f32) * xs_b;
                    m_acc += ((xsum0 * ((sc0 >> 4) as i32) + xsum1 * ((sc1 >> 4) as i32)) as f32) * xs_b;
                    q0 = _mm_srli_epi16(q0, 2);
                    q1 = _mm_srli_epi16(q1, 2);
                    xp = xp.add(32);
                    xsp = xsp.add(1);
                    xsump = xsump.add(2);
                }
            }
            sum += d * d_acc - dmin * m_acc;
            bp = bp.add(84);
        }
        out[r - row_start] = sum;
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
unsafe fn eval_q2k_row_range_wasm_simd128(
    mat: &Q2KMatrix,
    xin: &Q32InputVec,
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    use core::arch::wasm32::*;
    let sbpr = mat.super_blocks_per_row;
    let lut = f16_lut();
    let mask3 = u8x16_splat(3);
    let zero = i32x4_splat(0);
    let xq_base = xin.quants.as_ptr();
    let xs_base = xin.scales.as_ptr();
    let xsum_base = xin.q_sums_16.as_ptr();
    for r in row_start..row_end {
        let mut bp = mat.raw.as_ptr().add(r * sbpr * 84);
        let mut xp = xq_base;
        let mut xsp = xs_base;
        let mut xsump = xsum_base;
        let mut sum = 0.0f32;
        for _sb in 0..sbpr {
            let scales = bp;
            let qp = bp.add(16);
            let d = *lut.get_unchecked(u16::from_le_bytes([*bp.add(80), *bp.add(81)]) as usize);
            let dmin = *lut.get_unchecked(u16::from_le_bytes([*bp.add(82), *bp.add(83)]) as usize);
            let mut is = 0usize;
            let mut d_acc = 0.0f32;
            let mut m_acc = 0.0f32;
            for half in 0..2 {
                let mut q0 = v128_load(qp.add(half * 32) as *const v128);
                let mut q1 = v128_load(qp.add(half * 32 + 16) as *const v128);
                for _j in 0..4 {
                    let sc0 = *scales.add(is);
                    let sc1 = *scales.add(is + 1);
                    is += 2;
                    let w0 = v128_and(q0, mask3);
                    let w1 = v128_and(q1, mask3);
                    let x0 = v128_load(xp as *const v128);
                    let x1 = v128_load(xp.add(16) as *const v128);
                    let idot0 = hsum_i32x4_wasm(dot16_i8_wasm_acc(zero, w0, x0));
                    let idot1 = hsum_i32x4_wasm(dot16_i8_wasm_acc(zero, w1, x1));
                    let xsum0 = *xsump;
                    let xsum1 = *xsump.add(1);
                    let xs_b = *xsp;
                    d_acc += ((idot0 * ((sc0 & 0x0F) as i32) + idot1 * ((sc1 & 0x0F) as i32)) as f32) * xs_b;
                    m_acc += ((xsum0 * ((sc0 >> 4) as i32) + xsum1 * ((sc1 >> 4) as i32)) as f32) * xs_b;
                    q0 = u8x16_shr(q0, 2);
                    q1 = u8x16_shr(q1, 2);
                    xp = xp.add(32);
                    xsp = xsp.add(1);
                    xsump = xsump.add(2);
                }
            }
            sum += d * d_acc - dmin * m_acc;
            bp = bp.add(84);
        }
        out[r - row_start] = sum;
    }
}

fn eval_q2k_row_range(
    mat: &Q2KMatrix,
    xin: &Q32InputVec,
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            unsafe { eval_q2k_row_range_neon_dotprod(mat, xin, out, row_start, row_end); }
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe { eval_q2k_row_range_avx2(mat, xin, out, row_start, row_end); }
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        unsafe { eval_q2k_row_range_wasm_simd128(mat, xin, out, row_start, row_end); }
        return;
    }
    #[allow(unreachable_code)]
    {
        let sbpr = mat.super_blocks_per_row;
        let lut = f16_lut();
        for r in row_start..row_end {
            let row_raw = &mat.raw[r * sbpr * 84..(r + 1) * sbpr * 84];
            let mut sum = 0.0f32;
            for sb in 0..sbpr {
                let raw = &row_raw[sb * 84..(sb + 1) * 84];
                let scales = &raw[0..16];
                let qs = &raw[16..80];
                let d = lut[u16::from_le_bytes([raw[80], raw[81]]) as usize];
                let dmin = lut[u16::from_le_bytes([raw[82], raw[83]]) as usize];
                let xq = &xin.quants[sb * QK_K..(sb + 1) * QK_K];
                let xs = &xin.scales[sb * 8..(sb + 1) * 8];
                let mut is = 0usize;
                let mut pos = 0usize;
                for half in 0..2 {
                    let q = &qs[half * 32..(half + 1) * 32];
                    for j in 0..4 {
                        let shift = j * 2;
                        let sc0 = scales[is];
                        is += 1;
                        let mut idot0 = 0i32;
                        let mut xsum0 = 0i32;
                        for l in 0..16 {
                            let xv = xq[pos + l] as i32;
                            idot0 += (((q[l] >> shift) & 3) as i32) * xv;
                            xsum0 += xv;
                        }
                        let xs_b = xs[pos / 32];
                        sum += ((d * ((sc0 & 0x0F) as f32)) * (idot0 as f32)
                            - (dmin * ((sc0 >> 4) as f32)) * (xsum0 as f32))
                            * xs_b;
                        pos += 16;

                        let sc1 = scales[is];
                        is += 1;
                        let mut idot1 = 0i32;
                        let mut xsum1 = 0i32;
                        for l in 0..16 {
                            let xv = xq[pos + l] as i32;
                            idot1 += (((q[l + 16] >> shift) & 3) as i32) * xv;
                            xsum1 += xv;
                        }
                        sum += ((d * ((sc1 & 0x0F) as f32)) * (idot1 as f32)
                            - (dmin * ((sc1 >> 4) as f32)) * (xsum1 as f32))
                            * xs_b;
                        pos += 16;
                    }
                }
            }
            out[r - row_start] = sum;
        }
    }
}

/// Batched `Q2_K` GEMM (`B <= 16`): unpacks each 256-weight superblock ONCE across all `B` tokens!
unsafe fn eval_q2k_row_range_batched(
    mat: &Q2KMatrix,
    xins: &[Q32InputVec],
    out_ptr: *mut f32,
    row_start: usize,
    row_end: usize,
) {
    let batch = xins.len();
    debug_assert!(batch <= 16);
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        eval_q2k_row_range_batched_neon_dotprod(mat, xins, out_ptr, row_start, row_end);
        return;
    }
    let sbpr = mat.super_blocks_per_row;
    let lut = f16_lut();
    let mut w_buf = [0i8; 256];
    let mut dl = [0.0f32; 16];
    let mut ml = [0.0f32; 16];
    for r in row_start..row_end {
        let mut sums = [0.0f32; 16];
        let row_raw = &mat.raw[r * sbpr * 84..(r + 1) * sbpr * 84];
        for sb in 0..sbpr {
            let raw = &row_raw[sb * 84..(sb + 1) * 84];
            let scales = &raw[0..16];
            let qs = &raw[16..80];
            let d = lut[u16::from_le_bytes([raw[80], raw[81]]) as usize];
            let dmin = lut[u16::from_le_bytes([raw[82], raw[83]]) as usize];
            for i in 0..16 {
                dl[i] = d * ((scales[i] & 0x0F) as f32);
                ml[i] = dmin * ((scales[i] >> 4) as f32);
            }
            let mut pos = 0usize;
            for half in 0..2 {
                let q = &qs[half * 32..(half + 1) * 32];
                for j in 0..4 {
                    let shift = j * 2;
                    for l in 0..16 {
                        w_buf[pos + l] = ((q[l] >> shift) & 3) as i8;
                        w_buf[pos + 16 + l] = ((q[l + 16] >> shift) & 3) as i8;
                    }
                    pos += 32;
                }
            }
            for k in 0..batch {
                let xq = &xins[k].quants[sb * QK_K..(sb + 1) * QK_K];
                let xs = &xins[k].scales[sb * 8..(sb + 1) * 8];
                let mut sb_sum = 0.0f32;
                for ib in 0..16 {
                    let off = ib * 16;
                    let mut idot = 0i32;
                    let mut xsum = 0i32;
                    for i in 0..16 {
                        let xv = xq[off + i] as i32;
                        idot += (w_buf[off + i] as i32) * xv;
                        xsum += xv;
                    }
                    sb_sum += (dl[ib] * (idot as f32) - ml[ib] * (xsum as f32)) * xs[ib / 2];
                }
                sums[k] += sb_sum;
            }
        }
        for k in 0..batch {
            *out_ptr.add(k * mat.rows + r) = sums[k];
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn eval_q2k_row_range_batched_neon_dotprod(
    mat: &Q2KMatrix,
    xins: &[Q32InputVec],
    out_ptr: *mut f32,
    row_start: usize,
    row_end: usize,
) {
    use std::arch::aarch64::*;
    let batch = xins.len();
    let sbpr = mat.super_blocks_per_row;
    let lut = f16_lut();
    let mask03 = vdupq_n_u8(0x03);
    let mut w_vecs = [vdupq_n_s8(0); 16];
    let mut dl = [0.0f32; 16];
    let mut ml = [0.0f32; 16];
    for r in row_start..row_end {
        let mut sums = [0.0f32; 16];
        let mut bp = mat.raw.as_ptr().add(r * sbpr * 84);
        for sb in 0..sbpr {
            let d = *lut.get_unchecked(u16::from_le_bytes([*bp.add(80), *bp.add(81)]) as usize);
            let dmin = *lut.get_unchecked(u16::from_le_bytes([*bp.add(82), *bp.add(83)]) as usize);
            for i in 0..16 {
                let sc = *bp.add(i);
                dl[i] = d * ((sc & 0x0F) as f32);
                ml[i] = dmin * ((sc >> 4) as f32);
            }
            let qs_base = bp.add(16);
            let mut vi = 0usize;
            for half in 0..2 {
                let q0 = vld1q_u8(qs_base.add(half * 32));
                let q1 = vld1q_u8(qs_base.add(half * 32 + 16));
                w_vecs[vi] = vreinterpretq_s8_u8(vandq_u8(q0, mask03));
                w_vecs[vi + 1] = vreinterpretq_s8_u8(vandq_u8(q1, mask03));
                w_vecs[vi + 2] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(q0), mask03));
                w_vecs[vi + 3] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(q1), mask03));
                w_vecs[vi + 4] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(q0), mask03));
                w_vecs[vi + 5] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(q1), mask03));
                w_vecs[vi + 6] = vreinterpretq_s8_u8(vshrq_n_u8::<6>(q0));
                w_vecs[vi + 7] = vreinterpretq_s8_u8(vshrq_n_u8::<6>(q1));
                vi += 8;
            }
            let q_off = sb * QK_K;
            let s_off = sb * 8;
            let xsum_off = sb * 16;
            for k in 0..batch {
                let xin = xins.get_unchecked(k);
                let xq = xin.quants.as_ptr().add(q_off);
                let xs = xin.scales.as_ptr().add(s_off);
                let xsums = xin.q_sums_16.as_ptr().add(xsum_off);
                let mut sb_sum = 0.0f32;
                for ib in 0..16 {
                    let xv = vld1q_s8(xq.add(ib * 16));
                    let idot = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), w_vecs[ib], xv));
                    let xsum = *xsums.add(ib);
                    sb_sum += (dl[ib] * (idot as f32) - ml[ib] * (xsum as f32)) * *xs.add(ib / 2);
                }
                sums[k] += sb_sum;
            }
            bp = bp.add(84);
        }
        for k in 0..batch {
            *out_ptr.add(k * mat.rows + r) = sums[k];
        }
    }
}

/// Native K-quant `GGML_TYPE_Q3_K` weight matrix (`110 B / 256 weights = 3.4375 bpw`).
#[derive(Debug, Clone)]
pub struct Q3KMatrix {
    pub rows: usize,
    pub cols: usize,
    pub super_blocks_per_row: usize,
    /// Raw `llama.cpp` `block_q3_K` bytes (`rows * super_blocks_per_row * 110`).
    pub raw: Vec<u8>,
}

impl Q3KMatrix {
    pub fn from_q3_k_bytes(raw: &[u8], rows: usize, cols: usize) -> Self {
        assert_eq!(cols % QK_K, 0, "Q3_K requires cols multiple of 256");
        let sbpr = cols / QK_K;
        assert_eq!(raw.len(), rows * sbpr * 110);
        Self { rows, cols, super_blocks_per_row: sbpr, raw: raw.to_vec() }
    }

    pub fn packed_bytes(&self) -> usize {
        self.raw.len()
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn eval_q3k_row_range_neon_dotprod(
    mat: &Q3KMatrix,
    xin: &Q32InputVec,
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    use std::arch::aarch64::*;
    let sbpr = mat.super_blocks_per_row;
    let lut = f16_lut();
    let mask3 = vdupq_n_u8(3);
    let four = vdupq_n_u8(4);
    let zero = vdupq_n_s32(0);
    let xq_base = xin.quants.as_ptr();
    let xs_base = xin.scales.as_ptr();
    for r in row_start..row_end {
        let mut bp = mat.raw.as_ptr().add(r * sbpr * 110);
        let mut xp = xq_base;
        let mut xsp = xs_base;
        let mut sum = 0.0f32;
        for _sb in 0..sbpr {
            let hm0 = vld1q_u8(bp);
            let hm1 = vld1q_u8(bp.add(16));
            let qp = bp.add(32);
            let sc = unpack_q3_k_scales(std::slice::from_raw_parts(bp.add(96), 12));
            let d = *lut.get_unchecked(u16::from_le_bytes([*bp.add(108), *bp.add(109)]) as usize);
            let mut sb_acc = 0.0f32;
            let mut ib = 0usize;
            for half in 0..2 {
                let mut q0 = vld1q_u8(qp.add(half * 32));
                let mut q1 = vld1q_u8(qp.add(half * 32 + 16));
                let mut vmask = vdupq_n_u8(1u8 << (half * 4));
                for _sh_i in 0..4 {
                    let sub0 = vbicq_u8(four, vtstq_u8(hm0, vmask));
                    let sub1 = vbicq_u8(four, vtstq_u8(hm1, vmask));
                    let w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q0, mask3)), vreinterpretq_s8_u8(sub0));
                    let w1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q1, mask3)), vreinterpretq_s8_u8(sub1));
                    let idot0 = vaddvq_s32(vdotq_s32(zero, w0, vld1q_s8(xp)));
                    let idot1 = vaddvq_s32(vdotq_s32(zero, w1, vld1q_s8(xp.add(16))));
                    sb_acc += ((idot0 * (sc[ib] as i32) + idot1 * (sc[ib + 1] as i32)) as f32) * *xsp;
                    ib += 2;
                    q0 = vshrq_n_u8::<2>(q0);
                    q1 = vshrq_n_u8::<2>(q1);
                    vmask = vshlq_n_u8::<1>(vmask);
                    xp = xp.add(32);
                    xsp = xsp.add(1);
                }
            }
            sum += d * sb_acc;
            bp = bp.add(110);
        }
        out[r - row_start] = sum;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn eval_q3k_row_range_avx2(
    mat: &Q3KMatrix,
    xin: &Q32InputVec,
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    use std::arch::x86_64::*;
    let sbpr = mat.super_blocks_per_row;
    let lut = f16_lut();
    let mask3 = _mm_set1_epi8(3);
    let four = _mm_set1_epi8(4);
    let zero128 = _mm_setzero_si128();
    let xq_base = xin.quants.as_ptr();
    let xs_base = xin.scales.as_ptr();
    for r in row_start..row_end {
        let mut bp = mat.raw.as_ptr().add(r * sbpr * 110);
        let mut xp = xq_base;
        let mut xsp = xs_base;
        let mut sum = 0.0f32;
        for _sb in 0..sbpr {
            let hm0 = _mm_loadu_si128(bp as *const __m128i);
            let hm1 = _mm_loadu_si128(bp.add(16) as *const __m128i);
            let qp = bp.add(32);
            let sc = unpack_q3_k_scales(std::slice::from_raw_parts(bp.add(96), 12));
            let d = *lut.get_unchecked(u16::from_le_bytes([*bp.add(108), *bp.add(109)]) as usize);
            let mut sb_acc = 0.0f32;
            let mut ib = 0usize;
            for half in 0..2 {
                let mut q0 = _mm_loadu_si128(qp.add(half * 32) as *const __m128i);
                let mut q1 = _mm_loadu_si128(qp.add(half * 32 + 16) as *const __m128i);
                let mut m_byte = 1u8 << (half * 4);
                for _sh_i in 0..4 {
                    let vmask = _mm_set1_epi8(m_byte as i8);
                    let sub0 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(hm0, vmask), zero128), four);
                    let sub1 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(hm1, vmask), zero128), four);
                    let w0 = _mm256_cvtepi8_epi16(_mm_sub_epi8(_mm_and_si128(q0, mask3), sub0));
                    let w1 = _mm256_cvtepi8_epi16(_mm_sub_epi8(_mm_and_si128(q1, mask3), sub1));
                    let x0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(xp as *const __m128i));
                    let x1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(16) as *const __m128i));
                    let idot0 = hsum256_epi32(_mm256_madd_epi16(w0, x0));
                    let idot1 = hsum256_epi32(_mm256_madd_epi16(w1, x1));
                    sb_acc += ((idot0 * (sc[ib] as i32) + idot1 * (sc[ib + 1] as i32)) as f32) * *xsp;
                    ib += 2;
                    q0 = _mm_srli_epi16(q0, 2);
                    q1 = _mm_srli_epi16(q1, 2);
                    m_byte <<= 1;
                    xp = xp.add(32);
                    xsp = xsp.add(1);
                }
            }
            sum += d * sb_acc;
            bp = bp.add(110);
        }
        out[r - row_start] = sum;
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
unsafe fn eval_q3k_row_range_wasm_simd128(
    mat: &Q3KMatrix,
    xin: &Q32InputVec,
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    use core::arch::wasm32::*;
    let sbpr = mat.super_blocks_per_row;
    let lut = f16_lut();
    let mask3 = u8x16_splat(3);
    let four = u8x16_splat(4);
    let zero8 = u8x16_splat(0);
    let zero32 = i32x4_splat(0);
    let xq_base = xin.quants.as_ptr();
    let xs_base = xin.scales.as_ptr();
    for r in row_start..row_end {
        let mut bp = mat.raw.as_ptr().add(r * sbpr * 110);
        let mut xp = xq_base;
        let mut xsp = xs_base;
        let mut sum = 0.0f32;
        for _sb in 0..sbpr {
            let hm0 = v128_load(bp as *const v128);
            let hm1 = v128_load(bp.add(16) as *const v128);
            let qp = bp.add(32);
            let sc = unpack_q3_k_scales(std::slice::from_raw_parts(bp.add(96), 12));
            let d = *lut.get_unchecked(u16::from_le_bytes([*bp.add(108), *bp.add(109)]) as usize);
            let mut sb_acc = 0.0f32;
            let mut ib = 0usize;
            for half in 0..2 {
                let mut q0 = v128_load(qp.add(half * 32) as *const v128);
                let mut q1 = v128_load(qp.add(half * 32 + 16) as *const v128);
                let mut m_byte = 1u8 << (half * 4);
                for _sh_i in 0..4 {
                    let vmask = u8x16_splat(m_byte);
                    let sub0 = v128_and(u8x16_eq(v128_and(hm0, vmask), zero8), four);
                    let sub1 = v128_and(u8x16_eq(v128_and(hm1, vmask), zero8), four);
                    let w0 = i8x16_sub(v128_and(q0, mask3), sub0);
                    let w1 = i8x16_sub(v128_and(q1, mask3), sub1);
                    let idot0 = hsum_i32x4_wasm(dot16_i8_wasm_acc(zero32, w0, v128_load(xp as *const v128)));
                    let idot1 = hsum_i32x4_wasm(dot16_i8_wasm_acc(zero32, w1, v128_load(xp.add(16) as *const v128)));
                    sb_acc += ((idot0 * (sc[ib] as i32) + idot1 * (sc[ib + 1] as i32)) as f32) * *xsp;
                    ib += 2;
                    q0 = u8x16_shr(q0, 2);
                    q1 = u8x16_shr(q1, 2);
                    m_byte <<= 1;
                    xp = xp.add(32);
                    xsp = xsp.add(1);
                }
            }
            sum += d * sb_acc;
            bp = bp.add(110);
        }
        out[r - row_start] = sum;
    }
}

fn eval_q3k_row_range(
    mat: &Q3KMatrix,
    xin: &Q32InputVec,
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            unsafe { eval_q3k_row_range_neon_dotprod(mat, xin, out, row_start, row_end); }
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe { eval_q3k_row_range_avx2(mat, xin, out, row_start, row_end); }
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        unsafe { eval_q3k_row_range_wasm_simd128(mat, xin, out, row_start, row_end); }
        return;
    }
    #[allow(unreachable_code)]
    {
        let sbpr = mat.super_blocks_per_row;
        let lut = f16_lut();
        let mut q_buf = [0i8; 256];
        for r in row_start..row_end {
            let row_raw = &mat.raw[r * sbpr * 110..(r + 1) * sbpr * 110];
            let mut sum = 0.0f32;
            for sb in 0..sbpr {
                let raw = &row_raw[sb * 110..(sb + 1) * 110];
                let hmask = &raw[0..32];
                let qs = &raw[32..96];
                let sc = unpack_q3_k_scales(&raw[96..108]);
                let d = lut[u16::from_le_bytes([raw[108], raw[109]]) as usize];
                for half in 0..2 {
                    let mut m = 1u8 << (half * 4);
                    let q = &qs[half * 32..(half + 1) * 32];
                    for sh_i in 0..4 {
                        let shift = sh_i * 2;
                        let base = half * 128 + sh_i * 32;
                        for l in 0..32 {
                            q_buf[base + l] = (((q[l] >> shift) & 3) as i8)
                                - if (hmask[l] & m) != 0 { 0 } else { 4 };
                        }
                        m <<= 1;
                    }
                }
                let xq = &xin.quants[sb * QK_K..(sb + 1) * QK_K];
                let xs = &xin.scales[sb * 8..(sb + 1) * 8];
                let mut sb_acc = 0.0f32;
                for ib in 0..16 {
                    let off = ib * 16;
                    let mut idot = 0i32;
                    for i in 0..16 {
                        idot += (q_buf[off + i] as i32) * (xq[off + i] as i32);
                    }
                    sb_acc += (idot as f32) * ((sc[ib] as f32) * xs[ib / 2]);
                }
                sum += d * sb_acc;
            }
            out[r - row_start] = sum;
        }
    }
}

/// Batched `Q3_K` GEMM (`B <= 16`): unpacks each 256-weight superblock ONCE across all `B` tokens!
unsafe fn eval_q3k_row_range_batched(
    mat: &Q3KMatrix,
    xins: &[Q32InputVec],
    out_ptr: *mut f32,
    row_start: usize,
    row_end: usize,
) {
    let batch = xins.len();
    debug_assert!(batch <= 16);
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        eval_q3k_row_range_batched_neon_dotprod(mat, xins, out_ptr, row_start, row_end);
        return;
    }
    let sbpr = mat.super_blocks_per_row;
    let lut = f16_lut();
    let mut q_buf = [0i8; QK_K];
    for r in row_start..row_end {
        let mut sums = [0.0f32; 16];
        let row_raw = &mat.raw[r * sbpr * 110..(r + 1) * sbpr * 110];
        for sb in 0..sbpr {
            let raw = &row_raw[sb * 110..(sb + 1) * 110];
            let hmask = &raw[0..32];
            let qs = &raw[32..96];
            let sc = unpack_q3_k_scales(&raw[96..108]);
            let d = lut[u16::from_le_bytes([raw[108], raw[109]]) as usize];
            for half in 0..2 {
                let mut m = 1u8 << (half * 4);
                let q = &qs[half * 32..(half + 1) * 32];
                for sh_i in 0..4 {
                    let shift = sh_i * 2;
                    let base = half * 128 + sh_i * 32;
                    for l in 0..32 {
                        q_buf[base + l] = (((q[l] >> shift) & 3) as i8)
                            - if (hmask[l] & m) != 0 { 0 } else { 4 };
                    }
                    m <<= 1;
                }
            }
            for k in 0..batch {
                let xq = &xins[k].quants[sb * QK_K..(sb + 1) * QK_K];
                let xs = &xins[k].scales[sb * 8..(sb + 1) * 8];
                let mut sb_acc = 0.0f32;
                for ib in 0..16 {
                    let off = ib * 16;
                    let mut idot = 0i32;
                    for i in 0..16 {
                        idot += (q_buf[off + i] as i32) * (xq[off + i] as i32);
                    }
                    sb_acc += (idot as f32) * ((sc[ib] as f32) * xs[ib / 2]);
                }
                sums[k] += d * sb_acc;
            }
        }
        for k in 0..batch {
            *out_ptr.add(k * mat.rows + r) = sums[k];
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn eval_q3k_row_range_batched_neon_dotprod(
    mat: &Q3KMatrix,
    xins: &[Q32InputVec],
    out_ptr: *mut f32,
    row_start: usize,
    row_end: usize,
) {
    use std::arch::aarch64::*;
    let batch = xins.len();
    let sbpr = mat.super_blocks_per_row;
    let lut = f16_lut();
    let mask03 = vdupq_n_u8(0x03);
    let c4 = vdupq_n_s8(4);
    let mut w_vecs = [vdupq_n_s8(0); 16];
    for r in row_start..row_end {
        let mut sums = [0.0f32; 16];
        let mut bp = mat.raw.as_ptr().add(r * sbpr * 110);
        for sb in 0..sbpr {
            let hm0 = vld1q_u8(bp);
            let hm1 = vld1q_u8(bp.add(16));
            let qs_base = bp.add(32);
            let sc_slice = std::slice::from_raw_parts(bp.add(96), 12);
            let sc = unpack_q3_k_scales(sc_slice);
            let d = *lut.get_unchecked(u16::from_le_bytes([*bp.add(108), *bp.add(109)]) as usize);
            let mut vi = 0usize;
            for half in 0..2 {
                let q0 = vld1q_u8(qs_base.add(half * 32));
                let q1 = vld1q_u8(qs_base.add(half * 32 + 16));
                let mut m_bit = 1u8 << (half * 4);
                let shifts_q0 = [
                    vandq_u8(q0, mask03),
                    vandq_u8(vshrq_n_u8::<2>(q0), mask03),
                    vandq_u8(vshrq_n_u8::<4>(q0), mask03),
                    vshrq_n_u8::<6>(q0),
                ];
                let shifts_q1 = [
                    vandq_u8(q1, mask03),
                    vandq_u8(vshrq_n_u8::<2>(q1), mask03),
                    vandq_u8(vshrq_n_u8::<4>(q1), mask03),
                    vshrq_n_u8::<6>(q1),
                ];
                for s in 0..4 {
                    let mv = vdupq_n_u8(m_bit);
                    let sub0 = vandq_s8(vreinterpretq_s8_u8(vmvnq_u8(vtstq_u8(hm0, mv))), c4);
                    let sub1 = vandq_s8(vreinterpretq_s8_u8(vmvnq_u8(vtstq_u8(hm1, mv))), c4);
                    w_vecs[vi] = vsubq_s8(vreinterpretq_s8_u8(shifts_q0[s]), sub0);
                    w_vecs[vi + 1] = vsubq_s8(vreinterpretq_s8_u8(shifts_q1[s]), sub1);
                    vi += 2;
                    m_bit <<= 1;
                }
            }
            let q_off = sb * QK_K;
            let s_off = sb * 8;
            for k in 0..batch {
                let xq = xins.get_unchecked(k).quants.as_ptr().add(q_off);
                let xs = xins.get_unchecked(k).scales.as_ptr().add(s_off);
                let mut sb_acc = 0.0f32;
                for ib in 0..16 {
                    let xv = vld1q_s8(xq.add(ib * 16));
                    let idot = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), w_vecs[ib], xv));
                    sb_acc += (idot as f32) * ((sc[ib] as f32) * *xs.add(ib / 2));
                }
                sums[k] += d * sb_acc;
            }
            bp = bp.add(110);
        }
        for k in 0..batch {
            *out_ptr.add(k * mat.rows + r) = sums[k];
        }
    }
}

/// Native K-quant `GGML_TYPE_Q4_K` weight matrix (`144 B / 256 weights = 4.50 bpw`),
/// matching `llama.cpp` `Q4_K_M` checkpoints bit-for-bit with zero memory expansion.
#[derive(Debug, Clone)]
pub struct Q4KMatrix {
    pub rows: usize,
    pub cols: usize,
    pub super_blocks_per_row: usize,
    /// Raw `llama.cpp` `block_q4_K` bytes (`rows * super_blocks_per_row * 144`).
    pub raw: Vec<u8>,
}

impl Q4KMatrix {
    pub fn from_q4_k_bytes(raw: &[u8], rows: usize, cols: usize) -> Self {
        assert_eq!(cols % QK_K, 0, "Q4_K requires cols multiple of 256");
        let sbpr = cols / QK_K;
        assert_eq!(raw.len(), rows * sbpr * 144);
        Self { rows, cols, super_blocks_per_row: sbpr, raw: raw.to_vec() }
    }

    pub fn packed_bytes(&self) -> usize {
        self.raw.len()
    }
}

/// Native K-quant `GGML_TYPE_Q5_K` weight matrix (`176 B / 256 weights = 5.50 bpw`),
/// used by `Q4_K_M` / `Q5_K_M` checkpoints (Gemma 2/3, Phi-3, Mistral, Llama-3).
#[derive(Debug, Clone)]
pub struct Q5KMatrix {
    pub rows: usize,
    pub cols: usize,
    pub super_blocks_per_row: usize,
    /// Raw `llama.cpp` `block_q5_K` bytes (`rows * super_blocks_per_row * 176`).
    pub raw: Vec<u8>,
}

impl Q5KMatrix {
    pub fn from_q5_k_bytes(raw: &[u8], rows: usize, cols: usize) -> Self {
        assert_eq!(cols % QK_K, 0, "Q5_K requires cols multiple of 256");
        let sbpr = cols / QK_K;
        assert_eq!(raw.len(), rows * sbpr * 176);
        Self { rows, cols, super_blocks_per_row: sbpr, raw: raw.to_vec() }
    }

    pub fn packed_bytes(&self) -> usize {
        self.raw.len()
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn eval_q5k_row_range_neon_dotprod(
    mat: &Q5KMatrix,
    xin: &Q32InputVec,
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    use std::arch::aarch64::*;
    let sbpr = mat.super_blocks_per_row;
    let mask0f = vdupq_n_u8(0x0F);
    let bit16 = vdupq_n_u8(0x10);
    let xq_base = xin.quants.as_ptr();
    let xs_base = xin.scales.as_ptr();
    let xsum_base = xin.sums.as_ptr();
    let lut = f16_lut();
    for r in row_start..row_end {
        let mut bp = mat.raw.as_ptr().add(r * sbpr * 176);
        let mut xp = xq_base;
        let mut xsp = xs_base;
        let mut xsump = xsum_base;
        let mut sum = 0.0f32;
        for _sb in 0..sbpr {
            let d = *lut.get_unchecked(u16::from_le_bytes([*bp, *bp.add(1)]) as usize);
            let dmin = *lut.get_unchecked(u16::from_le_bytes([*bp.add(2), *bp.add(3)]) as usize);
            let sc_slice = std::slice::from_raw_parts(bp.add(4), 12);
            let qh0 = vld1q_u8(bp.add(16));
            let qh1 = vld1q_u8(bp.add(32));
            let mut qp = bp.add(48);
            for chunk in 0..4 {
                let is = chunk * 2;
                let (sc1, m1) = get_scale_min_k4(is, sc_slice);
                let (sc2, m2) = get_scale_min_k4(is + 1, sc_slice);
                let u1 = vdupq_n_u8(1u8 << (chunk * 2));
                let u2 = vdupq_n_u8(1u8 << (chunk * 2 + 1));
                let raw0 = vld1q_u8(qp);
                let raw1 = vld1q_u8(qp.add(16));
                let hi1_0 = vandq_u8(vtstq_u8(qh0, u1), bit16);
                let hi1_1 = vandq_u8(vtstq_u8(qh1, u1), bit16);
                let hi2_0 = vandq_u8(vtstq_u8(qh0, u2), bit16);
                let hi2_1 = vandq_u8(vtstq_u8(qh1, u2), bit16);

                let w1_0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(raw0, mask0f), hi1_0));
                let w1_1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(raw1, mask0f), hi1_1));
                let w2_0 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(raw0), hi2_0));
                let w2_1 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(raw1), hi2_1));

                let mut acc1 = vdupq_n_s32(0);
                acc1 = vdotq_s32(acc1, w1_0, vld1q_s8(xp));
                acc1 = vdotq_s32(acc1, w1_1, vld1q_s8(xp.add(16)));

                let mut acc2 = vdupq_n_s32(0);
                acc2 = vdotq_s32(acc2, w2_0, vld1q_s8(xp.add(32)));
                acc2 = vdotq_s32(acc2, w2_1, vld1q_s8(xp.add(48)));

                sum += (vaddvq_s32(acc1) as f32) * (d * (sc1 as f32) * *xsp) - (dmin * (m1 as f32)) * *xsump;
                sum += (vaddvq_s32(acc2) as f32) * (d * (sc2 as f32) * *xsp.add(1)) - (dmin * (m2 as f32)) * *xsump.add(1);

                qp = qp.add(32);
                xp = xp.add(64);
                xsp = xsp.add(2);
                xsump = xsump.add(2);
            }
            bp = bp.add(176);
        }
        out[r - row_start] = sum;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn eval_q5k_row_range_batched_neon_dotprod(
    mat: &Q5KMatrix,
    xins: &[Q32InputVec],
    out_ptr: *mut f32,
    row_start: usize,
    row_end: usize,
) {
    use std::arch::aarch64::*;
    let batch = xins.len();
    debug_assert!(batch <= 16);
    let sbpr = mat.super_blocks_per_row;
    let mask0f = vdupq_n_u8(0x0F);
    let bit16 = vdupq_n_u8(0x10);
    let lut = f16_lut();
    for r in row_start..row_end {
        let mut sums = [0.0f32; 16];
        let mut bp = mat.raw.as_ptr().add(r * sbpr * 176);
        for sb in 0..sbpr {
            let d = *lut.get_unchecked(u16::from_le_bytes([*bp, *bp.add(1)]) as usize);
            let dmin = *lut.get_unchecked(u16::from_le_bytes([*bp.add(2), *bp.add(3)]) as usize);
            let sc_slice = std::slice::from_raw_parts(bp.add(4), 12);
            let qh0 = vld1q_u8(bp.add(16));
            let qh1 = vld1q_u8(bp.add(32));
            let mut qp = bp.add(48);
            for chunk in 0..4 {
                let is = chunk * 2;
                let (sc1, m1) = get_scale_min_k4(is, sc_slice);
                let (sc2, m2) = get_scale_min_k4(is + 1, sc_slice);
                let u1 = vdupq_n_u8(1u8 << (chunk * 2));
                let u2 = vdupq_n_u8(1u8 << (chunk * 2 + 1));
                let raw0 = vld1q_u8(qp);
                let raw1 = vld1q_u8(qp.add(16));
                let hi1_0 = vandq_u8(vtstq_u8(qh0, u1), bit16);
                let hi1_1 = vandq_u8(vtstq_u8(qh1, u1), bit16);
                let hi2_0 = vandq_u8(vtstq_u8(qh0, u2), bit16);
                let hi2_1 = vandq_u8(vtstq_u8(qh1, u2), bit16);

                let w1_0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(raw0, mask0f), hi1_0));
                let w1_1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(raw1, mask0f), hi1_1));
                let w2_0 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(raw0), hi2_0));
                let w2_1 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(raw1), hi2_1));

                let d1 = d * (sc1 as f32);
                let min1 = dmin * (m1 as f32);
                let d2 = d * (sc2 as f32);
                let min2 = dmin * (m2 as f32);
                let x_off = sb * QK_K + chunk * 64;
                let xb_idx = sb * 8 + is;
                for k in 0..batch {
                    let xin = xins.get_unchecked(k);
                    let xp = xin.quants.as_ptr().add(x_off);
                    let mut acc1 = vdupq_n_s32(0);
                    acc1 = vdotq_s32(acc1, w1_0, vld1q_s8(xp));
                    acc1 = vdotq_s32(acc1, w1_1, vld1q_s8(xp.add(16)));
                    let mut acc2 = vdupq_n_s32(0);
                    acc2 = vdotq_s32(acc2, w2_0, vld1q_s8(xp.add(32)));
                    acc2 = vdotq_s32(acc2, w2_1, vld1q_s8(xp.add(48)));
                    sums[k] += (vaddvq_s32(acc1) as f32) * (d1 * *xin.scales.get_unchecked(xb_idx))
                        - min1 * *xin.sums.get_unchecked(xb_idx);
                    sums[k] += (vaddvq_s32(acc2) as f32) * (d2 * *xin.scales.get_unchecked(xb_idx + 1))
                        - min2 * *xin.sums.get_unchecked(xb_idx + 1);
                }
                qp = qp.add(32);
            }
            bp = bp.add(176);
        }
        for k in 0..batch {
            *out_ptr.add(k * mat.rows + r) = sums[k];
        }
    }
}

unsafe fn eval_q5k_row_range_batched(
    mat: &Q5KMatrix,
    xins: &[Q32InputVec],
    out_ptr: *mut f32,
    row_start: usize,
    row_end: usize,
) {
    let batch = xins.len();
    debug_assert!(batch <= 16);
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        eval_q5k_row_range_batched_neon_dotprod(mat, xins, out_ptr, row_start, row_end);
        return;
    }
    let sbpr = mat.super_blocks_per_row;
    let lut = f16_lut();
    for r in row_start..row_end {
        let mut sums = [0.0f32; 16];
        let row_raw = &mat.raw[r * sbpr * 176..(r + 1) * sbpr * 176];
        for sb in 0..sbpr {
            let raw = &row_raw[sb * 176..(sb + 1) * 176];
            let d = lut[u16::from_le_bytes([raw[0], raw[1]]) as usize];
            let dmin = lut[u16::from_le_bytes([raw[2], raw[3]]) as usize];
            let scales = &raw[4..16];
            let qh = &raw[16..48];
            let qs = &raw[48..176];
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
                let x_off = sb * QK_K + chunk * 64;
                let xb_idx = sb * 8 + is;
                for k in 0..batch {
                    let xin = &xins[k];
                    let mut idot1 = 0i32;
                    let mut idot2 = 0i32;
                    for l in 0..32 {
                        let w1 = ((q[l] & 0x0F) as i32) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                        let w2 = ((q[l] >> 4) as i32) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                        idot1 += w1 * (xin.quants[x_off + l] as i32);
                        idot2 += w2 * (xin.quants[x_off + 32 + l] as i32);
                    }
                    sums[k] += (idot1 as f32) * (d1 * xin.scales[xb_idx]) - min1 * xin.sums[xb_idx];
                    sums[k] += (idot2 as f32) * (d2 * xin.scales[xb_idx + 1]) - min2 * xin.sums[xb_idx + 1];
                }
            }
        }
        for k in 0..batch {
            *out_ptr.add(k * mat.rows + r) = sums[k];
        }
    }
}

fn eval_q5k_row_range(
    mat: &Q5KMatrix,
    xin: &Q32InputVec,
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            unsafe { eval_q5k_row_range_neon_dotprod(mat, xin, out, row_start, row_end); }
            return;
        }
    }
    let sbpr = mat.super_blocks_per_row;
    let lut = f16_lut();
    for r in row_start..row_end {
        let row_raw = &mat.raw[r * sbpr * 176..(r + 1) * sbpr * 176];
        let mut sum = 0.0f32;
        for sb in 0..sbpr {
            let raw = &row_raw[sb * 176..(sb + 1) * 176];
            let d = lut[u16::from_le_bytes([raw[0], raw[1]]) as usize];
            let dmin = lut[u16::from_le_bytes([raw[2], raw[3]]) as usize];
            let scales = &raw[4..16];
            let qh = &raw[16..48];
            let qs = &raw[48..176];
            for chunk in 0..4 {
                let is = chunk * 2;
                let (sc1, m1) = get_scale_min_k4(is, scales);
                let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                let u1 = 1u8 << (chunk * 2);
                let u2 = 1u8 << (chunk * 2 + 1);
                let q = &qs[chunk * 32..(chunk + 1) * 32];
                let x_off = sb * QK_K + chunk * 64;
                let xb_idx = sb * 8 + is;
                let mut idot1 = 0i32;
                let mut idot2 = 0i32;
                for l in 0..32 {
                    let hi1 = if (qh[l] & u1) != 0 { 16 } else { 0 };
                    let hi2 = if (qh[l] & u2) != 0 { 16 } else { 0 };
                    idot1 += (((q[l] & 0x0F) + hi1) as i32) * (xin.quants[x_off + l] as i32);
                    idot2 += (((q[l] >> 4) + hi2) as i32) * (xin.quants[x_off + 32 + l] as i32);
                }
                sum += (idot1 as f32) * (d * (sc1 as f32) * xin.scales[xb_idx])
                    - (dmin * (m1 as f32)) * xin.sums[xb_idx];
                sum += (idot2 as f32) * (d * (sc2 as f32) * xin.scales[xb_idx + 1])
                    - (dmin * (m2 as f32)) * xin.sums[xb_idx + 1];
            }
        }
        out[r - row_start] = sum;
    }
}

/// Native K-quant `GGML_TYPE_Q6_K` weight matrix (`210 B / 256 weights = 6.5625 bpw`),
/// used for high-precision `attn_v` / `ffn_down` / `output` tensors in `Q4_K_M` GGUF files.
#[derive(Debug, Clone)]
pub struct Q6KMatrix {
    pub rows: usize,
    pub cols: usize,
    pub super_blocks_per_row: usize,
    /// Raw `llama.cpp` `block_q6_K` bytes (`rows * super_blocks_per_row * 210`).
    pub raw: Vec<u8>,
}

impl Q6KMatrix {
    pub fn from_q6_k_bytes(raw: &[u8], rows: usize, cols: usize) -> Self {
        assert_eq!(cols % QK_K, 0, "Q6_K requires cols multiple of 256");
        let sbpr = cols / QK_K;
        assert_eq!(raw.len(), rows * sbpr * 210);
        Self { rows, cols, super_blocks_per_row: sbpr, raw: raw.to_vec() }
    }

    pub fn packed_bytes(&self) -> usize {
        self.raw.len()
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn eval_q4k_row_range_neon_dotprod(
    mat: &Q4KMatrix,
    xin: &Q32InputVec,
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    use std::arch::aarch64::*;
    let sbpr = mat.super_blocks_per_row;
    let mask0f = vdupq_n_u8(0x0F);
    let xq_base = xin.quants.as_ptr();
    let xs_base = xin.scales.as_ptr();
    let xsum_base = xin.sums.as_ptr();
    let lut = f16_lut();
    let row_bytes = sbpr * 144;
    let zero = vdupq_n_s32(0);
    let mut r = row_start;
    while r + 2 <= row_end {
        let mut bp0 = mat.raw.as_ptr().add(r * row_bytes);
        let mut bp1 = bp0.add(row_bytes);
        let mut xp = xq_base;
        let mut xsp = xs_base;
        let mut xsump = xsum_base;
        let mut sum0 = 0.0f32;
        let mut sum1 = 0.0f32;
        for _sb in 0..sbpr {
            let d0 = *lut.get_unchecked(u16::from_le_bytes([*bp0, *bp0.add(1)]) as usize);
            let dmin0 = *lut.get_unchecked(u16::from_le_bytes([*bp0.add(2), *bp0.add(3)]) as usize);
            let sc_slice0 = std::slice::from_raw_parts(bp0.add(4), 12);
            let mut qp0 = bp0.add(16);

            let d1 = *lut.get_unchecked(u16::from_le_bytes([*bp1, *bp1.add(1)]) as usize);
            let dmin1 = *lut.get_unchecked(u16::from_le_bytes([*bp1.add(2), *bp1.add(3)]) as usize);
            let sc_slice1 = std::slice::from_raw_parts(bp1.add(4), 12);
            let mut qp1 = bp1.add(16);

            let mut d_acc0 = 0.0f32;
            let mut m_acc0 = 0.0f32;
            let mut d_acc1 = 0.0f32;
            let mut m_acc1 = 0.0f32;

            for chunk in 0..4 {
                let is = chunk * 2;
                let (s0_1, m0_1) = get_scale_min_k4(is, sc_slice0);
                let (s0_2, m0_2) = get_scale_min_k4(is + 1, sc_slice0);
                let (s1_1, m1_1) = get_scale_min_k4(is, sc_slice1);
                let (s1_2, m1_2) = get_scale_min_k4(is + 1, sc_slice1);

                let x0 = vld1q_s8(xp);
                let x1 = vld1q_s8(xp.add(16));
                let x2 = vld1q_s8(xp.add(32));
                let x3 = vld1q_s8(xp.add(48));

                let raw0_0 = vld1q_u8(qp0);
                let raw0_1 = vld1q_u8(qp0.add(16));
                let mut a0_1 = vdotq_s32(zero, vreinterpretq_s8_u8(vandq_u8(raw0_0, mask0f)), x0);
                a0_1 = vdotq_s32(a0_1, vreinterpretq_s8_u8(vandq_u8(raw0_1, mask0f)), x1);
                let mut a0_2 = vdotq_s32(zero, vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw0_0)), x2);
                a0_2 = vdotq_s32(a0_2, vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw0_1)), x3);

                let raw1_0 = vld1q_u8(qp1);
                let raw1_1 = vld1q_u8(qp1.add(16));
                let mut a1_1 = vdotq_s32(zero, vreinterpretq_s8_u8(vandq_u8(raw1_0, mask0f)), x0);
                a1_1 = vdotq_s32(a1_1, vreinterpretq_s8_u8(vandq_u8(raw1_1, mask0f)), x1);
                let mut a1_2 = vdotq_s32(zero, vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw1_0)), x2);
                a1_2 = vdotq_s32(a1_2, vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw1_1)), x3);

                let p = vpaddq_s32(vpaddq_s32(a0_1, a0_2), vpaddq_s32(a1_1, a1_2));
                let pf = vcvtq_f32_s32(p);
                let xs0 = *xsp;
                let xs1 = *xsp.add(1);
                let xm0 = *xsump;
                let xm1 = *xsump.add(1);

                d_acc0 += vgetq_lane_f32::<0>(pf) * ((s0_1 as f32) * xs0)
                    + vgetq_lane_f32::<1>(pf) * ((s0_2 as f32) * xs1);
                m_acc0 += (m0_1 as f32) * xm0 + (m0_2 as f32) * xm1;
                d_acc1 += vgetq_lane_f32::<2>(pf) * ((s1_1 as f32) * xs0)
                    + vgetq_lane_f32::<3>(pf) * ((s1_2 as f32) * xs1);
                m_acc1 += (m1_1 as f32) * xm0 + (m1_2 as f32) * xm1;

                qp0 = qp0.add(32);
                qp1 = qp1.add(32);
                xp = xp.add(64);
                xsp = xsp.add(2);
                xsump = xsump.add(2);
            }
            sum0 += d0 * d_acc0 - dmin0 * m_acc0;
            sum1 += d1 * d_acc1 - dmin1 * m_acc1;
            bp0 = bp0.add(144);
            bp1 = bp1.add(144);
        }
        let o = r - row_start;
        out[o] = sum0;
        out[o + 1] = sum1;
        r += 2;
    }
    while r < row_end {
        let mut bp = mat.raw.as_ptr().add(r * row_bytes);
        let mut xp = xq_base;
        let mut xsp = xs_base;
        let mut xsump = xsum_base;
        let mut sum = 0.0f32;
        for _sb in 0..sbpr {
            let d = *lut.get_unchecked(u16::from_le_bytes([*bp, *bp.add(1)]) as usize);
            let dmin = *lut.get_unchecked(u16::from_le_bytes([*bp.add(2), *bp.add(3)]) as usize);
            let sc_slice = std::slice::from_raw_parts(bp.add(4), 12);
            let mut qp = bp.add(16);
            for chunk in 0..4 {
                let is = chunk * 2;
                let (sc1, m1) = get_scale_min_k4(is, sc_slice);
                let (sc2, m2) = get_scale_min_k4(is + 1, sc_slice);
                let raw0 = vld1q_u8(qp);
                let raw1 = vld1q_u8(qp.add(16));
                let w1_0 = vreinterpretq_s8_u8(vandq_u8(raw0, mask0f));
                let w1_1 = vreinterpretq_s8_u8(vandq_u8(raw1, mask0f));
                let w2_0 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw0));
                let w2_1 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw1));

                let mut acc1 = vdupq_n_s32(0);
                acc1 = vdotq_s32(acc1, w1_0, vld1q_s8(xp));
                acc1 = vdotq_s32(acc1, w1_1, vld1q_s8(xp.add(16)));

                let mut acc2 = vdupq_n_s32(0);
                acc2 = vdotq_s32(acc2, w2_0, vld1q_s8(xp.add(32)));
                acc2 = vdotq_s32(acc2, w2_1, vld1q_s8(xp.add(48)));

                let d1 = d * (sc1 as f32);
                let min1 = dmin * (m1 as f32);
                let d2 = d * (sc2 as f32);
                let min2 = dmin * (m2 as f32);

                sum += (vaddvq_s32(acc1) as f32) * (d1 * *xsp) - min1 * *xsump;
                sum += (vaddvq_s32(acc2) as f32) * (d2 * *xsp.add(1)) - min2 * *xsump.add(1);

                qp = qp.add(32);
                xp = xp.add(64);
                xsp = xsp.add(2);
                xsump = xsump.add(2);
            }
            bp = bp.add(144);
        }
        out[r - row_start] = sum;
        r += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn eval_q4k_row_range_avx2(
    mat: &Q4KMatrix,
    xin: &Q32InputVec,
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    use std::arch::x86_64::*;
    let sbpr = mat.super_blocks_per_row;
    let mask0f = _mm_set1_epi8(0x0F);
    let xq_base = xin.quants.as_ptr();
    let xs_base = xin.scales.as_ptr();
    let xsum_base = xin.sums.as_ptr();
    let lut = f16_lut();
    for r in row_start..row_end {
        let mut bp = mat.raw.as_ptr().add(r * sbpr * 144);
        let mut xp = xq_base;
        let mut xsp = xs_base;
        let mut xsump = xsum_base;
        let mut sum = 0.0f32;
        for _sb in 0..sbpr {
            let d = *lut.get_unchecked(u16::from_le_bytes([*bp, *bp.add(1)]) as usize);
            let dmin = *lut.get_unchecked(u16::from_le_bytes([*bp.add(2), *bp.add(3)]) as usize);
            let sc_slice = std::slice::from_raw_parts(bp.add(4), 12);
            let mut qp = bp.add(16);
            for chunk in 0..4 {
                let is = chunk * 2;
                let (sc1, m1) = get_scale_min_k4(is, sc_slice);
                let (sc2, m2) = get_scale_min_k4(is + 1, sc_slice);
                let raw0 = _mm_loadu_si128(qp as *const __m128i);
                let raw1 = _mm_loadu_si128(qp.add(16) as *const __m128i);
                let w1_0 = _mm_and_si128(raw0, mask0f);
                let w1_1 = _mm_and_si128(raw1, mask0f);
                let w2_0 = _mm_and_si128(_mm_srli_epi16(raw0, 4), mask0f);
                let w2_1 = _mm_and_si128(_mm_srli_epi16(raw1, 4), mask0f);

                let acc1 = _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_cvtepi8_epi16(w1_0), _mm256_cvtepi8_epi16(_mm_loadu_si128(xp as *const __m128i))),
                    _mm256_madd_epi16(_mm256_cvtepi8_epi16(w1_1), _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(16) as *const __m128i))),
                );
                let acc2 = _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_cvtepi8_epi16(w2_0), _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(32) as *const __m128i))),
                    _mm256_madd_epi16(_mm256_cvtepi8_epi16(w2_1), _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(48) as *const __m128i))),
                );

                sum += (hsum256_epi32(acc1) as f32) * (d * (sc1 as f32) * *xsp) - (dmin * (m1 as f32)) * *xsump;
                sum += (hsum256_epi32(acc2) as f32) * (d * (sc2 as f32) * *xsp.add(1)) - (dmin * (m2 as f32)) * *xsump.add(1);

                qp = qp.add(32);
                xp = xp.add(64);
                xsp = xsp.add(2);
                xsump = xsump.add(2);
            }
            bp = bp.add(144);
        }
        out[r - row_start] = sum;
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
unsafe fn eval_q4k_row_range_wasm_simd128(
    mat: &Q4KMatrix,
    xin: &Q32InputVec,
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    use core::arch::wasm32::*;
    let sbpr = mat.super_blocks_per_row;
    let mask0f = u8x16_splat(0x0F);
    let xq_base = xin.quants.as_ptr();
    let xs_base = xin.scales.as_ptr();
    let xsum_base = xin.sums.as_ptr();
    let lut = f16_lut();
    for r in row_start..row_end {
        let mut bp = mat.raw.as_ptr().add(r * sbpr * 144);
        let mut xp = xq_base;
        let mut xsp = xs_base;
        let mut xsump = xsum_base;
        let mut sum = 0.0f32;
        for _sb in 0..sbpr {
            let d = *lut.get_unchecked(u16::from_le_bytes([*bp, *bp.add(1)]) as usize);
            let dmin = *lut.get_unchecked(u16::from_le_bytes([*bp.add(2), *bp.add(3)]) as usize);
            let sc_slice = std::slice::from_raw_parts(bp.add(4), 12);
            let mut qp = bp.add(16);
            for chunk in 0..4 {
                let is = chunk * 2;
                let (sc1, m1) = get_scale_min_k4(is, sc_slice);
                let (sc2, m2) = get_scale_min_k4(is + 1, sc_slice);
                let raw0 = v128_load(qp as *const v128);
                let raw1 = v128_load(qp.add(16) as *const v128);
                let w1_0 = v128_and(raw0, mask0f);
                let w1_1 = v128_and(raw1, mask0f);
                let w2_0 = u8x16_shr(raw0, 4);
                let w2_1 = u8x16_shr(raw1, 4);
                let acc1 = dot16_i8_wasm_acc(
                    dot16_i8_wasm_acc(i32x4_splat(0), w1_0, v128_load(xp as *const v128)),
                    w1_1,
                    v128_load(xp.add(16) as *const v128),
                );
                let acc2 = dot16_i8_wasm_acc(
                    dot16_i8_wasm_acc(i32x4_splat(0), w2_0, v128_load(xp.add(32) as *const v128)),
                    w2_1,
                    v128_load(xp.add(48) as *const v128),
                );
                sum += (hsum_i32x4_wasm(acc1) as f32) * (d * (sc1 as f32) * *xsp) - (dmin * (m1 as f32)) * *xsump;
                sum += (hsum_i32x4_wasm(acc2) as f32) * (d * (sc2 as f32) * *xsp.add(1)) - (dmin * (m2 as f32)) * *xsump.add(1);
                qp = qp.add(32);
                xp = xp.add(64);
                xsp = xsp.add(2);
                xsump = xsump.add(2);
            }
            bp = bp.add(144);
        }
        out[r - row_start] = sum;
    }
}

fn eval_q4k_row_range(
    mat: &Q4KMatrix,
    xin: &Q32InputVec,
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            unsafe { eval_q4k_row_range_neon_dotprod(mat, xin, out, row_start, row_end); }
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe { eval_q4k_row_range_avx2(mat, xin, out, row_start, row_end); }
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        unsafe { eval_q4k_row_range_wasm_simd128(mat, xin, out, row_start, row_end); }
        return;
    }
    #[allow(unreachable_code)]
    {
        let sbpr = mat.super_blocks_per_row;
        let lut = f16_lut();
        for r in row_start..row_end {
            let row_raw = &mat.raw[r * sbpr * 144..(r + 1) * sbpr * 144];
            let mut sum = 0.0f32;
            for sb in 0..sbpr {
                let raw = &row_raw[sb * 144..(sb + 1) * 144];
                let d = lut[u16::from_le_bytes([raw[0], raw[1]]) as usize];
                let dmin = lut[u16::from_le_bytes([raw[2], raw[3]]) as usize];
                let scales = &raw[4..16];
                let qs = &raw[16..144];
                for chunk in 0..4 {
                    let is = chunk * 2;
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let q = &qs[chunk * 32..(chunk + 1) * 32];
                    let x_off = sb * QK_K + chunk * 64;
                    let xb_idx = sb * 8 + is;
                    let mut idot1 = 0i32;
                    let mut idot2 = 0i32;
                    for l in 0..32 {
                        idot1 += ((q[l] & 0x0F) as i32) * (xin.quants[x_off + l] as i32);
                        idot2 += ((q[l] >> 4) as i32) * (xin.quants[x_off + 32 + l] as i32);
                    }
                    sum += (idot1 as f32) * (d * (sc1 as f32) * xin.scales[xb_idx])
                        - (dmin * (m1 as f32)) * xin.sums[xb_idx];
                    sum += (idot2 as f32) * (d * (sc2 as f32) * xin.scales[xb_idx + 1])
                        - (dmin * (m2 as f32)) * xin.sums[xb_idx + 1];
                }
            }
            out[r - row_start] = sum;
        }
    }
}

/// Batched `Q4_K` GEMM (`B <= 16`): unpacks each `block_q4_K` super-block ONCE across all `B` tokens!
unsafe fn eval_q4k_row_range_batched(
    mat: &Q4KMatrix,
    xins: &[Q32InputVec],
    out_ptr: *mut f32,
    row_start: usize,
    row_end: usize,
) {
    let batch = xins.len();
    debug_assert!(batch <= 16);
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        eval_q4k_row_range_batched_neon_dotprod(mat, xins, out_ptr, row_start, row_end);
        return;
    }
    let sbpr = mat.super_blocks_per_row;
    let lut = f16_lut();
    for r in row_start..row_end {
        let mut sums = [0.0f32; 16];
        let row_raw = &mat.raw[r * sbpr * 144..(r + 1) * sbpr * 144];
        for sb in 0..sbpr {
            let raw = &row_raw[sb * 144..(sb + 1) * 144];
            let d = lut[u16::from_le_bytes([raw[0], raw[1]]) as usize];
            let dmin = lut[u16::from_le_bytes([raw[2], raw[3]]) as usize];
            let scales = &raw[4..16];
            let qs = &raw[16..144];
            for chunk in 0..4 {
                let is = chunk * 2;
                let (sc1, m1) = get_scale_min_k4(is, scales);
                let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                let d1 = d * (sc1 as f32);
                let min1 = dmin * (m1 as f32);
                let d2 = d * (sc2 as f32);
                let min2 = dmin * (m2 as f32);
                let q = &qs[chunk * 32..(chunk + 1) * 32];
                let x_off = sb * QK_K + chunk * 64;
                let xb_idx = sb * 8 + is;
                for k in 0..batch {
                    let xq = &xins[k].quants;
                    let mut idot1 = 0i32;
                    let mut idot2 = 0i32;
                    for l in 0..32 {
                        idot1 += ((q[l] & 0x0F) as i32) * (xq[x_off + l] as i32);
                        idot2 += ((q[l] >> 4) as i32) * (xq[x_off + 32 + l] as i32);
                    }
                    sums[k] += (idot1 as f32) * (d1 * xins[k].scales[xb_idx]) - min1 * xins[k].sums[xb_idx];
                    sums[k] += (idot2 as f32) * (d2 * xins[k].scales[xb_idx + 1]) - min2 * xins[k].sums[xb_idx + 1];
                }
            }
        }
        for k in 0..batch {
            *out_ptr.add(k * mat.rows + r) = sums[k];
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn eval_q4k_row_range_batched_neon_dotprod(
    mat: &Q4KMatrix,
    xins: &[Q32InputVec],
    out_ptr: *mut f32,
    row_start: usize,
    row_end: usize,
) {
    use std::arch::aarch64::*;
    let batch = xins.len();
    let sbpr = mat.super_blocks_per_row;
    let mask0f = vdupq_n_u8(0x0F);
    let lut = f16_lut();
    for r in row_start..row_end {
        let mut sums = [0.0f32; 16];
        let mut bp = mat.raw.as_ptr().add(r * sbpr * 144);
        for sb in 0..sbpr {
            let d = *lut.get_unchecked(u16::from_le_bytes([*bp, *bp.add(1)]) as usize);
            let dmin = *lut.get_unchecked(u16::from_le_bytes([*bp.add(2), *bp.add(3)]) as usize);
            let sc_slice = std::slice::from_raw_parts(bp.add(4), 12);
            let mut qp = bp.add(16);
            for chunk in 0..4 {
                let is = chunk * 2;
                let (sc1, m1) = get_scale_min_k4(is, sc_slice);
                let (sc2, m2) = get_scale_min_k4(is + 1, sc_slice);
                let raw0 = vld1q_u8(qp);
                let raw1 = vld1q_u8(qp.add(16));
                let w1_0 = vreinterpretq_s8_u8(vandq_u8(raw0, mask0f));
                let w1_1 = vreinterpretq_s8_u8(vandq_u8(raw1, mask0f));
                let w2_0 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw0));
                let w2_1 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw1));
                let d1 = d * (sc1 as f32);
                let min1 = dmin * (m1 as f32);
                let d2 = d * (sc2 as f32);
                let min2 = dmin * (m2 as f32);
                let x_off = sb * QK_K + chunk * 64;
                let xb_idx = sb * 8 + is;
                for k in 0..batch {
                    let xin = xins.get_unchecked(k);
                    let xp = xin.quants.as_ptr().add(x_off);
                    let mut acc1 = vdupq_n_s32(0);
                    acc1 = vdotq_s32(acc1, w1_0, vld1q_s8(xp));
                    acc1 = vdotq_s32(acc1, w1_1, vld1q_s8(xp.add(16)));
                    let mut acc2 = vdupq_n_s32(0);
                    acc2 = vdotq_s32(acc2, w2_0, vld1q_s8(xp.add(32)));
                    acc2 = vdotq_s32(acc2, w2_1, vld1q_s8(xp.add(48)));
                    sums[k] += (vaddvq_s32(acc1) as f32) * (d1 * *xin.scales.get_unchecked(xb_idx))
                        - min1 * *xin.sums.get_unchecked(xb_idx);
                    sums[k] += (vaddvq_s32(acc2) as f32) * (d2 * *xin.scales.get_unchecked(xb_idx + 1))
                        - min2 * *xin.sums.get_unchecked(xb_idx + 1);
                }
                qp = qp.add(32);
            }
            bp = bp.add(144);
        }
        for k in 0..batch {
            *out_ptr.add(k * mat.rows + r) = sums[k];
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn eval_q6k_row_range_neon_dotprod(
    mat: &Q6KMatrix,
    xin: &Q32InputVec,
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    use std::arch::aarch64::*;
    let sbpr = mat.super_blocks_per_row;
    let mask0f = vdupq_n_u8(0x0F);
    let mask03 = vdupq_n_u8(0x03);
    let c32 = vdupq_n_s8(32);
    let xq_base = xin.quants.as_ptr();
    let xs_base = xin.scales.as_ptr();
    let lut = f16_lut();
    for r in row_start..row_end {
        let mut bp = mat.raw.as_ptr().add(r * sbpr * 210);
        let mut xp = xq_base;
        let mut xsp = xs_base;
        let mut sum = 0.0f32;
        for _sb in 0..sbpr {
            let ql_base = bp;
            let qh_base = bp.add(128);
            let sc_base = bp.add(192);
            let d = *lut.get_unchecked(u16::from_le_bytes([*bp.add(208), *bp.add(209)]) as usize);
            let mut sb_acc = 0.0f32;
            for half in 0..2 {
                let ql_h = ql_base.add(half * 64);
                let qh_h = qh_base.add(half * 32);
                let sc_h = sc_base.add(half * 8);
                let xs0 = *xsp;
                let xs1 = *xsp.add(1);
                let xs2 = *xsp.add(2);
                let xs3 = *xsp.add(3);
                for seg in 0..2 {
                    let off = seg * 16;
                    let ql0 = vld1q_u8(ql_h.add(off));
                    let ql1 = vld1q_u8(ql_h.add(32 + off));
                    let qh = vld1q_u8(qh_h.add(off));

                    let q1 = vsubq_s8(
                        vreinterpretq_s8_u8(vorrq_u8(
                            vandq_u8(ql0, mask0f),
                            vshlq_n_u8::<4>(vandq_u8(qh, mask03)),
                        )),
                        c32,
                    );
                    let q2 = vsubq_s8(
                        vreinterpretq_s8_u8(vorrq_u8(
                            vandq_u8(ql1, mask0f),
                            vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<2>(qh), mask03)),
                        )),
                        c32,
                    );
                    let q3 = vsubq_s8(
                        vreinterpretq_s8_u8(vorrq_u8(
                            vshrq_n_u8::<4>(ql0),
                            vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<4>(qh), mask03)),
                        )),
                        c32,
                    );
                    let q4 = vsubq_s8(
                        vreinterpretq_s8_u8(vorrq_u8(
                            vshrq_n_u8::<4>(ql1),
                            vshlq_n_u8::<4>(vshrq_n_u8::<6>(qh)),
                        )),
                        c32,
                    );

                    let z = vdupq_n_s32(0);
                    let a1 = vdotq_s32(z, q1, vld1q_s8(xp.add(off)));
                    let a2 = vdotq_s32(z, q2, vld1q_s8(xp.add(32 + off)));
                    let a3 = vdotq_s32(z, q3, vld1q_s8(xp.add(64 + off)));
                    let a4 = vdotq_s32(z, q4, vld1q_s8(xp.add(96 + off)));
                    let dv = vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(a1, a2), vpaddq_s32(a3, a4)));
                    let sc_arr = [
                        ((*sc_h.add(seg) as i8) as f32) * xs0,
                        ((*sc_h.add(seg + 2) as i8) as f32) * xs1,
                        ((*sc_h.add(seg + 4) as i8) as f32) * xs2,
                        ((*sc_h.add(seg + 6) as i8) as f32) * xs3,
                    ];
                    sb_acc += vaddvq_f32(vmulq_f32(dv, vld1q_f32(sc_arr.as_ptr())));
                }
                xp = xp.add(128);
                xsp = xsp.add(4);
            }
            sum += d * sb_acc;
            bp = bp.add(210);
        }
        out[r - row_start] = sum;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn eval_q6k_row_range_avx2(
    mat: &Q6KMatrix,
    xin: &Q32InputVec,
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    use std::arch::x86_64::*;
    let sbpr = mat.super_blocks_per_row;
    let mask0f = _mm_set1_epi8(0x0F);
    let mask03 = _mm_set1_epi8(0x03);
    let c32 = _mm_set1_epi8(32);
    let xq_base = xin.quants.as_ptr();
    let xs_base = xin.scales.as_ptr();
    let lut = f16_lut();
    for r in row_start..row_end {
        let mut bp = mat.raw.as_ptr().add(r * sbpr * 210);
        let mut xp = xq_base;
        let mut xsp = xs_base;
        let mut sum = 0.0f32;
        for _sb in 0..sbpr {
            let ql_base = bp;
            let qh_base = bp.add(128);
            let sc_base = bp.add(192);
            let d = *lut.get_unchecked(u16::from_le_bytes([*bp.add(208), *bp.add(209)]) as usize);
            let mut sb_acc = 0.0f32;
            for half in 0..2 {
                let ql_h = ql_base.add(half * 64);
                let qh_h = qh_base.add(half * 32);
                let sc_h = sc_base.add(half * 8);
                let xs0 = *xsp;
                let xs1 = *xsp.add(1);
                let xs2 = *xsp.add(2);
                let xs3 = *xsp.add(3);
                for seg in 0..2 {
                    let off = seg * 16;
                    let ql0 = _mm_loadu_si128(ql_h.add(off) as *const __m128i);
                    let ql1 = _mm_loadu_si128(ql_h.add(32 + off) as *const __m128i);
                    let qh = _mm_loadu_si128(qh_h.add(off) as *const __m128i);

                    let q1 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(ql0, mask0f), _mm_slli_epi16(_mm_and_si128(qh, mask03), 4)), c32);
                    let q2 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(ql1, mask0f), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh, 2), mask03), 4)), c32);
                    let q3 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql0, 4), mask0f), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh, 4), mask03), 4)), c32);
                    let q4 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql1, 4), mask0f), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh, 6), mask03), 4)), c32);

                    let d1 = hsum256_epi32(_mm256_madd_epi16(_mm256_cvtepi8_epi16(q1), _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(off) as *const __m128i))));
                    let d2 = hsum256_epi32(_mm256_madd_epi16(_mm256_cvtepi8_epi16(q2), _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(32 + off) as *const __m128i))));
                    let d3 = hsum256_epi32(_mm256_madd_epi16(_mm256_cvtepi8_epi16(q3), _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(64 + off) as *const __m128i))));
                    let d4 = hsum256_epi32(_mm256_madd_epi16(_mm256_cvtepi8_epi16(q4), _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(96 + off) as *const __m128i))));

                    sb_acc += (d1 as f32) * ((*sc_h.add(seg) as i8 as f32) * xs0)
                        + (d2 as f32) * ((*sc_h.add(seg + 2) as i8 as f32) * xs1)
                        + (d3 as f32) * ((*sc_h.add(seg + 4) as i8 as f32) * xs2)
                        + (d4 as f32) * ((*sc_h.add(seg + 6) as i8 as f32) * xs3);
                }
                xp = xp.add(128);
                xsp = xsp.add(4);
            }
            sum += d * sb_acc;
            bp = bp.add(210);
        }
        out[r - row_start] = sum;
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
unsafe fn eval_q6k_row_range_wasm_simd128(
    mat: &Q6KMatrix,
    xin: &Q32InputVec,
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    use core::arch::wasm32::*;
    let sbpr = mat.super_blocks_per_row;
    let mask0f = u8x16_splat(0x0F);
    let mask03 = u8x16_splat(0x03);
    let c32 = i8x16_splat(32);
    let xq_base = xin.quants.as_ptr();
    let xs_base = xin.scales.as_ptr();
    let lut = f16_lut();
    for r in row_start..row_end {
        let mut bp = mat.raw.as_ptr().add(r * sbpr * 210);
        let mut xp = xq_base;
        let mut xsp = xs_base;
        let mut sum = 0.0f32;
        for _sb in 0..sbpr {
            let ql_base = bp;
            let qh_base = bp.add(128);
            let sc_base = bp.add(192);
            let d = *lut.get_unchecked(u16::from_le_bytes([*bp.add(208), *bp.add(209)]) as usize);
            let mut sb_acc = 0.0f32;
            for half in 0..2 {
                let ql_h = ql_base.add(half * 64);
                let qh_h = qh_base.add(half * 32);
                let sc_h = sc_base.add(half * 8);
                let xs0 = *xsp;
                let xs1 = *xsp.add(1);
                let xs2 = *xsp.add(2);
                let xs3 = *xsp.add(3);
                for seg in 0..2 {
                    let off = seg * 16;
                    let ql0 = v128_load(ql_h.add(off) as *const v128);
                    let ql1 = v128_load(ql_h.add(32 + off) as *const v128);
                    let qh = v128_load(qh_h.add(off) as *const v128);

                    let q1 = i8x16_sub(v128_or(v128_and(ql0, mask0f), i8x16_shl(v128_and(qh, mask03), 4)), c32);
                    let q2 = i8x16_sub(v128_or(v128_and(ql1, mask0f), i8x16_shl(v128_and(u8x16_shr(qh, 2), mask03), 4)), c32);
                    let q3 = i8x16_sub(v128_or(u8x16_shr(ql0, 4), i8x16_shl(v128_and(u8x16_shr(qh, 4), mask03), 4)), c32);
                    let q4 = i8x16_sub(v128_or(u8x16_shr(ql1, 4), i8x16_shl(u8x16_shr(qh, 6), 4)), c32);

                    let z = i32x4_splat(0);
                    let d1 = hsum_i32x4_wasm(dot16_i8_wasm_acc(z, q1, v128_load(xp.add(off) as *const v128)));
                    let d2 = hsum_i32x4_wasm(dot16_i8_wasm_acc(z, q2, v128_load(xp.add(32 + off) as *const v128)));
                    let d3 = hsum_i32x4_wasm(dot16_i8_wasm_acc(z, q3, v128_load(xp.add(64 + off) as *const v128)));
                    let d4 = hsum_i32x4_wasm(dot16_i8_wasm_acc(z, q4, v128_load(xp.add(96 + off) as *const v128)));

                    sb_acc += (d1 as f32) * ((*sc_h.add(seg) as i8 as f32) * xs0)
                        + (d2 as f32) * ((*sc_h.add(seg + 2) as i8 as f32) * xs1)
                        + (d3 as f32) * ((*sc_h.add(seg + 4) as i8 as f32) * xs2)
                        + (d4 as f32) * ((*sc_h.add(seg + 6) as i8 as f32) * xs3);
                }
                xp = xp.add(128);
                xsp = xsp.add(4);
            }
            sum += d * sb_acc;
            bp = bp.add(210);
        }
        out[r - row_start] = sum;
    }
}

fn eval_q6k_row_range(
    mat: &Q6KMatrix,
    xin: &Q32InputVec,
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            unsafe { eval_q6k_row_range_neon_dotprod(mat, xin, out, row_start, row_end); }
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe { eval_q6k_row_range_avx2(mat, xin, out, row_start, row_end); }
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        unsafe { eval_q6k_row_range_wasm_simd128(mat, xin, out, row_start, row_end); }
        return;
    }
    #[allow(unreachable_code)]
    {
        let sbpr = mat.super_blocks_per_row;
        let lut = f16_lut();
        for r in row_start..row_end {
            let row_raw = &mat.raw[r * sbpr * 210..(r + 1) * sbpr * 210];
            let mut sum = 0.0f32;
            for sb in 0..sbpr {
                let raw = &row_raw[sb * 210..(sb + 1) * 210];
                let ql = &raw[0..128];
                let qh = &raw[128..192];
                let scales = &raw[192..208];
                let d = lut[u16::from_le_bytes([raw[208], raw[209]]) as usize];
                let mut sb_acc = 0.0f32;
                for half in 0..2 {
                    let n = sb * QK_K + half * 128;
                    let ql_h = &ql[half * 64..(half + 1) * 64];
                    let qh_h = &qh[half * 32..(half + 1) * 32];
                    let sc_h = &scales[half * 8..(half + 1) * 8];
                    let xb = sb * 8 + half * 4;
                    for seg in 0..2 {
                        let mut d1 = 0i32;
                        let mut d2 = 0i32;
                        let mut d3 = 0i32;
                        let mut d4 = 0i32;
                        for i in 0..16 {
                            let l = seg * 16 + i;
                            let q1 = (((ql_h[l] & 0x0F) | (((qh_h[l]) & 3) << 4)) as i8) - 32;
                            let q2 = (((ql_h[l + 32] & 0x0F) | (((qh_h[l] >> 2) & 3) << 4)) as i8) - 32;
                            let q3 = (((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 3) << 4)) as i8) - 32;
                            let q4 = (((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 3) << 4)) as i8) - 32;
                            d1 += (q1 as i32) * (xin.quants[n + l] as i32);
                            d2 += (q2 as i32) * (xin.quants[n + l + 32] as i32);
                            d3 += (q3 as i32) * (xin.quants[n + l + 64] as i32);
                            d4 += (q4 as i32) * (xin.quants[n + l + 96] as i32);
                        }
                        sb_acc += (d1 as f32) * ((sc_h[seg] as i8 as f32) * xin.scales[xb])
                            + (d2 as f32) * ((sc_h[seg + 2] as i8 as f32) * xin.scales[xb + 1])
                            + (d3 as f32) * ((sc_h[seg + 4] as i8 as f32) * xin.scales[xb + 2])
                            + (d4 as f32) * ((sc_h[seg + 6] as i8 as f32) * xin.scales[xb + 3]);
                    }
                }
                sum += d * sb_acc;
            }
            out[r - row_start] = sum;
        }
    }
}

/// Batched `Q6_K` GEMM (`B <= 16`): unpacks each `block_q6_K` super-block ONCE across all `B` tokens!
unsafe fn eval_q6k_row_range_batched(
    mat: &Q6KMatrix,
    xins: &[Q32InputVec],
    out_ptr: *mut f32,
    row_start: usize,
    row_end: usize,
) {
    let batch = xins.len();
    debug_assert!(batch <= 16);
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        eval_q6k_row_range_batched_neon_dotprod(mat, xins, out_ptr, row_start, row_end);
        return;
    }
    let sbpr = mat.super_blocks_per_row;
    let lut = f16_lut();
    let mut q_buf = [0i8; 256];
    for r in row_start..row_end {
        let mut sums = [0.0f32; 16];
        let row_raw = &mat.raw[r * sbpr * 210..(r + 1) * sbpr * 210];
        for sb in 0..sbpr {
            let raw = &row_raw[sb * 210..(sb + 1) * 210];
            let ql = &raw[0..128];
            let qh = &raw[128..192];
            let scales = &raw[192..208];
            let d = lut[u16::from_le_bytes([raw[208], raw[209]]) as usize];
            for half in 0..2 {
                let n = half * 128;
                let ql_h = &ql[half * 64..(half + 1) * 64];
                let qh_h = &qh[half * 32..(half + 1) * 32];
                for l in 0..32 {
                    q_buf[n + l] = (((ql_h[l] & 0x0F) | (((qh_h[l]) & 3) << 4)) as i8) - 32;
                    q_buf[n + l + 32] = (((ql_h[l + 32] & 0x0F) | (((qh_h[l] >> 2) & 3) << 4)) as i8) - 32;
                    q_buf[n + l + 64] = (((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 3) << 4)) as i8) - 32;
                    q_buf[n + l + 96] = (((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 3) << 4)) as i8) - 32;
                }
            }
            for k in 0..batch {
                let xq = &xins[k].quants[sb * QK_K..(sb + 1) * QK_K];
                let xs = &xins[k].scales[sb * 8..(sb + 1) * 8];
                let mut sb_acc = 0.0f32;
                for ib in 0..16 {
                    let mut idot = 0i32;
                    let off = ib * 16;
                    for i in 0..16 {
                        idot += (q_buf[off + i] as i32) * (xq[off + i] as i32);
                    }
                    sb_acc += (idot as f32) * ((scales[ib] as i8 as f32) * xs[ib / 2]);
                }
                sums[k] += d * sb_acc;
            }
        }
        for k in 0..batch {
            *out_ptr.add(k * mat.rows + r) = sums[k];
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn eval_q6k_row_range_batched_neon_dotprod(
    mat: &Q6KMatrix,
    xins: &[Q32InputVec],
    out_ptr: *mut f32,
    row_start: usize,
    row_end: usize,
) {
    use std::arch::aarch64::*;
    let batch = xins.len();
    let sbpr = mat.super_blocks_per_row;
    let mask0f = vdupq_n_u8(0x0F);
    let mask03 = vdupq_n_u8(0x03);
    let c32 = vdupq_n_s8(32);
    let lut = f16_lut();
    for r in row_start..row_end {
        let mut sums = [0.0f32; 16];
        let mut bp = mat.raw.as_ptr().add(r * sbpr * 210);
        for sb in 0..sbpr {
            let ql_base = bp;
            let qh_base = bp.add(128);
            let sc_base = bp.add(192);
            let d = *lut.get_unchecked(u16::from_le_bytes([*bp.add(208), *bp.add(209)]) as usize);
            let mut sb_accs = [0.0f32; 16];
            for half in 0..2 {
                let ql_h = ql_base.add(half * 64);
                let qh_h = qh_base.add(half * 32);
                let sc_h = sc_base.add(half * 8);
                let x_base_off = sb * QK_K + half * 128;
                let xs_off = sb * 8 + half * 4;
                for seg in 0..2 {
                    let off = seg * 16;
                    let ql0 = vld1q_u8(ql_h.add(off));
                    let ql1 = vld1q_u8(ql_h.add(32 + off));
                    let qh = vld1q_u8(qh_h.add(off));
                    let q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, mask0f), vshlq_n_u8::<4>(vandq_u8(qh, mask03)))), c32);
                    let q2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, mask0f), vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<2>(qh), mask03)))), c32);
                    let q3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(ql0), vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<4>(qh), mask03)))), c32);
                    let q4 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(ql1), vshlq_n_u8::<4>(vshrq_n_u8::<6>(qh)))), c32);
                    let s1 = (*sc_h.add(seg) as i8) as f32;
                    let s2 = (*sc_h.add(seg + 2) as i8) as f32;
                    let s3 = (*sc_h.add(seg + 4) as i8) as f32;
                    let s4 = (*sc_h.add(seg + 6) as i8) as f32;
                    let z = vdupq_n_s32(0);
                    for k in 0..batch {
                        let xin = xins.get_unchecked(k);
                        let xp = xin.quants.as_ptr().add(x_base_off);
                        let xsp = xin.scales.as_ptr().add(xs_off);
                        let d1 = vaddvq_s32(vdotq_s32(z, q1, vld1q_s8(xp.add(off))));
                        let d2 = vaddvq_s32(vdotq_s32(z, q2, vld1q_s8(xp.add(32 + off))));
                        let d3 = vaddvq_s32(vdotq_s32(z, q3, vld1q_s8(xp.add(64 + off))));
                        let d4 = vaddvq_s32(vdotq_s32(z, q4, vld1q_s8(xp.add(96 + off))));
                        sb_accs[k] += (d1 as f32) * (s1 * *xsp)
                            + (d2 as f32) * (s2 * *xsp.add(1))
                            + (d3 as f32) * (s3 * *xsp.add(2))
                            + (d4 as f32) * (s4 * *xsp.add(3));
                    }
                }
            }
            for k in 0..batch {
                sums[k] += d * sb_accs[k];
            }
            bp = bp.add(210);
        }
        for k in 0..batch {
            *out_ptr.add(k * mat.rows + r) = sums[k];
        }
    }
}

/// Unified linear projection weight supporting 1.58-bit ternary (`T-MAC`), 4-bit (`Q4_0`, `Q4_K`),
/// 5-bit (`Q5_0`), 6-bit (`Q6_K`), and 8-bit (`Q8_0`).
#[derive(Debug, Clone)]
pub enum LinearLayer {
    Tmac(TmacMatrix),
    Q4(Q4Matrix),
    Q5(Q5Matrix),
    Q2K(Q2KMatrix),
    Q3K(Q3KMatrix),
    Q4K(Q4KMatrix),
    Q5K(Q5KMatrix),
    Q6K(Q6KMatrix),
    Q8(Q8Matrix),
    /// Lossless `f32` per-tensor post-scale wrapper (e.g. `1bitLLM/bitnet_b1_58-large` `.scale` tensors).
    Scaled(Box<LinearLayer>, f32),
}

impl LinearLayer {
    /// Load rows `[row_start..row_end]` of a fused 2D GGUF weight tensor (e.g. Phi-3/4 `attn_qkv.weight`
    /// or fused `ffn_up.weight`) with zero re-quantization for all block-quantized formats!
    pub fn from_gguf_tensor_row_slice(
        gguf: &GgufFile,
        name: &str,
        row_start: usize,
        row_end: usize,
        prefer_ternary: bool,
    ) -> io::Result<Self> {
        let info = gguf.tensor_info(name).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("missing tensor {name}"))
        })?;
        if info.dims.len() != 2 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("expected 2D tensor {name}, got {:?}", info.dims),
            ));
        }
        let cols = info.dims[0] as usize;
        let total_rows = info.dims[1] as usize;
        if row_end > total_rows || row_start >= row_end {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("row slice {row_start}..{row_end} out of bounds for {name} ({total_rows} rows)"),
            ));
        }
        let rows = row_end - row_start;
        let raw = gguf.tensor_bytes(info)?;
        let row_bytes = |blck: usize, bsz: usize| (cols / blck) * bsz;
        match info.dtype {
            GgmlType::Q4_0 => {
                let rb = row_bytes(32, 18);
                Ok(Self::Q4(Q4Matrix::from_q4_0_bytes(&raw[row_start * rb..row_end * rb], rows, cols)))
            }
            GgmlType::Q5_0 => {
                let rb = row_bytes(32, 22);
                Ok(Self::Q5(Q5Matrix::from_q5_0_bytes(&raw[row_start * rb..row_end * rb], rows, cols)))
            }
            GgmlType::Q2_K => {
                let rb = row_bytes(256, 84);
                Ok(Self::Q2K(Q2KMatrix::from_q2_k_bytes(&raw[row_start * rb..row_end * rb], rows, cols)))
            }
            GgmlType::Q3_K => {
                let rb = row_bytes(256, 110);
                Ok(Self::Q3K(Q3KMatrix::from_q3_k_bytes(&raw[row_start * rb..row_end * rb], rows, cols)))
            }
            GgmlType::Q4_K => {
                let rb = row_bytes(256, 144);
                Ok(Self::Q4K(Q4KMatrix::from_q4_k_bytes(&raw[row_start * rb..row_end * rb], rows, cols)))
            }
            GgmlType::Q5_K => {
                let rb = row_bytes(256, 176);
                Ok(Self::Q5K(Q5KMatrix::from_q5_k_bytes(&raw[row_start * rb..row_end * rb], rows, cols)))
            }
            GgmlType::Q6_K => {
                let rb = row_bytes(256, 210);
                Ok(Self::Q6K(Q6KMatrix::from_q6_k_bytes(&raw[row_start * rb..row_end * rb], rows, cols)))
            }
            GgmlType::Q8_0 => {
                let rb = row_bytes(32, 34);
                Ok(Self::Q8(Q8Matrix::from_q8_0_bytes(&raw[row_start * rb..row_end * rb], rows, cols)))
            }
            _ => {
                let all = gguf.read_tensor_f32(name)?;
                let slice = &all[row_start * cols..row_end * cols];
                if prefer_ternary {
                    let (tm, _) = crate::quantize::quantize_absmean(slice, rows, cols);
                    Ok(Self::Tmac(TmacMatrix::from_ternary(&tm)))
                } else {
                    Ok(Self::Q8(Q8Matrix::from_f32(slice, rows, cols)))
                }
            }
        }
    }

    /// Load all `n_experts` slices from a 3D GGUF MoE tensor (`[cols, rows, n_experts]`)
    /// with zero re-quantization for all native block-quantized formats!
    pub fn from_gguf_tensor_3d_experts(
        gguf: &GgufFile,
        name: &str,
        prefer_ternary: bool,
    ) -> io::Result<Vec<Self>> {
        let info = gguf.tensor_info(name).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("missing 3D MoE tensor {name}"))
        })?;
        if info.dims.len() != 3 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("expected 3D MoE tensor {name}, got {:?}", info.dims),
            ));
        }
        let cols = info.dims[0] as usize;
        let rows = info.dims[1] as usize;
        let n_experts = info.dims[2] as usize;
        let raw = gguf.tensor_bytes(info)?;
        let exp_bytes = |blck: usize, bsz: usize| rows * (cols / blck) * bsz;
        let mut out = Vec::with_capacity(n_experts);
        match info.dtype {
            GgmlType::Q4_0 => {
                let eb = exp_bytes(32, 18);
                for e in 0..n_experts {
                    out.push(Self::Q4(Q4Matrix::from_q4_0_bytes(&raw[e * eb..(e + 1) * eb], rows, cols)));
                }
            }
            GgmlType::Q5_0 => {
                let eb = exp_bytes(32, 22);
                for e in 0..n_experts {
                    out.push(Self::Q5(Q5Matrix::from_q5_0_bytes(&raw[e * eb..(e + 1) * eb], rows, cols)));
                }
            }
            GgmlType::Q2_K => {
                let eb = exp_bytes(256, 84);
                for e in 0..n_experts {
                    out.push(Self::Q2K(Q2KMatrix::from_q2_k_bytes(&raw[e * eb..(e + 1) * eb], rows, cols)));
                }
            }
            GgmlType::Q3_K => {
                let eb = exp_bytes(256, 110);
                for e in 0..n_experts {
                    out.push(Self::Q3K(Q3KMatrix::from_q3_k_bytes(&raw[e * eb..(e + 1) * eb], rows, cols)));
                }
            }
            GgmlType::Q4_K => {
                let eb = exp_bytes(256, 144);
                for e in 0..n_experts {
                    out.push(Self::Q4K(Q4KMatrix::from_q4_k_bytes(&raw[e * eb..(e + 1) * eb], rows, cols)));
                }
            }
            GgmlType::Q5_K => {
                let eb = exp_bytes(256, 176);
                for e in 0..n_experts {
                    out.push(Self::Q5K(Q5KMatrix::from_q5_k_bytes(&raw[e * eb..(e + 1) * eb], rows, cols)));
                }
            }
            GgmlType::Q6_K => {
                let eb = exp_bytes(256, 210);
                for e in 0..n_experts {
                    out.push(Self::Q6K(Q6KMatrix::from_q6_k_bytes(&raw[e * eb..(e + 1) * eb], rows, cols)));
                }
            }
            GgmlType::Q8_0 => {
                let eb = exp_bytes(32, 34);
                for e in 0..n_experts {
                    out.push(Self::Q8(Q8Matrix::from_q8_0_bytes(&raw[e * eb..(e + 1) * eb], rows, cols)));
                }
            }
            _ => {
                let all = gguf.read_tensor_f32(name)?;
                let stride = rows * cols;
                for e in 0..n_experts {
                    let slice = &all[e * stride..(e + 1) * stride];
                    if prefer_ternary {
                        let (tm, _) = crate::quantize::quantize_absmean(slice, rows, cols);
                        out.push(Self::Tmac(TmacMatrix::from_ternary(&tm)));
                    } else {
                        out.push(Self::Q8(Q8Matrix::from_f32(slice, rows, cols)));
                    }
                }
            }
        }
        Ok(out)
    }

    /// Load any 2D GGUF weight tensor into its optimal native kernel (`Tmac` for `I2_S`/`TQ1_0`/`TQ2_0`,
    /// `Q4` for `Q4_0`, `Q3K`/`Q4K`/`Q5K`/`Q6K`, `Q8` for `Q8_0` or non-BitNet `F16`/`BF16`/`F32`).
    pub fn from_gguf_tensor(gguf: &GgufFile, name: &str, prefer_ternary: bool) -> io::Result<Self> {
        let info = gguf.tensor_info(name).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("missing tensor {name}"))
        })?;
        if info.dims.len() != 2 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("expected 2D tensor {name}, got {:?}", info.dims),
            ));
        }
        let cols = info.dims[0] as usize;
        let rows = info.dims[1] as usize;
        let mat = match info.dtype {
            GgmlType::TQ1_0 | GgmlType::TQ2_0 | GgmlType::I2_S => {
                Self::Tmac(TmacMatrix::from_gguf_tensor(gguf, name)?)
            }
            GgmlType::Q4_0 => {
                let raw = gguf.tensor_bytes(info)?;
                Self::Q4(Q4Matrix::from_q4_0_bytes(raw, rows, cols))
            }
            GgmlType::Q5_0 => {
                let raw = gguf.tensor_bytes(info)?;
                Self::Q5(Q5Matrix::from_q5_0_bytes(raw, rows, cols))
            }
            GgmlType::Q2_K => {
                let raw = gguf.tensor_bytes(info)?;
                Self::Q2K(Q2KMatrix::from_q2_k_bytes(raw, rows, cols))
            }
            GgmlType::Q3_K => {
                let raw = gguf.tensor_bytes(info)?;
                Self::Q3K(Q3KMatrix::from_q3_k_bytes(raw, rows, cols))
            }
            GgmlType::Q4_K => {
                let raw = gguf.tensor_bytes(info)?;
                Self::Q4K(Q4KMatrix::from_q4_k_bytes(raw, rows, cols))
            }
            GgmlType::Q5_K => {
                let raw = gguf.tensor_bytes(info)?;
                Self::Q5K(Q5KMatrix::from_q5_k_bytes(raw, rows, cols))
            }
            GgmlType::Q6_K => {
                let raw = gguf.tensor_bytes(info)?;
                Self::Q6K(Q6KMatrix::from_q6_k_bytes(raw, rows, cols))
            }
            GgmlType::Q8_0 => {
                let raw = gguf.tensor_bytes(info)?;
                Self::Q8(Q8Matrix::from_q8_0_bytes(raw, rows, cols))
            }
            _ => {
                if prefer_ternary {
                    Self::Tmac(TmacMatrix::from_gguf_tensor(gguf, name)?)
                } else {
                    let w = gguf.read_tensor_f32(name)?;
                    Self::Q8(Q8Matrix::from_f32(&w, rows, cols))
                }
            }
        };
        if let Some(prefix) = name.strip_suffix(".weight") {
            let scale_name = format!("{prefix}.scale");
            if let Ok(sc) = gguf.read_tensor_f32(&scale_name) {
                if let Some(&s) = sc.first() {
                    if s.is_finite() && (s - 1.0).abs() > 1e-7 {
                        return Ok(Self::Scaled(Box::new(mat), s));
                    }
                }
            }
        }
        Ok(mat)
    }

    pub fn packed_bytes(&self) -> usize {
        match self {
            Self::Tmac(m) => m.packed_bytes(),
            Self::Q4(m) => m.packed_bytes(),
            Self::Q5(m) => m.packed_bytes(),
            Self::Q2K(m) => m.packed_bytes(),
            Self::Q3K(m) => m.packed_bytes(),
            Self::Q4K(m) => m.packed_bytes(),
            Self::Q5K(m) => m.packed_bytes(),
            Self::Q6K(m) => m.packed_bytes(),
            Self::Q8(m) => m.packed_bytes(),
            Self::Scaled(m, _) => m.packed_bytes(),
        }
    }

    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::Tmac(_) => "T-MAC 1.58b",
            Self::Q4(_) => "Q4_0 SDOT",
            Self::Q5(_) => "Q5_0 SDOT",
            Self::Q2K(_) => "Q2_K SDOT",
            Self::Q3K(_) => "Q3_K SDOT",
            Self::Q4K(_) => "Q4_K SDOT",
            Self::Q5K(_) => "Q5_K SDOT",
            Self::Q6K(_) => "Q6_K SDOT",
            Self::Q8(_) => "Q8_0 SDOT",
            Self::Scaled(m, _) => m.kind_name(),
        }
    }

    pub fn rows(&self) -> usize {
        match self {
            Self::Tmac(m) => m.rows,
            Self::Q4(m) => m.rows,
            Self::Q5(m) => m.rows,
            Self::Q2K(m) => m.rows,
            Self::Q3K(m) => m.rows,
            Self::Q4K(m) => m.rows,
            Self::Q5K(m) => m.rows,
            Self::Q6K(m) => m.rows,
            Self::Q8(m) => m.rows,
            Self::Scaled(m, _) => m.rows(),
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            Self::Tmac(m) => m.cols,
            Self::Q4(m) => m.cols,
            Self::Q5(m) => m.cols,
            Self::Q2K(m) => m.cols,
            Self::Q3K(m) => m.cols,
            Self::Q4K(m) => m.cols,
            Self::Q5K(m) => m.cols,
            Self::Q6K(m) => m.cols,
            Self::Q8(m) => m.cols,
            Self::Scaled(m, _) => m.cols(),
        }
    }

    /// Export rows `[row_start..row_end]` of ANY linear layer format into uniform GPU `Q8_32`
    /// (`dst_qs`: 4 signed `i8` packed little-endian per `u32`; `dst_scales`: 1 `f32` per 32 cols).
    /// Returns `(exported_rows, cols_padded_to_32)`.
    pub fn export_q8_32_range(
        &self,
        row_start: usize,
        row_end: usize,
        dst_qs: &mut Vec<u32>,
        dst_scales: &mut Vec<f32>,
    ) -> (usize, usize) {
        let rows = self.rows();
        let cols = self.cols();
        let r0 = row_start.min(rows);
        let r1 = row_end.min(rows).max(r0);
        let n_rows = r1 - r0;
        let bpr = cols.div_ceil(Q32_BLOCK);
        let cols_pad = bpr * Q32_BLOCK;
        dst_qs.clear();
        dst_scales.clear();
        dst_qs.reserve(n_rows * bpr * 8);
        dst_scales.reserve(n_rows * bpr);

        match self {
            Self::Scaled(inner, s) => {
                let res = inner.export_q8_32_range(row_start, row_end, dst_qs, dst_scales);
                for sc in dst_scales.iter_mut() {
                    *sc *= *s;
                }
                return res;
            }
            Self::Tmac(m) => {
                let mut q = [0i8; 32];
                let sbpr = cols / QK_K;
                for r in r0..r1 {
                    let tile = r / TILE_ROWS;
                    let r_local = r % TILE_ROWS;
                    let tile_off = tile * m.quads * TILE_ROWS;
                    for b in 0..bpr {
                        let c_base = b * 32;
                        for k in 0..8 {
                            let quad_idx = (c_base + k * 4) / 4;
                            let byte = if quad_idx < m.quads {
                                m.data[tile_off + quad_idx * TILE_ROWS + r_local]
                            } else {
                                pack_quad_tl1(0, 0, 0, 0)
                            };
                            let lo = byte & 0x0F;
                            let hi = byte >> 4;
                            let c0 = c_base + k * 4;
                            q[k * 4] = if c0 < cols { (lo % 3) as i8 - 1 } else { 0 };
                            q[k * 4 + 1] = if c0 + 1 < cols { (lo / 3) as i8 - 1 } else { 0 };
                            q[k * 4 + 2] = if c0 + 2 < cols { (hi % 3) as i8 - 1 } else { 0 };
                            q[k * 4 + 3] = if c0 + 3 < cols { (hi / 3) as i8 - 1 } else { 0 };
                        }
                        let sc = match m.uniform_scale {
                            Some(g) => g,
                            None => m.block_scales[r * sbpr + (b / 8)],
                        };
                        dst_scales.push(sc);
                        pack_i8_block32(&q, dst_qs);
                    }
                }
            }
            Self::Q4(m) => {
                let mut q = [0i8; 32];
                for r in r0..r1 {
                    let q_row = &m.qs[r * bpr * 16..(r + 1) * bpr * 16];
                    let s_row = &m.scales[r * bpr..(r + 1) * bpr];
                    for b in 0..bpr {
                        let qb = &q_row[b * 16..(b + 1) * 16];
                        for j in 0..16 {
                            q[j] = ((qb[j] & 0x0F) as i8) - 8;
                            q[j + 16] = ((qb[j] >> 4) as i8) - 8;
                        }
                        dst_scales.push(s_row[b]);
                        pack_i8_block32(&q, dst_qs);
                    }
                }
            }
            Self::Q5(m) => {
                let lut = f16_lut();
                let mut q = [0i8; 32];
                for r in r0..r1 {
                    let row_raw = &m.raw[r * bpr * 22..(r + 1) * bpr * 22];
                    for b in 0..bpr {
                        let raw = &row_raw[b * 22..(b + 1) * 22];
                        let d = lut[u16::from_le_bytes([raw[0], raw[1]]) as usize];
                        let qh = u32::from_le_bytes([raw[2], raw[3], raw[4], raw[5]]);
                        let qs = &raw[6..22];
                        for j in 0..16 {
                            let xh0 = (((qh >> j) & 1) << 4) as u8;
                            let xh1 = (((qh >> (j + 16)) & 1) << 4) as u8;
                            q[j] = (((qs[j] & 0x0F) | xh0) as i8) - 16;
                            q[j + 16] = (((qs[j] >> 4) | xh1) as i8) - 16;
                        }
                        dst_scales.push(d);
                        pack_i8_block32(&q, dst_qs);
                    }
                }
            }
            Self::Q8(m) => {
                let mut q = [0i8; 32];
                for r in r0..r1 {
                    let q_row = &m.qs[r * cols..(r + 1) * cols];
                    let s_row = &m.scales[r * bpr..(r + 1) * bpr];
                    for b in 0..bpr {
                        q.copy_from_slice(&q_row[b * 32..(b + 1) * 32]);
                        dst_scales.push(s_row[b]);
                        pack_i8_block32(&q, dst_qs);
                    }
                }
            }
            Self::Q2K(m) => {
                let lut = f16_lut();
                let sbpr = m.super_blocks_per_row;
                let mut fbuf = [0.0f32; 32];
                for r in r0..r1 {
                    let row_raw = &m.raw[r * sbpr * 84..(r + 1) * sbpr * 84];
                    for sb in 0..sbpr {
                        let raw = &row_raw[sb * 84..(sb + 1) * 84];
                        let scales = &raw[0..16];
                        let qs = &raw[16..80];
                        let d = lut[u16::from_le_bytes([raw[80], raw[81]]) as usize];
                        let dmin = lut[u16::from_le_bytes([raw[82], raw[83]]) as usize];
                        let mut is = 0usize;
                        for half in 0..2 {
                            let q = &qs[half * 32..(half + 1) * 32];
                            for j in 0..4 {
                                let shift = j * 2;
                                let sc0 = scales[is];
                                is += 1;
                                let dl0 = d * ((sc0 & 0x0F) as f32);
                                let ml0 = dmin * ((sc0 >> 4) as f32);
                                for l in 0..16 {
                                    fbuf[l] = dl0 * (((q[l] >> shift) & 3) as f32) - ml0;
                                }
                                let sc1 = scales[is];
                                is += 1;
                                let dl1 = d * ((sc1 & 0x0F) as f32);
                                let ml1 = dmin * ((sc1 >> 4) as f32);
                                for l in 0..16 {
                                    fbuf[16 + l] = dl1 * (((q[l + 16] >> shift) & 3) as f32) - ml1;
                                }
                                quantize_f32_block32_into(&fbuf, dst_qs, dst_scales);
                            }
                        }
                    }
                }
            }
            Self::Q3K(m) => {
                let lut = f16_lut();
                let sbpr = m.super_blocks_per_row;
                let mut q_buf = [0i8; 256];
                let mut fbuf = [0.0f32; 32];
                for r in r0..r1 {
                    let row_raw = &m.raw[r * sbpr * 110..(r + 1) * sbpr * 110];
                    for sb in 0..sbpr {
                        let raw = &row_raw[sb * 110..(sb + 1) * 110];
                        let hmask = &raw[0..32];
                        let qs = &raw[32..96];
                        let sc = unpack_q3_k_scales(&raw[96..108]);
                        let d = lut[u16::from_le_bytes([raw[108], raw[109]]) as usize];
                        for half in 0..2 {
                            let mut m_bit = 1u8 << (half * 4);
                            let q = &qs[half * 32..(half + 1) * 32];
                            for sh_i in 0..4 {
                                let shift = sh_i * 2;
                                let base = half * 128 + sh_i * 32;
                                for l in 0..32 {
                                    q_buf[base + l] = (((q[l] >> shift) & 3) as i8)
                                        - if (hmask[l] & m_bit) != 0 { 0 } else { 4 };
                                }
                                m_bit <<= 1;
                            }
                        }
                        for b32 in 0..8 {
                            let sc_lo = d * (sc[b32 * 2] as f32);
                            let sc_hi = d * (sc[b32 * 2 + 1] as f32);
                            let off = b32 * 32;
                            for i in 0..16 {
                                fbuf[i] = (q_buf[off + i] as f32) * sc_lo;
                                fbuf[i + 16] = (q_buf[off + 16 + i] as f32) * sc_hi;
                            }
                            quantize_f32_block32_into(&fbuf, dst_qs, dst_scales);
                        }
                    }
                }
            }
            Self::Q4K(m) => {
                let lut = f16_lut();
                let sbpr = m.super_blocks_per_row;
                let mut fbuf1 = [0.0f32; 32];
                let mut fbuf2 = [0.0f32; 32];
                for r in r0..r1 {
                    let row_raw = &m.raw[r * sbpr * 144..(r + 1) * sbpr * 144];
                    for sb in 0..sbpr {
                        let raw = &row_raw[sb * 144..(sb + 1) * 144];
                        let d = lut[u16::from_le_bytes([raw[0], raw[1]]) as usize];
                        let dmin = lut[u16::from_le_bytes([raw[2], raw[3]]) as usize];
                        let scales = &raw[4..16];
                        let qs = &raw[16..144];
                        for chunk in 0..4 {
                            let is = chunk * 2;
                            let (sc1, m1) = get_scale_min_k4(is, scales);
                            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                            let d1 = d * (sc1 as f32);
                            let min1 = dmin * (m1 as f32);
                            let d2 = d * (sc2 as f32);
                            let min2 = dmin * (m2 as f32);
                            let qb = &qs[chunk * 32..(chunk + 1) * 32];
                            for l in 0..32 {
                                fbuf1[l] = d1 * ((qb[l] & 0x0F) as f32) - min1;
                                fbuf2[l] = d2 * ((qb[l] >> 4) as f32) - min2;
                            }
                            quantize_f32_block32_into(&fbuf1, dst_qs, dst_scales);
                            quantize_f32_block32_into(&fbuf2, dst_qs, dst_scales);
                        }
                    }
                }
            }
            Self::Q5K(m) => {
                let lut = f16_lut();
                let sbpr = m.super_blocks_per_row;
                let mut fbuf1 = [0.0f32; 32];
                let mut fbuf2 = [0.0f32; 32];
                for r in r0..r1 {
                    let row_raw = &m.raw[r * sbpr * 176..(r + 1) * sbpr * 176];
                    for sb in 0..sbpr {
                        let raw = &row_raw[sb * 176..(sb + 1) * 176];
                        let d = lut[u16::from_le_bytes([raw[0], raw[1]]) as usize];
                        let dmin = lut[u16::from_le_bytes([raw[2], raw[3]]) as usize];
                        let scales = &raw[4..16];
                        let qh = &raw[16..48];
                        let qs = &raw[48..176];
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
                            let qb = &qs[chunk * 32..(chunk + 1) * 32];
                            for l in 0..32 {
                                let hi1 = if (qh[l] & u1) != 0 { 16 } else { 0 };
                                let hi2 = if (qh[l] & u2) != 0 { 16 } else { 0 };
                                fbuf1[l] = d1 * (((qb[l] & 0x0F) + hi1) as f32) - min1;
                                fbuf2[l] = d2 * (((qb[l] >> 4) + hi2) as f32) - min2;
                            }
                            quantize_f32_block32_into(&fbuf1, dst_qs, dst_scales);
                            quantize_f32_block32_into(&fbuf2, dst_qs, dst_scales);
                        }
                    }
                }
            }
            Self::Q6K(m) => {
                let lut = f16_lut();
                let sbpr = m.super_blocks_per_row;
                let mut q_buf = [0i8; 256];
                let mut fbuf = [0.0f32; 32];
                for r in r0..r1 {
                    let row_raw = &m.raw[r * sbpr * 210..(r + 1) * sbpr * 210];
                    for sb in 0..sbpr {
                        let raw = &row_raw[sb * 210..(sb + 1) * 210];
                        let ql = &raw[0..128];
                        let qh = &raw[128..192];
                        let scales = &raw[192..208];
                        let d = lut[u16::from_le_bytes([raw[208], raw[209]]) as usize];
                        for half in 0..2 {
                            let n = half * 128;
                            let ql_h = &ql[half * 64..(half + 1) * 64];
                            let qh_h = &qh[half * 32..(half + 1) * 32];
                            for l in 0..32 {
                                q_buf[n + l] = (((ql_h[l] & 0x0F) | (((qh_h[l]) & 3) << 4)) as i8) - 32;
                                q_buf[n + l + 32] = (((ql_h[l + 32] & 0x0F) | (((qh_h[l] >> 2) & 3) << 4)) as i8) - 32;
                                q_buf[n + l + 64] = (((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 3) << 4)) as i8) - 32;
                                q_buf[n + l + 96] = (((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 3) << 4)) as i8) - 32;
                            }
                        }
                        for b32 in 0..8 {
                            let sc_lo = d * ((scales[b32 * 2] as i8) as f32);
                            let sc_hi = d * ((scales[b32 * 2 + 1] as i8) as f32);
                            let off = b32 * 32;
                            for i in 0..16 {
                                fbuf[i] = (q_buf[off + i] as f32) * sc_lo;
                                fbuf[i + 16] = (q_buf[off + 16 + i] as f32) * sc_hi;
                            }
                            quantize_f32_block32_into(&fbuf, dst_qs, dst_scales);
                        }
                    }
                }
            }
        }
        (n_rows, cols_pad)
    }

    /// Export a native 1.58-bit ternary (`Tmac` / `I2_S` / `TQ1_0` / `TQ2_0`) layer losslessly
    /// into GPU `I2_256` format: `2` `u32` words per 32-weight block (`16` 2-bit codes `trit + 1 ∈ {0,1,2}`
    /// per `u32`) + `1` `f32` scale per 256-weight super-block (`2.125 bits/weight`, `2.35×` smaller than `Q4_32`!).
    /// Returns `Some((rows, cols_pad))` if ternary, or `None` for non-ternary quant formats.
    pub fn export_i2_256(
        &self,
        dst_qs: &mut Vec<u32>,
        dst_scales: &mut Vec<f32>,
    ) -> Option<(usize, usize)> {
        match self {
            Self::Scaled(inner, s) => {
                let res = inner.export_i2_256(dst_qs, dst_scales)?;
                for sc in dst_scales.iter_mut() {
                    *sc *= *s;
                }
                Some(res)
            }
            Self::Tmac(m) => {
                let rows = m.rows;
                let cols = m.cols;
                let bpr = cols.div_ceil(Q32_BLOCK);
                let cols_pad = bpr * Q32_BLOCK;
                let sbpr = bpr.div_ceil(8);
                let src_sbpr = cols / QK_K;
                dst_qs.clear();
                dst_scales.clear();
                dst_qs.reserve(rows * bpr * 2);
                dst_scales.reserve(rows * sbpr);

                for r in 0..rows {
                    let tile = r / TILE_ROWS;
                    let r_local = r % TILE_ROWS;
                    let tile_off = tile * m.quads * TILE_ROWS;
                    for sb in 0..sbpr {
                        let sc = match m.uniform_scale {
                            Some(g) => g,
                            None => m.block_scales[r * src_sbpr + sb.min(src_sbpr.saturating_sub(1))],
                        };
                        dst_scales.push(sc);
                    }
                    for b in 0..bpr {
                        let c_base = b * 32;
                        for wi in 0..2usize {
                            let mut word = 0u32;
                            for q_in_w in 0..4usize {
                                let k = wi * 4 + q_in_w;
                                let quad_idx = (c_base + k * 4) / 4;
                                let byte = if quad_idx < m.quads {
                                    m.data[tile_off + quad_idx * TILE_ROWS + r_local]
                                } else {
                                    pack_quad_tl1(0, 0, 0, 0)
                                };
                                let lo = byte & 0x0F;
                                let hi = byte >> 4;
                                let c0 = c_base + k * 4;
                                let t0 = if c0 < cols { (lo % 3) as u32 } else { 1 };
                                let t1 = if c0 + 1 < cols { (lo / 3) as u32 } else { 1 };
                                let t2 = if c0 + 2 < cols { (hi % 3) as u32 } else { 1 };
                                let t3 = if c0 + 3 < cols { (hi / 3) as u32 } else { 1 };
                                let shift = q_in_w * 8;
                                word |= (t0 | (t1 << 2) | (t2 << 4) | (t3 << 6)) << shift;
                            }
                            dst_qs.push(word);
                        }
                    }
                }
                Some((rows, cols_pad))
            }
            _ => None,
        }
    }
}

#[inline]
fn pack_i8_block32(vals: &[i8; 32], dst_u32: &mut Vec<u32>) {
    for w in 0..8 {
        let b0 = vals[w * 4] as u8 as u32;
        let b1 = vals[w * 4 + 1] as u8 as u32;
        let b2 = vals[w * 4 + 2] as u8 as u32;
        let b3 = vals[w * 4 + 3] as u8 as u32;
        dst_u32.push(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
}

#[inline]
fn quantize_f32_block32_into(vals: &[f32; 32], dst_u32: &mut Vec<u32>, dst_scales: &mut Vec<f32>) {
    let mut amax = 0.0f32;
    for &v in vals {
        amax = amax.max(v.abs());
    }
    let scale = amax / 127.0;
    let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
    dst_scales.push(scale);
    let mut q = [0i8; 32];
    for i in 0..32 {
        q[i] = (vals[i] * inv).round().clamp(-127.0, 127.0) as i8;
    }
    pack_i8_block32(&q, dst_u32);
}

/// Convert a `Q8_32` GPU weight buffer (`8 u32` + `1 f32` = `36 B / 32 weights`) into packed
/// symmetric **`Q4_32`** (`4 u32` offset-binary 4-bit weights `q+8 in [1..15]` + `1 f32` full-range scale =
/// **`20 B / 32 weights = 0.625 B/weight`**), cutting WebGPU VRAM & bandwidth by **`1.80×`** with zero
/// `f16` subnormal flush-to-zero risk and half the inner-loop ALU!
pub fn convert_q8_32_to_q4_32(
    q8_qs: &[u32],
    q8_scales: &[f32],
    dst_q4_qs: &mut Vec<u32>,
    dst_q4_scales: &mut Vec<f32>,
) {
    let n_blocks = q8_scales.len();
    debug_assert_eq!(q8_qs.len(), n_blocks * 8);
    dst_q4_qs.clear();
    dst_q4_scales.clear();
    dst_q4_qs.reserve(n_blocks * 4);
    dst_q4_scales.reserve(n_blocks);
    let mut fbuf = [0.0f32; 32];
    for blk in 0..n_blocks {
        let sc = q8_scales[blk];
        let mut amax = 0.0f32;
        let mut max_v = 0.0f32;
        let base = blk * 8;
        for w in 0..8 {
            let word = q8_qs[base + w];
            let vs = [
                ((word & 0xFF) as u8 as i8 as f32) * sc,
                (((word >> 8) & 0xFF) as u8 as i8 as f32) * sc,
                (((word >> 16) & 0xFF) as u8 as i8 as f32) * sc,
                (((word >> 24) & 0xFF) as u8 as i8 as f32) * sc,
            ];
            for (k, &v) in vs.iter().enumerate() {
                fbuf[w * 4 + k] = v;
                if v.abs() > amax {
                    amax = v.abs();
                    max_v = v;
                }
            }
        }
        let scale = max_v / -8.0;
        let inv = if scale != 0.0 { 1.0 / scale } else { 0.0 };
        for wi in 0..4 {
            let mut word = 0u32;
            for k in 0..8 {
                let q = ((fbuf[wi * 8 + k] * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u32;
                word |= (q & 0xF) << (k * 4);
            }
            dst_q4_qs.push(word);
        }
        dst_q4_scales.push(scale);
    }
}

/// Export rows `[row_start..row_end]` of an `F16` embedding matrix into uniform GPU `Q8_32`.
pub fn export_f16_q8_32_range(
    f16_bits: &[u16],
    rows: usize,
    cols: usize,
    row_start: usize,
    row_end: usize,
    dst_qs: &mut Vec<u32>,
    dst_scales: &mut Vec<f32>,
) -> (usize, usize) {
    let lut = f16_lut();
    let r0 = row_start.min(rows);
    let r1 = row_end.min(rows).max(r0);
    let n_rows = r1 - r0;
    let bpr = cols.div_ceil(Q32_BLOCK);
    dst_qs.clear();
    dst_scales.clear();
    dst_qs.reserve(n_rows * bpr * 8);
    dst_scales.reserve(n_rows * bpr);
    let mut fbuf = [0.0f32; 32];
    for r in r0..r1 {
        let row = &f16_bits[r * cols..(r + 1) * cols];
        for b in 0..bpr {
            let c0 = b * 32;
            for i in 0..32 {
                fbuf[i] = if c0 + i < cols { lut[row[c0 + i] as usize] } else { 0.0 };
            }
            quantize_f32_block32_into(&fbuf, dst_qs, dst_scales);
        }
    }
    (n_rows, bpr * Q32_BLOCK)
}

/// Export a raw 2D GGUF tensor slice (`rows × cols` of ANY of the 17 supported `GgmlType`s)
/// directly into GPU `Q8_32` (`dst_qs`, `dst_scales`), applying optional scalar `post_scale`
/// (`1bitLLM/bitnet_b1_58-large`), with zero persistent full-model WASM memory allocation!
pub fn export_raw_tensor_to_q8_32(
    raw: &[u8],
    dtype: GgmlType,
    rows: usize,
    cols: usize,
    post_scale: f32,
    dst_qs: &mut Vec<u32>,
    dst_scales: &mut Vec<f32>,
) -> io::Result<(usize, usize)> {
    let n = rows * cols;
    let res = match dtype {
        GgmlType::Q4_0 => {
            let m = LinearLayer::Q4(Q4Matrix::from_q4_0_bytes(raw, rows, cols));
            m.export_q8_32_range(0, rows, dst_qs, dst_scales)
        }
        GgmlType::Q5_0 => {
            let m = LinearLayer::Q5(Q5Matrix::from_q5_0_bytes(raw, rows, cols));
            m.export_q8_32_range(0, rows, dst_qs, dst_scales)
        }
        GgmlType::Q2_K => {
            let m = LinearLayer::Q2K(Q2KMatrix::from_q2_k_bytes(raw, rows, cols));
            m.export_q8_32_range(0, rows, dst_qs, dst_scales)
        }
        GgmlType::Q3_K => {
            let m = LinearLayer::Q3K(Q3KMatrix::from_q3_k_bytes(raw, rows, cols));
            m.export_q8_32_range(0, rows, dst_qs, dst_scales)
        }
        GgmlType::Q4_K => {
            let m = LinearLayer::Q4K(Q4KMatrix::from_q4_k_bytes(raw, rows, cols));
            m.export_q8_32_range(0, rows, dst_qs, dst_scales)
        }
        GgmlType::Q5_K => {
            let m = LinearLayer::Q5K(Q5KMatrix::from_q5_k_bytes(raw, rows, cols));
            m.export_q8_32_range(0, rows, dst_qs, dst_scales)
        }
        GgmlType::Q6_K => {
            let m = LinearLayer::Q6K(Q6KMatrix::from_q6_k_bytes(raw, rows, cols));
            m.export_q8_32_range(0, rows, dst_qs, dst_scales)
        }
        GgmlType::Q8_0 => {
            let m = LinearLayer::Q8(Q8Matrix::from_q8_0_bytes(raw, rows, cols));
            m.export_q8_32_range(0, rows, dst_qs, dst_scales)
        }
        GgmlType::TQ1_0 => {
            let (trits, scales) = unpack_tq1_0(raw, n);
            let m = LinearLayer::Tmac(TmacMatrix::from_trits_blocked(rows, cols, &trits, scales));
            m.export_q8_32_range(0, rows, dst_qs, dst_scales)
        }
        GgmlType::TQ2_0 => {
            let (trits, scales) = unpack_tq2_0(raw, n);
            let m = LinearLayer::Tmac(TmacMatrix::from_trits_blocked(rows, cols, &trits, scales));
            m.export_q8_32_range(0, rows, dst_qs, dst_scales)
        }
        GgmlType::I2_S => {
            let (trits, gamma) = unpack_i2_s(raw, n);
            let m = LinearLayer::Tmac(TmacMatrix::from_trits_uniform(rows, cols, gamma, &trits));
            m.export_q8_32_range(0, rows, dst_qs, dst_scales)
        }
        GgmlType::F16 => {
            let bits: Vec<u16> = raw
                .chunks_exact(2)
                .take(n)
                .map(|b| u16::from_le_bytes([b[0], b[1]]))
                .collect();
            export_f16_q8_32_range(&bits, rows, cols, 0, rows, dst_qs, dst_scales)
        }
        _ => {
            let f32s = GgufFile::dequantize_raw_f32(raw, dtype, n)?;
            let bpr = cols.div_ceil(Q32_BLOCK);
            dst_qs.clear();
            dst_scales.clear();
            dst_qs.reserve(rows * bpr * 8);
            dst_scales.reserve(rows * bpr);
            let mut fbuf = [0.0f32; 32];
            for r in 0..rows {
                let row = &f32s[r * cols..(r + 1) * cols];
                for b in 0..bpr {
                    let c0 = b * 32;
                    for i in 0..32 {
                        fbuf[i] = if c0 + i < cols { row[c0 + i] } else { 0.0 };
                    }
                    quantize_f32_block32_into(&fbuf, dst_qs, dst_scales);
                }
            }
            (rows, bpr * Q32_BLOCK)
        }
    };
    if post_scale.is_finite() && (post_scale - 1.0).abs() > 1e-7 {
        for sc in dst_scales.iter_mut() {
            *sc *= post_scale;
        }
    }
    Ok(res)
}

pub const TILE_ROWS: usize = 32;

/// T-MAC `TL1` (`2` trits/nibble, `4` trits/byte) tiled weight matrix optimized for
/// 16-byte SIMD register LUT (`vqtbl1q_s8` on ARM64 NEON, `vpshufb` on x86_64 AVX2).
///
/// Memory layout: `n_tiles = rows.div_ceil(32)`. Within each tile of 32 rows, column-quads
/// `q = 0 .. cols_padded/4` are stored contiguously as 32 bytes (`[r0..r31]`), where each byte
/// packs 4 trits `(w0, w1, w2, w3)` as:
/// - low nibble  `0..8`: `(w0 + 1) + 3*(w1 + 1)`
/// - high nibble `0..8`: `(w2 + 1) + 3*(w3 + 1)`
#[derive(Debug, Clone)]
pub struct TmacMatrix {
    pub rows: usize,
    pub cols: usize,
    pub cols_padded: usize,
    pub quads: usize,
    pub n_tiles: usize,
    /// Packed `TL1` tile data: `n_tiles * quads * 32` bytes (`2.0 bits/weight`).
    pub data: Vec<u8>,
    /// If `Some(g)`, uniform per-tensor scale `g` (fast single-pass path).
    pub uniform_scale: Option<f32>,
    /// Per-row, per-256-col block scales (`rows * (cols_padded / 256)`) when loaded from `TQ1_0`/`TQ2_0`.
    pub block_scales: Vec<f32>,
}

#[inline]
fn pack_quad_tl1(w0: i8, w1: i8, w2: i8, w3: i8) -> u8 {
    let lo = ((w0 + 1) + 3 * (w1 + 1)) as u8;
    let hi = ((w2 + 1) + 3 * (w3 + 1)) as u8;
    lo | (hi << 4)
}

impl TmacMatrix {
    /// Active SIMD backend name on this CPU.
    pub fn simd_backend_name() -> &'static str {
        #[cfg(target_arch = "aarch64")]
        {
            "ARM64 NEON vqtbl1q_s8 (T-MAC TL1)"
        }
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") {
                return "x86_64 AVX2 vpshufb (T-MAC TL1)";
            }
            return "x86_64 scalar LUT fallback";
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            "WASM simd128 i8x16_swizzle (T-MAC TL1)"
        }
        #[cfg(not(any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        {
            "portable scalar LUT"
        }
    }

    /// Build a `TmacMatrix` from flat row-major trits `{-1, 0, +1}` with uniform scale `gamma`.
    pub fn from_trits_uniform(rows: usize, cols: usize, gamma: f32, trits: &[i8]) -> Self {
        assert_eq!(trits.len(), rows * cols);
        let cols_padded = cols.div_ceil(4) * 4;
        let quads = cols_padded / 4;
        let n_tiles = rows.div_ceil(TILE_ROWS);
        let mut data = vec![pack_quad_tl1(0, 0, 0, 0); n_tiles * quads * TILE_ROWS];

        for tile in 0..n_tiles {
            let r_base = tile * TILE_ROWS;
            let tile_off = tile * quads * TILE_ROWS;
            for r_local in 0..TILE_ROWS {
                let r = r_base + r_local;
                if r >= rows {
                    continue;
                }
                let row = &trits[r * cols..(r + 1) * cols];
                for q in 0..quads {
                    let c = q * 4;
                    let w0 = if c < cols { row[c] } else { 0 };
                    let w1 = if c + 1 < cols { row[c + 1] } else { 0 };
                    let w2 = if c + 2 < cols { row[c + 2] } else { 0 };
                    let w3 = if c + 3 < cols { row[c + 3] } else { 0 };
                    data[tile_off + q * TILE_ROWS + r_local] = pack_quad_tl1(w0, w1, w2, w3);
                }
            }
        }

        Self {
            rows,
            cols,
            cols_padded,
            quads,
            n_tiles,
            data,
            uniform_scale: Some(gamma),
            block_scales: Vec::new(),
        }
    }

    /// Build a `TmacMatrix` from a `TernaryMatrix`.
    pub fn from_ternary(mat: &TernaryMatrix) -> Self {
        let trits = mat.to_trits();
        Self::from_trits_uniform(mat.rows, mat.cols, mat.gamma, &trits)
    }

    /// Build a `TmacMatrix` with per-256-weight block scales (`GGML_TYPE_TQ1_0` / `TQ2_0`).
    pub fn from_trits_blocked(rows: usize, cols: usize, trits: &[i8], scales: Vec<f32>) -> Self {
        assert_eq!(cols % QK_K, 0, "blocked T-MAC requires cols multiple of 256");
        let n_blocks_per_row = cols / QK_K;
        assert_eq!(scales.len(), rows * n_blocks_per_row);
        // Detect if all scales are identical -> unlock even faster uniform path!
        let uniform = scales.first().copied().filter(|&s0| {
            scales.iter().all(|&s| (s - s0).abs() <= 1e-7)
        });
        let mut m = Self::from_trits_uniform(rows, cols, uniform.unwrap_or(1.0), trits);
        m.uniform_scale = uniform;
        if uniform.is_none() {
            m.block_scales = scales;
        }
        m
    }

    /// Load a 2D weight tensor directly from a parsed `GgufFile` into a `TmacMatrix`.
    /// Supports `TQ1_0`, `TQ2_0`, and absmean-quantizes `F32`/`F16`/`BF16`/`Q8_0` if needed.
    pub fn from_gguf_tensor(gguf: &GgufFile, name: &str) -> io::Result<Self> {
        let info = gguf.tensor_info(name).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("missing tensor {name}"))
        })?;
        if info.dims.len() != 2 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("expected 2D tensor {name}, got {:?}", info.dims),
            ));
        }
        let cols = info.dims[0] as usize;
        let rows = info.dims[1] as usize;
        let n = rows * cols;
        match info.dtype {
            GgmlType::TQ1_0 => {
                let raw = gguf.tensor_bytes(info)?;
                let (trits, scales) = unpack_tq1_0(raw, n);
                Ok(Self::from_trits_blocked(rows, cols, &trits, scales))
            }
            GgmlType::TQ2_0 => {
                let raw = gguf.tensor_bytes(info)?;
                let (trits, scales) = unpack_tq2_0(raw, n);
                Ok(Self::from_trits_blocked(rows, cols, &trits, scales))
            }
            GgmlType::I2_S => {
                let raw = gguf.tensor_bytes(info)?;
                let (trits, scale) = unpack_i2_s(raw, n);
                // Microsoft BitNet-b1.58 I2_S stores `weight_scale` such that dequant = trits / scale
                // when scale > 0 and offline-quantized, OR trits * scale; we store `scale` verbatim
                // and let GgufBitnetModel apply the exact architecture convention!
                Ok(Self::from_trits_uniform(rows, cols, scale, &trits))
            }
            _ => {
                let w = gguf.read_tensor_f32(name)?;
                let (tm, _) = crate::quantize::quantize_absmean(&w, rows, cols);
                Ok(Self::from_ternary(&tm))
            }
        }
    }

    #[inline]
    pub fn packed_bytes(&self) -> usize {
        self.data.len()
    }
}

/// Precomputed 16-byte activation lookup tables for an entire input vector `x` (amortized across
/// all output rows!). Uses signed 7-bit absmax quantization (`[-63, +63]`) so every 2-weight sum
/// `w0*x0 + w1*x1 ∈ [-126, +126]` fits in signed `i8` with zero overflow.
pub struct TmacActivationLut {
    /// Two 16-byte LUTs per column-quad (`[lut_pair_a, lut_pair_b]`, total `quads * 2 * 16` bytes).
    pub tables: Vec<[i8; 16]>,
    pub scale_x: f32,
}

impl TmacActivationLut {
    pub fn build(x: &[f32], cols_padded: usize) -> Self {
        let mut amax = 0.0f32;
        for &v in x {
            amax = amax.max(v.abs());
        }
        let scale_x = if amax > 0.0 { amax / 63.0 } else { 0.0 };
        let inv = if amax > 0.0 { 63.0 / amax } else { 0.0 };

        let n_pairs = cols_padded / 2;
        let mut tables = Vec::with_capacity(n_pairs);
        for p in 0..n_pairs {
            let c0 = p * 2;
            let c1 = c0 + 1;
            let x0 = if c0 < x.len() { (x[c0] * inv).round().clamp(-63.0, 63.0) as i8 } else { 0 };
            let x1 = if c1 < x.len() { (x[c1] * inv).round().clamp(-63.0, 63.0) as i8 } else { 0 };
            // idx = (w0 + 1) + 3 * (w1 + 1) for w0, w1 in {-1, 0, +1}
            let mut lut = [0i8; 16];
            lut[0] = -x0 - x1; // (-1, -1)
            lut[1] = -x1;      // ( 0, -1)
            lut[2] =  x0 - x1; // (+1, -1)
            lut[3] = -x0;      // (-1,  0)
            lut[4] =  0;       // ( 0,  0)
            lut[5] =  x0;      // (+1,  0)
            lut[6] = -x0 + x1; // (-1, +1)
            lut[7] =  x1;      // ( 0, +1)
            lut[8] =  x0 + x1; // (+1, +1)
            tables.push(lut);
        }
        Self { tables, scale_x }
    }
}

/// Scalar portable 32-row tile kernel (accumulates exact `i32` over `q_start..q_end`).
fn tile_kernel_scalar(
    tile_data: &[u8],
    luts: &[[i8; 16]],
    q_start: usize,
    q_end: usize,
    acc: &mut [i32; TILE_ROWS],
) {
    for q in q_start..q_end {
        let w = &tile_data[q * TILE_ROWS..(q + 1) * TILE_ROWS];
        let lut_a = &luts[q * 2];
        let lut_b = &luts[q * 2 + 1];
        for r in 0..TILE_ROWS {
            let b = w[r];
            let lo = (b & 0x0F) as usize;
            let hi = (b >> 4) as usize;
            acc[r] += lut_a[lo] as i32 + lut_b[hi] as i32;
        }
    }
}

/// ARM64 NEON `vqtbl1q_s8` 16-byte register LUT kernel: 128 ternary MACs per quad iteration!
#[cfg(target_arch = "aarch64")]
#[inline(never)]
fn tile_kernel_neon(
    tile_data: &[u8],
    luts: &[[i8; 16]],
    q_start: usize,
    q_end: usize,
    acc: &mut [i32; TILE_ROWS],
) {
    use std::arch::aarch64::*;
    debug_assert!(q_end * TILE_ROWS <= tile_data.len());
    debug_assert!(q_end * 2 <= luts.len());

    unsafe {
        let mask0f = vdupq_n_u8(0x0F);
        let mut sum32 = [
            vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0),
            vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0),
        ];

        // Process chunks of <= 64 quads (256 weights): 64 * 2 * 126 = 16,128 < 32,767 (zero i16 overflow!)
        let mut q = q_start;
        while q < q_end {
            let chunk_end = (q + 64).min(q_end);
            let mut a0 = vdupq_n_s16(0);
            let mut a1 = vdupq_n_s16(0);
            let mut a2 = vdupq_n_s16(0);
            let mut a3 = vdupq_n_s16(0);

            let mut w_ptr = tile_data.as_ptr().add(q * TILE_ROWS);
            let mut l_ptr = luts.as_ptr().add(q * 2) as *const i8;
            let mut n = chunk_end - q;
            while n > 0 {
                let b_lo = vld1q_u8(w_ptr);
                let b_hi = vld1q_u8(w_ptr.add(16));
                let lut_a = vld1q_s8(l_ptr);
                let lut_b = vld1q_s8(l_ptr.add(16));

                let p0_a = vqtbl1q_s8(lut_a, vandq_u8(b_lo, mask0f));
                let p0_b = vqtbl1q_s8(lut_b, vshrq_n_u8::<4>(b_lo));
                let p1_a = vqtbl1q_s8(lut_a, vandq_u8(b_hi, mask0f));
                let p1_b = vqtbl1q_s8(lut_b, vshrq_n_u8::<4>(b_hi));

                a0 = vaddq_s16(a0, vaddl_s8(vget_low_s8(p0_a), vget_low_s8(p0_b)));
                a1 = vaddq_s16(a1, vaddl_high_s8(p0_a, p0_b));
                a2 = vaddq_s16(a2, vaddl_s8(vget_low_s8(p1_a), vget_low_s8(p1_b)));
                a3 = vaddq_s16(a3, vaddl_high_s8(p1_a, p1_b));

                w_ptr = w_ptr.add(32);
                l_ptr = l_ptr.add(32);
                n -= 1;
            }

            sum32[0] = vaddw_s16(sum32[0], vget_low_s16(a0));
            sum32[1] = vaddw_high_s16(sum32[1], a0);
            sum32[2] = vaddw_s16(sum32[2], vget_low_s16(a1));
            sum32[3] = vaddw_high_s16(sum32[3], a1);
            sum32[4] = vaddw_s16(sum32[4], vget_low_s16(a2));
            sum32[5] = vaddw_high_s16(sum32[5], a2);
            sum32[6] = vaddw_s16(sum32[6], vget_low_s16(a3));
            sum32[7] = vaddw_high_s16(sum32[7], a3);
            q = chunk_end;
        }

        let mut tmp = [0i32; TILE_ROWS];
        for (i, &v) in sum32.iter().enumerate() {
            vst1q_s32(tmp.as_mut_ptr().add(i * 4), v);
        }
        for r in 0..TILE_ROWS {
            acc[r] += tmp[r];
        }
    }
}

/// x86_64 AVX2 `vpshufb` (`_mm256_shuffle_epi8`) dual-lane 16-byte register LUT kernel:
/// 128 ternary MACs per quad iteration!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn tile_kernel_avx2(
    tile_data: &[u8],
    luts: &[[i8; 16]],
    q_start: usize,
    q_end: usize,
    acc: &mut [i32; TILE_ROWS],
) {
    use std::arch::x86_64::*;
    let mask0f = _mm256_set1_epi8(0x0F);
    let mut s0 = _mm256_setzero_si256();
    let mut s1 = _mm256_setzero_si256();
    let mut s2 = _mm256_setzero_si256();
    let mut s3 = _mm256_setzero_si256();

    let mut q = q_start;
    while q < q_end {
        let chunk_end = (q + 64).min(q_end);
        let mut a_lo = _mm256_setzero_si256();
        let mut a_hi = _mm256_setzero_si256();

        let mut w_ptr = tile_data.as_ptr().add(q * TILE_ROWS);
        let mut l_ptr = luts.as_ptr().add(q * 2) as *const __m128i;
        let mut n = chunk_end - q;
        while n > 0 {
            let packed = _mm256_loadu_si256(w_ptr as *const __m256i);
            let idx_a = _mm256_and_si256(packed, mask0f);
            let idx_b = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask0f);

            let lut_a = _mm256_broadcastsi128_si256(_mm_loadu_si128(l_ptr));
            let lut_b = _mm256_broadcastsi128_si256(_mm_loadu_si128(l_ptr.add(1)));

            let pa = _mm256_shuffle_epi8(lut_a, idx_a);
            let pb = _mm256_shuffle_epi8(lut_b, idx_b);

            let pa_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(pa));
            let pb_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(pb));
            let pa_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(pa, 1));
            let pb_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(pb, 1));

            a_lo = _mm256_add_epi16(a_lo, _mm256_add_epi16(pa_lo, pb_lo));
            a_hi = _mm256_add_epi16(a_hi, _mm256_add_epi16(pa_hi, pb_hi));

            w_ptr = w_ptr.add(32);
            l_ptr = l_ptr.add(2);
            n -= 1;
        }

        s0 = _mm256_add_epi32(s0, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a_lo)));
        s1 = _mm256_add_epi32(s1, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a_lo, 1)));
        s2 = _mm256_add_epi32(s2, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a_hi)));
        s3 = _mm256_add_epi32(s3, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a_hi, 1)));
        q = chunk_end;
    }

    let mut tmp = [0i32; TILE_ROWS];
    _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, s0);
    _mm256_storeu_si256(tmp.as_mut_ptr().add(8) as *mut __m256i, s1);
    _mm256_storeu_si256(tmp.as_mut_ptr().add(16) as *mut __m256i, s2);
    _mm256_storeu_si256(tmp.as_mut_ptr().add(24) as *mut __m256i, s3);
    for r in 0..TILE_ROWS {
        acc[r] += tmp[r];
    }
}

/// WebAssembly `simd128` `i8x16_swizzle` 16-byte register LUT kernel:
/// 128 multiplication-free ternary MACs per quad iteration directly in the browser!
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(never)]
fn tile_kernel_wasm_simd128(
    tile_data: &[u8],
    luts: &[[i8; 16]],
    q_start: usize,
    q_end: usize,
    acc: &mut [i32; TILE_ROWS],
) {
    use core::arch::wasm32::*;
    unsafe {
        let mask0f = u8x16_splat(0x0F);
        let mut s0 = i32x4_splat(0);
        let mut s1 = i32x4_splat(0);
        let mut s2 = i32x4_splat(0);
        let mut s3 = i32x4_splat(0);
        let mut s4 = i32x4_splat(0);
        let mut s5 = i32x4_splat(0);
        let mut s6 = i32x4_splat(0);
        let mut s7 = i32x4_splat(0);

        let mut q = q_start;
        while q < q_end {
            let chunk_end = (q + 64).min(q_end);
            let mut a0 = i16x8_splat(0);
            let mut a1 = i16x8_splat(0);
            let mut a2 = i16x8_splat(0);
            let mut a3 = i16x8_splat(0);

            let mut w_ptr = tile_data.as_ptr().add(q * TILE_ROWS);
            let mut l_ptr = luts.as_ptr().add(q * 2) as *const i8;
            let mut n = chunk_end - q;
            while n > 0 {
                let b_lo = v128_load(w_ptr as *const v128);
                let b_hi = v128_load(w_ptr.add(16) as *const v128);
                let lut_a = v128_load(l_ptr as *const v128);
                let lut_b = v128_load(l_ptr.add(16) as *const v128);

                let p0_a = i8x16_swizzle(lut_a, v128_and(b_lo, mask0f));
                let p0_b = i8x16_swizzle(lut_b, u8x16_shr(b_lo, 4));
                let p1_a = i8x16_swizzle(lut_a, v128_and(b_hi, mask0f));
                let p1_b = i8x16_swizzle(lut_b, u8x16_shr(b_hi, 4));

                a0 = i16x8_add(a0, i16x8_add(i16x8_extend_low_i8x16(p0_a), i16x8_extend_low_i8x16(p0_b)));
                a1 = i16x8_add(a1, i16x8_add(i16x8_extend_high_i8x16(p0_a), i16x8_extend_high_i8x16(p0_b)));
                a2 = i16x8_add(a2, i16x8_add(i16x8_extend_low_i8x16(p1_a), i16x8_extend_low_i8x16(p1_b)));
                a3 = i16x8_add(a3, i16x8_add(i16x8_extend_high_i8x16(p1_a), i16x8_extend_high_i8x16(p1_b)));

                w_ptr = w_ptr.add(32);
                l_ptr = l_ptr.add(32);
                n -= 1;
            }

            s0 = i32x4_add(s0, i32x4_extend_low_i16x8(a0));
            s1 = i32x4_add(s1, i32x4_extend_high_i16x8(a0));
            s2 = i32x4_add(s2, i32x4_extend_low_i16x8(a1));
            s3 = i32x4_add(s3, i32x4_extend_high_i16x8(a1));
            s4 = i32x4_add(s4, i32x4_extend_low_i16x8(a2));
            s5 = i32x4_add(s5, i32x4_extend_high_i16x8(a2));
            s6 = i32x4_add(s6, i32x4_extend_low_i16x8(a3));
            s7 = i32x4_add(s7, i32x4_extend_high_i16x8(a3));
            q = chunk_end;
        }

        let mut tmp = [0i32; TILE_ROWS];
        v128_store(tmp.as_mut_ptr() as *mut v128, s0);
        v128_store(tmp.as_mut_ptr().add(4) as *mut v128, s1);
        v128_store(tmp.as_mut_ptr().add(8) as *mut v128, s2);
        v128_store(tmp.as_mut_ptr().add(12) as *mut v128, s3);
        v128_store(tmp.as_mut_ptr().add(16) as *mut v128, s4);
        v128_store(tmp.as_mut_ptr().add(20) as *mut v128, s5);
        v128_store(tmp.as_mut_ptr().add(24) as *mut v128, s6);
        v128_store(tmp.as_mut_ptr().add(28) as *mut v128, s7);
        for r in 0..TILE_ROWS {
            acc[r] += tmp[r];
        }
    }
}

#[inline]
fn run_tile(tile_data: &[u8], luts: &[[i8; 16]], q_start: usize, q_end: usize, acc: &mut [i32; TILE_ROWS]) {
    #[cfg(target_arch = "aarch64")]
    {
        tile_kernel_neon(tile_data, luts, q_start, q_end, acc);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe { tile_kernel_avx2(tile_data, luts, q_start, q_end, acc); }
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        tile_kernel_wasm_simd128(tile_data, luts, q_start, q_end, acc);
        return;
    }
    #[allow(unreachable_code)]
    tile_kernel_scalar(tile_data, luts, q_start, q_end, acc);
}

/// Evaluate a range of 32-row tiles across a batch of `luts.len()` activation vectors simultaneously,
/// keeping each `20–54 KB` weight tile hot in L1d/L2 cache across all `B` tokens!
/// SAFETY: Caller guarantees `out_base` points to `[luts.len() * mat.rows]` and disjoint tile ranges
/// write strictly disjoint rows `[tile_start*32 .. tile_end*32)` in every batch item.
unsafe fn eval_tile_range_batched(
    mat: &TmacMatrix,
    luts: &[TmacActivationLut],
    tile_start: usize,
    tile_end: usize,
    out_base: *mut f32,
) {
    let tile_stride = mat.quads * TILE_ROWS;
    let rows = mat.rows;
    let batch = luts.len();
    debug_assert!(batch <= 16);
    if let Some(gamma) = mat.uniform_scale {
        const L1_QUADS: usize = 64;
        for tile in tile_start..tile_end {
            let td = &mat.data[tile * tile_stride..(tile + 1) * tile_stride];
            let r0 = tile * TILE_ROWS;
            let count = (rows - r0).min(TILE_ROWS);
            let mut accs = [[0i32; TILE_ROWS]; 16];
            let mut q_start = 0usize;
            while q_start < mat.quads {
                let q_end = (q_start + L1_QUADS).min(mat.quads);
                for b in 0..batch {
                    run_tile(td, &luts[b].tables, q_start, q_end, &mut accs[b]);
                }
                q_start = q_end;
            }
            for b in 0..batch {
                let total_scale = gamma * luts[b].scale_x;
                let dst = out_base.add(b * rows + r0);
                for r in 0..count {
                    *dst.add(r) = (accs[b][r] as f32) * total_scale;
                }
            }
        }
    } else {
        let n_blocks = mat.cols / QK_K;
        for tile in tile_start..tile_end {
            let td = &mat.data[tile * tile_stride..(tile + 1) * tile_stride];
            let r0 = tile * TILE_ROWS;
            let count = (rows - r0).min(TILE_ROWS);
            let mut f_accs = [[0.0f32; TILE_ROWS]; 16];
            for blk in 0..n_blocks {
                for b in 0..batch {
                    let mut acc = [0i32; TILE_ROWS];
                    run_tile(td, &luts[b].tables, blk * 64, (blk + 1) * 64, &mut acc);
                    for r in 0..count {
                        let sc = mat.block_scales[(r0 + r) * n_blocks + blk];
                        f_accs[b][r] += (acc[r] as f32) * sc;
                    }
                }
            }
            for b in 0..batch {
                let dst = out_base.add(b * rows + r0);
                for r in 0..count {
                    *dst.add(r) = f_accs[b][r] * luts[b].scale_x;
                }
            }
        }
    }
}

fn eval_tile_range(
    mat: &TmacMatrix,
    lut: &TmacActivationLut,
    tile_start: usize,
    tile_end: usize,
    out_slice: &mut [f32],
    row_base: usize,
) {
    let tile_stride = mat.quads * TILE_ROWS;
    if let Some(gamma) = mat.uniform_scale {
        let total_scale = gamma * lut.scale_x;
        for tile in tile_start..tile_end {
            let td = &mat.data[tile * tile_stride..(tile + 1) * tile_stride];
            let mut acc = [0i32; TILE_ROWS];
            run_tile(td, &lut.tables, 0, mat.quads, &mut acc);
            let r0 = tile * TILE_ROWS;
            let count = (mat.rows - r0).min(TILE_ROWS);
            let out_off = r0 - row_base;
            for r in 0..count {
                out_slice[out_off + r] = (acc[r] as f32) * total_scale;
            }
        }
    } else {
        // Per-256-weight TQ1_0/TQ2_0 block scaling (64 quads per QK_K block)
        let n_blocks = mat.cols / QK_K;
        for tile in tile_start..tile_end {
            let td = &mat.data[tile * tile_stride..(tile + 1) * tile_stride];
            let r0 = tile * TILE_ROWS;
            let count = (mat.rows - r0).min(TILE_ROWS);
            let mut f_acc = [0.0f32; TILE_ROWS];
            for blk in 0..n_blocks {
                let mut acc = [0i32; TILE_ROWS];
                run_tile(td, &lut.tables, blk * 64, (blk + 1) * 64, &mut acc);
                for r in 0..count {
                    let sc = mat.block_scales[(r0 + r) * n_blocks + blk];
                    f_acc[r] += (acc[r] as f32) * sc;
                }
            }
            let out_off = r0 - row_base;
            for r in 0..count {
                out_slice[out_off + r] = f_acc[r] * lut.scale_x;
            }
        }
    }
}

/// Single-threaded T-MAC SIMD GEMV: `out = W_tmac * x`.
pub fn gemv_tmac(mat: &TmacMatrix, x: &[f32], out: &mut [f32]) {
    assert_eq!(x.len(), mat.cols);
    assert_eq!(out.len(), mat.rows);
    let lut = TmacActivationLut::build(x, mat.cols_padded);
    eval_tile_range(mat, &lut, 0, mat.n_tiles, out, 0);
}

/// Zero-dependency multi-threaded T-MAC SIMD GEMV using `std::thread::scope`.
/// Only spawns threads when the matrix is large enough to amortize OS thread creation (`>= 32M` weights);
/// for repeated calls (Transformer decoding / benchmarks), use `TmacPool` for persistent zero-spawn threads.
pub fn gemv_tmac_mt(mat: &TmacMatrix, x: &[f32], out: &mut [f32], num_threads: usize) {
    assert_eq!(x.len(), mat.cols);
    assert_eq!(out.len(), mat.rows);
    #[cfg(target_arch = "wasm32")]
    {
        let _ = num_threads;
        gemv_tmac(mat, x, out);
        return;
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let threads = num_threads.max(1).min(mat.n_tiles.max(1));
        if threads == 1 || mat.rows * mat.cols < 33_554_432 {
            gemv_tmac(mat, x, out);
            return;
        }
        let lut = TmacActivationLut::build(x, mat.cols_padded);
        let tiles_per_thread = mat.n_tiles.div_ceil(threads);

        std::thread::scope(|s| {
            let mut remaining = out;
            let mut tile_start = 0usize;
            while tile_start < mat.n_tiles {
                let tile_end = (tile_start + tiles_per_thread).min(mat.n_tiles);
                let row_start = tile_start * TILE_ROWS;
                let row_end = (tile_end * TILE_ROWS).min(mat.rows);
                let chunk_len = row_end - row_start;
                let (chunk, rest) = remaining.split_at_mut(chunk_len);
                remaining = rest;
                let lut_ref = &lut;
                s.spawn(move || {
                    eval_tile_range(mat, lut_ref, tile_start, tile_end, chunk, row_start);
                });
                tile_start = tile_end;
            }
        });
    }
}

/// Persistent zero-dependency **Spin-Then-Park** thread pool for zero-spawn multi-core
/// T-MAC / Q4_K / Q6_K / Q8 / F16 SIMD inference.
///
/// Uses lock-free atomic generation dispatch (`gen` / `done` with `~16,000` `spin_loop`s
/// before `Condvar` parking): sub-microsecond active wakeup across all 121 barriers/token
/// with `0.0%` idle CPU when waiting between requests in `serve` / `chat`.
pub struct TmacPool {
    n_threads: usize,
    dispatch_lock: Mutex<()>,
    shared: Arc<SharedPool>,
    workers: Vec<std::thread::JoinHandle<()>>,
}

#[repr(align(64))]
struct CachePadded<T>(T);

struct SharedPool {
    job: UnsafeCell<PoolJob>,
    gen: CachePadded<AtomicUsize>,
    done: CachePadded<AtomicUsize>,
    parked: CachePadded<AtomicUsize>,
    park_lock: Mutex<usize>,
    park_cv: Condvar,
}

unsafe impl Sync for SharedPool {}

#[inline]
fn is_q32_linear(layer: &LinearLayer) -> bool {
    match layer {
        LinearLayer::Tmac(_) => false,
        LinearLayer::Scaled(inner, _) => is_q32_linear(inner),
        _ => true,
    }
}

#[inline]
fn eval_q32_linear_row_range(
    layer: &LinearLayer,
    xin: &Q32InputVec,
    out: &mut [f32],
    rs: usize,
    re: usize,
) {
    match layer {
        LinearLayer::Q4(m) => eval_q4_row_range(m, xin, out, rs, re),
        LinearLayer::Q5(m) => eval_q5_row_range(m, xin, out, rs, re),
        LinearLayer::Q2K(m) => eval_q2k_row_range(m, xin, out, rs, re),
        LinearLayer::Q3K(m) => eval_q3k_row_range(m, xin, out, rs, re),
        LinearLayer::Q4K(m) => eval_q4k_row_range(m, xin, out, rs, re),
        LinearLayer::Q5K(m) => eval_q5k_row_range(m, xin, out, rs, re),
        LinearLayer::Q6K(m) => eval_q6k_row_range(m, xin, out, rs, re),
        LinearLayer::Q8(m) => eval_q8_mat_row_range(m, xin, out, rs, re),
        LinearLayer::Scaled(inner, s) => {
            eval_q32_linear_row_range(inner, xin, out, rs, re);
            let sc = *s;
            for v in out.iter_mut() {
                *v *= sc;
            }
        }
        LinearLayer::Tmac(_) => unreachable!("Tmac dispatched separately"),
    }
}

#[inline]
unsafe fn eval_q32_linear_row_range_batched(
    layer: &LinearLayer,
    xins: &[Q32InputVec],
    out_ptr: *mut f32,
    rs: usize,
    re: usize,
) {
    match layer {
        LinearLayer::Q4(m) => eval_q4_row_range_batched(m, xins, out_ptr, rs, re),
        LinearLayer::Q5(m) => eval_q5_row_range_batched(m, xins, out_ptr, rs, re),
        LinearLayer::Q2K(m) => eval_q2k_row_range_batched(m, xins, out_ptr, rs, re),
        LinearLayer::Q3K(m) => eval_q3k_row_range_batched(m, xins, out_ptr, rs, re),
        LinearLayer::Q4K(m) => eval_q4k_row_range_batched(m, xins, out_ptr, rs, re),
        LinearLayer::Q5K(m) => eval_q5k_row_range_batched(m, xins, out_ptr, rs, re),
        LinearLayer::Q6K(m) => eval_q6k_row_range_batched(m, xins, out_ptr, rs, re),
        LinearLayer::Q8(m) => eval_q8_mat_row_range_batched(m, xins, out_ptr, rs, re),
        LinearLayer::Scaled(inner, s) => {
            eval_q32_linear_row_range_batched(inner, xins, out_ptr, rs, re);
            let rows = inner.rows();
            let sc = *s;
            for k in 0..xins.len() {
                let base = out_ptr.add(k * rows);
                for r in rs..re {
                    *base.add(r) *= sc;
                }
            }
        }
        LinearLayer::Tmac(_) => unreachable!("Tmac dispatched separately"),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PoolJobKind {
    Tmac,
    TmacMulti,
    TmacBatched,
    TmacBatchedMulti,
    F16Gemv,
    Q8Gemv,
    Q8EmbBatched,
    Q4Gemv,
    Q4Batched,
    Q5Gemv,
    Q5Multi,
    Q5Batched,
    Q5BatchedMulti,
    Q2KGemv,
    Q2KBatched,
    Q3KGemv,
    Q3KBatched,
    Q4KGemv,
    Q4KMulti,
    Q4KBatched,
    Q4KBatchedMulti,
    Q5KGemv,
    Q5KBatched,
    Q6KGemv,
    Q6KBatched,
    Q8MatGemv,
    Q8MatBatched,
    Q32LinearMulti,
    Q32LinearBatchedMulti,
    ParallelFor,
}

#[derive(Clone, Copy)]
struct PoolJob {
    shutdown: bool,
    kind: PoolJobKind,
    mat_ptr: usize,
    lut_ptr: usize,
    out_ptr: usize,
    n_tiles: usize,
    rows: usize,
    cols: usize,
    batch: usize,
    mats: [usize; 3],
    outs: [usize; 3],
    n_mats: usize,
}

impl TmacPool {
    pub fn new(n_threads: usize) -> Self {
        #[cfg(target_arch = "wasm32")]
        let n = {
            let _ = n_threads;
            1usize
        };
        #[cfg(not(target_arch = "wasm32"))]
        let n = n_threads.max(1);
        let shared = Arc::new(SharedPool {
            job: UnsafeCell::new(PoolJob {
                shutdown: false,
                kind: PoolJobKind::Tmac,
                mat_ptr: 0,
                lut_ptr: 0,
                out_ptr: 0,
                n_tiles: 0,
                rows: 0,
                cols: 0,
                batch: 1,
                mats: [0; 3],
                outs: [0; 3],
                n_mats: 0,
            }),
            gen: CachePadded(AtomicUsize::new(0)),
            done: CachePadded(AtomicUsize::new(0)),
            parked: CachePadded(AtomicUsize::new(0)),
            park_lock: Mutex::new(0),
            park_cv: Condvar::new(),
        });
        #[allow(unused_mut)]
        let mut workers = Vec::with_capacity(n - 1);

        #[cfg(not(target_arch = "wasm32"))]
        for tid in 1..n {
            let sh = Arc::clone(&shared);
            workers.push(std::thread::spawn(move || {
                let mut my_gen = 0usize;
                loop {
                    let mut next = sh.gen.0.load(Ordering::Acquire);
                    if next == my_gen {
                        for _ in 0..1_500 {
                            std::hint::spin_loop();
                            next = sh.gen.0.load(Ordering::Acquire);
                            if next != my_gen {
                                break;
                            }
                        }
                    }
                    if next == my_gen {
                        sh.parked.0.fetch_add(1, Ordering::SeqCst);
                        let mut g = sh.park_lock.lock().unwrap();
                        loop {
                            next = sh.gen.0.load(Ordering::Acquire);
                            if next != my_gen {
                                break;
                            }
                            g = sh.park_cv.wait(g).unwrap();
                        }
                        drop(g);
                        sh.parked.0.fetch_sub(1, Ordering::SeqCst);
                    }
                    my_gen = next;

                    // Acquire on `gen` above pairs with Release/SeqCst store before dispatch.
                    let job = unsafe { *sh.job.get() };
                    if job.shutdown {
                        break;
                    }
                    match job.kind {
                        PoolJobKind::Tmac => {
                            let tpt = job.n_tiles.div_ceil(n);
                            let ts = tid * tpt;
                            let te = (ts + tpt).min(job.n_tiles);
                            if ts < te {
                                let r_start = ts * TILE_ROWS;
                                let r_end = (te * TILE_ROWS).min(job.rows);
                                unsafe {
                                    let mat = &*(job.mat_ptr as *const TmacMatrix);
                                    let lut = &*(job.lut_ptr as *const TmacActivationLut);
                                    let out = std::slice::from_raw_parts_mut(
                                        (job.out_ptr as *mut f32).add(r_start),
                                        r_end - r_start,
                                    );
                                    eval_tile_range(mat, lut, ts, te, out, r_start);
                                }
                            }
                        }
                        PoolJobKind::TmacMulti => unsafe {
                            let lut = &*(job.lut_ptr as *const TmacActivationLut);
                            for k in 0..job.n_mats {
                                let mat = &*(job.mats[k] as *const TmacMatrix);
                                let tpt = mat.n_tiles.div_ceil(n);
                                let ts = tid * tpt;
                                let te = (ts + tpt).min(mat.n_tiles);
                                if ts < te {
                                    let r_start = ts * TILE_ROWS;
                                    let r_end = (te * TILE_ROWS).min(mat.rows);
                                    let out = std::slice::from_raw_parts_mut(
                                        (job.outs[k] as *mut f32).add(r_start),
                                        r_end - r_start,
                                    );
                                    eval_tile_range(mat, lut, ts, te, out, r_start);
                                }
                            }
                        },
                        PoolJobKind::TmacBatched => {
                            let tpt = job.n_tiles.div_ceil(n);
                            let ts = tid * tpt;
                            let te = (ts + tpt).min(job.n_tiles);
                            if ts < te {
                                unsafe {
                                    let mat = &*(job.mat_ptr as *const TmacMatrix);
                                    let luts = std::slice::from_raw_parts(
                                        job.lut_ptr as *const TmacActivationLut,
                                        job.batch,
                                    );
                                    eval_tile_range_batched(mat, luts, ts, te, job.out_ptr as *mut f32);
                                }
                            }
                        }
                        PoolJobKind::TmacBatchedMulti => unsafe {
                            let luts = std::slice::from_raw_parts(
                                job.lut_ptr as *const TmacActivationLut,
                                job.batch,
                            );
                            for k in 0..job.n_mats {
                                let mat = &*(job.mats[k] as *const TmacMatrix);
                                let tpt = mat.n_tiles.div_ceil(n);
                                let ts = tid * tpt;
                                let te = (ts + tpt).min(mat.n_tiles);
                                if ts < te {
                                    eval_tile_range_batched(
                                        mat,
                                        luts,
                                        ts,
                                        te,
                                        job.outs[k] as *mut f32,
                                    );
                                }
                            }
                        },
                        PoolJobKind::F16Gemv => {
                            let rpt = job.rows.div_ceil(n);
                            let rs = tid * rpt;
                            let re = (rs + rpt).min(job.rows);
                            if rs < re {
                                unsafe {
                                    let w = std::slice::from_raw_parts(
                                        job.mat_ptr as *const u16,
                                        job.rows * job.cols,
                                    );
                                    let x = std::slice::from_raw_parts(
                                        job.lut_ptr as *const f32,
                                        job.cols,
                                    );
                                    let out = std::slice::from_raw_parts_mut(
                                        (job.out_ptr as *mut f32).add(rs),
                                        re - rs,
                                    );
                                    eval_f16_row_range(w, job.cols, x, out, rs, re);
                                }
                            }
                        }
                        PoolJobKind::Q8Gemv => {
                            let rpt = job.rows.div_ceil(n);
                            let rs = tid * rpt;
                            let re = (rs + rpt).min(job.rows);
                            if rs < re {
                                unsafe {
                                    let emb = &*(job.mat_ptr as *const Q8EmbeddingTable);
                                    let xin = &*(job.lut_ptr as *const Q8InputVec);
                                    let out = std::slice::from_raw_parts_mut(
                                        (job.out_ptr as *mut f32).add(rs),
                                        re - rs,
                                    );
                                    eval_q8_row_range(emb, xin, out, rs, re);
                                }
                            }
                        }
                        PoolJobKind::Q4Gemv => {
                            let rpt = job.rows.div_ceil(n);
                            let rs = tid * rpt;
                            let re = (rs + rpt).min(job.rows);
                            if rs < re {
                                unsafe {
                                    let mat = &*(job.mat_ptr as *const Q4Matrix);
                                    let xin = &*(job.lut_ptr as *const Q32InputVec);
                                    let out = std::slice::from_raw_parts_mut(
                                        (job.out_ptr as *mut f32).add(rs),
                                        re - rs,
                                    );
                                    eval_q4_row_range(mat, xin, out, rs, re);
                                }
                            }
                        }
                        PoolJobKind::Q5Gemv => {
                            let rpt = job.rows.div_ceil(n);
                            let rs = tid * rpt;
                            let re = (rs + rpt).min(job.rows);
                            if rs < re {
                                unsafe {
                                    let mat = &*(job.mat_ptr as *const Q5Matrix);
                                    let xin = &*(job.lut_ptr as *const Q32InputVec);
                                    let out = std::slice::from_raw_parts_mut(
                                        (job.out_ptr as *mut f32).add(rs),
                                        re - rs,
                                    );
                                    eval_q5_row_range(mat, xin, out, rs, re);
                                }
                            }
                        }
                        PoolJobKind::Q5Multi => unsafe {
                            let xin = &*(job.lut_ptr as *const Q32InputVec);
                            for k in 0..job.n_mats {
                                let mat = &*(job.mats[k] as *const Q5Matrix);
                                let rpt = mat.rows.div_ceil(n);
                                let rs = tid * rpt;
                                let re = (rs + rpt).min(mat.rows);
                                if rs < re {
                                    let out = std::slice::from_raw_parts_mut(
                                        (job.outs[k] as *mut f32).add(rs),
                                        re - rs,
                                    );
                                    eval_q5_row_range(mat, xin, out, rs, re);
                                }
                            }
                        },
                        PoolJobKind::Q5Batched => {
                            let rpt = job.rows.div_ceil(n);
                            let rs = tid * rpt;
                            let re = (rs + rpt).min(job.rows);
                            if rs < re {
                                unsafe {
                                    let mat = &*(job.mat_ptr as *const Q5Matrix);
                                    let xins = std::slice::from_raw_parts(
                                        job.lut_ptr as *const Q32InputVec,
                                        job.batch,
                                    );
                                    eval_q5_row_range_batched(mat, xins, job.out_ptr as *mut f32, rs, re);
                                }
                            }
                        }
                        PoolJobKind::Q2KGemv => {
                            let rpt = job.rows.div_ceil(n);
                            let rs = tid * rpt;
                            let re = (rs + rpt).min(job.rows);
                            if rs < re {
                                unsafe {
                                    let mat = &*(job.mat_ptr as *const Q2KMatrix);
                                    let xin = &*(job.lut_ptr as *const Q32InputVec);
                                    let out = std::slice::from_raw_parts_mut(
                                        (job.out_ptr as *mut f32).add(rs),
                                        re - rs,
                                    );
                                    eval_q2k_row_range(mat, xin, out, rs, re);
                                }
                            }
                        }
                        PoolJobKind::Q2KBatched => {
                            let rpt = job.rows.div_ceil(n);
                            let rs = tid * rpt;
                            let re = (rs + rpt).min(job.rows);
                            if rs < re {
                                unsafe {
                                    let mat = &*(job.mat_ptr as *const Q2KMatrix);
                                    let xins = std::slice::from_raw_parts(
                                        job.lut_ptr as *const Q32InputVec,
                                        job.batch,
                                    );
                                    eval_q2k_row_range_batched(mat, xins, job.out_ptr as *mut f32, rs, re);
                                }
                            }
                        }
                        PoolJobKind::Q3KGemv => {
                            let rpt = job.rows.div_ceil(n);
                            let rs = tid * rpt;
                            let re = (rs + rpt).min(job.rows);
                            if rs < re {
                                unsafe {
                                    let mat = &*(job.mat_ptr as *const Q3KMatrix);
                                    let xin = &*(job.lut_ptr as *const Q32InputVec);
                                    let out = std::slice::from_raw_parts_mut(
                                        (job.out_ptr as *mut f32).add(rs),
                                        re - rs,
                                    );
                                    eval_q3k_row_range(mat, xin, out, rs, re);
                                }
                            }
                        }
                        PoolJobKind::Q3KBatched => {
                            let rpt = job.rows.div_ceil(n);
                            let rs = tid * rpt;
                            let re = (rs + rpt).min(job.rows);
                            if rs < re {
                                unsafe {
                                    let mat = &*(job.mat_ptr as *const Q3KMatrix);
                                    let xins = std::slice::from_raw_parts(
                                        job.lut_ptr as *const Q32InputVec,
                                        job.batch,
                                    );
                                    eval_q3k_row_range_batched(mat, xins, job.out_ptr as *mut f32, rs, re);
                                }
                            }
                        }
                        PoolJobKind::Q4KGemv => {
                            let rpt = job.rows.div_ceil(n);
                            let rs = tid * rpt;
                            let re = (rs + rpt).min(job.rows);
                            if rs < re {
                                unsafe {
                                    let mat = &*(job.mat_ptr as *const Q4KMatrix);
                                    let xin = &*(job.lut_ptr as *const Q32InputVec);
                                    let out = std::slice::from_raw_parts_mut(
                                        (job.out_ptr as *mut f32).add(rs),
                                        re - rs,
                                    );
                                    eval_q4k_row_range(mat, xin, out, rs, re);
                                }
                            }
                        }
                        PoolJobKind::Q4KMulti => unsafe {
                            let xin = &*(job.lut_ptr as *const Q32InputVec);
                            for k in 0..job.n_mats {
                                let mat = &*(job.mats[k] as *const Q4KMatrix);
                                let rpt = mat.rows.div_ceil(n);
                                let rs = tid * rpt;
                                let re = (rs + rpt).min(mat.rows);
                                if rs < re {
                                    let out = std::slice::from_raw_parts_mut(
                                        (job.outs[k] as *mut f32).add(rs),
                                        re - rs,
                                    );
                                    eval_q4k_row_range(mat, xin, out, rs, re);
                                }
                            }
                        },
                        PoolJobKind::Q4KBatched => {
                            let rpt = job.rows.div_ceil(n);
                            let rs = tid * rpt;
                            let re = (rs + rpt).min(job.rows);
                            if rs < re {
                                unsafe {
                                    let mat = &*(job.mat_ptr as *const Q4KMatrix);
                                    let xins = std::slice::from_raw_parts(
                                        job.lut_ptr as *const Q32InputVec,
                                        job.batch,
                                    );
                                    eval_q4k_row_range_batched(mat, xins, job.out_ptr as *mut f32, rs, re);
                                }
                            }
                        }
                        PoolJobKind::Q5KGemv => {
                            let rpt = job.rows.div_ceil(n);
                            let rs = tid * rpt;
                            let re = (rs + rpt).min(job.rows);
                            if rs < re {
                                unsafe {
                                    let mat = &*(job.mat_ptr as *const Q5KMatrix);
                                    let xin = &*(job.lut_ptr as *const Q32InputVec);
                                    let out = std::slice::from_raw_parts_mut(
                                        (job.out_ptr as *mut f32).add(rs),
                                        re - rs,
                                    );
                                    eval_q5k_row_range(mat, xin, out, rs, re);
                                }
                            }
                        }
                        PoolJobKind::Q6KGemv => {
                            let rpt = job.rows.div_ceil(n);
                            let rs = tid * rpt;
                            let re = (rs + rpt).min(job.rows);
                            if rs < re {
                                unsafe {
                                    let mat = &*(job.mat_ptr as *const Q6KMatrix);
                                    let xin = &*(job.lut_ptr as *const Q32InputVec);
                                    let out = std::slice::from_raw_parts_mut(
                                        (job.out_ptr as *mut f32).add(rs),
                                        re - rs,
                                    );
                                    eval_q6k_row_range(mat, xin, out, rs, re);
                                }
                            }
                        }
                        PoolJobKind::Q6KBatched => {
                            let rpt = job.rows.div_ceil(n);
                            let rs = tid * rpt;
                            let re = (rs + rpt).min(job.rows);
                            if rs < re {
                                unsafe {
                                    let mat = &*(job.mat_ptr as *const Q6KMatrix);
                                    let xins = std::slice::from_raw_parts(
                                        job.lut_ptr as *const Q32InputVec,
                                        job.batch,
                                    );
                                    eval_q6k_row_range_batched(mat, xins, job.out_ptr as *mut f32, rs, re);
                                }
                            }
                        }
                        PoolJobKind::Q8MatGemv => {
                            let rpt = job.rows.div_ceil(n);
                            let rs = tid * rpt;
                            let re = (rs + rpt).min(job.rows);
                            if rs < re {
                                unsafe {
                                    let mat = &*(job.mat_ptr as *const Q8Matrix);
                                    let xin = &*(job.lut_ptr as *const Q32InputVec);
                                    let out = std::slice::from_raw_parts_mut(
                                        (job.out_ptr as *mut f32).add(rs),
                                        re - rs,
                                    );
                                    eval_q8_mat_row_range(mat, xin, out, rs, re);
                                }
                            }
                        }
                        PoolJobKind::Q8MatBatched => {
                            let rpt = job.rows.div_ceil(n);
                            let rs = tid * rpt;
                            let re = (rs + rpt).min(job.rows);
                            if rs < re {
                                unsafe {
                                    let mat = &*(job.mat_ptr as *const Q8Matrix);
                                    let xins = std::slice::from_raw_parts(
                                        job.lut_ptr as *const Q32InputVec,
                                        job.batch,
                                    );
                                    eval_q8_mat_row_range_batched(mat, xins, job.out_ptr as *mut f32, rs, re);
                                }
                            }
                        }
                        PoolJobKind::Q8EmbBatched => {
                            let rpt = job.rows.div_ceil(n);
                            let rs = tid * rpt;
                            let re = (rs + rpt).min(job.rows);
                            if rs < re {
                                unsafe {
                                    let emb = &*(job.mat_ptr as *const Q8EmbeddingTable);
                                    let xins = std::slice::from_raw_parts(
                                        job.lut_ptr as *const Q8InputVec,
                                        job.batch,
                                    );
                                    eval_q8_emb_row_range_batched(emb, xins, job.out_ptr as *mut f32, rs, re);
                                }
                            }
                        }
                        PoolJobKind::Q4Batched => {
                            let rpt = job.rows.div_ceil(n);
                            let rs = tid * rpt;
                            let re = (rs + rpt).min(job.rows);
                            if rs < re {
                                unsafe {
                                    let mat = &*(job.mat_ptr as *const Q4Matrix);
                                    let xins = std::slice::from_raw_parts(
                                        job.lut_ptr as *const Q32InputVec,
                                        job.batch,
                                    );
                                    eval_q4_row_range_batched(mat, xins, job.out_ptr as *mut f32, rs, re);
                                }
                            }
                        }
                        PoolJobKind::Q5BatchedMulti => unsafe {
                            let xins = std::slice::from_raw_parts(
                                job.lut_ptr as *const Q32InputVec,
                                job.batch,
                            );
                            for k in 0..job.n_mats {
                                let mat = &*(job.mats[k] as *const Q5Matrix);
                                let rpt = mat.rows.div_ceil(n);
                                let rs = tid * rpt;
                                let re = (rs + rpt).min(mat.rows);
                                if rs < re {
                                    eval_q5_row_range_batched(mat, xins, job.outs[k] as *mut f32, rs, re);
                                }
                            }
                        },
                        PoolJobKind::Q4KBatchedMulti => unsafe {
                            let xins = std::slice::from_raw_parts(
                                job.lut_ptr as *const Q32InputVec,
                                job.batch,
                            );
                            for k in 0..job.n_mats {
                                let mat = &*(job.mats[k] as *const Q4KMatrix);
                                let rpt = mat.rows.div_ceil(n);
                                let rs = tid * rpt;
                                let re = (rs + rpt).min(mat.rows);
                                if rs < re {
                                    eval_q4k_row_range_batched(mat, xins, job.outs[k] as *mut f32, rs, re);
                                }
                            }
                        },
                        PoolJobKind::Q5KBatched => {
                            let rpt = job.rows.div_ceil(n);
                            let rs = tid * rpt;
                            let re = (rs + rpt).min(job.rows);
                            if rs < re {
                                unsafe {
                                    let mat = &*(job.mat_ptr as *const Q5KMatrix);
                                    let xins = std::slice::from_raw_parts(
                                        job.lut_ptr as *const Q32InputVec,
                                        job.batch,
                                    );
                                    eval_q5k_row_range_batched(mat, xins, job.out_ptr as *mut f32, rs, re);
                                }
                            }
                        }
                        PoolJobKind::Q32LinearMulti => unsafe {
                            let xin = &*(job.lut_ptr as *const Q32InputVec);
                            for k in 0..job.n_mats {
                                let layer = &*(job.mats[k] as *const LinearLayer);
                                let rows = layer.rows();
                                let rpt = rows.div_ceil(n);
                                let rs = tid * rpt;
                                let re = (rs + rpt).min(rows);
                                if rs < re {
                                    let out = std::slice::from_raw_parts_mut(
                                        (job.outs[k] as *mut f32).add(rs),
                                        re - rs,
                                    );
                                    eval_q32_linear_row_range(layer, xin, out, rs, re);
                                }
                            }
                        },
                        PoolJobKind::Q32LinearBatchedMulti => unsafe {
                            let xins = std::slice::from_raw_parts(
                                job.lut_ptr as *const Q32InputVec,
                                job.batch,
                            );
                            for k in 0..job.n_mats {
                                let layer = &*(job.mats[k] as *const LinearLayer);
                                let rows = layer.rows();
                                let rpt = rows.div_ceil(n);
                                let rs = tid * rpt;
                                let re = (rs + rpt).min(rows);
                                if rs < re {
                                    eval_q32_linear_row_range_batched(
                                        layer,
                                        xins,
                                        job.outs[k] as *mut f32,
                                        rs,
                                        re,
                                    );
                                }
                            }
                        },
                        PoolJobKind::ParallelFor => unsafe {
                            let trampoline: unsafe fn(usize, usize, usize, usize) =
                                std::mem::transmute(job.mat_ptr);
                            trampoline(job.lut_ptr, tid, n, job.rows);
                        },
                    }
                    sh.done.0.fetch_add(1, Ordering::Release);
                }
            }));
        }
        Self { n_threads: n, dispatch_lock: Mutex::new(()), shared, workers }
    }

    pub fn num_threads(&self) -> usize {
        self.n_threads
    }

    /// Execute `n_tasks` independent units of work in parallel across the persistent thread pool
    /// with ONE barrier and zero heap allocations (e.g., parallel Sparse MoE experts).
    pub fn parallel_for<F: Fn(usize) + Sync>(&self, n_tasks: usize, f: F) {
        if n_tasks == 0 {
            return;
        }
        if self.n_threads <= 1 || n_tasks <= 1 {
            for t in 0..n_tasks {
                f(t);
            }
            return;
        }
        unsafe fn trampoline<F: Fn(usize) + Sync>(ctx: usize, tid: usize, n_threads: usize, n_tasks: usize) {
            let f = &*(ctx as *const F);
            let mut t = tid;
            while t < n_tasks {
                f(t);
                t += n_threads;
            }
        }
        let fn_ptr = trampoline::<F> as *const () as usize;
        let ctx_ptr = &f as *const F as usize;
        let n = self.n_threads;
        self.dispatch(
            |g| {
                g.kind = PoolJobKind::ParallelFor;
                g.mat_ptr = fn_ptr;
                g.lut_ptr = ctx_ptr;
                g.rows = n_tasks;
            },
            || {
                let mut t = 0usize;
                while t < n_tasks {
                    f(t);
                    t += n;
                }
            },
        );
    }

    /// Pre-quantize an activation vector once for lock-free single-threaded `LinearLayer` calls
    /// inside `parallel_for` (e.g. parallel Sparse MoE experts sharing `x_in`).
    pub fn eval_linear_single_thread(layer: &LinearLayer, x: &[f32], out: &mut [f32]) {
        let _ = f16_lut();
        match layer {
            LinearLayer::Tmac(m) => gemv_tmac(m, x, out),
            LinearLayer::Scaled(inner, s) => {
                Self::eval_linear_single_thread(inner, x, out);
                let sc = *s;
                for v in out.iter_mut() {
                    *v *= sc;
                }
            }
            other => {
                let xin = Q32InputVec::build(x);
                eval_q32_linear_row_range(other, &xin, out, 0, other.rows());
            }
        }
    }

    /// Evaluate two `LinearLayer`s on a single thread sharing ONE `Q32InputVec` / `TmacActivationLut`!
    pub fn eval_linear_pair_single_thread(
        l0: &LinearLayer,
        l1: &LinearLayer,
        x: &[f32],
        o0: &mut [f32],
        o1: &mut [f32],
    ) {
        let _ = f16_lut();
        if is_q32_linear(l0) && is_q32_linear(l1) {
            let xin = Q32InputVec::build(x);
            eval_q32_linear_row_range(l0, &xin, o0, 0, l0.rows());
            eval_q32_linear_row_range(l1, &xin, o1, 0, l1.rows());
        } else {
            Self::eval_linear_single_thread(l0, x, o0);
            Self::eval_linear_single_thread(l1, x, o1);
        }
    }

    #[inline]
    fn dispatch<F, M>(&self, setup: F, main_work: M)
    where
        F: FnOnce(&mut PoolJob),
        M: FnOnce(),
    {
        let _guard = self.dispatch_lock.lock().unwrap();
        let next_gen = self.shared.gen.0.load(Ordering::Relaxed).wrapping_add(1);
        unsafe {
            let job = &mut *self.shared.job.get();
            job.shutdown = false;
            setup(job);
        }
        self.shared.done.0.store(0, Ordering::Relaxed);
        self.shared.gen.0.store(next_gen, Ordering::SeqCst);
        if self.shared.parked.0.load(Ordering::SeqCst) > 0 {
            let mut g = self.shared.park_lock.lock().unwrap();
            *g = next_gen;
            self.shared.park_cv.notify_all();
        }
        main_work();
        let target = self.n_threads - 1;
        let mut spins = 0u32;
        while self.shared.done.0.load(Ordering::Acquire) < target {
            if spins < 500 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                std::thread::yield_now();
            }
        }
    }

    pub fn gemv(&self, mat: &TmacMatrix, x: &[f32], out: &mut [f32]) {
        assert_eq!(x.len(), mat.cols);
        assert_eq!(out.len(), mat.rows);
        if self.n_threads == 1 || mat.rows * mat.cols < 512_000 {
            gemv_tmac(mat, x, out);
            return;
        }
        let lut = TmacActivationLut::build(x, mat.cols_padded);
        let te = mat.n_tiles.div_ceil(self.n_threads).min(mat.n_tiles);
        let r_end = (te * TILE_ROWS).min(mat.rows);
        let out_ptr = out.as_mut_ptr() as usize;
        self.dispatch(
            |g| {
                g.kind = PoolJobKind::Tmac;
                g.mat_ptr = mat as *const TmacMatrix as usize;
                g.lut_ptr = &lut as *const TmacActivationLut as usize;
                g.out_ptr = out_ptr;
                g.n_tiles = mat.n_tiles;
                g.rows = mat.rows;
                g.cols = mat.cols;
            },
            || eval_tile_range(mat, &lut, 0, te, &mut out[0..r_end], 0),
        );
    }

    /// Batched multi-core T-MAC GEMM (`out[b] = mat * xs[b]` for `b in 0..batch`):
    /// amortizes each `TmacMatrix` DRAM read + thread-barrier sync across all `batch` prompt tokens!
    pub fn gemm_batched(&self, mat: &TmacMatrix, xs: &[f32], out: &mut [f32], batch: usize) {
        assert_eq!(xs.len(), batch * mat.cols);
        assert_eq!(out.len(), batch * mat.rows);
        if batch == 0 {
            return;
        }
        if batch == 1 {
            self.gemv(mat, xs, out);
            return;
        }
        let mut luts = Vec::with_capacity(batch);
        for b in 0..batch {
            luts.push(TmacActivationLut::build(
                &xs[b * mat.cols..(b + 1) * mat.cols],
                mat.cols_padded,
            ));
        }
        if self.n_threads == 1 || mat.rows * mat.cols * batch < 512_000 {
            unsafe {
                eval_tile_range_batched(mat, &luts, 0, mat.n_tiles, out.as_mut_ptr());
            }
            return;
        }
        let te = mat.n_tiles.div_ceil(self.n_threads).min(mat.n_tiles);
        let out_ptr = out.as_mut_ptr() as usize;
        self.dispatch(
            |g| {
                g.kind = PoolJobKind::TmacBatched;
                g.mat_ptr = mat as *const TmacMatrix as usize;
                g.lut_ptr = luts.as_ptr() as usize;
                g.out_ptr = out_ptr;
                g.n_tiles = mat.n_tiles;
                g.rows = mat.rows;
                g.cols = mat.cols;
                g.batch = batch;
            },
            || unsafe { eval_tile_range_batched(mat, &luts, 0, te, out_ptr as *mut f32) },
        );
    }

    /// Persistent multi-core F16 matrix-vector multiplication (`out[r] = dot(W_f16[r], x)`),
    /// accelerating tied 128k-vocab `lm_head` logits across all CPU cores with zero thread spawns.
    pub fn gemv_f16(&self, weights_f16: &[u16], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
        assert_eq!(weights_f16.len(), rows * cols);
        assert_eq!(x.len(), cols);
        assert_eq!(out.len(), rows);
        let _ = f16_lut();
        if self.n_threads == 1 || rows * cols < 262_144 {
            eval_f16_row_range(weights_f16, cols, x, out, 0, rows);
            return;
        }
        let re = rows.div_ceil(self.n_threads).min(rows);
        let out_ptr = out.as_mut_ptr() as usize;
        self.dispatch(
            |g| {
                g.kind = PoolJobKind::F16Gemv;
                g.mat_ptr = weights_f16.as_ptr() as usize;
                g.lut_ptr = x.as_ptr() as usize;
                g.out_ptr = out_ptr;
                g.n_tiles = 0;
                g.rows = rows;
                g.cols = cols;
            },
            || eval_f16_row_range(weights_f16, cols, x, &mut out[0..re], 0, re),
        );
    }

    /// Persistent multi-core `Q8` quantized embedding GEMV (`--q8-head`): cuts `lm_head` bandwidth
    /// nearly in half and uses 4-row unrolled ARM64 NEON `vdotq_s32` (SDOT) / x86_64 AVX2 dot products.
    pub fn gemv_q8(&self, emb: &Q8EmbeddingTable, x: &[f32], out: &mut [f32]) {
        assert_eq!(x.len(), emb.cols);
        assert_eq!(out.len(), emb.rows);
        let xin = Q8InputVec::build(x, emb.blocks_per_row);
        if self.n_threads == 1 || emb.rows * emb.cols < 262_144 {
            eval_q8_row_range(emb, &xin, out, 0, emb.rows);
            return;
        }
        let re = emb.rows.div_ceil(self.n_threads).min(emb.rows);
        let out_ptr = out.as_mut_ptr() as usize;
        self.dispatch(
            |g| {
                g.kind = PoolJobKind::Q8Gemv;
                g.mat_ptr = emb as *const Q8EmbeddingTable as usize;
                g.lut_ptr = &xin as *const Q8InputVec as usize;
                g.out_ptr = out_ptr;
                g.n_tiles = 0;
                g.rows = emb.rows;
                g.cols = emb.cols;
            },
            || eval_q8_row_range(emb, &xin, &mut out[0..re], 0, re),
        );
    }

    /// Fused 2-matrix T-MAC GEMV (`w_gate`, `w_up`) sharing ONE activation LUT build and ONE barrier!
    pub fn gemv_pair(&self, m0: &TmacMatrix, m1: &TmacMatrix, x: &[f32], o0: &mut [f32], o1: &mut [f32]) {
        assert_eq!(x.len(), m0.cols);
        assert_eq!(x.len(), m1.cols);
        let lut = TmacActivationLut::build(x, m0.cols_padded);
        if self.n_threads == 1 || (m0.rows + m1.rows) * m0.cols < 512_000 {
            eval_tile_range(m0, &lut, 0, m0.n_tiles, o0, 0);
            eval_tile_range(m1, &lut, 0, m1.n_tiles, o1, 0);
            return;
        }
        let mats = [m0 as *const TmacMatrix as usize, m1 as *const TmacMatrix as usize, 0];
        let outs = [o0.as_mut_ptr() as usize, o1.as_mut_ptr() as usize, 0];
        self.dispatch(
            |g| {
                g.kind = PoolJobKind::TmacMulti;
                g.lut_ptr = &lut as *const TmacActivationLut as usize;
                g.mats = mats;
                g.outs = outs;
                g.n_mats = 2;
            },
            || {
                for (m, o) in [(m0, &mut *o0), (m1, &mut *o1)] {
                    let te = m.n_tiles.div_ceil(self.n_threads).min(m.n_tiles);
                    let r_end = (te * TILE_ROWS).min(m.rows);
                    eval_tile_range(m, &lut, 0, te, &mut o[0..r_end], 0);
                }
            },
        );
    }

    /// Fused 3-matrix T-MAC GEMV (`wq`, `wk`, `wv`) sharing ONE activation LUT build and ONE barrier!
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_triple(
        &self,
        m0: &TmacMatrix,
        m1: &TmacMatrix,
        m2: &TmacMatrix,
        x: &[f32],
        o0: &mut [f32],
        o1: &mut [f32],
        o2: &mut [f32],
    ) {
        assert_eq!(x.len(), m0.cols);
        let lut = TmacActivationLut::build(x, m0.cols_padded);
        if self.n_threads == 1 || (m0.rows + m1.rows + m2.rows) * m0.cols < 512_000 {
            eval_tile_range(m0, &lut, 0, m0.n_tiles, o0, 0);
            eval_tile_range(m1, &lut, 0, m1.n_tiles, o1, 0);
            eval_tile_range(m2, &lut, 0, m2.n_tiles, o2, 0);
            return;
        }
        let mats = [
            m0 as *const TmacMatrix as usize,
            m1 as *const TmacMatrix as usize,
            m2 as *const TmacMatrix as usize,
        ];
        let outs = [
            o0.as_mut_ptr() as usize,
            o1.as_mut_ptr() as usize,
            o2.as_mut_ptr() as usize,
        ];
        self.dispatch(
            |g| {
                g.kind = PoolJobKind::TmacMulti;
                g.lut_ptr = &lut as *const TmacActivationLut as usize;
                g.mats = mats;
                g.outs = outs;
                g.n_mats = 3;
            },
            || {
                for (m, o) in [(m0, &mut *o0), (m1, &mut *o1), (m2, &mut *o2)] {
                    let te = m.n_tiles.div_ceil(self.n_threads).min(m.n_tiles);
                    let r_end = (te * TILE_ROWS).min(m.rows);
                    eval_tile_range(m, &lut, 0, te, &mut o[0..r_end], 0);
                }
            },
        );
    }

    /// Fused 2-matrix batched T-MAC GEMM (`w_gate`, `w_up`) sharing ONE batch of LUTs and ONE barrier!
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_batched_pair(
        &self,
        m0: &TmacMatrix,
        m1: &TmacMatrix,
        xs: &[f32],
        o0: &mut [f32],
        o1: &mut [f32],
        batch: usize,
    ) {
        if batch <= 1 {
            if batch == 1 {
                self.gemv_pair(m0, m1, xs, o0, o1);
            }
            return;
        }
        let mut luts = Vec::with_capacity(batch);
        for b in 0..batch {
            luts.push(TmacActivationLut::build(
                &xs[b * m0.cols..(b + 1) * m0.cols],
                m0.cols_padded,
            ));
        }
        if self.n_threads == 1 || (m0.rows + m1.rows) * m0.cols * batch < 512_000 {
            unsafe {
                eval_tile_range_batched(m0, &luts, 0, m0.n_tiles, o0.as_mut_ptr());
                eval_tile_range_batched(m1, &luts, 0, m1.n_tiles, o1.as_mut_ptr());
            }
            return;
        }
        let mats = [m0 as *const TmacMatrix as usize, m1 as *const TmacMatrix as usize, 0];
        let outs = [o0.as_mut_ptr() as usize, o1.as_mut_ptr() as usize, 0];
        self.dispatch(
            |g| {
                g.kind = PoolJobKind::TmacBatchedMulti;
                g.lut_ptr = luts.as_ptr() as usize;
                g.batch = batch;
                g.mats = mats;
                g.outs = outs;
                g.n_mats = 2;
            },
            || unsafe {
                for (m, o) in [(m0, &mut *o0), (m1, &mut *o1)] {
                    let te = m.n_tiles.div_ceil(self.n_threads).min(m.n_tiles);
                    eval_tile_range_batched(m, &luts, 0, te, o.as_mut_ptr());
                }
            },
        );
    }

    /// Fused 3-matrix batched T-MAC GEMM (`wq`, `wk`, `wv`) sharing ONE batch of LUTs and ONE barrier!
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_batched_triple(
        &self,
        m0: &TmacMatrix,
        m1: &TmacMatrix,
        m2: &TmacMatrix,
        xs: &[f32],
        o0: &mut [f32],
        o1: &mut [f32],
        o2: &mut [f32],
        batch: usize,
    ) {
        if batch <= 1 {
            if batch == 1 {
                self.gemv_triple(m0, m1, m2, xs, o0, o1, o2);
            }
            return;
        }
        let mut luts = Vec::with_capacity(batch);
        for b in 0..batch {
            luts.push(TmacActivationLut::build(
                &xs[b * m0.cols..(b + 1) * m0.cols],
                m0.cols_padded,
            ));
        }
        if self.n_threads == 1 || (m0.rows + m1.rows + m2.rows) * m0.cols * batch < 512_000 {
            unsafe {
                eval_tile_range_batched(m0, &luts, 0, m0.n_tiles, o0.as_mut_ptr());
                eval_tile_range_batched(m1, &luts, 0, m1.n_tiles, o1.as_mut_ptr());
                eval_tile_range_batched(m2, &luts, 0, m2.n_tiles, o2.as_mut_ptr());
            }
            return;
        }
        let mats = [
            m0 as *const TmacMatrix as usize,
            m1 as *const TmacMatrix as usize,
            m2 as *const TmacMatrix as usize,
        ];
        let outs = [
            o0.as_mut_ptr() as usize,
            o1.as_mut_ptr() as usize,
            o2.as_mut_ptr() as usize,
        ];
        self.dispatch(
            |g| {
                g.kind = PoolJobKind::TmacBatchedMulti;
                g.lut_ptr = luts.as_ptr() as usize;
                g.batch = batch;
                g.mats = mats;
                g.outs = outs;
                g.n_mats = 3;
            },
            || unsafe {
                for (m, o) in [(m0, &mut *o0), (m1, &mut *o1), (m2, &mut *o2)] {
                    let te = m.n_tiles.div_ceil(self.n_threads).min(m.n_tiles);
                    eval_tile_range_batched(m, &luts, 0, te, o.as_mut_ptr());
                }
            },
        );
    }

    pub fn gemv_q4_mat(&self, mat: &Q4Matrix, x: &[f32], out: &mut [f32]) {
        let xin = Q32InputVec::build(x);
        if self.n_threads == 1 || mat.rows * mat.cols < 262_144 {
            eval_q4_row_range(mat, &xin, out, 0, mat.rows);
            return;
        }
        let re = mat.rows.div_ceil(self.n_threads).min(mat.rows);
        let out_ptr = out.as_mut_ptr() as usize;
        self.dispatch(
            |g| {
                g.kind = PoolJobKind::Q4Gemv;
                g.mat_ptr = mat as *const Q4Matrix as usize;
                g.lut_ptr = &xin as *const Q32InputVec as usize;
                g.out_ptr = out_ptr;
                g.rows = mat.rows;
                g.cols = mat.cols;
            },
            || eval_q4_row_range(mat, &xin, &mut out[0..re], 0, re),
        );
    }

    pub fn gemv_q2k_mat(&self, mat: &Q2KMatrix, x: &[f32], out: &mut [f32]) {
        let _ = f16_lut();
        let xin = Q32InputVec::build(x);
        if self.n_threads == 1 || mat.rows * mat.cols < 262_144 {
            eval_q2k_row_range(mat, &xin, out, 0, mat.rows);
            return;
        }
        let re = mat.rows.div_ceil(self.n_threads).min(mat.rows);
        let out_ptr = out.as_mut_ptr() as usize;
        self.dispatch(
            |g| {
                g.kind = PoolJobKind::Q2KGemv;
                g.mat_ptr = mat as *const Q2KMatrix as usize;
                g.lut_ptr = &xin as *const Q32InputVec as usize;
                g.out_ptr = out_ptr;
                g.rows = mat.rows;
                g.cols = mat.cols;
            },
            || eval_q2k_row_range(mat, &xin, &mut out[0..re], 0, re),
        );
    }

    pub fn gemv_q3k_mat(&self, mat: &Q3KMatrix, x: &[f32], out: &mut [f32]) {
        let _ = f16_lut();
        let xin = Q32InputVec::build(x);
        if self.n_threads == 1 || mat.rows * mat.cols < 262_144 {
            eval_q3k_row_range(mat, &xin, out, 0, mat.rows);
            return;
        }
        let re = mat.rows.div_ceil(self.n_threads).min(mat.rows);
        let out_ptr = out.as_mut_ptr() as usize;
        self.dispatch(
            |g| {
                g.kind = PoolJobKind::Q3KGemv;
                g.mat_ptr = mat as *const Q3KMatrix as usize;
                g.lut_ptr = &xin as *const Q32InputVec as usize;
                g.out_ptr = out_ptr;
                g.rows = mat.rows;
                g.cols = mat.cols;
            },
            || eval_q3k_row_range(mat, &xin, &mut out[0..re], 0, re),
        );
    }

    pub fn gemv_q4k_mat(&self, mat: &Q4KMatrix, x: &[f32], out: &mut [f32]) {
        let _ = f16_lut();
        let xin = Q32InputVec::build(x);
        if self.n_threads == 1 || mat.rows * mat.cols < 262_144 {
            eval_q4k_row_range(mat, &xin, out, 0, mat.rows);
            return;
        }
        let re = mat.rows.div_ceil(self.n_threads).min(mat.rows);
        let out_ptr = out.as_mut_ptr() as usize;
        self.dispatch(
            |g| {
                g.kind = PoolJobKind::Q4KGemv;
                g.mat_ptr = mat as *const Q4KMatrix as usize;
                g.lut_ptr = &xin as *const Q32InputVec as usize;
                g.out_ptr = out_ptr;
                g.rows = mat.rows;
                g.cols = mat.cols;
            },
            || eval_q4k_row_range(mat, &xin, &mut out[0..re], 0, re),
        );
    }

    pub fn gemv_q5k_mat(&self, mat: &Q5KMatrix, x: &[f32], out: &mut [f32]) {
        let _ = f16_lut();
        let xin = Q32InputVec::build(x);
        if self.n_threads == 1 || mat.rows * mat.cols < 262_144 {
            eval_q5k_row_range(mat, &xin, out, 0, mat.rows);
            return;
        }
        let re = mat.rows.div_ceil(self.n_threads).min(mat.rows);
        let out_ptr = out.as_mut_ptr() as usize;
        self.dispatch(
            |g| {
                g.kind = PoolJobKind::Q5KGemv;
                g.mat_ptr = mat as *const Q5KMatrix as usize;
                g.lut_ptr = &xin as *const Q32InputVec as usize;
                g.out_ptr = out_ptr;
                g.rows = mat.rows;
                g.cols = mat.cols;
            },
            || eval_q5k_row_range(mat, &xin, &mut out[0..re], 0, re),
        );
    }

    pub fn gemv_q6k_mat(&self, mat: &Q6KMatrix, x: &[f32], out: &mut [f32]) {
        let _ = f16_lut();
        let xin = Q32InputVec::build(x);
        if self.n_threads == 1 || mat.rows * mat.cols < 262_144 {
            eval_q6k_row_range(mat, &xin, out, 0, mat.rows);
            return;
        }
        let re = mat.rows.div_ceil(self.n_threads).min(mat.rows);
        let out_ptr = out.as_mut_ptr() as usize;
        self.dispatch(
            |g| {
                g.kind = PoolJobKind::Q6KGemv;
                g.mat_ptr = mat as *const Q6KMatrix as usize;
                g.lut_ptr = &xin as *const Q32InputVec as usize;
                g.out_ptr = out_ptr;
                g.rows = mat.rows;
                g.cols = mat.cols;
            },
            || eval_q6k_row_range(mat, &xin, &mut out[0..re], 0, re),
        );
    }

    pub fn gemv_q8_mat(&self, mat: &Q8Matrix, x: &[f32], out: &mut [f32]) {
        let xin = Q32InputVec::build(x);
        if self.n_threads == 1 || mat.rows * mat.cols < 262_144 {
            eval_q8_mat_row_range(mat, &xin, out, 0, mat.rows);
            return;
        }
        let re = mat.rows.div_ceil(self.n_threads).min(mat.rows);
        let out_ptr = out.as_mut_ptr() as usize;
        self.dispatch(
            |g| {
                g.kind = PoolJobKind::Q8MatGemv;
                g.mat_ptr = mat as *const Q8Matrix as usize;
                g.lut_ptr = &xin as *const Q32InputVec as usize;
                g.out_ptr = out_ptr;
                g.rows = mat.rows;
                g.cols = mat.cols;
            },
            || eval_q8_mat_row_range(mat, &xin, &mut out[0..re], 0, re),
        );
    }

    pub fn gemv_q5_mat(&self, mat: &Q5Matrix, x: &[f32], out: &mut [f32]) {
        let _ = f16_lut();
        let xin = Q32InputVec::build(x);
        if self.n_threads == 1 || mat.rows * mat.cols < 262_144 {
            eval_q5_row_range(mat, &xin, out, 0, mat.rows);
            return;
        }
        let re = mat.rows.div_ceil(self.n_threads).min(mat.rows);
        let out_ptr = out.as_mut_ptr() as usize;
        self.dispatch(
            |g| {
                g.kind = PoolJobKind::Q5Gemv;
                g.mat_ptr = mat as *const Q5Matrix as usize;
                g.lut_ptr = &xin as *const Q32InputVec as usize;
                g.out_ptr = out_ptr;
                g.rows = mat.rows;
                g.cols = mat.cols;
            },
            || eval_q5_row_range(mat, &xin, &mut out[0..re], 0, re),
        );
    }

    pub fn gemv_q5_pair(&self, m0: &Q5Matrix, m1: &Q5Matrix, x: &[f32], o0: &mut [f32], o1: &mut [f32]) {
        let _ = f16_lut();
        let xin = Q32InputVec::build(x);
        if self.n_threads == 1 || (m0.rows + m1.rows) * m0.cols < 262_144 {
            eval_q5_row_range(m0, &xin, o0, 0, m0.rows);
            eval_q5_row_range(m1, &xin, o1, 0, m1.rows);
            return;
        }
        let mats = [m0 as *const Q5Matrix as usize, m1 as *const Q5Matrix as usize, 0];
        let outs = [o0.as_mut_ptr() as usize, o1.as_mut_ptr() as usize, 0];
        self.dispatch(
            |g| {
                g.kind = PoolJobKind::Q5Multi;
                g.lut_ptr = &xin as *const Q32InputVec as usize;
                g.mats = mats;
                g.outs = outs;
                g.n_mats = 2;
            },
            || {
                for (m, o) in [(m0, &mut *o0), (m1, &mut *o1)] {
                    let re = m.rows.div_ceil(self.n_threads).min(m.rows);
                    eval_q5_row_range(m, &xin, &mut o[0..re], 0, re);
                }
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_q5_triple(
        &self,
        m0: &Q5Matrix,
        m1: &Q5Matrix,
        m2: &Q5Matrix,
        x: &[f32],
        o0: &mut [f32],
        o1: &mut [f32],
        o2: &mut [f32],
    ) {
        let _ = f16_lut();
        let xin = Q32InputVec::build(x);
        if self.n_threads == 1 || (m0.rows + m1.rows + m2.rows) * m0.cols < 262_144 {
            eval_q5_row_range(m0, &xin, o0, 0, m0.rows);
            eval_q5_row_range(m1, &xin, o1, 0, m1.rows);
            eval_q5_row_range(m2, &xin, o2, 0, m2.rows);
            return;
        }
        let mats = [
            m0 as *const Q5Matrix as usize,
            m1 as *const Q5Matrix as usize,
            m2 as *const Q5Matrix as usize,
        ];
        let outs = [o0.as_mut_ptr() as usize, o1.as_mut_ptr() as usize, o2.as_mut_ptr() as usize];
        self.dispatch(
            |g| {
                g.kind = PoolJobKind::Q5Multi;
                g.lut_ptr = &xin as *const Q32InputVec as usize;
                g.mats = mats;
                g.outs = outs;
                g.n_mats = 3;
            },
            || {
                for (m, o) in [(m0, &mut *o0), (m1, &mut *o1), (m2, &mut *o2)] {
                    let re = m.rows.div_ceil(self.n_threads).min(m.rows);
                    eval_q5_row_range(m, &xin, &mut o[0..re], 0, re);
                }
            },
        );
    }

    pub fn gemm_batched_q5(&self, mat: &Q5Matrix, xs: &[f32], out: &mut [f32], batch: usize) {
        if batch <= 1 {
            if batch == 1 { self.gemv_q5_mat(mat, xs, out); }
            return;
        }
        let _ = f16_lut();
        let mut xins = Vec::with_capacity(batch);
        for b in 0..batch {
            xins.push(Q32InputVec::build(&xs[b * mat.cols..(b + 1) * mat.cols]));
        }
        if self.n_threads == 1 || mat.rows * mat.cols * batch < 262_144 {
            unsafe { eval_q5_row_range_batched(mat, &xins, out.as_mut_ptr(), 0, mat.rows); }
            return;
        }
        let re = mat.rows.div_ceil(self.n_threads).min(mat.rows);
        let out_ptr = out.as_mut_ptr() as usize;
        self.dispatch(
            |g| {
                g.kind = PoolJobKind::Q5Batched;
                g.mat_ptr = mat as *const Q5Matrix as usize;
                g.lut_ptr = xins.as_ptr() as usize;
                g.out_ptr = out_ptr;
                g.rows = mat.rows;
                g.cols = mat.cols;
                g.batch = batch;
            },
            || unsafe { eval_q5_row_range_batched(mat, &xins, out_ptr as *mut f32, 0, re) },
        );
    }

    pub fn gemm_batched_q4k(&self, mat: &Q4KMatrix, xs: &[f32], out: &mut [f32], batch: usize) {
        if batch <= 1 {
            if batch == 1 { self.gemv_q4k_mat(mat, xs, out); }
            return;
        }
        let _ = f16_lut();
        let mut xins = Vec::with_capacity(batch);
        for b in 0..batch {
            xins.push(Q32InputVec::build(&xs[b * mat.cols..(b + 1) * mat.cols]));
        }
        if self.n_threads == 1 || mat.rows * mat.cols * batch < 262_144 {
            unsafe { eval_q4k_row_range_batched(mat, &xins, out.as_mut_ptr(), 0, mat.rows); }
            return;
        }
        let re = mat.rows.div_ceil(self.n_threads).min(mat.rows);
        let out_ptr = out.as_mut_ptr() as usize;
        self.dispatch(
            |g| {
                g.kind = PoolJobKind::Q4KBatched;
                g.mat_ptr = mat as *const Q4KMatrix as usize;
                g.lut_ptr = xins.as_ptr() as usize;
                g.out_ptr = out_ptr;
                g.rows = mat.rows;
                g.cols = mat.cols;
                g.batch = batch;
            },
            || unsafe { eval_q4k_row_range_batched(mat, &xins, out_ptr as *mut f32, 0, re) },
        );
    }

    pub fn gemm_batched_q6k(&self, mat: &Q6KMatrix, xs: &[f32], out: &mut [f32], batch: usize) {
        if batch <= 1 {
            if batch == 1 { self.gemv_q6k_mat(mat, xs, out); }
            return;
        }
        let _ = f16_lut();
        let mut xins = Vec::with_capacity(batch);
        for b in 0..batch {
            xins.push(Q32InputVec::build(&xs[b * mat.cols..(b + 1) * mat.cols]));
        }
        if self.n_threads == 1 || mat.rows * mat.cols * batch < 262_144 {
            unsafe { eval_q6k_row_range_batched(mat, &xins, out.as_mut_ptr(), 0, mat.rows); }
            return;
        }
        let re = mat.rows.div_ceil(self.n_threads).min(mat.rows);
        let out_ptr = out.as_mut_ptr() as usize;
        self.dispatch(
            |g| {
                g.kind = PoolJobKind::Q6KBatched;
                g.mat_ptr = mat as *const Q6KMatrix as usize;
                g.lut_ptr = xins.as_ptr() as usize;
                g.out_ptr = out_ptr;
                g.rows = mat.rows;
                g.cols = mat.cols;
                g.batch = batch;
            },
            || unsafe { eval_q6k_row_range_batched(mat, &xins, out_ptr as *mut f32, 0, re) },
        );
    }

    /// Unified single-token linear projection (`T-MAC`, `Q4_0`, `Q5_0`, `Q4_K`, `Q6_K`, or `Q8_0`).
    pub fn linear_gemv(&self, layer: &LinearLayer, x: &[f32], out: &mut [f32]) {
        match layer {
            LinearLayer::Tmac(m) => self.gemv(m, x, out),
            LinearLayer::Q4(m) => self.gemv_q4_mat(m, x, out),
            LinearLayer::Q5(m) => self.gemv_q5_mat(m, x, out),
            LinearLayer::Q2K(m) => self.gemv_q2k_mat(m, x, out),
            LinearLayer::Q3K(m) => self.gemv_q3k_mat(m, x, out),
            LinearLayer::Q4K(m) => self.gemv_q4k_mat(m, x, out),
            LinearLayer::Q5K(m) => self.gemv_q5k_mat(m, x, out),
            LinearLayer::Q6K(m) => self.gemv_q6k_mat(m, x, out),
            LinearLayer::Q8(m) => self.gemv_q8_mat(m, x, out),
            LinearLayer::Scaled(m, s) => {
                self.linear_gemv(m, x, out);
                let sc = *s;
                for v in out.iter_mut() {
                    *v *= sc;
                }
            }
        }
    }

    pub fn gemv_q4k_pair(
        &self,
        m0: &Q4KMatrix,
        m1: &Q4KMatrix,
        x: &[f32],
        o0: &mut [f32],
        o1: &mut [f32],
    ) {
        let _ = f16_lut();
        let xin = Q32InputVec::build(x);
        if self.n_threads == 1 || (m0.rows + m1.rows) * m0.cols < 262_144 {
            eval_q4k_row_range(m0, &xin, o0, 0, m0.rows);
            eval_q4k_row_range(m1, &xin, o1, 0, m1.rows);
            return;
        }
        let mats = [m0 as *const Q4KMatrix as usize, m1 as *const Q4KMatrix as usize, 0];
        let outs = [o0.as_mut_ptr() as usize, o1.as_mut_ptr() as usize, 0];
        self.dispatch(
            |g| {
                g.kind = PoolJobKind::Q4KMulti;
                g.lut_ptr = &xin as *const Q32InputVec as usize;
                g.mats = mats;
                g.outs = outs;
                g.n_mats = 2;
            },
            || {
                for (m, o) in [(m0, &mut *o0), (m1, &mut *o1)] {
                    let re = m.rows.div_ceil(self.n_threads).min(m.rows);
                    eval_q4k_row_range(m, &xin, &mut o[0..re], 0, re);
                }
            },
        );
    }

    pub fn gemv_q32_linear_multi(
        &self,
        layers: &[&LinearLayer],
        x: &[f32],
        outs: &mut [&mut [f32]],
    ) {
        let _ = f16_lut();
        let xin = Q32InputVec::build(x);
        let n_mats = layers.len();
        debug_assert!(n_mats >= 2 && n_mats <= 3 && outs.len() == n_mats);
        let total_work: usize = layers.iter().map(|l| l.rows() * l.cols()).sum();
        if self.n_threads == 1 || total_work < 262_144 {
            for k in 0..n_mats {
                eval_q32_linear_row_range(layers[k], &xin, outs[k], 0, layers[k].rows());
            }
            return;
        }
        let mut mat_ptrs = [0usize; 3];
        let mut out_ptrs = [0usize; 3];
        for k in 0..n_mats {
            mat_ptrs[k] = layers[k] as *const LinearLayer as usize;
            out_ptrs[k] = outs[k].as_mut_ptr() as usize;
        }
        self.dispatch(
            |g| {
                g.kind = PoolJobKind::Q32LinearMulti;
                g.lut_ptr = &xin as *const Q32InputVec as usize;
                g.mats = mat_ptrs;
                g.outs = out_ptrs;
                g.n_mats = n_mats;
            },
            || {
                for k in 0..n_mats {
                    let rows = layers[k].rows();
                    let re = rows.div_ceil(self.n_threads).min(rows);
                    eval_q32_linear_row_range(layers[k], &xin, &mut outs[k][0..re], 0, re);
                }
            },
        );
    }

    pub fn gemm_batched_q32_linear_multi(
        &self,
        layers: &[&LinearLayer],
        xs: &[f32],
        outs: &mut [&mut [f32]],
        batch: usize,
    ) {
        if batch == 0 {
            return;
        }
        if batch == 1 {
            self.gemv_q32_linear_multi(layers, xs, outs);
            return;
        }
        let _ = f16_lut();
        let n_mats = layers.len();
        let cols = layers[0].cols();
        let mut off = 0usize;
        while off < batch {
            let chunk = (batch - off).min(16);
            let xs_c = &xs[off * cols..(off + chunk) * cols];
            let mut xins = Vec::with_capacity(chunk);
            for b in 0..chunk {
                xins.push(Q32InputVec::build(&xs_c[b * cols..(b + 1) * cols]));
            }
            let total_work: usize = layers.iter().map(|l| l.rows() * l.cols() * chunk).sum();
            let mut mat_ptrs = [0usize; 3];
            let mut out_ptrs = [0usize; 3];
            for k in 0..n_mats {
                mat_ptrs[k] = layers[k] as *const LinearLayer as usize;
                out_ptrs[k] = unsafe { outs[k].as_mut_ptr().add(off * layers[k].rows()) } as usize;
            }
            if self.n_threads == 1 || total_work < 262_144 {
                unsafe {
                    for k in 0..n_mats {
                        eval_q32_linear_row_range_batched(
                            layers[k],
                            &xins,
                            out_ptrs[k] as *mut f32,
                            0,
                            layers[k].rows(),
                        );
                    }
                }
            } else {
                self.dispatch(
                    |g| {
                        g.kind = PoolJobKind::Q32LinearBatchedMulti;
                        g.lut_ptr = xins.as_ptr() as usize;
                        g.mats = mat_ptrs;
                        g.outs = out_ptrs;
                        g.n_mats = n_mats;
                        g.batch = chunk;
                    },
                    || unsafe {
                        for k in 0..n_mats {
                            let rows = layers[k].rows();
                            let re = rows.div_ceil(self.n_threads).min(rows);
                            eval_q32_linear_row_range_batched(
                                layers[k],
                                &xins,
                                out_ptrs[k] as *mut f32,
                                0,
                                re,
                            );
                        }
                    },
                );
            }
            off += chunk;
        }
    }

    pub fn linear_gemv_pair(
        &self,
        l0: &LinearLayer,
        l1: &LinearLayer,
        x: &[f32],
        o0: &mut [f32],
        o1: &mut [f32],
    ) {
        match (l0, l1) {
            (LinearLayer::Tmac(m0), LinearLayer::Tmac(m1)) => self.gemv_pair(m0, m1, x, o0, o1),
            (LinearLayer::Q5(m0), LinearLayer::Q5(m1)) => self.gemv_q5_pair(m0, m1, x, o0, o1),
            (LinearLayer::Q4K(m0), LinearLayer::Q4K(m1)) => self.gemv_q4k_pair(m0, m1, x, o0, o1),
            _ if is_q32_linear(l0) && is_q32_linear(l1) => {
                let mut outs: [&mut [f32]; 2] = [o0, o1];
                self.gemv_q32_linear_multi(&[l0, l1], x, &mut outs);
            }
            _ => {
                self.linear_gemv(l0, x, o0);
                self.linear_gemv(l1, x, o1);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn linear_gemv_triple(
        &self,
        l0: &LinearLayer,
        l1: &LinearLayer,
        l2: &LinearLayer,
        x: &[f32],
        o0: &mut [f32],
        o1: &mut [f32],
        o2: &mut [f32],
    ) {
        match (l0, l1, l2) {
            (LinearLayer::Tmac(m0), LinearLayer::Tmac(m1), LinearLayer::Tmac(m2)) => {
                self.gemv_triple(m0, m1, m2, x, o0, o1, o2);
            }
            (LinearLayer::Q5(m0), LinearLayer::Q5(m1), LinearLayer::Q5(m2)) => {
                self.gemv_q5_triple(m0, m1, m2, x, o0, o1, o2);
            }
            _ if is_q32_linear(l0) && is_q32_linear(l1) && is_q32_linear(l2) => {
                let mut outs: [&mut [f32]; 3] = [o0, o1, o2];
                self.gemv_q32_linear_multi(&[l0, l1, l2], x, &mut outs);
            }
            _ => {
                self.linear_gemv(l0, x, o0);
                self.linear_gemv(l1, x, o1);
                self.linear_gemv(l2, x, o2);
            }
        }
    }

    pub fn gemm_batched_q8(&self, mat: &Q8Matrix, xs: &[f32], out: &mut [f32], batch: usize) {
        let mut off = 0usize;
        while off < batch {
            let chunk = (batch - off).min(16);
            let xs_c = &xs[off * mat.cols..(off + chunk) * mat.cols];
            let out_c = &mut out[off * mat.rows..(off + chunk) * mat.rows];
            if chunk == 1 {
                self.gemv_q8_mat(mat, xs_c, out_c);
            } else {
                let mut xins = Vec::with_capacity(chunk);
                for b in 0..chunk {
                    xins.push(Q32InputVec::build(&xs_c[b * mat.cols..(b + 1) * mat.cols]));
                }
                if self.n_threads == 1 || mat.rows * mat.cols * chunk < 262_144 {
                    unsafe { eval_q8_mat_row_range_batched(mat, &xins, out_c.as_mut_ptr(), 0, mat.rows); }
                } else {
                    let re = mat.rows.div_ceil(self.n_threads).min(mat.rows);
                    let out_ptr = out_c.as_mut_ptr() as usize;
                    self.dispatch(
                        |g| {
                            g.kind = PoolJobKind::Q8MatBatched;
                            g.mat_ptr = mat as *const Q8Matrix as usize;
                            g.lut_ptr = xins.as_ptr() as usize;
                            g.out_ptr = out_ptr;
                            g.rows = mat.rows;
                            g.cols = mat.cols;
                            g.batch = chunk;
                        },
                        || unsafe { eval_q8_mat_row_range_batched(mat, &xins, out_ptr as *mut f32, 0, re) },
                    );
                }
            }
            off += chunk;
        }
    }

    pub fn gemm_batched_q2k(&self, mat: &Q2KMatrix, xs: &[f32], out: &mut [f32], batch: usize) {
        let _ = f16_lut();
        let mut off = 0usize;
        while off < batch {
            let chunk = (batch - off).min(16);
            let xs_c = &xs[off * mat.cols..(off + chunk) * mat.cols];
            let out_c = &mut out[off * mat.rows..(off + chunk) * mat.rows];
            if chunk == 1 {
                self.gemv_q2k_mat(mat, xs_c, out_c);
            } else {
                let mut xins = Vec::with_capacity(chunk);
                for b in 0..chunk {
                    xins.push(Q32InputVec::build(&xs_c[b * mat.cols..(b + 1) * mat.cols]));
                }
                if self.n_threads == 1 || mat.rows * mat.cols * chunk < 262_144 {
                    unsafe { eval_q2k_row_range_batched(mat, &xins, out_c.as_mut_ptr(), 0, mat.rows); }
                } else {
                    let re = mat.rows.div_ceil(self.n_threads).min(mat.rows);
                    let out_ptr = out_c.as_mut_ptr() as usize;
                    self.dispatch(
                        |g| {
                            g.kind = PoolJobKind::Q2KBatched;
                            g.mat_ptr = mat as *const Q2KMatrix as usize;
                            g.lut_ptr = xins.as_ptr() as usize;
                            g.out_ptr = out_ptr;
                            g.rows = mat.rows;
                            g.cols = mat.cols;
                            g.batch = chunk;
                        },
                        || unsafe { eval_q2k_row_range_batched(mat, &xins, out_ptr as *mut f32, 0, re) },
                    );
                }
            }
            off += chunk;
        }
    }

    pub fn gemm_batched_q3k(&self, mat: &Q3KMatrix, xs: &[f32], out: &mut [f32], batch: usize) {
        let _ = f16_lut();
        let mut off = 0usize;
        while off < batch {
            let chunk = (batch - off).min(16);
            let xs_c = &xs[off * mat.cols..(off + chunk) * mat.cols];
            let out_c = &mut out[off * mat.rows..(off + chunk) * mat.rows];
            if chunk == 1 {
                self.gemv_q3k_mat(mat, xs_c, out_c);
            } else {
                let mut xins = Vec::with_capacity(chunk);
                for b in 0..chunk {
                    xins.push(Q32InputVec::build(&xs_c[b * mat.cols..(b + 1) * mat.cols]));
                }
                if self.n_threads == 1 || mat.rows * mat.cols * chunk < 262_144 {
                    unsafe { eval_q3k_row_range_batched(mat, &xins, out_c.as_mut_ptr(), 0, mat.rows); }
                } else {
                    let re = mat.rows.div_ceil(self.n_threads).min(mat.rows);
                    let out_ptr = out_c.as_mut_ptr() as usize;
                    self.dispatch(
                        |g| {
                            g.kind = PoolJobKind::Q3KBatched;
                            g.mat_ptr = mat as *const Q3KMatrix as usize;
                            g.lut_ptr = xins.as_ptr() as usize;
                            g.out_ptr = out_ptr;
                            g.rows = mat.rows;
                            g.cols = mat.cols;
                            g.batch = chunk;
                        },
                        || unsafe { eval_q3k_row_range_batched(mat, &xins, out_ptr as *mut f32, 0, re) },
                    );
                }
            }
            off += chunk;
        }
    }

    /// Batched multi-core `Q8EmbeddingTable` GEMM (`out[b] = emb * xs[b]`): reads the huge `lm_head`
    /// table ONCE across all `batch` speculative-verification tokens!
    pub fn gemm_batched_q8_emb(&self, emb: &Q8EmbeddingTable, xs: &[f32], out: &mut [f32], batch: usize) {
        if batch == 0 {
            return;
        }
        let mut off = 0usize;
        while off < batch {
            let chunk = (batch - off).min(16);
            let xs_c = &xs[off * emb.cols..(off + chunk) * emb.cols];
            let out_c = &mut out[off * emb.rows..(off + chunk) * emb.rows];
            if chunk == 1 {
                self.gemv_q8(emb, xs_c, out_c);
            } else {
                let mut xins = Vec::with_capacity(chunk);
                for b in 0..chunk {
                    xins.push(Q8InputVec::build(&xs_c[b * emb.cols..(b + 1) * emb.cols], emb.blocks_per_row));
                }
                if self.n_threads == 1 || emb.rows * emb.cols * chunk < 262_144 {
                    unsafe { eval_q8_emb_row_range_batched(emb, &xins, out_c.as_mut_ptr(), 0, emb.rows); }
                } else {
                    let re = emb.rows.div_ceil(self.n_threads).min(emb.rows);
                    let out_ptr = out_c.as_mut_ptr() as usize;
                    self.dispatch(
                        |g| {
                            g.kind = PoolJobKind::Q8EmbBatched;
                            g.mat_ptr = emb as *const Q8EmbeddingTable as usize;
                            g.lut_ptr = xins.as_ptr() as usize;
                            g.out_ptr = out_ptr;
                            g.rows = emb.rows;
                            g.cols = emb.cols;
                            g.batch = chunk;
                        },
                        || unsafe { eval_q8_emb_row_range_batched(emb, &xins, out_ptr as *mut f32, 0, re) },
                    );
                }
            }
            off += chunk;
        }
    }

    pub fn gemm_batched_q4(&self, mat: &Q4Matrix, xs: &[f32], out: &mut [f32], batch: usize) {
        if batch == 0 {
            return;
        }
        let mut off = 0usize;
        while off < batch {
            let chunk = (batch - off).min(16);
            let xs_c = &xs[off * mat.cols..(off + chunk) * mat.cols];
            let out_c = &mut out[off * mat.rows..(off + chunk) * mat.rows];
            if chunk == 1 {
                self.gemv_q4_mat(mat, xs_c, out_c);
            } else {
                let mut xins = Vec::with_capacity(chunk);
                for b in 0..chunk {
                    xins.push(Q32InputVec::build(&xs_c[b * mat.cols..(b + 1) * mat.cols]));
                }
                if self.n_threads == 1 || mat.rows * mat.cols * chunk < 262_144 {
                    unsafe { eval_q4_row_range_batched(mat, &xins, out_c.as_mut_ptr(), 0, mat.rows); }
                } else {
                    let re = mat.rows.div_ceil(self.n_threads).min(mat.rows);
                    let out_ptr = out_c.as_mut_ptr() as usize;
                    self.dispatch(
                        |g| {
                            g.kind = PoolJobKind::Q4Batched;
                            g.mat_ptr = mat as *const Q4Matrix as usize;
                            g.lut_ptr = xins.as_ptr() as usize;
                            g.out_ptr = out_ptr;
                            g.rows = mat.rows;
                            g.cols = mat.cols;
                            g.batch = chunk;
                        },
                        || unsafe { eval_q4_row_range_batched(mat, &xins, out_ptr as *mut f32, 0, re) },
                    );
                }
            }
            off += chunk;
        }
    }

    pub fn gemm_batched_q5k(&self, mat: &Q5KMatrix, xs: &[f32], out: &mut [f32], batch: usize) {
        if batch == 0 {
            return;
        }
        let _ = f16_lut();
        let mut off = 0usize;
        while off < batch {
            let chunk = (batch - off).min(16);
            let xs_c = &xs[off * mat.cols..(off + chunk) * mat.cols];
            let out_c = &mut out[off * mat.rows..(off + chunk) * mat.rows];
            if chunk == 1 {
                self.gemv_q5k_mat(mat, xs_c, out_c);
            } else {
                let mut xins = Vec::with_capacity(chunk);
                for b in 0..chunk {
                    xins.push(Q32InputVec::build(&xs_c[b * mat.cols..(b + 1) * mat.cols]));
                }
                if self.n_threads == 1 || mat.rows * mat.cols * chunk < 262_144 {
                    unsafe { eval_q5k_row_range_batched(mat, &xins, out_c.as_mut_ptr(), 0, mat.rows); }
                } else {
                    let re = mat.rows.div_ceil(self.n_threads).min(mat.rows);
                    let out_ptr = out_c.as_mut_ptr() as usize;
                    self.dispatch(
                        |g| {
                            g.kind = PoolJobKind::Q5KBatched;
                            g.mat_ptr = mat as *const Q5KMatrix as usize;
                            g.lut_ptr = xins.as_ptr() as usize;
                            g.out_ptr = out_ptr;
                            g.rows = mat.rows;
                            g.cols = mat.cols;
                            g.batch = chunk;
                        },
                        || unsafe { eval_q5k_row_range_batched(mat, &xins, out_ptr as *mut f32, 0, re) },
                    );
                }
            }
            off += chunk;
        }
    }

    pub fn gemm_batched_q4k_pair(
        &self,
        m0: &Q4KMatrix,
        m1: &Q4KMatrix,
        xs: &[f32],
        o0: &mut [f32],
        o1: &mut [f32],
        batch: usize,
    ) {
        if batch <= 1 {
            if batch == 1 { self.gemv_q4k_pair(m0, m1, xs, o0, o1); }
            return;
        }
        let _ = f16_lut();
        let mut xins = Vec::with_capacity(batch);
        for b in 0..batch {
            xins.push(Q32InputVec::build(&xs[b * m0.cols..(b + 1) * m0.cols]));
        }
        if self.n_threads == 1 || (m0.rows + m1.rows) * m0.cols * batch < 262_144 {
            unsafe {
                eval_q4k_row_range_batched(m0, &xins, o0.as_mut_ptr(), 0, m0.rows);
                eval_q4k_row_range_batched(m1, &xins, o1.as_mut_ptr(), 0, m1.rows);
            }
            return;
        }
        let mats = [m0 as *const Q4KMatrix as usize, m1 as *const Q4KMatrix as usize, 0];
        let outs = [o0.as_mut_ptr() as usize, o1.as_mut_ptr() as usize, 0];
        self.dispatch(
            |g| {
                g.kind = PoolJobKind::Q4KBatchedMulti;
                g.lut_ptr = xins.as_ptr() as usize;
                g.mats = mats;
                g.outs = outs;
                g.n_mats = 2;
                g.batch = batch;
            },
            || unsafe {
                let re0 = m0.rows.div_ceil(self.n_threads).min(m0.rows);
                let re1 = m1.rows.div_ceil(self.n_threads).min(m1.rows);
                eval_q4k_row_range_batched(m0, &xins, outs[0] as *mut f32, 0, re0);
                eval_q4k_row_range_batched(m1, &xins, outs[1] as *mut f32, 0, re1);
            },
        );
    }

    pub fn gemm_batched_q5_pair(
        &self,
        m0: &Q5Matrix,
        m1: &Q5Matrix,
        xs: &[f32],
        o0: &mut [f32],
        o1: &mut [f32],
        batch: usize,
    ) {
        if batch <= 1 {
            if batch == 1 { self.gemv_q5_pair(m0, m1, xs, o0, o1); }
            return;
        }
        let mut xins = Vec::with_capacity(batch);
        for b in 0..batch {
            xins.push(Q32InputVec::build(&xs[b * m0.cols..(b + 1) * m0.cols]));
        }
        if self.n_threads == 1 || (m0.rows + m1.rows) * m0.cols * batch < 262_144 {
            unsafe {
                eval_q5_row_range_batched(m0, &xins, o0.as_mut_ptr(), 0, m0.rows);
                eval_q5_row_range_batched(m1, &xins, o1.as_mut_ptr(), 0, m1.rows);
            }
            return;
        }
        let mats = [m0 as *const Q5Matrix as usize, m1 as *const Q5Matrix as usize, 0];
        let outs = [o0.as_mut_ptr() as usize, o1.as_mut_ptr() as usize, 0];
        self.dispatch(
            |g| {
                g.kind = PoolJobKind::Q5BatchedMulti;
                g.lut_ptr = xins.as_ptr() as usize;
                g.mats = mats;
                g.outs = outs;
                g.n_mats = 2;
                g.batch = batch;
            },
            || unsafe {
                let re0 = m0.rows.div_ceil(self.n_threads).min(m0.rows);
                let re1 = m1.rows.div_ceil(self.n_threads).min(m1.rows);
                eval_q5_row_range_batched(m0, &xins, outs[0] as *mut f32, 0, re0);
                eval_q5_row_range_batched(m1, &xins, outs[1] as *mut f32, 0, re1);
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_batched_q4k_triple(
        &self,
        m0: &Q4KMatrix,
        m1: &Q4KMatrix,
        m2: &Q4KMatrix,
        xs: &[f32],
        o0: &mut [f32],
        o1: &mut [f32],
        o2: &mut [f32],
        batch: usize,
    ) {
        if batch <= 1 {
            if batch == 1 {
                self.gemv_q4k_pair(m0, m1, xs, o0, o1);
                self.gemv_q4k_mat(m2, xs, o2);
            }
            return;
        }
        let _ = f16_lut();
        let mut xins = Vec::with_capacity(batch);
        for b in 0..batch {
            xins.push(Q32InputVec::build(&xs[b * m0.cols..(b + 1) * m0.cols]));
        }
        if self.n_threads == 1 || (m0.rows + m1.rows + m2.rows) * m0.cols * batch < 262_144 {
            unsafe {
                eval_q4k_row_range_batched(m0, &xins, o0.as_mut_ptr(), 0, m0.rows);
                eval_q4k_row_range_batched(m1, &xins, o1.as_mut_ptr(), 0, m1.rows);
                eval_q4k_row_range_batched(m2, &xins, o2.as_mut_ptr(), 0, m2.rows);
            }
            return;
        }
        let mats = [
            m0 as *const Q4KMatrix as usize,
            m1 as *const Q4KMatrix as usize,
            m2 as *const Q4KMatrix as usize,
        ];
        let outs = [
            o0.as_mut_ptr() as usize,
            o1.as_mut_ptr() as usize,
            o2.as_mut_ptr() as usize,
        ];
        self.dispatch(
            |g| {
                g.kind = PoolJobKind::Q4KBatchedMulti;
                g.lut_ptr = xins.as_ptr() as usize;
                g.mats = mats;
                g.outs = outs;
                g.n_mats = 3;
                g.batch = batch;
            },
            || unsafe {
                let re0 = m0.rows.div_ceil(self.n_threads).min(m0.rows);
                let re1 = m1.rows.div_ceil(self.n_threads).min(m1.rows);
                let re2 = m2.rows.div_ceil(self.n_threads).min(m2.rows);
                eval_q4k_row_range_batched(m0, &xins, outs[0] as *mut f32, 0, re0);
                eval_q4k_row_range_batched(m1, &xins, outs[1] as *mut f32, 0, re1);
                eval_q4k_row_range_batched(m2, &xins, outs[2] as *mut f32, 0, re2);
            },
        );
    }

    pub fn linear_gemm_batched(&self, layer: &LinearLayer, xs: &[f32], out: &mut [f32], batch: usize) {
        match layer {
            LinearLayer::Tmac(m) => self.gemm_batched(m, xs, out, batch),
            LinearLayer::Q4(m) => self.gemm_batched_q4(m, xs, out, batch),
            LinearLayer::Q5(m) => self.gemm_batched_q5(m, xs, out, batch),
            LinearLayer::Q2K(m) => self.gemm_batched_q2k(m, xs, out, batch),
            LinearLayer::Q3K(m) => self.gemm_batched_q3k(m, xs, out, batch),
            LinearLayer::Q4K(m) => self.gemm_batched_q4k(m, xs, out, batch),
            LinearLayer::Q5K(m) => self.gemm_batched_q5k(m, xs, out, batch),
            LinearLayer::Q6K(m) => self.gemm_batched_q6k(m, xs, out, batch),
            LinearLayer::Q8(m) => self.gemm_batched_q8(m, xs, out, batch),
            LinearLayer::Scaled(m, s) => {
                self.linear_gemm_batched(m, xs, out, batch);
                let sc = *s;
                for v in out.iter_mut() {
                    *v *= sc;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn linear_gemm_batched_pair(
        &self,
        l0: &LinearLayer,
        l1: &LinearLayer,
        xs: &[f32],
        o0: &mut [f32],
        o1: &mut [f32],
        batch: usize,
    ) {
        match (l0, l1) {
            (LinearLayer::Tmac(m0), LinearLayer::Tmac(m1)) => self.gemm_batched_pair(m0, m1, xs, o0, o1, batch),
            _ if is_q32_linear(l0) && is_q32_linear(l1) => {
                let mut outs: [&mut [f32]; 2] = [o0, o1];
                self.gemm_batched_q32_linear_multi(&[l0, l1], xs, &mut outs, batch);
            }
            _ => {
                self.linear_gemm_batched(l0, xs, o0, batch);
                self.linear_gemm_batched(l1, xs, o1, batch);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn linear_gemm_batched_triple(
        &self,
        l0: &LinearLayer,
        l1: &LinearLayer,
        l2: &LinearLayer,
        xs: &[f32],
        o0: &mut [f32],
        o1: &mut [f32],
        o2: &mut [f32],
        batch: usize,
    ) {
        match (l0, l1, l2) {
            (LinearLayer::Tmac(m0), LinearLayer::Tmac(m1), LinearLayer::Tmac(m2)) => {
                self.gemm_batched_triple(m0, m1, m2, xs, o0, o1, o2, batch);
            }
            _ if is_q32_linear(l0) && is_q32_linear(l1) && is_q32_linear(l2) => {
                let mut outs: [&mut [f32]; 3] = [o0, o1, o2];
                self.gemm_batched_q32_linear_multi(&[l0, l1, l2], xs, &mut outs, batch);
            }
            _ => {
                self.linear_gemm_batched(l0, xs, o0, batch);
                self.linear_gemm_batched(l1, xs, o1, batch);
                self.linear_gemm_batched(l2, xs, o2, batch);
            }
        }
    }
}

impl Drop for TmacPool {
    fn drop(&mut self) {
        if !self.workers.is_empty() {
            {
                let _guard = self.dispatch_lock.lock().unwrap();
                let next_gen = self.shared.gen.0.load(Ordering::Relaxed).wrapping_add(1);
                unsafe {
                    (*self.shared.job.get()).shutdown = true;
                }
                self.shared.gen.0.store(next_gen, Ordering::SeqCst);
                let mut g = self.shared.park_lock.lock().unwrap();
                *g = next_gen;
                self.shared.park_cv.notify_all();
            }
            for h in self.workers.drain(..) {
                let _ = h.join();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::gemv_f32_dense;
    use crate::quantize::{quantize_absmean, synthetic_fp32_weights};

    #[test]
    fn tmac_simd_matches_scalar_exact_and_f32_close() {
        let w = synthetic_fp32_weights(135, 512, 0.15, 2026);
        let (tm, _) = quantize_absmean(&w, 135, 512);
        let tmac = TmacMatrix::from_ternary(&tm);
        let x = synthetic_fp32_weights(1, 512, 1.0, 999);

        // Compare SIMD kernel vs scalar LUT kernel: MUST BE BIT-EXACT!
        let lut = TmacActivationLut::build(&x, tmac.cols_padded);
        let td = &tmac.data[0..tmac.quads * TILE_ROWS];
        let mut acc_simd = [0i32; TILE_ROWS];
        let mut acc_scalar = [0i32; TILE_ROWS];
        run_tile(td, &lut.tables, 0, tmac.quads, &mut acc_simd);
        tile_kernel_scalar(td, &lut.tables, 0, tmac.quads, &mut acc_scalar);
        assert_eq!(acc_simd, acc_scalar, "SIMD T-MAC kernel must match scalar LUT bit-for-bit!");

        // Compare T-MAC (7-bit activation quant) vs exact dequantized FP32: cosine > 0.999!
        let dq = tm.dequantize_f32();
        let mut y_fp = vec![0.0f32; 135];
        let mut y_st = vec![0.0f32; 135];
        let mut y_mt = vec![0.0f32; 135];
        gemv_f32_dense(&dq, 135, 512, &x, &mut y_fp);
        gemv_tmac(&tmac, &x, &mut y_st);
        gemv_tmac_mt(&tmac, &x, &mut y_mt, 4);
        assert_eq!(y_st, y_mt);

        let mut dot = 0.0f64;
        let mut n1 = 0.0f64;
        let mut n2 = 0.0f64;
        for i in 0..135 {
            dot += (y_fp[i] as f64) * (y_st[i] as f64);
            n1 += (y_fp[i] as f64).powi(2);
            n2 += (y_st[i] as f64).powi(2);
        }
        let cos = dot / (n1.sqrt() * n2.sqrt());
        assert!(cos > 0.9995, "T-MAC cosine similarity too low: {cos}");
    }

    #[test]
    fn tmac_simd_6912_cols_no_i16_overflow_and_f16_pool_exact() {
        // 6912 cols = 1728 quads (> 27x the 64-quad i16 flush window) with saturated activations!
        let rows = 64usize;
        let cols = 6912usize;
        let trits: Vec<i8> = (0..rows * cols).map(|i| if i % 3 == 0 { 1 } else if i % 3 == 1 { -1 } else { 0 }).collect();
        let tmac = TmacMatrix::from_trits_uniform(rows, cols, 1.5, &trits);
        let x: Vec<f32> = (0..cols).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect();

        let lut = TmacActivationLut::build(&x, tmac.cols_padded);
        let td = &tmac.data[0..tmac.quads * TILE_ROWS];
        let mut acc_simd = [0i32; TILE_ROWS];
        let mut acc_scalar = [0i32; TILE_ROWS];
        run_tile(td, &lut.tables, 0, tmac.quads, &mut acc_simd);
        tile_kernel_scalar(td, &lut.tables, 0, tmac.quads, &mut acc_scalar);
        assert_eq!(acc_simd, acc_scalar, "6912-col SIMD T-MAC must match scalar bit-for-bit without i16 wrap!");

        // Verify persistent TmacPool::gemv_f16 matches single-threaded f16 dot product
        let pool = TmacPool::new(4);
        let f16_rows = 256usize;
        let f16_cols = 128usize;
        let w_f16: Vec<u16> = (0..f16_rows * f16_cols)
            .map(|i| crate::gguf::f32_to_f16(((i % 17) as f32 - 8.0) * 0.125))
            .collect();
        let xf: Vec<f32> = (0..f16_cols).map(|i| (i as f32 - 64.0) * 0.05).collect();
        let mut y_pool = vec![0.0f32; f16_rows];
        let mut y_ref = vec![0.0f32; f16_rows];
        pool.gemv_f16(&w_f16, f16_rows, f16_cols, &xf, &mut y_pool);
        eval_f16_row_range(&w_f16, f16_cols, &xf, &mut y_ref, 0, f16_rows);
        assert_eq!(y_pool, y_ref);

        // Verify SIMD F16 lm_head vs exact scalar f16_to_f32 dot product (< 1e-4 max err)
        for r in 0..f16_rows {
            let mut exact = 0.0f32;
            for c in 0..f16_cols {
                exact += f16_to_f32(w_f16[r * f16_cols + c]) * xf[c];
            }
            assert!((y_pool[r] - exact).abs() < 1e-3, "SIMD F16 mismatch at row {r}: {} vs {exact}", y_pool[r]);
        }

        // Verify Q8EmbeddingTable + TmacPool::gemv_q8 cosine parity > 0.9995
        let q8 = Q8EmbeddingTable::from_f16_bits(&w_f16, f16_rows, f16_cols);
        let mut y_q8 = vec![0.0f32; f16_rows];
        pool.gemv_q8(&q8, &xf, &mut y_q8);
        let mut dot = 0.0f64;
        let mut n1 = 0.0f64;
        let mut n2 = 0.0f64;
        for i in 0..f16_rows {
            dot += (y_pool[i] as f64) * (y_q8[i] as f64);
            n1 += (y_pool[i] as f64).powi(2);
            n2 += (y_q8[i] as f64).powi(2);
        }
        let cos = dot / (n1.sqrt() * n2.sqrt());
        assert!(cos > 0.9995, "Q8 lm_head cosine similarity too low: {cos}");
    }

    #[test]
    fn fused_qkv_gate_up_exact_and_q4_q8_linear_layers_accurate() {
        let rows_q = 256usize;
        let rows_kv = 128usize;
        let cols = 512usize;
        let (tm_q, _) = quantize_absmean(&synthetic_fp32_weights(rows_q, cols, 0.12, 11), rows_q, cols);
        let (tm_k, _) = quantize_absmean(&synthetic_fp32_weights(rows_kv, cols, 0.12, 12), rows_kv, cols);
        let (tm_v, _) = quantize_absmean(&synthetic_fp32_weights(rows_kv, cols, 0.12, 13), rows_kv, cols);
        let mq = TmacMatrix::from_ternary(&tm_q);
        let mk = TmacMatrix::from_ternary(&tm_k);
        let mv = TmacMatrix::from_ternary(&tm_v);
        let pool = TmacPool::new(4);

        // Single-token fused triple vs individual gemv: MUST BE BIT-EXACT!
        let x = synthetic_fp32_weights(1, cols, 1.0, 99);
        let (mut q1, mut k1, mut v1) = (vec![0.0; rows_q], vec![0.0; rows_kv], vec![0.0; rows_kv]);
        let (mut q2, mut k2, mut v2) = (vec![0.0; rows_q], vec![0.0; rows_kv], vec![0.0; rows_kv]);
        pool.gemv(&mq, &x, &mut q1);
        pool.gemv(&mk, &x, &mut k1);
        pool.gemv(&mv, &x, &mut v1);
        pool.gemv_triple(&mq, &mk, &mv, &x, &mut q2, &mut k2, &mut v2);
        assert_eq!(q1, q2);
        assert_eq!(k1, k2);
        assert_eq!(v1, v2);

        // Batched fused triple vs individual gemv: MUST BE BIT-EXACT!
        let batch = 4usize;
        let xs = synthetic_fp32_weights(batch, cols, 1.0, 123);
        let (mut bq, mut bk, mut bv) = (
            vec![0.0; batch * rows_q],
            vec![0.0; batch * rows_kv],
            vec![0.0; batch * rows_kv],
        );
        pool.gemm_batched_triple(&mq, &mk, &mv, &xs, &mut bq, &mut bk, &mut bv, batch);
        for b in 0..batch {
            let xb = &xs[b * cols..(b + 1) * cols];
            pool.gemv(&mq, xb, &mut q1);
            pool.gemv(&mk, xb, &mut k1);
            pool.gemv(&mv, xb, &mut v1);
            assert_eq!(&bq[b * rows_q..(b + 1) * rows_q], &q1[..]);
            assert_eq!(&bk[b * rows_kv..(b + 1) * rows_kv], &k1[..]);
            assert_eq!(&bv[b * rows_kv..(b + 1) * rows_kv], &v1[..]);
        }

        // Q4_0 and Q8_0 universal linear layers vs exact FP32 GEMV
        let w_f32 = synthetic_fp32_weights(rows_q, cols, 0.25, 777);
        let mut y_fp = vec![0.0f32; rows_q];
        gemv_f32_dense(&w_f32, rows_q, cols, &x, &mut y_fp);

        let q4_raw = crate::gguf::quantize_row_q4_0(&w_f32);
        let q4_mat = Q4Matrix::from_q4_0_bytes(&q4_raw, rows_q, cols);
        let mut y_q4 = vec![0.0f32; rows_q];
        pool.gemv_q4_mat(&q4_mat, &x, &mut y_q4);

        let q5_raw = crate::gguf::quantize_row_q5_0(&w_f32);
        let q5_mat = Q5Matrix::from_q5_0_bytes(&q5_raw, rows_q, cols);
        let mut y_q5 = vec![0.0f32; rows_q];
        pool.gemv_q5_mat(&q5_mat, &x, &mut y_q5);

        let q8_raw = crate::gguf::quantize_row_q8_0(&w_f32);
        let q8_mat = Q8Matrix::from_q8_0_bytes(&q8_raw, rows_q, cols);
        let mut y_q8 = vec![0.0f32; rows_q];
        pool.gemv_q8_mat(&q8_mat, &x, &mut y_q8);

        let q4k_raw = crate::gguf::quantize_row_q4_k(&w_f32);
        let q4k_mat = Q4KMatrix::from_q4_k_bytes(&q4k_raw, rows_q, cols);
        let mut y_q4k = vec![0.0f32; rows_q];
        pool.gemv_q4k_mat(&q4k_mat, &x, &mut y_q4k);

        let q6k_raw = crate::gguf::quantize_row_q6_k(&w_f32);
        let q6k_mat = Q6KMatrix::from_q6_k_bytes(&q6k_raw, rows_q, cols);
        let mut y_q6k = vec![0.0f32; rows_q];
        pool.gemv_q6k_mat(&q6k_mat, &x, &mut y_q6k);

        // Verify batched Q5_0, Q4_K, Q6_K GEMM matches single-token GEMV within float summation tolerance!
        let mut b_q5 = vec![0.0f32; batch * rows_q];
        let mut b_q4k = vec![0.0f32; batch * rows_q];
        let mut b_q6k = vec![0.0f32; batch * rows_q];
        pool.gemm_batched_q5(&q5_mat, &xs, &mut b_q5, batch);
        pool.gemm_batched_q4k(&q4k_mat, &xs, &mut b_q4k, batch);
        pool.gemm_batched_q6k(&q6k_mat, &xs, &mut b_q6k, batch);
        let mut s_chk = vec![0.0f32; rows_q];
        let assert_close = |a: &[f32], b: &[f32], label: &str| {
            for (idx, (&u, &v)) in a.iter().zip(b.iter()).enumerate() {
                assert!((u - v).abs() < 1e-4, "{label} mismatch at {idx}: {u} vs {v}");
            }
        };
        for b in 0..batch {
            let xb = &xs[b * cols..(b + 1) * cols];
            pool.gemv_q5_mat(&q5_mat, xb, &mut s_chk);
            assert_close(&b_q5[b * rows_q..(b + 1) * rows_q], &s_chk, "batched Q5_0");
            pool.gemv_q4k_mat(&q4k_mat, xb, &mut s_chk);
            assert_close(&b_q4k[b * rows_q..(b + 1) * rows_q], &s_chk, "batched Q4_K");
            pool.gemv_q6k_mat(&q6k_mat, xb, &mut s_chk);
            assert_close(&b_q6k[b * rows_q..(b + 1) * rows_q], &s_chk, "batched Q6_K");
        }

        let cos = |a: &[f32], b: &[f32]| {
            let mut d = 0.0f64; let mut n1 = 0.0f64; let mut n2 = 0.0f64;
            for (u, v) in a.iter().zip(b.iter()) { d += (*u as f64)*(*v as f64); n1 += (*u as f64).powi(2); n2 += (*v as f64).powi(2); }
            d / (n1.sqrt() * n2.sqrt())
        };
        assert!(cos(&y_fp, &y_q4) > 0.99, "Q4_0 GEMV cosine too low: {}", cos(&y_fp, &y_q4));
        assert!(cos(&y_fp, &y_q5) > 0.998, "Q5_0 GEMV cosine too low: {}", cos(&y_fp, &y_q5));
        assert!(cos(&y_fp, &y_q4k) > 0.996, "Q4_K GEMV cosine too low: {}", cos(&y_fp, &y_q4k));
        assert!(cos(&y_fp, &y_q6k) > 0.9995, "Q6_K GEMV cosine too low: {}", cos(&y_fp, &y_q6k));
        assert!(cos(&y_fp, &y_q8) > 0.9995, "Q8_0 GEMV cosine too low: {}", cos(&y_fp, &y_q8));
    }

    #[test]
    fn export_q8_32_matches_all_six_quant_formats() {
        let rows = 64usize;
        let cols = 512usize;
        let x = synthetic_fp32_weights(1, cols, 1.0, 4242);
        let w_f32 = synthetic_fp32_weights(rows, cols, 0.2, 1337);
        let (tm, _) = quantize_absmean(&w_f32, rows, cols);

        let eval_q8_32 = |qs: &[u32], scales: &[f32], n_rows: usize, c_pad: usize| -> Vec<f32> {
            let bpr = c_pad / 32;
            let mut out = vec![0.0f32; n_rows];
            for r in 0..n_rows {
                let mut sum = 0.0f32;
                for b in 0..bpr {
                    let sc = scales[r * bpr + b];
                    let w_base = (r * bpr + b) * 8;
                    let mut bsum = 0.0f32;
                    for w in 0..8 {
                        let word = qs[w_base + w];
                        let q0 = ((word as i32) << 24) >> 24;
                        let q1 = ((word as i32) << 16) >> 24;
                        let q2 = ((word as i32) << 8) >> 24;
                        let q3 = (word as i32) >> 24;
                        let c0 = b * 32 + w * 4;
                        bsum += (q0 as f32) * x[c0]
                            + (q1 as f32) * x[c0 + 1]
                            + (q2 as f32) * x[c0 + 2]
                            + (q3 as f32) * x[c0 + 3];
                    }
                    sum += bsum * sc;
                }
                out[r] = sum;
            }
            out
        };
        let cos = |a: &[f32], b: &[f32]| -> f64 {
            let (mut d, mut n1, mut n2) = (0.0f64, 0.0f64, 0.0f64);
            for (u, v) in a.iter().zip(b.iter()) {
                d += (*u as f64) * (*v as f64);
                n1 += (*u as f64).powi(2);
                n2 += (*v as f64).powi(2);
            }
            d / (n1.sqrt() * n2.sqrt())
        };

        let pool = TmacPool::new(2);
        let layers: [(&str, LinearLayer); 9] = [
            ("Tmac", LinearLayer::Tmac(TmacMatrix::from_ternary(&tm))),
            ("Q4_0", LinearLayer::Q4(Q4Matrix::from_q4_0_bytes(&crate::gguf::quantize_row_q4_0(&w_f32), rows, cols))),
            ("Q5_0", LinearLayer::Q5(Q5Matrix::from_q5_0_bytes(&crate::gguf::quantize_row_q5_0(&w_f32), rows, cols))),
            ("Q2_K", LinearLayer::Q2K(Q2KMatrix::from_q2_k_bytes(&crate::gguf::quantize_row_q2_k(&w_f32), rows, cols))),
            ("Q3_K", LinearLayer::Q3K(Q3KMatrix::from_q3_k_bytes(&crate::gguf::quantize_row_q3_k(&w_f32), rows, cols))),
            ("Q4_K", LinearLayer::Q4K(Q4KMatrix::from_q4_k_bytes(&crate::gguf::quantize_row_q4_k(&w_f32), rows, cols))),
            ("Q5_K", LinearLayer::Q5K(Q5KMatrix::from_q5_k_bytes(&crate::gguf::quantize_row_q5_k(&w_f32), rows, cols))),
            ("Q6_K", LinearLayer::Q6K(Q6KMatrix::from_q6_k_bytes(&crate::gguf::quantize_row_q6_k(&w_f32), rows, cols))),
            ("Q8_0", LinearLayer::Q8(Q8Matrix::from_q8_0_bytes(&crate::gguf::quantize_row_q8_0(&w_f32), rows, cols))),
        ];
        let mut qs = Vec::new();
        let mut scales = Vec::new();
        for (name, layer) in &layers {
            let mut y_cpu = vec![0.0f32; rows];
            pool.linear_gemv(layer, &x, &mut y_cpu);
            let (nr, cp) = layer.export_q8_32_range(0, rows, &mut qs, &mut scales);
            assert_eq!((nr, cp), (rows, cols));
            let y_gpu = eval_q8_32(&qs, &scales, nr, cp);
            let c = cos(&y_cpu, &y_gpu);
            assert!(c > 0.9995, "Q8_32 GPU export parity failed for {name}: cos={c}");

            // Also verify Q4_32 (0.625 B/weight, 1.80x smaller VRAM, full f32 scale) GPU parity!
            let mut q4_qs = Vec::new();
            let mut q4_scales = Vec::new();
            convert_q8_32_to_q4_32(&qs, &scales, &mut q4_qs, &mut q4_scales);
            let bpr = cp / 32;
            let mut y_q4 = vec![0.0f32; nr];
            for r in 0..nr {
                let mut acc = 0.0f32;
                for b in 0..bpr {
                    let sc = q4_scales[r * bpr + b];
                    for wi in 0..4 {
                        let word = q4_qs[(r * bpr + b) * 4 + wi];
                        for k in 0..8 {
                            let q = (((word >> (k * 4)) & 15) as i32 - 8) as f32;
                            acc += (q * sc) * x[b * 32 + wi * 8 + k];
                        }
                    }
                }
                y_q4[r] = acc;
            }
            let c4 = cos(&y_cpu, &y_q4);
            assert!(c4 > 0.992, "Q4_32 GPU export parity failed for {name}: cos={c4}");
        }
        // Verify chunked row export (e.g. split lm_head halves) matches full export
        let f16_w: Vec<u16> = w_f32.iter().map(|&v| crate::gguf::f32_to_f16(v)).collect();
        let q8_emb = Q8EmbeddingTable::from_f16_bits(&f16_w, rows, cols);
        let mut y_emb = vec![0.0f32; rows];
        pool.gemv_q8(&q8_emb, &x, &mut y_emb);
        let (nr1, cp1) = q8_emb.export_q8_32_range(0, 32, &mut qs, &mut scales);
        let y_g1 = eval_q8_32(&qs, &scales, nr1, cp1);
        let (nr2, cp2) = q8_emb.export_q8_32_range(32, 64, &mut qs, &mut scales);
        let y_g2 = eval_q8_32(&qs, &scales, nr2, cp2);
        let y_cat: Vec<f32> = y_g1.into_iter().chain(y_g2).collect();
        assert!(cos(&y_emb, &y_cat) > 0.9998, "Chunked Q8EmbeddingTable export mismatch");

        // Verify LinearLayer::Scaled (1bitLLM bitnet_b1_58-large `.scale` tensors) matches exact scale across CPU, batched GEMM & GPU export!
        let scale = 0.05217f32;
        let base_q4k = LinearLayer::Q4K(Q4KMatrix::from_q4_k_bytes(&crate::gguf::quantize_row_q4_k(&w_f32), rows, cols));
        let scaled = LinearLayer::Scaled(Box::new(base_q4k.clone()), scale);
        let mut y_base = vec![0.0f32; rows];
        let mut y_scaled = vec![0.0f32; rows];
        pool.linear_gemv(&base_q4k, &x, &mut y_base);
        pool.linear_gemv(&scaled, &x, &mut y_scaled);
        for r in 0..rows {
            assert!((y_scaled[r] - y_base[r] * scale).abs() < 1e-5, "Scaled gemv mismatch at {r}");
        }
        let mut y_batch = vec![0.0f32; rows * 2];
        let xs2: Vec<f32> = x.iter().chain(x.iter()).copied().collect();
        pool.linear_gemm_batched(&scaled, &xs2, &mut y_batch, 2);
        for r in 0..rows {
            assert!((y_batch[r] - y_scaled[r]).abs() < 1e-4, "Scaled batched mismatch at {r}");
        }
        let (nrs, cps) = scaled.export_q8_32_range(0, rows, &mut qs, &mut scales);
        let y_gpu_s = eval_q8_32(&qs, &scales, nrs, cps);
        assert!(cos(&y_gpu_s, &y_scaled) > 0.9995, "Scaled GPU export cosine mismatch");
        let n_gpu: f32 = y_gpu_s.iter().map(|v| v * v).sum::<f32>().sqrt();
        let n_cpu: f32 = y_scaled.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(((n_gpu / n_cpu) - 1.0).abs() < 0.01, "Scaled GPU export norm mismatch: {n_gpu} vs {n_cpu}");
    }
}
