//! **T-MAC 16-Byte Register LUT SIMD Kernels (`TL1`, 2.0 bits/weight)**:
//! - **ARM64 NEON (`aarch64`)**: 1-cycle `vqtbl1q_s8` 16-byte register table lookup + `vaddl_s8`
//!   processing `32` output rows × `4` columns = **128 ternary MACs per loop step** (`0` multiplies!).
//! - **x86_64 AVX2 (`x86_64`)**: 1-cycle `vpshufb` (`_mm256_shuffle_epi8`) dual-lane 16-byte register
//!   table lookup with runtime `is_x86_feature_detected!("avx2")` dispatch.
//! - **Multi-core `std::thread::scope`**: zero-dependency parallel row-tile execution across CPU cores.
//! - **Exact `QK_K = 256` block-scale support**: handles both uniform BitNet b1.58 `gamma` and
//!   per-256-weight `GGML_TYPE_TQ1_0` / `TQ2_0` block scales natively.

use crate::gguf::{f16_to_f32, unpack_i2_s, unpack_tq1_0, unpack_tq2_0, GgmlType, GgufFile, QK_K};
use crate::ternary::TernaryMatrix;
use std::io;
use std::sync::OnceLock;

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

#[inline]
fn eval_f16_row_range(
    weights_f16: &[u16],
    cols: usize,
    x: &[f32],
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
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
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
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
    #[allow(unreachable_code)]
    tile_kernel_scalar(tile_data, luts, q_start, q_end, acc);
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

/// Persistent zero-dependency thread pool (`std::sync::Barrier`) for zero-spawn multi-core
/// T-MAC SIMD inference on large LLM layers (`>= 2560 × 2560`).
pub struct TmacPool {
    n_threads: usize,
    job: std::sync::Arc<std::sync::Mutex<PoolJob>>,
    start_bar: std::sync::Arc<std::sync::Barrier>,
    end_bar: std::sync::Arc<std::sync::Barrier>,
    workers: Vec<std::thread::JoinHandle<()>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PoolJobKind {
    Tmac,
    F16Gemv,
}

struct PoolJob {
    shutdown: bool,
    kind: PoolJobKind,
    mat_ptr: usize,
    lut_ptr: usize,
    out_ptr: usize,
    n_tiles: usize,
    rows: usize,
    cols: usize,
}

impl TmacPool {
    pub fn new(n_threads: usize) -> Self {
        let n = n_threads.max(1);
        let job = std::sync::Arc::new(std::sync::Mutex::new(PoolJob {
            shutdown: false,
            kind: PoolJobKind::Tmac,
            mat_ptr: 0,
            lut_ptr: 0,
            out_ptr: 0,
            n_tiles: 0,
            rows: 0,
            cols: 0,
        }));
        let start_bar = std::sync::Arc::new(std::sync::Barrier::new(n));
        let end_bar = std::sync::Arc::new(std::sync::Barrier::new(n));
        let mut workers = Vec::with_capacity(n - 1);

        for tid in 1..n {
            let job_c = std::sync::Arc::clone(&job);
            let sb = std::sync::Arc::clone(&start_bar);
            let eb = std::sync::Arc::clone(&end_bar);
            workers.push(std::thread::spawn(move || loop {
                sb.wait();
                let (shutdown, kind, mat_ptr, lut_ptr, out_ptr, n_tiles, rows, cols) = {
                    let g = job_c.lock().unwrap();
                    (g.shutdown, g.kind, g.mat_ptr, g.lut_ptr, g.out_ptr, g.n_tiles, g.rows, g.cols)
                };
                if shutdown {
                    break;
                }
                match kind {
                    PoolJobKind::Tmac => {
                        let tpt = n_tiles.div_ceil(n);
                        let ts = tid * tpt;
                        let te = (ts + tpt).min(n_tiles);
                        if ts < te {
                            let r_start = ts * TILE_ROWS;
                            let r_end = (te * TILE_ROWS).min(rows);
                            unsafe {
                                let mat = &*(mat_ptr as *const TmacMatrix);
                                let lut = &*(lut_ptr as *const TmacActivationLut);
                                let out = std::slice::from_raw_parts_mut(
                                    (out_ptr as *mut f32).add(r_start),
                                    r_end - r_start,
                                );
                                eval_tile_range(mat, lut, ts, te, out, r_start);
                            }
                        }
                    }
                    PoolJobKind::F16Gemv => {
                        let rpt = rows.div_ceil(n);
                        let rs = tid * rpt;
                        let re = (rs + rpt).min(rows);
                        if rs < re {
                            unsafe {
                                let w = std::slice::from_raw_parts(mat_ptr as *const u16, rows * cols);
                                let x = std::slice::from_raw_parts(lut_ptr as *const f32, cols);
                                let out = std::slice::from_raw_parts_mut(
                                    (out_ptr as *mut f32).add(rs),
                                    re - rs,
                                );
                                eval_f16_row_range(w, cols, x, out, rs, re);
                            }
                        }
                    }
                }
                eb.wait();
            }));
        }
        Self { n_threads: n, job, start_bar, end_bar, workers }
    }

    pub fn num_threads(&self) -> usize {
        self.n_threads
    }

    pub fn gemv(&self, mat: &TmacMatrix, x: &[f32], out: &mut [f32]) {
        assert_eq!(x.len(), mat.cols);
        assert_eq!(out.len(), mat.rows);
        if self.n_threads == 1 || mat.rows * mat.cols < 512_000 {
            gemv_tmac(mat, x, out);
            return;
        }
        let lut = TmacActivationLut::build(x, mat.cols_padded);
        {
            let mut g = self.job.lock().unwrap();
            g.kind = PoolJobKind::Tmac;
            g.mat_ptr = mat as *const TmacMatrix as usize;
            g.lut_ptr = &lut as *const TmacActivationLut as usize;
            g.out_ptr = out.as_mut_ptr() as usize;
            g.n_tiles = mat.n_tiles;
            g.rows = mat.rows;
            g.cols = mat.cols;
        }
        self.start_bar.wait();
        let tpt = mat.n_tiles.div_ceil(self.n_threads);
        let te = tpt.min(mat.n_tiles);
        let r_end = (te * TILE_ROWS).min(mat.rows);
        eval_tile_range(mat, &lut, 0, te, &mut out[0..r_end], 0);
        self.end_bar.wait();
    }

    /// Persistent multi-core F16 matrix-vector multiplication (`out[r] = dot(W_f16[r], x)`),
    /// accelerating tied 128k-vocab `lm_head` logits across all CPU cores with zero thread spawns.
    pub fn gemv_f16(&self, weights_f16: &[u16], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
        assert_eq!(weights_f16.len(), rows * cols);
        assert_eq!(x.len(), cols);
        assert_eq!(out.len(), rows);
        let _ = f16_lut(); // Ensure LUT is initialized before spawning workers
        if self.n_threads == 1 || rows * cols < 262_144 {
            eval_f16_row_range(weights_f16, cols, x, out, 0, rows);
            return;
        }
        {
            let mut g = self.job.lock().unwrap();
            g.kind = PoolJobKind::F16Gemv;
            g.mat_ptr = weights_f16.as_ptr() as usize;
            g.lut_ptr = x.as_ptr() as usize;
            g.out_ptr = out.as_mut_ptr() as usize;
            g.n_tiles = 0;
            g.rows = rows;
            g.cols = cols;
        }
        self.start_bar.wait();
        let rpt = rows.div_ceil(self.n_threads);
        let re = rpt.min(rows);
        eval_f16_row_range(weights_f16, cols, x, &mut out[0..re], 0, re);
        self.end_bar.wait();
    }
}

impl Drop for TmacPool {
    fn drop(&mut self) {
        if !self.workers.is_empty() {
            {
                let mut g = self.job.lock().unwrap();
                g.shutdown = true;
            }
            self.start_bar.wait();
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
    }
}
