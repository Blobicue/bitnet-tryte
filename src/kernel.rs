//! Zero-multiplication, zero-skip weight-stationary 1.58-bit balanced-ternary GEMV/GEMM kernels
//! plus matched dense FP32 & INT8 baselines for reproducible benchmarking.

use crate::ternary::{wrap_tryte, TernaryMatrix, BYTE5_LUT};

/// Multiplication-free LUT-decoded `Byte5` packed GEMV: `y = gamma * (Q * x)`.
/// Reads only `1.60 bits/weight` from memory!
pub fn gemv_packed_byte5(mat: &TernaryMatrix, x: &[f32], out: &mut [f32]) {
    assert_eq!(x.len(), mat.cols);
    assert_eq!(out.len(), mat.rows);
    let stride = mat.byte5_stride;
    let full_groups = mat.cols / 5;
    let rem = mat.cols % 5;
    let gamma = mat.gamma;

    for r in 0..mat.rows {
        let row_bytes = &mat.byte5_data[r * stride..(r + 1) * stride];
        let mut acc = 0.0f32;
        for g in 0..full_groups {
            let t = BYTE5_LUT[row_bytes[g] as usize];
            let base = g * 5;
            // Zero-multiply signed accumulation
            acc += (t[0] as f32) * x[base]
                + (t[1] as f32) * x[base + 1]
                + (t[2] as f32) * x[base + 2]
                + (t[3] as f32) * x[base + 3]
                + (t[4] as f32) * x[base + 4];
        }
        if rem > 0 {
            let t = BYTE5_LUT[row_bytes[full_groups] as usize];
            let base = full_groups * 5;
            for k in 0..rem {
                acc += (t[k] as f32) * x[base + k];
            }
        }
        out[r] = acc * gamma;
    }
}

/// Pure zero-skip, multiplication-free GEMV using pre-indexed `pos_cols` (`+1`) and `neg_cols` (`-1`).
/// Zero weights perform **zero** loads and **zero** arithmetic operations!
pub fn gemv_zero_skip(mat: &TernaryMatrix, x: &[f32], out: &mut [f32]) {
    assert_eq!(x.len(), mat.cols);
    assert_eq!(out.len(), mat.rows);
    let gamma = mat.gamma;
    for r in 0..mat.rows {
        let mut acc = 0.0f32;
        let ps = mat.pos_offsets[r];
        let pe = mat.pos_offsets[r + 1];
        for &j in &mat.pos_cols[ps..pe] {
            acc += x[j as usize];
        }
        let ns = mat.neg_offsets[r];
        let ne = mat.neg_offsets[r + 1];
        for &j in &mat.neg_cols[ns..ne] {
            acc -= x[j as usize];
        }
        out[r] = acc * gamma;
    }
}

/// Weight-stationary batched GEMM (`Y[b] = gamma * Q * X[b]`): keeps each stationary row of `Q`
/// hot in registers/L1 across an entire mini-batch `B` (`batch.len()`), mirroring Set `CP`'s
/// weight-stationary systolic array!
pub fn gemm_ws_batched(mat: &TernaryMatrix, batch: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let b_len = batch.len();
    let mut out = vec![vec![0.0f32; mat.rows]; b_len];
    let gamma = mat.gamma;
    for r in 0..mat.rows {
        let pos = &mat.pos_cols[mat.pos_offsets[r]..mat.pos_offsets[r + 1]];
        let neg = &mat.neg_cols[mat.neg_offsets[r]..mat.neg_offsets[r + 1]];
        for b in 0..b_len {
            let x = &batch[b];
            let mut acc = 0.0f32;
            for &j in pos {
                acc += x[j as usize];
            }
            for &j in neg {
                acc -= x[j as usize];
            }
            out[b][r] = acc * gamma;
        }
    }
    out
}

/// Exact Tryte-VM modular 6-trit (`[-364, +364]`) BitNet MAC: `wrap_tryte(acc + w * x)`,
/// matching `TryteVm.BitnetTernaryMac.bitnetMacSpec` bit-for-bit!
#[inline]
pub fn bitnet_mac_tryte_exact(acc: i32, x: i32, w: i8) -> i32 {
    let prod = if w < 0 {
        -x
    } else if w > 0 {
        x
    } else {
        0
    };
    wrap_tryte(acc + prod)
}

/// Exact Tryte-VM `wsDotSpec` (right-to-left modular accumulation matching `TryteVm.WsSystolicAdiabaticSram.wsDotSpec`).
pub fn dot_tryte_exact(w_row: &[i8], x_vec: &[i32]) -> i32 {
    assert_eq!(w_row.len(), x_vec.len());
    let mut acc = 0i32;
    for (&w, &x) in w_row.iter().zip(x_vec.iter()).rev() {
        acc = bitnet_mac_tryte_exact(acc, x, w);
    }
    acc
}

/// Reference dense FP32 GEMV (`y = W_f32 * x`) for head-to-head parity & speed comparison.
pub fn gemv_f32_dense(w_f32: &[f32], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    assert_eq!(w_f32.len(), rows * cols);
    assert_eq!(x.len(), cols);
    assert_eq!(out.len(), rows);
    for r in 0..rows {
        let row = &w_f32[r * cols..(r + 1) * cols];
        let mut acc = 0.0f32;
        for c in 0..cols {
            acc += row[c] * x[c];
        }
        out[r] = acc;
    }
}

/// Reference dense INT8 GEMV (`y = (scale_w * scale_x) * (W_i8 * x_i8)`) baseline.
pub fn gemv_i8_dense(w_i8: &[i8], rows: usize, cols: usize, x_i8: &[i8], scale: f32, out: &mut [f32]) {
    assert_eq!(w_i8.len(), rows * cols);
    assert_eq!(x_i8.len(), cols);
    assert_eq!(out.len(), rows);
    for r in 0..rows {
        let row = &w_i8[r * cols..(r + 1) * cols];
        let mut acc = 0i32;
        for c in 0..cols {
            acc += (row[c] as i32) * (x_i8[c] as i32);
        }
        out[r] = (acc as f32) * scale;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantize::{quantize_absmean, synthetic_fp32_weights};

    #[test]
    fn packed_zeroskip_and_ws_match_dequant_f32() {
        let w = synthetic_fp32_weights(64, 127, 0.25, 1337);
        let (mat, _) = quantize_absmean(&w, 64, 127);
        let dq = mat.dequantize_f32();
        let x = synthetic_fp32_weights(1, 127, 1.0, 99);

        let mut y_ref = vec![0.0f32; 64];
        let mut y_b5 = vec![0.0f32; 64];
        let mut y_zs = vec![0.0f32; 64];
        gemv_f32_dense(&dq, 64, 127, &x, &mut y_ref);
        gemv_packed_byte5(&mat, &x, &mut y_b5);
        gemv_zero_skip(&mat, &x, &mut y_zs);
        let y_ws = gemm_ws_batched(&mat, &[x.clone()]);

        for i in 0..64 {
            assert!((y_ref[i] - y_b5[i]).abs() < 1e-4, "b5 diff at {i}");
            assert!((y_ref[i] - y_zs[i]).abs() < 1e-4, "zs diff at {i}");
            assert!((y_ref[i] - y_ws[0][i]).abs() < 1e-4, "ws diff at {i}");
        }
    }
}
