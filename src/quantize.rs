//! BitNet b1.58 absmean quantizer and `.tryt` binary tensor serializer/inspector.

use crate::ternary::{PackLayout, TernaryMatrix};
use std::fs::File;
use std::io::{self, Read, Write};
use std::path::Path;

pub const TRYT_MAGIC: &[u8; 8] = b"TRYT158\0";
pub const TRYT_VERSION: u32 = 1;

/// Quality & compression telemetry from BitNet b1.58 absmean quantization.
#[derive(Debug, Clone)]
pub struct QuantReport {
    pub rows: usize,
    pub cols: usize,
    pub gamma: f32,
    pub zero_count: usize,
    pub sparsity: f64,
    pub rmse: f64,
    pub cosine_sim: f64,
    pub fp32_bytes: usize,
    pub byte5_bytes: usize,
    pub tryte6_words: usize,
    pub compression_vs_f32: f64,
}

/// Quantize a dense row-major FP32 matrix `W` via BitNet b1.58 absmean scaling:
/// `gamma = mean(|W|)`, `Q_ij = RoundClip(W_ij / (gamma + 1e-8), -1, 1)`.
pub fn quantize_absmean(weights: &[f32], rows: usize, cols: usize) -> (TernaryMatrix, QuantReport) {
    assert_eq!(weights.len(), rows * cols, "weight length mismatch");
    let n = weights.len();
    let abs_sum: f64 = weights.iter().map(|&w| (w as f64).abs()).sum();
    let gamma = if n > 0 { (abs_sum / n as f64) as f32 } else { 0.0 };
    let inv = 1.0f32 / (gamma + 1e-8);

    let mut trits = Vec::with_capacity(n);
    let mut sq_err = 0.0f64;
    let mut dot = 0.0f64;
    let mut norm_w = 0.0f64;
    let mut norm_q = 0.0f64;

    for &w in weights {
        let q = (w * inv).round().clamp(-1.0, 1.0) as i8;
        trits.push(q);
        let dq = (q as f64) * (gamma as f64);
        let wf = w as f64;
        let diff = wf - dq;
        sq_err += diff * diff;
        dot += wf * dq;
        norm_w += wf * wf;
        norm_q += dq * dq;
    }

    let mat = TernaryMatrix::from_trits(rows, cols, gamma, &trits);
    let rmse = if n > 0 { (sq_err / n as f64).sqrt() } else { 0.0 };
    let cosine_sim = if norm_w > 0.0 && norm_q > 0.0 {
        dot / (norm_w.sqrt() * norm_q.sqrt())
    } else {
        1.0
    };
    let report = QuantReport {
        rows,
        cols,
        gamma,
        zero_count: mat.zero_count,
        sparsity: mat.sparsity(),
        rmse,
        cosine_sim,
        fp32_bytes: n * 4,
        byte5_bytes: mat.byte5_data.len(),
        tryte6_words: mat.tryte6_data.len(),
        compression_vs_f32: mat.compression_ratio_vs_f32(),
    };
    (mat, report)
}

/// Deterministic XorShift64* PRNG for reproducible synthetic weight generation and benchmarks.
pub struct Rng64(u64);

impl Rng64 {
    pub fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed })
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform `f32` in `(0, 1)`.
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        let u = (self.next_u64() >> 40) as u32;
        (u as f32 + 0.5) / ((1u32 << 24) as f32)
    }

    /// Approximate standard normal via Box-Muller transform.
    pub fn next_normal(&mut self) -> f32 {
        let u1 = self.next_f32().max(1e-7);
        let u2 = self.next_f32();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f32::consts::PI * u2;
        r * theta.cos()
    }
}

/// Generate a realistic Gaussian FP32 weight matrix (`N(0, sigma^2)`).
pub fn synthetic_fp32_weights(rows: usize, cols: usize, sigma: f32, seed: u64) -> Vec<f32> {
    let mut rng = Rng64::new(seed);
    (0..rows * cols).map(|_| rng.next_normal() * sigma).collect()
}

fn fnv1a_32(bytes: &[u8]) -> u32 {
    let mut h: u32 = 0x811C_9DC5;
    for &b in bytes {
        h ^= b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

/// Save a `TernaryMatrix` to a compact self-checksummed `.tryt` file (`Byte5` or `Tryte6` layout).
pub fn save_tryt(path: &Path, mat: &TernaryMatrix, layout: PackLayout) -> io::Result<usize> {
    let mut f = File::create(path)?;
    let mut payload = Vec::new();
    match layout {
        PackLayout::Byte5 => payload.extend_from_slice(&mat.byte5_data),
        PackLayout::Tryte6 => {
            payload.reserve(mat.tryte6_data.len() * 2);
            for &w in &mat.tryte6_data {
                payload.extend_from_slice(&w.to_le_bytes());
            }
        }
    }
    let crc = fnv1a_32(&payload);
    f.write_all(TRYT_MAGIC)?;
    f.write_all(&TRYT_VERSION.to_le_bytes())?;
    f.write_all(&(layout as u32).to_le_bytes())?;
    f.write_all(&(mat.rows as u32).to_le_bytes())?;
    f.write_all(&(mat.cols as u32).to_le_bytes())?;
    f.write_all(&mat.gamma.to_le_bytes())?;
    f.write_all(&crc.to_le_bytes())?;
    f.write_all(&payload)?;
    Ok(32 + payload.len())
}

/// Load and checksum-verify a `.tryt` file back into a `TernaryMatrix`.
pub fn load_tryt(path: &Path) -> io::Result<(TernaryMatrix, PackLayout)> {
    let mut f = File::open(path)?;
    let mut hdr = [0u8; 32];
    f.read_exact(&mut hdr)?;
    if &hdr[0..8] != TRYT_MAGIC {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid .tryt magic header"));
    }
    let version = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
    if version != TRYT_VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported .tryt version {version}"),
        ));
    }
    let layout_raw = u32::from_le_bytes(hdr[12..16].try_into().unwrap());
    let layout = match layout_raw {
        1 => PackLayout::Byte5,
        2 => PackLayout::Tryte6,
        _ => return Err(io::Error::new(io::ErrorKind::InvalidData, "unknown PackLayout")),
    };
    let rows = u32::from_le_bytes(hdr[16..20].try_into().unwrap()) as usize;
    let cols = u32::from_le_bytes(hdr[20..24].try_into().unwrap()) as usize;
    let gamma = f32::from_le_bytes(hdr[24..28].try_into().unwrap());
    let expected_crc = u32::from_le_bytes(hdr[28..32].try_into().unwrap());

    let mut payload = Vec::new();
    f.read_to_end(&mut payload)?;
    let got_crc = fnv1a_32(&payload);
    if got_crc != expected_crc {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("checksum mismatch: expected {expected_crc:#010x}, got {got_crc:#010x}"),
        ));
    }
    let mat = match layout {
        PackLayout::Byte5 => TernaryMatrix::from_byte5(rows, cols, gamma, &payload),
        PackLayout::Tryte6 => {
            if payload.len() % 2 != 0 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "odd Tryte6 payload length"));
            }
            let words: Vec<i16> = payload
                .chunks_exact(2)
                .map(|c| i16::from_le_bytes([c[0], c[1]]))
                .collect();
            TernaryMatrix::from_tryte6(rows, cols, gamma, &words)
        }
    };
    Ok((mat, layout))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn absmean_quantization_gaussian_quality() {
        let w = synthetic_fp32_weights(128, 128, 0.1, 42);
        let (mat, rep) = quantize_absmean(&w, 128, 128);
        assert_eq!(mat.rows, 128);
        assert_eq!(mat.cols, 128);
        // For N(0, sigma^2), absmean = sigma*sqrt(2/pi) ~= 0.7979*sigma, so P(|x| < 0.5*gamma) ~= 31.0%
        assert!(rep.sparsity > 0.25 && rep.sparsity < 0.38, "sparsity={}", rep.sparsity);
        assert!(rep.cosine_sim > 0.85, "cosine_sim={}", rep.cosine_sim);
        assert!(rep.compression_vs_f32 > 19.0, "ratio={}", rep.compression_vs_f32);
    }

    #[test]
    fn tryt_file_roundtrip_both_layouts() {
        let w = synthetic_fp32_weights(17, 23, 0.2, 7);
        let (mat, _) = quantize_absmean(&w, 17, 23);
        let dir = std::env::temp_dir();
        for (name, layout) in [("test_b5.tryt", PackLayout::Byte5), ("test_t6.tryt", PackLayout::Tryte6)] {
            let p = dir.join(name);
            save_tryt(&p, &mat, layout).unwrap();
            let (loaded, got_layout) = load_tryt(&p).unwrap();
            assert_eq!(got_layout, layout);
            assert_eq!(loaded.to_trits(), mat.to_trits());
            assert!((loaded.gamma - mat.gamma).abs() < 1e-7);
            let _ = std::fs::remove_file(&p);
        }
    }
}
