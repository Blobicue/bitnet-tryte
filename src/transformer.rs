//! 1.58-Bit BitNet Causal Transformer inference engine:
//! 1. Exact Tryte-VM Set `CR` (`4×6` Causal Transformer, `36` packed trytes, `1,008` core MACs) &
//!    Set `CM` (`3→6→3` MLP, `6` packed trytes, `27/27` inputs) cross-verification.
//! 2. Real multi-layer BitNet b1.58 Causal Transformer (`RMSNorm` + KV-cached Multi-Head Causal
//!    Attention + `BitLinear` FFN) running on packed `Byte5` (`1.60 bits/weight`) & zero-skip kernels.

use crate::kernel::{
    bitnet_mac_tryte_exact, dot_tryte_exact, gemv_f32_dense, gemv_packed_byte5, gemv_zero_skip,
};
use crate::quantize::{quantize_absmean, synthetic_fp32_weights};
use crate::ternary::{pack_tryte6, unpack_tryte6, TernaryMatrix};

// ============================================================================
// 1. Exact Tryte-VM Set CR & Set CM Hardware Parity Verification
// ============================================================================

pub const TF_WQ: [[i8; 6]; 6] = [
    [ 1,  0, -1,  1,  0,  0],
    [ 0,  1,  0, -1,  1,  0],
    [-1,  0,  1,  0,  0,  1],
    [ 1, -1,  0,  1,  0, -1],
    [ 0,  1, -1,  0,  1,  0],
    [ 0,  0,  1, -1,  0,  1],
];
pub const TF_WK: [[i8; 6]; 6] = [
    [ 1,  1,  0,  0, -1,  0],
    [ 0,  1, -1,  1,  0,  0],
    [ 0,  0,  1,  0, -1,  1],
    [-1,  0,  0,  1,  1,  0],
    [ 1, -1,  0,  0,  1, -1],
    [ 0,  1,  1, -1,  0,  0],
];
pub const TF_WV: [[i8; 6]; 6] = [
    [ 1,  0,  1, -1,  0,  0],
    [-1,  1,  0,  0,  1,  0],
    [ 0, -1,  1,  1,  0,  0],
    [ 0,  0, -1,  1,  0,  1],
    [ 1,  0,  0, -1,  1,  0],
    [ 0,  1,  0,  0, -1,  1],
];
pub const TF_WO: [[i8; 6]; 6] = [
    [ 1, -1,  0,  0,  1,  0],
    [ 0,  1,  1, -1,  0,  0],
    [-1,  0,  1,  0,  0,  1],
    [ 0,  0, -1,  1,  1,  0],
    [ 1,  0,  0,  0, -1,  1],
    [ 0, -1,  0,  1,  0,  1],
];
pub const TF_W1: [[i8; 6]; 6] = [
    [ 1,  1,  0, -1,  0,  1],
    [-1,  0,  1,  1, -1,  0],
    [ 0, -1,  1,  0,  1, -1],
    [ 1, -1,  0,  1,  0,  0],
    [ 0,  1, -1,  0, -1,  1],
    [-1,  0,  0, -1,  1,  0],
];
pub const TF_W2: [[i8; 6]; 6] = [
    [ 1,  0, -1,  0,  1,  0],
    [ 0,  1,  0, -1,  0,  1],
    [-1,  1,  1,  0,  0,  0],
    [ 0,  0, -1,  1,  1,  0],
    [ 1, -1,  0,  0, -1,  1],
    [ 0,  0,  1,  1,  0, -1],
];

pub const TF_INPUT_TOKENS: [[i32; 6]; 4] = [
    [ 2, -1,  1,  0, -2,  1],
    [-1,  2,  0,  1,  1, -1],
    [ 1,  1, -2,  2,  0,  1],
    [ 0, -2,  1, -1,  2, -1],
];

#[inline]
fn sign_trit(v: i32) -> i8 {
    if v > 0 { 1 } else if v < 0 { -1 } else { 0 }
}

#[inline]
fn t_relu(v: i32) -> i32 {
    if v > 0 { 1 } else { 0 }
}

/// Result of cross-verifying Set `CR` (`4×6` Causal Transformer) and Set `CM` (`3→6→3` MLP).
#[derive(Debug, Clone)]
pub struct TryteVmParityReport {
    pub packed_trytes: Vec<i16>,
    pub roundtrip_ok: bool,
    pub total_weights: usize,
    pub zero_weights: usize,
    pub core_ops: usize,
    pub output_tokens: [[i32; 6]; 4],
    pub wq_flip_broken_coords: usize,
    pub cm_mlp_correct: usize,
    pub cm_mlp_total: usize,
}

fn run_tf_block_exact(
    tokens: &[[i32; 6]; 4],
    wq: &[[i8; 6]; 6],
    wk: &[[i8; 6]; 6],
    wv: &[[i8; 6]; 6],
    wo: &[[i8; 6]; 6],
    w1: &[[i8; 6]; 6],
    w2: &[[i8; 6]; 6],
) -> ([[i32; 6]; 4], usize) {
    let mut ops = 0usize;
    let proj = |mat: &[[i8; 6]; 6], xs: &[[i32; 6]; 4], ops: &mut usize| -> [[i32; 6]; 4] {
        let mut out = [[0i32; 6]; 4];
        for t in 0..4 {
            for r in 0..6 {
                out[t][r] = dot_tryte_exact(&mat[r], &xs[t]);
                *ops += 6;
            }
        }
        out
    };

    let q_raw = proj(wq, tokens, &mut ops);
    let k_raw = proj(wk, tokens, &mut ops);
    let v_mat = proj(wv, tokens, &mut ops);

    let mut q_mat = [[0i8; 6]; 4];
    let mut k_mat = [[0i8; 6]; 4];
    for t in 0..4 {
        for d in 0..6 {
            q_mat[t][d] = sign_trit(q_raw[t][d]);
            k_mat[t][d] = sign_trit(k_raw[t][d]);
        }
    }

    // Causal self-attention (j <= i) matching TryteVm.ZvsInterconnectTransformer.tfBlockSpec
    let mut attn_out = [[0i32; 6]; 4];
    for i in 0..4 {
        let mut scores = Vec::with_capacity(i + 1);
        for j in 0..=i {
            let mut acc = 0i32;
            for d in (0..6).rev() {
                acc = bitnet_mac_tryte_exact(acc, k_mat[j][d] as i32, q_mat[i][d]);
                ops += 1;
            }
            scores.push(sign_trit(acc));
        }
        for d in 0..6 {
            let mut acc = 0i32;
            for j in (0..=i).rev() {
                acc = bitnet_mac_tryte_exact(acc, v_mat[j][d], scores[j]);
                ops += 1;
            }
            attn_out[i][d] = acc;
        }
    }

    let o_proj = proj(wo, &attn_out, &mut ops);
    let mut h_mat = [[0i32; 6]; 4];
    for i in 0..4 {
        for d in 0..6 {
            h_mat[i][d] = bitnet_mac_tryte_exact(tokens[i][d], o_proj[i][d], 1);
            ops += 1;
        }
    }

    let f1_raw = proj(w1, &h_mat, &mut ops);
    let mut ffn_hidden = [[0i32; 6]; 4];
    for i in 0..4 {
        for d in 0..6 {
            ffn_hidden[i][d] = t_relu(f1_raw[i][d]);
        }
    }
    let f2_raw = proj(w2, &ffn_hidden, &mut ops);

    let mut y_mat = [[0i32; 6]; 4];
    for i in 0..4 {
        for d in 0..6 {
            y_mat[i][d] = bitnet_mac_tryte_exact(h_mat[i][d], f2_raw[i][d], 1);
        }
    }
    (y_mat, ops)
}

/// Cross-verify Tryte-VM Set `CR` (Causal Transformer) & Set `CM` (3→6→3 MLP) bit-for-bit!
pub fn verify_trytevm_parity() -> TryteVmParityReport {
    let all_mats = [TF_WQ, TF_WK, TF_WV, TF_WO, TF_W1, TF_W2];
    let mut packed_trytes = Vec::with_capacity(36);
    let mut zero_weights = 0usize;
    for mat in &all_mats {
        for row in mat {
            packed_trytes.push(pack_tryte6(*row));
            zero_weights += row.iter().filter(|&&w| w == 0).count();
        }
    }

    // Round-trip every single packed tryte back into 6 weight matrices
    let mut unpacked_rows = [[0i8; 6]; 36];
    let mut roundtrip_ok = true;
    for (idx, &w) in packed_trytes.iter().enumerate() {
        let u = unpack_tryte6(w);
        unpacked_rows[idx] = u;
        let orig = all_mats[idx / 6][idx % 6];
        if u != orig {
            roundtrip_ok = false;
        }
    }

    let slice6 = |start: usize| -> [[i8; 6]; 6] {
        let mut m = [[0i8; 6]; 6];
        m.copy_from_slice(&unpacked_rows[start..start + 6]);
        m
    };
    let wq = slice6(0);
    let wk = slice6(6);
    let wv = slice6(12);
    let wo = slice6(18);
    let w1 = slice6(24);
    let w2 = slice6(30);

    let (output_tokens, core_ops) = run_tf_block_exact(&TF_INPUT_TOKENS, &wq, &wk, &wv, &wo, &w1, &w2);

    // CR4 antibody: flip W_Q signs -> must break 23/24 coordinates (exact match to Set CR!)
    let mut wq_neg = wq;
    for row in &mut wq_neg {
        for w in row {
            *w = -*w;
        }
    }
    let (ab_tokens, _) = run_tf_block_exact(&TF_INPUT_TOKENS, &wq_neg, &wk, &wv, &wo, &w1, &w2);
    let mut wq_flip_broken_coords = 0usize;
    for i in 0..4 {
        for d in 0..6 {
            if output_tokens[i][d] != ab_tokens[i][d] {
                wq_flip_broken_coords += 1;
            }
        }
    }

    // Set CM 3->6->3 MLP packed into 6 trytes across all 27 ternary inputs {-1,0,+1}^3
    let mlp_packed: [i16; 6] = [
        pack_tryte6([1, 1, 0, 1, 0, 1]),
        pack_tryte6([0, 1, 1, -1, -1, 0]),
        pack_tryte6([-1, 0, -1, 0, -1, -1]),
        pack_tryte6([0, 0, 0, 1, 1, 1]),
        pack_tryte6([-1, -1, 0, -1, -1, 0]),
        pack_tryte6([1, 1, 1, 0, 0, 0]),
    ];
    let mut mlp_w1 = [[0i8; 3]; 6];
    for p in 0..3 {
        let u = unpack_tryte6(mlp_packed[p]);
        mlp_w1[2 * p] = [u[0], u[1], u[2]];
        mlp_w1[2 * p + 1] = [u[3], u[4], u[5]];
    }
    let mlp_w2 = [
        unpack_tryte6(mlp_packed[3]),
        unpack_tryte6(mlp_packed[4]),
        unpack_tryte6(mlp_packed[5]),
    ];

    let mut cm_mlp_correct = 0usize;
    for x0 in -1..=1 {
        for x1 in -1..=1 {
            for x2 in -1..=1 {
                let x = [x0, x1, x2];
                let mut h = [0i32; 6];
                for r in 0..6 {
                    h[r] = t_relu(dot_tryte_exact(&mlp_w1[r], &x));
                }
                let y0 = dot_tryte_exact(&mlp_w2[0], &h);
                let y1 = dot_tryte_exact(&mlp_w2[1], &h);
                let y2 = dot_tryte_exact(&mlp_w2[2], &h);
                let pred = if y0 > y2 && y0 > y1 {
                    0
                } else if y2 > y0 && y2 > y1 {
                    2
                } else {
                    1
                };
                let sum = x0 + x1 + x2;
                let gt = if sum < 0 { 0 } else if sum > 0 { 2 } else { 1 };
                if pred == gt {
                    cm_mlp_correct += 1;
                }
            }
        }
    }

    TryteVmParityReport {
        packed_trytes,
        roundtrip_ok,
        total_weights: 216,
        zero_weights,
        core_ops,
        output_tokens,
        wq_flip_broken_coords,
        cm_mlp_correct,
        cm_mlp_total: 27,
    }
}

// ============================================================================
// 2. Real Multi-Layer BitNet b1.58 Causal Transformer (KV-Cache + Zero-Skip)
// ============================================================================

#[derive(Debug, Clone)]
pub struct TransformerConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub d_ff: usize,
    pub n_layers: usize,
    pub max_seq_len: usize,
}

pub struct BitLinearLayer {
    pub weight: TernaryMatrix,
}

impl BitLinearLayer {
    pub fn from_fp32(w: &[f32], rows: usize, cols: usize) -> Self {
        let (weight, _) = quantize_absmean(w, rows, cols);
        Self { weight }
    }

    #[inline]
    pub fn forward_zero_skip(&self, x: &[f32], out: &mut [f32]) {
        gemv_zero_skip(&self.weight, x, out);
    }

    #[inline]
    pub fn forward_packed_byte5(&self, x: &[f32], out: &mut [f32]) {
        gemv_packed_byte5(&self.weight, x, out);
    }

    #[inline]
    pub fn forward_dequant_f32(&self, x: &[f32], out: &mut [f32]) {
        let dq = self.weight.dequantize_f32();
        gemv_f32_dense(&dq, self.weight.rows, self.weight.cols, x, out);
    }
}

pub struct TransformerBlock {
    pub wq: BitLinearLayer,
    pub wk: BitLinearLayer,
    pub wv: BitLinearLayer,
    pub wo: BitLinearLayer,
    pub w1: BitLinearLayer,
    pub w2: BitLinearLayer,
}

pub struct BitnetTransformer {
    pub cfg: TransformerConfig,
    pub embeddings: Vec<f32>, // [vocab_size * d_model]
    pub layers: Vec<TransformerBlock>,
    pub lm_head: BitLinearLayer,
}

pub struct KvCache {
    pub k: Vec<Vec<Vec<f32>>>, // [layer][pos][d_model]
    pub v: Vec<Vec<Vec<f32>>>,
}

impl KvCache {
    pub fn new(n_layers: usize) -> Self {
        Self {
            k: vec![Vec::new(); n_layers],
            v: vec![Vec::new(); n_layers],
        }
    }
}

fn rms_norm(x: &[f32], out: &mut [f32]) {
    let ss: f32 = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
    let inv = 1.0f32 / (ss + 1e-5).sqrt();
    for (o, &v) in out.iter_mut().zip(x.iter()) {
        *o = v * inv;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelMode {
    ZeroSkip,
    PackedByte5,
    DequantF32,
}

impl BitnetTransformer {
    /// Build a deterministic quantized 1.58-bit BitNet Causal Transformer from synthetic FP32 weights.
    pub fn new_quantized(cfg: TransformerConfig, seed: u64) -> Self {
        assert_eq!(cfg.d_model % cfg.n_heads, 0);
        let sigma = 1.0 / (cfg.d_model as f32).sqrt();
        let embeddings = synthetic_fp32_weights(cfg.vocab_size, cfg.d_model, 0.5, seed);
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let base = seed.wrapping_add((l as u64 + 1) * 1009);
            let mk = |r: usize, c: usize, off: u64| {
                let w = synthetic_fp32_weights(r, c, sigma, base.wrapping_add(off));
                BitLinearLayer::from_fp32(&w, r, c)
            };
            layers.push(TransformerBlock {
                wq: mk(cfg.d_model, cfg.d_model, 1),
                wk: mk(cfg.d_model, cfg.d_model, 2),
                wv: mk(cfg.d_model, cfg.d_model, 3),
                wo: mk(cfg.d_model, cfg.d_model, 4),
                w1: mk(cfg.d_ff, cfg.d_model, 5),
                w2: mk(cfg.d_model, cfg.d_ff, 6),
            });
        }
        let head_w = synthetic_fp32_weights(cfg.vocab_size, cfg.d_model, sigma, seed.wrapping_add(9999));
        let lm_head = BitLinearLayer::from_fp32(&head_w, cfg.vocab_size, cfg.d_model);
        Self { cfg, embeddings, layers, lm_head }
    }

    pub fn weight_stats(&self) -> (usize, usize, usize, usize, f64) {
        let mut total_w = 0usize;
        let mut zeros = 0usize;
        let mut b5_bytes = 0usize;
        let mut t6_words = 0usize;
        let mut acc = |m: &TernaryMatrix| {
            total_w += m.total_weights();
            zeros += m.zero_count;
            b5_bytes += m.byte5_data.len();
            t6_words += m.tryte6_data.len();
        };
        for l in &self.layers {
            acc(&l.wq.weight);
            acc(&l.wk.weight);
            acc(&l.wv.weight);
            acc(&l.wo.weight);
            acc(&l.w1.weight);
            acc(&l.w2.weight);
        }
        acc(&self.lm_head.weight);
        let sparsity = zeros as f64 / total_w.max(1) as f64;
        (total_w, zeros, b5_bytes, t6_words, sparsity)
    }

    /// Single-token autoregressive forward step updating `cache`, returning `vocab_size` logits.
    pub fn forward_token(&self, token_id: usize, cache: &mut KvCache, mode: KernelMode) -> Vec<f32> {
        let d = self.cfg.d_model;
        let h_dim = d / self.cfg.n_heads;
        let inv_sqrt_hd = 1.0f32 / (h_dim as f32).sqrt();

        let mut x = self.embeddings[token_id * d..(token_id + 1) * d].to_vec();
        let mut xn = vec![0.0f32; d];
        let mut q = vec![0.0f32; d];
        let mut k = vec![0.0f32; d];
        let mut v = vec![0.0f32; d];
        let mut attn_cat = vec![0.0f32; d];
        let mut proj = vec![0.0f32; d];
        let mut ff_hid = vec![0.0f32; self.cfg.d_ff];

        let run_lin = |layer: &BitLinearLayer, inp: &[f32], out: &mut [f32]| match mode {
            KernelMode::ZeroSkip => layer.forward_zero_skip(inp, out),
            KernelMode::PackedByte5 => layer.forward_packed_byte5(inp, out),
            KernelMode::DequantF32 => layer.forward_dequant_f32(inp, out),
        };

        for (li, blk) in self.layers.iter().enumerate() {
            rms_norm(&x, &mut xn);
            run_lin(&blk.wq, &xn, &mut q);
            run_lin(&blk.wk, &xn, &mut k);
            run_lin(&blk.wv, &xn, &mut v);
            cache.k[li].push(k.clone());
            cache.v[li].push(v.clone());

            let seq_len = cache.k[li].len();
            attn_cat.fill(0.0);
            for head in 0..self.cfg.n_heads {
                let off = head * h_dim;
                let mut scores = vec![0.0f32; seq_len];
                let mut max_s = f32::NEG_INFINITY;
                for t in 0..seq_len {
                    let kt = &cache.k[li][t][off..off + h_dim];
                    let mut dot = 0.0f32;
                    for i in 0..h_dim {
                        dot += q[off + i] * kt[i];
                    }
                    let s = dot * inv_sqrt_hd;
                    scores[t] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_e = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum_e += *s;
                }
                for s in &mut scores {
                    *s /= sum_e;
                }
                for t in 0..seq_len {
                    let vt = &cache.v[li][t][off..off + h_dim];
                    let w = scores[t];
                    for i in 0..h_dim {
                        attn_cat[off + i] += w * vt[i];
                    }
                }
            }

            run_lin(&blk.wo, &attn_cat, &mut proj);
            for i in 0..d {
                x[i] += proj[i];
            }

            // BitNet ReLU^2 FFN sub-block
            rms_norm(&x, &mut xn);
            run_lin(&blk.w1, &xn, &mut ff_hid);
            for val in &mut ff_hid {
                let r = val.max(0.0);
                *val = r * r;
            }
            run_lin(&blk.w2, &ff_hid, &mut proj);
            for i in 0..d {
                x[i] += proj[i];
            }
        }

        rms_norm(&x, &mut xn);
        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        run_lin(&self.lm_head, &xn, &mut logits);
        logits
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trytevm_set_cr_and_cm_parity_exact() {
        let rep = verify_trytevm_parity();
        assert!(rep.roundtrip_ok);
        assert_eq!(rep.packed_trytes.len(), 36);
        assert_eq!(rep.total_weights, 216);
        assert_eq!(rep.zero_weights, 101);
        assert_eq!(rep.core_ops, 1008);
        assert_eq!(rep.wq_flip_broken_coords, 23);
        assert_eq!(rep.cm_mlp_correct, 27);
        assert_eq!(rep.cm_mlp_total, 27);
    }

    #[test]
    fn transformer_zeroskip_byte5_match_dequant_f32() {
        let cfg = TransformerConfig {
            vocab_size: 32,
            d_model: 32,
            n_heads: 4,
            d_ff: 64,
            n_layers: 2,
            max_seq_len: 16,
        };
        let model = BitnetTransformer::new_quantized(cfg, 2026);
        let prompt = [3usize, 11, 7, 19];

        let mut c_zs = KvCache::new(2);
        let mut c_b5 = KvCache::new(2);
        let mut c_fp = KvCache::new(2);
        let mut max_err = 0.0f32;
        for &tok in &prompt {
            let l_zs = model.forward_token(tok, &mut c_zs, KernelMode::ZeroSkip);
            let l_b5 = model.forward_token(tok, &mut c_b5, KernelMode::PackedByte5);
            let l_fp = model.forward_token(tok, &mut c_fp, KernelMode::DequantF32);
            for i in 0..l_fp.len() {
                max_err = max_err.max((l_zs[i] - l_fp[i]).abs());
                max_err = max_err.max((l_b5[i] - l_fp[i]).abs());
            }
        }
        assert!(max_err < 1e-4, "max logit mismatch = {max_err}");
    }
}
