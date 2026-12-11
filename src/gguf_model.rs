//! Real GGUF BitNet-b1.58 / Llama-family Causal Transformer runtime:
//! - Loads `TQ1_0`, `TQ2_0`, `F16`, `BF16`, `Q8_0`, `F32` GGUF v2/v3 checkpoints
//! - Executes **RoPE**, **GQA** (`n_heads` / `n_kv_heads`), **Sub-RMSNorm** (`attn_sub_norm` /
//!   `ffn_sub_norm` from `BitNet-b1.58-2B-4T`), **ReLU²** / **SwiGLU** gated FFN, and **KV-Cache**
//! - Dispatches all linear projections onto **T-MAC SIMD LUT (`vqtbl1q_s8` / `vpshufb`)**!

use crate::gguf::{pack_trits_tq1_0, GgmlType, GgufFile, GgufValue, GgufWriter};
use crate::quantize::{quantize_absmean, synthetic_fp32_weights};
use crate::tmac::{gemv_tmac_mt, TmacMatrix};
use crate::tokenizer::BpeTokenizer;
use std::io;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct GgufModelConfig {
    pub arch: String,
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub d_ff: usize,
    pub n_layers: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub use_relu2: bool,
}

pub struct GgufLayer {
    pub attn_norm: Vec<f32>,
    pub attn_sub_norm: Option<Vec<f32>>,
    pub wq: TmacMatrix,
    pub wk: TmacMatrix,
    pub wv: TmacMatrix,
    pub wo: TmacMatrix,
    pub ffn_norm: Vec<f32>,
    pub ffn_sub_norm: Option<Vec<f32>>,
    pub w_gate: TmacMatrix,
    pub w_up: TmacMatrix,
    pub w_down: TmacMatrix,
}

pub struct GgufBitnetModel {
    pub cfg: GgufModelConfig,
    pub tokenizer: BpeTokenizer,
    pub token_embd: Vec<f32>, // [vocab_size * d_model]
    pub layers: Vec<GgufLayer>,
    pub output_norm: Vec<f32>,
    /// Optional untied `output.weight`; if `None`, ties directly to `token_embd`.
    pub lm_head: Option<TmacMatrix>,
}

pub struct GgufKvCache {
    pub k: Vec<Vec<Vec<f32>>>, // [layer][pos][kv_dim]
    pub v: Vec<Vec<Vec<f32>>>,
}

impl GgufKvCache {
    pub fn new(n_layers: usize) -> Self {
        Self { k: vec![Vec::new(); n_layers], v: vec![Vec::new(); n_layers] }
    }
}

fn rms_norm_weighted(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let ss: f32 = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
    let inv = 1.0f32 / (ss + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv * w[i];
    }
}

fn apply_rope(vec: &mut [f32], n_heads: usize, head_dim: usize, pos: usize, theta: f32) {
    let half = head_dim / 2;
    let p = pos as f32;
    for h in 0..n_heads {
        let base = h * head_dim;
        for i in 0..half {
            let freq = 1.0f32 / theta.powf((2 * i) as f32 / (head_dim as f32));
            let angle = p * freq;
            let (s, c) = angle.sin_cos();
            let v0 = vec[base + i];
            let v1 = vec[base + half + i];
            vec[base + i] = v0 * c - v1 * s;
            vec[base + half + i] = v0 * s + v1 * c;
        }
    }
}

impl GgufBitnetModel {
    /// Load a complete BitNet-b1.58 / Llama GGUF model and compile all linear layers to T-MAC SIMD.
    pub fn from_gguf(gguf: &GgufFile) -> io::Result<Self> {
        let arch = gguf
            .metadata
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("bitnet")
            .to_string();

        let get_u32 = |suffix: &str| -> Option<usize> {
            gguf.metadata
                .get(&format!("{arch}.{suffix}"))
                .or_else(|| gguf.metadata.get(&format!("llama.{suffix}")))
                .or_else(|| gguf.metadata.get(&format!("bitnet.{suffix}")))
                .and_then(|v| v.as_u32())
                .map(|v| v as usize)
        };
        let get_f32 = |suffix: &str, default: f32| -> f32 {
            gguf.metadata
                .get(&format!("{arch}.{suffix}"))
                .or_else(|| gguf.metadata.get(&format!("llama.{suffix}")))
                .or_else(|| gguf.metadata.get(&format!("bitnet.{suffix}")))
                .and_then(|v| v.as_f32())
                .unwrap_or(default)
        };

        let tokenizer = BpeTokenizer::from_gguf(gguf)?;
        let token_embd = gguf.read_tensor_f32("token_embd.weight")?;
        let emb_info = gguf.tensor_info("token_embd.weight").unwrap();
        let d_model = get_u32("embedding_length").unwrap_or(emb_info.dims[0] as usize);
        let vocab_size = token_embd.len() / d_model;
        let n_layers = get_u32("block_count").unwrap_or(1);
        let n_heads = get_u32("attention.head_count").unwrap_or(4);
        let n_kv_heads = get_u32("attention.head_count_kv").unwrap_or(n_heads);
        let d_ff = get_u32("feed_forward_length").unwrap_or(d_model * 2);
        let rms_eps = get_f32("attention.layer_norm_rms_epsilon", 1e-5);
        let rope_theta = get_f32("rope.freq_base", 500_000.0);
        let use_relu2 = arch.contains("bitnet");

        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let pfx = format!("blk.{l}");
            layers.push(GgufLayer {
                attn_norm: gguf.read_tensor_f32(&format!("{pfx}.attn_norm.weight"))?,
                attn_sub_norm: gguf.read_tensor_f32(&format!("{pfx}.attn_sub_norm.weight")).ok(),
                wq: TmacMatrix::from_gguf_tensor(gguf, &format!("{pfx}.attn_q.weight"))?,
                wk: TmacMatrix::from_gguf_tensor(gguf, &format!("{pfx}.attn_k.weight"))?,
                wv: TmacMatrix::from_gguf_tensor(gguf, &format!("{pfx}.attn_v.weight"))?,
                wo: TmacMatrix::from_gguf_tensor(gguf, &format!("{pfx}.attn_output.weight"))?,
                ffn_norm: gguf.read_tensor_f32(&format!("{pfx}.ffn_norm.weight"))?,
                ffn_sub_norm: gguf.read_tensor_f32(&format!("{pfx}.ffn_sub_norm.weight")).ok(),
                w_gate: TmacMatrix::from_gguf_tensor(gguf, &format!("{pfx}.ffn_gate.weight"))?,
                w_up: TmacMatrix::from_gguf_tensor(gguf, &format!("{pfx}.ffn_up.weight"))?,
                w_down: TmacMatrix::from_gguf_tensor(gguf, &format!("{pfx}.ffn_down.weight"))?,
            });
        }
        let output_norm = gguf.read_tensor_f32("output_norm.weight")?;
        let lm_head = if gguf.tensor_info("output.weight").is_some() {
            Some(TmacMatrix::from_gguf_tensor(gguf, "output.weight")?)
        } else {
            None
        };

        Ok(Self {
            cfg: GgufModelConfig {
                arch,
                vocab_size,
                d_model,
                n_heads,
                n_kv_heads,
                d_ff,
                n_layers,
                rms_eps,
                rope_theta,
                use_relu2,
            },
            tokenizer,
            token_embd,
            layers,
            output_norm,
            lm_head,
        })
    }

    pub fn load(path: &Path) -> io::Result<Self> {
        let gguf = GgufFile::load(path)?;
        Self::from_gguf(&gguf)
    }

    /// Total T-MAC packed weight footprint across all transformer layers (bytes).
    pub fn tmac_weight_bytes(&self) -> usize {
        let mut bytes = 0usize;
        for l in &self.layers {
            bytes += l.wq.packed_bytes()
                + l.wk.packed_bytes()
                + l.wv.packed_bytes()
                + l.wo.packed_bytes()
                + l.w_gate.packed_bytes()
                + l.w_up.packed_bytes()
                + l.w_down.packed_bytes();
        }
        if let Some(h) = &self.lm_head {
            bytes += h.packed_bytes();
        }
        bytes
    }

    /// Single-token forward pass using T-MAC SIMD LUT + RoPE + GQA + Sub-RMSNorm + KV-Cache.
    pub fn forward_token(&self, token_id: u32, pos: usize, cache: &mut GgufKvCache, threads: usize) -> Vec<f32> {
        let d = self.cfg.d_model;
        let head_dim = d / self.cfg.n_heads;
        let kv_dim = self.cfg.n_kv_heads * head_dim;
        let kv_group = self.cfg.n_heads / self.cfg.n_kv_heads;
        let inv_sqrt_hd = 1.0f32 / (head_dim as f32).sqrt();

        let tid = (token_id as usize).min(self.cfg.vocab_size - 1);
        let mut x = self.token_embd[tid * d..(tid + 1) * d].to_vec();
        let mut xn = vec![0.0f32; d];
        let mut q = vec![0.0f32; d];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        let mut attn = vec![0.0f32; d];
        let mut attn_n = vec![0.0f32; d];
        let mut proj = vec![0.0f32; d];
        let mut gate = vec![0.0f32; self.cfg.d_ff];
        let mut up = vec![0.0f32; self.cfg.d_ff];
        let mut ff_n = vec![0.0f32; self.cfg.d_ff];

        for (li, blk) in self.layers.iter().enumerate() {
            rms_norm_weighted(&x, &blk.attn_norm, self.cfg.rms_eps, &mut xn);
            gemv_tmac_mt(&blk.wq, &xn, &mut q, threads);
            gemv_tmac_mt(&blk.wk, &xn, &mut k, threads);
            gemv_tmac_mt(&blk.wv, &xn, &mut v, threads);

            apply_rope(&mut q, self.cfg.n_heads, head_dim, pos, self.cfg.rope_theta);
            apply_rope(&mut k, self.cfg.n_kv_heads, head_dim, pos, self.cfg.rope_theta);

            cache.k[li].push(k.clone());
            cache.v[li].push(v.clone());

            let seq_len = cache.k[li].len();
            attn.fill(0.0);
            for h in 0..self.cfg.n_heads {
                let q_off = h * head_dim;
                let kv_h = h / kv_group;
                let kv_off = kv_h * head_dim;
                let mut scores = vec![0.0f32; seq_len];
                let mut max_s = f32::NEG_INFINITY;
                for t in 0..seq_len {
                    let kt = &cache.k[li][t][kv_off..kv_off + head_dim];
                    let mut dot = 0.0f32;
                    for i in 0..head_dim {
                        dot += q[q_off + i] * kt[i];
                    }
                    let s = dot * inv_sqrt_hd;
                    scores[t] = s;
                    if s > max_s { max_s = s; }
                }
                let mut sum_e = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum_e += *s;
                }
                for s in &mut scores { *s /= sum_e; }
                for t in 0..seq_len {
                    let vt = &cache.v[li][t][kv_off..kv_off + head_dim];
                    let w = scores[t];
                    for i in 0..head_dim {
                        attn[q_off + i] += w * vt[i];
                    }
                }
            }

            if let Some(sub) = &blk.attn_sub_norm {
                rms_norm_weighted(&attn, sub, self.cfg.rms_eps, &mut attn_n);
                gemv_tmac_mt(&blk.wo, &attn_n, &mut proj, threads);
            } else {
                gemv_tmac_mt(&blk.wo, &attn, &mut proj, threads);
            }
            for i in 0..d { x[i] += proj[i]; }

            rms_norm_weighted(&x, &blk.ffn_norm, self.cfg.rms_eps, &mut xn);
            gemv_tmac_mt(&blk.w_gate, &xn, &mut gate, threads);
            gemv_tmac_mt(&blk.w_up, &xn, &mut up, threads);
            for i in 0..self.cfg.d_ff {
                let act = if self.cfg.use_relu2 {
                    let r = gate[i].max(0.0);
                    r * r
                } else {
                    gate[i] / (1.0 + (-gate[i]).exp())
                };
                gate[i] = act * up[i];
            }
            if let Some(sub) = &blk.ffn_sub_norm {
                rms_norm_weighted(&gate, sub, self.cfg.rms_eps, &mut ff_n);
                gemv_tmac_mt(&blk.w_down, &ff_n, &mut proj, threads);
            } else {
                gemv_tmac_mt(&blk.w_down, &gate, &mut proj, threads);
            }
            for i in 0..d { x[i] += proj[i]; }
        }

        rms_norm_weighted(&x, &self.output_norm, self.cfg.rms_eps, &mut xn);
        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        if let Some(head) = &self.lm_head {
            gemv_tmac_mt(head, &xn, &mut logits, threads);
        } else {
            for v_id in 0..self.cfg.vocab_size {
                let emb = &self.token_embd[v_id * d..(v_id + 1) * d];
                let mut dot = 0.0f32;
                for i in 0..d { dot += emb[i] * xn[i]; }
                logits[v_id] = dot;
            }
        }
        logits
    }
}

/// Export a genuine `GGML_TYPE_TQ1_0`-quantized BitNet-b1.58 `.gguf` checkpoint (`2` layers,
/// `d_model = 256`, `n_heads = 4`, `n_kv_heads = 2` [GQA], `d_ff = 512`, real BPE tokenizer)
/// for end-to-end offline verification and benchmarking.
pub fn export_demo_bitnet_gguf(path: &Path) -> io::Result<usize> {
    let tok = BpeTokenizer::demo_bpe();
    let d_model = 256usize;
    let n_heads = 4usize;
    let n_kv_heads = 2usize;
    let kv_dim = d_model / n_heads * n_kv_heads; // 128
    let d_ff = 512usize;
    let n_layers = 2usize;
    let vocab_size = tok.vocab.len();

    let mut w = GgufWriter::new();
    w.add_kv("general.architecture", GgufValue::Str("bitnet".into()));
    w.add_kv("general.name", GgufValue::Str("bitnet-tryte-demo-tq1_0".into()));
    w.add_kv("bitnet.block_count", GgufValue::U32(n_layers as u32));
    w.add_kv("bitnet.embedding_length", GgufValue::U32(d_model as u32));
    w.add_kv("bitnet.attention.head_count", GgufValue::U32(n_heads as u32));
    w.add_kv("bitnet.attention.head_count_kv", GgufValue::U32(n_kv_heads as u32));
    w.add_kv("bitnet.feed_forward_length", GgufValue::U32(d_ff as u32));
    w.add_kv("bitnet.attention.layer_norm_rms_epsilon", GgufValue::F32(1e-5));
    w.add_kv("bitnet.rope.freq_base", GgufValue::F32(500_000.0));
    w.add_kv("tokenizer.ggml.model", GgufValue::Str("gpt2".into()));
    w.add_kv("tokenizer.ggml.bos_token_id", GgufValue::U32(tok.bos_id));
    w.add_kv("tokenizer.ggml.eos_token_id", GgufValue::U32(tok.eos_id));
    w.add_kv(
        "tokenizer.ggml.tokens",
        GgufValue::Array(8, tok.vocab.iter().cloned().map(GgufValue::Str).collect()),
    );
    w.add_kv(
        "tokenizer.ggml.merges",
        GgufValue::Array(8, tok.merges_as_strings().into_iter().map(GgufValue::Str).collect()),
    );

    let f32_bytes = |v: &[f32]| -> Vec<u8> {
        let mut b = Vec::with_capacity(v.len() * 4);
        for &x in v { b.extend_from_slice(&x.to_le_bytes()); }
        b
    };

    let emb = synthetic_fp32_weights(vocab_size, d_model, 0.25, 101);
    w.add_tensor("token_embd.weight", vec![d_model as u64, vocab_size as u64], GgmlType::F32, f32_bytes(&emb));

    let ones_d = vec![1.0f32; d_model];
    let ones_ff = vec![1.0f32; d_ff];
    let add_tq1 = |w: &mut GgufWriter, name: String, rows: usize, cols: usize, seed: u64| {
        let wf = synthetic_fp32_weights(rows, cols, 1.0 / (cols as f32).sqrt(), seed);
        let (tm, _) = quantize_absmean(&wf, rows, cols);
        let tq1 = pack_trits_tq1_0(&tm.to_trits(), tm.gamma);
        w.add_tensor(name, vec![cols as u64, rows as u64], GgmlType::TQ1_0, tq1);
    };

    for l in 0..n_layers {
        let pfx = format!("blk.{l}");
        let s = (l as u64 + 1) * 4099;
        w.add_tensor(format!("{pfx}.attn_norm.weight"), vec![d_model as u64], GgmlType::F32, f32_bytes(&ones_d));
        w.add_tensor(format!("{pfx}.attn_sub_norm.weight"), vec![d_model as u64], GgmlType::F32, f32_bytes(&ones_d));
        add_tq1(&mut w, format!("{pfx}.attn_q.weight"), d_model, d_model, s + 1);
        add_tq1(&mut w, format!("{pfx}.attn_k.weight"), kv_dim, d_model, s + 2);
        add_tq1(&mut w, format!("{pfx}.attn_v.weight"), kv_dim, d_model, s + 3);
        add_tq1(&mut w, format!("{pfx}.attn_output.weight"), d_model, d_model, s + 4);
        w.add_tensor(format!("{pfx}.ffn_norm.weight"), vec![d_model as u64], GgmlType::F32, f32_bytes(&ones_d));
        w.add_tensor(format!("{pfx}.ffn_sub_norm.weight"), vec![d_ff as u64], GgmlType::F32, f32_bytes(&ones_ff));
        add_tq1(&mut w, format!("{pfx}.ffn_gate.weight"), d_ff, d_model, s + 5);
        add_tq1(&mut w, format!("{pfx}.ffn_up.weight"), d_ff, d_model, s + 6);
        add_tq1(&mut w, format!("{pfx}.ffn_down.weight"), d_model, d_ff, s + 7);
    }
    w.add_tensor("output_norm.weight", vec![d_model as u64], GgmlType::F32, f32_bytes(&ones_d));
    w.save(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gguf_bitnet_export_load_and_generate_end_to_end() {
        let p = std::env::temp_dir().join("bitnet_tryte_test_demo.gguf");
        let n_bytes = export_demo_bitnet_gguf(&p).unwrap();
        assert!(n_bytes > 50_000);

        let model = GgufBitnetModel::load(&p).unwrap();
        assert_eq!(model.cfg.arch, "bitnet");
        assert_eq!(model.cfg.n_layers, 2);
        assert_eq!(model.cfg.d_model, 256);
        assert_eq!(model.cfg.n_heads, 4);
        assert_eq!(model.cfg.n_kv_heads, 2);

        let ids = model.tokenizer.encode("Tryte BitNet 1.58", true);
        let mut cache = GgufKvCache::new(model.cfg.n_layers);
        let mut last_logits = Vec::new();
        for (pos, &tid) in ids.iter().enumerate() {
            last_logits = model.forward_token(tid, pos, &mut cache, 2);
        }
        assert_eq!(last_logits.len(), model.cfg.vocab_size);
        assert!(last_logits.iter().all(|v| v.is_finite()));
        let _ = std::fs::remove_file(&p);
    }
}
