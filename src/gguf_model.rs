//! Real GGUF BitNet-b1.58 / Llama-family Causal Transformer runtime (`v0.2.0`):
//! - Loads `I2_S` (Microsoft `BitNet-b1.58-2B-4T`), `TQ1_0`, `TQ2_0`, `F16`, `BF16`, `Q8_0`, `F32`
//! - Parallel multi-core layer compilation into **T-MAC SIMD LUT (`vqtbl1q_s8` / `vpshufb`)**
//! - Compact `F16` token embeddings (`656 MB` for 128k × 2560 vs `1.31 GB` FP32) + persistent
//!   multi-core `TmacPool` execution for ALL 7 projections/layer and tied `lm_head`
//! - Zero-allocation per-token `ForwardScratch`, RoPE (NeoX split-half for BitNet & interleaved
//!   for Llama), GQA, Sub-RMSNorm, `ReLU²` / `SwiGLU`, KV-Cache, and `top-k` / `top-p` / temperature
//!   / repetition-penalty sampling!

use crate::gguf::{f16_to_f32, pack_trits_tq1_0, GgmlType, GgufFile, GgufValue, GgufWriter};
use crate::quantize::{quantize_absmean, synthetic_fp32_weights};
use crate::tmac::{Q8EmbeddingTable, TmacMatrix, TmacPool};
use crate::tokenizer::BpeTokenizer;
use std::io;
use std::path::Path;

/// Model loading options (`q8_head = false` keeps lossless SIMD `F16` embeddings by default;
/// `q8_head = true` quantizes `token_embd` to `Q8` blocks, cutting RAM ~308 MB and accelerating `lm_head`).
#[derive(Debug, Clone, Copy, Default)]
pub struct LoadOptions {
    pub q8_head: bool,
}

pub enum EmbeddingTable {
    F16(Vec<u16>),
    Q8(Q8EmbeddingTable),
}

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
    pub neox_rope: bool,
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
    pub model_name: String,
    pub tokenizer: BpeTokenizer,
    /// Token embeddings & tied `lm_head`: lossless `F16` (default) or quantized `Q8` (`--q8-head`).
    pub token_embd: EmbeddingTable,
    pub layers: Vec<GgufLayer>,
    pub output_norm: Vec<f32>,
    /// Optional untied `output.weight`; if `None`, ties directly to `token_embd`.
    pub lm_head: Option<TmacMatrix>,
}

pub struct GgufKvCache {
    pub tokens: Vec<u32>,
    pub k: Vec<Vec<Vec<f32>>>, // [layer][pos][kv_dim]
    pub v: Vec<Vec<Vec<f32>>>,
}

impl GgufKvCache {
    pub fn new(n_layers: usize) -> Self {
        Self {
            tokens: Vec::new(),
            k: vec![Vec::new(); n_layers],
            v: vec![Vec::new(); n_layers],
        }
    }

    pub fn clear(&mut self) {
        self.tokens.clear();
        for layer in &mut self.k {
            layer.clear();
        }
        for layer in &mut self.v {
            layer.clear();
        }
    }

    /// Truncate KV cache to exact prefix length `len` (preserving cached states for `0..len`).
    pub fn truncate(&mut self, len: usize) {
        if len < self.tokens.len() {
            self.tokens.truncate(len);
        }
        for layer in &mut self.k {
            if len < layer.len() {
                layer.truncate(len);
            }
        }
        for layer in &mut self.v {
            if len < layer.len() {
                layer.truncate(len);
            }
        }
    }

    /// Number of leading tokens in `prompt` that already match this KV cache.
    pub fn common_prefix_len(&self, prompt: &[u32]) -> usize {
        let mut n = 0usize;
        let lim = self.tokens.len().min(prompt.len());
        while n < lim && self.tokens[n] == prompt[n] {
            n += 1;
        }
        n
    }

    pub fn seq_len(&self) -> usize {
        self.k.first().map(|v| v.len()).unwrap_or(0)
    }
}

/// Reusable per-token scratch buffers for zero-allocation decode steps.
pub struct ForwardScratch {
    pub x: Vec<f32>,
    pub xn: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub attn: Vec<f32>,
    pub attn_n: Vec<f32>,
    pub proj: Vec<f32>,
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub ff_n: Vec<f32>,
    pub scores: Vec<f32>,
    pub logits: Vec<f32>,
}

impl ForwardScratch {
    pub fn new(cfg: &GgufModelConfig) -> Self {
        let head_dim = cfg.d_model / cfg.n_heads;
        let kv_dim = cfg.n_kv_heads * head_dim;
        Self {
            x: vec![0.0; cfg.d_model],
            xn: vec![0.0; cfg.d_model],
            q: vec![0.0; cfg.d_model],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            attn: vec![0.0; cfg.d_model],
            attn_n: vec![0.0; cfg.d_model],
            proj: vec![0.0; cfg.d_model],
            gate: vec![0.0; cfg.d_ff],
            up: vec![0.0; cfg.d_ff],
            ff_n: vec![0.0; cfg.d_ff],
            scores: Vec::with_capacity(4096),
            logits: vec![0.0; cfg.vocab_size],
        }
    }
}

/// Token sampling hyperparameters (`temperature == 0.0` uses deterministic greedy argmax).
#[derive(Debug, Clone, Copy)]
pub struct SamplerConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repeat_penalty: f32,
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 40,
            top_p: 0.9,
            repeat_penalty: 1.1,
            seed: 42,
        }
    }
}

fn xorshift64(state: &mut u64) -> u64 {
    let mut x = if *state == 0 { 0x9E37_79B9_7F4A_7C15 } else { *state };
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

/// Sample the next token ID from `logits` with repetition penalty, temperature, top-k, and top-p.
pub fn sample_token(
    logits: &[f32],
    recent_ids: &[u32],
    cfg: &SamplerConfig,
    rng_state: &mut u64,
) -> u32 {
    if cfg.temperature <= 1e-6 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &raw) in logits.iter().enumerate() {
            let mut v = raw;
            if cfg.repeat_penalty > 1.0001 && recent_ids.contains(&(i as u32)) {
                v = if v > 0.0 { v / cfg.repeat_penalty } else { v * cfg.repeat_penalty };
            }
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return best_i as u32;
    }

    let inv_t = 1.0 / cfg.temperature;
    let k = cfg.top_k.clamp(1, logits.len());
    // Maintain top-k candidates cleanly without sorting all 128k vocab entries!
    let mut top: Vec<(usize, f32)> = Vec::with_capacity(k + 1);
    let mut min_top = f32::NEG_INFINITY;
    for (i, &raw) in logits.iter().enumerate() {
        let mut v = raw;
        if cfg.repeat_penalty > 1.0001 && recent_ids.contains(&(i as u32)) {
            v = if v > 0.0 { v / cfg.repeat_penalty } else { v * cfg.repeat_penalty };
        }
        if top.len() < k || v > min_top {
            top.push((i, v));
            if top.len() > k {
                top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                top.truncate(k);
                min_top = top[k - 1].1;
            }
        }
    }
    top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    let max_l = top[0].1;
    let mut probs: Vec<(usize, f32)> = top
        .into_iter()
        .map(|(idx, l)| (idx, ((l - max_l) * inv_t).exp()))
        .collect();
    let sum: f32 = probs.iter().map(|&(_, p)| p).sum();
    for (_, p) in &mut probs {
        *p /= sum.max(1e-12);
    }

    // Apply top-p nucleus truncation
    let mut cum = 0.0f32;
    let mut cutoff = probs.len();
    for (idx, &(_, p)) in probs.iter().enumerate() {
        cum += p;
        if cum >= cfg.top_p {
            cutoff = idx + 1;
            break;
        }
    }
    probs.truncate(cutoff.max(1));
    let renorm: f32 = probs.iter().map(|&(_, p)| p).sum();
    let r = ((xorshift64(rng_state) >> 11) as f64 / ((1u64 << 53) as f64)) as f32 * renorm;
    let mut acc = 0.0f32;
    for &(idx, p) in &probs {
        acc += p;
        if acc >= r {
            return idx as u32;
        }
    }
    probs[0].0 as u32
}

#[inline]
fn rms_norm_weighted(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let ss: f32 = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
    let inv = 1.0f32 / (ss + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv * w[i];
    }
}

#[inline]
fn apply_rope(
    vec: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    pos: usize,
    theta: f32,
    neox: bool,
) {
    let half = head_dim / 2;
    let p = pos as f32;
    for h in 0..n_heads {
        let base = h * head_dim;
        for i in 0..half {
            let freq = 1.0f32 / theta.powf((2 * i) as f32 / (head_dim as f32));
            let angle = p * freq;
            let (s, c) = angle.sin_cos();
            if neox {
                let v0 = vec[base + i];
                let v1 = vec[base + half + i];
                vec[base + i] = v0 * c - v1 * s;
                vec[base + half + i] = v0 * s + v1 * c;
            } else {
                let v0 = vec[base + 2 * i];
                let v1 = vec[base + 2 * i + 1];
                vec[base + 2 * i] = v0 * c - v1 * s;
                vec[base + 2 * i + 1] = v0 * s + v1 * c;
            }
        }
    }
}

impl GgufBitnetModel {
    /// Load a complete BitNet-b1.58 / Llama GGUF model with default lossless SIMD `F16` embeddings.
    pub fn from_gguf(gguf: &GgufFile) -> io::Result<Self> {
        Self::from_gguf_with_options(gguf, LoadOptions::default())
    }

    /// Load a complete BitNet-b1.58 / Llama GGUF model and compile all linear layers to T-MAC SIMD
    /// in parallel across CPU cores!
    pub fn from_gguf_with_options(gguf: &GgufFile, opts: LoadOptions) -> io::Result<Self> {
        let arch = gguf
            .metadata
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("bitnet")
            .to_string();
        let model_name = gguf
            .metadata
            .get("general.name")
            .and_then(|v| v.as_str())
            .unwrap_or(&arch)
            .to_string();

        let get_u32 = |suffix: &str| -> Option<usize> {
            gguf.metadata
                .get(&format!("{arch}.{suffix}"))
                .or_else(|| gguf.metadata.get(&format!("bitnet-b1.58.{suffix}")))
                .or_else(|| gguf.metadata.get(&format!("llama.{suffix}")))
                .or_else(|| gguf.metadata.get(&format!("bitnet.{suffix}")))
                .and_then(|v| v.as_u32())
                .map(|v| v as usize)
        };
        let get_f32 = |suffix: &str, default: f32| -> f32 {
            gguf.metadata
                .get(&format!("{arch}.{suffix}"))
                .or_else(|| gguf.metadata.get(&format!("bitnet-b1.58.{suffix}")))
                .or_else(|| gguf.metadata.get(&format!("llama.{suffix}")))
                .or_else(|| gguf.metadata.get(&format!("bitnet.{suffix}")))
                .and_then(|v| v.as_f32())
                .unwrap_or(default)
        };

        let tokenizer = BpeTokenizer::from_gguf(gguf)?;
        let token_embd_f16 = gguf.read_tensor_f16_bits("token_embd.weight")?;
        let emb_info = gguf.tensor_info("token_embd.weight").unwrap();
        let d_model = get_u32("embedding_length").unwrap_or(emb_info.dims[0] as usize);
        let vocab_size = token_embd_f16.len() / d_model;
        let token_embd = if opts.q8_head {
            let q8 = Q8EmbeddingTable::from_f16_bits(&token_embd_f16, vocab_size, d_model);
            drop(token_embd_f16);
            EmbeddingTable::Q8(q8)
        } else {
            EmbeddingTable::F16(token_embd_f16)
        };
        let n_layers = get_u32("block_count").unwrap_or(1);
        let n_heads = get_u32("attention.head_count").unwrap_or(4);
        let n_kv_heads = get_u32("attention.head_count_kv").unwrap_or(n_heads);
        let d_ff = get_u32("feed_forward_length").unwrap_or(d_model * 2);
        let rms_eps = get_f32("attention.layer_norm_rms_epsilon", 1e-5);
        let rope_theta = get_f32("rope.freq_base", 500_000.0);
        let is_bitnet = arch.contains("bitnet");
        let use_relu2 = is_bitnet;
        let neox_rope = is_bitnet;

        // Parallel layer compilation across available cores (cuts 30-layer 2B load time ~6x!)
        let load_layer = |l: usize| -> io::Result<GgufLayer> {
            let pfx = format!("blk.{l}");
            // Note: TQ1_0, TQ2_0, and Microsoft bitnet.cpp I2_S all store direct weight scales
            // (`w_eff = trit * scale`), so `TmacMatrix::from_gguf_tensor` applies them verbatim.
            let load_mat = |name: &str| -> io::Result<TmacMatrix> {
                TmacMatrix::from_gguf_tensor(gguf, name)
            };
            Ok(GgufLayer {
                attn_norm: gguf.read_tensor_f32(&format!("{pfx}.attn_norm.weight"))?,
                attn_sub_norm: gguf.read_tensor_f32(&format!("{pfx}.attn_sub_norm.weight")).ok(),
                wq: load_mat(&format!("{pfx}.attn_q.weight"))?,
                wk: load_mat(&format!("{pfx}.attn_k.weight"))?,
                wv: load_mat(&format!("{pfx}.attn_v.weight"))?,
                wo: load_mat(&format!("{pfx}.attn_output.weight"))?,
                ffn_norm: gguf.read_tensor_f32(&format!("{pfx}.ffn_norm.weight"))?,
                ffn_sub_norm: gguf.read_tensor_f32(&format!("{pfx}.ffn_sub_norm.weight")).ok(),
                w_gate: load_mat(&format!("{pfx}.ffn_gate.weight"))?,
                w_up: load_mat(&format!("{pfx}.ffn_up.weight"))?,
                w_down: load_mat(&format!("{pfx}.ffn_down.weight"))?,
            })
        };

        let n_workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(n_layers.max(1));
        let layers: Vec<GgufLayer> = if n_layers <= 2 || n_workers <= 1 {
            let mut v = Vec::with_capacity(n_layers);
            for l in 0..n_layers {
                v.push(load_layer(l)?);
            }
            v
        } else {
            let chunk_sz = n_layers.div_ceil(n_workers);
            let mut results: Vec<io::Result<Vec<GgufLayer>>> = Vec::new();
            std::thread::scope(|s| {
                let mut handles = Vec::new();
                for start in (0..n_layers).step_by(chunk_sz) {
                    let end = (start + chunk_sz).min(n_layers);
                    handles.push(s.spawn(move || {
                        let mut part = Vec::with_capacity(end - start);
                        for l in start..end {
                            part.push(load_layer(l)?);
                        }
                        Ok::<_, io::Error>(part)
                    }));
                }
                for h in handles {
                    results.push(h.join().unwrap());
                }
            });
            let mut all = Vec::with_capacity(n_layers);
            for r in results {
                all.extend(r?);
            }
            all
        };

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
                neox_rope,
            },
            model_name,
            tokenizer,
            token_embd,
            layers,
            output_norm,
            lm_head,
        })
    }

    pub fn load(path: &Path) -> io::Result<Self> {
        Self::load_with_options(path, LoadOptions::default())
    }

    pub fn load_with_options(path: &Path, opts: LoadOptions) -> io::Result<Self> {
        let gguf = GgufFile::load(path)?;
        Self::from_gguf_with_options(&gguf, opts)
    }

    pub fn head_mode_name(&self) -> &'static str {
        if self.lm_head.is_some() {
            "T-MAC untied"
        } else {
            match self.token_embd {
                EmbeddingTable::F16(_) => "F16 SIMD",
                EmbeddingTable::Q8(_) => "Q8_0 SDOT",
            }
        }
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

    /// Embedding table footprint (bytes) — `F16` (`~626 MB`) or `Q8` (`~333 MB`).
    pub fn embedding_bytes(&self) -> usize {
        match &self.token_embd {
            EmbeddingTable::F16(v) => v.len() * 2,
            EmbeddingTable::Q8(q) => q.byte_size(),
        }
    }

    /// Incrementally prefill `prompt_ids` reusing any matching cached prefix in `cache`!
    /// Returns `(reused_tokens, newly_prefilled_tokens)` and guarantees `sc.logits` holds the
    /// exact next-token logits after the final prompt token.
    pub fn prefill_incremental(
        &self,
        prompt_ids: &[u32],
        cache: &mut GgufKvCache,
        sc: &mut ForwardScratch,
        pool: &TmacPool,
    ) -> (usize, usize) {
        if prompt_ids.is_empty() {
            return (0, 0);
        }
        // Always evaluate at least the final prompt token so `sc.logits` is fresh!
        let max_reuse = prompt_ids.len().saturating_sub(1);
        let reuse = cache.common_prefix_len(prompt_ids).min(max_reuse);
        cache.truncate(reuse);
        let new_count = prompt_ids.len() - reuse;
        for (offset, &tid) in prompt_ids[reuse..].iter().enumerate() {
            let pos = reuse + offset;
            let is_last = pos + 1 == prompt_ids.len();
            self.forward_token_pooled(tid, pos, cache, sc, pool, is_last);
        }
        (reuse, new_count)
    }

    /// Zero-allocation single-token forward pass using persistent `TmacPool`.
    /// When `compute_logits` is `false` (intermediate prefill tokens), skips the 128k `lm_head`
    /// matmul completely for ~2x faster prompt prefill!
    pub fn forward_token_pooled(
        &self,
        token_id: u32,
        pos: usize,
        cache: &mut GgufKvCache,
        sc: &mut ForwardScratch,
        pool: &TmacPool,
        compute_logits: bool,
    ) {
        let d = self.cfg.d_model;
        let head_dim = d / self.cfg.n_heads;
        let kv_dim = self.cfg.n_kv_heads * head_dim;
        let kv_group = self.cfg.n_heads / self.cfg.n_kv_heads;
        let inv_sqrt_hd = 1.0f32 / (head_dim as f32).sqrt();

        let tid = (token_id as usize).min(self.cfg.vocab_size - 1);
        match &self.token_embd {
            EmbeddingTable::F16(v) => {
                let emb_row = &v[tid * d..(tid + 1) * d];
                for i in 0..d {
                    sc.x[i] = f16_to_f32(emb_row[i]);
                }
            }
            EmbeddingTable::Q8(q) => {
                q.dequant_row(tid, &mut sc.x);
            }
        }
        cache.tokens.push(token_id);

        for (li, blk) in self.layers.iter().enumerate() {
            rms_norm_weighted(&sc.x, &blk.attn_norm, self.cfg.rms_eps, &mut sc.xn);
            pool.gemv(&blk.wq, &sc.xn, &mut sc.q);
            pool.gemv(&blk.wk, &sc.xn, &mut sc.k);
            pool.gemv(&blk.wv, &sc.xn, &mut sc.v);

            apply_rope(&mut sc.q, self.cfg.n_heads, head_dim, pos, self.cfg.rope_theta, self.cfg.neox_rope);
            apply_rope(&mut sc.k, self.cfg.n_kv_heads, head_dim, pos, self.cfg.rope_theta, self.cfg.neox_rope);

            cache.k[li].push(sc.k[..kv_dim].to_vec());
            cache.v[li].push(sc.v[..kv_dim].to_vec());

            let seq_len = cache.k[li].len();
            sc.attn.fill(0.0);
            sc.scores.resize(seq_len, 0.0);
            for h in 0..self.cfg.n_heads {
                let q_off = h * head_dim;
                let kv_h = h / kv_group;
                let kv_off = kv_h * head_dim;
                let mut max_s = f32::NEG_INFINITY;
                for t in 0..seq_len {
                    let kt = &cache.k[li][t][kv_off..kv_off + head_dim];
                    let mut dot = 0.0f32;
                    for i in 0..head_dim {
                        dot += sc.q[q_off + i] * kt[i];
                    }
                    let s = dot * inv_sqrt_hd;
                    sc.scores[t] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_e = 0.0f32;
                for s in &mut sc.scores[..seq_len] {
                    *s = (*s - max_s).exp();
                    sum_e += *s;
                }
                let inv_sum = 1.0 / sum_e;
                for t in 0..seq_len {
                    let vt = &cache.v[li][t][kv_off..kv_off + head_dim];
                    let w = sc.scores[t] * inv_sum;
                    for i in 0..head_dim {
                        sc.attn[q_off + i] += w * vt[i];
                    }
                }
            }

            if let Some(sub) = &blk.attn_sub_norm {
                rms_norm_weighted(&sc.attn, sub, self.cfg.rms_eps, &mut sc.attn_n);
                pool.gemv(&blk.wo, &sc.attn_n, &mut sc.proj);
            } else {
                pool.gemv(&blk.wo, &sc.attn, &mut sc.proj);
            }
            for i in 0..d {
                sc.x[i] += sc.proj[i];
            }

            rms_norm_weighted(&sc.x, &blk.ffn_norm, self.cfg.rms_eps, &mut sc.xn);
            pool.gemv(&blk.w_gate, &sc.xn, &mut sc.gate);
            pool.gemv(&blk.w_up, &sc.xn, &mut sc.up);
            for i in 0..self.cfg.d_ff {
                let act = if self.cfg.use_relu2 {
                    let r = sc.gate[i].max(0.0);
                    r * r
                } else {
                    sc.gate[i] / (1.0 + (-sc.gate[i]).exp())
                };
                sc.gate[i] = act * sc.up[i];
            }
            if let Some(sub) = &blk.ffn_sub_norm {
                rms_norm_weighted(&sc.gate, sub, self.cfg.rms_eps, &mut sc.ff_n);
                pool.gemv(&blk.w_down, &sc.ff_n, &mut sc.proj);
            } else {
                pool.gemv(&blk.w_down, &sc.gate, &mut sc.proj);
            }
            for i in 0..d {
                sc.x[i] += sc.proj[i];
            }
        }

        if !compute_logits {
            return;
        }
        rms_norm_weighted(&sc.x, &self.output_norm, self.cfg.rms_eps, &mut sc.xn);
        if let Some(head) = &self.lm_head {
            pool.gemv(head, &sc.xn, &mut sc.logits);
        } else {
            match &self.token_embd {
                EmbeddingTable::F16(v) => {
                    pool.gemv_f16(v, self.cfg.vocab_size, d, &sc.xn, &mut sc.logits);
                }
                EmbeddingTable::Q8(q) => {
                    pool.gemv_q8(q, &sc.xn, &mut sc.logits);
                }
            }
        }
    }

    /// Convenience single-token forward pass (allocates a temporary pool/scratch).
    pub fn forward_token(&self, token_id: u32, pos: usize, cache: &mut GgufKvCache, threads: usize) -> Vec<f32> {
        let pool = TmacPool::new(threads);
        let mut sc = ForwardScratch::new(&self.cfg);
        self.forward_token_pooled(token_id, pos, cache, &mut sc, &pool, true);
        sc.logits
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
        for &x in v {
            b.extend_from_slice(&x.to_le_bytes());
        }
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
        let s = (l as u64 + 1) * 1000;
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
        let tmp = std::env::temp_dir().join("bitnet_tryte_test_demo.gguf");
        let nbytes = export_demo_bitnet_gguf(&tmp).unwrap();
        assert!(nbytes > 100_000);
        let model = GgufBitnetModel::load(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);

        assert_eq!(model.cfg.n_layers, 2);
        assert_eq!(model.cfg.d_model, 256);
        assert_eq!(model.cfg.n_heads, 4);
        assert_eq!(model.cfg.n_kv_heads, 2);
        assert!(model.cfg.use_relu2);

        let prompt_ids = model.tokenizer.encode("Tryte BitNet 1.58", true);
        let mut cache = GgufKvCache::new(model.cfg.n_layers);
        let pool = TmacPool::new(2);
        let mut sc = ForwardScratch::new(&model.cfg);
        for (pos, &tid) in prompt_ids.iter().enumerate() {
            let is_last = pos + 1 == prompt_ids.len();
            model.forward_token_pooled(tid, pos, &mut cache, &mut sc, &pool, is_last);
        }
        assert_eq!(sc.logits.len(), model.cfg.vocab_size);
        assert!(sc.logits.iter().all(|v| v.is_finite()));
        let sampler = SamplerConfig { temperature: 0.7, top_k: 20, top_p: 0.9, repeat_penalty: 1.1, seed: 7 };
        let mut rng = sampler.seed;
        let next = sample_token(&sc.logits, &prompt_ids, &sampler, &mut rng);
        assert!((next as usize) < model.cfg.vocab_size);

        // Verify incremental prefix-matched KV reuse matches a fresh full prefill bit-for-bit!
        let extended = model.tokenizer.encode("Tryte BitNet 1.58 ternary", true);
        let (reused, new_toks) = model.prefill_incremental(&extended, &mut cache, &mut sc, &pool);
        assert_eq!(reused, prompt_ids.len());
        assert_eq!(new_toks, extended.len() - prompt_ids.len());
        let logits_inc = sc.logits.clone();

        let mut fresh_cache = GgufKvCache::new(model.cfg.n_layers);
        let (reused_fresh, new_fresh) = model.prefill_incremental(&extended, &mut fresh_cache, &mut sc, &pool);
        assert_eq!(reused_fresh, 0);
        assert_eq!(new_fresh, extended.len());
        assert_eq!(logits_inc, sc.logits, "incremental KV reuse must match fresh prefill bit-for-bit!");
    }
}
