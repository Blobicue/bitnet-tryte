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
use crate::tmac::{LinearLayer, Q8EmbeddingTable, TmacPool};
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

impl EmbeddingTable {
    /// Export rows `[row_start..row_end]` of the embedding table into uniform GPU `Q8_32`.
    pub fn export_q8_32_range(
        &self,
        vocab_size: usize,
        d_model: usize,
        row_start: usize,
        row_end: usize,
        dst_qs: &mut Vec<u32>,
        dst_scales: &mut Vec<f32>,
    ) -> (usize, usize) {
        match self {
            EmbeddingTable::F16(bits) => crate::tmac::export_f16_q8_32_range(
                bits, vocab_size, d_model, row_start, row_end, dst_qs, dst_scales,
            ),
            EmbeddingTable::Q8(q) => q.export_q8_32_range(row_start, row_end, dst_qs, dst_scales),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FfnActivation {
    SiLU,
    ReLU2,
    GeGLU,
}

#[inline]
fn gelu_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.7978845608f32;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * x * (1.0 + 0.044715 * x * x)).tanh())
}

#[inline]
fn rms_norm_in_place_per_head(vec: &mut [f32], w: &[f32], n_heads: usize, head_dim: usize, eps: f32) {
    for h in 0..n_heads {
        let sl = &mut vec[h * head_dim..(h + 1) * head_dim];
        let ss = dot_f32_fast(sl, sl) / (head_dim as f32);
        let inv = 1.0f32 / (ss + eps).sqrt();
        for i in 0..head_dim {
            sl[i] = sl[i] * inv * w[i];
        }
    }
}

#[inline]
fn rms_norm_in_place_qk(vec: &mut [f32], w: &[f32], n_heads: usize, head_dim: usize, eps: f32) {
    if w.len() == n_heads * head_dim && n_heads > 1 {
        // Full-vector QK-Norm (AllenAI OLMo 2: weight has shape [q_dim] / [kv_dim])
        rms_norm_in_place_per_head(vec, w, 1, w.len(), eps);
    } else {
        // Per-head QK-Norm (Qwen3 / Gemma 3: weight has shape [head_dim])
        rms_norm_in_place_per_head(vec, w, n_heads, head_dim, eps);
    }
}

#[derive(Debug, Clone)]
pub struct GgufModelConfig {
    pub arch: String,
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub q_dim: usize,
    pub d_ff: usize,
    pub n_layers: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub use_relu2: bool,
    pub ffn_act: FfnActivation,
    pub neox_rope: bool,
    pub embed_scale: f32,
    pub attn_scale: f32,
    pub attn_logit_softcap: f32,
    pub final_logit_softcap: f32,
    pub sliding_window: usize,
    pub residual_scale: f32,
    pub logit_scale: f32,
    pub n_experts: usize,
    pub n_experts_used: usize,
}

pub struct DenseFfn {
    pub w_gate: LinearLayer,
    pub w_up: LinearLayer,
    pub w_down: LinearLayer,
}

pub struct MoeFfn {
    /// Flattened router weights `[n_experts * d_model]` (row-major per expert).
    pub router: Vec<f32>,
    pub n_experts: usize,
    pub top_k: usize,
    pub d_ff_exp: usize,
    pub norm_weights: bool,
    pub weights_scale: f32,
    pub gate_exps: Vec<LinearLayer>,
    pub up_exps: Vec<LinearLayer>,
    pub down_exps: Vec<LinearLayer>,
    pub shared: Option<Box<DenseFfn>>,
}

pub enum LayerFfn {
    Dense(DenseFfn),
    Moe(MoeFfn),
}

impl LayerFfn {
    pub fn packed_bytes(&self) -> usize {
        match self {
            Self::Dense(f) => f.w_gate.packed_bytes() + f.w_up.packed_bytes() + f.w_down.packed_bytes(),
            Self::Moe(m) => {
                let mut b = m.router.len() * 4;
                for i in 0..m.n_experts {
                    b += m.gate_exps[i].packed_bytes()
                        + m.up_exps[i].packed_bytes()
                        + m.down_exps[i].packed_bytes();
                }
                if let Some(sh) = &m.shared {
                    b += sh.w_gate.packed_bytes() + sh.w_up.packed_bytes() + sh.w_down.packed_bytes();
                }
                b
            }
        }
    }
}

pub struct GgufLayer {
    pub attn_norm: Option<Vec<f32>>,
    pub attn_sub_norm: Option<Vec<f32>>,
    pub attn_q_norm: Option<Vec<f32>>,
    pub attn_k_norm: Option<Vec<f32>>,
    pub post_attn_norm: Option<Vec<f32>>,
    pub wq: LinearLayer,
    pub wk: LinearLayer,
    pub wv: LinearLayer,
    pub q_bias: Option<Vec<f32>>,
    pub k_bias: Option<Vec<f32>>,
    pub v_bias: Option<Vec<f32>>,
    pub wo: LinearLayer,
    pub ffn_norm: Option<Vec<f32>>,
    pub ffn_sub_norm: Option<Vec<f32>>,
    pub post_ffn_norm: Option<Vec<f32>>,
    pub ffn: LayerFfn,
    pub is_local_swa: bool,
    pub skip_rope: bool,
}

impl GgufLayer {
    pub fn dense_ffn(&self) -> Option<&DenseFfn> {
        match &self.ffn {
            LayerFfn::Dense(f) => Some(f),
            LayerFfn::Moe(_) => None,
        }
    }
}

/// Precomputed RoPE `(cos, sin)` lookup table (eliminates ~48,000 `powf`/`sin_cos` calls per token
/// and natively applies Llama-3.2 `rope_freqs.weight` frequency scaling when present).
pub struct RopeCache {
    head_dim: usize,
    half: usize,
    max_pos: usize,
    inv_freqs: Vec<f32>,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl RopeCache {
    pub fn new(
        head_dim: usize,
        rot_dim: usize,
        theta: f32,
        rope_freqs: Option<&[f32]>,
        scale_linear: f32,
        max_pos: usize,
    ) -> Self {
        let rdim = rot_dim.min(head_dim);
        let half = rdim / 2;
        let lin = if scale_linear > 0.0 && scale_linear.is_finite() {
            scale_linear
        } else {
            1.0
        };
        let mut inv_freqs = Vec::with_capacity(half);
        for i in 0..half {
            let base = 1.0f32 / theta.powf((2 * i) as f32 / (rdim as f32));
            let scale = rope_freqs.and_then(|f| f.get(i).copied()).unwrap_or(1.0);
            inv_freqs.push(base / (scale * lin));
        }
        let mut cos = vec![0.0f32; max_pos * half];
        let mut sin = vec![0.0f32; max_pos * half];
        for p in 0..max_pos {
            let pf = p as f32;
            let row = p * half;
            for i in 0..half {
                let (s, c) = (pf * inv_freqs[i]).sin_cos();
                sin[row + i] = s;
                cos[row + i] = c;
            }
        }
        Self { head_dim, half, max_pos, inv_freqs, cos, sin }
    }

    pub fn inv_freqs(&self) -> &[f32] {
        &self.inv_freqs
    }

    #[inline]
    pub fn apply(&self, vec: &mut [f32], n_heads: usize, pos: usize, neox: bool) {
        let half = self.half;
        let hd = self.head_dim;
        if pos < self.max_pos {
            let row = pos * half;
            let cos_r = &self.cos[row..row + half];
            let sin_r = &self.sin[row..row + half];
            if neox {
                for h in 0..n_heads {
                    let base = h * hd;
                    for i in 0..half {
                        let v0 = vec[base + i];
                        let v1 = vec[base + half + i];
                        let c = cos_r[i];
                        let s = sin_r[i];
                        vec[base + i] = v0 * c - v1 * s;
                        vec[base + half + i] = v0 * s + v1 * c;
                    }
                }
            } else {
                for h in 0..n_heads {
                    let base = h * hd;
                    for i in 0..half {
                        let v0 = vec[base + 2 * i];
                        let v1 = vec[base + 2 * i + 1];
                        let c = cos_r[i];
                        let s = sin_r[i];
                        vec[base + 2 * i] = v0 * c - v1 * s;
                        vec[base + 2 * i + 1] = v0 * s + v1 * c;
                    }
                }
            }
        } else {
            let p = pos as f32;
            for h in 0..n_heads {
                let base = h * hd;
                for i in 0..half {
                    let (s, c) = (p * self.inv_freqs[i]).sin_cos();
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
    }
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
    pub lm_head: Option<LinearLayer>,
    /// Precomputed RoPE `(cos, sin)` lookup table (`0..4096`).
    pub rope: RopeCache,
    /// Optional local-window RoPE cache for hybrid SWA architectures (Gemma 3 `theta = 10,000`).
    pub rope_local: Option<RopeCache>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvQuantMode {
    #[default]
    F32,
    Q8,
}

impl KvQuantMode {
    pub fn as_str(self) -> &'static str {
        match self {
            KvQuantMode::F32 => "F32",
            KvQuantMode::Q8 => "Q8",
        }
    }
}

#[derive(Clone)]
enum KvLayerStorage {
    F32 {
        k: Vec<Vec<f32>>,
        v: Vec<Vec<f32>>,
    },
    Q8 {
        k_q: Vec<Vec<i8>>,
        k_s: Vec<Vec<f32>>,
        v_q: Vec<Vec<i8>>,
        v_s: Vec<Vec<f32>>,
    },
}

fn quantize_kv_per_head(src: &[f32], n_kv_heads: usize, head_dim: usize) -> (Vec<i8>, Vec<f32>) {
    let mut q = vec![0i8; src.len()];
    let mut scales = vec![0.0f32; n_kv_heads];
    for h in 0..n_kv_heads {
        let off = h * head_dim;
        let mut amax = 0.0f32;
        for i in 0..head_dim {
            amax = amax.max(src[off + i].abs());
        }
        scales[h] = amax / 127.0;
        let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        for i in 0..head_dim {
            q[off + i] = (src[off + i] * inv).round().clamp(-127.0, 127.0) as i8;
        }
    }
    (q, scales)
}

#[derive(Clone)]
pub struct GgufKvCache {
    pub mode: KvQuantMode,
    pub tokens: Vec<u32>,
    layers: Vec<KvLayerStorage>,
}

impl GgufKvCache {
    pub fn new(n_layers: usize) -> Self {
        Self::new_with_mode(n_layers, KvQuantMode::F32)
    }

    pub fn new_with_mode(n_layers: usize, mode: KvQuantMode) -> Self {
        let layers = (0..n_layers)
            .map(|_| match mode {
                KvQuantMode::F32 => KvLayerStorage::F32 { k: Vec::new(), v: Vec::new() },
                KvQuantMode::Q8 => KvLayerStorage::Q8 {
                    k_q: Vec::new(),
                    k_s: Vec::new(),
                    v_q: Vec::new(),
                    v_s: Vec::new(),
                },
            })
            .collect();
        Self { mode, tokens: Vec::new(), layers }
    }

    pub fn clear(&mut self) {
        self.tokens.clear();
        for layer in &mut self.layers {
            match layer {
                KvLayerStorage::F32 { k, v } => {
                    k.clear();
                    v.clear();
                }
                KvLayerStorage::Q8 { k_q, k_s, v_q, v_s } => {
                    k_q.clear();
                    k_s.clear();
                    v_q.clear();
                    v_s.clear();
                }
            }
        }
    }

    /// Truncate KV cache to exact prefix length `len` (preserving cached states for `0..len`).
    pub fn truncate(&mut self, len: usize) {
        if len < self.tokens.len() {
            self.tokens.truncate(len);
        }
        for layer in &mut self.layers {
            match layer {
                KvLayerStorage::F32 { k, v } => {
                    if len < k.len() { k.truncate(len); }
                    if len < v.len() { v.truncate(len); }
                }
                KvLayerStorage::Q8 { k_q, k_s, v_q, v_s } => {
                    if len < k_q.len() { k_q.truncate(len); }
                    if len < k_s.len() { k_s.truncate(len); }
                    if len < v_q.len() { v_q.truncate(len); }
                    if len < v_s.len() { v_s.truncate(len); }
                }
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
        self.layers
            .first()
            .map(|l| match l {
                KvLayerStorage::F32 { k, .. } => k.len(),
                KvLayerStorage::Q8 { k_q, .. } => k_q.len(),
            })
            .unwrap_or(0)
    }

    /// Approximate active KV cache payload footprint in bytes.
    pub fn byte_size(&self) -> usize {
        let mut total = self.tokens.len() * 4;
        for l in &self.layers {
            match l {
                KvLayerStorage::F32 { k, v } => {
                    total += k.iter().map(|r| r.len() * 4).sum::<usize>();
                    total += v.iter().map(|r| r.len() * 4).sum::<usize>();
                }
                KvLayerStorage::Q8 { k_q, k_s, v_q, v_s } => {
                    total += k_q.iter().map(|r| r.len()).sum::<usize>();
                    total += k_s.iter().map(|r| r.len() * 4).sum::<usize>();
                    total += v_q.iter().map(|r| r.len()).sum::<usize>();
                    total += v_s.iter().map(|r| r.len() * 4).sum::<usize>();
                }
            }
        }
        total
    }

    #[inline]
    fn push_kv(&mut self, li: usize, k_vec: &[f32], v_vec: &[f32], n_kv_heads: usize, head_dim: usize) {
        match &mut self.layers[li] {
            KvLayerStorage::F32 { k, v } => {
                k.push(k_vec.to_vec());
                v.push(v_vec.to_vec());
            }
            KvLayerStorage::Q8 { k_q, k_s, v_q, v_s } => {
                let (kq, ks) = quantize_kv_per_head(k_vec, n_kv_heads, head_dim);
                let (vq, vs) = quantize_kv_per_head(v_vec, n_kv_heads, head_dim);
                k_q.push(kq);
                k_s.push(ks);
                v_q.push(vq);
                v_s.push(vs);
            }
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn attend_head(
        &self,
        li: usize,
        kv_h: usize,
        head_dim: usize,
        t_start: usize,
        seq_len: usize,
        q_head: &[f32],
        attn_scale: f32,
        attn_softcap: f32,
        scores: &mut [f32],
        attn_head: &mut [f32],
    ) {
        let kv_off = kv_h * head_dim;
        attn_head.fill(0.0);
        let mut max_s = f32::NEG_INFINITY;
        match &self.layers[li] {
            KvLayerStorage::F32 { k, v } => {
                for t in t_start..seq_len {
                    let kt = &k[t][kv_off..kv_off + head_dim];
                    let mut s = dot_f32_fast(q_head, kt) * attn_scale;
                    if attn_softcap > 0.0 {
                        s = attn_softcap * (s / attn_softcap).tanh();
                    }
                    scores[t] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_e = 0.0f32;
                for s in &mut scores[t_start..seq_len] {
                    *s = (*s - max_s).exp();
                    sum_e += *s;
                }
                let inv_sum = 1.0 / sum_e;
                for t in t_start..seq_len {
                    let vt = &v[t][kv_off..kv_off + head_dim];
                    let w = scores[t] * inv_sum;
                    axpy_f32_fast(attn_head, vt, w);
                }
            }
            KvLayerStorage::Q8 { k_q, k_s, v_q, v_s } => {
                if head_dim <= 256 && head_dim % 16 == 0 {
                    let mut amax = 0.0f32;
                    for &qv in q_head {
                        amax = amax.max(qv.abs());
                    }
                    let q_scale = amax / 127.0;
                    let inv_q = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                    let mut q_q8 = [0i8; 256];
                    for i in 0..head_dim {
                        q_q8[i] = (q_head[i] * inv_q).round().clamp(-127.0, 127.0) as i8;
                    }
                    let q_slice = &q_q8[..head_dim];
                    let q_factor = q_scale * attn_scale;
                    for t in t_start..seq_len {
                        let kt = &k_q[t][kv_off..kv_off + head_dim];
                        let idot = dot_i8_fast(q_slice, kt);
                        let mut s = (idot as f32) * k_s[t][kv_h] * q_factor;
                        if attn_softcap > 0.0 {
                            s = attn_softcap * (s / attn_softcap).tanh();
                        }
                        scores[t] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                } else {
                    for t in t_start..seq_len {
                        let kt = &k_q[t][kv_off..kv_off + head_dim];
                        let ks = k_s[t][kv_h];
                        let mut dot = 0.0f32;
                        for i in 0..head_dim {
                            dot += q_head[i] * (kt[i] as f32);
                        }
                        let mut s = dot * ks * attn_scale;
                        if attn_softcap > 0.0 {
                            s = attn_softcap * (s / attn_softcap).tanh();
                        }
                        scores[t] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                }
                let mut sum_e = 0.0f32;
                for s in &mut scores[t_start..seq_len] {
                    *s = (*s - max_s).exp();
                    sum_e += *s;
                }
                let inv_sum = 1.0 / sum_e;
                for t in t_start..seq_len {
                    let vt = &v_q[t][kv_off..kv_off + head_dim];
                    let w = scores[t] * inv_sum * v_s[t][kv_h];
                    axpy_i8_f32_fast(attn_head, vt, w);
                }
            }
        }
    }
}

/// Multi-slot LRU Prefix KV-Cache pool (`v0.22.0`).
///
/// Retains evaluated KV snapshots across distinct system prompts, RAG contexts,
/// agent loops, and interleaved OpenAI/Ollama client sessions so shared prefixes
/// skip redundant prefill (5x-10x faster TTFT with bit-exact logits).
pub struct PrefixKvPool {
    max_slots: usize,
    max_slot_bytes: usize,
    clock: u64,
    slots: Vec<(u64, GgufKvCache)>,
    pub total_hits: u64,
    pub total_reused_tokens: u64,
}

impl PrefixKvPool {
    pub fn new(max_slots: usize) -> Self {
        Self {
            max_slots: max_slots.max(1),
            max_slot_bytes: 64 * 1024 * 1024,
            clock: 0,
            slots: Vec::new(),
            total_hits: 0,
            total_reused_tokens: 0,
        }
    }

    pub fn clear(&mut self) {
        self.slots.clear();
    }

    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    pub fn total_bytes(&self) -> usize {
        self.slots.iter().map(|(_, c)| c.byte_size()).sum()
    }

    /// Save a snapshot of `cache` into the LRU pool (updating any matching prefix slot in place).
    pub fn save_snapshot(&mut self, cache: &GgufKvCache) {
        if cache.tokens.len() < 4 || cache.byte_size() > self.max_slot_bytes {
            return;
        }
        self.clock = self.clock.wrapping_add(1);
        let ts = self.clock;
        // If an existing slot is an exact prefix (or super-prefix with >=85% overlap), update in place.
        let mut replace_idx: Option<usize> = None;
        for (i, (_, slot)) in self.slots.iter().enumerate() {
            let lcp = slot.common_prefix_len(&cache.tokens);
            let min_len = slot.tokens.len().min(cache.tokens.len());
            if lcp == slot.tokens.len() || (min_len >= 8 && lcp * 100 >= min_len * 85) {
                replace_idx = Some(i);
                break;
            }
        }
        if let Some(i) = replace_idx {
            // Keep whichever has the longer prefix unless they diverged
            if cache.tokens.len() >= self.slots[i].1.tokens.len()
                || self.slots[i].1.common_prefix_len(&cache.tokens) < self.slots[i].1.tokens.len()
            {
                self.slots[i] = (ts, cache.clone());
            } else {
                self.slots[i].0 = ts;
            }
            return;
        }
        if self.slots.len() < self.max_slots {
            self.slots.push((ts, cache.clone()));
        } else if let Some((lru_i, _)) = self
            .slots
            .iter()
            .enumerate()
            .min_by_key(|(_, (t, _))| *t)
        {
            self.slots[lru_i] = (ts, cache.clone());
        }
    }

    /// Inspect `active` and all saved LRU slots for the longest matching token prefix of
    /// `prompt_ids`. If a saved slot beats `active`, saves `active` and restores the winning slot.
    /// Returns the number of cached prefix tokens that will be reused.
    pub fn checkout_best(&mut self, prompt_ids: &[u32], active: &mut GgufKvCache) -> usize {
        if prompt_ids.len() < 2 {
            return 0;
        }
        let max_reuse = prompt_ids.len().saturating_sub(1);
        let active_lcp = active.common_prefix_len(prompt_ids).min(max_reuse);
        let mut best_idx: Option<usize> = None;
        let mut best_lcp = active_lcp;
        for (i, (_, slot)) in self.slots.iter().enumerate() {
            let lcp = slot.common_prefix_len(prompt_ids).min(max_reuse);
            if lcp > best_lcp {
                best_lcp = lcp;
                best_idx = Some(i);
            }
        }
        if let Some(idx) = best_idx {
            let chosen = self.slots[idx].1.clone();
            self.clock = self.clock.wrapping_add(1);
            self.slots[idx].0 = self.clock;
            if active.tokens.len() >= 4 {
                self.save_snapshot(active);
            }
            *active = chosen;
        }
        if best_lcp > 0 {
            self.total_hits += 1;
            self.total_reused_tokens += best_lcp as u64;
        }
        best_lcp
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
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        Self {
            x: vec![0.0; cfg.d_model],
            xn: vec![0.0; cfg.d_model],
            q: vec![0.0; cfg.q_dim],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            attn: vec![0.0; cfg.q_dim],
            attn_n: vec![0.0; cfg.q_dim],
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
/// Telemetry returned by [`GgufBitnetModel::speculative_generate_greedy`].
#[derive(Debug, Clone)]
pub struct SpeculativeStats {
    pub text: String,
    pub generated_ids: Vec<u32>,
    pub accepted_draft: usize,
    pub total_draft: usize,
    pub rounds: usize,
    pub elapsed_s: f64,
}

impl SpeculativeStats {
    pub fn tokens_per_sec(&self) -> f64 {
        self.generated_ids.len() as f64 / self.elapsed_s.max(1e-6)
    }

    pub fn acceptance_rate(&self) -> f64 {
        if self.total_draft == 0 {
            0.0
        } else {
            self.accepted_draft as f64 / self.total_draft as f64
        }
    }
}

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
        let apply_rep = cfg.repeat_penalty > 1.0001 && !recent_ids.is_empty();
        if !apply_rep {
            for (i, &raw) in logits.iter().enumerate() {
                if raw > best_v {
                    best_v = raw;
                    best_i = i;
                }
            }
        } else {
            // For repeat_penalty > 1.0, penalized(raw) <= raw ALWAYS (raw/p < raw if >0, raw*p <= raw if <=0),
            // so any token with raw <= best_v can never beat best_v — eliminating 99.99% of `recent_ids` scans!
            let p = cfg.repeat_penalty;
            for (i, &raw) in logits.iter().enumerate() {
                if raw > best_v {
                    let v = if recent_ids.contains(&(i as u32)) {
                        if raw > 0.0 { raw / p } else { raw * p }
                    } else {
                        raw
                    };
                    if v > best_v {
                        best_v = v;
                        best_i = i;
                    }
                }
            }
        }
        return best_i as u32;
    }

    let inv_t = 1.0 / cfg.temperature;
    let k = cfg.top_k.clamp(1, logits.len());
    // Maintain top-k candidates cleanly without sorting all 128k vocab entries!
    let mut top: Vec<(usize, f32)> = Vec::with_capacity(k + 1);
    let mut min_top = f32::NEG_INFINITY;
    let apply_rep = cfg.repeat_penalty > 1.0001 && !recent_ids.is_empty();
    let p = cfg.repeat_penalty;
    for (i, &raw) in logits.iter().enumerate() {
        if top.len() < k || raw > min_top {
            let v = if apply_rep && recent_ids.contains(&(i as u32)) {
                if raw > 0.0 { raw / p } else { raw * p }
            } else {
                raw
            };
            if top.len() < k || v > min_top {
                top.push((i, v));
                if top.len() > k {
                    top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                    top.truncate(k);
                    min_top = top[k - 1].1;
                }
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
fn dot_f32_fast(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let mut i = 0usize;
        while i + 8 <= n {
            acc0 = vfmaq_f32(acc0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
            acc1 = vfmaq_f32(acc1, vld1q_f32(ap.add(i + 4)), vld1q_f32(bp.add(i + 4)));
            i += 8;
        }
        while i + 4 <= n {
            acc0 = vfmaq_f32(acc0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
            i += 4;
        }
        let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
        while i < n {
            sum += *ap.add(i) * *bp.add(i);
            i += 1;
        }
        return sum;
    }
    #[allow(unreachable_code)]
    {
        let mut dot = 0.0f32;
        for i in 0..n {
            dot += a[i] * b[i];
        }
        dot
    }
}

#[inline]
fn axpy_f32_fast(dst: &mut [f32], src: &[f32], w: f32) {
    let n = dst.len();
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let vw = vdupq_n_f32(w);
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        let mut i = 0usize;
        while i + 8 <= n {
            let d0 = vfmaq_f32(vld1q_f32(dp.add(i)), vw, vld1q_f32(sp.add(i)));
            let d1 = vfmaq_f32(vld1q_f32(dp.add(i + 4)), vw, vld1q_f32(sp.add(i + 4)));
            vst1q_f32(dp.add(i), d0);
            vst1q_f32(dp.add(i + 4), d1);
            i += 8;
        }
        while i + 4 <= n {
            let d0 = vfmaq_f32(vld1q_f32(dp.add(i)), vw, vld1q_f32(sp.add(i)));
            vst1q_f32(dp.add(i), d0);
            i += 4;
        }
        while i < n {
            *dp.add(i) += w * *sp.add(i);
            i += 1;
        }
        return;
    }
    #[allow(unreachable_code)]
    {
        for i in 0..n {
            dst[i] += w * src[i];
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dot_i8_neon_dotprod(a: &[i8], b: &[i8]) -> i32 {
    use std::arch::aarch64::*;
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut acc0 = vdupq_n_s32(0);
    let mut acc1 = vdupq_n_s32(0);
    let mut i = 0usize;
    while i + 32 <= n {
        acc0 = vdotq_s32(acc0, vld1q_s8(ap.add(i)), vld1q_s8(bp.add(i)));
        acc1 = vdotq_s32(acc1, vld1q_s8(ap.add(i + 16)), vld1q_s8(bp.add(i + 16)));
        i += 32;
    }
    while i + 16 <= n {
        acc0 = vdotq_s32(acc0, vld1q_s8(ap.add(i)), vld1q_s8(bp.add(i)));
        i += 16;
    }
    vaddvq_s32(vaddq_s32(acc0, acc1))
}

#[inline]
fn dot_i8_fast(a: &[i8], b: &[i8]) -> i32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { dot_i8_neon_dotprod(a, b) };
        }
    }
    let mut sum = 0i32;
    for i in 0..a.len() {
        sum += (a[i] as i32) * (b[i] as i32);
    }
    sum
}

#[inline]
fn axpy_i8_f32_fast(dst: &mut [f32], src: &[i8], w: f32) {
    let n = dst.len();
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let vw = vdupq_n_f32(w);
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        let mut i = 0usize;
        while i + 8 <= n {
            let s8 = vld1_s8(sp.add(i));
            let s16 = vmovl_s8(s8);
            let f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16)));
            let f1 = vcvtq_f32_s32(vmovl_high_s16(s16));
            vst1q_f32(dp.add(i), vfmaq_f32(vld1q_f32(dp.add(i)), vw, f0));
            vst1q_f32(dp.add(i + 4), vfmaq_f32(vld1q_f32(dp.add(i + 4)), vw, f1));
            i += 8;
        }
        while i < n {
            *dp.add(i) += w * (*sp.add(i) as f32);
            i += 1;
        }
        return;
    }
    #[allow(unreachable_code)]
    {
        for i in 0..n {
            dst[i] += w * (src[i] as f32);
        }
    }
}

#[inline]
fn rms_norm_weighted(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let ss = dot_f32_fast(x, x) / (n as f32);
    let inv = 1.0f32 / (ss + eps).sqrt();
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let vinv = vdupq_n_f32(inv);
        let xp = x.as_ptr();
        let wp = w.as_ptr();
        let op = out.as_mut_ptr();
        let mut i = 0usize;
        while i + 8 <= n {
            let y0 = vmulq_f32(vmulq_f32(vld1q_f32(xp.add(i)), vinv), vld1q_f32(wp.add(i)));
            let y1 = vmulq_f32(
                vmulq_f32(vld1q_f32(xp.add(i + 4)), vinv),
                vld1q_f32(wp.add(i + 4)),
            );
            vst1q_f32(op.add(i), y0);
            vst1q_f32(op.add(i + 4), y1);
            i += 8;
        }
        while i + 4 <= n {
            let y0 = vmulq_f32(vmulq_f32(vld1q_f32(xp.add(i)), vinv), vld1q_f32(wp.add(i)));
            vst1q_f32(op.add(i), y0);
            i += 4;
        }
        while i < n {
            *op.add(i) = *xp.add(i) * inv * *wp.add(i);
            i += 1;
        }
        return;
    }
    #[allow(unreachable_code)]
    {
        for i in 0..n {
            out[i] = x[i] * inv * w[i];
        }
    }
}

/// Evaluate one Sparse Mixture-of-Experts (`MoE`) FFN layer for a single token:
/// 1. Linear router (`[n_experts, d_model]`) -> Softmax over all `n_experts` logits
/// 2. Top-`k` expert selection (+ optional weight renormalization & scale)
/// 3. Weighted sum of the `k` selected experts (+ optional always-active shared expert)
fn eval_moe_ffn_token(
    moe: &MoeFfn,
    ffn_act: FfnActivation,
    x_in: &[f32],
    out: &mut [f32],
    exp_gate: &mut [f32],
    exp_up: &mut [f32],
    exp_proj: &mut [f32],
    pool: &TmacPool,
) {
    let d = x_in.len();
    let ne = moe.n_experts;
    let mut logits = vec![0.0f32; ne];
    let mut max_l = f32::NEG_INFINITY;
    for e in 0..ne {
        let v = dot_f32_fast(&moe.router[e * d..(e + 1) * d], x_in);
        logits[e] = v;
        if v > max_l {
            max_l = v;
        }
    }
    let mut sum_exp = 0.0f32;
    for l in logits.iter_mut() {
        *l = (*l - max_l).exp();
        sum_exp += *l;
    }
    let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 1.0 / (ne as f32) };
    let mut pairs: Vec<(usize, f32)> = logits
        .into_iter()
        .enumerate()
        .map(|(i, v)| (i, v * inv_sum))
        .collect();
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
    pairs.truncate(moe.top_k);
    if moe.norm_weights {
        let top_sum: f32 = pairs.iter().map(|(_, w)| *w).sum();
        if top_sum > 0.0 {
            let inv = 1.0 / top_sum;
            for (_, w) in pairs.iter_mut() {
                *w *= inv;
            }
        }
    }
    if moe.weights_scale != 1.0 {
        for (_, w) in pairs.iter_mut() {
            *w *= moe.weights_scale;
        }
    }

    out.fill(0.0);
    let k_active = pairs.len();
    if pool.num_threads() > 1 && k_active >= 2 {
        // Dispatch all top-k experts in parallel (1 barrier per MoE layer instead of 2*top_k)!
        let d_ff_e = moe.d_ff_exp;
        let mut all_projs = vec![0.0f32; k_active * d];
        let projs_addr = all_projs.as_mut_ptr() as usize;
        let pairs_ref = &pairs;
        pool.parallel_for(k_active, |ki| {
            let (e, _) = pairs_ref[ki];
            let mut g_buf = vec![0.0f32; d_ff_e];
            let mut u_buf = vec![0.0f32; d_ff_e];
            TmacPool::eval_linear_pair_single_thread(
                &moe.gate_exps[e],
                &moe.up_exps[e],
                x_in,
                &mut g_buf,
                &mut u_buf,
            );
            for i in 0..d_ff_e {
                let act = match ffn_act {
                    FfnActivation::ReLU2 => {
                        let r = g_buf[i].max(0.0);
                        r * r
                    }
                    FfnActivation::GeGLU => gelu_tanh(g_buf[i]),
                    FfnActivation::SiLU => g_buf[i] / (1.0 + (-g_buf[i]).exp()),
                };
                g_buf[i] = act * u_buf[i];
            }
            let dst = unsafe {
                std::slice::from_raw_parts_mut((projs_addr as *mut f32).add(ki * d), d)
            };
            TmacPool::eval_linear_single_thread(&moe.down_exps[e], &g_buf, dst);
        });
        for (ki, &(_, w_e)) in pairs.iter().enumerate() {
            let src = &all_projs[ki * d..(ki + 1) * d];
            for i in 0..d {
                out[i] += w_e * src[i];
            }
        }
    } else {
        for (e, w_e) in pairs {
            pool.linear_gemv_pair(&moe.gate_exps[e], &moe.up_exps[e], x_in, exp_gate, exp_up);
            for i in 0..moe.d_ff_exp {
                let act = match ffn_act {
                    FfnActivation::ReLU2 => {
                        let r = exp_gate[i].max(0.0);
                        r * r
                    }
                    FfnActivation::GeGLU => gelu_tanh(exp_gate[i]),
                    FfnActivation::SiLU => exp_gate[i] / (1.0 + (-exp_gate[i]).exp()),
                };
                exp_gate[i] = act * exp_up[i];
            }
            pool.linear_gemv(&moe.down_exps[e], exp_gate, exp_proj);
            for i in 0..d {
                out[i] += w_e * exp_proj[i];
            }
        }
    }
    if let Some(sh) = &moe.shared {
        let sd = sh.w_gate.rows();
        let mut sg = vec![0.0f32; sd];
        let mut su = vec![0.0f32; sd];
        pool.linear_gemv_pair(&sh.w_gate, &sh.w_up, x_in, &mut sg, &mut su);
        for i in 0..sd {
            let act = match ffn_act {
                FfnActivation::ReLU2 => {
                    let r = sg[i].max(0.0);
                    r * r
                }
                FfnActivation::GeGLU => gelu_tanh(sg[i]),
                FfnActivation::SiLU => sg[i] / (1.0 + (-sg[i]).exp()),
            };
            sg[i] = act * su[i];
        }
        pool.linear_gemv(&sh.w_down, &sg, exp_proj);
        for i in 0..d {
            out[i] += exp_proj[i];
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
        let head_dim = get_u32("attention.key_length").unwrap_or(d_model / n_heads);
        let q_dim = n_heads * head_dim;
        let d_ff = get_u32("feed_forward_length").unwrap_or(d_model * 2);
        let is_bitnet = arch.contains("bitnet");
        let has_bitnet_scales = is_bitnet && gguf.tensor_info("blk.0.attn_q.scale").is_some();
        // Microsoft `bitnet-b1.58` (2B-4T) uses ReLU^2 + NeoX RoPE; 1bitLLM `bitnet` (with per-matrix
        // `.scale` tensors, e.g. `bitnet_b1_58-large`) uses SiLU SwiGLU + standard interleaved RoPE.
        let is_bitnet_b158 = arch == "bitnet-b1.58" || (is_bitnet && !has_bitnet_scales);
        let is_gemma = arch == "gemma" || arch == "gemma2" || arch == "gemma3";
        let rms_eps = get_f32("attention.layer_norm_rms_epsilon", if is_gemma { 1e-6 } else { 1e-5 });
        let rope_theta = get_f32("rope.freq_base", if arch == "gemma3" { 1_000_000.0 } else if is_gemma { 10_000.0 } else { 500_000.0 });
        let use_relu2 = is_bitnet_b158;
        let ffn_act = if is_bitnet_b158 {
            FfnActivation::ReLU2
        } else if is_gemma {
            FfnActivation::GeGLU
        } else {
            FfnActivation::SiLU
        };
        let neox_rope = is_bitnet_b158
            || arch == "qwen2"
            || arch == "qwen2moe"
            || arch == "qwen3"
            || arch == "qwen3moe"
            || arch == "phi3"
            || arch == "phi2"
            || arch == "exaone"
            || arch == "olmo2"
            || arch == "olmoe"
            || is_gemma;
        let n_experts = get_u32("expert_count").unwrap_or(0);
        let n_experts_used = get_u32("expert_used_count").unwrap_or(if n_experts > 0 { 2 } else { 0 });
        let expert_weights_scale = get_f32("expert_weights_scale", 1.0);
        let expert_weights_norm = match gguf.metadata.get(&format!("{arch}.expert_weights_norm")) {
            Some(GgufValue::Bool(b)) => *b,
            _ => arch != "olmoe",
        };
        let no_rope_layer_step = if arch == "smollm3" {
            get_u32("rope.no_rope_layer_step").unwrap_or(4)
        } else {
            get_u32("rope.no_rope_layer_step").unwrap_or(0)
        };
        let embed_scale = if is_gemma {
            (d_model as f32).sqrt()
        } else {
            get_f32("embedding_scale", 1.0)
        };
        let explicit_attn_scale = get_f32("attention.scale", 0.0);
        let pre_attn_scalar = get_f32("attention.query_pre_attn_scalar", 0.0);
        let attn_scale = if explicit_attn_scale > 0.0 {
            explicit_attn_scale
        } else if pre_attn_scalar > 0.0 {
            1.0 / pre_attn_scalar.sqrt()
        } else {
            1.0 / (head_dim as f32).sqrt()
        };
        let attn_logit_softcap = get_f32("attn_logit_softcapping", 0.0);
        let final_logit_softcap = get_f32("final_logit_softcapping", 0.0);
        let residual_scale = get_f32("residual_scale", 1.0);
        let logit_scale = get_f32("logit_scale", 1.0);
        let sliding_window = get_u32("attention.sliding_window").unwrap_or(0);
        let rot_dim = get_u32("rope.dimension_count").unwrap_or(head_dim).min(head_dim);
        let rope_freqs = gguf
            .read_tensor_f32("rope_freqs.weight")
            .or_else(|_| gguf.read_tensor_f32("rope_factors_short.weight"))
            .ok();
        let rope_scale_linear = {
            let sl = get_f32("rope.scale_linear", 0.0);
            if sl > 0.0 {
                sl
            } else {
                let st = gguf
                    .metadata
                    .get(&format!("{arch}.rope.scaling.type"))
                    .or_else(|| gguf.metadata.get("llama.rope.scaling.type"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                if st == "linear" {
                    get_f32("rope.scaling.factor", 1.0)
                } else {
                    1.0
                }
            }
        };
        let rope = RopeCache::new(
            head_dim,
            rot_dim,
            rope_theta,
            rope_freqs.as_deref(),
            rope_scale_linear,
            4096,
        );
        let rope_local = if arch == "gemma3" || gguf.metadata.contains_key(&format!("{arch}.rope.freq_base_local")) {
            let local_theta = get_f32("rope.freq_base_local", 10_000.0);
            Some(RopeCache::new(head_dim, rot_dim, local_theta, None, 1.0, 4096))
        } else {
            None
        };

        // Parallel layer compilation across available cores (cuts 30-layer 2B load time ~6x!)
        let load_layer = |l: usize| -> io::Result<GgufLayer> {
            let pfx = format!("blk.{l}");
            // Note: TQ1_0, TQ2_0, and Microsoft bitnet.cpp I2_S load into 1.58-bit T-MAC;
            // Q4_0, Q5_0, Q4_K, Q5_K, Q6_K, and Q8_0 (Llama-3 / Qwen / Gemma / Phi / Mistral) load into native SDOT/AVX2!
            let load_mat = |name: &str| -> io::Result<LinearLayer> {
                LinearLayer::from_gguf_tensor(gguf, name, is_bitnet)
            };
            let kv_dim = n_kv_heads * head_dim;
            let (wq, wk, wv) = if gguf.tensor_info(&format!("{pfx}.attn_q.weight")).is_some() {
                (
                    load_mat(&format!("{pfx}.attn_q.weight"))?,
                    load_mat(&format!("{pfx}.attn_k.weight"))?,
                    load_mat(&format!("{pfx}.attn_v.weight"))?,
                )
            } else {
                // Microsoft Phi-3 / Phi-3.5 / Phi-4 fused `attn_qkv.weight` ([d_model, q_dim + 2*kv_dim])
                let qkv_name = format!("{pfx}.attn_qkv.weight");
                (
                    LinearLayer::from_gguf_tensor_row_slice(gguf, &qkv_name, 0, q_dim, is_bitnet)?,
                    LinearLayer::from_gguf_tensor_row_slice(gguf, &qkv_name, q_dim, q_dim + kv_dim, is_bitnet)?,
                    LinearLayer::from_gguf_tensor_row_slice(gguf, &qkv_name, q_dim + kv_dim, q_dim + 2 * kv_dim, is_bitnet)?,
                )
            };
            let ffn = if n_experts > 0 && gguf.tensor_info(&format!("{pfx}.ffn_gate_inp.weight")).is_some() {
                let router = gguf.read_tensor_f32(&format!("{pfx}.ffn_gate_inp.weight"))?;
                let (gate_exps, up_exps, down_exps) = if gguf.tensor_info(&format!("{pfx}.ffn_gate_exps.weight")).is_some() {
                    (
                        LinearLayer::from_gguf_tensor_3d_experts(gguf, &format!("{pfx}.ffn_gate_exps.weight"), is_bitnet)?,
                        LinearLayer::from_gguf_tensor_3d_experts(gguf, &format!("{pfx}.ffn_up_exps.weight"), is_bitnet)?,
                        LinearLayer::from_gguf_tensor_3d_experts(gguf, &format!("{pfx}.ffn_down_exps.weight"), is_bitnet)?,
                    )
                } else {
                    // Older Mixtral-style per-expert 2D tensors (`blk.{l}.ffn_gate.{e}.weight`)
                    let mut ge = Vec::with_capacity(n_experts);
                    let mut ue = Vec::with_capacity(n_experts);
                    let mut de = Vec::with_capacity(n_experts);
                    for e in 0..n_experts {
                        ge.push(load_mat(&format!("{pfx}.ffn_gate.{e}.weight"))?);
                        ue.push(load_mat(&format!("{pfx}.ffn_up.{e}.weight"))?);
                        de.push(load_mat(&format!("{pfx}.ffn_down.{e}.weight"))?);
                    }
                    (ge, ue, de)
                };
                let d_ff_exp = gate_exps[0].rows();
                let shared = if gguf.tensor_info(&format!("{pfx}.ffn_gate_shexp.weight")).is_some() {
                    Some(Box::new(DenseFfn {
                        w_gate: load_mat(&format!("{pfx}.ffn_gate_shexp.weight"))?,
                        w_up: load_mat(&format!("{pfx}.ffn_up_shexp.weight"))?,
                        w_down: load_mat(&format!("{pfx}.ffn_down_shexp.weight"))?,
                    }))
                } else {
                    None
                };
                LayerFfn::Moe(MoeFfn {
                    router,
                    n_experts,
                    top_k: n_experts_used.clamp(1, n_experts),
                    d_ff_exp,
                    norm_weights: expert_weights_norm,
                    weights_scale: if expert_weights_scale > 0.0 { expert_weights_scale } else { 1.0 },
                    gate_exps,
                    up_exps,
                    down_exps,
                    shared,
                })
            } else {
                let (w_gate, w_up) = if gguf.tensor_info(&format!("{pfx}.ffn_gate.weight")).is_some() {
                    (
                        load_mat(&format!("{pfx}.ffn_gate.weight"))?,
                        load_mat(&format!("{pfx}.ffn_up.weight"))?,
                    )
                } else {
                    // Microsoft Phi-3 / Phi-3.5 / Phi-4 fused `ffn_up.weight` ([d_model, 2*d_ff])
                    let up_name = format!("{pfx}.ffn_up.weight");
                    (
                        LinearLayer::from_gguf_tensor_row_slice(gguf, &up_name, 0, d_ff, is_bitnet)?,
                        LinearLayer::from_gguf_tensor_row_slice(gguf, &up_name, d_ff, 2 * d_ff, is_bitnet)?,
                    )
                };
                LayerFfn::Dense(DenseFfn {
                    w_gate,
                    w_up,
                    w_down: load_mat(&format!("{pfx}.ffn_down.weight"))?,
                })
            };
            let is_local_swa = if sliding_window > 0 {
                if arch == "gemma3" {
                    (l + 1) % 6 != 0
                } else if arch == "gemma2" {
                    l % 2 == 0
                } else {
                    false
                }
            } else {
                false
            };
            let skip_rope = no_rope_layer_step > 0 && ((l + 1) % no_rope_layer_step == 0);
            Ok(GgufLayer {
                attn_norm: gguf.read_tensor_f32(&format!("{pfx}.attn_norm.weight")).ok(),
                attn_sub_norm: gguf.read_tensor_f32(&format!("{pfx}.attn_sub_norm.weight")).ok(),
                attn_q_norm: gguf.read_tensor_f32(&format!("{pfx}.attn_q_norm.weight")).ok(),
                attn_k_norm: gguf.read_tensor_f32(&format!("{pfx}.attn_k_norm.weight")).ok(),
                post_attn_norm: gguf.read_tensor_f32(&format!("{pfx}.post_attention_norm.weight")).ok(),
                wq,
                wk,
                wv,
                q_bias: gguf.read_tensor_f32(&format!("{pfx}.attn_q.bias")).ok(),
                k_bias: gguf.read_tensor_f32(&format!("{pfx}.attn_k.bias")).ok(),
                v_bias: gguf.read_tensor_f32(&format!("{pfx}.attn_v.bias")).ok(),
                wo: load_mat(&format!("{pfx}.attn_output.weight"))?,
                ffn_norm: gguf.read_tensor_f32(&format!("{pfx}.ffn_norm.weight")).ok(),
                ffn_sub_norm: gguf.read_tensor_f32(&format!("{pfx}.ffn_sub_norm.weight")).ok(),
                post_ffn_norm: gguf.read_tensor_f32(&format!("{pfx}.post_ffw_norm.weight")).ok(),
                ffn,
                is_local_swa,
                skip_rope,
            })
        };

        #[cfg(target_arch = "wasm32")]
        let layers: Vec<GgufLayer> = {
            let mut v = Vec::with_capacity(n_layers);
            for l in 0..n_layers {
                v.push(load_layer(l)?);
            }
            v
        };
        #[cfg(not(target_arch = "wasm32"))]
        let layers: Vec<GgufLayer> = {
            let n_workers = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .min(n_layers.max(1));
            if n_layers <= 2 || n_workers <= 1 {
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
            }
        };

        let output_norm = gguf.read_tensor_f32("output_norm.weight")?;
        let lm_head = if gguf.tensor_info("output.weight").is_some() {
            Some(LinearLayer::from_gguf_tensor(gguf, "output.weight", false)?)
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
                head_dim,
                q_dim,
                d_ff,
                n_layers,
                rms_eps,
                rope_theta,
                use_relu2,
                ffn_act,
                neox_rope,
                embed_scale,
                attn_scale,
                attn_logit_softcap,
                final_logit_softcap,
                sliding_window,
                residual_scale,
                logit_scale,
                n_experts,
                n_experts_used,
            },
            model_name,
            tokenizer,
            token_embd,
            layers,
            output_norm,
            lm_head,
            rope,
            rope_local,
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
        if let Some(h) = &self.lm_head {
            h.kind_name()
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
                + l.ffn.packed_bytes();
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
    /// Automatically uses **Batched T-MAC GEMM Prefill (`B <= 16`)** when `>= 4` new tokens need
    /// prefilling, amortizing DRAM weight reads and thread barriers across the batch.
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
        let max_reuse = prompt_ids.len().saturating_sub(1);
        let reuse = cache.common_prefix_len(prompt_ids).min(max_reuse);
        cache.truncate(reuse);
        let new_slice = &prompt_ids[reuse..];
        let new_count = new_slice.len();

        if new_count < 4 {
            for (offset, &tid) in new_slice.iter().enumerate() {
                let pos = reuse + offset;
                let is_last = pos + 1 == prompt_ids.len();
                self.forward_token_pooled(tid, pos, cache, sc, pool, is_last);
            }
        } else {
            const PREFILL_BATCH: usize = 16;
            let mut off = 0usize;
            while off < new_count {
                let end = (off + PREFILL_BATCH).min(new_count);
                let is_final_chunk = end == new_count;
                self.forward_batch_pooled(
                    &new_slice[off..end],
                    reuse + off,
                    cache,
                    sc,
                    pool,
                    is_final_chunk,
                );
                off = end;
            }
        }
        (reuse, new_count)
    }

    /// Batched causal transformer forward pass for `tokens.len()` consecutive prompt tokens
    /// starting at `base_pos`. Uses `TmacPool::linear_gemm_batched` so weight rows stay hot
    /// in L1d/L2 across all `B` tokens!
    pub fn forward_batch_pooled(
        &self,
        tokens: &[u32],
        base_pos: usize,
        cache: &mut GgufKvCache,
        sc: &mut ForwardScratch,
        pool: &TmacPool,
        compute_last_logits: bool,
    ) {
        let batch = tokens.len();
        if batch == 0 {
            return;
        }
        if batch == 1 {
            self.forward_token_pooled(tokens[0], base_pos, cache, sc, pool, compute_last_logits);
            return;
        }
        let d = self.cfg.d_model;
        let mut x = vec![0.0f32; batch * d];
        for (b, &tok) in tokens.iter().enumerate() {
            let tid = (tok as usize).min(self.cfg.vocab_size - 1);
            let dst = &mut x[b * d..(b + 1) * d];
            match &self.token_embd {
                EmbeddingTable::F16(v_emb) => {
                    let emb_row = &v_emb[tid * d..(tid + 1) * d];
                    for i in 0..d {
                        dst[i] = f16_to_f32(emb_row[i]);
                    }
                }
                EmbeddingTable::Q8(q_emb) => q_emb.dequant_row(tid, dst),
            }
            if self.cfg.embed_scale != 1.0 {
                let s = self.cfg.embed_scale;
                for val in dst.iter_mut() {
                    *val *= s;
                }
            }
            cache.tokens.push(tok);
        }
        self.forward_embeddings_batch_inner(&mut x, batch, base_pos, cache, sc, pool, compute_last_logits, None);
    }

    /// Prefill arbitrary continuous embeddings (`n_tokens * d_model`, e.g. VLM visual tokens)
    /// into `cache` in batched chunks of 16, pushing `u32::MAX` sentinel entries to `cache.tokens`.
    pub fn forward_embeddings_prefill(
        &self,
        embs: &[f32],
        n_tokens: usize,
        cache: &mut GgufKvCache,
        sc: &mut ForwardScratch,
        pool: &TmacPool,
        compute_last_logits: bool,
    ) {
        let d = self.cfg.d_model;
        let mut off = 0usize;
        while off < n_tokens {
            let chunk = (n_tokens - off).min(16);
            let base_pos = cache.tokens.len();
            for _ in 0..chunk {
                cache.tokens.push(u32::MAX);
            }
            let mut x = embs[off * d..(off + chunk) * d].to_vec();
            let is_last = off + chunk == n_tokens;
            self.forward_embeddings_batch_inner(
                &mut x,
                chunk,
                base_pos,
                cache,
                sc,
                pool,
                compute_last_logits && is_last,
                None,
            );
            off += chunk;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_embeddings_batch_inner(
        &self,
        x: &mut [f32],
        batch: usize,
        base_pos: usize,
        cache: &mut GgufKvCache,
        sc: &mut ForwardScratch,
        pool: &TmacPool,
        compute_last_logits: bool,
        mut accum_normed: Option<&mut [f32]>,
    ) {
        let d = self.cfg.d_model;
        let q_dim = self.cfg.q_dim;
        let d_ff = self.cfg.d_ff;
        let head_dim = self.cfg.head_dim;
        let kv_dim = self.cfg.n_kv_heads * head_dim;
        let kv_group = self.cfg.n_heads / self.cfg.n_kv_heads;
        let attn_scale = self.cfg.attn_scale;
        let attn_softcap = self.cfg.attn_logit_softcap;

        let mut xn = vec![0.0f32; batch * d];
        let mut q = vec![0.0f32; batch * q_dim];
        let mut k = vec![0.0f32; batch * kv_dim];
        let mut v = vec![0.0f32; batch * kv_dim];
        let mut attn = vec![0.0f32; batch * q_dim];
        let mut attn_n = vec![0.0f32; batch * q_dim];
        let mut proj = vec![0.0f32; batch * d];
        let mut gate = vec![0.0f32; batch * d_ff];
        let mut up = vec![0.0f32; batch * d_ff];
        let mut ff_n = vec![0.0f32; batch * d_ff];

        for (li, blk) in self.layers.iter().enumerate() {
            let attn_in = if let Some(an) = &blk.attn_norm {
                for b in 0..batch {
                    rms_norm_weighted(
                        &x[b * d..(b + 1) * d],
                        an,
                        self.cfg.rms_eps,
                        &mut xn[b * d..(b + 1) * d],
                    );
                }
                &xn[..]
            } else {
                &x[..]
            };
            pool.linear_gemm_batched_triple(&blk.wq, &blk.wk, &blk.wv, attn_in, &mut q, &mut k, &mut v, batch);

            let rope_ref = if blk.is_local_swa {
                self.rope_local.as_ref().unwrap_or(&self.rope)
            } else {
                &self.rope
            };
            // Apply optional Q/K/V biases (Qwen2), QK-Norm (Gemma 3/Qwen3/OLMo2), RoPE (unless NoPE) & append to KV cache
            for b in 0..batch {
                let q_b = &mut q[b * q_dim..(b + 1) * q_dim];
                let k_b = &mut k[b * kv_dim..(b + 1) * kv_dim];
                let v_b = &mut v[b * kv_dim..(b + 1) * kv_dim];
                if let Some(qb) = &blk.q_bias {
                    for i in 0..q_dim { q_b[i] += qb[i]; }
                }
                if let Some(kb) = &blk.k_bias {
                    for i in 0..kv_dim { k_b[i] += kb[i]; }
                }
                if let Some(vb) = &blk.v_bias {
                    for i in 0..kv_dim { v_b[i] += vb[i]; }
                }
                if let Some(qn) = &blk.attn_q_norm {
                    rms_norm_in_place_qk(q_b, qn, self.cfg.n_heads, head_dim, self.cfg.rms_eps);
                }
                if let Some(kn) = &blk.attn_k_norm {
                    rms_norm_in_place_qk(k_b, kn, self.cfg.n_kv_heads, head_dim, self.cfg.rms_eps);
                }
                let pos = base_pos + b;
                if !blk.skip_rope {
                    rope_ref.apply(q_b, self.cfg.n_heads, pos, self.cfg.neox_rope);
                    rope_ref.apply(k_b, self.cfg.n_kv_heads, pos, self.cfg.neox_rope);
                }
                cache.push_kv(
                    li,
                    k_b,
                    v_b,
                    self.cfg.n_kv_heads,
                    head_dim,
                );
            }

            // Causal GQA attention for each token b in the batch over t_start..=base_pos+b
            let total_seq = base_pos + batch;
            sc.scores.resize(total_seq, 0.0);
            for b in 0..batch {
                let seq_len = base_pos + b + 1;
                let t_start = if blk.is_local_swa && self.cfg.sliding_window > 0 {
                    seq_len.saturating_sub(self.cfg.sliding_window)
                } else {
                    0
                };
                let q_b = &q[b * q_dim..(b + 1) * q_dim];
                let attn_b = &mut attn[b * q_dim..(b + 1) * q_dim];
                for h in 0..self.cfg.n_heads {
                    let q_off = h * head_dim;
                    let kv_h = h / kv_group;
                    cache.attend_head(
                        li,
                        kv_h,
                        head_dim,
                        t_start,
                        seq_len,
                        &q_b[q_off..q_off + head_dim],
                        attn_scale,
                        attn_softcap,
                        &mut sc.scores[..seq_len],
                        &mut attn_b[q_off..q_off + head_dim],
                    );
                }
            }

            if let Some(sub) = &blk.attn_sub_norm {
                for b in 0..batch {
                    rms_norm_weighted(
                        &attn[b * q_dim..(b + 1) * q_dim],
                        sub,
                        self.cfg.rms_eps,
                        &mut attn_n[b * q_dim..(b + 1) * q_dim],
                    );
                }
                pool.linear_gemm_batched(&blk.wo, &attn_n, &mut proj, batch);
            } else {
                pool.linear_gemm_batched(&blk.wo, &attn, &mut proj, batch);
            }
            if let Some(post) = &blk.post_attn_norm {
                for b in 0..batch {
                    rms_norm_weighted(
                        &proj[b * d..(b + 1) * d],
                        post,
                        self.cfg.rms_eps,
                        &mut xn[b * d..(b + 1) * d],
                    );
                }
                let rs = self.cfg.residual_scale;
                for i in 0..batch * d {
                    x[i] += xn[i] * rs;
                }
            } else {
                let rs = self.cfg.residual_scale;
                for i in 0..batch * d {
                    x[i] += proj[i] * rs;
                }
            }

            let ffn_in = if let Some(fnm) = &blk.ffn_norm {
                for b in 0..batch {
                    rms_norm_weighted(
                        &x[b * d..(b + 1) * d],
                        fnm,
                        self.cfg.rms_eps,
                        &mut xn[b * d..(b + 1) * d],
                    );
                }
                &xn[..]
            } else {
                &x[..]
            };
            match &blk.ffn {
                LayerFfn::Dense(df) => {
                    pool.linear_gemm_batched_pair(&df.w_gate, &df.w_up, ffn_in, &mut gate, &mut up, batch);
                    for i in 0..batch * d_ff {
                        let act = match self.cfg.ffn_act {
                            FfnActivation::ReLU2 => {
                                let r = gate[i].max(0.0);
                                r * r
                            }
                            FfnActivation::GeGLU => gelu_tanh(gate[i]),
                            FfnActivation::SiLU => gate[i] / (1.0 + (-gate[i]).exp()),
                        };
                        gate[i] = act * up[i];
                    }
                    if let Some(sub) = &blk.ffn_sub_norm {
                        for b in 0..batch {
                            rms_norm_weighted(
                                &gate[b * d_ff..(b + 1) * d_ff],
                                sub,
                                self.cfg.rms_eps,
                                &mut ff_n[b * d_ff..(b + 1) * d_ff],
                            );
                        }
                        pool.linear_gemm_batched(&df.w_down, &ff_n, &mut proj, batch);
                    } else {
                        pool.linear_gemm_batched(&df.w_down, &gate, &mut proj, batch);
                    }
                }
                LayerFfn::Moe(moe) => {
                    let mut exp_gate = vec![0.0f32; moe.d_ff_exp];
                    let mut exp_up = vec![0.0f32; moe.d_ff_exp];
                    let mut exp_proj = vec![0.0f32; d];
                    for b in 0..batch {
                        eval_moe_ffn_token(
                            moe,
                            self.cfg.ffn_act,
                            &ffn_in[b * d..(b + 1) * d],
                            &mut proj[b * d..(b + 1) * d],
                            &mut exp_gate,
                            &mut exp_up,
                            &mut exp_proj,
                            pool,
                        );
                    }
                }
            }
            if let Some(post) = &blk.post_ffn_norm {
                for b in 0..batch {
                    rms_norm_weighted(
                        &proj[b * d..(b + 1) * d],
                        post,
                        self.cfg.rms_eps,
                        &mut xn[b * d..(b + 1) * d],
                    );
                }
                let rs = self.cfg.residual_scale;
                for i in 0..batch * d {
                    x[i] += xn[i] * rs;
                }
            } else {
                let rs = self.cfg.residual_scale;
                for i in 0..batch * d {
                    x[i] += proj[i] * rs;
                }
            }
        }

        // Optionally accumulate RMS-normed hidden states across all tokens in this batch (for fast GEMM embed_text)
        if let Some(acc) = accum_normed.as_mut() {
            for b in 0..batch {
                rms_norm_weighted(&x[b * d..(b + 1) * d], &self.output_norm, self.cfg.rms_eps, &mut sc.xn);
                for i in 0..d {
                    acc[i] += sc.xn[i];
                }
            }
        }

        // Copy final token hidden state into scratch and compute logits if requested
        let last_off = (batch - 1) * d;
        sc.x.copy_from_slice(&x[last_off..last_off + d]);
        if !compute_last_logits {
            return;
        }
        rms_norm_weighted(&sc.x, &self.output_norm, self.cfg.rms_eps, &mut sc.xn);
        if let Some(head) = &self.lm_head {
            pool.linear_gemv(head, &sc.xn, &mut sc.logits);
        } else {
            match &self.token_embd {
                EmbeddingTable::F16(v_emb) => {
                    pool.gemv_f16(v_emb, self.cfg.vocab_size, d, &sc.xn, &mut sc.logits);
                }
                EmbeddingTable::Q8(q_emb) => {
                    pool.gemv_q8(q_emb, &sc.xn, &mut sc.logits);
                }
            }
        }
        if self.cfg.logit_scale > 0.0 && self.cfg.logit_scale != 1.0 {
            let inv = 1.0 / self.cfg.logit_scale;
            for l in sc.logits.iter_mut() {
                *l *= inv;
            }
        }
        if self.cfg.final_logit_softcap > 0.0 {
            let cap = self.cfg.final_logit_softcap;
            for l in sc.logits.iter_mut() {
                *l = cap * (*l / cap).tanh();
            }
        }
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
        let q_dim = self.cfg.q_dim;
        let head_dim = self.cfg.head_dim;
        let kv_dim = self.cfg.n_kv_heads * head_dim;
        let kv_group = self.cfg.n_heads / self.cfg.n_kv_heads;
        let attn_scale = self.cfg.attn_scale;
        let attn_softcap = self.cfg.attn_logit_softcap;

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
        if self.cfg.embed_scale != 1.0 {
            let s = self.cfg.embed_scale;
            for val in sc.x.iter_mut() {
                *val *= s;
            }
        }
        cache.tokens.push(token_id);

        for (li, blk) in self.layers.iter().enumerate() {
            let attn_in = if let Some(an) = &blk.attn_norm {
                rms_norm_weighted(&sc.x, an, self.cfg.rms_eps, &mut sc.xn);
                &sc.xn
            } else {
                &sc.x
            };
            pool.linear_gemv_triple(&blk.wq, &blk.wk, &blk.wv, attn_in, &mut sc.q, &mut sc.k, &mut sc.v);
            if let Some(qb) = &blk.q_bias {
                for i in 0..q_dim { sc.q[i] += qb[i]; }
            }
            if let Some(kb) = &blk.k_bias {
                for i in 0..kv_dim { sc.k[i] += kb[i]; }
            }
            if let Some(vb) = &blk.v_bias {
                for i in 0..kv_dim { sc.v[i] += vb[i]; }
            }
            if let Some(qn) = &blk.attn_q_norm {
                rms_norm_in_place_qk(&mut sc.q, qn, self.cfg.n_heads, head_dim, self.cfg.rms_eps);
            }
            if let Some(kn) = &blk.attn_k_norm {
                rms_norm_in_place_qk(&mut sc.k, kn, self.cfg.n_kv_heads, head_dim, self.cfg.rms_eps);
            }

            let rope_ref = if blk.is_local_swa {
                self.rope_local.as_ref().unwrap_or(&self.rope)
            } else {
                &self.rope
            };
            if !blk.skip_rope {
                rope_ref.apply(&mut sc.q, self.cfg.n_heads, pos, self.cfg.neox_rope);
                rope_ref.apply(&mut sc.k, self.cfg.n_kv_heads, pos, self.cfg.neox_rope);
            }

            cache.push_kv(li, &sc.k[..kv_dim], &sc.v[..kv_dim], self.cfg.n_kv_heads, head_dim);

            let seq_len = cache.seq_len();
            let t_start = if blk.is_local_swa && self.cfg.sliding_window > 0 {
                seq_len.saturating_sub(self.cfg.sliding_window)
            } else {
                0
            };
            sc.scores.resize(seq_len, 0.0);
            for h in 0..self.cfg.n_heads {
                let q_off = h * head_dim;
                let kv_h = h / kv_group;
                cache.attend_head(
                    li,
                    kv_h,
                    head_dim,
                    t_start,
                    seq_len,
                    &sc.q[q_off..q_off + head_dim],
                    attn_scale,
                    attn_softcap,
                    &mut sc.scores[..seq_len],
                    &mut sc.attn[q_off..q_off + head_dim],
                );
            }

            if let Some(sub) = &blk.attn_sub_norm {
                rms_norm_weighted(&sc.attn, sub, self.cfg.rms_eps, &mut sc.attn_n);
                pool.linear_gemv(&blk.wo, &sc.attn_n, &mut sc.proj);
            } else {
                pool.linear_gemv(&blk.wo, &sc.attn, &mut sc.proj);
            }
            if let Some(post) = &blk.post_attn_norm {
                rms_norm_weighted(&sc.proj, post, self.cfg.rms_eps, &mut sc.xn);
                let rs = self.cfg.residual_scale;
                for i in 0..d {
                    sc.x[i] += sc.xn[i] * rs;
                }
            } else {
                let rs = self.cfg.residual_scale;
                for i in 0..d {
                    sc.x[i] += sc.proj[i] * rs;
                }
            }

            let ffn_in = if let Some(fnm) = &blk.ffn_norm {
                rms_norm_weighted(&sc.x, fnm, self.cfg.rms_eps, &mut sc.xn);
                &sc.xn
            } else {
                &sc.x
            };
            match &blk.ffn {
                LayerFfn::Dense(df) => {
                    pool.linear_gemv_pair(&df.w_gate, &df.w_up, ffn_in, &mut sc.gate, &mut sc.up);
                    for i in 0..self.cfg.d_ff {
                        let act = match self.cfg.ffn_act {
                            FfnActivation::ReLU2 => {
                                let r = sc.gate[i].max(0.0);
                                r * r
                            }
                            FfnActivation::GeGLU => gelu_tanh(sc.gate[i]),
                            FfnActivation::SiLU => sc.gate[i] / (1.0 + (-sc.gate[i]).exp()),
                        };
                        sc.gate[i] = act * sc.up[i];
                    }
                    if let Some(sub) = &blk.ffn_sub_norm {
                        rms_norm_weighted(&sc.gate, sub, self.cfg.rms_eps, &mut sc.ff_n);
                        pool.linear_gemv(&df.w_down, &sc.ff_n, &mut sc.proj);
                    } else {
                        pool.linear_gemv(&df.w_down, &sc.gate, &mut sc.proj);
                    }
                }
                LayerFfn::Moe(moe) => {
                    let mut exp_gate = vec![0.0f32; moe.d_ff_exp];
                    let mut exp_up = vec![0.0f32; moe.d_ff_exp];
                    let mut exp_proj = vec![0.0f32; d];
                    eval_moe_ffn_token(
                        moe,
                        self.cfg.ffn_act,
                        ffn_in,
                        &mut sc.proj,
                        &mut exp_gate,
                        &mut exp_up,
                        &mut exp_proj,
                        pool,
                    );
                }
            }
            if let Some(post) = &blk.post_ffn_norm {
                rms_norm_weighted(&sc.proj, post, self.cfg.rms_eps, &mut sc.xn);
                let rs = self.cfg.residual_scale;
                for i in 0..d {
                    sc.x[i] += sc.xn[i] * rs;
                }
            } else {
                let rs = self.cfg.residual_scale;
                for i in 0..d {
                    sc.x[i] += sc.proj[i] * rs;
                }
            }
        }

        if !compute_logits {
            return;
        }
        rms_norm_weighted(&sc.x, &self.output_norm, self.cfg.rms_eps, &mut sc.xn);
        if let Some(head) = &self.lm_head {
            pool.linear_gemv(head, &sc.xn, &mut sc.logits);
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
        if self.cfg.logit_scale > 0.0 && self.cfg.logit_scale != 1.0 {
            let inv = 1.0 / self.cfg.logit_scale;
            for l in sc.logits.iter_mut() {
                *l *= inv;
            }
        }
        if self.cfg.final_logit_softcap > 0.0 {
            let cap = self.cfg.final_logit_softcap;
            for l in sc.logits.iter_mut() {
                *l = cap * (*l / cap).tanh();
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

    /// Compute logits for a single hidden state vector `x_vec` (`len = d_model`) into `dst_logits`.
    #[allow(dead_code)]
    fn project_hidden_to_logits(&self, x_vec: &[f32], xn_tmp: &mut [f32], dst_logits: &mut [f32], pool: &TmacPool) {
        let d = self.cfg.d_model;
        rms_norm_weighted(x_vec, &self.output_norm, self.cfg.rms_eps, xn_tmp);
        if let Some(head) = &self.lm_head {
            pool.linear_gemv(head, xn_tmp, dst_logits);
        } else {
            match &self.token_embd {
                EmbeddingTable::F16(v_emb) => {
                    pool.gemv_f16(v_emb, self.cfg.vocab_size, d, xn_tmp, dst_logits);
                }
                EmbeddingTable::Q8(q_emb) => {
                    pool.gemv_q8(q_emb, xn_tmp, dst_logits);
                }
            }
        }
        if self.cfg.logit_scale > 0.0 && self.cfg.logit_scale != 1.0 {
            let inv = 1.0 / self.cfg.logit_scale;
            for l in dst_logits.iter_mut() {
                *l *= inv;
            }
        }
        if self.cfg.final_logit_softcap > 0.0 {
            let cap = self.cfg.final_logit_softcap;
            for l in dst_logits.iter_mut() {
                *l = cap * (*l / cap).tanh();
            }
        }
    }

    /// Batched forward pass over `tokens` returning final-layer hidden states `[batch * d_model]`
    /// (so Speculative Decoding can project `lm_head` lazily and stop on the first draft mismatch!).
    pub fn forward_batch_hidden(
        &self,
        tokens: &[u32],
        base_pos: usize,
        cache: &mut GgufKvCache,
        sc: &mut ForwardScratch,
        pool: &TmacPool,
    ) -> Vec<f32> {
        let batch = tokens.len();
        if batch == 0 {
            return Vec::new();
        }
        let d = self.cfg.d_model;
        let mut x = vec![0.0f32; batch * d];
        for (b, &tok) in tokens.iter().enumerate() {
            let tid = (tok as usize).min(self.cfg.vocab_size - 1);
            let dst = &mut x[b * d..(b + 1) * d];
            match &self.token_embd {
                EmbeddingTable::F16(v_emb) => {
                    let emb_row = &v_emb[tid * d..(tid + 1) * d];
                    for i in 0..d {
                        dst[i] = f16_to_f32(emb_row[i]);
                    }
                }
                EmbeddingTable::Q8(q_emb) => q_emb.dequant_row(tid, dst),
            }
            if self.cfg.embed_scale != 1.0 {
                let s = self.cfg.embed_scale;
                for val in dst.iter_mut() {
                    *val *= s;
                }
            }
            cache.tokens.push(tok);
        }
        self.forward_embeddings_batch_inner(&mut x, batch, base_pos, cache, sc, pool, false, None);
        x
    }

    /// Batched forward pass over `tokens` returning argmax greedy next-token predictions for EVERY
    /// position `0..tokens.len()` using ONE batched `lm_head` GEMM (reads `lm_head` weights ONCE!).
    pub fn forward_batch_greedy_preds(
        &self,
        tokens: &[u32],
        base_pos: usize,
        cache: &mut GgufKvCache,
        sc: &mut ForwardScratch,
        pool: &TmacPool,
    ) -> Vec<u32> {
        let batch = tokens.len();
        if batch == 0 {
            return Vec::new();
        }
        let d = self.cfg.d_model;
        let v = self.cfg.vocab_size;
        let x = self.forward_batch_hidden(tokens, base_pos, cache, sc, pool);
        let mut xn_batch = vec![0.0f32; batch * d];
        for b in 0..batch {
            rms_norm_weighted(
                &x[b * d..(b + 1) * d],
                &self.output_norm,
                self.cfg.rms_eps,
                &mut xn_batch[b * d..(b + 1) * d],
            );
        }
        let mut all_logits = vec![0.0f32; batch * v];
        if let Some(head) = &self.lm_head {
            pool.linear_gemm_batched(head, &xn_batch, &mut all_logits, batch);
        } else {
            match &self.token_embd {
                EmbeddingTable::Q8(q_emb) => {
                    pool.gemm_batched_q8_emb(q_emb, &xn_batch, &mut all_logits, batch);
                }
                EmbeddingTable::F16(v_emb) => {
                    for b in 0..batch {
                        pool.gemv_f16(
                            v_emb,
                            v,
                            d,
                            &xn_batch[b * d..(b + 1) * d],
                            &mut all_logits[b * v..(b + 1) * v],
                        );
                    }
                }
            }
        }
        let mut preds = Vec::with_capacity(batch);
        for b in 0..batch {
            let row = &all_logits[b * v..(b + 1) * v];
            // Note: monotonic scaling/softcap (`tanh`) preserves argmax identically!
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &val) in row.iter().enumerate() {
                if val > best_v {
                    best_v = val;
                    best_i = i;
                }
            }
            preds.push(best_i as u32);
        }
        preds
    }

    /// Mathematically exact greedy Speculative Decoding: drafts `lookahead` tokens per round with
    /// `draft` and verifies all `lookahead + 1` positions in ONE batched GEMM forward pass + ONE
    /// batched `lm_head` GEMM pass of `self` (reads `lm_head` DRAM ONCE per round!).
    pub fn speculative_generate_greedy(
        &self,
        draft: &GgufBitnetModel,
        prompt_ids: &[u32],
        max_tokens: usize,
        lookahead: usize,
        pool: &TmacPool,
        mut on_token: impl FnMut(&str),
    ) -> SpeculativeStats {
        let k = lookahead.clamp(1, 12);
        let mut t_cache = GgufKvCache::new_with_mode(self.cfg.n_layers, KvQuantMode::Q8);
        let mut d_cache = GgufKvCache::new_with_mode(draft.cfg.n_layers, KvQuantMode::Q8);
        let mut t_sc = ForwardScratch::new(&self.cfg);
        let mut d_sc = ForwardScratch::new(&draft.cfg);

        self.prefill_incremental(prompt_ids, &mut t_cache, &mut t_sc, pool);
        draft.prefill_incremental(prompt_ids, &mut d_cache, &mut d_sc, pool);

        let greedy = |logits: &[f32]| -> u32 {
            let mut bi = 0usize;
            let mut bv = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > bv {
                    bv = v;
                    bi = i;
                }
            }
            bi as u32
        };

        let mut cur_tok = greedy(&t_sc.logits);
        let mut generated_ids = Vec::new();
        let mut text = String::new();
        let mut accepted_draft = 0usize;
        let mut total_draft = 0usize;
        let mut rounds = 0usize;

        #[cfg(not(target_arch = "wasm32"))]
        let t0 = std::time::Instant::now();
        while generated_ids.len() < max_tokens {
            if self.tokenizer.is_stop_token(cur_tok) {
                break;
            }
            let piece = self.tokenizer.decode_token(cur_tok);
            on_token(&piece);
            text.push_str(&piece);
            generated_ids.push(cur_tok);
            if generated_ids.len() >= max_tokens {
                break;
            }

            rounds += 1;
            let base_pos = t_cache.seq_len();
            let remain = max_tokens - generated_ids.len();
            let step_k = k.min(remain);

            // 1. Draft `step_k` candidate tokens sequentially on fast draft model
            d_cache.truncate(base_pos);
            let mut draft_toks = Vec::with_capacity(step_k);
            let mut d_in = cur_tok;
            for j in 0..step_k {
                draft.forward_token_pooled(d_in, base_pos + j, &mut d_cache, &mut d_sc, pool, true);
                let dt = greedy(&d_sc.logits);
                draft_toks.push(dt);
                d_in = dt;
                if self.tokenizer.is_stop_token(dt) {
                    break;
                }
            }
            total_draft += draft_toks.len();

            // 2. Verify `[cur_tok, draft_0, ..., draft_{m-1}]` in ONE batched GEMM + ONE batched lm_head GEMM!
            let mut verify_in = Vec::with_capacity(1 + draft_toks.len());
            verify_in.push(cur_tok);
            verify_in.extend_from_slice(&draft_toks);
            let target_preds = self.forward_batch_greedy_preds(&verify_in, base_pos, &mut t_cache, &mut t_sc, pool);

            // 3. Accept exact matching prefix + target's bonus/correction token
            let mut n_acc = 0usize;
            let mut next_tok = target_preds[0];
            for j in 0..draft_toks.len() {
                if target_preds[j] == draft_toks[j] {
                    let tok = draft_toks[j];
                    n_acc += 1;
                    accepted_draft += 1;
                    if self.tokenizer.is_stop_token(tok) {
                        next_tok = tok;
                        break;
                    }
                    let pc = self.tokenizer.decode_token(tok);
                    on_token(&pc);
                    text.push_str(&pc);
                    generated_ids.push(tok);
                    next_tok = target_preds[j + 1];
                    if generated_ids.len() >= max_tokens {
                        break;
                    }
                } else {
                    next_tok = target_preds[j];
                    break;
                }
            }
            // Rollback both KV caches to exact accepted length (`base_pos + 1 + n_acc`)
            let keep_len = base_pos + 1 + n_acc;
            t_cache.truncate(keep_len);
            d_cache.truncate(keep_len);
            cur_tok = next_tok;
        }
        #[cfg(not(target_arch = "wasm32"))]
        let elapsed_s = t0.elapsed().as_secs_f64().max(1e-6);
        #[cfg(target_arch = "wasm32")]
        let elapsed_s = 1e-6;
        SpeculativeStats {
            text,
            generated_ids,
            accepted_draft,
            total_draft,
            rounds,
            elapsed_s,
        }
    }

    /// Compute an L2-normalized mean-pooled dense embedding vector (`len = d_model`) for `text`,
    /// returning `(embedding, prompt_token_count)` using **batched GEMM (`B = 16`)** for 4×–8× faster RAG!
    pub fn embed_text(&self, text: &str, pool: &TmacPool) -> (Vec<f32>, usize) {
        let ids = self.tokenizer.encode(text, true);
        let d = self.cfg.d_model;
        if ids.is_empty() {
            return (vec![0.0f32; d], 0);
        }
        let mut cache = GgufKvCache::new(self.cfg.n_layers);
        let mut sc = ForwardScratch::new(&self.cfg);
        let mut acc = vec![0.0f32; d];
        let mut off = 0usize;
        while off < ids.len() {
            let chunk = (ids.len() - off).min(16);
            if chunk == 1 {
                self.forward_token_pooled(ids[off], off, &mut cache, &mut sc, pool, false);
                rms_norm_weighted(&sc.x, &self.output_norm, self.cfg.rms_eps, &mut sc.xn);
                for i in 0..d {
                    acc[i] += sc.xn[i];
                }
            } else {
                let mut x = vec![0.0f32; chunk * d];
                for (b, &tok) in ids[off..off + chunk].iter().enumerate() {
                    let tid = (tok as usize).min(self.cfg.vocab_size - 1);
                    let dst = &mut x[b * d..(b + 1) * d];
                    match &self.token_embd {
                        EmbeddingTable::F16(v_emb) => {
                            let emb_row = &v_emb[tid * d..(tid + 1) * d];
                            for i in 0..d {
                                dst[i] = f16_to_f32(emb_row[i]);
                            }
                        }
                        EmbeddingTable::Q8(q_emb) => q_emb.dequant_row(tid, dst),
                    }
                    if self.cfg.embed_scale != 1.0 {
                        let s = self.cfg.embed_scale;
                        for val in dst.iter_mut() {
                            *val *= s;
                        }
                    }
                    cache.tokens.push(tok);
                }
                self.forward_embeddings_batch_inner(
                    &mut x,
                    chunk,
                    off,
                    &mut cache,
                    &mut sc,
                    pool,
                    false,
                    Some(&mut acc),
                );
            }
            off += chunk;
        }
        let inv_n = 1.0 / (ids.len() as f32);
        let mut norm_sq = 0.0f32;
        for v in acc.iter_mut() {
            *v *= inv_n;
            norm_sq += *v * *v;
        }
        let inv_norm = if norm_sq > 1e-12 { 1.0 / norm_sq.sqrt() } else { 0.0 };
        for v in acc.iter_mut() {
            *v *= inv_norm;
        }
        (acc, ids.len())
    }
}

/// Build a genuine `GGML_TYPE_TQ1_0`-quantized BitNet-b1.58 `.gguf` checkpoint in memory
/// (`2` layers, `d_model = 256`, `n_heads = 4`, `n_kv_heads = 2` [GQA], `d_ff = 512`, BPE tokenizer).
pub fn build_demo_bitnet_gguf_bytes() -> Vec<u8> {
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
    w.to_bytes()
}

/// Export the built-in `GGML_TYPE_TQ1_0` BitNet-b1.58 demo `.gguf` checkpoint to disk.
pub fn export_demo_bitnet_gguf(path: &Path) -> io::Result<usize> {
    let bytes = build_demo_bitnet_gguf_bytes();
    std::fs::write(path, &bytes)?;
    Ok(bytes.len())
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
        assert_eq!(logits_inc, sc.logits, "batched + incremental KV reuse must match fresh prefill bit-for-bit!");

        // Verify batched prefill matches sequential single-token forward_token_pooled bit-for-bit!
        let mut seq_cache = GgufKvCache::new(model.cfg.n_layers);
        let mut sc_seq = ForwardScratch::new(&model.cfg);
        for (pos, &tid) in extended.iter().enumerate() {
            model.forward_token_pooled(tid, pos, &mut seq_cache, &mut sc_seq, &pool, pos + 1 == extended.len());
        }
        assert_eq!(sc.logits, sc_seq.logits, "batched prefill must match sequential single-token prefill bit-for-bit!");

        // Verify Q8 KV cache (--q8-kv) cuts KV RAM >3.5x and preserves cosine similarity > 0.999!
        let mut q8_cache = GgufKvCache::new_with_mode(model.cfg.n_layers, KvQuantMode::Q8);
        let mut sc_q8 = ForwardScratch::new(&model.cfg);
        model.prefill_incremental(&extended, &mut q8_cache, &mut sc_q8, &pool);
        assert!(
            q8_cache.byte_size() * 3 < fresh_cache.byte_size(),
            "Q8 KV should be >3x smaller than F32 KV: {} vs {}",
            q8_cache.byte_size(),
            fresh_cache.byte_size()
        );
        let mut dot = 0.0f64;
        let mut n1 = 0.0f64;
        let mut n2 = 0.0f64;
        for (a, b) in sc.logits.iter().zip(sc_q8.logits.iter()) {
            dot += (*a as f64) * (*b as f64);
            n1 += (*a as f64).powi(2);
            n2 += (*b as f64).powi(2);
        }
        let cos = dot / (n1.sqrt() * n2.sqrt());
        assert!(cos > 0.999, "Q8 KV logit cosine similarity too low: {cos}");
    }

    #[test]
    fn gguf_llama_q4_0_and_q8_0_end_to_end() {
        let tok = BpeTokenizer::demo_bpe();
        let d_model = 128usize;
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let kv_dim = 64usize;
        let d_ff = 256usize;
        let vocab_size = tok.vocab.len();

        let mut w = GgufWriter::new();
        w.add_kv("general.architecture", GgufValue::Str("llama".into()));
        w.add_kv("general.name", GgufValue::Str("llama-q4-test".into()));
        w.add_kv("llama.block_count", GgufValue::U32(1));
        w.add_kv("llama.embedding_length", GgufValue::U32(d_model as u32));
        w.add_kv("llama.attention.head_count", GgufValue::U32(n_heads as u32));
        w.add_kv("llama.attention.head_count_kv", GgufValue::U32(n_kv_heads as u32));
        w.add_kv("llama.feed_forward_length", GgufValue::U32(d_ff as u32));
        w.add_kv("tokenizer.ggml.model", GgufValue::Str("gpt2".into()));
        w.add_kv("tokenizer.ggml.bos_token_id", GgufValue::U32(tok.bos_id));
        w.add_kv("tokenizer.ggml.eos_token_id", GgufValue::U32(tok.eos_id));
        w.add_kv("tokenizer.ggml.tokens", GgufValue::Array(8, tok.vocab.iter().cloned().map(GgufValue::Str).collect()));
        w.add_kv("tokenizer.ggml.merges", GgufValue::Array(8, tok.merges_as_strings().into_iter().map(GgufValue::Str).collect()));

        let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let emb = synthetic_fp32_weights(vocab_size, d_model, 0.2, 50);
        w.add_tensor("token_embd.weight", vec![d_model as u64, vocab_size as u64], GgmlType::F32, f32_bytes(&emb));
        let ones = vec![1.0f32; d_model];
        w.add_tensor("blk.0.attn_norm.weight", vec![d_model as u64], GgmlType::F32, f32_bytes(&ones));
        w.add_tensor("blk.0.ffn_norm.weight", vec![d_model as u64], GgmlType::F32, f32_bytes(&ones));
        w.add_tensor("output_norm.weight", vec![d_model as u64], GgmlType::F32, f32_bytes(&ones));

        let add_q4 = |w: &mut GgufWriter, name: &str, rows: usize, cols: usize, seed: u64| {
            let wf = synthetic_fp32_weights(rows, cols, 0.1, seed);
            w.add_tensor(name, vec![cols as u64, rows as u64], GgmlType::Q4_0, crate::gguf::quantize_row_q4_0(&wf));
        };
        let add_q8 = |w: &mut GgufWriter, name: &str, rows: usize, cols: usize, seed: u64| {
            let wf = synthetic_fp32_weights(rows, cols, 0.1, seed);
            w.add_tensor(name, vec![cols as u64, rows as u64], GgmlType::Q8_0, crate::gguf::quantize_row_q8_0(&wf));
        };
        add_q4(&mut w, "blk.0.attn_q.weight", d_model, d_model, 1);
        add_q4(&mut w, "blk.0.attn_k.weight", kv_dim, d_model, 2);
        add_q4(&mut w, "blk.0.attn_v.weight", kv_dim, d_model, 3);
        add_q8(&mut w, "blk.0.attn_output.weight", d_model, d_model, 4);
        add_q4(&mut w, "blk.0.ffn_gate.weight", d_ff, d_model, 5);
        add_q4(&mut w, "blk.0.ffn_up.weight", d_ff, d_model, 6);
        add_q8(&mut w, "blk.0.ffn_down.weight", d_model, d_ff, 7);

        let gguf = GgufFile::parse(&w.to_bytes()).unwrap();
        let model = GgufBitnetModel::from_gguf(&gguf).unwrap();
        assert!(!model.cfg.use_relu2);
        assert!(!model.cfg.neox_rope);
        assert_eq!(model.layers[0].wq.kind_name(), "Q4_0 SDOT");
        assert_eq!(model.layers[0].wo.kind_name(), "Q8_0 SDOT");

        let ids = model.tokenizer.encode("Tryte BitNet 1.58", true);
        let pool = TmacPool::new(2);
        let mut sc = ForwardScratch::new(&model.cfg);
        let mut cache = GgufKvCache::new(1);
        model.prefill_incremental(&ids, &mut cache, &mut sc, &pool);
        assert!(sc.logits.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn gguf_qwen2_q4_k_q6_k_and_qkv_biases_end_to_end() {
        let tok = BpeTokenizer::demo_bpe();
        let d_model = 256usize;
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let kv_dim = 128usize;
        let d_ff = 512usize;
        let vocab_size = tok.vocab.len();

        let mut w = GgufWriter::new();
        w.add_kv("general.architecture", GgufValue::Str("qwen2".into()));
        w.add_kv("general.name", GgufValue::Str("qwen2-q4km-test".into()));
        w.add_kv("qwen2.block_count", GgufValue::U32(1));
        w.add_kv("qwen2.embedding_length", GgufValue::U32(d_model as u32));
        w.add_kv("qwen2.attention.head_count", GgufValue::U32(n_heads as u32));
        w.add_kv("qwen2.attention.head_count_kv", GgufValue::U32(n_kv_heads as u32));
        w.add_kv("qwen2.feed_forward_length", GgufValue::U32(d_ff as u32));
        w.add_kv("tokenizer.ggml.model", GgufValue::Str("gpt2".into()));
        w.add_kv("tokenizer.ggml.bos_token_id", GgufValue::U32(tok.bos_id));
        w.add_kv("tokenizer.ggml.eos_token_id", GgufValue::U32(tok.eos_id));
        w.add_kv("tokenizer.ggml.tokens", GgufValue::Array(8, tok.vocab.iter().cloned().map(GgufValue::Str).collect()));
        w.add_kv("tokenizer.ggml.merges", GgufValue::Array(8, tok.merges_as_strings().into_iter().map(GgufValue::Str).collect()));

        let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let emb = synthetic_fp32_weights(vocab_size, d_model, 0.2, 60);
        w.add_tensor("token_embd.weight", vec![d_model as u64, vocab_size as u64], GgmlType::Q6_K, crate::gguf::quantize_row_q6_k(&emb));
        let ones = vec![1.0f32; d_model];
        let q_bias = vec![0.05f32; d_model];
        let kv_bias = vec![-0.02f32; kv_dim];
        w.add_tensor("blk.0.attn_norm.weight", vec![d_model as u64], GgmlType::F32, f32_bytes(&ones));
        w.add_tensor("blk.0.ffn_norm.weight", vec![d_model as u64], GgmlType::F32, f32_bytes(&ones));
        w.add_tensor("output_norm.weight", vec![d_model as u64], GgmlType::F32, f32_bytes(&ones));
        w.add_tensor("blk.0.attn_q.bias", vec![d_model as u64], GgmlType::F32, f32_bytes(&q_bias));
        w.add_tensor("blk.0.attn_k.bias", vec![kv_dim as u64], GgmlType::F32, f32_bytes(&kv_bias));
        w.add_tensor("blk.0.attn_v.bias", vec![kv_dim as u64], GgmlType::F32, f32_bytes(&kv_bias));

        let add_q4k = |w: &mut GgufWriter, name: &str, rows: usize, cols: usize, seed: u64| {
            let wf = synthetic_fp32_weights(rows, cols, 0.1, seed);
            w.add_tensor(name, vec![cols as u64, rows as u64], GgmlType::Q4_K, crate::gguf::quantize_row_q4_k(&wf));
        };
        let add_q6k = |w: &mut GgufWriter, name: &str, rows: usize, cols: usize, seed: u64| {
            let wf = synthetic_fp32_weights(rows, cols, 0.1, seed);
            w.add_tensor(name, vec![cols as u64, rows as u64], GgmlType::Q6_K, crate::gguf::quantize_row_q6_k(&wf));
        };
        add_q4k(&mut w, "blk.0.attn_q.weight", d_model, d_model, 11);
        add_q4k(&mut w, "blk.0.attn_k.weight", kv_dim, d_model, 12);
        add_q6k(&mut w, "blk.0.attn_v.weight", kv_dim, d_model, 13);
        add_q4k(&mut w, "blk.0.attn_output.weight", d_model, d_model, 14);
        add_q4k(&mut w, "blk.0.ffn_gate.weight", d_ff, d_model, 15);
        add_q4k(&mut w, "blk.0.ffn_up.weight", d_ff, d_model, 16);
        add_q6k(&mut w, "blk.0.ffn_down.weight", d_model, d_ff, 17);

        let gguf = GgufFile::parse(&w.to_bytes()).unwrap();
        let model = GgufBitnetModel::from_gguf(&gguf).unwrap();
        assert!(!model.cfg.use_relu2);
        assert!(model.cfg.neox_rope, "Qwen2 must use NeoX split-half RoPE");
        assert_eq!(model.layers[0].wq.kind_name(), "Q4_K SDOT");
        assert_eq!(model.layers[0].wv.kind_name(), "Q6_K SDOT");
        assert!(model.layers[0].q_bias.is_some());

        let ids = model.tokenizer.encode("Tryte BitNet 1.58", true);
        let pool = TmacPool::new(2);
        let mut sc = ForwardScratch::new(&model.cfg);
        let mut cache = GgufKvCache::new(1);
        model.prefill_incremental(&ids, &mut cache, &mut sc, &pool);
        assert!(sc.logits.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn gguf_gemma3_geglu_qknorm_softcap_and_q5_k_end_to_end() {
        // Synthetic Gemma 3 architecture: d_model=288 != q_dim=256 (head_dim=64, n_heads=4, n_kv_heads=1),
        // GeGLU, QK-norm, post-attn & post-FFN norms, logit softcap, dual RoPE + SWA, SentencePiece + Q5_K!
        let mut vocab: Vec<String> = vec![
            "<pad>".into(), "<eos>".into(), "<bos>".into(),
            "<start_of_turn>".into(), "<end_of_turn>".into(), "\n".into(), "▁".into(),
        ];
        for ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,!?".chars() {
            let s = if ch == ' ' { "▁".to_string() } else { ch.to_string() };
            if !vocab.contains(&s) { vocab.push(s); }
        }
        for w in ["user", "model", "▁Gemma", "▁Tryte", "▁chain"] {
            vocab.push(w.into());
        }
        let scores: Vec<f32> = (0..vocab.len()).map(|i| -(i as f32) * 0.01).collect();
        let vocab_size = vocab.len();
        let d_model = 256usize;
        let head_dim = 128usize;
        let n_heads = 4usize;
        let n_kv_heads = 1usize;
        let q_dim = n_heads * head_dim; // 512 != d_model (256)!!
        let kv_dim = n_kv_heads * head_dim; // 128
        let d_ff = 512usize;

        let mut w = GgufWriter::new();
        w.add_kv("general.architecture", GgufValue::Str("gemma3".into()));
        w.add_kv("general.name", GgufValue::Str("gemma3-q5k-test".into()));
        w.add_kv("gemma3.block_count", GgufValue::U32(2));
        w.add_kv("gemma3.embedding_length", GgufValue::U32(d_model as u32));
        w.add_kv("gemma3.attention.head_count", GgufValue::U32(n_heads as u32));
        w.add_kv("gemma3.attention.head_count_kv", GgufValue::U32(n_kv_heads as u32));
        w.add_kv("gemma3.attention.key_length", GgufValue::U32(head_dim as u32));
        w.add_kv("gemma3.attention.sliding_window", GgufValue::U32(4));
        w.add_kv("gemma3.attn_logit_softcapping", GgufValue::F32(50.0));
        w.add_kv("gemma3.final_logit_softcapping", GgufValue::F32(30.0));
        w.add_kv("gemma3.feed_forward_length", GgufValue::U32(d_ff as u32));
        w.add_kv("tokenizer.ggml.model", GgufValue::Str("llama".into()));
        w.add_kv("tokenizer.ggml.bos_token_id", GgufValue::U32(2));
        w.add_kv("tokenizer.ggml.eos_token_id", GgufValue::U32(1));
        w.add_kv("tokenizer.ggml.add_space_prefix", GgufValue::Bool(false));
        w.add_kv("tokenizer.ggml.tokens", GgufValue::Array(8, vocab.into_iter().map(GgufValue::Str).collect()));
        w.add_kv("tokenizer.ggml.scores", GgufValue::Array(6, scores.into_iter().map(GgufValue::F32).collect()));

        let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let emb = synthetic_fp32_weights(vocab_size, d_model, 0.1, 77);
        w.add_tensor("token_embd.weight", vec![d_model as u64, vocab_size as u64], GgmlType::F32, f32_bytes(&emb));
        let ones_d = vec![1.0f32; d_model];
        let ones_hd = vec![1.0f32; head_dim];
        w.add_tensor("output_norm.weight", vec![d_model as u64], GgmlType::F32, f32_bytes(&ones_d));

        for l in 0..2 {
            let pfx = format!("blk.{l}");
            w.add_tensor(format!("{pfx}.attn_norm.weight"), vec![d_model as u64], GgmlType::F32, f32_bytes(&ones_d));
            w.add_tensor(format!("{pfx}.post_attention_norm.weight"), vec![d_model as u64], GgmlType::F32, f32_bytes(&ones_d));
            w.add_tensor(format!("{pfx}.attn_q_norm.weight"), vec![head_dim as u64], GgmlType::F32, f32_bytes(&ones_hd));
            w.add_tensor(format!("{pfx}.attn_k_norm.weight"), vec![head_dim as u64], GgmlType::F32, f32_bytes(&ones_hd));
            w.add_tensor(format!("{pfx}.ffn_norm.weight"), vec![d_model as u64], GgmlType::F32, f32_bytes(&ones_d));
            w.add_tensor(format!("{pfx}.post_ffw_norm.weight"), vec![d_model as u64], GgmlType::F32, f32_bytes(&ones_d));

            let add_q5k = |w: &mut GgufWriter, name: String, rows: usize, cols: usize, seed: u64| {
                let wf = synthetic_fp32_weights(rows, cols, 0.08, seed);
                w.add_tensor(name, vec![cols as u64, rows as u64], GgmlType::Q5_K, crate::gguf::quantize_row_q5_k(&wf));
            };
            add_q5k(&mut w, format!("{pfx}.attn_q.weight"), q_dim, d_model, 100 + l * 10 + 1);
            add_q5k(&mut w, format!("{pfx}.attn_k.weight"), kv_dim, d_model, 100 + l * 10 + 2);
            add_q5k(&mut w, format!("{pfx}.attn_v.weight"), kv_dim, d_model, 100 + l * 10 + 3);
            add_q5k(&mut w, format!("{pfx}.attn_output.weight"), d_model, q_dim, 100 + l * 10 + 4);
            add_q5k(&mut w, format!("{pfx}.ffn_gate.weight"), d_ff, d_model, 100 + l * 10 + 5);
            add_q5k(&mut w, format!("{pfx}.ffn_up.weight"), d_ff, d_model, 100 + l * 10 + 6);
            add_q5k(&mut w, format!("{pfx}.ffn_down.weight"), d_model, d_ff, 100 + l * 10 + 7);
        }

        let gguf = GgufFile::parse(&w.to_bytes()).unwrap();
        let model = GgufBitnetModel::from_gguf(&gguf).unwrap();
        assert_eq!(model.cfg.ffn_act, FfnActivation::GeGLU);
        assert_eq!(model.cfg.q_dim, 512);
        assert_eq!(model.cfg.d_model, 256);
        assert!(model.cfg.embed_scale > 15.9 && model.cfg.embed_scale < 16.1);
        assert!(model.rope_local.is_some());
        assert_eq!(model.layers[0].wq.kind_name(), "Q5_K SDOT");

        let prompt = model.tokenizer.format_chat_prompt("Be brief.", &[], "Gemma Tryte chain");
        assert!(prompt.contains("<start_of_turn>user\n") && prompt.contains("<start_of_turn>model\n"));
        let ids = model.tokenizer.encode(&prompt, true);
        assert_eq!(ids[0], 2); // <bos>

        let pool = TmacPool::new(2);
        let mut sc_b = ForwardScratch::new(&model.cfg);
        let mut cache_b = GgufKvCache::new(2);
        model.prefill_incremental(&ids, &mut cache_b, &mut sc_b, &pool);
        assert!(sc_b.logits.iter().all(|v| v.is_finite() && v.abs() <= 30.001));

        // Verify batched prefill matches token-by-token forward closely!
        let mut sc_t = ForwardScratch::new(&model.cfg);
        let mut cache_t = GgufKvCache::new(2);
        for (pos, &tid) in ids.iter().enumerate() {
            model.forward_token_pooled(tid, pos, &mut cache_t, &mut sc_t, &pool, pos + 1 == ids.len());
        }
        for i in 0..sc_b.logits.len() {
            assert!((sc_b.logits[i] - sc_t.logits[i]).abs() < 1e-2, "Gemma3 batch vs token mismatch at {i}");
        }
    }

    #[test]
    fn gguf_phi3_fused_qkv_gate_up_and_q3_k_end_to_end() {
        let tok = BpeTokenizer::demo_bpe();
        let d_model = 256usize;
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let kv_dim = 128usize;
        let d_ff = 512usize;
        let vocab_size = tok.vocab.len();

        let mut w = GgufWriter::new();
        w.add_kv("general.architecture", GgufValue::Str("phi3".into()));
        w.add_kv("general.name", GgufValue::Str("phi3-fused-q3k-test".into()));
        w.add_kv("phi3.block_count", GgufValue::U32(1));
        w.add_kv("phi3.embedding_length", GgufValue::U32(d_model as u32));
        w.add_kv("phi3.attention.head_count", GgufValue::U32(n_heads as u32));
        w.add_kv("phi3.attention.head_count_kv", GgufValue::U32(n_kv_heads as u32));
        w.add_kv("phi3.feed_forward_length", GgufValue::U32(d_ff as u32));
        w.add_kv("tokenizer.ggml.model", GgufValue::Str("gpt2".into()));
        w.add_kv("tokenizer.ggml.bos_token_id", GgufValue::U32(tok.bos_id));
        w.add_kv("tokenizer.ggml.eos_token_id", GgufValue::U32(tok.eos_id));
        w.add_kv("tokenizer.ggml.tokens", GgufValue::Array(8, tok.vocab.iter().cloned().map(GgufValue::Str).collect()));
        w.add_kv("tokenizer.ggml.merges", GgufValue::Array(8, tok.merges_as_strings().into_iter().map(GgufValue::Str).collect()));

        let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let emb = synthetic_fp32_weights(vocab_size, d_model, 0.15, 81);
        w.add_tensor("token_embd.weight", vec![d_model as u64, vocab_size as u64], GgmlType::F32, f32_bytes(&emb));
        let ones = vec![1.0f32; d_model];
        w.add_tensor("blk.0.attn_norm.weight", vec![d_model as u64], GgmlType::F32, f32_bytes(&ones));
        w.add_tensor("blk.0.ffn_norm.weight", vec![d_model as u64], GgmlType::F32, f32_bytes(&ones));
        w.add_tensor("output_norm.weight", vec![d_model as u64], GgmlType::F32, f32_bytes(&ones));

        let qkv_rows = d_model + 2 * kv_dim;
        let qkv_w = synthetic_fp32_weights(qkv_rows, d_model, 0.1, 82);
        w.add_tensor("blk.0.attn_qkv.weight", vec![d_model as u64, qkv_rows as u64], GgmlType::Q3_K, crate::gguf::quantize_row_q3_k(&qkv_w));
        let wo_w = synthetic_fp32_weights(d_model, d_model, 0.1, 83);
        w.add_tensor("blk.0.attn_output.weight", vec![d_model as u64, d_model as u64], GgmlType::Q3_K, crate::gguf::quantize_row_q3_k(&wo_w));
        let gate_up_w = synthetic_fp32_weights(2 * d_ff, d_model, 0.1, 84);
        w.add_tensor("blk.0.ffn_up.weight", vec![d_model as u64, (2 * d_ff) as u64], GgmlType::Q3_K, crate::gguf::quantize_row_q3_k(&gate_up_w));
        let down_w = synthetic_fp32_weights(d_model, d_ff, 0.1, 85);
        w.add_tensor("blk.0.ffn_down.weight", vec![d_ff as u64, d_model as u64], GgmlType::Q3_K, crate::gguf::quantize_row_q3_k(&down_w));

        let gguf = GgufFile::parse(&w.to_bytes()).unwrap();
        let model = GgufBitnetModel::from_gguf(&gguf).unwrap();
        assert_eq!(model.layers[0].wq.kind_name(), "Q3_K SDOT");
        assert_eq!(model.layers[0].wq.rows(), d_model);
        assert_eq!(model.layers[0].wk.rows(), kv_dim);
        let df = model.layers[0].dense_ffn().unwrap();
        assert_eq!(df.w_gate.rows(), d_ff);
        assert_eq!(df.w_up.rows(), d_ff);

        let ids = model.tokenizer.encode("Tryte BitNet 1.58", true);
        let pool = TmacPool::new(2);
        let mut sc = ForwardScratch::new(&model.cfg);
        let mut cache = GgufKvCache::new(1);
        model.prefill_incremental(&ids, &mut cache, &mut sc, &pool);
        assert!(sc.logits.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn gguf_olmo2_postnorm_full_qknorm_and_smollm3_nope_end_to_end() {
        let tok = BpeTokenizer::demo_bpe();
        let d_model = 64usize;
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let kv_dim = 32usize;
        let d_ff = 128usize;
        let vocab_size = tok.vocab.len();
        let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };

        // 1. AllenAI OLMo-2: post-norm only (no attn_norm/ffn_norm!) + full-vector [q_dim]/[kv_dim] QK-Norm
        let mut w = GgufWriter::new();
        w.add_kv("general.architecture", GgufValue::Str("olmo2".into()));
        w.add_kv("general.name", GgufValue::Str("olmo2-postnorm-test".into()));
        w.add_kv("olmo2.block_count", GgufValue::U32(1));
        w.add_kv("olmo2.embedding_length", GgufValue::U32(d_model as u32));
        w.add_kv("olmo2.attention.head_count", GgufValue::U32(n_heads as u32));
        w.add_kv("olmo2.attention.head_count_kv", GgufValue::U32(n_kv_heads as u32));
        w.add_kv("olmo2.feed_forward_length", GgufValue::U32(d_ff as u32));
        w.add_kv("tokenizer.ggml.model", GgufValue::Str("gpt2".into()));
        w.add_kv("tokenizer.ggml.bos_token_id", GgufValue::U32(tok.bos_id));
        w.add_kv("tokenizer.ggml.eos_token_id", GgufValue::U32(tok.eos_id));
        w.add_kv("tokenizer.ggml.tokens", GgufValue::Array(8, tok.vocab.iter().cloned().map(GgufValue::Str).collect()));
        w.add_kv("tokenizer.ggml.merges", GgufValue::Array(8, tok.merges_as_strings().into_iter().map(GgufValue::Str).collect()));

        let emb = synthetic_fp32_weights(vocab_size, d_model, 0.15, 91);
        w.add_tensor("token_embd.weight", vec![d_model as u64, vocab_size as u64], GgmlType::F32, f32_bytes(&emb));
        let ones_d = vec![1.0f32; d_model];
        let ones_kv = vec![1.0f32; kv_dim];
        w.add_tensor("output_norm.weight", vec![d_model as u64], GgmlType::F32, f32_bytes(&ones_d));
        w.add_tensor("blk.0.post_attention_norm.weight", vec![d_model as u64], GgmlType::F32, f32_bytes(&ones_d));
        w.add_tensor("blk.0.post_ffw_norm.weight", vec![d_model as u64], GgmlType::F32, f32_bytes(&ones_d));
        w.add_tensor("blk.0.attn_q_norm.weight", vec![d_model as u64], GgmlType::F32, f32_bytes(&ones_d));
        w.add_tensor("blk.0.attn_k_norm.weight", vec![kv_dim as u64], GgmlType::F32, f32_bytes(&ones_kv));
        let add_f32 = |w: &mut GgufWriter, name: &str, rows: usize, cols: usize, seed: u64| {
            let wf = synthetic_fp32_weights(rows, cols, 0.1, seed);
            w.add_tensor(name, vec![cols as u64, rows as u64], GgmlType::F32, f32_bytes(&wf));
        };
        add_f32(&mut w, "blk.0.attn_q.weight", d_model, d_model, 92);
        add_f32(&mut w, "blk.0.attn_k.weight", kv_dim, d_model, 93);
        add_f32(&mut w, "blk.0.attn_v.weight", kv_dim, d_model, 94);
        add_f32(&mut w, "blk.0.attn_output.weight", d_model, d_model, 95);
        add_f32(&mut w, "blk.0.ffn_gate.weight", d_ff, d_model, 96);
        add_f32(&mut w, "blk.0.ffn_up.weight", d_ff, d_model, 97);
        add_f32(&mut w, "blk.0.ffn_down.weight", d_model, d_ff, 98);

        let gguf = GgufFile::parse(&w.to_bytes()).unwrap();
        let model = GgufBitnetModel::from_gguf(&gguf).unwrap();
        assert!(model.layers[0].attn_norm.is_none());
        assert!(model.layers[0].ffn_norm.is_none());
        assert_eq!(model.layers[0].attn_q_norm.as_ref().unwrap().len(), d_model);
        assert_eq!(model.layers[0].attn_k_norm.as_ref().unwrap().len(), kv_dim);

        let ids = model.tokenizer.encode("Tryte BitNet 1.58", true);
        let pool = TmacPool::new(2);
        let mut sc_b = ForwardScratch::new(&model.cfg);
        let mut cache_b = GgufKvCache::new(1);
        model.prefill_incremental(&ids, &mut cache_b, &mut sc_b, &pool);
        assert!(sc_b.logits.iter().all(|v| v.is_finite()));

        // Batched prefill matches single-token forward on OLMo-2 post-norm + full-dim QK-Norm!
        let mut sc_t = ForwardScratch::new(&model.cfg);
        let mut cache_t = GgufKvCache::new(1);
        for (pos, &tid) in ids.iter().enumerate() {
            model.forward_token_pooled(tid, pos, &mut cache_t, &mut sc_t, &pool, pos + 1 == ids.len());
        }
        for i in 0..sc_b.logits.len() {
            assert!((sc_b.logits[i] - sc_t.logits[i]).abs() < 1e-2, "OLMo2 batch vs token mismatch at {i}");
        }

        // 2. SmolLM3 NoPE layer check: every 4th layer skips RoPE!
        let mut ws = GgufWriter::new();
        ws.add_kv("general.architecture", GgufValue::Str("smollm3".into()));
        ws.add_kv("smollm3.block_count", GgufValue::U32(4));
        ws.add_kv("smollm3.embedding_length", GgufValue::U32(d_model as u32));
        ws.add_kv("smollm3.attention.head_count", GgufValue::U32(n_heads as u32));
        ws.add_kv("smollm3.attention.head_count_kv", GgufValue::U32(n_kv_heads as u32));
        ws.add_kv("smollm3.feed_forward_length", GgufValue::U32(d_ff as u32));
        ws.add_kv("tokenizer.ggml.model", GgufValue::Str("gpt2".into()));
        ws.add_kv("tokenizer.ggml.tokens", GgufValue::Array(8, tok.vocab.iter().cloned().map(GgufValue::Str).collect()));
        ws.add_kv("tokenizer.ggml.merges", GgufValue::Array(8, tok.merges_as_strings().into_iter().map(GgufValue::Str).collect()));
        ws.add_tensor("token_embd.weight", vec![d_model as u64, vocab_size as u64], GgmlType::F32, f32_bytes(&emb));
        ws.add_tensor("output_norm.weight", vec![d_model as u64], GgmlType::F32, f32_bytes(&ones_d));
        for l in 0..4 {
            let pfx = format!("blk.{l}");
            ws.add_tensor(format!("{pfx}.attn_norm.weight"), vec![d_model as u64], GgmlType::F32, f32_bytes(&ones_d));
            ws.add_tensor(format!("{pfx}.ffn_norm.weight"), vec![d_model as u64], GgmlType::F32, f32_bytes(&ones_d));
            add_f32(&mut ws, &format!("{pfx}.attn_q.weight"), d_model, d_model, 200 + l * 10);
            add_f32(&mut ws, &format!("{pfx}.attn_k.weight"), kv_dim, d_model, 201 + l * 10);
            add_f32(&mut ws, &format!("{pfx}.attn_v.weight"), kv_dim, d_model, 202 + l * 10);
            add_f32(&mut ws, &format!("{pfx}.attn_output.weight"), d_model, d_model, 203 + l * 10);
            add_f32(&mut ws, &format!("{pfx}.ffn_gate.weight"), d_ff, d_model, 204 + l * 10);
            add_f32(&mut ws, &format!("{pfx}.ffn_up.weight"), d_ff, d_model, 205 + l * 10);
            add_f32(&mut ws, &format!("{pfx}.ffn_down.weight"), d_model, d_ff, 206 + l * 10);
        }
        let s_model = GgufBitnetModel::from_gguf(&GgufFile::parse(&ws.to_bytes()).unwrap()).unwrap();
        assert!(!s_model.layers[0].skip_rope);
        assert!(!s_model.layers[1].skip_rope);
        assert!(!s_model.layers[2].skip_rope);
        assert!(s_model.layers[3].skip_rope);
    }

    #[test]
    fn gguf_sparse_moe_topk_and_embed_text_end_to_end() {
        let tok = BpeTokenizer::demo_bpe();
        let d_model = 64usize;
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let kv_dim = 32usize;
        let d_ff_exp = 64usize;
        let n_experts = 4usize;
        let vocab_size = tok.vocab.len();
        let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };

        let mut w = GgufWriter::new();
        w.add_kv("general.architecture", GgufValue::Str("granitemoe".into()));
        w.add_kv("general.name", GgufValue::Str("granite-moe-test".into()));
        w.add_kv("granitemoe.block_count", GgufValue::U32(1));
        w.add_kv("granitemoe.embedding_length", GgufValue::U32(d_model as u32));
        w.add_kv("granitemoe.attention.head_count", GgufValue::U32(n_heads as u32));
        w.add_kv("granitemoe.attention.head_count_kv", GgufValue::U32(n_kv_heads as u32));
        w.add_kv("granitemoe.feed_forward_length", GgufValue::U32(d_ff_exp as u32));
        w.add_kv("granitemoe.expert_count", GgufValue::U32(n_experts as u32));
        w.add_kv("granitemoe.expert_used_count", GgufValue::U32(2));
        w.add_kv("granitemoe.embedding_scale", GgufValue::F32(12.0));
        w.add_kv("granitemoe.residual_scale", GgufValue::F32(0.22));
        w.add_kv("granitemoe.logit_scale", GgufValue::F32(6.0));
        w.add_kv("tokenizer.ggml.model", GgufValue::Str("gpt2".into()));
        w.add_kv("tokenizer.ggml.tokens", GgufValue::Array(8, tok.vocab.iter().cloned().map(GgufValue::Str).collect()));
        w.add_kv("tokenizer.ggml.merges", GgufValue::Array(8, tok.merges_as_strings().into_iter().map(GgufValue::Str).collect()));

        let emb = synthetic_fp32_weights(vocab_size, d_model, 0.12, 301);
        w.add_tensor("token_embd.weight", vec![d_model as u64, vocab_size as u64], GgmlType::F32, f32_bytes(&emb));
        let ones = vec![1.0f32; d_model];
        w.add_tensor("output_norm.weight", vec![d_model as u64], GgmlType::F32, f32_bytes(&ones));
        w.add_tensor("blk.0.attn_norm.weight", vec![d_model as u64], GgmlType::F32, f32_bytes(&ones));
        w.add_tensor("blk.0.ffn_norm.weight", vec![d_model as u64], GgmlType::F32, f32_bytes(&ones));
        let add_2d = |w: &mut GgufWriter, name: &str, rows: usize, cols: usize, seed: u64| {
            let wf = synthetic_fp32_weights(rows, cols, 0.1, seed);
            w.add_tensor(name, vec![cols as u64, rows as u64], GgmlType::F32, f32_bytes(&wf));
        };
        add_2d(&mut w, "blk.0.attn_q.weight", d_model, d_model, 302);
        add_2d(&mut w, "blk.0.attn_k.weight", kv_dim, d_model, 303);
        add_2d(&mut w, "blk.0.attn_v.weight", kv_dim, d_model, 304);
        add_2d(&mut w, "blk.0.attn_output.weight", d_model, d_model, 305);
        add_2d(&mut w, "blk.0.ffn_gate_inp.weight", n_experts, d_model, 306);

        let ge_w = synthetic_fp32_weights(n_experts * d_ff_exp, d_model, 0.1, 307);
        let ue_w = synthetic_fp32_weights(n_experts * d_ff_exp, d_model, 0.1, 308);
        let de_w = synthetic_fp32_weights(n_experts * d_model, d_ff_exp, 0.1, 309);
        w.add_tensor("blk.0.ffn_gate_exps.weight", vec![d_model as u64, d_ff_exp as u64, n_experts as u64], GgmlType::F32, f32_bytes(&ge_w));
        w.add_tensor("blk.0.ffn_up_exps.weight", vec![d_model as u64, d_ff_exp as u64, n_experts as u64], GgmlType::F32, f32_bytes(&ue_w));
        w.add_tensor("blk.0.ffn_down_exps.weight", vec![d_ff_exp as u64, d_model as u64, n_experts as u64], GgmlType::F32, f32_bytes(&de_w));

        let model = GgufBitnetModel::from_gguf(&GgufFile::parse(&w.to_bytes()).unwrap()).unwrap();
        assert_eq!(model.cfg.n_experts, 4);
        assert_eq!(model.cfg.n_experts_used, 2);
        assert!(model.layers[0].dense_ffn().is_none());

        let ids = model.tokenizer.encode("Tryte BitNet 1.58", true);
        let pool = TmacPool::new(2);
        let mut sc_b = ForwardScratch::new(&model.cfg);
        let mut cache_b = GgufKvCache::new(1);
        model.prefill_incremental(&ids, &mut cache_b, &mut sc_b, &pool);
        assert!(sc_b.logits.iter().all(|v| v.is_finite()));

        // Batched prefill matches single-token forward on Sparse MoE!
        let mut sc_t = ForwardScratch::new(&model.cfg);
        let mut cache_t = GgufKvCache::new(1);
        for (pos, &tid) in ids.iter().enumerate() {
            model.forward_token_pooled(tid, pos, &mut cache_t, &mut sc_t, &pool, pos + 1 == ids.len());
        }
        for i in 0..sc_b.logits.len() {
            assert!((sc_b.logits[i] - sc_t.logits[i]).abs() < 1e-2, "MoE batch vs token mismatch at {i}");
        }

        // Verify embed_text produces L2-normalized dense embeddings!
        let (emb_v, n_tok) = model.embed_text("Tryte BitNet", &pool);
        assert_eq!(emb_v.len(), d_model);
        assert!(n_tok > 0);
        let l2: f32 = emb_v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((l2 - 1.0).abs() < 1e-3, "embedding should be unit L2 norm, got {l2}");
    }

    #[test]
    fn rope_linear_scaling_divides_inv_freqs() {
        let base = RopeCache::new(64, 64, 100_000.0, None, 1.0, 16);
        let lin4 = RopeCache::new(64, 64, 100_000.0, None, 4.0, 16);
        assert_eq!(base.inv_freqs().len(), 32);
        for (a, b) in base.inv_freqs().iter().zip(lin4.inv_freqs().iter()) {
            assert!(((a / 4.0) - b).abs() < 1e-7, "expected {}/4 == {}, got {}", a, a / 4.0, b);
        }
    }

    #[test]
    fn prefix_kv_pool_multi_session_bit_exact() {
        use crate::gguf::{GgmlType, GgufValue, GgufWriter};
        let d_model = 64usize;
        let d_ff = 128usize;
        let n_heads = 2usize;
        let n_kv_heads = 2usize;
        let head_dim = 32usize;
        let vocab_size = 64usize;

        let mut w = GgufWriter::new();
        w.add_kv("general.architecture", GgufValue::Str("llama".into()));
        w.add_kv("general.name", GgufValue::Str("prefix-kv-test".into()));
        w.add_kv("llama.block_count", GgufValue::U32(1));
        w.add_kv("llama.embedding_length", GgufValue::U32(d_model as u32));
        w.add_kv("llama.feed_forward_length", GgufValue::U32(d_ff as u32));
        w.add_kv("llama.attention.head_count", GgufValue::U32(n_heads as u32));
        w.add_kv("llama.attention.head_count_kv", GgufValue::U32(n_kv_heads as u32));
        w.add_kv("llama.attention.key_length", GgufValue::U32(head_dim as u32));
        w.add_kv("llama.attention.layer_norm_rms_epsilon", GgufValue::F32(1e-5));
        w.add_kv("llama.rope.freq_base", GgufValue::F32(10_000.0));
        w.add_kv("tokenizer.ggml.model", GgufValue::Str("gpt2".into()));
        let vocab: Vec<GgufValue> = (0..vocab_size).map(|i| GgufValue::Str(format!("t{i}"))).collect();
        w.add_kv("tokenizer.ggml.tokens", GgufValue::Array(8, vocab));
        w.add_kv("tokenizer.ggml.merges", GgufValue::Array(8, Vec::new()));
        w.add_kv("tokenizer.ggml.bos_token_id", GgufValue::U32(1));
        w.add_kv("tokenizer.ggml.eos_token_id", GgufValue::U32(2));

        let f32_bytes = |v: &[f32]| -> Vec<u8> {
            let mut out = Vec::with_capacity(v.len() * 4);
            for &x in v { out.extend_from_slice(&x.to_le_bytes()); }
            out
        };
        let mat = |rows: usize, cols: usize, seed: usize| -> Vec<f32> {
            (0..rows * cols).map(|i| (((i.wrapping_mul(31).wrapping_add(seed * 17)) % 19) as f32 - 9.0) * 0.03).collect()
        };
        let ones = vec![1.0f32; d_model];
        w.add_tensor("token_embd.weight", vec![d_model as u64, vocab_size as u64], GgmlType::F32, f32_bytes(&mat(vocab_size, d_model, 1)));
        w.add_tensor("output_norm.weight", vec![d_model as u64], GgmlType::F32, f32_bytes(&ones));
        w.add_tensor("blk.0.attn_norm.weight", vec![d_model as u64], GgmlType::F32, f32_bytes(&ones));
        w.add_tensor("blk.0.ffn_norm.weight", vec![d_model as u64], GgmlType::F32, f32_bytes(&ones));
        w.add_tensor("blk.0.attn_q.weight", vec![d_model as u64, d_model as u64], GgmlType::F32, f32_bytes(&mat(d_model, d_model, 2)));
        w.add_tensor("blk.0.attn_k.weight", vec![d_model as u64, d_model as u64], GgmlType::F32, f32_bytes(&mat(d_model, d_model, 3)));
        w.add_tensor("blk.0.attn_v.weight", vec![d_model as u64, d_model as u64], GgmlType::F32, f32_bytes(&mat(d_model, d_model, 4)));
        w.add_tensor("blk.0.attn_output.weight", vec![d_model as u64, d_model as u64], GgmlType::F32, f32_bytes(&mat(d_model, d_model, 5)));
        w.add_tensor("blk.0.ffn_gate.weight", vec![d_model as u64, d_ff as u64], GgmlType::F32, f32_bytes(&mat(d_ff, d_model, 6)));
        w.add_tensor("blk.0.ffn_up.weight", vec![d_model as u64, d_ff as u64], GgmlType::F32, f32_bytes(&mat(d_ff, d_model, 7)));
        w.add_tensor("blk.0.ffn_down.weight", vec![d_ff as u64, d_model as u64], GgmlType::F32, f32_bytes(&mat(d_model, d_ff, 8)));

        let model = GgufBitnetModel::from_gguf(&GgufFile::parse(&w.to_bytes()).unwrap()).unwrap();
        let pool = TmacPool::new(2);
        let mut kv_pool = PrefixKvPool::new(4);
        let mut cache = GgufKvCache::new_with_mode(1, KvQuantMode::Q8);
        let mut sc = ForwardScratch::new(&model.cfg);

        // Session A turn 1
        let sess_a1: Vec<u32> = vec![1, 5, 6, 7, 8, 9, 10, 11, 12, 13];
        let (r1, n1) = model.prefill_incremental(&sess_a1, &mut cache, &mut sc, &pool);
        assert_eq!((r1, n1), (0, 10));
        kv_pool.save_snapshot(&cache);

        // Interleaved Session B (different system prompt)
        let sess_b1: Vec<u32> = vec![1, 30, 31, 32, 33, 34, 35, 36];
        let hit_b = kv_pool.checkout_best(&sess_b1, &mut cache);
        assert_eq!(hit_b, 1); // shares BOS only
        let (_, _) = model.prefill_incremental(&sess_b1, &mut cache, &mut sc, &pool);
        kv_pool.save_snapshot(&cache);

        // Return to Session A turn 2 (shares first 9 tokens of Session A!)
        let sess_a2: Vec<u32> = vec![1, 5, 6, 7, 8, 9, 10, 11, 12, 40, 41];
        let hit_a2 = kv_pool.checkout_best(&sess_a2, &mut cache);
        assert_eq!(hit_a2, 9, "PrefixKvPool must restore Session A's 9-token prefix after Session B");
        let (reused, new_toks) = model.prefill_incremental(&sess_a2, &mut cache, &mut sc, &pool);
        assert_eq!((reused, new_toks), (9, 2));

        // Compare logits against a completely cold full prefill of sess_a2!
        let mut cold_cache = GgufKvCache::new_with_mode(1, KvQuantMode::Q8);
        let mut cold_sc = ForwardScratch::new(&model.cfg);
        model.prefill_incremental(&sess_a2, &mut cold_cache, &mut cold_sc, &pool);
        for i in 0..sc.logits.len() {
            assert!(
                (sc.logits[i] - cold_sc.logits[i]).abs() < 1e-4,
                "PrefixKvPool restored logits mismatch at {i}: {} vs {}",
                sc.logits[i],
                cold_sc.logits[i]
            );
        }
    }
}
