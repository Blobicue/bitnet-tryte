// Zero-dependency WebGPU WGSL Full-Model Transformer Engine for bitnet-tryte (v0.13.0)
// Runs full causal Transformers (BitNet, Llama-3, Qwen2.5, Qwen3, Gemma 2/3, Phi-3/4, Granite)
// directly on the browser GPU with packed Q4_32 (0.625 B/weight, 1.80x less VRAM) or Q8_32!
'use strict';

(function (globalScope) {
  const WGSL_EMBED_Q4 = /* wgsl */ `
struct EmbedCfg {
  cols: u32,
  bpr: u32,
  embed_scale: f32,
  _p1: u32,
};
struct StepParams {
  row_local: u32,
  pos: u32,
  seq_len: u32,
  _pad: u32,
};
@group(0) @binding(0) var<storage, read> qs: array<u32>;
@group(0) @binding(1) var<storage, read> scales: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_x: array<f32>;
@group(0) @binding(3) var<uniform> cfg: EmbedCfg;
@group(0) @binding(4) var<uniform> step: StepParams;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let col = gid.x;
  if (col >= cfg.cols) { return; }
  let blk = col >> 5u;
  let in_blk = col & 31u;
  let word_idx = (step.row_local * cfg.bpr + blk) * 4u + (in_blk >> 3u);
  let nib = (qs[word_idx] >> ((in_blk & 7u) * 4u)) & 15u;
  let sc = scales[step.row_local * cfg.bpr + blk];
  out_x[col] = (f32(nib) - 8.0) * sc * cfg.embed_scale;
}
`;

  const WGSL_MATVEC_Q4 = /* wgsl */ `
struct MatCfg {
  rows: u32,
  cols: u32,
  bpr: u32,
  out_offset: u32,
  has_bias: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
};
@group(0) @binding(0) var<storage, read> qs: array<u32>;
@group(0) @binding(1) var<storage, read> scales: array<f32>;
@group(0) @binding(2) var<storage, read> x_in: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_y: array<f32>;
@group(0) @binding(5) var<uniform> cfg: MatCfg;

var<workgroup> sdata: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>
) {
  let r = wid.x;
  let lid = lid_v.x;
  var acc: f32 = 0.0;
  if (r < cfg.rows) {
    let words_per_row = cfg.bpr * 4u;
    let row_blk_base = r * cfg.bpr;
    let row_word_base = row_blk_base * 4u;
    let c8 = vec4<f32>(8.0);
    var w = lid;
    while (w < words_per_row) {
      let blk = w >> 2u;
      let sc = scales[row_blk_base + blk];
      let word = qs[row_word_base + w];
      let q0 = vec4<f32>(
        f32(word & 15u),
        f32((word >> 4u) & 15u),
        f32((word >> 8u) & 15u),
        f32((word >> 12u) & 15u)
      ) - c8;
      let q1 = vec4<f32>(
        f32((word >> 16u) & 15u),
        f32((word >> 20u) & 15u),
        f32((word >> 24u) & 15u),
        f32((word >> 28u) & 15u)
      ) - c8;
      let c0 = w << 3u;
      let x0 = vec4<f32>(x_in[c0], x_in[c0 + 1u], x_in[c0 + 2u], x_in[c0 + 3u]);
      let x1 = vec4<f32>(x_in[c0 + 4u], x_in[c0 + 5u], x_in[c0 + 6u], x_in[c0 + 7u]);
      acc += (dot(q0, x0) + dot(q1, x1)) * sc;
      w += 64u;
    }
  }
  sdata[lid] = acc;
  workgroupBarrier();

  var stride = 32u;
  while (stride > 0u) {
    if (lid < stride) {
      sdata[lid] += sdata[lid + stride];
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }

  if (lid == 0u && r < cfg.rows) {
    var total = sdata[0];
    if (cfg.has_bias != 0u) {
      total += bias[r];
    }
    out_y[cfg.out_offset + r] = total;
  }
}
`;

  const WGSL_EMBED_Q8 = /* wgsl */ `
struct EmbedCfg {
  cols: u32,
  bpr: u32,
  embed_scale: f32,
  _p1: u32,
};
struct StepParams {
  row_local: u32,
  pos: u32,
  seq_len: u32,
  _pad: u32,
};
@group(0) @binding(0) var<storage, read> qs: array<u32>;
@group(0) @binding(1) var<storage, read> scales: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_x: array<f32>;
@group(0) @binding(3) var<uniform> cfg: EmbedCfg;
@group(0) @binding(4) var<uniform> step: StepParams;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let col = gid.x;
  if (col >= cfg.cols) { return; }
  let blk = col >> 5u;
  let in_blk = col & 31u;
  let word_idx = (step.row_local * cfg.bpr + blk) * 8u + (in_blk >> 2u);
  let byte_lane = in_blk & 3u;
  let shift = 24u - byte_lane * 8u;
  let q = (bitcast<i32>(qs[word_idx]) << shift) >> 24u;
  let sc = scales[step.row_local * cfg.bpr + blk];
  out_x[col] = f32(q) * sc * cfg.embed_scale;
}
`;

  const WGSL_HEAD_RMSNORM = /* wgsl */ `
struct HeadNormCfg {
  head_dim: u32,
  eps: f32,
  _p0: u32,
  _p1: u32,
};
@group(0) @binding(0) var<storage, read_write> x_buf: array<f32>;
@group(0) @binding(1) var<storage, read> weight: array<f32>;
@group(0) @binding(2) var<uniform> cfg: HeadNormCfg;

var<workgroup> sdata: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>
) {
  let base = wid.x * cfg.head_dim;
  let lid = lid_v.x;
  var sum_sq: f32 = 0.0;
  var i = lid;
  while (i < cfg.head_dim) {
    let v = x_buf[base + i];
    sum_sq += v * v;
    i += 64u;
  }
  sdata[lid] = sum_sq;
  workgroupBarrier();

  var stride = 32u;
  while (stride > 0u) {
    if (lid < stride) {
      sdata[lid] += sdata[lid + stride];
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }

  let inv_rms = inverseSqrt(sdata[0] / f32(cfg.head_dim) + cfg.eps);
  i = lid;
  while (i < cfg.head_dim) {
    x_buf[base + i] = x_buf[base + i] * inv_rms * weight[i];
    i += 64u;
  }
}
`;

  const WGSL_RMSNORM = /* wgsl */ `
struct NormCfg {
  n: u32,
  eps: f32,
  _p0: u32,
  _p1: u32,
};
@group(0) @binding(0) var<storage, read> x_in: array<f32>;
@group(0) @binding(1) var<storage, read> weight: array<f32>;
@group(0) @binding(2) var<storage, read_write> x_out: array<f32>;
@group(0) @binding(3) var<uniform> cfg: NormCfg;

var<workgroup> sdata: array<f32, 128>;

@compute @workgroup_size(128)
fn main(@builtin(local_invocation_id) lid_v: vec3<u32>) {
  let lid = lid_v.x;
  var sum_sq: f32 = 0.0;
  var i = lid;
  while (i < cfg.n) {
    let v = x_in[i];
    sum_sq += v * v;
    i += 128u;
  }
  sdata[lid] = sum_sq;
  workgroupBarrier();

  var stride = 64u;
  while (stride > 0u) {
    if (lid < stride) {
      sdata[lid] += sdata[lid + stride];
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }

  let inv_rms = inverseSqrt(sdata[0] / f32(cfg.n) + cfg.eps);
  i = lid;
  while (i < cfg.n) {
    x_out[i] = x_in[i] * inv_rms * weight[i];
    i += 128u;
  }
}
`;

  const WGSL_MATVEC_Q8 = /* wgsl */ `
struct MatCfg {
  rows: u32,
  cols: u32,
  bpr: u32,
  out_offset: u32,
  has_bias: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
};
@group(0) @binding(0) var<storage, read> qs: array<u32>;
@group(0) @binding(1) var<storage, read> scales: array<f32>;
@group(0) @binding(2) var<storage, read> x_in: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_y: array<f32>;
@group(0) @binding(5) var<uniform> cfg: MatCfg;

var<workgroup> sdata: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>
) {
  let r = wid.x;
  let lid = lid_v.x;
  var acc: f32 = 0.0;
  if (r < cfg.rows) {
    let words_per_row = cfg.bpr * 8u;
    let row_blk_base = r * cfg.bpr;
    let row_word_base = row_blk_base * 8u;
    var w = lid;
    while (w < words_per_row) {
      let blk = w >> 3u;
      let sc = scales[row_blk_base + blk];
      let word = bitcast<i32>(qs[row_word_base + w]);
      let q0 = f32((word << 24u) >> 24u);
      let q1 = f32((word << 16u) >> 24u);
      let q2 = f32((word << 8u) >> 24u);
      let q3 = f32(word >> 24u);
      let c0 = w << 2u;
      let xv = vec4<f32>(x_in[c0], x_in[c0 + 1u], x_in[c0 + 2u], x_in[c0 + 3u]);
      acc += dot(vec4<f32>(q0, q1, q2, q3), xv) * sc;
      w += 64u;
    }
  }
  sdata[lid] = acc;
  workgroupBarrier();

  var stride = 32u;
  while (stride > 0u) {
    if (lid < stride) {
      sdata[lid] += sdata[lid + stride];
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }

  if (lid == 0u && r < cfg.rows) {
    var total = sdata[0];
    if (cfg.has_bias != 0u) {
      total += bias[r];
    }
    out_y[cfg.out_offset + r] = total;
  }
}
`;

  const WGSL_ROPE_KV = /* wgsl */ `
struct RopeCfg {
  n_heads: u32,
  n_kv_heads: u32,
  head_dim: u32,
  neox: u32,
};
struct StepParams {
  row_local: u32,
  pos: u32,
  seq_len: u32,
  _pad: u32,
};
@group(0) @binding(0) var<storage, read_write> q_buf: array<f32>;
@group(0) @binding(1) var<storage, read> k_buf: array<f32>;
@group(0) @binding(2) var<storage, read> v_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> k_cache: array<f32>;
@group(0) @binding(4) var<storage, read_write> v_cache: array<f32>;
@group(0) @binding(5) var<storage, read> inv_freqs: array<f32>;
@group(0) @binding(6) var<uniform> cfg: RopeCfg;
@group(0) @binding(7) var<uniform> step: StepParams;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let half = cfg.head_dim >> 1u;
  let q_pairs = cfg.n_heads * half;
  let kv_pairs = cfg.n_kv_heads * half;
  let idx = gid.x;
  if (idx >= q_pairs + kv_pairs) { return; }

  if (idx < q_pairs) {
    let h = idx / half;
    let i = idx % half;
    let angle = f32(step.pos) * inv_freqs[i];
    let c = cos(angle);
    let s = sin(angle);
    let base = h * cfg.head_dim;
    var i0: u32;
    var i1: u32;
    if (cfg.neox != 0u) {
      i0 = base + i;
      i1 = base + half + i;
    } else {
      i0 = base + 2u * i;
      i1 = i0 + 1u;
    }
    let v0 = q_buf[i0];
    let v1 = q_buf[i1];
    q_buf[i0] = v0 * c - v1 * s;
    q_buf[i1] = v0 * s + v1 * c;
  } else {
    let rem = idx - q_pairs;
    let kh = rem / half;
    let i = rem % half;
    let angle = f32(step.pos) * inv_freqs[i];
    let c = cos(angle);
    let s = sin(angle);
    let base = kh * cfg.head_dim;
    var i0: u32;
    var i1: u32;
    if (cfg.neox != 0u) {
      i0 = base + i;
      i1 = base + half + i;
    } else {
      i0 = base + 2u * i;
      i1 = i0 + 1u;
    }
    let k0 = k_buf[i0];
    let k1 = k_buf[i1];
    let kv_dim = cfg.n_kv_heads * cfg.head_dim;
    let dst_base = step.pos * kv_dim;
    k_cache[dst_base + i0] = k0 * c - k1 * s;
    k_cache[dst_base + i1] = k0 * s + k1 * c;
    v_cache[dst_base + i0] = v_buf[i0];
    v_cache[dst_base + i1] = v_buf[i1];
  }
}
`;

  const WGSL_GQA_ATTN = /* wgsl */ `
struct AttnCfg {
  n_heads: u32,
  n_kv_heads: u32,
  head_dim: u32,
  max_seq: u32,
  attn_scale: f32,
  attn_softcap: f32,
  sliding_window: u32,
  _p0: u32,
};
struct StepParams {
  row_local: u32,
  pos: u32,
  seq_len: u32,
  _pad: u32,
};
@group(0) @binding(0) var<storage, read> q_buf: array<f32>;
@group(0) @binding(1) var<storage, read> k_cache: array<f32>;
@group(0) @binding(2) var<storage, read> v_cache: array<f32>;
@group(0) @binding(3) var<storage, read_write> scores: array<f32>;
@group(0) @binding(4) var<storage, read_write> attn_out: array<f32>;
@group(0) @binding(5) var<uniform> cfg: AttnCfg;
@group(0) @binding(6) var<uniform> step: StepParams;

var<workgroup> sdata: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>
) {
  let h = wid.x;
  let lid = lid_v.x;
  let seq_len = step.seq_len;
  let hd = cfg.head_dim;
  let kv_group = cfg.n_heads / cfg.n_kv_heads;
  let kv_h = h / kv_group;
  let kv_dim = cfg.n_kv_heads * hd;
  let q_off = h * hd;
  let kv_off = kv_h * hd;
  let score_base = h * cfg.max_seq;
  let t_start = select(0u, seq_len - cfg.sliding_window, cfg.sliding_window > 0u && seq_len > cfg.sliding_window);

  // Phase 1: Q·K^T * attn_scale (+ optional Gemma logit softcap) and max score across t_start..seq_len
  var local_max: f32 = -1e30;
  var t = t_start + lid;
  while (t < seq_len) {
    let k_base = t * kv_dim + kv_off;
    var dot_v: f32 = 0.0;
    var d = 0u;
    while (d < hd) {
      dot_v += q_buf[q_off + d] * k_cache[k_base + d];
      d += 1u;
    }
    var sc = dot_v * cfg.attn_scale;
    if (cfg.attn_softcap > 0.0) {
      sc = cfg.attn_softcap * tanh(sc / cfg.attn_softcap);
    }
    scores[score_base + t] = sc;
    local_max = max(local_max, sc);
    t += 64u;
  }
  sdata[lid] = local_max;
  workgroupBarrier();

  var stride = 32u;
  while (stride > 0u) {
    if (lid < stride) {
      sdata[lid] = max(sdata[lid], sdata[lid + stride]);
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }
  let max_s = sdata[0];

  // Phase 2: exp(s - max) and sum
  var local_sum: f32 = 0.0;
  t = t_start + lid;
  while (t < seq_len) {
    let e = exp(scores[score_base + t] - max_s);
    scores[score_base + t] = e;
    local_sum += e;
    t += 64u;
  }
  sdata[lid] = local_sum;
  workgroupBarrier();

  stride = 32u;
  while (stride > 0u) {
    if (lid < stride) {
      sdata[lid] += sdata[lid + stride];
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }
  let inv_sum = 1.0 / max(sdata[0], 1e-20);

  // Phase 3: Weighted sum of V
  var d = lid;
  while (d < hd) {
    var acc: f32 = 0.0;
    var ti = t_start;
    while (ti < seq_len) {
      let w = scores[score_base + ti] * inv_sum;
      acc += w * v_cache[ti * kv_dim + kv_off + d];
      ti += 1u;
    }
    attn_out[q_off + d] = acc;
    d += 64u;
  }
}
`;

  const WGSL_FFN_ACT_MUL = /* wgsl */ `
struct ActCfg {
  n: u32,
  act_mode: u32,
  _p0: u32,
  _p1: u32,
};
@group(0) @binding(0) var<storage, read_write> gate: array<f32>;
@group(0) @binding(1) var<storage, read> up: array<f32>;
@group(0) @binding(2) var<uniform> cfg: ActCfg;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= cfg.n) { return; }
  let g = gate[i];
  var act: f32;
  if (cfg.act_mode == 1u) {
    let r = max(g, 0.0);
    act = r * r;
  } else if (cfg.act_mode == 2u) {
    let inner = 0.7978845608 * g * (1.0 + 0.044715 * g * g);
    act = 0.5 * g * (1.0 + tanh(inner));
  } else {
    act = g / (1.0 + exp(-g));
  }
  gate[i] = act * up[i];
}
`;

  const WGSL_VEC_ADD = /* wgsl */ `
struct AddCfg {
  n: u32,
  scale: f32,
  _p1: u32,
  _p2: u32,
};
@group(0) @binding(0) var<storage, read_write> x_buf: array<f32>;
@group(0) @binding(1) var<storage, read> y_buf: array<f32>;
@group(0) @binding(2) var<uniform> cfg: AddCfg;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= cfg.n) { return; }
  x_buf[i] = x_buf[i] + y_buf[i] * cfg.scale;
}
`;

  // Sparse Mixture-of-Experts (MoE) Top-k Softmax Router (1 workgroup, up to 128 experts, zero CPU readback!)
  const WGSL_MOE_ROUTER = /* wgsl */ `
struct MoeRouterCfg {
  n_experts: u32,
  top_k: u32,
  d_model: u32,
  norm_w: u32,
  weights_scale: f32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
};
@group(0) @binding(0) var<storage, read> router_w: array<f32>;
@group(0) @binding(1) var<storage, read> x_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> top_idx: array<u32>;
@group(0) @binding(3) var<storage, read_write> top_w: array<f32>;
@group(0) @binding(4) var<uniform> cfg: MoeRouterCfg;

var<workgroup> s_logits: array<f32, 128>;
var<workgroup> s_used: array<u32, 128>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid_v: vec3<u32>) {
  let lid = lid_v.x;
  var e = lid;
  while (e < cfg.n_experts) {
    let base = e * cfg.d_model;
    var acc: f32 = 0.0;
    var i: u32 = 0u;
    while (i < cfg.d_model) {
      acc += router_w[base + i] * x_in[i];
      i += 1u;
    }
    s_logits[e] = acc;
    s_used[e] = 0u;
    e += 64u;
  }
  workgroupBarrier();

  if (lid == 0u) {
    var max_l: f32 = -1e30;
    for (var i: u32 = 0u; i < cfg.n_experts; i = i + 1u) {
      if (s_logits[i] > max_l) { max_l = s_logits[i]; }
    }
    var sum_exp: f32 = 0.0;
    for (var i: u32 = 0u; i < cfg.n_experts; i = i + 1u) {
      let ev = exp(s_logits[i] - max_l);
      s_logits[i] = ev;
      sum_exp += ev;
    }
    let inv_sum = select(1.0 / f32(cfg.n_experts), 1.0 / sum_exp, sum_exp > 0.0);
    for (var i: u32 = 0u; i < cfg.n_experts; i = i + 1u) {
      s_logits[i] = s_logits[i] * inv_sum;
    }
    var top_sum: f32 = 0.0;
    for (var k: u32 = 0u; k < cfg.top_k; k = k + 1u) {
      var best_i: u32 = 0u;
      var best_v: f32 = -1e30;
      for (var i: u32 = 0u; i < cfg.n_experts; i = i + 1u) {
        if (s_used[i] == 0u && s_logits[i] > best_v) {
          best_v = s_logits[i];
          best_i = i;
        }
      }
      s_used[best_i] = 1u;
      top_idx[k] = best_i;
      top_w[k] = best_v;
      top_sum += best_v;
    }
    let norm_scale = select(cfg.weights_scale, cfg.weights_scale / top_sum, cfg.norm_w != 0u && top_sum > 0.0);
    for (var k: u32 = 0u; k < cfg.top_k; k = k + 1u) {
      top_w[k] = top_w[k] * norm_scale;
    }
  }
}
`;

  // Batched Top-k Expert Gate/Up projection (Q4_32): dispatch (rows_per_exp, top_k, 1)
  const WGSL_MOE_EXP_MATVEC_Q4 = /* wgsl */ `
struct MoeMatCfg {
  rows_per_exp: u32,
  cols: u32,
  bpr: u32,
  top_k: u32,
};
@group(0) @binding(0) var<storage, read> qs: array<u32>;
@group(0) @binding(1) var<storage, read> scales: array<f32>;
@group(0) @binding(2) var<storage, read> x_in: array<f32>;
@group(0) @binding(3) var<storage, read> top_idx: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_y: array<f32>;
@group(0) @binding(5) var<uniform> cfg: MoeMatCfg;

var<workgroup> sdata: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>
) {
  let r = wid.x;
  let slot = wid.y;
  let lid = lid_v.x;
  var acc: f32 = 0.0;
  if (r < cfg.rows_per_exp && slot < cfg.top_k) {
    let e = top_idx[slot];
    let row_abs = e * cfg.rows_per_exp + r;
    let words_per_row = cfg.bpr * 4u;
    let row_blk_base = row_abs * cfg.bpr;
    let row_word_base = row_blk_base * 4u;
    var w = lid;
    while (w < words_per_row) {
      let blk = w >> 2u;
      let sc = scales[row_blk_base + blk];
      let word = qs[row_word_base + w];
      let c0 = w << 3u;
      let q0 = vec4<f32>(
        f32(word & 15u) - 8.0,
        f32((word >> 4u) & 15u) - 8.0,
        f32((word >> 8u) & 15u) - 8.0,
        f32((word >> 12u) & 15u) - 8.0
      );
      let q1 = vec4<f32>(
        f32((word >> 16u) & 15u) - 8.0,
        f32((word >> 20u) & 15u) - 8.0,
        f32((word >> 24u) & 15u) - 8.0,
        f32((word >> 28u) & 15u) - 8.0
      );
      let x0 = vec4<f32>(x_in[c0], x_in[c0 + 1u], x_in[c0 + 2u], x_in[c0 + 3u]);
      let x1 = vec4<f32>(x_in[c0 + 4u], x_in[c0 + 5u], x_in[c0 + 6u], x_in[c0 + 7u]);
      acc += (dot(q0, x0) + dot(q1, x1)) * sc;
      w += 64u;
    }
  }
  sdata[lid] = acc;
  workgroupBarrier();
  var stride = 32u;
  while (stride > 0u) {
    if (lid < stride) { sdata[lid] += sdata[lid + stride]; }
    workgroupBarrier();
    stride = stride >> 1u;
  }
  if (lid == 0u && r < cfg.rows_per_exp && slot < cfg.top_k) {
    out_y[slot * cfg.rows_per_exp + r] = sdata[0];
  }
}
`;

  const WGSL_MOE_EXP_MATVEC_Q8 = /* wgsl */ `
struct MoeMatCfg {
  rows_per_exp: u32,
  cols: u32,
  bpr: u32,
  top_k: u32,
};
@group(0) @binding(0) var<storage, read> qs: array<u32>;
@group(0) @binding(1) var<storage, read> scales: array<f32>;
@group(0) @binding(2) var<storage, read> x_in: array<f32>;
@group(0) @binding(3) var<storage, read> top_idx: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_y: array<f32>;
@group(0) @binding(5) var<uniform> cfg: MoeMatCfg;

var<workgroup> sdata: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>
) {
  let r = wid.x;
  let slot = wid.y;
  let lid = lid_v.x;
  var acc: f32 = 0.0;
  if (r < cfg.rows_per_exp && slot < cfg.top_k) {
    let e = top_idx[slot];
    let row_abs = e * cfg.rows_per_exp + r;
    let words_per_row = cfg.bpr * 8u;
    let row_blk_base = row_abs * cfg.bpr;
    let row_word_base = row_blk_base * 8u;
    var w = lid;
    while (w < words_per_row) {
      let blk = w >> 3u;
      let sc = scales[row_blk_base + blk];
      let word = bitcast<i32>(qs[row_word_base + w]);
      let q0 = f32((word << 24u) >> 24u);
      let q1 = f32((word << 16u) >> 24u);
      let q2 = f32((word << 8u) >> 24u);
      let q3 = f32(word >> 24u);
      let c0 = w << 2u;
      let xv = vec4<f32>(x_in[c0], x_in[c0 + 1u], x_in[c0 + 2u], x_in[c0 + 3u]);
      acc += dot(vec4<f32>(q0, q1, q2, q3), xv) * sc;
      w += 64u;
    }
  }
  sdata[lid] = acc;
  workgroupBarrier();
  var stride = 32u;
  while (stride > 0u) {
    if (lid < stride) { sdata[lid] += sdata[lid + stride]; }
    workgroupBarrier();
    stride = stride >> 1u;
  }
  if (lid == 0u && r < cfg.rows_per_exp && slot < cfg.top_k) {
    out_y[slot * cfg.rows_per_exp + r] = sdata[0];
  }
}
`;

  // Fused Top-k Expert Down-Projection + Weighted Accumulation (Q4_32): dispatch (d_model, 1, 1)
  const WGSL_MOE_DOWN_ACCUM_Q4 = /* wgsl */ `
struct MoeDownCfg {
  d_model: u32,
  d_ff_exp: u32,
  bpr: u32,
  top_k: u32,
};
@group(0) @binding(0) var<storage, read> qs: array<u32>;
@group(0) @binding(1) var<storage, read> scales: array<f32>;
@group(0) @binding(2) var<storage, read> x_slots: array<f32>;
@group(0) @binding(3) var<storage, read> top_idx: array<u32>;
@group(0) @binding(4) var<storage, read> top_w: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_y: array<f32>;
@group(0) @binding(6) var<uniform> cfg: MoeDownCfg;

var<workgroup> sdata: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>
) {
  let r = wid.x;
  let lid = lid_v.x;
  var total: f32 = 0.0;
  if (r < cfg.d_model) {
    let words_per_row = cfg.bpr * 4u;
    for (var slot: u32 = 0u; slot < cfg.top_k; slot = slot + 1u) {
      let e = top_idx[slot];
      let w_e = top_w[slot];
      let row_abs = e * cfg.d_model + r;
      let row_blk_base = row_abs * cfg.bpr;
      let row_word_base = row_blk_base * 4u;
      let x_base = slot * cfg.d_ff_exp;
      var slot_acc: f32 = 0.0;
      var w = lid;
      while (w < words_per_row) {
        let blk = w >> 2u;
        let sc = scales[row_blk_base + blk];
        let word = qs[row_word_base + w];
        let c0 = x_base + (w << 3u);
        let q0 = vec4<f32>(
          f32(word & 15u) - 8.0,
          f32((word >> 4u) & 15u) - 8.0,
          f32((word >> 8u) & 15u) - 8.0,
          f32((word >> 12u) & 15u) - 8.0
        );
        let q1 = vec4<f32>(
          f32((word >> 16u) & 15u) - 8.0,
          f32((word >> 20u) & 15u) - 8.0,
          f32((word >> 24u) & 15u) - 8.0,
          f32((word >> 28u) & 15u) - 8.0
        );
        let x0 = vec4<f32>(x_slots[c0], x_slots[c0 + 1u], x_slots[c0 + 2u], x_slots[c0 + 3u]);
        let x1 = vec4<f32>(x_slots[c0 + 4u], x_slots[c0 + 5u], x_slots[c0 + 6u], x_slots[c0 + 7u]);
        slot_acc += (dot(q0, x0) + dot(q1, x1)) * sc;
        w += 64u;
      }
      total += w_e * slot_acc;
    }
  }
  sdata[lid] = total;
  workgroupBarrier();
  var stride = 32u;
  while (stride > 0u) {
    if (lid < stride) { sdata[lid] += sdata[lid + stride]; }
    workgroupBarrier();
    stride = stride >> 1u;
  }
  if (lid == 0u && r < cfg.d_model) {
    out_y[r] = sdata[0];
  }
}
`;

  const WGSL_MOE_DOWN_ACCUM_Q8 = /* wgsl */ `
struct MoeDownCfg {
  d_model: u32,
  d_ff_exp: u32,
  bpr: u32,
  top_k: u32,
};
@group(0) @binding(0) var<storage, read> qs: array<u32>;
@group(0) @binding(1) var<storage, read> scales: array<f32>;
@group(0) @binding(2) var<storage, read> x_slots: array<f32>;
@group(0) @binding(3) var<storage, read> top_idx: array<u32>;
@group(0) @binding(4) var<storage, read> top_w: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_y: array<f32>;
@group(0) @binding(6) var<uniform> cfg: MoeDownCfg;

var<workgroup> sdata: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>
) {
  let r = wid.x;
  let lid = lid_v.x;
  var total: f32 = 0.0;
  if (r < cfg.d_model) {
    let words_per_row = cfg.bpr * 8u;
    for (var slot: u32 = 0u; slot < cfg.top_k; slot = slot + 1u) {
      let e = top_idx[slot];
      let w_e = top_w[slot];
      let row_abs = e * cfg.d_model + r;
      let row_blk_base = row_abs * cfg.bpr;
      let row_word_base = row_blk_base * 8u;
      let x_base = slot * cfg.d_ff_exp;
      var slot_acc: f32 = 0.0;
      var w = lid;
      while (w < words_per_row) {
        let blk = w >> 3u;
        let sc = scales[row_blk_base + blk];
        let word = bitcast<i32>(qs[row_word_base + w]);
        let q0 = f32((word << 24u) >> 24u);
        let q1 = f32((word << 16u) >> 24u);
        let q2 = f32((word << 8u) >> 24u);
        let q3 = f32(word >> 24u);
        let c0 = x_base + (w << 2u);
        let xv = vec4<f32>(x_slots[c0], x_slots[c0 + 1u], x_slots[c0 + 2u], x_slots[c0 + 3u]);
        slot_acc += dot(vec4<f32>(q0, q1, q2, q3), xv) * sc;
        w += 64u;
      }
      total += w_e * slot_acc;
    }
  }
  sdata[lid] = total;
  workgroupBarrier();
  var stride = 32u;
  while (stride > 0u) {
    if (lid < stride) { sdata[lid] += sdata[lid + stride]; }
    workgroupBarrier();
    stride = stride >> 1u;
  }
  if (lid == 0u && r < cfg.d_model) {
    out_y[r] = sdata[0];
  }
}
`;

  // Exact same sampling algorithm as Rust `sample_token` (repeat penalty, greedy / top-k / top-p).
  function sampleTokenJs(logits, recent, temp, topK, topP, repeatPenalty, rngState) {
    const n = logits.length;
    const penSet = new Set();
    const start = Math.max(0, recent.length - 64);
    for (let i = start; i < recent.length; i++) {
      penSet.add(recent[i]);
    }
    if (temp <= 1e-6) {
      let bestId = 0;
      let bestVal = -Infinity;
      for (let i = 0; i < n; i++) {
        let v = logits[i];
        if (repeatPenalty !== 1.0 && penSet.has(i)) {
          v = v > 0 ? v / repeatPenalty : v * repeatPenalty;
        }
        if (v > bestVal) {
          bestVal = v;
          bestId = i;
        }
      }
      return { token: bestId, rng: rngState };
    }

    // Find top-K candidates cleanly without sorting full 150k vocab
    const k = Math.max(1, Math.min(topK || 40, n));
    const topIds = new Int32Array(k);
    const topVals = new Float32Array(k);
    topVals.fill(-Infinity);
    let minPos = 0;
    let minVal = -Infinity;
    for (let i = 0; i < n; i++) {
      let v = logits[i];
      if (repeatPenalty !== 1.0 && penSet.has(i)) {
        v = v > 0 ? v / repeatPenalty : v * repeatPenalty;
      }
      if (v > minVal) {
        topIds[minPos] = i;
        topVals[minPos] = v;
        minPos = 0;
        minVal = topVals[0];
        for (let j = 1; j < k; j++) {
          if (topVals[j] < minVal) {
            minVal = topVals[j];
            minPos = j;
          }
        }
      }
    }

    // Sort top-K descending
    const pairs = [];
    for (let j = 0; j < k; j++) {
      if (topVals[j] > -Infinity) pairs.push([topIds[j], topVals[j]]);
    }
    pairs.sort((a, b) => b[1] - a[1]);
    const maxV = pairs[0][1];
    const invT = 1.0 / temp;
    let sumP = 0.0;
    for (let j = 0; j < pairs.length; j++) {
      const p = Math.exp((pairs[j][1] - maxV) * invT);
      pairs[j][1] = p;
      sumP += p;
    }
    // Nucleus (top-p) truncation
    let cum = 0.0;
    let cut = pairs.length;
    const pLim = topP || 0.9;
    for (let j = 0; j < pairs.length; j++) {
      pairs[j][1] /= sumP;
      cum += pairs[j][1];
      if (cum >= pLim) {
        cut = j + 1;
        break;
      }
    }
    let norm = 0.0;
    for (let j = 0; j < cut; j++) norm += pairs[j][1];

    // xorshift64* (BigInt so it matches Rust u64 cleanly)
    let x = BigInt(rngState || 42);
    x ^= x >> 12n;
    x ^= (x << 25n) & 0xffffffffffffffffn;
    x ^= x >> 27n;
    const u = Number(((x * 2685821657736338717n) & 0xffffffffffffffffn) >> 11n) / 9007199254740992.0;

    let acc = 0.0;
    let chosen = pairs[0][0];
    for (let j = 0; j < cut; j++) {
      acc += pairs[j][1] / norm;
      if (u <= acc) {
        chosen = pairs[j][0];
        break;
      }
    }
    return { token: chosen, rng: x };
  }

  class WebGpuLlmEngine {
    constructor(device, adapterInfo) {
      this.device = device;
      this.adapterInfo = adapterInfo || 'WebGPU';
      this.buffers = [];
      this.meta = null;
      this.maxSeq = 1024;
      this.cachedTokens = [];
      this.vramBytes = 0;
      this.pipelines = null;
    }

    static async probe() {
      if (typeof navigator === 'undefined' || !navigator.gpu) {
        return { available: false, reason: 'navigator.gpu unavailable in Worker' };
      }
      try {
        const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
        if (!adapter) {
          return { available: false, reason: 'No WebGPU adapter found' };
        }
        const maxBuf = Math.min(adapter.limits.maxBufferSize || 268435456, 1073741824);
        const maxBind = Math.min(adapter.limits.maxStorageBufferBindingSize || 134217728, 536870912);
        const device = await adapter.requestDevice({
          requiredLimits: {
            maxBufferSize: maxBuf,
            maxStorageBufferBindingSize: maxBind,
          },
        });
        let name = 'WebGPU GPU';
        try {
          const info = adapter.info || (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo() : null);
          if (info) {
            const parts = [info.vendor, info.architecture, info.description].filter(Boolean);
            if (parts.length) name = parts.join(' ');
          }
        } catch (_) {}
        return { available: true, device, adapterName: name, maxStorageBinding: maxBind };
      } catch (err) {
        return { available: false, reason: String(err && err.message ? err.message : err) };
      }
    }

    _trackBuffer(buf) {
      this.buffers.push(buf);
      this.vramBytes += buf.size;
      return buf;
    }

    _makeStorageBuffer(byteLength, usage) {
      const aligned = Math.max(16, (byteLength + 3) & ~3);
      return this._trackBuffer(this.device.createBuffer({
        size: aligned,
        usage: usage || (GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST),
      }));
    }

    _uploadTypedArray(typedArr, usage) {
      const byteLen = Math.max(16, (typedArr.byteLength + 3) & ~3);
      const buf = this._trackBuffer(this.device.createBuffer({
        size: byteLen,
        usage: usage || (GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST),
      }));
      this.device.queue.writeBuffer(buf, 0, typedArr.buffer, typedArr.byteOffset, typedArr.byteLength);
      return buf;
    }

    _makeUniformU32(u32List) {
      const arr = new Uint32Array(u32List);
      return this._uploadTypedArray(arr, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    }

    _makeUniformMixed(u32AndF32) {
      const ab = new ArrayBuffer(16);
      const u32 = new Uint32Array(ab);
      const f32 = new Float32Array(ab);
      u32[0] = u32AndF32.u0 >>> 0;
      f32[1] = u32AndF32.f1;
      u32[2] = (u32AndF32.u2 || 0) >>> 0;
      u32[3] = (u32AndF32.u3 || 0) >>> 0;
      return this._uploadTypedArray(u32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    }

    _makeUniformBytes(byteLen, fillFn) {
      const ab = new ArrayBuffer(byteLen);
      const u32 = new Uint32Array(ab);
      const f32 = new Float32Array(ab);
      fillFn(u32, f32);
      return this._uploadTypedArray(u32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    }

    async _initPipelines() {
      if (this.pipelines) return;
      const d = this.device;
      d.pushErrorScope('validation');
      const mk = (code) => d.createComputePipeline({
        layout: 'auto',
        compute: { module: d.createShaderModule({ code }), entryPoint: 'main' },
      });
      this.pipelines = {
        embedQ4: mk(WGSL_EMBED_Q4),
        embedQ8: mk(WGSL_EMBED_Q8),
        rmsnorm: mk(WGSL_RMSNORM),
        headRmsnorm: mk(WGSL_HEAD_RMSNORM),
        matvecQ4: mk(WGSL_MATVEC_Q4),
        matvecQ8: mk(WGSL_MATVEC_Q8),
        ropeKv: mk(WGSL_ROPE_KV),
        gqa: mk(WGSL_GQA_ATTN),
        ffnAct: mk(WGSL_FFN_ACT_MUL),
        vecAdd: mk(WGSL_VEC_ADD),
        moeRouter: mk(WGSL_MOE_ROUTER),
        moeExpMatvecQ4: mk(WGSL_MOE_EXP_MATVEC_Q4),
        moeExpMatvecQ8: mk(WGSL_MOE_EXP_MATVEC_Q8),
        moeDownAccumQ4: mk(WGSL_MOE_DOWN_ACCUM_Q4),
        moeDownAccumQ8: mk(WGSL_MOE_DOWN_ACCUM_Q8),
      };
      const err = await d.popErrorScope();
      if (err) {
        throw new Error('WGSL pipeline validation error: ' + err.message);
      }
    }

    _uploadStagedQ8Matrix(wasm, readJsonFn, extraMeta) {
      const info = readJsonFn();
      if (info.error) throw new Error(info.error);
      const qsPtr = wasm.wasm_gpu_u32_ptr() >>> 0;
      const qsLen = wasm.wasm_gpu_u32_len() >>> 0;
      const scPtr = wasm.wasm_gpu_f32_ptr() >>> 0;
      const scLen = wasm.wasm_gpu_f32_len() >>> 0;
      const qsView = new Uint32Array(wasm.memory.buffer, qsPtr, qsLen);
      const scView = new Float32Array(wasm.memory.buffer, scPtr, scLen);
      const qsBuf = this._uploadTypedArray(qsView);
      const scBuf = this._uploadTypedArray(scView);
      return {
        rows: info.rows,
        cols: info.cols,
        bpr: info.cols / 32,
        qsBuf,
        scBuf,
        ...(extraMeta || {}),
      };
    }

    _uploadStagedQ4Matrix(wasm, readJsonFn, extraMeta) {
      return this._uploadStagedQ8Matrix(wasm, readJsonFn, extraMeta);
    }

    _uploadStagedF32Vec(wasm, len) {
      if (!len) return null;
      const ptr = wasm.wasm_gpu_f32_ptr() >>> 0;
      const view = new Float32Array(wasm.memory.buffer, ptr, len);
      return this._uploadTypedArray(view);
    }

    _buildMatvecBindGroup(mat, xBuf, biasBuf, outBuf, outOffset, forceQ8) {
      const cfgBuf = this._makeUniformU32([
        mat.rows, mat.cols, mat.bpr, outOffset || 0,
        biasBuf ? 1 : 0, 0, 0, 0,
      ]);
      const isQ4 = this.useQ4 && !forceQ8;
      const matPipe = isQ4 ? this.pipelines.matvecQ4 : this.pipelines.matvecQ8;
      const bg = this.device.createBindGroup({
        layout: matPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: mat.qsBuf } },
          { binding: 1, resource: { buffer: mat.scBuf } },
          { binding: 2, resource: { buffer: xBuf } },
          { binding: 3, resource: { buffer: biasBuf || this.zeroBiasBuf } },
          { binding: 4, resource: { buffer: outBuf } },
          { binding: 5, resource: { buffer: cfgBuf } },
        ],
      });
      return { bg, rows: mat.rows, isQ4 };
    }

    _buildRmsNormBindGroup(xInBuf, wBuf, xOutBuf, n, eps) {
      const cfgBuf = this._makeUniformMixed({ u0: n, f1: eps });
      return this.device.createBindGroup({
        layout: this.pipelines.rmsnorm.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: xInBuf } },
          { binding: 1, resource: { buffer: wBuf } },
          { binding: 2, resource: { buffer: xOutBuf } },
          { binding: 3, resource: { buffer: cfgBuf } },
        ],
      });
    }

    _buildHeadRmsNormBindGroup(xBuf, wBuf, headDim, eps) {
      const cfgBuf = this._makeUniformMixed({ u0: headDim, f1: eps });
      return this.device.createBindGroup({
        layout: this.pipelines.headRmsnorm.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: xBuf } },
          { binding: 1, resource: { buffer: wBuf } },
          { binding: 2, resource: { buffer: cfgBuf } },
        ],
      });
    }

    async loadFromWasm(wasm, readJsonFn, onProgress, quantMode) {
      this.destroy();
      await this._initPipelines();
      this.useQ4 = (quantMode !== 'q8') && typeof wasm.wasm_gpu_stage_layer_matrix_q4 === 'function';
      this.quantLabel = this.useQ4 ? 'Q4_32' : 'Q8_32';

      wasm.wasm_gpu_model_meta();
      const meta = readJsonFn();
      if (meta.error) throw new Error(meta.error);
      this.meta = meta;
      const { n_layers, d_model, n_heads, n_kv_heads, d_ff, vocab_size, rms_eps, use_relu2, neox_rope } = meta;
      const head_dim = meta.head_dim || (d_model / n_heads);
      const q_dim = meta.q_dim || (n_heads * head_dim);
      const kv_dim = n_kv_heads * head_dim;
      const d_pad = Math.ceil(d_model / 32) * 32;
      const q_pad = Math.ceil(q_dim / 32) * 32;
      const kv_pad = Math.ceil(kv_dim / 32) * 32;
      const dff_pad = Math.ceil(d_ff / 32) * 32;
      const embed_scale = meta.embed_scale || 1.0;
      const attn_scale = meta.attn_scale || (1.0 / Math.sqrt(head_dim));
      const attn_softcap = meta.attn_logit_softcap || 0.0;
      const sliding_window = meta.sliding_window || 0;
      const act_mode = meta.ffn_act === 'relu2' ? 1 : (meta.ffn_act === 'geglu' ? 2 : (use_relu2 ? 1 : 0));
      this.maxSeq = n_layers >= 24 ? 1024 : 2048;

      const d = this.device;
      d.pushErrorScope('validation');

      // Reusable dummy bias buffer (16 bytes) and step uniform buffer (16 bytes)
      this.zeroBiasBuf = this._uploadTypedArray(new Float32Array(4));
      this.stepUniformBuf = this._trackBuffer(d.createBuffer({
        size: 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      }));

      // Reusable activation scratch buffers
      const rw = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
      this.xBuf = this._makeStorageBuffer(d_pad * 4, rw);
      this.xnBuf = this._makeStorageBuffer(d_pad * 4, rw);
      this.qBuf = this._makeStorageBuffer(q_pad * 4, rw);
      this.kBuf = this._makeStorageBuffer(Math.max(kv_pad, 32) * 4, rw);
      this.vBuf = this._makeStorageBuffer(Math.max(kv_pad, 32) * 4, rw);
      this.attnBuf = this._makeStorageBuffer(q_pad * 4, rw);
      this.attnNBuf = this._makeStorageBuffer(q_pad * 4, rw);
      this.projBuf = this._makeStorageBuffer(d_pad * 4, rw);
      this.gateBuf = this._makeStorageBuffer(dff_pad * 4, rw);
      this.upBuf = this._makeStorageBuffer(dff_pad * 4, rw);
      this.ffNBuf = this._makeStorageBuffer(dff_pad * 4, rw);
      this.scoresBuf = this._makeStorageBuffer(n_heads * this.maxSeq * 4, rw);
      this.logitsBuf = this._makeStorageBuffer(vocab_size * 4, rw);
      this.logitsReadBuf = this._trackBuffer(d.createBuffer({
        size: vocab_size * 4,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      }));
      this.embReadBuf = this._trackBuffer(d.createBuffer({
        size: d_pad * 4,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      }));
      this.embAccBuf = this._makeStorageBuffer(d_pad * 4, rw);
      this.batchStepBuf = this._trackBuffer(d.createBuffer({
        size: Math.max(this.maxSeq, 256) * 16,
        usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
      }));
      const topKMax = Math.max(meta.n_experts_used || 1, 1);
      const moeSlotCap = Math.max(topKMax * dff_pad, dff_pad);
      this.moeTopIdxBuf = this._makeStorageBuffer(Math.max(topKMax, 4) * 4, rw);
      this.moeTopWBuf = this._makeStorageBuffer(Math.max(topKMax, 4) * 4, rw);
      this.moeGateBuf = meta.n_experts > 0 ? this._makeStorageBuffer(moeSlotCap * 4, rw) : null;
      this.moeUpBuf = meta.n_experts > 0 ? this._makeStorageBuffer(moeSlotCap * 4, rw) : null;
      this.moeShProjBuf = meta.n_experts > 0 ? this._makeStorageBuffer(d_pad * 4, rw) : null;

      // Upload RoPE inv_freqs (+ optional local SWA inv_freqs for Gemma 3) and output_norm
      const invLen = wasm.wasm_gpu_stage_inv_freqs();
      this.invFreqsBuf = this._uploadStagedF32Vec(wasm, invLen);
      const invLocalLen = wasm.wasm_gpu_stage_inv_freqs_local ? wasm.wasm_gpu_stage_inv_freqs_local() : 0;
      this.invFreqsLocalBuf = invLocalLen > 0 ? this._uploadStagedF32Vec(wasm, invLocalLen) : null;
      const onLen = wasm.wasm_gpu_stage_output_norm();
      const outNormBuf = this._uploadStagedF32Vec(wasm, onLen);
      this.outNormBg = this._buildRmsNormBindGroup(this.xBuf, outNormBuf, this.xnBuf, d_model, rms_eps);

      // Shared configs for RoPE, GQA (global + optional local SWA), FFN activation, residual add
      const ropeCfgBuf = this._makeUniformU32([n_heads, n_kv_heads, head_dim, neox_rope ? 1 : 0]);
      const mkAttnCfg = (sw) => this._makeUniformBytes(32, (u32, f32) => {
        u32[0] = n_heads;
        u32[1] = n_kv_heads;
        u32[2] = head_dim;
        u32[3] = this.maxSeq;
        f32[4] = attn_scale;
        f32[5] = attn_softcap;
        u32[6] = sw;
        u32[7] = 0;
      });
      const attnCfgGlobalBuf = mkAttnCfg(0);
      const attnCfgLocalBuf = sliding_window > 0 ? mkAttnCfg(sliding_window) : attnCfgGlobalBuf;
      const actCfgBuf = this._makeUniformU32([d_ff, act_mode, 0, 0]);
      const residual_scale = meta.residual_scale || 1.0;
      const addCfgBuf = this._makeUniformMixed({ u0: d_model, f1: residual_scale });

      this.ffnActBg = d.createBindGroup({
        layout: this.pipelines.ffnAct.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.gateBuf } },
          { binding: 1, resource: { buffer: this.upBuf } },
          { binding: 2, resource: { buffer: actCfgBuf } },
        ],
      });
      this.vecAddBg = d.createBindGroup({
        layout: this.pipelines.vecAdd.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.xBuf } },
          { binding: 1, resource: { buffer: this.projBuf } },
          { binding: 2, resource: { buffer: addCfgBuf } },
        ],
      });
      const unitAddCfgBuf = this._makeUniformMixed({ u0: d_model, f1: 1.0 });
      this.vecAddEmbBg = d.createBindGroup({
        layout: this.pipelines.vecAdd.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.embAccBuf } },
          { binding: 1, resource: { buffer: this.xnBuf } },
          { binding: 2, resource: { buffer: unitAddCfgBuf } },
        ],
      });
      this.vecAddXnBg = d.createBindGroup({
        layout: this.pipelines.vecAdd.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.xBuf } },
          { binding: 1, resource: { buffer: this.xnBuf } },
          { binding: 2, resource: { buffer: addCfgBuf } },
        ],
      });

      // Chunked token_embd upload (strictly <= 48 MiB and <= 32768 rows per chunk -> safe on EVERY GPU!)
      // Keep embeddings/lm_head at Q8_32 for <= 220M-element vocab tables (preserves exact 262k Gemma-3 softmax!),
      // and switch embeddings to Q4_32 automatically on 1B-2B models (> 220M elements) to slash VRAM by 1.80x!
      this.useQ4Embed = this.useQ4 && (vocab_size * d_model > 220000000);
      const maxChunkBytes = 48 * 1024 * 1024;
      const bytesPerWeight = this.useQ4Embed ? 0.625 : 1.125;
      const chunkRows = Math.max(1024, Math.min(32768, Math.floor(maxChunkBytes / Math.max(d_pad * bytesPerWeight, 1))));
      const embedPipe = this.useQ4Embed ? this.pipelines.embedQ4 : this.pipelines.embedQ8;
      this.embedChunks = [];
      for (let r0 = 0; r0 < vocab_size; r0 += chunkRows) {
        const r1 = Math.min(vocab_size, r0 + chunkRows);
        let mat;
        if (this.useQ4Embed) {
          wasm.wasm_gpu_stage_embed_chunk_q4(r0, r1);
          mat = this._uploadStagedQ4Matrix(wasm, readJsonFn, { rowStart: r0 });
        } else {
          wasm.wasm_gpu_stage_embed_chunk(r0, r1);
          mat = this._uploadStagedQ8Matrix(wasm, readJsonFn, { rowStart: r0 });
        }
        const embCfg = this._makeUniformBytes(16, (u32, f32) => {
          u32[0] = d_model;
          u32[1] = mat.bpr;
          f32[2] = embed_scale;
          u32[3] = 0;
        });
        const embedBg = d.createBindGroup({
          layout: embedPipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: mat.qsBuf } },
            { binding: 1, resource: { buffer: mat.scBuf } },
            { binding: 2, resource: { buffer: this.xBuf } },
            { binding: 3, resource: { buffer: embCfg } },
            { binding: 4, resource: { buffer: this.stepUniformBuf } },
          ],
        });
        this.embedChunks.push({ mat, rowStart: r0, rows: mat.rows, embedBg });
      }

      // lm_head: reuse embedChunks when tied (0 extra VRAM!), else upload untied chunks
      this.lmHeadOps = [];
      if (!meta.has_untied_lm_head) {
        for (const ch of this.embedChunks) {
          this.lmHeadOps.push(this._buildMatvecBindGroup(ch.mat, this.xnBuf, null, this.logitsBuf, ch.rowStart, !this.useQ4Embed));
        }
      } else {
        for (let r0 = 0; r0 < vocab_size; r0 += chunkRows) {
          const r1 = Math.min(vocab_size, r0 + chunkRows);
          let mat;
          if (this.useQ4Embed) {
            wasm.wasm_gpu_stage_lm_head_chunk_q4(r0, r1);
            mat = this._uploadStagedQ4Matrix(wasm, readJsonFn, { rowStart: r0 });
          } else {
            wasm.wasm_gpu_stage_lm_head_chunk(r0, r1);
            mat = this._uploadStagedQ8Matrix(wasm, readJsonFn, { rowStart: r0 });
          }
          this.lmHeadOps.push(this._buildMatvecBindGroup(mat, this.xnBuf, null, this.logitsBuf, r0, !this.useQ4Embed));
        }
      }

      // Upload all transformer layers + allocate per-layer GPU KV caches + pre-build every BindGroup!
      this.layers = [];
      const kvLayerBytes = this.maxSeq * kv_dim * 4;
      const zeroInvFreqsBuf = this._uploadTypedArray(new Float32Array(Math.max(4, head_dim / 2)));
      for (let li = 0; li < n_layers; li++) {
        if (onProgress) onProgress(li, n_layers);

        const attnNormBuf = this._uploadStagedF32Vec(wasm, wasm.wasm_gpu_stage_layer_vec(li, 0));
        const attnSubBuf = this._uploadStagedF32Vec(wasm, wasm.wasm_gpu_stage_layer_vec(li, 1));
        const qBiasBuf = this._uploadStagedF32Vec(wasm, wasm.wasm_gpu_stage_layer_vec(li, 2));
        const kBiasBuf = this._uploadStagedF32Vec(wasm, wasm.wasm_gpu_stage_layer_vec(li, 3));
        const vBiasBuf = this._uploadStagedF32Vec(wasm, wasm.wasm_gpu_stage_layer_vec(li, 4));
        const ffnNormBuf = this._uploadStagedF32Vec(wasm, wasm.wasm_gpu_stage_layer_vec(li, 5));
        const ffnSubBuf = this._uploadStagedF32Vec(wasm, wasm.wasm_gpu_stage_layer_vec(li, 6));
        const qNormLen = wasm.wasm_gpu_stage_layer_vec(li, 7);
        const qNormBuf = this._uploadStagedF32Vec(wasm, qNormLen);
        const kNormLen = wasm.wasm_gpu_stage_layer_vec(li, 8);
        const kNormBuf = this._uploadStagedF32Vec(wasm, kNormLen);
        const postAttnNormBuf = this._uploadStagedF32Vec(wasm, wasm.wasm_gpu_stage_layer_vec(li, 9));
        const postFfnNormBuf = this._uploadStagedF32Vec(wasm, wasm.wasm_gpu_stage_layer_vec(li, 10));
        const isLocalSwa = wasm.wasm_gpu_layer_is_local_swa ? (wasm.wasm_gpu_layer_is_local_swa(li) !== 0) : false;
        const skipRope = wasm.wasm_gpu_layer_skip_rope ? (wasm.wasm_gpu_layer_skip_rope(li) !== 0) : false;

        const stageMat = (matId) => {
          if (this.useQ4) {
            wasm.wasm_gpu_stage_layer_matrix_q4(li, matId);
            return this._uploadStagedQ4Matrix(wasm, readJsonFn);
          }
          wasm.wasm_gpu_stage_layer_matrix(li, matId);
          return this._uploadStagedQ8Matrix(wasm, readJsonFn);
        };
        const wq = stageMat(0);
        const wk = stageMat(1);
        const wv = stageMat(2);
        const wo = stageMat(3);

        let moeInfo = { is_moe: false };
        if (wasm.wasm_gpu_layer_moe_info) {
          wasm.wasm_gpu_layer_moe_info(li);
          moeInfo = readJsonFn();
        }

        const kCache = this._makeStorageBuffer(kvLayerBytes, rw);
        const vCache = this._makeStorageBuffer(kvLayerBytes, rw);

        const attnNormBg = attnNormBuf ? this._buildRmsNormBindGroup(this.xBuf, attnNormBuf, this.xnBuf, d_model, rms_eps) : null;
        const attnInBuf = attnNormBuf ? this.xnBuf : this.xBuf;
        const qOp = this._buildMatvecBindGroup(wq, attnInBuf, qBiasBuf, this.qBuf, 0);
        const kOp = this._buildMatvecBindGroup(wk, attnInBuf, kBiasBuf, this.kBuf, 0);
        const vOp = this._buildMatvecBindGroup(wv, attnInBuf, vBiasBuf, this.vBuf, 0);
        const qNormFull = qNormBuf && qNormLen === q_dim && n_heads > 1;
        const kNormFull = kNormBuf && kNormLen === kv_dim && n_kv_heads > 1;
        const qNormGroups = qNormFull ? 1 : n_heads;
        const kNormGroups = kNormFull ? 1 : n_kv_heads;
        const qNormBg = qNormBuf ? this._buildHeadRmsNormBindGroup(this.qBuf, qNormBuf, qNormFull ? q_dim : head_dim, rms_eps) : null;
        const kNormBg = kNormBuf ? this._buildHeadRmsNormBindGroup(this.kBuf, kNormBuf, kNormFull ? kv_dim : head_dim, rms_eps) : null;

        const layerInvFreqs = skipRope ? zeroInvFreqsBuf : ((isLocalSwa && this.invFreqsLocalBuf) ? this.invFreqsLocalBuf : this.invFreqsBuf);
        const ropeKvBg = d.createBindGroup({
          layout: this.pipelines.ropeKv.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.qBuf } },
            { binding: 1, resource: { buffer: this.kBuf } },
            { binding: 2, resource: { buffer: this.vBuf } },
            { binding: 3, resource: { buffer: kCache } },
            { binding: 4, resource: { buffer: vCache } },
            { binding: 5, resource: { buffer: layerInvFreqs } },
            { binding: 6, resource: { buffer: ropeCfgBuf } },
            { binding: 7, resource: { buffer: this.stepUniformBuf } },
          ],
        });
        const gqaBg = d.createBindGroup({
          layout: this.pipelines.gqa.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.qBuf } },
            { binding: 1, resource: { buffer: kCache } },
            { binding: 2, resource: { buffer: vCache } },
            { binding: 3, resource: { buffer: this.scoresBuf } },
            { binding: 4, resource: { buffer: this.attnBuf } },
            { binding: 5, resource: { buffer: isLocalSwa ? attnCfgLocalBuf : attnCfgGlobalBuf } },
            { binding: 6, resource: { buffer: this.stepUniformBuf } },
          ],
        });

        let attnSubBg = null;
        let oOp;
        if (attnSubBuf) {
          attnSubBg = this._buildRmsNormBindGroup(this.attnBuf, attnSubBuf, this.attnNBuf, q_dim, rms_eps);
          oOp = this._buildMatvecBindGroup(wo, this.attnNBuf, null, this.projBuf, 0);
        } else {
          oOp = this._buildMatvecBindGroup(wo, this.attnBuf, null, this.projBuf, 0);
        }
        const postAttnNormBg = postAttnNormBuf
          ? this._buildRmsNormBindGroup(this.projBuf, postAttnNormBuf, this.xnBuf, d_model, rms_eps)
          : null;

        const ffnNormBg = ffnNormBuf ? this._buildRmsNormBindGroup(this.xBuf, ffnNormBuf, this.xnBuf, d_model, rms_eps) : null;
        const ffnInBuf = ffnNormBuf ? this.xnBuf : this.xBuf;
        const postFfnNormBg = postFfnNormBuf
          ? this._buildRmsNormBindGroup(this.projBuf, postFfnNormBuf, this.xnBuf, d_model, rms_eps)
          : null;

        if (moeInfo.is_moe) {
          const routerLen = wasm.wasm_gpu_stage_moe_router(li);
          const routerBuf = this._uploadStagedF32Vec(wasm, routerLen);
          const stageMoeMat = (which) => {
            wasm.wasm_gpu_stage_moe_exps(li, which, this.useQ4 ? 1 : 0);
            return this.useQ4
              ? this._uploadStagedQ4Matrix(wasm, readJsonFn)
              : this._uploadStagedQ8Matrix(wasm, readJsonFn);
          };
          const gateExps = stageMoeMat(0);
          const upExps = stageMoeMat(1);
          const downExps = stageMoeMat(2);
          const routerCfgBuf = this._makeUniformBytes(32, (u32, f32) => {
            u32[0] = moeInfo.n_experts;
            u32[1] = moeInfo.top_k;
            u32[2] = d_model;
            u32[3] = moeInfo.norm_weights ? 1 : 0;
            f32[4] = moeInfo.weights_scale || 1.0;
            u32[5] = 0; u32[6] = 0; u32[7] = 0;
          });
          const moeRouterBg = d.createBindGroup({
            layout: this.pipelines.moeRouter.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: routerBuf } },
              { binding: 1, resource: { buffer: ffnInBuf } },
              { binding: 2, resource: { buffer: this.moeTopIdxBuf } },
              { binding: 3, resource: { buffer: this.moeTopWBuf } },
              { binding: 4, resource: { buffer: routerCfgBuf } },
            ],
          });
          const expPipe = this.useQ4 ? this.pipelines.moeExpMatvecQ4 : this.pipelines.moeExpMatvecQ8;
          const downPipe = this.useQ4 ? this.pipelines.moeDownAccumQ4 : this.pipelines.moeDownAccumQ8;
          const gateUpCfgBuf = this._makeUniformU32([moeInfo.d_ff_exp, gateExps.cols, gateExps.bpr, moeInfo.top_k]);
          const moeGateBg = d.createBindGroup({
            layout: expPipe.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: gateExps.qsBuf } },
              { binding: 1, resource: { buffer: gateExps.scBuf } },
              { binding: 2, resource: { buffer: ffnInBuf } },
              { binding: 3, resource: { buffer: this.moeTopIdxBuf } },
              { binding: 4, resource: { buffer: this.moeGateBuf } },
              { binding: 5, resource: { buffer: gateUpCfgBuf } },
            ],
          });
          const moeUpBg = d.createBindGroup({
            layout: expPipe.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: upExps.qsBuf } },
              { binding: 1, resource: { buffer: upExps.scBuf } },
              { binding: 2, resource: { buffer: ffnInBuf } },
              { binding: 3, resource: { buffer: this.moeTopIdxBuf } },
              { binding: 4, resource: { buffer: this.moeUpBuf } },
              { binding: 5, resource: { buffer: gateUpCfgBuf } },
            ],
          });
          const moeActCfgBuf = this._makeUniformU32([moeInfo.top_k * moeInfo.d_ff_exp, act_mode, 0, 0]);
          const moeActBg = d.createBindGroup({
            layout: this.pipelines.ffnAct.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: this.moeGateBuf } },
              { binding: 1, resource: { buffer: this.moeUpBuf } },
              { binding: 2, resource: { buffer: moeActCfgBuf } },
            ],
          });
          const downCfgBuf = this._makeUniformU32([d_model, moeInfo.d_ff_exp, downExps.bpr, moeInfo.top_k]);
          const moeDownBg = d.createBindGroup({
            layout: downPipe.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: downExps.qsBuf } },
              { binding: 1, resource: { buffer: downExps.scBuf } },
              { binding: 2, resource: { buffer: this.moeGateBuf } },
              { binding: 3, resource: { buffer: this.moeTopIdxBuf } },
              { binding: 4, resource: { buffer: this.moeTopWBuf } },
              { binding: 5, resource: { buffer: this.projBuf } },
              { binding: 6, resource: { buffer: downCfgBuf } },
            ],
          });
          let sharedOps = null;
          if (moeInfo.has_shared) {
            const sGate = stageMoeMat(3);
            const sUp = stageMoeMat(4);
            const sDown = stageMoeMat(5);
            const sActCfg = this._makeUniformU32([moeInfo.shared_d_ff, act_mode, 0, 0]);
            const sAddCfg = this._makeUniformMixed({ u0: d_model, f1: 1.0 });
            sharedOps = {
              gateOp: this._buildMatvecBindGroup(sGate, ffnInBuf, null, this.gateBuf, 0),
              upOp: this._buildMatvecBindGroup(sUp, ffnInBuf, null, this.upBuf, 0),
              actBg: d.createBindGroup({
                layout: this.pipelines.ffnAct.getBindGroupLayout(0),
                entries: [
                  { binding: 0, resource: { buffer: this.gateBuf } },
                  { binding: 1, resource: { buffer: this.upBuf } },
                  { binding: 2, resource: { buffer: sActCfg } },
                ],
              }),
              wgAct: Math.ceil(moeInfo.shared_d_ff / 64),
              downOp: this._buildMatvecBindGroup(sDown, this.gateBuf, null, this.moeShProjBuf, 0),
              addToProjBg: d.createBindGroup({
                layout: this.pipelines.vecAdd.getBindGroupLayout(0),
                entries: [
                  { binding: 0, resource: { buffer: this.projBuf } },
                  { binding: 1, resource: { buffer: this.moeShProjBuf } },
                  { binding: 2, resource: { buffer: sAddCfg } },
                ],
              }),
            };
          }
          this.layers.push({
            attnNormBg, qOp, kOp, vOp, qNormBg, kNormBg, qNormGroups, kNormGroups, ropeKvBg, gqaBg, attnSubBg, oOp, postAttnNormBg,
            ffnNormBg, postFfnNormBg,
            moe: {
              routerBg: moeRouterBg,
              gateBg: moeGateBg,
              upBg: moeUpBg,
              actBg: moeActBg,
              downBg: moeDownBg,
              dFfExp: moeInfo.d_ff_exp,
              topK: moeInfo.top_k,
              wgAct: Math.ceil((moeInfo.top_k * moeInfo.d_ff_exp) / 64),
              sharedOps,
            },
          });
        } else {
          const wGate = stageMat(4);
          const wUp = stageMat(5);
          const wDown = stageMat(6);
          const gateOp = this._buildMatvecBindGroup(wGate, ffnInBuf, null, this.gateBuf, 0);
          const upOp = this._buildMatvecBindGroup(wUp, ffnInBuf, null, this.upBuf, 0);
          let ffnSubBg = null;
          let downOp;
          if (ffnSubBuf) {
            ffnSubBg = this._buildRmsNormBindGroup(this.gateBuf, ffnSubBuf, this.ffNBuf, d_ff, rms_eps);
            downOp = this._buildMatvecBindGroup(wDown, this.ffNBuf, null, this.projBuf, 0);
          } else {
            downOp = this._buildMatvecBindGroup(wDown, this.gateBuf, null, this.projBuf, 0);
          }
          this.layers.push({
            attnNormBg, qOp, kOp, vOp, qNormBg, kNormBg, qNormGroups, kNormGroups, ropeKvBg, gqaBg, attnSubBg, oOp, postAttnNormBg,
            ffnNormBg, gateOp, upOp, ffnSubBg, downOp, postFfnNormBg, moe: null,
          });
        }
      }

      const err = await d.popErrorScope();
      if (err) {
        this.destroy();
        throw new Error('WebGPU setup validation error: ' + err.message);
      }

      // Free duplicate CPU weight arrays inside WASM linear memory (keeps BPE tokenizer!)
      wasm.wasm_gpu_drop_cpu_weights();
      this.cachedTokens = [];
      return { vramBytes: this.vramBytes, maxSeq: this.maxSeq, quantLabel: this.quantLabel };
    }

    resetKv() {
      this.cachedTokens = [];
    }

    kvBytesActive() {
      if (!this.meta) return 0;
      const head_dim = this.meta.head_dim || (this.meta.d_model / this.meta.n_heads);
      const kv_dim = this.meta.n_kv_heads * head_dim;
      return this.cachedTokens.length * this.meta.n_layers * 2 * kv_dim * 4;
    }

    _recordToken(enc, embChunk, computeLogits, skipEmbedLookup) {
      const m = this.meta;
      const pass = enc.beginComputePass();
      const p = this.pipelines;
      const wgEmbed = Math.ceil(m.d_model / 64);
      const head_dim = m.head_dim || (m.d_model / m.n_heads);
      const wgRope = Math.ceil(((m.n_heads + m.n_kv_heads) * (head_dim / 2)) / 64);
      const wgFfn = Math.ceil(m.d_ff / 64);
      const wgAdd = Math.ceil(m.d_model / 64);

      const embedPipe = this.useQ4Embed ? p.embedQ4 : p.embedQ8;
      const matvecPipe = this.useQ4 ? p.matvecQ4 : p.matvecQ8;
      const lmHeadPipe = this.useQ4Embed ? p.matvecQ4 : p.matvecQ8;

      // 1. Embedding lookup (skipped when continuous VLM embeddings were pre-copied into xBuf)
      if (!skipEmbedLookup && embChunk) {
        pass.setPipeline(embedPipe);
        pass.setBindGroup(0, embChunk.embedBg);
        pass.dispatchWorkgroups(wgEmbed);
      }

      // 2. All Transformer layers
      for (let li = 0; li < this.layers.length; li++) {
        const L = this.layers[li];

        if (L.attnNormBg) {
          pass.setPipeline(p.rmsnorm);
          pass.setBindGroup(0, L.attnNormBg);
          pass.dispatchWorkgroups(1);
        }

        pass.setPipeline(matvecPipe);
        pass.setBindGroup(0, L.qOp.bg);
        pass.dispatchWorkgroups(L.qOp.rows);
        pass.setBindGroup(0, L.kOp.bg);
        pass.dispatchWorkgroups(L.kOp.rows);
        pass.setBindGroup(0, L.vOp.bg);
        pass.dispatchWorkgroups(L.vOp.rows);

        if (L.qNormBg || L.kNormBg) {
          pass.setPipeline(p.headRmsnorm);
          if (L.qNormBg) {
            pass.setBindGroup(0, L.qNormBg);
            pass.dispatchWorkgroups(L.qNormGroups);
          }
          if (L.kNormBg) {
            pass.setBindGroup(0, L.kNormBg);
            pass.dispatchWorkgroups(L.kNormGroups);
          }
        }

        pass.setPipeline(p.ropeKv);
        pass.setBindGroup(0, L.ropeKvBg);
        pass.dispatchWorkgroups(wgRope);

        pass.setPipeline(p.gqa);
        pass.setBindGroup(0, L.gqaBg);
        pass.dispatchWorkgroups(m.n_heads);

        if (L.attnSubBg) {
          pass.setPipeline(p.rmsnorm);
          pass.setBindGroup(0, L.attnSubBg);
          pass.dispatchWorkgroups(1);
        }

        pass.setPipeline(matvecPipe);
        pass.setBindGroup(0, L.oOp.bg);
        pass.dispatchWorkgroups(L.oOp.rows);

        if (L.postAttnNormBg) {
          pass.setPipeline(p.rmsnorm);
          pass.setBindGroup(0, L.postAttnNormBg);
          pass.dispatchWorkgroups(1);
          pass.setPipeline(p.vecAdd);
          pass.setBindGroup(0, this.vecAddXnBg);
          pass.dispatchWorkgroups(wgAdd);
        } else {
          pass.setPipeline(p.vecAdd);
          pass.setBindGroup(0, this.vecAddBg);
          pass.dispatchWorkgroups(wgAdd);
        }

        if (L.ffnNormBg) {
          pass.setPipeline(p.rmsnorm);
          pass.setBindGroup(0, L.ffnNormBg);
          pass.dispatchWorkgroups(1);
        }

        if (L.moe) {
          const moeExpPipe = this.useQ4 ? p.moeExpMatvecQ4 : p.moeExpMatvecQ8;
          const moeDownPipe = this.useQ4 ? p.moeDownAccumQ4 : p.moeDownAccumQ8;
          pass.setPipeline(p.moeRouter);
          pass.setBindGroup(0, L.moe.routerBg);
          pass.dispatchWorkgroups(1);

          pass.setPipeline(moeExpPipe);
          pass.setBindGroup(0, L.moe.gateBg);
          pass.dispatchWorkgroups(L.moe.dFfExp, L.moe.topK, 1);
          pass.setBindGroup(0, L.moe.upBg);
          pass.dispatchWorkgroups(L.moe.dFfExp, L.moe.topK, 1);

          pass.setPipeline(p.ffnAct);
          pass.setBindGroup(0, L.moe.actBg);
          pass.dispatchWorkgroups(L.moe.wgAct);

          pass.setPipeline(moeDownPipe);
          pass.setBindGroup(0, L.moe.downBg);
          pass.dispatchWorkgroups(m.d_model);

          if (L.moe.sharedOps) {
            const sh = L.moe.sharedOps;
            pass.setPipeline(matvecPipe);
            pass.setBindGroup(0, sh.gateOp.bg);
            pass.dispatchWorkgroups(sh.gateOp.rows);
            pass.setBindGroup(0, sh.upOp.bg);
            pass.dispatchWorkgroups(sh.upOp.rows);
            pass.setPipeline(p.ffnAct);
            pass.setBindGroup(0, sh.actBg);
            pass.dispatchWorkgroups(sh.wgAct);
            pass.setPipeline(matvecPipe);
            pass.setBindGroup(0, sh.downOp.bg);
            pass.dispatchWorkgroups(sh.downOp.rows);
            pass.setPipeline(p.vecAdd);
            pass.setBindGroup(0, sh.addToProjBg);
            pass.dispatchWorkgroups(wgAdd);
          }
        } else {
          pass.setPipeline(matvecPipe);
          pass.setBindGroup(0, L.gateOp.bg);
          pass.dispatchWorkgroups(L.gateOp.rows);
          pass.setBindGroup(0, L.upOp.bg);
          pass.dispatchWorkgroups(L.upOp.rows);

          pass.setPipeline(p.ffnAct);
          pass.setBindGroup(0, this.ffnActBg);
          pass.dispatchWorkgroups(wgFfn);

          if (L.ffnSubBg) {
            pass.setPipeline(p.rmsnorm);
            pass.setBindGroup(0, L.ffnSubBg);
            pass.dispatchWorkgroups(1);
          }

          pass.setPipeline(matvecPipe);
          pass.setBindGroup(0, L.downOp.bg);
          pass.dispatchWorkgroups(L.downOp.rows);
        }

        if (L.postFfnNormBg) {
          pass.setPipeline(p.rmsnorm);
          pass.setBindGroup(0, L.postFfnNormBg);
          pass.dispatchWorkgroups(1);
          pass.setPipeline(p.vecAdd);
          pass.setBindGroup(0, this.vecAddXnBg);
          pass.dispatchWorkgroups(wgAdd);
        } else {
          pass.setPipeline(p.vecAdd);
          pass.setBindGroup(0, this.vecAddBg);
          pass.dispatchWorkgroups(wgAdd);
        }
      }

      // 3. Final RMSNorm (+ optional GPU embedding accumulation or chunked lm_head)
      if (computeLogits === 'embed_accum') {
        pass.setPipeline(p.rmsnorm);
        pass.setBindGroup(0, this.outNormBg);
        pass.dispatchWorkgroups(1);
        pass.setPipeline(p.vecAdd);
        pass.setBindGroup(0, this.vecAddEmbBg);
        pass.dispatchWorkgroups(wgAdd);
      } else if (computeLogits === 'embed') {
        pass.setPipeline(p.rmsnorm);
        pass.setBindGroup(0, this.outNormBg);
        pass.dispatchWorkgroups(1);
      } else if (computeLogits) {
        pass.setPipeline(p.rmsnorm);
        pass.setBindGroup(0, this.outNormBg);
        pass.dispatchWorkgroups(1);

        pass.setPipeline(lmHeadPipe);
        for (let ci = 0; ci < this.lmHeadOps.length; ci++) {
          const op = this.lmHeadOps[ci];
          pass.setBindGroup(0, op.bg);
          pass.dispatchWorkgroups(op.rows);
        }
      }

      pass.end();
    }

    _lookupEmbChunk(tokenId) {
      const m = this.meta;
      const tid = Math.min(Math.max(0, tokenId | 0), m.vocab_size - 1);
      let embChunk = this.embedChunks[0];
      for (let i = 0; i < this.embedChunks.length; i++) {
        const ch = this.embedChunks[i];
        if (tid >= ch.rowStart && tid < ch.rowStart + ch.rows) {
          embChunk = ch;
          break;
        }
      }
      return { embChunk, rowLocal: tid - embChunk.rowStart };
    }

    _submitToken(tokenId, pos, computeLogits) {
      const m = this.meta;
      const { embChunk, rowLocal } = this._lookupEmbChunk(tokenId);
      const clampedPos = Math.min(pos, this.maxSeq - 1);
      const stepArr = new Uint32Array([rowLocal, clampedPos, clampedPos + 1, 0]);
      this.device.queue.writeBuffer(this.stepUniformBuf, 0, stepArr);

      const enc = this.device.createCommandEncoder();
      this._recordToken(enc, embChunk, computeLogits, false);
      if (computeLogits === 'embed') {
        enc.copyBufferToBuffer(this.xnBuf, 0, this.embReadBuf, 0, m.d_model * 4);
      } else if (computeLogits) {
        enc.copyBufferToBuffer(this.logitsBuf, 0, this.logitsReadBuf, 0, m.vocab_size * 4);
      }
      this.device.queue.submit([enc.finish()]);
    }

    async embedTokens(tokenIds) {
      const d = this.meta.d_model;
      const ids = tokenIds.slice(0, Math.min(tokenIds.length, this.maxSeq - 1));
      if (!ids.length) return new Float32Array(d);
      this.cachedTokens = [];

      // Zero accumulator + upload ALL token step descriptors in 1 queue.writeBuffer
      this.device.queue.writeBuffer(this.embAccBuf, 0, new Float32Array(d));
      const steps = new Uint32Array(ids.length * 4);
      const chunks = new Array(ids.length);
      for (let pos = 0; pos < ids.length; pos++) {
        const { embChunk, rowLocal } = this._lookupEmbChunk(ids[pos]);
        chunks[pos] = embChunk;
        steps[pos * 4] = rowLocal;
        steps[pos * 4 + 1] = pos;
        steps[pos * 4 + 2] = pos + 1;
        steps[pos * 4 + 3] = 0;
      }
      this.device.queue.writeBuffer(this.batchStepBuf, 0, steps);

      // Single command encoder + single queue.submit + single mapAsync readback!
      const enc = this.device.createCommandEncoder();
      for (let pos = 0; pos < ids.length; pos++) {
        enc.copyBufferToBuffer(this.batchStepBuf, pos * 16, this.stepUniformBuf, 0, 16);
        this._recordToken(enc, chunks[pos], 'embed_accum', false);
      }
      enc.copyBufferToBuffer(this.embAccBuf, 0, this.embReadBuf, 0, d * 4);
      this.device.queue.submit([enc.finish()]);

      await this.embReadBuf.mapAsync(GPUMapMode.READ);
      const acc = new Float32Array(this.embReadBuf.getMappedRange(0, d * 4).slice(0));
      this.embReadBuf.unmap();
      this.cachedTokens = [];

      let normSq = 0;
      for (let i = 0; i < d; i++) {
        acc[i] /= ids.length;
        normSq += acc[i] * acc[i];
      }
      const inv = normSq > 1e-12 ? 1 / Math.sqrt(normSq) : 0;
      for (let i = 0; i < d; i++) acc[i] *= inv;
      return acc;
    }

    async prefillEmbeddings(flatF32, nTokens) {
      if (!nTokens) return;
      const d = this.meta.d_model;
      const basePos = this.cachedTokens.length;
      const count = Math.min(nTokens, this.maxSeq - 1 - basePos);
      if (count <= 0) return;

      const extBuf = this.device.createBuffer({
        size: count * d * 4,
        usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
      });
      this.device.queue.writeBuffer(extBuf, 0, flatF32.subarray(0, count * d));
      const steps = new Uint32Array(count * 4);
      for (let i = 0; i < count; i++) {
        const pos = basePos + i;
        steps[i * 4] = 0;
        steps[i * 4 + 1] = pos;
        steps[i * 4 + 2] = pos + 1;
        steps[i * 4 + 3] = 0;
        this.cachedTokens.push(-1);
      }
      this.device.queue.writeBuffer(this.batchStepBuf, 0, steps);
      const enc = this.device.createCommandEncoder();
      for (let i = 0; i < count; i++) {
        enc.copyBufferToBuffer(this.batchStepBuf, i * 16, this.stepUniformBuf, 0, 16);
        enc.copyBufferToBuffer(extBuf, i * d * 4, this.xBuf, 0, d * 4);
        this._recordToken(enc, null, false, true);
      }
      this.device.queue.submit([enc.finish()]);
      await this.device.queue.onSubmittedWorkDone();
      extBuf.destroy();
    }

    async _readLogitsScaled() {
      await this.logitsReadBuf.mapAsync(GPUMapMode.READ);
      const mapped = new Float32Array(this.logitsReadBuf.getMappedRange());
      const copy = new Float32Array(mapped);
      this.logitsReadBuf.unmap();
      const logitScale = this.meta && this.meta.logit_scale ? this.meta.logit_scale : 1.0;
      if (logitScale > 0 && logitScale !== 1.0) {
        const inv = 1.0 / logitScale;
        for (let i = 0; i < copy.length; i++) {
          copy[i] *= inv;
        }
      }
      const cap = this.meta && this.meta.final_logit_softcap ? this.meta.final_logit_softcap : 0;
      if (cap > 0) {
        for (let i = 0; i < copy.length; i++) {
          copy[i] = cap * Math.tanh(copy[i] / cap);
        }
      }
      return copy;
    }

    async forwardTokenLogits(tokenId, pos) {
      this._submitToken(tokenId, pos, true);
      if (pos === this.cachedTokens.length) {
        this.cachedTokens.push(tokenId);
      } else if (pos < this.cachedTokens.length) {
        this.cachedTokens[pos] = tokenId;
      }
      return this._readLogitsScaled();
    }

    async prefillIncremental(promptIds) {
      if (!promptIds || promptIds.length === 0) {
        return { reused: 0, newPrefill: 0, logits: new Float32Array(this.meta.vocab_size) };
      }
      const maxReuse = Math.max(0, promptIds.length - 1);
      let reuse = 0;
      const lim = Math.min(this.cachedTokens.length, maxReuse);
      while (reuse < lim && this.cachedTokens[reuse] === promptIds[reuse]) {
        reuse++;
      }
      this.cachedTokens.length = reuse;

      const newCount = promptIds.length - reuse;
      const steps = new Uint32Array(newCount * 4);
      const chunks = new Array(newCount);
      for (let i = 0; i < newCount; i++) {
        const pos = reuse + i;
        const tok = promptIds[pos];
        const { embChunk, rowLocal } = this._lookupEmbChunk(tok);
        chunks[i] = embChunk;
        const clampedPos = Math.min(pos, this.maxSeq - 1);
        steps[i * 4] = rowLocal;
        steps[i * 4 + 1] = clampedPos;
        steps[i * 4 + 2] = clampedPos + 1;
        steps[i * 4 + 3] = 0;
        this.cachedTokens.push(tok);
      }
      this.device.queue.writeBuffer(this.batchStepBuf, 0, steps);
      const enc = this.device.createCommandEncoder();
      for (let i = 0; i < newCount; i++) {
        const isLast = i + 1 === newCount;
        enc.copyBufferToBuffer(this.batchStepBuf, i * 16, this.stepUniformBuf, 0, 16);
        this._recordToken(enc, chunks[i], isLast, false);
      }
      enc.copyBufferToBuffer(this.logitsBuf, 0, this.logitsReadBuf, 0, this.meta.vocab_size * 4);
      this.device.queue.submit([enc.finish()]);
      const logits = await this._readLogitsScaled();
      return { reused: reuse, newPrefill: newCount, logits };
    }

    async prefillMultimodal(prefixIds, imgFlatF32, nImgTokens, suffixIds) {
      this.resetKv();
      const d = this.meta.d_model;
      const totalNew = prefixIds.length + nImgTokens + suffixIds.length;
      if (totalNew === 0) {
        return { reused: 0, newPrefill: 0, logits: new Float32Array(this.meta.vocab_size) };
      }
      const steps = new Uint32Array(totalNew * 4);
      const prefChunks = new Array(prefixIds.length);
      const sufChunks = new Array(suffixIds.length);
      let cursor = 0;
      for (let i = 0; i < prefixIds.length; i++, cursor++) {
        const { embChunk, rowLocal } = this._lookupEmbChunk(prefixIds[i]);
        prefChunks[i] = embChunk;
        steps[cursor * 4] = rowLocal;
        steps[cursor * 4 + 1] = cursor;
        steps[cursor * 4 + 2] = cursor + 1;
        steps[cursor * 4 + 3] = 0;
        this.cachedTokens.push(prefixIds[i]);
      }
      for (let i = 0; i < nImgTokens; i++, cursor++) {
        steps[cursor * 4] = 0;
        steps[cursor * 4 + 1] = cursor;
        steps[cursor * 4 + 2] = cursor + 1;
        steps[cursor * 4 + 3] = 0;
        this.cachedTokens.push(-1);
      }
      for (let i = 0; i < suffixIds.length; i++, cursor++) {
        const { embChunk, rowLocal } = this._lookupEmbChunk(suffixIds[i]);
        sufChunks[i] = embChunk;
        steps[cursor * 4] = rowLocal;
        steps[cursor * 4 + 1] = cursor;
        steps[cursor * 4 + 2] = cursor + 1;
        steps[cursor * 4 + 3] = 0;
        this.cachedTokens.push(suffixIds[i]);
      }
      const extBuf = nImgTokens > 0
        ? this.device.createBuffer({ size: nImgTokens * d * 4, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST })
        : null;
      if (extBuf) this.device.queue.writeBuffer(extBuf, 0, imgFlatF32.subarray(0, nImgTokens * d));
      this.device.queue.writeBuffer(this.batchStepBuf, 0, steps);

      const enc = this.device.createCommandEncoder();
      let idx = 0;
      for (let i = 0; i < prefixIds.length; i++, idx++) {
        enc.copyBufferToBuffer(this.batchStepBuf, idx * 16, this.stepUniformBuf, 0, 16);
        this._recordToken(enc, prefChunks[i], idx + 1 === totalNew, false);
      }
      for (let i = 0; i < nImgTokens; i++, idx++) {
        enc.copyBufferToBuffer(this.batchStepBuf, idx * 16, this.stepUniformBuf, 0, 16);
        enc.copyBufferToBuffer(extBuf, i * d * 4, this.xBuf, 0, d * 4);
        this._recordToken(enc, null, idx + 1 === totalNew, true);
      }
      for (let i = 0; i < suffixIds.length; i++, idx++) {
        enc.copyBufferToBuffer(this.batchStepBuf, idx * 16, this.stepUniformBuf, 0, 16);
        this._recordToken(enc, sufChunks[i], idx + 1 === totalNew, false);
      }
      enc.copyBufferToBuffer(this.logitsBuf, 0, this.logitsReadBuf, 0, this.meta.vocab_size * 4);
      this.device.queue.submit([enc.finish()]);
      const logits = await this._readLogitsScaled();
      if (extBuf) extBuf.destroy();
      return { reused: 0, newPrefill: totalNew, logits };
    }

    destroy() {
      for (const b of this.buffers) {
        try { b.destroy(); } catch (_) {}
      }
      this.buffers = [];
      this.layers = [];
      this.embedChunks = [];
      this.lmHeadOps = [];
      this.vramBytes = 0;
      this.cachedTokens = [];
    }
  }

  // ==========================================================================
  // WebGPU WGSL SigLIP / CLIP Vision Encoder (Sub-Second Browser Vision!)
  // ==========================================================================

  const WGSL_VIS_LN = /* wgsl */ `
    struct VisLnCfg { n_seq: u32, d: u32, eps: f32, pad: u32 };
    @group(0) @binding(0) var<storage, read> x_in: array<f32>;
    @group(0) @binding(1) var<storage, read> w: array<f32>;
    @group(0) @binding(2) var<storage, read> b: array<f32>;
    @group(0) @binding(3) var<storage, read_write> x_out: array<f32>;
    @group(0) @binding(4) var<uniform> cfg: VisLnCfg;
    var<workgroup> sm: array<f32, 64>;
    var<workgroup> sv: array<f32, 64>;

    @compute @workgroup_size(64)
    fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
      let tok = wid.x;
      let tid = lid.x;
      let d = cfg.d;
      let base = tok * d;
      var s: f32 = 0.0;
      for (var i: u32 = tid; i < d; i += 64u) {
        s += x_in[base + i];
      }
      sm[tid] = s;
      workgroupBarrier();
      for (var st: u32 = 32u; st > 0u; st >>= 1u) {
        if (tid < st) { sm[tid] += sm[tid + st]; }
        workgroupBarrier();
      }
      let mean = sm[0] / f32(d);
      var v: f32 = 0.0;
      for (var i: u32 = tid; i < d; i += 64u) {
        let diff = x_in[base + i] - mean;
        v += diff * diff;
      }
      sv[tid] = v;
      workgroupBarrier();
      for (var st: u32 = 32u; st > 0u; st >>= 1u) {
        if (tid < st) { sv[tid] += sv[tid + st]; }
        workgroupBarrier();
      }
      let inv_std = inverseSqrt(sv[0] / f32(d) + cfg.eps);
      for (var i: u32 = tid; i < d; i += 64u) {
        x_out[base + i] = (x_in[base + i] - mean) * inv_std * w[i] + b[i];
      }
    }
  `;

  const WGSL_VIS_GEMM_Q8 = /* wgsl */ `
    struct VisGemmCfg {
      rows: u32, cols: u32, bpr: u32, n_seq: u32,
      flags: u32, p0: u32, p1: u32, p2: u32,
    };
    @group(0) @binding(0) var<storage, read> qs: array<u32>;
    @group(0) @binding(1) var<storage, read> sc: array<f32>;
    @group(0) @binding(2) var<storage, read> x_in: array<f32>;
    @group(0) @binding(3) var<storage, read> bias: array<f32>;
    @group(0) @binding(4) var<storage, read_write> y_out: array<f32>;
    @group(0) @binding(5) var<uniform> cfg: VisGemmCfg;

    @compute @workgroup_size(16, 4)
    fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
      let row = gid.x;
      let tok = gid.y;
      if (row >= cfg.rows || tok >= cfg.n_seq) { return; }
      let bpr = cfg.bpr;
      let x_base = tok * cfg.cols;
      let s_base = row * bpr;
      var acc: f32 = 0.0;
      for (var blk: u32 = 0u; blk < bpr; blk += 1u) {
        let scale = sc[s_base + blk];
        let w_base = (s_base + blk) * 8u;
        let c0 = x_base + blk * 32u;
        var bsum: f32 = 0.0;
        for (var j: u32 = 0u; j < 8u; j += 1u) {
          let word = i32(qs[w_base + j]);
          let q0 = f32(extractBits(word, 0u, 8u));
          let q1 = f32(extractBits(word, 8u, 8u));
          let q2 = f32(extractBits(word, 16u, 8u));
          let q3 = f32(extractBits(word, 24u, 8u));
          let xi = c0 + j * 4u;
          bsum += q0 * x_in[xi] + q1 * x_in[xi + 1u] + q2 * x_in[xi + 2u] + q3 * x_in[xi + 3u];
        }
        acc += bsum * scale;
      }
      var v = acc + bias[row];
      if ((cfg.flags & 2u) != 0u) {
        let inner = 0.79788456 * (v + 0.044715 * v * v * v);
        v = 0.5 * v * (1.0 + tanh(clamp(inner, -15.0, 15.0)));
      } else if ((cfg.flags & 4u) != 0u) {
        v = v / (1.0 + exp(clamp(-1.702 * v, -40.0, 40.0)));
      }
      let out_idx = tok * cfg.rows + row;
      if ((cfg.flags & 1u) != 0u) {
        y_out[out_idx] = y_out[out_idx] + v;
      } else {
        y_out[out_idx] = v;
      }
    }
  `;

  const WGSL_VIS_BI_ATTN = /* wgsl */ `
    struct VisAttnCfg {
      n_seq: u32, d: u32, n_heads: u32, head_dim: u32,
      scale: f32, p0: u32, p1: u32, p2: u32,
    };
    @group(0) @binding(0) var<storage, read> q_buf: array<f32>;
    @group(0) @binding(1) var<storage, read> k_buf: array<f32>;
    @group(0) @binding(2) var<storage, read> v_buf: array<f32>;
    @group(0) @binding(3) var<storage, read_write> out_buf: array<f32>;
    @group(0) @binding(4) var<uniform> cfg: VisAttnCfg;
    var<workgroup> s_dot: array<f32, 64>;

    @compute @workgroup_size(64)
    fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
      let ti = wid.x;
      let h = wid.y;
      let tid = lid.x;
      let hd = cfg.head_dim;
      let d = cfg.d;
      let h_off = h * hd;
      let c0 = tid;
      let c1 = tid + 64u;
      let q_base = ti * d + h_off;
      let q0 = select(0.0, q_buf[q_base + c0], c0 < hd);
      let q1 = select(0.0, q_buf[q_base + c1], c1 < hd);
      var m: f32 = -1e30;
      var l: f32 = 0.0;
      var a0: f32 = 0.0;
      var a1: f32 = 0.0;
      for (var tj: u32 = 0u; tj < cfg.n_seq; tj += 1u) {
        let kv_base = tj * d + h_off;
        let k0 = select(0.0, k_buf[kv_base + c0], c0 < hd);
        let k1 = select(0.0, k_buf[kv_base + c1], c1 < hd);
        s_dot[tid] = q0 * k0 + q1 * k1;
        workgroupBarrier();
        for (var st: u32 = 32u; st > 0u; st >>= 1u) {
          if (tid < st) { s_dot[tid] += s_dot[tid + st]; }
          workgroupBarrier();
        }
        let score = s_dot[0] * cfg.scale;
        workgroupBarrier();
        let m_new = max(m, score);
        let alpha = exp(m - m_new);
        let p = exp(score - m_new);
        l = l * alpha + p;
        m = m_new;
        let v0 = select(0.0, v_buf[kv_base + c0], c0 < hd);
        let v1 = select(0.0, v_buf[kv_base + c1], c1 < hd);
        a0 = a0 * alpha + p * v0;
        a1 = a1 * alpha + p * v1;
      }
      let inv_l = 1.0 / max(l, 1e-12);
      if (c0 < hd) { out_buf[q_base + c0] = a0 * inv_l; }
      if (c1 < hd) { out_buf[q_base + c1] = a1 * inv_l; }
    }
  `;

  class WebGpuVisionEncoder {
    constructor(device) {
      this.device = device;
      this.buffers = [];
      this.layers = [];
      this.pipelines = null;
      this.meta = null;
      this.vramBytes = 0;
    }

    _track(buf) {
      this.buffers.push(buf);
      this.vramBytes += buf.size;
      return buf;
    }

    _upload(typedArr, usage) {
      const byteLen = Math.max(16, (typedArr.byteLength + 3) & ~3);
      const buf = this._track(this.device.createBuffer({
        size: byteLen,
        usage: usage || (GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST),
      }));
      this.device.queue.writeBuffer(buf, 0, typedArr.buffer, typedArr.byteOffset, typedArr.byteLength);
      return buf;
    }

    _makeBuf(byteLen, usage) {
      const aligned = Math.max(16, (byteLen + 3) & ~3);
      return this._track(this.device.createBuffer({
        size: aligned,
        usage: usage || (GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST),
      }));
    }

    async loadFromWasm(wasm, readJsonFn) {
      this.destroy();
      wasm.wasm_vision_status();
      const meta = readJsonFn();
      if (!meta.loaded) throw new Error('no vision model loaded in WASM');
      const headDim = Math.floor(meta.d_model / meta.n_heads);
      if (headDim > 128) throw new Error('vision head_dim > 128 unsupported on WebGPU');
      this.meta = meta;

      const d = this.device;
      d.pushErrorScope('validation');
      const mk = (code) => d.createComputePipeline({
        layout: 'auto',
        compute: { module: d.createShaderModule({ code }), entryPoint: 'main' },
      });
      this.pipelines = {
        ln: mk(WGSL_VIS_LN),
        gemm: mk(WGSL_VIS_GEMM_Q8),
        attn: mk(WGSL_VIS_BI_ATTN),
      };
      const err = await d.popErrorScope();
      if (err) throw new Error('Vision WGSL validation error: ' + err.message);

      const uploadMat = (li, slot) => {
        wasm.wasm_vision_stage_layer_q8(li, slot);
        const info = readJsonFn();
        if (info.error) throw new Error(info.error);
        const qs = new Uint32Array(wasm.memory.buffer, wasm.wasm_gpu_u32_ptr() >>> 0, wasm.wasm_gpu_u32_len() >>> 0);
        const sc = new Float32Array(wasm.memory.buffer, wasm.wasm_gpu_f32_ptr() >>> 0, wasm.wasm_gpu_f32_len() >>> 0);
        return { rows: info.rows, cols: info.cols, bpr: info.cols / 32, qsBuf: this._upload(qs), scBuf: this._upload(sc) };
      };
      const uploadVec = (li, kind) => {
        const len = wasm.wasm_vision_stage_layer_vec(li, kind);
        const v = new Float32Array(wasm.memory.buffer, wasm.wasm_gpu_f32_ptr() >>> 0, len);
        return this._upload(v);
      };

      this.patchMat = null;
      this.patchB = null;
      this.posEmb = null;
      if (meta.gpu_patch_conv) {
        this.patchMat = uploadMat(0, 6);
        this.patchB = uploadVec(0, 10);
        const posLen = wasm.wasm_vision_stage_layer_vec(0, 11);
        const posView = new Float32Array(wasm.memory.buffer, wasm.wasm_gpu_f32_ptr() >>> 0, posLen);
        this.posEmb = this._upload(posView, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC);
      }

      for (let li = 0; li < meta.layers; li++) {
        this.layers.push({
          ln1W: uploadVec(li, 0),
          ln1B: uploadVec(li, 1),
          wq: uploadMat(li, 0), bq: uploadVec(li, 2),
          wk: uploadMat(li, 1), bk: uploadVec(li, 3),
          wv: uploadMat(li, 2), bv: uploadVec(li, 4),
          wo: uploadMat(li, 3), bo: uploadVec(li, 5),
          ln2W: uploadVec(li, 6),
          ln2B: uploadVec(li, 7),
          fc1: uploadMat(li, 4), b1: uploadVec(li, 8),
          fc2: uploadMat(li, 5), b2: uploadVec(li, 9),
        });
      }
      return { vramBytes: this.vramBytes, layers: meta.layers };
    }

    async encodePatches(xFlatF32, nSeq, isRawPatches) {
      const m = this.meta;
      const d = m.d_model;
      const dFf = m.d_ff;
      const headDim = Math.floor(d / m.n_heads);
      const dev = this.device;
      const tmpBufs = [];
      const mkTmp = (bytes, usage) => {
        const b = dev.createBuffer({ size: Math.max(16, (bytes + 3) & ~3), usage });
        tmpBufs.push(b);
        return b;
      };
      const mkUni = (u32List, f32Patch) => {
        const ab = new ArrayBuffer(u32List.length * 4);
        const u = new Uint32Array(ab);
        for (let i = 0; i < u32List.length; i++) u[i] = u32List[i] >>> 0;
        if (f32Patch) {
          const f = new Float32Array(ab);
          for (const [idx, val] of f32Patch) f[idx] = val;
        }
        const b = mkTmp(ab.byteLength, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
        dev.queue.writeBuffer(b, 0, ab);
        return b;
      };

      const stUsage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
      const xBuf = mkTmp(nSeq * d * 4, stUsage);
      const xnBuf = mkTmp(nSeq * d * 4, GPUBufferUsage.STORAGE);
      const qBuf = mkTmp(nSeq * d * 4, GPUBufferUsage.STORAGE);
      const kBuf = mkTmp(nSeq * d * 4, GPUBufferUsage.STORAGE);
      const vBuf = mkTmp(nSeq * d * 4, GPUBufferUsage.STORAGE);
      const attnBuf = mkTmp(nSeq * d * 4, GPUBufferUsage.STORAGE);
      const ffnBuf = mkTmp(nSeq * dFf * 4, GPUBufferUsage.STORAGE);
      const readBuf = mkTmp(nSeq * d * 4, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
      let rawPatchBuf = null;
      if (isRawPatches && this.patchMat && this.posEmb) {
        rawPatchBuf = mkTmp(xFlatF32.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
        dev.queue.writeBuffer(rawPatchBuf, 0, xFlatF32.buffer, xFlatF32.byteOffset, xFlatF32.byteLength);
      } else {
        dev.queue.writeBuffer(xBuf, 0, xFlatF32.buffer, xFlatF32.byteOffset, nSeq * d * 4);
      }

      const lnUni = mkUni([nSeq, d, 0, 0], [[2, m.ln_eps]]);
      const attnUni = mkUni([nSeq, d, m.n_heads, headDim, 0, 0, 0, 0], [[4, 1.0 / Math.sqrt(headDim)]]);
      const actFlag = m.use_gelu ? 2 : 4;

      const enc = dev.createCommandEncoder();
      const runLn = (wBuf, bBuf) => {
        const bg = dev.createBindGroup({
          layout: this.pipelines.ln.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: xBuf } },
            { binding: 1, resource: { buffer: wBuf } },
            { binding: 2, resource: { buffer: bBuf } },
            { binding: 3, resource: { buffer: xnBuf } },
            { binding: 4, resource: { buffer: lnUni } },
          ],
        });
        const p = enc.beginComputePass();
        p.setPipeline(this.pipelines.ln);
        p.setBindGroup(0, bg);
        p.dispatchWorkgroups(nSeq);
        p.end();
      };
      const runGemm = (mat, biasBuf, inBuf, outBuf, flags) => {
        const u = mkUni([mat.rows, mat.cols, mat.bpr, nSeq, flags, 0, 0, 0]);
        const bg = dev.createBindGroup({
          layout: this.pipelines.gemm.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: mat.qsBuf } },
            { binding: 1, resource: { buffer: mat.scBuf } },
            { binding: 2, resource: { buffer: inBuf } },
            { binding: 3, resource: { buffer: biasBuf } },
            { binding: 4, resource: { buffer: outBuf } },
            { binding: 5, resource: { buffer: u } },
          ],
        });
        const p = enc.beginComputePass();
        p.setPipeline(this.pipelines.gemm);
        p.setBindGroup(0, bg);
        p.dispatchWorkgroups(Math.ceil(mat.rows / 16), Math.ceil(nSeq / 4));
        p.end();
      };

      if (rawPatchBuf) {
        enc.copyBufferToBuffer(this.posEmb, 0, xBuf, 0, nSeq * d * 4);
        runGemm(this.patchMat, this.patchB, rawPatchBuf, xBuf, 1);
      }

      const attnBg = dev.createBindGroup({
        layout: this.pipelines.attn.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: qBuf } },
          { binding: 1, resource: { buffer: kBuf } },
          { binding: 2, resource: { buffer: vBuf } },
          { binding: 3, resource: { buffer: attnBuf } },
          { binding: 4, resource: { buffer: attnUni } },
        ],
      });

      for (const L of this.layers) {
        runLn(L.ln1W, L.ln1B);
        runGemm(L.wq, L.bq, xnBuf, qBuf, 0);
        runGemm(L.wk, L.bk, xnBuf, kBuf, 0);
        runGemm(L.wv, L.bv, xnBuf, vBuf, 0);
        const ap = enc.beginComputePass();
        ap.setPipeline(this.pipelines.attn);
        ap.setBindGroup(0, attnBg);
        ap.dispatchWorkgroups(nSeq, m.n_heads);
        ap.end();
        runGemm(L.wo, L.bo, attnBuf, xBuf, 1);
        runLn(L.ln2W, L.ln2B);
        runGemm(L.fc1, L.b1, xnBuf, ffnBuf, actFlag);
        runGemm(L.fc2, L.b2, ffnBuf, xBuf, 1);
      }
      enc.copyBufferToBuffer(xBuf, 0, readBuf, 0, nSeq * d * 4);
      dev.queue.submit([enc.finish()]);
      await readBuf.mapAsync(GPUMapMode.READ);
      const out = new Float32Array(readBuf.getMappedRange()).slice();
      readBuf.unmap();
      for (const b of tmpBufs) {
        try { b.destroy(); } catch (_) {}
      }
      return out;
    }

    destroy() {
      for (const b of this.buffers) {
        try { b.destroy(); } catch (_) {}
      }
      this.buffers = [];
      this.layers = [];
      this.vramBytes = 0;
    }
  }

  globalScope.WebGpuLlmEngine = WebGpuLlmEngine;
  globalScope.WebGpuVisionEncoder = WebGpuVisionEncoder;
  globalScope.sampleTokenJs = sampleTokenJs;
})(typeof self !== 'undefined' ? self : globalThis);
