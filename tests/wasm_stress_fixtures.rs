//! Generates 29 real GGUF v3 checkpoints covering ALL 17 supported GGML quantization dtypes
//! and ALL 12 supported Transformer architectures for live execution inside `docs/bitnet_tryte.wasm`.
//! Run with: `BITNET_STRESS_DIR=<dir> cargo test --test wasm_stress_fixtures -- --ignored --nocapture`

use bitnet_tryte::gguf::{
    f32_to_f16, quantize_row_q2_k, quantize_row_q3_k, quantize_row_q4_0, quantize_row_q4_k,
    quantize_row_q5_0, quantize_row_q5_k, quantize_row_q6_k, quantize_row_q8_0,
    quantize_row_tq1_0, GgmlType, GgufFile, GgufValue, GgufWriter,
};
use bitnet_tryte::gguf_model::GgufBitnetModel;
use bitnet_tryte::quantize::synthetic_fp32_weights;
use std::fs;
use std::path::PathBuf;

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn f16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|&x| f32_to_f16(x).to_le_bytes()).collect()
}

fn bf16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|&x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect()
}

fn quantize_q4_1(src: &[f32]) -> Vec<u8> {
    assert_eq!(src.len() % 32, 0);
    let mut out = Vec::with_capacity((src.len() / 32) * 20);
    for blk in src.chunks_exact(32) {
        let mut mn = f32::INFINITY;
        let mut mx = f32::NEG_INFINITY;
        for &v in blk {
            mn = mn.min(v);
            mx = mx.max(v);
        }
        let d = (mx - mn) / 15.0;
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        out.extend_from_slice(&f32_to_f16(mn).to_le_bytes());
        for i in 0..16 {
            let q0 = ((blk[i] - mn) * inv).round().clamp(0.0, 15.0) as u8;
            let q1 = ((blk[16 + i] - mn) * inv).round().clamp(0.0, 15.0) as u8;
            out.push(q0 | (q1 << 4));
        }
    }
    out
}

fn quantize_q5_1(src: &[f32]) -> Vec<u8> {
    assert_eq!(src.len() % 32, 0);
    let mut out = Vec::with_capacity((src.len() / 32) * 24);
    for blk in src.chunks_exact(32) {
        let mut mn = f32::INFINITY;
        let mut mx = f32::NEG_INFINITY;
        for &v in blk {
            mn = mn.min(v);
            mx = mx.max(v);
        }
        let d = (mx - mn) / 31.0;
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        out.extend_from_slice(&f32_to_f16(mn).to_le_bytes());
        let mut qh = 0u32;
        let mut qs = [0u8; 16];
        for i in 0..16 {
            let q0 = ((blk[i] - mn) * inv).round().clamp(0.0, 31.0) as u32;
            let q1 = ((blk[16 + i] - mn) * inv).round().clamp(0.0, 31.0) as u32;
            qs[i] = ((q0 & 0x0F) | ((q1 & 0x0F) << 4)) as u8;
            if (q0 & 16) != 0 { qh |= 1u32 << i; }
            if (q1 & 16) != 0 { qh |= 1u32 << (16 + i); }
        }
        out.extend_from_slice(&qh.to_le_bytes());
        out.extend_from_slice(&qs);
    }
    out
}

fn quantize_iq4_nl(src: &[f32]) -> Vec<u8> {
    const KVALUES: [i8; 16] = [
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    ];
    assert_eq!(src.len() % 32, 0);
    let mut out = Vec::with_capacity((src.len() / 32) * 18);
    for blk in src.chunks_exact(32) {
        let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d = amax / 127.0;
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        let find_idx = |v: f32| -> u8 {
            let target = v * inv;
            let mut bi = 0u8;
            let mut bd = f32::INFINITY;
            for (idx, &kv) in KVALUES.iter().enumerate() {
                let diff = (target - kv as f32).abs();
                if diff < bd { bd = diff; bi = idx as u8; }
            }
            bi
        };
        for i in 0..16 {
            let q0 = find_idx(blk[i]);
            let q1 = find_idx(blk[16 + i]);
            out.push(q0 | (q1 << 4));
        }
    }
    out
}

fn quantize_tq2_0(src: &[f32]) -> Vec<u8> {
    assert_eq!(src.len() % 256, 0);
    let mut out = Vec::with_capacity((src.len() / 256) * 66);
    for blk in src.chunks_exact(256) {
        let absmean = blk.iter().map(|v| v.abs()).sum::<f32>() / 256.0;
        let scale = absmean.max(1e-5);
        let mut qs = [0u8; 64];
        for j in 0..64 {
            let mut byte = 0u8;
            for k in 0..4 {
                let v = blk[j + k * 64] / scale;
                let trit: u8 = if v > 0.5 { 2 } else if v < -0.5 { 0 } else { 1 };
                byte |= trit << (k * 2);
            }
            qs[j] = byte;
        }
        out.extend_from_slice(&qs);
        out.extend_from_slice(&f32_to_f16(scale).to_le_bytes());
    }
    out
}

fn quantize_i2_s(src: &[f32]) -> Vec<u8> {
    assert_eq!(src.len() % 128, 0);
    let absmean = (src.iter().map(|v| v.abs()).sum::<f32>() / src.len() as f32).max(1e-5);
    let mut out = Vec::with_capacity(src.len() / 4 + 4);
    for blk in src.chunks_exact(128) {
        for j in 0..32 {
            let mut b = 0u8;
            for g in 0..4 {
                let v = blk[g * 32 + j] / absmean;
                let code: u8 = if v > 0.5 { 2 } else if v < -0.5 { 0 } else { 1 };
                b |= code << (6 - g * 2);
            }
            out.push(b);
        }
    }
    out.extend_from_slice(&absmean.to_le_bytes());
    out.extend_from_slice(&[0u8; 28]);
    out
}

fn encode_tensor(dtype: GgmlType, data: &[f32]) -> Vec<u8> {
    match dtype {
        GgmlType::F32 => f32_bytes(data),
        GgmlType::F16 => f16_bytes(data),
        GgmlType::BF16 => bf16_bytes(data),
        GgmlType::Q4_0 => quantize_row_q4_0(data),
        GgmlType::Q4_1 => quantize_q4_1(data),
        GgmlType::Q5_0 => quantize_row_q5_0(data),
        GgmlType::Q5_1 => quantize_q5_1(data),
        GgmlType::Q8_0 => quantize_row_q8_0(data),
        GgmlType::Q2_K => quantize_row_q2_k(data),
        GgmlType::Q3_K => quantize_row_q3_k(data),
        GgmlType::Q4_K => quantize_row_q4_k(data),
        GgmlType::Q5_K => quantize_row_q5_k(data),
        GgmlType::Q6_K => quantize_row_q6_k(data),
        GgmlType::IQ4_NL => quantize_iq4_nl(data),
        GgmlType::TQ1_0 => quantize_row_tq1_0(data),
        GgmlType::TQ2_0 => quantize_tq2_0(data),
        GgmlType::I2_S => quantize_i2_s(data),
        GgmlType::Unknown(_) => unreachable!(),
    }
}

fn make_vocab() -> Vec<String> {
    let mut vocab: Vec<String> = vec![
        "<pad>".into(), "</s>".into(), "<s>".into(),
        "<|im_start|>".into(), "<|im_end|>".into(), "\n".into(), " ".into(),
    ];
    for ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?:-_()[]{}'\"/".chars() {
        let s = ch.to_string();
        if !vocab.contains(&s) { vocab.push(s); }
    }
    for w in ["Paris", "France", "capital", "ternary", "bitnet", "tryte", "user", "assistant", "system", "model"] {
        vocab.push(format!(" {w}"));
        vocab.push(w.to_string());
    }
    vocab
}

fn build_dtype_gguf(dtype: GgmlType) -> Vec<u8> {
    let vocab = make_vocab();
    let vocab_size = vocab.len();
    let d_model = 256usize;
    let n_heads = 4usize;
    let n_kv_heads = 2usize;
    let kv_dim = (d_model / n_heads) * n_kv_heads;
    let d_ff = 256usize;

    let mut w = GgufWriter::new();
    w.add_kv("general.architecture", GgufValue::Str("llama".into()));
    w.add_kv("general.name", GgufValue::Str(format!("stress-dtype-{dtype:?}")));
    w.add_kv("llama.block_count", GgufValue::U32(1));
    w.add_kv("llama.embedding_length", GgufValue::U32(d_model as u32));
    w.add_kv("llama.attention.head_count", GgufValue::U32(n_heads as u32));
    w.add_kv("llama.attention.head_count_kv", GgufValue::U32(n_kv_heads as u32));
    w.add_kv("llama.feed_forward_length", GgufValue::U32(d_ff as u32));
    w.add_kv("tokenizer.ggml.model", GgufValue::Str("gpt2".into()));
    w.add_kv("tokenizer.ggml.bos_token_id", GgufValue::U32(2));
    w.add_kv("tokenizer.ggml.eos_token_id", GgufValue::U32(1));
    w.add_kv("tokenizer.ggml.tokens", GgufValue::Array(8, vocab.into_iter().map(GgufValue::Str).collect()));

    let emb = synthetic_fp32_weights(vocab_size, d_model, 0.08, 101);
    let emb_dt = match dtype {
        GgmlType::TQ1_0 | GgmlType::TQ2_0 | GgmlType::I2_S => GgmlType::F16,
        other => other,
    };
    w.add_tensor("token_embd.weight", vec![d_model as u64, vocab_size as u64], emb_dt, encode_tensor(emb_dt, &emb));
    let ones = vec![1.0f32; d_model];
    w.add_tensor("output_norm.weight", vec![d_model as u64], GgmlType::F32, f32_bytes(&ones));
    w.add_tensor("blk.0.attn_norm.weight", vec![d_model as u64], GgmlType::F32, f32_bytes(&ones));
    w.add_tensor("blk.0.ffn_norm.weight", vec![d_model as u64], GgmlType::F32, f32_bytes(&ones));

    let add_mat = |wr: &mut GgufWriter, name: &str, rows: usize, cols: usize, seed: u64| {
        let wf = synthetic_fp32_weights(rows, cols, 0.08, seed);
        let bytes = encode_tensor(dtype, &wf);
        wr.add_tensor(name, vec![cols as u64, rows as u64], dtype, bytes);
    };
    add_mat(&mut w, "blk.0.attn_q.weight", d_model, d_model, 11);
    add_mat(&mut w, "blk.0.attn_k.weight", kv_dim, d_model, 12);
    add_mat(&mut w, "blk.0.attn_v.weight", kv_dim, d_model, 13);
    add_mat(&mut w, "blk.0.attn_output.weight", d_model, d_model, 14);
    add_mat(&mut w, "blk.0.ffn_gate.weight", d_ff, d_model, 15);
    add_mat(&mut w, "blk.0.ffn_up.weight", d_ff, d_model, 16);
    add_mat(&mut w, "blk.0.ffn_down.weight", d_model, d_ff, 17);
    w.to_bytes()
}

fn build_arch_gguf(arch_key: &str) -> Vec<u8> {
    let vocab = make_vocab();
    let vocab_size = vocab.len();
    let d_model = 256usize;
    let n_heads = 4usize;
    let n_kv_heads = 2usize;
    let head_dim = if arch_key == "gemma3" || arch_key == "qwen3" { 128usize } else { 64usize };
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let d_ff = 256usize;
    let n_layers = if arch_key == "smollm3" { 4usize } else { 2usize };
    let gguf_arch = match arch_key {
        "granite_moe" => "granite",
        other => other,
    };

    let mut w = GgufWriter::new();
    w.add_kv("general.architecture", GgufValue::Str(gguf_arch.into()));
    w.add_kv("general.name", GgufValue::Str(format!("stress-arch-{arch_key}")));
    w.add_kv(format!("{gguf_arch}.block_count"), GgufValue::U32(n_layers as u32));
    w.add_kv(format!("{gguf_arch}.embedding_length"), GgufValue::U32(d_model as u32));
    w.add_kv(format!("{gguf_arch}.attention.head_count"), GgufValue::U32(n_heads as u32));
    w.add_kv(format!("{gguf_arch}.attention.head_count_kv"), GgufValue::U32(n_kv_heads as u32));
    w.add_kv(format!("{gguf_arch}.attention.key_length"), GgufValue::U32(head_dim as u32));
    w.add_kv(format!("{gguf_arch}.feed_forward_length"), GgufValue::U32(d_ff as u32));
    if arch_key == "gemma2" || arch_key == "gemma3" {
        w.add_kv(format!("{gguf_arch}.attention.sliding_window"), GgufValue::U32(16));
        w.add_kv(format!("{gguf_arch}.attn_logit_softcapping"), GgufValue::F32(50.0));
        w.add_kv(format!("{gguf_arch}.final_logit_softcapping"), GgufValue::F32(30.0));
    }
    if arch_key == "phi3" {
        w.add_kv("phi3.rope.dimension_count", GgufValue::U32(32));
    }
    if arch_key == "granite_moe" {
        w.add_kv("granite.expert_count", GgufValue::U32(4));
        w.add_kv("granite.expert_used_count", GgufValue::U32(2));
        w.add_kv("granite.embedding_scale", GgufValue::F32(4.0));
        w.add_kv("granite.residual_scale", GgufValue::F32(0.5));
        w.add_kv("granite.logit_scale", GgufValue::F32(2.0));
    }
    if arch_key == "smollm3" {
        w.add_kv("smollm3.rope.no_rope_layer_step", GgufValue::U32(4));
    }
    w.add_kv("tokenizer.ggml.model", GgufValue::Str("gpt2".into()));
    w.add_kv("tokenizer.ggml.bos_token_id", GgufValue::U32(2));
    w.add_kv("tokenizer.ggml.eos_token_id", GgufValue::U32(1));
    w.add_kv("tokenizer.ggml.tokens", GgufValue::Array(8, vocab.into_iter().map(GgufValue::Str).collect()));

    let emb = synthetic_fp32_weights(vocab_size, d_model, 0.08, 77);
    w.add_tensor("token_embd.weight", vec![d_model as u64, vocab_size as u64], GgmlType::Q8_0, quantize_row_q8_0(&emb));
    let ones_d = vec![1.0f32; d_model];
    let ones_hd = vec![1.0f32; head_dim];
    let ones_q = vec![1.0f32; q_dim];
    let ones_kv = vec![1.0f32; kv_dim];
    w.add_tensor("output_norm.weight", vec![d_model as u64], GgmlType::F32, f32_bytes(&ones_d));

    for l in 0..n_layers {
        let p = format!("blk.{l}");
        let base_seed = 100 + l as u64 * 20;
        let q_dt = if arch_key == "bitnet" { GgmlType::I2_S } else { GgmlType::Q4_K };
        if arch_key == "olmo2" {
            w.add_tensor(format!("{p}.post_attention_norm.weight"), vec![d_model as u64], GgmlType::F32, f32_bytes(&ones_d));
            w.add_tensor(format!("{p}.post_ffw_norm.weight"), vec![d_model as u64], GgmlType::F32, f32_bytes(&ones_d));
            w.add_tensor(format!("{p}.attn_q_norm.weight"), vec![q_dim as u64], GgmlType::F32, f32_bytes(&ones_q));
            w.add_tensor(format!("{p}.attn_k_norm.weight"), vec![kv_dim as u64], GgmlType::F32, f32_bytes(&ones_kv));
        } else {
            w.add_tensor(format!("{p}.attn_norm.weight"), vec![d_model as u64], GgmlType::F32, f32_bytes(&ones_d));
            w.add_tensor(format!("{p}.ffn_norm.weight"), vec![d_model as u64], GgmlType::F32, f32_bytes(&ones_d));
        }
        if arch_key == "gemma2" || arch_key == "gemma3" {
            w.add_tensor(format!("{p}.post_attention_norm.weight"), vec![d_model as u64], GgmlType::F32, f32_bytes(&ones_d));
            w.add_tensor(format!("{p}.post_ffw_norm.weight"), vec![d_model as u64], GgmlType::F32, f32_bytes(&ones_d));
        }
        if arch_key == "gemma3" || arch_key == "qwen3" {
            w.add_tensor(format!("{p}.attn_q_norm.weight"), vec![head_dim as u64], GgmlType::F32, f32_bytes(&ones_hd));
            w.add_tensor(format!("{p}.attn_k_norm.weight"), vec![head_dim as u64], GgmlType::F32, f32_bytes(&ones_hd));
        }
        if arch_key == "bitnet" {
            w.add_tensor(format!("{p}.attn_sub_norm.weight"), vec![q_dim as u64], GgmlType::F32, f32_bytes(&ones_q));
            w.add_tensor(format!("{p}.ffn_sub_norm.weight"), vec![d_ff as u64], GgmlType::F32, f32_bytes(&vec![1.0f32; d_ff]));
        }

        if arch_key == "phi3" {
            let qkv_rows = q_dim + 2 * kv_dim;
            let wqkv = synthetic_fp32_weights(qkv_rows, d_model, 0.08, base_seed + 1);
            w.add_tensor(format!("{p}.attn_qkv.weight"), vec![d_model as u64, qkv_rows as u64], GgmlType::Q4_K, quantize_row_q4_k(&wqkv));
            let wo = synthetic_fp32_weights(d_model, q_dim, 0.08, base_seed + 4);
            w.add_tensor(format!("{p}.attn_output.weight"), vec![q_dim as u64, d_model as u64], GgmlType::Q4_K, quantize_row_q4_k(&wo));
            let wgu = synthetic_fp32_weights(2 * d_ff, d_model, 0.08, base_seed + 5);
            w.add_tensor(format!("{p}.ffn_up.weight"), vec![d_model as u64, (2 * d_ff) as u64], GgmlType::Q4_K, quantize_row_q4_k(&wgu));
            let wd = synthetic_fp32_weights(d_model, d_ff, 0.08, base_seed + 7);
            w.add_tensor(format!("{p}.ffn_down.weight"), vec![d_ff as u64, d_model as u64], GgmlType::Q6_K, quantize_row_q6_k(&wd));
        } else {
            let add_m = |wr: &mut GgufWriter, name: String, rows: usize, cols: usize, dt: GgmlType, seed: u64| {
                let wf = synthetic_fp32_weights(rows, cols, 0.08, seed);
                wr.add_tensor(name, vec![cols as u64, rows as u64], dt, encode_tensor(dt, &wf));
            };
            add_m(&mut w, format!("{p}.attn_q.weight"), q_dim, d_model, q_dt, base_seed + 1);
            add_m(&mut w, format!("{p}.attn_k.weight"), kv_dim, d_model, q_dt, base_seed + 2);
            add_m(&mut w, format!("{p}.attn_v.weight"), kv_dim, d_model, q_dt, base_seed + 3);
            add_m(&mut w, format!("{p}.attn_output.weight"), d_model, q_dim, q_dt, base_seed + 4);
            if arch_key == "qwen2" {
                w.add_tensor(format!("{p}.attn_q.bias"), vec![q_dim as u64], GgmlType::F32, f32_bytes(&vec![0.01f32; q_dim]));
                w.add_tensor(format!("{p}.attn_k.bias"), vec![kv_dim as u64], GgmlType::F32, f32_bytes(&vec![0.01f32; kv_dim]));
                w.add_tensor(format!("{p}.attn_v.bias"), vec![kv_dim as u64], GgmlType::F32, f32_bytes(&vec![0.01f32; kv_dim]));
            }
            if arch_key == "granite_moe" {
                let n_exp = 4usize;
                let router = synthetic_fp32_weights(n_exp, d_model, 0.1, base_seed + 10);
                w.add_tensor(format!("{p}.ffn_gate_inp.weight"), vec![d_model as u64, n_exp as u64], GgmlType::F32, f32_bytes(&router));
                let mut g_bytes = Vec::new();
                let mut u_bytes = Vec::new();
                let mut d_bytes = Vec::new();
                for e in 0..n_exp {
                    g_bytes.extend_from_slice(&quantize_row_q2_k(&synthetic_fp32_weights(d_ff, d_model, 0.08, base_seed + 20 + e as u64)));
                    u_bytes.extend_from_slice(&quantize_row_q2_k(&synthetic_fp32_weights(d_ff, d_model, 0.08, base_seed + 30 + e as u64)));
                    d_bytes.extend_from_slice(&quantize_row_q2_k(&synthetic_fp32_weights(d_model, d_ff, 0.08, base_seed + 40 + e as u64)));
                }
                w.add_tensor(format!("{p}.ffn_gate_exps.weight"), vec![d_model as u64, d_ff as u64, n_exp as u64], GgmlType::Q2_K, g_bytes);
                w.add_tensor(format!("{p}.ffn_up_exps.weight"), vec![d_model as u64, d_ff as u64, n_exp as u64], GgmlType::Q2_K, u_bytes);
                w.add_tensor(format!("{p}.ffn_down_exps.weight"), vec![d_ff as u64, d_model as u64, n_exp as u64], GgmlType::Q2_K, d_bytes);
            } else {
                add_m(&mut w, format!("{p}.ffn_gate.weight"), d_ff, d_model, q_dt, base_seed + 5);
                add_m(&mut w, format!("{p}.ffn_up.weight"), d_ff, d_model, q_dt, base_seed + 6);
                add_m(&mut w, format!("{p}.ffn_down.weight"), d_model, d_ff, q_dt, base_seed + 7);
            }
        }
    }
    w.to_bytes()
}

#[test]
#[ignore]
fn generate_all_29_wasm_stress_fixtures() {
    let out_dir = PathBuf::from(
        std::env::var("BITNET_STRESS_DIR").unwrap_or_else(|_| "target/wasm_stress_fixtures".into()),
    );
    fs::create_dir_all(&out_dir).unwrap();

    let all_dtypes = [
        GgmlType::F32, GgmlType::F16, GgmlType::BF16,
        GgmlType::Q4_0, GgmlType::Q4_1, GgmlType::Q5_0, GgmlType::Q5_1, GgmlType::Q8_0,
        GgmlType::Q2_K, GgmlType::Q3_K, GgmlType::Q4_K, GgmlType::Q5_K, GgmlType::Q6_K,
        GgmlType::IQ4_NL, GgmlType::TQ1_0, GgmlType::TQ2_0, GgmlType::I2_S,
    ];
    for dt in all_dtypes {
        let bytes = build_dtype_gguf(dt);
        // Sanity check native parse too
        let parsed = GgufFile::parse(&bytes).unwrap();
        let _m = GgufBitnetModel::from_gguf(&parsed).unwrap();
        let fname = format!("dtype_{dt:?}.gguf");
        fs::write(out_dir.join(&fname), &bytes).unwrap();
        println!("Generated {fname} ({} B)", bytes.len());
    }

    let all_archs = [
        "bitnet", "llama", "qwen2", "qwen3", "gemma2", "gemma3",
        "phi3", "granite_moe", "olmo2", "smollm3", "exaone", "internlm2",
    ];
    for arch in all_archs {
        let bytes = build_arch_gguf(arch);
        let parsed = GgufFile::parse(&bytes).unwrap();
        let _m = GgufBitnetModel::from_gguf(&parsed).unwrap();
        let fname = format!("arch_{arch}.gguf");
        fs::write(out_dir.join(&fname), &bytes).unwrap();
        println!("Generated {fname} ({} B)", bytes.len());
    }
    println!("DONE: Generated {} GGUF stress fixtures in {}", all_dtypes.len() + all_archs.len(), out_dir.display());
}
