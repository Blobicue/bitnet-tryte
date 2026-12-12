//! Zero-dependency WebAssembly `simd128` (`i8x16_swizzle`) C-ABI exports for the browser-native
//! `bitnet-tryte` app (`docs/index.html`, zero `wasm-bindgen`, zero external crates!).

use crate::chain::{hex_encode, ModelChain, VaultChunk};
use crate::ed25519::Ed25519Keypair;
use crate::gguf::{GgmlType, GgufFile, GgufValue};
use crate::gguf_model::{
    build_demo_bitnet_gguf_bytes, sample_token, FfnActivation, ForwardScratch, GgufBitnetModel,
    GgufKvCache, KvQuantMode, LoadOptions, RopeCache, SamplerConfig,
};
use crate::json::{json_escape, parse_json};
use crate::kernel::{gemv_f32_dense, gemv_i8_dense};
use crate::quantize::{quantize_absmean, synthetic_fp32_weights};
use crate::tmac::{gemv_tmac, TmacMatrix, TmacPool};
use crate::tokenizer::BpeTokenizer;
use crate::transformer::verify_trytevm_parity;
use crate::vision::{extract_pdf_text, format_smolvlm_image_prompt, ClipVisionModel, RgbImage};
use crate::whisper::WhisperModel;
use std::cell::RefCell;

struct BenchState {
    rows: usize,
    cols: usize,
    tmac: TmacMatrix,
    dq_f32: Vec<f32>,
    w_i8: Vec<i8>,
    x_i8: Vec<i8>,
    scale_i8: f32,
    x: Vec<f32>,
    out: Vec<f32>,
    #[allow(dead_code)]
    gpu_packed: Vec<u32>,
    #[allow(dead_code)]
    y_ref: Vec<f32>,
}

struct StreamState {
    pos: usize,
    pending_tok: u32,
    recent: Vec<u32>,
    sampler: SamplerConfig,
    rng: u64,
    generated: usize,
    max_tokens: usize,
    done: bool,
}

struct LoadedModelState {
    model: GgufBitnetModel,
    pool: TmacPool,
    scratch: ForwardScratch,
    cache: GgufKvCache,
    stream: Option<StreamState>,
}

thread_local! {
    static RESULT_BUF: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static BENCH_STATE: RefCell<Option<BenchState>> = const { RefCell::new(None) };
    static MODEL_STATE: RefCell<Option<LoadedModelState>> = const { RefCell::new(None) };
    static GPU_TOKENIZER: RefCell<Option<BpeTokenizer>> = const { RefCell::new(None) };
    static GPU_U32_BUF: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
    static GPU_F32_BUF: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    static CHAIN_BUF: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static VISION_MODEL: RefCell<Option<ClipVisionModel>> = const { RefCell::new(None) };
    static WHISPER_MODEL: RefCell<Option<WhisperModel>> = const { RefCell::new(None) };
}

fn set_result(s: String) -> usize {
    let bytes = s.into_bytes();
    let len = bytes.len();
    RESULT_BUF.with(|b| *b.borrow_mut() = bytes);
    len
}

#[no_mangle]
pub extern "C" fn wasm_result_ptr() -> *const u8 {
    RESULT_BUF.with(|b| b.borrow().as_ptr())
}

#[no_mangle]
pub extern "C" fn wasm_result_len() -> usize {
    RESULT_BUF.with(|b| b.borrow().len())
}

#[no_mangle]
pub extern "C" fn wasm_alloc(len: usize) -> *mut u8 {
    let mut v = Vec::<u8>::with_capacity(len);
    let ptr = v.as_mut_ptr();
    std::mem::forget(v);
    ptr
}

#[no_mangle]
pub unsafe extern "C" fn wasm_free(ptr: *mut u8, len: usize) {
    if !ptr.is_null() && len > 0 {
        let _ = Vec::from_raw_parts(ptr, 0, len);
    }
}

#[no_mangle]
pub extern "C" fn wasm_info() -> usize {
    let simd128 = cfg!(target_feature = "simd128");
    set_result(format!(
        "{{\"version\":{},\"simd_backend\":{},\"simd128\":{}}}",
        json_escape(env!("CARGO_PKG_VERSION")),
        json_escape(TmacMatrix::simd_backend_name()),
        simd128
    ))
}

#[no_mangle]
pub extern "C" fn wasm_bench_prepare(rows: usize, cols: usize) -> usize {
    let w_fp32 = synthetic_fp32_weights(rows, cols, 0.15, 0xB17_158);
    let (tm, rep) = quantize_absmean(&w_fp32, rows, cols);
    let tmac = TmacMatrix::from_ternary(&tm);
    let dq_f32 = tm.dequantize_f32();
    let mut amax = 0.0f32;
    for &v in &dq_f32 {
        amax = amax.max(v.abs());
    }
    let scale_i8 = if amax > 0.0 { amax / 127.0 } else { 1.0 };
    let inv_i8 = if amax > 0.0 { 127.0 / amax } else { 0.0 };
    let w_i8: Vec<i8> = dq_f32.iter().map(|&v| (v * inv_i8).round().clamp(-127.0, 127.0) as i8).collect();
    let x = synthetic_fp32_weights(1, cols, 1.0, 999);
    let mut x_amax = 0.0f32;
    for &v in &x {
        x_amax = x_amax.max(v.abs());
    }
    let scale_x = if x_amax > 0.0 { x_amax / 127.0 } else { 1.0 };
    let inv_x = if x_amax > 0.0 { 127.0 / x_amax } else { 0.0 };
    let x_i8: Vec<i8> = x.iter().map(|&v| (v * inv_x).round().clamp(-127.0, 127.0) as i8).collect();
    let total_scale_i8 = scale_i8 * scale_x;
    let mut y_fp = vec![0.0f32; rows];
    let mut y_tm = vec![0.0f32; rows];
    gemv_f32_dense(&dq_f32, rows, cols, &x, &mut y_fp);
    gemv_tmac(&tmac, &x, &mut y_tm);

    let mut dot = 0.0f64;
    let mut n1 = 0.0f64;
    let mut n2 = 0.0f64;
    for i in 0..rows {
        dot += (y_fp[i] as f64) * (y_tm[i] as f64);
        n1 += (y_fp[i] as f64).powi(2);
        n2 += (y_tm[i] as f64).powi(2);
    }
    let cos = if n1 > 0.0 && n2 > 0.0 { dot / (n1.sqrt() * n2.sqrt()) } else { 1.0 };
    let packed_bytes = tmac.packed_bytes();
    let fp32_bytes = rows * cols * 4;
    let gamma = tm.gamma;

    // Pack 16 balanced trits per u32 (2.0 bpw) for zero-dependency WebGPU WGSL compute shader!
    let trits = tm.to_trits();
    let words_per_row = cols.div_ceil(16);
    let mut gpu_packed = vec![0u32; rows * words_per_row];
    for r in 0..rows {
        let row = &trits[r * cols..(r + 1) * cols];
        for w in 0..words_per_row {
            let mut word = 0u32;
            for k in 0..16 {
                let c = w * 16 + k;
                let code = if c < cols { (row[c] + 1) as u32 } else { 1u32 };
                word |= (code & 3) << (k * 2);
            }
            gpu_packed[r * words_per_row + w] = word;
        }
    }
    let gpu_w_ptr = gpu_packed.as_ptr() as usize;
    let gpu_w_words = gpu_packed.len();
    let gpu_x_ptr = x.as_ptr() as usize;
    let gpu_yref_ptr = y_fp.as_ptr() as usize;

    BENCH_STATE.with(|cell| {
        *cell.borrow_mut() = Some(BenchState {
            rows,
            cols,
            tmac,
            dq_f32,
            w_i8,
            x_i8,
            scale_i8: total_scale_i8,
            x,
            out: vec![0.0f32; rows],
            gpu_packed,
            y_ref: y_fp,
        });
    });

    set_result(format!(
        "{{\"rows\":{rows},\"cols\":{cols},\"cosine\":{cos:.6},\"sparsity\":{:.4},\"packed_bytes\":{packed_bytes},\"fp32_bytes\":{fp32_bytes},\"gamma\":{gamma:.8},\"words_per_row\":{words_per_row},\"gpu_w_ptr\":{gpu_w_ptr},\"gpu_w_words\":{gpu_w_words},\"gpu_x_ptr\":{gpu_x_ptr},\"gpu_yref_ptr\":{gpu_yref_ptr}}}",
        rep.sparsity
    ))
}

#[no_mangle]
pub extern "C" fn wasm_bench_run_tmac(iters: usize) -> f32 {
    BENCH_STATE.with(|cell| {
        let mut b = cell.borrow_mut();
        let st = match b.as_mut() { Some(s) => s, None => return 0.0 };
        for _ in 0..iters {
            gemv_tmac(&st.tmac, &st.x, &mut st.out);
        }
        st.out.first().copied().unwrap_or(0.0)
    })
}

#[no_mangle]
pub extern "C" fn wasm_bench_run_i8(iters: usize) -> f32 {
    BENCH_STATE.with(|cell| {
        let mut b = cell.borrow_mut();
        let st = match b.as_mut() { Some(s) => s, None => return 0.0 };
        for _ in 0..iters {
            gemv_i8_dense(&st.w_i8, st.rows, st.cols, &st.x_i8, st.scale_i8, &mut st.out);
        }
        st.out.first().copied().unwrap_or(0.0)
    })
}

#[no_mangle]
pub extern "C" fn wasm_bench_run_f32(iters: usize) -> f32 {
    BENCH_STATE.with(|cell| {
        let mut b = cell.borrow_mut();
        let st = match b.as_mut() { Some(s) => s, None => return 0.0 };
        for _ in 0..iters {
            gemv_f32_dense(&st.dq_f32, st.rows, st.cols, &st.x, &mut st.out);
        }
        st.out.first().copied().unwrap_or(0.0)
    })
}

#[no_mangle]
pub extern "C" fn wasm_verify_trytevm() -> usize {
    let rep = verify_trytevm_parity();
    let toks: Vec<String> = rep
        .output_tokens
        .iter()
        .map(|row| format!("[{}]", row.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(",")))
        .collect();
    set_result(format!(
        "{{\"roundtrip_ok\":{},\"total_weights\":{},\"packed_trytes\":{},\"zero_weights\":{},\"core_ops\":{},\"wq_flip_broken_coords\":{},\"cm_mlp_correct\":{},\"cm_mlp_total\":{},\"output_tokens\":[{}]}}",
        rep.roundtrip_ok,
        rep.total_weights,
        rep.packed_trytes.len(),
        rep.zero_weights,
        rep.core_ops,
        rep.wq_flip_broken_coords,
        rep.cm_mlp_correct,
        rep.cm_mlp_total,
        toks.join(",")
    ))
}

#[no_mangle]
pub extern "C" fn wasm_quantize_preview(rows: usize, cols: usize, seed: u32) -> usize {
    let r = rows.clamp(4, 64);
    let c = cols.clamp(4, 64);
    let w = synthetic_fp32_weights(r, c, 0.12, seed as u64 + 1);
    let (tm, rep) = quantize_absmean(&w, r, c);
    let trits = tm.to_trits();
    let byte5_bytes = tm.byte5_data.len();
    let tryte6_bytes = tm.tryte6_data.len() * 2;
    let trits_json: String = trits.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(",");
    set_result(format!(
        "{{\"rows\":{r},\"cols\":{c},\"gamma\":{:.6},\"zero_count\":{},\"sparsity\":{:.4},\"cosine_sim\":{:.5},\"rmse\":{:.5},\"fp32_bytes\":{},\"byte5_bytes\":{byte5_bytes},\"tryte6_bytes\":{tryte6_bytes},\"trits\":[{trits_json}]}}",
        rep.gamma, rep.zero_count, rep.sparsity, rep.cosine_sim, rep.rmse, rep.fp32_bytes
    ))
}

fn gguf_summary_json(gguf: &GgufFile) -> String {
    let arch = gguf.metadata.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("unknown");
    let name = gguf.metadata.get("general.name").and_then(|v| v.as_str()).unwrap_or("(unnamed)");
    let vocab_len = gguf
        .metadata
        .get("tokenizer.ggml.tokens")
        .and_then(|v| v.as_str_array())
        .map(|a| a.len())
        .unwrap_or(0);
    let mut total_elems = 0u64;
    let mut total_bytes = 0u64;
    let mut preview = Vec::new();
    let mut unique_dtypes: Vec<String> = Vec::new();
    for (idx, t) in gguf.tensors.iter().enumerate() {
        let el = t.n_elements() as u64;
        let bz = t.byte_size().unwrap_or(0) as u64;
        total_elems += el;
        total_bytes += bz;
        let dt_name = format!("{:?}", t.dtype);
        if !unique_dtypes.contains(&dt_name) {
            unique_dtypes.push(dt_name.clone());
        }
        if idx < 24 {
            let dims_s = t.dims.iter().map(|d| d.to_string()).collect::<Vec<_>>().join("x");
            preview.push(format!(
                "{{\"name\":{},\"dtype\":{},\"dims\":{},\"bytes\":{bz}}}",
                json_escape(&t.name),
                json_escape(&dt_name),
                json_escape(&dims_s)
            ));
        }
    }
    let dtypes_json: Vec<String> = unique_dtypes.iter().map(|s| json_escape(s)).collect();
    format!(
        "{{\"version\":{},\"arch\":{},\"name\":{},\"kv_count\":{},\"vocab_size\":{},\"tensor_count\":{},\"total_elements\":{total_elems},\"total_tensor_bytes\":{total_bytes},\"dtypes\":[{}],\"tensors\":[{}]}}",
        gguf.version,
        json_escape(arch),
        json_escape(name),
        gguf.metadata.len(),
        vocab_len,
        gguf.tensors.len(),
        dtypes_json.join(","),
        preview.join(",")
    )
}

#[no_mangle]
pub unsafe extern "C" fn wasm_inspect_gguf_header(ptr: *const u8, len: usize) -> usize {
    let slice = std::slice::from_raw_parts(ptr, len);
    match GgufFile::parse_header_only(slice) {
        Ok(g) => set_result(gguf_summary_json(&g)),
        Err(e) => set_result(format!("{{\"error\":{}}}", json_escape(&e.to_string()))),
    }
}

fn load_model_from_gguf(gguf: &GgufFile) -> Result<String, String> {
    let summary = gguf_summary_json(gguf);
    let model = GgufBitnetModel::from_gguf_with_options(gguf, LoadOptions { q8_head: true })
        .map_err(|e| e.to_string())?;
    let tmac_kb = model.tmac_weight_bytes() as f64 / 1024.0;
    let emb_kb = model.embedding_bytes() as f64 / 1024.0;
    let cfg_json = format!(
        "{{\"loaded\":true,\"arch\":{},\"name\":{},\"layers\":{},\"d_model\":{},\"heads\":{},\"kv_heads\":{},\"d_ff\":{},\"vocab_size\":{},\"tmac_kb\":{tmac_kb:.1},\"emb_kb\":{emb_kb:.1},\"summary\":{summary}}}",
        json_escape(&model.cfg.arch),
        json_escape(&model.model_name),
        model.cfg.n_layers,
        model.cfg.d_model,
        model.cfg.n_heads,
        model.cfg.n_kv_heads,
        model.cfg.d_ff,
        model.cfg.vocab_size,
    );
    let scratch = ForwardScratch::new(&model.cfg);
    let cache = GgufKvCache::new_with_mode(model.cfg.n_layers, KvQuantMode::Q8);
    let pool = TmacPool::new(1);
    MODEL_STATE.with(|cell| {
        *cell.borrow_mut() = Some(LoadedModelState { model, pool, scratch, cache, stream: None });
    });
    Ok(cfg_json)
}

#[no_mangle]
pub extern "C" fn wasm_load_demo_gguf() -> usize {
    let bytes = build_demo_bitnet_gguf_bytes();
    let res = GgufFile::parse(&bytes)
        .map_err(|e| e.to_string())
        .and_then(|g| load_model_from_gguf(&g));
    match res {
        Ok(j) => set_result(j),
        Err(e) => set_result(format!("{{\"error\":{}}}", json_escape(&e))),
    }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_load_gguf_bytes(ptr: *const u8, len: usize) -> usize {
    let slice = std::slice::from_raw_parts(ptr, len);
    let res = GgufFile::parse(slice)
        .map_err(|e| e.to_string())
        .and_then(|g| load_model_from_gguf(&g));
    match res {
        Ok(j) => set_result(j),
        Err(e) => set_result(format!("{{\"error\":{}}}", json_escape(&e))),
    }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_generate_gguf(
    prompt_ptr: *const u8,
    prompt_len: usize,
    steps: usize,
    temp: f32,
) -> usize {
    let prompt_bytes = std::slice::from_raw_parts(prompt_ptr, prompt_len);
    let prompt = String::from_utf8_lossy(prompt_bytes);
    MODEL_STATE.with(|cell| {
        let mut guard = cell.borrow_mut();
        let st = match guard.as_mut() {
            Some(s) => s,
            None => return set_result(r#"{"error":"no GGUF model loaded"}"#.into()),
        };
        let prompt_ids = st.model.tokenizer.encode(&prompt, true);
        let (reused, new_pre) = st.model.prefill_incremental(
            &prompt_ids,
            &mut st.cache,
            &mut st.scratch,
            &st.pool,
        );
        let sampler = SamplerConfig {
            temperature: temp.max(0.0),
            top_k: 40,
            top_p: 0.9,
            repeat_penalty: 1.1,
            seed: 42,
        };
        let mut rng = sampler.seed;
        let mut recent = prompt_ids.clone();
        let mut pos = prompt_ids.len();
        let mut next_tok = sample_token(&st.scratch.logits, &recent, &sampler, &mut rng);
        let mut text = String::new();
        let mut out_ids = Vec::new();
        let n_steps = steps.clamp(1, 256);
        for s in 0..n_steps {
            if st.model.tokenizer.is_stop_token(next_tok) {
                break;
            }
            out_ids.push(next_tok);
            recent.push(next_tok);
            text.push_str(&st.model.tokenizer.decode_token(next_tok));
            if s + 1 >= n_steps {
                break;
            }
            st.model.forward_token_pooled(
                next_tok,
                pos,
                &mut st.cache,
                &mut st.scratch,
                &st.pool,
                true,
            );
            pos += 1;
            let ws = recent.len().saturating_sub(64);
            next_tok = sample_token(&st.scratch.logits, &recent[ws..], &sampler, &mut rng);
        }
        set_result(format!(
            "{{\"prompt_tokens\":{},\"kv_reused\":{reused},\"new_prefill\":{new_pre},\"generated_tokens\":{},\"kv_bytes\":{},\"text\":{}}}",
            prompt_ids.len(),
            out_ids.len(),
            st.cache.byte_size(),
            json_escape(&text),
        ))
    })
}

/// Drop the currently loaded GGUF model and free its WASM linear memory before loading another.
#[no_mangle]
pub extern "C" fn wasm_unload_model() {
    MODEL_STATE.with(|cell| {
        *cell.borrow_mut() = None;
    });
    GPU_TOKENIZER.with(|cell| {
        *cell.borrow_mut() = None;
    });
    GPU_U32_BUF.with(|b| {
        let mut v = b.borrow_mut();
        v.clear();
        v.shrink_to_fit();
    });
    GPU_F32_BUF.with(|b| {
        let mut v = b.borrow_mut();
        v.clear();
        v.shrink_to_fit();
    });
}

/// Clear the active KV cache and reset streaming chat state.
#[no_mangle]
pub extern "C" fn wasm_chat_reset() -> usize {
    MODEL_STATE.with(|cell| {
        if let Some(st) = cell.borrow_mut().as_mut() {
            st.cache.clear();
            st.stream = None;
        }
    });
    set_result(r#"{"ok":true}"#.into())
}

/// Begin a streaming chat turn with automatic Llama-3 / ChatML templating and KV prefix reuse.
///
/// `payload` encodes turns delimited by ASCII `\x1e` (RS) and `\x1f` (US):
/// `system\x1eu1\x1fa1\x1eu2\x1fa2\x1euser_msg` (if no `\x1e` is present, treated as a raw prompt).
#[no_mangle]
pub unsafe extern "C" fn wasm_chat_begin_turns(
    payload_ptr: *const u8,
    payload_len: usize,
    max_tokens: usize,
    temp: f32,
    seed: u32,
) -> usize {
    let raw = std::slice::from_raw_parts(payload_ptr, payload_len);
    let text = String::from_utf8_lossy(raw);
    MODEL_STATE.with(|cell| {
        let mut guard = cell.borrow_mut();
        let st = match guard.as_mut() {
            Some(s) => s,
            None => return set_result(r#"{"error":"no GGUF model loaded"}"#.into()),
        };
        let full_prompt = if text.contains('\x1e') {
            let parts: Vec<&str> = text.split('\x1e').collect();
            let system = parts.first().copied().unwrap_or("");
            let user_msg = parts.last().copied().unwrap_or("");
            let mut history = Vec::new();
            for pair in &parts[1..parts.len().saturating_sub(1)] {
                if let Some((u, a)) = pair.split_once('\x1f') {
                    history.push((u.to_string(), a.to_string()));
                }
            }
            st.model.tokenizer.format_chat_prompt(system, &history, user_msg)
        } else {
            text.into_owned()
        };

        let prompt_ids = st.model.tokenizer.encode(&full_prompt, true);
        let (reused, new_pre) = st.model.prefill_incremental(
            &prompt_ids,
            &mut st.cache,
            &mut st.scratch,
            &st.pool,
        );
        let sampler = SamplerConfig {
            temperature: temp.max(0.0),
            top_k: 40,
            top_p: 0.9,
            repeat_penalty: 1.1,
            seed: (seed as u64).max(1),
        };
        let mut rng = sampler.seed;
        let ws = prompt_ids.len().saturating_sub(64);
        let first_tok = sample_token(&st.scratch.logits, &prompt_ids[ws..], &sampler, &mut rng);
        let done = st.model.tokenizer.is_stop_token(first_tok);
        let kv_bytes = st.cache.byte_size();
        st.stream = Some(StreamState {
            pos: prompt_ids.len(),
            pending_tok: first_tok,
            recent: prompt_ids.clone(),
            sampler,
            rng,
            generated: 0,
            max_tokens: max_tokens.clamp(1, 512),
            done,
        });
        set_result(format!(
            "{{\"prompt_tokens\":{},\"kv_reused\":{reused},\"new_prefill\":{new_pre},\"kv_bytes\":{kv_bytes},\"done\":{done}}}",
            prompt_ids.len()
        ))
    })
}

/// Emit ONE streaming token and advance the KV cache by one step (called in a loop from Web Worker).
#[no_mangle]
pub extern "C" fn wasm_chat_step() -> usize {
    MODEL_STATE.with(|cell| {
        let mut guard = cell.borrow_mut();
        let st = match guard.as_mut() {
            Some(s) => s,
            None => return set_result(r#"{"done":true,"error":"no GGUF model loaded"}"#.into()),
        };
        let stream = match st.stream.as_mut() {
            Some(ss) => ss,
            None => return set_result(r#"{"done":true,"error":"no active stream"}"#.into()),
        };
        if stream.done || stream.generated >= stream.max_tokens {
            stream.done = true;
            return set_result(format!(
                "{{\"done\":true,\"token\":\"\",\"kv_bytes\":{}}}",
                st.cache.byte_size()
            ));
        }
        let tok = stream.pending_tok;
        if st.model.tokenizer.is_stop_token(tok) {
            stream.done = true;
            return set_result(format!(
                "{{\"done\":true,\"token\":\"\",\"kv_bytes\":{}}}",
                st.cache.byte_size()
            ));
        }
        let piece = st.model.tokenizer.decode_token(tok);
        stream.recent.push(tok);
        stream.generated += 1;
        if stream.generated >= stream.max_tokens {
            stream.done = true;
        } else {
            st.model.forward_token_pooled(
                tok,
                stream.pos,
                &mut st.cache,
                &mut st.scratch,
                &st.pool,
                true,
            );
            stream.pos += 1;
            let ws = stream.recent.len().saturating_sub(64);
            let next_tok = sample_token(
                &st.scratch.logits,
                &stream.recent[ws..],
                &stream.sampler,
                &mut stream.rng,
            );
            stream.pending_tok = next_tok;
            if st.model.tokenizer.is_stop_token(next_tok) {
                stream.done = true;
            }
        }
        set_result(format!(
            "{{\"done\":false,\"finished_after\":{},\"token\":{},\"token_id\":{tok},\"generated\":{},\"kv_bytes\":{}}}",
            stream.done,
            json_escape(&piece),
            stream.generated,
            st.cache.byte_size(),
        ))
    })
}

// ============================================================================
// WebGPU Full-Model Transformer Staging & Tokenizer C-ABI Exports (v0.9.0)
// ============================================================================

#[no_mangle]
pub extern "C" fn wasm_gpu_u32_ptr() -> *const u32 {
    GPU_U32_BUF.with(|b| b.borrow().as_ptr())
}

#[no_mangle]
pub extern "C" fn wasm_gpu_u32_len() -> usize {
    GPU_U32_BUF.with(|b| b.borrow().len())
}

#[no_mangle]
pub extern "C" fn wasm_gpu_f32_ptr() -> *const f32 {
    GPU_F32_BUF.with(|b| b.borrow().as_ptr())
}

#[no_mangle]
pub extern "C" fn wasm_gpu_f32_len() -> usize {
    GPU_F32_BUF.with(|b| b.borrow().len())
}

#[no_mangle]
pub extern "C" fn wasm_gpu_model_meta() -> usize {
    MODEL_STATE.with(|cell| {
        let guard = cell.borrow();
        let st = match guard.as_ref() {
            Some(s) => s,
            None => return set_result(r#"{"error":"no GGUF model loaded"}"#.into()),
        };
        let m = &st.model;
        let c = &m.cfg;
        let has_untied = m.lm_head.is_some();
        let has_attn_sub = m.layers.first().is_some_and(|l| l.attn_sub_norm.is_some());
        let has_ffn_sub = m.layers.first().is_some_and(|l| l.ffn_sub_norm.is_some());
        let has_qkv_bias = m.layers.first().is_some_and(|l| {
            l.q_bias.is_some() || l.k_bias.is_some() || l.v_bias.is_some()
        });
        let ffn_act = match c.ffn_act {
            FfnActivation::ReLU2 => "relu2",
            FfnActivation::GeGLU => "geglu",
            FfnActivation::SiLU => "silu",
        };
        let has_local_rope = m.rope_local.is_some();
        let rot_dim = m.rope.inv_freqs().len() * 2;
        set_result(format!(
            "{{\"arch\":{},\"name\":{},\"n_layers\":{},\"d_model\":{},\"n_heads\":{},\"n_kv_heads\":{},\"head_dim\":{},\"rot_dim\":{rot_dim},\"q_dim\":{},\"d_ff\":{},\"vocab_size\":{},\"rms_eps\":{:.10e},\"use_relu2\":{},\"ffn_act\":{},\"neox_rope\":{},\"embed_scale\":{:.8},\"attn_scale\":{:.10e},\"attn_logit_softcap\":{:.6},\"final_logit_softcap\":{:.6},\"residual_scale\":{:.8},\"logit_scale\":{:.8},\"sliding_window\":{},\"n_experts\":{},\"n_experts_used\":{},\"has_local_rope\":{has_local_rope},\"has_untied_lm_head\":{has_untied},\"has_attn_sub_norm\":{has_attn_sub},\"has_ffn_sub_norm\":{has_ffn_sub},\"has_qkv_bias\":{has_qkv_bias}}}",
            json_escape(&c.arch),
            json_escape(&m.model_name),
            c.n_layers,
            c.d_model,
            c.n_heads,
            c.n_kv_heads,
            c.head_dim,
            c.q_dim,
            c.d_ff,
            c.vocab_size,
            c.rms_eps,
            c.use_relu2,
            json_escape(ffn_act),
            c.neox_rope,
            c.embed_scale,
            c.attn_scale,
            c.attn_logit_softcap,
            c.final_logit_softcap,
            c.residual_scale,
            c.logit_scale,
            c.sliding_window,
            c.n_experts,
            c.n_experts_used,
        ))
    })
}

#[no_mangle]
pub extern "C" fn wasm_gpu_stage_inv_freqs() -> usize {
    MODEL_STATE.with(|cell| {
        let guard = cell.borrow();
        let st = match guard.as_ref() {
            Some(s) => s,
            None => return 0,
        };
        let freqs = st.model.rope.inv_freqs();
        GPU_F32_BUF.with(|b| {
            let mut v = b.borrow_mut();
            v.clear();
            v.extend_from_slice(freqs);
            v.len()
        })
    })
}

#[no_mangle]
pub extern "C" fn wasm_gpu_stage_inv_freqs_local() -> usize {
    MODEL_STATE.with(|cell| {
        let guard = cell.borrow();
        let st = match guard.as_ref() {
            Some(s) => s,
            None => return 0,
        };
        let Some(rl) = &st.model.rope_local else {
            return 0;
        };
        GPU_F32_BUF.with(|b| {
            let mut v = b.borrow_mut();
            v.clear();
            v.extend_from_slice(rl.inv_freqs());
            v.len()
        })
    })
}

#[no_mangle]
pub extern "C" fn wasm_gpu_layer_is_local_swa(layer_idx: usize) -> u32 {
    MODEL_STATE.with(|cell| {
        cell.borrow()
            .as_ref()
            .and_then(|st| st.model.layers.get(layer_idx))
            .map(|l| u32::from(l.is_local_swa))
            .unwrap_or(0)
    })
}

#[no_mangle]
pub extern "C" fn wasm_gpu_layer_skip_rope(layer_idx: usize) -> u32 {
    MODEL_STATE.with(|cell| {
        cell.borrow()
            .as_ref()
            .and_then(|st| st.model.layers.get(layer_idx))
            .map(|l| u32::from(l.skip_rope))
            .unwrap_or(0)
    })
}

#[no_mangle]
pub extern "C" fn wasm_gpu_stage_output_norm() -> usize {
    MODEL_STATE.with(|cell| {
        let guard = cell.borrow();
        let st = match guard.as_ref() {
            Some(s) => s,
            None => return 0,
        };
        GPU_F32_BUF.with(|b| {
            let mut v = b.borrow_mut();
            v.clear();
            v.extend_from_slice(&st.model.output_norm);
            v.len()
        })
    })
}

#[no_mangle]
pub extern "C" fn wasm_gpu_stage_embed_chunk(row_start: usize, row_end: usize) -> usize {
    MODEL_STATE.with(|cell| {
        let guard = cell.borrow();
        let st = match guard.as_ref() {
            Some(s) => s,
            None => return set_result(r#"{"error":"no GGUF model loaded"}"#.into()),
        };
        let (nr, cp, qs_len, sc_len) = GPU_U32_BUF.with(|ub| {
            GPU_F32_BUF.with(|fb| {
                let mut qs = ub.borrow_mut();
                let mut sc = fb.borrow_mut();
                let (nr, cp) = st.model.token_embd.export_q8_32_range(
                    st.model.cfg.vocab_size,
                    st.model.cfg.d_model,
                    row_start,
                    row_end,
                    &mut qs,
                    &mut sc,
                );
                (nr, cp, qs.len(), sc.len())
            })
        });
        set_result(format!(
            "{{\"rows\":{nr},\"cols\":{cp},\"qs_words\":{qs_len},\"scales_len\":{sc_len}}}"
        ))
    })
}

#[no_mangle]
pub extern "C" fn wasm_gpu_stage_lm_head_chunk(row_start: usize, row_end: usize) -> usize {
    MODEL_STATE.with(|cell| {
        let guard = cell.borrow();
        let st = match guard.as_ref() {
            Some(s) => s,
            None => return set_result(r#"{"error":"no GGUF model loaded"}"#.into()),
        };
        let (nr, cp, qs_len, sc_len) = GPU_U32_BUF.with(|ub| {
            GPU_F32_BUF.with(|fb| {
                let mut qs = ub.borrow_mut();
                let mut sc = fb.borrow_mut();
                let (nr, cp) = match &st.model.lm_head {
                    Some(h) => h.export_q8_32_range(row_start, row_end, &mut qs, &mut sc),
                    None => st.model.token_embd.export_q8_32_range(
                        st.model.cfg.vocab_size,
                        st.model.cfg.d_model,
                        row_start,
                        row_end,
                        &mut qs,
                        &mut sc,
                    ),
                };
                (nr, cp, qs.len(), sc.len())
            })
        });
        set_result(format!(
            "{{\"rows\":{nr},\"cols\":{cp},\"qs_words\":{qs_len},\"scales_len\":{sc_len}}}"
        ))
    })
}

/// Stage layer `layer_idx` linear matrix `mat_id` (`0=wq, 1=wk, 2=wv, 3=wo, 4=w_gate, 5=w_up, 6=w_down`)
/// into `GPU_U32_BUF` (`qs`) and `GPU_F32_BUF` (`scales`).
#[no_mangle]
pub extern "C" fn wasm_gpu_stage_layer_matrix(layer_idx: usize, mat_id: u32) -> usize {
    MODEL_STATE.with(|cell| {
        let guard = cell.borrow();
        let st = match guard.as_ref() {
            Some(s) => s,
            None => return set_result(r#"{"error":"no GGUF model loaded"}"#.into()),
        };
        let layer = match st.model.layers.get(layer_idx) {
            Some(l) => l,
            None => return set_result(r#"{"error":"layer out of range"}"#.into()),
        };
        let mat = match mat_id {
            0 => &layer.wq,
            1 => &layer.wk,
            2 => &layer.wv,
            3 => &layer.wo,
            4 => match layer.dense_ffn() {
                Some(df) => &df.w_gate,
                None => return set_result(r#"{"error":"Sparse MoE layer uses WASM simd128 backend"}"#.into()),
            },
            5 => match layer.dense_ffn() {
                Some(df) => &df.w_up,
                None => return set_result(r#"{"error":"Sparse MoE layer uses WASM simd128 backend"}"#.into()),
            },
            6 => match layer.dense_ffn() {
                Some(df) => &df.w_down,
                None => return set_result(r#"{"error":"Sparse MoE layer uses WASM simd128 backend"}"#.into()),
            },
            _ => return set_result(r#"{"error":"invalid mat_id"}"#.into()),
        };
        let (nr, cp, qs_len, sc_len) = GPU_U32_BUF.with(|ub| {
            GPU_F32_BUF.with(|fb| {
                let mut qs = ub.borrow_mut();
                let mut sc = fb.borrow_mut();
                let (nr, cp) = mat.export_q8_32_range(0, mat.rows(), &mut qs, &mut sc);
                (nr, cp, qs.len(), sc.len())
            })
        });
        set_result(format!(
            "{{\"rows\":{nr},\"cols\":{cp},\"qs_words\":{qs_len},\"scales_len\":{sc_len}}}"
        ))
    })
}

#[no_mangle]
pub extern "C" fn wasm_gpu_stage_embed_chunk_q4(row_start: usize, row_end: usize) -> usize {
    MODEL_STATE.with(|cell| {
        let guard = cell.borrow();
        let st = match guard.as_ref() {
            Some(s) => s,
            None => return set_result(r#"{"error":"no GGUF model loaded"}"#.into()),
        };
        let mut tmp_qs = Vec::new();
        let mut tmp_sc = Vec::new();
        let (nr, cp) = st.model.token_embd.export_q8_32_range(
            st.model.cfg.vocab_size,
            st.model.cfg.d_model,
            row_start,
            row_end,
            &mut tmp_qs,
            &mut tmp_sc,
        );
        let (qs_len, sc_len) = GPU_U32_BUF.with(|ub| {
            GPU_F32_BUF.with(|fb| {
                let mut q4 = ub.borrow_mut();
                let mut sc = fb.borrow_mut();
                crate::tmac::convert_q8_32_to_q4_32(&tmp_qs, &tmp_sc, &mut q4, &mut sc);
                (q4.len(), sc.len())
            })
        });
        set_result(format!(
            "{{\"rows\":{nr},\"cols\":{cp},\"qs_words\":{qs_len},\"scales_len\":{sc_len}}}"
        ))
    })
}

#[no_mangle]
pub extern "C" fn wasm_gpu_stage_lm_head_chunk_q4(row_start: usize, row_end: usize) -> usize {
    MODEL_STATE.with(|cell| {
        let guard = cell.borrow();
        let st = match guard.as_ref() {
            Some(s) => s,
            None => return set_result(r#"{"error":"no GGUF model loaded"}"#.into()),
        };
        let mut tmp_qs = Vec::new();
        let mut tmp_sc = Vec::new();
        let (nr, cp) = match &st.model.lm_head {
            Some(h) => h.export_q8_32_range(row_start, row_end, &mut tmp_qs, &mut tmp_sc),
            None => st.model.token_embd.export_q8_32_range(
                st.model.cfg.vocab_size,
                st.model.cfg.d_model,
                row_start,
                row_end,
                &mut tmp_qs,
                &mut tmp_sc,
            ),
        };
        let (qs_len, sc_len) = GPU_U32_BUF.with(|ub| {
            GPU_F32_BUF.with(|fb| {
                let mut q4 = ub.borrow_mut();
                let mut sc = fb.borrow_mut();
                crate::tmac::convert_q8_32_to_q4_32(&tmp_qs, &tmp_sc, &mut q4, &mut sc);
                (q4.len(), sc.len())
            })
        });
        set_result(format!(
            "{{\"rows\":{nr},\"cols\":{cp},\"qs_words\":{qs_len},\"scales_len\":{sc_len}}}"
        ))
    })
}

#[no_mangle]
pub extern "C" fn wasm_gpu_stage_layer_matrix_q4(layer_idx: usize, mat_id: u32) -> usize {
    MODEL_STATE.with(|cell| {
        let guard = cell.borrow();
        let st = match guard.as_ref() {
            Some(s) => s,
            None => return set_result(r#"{"error":"no GGUF model loaded"}"#.into()),
        };
        let layer = match st.model.layers.get(layer_idx) {
            Some(l) => l,
            None => return set_result(r#"{"error":"layer out of range"}"#.into()),
        };
        let mat = match mat_id {
            0 => &layer.wq,
            1 => &layer.wk,
            2 => &layer.wv,
            3 => &layer.wo,
            4 => match layer.dense_ffn() {
                Some(df) => &df.w_gate,
                None => return set_result(r#"{"error":"Sparse MoE layer uses WASM simd128 backend"}"#.into()),
            },
            5 => match layer.dense_ffn() {
                Some(df) => &df.w_up,
                None => return set_result(r#"{"error":"Sparse MoE layer uses WASM simd128 backend"}"#.into()),
            },
            6 => match layer.dense_ffn() {
                Some(df) => &df.w_down,
                None => return set_result(r#"{"error":"Sparse MoE layer uses WASM simd128 backend"}"#.into()),
            },
            _ => return set_result(r#"{"error":"invalid mat_id"}"#.into()),
        };
        let mut tmp_qs = Vec::new();
        let mut tmp_sc = Vec::new();
        let (nr, cp) = mat.export_q8_32_range(0, mat.rows(), &mut tmp_qs, &mut tmp_sc);
        let (qs_len, sc_len) = GPU_U32_BUF.with(|ub| {
            GPU_F32_BUF.with(|fb| {
                let mut q4 = ub.borrow_mut();
                let mut sc = fb.borrow_mut();
                crate::tmac::convert_q8_32_to_q4_32(&tmp_qs, &tmp_sc, &mut q4, &mut sc);
                (q4.len(), sc.len())
            })
        });
        set_result(format!(
            "{{\"rows\":{nr},\"cols\":{cp},\"qs_words\":{qs_len},\"scales_len\":{sc_len}}}"
        ))
    })
}

#[no_mangle]
pub extern "C" fn wasm_gpu_layer_moe_info(layer_idx: usize) -> usize {
    MODEL_STATE.with(|cell| {
        let guard = cell.borrow();
        let Some(st) = guard.as_ref() else {
            return set_result(r#"{"is_moe":false}"#.into());
        };
        let Some(layer) = st.model.layers.get(layer_idx) else {
            return set_result(r#"{"is_moe":false}"#.into());
        };
        match &layer.ffn {
            crate::gguf_model::LayerFfn::Dense(_) => set_result(r#"{"is_moe":false}"#.into()),
            crate::gguf_model::LayerFfn::Moe(m) => set_result(format!(
                "{{\"is_moe\":true,\"n_experts\":{},\"top_k\":{},\"d_ff_exp\":{},\"norm_weights\":{},\"weights_scale\":{},\"has_shared\":{},\"shared_d_ff\":{}}}",
                m.n_experts,
                m.top_k,
                m.d_ff_exp,
                m.norm_weights,
                m.weights_scale,
                m.shared.is_some(),
                m.shared.as_ref().map(|s| s.w_gate.rows()).unwrap_or(0),
            )),
        }
    })
}

#[no_mangle]
pub extern "C" fn wasm_gpu_stage_moe_router(layer_idx: usize) -> usize {
    MODEL_STATE.with(|cell| {
        let guard = cell.borrow();
        let Some(st) = guard.as_ref() else { return 0; };
        let Some(layer) = st.model.layers.get(layer_idx) else { return 0; };
        let crate::gguf_model::LayerFfn::Moe(m) = &layer.ffn else { return 0; };
        GPU_F32_BUF.with(|fb| {
            let mut v = fb.borrow_mut();
            v.clear();
            v.extend_from_slice(&m.router);
            v.len()
        })
    })
}

/// Stage contiguous Sparse MoE expert weights (`which`: `0=gate_exps, 1=up_exps, 2=down_exps`,
/// or optional shared expert `3=shared.w_gate, 4=shared.w_up, 5=shared.w_down`) into `GPU_U32_BUF` + `GPU_F32_BUF`.
#[no_mangle]
pub extern "C" fn wasm_gpu_stage_moe_exps(layer_idx: usize, which: u32, use_q4: u32) -> usize {
    MODEL_STATE.with(|cell| {
        let guard = cell.borrow();
        let Some(st) = guard.as_ref() else {
            return set_result(r#"{"error":"no GGUF model loaded"}"#.into());
        };
        let Some(layer) = st.model.layers.get(layer_idx) else {
            return set_result(r#"{"error":"layer out of range"}"#.into());
        };
        let crate::gguf_model::LayerFfn::Moe(m) = &layer.ffn else {
            return set_result(r#"{"error":"not an MoE layer"}"#.into());
        };
        let mut all_qs: Vec<u32> = Vec::new();
        let mut all_sc: Vec<f32> = Vec::new();
        let mut tmp_q8_qs: Vec<u32> = Vec::new();
        let mut tmp_q8_sc: Vec<f32> = Vec::new();
        let mut tmp_q4_qs: Vec<u32> = Vec::new();
        let mut tmp_q4_sc: Vec<f32> = Vec::new();

        let (rows_per_exp, n_exps, cols_pad) = if which <= 2 {
            let list = match which {
                0 => &m.gate_exps,
                1 => &m.up_exps,
                _ => &m.down_exps,
            };
            let mut rpe = 0usize;
            let mut cp = 0usize;
            for mat in list {
                let (nr, c) = mat.export_q8_32_range(0, mat.rows(), &mut tmp_q8_qs, &mut tmp_q8_sc);
                rpe = nr;
                cp = c;
                if use_q4 != 0 {
                    crate::tmac::convert_q8_32_to_q4_32(&tmp_q8_qs, &tmp_q8_sc, &mut tmp_q4_qs, &mut tmp_q4_sc);
                    all_qs.extend_from_slice(&tmp_q4_qs);
                    all_sc.extend_from_slice(&tmp_q4_sc);
                } else {
                    all_qs.extend_from_slice(&tmp_q8_qs);
                    all_sc.extend_from_slice(&tmp_q8_sc);
                }
            }
            (rpe, list.len(), cp)
        } else {
            let Some(sh) = &m.shared else {
                return set_result(r#"{"error":"no shared expert"}"#.into());
            };
            let mat = match which {
                3 => &sh.w_gate,
                4 => &sh.w_up,
                5 => &sh.w_down,
                _ => return set_result(r#"{"error":"invalid moe mat_id"}"#.into()),
            };
            let (nr, c) = mat.export_q8_32_range(0, mat.rows(), &mut tmp_q8_qs, &mut tmp_q8_sc);
            if use_q4 != 0 {
                crate::tmac::convert_q8_32_to_q4_32(&tmp_q8_qs, &tmp_q8_sc, &mut all_qs, &mut all_sc);
            } else {
                all_qs = tmp_q8_qs;
                all_sc = tmp_q8_sc;
            }
            (nr, 1, c)
        };
        let qs_len = all_qs.len();
        let sc_len = all_sc.len();
        GPU_U32_BUF.with(|ub| *ub.borrow_mut() = all_qs);
        GPU_F32_BUF.with(|fb| *fb.borrow_mut() = all_sc);
        set_result(format!(
            "{{\"rows\":{rows_per_exp},\"n_experts\":{n_exps},\"cols\":{cols_pad},\"qs_words\":{qs_len},\"scales_len\":{sc_len}}}"
        ))
    })
}

/// Compute L2-normalized dense embedding for `text` on WASM CPU and stage floats into `GPU_F32_BUF`.
#[no_mangle]
pub unsafe extern "C" fn wasm_embed_text(ptr: *const u8, len: usize) -> usize {
    let slice = std::slice::from_raw_parts(ptr, len);
    let text = String::from_utf8_lossy(slice);
    MODEL_STATE.with(|cell| {
        let guard = cell.borrow();
        let Some(st) = guard.as_ref() else {
            return set_result(r#"{"error":"no CPU model loaded"}"#.into());
        };
        let (vec, toks) = st.model.embed_text(&text, &st.pool);
        let dim = vec.len();
        GPU_F32_BUF.with(|fb| *fb.borrow_mut() = vec);
        set_result(format!("{{\"dim\":{dim},\"tokens\":{toks}}}"))
    })
}

/// Stage layer `layer_idx` 1D norm/bias vector `vec_id`
/// (`0=attn_norm, 1=attn_sub_norm, 2=q_bias, 3=k_bias, 4=v_bias, 5=ffn_norm, 6=ffn_sub_norm,
///   7=attn_q_norm, 8=attn_k_norm, 9=post_attn_norm, 10=post_ffn_norm`)
/// into `GPU_F32_BUF`, returning its length (`0` if absent).
#[no_mangle]
pub extern "C" fn wasm_gpu_stage_layer_vec(layer_idx: usize, vec_id: u32) -> usize {
    MODEL_STATE.with(|cell| {
        let guard = cell.borrow();
        let st = match guard.as_ref() {
            Some(s) => s,
            None => return 0,
        };
        let layer = match st.model.layers.get(layer_idx) {
            Some(l) => l,
            None => return 0,
        };
        let opt_slice: Option<&[f32]> = match vec_id {
            0 => layer.attn_norm.as_deref(),
            1 => layer.attn_sub_norm.as_deref(),
            2 => layer.q_bias.as_deref(),
            3 => layer.k_bias.as_deref(),
            4 => layer.v_bias.as_deref(),
            5 => layer.ffn_norm.as_deref(),
            6 => layer.ffn_sub_norm.as_deref(),
            7 => layer.attn_q_norm.as_deref(),
            8 => layer.attn_k_norm.as_deref(),
            9 => layer.post_attn_norm.as_deref(),
            10 => layer.post_ffn_norm.as_deref(),
            _ => None,
        };
        GPU_F32_BUF.with(|fb| {
            let mut v = fb.borrow_mut();
            v.clear();
            if let Some(sl) = opt_slice {
                v.extend_from_slice(sl);
            }
            v.len()
        })
    })
}

/// After WebGPU finishes uploading all weight buffers to VRAM, detach the tokenizer and free
/// all CPU weight arrays in WASM linear memory so the tab never duplicates model RAM + VRAM.
#[no_mangle]
pub extern "C" fn wasm_gpu_drop_cpu_weights() -> usize {
    let detached = MODEL_STATE.with(|cell| {
        let mut guard = cell.borrow_mut();
        guard.take().map(|st| st.model.tokenizer)
    });
    if let Some(tok) = detached {
        GPU_TOKENIZER.with(|t| *t.borrow_mut() = Some(tok));
    }
    GPU_U32_BUF.with(|b| {
        let mut v = b.borrow_mut();
        v.clear();
        v.shrink_to_fit();
    });
    GPU_F32_BUF.with(|b| {
        let mut v = b.borrow_mut();
        v.clear();
        v.shrink_to_fit();
    });
    set_result(r#"{"ok":true}"#.into())
}

fn with_active_tokenizer<R>(mut f: impl FnMut(&BpeTokenizer) -> R) -> Option<R> {
    let from_gpu = GPU_TOKENIZER.with(|cell| cell.borrow().as_ref().map(&mut f));
    if from_gpu.is_some() {
        return from_gpu;
    }
    MODEL_STATE.with(|cell| cell.borrow().as_ref().map(|st| f(&st.model.tokenizer)))
}

/// Encode `\x1e`/`\x1f`-delimited chat turns (or a raw prompt) into `GPU_U32_BUF`, returning token count.
#[no_mangle]
pub unsafe extern "C" fn wasm_tok_encode_turns(payload_ptr: *const u8, payload_len: usize) -> usize {
    let raw = std::slice::from_raw_parts(payload_ptr, payload_len);
    let text = String::from_utf8_lossy(raw);
    let ids = with_active_tokenizer(|tok| {
        if text.contains('\x1e') {
            let parts: Vec<&str> = text.split('\x1e').collect();
            let system = parts.first().copied().unwrap_or("");
            let user_msg = parts.last().copied().unwrap_or("");
            let mut history = Vec::new();
            for pair in &parts[1..parts.len().saturating_sub(1)] {
                if let Some((u, a)) = pair.split_once('\x1f') {
                    history.push((u.to_string(), a.to_string()));
                }
            }
            let full_prompt = tok.format_chat_prompt(system, &history, user_msg);
            tok.encode(&full_prompt, true)
        } else {
            tok.encode(&text, true)
        }
    });
    match ids {
        Some(v) => GPU_U32_BUF.with(|b| {
            let mut dst = b.borrow_mut();
            *dst = v;
            dst.len()
        }),
        None => 0,
    }
}

/// Decode a single token ID and report whether it is an EOS/stop token (`RESULT_BUF` JSON).
#[no_mangle]
pub extern "C" fn wasm_tok_decode_one(tok_id: u32) -> usize {
    match with_active_tokenizer(|tok| (tok.decode_token(tok_id), tok.is_stop_token(tok_id))) {
        Some((piece, stop)) => set_result(format!(
            "{{\"token\":{},\"stop\":{stop}}}",
            json_escape(&piece)
        )),
        None => set_result(r#"{"error":"no tokenizer loaded"}"#.into()),
    }
}

// ============================================================================
// Pure-Rust .tchain Model Blockchain WASM C-ABI Exports (v0.10.0)
// ============================================================================

#[no_mangle]
pub extern "C" fn wasm_chain_bytes_ptr() -> *const u8 {
    CHAIN_BUF.with(|b| b.borrow().as_ptr())
}

#[no_mangle]
pub extern "C" fn wasm_chain_bytes_len() -> usize {
    CHAIN_BUF.with(|b| b.borrow().len())
}

fn chain_summary_json(chain: &ModelChain, total_bytes: usize) -> String {
    let rep = chain.verify();
    let models = chain.list_models();
    let receipts = chain.list_receipts();
    let exec_receipts = chain.list_exec_receipts();

    let blocks_json: Vec<String> = chain
        .blocks
        .iter()
        .map(|b| {
            format!(
                "{{\"height\":{},\"kind\":{},\"hash\":{},\"prev\":{},\"nonce\":{},\"difficulty\":{},\"payload_bytes\":{}}}",
                b.height,
                json_escape(b.kind.name()),
                json_escape(&hex_encode(&b.block_hash)),
                json_escape(&hex_encode(&b.prev_hash)),
                b.nonce,
                b.difficulty,
                b.payload.len(),
            )
        })
        .collect();
    let models_json: Vec<String> = models
        .iter()
        .map(|m| {
            format!(
                "{{\"model_id\":{},\"arch\":{},\"storage\":{},\"bytes\":{},\"shards\":{},\"manifest_height\":{},\"merkle_root\":{},\"file_sha256\":{},\"signed\":{},\"publisher_pubkey\":{}}}",
                json_escape(&m.model_id),
                json_escape(&m.arch),
                json_escape(&m.storage_mode),
                m.total_bytes,
                m.shard_count,
                m.manifest_height,
                json_escape(&m.merkle_root),
                json_escape(&m.file_sha256),
                m.publisher_pubkey.is_some() && m.signature.is_some(),
                json_escape(m.publisher_pubkey.as_deref().unwrap_or("")),
            )
        })
        .collect();
    let receipts_json: Vec<String> = receipts
        .iter()
        .map(|r| {
            format!(
                "{{\"height\":{},\"model_id\":{},\"merkle_root\":{},\"output_sha256\":{},\"prompt_tokens\":{},\"generated_tokens\":{},\"preview\":{},\"signed\":{},\"signer_pubkey\":{}}}",
                r.block_height,
                json_escape(&r.model_id),
                json_escape(&r.model_merkle_root),
                json_escape(&r.output_sha256),
                r.prompt_tokens,
                r.generated_tokens,
                json_escape(&r.output_preview),
                r.signer_pubkey.is_some() && r.signature.is_some(),
                json_escape(r.signer_pubkey.as_deref().unwrap_or("")),
            )
        })
        .collect();
    let exec_receipts_json: Vec<String> = exec_receipts
        .iter()
        .map(|er| {
            format!(
                "{{\"height\":{},\"tool\":{},\"command_preview\":{},\"receipt_sha256\":{},\"pre_fs_root\":{},\"post_fs_root\":{},\"exit_code\":{},\"instructions_used\":{},\"signed\":{},\"signer_pubkey\":{}}}",
                er.block_height,
                json_escape(&er.tool),
                json_escape(&er.command_preview),
                json_escape(&er.receipt_sha256),
                json_escape(&er.pre_fs_root),
                json_escape(&er.post_fs_root),
                er.exit_code,
                er.instructions_used,
                er.signer_pubkey.is_some() && er.signature.is_some(),
                json_escape(er.signer_pubkey.as_deref().unwrap_or("")),
            )
        })
        .collect();
    let errs_json: Vec<String> = rep.errors.iter().map(|e| json_escape(e)).collect();

    format!(
        "{{\"valid\":{},\"block_count\":{},\"model_count\":{},\"receipt_count\":{},\"exec_receipt_count\":{},\"signed_models\":{},\"signed_receipts\":{},\"signed_exec_receipts\":{},\"chain_bytes\":{total_bytes},\"total_model_bytes\":{},\"tip_hash\":{},\"errors\":[{}],\"blocks\":[{}],\"models\":[{}],\"receipts\":[{}],\"exec_receipts\":[{}]}}",
        rep.valid,
        rep.block_count,
        rep.model_count,
        rep.receipt_count,
        rep.exec_receipt_count,
        rep.signed_models,
        rep.signed_receipts,
        rep.signed_exec_receipts,
        rep.total_model_bytes,
        json_escape(&rep.tip_hash),
        errs_json.join(","),
        blocks_json.join(","),
        models_json.join(","),
        receipts_json.join(","),
        exec_receipts_json.join(","),
    )
}

/// Build a live hybrid `.tchain` blockchain inside WASM containing BOTH an Ed25519-signed inline
/// 1.58-bit model, an Ed25519-signed Merkle-sharded model, and a signed verifiable inference receipt.
#[no_mangle]
pub extern "C" fn wasm_chain_build_demo(chunk_kb: usize, difficulty: u32) -> usize {
    let demo_gguf = build_demo_bitnet_gguf_bytes();
    let diff = difficulty.min(12);
    let kp = Ed25519Keypair::from_seed([0x5Au8; 32]);
    let mut chain = ModelChain::new(diff, "bitnet-tryte browser model blockchain");
    let _ = chain.embed_model_bytes_signed(
        "bitnet-demo-inline",
        &demo_gguf,
        4 * 1024 * 1024,
        Some(&kp),
        |_, _| {},
    );
    let sharded = chain
        .embed_model_bytes_signed(
            "bitnet-demo-sharded",
            &demo_gguf,
            chunk_kb.clamp(32, 256) * 1024,
            Some(&kp),
            |_, _| {},
        )
        .unwrap();
    chain.record_inference_receipt_signed(
        "bitnet-demo-sharded",
        &sharded.merkle_root,
        "Tryte BitNet",
        "BitNetBitNetBitNet",
        42,
        0.0,
        5,
        16,
        Some(&kp),
    );
    let raw = chain.to_bytes();
    let len = raw.len();
    CHAIN_BUF.with(|b| *b.borrow_mut() = raw);
    set_result(chain_summary_json(&chain, len))
}

/// Parse and cryptographically verify any `.tchain` byte buffer (also caches it in `CHAIN_BUF`).
#[no_mangle]
pub unsafe extern "C" fn wasm_chain_inspect_verify(ptr: *const u8, len: usize) -> usize {
    let slice = std::slice::from_raw_parts(ptr, len);
    match ModelChain::from_bytes(slice) {
        Ok(chain) => {
            CHAIN_BUF.with(|b| *b.borrow_mut() = slice.to_vec());
            set_result(chain_summary_json(&chain, len))
        }
        Err(e) => set_result(format!("{{\"valid\":false,\"error\":{}}}", json_escape(&e.to_string()))),
    }
}

/// Flip 1 single bit inside a weight shard (or the latest non-genesis receipt/vault block)
/// of the active `CHAIN_BUF` and verify tamper detection!
#[no_mangle]
pub extern "C" fn wasm_chain_tamper_test() -> usize {
    let bytes = CHAIN_BUF.with(|b| b.borrow().clone());
    match ModelChain::from_bytes(&bytes) {
        Ok(mut chain) => {
            let target_idx = chain
                .blocks
                .iter()
                .position(|b| {
                    b.kind == crate::chain::BlockKind::ModelShard
                        || b.kind == crate::chain::BlockKind::ModelInline
                })
                .or_else(|| chain.blocks.iter().rposition(|b| b.height > 0 && !b.payload.is_empty()))
                .or_else(|| chain.blocks.iter().rposition(|b| !b.payload.is_empty()));
            if let Some(idx) = target_idx {
                if let Some(last) = chain.blocks[idx].payload.last_mut() {
                    *last ^= 0x01;
                }
            }
            set_result(chain_summary_json(&chain, bytes.len()))
        }
        Err(e) => set_result(format!("{{\"valid\":false,\"error\":{}}}", json_escape(&e.to_string()))),
    }
}

/// Cryptographically verify `CHAIN_BUF`, extract `model_id` by Merkle root, and load it for chat!
#[no_mangle]
pub unsafe extern "C" fn wasm_chain_load_model(name_ptr: *const u8, name_len: usize) -> usize {
    let model_id = String::from_utf8_lossy(std::slice::from_raw_parts(name_ptr, name_len)).into_owned();
    let bytes = CHAIN_BUF.with(|b| b.borrow().clone());
    let res = ModelChain::from_bytes(&bytes)
        .and_then(|chain| chain.extract_model_bytes(&model_id))
        .and_then(|(_info, raw_gguf)| GgufFile::parse(&raw_gguf))
        .map_err(|e| e.to_string())
        .and_then(|g| load_model_from_gguf(&g));
    match res {
        Ok(j) => set_result(j),
        Err(e) => set_result(format!("{{\"error\":{}}}", json_escape(&e))),
    }
}

/// Embed any loaded HuggingFace / local `.gguf` byte buffer directly into a fresh Ed25519-signed
/// `.tchain` blockchain inside WebAssembly (supporting multi-hundred-MB sharded models!).
#[no_mangle]
pub unsafe extern "C" fn wasm_chain_embed_raw_model(
    name_ptr: *const u8,
    name_len: usize,
    gguf_ptr: *const u8,
    gguf_len: usize,
    chunk_kb: usize,
    difficulty: u32,
) -> usize {
    let model_id = String::from_utf8_lossy(std::slice::from_raw_parts(name_ptr, name_len)).into_owned();
    let gguf_bytes = std::slice::from_raw_parts(gguf_ptr, gguf_len);
    let diff = difficulty.min(12);
    let chunk_bytes = chunk_kb.clamp(64, 16 * 1024) * 1024;
    let kp = Ed25519Keypair::from_seed([0x5Au8; 32]);
    let mut chain = ModelChain::new(diff, "bitnet-tryte browser model studio");
    match chain.embed_model_bytes_signed(&model_id, gguf_bytes, chunk_bytes, Some(&kp), |_, _| {}) {
        Ok(_) => {
            let raw = chain.to_bytes();
            let len = raw.len();
            CHAIN_BUF.with(|b| *b.borrow_mut() = raw);
            set_result(chain_summary_json(&chain, len))
        }
        Err(e) => set_result(format!("{{\"valid\":false,\"error\":{}}}", json_escape(&e.to_string()))),
    }
}

/// Append an Ed25519-signed `INFER_RECEIPT` block for the active `CHAIN_BUF` model!
#[no_mangle]
pub unsafe extern "C" fn wasm_chain_append_receipt(
    model_ptr: *const u8,
    model_len: usize,
    prompt_ptr: *const u8,
    prompt_len: usize,
    out_ptr: *const u8,
    out_len: usize,
    prompt_tokens: usize,
    generated_tokens: usize,
) -> usize {
    let model_id = String::from_utf8_lossy(std::slice::from_raw_parts(model_ptr, model_len)).into_owned();
    let prompt = String::from_utf8_lossy(std::slice::from_raw_parts(prompt_ptr, prompt_len)).into_owned();
    let output = String::from_utf8_lossy(std::slice::from_raw_parts(out_ptr, out_len)).into_owned();
    let bytes = CHAIN_BUF.with(|b| b.borrow().clone());
    let chain_res = if bytes.is_empty() {
        Ok(ModelChain::new(4, "bitnet-tryte browser receipt ledger"))
    } else {
        ModelChain::from_bytes(&bytes)
    };
    match chain_res {
        Ok(mut chain) => {
            let merkle = chain
                .list_models()
                .into_iter()
                .find(|m| m.model_id == model_id)
                .map(|m| m.merkle_root)
                .unwrap_or_else(|| {
                    format!(
                        "external:{}",
                        hex_encode(&crate::chain::sha256(model_id.as_bytes()))
                    )
                });
            let kp = Ed25519Keypair::from_seed([0x5Au8; 32]);
            chain.record_inference_receipt_signed(
                &model_id,
                &merkle,
                &prompt,
                &output,
                42,
                0.0,
                prompt_tokens,
                generated_tokens,
                Some(&kp),
            );
            let raw = chain.to_bytes();
            let len = raw.len();
            CHAIN_BUF.with(|b| *b.borrow_mut() = raw);
            set_result(chain_summary_json(&chain, len))
        }
        Err(e) => set_result(format!("{{\"valid\":false,\"error\":{}}}", json_escape(&e.to_string()))),
    }
}

/// Append a real Ed25519-signed trytebox Linux sandbox execution receipt (`BlockKind::ExecReceipt = 6`)
/// onto the active in-browser `.tchain` (or auto-initialize a new genesis `.tchain` if none exists yet).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn wasm_chain_append_exec_receipt(
    tool_ptr: *const u8,
    tool_len: usize,
    cmd_ptr: *const u8,
    cmd_len: usize,
    receipt_sha_ptr: *const u8,
    receipt_sha_len: usize,
    pre_root_ptr: *const u8,
    pre_root_len: usize,
    post_root_ptr: *const u8,
    post_root_len: usize,
    exit_code: i32,
    insns_lo: u32,
    insns_hi: u32,
) -> usize {
    let safe_str = |p: *const u8, l: usize| -> String {
        if l == 0 || p.is_null() {
            String::new()
        } else {
            String::from_utf8_lossy(std::slice::from_raw_parts(p, l)).into_owned()
        }
    };
    let tool = safe_str(tool_ptr, tool_len);
    let cmd = safe_str(cmd_ptr, cmd_len);
    let receipt_sha = safe_str(receipt_sha_ptr, receipt_sha_len);
    let pre_root = safe_str(pre_root_ptr, pre_root_len);
    let post_root = safe_str(post_root_ptr, post_root_len);
    let instructions_used = (insns_lo as u64) | ((insns_hi as u64) << 32);

    let is_hex64 = |s: &str| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit());
    if !crate::chain::is_valid_exec_tool_name(&tool)
        || !is_hex64(&receipt_sha)
        || !is_hex64(&pre_root)
        || !is_hex64(&post_root)
        || instructions_used > 9_007_199_254_740_991
    {
        return set_result(r#"{"valid":false,"error":"invalid exec receipt parameters"}"#.into());
    }

    let bytes = CHAIN_BUF.with(|b| b.borrow().clone());
    let chain_res = if bytes.is_empty() {
        Ok(ModelChain::new(4, "bitnet-tryte browser receipt ledger"))
    } else {
        ModelChain::from_bytes(&bytes)
    };
    match chain_res {
        Ok(mut chain) => {
            let kp = Ed25519Keypair::from_seed([0x5Au8; 32]);
            chain.record_exec_receipt_signed(
                &tool,
                &cmd,
                &receipt_sha,
                &pre_root,
                &post_root,
                exit_code,
                instructions_used,
                Some(&kp),
            );
            let raw = chain.to_bytes();
            let len = raw.len();
            CHAIN_BUF.with(|b| *b.borrow_mut() = raw);
            set_result(chain_summary_json(&chain, len))
        }
        Err(e) => set_result(format!("{{\"valid\":false,\"error\":{}}}", json_escape(&e.to_string()))),
    }
}


// ============================================================================
// Pure-Rust PDF Extraction, Multimodal VLM (`mmproj`) & `.tchain` RAG Vaults (v0.17.0)
// ============================================================================

/// Extract plain text from raw `.pdf` bytes inside WASM (`0` external crates).
#[no_mangle]
pub unsafe extern "C" fn wasm_extract_pdf_text(ptr: *const u8, len: usize) -> usize {
    let slice = std::slice::from_raw_parts(ptr, len);
    match extract_pdf_text(slice) {
        Ok(text) => set_result(format!("{{\"ok\":true,\"text\":{}}}", json_escape(&text))),
        Err(e) => set_result(format!("{{\"ok\":false,\"error\":{}}}", json_escape(&e))),
    }
}

/// Load a GGUF `mmproj` vision encoder (`SmolVLM-256M/500M`, etc.) inside WASM.
#[no_mangle]
pub unsafe extern "C" fn wasm_vision_load_mmproj(ptr: *const u8, len: usize) -> usize {
    let slice = std::slice::from_raw_parts(ptr, len);
    match GgufFile::parse(slice).and_then(|g| ClipVisionModel::from_gguf(&g)) {
        Ok(vm) => {
            let info = format!(
                "{{\"ok\":true,\"name\":{},\"image_size\":{},\"patch_size\":{},\"layers\":{},\"d_model\":{},\"proj_dim\":{},\"scale_factor\":{}}}",
                json_escape(&vm.cfg.name),
                vm.cfg.image_size,
                vm.cfg.patch_size,
                vm.cfg.n_layers,
                vm.cfg.d_model,
                vm.cfg.projection_dim,
                vm.cfg.scale_factor,
            );
            VISION_MODEL.with(|c| *c.borrow_mut() = Some(vm));
            set_result(info)
        }
        Err(e) => set_result(format!("{{\"ok\":false,\"error\":{}}}", json_escape(&e.to_string()))),
    }
}

#[no_mangle]
pub extern "C" fn wasm_vision_unload() {
    VISION_MODEL.with(|c| *c.borrow_mut() = None);
}

/// Encode raw RGB bytes (`w * h * 3`) using the loaded `mmproj` encoder into `GPU_F32_BUF`.
#[no_mangle]
pub unsafe extern "C" fn wasm_vision_encode_rgb(rgb_ptr: *const u8, w: usize, h: usize) -> usize {
    let rgb = std::slice::from_raw_parts(rgb_ptr, w * h * 3).to_vec();
    let img = match RgbImage::from_rgb_bytes(w, h, rgb) {
        Ok(im) => im,
        Err(e) => return set_result(format!("{{\"error\":{}}}", json_escape(&e))),
    };
    VISION_MODEL.with(|cell| {
        let guard = cell.borrow();
        let Some(vm) = guard.as_ref() else {
            return set_result(r#"{"error":"no mmproj vision encoder loaded"}"#.into());
        };
        let pool = TmacPool::new(1);
        let (embs, n_toks, dim) = vm.encode_image(&img, &pool);
        GPU_F32_BUF.with(|fb| *fb.borrow_mut() = embs);
        set_result(format!("{{\"ok\":true,\"n_tokens\":{n_toks},\"dim\":{dim}}}"))
    })
}

/// Format SmolVLM single-image `(prefix_ids, suffix_ids)` using the active tokenizer.
#[no_mangle]
pub unsafe extern "C" fn wasm_vision_format_prompt(q_ptr: *const u8, q_len: usize) -> usize {
    let q = String::from_utf8_lossy(std::slice::from_raw_parts(q_ptr, q_len));
    match with_active_tokenizer(|tok| format_smolvlm_image_prompt(tok, &q)) {
        Some((pre, suf)) => {
            let p_str: Vec<String> = pre.iter().map(|x| x.to_string()).collect();
            let s_str: Vec<String> = suf.iter().map(|x| x.to_string()).collect();
            set_result(format!("{{\"prefix\":[{}],\"suffix\":[{}]}}", p_str.join(","), s_str.join(",")))
        }
        None => set_result(r#"{"error":"no tokenizer loaded"}"#.into()),
    }
}

/// Begin streaming multimodal chat on WASM `simd128` fallback using visual embeddings in `GPU_F32_BUF`.
#[no_mangle]
pub unsafe extern "C" fn wasm_chat_begin_multimodal(
    prefix_ptr: *const u32,
    prefix_len: usize,
    n_img: usize,
    suffix_ptr: *const u32,
    suffix_len: usize,
    max_tokens: usize,
    temperature: f32,
    seed: u32,
) -> usize {
    let prefix = std::slice::from_raw_parts(prefix_ptr, prefix_len);
    let suffix = std::slice::from_raw_parts(suffix_ptr, suffix_len);
    let img_embs = GPU_F32_BUF.with(|b| b.borrow().clone());
    MODEL_STATE.with(|cell| {
        let mut guard = cell.borrow_mut();
        let Some(st) = guard.as_mut() else {
            return set_result(r#"{"error":"no GGUF model loaded"}"#.into());
        };
        st.cache.clear();
        if !prefix.is_empty() {
            st.model.forward_batch_pooled(prefix, 0, &mut st.cache, &mut st.scratch, &st.pool, false);
        }
        if n_img > 0 {
            st.model.forward_embeddings_prefill(&img_embs, n_img, &mut st.cache, &mut st.scratch, &st.pool, false);
        }
        let suf_base = st.cache.tokens.len();
        let mut off = 0usize;
        while off < suffix.len() {
            let chunk = (suffix.len() - off).min(16);
            let is_last = off + chunk == suffix.len();
            st.model.forward_batch_pooled(
                &suffix[off..off + chunk],
                suf_base + off,
                &mut st.cache,
                &mut st.scratch,
                &st.pool,
                is_last,
            );
            off += chunk;
        }
        let sampler = SamplerConfig {
            temperature: temperature.max(0.0),
            top_k: 40,
            top_p: 0.9,
            repeat_penalty: 1.08,
            seed: (seed as u64).max(1),
        };
        let mut rng = sampler.seed;
        let recent = suffix.to_vec();
        let first_tok = sample_token(&st.scratch.logits, &recent, &sampler, &mut rng);
        let done = st.model.tokenizer.is_stop_token(first_tok);
        let total = prefix.len() + n_img + suffix.len();
        st.stream = Some(StreamState {
            pos: total,
            pending_tok: first_tok,
            recent,
            sampler,
            rng,
            generated: 0,
            max_tokens: max_tokens.clamp(1, 512),
            done,
        });
        set_result(format!(
            "{{\"prompt_tokens\":{total},\"kv_reused\":0,\"new_prefill\":{total},\"kv_bytes\":{},\"done\":{done}}}",
            st.cache.byte_size()
        ))
    })
}

/// Save a Browser Tab 1 RAG index (chunks + GPU/WASM dense vectors) into a signed `.tchain` `RAG_VAULT`!
#[no_mangle]
pub unsafe extern "C" fn wasm_chain_save_rag_vault(json_ptr: *const u8, json_len: usize) -> usize {
    let raw_str = String::from_utf8_lossy(std::slice::from_raw_parts(json_ptr, json_len));
    let val = match parse_json(&raw_str) {
        Ok(v) => v,
        Err(e) => return set_result(format!("{{\"valid\":false,\"error\":{}}}", json_escape(&e))),
    };
    let vault_id = val.get("vault_id").and_then(|v| v.as_str()).unwrap_or("browser-rag-vault");
    let model_id = val.get("model_id").and_then(|v| v.as_str()).unwrap_or("browser-model");
    let dim = val.get("dim").and_then(|v| v.as_f64()).unwrap_or(0.0) as usize;
    let mut chunks = Vec::new();
    if let Some(arr) = val.get("chunks").and_then(|v| v.as_array()) {
        for item in arr {
            let source = item.get("source").and_then(|v| v.as_str()).unwrap_or("doc").to_string();
            let start_line = item.get("start_line").and_then(|v| v.as_f64()).unwrap_or(1.0) as usize;
            let end_line = item.get("end_line").and_then(|v| v.as_f64()).unwrap_or(1.0) as usize;
            let text = item.get("text").and_then(|v| v.as_str()).unwrap_or("").to_string();
            let mut embedding = Vec::new();
            if let Some(va) = item.get("vec").and_then(|v| v.as_array()) {
                for n in va {
                    embedding.push(n.as_f64().unwrap_or(0.0) as f32);
                }
            }
            chunks.push(VaultChunk { source, start_line, end_line, text, embedding });
        }
    }
    let existing = CHAIN_BUF.with(|b| b.borrow().clone());
    let mut chain = if existing.is_empty() {
        ModelChain::new(4, "bitnet-tryte browser knowledge vault")
    } else {
        ModelChain::from_bytes(&existing).unwrap_or_else(|_| ModelChain::new(4, "bitnet-tryte browser knowledge vault"))
    };
    let kp = Ed25519Keypair::from_seed([0x5Au8; 32]);
    let _info = chain.embed_rag_vault_signed(vault_id, model_id, dim, &chunks, Some(&kp));
    let out_bytes = chain.to_bytes();
    let len = out_bytes.len();
    CHAIN_BUF.with(|b| *b.borrow_mut() = out_bytes);
    set_result(chain_summary_json(&chain, len))
}

/// Verify and extract a `.tchain` `RAG_VAULT` knowledge base directly into Browser Tab 1!
#[no_mangle]
pub unsafe extern "C" fn wasm_chain_load_rag_vault(ptr: *const u8, len: usize) -> usize {
    let slice = std::slice::from_raw_parts(ptr, len);
    match ModelChain::from_bytes(slice).and_then(|c| c.extract_rag_vault(None).map(|v| (c, v))) {
        Ok((_chain, (info, chunks))) => {
            CHAIN_BUF.with(|b| *b.borrow_mut() = slice.to_vec());
            let chunks_json: Vec<String> = chunks
                .iter()
                .map(|c| {
                    let vstr: Vec<String> = c.embedding.iter().map(|f| format!("{f:.5}")).collect();
                    format!(
                        "{{\"source\":{},\"start_line\":{},\"end_line\":{},\"text\":{},\"vec\":[{}]}}",
                        json_escape(&c.source),
                        c.start_line,
                        c.end_line,
                        json_escape(&c.text),
                        vstr.join(","),
                    )
                })
                .collect();
            set_result(format!(
                "{{\"valid\":true,\"block_height\":{},\"vault_id\":{},\"model_id\":{},\"dim\":{},\"chunk_count\":{},\"signed\":{},\"chunks\":[{}]}}",
                info.block_height,
                json_escape(&info.vault_id),
                json_escape(&info.model_id),
                info.embed_dim,
                info.chunk_count,
                info.signature.is_some(),
                chunks_json.join(","),
            ))
        }
        Err(e) => set_result(format!("{{\"valid\":false,\"error\":{}}}", json_escape(&e.to_string()))),
    }
}

/// Load a `whisper.cpp` GGML audio model (`ggml-tiny.en-q8_0.bin`) into WASM memory for 100% local Voice STT.
#[no_mangle]
pub unsafe extern "C" fn wasm_whisper_load(ptr: *const u8, len: usize) -> usize {
    let slice = std::slice::from_raw_parts(ptr, len);
    match WhisperModel::from_bytes(slice) {
        Ok(w) => {
            let meta = format!(
                "{{\"loaded\":true,\"audio_state\":{},\"audio_layers\":{},\"text_layers\":{},\"mels\":{},\"vocab\":{}}}",
                w.hp.n_audio_state,
                w.hp.n_audio_layer,
                w.hp.n_text_layer,
                w.hp.n_mels,
                w.hp.n_vocab,
            );
            WHISPER_MODEL.with(|cell| *cell.borrow_mut() = Some(w));
            set_result(meta)
        }
        Err(e) => set_result(format!("{{\"loaded\":false,\"error\":{}}}", json_escape(&e.to_string()))),
    }
}

/// Transcribe mono 16 kHz f32 PCM samples (`ptr` points to `n_samples` `f32` values in `[-1, 1]`).
#[no_mangle]
pub unsafe extern "C" fn wasm_whisper_transcribe_pcm16k(ptr: *const f32, n_samples: usize) -> usize {
    let pcm = std::slice::from_raw_parts(ptr, n_samples);
    WHISPER_MODEL.with(|cell| {
        let guard = cell.borrow();
        let Some(w) = guard.as_ref() else {
            return set_result(r#"{"error":"no Whisper model loaded"}"#.into());
        };
        let pool = TmacPool::new(1);
        let res = w.transcribe_pcm_16k(pcm, &pool);
        set_result(format!(
            "{{\"text\":{},\"audio_sec\":{:.3},\"tokens\":{}}}",
            json_escape(&res.text),
            res.audio_sec,
            res.tokens.len(),
        ))
    })
}

/// Transcribe a raw `.wav` file byte buffer (16-bit/8-bit PCM or 32-bit float, mono/stereo, any sample rate).
#[no_mangle]
pub unsafe extern "C" fn wasm_whisper_transcribe_wav(ptr: *const u8, len: usize) -> usize {
    let wav = std::slice::from_raw_parts(ptr, len);
    WHISPER_MODEL.with(|cell| {
        let guard = cell.borrow();
        let Some(w) = guard.as_ref() else {
            return set_result(r#"{"error":"no Whisper model loaded"}"#.into());
        };
        let pool = TmacPool::new(1);
        match w.transcribe_wav_bytes(wav, &pool) {
            Ok(res) => set_result(format!(
                "{{\"text\":{},\"audio_sec\":{:.3},\"tokens\":{}}}",
                json_escape(&res.text),
                res.audio_sec,
                res.tokens.len(),
            )),
            Err(e) => set_result(format!("{{\"error\":{}}}", json_escape(&e))),
        }
    })
}

/// Report active SigLIP vision encoder metadata (for WebGPU / WASM multimodal status).
#[no_mangle]
pub extern "C" fn wasm_vision_status() -> usize {
    VISION_MODEL.with(|cell| {
        let guard = cell.borrow();
        if let Some(v) = guard.as_ref() {
            let grid = v.cfg.image_size / v.cfg.patch_size.max(1);
            set_result(format!(
                "{{\"loaded\":true,\"name\":{},\"image_size\":{},\"patch_size\":{},\"grid\":{},\"layers\":{},\"d_model\":{},\"d_ff\":{},\"n_heads\":{},\"ln_eps\":{},\"use_gelu\":{},\"proj_dim\":{},\"gpu_patch_conv\":{}}}",
                json_escape(&v.cfg.name),
                v.cfg.image_size,
                v.cfg.patch_size,
                grid,
                v.cfg.n_layers,
                v.cfg.d_model,
                v.cfg.d_ff,
                v.cfg.n_heads,
                v.cfg.ln_eps,
                v.cfg.use_gelu,
                v.cfg.projection_dim,
                v.has_gpu_patch_conv(),
            ))
        } else {
            set_result(r#"{"loaded":false}"#.into())
        }
    })
}

/// Stage a SigLIP vision layer's packed `Q8_32` matrix into `GPU_U32_BUF` + `GPU_F32_BUF` for WebGPU.
#[no_mangle]
pub extern "C" fn wasm_vision_stage_layer_q8(layer_idx: usize, slot: u32) -> usize {
    VISION_MODEL.with(|cell| {
        let guard = cell.borrow();
        let Some(v) = guard.as_ref() else {
            return set_result(r#"{"error":"no vision model loaded"}"#.into());
        };
        let Some((q, s, rows, cols)) = v.export_layer_q8_32(layer_idx, slot) else {
            return set_result(r#"{"error":"invalid vision layer/slot"}"#.into());
        };
        let q_len = q.len();
        let s_len = s.len();
        GPU_U32_BUF.with(|b| *b.borrow_mut() = q);
        GPU_F32_BUF.with(|b| *b.borrow_mut() = s);
        set_result(format!("{{\"rows\":{rows},\"cols\":{cols},\"q_u32_len\":{q_len},\"s_f32_len\":{s_len}}}"))
    })
}

/// Stage a SigLIP vision layer's `f32` vector (LayerNorm weight/bias or linear bias) into `GPU_F32_BUF`.
#[no_mangle]
pub extern "C" fn wasm_vision_stage_layer_vec(layer_idx: usize, kind: u32) -> usize {
    VISION_MODEL.with(|cell| {
        let guard = cell.borrow();
        let Some(v) = guard.as_ref() else {
            return 0;
        };
        let vec = v.export_layer_vec_f32(layer_idx, kind);
        let len = vec.len();
        GPU_F32_BUF.with(|b| *b.borrow_mut() = vec);
        len
    })
}

/// Fast raw patch gather (bilinear resize + normalize -> `[n_patches * patch_in_dim]` in `GPU_F32_BUF`)
/// so WebGPU WGSL runs patch convolution + `pos_emb` + all 12 ViT layers in ONE GPU submission!
#[no_mangle]
pub unsafe extern "C" fn wasm_vision_gather_patches_rgb(rgb_ptr: *const u8, width: usize, height: usize) -> usize {
    let data = std::slice::from_raw_parts(rgb_ptr, width * height * 3).to_vec();
    let img = RgbImage { width, height, data };
    VISION_MODEL.with(|cell| {
        let guard = cell.borrow();
        let Some(v) = guard.as_ref() else {
            return set_result(r#"{"error":"no vision model loaded"}"#.into());
        };
        let (patches, n_patches, patch_in_dim) = v.gather_raw_patches(&img);
        let d = v.cfg.d_model;
        GPU_F32_BUF.with(|b| *b.borrow_mut() = patches);
        set_result(format!("{{\"ok\":true,\"n_seq\":{n_patches},\"patch_in_dim\":{patch_in_dim},\"d_model\":{d}}}"))
    })
}

/// Stage 1 of WebGPU-accelerated vision encoding: resize + patch conv + `pos_emb` -> `GPU_F32_BUF`.
#[no_mangle]
pub unsafe extern "C" fn wasm_vision_embed_patches_rgb(rgb_ptr: *const u8, width: usize, height: usize) -> usize {
    let data = std::slice::from_raw_parts(rgb_ptr, width * height * 3).to_vec();
    let img = RgbImage { width, height, data };
    VISION_MODEL.with(|cell| {
        let guard = cell.borrow();
        let Some(v) = guard.as_ref() else {
            return set_result(r#"{"error":"no vision model loaded"}"#.into());
        };
        let (x, n_seq) = v.embed_patches(&img);
        let d = v.cfg.d_model;
        GPU_F32_BUF.with(|b| *b.borrow_mut() = x);
        set_result(format!("{{\"ok\":true,\"n_seq\":{n_seq},\"d_model\":{d}}}"))
    })
}

/// Stage 3 of WebGPU-accelerated vision encoding: takes GPU-encoded `[n_seq * d_model]` f32 features,
/// runs `post_ln` + pixel-shuffle + multimodal projector -> writes visual tokens to `GPU_F32_BUF`.
#[no_mangle]
pub unsafe extern "C" fn wasm_vision_project_features(feat_ptr: *const f32, n_seq: usize, d_model: usize) -> usize {
    let slice = std::slice::from_raw_parts(feat_ptr, n_seq * d_model);
    VISION_MODEL.with(|cell| {
        let guard = cell.borrow();
        let Some(v) = guard.as_ref() else {
            return set_result(r#"{"error":"no vision model loaded"}"#.into());
        };
        let pool = TmacPool::new(1);
        let (embs, n_tok, dim) = v.project_features(slice, n_seq, &pool);
        GPU_F32_BUF.with(|b| *b.borrow_mut() = embs);
        set_result(format!("{{\"ok\":true,\"n_tokens\":{n_tok},\"dim\":{dim}}}"))
    })
}

// ============================================================================
// Streaming Layer-by-Layer WebGPU GGUF Loader (v0.21.0 — < 64 MB Peak WASM RAM)
// ============================================================================

/// Parse ONLY the GGUF v2/v3 header (`< 24 MB`), install the `BpeTokenizer` into `GPU_TOKENIZER`,
/// and return full WebGPU `meta` + exact per-tensor `[file_offset, byte_size, dtype_id, row_bytes, dims...]`
/// so JS can stream layers one-by-one into WebGPU VRAM without ever copying the whole GGUF into WASM RAM!
#[no_mangle]
pub unsafe extern "C" fn wasm_stream_open_header(hdr_ptr: *const u8, hdr_len: usize) -> usize {
    let hdr_bytes = std::slice::from_raw_parts(hdr_ptr, hdr_len);
    let gguf = match GgufFile::parse_header_only(hdr_bytes) {
        Ok(g) => g,
        Err(e) => return set_result(format!("{{\"error\":{}}}", json_escape(&e.to_string()))),
    };
    let tok = match BpeTokenizer::from_gguf(&gguf) {
        Ok(t) => t,
        Err(e) => return set_result(format!("{{\"error\":{}}}", json_escape(&e.to_string()))),
    };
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
    let Some(emb_info) = gguf.tensor_info("token_embd.weight") else {
        return set_result(r#"{"error":"missing token_embd.weight"}"#.into());
    };
    let d_model = get_u32("embedding_length").unwrap_or(emb_info.dims[0] as usize);
    let vocab_size = emb_info.dims.get(1).copied().unwrap_or(tok.vocab.len() as u64) as usize;
    let n_layers = get_u32("block_count").unwrap_or(1);
    let n_heads = get_u32("attention.head_count").unwrap_or(4);
    let n_kv_heads = get_u32("attention.head_count_kv").unwrap_or(n_heads);
    let head_dim = get_u32("attention.key_length").unwrap_or(d_model / n_heads);
    let q_dim = n_heads * head_dim;
    let d_ff = get_u32("feed_forward_length").unwrap_or(d_model * 2);
    let is_bitnet = arch.contains("bitnet");
    let has_bitnet_scales = is_bitnet && gguf.tensor_info("blk.0.attn_q.scale").is_some();
    let is_bitnet_b158 = arch == "bitnet-b1.58" || (is_bitnet && !has_bitnet_scales);
    let is_gemma = arch == "gemma" || arch == "gemma2" || arch == "gemma3";
    let rms_eps = get_f32("attention.layer_norm_rms_epsilon", if is_gemma { 1e-6 } else { 1e-5 });
    let rope_theta = get_f32(
        "rope.freq_base",
        if arch == "gemma3" { 1_000_000.0 } else if is_gemma { 10_000.0 } else { 500_000.0 },
    );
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
    let ffn_act = if is_bitnet_b158 { "relu2" } else if is_gemma { "geglu" } else { "silu" };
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
    let embed_scale = if is_gemma { (d_model as f32).sqrt() } else { get_f32("embedding_scale", 1.0) };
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
    let has_local_rope = arch == "gemma3" || gguf.metadata.contains_key(&format!("{arch}.rope.freq_base_local"));
    let local_theta = get_f32("rope.freq_base_local", 10_000.0);
    let has_untied = gguf.tensor_info("output.weight").is_some();
    let has_attn_sub = gguf.tensor_info("blk.0.attn_sub_norm.weight").is_some();
    let has_ffn_sub = gguf.tensor_info("blk.0.ffn_sub_norm.weight").is_some();
    let has_qkv_bias = gguf.tensor_info("blk.0.attn_q.bias").is_some()
        || gguf.tensor_info("blk.0.attn_k.bias").is_some()
        || gguf.tensor_info("blk.0.attn_v.bias").is_some();

    // Release any old CPU weights and install tokenizer directly for WebGPU chat!
    MODEL_STATE.with(|c| *c.borrow_mut() = None);
    GPU_TOKENIZER.with(|c| *c.borrow_mut() = Some(tok));

    let mut t_json = String::from("{");
    let mut first = true;
    for t in &gguf.tensors {
        let bsz = t.byte_size().unwrap_or(0);
        let cols = t.dims.first().copied().unwrap_or(0) as usize;
        let rbsz = t.dtype.row_byte_size(cols).unwrap_or(0);
        let d0 = t.dims.first().copied().unwrap_or(0);
        let d1 = t.dims.get(1).copied().unwrap_or(1);
        let d2 = t.dims.get(2).copied().unwrap_or(1);
        let dtype_u32: u32 = match t.dtype {
            GgmlType::F32 => 0,
            GgmlType::F16 => 1,
            GgmlType::Q4_0 => 2,
            GgmlType::Q4_1 => 3,
            GgmlType::Q5_0 => 6,
            GgmlType::Q5_1 => 7,
            GgmlType::Q8_0 => 8,
            GgmlType::Q2_K => 10,
            GgmlType::Q3_K => 11,
            GgmlType::Q4_K => 12,
            GgmlType::Q5_K => 13,
            GgmlType::Q6_K => 14,
            GgmlType::IQ4_NL => 20,
            GgmlType::BF16 => 30,
            GgmlType::TQ1_0 => 34,
            GgmlType::TQ2_0 => 35,
            GgmlType::I2_S => 36,
            GgmlType::Unknown(id) => id,
        };
        if !first {
            t_json.push(',');
        }
        first = false;
        t_json.push_str(&format!(
            "{}:[{},{},{},{},{},{},{}]",
            json_escape(&t.name),
            (gguf.data_offset as u64) + t.offset,
            bsz,
            dtype_u32,
            rbsz,
            d0,
            d1,
            d2
        ));
    }
    t_json.push('}');

    set_result(format!(
        "{{\"arch\":{},\"name\":{},\"n_layers\":{n_layers},\"d_model\":{d_model},\"n_heads\":{n_heads},\"n_kv_heads\":{n_kv_heads},\"head_dim\":{head_dim},\"rot_dim\":{rot_dim},\"q_dim\":{q_dim},\"d_ff\":{d_ff},\"vocab_size\":{vocab_size},\"rms_eps\":{rms_eps:.10e},\"use_relu2\":{is_bitnet_b158},\"ffn_act\":{},\"neox_rope\":{neox_rope},\"embed_scale\":{embed_scale:.8},\"attn_scale\":{attn_scale:.10e},\"attn_logit_softcap\":{attn_logit_softcap:.6},\"final_logit_softcap\":{final_logit_softcap:.6},\"residual_scale\":{residual_scale:.8},\"logit_scale\":{logit_scale:.8},\"sliding_window\":{sliding_window},\"n_experts\":{n_experts},\"n_experts_used\":{n_experts_used},\"expert_weights_scale\":{expert_weights_scale:.8},\"expert_weights_norm\":{expert_weights_norm},\"no_rope_layer_step\":{no_rope_layer_step},\"rope_theta\":{rope_theta:.8},\"rope_scale_linear\":{rope_scale_linear:.8},\"local_theta\":{local_theta:.8},\"has_local_rope\":{has_local_rope},\"has_untied_lm_head\":{has_untied},\"has_attn_sub_norm\":{has_attn_sub},\"has_ffn_sub_norm\":{has_ffn_sub},\"has_qkv_bias\":{has_qkv_bias},\"data_offset\":{},\"n_tensors\":{},\"tensors\":{t_json}}}",
        json_escape(&arch),
        json_escape(&model_name),
        json_escape(ffn_act),
        gguf.data_offset,
        gguf.tensors.len(),
    ))
}

/// Compute RoPE `inv_freqs` into `GPU_F32_BUF` (optionally applying `rope_freqs.weight` raw slice).
#[no_mangle]
pub unsafe extern "C" fn wasm_stream_stage_rope_freqs(
    head_dim: usize,
    rot_dim: usize,
    theta: f32,
    scale_linear: f32,
    freqs_ptr: *const u8,
    freqs_len: usize,
    freqs_dtype: u32,
) -> usize {
    let opt_freqs = if !freqs_ptr.is_null() && freqs_len > 0 {
        let raw = std::slice::from_raw_parts(freqs_ptr, freqs_len);
        let n = rot_dim.min(head_dim) / 2;
        GgufFile::dequantize_raw_f32(raw, GgmlType::from_u32(freqs_dtype), n).ok()
    } else {
        None
    };
    let rc = RopeCache::new(head_dim, rot_dim, theta, opt_freqs.as_deref(), scale_linear, 1);
    GPU_F32_BUF.with(|b| {
        let mut v = b.borrow_mut();
        v.clear();
        v.extend_from_slice(rc.inv_freqs());
        v.len()
    })
}

/// Decode any 1D GGUF tensor slice into `GPU_F32_BUF`, returning its element count.
#[no_mangle]
pub unsafe extern "C" fn wasm_stream_stage_vec_f32(
    dtype_id: u32,
    n_elems: usize,
    data_ptr: *const u8,
    data_len: usize,
) -> usize {
    let raw = std::slice::from_raw_parts(data_ptr, data_len);
    match GgufFile::dequantize_raw_f32(raw, GgmlType::from_u32(dtype_id), n_elems) {
        Ok(vec) => {
            let len = vec.len();
            GPU_F32_BUF.with(|b| *b.borrow_mut() = vec);
            len
        }
        Err(_) => 0,
    }
}

/// Convert a single 2D raw tensor (or row chunk) directly into GPU `Q4_32` (`quant_q4 != 0`) or `Q8_32`
/// inside `GPU_U32_BUF`/`GPU_F32_BUF`, applying optional scalar `post_scale`, with zero full-model RAM!
#[no_mangle]
pub unsafe extern "C" fn wasm_stream_stage_matrix_raw(
    dtype_id: u32,
    rows: usize,
    cols: usize,
    data_ptr: *const u8,
    data_len: usize,
    quant_q4: u32,
    post_scale: f32,
) -> usize {
    let raw = std::slice::from_raw_parts(data_ptr, data_len);
    let dtype = GgmlType::from_u32(dtype_id);
    let mut tmp_qs = Vec::new();
    let mut tmp_sc = Vec::new();
    let (nr, cp) = match crate::tmac::export_raw_tensor_to_q8_32(
        raw, dtype, rows, cols, post_scale, &mut tmp_qs, &mut tmp_sc,
    ) {
        Ok(v) => v,
        Err(e) => return set_result(format!("{{\"error\":{}}}", json_escape(&e.to_string()))),
    };
    let (qs_len, sc_len) = GPU_U32_BUF.with(|ub| {
        GPU_F32_BUF.with(|fb| {
            let mut qs = ub.borrow_mut();
            let mut sc = fb.borrow_mut();
            if quant_q4 != 0 {
                crate::tmac::convert_q8_32_to_q4_32(&tmp_qs, &tmp_sc, &mut qs, &mut sc);
            } else {
                *qs = tmp_qs;
                *sc = tmp_sc;
            }
            (qs.len(), sc.len())
        })
    });
    set_result(format!(
        "{{\"rows\":{nr},\"cols\":{cp},\"qs_words\":{qs_len},\"scales_len\":{sc_len}}}"
    ))
}

// ---------------------------------------------------------------------------
// Multi-Core SharedArrayBuffer + Atomics WASM Shard Engine (v0.22.0)
// ---------------------------------------------------------------------------
// Each worker in the browser pool loads ONLY its disjoint row slice [r0..r1)
// of each matrix into Q8_32 (1x total RAM across all N workers, zero duplication)
// and runs WASM simd128 i8x16->i32x4_dot_i16x8 matvecs on demand.

struct WasmShardMatrix {
    rows: usize,
    cols_pad: usize,
    qs: Vec<i8>,
    scales: Vec<f32>,
}

thread_local! {
    static SHARD_MATS: RefCell<Vec<Option<WasmShardMatrix>>> = const { RefCell::new(Vec::new()) };
    static SHARD_XQ: RefCell<Vec<i8>> = const { RefCell::new(Vec::new()) };
    static SHARD_XS: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

#[inline]
fn quantize_x_q8_32(x: &[f32], cols_pad: usize, xq: &mut Vec<i8>, xs: &mut Vec<f32>) {
    let n_groups = cols_pad / 32;
    xq.resize(cols_pad, 0);
    xs.resize(n_groups, 0.0);
    for g in 0..n_groups {
        let base = g * 32;
        let mut amax = 0.0f32;
        for i in 0..32 {
            let v = if base + i < x.len() { x[base + i].abs() } else { 0.0 };
            if v > amax {
                amax = v;
            }
        }
        let scale = amax / 127.0;
        xs[g] = scale;
        let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        for i in 0..32 {
            let v = if base + i < x.len() { x[base + i] } else { 0.0 };
            xq[base + i] = (v * inv).round().clamp(-127.0, 127.0) as i8;
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
unsafe fn dot_i8x32_simd(w_ptr: *const i8, x_ptr: *const i8) -> i32 {
    use core::arch::wasm32::*;
    let w0 = v128_load(w_ptr as *const v128);
    let x0 = v128_load(x_ptr as *const v128);
    let w1 = v128_load(w_ptr.add(16) as *const v128);
    let x1 = v128_load(x_ptr.add(16) as *const v128);

    let p0 = i32x4_dot_i16x8(i16x8_extend_low_i8x16(w0), i16x8_extend_low_i8x16(x0));
    let p1 = i32x4_dot_i16x8(i16x8_extend_high_i8x16(w0), i16x8_extend_high_i8x16(x0));
    let p2 = i32x4_dot_i16x8(i16x8_extend_low_i8x16(w1), i16x8_extend_low_i8x16(x1));
    let p3 = i32x4_dot_i16x8(i16x8_extend_high_i8x16(w1), i16x8_extend_high_i8x16(x1));

    let s = i32x4_add(i32x4_add(p0, p1), i32x4_add(p2, p3));
    i32x4_extract_lane::<0>(s)
        + i32x4_extract_lane::<1>(s)
        + i32x4_extract_lane::<2>(s)
        + i32x4_extract_lane::<3>(s)
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline]
unsafe fn dot_i8x32_simd(w_ptr: *const i8, x_ptr: *const i8) -> i32 {
    let mut sum = 0i32;
    for i in 0..32 {
        sum += (*w_ptr.add(i) as i32) * (*x_ptr.add(i) as i32);
    }
    sum
}

fn shard_matvec_q8_32(mat: &WasmShardMatrix, x: &[f32], y: &mut [f32]) {
    let n_groups = mat.cols_pad / 32;
    SHARD_XQ.with(|xq_cell| {
        SHARD_XS.with(|xs_cell| {
            let mut xq = xq_cell.borrow_mut();
            let mut xs = xs_cell.borrow_mut();
            quantize_x_q8_32(x, mat.cols_pad, &mut xq, &mut xs);
            let xq_ptr = xq.as_ptr();
            let qs_ptr = mat.qs.as_ptr();
            for r in 0..mat.rows {
                let row_q_off = r * mat.cols_pad;
                let row_s_off = r * n_groups;
                let mut acc = 0.0f32;
                for g in 0..n_groups {
                    let dot = unsafe {
                        dot_i8x32_simd(qs_ptr.add(row_q_off + g * 32), xq_ptr.add(g * 32))
                    };
                    acc += (dot as f32) * mat.scales[row_s_off + g] * xs[g];
                }
                y[r] = acc;
            }
        });
    });
}

#[no_mangle]
pub extern "C" fn wasm_shard_reset() {
    SHARD_MATS.with(|c| c.borrow_mut().clear());
}

/// Stage a raw GGUF row slice directly into worker slot `slot_id` in packed `Q8_32`.
/// Returns total payload bytes stored (0 on error).
#[no_mangle]
pub unsafe extern "C" fn wasm_shard_load_raw(
    slot_id: usize,
    dtype_id: u32,
    rows: usize,
    cols: usize,
    data_ptr: *const u8,
    data_len: usize,
    post_scale: f32,
) -> usize {
    let raw = std::slice::from_raw_parts(data_ptr, data_len);
    let dtype = GgmlType::from_u32(dtype_id);
    let mut tmp_qs = Vec::new();
    let mut tmp_sc = Vec::new();
    let (nr, cp) = match crate::tmac::export_raw_tensor_to_q8_32(
        raw, dtype, rows, cols, post_scale, &mut tmp_qs, &mut tmp_sc,
    ) {
        Ok(v) => v,
        Err(_) => return 0,
    };
    let mut qs_i8 = Vec::with_capacity(tmp_qs.len() * 4);
    for w in tmp_qs {
        let b = w.to_le_bytes();
        qs_i8.push(b[0] as i8);
        qs_i8.push(b[1] as i8);
        qs_i8.push(b[2] as i8);
        qs_i8.push(b[3] as i8);
    }
    let bytes = qs_i8.len() + tmp_sc.len() * 4;
    SHARD_MATS.with(|c| {
        let mut mats = c.borrow_mut();
        if slot_id >= mats.len() {
            mats.resize_with(slot_id + 1, || None);
        }
        mats[slot_id] = Some(WasmShardMatrix {
            rows: nr,
            cols_pad: cp,
            qs: qs_i8,
            scales: tmp_sc,
        });
    });
    bytes
}

/// Run WASM `simd128` Q8_32 matvec on worker slot `slot_id`: `y[0..rows] = W_shard * x[0..x_len]`.
#[no_mangle]
pub unsafe extern "C" fn wasm_shard_matvec(
    slot_id: usize,
    x_ptr: *const f32,
    x_len: usize,
    y_ptr: *mut f32,
) -> usize {
    let x = std::slice::from_raw_parts(x_ptr, x_len);
    SHARD_MATS.with(|c| {
        let mats = c.borrow();
        let mat = match mats.get(slot_id).and_then(|o| o.as_ref()) {
            Some(m) => m,
            None => return 0,
        };
        let y = std::slice::from_raw_parts_mut(y_ptr, mat.rows);
        shard_matvec_q8_32(mat, x, y);
        mat.rows
    })
}

/// Fused Multi-Matrix WASM `simd128` Q8_32 matvec (`v0.23.0`): quantizes `x` ONCE and executes
/// up to 3 sharded projections (`Q+K+V` or `Gate+Up`) back-to-back in a single worker dispatch,
/// cutting SharedArrayBuffer `Atomics` barriers from 7 -> 4 per layer!
#[no_mangle]
pub unsafe extern "C" fn wasm_shard_matvec_multi(
    count: usize,
    s0: usize,
    s1: usize,
    s2: usize,
    x_ptr: *const f32,
    x_len: usize,
    y0_ptr: *mut f32,
    y1_ptr: *mut f32,
    y2_ptr: *mut f32,
) -> usize {
    let x = std::slice::from_raw_parts(x_ptr, x_len);
    let slots = [s0, s1, s2];
    let yptrs = [y0_ptr, y1_ptr, y2_ptr];
    let n = count.min(3);
    if n == 0 {
        return 0;
    }
    SHARD_MATS.with(|c| {
        let mats = c.borrow();
        let first = match mats.get(slots[0]).and_then(|o| o.as_ref()) {
            Some(m) => m,
            None => return 0,
        };
        let cols_pad = first.cols_pad;
        let n_groups = cols_pad / 32;
        SHARD_XQ.with(|xq_cell| {
            SHARD_XS.with(|xs_cell| {
                let mut xq = xq_cell.borrow_mut();
                let mut xs = xs_cell.borrow_mut();
                quantize_x_q8_32(x, cols_pad, &mut xq, &mut xs);
                let xq_ptr = xq.as_ptr();
                let mut total_rows = 0usize;
                for idx in 0..n {
                    let Some(mat) = mats.get(slots[idx]).and_then(|o| o.as_ref()) else {
                        continue;
                    };
                    if mat.rows == 0 || yptrs[idx].is_null() {
                        continue;
                    }
                    let y = std::slice::from_raw_parts_mut(yptrs[idx], mat.rows);
                    let qs_ptr = mat.qs.as_ptr();
                    for r in 0..mat.rows {
                        let row_q_off = r * mat.cols_pad;
                        let row_s_off = r * n_groups;
                        let mut acc = 0.0f32;
                        for g in 0..n_groups {
                            let dot = dot_i8x32_simd(
                                qs_ptr.add(row_q_off + g * 32),
                                xq_ptr.add(g * 32),
                            );
                            acc += (dot as f32) * mat.scales[row_s_off + g] * xs[g];
                        }
                        y[r] = acc;
                    }
                    total_rows += mat.rows;
                }
                total_rows
            })
        })
    })
}

/// Dequantize a single local row from a sharded Q8_32 embedding slot into `out_ptr[0..out_len]`.
#[no_mangle]
pub unsafe extern "C" fn wasm_shard_dequant_row(
    slot_id: usize,
    local_row: usize,
    out_ptr: *mut f32,
    out_len: usize,
) -> usize {
    SHARD_MATS.with(|c| {
        let mats = c.borrow();
        let mat = match mats.get(slot_id).and_then(|o| o.as_ref()) {
            Some(m) => m,
            None => return 0,
        };
        if local_row >= mat.rows {
            return 0;
        }
        let n_groups = mat.cols_pad / 32;
        let out = std::slice::from_raw_parts_mut(out_ptr, out_len.min(mat.cols_pad));
        let row_q = local_row * mat.cols_pad;
        let row_s = local_row * n_groups;
        for (i, dst) in out.iter_mut().enumerate() {
            *dst = (mat.qs[row_q + i] as f32) * mat.scales[row_s + (i >> 5)];
        }
        out.len()
    })
}

thread_local! {
    static TTS_WAV_BUF: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// Zero-crate pure-Rust Formant TTS inside Browser WASM (`v0.23.0`).
/// Synthesizes `text_ptr[0..text_len]` with voice `voice_ptr[0..voice_len]` at `speed`
/// into an internal 22,050 Hz PCM16 WAV buffer (read via `wasm_tts_wav_ptr`/`wasm_tts_wav_len`).
#[no_mangle]
pub unsafe extern "C" fn wasm_tts_synthesize(
    text_ptr: *const u8,
    text_len: usize,
    voice_ptr: *const u8,
    voice_len: usize,
    speed: f32,
) -> usize {
    let text = std::str::from_utf8(std::slice::from_raw_parts(text_ptr, text_len)).unwrap_or("");
    let voice = if !voice_ptr.is_null() && voice_len > 0 {
        std::str::from_utf8(std::slice::from_raw_parts(voice_ptr, voice_len)).unwrap_or("alloy")
    } else {
        "alloy"
    };
    let (wav, st) = crate::tts::synthesize_wav(text, voice, speed);
    let n_bytes = wav.len();
    TTS_WAV_BUF.with(|b| *b.borrow_mut() = wav);
    set_result(format!(
        "{{\"bytes\":{n_bytes},\"sample_rate\":{},\"samples\":{},\"duration_s\":{:.3},\"phonemes\":{},\"voice\":{}}}",
        st.sample_rate,
        st.samples,
        st.duration_s,
        st.phonemes,
        json_escape(&st.voice),
    ))
}

#[no_mangle]
pub extern "C" fn wasm_tts_wav_ptr() -> *const u8 {
    TTS_WAV_BUF.with(|b| b.borrow().as_ptr())
}

#[no_mangle]
pub extern "C" fn wasm_tts_wav_len() -> usize {
    TTS_WAV_BUF.with(|b| b.borrow().len())
}

/// Sign a browser hardware benchmark summary into a real RFC 8032 Ed25519 + SHA-256 `.tchain`
/// receipt ledger (stored in `CHAIN_BUF` for download/Tab 4 audit) and verify the signature live!
#[no_mangle]
pub unsafe extern "C" fn wasm_sign_benchmark_tchain(ptr: *const u8, len: usize) -> usize {
    let summary = if !ptr.is_null() && len > 0 {
        std::str::from_utf8(std::slice::from_raw_parts(ptr, len)).unwrap_or("hw-bench")
    } else {
        "hw-bench"
    };
    let seed = crate::chain::sha256(format!("bitnet-tryte-hw-bench:{}", summary).as_bytes());
    let kp = Ed25519Keypair::from_seed(seed);
    let sig = kp.sign(summary.as_bytes());
    let verified = crate::ed25519::verify_signature(&kp.public_key, summary.as_bytes(), &sig);
    let mut chain = ModelChain::new(4, "bitnet-tryte 10s browser hardware benchmark");
    let merkle = format!("external:hwbench:{}", crate::chain::hex_encode(&crate::chain::sha256(summary.as_bytes())));
    let rcpt = chain.record_inference_receipt_signed(
        "hw-bench-10s",
        &merkle,
        "10s-webgpu-wasm-ed25519-benchmark",
        summary,
        42,
        0.0,
        1,
        1,
        Some(&kp),
    );
    let rep = chain.verify();
    let raw = chain.to_bytes();
    let n_bytes = raw.len();
    CHAIN_BUF.with(|b| *b.borrow_mut() = raw);
    set_result(format!(
        "{{\"valid\":{},\"ed25519_verified\":{verified},\"block_height\":{},\"block_hash\":{},\"output_sha256\":{},\"pubkey\":{},\"signature\":{},\"chain_bytes\":{n_bytes}}}",
        rep.valid,
        rcpt.block_height,
        json_escape(&rcpt.block_hash),
        json_escape(&rcpt.output_sha256),
        json_escape(&kp.public_hex()),
        json_escape(&crate::chain::hex_encode(&sig)),
    ))
}

#[cfg(test)]
mod shard_tests {
    use super::*;

    #[test]
    fn wasm_shard_q8_32_matvec_matches_f32_exact() {
        let rows = 8usize;
        let cols = 64usize;
        let mut w_f32 = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                w_f32[r * cols + c] = (((r * 17 + c * 13) % 23) as f32 - 11.0) * 0.05;
            }
        }
        let mut raw = Vec::with_capacity(w_f32.len() * 4);
        for &v in &w_f32 {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let x: Vec<f32> = (0..cols).map(|c| ((c % 11) as f32 - 5.0) * 0.1).collect();
        wasm_shard_reset();
        let bytes = unsafe {
            wasm_shard_load_raw(0, GgmlType::F32 as u32, rows, cols, raw.as_ptr(), raw.len(), 1.0)
        };
        assert!(bytes > 0);
        let mut y = vec![0.0f32; rows];
        let n = unsafe { wasm_shard_matvec(0, x.as_ptr(), x.len(), y.as_mut_ptr()) };
        assert_eq!(n, rows);
        for r in 0..rows {
            let mut ref_v = 0.0f32;
            for c in 0..cols {
                ref_v += w_f32[r * cols + c] * x[c];
            }
            assert!((y[r] - ref_v).abs() < 0.05, "row {r}: got {}, ref {}", y[r], ref_v);
        }
    }
}
