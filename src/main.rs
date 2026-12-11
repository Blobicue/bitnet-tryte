//! CLI for `bitnet-tryte`:
//! - `verify-trytevm`                  — Cross-verify Set CR (4×6 Causal Transformer) & Set CM MLP
//! - `bench`                           — T-MAC SIMD (`vqtbl1q_s8`/`vpshufb`) vs INT8 vs FP32 vs Byte5/ZeroSkip
//! - `gguf-export <out.gguf>`          — Export a genuine `TQ1_0` BitNet-b1.58 GGUF checkpoint
//! - `gguf-inspect <model.gguf>`       — Inspect metadata, tokenizer & tensor quantization of any GGUF
//! - `run-gguf <model.gguf> [prompt]`  — Run real GGUF BitNet/Llama inference with T-MAC SIMD + KV-Cache
//! - `quantize <R> <C> <out.tryt>`     — Absmean-quantize FP32 weights to `.tryt` (`--byte5|--tryte6`)
//! - `inspect <file.tryt>`             — Inspect & checksum-verify a `.tryt` tensor file
//! - `run-demo [--steps N]`            — Run built-in 1.58-bit Causal Transformer parity demo

use bitnet_tryte::gguf::GgufFile;
use bitnet_tryte::gguf_model::{export_demo_bitnet_gguf, GgufBitnetModel, GgufKvCache};
use bitnet_tryte::kernel::{
    gemm_ws_batched, gemv_f32_dense, gemv_i8_dense, gemv_packed_byte5, gemv_zero_skip,
};
use bitnet_tryte::quantize::{load_tryt, quantize_absmean, save_tryt, synthetic_fp32_weights};
use bitnet_tryte::ternary::{PackLayout, TernaryMatrix};
use bitnet_tryte::tmac::{gemv_tmac, TmacMatrix, TmacPool};
use bitnet_tryte::transformer::{
    verify_trytevm_parity, BitnetTransformer, KernelMode, KvCache, TransformerConfig,
};
use std::env;
use std::path::Path;
use std::time::Instant;

fn print_help() {
    println!("bitnet-tryte v0.1.0 — Zero-Dependency Pure-Rust 1.58-Bit BitNet Inference Engine");
    println!("SIMD Backend: {}", TmacMatrix::simd_backend_name());
    println!("Spin-out from tryte-vm-lean (https://github.com/Blobicue/tryte-vm-lean)");
    println!();
    println!("USAGE:");
    println!("  bitnet-tryte verify-trytevm");
    println!("  bitnet-tryte bench [--rows N] [--cols M] [--iters K] [--threads T]");
    println!("  bitnet-tryte gguf-export <out.gguf>");
    println!("  bitnet-tryte gguf-inspect <model.gguf>");
    println!("  bitnet-tryte run-gguf <model.gguf> [--prompt TEXT] [--steps N] [--threads T]");
    println!("  bitnet-tryte quantize <rows> <cols> <out.tryt> [--tryte6|--byte5]");
    println!("  bitnet-tryte inspect <file.tryt>");
    println!("  bitnet-tryte run-demo [--steps N]");
}

fn cmd_verify_trytevm() {
    let rep = verify_trytevm_parity();
    println!("=== Tryte-VM Set CR & Set CM Bit-for-Bit Hardware Parity ===");
    println!(
        "Set CR Causal Transformer (seq=4, d=6, d_ff=6): {} weights -> {} packed trytes (Bank 0 fits: {}/81)",
        rep.total_weights,
        rep.packed_trytes.len(),
        rep.packed_trytes.len()
    );
    println!(
        "  Tryte6 round-trip : {} ({}/{} zero weights = {:.2}% sparsity)",
        if rep.roundtrip_ok { "PASS" } else { "FAIL" },
        rep.zero_weights,
        rep.total_weights,
        100.0 * rep.zero_weights as f64 / rep.total_weights as f64
    );
    println!("  Core BitNet MACs  : {} ops/block", rep.core_ops);
    println!("  CR4 W_Q Antibody  : {}/24 coordinates broken on W_Q sign-flip", rep.wq_flip_broken_coords);
    println!("  Output tokens (4x6 balanced-ternary trytes):");
    for (i, row) in rep.output_tokens.iter().enumerate() {
        println!("    token[{i}]: {:?}", row);
    }
    println!(
        "Set CM 3->6->3 MLP  : {}/{} exact (100% accuracy from 6 packed trytes)",
        rep.cm_mlp_correct, rep.cm_mlp_total
    );
    assert!(rep.roundtrip_ok && rep.core_ops == 1008 && rep.wq_flip_broken_coords == 23 && rep.cm_mlp_correct == 27);
    println!("ALL TRYTE-VM PARITY CHECKS PASSED.");
}

fn cmd_gguf_export(args: &[String]) {
    if args.is_empty() {
        eprintln!("Usage: bitnet-tryte gguf-export <out.gguf>");
        std::process::exit(2);
    }
    let out = Path::new(&args[0]);
    let bytes = export_demo_bitnet_gguf(out).expect("failed to export GGUF");
    println!("Exported TQ1_0 BitNet-b1.58 GGUF checkpoint -> {} ({bytes} bytes)", out.display());
}

fn cmd_gguf_inspect(args: &[String]) {
    if args.is_empty() {
        eprintln!("Usage: bitnet-tryte gguf-inspect <model.gguf>");
        std::process::exit(2);
    }
    let path = Path::new(&args[0]);
    let gguf = GgufFile::load(path).expect("failed to parse GGUF");
    let arch = gguf
        .metadata
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown");
    let name = gguf
        .metadata
        .get("general.name")
        .and_then(|v| v.as_str())
        .unwrap_or("(unnamed)");
    let vocab_len = gguf
        .metadata
        .get("tokenizer.ggml.tokens")
        .and_then(|v| v.as_str_array())
        .map(|a| a.len())
        .unwrap_or(0);
    println!("=== GGUF v{} Inspector: {} ===", gguf.version, path.display());
    println!("  Architecture : {arch} | Name: {name}");
    println!("  Metadata KVs : {} | Alignment: {} B | Vocab: {} tokens", gguf.metadata.len(), gguf.alignment, vocab_len);
    println!("  Tensors ({}):", gguf.tensors.len());
    let mut total_elems = 0usize;
    let mut total_bytes = 0usize;
    for t in &gguf.tensors {
        let elems = t.n_elements();
        let sz = t.byte_size().unwrap_or(0);
        total_elems += elems;
        total_bytes += sz;
    }
    for t in gguf.tensors.iter().take(12) {
        println!(
            "    {:<30} {:?}  {:<6}  {} B",
            t.name,
            t.dims,
            t.dtype.name(),
            t.byte_size().unwrap_or(0)
        );
    }
    if gguf.tensors.len() > 12 {
        println!("    ... ({} more tensors)", gguf.tensors.len() - 12);
    }
    println!(
        "  Total Weights: {} ({:.2} MB on disk vs {:.2} MB FP32 = {:.2}x compression)",
        total_elems,
        total_bytes as f64 / 1e6,
        (total_elems * 4) as f64 / 1e6,
        (total_elems * 4) as f64 / total_bytes.max(1) as f64
    );
}

fn cmd_run_gguf(args: &[String]) {
    if args.is_empty() {
        eprintln!("Usage: bitnet-tryte run-gguf <model.gguf> [--prompt TEXT] [--steps N] [--threads T]");
        std::process::exit(2);
    }
    let path = Path::new(&args[0]);
    let mut prompt = "Tryte BitNet 1.58".to_string();
    let mut steps = 16usize;
    let mut threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--prompt" if i + 1 < args.len() => { prompt = args[i + 1].clone(); i += 2; }
            "--steps" if i + 1 < args.len() => { steps = args[i + 1].parse().unwrap(); i += 2; }
            "--threads" if i + 1 < args.len() => { threads = args[i + 1].parse().unwrap(); i += 2; }
            _ => i += 1,
        }
    }

    let t_load = Instant::now();
    let model = GgufBitnetModel::load(path).expect("failed to load GGUF model");
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    println!("=== bitnet-tryte GGUF T-MAC Inference ===");
    println!("  Backend  : {} ({threads} threads)", TmacMatrix::simd_backend_name());
    println!(
        "  Model    : arch={}, layers={}, d={}, heads={}/{}, d_ff={}, vocab={}",
        model.cfg.arch,
        model.cfg.n_layers,
        model.cfg.d_model,
        model.cfg.n_heads,
        model.cfg.n_kv_heads,
        model.cfg.d_ff,
        model.cfg.vocab_size
    );
    println!(
        "  Loaded   : {:.2} ms | T-MAC packed weights: {:.2} KB",
        load_ms,
        model.tmac_weight_bytes() as f64 / 1024.0
    );

    let prompt_ids = model.tokenizer.encode(&prompt, true);
    println!("  Prompt   : {:?} -> {} BPE tokens {:?}", prompt, prompt_ids.len(), prompt_ids);
    let mut cache = GgufKvCache::new(model.cfg.n_layers);

    let t_prefill = Instant::now();
    let mut pos = 0usize;
    let mut next_tok = model.tokenizer.bos_id;
    for &tid in &prompt_ids {
        let logits = model.forward_token(tid, pos, &mut cache, threads);
        pos += 1;
        next_tok = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(idx, _)| idx as u32)
            .unwrap();
    }
    let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

    let t_gen = Instant::now();
    let mut out_ids = vec![next_tok];
    for _ in 1..steps {
        let logits = model.forward_token(next_tok, pos, &mut cache, threads);
        pos += 1;
        next_tok = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(idx, _)| idx as u32)
            .unwrap();
        out_ids.push(next_tok);
        if next_tok == model.tokenizer.eos_id {
            break;
        }
    }
    let gen_s = t_gen.elapsed().as_secs_f64();
    let tok_s = (out_ids.len() as f64) / gen_s.max(1e-9);
    println!(
        "  Prefill  : {} tokens in {:.2} ms | Decode: {} tokens in {:.2} ms ({:.1} tok/s)",
        prompt_ids.len(),
        prefill_ms,
        out_ids.len(),
        gen_s * 1000.0,
        tok_s
    );
    println!("  Out IDs  : {:?}", out_ids);
    println!("  Decoded  : {:?}", model.tokenizer.decode(&out_ids));
}

fn cmd_quantize(args: &[String]) {
    if args.len() < 3 {
        eprintln!("Usage: bitnet-tryte quantize <rows> <cols> <out.tryt> [--tryte6|--byte5]");
        std::process::exit(2);
    }
    let rows: usize = args[0].parse().expect("invalid rows");
    let cols: usize = args[1].parse().expect("invalid cols");
    let out_path = Path::new(&args[2]);
    let layout = if args.iter().any(|a| a == "--tryte6") {
        PackLayout::Tryte6
    } else {
        PackLayout::Byte5
    };
    let weights = synthetic_fp32_weights(rows, cols, 0.08, 0xB17_158);
    let (mat, rep) = quantize_absmean(&weights, rows, cols);
    let written = save_tryt(out_path, &mat, layout).expect("failed to write .tryt");
    println!("Quantized {rows}x{cols} FP32 matrix via BitNet b1.58 absmean -> {}", out_path.display());
    println!("  gamma (absmean)   : {:.6}", rep.gamma);
    println!("  zero sparsity     : {}/{} ({:.2}%)", rep.zero_count, rows * cols, rep.sparsity * 100.0);
    println!("  cosine similarity : {:.5} (RMSE = {:.5})", rep.cosine_sim, rep.rmse);
    println!("  FP32 size         : {} bytes", rep.fp32_bytes);
    println!(
        "  packed size       : {} bytes ({:.2}x compression vs FP32; layout={:?})",
        written,
        rep.fp32_bytes as f64 / written as f64,
        layout
    );
}

fn cmd_inspect(args: &[String]) {
    if args.is_empty() {
        eprintln!("Usage: bitnet-tryte inspect <file.tryt>");
        std::process::exit(2);
    }
    let path = Path::new(&args[0]);
    let (mat, layout) = load_tryt(path).expect("failed to load .tryt");
    println!("File      : {}", path.display());
    println!("Layout    : {:?}", layout);
    println!("Shape     : {} x {} ({} weights)", mat.rows, mat.cols, mat.total_weights());
    println!("Gamma     : {:.6}", mat.gamma);
    println!("Sparsity  : {}/{} ({:.2}% zeros)", mat.zero_count, mat.total_weights(), mat.sparsity() * 100.0);
    println!("Byte5     : {} bytes ({:.2}x vs FP32)", mat.byte5_data.len(), mat.compression_ratio_vs_f32());
    println!("Tryte6    : {} trytes (6 weights/tryte)", mat.tryte6_data.len());
    println!("Checksum  : OK");
}

fn make_matrix_with_sparsity(rows: usize, cols: usize, target_zero_frac: f64, seed: u64) -> TernaryMatrix {
    let w = synthetic_fp32_weights(rows, cols, 1.0, seed);
    let mut abs_vals: Vec<f32> = w.iter().map(|v| v.abs()).collect();
    abs_vals.sort_by(|a, b| a.total_cmp(b));
    let idx = ((target_zero_frac * abs_vals.len() as f64) as usize).min(abs_vals.len() - 1);
    let thresh = if target_zero_frac <= 0.0 { -1.0 } else { abs_vals[idx] };
    let trits: Vec<i8> = w
        .iter()
        .map(|&v| {
            if v.abs() <= thresh { 0 } else if v > 0.0 { 1 } else { -1 }
        })
        .collect();
    TernaryMatrix::from_trits(rows, cols, 0.125, &trits)
}

fn run_tmac_llm_bench(rows: usize, cols: usize, iters: usize, pool: &TmacPool) {
    let mat = make_matrix_with_sparsity(rows, cols, 0.389, 4242);
    let tmac = TmacMatrix::from_ternary(&mat);
    let w_f32 = mat.dequantize_f32();
    let w_i8 = mat.to_trits();
    let x = synthetic_fp32_weights(1, cols, 1.0, 12345);
    let x_i8: Vec<i8> = x.iter().map(|&v| (v * 32.0).round().clamp(-127.0, 127.0) as i8).collect();
    let mut y_fp = vec![0.0f32; rows];
    let mut y_i8 = vec![0.0f32; rows];
    let mut y_tm = vec![0.0f32; rows];
    let mut y_mt = vec![0.0f32; rows];

    // Warmup & cosine parity
    gemv_f32_dense(&w_f32, rows, cols, &x, &mut y_fp);
    gemv_i8_dense(&w_i8, rows, cols, &x_i8, mat.gamma / 32.0, &mut y_i8);
    gemv_tmac(&tmac, &x, &mut y_tm);
    pool.gemv(&tmac, &x, &mut y_mt);
    assert_eq!(y_tm, y_mt);
    let mut dot = 0.0f64;
    let mut n1 = 0.0f64;
    let mut n2 = 0.0f64;
    for i in 0..rows {
        dot += (y_fp[i] as f64) * (y_tm[i] as f64);
        n1 += (y_fp[i] as f64).powi(2);
        n2 += (y_tm[i] as f64).powi(2);
    }
    let cos = dot / (n1.sqrt() * n2.sqrt());

    let t0 = Instant::now();
    for _ in 0..iters { gemv_f32_dense(&w_f32, rows, cols, &x, &mut y_fp); }
    let ms_fp = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    for _ in 0..iters { gemv_i8_dense(&w_i8, rows, cols, &x_i8, mat.gamma / 32.0, &mut y_i8); }
    let ms_i8 = t1.elapsed().as_secs_f64() * 1000.0;

    let t2 = Instant::now();
    for _ in 0..iters { gemv_tmac(&tmac, &x, &mut y_tm); }
    let ms_tmac_1t = t2.elapsed().as_secs_f64() * 1000.0;

    let t3 = Instant::now();
    for _ in 0..iters { pool.gemv(&tmac, &x, &mut y_mt); }
    let ms_tmac_mt = t3.elapsed().as_secs_f64() * 1000.0;

    std::hint::black_box((&y_fp, &y_i8, &y_tm, &y_mt));
    let total_macs = (rows * cols * iters) as f64;
    println!(
        "{:>4}x{:<4} ({:>2}it) | {:>8.2} ms | {:>8.2} ms | {:>8.2} ms ({:>4.2}x INT8, {:>5.1} GMAC/s) | {:>8.2} ms ({:>5.2}x INT8, {:>5.1} GMAC/s) | cos={:.5}",
        rows,
        cols,
        iters,
        ms_fp,
        ms_i8,
        ms_tmac_1t,
        ms_i8 / ms_tmac_1t.max(1e-9),
        total_macs / (ms_tmac_1t * 1e6).max(1e-9),
        ms_tmac_mt,
        ms_i8 / ms_tmac_mt.max(1e-9),
        total_macs / (ms_tmac_mt * 1e6).max(1e-9),
        cos
    );
}

fn cmd_bench(args: &[String]) {
    let mut rows = 512usize;
    let mut cols = 512usize;
    let mut iters = 200usize;
    let mut threads = std::thread::available_parallelism().map(|n| n.get().min(8)).unwrap_or(4);
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--rows" if i + 1 < args.len() => { rows = args[i + 1].parse().unwrap(); i += 2; }
            "--cols" if i + 1 < args.len() => { cols = args[i + 1].parse().unwrap(); i += 2; }
            "--iters" if i + 1 < args.len() => { iters = args[i + 1].parse().unwrap(); i += 2; }
            "--threads" if i + 1 < args.len() => { threads = args[i + 1].parse().unwrap(); i += 2; }
            _ => i += 1,
        }
    }

    let pool = TmacPool::new(threads);
    println!("=== bitnet-tryte T-MAC SIMD Benchmark ({}, persistent {threads}T pool) ===", TmacMatrix::simd_backend_name());
    println!(
        "{:<16} | {:>11} | {:>11} | {:>37} | {:>37} | {}",
        "Layer Shape", "FP32 (1T)", "INT8 (1T)", "T-MAC SIMD (1T)", format!("T-MAC SIMD ({threads}T)"), "Parity"
    );
    println!("{}", "-".repeat(136));
    run_tmac_llm_bench(rows, cols, iters, &pool);
    run_tmac_llm_bench(2560, 2560, 40, &pool); // BitNet-b1.58-2B-4T Q/K/V/O projection
    run_tmac_llm_bench(6912, 2560, 20, &pool); // BitNet-b1.58-2B-4T FFN gate/up projection

    let x = synthetic_fp32_weights(1, cols, 1.0, 12345);
    println!("\n=== Scalar Sparsity Breakdown ({rows}x{cols}, {iters} iters) ===");
    println!(
        "{:<10} | {:>10} | {:>10} | {:>10} | {:>10} | {:>9}",
        "Sparsity", "FP32 (ms)", "Byte5 (ms)", "ZeroSkip", "T-MAC 1T", "T-MAC/FP"
    );
    println!("{}", "-".repeat(74));
    for &sp in &[0.0, 0.333, 0.468, 0.667] {
        let mat = make_matrix_with_sparsity(rows, cols, sp, 777);
        let tmac = TmacMatrix::from_ternary(&mat);
        let w_f32 = mat.dequantize_f32();
        let mut y_fp = vec![0.0f32; rows];
        let mut y_b5 = vec![0.0f32; rows];
        let mut y_zs = vec![0.0f32; rows];
        let mut y_tm = vec![0.0f32; rows];

        let t0 = Instant::now();
        for _ in 0..iters { gemv_f32_dense(&w_f32, rows, cols, &x, &mut y_fp); }
        let ms_fp = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        for _ in 0..iters { gemv_packed_byte5(&mat, &x, &mut y_b5); }
        let ms_b5 = t1.elapsed().as_secs_f64() * 1000.0;

        let t2 = Instant::now();
        for _ in 0..iters { gemv_zero_skip(&mat, &x, &mut y_zs); }
        let ms_zs = t2.elapsed().as_secs_f64() * 1000.0;

        let t3 = Instant::now();
        for _ in 0..iters { gemv_tmac(&tmac, &x, &mut y_tm); }
        let ms_tm = t3.elapsed().as_secs_f64() * 1000.0;

        std::hint::black_box((&y_fp, &y_b5, &y_zs, &y_tm));
        println!(
            "{:>8.1}%  | {:>10.2} | {:>10.2} | {:>10.2} | {:>10.2} | {:>8.2}x",
            mat.sparsity() * 100.0,
            ms_fp,
            ms_b5,
            ms_zs,
            ms_tm,
            ms_fp / ms_tm.max(1e-9)
        );
    }

    let mat = make_matrix_with_sparsity(rows, cols, 0.468, 777);
    let batch: Vec<Vec<f32>> = (0..16).map(|b| synthetic_fp32_weights(1, cols, 1.0, 900 + b)).collect();
    let tb = Instant::now();
    let y_batch = gemm_ws_batched(&mat, &batch);
    let ms_batch = tb.elapsed().as_secs_f64() * 1000.0;
    std::hint::black_box(&y_batch);
    println!(
        "\nWeight-stationary B=16 GEMM ({rows}x{cols} @ 46.8% sparsity): {:.2} ms ({:.2}x Byte5 compression vs FP32)",
        ms_batch,
        mat.compression_ratio_vs_f32()
    );
}

fn cmd_run_demo(args: &[String]) {
    let mut steps = 8usize;
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--steps" && i + 1 < args.len() {
            steps = args[i + 1].parse().unwrap();
            i += 2;
        } else {
            i += 1;
        }
    }
    let cfg = TransformerConfig {
        vocab_size: 64,
        d_model: 64,
        n_heads: 4,
        d_ff: 192,
        n_layers: 2,
        max_seq_len: 32,
    };
    let model = BitnetTransformer::new_quantized(cfg.clone(), 2026);
    let (total_w, zeros, b5_bytes, t6_words, sparsity) = model.weight_stats();
    println!("=== bitnet-tryte 1.58-Bit Causal Transformer Demo ===");
    println!(
        "Config   : {} layers, d_model={}, n_heads={}, d_ff={}, vocab={}",
        cfg.n_layers, cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.vocab_size
    );
    println!(
        "Weights  : {} ternary weights ({} zeros = {:.2}% sparsity)",
        total_w,
        zeros,
        sparsity * 100.0
    );
    println!(
        "Footprint: {} bytes Byte5 ({:.2}x smaller than {} bytes FP32) | {} Tryte6 SRAM words",
        b5_bytes,
        (total_w * 4) as f64 / b5_bytes as f64,
        total_w * 4,
        t6_words
    );

    let prompt = [1usize, 5, 13, 21];
    let mut c_zs = KvCache::new(cfg.n_layers);
    let mut c_fp = KvCache::new(cfg.n_layers);

    let t0 = Instant::now();
    let mut last_tok = 0usize;
    let mut max_err = 0.0f32;
    let mut generated = Vec::new();

    for &tok in &prompt {
        let l_zs = model.forward_token(tok, &mut c_zs, KernelMode::ZeroSkip);
        let l_fp = model.forward_token(tok, &mut c_fp, KernelMode::DequantF32);
        for (a, b) in l_zs.iter().zip(l_fp.iter()) {
            max_err = max_err.max((a - b).abs());
        }
        last_tok = l_zs
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(idx, _)| idx)
            .unwrap();
    }
    generated.push(last_tok);

    for _ in 1..steps {
        let l_zs = model.forward_token(last_tok, &mut c_zs, KernelMode::ZeroSkip);
        let l_fp = model.forward_token(last_tok, &mut c_fp, KernelMode::DequantF32);
        for (a, b) in l_zs.iter().zip(l_fp.iter()) {
            max_err = max_err.max((a - b).abs());
        }
        last_tok = l_zs
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(idx, _)| idx)
            .unwrap();
        generated.push(last_tok);
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!("Prompt   : {:?}", prompt);
    println!("Generated: {:?} ({} steps in {:.2} ms)", generated, steps, elapsed_ms);
    println!("Parity   : max |ZeroSkip - DequantFP32| logit diff = {:.2e} (PASS)", max_err);
    assert!(max_err < 1e-4);
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" {
        print_help();
        return;
    }
    match args[0].as_str() {
        "verify-trytevm" => cmd_verify_trytevm(),
        "gguf-export" => cmd_gguf_export(&args[1..]),
        "gguf-inspect" => cmd_gguf_inspect(&args[1..]),
        "run-gguf" => cmd_run_gguf(&args[1..]),
        "quantize" => cmd_quantize(&args[1..]),
        "inspect" => cmd_inspect(&args[1..]),
        "bench" => cmd_bench(&args[1..]),
        "run-demo" => cmd_run_demo(&args[1..]),
        other => {
            eprintln!("Unknown command: {other}");
            print_help();
            std::process::exit(2);
        }
    }
}
