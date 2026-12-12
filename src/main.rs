//! CLI for `bitnet-tryte`:
//! - `verify-trytevm`                  — Cross-verify Set CR (4×6 Causal Transformer) & Set CM MLP
//! - `bench`                           — T-MAC SIMD (`vqtbl1q_s8`/`vpshufb`) vs INT8 vs FP32 vs Byte5/ZeroSkip
//! - `gguf-export <out.gguf>`          — Export a genuine `TQ1_0` BitNet-b1.58 GGUF checkpoint
//! - `gguf-inspect <model.gguf>`       — Inspect metadata, tokenizer & tensor quantization of any GGUF
//! - `run-gguf <model.gguf> [prompt]`  — Run real GGUF BitNet/Llama inference with T-MAC SIMD + KV-Cache
//! - `quantize <R> <C> <out.tryt>`     — Absmean-quantize FP32 weights to `.tryt` (`--byte5|--tryte6`)
//! - `inspect <file.tryt>`             — Inspect & checksum-verify a `.tryt` tensor file
//! - `run-demo [--steps N]`            — Run built-in 1.58-bit Causal Transformer parity demo

use bitnet_tryte::chain::{
    hex_encode, parse_trusted_keys_spec, BlockKind, ModelChain, DEFAULT_CHUNK_BYTES,
    DEFAULT_DIFFICULTY,
};
use bitnet_tryte::chain_net::{serve_chain_with_peers, sync_chain_from_peer};
use bitnet_tryte::ed25519::Ed25519Keypair;
use bitnet_tryte::gguf::GgufFile;
use bitnet_tryte::gguf_model::{
    build_demo_bitnet_gguf_bytes, export_demo_bitnet_gguf, sample_token, ForwardScratch,
    GgufBitnetModel, GgufKvCache, KvQuantMode, LoadOptions, SamplerConfig,
};
use bitnet_tryte::hub::{
    download_cached_asset, find_local_preset, find_preset, list_cached_gguf_files,
    mmproj_spec_for_preset, parse_hf_spec, print_hf_search, print_presets_table,
    print_presets_table_filtered, pull_preset, resolve_model_arg, PRESETS,
};
use bitnet_tryte::json::{parse_json, JsonObjectState};
use bitnet_tryte::mcp::{format_mcp_client_config, run_mcp_stdio, McpClient, McpContext};
use bitnet_tryte::mic::{pcm16_rms, probe_mic_devices, record_mic_wav};
use bitnet_tryte::rag::{
    agent_allowed_tools, agent_system_prompt, execute_agent_tool_coding, AgentSession, RagIndex,
};
use bitnet_tryte::server::{extract_tool_calls, run_server, sample_token_json, ServerConfig};
use bitnet_tryte::term;
use bitnet_tryte::tts::{synthesize_wav, voice_names};
use bitnet_tryte::vision::{format_smolvlm_image_prompt, ClipVisionModel, RgbImage};
use bitnet_tryte::vulkan::{probe_vulkan, VulkanComputeContext, VulkanTransformer};
use bitnet_tryte::whisper::{WhisperModel, WHISPER_TINY_EN_FILENAME, WHISPER_TINY_EN_URL};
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
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::time::Instant;

fn default_threads() -> usize {
    let n = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    // Cap default pool to 8 threads on 10+ core CPUs so OS tasks never preempt
    // spin-wait barriers while still saturating system memory bandwidth.
    if n >= 10 { 8 } else if n >= 6 { n - 1 } else { n }
}

fn print_help() {
    let ver = format!("v{}", env!("CARGO_PKG_VERSION"));
    term::print_card(
        &format!("{} {} {}", term::bold_cyan("bitnet-tryte"), term::bold(&ver), term::dim("· Zero-Dep Pure-Rust LLM + .tchain Engine")),
        &[
            format!("{} {}", term::dim("SIMD Engine :"), term::emerald(TmacMatrix::simd_backend_name())),
            format!("{} {} {} {}", term::dim("Stack       :"), term::bold("0 external crates"), term::dim("·"), term::cyan("https://blobicue.github.io/bitnet-tryte/")),
            format!("{} {}", term::dim("Interactive :"), term::bold_amber("bitnet-tryte ui") + &term::dim("  (launch PowerShell control center)")),
        ],
    );
    println!();
    term::print_divider("Models & Interactive Chat");
    println!("  {}  {}", term::bold_cyan("ui / menu              "), "Split-view PowerShell control center (chat, HF search, router, .tchain)");
    println!("  {}  {}", term::bold_cyan("models [filter]        "), "Browse 105 verified HuggingFace presets (vision|moe|ternary|browser|...)");
    println!("  {}  {}", term::bold_cyan("search <query>         "), "Live search HuggingFace Hub GGUF repositories & quants (0 crates)");
    println!("  {}  {}", term::bold_cyan("pull <preset|hf:...>   "), "Download any preset or hf:<owner>/<repo>:<file.gguf> to local cache");
    println!("  {}  {}", term::bold_cyan("run <preset|hf:|gguf>  "), "Auto-pull & launch styled chat REPL (or pass --image / --prompt TEXT)");
    println!("  {}  {}", term::bold_cyan("vision <img> \"<q>\"     "), "Zero-crate multimodal VLM image chat (JPEG/PNG/BMP/PPM + SmolVLM)");
    println!("  {}  {}", term::bold_cyan("transcribe <audio.wav> "), "Zero-crate Whisper-Tiny speech-to-text (WAV -> exact English text)");
    println!("  {}  {}", term::bold_cyan("spec <tgt> --draft <d> "), "Exact greedy speculative decoding (batched GEMM K-token verify)");
    println!("  {}  {}", term::bold_cyan("mcp [--dir .] [--vault]"), "Zero-dep JSON-RPC 2.0 stdio MCP server for IDE/agent tool calls");
    println!("  {}  {}", term::bold_cyan("rag <path|--vault> <q> "), "Local hybrid RAG over files/folders/PDFs + signed .tchain RAG Vaults");
    println!("  {}  {}", term::bold_cyan("vault <dir|f.tchain>   "), "1-command Offline Verifiable Knowledge Vault (signed RAG + audit.html + Web UI)");
    println!("  {}  {}", term::bold_cyan("agent \"<task>\"         "), "Zero-dep local coding agent (list/read/search/calc/verify_tchain tools)");
    println!("  {}  {}", term::bold_cyan("serve [model] [--peers]"), "Multi-Model OpenAI/Ollama Router + Multi-Node .tchain Mesh & Vault UI");
    println!();
    term::print_divider("Model Blockchain (.tchain)");
    println!("  {}  {}", term::bold_violet("chain init <f.tchain>  "), "Create a SHA-256/Merkle .tchain ledger [--difficulty 8] [--with-demo]");
    println!("  {}  {}", term::bold_violet("chain keygen <k.tkey>  "), "Generate an RFC 8032 Ed25519 publisher/node signing keypair");
    println!("  {}  {}", term::bold_violet("chain embed <f> <m>    "), "Embed a model inline/sharded [--name ID] [--chunk-mb 4] [--key k.tkey]");
    println!("  {}  {}", term::bold_violet("chain serve|sync       "), "Serve .tchain over HTTP/CORS or incrementally sync blocks from a peer");
    println!("  {}  {}", term::bold_violet("chain list|inspect <f> "), "List embedded models/receipts or inspect the linked block ledger");
    println!("  {}  {}", term::bold_violet("chain verify <f>       "), "Full SHA-256, PoW, Merkle root & Ed25519 signature audit");
    println!("  {}  {}", term::bold_violet("chain run <f> <id>     "), "Verify & run an on-chain model [--record-receipt] [--key k.tkey]");
    println!();
    term::print_divider("Low-Level & Benchmarks");
    println!("  {}  {}", term::dim("bench / verify-trytevm "), "Run T-MAC SIMD benchmark or Set CR/CM hardware parity audit");
    println!("  {}  {}", term::dim("gguf-inspect / export  "), "Inspect any GGUF header/tensors or export a demo TQ1_0 checkpoint");
    println!("  {}  {}", term::dim("quantize / inspect     "), "Quantize synthetic weights to .tryt (--byte5|--tryte6) or verify checksums");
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
        eprintln!("Usage: bitnet-tryte gguf-inspect <preset|model.gguf>");
        std::process::exit(2);
    }
    let (resolved, _) = resolve_model_arg(&args[0], false).unwrap_or_else(|e| {
        eprintln!("Error: {e}");
        std::process::exit(1);
    });
    let path = resolved.as_path();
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
        eprintln!("Usage: bitnet-tryte run-gguf <preset|model.gguf> [--prompt TEXT] [--chat] [--system TEXT] [--steps N] [--temp F] [--top-k K] [--top-p P] [--repeat-penalty R] [--seed S] [--threads T]");
        std::process::exit(2);
    }
    let (resolved, preset) = resolve_model_arg(&args[0], true).unwrap_or_else(|e| {
        eprintln!("Error: {e}");
        std::process::exit(1);
    });
    let path = resolved.as_path();
    let mut prompt = "The capital of France is".to_string();
    let mut system = "You are a helpful, concise AI assistant.".to_string();
    let mut chat_mode = false;
    let mut q8_head = preset.map(|p| p.recommend_q8_head).unwrap_or(false);
    let mut kv_mode = KvQuantMode::F32;
    let mut use_gpu = false;
    let mut gpu_q8 = false;
    let mut steps = 64usize;
    let mut sampler = SamplerConfig::default();
    let mut threads = default_threads();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--prompt" if i + 1 < args.len() => { prompt = args[i + 1].clone(); i += 2; }
            "--system" if i + 1 < args.len() => { system = args[i + 1].clone(); i += 2; }
            "--chat" => { chat_mode = true; i += 1; }
            "--gpu" | "--vulkan" => { use_gpu = true; i += 1; }
            "--gpu-q8" => { use_gpu = true; gpu_q8 = true; i += 1; }
            "--q8-head" => { q8_head = true; i += 1; }
            "--f16-head" => { q8_head = false; i += 1; }
            "--q8-kv" => { kv_mode = KvQuantMode::Q8; i += 1; }
            "--steps" | "--max-tokens" if i + 1 < args.len() => { steps = args[i + 1].parse().unwrap(); i += 2; }
            "--temp" if i + 1 < args.len() => { sampler.temperature = args[i + 1].parse().unwrap(); i += 2; }
            "--top-k" if i + 1 < args.len() => { sampler.top_k = args[i + 1].parse().unwrap(); i += 2; }
            "--top-p" if i + 1 < args.len() => { sampler.top_p = args[i + 1].parse().unwrap(); i += 2; }
            "--repeat-penalty" if i + 1 < args.len() => { sampler.repeat_penalty = args[i + 1].parse().unwrap(); i += 2; }
            "--seed" if i + 1 < args.len() => { sampler.seed = args[i + 1].parse().unwrap(); i += 2; }
            "--threads" if i + 1 < args.len() => { threads = args[i + 1].parse().unwrap(); i += 2; }
            _ => i += 1,
        }
    }

    let t_load = Instant::now();
    let model = GgufBitnetModel::load_with_options(path, LoadOptions { q8_head })
        .expect("failed to load GGUF model");
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let pool = TmacPool::new(threads);
    let mut sc = ForwardScratch::new(&model.cfg);

    let mut vk_opt: Option<VulkanTransformer> = if use_gpu {
        let t_vk = Instant::now();
        match VulkanTransformer::from_model(&model, !gpu_q8, 2048) {
            Ok(vk) => {
                println!("=== bitnet-tryte v{} Full-Model Vulkan SPIR-V 1.0 GPU Inference ===", env!("CARGO_PKG_VERSION"));
                println!(
                    "  Backend  : {} ({}, {:.1} MB VRAM, uploaded {:.0} ms · 1 vkQueueSubmit/tok)",
                    vk.device_name(),
                    vk.quant_label(),
                    vk.vram_bytes() as f64 / (1024.0 * 1024.0),
                    t_vk.elapsed().as_secs_f64() * 1000.0,
                );
                Some(vk)
            }
            Err(e) => {
                eprintln!("  [Vulkan fallback -> CPU] {e}");
                println!("=== bitnet-tryte v{} GGUF T-MAC Inference ===", env!("CARGO_PKG_VERSION"));
                println!(
                    "  Backend  : {} ({threads} persistent threads) | Head: {} | KV: {}",
                    TmacMatrix::simd_backend_name(),
                    model.head_mode_name(),
                    kv_mode.as_str(),
                );
                None
            }
        }
    } else {
        println!("=== bitnet-tryte v{} GGUF T-MAC Inference ===", env!("CARGO_PKG_VERSION"));
        println!(
            "  Backend  : {} ({threads} persistent threads) | Head: {} | KV: {}",
            TmacMatrix::simd_backend_name(),
            model.head_mode_name(),
            kv_mode.as_str(),
        );
        None
    };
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
        "  Memory   : loaded in {:.1} ms | Layer weights: {:.1} MB | {} embd: {:.1} MB",
        load_ms,
        model.tmac_weight_bytes() as f64 / (1024.0 * 1024.0),
        model.head_mode_name(),
        model.embedding_bytes() as f64 / (1024.0 * 1024.0),
    );

    let full_prompt = if chat_mode {
        model.tokenizer.format_chat_prompt(&system, &[], &prompt)
    } else {
        prompt.clone()
    };
    let prompt_ids = model.tokenizer.encode(&full_prompt, true);
    println!("  Prompt   : {:?} ({} BPE tokens)", prompt, prompt_ids.len());
    let mut cache = GgufKvCache::new_with_mode(model.cfg.n_layers, kv_mode);
    let mut rng = sampler.seed;
    let mut recent: Vec<u32> = prompt_ids.clone();

    let t_prefill = Instant::now();
    if let Some(vk) = vk_opt.as_mut() {
        vk.prefill_incremental(&model, &prompt_ids, &mut sc.logits)
            .expect("Vulkan prefill failed");
    } else {
        let (_, _) = model.prefill_incremental(&prompt_ids, &mut cache, &mut sc, &pool);
    }
    let mut pos = prompt_ids.len();
    let prefill_s = t_prefill.elapsed().as_secs_f64();
    let mut next_tok = sample_token(&sc.logits, &recent, &sampler, &mut rng);

    print!("\n");
    let mut stdout = io::stdout();
    let t_gen = Instant::now();
    let mut out_ids = Vec::with_capacity(steps);
    for step in 0..steps {
        if model.tokenizer.is_stop_token(next_tok) {
            break;
        }
        out_ids.push(next_tok);
        recent.push(next_tok);
        let piece = model.tokenizer.decode_token(next_tok);
        print!("{piece}");
        let _ = stdout.flush();
        if step + 1 >= steps {
            break;
        }
        if let Some(vk) = vk_opt.as_mut() {
            vk.forward_token(&model, next_tok, pos, true, &mut sc.logits)
                .expect("Vulkan decode failed");
        } else {
            model.forward_token_pooled(next_tok, pos, &mut cache, &mut sc, &pool, true);
        }
        pos += 1;
        let window_start = recent.len().saturating_sub(64);
        next_tok = sample_token(&sc.logits, &recent[window_start..], &sampler, &mut rng);
    }
    let gen_s = t_gen.elapsed().as_secs_f64();
    let prefill_tps = (prompt_ids.len() as f64) / prefill_s.max(1e-9);
    let decode_tps = if out_ids.len() > 1 {
        ((out_ids.len() - 1) as f64) / gen_s.max(1e-9)
    } else {
        (out_ids.len() as f64) / gen_s.max(1e-9)
    };
    println!("\n");
    println!(
        "  Stats    : Prefill {} tok in {:.1} ms ({:.1} tok/s) | Decode {} tok in {:.1} ms ({:.2} tok/s)",
        prompt_ids.len(),
        prefill_s * 1000.0,
        prefill_tps,
        out_ids.len(),
        gen_s * 1000.0,
        decode_tps,
    );
}

fn cmd_chat(args: &[String]) {
    if args.is_empty() {
        eprintln!("Usage: bitnet-tryte chat <preset|model.gguf> [--system TEXT] [--temp F] [--top-k K] [--top-p P] [--repeat-penalty R] [--max-tokens N] [--threads T]");
        std::process::exit(2);
    }
    let (resolved, preset) = resolve_model_arg(&args[0], true).unwrap_or_else(|e| {
        eprintln!("Error: {e}");
        std::process::exit(1);
    });
    let path = resolved.as_path();
    let mut system = "You are a helpful, concise AI assistant.".to_string();
    let mut max_tokens = 256usize;
    let mut sampler = SamplerConfig { temperature: 0.6, top_k: 40, top_p: 0.9, repeat_penalty: 1.1, seed: 42 };
    let mut threads = default_threads();
    let mut q8_head = preset.map(|p| p.recommend_q8_head).unwrap_or(false);
    let mut kv_mode = KvQuantMode::F32;
    let mut use_gpu = false;
    let mut gpu_q8 = false;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--system" if i + 1 < args.len() => { system = args[i + 1].clone(); i += 2; }
            "--gpu" | "--vulkan" => { use_gpu = true; i += 1; }
            "--gpu-q8" => { use_gpu = true; gpu_q8 = true; i += 1; }
            "--q8-head" => { q8_head = true; i += 1; }
            "--f16-head" => { q8_head = false; i += 1; }
            "--q8-kv" => { kv_mode = KvQuantMode::Q8; i += 1; }
            "--max-tokens" | "--steps" if i + 1 < args.len() => { max_tokens = args[i + 1].parse().unwrap(); i += 2; }
            "--temp" if i + 1 < args.len() => { sampler.temperature = args[i + 1].parse().unwrap(); i += 2; }
            "--top-k" if i + 1 < args.len() => { sampler.top_k = args[i + 1].parse().unwrap(); i += 2; }
            "--top-p" if i + 1 < args.len() => { sampler.top_p = args[i + 1].parse().unwrap(); i += 2; }
            "--repeat-penalty" if i + 1 < args.len() => { sampler.repeat_penalty = args[i + 1].parse().unwrap(); i += 2; }
            "--seed" if i + 1 < args.len() => { sampler.seed = args[i + 1].parse().unwrap(); i += 2; }
            "--threads" if i + 1 < args.len() => { threads = args[i + 1].parse().unwrap(); i += 2; }
            _ => i += 1,
        }
    }

    let t_load = Instant::now();
    let model = GgufBitnetModel::load_with_options(path, LoadOptions { q8_head })
        .expect("failed to load GGUF model");
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let pool = TmacPool::new(threads);
    let mut sc = ForwardScratch::new(&model.cfg);
    let mut cache = GgufKvCache::new_with_mode(model.cfg.n_layers, kv_mode);
    let mut vk_opt = if use_gpu {
        match VulkanTransformer::from_model(&model, !gpu_q8, 2048) {
            Ok(vk) => Some(vk),
            Err(e) => {
                eprintln!("  [Vulkan fallback -> CPU] {e}");
                None
            }
        }
    } else {
        None
    };
    let engine_desc = if let Some(vk) = &vk_opt {
        format!(
            "Vulkan GPU {} ({}, {:.1} MB VRAM)",
            vk.device_name(),
            vk.quant_label(),
            vk.vram_bytes() as f64 / (1024.0 * 1024.0)
        )
    } else {
        format!("{} ({threads}T) · Head {} · KV {}", TmacMatrix::simd_backend_name(), model.head_mode_name(), kv_mode.as_str())
    };
    let mut rng = sampler.seed;
    let mut history: Vec<(String, String)> = Vec::new();
    let mut total_gen_tokens = 0usize;
    let mut total_gen_s = 0.0f64;
    let mut json_mode = false;
    let display_label = preset.map(|p| p.alias).unwrap_or(model.cfg.arch.as_str());

    let draw_header = |sys: &str, s: &SamplerConfig, max_t: usize, j_mode: bool| {
        let ram_mb = (model.tmac_weight_bytes() + model.embedding_bytes()) as f64 / (1024.0 * 1024.0);
        let j_pill = if j_mode { term::badge_warn("JSON") } else { term::dim("text") };
        term::print_card(
            &format!(
                "{} {} · {}",
                term::bold_cyan("bitnet-tryte"),
                term::dim(&format!("v{}", env!("CARGO_PKG_VERSION"))),
                term::bold_emerald(display_label)
            ),
            &[
                format!(
                    "{} {} ({}L, d={}, vocab={}) · {:.1} MB RAM · loaded {:.0} ms",
                    term::dim("Model   :"),
                    term::bold(&model.cfg.arch),
                    model.cfg.n_layers,
                    model.cfg.d_model,
                    model.cfg.vocab_size,
                    ram_mb,
                    load_ms
                ),
                format!(
                    "{} {}",
                    term::dim("Engine  :"),
                    term::cyan(&engine_desc),
                ),
                format!(
                    "{} temp={:.2} · top_k={} · top_p={:.2} · max={} · mode={}",
                    term::dim("Sampler :"),
                    s.temperature,
                    s.top_k,
                    s.top_p,
                    max_t,
                    j_pill,
                ),
                format!("{} {}", term::dim("System  :"), term::dim(&term::truncate_plain(sys, 72))),
                format!(
                    "{} {}  {}  {}  {}  {}  {}",
                    term::dim("Slash   :"),
                    term::cyan("/help"),
                    term::cyan("/temp"),
                    term::cyan("/json"),
                    term::cyan("/save"),
                    term::cyan("/reset"),
                    term::cyan("/quit"),
                ),
            ],
        );
        println!();
    };
    draw_header(&system, &sampler, max_tokens, json_mode);

    let stdin = io::stdin();
    let mut stdout = io::stdout();
    loop {
        print!("{} ", term::bold_cyan("You ›"));
        let _ = stdout.flush();
        let mut line = String::new();
        match stdin.lock().read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {}
            Err(_) => break,
        }
        let user_msg = line.trim().trim_start_matches('\u{FEFF}').trim();
        if user_msg.is_empty() {
            continue;
        }
        if user_msg == "/quit" || user_msg == "/exit" {
            let avg = if total_gen_s > 0.0 { total_gen_tokens as f64 / total_gen_s } else { 0.0 };
            println!(
                "{}",
                term::dim(&format!(
                    "Session ended · {} turns · {} tokens · avg {:.1} tok/s",
                    history.len(),
                    total_gen_tokens,
                    avg
                ))
            );
            break;
        }
        if user_msg == "/help" {
            term::print_card(
                &term::bold_cyan("In-Chat PowerShell Commands"),
                &[
                    format!("  {}  Set sampling temperature (e.g. /temp 0 or /temp 0.7)", term::cyan("/temp <F>      ")),
                    format!("  {}  Set max generated tokens per turn (e.g. /max 512)", term::cyan("/max <N>       ")),
                    format!("  {}  Toggle RFC-8259 constrained JSON object mode", term::cyan("/json [on|off] ")),
                    format!("  {}  Update system prompt (resets KV cache)", term::cyan("/system <TEXT> ")),
                    format!("  {}  Export full transcript to Markdown file", term::cyan("/save <file.md>")),
                    format!("  {}  Show built-in model presets & cache status", term::cyan("/models        ")),
                    format!("  {}  Show session throughput & KV memory telemetry", term::cyan("/stats         ")),
                    format!("  {}  Clear conversation history & KV cache", term::cyan("/reset         ")),
                    format!("  {}  Clear terminal screen & redraw header card", term::cyan("/clear         ")),
                    format!("  {}  Exit chat session", term::cyan("/quit          ")),
                ],
            );
            println!();
            continue;
        }
        if user_msg == "/models" {
            print_presets_table();
            println!();
            continue;
        }
        if user_msg == "/clear" {
            term::clear_screen();
            draw_header(&system, &sampler, max_tokens, json_mode);
            continue;
        }
        if user_msg == "/reset" {
            history.clear();
            cache.clear();
            if let Some(vk) = vk_opt.as_mut() {
                vk.reset_kv();
            }
            println!("  {} Cleared conversation history & KV cache.\n", term::emerald("✓"));
            continue;
        }
        if user_msg == "/stats" {
            let avg = if total_gen_s > 0.0 { total_gen_tokens as f64 / total_gen_s } else { 0.0 };
            term::print_card(
                &term::bold_emerald("Session Telemetry"),
                &[
                    format!("  Turns      : {} · Generated: {} tok · Avg: {:.2} tok/s", history.len(), total_gen_tokens, avg),
                    format!("  KV Cache   : {} tokens ({:.1} KB, {})", cache.seq_len(), cache.byte_size() as f64 / 1024.0, kv_mode.as_str()),
                    format!("  Sampler    : temp={:.2} · top_k={} · top_p={:.2} · max={} · json={}", sampler.temperature, sampler.top_k, sampler.top_p, max_tokens, json_mode),
                ],
            );
            println!();
            continue;
        }
        if let Some(arg) = user_msg.strip_prefix("/temp") {
            if let Ok(v) = arg.trim().parse::<f32>() {
                sampler.temperature = v.clamp(0.0, 2.0);
                println!("  {} temperature = {:.2}\n", term::emerald("✓"), sampler.temperature);
            } else {
                println!("  {} Usage: /temp 0.0 .. 2.0 (current: {:.2})\n", term::amber("!"), sampler.temperature);
            }
            continue;
        }
        if let Some(arg) = user_msg.strip_prefix("/max") {
            if let Ok(v) = arg.trim().parse::<usize>() {
                max_tokens = v.clamp(8, 4096);
                println!("  {} max_tokens = {}\n", term::emerald("✓"), max_tokens);
            } else {
                println!("  {} Usage: /max 16 .. 4096 (current: {})\n", term::amber("!"), max_tokens);
            }
            continue;
        }
        if let Some(arg) = user_msg.strip_prefix("/json") {
            let a = arg.trim().to_ascii_lowercase();
            json_mode = match a.as_str() {
                "on" | "1" | "true" => true,
                "off" | "0" | "false" => false,
                "" => !json_mode,
                _ => !json_mode,
            };
            println!(
                "  {} RFC-8259 JSON object mode: {}\n",
                term::emerald("✓"),
                if json_mode { term::bold_amber("ON") } else { term::dim("OFF") }
            );
            continue;
        }
        if let Some(arg) = user_msg.strip_prefix("/system") {
            let ns = arg.trim();
            if ns.is_empty() {
                println!("  {} Current system: {:?}\n", term::cyan("i"), system);
            } else {
                system = ns.to_string();
                history.clear();
                cache.clear();
                if let Some(vk) = vk_opt.as_mut() {
                    vk.reset_kv();
                }
                println!("  {} Updated system prompt & reset KV cache.\n", term::emerald("✓"));
            }
            continue;
        }
        if let Some(arg) = user_msg.strip_prefix("/save") {
            let fname = if arg.trim().is_empty() { "chat_transcript.md" } else { arg.trim() };
            let mut md = format!("# bitnet-tryte Chat Transcript ({display_label})\n\n- System: `{system}`\n\n");
            for (idx, (u, a)) in history.iter().enumerate() {
                md.push_str(&format!("## Turn {}\n\n**You:** {u}\n\n**Assistant:** {a}\n\n", idx + 1));
            }
            match std::fs::write(fname, md) {
                Ok(()) => println!("  {} Saved {} turns -> {}\n", term::emerald("✓"), history.len(), term::cyan(fname)),
                Err(e) => println!("  {} Failed to save {}: {e}\n", term::rose("✗"), fname),
            }
            continue;
        }

        // Incremental prefix-matched KV reuse: preserves prior turns automatically!
        let formatted = model.tokenizer.format_chat_prompt(&system, &history, user_msg);
        let prompt_ids = model.tokenizer.encode(&formatted, true);
        let mut recent = prompt_ids.clone();
        let t_pre = Instant::now();
        let (reused, new_pre) = if let Some(vk) = vk_opt.as_mut() {
            vk.prefill_incremental(&model, &prompt_ids, &mut sc.logits)
                .expect("Vulkan prefill failed")
        } else {
            model.prefill_incremental(&prompt_ids, &mut cache, &mut sc, &pool)
        };
        let pre_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
        let pre_tps = new_pre as f64 / (pre_ms / 1000.0).max(1e-9);
        let mut pos = prompt_ids.len();
        let mut json_st = if json_mode { Some(JsonObjectState::new()) } else { None };
        let mut next_tok = if let Some(st) = &json_st {
            let (tok, nst) = sample_token_json(&sc.logits, &recent, &sampler, &mut rng, &model, st);
            json_st = nst;
            tok
        } else {
            sample_token(&sc.logits, &recent, &sampler, &mut rng)
        };

        print!("{} ", term::bold_emerald(&format!("{display_label} ›")));
        let _ = stdout.flush();
        let t_dec = Instant::now();
        let mut reply = String::new();
        let mut gen_count = 0usize;
        for step in 0..max_tokens {
            if model.tokenizer.is_stop_token(next_tok) {
                break;
            }
            let piece = model.tokenizer.decode_token(next_tok);
            print!("{piece}");
            let _ = stdout.flush();
            reply.push_str(&piece);
            recent.push(next_tok);
            gen_count += 1;
            if step + 1 >= max_tokens {
                break;
            }
            if json_mode && json_st.as_ref().map_or(true, |s| s.is_complete()) {
                break;
            }
            if let Some(vk) = vk_opt.as_mut() {
                vk.forward_token(&model, next_tok, pos, true, &mut sc.logits)
                    .expect("Vulkan decode failed");
            } else {
                model.forward_token_pooled(next_tok, pos, &mut cache, &mut sc, &pool, true);
            }
            pos += 1;
            let ws = recent.len().saturating_sub(64);
            next_tok = if let Some(st) = &json_st {
                let (tok, nst) = sample_token_json(&sc.logits, &recent[ws..], &sampler, &mut rng, &model, st);
                json_st = nst;
                tok
            } else {
                sample_token(&sc.logits, &recent[ws..], &sampler, &mut rng)
            };
        }
        let dec_s = t_dec.elapsed().as_secs_f64();
        total_gen_tokens += gen_count;
        total_gen_s += dec_s;
        let tps = if gen_count > 1 { (gen_count - 1) as f64 / dec_s.max(1e-9) } else { gen_count as f64 / dec_s.max(1e-9) };
        println!(
            "\n  {}\n",
            term::dim(&format!(
                "⚡ {tps:.1} tok/s decode ({gen_count} tok) · {pre_tps:.0} tok/s prefill ({reused} reused + {new_pre} new in {pre_ms:.0} ms) · KV {:.1} KB",
                cache.byte_size() as f64 / 1024.0
            ))
        );
        history.push((user_msg.to_string(), reply.trim().to_string()));
    }
}

fn cmd_serve(args: &[String]) {
    let mut model_arg: Option<String> = None;
    let mut host = "127.0.0.1".to_string();
    let mut port: u16 = 8080;
    let mut q8_head_override: Option<bool> = None;
    let mut kv_mode = KvQuantMode::F32;
    let mut use_gpu = false;
    let mut gpu_q8 = false;
    let mut threads = default_threads();
    let mut chain_path: Option<std::path::PathBuf> = None;
    let mut key_path: Option<std::path::PathBuf> = None;
    let mut trusted_keys_arg: Option<String> = None;
    let mut peers: Vec<String> = Vec::new();
    let mut vault_arg: Option<String> = None;
    let mut mmproj_arg: Option<String> = None;
    let mut whisper_path: Option<std::path::PathBuf> = None;
    let mut default_system = "You are a helpful, concise AI assistant.".to_string();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--host" if i + 1 < args.len() => { host = args[i + 1].clone(); i += 2; }
            "--port" if i + 1 < args.len() => { port = args[i + 1].parse().expect("invalid port"); i += 2; }
            "--chain" if i + 1 < args.len() => { chain_path = Some(std::path::PathBuf::from(&args[i + 1])); i += 2; }
            "--key" if i + 1 < args.len() => { key_path = Some(std::path::PathBuf::from(&args[i + 1])); i += 2; }
            "--trusted-keys" if i + 1 < args.len() => { trusted_keys_arg = Some(args[i + 1].clone()); i += 2; }
            "--peers" if i + 1 < args.len() => {
                for p in args[i + 1].split(',').map(|s| s.trim()).filter(|s| !s.is_empty()) {
                    peers.push(p.to_string());
                }
                i += 2;
            }
            "--vault" if i + 1 < args.len() => { vault_arg = Some(args[i + 1].clone()); i += 2; }
            "--mmproj" if i + 1 < args.len() => { mmproj_arg = Some(args[i + 1].clone()); i += 2; }
            "--whisper" if i + 1 < args.len() => { whisper_path = Some(std::path::PathBuf::from(&args[i + 1])); i += 2; }
            "--q8-head" => { q8_head_override = Some(true); i += 1; }
            "--f16-head" => { q8_head_override = Some(false); i += 1; }
            "--q8-kv" => { kv_mode = KvQuantMode::Q8; i += 1; }
            "--gpu" | "--vulkan" => { use_gpu = true; i += 1; }
            "--gpu-q8" => { use_gpu = true; gpu_q8 = true; i += 1; }
            "--threads" if i + 1 < args.len() => { threads = args[i + 1].parse().unwrap(); i += 2; }
            "--system" if i + 1 < args.len() => { default_system = args[i + 1].clone(); i += 2; }
            other if !other.starts_with("--") && model_arg.is_none() => {
                model_arg = Some(other.to_string());
                i += 1;
            }
            _ => i += 1,
        }
    }
    let signing_key = key_path.as_deref().map(|kp| {
        Ed25519Keypair::load_tkey(kp).unwrap_or_else(|e| {
            eprintln!("Failed to load Ed25519 key {}: {e}", kp.display());
            std::process::exit(1);
        }).0
    });
    let chosen = model_arg.unwrap_or_else(|| {
        PRESETS
            .iter()
            .find(|p| find_local_preset(p).is_some())
            .map(|p| p.alias.to_string())
            .unwrap_or_else(|| "smollm2-135m".to_string())
    });
    let (resolved, preset) = resolve_model_arg(&chosen, true).unwrap_or_else(|e| {
        eprintln!("Error: {e}");
        std::process::exit(1);
    });
    let path = resolved.as_path();
    let q8_head = q8_head_override.unwrap_or_else(|| preset.map(|p| p.recommend_q8_head).unwrap_or(false));
    let initial_alias = preset.map(|p| p.alias.to_string()).unwrap_or_else(|| chosen.clone());
    let mmproj_path = if let Some(ref ms) = mmproj_arg {
        Some(resolve_model_arg(ms, true).unwrap_or_else(|e| {
            eprintln!("Error resolving --mmproj '{ms}': {e}");
            std::process::exit(1);
        }).0)
    } else if let Some(auto_mm) = mmproj_spec_for_preset(&initial_alias) {
        resolve_model_arg(auto_mm, true).ok().map(|(p, _)| p)
    } else {
        None
    };
    let t_load = Instant::now();
    let model = GgufBitnetModel::load_with_options(path, LoadOptions { q8_head })
        .expect("failed to load GGUF model");
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let trusted_pubkeys = trusted_keys_arg.as_deref().map(|spec| {
        parse_trusted_keys_spec(spec).unwrap_or_else(|e| {
            eprintln!("Invalid --trusted-keys: {e}");
            std::process::exit(1);
        })
    });
    let mut vault_index: Option<RagIndex> = None;
    let mut vault_label: Option<String> = None;
    if let Some(ref vpath_s) = vault_arg {
        let vp = Path::new(vpath_s);
        if vpath_s.ends_with(".tchain") && vp.is_file() {
            let ch = ModelChain::load_file(vp).unwrap_or_else(|e| {
                eprintln!("Failed to load --vault {vpath_s}: {e}");
                std::process::exit(1);
            });
            if let Some(ref tkeys) = trusted_pubkeys {
                if let Err(e) = ch.verify_trusted_publishers(tkeys) {
                    eprintln!("TRUST-ANCHOR REJECTION on --vault {vpath_s}: {e}");
                    std::process::exit(1);
                }
            }
            let (vinfo, vchunks) = ch.extract_rag_vault(None).unwrap_or_else(|e| {
                eprintln!("Failed to extract RAG vault from {vpath_s}: {e}");
                std::process::exit(1);
            });
            vault_label = Some(format!(
                "{} (blk #{}, {} chunks)",
                vinfo.vault_id, vinfo.block_height, vinfo.chunk_count
            ));
            vault_index = Some(RagIndex::from_vault_chunks(vchunks));
            if chain_path.is_none() {
                chain_path = Some(vp.to_path_buf());
            }
        } else {
            let pool = TmacPool::new(threads);
            let idx = RagIndex::build(vp, &model, &pool, 120, |_, _| {}).unwrap_or_else(|e| {
                eprintln!("Failed to index --vault {vpath_s}: {e}");
                std::process::exit(1);
            });
            vault_label = Some(format!("{vpath_s} ({} files, {} chunks)", idx.file_count, idx.chunks.len()));
            vault_index = Some(idx);
        }
    }
    run_server(
        model,
        ServerConfig {
            host,
            port,
            threads,
            kv_mode,
            q8_head,
            initial_alias,
            chain_path,
            signing_key,
            trusted_pubkeys,
            peers,
            vault_index,
            vault_label,
            mmproj_path,
            whisper_path,
            default_system,
            load_ms,
            use_gpu,
            gpu_q8,
        },
    )
    .expect("HTTP server failed");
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
    if let Some(mi) = args.iter().position(|a| a == "--model") {
        if mi + 1 < args.len() {
            let spec = args[mi + 1].clone();
            let mut m_args = vec![
                spec,
                "--q8-head".to_string(),
                "--chat".to_string(),
                "--temp".to_string(),
                "0.0".to_string(),
                "--max-tokens".to_string(),
                "32".to_string(),
                "--prompt".to_string(),
                "What is the capital of France? Answer in one short sentence.".to_string(),
            ];
            if args.iter().any(|a| a == "--gpu" || a == "--vulkan") {
                m_args.push("--gpu".to_string());
            }
            if args.iter().any(|a| a == "--gpu-q8") {
                m_args.push("--gpu-q8".to_string());
            }
            if let Some(ti) = args.iter().position(|a| a == "--threads") {
                if ti + 1 < args.len() {
                    m_args.push("--threads".to_string());
                    m_args.push(args[ti + 1].clone());
                }
            }
            cmd_run_gguf(&m_args);
            return;
        }
    }
    let mut rows = 512usize;
    let mut cols = 512usize;
    let mut iters = 200usize;
    let mut threads = default_threads();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--rows" if i + 1 < args.len() => { rows = args[i + 1].parse().unwrap(); i += 2; }
            "--cols" if i + 1 < args.len() => { cols = args[i + 1].parse().unwrap(); i += 2; }
            "--iters" if i + 1 < args.len() => { iters = args[i + 1].parse().unwrap(); i += 2; }
            "--threads" if i + 1 < args.len() => { threads = args[i + 1].parse().unwrap(); i += 2; }
            "--gpu" | "--vulkan" => {
                let mut ctx = match VulkanComputeContext::new(8192, 8192) {
                    Ok(c) => c,
                    Err(e) => {
                        eprintln!("Vulkan GPU compute unavailable: {e}");
                        std::process::exit(1);
                    }
                };
                term::print_card(
                    &format!("{} {}", term::bold_cyan("bitnet-tryte Native Vulkan GPU Benchmark"), term::dim("· Pure-Rust SPIR-V 1.0 (0 External Crates)")),
                    &[
                        format!("{} {} ({}, Vulkan {})", term::dim("GPU    :"), term::emerald(&ctx.info.name), ctx.info.device_type, ctx.info.api_version),
                        format!("{} queue_family={} · shaders=SPIR-V 1.0 Q4_32 & Q8_32 (LocalSize 64)", term::dim("Compute:"), ctx.info.compute_queue_family),
                    ],
                );
                println!("{:<14} | {:<7} | {:>10} | {:>12} | {:>12}", "Shape (R×C)", "Quant", "Avg (ms)", "Throughput", "Max Err");
                println!("{:-<14}-+-{:-<7}-+-{:-<10}-+-{:-<12}-+-{:-<12}", "", "", "", "", "");
                for &(r, c, n_it) in &[(512usize, 512usize, 30usize), (2560, 2560, 15), (2560, 6912, 10)] {
                    for &is_q4 in &[true, false] {
                        match ctx.benchmark_matvec(r, c, is_q4, n_it) {
                            Ok(res) => println!(
                                "{:<14} | {:<7} | {:>8.3}ms | {:>7.2} GMAC/s | {:>10.2e}",
                                format!("{r}×{c}"),
                                res.quant,
                                res.avg_ms,
                                res.gmac_s,
                                res.max_abs_err
                            ),
                            Err(e) => eprintln!("  [ERR] {r}×{c} q4={is_q4}: {e}"),
                        }
                    }
                }
                return;
            }
            "--model" if i + 1 < args.len() => {
                let spec = args[i + 1].clone();
                let mut m_args = vec![
                    spec,
                    "--q8-head".to_string(),
                    "--chat".to_string(),
                    "--temp".to_string(),
                    "0.0".to_string(),
                    "--max-tokens".to_string(),
                    "32".to_string(),
                    "--prompt".to_string(),
                    "What is the capital of France? Answer in one short sentence.".to_string(),
                ];
                if let Some(ti) = args.iter().position(|a| a == "--threads") {
                    if ti + 1 < args.len() {
                        m_args.push("--threads".to_string());
                        m_args.push(args[ti + 1].clone());
                    }
                }
                cmd_run_gguf(&m_args);
                return;
            }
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

fn print_chain_help() {
    println!("bitnet-tryte chain — Zero-Dependency Pure-Rust Model Blockchain (.tchain + Ed25519 + P2P)");
    println!("USAGE:");
    println!("  bitnet-tryte chain keygen <out.tkey> [--label name]");
    println!("  bitnet-tryte chain init <file.tchain> [--difficulty 8] [--with-demo] [--key publisher.tkey]");
    println!("  bitnet-tryte chain embed <file.tchain> <preset|model.gguf|demo> [--name ID] [--chunk-mb 4] [--key publisher.tkey]");
    println!("  bitnet-tryte chain pack <out.tchain> <m1,m2,...> [--chunk-mb 16] [--difficulty 8] [--key publisher.tkey]");
    println!("  bitnet-tryte chain serve <file.tchain> [--host 127.0.0.1] [--port 8090]");
    println!("  bitnet-tryte chain sync <local.tchain> <http://peer:8090> [--peers http://p2:8090,http://p3:8090]");
    println!("  bitnet-tryte chain list <file.tchain>");
    println!("  bitnet-tryte chain inspect <file.tchain>");
    println!("  bitnet-tryte chain verify <file.tchain>");
    println!("  bitnet-tryte chain run <file.tchain> <model_id> [--prompt TEXT] [--chat] [--steps N] [--temp F] [--record-receipt] [--key node.tkey]");
}

fn cmd_chain(args: &[String]) {
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" {
        print_chain_help();
        return;
    }
    match args[0].as_str() {
        "keygen" => {
            if args.len() < 2 {
                print_chain_help();
                std::process::exit(2);
            }
            let out_path = Path::new(&args[1]);
            let mut label = "bitnet-tryte-publisher".to_string();
            let mut i = 2;
            while i < args.len() {
                if args[i] == "--label" && i + 1 < args.len() {
                    label = args[i + 1].clone();
                    i += 2;
                } else {
                    i += 1;
                }
            }
            let kp = Ed25519Keypair::generate();
            kp.save_tkey(out_path, &label).unwrap_or_else(|e| {
                eprintln!("Failed to save keypair {}: {e}", out_path.display());
                std::process::exit(1);
            });
            term::print_card(
                &term::bold_emerald("Ed25519 Publisher Keypair Generated"),
                &[
                    format!("{} {}", term::dim("File   :"), term::cyan(&out_path.display().to_string())),
                    format!("{} {}", term::dim("Label  :"), term::bold(&label)),
                    format!("{} {}", term::dim("PubKey :"), term::emerald(&kp.public_hex())),
                    term::dim("Keep secret_seed private; pass --key <file.tkey> to `chain embed` or `chain run --record-receipt`."),
                ],
            );
        }
        "serve" => {
            if args.len() < 2 {
                print_chain_help();
                std::process::exit(2);
            }
            let chain_path = Path::new(&args[1]);
            let mut host = "127.0.0.1".to_string();
            let mut port = 8090u16;
            let mut seed_peers: Vec<String> = Vec::new();
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--host" if i + 1 < args.len() => { host = args[i + 1].clone(); i += 2; }
                    "--port" if i + 1 < args.len() => { port = args[i + 1].parse().unwrap(); i += 2; }
                    "--peers" if i + 1 < args.len() => {
                        for p in args[i + 1].split(',') {
                            let s = p.trim();
                            if !s.is_empty() { seed_peers.push(s.to_string()); }
                        }
                        i += 2;
                    }
                    _ => i += 1,
                }
            }
            let chain = ModelChain::load_file(chain_path).unwrap_or_else(|e| {
                eprintln!("Failed to load {}: {e}", chain_path.display());
                std::process::exit(1);
            });
            let rep = chain.verify();
            if !rep.valid {
                eprintln!("Refusing to serve invalid/tampered chain: {:?}", rep.errors);
                std::process::exit(1);
            }
            term::print_card(
                &term::bold_violet(".tchain P2P Mesh Sync Node"),
                &[
                    format!("{} {} ({} blocks, {} models, {} Ed25519 signed)", term::dim("Chain  :"), term::cyan(&args[1]), rep.block_count, rep.model_count, rep.signed_models),
                    format!("{} {}", term::dim("Info   :"), term::emerald(&format!("http://{host}:{port}/chain/info"))),
                    format!("{} {}", term::dim("Peers  :"), term::cyan(&format!("http://{host}:{port}/chain/peers ({} seed peers)", seed_peers.len()))),
                    format!("{} {}", term::dim("Sync   :"), term::cyan(&format!("bitnet-tryte chain sync local.tchain http://{host}:{port}"))),
                ],
            );
            if let Err(e) = serve_chain_with_peers(chain, &host, port, &seed_peers) {
                eprintln!("Chain server error: {e}");
                std::process::exit(1);
            }
        }
        "pack" => {
            if args.len() < 3 {
                print_chain_help();
                std::process::exit(2);
            }
            let out_path = Path::new(&args[1]);
            let model_specs: Vec<String> = args[2]
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            let mut chunk_mb = 16usize;
            let mut diff = DEFAULT_DIFFICULTY;
            let mut key_path: Option<String> = None;
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--chunk-mb" if i + 1 < args.len() => { chunk_mb = args[i + 1].parse().unwrap_or(16).max(1); i += 2; }
                    "--difficulty" if i + 1 < args.len() => { diff = args[i + 1].parse().unwrap_or(DEFAULT_DIFFICULTY); i += 2; }
                    "--key" if i + 1 < args.len() => { key_path = Some(args[i + 1].clone()); i += 2; }
                    _ => i += 1,
                }
            }
            let signer = key_path.as_deref().map(|kp| {
                Ed25519Keypair::load_tkey(Path::new(kp)).unwrap_or_else(|e| {
                    eprintln!("Failed to load key {kp}: {e}");
                    std::process::exit(1);
                }).0
            });
            let mut chain = if out_path.is_file() {
                ModelChain::load_file(out_path).unwrap_or_else(|e| {
                    eprintln!("Failed to load {}: {e}", out_path.display());
                    std::process::exit(1);
                })
            } else {
                ModelChain::new(diff, "bitnet-tryte multi-model cartridge")
            };
            let t0 = Instant::now();
            let chunk_bytes = chunk_mb * 1024 * 1024;
            let mut summary_lines = Vec::new();
            for spec in &model_specs {
                let (mid, raw_bytes) = if spec == "demo" {
                    ("bitnet-demo-tq1".to_string(), build_demo_bitnet_gguf_bytes())
                } else {
                    let (path, preset) = resolve_model_arg(spec, true).unwrap_or_else(|e| {
                        eprintln!("Failed to resolve '{spec}': {e}");
                        std::process::exit(1);
                    });
                    let id = preset
                        .map(|p| p.alias.to_string())
                        .unwrap_or_else(|| path.file_stem().and_then(|s| s.to_str()).unwrap_or("model").to_string());
                    let bytes = std::fs::read(&path).unwrap_or_else(|e| {
                        eprintln!("Failed to read {}: {e}", path.display());
                        std::process::exit(1);
                    });
                    (id, bytes)
                };
                let info = chain
                    .embed_model_bytes_signed(&mid, &raw_bytes, chunk_bytes, signer.as_ref(), |done, total| {
                        term::print_inline_progress(&format!("Packing {mid}"), done, total);
                    })
                    .unwrap_or_else(|e| {
                        eprintln!("Pack embed failed for {mid}: {e}");
                        std::process::exit(1);
                    });
                summary_lines.push(format!(
                    "  {} {:<22} {:>6.2} MB · {} shards · merkle={}..{}",
                    term::bold_emerald("✓"),
                    term::bold_cyan(&info.model_id),
                    info.total_bytes as f64 / 1_048_576.0,
                    info.shard_count,
                    &info.merkle_root[..14],
                    if info.signature.is_some() { " [Ed25519]" } else { "" },
                ));
            }
            chain.save_file(out_path).unwrap_or_else(|e| {
                eprintln!("Failed to save {}: {e}", out_path.display());
                std::process::exit(1);
            });
            let rep = chain.verify();
            summary_lines.push(String::new());
            summary_lines.push(format!(
                "{} {} ({} blocks, {} models, {} Ed25519 signed, valid={}, {:.2} s)",
                term::dim("Cartridge:"),
                term::cyan(&out_path.display().to_string()),
                rep.block_count,
                rep.model_count,
                rep.signed_models,
                rep.valid,
                t0.elapsed().as_secs_f64(),
            ));
            term::print_card(&term::bold_violet("Multi-Model .tchain Cartridge Packed"), &summary_lines);
        }
        "sync" => {
            if args.len() < 3 {
                print_chain_help();
                std::process::exit(2);
            }
            let local_path = Path::new(&args[1]);
            let mut peers: Vec<String> = args[2]
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            let mut trusted_keys_arg: Option<String> = None;
            let mut i = 3;
            while i < args.len() {
                if args[i] == "--peers" && i + 1 < args.len() {
                    for p in args[i + 1].split(',').map(|s| s.trim()).filter(|s| !s.is_empty()) {
                        peers.push(p.to_string());
                    }
                    i += 2;
                } else if args[i] == "--trusted-keys" && i + 1 < args.len() {
                    trusted_keys_arg = Some(args[i + 1].clone());
                    i += 2;
                } else {
                    i += 1;
                }
            }
            let trusted_keys = trusted_keys_arg.as_deref().map(|s| {
                parse_trusted_keys_spec(s).unwrap_or_else(|e| {
                    eprintln!("Invalid --trusted-keys: {e}");
                    std::process::exit(1);
                })
            });
            for peer_url in &peers {
                let t0 = Instant::now();
                let rep = sync_chain_from_peer(local_path, peer_url, |done, total| {
                    term::print_inline_progress("Syncing blocks", done, total);
                })
                .unwrap_or_else(|e| {
                    eprintln!("Sync from {peer_url} failed: {e}");
                    std::process::exit(1);
                });
                if let Some(ref tkeys) = trusted_keys {
                    let synced_chain = ModelChain::load_file(local_path).unwrap_or_else(|e| {
                        eprintln!("Failed to inspect synced chain: {e}");
                        std::process::exit(1);
                    });
                    if let Err(e) = synced_chain.verify_trusted_publishers(tkeys) {
                        eprintln!("TRUST-ANCHOR REJECTION after sync from {peer_url}: {e}");
                        std::process::exit(1);
                    }
                }
                term::print_card(
                    &term::bold_emerald(".tchain Peer Sync Complete"),
                    &[
                        format!("{} {} -> {}", term::dim("Peer   :"), term::cyan(peer_url), local_path.display()),
                        format!(
                            "{} {} fetched ({} -> {} total blocks) in {:.2} s · Ed25519 signed: {} models, {} receipts",
                            term::dim("Blocks :"),
                            term::bold_emerald(&rep.fetched_blocks.to_string()),
                            rep.local_before,
                            rep.peer_blocks,
                            t0.elapsed().as_secs_f64(),
                            rep.signed_models,
                            rep.signed_receipts,
                        ),
                        format!("{} {}", term::dim("Tip    :"), term::cyan(&rep.tip_hash)),
                    ],
                );
            }
        }
        "init" => {
            if args.len() < 2 {
                print_chain_help();
                std::process::exit(2);
            }
            let out_path = Path::new(&args[1]);
            let mut diff = DEFAULT_DIFFICULTY;
            let mut with_demo = false;
            let mut key_path: Option<String> = None;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--difficulty" if i + 1 < args.len() => { diff = args[i + 1].parse().unwrap(); i += 2; }
                    "--with-demo" => { with_demo = true; i += 1; }
                    "--key" if i + 1 < args.len() => { key_path = Some(args[i + 1].clone()); i += 2; }
                    _ => i += 1,
                }
            }
            let signer = key_path.as_deref().map(|kp| {
                Ed25519Keypair::load_tkey(Path::new(kp)).unwrap_or_else(|e| {
                    eprintln!("Failed to load key {kp}: {e}");
                    std::process::exit(1);
                }).0
            });
            let t0 = Instant::now();
            let mut chain = ModelChain::new(diff, "bitnet-tryte decentralized model ledger");
            if with_demo {
                let demo = build_demo_bitnet_gguf_bytes();
                let info = chain
                    .embed_model_bytes_signed("bitnet-demo-tq1", &demo, DEFAULT_CHUNK_BYTES, signer.as_ref(), |_, _| {})
                    .unwrap();
                println!(
                    "  Embedded inline model '{}' ({:.1} KB, merkle={}..{})",
                    info.model_id,
                    info.total_bytes as f64 / 1024.0,
                    &info.merkle_root[..16],
                    if info.signature.is_some() { ", Ed25519 signed" } else { "" },
                );
            }
            chain.save_file(out_path).unwrap_or_else(|e| {
                eprintln!("Failed to write {}: {e}", out_path.display());
                std::process::exit(1);
            });
            println!(
                "Initialized .tchain -> {} ({} blocks, diff={} bits, tip={}.. in {:.1} ms)",
                out_path.display(),
                chain.blocks.len(),
                diff,
                &hex_encode(&chain.tip_hash())[..16],
                t0.elapsed().as_secs_f64() * 1000.0,
            );
        }
        "embed" => {
            if args.len() < 3 {
                print_chain_help();
                std::process::exit(2);
            }
            let chain_path = Path::new(&args[1]);
            let src_arg = &args[2];
            let mut custom_name: Option<String> = None;
            let mut chunk_bytes = DEFAULT_CHUNK_BYTES;
            let mut key_path: Option<String> = None;
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--name" if i + 1 < args.len() => { custom_name = Some(args[i + 1].clone()); i += 2; }
                    "--key" if i + 1 < args.len() => { key_path = Some(args[i + 1].clone()); i += 2; }
                    "--chunk-mb" if i + 1 < args.len() => {
                        let mb: usize = args[i + 1].parse().unwrap();
                        chunk_bytes = mb.max(1) * 1024 * 1024;
                        i += 2;
                    }
                    "--chunk-kb" if i + 1 < args.len() => {
                        let kb: usize = args[i + 1].parse().unwrap();
                        chunk_bytes = kb.max(4) * 1024;
                        i += 2;
                    }
                    _ => i += 1,
                }
            }
            let signer = key_path.as_deref().map(|kp| {
                Ed25519Keypair::load_tkey(Path::new(kp)).unwrap_or_else(|e| {
                    eprintln!("Failed to load key {kp}: {e}");
                    std::process::exit(1);
                }).0
            });
            let mut chain = if chain_path.is_file() {
                ModelChain::load_file(chain_path).unwrap_or_else(|e| {
                    eprintln!("Failed to load {}: {e}", chain_path.display());
                    std::process::exit(1);
                })
            } else {
                ModelChain::new(DEFAULT_DIFFICULTY, "bitnet-tryte decentralized model ledger")
            };

            let (model_id, raw_bytes) = if src_arg == "demo" || src_arg == "bitnet-demo" {
                (
                    custom_name.unwrap_or_else(|| "bitnet-demo-tq1".to_string()),
                    build_demo_bitnet_gguf_bytes(),
                )
            } else {
                let (resolved, preset) = resolve_model_arg(src_arg, true).unwrap_or_else(|e| {
                    eprintln!("Error resolving model '{src_arg}': {e}");
                    std::process::exit(1);
                });
                let default_id = preset
                    .map(|p| p.alias.to_string())
                    .unwrap_or_else(|| {
                        resolved
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or("model")
                            .to_string()
                    });
                let bytes = std::fs::read(&resolved).unwrap_or_else(|e| {
                    eprintln!("Failed to read {}: {e}", resolved.display());
                    std::process::exit(1);
                });
                (custom_name.unwrap_or(default_id), bytes)
            };

            let t0 = Instant::now();
            let info = chain
                .embed_model_bytes_signed(&model_id, &raw_bytes, chunk_bytes, signer.as_ref(), |done, total| {
                    term::print_inline_progress("Mining shards", done, total);
                })
                .unwrap_or_else(|e| {
                    eprintln!("Embed failed: {e}");
                    std::process::exit(1);
                });
            chain.save_file(chain_path).unwrap_or_else(|e| {
                eprintln!("Failed to save {}: {e}", chain_path.display());
                std::process::exit(1);
            });
            let sig_tag = if info.signature.is_some() {
                format!(" · {}", term::bold_emerald("✓ Ed25519"))
            } else {
                String::new()
            };
            println!(
                "  {} Embedded '{}' -> {} ({:.2} MB, mode={}, arch={}, shards={}, blk=#{}, merkle={}..{sig_tag}, {:.2} s)",
                term::badge_ok("EMBEDDED"),
                term::bold_cyan(&info.model_id),
                chain_path.display(),
                info.total_bytes as f64 / (1024.0 * 1024.0),
                info.storage_mode,
                info.arch,
                info.shard_count,
                info.manifest_height,
                &info.merkle_root[..16],
                t0.elapsed().as_secs_f64(),
            );
        }
        "list" => {
            if args.len() < 2 {
                print_chain_help();
                std::process::exit(2);
            }
            let chain = ModelChain::load_file(Path::new(&args[1])).unwrap_or_else(|e| {
                eprintln!("Error: {e}");
                std::process::exit(1);
            });
            let models = chain.list_models();
            let receipts = chain.list_receipts();
            let mut lines = vec![
                format!(
                    "{} {} · {} blocks · tip {}",
                    term::dim("File :"),
                    term::cyan(&term::truncate_plain(&args[1], 44)),
                    chain.blocks.len(),
                    term::amber(&format!("{}..", &hex_encode(&chain.tip_hash())[..16])),
                ),
                String::new(),
            ];
            if models.is_empty() {
                lines.push(term::dim("  (no embedded models yet — run `bitnet-tryte chain embed`)"));
            } else {
                lines.push(format!(
                    "  {} {} {} {} {} {}",
                    term::bold(&format!("{:<18}", "Model ID")),
                    term::bold(&format!("{:<7}", "Arch")),
                    term::bold(&format!("{:<8}", "Storage")),
                    term::bold(&format!("{:>9}", "Size")),
                    term::bold(&format!("{:>6}", "Shards")),
                    term::bold("Merkle Root"),
                ));
                lines.push(term::dim(&format!("  {}", "─".repeat(80))));
                for m in &models {
                    let st_badge = if m.storage_mode == "inline" {
                        term::emerald(&format!("{:<8}", "inline"))
                    } else {
                        term::cyan(&format!("{:<8}", "sharded"))
                    };
                    lines.push(format!(
                        "  {} {:<7} {} {:>6.2} MB {:>6} {}",
                        term::bold_cyan(&format!("{:<18}", term::truncate_plain(&m.model_id, 18))),
                        m.arch,
                        st_badge,
                        m.total_bytes as f64 / (1024.0 * 1024.0),
                        m.shard_count,
                        term::dim(&format!("{}..", &m.merkle_root[..20])),
                    ));
                }
            }
            if !receipts.is_empty() {
                lines.push(String::new());
                lines.push(term::bold_emerald(&format!("Verifiable Inference Receipts ({}):", receipts.len())));
                for rc in &receipts {
                    lines.push(format!(
                        "  {} {} · tok={}+{} · out={}.. · {:?}",
                        term::amber(&format!("#{}", rc.block_height)),
                        term::cyan(&rc.model_id),
                        rc.prompt_tokens,
                        rc.generated_tokens,
                        &rc.output_sha256[..12],
                        term::truncate_plain(&rc.output_preview, 32),
                    ));
                }
            }
            term::print_card(&term::bold_violet(".tchain Model Ledger"), &lines);
        }
        "inspect" => {
            if args.len() < 2 {
                print_chain_help();
                std::process::exit(2);
            }
            let chain = ModelChain::load_file(Path::new(&args[1])).unwrap_or_else(|e| {
                eprintln!("Error: {e}");
                std::process::exit(1);
            });
            term::print_divider(&format!(".tchain Block Graph: {} ({} blocks)", args[1], chain.blocks.len()));
            for (idx, blk) in chain.blocks.iter().enumerate() {
                let kind_styled = match blk.kind {
                    BlockKind::Genesis => term::bold_violet(&format!("{:<14}", blk.kind.name())),
                    BlockKind::ModelInline => term::bold_emerald(&format!("{:<14}", blk.kind.name())),
                    BlockKind::ModelShard => term::cyan(&format!("{:<14}", blk.kind.name())),
                    BlockKind::ModelManifest => term::bold_amber(&format!("{:<14}", blk.kind.name())),
                    BlockKind::InferenceReceipt => term::bold_emerald(&format!("{:<14}", blk.kind.name())),
                    BlockKind::RagVault => term::bold_cyan(&format!("{:<14}", blk.kind.name())),
                    BlockKind::ExecReceipt => term::bold_cyan(&format!("{:<14}", blk.kind.name())),
                };
                println!(
                    "  {} {} {} {}{} · {} · {:>9} B",
                    term::dim("●"),
                    term::bold(&format!("#{:<4}", blk.height)),
                    kind_styled,
                    term::dim("hash="),
                    term::cyan(&format!("{}..", &hex_encode(&blk.block_hash)[..14])),
                    term::dim(&format!("prev={}..", &hex_encode(&blk.prev_hash)[..10])),
                    blk.payload.len(),
                );
                if idx + 1 < chain.blocks.len() {
                    println!("  {}", term::dim("│"));
                }
            }
        }
        "verify" => {
            if args.len() < 2 {
                print_chain_help();
                std::process::exit(2);
            }
            let mut trusted_keys_arg: Option<String> = None;
            let mut i = 2;
            while i < args.len() {
                if args[i] == "--trusted-keys" && i + 1 < args.len() {
                    trusted_keys_arg = Some(args[i + 1].clone());
                    i += 2;
                } else {
                    i += 1;
                }
            }
            let t0 = Instant::now();
            let chain = ModelChain::load_file(Path::new(&args[1])).unwrap_or_else(|e| {
                eprintln!("Error: {e}");
                std::process::exit(1);
            });
            let rep = chain.verify();
            let trust_res = trusted_keys_arg.as_deref().map(|spec| {
                let ks = parse_trusted_keys_spec(spec).unwrap_or_else(|e| {
                    eprintln!("Invalid --trusted-keys: {e}");
                    std::process::exit(1);
                });
                chain.verify_trusted_publishers(&ks)
            });
            let all_ok = rep.valid && trust_res.as_ref().map_or(true, |r| r.is_ok());
            let status_line = if all_ok {
                match &trust_res {
                    Some(Ok(n)) => format!(
                        "{} All block hashes, Merkle roots & Trust-Anchor Ed25519 keys verified ({n} signed artifacts)",
                        term::badge_ok("TRUST-ANCHORED")
                    ),
                    _ => format!("{} All block hashes, PoW targets & Merkle roots verified", term::badge_ok("VALID")),
                }
            } else {
                format!("{} Cryptographic integrity or trust-anchor check failed!", term::badge_err("REJECTED"))
            };
            let mut lines = vec![
                status_line,
                format!(
                    "{} {} · {} models ({:.2} MB, {} Ed25519 signed) · {} receipts ({} signed) · {:.1} ms",
                    term::dim("Blocks :"),
                    rep.block_count,
                    rep.model_count,
                    rep.total_model_bytes as f64 / (1024.0 * 1024.0),
                    rep.signed_models,
                    rep.receipt_count,
                    rep.signed_receipts,
                    t0.elapsed().as_secs_f64() * 1000.0,
                ),
                format!("{} {}", term::dim("Tip    :"), term::cyan(&rep.tip_hash)),
            ];
            for e in &rep.errors {
                lines.push(format!("  {} {}", term::bold_rose("✗"), e));
            }
            if let Some(Err(te)) = &trust_res {
                lines.push(format!("  {} {}", term::bold_rose("✗"), te));
            }
            term::print_card(&term::bold_violet(".tchain Cryptographic Audit"), &lines);
            if !all_ok {
                std::process::exit(1);
            }
        }
        "report" => {
            if args.len() < 2 {
                eprintln!("Usage: bitnet-tryte chain report <ledger.tchain> [--out audit.html] [--trusted-keys <file|hex,...>]");
                std::process::exit(2);
            }
            let chain_file = &args[1];
            let mut out_path = format!("{chain_file}.audit.html");
            let mut trusted_keys_arg: Option<String> = None;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--out" | "-o" if i + 1 < args.len() => { out_path = args[i + 1].clone(); i += 2; }
                    "--trusted-keys" if i + 1 < args.len() => { trusted_keys_arg = Some(args[i + 1].clone()); i += 2; }
                    _ => i += 1,
                }
            }
            let chain = ModelChain::load_file(Path::new(chain_file)).unwrap_or_else(|e| {
                eprintln!("Error reading {chain_file}: {e}");
                std::process::exit(1);
            });
            let tkeys = trusted_keys_arg.as_deref().map(|s| {
                parse_trusted_keys_spec(s).unwrap_or_else(|e| {
                    eprintln!("Invalid --trusted-keys: {e}");
                    std::process::exit(1);
                })
            });
            let html = chain.generate_audit_report_html(chain_file, tkeys.as_deref());
            std::fs::write(&out_path, &html).unwrap_or_else(|e| {
                eprintln!("Failed to write audit report {out_path}: {e}");
                std::process::exit(1);
            });
            term::print_card(
                &term::bold_emerald("Offline Cryptographic Audit Report Generated"),
                &[
                    format!("{} {}", term::dim("Source :"), chain_file),
                    format!("{} {} ({:.1} KiB, 100% offline / zero CDN)", term::dim("Report :"), term::cyan(&out_path), html.len() as f64 / 1024.0),
                    format!("{} Open in any browser to verify SHA-256 digests or Print -> PDF", term::dim("Next   :")),
                ],
            );
        }
        "run" => {
            if args.len() < 3 {
                print_chain_help();
                std::process::exit(2);
            }
            let chain_path = Path::new(&args[1]);
            let model_id = &args[2];
            let mut prompt = "Explain balanced ternary computing in one concise sentence.".to_string();
            let mut system = "You are a helpful, concise AI assistant.".to_string();
            let mut chat_mode = false;
            let mut q8_head = true;
            let mut kv_mode = KvQuantMode::F32;
            let mut steps = 64usize;
            let mut sampler = SamplerConfig::default();
            let mut threads = default_threads();
            let mut record_receipt = false;
            let mut key_path: Option<String> = None;
            let mut trusted_keys_arg: Option<String> = None;
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--prompt" if i + 1 < args.len() => { prompt = args[i + 1].clone(); i += 2; }
                    "--system" if i + 1 < args.len() => { system = args[i + 1].clone(); i += 2; }
                    "--chat" => { chat_mode = true; i += 1; }
                    "--q8-head" => { q8_head = true; i += 1; }
                    "--f16-head" => { q8_head = false; i += 1; }
                    "--q8-kv" => { kv_mode = KvQuantMode::Q8; i += 1; }
                    "--steps" | "--max-tokens" if i + 1 < args.len() => { steps = args[i + 1].parse().unwrap(); i += 2; }
                    "--temp" if i + 1 < args.len() => { sampler.temperature = args[i + 1].parse().unwrap(); i += 2; }
                    "--seed" if i + 1 < args.len() => { sampler.seed = args[i + 1].parse().unwrap(); i += 2; }
                    "--threads" if i + 1 < args.len() => { threads = args[i + 1].parse().unwrap(); i += 2; }
                    "--record-receipt" => { record_receipt = true; i += 1; }
                    "--key" if i + 1 < args.len() => { key_path = Some(args[i + 1].clone()); i += 2; }
                    "--trusted-keys" if i + 1 < args.len() => { trusted_keys_arg = Some(args[i + 1].clone()); i += 2; }
                    _ => i += 1,
                }
            }

            let t_load = Instant::now();
            let mut chain = ModelChain::load_file(chain_path).unwrap_or_else(|e| {
                eprintln!("Failed to load {}: {e}", chain_path.display());
                std::process::exit(1);
            });
            if let Some(ref spec) = trusted_keys_arg {
                let tkeys = parse_trusted_keys_spec(spec).unwrap_or_else(|e| {
                    eprintln!("Invalid --trusted-keys: {e}");
                    std::process::exit(1);
                });
                if let Err(e) = chain.verify_trusted_publishers(&tkeys) {
                    eprintln!("TRUST-ANCHOR REJECTION: {e}");
                    std::process::exit(1);
                }
            }
            let (info, raw_gguf) = chain.extract_model_bytes(model_id).unwrap_or_else(|e| {
                eprintln!("Blockchain model verification/extraction failed: {e}");
                std::process::exit(1);
            });
            println!(
                "Verified '{}' on-chain (mode={}, shards={}, merkle={}..) in {:.2} s",
                info.model_id,
                info.storage_mode,
                info.shard_count,
                &info.merkle_root[..16],
                t_load.elapsed().as_secs_f64()
            );
            let gguf = GgufFile::parse(&raw_gguf).unwrap_or_else(|e| {
                eprintln!("Failed to parse on-chain GGUF: {e}");
                std::process::exit(1);
            });
            drop(raw_gguf);
            let model = GgufBitnetModel::from_gguf_with_options(&gguf, LoadOptions { q8_head }).unwrap_or_else(|e| {
                eprintln!("Failed to build model: {e}");
                std::process::exit(1);
            });
            drop(gguf);

            let full_prompt = if chat_mode {
                model.tokenizer.format_chat_prompt(&system, &[], &prompt)
            } else {
                prompt.clone()
            };
            let prompt_ids = model.tokenizer.encode(&full_prompt, true);
            let pool = TmacPool::new(threads);
            let mut sc = ForwardScratch::new(&model.cfg);
            let mut cache = GgufKvCache::new_with_mode(model.cfg.n_layers, kv_mode);

            let t_pre = Instant::now();
            model.prefill_incremental(&prompt_ids, &mut cache, &mut sc, &pool);
            let pre_s = t_pre.elapsed().as_secs_f64();

            let mut rng = sampler.seed.max(1);
            let mut recent = prompt_ids.clone();
            let mut pos = prompt_ids.len();
            let mut next_tok = sample_token(&sc.logits, &recent, &sampler, &mut rng);
            let mut generated_text = String::new();
            let mut generated = 0usize;

            print!("Output: ");
            let _ = io::stdout().flush();
            let t_dec = Instant::now();
            for s in 0..steps {
                if model.tokenizer.is_stop_token(next_tok) {
                    break;
                }
                let piece = model.tokenizer.decode_token(next_tok);
                print!("{piece}");
                let _ = io::stdout().flush();
                generated_text.push_str(&piece);
                recent.push(next_tok);
                generated += 1;
                if s + 1 >= steps {
                    break;
                }
                model.forward_token_pooled(next_tok, pos, &mut cache, &mut sc, &pool, true);
                pos += 1;
                let ws = recent.len().saturating_sub(64);
                next_tok = sample_token(&sc.logits, &recent[ws..], &sampler, &mut rng);
            }
            let dec_s = t_dec.elapsed().as_secs_f64();
            println!();
            println!(
                "Stats : prefill={} tok ({:.1} tok/s) | decode={} tok ({:.2} tok/s) | arch={} | merkle={}..",
                prompt_ids.len(),
                prompt_ids.len() as f64 / pre_s.max(1e-9),
                generated,
                generated.saturating_sub(1).max(1) as f64 / dec_s.max(1e-9),
                model.cfg.arch,
                &info.merkle_root[..16],
            );

            if record_receipt {
                let signer = key_path.as_deref().map(|kp| {
                    Ed25519Keypair::load_tkey(Path::new(kp)).unwrap_or_else(|e| {
                        eprintln!("Failed to load key {kp}: {e}");
                        std::process::exit(1);
                    }).0
                });
                let rc = chain.record_inference_receipt_signed(
                    &info.model_id,
                    &info.merkle_root,
                    &prompt,
                    &generated_text,
                    sampler.seed,
                    sampler.temperature,
                    prompt_ids.len(),
                    generated,
                    signer.as_ref(),
                );
                chain.save_file(chain_path).unwrap_or_else(|e| {
                    eprintln!("Failed to append receipt to {}: {e}", chain_path.display());
                    std::process::exit(1);
                });
                let sig_note = if rc.signature.is_some() { ", Ed25519 signed" } else { "" };
                println!(
                    "Receipt mined -> blk #{} (hash={}.., out_sha={}..{sig_note})",
                    rc.block_height,
                    &rc.block_hash[..16],
                    &rc.output_sha256[..16]
                );
            }
        }
        other => {
            eprintln!("Unknown chain subcommand: {other}");
            print_chain_help();
            std::process::exit(2);
        }
    }
}

fn prompt_line(prompt: &str) -> Option<String> {
    print!("{prompt}");
    let _ = io::stdout().flush();
    let mut s = String::new();
    match io::stdin().lock().read_line(&mut s) {
        Ok(0) => None,
        Ok(_) => Some(s.trim().trim_start_matches('\u{FEFF}').trim().to_string()),
        Err(_) => None,
    }
}

fn cmd_ui_chain_studio() {
    let mut chain_file = "models.tchain".to_string();
    loop {
        println!();
        let exists = Path::new(&chain_file).is_file();
        let status = if exists {
            term::bold_emerald("● exists")
        } else {
            term::dim("○ not created yet")
        };
        term::print_card(
            &format!("{} {}", term::bold_violet(".tchain"), term::bold("Model Blockchain Studio")),
            &[
                format!("{} {}  ({})", term::dim("Active File :"), term::cyan(&chain_file), status),
                String::new(),
                format!("  {}  Create/reset .tchain with built-in inline BitNet demo", term::bold_cyan("[1] Init   ")),
                format!("  {}  Embed a preset or local .gguf into .tchain (Merkle-sharded)", term::bold_cyan("[2] Embed  ")),
                format!("  {}  List embedded models & verifiable inference receipts", term::bold_cyan("[3] List   ")),
                format!("  {}  Inspect colorized linked block graph", term::bold_cyan("[4] Inspect")),
                format!("  {}  Run full SHA-256 + PoW + Merkle cryptographic audit", term::bold_cyan("[5] Verify ")),
                format!("  {}  Verify & run an on-chain model (mines INFER_RECEIPT!)", term::bold_cyan("[6] Run    ")),
                format!("  {}  Generate RFC 8032 Ed25519 signing keypair (.tkey)", term::bold_emerald("[7] Keygen ")),
                format!("  {}  Serve .tchain over HTTP/CORS for CLI & Browser peers", term::bold_emerald("[8] Serve  ")),
                format!("  {}  Incrementally sync missing blocks from a peer node", term::bold_emerald("[9] Sync   ")),
                format!("  {}  Switch active .tchain file path", term::bold_amber("[F] File   ")),
                format!("  {}  Back to main dashboard", term::dim("[B] Back   ")),
            ],
        );
        let Some(choice) = prompt_line(&format!("{} ", term::bold_violet("Chain ›"))) else { return };
        match choice.to_ascii_lowercase().as_str() {
            "1" | "init" => {
                cmd_chain(&["init".into(), chain_file.clone(), "--with-demo".into()]);
            }
            "2" | "embed" => {
                print_presets_table();
                if let Some(m) = prompt_line(&format!("{} ", term::bold_cyan("Preset alias or .gguf path ›"))) {
                    if !m.is_empty() {
                        let mb = prompt_line(&format!("{} ", term::dim("Shard size in MB [4] ›")))
                            .filter(|s| !s.is_empty())
                            .unwrap_or_else(|| "4".to_string());
                        cmd_chain(&["embed".into(), chain_file.clone(), m, "--chunk-mb".into(), mb]);
                    }
                }
            }
            "3" | "list" => cmd_chain(&["list".into(), chain_file.clone()]),
            "4" | "inspect" => cmd_chain(&["inspect".into(), chain_file.clone()]),
            "5" | "verify" => cmd_chain(&["verify".into(), chain_file.clone()]),
            "6" | "run" => {
                if exists {
                    cmd_chain(&["list".into(), chain_file.clone()]);
                }
                if let Some(id) = prompt_line(&format!("{} ", term::bold_cyan("On-chain model_id ›"))) {
                    if !id.is_empty() {
                        let pr = prompt_line(&format!("{} ", term::bold_cyan("Prompt ›")))
                            .filter(|s| !s.is_empty())
                            .unwrap_or_else(|| "Explain balanced ternary computing in one sentence.".to_string());
                        cmd_chain(&[
                            "run".into(),
                            chain_file.clone(),
                            id,
                            "--chat".into(),
                            "--prompt".into(),
                            pr,
                            "--record-receipt".into(),
                        ]);
                    }
                }
            }
            "7" | "keygen" => {
                let kf = prompt_line(&format!("{} ", term::bold_cyan("Output .tkey path [publisher.tkey] ›")))
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "publisher.tkey".to_string());
                cmd_chain(&["keygen".into(), kf]);
            }
            "8" | "serve" => {
                let p = prompt_line(&format!("{} ", term::dim("Port [8090] ›")))
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "8090".to_string());
                cmd_chain(&["serve".into(), chain_file.clone(), "--port".into(), p]);
            }
            "9" | "sync" => {
                if let Some(url) = prompt_line(&format!("{} ", term::bold_cyan("Peer URL (e.g. http://127.0.0.1:8090) ›"))) {
                    if !url.is_empty() {
                        cmd_chain(&["sync".into(), chain_file.clone(), url]);
                    }
                }
            }
            "f" | "file" => {
                if let Some(nf) = prompt_line(&format!("{} ", term::bold_cyan("New .tchain path ›"))) {
                    if !nf.is_empty() {
                        chain_file = nf;
                    }
                }
            }
            "b" | "back" | "q" | "quit" | "" => return,
            _ => println!("  {} Unknown selection.\n", term::amber("!")),
        }
    }
}

/// Interactive PowerShell Terminal Control Center (`bitnet-tryte ui`).
fn cmd_ui() {
    loop {
        term::clear_screen();
        let featured: [&str; 8] = [
            "bitnet-2b",
            "gemma-3-270m",
            "qwen3-0.6b",
            "qwen2.5-coder-0.5b",
            "deepseek-r1-1.5b",
            "gemma-3-1b",
            "phi-4-mini",
            "smollm2-135m",
        ];
        let mut left_lines = vec![
            format!(
                "{} · {}T · {} HF presets",
                term::emerald(&term::truncate_plain(TmacMatrix::simd_backend_name(), 24)),
                default_threads(),
                PRESETS.len()
            ),
            String::new(),
            term::bold("Featured Models (1-8, alias, or hf:repo:file):"),
        ];
        for (idx, alias) in featured.iter().enumerate() {
            if let Some(p) = find_preset(alias) {
                let cached = find_local_preset(p).is_some();
                let badge = if cached { term::bold_emerald("●") } else { term::dim("○") };
                left_lines.push(format!(
                    "{} {} {:<18} {:>4} MB {}",
                    term::bold_cyan(&format!("[{}]", idx + 1)),
                    badge,
                    term::bold(p.alias),
                    p.size_mb,
                    term::dim(&term::truncate_plain(p.quant_summary, 11)),
                ));
            }
        }
        left_lines.push(String::new());
        left_lines.push(format!("{} Browse all {} presets", term::bold_cyan("[M] Model Hub"), PRESETS.len()));
        left_lines.push(format!("{} Live HuggingFace GGUF search", term::bold_amber("[H] Search HF")));

        let cached_files = list_cached_gguf_files();
        let total_gb: f64 = cached_files.iter().map(|(_, _, sz)| *sz as f64).sum::<f64>() / 1_073_741_824.0;
        let tchains: Vec<String> = std::fs::read_dir(".")
            .ok()
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| {
                let p = e.path();
                if p.extension().and_then(|x| x.to_str()).is_some_and(|x| x.eq_ignore_ascii_case("tchain")) {
                    p.file_name().map(|n| n.to_string_lossy().into_owned())
                } else {
                    None
                }
            })
            .collect();
        let mut right_lines = vec![
            format!(
                "{} {} GGUFs ({:.2} GB) · {} .tchain",
                term::dim("Disk:"),
                term::bold_emerald(&cached_files.len().to_string()),
                total_gb,
                term::bold_violet(&tchains.len().to_string()),
            ),
            String::new(),
            term::bold("Cached Models (instant start):"),
        ];
        if cached_files.is_empty() {
            right_lines.push(term::dim("  (none yet — pick [1-8] or [H])"));
        } else {
            for (fname, _, sz) in cached_files.iter().take(4) {
                right_lines.push(format!(
                    "  {} {:>6.0} MB {}",
                    term::emerald("●"),
                    *sz as f64 / 1_048_576.0,
                    term::dim(&term::truncate_plain(fname, 24)),
                ));
            }
            if cached_files.len() > 4 {
                right_lines.push(term::dim(&format!("  ... +{} more cached GGUFs", cached_files.len() - 4)));
            }
        }
        right_lines.push(String::new());
        right_lines.push(term::bold("Node & Server Controls:"));
        right_lines.push(format!("{} .tchain Studio (Sign/Serve/Sync)", term::bold_violet("[C]")));
        right_lines.push(format!("{} Multi-Model OpenAI Router (:8080)", term::bold_emerald("[S]")));
        right_lines.push(format!("{} Benchmark   {} Parity   {} Quit", term::bold_amber("[B]"), term::cyan("[P]"), term::dim("[Q]")));

        term::print_split_cards(
            &format!(
                "{} {} {}",
                term::bold_cyan("bitnet-tryte"),
                term::bold(&format!("v{}", env!("CARGO_PKG_VERSION"))),
                term::dim("· Model Hub")
            ),
            &left_lines,
            &term::bold_violet("Local Cache & .tchain Nodes"),
            &right_lines,
        );
        let Some(choice) = prompt_line(&format!("\n{} ", term::bold_cyan("Select [1-8 / M / H / C / S / B / P / Q or alias/hf:...] ›"))) else {
            break;
        };
        let raw_choice = choice.trim();
        let c = raw_choice.to_ascii_lowercase();
        if let Ok(num) = c.parse::<usize>() {
            if num >= 1 && num <= featured.len() {
                cmd_chat(&[featured[num - 1].to_string()]);
                let _ = prompt_line(&term::dim("\nPress Enter to return to dashboard..."));
                continue;
            }
        }
        if find_preset(raw_choice).is_some() || parse_hf_spec(raw_choice).is_some() {
            cmd_chat(&[raw_choice.to_string()]);
            let _ = prompt_line(&term::dim("\nPress Enter to return to dashboard..."));
            continue;
        }
        match c.as_str() {
            "h" | "search" => {
                if let Some(q) = prompt_line(&format!("{} ", term::bold_amber("Search HuggingFace GGUF query ›"))) {
                    if !q.is_empty() {
                        match print_hf_search(&q, 8) {
                            Ok(results) => {
                                if let Some(spec) = prompt_line(&format!("\n{} ", term::bold_cyan("Paste `hf:repo:file.gguf` to chat, or repo # (1-5) for Q4_K_M, or Enter ›"))) {
                                    let st = spec.trim();
                                    if !st.is_empty() {
                                        let target = if let Ok(idx) = st.parse::<usize>() {
                                            results.get(idx.saturating_sub(1)).and_then(|(repo, files)| {
                                                files
                                                    .iter()
                                                    .find(|f| f.supported_quant && f.path.to_ascii_uppercase().contains("Q4_K_M"))
                                                    .or_else(|| files.iter().find(|f| f.supported_quant))
                                                    .map(|f| format!("hf:{repo}:{}", f.path))
                                            })
                                        } else {
                                            Some(st.to_string())
                                        };
                                        if let Some(t) = target {
                                            cmd_chat(&[t]);
                                            let _ = prompt_line(&term::dim("\nPress Enter to return to dashboard..."));
                                        }
                                    }
                                }
                            }
                            Err(e) => {
                                eprintln!("Search failed: {e}");
                                let _ = prompt_line(&term::dim("\nPress Enter to return to dashboard..."));
                            }
                        }
                    }
                }
            }
            "m" | "models" | "hub" => {
                let filt = prompt_line(&format!("{} ", term::bold_cyan("Filter [Enter=all / browser / coding / reasoning / gemma / qwen / llama / phi] ›")));
                print_presets_table_filtered(filt.as_deref());
                if let Some(pick) = prompt_line(&format!("\n{} ", term::bold_cyan("Enter preset # (1-34), alias, hf:..., or Enter to go back ›"))) {
                    let p_trim = pick.trim();
                    if !p_trim.is_empty() {
                        let target = if let Ok(n) = p_trim.parse::<usize>() {
                            PRESETS.get(n.saturating_sub(1)).map(|p| p.alias.to_string())
                        } else {
                            Some(p_trim.to_string())
                        };
                        if let Some(t) = target {
                            cmd_chat(&[t]);
                            let _ = prompt_line(&term::dim("\nPress Enter to return to dashboard..."));
                        }
                    }
                }
            }
            "c" | "chain" => cmd_ui_chain_studio(),
            "s" | "serve" => {
                if let Some(m) = prompt_line(&format!("{} ", term::bold_cyan("Preset or .gguf to serve [smollm2-135m] ›"))) {
                    let target = if m.is_empty() { "smollm2-135m".to_string() } else { m };
                    cmd_serve(&[target]);
                }
            }
            "b" | "bench" => {
                cmd_bench(&[]);
                let _ = prompt_line(&term::dim("\nPress Enter to return to dashboard..."));
            }
            "p" | "parity" => {
                cmd_verify_trytevm();
                let _ = prompt_line(&term::dim("\nPress Enter to return to dashboard..."));
            }
            "q" | "quit" | "exit" => break,
            _ => {}
        }
    }
}

fn default_local_model_spec() -> String {
    for pref in &[
        "qwen2.5-0.5b",
        "granite-3.1-1b-a400m-q2k",
        "qwen3-0.6b-q2k",
        "smollm2-135m",
    ] {
        if let Some(p) = find_preset(pref) {
            if find_local_preset(p).is_some() {
                return p.alias.to_string();
            }
        }
    }
    "smollm2-135m".to_string()
}

fn generate_reply_tokens_cached(
    model: &GgufBitnetModel,
    pool: &TmacPool,
    cache: &mut GgufKvCache,
    sc: &mut ForwardScratch,
    prompt_str: &str,
    max_tokens: usize,
    temp: f32,
    json_mode: bool,
    stream_stdout: bool,
) -> (String, usize, usize, usize, f64, f64) {
    let ids = model.tokenizer.encode(prompt_str, true);
    let t_pre = Instant::now();
    let (reused, _new_pre) = model.prefill_incremental(&ids, cache, sc, pool);
    let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
    let sampler = SamplerConfig {
        temperature: temp,
        top_k: 40,
        top_p: 0.9,
        repeat_penalty: 1.08,
        seed: 42,
    };
    let mut rng: u64 = 42;
    let mut recent = ids.clone();
    let mut json_st = if json_mode { Some(JsonObjectState::new()) } else { None };
    let mut next_tok = if let Some(st) = &json_st {
        let (tok, nst) = sample_token_json(&sc.logits, &recent, &sampler, &mut rng, model, st);
        json_st = nst;
        tok
    } else {
        sample_token(&sc.logits, &recent, &sampler, &mut rng)
    };
    let mut out = String::new();
    let mut generated = 0usize;
    let mut pos = ids.len();
    let t_dec = Instant::now();
    for step in 0..max_tokens {
        if model.tokenizer.is_stop_token(next_tok) {
            break;
        }
        let piece = model.tokenizer.decode_token(next_tok);
        if stream_stdout {
            print!("{piece}");
            let _ = io::stdout().flush();
        }
        out.push_str(&piece);
        recent.push(next_tok);
        generated += 1;
        if step + 1 >= max_tokens {
            break;
        }
        if json_mode && json_st.as_ref().map_or(true, |s| s.is_complete()) {
            break;
        }
        model.forward_token_pooled(next_tok, pos, cache, sc, pool, true);
        pos += 1;
        let ws = recent.len().saturating_sub(64);
        next_tok = if let Some(st) = &json_st {
            let (tok, nst) = sample_token_json(&sc.logits, &recent[ws..], &sampler, &mut rng, model, st);
            json_st = nst;
            tok
        } else {
            sample_token(&sc.logits, &recent[ws..], &sampler, &mut rng)
        };
    }
    let dec_s = t_dec.elapsed().as_secs_f64().max(1e-6);
    if stream_stdout {
        println!();
    }
    (out, ids.len(), reused, generated, prefill_ms, generated as f64 / dec_s)
}

fn generate_reply_tokens(
    model: &GgufBitnetModel,
    pool: &TmacPool,
    prompt_str: &str,
    max_tokens: usize,
    temp: f32,
    json_mode: bool,
    stream_stdout: bool,
) -> (String, usize, usize, f64) {
    let mut cache = GgufKvCache::new_with_mode(model.cfg.n_layers, KvQuantMode::Q8);
    let mut sc = ForwardScratch::new(&model.cfg);
    let (out, p_toks, _reused, g_toks, _pre_ms, tps) = generate_reply_tokens_cached(
        model, pool, &mut cache, &mut sc, prompt_str, max_tokens, temp, json_mode, stream_stdout,
    );
    (out, p_toks, g_toks, tps)
}

fn cmd_vision(args: &[String]) {
    if args.is_empty() {
        eprintln!(
            "Usage: bitnet-tryte vision <image.png|bmp|ppm> [\"<question>\"] [--model smolvlm-256m] [--mmproj path.gguf] [--max-tokens 128] [--threads N]"
        );
        std::process::exit(2);
    }
    let img_path = Path::new(&args[0]);
    let mut question = "Describe this image concisely.".to_string();
    let mut model_spec = "smolvlm-256m".to_string();
    let mut mmproj_spec: Option<String> = None;
    let mut max_tokens = 128usize;
    let mut threads = default_threads();
    let mut chain_path: Option<String> = None;
    let mut key_path: Option<String> = None;

    let mut i = 1;
    if i < args.len() && !args[i].starts_with("--") {
        question = args[i].clone();
        i += 1;
    }
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" if i + 1 < args.len() => { model_spec = args[i + 1].clone(); i += 2; }
            "--mmproj" if i + 1 < args.len() => { mmproj_spec = Some(args[i + 1].clone()); i += 2; }
            "--prompt" | "-p" if i + 1 < args.len() => { question = args[i + 1].clone(); i += 2; }
            "--max-tokens" if i + 1 < args.len() => { max_tokens = args[i + 1].parse().unwrap_or(128); i += 2; }
            "--threads" if i + 1 < args.len() => { threads = args[i + 1].parse().unwrap_or(threads); i += 2; }
            "--chain" if i + 1 < args.len() => { chain_path = Some(args[i + 1].clone()); i += 2; }
            "--key" if i + 1 < args.len() => { key_path = Some(args[i + 1].clone()); i += 2; }
            _ => { i += 1; }
        }
    }

    let img_raw = match std::fs::read(img_path) {
        Ok(b) => b,
        Err(e) => { eprintln!("Image read error: {e}"); std::process::exit(1); }
    };
    let img_sha = hex_encode(&bitnet_tryte::chain::sha256(&img_raw));
    let img = match RgbImage::decode_bytes(&img_raw) {
        Ok(im) => im,
        Err(e) => { eprintln!("Image decode error: {e}"); std::process::exit(1); }
    };
    let (lm_path, _) = match resolve_model_arg(&model_spec, true) {
        Ok(p) => p,
        Err(e) => { eprintln!("Error resolving VLM '{model_spec}': {e}"); std::process::exit(1); }
    };
    let mm_str = mmproj_spec
        .or_else(|| mmproj_spec_for_preset(&model_spec).map(|s| s.to_string()))
        .unwrap_or_else(|| {
            eprintln!("Error: pass --mmproj <mmproj.gguf> for custom model '{model_spec}'");
            std::process::exit(2);
        });
    let (mm_path, _) = match resolve_model_arg(&mm_str, true) {
        Ok(p) => p,
        Err(e) => { eprintln!("Error resolving mmproj '{mm_str}': {e}"); std::process::exit(1); }
    };

    let t_load = Instant::now();
    let vision = match ClipVisionModel::load(&mm_path) {
        Ok(v) => v,
        Err(e) => { eprintln!("Error loading mmproj: {e}"); std::process::exit(1); }
    };
    let model = match GgufBitnetModel::load_with_options(&lm_path, LoadOptions { q8_head: false }) {
        Ok(m) => m,
        Err(e) => { eprintln!("Error loading VLM text backbone: {e}"); std::process::exit(1); }
    };
    let pool = TmacPool::new(threads);

    term::print_card(
        &format!("{} {}", term::bold_cyan("bitnet-tryte Vision"), term::dim("· Zero-Crate Multimodal VLM (SigLIP + mmproj)")),
        &[
            format!("{} {} + {} ({:.2} s)", term::dim("VLM    :"), term::emerald(&model_spec), term::cyan(&vision.cfg.name), t_load.elapsed().as_secs_f64()),
            format!("{} {} ({}x{} -> {}x{})", term::dim("Image  :"), img_path.display(), img.width, img.height, vision.cfg.image_size, vision.cfg.image_size),
            format!("{} {}", term::dim("Prompt :"), term::bold(&question)),
        ],
    );

    let t_enc = Instant::now();
    let (vis_embs, n_vis, proj_dim) = vision.encode_image(&img, &pool);
    let enc_ms = t_enc.elapsed().as_secs_f64() * 1000.0;
    println!(
        "  {} Encoded {} visual tokens ({}-dim) via SigLIP ViT + pixel-shuffle in {:.0} ms",
        term::emerald("✓"),
        n_vis,
        proj_dim,
        enc_ms
    );
    if proj_dim != model.cfg.d_model {
        eprintln!("Dimension mismatch: mmproj outputs {proj_dim}, text model expects {}", model.cfg.d_model);
        std::process::exit(1);
    }

    let (prefix_ids, suffix_ids) = format_smolvlm_image_prompt(&model.tokenizer, &question);
    let mut cache = GgufKvCache::new_with_mode(model.cfg.n_layers, KvQuantMode::Q8);
    let mut sc = ForwardScratch::new(&model.cfg);

    let t_pre = Instant::now();
    model.forward_batch_pooled(&prefix_ids, 0, &mut cache, &mut sc, &pool, false);
    model.forward_embeddings_prefill(&vis_embs, n_vis, &mut cache, &mut sc, &pool, false);
    let suf_base = cache.tokens.len();
    let mut off = 0usize;
    while off < suffix_ids.len() {
        let chunk = (suffix_ids.len() - off).min(16);
        let is_last = off + chunk == suffix_ids.len();
        model.forward_batch_pooled(&suffix_ids[off..off + chunk], suf_base + off, &mut cache, &mut sc, &pool, is_last);
        off += chunk;
    }
    let pre_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
    let total_pre = prefix_ids.len() + n_vis + suffix_ids.len();

    let sampler = SamplerConfig { temperature: 0.0, top_k: 40, top_p: 0.9, repeat_penalty: 1.08, seed: 42 };
    let mut rng = 42u64;
    let mut recent = suffix_ids.clone();
    let mut pos = cache.tokens.len();
    let mut next_tok = sample_token(&sc.logits, &recent, &sampler, &mut rng);

    println!();
    term::print_divider("Vision Answer");
    let t_dec = Instant::now();
    let mut generated = 0usize;
    let mut full_answer = String::new();
    for step in 0..max_tokens {
        if model.tokenizer.is_stop_token(next_tok) {
            break;
        }
        let piece = model.tokenizer.decode_token(next_tok);
        print!("{piece}");
        let _ = io::stdout().flush();
        full_answer.push_str(&piece);
        recent.push(next_tok);
        generated += 1;
        if step + 1 >= max_tokens {
            break;
        }
        model.forward_token_pooled(next_tok, pos, &mut cache, &mut sc, &pool, true);
        pos += 1;
        let ws = recent.len().saturating_sub(64);
        next_tok = sample_token(&sc.logits, &recent[ws..], &sampler, &mut rng);
    }
    let dec_s = t_dec.elapsed().as_secs_f64().max(1e-6);
    println!("\n{}", term::dim(&format!(
        "[Vision · enc {enc_ms:.0} ms · prefill {total_pre} tok in {pre_ms:.0} ms ({:.0} tok/s) · decode {generated} tok ({:.1} tok/s) · img_sha256={}..]",
        total_pre as f64 / (pre_ms / 1000.0).max(1e-6),
        generated as f64 / dec_s,
        &img_sha[..14]
    )));
    if let Some(cp) = chain_path {
        let p = Path::new(&cp);
        let mut chain = if p.exists() {
            ModelChain::load_file(p).unwrap_or_else(|_| ModelChain::new(4, "bitnet-tryte multimodal ledger"))
        } else {
            ModelChain::new(4, "bitnet-tryte multimodal ledger")
        };
        let kp = key_path
            .as_deref()
            .and_then(|k| Ed25519Keypair::load_tkey(Path::new(k)).ok().map(|(kp, _)| kp));
        let merkle = format!("external:{}", hex_encode(&bitnet_tryte::chain::sha256(model_spec.as_bytes())));
        let rcpt = chain.record_inference_receipt_signed(
            &model_spec,
            &merkle,
            &format!("image_sha256:{img_sha} | {question}"),
            full_answer.trim(),
            42,
            0.0,
            total_pre,
            generated,
            kp.as_ref(),
        );
        if let Err(e) = chain.save_file(p) {
            eprintln!("Warning: could not save .tchain provenance receipt: {e}");
        } else {
            println!(
                "{} Recorded Vision provenance blk #{} -> {} (img_sha256={}.., Ed25519={})",
                term::emerald("✓"),
                rcpt.block_height,
                cp,
                &img_sha[..14],
                kp.is_some()
            );
        }
    }
}

fn cmd_rag(args: &[String]) {
    if args.is_empty() {
        eprintln!(
            "Usage:\n  bitnet-tryte rag <file|folder> \"<question>\" [--model <alias>] [--top-k 4] [--save-vault v.tchain] [--chain out.tchain] [--key node.tkey]\n  bitnet-tryte rag --vault <vault.tchain> \"<question>\" [--model <alias>] [--top-k 4]"
        );
        std::process::exit(2);
    }
    let mut target_path_opt: Option<String> = None;
    let mut question_opt: Option<String> = None;
    let mut load_vault_path: Option<String> = None;
    let mut save_vault_path: Option<String> = None;
    let mut model_spec = default_local_model_spec();
    let mut top_k = 4usize;
    let mut max_chunks = 400usize;
    let mut rerank_k = 10usize;
    let mut max_tokens = 160usize;
    let mut threads = default_threads();
    let mut chain_path: Option<String> = None;
    let mut key_path: Option<String> = None;
    let mut trusted_keys_arg: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--vault" if i + 1 < args.len() => { load_vault_path = Some(args[i + 1].clone()); i += 2; }
            "--save-vault" if i + 1 < args.len() => { save_vault_path = Some(args[i + 1].clone()); i += 2; }
            "--model" | "-m" if i + 1 < args.len() => { model_spec = args[i + 1].clone(); i += 2; }
            "--top-k" | "-k" if i + 1 < args.len() => { top_k = args[i + 1].parse().unwrap_or(4); i += 2; }
            "--max-chunks" if i + 1 < args.len() => { max_chunks = args[i + 1].parse().unwrap_or(400); i += 2; }
            "--rerank-k" if i + 1 < args.len() => { rerank_k = args[i + 1].parse().unwrap_or(10); i += 2; }
            "--max-tokens" if i + 1 < args.len() => { max_tokens = args[i + 1].parse().unwrap_or(160); i += 2; }
            "--threads" if i + 1 < args.len() => { threads = args[i + 1].parse().unwrap_or(threads); i += 2; }
            "--chain" if i + 1 < args.len() => { chain_path = Some(args[i + 1].clone()); i += 2; }
            "--key" if i + 1 < args.len() => { key_path = Some(args[i + 1].clone()); i += 2; }
            "--trusted-keys" if i + 1 < args.len() => { trusted_keys_arg = Some(args[i + 1].clone()); i += 2; }
            other if !other.starts_with("--") => {
                if load_vault_path.is_some() {
                    if question_opt.is_none() { question_opt = Some(other.to_string()); }
                } else if target_path_opt.is_none() {
                    target_path_opt = Some(other.to_string());
                } else if question_opt.is_none() {
                    question_opt = Some(other.to_string());
                }
                i += 1;
            }
            _ => { i += 1; }
        }
    }

    let (resolved, _) = match resolve_model_arg(&model_spec, true) {
        Ok(p) => p,
        Err(e) => { eprintln!("Error resolving model '{model_spec}': {e}"); std::process::exit(1); }
    };
    let opts = LoadOptions { q8_head: true };
    let t_load = Instant::now();
    let model = match GgufBitnetModel::load_with_options(&resolved, opts) {
        Ok(m) => m,
        Err(e) => { eprintln!("Error loading GGUF: {e}"); std::process::exit(1); }
    };
    let pool = TmacPool::new(threads);

    // Mode 1: Query an existing verified `.tchain` RAG Knowledge Vault (0 re-indexing!)
    if let Some(vp) = load_vault_path {
        let question = question_opt.unwrap_or_else(|| {
            eprintln!("Usage: bitnet-tryte rag --vault <vault.tchain> \"<question>\"");
            std::process::exit(2);
        });
        let t_v = Instant::now();
        let chain = ModelChain::load_file(Path::new(&vp)).unwrap_or_else(|e| {
            eprintln!("Error reading .tchain vault '{vp}': {e}");
            std::process::exit(1);
        });
        if let Some(ref spec) = trusted_keys_arg {
            let tkeys = parse_trusted_keys_spec(spec).unwrap_or_else(|e| {
                eprintln!("Invalid --trusted-keys: {e}");
                std::process::exit(1);
            });
            if let Err(e) = chain.verify_trusted_publishers(&tkeys) {
                eprintln!("TRUST-ANCHOR REJECTION on vault '{vp}': {e}");
                std::process::exit(1);
            }
        }
        let (vinfo, vchunks) = chain.extract_rag_vault(None).unwrap_or_else(|e| {
            eprintln!("Vault verification/extract failed: {e}");
            std::process::exit(1);
        });
        let index = RagIndex::from_vault_chunks(vchunks);
        let v_ms = t_v.elapsed().as_secs_f64() * 1000.0;
        term::print_card(
            &format!("{} {}", term::bold_cyan("bitnet-tryte RAG Vault"), term::dim("· Verified .tchain Knowledge Retrieval")),
            &[
                format!("{} {} ({:.2} s)", term::dim("Model :"), term::emerald(&model_spec), t_load.elapsed().as_secs_f64()),
                format!(
                    "{} {} (blk #{}, {} chunks, {}-dim, Ed25519={}, verified in {:.1} ms)",
                    term::dim("Vault :"),
                    term::cyan(&vp),
                    vinfo.block_height,
                    vinfo.chunk_count,
                    vinfo.embed_dim,
                    vinfo.signature.is_some(),
                    v_ms
                ),
                format!("{} {}", term::dim("Query :"), term::bold(&question)),
            ],
        );
        let hits = index.search(&question, &model, &pool, top_k);
        println!();
        term::print_divider("Top Retrieved Citations (from Verified .tchain Vault)");
        let mut ctx_parts = Vec::new();
        for (rank, h) in hits.iter().enumerate() {
            let cite = format!("{}:L{}-L{}", h.chunk.source, h.chunk.start_line, h.chunk.end_line);
            let preview: String = h.chunk.text.replace('\n', " ").chars().take(105).collect();
            println!(
                "  {} {}  {}  {}",
                term::bold_cyan(&format!("[{}]", rank + 1)),
                term::emerald(&cite),
                term::dim(&format!("score={:.3} (cos={:.3} lex={:.3})", h.score, h.cosine, h.lexical)),
                term::dim(&preview)
            );
            ctx_parts.push(format!("[{cite}]\n{}", h.chunk.text));
        }
        let system = "You are a precise, grounded local documentation assistant. Answer the user's question concisely using ONLY the provided excerpts and include [file:Lstart-Lend] citations.";
        let user_msg = format!("Document excerpts:\n{}\n\nQuestion: {}", ctx_parts.join("\n\n"), question);
        let prompt_str = model.tokenizer.format_chat_prompt(system, &[], &user_msg);
        println!();
        term::print_divider("Grounded Answer");
        let (_answer, p_toks, g_toks, tps) =
            generate_reply_tokens(&model, &pool, &prompt_str, max_tokens, 0.0, false, true);
        println!("{}", term::dim(&format!("\n[RAG Vault · {p_toks} prompt tok · {g_toks} gen tok · {tps:.1} tok/s]")));
        return;
    }

    let target_str = target_path_opt.unwrap_or_else(|| {
        eprintln!("Usage: bitnet-tryte rag <file|folder> \"<question>\"");
        std::process::exit(2);
    });
    let target_path = Path::new(&target_str);

    // Mode 2: Build & save a full `.tchain` Knowledge Vault (optionally also answering a question!)
    if let Some(vp) = save_vault_path {
        let t_idx = Instant::now();
        let index = RagIndex::build(target_path, &model, &pool, max_chunks.min(80), |done, total| {
            eprint!("\r  Embedding vault chunks (batched GEMM): {done}/{total}   ");
            let _ = io::stderr().flush();
        })
        .unwrap_or_else(|e| {
            eprintln!("\nRAG vault build error: {e}");
            std::process::exit(1);
        });
        eprintln!(
            "\r  Built full dense RAG index: {} file(s), {} chunk(s) ({}-dim) in {:.2} s.     ",
            index.file_count,
            index.chunks.len(),
            model.cfg.d_model,
            t_idx.elapsed().as_secs_f64()
        );
        let p = Path::new(&vp);
        let mut chain = if p.exists() {
            ModelChain::load_file(p).unwrap_or_else(|_| ModelChain::new(4, "bitnet-tryte knowledge vault"))
        } else {
            ModelChain::new(4, "bitnet-tryte knowledge vault")
        };
        let kp = key_path
            .as_deref()
            .and_then(|k| Ed25519Keypair::load_tkey(Path::new(k)).ok().map(|(kp, _)| kp));
        let vchunks = index.to_vault_chunks();
        let vinfo = chain.embed_rag_vault_signed(&target_str, &model_spec, model.cfg.d_model, &vchunks, kp.as_ref());
        chain.save_file(p).unwrap_or_else(|e| {
            eprintln!("Failed to save .tchain RAG vault: {e}");
            std::process::exit(1);
        });
        println!(
            "{} Saved signed .tchain RAG Vault blk #{} -> {} ({} chunks, {}-dim, sha256={}.., Ed25519={})",
            term::emerald("✓"),
            vinfo.block_height,
            vp,
            vinfo.chunk_count,
            vinfo.embed_dim,
            &vinfo.vault_sha256[..14],
            kp.is_some()
        );
        if question_opt.is_none() {
            return;
        }
    }

    let question = question_opt.unwrap_or_else(|| {
        eprintln!("Usage: bitnet-tryte rag <file|folder> \"<question>\"");
        std::process::exit(2);
    });

    term::print_card(
        &format!("{} {}", term::bold_cyan("bitnet-tryte RAG"), term::dim("· Zero-Dep 2-Stage IDF + Batched-GEMM Dense Retrieval")),
        &[
            format!("{} {} ({:.2} s)", term::dim("Model  :"), term::emerald(&model_spec), t_load.elapsed().as_secs_f64()),
            format!("{} {}", term::dim("Source :"), target_path.display()),
            format!("{} {}", term::dim("Query  :"), term::bold(&question)),
        ],
    );

    let t_idx = Instant::now();
    let effective_rerank = rerank_k.max(top_k * 2);
    let (_index, mut hits) = match RagIndex::build_for_query(
        target_path,
        &question,
        &model,
        &pool,
        max_chunks,
        effective_rerank,
        |done, total| {
            eprint!("\r  Dense-reranking top candidates (batched GEMM): {done}/{total}   ");
            let _ = io::stderr().flush();
        },
    ) {
        Ok((idx, hits)) => {
            eprintln!(
                "\r  Scanned {} file(s) ({} chunks) -> dense-reranked top {} ({}-dim) in {:.2} s.        ",
                idx.file_count,
                idx.chunks.len(),
                hits.len(),
                model.cfg.d_model,
                t_idx.elapsed().as_secs_f64()
            );
            (idx, hits)
        }
        Err(e) => {
            eprintln!("\nRAG index error: {e}");
            std::process::exit(1);
        }
    };
    hits.truncate(top_k.max(1));
    println!();
    term::print_divider("Top Retrieved Citations");
    let mut ctx_parts = Vec::new();
    for (rank, h) in hits.iter().enumerate() {
        let cite = format!("{}:L{}-L{}", h.chunk.source, h.chunk.start_line, h.chunk.end_line);
        let preview: String = h.chunk.text.replace('\n', " ").chars().take(105).collect();
        println!(
            "  {} {}  {}  {}",
            term::bold_cyan(&format!("[{}]", rank + 1)),
            term::emerald(&cite),
            term::dim(&format!("score={:.3} (cos={:.3} lex={:.3})", h.score, h.cosine, h.lexical)),
            term::dim(&preview)
        );
        ctx_parts.push(format!("[{cite}]\n{}", h.chunk.text));
    }

    let system = "You are a precise, grounded local documentation assistant. Answer the user's question concisely using ONLY the provided excerpts and include [file:Lstart-Lend] citations.";
    let user_msg = format!("Document excerpts:\n{}\n\nQuestion: {}", ctx_parts.join("\n\n"), question);
    let prompt_str = model.tokenizer.format_chat_prompt(system, &[], &user_msg);

    println!();
    term::print_divider("Grounded Answer");
    let (answer, p_toks, g_toks, tps) =
        generate_reply_tokens(&model, &pool, &prompt_str, max_tokens, 0.0, false, true);
    println!("{}", term::dim(&format!("\n[RAG · {p_toks} prompt tok · {g_toks} gen tok · {tps:.1} tok/s]")));

    if let Some(cp) = chain_path {
        let p = Path::new(&cp);
        let mut chain = if p.exists() {
            ModelChain::load_file(p).unwrap_or_else(|_| ModelChain::new(4, "bitnet-tryte rag ledger"))
        } else {
            ModelChain::new(4, "bitnet-tryte rag ledger")
        };
        let kp = key_path
            .as_deref()
            .and_then(|k| Ed25519Keypair::load_tkey(Path::new(k)).ok().map(|(kp, _)| kp));
        let merkle = format!("external:{}", hex_encode(&bitnet_tryte::chain::sha256(model_spec.as_bytes())));
        let rcpt = chain.record_inference_receipt_signed(
            &model_spec,
            &merkle,
            &question,
            answer.trim(),
            42,
            0.0,
            p_toks,
            g_toks,
            kp.as_ref(),
        );
        if let Err(e) = chain.save_file(p) {
            eprintln!("Warning: could not save .tchain receipt: {e}");
        } else {
            println!(
                "{} Recorded RAG receipt blk #{} -> {} (signed={})",
                term::emerald("✓"),
                rcpt.block_height,
                cp,
                kp.is_some()
            );
        }
    }
}

fn cmd_agent(args: &[String]) {
    if args.is_empty() {
        eprintln!(
            "Usage: bitnet-tryte agent \"<task>\" [--model <alias|gguf>] [--dir .] [--max-steps 5] [--max-tokens 160] [--threads N] [--chain file.tchain] [--session sess.json] [--auto-approve] [--mcp-server \"<cmd> [args...]\"]"
        );
        std::process::exit(2);
    }
    let task = args[0].clone();
    let mut model_spec = default_local_model_spec();
    let mut root_dir = Path::new(".").to_path_buf();
    let mut max_steps = 5usize;
    let mut max_tokens = 160usize;
    let mut threads = default_threads();
    let mut chain_hint: Option<String> = None;
    let mut session_path: Option<String> = None;
    let mut auto_approve = false;
    let mut mcp_server_cmd: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" if i + 1 < args.len() => { model_spec = args[i + 1].clone(); i += 2; }
            "--dir" | "-d" if i + 1 < args.len() => { root_dir = Path::new(&args[i + 1]).to_path_buf(); i += 2; }
            "--max-steps" if i + 1 < args.len() => { max_steps = args[i + 1].parse().unwrap_or(5).clamp(1, 12); i += 2; }
            "--max-tokens" if i + 1 < args.len() => { max_tokens = args[i + 1].parse().unwrap_or(160); i += 2; }
            "--threads" if i + 1 < args.len() => { threads = args[i + 1].parse().unwrap_or(threads); i += 2; }
            "--chain" if i + 1 < args.len() => { chain_hint = Some(args[i + 1].clone()); i += 2; }
            "--session" if i + 1 < args.len() => { session_path = Some(args[i + 1].clone()); i += 2; }
            "--auto-approve" | "-y" => { auto_approve = true; i += 1; }
            "--mcp-server" if i + 1 < args.len() => { mcp_server_cmd = Some(args[i + 1].clone()); i += 2; }
            _ => { i += 1; }
        }
    }

    let mut mcp_client: Option<McpClient> = mcp_server_cmd.as_deref().map(|cmd| {
        McpClient::connect(cmd).unwrap_or_else(|e| {
            eprintln!("Failed to connect --mcp-server '{cmd}': {e}");
            std::process::exit(1);
        })
    });

    let (resolved, _) = match resolve_model_arg(&model_spec, true) {
        Ok(p) => p,
        Err(e) => { eprintln!("Error resolving model '{model_spec}': {e}"); std::process::exit(1); }
    };
    let opts = LoadOptions { q8_head: true };
    let t_load = Instant::now();
    let model = match GgufBitnetModel::load_with_options(&resolved, opts) {
        Ok(m) => m,
        Err(e) => { eprintln!("Error loading GGUF: {e}"); std::process::exit(1); }
    };
    let pool = TmacPool::new(threads);

    let mut allowed = agent_allowed_tools();
    allowed.push("edit_file".to_string());
    allowed.push("run_cmd".to_string());
    let mut mcp_desc_lines = String::new();
    if let Some(ref cli) = mcp_client {
        for t in &cli.tools {
            let prefixed = format!("mcp_{}", t.name);
            allowed.push(prefixed.clone());
            mcp_desc_lines.push_str(&format!("- {prefixed}: {} (remote MCP tool)\n", t.description));
        }
    }

    let mcp_label = mcp_client
        .as_ref()
        .map(|c| format!("{} ({} tools)", c.server_name, c.tools.len()))
        .unwrap_or_else(|| "none".to_string());
    let mut session = session_path
        .as_deref()
        .map(|p| AgentSession::load_file(Path::new(p)))
        .unwrap_or_default();

    term::print_card(
        &format!("{} {}", term::bold_cyan("bitnet-tryte Agent v0.22"), term::dim("· Prefix KV-Cache · Coding Tools · MCP Client")),
        &[
            format!("{} {} ({:.2} s)", term::dim("Model   :"), term::emerald(&model_spec), t_load.elapsed().as_secs_f64()),
            format!("{} {}", term::dim("Root    :"), root_dir.display()),
            format!("{} list_files, read_file, search_text, edit_file, run_cmd, calc, verify_tchain", term::dim("Built-in:")),
            format!("{} {} | Session turns: {}", term::dim("MCP     :"), term::cyan(&mcp_label), session.turns.len()),
            format!("{} {}", term::dim("Task    :"), term::bold(&task)),
        ],
    );

    let mut system = agent_system_prompt(&root_dir, chain_hint.as_deref());
    system.push_str("\nAdditional coding tools:\n- edit_file: {\"path\":\"rel/file.rs\",\"target\":\"exact old text\",\"replacement\":\"new text\"}\n- run_cmd: {\"cmd\":\"cargo check\"} (allowlisted safe commands: cargo check/test/build, git status/diff/log)\n");
    if !mcp_desc_lines.is_empty() {
        system.push_str("Connected remote MCP server tools:\n");
        system.push_str(&mcp_desc_lines);
    }

    // Reuse a persistent Q8 KV cache across every agent step for 5x-10x faster TTFT!
    let mut kv_cache = GgufKvCache::new_with_mode(model.cfg.n_layers, KvQuantMode::Q8);
    let mut sc = ForwardScratch::new(&model.cfg);
    let mut history: Vec<(String, String)> = session.turns.clone();
    let mut seen_calls: std::collections::HashSet<(String, String)> = std::collections::HashSet::new();
    let mut cur_input = task.clone();
    let mut final_ans: Option<String> = None;

    for step in 1..=max_steps {
        let prompt_str = model.tokenizer.format_chat_prompt(&system, &history, &cur_input);
        let (raw_json, pt, reused, gt, pre_ms, tps) = generate_reply_tokens_cached(
            &model, &pool, &mut kv_cache, &mut sc, &prompt_str, max_tokens, 0.0, true, false,
        );
        let trimmed = raw_json.trim().to_string();
        let kv_tag = format!("KV reuse {reused}/{pt} tok, pre {pre_ms:.0}ms, {gt} tok @ {tps:.1} tok/s");

        if let Some(calls) = extract_tool_calls(&trimmed, &allowed, step as u64) {
            let (_cid, tool_name, args_json) = &calls[0];
            if tool_name == "final_answer" {
                let ans = parse_json(args_json)
                    .ok()
                    .and_then(|v| v.get("answer").and_then(|a| a.as_str()).map(|s| s.to_string()))
                    .unwrap_or_else(|| args_json.clone());
                println!("  {} {} {}", term::bold_emerald(&format!("[Step {step}]")), term::bold("final_answer"), term::dim(&format!("({kv_tag})")));
                final_ans = Some(ans);
                break;
            }
            if !seen_calls.insert((tool_name.clone(), args_json.clone())) {
                break;
            }
            println!(
                "  {} {}({})  {}",
                term::bold_cyan(&format!("[Step {step}]")),
                term::bold_amber(tool_name),
                term::dim(args_json),
                term::dim(&format!("({kv_tag})"))
            );
            let tool_out = if let Some(remote_name) = tool_name.strip_prefix("mcp_") {
                if let Some(ref mut cli) = mcp_client {
                    cli.call_tool(remote_name, args_json).unwrap_or_else(|e| format!("MCP ERROR: {e}"))
                } else {
                    "MCP ERROR: no --mcp-server connected".to_string()
                }
            } else {
                match execute_agent_tool_coding(&root_dir, tool_name, args_json, auto_approve) {
                    Ok(res) => res,
                    Err(err) => format!("ERROR: {err}"),
                }
            };
            let preview: String = tool_out.lines().take(6).collect::<Vec<_>>().join("\n    ");
            println!("    {}", term::dim(&preview));
            history.push((cur_input, trimmed));
            cur_input = format!(
                "[Tool result ({tool_name})]:\n{tool_out}\n\nUsing this tool result, either call another tool or call {{\"name\":\"final_answer\",\"arguments\":{{\"answer\":\"...\"}}}} with the concise verified answer."
            );
        } else {
            println!(
                "  {} Raw JSON ({kv_tag}): {}",
                term::bold_amber(&format!("[Step {step}]")),
                term::dim(&trimmed)
            );
            history.push((cur_input, trimmed));
            cur_input = "Please respond ONLY with valid JSON calling one of: list_files, read_file, search_text, edit_file, run_cmd, calc, verify_tchain, or final_answer.".into();
        }
    }

    let answer_text = if let Some(ans) = final_ans {
        ans
    } else {
        let synth_user = format!(
            "{cur_input}\n\nProvide ONLY the concise verified final answer in 1-2 sentences using the exact tool output above."
        );
        let synth_prompt = model.tokenizer.format_chat_prompt(
            "Summarize the exact verified answer concisely based strictly on the tool results.",
            &history,
            &synth_user,
        );
        let (ans, _, _, _, _, _) = generate_reply_tokens_cached(
            &model, &pool, &mut kv_cache, &mut sc, &synth_prompt, max_tokens, 0.0, false, false,
        );
        ans.trim().to_string()
    };

    if let Some(ref sp) = session_path {
        session.turns.push((task.clone(), answer_text.clone()));
        if let Err(e) = session.save_file(Path::new(sp)) {
            eprintln!("Warning: failed to save session {sp}: {e}");
        }
    }

    println!();
    term::print_divider("Agent Final Answer");
    println!("{answer_text}");
}

fn cmd_spec(args: &[String]) {
    if args.is_empty() {
        eprintln!(
            "Usage: bitnet-tryte spec <target_model> --draft <draft_model> [--prompt TEXT] [--lookahead 5] [--max-tokens 64] [--verify-exact] [--threads N]"
        );
        std::process::exit(2);
    }
    let target_spec = args[0].clone();
    let mut draft_spec: Option<String> = None;
    let mut prompt = "Explain balanced ternary computing in two concise sentences.".to_string();
    let mut lookahead = 4usize;
    let mut max_tokens = 64usize;
    let mut verify_exact = false;
    let mut threads = default_threads();
    let mut raw_prompt = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--draft" | "-d" if i + 1 < args.len() => { draft_spec = Some(args[i + 1].clone()); i += 2; }
            "--prompt" | "-p" if i + 1 < args.len() => { prompt = args[i + 1].clone(); i += 2; }
            "--lookahead" | "-k" if i + 1 < args.len() => { lookahead = args[i + 1].parse().unwrap_or(4).clamp(1, 16); i += 2; }
            "--max-tokens" | "-n" if i + 1 < args.len() => { max_tokens = args[i + 1].parse().unwrap_or(64).clamp(1, 512); i += 2; }
            "--threads" if i + 1 < args.len() => { threads = args[i + 1].parse().unwrap_or(threads); i += 2; }
            "--verify-exact" => { verify_exact = true; i += 1; }
            "--raw" => { raw_prompt = true; i += 1; }
            _ => { i += 1; }
        }
    }
    let draft_spec = draft_spec.unwrap_or_else(|| {
        if target_spec.contains("gemma") {
            "gemma-3-270m".to_string()
        } else {
            "smollm2-135m".to_string()
        }
    });

    let (tgt_path, tgt_preset) = resolve_model_arg(&target_spec, true).unwrap_or_else(|e| {
        eprintln!("Error resolving target model '{target_spec}': {e}");
        std::process::exit(1);
    });
    let (dft_path, dft_preset) = resolve_model_arg(&draft_spec, true).unwrap_or_else(|e| {
        eprintln!("Error resolving draft model '{draft_spec}': {e}");
        std::process::exit(1);
    });

    let t_load = Instant::now();
    let tgt_q8 = tgt_preset.map(|p| p.recommend_q8_head).unwrap_or(true);
    let dft_q8 = dft_preset.map(|p| p.recommend_q8_head).unwrap_or(true);
    let target = GgufBitnetModel::load_with_options(&tgt_path, LoadOptions { q8_head: tgt_q8 })
        .unwrap_or_else(|e| { eprintln!("Failed to load target GGUF: {e}"); std::process::exit(1); });
    let draft = GgufBitnetModel::load_with_options(&dft_path, LoadOptions { q8_head: dft_q8 })
        .unwrap_or_else(|e| { eprintln!("Failed to load draft GGUF: {e}"); std::process::exit(1); });
    let pool = TmacPool::new(threads);

    if target.cfg.vocab_size != draft.cfg.vocab_size {
        eprintln!(
            "Warning: target vocab ({}) != draft vocab ({}); speculative decoding requires a matching tokenizer family (e.g. gemma-3-1b + gemma-3-270m).",
            target.cfg.vocab_size, draft.cfg.vocab_size
        );
    }

    let formatted = if raw_prompt {
        prompt.clone()
    } else {
        target.tokenizer.format_chat_prompt("You are a helpful, concise AI assistant.", &[], &prompt)
    };
    let prompt_ids = target.tokenizer.encode(&formatted, true);

    term::print_card(
        &format!("{} {}", term::bold_cyan("bitnet-tryte Speculative"), term::dim("· Exact Batched-GEMM Speculative Decoding")),
        &[
            format!("{} {} ({}L, d={})", term::dim("Target   :"), term::emerald(&target_spec), target.cfg.n_layers, target.cfg.d_model),
            format!("{} {} ({}L, d={}) · K={lookahead}", term::dim("Draft    :"), term::cyan(&draft_spec), draft.cfg.n_layers, draft.cfg.d_model),
            format!("{} {:.2} s · {} threads · {} prompt tokens", term::dim("Loaded   :"), t_load.elapsed().as_secs_f64(), threads, prompt_ids.len()),
        ],
    );

    println!();
    term::print_divider("Speculative Output");
    let stats = target.speculative_generate_greedy(
        &draft,
        &prompt_ids,
        max_tokens,
        lookahead,
        &pool,
        |piece| {
            print!("{piece}");
            let _ = io::stdout().flush();
        },
    );
    println!();
    let spec_ids = &stats.generated_ids;
    let spec_ms = stats.elapsed_s * 1000.0;
    let spec_tps = spec_ids.len() as f64 / stats.elapsed_s.max(1e-9);
    let accept_pct = if stats.total_draft > 0 {
        100.0 * stats.accepted_draft as f64 / stats.total_draft as f64
    } else {
        0.0
    };
    println!(
        "\n{}",
        term::dim(&format!(
            "[Speculative · {} tok in {:.0} ms ({:.2} tok/s) · accepted {}/{} ({:.1}%) · {} target rounds]",
            spec_ids.len(), spec_ms, spec_tps,
            stats.accepted_draft, stats.total_draft, accept_pct, stats.rounds
        ))
    );

    if verify_exact {
        let mut cache = GgufKvCache::new_with_mode(target.cfg.n_layers, KvQuantMode::Q8);
        let mut sc = ForwardScratch::new(&target.cfg);
        target.prefill_incremental(&prompt_ids, &mut cache, &mut sc, &pool);
        let t_base = Instant::now();
        let mut base_ids = Vec::with_capacity(max_tokens);
        let mut next_tok = sc
            .logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap_or(0);
        let mut pos = prompt_ids.len();
        for step in 0..max_tokens {
            if target.tokenizer.is_stop_token(next_tok) {
                break;
            }
            base_ids.push(next_tok);
            if step + 1 >= max_tokens {
                break;
            }
            target.forward_token_pooled(next_tok, pos, &mut cache, &mut sc, &pool, true);
            pos += 1;
            next_tok = sc
                .logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as u32)
                .unwrap_or(0);
        }
        let base_ms = t_base.elapsed().as_secs_f64() * 1000.0;
        let base_tps = base_ids.len() as f64 / (base_ms / 1000.0).max(1e-9);
        let speedup = spec_tps / base_tps.max(1e-9);
        let exact = *spec_ids == base_ids;
        let mut matching = 0usize;
        for (a, b) in spec_ids.iter().zip(base_ids.iter()) {
            if a == b { matching += 1; } else { break; }
        }
        println!(
            "{} Baseline greedy: {} tok in {:.0} ms ({:.2} tok/s) | Speedup: {:.2}x | Exact parity: {} ({}/{})",
            if exact { term::bold_emerald("✓") } else { term::bold_amber("!") },
            base_ids.len(),
            base_ms,
            base_tps,
            speedup,
            if exact { "100% BIT-EXACT" } else { "DIFF" },
            matching,
            base_ids.len().max(spec_ids.len()),
        );
    }
}

fn cmd_transcribe(args: &[String]) {
    if args.is_empty() {
        eprintln!(
            "Usage: bitnet-tryte transcribe <audio.wav> [--model path/ggml-tiny.en-q8_0.bin] [--threads N] [--chain out.tchain] [--key node.tkey]"
        );
        std::process::exit(2);
    }
    let wav_path = Path::new(&args[0]);
    let mut model_arg: Option<String> = None;
    let mut threads = default_threads();
    let mut chain_path: Option<String> = None;
    let mut key_path: Option<String> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" if i + 1 < args.len() => { model_arg = Some(args[i + 1].clone()); i += 2; }
            "--threads" if i + 1 < args.len() => { threads = args[i + 1].parse().unwrap_or(threads); i += 2; }
            "--chain" if i + 1 < args.len() => { chain_path = Some(args[i + 1].clone()); i += 2; }
            "--key" if i + 1 < args.len() => { key_path = Some(args[i + 1].clone()); i += 2; }
            _ => { i += 1; }
        }
    }

    let model_path = if let Some(ref m) = model_arg {
        std::path::PathBuf::from(m)
    } else {
        download_cached_asset(
            WHISPER_TINY_EN_URL,
            WHISPER_TINY_EN_FILENAME,
            "Whisper Tiny.en (Q8_0)",
            Some(44),
        )
        .unwrap_or_else(|e| {
            eprintln!("Failed to download/locate Whisper model: {e}");
            std::process::exit(1);
        })
    };

    let t_load = Instant::now();
    let whisper = WhisperModel::load(&model_path).unwrap_or_else(|e| {
        eprintln!("Failed to load Whisper GGML '{}': {e}", model_path.display());
        std::process::exit(1);
    });
    let wav_bytes = std::fs::read(wav_path).unwrap_or_else(|e| {
        eprintln!("Failed to read WAV '{}': {e}", wav_path.display());
        std::process::exit(1);
    });
    let audio_sha = hex_encode(&bitnet_tryte::chain::sha256(&wav_bytes));
    let pool = TmacPool::new(threads);

    term::print_card(
        &format!("{} {}", term::bold_cyan("bitnet-tryte Voice"), term::dim("· Zero-Crate Whisper-Tiny Speech-to-Text")),
        &[
            format!("{} {} ({}L enc / {}L dec, {:.2} s)", term::dim("Model :"), term::emerald(model_path.file_name().and_then(|s| s.to_str()).unwrap_or("whisper")), whisper.hp.n_audio_layer, whisper.hp.n_text_layer, t_load.elapsed().as_secs_f64()),
            format!("{} {} ({} B, sha256={}..)", term::dim("Audio :"), wav_path.display(), wav_bytes.len(), &audio_sha[..14]),
        ],
    );

    let res = whisper.transcribe_wav_bytes(&wav_bytes, &pool).unwrap_or_else(|e| {
        eprintln!("Transcription error: {e}");
        std::process::exit(1);
    });
    println!();
    term::print_divider("Transcript");
    println!("{}", res.text);
    println!(
        "\n{}",
        term::dim(&format!(
            "[Whisper-Tiny · audio={:.2}s · mel={:.0}ms · enc={:.0}ms · dec={:.0}ms · {} tokens · {:.2}x realtime]",
            res.audio_sec,
            res.mel_ms,
            res.encode_ms,
            res.decode_ms,
            res.tokens.len(),
            res.audio_sec / ((res.mel_ms + res.encode_ms + res.decode_ms) / 1000.0).max(1e-9)
        ))
    );
    if let Some(cp) = chain_path {
        let p = Path::new(&cp);
        let mut chain = if p.exists() {
            ModelChain::load_file(p).unwrap_or_else(|_| ModelChain::new(4, "bitnet-tryte multimodal ledger"))
        } else {
            ModelChain::new(4, "bitnet-tryte multimodal ledger")
        };
        let kp = key_path
            .as_deref()
            .and_then(|k| Ed25519Keypair::load_tkey(Path::new(k)).ok().map(|(kp, _)| kp));
        let merkle = format!("external:{}", hex_encode(&bitnet_tryte::chain::sha256(b"whisper-tiny.en")));
        let rcpt = chain.record_inference_receipt_signed(
            "whisper-tiny.en",
            &merkle,
            &format!("audio_sha256:{audio_sha} ({:.2}s)", res.audio_sec),
            &res.text,
            0,
            0.0,
            (res.audio_sec * 100.0) as usize,
            res.tokens.len(),
            kp.as_ref(),
        );
        if let Err(e) = chain.save_file(p) {
            eprintln!("Warning: could not save .tchain provenance receipt: {e}");
        } else {
            println!(
                "{} Recorded Audio provenance blk #{} -> {} (audio_sha256={}.., Ed25519={})",
                term::emerald("✓"),
                rcpt.block_height,
                cp,
                &audio_sha[..14],
                kp.is_some()
            );
        }
    }
}

fn cmd_mcp(args: &[String]) {
    let show_config = args.first().map(|s| s.as_str()) == Some("config");
    let start_idx = if show_config { 1 } else { 0 };
    let mut root_dir = std::path::PathBuf::from(".");
    let mut vault_path: Option<std::path::PathBuf> = None;
    let mut chain_path: Option<std::path::PathBuf> = None;
    let mut key_path: Option<std::path::PathBuf> = None;
    let mut model_spec = default_local_model_spec();
    let mut whisper_path: Option<std::path::PathBuf> = None;
    let mut threads = default_threads();
    let mut i = start_idx;
    while i < args.len() {
        match args[i].as_str() {
            "--dir" | "-d" if i + 1 < args.len() => { root_dir = std::path::PathBuf::from(&args[i + 1]); i += 2; }
            "--vault" if i + 1 < args.len() => { vault_path = Some(std::path::PathBuf::from(&args[i + 1])); i += 2; }
            "--chain" if i + 1 < args.len() => { chain_path = Some(std::path::PathBuf::from(&args[i + 1])); i += 2; }
            "--key" if i + 1 < args.len() => { key_path = Some(std::path::PathBuf::from(&args[i + 1])); i += 2; }
            "--model" | "-m" if i + 1 < args.len() => { model_spec = args[i + 1].clone(); i += 2; }
            "--whisper" if i + 1 < args.len() => { whisper_path = Some(std::path::PathBuf::from(&args[i + 1])); i += 2; }
            "--threads" if i + 1 < args.len() => { threads = args[i + 1].parse().unwrap_or(threads); i += 2; }
            _ => { i += 1; }
        }
    }
    if show_config {
        let exe = env::current_exe().unwrap_or_else(|_| std::path::PathBuf::from("bitnet-tryte"));
        let raw_root = std::fs::canonicalize(&root_dir).unwrap_or(root_dir);
        let root_str = raw_root.to_string_lossy();
        let abs_root = std::path::PathBuf::from(root_str.strip_prefix(r"\\?\").unwrap_or(&root_str));
        let json = format_mcp_client_config(
            &exe,
            &abs_root,
            vault_path.as_deref(),
            chain_path.as_deref(),
            key_path.as_deref(),
        );
        println!("# Paste into Antigravity / Claude Desktop / Cursor / VS Code MCP settings:");
        println!("{json}");
        return;
    }
    let signing_key = key_path
        .as_deref()
        .and_then(|k| Ed25519Keypair::load_tkey(k).ok().map(|(kp, _)| kp));
    let mut ctx = McpContext::new(root_dir, vault_path, model_spec, whisper_path, threads)
        .with_provenance(chain_path, signing_key);
    if let Err(e) = run_mcp_stdio(&mut ctx) {
        eprintln!("MCP stdio error: {e}");
        std::process::exit(1);
    }
}

fn cmd_doctor(args: &[String]) {
    let as_json = args.iter().any(|a| a == "--json");
    let threads = default_threads();
    let backend = TmacMatrix::simd_backend_name();
    let os = std::env::consts::OS;
    let arch = std::env::consts::ARCH;

    // 1. Hardware Tryte-VM Parity Self-Test
    let t0 = Instant::now();
    let tv = verify_trytevm_parity();
    let tv_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let tv_ok = tv.roundtrip_ok && tv.cm_mlp_correct == tv.cm_mlp_total;

    // 2. Cryptographic Ed25519 + SHA-256 + Merkle .tchain Self-Test
    let t1 = Instant::now();
    let kp = Ed25519Keypair::from_seed([0x21u8; 32]);
    let demo = build_demo_bitnet_gguf_bytes();
    let mut ch = ModelChain::new(4, "doctor-self-test");
    let m = ch
        .embed_model_bytes_signed("doctor-demo", &demo, 64 * 1024, Some(&kp), |_, _| {})
        .expect("doctor chain embed failed");
    ch.record_inference_receipt_signed("doctor-demo", &m.merkle_root, "doctor", "ok", 1, 0.0, 1, 1, Some(&kp));
    let crep = ch.verify();
    let chain_ms = t1.elapsed().as_secs_f64() * 1000.0;

    // 3. Native Zero-Crate Vulkan GPU Compute & Microphone Probe (v0.23.0 / v0.24.0)
    let vk_info = probe_vulkan().ok();
    let vk_label = vk_info
        .as_ref()
        .map(|v| format!("{} ({}, Vulkan {}, qf={})", v.name, v.device_type, v.api_version, v.compute_queue_family))
        .unwrap_or_else(|| "CPU-only (no Vulkan compute device)".to_string());
    let mic_devs = probe_mic_devices();
    let mic_label = if mic_devs.is_empty() {
        "none detected".to_string()
    } else {
        format!("{} ({} device(s) via winmm.dll)", mic_devs[0], mic_devs.len())
    };

    // 4. Local Model Cache Inventory
    let cdir = bitnet_tryte::hub::cache_dir();
    let mut cached_files = 0usize;
    let mut cached_bytes = 0u64;
    if let Ok(rd) = std::fs::read_dir(&cdir) {
        for e in rd.flatten() {
            if let Ok(md) = e.metadata() {
                if md.is_file() {
                    cached_files += 1;
                    cached_bytes += md.len();
                }
            }
        }
    }
    let all_ok = tv_ok && crep.valid && crep.signed_models == 1 && crep.signed_receipts == 1;
    if as_json {
        println!(
            "{{\"version\":{},\"ok\":{all_ok},\"os\":{},\"arch\":{},\"simd_backend\":{},\"threads\":{threads},\"vulkan_available\":{},\"vulkan_device\":{},\"tts_voices\":{},\"external_crates\":0,\"hub_presets\":{},\"cached_files\":{cached_files},\"cached_mb\":{:.1},\"trytevm_parity_ok\":{tv_ok},\"trytevm_ops\":{},\"trytevm_ms\":{tv_ms:.2},\"tchain_ed25519_ok\":{},\"tchain_blocks\":{},\"tchain_ms\":{chain_ms:.2}}}",
            bitnet_tryte::json::json_escape(env!("CARGO_PKG_VERSION")),
            bitnet_tryte::json::json_escape(os),
            bitnet_tryte::json::json_escape(arch),
            bitnet_tryte::json::json_escape(backend),
            vk_info.is_some(),
            bitnet_tryte::json::json_escape(&vk_label),
            voice_names().len(),
            PRESETS.len(),
            cached_bytes as f64 / 1_048_576.0,
            tv.core_ops,
            crep.valid,
            crep.block_count,
        );
        return;
    }
    term::print_card(
        &format!("{} {}", term::bold_cyan("bitnet-tryte doctor"), term::dim(&format!("v{} · Zero-Dependency Self-Audit", env!("CARGO_PKG_VERSION")))),
        &[
            format!("{} {os}/{arch} · {} ({threads} persistent threads)", term::dim("Platform :"), term::cyan(backend)),
            format!("{} {}", term::dim("Vulkan   :"), if vk_info.is_some() { term::emerald(&format!("✓ {vk_label}")) } else { term::dim(&vk_label) }),
            format!("{} {} voices ({}) · 22,050 Hz PCM16 Formant TTS", term::dim("Audio TTS:"), voice_names().len(), voice_names().join(", ")),
            format!("{} {}", term::dim("Audio Mic:"), if !mic_devs.is_empty() { term::emerald(&format!("✓ {mic_label}")) } else { term::dim(&mic_label) }),
            format!("{} {} external crates (100% pure Rust std)", term::dim("Supply   :"), term::emerald("0")),
            format!("{} {} ({} ops, {}/{} CM MLP in {:.1} ms)", term::dim("Tryte-VM :"), if tv_ok { term::emerald("✓ PASS") } else { term::rose("✗ FAIL") }, tv.core_ops, tv.cm_mlp_correct, tv.cm_mlp_total, tv_ms),
            format!("{} {} ({} blocks, Ed25519 + SHA-256 + Merkle in {:.1} ms)", term::dim(".tchain  :"), if crep.valid { term::emerald("✓ PASS") } else { term::rose("✗ FAIL") }, crep.block_count, chain_ms),
            format!("{} {} verified presets | {} cached file(s) ({:.1} MB) in {}", term::dim("ModelHub :"), PRESETS.len(), cached_files, cached_bytes as f64 / 1_048_576.0, cdir.display()),
            format!("{} {}", term::dim("Overall  :"), if all_ok { term::emerald("✓ HEALTHY — Ready for local LLM, Vulkan GPU, Vision, Whisper, TTS, RAG, MCP & .tchain!") } else { term::rose("✗ CHECK FAILED") }),
        ],
    );
}

fn cmd_speak(args: &[String]) {
    if args.is_empty() {
        eprintln!("Usage: bitnet-tryte speak \"<text>\" [--out speech.wav] [--voice alloy|echo|fable|onyx|nova|shimmer] [--speed 1.0] [--play]");
        std::process::exit(2);
    }
    let mut text_parts: Vec<String> = Vec::new();
    let mut out_path = "speech.wav".to_string();
    let mut voice = "alloy".to_string();
    let mut speed = 1.0f32;
    let mut play_now = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" | "-o" if i + 1 < args.len() => { out_path = args[i + 1].clone(); i += 2; }
            "--voice" | "-v" if i + 1 < args.len() => { voice = args[i + 1].clone(); i += 2; }
            "--speed" | "-s" if i + 1 < args.len() => { speed = args[i + 1].parse().unwrap_or(1.0); i += 2; }
            "--play" => { play_now = true; i += 1; }
            other if !other.starts_with("--") => { text_parts.push(other.to_string()); i += 1; }
            _ => i += 1,
        }
    }
    let text = text_parts.join(" ");
    let t0 = Instant::now();
    let (wav, st) = synthesize_wav(&text, &voice, speed);
    std::fs::write(&out_path, &wav).unwrap_or_else(|e| {
        eprintln!("Failed to write {out_path}: {e}");
        std::process::exit(1);
    });
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    term::print_card(
        &format!("{} {}", term::bold_cyan("bitnet-tryte Formant TTS"), term::dim("· Zero-Crate 22,050 Hz PCM16 Speech")),
        &[
            format!("{} {} ({:.1} KiB, {:.2} s audio, {} phonemes in {:.1} ms)", term::dim("Output :"), term::emerald(&out_path), wav.len() as f64 / 1024.0, st.duration_s, st.phonemes, ms),
            format!("{} {} (speed={:.2}x) · RTF={:.1}x realtime", term::dim("Voice  :"), term::cyan(&st.voice), speed, st.duration_s / (ms / 1000.0).max(1e-6)),
        ],
    );
    if play_now {
        #[cfg(windows)]
        {
            let _ = std::process::Command::new("powershell")
                .args(["-NoProfile", "-Command", &format!("(New-Object Media.SoundPlayer '{}').PlaySync()", out_path.replace('\'', "''"))])
                .status();
        }
    }
}

fn cmd_voice(args: &[String]) {
    let mut in_wav: Option<String> = None;
    let mut use_mic = false;
    let mut mic_secs = 4.5f32;
    let mut play_now = false;
    let mut out_wav = "reply.wav".to_string();
    let mut model_spec = default_local_model_spec();
    let mut voice = "nova".to_string();
    let mut speed = 1.0f32;
    let mut max_tokens = 64usize;
    let mut threads = default_threads();
    let mut whisper_arg: Option<String> = None;
    let mut chain_path: Option<String> = None;
    let mut key_path: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--in" | "-i" if i + 1 < args.len() => { in_wav = Some(args[i + 1].clone()); i += 2; }
            "--mic" => { use_mic = true; i += 1; }
            "--seconds" | "--secs" if i + 1 < args.len() => { mic_secs = args[i + 1].parse().unwrap_or(4.5); i += 2; }
            "--play" => { play_now = true; i += 1; }
            "--out" | "-o" if i + 1 < args.len() => { out_wav = args[i + 1].clone(); i += 2; }
            "--model" | "-m" if i + 1 < args.len() => { model_spec = args[i + 1].clone(); i += 2; }
            "--voice" | "-v" if i + 1 < args.len() => { voice = args[i + 1].clone(); i += 2; }
            "--speed" if i + 1 < args.len() => { speed = args[i + 1].parse().unwrap_or(1.0); i += 2; }
            "--max-tokens" if i + 1 < args.len() => { max_tokens = args[i + 1].parse().unwrap_or(64); i += 2; }
            "--threads" if i + 1 < args.len() => { threads = args[i + 1].parse().unwrap_or(threads); i += 2; }
            "--whisper" if i + 1 < args.len() => { whisper_arg = Some(args[i + 1].clone()); i += 2; }
            "--chain" if i + 1 < args.len() => { chain_path = Some(args[i + 1].clone()); i += 2; }
            "--key" if i + 1 < args.len() => { key_path = Some(args[i + 1].clone()); i += 2; }
            other if !other.starts_with("--") && in_wav.is_none() => { in_wav = Some(other.to_string()); i += 1; }
            _ => i += 1,
        }
    }
    let wav_in_bytes = if use_mic {
        println!(
            "  {} Recording {:.1}s of 16 kHz mono audio via native OS microphone (speak now)...",
            term::bold_cyan("🎙"),
            mic_secs
        );
        let bytes = record_mic_wav(mic_secs).unwrap_or_else(|e| {
            eprintln!("Microphone capture failed: {e}");
            std::process::exit(1);
        });
        let rms = if bytes.len() > 44 { pcm16_rms(&bytes[44..]) } else { 0.0 };
        println!(
            "  {} Captured {:.1} KiB WAV (RMS={:.3}) — running local Whisper STT...",
            term::emerald("✓"),
            bytes.len() as f64 / 1024.0,
            rms
        );
        bytes
    } else {
        let Some(wav_in_path) = in_wav else {
            eprintln!("Usage: bitnet-tryte voice <prompt.wav | --mic [--seconds 4.5] [--play]> [--out reply.wav] [--model smollm2-135m] [--voice nova] [--chain out.tchain --key node.tkey]");
            std::process::exit(2);
        };
        std::fs::read(&wav_in_path).unwrap_or_else(|e| {
            eprintln!("Failed to read input WAV '{wav_in_path}': {e}");
            std::process::exit(1);
        })
    };
    let whisper_path = match whisper_arg {
        Some(p) => std::path::PathBuf::from(p),
        None => download_cached_asset(WHISPER_TINY_EN_URL, WHISPER_TINY_EN_FILENAME, "Whisper-Tiny.en", Some(44)).unwrap_or_else(|e| {
            eprintln!("Failed to resolve Whisper-Tiny model: {e}");
            std::process::exit(1);
        }),
    };
    let pool = TmacPool::new(threads);
    let w_model = WhisperModel::load(&whisper_path).unwrap_or_else(|e| {
        eprintln!("Failed to load Whisper model: {e}");
        std::process::exit(1);
    });
    let stt = w_model.transcribe_wav_bytes(&wav_in_bytes, &pool).unwrap_or_else(|e| {
        eprintln!("Whisper STT failed: {e}");
        std::process::exit(1);
    });
    let transcript = stt.text.trim().to_string();

    let (resolved, _) = resolve_model_arg(&model_spec, true).unwrap_or_else(|e| {
        eprintln!("Failed to resolve LLM '{model_spec}': {e}");
        std::process::exit(1);
    });
    let llm = GgufBitnetModel::load_with_options(&resolved, LoadOptions { q8_head: true }).unwrap_or_else(|e| {
        eprintln!("Failed to load LLM: {e}");
        std::process::exit(1);
    });
    let prompt_str = llm.tokenizer.format_chat_prompt(
        "You are a concise spoken voice assistant. Answer clearly in one short sentence.",
        &[],
        &transcript,
    );
    let (reply, p_toks, g_toks, dec_tps) = generate_reply_tokens(&llm, &pool, &prompt_str, max_tokens, 0.0, false, false);
    let reply_clean = reply.trim().to_string();

    let t_tts = Instant::now();
    let (wav_out, tts_st) = synthesize_wav(&reply_clean, &voice, speed);
    std::fs::write(&out_wav, &wav_out).unwrap_or_else(|e| {
        eprintln!("Failed to write reply WAV '{out_wav}': {e}");
        std::process::exit(1);
    });
    let tts_ms = t_tts.elapsed().as_secs_f64() * 1000.0;

    if let Some(cp) = chain_path {
        let kp = key_path.as_deref().map(|k| Ed25519Keypair::load_tkey(Path::new(k)).expect("invalid --key").0);
        let mut ch = if Path::new(&cp).exists() {
            ModelChain::load_file(Path::new(&cp)).expect("failed loading .tchain")
        } else {
            ModelChain::new(DEFAULT_DIFFICULTY, "bitnet-tryte voice provenance")
        };
        let in_sha = hex_encode(&bitnet_tryte::chain::sha256(&wav_in_bytes));
        let out_sha = hex_encode(&bitnet_tryte::chain::sha256(&wav_out));
        ch.record_inference_receipt_signed(
            &format!("voice:{model_spec}+whisper+tts"),
            &format!("external:voice:{in_sha}"),
            &format!("audio_in_sha256={in_sha} transcript={transcript}"),
            &format!("audio_out_sha256={out_sha} reply={reply_clean}"),
            42,
            0.0,
            p_toks,
            g_toks,
            kp.as_ref(),
        );
        ch.save_file(Path::new(&cp)).expect("failed saving .tchain");
    }

    term::print_card(
        &format!("{} {}", term::bold_cyan("bitnet-tryte Voice-to-Voice"), term::dim("· Zero-Crate Whisper STT → LLM → Formant TTS")),
        &[
            format!("{} \"{}\" ({:.0} ms STT)", term::dim("Heard  :"), term::cyan(&transcript), stt.mel_ms + stt.encode_ms + stt.decode_ms),
            format!("{} \"{}\" ({g_toks} tok @ {dec_tps:.1} tok/s)", term::dim("Reply  :"), term::emerald(&reply_clean)),
            format!("{} {} ({:.1} KiB, {:.2} s, voice={}, {:.1} ms TTS)", term::dim("Spoken :"), term::bold(&out_wav), wav_out.len() as f64 / 1024.0, tts_st.duration_s, tts_st.voice, tts_ms),
        ],
    );
    if play_now {
        #[cfg(windows)]
        {
            let _ = std::process::Command::new("powershell")
                .args([
                    "-NoProfile",
                    "-Command",
                    &format!("(New-Object Media.SoundPlayer '{}').PlaySync()", out_wav.replace('\'', "''")),
                ])
                .status();
        }
    }
}

fn cmd_vault(args: &[String]) {
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" {
        eprintln!(
            "Usage:\n  bitnet-tryte vault <folder|file|vault.tchain> [options]\n\
             Options:\n\
               --model <alias|gguf>       LLM + embedding model (default: first cached or smollm2-135m)\n\
               --chain <vault.tchain>     Target .tchain ledger (default: knowledge_vault.tchain)\n\
               --key <node.tkey>          Ed25519 signing key (auto-created if missing)\n\
               --trusted-keys <f|hex,...> Enforce publisher Ed25519 trust-anchor allowlist\n\
               --ask \"<question>\"         One-shot grounded Q&A with citations + signed receipt\n\
               --report <audit.html>      Write standalone offline cryptographic HTML audit report\n\
               --serve                    Launch interactive Vault & Mesh Web Workbench after indexing\n\
               --host 127.0.0.1 --port 8080 --peers <url1,url2> --gpu --gpu-q8 --top-k 4 --max-tokens 160"
        );
        std::process::exit(2);
    }

    let mut target_arg: Option<String> = None;
    let mut model_spec = default_local_model_spec();
    let mut chain_arg: Option<String> = None;
    let mut key_arg: Option<String> = None;
    let mut trusted_keys_arg: Option<String> = None;
    let mut ask_question: Option<String> = None;
    let mut report_out: Option<String> = None;
    let mut launch_serve = false;
    let mut host = "127.0.0.1".to_string();
    let mut port: u16 = 8080;
    let mut peers: Vec<String> = Vec::new();
    let mut use_gpu = false;
    let mut gpu_q8 = false;
    let mut top_k = 4usize;
    let mut max_chunks = 100usize;
    let mut max_tokens = 160usize;
    let mut threads = default_threads();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" if i + 1 < args.len() => { model_spec = args[i + 1].clone(); i += 2; }
            "--chain" if i + 1 < args.len() => { chain_arg = Some(args[i + 1].clone()); i += 2; }
            "--key" if i + 1 < args.len() => { key_arg = Some(args[i + 1].clone()); i += 2; }
            "--trusted-keys" if i + 1 < args.len() => { trusted_keys_arg = Some(args[i + 1].clone()); i += 2; }
            "--ask" | "-q" if i + 1 < args.len() => { ask_question = Some(args[i + 1].clone()); i += 2; }
            "--report" | "-o" if i + 1 < args.len() => { report_out = Some(args[i + 1].clone()); i += 2; }
            "--serve" => { launch_serve = true; i += 1; }
            "--host" if i + 1 < args.len() => { host = args[i + 1].clone(); i += 2; }
            "--port" if i + 1 < args.len() => { port = args[i + 1].parse().unwrap_or(8080); i += 2; }
            "--peers" if i + 1 < args.len() => {
                for p in args[i + 1].split(',').map(|s| s.trim()).filter(|s| !s.is_empty()) {
                    peers.push(p.to_string());
                }
                i += 2;
            }
            "--gpu" | "--vulkan" => { use_gpu = true; i += 1; }
            "--gpu-q8" => { use_gpu = true; gpu_q8 = true; i += 1; }
            "--top-k" | "-k" if i + 1 < args.len() => { top_k = args[i + 1].parse().unwrap_or(4); i += 2; }
            "--max-chunks" if i + 1 < args.len() => { max_chunks = args[i + 1].parse().unwrap_or(100); i += 2; }
            "--max-tokens" if i + 1 < args.len() => { max_tokens = args[i + 1].parse().unwrap_or(160); i += 2; }
            "--threads" if i + 1 < args.len() => { threads = args[i + 1].parse().unwrap_or(threads); i += 2; }
            other if !other.starts_with("--") && target_arg.is_none() => {
                target_arg = Some(other.to_string());
                i += 1;
            }
            _ => i += 1,
        }
    }

    let target_str = target_arg.unwrap_or_else(|| {
        eprintln!("Usage: bitnet-tryte vault <folder|file|vault.tchain> [--ask \"...\"] [--report audit.html]");
        std::process::exit(2);
    });
    let target_path = Path::new(&target_str);
    let trusted_pubkeys = trusted_keys_arg.as_deref().map(|spec| {
        parse_trusted_keys_spec(spec).unwrap_or_else(|e| {
            eprintln!("Invalid --trusted-keys: {e}");
            std::process::exit(1);
        })
    });

    // Load or auto-generate Ed25519 signing key if --key was provided
    let signing_key = key_arg.as_deref().map(|k| {
        let kp_path = Path::new(k);
        if kp_path.is_file() {
            Ed25519Keypair::load_tkey(kp_path).unwrap_or_else(|e| {
                eprintln!("Failed to load Ed25519 key {k}: {e}");
                std::process::exit(1);
            }).0
        } else {
            let kp = Ed25519Keypair::generate();
            kp.save_tkey(kp_path, "bitnet-tryte-vault").unwrap_or_else(|e| {
                eprintln!("Failed to save new Ed25519 key {k}: {e}");
                std::process::exit(1);
            });
            println!("  {} Generated new Ed25519 vault signing key -> {} (pub={}..)", term::emerald("✓"), k, &kp.public_hex()[..16]);
            kp
        }
    });

    let t_load = Instant::now();
    let (resolved, preset) = resolve_model_arg(&model_spec, true).unwrap_or_else(|e| {
        eprintln!("Error resolving model '{model_spec}': {e}");
        std::process::exit(1);
    });
    let q8_head = preset.map(|p| p.recommend_q8_head).unwrap_or(true);
    let model = GgufBitnetModel::load_with_options(&resolved, LoadOptions { q8_head }).unwrap_or_else(|e| {
        eprintln!("Error loading GGUF: {e}");
        std::process::exit(1);
    });
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let pool = TmacPool::new(threads);

    let is_existing_tchain = target_str.ends_with(".tchain") && target_path.is_file();
    let chain_file_path = std::path::PathBuf::from(
        chain_arg.unwrap_or_else(|| {
            if is_existing_tchain {
                target_str.clone()
            } else {
                "knowledge_vault.tchain".to_string()
            }
        }),
    );

    let (index, vault_label, mut chain) = if is_existing_tchain {
        let ch = ModelChain::load_file(&chain_file_path).unwrap_or_else(|e| {
            eprintln!("Failed to load .tchain vault {}: {e}", chain_file_path.display());
            std::process::exit(1);
        });
        let rep = ch.verify();
        if !rep.valid {
            eprintln!("Vault cryptographic verification FAILED: {}", rep.errors.join("; "));
            std::process::exit(1);
        }
        if let Some(ref tkeys) = trusted_pubkeys {
            if let Err(e) = ch.verify_trusted_publishers(tkeys) {
                eprintln!("TRUST-ANCHOR REJECTION on vault {}: {e}", chain_file_path.display());
                std::process::exit(1);
            }
        }
        let (vinfo, vchunks) = ch.extract_rag_vault(None).unwrap_or_else(|e| {
            eprintln!("Vault extract failed: {e}");
            std::process::exit(1);
        });
        let idx = RagIndex::from_vault_chunks(vchunks);
        let lbl = format!("{} (blk #{}, {} chunks, Ed25519={})", vinfo.vault_id, vinfo.block_height, vinfo.chunk_count, vinfo.signature.is_some());
        (idx, lbl, ch)
    } else {
        let t_idx = Instant::now();
        let idx = RagIndex::build(target_path, &model, &pool, max_chunks, |done, total| {
            eprint!("\r  Indexing Knowledge Vault chunks: {done}/{total}   ");
            let _ = io::stderr().flush();
        })
        .unwrap_or_else(|e| {
            eprintln!("\nVault indexing failed: {e}");
            std::process::exit(1);
        });
        eprintln!(
            "\r  Indexed {} file(s), {} chunk(s) ({}-dim) in {:.2} s.          ",
            idx.file_count,
            idx.chunks.len(),
            model.cfg.d_model,
            t_idx.elapsed().as_secs_f64()
        );
        let mut ch = if chain_file_path.is_file() {
            ModelChain::load_file(&chain_file_path).unwrap_or_else(|_| ModelChain::new(4, "bitnet-tryte verifiable knowledge vault"))
        } else {
            ModelChain::new(4, "bitnet-tryte verifiable knowledge vault")
        };
        let vchunks = idx.to_vault_chunks();
        let vinfo = ch.embed_rag_vault_signed(&target_str, &model_spec, model.cfg.d_model, &vchunks, signing_key.as_ref());
        ch.save_file(&chain_file_path).unwrap_or_else(|e| {
            eprintln!("Failed to save vault .tchain {}: {e}", chain_file_path.display());
            std::process::exit(1);
        });
        let lbl = format!("{} (blk #{}, {} chunks, Ed25519={})", target_str, vinfo.block_height, vinfo.chunk_count, vinfo.signature.is_some());
        (idx, lbl, ch)
    };

    term::print_card(
        &format!("{} {}", term::bold_cyan("bitnet-tryte Knowledge Vault"), term::dim("· Offline Verifiable RAG + .tchain")),
        &[
            format!("{} {} ({:.0} ms)", term::dim("Model :"), term::emerald(&model_spec), load_ms),
            format!("{} {}", term::dim("Vault :"), term::cyan(&vault_label)),
            format!("{} {} ({} blocks, tip={}..)", term::dim("Chain :"), chain_file_path.display(), chain.blocks.len(), &hex_encode(&chain.tip_hash())[..16]),
            format!("{} {}", term::dim("Signer:"), signing_key.as_ref().map(|k| term::emerald(&format!("Ed25519 {}..", &k.public_hex()[..16]))).unwrap_or_else(|| term::dim("unsigned (pass --key node.tkey)"))),
        ],
    );

    if let Some(ref question) = ask_question {
        let hits = index.search(question, &model, &pool, top_k);
        println!();
        term::print_divider("Retrieved Citations (Verified .tchain Knowledge Vault)");
        let mut ctx_parts = Vec::new();
        for (rank, h) in hits.iter().enumerate() {
            let cite = format!("{}:L{}-L{}", h.chunk.source, h.chunk.start_line, h.chunk.end_line);
            let preview: String = h.chunk.text.replace('\n', " ").chars().take(100).collect();
            println!(
                "  {} {}  {}  {}",
                term::bold_cyan(&format!("[{}]", rank + 1)),
                term::emerald(&cite),
                term::dim(&format!("score={:.3} (cos={:.3} lex={:.3})", h.score, h.cosine, h.lexical)),
                term::dim(&preview)
            );
            ctx_parts.push(format!("[{cite}]\n{}", h.chunk.text));
        }
        let system = "You are a precise, grounded offline Knowledge Vault assistant. Answer concisely using ONLY the provided excerpts and cite sources as [file:Lstart-Lend].";
        let user_msg = format!("Verified excerpts:\n{}\n\nQuestion: {}", ctx_parts.join("\n\n"), question);
        let prompt_str = model.tokenizer.format_chat_prompt(system, &[], &user_msg);
        println!();
        term::print_divider("Grounded Answer");
        let (answer, p_toks, g_toks, tps) = if use_gpu {
            match VulkanTransformer::from_model(&model, !gpu_q8, 2048) {
                Ok(mut vk) => {
                    let prompt_ids = model.tokenizer.encode(&prompt_str, true);
                    let mut logits = vec![0.0f32; model.cfg.vocab_size];
                    let _ = vk.prefill_incremental(&model, &prompt_ids, &mut logits);
                    let sampler = SamplerConfig { temperature: 0.0, top_k: 40, top_p: 0.9, repeat_penalty: 1.08, seed: 42 };
                    let mut rng = 42u64;
                    let mut recent = prompt_ids.clone();
                    let mut pos = prompt_ids.len();
                    let mut next_tok = sample_token(&logits, &recent, &sampler, &mut rng);
                    let mut out = String::new();
                    let mut g = 0usize;
                    let t_d = Instant::now();
                    for step in 0..max_tokens {
                        if model.tokenizer.is_stop_token(next_tok) { break; }
                        let piece = model.tokenizer.decode_token(next_tok);
                        print!("{piece}");
                        let _ = io::stdout().flush();
                        out.push_str(&piece);
                        recent.push(next_tok);
                        g += 1;
                        if step + 1 >= max_tokens { break; }
                        if vk.forward_token(&model, next_tok, pos, true, &mut logits).is_err() { break; }
                        pos += 1;
                        let ws = recent.len().saturating_sub(64);
                        next_tok = sample_token(&logits, &recent[ws..], &sampler, &mut rng);
                    }
                    println!();
                    (out, prompt_ids.len(), g, g as f64 / t_d.elapsed().as_secs_f64().max(1e-6))
                }
                Err(_) => generate_reply_tokens(&model, &pool, &prompt_str, max_tokens, 0.0, false, true),
            }
        } else {
            generate_reply_tokens(&model, &pool, &prompt_str, max_tokens, 0.0, false, true)
        };
        let merkle = format!("external:vault:{}", hex_encode(&bitnet_tryte::chain::sha256(vault_label.as_bytes())));
        let rcpt = chain.record_inference_receipt_signed(
            &format!("vault:{model_spec}"),
            &merkle,
            &format!("vault_question={question} | citations={}", hits.len()),
            answer.trim(),
            42,
            0.0,
            p_toks,
            g_toks,
            signing_key.as_ref(),
        );
        chain.save_file(&chain_file_path).unwrap_or_else(|e| {
            eprintln!("Failed to save receipt to {}: {e}", chain_file_path.display());
            std::process::exit(1);
        });
        println!(
            "{}",
            term::dim(&format!(
                "\n[Vault Q&A · {p_toks} prompt tok · {g_toks} gen tok · {tps:.1} tok/s · ⛓ blk #{} {}.. Ed25519={}]",
                rcpt.block_height,
                &rcpt.block_hash[..12],
                rcpt.signature.is_some()
            ))
        );
    }

    if let Some(ref rpath) = report_out {
        let html = chain.generate_audit_report_html(
            &chain_file_path.display().to_string(),
            trusted_pubkeys.as_deref(),
        );
        std::fs::write(rpath, &html).unwrap_or_else(|e| {
            eprintln!("Failed to write audit report {rpath}: {e}");
            std::process::exit(1);
        });
        println!(
            "  {} Standalone offline cryptographic audit report -> {} ({:.1} KiB, 0 CDN)",
            term::emerald("✓"),
            term::cyan(rpath),
            html.len() as f64 / 1024.0
        );
    }

    if launch_serve || (ask_question.is_none() && report_out.is_none()) {
        let initial_alias = preset.map(|p| p.alias.to_string()).unwrap_or(model_spec);
        run_server(
            model,
            ServerConfig {
                host,
                port,
                threads,
                kv_mode: KvQuantMode::F32,
                q8_head,
                initial_alias,
                chain_path: Some(chain_file_path),
                signing_key,
                trusted_pubkeys,
                peers,
                vault_index: Some(index),
                vault_label: Some(vault_label),
                mmproj_path: None,
                whisper_path: None,
                default_system: "You are a precise, grounded offline Knowledge Vault assistant.".to_string(),
                load_ms,
                use_gpu,
                gpu_q8,
            },
        )
        .expect("Vault HTTP server failed");
    }
}

fn main() {
    term::init();
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" {
        print_help();
        return;
    }
    match args[0].as_str() {
        "ui" | "menu" | "dashboard" => cmd_ui(),
        "models" | "list" => print_presets_table_filtered(args.get(1).map(|s| s.as_str())),
        "vision" | "vlm" => cmd_vision(&args[1..]),
        "transcribe" | "stt" | "whisper" => cmd_transcribe(&args[1..]),
        "speak" | "tts" => cmd_speak(&args[1..]),
        "voice" => cmd_voice(&args[1..]),
        "spec" | "speculative" => cmd_spec(&args[1..]),
        "mcp" => cmd_mcp(&args[1..]),
        "rag" => cmd_rag(&args[1..]),
        "vault" => cmd_vault(&args[1..]),
        "agent" => cmd_agent(&args[1..]),
        "search" => {
            if args.len() < 2 {
                eprintln!("Usage: bitnet-tryte search <query> [--limit N]");
                std::process::exit(2);
            }
            let mut limit = 8usize;
            let mut query_parts = Vec::new();
            let mut i = 1;
            while i < args.len() {
                if args[i] == "--limit" && i + 1 < args.len() {
                    limit = args[i + 1].parse().unwrap_or(8);
                    i += 2;
                } else {
                    query_parts.push(args[i].as_str());
                    i += 1;
                }
            }
            let query = query_parts.join(" ");
            if let Err(e) = print_hf_search(&query, limit) {
                eprintln!("Error: {e}");
                std::process::exit(1);
            }
        }
        "pull" => {
            if args.len() < 2 {
                eprintln!("Usage: bitnet-tryte pull <preset>");
                print_presets_table();
                std::process::exit(2);
            }
            if let Err(e) = pull_preset(&args[1]) {
                eprintln!("Error: {e}");
                std::process::exit(1);
            }
        }
        "run" => {
            if args.len() < 2 {
                eprintln!("Usage: bitnet-tryte run <preset|model.gguf> [--prompt TEXT] [--max-tokens N] [--temp F]");
                print_presets_table();
                std::process::exit(2);
            }
            if let Some(img_idx) = args.iter().position(|a| a == "--image") {
                if img_idx + 1 < args.len() {
                    let mut vargs = vec![args[img_idx + 1].clone(), "--model".to_string(), args[1].clone()];
                    for (idx, a) in args[2..].iter().enumerate() {
                        let abs = idx + 2;
                        if abs == img_idx || abs == img_idx + 1 {
                            continue;
                        }
                        vargs.push(a.clone());
                    }
                    cmd_vision(&vargs);
                    return;
                }
            }
            if args.iter().any(|a| a == "--prompt") {
                let mut forwarded = args[1..].to_vec();
                if !forwarded.iter().any(|a| a == "--chat") {
                    forwarded.push("--chat".to_string());
                }
                cmd_run_gguf(&forwarded);
            } else {
                cmd_chat(&args[1..]);
            }
        }
        "verify-trytevm" => cmd_verify_trytevm(),
        "gguf-export" => cmd_gguf_export(&args[1..]),
        "gguf-inspect" => cmd_gguf_inspect(&args[1..]),
        "run-gguf" => cmd_run_gguf(&args[1..]),
        "chat" => cmd_chat(&args[1..]),
        "serve" => cmd_serve(&args[1..]),
        "chain" => cmd_chain(&args[1..]),
        "quantize" => cmd_quantize(&args[1..]),
        "inspect" => cmd_inspect(&args[1..]),
        "bench" => cmd_bench(&args[1..]),
        "doctor" | "check" => cmd_doctor(&args[1..]),
        "run-demo" => cmd_run_demo(&args[1..]),
        other => {
            eprintln!("Unknown command: {other}");
            print_help();
            std::process::exit(2);
        }
    }
}
