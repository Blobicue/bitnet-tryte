# `bitnet-tryte`

[![Crates.io](https://img.shields.io/crates/v/bitnet-tryte.svg)](https://crates.io/crates/bitnet-tryte)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25087354.svg)](https://doi.org/10.5281/zenodo.25087354)
[![CI](https://github.com/Blobicue/bitnet-tryte/actions/workflows/ci.yml/badge.svg)](https://github.com/Blobicue/bitnet-tryte/actions/workflows/ci.yml)
[![Live Browser LLM Demo](https://img.shields.io/badge/Live%20Browser%20LLM-GitHub%20Pages-0ea5e9.svg)](https://blobicue.github.io/bitnet-tryte/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Dependencies: 0](https://img.shields.io/badge/crates.io%20deps-0-brightgreen.svg)](Cargo.toml)

A **zero-dependency pure-Rust** (`0` external crates!) 1.58-bit balanced-ternary (`{-1, 0, +1}`) & universal **GGUF (`I2_S`, `TQ1_0`, `TQ2_0`, `Q4_K`, `Q6_K`, `Q5_0`, `Q4_0`, `Q8_0`, `F16`, `BF16`, `F32`)** LLM inference engine, **OpenAI-compatible HTTP/SSE server**, **embedded offline Web Chat UI**, and **full-model browser WebGPU WGSL + WASM `simd128` Web Worker** engine!

> **Chat with a real LLM right on your browser GPU (zero servers, zero install, zero crates):** [**`https://blobicue.github.io/bitnet-tryte/`**](https://blobicue.github.io/bitnet-tryte/)
> Click one button to load **`SmolLM2-135M-Instruct-Q4_K_M` (`105 MB`, `78.3 tok/s` on WebGPU WGSL / `31.5 tok/s` in WASM `simd128`)** or **`Qwen2.5-0.5B-Instruct-Q4_K_M` (`491 MB`)** cached in IndexedDB, switch live between **WebGPU WGSL (GPU)** and **WASM `simd128` (CPU)**, or inspect multi-GB local `.gguf` files client-side in ~47 ms.

## Highlights (`v0.9.0`)
- **Full-Model Browser WebGPU WGSL Transformer (`docs/webgpu_llm.js`, `0` JS/Rust deps!)**:
  - 7 compact hand-written WGSL compute shaders (`embed_q8`, `rmsnorm`, `matvec_q8`, `rope_kv_write`, `gqa_attn`, `ffn_act_mul`, `vec_add`) execute ALL layers, RoPE (NeoX & interleaved), GQA KV cache, Sub-RMSNorm, `ReLU²`/`SiLU`, and chunked `lm_head` directly on the browser GPU with a single command-encoder submit per token.
  - Unified `Q8_32` GPU weight staging (`1.125 B/weight`, auto-chunked `<= 48 MiB` for large vocabularies like Qwen2.5's 151k `lm_head`, then automatically frees duplicate WASM weight RAM!) runs **`SmolLM2-135M-Instruct-Q4_K_M`** at **`78.3 tok/s`** (**`2.49×`** over single-threaded WASM `simd128`, `189.9 MB` GPU VRAM, `0.87 s` load) on Qualcomm Adreno-7xx — with 100% automatic fallback to WASM `simd128` (`31.5 tok/s`) when WebGPU is unavailable.
- **Zero external dependencies**: Pure Rust stdlib (`edition = 2021`). Live on [**crates.io**](https://crates.io/crates/bitnet-tryte) (`cargo install bitnet-tryte`) — compiles with `0` warnings (`-D warnings`) to a standalone native binary and a **`455 KB`** WASM `simd128` module with `0` crates (no `wasm-bindgen`, no `tokio`, no `serde`).
- **Ollama-Style One-Command Presets (`models`, `pull`, `run`, `serve`)**:
  - Built-in presets (`bitnet-2b`, `llama-3.2-1b`, `qwen2.5-0.5b`, `smollm2-135m`) cached in `~/.cache/bitnet-tryte/models/` via system `curl` (0 TLS crates!): run `bitnet-tryte run bitnet-2b` or `bitnet-tryte serve smollm2-135m` in one command!
- **RFC-8259 Constrained JSON Mode (`response_format: { "type": "json_object" }`) & Upgraded Local Workbench (`127.0.0.1:8080`)**:
  - Byte-level incremental JSON grammar state machine enforces valid JSON objects in both streaming SSE and non-streaming `/v1/chat/completions` (`65.5 tok/s` on `BitNet-b1.58-2B-4T`!).
  - Embedded offline Web Chat UI features safe Markdown + fenced code blocks with one-click **Copy**, live **JSON Mode toggle**, **System Prompt / Temp / Top-P / Max Tokens** drawer, and **Export `.md`**!
- **Triple-Arch K-Quant SIMD + Batched `Q4_K`/`Q6_K`/`Q5_0` Prefill**:
  - Native `llama.cpp`-exact **`Q4_K` (`4.50 bpw`)**, **`Q6_K` (`6.56 bpw`)**, **`Q5_0` (`5.50 bpw`)**, **`Q4_0`**, and **`Q8_0`** kernels across **ARM64 NEON `SDOT` (`vdotq_s32`)**, **`x86_64` AVX2**, and **WASM `simd128` (`i32x4_dot_i16x8`)**!
  - True batched `B <= 16` prefill unpacks super-blocks once across prompt tokens — boosting `Llama-3.2-1B-Q4_K_M` prefill **`+47%`** (`99.1` → **`145.6 tok/s`**), `Qwen2.5-0.5B-Q4_K_M` to **`230.5 tok/s` prefill / `90.66 tok/s` decode**, and `SmolLM2-135M-Q4_K_M` to **`429.5 tok/s` prefill / `216.44 tok/s` decode**!
- **Lock-Free Spin-Then-Park Pool + Precomputed RoPE + NEON RMSNorm/GQA (`62.6–67.6 tok/s` on `BitNet-2B`!)**:
  - Cache-line-padded (`#[repr(align(64))]`) atomic generation pool (`0.0%` idle CPU in `serve`/`chat`), precomputed RoPE `(cos, sin)` tables (eliminating `~48,000` `powf`/`sin_cos` calls/token), and 2-row unrolled NEON `SDOT` `lm_head`.
- **Cross-Platform Prebuilt Binaries (Linux `x86_64`/`aarch64`, macOS Apple Silicon, Windows `x86_64`/`ARM64`)** + **OpenAI HTTP/SSE Server (`serve`)** + **Tryte-VM Hardware Parity (`verify-trytevm`)**.

## Measured End-to-End Real-Checkpoint Benchmarks
Measured in `--release` on a 12-core **Snapdragon X Elite (`aarch64-pc-windows-msvc`, default `8`-thread Spin-Then-Park `TmacPool`)** + browser **WebGPU WGSL (Adreno-7xx)** & single-threaded **WASM `simd128` (V8)**:

| Model & Mode | Quant Dtypes | RAM / VRAM | Prefill | Decode Throughput |
|---|---|---:|---:|---:|
| **`BitNet-b1.58-2B-4T`** (`--q8-head`, 2.41B) | `I2_S` (1.58b) | `829.6 MB` | `146.2 tok/s` | **`62.57–67.59 tok/s`** |
| **`BitNet-b1.58-2B-4T`** (`F16` lossless, 2.41B) | `I2_S` (1.58b) | `1,123.1 MB` | `136.5 tok/s` | **`50.00 tok/s`** |
| **`BitNet-b1.58-2B-4T`** (`--q8-head --q8-kv`, 111 tok) | `I2_S` + `Q8` KV | `829.6 MB` | **`166.3 tok/s`** | `34.15 tok/s` |
| **`Llama-3.2-1B-Instruct`** (`F16`, 1.24B) | `Q4_K` + `Q6_K` | `1,058.1 MB` | **`145.6 tok/s`** | **`53.66–63.49 tok/s`** |
| **`Qwen2.5-0.5B-Instruct`** (`Q8` head, 630M) | `Q5_0` + `Q4_K` + `Q6_K` + `Q8_0` | `641.3 MB` | **`230.5 tok/s`** | **`90.66 tok/s`** |
| **`SmolLM2-135M-Instruct`** (native 8T, 135M) | `Q5_0` + `Q4_K` + `Q6_K` + `Q8_0` | `124.1 MB` | **`429.5 tok/s`** | **`216.44 tok/s`** |
| **`SmolLM2-135M-Instruct`** (**Browser WebGPU WGSL**) | `Q8_32` GPU (from `Q4_K_M`) | **`189.9 MB` VRAM** | `< 0.1 s` | **`78.3 tok/s`** |
| **`SmolLM2-135M-Instruct`** (**Browser WASM `simd128` 1T**) | `Q5_0` + `Q4_K` + `Q6_K` + `Q8_0` | **`98.8 MB` RAM** | **`22.1 tok/s`** | **`31.5 tok/s`** |

## Quick Start
```bash
# Install directly from crates.io (0 external dependencies!):
cargo install bitnet-tryte

# List built-in model presets & run Microsoft BitNet-b1.58-2B-4T in ONE command (auto-pulls to cache):
bitnet-tryte models
bitnet-tryte run bitnet-2b

# Or launch the OpenAI HTTP/SSE server + embedded Web Chat Workbench at http://127.0.0.1:8080/
bitnet-tryte serve bitnet-2b --q8-kv
# (Also works with: llama-3.2-1b, qwen2.5-0.5b, smollm2-135m, or any local .gguf path!)

# Or build & test from source (23 unit tests, 0 crates):
git clone https://github.com/Blobicue/bitnet-tryte && cd bitnet-tryte
cargo test
cargo build --release

# Rebuild the zero-dependency WASM simd128 browser module (docs/bitnet_tryte.wasm):
RUSTFLAGS="-C target-feature=+simd128" \
  cargo rustc --lib --target wasm32-unknown-unknown --release --crate-type=cdylib
cp target/wasm32-unknown-unknown/release/bitnet_tryte.wasm docs/bitnet_tryte.wasm
```

## Citation
If you use `bitnet-tryte` in research or software, please cite the archived Zenodo release ([CITATION.cff](CITATION.cff)):

```bibtex
@software{cruise_bitnet_tryte_2026,
  author       = {Cruise, Owen},
  title        = {{bitnet-tryte: Zero-Dependency Pure-Rust 1.58-Bit BitNet \& Universal GGUF Inference Engine}},
  year         = {2026},
  version      = {0.9.0},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25087354},
  url          = {https://doi.org/10.5281/zenodo.25087354}
}
```

## License
MIT — see [LICENSE](LICENSE).
