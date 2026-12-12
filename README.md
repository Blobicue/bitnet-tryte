# `bitnet-tryte`

[![Crates.io](https://img.shields.io/crates/v/bitnet-tryte.svg)](https://crates.io/crates/bitnet-tryte)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25087354.svg)](https://doi.org/10.5281/zenodo.25087354)
[![CI](https://github.com/Blobicue/bitnet-tryte/actions/workflows/ci.yml/badge.svg)](https://github.com/Blobicue/bitnet-tryte/actions/workflows/ci.yml)
[![Live Browser LLM Demo](https://img.shields.io/badge/Live%20Browser%20LLM-GitHub%20Pages-0ea5e9.svg)](https://blobicue.github.io/bitnet-tryte/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Dependencies: 0](https://img.shields.io/badge/crates.io%20deps-0-brightgreen.svg)](Cargo.toml)

A **zero-dependency pure-Rust** (`0` external crates!) 1.58-bit balanced-ternary (`{-1, 0, +1}`), **Google Gemma 2/3**, & universal **GGUF (`I2_S`, `TQ1_0`, `TQ2_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q5_0`, `Q4_0`, `Q8_0`, `F16`, `BF16`, `F32`)** LLM inference engine with a built-in **`.tchain` SHA-256 / Merkle Model Blockchain**, **OpenAI-compatible HTTP/SSE server**, **embedded offline Web Chat UI**, and **full-model browser WebGPU WGSL + WASM `simd128` Web Worker** engine!

> **Chat on your browser GPU & explore the `.tchain` Model Blockchain (zero servers, zero install, zero crates):** [**`https://blobicue.github.io/bitnet-tryte/`**](https://blobicue.github.io/bitnet-tryte/)
> Click one button to load **`SmolLM2-135M-Instruct-Q4_K_M` (`105 MB`, `78.3 tok/s` on WebGPU WGSL / `31.5 tok/s` in WASM `simd128`)** or **`Qwen2.5-0.5B-Instruct-Q4_K_M` (`491 MB`)**, mine & tamper-test a live **`.tchain` SHA-256 + Merkle model blockchain** in Tab 4, or load an on-chain model straight into WebGPU chat!

## Highlights (`v0.10.1`)
- **Zero-Dep PowerShell / Terminal Control Center (`bitnet-tryte ui` & `src/term.rs`)**:
  - Native Windows VT100 TrueColor + UTF-8 console init (`kernel32.dll` FFI, `0` crates) with pixel-aligned rounded Unicode cards, interactive **`bitnet-tryte ui`** launcher (1-key chat across all 6 presets, `.tchain` Blockchain Studio, Local Web Server, Benchmarks), live shard-mining progress bars, colorized `.tchain` block graphs, and in-chat slash commands (`/help`, `/temp`, `/max`, `/json on|off`, `/system`, `/save <file.md>`, `/stats`, `/reset`, `/clear`).
- **Built-In Pure-Rust Model Blockchain (`.tchain` — `src/chain.rs`, `0` Crates!)**:
  - FIPS 180-4 **SHA-256** + **domain-separated Binary Merkle Trees** + Proof-of-Work block headers (`bitnet-tryte chain init|embed|list|inspect|verify|run`) + interactive **Tab 4 Browser Explorer**.
  - **Hybrid storage by size**: compact 1.58-bit models & LoRAs embed directly inside a single `MODEL_INLINE` block; full quantized LLMs (`SmolLM2-135M` 100.6 MB -> `26` shards, `Gemma-3-1B` 768.7 MB -> `49` shards) split across Merkle-linked `MODEL_SHARD` blocks sealed by a `MODEL_MANIFEST` block.
  - **Verifiable Inference Receipts (`--record-receipt`)**: running `bitnet-tryte chain run models.tchain gemma-3-1b --record-receipt` cryptographically verifies every shard & Merkle root before inference, then mines an immutable `INFER_RECEIPT` block (`model_merkle_root`, `prompt_sha256`, `output_sha256`, `seed`, `temp`, token counts) onto the chain tip.
- **Broader Model Support — Google Gemma 2 & Gemma 3 + `Q5_K` (`5.50 bpw`) + SentencePiece (`spm`)**:
  - Full `gemma` / `gemma2` / `gemma3` architecture support: decoupled `q_dim = n_heads * head_dim != d_model`, **GeGLU** (`gelu_tanh`), **QK-Norm** (`attn_q_norm`/`attn_k_norm`), **post-attention & post-FFN RMSNorms**, **attention & final logit soft-capping**, **dual local/global RoPE + Sliding Window Attention**, and SentencePiece `<start_of_turn>`/`<end_of_turn>` chat templating.
  - Native `GGML_TYPE_Q5_K` (`176 B / 256 weights`) NEON `SDOT` & GPU `Q8_32` export + new `gemma-3-1b` (`44.96 tok/s` decode, `105.0 tok/s` prefill on 262k vocab!) and `gemma-2-2b` one-command presets!
- **Full-Model Browser WebGPU WGSL Transformer (`docs/webgpu_llm.js`, `0` JS/Rust deps!)**:
  - 7 compact hand-written WGSL compute shaders (`embed_q8`, `rmsnorm`, `matvec_q8`, `rope_kv_write`, `gqa_attn`, `ffn_act_mul`, `vec_add`) execute ALL layers, RoPE, GQA KV cache, Sub-RMSNorm, and chunked `lm_head` directly on the browser GPU — running **`SmolLM2-135M-Instruct-Q4_K_M`** at **`78.3 tok/s`** (**`2.49×`** over WASM `simd128`) and verified on-chain `chain://bitnet-demo-sharded` at **`208.7 tok/s`** on Qualcomm Adreno-7xx!
- **Zero external dependencies**: Pure Rust stdlib (`edition = 2021`). Live on [**crates.io**](https://crates.io/crates/bitnet-tryte) (`cargo install bitnet-tryte`) — `26/26` unit tests, `0` warnings (`-D warnings`), `0` crates.
- **Ollama-Style One-Command Presets (`models`, `pull`, `run`, `serve`) & RFC-8259 Constrained JSON Mode**:
  - Presets: `bitnet-2b`, `gemma-3-1b`, `gemma-2-2b`, `llama-3.2-1b`, `qwen2.5-0.5b`, `smollm2-135m`, plus `response_format: { "type": "json_object" }` and embedded offline Web Chat UI (`127.0.0.1:8080`).
- **Triple-Arch K-Quant SIMD (`ARM64 NEON`, `x86_64 AVX2`, `WASM simd128`) + Lock-Free Spin-Then-Park Pool (`62.6–67.6 tok/s` on `BitNet-2B`!)** + **5-Platform Prebuilt Binaries** + **Tryte-VM Hardware Parity**.

## Measured End-to-End Real-Checkpoint Benchmarks
Measured in `--release` on a 12-core **Snapdragon X Elite (`aarch64-pc-windows-msvc`, default `8`-thread Spin-Then-Park `TmacPool`)** + browser **WebGPU WGSL (Adreno-7xx)** & single-threaded **WASM `simd128` (V8)**:

| Model & Mode | Quant Dtypes | RAM / VRAM | Prefill | Decode Throughput |
|---|---|---:|---:|---:|
| **`BitNet-b1.58-2B-4T`** (`--q8-head`, 2.41B) | `I2_S` (1.58b) | `829.6 MB` | `146.2 tok/s` | **`62.57–67.59 tok/s`** |
| **`BitNet-b1.58-2B-4T`** (`F16` lossless, 2.41B) | `I2_S` (1.58b) | `1,123.1 MB` | `136.5 tok/s` | **`50.00 tok/s`** |
| **`Google Gemma-3-1B-IT`** (native & **`.tchain` 49-shard**, 262k vocab) | `Q4_K` + `Q6_K` + `Q8_0` | `762.2 MB` | **`105.0 tok/s`** | **`35.45–44.96 tok/s`** |
| **`Llama-3.2-1B-Instruct`** (`F16`, 1.24B) | `Q4_K` + `Q6_K` | `1,058.1 MB` | **`145.6 tok/s`** | **`53.66–63.49 tok/s`** |
| **`Qwen2.5-0.5B-Instruct`** (`Q8` head, 630M) | `Q5_0` + `Q4_K` + `Q6_K` + `Q8_0` | `641.3 MB` | **`230.5 tok/s`** | **`90.66 tok/s`** |
| **`SmolLM2-135M-Instruct`** (native & **`.tchain` 26-shard**, 135M) | `Q5_0` + `Q4_K` + `Q6_K` + `Q8_0` | `124.1 MB` | **`429.5–614.0 tok/s`** | **`216.4–247.3 tok/s`** |
| **`SmolLM2-135M-Instruct`** (**Browser WebGPU WGSL**) | `Q8_32` GPU (from `Q4_K_M`) | **`189.9 MB` VRAM** | `< 0.1 s` | **`78.3 tok/s`** |
| **`SmolLM2-135M-Instruct`** (**Browser WASM `simd128` 1T**) | `Q5_0` + `Q4_K` + `Q6_K` + `Q8_0` | **`98.8 MB` RAM** | **`22.1 tok/s`** | **`31.5 tok/s`** |

## Quick Start
```bash
# Install directly from crates.io (0 external dependencies!):
cargo install bitnet-tryte

# Interactive PowerShell / Terminal Control Center (1-key chat, server, .tchain Studio, bench):
bitnet-tryte ui

# List built-in model presets & run Microsoft BitNet-2B or Google Gemma-3-1B in ONE command:
bitnet-tryte models
bitnet-tryte run bitnet-2b
bitnet-tryte run gemma-3-1b

# Embed models directly into a pure-Rust SHA-256 + Merkle .tchain blockchain & run with receipts:
bitnet-tryte chain init models.tchain --with-demo
bitnet-tryte chain embed models.tchain smollm2-135m
bitnet-tryte chain embed models.tchain gemma-3-1b --chunk-mb 16
bitnet-tryte chain verify models.tchain
bitnet-tryte chain run models.tchain gemma-3-1b --chat --prompt "Hello!" --record-receipt

# Or launch the OpenAI HTTP/SSE server + embedded Web Chat Workbench at http://127.0.0.1:8080/
bitnet-tryte serve bitnet-2b --q8-kv

# Or build & test from source (27 unit tests, 0 crates):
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
  version      = {0.10.1},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25087354},
  url          = {https://doi.org/10.5281/zenodo.25087354}
}
```

## License
MIT — see [LICENSE](LICENSE).
