# `bitnet-tryte`

[![Crates.io](https://img.shields.io/crates/v/bitnet-tryte.svg)](https://crates.io/crates/bitnet-tryte)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25087354.svg)](https://doi.org/10.5281/zenodo.25087354)
[![CI](https://github.com/Blobicue/bitnet-tryte/actions/workflows/ci.yml/badge.svg)](https://github.com/Blobicue/bitnet-tryte/actions/workflows/ci.yml)
[![Live Browser LLM Demo](https://img.shields.io/badge/Live%20Browser%20LLM-GitHub%20Pages-0ea5e9.svg)](https://blobicue.github.io/bitnet-tryte/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Dependencies: 0](https://img.shields.io/badge/crates.io%20deps-0-brightgreen.svg)](Cargo.toml)

A **zero-dependency pure-Rust** (`0` external crates!) 1.58-bit balanced-ternary (`{-1, 0, +1}`), **Google Gemma 2/3**, **Alibaba Qwen3**, **Microsoft Phi-3/3.5/4**, & universal **GGUF (`I2_S`, `TQ1_0`, `TQ2_0`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q5_0`, `Q4_0`, `Q8_0`, `F16`, `BF16`, `F32`)** LLM inference engine with a built-in **Ed25519-Signed P2P `.tchain` Model Blockchain**, **OpenAI-compatible HTTP/SSE server**, **interactive PowerShell Control Center**, and **full-model browser WebGPU WGSL + WASM `simd128` Web Worker** engine!

> **Chat on your browser GPU & sync Ed25519 `.tchain` blockchains (zero servers, zero install, zero crates):** [**`https://blobicue.github.io/bitnet-tryte/`**](https://blobicue.github.io/bitnet-tryte/)
> Click one button to load **`SmolLM2-135M-Instruct` (`105 MB`, `78.3 tok/s` WebGPU WGSL)**, **`Qwen3-0.6B` (`462 MB`, QK-Norm)**, or **`Qwen2.5-0.5B` (`491 MB`)**, mine or **P2P-sync an Ed25519-signed `.tchain` blockchain** in Tab 4, or load an on-chain model straight into WebGPU chat!

## Highlights (`v0.11.0`)
- **Pure-Rust RFC 8032 Ed25519 Signing + P2P `.tchain` Sync (`src/ed25519.rs` & `src/chain_net.rs`, `0` Crates!)**:
  - Built-in FIPS 180-4 **SHA-512** + **RFC 8032 Ed25519** (`bitnet-tryte chain keygen publisher.tkey`, verified against RFC 8032 Section 7.1 Vectors 1–3) signs `MODEL_INLINE`, `MODEL_MANIFEST`, and `INFER_RECEIPT` blocks (`--key publisher.tkey`) and verifies every signature automatically in `chain verify` and Browser Tab 4.
  - Zero-dependency CORS-enabled HTTP/1.1 P2P sync node (`bitnet-tryte chain serve models.tchain --port 8090`, serving `/chain/info`, `/chain/block/<h>`, `/chain/proof/<model>/<idx>`, `/chain/raw`) + incremental pull-and-verify client (`bitnet-tryte chain sync local.tchain http://127.0.0.1:8090`) and live **Tab 4 Browser Peer Sync**.
- **Broader Model Families (`Q3_K`, Microsoft Phi-3/3.5/4, Alibaba Qwen3) + Full Browser WebGPU WGSL Parity**:
  - Native **`GGML_TYPE_Q3_K`** (`110 B / 256 weights`, `3.44 bpw`), **Microsoft Phi-3 / Phi-3.5 / Phi-4** zero-copy row-slicing for fused `attn_qkv.weight` & `ffn_up.weight`, plus new **`qwen3-0.6b`** (`208.0 tok/s` prefill, **`73.10 tok/s`** decode!) and **`phi-3.5-mini`** presets (`8` presets total).
  - Upgraded **`docs/webgpu_llm.js`** to 8 compact WGSL shaders (adding `WGSL_HEAD_RMSNORM`, `embed_scale`, `GeGLU`, `post_attn_norm`/`post_ffn_norm`, dual local/global RoPE + Sliding Window Attention, and attention/final logit softcapping) for full Gemma 2/3 & Qwen3 browser WebGPU parity!
- **Zero-Dep PowerShell / Terminal Control Center (`bitnet-tryte ui` & `src/term.rs`)**:
  - Native Windows VT100 TrueColor + UTF-8 console init (`kernel32.dll` FFI, `0` crates) with pixel-aligned rounded Unicode cards, interactive **`bitnet-tryte ui`** launcher (1-key chat across all 8 presets, `.tchain` Studio with Keygen/Serve/Sync, Local Web Server, Benchmarks), live shard-mining progress bars, and in-chat slash commands (`/help`, `/temp`, `/max`, `/json on|off`, `/system`, `/save <file.md>`, `/stats`, `/reset`, `/clear`).
- **Built-In Hybrid Model Blockchain (`.tchain` — `src/chain.rs`, `0` Crates!)**:
  - FIPS 180-4 **SHA-256** + **domain-separated Binary Merkle Trees** + Proof-of-Work block headers (`chain init|embed|list|inspect|verify|run|keygen|serve|sync`). Compact 1.58-bit models embed inline (`MODEL_INLINE`); full LLMs (`SmolLM2-135M`, `Gemma-3-1B`, `Qwen3-0.6B`, `Phi-3.5-mini`, `BitNet-2B`) split across Merkle-linked `MODEL_SHARD` blocks + verifiable `INFER_RECEIPT` blocks.
- **Zero external dependencies**: Pure Rust stdlib (`edition = 2021`). Live on [**crates.io**](https://crates.io/crates/bitnet-tryte) (`cargo install bitnet-tryte`) — `31/31` unit tests, `0` warnings (`-D warnings`), `0` crates.
- **Ollama-Style One-Command Presets (`models`, `pull`, `run`, `serve`) & RFC-8259 Constrained JSON Mode**:
  - Presets: `bitnet-2b`, `gemma-3-1b`, `gemma-2-2b`, `qwen3-0.6b`, `phi-3.5-mini`, `llama-3.2-1b`, `qwen2.5-0.5b`, `smollm2-135m`, plus `response_format: { "type": "json_object" }` and embedded offline Web Chat UI (`127.0.0.1:8080`).
- **Triple-Arch K-Quant SIMD (`ARM64 NEON`, `x86_64 AVX2`, `WASM simd128`) + Lock-Free Spin-Then-Park Pool (`62.6–67.6 tok/s` on `BitNet-2B`!)** + **5-Platform Prebuilt Binaries** + **Tryte-VM Hardware Parity**.

## Measured End-to-End Real-Checkpoint Benchmarks
Measured in `--release` on a 12-core **Snapdragon X Elite (`aarch64-pc-windows-msvc`, default `8`-thread Spin-Then-Park `TmacPool`)** + browser **WebGPU WGSL (Adreno-7xx)** & single-threaded **WASM `simd128` (V8)**:

| Model & Mode | Quant Dtypes | RAM / VRAM | Prefill | Decode Throughput |
|---|---|---:|---:|---:|
| **`BitNet-b1.58-2B-4T`** (`--q8-head`, 2.41B) | `I2_S` (1.58b) | `829.6 MB` | `146.2 tok/s` | **`62.57–67.59 tok/s`** |
| **`BitNet-b1.58-2B-4T`** (`F16` lossless, 2.41B) | `I2_S` (1.58b) | `1,123.1 MB` | `136.5 tok/s` | **`50.00 tok/s`** |
| **`Google Gemma-3-1B-IT`** (native & **`.tchain` 49-shard**, 262k vocab) | `Q4_K` + `Q6_K` + `Q8_0` | `762.2 MB` | **`105.0 tok/s`** | **`35.45–44.96 tok/s`** |
| **`Alibaba Qwen3-0.6B`** (`q_dim=2048` + QK-Norm, 152k vocab) | `Q4_K` + `Q6_K` | `530.0 MB` | **`208.0 tok/s`** | **`73.10 tok/s`** |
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

# Embed & Ed25519-sign models in a .tchain blockchain, serve over P2P HTTP, and sync:
bitnet-tryte chain keygen publisher.tkey
bitnet-tryte chain init models.tchain --with-demo --key publisher.tkey
bitnet-tryte chain embed models.tchain qwen3-0.6b --chunk-mb 16 --key publisher.tkey
bitnet-tryte chain verify models.tchain
bitnet-tryte chain run models.tchain qwen3-0.6b --chat --prompt "Hello!" --record-receipt --key publisher.tkey
bitnet-tryte chain serve models.tchain --port 8090
# On another machine (or in Browser Tab 4):
bitnet-tryte chain sync replica.tchain http://127.0.0.1:8090

# Or launch the OpenAI HTTP/SSE server + embedded Web Chat Workbench at http://127.0.0.1:8080/
bitnet-tryte serve bitnet-2b --q8-kv

# Or build & test from source (31 unit tests, 0 crates):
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
  version      = {0.11.0},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25087354},
  url          = {https://doi.org/10.5281/zenodo.25087354}
}
```

## License
MIT — see [LICENSE](LICENSE).
