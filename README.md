# `bitnet-tryte`

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25087354.svg)](https://doi.org/10.5281/zenodo.25087354)
[![Live WASM + WebGPU Demo](https://img.shields.io/badge/Live%20WASM%20%2B%20WebGPU-GitHub%20Pages-0ea5e9.svg)](https://blobicue.github.io/bitnet-tryte/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Dependencies: 0](https://img.shields.io/badge/crates.io%20deps-0-brightgreen.svg)](Cargo.toml)

A **zero-dependency pure-Rust** (`0` external crates!) 1.58-bit balanced-ternary (`{-1, 0, +1}`) & universal **GGUF (`I2_S`, `TQ1_0`, `TQ2_0`, `Q4_K`, `Q6_K`, `Q4_0`, `Q8_0`, `F16`, `BF16`, `F32`)** LLM inference engine, **OpenAI-compatible HTTP/SSE server**, **embedded offline Web Chat UI**, and **browser-native WASM `simd128` + WebGPU WGSL** ternary engine — running **Microsoft's real 2.4-billion-parameter `BitNet-b1.58-2B-4T`** at **146–166 tok/s batched prefill** and **62.6–67.6 tok/s decode** in **829.6 MB RAM** (plus real **`Llama-3.2-1B-Instruct-Q4_K_M`** at **101 tok/s prefill / 41.7–63.5 tok/s decode**) on CPU!

> **Try it live in your browser (zero servers, zero crates):** [**`https://blobicue.github.io/bitnet-tryte/`**](https://blobicue.github.io/bitnet-tryte/)
> Benchmark live **WASM `simd128` (`i8x16_swizzle`, 26–29 GMAC/s)** + **WebGPU WGSL 2.0-bpw ternary compute shaders** directly in your browser, inspect even multi-GB local `.gguf` files client-side in ~37 ms, or verify Tryte-VM hardware parity & 1.58-bit quantization heatmaps.

## Highlights (`v0.6.0`)
- **Zero external dependencies**: Pure Rust stdlib (`edition = 2021`). Compiles with `0` warnings to a single **`724 KB`** standalone binary and a **`372 KB`** WASM `simd128` module with `0` crates (no `wasm-bindgen`, no `tokio`, no `serde`). Verified `crates.io`-ready via `cargo publish --dry-run`.
- **Lock-Free Spin-Then-Park Pool + Precomputed RoPE + NEON RMSNorm/GQA (`62.6–67.6 tok/s` Decode!)**:
  - Replaces OS futex barriers with a cache-line-padded atomic Spin-Then-Park pool (`0.0%` idle CPU in `serve`/`chat`), precomputes RoPE `(cos, sin)` tables (eliminating `~48,000` `powf`/`sin_cos` calls/token), and adds 2-row unrolled NEON `vdotq_s32` (`SDOT`) `lm_head` + NEON `vfmaq_f32` RMSNorm & GQA attention — jumping `BitNet-b1.58-2B-4T` `--q8-head` from `35.86` → **`62.57 tok/s`** (peak **`67.59 tok/s`**, **`3.1×`** vs `v0.2.0`) and lossless `F16 SIMD` from `32.37` → **`50.00 tok/s`**, with batched prefill reaching **`166.3 tok/s`**!
- **Universal `Q4_K_M` GGUF Support (`BitNet-b1.58` + Real `Llama-3.2` / `Qwen2.5` / `Phi` / `Mistral`)**:
  - Native `llama.cpp`-exact **`GGML_TYPE_Q4_K` (`4.50 bpw`)** and **`GGML_TYPE_Q6_K` (`6.56 bpw`)** decoders & ARM64 NEON `vdotq_s32` (`SDOT`) kernels with fused `Q4_K` `gate/up` projections, Llama-3.2 `rope_freqs.weight` scaling, Qwen2.5 Q/K/V biases + NeoX RoPE + ChatML (`<|im_start|>`/`<|im_end|>`) templates, plus `I2_S`, `TQ1_0`, `TQ2_0`, `Q4_0`, `Q8_0`, `F16`, `BF16`, and `F32`!
- **Browser WebGPU Ternary Compute Shaders (WGSL) + Triple-Arch T-MAC SIMD**:
  - **ARM64 NEON (`vqtbl1q_s8`)**, **x86_64 AVX2 (`vpshufb`)**, **WebAssembly `simd128` (`i8x16_swizzle`)**, and **WebGPU WGSL (`16` trits per `u32`, `2.0 bpw`)** verified against exact FP32 references.
- **Batched Prefill (`B <= 16`), Incremental Prefix-Matched KV Reuse & `--q8-kv` (`3.88×` Smaller KV)**:
  - Cuts KV-cache memory from `153.6 KB/tok` (`F32` default) → `39.6 KB/tok` (`--q8-kv`) with NEON `vdotq_s32` quantized Q·K attention while reusing matching prompt prefixes automatically across turns in `chat` and `serve`.
- **OpenAI-Compatible HTTP/SSE Server + Embedded Dark-Mode Web Chat UI (`bitnet-tryte serve`)**:
  - Pure `std::net::TcpListener` exposing `GET /`, `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` (SSE `stream: true` & JSON `stream: false`), `POST /v1/completions`, and `POST /v1/reset`.
- **Tryte-VM Hardware Parity (`verify-trytevm`)**:
  - Bit-for-bit reproduction of `tryte-vm-lean` Set `CR` 4-token Causal Transformer (`36` packed trytes, `1,008` MACs, `24/24` outputs, `23/24` `W_Q` antibody breaks) and Set `CM` MLP (`27/27`).

## Measured End-to-End Real-Checkpoint Benchmarks
Measured in `--release` on a 12-core **Snapdragon X Elite (`aarch64-pc-windows-msvc`, ARM64 NEON, default `8`-thread Spin-Then-Park `TmacPool`)** running Microsoft's official `BitNet-b1.58-2B-4T` (`ggml-model-i2_s.gguf`, `1.18 GB`, `2.41B` weights) and Meta's `Llama-3.2-1B-Instruct-Q4_K_M` (`807 MB`, `1.24B` weights, `Q4_K` + `Q6_K` + `rope_freqs.weight`):

| Version & Model / Mode | Model RAM | KV / tok | Prefill | Decode Throughput |
|---|---:|---:|---:|---:|
| `v0.2.0` `BitNet-2B` (`F16` LUT, 1-tok prefill) | `1,123.1 MB` | `153.6 KB` | `35.2 tok/s` | `20.27 tok/s` |
| `v0.4.0` `BitNet-2B` (`--q8-head`, Batched Prefill) | `829.6 MB` | `153.6 KB` | `95.8 tok/s` | `27.31 tok/s` |
| `v0.5.0` `BitNet-2B` (Fused QKV/FFN, `--q8-head`) | `829.6 MB` | `153.6 KB` | `114.1 tok/s` | `35.86 tok/s` |
| **`v0.6.0` `BitNet-2B` (`F16 SIMD` lossless default)** | `1,123.1 MB` | `153.6 KB` | **`136.5 tok/s`** | **`50.00 tok/s`** |
| **`v0.6.0` `BitNet-2B` (`--q8-head`, `F32` KV)** | **`829.6 MB`** | `153.6 KB` | **`146.2 tok/s`** | **`62.57–67.59 tok/s`** (**`3.1×` vs v0.2**) |
| **`v0.6.0` `BitNet-2B` (`--q8-head --q8-kv`, 111-tok)** | **`829.6 MB`** | **`39.6 KB` (`3.88×`)** | **`166.3 tok/s`** | **`34.15 tok/s`** |
| **`v0.6.0` `Llama-3.2-1B-Q4_K_M` (`F16` chat / completion)** | `1,058.1 MB` | `65.5 KB` | **`99.1 tok/s`** | **`41.74–63.49 tok/s`** |
| **`v0.6.0` `Llama-3.2-1B-Q4_K_M` (`--q8-head` chat)** | **`823.3 MB`** | `65.5 KB` | **`101.2 tok/s`** | **`30.41 tok/s`** |

## Quick Start
```bash
# Install from crates.io (once published) or build from source (0 external crates):
cargo install bitnet-tryte
# or:
git clone https://github.com/Blobicue/bitnet-tryte && cd bitnet-tryte
cargo test           # 20 unit tests (I2_S/TQ1_0/TQ2_0/Q4_K/Q6_K/Q4_0/Q8_0, fused QKV/FFN, KV reuse, JSON, Tryte-VM)
cargo build --release

# Download Microsoft's official 2B ternary checkpoint (~1.18 GB)
mkdir -p models
curl -L -o models/ggml-model-i2_s.gguf \
  https://huggingface.co/microsoft/bitnet-b1.58-2B-4T-gguf/resolve/main/ggml-model-i2_s.gguf

# Launch the OpenAI-compatible HTTP/SSE server + embedded Web Chat UI at http://127.0.0.1:8080/
./target/release/bitnet-tryte serve models/ggml-model-i2_s.gguf --q8-head --q8-kv

# Or chat directly in the terminal (or pass any Llama-3 / Qwen2.5 / Phi Q4_K_M, Q4_0, or Q8_0 GGUF!):
./target/release/bitnet-tryte chat models/ggml-model-i2_s.gguf --q8-head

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
  version      = {0.6.0},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25087354},
  url          = {https://doi.org/10.5281/zenodo.25087354}
}
```

## License
MIT — see [LICENSE](LICENSE).
