# `bitnet-tryte`

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25087354.svg)](https://doi.org/10.5281/zenodo.25087354)
[![Live WASM Demo](https://img.shields.io/badge/Live%20WASM%20simd128-GitHub%20Pages-0ea5e9.svg)](https://blobicue.github.io/bitnet-tryte/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Dependencies: 0](https://img.shields.io/badge/crates.io%20deps-0-brightgreen.svg)](Cargo.toml)

A **zero-dependency pure-Rust** (`0` external crates!) 1.58-bit balanced-ternary (`{-1, 0, +1}`) LLM inference engine, **OpenAI-compatible HTTP/SSE server**, **embedded offline Web Chat UI**, and **browser-native WebAssembly `simd128` (`i8x16_swizzle`) engine** running **Microsoft's real 2.4-billion-parameter `BitNet-b1.58-2B-4T`** (`GGML_TYPE_I2_S`, `TQ1_0`, `TQ2_0`) at up to **97.8 tok/s batched prefill** and **27.3 tok/s decode** in **829.6 MB RAM** on CPU — spun out from the formally verified ternary hardware stack of `tryte-vm-lean`.

> **Try it live in your browser (zero servers, zero crates):** [**`https://blobicue.github.io/bitnet-tryte/`**](https://blobicue.github.io/bitnet-tryte/)
> Run live WASM `simd128` (`i8x16_swizzle`) T-MAC benchmarks on your CPU (**29.22 GMAC/s**, `9.59×` faster than `INT8`), inspect even multi-GB local `.gguf` files client-side in ~44 ms, or run Tryte-VM hardware parity & 1.58-bit quantization heatmaps directly in the tab.

## Highlights (`v0.4.0`)
- **Zero external dependencies**: Pure Rust stdlib (`edition = 2021`). Compiles cleanly to both a `~630 KB` standalone native binary and a `310 KB` WASM `simd128` module with `0` crates (no `wasm-bindgen`, no `tokio`, no `serde`).
- **Triple-Architecture T-MAC 16-Byte Register-LUT SIMD (`TL1`, 2.0 bits/weight)**:
  - **ARM64 NEON (`vqtbl1q_s8` + `vaddl_s8`)** — up to **`104.4 GMAC/s`** (`3.90×` faster than `INT8`, `116.1×` faster than `FP32`).
  - **x86_64 AVX2 (`vpshufb` / `_mm256_shuffle_epi8`)** — runtime `is_x86_feature_detected!("avx2")` dispatch.
  - **WebAssembly `simd128` (`i8x16_swizzle`)** — **`29.22 GMAC/s`** single-threaded in V8 (`9.59×` faster than `INT8`, `24.36×` faster than `FP32`, `cos = 0.999854`).
- **Batched T-MAC GEMM Prefill (`3.13×` Faster Prompt Ingestion) & Optional `--q8-kv` Cache**:
  - Automatically batches prompts `>= 4` tokens (`B <= 16`) so each `20–54 KB` weight tile stays resident in L1d/L2 across the batch — jumping 35-token prompt prefill from **`31.3 tok/s` → `97.8 tok/s`** (`144`-token prompts at `84.4 tok/s`), unit-tested bit-identical to single-token prefill.
  - **Optional `--q8-kv` symmetric per-head KV cache**: Cuts KV cache memory **`3.88×`** (`153.6 KB/tok` → `39.6 KB/tok`, lossless `F32` KV remains default).
  - **Incremental Prefix-Matched KV-Cache Reuse**: Both `chat` and `serve` reuse matching cached KV prefixes across multi-turn conversations (`3.0×` faster follow-up TTFT).
- **SIMD `F16` + Optional `--q8-head` (`Q8_0 SDOT`) 128k-Vocab `lm_head`**:
  - Lossless default (`F16 SIMD`): hardware ARM64 `fcvtl`/`vfmaq_f32` & x86_64 `AVX2`+`F16C`+`FMA` (`22.91 tok/s`).
  - Opt-in `--q8-head` (`Q8_0 SDOT`): parallel per-64-element `Q8` quantization with ARM64 NEON `vdotq_s32` — cuts total 2.4B model RAM by **`-26.1%` (`1,123.1 MB` → `829.6 MB`)** and boosts decode to **`27.31 tok/s`**.
- **OpenAI-Compatible HTTP/SSE Server + Embedded Offline Web Chat UI (`bitnet-tryte serve`)**:
  - Pure `std::net::TcpListener` exposing `GET /` (offline dark-mode Web Chat UI with live SIMD/RAM/Head/KV/tok-s telemetry), `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` (SSE `stream: true` & JSON `stream: false`), `POST /v1/completions`, and `POST /v1/reset`.
- **Tryte-VM Hardware Parity (`verify-trytevm`)**:
  - Bit-for-bit reproduction of `tryte-vm-lean` Set `CR` 4-token Causal Transformer (`36` packed trytes, `1,008` MACs, `24/24` outputs, `23/24` `W_Q` antibody breaks) and Set `CM` MLP (`27/27`).

## Measured End-to-End `BitNet-b1.58-2B-4T` Benchmarks
Measured in `--release` on a 12-core **Snapdragon X Elite (`aarch64-pc-windows-msvc`, ARM64 NEON, 12-thread `TmacPool`)** running Microsoft's official `ggml-model-i2_s.gguf` (`1.18 GB` on disk, `30` layers, `d=2560`, `d_ff=6912`, `128,256` vocab, `2.41B` weights):

| Version & Mode (`BitNet-b1.58-2B-4T`) | Model RAM | KV Bytes / tok | 35-tok Prefill | Decode Throughput |
|---|---:|---:|---:|---:|
| `v0.2.0` (`F16` LUT, 1-tok prefill, `F32` KV) | `1,123.1 MB` | `153.6 KB` | `35.2 tok/s` (`995 ms`) | `20.27 tok/s` |
| `v0.3.0` (`F16 SIMD`, 1-tok prefill, `F32` KV) | `1,123.1 MB` | `153.6 KB` | `27.5 tok/s` (`1,274 ms`) | `22.91 tok/s` |
| `v0.3.0` (`--q8-head`, 1-tok prefill, `F32` KV) | `829.6 MB` | `153.6 KB` | `31.3 tok/s` (`1,120 ms`) | `24.47 tok/s` |
| **`v0.4.0` (`--q8-head`, Batched Prefill, `F32` KV)** | **`829.6 MB`** | `153.6 KB` | **`95.8 tok/s`** (`366 ms`) | **`27.31 tok/s`** |
| **`v0.4.0` (`--q8-head --q8-kv`, Batched Prefill)** | **`829.6 MB`** | **`39.6 KB` (`3.88×` smaller)** | **`97.8 tok/s`** (**`358 ms`**, `3.13×` faster) | **`26.77 tok/s`** |

*(144-token long prompt prefill with `--q8-head --q8-kv`: `84.4 tok/s` / `1.71 s`.)*

## Measured T-MAC SIMD Kernel Benchmarks (Native & Browser WASM)
| Platform & Shape | FP32 | INT8 | T-MAC SIMD | Speedup vs INT8 / FP32 | Cosine Parity |
|---|---:|---:|---:|---:|---:|
| **ARM64 NEON `vqtbl1q_s8` (8T)** — `6912 × 2560` | `393.65 ms` | `13.22 ms` | **`3.39 ms` (`104.4 GMAC/s`)** | **`3.90×`** / **`116.1×`** | `0.99985` |
| **ARM64 NEON `vqtbl1q_s8` (1T)** — `2560 × 2560` | `288.12 ms` | `9.87 ms` | **`2.83 ms` (`92.7 GMAC/s`)** | **`3.49×`** / `101.8×` | `0.99986` |
| **WASM `simd128` `i8x16_swizzle` (1T, V8)** — `1024 × 1024` | `34.96 ms` | `13.77 ms` | **`1.44 ms` (`29.22 GMAC/s`)** | **`9.59×`** / **`24.36×`** | `0.99985` |

## Quick Start
```bash
# 1. Run all 17 unit tests (GGUF I2_S/TQ1_0/TQ2_0, BPE, 6912-col T-MAC, F16/Q8_0 SIMD, Batched Prefill, Q8 KV, JSON, Tryte-VM)
cargo test

# 2. Build optimized standalone native release binary (0 external crates)
cargo build --release

# 3. Download Microsoft's official 2B ternary checkpoint (~1.18 GB)
mkdir -p models
curl -L -o models/ggml-model-i2_s.gguf \
  https://huggingface.co/microsoft/bitnet-b1.58-2B-4T-gguf/resolve/main/ggml-model-i2_s.gguf

# 4. Launch the OpenAI-compatible HTTP/SSE server + embedded Web Chat UI at http://127.0.0.1:8080/
./target/release/bitnet-tryte serve models/ggml-model-i2_s.gguf --q8-head --q8-kv

# 5. Or run directly in the terminal (streaming REPL or one-shot):
./target/release/bitnet-tryte chat models/ggml-model-i2_s.gguf --q8-head --q8-kv
./target/release/bitnet-tryte run-gguf models/ggml-model-i2_s.gguf --q8-head --q8-kv --chat \
  --prompt "Explain balanced ternary computing in two concise sentences." --steps 64 --temp 0

# 6. Rebuild the zero-dependency WASM simd128 browser module (docs/bitnet_tryte.wasm):
RUSTFLAGS="-C target-feature=+simd128" \
  cargo rustc --lib --target wasm32-unknown-unknown --release --crate-type=cdylib
cp target/wasm32-unknown-unknown/release/bitnet_tryte.wasm docs/bitnet_tryte.wasm
```

## Citation
If you use `bitnet-tryte` in research or software, please cite the archived Zenodo release ([CITATION.cff](CITATION.cff)):

```bibtex
@software{cruise_bitnet_tryte_2026,
  author       = {Cruise, Owen},
  title        = {{bitnet-tryte: Zero-Dependency Pure-Rust 1.58-Bit BitNet GGUF \& T-MAC SIMD Inference Engine}},
  year         = {2026},
  version      = {0.4.0},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25087354},
  url          = {https://doi.org/10.5281/zenodo.25087354}
}
```

## License
MIT — see [LICENSE](LICENSE).
