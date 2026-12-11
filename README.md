# `bitnet-tryte`

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25087354.svg)](https://doi.org/10.5281/zenodo.25087354)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Dependencies: 0](https://img.shields.io/badge/crates.io%20deps-0-brightgreen.svg)](Cargo.toml)

A **zero-dependency pure-Rust** (`0` external crates, `620 KB` standalone binary!) 1.58-bit balanced-ternary (`{-1, 0, +1}`) LLM inference engine, **OpenAI-compatible HTTP/SSE server**, and **embedded offline Web Chat UI** running **Microsoft's real 2.4-billion-parameter `BitNet-b1.58-2B-4T`** (`GGML_TYPE_I2_S`, `TQ1_0`, `TQ2_0`) at up to **25.8 tokens/sec** in **829.6 MB RAM** on CPU — spun out from the formally verified ternary hardware stack of `tryte-vm-lean`.

## Highlights (`v0.3.0`)
- **Zero external dependencies**: Pure Rust stdlib (`edition = 2021`). Compiles to a single self-contained binary in ~7 seconds with `0` crates — including the HTTP/1.1 + SSE server, RFC-8259 JSON parser, BPE tokenizer, and embedded dark-mode browser UI.
- **OpenAI-Compatible Local Server + Embedded Web Chat UI (`bitnet-tryte serve`)**:
  - Pure `std::net::TcpListener` serving `GET /` (offline dark-mode Web Chat UI with live SIMD/RAM/tok/s/KV-hit telemetry, Stop/Reset, and sampling sliders), `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` (SSE `stream: true` & JSON `stream: false`), `POST /v1/completions`, and `POST /v1/reset`.
  - Works seamlessly with Open WebUI, Continue, Python OpenAI SDK, `curl`, or any browser at `http://127.0.0.1:8080/`.
- **SIMD `F16` + Optional `--q8-head` (`Q8_0 SDOT`) 128k-Vocab `lm_head` & Incremental KV-Cache Reuse**:
  - **Lossless default (`F16 SIMD`)**: Hardware ARM64 `fcvtl`/`vfmaq_f32` & x86_64 `AVX2` + `F16C` + `FMA` streaming `lm_head` (**`22.91 tok/s`**).
  - **Low-RAM / fastest opt-in (`--q8-head`)**: Parallel per-64-element `Q8_0` embedding quantization with hardware ARM64 NEON `vdotq_s32` (`SDOT`) / x86_64 `AVX2` integer dot products — drops total 2.4B model RAM from **`1,123.1 MB` → `829.6 MB` (`-26.1%`)** and boosts decode to **`24.47–25.81 tok/s`**.
  - **Incremental Prefix-Matched KV-Cache Reuse**: Both `chat` and `serve` automatically reuse matching cached KV prefixes across turns (`3.0×` faster Turn-2 TTFT, bit-identical to full prefill).
- **Runs Real `microsoft/bitnet-b1.58-2B-4T` Out of the Box**:
  - Supports `GGML_TYPE_I2_S` (`36`), `GGML_TYPE_TQ1_0` (`34`, `1.6875 bpw`), and `GGML_TYPE_TQ2_0` (`35`, `2.0625 bpw`), plus `F16`, `BF16`, `Q8_0`, and `F32`.
  - Full **Llama-3 / GPT-2 256-entry byte-level BPE tokenizer** (`Ġ`, `Ċ`, `<|...|>` special-token splitting, Llama-3 chat headers, `<|eot_id|>` stop detection) + SentencePiece fallback.
  - Dual-architecture **T-MAC 16-byte register-LUT SIMD (`TL1`, 2.0 bpw)** (`ARM64 NEON vqtbl1q_s8` & `x86_64 AVX2 vpshufb`, **128 ternary MACs/iter**, **104.4 GMAC/s**, `3.90×` faster than `INT8`).
- **Tryte-VM Hardware Parity (`verify-trytevm`)**:
  - Bit-for-bit reproduction of `tryte-vm-lean` Set `CR` 4-token Causal Transformer (`36` packed trytes, `1,008` MACs, `24/24` outputs, `23/24` `W_Q` antibody breaks) and Set `CM` MLP (`27/27`).

## Measured End-to-End `BitNet-b1.58-2B-4T` Benchmarks
Measured in `--release` on a 12-core **Snapdragon X Elite (`aarch64-pc-windows-msvc`, ARM64 NEON, 12-thread `TmacPool`)** running Microsoft's official `ggml-model-i2_s.gguf` (`1.18 GB` on disk, `30` layers, `d=2560`, `d_ff=6912`, `128,256` vocab, `2.41B` weights):

| Mode (`BitNet-b1.58-2B-4T`) | Total Model RAM | Cold Load | Decode Throughput | Turn-2 Prefill (TTFT) |
|---|---:|---:|---:|---:|
| `v0.2.0` (`F16` LUT, full re-prefill) | `1,123.1 MB` | `1.86 s` | `20.27 tok/s` | `1,554 ms` (`56` tok) |
| **`v0.3.0` Lossless `F16 SIMD` (`fcvtl`)** | `1,123.1 MB` | `2.55 s` | **`22.91 tok/s`** | `~550 ms` (KV reuse) |
| **`v0.3.0` `--q8-head` (`Q8_0 SDOT`)** | **`829.6 MB`** (`-26.1%`) | `2.33–2.46 s` | **`24.47–25.81 tok/s`** | **`520 ms`** (`39` tok reused, **3.0× faster**) |

### Multi-Turn Interactive Chat (`--q8-head`, `--temp 0`)
```text
$ bitnet-tryte chat models/ggml-model-i2_s.gguf --q8-head --temp 0

=== bitnet-tryte v0.3.0 Interactive Chat ===
  Model   : bitnet-b1.58 (30 layers, d=2560, vocab=128256) loaded in 2333.8 ms (496.9 MB T-MAC + 332.7 MB Q8_0 SDOT embd)
  Backend : ARM64 NEON vqtbl1q_s8 (T-MAC TL1) (12 threads) | temp=0.00, top_k=40, top_p=0.90

You> What is the capital of France?
BitNet> The capital of France is Paris.
  [kv reused 0 tok | new prefill 32 tok in 951 ms | decode 7 tok @ 25.81 tok/s]

You> And what river runs through it?
BitNet> The Seine River runs through Paris.
  [kv reused 39 tok | new prefill 17 tok in 520 ms | decode 8 tok @ 21.43 tok/s]

You> What famous tower is there?
BitNet> The Eiffel Tower is a famous landmark in Paris.
  [kv reused 64 tok | new prefill 16 tok in 579 ms | decode 12 tok @ 23.16 tok/s]
```

## Measured T-MAC SIMD Kernel Benchmarks
Measured in `--release` on the same 12-core **Snapdragon X Elite (`aarch64-pc-windows-msvc`)**:

| Layer Shape (BitNet-b1.58-2B-4T Scale) | FP32 (1T) | INT8 (1T) | T-MAC SIMD (1T) | T-MAC SIMD (8T) | Speedup vs INT8 / FP32 | Cosine Parity |
|---|---:|---:|---:|---:|---:|---:|
| `512 × 512` (`200` iters) | `43.50 ms` | `1.59 ms` | `0.71 ms` (`73.8 GMAC/s`) | **`0.70 ms`** (`74.6 GMAC/s`) | **`2.27×`** / `62.1×` | `0.99986` |
| `2560 × 2560` (`40` iters, Q/K/V/O) | `288.12 ms` | `9.87 ms` | **`2.83 ms`** (`92.7 GMAC/s`) | `2.96 ms` (`88.5 GMAC/s`) | **`3.49×`** / `101.8×` | `0.99986` |
| `6912 × 2560` (`20` iters, FFN gate/up) | `393.65 ms` | `13.22 ms` | `6.00 ms` (`58.9 GMAC/s`) | **`3.39 ms`** (**`104.4 GMAC/s`**) | **`3.90×`** / **`116.1×`** | `0.99985` |

## Quick Start
```bash
# 1. Run all 17 unit tests (GGUF I2_S/TQ1_0/TQ2_0, BPE, 6912-col T-MAC, F16/Q8_0 SIMD, KV reuse, JSON, Tryte-VM)
cargo test

# 2. Build optimized standalone release binary (0 external crates)
cargo build --release

# 3. Download Microsoft's official 2B ternary checkpoint (~1.18 GB)
mkdir -p models
curl -L -o models/ggml-model-i2_s.gguf \
  https://huggingface.co/microsoft/bitnet-b1.58-2B-4T-gguf/resolve/main/ggml-model-i2_s.gguf

# 4. Launch the OpenAI-compatible HTTP/SSE server + embedded Web Chat UI at http://127.0.0.1:8080/
./target/release/bitnet-tryte serve models/ggml-model-i2_s.gguf --q8-head

#    Or query the OpenAI API from any client / curl:
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"bitnet2b","stream":false,"temperature":0,"messages":[{"role":"user","content":"What is the capital of France?"}]}'

# 5. Or run directly in the terminal (streaming REPL or one-shot):
./target/release/bitnet-tryte chat models/ggml-model-i2_s.gguf --q8-head
./target/release/bitnet-tryte run-gguf models/ggml-model-i2_s.gguf --chat \
  --prompt "Explain balanced ternary computing in two concise sentences." --steps 96 --temp 0

# 6. Run T-MAC SIMD kernel benchmark & Tryte-VM Set CR/CM parity verification:
./target/release/bitnet-tryte bench
./target/release/bitnet-tryte verify-trytevm
```

## Citation
If you use `bitnet-tryte` in research or software, please cite the archived Zenodo release ([CITATION.cff](CITATION.cff)):

```bibtex
@software{cruise_bitnet_tryte_2026,
  author       = {Cruise, Owen},
  title        = {{bitnet-tryte: Zero-Dependency Pure-Rust 1.58-Bit BitNet GGUF \& T-MAC SIMD Inference Engine}},
  year         = {2026},
  version      = {0.3.0},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25087354},
  url          = {https://doi.org/10.5281/zenodo.25087354}
}
```

## License
MIT — see [LICENSE](LICENSE).
