# `bitnet-tryte`

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25087354.svg)](https://doi.org/10.5281/zenodo.25087354)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Dependencies: 0](https://img.shields.io/badge/crates.io%20deps-0-brightgreen.svg)](Cargo.toml)

A **zero-dependency pure-Rust** (`0` external crates!) 1.58-bit balanced-ternary (`{-1, 0, +1}`) LLM inference engine running **Microsoft's real 2.4-billion-parameter `BitNet-b1.58-2B-4T`** (`GGML_TYPE_I2_S`, `TQ1_0`, `TQ2_0`) end-to-end at **20–23 tokens/sec** on CPU via dual-architecture **T-MAC 16-byte register-LUT SIMD (`ARM64 NEON vqtbl1q_s8` & `x86_64 AVX2 vpshufb`)** — spun out from the formally verified ternary hardware stack of `tryte-vm-lean`.

## Highlights (`v0.2.0`)
- **Zero external dependencies**: Pure Rust stdlib (`edition = 2021`). Compiles to a single self-contained binary in ~7 seconds with `0` crates.
- **Runs Real `microsoft/bitnet-b1.58-2B-4T` Out of the Box**:
  - Supports all three GGUF ternary formats: **`GGML_TYPE_I2_S` (`36`, Microsoft `bitnet.cpp`)**, **`GGML_TYPE_TQ1_0` (`34`, `1.6875 bpw`)**, and **`GGML_TYPE_TQ2_0` (`35`, `2.0625 bpw`)**, plus `F16`, `BF16`, `Q8_0`, and `F32`.
  - Full **Llama-3 / GPT-2 256-entry byte-level BPE tokenizer** (`Ġ` space, `Ċ` newline, `<|...|>` special-token splitting, and Llama-3 chat template) + SentencePiece fallback.
  - Parallel multi-core 30-layer loading (**`1.6–1.9 s` cold start**), compact `F16` token embeddings (**`1.12 GB` total model RAM**), zero-allocation `ForwardScratch`, NeoX RoPE, GQA (`20` Q / `5` KV heads), Sub-RMSNorm (`attn_sub_norm` / `ffn_sub_norm`), `ReLU²` / `SwiGLU`, KV-Cache, and `temperature` / `top-k` / `top-p` / `repeat-penalty` sampling.
  - Interactive streaming multi-turn **`bitnet-tryte chat <model.gguf>`** REPL (`/reset`, `/stats`, `/quit`).
- **Dual-Architecture T-MAC 16-Byte Register-LUT SIMD (`TL1`, 2.0 bits/weight)**:
  - **ARM64 NEON (`vqtbl1q_s8` + `vaddl_s8`)** & **x86_64 AVX2 (`vpshufb` / `_mm256_shuffle_epi8`)** processing `32` output rows × `4` columns = **128 multiplication-free ternary MACs per loop iteration**.
  - Persistent zero-spawn `TmacPool` (`std::sync::Barrier`) powering all 7 ternary projections per layer and parallel `F16` `lm_head` (`128,256`-vocab) logits.
  - **Beats `INT8` by `2.27×–3.90×` and `FP32` by `62×–116×`** on `BitNet-b1.58-2B-4T` layer shapes (`cos >= 0.99985` vs exact FP32).
- **Tryte-VM Hardware Parity (`verify-trytevm`)**:
  - Implements both compact `Byte5` (`5` trits/byte, `1.60 bits/w`, `19.88×` vs FP32) and Tryte-VM `Tryte6` (`6` trits/tryte, `[-364, +364]`), reproducing `tryte-vm-lean` Set `CR`'s 4-token Causal Transformer (`36` packed trytes, `1,008` switch-level MACs, `24/24` output coordinates, `23/24` `W_Q` antibody breaks) and Set `CM` MLP (`27/27`) bit-for-bit.

## Measured End-to-End `BitNet-b1.58-2B-4T` Benchmarks
Measured in `--release` on a 12-core **Snapdragon X Elite (`aarch64-pc-windows-msvc`, ARM64 NEON `vqtbl1q_s8`, 12-thread `TmacPool`)** running Microsoft's official `ggml-model-i2_s.gguf` (`1.18 GB` on disk, `30` layers, `d=2560`, `d_ff=6912`, `128,256` vocab, `2.41B` weights):

| Metric | Measured (`bitnet-tryte v0.2.0`) |
|---|---:|
| Cold Model Load + T-MAC Compilation (30 layers) | **`1.61–1.86 s`** |
| Model Memory Footprint (`496.9 MB` T-MAC + `626.2 MB` F16 embd) | **`1.12 GB`** |
| Prompt Prefill Throughput (`6–35` BPE tokens) | **`33.8–35.2 tok/s`** |
| Autoregressive Decode Throughput (greedy, full 128k `lm_head`) | **`20.3–22.7 tok/s`** |
| External `crates.io` Dependencies | **`0`** |

### Real Sample Output (`BitNet-b1.58-2B-4T`, `--temp 0`)
```text
$ bitnet-tryte run-gguf models/ggml-model-i2_s.gguf --chat \
    --prompt "Explain balanced ternary computing in two concise sentences." --steps 96 --temp 0

=== bitnet-tryte v0.2.0 GGUF T-MAC Inference ===
  Backend  : ARM64 NEON vqtbl1q_s8 (T-MAC TL1) (12 persistent threads)
  Model    : arch=bitnet-b1.58, layers=30, d=2560, heads=20/5, d_ff=6912, vocab=128256
  Memory   : loaded in 1862.3 ms | T-MAC weights: 496.9 MB | F16 embd: 626.2 MB
  Prompt   : "Explain balanced ternary computing in two concise sentences." (35 BPE tokens)

Balanced ternary computing uses three values: -1, 0, and 1, instead of the traditional binary
system's 0 and 1. This allows for more efficient representation and manipulation of data,
particularly in applications involving high-speed arithmetic operations and parallel processing.

  Stats    : Prefill 35 tok in 995.1 ms (35.2 tok/s) | Decode 55 tok in 2664.5 ms (20.27 tok/s)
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
# 1. Run all unit, GGUF I2_S/TQ1_0/TQ2_0, BPE, 6912-col T-MAC SIMD, and Tryte-VM parity tests
cargo test

# 2. Build optimized release binary (0 external crates)
cargo build --release

# 3. Download Microsoft's official 2B ternary checkpoint (~1.18 GB) and chat live!
mkdir -p models
curl -L -o models/ggml-model-i2_s.gguf \
  https://huggingface.co/microsoft/bitnet-b1.58-2B-4T-gguf/resolve/main/ggml-model-i2_s.gguf

./target/release/bitnet-tryte chat models/ggml-model-i2_s.gguf
./target/release/bitnet-tryte run-gguf models/ggml-model-i2_s.gguf --chat \
  --prompt "Explain balanced ternary computing in two concise sentences." --steps 96 --temp 0

# 4. Run T-MAC SIMD vs INT8 vs FP32 kernel benchmark
./target/release/bitnet-tryte bench

# 5. Cross-verify bit-for-bit parity with tryte-vm-lean Set CR & Set CM
./target/release/bitnet-tryte verify-trytevm

# 6. Export/inspect a standalone TQ1_0 GGUF checkpoint or .tryt Byte5/Tryte6 tensor
./target/release/bitnet-tryte gguf-export demo.gguf
./target/release/bitnet-tryte gguf-inspect demo.gguf
./target/release/bitnet-tryte quantize 256 256 weights.tryt --byte5
./target/release/bitnet-tryte inspect weights.tryt
```

## Citation
If you use `bitnet-tryte` in research or software, please cite the archived Zenodo release ([CITATION.cff](CITATION.cff)):

```bibtex
@software{cruise_bitnet_tryte_2026,
  author       = {Cruise, Owen},
  title        = {{bitnet-tryte: Zero-Dependency Pure-Rust 1.58-Bit BitNet GGUF \& T-MAC SIMD Inference Engine}},
  year         = {2026},
  version      = {0.2.0},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25087354},
  url          = {https://doi.org/10.5281/zenodo.25087354}
}
```

## License
MIT — see [LICENSE](LICENSE).
