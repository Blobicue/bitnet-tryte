# `bitnet-tryte`

A **zero-dependency pure-Rust** (`0` external crates!) 1.58-bit balanced-ternary (`{-1, 0, +1}`) BitNet inference engine, **GGUF v2/v3 (`TQ1_0` / `TQ2_0` / `F16` / `BF16` / `Q8_0` / `F32`)** model loader + BPE tokenizer, and **dual-architecture T-MAC 16-byte register-LUT SIMD kernel (`ARM64 NEON vqtbl1q_s8` & `x86_64 AVX2 vpshufb`)** — spun out directly from the formally verified hardware stack of [`tryte-vm-lean`](https://github.com/Blobicue/tryte-vm-lean) (Sets `CJ`, `CM`, `CP`, `CR`).

## Highlights
- **Zero external dependencies**: Pure Rust stdlib (`edition = 2021`). Compiles cleanly in ~4 seconds with zero crates.
- **Dual-Architecture T-MAC 16-Byte Register-LUT SIMD (`TL1`, 2.0 bits/weight)**:
  - **ARM64 NEON (`vqtbl1q_s8` + `vaddl_s8`)** & **x86_64 AVX2 (`vpshufb` / `_mm256_shuffle_epi8`)** processing `32` output rows × `4` columns = **128 multiplication-free ternary MACs per loop iteration**.
  - Persistent zero-spawn `TmacPool` (`std::sync::Barrier`) for multi-core LLM layers.
  - **Beats `INT8` by `2.27×–3.90×` and `FP32` by `62×–116×`** on real `BitNet-b1.58-2B-4T` layer shapes (`cos >= 0.99985` vs exact FP32).
- **Real `llama.cpp`-Compatible GGUF v2/v3 Loader & Exporter**:
  - Bit-exact `GGML_TYPE_TQ1_0` (`54 B / 256 weights = 1.6875 bpw`) and `GGML_TYPE_TQ2_0` (`66 B / 256 weights = 2.0625 bpw`) decoders/encoders, plus `F16`, `BF16`, `Q8_0`, and `F32`.
  - Built-in zero-dependency BPE tokenizer (`tokenizer.ggml.tokens`, `merges` / `scores`, `<0xXX>` byte fallback).
  - Full `BitNet-b1.58` / Llama Causal Transformer engine: **RoPE**, **GQA**, **Sub-RMSNorm** (`attn_sub_norm` / `ffn_sub_norm`), **ReLU²** / **SwiGLU** gated FFN, tied or untied LM head, and **KV-Cache**.
- **Tryte-VM Hardware Parity (`verify-trytevm`)**:
  - Implements both compact `Byte5` (`5` trits/byte, `1.60 bits/w`, `19.88×` vs FP32) and Tryte-VM `Tryte6` (`6` trits/tryte, `[-364, +364]`), reproducing `tryte-vm-lean` Set `CR`'s 4-token Causal Transformer (`36` packed trytes, `1,008` switch-level MACs, `24/24` output coordinates, `23/24` `W_Q` antibody breaks) and Set `CM` MLP (`27/27`) bit-for-bit.

## Measured T-MAC SIMD Benchmarks
Measured in `--release` on a 12-core **Snapdragon X Elite (`aarch64-pc-windows-msvc`, ARM64 NEON `vqtbl1q_s8`, persistent 8-thread `TmacPool`)**:

| Layer Shape (BitNet-b1.58-2B-4T Scale) | FP32 (1T) | INT8 (1T) | T-MAC SIMD (1T) | T-MAC SIMD (8T) | Speedup vs INT8 / FP32 | Cosine Parity |
|---|---:|---:|---:|---:|---:|---:|
| `512 × 512` (`200` iters) | `43.50 ms` | `1.59 ms` | `0.71 ms` (`73.8 GMAC/s`) | **`0.70 ms`** (`74.6 GMAC/s`) | **`2.27×`** / `62.1×` | `0.99986` |
| `2560 × 2560` (`40` iters, Q/K/V/O) | `288.12 ms` | `9.87 ms` | **`2.83 ms`** (`92.7 GMAC/s`) | `2.96 ms` (`88.5 GMAC/s`) | **`3.49×`** / `101.8×` | `0.99986` |
| `6912 × 2560` (`20` iters, FFN gate/up) | `393.65 ms` | `13.22 ms` | `6.00 ms` (`58.9 GMAC/s`) | **`3.39 ms`** (**`104.4 GMAC/s`**) | **`3.90×`** / **`116.1×`** | `0.99985` |

## Quick Start
```bash
# Run all 14 unit, GGUF TQ1_0/TQ2_0, BPE, T-MAC SIMD, and Tryte-VM parity tests
cargo test

# Build optimized release binary
cargo build --release

# 1. Cross-verify bit-for-bit parity with tryte-vm-lean Set CR & Set CM
./target/release/bitnet-tryte verify-trytevm

# 2. Run T-MAC SIMD vs INT8 vs FP32 benchmark (including 2560x2560 & 6912x2560 LLM shapes)
./target/release/bitnet-tryte bench

# 3. Export, inspect, and execute a real TQ1_0 BitNet-b1.58 GGUF checkpoint
./target/release/bitnet-tryte gguf-export demo.gguf
./target/release/bitnet-tryte gguf-inspect demo.gguf
./target/release/bitnet-tryte run-gguf demo.gguf --prompt "Tryte BitNet 1.58" --steps 16

# 4. Run any real BitNet-b1.58 / Llama TQ1_0/TQ2_0/F16/Q8_0 GGUF file from disk
./target/release/bitnet-tryte run-gguf path/to/BitNet-b1.58-2B-4T-TQ1_0.gguf --prompt "Hello" --steps 32

# 5. Quantize & inspect standalone .tryt tensors (Byte5 1.60 bpw or Tryte6)
./target/release/bitnet-tryte quantize 256 256 weights.tryt --byte5
./target/release/bitnet-tryte inspect weights.tryt
```

## License
MIT — see [LICENSE](LICENSE).
