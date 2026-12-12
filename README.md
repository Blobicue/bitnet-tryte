# `bitnet-tryte`

[![Crates.io](https://img.shields.io/crates/v/bitnet-tryte.svg)](https://crates.io/crates/bitnet-tryte)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25087354.svg)](https://doi.org/10.5281/zenodo.25087354)
[![CI](https://github.com/Blobicue/bitnet-tryte/actions/workflows/ci.yml/badge.svg)](https://github.com/Blobicue/bitnet-tryte/actions/workflows/ci.yml)
[![Live Browser LLM Demo](https://img.shields.io/badge/Live%20Browser%20LLM-GitHub%20Pages-0ea5e9.svg)](https://blobicue.github.io/bitnet-tryte/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Dependencies: 0](https://img.shields.io/badge/crates.io%20deps-0-brightgreen.svg)](Cargo.toml)

A **zero-dependency pure-Rust** (`0` external crates!) 1.58-bit balanced-ternary (`{-1, 0, +1}`), **Sparse Mixture-of-Experts (`MoE`)**, & **105-Model HuggingFace GGUF Hub across 21+ AI Labs** (`I2_S`, `TQ1_0`, `TQ2_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `Q5_1`, `Q5_0`, `Q4_1`, `Q4_0`, `Q8_0`, `F16`, `BF16`, `F32`) supporting **BitNet-2B, TII Falcon3 1.58-Bit (1B–10B), SmolVLM Vision (256M/500M), Whisper-Tiny Voice STT, IBM Granite-MoE (`A400M`/`A800M`), AllenAI OLMo 2 & OLMoE, Alibaba Qwen3-30B-A3B & Qwen2.5/3, Mistral Mixtral-8x7B/Small-24B/Ministral/Nemo, HuggingFace SmolLM2/SmolLM3, LG EXAONE 3.5 & Deep, InternLM2.5, Google Gemma 2/3 & MedGemma, DeepSeek-R1/Coder, Microsoft Phi-3.5/4, NVIDIA Nemotron, Meta Llama-3.1/3.2/CodeLlama, Dolphin 3.0, Hermes-3, EuroLLM, Salamandra, Yi-1.5, & SOLAR** — with **Ed25519-Signed `X-Tchain-Receipt` OpenAI & Ollama APIs**, **Multi-Model `.tchain` Cartridges**, **Split-View PowerShell Control Center**, and **full-model browser WebGPU `Q4_32` + WASM `simd128`** engine!

> **Run 29/29 Verified Browser Models (up to 3.2B via Streaming WebGPU `Q4_32` + `Q8` KV 4K & Multi-Core `SharedArrayBuffer` WASM!) + Side-by-Side Model Arena + Live Webcam SigLIP Vision (`SmolVLM-256M/500M`) + Hands-Free Whisper Voice (`2.14× RT` WASM STT + TTS Loop), Sparse MoE (`IBM Granite-3.1-1B-A400M` at `36.3 tok/s`), PDF/Folder RAG & Trust-Anchored `.tchain` Mesh 100% locally in your browser (zero servers, zero install, zero crates):** [**`https://blobicue.github.io/bitnet-tryte/`**](https://blobicue.github.io/bitnet-tryte/)

<p align="center">
  <img src="docs/assets/studio-arena.png" alt="bitnet-tryte Live Browser Studio & Side-by-Side Model Arena" width="49%" />
  <img src="docs/assets/tchain-trust-anchor.png" alt="bitnet-tryte Trust-Anchored .tchain Provenance & COI/SAB Isolation" width="49%" />
</p>

## Highlights (`v0.26.0`)
- **Native Zero-Crate Vulkan SPIR-V 1.0 Sparse MoE GPU Inference (`src/vulkan.rs`)**:
  - Added 3 hand-emitted SPIR-V 1.0 Sparse MoE compute shaders (`emit_moe_router_topk_spirv` [64-thread Softmax + Top-`k` up to 256 experts], `emit_moe_act_mul_spirv` [weighted gated activation + padding-tail zeroing], and `emit_moe_matvec_spirv` [packed-VRAM cooperative `4×16` `OpDot` gate/up & top-`k` down-accum]) with contiguous 3-buffer expert packing (`96` VRAM allocations instead of `3,840`) — still **`0` external crates** and **`1 vkQueueSubmit/tok`**!
  - Verified live on **`Qualcomm(R) Adreno(TM) X1-85 GPU`**: synthetic parity **`0.999995` cosine (`MoE-Q8_32`) / `0.998703` (`MoE-Q4_32`)**, exact argmax parity, and real **IBM `Granite-3.1-1B-A400M`** (`24` layers, `40` experts, top-`8`, `990.8 MB` VRAM) decoding at **`76.10 tok/s`** and prefilling at **`100.3 tok/s`** natively on `--gpu`!
- **Multi-Node `.tchain` Mesh & Live Provenance Dashboard (`src/server.rs`, `src/chain_net.rs`, `src/web_ui.html`)**:
  - Any `bitnet-tryte serve --chain <file.tchain> --key <node.tkey> --peers <urls> --trusted-keys <pubkeys>` node is now a native `.tchain` P2P peer (`/chain/info|block|raw|peers`) exposing `GET /v1/mesh/status`, `POST /v1/mesh/sync` (enforcing publisher Ed25519 trust anchors BEFORE disk write and auto-loading synced `RagVault` blocks!), `GET /v1/chain/report` (standalone zero-CDN HTML audit report), and `POST /v1/vault/query`, surfaced in the upgraded embedded **⛓ Mesh & Vault Dashboard** at `http://127.0.0.1:8080/`.
- **1-Command Offline Verifiable Knowledge Vault App (`bitnet-tryte vault`, `src/main.rs`)**:
  - `bitnet-tryte vault <folder|file|vault.tchain> [--model ...] [--chain v.tchain] [--key node.tkey] [--trusted-keys ...] [--ask "..."] [--report audit.html] [--serve] [--gpu]` indexes local documents/code/PDFs into an Ed25519-signed `.tchain` Knowledge Vault, answers grounded questions with `[file:Lstart-Lend]` citations + signed receipts, emits standalone offline cryptographic HTML audit reports, or launches the interactive Vault & Mesh web workspace.
- **1-Click ⚡ 10-Second Browser Hardware Benchmark + Signed `.tchain` Receipt (`docs/index.html`, `src/wasm_api.rs`)**:
  - Benchmarks live browser WebGPU `4×16` `vec4` `Q4_32`/`Q8_32` (`2560×6912`), WASM `simd128` T-MAC TL1 (`1024×1024`), and RFC 8032 Ed25519 receipt signing (`wasm_sign_benchmark_tchain`) in `< 1 s`, copying a ready-to-paste Markdown card and exporting a verified `.tchain` hardware proof (`VALID (MERKLE + ED25519)`, `0` console errors in live Chromium!).

### Previous Highlights (`v0.25.0`)
- **`3.92×` Faster Vulkan GPU Decode · `5.27×` Faster Vulkan Prefill · `-41%` BitNet-2B VRAM (`src/vulkan.rs`, `src/tmac.rs`)**:
  - **Cooperative `4×16` Vectorized SPIR-V 1.0 Matvec + Native Lossless `I2_256` Ternary (`2.125 bpw`)**: Upgraded resident GPU matvec to `4 rows × 16 coalesced lanes` with `v4f32` `x` loads, `v4u32`/`v2u32` weight loads, hardware `OpBitFieldUExtract`/`OpBitFieldSExtract` + `OpDot`, hybrid zero-barrier wide LM-head (`rows >= 16384 && bpr <= 32`), and native 2-bit ternary `export_i2_256` (slashing `BitNet-b1.58-2B-4T` VRAM from **`1,740.2 → 1,027.0 MB`**, `-41.0%`!). `bitnet-tryte bench --gpu` jumped from `33.65 → 69.55 GMAC/s` (**`2.07×`** `Q4_32`, `43.5 GB/s`) and `19.59 → 53.78 GMAC/s` (**`2.75×`** `Q8_32`, `60.5 GB/s`) on `Qualcomm(R) Adreno(TM) X1-85 GPU`.
  - **64-Thread Workgroup-SRAM FlashAttention + Fused Residual-Add+RMSNorm + `B=4` Batched GEMM Prefill + `HOST_CACHED` Readback**: Replaced serial per-head attention with 64-lane Workgroup-SRAM FlashAttention, fused `x += proj * rs; xn = rmsnorm(x)` (~`60–64` fewer GPU pipeline barriers/token!), and added tail-inclusive `B=4` batched GEMM prefill inside a single `vkQueueSubmit`.
  - **Full-Model Adreno X1-85 GPU Speedups (`v0.24.0 → v0.25.0`, 48-tok greedy)**: **`SmolLM2-135M`** `30.93 → 140.49 t/s` decode (`4.54×`) / `52.0 → 348.7 t/s` prefill (`6.71×`); **`SmolVLM-256M`** `28.70 → 145.47 t/s` (`5.07×`) / `343.6 t/s` prefill; **`Gemma-3-270M`** `15.66 → 83.17 t/s` (`5.31×`) / `287.7 t/s` prefill; **`Qwen2.5-0.5B`** `25.74 → 76.86 t/s` (`2.99×`) / `184.8 t/s` prefill; **`Llama-3.2-1B`** `12.59 → 57.76 t/s` (`4.59×`) / `99.4 t/s` prefill; **`Gemma-3-1B Q2_K`** `48.35 t/s` / `103.6 t/s` prefill; **`Falcon3-1B-1.58bit`** `49.24 t/s` / `84.0 t/s` prefill; **`BitNet-2B` (2.4B)** `6.51 → 27.95 t/s` (`4.29×`) / `46.2 t/s` prefill (`4.24×`)!
- **`1.22×` CPU NEON Geomean (`2.24×` Sparse MoE · `1.34×` Gemma-3 · `1.29×` Llama-3.2 · `288 t/s` SmolLM2) (`src/tmac.rs`, `src/gguf_model.rs`)**:
  - **Heterogeneous `Q32LinearMulti` / `Q32LinearBatchedMulti` Fusion**: Fuses ANY mixed `Q4_K`/`Q6_K`/`Q2_K`/`Q8_0`/`Q5_0` QKV triple & Gate+Up pair into 1 `Q32InputVec` quantization and 1 `TmacPool` barrier (`smollm2-135m` up to `288.01 t/s`, `+33.8%`!).
  - **1-Barrier Parallel Sparse MoE (`TmacPool::parallel_for`)**: Dispatches all `top_k` active experts across cores simultaneously (`granite-3.1-1b-a400m` **`2.24×` decode / `2.93×` prefill** in clock-normalized A/B vs `v0.24.0`!).
  - **Selective 2-Row NEON `vdotq_s32` + `vpaddq_s32` (`Q4_K`, `Q6_K`, `Q2_K`, `Q8_0`, `Q8` `lm_head`) + Precomputed `q_sums_16` (`Q2_K`) + `O(V)` Repeat-Penalty Sampler**: Eliminates `99.99%` of inner-loop `recent_ids` scans (`16.7M → ~12` comparisons/token on 262k vocabs!) and cuts `Q2_K` dot-product ops in half across ARM64 NEON, x86 AVX2, and Browser WASM `simd128`!
- **`4×16` Cooperative `vec4` Browser WebGPU WGSL (`docs/webgpu_llm.js`, `docs/bitnet_tryte.wasm`)**:
  - Upgraded Browser `WGSL_MATVEC_Q4` & `WGSL_MATVEC_Q8` to `4 rows × 16 lanes` with `array<vec4<u32>>`/`array<vec4<f32>>` loads and 1 `workgroupBarrier()` (down from 6 barriers & 4× redundant scale reads). Verified live in Chromium (`0` console errors, `COI/SAB Isolated 12T`): **`SmolLM2-135M`** at **`59.1 tok/s`** (`+55.5%`!), **`Gemma-3-270M`** at **`39.4 tok/s`**!

### Previous Highlights (`v0.24.0`)
- **Full-Model Native Vulkan SPIR-V 1.0 GPU Inference (`--gpu` / `--gpu-q8` on `run`, `chat`, `serve`, `bench --model`) (`src/vulkan.rs`, `src/server.rs`, `src/main.rs`)**:
  - Extended our zero-crate pure-Rust SPIR-V 1.0 assembler (`0` external crates — no `ash`, `wgpu`, `shaderc`, or `glslc`!) with **7 full Transformer compute shaders** (`emit_rmsnorm_spirv`, `emit_vec_add_spirv`, `emit_rope_spirv` [NeoX + interleaved], `emit_kv_write_spirv`, Online-FlashAttention `emit_gqa_attn_spirv` [SWA + logit softcap], `emit_ffn_act_mul_spirv` [SiLU/ReLU²/GeGLU], and `emit_logit_post_spirv`) alongside `Q4_32`/`Q8_32` matvec + chunked LM-head (`<= 65,536` rows/buffer for 262k vocabs).
  - **`VulkanTransformer`** executes ALL layers + output norm + LM-head inside GPU memory with **1 single `vkQueueSubmit` per token** (with graceful CPU fallback for Sparse MoE or headless systems) and instant `O(1)` GPU prefix KV-cache reuse!
  - Verified live on **`Qualcomm(R) Adreno(TM) X1-85 GPU` (Vulkan 1.3.295)** across 4 distinct model architectures (all answering `"Paris"` cleanly!): **`SmolLM2-135M`** at **`37.01 tok/s`** (`64.3 tok/s` prefill, `170.5 MB` VRAM), **`Qwen2.5-0.5B`** (QKV biases + NeoX RoPE + 151k vocab) at **`25.21 tok/s`** (`343.4 MB` VRAM), **`Gemma-3-270M`** (QK-Norm + hybrid SWA + Post-Norms + GeGLU + 262k chunked vocab) at **`16.46 tok/s`** (`233.0 MB` VRAM), and **2.4B `BitNet-b1.58-2B-4T`** (`1,740.2 MB` VRAM, `9.9 tok/s` prefill)!
- **Zero-Crate Native Windows Push-to-Talk Microphone (`src/mic.rs`, `bitnet-tryte voice --mic --play`, `bitnet-tryte doctor`)**:
  - Directly binds Windows `winmm.dll` (`waveInGetNumDevs` / `waveInGetDevCapsA` / `waveInOpen` / `waveInStart` raw FFI — `0` external crates!) to capture `16 kHz` mono PCM16 WAV directly into `bitnet-tryte voice --mic --seconds 4.5 --play` (Speak -> Whisper STT -> LLM -> Formant TTS -> Speaker playback + optional Ed25519 `.tchain` receipt!) and reports detected microphones in `bitnet-tryte doctor`.
- **Offline Browser WASM Formant TTS Readout & `.wav` Download (`docs/index.html`, `src/wasm_api.rs`)**:
  - Wired `wasm_tts_synthesize` (`wasm_tts_wav_ptr` / `wasm_tts_wav_len`) directly into Browser Tab 1 assistant footers as **`🔊 WAV`** (speak aloud 100% offline even when browser `speechSynthesis` has 0 voices!) + **`⬇ .wav`** download + automatic fallback for the Hands-Free Voice Loop.
  - Verified live in Chromium (`0` console errors): `SmolLM2-135M` WebGPU (`61.2–90.6 tok/s`) + **`🔊 WAV`** synthesized **`404,144` bytes (`395 KB`, valid `RIFF/WAVE` PCM16 audio)** in **`36.4 ms` (`251×` realtime inside WASM!)**.
- **Unified Hardware Physics ↔ Software Runtime**: Cross-cited `bitnet-tryte v0.24.0` (`crates.io`, Zenodo DOI `10.5281/zenodo.25087354`, live Vulkan/WebGPU/SAB/T-MAC benchmarks) in Appendix B of the formally verified Tryte VM monograph (`2,348` Lean 4 theorems, `0 sorry`, `0` custom axioms).

### Previous Highlights (`v0.23.0`)
- **Native Zero-Crate Desktop Vulkan GPU Backend + Pure-Rust SPIR-V 1.0 Emitter (`src/vulkan.rs`, `bitnet-tryte bench --gpu`, `bitnet-tryte doctor`)**:
  - Dynamically loads `vulkan-1.dll` / `libvulkan.so.1` / `libvulkan.1.dylib` via raw OS FFI (**`0` external crates**, no `ash`, `wgpu`, `shaderc`, or `glslc`!) and assembles spec-valid SPIR-V 1.0 compute shaders directly in memory for resident `Q4_32` (`OpBitFieldUExtract`) and `Q8_32` (`OpBitFieldSExtract`) quantized matrix-vector multiply.
  - Verified live on **`Qualcomm(R) Adreno(TM) X1-85 GPU` (Vulkan 1.3.295)**: **`33.65 GMAC/s` (`0.526 ms`)** on `2560×6912` `Q4_32` and **`26.66 GMAC/s` (`0.246 ms`)** on `2560×2560` `Q4_32` with **`0.00e0` bit-exact error** vs CPU reference!
- **`3.59×` Faster Fused Multi-Core Browser WASM (`SharedArrayBuffer` + `Atomics`, `src/wasm_api.rs`, `docs/wasm_pool_worker.js`, `docs/multicore_wasm_llm.js`)**:
  - Added fused `wasm_shard_matvec_multi` (`Q+K+V` & `Gate+Up` sharing 1 `x` Q8 quantization and cutting `Atomics` barriers from `7 -> 4` per layer) plus 0%-CPU idle `Atomics.wait` with hot-path adaptive spin.
  - Verified live in Chromium (`COI/SAB Isolated`, `0` console errors): **`smollm2-135m`** jumped from `18.6 tok/s` (1T WASM) / `20.2 tok/s` (unfused v0.22) to **`66.7 tok/s` (`3.59×` speedup — matching Browser WebGPU purely on CPU WASM!)**, and **`qwen25-05b-q2k`** (`323 MB`) jumped from `20.3 -> 33.1 tok/s` (`1.63×` faster)!
- **100% OpenAI Multimodal API Complete: Zero-Crate Formant Speech Synthesizer (`src/tts.rs`) + `POST /v1/audio/speech` + `bitnet-tryte speak` & `voice` (`src/server.rs`, `src/main.rs`, `src/wasm_api.rs`)**:
  - Pure-Rust Klatt-style 3-formant cascade resonator + Rosenberg glottal pulse + fricative/plosive synthesizer (`22,050 Hz` PCM16 WAV, 6 OpenAI voices: `alloy`, `echo`, `fable`, `onyx`, `nova`, `shimmer`, number normalizer, English G2P lexicon + rules) at **`670.9×` realtime** (`3.07 s` speech in `4.6 ms`!).
  - **`POST /v1/audio/speech`**: returns `Content-Type: audio/wav` + `X-Bitnet-Tts-Voice`, `X-Bitnet-Tts-Duration-S`, and `X-Tchain-Audio-Sha256` (+ Ed25519 `.tchain` receipt when `--chain` is attached) — completing Chat + Vision + Embeddings + Whisper STT + TTS Speech in one `0`-crate binary!
  - **`bitnet-tryte voice <prompt.wav> --out reply.wav --chain voice.tchain`**: verified live end-to-end (`761 ms` Whisper STT -> `50.1 tok/s` LLM -> `11.9 ms` Formant TTS -> `VALID` `.tchain` receipt in `0.4 ms`), plus **`wasm_tts_synthesize`** inside `docs/bitnet_tryte.wasm` (`59/59` unit tests passing, `-D warnings`).

### Previous Highlights (`v0.22.0`)
- **`23.5×` Faster Multi-Session TTFT via LRU Prefix KV-Cache Pool (`src/gguf_model.rs`, `src/server.rs`, `src/main.rs`)**:
  - Added `PrefixKvPool` (4 LRU evaluated KV snapshots) to `bitnet-tryte serve` and persistent Q8 KV reuse across every step of `bitnet-tryte agent`, exposing OpenAI-standard `usage.prompt_tokens_details.cached_tokens` plus `X-Bitnet-Prefix-Cache-Hits` & `X-Bitnet-Prefill-Ms` headers!
  - Verified live on interleaved multi-session requests (`smollm2-135m`, `296` prompt tokens): cold `A1` took **`1,442.2 ms`**, interleaved `B1` used a different system prompt, and returning to `A2` restored **`288/296` (`97.3%`)** cached prefix tokens in **`61.4 ms`** — **`23.5×` faster TTFT** with bit-exact unit-tested logits (`prefix_kv_pool_multi_session_bit_exact`)!
- **True Multi-Core Browser WASM (`SharedArrayBuffer` + `Atomics` — `src/wasm_api.rs`, `docs/wasm_pool_worker.js`, `docs/multicore_wasm_llm.js`, `docs/coi-serviceworker.js`)**:
  - 100% stable Rust (`0` crates, no nightly `-Z build-std`!) row-sharded `Q8_32` WASM `simd128` (`i8x16` -> `i32x4_dot_i16x8`) parallel matvec engine distributing projections across `N` Web Workers (`1×` total weight RAM across all workers, sub-microsecond `Atomics.wait`/`Atomics.notify` sync).
  - `coi-serviceworker.js` auto-enables `COI/SAB Isolated (12T SAB ✓)` on GitHub Pages & localhost; verified live in Chromium (`0` console errors): **`20.2 tok/s`** (`SAB 4T Q8_32`, `"The capital of France is Paris."`, signed `✓Ed25519` receipt) vs `18.6 tok/s` single-thread WASM on `smollm2-135m`!
- **Enterprise / Government Provenance Suite: `--trusted-keys` Allowlists & Offline HTML Audit Reports (`src/chain.rs`, `src/server.rs`, `src/main.rs`, `docs/index.html`)**:
  - **`--trusted-keys <pubkeys.txt|hex,...>`** enforces RFC 8032 Ed25519 publisher key pinning across `chain verify`, `chain run`, `chain sync`, `serve --chain`, `rag --vault`, AND Browser Tab 4 (`Pin Current Signer` / `Verify Allowlist`), rejecting unsigned or rogue-signed weights before inference (`17.2 ms` pass / `16.8 ms` rogue reject, verified live in CLI & Chromium!).
  - **`bitnet-tryte chain report <ledger.tchain> --out audit.html [--trusted-keys ...]`** (and Browser Tab 4 **`📄 Audit Report (HTML)`**): emits a `100%` offline, zero-CDN standalone HTML/Print-to-PDF cryptographic audit report with embedded WebCrypto SHA-256 verification.
- **Zero-Crate Repo Coding Assistant + MCP Client Mode + Live Webcam VLM Narration (`src/rag.rs`, `src/mcp.rs`, `src/vision.rs`, `docs/index.html`)**:
  - Upgraded **`bitnet-tryte agent`** with sandboxed **`edit_file`** (unified diff preview + interactive confirmation or `--auto-approve`), allowlisted **`run_cmd`**, persistent JSON **`--session <file.json>`**, Prefix KV-Cache reuse, AND **Zero-Crate Stdio MCP Client Mode (`--mcp-server "<cmd>"`)** — verified live connecting to `bitnet-tryte mcp` over JSON-RPC 2.0 NDJSON (discovering all `6` tools and fixing multi-line `tools/list` NDJSON framing!).
  - Added **`🔴 Live Narrate`** continuous webcam frame narration toggle in Browser Tab 1 + synthetic Gemma-3 `mmproj` GGUF multi-image E2E test (`56/56` unit tests passing, `-D warnings`).
- **Auto-Publishing OIDC Trusted Publishing (`publish.yml`)**: Pushing any `v*` tag now automatically ships **GitHub Release + 5-platform binaries + GitHub Pages + crates.io (`cargo install bitnet-tryte`)** with zero stored secrets!

### Previous Highlights (`v0.21.0`)
- **Streaming Layer-by-Layer WebGPU 3B Loader + `Q8` GPU KV Cache (`4,096` ctx) + Tiled Prefill (`B <= 8`) (`src/gguf.rs`, `src/tmac.rs`, `src/wasm_api.rs`, `docs/webgpu_llm.js`, `docs/worker.js`, `docs/coi-serviceworker.js`)**:
  - Eliminated the `~2.2 GiB` non-streaming WASM heap wall by parsing only the GGUF header and streaming each tensor slice through WASM straight into WebGPU `Q4_32`/`Q8_32` VRAM (`wasm_stream_open_header`, `wasm_stream_stage_matrix_raw`): verified across all 28 layers (`197` matrices) of **`qwen3-17b` (`1.22 GB`)** at **`122.6 MB` peak WASM heap** (`10×` smaller than file size!) and **`llama-32-3b-q2k` (`1.30 GB`)** at **`216.0 MB` peak WASM heap** (`6×` smaller than file size!).
  - Added quantized **`Q8` GPU KV-Cache (`WGSL_ROPE_KV_Q8`, `WGSL_GQA_ATTN_Q8`)** (`~3.8×` smaller KV VRAM, unlocking **`4,096`-token context** in the browser!), tiled multi-token WGSL prefill (`WGSL_GEMM_Q4_BATCH`, `WGSL_GEMM_Q8_BATCH`, `WGSL_RMSNORM_BATCH`), and `docs/coi-serviceworker.js` (`COOP/COEP credentialless` for `SharedArrayBuffer`).
  - Verified live in Chromium WebGPU (`gemma-3-1b-q2k`, `0` console/WGSL errors): **`26.9 tok/s`** decode (up from `21.8 tok/s` in v0.20.0!), **`652.3 MB`** VRAM, **`435.7 KB`** `Q8` KV (`4,096 ctx`), `Streamed`, exact `"Paris"`, signed `✓Ed25519` receipt!
  - Expanded the verified browser dropdown from **`24 → 29` models (`29/29 PASS`)**, adding **`smolvlm-500m`** (`417 MiB` + `mmproj`), **`exaone-24b-q2k`** (`1,046 MiB`), **`smollm3-3b-q2k`** (`1,195 MiB`), **`qwen3-17b`** (`1,223 MiB`), and **`llama-32-3b-q2k`** (`1,301 MiB`).
- **Browser Studio Polish — Side-by-Side Model Arena (Tab 5), Persistent Chats, Personas & Zero-Toolchain Installers (`docs/index.html`, `src/main.rs`, `install.ps1`, `install.sh`)**:
  - **Tab 5 Side-by-Side Model Arena**: compare any two browser models head-to-head on the same prompt with live decode tok/s winner and dual Ed25519 `.tchain` receipts — verified live in Chromium (`smollm2-135m` **`64.4 tok/s`** vs `gemma-3-270m` **`39.8 tok/s`**, both exact `"The capital of France is Paris."`, `✓Ed25519`, `0` console errors!).
  - **Persistent `localStorage` Chat History + System Prompt Persona Presets + Export Markdown / JSON** directly in Tab 1.
  - **1-Line Zero-Toolchain Installers (`install.ps1` + `install.sh`)** + built-in **`bitnet-tryte doctor [--json]`** (verifies Tryte-VM `27/27`, `.tchain` Ed25519+SHA-256+Merkle, CPU SIMD, cache & 105 presets) and **`bitnet-tryte bench --model <spec>`**.
- **Gemma-3 Vision (`mmproj`) + SmolVLM-500M + Multi-Image Vision (`src/vision.rs`, `src/hub.rs`, `src/server.rs`, `docs/index.html`)**:
  - Added `VisionProjector::Gemma3` (`mm.soft_emb_norm` + `4×4` spatial average pooling + `mm.input_projection.weight`), `default_mmproj_for_preset("gemma-3-4b")`, and **multi-image vision** across CLI (`encode_images`), OpenAI `POST /v1/chat/completions` (`image_url` array), and Browser Tab 1 (up to 4 attached images per turn!).
- **Decentralized `.tchain` P2P Node Mesh Gossip & Delta Explorer (`src/chain_net.rs`, `src/main.rs`, `docs/index.html`)**:
  - Added `GET /chain/peers`, `POST /chain/peers/announce`, `GET /chain/delta/<height>`, and `bitnet-tryte chain serve <chain> --peers <url1,url2>` gossip discovery (`52/52` unit tests, `-D warnings`).
  - Added **Tab 4 Live P2P Mesh & Ledger Explorer (`Inspect Mesh & Peers`)** — verified live in Chromium querying a running `bitnet-tryte chain serve` node over CORS (`Mesh Node Online`, `bitnet-demo-tq1`, `Ed25519=true`, `Delta 0→2`, `0` errors!).

### Previous Highlights (`v0.20.0`)
- **Exhaustive WASM Runtime Stress Test — `24/24` Browser Models, `17/17` GGUF Dtypes, `12/12` Architectures, & `105/105` HuggingFace Hub Presets Verified (`docs/verified_benchmarks.json`, `tests/wasm_stress_fixtures.rs`)**:
  - **All 17 GGUF Quantization Formats (`17/17 PASS`)**: `F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `TQ1_0`, `TQ2_0`, and `I2_S` verified end-to-end inside `docs/bitnet_tryte.wasm` (header inspect, load, chat generation, L2-unit dense embedding, and `Q4_32`/`Q8_32` WebGPU staging).
  - **All 12 Transformer Architectures + Vision + Voice (`15/15 PASS`, `32/32` total WASM fixtures)**: `bitnet`, `llama`, `qwen2`, `qwen3`, `gemma2`, `gemma3`, `phi3`, `granite` (Sparse MoE), `olmo2`, `smollm3`, `exaone`, `internlm2`, plus built-in `demo-tq1` (`1,008` ops, `27/27` Tryte-VM parity), `SmolVLM-256M` SigLIP `mmproj` (`12L`, `512×512`, `gpu_patch_conv=true`), and `Whisper-Tiny.en` WASM STT (`2.14× RT` -> `"The capital of France is Paris."`).
  - **All 105 CLI HuggingFace Presets (`105/105 PASS`)**: Every preset URL audited live via HTTP Range + `wasm_inspect_gguf_header` inside `docs/bitnet_tryte.wasm` (`0` unsupported dtypes, `0` unsupported archs, `0` broken links).
  - **All 24 Displayed Browser Models (`24/24 PASS`)**: Every model in the browser dropdown stress-tested end-to-end with real weights in BOTH `docs/bitnet_tryte.wasm` (`simd128` + WebGPU `Q4_32` staging) and native ARM64 NEON CLI, published live in `docs/verified_benchmarks.json` and surfaced as live verified badges & a 24-row benchmark ledger in `docs/index.html`!
- **4 Real Runtime Bugs Caught & Fixed by the Stress Test (`50/50` unit tests, `-D warnings`)**:
  - **Unsigned 32-Bit WASM Pointer Overflow (`>>> 0`, `docs/worker.js`, `docs/webgpu_llm.js`, `docs/index.html`)**: JS `WebAssembly` exports return signed `i32`, which turned negative once WASM linear memory crossed `2 GiB` (`0x80000000`), crashing 1B–2.4B models (`gemma-3-1b-q2k`, `gemma-3-1b`, `deepseek-r1-15b`, `bitnet-2b`). Coercing every pointer export with `>>> 0` unlocked all 1B–2.4B models in both WASM (`bitnet-2b`: **`15.91 tok/s`** single-thread WASM!) and live Chromium WebGPU `Q4_32` (**`gemma-3-1b-q2k`**: `650.6 MB` VRAM, **`21.8 tok/s`**, `0` console errors, signed `✓Ed25519` receipt!).
  - **`1bitLLM/bitnet_b1_58-large` Per-Matrix `.scale` Tensors + `SiLU` + Standard RoPE (`src/tmac.rs`, `src/gguf_model.rs`)**: Added lossless `f32` `LinearLayer::Scaled` wrapper (CPU, batched GEMM, and WebGPU `Q4_32`/`Q8_32` export) and distinguished `1bitLLM` `bitnet` checkpoints (`SiLU` + interleaved RoPE + `.scale`) from Microsoft `bitnet-b1.58` (`ReLU²` + NeoX RoPE), turning `bitnet-large-07b` from gibberish into exact `"Paris. It is the capital of France..."` at **`80.63 tok/s`** native / **`10.05 tok/s`** WASM!
  - **`tokenizer.chat_template` ChatML Precedence (`src/tokenizer.rs`)**: Honored `tokenizer.chat_template` when it selects `<|im_start|>`/`<|im_end|>` on Llama-3-derived fine-tunes (`Dolphin-3.0-1B`, `Hermes-3`), fixing `dolphin-30-1b-q2k` to emit exact `"The capital of France is Paris."` (`44.02 tok/s` native / `4.41 tok/s` WASM).
  - **Linear RoPE Scaling (`rope.scale_linear` / `rope.scaling.type = "linear"`, `src/gguf_model.rs`)**: Applied linear frequency scaling in `RopeCache::new` (propagating automatically to WebGPU `inv_freqs`), fixing `deepseek-coder-13b` (`scale_linear = 4`) to emit exact `def add(a,b): return a+b` (`44.92 tok/s` native / `4.85 tok/s` WASM)!

### Previous Highlights (`v0.19.0`)
- **Full WebGPU WGSL SigLIP Vision Encoder + NEON Batched Patch Conv (`docs/webgpu_llm.js`, `src/vision.rs`, `src/wasm_api.rs`)**:
  - Added 3 dedicated vision compute shaders (`WGSL_VIS_LN`, `WGSL_VIS_GEMM_Q8`, and FlashAttention-style online-softmax `WGSL_VIS_BI_ATTN`) running **patch convolution + `pos_emb` + all 12 SigLIP ViT layers** in a single GPU submission (`95.2 MB` VRAM) — verified live in Chromium on Adreno-7xx (`0` console errors): **`3,020 ms`** full `512×512` SigLIP GPU encode (down from `4,301 ms` before GPU patch-conv and ~8–10× faster than single-threaded WASM!) + **`63.6–72.8 tok/s`** SmolVLM decode (`"House with red wall and brown roof. Sun in the upper left corner."`, signed `✓Ed25519`).
  - Native CLI `bitnet-tryte vision` also uses 8-core NEON batched `Q8` patch convolution: SigLIP encode dropped from **`4,411 ms → 2,627 ms` (`1.68×` faster)** with **`604 tok/s`** prefill and **`223.9 tok/s`** decode!
- **OpenAI `POST /v1/audio/transcriptions` + Hands-Free Voice Loop (`src/server.rs`, `src/web_ui.html`, `docs/index.html`)**:
  - Added zero-crate **`POST /v1/audio/transcriptions`** (`multipart/form-data` & raw `audio/wav`) to `bitnet-tryte serve` — completing the full OpenAI multimodal suite (**Chat + Vision `image_url` + Audio Whisper + Embeddings + Tools**) in one `0`-crate binary! Verified live via `curl -F file=@speech.wav -F model=whisper-1` returning exact `"The capital of France is Paris."` (`7.5× RT`) + **`X-Tchain-Ed25519-Signature`** headers!
  - Added **Hands-Free Voice Loop (`🔄 Loop` / `🎤 Mic`)** to both the embedded local Web UI (`http://127.0.0.1:8080/`) and Browser Tab 1 (`Speak → Whisper STT → LLM/VLM/RAG → TTS readout → auto-listen`).
- **Tamper-Evident Multimodal `.tchain` Provenance + `bitnet-tryte mcp config` (`src/main.rs`, `src/mcp.rs`)**:
  - Added `--chain <ledger.tchain> [--key node.tkey]` to **`bitnet-tryte vision`**, **`bitnet-tryte transcribe`**, and **`bitnet-tryte mcp`** — cryptographically hashing raw input images (`image_sha256`) and audio (`audio_sha256`) alongside outputs into RFC 8032 Ed25519-signed `.tchain` blocks (`chain verify`: 3/3 multimodal receipts `VALID` in `0.8 ms`!).
  - Added **`bitnet-tryte mcp config [--dir .] [--vault ...] [--chain ...]`** printing ready-to-paste `mcpServers` JSON for Antigravity, Claude Desktop, Cursor, and VS Code.
- **Batched `Q4_0`/`Q5_K`/`Q8Emb` + Fused `Q4_K`/`Q5_0` Multi-Matrix + L1-Tiled `I2_S` GEMM (`src/tmac.rs`, `src/gguf_model.rs`)**:
  - Added NEON `vdotq_s32` batched GEMM for `Q4_0`, `Q5_K`, and `Q8EmbeddingTable` (`lm_head` read once per speculative verification round!), fused `Q4K`/`Q5` batched pair/triple barriers, and 64-quad L1-tiled `I2_S` batched GEMM — verified **`100% BIT-EXACT (48/48)`** across both `gemma-3-1b` (`+24%` faster vs v0.18.0) and `qwen3-0.6b` (`48/48` unit tests passing, `-D warnings`).
- **Zero-Crate Voice Mode (`Whisper-Tiny` STT in CLI & Browser WASM + TTS — `v0.18.0`, `src/whisper.rs`, `src/wasm_api.rs`, `docs/index.html`)**:
  - Complete pure-Rust **WAV decoder** (8/16-bit PCM + 32-bit float, stereo→mono, linear resample to `16 kHz`), exact **400-point Hann-windowed STFT log-mel spectrogram** (`80×201` embedded filterbank), **`whisper.cpp` GGML loader** (`ggml-tiny.en-q8_0.bin`, `43.55 MB`, auto-fetched & cached), 4-layer bidirectional audio encoder on NEON batched `Q8_0` GEMM, and cached cross-attention autoregressive decoder with **`0` external crates**!
  - **Native CLI (`bitnet-tryte transcribe speech.wav`)**: verified live on real spoken English (`2.60 s` audio) -> **`"The capital of France is Paris."`** in **`327 ms`** (`mel=22 ms`, `enc=277 ms`, `dec=28 ms` = **`7.97× realtime`**)!
  - **Live Browser Tab 1 (`🎤 Voice` mic recorder, `🎵 WAV` uploader, `🔊 TTS` speech readout)**: verified live in Chromium WASM `simd128` (`ggml-tiny.en-q8_0.bin` cached in IndexedDB, `0` console errors) -> **`"The capital of France is Paris."`** in **`1.49 s` (`1.75× realtime`)**!
- **Full Multimodal Vision Polish: Pure-Rust Baseline JPEG Decoder + OpenAI `image_url` Server + Live Webcam (`src/vision.rs`, `src/server.rs`, `docs/index.html`)**:
  - Added a complete **pure-Rust Baseline JPEG (`SOF0`) decoder** (`DQT`, `DHT` DC/AC Huffman, `DRI`, byte-stuffing, exact 8×8 separable IDCT, YCbCr `4:4:4`/`4:2:2`/`4:2:0` + grayscale -> RGB) with `0` crates — verified live on real `512×512` `house_scene.jpg` (`bitnet-tryte vision house_scene.jpg`)!
  - Added **OpenAI `image_url`** (`data:image/...;base64,...` and local file paths) + Ollama `images` support to **`bitnet-tryte serve smolvlm-256m [--mmproj ...]`** — verified live via `POST /v1/chat/completions` with a base64 JPEG at **`175.38 tok/s`** decode!
  - Added a **Live Webcam (`🎥 Cam`)** local snapshot bar (`getUserMedia` -> `512×512` canvas -> SigLIP + SmolVLM) directly in Browser Tab 1.
- **Exact Greedy Speculative Decoding + Zero-Dep Model Context Protocol (`MCP`) Stdio Server (`src/gguf_model.rs`, `src/mcp.rs`, `src/main.rs`)**:
  - **`bitnet-tryte spec <target> --draft <draft> --prompt "..." [--lookahead 4] [--verify-exact]`**: drafts `K` tokens on a fast draft model, verifies all `K + 1` positions in one batched target forward pass with **lazy early-exit LM-head projection** and exact KV rollback — verified live on `gemma-3-1b` + `gemma-3-270m` with **`100% BIT-EXACT (48/48)`** greedy parity!
  - **`bitnet-tryte mcp [--dir .] [--vault knowledge.tchain]`**: pure-Rust **JSON-RPC 2.0 stdio MCP server** (supporting both NDJSON and `Content-Length` framing) exposing 6 native tools (**`rag_search`**, **`verify_tchain`**, **`vision_describe`**, **`transcribe_wav`**, **`search_workspace`**, **`calc`**) for Antigravity, Claude Code, Cursor, and VS Code (`47/47` unit tests passing, `-D warnings`).
- **Zero-Crate Multimodal Vision (`VLM` / `mmproj` Image Chat in Browser & CLI — `v0.17.0`, `src/vision.rs`, `docs/webgpu_llm.js`)**:
  - Pure-Rust **RFC 1950/1951 Zlib + DEFLATE inflator**, **PNG/BMP/PPM image decoder**, bilinear resizer, and **SigLIP / CLIP `mmproj` Vision Transformer** (`12` layers, bidirectional multi-head attention, Idefics3 `4×4` pixel shuffle + linear/MLP projector) with **`0` external crates**.
  - Added **`smolvlm-256m`** (`167 MB` + `99 MB` `mmproj`) & **`smolvlm-500m`** (**`105` verified HuggingFace presets** total!):
    - **Native CLI (`bitnet-tryte vision house_scene.png`)**: encodes `512×512` → `64` visual tokens in `3.13 s`, prefills at **`652 tok/s`**, decodes at **`220.8 tok/s`** (`"In this image there is a house, sun and grass."`).
    - **Live Browser Tab 1 (`WebGPU Q4_32 + SigLIP Vision`, `169.8 MB` VRAM)**: drop any PNG/JPEG/WebP or click **Sample Img** — verified live at **`53.9 tok/s`** (`"House with red paint and brown roof. Sun in blue sky behind it."`, signed with inline `✓Ed25519` receipt)!
- **`4.76×` Faster Batched-GEMM Prefill & Single-Submit WebGPU Embeddings (`src/tmac.rs`, `src/gguf_model.rs`, `docs/webgpu_llm.js`)**:
  - Added ARM64 NEON `vdotq_s32` batched GEMM (`B <= 16`) for `Q8_0`, `Q2_K`, and `Q3_K` + switched `embed_text()` to batched GEMM prefill: CLI `bitnet-tryte rag README.md` dense rerank dropped from **`41.42 s → 8.70 s` (`4.76×` faster)**!
  - Upgraded `WebGpuLlmEngine` with GPU-side `embAccBuf` accumulation + single-encoder batched `prefillIncremental` & `embedTokens` (1 `queue.submit`, 1 `mapAsync` readback), cutting Browser Tab 1 RAG embedding from **`4,674 ms → 1,237 ms` (`3.78×` faster)**!
- **In-Browser Autonomous Agent + PDF/Folder RAG + Ed25519 `.tchain` Knowledge Vaults (`src/chain.rs`, `src/rag.rs`, `docs/index.html`)**:
  - **Pure-Rust PDF Text Extractor** (uncompressed & `/FlateDecode` `BT..ET` `Tj`/`TJ`, `0` crates!) running identically in CLI (`bitnet-tryte rag doc.pdf`) and Browser WASM (`+ Files/PDF` + `+ Folder` directory picker).
  - **`.tchain` Knowledge Vaults (`BlockKind::RagVault = 5`)**: pack & Ed25519-sign your entire embedded RAG index (`bitnet-tryte rag <dir|pdf> --save-vault knowledge.tchain --key node.tkey` or Browser **`⛓ Save Vault`**), verify cryptographically (`0.3 ms`), and reload with **`0` re-indexing (`0.4 ms`)** via `bitnet-tryte rag --vault knowledge.tchain "<question>"` or Browser **Load Vault**!
  - **In-Browser Autonomous Agent (`🤖 Agent`)**: runs multi-step local tool loops (`calc`, `list_files`, `read_file`, `search_text`, `verify_tchain`) directly in Browser Tab 1 with inline tool-step cards and `✓Ed25519` receipt badges (`44/44` unit tests passing, `-D warnings`).
- **Native WebGPU WGSL Sparse MoE Engine (`docs/webgpu_llm.js`, `src/wasm_api.rs`)**:
  - Added 5 dedicated WGSL compute shaders (`WGSL_MOE_ROUTER`, `WGSL_MOE_EXP_MATVEC_Q4`/`Q8`, `WGSL_MOE_DOWN_ACCUM_Q4`/`Q8`) executing Top-$k$ Softmax routing, parallel multi-expert FFN projections, optional shared experts, and fused weighted reduction **100% on the browser GPU with zero CPU readback**!
  - Verified live in Chromium on Qualcomm Adreno-7xx running **IBM `Granite-3.1-1B-A400M` (`32` experts, Top-8 active, `Q2_K`)** natively on **`WebGPU Q4_32`** (`918.7 MB` VRAM, `0` console errors, no WASM fallback) at **`36.3 tok/s`**!
- **100% Local In-Browser Document RAG ("Chat With Your Files") + Markdown Code Copy + Inline Ed25519 `.tchain` Badges (`docs/index.html`, `docs/worker.js`)**:
  - Drop or pick any `.txt`, `.md`, `.rs`, `.py`, `.js`, `.ts`, `.json`, or `.csv` file(s) right in Browser Tab 1 (or click **Load Sample Doc**) — chunks and computes real L2-normalized **WebGPU GPU / WASM dense embeddings** (`1024-dim` on Granite-MoE GPU!) locally, retrieves Top-3 passages by hybrid cosine + lexical overlap, and displays interactive citation pills (`📄 source#chunk`).
  - Upgraded Tab 1 chat to full **Markdown + fenced code blocks with 1-click Copy** plus automatic inline **RFC 8032 Ed25519 `.tchain` receipt badges** (`⛓ #height · out=xxxx.. ✓Ed25519`) synced directly to Tab 4 Explorer!
- **Zero-Dependency Local RAG & Coding Agent CLI (`src/rag.rs`, `src/main.rs`)**:
  - **`bitnet-tryte rag <folder|file> "<question>" [--model <alias>] [--top-k 4] [--chain out.tchain --key node.tkey]`**: 2-stage instant IDF pre-filter + full dense neural `embed_text()` reranking (`0` crates!), printing ranked `[file:Lstart-Lend]` citations, streaming a grounded answer, and optionally appending a verifiable Ed25519 `.tchain` receipt (`chain verify`: `VALID`, `0.4 ms`).
  - **`bitnet-tryte agent "<task>" [--model <alias>] [--dir .] [--max-steps 5]`**: Self-contained zero-crate local coding & audit agent executing **`list_files`**, **`read_file`**, **`search_text`**, **`calc`**, and **`verify_tchain`** via constrained RFC-8259 JSON tool calling (`40/40` unit tests passing with `-D warnings`).
- **Sparse Mixture-of-Experts (`MoE`) Engine + `103` Verified Live Models (`src/gguf_model.rs`, `src/tmac.rs`, `src/hub.rs`)**:
  - Native zero-copy 3D GGUF expert slicing (`ffn_gate_exps`/`ffn_up_exps`/`ffn_down_exps` + Mixtral 2D fallback), Top-$k$ Softmax routing (with architecture-exact normalization & optional shared experts) unlocking **9 Sparse MoE presets**: **IBM `granite-3.1-1b-a400m` (`400M` active, verified live at `126.6 tok/s` prefill / `91.17 tok/s` decode!)**, `granite-3.1-3b-a800m`, **AllenAI `olmoe-1b-7b`**, **Alibaba `qwen3-30b-a3b`** (`3.3B` active), and **`mixtral-8x7b`** — pushing the verified HTTP-200 catalog to **`103` models** (also adding `qwen3-32b`, `gemma-3-27b`, `mistral-small-24b`, `deepseek-r1-32b`, `qwen2.5-coder-14b/32b`, `solar-10.7b`).
- **`5.5×–7.7×` Faster `Q2_K` & `Q3_K` SIMD Kernels (`ARM64 NEON vdotq_s32` + `x86_64 AVX2` + `WASM simd128` — `src/tmac.rs`)**:
  - Vectorized `Q2_K` and `Q3_K` superblock inner loops cut latency dramatically across every compact edge checkpoint: **`qwen3-0.6b-q2k`** jumped from `15.2 → 83.05 tok/s` decode (`21.3 → 136.5 tok/s` prefill, **`6.4×` faster**), and **AllenAI `olmo-2-1b-q2k`** jumped from `7.0 → 46.54 tok/s` decode (`10.0 → 77.0 tok/s` prefill, **`7.7×` faster**)!
- **Cryptographically Signed OpenAI API (`X-Tchain-Receipt`) + Multi-Model `.tchain` Cartridges (`src/server.rs`, `src/main.rs`, `src/web_ui.html`)**:
  - **`bitnet-tryte chain pack vault.tchain m1,m2,... --key node.tkey`**: packs multiple quantized models into one portable Ed25519-signed `.tchain` cartridge (`chain sync ... --peers p1,p2` for multi-peer sync).
  - **`bitnet-tryte serve --chain vault.tchain --key node.tkey`**: automatically appends an RFC 8032 Ed25519-signed `INFER_RECEIPT` block on every inference request, returns **`X-Tchain-Receipt-Hash`**, **`X-Tchain-Block-Height`**, **`X-Tchain-Output-Sha256`**, **`X-Tchain-Ed25519-Pubkey`**, and **`X-Tchain-Ed25519-Signature`** headers + `GET /v1/chain/status` & `GET /v1/chain/verify`, plus a live **⛓ Ledger** viewer right in `http://127.0.0.1:8080/`!
- **Drop-In OpenAI Tool Calling + `/v1/embeddings` + Ollama Compatibility (`src/server.rs`)**:
  - **`POST /v1/embeddings`**: L2-normalized mean-pooled dense text embeddings (verified live: `cos("Paris is the capital of France.", "France is a country in Europe.") = 0.8831` vs `"Bananas..." = 0.6892`).
  - **OpenAI `tools` / `tool_calls`** (including constrained RFC-8259 JSON grammar decoding on `tool_choice: "required"`, verified live emitting exact `finish_reason: "tool_calls"` on Sparse MoE!).
  - **Ollama Drop-In Routes**: `GET /api/version`, `GET /api/tags`, `POST /api/chat` (NDJSON streaming + hot-swap), `POST /api/generate`, `POST /api/embeddings` / `/api/embed` — plugs straight into Open WebUI, Cline, Continue.dev, and Aider!
- **87 → 103 Verified Live HuggingFace Models Across 21+ AI Labs (`src/hub.rs`, `docs/index.html`)**:
  - **5 Native 1.58-Bit Ternary Models (`I2_S` / T-MAC)**: `bitnet-2b` plus the full **TII Falcon3 1.58-bit family** (`falcon3-1b-1.58bit` verified live at **`60.92 tok/s`** decode / `143.7 tok/s` prefill!, `falcon3-3b-1.58bit`, `falcon3-7b-1.58bit`, `falcon3-10b-1.58bit`).
  - **7 Curated Categories (`bitnet-tryte models [ternary|browser|chat|reasoning|coding|domain|pro]`)**: **15 Browser & Edge (< 660 MB)**, **14 Compact Chat (0.7B–3B)**, **13 Reasoning & Math** (`DeepSeek-R1-0528-Qwen3-8B`, `DeepScaleR-1.5B`, `EXAONE-Deep-2.4B`, `Phi-4-Mini-Reasoning`, `OpenThinker-7B`, `Qwen3-4B/8B/14B`), **7 Coding** (`DeepSeek-Coder`, `DeepCoder-1.5B`, `CodeLlama-7B`, `Qwen2.5-Coder`), **2 Medical/Domain** (`MedGemma-4B`, `BioMistral-7B`), and **31 Mid/Pro & Flagship (2B–14B)** (`Nemotron-Nano-8B`, `Ministral-8B`, `Mistral-Nemo-12B`, `Dolphin 3.0`, `Hermes-3`, `EuroLLM-1.7B`, `Salamandra-2B`, `Yi-1.5`, `Phi-4 14B`, `Gemma-3-12B`).
  - **22 Instant Presets in Browser Tab 1** (up from 13) plus live **HuggingFace Hub Search** (`bitnet-tryte search <query>` & Browser Tab 1 search bar) and **Browser Tab 4 `.tchain` Model Embedding**.
- **4 New Transformer Architectures + 3 New GGML Quant Formats (CPU + WebGPU Parity)**:
  - **AllenAI OLMo 2 (`olmo2`)**: optional pre-norm + post-norm (`post_attention_norm`/`post_ffw_norm`) + full-vector `[q_dim]`/`[kv_dim]` QK-Norm + NeoX RoPE (verified live on `olmo-2-1b-q2k`: exact `"The capital of France is Paris."`!).
  - **HuggingFace SmolLM3 (`smollm3`)**: native NoPE (No Positional Embedding) every-4th-layer RoPE skipping (`skip_rope`) on both CPU and WebGPU WGSL.
  - **LG AI Research EXAONE (`exaone`)** (`[|user|]`/`[|assistant|]`/`[|endofturn|]` chat template + NeoX RoPE) and **Shanghai AI Lab InternLM2.5 (`internlm2`)**.
  - **New GGML Quants**: `Q4_1` (type 3), `Q5_1` (type 7), and `IQ4_NL` (type 20 non-linear 16-entry LUT) — **17 supported GGUF dtypes** total!
- **Live HuggingFace Hub Search + Browser Tab 4 `.tchain` Embed Studio (`src/hub.rs`, `docs/index.html`)**:
  - **`bitnet-tryte search <query>`** (and a live **Search HF** bar right inside Browser Tab 1!) queries HuggingFace Hub directly (`0` crates, `0` proxy servers) to browse public GGUF repos, inspect exact `.gguf` quant sizes, and run or embed any model with one click.
  - **Browser Tab 4 "Embed Loaded Model → `.tchain`"**: take ANY HuggingFace model loaded in Tab 1 (verified live on real `105 MB` `SmolLM2-135M` -> `29` Merkle blocks + Ed25519 signature + live signed Inference Receipt in `5.56 s`!), tamper-test it, download the `.tchain`, or reload it straight into WebGPU chat!
- **WebGPU `Q4_32` Packed 4-Bit GPU Shaders (`0.625 B/weight`, `1.80×` Smaller Layer VRAM — `docs/webgpu_llm.js`)**:
  - New `WGSL_MATVEC_Q4` + `WGSL_EMBED_Q4` (exact `Q4_0`-style signed `[-8, +7]` with full 32-bit `f32` scales — zero `f16` subnormal FTZ!) cut Transformer layer VRAM by **`1.80×`** (`SmolLM2-135M`: `189.9 -> 139.2 MB` VRAM at **`57.2–66.0 tok/s`**; `Google Gemma-3-270M-IT`: `361.9 -> 314.1 MB` VRAM at **`40.7 tok/s`** with exact greedy parity!) and unlock 1B–2B models (`Gemma-3-1B`, `Llama-3.2-1B`, `DeepSeek-R1-1.5B`, `BitNet-2B`) on Browser WebGPU!
- **Multi-Model OpenAI HTTP/SSE Hot-Swap Router (`bitnet-tryte serve`) + Split-View PowerShell Control Center (`bitnet-tryte ui`)**:
  - `bitnet-tryte serve [model] [--chain models.tchain]` dynamically hot-swaps across all **34 HuggingFace presets**, local `.gguf` files, `hf:...` URLs, and on-chain `chain:<id>` models via OpenAI `"model": "..."` or `POST /v1/models/switch` + a live Model Switcher dropdown in the embedded offline Web UI (`http://127.0.0.1:8080/`)!
  - Side-by-side **Split-View PowerShell Control Center** (`src/term.rs` `print_split_cards`) displaying Featured Models + Live HF Hub Search on the left and Local Disk Cache + `.tchain` Node & Router Controls on the right.
- **34-Model Verified HuggingFace GGUF Hub + Universal `hf:owner/repo:file.gguf` Pull (`src/hub.rs`)**:
  - **34 verified live HuggingFace presets** organized into 6 categories (`bitnet-tryte models [browser|coding|reasoning|gemma|qwen|llama|phi]`): **1.58-Bit Ternary** (`bitnet-2b`), **9 Browser & Edge models (< 560 MB)** (`smollm2-135m`, `gemma-3-270m`, `smollm2-360m`, `danube3-500m`, `tinyllama-q2k`, `qwen3-0.6b`, `qwen2.5-coder-0.5b`, `qwen2.5-0.5b`, `llama-3.2-1b-q2k`), **Compact Chat** (`tinyllama-1.1b`, `gemma-3-1b`, `llama-3.2-1b`, `smollm2-1.7b`, `falcon3-1b`, `qwen2.5-1.5b`), **Reasoning & Math** (`qwen2.5-math-1.5b`, `deepseek-r1-1.5b`, `qwen3-1.7b`, `qwen3-4b`, `deepseek-r1-7b`), **Coding** (`qwen2.5-coder-1.5b/3b/7b`), and **Mid / Pro 2B–8B** (`granite-3.3-2b`, `gemma-2-2b`, `falcon3-3b`, `llama-3.2-3b`, `qwen2.5-3b`, `gemma-3-4b`, `phi-4-mini`, `phi-3.5-mini`, `mistral-7b`, `llama-3.1-8b`).
  - **Pull ANY HuggingFace GGUF directly** in both CLI (`bitnet-tryte run hf:<owner>/<repo>:<file.gguf>`) and **Browser Tab 1** (`Pull HF` box) — zero crates, cached in `~/.cache/bitnet-tryte/models/` or browser IndexedDB, and embeddable straight into `.tchain` blockchains (`bitnet-tryte chain embed models.tchain <preset|hf:...>`).
- **Broader Architecture & Quantization Engine (`Q2_K`, `Q3_K`, IBM Granite, Phi-4 Partial RoPE, 8 Chat Templates)**:
  - Native **`GGML_TYPE_Q2_K`** (`84 B / 256 weights`, `2.625 bpw`, unlocking `TinyLlama-1.1B` & `Llama-3.2-1B` inside browser tabs!) and **`GGML_TYPE_Q3_K`** (`110 B / 256 weights`).
  - **Microsoft Phi-3.5 / Phi-4-Mini** zero-copy fused `attn_qkv`/`ffn_up` slicing + partial RoPE (`rope.dimension_count`) + LongRoPE `rope_factors_short.weight` + NeoX RoPE; **IBM Granite-3.3** `embedding_scale`/`attention.scale`/`residual_scale`/`logit_scale`.
  - **8 native auto-detected chat templates**: Llama-3, Gemma 2/3, IBM Granite, DeepSeek-R1, Phi-3/4, ChatML (Qwen/SmolLM2), TinyLlama/Zephyr, and Mistral `[INST]`.
- **8-Shader Full-Model Browser WebGPU WGSL Engine (`docs/webgpu_llm.js`)**:
  - Full Gemma 2/3, Qwen3, Granite, Phi, Llama, & BitNet parity (`WGSL_HEAD_RMSNORM`, `embed_scale`, `GeGLU`, `post_attn_norm`/`post_ffn_norm`, dual local/global RoPE + Sliding Window Attention, residual/logit scaling, softcapping) — verified live running **Google `Gemma-3-270M-IT` (`262k` vocab)** at **`45.2 tok/s`** with bit-exact greedy parity vs native Rust!
- **Pure-Rust RFC 8032 Ed25519 Signing + P2P `.tchain` Sync (`src/ed25519.rs` & `src/chain_net.rs`, `0` Crates!)**:
  - FIPS 180-4 **SHA-256 / SHA-512**, **RFC 8032 Ed25519** (`chain keygen`), **domain-separated Binary Merkle Trees**, signed models & receipts (`--key`), CORS HTTP/1.1 P2P sync node (`chain serve`), incremental pull client (`chain sync`), and live **Tab 4 Browser Peer Sync**.
- **Zero-Dep PowerShell / Terminal Control Center (`bitnet-tryte ui`) + OpenAI HTTP/SSE Server + RFC-8259 JSON Mode**:
  - Live on [**crates.io**](https://crates.io/crates/bitnet-tryte) (`cargo install bitnet-tryte`) — `31/31` unit tests, `0` warnings (`-D warnings`), `0` crates, 5-platform prebuilt binaries, and Tryte-VM Hardware Parity.

## Verified End-to-End Benchmarks (`29/29` Browser Models + Multimodal + `1.58b` Ternary)
Measured in `v0.21.0` on a 12-core **Snapdragon X Elite (`aarch64-pc-windows-msvc`, 8-thread NEON/dotprod `TmacPool`)**, **Node.js v24 single-thread `docs/bitnet_tryte.wasm` (`simd128` + Streaming WebGPU)**, and live **Chromium Streaming WebGPU `Q4_32` + `Q8 KV 4K` (Adreno-7xx)**. Machine-readable ledger: [`docs/verified_benchmarks.json`](docs/verified_benchmarks.json).

### All 29 Displayed Browser Models (`29/29 PASS` in WASM / Streaming WebGPU + Native NEON)

| # | Browser Preset ID | Arch (`L`×`d`) | Size (MiB) | WASM `simd128` / Stream Peak | Native NEON (8T) | WebGPU `Q4_32` | Verified Status |
|---:|---|---|---:|---:|---:|---|---|
| 1 | `smolvlm-256m` (+`mmproj`) | `llama` (`30×576`) | `166.9` | **`31.49 tok/s`** | **`89.14 tok/s`** | `✓` (`63.6–72.8` live) | `✓ PASS` (+Vision) |
| 2 | `smollm2-135m` | `llama` (`30×576`) | `100.6` | **`31.78 tok/s`** | **`214.84 tok/s`** | `✓` (`64.4–78.3` live) | `✓ PASS` (Arena) |
| 3 | `gemma-3-270m` | `gemma3` (`18×640`) | `241.4` | **`22.38 tok/s`** | **`121.13 tok/s`** | `✓` (`39.8–45.2` live) | `✓ PASS` (Arena) |
| 4 | `smollm2-360m` | `llama` (`32×960`) | `258.1` | **`10.72 tok/s`** | **`115.30 tok/s`** | `✓` | `✓ PASS` |
| 5 | `qwen3-06b-q2k` | `qwen3` (`28×1024`) | `282.5` | **`10.66 tok/s`** | **`86.52 tok/s`** | `✓` | `✓ PASS` |
| 6 | `danube3-500m` | `llama` (`16×1536`) | `303.2` | **`12.99 tok/s`** | **`94.19 tok/s`** | `✓` | `✓ PASS` |
| 7 | `qwen25-05b-q2k` | `qwen2` (`24×896`) | `322.9` | **`16.95 tok/s`** | **`66.50 tok/s`** | `✓` | `✓ PASS` |
| 8 | `smolvlm-500m` (+`mmproj`) | `llama` (`32×960`) | `416.6` | **`8.66 tok/s`** | **`14.53 tok/s`** | `✓` | `✓ PASS` (+Vision) |
| 9 | `bitnet-large-07b` | `bitnet` (`24×1536`) | `430.0` | **`10.05 tok/s`** | **`80.63 tok/s`** | `✓` | `✓ PASS` |
| 10 | `tinyllama-q2k` | `llama` (`22×2048`) | `460.7` | **`6.23 tok/s`** | **`55.92 tok/s`** | `✓` | `✓ PASS` |
| 11 | `qwen3-06b` | `qwen3` (`28×1024`) | `461.8` | **`10.76 tok/s`** | **`97.60 tok/s`** | `✓` | `✓ PASS` |
| 12 | `qwen25-coder-05b` | `qwen2` (`24×896`) | `468.6` | **`11.12 tok/s`** | **`87.42 tok/s`** | `✓` | `✓ PASS` |
| 13 | `qwen25-05b` | `qwen2` (`24×896`) | `468.6` | **`9.83 tok/s`** | **`71.26 tok/s`** | `✓` | `✓ PASS` |
| 14 | `granite-moe-400m` (32E/Top-8) | `granite` (`32×1024`) | `488.5` | **`11.37 tok/s`** | **`99.41 tok/s`** | `✓` (`36.3` live MoE) | `✓ PASS` |
| 15 | `llama-32-1b-q2k` | `llama` (`16×2048`) | `554.0` | **`4.33 tok/s`** | **`51.85 tok/s`** | `✓` | `✓ PASS` |
| 16 | `dolphin-30-1b-q2k` | `llama` (`16×2048`) | `554.0` | **`4.41 tok/s`** | **`44.02 tok/s`** | `✓` | `✓ PASS` |
| 17 | `olmo-2-1b-q2k` | `olmo2` (`16×2048`) | `604.0` | **`3.86 tok/s`** | **`48.37 tok/s`** | `✓` | `✓ PASS` |
| 18 | `gemma-3-1b-q2k` | `gemma3` (`26×1152`) | `657.9` | **`8.01 tok/s`** | **`48.93 tok/s`** | `✓` (**`26.9`** live Q8-KV) | `✓ PASS` (Streamed) |
| 19 | `gemma-3-1b` | `gemma3` (`26×1152`) | `768.7` | **`4.45 tok/s`** | **`45.70 tok/s`** | `✓` | `✓ PASS` |
| 20 | `llama-32-1b` | `llama` (`16×2048`) | `770.3` | **`5.39 tok/s`** | **`51.67 tok/s`** | `✓` | `✓ PASS` |
| 21 | `deepseek-coder-13b` | `llama` (`24×2048`) | `833.1` | **`4.85 tok/s`** | **`44.92 tok/s`** | `✓` | `✓ PASS` |
| 22 | `olmo-2-1b` | `olmo2` (`16×2048`) | `892.2` | **`4.77 tok/s`** | **`49.16 tok/s`** | `✓` | `✓ PASS` |
| 23 | `eurollm-17b` | `llama` (`24×2048`) | `996.7` | **`4.27 tok/s`** | **`43.70 tok/s`** | `✓` | `✓ PASS` |
| 24 | `exaone-24b-q2k` | `exaone` (`30×2560`) | `1,045.7` | **`0.95 tok/s`** | **`3.85 tok/s`** | `✓` (Streamed) | `✓ PASS` |
| 25 | `deepseek-r1-15b` | `qwen2` (`28×1536`) | `1,065.6` | **`4.37 tok/s`** | **`46.02 tok/s`** | `✓` | `✓ PASS` |
| 26 | `bitnet-2b` (`I2_S` 1.58b) | `bitnet-b1.58` (`30×2560`) | `1,132.8` | **`15.91 tok/s`** | **`65.19 tok/s`** | `✓` | `✓ PASS` |
| 27 | `smollm3-3b-q2k` (NoPE) | `smollm3` (`36×2048`) | `1,195.2` | **`0.74 tok/s`** | **`4.39 tok/s`** | `✓` (Streamed) | `✓ PASS` |
| 28 | `qwen3-17b` | `qwen3` (`28×2048`) | `1,223.0` | **Stream `122.6 MB`** | **`6.89 tok/s`** | `✓` (Stream Q4_32) | `✓ PASS` (197 mats) |
| 29 | `llama-32-3b-q2k` | `llama` (`28×3072`) | `1,300.8` | **Stream `216.0 MB`** | **`3.75 tok/s`** | `✓` (Stream Q4_32) | `✓ PASS` (197 mats) |

### Additional Verified Native, Multimodal & Format Stress Audits
- **TII `Falcon3-1B-Instruct-1.58bit` (`I2_S`, `830.0 MB` RAM)**: **`175.4 tok/s`** prefill | **`88.31 tok/s`** decode (`"The capital of France is Paris."`).
- **OpenAI `Whisper-Tiny.en` (`Q8_0`, `41.5 MiB`)**: **`7.97× RT`** Native CLI (`327 ms`) | **`2.14× RT`** WASM `simd128` (`1,215 ms`) -> `"The capital of France is Paris."`.
- **SmolVLM-256M SigLIP `mmproj` (`12L`, `512×512`)**: **`2,627 ms`** CLI NEON (`223.9 tok/s` decode) | **`3,020 ms`** Chromium WebGPU WGSL (`63.6–72.8 tok/s` decode).
- **WASM Format & Architecture Stress Matrix (`32/32 PASS`)**: All **17/17 GGUF dtypes** (`F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `TQ1_0`, `TQ2_0`, `I2_S`) + all **12/12 architectures** + `demo-tq1` + `mmproj` + `whisper-tiny.en`.
- **CLI HuggingFace Hub Audit (`105/105 PASS`)**: All 105 presets live-verified via HTTP + `wasm_inspect_gguf_header` inside `docs/bitnet_tryte.wasm`.

## Historical Detailed Highlights (`v0.17–v0.19`)
| Model & Mode | Quant Dtypes | RAM / VRAM | Prefill | Decode Throughput |
|---|---|---:|---:|---:|
| **`BitNet-b1.58-2B-4T`** (`--q8-head`, 2.41B) | `I2_S` (1.58b) | `829.6 MB` | `146.2 tok/s` | **`62.57–67.59 tok/s`** |
| **`TII Falcon3-1B-Instruct-1.58bit`** (`--q8-head`, 1.67B) | `I2_S` (1.58b) | `830.0 MB` | **`143.7 tok/s`** | **`60.92 tok/s`** |
| **`Whisper-Tiny.en` (`Q8_0`, 43.5 MB)** (**Voice STT**, CLI NEON / Browser WASM) | `Q8_0` Batched | `43.5 MB` | `mel 22 ms` | **`7.97× RT` (CLI) / `1.75× RT` (WASM)** |
| **`HuggingFace SmolVLM-256M-Instruct`** (**Vision VLM**, JPEG/PNG + OpenAI `image_url`) | `Q8_0` Batched NEON | `265.9 MB` | **`652.0 tok/s`** | **`175.4–220.8 tok/s`** |
| **`HuggingFace SmolVLM-256M-Instruct`** (**Browser WebGPU `Q4_32` + WebGPU SigLIP Vision**) | `Q4_32` + `Q8_32` WGSL | **`265.0 MB`** | `SigLIP 3.02 s` | **`63.6–72.8 tok/s`** |
| **`IBM Granite-3.1-1B-A400M`** (**Sparse MoE**, 400M active, native CPU) | `Q2_K` + `Q6_K` NEON | `498.3 MB` | **`126.6 tok/s`** | **`91.17 tok/s`** |
| **`IBM Granite-3.1-1B-A400M`** (**Browser WebGPU `Q4_32` Sparse MoE**, 32E/Top-8) | `Q4_32` WGSL MoE | **`918.7 MB`** | `< 0.2 s` | **`30.0–36.3 tok/s`** |
| **`Alibaba Qwen3-0.6B`** (`Q2_K` NEON SIMD, 283 MB) | `Q2_K` + `Q6_K` NEON | `312.5 MB` | **`136.5 tok/s`** | **`83.05 tok/s`** |
| **`AllenAI OLMo-2-0425-1B`** (Post-Norm + QK-Norm, `Q2_K`) | `Q2_K` + `Q3_K` NEON | `744.0 MB` | **`77.0 tok/s`** | **`46.54 tok/s`** |
| **`BitNet-b1.58-2B-4T`** (`F16` lossless, 2.41B) | `I2_S` (1.58b) | `1,123.1 MB` | `136.5 tok/s` | **`50.00 tok/s`** |
| **`Google Gemma-3-1B-IT`** (native & **`.tchain` 49-shard**, 262k vocab) | `Q4_K` + `Q6_K` + `Q8_0` | `762.2 MB` | **`105.0 tok/s`** | **`35.45–44.96 tok/s`** |
| **`Alibaba Qwen3-0.6B`** (`q_dim=2048` + QK-Norm, 152k vocab) | `Q4_K` + `Q6_K` | `530.0 MB` | **`208.0 tok/s`** | **`73.10 tok/s`** |
| **`Llama-3.2-1B-Instruct`** (`F16`, 1.24B) | `Q4_K` + `Q6_K` | `1,058.1 MB` | **`145.6 tok/s`** | **`53.66–63.49 tok/s`** |
| **`Qwen2.5-0.5B-Instruct`** (`Q8` head, 630M) | `Q5_0` + `Q4_K` + `Q6_K` + `Q8_0` | `641.3 MB` | **`230.5 tok/s`** | **`90.66 tok/s`** |
| **`Google Gemma-3-270M-IT`** (native CPU, 262k vocab) | `Q5_0` + `Q4_K` + `Q8_0` | `235.0 MB` | **`422.3 tok/s`** | **`115.02 tok/s`** |
| **`Google Gemma-3-270M-IT`** (**Browser WebGPU `Q4_32` / `Q8_32`**, 262k vocab) | `Q4_32` / `Q8_32` GPU | **`314.1 / 361.9 MB`** | `< 0.1 s` | **`40.7–45.2 tok/s`** |
| **`H2O.ai Danube3-500M-Chat`** (500M, Llama arch) | `Q4_K` + `Q6_K` | `369.7 MB` | **`286.6 tok/s`** | **`99.05 tok/s`** |
| **`TinyLlama-1.1B-Chat`** (1.1B, `Q2_K` + `Q3_K`) | `Q2_K` + `Q3_K` + `Q6_K` | `563.2 MB` | **`27.1 tok/s`** | **`24.65 tok/s`** |
| **`SmolLM2-135M-Instruct`** (native & **`.tchain` 26-shard**, 135M) | `Q5_0` + `Q4_K` + `Q6_K` + `Q8_0` | `124.1 MB` | **`429.5–614.0 tok/s`** | **`216.4–247.3 tok/s`** |
| **`SmolLM2-135M-Instruct`** (**Browser WebGPU `Q4_32` / `Q8_32`**) | `Q4_32` / `Q8_32` GPU | **`139.2 / 189.9 MB`** | `< 0.1 s` | **`66.0–78.3 tok/s`** |
| **`SmolLM2-135M-Instruct`** (**Browser WASM `simd128` 1T**) | `Q5_0` + `Q4_K` + `Q6_K` + `Q8_0` | **`98.8 MB` RAM** | **`22.1 tok/s`** | **`31.5 tok/s`** |

## Quick Start
```bash
# 1-Line Zero-Toolchain Install (NO Rust required!):
# Windows (PowerShell x64 / ARM64):
irm https://raw.githubusercontent.com/Blobicue/bitnet-tryte/main/install.ps1 | iex
# macOS (ARM64) & Linux (x64 / ARM64):
curl -fsSL https://raw.githubusercontent.com/Blobicue/bitnet-tryte/main/install.sh | sh

# Or install directly from crates.io (0 external dependencies!):
cargo install bitnet-tryte

# Verify hardware SIMD, Vulkan SPIR-V GPU, Tryte-VM parity (27/27), Ed25519 .tchain crypto, and run benchmarks:
bitnet-tryte doctor
bitnet-tryte bench --gpu
bitnet-tryte bench --model smollm2-135m

# Zero-crate Formant TTS (6 OpenAI voices) & complete offline Voice-to-Voice (Whisper STT -> LLM -> TTS -> .tchain):
bitnet-tryte speak "Hello world. BitNet tryte is online." --voice nova --out hello.wav --play
bitnet-tryte voice prompt.wav --out reply.wav --model smollm2-135m --voice nova --chain voice.tchain

# Interactive PowerShell / Terminal Control Center (1-key chat, server, .tchain Studio, bench):
bitnet-tryte ui

# Live-search HuggingFace Hub for any GGUF repo & quants (0 crates!):
bitnet-tryte search gemma-3
bitnet-tryte models browser

# Zero-crate Multimodal Vision (SmolVLM-256M + SigLIP mmproj, PNG/BMP/PPM):
bitnet-tryte vision photo.png "Describe the objects and colors in this image."
bitnet-tryte run smolvlm-256m --image photo.png --prompt "What is in this photo?"

# Zero-dep local PDF/Folder RAG + Ed25519-signed .tchain Knowledge Vaults (0 re-indexing!):
bitnet-tryte rag ./docs --save-vault knowledge.tchain --key publisher.tkey
bitnet-tryte rag --vault knowledge.tchain "Who is the lead architect?" --model qwen2.5-0.5b
bitnet-tryte rag README.md "How many verified HuggingFace models does bitnet-tryte support?" --model qwen2.5-0.5b

# Zero-dep local Coding & Audit Agent (edit_file with diff preview, safe run_cmd, persistent session, Prefix KV-Cache & MCP Client!):
bitnet-tryte agent "Use calc to compute (42 * 17) + 19, then report the exact result." --model qwen2.5-0.5b --session agent.json --mcp-server "bitnet-tryte mcp --dir ."
bitnet-tryte agent "Search for WGSL_MOE_ROUTER in docs and tell me which file defines it." --dir docs

# Enforce publisher Trust-Anchor allowlists & generate offline HTML/PDF cryptographic audit reports:
bitnet-tryte chain verify models.tchain --trusted-keys trusted_publishers.pub
bitnet-tryte chain report models.tchain --out audit.html --trusted-keys trusted_publishers.pub
bitnet-tryte serve --chain models.tchain --trusted-keys trusted_publishers.pub --key node.tkey --port 8080

# Launch Signed Multi-Model OpenAI + Ollama Router (103 presets, /v1/embeddings, tools, X-Tchain-Receipt!):
bitnet-tryte chain pack vault.tchain smollm2-135m,granite-3.1-1b-a400m-q2k --key publisher.tkey
bitnet-tryte serve --chain vault.tchain --key publisher.tkey --port 8080
bitnet-tryte run gemma-3-270m
bitnet-tryte run deepseek-r1-1.5b
# Or pull & run ANY HuggingFace GGUF directly:
bitnet-tryte run hf:bartowski/SmolLM2-360M-Instruct-GGUF:SmolLM2-360M-Instruct-Q4_K_M.gguf

# Embed & Ed25519-sign models in a .tchain blockchain, serve over P2P HTTP, and sync:
bitnet-tryte chain keygen publisher.tkey
bitnet-tryte chain init models.tchain --with-demo --key publisher.tkey
bitnet-tryte chain embed models.tchain qwen3-0.6b --chunk-mb 16 --key publisher.tkey
bitnet-tryte chain verify models.tchain
bitnet-tryte chain run models.tchain qwen3-0.6b --chat --prompt "Hello!" --record-receipt --key publisher.tkey
# Serve a decentralized .tchain P2P Mesh node with peer gossip & delta endpoints (/chain/peers, /chain/delta/<h>):
bitnet-tryte chain serve models.tchain --port 8090 --peers http://peer-b:8090
# On another machine (or in Browser Tab 4 Mesh Explorer):
bitnet-tryte chain sync replica.tchain http://127.0.0.1:8090

# Or launch the OpenAI HTTP/SSE server + embedded Web Chat Workbench at http://127.0.0.1:8080/
bitnet-tryte serve bitnet-2b --q8-kv

# Or build & test from source (59 unit tests, 0 crates):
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
  version      = {0.23.0},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25087354},
  url          = {https://doi.org/10.5281/zenodo.25087354}
}
```

## License
MIT — see [LICENSE](LICENSE).
