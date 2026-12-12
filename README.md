# `bitnet-tryte`

[![Crates.io](https://img.shields.io/crates/v/bitnet-tryte.svg)](https://crates.io/crates/bitnet-tryte)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25087354.svg)](https://doi.org/10.5281/zenodo.25087354)
[![CI](https://github.com/Blobicue/bitnet-tryte/actions/workflows/ci.yml/badge.svg)](https://github.com/Blobicue/bitnet-tryte/actions/workflows/ci.yml)
[![Live Browser LLM Demo](https://img.shields.io/badge/Live%20Browser%20LLM-GitHub%20Pages-0ea5e9.svg)](https://blobicue.github.io/bitnet-tryte/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Dependencies: 0](https://img.shields.io/badge/crates.io%20deps-0-brightgreen.svg)](Cargo.toml)

A **zero-dependency pure-Rust** (`0` external crates!) 1.58-bit balanced-ternary (`{-1, 0, +1}`), **Sparse Mixture-of-Experts (`MoE`)**, & **103-Model HuggingFace GGUF Hub across 21+ AI Labs** (`I2_S`, `TQ1_0`, `TQ2_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `Q5_1`, `Q5_0`, `Q4_1`, `Q4_0`, `Q8_0`, `F16`, `BF16`, `F32`) supporting **BitNet-2B, TII Falcon3 1.58-Bit (1B–10B), IBM Granite-MoE (`A400M`/`A800M`), AllenAI OLMo 2 & OLMoE, Alibaba Qwen3-30B-A3B & Qwen2.5/3, Mistral Mixtral-8x7B/Small-24B/Ministral/Nemo, HuggingFace SmolLM2/SmolLM3, LG EXAONE 3.5 & Deep, InternLM2.5, Google Gemma 2/3 & MedGemma, DeepSeek-R1/Coder, Microsoft Phi-3.5/4, NVIDIA Nemotron, Meta Llama-3.1/3.2/CodeLlama, Dolphin 3.0, Hermes-3, EuroLLM, Salamandra, Yi-1.5, & SOLAR** — with **Ed25519-Signed `X-Tchain-Receipt` OpenAI & Ollama APIs**, **Multi-Model `.tchain` Cartridges**, **Split-View PowerShell Control Center**, and **full-model browser WebGPU `Q4_32` + WASM `simd128`** engine!

> **Run Text + WebGPU SigLIP Vision (`SmolVLM-256M` at `63.6–72.8 tok/s` + Live Webcam) + Hands-Free Whisper Voice (`1.75× RT` WASM STT + TTS Loop), Sparse MoE (`IBM Granite-3.1-1B-A400M` at `36.3 tok/s`), PDF/Folder RAG & Ed25519 `.tchain` Vaults 100% locally in your browser (zero servers, zero install, zero crates):** [**`https://blobicue.github.io/bitnet-tryte/`**](https://blobicue.github.io/bitnet-tryte/)

## Highlights (`v0.19.0`)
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

## Measured End-to-End Real-Checkpoint Benchmarks
Measured in `--release` on a 12-core **Snapdragon X Elite (`aarch64-pc-windows-msvc`, default `8`-thread Spin-Then-Park `TmacPool`)** + browser **WebGPU WGSL (Adreno-7xx)** & single-threaded **WASM `simd128` (V8)**:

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
# Install directly from crates.io (0 external dependencies!):
cargo install bitnet-tryte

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

# Zero-dep local Coding & Audit Agent (list_files, read_file, search_text, calc, verify_tchain):
bitnet-tryte agent "Use calc to compute (42 * 17) + 19, then report the exact result." --model qwen2.5-0.5b
bitnet-tryte agent "Search for WGSL_MOE_ROUTER in docs and tell me which file defines it." --dir docs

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
bitnet-tryte chain serve models.tchain --port 8090
# On another machine (or in Browser Tab 4):
bitnet-tryte chain sync replica.tchain http://127.0.0.1:8090

# Or launch the OpenAI HTTP/SSE server + embedded Web Chat Workbench at http://127.0.0.1:8080/
bitnet-tryte serve bitnet-2b --q8-kv

# Or build & test from source (35 unit tests, 0 crates):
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
  version      = {0.13.0},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25087354},
  url          = {https://doi.org/10.5281/zenodo.25087354}
}
```

## License
MIT — see [LICENSE](LICENSE).
