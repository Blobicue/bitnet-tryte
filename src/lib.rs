//! `bitnet-tryte`: Zero-dependency pure-Rust 1.58-bit BitNet balanced-ternary compiler,
//! GGUF (`TQ1_0`/`TQ2_0`/`F16`/`F32`/`Q8_0`) loader + BPE tokenizer, dual-architecture
//! T-MAC SIMD register-LUT kernels (`ARM64 NEON vqtbl1q_s8` & `x86_64 AVX2 vpshufb`),
//! packed `5`-trits/byte + Tryte-VM `6`-trits/tryte codec, and Causal Transformer runtime.

pub mod chain;
#[cfg(not(target_arch = "wasm32"))]
pub mod chain_net;
pub mod ed25519;
pub mod gguf;
pub mod gguf_model;
#[cfg(not(target_arch = "wasm32"))]
pub mod hub;
pub mod json;
pub mod kernel;
#[cfg(not(target_arch = "wasm32"))]
pub mod mcp;
#[cfg(not(target_arch = "wasm32"))]
pub mod mic;
pub mod quantize;
#[cfg(not(target_arch = "wasm32"))]
pub mod rag;
#[cfg(not(target_arch = "wasm32"))]
pub mod server;
#[cfg(not(target_arch = "wasm32"))]
pub mod term;
pub mod ternary;
pub mod tmac;
pub mod tokenizer;
pub mod transformer;
pub mod tts;
pub mod vision;
pub mod vulkan;
#[cfg(target_arch = "wasm32")]
pub mod wasm_api;
pub mod whisper;
