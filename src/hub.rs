//! Zero-dependency Ollama-style HuggingFace GGUF preset catalog & downloader
//! (`bitnet-tryte pull` / `run` / `models` / `chain embed`).
//!
//! Uses system `curl` (`curl.exe` on Windows, `curl` on Linux/macOS) for TLS downloads so
//! `bitnet-tryte` remains strictly **0 external crates** while offering 87 verified HuggingFace
//! presets across 20+ labs plus direct `hf:<owner>/<repo>:<file.gguf>` / `https://...` pulling:
//! ```bash
//! bitnet-tryte models
//! bitnet-tryte run gemma-3-270m
//! bitnet-tryte run deepseek-r1-1.5b
//! bitnet-tryte pull hf:bartowski/SmolLM2-360M-Instruct-GGUF:SmolLM2-360M-Instruct-Q4_K_M.gguf
//! ```

use crate::json::parse_json;
use crate::term;
use std::env;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Clone, Copy)]
pub struct ModelPreset {
    pub alias: &'static str,
    pub short_aliases: &'static [&'static str],
    pub category: &'static str,
    pub display_name: &'static str,
    pub filename: &'static str,
    pub url: &'static str,
    pub size_mb: usize,
    pub quant_summary: &'static str,
    pub recommend_q8_head: bool,
    pub browser_ready: bool,
}

pub const CATEGORIES: &[(&str, &str)] = &[
    ("ternary", "1.58-Bit Native Ternary (I2_S / T-MAC)"),
    ("vision", "Multimodal Vision (VLM + SigLIP mmproj)"),
    ("browser", "Browser & Edge (< 660 MB — WebGPU + CLI + .tchain)"),
    ("moe", "Sparse Mixture-of-Experts (MoE — Fast Active Params)"),
    ("chat", "Compact General Chat (0.7B – 3B)"),
    ("reasoning", "Reasoning & Math Specialists"),
    ("coding", "Coding Specialists"),
    ("domain", "Medical & Domain Specialists"),
    ("pro", "Mid / Pro & Flagship (2B – 32B)"),
];

pub const PRESETS: &[ModelPreset] = &[
    // --- 1.58-Bit Native Ternary ---
    ModelPreset {
        alias: "bitnet-2b",
        short_aliases: &["bitnet", "bitnet-b1.58-2b", "bitnet-b1.58-2b-4t"],
        category: "ternary",
        display_name: "Microsoft BitNet-b1.58-2B-4T (2.41B, 1.58-bit ternary)",
        filename: "ggml-model-i2_s.gguf",
        url: "https://huggingface.co/microsoft/bitnet-b1.58-2B-4T-gguf/resolve/main/ggml-model-i2_s.gguf",
        size_mb: 1180,
        quant_summary: "I2_S (1.58b)",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "falcon3-1b-1.58bit",
        short_aliases: &["falcon3-1b-ternary", "falcon-1.58"],
        category: "ternary",
        display_name: "TII Falcon3-1B-Instruct-1.58bit (1.67B, 1.58-bit ternary)",
        filename: "Falcon3-1B-Instruct-1.58bit-i2_s.gguf",
        url: "https://huggingface.co/tiiuae/Falcon3-1B-Instruct-1.58bit-GGUF/resolve/main/ggml-model-i2_s.gguf",
        size_mb: 1299,
        quant_summary: "I2_S (1.58b)",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "falcon3-3b-1.58bit",
        short_aliases: &["falcon3-3b-ternary"],
        category: "ternary",
        display_name: "TII Falcon3-3B-Instruct-1.58bit (3.2B, 1.58-bit ternary)",
        filename: "Falcon3-3B-Instruct-1.58bit-i2_s.gguf",
        url: "https://huggingface.co/tiiuae/Falcon3-3B-Instruct-1.58bit-GGUF/resolve/main/ggml-model-i2_s.gguf",
        size_mb: 2119,
        quant_summary: "I2_S (1.58b)",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "falcon3-7b-1.58bit",
        short_aliases: &["falcon3-7b-ternary"],
        category: "ternary",
        display_name: "TII Falcon3-7B-Instruct-1.58bit (7.5B, 1.58-bit ternary)",
        filename: "Falcon3-7B-Instruct-1.58bit-i2_s.gguf",
        url: "https://huggingface.co/tiiuae/Falcon3-7B-Instruct-1.58bit-GGUF/resolve/main/ggml-model-i2_s.gguf",
        size_mb: 3127,
        quant_summary: "I2_S (1.58b)",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "falcon3-10b-1.58bit",
        short_aliases: &["falcon3-10b-ternary"],
        category: "ternary",
        display_name: "TII Falcon3-10B-Instruct-1.58bit (10.3B, 1.58-bit ternary)",
        filename: "Falcon3-10B-Instruct-1.58bit-i2_s.gguf",
        url: "https://huggingface.co/tiiuae/Falcon3-10B-Instruct-1.58bit-GGUF/resolve/main/ggml-model-i2_s.gguf",
        size_mb: 3806,
        quant_summary: "I2_S (1.58b)",
        recommend_q8_head: true,
        browser_ready: false,
    },
    // --- Browser & Edge (< 660 MB) ---
    ModelPreset {
        alias: "smollm2-135m",
        short_aliases: &["smollm2", "smollm", "tiny"],
        category: "browser",
        display_name: "HuggingFace SmolLM2-135M-Instruct (135M, Q4_K_M)",
        filename: "SmolLM2-135M-Instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q4_K_M.gguf",
        size_mb: 105,
        quant_summary: "Q5_0+Q4_K+Q6_K",
        recommend_q8_head: false,
        browser_ready: true,
    },
    ModelPreset {
        alias: "gemma-3-270m",
        short_aliases: &["gemma3-270m", "gemma-270m"],
        category: "browser",
        display_name: "Google Gemma-3-270M-IT (270M, Q4_K_M, GeGLU + QK-Norm)",
        filename: "google_gemma-3-270m-it-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/google_gemma-3-270m-it-GGUF/resolve/main/google_gemma-3-270m-it-Q4_K_M.gguf",
        size_mb: 241,
        quant_summary: "Q5_0+Q4_K+Q8_0",
        recommend_q8_head: true,
        browser_ready: true,
    },
    ModelPreset {
        alias: "smollm2-360m",
        short_aliases: &["smollm-360m"],
        category: "browser",
        display_name: "HuggingFace SmolLM2-360M-Instruct (360M, Q4_K_M)",
        filename: "SmolLM2-360M-Instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF/resolve/main/SmolLM2-360M-Instruct-Q4_K_M.gguf",
        size_mb: 258,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: false,
        browser_ready: true,
    },
    ModelPreset {
        alias: "qwen3-0.6b-q2k",
        short_aliases: &["qwen3-tiny", "qwen3-browser"],
        category: "browser",
        display_name: "Alibaba Qwen3-0.6B (600M, Q2_K, Ultra-Fast Thinking)",
        filename: "Qwen3-0.6B-Q2_K.gguf",
        url: "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q2_K.gguf",
        size_mb: 283,
        quant_summary: "Q2_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: true,
    },
    ModelPreset {
        alias: "danube3-500m",
        short_aliases: &["danube3", "h2o-danube3-500m"],
        category: "browser",
        display_name: "H2O.ai Danube3-500M-Chat (500M, Q4_K_M, Llama arch)",
        filename: "h2o-danube3-500m-chat-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/h2o-danube3-500m-chat-GGUF/resolve/main/h2o-danube3-500m-chat-Q4_K_M.gguf",
        size_mb: 303,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: false,
        browser_ready: true,
    },
    ModelPreset {
        alias: "qwen2.5-0.5b-q2k",
        short_aliases: &["qwen-tiny"],
        category: "browser",
        display_name: "Alibaba Qwen2.5-0.5B-Instruct (500M, Q2_K, Edge)",
        filename: "Qwen2.5-0.5B-Instruct-Q2_K.gguf",
        url: "https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/Qwen2.5-0.5B-Instruct-Q2_K.gguf",
        size_mb: 323,
        quant_summary: "Q2_K + Q6_K",
        recommend_q8_head: false,
        browser_ready: true,
    },
    ModelPreset {
        alias: "bitnet-large-0.7b",
        short_aliases: &["bitnet-large", "bitnet-0.7b"],
        category: "browser",
        display_name: "1bitLLM BitNet-b1.58-Large (0.7B, Q4_K_M, Ternary-Trained)",
        filename: "bitnet_b1_58-large.Q4_K_M.gguf",
        url: "https://huggingface.co/RichardErkhov/1bitLLM_-_bitnet_b1_58-large-gguf/resolve/main/bitnet_b1_58-large.Q4_K_M.gguf",
        size_mb: 430,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: false,
        browser_ready: true,
    },
    ModelPreset {
        alias: "tinyllama-q2k",
        short_aliases: &["tinyllama-browser"],
        category: "browser",
        display_name: "TinyLlama-1.1B-Chat-v1.0 (1.1B, Q2_K, Browser 1B)",
        filename: "tinyllama-1.1b-chat-v1.0.Q2_K.gguf",
        url: "https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q2_K.gguf",
        size_mb: 461,
        quant_summary: "Q2_K + Q3_K",
        recommend_q8_head: false,
        browser_ready: true,
    },
    ModelPreset {
        alias: "qwen3-0.6b",
        short_aliases: &["qwen3", "qwen3-0.6"],
        category: "browser",
        display_name: "Alibaba Qwen3-0.6B (600M, Q4_K_M, Thinking + QK-Norm)",
        filename: "Qwen_Qwen3-0.6B-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Qwen_Qwen3-0.6B-GGUF/resolve/main/Qwen_Qwen3-0.6B-Q4_K_M.gguf",
        size_mb: 462,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: true,
    },
    ModelPreset {
        alias: "qwen2.5-coder-0.5b",
        short_aliases: &["coder-0.5b", "qwen-coder-0.5b"],
        category: "browser",
        display_name: "Alibaba Qwen2.5-Coder-0.5B-Instruct (500M, Q4_K_M, Code)",
        filename: "qwen2.5-coder-0.5b-instruct-q4_k_m.gguf",
        url: "https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF/resolve/main/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf",
        size_mb: 469,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: false,
        browser_ready: true,
    },
    ModelPreset {
        alias: "qwen2.5-0.5b",
        short_aliases: &["qwen-0.5b", "qwen2.5", "qwen"],
        category: "browser",
        display_name: "Alibaba Qwen2.5-0.5B-Instruct (630M, Q4_K_M)",
        filename: "qwen2.5-0.5b-instruct-q4_k_m.gguf",
        url: "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf",
        size_mb: 491,
        quant_summary: "Q5_0+Q4_K+Q6_K",
        recommend_q8_head: false,
        browser_ready: true,
    },
    ModelPreset {
        alias: "llama-3.2-1b-q2k",
        short_aliases: &["llama-browser", "llama3-browser"],
        category: "browser",
        display_name: "Meta Llama-3.2-1B-Instruct (1.24B, Q2_K, Browser Llama-3)",
        filename: "Llama-3.2-1B-Instruct-Q2_K.gguf",
        url: "https://huggingface.co/unsloth/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q2_K.gguf",
        size_mb: 554,
        quant_summary: "Q2_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: true,
    },
    ModelPreset {
        alias: "dolphin-3.0-1b-q2k",
        short_aliases: &["dolphin-browser", "dolphin-tiny"],
        category: "browser",
        display_name: "Dolphin 3.0 Llama-3.2-1B (1.24B, Q2_K, Uncensored)",
        filename: "Dolphin3.0-Llama3.2-1B-Q2_K.gguf",
        url: "https://huggingface.co/bartowski/Dolphin3.0-Llama3.2-1B-GGUF/resolve/main/Dolphin3.0-Llama3.2-1B-Q2_K.gguf",
        size_mb: 554,
        quant_summary: "Q2_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: true,
    },
    ModelPreset {
        alias: "olmo-2-1b-q2k",
        short_aliases: &["olmo2-browser", "olmo-browser"],
        category: "browser",
        display_name: "AllenAI OLMo-2-0425-1B-Instruct (1.5B, Q2_K, Post-Norm)",
        filename: "OLMo-2-0425-1B-Instruct-Q2_K.gguf",
        url: "https://huggingface.co/unsloth/OLMo-2-0425-1B-Instruct-GGUF/resolve/main/OLMo-2-0425-1B-Instruct-Q2_K.gguf",
        size_mb: 604,
        quant_summary: "Q2_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: true,
    },
    ModelPreset {
        alias: "gemma-3-1b-q2k",
        short_aliases: &["gemma3-1b-browser"],
        category: "browser",
        display_name: "Google Gemma-3-1B-IT (1.0B, Q2_K, Browser 1B)",
        filename: "gemma-3-1b-it-Q2_K.gguf",
        url: "https://huggingface.co/unsloth/gemma-3-1b-it-GGUF/resolve/main/gemma-3-1b-it-Q2_K.gguf",
        size_mb: 658,
        quant_summary: "Q2_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: true,
    },
    // --- Sparse Mixture-of-Experts (MoE) ---
    ModelPreset {
        alias: "granite-3.1-1b-a400m-q2k",
        short_aliases: &["granite-moe-tiny", "moe-tiny"],
        category: "moe",
        display_name: "IBM Granite-3.1-1B-A400M (400M active MoE, Q2_K)",
        filename: "granite-3.1-1b-a400m-instruct-Q2_K.gguf",
        url: "https://huggingface.co/bartowski/granite-3.1-1b-a400m-instruct-GGUF/resolve/main/granite-3.1-1b-a400m-instruct-Q2_K.gguf",
        size_mb: 489,
        quant_summary: "Q2_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: true,
    },
    ModelPreset {
        alias: "granite-3.1-1b-a400m",
        short_aliases: &["granite-moe-1b", "a400m", "moe"],
        category: "moe",
        display_name: "IBM Granite-3.1-1B-A400M (400M active MoE, Q4_K_M)",
        filename: "granite-3.1-1b-a400m-instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/granite-3.1-1b-a400m-instruct-GGUF/resolve/main/granite-3.1-1b-a400m-instruct-Q4_K_M.gguf",
        size_mb: 784,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "granite-3.1-3b-a800m",
        short_aliases: &["granite-moe-3b", "a800m"],
        category: "moe",
        display_name: "IBM Granite-3.1-3B-A800M (800M active MoE, Q4_K_M)",
        filename: "granite-3.1-3b-a800m-instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/granite-3.1-3b-a800m-instruct-GGUF/resolve/main/granite-3.1-3b-a800m-instruct-Q4_K_M.gguf",
        size_mb: 1923,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "olmoe-1b-7b-q2k",
        short_aliases: &["olmoe-q2k"],
        category: "moe",
        display_name: "AllenAI OLMoE-1B-7B-0125 (1.3B active MoE, Q2_K)",
        filename: "OLMoE-1B-7B-0125-Instruct-Q2_K.gguf",
        url: "https://huggingface.co/allenai/OLMoE-1B-7B-0125-Instruct-GGUF/resolve/main/OLMoE-1B-7B-0125-Instruct-Q2_K.gguf",
        size_mb: 2444,
        quant_summary: "Q2_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "olmoe-1b-7b",
        short_aliases: &["olmoe"],
        category: "moe",
        display_name: "AllenAI OLMoE-1B-7B-0125 (1.3B active MoE, Q4_K_M)",
        filename: "OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/allenai/OLMoE-1B-7B-0125-Instruct-GGUF/resolve/main/OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf",
        size_mb: 4018,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "qwen3-30b-a3b-q2k",
        short_aliases: &["qwen3-moe-q2k"],
        category: "moe",
        display_name: "Alibaba Qwen3-30B-A3B (3.3B active MoE, Q2_K)",
        filename: "Qwen_Qwen3-30B-A3B-Q2_K.gguf",
        url: "https://huggingface.co/bartowski/Qwen_Qwen3-30B-A3B-GGUF/resolve/main/Qwen_Qwen3-30B-A3B-Q2_K.gguf",
        size_mb: 10403,
        quant_summary: "Q2_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "qwen3-30b-a3b",
        short_aliases: &["qwen3-moe", "a3b"],
        category: "moe",
        display_name: "Alibaba Qwen3-30B-A3B (3.3B active MoE, Q4_K_M)",
        filename: "Qwen_Qwen3-30B-A3B-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Qwen_Qwen3-30B-A3B-GGUF/resolve/main/Qwen_Qwen3-30B-A3B-Q4_K_M.gguf",
        size_mb: 17769,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "qwen3-30b-a3b-2507",
        short_aliases: &["qwen3-2507"],
        category: "moe",
        display_name: "Alibaba Qwen3-30B-A3B-Instruct-2507 (3.3B active MoE)",
        filename: "Qwen_Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Qwen_Qwen3-30B-A3B-Instruct-2507-GGUF/resolve/main/Qwen_Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf",
        size_mb: 17769,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "mixtral-8x7b",
        short_aliases: &["mixtral"],
        category: "moe",
        display_name: "Mistral Mixtral-8x7B-Instruct-v0.1 (12.9B active MoE)",
        filename: "mixtral-8x7b-instruct-v0.1.Q4_K_M.gguf",
        url: "https://huggingface.co/TheBloke/Mixtral-8x7B-Instruct-v0.1-GGUF/resolve/main/mixtral-8x7b-instruct-v0.1.Q4_K_M.gguf",
        size_mb: 25217,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    // --- Compact General Chat (0.7B – 3B) ---
    ModelPreset {
        alias: "tinyllama-1.1b",
        short_aliases: &["tinyllama"],
        category: "chat",
        display_name: "TinyLlama-1.1B-Chat-v1.0 (1.1B, Q4_K_M, Llama-2 arch)",
        filename: "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
        url: "https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
        size_mb: 638,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: false,
        browser_ready: false,
    },
    ModelPreset {
        alias: "dolphin-3.0-1b",
        short_aliases: &["dolphin-1b"],
        category: "chat",
        display_name: "Dolphin 3.0 Llama-3.2-1B (1.24B, Q4_K_M, Uncensored)",
        filename: "Dolphin3.0-Llama3.2-1B-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Dolphin3.0-Llama3.2-1B-GGUF/resolve/main/Dolphin3.0-Llama3.2-1B-Q4_K_M.gguf",
        size_mb: 770,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: false,
        browser_ready: false,
    },
    ModelPreset {
        alias: "gemma-3-1b",
        short_aliases: &["gemma3-1b", "gemma3", "gemma"],
        category: "chat",
        display_name: "Google Gemma-3-1B-IT (1.0B, Q4_K_M, GeGLU + QK-Norm)",
        filename: "google_gemma-3-1b-it-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/google_gemma-3-1b-it-GGUF/resolve/main/google_gemma-3-1b-it-Q4_K_M.gguf",
        size_mb: 806,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "llama-3.2-1b",
        short_aliases: &["llama3.2-1b", "llama-1b", "llama"],
        category: "chat",
        display_name: "Meta Llama-3.2-1B-Instruct (1.24B, Q4_K_M)",
        filename: "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        size_mb: 808,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: false,
        browser_ready: false,
    },
    ModelPreset {
        alias: "olmo-2-1b",
        short_aliases: &["olmo2", "olmo-1b", "olmo2-1b"],
        category: "chat",
        display_name: "AllenAI OLMo-2-0425-1B-Instruct (1.5B, Q4_K_M, Post-Norm)",
        filename: "OLMo-2-0425-1B-Instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/unsloth/OLMo-2-0425-1B-Instruct-GGUF/resolve/main/OLMo-2-0425-1B-Instruct-Q4_K_M.gguf",
        size_mb: 892,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "eurollm-1.7b",
        short_aliases: &["eurollm"],
        category: "chat",
        display_name: "Utter-Project EuroLLM-1.7B-Instruct (1.7B, Q4_K_M, 35 Langs)",
        filename: "EuroLLM-1.7B-Instruct.Q4_K_M.gguf",
        url: "https://huggingface.co/mradermacher/EuroLLM-1.7B-Instruct-GGUF/resolve/main/EuroLLM-1.7B-Instruct.Q4_K_M.gguf",
        size_mb: 997,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "smollm2-1.7b",
        short_aliases: &["smollm-1.7b"],
        category: "chat",
        display_name: "HuggingFace SmolLM2-1.7B-Instruct (1.7B, Q4_K_M)",
        filename: "SmolLM2-1.7B-Instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/SmolLM2-1.7B-Instruct-GGUF/resolve/main/SmolLM2-1.7B-Instruct-Q4_K_M.gguf",
        size_mb: 1007,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: false,
        browser_ready: false,
    },
    ModelPreset {
        alias: "falcon3-1b",
        short_aliases: &["falcon3", "falcon-1b"],
        category: "chat",
        display_name: "TII Falcon3-1B-Instruct (1.67B, Q4_K_M, Llama arch)",
        filename: "Falcon3-1B-Instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Falcon3-1B-Instruct-GGUF/resolve/main/Falcon3-1B-Instruct-Q4_K_M.gguf",
        size_mb: 1008,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "qwen2.5-1.5b",
        short_aliases: &["qwen-1.5b"],
        category: "chat",
        display_name: "Alibaba Qwen2.5-1.5B-Instruct (1.5B, Q4_K_M)",
        filename: "qwen2.5-1.5b-instruct-q4_k_m.gguf",
        url: "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf",
        size_mb: 1066,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "internlm2.5-1.8b",
        short_aliases: &["internlm2", "internlm-1.8b"],
        category: "chat",
        display_name: "Shanghai AI Lab InternLM2.5-1.8B-Chat (1.8B, Q4_K_M)",
        filename: "internlm2_5-1_8b-chat-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/internlm2_5-1_8b-chat-GGUF/resolve/main/internlm2_5-1_8b-chat-Q4_K_M.gguf",
        size_mb: 1118,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "salamandra-2b",
        short_aliases: &["salamandra"],
        category: "chat",
        display_name: "BSC Salamandra-2B-Instruct (2.2B, Q4_K_M, 35 EU Langs)",
        filename: "salamandra-2b-instruct.Q4_K_M.gguf",
        url: "https://huggingface.co/mradermacher/salamandra-2b-instruct-GGUF/resolve/main/salamandra-2b-instruct.Q4_K_M.gguf",
        size_mb: 1436,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "exaone-3.5-2.4b",
        short_aliases: &["exaone", "exaone-2.4b"],
        category: "chat",
        display_name: "LG AI Research EXAONE-3.5-2.4B-Instruct (2.4B, Q4_K_M)",
        filename: "EXAONE-3.5-2.4B-Instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/EXAONE-3.5-2.4B-Instruct-GGUF/resolve/main/EXAONE-3.5-2.4B-Instruct-Q4_K_M.gguf",
        size_mb: 1569,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "smollm3-3b",
        short_aliases: &["smollm3"],
        category: "chat",
        display_name: "HuggingFace SmolLM3-3B (3.0B, Q4_K_M, NoPE Dual-Mode)",
        filename: "HuggingFaceTB_SmolLM3-3B-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/HuggingFaceTB_SmolLM3-3B-GGUF/resolve/main/HuggingFaceTB_SmolLM3-3B-Q4_K_M.gguf",
        size_mb: 1827,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "dolphin-3.0-3b",
        short_aliases: &["dolphin-3b", "dolphin"],
        category: "chat",
        display_name: "Dolphin 3.0 Llama-3.2-3B (3.2B, Q4_K_M, Uncensored)",
        filename: "Dolphin3.0-Llama3.2-3B-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Dolphin3.0-Llama3.2-3B-GGUF/resolve/main/Dolphin3.0-Llama3.2-3B-Q4_K_M.gguf",
        size_mb: 1926,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    // --- Reasoning & Math Specialists ---
    ModelPreset {
        alias: "qwen2.5-math-1.5b",
        short_aliases: &["math-1.5b", "qwen-math"],
        category: "reasoning",
        display_name: "Alibaba Qwen2.5-Math-1.5B-Instruct (1.5B, Q4_K_M, Math)",
        filename: "Qwen2.5-Math-1.5B-Instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Qwen2.5-Math-1.5B-Instruct-GGUF/resolve/main/Qwen2.5-Math-1.5B-Instruct-Q4_K_M.gguf",
        size_mb: 940,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "deepseek-r1-1.5b",
        short_aliases: &["deepseek-r1", "deepseek", "r1-1.5b"],
        category: "reasoning",
        display_name: "DeepSeek-R1-Distill-Qwen-1.5B (1.5B, Q4_K_M, CoT)",
        filename: "DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF/resolve/main/DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf",
        size_mb: 1066,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "deepscaler-1.5b",
        short_aliases: &["deepscaler"],
        category: "reasoning",
        display_name: "Agentica DeepScaleR-1.5B-Preview (1.5B, Q4_K_M, AIME RL)",
        filename: "agentica-org_DeepScaleR-1.5B-Preview-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/agentica-org_DeepScaleR-1.5B-Preview-GGUF/resolve/main/agentica-org_DeepScaleR-1.5B-Preview-Q4_K_M.gguf",
        size_mb: 1066,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "qwen3-1.7b",
        short_aliases: &["qwen3-1.7"],
        category: "reasoning",
        display_name: "Alibaba Qwen3-1.7B (1.7B, Q4_K_M, Thinking + QK-Norm)",
        filename: "Qwen_Qwen3-1.7B-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Qwen_Qwen3-1.7B-GGUF/resolve/main/Qwen_Qwen3-1.7B-Q4_K_M.gguf",
        size_mb: 1223,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "exaone-deep-2.4b",
        short_aliases: &["exaone-deep"],
        category: "reasoning",
        display_name: "LG AI Research EXAONE-Deep-2.4B (2.4B, Q4_K_M, CoT)",
        filename: "LGAI-EXAONE_EXAONE-Deep-2.4B-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/LGAI-EXAONE_EXAONE-Deep-2.4B-GGUF/resolve/main/LGAI-EXAONE_EXAONE-Deep-2.4B-Q4_K_M.gguf",
        size_mb: 1428,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "phi-4-mini-reasoning",
        short_aliases: &["phi4-reasoning", "phi-4-reasoning"],
        category: "reasoning",
        display_name: "Microsoft Phi-4-Mini-Reasoning (3.8B, Q4_K_M, Math CoT)",
        filename: "microsoft_Phi-4-mini-reasoning-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/microsoft_Phi-4-mini-reasoning-GGUF/resolve/main/microsoft_Phi-4-mini-reasoning-Q4_K_M.gguf",
        size_mb: 2376,
        quant_summary: "Q4_K+Q5_K+Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "qwen3-4b",
        short_aliases: &["qwen3-4"],
        category: "reasoning",
        display_name: "Alibaba Qwen3-4B (4.0B, Q4_K_M, Thinking + QK-Norm)",
        filename: "Qwen_Qwen3-4B-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Qwen_Qwen3-4B-GGUF/resolve/main/Qwen_Qwen3-4B-Q4_K_M.gguf",
        size_mb: 2382,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "deepseek-r1-7b",
        short_aliases: &["r1-7b"],
        category: "reasoning",
        display_name: "DeepSeek-R1-Distill-Qwen-7B (7.6B, Q4_K_M, CoT)",
        filename: "DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF/resolve/main/DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf",
        size_mb: 4466,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "openthinker-7b",
        short_aliases: &["openthinker"],
        category: "reasoning",
        display_name: "OpenThoughts OpenThinker-7B (7.6B, Q4_K_M, Reasoning)",
        filename: "OpenThinker-7B-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/OpenThinker-7B-GGUF/resolve/main/OpenThinker-7B-Q4_K_M.gguf",
        size_mb: 4466,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "qwen2.5-math-7b",
        short_aliases: &["math-7b"],
        category: "reasoning",
        display_name: "Alibaba Qwen2.5-Math-7B-Instruct (7.6B, Q4_K_M, Math)",
        filename: "Qwen2.5-Math-7B-Instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Qwen2.5-Math-7B-Instruct-GGUF/resolve/main/Qwen2.5-Math-7B-Instruct-Q4_K_M.gguf",
        size_mb: 4466,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "deepseek-r1-8b",
        short_aliases: &["r1-8b", "r1-llama-8b"],
        category: "reasoning",
        display_name: "DeepSeek-R1-Distill-Llama-8B (8.0B, Q4_K_M, CoT)",
        filename: "DeepSeek-R1-Distill-Llama-8B-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/DeepSeek-R1-Distill-Llama-8B-GGUF/resolve/main/DeepSeek-R1-Distill-Llama-8B-Q4_K_M.gguf",
        size_mb: 4693,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "deepseek-r1-0528-8b",
        short_aliases: &["r1-0528", "r1-qwen3-8b"],
        category: "reasoning",
        display_name: "DeepSeek-R1-0528-Qwen3-8B (8.2B, Q4_K_M, Qwen3 CoT)",
        filename: "DeepSeek-R1-0528-Qwen3-8B-Q4_K_M.gguf",
        url: "https://huggingface.co/unsloth/DeepSeek-R1-0528-Qwen3-8B-GGUF/resolve/main/DeepSeek-R1-0528-Qwen3-8B-Q4_K_M.gguf",
        size_mb: 4795,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "deepseek-r1-14b",
        short_aliases: &["r1-14b"],
        category: "reasoning",
        display_name: "DeepSeek-R1-Distill-Qwen-14B (14.8B, Q4_K_M, CoT)",
        filename: "DeepSeek-R1-Distill-Qwen-14B-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/DeepSeek-R1-Distill-Qwen-14B-GGUF/resolve/main/DeepSeek-R1-Distill-Qwen-14B-Q4_K_M.gguf",
        size_mb: 8572,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "deepseek-r1-32b",
        short_aliases: &["r1-32b"],
        category: "reasoning",
        display_name: "DeepSeek-R1-Distill-Qwen-32B (32.8B, Q4_K_M, CoT)",
        filename: "DeepSeek-R1-Distill-Qwen-32B-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/DeepSeek-R1-Distill-Qwen-32B-GGUF/resolve/main/DeepSeek-R1-Distill-Qwen-32B-Q4_K_M.gguf",
        size_mb: 18932,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    // --- Coding Specialists ---
    ModelPreset {
        alias: "deepseek-coder-1.3b",
        short_aliases: &["ds-coder-1.3b"],
        category: "coding",
        display_name: "DeepSeek-Coder-1.3B-Instruct (1.3B, Q4_K_M, Code)",
        filename: "deepseek-coder-1.3b-instruct.Q4_K_M.gguf",
        url: "https://huggingface.co/TheBloke/deepseek-coder-1.3b-instruct-GGUF/resolve/main/deepseek-coder-1.3b-instruct.Q4_K_M.gguf",
        size_mb: 833,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: false,
        browser_ready: false,
    },
    ModelPreset {
        alias: "qwen2.5-coder-1.5b",
        short_aliases: &["coder-1.5b", "coder"],
        category: "coding",
        display_name: "Alibaba Qwen2.5-Coder-1.5B-Instruct (1.5B, Q4_K_M, Code)",
        filename: "qwen2.5-coder-1.5b-instruct-q4_k_m.gguf",
        url: "https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF/resolve/main/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf",
        size_mb: 1066,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "deepcoder-1.5b",
        short_aliases: &["deepcoder"],
        category: "coding",
        display_name: "Agentica DeepCoder-1.5B-Preview (1.5B, Q4_K_M, RL Code)",
        filename: "agentica-org_DeepCoder-1.5B-Preview-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/agentica-org_DeepCoder-1.5B-Preview-GGUF/resolve/main/agentica-org_DeepCoder-1.5B-Preview-Q4_K_M.gguf",
        size_mb: 1066,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "qwen2.5-coder-3b",
        short_aliases: &["coder-3b"],
        category: "coding",
        display_name: "Alibaba Qwen2.5-Coder-3B-Instruct (3.1B, Q4_K_M, Code)",
        filename: "qwen2.5-coder-3b-instruct-q4_k_m.gguf",
        url: "https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct-GGUF/resolve/main/qwen2.5-coder-3b-instruct-q4_k_m.gguf",
        size_mb: 2007,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "codellama-7b",
        short_aliases: &["codellama"],
        category: "coding",
        display_name: "Meta CodeLlama-7B-Instruct (6.7B, Q4_K_M, Code)",
        filename: "codellama-7b-instruct.Q4_K_M.gguf",
        url: "https://huggingface.co/TheBloke/CodeLlama-7B-Instruct-GGUF/resolve/main/codellama-7b-instruct.Q4_K_M.gguf",
        size_mb: 3892,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "deepseek-coder-6.7b",
        short_aliases: &["ds-coder-6.7b"],
        category: "coding",
        display_name: "DeepSeek-Coder-6.7B-Instruct (6.7B, Q4_K_M, Code)",
        filename: "deepseek-coder-6.7b-instruct.Q4_K_M.gguf",
        url: "https://huggingface.co/TheBloke/deepseek-coder-6.7B-instruct-GGUF/resolve/main/deepseek-coder-6.7b-instruct.Q4_K_M.gguf",
        size_mb: 3894,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "qwen2.5-coder-7b",
        short_aliases: &["coder-7b"],
        category: "coding",
        display_name: "Alibaba Qwen2.5-Coder-7B-Instruct (7.6B, Q4_K_M, Code)",
        filename: "qwen2.5-coder-7b-instruct-q4_k_m.gguf",
        url: "https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/qwen2.5-coder-7b-instruct-q4_k_m.gguf",
        size_mb: 4466,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "qwen2.5-coder-14b",
        short_aliases: &["coder-14b"],
        category: "coding",
        display_name: "Alibaba Qwen2.5-Coder-14B-Instruct (14.8B, Q4_K_M, Code)",
        filename: "Qwen2.5-Coder-14B-Instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Qwen2.5-Coder-14B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-14B-Instruct-Q4_K_M.gguf",
        size_mb: 8572,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "qwen2.5-coder-32b",
        short_aliases: &["coder-32b"],
        category: "coding",
        display_name: "Alibaba Qwen2.5-Coder-32B-Instruct (32.8B, Q4_K_M, Code)",
        filename: "Qwen2.5-Coder-32B-Instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Qwen2.5-Coder-32B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-32B-Instruct-Q4_K_M.gguf",
        size_mb: 18932,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    // --- Medical & Domain Specialists ---
    ModelPreset {
        alias: "medgemma-4b",
        short_aliases: &["medgemma"],
        category: "domain",
        display_name: "Google MedGemma-4B-IT (4.3B, Q4_K_M, Medical Gemma-3)",
        filename: "google_medgemma-4b-it-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/google_medgemma-4b-it-GGUF/resolve/main/google_medgemma-4b-it-Q4_K_M.gguf",
        size_mb: 2375,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "biomistral-7b",
        short_aliases: &["biomistral"],
        category: "domain",
        display_name: "BioMistral-7B (7.2B, Q4_K_M, Biomedical Mistral)",
        filename: "BioMistral-7B.Q4_K_M.gguf",
        url: "https://huggingface.co/MaziyarPanahi/BioMistral-7B-GGUF/resolve/main/BioMistral-7B.Q4_K_M.gguf",
        size_mb: 4166,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    // --- Mid / Pro & Flagship (2B – 14B) ---
    ModelPreset {
        alias: "granite-3.3-2b",
        short_aliases: &["granite", "granite-2b"],
        category: "pro",
        display_name: "IBM Granite-3.3-2B-Instruct (2.5B, Q4_K_M, Enterprise)",
        filename: "ibm-granite_granite-3.3-2b-instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/ibm-granite_granite-3.3-2b-instruct-GGUF/resolve/main/ibm-granite_granite-3.3-2b-instruct-Q4_K_M.gguf",
        size_mb: 1474,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "gemma-2-2b",
        short_aliases: &["gemma2-2b", "gemma2"],
        category: "pro",
        display_name: "Google Gemma-2-2B-IT (2.6B, Q4_K_M, GeGLU + Softcap)",
        filename: "gemma-2-2b-it-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/gemma-2-2b-it-GGUF/resolve/main/gemma-2-2b-it-Q4_K_M.gguf",
        size_mb: 1708,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "falcon3-3b",
        short_aliases: &["falcon-3b"],
        category: "pro",
        display_name: "TII Falcon3-3B-Instruct (3.2B, Q4_K_M)",
        filename: "Falcon3-3B-Instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Falcon3-3B-Instruct-GGUF/resolve/main/Falcon3-3B-Instruct-Q4_K_M.gguf",
        size_mb: 1913,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "llama-3.2-3b",
        short_aliases: &["llama3.2-3b", "llama-3b"],
        category: "pro",
        display_name: "Meta Llama-3.2-3B-Instruct (3.2B, Q4_K_M)",
        filename: "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        size_mb: 1926,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "hermes-3-3b",
        short_aliases: &["hermes-3b"],
        category: "pro",
        display_name: "NousResearch Hermes-3-Llama-3.2-3B (3.2B, Q4_K_M, Agentic)",
        filename: "Hermes-3-Llama-3.2-3B-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Hermes-3-Llama-3.2-3B-GGUF/resolve/main/Hermes-3-Llama-3.2-3B-Q4_K_M.gguf",
        size_mb: 1926,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "qwen2.5-3b",
        short_aliases: &["qwen-3b"],
        category: "pro",
        display_name: "Alibaba Qwen2.5-3B-Instruct (3.1B, Q4_K_M)",
        filename: "qwen2.5-3b-instruct-q4_k_m.gguf",
        url: "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf",
        size_mb: 2007,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "danube3-4b",
        short_aliases: &["h2o-danube3-4b"],
        category: "pro",
        display_name: "H2O.ai Danube3-4B-Chat (4.0B, Q4_K_M)",
        filename: "h2o-danube3-4b-chat-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/h2o-danube3-4b-chat-GGUF/resolve/main/h2o-danube3-4b-chat-Q4_K_M.gguf",
        size_mb: 2284,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "gemma-3-4b",
        short_aliases: &["gemma3-4b"],
        category: "pro",
        display_name: "Google Gemma-3-4B-IT (4.3B, Q4_K_M, GeGLU + QK-Norm)",
        filename: "google_gemma-3-4b-it-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/google_gemma-3-4b-it-GGUF/resolve/main/google_gemma-3-4b-it-Q4_K_M.gguf",
        size_mb: 2374,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "phi-4-mini",
        short_aliases: &["phi4", "phi-4"],
        category: "pro",
        display_name: "Microsoft Phi-4-Mini-Instruct (3.8B, Q4_K_M, Partial RoPE)",
        filename: "microsoft_Phi-4-mini-instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/microsoft_Phi-4-mini-instruct-GGUF/resolve/main/microsoft_Phi-4-mini-instruct-Q4_K_M.gguf",
        size_mb: 2376,
        quant_summary: "Q4_K+Q5_K+Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "phi-3.5-mini",
        short_aliases: &["phi3.5", "phi3", "phi"],
        category: "pro",
        display_name: "Microsoft Phi-3.5-Mini-Instruct (3.8B, Q4_K_M, Fused QKV)",
        filename: "Phi-3.5-mini-instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Phi-3.5-mini-instruct-GGUF/resolve/main/Phi-3.5-mini-instruct-Q4_K_M.gguf",
        size_mb: 2393,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "yi-1.5-6b",
        short_aliases: &["yi-6b", "yi"],
        category: "pro",
        display_name: "01.AI Yi-1.5-6B-Chat (6.0B, Q4_K_M)",
        filename: "Yi-1.5-6B-Chat-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Yi-1.5-6B-Chat-GGUF/resolve/main/Yi-1.5-6B-Chat-Q4_K_M.gguf",
        size_mb: 3504,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "mistral-7b",
        short_aliases: &["mistral", "mistral-v0.3"],
        category: "pro",
        display_name: "Mistral-7B-Instruct-v0.3 (7.2B, Q4_K_M)",
        filename: "Mistral-7B-Instruct-v0.3-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Mistral-7B-Instruct-v0.3-GGUF/resolve/main/Mistral-7B-Instruct-v0.3-Q4_K_M.gguf",
        size_mb: 4170,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "olmo-2-7b",
        short_aliases: &["olmo2-7b"],
        category: "pro",
        display_name: "AllenAI OLMo-2-1124-7B-Instruct (7.3B, Q4_K_M, Post-Norm)",
        filename: "OLMo-2-1124-7B-Instruct.Q4_K_M.gguf",
        url: "https://huggingface.co/mradermacher/OLMo-2-1124-7B-Instruct-GGUF/resolve/main/OLMo-2-1124-7B-Instruct.Q4_K_M.gguf",
        size_mb: 4265,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "falcon3-7b",
        short_aliases: &["falcon-7b"],
        category: "pro",
        display_name: "TII Falcon3-7B-Instruct (7.5B, Q4_K_M)",
        filename: "Falcon3-7B-Instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Falcon3-7B-Instruct-GGUF/resolve/main/Falcon3-7B-Instruct-Q4_K_M.gguf",
        size_mb: 4358,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "qwen2.5-7b",
        short_aliases: &["qwen-7b"],
        category: "pro",
        display_name: "Alibaba Qwen2.5-7B-Instruct (7.6B, Q4_K_M)",
        filename: "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        size_mb: 4466,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "internlm2.5-7b",
        short_aliases: &["internlm-7b"],
        category: "pro",
        display_name: "Shanghai AI Lab InternLM2.5-7B-Chat (7.7B, Q4_K_M)",
        filename: "internlm2_5-7b-chat-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/internlm2_5-7b-chat-GGUF/resolve/main/internlm2_5-7b-chat-Q4_K_M.gguf",
        size_mb: 4494,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "exaone-3.5-7.8b",
        short_aliases: &["exaone-7.8b"],
        category: "pro",
        display_name: "LG AI Research EXAONE-3.5-7.8B-Instruct (7.8B, Q4_K_M)",
        filename: "EXAONE-3.5-7.8B-Instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/EXAONE-3.5-7.8B-Instruct-GGUF/resolve/main/EXAONE-3.5-7.8B-Instruct-Q4_K_M.gguf",
        size_mb: 4550,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "ministral-8b",
        short_aliases: &["ministral"],
        category: "pro",
        display_name: "Mistral AI Ministral-8B-Instruct-2410 (8.0B, Q4_K_M)",
        filename: "Ministral-8B-Instruct-2410-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Ministral-8B-Instruct-2410-GGUF/resolve/main/Ministral-8B-Instruct-2410-Q4_K_M.gguf",
        size_mb: 4684,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "llama-3.1-8b",
        short_aliases: &["llama3.1", "llama-8b"],
        category: "pro",
        display_name: "Meta Llama-3.1-8B-Instruct (8.0B, Q4_K_M)",
        filename: "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/main/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
        size_mb: 4693,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "dolphin-3.0-8b",
        short_aliases: &["dolphin-8b"],
        category: "pro",
        display_name: "Dolphin 3.0 Llama-3.1-8B (8.0B, Q4_K_M, Uncensored)",
        filename: "Dolphin3.0-Llama3.1-8B-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Dolphin3.0-Llama3.1-8B-GGUF/resolve/main/Dolphin3.0-Llama3.1-8B-Q4_K_M.gguf",
        size_mb: 4693,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "hermes-3-8b",
        short_aliases: &["hermes", "hermes-8b"],
        category: "pro",
        display_name: "NousResearch Hermes-3-Llama-3.1-8B (8.0B, Q4_K_M, Agentic)",
        filename: "Hermes-3-Llama-3.1-8B-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Hermes-3-Llama-3.1-8B-GGUF/resolve/main/Hermes-3-Llama-3.1-8B-Q4_K_M.gguf",
        size_mb: 4693,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "nemotron-nano-8b",
        short_aliases: &["nemotron", "nemotron-8b"],
        category: "pro",
        display_name: "NVIDIA Llama-3.1-Nemotron-Nano-8B-v1 (8.0B, Q4_K_M)",
        filename: "nvidia_Llama-3.1-Nemotron-Nano-8B-v1-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/nvidia_Llama-3.1-Nemotron-Nano-8B-v1-GGUF/resolve/main/nvidia_Llama-3.1-Nemotron-Nano-8B-v1-Q4_K_M.gguf",
        size_mb: 4693,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "granite-3.3-8b",
        short_aliases: &["granite-8b"],
        category: "pro",
        display_name: "IBM Granite-3.3-8B-Instruct (8.2B, Q4_K_M, Enterprise)",
        filename: "ibm-granite_granite-3.3-8b-instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/ibm-granite_granite-3.3-8b-instruct-GGUF/resolve/main/ibm-granite_granite-3.3-8b-instruct-Q4_K_M.gguf",
        size_mb: 4714,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "qwen3-8b",
        short_aliases: &["qwen3-8"],
        category: "pro",
        display_name: "Alibaba Qwen3-8B (8.2B, Q4_K_M, Thinking + QK-Norm)",
        filename: "Qwen_Qwen3-8B-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Qwen_Qwen3-8B-GGUF/resolve/main/Qwen_Qwen3-8B-Q4_K_M.gguf",
        size_mb: 4795,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "yi-1.5-9b",
        short_aliases: &["yi-9b"],
        category: "pro",
        display_name: "01.AI Yi-1.5-9B-Chat (8.8B, Q4_K_M)",
        filename: "Yi-1.5-9B-Chat-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Yi-1.5-9B-Chat-GGUF/resolve/main/Yi-1.5-9B-Chat-Q4_K_M.gguf",
        size_mb: 5082,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "gemma-2-9b",
        short_aliases: &["gemma2-9b"],
        category: "pro",
        display_name: "Google Gemma-2-9B-IT (9.2B, Q4_K_M, GeGLU + Softcap)",
        filename: "gemma-2-9b-it-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/gemma-2-9b-it-GGUF/resolve/main/gemma-2-9b-it-Q4_K_M.gguf",
        size_mb: 5494,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "gemma-3-12b",
        short_aliases: &["gemma3-12b"],
        category: "pro",
        display_name: "Google Gemma-3-12B-IT (12.2B, Q4_K_M, GeGLU + QK-Norm)",
        filename: "google_gemma-3-12b-it-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/google_gemma-3-12b-it-GGUF/resolve/main/google_gemma-3-12b-it-Q4_K_M.gguf",
        size_mb: 6962,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "mistral-nemo-12b",
        short_aliases: &["mistral-nemo", "nemo-12b"],
        category: "pro",
        display_name: "Mistral x NVIDIA Mistral-Nemo-12B (12.2B, Q4_K_M)",
        filename: "Mistral-Nemo-Instruct-2407-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Mistral-Nemo-Instruct-2407-GGUF/resolve/main/Mistral-Nemo-Instruct-2407-Q4_K_M.gguf",
        size_mb: 7131,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "qwen2.5-14b",
        short_aliases: &["qwen-14b"],
        category: "pro",
        display_name: "Alibaba Qwen2.5-14B-Instruct (14.8B, Q4_K_M)",
        filename: "Qwen2.5-14B-Instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Qwen2.5-14B-Instruct-GGUF/resolve/main/Qwen2.5-14B-Instruct-Q4_K_M.gguf",
        size_mb: 8572,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "qwen3-14b",
        short_aliases: &["qwen3-14"],
        category: "pro",
        display_name: "Alibaba Qwen3-14B (14.8B, Q4_K_M, Thinking + QK-Norm)",
        filename: "Qwen_Qwen3-14B-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Qwen_Qwen3-14B-GGUF/resolve/main/Qwen_Qwen3-14B-Q4_K_M.gguf",
        size_mb: 8585,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "phi-4-14b",
        short_aliases: &["phi4-14b", "phi-14b"],
        category: "pro",
        display_name: "Microsoft Phi-4 (14.7B, Q4_K_M, Flagship Reasoning)",
        filename: "phi-4-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/phi-4-GGUF/resolve/main/phi-4-Q4_K_M.gguf",
        size_mb: 8634,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "solar-10.7b",
        short_aliases: &["solar"],
        category: "pro",
        display_name: "Upstage SOLAR-10.7B-Instruct (10.7B, Q4_K_M)",
        filename: "solar-10.7b-instruct-v1.0.Q4_K_M.gguf",
        url: "https://huggingface.co/TheBloke/SOLAR-10.7B-Instruct-v1.0-GGUF/resolve/main/solar-10.7b-instruct-v1.0.Q4_K_M.gguf",
        size_mb: 6162,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "mistral-small-24b",
        short_aliases: &["mistral-small", "mistral-24b"],
        category: "pro",
        display_name: "Mistral-Small-24B-Instruct-2501 (24B, Q4_K_M)",
        filename: "Mistral-Small-24B-Instruct-2501-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Mistral-Small-24B-Instruct-2501-GGUF/resolve/main/Mistral-Small-24B-Instruct-2501-Q4_K_M.gguf",
        size_mb: 13670,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "gemma-3-27b",
        short_aliases: &["gemma3-27b"],
        category: "pro",
        display_name: "Google Gemma-3-27B-IT (27.4B, Q4_K_M, Flagship)",
        filename: "google_gemma-3-27b-it-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/google_gemma-3-27b-it-GGUF/resolve/main/google_gemma-3-27b-it-Q4_K_M.gguf",
        size_mb: 15780,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "qwen3-32b",
        short_aliases: &["qwen3-32"],
        category: "pro",
        display_name: "Alibaba Qwen3-32B (32.8B, Q4_K_M, Flagship Thinking)",
        filename: "Qwen_Qwen3-32B-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Qwen_Qwen3-32B-GGUF/resolve/main/Qwen_Qwen3-32B-Q4_K_M.gguf",
        size_mb: 18847,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
        browser_ready: false,
    },
    ModelPreset {
        alias: "smolvlm-256m",
        short_aliases: &["smolvlm", "vlm-256m"],
        category: "vision",
        display_name: "HuggingFace SmolVLM-256M-Instruct (Vision VLM, Q8_0 + mmproj)",
        filename: "SmolVLM-256M-Instruct-Q8_0.gguf",
        url: "https://huggingface.co/ggml-org/SmolVLM-256M-Instruct-GGUF/resolve/main/SmolVLM-256M-Instruct-Q8_0.gguf",
        size_mb: 167,
        quant_summary: "Q8_0 + SigLIP",
        recommend_q8_head: false,
        browser_ready: true,
    },
    ModelPreset {
        alias: "smolvlm-500m",
        short_aliases: &["vlm-500m"],
        category: "vision",
        display_name: "HuggingFace SmolVLM-500M-Instruct (Vision VLM, Q8_0 + mmproj)",
        filename: "SmolVLM-500M-Instruct-Q8_0.gguf",
        url: "https://huggingface.co/ggml-org/SmolVLM-500M-Instruct-GGUF/resolve/main/SmolVLM-500M-Instruct-Q8_0.gguf",
        size_mb: 417,
        quant_summary: "Q8_0 + SigLIP",
        recommend_q8_head: false,
        browser_ready: true,
    },
];

/// Paired HuggingFace `mmproj` GGUF spec for built-in multimodal Vision presets.
pub fn mmproj_spec_for_preset(alias: &str) -> Option<&'static str> {
    match alias.trim().to_ascii_lowercase().as_str() {
        "smolvlm-256m" | "smolvlm" | "vlm-256m" => {
            Some("hf:ggml-org/SmolVLM-256M-Instruct-GGUF:mmproj-SmolVLM-256M-Instruct-Q8_0.gguf")
        }
        "smolvlm-500m" | "vlm-500m" => {
            Some("hf:ggml-org/SmolVLM-500M-Instruct-GGUF:mmproj-SmolVLM-500M-Instruct-Q8_0.gguf")
        }
        "gemma-3-4b" | "gemma3-4b" => {
            Some("hf:ggml-org/gemma-3-4b-it-GGUF:mmproj-model-f16.gguf")
        }
        _ => None,
    }
}

/// Look up a built-in model preset by canonical alias or short alias (case-insensitive).
pub fn find_preset(name: &str) -> Option<&'static ModelPreset> {
    let q = name.trim().to_ascii_lowercase();
    for p in PRESETS {
        if p.alias == q || p.short_aliases.iter().any(|&a| a == q) {
            return Some(p);
        }
    }
    None
}

/// Parse a direct HuggingFace shorthand (`hf:owner/repo:file.gguf`) or HTTPS `.gguf` URL
/// into `(download_url, safe_local_filename)`.
pub fn parse_hf_spec(spec: &str) -> Option<(String, String)> {
    let s = spec.trim();
    if let Some(rest) = s.strip_prefix("hf:").or_else(|| s.strip_prefix("HF:")) {
        let (repo, file) = rest.split_once(':')?;
        let repo = repo.trim().trim_matches('/');
        let file = file.trim().trim_start_matches('/');
        if repo.is_empty() || !repo.contains('/') || file.is_empty() {
            return None;
        }
        let url = format!("https://huggingface.co/{repo}/resolve/main/{file}");
        let fname = file.rsplit('/').next().unwrap_or(file).to_string();
        return Some((url, sanitize_filename(&fname)));
    }
    if s.starts_with("https://") || s.starts_with("http://") {
        let no_query = s.split('?').next().unwrap_or(s);
        let fname = no_query.rsplit('/').next().unwrap_or("model.gguf");
        if fname.is_empty() {
            return None;
        }
        return Some((s.to_string(), sanitize_filename(fname)));
    }
    None
}

fn sanitize_filename(name: &str) -> String {
    let clean: String = name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_') { c } else { '_' })
        .collect();
    if clean.is_empty() {
        "model.gguf".to_string()
    } else if clean.ends_with(".gguf") {
        clean
    } else {
        format!("{clean}.gguf")
    }
}

/// Persistent model cache directory (`BITNET_TRYTE_CACHE` env var, else `~/.cache/bitnet-tryte/models`).
pub fn cache_dir() -> PathBuf {
    if let Ok(custom) = env::var("BITNET_TRYTE_CACHE") {
        if !custom.trim().is_empty() {
            return PathBuf::from(custom);
        }
    }
    if let Ok(home) = env::var("HOME") {
        return PathBuf::from(home).join(".cache").join("bitnet-tryte").join("models");
    }
    if let Ok(profile) = env::var("USERPROFILE") {
        return PathBuf::from(profile).join(".cache").join("bitnet-tryte").join("models");
    }
    if let Ok(local) = env::var("LOCALAPPDATA") {
        return PathBuf::from(local).join("bitnet-tryte").join("models");
    }
    PathBuf::from("models")
}

/// Check if a preset is already available locally in `./models/<filename>` or the user cache dir.
pub fn find_local_preset(p: &ModelPreset) -> Option<PathBuf> {
    let cwd_local = PathBuf::from("models").join(p.filename);
    if cwd_local.is_file() {
        return Some(cwd_local);
    }
    let cached = cache_dir().join(p.filename);
    if cached.is_file() {
        return Some(cached);
    }
    None
}

fn download_with_curl(url: &str, filename: &str, label: &str, size_hint_mb: Option<usize>) -> io::Result<PathBuf> {
    let dir = cache_dir();
    fs::create_dir_all(&dir)?;
    let final_path = dir.join(filename);
    if final_path.is_file() {
        println!("Already cached at {}", final_path.display());
        return Ok(final_path);
    }
    let part_path = dir.join(format!("{filename}.part"));
    if let Some(mb) = size_hint_mb {
        println!("Pulling {label} (~{mb} MB)...");
    } else {
        println!("Pulling {label}...");
    }
    println!("  From : {url}");
    println!("  To   : {}", final_path.display());

    let curl_bin = if cfg!(windows) { "curl.exe" } else { "curl" };
    let status = Command::new(curl_bin)
        .args(["-L", "--fail", "--progress-bar", "-C", "-", "-o"])
        .arg(&part_path)
        .arg(url)
        .status()
        .map_err(|e| {
            io::Error::new(
                e.kind(),
                format!("failed to invoke system '{curl_bin}' (install curl or download manually): {e}"),
            )
        })?;
    if !status.success() {
        return Err(io::Error::new(
            io::ErrorKind::Other,
            format!("{curl_bin} exited with status {status}"),
        ));
    }
    fs::rename(&part_path, &final_path)?;
    let sz_mb = fs::metadata(&final_path)?.len() as f64 / (1024.0 * 1024.0);
    println!("Saved {label} ({sz_mb:.1} MB) -> {}", final_path.display());
    Ok(final_path)
}

/// Download any auxiliary model asset (e.g., Whisper GGML weights) into the local cache via `curl`.
pub fn download_cached_asset(
    url: &str,
    filename: &str,
    label: &str,
    size_hint_mb: Option<usize>,
) -> io::Result<PathBuf> {
    download_with_curl(url, filename, label, size_hint_mb)
}

/// Download a built-in preset OR direct `hf:owner/repo:file.gguf` / HTTPS URL atomically via `curl`.
pub fn pull_preset(alias_or_hf: &str) -> io::Result<PathBuf> {
    if let Some(preset) = find_preset(alias_or_hf) {
        if let Some(existing) = find_local_preset(preset) {
            println!("Preset '{}' already cached at {}", preset.alias, existing.display());
            return Ok(existing);
        }
        return download_with_curl(preset.url, preset.filename, preset.display_name, Some(preset.size_mb));
    }
    if let Some((url, fname)) = parse_hf_spec(alias_or_hf) {
        return download_with_curl(&url, &fname, &fname, None);
    }
    let names: Vec<&str> = PRESETS.iter().map(|p| p.alias).collect();
    Err(io::Error::new(
        io::ErrorKind::NotFound,
        format!(
            "unknown model preset '{alias_or_hf}'. Use one of {} presets ({}) or `hf:<owner>/<repo>:<file.gguf>`",
            names.len(),
            names.join(", ")
        ),
    ))
}

/// Resolve a CLI model argument (existing `.gguf` file, preset alias, `hf:owner/repo:file.gguf`, or HTTPS URL).
/// When `auto_pull` is `true`, missing presets or HF URLs are downloaded automatically.
pub fn resolve_model_arg(arg: &str, auto_pull: bool) -> io::Result<(PathBuf, Option<&'static ModelPreset>)> {
    let as_path = Path::new(arg);
    if as_path.is_file() {
        return Ok((as_path.to_path_buf(), None));
    }
    if let Some(preset) = find_preset(arg) {
        if let Some(local) = find_local_preset(preset) {
            return Ok((local, Some(preset)));
        }
        if auto_pull {
            let downloaded = pull_preset(preset.alias)?;
            return Ok((downloaded, Some(preset)));
        }
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!(
                "preset '{}' is not downloaded yet. Run `bitnet-tryte pull {}` or `bitnet-tryte run {}`.",
                preset.alias, preset.alias, preset.alias
            ),
        ));
    }
    if let Some((url, fname)) = parse_hf_spec(arg) {
        let cached = cache_dir().join(&fname);
        if cached.is_file() {
            return Ok((cached, None));
        }
        if auto_pull {
            let downloaded = download_with_curl(&url, &fname, &fname, None)?;
            return Ok((downloaded, None));
        }
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("HuggingFace model '{fname}' not cached yet. Run `bitnet-tryte pull {arg}`."),
        ));
    }
    Err(io::Error::new(
        io::ErrorKind::NotFound,
        format!(
            "model not found: '{arg}' (run `bitnet-tryte models` to browse {} presets, or pass `hf:<owner>/<repo>:<file.gguf>`)",
            PRESETS.len()
        ),
    ))
}

/// Print the formatted preset catalog table showing categories and cached/local status.
pub fn print_presets_table() {
    print_presets_table_filtered(None);
}

pub fn print_presets_table_filtered(filter: Option<&str>) {
    let cache = cache_dir().display().to_string();
    let max_mb = PRESETS.iter().map(|p| p.size_mb).max().unwrap_or(4693) as f64;
    let filt = filter.map(|s| s.trim().to_ascii_lowercase()).filter(|s| !s.is_empty());

    let mut lines = Vec::new();
    let cached_cnt = PRESETS.iter().filter(|p| find_local_preset(p).is_some()).count();
    lines.push(format!(
        "{} {}  {} {}/{} cached",
        term::dim("Cache:"),
        term::cyan(&term::truncate_plain(&cache, 56)),
        term::dim("·"),
        cached_cnt,
        PRESETS.len()
    ));
    if let Some(f) = &filt {
        lines.push(format!("{} {}", term::dim("Filter:"), term::bold_amber(f)));
    }
    lines.push(String::new());
    lines.push(format!(
        "  {} {} {} {} {}",
        term::bold(&format!("{:<22}", "Preset")),
        term::bold(&format!("{:<14}", "Quant")),
        term::bold(&format!("{:>14}", "Size")),
        term::bold(&format!("{:<9}", "Status")),
        term::bold("Model"),
    ));
    lines.push(term::dim(&format!("  {}", "─".repeat(86))));

    let mut global_idx = 0usize;
    let mut shown = 0usize;
    for &(cat_key, cat_title) in CATEGORIES {
        let mut cat_rows = Vec::new();
        for p in PRESETS.iter().filter(|p| p.category == cat_key) {
            global_idx += 1;
            if let Some(f) = &filt {
                let matches = p.alias.contains(f.as_str())
                    || p.category.contains(f.as_str())
                    || p.display_name.to_ascii_lowercase().contains(f.as_str())
                    || (f == "browser" && p.browser_ready)
                    || (f == "cached" && find_local_preset(p).is_some());
                if !matches {
                    continue;
                }
            }
            cat_rows.push((global_idx, p));
        }
        if cat_rows.is_empty() {
            continue;
        }
        lines.push(format!("  {}", term::bold_amber(&format!("▸ {cat_title}"))));
        for (idx, p) in cat_rows {
            shown += 1;
            let cached = find_local_preset(p).is_some();
            let status = if cached {
                term::bold_emerald("● LOCAL  ")
            } else if p.browser_ready {
                term::cyan("◎ web+hf ")
            } else {
                term::dim("○ hf     ")
            };
            let bar = term::bar_meter((p.size_mb as f64) / max_mb, 6);
            let name = term::truncate_plain(p.display_name, 22);
            lines.push(format!(
                "  {} {} {:>4} MB {} {} {}",
                term::bold_cyan(&format!("{:<24}", format!("{idx:>2}. {}", p.alias))),
                term::dim(&format!("{:<14}", term::truncate_plain(p.quant_summary, 14))),
                p.size_mb,
                bar,
                status,
                name,
            ));
        }
    }
    if shown == 0 {
        lines.push(term::amber("  No presets matched that filter. Try: browser | coding | reasoning | gemma | qwen | llama | phi"));
    }

    term::print_card(
        &format!(
            "{} {} ({} Verified HuggingFace GGUF Models)",
            term::bold_cyan("bitnet-tryte"),
            term::bold("Model Hub"),
            PRESETS.len()
        ),
        &lines,
    );
    println!();
    println!(
        "  {} {}",
        term::bold_emerald("Filter:     "),
        term::cyan("bitnet-tryte models browser") + &term::dim(" | ") + &term::cyan("coding") + &term::dim(" | ") + &term::cyan("reasoning") + &term::dim(" | ") + &term::cyan("gemma")
    );
    println!(
        "  {} {}",
        term::bold_emerald("Any HF URL: "),
        term::cyan("bitnet-tryte run hf:<owner>/<repo>:<file.gguf>")
    );
    println!(
        "  {} {}",
        term::bold_emerald("Blockchain: "),
        term::cyan("bitnet-tryte chain embed models.tchain gemma-3-270m")
    );
}

// ============================================================================
// Live HuggingFace Hub GGUF Search (`bitnet-tryte search <query>`, 0 Crates!)
// ============================================================================

#[derive(Debug, Clone)]
pub struct HfRepoHit {
    pub repo_id: String,
    pub downloads: u64,
    pub likes: u64,
}

#[derive(Debug, Clone)]
pub struct HfGgufFile {
    pub path: String,
    pub size_bytes: u64,
    pub supported_quant: bool,
}

fn url_encode_query(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 2);
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => out.push(b as char),
            b' ' => out.push_str("%20"),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

fn curl_get_text(url: &str) -> io::Result<String> {
    let curl_bin = if cfg!(windows) { "curl.exe" } else { "curl" };
    let out = Command::new(curl_bin)
        .args(["-sSL", "--fail", "--max-time", "15", url])
        .output()
        .map_err(|e| io::Error::new(e.kind(), format!("failed to invoke '{curl_bin}': {e}")))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(io::Error::new(
            io::ErrorKind::Other,
            format!("HuggingFace API request failed ({}): {}", out.status, stderr.trim()),
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

pub fn parse_hf_search_json(json_text: &str) -> io::Result<Vec<HfRepoHit>> {
    let val = parse_json(json_text).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let arr = val
        .as_array()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "expected JSON array from HF API"))?;
    let mut hits = Vec::new();
    for item in arr {
        let Some(repo_id) = item.get("id").and_then(|v| v.as_str()) else {
            continue;
        };
        if item.get("private").and_then(|v| v.as_bool()) == Some(true) {
            continue;
        }
        let downloads = item.get("downloads").and_then(|v| v.as_f64()).unwrap_or(0.0) as u64;
        let likes = item.get("likes").and_then(|v| v.as_f64()).unwrap_or(0.0) as u64;
        hits.push(HfRepoHit { repo_id: repo_id.to_string(), downloads, likes });
    }
    Ok(hits)
}

pub fn is_supported_gguf_filename(name: &str) -> bool {
    let u = name.to_ascii_uppercase();
    if !u.ends_with(".GGUF") || u.contains("MMPROJ") || u.contains("IMATRIX") {
        return false;
    }
    // Allow all supported standard, K-quant, ternary, and IQ4_NL formats; exclude unsupported IQ1/IQ2/IQ3/IQ4_XS
    !(u.contains("IQ1_") || u.contains("IQ2_") || u.contains("IQ3_") || u.contains("IQ4_XS"))
}

pub fn parse_hf_tree_gguf_json(json_text: &str) -> io::Result<Vec<HfGgufFile>> {
    let val = parse_json(json_text).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let arr = val
        .as_array()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "expected JSON array from HF tree API"))?;
    let mut files = Vec::new();
    for item in arr {
        let Some(path) = item.get("path").and_then(|v| v.as_str()) else {
            continue;
        };
        if !path.to_ascii_lowercase().ends_with(".gguf") || path.to_ascii_lowercase().contains("mmproj") {
            continue;
        }
        let size_bytes = item
            .get("lfs")
            .and_then(|l| l.get("size"))
            .and_then(|v| v.as_f64())
            .or_else(|| item.get("size").and_then(|v| v.as_f64()))
            .unwrap_or(0.0) as u64;
        files.push(HfGgufFile {
            supported_quant: is_supported_gguf_filename(path),
            path: path.to_string(),
            size_bytes,
        });
    }
    files.sort_by(|a, b| {
        b.supported_quant
            .cmp(&a.supported_quant)
            .then_with(|| a.size_bytes.cmp(&b.size_bytes))
    });
    Ok(files)
}

/// Query HuggingFace Hub for public GGUF model repositories sorted by downloads.
pub fn search_hf_gguf_repos(query: &str, limit: usize) -> io::Result<Vec<HfRepoHit>> {
    let q = url_encode_query(query.trim());
    let lim = limit.clamp(1, 20);
    let url = format!(
        "https://huggingface.co/api/models?search={q}&filter=gguf&sort=downloads&direction=-1&limit={lim}"
    );
    let body = curl_get_text(&url)?;
    parse_hf_search_json(&body)
}

/// List all `.gguf` files (and exact byte sizes) inside a HuggingFace repository's `main` branch.
pub fn list_hf_repo_gguf_files(repo_id: &str) -> io::Result<Vec<HfGgufFile>> {
    let url = format!("https://huggingface.co/api/models/{repo_id}/tree/main");
    let body = curl_get_text(&url)?;
    parse_hf_tree_gguf_json(&body)
}

/// List all cached `.gguf` files currently stored in `cache_dir()` and `./models/` with sizes.
pub fn list_cached_gguf_files() -> Vec<(String, PathBuf, u64)> {
    let mut out = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for dir in [PathBuf::from("models"), cache_dir()] {
        let Ok(rd) = fs::read_dir(&dir) else { continue };
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_file() && p.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("gguf")) {
                let name = p.file_name().unwrap_or_default().to_string_lossy().into_owned();
                if seen.insert(name.clone()) {
                    let sz = entry.metadata().map(|m| m.len()).unwrap_or(0);
                    out.push((name, p, sz));
                }
            }
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

/// Print live HuggingFace Hub search results + top supported `.gguf` files for top matches.
pub fn print_hf_search(query: &str, limit: usize) -> io::Result<Vec<(String, Vec<HfGgufFile>)>> {
    let hits = search_hf_gguf_repos(query, limit)?;
    let mut lines = Vec::new();
    let mut enriched = Vec::new();
    if hits.is_empty() {
        lines.push(term::amber(&format!("No public GGUF repositories found for '{query}'.")));
    } else {
        for (idx, h) in hits.iter().enumerate() {
            let files = if idx < 5 {
                list_hf_repo_gguf_files(&h.repo_id).unwrap_or_default()
            } else {
                Vec::new()
            };
            lines.push(format!(
                "  {} {}  {} {}  {} {}",
                term::bold_cyan(&format!("{:>2}.", idx + 1)),
                term::bold(&term::truncate_plain(&h.repo_id, 46)),
                term::dim("↓"),
                term::emerald(&format!("{:>8}", h.downloads)),
                term::dim("♥"),
                term::amber(&format!("{:<5}", h.likes)),
            ));
            let supported: Vec<&HfGgufFile> = files.iter().filter(|f| f.supported_quant).collect();
            for f in supported.iter().take(3) {
                let mb = f.size_bytes as f64 / 1_048_576.0;
                let tag = if mb <= 900.0 { term::cyan("web+cli") } else { term::dim("cli    ") };
                lines.push(format!(
                    "      {} {:>6.1} MB  {}  {}",
                    term::dim("└─"),
                    mb,
                    tag,
                    term::dim(&term::truncate_plain(&f.path, 52)),
                ));
            }
            if supported.len() > 3 {
                lines.push(term::dim(&format!("         ... +{} more supported .gguf files", supported.len() - 3)));
            }
            enriched.push((h.repo_id.clone(), files));
        }
    }
    term::print_card(
        &format!(
            "{} {} {}",
            term::bold_cyan("HuggingFace GGUF Search"),
            term::dim("· query:"),
            term::bold_amber(query)
        ),
        &lines,
    );
    if let Some((repo, files)) = enriched.first() {
        if let Some(best) = files.iter().find(|f| f.supported_quant && f.path.to_ascii_uppercase().contains("Q4_K_M"))
            .or_else(|| files.iter().find(|f| f.supported_quant))
        {
            println!();
            println!(
                "  {} {}",
                term::bold_emerald("Run directly :"),
                term::cyan(&format!("bitnet-tryte run hf:{repo}:{}", best.path))
            );
            println!(
                "  {} {}",
                term::bold_emerald("Embed .tchain:"),
                term::cyan(&format!("bitnet-tryte chain embed models.tchain hf:{repo}:{}", best.path))
            );
        }
    }
    Ok(enriched)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preset_lookup_canonical_and_short_aliases() {
        assert_eq!(PRESETS.len(), 105);
        // Ensure zero duplicate canonical aliases, short aliases, or local cache filenames!
        let mut seen_names = std::collections::HashSet::new();
        let mut seen_files = std::collections::HashSet::new();
        for p in PRESETS {
            assert!(seen_names.insert(p.alias), "duplicate canonical alias: {}", p.alias);
            assert!(seen_files.insert(p.filename), "duplicate cache filename: {}", p.filename);
            assert!(CATEGORIES.iter().any(|(c, _)| *c == p.category), "unknown category: {}", p.category);
            for &sa in p.short_aliases {
                assert!(seen_names.insert(sa), "duplicate short alias: {sa}");
            }
        }
        assert_eq!(find_preset("bitnet-2b").unwrap().filename, "ggml-model-i2_s.gguf");
        assert_eq!(find_preset("BITNET").unwrap().alias, "bitnet-2b");
        assert_eq!(find_preset("falcon-1.58").unwrap().alias, "falcon3-1b-1.58bit");
        assert_eq!(find_preset("olmo2").unwrap().alias, "olmo-2-1b");
        assert_eq!(find_preset("smollm3").unwrap().alias, "smollm3-3b");
        assert_eq!(find_preset("exaone").unwrap().alias, "exaone-3.5-2.4b");
        assert_eq!(find_preset("internlm2").unwrap().alias, "internlm2.5-1.8b");
        assert_eq!(find_preset("medgemma").unwrap().alias, "medgemma-4b");
        assert_eq!(find_preset("nemotron").unwrap().alias, "nemotron-nano-8b");
        assert_eq!(find_preset("phi-4-14b").unwrap().alias, "phi-4-14b");
        assert_eq!(find_preset("qwen3-browser").unwrap().alias, "qwen3-0.6b-q2k");
        assert_eq!(find_preset("gemma-3-270m").unwrap().browser_ready, true);
        assert_eq!(find_preset("danube3").unwrap().alias, "danube3-500m");
        assert_eq!(find_preset("deepseek").unwrap().alias, "deepseek-r1-1.5b");
        assert_eq!(find_preset("coder").unwrap().alias, "qwen2.5-coder-1.5b");
        assert_eq!(find_preset("granite").unwrap().alias, "granite-3.3-2b");
        assert_eq!(find_preset("phi4").unwrap().alias, "phi-4-mini");
        assert_eq!(find_preset("mistral").unwrap().alias, "mistral-7b");
        assert_eq!(find_preset("llama-3.2-1b").unwrap().alias, "llama-3.2-1b");
        assert_eq!(find_preset("qwen").unwrap().alias, "qwen2.5-0.5b");
        assert_eq!(find_preset("gemma").unwrap().alias, "gemma-3-1b");
        assert_eq!(find_preset("gemma2").unwrap().alias, "gemma-2-2b");
        assert_eq!(find_preset("qwen3").unwrap().alias, "qwen3-0.6b");
        assert_eq!(find_preset("phi3").unwrap().alias, "phi-3.5-mini");
        assert_eq!(find_preset("smolvlm").unwrap().alias, "smolvlm-256m");
        assert!(mmproj_spec_for_preset("smolvlm-256m").is_some());
        assert_eq!(find_preset("tiny").unwrap().alias, "smollm2-135m");
        assert!(find_preset("nonexistent-xyz").is_none());
        let (u, f) = parse_hf_spec("hf:bartowski/SmolLM2-360M-Instruct-GGUF:SmolLM2-360M-Instruct-Q4_K_M.gguf").unwrap();
        assert_eq!(u, "https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF/resolve/main/SmolLM2-360M-Instruct-Q4_K_M.gguf");
        assert_eq!(f, "SmolLM2-360M-Instruct-Q4_K_M.gguf");
        let parsed = parse_hf_search_json(r#"[{"id":"unsloth/gemma-3-270m-it-GGUF","downloads":79470,"likes":181,"private":false}]"#).unwrap();
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].repo_id, "unsloth/gemma-3-270m-it-GGUF");
        assert_eq!(parsed[0].downloads, 79470);
        let tree = parse_hf_tree_gguf_json(r#"[{"path":"model-IQ3_M.gguf","size":100},{"path":"model-IQ4_NL.gguf","size":180},{"path":"model-Q4_K_M.gguf","lfs":{"size":241000000}}]"#).unwrap();
        assert_eq!(tree.len(), 3);
        assert!(tree[0].supported_quant);
        assert!(tree[1].supported_quant);
        assert!(!tree[2].supported_quant);
        assert!(!cache_dir().as_os_str().is_empty());
    }
}
