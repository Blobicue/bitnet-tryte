//! Zero-dependency Ollama-style GGUF preset catalog & downloader (`bitnet-tryte pull` / `run` / `models`).
//!
//! Uses system `curl` (`curl.exe` on Windows, `curl` on Linux/macOS) for TLS downloads so
//! `bitnet-tryte` remains strictly **0 external crates** while offering one-command UX:
//! ```bash
//! bitnet-tryte run bitnet-2b
//! bitnet-tryte serve smollm2-135m
//! ```

use std::env;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Clone, Copy)]
pub struct ModelPreset {
    pub alias: &'static str,
    pub short_aliases: &'static [&'static str],
    pub display_name: &'static str,
    pub filename: &'static str,
    pub url: &'static str,
    pub size_mb: usize,
    pub quant_summary: &'static str,
    pub recommend_q8_head: bool,
}

pub const PRESETS: &[ModelPreset] = &[
    ModelPreset {
        alias: "bitnet-2b",
        short_aliases: &["bitnet", "bitnet-b1.58-2b", "bitnet-b1.58-2b-4t"],
        display_name: "Microsoft BitNet-b1.58-2B-4T (2.41B, 1.58-bit ternary)",
        filename: "ggml-model-i2_s.gguf",
        url: "https://huggingface.co/microsoft/bitnet-b1.58-2B-4T-gguf/resolve/main/ggml-model-i2_s.gguf",
        size_mb: 1180,
        quant_summary: "I2_S (1.58b)",
        recommend_q8_head: true,
    },
    ModelPreset {
        alias: "llama-3.2-1b",
        short_aliases: &["llama3.2-1b", "llama-1b", "llama"],
        display_name: "Meta Llama-3.2-1B-Instruct (1.24B, Q4_K_M)",
        filename: "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        size_mb: 808,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: false,
    },
    ModelPreset {
        alias: "qwen2.5-0.5b",
        short_aliases: &["qwen-0.5b", "qwen2.5", "qwen"],
        display_name: "Alibaba Qwen2.5-0.5B-Instruct (630M, Q4_K_M)",
        filename: "qwen2.5-0.5b-instruct-q4_k_m.gguf",
        url: "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf",
        size_mb: 491,
        quant_summary: "Q5_0 + Q4_K + Q6_K",
        recommend_q8_head: false,
    },
    ModelPreset {
        alias: "gemma-3-1b",
        short_aliases: &["gemma3-1b", "gemma3", "gemma"],
        display_name: "Google Gemma-3-1B-IT (1.0B, Q4_K_M, GeGLU + QK-Norm)",
        filename: "google_gemma-3-1b-it-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/google_gemma-3-1b-it-GGUF/resolve/main/google_gemma-3-1b-it-Q4_K_M.gguf",
        size_mb: 806,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
    },
    ModelPreset {
        alias: "gemma-2-2b",
        short_aliases: &["gemma2-2b", "gemma2"],
        display_name: "Google Gemma-2-2B-IT (2.6B, Q4_K_M, GeGLU + Softcap)",
        filename: "gemma-2-2b-it-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/gemma-2-2b-it-GGUF/resolve/main/gemma-2-2b-it-Q4_K_M.gguf",
        size_mb: 1708,
        quant_summary: "Q4_K + Q6_K",
        recommend_q8_head: true,
    },
    ModelPreset {
        alias: "smollm2-135m",
        short_aliases: &["smollm2", "smollm", "tiny"],
        display_name: "HuggingFace SmolLM2-135M-Instruct (135M, Q4_K_M)",
        filename: "SmolLM2-135M-Instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q4_K_M.gguf",
        size_mb: 105,
        quant_summary: "Q5_0 + Q4_K + Q6_K",
        recommend_q8_head: false,
    },
];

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

/// Download a preset atomically via system `curl` (`-L --fail --progress-bar -C -`) into `cache_dir()`.
pub fn pull_preset(alias: &str) -> io::Result<PathBuf> {
    let preset = find_preset(alias).ok_or_else(|| {
        let names: Vec<&str> = PRESETS.iter().map(|p| p.alias).collect();
        io::Error::new(
            io::ErrorKind::NotFound,
            format!("unknown model preset '{alias}'. Available: {}", names.join(", ")),
        )
    })?;
    if let Some(existing) = find_local_preset(preset) {
        println!("Preset '{}' already cached at {}", preset.alias, existing.display());
        return Ok(existing);
    }
    let dir = cache_dir();
    fs::create_dir_all(&dir)?;
    let final_path = dir.join(preset.filename);
    let part_path = dir.join(format!("{}.part", preset.filename));

    println!("Pulling {} (~{} MB)...", preset.display_name, preset.size_mb);
    println!("  From : {}", preset.url);
    println!("  To   : {}", final_path.display());

    let curl_bin = if cfg!(windows) { "curl.exe" } else { "curl" };
    let status = Command::new(curl_bin)
        .args(["-L", "--fail", "--progress-bar", "-C", "-", "-o"])
        .arg(&part_path)
        .arg(preset.url)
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
    println!("Saved {} ({:.1} MB) -> {}", preset.alias, sz_mb, final_path.display());
    Ok(final_path)
}

/// Resolve a CLI model argument (either an existing `.gguf` file path OR a preset alias).
/// When `auto_pull` is `true`, missing presets are downloaded automatically.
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
    Err(io::Error::new(
        io::ErrorKind::NotFound,
        format!(
            "model file not found: '{arg}' (also not a known preset; run `bitnet-tryte models` to list presets)"
        ),
    ))
}

/// Print the formatted preset catalog table showing cached/local status.
pub fn print_presets_table() {
    println!("=== bitnet-tryte Model Presets (cache: {}) ===", cache_dir().display());
    println!(
        "  {:<14} | {:<18} | {:>7} | {:<10} | {}",
        "Preset", "Format", "Size", "Status", "Model"
    );
    println!("  {}", "-".repeat(96));
    for p in PRESETS {
        let status = if find_local_preset(p).is_some() { "CACHED" } else { "available" };
        println!(
            "  {:<14} | {:<18} | {:>4} MB | {:<10} | {}",
            p.alias, p.quant_summary, p.size_mb, status, p.display_name
        );
    }
    println!();
    println!("Quick commands:");
    println!("  bitnet-tryte pull smollm2-135m      # Download ~105 MB checkpoint once");
    println!("  bitnet-tryte run bitnet-2b          # Auto-pull + interactive chat");
    println!("  bitnet-tryte serve llama-3.2-1b     # Auto-pull + OpenAI API & Web UI at http://127.0.0.1:8080/");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preset_lookup_canonical_and_short_aliases() {
        assert_eq!(find_preset("bitnet-2b").unwrap().filename, "ggml-model-i2_s.gguf");
        assert_eq!(find_preset("BITNET").unwrap().alias, "bitnet-2b");
        assert_eq!(find_preset("llama-3.2-1b").unwrap().alias, "llama-3.2-1b");
        assert_eq!(find_preset("qwen").unwrap().alias, "qwen2.5-0.5b");
        assert_eq!(find_preset("gemma").unwrap().alias, "gemma-3-1b");
        assert_eq!(find_preset("gemma2").unwrap().alias, "gemma-2-2b");
        assert_eq!(find_preset("tiny").unwrap().alias, "smollm2-135m");
        assert!(find_preset("nonexistent-xyz").is_none());
        assert!(!cache_dir().as_os_str().is_empty());
    }
}
