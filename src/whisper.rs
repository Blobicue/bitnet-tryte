//! Zero-dependency pure-Rust **Whisper Speech-to-Text (`STT`)** engine (`0` external crates!).
//!
//! Parses standard `whisper.cpp` GGML binaries (e.g. `ggml-tiny.en-q8_0.bin`, `43.5 MB`),
//! decodes PCM/float `.wav` files (resampling to `16 kHz`), computes exact 400-point STFT
//! log-mel spectrograms using the embedded `80×201` filterbank, runs the 4-layer Whisper
//! audio encoder on our NEON batched `Q8_0` GEMM, and autoregressively decodes English speech!
//! Compiles on BOTH native targets and `wasm32-unknown-unknown`.

use crate::gguf::f16_to_f32;
use crate::tmac::{LinearLayer, Q8Matrix, TmacPool};
use std::collections::HashMap;
use std::io;
use std::path::Path;

pub const WHISPER_MAGIC: u32 = 0x6767_6d6c; // "ggml"
pub const WHISPER_SAMPLE_RATE: usize = 16_000;
pub const WHISPER_N_FFT: usize = 400;
pub const WHISPER_HOP: usize = 160;
pub const WHISPER_CHUNK_FRAMES: usize = 3000; // 30 seconds at 100 fps

pub const WHISPER_TINY_EN_FILENAME: &str = "ggml-tiny.en-q8_0.bin";
pub const WHISPER_TINY_EN_URL: &str =
    "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.en-q8_0.bin";

// ============================================================================
// 1. Pure-Rust WAV Decoder (16-bit PCM, 8-bit PCM, 32-bit Float) + 16 kHz Resampler
// ============================================================================

/// Decode a standard RIFF `.wav` byte buffer into mono `16,000 Hz` `f32` samples in `[-1.0, 1.0]`.
pub fn decode_wav_mono_16k(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("not a valid RIFF WAVE file".into());
    }
    let mut pos = 12usize;
    let mut audio_fmt = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let sz = u32::from_le_bytes([bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]]) as usize;
        let start = pos + 8;
        let end = (start + sz).min(bytes.len());
        if id == b"fmt " && end - start >= 16 {
            audio_fmt = u16::from_le_bytes([bytes[start], bytes[start + 1]]);
            channels = u16::from_le_bytes([bytes[start + 2], bytes[start + 3]]);
            sample_rate = u32::from_le_bytes([bytes[start + 4], bytes[start + 5], bytes[start + 6], bytes[start + 7]]);
            bits_per_sample = u16::from_le_bytes([bytes[start + 14], bytes[start + 15]]);
        } else if id == b"data" {
            data_slice = Some(&bytes[start..end]);
        }
        pos = start + sz + (sz & 1);
    }
    let raw = data_slice.ok_or("WAV missing data chunk")?;
    if channels == 0 || sample_rate == 0 {
        return Err("WAV missing valid fmt chunk".into());
    }
    let ch = channels as usize;
    let mut mono = Vec::new();
    match (audio_fmt, bits_per_sample) {
        (1, 16) => {
            let frames = raw.len() / (2 * ch);
            mono.reserve(frames);
            for f in 0..frames {
                let mut acc = 0.0f32;
                for c in 0..ch {
                    let o = (f * ch + c) * 2;
                    let s = i16::from_le_bytes([raw[o], raw[o + 1]]) as f32 / 32768.0;
                    acc += s;
                }
                mono.push(acc / ch as f32);
            }
        }
        (1, 8) => {
            let frames = raw.len() / ch;
            mono.reserve(frames);
            for f in 0..frames {
                let mut acc = 0.0f32;
                for c in 0..ch {
                    acc += (raw[f * ch + c] as f32 - 128.0) / 128.0;
                }
                mono.push(acc / ch as f32);
            }
        }
        (3, 32) => {
            let frames = raw.len() / (4 * ch);
            mono.reserve(frames);
            for f in 0..frames {
                let mut acc = 0.0f32;
                for c in 0..ch {
                    let o = (f * ch + c) * 4;
                    acc += f32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
                }
                mono.push((acc / ch as f32).clamp(-1.0, 1.0));
            }
        }
        _ => return Err(format!("unsupported WAV format={audio_fmt} bits={bits_per_sample}")),
    }
    Ok(resample_to_16k(&mono, sample_rate))
}

/// Linearly resample mono `f32` audio from `src_rate` to `16,000 Hz`.
pub fn resample_to_16k(samples: &[f32], src_rate: u32) -> Vec<f32> {
    if src_rate == WHISPER_SAMPLE_RATE as u32 || samples.is_empty() {
        return samples.to_vec();
    }
    let ratio = src_rate as f64 / WHISPER_SAMPLE_RATE as f64;
    let dst_len = ((samples.len() as f64) / ratio).round() as usize;
    let mut out = Vec::with_capacity(dst_len);
    for i in 0..dst_len {
        let pos = i as f64 * ratio;
        let idx = (pos.floor() as usize).min(samples.len() - 1);
        let next = (idx + 1).min(samples.len() - 1);
        let frac = (pos - idx as f64) as f32;
        out.push(samples[idx] * (1.0 - frac) + samples[next] * frac);
    }
    out
}

// ============================================================================
// 2. Exact 400-Point STFT Log-Mel Spectrogram (matching OpenAI Whisper / whisper.cpp)
// ============================================================================

/// Compute Whisper log-mel spectrogram `[n_mels][n_frames]` (`n_frames = 3000`).
pub fn compute_log_mel(samples_16k: &[f32], filters: &[f32], n_mels: usize) -> (Vec<f32>, usize) {
    let n_fft = WHISPER_N_FFT;
    let n_bins = n_fft / 2 + 1; // 201
    let n_frames = WHISPER_CHUNK_FRAMES;
    let active_samples = samples_16k.len().min(n_frames * WHISPER_HOP);
    let active_frames = ((active_samples + WHISPER_HOP - 1) / WHISPER_HOP)
        .min(n_frames)
        .max(1);

    // Precompute Hann-windowed DFT cosine/sine basis `[n_bins][n_fft]`
    let mut hann = [0.0f32; WHISPER_N_FFT];
    for n in 0..n_fft {
        hann[n] = 0.5 * (1.0 - (2.0 * std::f32::consts::PI * (n as f32) / (n_fft as f32)).cos());
    }
    let mut cos_w = vec![0.0f32; n_bins * n_fft];
    let mut sin_w = vec![0.0f32; n_bins * n_fft];
    for k in 0..n_bins {
        let freq = 2.0 * std::f32::consts::PI * (k as f32) / (n_fft as f32);
        let row = k * n_fft;
        for n in 0..n_fft {
            let a = freq * (n as f32);
            cos_w[row + n] = hann[n] * a.cos();
            sin_w[row + n] = -hann[n] * a.sin();
        }
    }

    // Center-pad with n_fft/2 = 200 zeros (reflect/zero pad) matching Whisper STFT framing
    let pad = n_fft / 2;
    let mut padded = vec![0.0f32; active_frames * WHISPER_HOP + n_fft];
    if active_samples > 0 {
        padded[pad..pad + active_samples].copy_from_slice(&samples_16k[..active_samples]);
    }

    let mut mel = vec![-10.0f32; n_mels * n_frames];
    let mut mag = vec![0.0f32; n_bins];
    let mut max_val = -10.0f32;

    for f in 0..active_frames {
        let frame = &padded[f * WHISPER_HOP..f * WHISPER_HOP + n_fft];
        for k in 0..n_bins {
            let row = k * n_fft;
            let mut re = 0.0f32;
            let mut im = 0.0f32;
            for n in 0..n_fft {
                let x = frame[n];
                re += x * cos_w[row + n];
                im += x * sin_w[row + n];
            }
            mag[k] = re * re + im * im;
        }
        for m in 0..n_mels {
            let f_row = &filters[m * n_bins..(m + 1) * n_bins];
            let mut e = 0.0f32;
            for k in 0..n_bins {
                e += f_row[k] * mag[k];
            }
            let lv = e.max(1e-10).log10();
            mel[m * n_frames + f] = lv;
            if lv > max_val {
                max_val = lv;
            }
        }
    }

    let floor = max_val - 8.0;
    for v in mel.iter_mut() {
        *v = ((*v).max(floor) + 4.0) / 4.0;
    }
    (mel, active_frames)
}

// ============================================================================
// 3. Whisper GGML Binary Loader & Encoder-Decoder Transformer (`0` crates)
// ============================================================================

#[derive(Clone, Debug)]
pub struct WhisperHparams {
    pub n_vocab: usize,
    pub n_audio_ctx: usize,
    pub n_audio_state: usize,
    pub n_audio_head: usize,
    pub n_audio_layer: usize,
    pub n_text_ctx: usize,
    pub n_text_state: usize,
    pub n_text_head: usize,
    pub n_text_layer: usize,
    pub n_mels: usize,
}

struct EncBlock {
    attn_ln_w: Vec<f32>,
    attn_ln_b: Vec<f32>,
    wq: LinearLayer,
    bq: Vec<f32>,
    wk: LinearLayer,
    wv: LinearLayer,
    bv: Vec<f32>,
    wo: LinearLayer,
    bo: Vec<f32>,
    mlp_ln_w: Vec<f32>,
    mlp_ln_b: Vec<f32>,
    fc1: LinearLayer,
    fc1_b: Vec<f32>,
    fc2: LinearLayer,
    fc2_b: Vec<f32>,
}

struct DecBlock {
    attn_ln_w: Vec<f32>,
    attn_ln_b: Vec<f32>,
    wq: LinearLayer,
    bq: Vec<f32>,
    wk: LinearLayer,
    wv: LinearLayer,
    bv: Vec<f32>,
    wo: LinearLayer,
    bo: Vec<f32>,
    cross_ln_w: Vec<f32>,
    cross_ln_b: Vec<f32>,
    cwq: LinearLayer,
    cbq: Vec<f32>,
    cwk: LinearLayer,
    cwv: LinearLayer,
    cbv: Vec<f32>,
    cwo: LinearLayer,
    cbo: Vec<f32>,
    mlp_ln_w: Vec<f32>,
    mlp_ln_b: Vec<f32>,
    fc1: LinearLayer,
    fc1_b: Vec<f32>,
    fc2: LinearLayer,
    fc2_b: Vec<f32>,
}

/// Structured transcription output returned by [`WhisperModel::transcribe_pcm_16k`].
#[derive(Debug, Clone)]
pub struct WhisperTranscript {
    pub text: String,
    pub tokens: Vec<usize>,
    pub audio_sec: f64,
    pub mel_ms: f64,
    pub encode_ms: f64,
    pub decode_ms: f64,
}

/// Complete zero-dependency Whisper Speech-to-Text model loaded from `whisper.cpp` GGML binary.
pub struct WhisperModel {
    pub hp: WhisperHparams,
    pub filters: Vec<f32>,
    pub vocab: Vec<String>,
    conv1_w: Vec<f32>, // [n_state, n_mels, 3]
    conv1_b: Vec<f32>,
    conv2_w: Vec<f32>, // [n_state, n_state, 3]
    conv2_b: Vec<f32>,
    enc_pos: Vec<f32>,
    enc_blocks: Vec<EncBlock>,
    enc_ln_w: Vec<f32>,
    enc_ln_b: Vec<f32>,
    dec_tok_emb: Q8Matrix,
    dec_pos: Vec<f32>,
    dec_blocks: Vec<DecBlock>,
    dec_ln_w: Vec<f32>,
    dec_ln_b: Vec<f32>,
}

fn ln_vec(x: &[f32], w: &[f32], b: &[f32], out: &mut [f32]) {
    let n = x.len();
    let inv_n = 1.0 / n as f32;
    let mut mean = 0.0f32;
    for &v in x { mean += v; }
    mean *= inv_n;
    let mut var = 0.0f32;
    for &v in x { let d = v - mean; var += d * d; }
    let inv_std = 1.0 / (var * inv_n + 1e-5).sqrt();
    for i in 0..n {
        out[i] = (x[i] - mean) * inv_std * w[i] + b[i];
    }
}

#[inline]
fn gelu_exact_approx(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_56;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x)).tanh())
}

struct RawGgmlTensor<'a> {
    dims: Vec<usize>,
    tt: i32,
    bytes: &'a [u8],
}

fn tensor_to_f32(t: &RawGgmlTensor<'_>) -> io::Result<Vec<f32>> {
    let ne: usize = t.dims.iter().product();
    match t.tt {
        0 => {
            let mut out = Vec::with_capacity(ne);
            for ch in t.bytes.chunks_exact(4) {
                out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
            }
            Ok(out)
        }
        1 => {
            let mut out = Vec::with_capacity(ne);
            for ch in t.bytes.chunks_exact(2) {
                out.push(f16_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
            }
            Ok(out)
        }
        8 => {
            let cols = t.dims[0];
            let rows = ne / cols;
            let q8 = Q8Matrix::from_q8_0_bytes(t.bytes, rows, cols);
            let mut out = vec![0.0f32; ne];
            for r in 0..rows {
                q8.dequant_row(r, &mut out[r * cols..(r + 1) * cols]);
            }
            Ok(out)
        }
        other => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported whisper tensor type {other}"),
        )),
    }
}

fn tensor_to_q8(t: &RawGgmlTensor<'_>) -> io::Result<Q8Matrix> {
    let cols = t.dims[0];
    let rows = t.dims.get(1).copied().unwrap_or(1);
    match t.tt {
        8 => Ok(Q8Matrix::from_q8_0_bytes(t.bytes, rows, cols)),
        0 | 1 => {
            let f = tensor_to_f32(t)?;
            Ok(Q8Matrix::from_f32(&f, rows, cols))
        }
        other => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported whisper matrix type {other}"),
        )),
    }
}

fn tensor_to_linear(t: &RawGgmlTensor<'_>) -> io::Result<LinearLayer> {
    Ok(LinearLayer::Q8(tensor_to_q8(t)?))
}

impl WhisperModel {
    pub fn load(path: &Path) -> io::Result<Self> {
        let bytes = std::fs::read(path)?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> io::Result<Self> {
        let mut o = 0usize;
        let read_i32 = |pos: &mut usize| -> io::Result<i32> {
            if *pos + 4 > bytes.len() {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated whisper file"));
            }
            let v = i32::from_le_bytes([bytes[*pos], bytes[*pos + 1], bytes[*pos + 2], bytes[*pos + 3]]);
            *pos += 4;
            Ok(v)
        };
        let magic = read_i32(&mut o)? as u32;
        if magic != WHISPER_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("bad whisper magic 0x{magic:08x} (expected 0x{WHISPER_MAGIC:08x})"),
            ));
        }
        let n_vocab = read_i32(&mut o)? as usize;
        let n_audio_ctx = read_i32(&mut o)? as usize;
        let n_audio_state = read_i32(&mut o)? as usize;
        let n_audio_head = read_i32(&mut o)? as usize;
        let n_audio_layer = read_i32(&mut o)? as usize;
        let n_text_ctx = read_i32(&mut o)? as usize;
        let n_text_state = read_i32(&mut o)? as usize;
        let n_text_head = read_i32(&mut o)? as usize;
        let n_text_layer = read_i32(&mut o)? as usize;
        let n_mels = read_i32(&mut o)? as usize;
        let _ftype = read_i32(&mut o)?;

        let f_mels = read_i32(&mut o)? as usize;
        let f_fft = read_i32(&mut o)? as usize;
        let f_count = f_mels * f_fft;
        if o + f_count * 4 > bytes.len() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated mel filters"));
        }
        let mut filters = Vec::with_capacity(f_count);
        for _ in 0..f_count {
            filters.push(f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]));
            o += 4;
        }

        let n_tok = read_i32(&mut o)? as usize;
        let mut vocab = Vec::with_capacity(n_tok);
        for _ in 0..n_tok {
            let tlen = read_i32(&mut o)? as usize;
            if o + tlen > bytes.len() {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated whisper vocab"));
            }
            vocab.push(String::from_utf8_lossy(&bytes[o..o + tlen]).into_owned());
            o += tlen;
        }

        let mut map: HashMap<String, RawGgmlTensor<'_>> = HashMap::new();
        while o < bytes.len() {
            let n_dims = read_i32(&mut o)? as usize;
            let name_len = read_i32(&mut o)? as usize;
            let tt = read_i32(&mut o)?;
            let mut dims = Vec::with_capacity(n_dims);
            let mut ne = 1usize;
            for _ in 0..n_dims {
                let d = read_i32(&mut o)? as usize;
                dims.push(d);
                ne *= d;
            }
            if o + name_len > bytes.len() {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated tensor name"));
            }
            let name = String::from_utf8_lossy(&bytes[o..o + name_len]).into_owned();
            o += name_len;
            let nbytes = match tt {
                0 => ne * 4,
                1 => ne * 2,
                8 => (ne / 32) * 34,
                other => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("unsupported whisper GGML dtype {other} on tensor {name} (use Q8_0 or F16/F32)"),
                    ));
                }
            };
            if o + nbytes > bytes.len() {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, format!("truncated tensor {name}")));
            }
            map.insert(name, RawGgmlTensor { dims, tt, bytes: &bytes[o..o + nbytes] });
            o += nbytes;
        }

        let get_f32 = |name: &str| -> io::Result<Vec<f32>> {
            let t = map.get(name).ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("missing {name}")))?;
            tensor_to_f32(t)
        };
        let get_lin = |name: &str| -> io::Result<LinearLayer> {
            let t = map.get(name).ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("missing {name}")))?;
            tensor_to_linear(t)
        };

        let mut enc_blocks = Vec::with_capacity(n_audio_layer);
        for l in 0..n_audio_layer {
            let p = format!("encoder.blocks.{l}");
            enc_blocks.push(EncBlock {
                attn_ln_w: get_f32(&format!("{p}.attn_ln.weight"))?,
                attn_ln_b: get_f32(&format!("{p}.attn_ln.bias"))?,
                wq: get_lin(&format!("{p}.attn.query.weight"))?,
                bq: get_f32(&format!("{p}.attn.query.bias"))?,
                wk: get_lin(&format!("{p}.attn.key.weight"))?,
                wv: get_lin(&format!("{p}.attn.value.weight"))?,
                bv: get_f32(&format!("{p}.attn.value.bias"))?,
                wo: get_lin(&format!("{p}.attn.out.weight"))?,
                bo: get_f32(&format!("{p}.attn.out.bias"))?,
                mlp_ln_w: get_f32(&format!("{p}.mlp_ln.weight"))?,
                mlp_ln_b: get_f32(&format!("{p}.mlp_ln.bias"))?,
                fc1: get_lin(&format!("{p}.mlp.0.weight"))?,
                fc1_b: get_f32(&format!("{p}.mlp.0.bias"))?,
                fc2: get_lin(&format!("{p}.mlp.2.weight"))?,
                fc2_b: get_f32(&format!("{p}.mlp.2.bias"))?,
            });
        }

        let mut dec_blocks = Vec::with_capacity(n_text_layer);
        for l in 0..n_text_layer {
            let p = format!("decoder.blocks.{l}");
            dec_blocks.push(DecBlock {
                attn_ln_w: get_f32(&format!("{p}.attn_ln.weight"))?,
                attn_ln_b: get_f32(&format!("{p}.attn_ln.bias"))?,
                wq: get_lin(&format!("{p}.attn.query.weight"))?,
                bq: get_f32(&format!("{p}.attn.query.bias"))?,
                wk: get_lin(&format!("{p}.attn.key.weight"))?,
                wv: get_lin(&format!("{p}.attn.value.weight"))?,
                bv: get_f32(&format!("{p}.attn.value.bias"))?,
                wo: get_lin(&format!("{p}.attn.out.weight"))?,
                bo: get_f32(&format!("{p}.attn.out.bias"))?,
                cross_ln_w: get_f32(&format!("{p}.cross_attn_ln.weight"))?,
                cross_ln_b: get_f32(&format!("{p}.cross_attn_ln.bias"))?,
                cwq: get_lin(&format!("{p}.cross_attn.query.weight"))?,
                cbq: get_f32(&format!("{p}.cross_attn.query.bias"))?,
                cwk: get_lin(&format!("{p}.cross_attn.key.weight"))?,
                cwv: get_lin(&format!("{p}.cross_attn.value.weight"))?,
                cbv: get_f32(&format!("{p}.cross_attn.value.bias"))?,
                cwo: get_lin(&format!("{p}.cross_attn.out.weight"))?,
                cbo: get_f32(&format!("{p}.cross_attn.out.bias"))?,
                mlp_ln_w: get_f32(&format!("{p}.mlp_ln.weight"))?,
                mlp_ln_b: get_f32(&format!("{p}.mlp_ln.bias"))?,
                fc1: get_lin(&format!("{p}.mlp.0.weight"))?,
                fc1_b: get_f32(&format!("{p}.mlp.0.bias"))?,
                fc2: get_lin(&format!("{p}.mlp.2.weight"))?,
                fc2_b: get_f32(&format!("{p}.mlp.2.bias"))?,
            });
        }

        let tok_t = map
            .get("decoder.token_embedding.weight")
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "missing decoder.token_embedding.weight"))?;
        let dec_tok_emb = tensor_to_q8(tok_t)?;

        Ok(Self {
            hp: WhisperHparams {
                n_vocab,
                n_audio_ctx,
                n_audio_state,
                n_audio_head,
                n_audio_layer,
                n_text_ctx,
                n_text_state,
                n_text_head,
                n_text_layer,
                n_mels,
            },
            filters,
            vocab,
            conv1_w: get_f32("encoder.conv1.weight")?,
            conv1_b: get_f32("encoder.conv1.bias")?,
            conv2_w: get_f32("encoder.conv2.weight")?,
            conv2_b: get_f32("encoder.conv2.bias")?,
            enc_pos: get_f32("encoder.positional_embedding")?,
            enc_blocks,
            enc_ln_w: get_f32("encoder.ln_post.weight")?,
            enc_ln_b: get_f32("encoder.ln_post.bias")?,
            dec_tok_emb,
            dec_pos: get_f32("decoder.positional_embedding")?,
            dec_blocks,
            dec_ln_w: get_f32("decoder.ln.weight")?,
            dec_ln_b: get_f32("decoder.ln.bias")?,
        })
    }

    /// Decode a `.wav` file buffer (mono/stereo, 8/16-bit PCM or 32-bit float) and transcribe it.
    pub fn transcribe_wav_bytes(&self, wav_bytes: &[u8], pool: &TmacPool) -> Result<WhisperTranscript, String> {
        let pcm = decode_wav_mono_16k(wav_bytes)?;
        Ok(self.transcribe_pcm_16k(&pcm, pool))
    }

    /// Transcribe mono `16,000 Hz` `f32` audio into English text (`0` external crates!).
    pub fn transcribe_pcm_16k(&self, samples_16k: &[f32], pool: &TmacPool) -> WhisperTranscript {
        #[cfg(not(target_arch = "wasm32"))]
        let t_mel = std::time::Instant::now();
        let (mel, active_frames) = compute_log_mel(samples_16k, &self.filters, self.hp.n_mels);
        #[cfg(not(target_arch = "wasm32"))]
        let mel_ms = t_mel.elapsed().as_secs_f64() * 1000.0;
        #[cfg(target_arch = "wasm32")]
        let mel_ms = 0.0f64;

        #[cfg(not(target_arch = "wasm32"))]
        let t_enc = std::time::Instant::now();
        let d = self.hp.n_audio_state;
        let n_mels = self.hp.n_mels;
        let n_frames = WHISPER_CHUNK_FRAMES;

        // Trim encoder context cleanly for short clips (keeps browser WASM ultra-fast, while padding >= 2s context)
        let enc_len = ((active_frames / 2 + 128).min(self.hp.n_audio_ctx)).max(256.min(self.hp.n_audio_ctx));
        let mel_frames_used = (enc_len * 2).min(n_frames);

        // 1. Conv1d (kernel=3, stride=1, pad=1): [n_mels, mel_frames_used] -> [d, mel_frames_used] + GELU
        let mut c1 = vec![0.0f32; d * mel_frames_used];
        for oc in 0..d {
            let bias = self.conv1_b[oc];
            let w_oc = &self.conv1_w[oc * n_mels * 3..(oc + 1) * n_mels * 3];
            let dst = &mut c1[oc * mel_frames_used..(oc + 1) * mel_frames_used];
            for t in 0..mel_frames_used {
                let mut acc = bias;
                for ic in 0..n_mels {
                    let w_ic = &w_oc[ic * 3..ic * 3 + 3];
                    let m_row = &mel[ic * n_frames..];
                    if t > 0 {
                        acc += w_ic[0] * m_row[t - 1];
                    }
                    acc += w_ic[1] * m_row[t];
                    if t + 1 < n_frames {
                        acc += w_ic[2] * m_row[t + 1];
                    }
                }
                dst[t] = gelu_exact_approx(acc);
            }
        }

        // 2. Conv1d (kernel=3, stride=2, pad=1): [d, mel_frames_used] -> [enc_len, d] + GELU + pos_emb
        let mut x = vec![0.0f32; enc_len * d];
        for oc in 0..d {
            let bias = self.conv2_b[oc];
            let w_oc = &self.conv2_w[oc * d * 3..(oc + 1) * d * 3];
            for t in 0..enc_len {
                let src_t = t * 2;
                let mut acc = bias;
                for ic in 0..d {
                    let w_ic = &w_oc[ic * 3..ic * 3 + 3];
                    let c_row = &c1[ic * mel_frames_used..];
                    if src_t > 0 {
                        acc += w_ic[0] * c_row[src_t - 1];
                    }
                    if src_t < mel_frames_used {
                        acc += w_ic[1] * c_row[src_t];
                    }
                    if src_t + 1 < mel_frames_used {
                        acc += w_ic[2] * c_row[src_t + 1];
                    }
                }
                x[t * d + oc] = gelu_exact_approx(acc) + self.enc_pos[t * d + oc];
            }
        }

        // 3. 4-Layer Bidirectional Audio Encoder (NEON batched Q8_0 GEMM!)
        let n_heads = self.hp.n_audio_head;
        let head_dim = d / n_heads;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let d_ff = d * 4;
        let mut xn = vec![0.0f32; enc_len * d];
        let mut q = vec![0.0f32; enc_len * d];
        let mut k = vec![0.0f32; enc_len * d];
        let mut v = vec![0.0f32; enc_len * d];
        let mut attn = vec![0.0f32; enc_len * d];
        let mut proj = vec![0.0f32; enc_len * d];
        let mut ffn = vec![0.0f32; enc_len * d_ff];

        for blk in &self.enc_blocks {
            for t in 0..enc_len {
                ln_vec(&x[t * d..(t + 1) * d], &blk.attn_ln_w, &blk.attn_ln_b, &mut xn[t * d..(t + 1) * d]);
            }
            pool.linear_gemm_batched(&blk.wq, &xn, &mut q, enc_len);
            pool.linear_gemm_batched(&blk.wk, &xn, &mut k, enc_len);
            pool.linear_gemm_batched(&blk.wv, &xn, &mut v, enc_len);
            for t in 0..enc_len {
                for i in 0..d {
                    q[t * d + i] += blk.bq[i];
                    v[t * d + i] += blk.bv[i];
                }
            }
            let mut scores = vec![0.0f32; enc_len];
            for h in 0..n_heads {
                let ho = h * head_dim;
                for ti in 0..enc_len {
                    let qv = &q[ti * d + ho..ti * d + ho + head_dim];
                    let mut ms = f32::NEG_INFINITY;
                    for tj in 0..enc_len {
                        let kv = &k[tj * d + ho..tj * d + ho + head_dim];
                        let mut dot = 0.0f32;
                        for c in 0..head_dim { dot += qv[c] * kv[c]; }
                        let s = dot * scale;
                        scores[tj] = s;
                        if s > ms { ms = s; }
                    }
                    let mut se = 0.0f32;
                    for s in scores.iter_mut() { *s = (*s - ms).exp(); se += *s; }
                    let inv = 1.0 / se.max(1e-12);
                    let dst = &mut attn[ti * d + ho..ti * d + ho + head_dim];
                    dst.fill(0.0);
                    for tj in 0..enc_len {
                        let w = scores[tj] * inv;
                        let vv = &v[tj * d + ho..tj * d + ho + head_dim];
                        for c in 0..head_dim { dst[c] += w * vv[c]; }
                    }
                }
            }
            pool.linear_gemm_batched(&blk.wo, &attn, &mut proj, enc_len);
            for t in 0..enc_len {
                for i in 0..d { x[t * d + i] += proj[t * d + i] + blk.bo[i]; }
            }
            for t in 0..enc_len {
                ln_vec(&x[t * d..(t + 1) * d], &blk.mlp_ln_w, &blk.mlp_ln_b, &mut xn[t * d..(t + 1) * d]);
            }
            pool.linear_gemm_batched(&blk.fc1, &xn, &mut ffn, enc_len);
            for t in 0..enc_len {
                for i in 0..d_ff {
                    ffn[t * d_ff + i] = gelu_exact_approx(ffn[t * d_ff + i] + blk.fc1_b[i]);
                }
            }
            pool.linear_gemm_batched(&blk.fc2, &ffn, &mut proj, enc_len);
            for t in 0..enc_len {
                for i in 0..d { x[t * d + i] += proj[t * d + i] + blk.fc2_b[i]; }
            }
        }
        for t in 0..enc_len {
            ln_vec(&x[t * d..(t + 1) * d], &self.enc_ln_w, &self.enc_ln_b, &mut xn[t * d..(t + 1) * d]);
        }
        let enc_out = xn;
        #[cfg(not(target_arch = "wasm32"))]
        let encode_ms = t_enc.elapsed().as_secs_f64() * 1000.0;
        #[cfg(target_arch = "wasm32")]
        let encode_ms = 0.0f64;

        #[cfg(not(target_arch = "wasm32"))]
        let t_dec = std::time::Instant::now();

        // 4. Precompute Cross-Attention K & V once per decoder layer
        let td = self.hp.n_text_state;
        let t_heads = self.hp.n_text_head;
        let t_hd = td / t_heads;
        let t_scale = 1.0 / (t_hd as f32).sqrt();
        let mut cross_k: Vec<Vec<f32>> = Vec::with_capacity(self.dec_blocks.len());
        let mut cross_v: Vec<Vec<f32>> = Vec::with_capacity(self.dec_blocks.len());
        for blk in &self.dec_blocks {
            let mut ck = vec![0.0f32; enc_len * td];
            let mut cv = vec![0.0f32; enc_len * td];
            pool.linear_gemm_batched(&blk.cwk, &enc_out, &mut ck, enc_len);
            pool.linear_gemm_batched(&blk.cwv, &enc_out, &mut cv, enc_len);
            for t in 0..enc_len {
                for i in 0..td { cv[t * td + i] += blk.cbv[i]; }
            }
            cross_k.push(ck);
            cross_v.push(cv);
        }

        // 5. Autoregressive Greedy Decoding (Whisper `.en`: SOT=50257, NOTIMESTAMPS=50362, EOT=50256)
        let is_multilingual = self.hp.n_vocab >= 51865;
        let tok_eot: usize = 50256;
        let tok_sot: usize = 50257;
        let tok_not: usize = if is_multilingual { 50363 } else { 50362 };
        let tok_beg: usize = tok_not + 1;
        let mut prompt: Vec<usize> = if is_multilingual {
            vec![tok_sot, 50259, 50359, tok_not] // <|sot|><|en|><|transcribe|><|notimestamps|>
        } else {
            vec![tok_sot, tok_not]
        };

        let mut self_k: Vec<Vec<f32>> = vec![Vec::new(); self.dec_blocks.len()];
        let mut self_v: Vec<Vec<f32>> = vec![Vec::new(); self.dec_blocks.len()];
        let mut cur_x = vec![0.0f32; td];
        let mut cur_xn = vec![0.0f32; td];
        let mut dq = vec![0.0f32; td];
        let mut dk = vec![0.0f32; td];
        let mut dv = vec![0.0f32; td];
        let mut da = vec![0.0f32; td];
        let mut dp = vec![0.0f32; td];
        let mut df = vec![0.0f32; td * 4];
        let mut logits = vec![0.0f32; self.hp.n_vocab];

        let mut dec_step = |tok: usize, pos: usize| -> usize {
            self.dec_tok_emb.dequant_row(tok.min(self.hp.n_vocab - 1), &mut cur_x);
            for i in 0..td {
                cur_x[i] += self.dec_pos[pos * td + i];
            }
            for (li, blk) in self.dec_blocks.iter().enumerate() {
                // Masked self-attention
                ln_vec(&cur_x, &blk.attn_ln_w, &blk.attn_ln_b, &mut cur_xn);
                pool.linear_gemv(&blk.wq, &cur_xn, &mut dq);
                pool.linear_gemv(&blk.wk, &cur_xn, &mut dk);
                pool.linear_gemv(&blk.wv, &cur_xn, &mut dv);
                for i in 0..td {
                    dq[i] += blk.bq[i];
                    dv[i] += blk.bv[i];
                }
                self_k[li].extend_from_slice(&dk);
                self_v[li].extend_from_slice(&dv);
                let slen = pos + 1;
                let mut sc = vec![0.0f32; slen];
                for h in 0..t_heads {
                    let ho = h * t_hd;
                    let mut ms = f32::NEG_INFINITY;
                    for t in 0..slen {
                        let mut dot = 0.0f32;
                        for c in 0..t_hd { dot += dq[ho + c] * self_k[li][t * td + ho + c]; }
                        let s = dot * t_scale;
                        sc[t] = s;
                        if s > ms { ms = s; }
                    }
                    let mut se = 0.0f32;
                    for s in sc.iter_mut() { *s = (*s - ms).exp(); se += *s; }
                    let inv = 1.0 / se.max(1e-12);
                    for c in 0..t_hd { da[ho + c] = 0.0; }
                    for t in 0..slen {
                        let w = sc[t] * inv;
                        for c in 0..t_hd { da[ho + c] += w * self_v[li][t * td + ho + c]; }
                    }
                }
                pool.linear_gemv(&blk.wo, &da, &mut dp);
                for i in 0..td { cur_x[i] += dp[i] + blk.bo[i]; }

                // Cross-attention against audio encoder output
                ln_vec(&cur_x, &blk.cross_ln_w, &blk.cross_ln_b, &mut cur_xn);
                pool.linear_gemv(&blk.cwq, &cur_xn, &mut dq);
                for i in 0..td { dq[i] += blk.cbq[i]; }
                let mut csc = vec![0.0f32; enc_len];
                for h in 0..t_heads {
                    let ho = h * t_hd;
                    let mut ms = f32::NEG_INFINITY;
                    for t in 0..enc_len {
                        let mut dot = 0.0f32;
                        for c in 0..t_hd { dot += dq[ho + c] * cross_k[li][t * td + ho + c]; }
                        let s = dot * t_scale;
                        csc[t] = s;
                        if s > ms { ms = s; }
                    }
                    let mut se = 0.0f32;
                    for s in csc.iter_mut() { *s = (*s - ms).exp(); se += *s; }
                    let inv = 1.0 / se.max(1e-12);
                    for c in 0..t_hd { da[ho + c] = 0.0; }
                    for t in 0..enc_len {
                        let w = csc[t] * inv;
                        for c in 0..t_hd { da[ho + c] += w * cross_v[li][t * td + ho + c]; }
                    }
                }
                pool.linear_gemv(&blk.cwo, &da, &mut dp);
                for i in 0..td { cur_x[i] += dp[i] + blk.cbo[i]; }

                // MLP
                ln_vec(&cur_x, &blk.mlp_ln_w, &blk.mlp_ln_b, &mut cur_xn);
                pool.linear_gemv(&blk.fc1, &cur_xn, &mut df);
                for i in 0..td * 4 { df[i] = gelu_exact_approx(df[i] + blk.fc1_b[i]); }
                pool.linear_gemv(&blk.fc2, &df, &mut dp);
                for i in 0..td { cur_x[i] += dp[i] + blk.fc2_b[i]; }
            }
            ln_vec(&cur_x, &self.dec_ln_w, &self.dec_ln_b, &mut cur_xn);
            pool.gemv_q8_mat(&self.dec_tok_emb, &cur_xn, &mut logits);
            // Suppress timestamp & control tokens except EOT
            for t in (tok_eot + 1)..self.hp.n_vocab {
                if t >= tok_beg || t != tok_eot {
                    logits[t] = f32::NEG_INFINITY;
                }
            }
            let mut best_i = tok_eot;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            best_i
        };

        let mut next_tok = tok_eot;
        for (pos, &tok) in prompt.iter().enumerate() {
            next_tok = dec_step(tok, pos);
        }
        let mut out_text = String::new();
        let mut gen_tokens = Vec::new();
        let mut pos = prompt.len();
        let max_gen = 128usize.min(self.hp.n_text_ctx.saturating_sub(pos + 2));
        for _ in 0..max_gen {
            if next_tok == tok_eot || next_tok >= self.vocab.len() {
                break;
            }
            prompt.push(next_tok);
            gen_tokens.push(next_tok);
            out_text.push_str(&self.vocab[next_tok]);
            // Guard against degenerate silent-audio loops
            if prompt.len() >= 8 && prompt[prompt.len() - 4..] == prompt[prompt.len() - 8..prompt.len() - 4] {
                break;
            }
            next_tok = dec_step(next_tok, pos);
            pos += 1;
        }
        #[cfg(not(target_arch = "wasm32"))]
        let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        #[cfg(target_arch = "wasm32")]
        let decode_ms = 0.0f64;

        WhisperTranscript {
            text: out_text.trim().to_string(),
            tokens: gen_tokens,
            audio_sec: samples_16k.len() as f64 / WHISPER_SAMPLE_RATE as f64,
            mel_ms,
            encode_ms,
            decode_ms,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wav_pcm16_decode_and_resample() {
        // Build a valid 0.1s 8 kHz mono 16-bit PCM sine wave WAV
        let sr = 8000u32;
        let n_samp = 800usize;
        let mut pcm = Vec::with_capacity(n_samp * 2);
        for i in 0..n_samp {
            let s = ((2.0 * std::f32::consts::PI * 440.0 * i as f32 / sr as f32).sin() * 16000.0) as i16;
            pcm.extend_from_slice(&s.to_le_bytes());
        }
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&((36 + pcm.len()) as u32).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&1u16.to_le_bytes()); // mono
        wav.extend_from_slice(&sr.to_le_bytes());
        wav.extend_from_slice(&(sr * 2).to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(pcm.len() as u32).to_le_bytes());
        wav.extend_from_slice(&pcm);

        let res = decode_wav_mono_16k(&wav).unwrap();
        assert_eq!(res.len(), 1600); // resampled 8 kHz -> 16 kHz!
        assert!(res.iter().any(|&x| x.abs() > 0.4));

        // Verify log-mel produces exact finite [80 x 3000] spectrogram
        let filters = vec![0.01f32; 80 * 201];
        let (mel, active) = compute_log_mel(&res, &filters, 80);
        assert_eq!(mel.len(), 80 * 3000);
        assert!(active >= 10);
        assert!(mel.iter().all(|v| v.is_finite()));
    }
}
