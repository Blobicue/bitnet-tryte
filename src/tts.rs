//! Zero-dependency pure-Rust Klatt-style Cascade Formant Speech Synthesizer (`v0.23.0`).
//!
//! Powers OpenAI-compatible `POST /v1/audio/speech`, `bitnet-tryte speak`, `bitnet-tryte voice`,
//! and offline Browser WASM speech synthesis (`wasm_tts_synthesize`) with **0 external crates**:
//! - English text normalizer (numbers `0..9999`, punctuation prosody, clause pauses)
//! - Grapheme-to-Phoneme (G2P) lexicon + English digraph/magic-e rules (39 ARPAbet phonemes)
//! - Rosenberg glottal pulse source + 3-formant biquad cascade resonator + fricative/plosive noise
//! - 6 OpenAI voice presets (`alloy`, `echo`, `fable`, `onyx`, `nova`, `shimmer`) + speed control
//! - Pure-Rust `22,050 Hz` 16-bit mono PCM RIFF `.wav` encoder

use std::f32::consts::PI;

pub const TTS_SAMPLE_RATE: u32 = 22_050;

#[derive(Debug, Clone)]
pub struct TtsStats {
    pub sample_rate: u32,
    pub samples: usize,
    pub duration_s: f64,
    pub phonemes: usize,
    pub voice: String,
}

#[derive(Debug, Clone, Copy)]
struct VoiceProfile {
    name: &'static str,
    base_f0: f32,
    vt_scale: f32,   // Vocal tract formant multiplier (>1 brighter/shorter, <1 deeper/longer)
    breathiness: f32,
    rate_mult: f32,
}

const VOICES: &[VoiceProfile] = &[
    VoiceProfile { name: "alloy",   base_f0: 138.0, vt_scale: 1.00, breathiness: 0.04, rate_mult: 1.00 },
    VoiceProfile { name: "echo",    base_f0: 108.0, vt_scale: 0.90, breathiness: 0.03, rate_mult: 0.97 },
    VoiceProfile { name: "fable",   base_f0: 154.0, vt_scale: 1.05, breathiness: 0.05, rate_mult: 1.04 },
    VoiceProfile { name: "onyx",    base_f0:  92.0, vt_scale: 0.84, breathiness: 0.02, rate_mult: 0.94 },
    VoiceProfile { name: "nova",    base_f0: 205.0, vt_scale: 1.16, breathiness: 0.05, rate_mult: 1.03 },
    VoiceProfile { name: "shimmer", base_f0: 226.0, vt_scale: 1.22, breathiness: 0.08, rate_mult: 0.98 },
];

pub fn voice_names() -> &'static [&'static str] {
    &["alloy", "echo", "fable", "onyx", "nova", "shimmer"]
}

fn resolve_voice(name: &str) -> VoiceProfile {
    let n = name.trim().to_ascii_lowercase();
    VOICES
        .iter()
        .copied()
        .find(|v| v.name == n)
        .unwrap_or(VOICES[0])
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ph {
    // Pauses
    SilShort,
    SilLong,
    // Vowels
    AA, // father
    AE, // cat
    AH, // but / schwa
    AO, // dog / law
    EH, // bed
    ER, // bird
    EY, // say
    IH, // bit
    IY, // see
    OW, // go
    UH, // book
    UW, // boot
    AY, // my
    AW, // now
    OY, // boy
    // Nasals & Liquids & Glides
    M, N, NG, L, R, W, Y,
    // Voiced Fricatives
    V, DH, Z, ZH,
    // Unvoiced Fricatives
    F, TH, S, SH, HH,
    // Stops & Affricates
    P, B, T, D, K, G, CH, JH,
}

#[derive(Clone, Copy)]
struct PhAcoustic {
    f1: f32, bw1: f32,
    f2: f32, bw2: f32,
    f3: f32, bw3: f32,
    voiced: f32,
    noise: f32,
    n_fc: f32,
    n_bw: f32,
    dur_ms: f32,
    is_stop: bool,
}

fn acoustic(p: Ph) -> PhAcoustic {
    use Ph::*;
    match p {
        SilShort => PhAcoustic { f1: 500.0, bw1: 120.0, f2: 1500.0, bw2: 150.0, f3: 2500.0, bw3: 200.0, voiced: 0.0, noise: 0.0, n_fc: 2000.0, n_bw: 800.0, dur_ms: 95.0, is_stop: false },
        SilLong  => PhAcoustic { f1: 500.0, bw1: 120.0, f2: 1500.0, bw2: 150.0, f3: 2500.0, bw3: 200.0, voiced: 0.0, noise: 0.0, n_fc: 2000.0, n_bw: 800.0, dur_ms: 220.0, is_stop: false },
        // Vowels (classic Peterson & Barney English formant targets)
        AA => PhAcoustic { f1: 730.0, bw1: 90.0, f2: 1090.0, bw2: 110.0, f3: 2440.0, bw3: 170.0, voiced: 1.0, noise: 0.0, n_fc: 2000.0, n_bw: 800.0, dur_ms: 115.0, is_stop: false },
        AE => PhAcoustic { f1: 660.0, bw1: 85.0, f2: 1720.0, bw2: 120.0, f3: 2410.0, bw3: 170.0, voiced: 1.0, noise: 0.0, n_fc: 2000.0, n_bw: 800.0, dur_ms: 110.0, is_stop: false },
        AH => PhAcoustic { f1: 580.0, bw1: 90.0, f2: 1250.0, bw2: 115.0, f3: 2420.0, bw3: 170.0, voiced: 0.95, noise: 0.0, n_fc: 2000.0, n_bw: 800.0, dur_ms: 82.0, is_stop: false },
        AO => PhAcoustic { f1: 570.0, bw1: 80.0, f2:  840.0, bw2: 100.0, f3: 2410.0, bw3: 170.0, voiced: 1.0, noise: 0.0, n_fc: 2000.0, n_bw: 800.0, dur_ms: 115.0, is_stop: false },
        EH => PhAcoustic { f1: 530.0, bw1: 75.0, f2: 1840.0, bw2: 110.0, f3: 2480.0, bw3: 170.0, voiced: 1.0, noise: 0.0, n_fc: 2000.0, n_bw: 800.0, dur_ms: 95.0, is_stop: false },
        ER => PhAcoustic { f1: 490.0, bw1: 80.0, f2: 1350.0, bw2: 110.0, f3: 1690.0, bw3: 140.0, voiced: 0.95, noise: 0.0, n_fc: 2000.0, n_bw: 800.0, dur_ms: 115.0, is_stop: false },
        EY => PhAcoustic { f1: 460.0, bw1: 70.0, f2: 2080.0, bw2: 110.0, f3: 2680.0, bw3: 170.0, voiced: 1.0, noise: 0.0, n_fc: 2000.0, n_bw: 800.0, dur_ms: 120.0, is_stop: false },
        IH => PhAcoustic { f1: 390.0, bw1: 65.0, f2: 1990.0, bw2: 105.0, f3: 2550.0, bw3: 160.0, voiced: 0.98, noise: 0.0, n_fc: 2000.0, n_bw: 800.0, dur_ms: 82.0, is_stop: false },
        IY => PhAcoustic { f1: 270.0, bw1: 60.0, f2: 2290.0, bw2: 105.0, f3: 3010.0, bw3: 170.0, voiced: 1.0, noise: 0.0, n_fc: 2000.0, n_bw: 800.0, dur_ms: 115.0, is_stop: false },
        OW => PhAcoustic { f1: 450.0, bw1: 75.0, f2:  900.0, bw2: 100.0, f3: 2400.0, bw3: 160.0, voiced: 1.0, noise: 0.0, n_fc: 2000.0, n_bw: 800.0, dur_ms: 120.0, is_stop: false },
        UH => PhAcoustic { f1: 440.0, bw1: 75.0, f2: 1020.0, bw2: 105.0, f3: 2240.0, bw3: 160.0, voiced: 0.95, noise: 0.0, n_fc: 2000.0, n_bw: 800.0, dur_ms: 88.0, is_stop: false },
        UW => PhAcoustic { f1: 300.0, bw1: 65.0, f2:  870.0, bw2: 100.0, f3: 2240.0, bw3: 160.0, voiced: 1.0, noise: 0.0, n_fc: 2000.0, n_bw: 800.0, dur_ms: 115.0, is_stop: false },
        AY => PhAcoustic { f1: 680.0, bw1: 85.0, f2: 1300.0, bw2: 110.0, f3: 2500.0, bw3: 170.0, voiced: 1.0, noise: 0.0, n_fc: 2000.0, n_bw: 800.0, dur_ms: 130.0, is_stop: false },
        AW => PhAcoustic { f1: 680.0, bw1: 85.0, f2: 1050.0, bw2: 110.0, f3: 2400.0, bw3: 170.0, voiced: 1.0, noise: 0.0, n_fc: 2000.0, n_bw: 800.0, dur_ms: 130.0, is_stop: false },
        OY => PhAcoustic { f1: 510.0, bw1: 80.0, f2:  950.0, bw2: 105.0, f3: 2450.0, bw3: 170.0, voiced: 1.0, noise: 0.0, n_fc: 2000.0, n_bw: 800.0, dur_ms: 130.0, is_stop: false },
        // Sonorants
        M  => PhAcoustic { f1: 280.0, bw1: 90.0, f2: 1100.0, bw2: 180.0, f3: 2200.0, bw3: 250.0, voiced: 0.55, noise: 0.0, n_fc: 1500.0, n_bw: 800.0, dur_ms: 72.0, is_stop: false },
        N  => PhAcoustic { f1: 280.0, bw1: 90.0, f2: 1650.0, bw2: 180.0, f3: 2500.0, bw3: 250.0, voiced: 0.55, noise: 0.0, n_fc: 1800.0, n_bw: 800.0, dur_ms: 68.0, is_stop: false },
        NG => PhAcoustic { f1: 280.0, bw1: 90.0, f2: 1950.0, bw2: 200.0, f3: 2550.0, bw3: 250.0, voiced: 0.52, noise: 0.0, n_fc: 2000.0, n_bw: 800.0, dur_ms: 75.0, is_stop: false },
        L  => PhAcoustic { f1: 360.0, bw1: 75.0, f2: 1050.0, bw2: 130.0, f3: 2700.0, bw3: 190.0, voiced: 0.78, noise: 0.0, n_fc: 2000.0, n_bw: 800.0, dur_ms: 68.0, is_stop: false },
        R  => PhAcoustic { f1: 420.0, bw1: 80.0, f2: 1300.0, bw2: 120.0, f3: 1650.0, bw3: 150.0, voiced: 0.78, noise: 0.0, n_fc: 2000.0, n_bw: 800.0, dur_ms: 68.0, is_stop: false },
        W  => PhAcoustic { f1: 310.0, bw1: 70.0, f2:  680.0, bw2: 100.0, f3: 2250.0, bw3: 170.0, voiced: 0.80, noise: 0.0, n_fc: 1600.0, n_bw: 800.0, dur_ms: 66.0, is_stop: false },
        Y  => PhAcoustic { f1: 280.0, bw1: 65.0, f2: 2220.0, bw2: 110.0, f3: 2950.0, bw3: 180.0, voiced: 0.82, noise: 0.0, n_fc: 2400.0, n_bw: 800.0, dur_ms: 64.0, is_stop: false },
        // Fricatives
        V  => PhAcoustic { f1: 320.0, bw1: 110.0, f2: 1200.0, bw2: 180.0, f3: 2300.0, bw3: 220.0, voiced: 0.42, noise: 0.25, n_fc: 3400.0, n_bw: 2200.0, dur_ms: 68.0, is_stop: false },
        DH => PhAcoustic { f1: 320.0, bw1: 110.0, f2: 1450.0, bw2: 180.0, f3: 2450.0, bw3: 220.0, voiced: 0.45, noise: 0.22, n_fc: 3800.0, n_bw: 2400.0, dur_ms: 56.0, is_stop: false },
        Z  => PhAcoustic { f1: 320.0, bw1: 110.0, f2: 1650.0, bw2: 180.0, f3: 2600.0, bw3: 220.0, voiced: 0.45, noise: 0.55, n_fc: 5200.0, n_bw: 1800.0, dur_ms: 78.0, is_stop: false },
        ZH => PhAcoustic { f1: 320.0, bw1: 110.0, f2: 1850.0, bw2: 180.0, f3: 2550.0, bw3: 220.0, voiced: 0.45, noise: 0.52, n_fc: 3100.0, n_bw: 1400.0, dur_ms: 80.0, is_stop: false },
        F  => PhAcoustic { f1: 400.0, bw1: 150.0, f2: 1300.0, bw2: 200.0, f3: 2400.0, bw3: 250.0, voiced: 0.0,  noise: 0.34, n_fc: 3800.0, n_bw: 2500.0, dur_ms: 82.0, is_stop: false },
        TH => PhAcoustic { f1: 400.0, bw1: 150.0, f2: 1500.0, bw2: 200.0, f3: 2500.0, bw3: 250.0, voiced: 0.0,  noise: 0.30, n_fc: 4400.0, n_bw: 2500.0, dur_ms: 80.0, is_stop: false },
        S  => PhAcoustic { f1: 400.0, bw1: 150.0, f2: 1700.0, bw2: 200.0, f3: 2650.0, bw3: 250.0, voiced: 0.0,  noise: 0.72, n_fc: 5600.0, n_bw: 1800.0, dur_ms: 92.0, is_stop: false },
        SH => PhAcoustic { f1: 400.0, bw1: 150.0, f2: 1900.0, bw2: 200.0, f3: 2550.0, bw3: 250.0, voiced: 0.0,  noise: 0.68, n_fc: 3000.0, n_bw: 1400.0, dur_ms: 95.0, is_stop: false },
        HH => PhAcoustic { f1: 500.0, bw1: 140.0, f2: 1500.0, bw2: 200.0, f3: 2500.0, bw3: 240.0, voiced: 0.0,  noise: 0.38, n_fc: 1800.0, n_bw: 1600.0, dur_ms: 66.0, is_stop: false },
        // Stops & Affricates (closure + burst)
        P  => PhAcoustic { f1: 320.0, bw1: 130.0, f2: 1000.0, bw2: 180.0, f3: 2200.0, bw3: 220.0, voiced: 0.0,  noise: 0.55, n_fc: 1400.0, n_bw: 1400.0, dur_ms: 72.0, is_stop: true },
        B  => PhAcoustic { f1: 280.0, bw1: 110.0, f2: 1000.0, bw2: 160.0, f3: 2200.0, bw3: 220.0, voiced: 0.32, noise: 0.32, n_fc: 1200.0, n_bw: 1200.0, dur_ms: 64.0, is_stop: true },
        T  => PhAcoustic { f1: 350.0, bw1: 130.0, f2: 1750.0, bw2: 180.0, f3: 2650.0, bw3: 220.0, voiced: 0.0,  noise: 0.65, n_fc: 4200.0, n_bw: 2200.0, dur_ms: 68.0, is_stop: true },
        D  => PhAcoustic { f1: 290.0, bw1: 110.0, f2: 1700.0, bw2: 160.0, f3: 2600.0, bw3: 220.0, voiced: 0.35, noise: 0.35, n_fc: 3400.0, n_bw: 2000.0, dur_ms: 60.0, is_stop: true },
        K  => PhAcoustic { f1: 350.0, bw1: 130.0, f2: 2050.0, bw2: 180.0, f3: 2500.0, bw3: 220.0, voiced: 0.0,  noise: 0.62, n_fc: 2600.0, n_bw: 1800.0, dur_ms: 72.0, is_stop: true },
        G  => PhAcoustic { f1: 290.0, bw1: 110.0, f2: 2000.0, bw2: 160.0, f3: 2480.0, bw3: 220.0, voiced: 0.35, noise: 0.34, n_fc: 2300.0, n_bw: 1600.0, dur_ms: 64.0, is_stop: true },
        CH => PhAcoustic { f1: 360.0, bw1: 130.0, f2: 1900.0, bw2: 180.0, f3: 2550.0, bw3: 220.0, voiced: 0.0,  noise: 0.68, n_fc: 3400.0, n_bw: 1600.0, dur_ms: 88.0, is_stop: true },
        JH => PhAcoustic { f1: 310.0, bw1: 110.0, f2: 1900.0, bw2: 170.0, f3: 2550.0, bw3: 220.0, voiced: 0.38, noise: 0.48, n_fc: 3100.0, n_bw: 1500.0, dur_ms: 84.0, is_stop: true },
    }
}

fn number_to_words(n: u32) -> String {
    const ONES: &[&str] = &[
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
    ];
    const TENS: &[&str] = &["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];
    if n < 20 {
        return ONES[n as usize].to_string();
    }
    if n < 100 {
        let t = (n / 10) as usize;
        let o = (n % 10) as usize;
        return if o == 0 { TENS[t].to_string() } else { format!("{} {}", TENS[t], ONES[o]) };
    }
    if n < 1000 {
        let h = (n / 100) as usize;
        let r = n % 100;
        return if r == 0 {
            format!("{} hundred", ONES[h])
        } else {
            format!("{} hundred {}", ONES[h], number_to_words(r))
        };
    }
    if n < 10_000 {
        let th = (n / 1000) as usize;
        let r = n % 1000;
        return if r == 0 {
            format!("{} thousand", ONES[th])
        } else {
            format!("{} thousand {}", ONES[th], number_to_words(r))
        };
    }
    n.to_string()
        .chars()
        .filter_map(|c| c.to_digit(10).map(|d| ONES[d as usize]))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Normalize text for spoken synthesis (numbers, symbols, whitespace).
pub fn normalize_speech_text(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 32);
    let chars: Vec<char> = input.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if c.is_ascii_digit() {
            let start = i;
            while i < chars.len() && chars[i].is_ascii_digit() {
                i += 1;
            }
            let num_str: String = chars[start..i].iter().collect();
            if let Ok(v) = num_str.parse::<u32>() {
                out.push(' ');
                out.push_str(&number_to_words(v));
                out.push(' ');
            }
            continue;
        }
        match c {
            '%' => out.push_str(" percent "),
            '&' => out.push_str(" and "),
            '+' => out.push_str(" plus "),
            '=' => out.push_str(" equals "),
            '@' => out.push_str(" at "),
            '$' => out.push_str(" dollars "),
            '/' | '_' | '-' => out.push(' '),
            _ => out.push(c),
        }
        i += 1;
    }
    out
}

fn lookup_lexicon(word: &str) -> Option<&'static [Ph]> {
    use Ph::*;
    Some(match word {
        "the" => &[DH, AH],
        "a" => &[AH],
        "an" => &[AE, N],
        "and" => &[AE, N, D],
        "of" => &[AH, V],
        "to" => &[T, UW],
        "in" => &[IH, N],
        "is" => &[IH, Z],
        "it" => &[IH, T],
        "that" => &[DH, AE, T],
        "this" => &[DH, IH, S],
        "with" => &[W, IH, TH],
        "for" => &[F, AO, R],
        "are" => &[AA, R],
        "was" => &[W, AH, Z],
        "you" => &[Y, UW],
        "your" => &[Y, AO, R],
        "we" => &[W, IY],
        "they" => &[DH, EY],
        "have" => &[HH, AE, V],
        "from" => &[F, R, AH, M],
        "what" => &[W, AH, T],
        "where" => &[W, EH, R],
        "who" => &[HH, UW],
        "why" => &[W, AY],
        "how" => &[HH, AW],
        "hello" => &[HH, EH, L, OW],
        "hi" => &[HH, AY],
        "world" => &[W, ER, L, D],
        "yes" => &[Y, EH, S],
        "no" => &[N, OW],
        "ok" | "okay" => &[OW, K, EY],
        "good" => &[G, UH, D],
        "book" => &[B, UH, K],
        "could" => &[K, UH, D],
        "would" => &[W, UH, D],
        "capital" => &[K, AE, P, IH, T, AH, L],
        "france" => &[F, R, AE, N, S],
        "paris" => &[P, AE, R, IH, S],
        "japan" => &[JH, AH, P, AE, N],
        "tokyo" => &[T, OW, K, Y, OW],
        "italy" => &[IH, T, AH, L, IY],
        "rome" => &[R, OW, M],
        "zero" => &[Z, IY, R, OW],
        "one" => &[W, AH, N],
        "two" => &[T, UW],
        "three" => &[TH, R, IY],
        "four" => &[F, AO, R],
        "five" => &[F, AY, V],
        "six" => &[S, IH, K, S],
        "seven" => &[S, EH, V, AH, N],
        "eight" => &[EY, T],
        "nine" => &[N, AY, N],
        "ten" => &[T, EH, N],
        "twenty" => &[T, W, EH, N, T, IY],
        "thirty" => &[TH, ER, T, IY],
        "forty" => &[F, AO, R, T, IY],
        "fifty" => &[F, IH, F, T, IY],
        "hundred" => &[HH, AH, N, D, R, EH, D],
        "thousand" => &[TH, AW, Z, AH, N, D],
        "bitnet" => &[B, IH, T, N, EH, T],
        "tryte" => &[T, R, AY, T],
        "ternary" => &[T, ER, N, ER, IY],
        "rust" => &[R, AH, S, T],
        "vulkan" => &[V, AH, L, K, AH, N],
        "voice" => &[V, OY, S],
        "speech" => &[S, P, IY, CH],
        "audio" => &[AO, D, IY, OW],
        "model" => &[M, AA, D, AH, L],
        "local" => &[L, OW, K, AH, L],
        "ready" => &[R, EH, D, IY],
        "verified" => &[V, EH, R, IH, F, AY, D],
        "thank" => &[TH, AE, NG, K],
        "thanks" => &[TH, AE, NG, K, S],
        "system" => &[S, IH, S, T, AH, M],
        "online" => &[AO, N, L, AY, N],
        "fast" => &[F, AE, S, T],
        "open" => &[OW, P, AH, N],
        "ai" => &[EY, AY],
        "gpu" => &[JH, IY, P, IY, UW],
        "cpu" => &[S, IY, P, IY, UW],
        _ => return None,
    })
}

fn word_to_phonemes(raw_word: &str, out: &mut Vec<Ph>) {
    use Ph::*;
    let word: String = raw_word
        .chars()
        .filter(|c| c.is_ascii_alphabetic())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    if word.is_empty() {
        return;
    }
    if let Some(lex) = lookup_lexicon(&word) {
        out.extend_from_slice(lex);
        return;
    }
    let b = word.as_bytes();
    let n = b.len();
    let has_magic_e = n >= 3 && b[n - 1] == b'e' && !matches!(b[n - 2], b'a' | b'e' | b'i' | b'o' | b'u');
    let mut i = 0usize;
    while i < n {
        let rem = &b[i..];
        if rem.starts_with(b"tion") {
            out.extend_from_slice(&[SH, AH, N]);
            i += 4;
            continue;
        }
        if rem.starts_with(b"sion") {
            out.extend_from_slice(&[ZH, AH, N]);
            i += 4;
            continue;
        }
        if rem.starts_with(b"ing") && i + 3 == n {
            out.extend_from_slice(&[IH, NG]);
            i += 3;
            continue;
        }
        if rem.starts_with(b"th") { out.push(TH); i += 2; continue; }
        if rem.starts_with(b"sh") { out.push(SH); i += 2; continue; }
        if rem.starts_with(b"ch") { out.push(CH); i += 2; continue; }
        if rem.starts_with(b"ph") { out.push(F);  i += 2; continue; }
        if rem.starts_with(b"ng") { out.push(NG); i += 2; continue; }
        if rem.starts_with(b"wh") { out.push(W);  i += 2; continue; }
        if rem.starts_with(b"ck") { out.push(K);  i += 2; continue; }
        if rem.starts_with(b"qu") { out.extend_from_slice(&[K, W]); i += 2; continue; }
        if rem.starts_with(b"ee") || rem.starts_with(b"ea") { out.push(IY); i += 2; continue; }
        if rem.starts_with(b"oo") { out.push(UW); i += 2; continue; }
        if rem.starts_with(b"ai") || rem.starts_with(b"ay") { out.push(EY); i += 2; continue; }
        if rem.starts_with(b"oa") { out.push(OW); i += 2; continue; }
        if rem.starts_with(b"ou") || rem.starts_with(b"ow") { out.push(AW); i += 2; continue; }
        if rem.starts_with(b"oi") || rem.starts_with(b"oy") { out.push(OY); i += 2; continue; }
        if rem.starts_with(b"ar") { out.extend_from_slice(&[AA, R]); i += 2; continue; }
        if rem.starts_with(b"or") { out.extend_from_slice(&[AO, R]); i += 2; continue; }
        if rem.starts_with(b"er") || rem.starts_with(b"ir") || rem.starts_with(b"ur") {
            out.push(ER);
            i += 2;
            continue;
        }
        // Skip silent trailing 'e'
        if i + 1 == n && b[i] == b'e' && n >= 3 {
            i += 1;
            continue;
        }
        let next_is_e_end = has_magic_e && i + 2 == n - 1;
        match b[i] {
            b'a' => out.push(if next_is_e_end { EY } else { AE }),
            b'e' => out.push(if next_is_e_end { IY } else { EH }),
            b'i' => out.push(if next_is_e_end { AY } else { IH }),
            b'o' => out.push(if next_is_e_end { OW } else { AA }),
            b'u' => out.push(if next_is_e_end { UW } else { AH }),
            b'y' => out.push(if i == 0 { Y } else { IY }),
            b'b' => out.push(B),
            b'c' => out.push(if i + 1 < n && matches!(b[i + 1], b'e' | b'i' | b'y') { S } else { K }),
            b'd' => out.push(D),
            b'f' => out.push(F),
            b'g' => out.push(if i + 1 < n && matches!(b[i + 1], b'e' | b'i' | b'y') { JH } else { G }),
            b'h' => out.push(HH),
            b'j' => out.push(JH),
            b'k' => out.push(K),
            b'l' => out.push(L),
            b'm' => out.push(M),
            b'n' => out.push(N),
            b'p' => out.push(P),
            b'r' => out.push(R),
            b's' => out.push(S),
            b't' => out.push(T),
            b'v' => out.push(V),
            b'w' => out.push(W),
            b'x' => out.extend_from_slice(&[K, S]),
            b'z' => out.push(Z),
            _ => {}
        }
        // Collapse double identical consonants (e.g. "tt", "ll")
        if i + 1 < n && b[i] == b[i + 1] && !matches!(b[i], b'a' | b'e' | b'i' | b'o' | b'u') {
            i += 2;
        } else {
            i += 1;
        }
    }
}

struct Resonator {
    y1: f32,
    y2: f32,
}

impl Resonator {
    fn new() -> Self {
        Self { y1: 0.0, y2: 0.0 }
    }

    #[inline]
    fn process(&mut self, x: f32, fc: f32, bw: f32, sr: f32) -> f32 {
        let fc_c = fc.clamp(60.0, sr * 0.44);
        let bw_c = bw.clamp(35.0, sr * 0.35);
        let r = (-PI * bw_c / sr).exp();
        let a1 = 2.0 * r * (2.0 * PI * fc_c / sr).cos();
        let a2 = -(r * r);
        let g = (1.0 - a1 - a2).max(0.01);
        let y = g * x + a1 * self.y1 + a2 * self.y2;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }
}

/// Encode `[-1.0, 1.0]` f32 mono samples as a standard 16-bit PCM RIFF `.wav` byte vector.
pub fn encode_wav_pcm16(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36 + data_bytes;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes()); // PCM chunk size
    out.extend_from_slice(&1u16.to_le_bytes());  // PCM format
    out.extend_from_slice(&1u16.to_le_bytes());  // Mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes()); // byte rate
    out.extend_from_slice(&2u16.to_le_bytes());  // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        let clamped = s.clamp(-1.0, 1.0);
        let q = (clamped * 32767.0).round() as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    out
}

/// Synthesize English text into a 22,050 Hz 16-bit mono PCM `.wav` buffer using pure-Rust
/// Klatt-style cascade formant synthesis (`0` external crates).
pub fn synthesize_wav(text: &str, voice_name: &str, speed: f32) -> (Vec<u8>, TtsStats) {
    let voice = resolve_voice(voice_name);
    let spd = speed.clamp(0.25, 4.0) * voice.rate_mult;
    let is_question = text.trim().ends_with('?');
    let norm = normalize_speech_text(text);

    // Tokenize words & punctuation pauses into phoneme timeline
    let mut phs: Vec<Ph> = Vec::new();
    for raw_tok in norm.split_whitespace() {
        let had_comma = raw_tok.ends_with(',') || raw_tok.ends_with(';') || raw_tok.ends_with(':');
        let had_stop = raw_tok.ends_with('.') || raw_tok.ends_with('!') || raw_tok.ends_with('?');
        word_to_phonemes(raw_tok, &mut phs);
        if had_stop {
            phs.push(Ph::SilLong);
        } else if had_comma {
            phs.push(Ph::SilShort);
        } else {
            phs.push(Ph::SilShort);
        }
    }
    if phs.is_empty() {
        phs.push(Ph::SilShort);
    }

    let sr = TTS_SAMPLE_RATE as f32;
    let mut acs: Vec<PhAcoustic> = phs.iter().map(|&p| acoustic(p)).collect();
    // Make inter-word SilShort shorter (~35 ms) unless adjacent to punctuation
    for (i, &p) in phs.iter().enumerate() {
        if p == Ph::SilShort {
            acs[i].dur_ms = 36.0;
        }
    }

    let total_samples: usize = acs
        .iter()
        .map(|a| ((a.dur_ms / spd) * 0.001 * sr).max(40.0) as usize)
        .sum();
    let mut pcm = Vec::with_capacity(total_samples + 512);

    let mut r1 = Resonator::new();
    let mut r2 = Resonator::new();
    let mut r3 = Resonator::new();
    let mut rn = Resonator::new();
    let mut phase = 0.0f32;
    let mut rng: u32 = 0x1357_9BDF;
    let mut prev = acs[0];
    let mut global_idx = 0usize;

    for (pi, &cur) in acs.iter().enumerate() {
        let n_samp = ((cur.dur_ms / spd) * 0.001 * sr).max(40.0) as usize;
        let trans_len = (0.018 * sr) as usize; // 18 ms smooth coarticulation ramp
        let next = acs.get(pi + 1).copied().unwrap_or(cur);

        for s in 0..n_samp {
            let u = s as f32 / n_samp as f32;
            let g_prog = global_idx as f32 / (total_samples.max(1) as f32);
            global_idx += 1;

            // Smooth coarticulation between prev -> cur -> next
            let blend_in = (s as f32 / trans_len.max(1) as f32).min(1.0);
            let f1 = (prev.f1 + (cur.f1 - prev.f1) * blend_in) * voice.vt_scale;
            let f2 = (prev.f2 + (cur.f2 - prev.f2) * blend_in) * voice.vt_scale;
            let f3 = (prev.f3 + (cur.f3 - prev.f3) * blend_in) * voice.vt_scale;
            let bw1 = prev.bw1 + (cur.bw1 - prev.bw1) * blend_in;
            let bw2 = prev.bw2 + (cur.bw2 - prev.bw2) * blend_in;
            let bw3 = prev.bw3 + (cur.bw3 - prev.bw3) * blend_in;

            // Natural intonation contour (gentle declination + question rise + micro-vibrato)
            let contour = if is_question {
                1.0 - 0.06 * g_prog + 0.24 * (g_prog * g_prog * g_prog)
            } else {
                1.08 - 0.20 * g_prog
            };
            let vibrato = 1.0 + 0.006 * (2.0 * PI * 5.2 * (global_idx as f32 / sr)).sin();
            let f0 = voice.base_f0 * contour * vibrato;

            // Rosenberg glottal pulse (open phase 42%, close phase 16% -> warm natural timbre)
            phase += f0 / sr;
            if phase >= 1.0 {
                phase -= 1.0;
            }
            let glottal = if phase < 0.42 {
                0.5 * (1.0 - (PI * phase / 0.42).cos())
            } else if phase < 0.58 {
                ((PI * (phase - 0.42)) / (2.0 * 0.16)).cos()
            } else {
                0.0
            } - 0.24; // DC removal

            // Deterministic xorshift white noise for fricatives, aspiration & stop bursts
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            let white = ((rng as f32) / (u32::MAX as f32)) * 2.0 - 1.0;

            // Stop consonant envelope: closure (first 55%) -> plosive burst (55..85%) -> release
            let (v_amp, n_amp) = if cur.is_stop {
                if u < 0.55 {
                    (cur.voiced * 0.25, 0.0)
                } else if u < 0.85 {
                    let burst = 1.0 - ((u - 0.55) / 0.30);
                    (cur.voiced * 0.7, cur.noise * (0.4 + 0.9 * burst))
                } else {
                    (next.voiced * 0.5, cur.noise * 0.15)
                }
            } else {
                let env = (s as f32 / 80.0).min(1.0) * (((n_samp - s) as f32) / 80.0).min(1.0);
                let amp_v = cur.voiced * (0.35 + 0.65 * env);
                let amp_n = cur.noise * (0.25 + 0.75 * env) + voice.breathiness * amp_v;
                (amp_v, amp_n)
            };

            let src_v = glottal * v_amp;
            // Cascade 3-formant vocal tract filter
            let y1 = r1.process(src_v, f1, bw1, sr);
            let y2 = r2.process(y1, f2, bw2, sr);
            let y3 = r3.process(y2, f3, bw3, sr);
            // Parallel filtered fricative/burst branch
            let yn = rn.process(white * n_amp, cur.n_fc * voice.vt_scale.sqrt(), cur.n_bw, sr);

            let sample = (y3 * 2.2 + yn * 0.55).tanh() * 0.85;
            pcm.push(sample);
        }
        prev = cur;
    }

    // Normalize peak to -1.2 dBFS (0.87) for consistent playback volume
    let peak = pcm.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    if peak > 1e-4 {
        let g = 0.87 / peak;
        for s in &mut pcm {
            *s *= g;
        }
    }

    let wav = encode_wav_pcm16(&pcm, TTS_SAMPLE_RATE);
    let stats = TtsStats {
        sample_rate: TTS_SAMPLE_RATE,
        samples: pcm.len(),
        duration_s: pcm.len() as f64 / TTS_SAMPLE_RATE as f64,
        phonemes: phs.len(),
        voice: voice.name.to_string(),
    };
    (wav, stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tts_synthesizes_valid_wav_and_distinct_voices() {
        let (wav_alloy, st_a) = synthesize_wav("Hello world! The capital of France is Paris.", "alloy", 1.0);
        assert_eq!(&wav_alloy[0..4], b"RIFF");
        assert_eq!(&wav_alloy[8..12], b"WAVE");
        assert!(st_a.duration_s > 1.2 && st_a.duration_s < 8.0);
        assert!(st_a.phonemes >= 20);

        let (wav_onyx, st_o) = synthesize_wav("42 percent ready.", "onyx", 1.0);
        let (wav_nova, st_n) = synthesize_wav("42 percent ready.", "nova", 1.5);
        assert_eq!(st_o.voice, "onyx");
        assert_eq!(st_n.voice, "nova");
        assert!(st_n.duration_s < st_o.duration_s, "1.5x speed should produce shorter WAV");
        assert_ne!(wav_onyx[44..200], wav_nova[44..200]);

        // Verify audible non-clipped RMS energy
        let mut sq = 0.0f64;
        let mut n = 0usize;
        for ch in wav_alloy[44..].chunks_exact(2) {
            let s = i16::from_le_bytes([ch[0], ch[1]]) as f64 / 32768.0;
            sq += s * s;
            n += 1;
        }
        let rms = (sq / n.max(1) as f64).sqrt();
        assert!(rms > 0.05 && rms < 0.75, "unexpected speech RMS: {rms}");
    }
}
