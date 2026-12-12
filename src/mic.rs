//! Zero-dependency native microphone capture (`v0.24.0`, `0` external crates).
//!
//! On Windows, dynamically links `winmm.dll` (`waveIn*` MME PCM16 capture API) to record
//! `16 kHz` mono 16-bit PCM directly into a RIFF WAV byte buffer for `bitnet-tryte voice --mic`.
//! On non-Windows targets, provides a clean diagnostic probe and fallback message.

/// Wrap raw 16-bit little-endian mono PCM bytes into a standard 44-byte RIFF/WAVE file.
pub fn encode_pcm16_wav(pcm_bytes: &[u8], sample_rate: u32) -> Vec<u8> {
    let data_len = (pcm_bytes.len() & !1) as u32;
    let byte_rate = sample_rate * 2;
    let riff_size = 36u32.saturating_add(data_len);
    let mut out = Vec::with_capacity(44 + data_len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes()); // PCM chunk size
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM format
    out.extend_from_slice(&1u16.to_le_bytes()); // Mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes()); // Block align
    out.extend_from_slice(&16u16.to_le_bytes()); // Bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend_from_slice(&pcm_bytes[..data_len as usize]);
    out
}

/// Compute normalized RMS amplitude `[0.0, 1.0]` of a little-endian PCM16 buffer.
pub fn pcm16_rms(pcm_bytes: &[u8]) -> f32 {
    let n = pcm_bytes.len() / 2;
    if n == 0 {
        return 0.0;
    }
    let mut sum_sq = 0.0f64;
    for c in pcm_bytes.chunks_exact(2) {
        let s = i16::from_le_bytes([c[0], c[1]]) as f64 / 32768.0;
        sum_sq += s * s;
    }
    (sum_sq / n as f64).sqrt() as f32
}

#[cfg(windows)]
mod win_mic {
    use super::encode_pcm16_wav;
    use std::ffi::c_void;
    use std::ptr;
    use std::time::{Duration, Instant};

    type HWAVEIN = *mut c_void;
    type MMRESULT = u32;

    const MMSYSERR_NOERROR: MMRESULT = 0;
    const WAVE_MAPPER: u32 = u32::MAX;
    const WAVE_FORMAT_PCM: u16 = 1;
    const CALLBACK_NULL: u32 = 0;
    const WHDR_DONE: u32 = 0x0000_0001;

    #[repr(C)]
    struct WaveFormatEx {
        w_format_tag: u16,
        n_channels: u16,
        n_samples_per_sec: u32,
        n_avg_bytes_per_sec: u32,
        n_block_align: u16,
        w_bits_per_sample: u16,
        cb_size: u16,
    }

    #[repr(C)]
    struct WaveHdr {
        lp_data: *mut u8,
        dw_buffer_length: u32,
        dw_bytes_recorded: u32,
        dw_user: usize,
        dw_flags: u32,
        dw_loops: u32,
        lp_next: *mut c_void,
        reserved: usize,
    }

    #[repr(C)]
    struct WaveInCapsA {
        w_mid: u16,
        w_pid: u16,
        v_driver_version: u32,
        sz_pname: [u8; 32],
        dw_formats: u32,
        w_channels: u16,
        w_reserved1: u16,
    }

    #[link(name = "winmm")]
    extern "system" {
        fn waveInGetNumDevs() -> u32;
        fn waveInGetDevCapsA(device_id: usize, caps: *mut WaveInCapsA, size: u32) -> MMRESULT;
        fn waveInOpen(
            phwi: *mut HWAVEIN,
            device_id: u32,
            pwfx: *const WaveFormatEx,
            dw_callback: usize,
            dw_instance: usize,
            fdw_open: u32,
        ) -> MMRESULT;
        fn waveInPrepareHeader(hwi: HWAVEIN, pwh: *mut WaveHdr, cbwh: u32) -> MMRESULT;
        fn waveInAddBuffer(hwi: HWAVEIN, pwh: *mut WaveHdr, cbwh: u32) -> MMRESULT;
        fn waveInStart(hwi: HWAVEIN) -> MMRESULT;
        fn waveInStop(hwi: HWAVEIN) -> MMRESULT;
        fn waveInReset(hwi: HWAVEIN) -> MMRESULT;
        fn waveInUnprepareHeader(hwi: HWAVEIN, pwh: *mut WaveHdr, cbwh: u32) -> MMRESULT;
        fn waveInClose(hwi: HWAVEIN) -> MMRESULT;
    }

    pub fn probe_devices() -> Vec<String> {
        let mut out = Vec::new();
        unsafe {
            let n = waveInGetNumDevs();
            for i in 0..n {
                let mut caps: WaveInCapsA = std::mem::zeroed();
                let rc = waveInGetDevCapsA(i as usize, &mut caps, std::mem::size_of::<WaveInCapsA>() as u32);
                if rc == MMSYSERR_NOERROR {
                    let len = caps.sz_pname.iter().position(|&b| b == 0).unwrap_or(caps.sz_pname.len());
                    out.push(String::from_utf8_lossy(&caps.sz_pname[..len]).trim().to_string());
                }
            }
        }
        out
    }

    pub fn record_wav_16k(seconds: f32) -> Result<Vec<u8>, String> {
        let secs = seconds.clamp(0.5, 30.0);
        const SAMPLE_RATE: u32 = 16_000;
        let n_bytes = ((secs * SAMPLE_RATE as f32) as usize) * 2;
        let mut pcm = vec![0u8; n_bytes];
        let wfx = WaveFormatEx {
            w_format_tag: WAVE_FORMAT_PCM,
            n_channels: 1,
            n_samples_per_sec: SAMPLE_RATE,
            n_avg_bytes_per_sec: SAMPLE_RATE * 2,
            n_block_align: 2,
            w_bits_per_sample: 16,
            cb_size: 0,
        };
        unsafe {
            if waveInGetNumDevs() == 0 {
                return Err("no Windows microphone input device found (waveInGetNumDevs == 0)".into());
            }
            let mut hwi: HWAVEIN = ptr::null_mut();
            let rc = waveInOpen(&mut hwi, WAVE_MAPPER, &wfx, 0, 0, CALLBACK_NULL);
            if rc != MMSYSERR_NOERROR || hwi.is_null() {
                return Err(format!("waveInOpen failed (MMRESULT={rc})"));
            }
            let mut hdr = WaveHdr {
                lp_data: pcm.as_mut_ptr(),
                dw_buffer_length: n_bytes as u32,
                dw_bytes_recorded: 0,
                dw_user: 0,
                dw_flags: 0,
                dw_loops: 0,
                lp_next: ptr::null_mut(),
                reserved: 0,
            };
            let hdr_sz = std::mem::size_of::<WaveHdr>() as u32;
            let rc = waveInPrepareHeader(hwi, &mut hdr, hdr_sz);
            if rc != MMSYSERR_NOERROR {
                let _ = waveInClose(hwi);
                return Err(format!("waveInPrepareHeader failed (MMRESULT={rc})"));
            }
            let rc = waveInAddBuffer(hwi, &mut hdr, hdr_sz);
            if rc != MMSYSERR_NOERROR {
                let _ = waveInUnprepareHeader(hwi, &mut hdr, hdr_sz);
                let _ = waveInClose(hwi);
                return Err(format!("waveInAddBuffer failed (MMRESULT={rc})"));
            }
            let rc = waveInStart(hwi);
            if rc != MMSYSERR_NOERROR {
                let _ = waveInUnprepareHeader(hwi, &mut hdr, hdr_sz);
                let _ = waveInClose(hwi);
                return Err(format!("waveInStart failed (MMRESULT={rc})"));
            }

            let t0 = Instant::now();
            let max_wait = Duration::from_secs_f32(secs + 0.5);
            while (ptr::read_volatile(&hdr.dw_flags) & WHDR_DONE) == 0 && t0.elapsed() < max_wait {
                std::thread::sleep(Duration::from_millis(25));
            }
            let _ = waveInStop(hwi);
            let _ = waveInReset(hwi);
            let recorded = (ptr::read_volatile(&hdr.dw_bytes_recorded) as usize).min(pcm.len());
            let _ = waveInUnprepareHeader(hwi, &mut hdr, hdr_sz);
            let _ = waveInClose(hwi);
            let used = if recorded >= 320 { recorded } else { pcm.len() };
            Ok(encode_pcm16_wav(&pcm[..used], SAMPLE_RATE))
        }
    }
}

/// List available OS microphone capture devices (Windows `winmm.dll` waveIn; empty on other platforms).
pub fn probe_mic_devices() -> Vec<String> {
    #[cfg(windows)]
    {
        win_mic::probe_devices()
    }
    #[cfg(not(windows))]
    {
        Vec::new()
    }
}

/// Record `seconds` of `16 kHz` mono PCM16 audio from the default OS microphone into a WAV buffer.
pub fn record_mic_wav(seconds: f32) -> Result<Vec<u8>, String> {
    #[cfg(windows)]
    {
        win_mic::record_wav_16k(seconds)
    }
    #[cfg(not(windows))]
    {
        let _ = seconds;
        Err("live --mic capture uses native Windows winmm.dll waveIn; pass a .wav file on this OS (e.g. `arecord -f S16_LE -r 16000 -c 1 in.wav && bitnet-tryte voice in.wav`)".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pcm16_wav_header_and_rms_roundtrip() {
        // 1600 samples (0.1 s @ 16 kHz) of a 440 Hz sine wave
        let mut pcm = Vec::with_capacity(3200);
        for i in 0..1600usize {
            let v = ((2.0 * std::f32::consts::PI * 440.0 * (i as f32) / 16000.0).sin() * 16384.0) as i16;
            pcm.extend_from_slice(&v.to_le_bytes());
        }
        let rms = pcm16_rms(&pcm);
        assert!((rms - 0.3535).abs() < 0.02, "expected ~0.3535 RMS, got {rms}");
        let wav = encode_pcm16_wav(&pcm, 16_000);
        assert_eq!(wav.len(), 44 + 3200);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(u32::from_le_bytes([wav[24], wav[25], wav[26], wav[27]]), 16_000);
        assert_eq!(u32::from_le_bytes([wav[40], wav[41], wav[42], wav[43]]), 3200);
    }

    #[test]
    fn mic_device_probe_does_not_panic() {
        let devs = probe_mic_devices();
        eprintln!("[mic test] detected {} microphone input(s): {:?}", devs.len(), devs);
    }
}
