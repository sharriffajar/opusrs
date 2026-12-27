//! Minimal `wasm32-unknown-unknown` WASM inspector and CELT round-trip demo for `opusrs`.

use std::f32::consts::PI;

use opusrs_core::{compute_snr_db, CeltDecoder, CeltEncoder, FrameSize, Toc};

/// Packed TOC descriptor returned to JavaScript:
/// bits 0..5: config (0..31)
/// bits 5..7: mode (0=SILK, 1=Hybrid, 2=CELT)
/// bits 7..10: bandwidth (0=NB, 1=MB, 2=WB, 3=SWB, 4=FB)
/// bit 10: stereo (0/1)
/// bits 11..13: frame_code (0..3)
/// bits 13..29: frame_samples_48k
#[no_mangle]
pub extern "C" fn opusrs_wasm_inspect_toc(byte: u8) -> u32 {
    let toc = Toc::parse(byte);
    let (mode, bw, fs) = toc.config_info();
    (toc.config as u32)
        | ((mode as u32) << 5)
        | ((bw as u32) << 7)
        | ((u32::from(toc.stereo)) << 10)
        | ((toc.frame_code as u32) << 11)
        | ((fs.samples_48k() as u32) << 13)
}

/// Runs a self-contained 48 kHz mono CELT encode/decode round-trip in WASM.
/// Returns the measured SNR in dB (or negative on error).
#[no_mangle]
pub extern "C" fn opusrs_wasm_celt_roundtrip_snr(bitrate_bps: u32, freq_hz: f32) -> f32 {
    let mut enc = match CeltEncoder::new(1, FrameSize::Ms20, bitrate_bps) {
        Ok(e) => e,
        Err(_) => return -1.0,
    };
    let mut dec = match CeltDecoder::new(1, FrameSize::Ms20) {
        Ok(d) => d,
        Err(_) => return -2.0,
    };
    let n = enc.frame_size();
    let delay = enc.pre_skip() as usize;
    let frames = 10usize;
    let freq = freq_hz.clamp(80.0, 12_000.0);
    let input: Vec<f32> = (0..frames * n)
        .map(|i| 0.5 * (2.0 * PI * freq * i as f32 / 48_000.0).sin())
        .collect();
    let mut out = Vec::with_capacity(frames * n);
    for f in 0..frames {
        let pkt = match enc.encode_packet(&input[f * n..(f + 1) * n]) {
            Ok(p) => p,
            Err(_) => return -3.0,
        };
        let pcm = match dec.decode_packet(&pkt) {
            Ok(p) => p,
            Err(_) => return -4.0,
        };
        out.extend_from_slice(&pcm);
    }
    compute_snr_db(&input[2 * n..7 * n], &out[2 * n + delay..7 * n + delay]) as f32
}

/// Returns the encoded single-frame byte size for a 20 ms mono CELT frame at `bitrate_bps`.
#[no_mangle]
pub extern "C" fn opusrs_wasm_frame_bytes(bitrate_bps: u32) -> u32 {
    let clamped = bitrate_bps.clamp(16_000, 510_000);
    ((clamped as u64 * 960) / (8 * 48_000)).clamp(12, 1275) as u32 + 1
}
