//! C ABI layer (`libopusrs.so.0`) for `opusrs`.
//!
//! All exported `opusrs_*` symbols validate pointers for null and wrap Rust calls
//! in `std::panic::catch_unwind` so panics never unwind across FFI boundaries.

use std::ffi::{c_char, c_int};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

use opusrs_core::{parse_packet, CeltDecoder, CeltEncoder, FrameSize, OpusHead, Toc};

static VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();

/// Decoded Opus TOC metadata for C callers.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct OpusrsTocInfo {
    /// Configuration index (`0..=31`).
    pub config: u8,
    /// Mode (`0 = SILK-only`, `1 = Hybrid`, `2 = CELT-only`).
    pub mode: u8,
    /// Bandwidth (`0 = NB`, `1 = MB`, `2 = WB`, `3 = SWB`, `4 = FB`).
    pub bandwidth: u8,
    /// Channel count (`1` or `2`).
    pub channels: u8,
    /// Frame code (`0..=3`).
    pub frame_code: u8,
    /// Reserved alignment byte.
    pub reserved: [u8; 3],
    /// Single-frame duration in 48 kHz samples.
    pub frame_samples_48k: u32,
}

/// Decoded RFC 7845 `OpusHead` metadata for C callers.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct OpusrsHeadInfo {
    /// Header version byte.
    pub version: u8,
    /// Channel count.
    pub channel_count: u8,
    /// Mapping family (`0`, `1`, or `255`).
    pub mapping_family: u8,
    /// Stream count.
    pub stream_count: u8,
    /// Coupled stream count.
    pub coupled_count: u8,
    /// Reserved alignment byte.
    pub reserved: u8,
    /// Pre-skip in 48 kHz samples.
    pub pre_skip: u16,
    /// Output gain in Q7.8 dB.
    pub output_gain: i16,
    /// Padding.
    pub pad: u16,
    /// Input sample rate in Hz.
    pub input_sample_rate: u32,
}

/// Opaque CELT encoder handle.
pub struct OpusrsEncoder {
    inner: CeltEncoder,
}

/// Opaque CELT decoder handle.
pub struct OpusrsDecoder {
    inner: CeltDecoder,
}

fn frame_size_from_samples(samples: c_int) -> Option<FrameSize> {
    match samples {
        120 => Some(FrameSize::Ms2_5),
        240 => Some(FrameSize::Ms5),
        480 => Some(FrameSize::Ms10),
        960 => Some(FrameSize::Ms20),
        _ => None,
    }
}

/// Returns a null-terminated semantic version string for `opusrs`.
#[no_mangle]
pub extern "C" fn opusrs_version() -> *const c_char {
    VERSION_CSTR.as_ptr().cast::<c_char>()
}

/// Parses an Opus TOC byte into `OpusrsTocInfo`. Returns `0` on success, negative on error.
///
/// # Safety
/// `out` must be null or a valid, aligned writable pointer to `OpusrsTocInfo`.
#[no_mangle]
pub unsafe extern "C" fn opusrs_toc_parse(byte: u8, out: *mut OpusrsTocInfo) -> c_int {
    if out.is_null() {
        return -1;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let toc = Toc::parse(byte);
        let (mode, bw, fs) = toc.config_info();
        let info = OpusrsTocInfo {
            config: toc.config,
            mode: mode as u8,
            bandwidth: bw as u8,
            channels: toc.channels(),
            frame_code: toc.frame_code,
            reserved: [0; 3],
            frame_samples_48k: fs.samples_48k() as u32,
        };
        unsafe {
            *out = info;
        }
        0
    }))
    .unwrap_or(-2)
}

/// Builds an Opus TOC byte from `(config, stereo, frame_code)`. Returns `0..=255` or negative on error.
#[no_mangle]
pub extern "C" fn opusrs_toc_build(config: u8, stereo: u8, frame_code: u8) -> c_int {
    catch_unwind(|| match Toc::from_parts(config, stereo != 0, frame_code) {
        Ok(toc) => toc.to_byte() as c_int,
        Err(_) => -1,
    })
    .unwrap_or(-2)
}

/// Returns the number of frames in an Opus packet, or negative on error.
///
/// # Safety
/// `data` must be null or point to at least `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn opusrs_packet_frame_count(data: *const u8, len: usize) -> c_int {
    if data.is_null() || len == 0 {
        return -1;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let buf = unsafe { slice::from_raw_parts(data, len) };
        match parse_packet(buf) {
            Ok(pkt) => pkt.frames.len() as c_int,
            Err(_) => -1,
        }
    }))
    .unwrap_or(-2)
}

/// Returns the total duration of an Opus packet in 48 kHz samples, or negative on error.
///
/// # Safety
/// `data` must be null or point to at least `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn opusrs_packet_duration_samples(data: *const u8, len: usize) -> c_int {
    if data.is_null() || len == 0 {
        return -1;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let buf = unsafe { slice::from_raw_parts(data, len) };
        match parse_packet(buf) {
            Ok(pkt) => pkt.total_samples_48k as c_int,
            Err(_) => -1,
        }
    }))
    .unwrap_or(-2)
}

/// Parses an RFC 7845 `OpusHead` packet into `OpusrsHeadInfo`. Returns `0` on success.
///
/// # Safety
/// `data` must be null or point to `len` readable bytes; `out` must be null or writable.
#[no_mangle]
pub unsafe extern "C" fn opusrs_head_parse(
    data: *const u8,
    len: usize,
    out: *mut OpusrsHeadInfo,
) -> c_int {
    if data.is_null() || out.is_null() || len == 0 {
        return -1;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let buf = unsafe { slice::from_raw_parts(data, len) };
        let head = match OpusHead::parse(buf) {
            Ok(h) => h,
            Err(_) => return -1,
        };
        let info = OpusrsHeadInfo {
            version: head.version,
            channel_count: head.channel_count,
            mapping_family: head.mapping_family,
            stream_count: head.stream_count,
            coupled_count: head.coupled_count,
            reserved: 0,
            pre_skip: head.pre_skip,
            output_gain: head.output_gain,
            pad: 0,
            input_sample_rate: head.input_sample_rate,
        };
        unsafe {
            *out = info;
        }
        0
    }))
    .unwrap_or(-2)
}

/// Creates a 48 kHz CELT-only encoder. Returns null on invalid arguments.
#[no_mangle]
pub extern "C" fn opusrs_encoder_create(
    channels: c_int,
    frame_samples: c_int,
    bitrate_bps: u32,
) -> *mut OpusrsEncoder {
    catch_unwind(|| {
        let fs = match frame_size_from_samples(frame_samples) {
            Some(f) => f,
            None => return std::ptr::null_mut(),
        };
        if channels != 1 && channels != 2 {
            return std::ptr::null_mut();
        }
        match CeltEncoder::new(channels as usize, fs, bitrate_bps) {
            Ok(inner) => Box::into_raw(Box::new(OpusrsEncoder { inner })),
            Err(_) => std::ptr::null_mut(),
        }
    })
    .unwrap_or(std::ptr::null_mut())
}

/// Destroys an encoder created by `opusrs_encoder_create`.
///
/// # Safety
/// `enc` must be null or a unique pointer returned by `opusrs_encoder_create`.
#[no_mangle]
pub unsafe extern "C" fn opusrs_encoder_destroy(enc: *mut OpusrsEncoder) {
    if enc.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
        drop(Box::from_raw(enc));
    }));
}

/// Encodes one interleaved f32 frame into `out_data`. Returns packet length or negative on error.
///
/// # Safety
/// `enc` must be valid or null; `pcm` must hold `frame_samples * channels` f32 values;
/// `out_data` must be writable for at least `out_cap` bytes.
#[no_mangle]
pub unsafe extern "C" fn opusrs_encoder_encode_f32(
    enc: *mut OpusrsEncoder,
    pcm: *const f32,
    frame_samples: c_int,
    out_data: *mut u8,
    out_cap: usize,
) -> c_int {
    if enc.is_null() || pcm.is_null() || out_data.is_null() || frame_samples <= 0 {
        return -1;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let enc_ref = unsafe { &mut (*enc).inner };
        let samples = (frame_samples as usize).saturating_mul(enc_ref.channels());
        let pcm_slice = unsafe { slice::from_raw_parts(pcm, samples) };
        let pkt = match enc_ref.encode_packet(pcm_slice) {
            Ok(p) => p,
            Err(_) => return -1,
        };
        if pkt.len() > out_cap {
            return -3;
        }
        unsafe {
            std::ptr::copy_nonoverlapping(pkt.as_ptr(), out_data, pkt.len());
        }
        pkt.len() as c_int
    }))
    .unwrap_or(-2)
}

/// Creates a 48 kHz CELT-only decoder. Returns null on invalid arguments.
#[no_mangle]
pub extern "C" fn opusrs_decoder_create(
    channels: c_int,
    frame_samples: c_int,
) -> *mut OpusrsDecoder {
    catch_unwind(|| {
        let fs = match frame_size_from_samples(frame_samples) {
            Some(f) => f,
            None => return std::ptr::null_mut(),
        };
        if channels != 1 && channels != 2 {
            return std::ptr::null_mut();
        }
        match CeltDecoder::new(channels as usize, fs) {
            Ok(inner) => Box::into_raw(Box::new(OpusrsDecoder { inner })),
            Err(_) => std::ptr::null_mut(),
        }
    })
    .unwrap_or(std::ptr::null_mut())
}

/// Destroys a decoder created by `opusrs_decoder_create`.
///
/// # Safety
/// `dec` must be null or a unique pointer returned by `opusrs_decoder_create`.
#[no_mangle]
pub unsafe extern "C" fn opusrs_decoder_destroy(dec: *mut OpusrsDecoder) {
    if dec.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
        drop(Box::from_raw(dec));
    }));
}

/// Decodes one Opus packet into interleaved f32 samples. Returns samples per channel or negative on error.
///
/// # Safety
/// `dec` must be valid or null; `data` must hold `len` readable bytes;
/// `out_pcm` must be writable for at least `out_frame_cap * channels` f32 values.
#[no_mangle]
pub unsafe extern "C" fn opusrs_decoder_decode_f32(
    dec: *mut OpusrsDecoder,
    data: *const u8,
    len: usize,
    out_pcm: *mut f32,
    out_frame_cap: usize,
) -> c_int {
    if dec.is_null() || data.is_null() || out_pcm.is_null() || len == 0 {
        return -1;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let dec_ref = unsafe { &mut (*dec).inner };
        let buf = unsafe { slice::from_raw_parts(data, len) };
        let pcm = match dec_ref.decode_packet(buf) {
            Ok(p) => p,
            Err(_) => return -1,
        };
        let frames_out = pcm.len() / dec_ref.channels();
        if frames_out > out_frame_cap {
            return -3;
        }
        unsafe {
            std::ptr::copy_nonoverlapping(pcm.as_ptr(), out_pcm, pcm.len());
        }
        frames_out as c_int
    }))
    .unwrap_or(-2)
}
