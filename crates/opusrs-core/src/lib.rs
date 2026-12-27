#![forbid(unsafe_code)]
//! Zero-dependency pure-Rust RFC 6716 Opus core:
//! - Section 4.1 arithmetic range encoder/decoder with raw bits
//! - Sections 3.1-3.2 TOC and packet framing (all 32 configs, frame codes 0/1/2/3)
//! - RFC 7845 `OpusHead` and `OpusTags` headers + Ogg page reader/writer
//! - CELT 48 kHz 21-band layout, Vorbis/CELT sine-power window, fast mixed-radix
//!   MDCT/IMDCT, coarse/fine energy quantization, and CELT-only frame codec.

pub mod celt;
pub mod error;
pub mod ogg;
pub mod range;
pub mod toc;

pub use celt::{
    celt_overlap_window, compute_band_energies, compute_snr_db, ebands_for_lm, mid_side_to_stereo,
    stereo_to_mid_side, CeltDecoder, CeltEncoder, CeltMdct, CELT_OVERLAP, NB_BANDS_48K,
};
pub use error::OpusError;
pub use ogg::{
    extract_ogg_packets, ogg_crc32, parse_ogg_pages, write_ogg_opus, write_ogg_page, OggPage,
    OpusHead, OpusTags,
};
pub use range::{ec_ilog, RangeDecoder, RangeEncoder};
pub use toc::{
    build_packet, decode_opus_len, encode_opus_len, parse_packet, Bandwidth, FrameSize, Mode,
    ParsedPacket, Toc, CONFIG_TABLE, MAX_FRAMES_PER_PACKET, MAX_FRAME_BYTES,
    MAX_PACKET_SAMPLES_48K,
};
