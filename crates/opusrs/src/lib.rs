#![forbid(unsafe_code)]
//! Safe pure-Rust RFC 6716 Opus (CELT-only) encoder, decoder, TOC/packet framing,
//! and RFC 7845 Ogg Opus header/container API.

pub use opusrs_core::{
    build_packet, celt_overlap_window, compute_snr_db, ebands_for_lm, extract_ogg_packets,
    mid_side_to_stereo, parse_ogg_pages, parse_packet, stereo_to_mid_side, write_ogg_opus,
    Bandwidth, CeltDecoder, CeltEncoder, CeltMdct, FrameSize, Mode, OggPage, OpusError, OpusHead,
    OpusTags, ParsedPacket, RangeDecoder, RangeEncoder, RfcCeltEncoder, Toc, CELT_OVERLAP,
    NB_BANDS_48K, RFC_CELT_FB_20MS_MONO_CONFIG, RFC_FRAME_SIZE,
};

/// Library version string.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// High-level safe Opus (CELT-only, 48 kHz) encoder wrapper.
#[derive(Debug, Clone)]
pub struct Encoder {
    inner: CeltEncoder,
}

impl Encoder {
    /// Creates a new 48 kHz CELT-only Opus encoder.
    pub fn new(
        channels: usize,
        frame_size: FrameSize,
        bitrate_bps: u32,
    ) -> Result<Self, OpusError> {
        Ok(Self {
            inner: CeltEncoder::new(channels, frame_size, bitrate_bps)?,
        })
    }

    /// Frame size in samples per channel.
    #[inline]
    pub fn frame_size(&self) -> usize {
        self.inner.frame_size()
    }

    /// Channel count (`1` or `2`).
    #[inline]
    pub fn channels(&self) -> usize {
        self.inner.channels()
    }

    /// Encoder lookahead / pre-skip in 48 kHz samples.
    #[inline]
    pub fn pre_skip(&self) -> u16 {
        self.inner.pre_skip()
    }

    /// Encodes one interleaved f32 PCM frame into an RFC 6716 Opus packet.
    pub fn encode(&mut self, pcm_interleaved: &[f32]) -> Result<Vec<u8>, OpusError> {
        self.inner.encode_packet(pcm_interleaved)
    }
}

/// High-level safe Opus (CELT-only, 48 kHz) decoder wrapper.
#[derive(Debug, Clone)]
pub struct Decoder {
    inner: CeltDecoder,
}

impl Decoder {
    /// Creates a new 48 kHz CELT-only Opus decoder.
    pub fn new(channels: usize, frame_size: FrameSize) -> Result<Self, OpusError> {
        Ok(Self {
            inner: CeltDecoder::new(channels, frame_size)?,
        })
    }

    /// Frame size in samples per channel.
    #[inline]
    pub fn frame_size(&self) -> usize {
        self.inner.frame_size()
    }

    /// Channel count (`1` or `2`).
    #[inline]
    pub fn channels(&self) -> usize {
        self.inner.channels()
    }

    /// Decodes an RFC 6716 Opus packet into interleaved f32 PCM samples.
    pub fn decode(&mut self, packet: &[u8]) -> Result<Vec<u8>, OpusError> {
        let pcm = self.inner.decode_packet(packet)?;
        let mut bytes = Vec::with_capacity(pcm.len() * 4);
        for s in pcm {
            bytes.extend_from_slice(&s.to_le_bytes());
        }
        Ok(bytes)
    }

    /// Decodes an RFC 6716 Opus packet into interleaved `f32` PCM samples.
    pub fn decode_f32(&mut self, packet: &[u8]) -> Result<Vec<f32>, OpusError> {
        self.inner.decode_packet(packet)
    }
}
