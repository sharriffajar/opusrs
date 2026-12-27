use std::fmt;

/// Error type for Opus packet parsing, framing, Ogg Opus headers, and CELT coding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OpusError {
    /// Input buffer was empty when data was required.
    EmptyPacket,
    /// Input buffer ended before the expected field or payload completed.
    Truncated,
    /// Invalid or unsupported Opus TOC/frame-code structure.
    InvalidToc(String),
    /// Invalid packet framing (length overflow, too many frames, >120 ms, bad padding).
    InvalidPacket(String),
    /// Invalid RFC 7845 `OpusHead` or `OpusTags` header or Ogg page.
    InvalidHeader(String),
    /// Allocation or parameter exceeded safety bounds.
    LimitExceeded(String),
    /// Invalid encoder/decoder configuration (channels, frame size, bitrate, buffer length).
    InvalidArgument(String),
    /// Range coder or bitstream corruption detected during decoding.
    BitstreamCorrupt,
}

impl fmt::Display for OpusError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyPacket => write!(f, "empty Opus packet"),
            Self::Truncated => write!(f, "truncated Opus data"),
            Self::InvalidToc(msg) => write!(f, "invalid Opus TOC: {msg}"),
            Self::InvalidPacket(msg) => write!(f, "invalid Opus packet: {msg}"),
            Self::InvalidHeader(msg) => write!(f, "invalid Ogg Opus header: {msg}"),
            Self::LimitExceeded(msg) => write!(f, "limit exceeded: {msg}"),
            Self::InvalidArgument(msg) => write!(f, "invalid argument: {msg}"),
            Self::BitstreamCorrupt => write!(f, "corrupt range-coded bitstream"),
        }
    }
}

impl std::error::Error for OpusError {}
