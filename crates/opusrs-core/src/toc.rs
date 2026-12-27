//! RFC 6716 Sections 3.1 and 3.2: Table of Contents (TOC) and packet framing.

use crate::error::OpusError;

/// Maximum number of frames allowed in a single Opus packet (RFC 6716 Section 3.2.5).
pub const MAX_FRAMES_PER_PACKET: usize = 48;

/// Maximum total duration of an Opus packet in 48 kHz samples (120 ms).
pub const MAX_PACKET_SAMPLES_48K: usize = 5760;

/// Maximum single frame size accepted by packet builders (safety cap).
pub const MAX_FRAME_BYTES: usize = 1275;

/// Opus coding mode (RFC 6716 Section 3.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Mode {
    /// SILK-only mode (speech-optimized, configs 0..=11).
    SilkOnly = 0,
    /// Hybrid SILK + CELT mode (configs 12..=15).
    Hybrid = 1,
    /// CELT-only mode (general audio, configs 16..=31).
    CeltOnly = 2,
}

impl Mode {
    /// Human-readable mode label.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SilkOnly => "SILK-only",
            Self::Hybrid => "Hybrid",
            Self::CeltOnly => "CELT-only",
        }
    }
}

/// Opus audio bandwidth (RFC 6716 Section 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Bandwidth {
    /// Narrowband: 4 kHz audio bandwidth (8 kHz sample rate).
    Narrow = 0,
    /// Mediumband: 6 kHz audio bandwidth (12 kHz sample rate).
    Medium = 1,
    /// Wideband: 8 kHz audio bandwidth (16 kHz sample rate).
    Wide = 2,
    /// Super-wideband: 12 kHz audio bandwidth (24 kHz sample rate).
    SuperWide = 3,
    /// Fullband: 20 kHz audio bandwidth (48 kHz sample rate).
    Full = 4,
}

impl Bandwidth {
    /// Human-readable bandwidth label.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Narrow => "NB",
            Self::Medium => "MB",
            Self::Wide => "WB",
            Self::SuperWide => "SWB",
            Self::Full => "FB",
        }
    }

    /// Effective sampling rate in Hz.
    pub fn sample_rate_hz(self) -> u32 {
        match self {
            Self::Narrow => 8_000,
            Self::Medium => 12_000,
            Self::Wide => 16_000,
            Self::SuperWide => 24_000,
            Self::Full => 48_000,
        }
    }
}

/// Opus frame duration (RFC 6716 Section 3.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FrameSize {
    /// 2.5 ms (120 samples at 48 kHz).
    Ms2_5 = 0,
    /// 5 ms (240 samples at 48 kHz).
    Ms5 = 1,
    /// 10 ms (480 samples at 48 kHz).
    Ms10 = 2,
    /// 20 ms (960 samples at 48 kHz).
    Ms20 = 3,
    /// 40 ms (1920 samples at 48 kHz).
    Ms40 = 4,
    /// 60 ms (2880 samples at 48 kHz).
    Ms60 = 5,
}

impl FrameSize {
    /// Frame duration in samples at 48 kHz.
    pub fn samples_48k(self) -> usize {
        match self {
            Self::Ms2_5 => 120,
            Self::Ms5 => 240,
            Self::Ms10 => 480,
            Self::Ms20 => 960,
            Self::Ms40 => 1920,
            Self::Ms60 => 2880,
        }
    }

    /// Frame duration in milliseconds.
    pub fn duration_ms(self) -> f32 {
        match self {
            Self::Ms2_5 => 2.5,
            Self::Ms5 => 5.0,
            Self::Ms10 => 10.0,
            Self::Ms20 => 20.0,
            Self::Ms40 => 40.0,
            Self::Ms60 => 60.0,
        }
    }

    /// CELT log-size parameter `lm` (0..=3) for 2.5/5/10/20 ms frames.
    pub fn celt_lm(self) -> Option<usize> {
        match self {
            Self::Ms2_5 => Some(0),
            Self::Ms5 => Some(1),
            Self::Ms10 => Some(2),
            Self::Ms20 => Some(3),
            Self::Ms40 | Self::Ms60 => None,
        }
    }
}

/// All 32 RFC 6716 Table 2 configurations.
pub const CONFIG_TABLE: [(Mode, Bandwidth, FrameSize); 32] = [
    // 0..=3: SILK-only NB
    (Mode::SilkOnly, Bandwidth::Narrow, FrameSize::Ms10),
    (Mode::SilkOnly, Bandwidth::Narrow, FrameSize::Ms20),
    (Mode::SilkOnly, Bandwidth::Narrow, FrameSize::Ms40),
    (Mode::SilkOnly, Bandwidth::Narrow, FrameSize::Ms60),
    // 4..=7: SILK-only MB
    (Mode::SilkOnly, Bandwidth::Medium, FrameSize::Ms10),
    (Mode::SilkOnly, Bandwidth::Medium, FrameSize::Ms20),
    (Mode::SilkOnly, Bandwidth::Medium, FrameSize::Ms40),
    (Mode::SilkOnly, Bandwidth::Medium, FrameSize::Ms60),
    // 8..=11: SILK-only WB
    (Mode::SilkOnly, Bandwidth::Wide, FrameSize::Ms10),
    (Mode::SilkOnly, Bandwidth::Wide, FrameSize::Ms20),
    (Mode::SilkOnly, Bandwidth::Wide, FrameSize::Ms40),
    (Mode::SilkOnly, Bandwidth::Wide, FrameSize::Ms60),
    // 12..=13: Hybrid SWB
    (Mode::Hybrid, Bandwidth::SuperWide, FrameSize::Ms10),
    (Mode::Hybrid, Bandwidth::SuperWide, FrameSize::Ms20),
    // 14..=15: Hybrid FB
    (Mode::Hybrid, Bandwidth::Full, FrameSize::Ms10),
    (Mode::Hybrid, Bandwidth::Full, FrameSize::Ms20),
    // 16..=19: CELT-only NB
    (Mode::CeltOnly, Bandwidth::Narrow, FrameSize::Ms2_5),
    (Mode::CeltOnly, Bandwidth::Narrow, FrameSize::Ms5),
    (Mode::CeltOnly, Bandwidth::Narrow, FrameSize::Ms10),
    (Mode::CeltOnly, Bandwidth::Narrow, FrameSize::Ms20),
    // 20..=23: CELT-only WB
    (Mode::CeltOnly, Bandwidth::Wide, FrameSize::Ms2_5),
    (Mode::CeltOnly, Bandwidth::Wide, FrameSize::Ms5),
    (Mode::CeltOnly, Bandwidth::Wide, FrameSize::Ms10),
    (Mode::CeltOnly, Bandwidth::Wide, FrameSize::Ms20),
    // 24..=27: CELT-only SWB
    (Mode::CeltOnly, Bandwidth::SuperWide, FrameSize::Ms2_5),
    (Mode::CeltOnly, Bandwidth::SuperWide, FrameSize::Ms5),
    (Mode::CeltOnly, Bandwidth::SuperWide, FrameSize::Ms10),
    (Mode::CeltOnly, Bandwidth::SuperWide, FrameSize::Ms20),
    // 28..=31: CELT-only FB
    (Mode::CeltOnly, Bandwidth::Full, FrameSize::Ms2_5),
    (Mode::CeltOnly, Bandwidth::Full, FrameSize::Ms5),
    (Mode::CeltOnly, Bandwidth::Full, FrameSize::Ms10),
    (Mode::CeltOnly, Bandwidth::Full, FrameSize::Ms20),
];

/// Parsed Opus Table of Contents (TOC) byte.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Toc {
    /// Configuration number in `0..=31`.
    pub config: u8,
    /// `false` for mono (1 channel), `true` for stereo (2 channels).
    pub stereo: bool,
    /// Frame count code in `0..=3`.
    pub frame_code: u8,
}

impl Toc {
    /// Parses a single TOC byte.
    #[inline]
    pub fn parse(byte: u8) -> Self {
        Self {
            config: byte >> 3,
            stereo: (byte & 0x04) != 0,
            frame_code: byte & 0x03,
        }
    }

    /// Constructs a TOC from validated components.
    pub fn from_parts(config: u8, stereo: bool, frame_code: u8) -> Result<Self, OpusError> {
        if config >= 32 {
            return Err(OpusError::InvalidToc(format!(
                "config {config} out of range 0..=31"
            )));
        }
        if frame_code >= 4 {
            return Err(OpusError::InvalidToc(format!(
                "frame code {frame_code} out of range 0..=3"
            )));
        }
        Ok(Self {
            config,
            stereo,
            frame_code,
        })
    }

    /// Encodes the TOC back into its single wire byte.
    #[inline]
    pub fn to_byte(self) -> u8 {
        ((self.config & 0x1F) << 3) | (u8::from(self.stereo) << 2) | (self.frame_code & 0x03)
    }

    /// Returns `(Mode, Bandwidth, FrameSize)` for this TOC's configuration.
    #[inline]
    pub fn config_info(self) -> (Mode, Bandwidth, FrameSize) {
        CONFIG_TABLE[(self.config & 0x1F) as usize]
    }

    /// Opus coding mode.
    #[inline]
    pub fn mode(self) -> Mode {
        self.config_info().0
    }

    /// Opus audio bandwidth.
    #[inline]
    pub fn bandwidth(self) -> Bandwidth {
        self.config_info().1
    }

    /// Single-frame duration.
    #[inline]
    pub fn frame_size(self) -> FrameSize {
        self.config_info().2
    }

    /// Number of channels (`1` or `2`).
    #[inline]
    pub fn channels(self) -> u8 {
        if self.stereo {
            2
        } else {
            1
        }
    }

    /// Looks up the RFC 6716 configuration number (0..=31) for a `(Mode, Bandwidth, FrameSize)` triple.
    pub fn config_from_params(
        mode: Mode,
        bandwidth: Bandwidth,
        frame_size: FrameSize,
    ) -> Option<u8> {
        CONFIG_TABLE
            .iter()
            .position(|&entry| entry == (mode, bandwidth, frame_size))
            .map(|i| i as u8)
    }
}

/// Parsed RFC 6716 Opus packet referencing frame payloads inside the input slice.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedPacket<'a> {
    /// Parsed TOC byte.
    pub toc: Toc,
    /// `true` if frame code 3 signaled variable bitrate (VBR).
    pub vbr: bool,
    /// Number of padding bytes stripped from the end of the packet.
    pub padding_len: usize,
    /// Individual compressed frame slices.
    pub frames: Vec<&'a [u8]>,
    /// Total duration of the packet in 48 kHz samples.
    pub total_samples_48k: usize,
}

/// Decodes a 1-or-2-byte RFC 6716 Section 3.2.1 frame length.
pub fn decode_opus_len(data: &[u8], pos: &mut usize, end: usize) -> Result<usize, OpusError> {
    if *pos >= end {
        return Err(OpusError::Truncated);
    }
    let first = data[*pos] as usize;
    *pos += 1;
    if first < 252 {
        Ok(first)
    } else {
        if *pos >= end {
            return Err(OpusError::Truncated);
        }
        let second = data[*pos] as usize;
        *pos += 1;
        Ok(first + 4 * second)
    }
}

/// Encodes a frame length using RFC 6716 Section 3.2.1 1-or-2-byte coding.
pub fn encode_opus_len(len: usize, out: &mut Vec<u8>) -> Result<(), OpusError> {
    if len > MAX_FRAME_BYTES {
        return Err(OpusError::LimitExceeded(format!(
            "frame length {len} exceeds maximum {MAX_FRAME_BYTES}"
        )));
    }
    if len < 252 {
        out.push(len as u8);
    } else {
        let b0 = 252 + (len & 0x03);
        let b1 = (len - b0) >> 2;
        out.push(b0 as u8);
        out.push(b1 as u8);
    }
    Ok(())
}

/// Parses an RFC 6716 Opus packet into its TOC and frame slices.
pub fn parse_packet(data: &[u8]) -> Result<ParsedPacket<'_>, OpusError> {
    if data.is_empty() {
        return Err(OpusError::EmptyPacket);
    }
    let toc = Toc::parse(data[0]);
    let frame_samples = toc.frame_size().samples_48k();
    let mut pos = 1usize;
    let mut end = data.len();
    let mut vbr = false;
    let mut padding_len = 0usize;
    let mut frames: Vec<&[u8]> = Vec::new();

    match toc.frame_code {
        // Code 0: 1 frame covering the rest of the packet.
        0 => {
            frames.push(&data[pos..end]);
        }
        // Code 1: 2 equal-sized frames (CBR).
        1 => {
            let rem = end - pos;
            if rem % 2 != 0 {
                return Err(OpusError::InvalidPacket(
                    "frame code 1 requires even payload length".to_string(),
                ));
            }
            let frame_len = rem / 2;
            frames.push(&data[pos..pos + frame_len]);
            frames.push(&data[pos + frame_len..end]);
        }
        // Code 2: 2 frames with different sizes (VBR).
        2 => {
            let len0 = decode_opus_len(data, &mut pos, end)?;
            if pos + len0 > end {
                return Err(OpusError::InvalidPacket(
                    "frame code 2 first frame exceeds packet".to_string(),
                ));
            }
            frames.push(&data[pos..pos + len0]);
            frames.push(&data[pos + len0..end]);
        }
        // Code 3: arbitrary number of frames (1..=48), CBR or VBR, optional padding.
        3 => {
            if pos >= end {
                return Err(OpusError::Truncated);
            }
            let frame_count_byte = data[pos];
            pos += 1;
            vbr = (frame_count_byte & 0x80) != 0;
            let has_padding = (frame_count_byte & 0x40) != 0;
            let count = (frame_count_byte & 0x3F) as usize;
            if count == 0 || count > MAX_FRAMES_PER_PACKET {
                return Err(OpusError::InvalidPacket(format!(
                    "frame code 3 count {count} out of range 1..={MAX_FRAMES_PER_PACKET}"
                )));
            }
            let total_samples = count
                .checked_mul(frame_samples)
                .ok_or_else(|| OpusError::InvalidPacket("packet duration overflow".to_string()))?;
            if total_samples > MAX_PACKET_SAMPLES_48K {
                return Err(OpusError::InvalidPacket(format!(
                    "packet duration {total_samples} samples exceeds 120 ms ({MAX_PACKET_SAMPLES_48K})"
                )));
            }

            if has_padding {
                loop {
                    if pos >= end {
                        return Err(OpusError::InvalidPacket(
                            "truncated padding length".to_string(),
                        ));
                    }
                    let p = data[pos] as usize;
                    pos += 1;
                    let add = if p == 255 { 254 } else { p };
                    padding_len = padding_len.checked_add(add).ok_or_else(|| {
                        OpusError::InvalidPacket("padding length overflow".to_string())
                    })?;
                    if p < 255 {
                        break;
                    }
                }
                if padding_len > end.saturating_sub(pos) {
                    return Err(OpusError::InvalidPacket(
                        "padding exceeds remaining packet length".to_string(),
                    ));
                }
                end -= padding_len;
            }

            if vbr {
                let mut sizes = Vec::with_capacity(count);
                let mut sum = 0usize;
                for _ in 0..count - 1 {
                    let s = decode_opus_len(data, &mut pos, end)?;
                    sum = sum.checked_add(s).ok_or_else(|| {
                        OpusError::InvalidPacket("frame size sum overflow".to_string())
                    })?;
                    sizes.push(s);
                }
                let rem = end.saturating_sub(pos);
                if sum > rem {
                    return Err(OpusError::InvalidPacket(
                        "VBR frame sizes exceed packet payload".to_string(),
                    ));
                }
                sizes.push(rem - sum);
                for s in sizes {
                    if pos + s > end {
                        return Err(OpusError::Truncated);
                    }
                    frames.push(&data[pos..pos + s]);
                    pos += s;
                }
            } else {
                let rem = end.saturating_sub(pos);
                if rem % count != 0 {
                    return Err(OpusError::InvalidPacket(
                        "CBR frame code 3 payload not divisible by frame count".to_string(),
                    ));
                }
                let frame_len = rem / count;
                for _ in 0..count {
                    frames.push(&data[pos..pos + frame_len]);
                    pos += frame_len;
                }
            }
        }
        _ => unreachable!(),
    }

    let total_samples_48k = frames
        .len()
        .checked_mul(frame_samples)
        .ok_or_else(|| OpusError::InvalidPacket("packet duration overflow".to_string()))?;
    if total_samples_48k > MAX_PACKET_SAMPLES_48K {
        return Err(OpusError::InvalidPacket(format!(
            "packet duration {total_samples_48k} exceeds 120 ms"
        )));
    }

    Ok(ParsedPacket {
        toc,
        vbr,
        padding_len,
        frames,
        total_samples_48k,
    })
}

/// Builds an RFC 6716 Opus packet from a TOC config, stereo flag, frame slices, and optional padding.
pub fn build_packet(
    config: u8,
    stereo: bool,
    frames: &[&[u8]],
    vbr: bool,
    padding: usize,
) -> Result<Vec<u8>, OpusError> {
    if config >= 32 {
        return Err(OpusError::InvalidToc(format!(
            "config {config} out of range 0..=31"
        )));
    }
    if frames.is_empty() || frames.len() > MAX_FRAMES_PER_PACKET {
        return Err(OpusError::InvalidPacket(format!(
            "frame count {} out of range 1..={MAX_FRAMES_PER_PACKET}",
            frames.len()
        )));
    }
    let frame_samples = CONFIG_TABLE[config as usize].2.samples_48k();
    if frames.len() * frame_samples > MAX_PACKET_SAMPLES_48K {
        return Err(OpusError::InvalidPacket(
            "packet duration exceeds 120 ms".to_string(),
        ));
    }
    for f in frames {
        if f.len() > MAX_FRAME_BYTES {
            return Err(OpusError::LimitExceeded(format!(
                "frame size {} exceeds maximum {MAX_FRAME_BYTES}",
                f.len()
            )));
        }
    }
    if padding > 16_384 {
        return Err(OpusError::LimitExceeded(format!(
            "padding {padding} exceeds safety limit"
        )));
    }

    let mut out = Vec::new();
    let count = frames.len();
    let all_equal = frames.iter().all(|f| f.len() == frames[0].len());

    if padding == 0 && count == 1 {
        let toc = Toc::from_parts(config, stereo, 0)?;
        out.push(toc.to_byte());
        out.extend_from_slice(frames[0]);
    } else if padding == 0 && count == 2 && all_equal {
        let toc = Toc::from_parts(config, stereo, 1)?;
        out.push(toc.to_byte());
        out.extend_from_slice(frames[0]);
        out.extend_from_slice(frames[1]);
    } else if padding == 0 && count == 2 {
        let toc = Toc::from_parts(config, stereo, 2)?;
        out.push(toc.to_byte());
        encode_opus_len(frames[0].len(), &mut out)?;
        out.extend_from_slice(frames[0]);
        out.extend_from_slice(frames[1]);
    } else {
        let use_vbr = vbr || !all_equal;
        let toc = Toc::from_parts(config, stereo, 3)?;
        out.push(toc.to_byte());
        let mut fc_byte = count as u8;
        if use_vbr {
            fc_byte |= 0x80;
        }
        if padding > 0 {
            fc_byte |= 0x40;
        }
        out.push(fc_byte);
        if padding > 0 {
            let mut rem = padding;
            while rem >= 255 {
                out.push(255);
                rem -= 254;
            }
            out.push(rem as u8);
        }
        if use_vbr {
            for f in &frames[..count - 1] {
                encode_opus_len(f.len(), &mut out)?;
            }
        }
        for f in frames {
            out.extend_from_slice(f);
        }
        out.resize(out.len() + padding, 0);
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_32_configs_round_trip() {
        for cfg in 0..32u8 {
            for stereo in [false, true] {
                for fc in 0..4u8 {
                    let toc = Toc::from_parts(cfg, stereo, fc).unwrap();
                    let byte = toc.to_byte();
                    let parsed = Toc::parse(byte);
                    assert_eq!(parsed, toc);
                    let (mode, bw, fs) = parsed.config_info();
                    assert_eq!(Toc::config_from_params(mode, bw, fs), Some(cfg));
                }
            }
        }
    }

    #[test]
    fn packet_codes_0_1_2_3_and_padding() {
        let f0 = [1u8, 2, 3, 4];
        let f1 = [5u8, 6, 7, 8];
        let f2 = [9u8, 10];

        // Code 0
        let p0 = build_packet(31, true, &[&f0], false, 0).unwrap();
        let d0 = parse_packet(&p0).unwrap();
        assert_eq!(d0.toc.frame_code, 0);
        assert_eq!(d0.frames, vec![&f0[..]]);
        assert_eq!(d0.total_samples_48k, 960);

        // Code 1
        let p1 = build_packet(31, false, &[&f0, &f1], false, 0).unwrap();
        let d1 = parse_packet(&p1).unwrap();
        assert_eq!(d1.toc.frame_code, 1);
        assert_eq!(d1.frames, vec![&f0[..], &f1[..]]);

        // Code 2
        let p2 = build_packet(31, false, &[&f0, &f2], true, 0).unwrap();
        let d2 = parse_packet(&p2).unwrap();
        assert_eq!(d2.toc.frame_code, 2);
        assert_eq!(d2.frames, vec![&f0[..], &f2[..]]);

        // Code 3 VBR + large padding (> 255)
        let p3 = build_packet(31, true, &[&f0, &f2, &f1], true, 300).unwrap();
        let d3 = parse_packet(&p3).unwrap();
        assert_eq!(d3.toc.frame_code, 3);
        assert!(d3.vbr);
        assert_eq!(d3.padding_len, 300);
        assert_eq!(d3.frames, vec![&f0[..], &f2[..], &f1[..]]);
    }

    #[test]
    fn rejects_invalid_packets() {
        assert!(parse_packet(&[]).is_err());
        // Code 1 odd length
        let toc1 = Toc::from_parts(31, false, 1).unwrap().to_byte();
        assert!(parse_packet(&[toc1, 1, 2, 3]).is_err());
        // Code 3 count 0
        let toc3 = Toc::from_parts(31, false, 3).unwrap().to_byte();
        assert!(parse_packet(&[toc3, 0x00]).is_err());
        // Code 3 > 120 ms (7 x 20 ms = 140 ms)
        assert!(parse_packet(&[toc3, 0x07, 0, 0, 0, 0, 0, 0, 0]).is_err());
    }
}
