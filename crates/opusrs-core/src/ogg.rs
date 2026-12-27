//! RFC 7845 Ogg Opus `OpusHead` and `OpusTags` headers, plus minimal Ogg page
//! framing with RFC 3533 CRC-32 so real `ffmpeg -c:a libopus` `.opus`/`.ogg` files
//! can be parsed and `opusrs` streams can be probed by `ffprobe`.

use crate::error::OpusError;

/// Maximum allowed string field length in `OpusTags` (1 MiB).
const MAX_TAG_STRING_BYTES: usize = 1024 * 1024;
/// Maximum allowed user comment entries in `OpusTags`.
const MAX_TAG_COMMENTS: usize = 1024;
/// Maximum allowed Ogg page body bytes.
const MAX_OGG_PAGE_BODY: usize = 255 * 255;

/// RFC 7845 Section 5.1 identification header (`OpusHead`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpusHead {
    /// Header version (must be 1 for major version compatibility).
    pub version: u8,
    /// Output channel count (`1..=255`).
    pub channel_count: u8,
    /// Number of samples at 48 kHz to discard from the beginning of the output.
    pub pre_skip: u16,
    /// Original input sample rate in Hz (informational).
    pub input_sample_rate: u32,
    /// Output gain in Q7.8 dB (`gain_db = output_gain as f64 / 256.0`).
    pub output_gain: i16,
    /// Channel mapping family (`0`, `1`, or `255`).
    pub mapping_family: u8,
    /// Number of elementary Opus streams (present when `mapping_family != 0`).
    pub stream_count: u8,
    /// Number of coupled (stereo) streams (present when `mapping_family != 0`).
    pub coupled_count: u8,
    /// Channel mapping table (present when `mapping_family != 0`).
    pub channel_mapping: Vec<u8>,
}

impl OpusHead {
    /// Creates a standard mapping-family-0 `OpusHead` for mono or stereo audio.
    pub fn new(
        channel_count: u8,
        pre_skip: u16,
        input_sample_rate: u32,
    ) -> Result<Self, OpusError> {
        if channel_count == 0 || channel_count > 2 {
            return Err(OpusError::InvalidArgument(
                "mapping family 0 supports 1 or 2 channels".to_string(),
            ));
        }
        Ok(Self {
            version: 1,
            channel_count,
            pre_skip,
            input_sample_rate,
            output_gain: 0,
            mapping_family: 0,
            stream_count: 1,
            coupled_count: u8::from(channel_count == 2),
            channel_mapping: Vec::new(),
        })
    }

    /// Parses an RFC 7845 `OpusHead` packet.
    pub fn parse(data: &[u8]) -> Result<Self, OpusError> {
        if data.len() < 19 {
            return Err(OpusError::Truncated);
        }
        if &data[0..8] != b"OpusHead" {
            return Err(OpusError::InvalidHeader(
                "missing OpusHead magic signature".to_string(),
            ));
        }
        let version = data[8];
        if (version >> 4) != 0 {
            return Err(OpusError::InvalidHeader(format!(
                "unsupported OpusHead major version {}",
                version >> 4
            )));
        }
        let channel_count = data[9];
        if channel_count == 0 {
            return Err(OpusError::InvalidHeader(
                "OpusHead channel_count cannot be 0".to_string(),
            ));
        }
        let pre_skip = u16::from_le_bytes([data[10], data[11]]);
        let input_sample_rate = u32::from_le_bytes([data[12], data[13], data[14], data[15]]);
        let output_gain = i16::from_le_bytes([data[16], data[17]]);
        let mapping_family = data[18];

        if mapping_family == 0 {
            if channel_count > 2 {
                return Err(OpusError::InvalidHeader(
                    "mapping family 0 requires 1 or 2 channels".to_string(),
                ));
            }
            if data.len() != 19 {
                return Err(OpusError::InvalidHeader(format!(
                    "mapping family 0 OpusHead must be 19 bytes, got {}",
                    data.len()
                )));
            }
            return Ok(Self {
                version,
                channel_count,
                pre_skip,
                input_sample_rate,
                output_gain,
                mapping_family,
                stream_count: 1,
                coupled_count: u8::from(channel_count == 2),
                channel_mapping: Vec::new(),
            });
        }

        let required = 21 + channel_count as usize;
        if data.len() < required {
            return Err(OpusError::Truncated);
        }
        let stream_count = data[19];
        let coupled_count = data[20];
        if stream_count == 0 || coupled_count > stream_count {
            return Err(OpusError::InvalidHeader(
                "invalid stream_count/coupled_count in OpusHead".to_string(),
            ));
        }
        if (stream_count as usize) + (coupled_count as usize) > 255 {
            return Err(OpusError::InvalidHeader(
                "OpusHead stream/coupled count exceeds 255".to_string(),
            ));
        }
        let channel_mapping = data[21..required].to_vec();
        let max_mapped = stream_count as usize + coupled_count as usize;
        for &ch_map in &channel_mapping {
            if ch_map != 255 && (ch_map as usize) >= max_mapped {
                return Err(OpusError::InvalidHeader(format!(
                    "OpusHead channel mapping entry {ch_map} out of range 0..{max_mapped} (or 255)"
                )));
            }
        }
        Ok(Self {
            version,
            channel_count,
            pre_skip,
            input_sample_rate,
            output_gain,
            mapping_family,
            stream_count,
            coupled_count,
            channel_mapping,
        })
    }

    /// Serializes the `OpusHead` header to wire bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(21 + self.channel_mapping.len());
        out.extend_from_slice(b"OpusHead");
        out.push(self.version);
        out.push(self.channel_count);
        out.extend_from_slice(&self.pre_skip.to_le_bytes());
        out.extend_from_slice(&self.input_sample_rate.to_le_bytes());
        out.extend_from_slice(&self.output_gain.to_le_bytes());
        out.push(self.mapping_family);
        if self.mapping_family != 0 {
            out.push(self.stream_count);
            out.push(self.coupled_count);
            out.extend_from_slice(&self.channel_mapping);
        }
        out
    }
}

/// RFC 7845 Section 5.2 comment header (`OpusTags`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpusTags {
    /// Encoder vendor string.
    pub vendor: String,
    /// List of `(key, value)` Vorbis-style comment entries.
    pub comments: Vec<(String, String)>,
}

impl OpusTags {
    /// Creates an `OpusTags` header with the given vendor string and comments.
    pub fn new(vendor: impl Into<String>, comments: Vec<(String, String)>) -> Self {
        Self {
            vendor: vendor.into(),
            comments,
        }
    }

    /// Parses an RFC 7845 `OpusTags` packet with bounded allocations.
    pub fn parse(data: &[u8]) -> Result<Self, OpusError> {
        if data.len() < 16 {
            return Err(OpusError::Truncated);
        }
        if &data[0..8] != b"OpusTags" {
            return Err(OpusError::InvalidHeader(
                "missing OpusTags magic signature".to_string(),
            ));
        }
        let mut pos = 8usize;
        let vendor_len = read_u32_le(data, &mut pos)? as usize;
        if vendor_len > MAX_TAG_STRING_BYTES {
            return Err(OpusError::LimitExceeded(
                "OpusTags vendor string too large".to_string(),
            ));
        }
        if pos + vendor_len > data.len() {
            return Err(OpusError::Truncated);
        }
        let vendor = String::from_utf8(data[pos..pos + vendor_len].to_vec())
            .map_err(|_| OpusError::InvalidHeader("invalid UTF-8 in vendor string".to_string()))?;
        pos += vendor_len;

        let comment_count = read_u32_le(data, &mut pos)? as usize;
        if comment_count > MAX_TAG_COMMENTS {
            return Err(OpusError::LimitExceeded(
                "OpusTags comment count exceeds limit".to_string(),
            ));
        }

        let mut comments = Vec::with_capacity(comment_count);
        for _ in 0..comment_count {
            let len = read_u32_le(data, &mut pos)? as usize;
            if len > MAX_TAG_STRING_BYTES {
                return Err(OpusError::LimitExceeded(
                    "OpusTags comment entry too large".to_string(),
                ));
            }
            if pos + len > data.len() {
                return Err(OpusError::Truncated);
            }
            let entry = String::from_utf8(data[pos..pos + len].to_vec()).map_err(|_| {
                OpusError::InvalidHeader("invalid UTF-8 in OpusTags comment".to_string())
            })?;
            pos += len;
            if let Some((k, v)) = entry.split_once('=') {
                comments.push((k.to_string(), v.to_string()));
            } else {
                comments.push((entry, String::new()));
            }
        }

        Ok(Self { vendor, comments })
    }

    /// Serializes the `OpusTags` header to wire bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(64);
        out.extend_from_slice(b"OpusTags");
        out.extend_from_slice(&(self.vendor.len() as u32).to_le_bytes());
        out.extend_from_slice(self.vendor.as_bytes());
        out.extend_from_slice(&(self.comments.len() as u32).to_le_bytes());
        for (k, v) in &self.comments {
            let entry_len = k.len() + 1 + v.len();
            out.extend_from_slice(&(entry_len as u32).to_le_bytes());
            out.extend_from_slice(k.as_bytes());
            out.push(b'=');
            out.extend_from_slice(v.as_bytes());
        }
        out
    }
}

#[inline]
fn read_u32_le(data: &[u8], pos: &mut usize) -> Result<u32, OpusError> {
    if *pos + 4 > data.len() {
        return Err(OpusError::Truncated);
    }
    let val = u32::from_le_bytes([data[*pos], data[*pos + 1], data[*pos + 2], data[*pos + 3]]);
    *pos += 4;
    Ok(val)
}

/// Precomputed 256-entry table for RFC 3533 Ogg CRC-32 (polynomial `0x04C11DB7`, MSB-first).
const OGG_CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = (i as u32) << 24;
        let mut b = 0;
        while b < 8 {
            if (crc & 0x8000_0000) != 0 {
                crc = (crc << 1) ^ 0x04C1_1DB7;
            } else {
                crc <<= 1;
            }
            b += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

#[inline]
fn ogg_crc32_update(mut crc: u32, data: &[u8]) -> u32 {
    for &b in data {
        let idx = ((crc >> 24) as u8 ^ b) as usize;
        crc = (crc << 8) ^ OGG_CRC32_TABLE[idx];
    }
    crc
}

/// Computes the standard Ogg CRC-32 (polynomial `0x04C11DB7`, MSB-first).
#[inline]
pub fn ogg_crc32(data: &[u8]) -> u32 {
    ogg_crc32_update(0, data)
}

/// Parsed Ogg page (RFC 3533).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OggPage {
    /// Header type flags (`0x01` continuation, `0x02` BOS, `0x04` EOS).
    pub header_type: u8,
    /// Granule position (48 kHz cumulative samples for Opus).
    pub granule_position: u64,
    /// Logical bitstream serial number.
    pub serial_number: u32,
    /// Sequential page number.
    pub page_sequence: u32,
    /// Segment lacing table.
    pub segments: Vec<u8>,
    /// Page body bytes.
    pub body: Vec<u8>,
}

/// Parses all Ogg pages from a byte buffer.
pub fn parse_ogg_pages(data: &[u8]) -> Result<Vec<OggPage>, OpusError> {
    let mut pages = Vec::new();
    let mut pos = 0usize;
    while pos < data.len() {
        if pos + 27 > data.len() {
            return Err(OpusError::Truncated);
        }
        if &data[pos..pos + 4] != b"OggS" {
            return Err(OpusError::InvalidHeader(
                "missing OggS capture pattern".to_string(),
            ));
        }
        let version = data[pos + 4];
        if version != 0 {
            return Err(OpusError::InvalidHeader(format!(
                "unsupported Ogg version {version}"
            )));
        }
        let header_type = data[pos + 5];
        let granule_position = u64::from_le_bytes([
            data[pos + 6],
            data[pos + 7],
            data[pos + 8],
            data[pos + 9],
            data[pos + 10],
            data[pos + 11],
            data[pos + 12],
            data[pos + 13],
        ]);
        let serial_number = u32::from_le_bytes([
            data[pos + 14],
            data[pos + 15],
            data[pos + 16],
            data[pos + 17],
        ]);
        let page_sequence = u32::from_le_bytes([
            data[pos + 18],
            data[pos + 19],
            data[pos + 20],
            data[pos + 21],
        ]);
        let stored_crc = u32::from_le_bytes([
            data[pos + 22],
            data[pos + 23],
            data[pos + 24],
            data[pos + 25],
        ]);
        let n_segments = data[pos + 26] as usize;
        if pos + 27 + n_segments > data.len() {
            return Err(OpusError::Truncated);
        }
        let segments = data[pos + 27..pos + 27 + n_segments].to_vec();
        let body_len: usize = segments.iter().map(|&s| s as usize).sum();
        if body_len > MAX_OGG_PAGE_BODY {
            return Err(OpusError::LimitExceeded(
                "Ogg page body too large".to_string(),
            ));
        }
        let body_start = pos + 27 + n_segments;
        let body_end = body_start + body_len;
        if body_end > data.len() {
            return Err(OpusError::Truncated);
        }
        let mut computed_crc = ogg_crc32_update(0, &data[pos..pos + 22]);
        computed_crc = ogg_crc32_update(computed_crc, &[0u8; 4]);
        computed_crc = ogg_crc32_update(computed_crc, &data[pos + 26..body_end]);
        if computed_crc != stored_crc {
            return Err(OpusError::InvalidHeader(format!(
                "Ogg page CRC-32 mismatch: expected {stored_crc:#010x}, computed {computed_crc:#010x}"
            )));
        }
        let body = data[body_start..body_end].to_vec();
        pages.push(OggPage {
            header_type,
            granule_position,
            serial_number,
            page_sequence,
            segments,
            body,
        });
        pos = body_end;
    }
    Ok(pages)
}

/// Extracts logical packets from a sequence of Ogg pages.
pub fn extract_ogg_packets(pages: &[OggPage]) -> Vec<Vec<u8>> {
    let mut packets = Vec::new();
    let mut current: Vec<u8> = Vec::new();
    for page in pages {
        let mut offset = 0usize;
        for &seg_len in &page.segments {
            let len = seg_len as usize;
            if offset + len <= page.body.len() {
                current.extend_from_slice(&page.body[offset..offset + len]);
            }
            offset += len;
            if seg_len < 255 {
                packets.push(std::mem::take(&mut current));
            }
        }
    }
    if !current.is_empty() {
        packets.push(current);
    }
    packets
}

/// Writes a single Ogg page containing one or more complete packets.
pub fn write_ogg_page(
    out: &mut Vec<u8>,
    header_type: u8,
    granule_position: u64,
    serial_number: u32,
    page_sequence: u32,
    packets: &[&[u8]],
) -> Result<(), OpusError> {
    let mut segments = Vec::new();
    let mut body = Vec::new();
    for pkt in packets {
        let mut rem = pkt.len();
        while rem >= 255 {
            segments.push(255u8);
            rem -= 255;
        }
        segments.push(rem as u8);
        body.extend_from_slice(pkt);
    }
    if segments.len() > 255 {
        return Err(OpusError::LimitExceeded(
            "too many Ogg segments on single page".to_string(),
        ));
    }

    let page_start = out.len();
    out.extend_from_slice(b"OggS");
    out.push(0); // version
    out.push(header_type);
    out.extend_from_slice(&granule_position.to_le_bytes());
    out.extend_from_slice(&serial_number.to_le_bytes());
    out.extend_from_slice(&page_sequence.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // CRC placeholder
    out.push(segments.len() as u8);
    out.extend_from_slice(&segments);
    out.extend_from_slice(&body);

    let crc = ogg_crc32(&out[page_start..]);
    out[page_start + 22..page_start + 26].copy_from_slice(&crc.to_le_bytes());
    Ok(())
}

/// Wraps an `OpusHead`, `OpusTags`, and sequence of Opus packets into a valid RFC 7845 Ogg Opus stream.
pub fn write_ogg_opus(
    head: &OpusHead,
    tags: &OpusTags,
    packets: &[Vec<u8>],
    samples_per_packet: u64,
    serial_number: u32,
) -> Result<Vec<u8>, OpusError> {
    let mut out = Vec::new();
    let head_bytes = head.to_bytes();
    let tags_bytes = tags.to_bytes();
    write_ogg_page(&mut out, 0x02, 0, serial_number, 0, &[&head_bytes])?;
    write_ogg_page(&mut out, 0x00, 0, serial_number, 1, &[&tags_bytes])?;

    let mut granule = head.pre_skip as u64;
    for (idx, pkt) in packets.iter().enumerate() {
        granule = granule.saturating_add(samples_per_packet);
        let flags = if idx + 1 == packets.len() { 0x04 } else { 0x00 };
        write_ogg_page(
            &mut out,
            flags,
            granule,
            serial_number,
            (idx + 2) as u32,
            &[pkt.as_slice()],
        )?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opus_head_round_trip() {
        let head = OpusHead::new(2, 312, 48_000).unwrap();
        let bytes = head.to_bytes();
        assert_eq!(bytes.len(), 19);
        assert_eq!(OpusHead::parse(&bytes).unwrap(), head);
    }

    #[test]
    fn opus_tags_round_trip() {
        let tags = OpusTags::new(
            "opusrs 0.1.0",
            vec![
                ("ENCODER".into(), "opusrs".into()),
                ("TITLE".into(), "test".into()),
            ],
        );
        let bytes = tags.to_bytes();
        assert_eq!(OpusTags::parse(&bytes).unwrap(), tags);
    }

    #[test]
    fn ogg_opus_container_round_trip() {
        let head = OpusHead::new(1, 312, 48_000).unwrap();
        let tags = OpusTags::new("opusrs", vec![]);
        let pkts = vec![vec![0xF8, 1, 2, 3], vec![0xF8, 4, 5, 6]];
        let ogg = write_ogg_opus(&head, &tags, &pkts, 960, 0x12345678).unwrap();
        let pages = parse_ogg_pages(&ogg).unwrap();
        assert_eq!(pages.len(), 4);
        let extracted = extract_ogg_packets(&pages);
        assert_eq!(extracted.len(), 4);
        assert_eq!(OpusHead::parse(&extracted[0]).unwrap(), head);
        assert_eq!(OpusTags::parse(&extracted[1]).unwrap(), tags);
        assert_eq!(extracted[2], pkts[0]);
        assert_eq!(extracted[3], pkts[1]);
    }

    #[test]
    fn rejects_bad_ogg_crc32_and_truncated_headers() {
        let head = OpusHead::new(1, 312, 48_000).unwrap();
        let tags = OpusTags::new("opusrs", vec![]);
        let pkts = vec![vec![0xF8, 1, 2, 3]];
        let mut ogg = write_ogg_opus(&head, &tags, &pkts, 960, 0x1122_3344).unwrap();
        assert!(parse_ogg_pages(&ogg).is_ok());
        // Corrupt a body byte without updating CRC.
        let last = ogg.len() - 1;
        ogg[last] ^= 0xFF;
        assert!(parse_ogg_pages(&ogg).is_err());

        // Truncated page header and truncated segment table.
        assert!(parse_ogg_pages(&ogg[..10]).is_err());
        assert!(parse_ogg_pages(&ogg[..27]).is_err());
    }

    #[test]
    fn ogg_lacing_255_continuation_segments() {
        let head = OpusHead::new(2, 312, 48_000).unwrap();
        let tags = OpusTags::new("opusrs", vec![]);
        // Exact multiples and > 255 byte packets test lacing continuation logic.
        let p255 = vec![0xFCu8; 255];
        let p510 = vec![0xFDu8; 510];
        let p600 = vec![0xFEu8; 600];
        let pkts = vec![p255.clone(), p510.clone(), p600.clone()];
        let ogg = write_ogg_opus(&head, &tags, &pkts, 960, 0x5566_7788).unwrap();
        let pages = parse_ogg_pages(&ogg).unwrap();
        let extracted = extract_ogg_packets(&pages);
        assert_eq!(extracted.len(), 5);
        assert_eq!(extracted[2], p255);
        assert_eq!(extracted[3], p510);
        assert_eq!(extracted[4], p600);
        // 255-byte packet uses lacing [255, 0].
        assert_eq!(pages[2].segments, vec![255, 0]);
        // 510-byte packet uses lacing [255, 255, 0].
        assert_eq!(pages[3].segments, vec![255, 255, 0]);
        // 600-byte packet uses lacing [255, 255, 90].
        assert_eq!(pages[4].segments, vec![255, 255, 90]);
    }

    #[test]
    fn opus_head_edge_cases() {
        // Mapping family 0 with 0 or 3 channels is invalid.
        assert!(OpusHead::new(0, 0, 48_000).is_err());
        assert!(OpusHead::new(3, 0, 48_000).is_err());
        let mut raw = OpusHead::new(1, 312, 48_000).unwrap().to_bytes();
        raw[9] = 0; // channel_count = 0
        assert!(OpusHead::parse(&raw).is_err());
        raw[9] = 3; // channel_count = 3 with family 0
        assert!(OpusHead::parse(&raw).is_err());
        // Truncated header
        assert!(OpusHead::parse(&raw[..18]).is_err());
        // Invalid major version
        let mut bad_ver = OpusHead::new(1, 312, 48_000).unwrap().to_bytes();
        bad_ver[8] = 0x10;
        assert!(OpusHead::parse(&bad_ver).is_err());
        // Mapping family 1 with invalid channel_mapping entry
        let mut fam1 = vec![0u8; 24];
        fam1[..8].copy_from_slice(b"OpusHead");
        fam1[8] = 1;
        fam1[9] = 3; // 3 channels
        fam1[18] = 1; // mapping family 1
        fam1[19] = 2; // stream_count
        fam1[20] = 1; // coupled_count => max_mapped = 3
        fam1[21] = 0;
        fam1[22] = 1;
        fam1[23] = 5; // out of range (neither < 3 nor 255)
        assert!(OpusHead::parse(&fam1).is_err());
        fam1[23] = 255; // silent channel is valid
        assert!(OpusHead::parse(&fam1).is_ok());
    }
}
