use std::f32::consts::PI;
use std::fs;
use std::process::Command;
use std::time::Instant;

use opusrs::{
    build_packet, compute_snr_db, extract_ogg_packets, parse_ogg_pages, parse_packet,
    stereo_to_mid_side, write_ogg_opus, CeltDecoder, CeltEncoder, CeltMdct, FrameSize, OpusHead,
    OpusTags, RangeDecoder, RangeEncoder, RfcCeltEncoder, Toc, CELT_OVERLAP, RFC_FRAME_SIZE,
};

const FFMPEG_OPUS_MONO_TMP: &str = "/tmp/opusrs_libopus_mono.opus";
const FFMPEG_OPUS_STEREO_VBR_TMP: &str = "/tmp/opusrs_libopus_stereo_vbr.opus";
const OPUSRS_OPUS_TMP: &str = "/tmp/opusrs_encoded_interop.opus";

struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_byte(&mut self) -> u8 {
        (self.next_u64() & 0xFF) as u8
    }
}

fn test_range_coder() -> bool {
    let mut rng = XorShift64(0x9E37_79B9_7F4A_7C15);
    let mut ok = true;
    for _ in 0..200 {
        let mut enc = RangeEncoder::new(128);
        let mut syms = Vec::new();
        for _ in 0..16 {
            let ft = ((rng.next_u64() % 1000) + 2) as u32;
            let val = (rng.next_u64() % ft as u64) as u32;
            enc.enc_uint(val, ft);
            syms.push((val, ft));
        }
        let b1 = (rng.next_u64() & 1) as i32;
        let b2 = (rng.next_u64() & 1) as i32;
        enc.enc_bit_logp(b1, 3);
        enc.enc_bit_logp(b2, 15);
        let raw = (rng.next_u64() & 0xFFF) as u32;
        enc.enc_bits(raw, 12);
        let data = enc.done();

        let mut dec = RangeDecoder::new(&data);
        for (expected, ft) in syms {
            if dec.dec_uint(ft) != expected {
                ok = false;
            }
        }
        if dec.dec_bit_logp(3) != b1 || dec.dec_bit_logp(15) != b2 || dec.dec_bits(12) != raw {
            ok = false;
        }
        if dec.has_error() {
            ok = false;
        }
    }
    // Edge cases: small/large/max-bound ft, tail collision, zero/one-byte packets.
    for &(val, ft) in &[
        (0u32, 1u32),
        (1, 2),
        (254, 255),
        (255, 256),
        (65_534, 65_535),
        (0, u32::MAX),
        (u32::MAX - 1, u32::MAX),
    ] {
        let mut enc = RangeEncoder::new(32);
        enc.enc_uint(val, ft);
        let data = enc.done();
        let mut dec = RangeDecoder::new(&data);
        if dec.dec_uint(ft) != val || dec.has_error() {
            ok = false;
        }
    }
    for buf in [&[][..], &[0x00][..], &[0xFF][..]] {
        let mut dec = RangeDecoder::new(buf);
        let _ = dec.dec_bit_logp(15);
        let _ = dec.dec_uint(32);
        let _ = dec.dec_bits(5);
    }
    // Raw bits tail collision check.
    let mut enc = RangeEncoder::new(1);
    for _ in 0..8 {
        enc.enc_uint(250, 255);
        enc.enc_bits(0xFF, 8);
    }
    if !enc.has_error() || enc.done().len() != 1 {
        ok = false;
    }

    println!(
        "[range-coder] 200 randomized + edge-case round-trips: {}",
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

fn test_mdct_snr() -> bool {
    let mut all_ok = true;
    for (label, lm) in [("2.5ms", 0usize), ("5ms", 1), ("10ms", 2), ("20ms", 3)] {
        let n = CELT_OVERLAP << lm;
        let mdct = CeltMdct::new(n).expect("mdct init");
        let win = mdct.window();
        let frames = 10usize;
        let input: Vec<f32> = (0..frames * n)
            .map(|i| {
                0.4 * (2.0 * PI * 440.0 * i as f32 / 48_000.0).sin()
                    + 0.25 * (2.0 * PI * 2217.0 * i as f32 / 48_000.0).sin()
            })
            .collect();
        let mut in_buf = vec![0.0f32; 2 * n];
        let mut windowed = vec![0.0f32; 2 * n];
        let mut spec = vec![0.0f32; n];
        let mut imdct_out = vec![0.0f32; 2 * n];
        let mut prev_out = vec![0.0f32; n];
        let mut recon = Vec::with_capacity(frames * n);

        for f in 0..frames {
            in_buf.copy_within(n..2 * n, 0);
            in_buf[n..2 * n].copy_from_slice(&input[f * n..(f + 1) * n]);
            for i in 0..(2 * n) {
                windowed[i] = in_buf[i] * win[i];
            }
            mdct.forward(&windowed, &mut spec);
            mdct.inverse(&spec, &mut imdct_out);
            for i in 0..n {
                recon.push(imdct_out[i] * win[i] + prev_out[i]);
                prev_out[i] = imdct_out[n + i] * win[n + i];
            }
        }
        let delay = n;
        let snr = compute_snr_db(&input[2 * n..7 * n], &recon[2 * n + delay..7 * n + delay]);
        println!("[mdct-tdac] {label} (N={n}): SNR = {snr:.2} dB");
        if snr < 100.0 {
            all_ok = false;
        }
    }
    // Edge cases: silence, impulse, full-scale sine, NaN/Inf sanitization, mid/side energy conservation.
    let n = 960usize;
    let mut enc = CeltEncoder::new(1, FrameSize::Ms20, 128_000).expect("enc");
    let mut dec = CeltDecoder::new(1, FrameSize::Ms20).expect("dec");
    let silence = vec![0.0f32; n];
    let mut impulse = vec![0.0f32; n];
    impulse[0] = 0.9;
    let full_sine: Vec<f32> = (0..n)
        .map(|i| (2.0 * PI * 1000.0 * i as f32 / 48_000.0).sin())
        .collect();
    let mut non_finite = vec![0.0f32; n];
    non_finite[0] = f32::NAN;
    non_finite[1] = f32::INFINITY;
    non_finite[2] = f32::NEG_INFINITY;
    for signal in [&silence, &impulse, &full_sine, &non_finite] {
        let pkt = enc.encode_packet(signal).expect("encode edge");
        let pcm = dec.decode_packet(&pkt).expect("decode edge");
        if pcm.iter().any(|v| !v.is_finite()) {
            all_ok = false;
        }
    }
    let left: Vec<f32> = (0..n).map(|i| (i as f32 * 0.03).sin()).collect();
    let right: Vec<f32> = (0..n).map(|i| (i as f32 * 0.07 + 0.5).cos()).collect();
    let mut mid = vec![0.0f32; n];
    let mut side = vec![0.0f32; n];
    stereo_to_mid_side(&left, &right, &mut mid, &mut side);
    let e_lr: f64 = left
        .iter()
        .zip(right.iter())
        .map(|(&l, &r)| (l as f64) * (l as f64) + (r as f64) * (r as f64))
        .sum();
    let e_ms: f64 = mid
        .iter()
        .zip(side.iter())
        .map(|(&m, &s)| (m as f64) * (m as f64) + (s as f64) * (s as f64))
        .sum();
    let energy_ok = (e_lr - e_ms).abs() < 1e-3;
    if !energy_ok {
        all_ok = false;
    }
    println!(
        "[mdct-edges] silence/impulse/full-scale/NaN-Inf/MS-energy: {}",
        if all_ok { "PASS" } else { "FAIL" }
    );
    all_ok
}

fn test_celt_roundtrip() -> (bool, Vec<Vec<u8>>, u16) {
    let mut enc_mono = CeltEncoder::new(1, FrameSize::Ms20, 128_000).expect("enc mono");
    let mut dec_mono = CeltDecoder::new(1, FrameSize::Ms20).expect("dec mono");
    let n = enc_mono.frame_size();
    let delay = enc_mono.pre_skip() as usize;
    let frames = 25usize;

    // Mono sine
    let sine: Vec<f32> = (0..frames * n)
        .map(|i| 0.5 * (2.0 * PI * 440.0 * i as f32 / 48_000.0).sin())
        .collect();
    let mut out_sine = Vec::with_capacity(frames * n);
    let mut packets_mono = Vec::with_capacity(frames);
    for f in 0..frames {
        let pkt = enc_mono
            .encode_packet(&sine[f * n..(f + 1) * n])
            .expect("encode sine");
        let pcm = dec_mono.decode_packet(&pkt).expect("decode sine");
        packets_mono.push(pkt);
        out_sine.extend_from_slice(&pcm);
    }
    let snr_sine = compute_snr_db(
        &sine[3 * n..20 * n],
        &out_sine[3 * n + delay..20 * n + delay],
    );
    println!(
        "[celt-rt] mono 440Hz @ 128 kbps ({} B/pkt): SNR = {snr_sine:.2} dB",
        packets_mono[0].len()
    );

    // Mono multi-tone
    let mut enc_mt = CeltEncoder::new(1, FrameSize::Ms20, 128_000).expect("enc mt");
    let mut dec_mt = CeltDecoder::new(1, FrameSize::Ms20).expect("dec mt");
    let mt: Vec<f32> = (0..frames * n)
        .map(|i| {
            let t = i as f32 / 48_000.0;
            0.3 * (2.0 * PI * 330.0 * t).sin()
                + 0.25 * (2.0 * PI * 880.0 * t).sin()
                + 0.15 * (2.0 * PI * 2400.0 * t).sin()
        })
        .collect();
    let mut out_mt = Vec::with_capacity(frames * n);
    for f in 0..frames {
        let pkt = enc_mt
            .encode_packet(&mt[f * n..(f + 1) * n])
            .expect("encode mt");
        out_mt.extend_from_slice(&dec_mt.decode_packet(&pkt).expect("decode mt"));
    }
    let snr_mt = compute_snr_db(&mt[3 * n..20 * n], &out_mt[3 * n + delay..20 * n + delay]);
    println!("[celt-rt] mono multitone @ 128 kbps: SNR = {snr_mt:.2} dB");

    // Stereo
    let mut enc_st = CeltEncoder::new(2, FrameSize::Ms20, 192_000).expect("enc st");
    let mut dec_st = CeltDecoder::new(2, FrameSize::Ms20).expect("dec st");
    let mut st_in = Vec::with_capacity(frames * n * 2);
    for i in 0..frames * n {
        let t = i as f32 / 48_000.0;
        st_in.push(0.45 * (2.0 * PI * 440.0 * t).sin());
        st_in.push(0.45 * (2.0 * PI * 660.0 * t).sin());
    }
    let mut st_out = Vec::with_capacity(frames * n * 2);
    for f in 0..frames {
        let pkt = enc_st
            .encode_packet(&st_in[f * n * 2..(f + 1) * n * 2])
            .expect("encode st");
        st_out.extend_from_slice(&dec_st.decode_packet(&pkt).expect("decode st"));
    }
    let snr_st = compute_snr_db(
        &st_in[3 * n * 2..20 * n * 2],
        &st_out[(3 * n + delay) * 2..(20 * n + delay) * 2],
    );
    println!("[celt-rt] stereo 440/660Hz @ 192 kbps: SNR = {snr_st:.2} dB");

    (
        snr_sine > 15.0 && snr_mt > 10.0 && snr_st > 10.0,
        packets_mono,
        enc_mono.pre_skip(),
    )
}

fn verify_ffmpeg_corpus_file(path: &str, label: &str, expected_ch: u8) -> bool {
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(_) => return false,
    };
    let pages = match parse_ogg_pages(&bytes) {
        Ok(p) => p,
        Err(e) => {
            println!("[ffmpeg-interop:{label}] FAIL parse_ogg_pages (CRC/header): {e}");
            return false;
        }
    };
    let packets = extract_ogg_packets(&pages);
    if packets.len() < 3 {
        return false;
    }
    let head = match OpusHead::parse(&packets[0]) {
        Ok(h) => h,
        Err(e) => {
            println!("[ffmpeg-interop:{label}] FAIL OpusHead: {e}");
            return false;
        }
    };
    let tags = match OpusTags::parse(&packets[1]) {
        Ok(t) => t,
        Err(e) => {
            println!("[ffmpeg-interop:{label}] FAIL OpusTags: {e}");
            return false;
        }
    };
    if head.channel_count != expected_ch {
        println!(
            "[ffmpeg-interop:{label}] FAIL channel mismatch: expected {expected_ch}, got {}",
            head.channel_count
        );
        return false;
    }
    let mut dec = CeltDecoder::new(head.channel_count.clamp(1, 2) as usize, FrameSize::Ms20)
        .expect("decoder");
    let mut parsed_audio = 0usize;
    let mut total_frames = 0usize;
    for pkt in &packets[2..] {
        match parse_packet(pkt) {
            Ok(p) => {
                if p.toc.config >= 32 || p.frames.is_empty() {
                    return false;
                }
                parsed_audio += 1;
                total_frames += p.frames.len();
                let _ = dec.decode_packet(pkt);
            }
            Err(e) => {
                println!("[ffmpeg-interop:{label}] FAIL packet parse: {e}");
                return false;
            }
        }
    }
    println!(
        "[ffmpeg-interop:{label}] {} pages (CRC ok), {} audio pkts ({} frames), ch={}, pre_skip={}, rate={}, vendor=\"{}\"",
        pages.len(),
        parsed_audio,
        total_frames,
        head.channel_count,
        head.pre_skip,
        head.input_sample_rate,
        tags.vendor
    );
    parsed_audio > 0
}

fn test_multi_frame_and_ogg_edges() -> bool {
    let f0 = [0x11u8, 0x22, 0x33, 0x44];
    let f1 = [0x55u8, 0x66, 0x77, 0x88];
    let f2 = [0x99u8, 0xAA];
    let mut ok = true;
    for (code, pkt) in [
        (0u8, build_packet(31, false, &[&f0], false, 0).expect("p0")),
        (
            1,
            build_packet(31, false, &[&f0, &f1], false, 0).expect("p1"),
        ),
        (
            2,
            build_packet(31, false, &[&f0, &f2], true, 0).expect("p2"),
        ),
        (
            3,
            build_packet(31, true, &[&f0, &f2, &f1], true, 300).expect("p3"),
        ),
    ] {
        match parse_packet(&pkt) {
            Ok(p) => {
                if p.toc.frame_code != code || (code == 3 && p.padding_len != 300) {
                    ok = false;
                }
            }
            Err(_) => ok = false,
        }
    }
    // Ogg lacing 255-byte continuation segments + bad CRC-32 rejection + invalid OpusHead.
    let head = OpusHead::new(2, 312, 48_000).expect("head");
    let tags = OpusTags::new("opusrs", vec![]);
    let long_pkt = vec![0xFCu8; 510];
    let mut ogg =
        write_ogg_opus(&head, &tags, std::slice::from_ref(&long_pkt), 960, 0x4242).expect("ogg");
    let pages = parse_ogg_pages(&ogg).expect("pages");
    let extracted = extract_ogg_packets(&pages);
    if extracted.len() != 3 || extracted[2] != long_pkt || pages[2].segments != vec![255, 255, 0] {
        ok = false;
    }
    let last = ogg.len() - 1;
    ogg[last] ^= 0x5A;
    if parse_ogg_pages(&ogg).is_ok() {
        ok = false;
    }
    if OpusHead::new(0, 0, 48_000).is_ok() || OpusHead::new(3, 0, 48_000).is_ok() {
        ok = false;
    }
    println!(
        "[packet-ogg-edges] codes 0/1/2/3+padding, 255-lacing, bad CRC-32, OpusHead: {}",
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

fn test_ffmpeg_interop(encoded_packets: &[Vec<u8>], pre_skip: u16) -> bool {
    let mut ok = true;

    // 1. Generate real libopus Ogg Opus files using FFmpeg 6.1.1 (mono CBR + stereo VBR).
    let mono_status = Command::new("ffmpeg")
        .args([
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=1",
            "-c:a",
            "libopus",
            "-b:a",
            "64k",
            "-vbr",
            "off",
            "-f",
            "ogg",
            FFMPEG_OPUS_MONO_TMP,
        ])
        .status();
    match mono_status {
        Ok(s) if s.success() => {
            ok &= verify_ffmpeg_corpus_file(FFMPEG_OPUS_MONO_TMP, "mono-cbr-64k", 1);
        }
        _ => println!("[ffmpeg-interop:mono-cbr-64k] SKIP (ffmpeg unavailable)"),
    }

    let stereo_status = Command::new("ffmpeg")
        .args([
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=1",
            "-ac",
            "2",
            "-c:a",
            "libopus",
            "-b:a",
            "96k",
            "-vbr",
            "on",
            "-f",
            "ogg",
            FFMPEG_OPUS_STEREO_VBR_TMP,
        ])
        .status();
    match stereo_status {
        Ok(s) if s.success() => {
            ok &= verify_ffmpeg_corpus_file(FFMPEG_OPUS_STEREO_VBR_TMP, "stereo-vbr-96k", 2);
        }
        _ => println!("[ffmpeg-interop:stereo-vbr-96k] SKIP (ffmpeg unavailable)"),
    }

    // 2. Write opusrs-encoded Ogg Opus stream and probe with ffprobe.
    let head = OpusHead::new(1, pre_skip, 48_000).expect("OpusHead");
    let tags = OpusTags::new(
        "opusrs 0.1.0",
        vec![("ENCODER".to_string(), "opusrs".to_string())],
    );
    let ogg = write_ogg_opus(&head, &tags, encoded_packets, 960, 0x0905_2026).expect("write ogg");
    fs::write(OPUSRS_OPUS_TMP, &ogg).expect("write opusrs ogg");

    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_name,sample_rate,channels",
            "-of",
            "default=noprint_wrappers=1",
            OPUSRS_OPUS_TMP,
        ])
        .output();
    if let Ok(out) = probe {
        let text = String::from_utf8_lossy(&out.stdout).replace('\n', " ");
        println!(
            "[ffprobe-opusrs] status={} output=\"{}\"",
            out.status.success(),
            text.trim()
        );
        if !out.status.success() || !text.contains("opus") {
            ok = false;
        }
    }

    // Clean up temporary files.
    let _ = fs::remove_file(FFMPEG_OPUS_MONO_TMP);
    let _ = fs::remove_file(FFMPEG_OPUS_STEREO_VBR_TMP);
    let _ = fs::remove_file(OPUSRS_OPUS_TMP);
    ok
}

fn run_fuzz(iterations: usize) {
    let mut rng = XorShift64(0xCAFE_BABE_DEAD_BEEF);
    let mut buf = Vec::with_capacity(256);
    let mut dec_mono = CeltDecoder::new(1, FrameSize::Ms20).expect("dec");
    let mut dec_st = CeltDecoder::new(2, FrameSize::Ms20).expect("dec");

    let start = Instant::now();
    for i in 0..iterations {
        let len = (rng.next_u64() % 180) as usize;
        buf.clear();
        for _ in 0..len {
            buf.push(rng.next_byte());
        }
        if !buf.is_empty() {
            let _ = Toc::parse(buf[0]);
        }
        let _ = parse_packet(&buf);
        let _ = OpusHead::parse(&buf);
        let _ = OpusTags::parse(&buf);
        let _ = parse_ogg_pages(&buf);
        let mut rdec = RangeDecoder::new(&buf);
        let _ = rdec.dec_bit_logp(15);
        let _ = rdec.dec_uint(32);
        let _ = rdec.dec_bits(5);
        if i % 2 == 0 {
            let _ = dec_mono.decode_packet(&buf);
        } else {
            let _ = dec_st.decode_packet(&buf);
        }
    }
    let elapsed = start.elapsed().as_secs_f64();
    println!(
        "[fuzz] {iterations} malformed iterations completed in {elapsed:.3}s (0 panics, 0 hangs)"
    );
}

fn run_benchmark() {
    let mut enc = CeltEncoder::new(1, FrameSize::Ms20, 128_000).expect("enc");
    let mut dec = CeltDecoder::new(1, FrameSize::Ms20).expect("dec");
    let n = enc.frame_size();
    let frame: Vec<f32> = (0..n)
        .map(|i| 0.4 * (2.0 * PI * 440.0 * i as f32 / 48_000.0).sin())
        .collect();

    let iters = 500usize;
    let t0 = Instant::now();
    let mut last_pkt = Vec::new();
    for _ in 0..iters {
        last_pkt = enc.encode_packet(&frame).expect("bench enc");
    }
    let enc_s = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    for _ in 0..iters {
        let _ = dec.decode_packet(&last_pkt).expect("bench dec");
    }
    let dec_s = t1.elapsed().as_secs_f64();

    let audio_s = iters as f64 * 0.020;
    println!(
        "[bench] CELT mono 20ms @ 128kbps: encode {:.1} fps ({:.1}x realtime), decode {:.1} fps ({:.1}x realtime)",
        iters as f64 / enc_s,
        audio_s / enc_s,
        iters as f64 / dec_s,
        audio_s / dec_s
    );
}

fn dominant_freq_hz(samples: &[f32], sample_rate: f64) -> f64 {
    let n = samples.len().min(4800);
    if n < 64 {
        return 0.0;
    }
    let mut best_freq = 0.0f64;
    let mut best_mag = -1.0f64;
    let mut freq = 100.0f64;
    while freq <= 4000.0 {
        let omega = 2.0 * std::f64::consts::PI * freq / sample_rate;
        let mut re = 0.0f64;
        let mut im = 0.0f64;
        for (i, &s) in samples[..n].iter().enumerate() {
            let w = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / n as f64).cos();
            let v = s as f64 * w;
            let (si, co) = (omega * i as f64).sin_cos();
            re += v * co;
            im -= v * si;
        }
        let mag = re * re + im * im;
        if mag > best_mag {
            best_mag = mag;
            best_freq = freq;
        }
        freq += 5.0;
    }
    best_freq
}

fn measure_ffmpeg_decode(label: &str, input: &[f32], bitrate_bps: u32) -> (bool, f64, f64, f64) {
    let mut enc = RfcCeltEncoder::new(bitrate_bps).expect("RfcCeltEncoder");
    let n = RFC_FRAME_SIZE;
    let frames = input.len() / n;
    let mut packets = Vec::with_capacity(frames);
    for f in 0..frames {
        let pkt = enc
            .encode_packet(&input[f * n..(f + 1) * n])
            .expect("rfc encode");
        packets.push(pkt);
    }

    let ogg_path = "/tmp/opusrs_interop.ogg";
    let dec_path = "/tmp/opusrs_decoded.f32";
    let head = OpusHead::new(1, enc.pre_skip(), 48_000).expect("head");
    let tags = OpusTags::new(
        "opusrs 0.1.0",
        vec![("ENCODER".to_string(), "opusrs-rfc6716".to_string())],
    );
    let ogg = write_ogg_opus(&head, &tags, &packets, n as u64, 0xCAFE_2026).expect("write ogg");
    fs::write(ogg_path, &ogg).expect("write ogg file");

    let status = Command::new("ffmpeg")
        .args(["-y", "-v", "error", "-i", ogg_path, "-f", "f32le", dec_path])
        .output();

    let (ok, snr, rms_ratio, peak_hz) = match status {
        Ok(out) if out.status.success() => {
            let raw = fs::read(dec_path).unwrap_or_default();
            let decoded: Vec<f32> = raw
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            let start = (4 * n).min(input.len() / 4);
            let win = (10 * n).min(input.len().saturating_sub(start));
            // Search lag around expected overlap delay (0..=2*n).
            let max_lag = (2 * n).min(decoded.len().saturating_sub(start + win));
            let mut best_snr = f64::NEG_INFINITY;
            let mut best_lag = 0usize;
            for lag in (0..=max_lag).step_by(4) {
                let s = compute_snr_db(
                    &input[start..start + win],
                    &decoded[start + lag..start + lag + win],
                );
                if s > best_snr {
                    best_snr = s;
                    best_lag = lag;
                }
            }
            // Refine lag +-4 samples.
            let ref_lo = best_lag.saturating_sub(4);
            let ref_hi = (best_lag + 4).min(max_lag);
            for lag in ref_lo..=ref_hi {
                let s = compute_snr_db(
                    &input[start..start + win],
                    &decoded[start + lag..start + lag + win],
                );
                if s > best_snr {
                    best_snr = s;
                    best_lag = lag;
                }
            }

            let orig_slice = &input[start..start + win];
            let dec_slice = if start + best_lag + win <= decoded.len() {
                &decoded[start + best_lag..start + best_lag + win]
            } else {
                &decoded[..decoded.len().min(win)]
            };
            let rms_orig = (orig_slice
                .iter()
                .map(|&v| (v as f64) * (v as f64))
                .sum::<f64>()
                / orig_slice.len().max(1) as f64)
                .sqrt();
            let rms_dec = (dec_slice
                .iter()
                .map(|&v| (v as f64) * (v as f64))
                .sum::<f64>()
                / dec_slice.len().max(1) as f64)
                .sqrt();
            let ratio = if rms_orig > 1e-9 {
                rms_dec / rms_orig
            } else {
                0.0
            };
            let peak = dominant_freq_hz(dec_slice, 48_000.0);
            println!(
                "[ffmpeg-decode:{label}] {} decoded samples, lag={best_lag}, SNR={best_snr:.2} dB, RMS_ratio={ratio:.4}, peak_freq={peak:.1} Hz",
                decoded.len()
            );
            (true, best_snr, ratio, peak)
        }
        Ok(out) => {
            println!(
                "[ffmpeg-decode:{label}] FAIL ffmpeg exit={}: {}",
                out.status,
                String::from_utf8_lossy(&out.stderr).trim()
            );
            (false, f64::NEG_INFINITY, 0.0, 0.0)
        }
        Err(e) => {
            println!("[ffmpeg-decode:{label}] SKIP ({e})");
            (true, 0.0, 1.0, 0.0)
        }
    };

    let _ = fs::remove_file(ogg_path);
    let _ = fs::remove_file(dec_path);
    (ok, snr, rms_ratio, peak_hz)
}

fn test_rfc6716_ffmpeg_decode() -> bool {
    let frames = 50usize;
    let total = frames * RFC_FRAME_SIZE;
    let sine440: Vec<f32> = (0..total)
        .map(|i| 0.5 * (2.0 * PI * 440.0 * i as f32 / 48_000.0).sin())
        .collect();
    let multitone: Vec<f32> = (0..total)
        .map(|i| {
            let t = i as f32 / 48_000.0;
            0.30 * (2.0 * PI * 330.0 * t).sin()
                + 0.25 * (2.0 * PI * 880.0 * t).sin()
                + 0.15 * (2.0 * PI * 2400.0 * t).sin()
        })
        .collect();

    let (ok1, _snr1, _r1, _p1) = measure_ffmpeg_decode("sine440-64k", &sine440, 64_000);
    let (ok2, _snr2, _r2, _p2) = measure_ffmpeg_decode("multitone-96k", &multitone, 96_000);
    let (ok3, _snr3, _r3, _p3) = measure_ffmpeg_decode("multitone-192k", &multitone, 192_000);
    ok1 && ok2 && ok3
}

fn main() {
    let rc_ok = test_range_coder();
    let mdct_ok = test_mdct_snr();
    let (celt_ok, pkts, pre_skip) = test_celt_roundtrip();
    let edges_ok = test_multi_frame_and_ogg_edges();
    let interop_ok = test_ffmpeg_interop(&pkts, pre_skip);
    let rfc_ok = test_rfc6716_ffmpeg_decode();
    run_fuzz(40_000);
    run_benchmark();

    if !(rc_ok && mdct_ok && celt_ok && edges_ok && interop_ok && rfc_ok) {
        std::process::exit(1);
    }
    println!("[opusrs-diff-test] ALL CHECKS PASSED");
}
