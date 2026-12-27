use std::f32::consts::PI;
use std::fs;
use std::process::Command;
use std::time::Instant;

use opusrs::{
    compute_snr_db, extract_ogg_packets, parse_ogg_pages, parse_packet, write_ogg_opus,
    CeltDecoder, CeltEncoder, CeltMdct, FrameSize, OpusHead, OpusTags, RangeDecoder, RangeEncoder,
    Toc, CELT_OVERLAP,
};

const FFMPEG_OPUS_TMP: &str = "/tmp/opusrs_libopus_interop.opus";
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
    println!(
        "[range-coder] 200 randomized round-trips: {}",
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

fn test_ffmpeg_interop(encoded_packets: &[Vec<u8>], pre_skip: u16) -> bool {
    let mut ok = true;

    // 1. Generate real libopus Ogg Opus file using FFmpeg 6.1.1
    let status = Command::new("ffmpeg")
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
            "-f",
            "ogg",
            FFMPEG_OPUS_TMP,
        ])
        .status();

    match status {
        Ok(s) if s.success() => {
            let bytes = fs::read(FFMPEG_OPUS_TMP).expect("read libopus file");
            let pages = parse_ogg_pages(&bytes).expect("parse libopus ogg pages");
            let packets = extract_ogg_packets(&pages);
            if packets.len() >= 3 {
                let head = OpusHead::parse(&packets[0]).expect("parse libopus OpusHead");
                let tags = OpusTags::parse(&packets[1]).expect("parse libopus OpusTags");
                let mut dec =
                    CeltDecoder::new(head.channel_count.clamp(1, 2) as usize, FrameSize::Ms20)
                        .expect("decoder");
                let mut parsed_audio = 0usize;
                let mut total_frames = 0usize;
                for pkt in &packets[2..] {
                    if let Ok(p) = parse_packet(pkt) {
                        parsed_audio += 1;
                        total_frames += p.frames.len();
                        let _ = dec.decode_packet(pkt);
                    }
                }
                println!(
                    "[ffmpeg-interop] parsed libopus Ogg: {} pages, {} audio pkts ({} frames), ch={}, pre_skip={}, rate={}, vendor=\"{}\"",
                    pages.len(),
                    parsed_audio,
                    total_frames,
                    head.channel_count,
                    head.pre_skip,
                    head.input_sample_rate,
                    tags.vendor
                );
                if parsed_audio == 0 {
                    ok = false;
                }
            } else {
                ok = false;
            }
        }
        _ => {
            println!("[ffmpeg-interop] SKIP (ffmpeg unavailable or failed)");
        }
    }

    // 2. Write opusrs-encoded Ogg Opus stream and probe with ffprobe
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

    // Clean up temporary files
    let _ = fs::remove_file(FFMPEG_OPUS_TMP);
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

fn main() {
    let rc_ok = test_range_coder();
    let mdct_ok = test_mdct_snr();
    let (celt_ok, pkts, pre_skip) = test_celt_roundtrip();
    let interop_ok = test_ffmpeg_interop(&pkts, pre_skip);
    run_fuzz(30_000);
    run_benchmark();

    if !(rc_ok && mdct_ok && celt_ok && interop_ok) {
        std::process::exit(1);
    }
    println!("[opusrs-diff-test] ALL CHECKS PASSED");
}
