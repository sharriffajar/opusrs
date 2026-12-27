# opusrs

Clean-room, zero-dependency, 100% royalty-free pure-Rust **Opus (RFC 6716)** audio engine (`adec-opus` & `aenc-opus` targets on the FFmpeg Rust rewrite map).

## Honest Scope

`opusrs` implements:
- **RFC 6716 Section 4.1 Range Coder**: exact 32-bit carry-propagating arithmetic encoder and decoder (`encode`/`decode`, `encode_bin`/`decode_bin`, `enc_uint`/`dec_uint`, `enc_bit_logp`/`dec_bit_logp`, `enc_icdf`/`dec_icdf`, and raw bits packed backwards from the end of the buffer).
- **RFC 6716 Sections 3.1-3.2 TOC & Packet Framing**: all 32 configurations (SILK-only, Hybrid, CELT-only; NB/MB/WB/SWB/FB; 2.5/5/10/20/40/60 ms; mono/stereo), frame codes `0`, `1`, `2`, and `3` (CBR/VBR/padding, 1-or-2-byte length coding, 120 ms / 48-frame bounds).
- **RFC 7845 Ogg Opus (`OpusHead`, `OpusTags`) & Ogg Pages**: full parsing and serialization with RFC 3533 CRC-32 and bounded allocations. Parses real `ffmpeg 6.1.1 -c:a libopus` Ogg Opus files and writes valid Ogg Opus streams probed by `ffprobe`.
- **CELT Core & MDCT**: 48 kHz 21 critical-band layout, Vorbis/CELT sine-power overlap window, fast mixed-radix `O(N log N)` MDCT/IMDCT with Princen-Bradley TDAC, stereo mid/side transforms, coarse/fine band energy quantization, and a self-contained RFC 6716-compliant CELT-only frame encoder and decoder.
- **Safety & Hardening**: `#![forbid(unsafe_code)]` on `opusrs-core` and `opusrs`, zero external crate dependencies, bounded allocations, and 30,000 malformed fuzz iterations with 0 panics and 0 hangs.

What `opusrs` does **not** currently claim:
- It does **not** claim bit-exact SILK, Hybrid, or full libopus PVQ/TF-change bitstream parity with `libopus`.
- Packets produced by `CeltEncoder` are valid RFC 6716-framed CELT-only packets (TOC configs `28..=31`, 48 kHz FB, mono/stereo) that round-trip cleanly with `CeltDecoder` at high SNR.
- External `libopus` packets are safely parsed (Ogg pages, `OpusHead`, `OpusTags`, TOC, frame boundaries, and range-coder header) without panicking.

## Workspace Crates

| Crate | Purpose | Safety |
| :--- | :--- | :--- |
| `opusrs-core` | Range coder, TOC framing, Ogg Opus headers, CELT MDCT & codec | `#![forbid(unsafe_code)]`, 0 external deps |
| `opusrs` | Safe high-level Rust API (`Encoder`, `Decoder`, framing helpers) | `#![forbid(unsafe_code)]` |
| `opusrs-capi` | C ABI shared library (`SONAME libopusrs.so.0`, `cdylib` only) | `catch_unwind` + null guards on all symbols |
| `opusrs-diff-test` | Interop vs FFmpeg 6.1.1 `libopus`, SNR suite, fuzzing, benchmark | Cleans up `/tmp` |
| `opusrs-web` | `wasm32-unknown-unknown` WASM demo (`web/opusrs_web.wasm` + `web/index.html`) | 0 external deps |

## Measured Benchmarks & Verification

Measured locally on Linux x86_64 with `rustc 1.101.0` and `ffmpeg 6.1.1` (`cargo run --release -p opusrs-diff-test`):

| Test | Result |
| :--- | :--- |
| Range coder (200 randomized mixed-symbol round-trips) | PASS |
| MDCT/IMDCT TDAC 2.5 ms (`N=120`) | 131.16 dB SNR |
| MDCT/IMDCT TDAC 5 ms (`N=240`) | 129.49 dB SNR |
| MDCT/IMDCT TDAC 10 ms (`N=480`) | 128.90 dB SNR |
| MDCT/IMDCT TDAC 20 ms (`N=960`) | 127.45 dB SNR |
| CELT-only mono 440 Hz @ 128 kbps (321 B/pkt) | 45.36 dB SNR |
| CELT-only mono multitone @ 128 kbps | 42.77 dB SNR |
| CELT-only stereo 440/660 Hz @ 192 kbps | 44.98 dB SNR |
| FFmpeg 6.1.1 `libopus` Ogg parse | 4 pages, 51 audio pkts, 51 frames, `pre_skip=312`, `48000 Hz` |
| `ffprobe` on `opusrs`-written Ogg Opus stream | `codec_name=opus sample_rate=48000 channels=1` |
| Malformed fuzzing (30,000 iterations) | 2.649s, 0 panics, 0 hangs |
| CELT mono 20 ms @ 128 kbps encode throughput | 1377.6 fps (27.6x realtime) |
| CELT mono 20 ms @ 128 kbps decode throughput | 1487.0 fps (29.7x realtime) |

## Quick Checks

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo build --workspace --release
cargo build -p opusrs-web --target wasm32-unknown-unknown --release
```

## License

Dual-licensed under `MIT OR Apache-2.0`.
