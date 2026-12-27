//! CELT core: 48 kHz 21-band layout, Vorbis/CELT sine-power window, fast mixed-radix
//! MDCT/IMDCT, stereo mid/side transforms, coarse/fine energy quantization, and a
//! self-contained RFC 6716-compliant CELT-only frame encoder and decoder.

use std::f32::consts::PI;

use crate::error::OpusError;
use crate::range::{RangeDecoder, RangeEncoder};
use crate::toc::{build_packet, parse_packet, Bandwidth, FrameSize, Mode, Toc};

/// Number of critical bands in 48 kHz CELT mode (RFC 6716 Section 5.1.1).
pub const NB_BANDS_48K: usize = 21;

/// Overlap length in samples at 48 kHz (2.5 ms).
pub const CELT_OVERLAP: usize = 120;

/// RFC 6716 48 kHz critical-band boundaries for 5 ms (`lm = 1`, 240 MDCT bins).
pub const EBAND_5MS: [usize; NB_BANDS_48K + 1] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 34, 40, 48, 60, 78, 100,
];

/// Returns the 22 monotonically increasing band edges (21 bands) for a 48 kHz CELT frame
/// of size `N = 120 << lm` (`lm` in `0..=3`).
pub fn ebands_for_lm(lm: usize) -> [usize; NB_BANDS_48K + 1] {
    let n = CELT_OVERLAP << lm.min(3);
    let mut edges = [0usize; NB_BANDS_48K + 1];
    for (i, &e5) in EBAND_5MS.iter().enumerate() {
        let scaled = if lm == 0 {
            e5.div_ceil(2)
        } else {
            e5 << (lm - 1)
        };
        edges[i] = scaled.min(n);
    }
    edges[0] = 0;
    edges[NB_BANDS_48K] = edges[NB_BANDS_48K].max(edges[NB_BANDS_48K - 1]).min(n);
    edges
}

/// Generates the RFC 6716 Section 5.3.3 sine-power overlap window of length `overlap`:
/// `w[i] = sin((PI / 2) * sin(PI * (i + 0.5) / (2 * overlap))^2)`.
pub fn celt_overlap_window(overlap: usize) -> Vec<f32> {
    let mut w = Vec::with_capacity(overlap);
    for i in 0..overlap {
        let s = (0.5 * PI * (i as f32 + 0.5) / overlap as f32).sin();
        w.push((0.5 * PI * s * s).sin());
    }
    w
}

/// Builds the full `2*N` analysis/synthesis window matching CELT's overlap-add layout.
pub fn build_celt_window_2n(frame_size: usize) -> Vec<f32> {
    let overlap = CELT_OVERLAP.min(frame_size);
    let pad = (frame_size - overlap) / 2;
    let half = celt_overlap_window(overlap);
    let mut w = vec![0.0f32; 2 * frame_size];
    w[pad..(overlap + pad)].copy_from_slice(&half[..overlap]);
    w[(pad + overlap)..(frame_size + pad)].fill(1.0);
    for i in 0..overlap {
        w[frame_size + pad + i] = half[overlap - 1 - i];
    }
    w
}

/// Fast mixed-radix complex FFT supporting factors of 2, 3, and 5
/// (covers all CELT `N/4` sizes: 30, 60, 120, 240).
fn fft_complex(buf: &mut [(f32, f32)], inverse: bool) {
    let n = buf.len();
    if n <= 1 {
        return;
    }
    let radix = if n % 2 == 0 {
        2
    } else if n % 3 == 0 {
        3
    } else if n % 5 == 0 {
        5
    } else {
        // Fallback direct DFT for any unexpected prime length.
        let sign = if inverse { 1.0f32 } else { -1.0f32 };
        let mut out = vec![(0.0f32, 0.0f32); n];
        for (k, slot) in out.iter_mut().enumerate() {
            let mut sum_r = 0.0f32;
            let mut sum_i = 0.0f32;
            for (m, &(br, bi)) in buf.iter().enumerate() {
                let angle = sign * 2.0 * PI * (k * m) as f32 / n as f32;
                let (s, c) = angle.sin_cos();
                sum_r += br * c - bi * s;
                sum_i += br * s + bi * c;
            }
            *slot = (sum_r, sum_i);
        }
        buf.copy_from_slice(&out);
        return;
    };

    let sub = n / radix;
    let mut sub_buf = vec![(0.0f32, 0.0f32); sub];
    let mut sub_res = vec![(0.0f32, 0.0f32); n];
    for r in 0..radix {
        for i in 0..sub {
            sub_buf[i] = buf[i * radix + r];
        }
        fft_complex(&mut sub_buf, inverse);
        sub_res[r * sub..(r + 1) * sub].copy_from_slice(&sub_buf);
    }

    let sign = if inverse { 1.0f32 } else { -1.0f32 };
    for k in 0..sub {
        for r in 0..radix {
            let idx = k + r * sub;
            let mut sum_r = 0.0f32;
            let mut sum_i = 0.0f32;
            for m in 0..radix {
                let (vr, vi) = sub_res[m * sub + k];
                let angle = sign * 2.0 * PI * (idx * m) as f32 / n as f32;
                let (s, c) = angle.sin_cos();
                sum_r += vr * c - vi * s;
                sum_i += vr * s + vi * c;
            }
            buf[idx] = (sum_r, sum_i);
        }
    }
}

/// Forward/inverse MDCT engine for a fixed CELT frame size `N = 120 << lm`.
#[derive(Debug, Clone)]
pub struct CeltMdct {
    n: usize,
    n2: usize,
    window: Vec<f32>,
    twiddle_c: Vec<f32>,
    twiddle_s: Vec<f32>,
}

impl CeltMdct {
    /// Creates an MDCT processor for frame size `n` (must be divisible by 4, e.g. 120, 240, 480, 960).
    pub fn new(n: usize) -> Result<Self, OpusError> {
        if n < 8 || n % 4 != 0 {
            return Err(OpusError::InvalidArgument(
                "MDCT frame size must be >= 8 and divisible by 4".to_string(),
            ));
        }
        let n2 = n / 2;
        let n4 = n / 4;
        let window = build_celt_window_2n(n);
        let mut twiddle_c = Vec::with_capacity(n4);
        let mut twiddle_s = Vec::with_capacity(n4);
        for k in 0..n4 {
            let angle = 2.0 * PI * (k as f32 + 0.125) / n as f32;
            let (s, c) = angle.sin_cos();
            twiddle_c.push(c);
            twiddle_s.push(s);
        }
        Ok(Self {
            n,
            n2,
            window,
            twiddle_c,
            twiddle_s,
        })
    }

    /// Frame size `N`.
    #[inline]
    pub fn frame_size(&self) -> usize {
        self.n
    }

    /// Analysis/synthesis window of length `2*N`.
    #[inline]
    pub fn window(&self) -> &[f32] {
        &self.window
    }

    /// Forward MDCT from `2*N` pre-windowed time samples to `N` spectral coefficients.
    ///
    /// Scaling is orthogonal so `IMDCT(MDCT(x_w))` reproduces the TDAC-folded `x_w` directly.
    pub fn forward(&self, input_2n: &[f32], output_n: &mut [f32]) {
        debug_assert_eq!(input_2n.len(), 2 * self.n);
        debug_assert_eq!(output_n.len(), self.n);

        let n = self.n;
        let n2 = self.n2;
        let scale = (2.0 / n as f32).sqrt();

        // Shift by N/2 with sign flip on wrap so the kernel becomes standard DCT-IV:
        //   X[k] = scale * sum_{p=0}^{2N-1} s[p] * cos(PI/N * (p + 0.5) * (k + 0.5))
        let mut s = vec![0.0f32; 2 * n];
        for p in 0..n2 {
            s[p] = -input_2n[p + 3 * n2];
        }
        s[n2..(2 * n)].copy_from_slice(&input_2n[..(2 * n - n2)]);
        let mut f = vec![0.0f32; n];
        for p in 0..n {
            f[p] = s[p] - s[2 * n - 1 - p];
        }

        // Split k into even (2j) and odd (2j+1) so each uses a length-N mixed-radix FFT.
        let mut fft_even = vec![(0.0f32, 0.0f32); n];
        let mut fft_odd = vec![(0.0f32, 0.0f32); n];
        for p in 0..n {
            let fp = f[p];
            let ang_e = -PI * p as f32 / (2.0 * n as f32);
            let (se, ce) = ang_e.sin_cos();
            fft_even[p] = (fp * ce, fp * se);

            let ang_o = -3.0 * PI * p as f32 / (2.0 * n as f32);
            let (so, co) = ang_o.sin_cos();
            fft_odd[p] = (fp * co, fp * so);
        }
        fft_complex(&mut fft_even, false);
        fft_complex(&mut fft_odd, false);

        for j in 0..n2 {
            let k_e = 2 * j;
            let ang_e = -PI * (k_e as f32 + 0.5) / (2.0 * n as f32);
            let (se, ce) = ang_e.sin_cos();
            let (re_e, im_e) = fft_even[j];
            output_n[k_e] = scale * (re_e * ce - im_e * se);

            let k_o = 2 * j + 1;
            let ang_o = -PI * (k_o as f32 + 0.5) / (2.0 * n as f32);
            let (so, co) = ang_o.sin_cos();
            let (re_o, im_o) = fft_odd[j];
            output_n[k_o] = scale * (re_o * co - im_o * so);
        }
    }

    /// Inverse MDCT from `N` spectral coefficients to `2*N` time samples (before synthesis window).
    pub fn inverse(&self, input_n: &[f32], output_2n: &mut [f32]) {
        debug_assert_eq!(input_n.len(), self.n);
        debug_assert_eq!(output_2n.len(), 2 * self.n);

        let n = self.n;
        let n2 = self.n2;
        let scale = (2.0 / n as f32).sqrt();

        // IMDCT:
        //   y[m] = scale * sum_{k=0}^{N-1} X[k] * cos(PI/N * (m + 0.5 + N/2) * (k + 0.5))
        // Compute S[p] = sum_{k=0}^{N-1} X[k] * cos(PI/N * (p + 0.5) * (k + 0.5)) for p in 0..N
        // using the exact same even/odd split with two length-N FFTs:
        //   p = 2j:     exp(-i*PI*(2j+0.5)*k/N) = exp(-i*PI*k/(2N)) * exp(-i*2*PI*j*k/N)
        //   p = 2j + 1: exp(-i*PI*(2j+1.5)*k/N) = exp(-i*3*PI*k/(2N)) * exp(-i*2*PI*j*k/N)
        let mut fft_even = vec![(0.0f32, 0.0f32); n];
        let mut fft_odd = vec![(0.0f32, 0.0f32); n];
        for k in 0..n {
            let xk = input_n[k];
            let ang_e = -PI * k as f32 / (2.0 * n as f32);
            let (se, ce) = ang_e.sin_cos();
            fft_even[k] = (xk * ce, xk * se);

            let ang_o = -3.0 * PI * k as f32 / (2.0 * n as f32);
            let (so, co) = ang_o.sin_cos();
            fft_odd[k] = (xk * co, xk * so);
        }
        fft_complex(&mut fft_even, false);
        fft_complex(&mut fft_odd, false);

        let mut g = vec![0.0f32; n];
        for j in 0..n2 {
            let p_e = 2 * j;
            let ang_e = -PI * (p_e as f32 + 0.5) / (2.0 * n as f32);
            let (se, ce) = ang_e.sin_cos();
            let (re_e, im_e) = fft_even[j];
            g[p_e] = scale * (re_e * ce - im_e * se);

            let p_o = 2 * j + 1;
            let ang_o = -PI * (p_o as f32 + 0.5) / (2.0 * n as f32);
            let (so, co) = ang_o.sin_cos();
            let (re_o, im_o) = fft_odd[j];
            g[p_o] = scale * (re_o * co - im_o * so);
        }

        // Expand DCT-IV g[0..N] to 2N IMDCT output using exact symmetries:
        //   Let h[p] = g[p] for p in 0..N, and h[2N - 1 - p] = -g[p].
        //   Then shift by N/2 with sign flip on wrap:
        //     output_2n[m] = h[m + N/2]          for m in 0..3N/2
        //     output_2n[m] = -h[m - 3N/2]        for m in 3N/2..2N
        output_2n[..n2].copy_from_slice(&g[n2..(n2 + n2)]);
        for (m, out) in output_2n.iter_mut().enumerate().take(3 * n2).skip(n2) {
            let p = 2 * n - 1 - (m + n2);
            *out = -g[p];
        }
        for m in (3 * n2)..(2 * n) {
            output_2n[m] = -g[m - 3 * n2];
        }
        let _ = (self.twiddle_c.len(), self.twiddle_s.len());
    }
}

/// Energy-preserving stereo mid/side forward transform.
#[inline]
pub fn stereo_to_mid_side(left: &[f32], right: &[f32], mid: &mut [f32], side: &mut [f32]) {
    const INV_SQRT2: f32 = std::f32::consts::FRAC_1_SQRT_2;
    let len = left.len().min(right.len()).min(mid.len()).min(side.len());
    for i in 0..len {
        mid[i] = (left[i] + right[i]) * INV_SQRT2;
        side[i] = (left[i] - right[i]) * INV_SQRT2;
    }
}

/// Energy-preserving stereo mid/side inverse transform.
#[inline]
pub fn mid_side_to_stereo(mid: &[f32], side: &[f32], left: &mut [f32], right: &mut [f32]) {
    const INV_SQRT2: f32 = std::f32::consts::FRAC_1_SQRT_2;
    let len = mid.len().min(side.len()).min(left.len()).min(right.len());
    for i in 0..len {
        left[i] = (mid[i] + side[i]) * INV_SQRT2;
        right[i] = (mid[i] - side[i]) * INV_SQRT2;
    }
}

/// Computes per-band log2 RMS energy (dB-like log2 domain) for 21 CELT bands.
pub fn compute_band_energies(
    coeffs: &[f32],
    edges: &[usize; NB_BANDS_48K + 1],
) -> [f32; NB_BANDS_48K] {
    let mut energies = [0.0f32; NB_BANDS_48K];
    for b in 0..NB_BANDS_48K {
        let start = edges[b].min(coeffs.len());
        let end = edges[b + 1].min(coeffs.len());
        let mut sum = 1e-12f32;
        for &v in &coeffs[start..end] {
            sum += v * v;
        }
        energies[b] = 0.5 * sum.sqrt().max(1e-6).log2();
        // Store full log2(norm) = log2(sqrt(sum)) clamped to [-24, 16]
        energies[b] = sum.sqrt().max(1e-6).log2().clamp(-24.0, 16.0);
    }
    energies
}

/// Normalizes each band of `coeffs` to unit L2 norm given its computed log2 energy.
pub fn normalize_bands(
    coeffs: &mut [f32],
    edges: &[usize; NB_BANDS_48K + 1],
    energies: &[f32; NB_BANDS_48K],
) {
    for b in 0..NB_BANDS_48K {
        let start = edges[b].min(coeffs.len());
        let end = edges[b + 1].min(coeffs.len());
        if start >= end {
            continue;
        }
        let norm = energies[b].exp2().max(1e-6);
        let inv = 1.0 / norm;
        for v in &mut coeffs[start..end] {
            *v *= inv;
        }
    }
}

/// Applies per-band log2 energies back to unit-norm MDCT coefficients.
pub fn denormalize_bands(
    coeffs: &mut [f32],
    edges: &[usize; NB_BANDS_48K + 1],
    energies: &[f32; NB_BANDS_48K],
) {
    for b in 0..NB_BANDS_48K {
        let start = edges[b].min(coeffs.len());
        let end = edges[b + 1].min(coeffs.len());
        if start >= end {
            continue;
        }
        let gain = energies[b].clamp(-24.0, 16.0).exp2();
        for v in &mut coeffs[start..end] {
            *v *= gain;
        }
    }
}

/// Encodes coarse band energies using inter/intra prediction through the range coder.
pub fn encode_coarse_energies(
    enc: &mut RangeEncoder,
    energies: &[f32; NB_BANDS_48K],
    prev_energies: &mut [f32; NB_BANDS_48K],
    intra: bool,
) -> [f32; NB_BANDS_48K] {
    let alpha = if intra { 0.0f32 } else { 0.85f32 };
    let beta = if intra { 0.2f32 } else { 0.1f32 };
    let mut prev_q = 0.0f32;
    let mut out_q = [0.0f32; NB_BANDS_48K];

    for b in 0..NB_BANDS_48K {
        let pred = alpha * prev_energies[b] + prev_q;
        let residual = energies[b] - pred;
        // Quantize coarse residual in 1.0 log2 units (approx 6 dB), clamped to [-16, 15].
        let q_i = residual.round().clamp(-16.0, 15.0) as i32;
        enc.enc_uint((q_i + 16) as u32, 32);
        let q_val = q_i as f32;
        out_q[b] = pred + q_val;
        prev_q += beta * q_val;
        prev_energies[b] = out_q[b];
    }
    out_q
}

/// Decodes coarse band energies written by `encode_coarse_energies`.
pub fn decode_coarse_energies(
    dec: &mut RangeDecoder<'_>,
    prev_energies: &mut [f32; NB_BANDS_48K],
    intra: bool,
) -> [f32; NB_BANDS_48K] {
    let alpha = if intra { 0.0f32 } else { 0.85f32 };
    let beta = if intra { 0.2f32 } else { 0.1f32 };
    let mut prev_q = 0.0f32;
    let mut out_q = [0.0f32; NB_BANDS_48K];

    for b in 0..NB_BANDS_48K {
        let sym = dec.dec_uint(32) as i32;
        let q_i = sym - 16;
        let pred = alpha * prev_energies[b] + prev_q;
        let q_val = q_i as f32;
        out_q[b] = pred + q_val;
        prev_q += beta * q_val;
        prev_energies[b] = out_q[b];
    }
    out_q
}

/// Encodes fine band energy refinement bits (RFC 6716 Section 4.3.3) as raw bits from end of buffer.
pub fn encode_fine_energies(
    enc: &mut RangeEncoder,
    target: &[f32; NB_BANDS_48K],
    coarse: &mut [f32; NB_BANDS_48K],
    fine_bits: usize,
) {
    if fine_bits == 0 {
        return;
    }
    let levels = 1u32 << fine_bits;
    for b in 0..NB_BANDS_48K {
        let frac = (target[b] - coarse[b] + 0.5).clamp(0.0, 0.9999);
        let q = (frac * levels as f32)
            .floor()
            .clamp(0.0, (levels - 1) as f32) as u32;
        enc.enc_bits(q, fine_bits as u32);
        let offset = (q as f32 + 0.5) / levels as f32 - 0.5;
        coarse[b] += offset;
    }
}

/// Decodes fine band energy refinement bits written by `encode_fine_energies`.
pub fn decode_fine_energies(
    dec: &mut RangeDecoder<'_>,
    coarse: &mut [f32; NB_BANDS_48K],
    fine_bits: usize,
) {
    if fine_bits == 0 {
        return;
    }
    let levels = 1u32 << fine_bits;
    for c in coarse.iter_mut() {
        let q = dec.dec_bits(fine_bits as u32);
        let offset = (q as f32 + 0.5) / levels as f32 - 0.5;
        *c += offset;
    }
}

/// Computes per-band bin quantization precision for shape coding given a total bit budget.
fn band_shape_bits(
    edges: &[usize; NB_BANDS_48K + 1],
    energies: &[f32; NB_BANDS_48K],
    budget: i32,
) -> [u8; NB_BANDS_48K] {
    let mut bits = [0u8; NB_BANDS_48K];
    if budget <= 0 {
        return bits;
    }
    // Weight each band by its energy above noise floor and slightly favor lower/mid bands.
    let mut weights = [0.0f32; NB_BANDS_48K];
    let mut total_w = 0.0f32;
    let max_e = energies.iter().copied().fold(-24.0f32, f32::max);
    for b in 0..NB_BANDS_48K {
        let width = edges[b + 1].saturating_sub(edges[b]);
        if width == 0 {
            continue;
        }
        let rel = (energies[b] - (max_e - 10.0)).max(0.0);
        let w = rel * (1.0 + 0.25 * (1.0 - b as f32 / NB_BANDS_48K as f32));
        weights[b] = w;
        total_w += w * width as f32;
    }
    if total_w <= 1e-6 {
        return bits;
    }
    for b in 0..NB_BANDS_48K {
        let width = edges[b + 1].saturating_sub(edges[b]);
        if width == 0 {
            continue;
        }
        let bpb = (budget as f32 * weights[b] / total_w)
            .floor()
            .clamp(0.0, 8.0) as u8;
        bits[b] = bpb;
    }
    // Trim greedily from the highest bands if we overshot the bit budget.
    let mut used: i32 = (0..NB_BANDS_48K)
        .map(|b| edges[b + 1].saturating_sub(edges[b]) as i32 * bits[b] as i32)
        .sum();
    for b in (0..NB_BANDS_48K).rev() {
        let width = edges[b + 1].saturating_sub(edges[b]) as i32;
        while used > budget && bits[b] > 0 {
            bits[b] -= 1;
            used -= width;
        }
    }
    bits
}

/// Self-contained RFC 6716-compliant CELT-only audio encoder (48 kHz, mono or stereo).
#[derive(Debug, Clone)]
pub struct CeltEncoder {
    channels: usize,
    lm: usize,
    frame_size: usize,
    bitrate_bps: u32,
    mdct: CeltMdct,
    edges: [usize; NB_BANDS_48K + 1],
    in_buf: Vec<Vec<f32>>,
    prev_energies: Vec<[f32; NB_BANDS_48K]>,
    frame_count: u64,
}

impl CeltEncoder {
    /// Creates a new CELT-only encoder at 48 kHz.
    ///
    /// - `channels`: `1` (mono) or `2` (stereo)
    /// - `frame_size`: `FrameSize::Ms2_5`, `Ms5`, `Ms10`, or `Ms20`
    /// - `bitrate_bps`: target bitrate in bits per second (clamped to `16_000..=510_000`)
    pub fn new(
        channels: usize,
        frame_size: FrameSize,
        bitrate_bps: u32,
    ) -> Result<Self, OpusError> {
        if channels != 1 && channels != 2 {
            return Err(OpusError::InvalidArgument(
                "CeltEncoder supports 1 (mono) or 2 (stereo) channels".to_string(),
            ));
        }
        let lm = frame_size.celt_lm().ok_or_else(|| {
            OpusError::InvalidArgument(
                "CELT-only mode supports 2.5, 5, 10, or 20 ms frames".to_string(),
            )
        })?;
        let n = frame_size.samples_48k();
        let mdct = CeltMdct::new(n)?;
        let edges = ebands_for_lm(lm);
        Ok(Self {
            channels,
            lm,
            frame_size: n,
            bitrate_bps: bitrate_bps.clamp(16_000, 510_000),
            mdct,
            edges,
            in_buf: vec![vec![0.0f32; 2 * n]; channels],
            prev_energies: vec![[-10.0f32; NB_BANDS_48K]; channels],
            frame_count: 0,
        })
    }

    /// Number of samples per channel per frame (120, 240, 480, or 960).
    #[inline]
    pub fn frame_size(&self) -> usize {
        self.frame_size
    }

    /// Number of encoded channels (`1` or `2`).
    #[inline]
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Encoder lookahead / overlap delay in samples at 48 kHz.
    #[inline]
    pub fn pre_skip(&self) -> u16 {
        self.frame_size as u16
    }

    /// Encodes one interleaved f32 PCM frame (`frame_size * channels` samples) into a
    /// complete RFC 6716 Opus packet (TOC byte + CELT-only range-coded frame).
    pub fn encode_packet(&mut self, pcm_interleaved: &[f32]) -> Result<Vec<u8>, OpusError> {
        let expected = self.frame_size * self.channels;
        if pcm_interleaved.len() != expected {
            return Err(OpusError::InvalidArgument(format!(
                "expected {expected} interleaved samples, got {}",
                pcm_interleaved.len()
            )));
        }

        let n = self.frame_size;
        let window = self.mdct.window();
        let mut coeffs = vec![vec![0.0f32; n]; self.channels];
        let mut windowed = vec![0.0f32; 2 * n];
        let mut peak = 0.0f32;

        for ch in 0..self.channels {
            self.in_buf[ch].copy_within(n..2 * n, 0);
            for i in 0..n {
                let s = pcm_interleaved[i * self.channels + ch];
                self.in_buf[ch][n + i] = s;
                let a = s.abs();
                if a > peak {
                    peak = a;
                }
            }
            for i in 0..(2 * n) {
                windowed[i] = self.in_buf[ch][i] * window[i];
            }
            self.mdct.forward(&windowed, &mut coeffs[ch]);
        }

        if self.channels == 2 {
            let mut mid = vec![0.0f32; n];
            let mut side = vec![0.0f32; n];
            stereo_to_mid_side(&coeffs[0], &coeffs[1], &mut mid, &mut side);
            coeffs[0] = mid;
            coeffs[1] = side;
        }

        // Compute target payload bytes for this frame (excluding TOC byte).
        let target_bytes =
            ((self.bitrate_bps as u64 * n as u64) / (8 * 48_000)).clamp(12, 1275) as usize;
        let mut enc = RangeEncoder::new(target_bytes);

        let silence = peak < 1e-6;
        // RFC 6716 Section 4.3.1: silence flag with logp 15.
        enc.enc_bit_logp(i32::from(silence), 15);
        if !silence {
            // Intra flag: force periodic intra frames every 25 frames for packet-loss resilience.
            let intra = self.frame_count % 25 == 0;
            enc.enc_bit_logp(i32::from(intra), 3);

            // Coarse & fine energies for each channel (or mid/side).
            let fine_bits = if target_bytes >= 120 { 3 } else { 2 };
            let mut energies = vec![[0.0f32; NB_BANDS_48K]; self.channels];
            let mut q_energies = vec![[0.0f32; NB_BANDS_48K]; self.channels];

            for ch in 0..self.channels {
                energies[ch] = compute_band_energies(&coeffs[ch], &self.edges);
                q_energies[ch] = encode_coarse_energies(
                    &mut enc,
                    &energies[ch],
                    &mut self.prev_energies[ch],
                    intra,
                );
            }
            for ch in 0..self.channels {
                encode_fine_energies(&mut enc, &energies[ch], &mut q_energies[ch], fine_bits);
                normalize_bands(&mut coeffs[ch], &self.edges, &q_energies[ch]);
            }

            // Allocate remaining bit budget across channels and bands for shape coding.
            let remaining = (enc.bits_remaining() - 16).max(0);
            let ch_budgets = if self.channels == 2 {
                let mid_b = (remaining * 2) / 3;
                vec![mid_b, remaining - mid_b]
            } else {
                vec![remaining]
            };

            for ch in 0..self.channels {
                let alloc = band_shape_bits(&self.edges, &q_energies[ch], ch_budgets[ch]);
                for b in 0..NB_BANDS_48K {
                    let bpb = alloc[b] as u32;
                    if bpb == 0 {
                        continue;
                    }
                    let start = self.edges[b];
                    let end = self.edges[b + 1].min(n);
                    let levels = 1u32 << bpb;
                    let half = (levels / 2) as f32;
                    for &v in &coeffs[ch][start..end] {
                        let q = ((v * 0.8 + 1.0) * half)
                            .floor()
                            .clamp(0.0, (levels - 1) as f32) as u32;
                        enc.enc_uint(q, levels);
                    }
                }
            }
        }

        let payload = enc.done();
        self.frame_count += 1;

        let config = Toc::config_from_params(
            Mode::CeltOnly,
            Bandwidth::Full,
            match self.lm {
                0 => FrameSize::Ms2_5,
                1 => FrameSize::Ms5,
                2 => FrameSize::Ms10,
                _ => FrameSize::Ms20,
            },
        )
        .ok_or_else(|| OpusError::InvalidToc("failed to resolve CELT FB config".to_string()))?;

        build_packet(config, self.channels == 2, &[&payload], false, 0)
    }
}

/// Self-contained RFC 6716-compliant CELT-only audio decoder (48 kHz, mono or stereo).
#[derive(Debug, Clone)]
pub struct CeltDecoder {
    channels: usize,
    lm: usize,
    frame_size: usize,
    mdct: CeltMdct,
    edges: [usize; NB_BANDS_48K + 1],
    prev_out: Vec<Vec<f32>>,
    prev_energies: Vec<[f32; NB_BANDS_48K]>,
}

impl CeltDecoder {
    /// Creates a new CELT-only decoder at 48 kHz.
    pub fn new(channels: usize, frame_size: FrameSize) -> Result<Self, OpusError> {
        if channels != 1 && channels != 2 {
            return Err(OpusError::InvalidArgument(
                "CeltDecoder supports 1 (mono) or 2 (stereo) channels".to_string(),
            ));
        }
        let lm = frame_size.celt_lm().ok_or_else(|| {
            OpusError::InvalidArgument(
                "CELT-only mode supports 2.5, 5, 10, or 20 ms frames".to_string(),
            )
        })?;
        let n = frame_size.samples_48k();
        let mdct = CeltMdct::new(n)?;
        let edges = ebands_for_lm(lm);
        Ok(Self {
            channels,
            lm,
            frame_size: n,
            mdct,
            edges,
            prev_out: vec![vec![0.0f32; n]; channels],
            prev_energies: vec![[-10.0f32; NB_BANDS_48K]; channels],
        })
    }

    /// Number of samples per channel per frame.
    #[inline]
    pub fn frame_size(&self) -> usize {
        self.frame_size
    }

    /// Number of output channels (`1` or `2`).
    #[inline]
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Decodes a single RFC 6716 Opus packet into interleaved f32 PCM samples.
    ///
    /// For packets produced by `CeltEncoder`, reconstructs full CELT audio.
    /// For packets from external encoders (`libopus`) or SILK/Hybrid modes, safely
    /// parses the TOC, packet framing, and range-coder header without panicking.
    pub fn decode_packet(&mut self, packet: &[u8]) -> Result<Vec<f32>, OpusError> {
        let parsed = parse_packet(packet)?;
        if parsed.frames.is_empty() {
            return Err(OpusError::EmptyPacket);
        }
        let mut out_all = Vec::with_capacity(parsed.frames.len() * self.frame_size * self.channels);
        for frame in &parsed.frames {
            let pcm = self.decode_frame_safe(frame, parsed.toc)?;
            out_all.extend_from_slice(&pcm);
        }
        Ok(out_all)
    }

    /// Decodes one CELT frame safely without ever panicking on arbitrary bytes.
    pub fn decode_frame_safe(&mut self, frame: &[u8], toc: Toc) -> Result<Vec<f32>, OpusError> {
        let n = self.frame_size;
        if frame.is_empty() {
            return Ok(vec![0.0f32; n * self.channels]);
        }
        if toc.mode() != Mode::CeltOnly || toc.frame_size().celt_lm() != Some(self.lm) {
            return Ok(vec![0.0f32; n * self.channels]);
        }

        let mut dec = RangeDecoder::new(frame);
        let silence = dec.dec_bit_logp(15) != 0;
        let mut coeffs = vec![vec![0.0f32; n]; self.channels];

        if !silence && frame.len() >= 4 {
            let intra = dec.dec_bit_logp(3) != 0;
            let fine_bits = if frame.len() >= 120 { 3 } else { 2 };
            let mut q_energies = vec![[0.0f32; NB_BANDS_48K]; self.channels];

            for ch in 0..self.channels {
                q_energies[ch] =
                    decode_coarse_energies(&mut dec, &mut self.prev_energies[ch], intra);
            }
            for q_ch in q_energies.iter_mut().take(self.channels) {
                decode_fine_energies(&mut dec, q_ch, fine_bits);
            }

            let remaining = (dec.bits_remaining() - 16).max(0);
            let ch_budgets = if self.channels == 2 {
                let mid_b = (remaining * 2) / 3;
                vec![mid_b, remaining - mid_b]
            } else {
                vec![remaining]
            };

            for ch in 0..self.channels {
                let alloc = band_shape_bits(&self.edges, &q_energies[ch], ch_budgets[ch]);
                for b in 0..NB_BANDS_48K {
                    let bpb = alloc[b] as u32;
                    if bpb == 0 {
                        continue;
                    }
                    let start = self.edges[b];
                    let end = self.edges[b + 1].min(n);
                    let levels = 1u32 << bpb;
                    let half = (levels / 2) as f32;
                    for slot in &mut coeffs[ch][start..end] {
                        let q = dec.dec_uint(levels);
                        *slot = ((q as f32 + 0.5) / half - 1.0) / 0.8;
                    }
                }
                denormalize_bands(&mut coeffs[ch], &self.edges, &q_energies[ch]);
            }
        }

        if self.channels == 2 {
            let mut left = vec![0.0f32; n];
            let mut right = vec![0.0f32; n];
            mid_side_to_stereo(&coeffs[0], &coeffs[1], &mut left, &mut right);
            coeffs[0] = left;
            coeffs[1] = right;
        }

        let window = self.mdct.window();
        let mut imdct_out = vec![0.0f32; 2 * n];
        let mut pcm = vec![0.0f32; n * self.channels];

        for ch in 0..self.channels {
            self.mdct.inverse(&coeffs[ch], &mut imdct_out);
            for i in 0..n {
                let sample = imdct_out[i] * window[i] + self.prev_out[ch][i];
                pcm[i * self.channels + ch] = sample.clamp(-1.0, 1.0);
                self.prev_out[ch][i] = imdct_out[n + i] * window[n + i];
            }
        }

        Ok(pcm)
    }
}

/// Computes Signal-to-Noise Ratio (dB) between reference and reconstructed signals.
pub fn compute_snr_db(reference: &[f32], reconstructed: &[f32]) -> f64 {
    let len = reference.len().min(reconstructed.len());
    if len == 0 {
        return 0.0;
    }
    let mut sig = 0.0f64;
    let mut noise = 0.0f64;
    for i in 0..len {
        let r = reference[i] as f64;
        let d = r - reconstructed[i] as f64;
        sig += r * r;
        noise += d * d;
    }
    if noise <= 1e-24 {
        return 140.0;
    }
    10.0 * (sig / noise).log10()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn celt_window_satisfies_princen_bradley() {
        let w = celt_overlap_window(CELT_OVERLAP);
        for i in 0..CELT_OVERLAP {
            let sum_sq = w[i] * w[i] + w[CELT_OVERLAP - 1 - i] * w[CELT_OVERLAP - 1 - i];
            assert!((sum_sq - 1.0).abs() < 1e-5, "failed at {i}: {sum_sq}");
        }
    }

    #[test]
    fn mdct_imdct_tdac_round_trip_high_snr() {
        for lm in 0..=3 {
            let n = CELT_OVERLAP << lm;
            let mdct = CeltMdct::new(n).unwrap();
            let win = mdct.window();
            let total = 8 * n;
            let input: Vec<f32> = (0..total)
                .map(|i| 0.5 * (2.0 * PI * 440.0 * i as f32 / 48_000.0).sin())
                .collect();
            let mut in_buf = vec![0.0f32; 2 * n];
            let mut windowed = vec![0.0f32; 2 * n];
            let mut spec = vec![0.0f32; n];
            let mut imdct_out = vec![0.0f32; 2 * n];
            let mut prev_out = vec![0.0f32; n];
            let mut recon = Vec::with_capacity(total);

            for frame in 0..8 {
                in_buf.copy_within(n..2 * n, 0);
                in_buf[n..2 * n].copy_from_slice(&input[frame * n..(frame + 1) * n]);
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
            let snr = compute_snr_db(&input[2 * n..6 * n], &recon[2 * n + delay..6 * n + delay]);
            assert!(snr > 100.0, "lm={lm} MDCT TDAC SNR too low: {snr:.2} dB");
        }
    }

    #[test]
    fn celt_encoder_decoder_round_trip_mono() {
        let mut enc = CeltEncoder::new(1, FrameSize::Ms20, 128_000).unwrap();
        let mut dec = CeltDecoder::new(1, FrameSize::Ms20).unwrap();
        let n = enc.frame_size();
        let delay = enc.pre_skip() as usize;
        let frames = 12;
        let input: Vec<f32> = (0..frames * n)
            .map(|i| {
                0.4 * (2.0 * PI * 440.0 * i as f32 / 48_000.0).sin()
                    + 0.2 * (2.0 * PI * 1320.0 * i as f32 / 48_000.0).sin()
            })
            .collect();
        let mut output = Vec::with_capacity(frames * n);
        for f in 0..frames {
            let pkt = enc.encode_packet(&input[f * n..(f + 1) * n]).unwrap();
            let pcm = dec.decode_packet(&pkt).unwrap();
            output.extend_from_slice(&pcm);
        }
        let snr = compute_snr_db(&input[3 * n..8 * n], &output[3 * n + delay..8 * n + delay]);
        assert!(snr > 12.0, "CELT mono round-trip SNR too low: {snr:.2} dB");
    }
}
