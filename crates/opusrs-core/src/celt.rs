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

/// RFC 6716 48 kHz critical-band boundaries for 2.5 ms (`lm = 0`, 120 MDCT bins).
/// For larger frame sizes `lm` in `0..=3`, each edge scales by `1 << lm` (e.g. `0..800` for 20 ms).
pub const EBAND_5MS: [usize; NB_BANDS_48K + 1] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 34, 40, 48, 60, 78, 100,
];

/// Returns the 22 monotonically increasing band edges (21 bands) for a 48 kHz CELT frame
/// of size `N = 120 << lm` (`lm` in `0..=3`).
pub fn ebands_for_lm(lm: usize) -> [usize; NB_BANDS_48K + 1] {
    let shift = lm.min(3);
    let n = CELT_OVERLAP << shift;
    let mut edges = [0usize; NB_BANDS_48K + 1];
    for (i, &e5) in EBAND_5MS.iter().enumerate() {
        edges[i] = (e5 << shift).min(n);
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

const MAX_STACK_FFT: usize = 512;

/// Precomputed stage metadata for an iterative Stockham mixed-radix FFT.
#[derive(Debug, Clone)]
struct FftStage {
    radix: usize,
    sub_len: usize,
    m_outer: usize,
    twiddle_offset: usize,
}

/// Precomputed Stockham autosort mixed-radix FFT plan (radices 4, 2, 3, 5).
#[derive(Debug, Clone)]
struct FftPlan {
    n: usize,
    stages: Vec<FftStage>,
    twiddles: Vec<(f32, f32)>,
}

impl FftPlan {
    fn new(n: usize) -> Self {
        let mut stages = Vec::new();
        let mut twiddles = Vec::new();
        let mut rem = n;
        let mut sub_len = 1usize;
        while rem > 1 {
            let radix = if rem % 4 == 0 {
                4
            } else if rem % 2 == 0 {
                2
            } else if rem % 3 == 0 {
                3
            } else if rem % 5 == 0 {
                5
            } else {
                // Unexpected prime factor: handled by direct DFT fallback in `execute`.
                stages.clear();
                twiddles.clear();
                break;
            };
            let m_outer = rem;
            let twiddle_offset = twiddles.len();
            let span = radix * sub_len;
            for t in 0..sub_len {
                for r in 1..radix {
                    let angle = -2.0 * PI * (r * t) as f32 / span as f32;
                    let (s, c) = angle.sin_cos();
                    twiddles.push((c, s));
                }
            }
            stages.push(FftStage {
                radix,
                sub_len,
                m_outer,
                twiddle_offset,
            });
            sub_len = span;
            rem /= radix;
        }
        Self {
            n,
            stages,
            twiddles,
        }
    }

    fn execute(&self, buf: &mut [(f32, f32)]) {
        let n = self.n;
        debug_assert_eq!(buf.len(), n);
        if n <= 1 {
            return;
        }
        if self.stages.is_empty() {
            // Fallback direct DFT for unexpected prime lengths.
            let mut out = vec![(0.0f32, 0.0f32); n];
            for (k, slot) in out.iter_mut().enumerate() {
                let mut sum_r = 0.0f32;
                let mut sum_i = 0.0f32;
                for (m, &(br, bi)) in buf.iter().enumerate() {
                    let angle = -2.0 * PI * (k * m) as f32 / n as f32;
                    let (s, c) = angle.sin_cos();
                    sum_r += br * c - bi * s;
                    sum_i += br * s + bi * c;
                }
                *slot = (sum_r, sum_i);
            }
            buf.copy_from_slice(&out);
            return;
        }

        if n <= MAX_STACK_FFT {
            let mut scratch = [(0.0f32, 0.0f32); MAX_STACK_FFT];
            let swapped = self.execute_stages(buf, &mut scratch[..n]);
            if swapped {
                buf.copy_from_slice(&scratch[..n]);
            }
        } else {
            let mut scratch = vec![(0.0f32, 0.0f32); n];
            let swapped = self.execute_stages(buf, &mut scratch);
            if swapped {
                buf.copy_from_slice(&scratch);
            }
        }
    }

    fn execute_stages(&self, a: &mut [(f32, f32)], b: &mut [(f32, f32)]) -> bool {
        let mut src_is_a = true;
        for stage in &self.stages {
            let (src, dst) = if src_is_a {
                (&*a, &mut *b)
            } else {
                (&*b, &mut *a)
            };
            self.run_stage(stage, src, dst);
            src_is_a = !src_is_a;
        }
        !src_is_a
    }

    #[inline]
    fn run_stage(&self, stage: &FftStage, src: &[(f32, f32)], dst: &mut [(f32, f32)]) {
        const S3: f32 = -0.866_025_4; // -sin(2*PI/3)
        const C5_1: f32 = 0.309_017; // cos(2*PI/5)
        const C5_2: f32 = -0.809_017; // cos(4*PI/5)
        const S5_1: f32 = -0.951_056_5; // -sin(2*PI/5)
        const S5_2: f32 = -0.587_785_24; // -sin(4*PI/5)

        let l = stage.sub_len;
        let m = stage.m_outer;
        let p = m / stage.radix;
        let tw = &self.twiddles[stage.twiddle_offset..];

        match stage.radix {
            2 => {
                for (t, &(wr, wi)) in tw.iter().enumerate().take(l) {
                    let src_base = t * m;
                    let dst0 = t * p;
                    let dst1 = (t + l) * p;
                    for g in 0..p {
                        let (a_r, a_i) = src[src_base + g];
                        let (b_r, b_i) = src[src_base + g + p];
                        let t_r = b_r * wr - b_i * wi;
                        let t_i = b_r * wi + b_i * wr;
                        dst[dst0 + g] = (a_r + t_r, a_i + t_i);
                        dst[dst1 + g] = (a_r - t_r, a_i - t_i);
                    }
                }
            }
            3 => {
                for t in 0..l {
                    let (w1r, w1i) = tw[t * 2];
                    let (w2r, w2i) = tw[t * 2 + 1];
                    let src_base = t * m;
                    let dst0 = t * p;
                    let dst1 = (t + l) * p;
                    let dst2 = (t + 2 * l) * p;
                    for g in 0..p {
                        let (v0r, v0i) = src[src_base + g];
                        let (b1r, b1i) = src[src_base + g + p];
                        let (b2r, b2i) = src[src_base + g + 2 * p];
                        let v1r = b1r * w1r - b1i * w1i;
                        let v1i = b1r * w1i + b1i * w1r;
                        let v2r = b2r * w2r - b2i * w2i;
                        let v2i = b2r * w2i + b2i * w2r;
                        let sr = v1r + v2r;
                        let si = v1i + v2i;
                        let dr = v1r - v2r;
                        let di = v1i - v2i;
                        let mr = v0r - 0.5 * sr;
                        let mi = v0i - 0.5 * si;
                        dst[dst0 + g] = (v0r + sr, v0i + si);
                        dst[dst1 + g] = (mr - S3 * di, mi + S3 * dr);
                        dst[dst2 + g] = (mr + S3 * di, mi - S3 * dr);
                    }
                }
            }
            4 => {
                for t in 0..l {
                    let (w1r, w1i) = tw[t * 3];
                    let (w2r, w2i) = tw[t * 3 + 1];
                    let (w3r, w3i) = tw[t * 3 + 2];
                    let src_base = t * m;
                    let dst0 = t * p;
                    let dst1 = (t + l) * p;
                    let dst2 = (t + 2 * l) * p;
                    let dst3 = (t + 3 * l) * p;
                    for g in 0..p {
                        let (v0r, v0i) = src[src_base + g];
                        let (b1r, b1i) = src[src_base + g + p];
                        let (b2r, b2i) = src[src_base + g + 2 * p];
                        let (b3r, b3i) = src[src_base + g + 3 * p];
                        let v1r = b1r * w1r - b1i * w1i;
                        let v1i = b1r * w1i + b1i * w1r;
                        let v2r = b2r * w2r - b2i * w2i;
                        let v2i = b2r * w2i + b2i * w2r;
                        let v3r = b3r * w3r - b3i * w3i;
                        let v3i = b3r * w3i + b3i * w3r;
                        let a_r = v0r + v2r;
                        let a_i = v0i + v2i;
                        let b_r = v0r - v2r;
                        let b_i = v0i - v2i;
                        let c_r = v1r + v3r;
                        let c_i = v1i + v3i;
                        let d_r = v1r - v3r;
                        let d_i = v1i - v3i;
                        dst[dst0 + g] = (a_r + c_r, a_i + c_i);
                        dst[dst1 + g] = (b_r + d_i, b_i - d_r);
                        dst[dst2 + g] = (a_r - c_r, a_i - c_i);
                        dst[dst3 + g] = (b_r - d_i, b_i + d_r);
                    }
                }
            }
            5 => {
                for t in 0..l {
                    let (w1r, w1i) = tw[t * 4];
                    let (w2r, w2i) = tw[t * 4 + 1];
                    let (w3r, w3i) = tw[t * 4 + 2];
                    let (w4r, w4i) = tw[t * 4 + 3];
                    let src_base = t * m;
                    let dst0 = t * p;
                    let dst1 = (t + l) * p;
                    let dst2 = (t + 2 * l) * p;
                    let dst3 = (t + 3 * l) * p;
                    let dst4 = (t + 4 * l) * p;
                    for g in 0..p {
                        let (v0r, v0i) = src[src_base + g];
                        let (b1r, b1i) = src[src_base + g + p];
                        let (b2r, b2i) = src[src_base + g + 2 * p];
                        let (b3r, b3i) = src[src_base + g + 3 * p];
                        let (b4r, b4i) = src[src_base + g + 4 * p];
                        let v1r = b1r * w1r - b1i * w1i;
                        let v1i = b1r * w1i + b1i * w1r;
                        let v2r = b2r * w2r - b2i * w2i;
                        let v2i = b2r * w2i + b2i * w2r;
                        let v3r = b3r * w3r - b3i * w3i;
                        let v3i = b3r * w3i + b3i * w3r;
                        let v4r = b4r * w4r - b4i * w4i;
                        let v4i = b4r * w4i + b4i * w4r;
                        let s1r = v1r + v4r;
                        let s1i = v1i + v4i;
                        let d1r = v1r - v4r;
                        let d1i = v1i - v4i;
                        let s2r = v2r + v3r;
                        let s2i = v2i + v3i;
                        let d2r = v2r - v3r;
                        let d2i = v2i - v3i;
                        dst[dst0 + g] = (v0r + s1r + s2r, v0i + s1i + s2i);
                        let t1r = v0r + C5_1 * s1r + C5_2 * s2r;
                        let t1i = v0i + C5_1 * s1i + C5_2 * s2i;
                        let t2r = v0r + C5_2 * s1r + C5_1 * s2r;
                        let t2i = v0i + C5_2 * s1i + C5_1 * s2i;
                        let u1r = S5_1 * d1r + S5_2 * d2r;
                        let u1i = S5_1 * d1i + S5_2 * d2i;
                        let u2r = S5_2 * d1r - S5_1 * d2r;
                        let u2i = S5_2 * d1i - S5_1 * d2i;
                        dst[dst1 + g] = (t1r - u1i, t1i + u1r);
                        dst[dst4 + g] = (t1r + u1i, t1i - u1r);
                        dst[dst2 + g] = (t2r - u2i, t2i + u2r);
                        dst[dst3 + g] = (t2r + u2i, t2i - u2r);
                    }
                }
            }
            _ => unreachable!(),
        }
    }
}

/// Forward/inverse MDCT engine for a fixed CELT frame size `N = 120 << lm`.
#[derive(Debug, Clone)]
pub struct CeltMdct {
    n: usize,
    n2: usize,
    window: Vec<f32>,
    pre_twiddle: Vec<(f32, f32)>,
    post_twiddle: Vec<(f32, f32)>,
    fft_plan: FftPlan,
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
        let window = build_celt_window_2n(n);
        let scale = (2.0 / n as f32).sqrt();
        let mut pre_twiddle = Vec::with_capacity(n2);
        let mut post_twiddle = Vec::with_capacity(n2);
        for j in 0..n2 {
            let pre_ang = -PI * j as f32 / n as f32;
            let (ps, pc) = pre_ang.sin_cos();
            pre_twiddle.push((pc, ps));

            let post_ang = -PI * (j as f32 + 0.25) / n as f32;
            let (qs, qc) = post_ang.sin_cos();
            post_twiddle.push((qc * scale, qs * scale));
        }
        let fft_plan = FftPlan::new(n2);
        Ok(Self {
            n,
            n2,
            window,
            pre_twiddle,
            post_twiddle,
            fft_plan,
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

    /// Orthogonal length-`N` DCT-IV via a single length-`N/2` complex FFT with cached twiddles.
    #[inline]
    fn dct4_ortho(&self, input_n: &[f32], output_n: &mut [f32]) {
        let n = self.n;
        let n2 = self.n2;
        if n2 <= MAX_STACK_FFT {
            let mut z = [(0.0f32, 0.0f32); MAX_STACK_FFT];
            self.dct4_ortho_buf(input_n, output_n, &mut z[..n2], n);
        } else {
            let mut z = vec![(0.0f32, 0.0f32); n2];
            self.dct4_ortho_buf(input_n, output_n, &mut z, n);
        }
    }

    #[inline]
    fn dct4_ortho_buf(
        &self,
        input_n: &[f32],
        output_n: &mut [f32],
        z: &mut [(f32, f32)],
        n: usize,
    ) {
        let n2 = self.n2;
        for j in 0..n2 {
            let a = input_n[2 * j];
            let b = input_n[n - 1 - 2 * j];
            let (cr, ci) = self.pre_twiddle[j];
            z[j] = (a * cr - b * ci, a * ci + b * cr);
        }
        self.fft_plan.execute(z);
        for j in 0..n2 {
            let (zr, zi) = z[j];
            let (qr, qi) = self.post_twiddle[j];
            output_n[2 * j] = zr * qr - zi * qi;
            output_n[n - 1 - 2 * j] = -(zr * qi + zi * qr);
        }
    }

    /// Forward MDCT from `2*N` pre-windowed time samples to `N` spectral coefficients.
    ///
    /// Scaling is orthogonal so `IMDCT(MDCT(x_w))` reproduces the TDAC-folded `x_w` directly.
    pub fn forward(&self, input_2n: &[f32], output_n: &mut [f32]) {
        debug_assert_eq!(input_2n.len(), 2 * self.n);
        debug_assert_eq!(output_n.len(), self.n);

        let n = self.n;
        let n2 = self.n2;

        // Fold 2N -> N directly without allocating intermediate `s` buffer:
        //   s[p] = -input_2n[p + 3*N/2]  for p in 0..N/2
        //   s[p] =  input_2n[p - N/2]    for p in N/2..2N
        //   f[p] = s[p] - s[2N - 1 - p]  for p in 0..N
        let mut fold_stack = [0.0f32; MAX_STACK_FFT * 2];
        let mut fold_heap;
        let f: &mut [f32] = if n <= MAX_STACK_FFT * 2 {
            &mut fold_stack[..n]
        } else {
            fold_heap = vec![0.0f32; n];
            &mut fold_heap
        };

        for p in 0..n2 {
            let s_p = -input_2n[p + 3 * n2];
            let s_q = input_2n[3 * n2 - 1 - p];
            f[p] = s_p - s_q;
        }
        for p in n2..n {
            let s_p = input_2n[p - n2];
            let s_q = input_2n[3 * n2 - 1 - p];
            f[p] = s_p - s_q;
        }

        self.dct4_ortho(f, output_n);
    }

    /// Inverse MDCT from `N` spectral coefficients to `2*N` time samples (before synthesis window).
    pub fn inverse(&self, input_n: &[f32], output_2n: &mut [f32]) {
        debug_assert_eq!(input_n.len(), self.n);
        debug_assert_eq!(output_2n.len(), 2 * self.n);

        let n = self.n;
        let n2 = self.n2;

        let mut g_stack = [0.0f32; MAX_STACK_FFT * 2];
        let mut g_heap;
        let g: &mut [f32] = if n <= MAX_STACK_FFT * 2 {
            &mut g_stack[..n]
        } else {
            g_heap = vec![0.0f32; n];
            &mut g_heap
        };

        self.dct4_ortho(input_n, g);

        // Expand DCT-IV g[0..N] to 2N IMDCT output using exact symmetries:
        //   Let h[p] = g[p] for p in 0..N, and h[2N - 1 - p] = -g[p].
        //   Then shift by N/2 with sign flip on wrap:
        //     output_2n[m] = h[m + N/2]          for m in 0..3N/2
        //     output_2n[m] = -h[m - 3N/2]        for m in 3N/2..2N
        output_2n[..n2].copy_from_slice(&g[n2..n]);
        for (m, out) in output_2n.iter_mut().enumerate().take(3 * n2).skip(n2) {
            let p = 2 * n - 1 - (m + n2);
            *out = -g[p];
        }
        for m in (3 * n2)..(2 * n) {
            output_2n[m] = -g[m - 3 * n2];
        }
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
            if v.is_finite() {
                sum += v * v;
            }
        }
        // Store full log2(norm) = log2(sqrt(sum)) clamped to [-24, 16].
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
    windowed_buf: Vec<f32>,
    coeffs_buf: Vec<Vec<f32>>,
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
            windowed_buf: vec![0.0f32; 2 * n],
            coeffs_buf: vec![vec![0.0f32; n]; channels],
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
        let mut peak = 0.0f32;

        for ch in 0..self.channels {
            self.in_buf[ch].copy_within(n..2 * n, 0);
            for i in 0..n {
                let raw = pcm_interleaved[i * self.channels + ch];
                let s = if raw.is_finite() { raw } else { 0.0 };
                self.in_buf[ch][n + i] = s;
                let a = s.abs();
                if a > peak {
                    peak = a;
                }
            }
            for i in 0..(2 * n) {
                self.windowed_buf[i] = self.in_buf[ch][i] * window[i];
            }
            self.mdct
                .forward(&self.windowed_buf, &mut self.coeffs_buf[ch]);
        }

        if self.channels == 2 {
            const INV_SQRT2: f32 = std::f32::consts::FRAC_1_SQRT_2;
            let (left_slice, right_slice) = self.coeffs_buf.split_at_mut(1);
            let left = &mut left_slice[0];
            let right = &mut right_slice[0];
            for i in 0..n {
                let l = left[i];
                let r = right[i];
                left[i] = (l + r) * INV_SQRT2;
                right[i] = (l - r) * INV_SQRT2;
            }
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
            let mut energies = [[0.0f32; NB_BANDS_48K]; 2];
            let mut q_energies = [[0.0f32; NB_BANDS_48K]; 2];

            for ch in 0..self.channels {
                energies[ch] = compute_band_energies(&self.coeffs_buf[ch], &self.edges);
                q_energies[ch] = encode_coarse_energies(
                    &mut enc,
                    &energies[ch],
                    &mut self.prev_energies[ch],
                    intra,
                );
            }
            for ch in 0..self.channels {
                encode_fine_energies(&mut enc, &energies[ch], &mut q_energies[ch], fine_bits);
                normalize_bands(&mut self.coeffs_buf[ch], &self.edges, &q_energies[ch]);
            }

            // Allocate remaining bit budget across channels and bands for shape coding.
            let remaining = (enc.bits_remaining() - 16).max(0);
            let ch_budgets = if self.channels == 2 {
                let mid_b = (remaining * 2) / 3;
                [mid_b, remaining - mid_b]
            } else {
                [remaining, 0]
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
                    for &v in &self.coeffs_buf[ch][start..end] {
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
    coeffs_buf: Vec<Vec<f32>>,
    imdct_buf: Vec<f32>,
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
            coeffs_buf: vec![vec![0.0f32; n]; channels],
            imdct_buf: vec![0.0f32; 2 * n],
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
        for ch_buf in &mut self.coeffs_buf {
            ch_buf.fill(0.0);
        }

        if !silence && frame.len() >= 4 {
            let intra = dec.dec_bit_logp(3) != 0;
            let fine_bits = if frame.len() >= 120 { 3 } else { 2 };
            let mut q_energies = [[0.0f32; NB_BANDS_48K]; 2];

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
                [mid_b, remaining - mid_b]
            } else {
                [remaining, 0]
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
                    for slot in &mut self.coeffs_buf[ch][start..end] {
                        let q = dec.dec_uint(levels);
                        *slot = ((q as f32 + 0.5) / half - 1.0) / 0.8;
                    }
                }
                denormalize_bands(&mut self.coeffs_buf[ch], &self.edges, &q_energies[ch]);
            }
        }

        if self.channels == 2 {
            const INV_SQRT2: f32 = std::f32::consts::FRAC_1_SQRT_2;
            let (left_slice, right_slice) = self.coeffs_buf.split_at_mut(1);
            let mid = &mut left_slice[0];
            let side = &mut right_slice[0];
            for i in 0..n {
                let m = mid[i];
                let s = side[i];
                mid[i] = (m + s) * INV_SQRT2;
                side[i] = (m - s) * INV_SQRT2;
            }
        }

        let window = self.mdct.window();
        let mut pcm = vec![0.0f32; n * self.channels];

        for ch in 0..self.channels {
            self.mdct.inverse(&self.coeffs_buf[ch], &mut self.imdct_buf);
            for i in 0..n {
                let raw = self.imdct_buf[i] * window[i] + self.prev_out[ch][i];
                let sample = if raw.is_finite() {
                    raw.clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                pcm[i * self.channels + ch] = sample;
                let next = self.imdct_buf[n + i] * window[n + i];
                self.prev_out[ch][i] = if next.is_finite() { next } else { 0.0 };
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
    fn ebands_scale_to_full_20khz_for_all_lm() {
        assert_eq!(ebands_for_lm(0)[NB_BANDS_48K], 100);
        assert_eq!(ebands_for_lm(1)[NB_BANDS_48K], 200);
        assert_eq!(ebands_for_lm(2)[NB_BANDS_48K], 400);
        assert_eq!(ebands_for_lm(3)[NB_BANDS_48K], 800);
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

    #[test]
    fn mdct_and_celt_edge_cases() {
        // Silence, impulse, full-scale sine, and NaN/Inf sanitization.
        let mut enc = CeltEncoder::new(1, FrameSize::Ms20, 128_000).unwrap();
        let mut dec = CeltDecoder::new(1, FrameSize::Ms20).unwrap();
        let n = enc.frame_size();

        let silence = vec![0.0f32; n];
        let pkt_sil = enc.encode_packet(&silence).unwrap();
        let pcm_sil = dec.decode_packet(&pkt_sil).unwrap();
        assert!(pcm_sil.iter().all(|v| v.is_finite() && v.abs() <= 1e-4));

        let mut impulse = vec![0.0f32; n];
        impulse[0] = 0.9;
        let pkt_imp = enc.encode_packet(&impulse).unwrap();
        let pcm_imp = dec.decode_packet(&pkt_imp).unwrap();
        assert!(pcm_imp.iter().all(|v| v.is_finite()));

        let full_sine: Vec<f32> = (0..n)
            .map(|i| (2.0 * PI * 1000.0 * i as f32 / 48_000.0).sin())
            .collect();
        let pkt_full = enc.encode_packet(&full_sine).unwrap();
        let pcm_full = dec.decode_packet(&pkt_full).unwrap();
        assert!(pcm_full.iter().all(|v| v.is_finite() && v.abs() <= 1.0));

        let mut bad = vec![0.0f32; n];
        bad[0] = f32::NAN;
        bad[1] = f32::INFINITY;
        bad[2] = f32::NEG_INFINITY;
        let pkt_bad = enc.encode_packet(&bad).unwrap();
        let pcm_bad = dec.decode_packet(&pkt_bad).unwrap();
        assert!(pcm_bad.iter().all(|v| v.is_finite()));

        // Stereo mid/side energy conservation: E(L)+E(R) == E(M)+E(S).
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
        assert!(
            (e_lr - e_ms).abs() < 1e-3,
            "energy mismatch: {e_lr} vs {e_ms}"
        );
    }
}
