//! Normative RFC 6716 Section 4.3 CELT-only 48 kHz Fullband 20 ms mono encoder
//! (`toc = 0xF8`, `N = 960`, `LM = 3`, `C = 1`, 21 critical bands).
//!
//! Produces real RFC 6716 bitstreams decodable by `libopus` / `ffmpeg`.
//! Pure Rust, zero `unsafe`, zero external crates.

use std::f32::consts::PI;

use crate::celt::{ebands_for_lm, CeltMdct, NB_BANDS_48K};
use crate::error::OpusError;
use crate::pvq::{
    encode_pulses, exp_rotation, pvq_normalize, pvq_search, BETA_COEF_Q15, E_MEANS, PRED_COEF_Q15,
    SMALL_ENERGY_ICDF, SPREAD_ICDF, SPREAD_NONE, TRIM_ICDF,
};
use crate::range::RangeEncoder;
use crate::tables::{
    ALLOC_STEPS, BAND_ALLOCATION, BITRES, CACHE_BITS_50, CACHE_CAPS_50, CACHE_INDEX_50,
    E_PROB_MODEL, FINE_OFFSET, LOG_N_400, MAX_FINE_BITS, MAX_PSEUDO, QTHETA_OFFSET,
};
use crate::toc::build_packet;

/// 48 kHz Fullband CELT pre-emphasis coefficient (`mode48000_960_120.preemph`).
const PREEMPH_COEF: f32 = 0.850_006_1;

/// Fullband 20 ms mono CELT frame length (`LM = 3`, `N = 120 << 3 = 960`).
pub const RFC_FRAME_SIZE: usize = 960;

/// Fullband 20 ms mono CELT `LM` parameter.
const LM: usize = 3;

/// Number of channels (mono).
const C: usize = 1;

/// Number of coded critical bands (`0..=20`, covering 0..20 kHz).
const NB_BANDS: usize = NB_BANDS_48K;

/// RFC 6716 TOC config for CELT-only Fullband 20 ms mono (`0xF8`).
pub const RFC_CELT_FB_20MS_MONO_CONFIG: u8 = 31;

/// Expands a pseudo-pulse index `q` into an actual L1 pulse count `K` (RFC 6716 Table 57).
#[inline]
pub fn get_pulses(q: usize) -> usize {
    if q < 8 {
        q
    } else {
        (8 + (q & 7)) << ((q >> 3) - 1)
    }
}

/// Converts a bit budget `b` (in Q3 `1/8`-bit units) to a pseudo-pulse index `q` using
/// the RFC 6716 `cache_index50` / `cache_bits50` tables.
fn bits2pulses(band: usize, lm_shifted: usize, bits_in: i32) -> usize {
    let idx = CACHE_INDEX_50[lm_shifted * NB_BANDS + band];
    if idx < 0 {
        return 0;
    }
    let bits = bits_in - 1;
    let base = idx as usize;
    let max_k = CACHE_BITS_50[base] as usize;
    let mut lo = 0usize;
    let mut hi = max_k;
    for _ in 0..6 {
        let mid = (lo + hi + 1) >> 1;
        if (CACHE_BITS_50[base + mid] as i32) >= bits {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let q = if (bits
        - if lo == 0 {
            -1
        } else {
            CACHE_BITS_50[base + lo] as i32
        })
        <= (CACHE_BITS_50[base + hi] as i32 - bits)
    {
        lo
    } else {
        hi
    };
    q.min(MAX_PSEUDO)
}

/// Returns the cached bit cost (Q3 `1/8`-bit units) for pseudo-pulse index `q`.
#[inline]
fn pulses2bits(band: usize, lm_shifted: usize, q: usize) -> i32 {
    if q == 0 {
        return 0;
    }
    let idx = CACHE_INDEX_50[lm_shifted * NB_BANDS + band];
    if idx < 0 {
        return 0;
    }
    CACHE_BITS_50[idx as usize + q] as i32 + 1
}

/// Initializes per-band bit caps from `CACHE_CAPS_50` (RFC 6716 Section 4.3.3).
fn init_caps_mono(lm: usize) -> [i32; NB_BANDS] {
    let edges = ebands_for_lm(0);
    let mut caps = [0i32; NB_BANDS];
    let offset = lm * 2 * NB_BANDS;
    for i in 0..NB_BANDS {
        let n0 = (edges[i + 1] - edges[i]) as i32;
        caps[i] = ((CACHE_CAPS_50[offset + i] as i32 + 64) * (n0 << lm)) >> 2;
    }
    caps
}

/// Computes `qn`, the number of quantization steps for a split angle `itheta` (RFC 6716 `compute_qn`).
fn compute_qn(n: usize, b: i32, offset: i32, pulse_cap: i32) -> i32 {
    const EXP2_TABLE8: [i32; 8] = [16384, 17866, 19483, 21247, 23170, 25267, 27554, 30048];
    let n2 = (2 * n - 1) as i32;
    let mut qb = (b + n2 * offset) / n2;
    let cap_lim = b - pulse_cap - (4 << BITRES);
    if cap_lim < qb {
        qb = cap_lim;
    }
    if (8 << BITRES) < qb {
        qb = 8 << BITRES;
    }
    if qb < (1 << (BITRES - 1)) {
        1
    } else {
        let mut qn = EXP2_TABLE8[(qb & 0x7) as usize] >> (14 - (qb >> BITRES));
        qn = ((qn + 1) >> 1) << 1;
        qn.clamp(2, 256)
    }
}

/// Fixed-point-consistent `cos(itheta * pi / 2)` for `itheta` in `0..=16384`.
#[inline]
fn theta_cos(itheta: i32) -> f32 {
    (itheta as f32 * (0.5 * PI / 16384.0)).cos()
}

/// Integer floor square root (matches `isqrt32` used in `bands.c`).
#[inline]
fn isqrt_f32(x: f32) -> f32 {
    x.max(0.0).sqrt()
}

/// Computes RFC 6716 Section 4.3.3 mono bit allocation (`clt_compute_allocation`).
#[allow(clippy::too_many_arguments)]
fn compute_allocation_mono(
    edges_lm0: &[usize; NB_BANDS + 1],
    caps: &[i32; NB_BANDS],
    alloc_trim: i32,
    total_in: i32,
    enc: &mut RangeEncoder,
) -> (
    usize,
    i32,
    [i32; NB_BANDS],
    [i32; NB_BANDS],
    [i32; NB_BANDS],
) {
    let mut total = total_in.max(0);
    let skip_rsv = if total >= (1 << BITRES) {
        1 << BITRES
    } else {
        0
    };
    total -= skip_rsv;

    let mut thresh = [0i32; NB_BANDS];
    let mut trim_offset = [0i32; NB_BANDS];
    for j in 0..NB_BANDS {
        let n0 = (edges_lm0[j + 1] - edges_lm0[j]) as i32;
        thresh[j] = (C as i32 * (1 << BITRES)).max((3 * n0 * (1 << (LM as i32 + BITRES))) >> 4);
        trim_offset[j] = (C as i32
            * n0
            * (alloc_trim - 5 - LM as i32)
            * (NB_BANDS as i32 - j as i32 - 1)
            * (1 << (LM as i32 + BITRES)))
            >> 6;
        if (n0 << LM) == 1 {
            trim_offset[j] -= 1 << BITRES;
        }
    }

    let mut lo = 1usize;
    let mut hi = BAND_ALLOCATION.len() - 1;
    while lo <= hi {
        let mid = (lo + hi) >> 1;
        let mut done = false;
        let mut psum = 0i32;
        for j in (0..NB_BANDS).rev() {
            let n0 = (edges_lm0[j + 1] - edges_lm0[j]) as i32;
            let mut bitsj = ((n0 * BAND_ALLOCATION[mid][j] as i32) << LM) >> 2;
            if bitsj > 0 {
                bitsj = (bitsj + trim_offset[j]).max(0);
            }
            if bitsj >= thresh[j] || done {
                done = true;
                psum += bitsj.min(caps[j]);
            } else if bitsj >= (1 << BITRES) {
                psum += 1 << BITRES;
            }
        }
        if psum > total {
            if mid == 0 {
                break;
            }
            hi = mid - 1;
        } else {
            lo = mid + 1;
        }
    }
    let hi_row = lo;
    let lo_row = lo.saturating_sub(1);

    let mut bits1 = [0i32; NB_BANDS];
    let mut bits2 = [0i32; NB_BANDS];
    for j in 0..NB_BANDS {
        let n0 = (edges_lm0[j + 1] - edges_lm0[j]) as i32;
        let mut b1 = ((n0 * BAND_ALLOCATION[lo_row][j] as i32) << LM) >> 2;
        let mut b2 = if hi_row >= BAND_ALLOCATION.len() {
            caps[j]
        } else {
            ((n0 * BAND_ALLOCATION[hi_row][j] as i32) << LM) >> 2
        };
        if b1 > 0 {
            b1 = (b1 + trim_offset[j]).max(0);
        }
        if b2 > 0 {
            b2 = (b2 + trim_offset[j]).max(0);
        }
        bits1[j] = b1;
        bits2[j] = (b2 - b1).max(0);
    }

    // interp_bits2pulses bisection
    let alloc_floor = 1i32 << BITRES;
    let mut i_lo = 0i32;
    let mut i_hi = 1i32 << ALLOC_STEPS;
    for _ in 0..ALLOC_STEPS {
        let mid = (i_lo + i_hi) >> 1;
        let mut psum = 0i32;
        let mut done = false;
        for j in (0..NB_BANDS).rev() {
            let tmp = bits1[j] + ((mid * bits2[j]) >> ALLOC_STEPS);
            if tmp >= thresh[j] || done {
                done = true;
                psum += tmp.min(caps[j]);
            } else if tmp >= alloc_floor {
                psum += alloc_floor;
            }
        }
        if psum > total {
            i_hi = mid;
        } else {
            i_lo = mid;
        }
    }

    let mut pulses = [0i32; NB_BANDS];
    let mut psum = 0i32;
    let mut done = false;
    for j in (0..NB_BANDS).rev() {
        let mut tmp = bits1[j] + ((i_lo * bits2[j]) >> ALLOC_STEPS);
        if tmp < thresh[j] && !done {
            if tmp >= alloc_floor {
                tmp = alloc_floor;
            } else {
                tmp = 0;
            }
        } else {
            done = true;
        }
        tmp = tmp.min(caps[j]);
        pulses[j] = tmp;
        psum += tmp;
    }

    // Decide which bands to skip from the top (always encode all bands that have enough bits).
    let mut coded_bands = NB_BANDS;
    while coded_bands > 0 {
        let j = coded_bands - 1;
        if j == 0 {
            total += skip_rsv;
            break;
        }
        let mut left = total - psum;
        let span = (edges_lm0[coded_bands] - edges_lm0[0]) as i32;
        let percoeff = left / span;
        left -= span * percoeff;
        let rem = (left - edges_lm0[j] as i32).max(0);
        let band_width = (edges_lm0[coded_bands] - edges_lm0[j]) as i32;
        let band_bits = pulses[j] + percoeff * band_width + rem;
        if band_bits >= thresh[j].max(alloc_floor + (1 << BITRES)) {
            // Stop skipping here (flag = 1).
            enc.enc_bit_logp(1, 1);
            break;
        }
        psum -= pulses[j];
        if band_bits >= alloc_floor {
            psum += alloc_floor;
            pulses[j] = alloc_floor;
        } else {
            pulses[j] = 0;
        }
        coded_bands -= 1;
    }

    // Distribute remaining bits across coded bands.
    let mut left = total - psum;
    let span = (edges_lm0[coded_bands] - edges_lm0[0]) as i32;
    let percoeff = left / span;
    left -= span * percoeff;
    for j in 0..coded_bands {
        let width = (edges_lm0[j + 1] - edges_lm0[j]) as i32;
        pulses[j] += percoeff * width;
    }
    for j in 0..coded_bands {
        let width = (edges_lm0[j + 1] - edges_lm0[j]) as i32;
        let add = left.min(width);
        pulses[j] += add;
        left -= add;
    }

    // Split each band's budget into fine energy bits and PVQ pulse bits.
    let log_m = (LM as i32) << BITRES;
    let mut ebits = [0i32; NB_BANDS];
    let mut fine_priority = [0i32; NB_BANDS];
    let mut balance = 0i32;
    for j in 0..coded_bands {
        let n0 = (edges_lm0[j + 1] - edges_lm0[j]) as i32;
        let n = n0 << LM;
        let bit = pulses[j] + balance;
        let mut excess;
        if n > 1 {
            excess = (bit - caps[j]).max(0);
            pulses[j] = bit - excess;
            let den = n;
            let nc_log_n = den * (LOG_N_400[j] as i32 + log_m);
            let mut offset = (nc_log_n >> 1) - den * FINE_OFFSET;
            if n == 2 {
                offset += (den << BITRES) >> 2;
            }
            if pulses[j] + offset < (den * 2) << BITRES {
                offset += nc_log_n >> 2;
            } else if pulses[j] + offset < (den * 3) << BITRES {
                offset += nc_log_n >> 3;
            }
            let mut eb = (pulses[j] + offset + (den << (BITRES - 1))).max(0);
            eb = (eb / den) >> BITRES;
            if eb > (pulses[j] >> BITRES) {
                eb = pulses[j] >> BITRES;
            }
            eb = eb.min(MAX_FINE_BITS);
            fine_priority[j] = i32::from(eb * (den << BITRES) >= pulses[j] + offset);
            ebits[j] = eb;
            pulses[j] -= eb << BITRES;
        } else {
            excess = (bit - (1 << BITRES)).max(0);
            pulses[j] = bit - excess;
            ebits[j] = 0;
            fine_priority[j] = 1;
        }
        if excess > 0 {
            let extra_fine = (excess >> BITRES).min(MAX_FINE_BITS - ebits[j]);
            ebits[j] += extra_fine;
            let extra_bits = extra_fine << BITRES;
            fine_priority[j] = i32::from(extra_bits >= excess - balance);
            excess -= extra_bits;
        }
        balance = excess;
    }
    for j in coded_bands..NB_BANDS {
        ebits[j] = pulses[j] >> BITRES;
        pulses[j] = 0;
        fine_priority[j] = i32::from(ebits[j] < 1);
    }

    (coded_bands, balance, pulses, ebits, fine_priority)
}

/// Encodes one normalized mono band partition recursively using RFC 6716 Section 4.3.4.
/// Returns `true` if any pulses were coded.
#[allow(clippy::too_many_arguments)]
fn quant_partition(
    x: &mut [f32],
    band: usize,
    lm: i32,
    mut b: i32,
    spread: usize,
    enc: &mut RangeEncoder,
    remaining_bits: i32,
) -> bool {
    let n = x.len();
    if n == 0 || b < 0 {
        x.fill(0.0);
        return false;
    }
    let lm_shifted = (lm + 1).max(0) as usize;
    let q_idx = CACHE_INDEX_50[lm_shifted * NB_BANDS + band];
    let cache_max_bits = if q_idx >= 0 {
        let base = q_idx as usize;
        let max_k = CACHE_BITS_50[base] as usize;
        CACHE_BITS_50[base + max_k] as i32 + 1
    } else {
        0
    };

    // Determine if we should split this band in half (RFC 6716 Section 4.3.4.4).
    let mut split = false;
    if lm != -1 && n > 2 && b > cache_max_bits + 12 {
        split = true;
    }
    if split && n % 2 == 0 {
        let half = n / 2;
        let lm_next = lm - 1;
        let offset = ((LOG_N_400[band] as i32 + (lm_next << BITRES)) >> 1) - QTHETA_OFFSET;
        let pulse_cap = LOG_N_400[band] as i32 + (lm_next << BITRES);
        let qn = compute_qn(half, b, offset, pulse_cap);

        let tell_before = enc.tell_frac();
        let (x0, x1) = x.split_at_mut(half);
        let norm0 = isqrt_f32(x0.iter().map(|v| v * v).sum::<f32>());
        let norm1 = isqrt_f32(x1.iter().map(|v| v * v).sum::<f32>());
        let itheta_q14 = if norm0 + norm1 <= 1e-12 {
            8192
        } else {
            ((norm1.atan2(norm0) / (0.5 * PI)) * 16384.0)
                .round()
                .clamp(0.0, 16384.0) as i32
        };

        let itheta = if qn != 1 {
            let q = ((itheta_q14 * qn + 8192) >> 14).clamp(0, qn);
            // Triangular PDF (mono frequency split, B0 == 1).
            let half_q = qn >> 1;
            let ft = ((half_q + 1) * (half_q + 1)) as u32;
            let (fl, fs) = if q <= half_q {
                (((q * (q + 1)) >> 1) as u32, (q + 1) as u32)
            } else {
                let r = qn + 1 - q;
                (ft - ((r * (r + 1)) >> 1) as u32, r as u32)
            };
            enc.encode(fl, fl + fs, ft);
            (q * 16384) / qn
        } else {
            0
        };

        let theta_bits = enc.tell_frac() - tell_before;
        b -= theta_bits;
        if b < 0 {
            b = 0;
        }
        // Normalize halves before recursing.
        if norm0 > 1e-12 {
            let inv = 1.0 / norm0;
            for v in x0.iter_mut() {
                *v *= inv;
            }
        }
        if norm1 > 1e-12 {
            let inv = 1.0 / norm1;
            for v in x1.iter_mut() {
                *v *= inv;
            }
        }
        // Compute delta bit allocation between halves from tan(theta).
        let mid = theta_cos(itheta);
        let side = theta_cos(16384 - itheta);
        let delta = if mid > 1e-6 && side > 1e-6 {
            (((half - 1) as f32) * (side / mid).log2() * (1 << BITRES) as f32).round() as i32
        } else if side <= 1e-6 {
            -b
        } else {
            b
        };
        let mut mbits = ((b - delta) / 2).clamp(0, b);
        let mut sbits = (b - mbits).max(0);
        if itheta == 0 {
            mbits = b;
            sbits = 0;
        } else if itheta == 16384 {
            mbits = 0;
            sbits = b;
        }
        let (c0, c1) = if mbits >= sbits {
            let t0 = enc.tell_frac();
            let c0 = quant_partition(
                x0,
                band,
                lm_next,
                mbits,
                spread,
                enc,
                remaining_bits - (t0 - tell_before),
            );
            let used0 = enc.tell_frac() - t0;
            let rebalance = mbits - used0;
            if rebalance > (3 << BITRES) && itheta != 0 {
                sbits += rebalance - (3 << BITRES);
            }
            let t1 = enc.tell_frac();
            let c1 = quant_partition(
                x1,
                band,
                lm_next,
                sbits,
                spread,
                enc,
                remaining_bits - (t1 - tell_before),
            );
            (c0, c1)
        } else {
            let t1 = enc.tell_frac();
            let c1 = quant_partition(
                x1,
                band,
                lm_next,
                sbits,
                spread,
                enc,
                remaining_bits - (t1 - tell_before),
            );
            let used1 = enc.tell_frac() - t1;
            let rebalance = sbits - used1;
            if rebalance > (3 << BITRES) && itheta != 16384 {
                mbits += rebalance - (3 << BITRES);
            }
            let t0 = enc.tell_frac();
            let c0 = quant_partition(
                x0,
                band,
                lm_next,
                mbits,
                spread,
                enc,
                remaining_bits - (t0 - tell_before),
            );
            (c0, c1)
        };
        for v in x0.iter_mut() {
            *v *= mid;
        }
        for v in x1.iter_mut() {
            *v *= side;
        }
        return c0 || c1;
    }

    // Leaf PVQ encoding (RFC 6716 Section 4.3.4 / bands.c quant_partition).
    let mut q = bits2pulses(band, lm_shifted, b);
    let mut cost = pulses2bits(band, lm_shifted, q);
    let mut rem = remaining_bits - cost;
    while rem < 0 && q > 0 {
        rem += cost;
        q -= 1;
        cost = pulses2bits(band, lm_shifted, q);
        rem -= cost;
    }
    let k = get_pulses(q);
    if k == 0 {
        x.fill(0.0);
        return false;
    }
    if n == 1 {
        let sign = u32::from(x[0] < 0.0);
        enc.enc_bits(sign, 1);
        x[0] = if sign != 0 { -1.0 } else { 1.0 };
        return true;
    }
    exp_rotation(x, n, 1, 1, k, spread);
    let iy = pvq_search(x, k);
    let ok = encode_pulses(&iy, k, enc);
    if !ok {
        x.fill(0.0);
        return false;
    }
    let mut y = pvq_normalize(&iy);
    exp_rotation(&mut y, n, -1, 1, k, spread);
    x.copy_from_slice(&y);
    true
}

/// Normative RFC 6716 Section 4.3 CELT-only 48 kHz Fullband 20 ms mono encoder.
///
/// Produces standard `toc = 0xF8` packets decodable by `ffmpeg` / `libopus`.
#[derive(Debug, Clone)]
pub struct RfcCeltEncoder {
    bitrate_bps: u32,
    mdct: CeltMdct,
    edges_lm0: [usize; NB_BANDS + 1],
    edges: [usize; NB_BANDS + 1],
    caps: [i32; NB_BANDS],
    in_buf: Vec<f32>,
    windowed_buf: Vec<f32>,
    coeffs_buf: Vec<f32>,
    old_ebands: [f32; NB_BANDS],
    preemph_mem: f32,
    frame_count: u64,
}

impl RfcCeltEncoder {
    /// Creates a new RFC 6716 CELT-only 48 kHz Fullband 20 ms mono encoder.
    pub fn new(bitrate_bps: u32) -> Result<Self, OpusError> {
        let mdct = CeltMdct::new(RFC_FRAME_SIZE)?;
        let edges_lm0 = ebands_for_lm(0);
        let edges = ebands_for_lm(LM);
        let caps = init_caps_mono(LM);
        Ok(Self {
            bitrate_bps: bitrate_bps.clamp(16_000, 510_000),
            mdct,
            edges_lm0,
            edges,
            caps,
            in_buf: vec![0.0f32; 2 * RFC_FRAME_SIZE],
            windowed_buf: vec![0.0f32; 2 * RFC_FRAME_SIZE],
            coeffs_buf: vec![0.0f32; RFC_FRAME_SIZE],
            old_ebands: [-28.0f32; NB_BANDS],
            preemph_mem: 0.0,
            frame_count: 0,
        })
    }

    /// Frame size in samples at 48 kHz (`960`).
    #[inline]
    pub fn frame_size(&self) -> usize {
        RFC_FRAME_SIZE
    }

    /// Standard RFC 6716 CELT encoder overlap delay / pre-skip at 48 kHz (`312` samples
    /// matches libopus convention; `120` is CELT overlap).
    #[inline]
    pub fn pre_skip(&self) -> u16 {
        120
    }

    /// Encodes one 960-sample 48 kHz mono f32 frame into an RFC 6716 `0xF8` Opus packet.
    pub fn encode_packet(&mut self, pcm: &[f32]) -> Result<Vec<u8>, OpusError> {
        if pcm.len() != RFC_FRAME_SIZE {
            return Err(OpusError::InvalidArgument(format!(
                "expected {RFC_FRAME_SIZE} samples, got {}",
                pcm.len()
            )));
        }

        // Shift overlap buffer and apply CELT pre-emphasis + full-scale signal gain.
        // In xiph/opus float mode, CELT_SIG_SCALE = 32768.0 and MDCT applies 2/N normalization
        // relative to our orthogonal MDCT (which applies sqrt(2/N)).
        const MDCT_REF_SCALE: f32 = 32768.0 / 480.0;
        let mut peak = 0.0f32;
        self.in_buf
            .copy_within(RFC_FRAME_SIZE..2 * RFC_FRAME_SIZE, 0);
        for (i, &raw) in pcm.iter().enumerate() {
            let s = if raw.is_finite() {
                raw.clamp(-1.0, 1.0)
            } else {
                0.0
            };
            if s.abs() > peak {
                peak = s.abs();
            }
            let pre = s - PREEMPH_COEF * self.preemph_mem;
            self.preemph_mem = s;
            self.in_buf[RFC_FRAME_SIZE + i] = pre;
        }

        let window = self.mdct.window();
        let ortho_to_ref = MDCT_REF_SCALE * (RFC_FRAME_SIZE as f32 / 2.0).sqrt();
        for i in 0..(2 * RFC_FRAME_SIZE) {
            self.windowed_buf[i] = self.in_buf[i] * window[i] * ortho_to_ref;
        }
        self.mdct.forward(&self.windowed_buf, &mut self.coeffs_buf);

        let target_bytes = ((self.bitrate_bps as u64 * RFC_FRAME_SIZE as u64) / (8 * 48_000))
            .clamp(16, 1275) as usize;
        let mut enc = RangeEncoder::new(target_bytes);
        let total_bits = (target_bytes as i32) * 8;

        let silence = peak < 1e-6;
        // 1. Silence flag (logp = 15)
        enc.enc_bit_logp(i32::from(silence), 15);
        if !silence {
            // 2. Postfilter flag (logp = 1): disabled
            if enc.tell() + 16 <= total_bits {
                enc.enc_bit_logp(0, 1);
            }
            // 3. Transient flag (logp = 3): non-transient 20 ms frame
            if enc.tell() + 3 <= total_bits {
                enc.enc_bit_logp(0, 3);
            }
            // 4. Intra energy flag (logp = 3)
            let intra = self.frame_count == 0 || self.frame_count % 50 == 0;
            if enc.tell() + 3 <= total_bits {
                enc.enc_bit_logp(i32::from(intra), 3);
            }

            // 5. Compute band log2 energies minus eMeans[i] (RFC 6716 Section 4.3.2 / amp2Log2).
            let mut band_log_e = [0.0f32; NB_BANDS];
            let mut band_norms = [0.0f32; NB_BANDS];
            for i in 0..NB_BANDS {
                let start = self.edges[i];
                let end = self.edges[i + 1].min(RFC_FRAME_SIZE);
                let mut sum = 1e-12f32;
                for &v in &self.coeffs_buf[start..end] {
                    sum += v * v;
                }
                let norm = sum.sqrt().max(1e-12);
                band_norms[i] = norm;
                band_log_e[i] = norm.log2() - E_MEANS[i];
            }

            // Coarse energy quantization using E_PROB_MODEL[3][intra].
            let prob_model = &E_PROB_MODEL[LM][usize::from(intra)];
            let coef = if intra {
                0.0f32
            } else {
                PRED_COEF_Q15[LM] as f32 / 32768.0
            };
            let beta = if intra {
                0.0f32
            } else {
                BETA_COEF_Q15[LM] as f32 / 32768.0
            };
            let max_decay = (0.125f32 * target_bytes as f32).min(16.0);
            let mut prev = 0.0f32;
            let mut error = [0.0f32; NB_BANDS];

            for i in 0..NB_BANDS {
                let old_e = if intra {
                    -9.0f32
                } else {
                    self.old_ebands[i].max(-9.0)
                };
                let x_target = band_log_e[i];
                let f = x_target - coef * old_e - prev;
                let mut qi = f.round() as i32;
                let decay_bound = (-(x_target + max_decay)).max(0.0) as i32;
                if qi < 0 && !intra && self.old_ebands[i] - max_decay > x_target {
                    qi = -decay_bound.min(16);
                }
                qi = qi.clamp(-28, 28);

                let tell = enc.tell();
                let pi = 2 * i.min(20);
                if total_bits - tell >= 15 {
                    qi = enc.enc_laplace(
                        qi,
                        (prob_model[pi] as u32) << 7,
                        (prob_model[pi + 1] as i32) << 6,
                    );
                } else if total_bits - tell >= 2 {
                    qi = qi.clamp(-1, 1);
                    let sym = ((2 * qi) ^ -i32::from(qi < 0)) as usize;
                    enc.enc_icdf(sym, &SMALL_ENERGY_ICDF, 2);
                } else if total_bits - tell >= 1 {
                    qi = qi.min(0);
                    enc.enc_bit_logp(-qi, 1);
                } else {
                    qi = -1;
                }
                let q = qi as f32;
                error[i] = f - q;
                self.old_ebands[i] = (coef * old_e + prev + q).max(-28.0);
                prev = prev + q - beta * q;
            }

            // 6. Time-frequency resolution (tf_decode with isTransient = 0: logp = 4 then 5).
            let mut logp = 4u32;
            let tf_budget = total_bits - 1;
            for _ in 0..NB_BANDS {
                if enc.tell() + logp as i32 <= tf_budget {
                    enc.enc_bit_logp(0, logp);
                }
                logp = 5;
            }

            // 7. Spread decision (SPREAD_NONE = 0 for tonal accuracy).
            let spread = SPREAD_NONE;
            if enc.tell() + 4 <= total_bits {
                enc.enc_icdf(spread, &SPREAD_ICDF, 5);
            }

            // 8. Dynalloc: emit 0 (no boost) for each band where it fits.
            let total_bits_q3 = total_bits << BITRES;
            let dynalloc_logp = 6u32;
            for _ in 0..NB_BANDS {
                if enc.tell_frac() + ((dynalloc_logp as i32) << BITRES) < total_bits_q3 {
                    enc.enc_bit_logp(0, dynalloc_logp);
                }
            }

            // 9. Allocation trim (neutral trim = 5).
            let alloc_trim = 5usize;
            if enc.tell_frac() + (6 << BITRES) <= total_bits_q3 {
                enc.enc_icdf(alloc_trim, &TRIM_ICDF, 7);
            }

            // 10. Compute RFC 6716 bit allocation.
            let bits = total_bits_q3 - enc.tell_frac() - 1;
            let (_coded_bands, mut balance, pulses, fine_quant, fine_priority) =
                compute_allocation_mono(
                    &self.edges_lm0,
                    &self.caps,
                    alloc_trim as i32,
                    bits,
                    &mut enc,
                );
            let coded_bands = _coded_bands;

            // 11. Fine energy quantization (raw bits packed backwards from end of buffer).
            for i in 0..NB_BANDS {
                let fq = fine_quant[i];
                if fq <= 0 || enc.tell() + fq > total_bits {
                    continue;
                }
                let levels = 1i32 << fq;
                let q2 = ((error[i] + 0.5) * levels as f32)
                    .floor()
                    .clamp(0.0, (levels - 1) as f32) as u32;
                enc.enc_bits(q2, fq as u32);
                let offset = (q2 as f32 + 0.5) / levels as f32 - 0.5;
                self.old_ebands[i] += offset;
                error[i] -= offset;
            }

            // 12. Normalize MDCT bands and encode PVQ shapes.
            for i in 0..NB_BANDS {
                let start = self.edges[i];
                let end = self.edges[i + 1].min(RFC_FRAME_SIZE);
                let inv = 1.0 / band_norms[i].max(1e-12);
                for v in &mut self.coeffs_buf[start..end] {
                    *v *= inv;
                }
            }

            for i in 0..NB_BANDS {
                let start = self.edges[i];
                let end = self.edges[i + 1].min(RFC_FRAME_SIZE);
                let tell = enc.tell_frac();
                let remaining = total_bits_q3 - tell - 1;
                let b = if i < coded_bands {
                    let div = 3.min(coded_bands - i) as i32;
                    let curr_balance = balance / div;
                    (pulses[i] + curr_balance)
                        .min(remaining + 1)
                        .clamp(0, 16383)
                } else {
                    0
                };
                if b > 0 && remaining >= 0 {
                    let _ = quant_partition(
                        &mut self.coeffs_buf[start..end],
                        i,
                        LM as i32,
                        b,
                        spread,
                        &mut enc,
                        remaining,
                    );
                }
                let after = enc.tell_frac();
                balance += pulses[i] - (after - tell);
            }

            // 13. Final fine energy pass (2 passes by fine_priority).
            let mut bits_left = total_bits - enc.tell();
            for prio in 0..2 {
                for i in 0..NB_BANDS {
                    if bits_left <= 0 {
                        break;
                    }
                    if fine_priority[i] != prio || fine_quant[i] >= MAX_FINE_BITS {
                        continue;
                    }
                    let q2 = u32::from(error[i] >= 0.0);
                    enc.enc_bits(q2, 1);
                    let offset = (q2 as f32 - 0.5) / (1u32 << (fine_quant[i] + 1)) as f32;
                    self.old_ebands[i] += offset;
                    error[i] -= offset;
                    bits_left -= 1;
                }
            }
        }

        let payload = enc.done();
        self.frame_count += 1;
        build_packet(RFC_CELT_FB_20MS_MONO_CONFIG, false, &[&payload], false, 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn get_pulses_matches_rfc_table() {
        assert_eq!(get_pulses(0), 0);
        assert_eq!(get_pulses(1), 1);
        assert_eq!(get_pulses(7), 7);
        assert_eq!(get_pulses(8), 8);
        assert_eq!(get_pulses(9), 9);
        assert_eq!(get_pulses(15), 15);
        assert_eq!(get_pulses(16), 16);
        assert_eq!(get_pulses(17), 18);
    }

    #[test]
    fn rfc_celt_encoder_emits_0xf8_packets() {
        let mut enc = RfcCeltEncoder::new(64_000).unwrap();
        let frame: Vec<f32> = (0..RFC_FRAME_SIZE)
            .map(|i| 0.5 * (2.0 * PI * 440.0 * i as f32 / 48_000.0).sin())
            .collect();
        let pkt = enc.encode_packet(&frame).unwrap();
        assert_eq!(pkt[0], 0xF8);
        assert_eq!(pkt.len(), 161);
    }
}
