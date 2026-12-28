//! RFC 6716 Section 4.3.4 Pyramid Vector Quantization (PVQ / CWRS) and verified
//! CELT entropy/prediction constants.
//!
//! Pure Rust, zero `unsafe`, zero external dependencies.

use std::f32::consts::PI;

use crate::range::{RangeDecoder, RangeEncoder};

/// Verified RFC 6716 CELT mean log2 band energies (`eMeans`, 21 fullband 48 kHz bands).
pub const E_MEANS: [f32; 21] = [
    6.4375, 6.25, 5.75, 5.3125, 5.0625, 4.8125, 4.5, 4.375, 4.875, 4.6875, 4.5625, 4.4375, 4.875,
    4.625, 4.3125, 4.5, 4.375, 4.625, 4.75, 4.4375, 3.75,
];

/// Verified RFC 6716 Section 4.3.2.1 inter-frame prediction coefficients (`pred_coef`, Q15)
/// indexed by `lm` in `0..=3`.
pub const PRED_COEF_Q15: [i32; 4] = [29440, 26112, 21248, 16384];

/// Verified RFC 6716 Section 4.3.2.1 frequency-domain prediction feedback (`beta_coef`, Q15)
/// indexed by `lm` in `0..=3`.
pub const BETA_COEF_Q15: [i32; 4] = [30147, 22282, 12124, 6554];

/// Verified RFC 6716 coarse-energy small-budget inverse CDF (`ftb = 2`).
pub const SMALL_ENERGY_ICDF: [u8; 3] = [2, 1, 0];

/// Verified RFC 6716 allocation trim inverse CDF (`ftb = 7`, values `0..=10`).
pub const TRIM_ICDF: [u8; 11] = [126, 124, 119, 109, 87, 41, 19, 9, 4, 2, 0];

/// Verified RFC 6716 spreading decision inverse CDF (`ftb = 5`, values `0..=3`).
pub const SPREAD_ICDF: [u8; 4] = [25, 23, 2, 0];

/// Verified RFC 6716 postfilter tapset inverse CDF (`ftb = 2`, values `0..=2`).
pub const TAPSET_ICDF: [u8; 3] = [2, 1, 0];

/// Verified RFC 6716 time-frequency resolution selection table indexed by `[lm][4*is_transient + 2*tf_select + tf_changed]`.
pub const TF_SELECT_TABLE: [[i8; 8]; 4] = [
    [0, -1, 0, -1, 0, -1, 0, -1],
    [0, -1, 0, -2, 1, 0, 1, -1],
    [0, -2, 0, -3, 2, 0, 1, -1],
    [0, -2, 0, -3, 3, 0, 1, -1],
];

/// Spreading mode constants (RFC 6716 Section 4.3.4.3).
pub const SPREAD_NONE: usize = 0;
pub const SPREAD_LIGHT: usize = 1;
pub const SPREAD_NORMAL: usize = 2;
pub const SPREAD_AGGRESSIVE: usize = 3;

/// Computes the exact number of `n`-dimensional integer pulse vectors with L1 norm `k`:
/// `V(n, k) = V(n - 1, k) + V(n, k - 1) + V(n - 1, k - 1)` (RFC 6716 Section 4.3.4.2).
///
/// Returns `None` if `V(n, k)` overflows `u32`.
pub fn pvq_num_vectors(n: usize, k: usize) -> Option<u32> {
    if n == 0 {
        return Some(if k == 0 { 1 } else { 0 });
    }
    if k == 0 {
        return Some(1);
    }
    if n == 1 {
        return Some(2);
    }
    let mut row = vec![1u64; k + 1];
    row[0] = 1;
    for v in &mut row[1..] {
        *v = 2;
    }
    for _ in 2..=n {
        let mut prev_diag = row[0];
        for j in 1..=k {
            let cur = row[j];
            let next = cur
                .checked_add(row[j - 1])
                .and_then(|s| s.checked_add(prev_diag))?;
            if next > u32::MAX as u64 {
                return None;
            }
            prev_diag = cur;
            row[j] = next;
        }
    }
    u32::try_from(row[k]).ok()
}

/// Computes the next row of `U(m, j)` satisfying `u[j] = u_prev[j] + u_prev[j-1] + u[j-1]`.
#[inline]
fn cwrs_unext(u: &mut [u32], len: usize, mut ui0: u32) {
    for j in 1..len {
        let ui1 = u[j].wrapping_add(u[j - 1]).wrapping_add(ui0);
        u[j - 1] = ui0;
        ui0 = ui1;
    }
    u[len - 1] = ui0;
}

/// Computes the previous row of `U(m, j)` inverting `cwrs_unext`.
#[inline]
fn cwrs_uprev(u: &mut [u32], len: usize, mut ui0: u32) {
    for j in 1..len {
        let ui1 = u[j].wrapping_sub(u[j - 1]).wrapping_sub(ui0);
        u[j - 1] = ui0;
        ui0 = ui1;
    }
    u[len - 1] = ui0;
}

/// Computes row `n` of the RFC 6716 CWRS table `U(n, 0..=k+1)` and returns `V(n, k)`.
fn cwrs_urow(n: usize, k: usize) -> Option<(Vec<u32>, u32)> {
    if n < 2 || k == 0 {
        return None;
    }
    let total = pvq_num_vectors(n, k)?;
    let len = k + 2;
    let mut u = vec![0u32; len];
    u[0] = 0;
    u[1] = 1;
    for (j, slot) in u.iter_mut().enumerate().skip(2) {
        *slot = ((j as u32) << 1) - 1;
    }
    for _ in 2..n {
        cwrs_unext(&mut u[1..], k + 1, 1);
    }
    debug_assert_eq!(u[k].wrapping_add(u[k + 1]), total);
    Some((u, total))
}

/// Encodes an integer pulse vector `y` of length `n` with L1 norm `k` into its
/// unique RFC 6716 Section 4.3.4.2 CWRS combinadic index `(index, total)` where
/// `total = V(n, k)`.
pub fn cwrs_encode(y: &[i32], k: usize) -> Option<(u32, u32)> {
    let n = y.len();
    if n == 0 {
        return if k == 0 { Some((0, 1)) } else { None };
    }
    let norm: usize = y.iter().map(|&c| c.unsigned_abs() as usize).sum();
    if norm != k {
        return None;
    }
    if k == 0 {
        return Some((0, 1));
    }
    if n == 1 {
        return Some((u32::from(y[0] < 0), 2));
    }
    let total = pvq_num_vectors(n, k)?;
    let mut u = vec![0u32; k + 2];
    u[0] = 0;
    for (j, slot) in u.iter_mut().enumerate().skip(1) {
        *slot = ((j as u32) << 1) - 1;
    }
    let mut acc_k = y[n - 1].unsigned_abs() as usize;
    let mut idx = u32::from(y[n - 1] < 0);
    let mut j = n - 2;
    idx = idx.wrapping_add(u[acc_k]);
    acc_k += y[j].unsigned_abs() as usize;
    if y[j] < 0 {
        idx = idx.wrapping_add(u[acc_k + 1]);
    }
    while j > 0 {
        j -= 1;
        cwrs_unext(&mut u, k + 2, 0);
        idx = idx.wrapping_add(u[acc_k]);
        acc_k += y[j].unsigned_abs() as usize;
        if y[j] < 0 {
            idx = idx.wrapping_add(u[acc_k + 1]);
        }
    }
    debug_assert_eq!(u[acc_k].wrapping_add(u[acc_k + 1]), total);
    Some((idx, total))
}

/// Decodes an RFC 6716 Section 4.3.4.2 CWRS index `idx` in `0..V(n, k)` back into
/// its unique length-`n` pulse vector `y` with L1 norm `k`.
pub fn cwrs_decode(n: usize, k: usize, mut idx: u32) -> Option<Vec<i32>> {
    if n == 0 {
        return if k == 0 && idx == 0 {
            Some(Vec::new())
        } else {
            None
        };
    }
    if k == 0 {
        return if idx == 0 { Some(vec![0i32; n]) } else { None };
    }
    if n == 1 {
        return if idx < 2 {
            Some(vec![if idx == 0 { k as i32 } else { -(k as i32) }])
        } else {
            None
        };
    }
    let (mut u, total) = cwrs_urow(n, k)?;
    if idx >= total {
        return None;
    }
    let mut y = vec![0i32; n];
    let mut rem = k;
    for slot in &mut y {
        let mut p = u[rem + 1];
        let neg = idx >= p;
        if neg {
            idx -= p;
        }
        let yj_start = rem;
        p = u[rem];
        while p > idx {
            rem -= 1;
            p = u[rem];
        }
        idx -= p;
        let mag = (yj_start - rem) as i32;
        *slot = if neg { -mag } else { mag };
        cwrs_uprev(&mut u, rem + 2, 0);
    }
    Some(y)
}

/// Encodes a PVQ pulse vector `y` (length `n`, L1 norm `k`) into the range coder.
pub fn encode_pulses(y: &[i32], k: usize, enc: &mut RangeEncoder) -> bool {
    if let Some((idx, total)) = cwrs_encode(y, k) {
        enc.enc_uint(idx, total);
        !enc.has_error()
    } else {
        false
    }
}

/// Decodes a PVQ pulse vector of length `n` and L1 norm `k` from the range coder.
pub fn decode_pulses(n: usize, k: usize, dec: &mut RangeDecoder<'_>) -> Option<Vec<i32>> {
    let total = pvq_num_vectors(n, k)?;
    let idx = dec.dec_uint(total);
    cwrs_decode(n, k, idx)
}

/// Greedy algebraic PVQ search (RFC 6716 Section 4.3.4.1 `alg_quant`).
///
/// Finds an integer vector `iy` of length `x.len()` with L1 norm `k` maximizing
/// `<x, iy> / ||iy||_2`.
pub fn pvq_search(x: &[f32], k: usize) -> Vec<i32> {
    let n = x.len();
    let mut iy = vec![0i32; n];
    if n == 0 || k == 0 {
        return iy;
    }

    let mut y = vec![0.0f32; n];
    let mut signx = vec![1i32; n];
    let mut ax = vec![0.0f32; n];
    let mut sum_ax = 0.0f32;

    for i in 0..n {
        if x[i] < 0.0 {
            signx[i] = -1;
            ax[i] = -x[i];
        } else {
            signx[i] = 1;
            ax[i] = x[i];
        }
        sum_ax += ax[i];
    }

    let mut xy = 0.0f32;
    let mut yy = 0.0f32;
    let mut pulses_left = k;

    // Initial L1 projection when k is large relative to n.
    if k > (n >> 1) && sum_ax > 1e-12 {
        let scale = (k as f32 - 0.5) / sum_ax;
        let mut init_sum = 0usize;
        for i in 0..n {
            let q = (ax[i] * scale).floor().max(0.0) as usize;
            let q_clamped = q.min(pulses_left.saturating_sub(init_sum));
            iy[i] = q_clamped as i32;
            y[i] = q_clamped as f32;
            xy += ax[i] * y[i];
            yy += y[i] * y[i];
            init_sum += q_clamped;
        }
        pulses_left -= init_sum;
    }

    // Greedy refinement for remaining pulses maximizing (xy + ax[j])^2 / (yy + 2*y[j] + 1).
    for _ in 0..pulses_left {
        let mut best_id = 0usize;
        let mut best_num = -1.0f32;
        let mut best_den = 1.0f32;
        for j in 0..n {
            let rxy = xy + ax[j];
            let ryy = yy + 2.0 * y[j] + 1.0;
            let num = rxy * rxy;
            if num * best_den > best_num * ryy {
                best_num = num;
                best_den = ryy;
                best_id = j;
            }
        }
        xy += ax[best_id];
        yy += 2.0 * y[best_id] + 1.0;
        y[best_id] += 1.0;
        iy[best_id] += 1;
    }

    for i in 0..n {
        if signx[i] < 0 {
            iy[i] = -iy[i];
        }
    }
    iy
}

/// Normalizes an integer PVQ vector `iy` to unit L2 norm.
pub fn pvq_normalize(iy: &[i32]) -> Vec<f32> {
    let mut sum_sq = 0.0f32;
    for &v in iy {
        let f = v as f32;
        sum_sq += f * f;
    }
    if sum_sq <= 1e-12 {
        return vec![0.0f32; iy.len()];
    }
    let inv = 1.0 / sum_sq.sqrt();
    iy.iter().map(|&v| v as f32 * inv).collect()
}

/// RFC 6716 Section 4.3.4.3 Givens spreading rotation (`exp_rotation`).
///
/// `dir = 1` applies the forward encoder rotation; `dir = -1` applies the exact inverse.
pub fn exp_rotation(x: &mut [f32], len: usize, dir: i32, stride: usize, k: usize, spread: usize) {
    const SPREAD_FACTOR: [f32; 3] = [15.0, 10.0, 5.0];
    if spread == SPREAD_NONE || len < 2 || 2 * k >= len {
        return;
    }
    let factor = SPREAD_FACTOR[(spread - 1).min(2)];
    let gain = (len as f32) / (len as f32 + factor * k as f32);
    let theta = 0.5 * PI * gain * gain;
    let (s, c) = theta.sin_cos();

    let mut stride2 = 0usize;
    if len >= 8 * stride {
        stride2 = 1;
        while (stride2 * stride2 + stride2) * stride + (stride >> 2) < len {
            stride2 += 1;
        }
    }
    let n = len / stride;
    for i in 0..stride {
        let start = i * n;
        if dir > 0 {
            for j in (0..n.saturating_sub(1)).rev() {
                let x1 = x[start + j];
                let x2 = x[start + j + 1];
                x[start + j] = c * x1 + s * x2;
                x[start + j + 1] = -s * x1 + c * x2;
            }
            if stride2 > 0 {
                for j in (0..n.saturating_sub(stride2)).rev() {
                    let x1 = x[start + j];
                    let x2 = x[start + j + stride2];
                    x[start + j] = c * x1 + s * x2;
                    x[start + j + stride2] = -s * x1 + c * x2;
                }
            }
        } else {
            if stride2 > 0 {
                for j in 0..n.saturating_sub(stride2) {
                    let x1 = x[start + j];
                    let x2 = x[start + j + stride2];
                    x[start + j] = c * x1 - s * x2;
                    x[start + j + stride2] = s * x1 + c * x2;
                }
            }
            for j in 0..n.saturating_sub(1) {
                let x1 = x[start + j];
                let x2 = x[start + j + 1];
                x[start + j] = c * x1 - s * x2;
                x[start + j + 1] = s * x1 + c * x2;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pvq_cardinality_matches_known_values() {
        assert_eq!(pvq_num_vectors(1, 0), Some(1));
        assert_eq!(pvq_num_vectors(1, 3), Some(2));
        assert_eq!(pvq_num_vectors(2, 1), Some(4));
        assert_eq!(pvq_num_vectors(2, 2), Some(8));
        assert_eq!(pvq_num_vectors(3, 1), Some(6));
        assert_eq!(pvq_num_vectors(3, 2), Some(18));
        assert_eq!(pvq_num_vectors(4, 1), Some(8));
        assert_eq!(pvq_num_vectors(4, 2), Some(32));
        assert_eq!(pvq_num_vectors(8, 3), Some(688));
    }

    #[test]
    fn cwrs_bijection_exhaustive_small() {
        for n in 1..=5 {
            for k in 0..=4 {
                let total = pvq_num_vectors(n, k).unwrap();
                for idx in 0..total {
                    let vec = cwrs_decode(n, k, idx).unwrap();
                    assert_eq!(vec.len(), n);
                    let norm: usize = vec.iter().map(|&c| c.unsigned_abs() as usize).sum();
                    assert_eq!(norm, k, "n={n} k={k} idx={idx} vec={vec:?}");
                    let (re_idx, re_total) = cwrs_encode(&vec, k).unwrap();
                    assert_eq!(re_total, total);
                    assert_eq!(re_idx, idx, "n={n} k={k} vec={vec:?}");
                }
            }
        }
    }

    #[test]
    fn pvq_range_coder_round_trip() {
        let x = [0.7f32, -0.4, 0.1, 0.55, -0.2, 0.05, 0.0, -0.15];
        let k = 6usize;
        let iy = pvq_search(&x, k);
        let norm: usize = iy.iter().map(|&c| c.unsigned_abs() as usize).sum();
        assert_eq!(norm, k);

        let mut enc = RangeEncoder::new(64);
        assert!(encode_pulses(&iy, k, &mut enc));
        let buf = enc.done();

        let mut dec = RangeDecoder::new(&buf);
        let decoded = decode_pulses(x.len(), k, &mut dec).unwrap();
        assert_eq!(decoded, iy);
        assert!(!dec.has_error());

        let unit = pvq_normalize(&decoded);
        let energy: f32 = unit.iter().map(|v| v * v).sum();
        assert!((energy - 1.0).abs() < 1e-5);
    }

    #[test]
    fn exp_rotation_forward_inverse_round_trip() {
        let orig = [0.5f32, -0.3, 0.2, 0.1, -0.4, 0.6, -0.2, 0.35, 0.15, -0.1];
        let mut buf = orig;
        exp_rotation(&mut buf, orig.len(), 1, 1, 2, SPREAD_NORMAL);
        assert!(orig
            .iter()
            .zip(buf.iter())
            .any(|(a, b)| (a - b).abs() > 1e-4));
        exp_rotation(&mut buf, orig.len(), -1, 1, 2, SPREAD_NORMAL);
        for (a, b) in orig.iter().zip(buf.iter()) {
            assert!((a - b).abs() < 1e-5, "mismatch: {a} vs {b}");
        }
    }
}
