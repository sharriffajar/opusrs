//! RFC 6716 Section 4.1 range encoder and decoder.
//!
//! Implements the exact 32-bit carry-propagating arithmetic coder used by Opus,
//! including `ec_enc_uint`/`ec_dec_uint`, `ec_enc_bit_logp`/`ec_dec_bit_logp`,
//! `ec_enc_icdf`/`ec_dec_icdf`, and raw bits packed backwards from the end of
//! the packet buffer.

const EC_SYM_BITS: u32 = 8;
const EC_CODE_BITS: u32 = 32;
const EC_SYM_MAX: u32 = (1 << EC_SYM_BITS) - 1;
const EC_CODE_SHIFT: u32 = EC_CODE_BITS - EC_SYM_BITS - 1;
const EC_CODE_TOP: u32 = 1 << (EC_CODE_BITS - 1);
const EC_CODE_BOT: u32 = EC_CODE_TOP >> EC_SYM_BITS;
const EC_CODE_EXTRA: u32 = (EC_CODE_BITS - 2) % EC_SYM_BITS + 1;
const EC_UINT_BITS: u32 = 8;

/// Returns `floor(log2(v)) + 1` for `v > 0`, or `0` for `v == 0`.
#[inline]
pub fn ec_ilog(v: u32) -> u32 {
    32 - v.leading_zeros()
}

/// RFC 6716 Section 4.1 range encoder.
#[derive(Debug, Clone)]
pub struct RangeEncoder {
    buf: Vec<u8>,
    storage: usize,
    offs: usize,
    end_offs: usize,
    end_window: u32,
    nend_bits: u32,
    nbits_total: i32,
    val: u32,
    rng: u32,
    rem: i32,
    ext: usize,
    error: bool,
}

impl RangeEncoder {
    /// Creates a new fixed-capacity range encoder writing into at most `max_bytes` bytes.
    pub fn new(max_bytes: usize) -> Self {
        let storage = max_bytes.max(1);
        Self {
            buf: vec![0u8; storage],
            storage,
            offs: 0,
            end_offs: 0,
            end_window: 0,
            nend_bits: 0,
            nbits_total: EC_CODE_BITS as i32 + 1,
            val: 0,
            rng: EC_CODE_TOP,
            rem: -1,
            ext: 0,
            error: false,
        }
    }

    /// Maximum packet size in bytes.
    #[inline]
    pub fn storage(&self) -> usize {
        self.storage
    }

    /// Returns true if the encoder ran out of buffer space.
    #[inline]
    pub fn has_error(&self) -> bool {
        self.error
    }

    /// Current lower-bound bit count used so far (whole bits).
    #[inline]
    pub fn tell(&self) -> i32 {
        self.nbits_total - ec_ilog(self.rng) as i32
    }

    /// Current fractional bit count in 1/8-bit units (RFC 6716 `ec_tell_frac`).
    pub fn tell_frac(&self) -> i32 {
        tell_frac_impl(self.nbits_total, self.rng)
    }

    /// Number of remaining whole bits available in the packet buffer.
    #[inline]
    pub fn bits_remaining(&self) -> i32 {
        (self.storage as i32 * 8) - self.tell()
    }

    #[inline]
    fn write_byte(&mut self, value: u8) -> bool {
        if self.offs + self.end_offs >= self.storage {
            self.error = true;
            return false;
        }
        self.buf[self.offs] = value;
        self.offs += 1;
        true
    }

    #[inline]
    fn write_byte_at_end(&mut self, value: u8) -> bool {
        if self.offs + self.end_offs >= self.storage {
            self.error = true;
            return false;
        }
        self.end_offs += 1;
        self.buf[self.storage - self.end_offs] = value;
        true
    }

    fn carry_out(&mut self, c: i32) {
        if c != EC_SYM_MAX as i32 {
            let carry = c >> EC_SYM_BITS;
            if self.rem >= 0 {
                let b = (self.rem + carry) as u8;
                let _ = self.write_byte(b);
            }
            if self.ext > 0 {
                let sym = ((EC_SYM_MAX as i32 + carry) & EC_SYM_MAX as i32) as u8;
                let count = self.ext;
                self.ext = 0;
                for _ in 0..count {
                    let _ = self.write_byte(sym);
                }
            }
            self.rem = c & EC_SYM_MAX as i32;
        } else {
            self.ext += 1;
        }
    }

    fn normalize(&mut self) {
        while self.rng <= EC_CODE_BOT {
            self.carry_out((self.val >> EC_CODE_SHIFT) as i32);
            self.val = (self.val << EC_SYM_BITS) & (EC_CODE_TOP - 1);
            self.rng <<= EC_SYM_BITS;
            self.nbits_total += EC_SYM_BITS as i32;
        }
    }

    /// Encodes a symbol with cumulative frequency interval `[fl, fh)` out of `ft`.
    pub fn encode(&mut self, fl: u32, fh: u32, ft: u32) {
        if ft == 0 || fl >= fh || fh > ft {
            self.error = true;
            return;
        }
        let r = self.rng / ft;
        if fl > 0 {
            self.val = self.val.wrapping_add(self.rng.wrapping_sub(r * (ft - fl)));
            self.rng = r * (fh - fl);
        } else {
            self.rng = self.rng.wrapping_sub(r * (ft - fh));
        }
        self.normalize();
    }

    /// Encodes a symbol with binary power-of-two total frequency `1 << ftb`.
    pub fn encode_bin(&mut self, fl: u32, fh: u32, bits: u32) {
        if bits == 0 || bits > 30 {
            self.error = true;
            return;
        }
        let ft = 1u32 << bits;
        if fl >= fh || fh > ft {
            self.error = true;
            return;
        }
        let r = self.rng >> bits;
        if fl > 0 {
            self.val = self.val.wrapping_add(self.rng.wrapping_sub(r * (ft - fl)));
            self.rng = r * (fh - fl);
        } else {
            self.rng = self.rng.wrapping_sub(r * (ft - fh));
        }
        self.normalize();
    }

    /// Encodes a single bit where `1` has probability `2^(-logp)` (RFC 6716 `ec_enc_bit_logp`).
    pub fn enc_bit_logp(&mut self, val: i32, logp: u32) {
        if logp == 0 || logp >= 31 {
            self.error = true;
            return;
        }
        let r = self.rng;
        let l = self.val;
        let s = r >> logp;
        let r_minus_s = r.wrapping_sub(s);
        if val != 0 {
            self.val = l.wrapping_add(r_minus_s);
            self.rng = s;
        } else {
            self.rng = r_minus_s;
        }
        self.normalize();
    }

    /// Encodes a symbol using an inverse CDF table with total frequency `1 << ftb`
    /// (RFC 6716 `ec_enc_icdf`).
    pub fn enc_icdf(&mut self, s: usize, icdf: &[u8], ftb: u32) {
        if ftb == 0 || ftb > 8 || s >= icdf.len() {
            self.error = true;
            return;
        }
        let r = self.rng >> ftb;
        let hi = icdf[s] as u32;
        if s > 0 {
            let lo = icdf[s - 1] as u32;
            self.val = self.val.wrapping_add(self.rng.wrapping_sub(r * lo));
            self.rng = r * lo.saturating_sub(hi);
        } else {
            self.rng = self.rng.wrapping_sub(r * hi);
        }
        self.normalize();
    }

    /// Encodes raw bits at the end of the packet buffer (RFC 6716 `ec_enc_bits`).
    pub fn enc_bits(&mut self, fl: u32, bits: u32) {
        if bits == 0 {
            return;
        }
        let mut window = self.end_window;
        let mut used = self.nend_bits;
        if used + bits > 32 {
            while used >= EC_SYM_BITS {
                let _ = self.write_byte_at_end((window & EC_SYM_MAX) as u8);
                window >>= EC_SYM_BITS;
                used -= EC_SYM_BITS;
            }
        }
        let masked = if bits == 32 {
            fl
        } else {
            fl & ((1u32 << bits) - 1)
        };
        window |= masked.wrapping_shl(used);
        used += bits;
        self.end_window = window;
        self.nend_bits = used;
        self.nbits_total += bits as i32;
    }

    /// Encodes a uniformly distributed unsigned integer in `0..ft` (RFC 6716 `ec_enc_uint`).
    pub fn enc_uint(&mut self, fl: u32, ft: u32) {
        if ft == 0 || fl >= ft {
            self.error = true;
            return;
        }
        if ft == 1 {
            return;
        }
        let mut ft_m1 = ft - 1;
        let mut ftb = ec_ilog(ft_m1);
        if ftb > EC_UINT_BITS {
            ftb -= EC_UINT_BITS;
            ft_m1 = (ft_m1 >> ftb) + 1;
            let hi = fl >> ftb;
            self.encode(hi, hi + 1, ft_m1);
            let lo = fl & ((1u32 << ftb) - 1);
            self.enc_bits(lo, ftb);
        } else {
            self.encode(fl, fl + 1, ft);
        }
    }

    /// Encodes a signed integer using the RFC 6716 Section 4.1.4 Laplace probability model.
    ///
    /// Returns the (possibly clamped) value that was actually encoded.
    pub fn enc_laplace(&mut self, value: i32, mut fs: u32, decay: i32) -> i32 {
        let mut val = value;
        let mut fl = 0u32;
        if val != 0 {
            let s = -(i32::from(val < 0));
            val = (val + s) ^ s;
            fl = fs;
            fs = laplace_get_freq1(fs, decay);
            let mut i = 1i32;
            while fs > 0 && i < val {
                fs *= 2;
                fl += fs + 2 * LAPLACE_MINP;
                fs = ((fs as i64 * decay as i64) >> 15) as u32;
                i += 1;
            }
            let encoded = if fs == 0 {
                let mut ndi_max =
                    (32768i32 - fl as i32 + LAPLACE_MINP as i32 - 1) >> LAPLACE_LOG_MINP;
                ndi_max = (ndi_max - s) >> 1;
                let di = (val - i).min(ndi_max - 1).max(0);
                fl = (fl as i32 + (2 * di + 1 + s) * LAPLACE_MINP as i32) as u32;
                fs = LAPLACE_MINP.min(32768u32.saturating_sub(fl));
                (i + di + s) ^ s
            } else {
                fs += LAPLACE_MINP;
                fl += fs & (!s as u32);
                value
            };
            self.encode_bin(fl, (fl + fs).min(32768), 15);
            encoded
        } else {
            self.encode_bin(fl, (fl + fs).min(32768), 15);
            0
        }
    }

    /// Finalizes the range coder and returns the fixed-size packet buffer.
    ///
    /// If the caller wants a minimally sized packet buffer, use `done_trimmed`.
    pub fn done(mut self) -> Vec<u8> {
        self.finalize();
        self.buf
    }

    /// Finalizes the range coder and returns a compact buffer containing only the
    /// range-coded front bytes and any raw bits written at the end.
    pub fn done_trimmed(mut self) -> Vec<u8> {
        self.finalize();
        if self.end_offs == 0 {
            self.buf.truncate(self.offs);
            return self.buf;
        }
        let total = self.offs + self.end_offs;
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(&self.buf[..self.offs]);
        out.extend_from_slice(&self.buf[self.storage - self.end_offs..self.storage]);
        out
    }

    fn finalize(&mut self) {
        let mut l = EC_CODE_BITS as i32 - ec_ilog(self.rng) as i32;
        let mut msk = (EC_CODE_TOP - 1) >> l;
        let mut end = self.val.wrapping_add(msk) & !msk;
        if (end | msk) >= self.val.wrapping_add(self.rng) {
            l += 1;
            msk >>= 1;
            end = self.val.wrapping_add(msk) & !msk;
        }
        while l > 0 {
            self.carry_out((end >> EC_CODE_SHIFT) as i32);
            end = (end << EC_SYM_BITS) & (EC_CODE_TOP - 1);
            l -= EC_SYM_BITS as i32;
        }
        if self.rem >= 0 || self.ext > 0 {
            self.carry_out(0);
        }

        // Flush remaining raw bits into the tail of the buffer.
        let mut window = self.end_window;
        let mut used = self.nend_bits;
        while used >= EC_SYM_BITS {
            let _ = self.write_byte_at_end((window & EC_SYM_MAX) as u8);
            window >>= EC_SYM_BITS;
            used -= EC_SYM_BITS;
        }
        if used > 0 {
            if self.offs + self.end_offs >= self.storage {
                if self.storage > 0 && self.end_offs > 0 {
                    // Preserve any already-written bytes without overflowing.
                }
                self.error = true;
            } else {
                let _ = self.write_byte_at_end((window & EC_SYM_MAX) as u8);
            }
        }
        self.end_window = 0;
        self.nend_bits = 0;
    }
}

/// RFC 6716 Section 4.1 range decoder.
#[derive(Debug, Clone)]
pub struct RangeDecoder<'a> {
    buf: &'a [u8],
    storage: usize,
    offs: usize,
    end_offs: usize,
    end_window: u32,
    nend_bits: u32,
    nbits_total: i32,
    val: u32,
    rng: u32,
    rem: u32,
    ext: u32,
    error: bool,
}

impl<'a> RangeDecoder<'a> {
    /// Initializes a range decoder over `buf`.
    pub fn new(buf: &'a [u8]) -> Self {
        let mut dec = Self {
            buf,
            storage: buf.len(),
            offs: 0,
            end_offs: 0,
            end_window: 0,
            nend_bits: 0,
            nbits_total: EC_CODE_BITS as i32 + 1 - ((EC_CODE_BITS - EC_CODE_EXTRA) as i32 / 8) * 8,
            val: 0,
            rng: 1 << EC_CODE_EXTRA,
            rem: 0,
            ext: 0,
            error: false,
        };
        dec.rem = dec.read_byte();
        dec.val = dec
            .rng
            .wrapping_sub(1)
            .wrapping_sub(dec.rem >> (EC_SYM_BITS - EC_CODE_EXTRA));
        dec.normalize();
        dec
    }

    /// Returns true if the decoder encountered an error or over-read.
    #[inline]
    pub fn has_error(&self) -> bool {
        self.error
    }

    /// Current lower-bound bit count consumed so far (whole bits).
    #[inline]
    pub fn tell(&self) -> i32 {
        self.nbits_total - ec_ilog(self.rng) as i32
    }

    /// Current fractional bit count in 1/8-bit units (RFC 6716 `ec_tell_frac`).
    #[inline]
    pub fn tell_frac(&self) -> i32 {
        tell_frac_impl(self.nbits_total, self.rng)
    }

    /// Total buffer length in bits.
    #[inline]
    pub fn storage_bits(&self) -> i32 {
        (self.storage as i32) * 8
    }

    /// Remaining whole bits in the packet buffer.
    #[inline]
    pub fn bits_remaining(&self) -> i32 {
        self.storage_bits() - self.tell()
    }

    #[inline]
    fn read_byte(&mut self) -> u32 {
        if self.offs < self.storage {
            let b = self.buf[self.offs] as u32;
            self.offs += 1;
            b
        } else {
            0
        }
    }

    #[inline]
    fn read_byte_from_end(&mut self) -> u32 {
        if self.end_offs < self.storage {
            self.end_offs += 1;
            self.buf[self.storage - self.end_offs] as u32
        } else {
            self.error = true;
            0
        }
    }

    fn normalize(&mut self) {
        while self.rng <= EC_CODE_BOT {
            let mut sym = self.rem;
            self.rem = self.read_byte();
            sym =
                ((sym << EC_CODE_EXTRA) | (self.rem >> (EC_SYM_BITS - EC_CODE_EXTRA))) & EC_SYM_MAX;
            self.val = ((self.val << EC_SYM_BITS).wrapping_add(EC_SYM_MAX.wrapping_sub(sym)))
                & (EC_CODE_TOP - 1);
            self.rng <<= EC_SYM_BITS;
            self.nbits_total += EC_SYM_BITS as i32;
        }
    }

    /// Returns the cumulative frequency target for a symbol with total frequency `ft`.
    /// Must be followed by `update(fl, fh, ft)`.
    pub fn decode(&mut self, ft: u32) -> u32 {
        if ft == 0 {
            self.error = true;
            return 0;
        }
        self.ext = self.rng / ft;
        if self.ext == 0 {
            self.error = true;
            return 0;
        }
        let s = self.val / self.ext;
        ft.saturating_sub((s + 1).min(ft))
    }

    /// Returns the cumulative frequency target for a symbol with total frequency `1 << bits`.
    pub fn decode_bin(&mut self, bits: u32) -> u32 {
        if bits == 0 || bits > 30 {
            self.error = true;
            return 0;
        }
        let ft = 1u32 << bits;
        self.ext = self.rng >> bits;
        if self.ext == 0 {
            self.error = true;
            return 0;
        }
        let s = self.val / self.ext;
        ft.saturating_sub((s + 1).min(ft))
    }

    /// Advances the range decoder state after `decode` or `decode_bin`.
    pub fn update(&mut self, fl: u32, fh: u32, ft: u32) {
        if ft == 0 || fl >= fh || fh > ft {
            self.error = true;
            return;
        }
        let s = self.ext.wrapping_mul(ft - fh);
        self.val = self.val.wrapping_sub(s);
        if fl > 0 {
            self.rng = self.ext.wrapping_mul(fh - fl);
        } else {
            self.rng = self.rng.wrapping_sub(s);
        }
        self.normalize();
    }

    /// Decodes a single bit where `1` has probability `2^(-logp)`.
    pub fn dec_bit_logp(&mut self, logp: u32) -> i32 {
        if logp == 0 || logp >= 31 {
            self.error = true;
            return 0;
        }
        let r = self.rng;
        let d = self.val;
        let s = r >> logp;
        let ret = (d < s) as i32;
        if ret == 0 {
            self.val = d.wrapping_sub(s);
            self.rng = r.wrapping_sub(s);
        } else {
            self.rng = s;
        }
        self.normalize();
        ret
    }

    /// Decodes a symbol using an inverse CDF table with total frequency `1 << ftb`.
    pub fn dec_icdf(&mut self, icdf: &[u8], ftb: u32) -> usize {
        if ftb == 0 || ftb > 8 || icdf.is_empty() {
            self.error = true;
            return 0;
        }
        let mut s = self.rng;
        let d = self.val;
        let r = self.rng >> ftb;
        let mut ret = 0usize;
        let mut t;
        loop {
            t = s;
            s = r.wrapping_mul(icdf[ret] as u32);
            if d >= s {
                break;
            }
            ret += 1;
            if ret >= icdf.len() {
                self.error = true;
                return icdf.len() - 1;
            }
        }
        self.val = d.wrapping_sub(s);
        self.rng = t.wrapping_sub(s);
        self.normalize();
        ret
    }

    /// Decodes raw bits packed backwards from the end of the packet buffer.
    pub fn dec_bits(&mut self, bits: u32) -> u32 {
        if bits == 0 {
            return 0;
        }
        let mut window = self.end_window;
        let mut available = self.nend_bits;
        if available < bits {
            while available <= 32 - EC_SYM_BITS && self.end_offs < self.storage {
                window |= self.read_byte_from_end() << available;
                available += EC_SYM_BITS;
            }
            if available < bits {
                self.error = true;
            }
        }
        let mask = if bits == 32 {
            u32::MAX
        } else {
            (1u32 << bits) - 1
        };
        let ret = window & mask;
        window = if bits == 32 { 0 } else { window >> bits };
        available = available.saturating_sub(bits);
        self.end_window = window;
        self.nend_bits = available;
        self.nbits_total += bits as i32;
        ret
    }

    /// Decodes a uniformly distributed unsigned integer in `0..ft`.
    pub fn dec_uint(&mut self, ft: u32) -> u32 {
        if ft == 0 {
            self.error = true;
            return 0;
        }
        if ft == 1 {
            return 0;
        }
        let mut ft_m1 = ft - 1;
        let mut ftb = ec_ilog(ft_m1);
        if ftb > EC_UINT_BITS {
            ftb -= EC_UINT_BITS;
            ft_m1 = (ft_m1 >> ftb) + 1;
            let s = self.decode(ft_m1);
            self.update(s, s + 1, ft_m1);
            let t = (s << ftb) | self.dec_bits(ftb);
            if t >= ft {
                self.error = true;
                return ft - 1;
            }
            t
        } else {
            let s = self.decode(ft);
            self.update(s, s + 1, ft);
            s
        }
    }

    /// Decodes a signed integer using the RFC 6716 Section 4.1.4 Laplace probability model.
    pub fn dec_laplace(&mut self, mut fs: u32, decay: i32) -> i32 {
        let mut val = 0i32;
        let mut fl = 0u32;
        let fm = self.decode_bin(15);
        if fm >= fs {
            val += 1;
            fl = fs;
            fs = laplace_get_freq1(fs, decay) + LAPLACE_MINP;
            while fs > LAPLACE_MINP && fm >= fl + 2 * fs {
                fs *= 2;
                fl += fs;
                fs = (((fs - 2 * LAPLACE_MINP) as i64 * decay as i64) >> 15) as u32;
                fs += LAPLACE_MINP;
                val += 1;
            }
            if fs <= LAPLACE_MINP {
                let di = ((fm - fl) >> (LAPLACE_LOG_MINP + 1)) as i32;
                val += di;
                fl += (2 * di as u32) * LAPLACE_MINP;
            }
            if fm < fl + fs {
                val = -val;
            } else {
                fl += fs;
            }
        }
        self.update(fl, (fl + fs).min(32768), 32768);
        val
    }
}

const LAPLACE_LOG_MINP: u32 = 0;
const LAPLACE_MINP: u32 = 1 << LAPLACE_LOG_MINP;
const LAPLACE_NMIN: u32 = 16;

#[inline]
fn laplace_get_freq1(fs0: u32, decay: i32) -> u32 {
    let ft = 32768i32 - (LAPLACE_MINP * (2 * LAPLACE_NMIN)) as i32 - fs0 as i32;
    if ft <= 0 {
        return 0;
    }
    ((ft as i64 * (16384 - decay) as i64) >> 15).max(0) as u32
}

/// Shared RFC 6716 `ec_tell_frac` implementation using unsigned 32-bit squaring.
#[inline]
fn tell_frac_impl(nbits_total: i32, rng: u32) -> i32 {
    let nbits = nbits_total << 3;
    let mut l = ec_ilog(rng) as i32;
    let mut r: u32 = if l >= 16 {
        rng >> (l - 16)
    } else {
        rng << (16 - l)
    };
    for _ in 0..3 {
        r = r.wrapping_mul(r) >> 15;
        let b = r >> 16;
        l = (l << 1) | b as i32;
        r >>= b;
    }
    nbits - l
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_mixed_symbols_and_raw_bits() {
        let mut enc = RangeEncoder::new(256);
        enc.enc_bit_logp(1, 3);
        enc.enc_bit_logp(0, 15);
        enc.enc_bit_logp(1, 1);
        enc.enc_uint(0, 17);
        enc.enc_uint(16, 17);
        enc.enc_uint(12345, 65536);
        enc.enc_uint(999, 1000);
        enc.enc_bits(0b10110, 5);
        enc.enc_bits(0xAB, 8);
        let icdf: [u8; 4] = [12, 8, 3, 0];
        enc.enc_icdf(0, &icdf, 4);
        enc.enc_icdf(2, &icdf, 4);
        enc.enc_icdf(3, &icdf, 4);
        assert!(!enc.has_error());
        let data = enc.done();

        let mut dec = RangeDecoder::new(&data);
        assert_eq!(dec.dec_bit_logp(3), 1);
        assert_eq!(dec.dec_bit_logp(15), 0);
        assert_eq!(dec.dec_bit_logp(1), 1);
        assert_eq!(dec.dec_uint(17), 0);
        assert_eq!(dec.dec_uint(17), 16);
        assert_eq!(dec.dec_uint(65536), 12345);
        assert_eq!(dec.dec_uint(1000), 999);
        assert_eq!(dec.dec_bits(5), 0b10110);
        assert_eq!(dec.dec_bits(8), 0xAB);
        assert_eq!(dec.dec_icdf(&icdf, 4), 0);
        assert_eq!(dec.dec_icdf(&icdf, 4), 2);
        assert_eq!(dec.dec_icdf(&icdf, 4), 3);
        assert!(!dec.has_error());
    }

    #[test]
    fn round_trip_encode_update_and_bin() {
        let mut enc = RangeEncoder::new(64);
        enc.encode(3, 7, 11);
        enc.encode(0, 1, 5);
        enc.encode_bin(5, 8, 4);
        let data = enc.done();

        let mut dec = RangeDecoder::new(&data);
        let s1 = dec.decode(11);
        assert!((3..7).contains(&s1));
        dec.update(3, 7, 11);
        let s2 = dec.decode(5);
        assert_eq!(s2, 0);
        dec.update(0, 1, 5);
        let s3 = dec.decode_bin(4);
        assert!((5..8).contains(&s3));
        dec.update(5, 8, 16);
        assert!(!dec.has_error());
    }

    #[test]
    fn ec_ilog_values() {
        assert_eq!(ec_ilog(0), 0);
        assert_eq!(ec_ilog(1), 1);
        assert_eq!(ec_ilog(2), 2);
        assert_eq!(ec_ilog(3), 2);
        assert_eq!(ec_ilog(4), 3);
        assert_eq!(ec_ilog(255), 8);
        assert_eq!(ec_ilog(256), 9);
    }

    #[test]
    fn uint_small_large_and_max_bound() {
        let cases: &[(u32, u32)] = &[
            (0, 1),
            (0, 2),
            (1, 2),
            (254, 255),
            (255, 256),
            (256, 257),
            (65_534, 65_535),
            (1_000_000, 1_000_001),
            (0, u32::MAX),
            (u32::MAX / 2, u32::MAX),
            (u32::MAX - 1, u32::MAX),
        ];
        for &(val, ft) in cases {
            let mut enc = RangeEncoder::new(32);
            enc.enc_uint(val, ft);
            assert!(!enc.has_error(), "enc failed for val={val}, ft={ft}");
            let data = enc.done();
            let mut dec = RangeDecoder::new(&data);
            assert_eq!(dec.dec_uint(ft), val, "mismatch for val={val}, ft={ft}");
            assert!(!dec.has_error(), "dec failed for val={val}, ft={ft}");
        }
        // Invalid bounds must flag error without panicking.
        let mut enc = RangeEncoder::new(8);
        enc.enc_uint(0, 0);
        assert!(enc.has_error());
        let mut enc2 = RangeEncoder::new(8);
        enc2.enc_uint(5, 5);
        assert!(enc2.has_error());
    }

    #[test]
    fn tail_collision_and_truncated_buffers() {
        // Fill tiny 2-byte buffer with both range-coded symbols and raw tail bits.
        let mut enc = RangeEncoder::new(2);
        enc.enc_uint(123, 255);
        enc.enc_uint(200, 255);
        enc.enc_bits(0xDEAD, 16);
        let _data = enc.done();
        assert!(enc_has_no_panic_on_overflow());

        // Zero-byte and one-byte packets must never panic on decode.
        for buf in [&[][..], &[0x00][..], &[0xFF][..]] {
            let mut dec = RangeDecoder::new(buf);
            let _ = dec.dec_bit_logp(15);
            let _ = dec.dec_uint(32);
            let _ = dec.dec_bits(5);
            let _ = dec.dec_uint(u32::MAX);
        }
    }

    fn enc_has_no_panic_on_overflow() -> bool {
        let mut enc = RangeEncoder::new(1);
        for _ in 0..8 {
            enc.enc_uint(250, 255);
            enc.enc_bits(0xFF, 8);
        }
        let err = enc.has_error();
        let out = enc.done();
        err && out.len() == 1
    }

    #[test]
    fn tell_and_tell_frac_match_encoder_and_decoder() {
        let mut enc = RangeEncoder::new(128);
        let mut enc_tells = Vec::new();
        let mut enc_fracs = Vec::new();

        enc_tells.push(enc.tell());
        enc_fracs.push(enc.tell_frac());

        enc.enc_bit_logp(0, 15);
        enc_tells.push(enc.tell());
        enc_fracs.push(enc.tell_frac());

        enc.enc_bit_logp(1, 3);
        enc_tells.push(enc.tell());
        enc_fracs.push(enc.tell_frac());

        let icdf: [u8; 4] = [25, 23, 2, 0];
        enc.enc_icdf(2, &icdf, 5);
        enc_tells.push(enc.tell());
        enc_fracs.push(enc.tell_frac());

        enc.enc_uint(42, 129);
        enc_tells.push(enc.tell());
        enc_fracs.push(enc.tell_frac());

        enc.enc_bits(0b101, 3);
        enc_tells.push(enc.tell());
        enc_fracs.push(enc.tell_frac());

        let data = enc.done();
        let mut dec = RangeDecoder::new(&data);

        assert_eq!(dec.tell(), enc_tells[0]);
        assert_eq!(dec.tell_frac(), enc_fracs[0]);

        assert_eq!(dec.dec_bit_logp(15), 0);
        assert_eq!(dec.tell(), enc_tells[1]);
        assert_eq!(dec.tell_frac(), enc_fracs[1]);

        assert_eq!(dec.dec_bit_logp(3), 1);
        assert_eq!(dec.tell(), enc_tells[2]);
        assert_eq!(dec.tell_frac(), enc_fracs[2]);

        assert_eq!(dec.dec_icdf(&icdf, 5), 2);
        assert_eq!(dec.tell(), enc_tells[3]);
        assert_eq!(dec.tell_frac(), enc_fracs[3]);

        assert_eq!(dec.dec_uint(129), 42);
        assert_eq!(dec.tell(), enc_tells[4]);
        assert_eq!(dec.tell_frac(), enc_fracs[4]);

        assert_eq!(dec.dec_bits(3), 0b101);
        assert_eq!(dec.tell(), enc_tells[5]);
        assert_eq!(dec.tell_frac(), enc_fracs[5]);
        assert!(!dec.has_error());
    }

    #[test]
    fn laplace_encode_decode_round_trip() {
        let mut enc = RangeEncoder::new(256);
        let params: &[(i32, u32, i32)] = &[
            (0, 72 << 7, 127 << 6),
            (1, 72 << 7, 127 << 6),
            (-1, 72 << 7, 127 << 6),
            (2, 65 << 7, 129 << 6),
            (-3, 66 << 7, 128 << 6),
            (7, 50 << 7, 160 << 6),
            (-12, 40 << 7, 180 << 6),
            (15, 118 << 7, 126 << 6),
            (-15, 118 << 7, 126 << 6),
            (0, 120 << 7, 120 << 6),
        ];
        let mut expected = Vec::new();
        for &(val, fs, decay) in params {
            let actual = enc.enc_laplace(val, fs, decay);
            expected.push((actual, fs, decay));
        }
        assert!(!enc.has_error());
        let data = enc.done();

        let mut dec = RangeDecoder::new(&data);
        for (exp, fs, decay) in expected {
            let got = dec.dec_laplace(fs, decay);
            assert_eq!(got, exp, "Laplace mismatch for fs={fs}, decay={decay}");
        }
        assert!(!dec.has_error());
    }
}
