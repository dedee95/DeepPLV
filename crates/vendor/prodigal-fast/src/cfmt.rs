//! printf-identical fixed-point formatting via the C library's snprintf, so
//! rounding, signed zeros and nan/inf spellings match upstream byte for byte.

use std::io::Write;

/// Format `x` like printf("%.{prec}f").
#[inline]
pub fn f(prec: i32, x: f64) -> String {
    let mut buf = [0u8; 400];
    let n = fmt_into(&mut buf, prec, x);
    String::from_utf8_lossy(&buf[..n]).into_owned()
}

/// Append printf("%.{prec}f", x) directly into `out` without allocating a String.
#[inline]
pub fn push_into(out: &mut Vec<u8>, prec: i32, x: f64) {
    let mut buf = [0u8; 400];
    let n = fmt_into(&mut buf, prec, x);
    out.extend_from_slice(&buf[..n]);
}

#[inline]
pub fn fmt_into(buf: &mut [u8; 400], prec: i32, x: f64) -> usize {
    // fast path: common small finite values are formatted with an exact
    // integer algorithm that reproduces glibc's round-half-even-on-exact-binary
    // behaviour; anything unusual goes to snprintf.
    if let Some(n) = fast_fixed(buf, prec, x) {
        return n;
    }
    unsafe {
        let n = libc::snprintf(
            buf.as_mut_ptr() as *mut libc::c_char,
            buf.len(),
            b"%.*f\0".as_ptr() as *const libc::c_char,
            prec as libc::c_int,
            x,
        );
        (n.max(0) as usize).min(buf.len() - 1)
    }
}

/// Exact decimal rounding for |x| < 2^52 / 10^prec using 128-bit arithmetic.
/// The double is m * 2^e exactly; scaled value v = |x| * 10^prec is computed as a
/// rational and rounded half-to-even (glibc rounds the exact binary value with
/// the current rounding mode, i.e. ties-to-even).
#[inline]
fn fast_fixed(buf: &mut [u8; 400], prec: i32, x: f64) -> Option<usize> {
    if !(0..=6).contains(&prec) || !x.is_finite() {
        return None;
    }
    let bits = x.to_bits();
    let neg = (bits >> 63) != 0;
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    let (m, e) = if exp == 0 { (frac, -1074) } else { (frac | (1u64 << 52), exp - 1075) };
    let p10: u128 = 10u128.pow(prec as u32);
    // value = m * 2^e ; scaled = m * p10 * 2^e
    let (q, rem_cmp): (u128, std::cmp::Ordering);
    if m == 0 {
        q = 0;
        rem_cmp = std::cmp::Ordering::Less;
    } else if e >= 0 {
        if e > 40 {
            return None;
        }
        q = (m as u128 * p10) << e;
        rem_cmp = std::cmp::Ordering::Less;
    } else {
        let sh = (-e) as u32;
        if sh >= 120 {
            // tiny: rounds to zero (|x|*10^6 < 0.5 certainly)
            q = 0;
            rem_cmp = std::cmp::Ordering::Less;
        } else {
            let num = m as u128 * p10; // < 2^53 * 10^6 < 2^73
            q = num >> sh;
            let r = num - (q << sh);
            let half = 1u128 << (sh - 1);
            rem_cmp = r.cmp(&half);
        }
    }
    let mut qi = q;
    match rem_cmp {
        std::cmp::Ordering::Greater => qi += 1,
        std::cmp::Ordering::Equal => {
            if qi & 1 == 1 {
                qi += 1
            }
        }
        std::cmp::Ordering::Less => {}
    }
    let ip = qi / p10;
    let fp = qi % p10;
    let mut w = std::io::Cursor::new(&mut buf[..]);
    if neg {
        let _ = w.write_all(b"-");
    }
    if prec == 0 {
        let _ = write!(w, "{}", ip);
    } else {
        let _ = write!(w, "{}.{:0width$}", ip, fp, width = prec as usize);
    }
    Some(w.position() as usize)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn c(prec: i32, x: f64) -> String {
        let mut buf = [0u8; 400];
        let n = unsafe {
            libc::snprintf(
                buf.as_mut_ptr() as *mut libc::c_char,
                400,
                b"%.*f\0".as_ptr() as *const libc::c_char,
                prec as libc::c_int,
                x,
            )
        };
        String::from_utf8_lossy(&buf[..n as usize]).into_owned()
    }
    #[test]
    fn matches_snprintf() {
        let mut s: u64 = 0x9e3779b97f4a7c15;
        let specials = [0.0, -0.0, 0.125, 0.375, -0.125, 2.5, 0.005, 1e-300, -1e-300, 12345.675, 99.995, 0.045, 1.0 / 3.0];
        for &x in &specials {
            for p in 0..=6 {
                assert_eq!(f(p, x), c(p, x), "x={x:e} p={p}");
            }
        }
        for _ in 0..200000 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let k = (s % 1_000_000) as f64 / 1000.0 - 500.0;
            let y = f64::from_bits(s >> 2) % 1000.0;
            for &x in &[k, y, k / 7.0, -y] {
                for p in 1..=3 {
                    assert_eq!(f(p, x), c(p, x), "x={x:e} p={p}");
                }
            }
        }
    }
}
