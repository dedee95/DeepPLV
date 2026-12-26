//! C `printf` conversions used by the BLAST formatters, reproduced byte for byte (glibc).

/// C `%.{prec}e`: mantissa as Rust prints it, exponent with sign and at least two digits.
pub fn fmt_e(value: f64, prec: usize) -> String {
    let s = format!("{:.*e}", prec, value);
    let (mant, exp) = s.split_once('e').expect("exponent");
    let (sign, digits) = match exp.strip_prefix('-') {
        Some(d) => ('-', d),
        None => ('+', exp),
    };
    if digits.len() < 2 {
        format!("{}e{}0{}", mant, sign, digits)
    } else {
        format!("{}e{}{}", mant, sign, digits)
    }
}

/// C `%{width}.{prec}e`.
pub fn fmt_e_w(value: f64, width: usize, prec: usize) -> String {
    format!("{:>w$}", fmt_e(value, prec), w = width)
}

/// C `%{width}.{prec}f`.
pub fn fmt_f_w(value: f64, width: usize, prec: usize) -> String {
    format!("{:>w$.p$}", value, w = width, p = prec)
}

/// C `%#{width}.{prec}g` (alternate form keeps trailing zeros and the decimal point).
pub fn fmt_g_alt(value: f64, width: usize, prec: usize) -> String {
    let p = prec.max(1);
    let e = fmt_e(value, p - 1);
    let x: i32 = e.split_once('e').unwrap().1.parse().unwrap();
    let s = if x < -4 || x >= p as i32 {
        let (mant, exp) = e.split_once('e').unwrap();
        if mant.contains('.') {
            e.clone()
        } else {
            format!("{}.e{}", mant, exp)
        }
    } else {
        let f = format!("{:.*}", (p as i32 - 1 - x) as usize, value);
        if f.contains('.') {
            f
        } else {
            f + "."
        }
    };
    format!("{:>w$}", s, w = width)
}

/// NStr::Int8ToString with fWithCommas.
pub fn with_commas(v: i64) -> String {
    let digits = v.unsigned_abs().to_string();
    let mut out = String::new();
    if v < 0 {
        out.push('-');
    }
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// Port of CAlignFormatUtil::GetScoreString: (evalue, bit score) strings.
pub fn score_strings(evalue: f64, bit_score: f64) -> (String, String) {
    let e = if evalue < 1.0e-180 {
        "0.0".to_string()
    } else if evalue < 1.0e-99 {
        fmt_e_w(evalue, 2, 0)
    } else if evalue < 0.0009 {
        fmt_e_w(evalue, 3, 0)
    } else if evalue < 0.1 {
        fmt_f_w(evalue, 4, 3)
    } else if evalue < 1.0 {
        fmt_f_w(evalue, 3, 2)
    } else if evalue < 10.0 {
        fmt_f_w(evalue, 2, 1)
    } else {
        fmt_f_w(evalue, 2, 0)
    };
    let b = if bit_score > 99999.0 {
        fmt_e_w(bit_score, 5, 3)
    } else if bit_score > 99.9 {
        format!("{:>3}", bit_score as i64)
    } else {
        fmt_f_w(bit_score, 4, 1)
    };
    (e, b)
}

/// Port of CAlignFormatUtil::GetPercentMatch.
pub fn percent_match(numerator: i32, denominator: i32) -> i32 {
    if numerator == denominator {
        100
    } else {
        ((0.5 + 100.0 * numerator as f64 / denominator as f64) as i32).min(99)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn c_conversions() {
        assert_eq!(fmt_e(1.5e-5, 2), "1.50e-05");
        assert_eq!(fmt_e(2.0e-123, 0), "2e-123");
        assert_eq!(fmt_e(123456.0, 3), "1.235e+05");
        assert_eq!(fmt_g_alt(0.041, 8, 3), "  0.0410");
        assert_eq!(fmt_g_alt(0.267, 8, 3), "   0.267");
        assert_eq!(fmt_g_alt(1.9, 8, 3), "    1.90");
        assert_eq!(fmt_g_alt(42.6028, 8, 3), "    42.6");
        assert_eq!(fmt_g_alt(0.00001234, 8, 3), "1.23e-05");
        assert_eq!(fmt_g_alt(1234.0, 8, 3), "1.23e+03");
        assert_eq!(fmt_g_alt(999.9, 8, 3), "1.00e+03");
        assert_eq!(with_commas(8333826), "8,333,826");
        assert_eq!(with_commas(40), "40");
        assert_eq!(with_commas(100000), "100,000");
        assert_eq!(score_strings(0.0296529, 32.3426), ("0.030".to_string(), "32.3".to_string()));
        assert_eq!(score_strings(2.0e-25, 108.7), ("2e-25".to_string(), "108".to_string()));
        assert_eq!(score_strings(5.0e-200, 1982.2).0, "0.0");
        assert_eq!(score_strings(1.3e-120, 400.0).0, "1e-120");
        assert_eq!(score_strings(15.2, 10.0).0, "15");
        assert_eq!(percent_match(22, 80), 28);
        assert_eq!(percent_match(199, 200), 99);
    }
}
