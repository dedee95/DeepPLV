//! Exact Adobe AFM glyph advance widths (in 1/1000 em units) for PDF Standard Type 1
//! Helvetica and Helvetica-Bold in WinAnsiEncoding, plus WinAnsi byte encoder.

/// Standard Helvetica (Regular) advance widths for WinAnsi codes 0..256.
pub fn helvetica_width(code: u8) -> u16 {
    match code {
        0x20 => 278, // space
        0x21 => 278, // !
        0x22 => 355, // "
        0x23 => 556, // #
        0x24 => 556, // $
        0x25 => 889, // %
        0x26 => 667, // &
        0x27 => 191, // '
        0x28 => 333, // (
        0x29 => 333, // )
        0x2A => 389, // *
        0x2B => 584, // +
        0x2C => 278, // ,
        0x2D => 333, // -
        0x2E => 278, // .
        0x2F => 278, // /
        0x30..=0x39 => 556, // 0..9
        0x3A => 278, // :
        0x3B => 278, // ;
        0x3C => 584, // <
        0x3D => 584, // =
        0x3E => 584, // >
        0x3F => 556, // ?
        0x40 => 1015, // @
        0x41 => 667, // A
        0x42 => 667, // B
        0x43 => 722, // C
        0x44 => 722, // D
        0x45 => 667, // E
        0x46 => 611, // F
        0x47 => 778, // G
        0x48 => 722, // H
        0x49 => 278, // I
        0x4A => 500, // J
        0x4B => 667, // K
        0x4C => 556, // L
        0x4D => 833, // M
        0x4E => 722, // N
        0x4F => 778, // O
        0x50 => 667, // P
        0x51 => 778, // Q
        0x52 => 722, // R
        0x53 => 667, // S
        0x54 => 611, // T
        0x55 => 722, // U
        0x56 => 667, // V
        0x57 => 944, // W
        0x58 => 667, // X
        0x59 => 667, // Y
        0x5A => 611, // Z
        0x5B => 278, // [
        0x5C => 278, // \
        0x5D => 278, // ]
        0x5E => 469, // ^
        0x5F => 556, // _
        0x60 => 333, // `
        0x61 => 556, // a
        0x62 => 556, // b
        0x63 => 500, // c
        0x64 => 556, // d
        0x65 => 556, // e
        0x66 => 278, // f
        0x67 => 556, // g
        0x68 => 556, // h
        0x69 => 222, // i
        0x6A => 222, // j
        0x6B => 500, // k
        0x6C => 222, // l
        0x6D => 833, // m
        0x6E => 556, // n
        0x6F => 556, // o
        0x70 => 556, // p
        0x71 => 556, // q
        0x72 => 333, // r
        0x73 => 500, // s
        0x74 => 278, // t
        0x75 => 556, // u
        0x76 => 500, // v
        0x77 => 722, // w
        0x78 => 500, // x
        0x79 => 500, // y
        0x7A => 500, // z
        0x7B => 334, // {
        0x7C => 260, // |
        0x7D => 334, // }
        0x7E => 584, // ~
        0x85 => 1000, // ellipsis …
        0x96 => 556, // en-dash –
        0x97 => 1000, // em-dash —
        _ => 556,
    }
}

/// Standard Helvetica-Bold advance widths for WinAnsi codes 0..256.
pub fn helvetica_bold_width(code: u8) -> u16 {
    match code {
        0x20 => 278,
        0x21 => 333,
        0x22 => 474,
        0x23 => 556,
        0x24 => 556,
        0x25 => 889,
        0x26 => 722,
        0x27 => 238,
        0x28 => 333,
        0x29 => 333,
        0x2A => 389,
        0x2B => 584,
        0x2C => 278,
        0x2D => 333,
        0x2E => 278,
        0x2F => 278,
        0x30..=0x39 => 556,
        0x3A => 333,
        0x3B => 333,
        0x3C => 584,
        0x3D => 584,
        0x3E => 584,
        0x3F => 611,
        0x40 => 975,
        0x41 => 722,
        0x42 => 722,
        0x43 => 722,
        0x44 => 722,
        0x45 => 667,
        0x46 => 611,
        0x47 => 778,
        0x48 => 722,
        0x49 => 278,
        0x4A => 556,
        0x4B => 722,
        0x4C => 611,
        0x4D => 833,
        0x4E => 722,
        0x4F => 778,
        0x50 => 667,
        0x51 => 778,
        0x52 => 722,
        0x53 => 667,
        0x54 => 611,
        0x55 => 722,
        0x56 => 667,
        0x57 => 944,
        0x58 => 667,
        0x59 => 667,
        0x5A => 611,
        0x5B => 333,
        0x5C => 278,
        0x5D => 333,
        0x5E => 584,
        0x5F => 556,
        0x60 => 333,
        0x61 => 556,
        0x62 => 611,
        0x63 => 556,
        0x64 => 611,
        0x65 => 556,
        0x66 => 333,
        0x67 => 611,
        0x68 => 611,
        0x69 => 278,
        0x6A => 278,
        0x6B => 556,
        0x6C => 278,
        0x6D => 889,
        0x6E => 611,
        0x6F => 611,
        0x70 => 611,
        0x71 => 611,
        0x72 => 389,
        0x73 => 556,
        0x74 => 333,
        0x75 => 611,
        0x76 => 556,
        0x77 => 778,
        0x78 => 556,
        0x79 => 556,
        0x7A => 500,
        0x7B => 389,
        0x7C => 280,
        0x7D => 389,
        0x7E => 584,
        0x85 => 1000,
        0x96 => 556,
        0x97 => 1000,
        _ => 556,
    }
}

/// Encode UTF-8 string into WinAnsiEncoding bytes for PDF Type 1 Helvetica.
pub fn to_winansi(text: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(text.len());
    for ch in text.chars() {
        let b = match ch {
            '\u{2026}' => 0x85, // …
            '\u{2013}' => 0x96, // –
            '\u{2014}' => 0x97, // —
            '\u{2018}' => 0x91,
            '\u{2019}' => 0x92,
            '\u{201C}' => 0x93,
            '\u{201D}' => 0x94,
            c if (c as u32) <= 0xFF => c as u8,
            _ => b'?',
        };
        out.push(b);
    }
    out
}

/// Compute exact string width in inches for given font size in points.
pub fn text_width_in(text: &str, size_pt: f64, bold: bool) -> f64 {
    if text.is_empty() {
        return 0.0;
    }
    let total_units: u32 = to_winansi(text)
        .into_iter()
        .map(|b| {
            if bold {
                helvetica_bold_width(b) as u32
            } else {
                helvetica_width(b) as u32
            }
        })
        .sum();
    (total_units as f64 / 1000.0) * size_pt / 72.0
}

/// Approximate cap+descender visual text height in inches (matches Matplotlib Helvetica TextPath extents).
pub fn text_height_in(size_pt: f64) -> f64 {
    0.72 * size_pt / 72.0
}
