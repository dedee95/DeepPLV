//! Minimal ZIP + NumPy `.npy` reader for optional `lineage_reference.npz` OOD reference files.

use flate2::read::DeflateDecoder;
use std::collections::HashMap;
use std::io::Read;
use std::path::Path;

pub enum NpyArray {
    F32 { shape: Vec<usize>, data: Vec<f32> },
    F64 { shape: Vec<usize>, data: Vec<f64> },
    I32 { shape: Vec<usize>, data: Vec<i32> },
    I64 { shape: Vec<usize>, data: Vec<i64> },
    Str { shape: Vec<usize>, data: Vec<String> },
}

fn read_u16_le(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

/// Extract raw entries from a standard ZIP archive (store or deflate compression).
fn read_zip_entries(path: &Path) -> Result<HashMap<String, Vec<u8>>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
    // Locate End of Central Directory record (PK\x05\x06)
    let mut eocd = None;
    let min_pos = bytes.len().saturating_sub(65557);
    for i in (min_pos..=bytes.len().saturating_sub(22)).rev() {
        if &bytes[i..i + 4] == b"PK\x05\x06" {
            eocd = Some(i);
            break;
        }
    }
    let eocd = eocd.ok_or_else(|| "Invalid NPZ archive: missing ZIP EOCD".to_string())?;
    let total_entries = read_u16_le(&bytes, eocd + 10) as usize;
    let cd_offset = read_u32_le(&bytes, eocd + 16) as usize;

    let mut entries = HashMap::new();
    let mut pos = cd_offset;
    for _ in 0..total_entries {
        if pos + 46 > bytes.len() || &bytes[pos..pos + 4] != b"PK\x01\x02" {
            return Err("Invalid ZIP central directory entry".into());
        }
        let method = read_u16_le(&bytes, pos + 10);
        let comp_size = read_u32_le(&bytes, pos + 20) as usize;
        let name_len = read_u16_le(&bytes, pos + 28) as usize;
        let extra_len = read_u16_le(&bytes, pos + 30) as usize;
        let comment_len = read_u16_le(&bytes, pos + 32) as usize;
        let lfh_off = read_u32_le(&bytes, pos + 42) as usize;
        let name = String::from_utf8(bytes[pos + 46..pos + 46 + name_len].to_vec())
            .map_err(|_| "Non-UTF8 ZIP entry name".to_string())?;
        pos += 46 + name_len + extra_len + comment_len;

        if lfh_off + 30 > bytes.len() || &bytes[lfh_off..lfh_off + 4] != b"PK\x03\x04" {
            return Err("Invalid ZIP local file header".into());
        }
        let lf_name_len = read_u16_le(&bytes, lfh_off + 26) as usize;
        let lf_extra_len = read_u16_le(&bytes, lfh_off + 28) as usize;
        let data_start = lfh_off + 30 + lf_name_len + lf_extra_len;
        let data_end = data_start + comp_size;
        if data_end > bytes.len() {
            return Err("Truncated ZIP entry payload".into());
        }
        let payload = &bytes[data_start..data_end];
        let unpacked = match method {
            0 => payload.to_vec(),
            8 => {
                let mut dec = DeflateDecoder::new(payload);
                let mut buf = Vec::new();
                dec.read_to_end(&mut buf)
                    .map_err(|e| format!("Deflate error in NPZ entry {name}: {e}"))?;
                buf
            }
            other => return Err(format!("Unsupported ZIP compression method {other} in NPZ")),
        };
        entries.insert(name, unpacked);
    }
    Ok(entries)
}

fn parse_npy(raw: &[u8]) -> Result<NpyArray, String> {
    if raw.len() < 10 || &raw[0..6] != b"\x93NUMPY" {
        return Err("Invalid NPY magic header".into());
    }
    let major = raw[6];
    let (hdr_len, hdr_start) = if major == 1 {
        (read_u16_le(raw, 8) as usize, 10usize)
    } else if major == 2 || major == 3 {
        (read_u32_le(raw, 8) as usize, 12usize)
    } else {
        return Err(format!("Unsupported NPY format version {major}"));
    };
    let data_start = hdr_start + hdr_len;
    if data_start > raw.len() {
        return Err("Truncated NPY header".into());
    }
    let header = std::str::from_utf8(&raw[hdr_start..data_start])
        .map_err(|_| "Non-UTF8 NPY header".to_string())?;

    let descr = extract_quoted(header, "'descr'")?;
    let fortran = header.contains("'fortran_order': True");
    if fortran {
        return Err("Fortran-order NPY arrays are not supported".into());
    }
    let shape = extract_shape(header)?;
    let n: usize = shape.iter().product();
    let payload = &raw[data_start..];

    match descr.as_str() {
        "<f4" | "=f4" => {
            if payload.len() < n * 4 {
                return Err("Truncated f32 NPY payload".into());
            }
            let data = payload[..n * 4]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            Ok(NpyArray::F32 { shape, data })
        }
        "<f8" | "=f8" => {
            if payload.len() < n * 8 {
                return Err("Truncated f64 NPY payload".into());
            }
            let data = payload[..n * 8]
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                .collect();
            Ok(NpyArray::F64 { shape, data })
        }
        "<i4" | "=i4" => {
            if payload.len() < n * 4 {
                return Err("Truncated i32 NPY payload".into());
            }
            let data = payload[..n * 4]
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            Ok(NpyArray::I32 { shape, data })
        }
        "<i8" | "=i8" => {
            if payload.len() < n * 8 {
                return Err("Truncated i64 NPY payload".into());
            }
            let data = payload[..n * 8]
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                .collect();
            Ok(NpyArray::I64 { shape, data })
        }
        s if s.starts_with("<U") || s.starts_with("=U") => {
            let chars_per: usize = s[2..].parse().map_err(|_| format!("Bad unicode dtype {s}"))?;
            let stride = chars_per * 4;
            if payload.len() < n * stride {
                return Err("Truncated unicode NPY payload".into());
            }
            let mut out = Vec::with_capacity(n);
            for item in payload[..n * stride].chunks_exact(stride) {
                let mut s_val = String::new();
                for ch in item.chunks_exact(4) {
                    let cp = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                    if cp == 0 {
                        break;
                    }
                    if let Some(c) = char::from_u32(cp) {
                        s_val.push(c);
                    }
                }
                out.push(s_val);
            }
            Ok(NpyArray::Str { shape, data: out })
        }
        s if s.starts_with("|S") || s.starts_with("S") => {
            let bytes_per: usize = s
                .trim_start_matches('|')
                .trim_start_matches('S')
                .parse()
                .map_err(|_| format!("Bad byte-string dtype {s}"))?;
            if payload.len() < n * bytes_per {
                return Err("Truncated bytes NPY payload".into());
            }
            let mut out = Vec::with_capacity(n);
            for item in payload[..n * bytes_per].chunks_exact(bytes_per) {
                let end = item.iter().position(|&b| b == 0).unwrap_or(item.len());
                out.push(String::from_utf8_lossy(&item[..end]).into_owned());
            }
            Ok(NpyArray::Str { shape, data: out })
        }
        other => Err(format!("Unsupported NPY dtype '{other}'")),
    }
}

fn extract_quoted(header: &str, key: &str) -> Result<String, String> {
    let idx = header
        .find(key)
        .ok_or_else(|| format!("Missing {key} in NPY header"))?;
    let rest = &header[idx + key.len()..];
    let colon = rest.find(':').ok_or_else(|| "Malformed NPY header".to_string())?;
    let after = rest[colon + 1..].trim_start();
    let quote = after.as_bytes().first().copied().ok_or("Malformed NPY value")?;
    if quote != b'\'' && quote != b'"' {
        return Err("Expected quoted string in NPY header".into());
    }
    let body = &after[1..];
    let end = body
        .find(quote as char)
        .ok_or_else(|| "Unterminated string in NPY header".to_string())?;
    Ok(body[..end].to_string())
}

fn extract_shape(header: &str) -> Result<Vec<usize>, String> {
    let idx = header
        .find("'shape'")
        .ok_or_else(|| "Missing 'shape' in NPY header".to_string())?;
    let rest = &header[idx + 7..];
    let open = rest.find('(').ok_or_else(|| "Malformed NPY shape".to_string())?;
    let close = rest[open + 1..]
        .find(')')
        .ok_or_else(|| "Malformed NPY shape".to_string())?;
    let inside = &rest[open + 1..open + 1 + close];
    let mut dims = Vec::new();
    for part in inside.split(',') {
        let trimmed = part.trim();
        if !trimmed.is_empty() {
            let d: usize = trimmed
                .parse()
                .map_err(|_| format!("Invalid NPY shape dimension '{trimmed}'"))?;
            dims.push(d);
        }
    }
    Ok(dims)
}

pub fn load_npz(path: &Path) -> Result<HashMap<String, NpyArray>, String> {
    let raw_entries = read_zip_entries(path)?;
    let mut out = HashMap::new();
    for (name, bytes) in raw_entries {
        let key = name.strip_suffix(".npy").unwrap_or(&name).to_string();
        out.insert(key, parse_npy(&bytes)?);
    }
    Ok(out)
}
