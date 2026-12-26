//! Compact 2-bit multi-query k-mer and discontiguous spaced-seed CSR lookup table
//! with parallel 256-way L2-cache-partitioned radix construction (zero DRAM random write storms)
//! and deterministic ordering across thread counts, shared identically by CPU SIMD and GPU.

use crate::cli::{Task, TemplateType};

/// One indexed query seed entry (`#[repr(C)]` matching C11 & CUDA layout).
/// `q_unit_flag`: bit 31 = `prev_stride_valid` (1 iff `q_pos - scan_stride` was also indexed),
/// bits `0..31` = `q_unit` index in the query batch.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SeedEntry {
    pub q_unit_flag: u32,
    pub q_pos: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct SeedSpec {
    pub key_len: u32,
    pub span: u32,
    pub exact_word_size: u32,
    pub scan_stride: u32,
    pub template_mask: u32,
    pub template_mask2: u32,
}

impl SeedSpec {
    pub fn for_task(
        task: Task,
        word_size: usize,
        template_length: usize,
        template_type: TemplateType,
    ) -> Self {
        if task == Task::DcMegablast {
            let (m_cod, m_opt) = dc_templates(word_size, template_length);
            let (t1, t2) = match template_type {
                TemplateType::Coding => (m_cod, 0),
                TemplateType::Optimal => (m_opt, 0),
                TemplateType::CodingAndOptimal => (m_cod, m_opt),
            };
            return Self {
                key_len: word_size as u32,
                span: template_length as u32,
                exact_word_size: 0,
                scan_stride: 1,
                template_mask: t1,
                template_mask2: t2,
            };
        }

        if word_size <= 12 {
            Self {
                key_len: word_size as u32,
                span: word_size as u32,
                exact_word_size: word_size as u32,
                scan_stride: 1,
                template_mask: 0,
                template_mask2: 0,
            }
        } else {
            // Key length 12 (4^12 = 16.77M buckets, 2 MB bitset).
            // For megablast W=28: W - 12 + 1 = 17 => stride = 16 bases (4 bytes = aligned u32 load).
            let max_step = word_size - 12 + 1;
            let stride = if max_step >= 4 {
                (max_step / 4) * 4
            } else {
                max_step
            };
            Self {
                key_len: 12,
                span: 12,
                exact_word_size: word_size as u32,
                scan_stride: stride as u32,
                template_mask: 0,
                template_mask2: 0,
            }
        }
    }
}

/// Public NCBI discontiguous MegaBLAST templates (weight 11 or 12; length 16, 18, or 21).
fn dc_templates(weight: usize, len: usize) -> (u32, u32) {
    match (weight, len) {
        (11, 16) => (0b1101101011011011, 0b1110010110110111),
        (11, 18) => (0b101101100101101101, 0b111010010100110111),
        (11, 21) => (0b100101100101100101101, 0b111010010100010010111),
        (12, 16) => (0b1110110110110111, 0b1110110110101111),
        (12, 18) => (0b101101101101101101, 0b111010110010110111),
        (12, 21) => (0b100101101101100101101, 0b111010010110010010111),
        _ => (0b101101100101101101, 0b111010010100110111),
    }
}

#[inline]
pub fn extract_masked_key(
    seq: &[u8],
    dust_mask: &[u8],
    pos: usize,
    span: usize,
    mask: u32,
) -> Option<u32> {
    let mut key = 0u32;
    for k in 0..span {
        if ((mask >> (span - 1 - k)) & 1) != 0 {
            let b = seq[pos + k];
            if b >= 4 || dust_mask[pos + k] != 0 {
                return None;
            }
            key = (key << 2) | (b as u32);
        }
    }
    Some(key)
}

pub struct QueryLookupTable {
    pub spec: SeedSpec,
    pub bitset: Vec<u32>,
    pub offsets: Vec<u32>,
    pub entries: Vec<SeedEntry>,
}

pub struct QueryUnitRaw<'a> {
    pub unit_id: u32,
    pub seq: &'a [u8],
    pub dust_mask: &'a [u8],
}

#[derive(Clone, Copy)]
struct KeyEntry {
    key: u32,
    entry: SeedEntry,
}

impl QueryLookupTable {
    /// Build a deterministic CSR lookup table using 256-way L2-cache-resident radix partitioning
    /// parallelized across `num_threads`. Identical output for any thread count!
    pub fn build(
        units: &[QueryUnitRaw<'_>],
        spec: SeedSpec,
        template_mask: u32,
        num_threads: usize,
    ) -> Self {
        let num_buckets = 1usize << (2 * spec.key_len);
        let bitset_words = num_buckets.div_ceil(32);

        // Small tables (<= 65,536 buckets, e.g. blastn-short W=7) fit completely in L1/L2 cache
        if num_buckets <= 65_536 {
            return Self::build_small(units, spec, template_mask, num_buckets, bitset_words);
        }

        // 256-way radix partitioning on the top 8 bits of `key`:
        // For K=12 (16.77M buckets): each partition has 65,536 buckets (256 KB -> fits in L2!).
        // For K=11 (4.19M buckets):  each partition has 16,384 buckets (64 KB -> fits in L2!).
        const N_PARTS: usize = 256;
        let part_shift = (2 * spec.key_len) - 8;
        let part_buckets = num_buckets / N_PARTS;
        let part_mask = (part_buckets - 1) as u32;

        let n_threads = num_threads.clamp(1, 32).min(units.len().max(1));
        let key_len = spec.key_len as usize;
        let span = spec.span as usize;
        let stride = spec.scan_stride as usize;
        let key_mask = (num_buckets - 1) as u32;

        // Stage A: parallel extraction of (key, SeedEntry) into thread-local 256-way partitions
        // preserving exact query-unit ordering across chunks.
        let chunk_sz = units.len().div_ceil(n_threads);
        let total_q_bases: usize = units.iter().map(|u| u.seq.len()).sum();
        let est_per_part = (total_q_bases / (n_threads * N_PARTS)).max(32);
        let mut per_thread_parts: Vec<Vec<Vec<KeyEntry>>> = (0..n_threads)
            .map(|_| (0..N_PARTS).map(|_| Vec::with_capacity(est_per_part)).collect())
            .collect();

        std::thread::scope(|s| {
            for (ti, parts) in per_thread_parts.iter_mut().enumerate() {
                let start = ti * chunk_sz;
                if start >= units.len() {
                    continue;
                }
                let end = (start + chunk_sz).min(units.len());
                let slice = &units[start..end];
                s.spawn(move || {
                    let mut valid_pos: Vec<u8> = Vec::new();
                    for u in slice {
                        let n = u.seq.len();
                        if n < span {
                            continue;
                        }
                        if template_mask == 0 {
                            valid_pos.clear();
                            valid_pos.resize(n, 0);
                            let mut key = 0u32;
                            let mut valid_run = 0usize;
                            for i in 0..n {
                                let b = u.seq[i];
                                if b < 4 && u.dust_mask[i] == 0 {
                                    key = ((key << 2) | (b as u32)) & key_mask;
                                    valid_run += 1;
                                    if valid_run >= key_len {
                                        let q_pos = i + 1 - key_len;
                                        valid_pos[q_pos] = 1;
                                        let prev_ok =
                                            q_pos >= stride && valid_pos[q_pos - stride] != 0;
                                        let flag = if prev_ok { 0x8000_0000u32 } else { 0u32 };
                                        let p = (key >> part_shift) as usize;
                                        parts[p].push(KeyEntry {
                                            key,
                                            entry: SeedEntry {
                                                q_unit_flag: u.unit_id | flag,
                                                q_pos: q_pos as u32,
                                            },
                                        });
                                    }
                                } else {
                                    valid_run = 0;
                                    key = 0;
                                }
                            }
                        } else {
                            let mut prev_ok = false;
                            for pos in 0..=(n - span) {
                                if let Some(key) =
                                    extract_masked_key(u.seq, u.dust_mask, pos, span, template_mask)
                                {
                                    let flag = if prev_ok { 0x8000_0000u32 } else { 0u32 };
                                    let p = (key >> part_shift) as usize;
                                    parts[p].push(KeyEntry {
                                        key,
                                        entry: SeedEntry {
                                            q_unit_flag: u.unit_id | flag,
                                            q_pos: pos as u32,
                                        },
                                    });
                                    prev_ok = true;
                                } else {
                                    prev_ok = false;
                                }
                            }
                        }
                    }
                });
            }
        });

        // Compute exact base entry offset for each of the 256 partitions
        let mut part_base = [0u32; N_PARTS + 1];
        let mut acc = 0u32;
        for p in 0..N_PARTS {
            part_base[p] = acc;
            let mut cnt = 0usize;
            for tp in &per_thread_parts {
                cnt += tp[p].len();
            }
            acc = acc.wrapping_add(cnt as u32);
        }
        part_base[N_PARTS] = acc;
        let total_entries = acc as usize;

        let mut bitset = vec![0u32; bitset_words];
        let mut offsets = vec![0u32; num_buckets + 1];
        let mut entries = vec![SeedEntry::default(); total_entries];
        offsets[num_buckets] = total_entries as u32;

        // Stage B: parallel L2-cache-resident CSR scatter per partition (256 independent slices!)
        let bs_words_per_part = bitset_words / N_PARTS;
        let b_threads = num_threads.clamp(1, 32).min(N_PARTS);
        let parts_per_t = N_PARTS.div_ceil(b_threads);

        let offsets_ptr = offsets.as_mut_ptr() as usize;
        let bitset_ptr = bitset.as_mut_ptr() as usize;
        let entries_ptr = entries.as_mut_ptr() as usize;

        std::thread::scope(|s| {
            let ptp_ref = &per_thread_parts;
            for ti in 0..b_threads {
                let p_start = ti * parts_per_t;
                if p_start >= N_PARTS {
                    continue;
                }
                let p_end = (p_start + parts_per_t).min(N_PARTS);
                s.spawn(move || {
                    let mut local_cnt = vec![0u32; part_buckets];
                    let mut local_cur = vec![0u32; part_buckets];
                    for p in p_start..p_end {
                        let base_entry = part_base[p];
                        let n_part_entries = (part_base[p + 1] - base_entry) as usize;
                        let off_slice = unsafe {
                            std::slice::from_raw_parts_mut(
                                (offsets_ptr as *mut u32).add(p * part_buckets),
                                part_buckets,
                            )
                        };
                        if n_part_entries == 0 {
                            off_slice.fill(base_entry);
                            continue;
                        }
                        local_cnt.fill(0);
                        let bs_slice = unsafe {
                            std::slice::from_raw_parts_mut(
                                (bitset_ptr as *mut u32).add(p * bs_words_per_part),
                                bs_words_per_part,
                            )
                        };
                        for tp in ptp_ref {
                            for ke in &tp[p] {
                                let lk = (ke.key & part_mask) as usize;
                                local_cnt[lk] += 1;
                                bs_slice[lk >> 5] |= 1u32 << (lk & 31);
                            }
                        }
                        let mut cur = base_entry;
                        for lk in 0..part_buckets {
                            off_slice[lk] = cur;
                            local_cur[lk] = cur;
                            cur = cur.wrapping_add(local_cnt[lk]);
                        }
                        let ent_base = entries_ptr as *mut SeedEntry;
                        // Iterate threads in deterministic 0..n_threads order!
                        for tp in ptp_ref {
                            for ke in &tp[p] {
                                let lk = (ke.key & part_mask) as usize;
                                let dst = local_cur[lk] as usize;
                                local_cur[lk] += 1;
                                unsafe {
                                    *ent_base.add(dst) = ke.entry;
                                }
                            }
                        }
                    }
                });
            }
        });

        Self {
            spec,
            bitset,
            offsets,
            entries,
        }
    }

    fn build_small(
        units: &[QueryUnitRaw<'_>],
        spec: SeedSpec,
        template_mask: u32,
        num_buckets: usize,
        bitset_words: usize,
    ) -> Self {
        let mut counts = vec![0u32; num_buckets];
        let mut bitset = vec![0u32; bitset_words];
        let key_len = spec.key_len as usize;
        let span = spec.span as usize;
        let stride = spec.scan_stride as usize;
        let key_mask = (num_buckets - 1) as u32;

        let mut total_entries = 0usize;
        for u in units {
            let n = u.seq.len();
            if n < span {
                continue;
            }
            if template_mask == 0 {
                let mut key = 0u32;
                let mut valid_run = 0usize;
                for i in 0..n {
                    let b = u.seq[i];
                    if b < 4 && u.dust_mask[i] == 0 {
                        key = ((key << 2) | (b as u32)) & key_mask;
                        valid_run += 1;
                        if valid_run >= key_len {
                            counts[key as usize] += 1;
                            bitset[(key as usize) >> 5] |= 1u32 << (key & 31);
                            total_entries += 1;
                        }
                    } else {
                        valid_run = 0;
                        key = 0;
                    }
                }
            } else {
                for pos in 0..=(n - span) {
                    if let Some(key) = extract_masked_key(u.seq, u.dust_mask, pos, span, template_mask) {
                        counts[key as usize] += 1;
                        bitset[(key as usize) >> 5] |= 1u32 << (key & 31);
                        total_entries += 1;
                    }
                }
            }
        }

        let mut offsets = vec![0u32; num_buckets + 1];
        let mut acc = 0u32;
        for b in 0..num_buckets {
            offsets[b] = acc;
            acc = acc.wrapping_add(counts[b]);
        }
        offsets[num_buckets] = acc;

        let mut cursor = offsets[..num_buckets].to_vec();
        let mut entries = vec![SeedEntry::default(); total_entries];
        let mut valid_pos: Vec<u8> = Vec::new();

        for u in units {
            let n = u.seq.len();
            if n < span {
                continue;
            }
            valid_pos.clear();
            valid_pos.resize(n, 0);
            if template_mask == 0 {
                let mut key = 0u32;
                let mut valid_run = 0usize;
                for i in 0..n {
                    let b = u.seq[i];
                    if b < 4 && u.dust_mask[i] == 0 {
                        key = ((key << 2) | (b as u32)) & key_mask;
                        valid_run += 1;
                        if valid_run >= key_len {
                            let q_pos = i + 1 - key_len;
                            valid_pos[q_pos] = 1;
                            let prev_ok = q_pos >= stride && valid_pos[q_pos - stride] != 0;
                            let flag = if prev_ok { 0x8000_0000u32 } else { 0u32 };
                            let idx = cursor[key as usize] as usize;
                            cursor[key as usize] += 1;
                            entries[idx] = SeedEntry {
                                q_unit_flag: u.unit_id | flag,
                                q_pos: q_pos as u32,
                            };
                        }
                    } else {
                        valid_run = 0;
                        key = 0;
                    }
                }
            } else {
                let mut prev_ok = false;
                for pos in 0..=(n - span) {
                    if let Some(key) = extract_masked_key(u.seq, u.dust_mask, pos, span, template_mask) {
                        let flag = if prev_ok { 0x8000_0000u32 } else { 0u32 };
                        let idx = cursor[key as usize] as usize;
                        cursor[key as usize] += 1;
                        entries[idx] = SeedEntry {
                            q_unit_flag: u.unit_id | flag,
                            q_pos: pos as u32,
                        };
                        prev_ok = true;
                    } else {
                        prev_ok = false;
                    }
                }
            }
        }

        Self {
            spec,
            bitset,
            offsets,
            entries,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dc_template_popcounts_match_weights() {
        for &w in &[11usize, 12] {
            for &l in &[16usize, 18, 21] {
                let (c, o) = dc_templates(w, l);
                assert_eq!(c.count_ones() as usize, w, "coding ({w},{l})");
                assert_eq!(o.count_ones() as usize, w, "optimal ({w},{l})");
                assert!(c < (1u32 << l), "coding ({w},{l}) exceeds span");
                assert!(o < (1u32 << l), "optimal ({w},{l}) exceeds span");
            }
        }
    }
}
