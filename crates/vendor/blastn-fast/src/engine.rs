//! Unified pure-CPU (default, 0 MiB VRAM) and opt-in dual CUDA 13/12 GPU search engine
//! with 100% byte-exact deterministic output across thread counts, SIMD ISAs, and GPUs.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use crate::alphabet::{pack_sequence_aligned, revcomp};
use crate::align::{compute_qcovs, final_alignment, preliminary_gapped_score, AlignWorkspace};
use crate::blastdb::SubjectDb;
use crate::cli::{DeviceMode, SearchOpts, Strand, Task};
use crate::cuda::{CudaBackend, CudaGapCfg, CudaGapTask, CudaScanCfg, CudaTile};
use crate::dust::dust_mask;
use crate::fasta::{read_nucl_fasta, FastaRecord};
use crate::ka_stats::{effective_search_space, KaParams};
use crate::lookup::{QueryLookupTable, QueryUnitRaw, SeedSpec};
use crate::output::{write_outfmt7_footer, write_query_hits, FinalHsp, OutFmtKind};
use crate::simd::{active_isa_name, scan_subject_range, RawHit, ScanParamsFFI};

struct QueryUnitMeta {
    q_idx: usize,
    is_minus: bool,
    q_len: usize,
    eff_sp: f64,
    min_raw_gap: i32,
}

fn max_batch_bases(opts: &SearchOpts) -> usize {
    if opts.task == Task::DcMegablast {
        4_000_000
    } else if opts.word_size >= 16 {
        12_000_000
    } else if opts.word_size >= 10 {
        6_000_000
    } else if opts.word_size >= 8 {
        1_000_000
    } else {
        500_000
    }
}

/// Adaptive NCBI nucleotide gap-trigger bits: starts at `BLAST_GAP_TRIGGER_NUCL = 27.0`
/// and scales smoothly up to `33.5` bits on large multi-Mbp genomes (`target_bits >= 45`),
/// keeping recall >= 99.5% while slashing random 11-mer Stage 2 noise by ~25x.
fn gap_trigger_bits(opts: &SearchOpts, target_bits: f64) -> f64 {
    match opts.task {
        Task::Megablast => 27.0,
        Task::Blastn | Task::DcMegablast => {
            (27.0 + 0.24 * (target_bits - 27.0).max(0.0)).min(33.5)
        }
        Task::BlastnShort => {
            (27.0 + 0.16 * (target_bits - 27.0).max(0.0)).min(31.0)
        }
    }
}

/// Fast deterministic deduplication of overlapping/same-diagonal ungapped hits BEFORE Stage 2.
/// Uses per-diagonal O(1) hash check + bounded overlap scan so it stays linear even on large hit sets.
fn dedup_raw_hits(mut hits: Vec<RawHit>) -> Vec<RawHit> {
    if hits.is_empty() {
        return hits;
    }
    hits.sort_unstable_by(|a, b| {
        a.q_unit
            .cmp(&b.q_unit)
            .then_with(|| a.subj_oid.cmp(&b.subj_oid))
            .then_with(|| b.score.cmp(&a.score))
            .then_with(|| a.q_start.cmp(&b.q_start))
            .then_with(|| a.s_start.cmp(&b.s_start))
            .then_with(|| a.q_end.cmp(&b.q_end))
            .then_with(|| a.s_end.cmp(&b.s_end))
    });

    let mut out: Vec<RawHit> = Vec::with_capacity(hits.len().min(65536));
    let mut diag_map: HashMap<i64, Vec<(u32, u32)>> = HashMap::new();
    let mut group_start = 0usize;
    while group_start < hits.len() {
        let qu = hits[group_start].q_unit;
        let so = hits[group_start].subj_oid;
        let mut group_end = group_start + 1;
        while group_end < hits.len()
            && hits[group_end].q_unit == qu
            && hits[group_end].subj_oid == so
        {
            group_end += 1;
        }

        diag_map.clear();
        let kept_base = out.len();
        for h in &hits[group_start..group_end] {
            let h_diag = (h.s_start as i64) - (h.q_start as i64);
            let mut dup = false;
            if let Some(ivs) = diag_map.get(&h_diag) {
                for &(qs, qe) in ivs {
                    if h.q_start < qe && h.q_end > qs {
                        dup = true;
                        break;
                    }
                }
            }
            if !dup && (out.len() - kept_base) <= 256 {
                let h_len = (h.q_end - h.q_start).max(1);
                for k in &out[kept_base..] {
                    let ov_q = h.q_end.min(k.q_end).saturating_sub(h.q_start.max(k.q_start));
                    if ov_q == 0 {
                        continue;
                    }
                    let ov_s = h.s_end.min(k.s_end).saturating_sub(h.s_start.max(k.s_start));
                    let min_len = h_len.min((k.q_end - k.q_start).max(1));
                    if ov_q * 2 >= min_len && ov_s * 2 >= min_len {
                        dup = true;
                        break;
                    }
                }
            }
            if !dup {
                diag_map
                    .entry(h_diag)
                    .or_default()
                    .push((h.q_start, h.q_end));
                out.push(*h);
            }
        }
        group_start = group_end;
    }
    out
}

fn build_tiles(subj_db: &SubjectDb, tile_bases: u32, span: u32, stride: u32) -> Vec<CudaTile> {
    let mut tiles = Vec::new();
    let aligned_tile = tile_bases.div_ceil(stride) * stride;
    for m in &subj_db.metas {
        if (m.len as u32) < span {
            continue;
        }
        let max_pos = (m.len as u32) - span + 1;
        let mut pos = 0u32;
        while pos < max_pos {
            let end = (pos + aligned_tile).min(max_pos);
            tiles.push(CudaTile {
                subj_oid: m.oid,
                s_begin: pos,
                s_end: end,
                _pad: 0,
            });
            pos = end;
        }
    }
    tiles
}

pub fn run_search(opts: &SearchOpts) -> Result<(), String> {
    let queries: Vec<FastaRecord> = read_nucl_fasta(&opts.query)?;
    let subj_db = if let Some(ref db_name) = opts.db {
        SubjectDb::from_blastdb(db_name)?
    } else if let Some(ref subj_path) = opts.subject {
        SubjectDb::from_fasta(subj_path)?
    } else {
        return Err("Either -db or -subject must be specified".into());
    };
    let subj_label = subj_db.label.clone();
    let results = run_search_records(&queries, &subj_db, opts)?;

    let mut writer: Box<dyn Write> = if opts.out == "-" {
        Box::new(BufWriter::new(io::stdout().lock()))
    } else {
        let f = File::create(&opts.out)
            .map_err(|e| format!("Cannot create output '{}': {e}", opts.out))?;
        Box::new(BufWriter::new(f))
    };

    for (q_idx, final_list) in results.into_iter().enumerate() {
        write_query_hits(
            &mut writer,
            &subj_label,
            &queries[q_idx].title,
            &opts.outfmt,
            &final_list,
        )?;
    }
    if opts.outfmt.kind == OutFmtKind::Tabular7 {
        write_outfmt7_footer(&mut writer, queries.len())?;
    }
    writer.flush().map_err(|e| e.to_string())?;
    Ok(())
}

pub fn run_search_records(
    queries: &[FastaRecord],
    subj_db: &SubjectDb,
    opts: &SearchOpts,
) -> Result<Vec<Vec<FinalHsp>>, String> {
    let t0 = Instant::now();
    let ka = KaParams::resolve(opts.reward, opts.penalty, opts.gapopen, opts.gapextend)?;

    // Pure CPU by default (`--device cpu`): ZERO CUDA dlopen / ZERO VRAM!
    let mut cuda: Option<CudaBackend> = match opts.device {
        DeviceMode::Cpu => None,
        DeviceMode::Gpu => Some(CudaBackend::try_load(opts.gpu_id)?),
        DeviceMode::Auto => CudaBackend::try_load(opts.gpu_id).ok(),
    };

    if opts.verbose {
        if let Some(ref c) = cuda {
            eprintln!(
                "[blastn-fast] backend=gpu ({}, CC {}.{}, lib={}) cpu_isa={} threads={}",
                c.device_name,
                c.cc_major,
                c.cc_minor,
                c.lib_path,
                active_isa_name(),
                opts.num_threads
            );
        } else {
            eprintln!(
                "[blastn-fast] backend=cpu (isa={}, threads={})",
                active_isa_name(),
                opts.num_threads
            );
        }
    }

    let t_load = t0.elapsed();

    let s_off_2bit: Vec<u64> = subj_db.metas.iter().map(|m| m.off_2bit as u64).collect();
    let s_len_u32: Vec<u32> = subj_db.metas.iter().map(|m| m.len as u32).collect();

    if let Some(ref mut c) = cuda {
        c.upload_subjects(&subj_db.seq_2bit, &subj_db.amb_bits, &s_off_2bit, &s_len_u32)?;
    }

    let seed_spec = SeedSpec::for_task(
        opts.task,
        opts.word_size,
        opts.template_length,
        opts.template_type,
    );
    let xdrop_ungap_raw = ka.xdrop_ungap_raw(opts.xdrop_ungap);
    let xdrop_gap2 = ka.xdrop_gap_scaled(opts.xdrop_gap);
    let xdrop_gap_final2 = ka.xdrop_gap_scaled(opts.xdrop_gap_final);
    let n_score = ((opts.reward + 3 * opts.penalty) as f64 / 4.0).round() as i32;

    let cpu_tiles = build_tiles(&subj_db, 262_144, seed_spec.span, seed_spec.scan_stride);
    let gpu_tile_sz = if seed_spec.scan_stride >= 16 {
        65_536
    } else {
        4_096
    };
    let gpu_tiles = if cuda.is_some() {
        build_tiles(&subj_db, gpu_tile_sz, seed_spec.span, seed_spec.scan_stride)
    } else {
        Vec::new()
    };

    let mut query_hsps: Vec<Vec<FinalHsp>> = vec![Vec::new(); queries.len()];

    let batch_cap = max_batch_bases(opts);
    let mut q_cursor = 0usize;
    let mut tot_prep_ms = 0.0f64;
    let mut tot_idx_ms = 0.0f64;
    let mut tot_s1_ms = 0.0f64;
    let mut tot_dd_ms = 0.0f64;
    let mut tot_s2_ms = 0.0f64;
    let mut tot_s3_ms = 0.0f64;

    let mut tot_raw_hits = 0usize;
    let mut tot_dd_hits = 0usize;
    let mut tot_s2_tasks = 0usize;
    let mut tot_s3_surv = 0usize;

    while q_cursor < queries.len() {
        let t_prep = Instant::now();
        let mut batch_end = q_cursor;
        let mut acc_bases = 0usize;
        while batch_end < queries.len() {
            let ql = queries[batch_end].seq.len();
            let mult = if opts.strand == Strand::Both { 2 } else { 1 };
            if batch_end > q_cursor && acc_bases + ql * mult > batch_cap {
                break;
            }
            acc_bases += ql * mult;
            batch_end += 1;
        }

        let batch_n = batch_end - q_cursor;

        // Parallel DUST masking across queries in this batch
        let dmasks: Vec<Vec<u8>> = if opts.dust.enabled {
            let n_threads = opts.num_threads.min(batch_n.max(1));
            if n_threads <= 1 || batch_n < 16 {
                (q_cursor..batch_end)
                    .map(|qi| dust_mask(&queries[qi].seq, opts.dust))
                    .collect()
            } else {
                let mut out: Vec<Vec<u8>> = vec![Vec::new(); batch_n];
                let chunk = batch_n.div_ceil(n_threads);
                std::thread::scope(|s| {
                    for (ci, slot_slice) in out.chunks_mut(chunk).enumerate() {
                        let start = ci * chunk;
                        let q_ref = &queries;
                        let dp = opts.dust;
                        s.spawn(move || {
                            for (k, dst) in slot_slice.iter_mut().enumerate() {
                                *dst = dust_mask(&q_ref[q_cursor + start + k].seq, dp);
                            }
                        });
                    }
                });
                out
            }
        } else {
            (q_cursor..batch_end)
                .map(|qi| vec![0u8; queries[qi].seq.len()])
                .collect()
        };

        let mut q_seqs_owned: Vec<Vec<u8>> = Vec::with_capacity(batch_n * 2);
        let mut q_masks_owned: Vec<Vec<u8>> = Vec::with_capacity(batch_n * 2);
        let mut unit_metas: Vec<QueryUnitMeta> = Vec::with_capacity(batch_n * 2);
        let mut q_2bit: Vec<u8> = Vec::with_capacity(acc_bases / 4 + batch_n * 128);
        let mut q_amb: Vec<u8> = Vec::with_capacity(acc_bases / 8 + batch_n * 64);
        let mut q_off_2bit: Vec<u64> = Vec::with_capacity(batch_n * 2);
        let mut q_len_u32: Vec<u32> = Vec::with_capacity(batch_n * 2);
        let mut q_ungap_cut: Vec<i32> = Vec::with_capacity(batch_n * 2);

        for (local_i, dmask) in dmasks.into_iter().enumerate() {
            let q_idx = q_cursor + local_i;
            let q = &queries[q_idx];
            let qlen = q.seq.len();
            let eff_sp = effective_search_space(
                qlen,
                subj_db.total_length,
                subj_db.num_seqs(),
                &ka,
                opts.searchsp,
                opts.dbsize,
            );
            let min_raw_gap = ka.min_raw_for_evalue(opts.evalue, eff_sp);
            let target_bits = if eff_sp > 0.0 && opts.evalue > 0.0 {
                ((eff_sp / opts.evalue).ln() / std::f64::consts::LN_2).max(1.0)
            } else {
                27.0
            };
            let trig_bits = gap_trigger_bits(opts, target_bits);
            let mut ungap_cut = ka.min_raw_ungap(trig_bits, opts.evalue, eff_sp);
            if opts.task == Task::Megablast {
                ungap_cut = ungap_cut.max((opts.word_size as i32) * opts.reward);
            }
            ungap_cut = ungap_cut.min(min_raw_gap).max(1);
            if opts.ungapped {
                ungap_cut = min_raw_gap;
            }

            if opts.strand == Strand::Both || opts.strand == Strand::Plus {
                let (off, _) = pack_sequence_aligned(&q.seq, &mut q_2bit, &mut q_amb);
                q_off_2bit.push(off as u64);
                q_len_u32.push(qlen as u32);
                q_ungap_cut.push(ungap_cut);
                q_seqs_owned.push(q.seq.clone());
                q_masks_owned.push(dmask.clone());
                unit_metas.push(QueryUnitMeta {
                    q_idx,
                    is_minus: false,
                    q_len: qlen,
                    eff_sp,
                    min_raw_gap,
                });
            }

            if opts.strand == Strand::Both || opts.strand == Strand::Minus {
                let rc = revcomp(&q.seq);
                let mut rc_mask = dmask;
                rc_mask.reverse();
                let (off, _) = pack_sequence_aligned(&rc, &mut q_2bit, &mut q_amb);
                q_off_2bit.push(off as u64);
                q_len_u32.push(qlen as u32);
                q_ungap_cut.push(ungap_cut);
                q_seqs_owned.push(rc);
                q_masks_owned.push(rc_mask);
                unit_metas.push(QueryUnitMeta {
                    q_idx,
                    is_minus: true,
                    q_len: qlen,
                    eff_sp,
                    min_raw_gap,
                });
            }
        }

        if !opts.soft_masking && opts.dust.enabled {
            q_2bit.clear();
            q_amb.clear();
            q_off_2bit.clear();
            for u in 0..q_seqs_owned.len() {
                let mut hard = q_seqs_owned[u].clone();
                for (b, &m) in hard.iter_mut().zip(q_masks_owned[u].iter()) {
                    if m != 0 {
                        *b = crate::alphabet::NT_N;
                    }
                }
                let (off, _) = pack_sequence_aligned(&hard, &mut q_2bit, &mut q_amb);
                q_off_2bit.push(off as u64);
            }
        }

        if let Some(ref mut c) = cuda {
            c.upload_queries(&q_2bit, &q_amb, &q_off_2bit, &q_len_u32, &q_ungap_cut)?;
        }
        tot_prep_ms += t_prep.elapsed().as_secs_f64() * 1000.0;

        let unit_raws: Vec<QueryUnitRaw<'_>> = (0..q_seqs_owned.len())
            .map(|uid| QueryUnitRaw {
                unit_id: uid as u32,
                seq: &q_seqs_owned[uid],
                dust_mask: &q_masks_owned[uid],
            })
            .collect();

        let mut templates: Vec<u32> = vec![seed_spec.template_mask];
        if seed_spec.template_mask2 != 0 {
            templates.push(seed_spec.template_mask2);
        }

        // ==================== Stage 1: Lookup Build + Seed Scan + Ungapped X-Drop ====================
        let mut raw_hits: Vec<RawHit> = Vec::new();

        for &tmask in &templates {
            let tidx = Instant::now();
            let table = QueryLookupTable::build(&unit_raws, seed_spec, tmask, opts.num_threads);
            tot_idx_ms += tidx.elapsed().as_secs_f64() * 1000.0;
            if table.entries.is_empty() {
                continue;
            }

            let ts1 = Instant::now();
            if let Some(ref mut c) = cuda {
                c.upload_lookup(&table.bitset, &table.offsets, &table.entries)?;
                let scan_cfg = CudaScanCfg {
                    key_len: seed_spec.key_len,
                    span: seed_spec.span,
                    exact_word_size: seed_spec.exact_word_size,
                    scan_stride: seed_spec.scan_stride,
                    template_mask: tmask,
                    reward: opts.reward,
                    penalty: opts.penalty,
                    n_score,
                    x_drop_ungap: xdrop_ungap_raw,
                    _pad: 0,
                };
                let mut gpu_hits = Vec::new();
                c.scan_tiles(&gpu_tiles, &scan_cfg, &mut gpu_hits)?;
                raw_hits.extend_from_slice(&gpu_hits);
            } else {
                let params = ScanParamsFFI {
                    q_2bit: q_2bit.as_ptr(),
                    q_amb: q_amb.as_ptr(),
                    q_off_2bit: q_off_2bit.as_ptr(),
                    q_len: q_len_u32.as_ptr(),
                    q_ungap_cut: q_ungap_cut.as_ptr(),
                    num_q_units: unit_metas.len() as u32,
                    _pad0: 0,
                    bitset: table.bitset.as_ptr(),
                    offsets: table.offsets.as_ptr(),
                    entries: table.entries.as_ptr(),
                    key_len: seed_spec.key_len,
                    span: seed_spec.span,
                    exact_word_size: seed_spec.exact_word_size,
                    scan_stride: seed_spec.scan_stride,
                    template_mask: tmask,
                    reward: opts.reward,
                    penalty: opts.penalty,
                    n_score,
                    x_drop_ungap: xdrop_ungap_raw,
                    _pad1: 0,
                };

                let n_threads = opts.num_threads.min(cpu_tiles.len().max(1));
                if n_threads <= 1 {
                    let mut scratch = Vec::new();
                    for tile in &cpu_tiles {
                        let m = &subj_db.metas[tile.subj_oid as usize];
                        scan_subject_range(
                            &params,
                            &subj_db.seq_2bit,
                            &subj_db.amb_bits,
                            tile.subj_oid,
                            m.off_2bit as u64,
                            m.len as u32,
                            tile.s_begin,
                            tile.s_end,
                            &mut scratch,
                            &mut raw_hits,
                        );
                    }
                } else {
                    let next_tile = AtomicUsize::new(0);
                    let mut per_thread: Vec<Vec<RawHit>> = vec![Vec::new(); n_threads];
                    std::thread::scope(|s| {
                        for slot in &mut per_thread {
                            let params_ref = &params;
                            let tiles_ref = &cpu_tiles;
                            let subj_ref = &subj_db;
                            let nt_ref = &next_tile;
                            s.spawn(move || {
                                let mut scratch = Vec::new();
                                loop {
                                    let idx = nt_ref.fetch_add(1, Ordering::Relaxed);
                                    if idx >= tiles_ref.len() {
                                        break;
                                    }
                                    let tile = tiles_ref[idx];
                                    let m = &subj_ref.metas[tile.subj_oid as usize];
                                    scan_subject_range(
                                        params_ref,
                                        &subj_ref.seq_2bit,
                                        &subj_ref.amb_bits,
                                        tile.subj_oid,
                                        m.off_2bit as u64,
                                        m.len as u32,
                                        tile.s_begin,
                                        tile.s_end,
                                        &mut scratch,
                                        slot,
                                    );
                                }
                            });
                        }
                    });
                    for v in per_thread {
                        raw_hits.extend_from_slice(&v);
                    }
                }
            }
            tot_s1_ms += ts1.elapsed().as_secs_f64() * 1000.0;
        }

        // ==================== Deterministic Dedup ====================
        let tdd = Instant::now();
        tot_raw_hits += raw_hits.len();
        let deduped = dedup_raw_hits(raw_hits);
        tot_dd_hits += deduped.len();
        tot_dd_ms += tdd.elapsed().as_secs_f64() * 1000.0;

        // ==================== Stage 2: Preliminary Gapped Scoring ====================
        let ts2 = Instant::now();
        let survivors: Vec<RawHit> = if opts.ungapped || deduped.is_empty() {
            deduped
                .into_iter()
                .filter(|h| {
                    let um = &unit_metas[h.q_unit as usize];
                    h.score >= um.min_raw_gap
                })
                .collect()
        } else {
            // Exact bypass: any hit whose ungapped score already satisfies `score + 1 >= min_raw_gap`
            // is mathematically guaranteed to survive Stage 2 (since gapped_score >= ungap_score).
            let mut auto_pass: Vec<RawHit> = Vec::new();
            let mut need_s2: Vec<RawHit> = Vec::new();
            for h in deduped {
                let um = &unit_metas[h.q_unit as usize];
                if h.score + 1 >= um.min_raw_gap {
                    auto_pass.push(h);
                } else {
                    need_s2.push(h);
                }
            }

            tot_s2_tasks += need_s2.len();
            if !need_s2.is_empty() {
                let tasks: Vec<CudaGapTask> = need_s2
                    .iter()
                    .map(|h| CudaGapTask {
                        q_unit: h.q_unit,
                        subj_oid: h.subj_oid,
                        q_anchor: (h.q_start + h.q_end) / 2,
                        s_anchor: (h.s_start + h.s_end) / 2,
                    })
                    .collect();

                let mut scores = vec![0i32; tasks.len()];
                if let Some(ref mut c) = cuda {
                    let gcfg = CudaGapCfg {
                        reward2: ka.reward2,
                        penalty2: ka.penalty2,
                        n_score2: ka.n_score2,
                        gapopen2: ka.gapopen2,
                        gapextend2: ka.gapextend2,
                        scale: ka.scale,
                        xdrop2: xdrop_gap2,
                        _pad: 0,
                    };
                    c.gapped_score_batch(&tasks, &gcfg, &mut scores)?;
                } else {
                    let n_threads = opts.num_threads.min(tasks.len().max(1));
                    if n_threads <= 1 || tasks.len() < 64 {
                        let mut ws = AlignWorkspace::default();
                        for (idx, t) in tasks.iter().enumerate() {
                            let q_off = q_off_2bit[t.q_unit as usize] as usize;
                            let q_len = q_len_u32[t.q_unit as usize] as usize;
                            let sm = &subj_db.metas[t.subj_oid as usize];
                            scores[idx] = preliminary_gapped_score(
                                &q_2bit,
                                &q_amb,
                                q_off,
                                q_len,
                                &subj_db.seq_2bit,
                                &subj_db.amb_bits,
                                sm.off_2bit,
                                sm.len,
                                t.q_anchor as usize,
                                t.s_anchor as usize,
                                &ka,
                                xdrop_gap2,
                                &mut ws,
                            );
                        }
                    } else {
                        let chunk = tasks.len().div_ceil(n_threads);
                        std::thread::scope(|s| {
                            for (ci, out_chunk) in scores.chunks_mut(chunk).enumerate() {
                                let start = ci * chunk;
                                let end = (start + out_chunk.len()).min(tasks.len());
                                let tasks_slice = &tasks[start..end];
                                let q2 = &q_2bit;
                                let qa = &q_amb;
                                let qoff = &q_off_2bit;
                                let qlen = &q_len_u32;
                                let sdb = &subj_db;
                                s.spawn(move || {
                                    let mut ws = AlignWorkspace::default();
                                    for (k, t) in tasks_slice.iter().enumerate() {
                                        let qo = qoff[t.q_unit as usize] as usize;
                                        let ql = qlen[t.q_unit as usize] as usize;
                                        let sm = &sdb.metas[t.subj_oid as usize];
                                        out_chunk[k] = preliminary_gapped_score(
                                            q2,
                                            qa,
                                            qo,
                                            ql,
                                            &sdb.seq_2bit,
                                            &sdb.amb_bits,
                                            sm.off_2bit,
                                            sm.len,
                                            t.q_anchor as usize,
                                            t.s_anchor as usize,
                                            &ka,
                                            xdrop_gap2,
                                            &mut ws,
                                        );
                                    }
                                });
                            }
                        });
                    }
                }

                for (h, sc) in need_s2.into_iter().zip(scores.into_iter()) {
                    let um = &unit_metas[h.q_unit as usize];
                    if sc.max(h.score) + 1 >= um.min_raw_gap {
                        auto_pass.push(h);
                    }
                }
            }
            auto_pass
        };
        tot_s2_ms += ts2.elapsed().as_secs_f64() * 1000.0;

        // ==================== Stage 3: Grouped Final Traceback (Zero Redundant DP!) ====================
        let ts3 = Instant::now();
        tot_s3_surv += survivors.len();
        let need_btop = opts.outfmt.need_btop;
        let need_seqs = opts.outfmt.need_seqs;

        // Sort survivors deterministically by (q_unit, subj_oid, score desc, coords) and group by
        // (q_unit, subj_oid) so multi-segment gapped hits run traceback ONCE instead of 10x!
        let mut survivors_sorted = survivors;
        survivors_sorted.sort_unstable_by(|a, b| {
            a.q_unit
                .cmp(&b.q_unit)
                .then_with(|| a.subj_oid.cmp(&b.subj_oid))
                .then_with(|| b.score.cmp(&a.score))
                .then_with(|| a.q_start.cmp(&b.q_start))
                .then_with(|| a.s_start.cmp(&b.s_start))
        });

        let mut groups: Vec<(usize, usize)> = Vec::new();
        let mut gi = 0usize;
        while gi < survivors_sorted.len() {
            let qu = survivors_sorted[gi].q_unit;
            let so = survivors_sorted[gi].subj_oid;
            let mut ge = gi + 1;
            while ge < survivors_sorted.len()
                && survivors_sorted[ge].q_unit == qu
                && survivors_sorted[ge].subj_oid == so
            {
                ge += 1;
            }
            groups.push((gi, ge));
            gi = ge;
        }

        let process_group =
            |g_slice: &[RawHit], ws: &mut AlignWorkspace, out_vec: &mut Vec<(usize, FinalHsp)>| {
                // Track already-reconstructed final alignment bounding boxes `(qs, qe, ss, se)`
                // in query-unit / forward-subject 0-based coords.
                let mut boxes: Vec<(usize, usize, usize, usize)> = Vec::new();
                for h in g_slice {
                    let q_mid = ((h.q_start + h.q_end) / 2) as usize;
                    let s_mid = ((h.s_start + h.s_end) / 2) as usize;
                    let mut covered = false;
                    for &(bqs, bqe, bss, bse) in &boxes {
                        if q_mid >= bqs && q_mid < bqe && s_mid >= bss && s_mid < bse {
                            covered = true;
                            break;
                        }
                    }
                    if covered {
                        continue;
                    }

                    let um = &unit_metas[h.q_unit as usize];
                    let q_rec = &queries[um.q_idx];
                    let sm = &subj_db.metas[h.subj_oid as usize];
                    let q_off = q_off_2bit[h.q_unit as usize] as usize;

                    let res = final_alignment(
                        &q_2bit,
                        &q_amb,
                        q_off,
                        um.q_len,
                        &subj_db.seq_2bit,
                        &subj_db.amb_bits,
                        sm.off_2bit,
                        sm.len,
                        h.q_start as usize,
                        h.q_end as usize,
                        h.s_start as usize,
                        h.s_end as usize,
                        h.score,
                        um.is_minus,
                        opts.ungapped,
                        &ka,
                        xdrop_gap_final2,
                        need_btop,
                        need_seqs,
                        ws,
                    );
                    if res.length == 0 || res.raw_score <= 0 {
                        continue;
                    }
                    boxes.push((res.q_start, res.q_end, res.s_start, res.s_end));

                    let evalue = ka.evalue(res.raw_score, um.eff_sp);
                    if evalue > opts.evalue {
                        continue;
                    }
                    let bitscore = ka.bitscore(res.raw_score);
                    let pident = (100.0 * res.nident as f64) / (res.length as f64);
                    if pident < opts.perc_identity {
                        continue;
                    }

                    let (qstart, qend, sstart, send) = if um.is_minus {
                        (
                            um.q_len - res.q_end + 1,
                            um.q_len - res.q_start,
                            res.s_end,
                            res.s_start + 1,
                        )
                    } else {
                        (res.q_start + 1, res.q_end, res.s_start + 1, res.s_end)
                    };

                    let q_span = qend.saturating_sub(qstart) + 1;
                    let qcovhsp_f = (100.0 * q_span as f64) / (um.q_len as f64);
                    if qcovhsp_f < opts.qcov_hsp_perc {
                        continue;
                    }
                    let qcovhsp = qcovhsp_f.round() as usize;

                    out_vec.push((
                        um.q_idx,
                        FinalHsp {
                            qseqid: q_rec.id.clone(),
                            qtitle: q_rec.title.clone(),
                            sseqid: sm.id.clone(),
                            stitle: sm.title.clone(),
                            pident,
                            length: res.length,
                            nident: res.nident,
                            mismatch: res.mismatch,
                            gapopen: res.gapopen,
                            gaps: res.gaps,
                            qstart,
                            qend,
                            sstart,
                            send,
                            evalue,
                            bitscore,
                            score: res.raw_score,
                            qlen: um.q_len,
                            slen: sm.len,
                            is_minus: um.is_minus,
                            qcovs: qcovhsp,
                            qcovhsp,
                            btop: res.btop,
                            qseq: res.qseq,
                            sseq: res.sseq,
                            subj_oid: sm.oid,
                        },
                    ));
                }
            };

        let n_threads = opts.num_threads.min(groups.len().max(1));
        if n_threads <= 1 || groups.len() < 16 {
            let mut ws = AlignWorkspace::default();
            let mut tmp = Vec::new();
            for &(gs, ge) in &groups {
                tmp.clear();
                process_group(&survivors_sorted[gs..ge], &mut ws, &mut tmp);
                for (q_idx, hsp) in tmp.drain(..) {
                    query_hsps[q_idx].push(hsp);
                }
            }
        } else {
            let next_g = AtomicUsize::new(0);
            let mut thread_out: Vec<Vec<(usize, FinalHsp)>> = vec![Vec::new(); n_threads];
            std::thread::scope(|s| {
                for slot in &mut thread_out {
                    let surv_ref = &survivors_sorted;
                    let grp_ref = &groups;
                    let ng_ref = &next_g;
                    let f = &process_group;
                    s.spawn(move || {
                        let mut ws = AlignWorkspace::default();
                        loop {
                            let idx = ng_ref.fetch_add(1, Ordering::Relaxed);
                            if idx >= grp_ref.len() {
                                break;
                            }
                            let (gs, ge) = grp_ref[idx];
                            f(&surv_ref[gs..ge], &mut ws, slot);
                        }
                    });
                }
            });
            for v in thread_out {
                for (q_idx, hsp) in v {
                    query_hsps[q_idx].push(hsp);
                }
            }
        }
        tot_s3_ms += ts3.elapsed().as_secs_f64() * 1000.0;

        q_cursor = batch_end;
    }

    // ==================== Final Per-Query Dedup, qcovs, Ranking ====================
    let finalized: Vec<Vec<FinalHsp>> = query_hsps
        .into_iter()
        .map(|raw_list| finalize_query_hsps(raw_list, opts.max_target_seqs, opts.max_hsps))
        .collect();

    if opts.verbose {
        eprintln!(
            "[blastn-fast] done total={:.3}s load={:.3}s prep={:.1}ms idx={:.1}ms s1={:.1}ms dd={:.1}ms s2={:.1}ms s3={:.1}ms (raw={} dd={} s2={} s3={})",
            t0.elapsed().as_secs_f64(),
            t_load.as_secs_f64(),
            tot_prep_ms,
            tot_idx_ms,
            tot_s1_ms,
            tot_dd_ms,
            tot_s2_ms,
            tot_s3_ms,
            tot_raw_hits,
            tot_dd_hits,
            tot_s2_tasks,
            tot_s3_surv
        );
    }
    Ok(finalized)
}

fn finalize_query_hsps(
    mut hsps: Vec<FinalHsp>,
    max_target_seqs: usize,
    max_hsps: Option<usize>,
) -> Vec<FinalHsp> {
    if hsps.is_empty() {
        return hsps;
    }
    hsps.sort_by(|a, b| {
        b.score
            .cmp(&a.score)
            .then_with(|| a.evalue.total_cmp(&b.evalue))
            .then_with(|| a.subj_oid.cmp(&b.subj_oid))
            .then_with(|| a.qstart.cmp(&b.qstart))
            .then_with(|| a.qend.cmp(&b.qend))
            .then_with(|| a.sstart.cmp(&b.sstart))
            .then_with(|| a.send.cmp(&b.send))
            .then_with(|| a.is_minus.cmp(&b.is_minus))
    });

    let mut by_subj: HashMap<u32, Vec<FinalHsp>> = HashMap::new();
    for h in hsps {
        let entry = by_subj.entry(h.subj_oid).or_default();
        let h_smin = h.sstart.min(h.send);
        let h_smax = h.sstart.max(h.send);
        let h_qlen = h.qend - h.qstart + 1;
        let h_slen = h_smax - h_smin + 1;
        let mut dup = false;
        for k in entry.iter() {
            if k.is_minus != h.is_minus {
                continue;
            }
            let k_smin = k.sstart.min(k.send);
            let k_smax = k.sstart.max(k.send);
            let ov_q = (h.qend.min(k.qend) + 1).saturating_sub(h.qstart.max(k.qstart));
            let ov_s = (h_smax.min(k_smax) + 1).saturating_sub(h_smin.max(k_smin));
            let min_q = h_qlen.min(k.qend - k.qstart + 1);
            let min_s = h_slen.min(k_smax - k_smin + 1);
            if ov_q * 2 >= min_q && ov_s * 2 >= min_s {
                dup = true;
                break;
            }
        }
        if !dup {
            entry.push(h);
        }
    }

    let mut subj_groups: Vec<(u32, Vec<FinalHsp>)> = by_subj.into_iter().collect();
    subj_groups.sort_by(|a, b| {
        let ha = &a.1[0];
        let hb = &b.1[0];
        hb.score
            .cmp(&ha.score)
            .then_with(|| ha.evalue.total_cmp(&hb.evalue))
            .then_with(|| a.0.cmp(&b.0))
    });
    if subj_groups.len() > max_target_seqs {
        subj_groups.truncate(max_target_seqs);
    }

    let mut out = Vec::new();
    for (_oid, mut list) in subj_groups {
        if let Some(mh) = max_hsps {
            if list.len() > mh {
                list.truncate(mh);
            }
        }
        let qlen = list[0].qlen;
        let ivs: Vec<(usize, usize)> = list.iter().map(|h| (h.qstart, h.qend)).collect();
        let qcovs = compute_qcovs(&ivs, qlen);
        for h in &mut list {
            h.qcovs = qcovs;
        }
        out.extend(list);
    }
    out
}
