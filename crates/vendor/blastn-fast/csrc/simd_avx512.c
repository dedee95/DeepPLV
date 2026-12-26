#include "simd_common.h"
#include <immintrin.h>

static inline __m512i load_256bases_avx512(const uint8_t *buf, uint64_t off_2bit, uint32_t pos) {
    const uint8_t *p = buf + off_2bit + (pos >> 2);
    __m512i v0 = _mm512_loadu_si512((const void *)p);
    uint32_t sh = (pos & 3u) * 2u;
    if (sh == 0) return v0;
    __m512i v1 = _mm512_loadu_si512((const void *)(p + 1));
    __m512i hi = _mm512_and_si512(
        _mm512_slli_epi16(v0, (int)sh),
        _mm512_set1_epi8((char)(uint8_t)(0xFFu << sh)));
    __m512i lo = _mm512_and_si512(
        _mm512_srli_epi16(v1, (int)(8u - sh)),
        _mm512_set1_epi8((char)(uint8_t)(0xFFu >> (8u - sh))));
    return _mm512_or_si512(hi, lo);
}

static inline __m256i load_256amb_avx2(const uint8_t *amb, uint64_t off_amb, uint32_t pos) {
    const uint8_t *p = amb + off_amb + (pos >> 3);
    __m256i v0 = _mm256_loadu_si256((const __m256i *)p);
    uint32_t sh = pos & 7u;
    if (sh == 0) return v0;
    __m256i v1 = _mm256_loadu_si256((const __m256i *)(p + 1));
    __m256i hi = _mm256_and_si256(
        _mm256_slli_epi16(v0, (int)sh),
        _mm256_set1_epi8((char)(uint8_t)(0xFFu << sh)));
    __m256i lo = _mm256_and_si256(
        _mm256_srli_epi16(v1, (int)(8u - sh)),
        _mm256_set1_epi8((char)(uint8_t)(0xFFu >> (8u - sh))));
    return _mm256_or_si256(hi, lo);
}

static inline int32_t ungapped_right_avx512(
    const uint8_t *q2, const uint8_t *qa, uint64_t qoff, uint32_t qp, uint32_t qlen,
    const uint8_t *s2, const uint8_t *sa, uint64_t soff, uint32_t sp, uint32_t slen,
    const UngapLutPair *luts,
    int32_t reward, int32_t penalty, int32_t n_score, int32_t xdrop,
    uint32_t *out_len
) {
    uint64_t qamb_off = qoff >> 1;
    uint64_t samb_off = soff >> 1;
    uint32_t max_len = (qlen - qp < slen - sp) ? (qlen - qp) : (slen - sp);
    int32_t score = 0, best = 0;
    uint32_t best_len = 0, n = 0;

    while (n + 32u <= max_len) {
        uint64_t diff = load_32bases(q2, qoff, qp + n) ^ load_32bases(s2, soff, sp + n);
        uint32_t amb = load_32amb(qa, qamb_off, qp + n) | load_32amb(sa, samb_off, sp + n);
        if (diff == 0 && amb == 0) {
            score += 32 * reward;
            n += 32u;
            if (score > best) { best = score; best_len = n; }
            while (n + 256u <= max_len) {
                __m512i qv = load_256bases_avx512(q2, qoff, qp + n);
                __m512i sv = load_256bases_avx512(s2, soff, sp + n);
                __mmask8 neq = _mm512_cmpneq_epi64_mask(qv, sv);
                __m256i vamb = _mm256_or_si256(
                    load_256amb_avx2(qa, qamb_off, qp + n),
                    load_256amb_avx2(sa, samb_off, sp + n));
                if (neq == 0 && _mm256_testz_si256(vamb, vamb)) {
                    score += 256 * reward;
                    n += 256u;
                    if (score > best) { best = score; best_len = n; }
                    continue;
                }
                break;
            }
            continue;
        }
        if (amb == 0) {
            if (step32_fwd_lut(diff, luts->fwd, reward, penalty, xdrop, &score, &best, &best_len, &n)) {
                *out_len = best_len;
                return best;
            }
        } else {
            uint64_t d = diff;
            uint32_t a = amb;
            for (uint32_t k = 0; k < 32u; k++) {
                score += (a & 0x80000000u) ? n_score : (((d >> 62) == 0) ? reward : penalty);
                d <<= 2; a <<= 1; n++;
                if (score > best) { best = score; best_len = n; }
                else if (best - score > xdrop) { *out_len = best_len; return best; }
            }
        }
    }

    while (n < max_len) {
        uint32_t qi = qp + n, si = sp + n;
        uint32_t a = get_amb_bit(qa, qamb_off, qi) | get_amb_bit(sa, samb_off, si);
        score += a ? n_score
                   : (get_base_2bit(q2, qoff, qi) == get_base_2bit(s2, soff, si) ? reward : penalty);
        n++;
        if (score > best) { best = score; best_len = n; }
        else if (best - score > xdrop) break;
    }
    *out_len = best_len;
    return best;
}

static inline int32_t ungapped_left_avx512(
    const uint8_t *q2, const uint8_t *qa, uint64_t qoff, uint32_t qp,
    const uint8_t *s2, const uint8_t *sa, uint64_t soff, uint32_t sp,
    const UngapLutPair *luts,
    int32_t reward, int32_t penalty, int32_t n_score, int32_t xdrop,
    uint32_t *out_len
) {
    uint64_t qamb_off = qoff >> 1;
    uint64_t samb_off = soff >> 1;
    uint32_t max_len = (qp < sp) ? qp : sp;
    int32_t score = 0, best = 0;
    uint32_t best_len = 0, n = 0;

    while (n + 32u <= max_len) {
        uint32_t qb = qp - n - 32u, sb = sp - n - 32u;
        uint64_t diff = load_32bases(q2, qoff, qb) ^ load_32bases(s2, soff, sb);
        uint32_t amb = load_32amb(qa, qamb_off, qb) | load_32amb(sa, samb_off, sb);
        if (diff == 0 && amb == 0) {
            score += 32 * reward;
            n += 32u;
            if (score > best) { best = score; best_len = n; }
            while (n + 256u <= max_len) {
                uint32_t qb2 = qp - n - 256u, sb2 = sp - n - 256u;
                __m512i qv = load_256bases_avx512(q2, qoff, qb2);
                __m512i sv = load_256bases_avx512(s2, soff, sb2);
                __mmask8 neq = _mm512_cmpneq_epi64_mask(qv, sv);
                __m256i vamb = _mm256_or_si256(
                    load_256amb_avx2(qa, qamb_off, qb2),
                    load_256amb_avx2(sa, samb_off, sb2));
                if (neq == 0 && _mm256_testz_si256(vamb, vamb)) {
                    score += 256 * reward;
                    n += 256u;
                    if (score > best) { best = score; best_len = n; }
                    continue;
                }
                break;
            }
            continue;
        }
        if (amb == 0) {
            if (step32_rev_lut(diff, luts->rev, reward, penalty, xdrop, &score, &best, &best_len, &n)) {
                *out_len = best_len;
                return best;
            }
        } else {
            uint64_t d = diff;
            uint32_t a = amb;
            for (uint32_t k = 0; k < 32u; k++) {
                score += (a & 1u) ? n_score : (((d & 3u) == 0) ? reward : penalty);
                d >>= 2; a >>= 1; n++;
                if (score > best) { best = score; best_len = n; }
                else if (best - score > xdrop) { *out_len = best_len; return best; }
            }
        }
    }

    while (n < max_len) {
        uint32_t qi = qp - 1u - n, si = sp - 1u - n;
        uint32_t a = get_amb_bit(qa, qamb_off, qi) | get_amb_bit(sa, samb_off, si);
        score += a ? n_score
                   : (get_base_2bit(q2, qoff, qi) == get_base_2bit(s2, soff, si) ? reward : penalty);
        n++;
        if (score > best) { best = score; best_len = n; }
        else if (best - score > xdrop) break;
    }
    *out_len = best_len;
    return best;
}

static inline void process_bucket_contiguous_avx512(
    const BlastnScanParams *p,
    const UngapLutPair *luts,
    const uint8_t *s_2bit, const uint8_t *s_amb,
    uint32_t subj_oid, uint64_t s_off_2bit, uint32_t s_len,
    uint32_t s_pos, uint32_t kmer,
    BlastnRawHit *out_hits, uint32_t out_cap, uint32_t *out_count
) {
    uint32_t beg = p->offsets[kmer];
    uint32_t end = p->offsets[kmer + 1u];
    uint32_t key_len = p->key_len;
    uint32_t exact_w = p->exact_word_size;
    uint32_t stride = p->scan_stride;
    int32_t core_score = (int32_t)key_len * p->reward;
    uint64_t s_amb_off = s_off_2bit >> 1;

    const uint8_t *q2 = p->q_2bit;
    const uint8_t *qa = p->q_amb;
    const uint64_t *q_off_arr = p->q_off_2bit;
    const uint32_t *q_len_arr = p->q_len;
    const int32_t *q_cut_arr = p->q_ungap_cut;
    const BlastnSeedEntry *entries = p->entries;
    int32_t reward = p->reward;
    int32_t penalty = p->penalty;
    int32_t n_score = p->n_score;
    int32_t xdrop = p->x_drop_ungap;

    for (uint32_t ei = beg; ei < end; ei++) {
        uint32_t uf = entries[ei].q_unit_flag;
        uint32_t q_unit = uf & 0x7FFFFFFFu;
        uint32_t prev_ok = uf >> 31;
        uint32_t q_pos = entries[ei].q_pos;
        uint64_t q_off = q_off_arr[q_unit];
        uint32_t q_len = q_len_arr[q_unit];

        if (exact_w > key_len) {
            uint32_t need = exact_w - key_len;
            uint32_t max_l = (q_pos < s_pos) ? q_pos : s_pos;
            if (max_l > need) max_l = need;
            uint32_t l_ext = exact_left_common(
                q2, qa, q_off, q_pos,
                s_2bit, s_amb, s_off_2bit, s_pos, max_l);
            if (prev_ok && l_ext >= stride) continue;
            if (l_ext < need) {
                uint32_t qr = q_len - (q_pos + key_len);
                uint32_t sr = s_len - (s_pos + key_len);
                uint32_t max_r = (qr < sr) ? qr : sr;
                uint32_t rem_need = need - l_ext;
                if (max_r < rem_need) continue;
                uint32_t r_ext = exact_right_common(
                    q2, qa, q_off, q_pos + key_len,
                    s_2bit, s_amb, s_off_2bit, s_pos + key_len, rem_need);
                if (r_ext < rem_need) continue;
            }
        } else if (prev_ok && s_pos > 0 && q_pos > 0) {
            if (!(get_amb_bit(s_amb, s_amb_off, s_pos - 1u) |
                  get_amb_bit(qa, q_off >> 1, q_pos - 1u)) &&
                get_base_2bit(s_2bit, s_off_2bit, s_pos - 1u) ==
                    get_base_2bit(q2, q_off, q_pos - 1u)) {
                continue;
            }
        }

        uint32_t r_len = 0, l_len = 0;
        int32_t r_sc = ungapped_right_avx512(
            q2, qa, q_off, q_pos + key_len, q_len,
            s_2bit, s_amb, s_off_2bit, s_pos + key_len, s_len,
            luts, reward, penalty, n_score, xdrop, &r_len);
        int32_t l_sc = ungapped_left_avx512(
            q2, qa, q_off, q_pos,
            s_2bit, s_amb, s_off_2bit, s_pos,
            luts, reward, penalty, n_score, xdrop, &l_len);

        int32_t total = l_sc + core_score + r_sc;
        if (total >= q_cut_arr[q_unit]) {
            uint32_t idx = (*out_count)++;
            if (idx < out_cap) {
                out_hits[idx].q_unit = q_unit;
                out_hits[idx].subj_oid = subj_oid;
                out_hits[idx].q_start = q_pos - l_len;
                out_hits[idx].q_end = q_pos + key_len + r_len;
                out_hits[idx].s_start = s_pos - l_len;
                out_hits[idx].s_end = s_pos + key_len + r_len;
                out_hits[idx].score = total;
                out_hits[idx]._pad = 0;
            }
        }
    }
}

uint32_t blastn_scan_subject_range_avx512(
    const BlastnScanParams *p,
    const uint8_t *s_2bit, const uint8_t *s_amb,
    uint32_t subj_oid, uint64_t s_off_2bit, uint32_t s_len,
    uint32_t s_begin, uint32_t s_end,
    BlastnRawHit *out_hits, uint32_t out_cap
) {
    uint32_t out_count = 0;
    uint32_t span = p->span;
    if (s_len < span || s_begin >= s_end) return 0;
    uint32_t max_pos = s_len - span + 1u;
    if (s_end > max_pos) s_end = max_pos;
    if (s_begin >= s_end) return 0;

    const UngapLutPair *luts = get_ungap_luts(p->reward, p->penalty);

    uint64_t s_amb_off = s_off_2bit >> 1;
    const uint32_t *bitset = p->bitset;

    if (p->template_mask != 0) {
        uint32_t tmask = p->template_mask;
        uint32_t half = span >> 1;
        TemplateRun runs[16];
        uint32_t n_runs = compile_template_runs(tmask, span, runs);
        uint64_t tmask_2bit = 0;
        for (uint32_t k = 0; k < span; k++) {
            if ((tmask >> (span - 1u - k)) & 1u) {
                tmask_2bit |= (3ULL << (62u - 2u * k));
            }
        }
        uint32_t amb_mask_shifted = tmask << (32u - span);
        uint32_t hit_pos[32];
        uint32_t hit_key[32];
        uint32_t s_pos = s_begin;
        const uint8_t *q2 = p->q_2bit;
        const uint8_t *qa = p->q_amb;
        const uint64_t *q_off_arr = p->q_off_2bit;
        const uint32_t *q_len_arr = p->q_len;
        const int32_t *q_cut_arr = p->q_ungap_cut;
        const BlastnSeedEntry *entries = p->entries;

        while (s_pos < s_end) {
            uint32_t chunk_end = (s_pos + 32u <= s_end) ? (s_pos + 32u) : s_end;
            uint32_t nh = 0;
            for (; s_pos < chunk_end; s_pos++) {
                uint32_t amb32 = load_32amb(s_amb, s_amb_off, s_pos);
                if (amb32 & amb_mask_shifted) continue;
                uint64_t w64 = load_32bases(s_2bit, s_off_2bit, s_pos);
                uint32_t key = 0;
                for (uint32_t j = 0; j < n_runs; j++) {
                    key = (key << runs[j].key_shift) | (uint32_t)((w64 >> runs[j].src_shift) & runs[j].mask);
                }
                if (bitset[key >> 5] & (1u << (key & 31u))) {
                    __builtin_prefetch(&p->offsets[key], 0, 1);
                    hit_pos[nh] = s_pos;
                    hit_key[nh] = key;
                    nh++;
                }
            }
            for (uint32_t h = 0; h < nh; h++) {
                uint32_t hp = hit_pos[h];
                uint32_t key = hit_key[h];
                uint32_t beg = p->offsets[key];
                uint32_t end = p->offsets[key + 1u];
                for (uint32_t ei = beg; ei < end; ei++) {
                    uint32_t uf = entries[ei].q_unit_flag;
                    uint32_t q_unit = uf & 0x7FFFFFFFu;
                    uint32_t prev_ok = uf >> 31;
                    uint32_t q_pos = entries[ei].q_pos;
                    uint64_t q_off = q_off_arr[q_unit];
                    uint32_t q_len = q_len_arr[q_unit];
                    if (prev_ok && hp > 0 && q_pos > 0) {
                        uint32_t pamb = (load_32amb(s_amb, s_amb_off, hp - 1u) |
                                         load_32amb(qa, q_off >> 1, q_pos - 1u)) & amb_mask_shifted;
                        if (pamb == 0) {
                            uint64_t pdiff = (load_32bases(s_2bit, s_off_2bit, hp - 1u) ^
                                              load_32bases(q2, q_off, q_pos - 1u)) & tmask_2bit;
                            if (pdiff == 0) continue;
                        }
                    }
                    uint32_t qm = q_pos + half, sm = hp + half;
                    uint32_t r_len = 0, l_len = 0;
                    int32_t r_sc = ungapped_right_avx512(
                        q2, qa, q_off, qm, q_len,
                        s_2bit, s_amb, s_off_2bit, sm, s_len,
                        luts, p->reward, p->penalty, p->n_score, p->x_drop_ungap, &r_len);
                    int32_t l_sc = ungapped_left_avx512(
                        q2, qa, q_off, qm,
                        s_2bit, s_amb, s_off_2bit, sm,
                        luts, p->reward, p->penalty, p->n_score, p->x_drop_ungap, &l_len);
                    int32_t total = l_sc + r_sc;
                    if (total >= q_cut_arr[q_unit]) {
                        uint32_t idx = out_count++;
                        if (idx < out_cap) {
                            out_hits[idx].q_unit = q_unit;
                            out_hits[idx].subj_oid = subj_oid;
                            out_hits[idx].q_start = qm - l_len;
                            out_hits[idx].q_end = qm + r_len;
                            out_hits[idx].s_start = sm - l_len;
                            out_hits[idx].s_end = sm + r_len;
                            out_hits[idx].score = total;
                            out_hits[idx]._pad = 0;
                        }
                    }
                }
            }
        }
        return out_count;
    }

    uint32_t key_len = p->key_len;
    uint32_t stride = p->scan_stride;
    uint32_t amb_top_mask = (key_len == 32u) ? 0xFFFFFFFFu : (~0u << (32u - key_len));
    uint32_t key_shift = 32u - 2u * key_len;

    if (stride >= 4u && (stride & 3u) == 0u) {
        uint32_t rem = s_begin % stride;
        uint32_t s_pos = (rem == 0u) ? s_begin : (s_begin + (stride - rem));
        for (; s_pos < s_end; s_pos += stride) {
            uint32_t amb32 = load_32amb(s_amb, s_amb_off, s_pos);
            if (amb32 & amb_top_mask) continue;
            uint32_t w32 = load_be32(s_2bit + s_off_2bit + (s_pos >> 2));
            uint32_t kmer = w32 >> key_shift;
            if (bitset[kmer >> 5] & (1u << (kmer & 31u))) {
                process_bucket_contiguous_avx512(
                    p, luts, s_2bit, s_amb, subj_oid, s_off_2bit, s_len,
                    s_pos, kmer, out_hits, out_cap, &out_count);
            }
        }
        return out_count;
    }

    if (stride == 1u) {
        uint32_t key_mask = (1u << (2u * key_len)) - 1u;
        uint32_t s_pos = s_begin;
        uint32_t hit_pos[64];
        uint32_t hit_kmer[64];
        while (s_pos + 64u <= s_end) {
            uint32_t nh = 0;
            for (uint32_t blk = 0; blk < 4u; blk++) {
                uint32_t bp = s_pos + blk * 16u;
                uint64_t w64 = load_32bases(s_2bit, s_off_2bit, bp);
                uint32_t amb32 = load_32amb(s_amb, s_amb_off, bp);
                if (amb32 == 0) {
                    for (uint32_t k = 0; k < 16u; k++) {
                        uint32_t kmer = (uint32_t)((w64 >> (64u - 2u * (k + key_len))) & key_mask);
                        if (bitset[kmer >> 5] & (1u << (kmer & 31u))) {
                            __builtin_prefetch(&p->offsets[kmer], 0, 1);
                            hit_pos[nh] = bp + k;
                            hit_kmer[nh] = kmer;
                            nh++;
                        }
                    }
                } else {
                    for (uint32_t k = 0; k < 16u; k++) {
                        if ((amb32 << k) & amb_top_mask) continue;
                        uint32_t kmer = (uint32_t)((w64 >> (64u - 2u * (k + key_len))) & key_mask);
                        if (bitset[kmer >> 5] & (1u << (kmer & 31u))) {
                            __builtin_prefetch(&p->offsets[kmer], 0, 1);
                            hit_pos[nh] = bp + k;
                            hit_kmer[nh] = kmer;
                            nh++;
                        }
                    }
                }
            }
            for (uint32_t h = 0; h < nh; h++) {
                process_bucket_contiguous_avx512(
                    p, luts, s_2bit, s_amb, subj_oid, s_off_2bit, s_len,
                    hit_pos[h], hit_kmer[h], out_hits, out_cap, &out_count);
            }
            s_pos += 64u;
        }
        while (s_pos + 16u <= s_end) {
            uint64_t w64 = load_32bases(s_2bit, s_off_2bit, s_pos);
            uint32_t amb32 = load_32amb(s_amb, s_amb_off, s_pos);
            uint32_t nh = 0;
            if (amb32 == 0) {
                for (uint32_t k = 0; k < 16u; k++) {
                    uint32_t kmer = (uint32_t)((w64 >> (64u - 2u * (k + key_len))) & key_mask);
                    if (bitset[kmer >> 5] & (1u << (kmer & 31u))) {
                        __builtin_prefetch(&p->offsets[kmer], 0, 1);
                        hit_pos[nh] = s_pos + k;
                        hit_kmer[nh] = kmer;
                        nh++;
                    }
                }
            } else {
                for (uint32_t k = 0; k < 16u; k++) {
                    if ((amb32 << k) & amb_top_mask) continue;
                    uint32_t kmer = (uint32_t)((w64 >> (64u - 2u * (k + key_len))) & key_mask);
                    if (bitset[kmer >> 5] & (1u << (kmer & 31u))) {
                        __builtin_prefetch(&p->offsets[kmer], 0, 1);
                        hit_pos[nh] = s_pos + k;
                        hit_kmer[nh] = kmer;
                        nh++;
                    }
                }
            }
            for (uint32_t h = 0; h < nh; h++) {
                process_bucket_contiguous_avx512(
                    p, luts, s_2bit, s_amb, subj_oid, s_off_2bit, s_len,
                    hit_pos[h], hit_kmer[h], out_hits, out_cap, &out_count);
            }
            s_pos += 16u;
        }
        for (; s_pos < s_end; s_pos++) {
            uint32_t amb32 = load_32amb(s_amb, s_amb_off, s_pos);
            if (amb32 & amb_top_mask) continue;
            uint64_t w64 = load_32bases(s_2bit, s_off_2bit, s_pos);
            uint32_t kmer = (uint32_t)(w64 >> (64u - 2u * key_len));
            if (bitset[kmer >> 5] & (1u << (kmer & 31u))) {
                process_bucket_contiguous_avx512(
                    p, luts, s_2bit, s_amb, subj_oid, s_off_2bit, s_len,
                    s_pos, kmer, out_hits, out_cap, &out_count);
            }
        }
        return out_count;
    }

    uint32_t rem = s_begin % stride;
    uint32_t s_pos = (rem == 0u) ? s_begin : (s_begin + (stride - rem));
    for (; s_pos < s_end; s_pos += stride) {
        uint32_t amb32 = load_32amb(s_amb, s_amb_off, s_pos);
        if (amb32 & amb_top_mask) continue;
        uint64_t w64 = load_32bases(s_2bit, s_off_2bit, s_pos);
        uint32_t kmer = (uint32_t)(w64 >> (64u - 2u * key_len));
        if (bitset[kmer >> 5] & (1u << (kmer & 31u))) {
            process_bucket_contiguous_avx512(
                p, luts, s_2bit, s_amb, subj_oid, s_off_2bit, s_len,
                s_pos, kmer, out_hits, out_cap, &out_count);
        }
    }
    return out_count;
}
