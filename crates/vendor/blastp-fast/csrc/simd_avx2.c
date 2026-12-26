#include "simd_kernels.h"
#include <immintrin.h>

#define BP_MININT (-1073741824)
#define BP_MIN16 ((int16_t)-28000)
#define BP_RESTRICT_SIZE 10
#define BP_SCRIPT_SUB 3
#define BP_SCRIPT_GAP_IN_A 0
#define BP_SCRIPT_GAP_IN_B 6
#define BP_SCRIPT_EXTEND_GAP_A 0x10
#define BP_SCRIPT_EXTEND_GAP_B 0x40

static inline int32_t score_lookup_avx2(const int8_t* m8, const int32_t* m32, uint8_t q, uint8_t s) {
    if (m8) return (int32_t)m8[((uint32_t)(q & 31) << 5) | (uint32_t)(s & 31)];
    return m32[((uint32_t)(q & 31) << 5) | (uint32_t)(s & 31)];
}

static inline int32_t extend_left_avx2(
    const int8_t* m8, const int32_t* m32,
    const uint8_t* subject, const uint8_t* query,
    int32_t s_off, int32_t q_off, int32_t dropoff, int32_t* out_len) {
    int32_t n = s_off < q_off ? s_off : q_off;
    int32_t maxscore = 0;
    int32_t best_i = n + 1;
    if (n >= 0) {
        const uint8_t* sp = subject + (s_off - n);
        const uint8_t* qp = query + (q_off - n);
        int32_t score = 0;
        if (m8) {
            int32_t i = n;
            for (; i >= 3; i -= 4) {
                int32_t s0 = (int32_t)m8[((uint32_t)(qp[i] & 31) << 5) | (uint32_t)(sp[i] & 31)];
                int32_t s1 = (int32_t)m8[((uint32_t)(qp[i - 1] & 31) << 5) | (uint32_t)(sp[i - 1] & 31)];
                int32_t s2 = (int32_t)m8[((uint32_t)(qp[i - 2] & 31) << 5) | (uint32_t)(sp[i - 2] & 31)];
                int32_t s3 = (int32_t)m8[((uint32_t)(qp[i - 3] & 31) << 5) | (uint32_t)(sp[i - 3] & 31)];
                score += s0;
                if (score > maxscore) { maxscore = score; best_i = i; }
                if (maxscore - score >= dropoff) goto done_l;
                score += s1;
                if (score > maxscore) { maxscore = score; best_i = i - 1; }
                if (maxscore - score >= dropoff) goto done_l;
                score += s2;
                if (score > maxscore) { maxscore = score; best_i = i - 2; }
                if (maxscore - score >= dropoff) goto done_l;
                score += s3;
                if (score > maxscore) { maxscore = score; best_i = i - 3; }
                if (maxscore - score >= dropoff) goto done_l;
            }
            for (; i >= 0; i--) {
                score += (int32_t)m8[((uint32_t)(qp[i] & 31) << 5) | (uint32_t)(sp[i] & 31)];
                if (score > maxscore) { maxscore = score; best_i = i; }
                if (maxscore - score >= dropoff) break;
            }
        } else {
            for (int32_t i = n; i >= 0; i--) {
                score += m32[((uint32_t)(qp[i] & 31) << 5) | (uint32_t)(sp[i] & 31)];
                if (score > maxscore) { maxscore = score; best_i = i; }
                if (maxscore - score >= dropoff) break;
            }
        }
    }
done_l:
    *out_len = n - best_i + 1;
    return maxscore;
}

static inline int32_t extend_right_avx2(
    const int8_t* m8, const int32_t* m32,
    const uint8_t* subject, int32_t slen,
    const uint8_t* query, int32_t qlen,
    int32_t s_off, int32_t q_off, int32_t dropoff, int32_t maxscore,
    int32_t* out_len, int32_t* out_slast) {
    int32_t n1 = slen - s_off;
    int32_t n2 = qlen - q_off;
    int32_t n = n1 < n2 ? n1 : n2;
    int32_t best_i = -1;
    int32_t score = maxscore;
    int32_t i = 0;
    if (n > 0) {
        const uint8_t* sp = subject + s_off;
        const uint8_t* qp = query + q_off;
        if (m8) {
            for (; i + 3 < n; i += 4) {
                int32_t s0 = (int32_t)m8[((uint32_t)(qp[i] & 31) << 5) | (uint32_t)(sp[i] & 31)];
                int32_t s1 = (int32_t)m8[((uint32_t)(qp[i + 1] & 31) << 5) | (uint32_t)(sp[i + 1] & 31)];
                int32_t s2 = (int32_t)m8[((uint32_t)(qp[i + 2] & 31) << 5) | (uint32_t)(sp[i + 2] & 31)];
                int32_t s3 = (int32_t)m8[((uint32_t)(qp[i + 3] & 31) << 5) | (uint32_t)(sp[i + 3] & 31)];
                score += s0;
                if (score > maxscore) { maxscore = score; best_i = i; }
                if (score <= 0 || maxscore - score >= dropoff) goto done_r;
                score += s1;
                if (score > maxscore) { maxscore = score; best_i = i + 1; }
                if (score <= 0 || maxscore - score >= dropoff) { i += 1; goto done_r; }
                score += s2;
                if (score > maxscore) { maxscore = score; best_i = i + 2; }
                if (score <= 0 || maxscore - score >= dropoff) { i += 2; goto done_r; }
                score += s3;
                if (score > maxscore) { maxscore = score; best_i = i + 3; }
                if (score <= 0 || maxscore - score >= dropoff) { i += 3; goto done_r; }
            }
            for (; i < n; i++) {
                score += (int32_t)m8[((uint32_t)(qp[i] & 31) << 5) | (uint32_t)(sp[i] & 31)];
                if (score > maxscore) { maxscore = score; best_i = i; }
                if (score <= 0 || maxscore - score >= dropoff) break;
            }
        } else {
            for (; i < n; i++) {
                score += m32[((uint32_t)(qp[i] & 31) << 5) | (uint32_t)(sp[i] & 31)];
                if (score > maxscore) { maxscore = score; best_i = i; }
                if (score <= 0 || maxscore - score >= dropoff) break;
            }
        }
    }
done_r:
    *out_len = best_i + 1;
    *out_slast = s_off + i;
    return maxscore;
}

static inline int32_t extend_two_hit_avx2(
    const int8_t* m8, const int32_t* m32,
    const uint8_t* subject, int32_t slen,
    const uint8_t* query, int32_t qlen,
    int32_t s_left_off, int32_t s_right_off, int32_t q_right_off,
    int32_t dropoff, int32_t word_size,
    int32_t* hsp_q, int32_t* hsp_s, int32_t* hsp_len,
    int* right_extend, int32_t* s_last_off) {
    int32_t left_score = 0, right_d = 0, score = 0;
    for (int32_t i = 0; i < word_size; i++) {
        score += score_lookup_avx2(m8, m32, query[q_right_off + i], subject[s_right_off + i]);
        if (score > left_score) { left_score = score; right_d = i + 1; }
    }
    q_right_off += right_d;
    s_right_off += right_d;

    int32_t left_d = 0, right_score = 0;
    right_d = 0;
    *right_extend = 0;
    *s_last_off = s_right_off;

    left_score = extend_left_avx2(m8, m32, subject, query, s_right_off - 1, q_right_off - 1, dropoff, &left_d);
    if (left_d >= (s_right_off - s_left_off)) {
        *right_extend = 1;
        right_score = extend_right_avx2(m8, m32, subject, slen, query, qlen, s_right_off, q_right_off,
                                        dropoff, left_score, &right_d, s_last_off);
    }
    *hsp_q = q_right_off - left_d;
    *hsp_s = s_right_off - left_d;
    *hsp_len = left_d + right_d;
    return left_score > right_score ? left_score : right_score;
}

/* -------------------------------------------------------------------------
 * Zero-gather branchless uint16_t diag table two-hit scanner (1 branch/entry).
 * ------------------------------------------------------------------------- */

static inline void process_cell_d16_avx2(
    const BpGroupView* g, const uint8_t* subject, int32_t slen, uint16_t* diag16,
    BpEmitHitFn emit, void* emit_ctx,
    int32_t s_pos, uint32_t a, uint32_t b) {
    const int32_t diag_offset = g->diag_offset;
    const int32_t diag_mask = g->diag_mask;
    const int32_t s_abs = s_pos + diag_offset;
    const uint16_t s_abs16 = (uint16_t)s_abs;
    const uint16_t thresh = (uint16_t)(s_abs - g->window);
    const uint16_t span = (uint16_t)(0x7FFFu - thresh);
    const uint16_t* entries16 = g->entries_u16;
    const uint32_t* entries32 = g->entries_u32;
    const int use16 = g->use_u16;

    if (use16) {
        for (uint32_t k = a; k < b; k++) {
            const int32_t qc = entries16[k];
            const int32_t dc = (qc - s_pos) & diag_mask;
            const uint16_t v = diag16[dc];
            /* Branchless update for both Case 1 (v <= thresh) and Case 2 (v >= 0x8000). */
            diag16[dc] = ((uint16_t)(v & 0x7FFFu) <= s_abs16) ? s_abs16 : v;
            /* Enter slow path ONLY when thresh < v < 0x8000 (~3-5% of entries). */
            if (__builtin_expect((uint16_t)(v - thresh - 1u) < span, 0)) {
                const int32_t last_hit = (int32_t)v - diag_offset;
                const int32_t diff = s_pos - last_hit;
                const int32_t m = (int32_t)g->member_of[qc];
                const int32_t q0 = g->qstart[m];
                if (qc - diff < q0) continue; /* diag16[dc] already set to s_abs16 */
                if (diff < g->word_length) {
                    diag16[dc] = v; /* restore prior hit */
                    continue;
                }
                const int32_t qo = qc - q0;
                int32_t hq, hs, hl, slast;
                int rext;
                const int32_t score = extend_two_hit_avx2(
                    g->matrix8, g->matrix32, subject, slen,
                    g->qseqs[m], g->qlens[m],
                    last_hit + g->word_length, s_pos, qo,
                    g->x_dropoffs[m], g->word_length,
                    &hq, &hs, &hl, &rext, &slast);
                if (score >= g->cutoff_scores[m]) {
                    BpRawHit h = {m, qo, s_pos, hq, hs, hl, score};
                    emit(emit_ctx, h);
                }
                if (rext) {
                    diag16[dc] = (uint16_t)(0x8000u | (uint32_t)(slast - (g->word_length - 1) + diag_offset));
                }
            }
        }
    } else {
        for (uint32_t k = a; k < b; k++) {
            const int32_t qc = (int32_t)entries32[k];
            const int32_t dc = (qc - s_pos) & diag_mask;
            const uint16_t v = diag16[dc];
            diag16[dc] = ((uint16_t)(v & 0x7FFFu) <= s_abs16) ? s_abs16 : v;
            if (__builtin_expect((uint16_t)(v - thresh - 1u) < span, 0)) {
                const int32_t last_hit = (int32_t)v - diag_offset;
                const int32_t diff = s_pos - last_hit;
                const int32_t m = (int32_t)g->member_of[qc];
                const int32_t q0 = g->qstart[m];
                if (qc - diff < q0) continue;
                if (diff < g->word_length) { diag16[dc] = v; continue; }
                const int32_t qo = qc - q0;
                int32_t hq, hs, hl, slast;
                int rext;
                const int32_t score = extend_two_hit_avx2(
                    g->matrix8, g->matrix32, subject, slen,
                    g->qseqs[m], g->qlens[m],
                    last_hit + g->word_length, s_pos, qo,
                    g->x_dropoffs[m], g->word_length,
                    &hq, &hs, &hl, &rext, &slast);
                if (score >= g->cutoff_scores[m]) {
                    BpRawHit h = {m, qo, s_pos, hq, hs, hl, score};
                    emit(emit_ctx, h);
                }
                if (rext) {
                    diag16[dc] = (uint16_t)(0x8000u | (uint32_t)(slast - (g->word_length - 1) + diag_offset));
                }
            }
        }
    }
}

static inline void process_entries_u16_d16_avx2(
    const BpGroupView* g, const uint8_t* subject, int32_t slen, uint16_t* diag16,
    BpEmitHitFn emit, void* emit_ctx,
    int32_t s_pos, const uint16_t* entries16, uint32_t cnt) {
    const int32_t diag_offset = g->diag_offset;
    const int32_t diag_mask = g->diag_mask;
    const int32_t s_abs = s_pos + diag_offset;
    const uint16_t s_abs16 = (uint16_t)s_abs;
    const uint16_t thresh = (uint16_t)(s_abs - g->window);
    const uint16_t span = (uint16_t)(0x7FFFu - thresh);

    for (uint32_t k = 0; k < cnt; k++) {
        const int32_t qc = entries16[k];
        const int32_t dc = (qc - s_pos) & diag_mask;
        const uint16_t v = diag16[dc];
        diag16[dc] = ((uint16_t)(v & 0x7FFFu) <= s_abs16) ? s_abs16 : v;
        if (__builtin_expect((uint16_t)(v - thresh - 1u) < span, 0)) {
            const int32_t last_hit = (int32_t)v - diag_offset;
            const int32_t diff = s_pos - last_hit;
            const int32_t m = (int32_t)g->member_of[qc];
            const int32_t q0 = g->qstart[m];
            if (qc - diff < q0) continue;
            if (diff < g->word_length) {
                diag16[dc] = v;
                continue;
            }
            const int32_t qo = qc - q0;
            int32_t hq, hs, hl, slast;
            int rext;
            const int32_t score = extend_two_hit_avx2(
                g->matrix8, g->matrix32, subject, slen,
                g->qseqs[m], g->qlens[m],
                last_hit + g->word_length, s_pos, qo,
                g->x_dropoffs[m], g->word_length,
                &hq, &hs, &hl, &rext, &slast);
            if (score >= g->cutoff_scores[m]) {
                BpRawHit h = {m, qo, s_pos, hq, hs, hl, score};
                emit(emit_ctx, h);
            }
            if (rext) {
                diag16[dc] = (uint16_t)(0x8000u | (uint32_t)(slast - (g->word_length - 1) + diag_offset));
            }
        }
    }
}

void bp_two_hit_group_d16_avx2(
    const BpGroupView* g,
    const uint8_t* subject,
    int32_t slen,
    uint16_t* diag16,
    BpEmitHitFn emit,
    void* emit_ctx) {
    const int32_t w = g->word_length;
    if (slen < w) return;
    if (w != 3 || g->charsize != 5 || g->mask != 32767u) {
        bp_two_hit_group_d16_scalar(g, subject, slen, diag16, emit, emit_ctx);
        return;
    }
    const uint32_t* pv = g->pv;
    const int32_t last = slen - 3;
    uint32_t index = ((uint32_t)subject[0] << 5) | (uint32_t)subject[1];

    if (g->smallbone) {
        const BpSmallCell* sb = g->smallbone;
        const uint16_t* ovf = g->overflow_u16;
        const int32_t PF_DIST = 6;
        uint32_t pf_idx = (last >= PF_DIST)
            ? (((uint32_t)subject[PF_DIST] << 5) | (uint32_t)subject[PF_DIST + 1])
            : 0u;
        const int32_t pf_limit = last - PF_DIST;
        int32_t s_pos = 0;
        for (; s_pos <= pf_limit; s_pos++) {
            pf_idx = ((pf_idx << 5) | (uint32_t)subject[s_pos + PF_DIST + 2]) & 32767u;
            if (pv[pf_idx >> 5] & (1u << (pf_idx & 31))) {
                _mm_prefetch((const char*)(sb + pf_idx), _MM_HINT_T0);
            }
            index = ((index << 5) | (uint32_t)subject[s_pos + 2]) & 32767u;
            if ((pv[index >> 5] & (1u << (index & 31))) == 0) continue;
            const BpSmallCell cell = sb[index];
            const uint32_t cnt = cell.count;
            if (cnt <= 3u) {
                process_entries_u16_d16_avx2(g, subject, slen, diag16, emit, emit_ctx,
                                             s_pos, cell.inline_qc, cnt);
            } else {
                const uint32_t off = (uint32_t)cell.inline_qc[0] | ((uint32_t)cell.inline_qc[1] << 16);
                process_entries_u16_d16_avx2(g, subject, slen, diag16, emit, emit_ctx,
                                             s_pos, ovf + off, cnt);
            }
        }
        for (; s_pos <= last; s_pos++) {
            index = ((index << 5) | (uint32_t)subject[s_pos + 2]) & 32767u;
            if ((pv[index >> 5] & (1u << (index & 31))) == 0) continue;
            const BpSmallCell cell = sb[index];
            const uint32_t cnt = cell.count;
            if (cnt <= 3u) {
                process_entries_u16_d16_avx2(g, subject, slen, diag16, emit, emit_ctx,
                                             s_pos, cell.inline_qc, cnt);
            } else {
                const uint32_t off = (uint32_t)cell.inline_qc[0] | ((uint32_t)cell.inline_qc[1] << 16);
                process_entries_u16_d16_avx2(g, subject, slen, diag16, emit, emit_ctx,
                                             s_pos, ovf + off, cnt);
            }
        }
        return;
    }

    const uint32_t* start = g->start;
    for (int32_t s_pos = 0; s_pos <= last; s_pos++) {
        index = ((index << 5) | (uint32_t)subject[s_pos + 2]) & 32767u;
        if ((pv[index >> 5] & (1u << (index & 31))) == 0) continue;
        process_cell_d16_avx2(g, subject, slen, diag16, emit, emit_ctx, s_pos, start[index], start[index + 1]);
    }
}

void bp_two_hit_group_avx2(
    const BpGroupView* g,
    const uint8_t* subject,
    int32_t slen,
    int32_t* diag,
    BpEmitHitFn emit,
    void* emit_ctx) {
    bp_two_hit_group_scalar(g, subject, slen, diag, emit, emit_ctx);
}

/* -------------------------------------------------------------------------
 * 16-wide int16_t AVX2 Banded Gapped DP (for int8_t score matrices)
 * ------------------------------------------------------------------------- */

static inline __m256i load_sub16_i16_avx2(
    const uint8_t* b, int32_t n, int32_t b_index, int rev,
    __m128i r8_lo, __m128i r8_hi, __m128i rev16_mask) {
    __m128i b16;
    if (!rev) {
        b16 = _mm_loadu_si128((const __m128i*)(b + b_index));
    } else {
        b16 = _mm_loadu_si128((const __m128i*)(b + (n - b_index - 16)));
        b16 = _mm_shuffle_epi8(b16, rev16_mask);
    }
    __m128i b_lo = _mm_and_si128(b16, _mm_set1_epi8(31));
    __m128i s_lo = _mm_shuffle_epi8(r8_lo, b_lo);
    __m128i s_hi = _mm_shuffle_epi8(r8_hi, _mm_sub_epi8(b_lo, _mm_set1_epi8(16)));
    __m128i sel = _mm_slli_epi16(b_lo, 3);
    __m128i s8 = _mm_blendv_epi8(s_lo, s_hi, sel);
    return _mm256_cvtepi8_epi16(s8);
}

/* Shift 16 i16 lanes up by 1, inserting `carry` at lane 0. */
static inline __m256i shift_up1_i16_avx2(__m256i v, int16_t carry) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i hi_sh = _mm_alignr_epi8(hi, lo, 14);
    __m128i lo_sh = _mm_slli_si128(lo, 2);
    lo_sh = _mm_insert_epi16(lo_sh, (int)carry, 0);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo_sh), hi_sh, 1);
}

/* Horizontal prefix-max across 16 i16 lanes (pure 1-cycle in-lane shifts + 1 lane cross). */
static inline __m256i prefix_max16_i16_avx2(__m256i x) {
    const __m128i neg = _mm_set1_epi16(BP_MIN16);
    __m128i lo = _mm256_castsi256_si128(x);
    __m128i hi = _mm256_extracti128_si256(x, 1);
    /* In-lane prefix max on lo and hi independently (3 steps each) */
    lo = _mm_max_epi16(lo, _mm_alignr_epi8(lo, neg, 14));
    hi = _mm_max_epi16(hi, _mm_alignr_epi8(hi, neg, 14));
    lo = _mm_max_epi16(lo, _mm_alignr_epi8(lo, neg, 12));
    hi = _mm_max_epi16(hi, _mm_alignr_epi8(hi, neg, 12));
    lo = _mm_max_epi16(lo, _mm_alignr_epi8(lo, neg, 8));
    hi = _mm_max_epi16(hi, _mm_alignr_epi8(hi, neg, 8));
    /* Propagate lane 7 of lo across all lanes of hi */
    __m128i lo_last = _mm_set1_epi16((int16_t)_mm_extract_epi16(lo, 7));
    hi = _mm_max_epi16(hi, lo_last);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

static inline int16_t hmax16_i16_avx2(__m256i v) {
    __m128i m = _mm_max_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    m = _mm_max_epi16(m, _mm_srli_si128(m, 8));
    m = _mm_max_epi16(m, _mm_srli_si128(m, 4));
    m = _mm_max_epi16(m, _mm_srli_si128(m, 2));
    return (int16_t)_mm_extract_epi16(m, 0);
}

static inline int16_t hmin16_i16_avx2(__m256i v) {
    __m128i m = _mm_min_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    m = _mm_min_epi16(m, _mm_srli_si128(m, 8));
    m = _mm_min_epi16(m, _mm_srli_si128(m, 4));
    m = _mm_min_epi16(m, _mm_srli_si128(m, 2));
    return (int16_t)_mm_extract_epi16(m, 0);
}

static inline uint8_t b_at_avx2(const uint8_t* b, int32_t n, int32_t idx, int rev) {
    if (idx >= n) return 0;
    return rev ? b[n - 1 - idx] : b[idx];
}

BpGapExt bp_semi_gapped_avx2(
    const uint8_t* a, int32_t m,
    const uint8_t* b, int32_t n,
    int reverse_sequence,
    const int8_t* matrix8,
    const int32_t* matrix32,
    int32_t gap_open, int32_t gap_extend, int32_t x_dropoff,
    int32_t* dp_best, int32_t* dp_gap) {
    const int32_t goe = gap_open + gap_extend;
    if (x_dropoff < goe) x_dropoff = goe;
    if (n <= 0 || m <= 0) { BpGapExt z = {0, 0, 0}; return z; }
    if (!matrix8 || gap_open < 0 || gap_extend < 0 || x_dropoff > 2000 || goe > 1000) {
        return bp_semi_gapped_scalar(a, m, b, n, reverse_sequence, matrix8, matrix32,
                                     gap_open, gap_extend, x_dropoff, dp_best, dp_gap);
    }

    int16_t* b16 = (int16_t*)dp_best;
    int16_t* g16 = (int16_t*)dp_gap;
    BpGapExt ext = {0, 0, 0};

    int32_t score = -goe;
    b16[0] = 0;
    g16[0] = (int16_t)(-goe);
    int32_t i = 1;
    while (i <= n) {
        if (score < -x_dropoff) break;
        b16[i] = (int16_t)score;
        g16[i] = (int16_t)(score - goe);
        score -= gap_extend;
        i++;
    }
    int32_t b_size = i;
    int32_t best_score = 0;
    int32_t first_b_index = 0;

    const __m128i rev16_mask = _mm_setr_epi8(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
    const __m256i v_ge = _mm256_set1_epi16((int16_t)gap_extend);
    const __m256i v_goe = _mm256_set1_epi16((int16_t)goe);
    const __m256i v_min16 = _mm256_set1_epi16(BP_MIN16);
    const __m256i v_k_ge = _mm256_setr_epi16(
        0, (int16_t)gap_extend, (int16_t)(2*gap_extend), (int16_t)(3*gap_extend),
        (int16_t)(4*gap_extend), (int16_t)(5*gap_extend), (int16_t)(6*gap_extend), (int16_t)(7*gap_extend),
        (int16_t)(8*gap_extend), (int16_t)(9*gap_extend), (int16_t)(10*gap_extend), (int16_t)(11*gap_extend),
        (int16_t)(12*gap_extend), (int16_t)(13*gap_extend), (int16_t)(14*gap_extend), (int16_t)(15*gap_extend));
    const __m256i v_km1_ge_m_go = _mm256_setr_epi16(
        0, (int16_t)(-gap_open), (int16_t)(gap_extend-gap_open), (int16_t)(2*gap_extend-gap_open),
        (int16_t)(3*gap_extend-gap_open), (int16_t)(4*gap_extend-gap_open), (int16_t)(5*gap_extend-gap_open), (int16_t)(6*gap_extend-gap_open),
        (int16_t)(7*gap_extend-gap_open), (int16_t)(8*gap_extend-gap_open), (int16_t)(9*gap_extend-gap_open), (int16_t)(10*gap_extend-gap_open),
        (int16_t)(11*gap_extend-gap_open), (int16_t)(12*gap_extend-gap_open), (int16_t)(13*gap_extend-gap_open), (int16_t)(14*gap_extend-gap_open));

    for (int32_t a_index = 1; a_index <= m; a_index++) {
        const uint8_t ac = reverse_sequence ? a[m - a_index] : a[a_index - 1];
        const int8_t* row8 = matrix8 + ((uint32_t)(ac & 31) << 5);
        __m128i r8_lo = _mm_loadu_si128((const __m128i*)row8);
        __m128i r8_hi = _mm_loadu_si128((const __m128i*)(row8 + 16));
        int32_t sc = BP_MIN16;
        int32_t score_gap_row = BP_MIN16;
        int32_t last_b_index = first_b_index;
        int32_t b_index = first_b_index;
        const int32_t vec_end = (b_size < n ? b_size : n);

        while (b_index + 16 <= vec_end) {
            __m256i old_best = _mm256_loadu_si256((const __m256i*)(b16 + b_index));
            __m256i old_gap = _mm256_loadu_si256((const __m256i*)(g16 + b_index));
            __m256i sub = load_sub16_i16_avx2(b, n, b_index, reverse_sequence, r8_lo, r8_hi, rev16_mask);
            __m256i next_sc = _mm256_adds_epi16(old_best, sub);
            __m256i h_diag = shift_up1_i16_avx2(next_sc, (int16_t)sc);
            __m256i h0 = _mm256_max_epi16(h_diag, old_gap);

            const int32_t cutoff = best_score - x_dropoff;
            const int32_t h0_max = (int32_t)hmax16_i16_avx2(h0);
            if (score_gap_row < cutoff && h0_max < cutoff) {
                if (b_index == first_b_index) first_b_index += 16;
                else _mm256_storeu_si256((__m256i*)(b16 + b_index), v_min16);
                sc = (int16_t)_mm256_extract_epi16(next_sc, 15);
                b_index += 16;
                continue;
            }

            __m256i h0_sh = shift_up1_i16_avx2(h0, 0);
            __m256i v_in = _mm256_adds_epi16(h0_sh, v_km1_ge_m_go);
            v_in = _mm256_insert_epi16(v_in, (int16_t)score_gap_row, 0);
            __m256i s_pre = prefix_max16_i16_avx2(v_in);
            __m256i f_in = _mm256_subs_epi16(s_pre, v_k_ge);
            __m256i h = _mm256_max_epi16(h0, f_in);

            const int32_t h_max = (int32_t)hmax16_i16_avx2(h);
            const int32_t h_min = (int32_t)hmin16_i16_avx2(h);
            const int32_t cand_best = h_max > best_score ? h_max : best_score;
            if (cand_best > 24000) {
                return bp_semi_gapped_scalar(a, m, b, n, reverse_sequence, matrix8, matrix32,
                                             gap_open, gap_extend, x_dropoff, dp_best, dp_gap);
            }
            if (cand_best - h_min <= x_dropoff) {
                _mm256_storeu_si256((__m256i*)(b16 + b_index), h);
                __m256i new_gap = _mm256_max_epi16(_mm256_subs_epi16(h, v_goe), _mm256_subs_epi16(old_gap, v_ge));
                _mm256_storeu_si256((__m256i*)(g16 + b_index), new_gap);
                last_b_index = b_index + 15;
                if (h_max > best_score) {
                    uint32_t eq = (uint32_t)_mm256_movemask_epi8(
                        _mm256_cmpeq_epi16(h, _mm256_set1_epi16((int16_t)h_max)));
                    int lane = __builtin_ctz(eq) >> 1;
                    best_score = h_max;
                    ext.a_offset = a_index;
                    ext.b_offset = b_index + lane;
                }
                int32_t h15 = (int16_t)_mm256_extract_epi16(h, 15);
                int32_t f15 = (int16_t)_mm256_extract_epi16(f_in, 15);
                int32_t fo1 = h15 - goe, fo2 = f15 - gap_extend;
                score_gap_row = fo1 > fo2 ? fo1 : fo2;
                sc = (int16_t)_mm256_extract_epi16(next_sc, 15);
                b_index += 16;
                continue;
            }

            int16_t nbuf[16];
            _mm256_storeu_si256((__m256i*)nbuf, next_sc);
            for (int lane = 0; lane < 16; lane++, b_index++) {
                int32_t score_gap_col = (int32_t)g16[b_index];
                if (sc < score_gap_col) sc = score_gap_col;
                if (sc < score_gap_row) sc = score_gap_row;
                if (best_score - sc > x_dropoff) {
                    if (b_index == first_b_index) first_b_index++;
                    else b16[b_index] = BP_MIN16;
                } else {
                    last_b_index = b_index;
                    if (sc > best_score) {
                        best_score = sc;
                        ext.a_offset = a_index;
                        ext.b_offset = b_index;
                        if (best_score > 24000) {
                            return bp_semi_gapped_scalar(a, m, b, n, reverse_sequence, matrix8, matrix32,
                                                         gap_open, gap_extend, x_dropoff, dp_best, dp_gap);
                        }
                    }
                    score_gap_row -= gap_extend;
                    score_gap_col -= gap_extend;
                    int32_t open_sc = sc - goe;
                    g16[b_index] = (int16_t)(open_sc > score_gap_col ? open_sc : score_gap_col);
                    score_gap_row = open_sc > score_gap_row ? open_sc : score_gap_row;
                    b16[b_index] = (int16_t)sc;
                }
                sc = (int32_t)nbuf[lane];
            }
        }

        for (; b_index < b_size; b_index++) {
            const uint8_t bc = b_at_avx2(b, n, b_index, reverse_sequence);
            int32_t score_gap_col = (int32_t)g16[b_index];
            int32_t next_score = (int32_t)b16[b_index] + (int32_t)row8[bc & 31];
            if (next_score < BP_MIN16) next_score = BP_MIN16;
            if (sc < score_gap_col) sc = score_gap_col;
            if (sc < score_gap_row) sc = score_gap_row;
            if (best_score - sc > x_dropoff) {
                if (b_index == first_b_index) first_b_index++;
                else b16[b_index] = BP_MIN16;
            } else {
                last_b_index = b_index;
                if (sc > best_score) {
                    best_score = sc;
                    ext.a_offset = a_index;
                    ext.b_offset = b_index;
                    if (best_score > 24000) {
                        return bp_semi_gapped_scalar(a, m, b, n, reverse_sequence, matrix8, matrix32,
                                                     gap_open, gap_extend, x_dropoff, dp_best, dp_gap);
                    }
                }
                score_gap_row -= gap_extend;
                score_gap_col -= gap_extend;
                int32_t open_sc = sc - goe;
                g16[b_index] = (int16_t)(open_sc > score_gap_col ? open_sc : score_gap_col);
                score_gap_row = open_sc > score_gap_row ? open_sc : score_gap_row;
                b16[b_index] = (int16_t)sc;
            }
            sc = next_score;
        }

        if (first_b_index == b_size) break;
        if (last_b_index < b_size - 1) {
            b_size = last_b_index + 1;
        } else {
            while (score_gap_row >= best_score - x_dropoff && b_size <= n) {
                b16[b_size] = (int16_t)score_gap_row;
                g16[b_size] = (int16_t)(score_gap_row - goe);
                score_gap_row -= gap_extend;
                b_size++;
            }
        }
        if (b_size <= n) {
            b16[b_size] = BP_MIN16;
            g16[b_size] = BP_MIN16;
            b_size++;
        }
    }
    ext.score = best_score;
    return ext;
}

BpGapExt bp_restricted_gapped_avx2(
    const uint8_t* a, int32_t m,
    const uint8_t* b, int32_t n,
    int reverse_sequence,
    const int8_t* matrix8,
    const int32_t* matrix32,
    int32_t gap_open, int32_t gap_extend, int32_t x_dropoff,
    int32_t* dp_best, int32_t* dp_gap) {
    const int32_t goe = gap_open + gap_extend;
    if (x_dropoff < goe) x_dropoff = goe;
    if (n <= 0 || m <= 0) { BpGapExt z = {0, 0, 0}; return z; }
    if (!matrix8 || gap_open < 0 || gap_extend < 0 || x_dropoff > 2000 || goe > 1000) {
        return bp_restricted_gapped_scalar(a, m, b, n, reverse_sequence, matrix8, matrix32,
                                           gap_open, gap_extend, x_dropoff, dp_best, dp_gap);
    }

    int16_t* b16 = (int16_t*)dp_best;
    int16_t* g16 = (int16_t*)dp_gap;
    BpGapExt ext = {0, 0, 0};

    int32_t score = -goe;
    b16[0] = 0;
    g16[0] = (int16_t)(-goe);
    int32_t i = 1;
    while (i <= n) {
        if (score < -x_dropoff) break;
        b16[i] = (int16_t)score;
        g16[i] = (int16_t)(score - goe);
        score -= gap_extend;
        i++;
    }
    int32_t b_size = i, best_score = 0, first_b_index = 0, b_gap = 0;
    const __m128i rev16_mask = _mm_setr_epi8(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
    const __m256i v_min16 = _mm256_set1_epi16(BP_MIN16);

    for (int32_t a_index = 1; a_index <= m; a_index++) {
        const uint8_t ac = reverse_sequence ? a[m - a_index] : a[a_index - 1];
        const int8_t* row8 = matrix8 + ((uint32_t)(ac & 31) << 5);
        __m128i r8_lo = _mm_loadu_si128((const __m128i*)row8);
        __m128i r8_hi = _mm_loadu_si128((const __m128i*)(row8 + 16));
        int32_t sc = BP_MIN16, score_gap_row = BP_MIN16, last_b_index = first_b_index;
        int32_t b_index = first_b_index;

        if (a_index % BP_RESTRICT_SIZE != 0) {
            const int32_t vec_end = (b_size < n ? b_size : n);
            while (b_index + 16 <= vec_end) {
                __m256i old_best = _mm256_loadu_si256((const __m256i*)(b16 + b_index));
                __m256i sub = load_sub16_i16_avx2(b, n, b_index, reverse_sequence, r8_lo, r8_hi, rev16_mask);
                __m256i next_sc = _mm256_adds_epi16(old_best, sub);
                __m256i h = shift_up1_i16_avx2(next_sc, (int16_t)sc);

                int gl[2] = {-1, -1};
                int32_t sgc[2] = {BP_MIN16, BP_MIN16};
                int ng = 0;
                if (b_gap >= b_index && b_gap < b_index + 16) {
                    int16_t hbuf[16];
                    _mm256_storeu_si256((__m256i*)hbuf, h);
                    while (b_gap < b_index + 16) {
                        int lane = b_gap - b_index;
                        gl[ng] = lane;
                        sgc[ng] = (int32_t)g16[b_gap];
                        if ((int32_t)hbuf[lane] < sgc[ng]) hbuf[lane] = (int16_t)sgc[ng];
                        ng++;
                        b_gap += BP_RESTRICT_SIZE;
                    }
                    h = _mm256_loadu_si256((const __m256i*)hbuf);
                }

                const int32_t h_max = (int32_t)hmax16_i16_avx2(h);
                const int32_t cutoff = best_score - x_dropoff;
                if (h_max <= best_score) {
                    /* Branchless exact X-drop for ALL 16 lanes (handles Case A, B, and C at once!). */
                    __m256i dead = _mm256_cmpgt_epi16(_mm256_set1_epi16((int16_t)cutoff), h);
                    __m256i out_b = _mm256_blendv_epi8(h, v_min16, dead);
                    _mm256_storeu_si256((__m256i*)(b16 + b_index), out_b);
                    uint32_t alive_b = ~((uint32_t)_mm256_movemask_epi8(dead));
                    if (alive_b == 0) {
                        if (b_index == first_b_index) first_b_index += 16;
                    } else {
                        if (b_index == first_b_index) {
                            first_b_index += __builtin_ctz(alive_b) >> 1;
                        }
                        last_b_index = b_index + ((31 - __builtin_clz(alive_b)) >> 1);
                        for (int g = 0; g < ng; g++) {
                            if (alive_b & (1u << (gl[g] * 2))) {
                                int32_t hg = (int32_t)b16[b_index + gl[g]];
                                int32_t open_sc = hg - goe, gc = sgc[g] - gap_extend;
                                g16[b_index + gl[g]] = (int16_t)(open_sc > gc ? open_sc : gc);
                            }
                        }
                    }
                    sc = (int16_t)_mm256_extract_epi16(next_sc, 15);
                    b_index += 16;
                    continue;
                }

                if (h_max > 24000) {
                    return bp_restricted_gapped_scalar(a, m, b, n, reverse_sequence, matrix8, matrix32,
                                                       gap_open, gap_extend, x_dropoff, dp_best, dp_gap);
                }
                const int32_t h_min = (int32_t)hmin16_i16_avx2(h);
                if (h_max - h_min <= x_dropoff) {
                    _mm256_storeu_si256((__m256i*)(b16 + b_index), h);
                    for (int g = 0; g < ng; g++) {
                        int32_t hg = (int32_t)b16[b_index + gl[g]];
                        int32_t open_sc = hg - goe, gc = sgc[g] - gap_extend;
                        g16[b_index + gl[g]] = (int16_t)(open_sc > gc ? open_sc : gc);
                    }
                    last_b_index = b_index + 15;
                    uint32_t eq = (uint32_t)_mm256_movemask_epi8(
                        _mm256_cmpeq_epi16(h, _mm256_set1_epi16((int16_t)h_max)));
                    best_score = h_max;
                    ext.a_offset = a_index;
                    ext.b_offset = b_index + (__builtin_ctz(eq) >> 1);
                    sc = (int16_t)_mm256_extract_epi16(next_sc, 15);
                    b_index += 16;
                    continue;
                }

                int16_t hbuf[16];
                _mm256_storeu_si256((__m256i*)hbuf, h);
                int gi = 0;
                for (int lane = 0; lane < 16; lane++, b_index++) {
                    int32_t v = (int32_t)hbuf[lane];
                    if (best_score - v > x_dropoff) {
                        b16[b_index] = BP_MIN16;
                        if (b_index == first_b_index) first_b_index++;
                        if (gi < ng && lane == gl[gi]) gi++;
                    } else {
                        last_b_index = b_index;
                        if (v > best_score) { best_score = v; ext.a_offset = a_index; ext.b_offset = b_index; }
                        if (gi < ng && lane == gl[gi]) {
                            int32_t open_sc = v - goe, gc = sgc[gi] - gap_extend;
                            g16[b_index] = (int16_t)(open_sc > gc ? open_sc : gc);
                            gi++;
                        }
                        b16[b_index] = (int16_t)v;
                    }
                }
                sc = (int16_t)_mm256_extract_epi16(next_sc, 15);
            }
            for (; b_index < b_size; b_index++) {
                const uint8_t bc = b_at_avx2(b, n, b_index, reverse_sequence);
                int32_t next_score = (int32_t)b16[b_index] + (int32_t)row8[bc & 31];
                if (next_score < BP_MIN16) next_score = BP_MIN16;
                if (b_index != b_gap) {
                    if (best_score - sc > x_dropoff) {
                        b16[b_index] = BP_MIN16;
                        if (b_index == first_b_index) first_b_index++;
                    } else {
                        last_b_index = b_index;
                        if (sc > best_score) {
                            best_score = sc; ext.a_offset = a_index; ext.b_offset = b_index;
                            if (best_score > 24000) return bp_restricted_gapped_scalar(a, m, b, n, reverse_sequence, matrix8, matrix32, gap_open, gap_extend, x_dropoff, dp_best, dp_gap);
                        }
                        b16[b_index] = (int16_t)sc;
                    }
                } else {
                    b_gap += BP_RESTRICT_SIZE;
                    int32_t score_gap_col = (int32_t)g16[b_index];
                    if (sc < score_gap_col) sc = score_gap_col;
                    if (best_score - sc > x_dropoff) {
                        b16[b_index] = BP_MIN16;
                        if (b_index == first_b_index) first_b_index++;
                    } else {
                        last_b_index = b_index;
                        if (sc > best_score) {
                            best_score = sc; ext.a_offset = a_index; ext.b_offset = b_index;
                            if (best_score > 24000) return bp_restricted_gapped_scalar(a, m, b, n, reverse_sequence, matrix8, matrix32, gap_open, gap_extend, x_dropoff, dp_best, dp_gap);
                        }
                        score_gap_col -= gap_extend;
                        int32_t open_sc = sc - goe;
                        g16[b_index] = (int16_t)(open_sc > score_gap_col ? open_sc : score_gap_col);
                        b16[b_index] = (int16_t)sc;
                    }
                }
                sc = next_score;
            }
            score_gap_row = sc;
        } else {
            for (; b_index < b_size; b_index++) {
                const uint8_t bc = b_at_avx2(b, n, b_index, reverse_sequence);
                int32_t next_score = (int32_t)b16[b_index] + (int32_t)row8[bc & 31];
                if (next_score < BP_MIN16) next_score = BP_MIN16;
                if (b_index != b_gap) {
                    if (sc < score_gap_row) sc = score_gap_row;
                    if (best_score - sc > x_dropoff) {
                        b16[b_index] = BP_MIN16;
                        if (b_index == first_b_index) first_b_index++;
                    } else {
                        last_b_index = b_index;
                        if (sc > best_score) {
                            best_score = sc; ext.a_offset = a_index; ext.b_offset = b_index;
                            if (best_score > 24000) return bp_restricted_gapped_scalar(a, m, b, n, reverse_sequence, matrix8, matrix32, gap_open, gap_extend, x_dropoff, dp_best, dp_gap);
                        }
                        score_gap_row -= gap_extend;
                        int32_t open_sc = sc - goe;
                        score_gap_row = open_sc > score_gap_row ? open_sc : score_gap_row;
                        b16[b_index] = (int16_t)sc;
                    }
                } else {
                    b_gap += BP_RESTRICT_SIZE;
                    int32_t score_gap_col = (int32_t)g16[b_index];
                    if (sc < score_gap_col) sc = score_gap_col;
                    if (sc < score_gap_row) sc = score_gap_row;
                    if (best_score - sc > x_dropoff) {
                        b16[b_index] = BP_MIN16;
                        if (b_index == first_b_index) first_b_index++;
                    } else {
                        last_b_index = b_index;
                        if (sc > best_score) {
                            best_score = sc; ext.a_offset = a_index; ext.b_offset = b_index;
                            if (best_score > 24000) return bp_restricted_gapped_scalar(a, m, b, n, reverse_sequence, matrix8, matrix32, gap_open, gap_extend, x_dropoff, dp_best, dp_gap);
                        }
                        score_gap_row -= gap_extend;
                        score_gap_col -= gap_extend;
                        int32_t open_sc = sc - goe;
                        g16[b_index] = (int16_t)(open_sc > score_gap_col ? open_sc : score_gap_col);
                        score_gap_row = open_sc > score_gap_row ? open_sc : score_gap_row;
                        b16[b_index] = (int16_t)sc;
                    }
                }
                sc = next_score;
            }
        }

        if (first_b_index == b_size) break;
        {
            int32_t r = first_b_index % BP_RESTRICT_SIZE;
            b_gap = first_b_index;
            if (r > 0) b_gap += BP_RESTRICT_SIZE - r;
        }
        if (last_b_index < b_size - 1) {
            b_size = last_b_index + 1;
        } else {
            while (score_gap_row >= best_score - x_dropoff && b_size <= n) {
                b16[b_size] = (int16_t)score_gap_row;
                g16[b_size] = (int16_t)(score_gap_row - goe);
                score_gap_row -= gap_extend;
                b_size++;
            }
        }
        if (b_size <= n) {
            b16[b_size] = BP_MIN16;
            g16[b_size] = BP_MIN16;
            b_size++;
        }
    }
    ext.score = best_score;
    return ext;
}

/* -------------------------------------------------------------------------
 * 8-wide int32_t AVX2 ALIGN_EX (handles 32x-scaled kappa matrices too!)
 * ------------------------------------------------------------------------- */

static inline __m256i load_sub8_i32_avx2(
    const uint8_t* b, int32_t n, int32_t b_index, int rev,
    const int8_t* row8, const int32_t* row32,
    __m128i r8_lo, __m128i r8_hi, __m128i rev8_mask) {
    __m128i b8;
    if (!rev) {
        b8 = _mm_loadl_epi64((const __m128i*)(b + b_index));
    } else {
        b8 = _mm_loadl_epi64((const __m128i*)(b + (n - b_index - 8)));
        b8 = _mm_shuffle_epi8(b8, rev8_mask);
    }
    if (row8) {
        __m128i b_lo = _mm_and_si128(b8, _mm_set1_epi8(31));
        __m128i s_lo = _mm_shuffle_epi8(r8_lo, b_lo);
        __m128i s_hi = _mm_shuffle_epi8(r8_hi, _mm_sub_epi8(b_lo, _mm_set1_epi8(16)));
        __m128i sel = _mm_slli_epi16(b_lo, 3);
        __m128i s8 = _mm_blendv_epi8(s_lo, s_hi, sel);
        return _mm256_cvtepi8_epi32(s8);
    } else {
        uint8_t bb[8];
        _mm_storel_epi64((__m128i*)bb, b8);
        return _mm256_setr_epi32(
            row32[bb[0] & 31], row32[bb[1] & 31], row32[bb[2] & 31], row32[bb[3] & 31],
            row32[bb[4] & 31], row32[bb[5] & 31], row32[bb[6] & 31], row32[bb[7] & 31]);
    }
}

static inline __m256i shift_up1_i32_avx2(__m256i v, int32_t carry) {
    __m256i perm = _mm256_permutevar8x32_epi32(v, _mm256_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6));
    return _mm256_blend_epi32(perm, _mm256_set1_epi32(carry), 1);
}

static inline __m256i prefix_max8_i32_avx2(__m256i x) {
    const __m128i neg = _mm_set1_epi32(BP_MININT);
    __m128i lo = _mm256_castsi256_si128(x);
    __m128i hi = _mm256_extracti128_si256(x, 1);
    lo = _mm_max_epi32(lo, _mm_alignr_epi8(lo, neg, 12));
    hi = _mm_max_epi32(hi, _mm_alignr_epi8(hi, neg, 12));
    lo = _mm_max_epi32(lo, _mm_alignr_epi8(lo, neg, 8));
    hi = _mm_max_epi32(hi, _mm_alignr_epi8(hi, neg, 8));
    __m128i lo_last = _mm_shuffle_epi32(lo, _MM_SHUFFLE(3, 3, 3, 3));
    hi = _mm_max_epi32(hi, lo_last);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

static inline int32_t hmax8_i32_avx2(__m256i v) {
    __m128i m = _mm_max_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    m = _mm_max_epi32(m, _mm_shuffle_epi32(m, _MM_SHUFFLE(2, 3, 0, 1)));
    m = _mm_max_epi32(m, _mm_shuffle_epi32(m, _MM_SHUFFLE(1, 0, 3, 2)));
    return _mm_cvtsi128_si32(m);
}

static inline int32_t hmin8_i32_avx2(__m256i v) {
    __m128i m = _mm_min_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    m = _mm_min_epi32(m, _mm_shuffle_epi32(m, _MM_SHUFFLE(2, 3, 0, 1)));
    m = _mm_min_epi32(m, _mm_shuffle_epi32(m, _MM_SHUFFLE(1, 0, 3, 2)));
    return _mm_cvtsi128_si32(m);
}

static inline void pack8_u8_avx2(__m256i v, uint8_t* dst) {
    __m128i p16 = _mm_packus_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    __m128i p8 = _mm_packus_epi16(p16, p16);
    _mm_storel_epi64((__m128i*)dst, p8);
}

static inline __m256i load_sub16_split16_avx2(
    const uint8_t* b, int32_t n, int32_t b_index, int rev,
    __m128i lo0, __m128i lo1, __m128i hi0, __m128i hi1, __m128i rev16_mask) {
    __m128i b16;
    if (!rev) {
        b16 = _mm_loadu_si128((const __m128i*)(b + b_index));
    } else {
        b16 = _mm_loadu_si128((const __m128i*)(b + (n - b_index - 16)));
        b16 = _mm_shuffle_epi8(b16, rev16_mask);
    }
    __m128i b_lo = _mm_and_si128(b16, _mm_set1_epi8(31));
    __m128i b_hi = _mm_sub_epi8(b_lo, _mm_set1_epi8(16));
    __m128i sel = _mm_slli_epi16(b_lo, 3);
    __m128i sl = _mm_blendv_epi8(_mm_shuffle_epi8(lo0, b_lo), _mm_shuffle_epi8(lo1, b_hi), sel);
    __m128i sh = _mm_blendv_epi8(_mm_shuffle_epi8(hi0, b_lo), _mm_shuffle_epi8(hi1, b_hi), sel);
    __m128i r_lo = _mm_unpacklo_epi8(sl, sh);
    __m128i r_hi = _mm_unpackhi_epi8(sl, sh);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(r_lo), r_hi, 1);
}

static inline void pack16_u8_from_i16_avx2(__m256i v, uint8_t* dst) {
    __m128i p8 = _mm_packus_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    _mm_storeu_si128((__m128i*)dst, p8);
}

/* 16-wide int16_t AVX2 ALIGN_EX fast path (handles BOTH int8_t matrices AND 32x-scaled kappa
 * matrices up to score 22,000 -> ~2x faster kappa traceback!). Returns 1 on success, 0 if
 * score overflowed 22,000 (caller retries with exact int32_t path). */
static int bp_align_ex_i16_avx2(
    const uint8_t* a, int32_t m,
    const uint8_t* b, int32_t n,
    int reverse_sequence,
    const int8_t* matrix8,
    const int32_t* matrix32,
    int32_t gap_open, int32_t gap_extend, int32_t x_dropoff,
    int32_t* dp_best, int32_t* dp_gap,
    uint8_t** tb_cells_ptr, size_t* tb_cells_len, size_t* tb_cells_cap,
    size_t* tb_row_starts, int32_t* tb_row_first_b, size_t* tb_nrows_out,
    uint8_t* (*grow_tb)(void* ctx, size_t need_cap), void* grow_ctx,
    BpGapExt* out_ext) {
    const int32_t goe = gap_open + gap_extend;
    if (x_dropoff < goe) x_dropoff = goe;
    if (gap_open < 0 || gap_extend < 0 || gap_extend > 128 || goe > 1024 || x_dropoff > 4096) {
        return 0;
    }
    if (!matrix8) {
        for (int i = 0; i < 28 * 32; i++) {
            int32_t v = matrix32[i];
            if (v < -1024 || v > 1024) return 0;
        }
    }

    int16_t* b16 = (int16_t*)dp_best;
    int16_t* g16 = (int16_t*)dp_gap;
    BpGapExt ext = {0, 0, 0};

    size_t tb_len = 0, tb_cap = *tb_cells_cap;
    uint8_t* tb = *tb_cells_ptr;
    const size_t init_need = (size_t)(n + 32);
    if (init_need > tb_cap) { tb = grow_tb(grow_ctx, init_need); tb_cap = *tb_cells_cap; }

    size_t nrows = 0;
    tb_row_starts[nrows] = 0; tb_row_first_b[nrows] = 0; nrows++;
    tb[tb_len++] = 0;

    int32_t score = -goe;
    b16[0] = 0; g16[0] = (int16_t)(-goe);
    int32_t i = 1;
    while (i <= n) {
        if (score < -x_dropoff) break;
        b16[i] = (int16_t)score; g16[i] = (int16_t)(score - goe);
        score -= gap_extend;
        tb[tb_len++] = BP_SCRIPT_GAP_IN_A;
        i++;
    }
    int32_t b_size = i, best_score = 0, first_b_index = 0;
    const size_t extra_max = (size_t)(gap_extend > 0 ? (x_dropoff / gap_extend + 4) : (n + 4));

    const __m128i rev16_mask = _mm_setr_epi8(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
    const __m256i v_ge = _mm256_set1_epi16((int16_t)gap_extend);
    const __m256i v_goe = _mm256_set1_epi16((int16_t)goe);
    const __m256i v_min16 = _mm256_set1_epi16(BP_MIN16);
    const __m256i v_k_ge = _mm256_setr_epi16(
        0, (int16_t)gap_extend, (int16_t)(2*gap_extend), (int16_t)(3*gap_extend),
        (int16_t)(4*gap_extend), (int16_t)(5*gap_extend), (int16_t)(6*gap_extend), (int16_t)(7*gap_extend),
        (int16_t)(8*gap_extend), (int16_t)(9*gap_extend), (int16_t)(10*gap_extend), (int16_t)(11*gap_extend),
        (int16_t)(12*gap_extend), (int16_t)(13*gap_extend), (int16_t)(14*gap_extend), (int16_t)(15*gap_extend));
    const __m256i v_km1_ge_m_go = _mm256_setr_epi16(
        0, (int16_t)(-gap_open), (int16_t)(gap_extend-gap_open), (int16_t)(2*gap_extend-gap_open),
        (int16_t)(3*gap_extend-gap_open), (int16_t)(4*gap_extend-gap_open), (int16_t)(5*gap_extend-gap_open), (int16_t)(6*gap_extend-gap_open),
        (int16_t)(7*gap_extend-gap_open), (int16_t)(8*gap_extend-gap_open), (int16_t)(9*gap_extend-gap_open), (int16_t)(10*gap_extend-gap_open),
        (int16_t)(11*gap_extend-gap_open), (int16_t)(12*gap_extend-gap_open), (int16_t)(13*gap_extend-gap_open), (int16_t)(14*gap_extend-gap_open));
    const __m256i v_sub_op = _mm256_set1_epi16(BP_SCRIPT_SUB);
    const __m256i v_gap_b = _mm256_set1_epi16(BP_SCRIPT_GAP_IN_B);
    const __m256i v_gap_a = _mm256_set1_epi16(BP_SCRIPT_GAP_IN_A);
    const __m256i v_ext_b = _mm256_set1_epi16(BP_SCRIPT_EXTEND_GAP_B);
    const __m256i v_ext_a = _mm256_set1_epi16(BP_SCRIPT_EXTEND_GAP_A);

    for (int32_t a_index = 1; a_index <= m; a_index++) {
        const size_t row_need = tb_len + (size_t)(b_size - first_b_index) + extra_max + 32;
        if (row_need > tb_cap) {
            *tb_cells_len = tb_len;
            tb = grow_tb(grow_ctx, row_need);
            tb_cap = *tb_cells_cap;
        }
        tb_row_starts[nrows] = tb_len; tb_row_first_b[nrows] = first_b_index; nrows++;

        const uint8_t ac = reverse_sequence ? a[m - a_index] : a[a_index - 1];
        const int8_t* row8 = matrix8 ? matrix8 + ((uint32_t)(ac & 31) << 5) : NULL;
        const int32_t* row32 = matrix32 + ((uint32_t)(ac & 31) << 5);
        __m128i r8_lo = _mm_setzero_si128(), r8_hi = _mm_setzero_si128();
        __m128i s_lo0 = _mm_setzero_si128(), s_lo1 = _mm_setzero_si128();
        __m128i s_hi0 = _mm_setzero_si128(), s_hi1 = _mm_setzero_si128();
        if (row8) {
            r8_lo = _mm_loadu_si128((const __m128i*)row8);
            r8_hi = _mm_loadu_si128((const __m128i*)(row8 + 16));
        } else {
            uint8_t lo_arr[32], hi_arr[32];
            for (int r = 0; r < 32; r++) {
                uint16_t u = (uint16_t)(int16_t)row32[r];
                lo_arr[r] = (uint8_t)(u & 0xFFu);
                hi_arr[r] = (uint8_t)(u >> 8);
            }
            s_lo0 = _mm_loadu_si128((const __m128i*)lo_arr);
            s_lo1 = _mm_loadu_si128((const __m128i*)(lo_arr + 16));
            s_hi0 = _mm_loadu_si128((const __m128i*)hi_arr);
            s_hi1 = _mm_loadu_si128((const __m128i*)(hi_arr + 16));
        }

        int32_t sc = BP_MIN16, score_gap_row = BP_MIN16, last_b_index = first_b_index;
        int32_t b_index = first_b_index;
        const int32_t vec_end = (b_size < n ? b_size : n);

        while (b_index + 16 <= vec_end) {
            __m256i old_best = _mm256_loadu_si256((const __m256i*)(b16 + b_index));
            __m256i old_gap = _mm256_loadu_si256((const __m256i*)(g16 + b_index));
            __m256i sub = row8
                ? load_sub16_i16_avx2(b, n, b_index, reverse_sequence, r8_lo, r8_hi, rev16_mask)
                : load_sub16_split16_avx2(b, n, b_index, reverse_sequence, s_lo0, s_lo1, s_hi0, s_hi1, rev16_mask);
            __m256i next_sc = _mm256_adds_epi16(old_best, sub);
            __m256i h_diag = shift_up1_i16_avx2(next_sc, (int16_t)sc);
            __m256i h0 = _mm256_max_epi16(h_diag, old_gap);

            const int32_t cutoff = best_score - x_dropoff;
            if (score_gap_row < cutoff && (int32_t)hmax16_i16_avx2(h0) < cutoff) {
                if (b_index == first_b_index) first_b_index += 16;
                else _mm256_storeu_si256((__m256i*)(b16 + b_index), v_min16);
                __m256i m_col = _mm256_cmpgt_epi16(old_gap, h_diag);
                __m256i scr = _mm256_blendv_epi8(v_sub_op, v_gap_b, m_col);
                __m256i m_row = _mm256_cmpgt_epi16(_mm256_set1_epi16((int16_t)score_gap_row), h0);
                scr = _mm256_blendv_epi8(scr, v_gap_a, m_row);
                pack16_u8_from_i16_avx2(scr, tb + tb_len);
                tb_len += 16;
                sc = (int16_t)_mm256_extract_epi16(next_sc, 15);
                b_index += 16;
                continue;
            }

            __m256i h0_sh = shift_up1_i16_avx2(h0, 0);
            __m256i v_in = _mm256_adds_epi16(h0_sh, v_km1_ge_m_go);
            v_in = _mm256_insert_epi16(v_in, (int16_t)score_gap_row, 0);
            __m256i s_pre = prefix_max16_i16_avx2(v_in);
            __m256i f_in = _mm256_subs_epi16(s_pre, v_k_ge);
            __m256i h = _mm256_max_epi16(h0, f_in);

            const int32_t h_max = (int32_t)hmax16_i16_avx2(h);
            const int32_t h_min = (int32_t)hmin16_i16_avx2(h);
            const int32_t cand_best = h_max > best_score ? h_max : best_score;
            if (cand_best > 22000) { *tb_cells_ptr = tb; return 0; }
            if (cand_best - h_min <= x_dropoff) {
                __m256i m_col = _mm256_cmpgt_epi16(old_gap, h_diag);
                __m256i scr = _mm256_blendv_epi8(v_sub_op, v_gap_b, m_col);
                __m256i m_row = _mm256_cmpgt_epi16(f_in, h0);
                scr = _mm256_blendv_epi8(scr, v_gap_a, m_row);

                __m256i open_sc = _mm256_subs_epi16(h, v_goe);
                __m256i gcol_dec = _mm256_subs_epi16(old_gap, v_ge);
                __m256i grow_dec = _mm256_subs_epi16(f_in, v_ge);
                __m256i open_gt_col = _mm256_cmpgt_epi16(open_sc, gcol_dec);
                __m256i open_gt_row = _mm256_cmpgt_epi16(open_sc, grow_dec);
                __m256i new_gap = _mm256_blendv_epi8(gcol_dec, open_sc, open_gt_col);
                scr = _mm256_add_epi16(scr, _mm256_andnot_si256(open_gt_col, v_ext_b));
                scr = _mm256_add_epi16(scr, _mm256_andnot_si256(open_gt_row, v_ext_a));

                _mm256_storeu_si256((__m256i*)(b16 + b_index), h);
                _mm256_storeu_si256((__m256i*)(g16 + b_index), new_gap);
                pack16_u8_from_i16_avx2(scr, tb + tb_len);
                tb_len += 16;

                last_b_index = b_index + 15;
                if (h_max > best_score) {
                    uint32_t eq = (uint32_t)_mm256_movemask_epi8(
                        _mm256_cmpeq_epi16(h, _mm256_set1_epi16((int16_t)h_max)));
                    best_score = h_max;
                    ext.a_offset = a_index;
                    ext.b_offset = b_index + (__builtin_ctz(eq) >> 1);
                }
                int32_t h15 = (int16_t)_mm256_extract_epi16(h, 15);
                int32_t f15 = (int16_t)_mm256_extract_epi16(f_in, 15);
                int32_t fo1 = h15 - goe, fo2 = f15 - gap_extend;
                score_gap_row = fo1 > fo2 ? fo1 : fo2;
                if (score_gap_row < BP_MIN16) score_gap_row = BP_MIN16;
                sc = (int16_t)_mm256_extract_epi16(next_sc, 15);
                b_index += 16;
                continue;
            }

            int16_t nbuf[16];
            _mm256_storeu_si256((__m256i*)nbuf, next_sc);
            for (int lane = 0; lane < 16; lane++, b_index++) {
                int32_t score_gap_col = (int32_t)g16[b_index];
                uint8_t script = BP_SCRIPT_SUB;
                if (sc < score_gap_col) { script = BP_SCRIPT_GAP_IN_B; sc = score_gap_col; }
                if (sc < score_gap_row) { script = BP_SCRIPT_GAP_IN_A; sc = score_gap_row; }
                if (best_score - sc > x_dropoff) {
                    if (first_b_index == b_index) first_b_index++;
                    else b16[b_index] = BP_MIN16;
                } else {
                    last_b_index = b_index;
                    if (sc > best_score) {
                        best_score = sc; ext.a_offset = a_index; ext.b_offset = b_index;
                        if (best_score > 22000) { *tb_cells_ptr = tb; return 0; }
                    }
                    score_gap_row -= gap_extend;
                    score_gap_col -= gap_extend;
                    int32_t open_sc = sc - goe;
                    if (score_gap_col < open_sc) g16[b_index] = (int16_t)open_sc;
                    else { g16[b_index] = (int16_t)score_gap_col; script = (uint8_t)(script + BP_SCRIPT_EXTEND_GAP_B); }
                    if (score_gap_row < open_sc) score_gap_row = open_sc;
                    else script = (uint8_t)(script + BP_SCRIPT_EXTEND_GAP_A);
                    if (score_gap_row < BP_MIN16) score_gap_row = BP_MIN16;
                    b16[b_index] = (int16_t)sc;
                }
                sc = (int32_t)nbuf[lane];
                tb[tb_len++] = script;
            }
        }

        for (; b_index < b_size; b_index++) {
            const uint8_t bc = b_at_avx2(b, n, b_index, reverse_sequence);
            int32_t score_gap_col = (int32_t)g16[b_index];
            const int32_t sub = row8 ? (int32_t)row8[bc & 31] : row32[bc & 31];
            int32_t next_score = (int32_t)b16[b_index] + sub;
            if (next_score < BP_MIN16) next_score = BP_MIN16;
            uint8_t script = BP_SCRIPT_SUB;
            if (sc < score_gap_col) { script = BP_SCRIPT_GAP_IN_B; sc = score_gap_col; }
            if (sc < score_gap_row) { script = BP_SCRIPT_GAP_IN_A; sc = score_gap_row; }
            if (best_score - sc > x_dropoff) {
                if (first_b_index == b_index) first_b_index++;
                else b16[b_index] = BP_MIN16;
            } else {
                last_b_index = b_index;
                if (sc > best_score) {
                    best_score = sc; ext.a_offset = a_index; ext.b_offset = b_index;
                    if (best_score > 22000) { *tb_cells_ptr = tb; return 0; }
                }
                score_gap_row -= gap_extend;
                score_gap_col -= gap_extend;
                int32_t open_sc = sc - goe;
                if (score_gap_col < open_sc) g16[b_index] = (int16_t)open_sc;
                else { g16[b_index] = (int16_t)score_gap_col; script = (uint8_t)(script + BP_SCRIPT_EXTEND_GAP_B); }
                if (score_gap_row < open_sc) score_gap_row = open_sc;
                else script = (uint8_t)(script + BP_SCRIPT_EXTEND_GAP_A);
                if (score_gap_row < BP_MIN16) score_gap_row = BP_MIN16;
                b16[b_index] = (int16_t)sc;
            }
            sc = next_score;
            tb[tb_len++] = script;
        }

        if (first_b_index == b_size) break;
        if (last_b_index < b_size - 1) {
            b_size = last_b_index + 1;
        } else {
            while (score_gap_row >= best_score - x_dropoff && b_size <= n) {
                b16[b_size] = (int16_t)score_gap_row;
                g16[b_size] = (int16_t)(score_gap_row - goe);
                score_gap_row -= gap_extend;
                tb[tb_len++] = BP_SCRIPT_GAP_IN_A;
                b_size++;
            }
        }
        if (b_size <= n) {
            b16[b_size] = BP_MIN16;
            g16[b_size] = BP_MIN16;
            b_size++;
        }
    }

    *tb_cells_ptr = tb;
    *tb_cells_len = tb_len;
    *tb_nrows_out = nrows;
    ext.score = best_score;
    *out_ext = ext;
    return 1;
}

BpGapExt bp_align_ex_avx2(
    const uint8_t* a, int32_t m,
    const uint8_t* b, int32_t n,
    int reverse_sequence,
    const int8_t* matrix8,
    const int32_t* matrix32,
    int32_t gap_open, int32_t gap_extend, int32_t x_dropoff,
    int32_t* dp_best, int32_t* dp_gap,
    uint8_t** tb_cells_ptr, size_t* tb_cells_len, size_t* tb_cells_cap,
    size_t* tb_row_starts, int32_t* tb_row_first_b, size_t* tb_nrows_out,
    uint8_t* (*grow_tb)(void* ctx, size_t need_cap), void* grow_ctx) {
    if (gap_open < 0 || gap_extend < 0) {
        return bp_align_ex_scalar(a, m, b, n, reverse_sequence, matrix8, matrix32,
                                  gap_open, gap_extend, x_dropoff, dp_best, dp_gap,
                                  tb_cells_ptr, tb_cells_len, tb_cells_cap,
                                  tb_row_starts, tb_row_first_b, tb_nrows_out, grow_tb, grow_ctx);
    }
    if (n > 0 && m > 0) {
        BpGapExt ext16;
        if (bp_align_ex_i16_avx2(a, m, b, n, reverse_sequence, matrix8, matrix32,
                                 gap_open, gap_extend, x_dropoff, dp_best, dp_gap,
                                 tb_cells_ptr, tb_cells_len, tb_cells_cap,
                                 tb_row_starts, tb_row_first_b, tb_nrows_out, grow_tb, grow_ctx,
                                 &ext16)) {
            return ext16;
        }
    }
    BpGapExt ext = {0, 0, 0};
    const int32_t goe = gap_open + gap_extend;
    if (x_dropoff < goe) x_dropoff = goe;
    if (n <= 0 || m <= 0) { *tb_nrows_out = 0; return ext; }

    size_t tb_len = 0, tb_cap = *tb_cells_cap;
    uint8_t* tb = *tb_cells_ptr;
    const size_t init_need = (size_t)(n + 16);
    if (init_need > tb_cap) { tb = grow_tb(grow_ctx, init_need); tb_cap = *tb_cells_cap; }

    size_t nrows = 0;
    tb_row_starts[nrows] = 0; tb_row_first_b[nrows] = 0; nrows++;
    tb[tb_len++] = 0;

    int32_t score = -goe;
    dp_best[0] = 0; dp_gap[0] = -goe;
    int32_t i = 1;
    while (i <= n) {
        if (score < -x_dropoff) break;
        dp_best[i] = score; dp_gap[i] = score - goe;
        score -= gap_extend;
        tb[tb_len++] = BP_SCRIPT_GAP_IN_A;
        i++;
    }
    int32_t b_size = i, best_score = 0, first_b_index = 0;
    const size_t extra_max = (size_t)(gap_extend > 0 ? (x_dropoff / gap_extend + 4) : (n + 4));

    const __m128i rev8_mask = _mm_setr_epi8(7, 6, 5, 4, 3, 2, 1, 0, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m256i v_ge = _mm256_set1_epi32(gap_extend);
    const __m256i v_goe = _mm256_set1_epi32(goe);
    const __m256i v_minint = _mm256_set1_epi32(BP_MININT);
    const __m256i v_k_ge = _mm256_setr_epi32(
        0, gap_extend, 2 * gap_extend, 3 * gap_extend,
        4 * gap_extend, 5 * gap_extend, 6 * gap_extend, 7 * gap_extend);
    const __m256i v_km1_ge_m_go = _mm256_setr_epi32(
        0, -gap_open, gap_extend - gap_open, 2 * gap_extend - gap_open,
        3 * gap_extend - gap_open, 4 * gap_extend - gap_open,
        5 * gap_extend - gap_open, 6 * gap_extend - gap_open);
    const __m256i v_sub_op = _mm256_set1_epi32(BP_SCRIPT_SUB);
    const __m256i v_gap_b = _mm256_set1_epi32(BP_SCRIPT_GAP_IN_B);
    const __m256i v_gap_a = _mm256_set1_epi32(BP_SCRIPT_GAP_IN_A);
    const __m256i v_ext_b = _mm256_set1_epi32(BP_SCRIPT_EXTEND_GAP_B);
    const __m256i v_ext_a = _mm256_set1_epi32(BP_SCRIPT_EXTEND_GAP_A);

    for (int32_t a_index = 1; a_index <= m; a_index++) {
        const size_t row_need = tb_len + (size_t)(b_size - first_b_index) + extra_max + 32;
        if (row_need > tb_cap) {
            *tb_cells_len = tb_len;
            tb = grow_tb(grow_ctx, row_need);
            tb_cap = *tb_cells_cap;
        }
        tb_row_starts[nrows] = tb_len; tb_row_first_b[nrows] = first_b_index; nrows++;

        const uint8_t ac = reverse_sequence ? a[m - a_index] : a[a_index - 1];
        const int8_t* row8 = matrix8 ? matrix8 + ((uint32_t)(ac & 31) << 5) : NULL;
        const int32_t* row32 = matrix32 + ((uint32_t)(ac & 31) << 5);
        __m128i r8_lo = _mm_setzero_si128(), r8_hi = _mm_setzero_si128();
        if (row8) {
            r8_lo = _mm_loadu_si128((const __m128i*)row8);
            r8_hi = _mm_loadu_si128((const __m128i*)(row8 + 16));
        }
        int32_t sc = BP_MININT, score_gap_row = BP_MININT, last_b_index = first_b_index;
        int32_t b_index = first_b_index;
        const int32_t vec_end = (b_size < n ? b_size : n);

        while (b_index + 8 <= vec_end) {
            __m256i old_best = _mm256_loadu_si256((const __m256i*)(dp_best + b_index));
            __m256i old_gap = _mm256_loadu_si256((const __m256i*)(dp_gap + b_index));
            __m256i sub = load_sub8_i32_avx2(b, n, b_index, reverse_sequence, row8, row32, r8_lo, r8_hi, rev8_mask);
            __m256i next_sc = _mm256_add_epi32(old_best, sub);
            __m256i h_diag = shift_up1_i32_avx2(next_sc, sc);
            __m256i h0 = _mm256_max_epi32(h_diag, old_gap);

            const int32_t cutoff = best_score - x_dropoff;
            if (score_gap_row < cutoff && hmax8_i32_avx2(h0) < cutoff) {
                if (b_index == first_b_index) first_b_index += 8;
                else _mm256_storeu_si256((__m256i*)(dp_best + b_index), v_minint);
                __m256i m_col = _mm256_cmpgt_epi32(old_gap, h_diag);
                __m256i scr = _mm256_blendv_epi8(v_sub_op, v_gap_b, m_col);
                __m256i m_row = _mm256_cmpgt_epi32(_mm256_set1_epi32(score_gap_row), h0);
                scr = _mm256_blendv_epi8(scr, v_gap_a, m_row);
                pack8_u8_avx2(scr, tb + tb_len);
                tb_len += 8;
                sc = _mm256_extract_epi32(next_sc, 7);
                b_index += 8;
                continue;
            }

            __m256i h0_sh = shift_up1_i32_avx2(h0, 0);
            __m256i v_in = _mm256_blend_epi32(_mm256_add_epi32(h0_sh, v_km1_ge_m_go),
                                              _mm256_set1_epi32(score_gap_row), 1);
            __m256i s_pre = prefix_max8_i32_avx2(v_in);
            __m256i f_in = _mm256_sub_epi32(s_pre, v_k_ge);
            __m256i h = _mm256_max_epi32(h0, f_in);

            const int32_t h_max = hmax8_i32_avx2(h);
            const int32_t h_min = hmin8_i32_avx2(h);
            const int32_t cand_best = h_max > best_score ? h_max : best_score;
            if (cand_best - h_min <= x_dropoff) {
                __m256i m_col = _mm256_cmpgt_epi32(old_gap, h_diag);
                __m256i scr = _mm256_blendv_epi8(v_sub_op, v_gap_b, m_col);
                __m256i m_row = _mm256_cmpgt_epi32(f_in, h0);
                scr = _mm256_blendv_epi8(scr, v_gap_a, m_row);

                __m256i open_sc = _mm256_sub_epi32(h, v_goe);
                __m256i gcol_dec = _mm256_sub_epi32(old_gap, v_ge);
                __m256i grow_dec = _mm256_sub_epi32(f_in, v_ge);
                __m256i open_gt_col = _mm256_cmpgt_epi32(open_sc, gcol_dec);
                __m256i open_gt_row = _mm256_cmpgt_epi32(open_sc, grow_dec);
                __m256i new_gap = _mm256_blendv_epi8(gcol_dec, open_sc, open_gt_col);
                scr = _mm256_add_epi32(scr, _mm256_andnot_si256(open_gt_col, v_ext_b));
                scr = _mm256_add_epi32(scr, _mm256_andnot_si256(open_gt_row, v_ext_a));

                _mm256_storeu_si256((__m256i*)(dp_best + b_index), h);
                _mm256_storeu_si256((__m256i*)(dp_gap + b_index), new_gap);
                pack8_u8_avx2(scr, tb + tb_len);
                tb_len += 8;

                last_b_index = b_index + 7;
                if (h_max > best_score) {
                    uint32_t eq = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(
                        _mm256_cmpeq_epi32(h, _mm256_set1_epi32(h_max))));
                    best_score = h_max;
                    ext.a_offset = a_index;
                    ext.b_offset = b_index + __builtin_ctz(eq);
                }
                int32_t h7 = _mm256_extract_epi32(h, 7), f7 = _mm256_extract_epi32(f_in, 7);
                int32_t fo1 = h7 - goe, fo2 = f7 - gap_extend;
                score_gap_row = fo1 > fo2 ? fo1 : fo2;
                sc = _mm256_extract_epi32(next_sc, 7);
                b_index += 8;
                continue;
            }

            int32_t nbuf[8];
            _mm256_storeu_si256((__m256i*)nbuf, next_sc);
            for (int lane = 0; lane < 8; lane++, b_index++) {
                int32_t score_gap_col = dp_gap[b_index];
                uint8_t script = BP_SCRIPT_SUB;
                if (sc < score_gap_col) { script = BP_SCRIPT_GAP_IN_B; sc = score_gap_col; }
                if (sc < score_gap_row) { script = BP_SCRIPT_GAP_IN_A; sc = score_gap_row; }
                if (best_score - sc > x_dropoff) {
                    if (first_b_index == b_index) first_b_index++;
                    else dp_best[b_index] = BP_MININT;
                } else {
                    last_b_index = b_index;
                    if (sc > best_score) { best_score = sc; ext.a_offset = a_index; ext.b_offset = b_index; }
                    score_gap_row -= gap_extend;
                    score_gap_col -= gap_extend;
                    int32_t open_sc = sc - goe;
                    if (score_gap_col < open_sc) dp_gap[b_index] = open_sc;
                    else { dp_gap[b_index] = score_gap_col; script = (uint8_t)(script + BP_SCRIPT_EXTEND_GAP_B); }
                    if (score_gap_row < open_sc) score_gap_row = open_sc;
                    else script = (uint8_t)(script + BP_SCRIPT_EXTEND_GAP_A);
                    dp_best[b_index] = sc;
                }
                sc = nbuf[lane];
                tb[tb_len++] = script;
            }
        }

        for (; b_index < b_size; b_index++) {
            const uint8_t bc = b_at_avx2(b, n, b_index, reverse_sequence);
            int32_t score_gap_col = dp_gap[b_index];
            const int32_t sub = row8 ? (int32_t)row8[bc & 31] : row32[bc & 31];
            const int32_t next_score = dp_best[b_index] + sub;
            uint8_t script = BP_SCRIPT_SUB;
            if (sc < score_gap_col) { script = BP_SCRIPT_GAP_IN_B; sc = score_gap_col; }
            if (sc < score_gap_row) { script = BP_SCRIPT_GAP_IN_A; sc = score_gap_row; }
            if (best_score - sc > x_dropoff) {
                if (first_b_index == b_index) first_b_index++;
                else dp_best[b_index] = BP_MININT;
            } else {
                last_b_index = b_index;
                if (sc > best_score) { best_score = sc; ext.a_offset = a_index; ext.b_offset = b_index; }
                score_gap_row -= gap_extend;
                score_gap_col -= gap_extend;
                int32_t open_sc = sc - goe;
                if (score_gap_col < open_sc) dp_gap[b_index] = open_sc;
                else { dp_gap[b_index] = score_gap_col; script = (uint8_t)(script + BP_SCRIPT_EXTEND_GAP_B); }
                if (score_gap_row < open_sc) score_gap_row = open_sc;
                else script = (uint8_t)(script + BP_SCRIPT_EXTEND_GAP_A);
                dp_best[b_index] = sc;
            }
            sc = next_score;
            tb[tb_len++] = script;
        }

        if (first_b_index == b_size) break;
        if (last_b_index < b_size - 1) {
            b_size = last_b_index + 1;
        } else {
            while (score_gap_row >= best_score - x_dropoff && b_size <= n) {
                dp_best[b_size] = score_gap_row;
                dp_gap[b_size] = score_gap_row - goe;
                score_gap_row -= gap_extend;
                tb[tb_len++] = BP_SCRIPT_GAP_IN_A;
                b_size++;
            }
        }
        if (b_size <= n) {
            dp_best[b_size] = BP_MININT;
            dp_gap[b_size] = BP_MININT;
            b_size++;
        }
    }

    *tb_cells_ptr = tb;
    *tb_cells_len = tb_len;
    *tb_nrows_out = nrows;
    ext.score = best_score;
    return ext;
}
