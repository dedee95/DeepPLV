#include "simd_kernels.h"
#include <immintrin.h>

#define BP_MININT (-1073741824)
#define BP_RESTRICT_SIZE 10
#define BP_SCRIPT_SUB 3
#define BP_SCRIPT_GAP_IN_A 0
#define BP_SCRIPT_GAP_IN_B 6
#define BP_SCRIPT_EXTEND_GAP_A 0x10
#define BP_SCRIPT_EXTEND_GAP_B 0x40

static inline int32_t score_lookup_512(const int8_t* m8, const int32_t* m32, uint8_t q, uint8_t s) {
    if (m8) return (int32_t)m8[((uint32_t)(q & 31) << 5) | (uint32_t)(s & 31)];
    return m32[((uint32_t)(q & 31) << 5) | (uint32_t)(s & 31)];
}

static inline int32_t extend_left_512(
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
            for (int32_t i = n; i >= 0; i--) {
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
    *out_len = n - best_i + 1;
    return maxscore;
}

static inline int32_t extend_right_512(
    const int8_t* m8, const int32_t* m32,
    const uint8_t* subject, int32_t slen,
    const uint8_t* query, int32_t qlen,
    int32_t s_off, int32_t q_off, int32_t dropoff, int32_t maxscore,
    int32_t* out_len, int32_t* out_slast) {
    int32_t n1 = slen - s_off, n2 = qlen - q_off;
    int32_t n = n1 < n2 ? n1 : n2;
    int32_t best_i = -1, score = maxscore, i = 0;
    if (n > 0) {
        const uint8_t* sp = subject + s_off;
        const uint8_t* qp = query + q_off;
        if (m8) {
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
    *out_len = best_i + 1;
    *out_slast = s_off + i;
    return maxscore;
}

static inline int32_t extend_two_hit_512(
    const int8_t* m8, const int32_t* m32,
    const uint8_t* subject, int32_t slen,
    const uint8_t* query, int32_t qlen,
    int32_t s_left_off, int32_t s_right_off, int32_t q_right_off,
    int32_t dropoff, int32_t word_size,
    int32_t* hsp_q, int32_t* hsp_s, int32_t* hsp_len,
    int* right_extend, int32_t* s_last_off) {
    int32_t left_score = 0, right_d = 0, score = 0;
    for (int32_t i = 0; i < word_size; i++) {
        score += score_lookup_512(m8, m32, query[q_right_off + i], subject[s_right_off + i]);
        if (score > left_score) { left_score = score; right_d = i + 1; }
    }
    q_right_off += right_d;
    s_right_off += right_d;

    int32_t left_d = 0, right_score = 0;
    right_d = 0;
    *right_extend = 0;
    *s_last_off = s_right_off;

    left_score = extend_left_512(m8, m32, subject, query, s_right_off - 1, q_right_off - 1, dropoff, &left_d);
    if (left_d >= (s_right_off - s_left_off)) {
        *right_extend = 1;
        right_score = extend_right_512(m8, m32, subject, slen, query, qlen, s_right_off, q_right_off,
                                       dropoff, left_score, &right_d, s_last_off);
    }
    *hsp_q = q_right_off - left_d;
    *hsp_s = s_right_off - left_d;
    *hsp_len = left_d + right_d;
    return left_score > right_score ? left_score : right_score;
}

static inline void handle_slow_hit_512(
    const BpGroupView* g, const uint8_t* subject, int32_t slen, int32_t* diag,
    BpEmitHitFn emit, void* emit_ctx,
    int32_t s_pos, int32_t s_abs, int32_t s_abs_shl1,
    int32_t qc, int32_t dc, int32_t v) {
    const int32_t w = g->word_length;
    const int32_t diag_offset = g->diag_offset;
    if (v & 1) {
        if (s_abs >= (v >> 1)) diag[dc] = s_abs_shl1;
        return;
    }
    const int32_t last_hit = (v >> 1) - diag_offset;
    const int32_t diff = s_pos - last_hit;
    if (diff >= g->window) {
        diag[dc] = s_abs_shl1;
        return;
    }
    const int32_t m = (int32_t)g->member_of[qc];
    const int32_t q0 = g->qstart[m];
    if (qc - diff < q0) {
        diag[dc] = s_abs_shl1;
        return;
    }
    if (diff < w) return;
    const int32_t qo = qc - q0;
    int32_t hq, hs, hl, slast;
    int rext;
    const int32_t score = extend_two_hit_512(
        g->matrix8, g->matrix32, subject, slen,
        g->qseqs[m], g->qlens[m],
        last_hit + w, s_pos, qo,
        g->x_dropoffs[m], w,
        &hq, &hs, &hl, &rext, &slast);
    if (score >= g->cutoff_scores[m]) {
        BpRawHit h = {m, qo, s_pos, hq, hs, hl, score};
        emit(emit_ctx, h);
    }
    diag[dc] = rext ? (((slast - (w - 1) + diag_offset) << 1) | 1) : s_abs_shl1;
}

static inline void process_cell_512(
    const BpGroupView* g, const uint8_t* subject, int32_t slen, int32_t* diag,
    BpEmitHitFn emit, void* emit_ctx,
    int32_t s_pos, uint32_t a, uint32_t b) {
    const int32_t diag_offset = g->diag_offset;
    const int32_t diag_mask = g->diag_mask;
    const int32_t window = g->window;
    const int32_t s_abs = s_pos + diag_offset;
    const int32_t s_abs_shl1 = s_abs << 1;
    const int32_t thresh = (s_abs - window) << 1;
    const uint16_t* entries16 = g->entries_u16;
    const uint32_t* entries32 = g->entries_u32;
    const int use16 = g->use_u16;

    const __m512i v_spos = _mm512_set1_epi32(s_pos);
    const __m512i v_dmask = _mm512_set1_epi32(diag_mask);
    const __m512i v_thresh = _mm512_set1_epi32(thresh);
    const __m512i v_one = _mm512_set1_epi32(1);
    const __m512i v_sabs = _mm512_set1_epi32(s_abs_shl1);

    uint32_t k = a;
    for (; k + 16 <= b; k += 16) {
        __m512i v_qc = use16
            ? _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(entries16 + k)))
            : _mm512_loadu_si512((const void*)(entries32 + k));
        __m512i v_dc = _mm512_and_si512(_mm512_sub_epi32(v_qc, v_spos), v_dmask);
        __m512i v_dv = _mm512_i32gather_epi32(v_dc, diag, 4);

        __mmask16 m_odd = _mm512_test_epi32_mask(v_dv, v_one);
        __mmask16 m_rec = _mm512_cmpgt_epi32_mask(v_dv, v_thresh);
        __mmask16 m_slow = m_odd | m_rec;
        __mmask16 m_fast = (__mmask16)(~m_slow);

        if (m_fast) {
            _mm512_mask_i32scatter_epi32(diag, m_fast, v_dc, v_sabs, 4);
        }
        if (m_slow) {
            int32_t dc_buf[16], qc_buf[16], dv_buf[16];
            _mm512_storeu_si512(dc_buf, v_dc);
            _mm512_storeu_si512(qc_buf, v_qc);
            _mm512_storeu_si512(dv_buf, v_dv);
            uint32_t sm = (uint32_t)m_slow;
            while (sm) {
                int lane = __builtin_ctz(sm);
                sm &= sm - 1;
                handle_slow_hit_512(g, subject, slen, diag, emit, emit_ctx,
                                    s_pos, s_abs, s_abs_shl1, qc_buf[lane], dc_buf[lane], dv_buf[lane]);
            }
        }
    }
    for (; k < b; k++) {
        const int32_t qc = use16 ? (int32_t)entries16[k] : (int32_t)entries32[k];
        const int32_t dc = (qc - s_pos) & diag_mask;
        const int32_t v = diag[dc];
        if ((v & 1) == 0 && v <= thresh) {
            diag[dc] = s_abs_shl1;
        } else {
            handle_slow_hit_512(g, subject, slen, diag, emit, emit_ctx, s_pos, s_abs, s_abs_shl1, qc, dc, v);
        }
    }
}

void bp_two_hit_group_avx512(
    const BpGroupView* g,
    const uint8_t* subject,
    int32_t slen,
    int32_t* diag,
    BpEmitHitFn emit,
    void* emit_ctx) {
    const int32_t w = g->word_length;
    if (slen < w) return;
    if (w != 3 || g->charsize != 5 || g->mask != 32767u) {
        bp_two_hit_group_scalar(g, subject, slen, diag, emit, emit_ctx);
        return;
    }
    const uint32_t* pv = g->pv;
    const uint32_t* start = g->start;
    const int32_t last = slen - 3;
    const __m512i v_c31 = _mm512_set1_epi32(31);
    const __m512i v_one = _mm512_set1_epi32(1);
    const __m512i v_mask = _mm512_set1_epi32(32767);

    int32_t s_pos = 0;
    for (; s_pos + 18 <= slen; s_pos += 16) {
        __m512i s0 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(subject + s_pos)));
        __m512i s1 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(subject + s_pos + 1)));
        __m512i s2 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(subject + s_pos + 2)));
        __m512i idx = _mm512_and_si512(
            _mm512_or_si512(_mm512_or_si512(_mm512_slli_epi32(s0, 10), _mm512_slli_epi32(s1, 5)), s2),
            v_mask);
        __m512i pv_w = _mm512_i32gather_epi32(_mm512_srli_epi32(idx, 5), pv, 4);
        __m512i bit = _mm512_srlv_epi32(pv_w, _mm512_and_si512(idx, v_c31));
        uint32_t hit_mask = (uint32_t)_mm512_test_epi32_mask(bit, v_one);
        if (hit_mask == 0) continue;

        int32_t idx_buf[16];
        _mm512_storeu_si512(idx_buf, idx);
        uint32_t pm = hit_mask;
        while (pm) {
            int j = __builtin_ctz(pm);
            pm &= pm - 1;
            _mm_prefetch((const char*)(start + idx_buf[j]), _MM_HINT_T0);
        }
        while (hit_mask) {
            int j = __builtin_ctz(hit_mask);
            hit_mask &= hit_mask - 1;
            const uint32_t ix = (uint32_t)idx_buf[j];
            process_cell_512(g, subject, slen, diag, emit, emit_ctx, s_pos + j, start[ix], start[ix + 1]);
        }
    }
    for (; s_pos <= last; s_pos++) {
        const uint32_t ix = (((uint32_t)subject[s_pos] << 10) | ((uint32_t)subject[s_pos + 1] << 5) | (uint32_t)subject[s_pos + 2]) & 32767u;
        if ((pv[ix >> 5] & (1u << (ix & 31))) == 0) continue;
        process_cell_512(g, subject, slen, diag, emit, emit_ctx, s_pos, start[ix], start[ix + 1]);
    }
}

static inline void handle_slow_d16_512(
    const BpGroupView* g, const uint8_t* subject, int32_t slen, uint16_t* diag16,
    BpEmitHitFn emit, void* emit_ctx,
    int32_t s_pos, int32_t s_abs, uint16_t s_abs16,
    int32_t qc, int32_t dc, uint16_t v) {
    const int32_t w = g->word_length;
    const int32_t diag_offset = g->diag_offset;
    if (v & 0x8000u) {
        if (s_abs >= (int32_t)(v & 0x7FFFu)) diag16[dc] = s_abs16;
        return;
    }
    const int32_t last_hit = (int32_t)v - diag_offset;
    const int32_t diff = s_pos - last_hit;
    const int32_t m = (int32_t)g->member_of[qc];
    const int32_t q0 = g->qstart[m];
    if (qc - diff < q0) { diag16[dc] = s_abs16; return; }
    if (diff < w) return;
    const int32_t qo = qc - q0;
    int32_t hq, hs, hl, slast;
    int rext;
    const int32_t score = extend_two_hit_512(
        g->matrix8, g->matrix32, subject, slen, g->qseqs[m], g->qlens[m],
        last_hit + w, s_pos, qo, g->x_dropoffs[m], w, &hq, &hs, &hl, &rext, &slast);
    if (score >= g->cutoff_scores[m]) {
        BpRawHit h = {m, qo, s_pos, hq, hs, hl, score};
        emit(emit_ctx, h);
    }
    diag16[dc] = rext ? (uint16_t)(0x8000u | (uint32_t)(slast - (w - 1) + diag_offset)) : s_abs16;
}

static inline void process_entries_u16_d16_512(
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
            const int32_t score = extend_two_hit_512(
                g->matrix8, g->matrix32, subject, slen, g->qseqs[m], g->qlens[m],
                last_hit + g->word_length, s_pos, qo, g->x_dropoffs[m], g->word_length,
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

void bp_two_hit_group_d16_avx512(
    const BpGroupView* g, const uint8_t* subject, int32_t slen, uint16_t* diag16,
    BpEmitHitFn emit, void* emit_ctx) {
    const int32_t w = g->word_length;
    if (slen < w) return;
    if (w != 3 || g->charsize != 5 || g->mask != 32767u) {
        bp_two_hit_group_d16_scalar(g, subject, slen, diag16, emit, emit_ctx);
        return;
    }
    const uint32_t* pv = g->pv;
    const int32_t last = slen - 3;
    const __m512i v_mask16 = _mm512_set1_epi16(32767);

    if (g->smallbone) {
        const BpSmallCell* sb = g->smallbone;
        const uint16_t* ovf = g->overflow_u16;
        int32_t s_pos = 0;
        for (; s_pos + 34 <= slen; s_pos += 32) {
            __m512i s0 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(subject + s_pos)));
            __m512i s1 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(subject + s_pos + 1)));
            __m512i s2 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(subject + s_pos + 2)));
            __m512i idx = _mm512_and_si512(
                _mm512_or_si512(_mm512_or_si512(_mm512_slli_epi16(s0, 10), _mm512_slli_epi16(s1, 5)), s2),
                v_mask16);
            uint16_t ibuf[32];
            _mm512_storeu_si512(ibuf, idx);
            uint32_t hit_mask = 0;
            for (int j = 0; j < 32; j++) {
                uint32_t ix = ibuf[j];
                if (pv[ix >> 5] & (1u << (ix & 31))) {
                    hit_mask |= (1u << j);
                    _mm_prefetch((const char*)(sb + ix), _MM_HINT_T0);
                }
            }
            while (hit_mask) {
                int j = __builtin_ctz(hit_mask);
                hit_mask &= hit_mask - 1;
                const BpSmallCell cell = sb[ibuf[j]];
                const uint32_t cnt = cell.count;
                if (cnt <= 3u) {
                    process_entries_u16_d16_512(g, subject, slen, diag16, emit, emit_ctx,
                                                s_pos + j, cell.inline_qc, cnt);
                } else {
                    const uint32_t off = (uint32_t)cell.inline_qc[0] | ((uint32_t)cell.inline_qc[1] << 16);
                    process_entries_u16_d16_512(g, subject, slen, diag16, emit, emit_ctx,
                                                s_pos + j, ovf + off, cnt);
                }
            }
        }
        for (; s_pos <= last; s_pos++) {
            const uint32_t ix = (((uint32_t)subject[s_pos] << 10) | ((uint32_t)subject[s_pos + 1] << 5) | (uint32_t)subject[s_pos + 2]) & 32767u;
            if ((pv[ix >> 5] & (1u << (ix & 31))) == 0) continue;
            const BpSmallCell cell = sb[ix];
            const uint32_t cnt = cell.count;
            if (cnt <= 3u) {
                process_entries_u16_d16_512(g, subject, slen, diag16, emit, emit_ctx,
                                            s_pos, cell.inline_qc, cnt);
            } else {
                const uint32_t off = (uint32_t)cell.inline_qc[0] | ((uint32_t)cell.inline_qc[1] << 16);
                process_entries_u16_d16_512(g, subject, slen, diag16, emit, emit_ctx,
                                            s_pos, ovf + off, cnt);
            }
        }
        return;
    }

    const uint32_t* start = g->start;
    const int32_t diag_offset = g->diag_offset;
    const int32_t diag_mask = g->diag_mask;
    const uint16_t* entries16 = g->entries_u16;
    const uint32_t* entries32 = g->entries_u32;
    const int use16 = g->use_u16;
    for (int32_t s_pos = 0; s_pos <= last; s_pos++) {
        const uint32_t ix = (((uint32_t)subject[s_pos] << 10) | ((uint32_t)subject[s_pos + 1] << 5) | (uint32_t)subject[s_pos + 2]) & 32767u;
        if ((pv[ix >> 5] & (1u << (ix & 31))) == 0) continue;
        const uint32_t a = start[ix], b = start[ix + 1];
        const int32_t s_abs = s_pos + diag_offset;
        const uint16_t s_abs16 = (uint16_t)s_abs, thresh = (uint16_t)(s_abs - g->window);
        for (uint32_t k = a; k < b; k++) {
            const int32_t qc = use16 ? (int32_t)entries16[k] : (int32_t)entries32[k];
            const int32_t dc = (qc - s_pos) & diag_mask;
            const uint16_t v = diag16[dc];
            if (__builtin_expect(v <= thresh, 1)) diag16[dc] = s_abs16;
            else handle_slow_d16_512(g, subject, slen, diag16, emit, emit_ctx, s_pos, s_abs, s_abs16, qc, dc, v);
        }
    }
}

/* -------------------------------------------------------------------------
 * AVX-512 16-wide Banded Gapped DP Helpers
 * ------------------------------------------------------------------------- */

static inline __m512i load_sub16_512(
    const uint8_t* b, int32_t n, int32_t b_index, int rev,
    const int8_t* row8, const int32_t* row32,
    __m128i r8_lo, __m128i r8_hi, __m128i rev16_mask) {
    __m128i b16;
    if (!rev) {
        b16 = _mm_loadu_si128((const __m128i*)(b + b_index));
    } else {
        b16 = _mm_loadu_si128((const __m128i*)(b + (n - b_index - 16)));
        b16 = _mm_shuffle_epi8(b16, rev16_mask);
    }
    if (row8) {
        __m128i b_lo = _mm_and_si128(b16, _mm_set1_epi8(31));
        __m128i s_lo = _mm_shuffle_epi8(r8_lo, b_lo);
        __m128i s_hi = _mm_shuffle_epi8(r8_hi, _mm_sub_epi8(b_lo, _mm_set1_epi8(16)));
        __mmask16 hi_m = _mm_test_epi8_mask(b_lo, _mm_set1_epi8(16));
        __m128i s8 = _mm_mask_mov_epi8(s_lo, hi_m, s_hi);
        return _mm512_cvtepi8_epi32(s8);
    } else {
        __m512i b32 = _mm512_and_si512(_mm512_cvtepu8_epi32(b16), _mm512_set1_epi32(31));
        return _mm512_i32gather_epi32(b32, row32, 4);
    }
}

static inline __m512i shift_up1_512(__m512i v, int32_t carry) {
    __m512i idx = _mm512_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14);
    return _mm512_mask_permutexvar_epi32(_mm512_set1_epi32(carry), 0xFFFE, idx, v);
}

static inline __m512i prefix_max16_512(__m512i x) {
    const __m512i neg = _mm512_set1_epi32(BP_MININT);
    x = _mm512_max_epi32(x, _mm512_mask_permutexvar_epi32(neg, 0xFFFE, _mm512_setr_epi32(0,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14), x));
    x = _mm512_max_epi32(x, _mm512_mask_permutexvar_epi32(neg, 0xFFFC, _mm512_setr_epi32(0,0,0,1,2,3,4,5,6,7,8,9,10,11,12,13), x));
    x = _mm512_max_epi32(x, _mm512_mask_permutexvar_epi32(neg, 0xFFF0, _mm512_setr_epi32(0,0,0,0,0,1,2,3,4,5,6,7,8,9,10,11), x));
    x = _mm512_max_epi32(x, _mm512_mask_permutexvar_epi32(neg, 0xFF00, _mm512_setr_epi32(0,0,0,0,0,0,0,0,0,1,2,3,4,5,6,7), x));
    return x;
}

static inline int32_t lane15_512(__m512i v) {
    __m128i hi = _mm512_extracti32x4_epi32(v, 3);
    return _mm_extract_epi32(hi, 3);
}

static inline uint8_t b_at_512(const uint8_t* b, int32_t n, int32_t idx, int rev) {
    if (idx >= n) return 0;
    return rev ? b[n - 1 - idx] : b[idx];
}

BpGapExt bp_semi_gapped_avx512(
    const uint8_t* a, int32_t m,
    const uint8_t* b, int32_t n,
    int reverse_sequence,
    const int8_t* matrix8,
    const int32_t* matrix32,
    int32_t gap_open, int32_t gap_extend, int32_t x_dropoff,
    int32_t* dp_best, int32_t* dp_gap) {
    if (gap_open < 0 || gap_extend < 0) {
        return bp_semi_gapped_scalar(a, m, b, n, reverse_sequence, matrix8, matrix32,
                                     gap_open, gap_extend, x_dropoff, dp_best, dp_gap);
    }
    BpGapExt ext = {0, 0, 0};
    const int32_t goe = gap_open + gap_extend;
    if (x_dropoff < goe) x_dropoff = goe;
    if (n <= 0 || m <= 0) return ext;

    int32_t score = -goe;
    dp_best[0] = 0;
    dp_gap[0] = -goe;
    int32_t i = 1;
    while (i <= n) {
        if (score < -x_dropoff) break;
        dp_best[i] = score;
        dp_gap[i] = score - goe;
        score -= gap_extend;
        i++;
    }
    int32_t b_size = i, best_score = 0, first_b_index = 0;

    const __m128i rev16_mask = _mm_setr_epi8(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
    const __m512i v_ge = _mm512_set1_epi32(gap_extend);
    const __m512i v_goe = _mm512_set1_epi32(goe);
    const __m512i v_minint = _mm512_set1_epi32(BP_MININT);
    const __m512i v_k_ge = _mm512_setr_epi32(
        0, gap_extend, 2*gap_extend, 3*gap_extend, 4*gap_extend, 5*gap_extend, 6*gap_extend, 7*gap_extend,
        8*gap_extend, 9*gap_extend, 10*gap_extend, 11*gap_extend, 12*gap_extend, 13*gap_extend, 14*gap_extend, 15*gap_extend);
    const __m512i v_km1_ge_m_go = _mm512_setr_epi32(
        0, -gap_open, gap_extend-gap_open, 2*gap_extend-gap_open, 3*gap_extend-gap_open,
        4*gap_extend-gap_open, 5*gap_extend-gap_open, 6*gap_extend-gap_open, 7*gap_extend-gap_open,
        8*gap_extend-gap_open, 9*gap_extend-gap_open, 10*gap_extend-gap_open, 11*gap_extend-gap_open,
        12*gap_extend-gap_open, 13*gap_extend-gap_open, 14*gap_extend-gap_open);

    for (int32_t a_index = 1; a_index <= m; a_index++) {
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

        while (b_index + 16 <= vec_end) {
            __m512i old_best = _mm512_loadu_si512((const void*)(dp_best + b_index));
            __m512i old_gap = _mm512_loadu_si512((const void*)(dp_gap + b_index));
            __m512i sub = load_sub16_512(b, n, b_index, reverse_sequence, row8, row32, r8_lo, r8_hi, rev16_mask);
            __m512i next_sc = _mm512_add_epi32(old_best, sub);
            __m512i h_diag = shift_up1_512(next_sc, sc);
            __m512i h0 = _mm512_max_epi32(h_diag, old_gap);

            const int32_t cutoff = best_score - x_dropoff;
            if (score_gap_row < cutoff && _mm512_reduce_max_epi32(h0) < cutoff) {
                if (b_index == first_b_index) first_b_index += 16;
                else _mm512_storeu_si512((void*)(dp_best + b_index), v_minint);
                sc = lane15_512(next_sc);
                b_index += 16;
                continue;
            }

            __m512i h0_sh = shift_up1_512(h0, 0);
            __m512i v_in = _mm512_mask_add_epi32(_mm512_set1_epi32(score_gap_row), 0xFFFE, h0_sh, v_km1_ge_m_go);
            __m512i s_pre = prefix_max16_512(v_in);
            __m512i f_in = _mm512_sub_epi32(s_pre, v_k_ge);
            __m512i h = _mm512_max_epi32(h0, f_in);

            const int32_t h_max = _mm512_reduce_max_epi32(h);
            const int32_t h_min = _mm512_reduce_min_epi32(h);
            const int32_t cand_best = h_max > best_score ? h_max : best_score;
            if (cand_best - h_min <= x_dropoff) {
                _mm512_storeu_si512((void*)(dp_best + b_index), h);
                __m512i new_gap = _mm512_max_epi32(_mm512_sub_epi32(h, v_goe), _mm512_sub_epi32(old_gap, v_ge));
                _mm512_storeu_si512((void*)(dp_gap + b_index), new_gap);
                last_b_index = b_index + 15;
                if (h_max > best_score) {
                    uint32_t eq = (uint32_t)_mm512_cmpeq_epi32_mask(h, _mm512_set1_epi32(h_max));
                    best_score = h_max;
                    ext.a_offset = a_index;
                    ext.b_offset = b_index + __builtin_ctz(eq);
                }
                int32_t h15 = lane15_512(h), f15 = lane15_512(f_in);
                int32_t fo1 = h15 - goe, fo2 = f15 - gap_extend;
                score_gap_row = fo1 > fo2 ? fo1 : fo2;
                sc = lane15_512(next_sc);
                b_index += 16;
                continue;
            }

            int32_t nbuf[16];
            _mm512_storeu_si512(nbuf, next_sc);
            for (int lane = 0; lane < 16; lane++, b_index++) {
                int32_t score_gap_col = dp_gap[b_index];
                if (sc < score_gap_col) sc = score_gap_col;
                if (sc < score_gap_row) sc = score_gap_row;
                if (best_score - sc > x_dropoff) {
                    if (b_index == first_b_index) first_b_index++;
                    else dp_best[b_index] = BP_MININT;
                } else {
                    last_b_index = b_index;
                    if (sc > best_score) { best_score = sc; ext.a_offset = a_index; ext.b_offset = b_index; }
                    score_gap_row -= gap_extend;
                    score_gap_col -= gap_extend;
                    int32_t open_sc = sc - goe;
                    dp_gap[b_index] = open_sc > score_gap_col ? open_sc : score_gap_col;
                    score_gap_row = open_sc > score_gap_row ? open_sc : score_gap_row;
                    dp_best[b_index] = sc;
                }
                sc = nbuf[lane];
            }
        }

        for (; b_index < b_size; b_index++) {
            const uint8_t bc = b_at_512(b, n, b_index, reverse_sequence);
            int32_t score_gap_col = dp_gap[b_index];
            const int32_t sub = row8 ? (int32_t)row8[bc & 31] : row32[bc & 31];
            const int32_t next_score = dp_best[b_index] + sub;
            if (sc < score_gap_col) sc = score_gap_col;
            if (sc < score_gap_row) sc = score_gap_row;
            if (best_score - sc > x_dropoff) {
                if (b_index == first_b_index) first_b_index++;
                else dp_best[b_index] = BP_MININT;
            } else {
                last_b_index = b_index;
                if (sc > best_score) { best_score = sc; ext.a_offset = a_index; ext.b_offset = b_index; }
                score_gap_row -= gap_extend;
                score_gap_col -= gap_extend;
                int32_t open_sc = sc - goe;
                dp_gap[b_index] = open_sc > score_gap_col ? open_sc : score_gap_col;
                score_gap_row = open_sc > score_gap_row ? open_sc : score_gap_row;
                dp_best[b_index] = sc;
            }
            sc = next_score;
        }

        if (first_b_index == b_size) break;
        if (last_b_index < b_size - 1) {
            b_size = last_b_index + 1;
        } else {
            while (score_gap_row >= best_score - x_dropoff && b_size <= n) {
                dp_best[b_size] = score_gap_row;
                dp_gap[b_size] = score_gap_row - goe;
                score_gap_row -= gap_extend;
                b_size++;
            }
        }
        if (b_size <= n) {
            dp_best[b_size] = BP_MININT;
            dp_gap[b_size] = BP_MININT;
            b_size++;
        }
    }
    ext.score = best_score;
    return ext;
}

BpGapExt bp_restricted_gapped_avx512(
    const uint8_t* a, int32_t m,
    const uint8_t* b, int32_t n,
    int reverse_sequence,
    const int8_t* matrix8,
    const int32_t* matrix32,
    int32_t gap_open, int32_t gap_extend, int32_t x_dropoff,
    int32_t* dp_best, int32_t* dp_gap) {
    if (gap_open < 0 || gap_extend < 0) {
        return bp_restricted_gapped_scalar(a, m, b, n, reverse_sequence, matrix8, matrix32,
                                           gap_open, gap_extend, x_dropoff, dp_best, dp_gap);
    }
    BpGapExt ext = {0, 0, 0};
    const int32_t goe = gap_open + gap_extend;
    if (x_dropoff < goe) x_dropoff = goe;
    if (n <= 0 || m <= 0) return ext;

    int32_t score = -goe;
    dp_best[0] = 0;
    dp_gap[0] = -goe;
    int32_t i = 1;
    while (i <= n) {
        if (score < -x_dropoff) break;
        dp_best[i] = score;
        dp_gap[i] = score - goe;
        score -= gap_extend;
        i++;
    }
    int32_t b_size = i, best_score = 0, first_b_index = 0, b_gap = 0;
    const __m128i rev16_mask = _mm_setr_epi8(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
    const __m512i v_minint = _mm512_set1_epi32(BP_MININT);

    for (int32_t a_index = 1; a_index <= m; a_index++) {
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

        if (a_index % BP_RESTRICT_SIZE != 0) {
            const int32_t vec_end = (b_size < n ? b_size : n);
            while (b_index + 16 <= vec_end) {
                __m512i old_best = _mm512_loadu_si512((const void*)(dp_best + b_index));
                __m512i sub = load_sub16_512(b, n, b_index, reverse_sequence, row8, row32, r8_lo, r8_hi, rev16_mask);
                __m512i next_sc = _mm512_add_epi32(old_best, sub);
                __m512i h = shift_up1_512(next_sc, sc);

                int gl[2] = {-1, -1};
                int32_t sgc[2] = {BP_MININT, BP_MININT};
                int ng = 0;
                if (b_gap >= b_index && b_gap < b_index + 16) {
                    int32_t hbuf[16];
                    _mm512_storeu_si512(hbuf, h);
                    while (b_gap < b_index + 16) {
                        int lane = b_gap - b_index;
                        gl[ng] = lane;
                        sgc[ng] = dp_gap[b_gap];
                        if (hbuf[lane] < sgc[ng]) hbuf[lane] = sgc[ng];
                        ng++;
                        b_gap += BP_RESTRICT_SIZE;
                    }
                    h = _mm512_loadu_si512(hbuf);
                }

                const int32_t h_max = _mm512_reduce_max_epi32(h);
                const int32_t h_min = _mm512_reduce_min_epi32(h);
                if (h_max < best_score - x_dropoff) {
                    _mm512_storeu_si512((void*)(dp_best + b_index), v_minint);
                    if (b_index == first_b_index) first_b_index += 16;
                    sc = lane15_512(next_sc);
                    b_index += 16;
                    continue;
                }
                const int32_t cand_best = h_max > best_score ? h_max : best_score;
                if (cand_best - h_min <= x_dropoff) {
                    _mm512_storeu_si512((void*)(dp_best + b_index), h);
                    for (int g = 0; g < ng; g++) {
                        int32_t hg = dp_best[b_index + gl[g]];
                        int32_t open_sc = hg - goe, gc = sgc[g] - gap_extend;
                        dp_gap[b_index + gl[g]] = open_sc > gc ? open_sc : gc;
                    }
                    last_b_index = b_index + 15;
                    if (h_max > best_score) {
                        uint32_t eq = (uint32_t)_mm512_cmpeq_epi32_mask(h, _mm512_set1_epi32(h_max));
                        best_score = h_max;
                        ext.a_offset = a_index;
                        ext.b_offset = b_index + __builtin_ctz(eq);
                    }
                    sc = lane15_512(next_sc);
                    b_index += 16;
                    continue;
                }

                int32_t hbuf[16];
                _mm512_storeu_si512(hbuf, h);
                int gi = 0;
                for (int lane = 0; lane < 16; lane++, b_index++) {
                    int32_t v = hbuf[lane];
                    if (best_score - v > x_dropoff) {
                        dp_best[b_index] = BP_MININT;
                        if (b_index == first_b_index) first_b_index++;
                        if (gi < ng && lane == gl[gi]) gi++;
                    } else {
                        last_b_index = b_index;
                        if (v > best_score) { best_score = v; ext.a_offset = a_index; ext.b_offset = b_index; }
                        if (gi < ng && lane == gl[gi]) {
                            int32_t open_sc = v - goe, gc = sgc[gi] - gap_extend;
                            dp_gap[b_index] = open_sc > gc ? open_sc : gc;
                            gi++;
                        }
                        dp_best[b_index] = v;
                    }
                }
                sc = lane15_512(next_sc);
            }
            for (; b_index < b_size; b_index++) {
                const uint8_t bc = b_at_512(b, n, b_index, reverse_sequence);
                const int32_t sub = row8 ? (int32_t)row8[bc & 31] : row32[bc & 31];
                const int32_t next_score = dp_best[b_index] + sub;
                if (b_index != b_gap) {
                    if (best_score - sc > x_dropoff) {
                        dp_best[b_index] = BP_MININT;
                        if (b_index == first_b_index) first_b_index++;
                    } else {
                        last_b_index = b_index;
                        if (sc > best_score) { best_score = sc; ext.a_offset = a_index; ext.b_offset = b_index; }
                        dp_best[b_index] = sc;
                    }
                } else {
                    b_gap += BP_RESTRICT_SIZE;
                    int32_t score_gap_col = dp_gap[b_index];
                    if (sc < score_gap_col) sc = score_gap_col;
                    if (best_score - sc > x_dropoff) {
                        dp_best[b_index] = BP_MININT;
                        if (b_index == first_b_index) first_b_index++;
                    } else {
                        last_b_index = b_index;
                        if (sc > best_score) { best_score = sc; ext.a_offset = a_index; ext.b_offset = b_index; }
                        score_gap_col -= gap_extend;
                        int32_t open_sc = sc - goe;
                        dp_gap[b_index] = open_sc > score_gap_col ? open_sc : score_gap_col;
                        dp_best[b_index] = sc;
                    }
                }
                sc = next_score;
            }
            score_gap_row = sc;
        } else {
            for (; b_index < b_size; b_index++) {
                const uint8_t bc = b_at_512(b, n, b_index, reverse_sequence);
                const int32_t sub = row8 ? (int32_t)row8[bc & 31] : row32[bc & 31];
                const int32_t next_score = dp_best[b_index] + sub;
                if (b_index != b_gap) {
                    if (sc < score_gap_row) sc = score_gap_row;
                    if (best_score - sc > x_dropoff) {
                        dp_best[b_index] = BP_MININT;
                        if (b_index == first_b_index) first_b_index++;
                    } else {
                        last_b_index = b_index;
                        if (sc > best_score) { best_score = sc; ext.a_offset = a_index; ext.b_offset = b_index; }
                        score_gap_row -= gap_extend;
                        int32_t open_sc = sc - goe;
                        score_gap_row = open_sc > score_gap_row ? open_sc : score_gap_row;
                        dp_best[b_index] = sc;
                    }
                } else {
                    b_gap += BP_RESTRICT_SIZE;
                    int32_t score_gap_col = dp_gap[b_index];
                    if (sc < score_gap_col) sc = score_gap_col;
                    if (sc < score_gap_row) sc = score_gap_row;
                    if (best_score - sc > x_dropoff) {
                        dp_best[b_index] = BP_MININT;
                        if (b_index == first_b_index) first_b_index++;
                    } else {
                        last_b_index = b_index;
                        if (sc > best_score) { best_score = sc; ext.a_offset = a_index; ext.b_offset = b_index; }
                        score_gap_row -= gap_extend;
                        score_gap_col -= gap_extend;
                        int32_t open_sc = sc - goe;
                        dp_gap[b_index] = open_sc > score_gap_col ? open_sc : score_gap_col;
                        score_gap_row = open_sc > score_gap_row ? open_sc : score_gap_row;
                        dp_best[b_index] = sc;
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
                dp_best[b_size] = score_gap_row;
                dp_gap[b_size] = score_gap_row - goe;
                score_gap_row -= gap_extend;
                b_size++;
            }
        }
        if (b_size <= n) {
            dp_best[b_size] = BP_MININT;
            dp_gap[b_size] = BP_MININT;
            b_size++;
        }
    }
    ext.score = best_score;
    return ext;
}

BpGapExt bp_align_ex_avx512(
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
    BpGapExt ext = {0, 0, 0};
    const int32_t goe = gap_open + gap_extend;
    if (x_dropoff < goe) x_dropoff = goe;
    if (n <= 0 || m <= 0) { *tb_nrows_out = 0; return ext; }

    size_t tb_len = 0, tb_cap = *tb_cells_cap;
    uint8_t* tb = *tb_cells_ptr;
    const size_t init_need = (size_t)(n + 32);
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

    const __m128i rev16_mask = _mm_setr_epi8(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
    const __m512i v_ge = _mm512_set1_epi32(gap_extend);
    const __m512i v_goe = _mm512_set1_epi32(goe);
    const __m512i v_minint = _mm512_set1_epi32(BP_MININT);
    const __m512i v_k_ge = _mm512_setr_epi32(
        0, gap_extend, 2*gap_extend, 3*gap_extend, 4*gap_extend, 5*gap_extend, 6*gap_extend, 7*gap_extend,
        8*gap_extend, 9*gap_extend, 10*gap_extend, 11*gap_extend, 12*gap_extend, 13*gap_extend, 14*gap_extend, 15*gap_extend);
    const __m512i v_km1_ge_m_go = _mm512_setr_epi32(
        0, -gap_open, gap_extend-gap_open, 2*gap_extend-gap_open, 3*gap_extend-gap_open,
        4*gap_extend-gap_open, 5*gap_extend-gap_open, 6*gap_extend-gap_open, 7*gap_extend-gap_open,
        8*gap_extend-gap_open, 9*gap_extend-gap_open, 10*gap_extend-gap_open, 11*gap_extend-gap_open,
        12*gap_extend-gap_open, 13*gap_extend-gap_open, 14*gap_extend-gap_open);
    const __m512i v_sub_op = _mm512_set1_epi32(BP_SCRIPT_SUB);
    const __m512i v_gap_b = _mm512_set1_epi32(BP_SCRIPT_GAP_IN_B);
    const __m512i v_gap_a = _mm512_set1_epi32(BP_SCRIPT_GAP_IN_A);
    const __m512i v_ext_b = _mm512_set1_epi32(BP_SCRIPT_EXTEND_GAP_B);
    const __m512i v_ext_a = _mm512_set1_epi32(BP_SCRIPT_EXTEND_GAP_A);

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

        while (b_index + 16 <= vec_end) {
            __m512i old_best = _mm512_loadu_si512((const void*)(dp_best + b_index));
            __m512i old_gap = _mm512_loadu_si512((const void*)(dp_gap + b_index));
            __m512i sub = load_sub16_512(b, n, b_index, reverse_sequence, row8, row32, r8_lo, r8_hi, rev16_mask);
            __m512i next_sc = _mm512_add_epi32(old_best, sub);
            __m512i h_diag = shift_up1_512(next_sc, sc);
            __m512i h0 = _mm512_max_epi32(h_diag, old_gap);

            const int32_t cutoff = best_score - x_dropoff;
            if (score_gap_row < cutoff && _mm512_reduce_max_epi32(h0) < cutoff) {
                if (b_index == first_b_index) first_b_index += 16;
                else _mm512_storeu_si512((void*)(dp_best + b_index), v_minint);
                __mmask16 m_col = _mm512_cmpgt_epi32_mask(old_gap, h_diag);
                __m512i scr = _mm512_mask_mov_epi32(v_sub_op, m_col, v_gap_b);
                __mmask16 m_row = _mm512_cmpgt_epi32_mask(_mm512_set1_epi32(score_gap_row), h0);
                scr = _mm512_mask_mov_epi32(scr, m_row, v_gap_a);
                _mm_storeu_si128((__m128i*)(tb + tb_len), _mm512_cvtepi32_epi8(scr));
                tb_len += 16;
                sc = lane15_512(next_sc);
                b_index += 16;
                continue;
            }

            __m512i h0_sh = shift_up1_512(h0, 0);
            __m512i v_in = _mm512_mask_add_epi32(_mm512_set1_epi32(score_gap_row), 0xFFFE, h0_sh, v_km1_ge_m_go);
            __m512i s_pre = prefix_max16_512(v_in);
            __m512i f_in = _mm512_sub_epi32(s_pre, v_k_ge);
            __m512i h = _mm512_max_epi32(h0, f_in);

            const int32_t h_max = _mm512_reduce_max_epi32(h);
            const int32_t h_min = _mm512_reduce_min_epi32(h);
            const int32_t cand_best = h_max > best_score ? h_max : best_score;
            if (cand_best - h_min <= x_dropoff) {
                __mmask16 m_col = _mm512_cmpgt_epi32_mask(old_gap, h_diag);
                __m512i scr = _mm512_mask_mov_epi32(v_sub_op, m_col, v_gap_b);
                __mmask16 m_row = _mm512_cmpgt_epi32_mask(f_in, h0);
                scr = _mm512_mask_mov_epi32(scr, m_row, v_gap_a);

                __m512i open_sc = _mm512_sub_epi32(h, v_goe);
                __m512i gcol_dec = _mm512_sub_epi32(old_gap, v_ge);
                __m512i grow_dec = _mm512_sub_epi32(f_in, v_ge);
                __mmask16 ext_b_m = _mm512_cmpge_epi32_mask(gcol_dec, open_sc);
                __mmask16 ext_a_m = _mm512_cmpge_epi32_mask(grow_dec, open_sc);
                __m512i new_gap = _mm512_mask_mov_epi32(open_sc, ext_b_m, gcol_dec);
                scr = _mm512_mask_add_epi32(scr, ext_b_m, scr, v_ext_b);
                scr = _mm512_mask_add_epi32(scr, ext_a_m, scr, v_ext_a);

                _mm512_storeu_si512((void*)(dp_best + b_index), h);
                _mm512_storeu_si512((void*)(dp_gap + b_index), new_gap);
                _mm_storeu_si128((__m128i*)(tb + tb_len), _mm512_cvtepi32_epi8(scr));
                tb_len += 16;

                last_b_index = b_index + 15;
                if (h_max > best_score) {
                    uint32_t eq = (uint32_t)_mm512_cmpeq_epi32_mask(h, _mm512_set1_epi32(h_max));
                    best_score = h_max;
                    ext.a_offset = a_index;
                    ext.b_offset = b_index + __builtin_ctz(eq);
                }
                int32_t h15 = lane15_512(h), f15 = lane15_512(f_in);
                int32_t fo1 = h15 - goe, fo2 = f15 - gap_extend;
                score_gap_row = fo1 > fo2 ? fo1 : fo2;
                sc = lane15_512(next_sc);
                b_index += 16;
                continue;
            }

            int32_t nbuf[16];
            _mm512_storeu_si512(nbuf, next_sc);
            for (int lane = 0; lane < 16; lane++, b_index++) {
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
            const uint8_t bc = b_at_512(b, n, b_index, reverse_sequence);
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
