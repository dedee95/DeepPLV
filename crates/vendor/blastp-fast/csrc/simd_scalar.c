#include "simd_kernels.h"

#define BP_MININT (-1073741824)
#define BP_RESTRICT_SIZE 10
#define BP_SCRIPT_SUB 3
#define BP_SCRIPT_GAP_IN_A 0
#define BP_SCRIPT_GAP_IN_B 6
#define BP_SCRIPT_EXTEND_GAP_A 0x10
#define BP_SCRIPT_EXTEND_GAP_B 0x40

static inline int32_t score_lookup(const int8_t* m8, const int32_t* m32, uint8_t q, uint8_t s) {
    if (m8) return (int32_t)m8[((uint32_t)(q & 31) << 5) | (uint32_t)(s & 31)];
    return m32[((uint32_t)(q & 31) << 5) | (uint32_t)(s & 31)];
}

static inline int32_t extend_left_scalar(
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
                if (score > maxscore) {
                    maxscore = score;
                    best_i = i;
                }
                if ((maxscore - score) >= dropoff) break;
            }
        } else {
            for (int32_t i = n; i >= 0; i--) {
                score += m32[((uint32_t)(qp[i] & 31) << 5) | (uint32_t)(sp[i] & 31)];
                if (score > maxscore) {
                    maxscore = score;
                    best_i = i;
                }
                if ((maxscore - score) >= dropoff) break;
            }
        }
    }
    *out_len = n - best_i + 1;
    return maxscore;
}

static inline int32_t extend_right_scalar(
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
            for (; i < n; i++) {
                score += (int32_t)m8[((uint32_t)(qp[i] & 31) << 5) | (uint32_t)(sp[i] & 31)];
                if (score > maxscore) {
                    maxscore = score;
                    best_i = i;
                }
                if (score <= 0 || (maxscore - score) >= dropoff) break;
            }
        } else {
            for (; i < n; i++) {
                score += m32[((uint32_t)(qp[i] & 31) << 5) | (uint32_t)(sp[i] & 31)];
                if (score > maxscore) {
                    maxscore = score;
                    best_i = i;
                }
                if (score <= 0 || (maxscore - score) >= dropoff) break;
            }
        }
    }
    *out_len = best_i + 1;
    *out_slast = s_off + i;
    return maxscore;
}

static inline int32_t extend_two_hit_scalar(
    const int8_t* m8, const int32_t* m32,
    const uint8_t* subject, int32_t slen,
    const uint8_t* query, int32_t qlen,
    int32_t s_left_off, int32_t s_right_off, int32_t q_right_off,
    int32_t dropoff, int32_t word_size,
    int32_t* hsp_q, int32_t* hsp_s, int32_t* hsp_len,
    int* right_extend, int32_t* s_last_off) {
    int32_t left_score = 0, right_d = 0, score = 0;
    for (int32_t i = 0; i < word_size; i++) {
        score += score_lookup(m8, m32, query[q_right_off + i], subject[s_right_off + i]);
        if (score > left_score) {
            left_score = score;
            right_d = i + 1;
        }
    }
    q_right_off += right_d;
    s_right_off += right_d;

    int32_t left_d = 0;
    int32_t right_score = 0;
    right_d = 0;
    *right_extend = 0;
    *s_last_off = s_right_off;

    left_score = extend_left_scalar(m8, m32, subject, query, s_right_off - 1, q_right_off - 1, dropoff, &left_d);
    if (left_d >= (s_right_off - s_left_off)) {
        *right_extend = 1;
        right_score = extend_right_scalar(m8, m32, subject, slen, query, qlen, s_right_off, q_right_off,
                                          dropoff, left_score, &right_d, s_last_off);
    }
    *hsp_q = q_right_off - left_d;
    *hsp_s = s_right_off - left_d;
    *hsp_len = left_d + right_d;
    return left_score > right_score ? left_score : right_score;
}

void bp_two_hit_group_scalar(
    const BpGroupView* g,
    const uint8_t* subject,
    int32_t slen,
    int32_t* diag,
    BpEmitHitFn emit,
    void* emit_ctx) {
    const int32_t w = g->word_length;
    if (slen < w) return;
    const uint32_t charsize = (uint32_t)g->charsize;
    const uint32_t mask = g->mask;
    const int32_t window = g->window;
    const int32_t diag_offset = g->diag_offset;
    const int32_t diag_mask = g->diag_mask;
    const uint32_t* pv = g->pv;
    const uint32_t* start = g->start;
    const uint16_t* entries16 = g->entries_u16;
    const uint32_t* entries32 = g->entries_u32;
    const int use16 = g->use_u16;

    uint32_t index = 0;
    for (int32_t i = 0; i < w - 1; i++) {
        index = (index << charsize) | (uint32_t)subject[i];
    }
    const int32_t last = slen - w;
    for (int32_t s_pos = 0; s_pos <= last; s_pos++) {
        index = ((index << charsize) | (uint32_t)subject[s_pos + w - 1]) & mask;
        if ((pv[index >> 5] & (1u << (index & 31))) == 0) continue;
        const uint32_t a = start[index];
        const uint32_t b = start[index + 1];
        const int32_t s_abs = s_pos + diag_offset;
        const int32_t s_abs_shl1 = s_abs << 1;
        for (uint32_t k = a; k < b; k++) {
            const int32_t qc = use16 ? (int32_t)entries16[k] : (int32_t)entries32[k];
            const int32_t dc = (qc - s_pos) & diag_mask;
            const int32_t v = diag[dc];
            if (v & 1) {
                if (s_abs < (v >> 1)) continue;
                diag[dc] = s_abs_shl1;
                continue;
            }
            const int32_t last_hit = (v >> 1) - diag_offset;
            const int32_t diff = s_pos - last_hit;
            if (diff >= window) {
                diag[dc] = s_abs_shl1;
                continue;
            }
            const int32_t m = (int32_t)g->member_of[qc];
            const int32_t q0 = g->qstart[m];
            if (qc - diff < q0) {
                diag[dc] = s_abs_shl1;
                continue;
            }
            if (diff < w) continue;
            const int32_t qo = qc - q0;
            int32_t hq, hs, hl, slast;
            int rext;
            const int32_t score = extend_two_hit_scalar(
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
    }
}

void bp_two_hit_group_d16_scalar(
    const BpGroupView* g,
    const uint8_t* subject,
    int32_t slen,
    uint16_t* diag16,
    BpEmitHitFn emit,
    void* emit_ctx) {
    const int32_t w = g->word_length;
    if (slen < w) return;
    const uint32_t charsize = (uint32_t)g->charsize;
    const uint32_t mask = g->mask;
    const int32_t window = g->window;
    const int32_t diag_offset = g->diag_offset;
    const int32_t diag_mask = g->diag_mask;
    const uint32_t* pv = g->pv;
    const uint32_t* start = g->start;
    const uint16_t* entries16 = g->entries_u16;
    const uint32_t* entries32 = g->entries_u32;
    const int use16 = g->use_u16;

    uint32_t index = 0;
    for (int32_t i = 0; i < w - 1; i++) {
        index = (index << charsize) | (uint32_t)subject[i];
    }
    const int32_t last = slen - w;
    for (int32_t s_pos = 0; s_pos <= last; s_pos++) {
        index = ((index << charsize) | (uint32_t)subject[s_pos + w - 1]) & mask;
        if ((pv[index >> 5] & (1u << (index & 31))) == 0) continue;
        const uint32_t a = start[index];
        const uint32_t b = start[index + 1];
        const int32_t s_abs = s_pos + diag_offset;
        const uint16_t s_abs16 = (uint16_t)s_abs;
        const uint16_t thresh = (uint16_t)(s_abs - window);
        for (uint32_t k = a; k < b; k++) {
            const int32_t qc = use16 ? (int32_t)entries16[k] : (int32_t)entries32[k];
            const int32_t dc = (qc - s_pos) & diag_mask;
            const uint16_t v = diag16[dc];
            if (__builtin_expect(v <= thresh, 1)) {
                diag16[dc] = s_abs16;
                continue;
            }
            if (v & 0x8000u) {
                if (s_abs >= (int32_t)(v & 0x7FFFu)) diag16[dc] = s_abs16;
                continue;
            }
            const int32_t last_hit = (int32_t)v - diag_offset;
            const int32_t diff = s_pos - last_hit;
            const int32_t m = (int32_t)g->member_of[qc];
            const int32_t q0 = g->qstart[m];
            if (qc - diff < q0) {
                diag16[dc] = s_abs16;
                continue;
            }
            if (diff < w) continue;
            const int32_t qo = qc - q0;
            int32_t hq, hs, hl, slast;
            int rext;
            const int32_t score = extend_two_hit_scalar(
                g->matrix8, g->matrix32, subject, slen,
                g->qseqs[m], g->qlens[m],
                last_hit + w, s_pos, qo,
                g->x_dropoffs[m], w,
                &hq, &hs, &hl, &rext, &slast);
            if (score >= g->cutoff_scores[m]) {
                BpRawHit h = {m, qo, s_pos, hq, hs, hl, score};
                emit(emit_ctx, h);
            }
            diag16[dc] = rext ? (uint16_t)(0x8000u | (uint32_t)(slast - (w - 1) + diag_offset)) : s_abs16;
        }
    }
}

static inline uint8_t b_at(const uint8_t* b, int32_t n, int32_t idx, int rev) {
    if (idx >= n) return 0;
    return rev ? b[n - 1 - idx] : b[idx];
}

BpGapExt bp_semi_gapped_scalar(
    const uint8_t* a, int32_t m,
    const uint8_t* b, int32_t n,
    int reverse_sequence,
    const int8_t* matrix8,
    const int32_t* matrix32,
    int32_t gap_open, int32_t gap_extend, int32_t x_dropoff,
    int32_t* dp_best, int32_t* dp_gap) {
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
    int32_t b_size = i;
    int32_t best_score = 0;
    int32_t first_b_index = 0;

    for (int32_t a_index = 1; a_index <= m; a_index++) {
        const uint8_t ac = reverse_sequence ? a[m - a_index] : a[a_index - 1];
        const int8_t* row8 = matrix8 ? matrix8 + ((uint32_t)(ac & 31) << 5) : NULL;
        const int32_t* row32 = matrix32 + ((uint32_t)(ac & 31) << 5);
        int32_t sc = BP_MININT;
        int32_t score_gap_row = BP_MININT;
        int32_t last_b_index = first_b_index;

        for (int32_t b_index = first_b_index; b_index < b_size; b_index++) {
            const uint8_t bc = b_at(b, n, b_index, reverse_sequence);
            int32_t score_gap_col = dp_gap[b_index];
            const int32_t sub = row8 ? (int32_t)row8[bc & 31] : row32[bc & 31];
            const int32_t next_score = dp_best[b_index] + sub;

            if (sc < score_gap_col) sc = score_gap_col;
            if (sc < score_gap_row) sc = score_gap_row;

            if (best_score - sc > x_dropoff) {
                if (b_index == first_b_index) {
                    first_b_index++;
                } else {
                    dp_best[b_index] = BP_MININT;
                }
            } else {
                last_b_index = b_index;
                if (sc > best_score) {
                    best_score = sc;
                    ext.a_offset = a_index;
                    ext.b_offset = b_index;
                }
                score_gap_row -= gap_extend;
                score_gap_col -= gap_extend;
                const int32_t open_sc = sc - goe;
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

BpGapExt bp_restricted_gapped_scalar(
    const uint8_t* a, int32_t m,
    const uint8_t* b, int32_t n,
    int reverse_sequence,
    const int8_t* matrix8,
    const int32_t* matrix32,
    int32_t gap_open, int32_t gap_extend, int32_t x_dropoff,
    int32_t* dp_best, int32_t* dp_gap) {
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
    int32_t b_size = i;
    int32_t best_score = 0;
    int32_t first_b_index = 0;
    int32_t b_gap = 0;

    for (int32_t a_index = 1; a_index <= m; a_index++) {
        const uint8_t ac = reverse_sequence ? a[m - a_index] : a[a_index - 1];
        const int8_t* row8 = matrix8 ? matrix8 + ((uint32_t)(ac & 31) << 5) : NULL;
        const int32_t* row32 = matrix32 + ((uint32_t)(ac & 31) << 5);
        int32_t sc = BP_MININT;
        int32_t score_gap_row = BP_MININT;
        int32_t last_b_index = first_b_index;

        if (a_index % BP_RESTRICT_SIZE != 0) {
            for (int32_t b_index = first_b_index; b_index < b_size; b_index++) {
                const uint8_t bc = b_at(b, n, b_index, reverse_sequence);
                const int32_t sub = row8 ? (int32_t)row8[bc & 31] : row32[bc & 31];
                const int32_t next_score = dp_best[b_index] + sub;
                if (b_index != b_gap) {
                    if (best_score - sc > x_dropoff) {
                        dp_best[b_index] = BP_MININT;
                        if (b_index == first_b_index) first_b_index++;
                    } else {
                        last_b_index = b_index;
                        if (sc > best_score) {
                            best_score = sc;
                            ext.a_offset = a_index;
                            ext.b_offset = b_index;
                        }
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
                        if (sc > best_score) {
                            best_score = sc;
                            ext.a_offset = a_index;
                            ext.b_offset = b_index;
                        }
                        score_gap_col -= gap_extend;
                        const int32_t open_sc = sc - goe;
                        dp_gap[b_index] = open_sc > score_gap_col ? open_sc : score_gap_col;
                        dp_best[b_index] = sc;
                    }
                }
                sc = next_score;
            }
            score_gap_row = sc;
        } else {
            for (int32_t b_index = first_b_index; b_index < b_size; b_index++) {
                const uint8_t bc = b_at(b, n, b_index, reverse_sequence);
                const int32_t sub = row8 ? (int32_t)row8[bc & 31] : row32[bc & 31];
                const int32_t next_score = dp_best[b_index] + sub;
                if (b_index != b_gap) {
                    if (sc < score_gap_row) sc = score_gap_row;
                    if (best_score - sc > x_dropoff) {
                        dp_best[b_index] = BP_MININT;
                        if (b_index == first_b_index) first_b_index++;
                    } else {
                        last_b_index = b_index;
                        if (sc > best_score) {
                            best_score = sc;
                            ext.a_offset = a_index;
                            ext.b_offset = b_index;
                        }
                        score_gap_row -= gap_extend;
                        const int32_t open_sc = sc - goe;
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
                        if (sc > best_score) {
                            best_score = sc;
                            ext.a_offset = a_index;
                            ext.b_offset = b_index;
                        }
                        score_gap_row -= gap_extend;
                        score_gap_col -= gap_extend;
                        const int32_t open_sc = sc - goe;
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

BpGapExt bp_align_ex_scalar(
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
    BpGapExt ext = {0, 0, 0};
    const int32_t goe = gap_open + gap_extend;
    if (x_dropoff < goe) x_dropoff = goe;
    if (n <= 0 || m <= 0) {
        *tb_nrows_out = 0;
        return ext;
    }

    size_t tb_len = 0;
    size_t tb_cap = *tb_cells_cap;
    uint8_t* tb = *tb_cells_ptr;
    const size_t init_need = (size_t)(n + 4);
    if (init_need > tb_cap) {
        tb = grow_tb(grow_ctx, init_need);
        tb_cap = *tb_cells_cap;
    }

    size_t nrows = 0;
    tb_row_starts[nrows] = 0;
    tb_row_first_b[nrows] = 0;
    nrows++;
    tb[tb_len++] = 0;

    int32_t score = -goe;
    dp_best[0] = 0;
    dp_gap[0] = -goe;
    int32_t i = 1;
    while (i <= n) {
        if (score < -x_dropoff) break;
        dp_best[i] = score;
        dp_gap[i] = score - goe;
        score -= gap_extend;
        tb[tb_len++] = BP_SCRIPT_GAP_IN_A;
        i++;
    }
    int32_t b_size = i;
    int32_t best_score = 0;
    int32_t first_b_index = 0;
    const size_t extra_max = (size_t)(gap_extend > 0 ? (x_dropoff / gap_extend + 4) : (n + 4));

    for (int32_t a_index = 1; a_index <= m; a_index++) {
        const size_t row_need = tb_len + (size_t)(b_size - first_b_index) + extra_max + 32;
        if (row_need > tb_cap) {
            *tb_cells_len = tb_len;
            tb = grow_tb(grow_ctx, row_need);
            tb_cap = *tb_cells_cap;
        }
        tb_row_starts[nrows] = tb_len;
        tb_row_first_b[nrows] = first_b_index;
        nrows++;

        const uint8_t ac = reverse_sequence ? a[m - a_index] : a[a_index - 1];
        const int8_t* row8 = matrix8 ? matrix8 + ((uint32_t)(ac & 31) << 5) : NULL;
        const int32_t* row32 = matrix32 + ((uint32_t)(ac & 31) << 5);
        int32_t sc = BP_MININT;
        int32_t score_gap_row = BP_MININT;
        int32_t last_b_index = first_b_index;

        for (int32_t b_index = first_b_index; b_index < b_size; b_index++) {
            const uint8_t bc = b_at(b, n, b_index, reverse_sequence);
            int32_t score_gap_col = dp_gap[b_index];
            const int32_t sub = row8 ? (int32_t)row8[bc & 31] : row32[bc & 31];
            const int32_t next_score = dp_best[b_index] + sub;

            uint8_t script = BP_SCRIPT_SUB;
            if (sc < score_gap_col) {
                script = BP_SCRIPT_GAP_IN_B;
                sc = score_gap_col;
            }
            if (sc < score_gap_row) {
                script = BP_SCRIPT_GAP_IN_A;
                sc = score_gap_row;
            }

            if (best_score - sc > x_dropoff) {
                if (first_b_index == b_index) {
                    first_b_index++;
                } else {
                    dp_best[b_index] = BP_MININT;
                }
            } else {
                last_b_index = b_index;
                if (sc > best_score) {
                    best_score = sc;
                    ext.a_offset = a_index;
                    ext.b_offset = b_index;
                }
                score_gap_row -= gap_extend;
                score_gap_col -= gap_extend;
                const int32_t open_sc = sc - goe;
                if (score_gap_col < open_sc) {
                    dp_gap[b_index] = open_sc;
                } else {
                    dp_gap[b_index] = score_gap_col;
                    script = (uint8_t)(script + BP_SCRIPT_EXTEND_GAP_B);
                }
                if (score_gap_row < open_sc) {
                    score_gap_row = open_sc;
                } else {
                    script = (uint8_t)(script + BP_SCRIPT_EXTEND_GAP_A);
                }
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
