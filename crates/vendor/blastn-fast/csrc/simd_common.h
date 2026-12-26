#ifndef BLASTN_FAST_SIMD_COMMON_H
#define BLASTN_FAST_SIMD_COMMON_H

#include "simd_kernels.h"
#include <string.h>

typedef struct {
    int16_t delta;
    int16_t peak;
    int16_t min_p;
    int16_t max_drop;
    uint8_t peak_pos;
    uint8_t _pad[3];
} UngapLutEntry;

typedef struct {
    UngapLutEntry fwd[256]; /* bit 7 = base 0 .. bit 0 = base 7 */
    UngapLutEntry rev[256]; /* bit 0 = base 0 .. bit 7 = base 7 */
} UngapLutPair;

typedef struct {
    int32_t valid;
    int32_t reward;
    int32_t penalty;
    UngapLutPair pair;
} UngapLutCache;

static inline void build_ungap_luts(UngapLutPair *luts, int32_t reward, int32_t penalty) {
    for (uint32_t b = 0; b < 256u; b++) {
        int32_t s = 0, peak = 0, min_p = 0, max_drop = 0;
        uint8_t ppos = 0;
        for (uint32_t k = 0; k < 8u; k++) {
            s += ((b >> (7u - k)) & 1u) ? penalty : reward;
            if (s > peak) { peak = s; ppos = (uint8_t)(k + 1u); }
            if (s < min_p) min_p = s;
            int32_t dr = peak - s;
            if (dr > max_drop) max_drop = dr;
        }
        luts->fwd[b].delta = (int16_t)s;
        luts->fwd[b].peak = (int16_t)peak;
        luts->fwd[b].min_p = (int16_t)min_p;
        luts->fwd[b].max_drop = (int16_t)max_drop;
        luts->fwd[b].peak_pos = ppos;

        s = 0; peak = 0; min_p = 0; max_drop = 0; ppos = 0;
        for (uint32_t k = 0; k < 8u; k++) {
            s += ((b >> k) & 1u) ? penalty : reward;
            if (s > peak) { peak = s; ppos = (uint8_t)(k + 1u); }
            if (s < min_p) min_p = s;
            int32_t dr = peak - s;
            if (dr > max_drop) max_drop = dr;
        }
        luts->rev[b].delta = (int16_t)s;
        luts->rev[b].peak = (int16_t)peak;
        luts->rev[b].min_p = (int16_t)min_p;
        luts->rev[b].max_drop = (int16_t)max_drop;
        luts->rev[b].peak_pos = ppos;
    }
}

static inline const UngapLutPair *get_ungap_luts(int32_t reward, int32_t penalty) {
    static _Thread_local UngapLutCache cache = {0, 0, 0, {{{0}}, {{0}}}};
    if (!cache.valid || cache.reward != reward || cache.penalty != penalty) {
        build_ungap_luts(&cache.pair, reward, penalty);
        cache.reward = reward;
        cache.penalty = penalty;
        cache.valid = 1;
    }
    return &cache.pair;
}

typedef struct {
    uint32_t src_shift;
    uint32_t key_shift;
    uint32_t mask;
} TemplateRun;

static inline uint32_t compile_template_runs(
    uint32_t tmask, uint32_t span, TemplateRun out[16]
) {
    uint32_t n_runs = 0;
    uint32_t k = 0;
    while (k < span) {
        if (!((tmask >> (span - 1u - k)) & 1u)) {
            k++;
            continue;
        }
        uint32_t start = k;
        while (k < span && ((tmask >> (span - 1u - k)) & 1u)) {
            k++;
        }
        uint32_t len = k - start;
        out[n_runs].src_shift = 64u - 2u * k;
        out[n_runs].key_shift = 2u * len;
        out[n_runs].mask = (1u << (2u * len)) - 1u;
        n_runs++;
    }
    return n_runs;
}

static inline uint8_t pack_diff8_u16(uint32_t d16) {
    uint32_t x = (d16 | (d16 >> 1)) & 0x5555u;
    x = (x | (x >> 1)) & 0x3333u;
    x = (x | (x >> 2)) & 0x0F0Fu;
    return (uint8_t)((x | (x >> 4)) & 0xFFu);
}

/* Step 32 unambiguous bases rightward, unpacking only 8 bases at a time so early X-drop exits
 * skip packing the remaining 24 bases. 100% bit-exact with base-by-base X-drop. */
static inline int step32_fwd_lut(
    uint64_t diff,
    const UngapLutEntry *fwd,
    int32_t reward,
    int32_t penalty,
    int32_t xdrop,
    int32_t *score_io,
    int32_t *best_io,
    uint32_t *best_len_io,
    uint32_t *n_io
) {
    int32_t score = *score_io;
    int32_t best = *best_io;
    uint32_t best_len = *best_len_io;
    uint32_t n = *n_io;

    for (uint32_t chunk = 0; chunk < 4u; chunk++) {
        uint8_t b = pack_diff8_u16((uint32_t)(diff >> (48u - 16u * chunk)));
        const UngapLutEntry e = fwd[b];
        if (best - (score + (int32_t)e.min_p) <= xdrop && (int32_t)e.max_drop <= xdrop) {
            int32_t cand = score + (int32_t)e.peak;
            if (cand > best) {
                best = cand;
                best_len = n + (uint32_t)e.peak_pos;
            }
            score += (int32_t)e.delta;
            n += 8u;
        } else {
            for (uint32_t k = 0; k < 8u; k++) {
                score += ((b >> (7u - k)) & 1u) ? penalty : reward;
                n++;
                if (score > best) {
                    best = score;
                    best_len = n;
                } else if (best - score > xdrop) {
                    *score_io = score;
                    *best_io = best;
                    *best_len_io = best_len;
                    *n_io = n;
                    return 1;
                }
            }
        }
    }
    *score_io = score;
    *best_io = best;
    *best_len_io = best_len;
    *n_io = n;
    return 0;
}

static inline int step32_rev_lut(
    uint64_t diff,
    const UngapLutEntry *rev,
    int32_t reward,
    int32_t penalty,
    int32_t xdrop,
    int32_t *score_io,
    int32_t *best_io,
    uint32_t *best_len_io,
    uint32_t *n_io
) {
    int32_t score = *score_io;
    int32_t best = *best_io;
    uint32_t best_len = *best_len_io;
    uint32_t n = *n_io;

    for (uint32_t chunk = 0; chunk < 4u; chunk++) {
        uint8_t b = pack_diff8_u16((uint32_t)((diff >> (16u * chunk)) & 0xFFFFu));
        const UngapLutEntry e = rev[b];
        if (best - (score + (int32_t)e.min_p) <= xdrop && (int32_t)e.max_drop <= xdrop) {
            int32_t cand = score + (int32_t)e.peak;
            if (cand > best) {
                best = cand;
                best_len = n + (uint32_t)e.peak_pos;
            }
            score += (int32_t)e.delta;
            n += 8u;
        } else {
            for (uint32_t k = 0; k < 8u; k++) {
                score += ((b >> k) & 1u) ? penalty : reward;
                n++;
                if (score > best) {
                    best = score;
                    best_len = n;
                } else if (best - score > xdrop) {
                    *score_io = score;
                    *best_io = best;
                    *best_len_io = best_len;
                    *n_io = n;
                    return 1;
                }
            }
        }
    }
    *score_io = score;
    *best_io = best;
    *best_len_io = best_len;
    *n_io = n;
    return 0;
}

static inline uint32_t load_be32(const uint8_t *p) {
    uint32_t w;
    memcpy(&w, p, 4);
    return __builtin_bswap32(w);
}

static inline uint64_t load_be64(const uint8_t *p) {
    uint64_t w;
    memcpy(&w, p, 8);
    return __builtin_bswap64(w);
}

static inline uint64_t load_32bases(const uint8_t *buf, uint64_t off_2bit, uint32_t pos) {
    const uint8_t *p = buf + off_2bit + (pos >> 2);
    uint64_t w = load_be64(p);
    uint32_t sh = (pos & 3u) * 2u;
    if (sh != 0) {
        w = (w << sh) | ((uint64_t)p[8] >> (8u - sh));
    }
    return w;
}

static inline uint32_t load_32amb(const uint8_t *amb, uint64_t off_amb, uint32_t pos) {
    const uint8_t *p = amb + off_amb + (pos >> 3);
    uint32_t w = load_be32(p);
    uint32_t sh = pos & 7u;
    if (sh != 0) {
        w = (w << sh) | ((uint32_t)p[4] >> (8u - sh));
    }
    return w;
}

static inline uint8_t get_base_2bit(const uint8_t *buf, uint64_t off_2bit, uint32_t pos) {
    return (buf[off_2bit + (pos >> 2)] >> (6u - 2u * (pos & 3u))) & 3u;
}

static inline uint8_t get_amb_bit(const uint8_t *amb, uint64_t off_amb, uint32_t pos) {
    return (amb[off_amb + (pos >> 3)] >> (7u - (pos & 7u))) & 1u;
}

static inline uint32_t exact_right_common(
    const uint8_t *q2, const uint8_t *qa, uint64_t qoff, uint32_t qp,
    const uint8_t *s2, const uint8_t *sa, uint64_t soff, uint32_t sp,
    uint32_t max_len
) {
    uint64_t qamb_off = qoff >> 1;
    uint64_t samb_off = soff >> 1;
    uint32_t n = 0;
    while (n + 32u <= max_len) {
        uint64_t diff = load_32bases(q2, qoff, qp + n) ^ load_32bases(s2, soff, sp + n);
        uint32_t amb = load_32amb(qa, qamb_off, qp + n) | load_32amb(sa, samb_off, sp + n);
        if (diff == 0 && amb == 0) {
            n += 32u;
            continue;
        }
        uint32_t lim = 32u;
        if (diff != 0) {
            uint32_t d = (uint32_t)(__builtin_clzll(diff) >> 1);
            if (d < lim) lim = d;
        }
        if (amb != 0) {
            uint32_t a = (uint32_t)__builtin_clz(amb);
            if (a < lim) lim = a;
        }
        return n + lim;
    }
    if (n < max_len) {
        uint32_t rem = max_len - n;
        uint64_t diff = load_32bases(q2, qoff, qp + n) ^ load_32bases(s2, soff, sp + n);
        uint32_t amb = load_32amb(qa, qamb_off, qp + n) | load_32amb(sa, samb_off, sp + n);
        uint32_t lim = rem;
        if (diff != 0) {
            uint32_t d = (uint32_t)(__builtin_clzll(diff) >> 1);
            if (d < lim) lim = d;
        }
        if (amb != 0) {
            uint32_t a = (uint32_t)__builtin_clz(amb);
            if (a < lim) lim = a;
        }
        return n + lim;
    }
    return n;
}

static inline uint32_t exact_left_common(
    const uint8_t *q2, const uint8_t *qa, uint64_t qoff, uint32_t qp,
    const uint8_t *s2, const uint8_t *sa, uint64_t soff, uint32_t sp,
    uint32_t max_len
) {
    uint64_t qamb_off = qoff >> 1;
    uint64_t samb_off = soff >> 1;
    uint32_t n = 0;
    while (n + 32u <= max_len) {
        uint64_t diff = load_32bases(q2, qoff, qp - n - 32u) ^ load_32bases(s2, soff, sp - n - 32u);
        uint32_t amb = load_32amb(qa, qamb_off, qp - n - 32u) | load_32amb(sa, samb_off, sp - n - 32u);
        if (diff == 0 && amb == 0) {
            n += 32u;
            continue;
        }
        uint32_t lim = 32u;
        if (diff != 0) {
            uint32_t d = (uint32_t)(__builtin_ctzll(diff) >> 1);
            if (d < lim) lim = d;
        }
        if (amb != 0) {
            uint32_t a = (uint32_t)__builtin_ctz(amb);
            if (a < lim) lim = a;
        }
        return n + lim;
    }
    while (n < max_len) {
        uint32_t qi = qp - 1u - n;
        uint32_t si = sp - 1u - n;
        if (get_amb_bit(qa, qamb_off, qi) | get_amb_bit(sa, samb_off, si)) break;
        if (get_base_2bit(q2, qoff, qi) != get_base_2bit(s2, soff, si)) break;
        n++;
    }
    return n;
}

#endif /* BLASTN_FAST_SIMD_COMMON_H */
