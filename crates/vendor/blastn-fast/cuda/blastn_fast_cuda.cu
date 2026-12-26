#include "../include/blastn_fast_cuda.h"

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define EXPORT __attribute__((visibility("default")))

#define BLASTN_S2_RING 512
#define BLASTN_S2_MASK 511
#define BLASTN_S2_MAX_BAND 500
#define NEG_INF (-1000000000)

struct BlastnCudaCtx {
    int device_id;
    cudaStream_t stream;

    /* GPU-resident subject database */
    uint8_t  *d_s_2bit;
    uint64_t  cap_s_2bit;
    uint8_t  *d_s_amb;
    uint64_t  cap_s_amb;
    uint64_t *d_s_off_2bit;
    uint32_t *d_s_len;
    uint32_t  cap_subjs;

    /* GPU-resident query batch */
    uint8_t  *d_q_2bit;
    uint64_t  cap_q_2bit;
    uint8_t  *d_q_amb;
    uint64_t  cap_q_amb;
    uint64_t *d_q_off_2bit;
    uint32_t *d_q_len;
    int32_t  *d_q_ungap_cut;
    uint32_t  cap_q_units;

    /* GPU-resident CSR lookup table */
    uint32_t            *d_bitset;
    uint32_t             cap_bitset;
    uint32_t            *d_offsets;
    uint32_t             cap_offsets;
    BlastnCudaSeedEntry *d_entries;
    uint32_t             cap_entries;

    /* Scratch buffers for tiles, hits, and Stage 2 gapped tasks */
    BlastnCudaTile    *d_tiles;
    uint32_t           cap_tiles;
    BlastnCudaRawHit  *d_hits;
    uint32_t           cap_hits;
    uint32_t          *d_hit_count;

    BlastnCudaGapTask *d_gap_tasks;
    int32_t           *d_gap_scores;
    uint32_t           cap_gap_tasks;
};

template <typename T>
static int ensure_dev_buf(T **ptr, uint64_t *cap, uint64_t need) {
    if (need == 0) need = 1;
    if (*cap >= need && *ptr != nullptr) return 0;
    if (*ptr != nullptr) {
        cudaFree(*ptr);
        *ptr = nullptr;
        *cap = 0;
    }
    uint64_t alloc = need;
    if (alloc < 256) alloc = 256;
    cudaError_t err = cudaMalloc((void **)ptr, alloc * sizeof(T));
    if (err != cudaSuccess) {
        *ptr = nullptr;
        *cap = 0;
        return -1;
    }
    *cap = alloc;
    return 0;
}

template <typename T>
static int ensure_dev_buf32(T **ptr, uint32_t *cap, uint32_t need) {
    uint64_t c64 = *cap;
    int rc = ensure_dev_buf(ptr, &c64, (uint64_t)need);
    *cap = (uint32_t)c64;
    return rc;
}

/* ==================== Device 2-Bit Helpers (Bit-Exact with CPU C11) ==================== */

__device__ __forceinline__ uint32_t dev_load_be32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8)  |  (uint32_t)p[3];
}

__device__ __forceinline__ uint64_t dev_load_be64(const uint8_t *p) {
    uint32_t hi = dev_load_be32(p);
    uint32_t lo = dev_load_be32(p + 4);
    return ((uint64_t)hi << 32) | (uint64_t)lo;
}

__device__ __forceinline__ uint64_t dev_load_32bases(
    const uint8_t * __restrict__ buf, uint64_t off_2bit, uint32_t pos
) {
    const uint8_t *p = buf + off_2bit + (pos >> 2);
    uint64_t w = dev_load_be64(p);
    uint32_t sh = (pos & 3u) * 2u;
    if (sh != 0) {
        w = (w << sh) | ((uint64_t)p[8] >> (8u - sh));
    }
    return w;
}

__device__ __forceinline__ uint32_t dev_load_32amb(
    const uint8_t * __restrict__ amb, uint64_t off_amb, uint32_t pos
) {
    const uint8_t *p = amb + off_amb + (pos >> 3);
    uint32_t w = dev_load_be32(p);
    uint32_t sh = pos & 7u;
    if (sh != 0) {
        w = (w << sh) | ((uint32_t)p[4] >> (8u - sh));
    }
    return w;
}

__device__ __forceinline__ uint8_t dev_get_base(
    const uint8_t * __restrict__ buf, uint64_t off_2bit, uint32_t pos
) {
    return (buf[off_2bit + (pos >> 2)] >> (6u - 2u * (pos & 3u))) & 3u;
}

__device__ __forceinline__ uint8_t dev_get_amb(
    const uint8_t * __restrict__ amb, uint64_t off_amb, uint32_t pos
) {
    return (amb[off_amb + (pos >> 3)] >> (7u - (pos & 7u))) & 1u;
}

__device__ __forceinline__ uint8_t dev_get_packed_nt(
    const uint8_t * __restrict__ buf,
    const uint8_t * __restrict__ amb,
    uint64_t off_2bit,
    uint32_t pos
) {
    if (dev_get_amb(amb, off_2bit >> 1, pos)) return 4u;
    return dev_get_base(buf, off_2bit, pos);
}

__device__ __forceinline__ uint32_t dev_exact_right(
    const uint8_t *q2, const uint8_t *qa, uint64_t qoff, uint32_t qp,
    const uint8_t *s2, const uint8_t *sa, uint64_t soff, uint32_t sp,
    uint32_t max_len
) {
    uint64_t qamb_off = qoff >> 1;
    uint64_t samb_off = soff >> 1;
    uint32_t n = 0;
    while (n + 32u <= max_len) {
        uint64_t qv = dev_load_32bases(q2, qoff, qp + n);
        uint64_t sv = dev_load_32bases(s2, soff, sp + n);
        uint32_t amb = dev_load_32amb(qa, qamb_off, qp + n) | dev_load_32amb(sa, samb_off, sp + n);
        uint64_t diff = qv ^ sv;
        if (diff == 0 && amb == 0) {
            n += 32u;
            continue;
        }
        uint32_t lim = 32u;
        if (diff != 0) {
            uint32_t d = (uint32_t)(__clzll((long long)diff) >> 1);
            if (d < lim) lim = d;
        }
        if (amb != 0) {
            uint32_t a = (uint32_t)__clz((int)amb);
            if (a < lim) lim = a;
        }
        return n + lim;
    }
    if (n < max_len) {
        uint32_t rem = max_len - n;
        uint64_t qv = dev_load_32bases(q2, qoff, qp + n);
        uint64_t sv = dev_load_32bases(s2, soff, sp + n);
        uint32_t amb = dev_load_32amb(qa, qamb_off, qp + n) | dev_load_32amb(sa, samb_off, sp + n);
        uint64_t diff = qv ^ sv;
        uint32_t lim = rem;
        if (diff != 0) {
            uint32_t d = (uint32_t)(__clzll((long long)diff) >> 1);
            if (d < lim) lim = d;
        }
        if (amb != 0) {
            uint32_t a = (uint32_t)__clz((int)amb);
            if (a < lim) lim = a;
        }
        return n + lim;
    }
    return n;
}

__device__ __forceinline__ uint32_t dev_exact_left(
    const uint8_t *q2, const uint8_t *qa, uint64_t qoff, uint32_t qp,
    const uint8_t *s2, const uint8_t *sa, uint64_t soff, uint32_t sp,
    uint32_t max_len
) {
    uint64_t qamb_off = qoff >> 1;
    uint64_t samb_off = soff >> 1;
    uint32_t n = 0;
    while (n + 32u <= max_len) {
        uint64_t qv = dev_load_32bases(q2, qoff, qp - n - 32u);
        uint64_t sv = dev_load_32bases(s2, soff, sp - n - 32u);
        uint32_t amb = dev_load_32amb(qa, qamb_off, qp - n - 32u) | dev_load_32amb(sa, samb_off, sp - n - 32u);
        uint64_t diff = qv ^ sv;
        if (diff == 0 && amb == 0) {
            n += 32u;
            continue;
        }
        uint32_t lim = 32u;
        if (diff != 0) {
            uint32_t d = (uint32_t)((__ffsll((long long)diff) - 1) >> 1);
            if (d < lim) lim = d;
        }
        if (amb != 0) {
            uint32_t a = (uint32_t)(__ffs((int)amb) - 1);
            if (a < lim) lim = a;
        }
        return n + lim;
    }
    while (n < max_len) {
        uint32_t qi = qp - 1u - n;
        uint32_t si = sp - 1u - n;
        if (dev_get_amb(qa, qamb_off, qi) | dev_get_amb(sa, samb_off, si)) break;
        if (dev_get_base(q2, qoff, qi) != dev_get_base(s2, soff, si)) break;
        n++;
    }
    return n;
}

__device__ __forceinline__ int32_t dev_ungapped_right(
    const uint8_t *q2, const uint8_t *qa, uint64_t qoff, uint32_t qp, uint32_t qlen,
    const uint8_t *s2, const uint8_t *sa, uint64_t soff, uint32_t sp, uint32_t slen,
    int32_t reward, int32_t penalty, int32_t n_score, int32_t xdrop,
    uint32_t *out_len
) {
    uint64_t qamb_off = qoff >> 1;
    uint64_t samb_off = soff >> 1;
    uint32_t max_len = (qlen - qp < slen - sp) ? (qlen - qp) : (slen - sp);
    int32_t score = 0;
    int32_t best = 0;
    uint32_t best_len = 0;
    uint32_t n = 0;

    while (n + 32u <= max_len) {
        uint64_t qv = dev_load_32bases(q2, qoff, qp + n);
        uint64_t sv = dev_load_32bases(s2, soff, sp + n);
        uint32_t amb = dev_load_32amb(qa, qamb_off, qp + n) | dev_load_32amb(sa, samb_off, sp + n);
        uint64_t diff = qv ^ sv;
        if (diff == 0 && amb == 0) {
            score += 32 * reward;
            n += 32u;
            if (score > best) {
                best = score;
                best_len = n;
            }
            continue;
        }
        for (uint32_t k = 0; k < 32u; k++) {
            uint32_t a = (amb >> (31u - k)) & 1u;
            uint32_t d = (uint32_t)((diff >> (62u - 2u * k)) & 3u);
            score += a ? n_score : (d == 0 ? reward : penalty);
            n++;
            if (score > best) {
                best = score;
                best_len = n;
            } else if (best - score > xdrop) {
                *out_len = best_len;
                return best;
            }
        }
    }

    while (n < max_len) {
        uint32_t qi = qp + n;
        uint32_t si = sp + n;
        uint32_t a = dev_get_amb(qa, qamb_off, qi) | dev_get_amb(sa, samb_off, si);
        int32_t sc = a ? n_score
                       : (dev_get_base(q2, qoff, qi) == dev_get_base(s2, soff, si) ? reward : penalty);
        score += sc;
        n++;
        if (score > best) {
            best = score;
            best_len = n;
        } else if (best - score > xdrop) {
            break;
        }
    }
    *out_len = best_len;
    return best;
}

__device__ __forceinline__ int32_t dev_ungapped_left(
    const uint8_t *q2, const uint8_t *qa, uint64_t qoff, uint32_t qp,
    const uint8_t *s2, const uint8_t *sa, uint64_t soff, uint32_t sp,
    int32_t reward, int32_t penalty, int32_t n_score, int32_t xdrop,
    uint32_t *out_len
) {
    uint64_t qamb_off = qoff >> 1;
    uint64_t samb_off = soff >> 1;
    uint32_t max_len = (qp < sp) ? qp : sp;
    int32_t score = 0;
    int32_t best = 0;
    uint32_t best_len = 0;
    uint32_t n = 0;

    while (n + 32u <= max_len) {
        uint32_t qb = qp - n - 32u;
        uint32_t sb = sp - n - 32u;
        uint64_t qv = dev_load_32bases(q2, qoff, qb);
        uint64_t sv = dev_load_32bases(s2, soff, sb);
        uint32_t amb = dev_load_32amb(qa, qamb_off, qb) | dev_load_32amb(sa, samb_off, sb);
        uint64_t diff = qv ^ sv;
        if (diff == 0 && amb == 0) {
            score += 32 * reward;
            n += 32u;
            if (score > best) {
                best = score;
                best_len = n;
            }
            continue;
        }
        for (uint32_t k = 0; k < 32u; k++) {
            uint32_t a = (amb >> k) & 1u;
            uint32_t d = (uint32_t)((diff >> (2u * k)) & 3u);
            score += a ? n_score : (d == 0 ? reward : penalty);
            n++;
            if (score > best) {
                best = score;
                best_len = n;
            } else if (best - score > xdrop) {
                *out_len = best_len;
                return best;
            }
        }
    }

    while (n < max_len) {
        uint32_t qi = qp - 1u - n;
        uint32_t si = sp - 1u - n;
        uint32_t a = dev_get_amb(qa, qamb_off, qi) | dev_get_amb(sa, samb_off, si);
        int32_t sc = a ? n_score
                       : (dev_get_base(q2, qoff, qi) == dev_get_base(s2, soff, si) ? reward : penalty);
        score += sc;
        n++;
        if (score > best) {
            best = score;
            best_len = n;
        } else if (best - score > xdrop) {
            break;
        }
    }
    *out_len = best_len;
    return best;
}

/* ==================== Stage 1 Kernel: 2-Bit Lookup + Ungapped X-Drop ==================== */

__global__ void blastn_scan_tiles_kernel(
    const uint8_t * __restrict__ s_2bit,
    const uint8_t * __restrict__ s_amb,
    const uint64_t * __restrict__ s_off_2bit,
    const uint32_t * __restrict__ s_len_arr,
    const uint8_t * __restrict__ q_2bit,
    const uint8_t * __restrict__ q_amb,
    const uint64_t * __restrict__ q_off_2bit,
    const uint32_t * __restrict__ q_len_arr,
    const int32_t * __restrict__ q_ungap_cut,
    const uint32_t * __restrict__ bitset,
    const uint32_t * __restrict__ offsets,
    const BlastnCudaSeedEntry * __restrict__ entries,
    const BlastnCudaTile * __restrict__ tiles,
    uint32_t num_tiles,
    BlastnCudaScanCfg cfg,
    BlastnCudaRawHit * __restrict__ out_hits,
    uint32_t out_cap,
    uint32_t * __restrict__ out_count
) {
    uint32_t tid_tile = blockIdx.x;
    if (tid_tile >= num_tiles) return;

    BlastnCudaTile tile = tiles[tid_tile];
    uint32_t subj_oid = tile.subj_oid;
    uint32_t s_len = s_len_arr[subj_oid];
    uint64_t s_off = s_off_2bit[subj_oid];
    uint64_t s_amb_off = s_off >> 1;

    uint32_t span = cfg.span;
    if (s_len < span) return;
    uint32_t max_pos = s_len - span + 1u;
    uint32_t s_end = (tile.s_end < max_pos) ? tile.s_end : max_pos;
    uint32_t s_begin = tile.s_begin;
    if (s_begin >= s_end) return;

    if (cfg.template_mask != 0) {
        uint32_t tmask = cfg.template_mask;
        uint32_t half = span >> 1;
        uint32_t pos_idx[16];
        uint32_t n_idx = 0;
        for (uint32_t k = 0; k < span; k++) {
            if ((tmask >> (span - 1u - k)) & 1u) {
                pos_idx[n_idx++] = k;
            }
        }
        uint32_t amb_mask_shifted = tmask << (32u - span);
        uint64_t tmask_2bit = 0;
        for (uint32_t k = 0; k < span; k++) {
            if ((tmask >> (span - 1u - k)) & 1u) {
                tmask_2bit |= (3ULL << (62u - 2u * k));
            }
        }

        for (uint32_t s_pos = s_begin + threadIdx.x; s_pos < s_end; s_pos += blockDim.x) {
            uint32_t amb32 = dev_load_32amb(s_amb, s_amb_off, s_pos);
            if (amb32 & amb_mask_shifted) continue;
            uint64_t w64 = dev_load_32bases(s_2bit, s_off, s_pos);
            uint32_t key = 0;
            for (uint32_t j = 0; j < n_idx; j++) {
                uint32_t shift = 62u - 2u * pos_idx[j];
                key = (key << 2) | (uint32_t)((w64 >> shift) & 3u);
            }
            if (!(bitset[key >> 5] & (1u << (key & 31u)))) continue;

            uint32_t beg = offsets[key];
            uint32_t end = offsets[key + 1u];
            for (uint32_t ei = beg; ei < end; ei++) {
                BlastnCudaSeedEntry e = entries[ei];
                uint32_t q_unit = e.q_unit_flag & 0x7FFFFFFFu;
                uint32_t prev_ok = e.q_unit_flag >> 31;
                uint32_t q_pos = e.q_pos;
                uint64_t q_off = q_off_2bit[q_unit];
                uint32_t q_len = q_len_arr[q_unit];
                if (prev_ok && s_pos > 0 && q_pos > 0) {
                    uint32_t pamb = (dev_load_32amb(s_amb, s_amb_off, s_pos - 1u) |
                                     dev_load_32amb(q_amb, q_off >> 1, q_pos - 1u)) & amb_mask_shifted;
                    if (pamb == 0) {
                        uint64_t pdiff = (dev_load_32bases(s_2bit, s_off, s_pos - 1u) ^
                                          dev_load_32bases(q_2bit, q_off, q_pos - 1u)) & tmask_2bit;
                        if (pdiff == 0) continue;
                    }
                }
                uint32_t qm = q_pos + half;
                uint32_t sm = s_pos + half;
                uint32_t r_len = 0, l_len = 0;
                int32_t r_sc = dev_ungapped_right(
                    q_2bit, q_amb, q_off, qm, q_len,
                    s_2bit, s_amb, s_off, sm, s_len,
                    cfg.reward, cfg.penalty, cfg.n_score, cfg.x_drop_ungap, &r_len);
                int32_t l_sc = dev_ungapped_left(
                    q_2bit, q_amb, q_off, qm,
                    s_2bit, s_amb, s_off, sm,
                    cfg.reward, cfg.penalty, cfg.n_score, cfg.x_drop_ungap, &l_len);
                int32_t total = l_sc + r_sc;
                if (total >= q_ungap_cut[q_unit]) {
                    uint32_t idx = atomicAdd(out_count, 1u);
                    if (idx < out_cap) {
                        out_hits[idx] = {q_unit, subj_oid, qm - l_len, qm + r_len, sm - l_len, sm + r_len, total, 0};
                    }
                }
            }
        }
        return;
    }

    /* Contiguous mode (megablast strided or blastn/short stride-1) */
    uint32_t key_len = cfg.key_len;
    uint32_t exact_w = cfg.exact_word_size;
    uint32_t stride = cfg.scan_stride;
    uint32_t amb_top_mask = (key_len == 32u) ? 0xFFFFFFFFu : (~0u << (32u - key_len));
    int32_t core_score = (int32_t)key_len * cfg.reward;

    uint32_t rem = s_begin % stride;
    uint32_t first_pos = (rem == 0u) ? s_begin : (s_begin + (stride - rem));
    uint32_t step = blockDim.x * stride;

    for (uint32_t s_pos = first_pos + threadIdx.x * stride; s_pos < s_end; s_pos += step) {
        uint32_t amb32 = dev_load_32amb(s_amb, s_amb_off, s_pos);
        if (amb32 & amb_top_mask) continue;

        uint32_t kmer;
        if ((s_pos & 3u) == 0u) {
            uint32_t w32 = dev_load_be32(s_2bit + s_off + (s_pos >> 2));
            kmer = w32 >> (32u - 2u * key_len);
        } else {
            uint64_t w64 = dev_load_32bases(s_2bit, s_off, s_pos);
            kmer = (uint32_t)(w64 >> (64u - 2u * key_len));
        }

        if (!(bitset[kmer >> 5] & (1u << (kmer & 31u)))) continue;

        uint32_t beg = offsets[kmer];
        uint32_t end = offsets[kmer + 1u];
        for (uint32_t ei = beg; ei < end; ei++) {
            BlastnCudaSeedEntry e = entries[ei];
            uint32_t q_unit = e.q_unit_flag & 0x7FFFFFFFu;
            uint32_t prev_ok = e.q_unit_flag >> 31;
            uint32_t q_pos = e.q_pos;
            uint64_t q_off = q_off_2bit[q_unit];
            uint32_t q_len = q_len_arr[q_unit];

            if (exact_w > key_len) {
                uint32_t need = exact_w - key_len;
                uint32_t max_l = (q_pos < s_pos) ? q_pos : s_pos;
                if (max_l > need) max_l = need;
                uint32_t l_ext = dev_exact_left(
                    q_2bit, q_amb, q_off, q_pos,
                    s_2bit, s_amb, s_off, s_pos, max_l);
                if (prev_ok && l_ext >= stride) continue;
                if (l_ext < need) {
                    uint32_t qr = q_len - (q_pos + key_len);
                    uint32_t sr = s_len - (s_pos + key_len);
                    uint32_t max_r = (qr < sr) ? qr : sr;
                    uint32_t rem_need = need - l_ext;
                    if (max_r < rem_need) continue;
                    uint32_t r_ext = dev_exact_right(
                        q_2bit, q_amb, q_off, q_pos + key_len,
                        s_2bit, s_amb, s_off, s_pos + key_len, rem_need);
                    if (r_ext < rem_need) continue;
                }
            } else if (prev_ok && s_pos > 0 && q_pos > 0) {
                if (!(dev_get_amb(s_amb, s_amb_off, s_pos - 1u) |
                      dev_get_amb(q_amb, q_off >> 1, q_pos - 1u)) &&
                    dev_get_base(s_2bit, s_off, s_pos - 1u) ==
                        dev_get_base(q_2bit, q_off, q_pos - 1u)) {
                    continue;
                }
            }

            uint32_t r_len = 0, l_len = 0;
            int32_t r_sc = dev_ungapped_right(
                q_2bit, q_amb, q_off, q_pos + key_len, q_len,
                s_2bit, s_amb, s_off, s_pos + key_len, s_len,
                cfg.reward, cfg.penalty, cfg.n_score, cfg.x_drop_ungap, &r_len);
            int32_t l_sc = dev_ungapped_left(
                q_2bit, q_amb, q_off, q_pos,
                s_2bit, s_amb, s_off, s_pos,
                cfg.reward, cfg.penalty, cfg.n_score, cfg.x_drop_ungap, &l_len);

            int32_t total = l_sc + core_score + r_sc;
            if (total >= q_ungap_cut[q_unit]) {
                uint32_t idx = atomicAdd(out_count, 1u);
                if (idx < out_cap) {
                    out_hits[idx] = {
                        q_unit,
                        subj_oid,
                        q_pos - l_len,
                        q_pos + key_len + r_len,
                        s_pos - l_len,
                        s_pos + key_len + r_len,
                        total,
                        0
                    };
                }
            }
        }
    }
}

/* ==================== Stage 2 Kernel: Exact Active-Band Gapped X-Drop ==================== */

__device__ __forceinline__ int32_t dev_sub_score(uint8_t qb, uint8_t sb, const BlastnCudaGapCfg &cfg) {
    if (qb >= 4u || sb >= 4u) return cfg.n_score2;
    return (qb == sb) ? cfg.reward2 : cfg.penalty2;
}

__device__ int32_t dev_gapped_extend_one_side(
    const uint8_t *q2, const uint8_t *qa, uint64_t qoff, uint32_t qlen,
    const uint8_t *s2, const uint8_t *sa, uint64_t soff, uint32_t slen,
    uint32_t q_anchor, uint32_t s_anchor,
    bool reverse,
    const BlastnCudaGapCfg &cfg
) {
    uint32_t ql = reverse ? q_anchor : (qlen - q_anchor);
    uint32_t sl = reverse ? s_anchor : (slen - s_anchor);
    if (ql == 0 || sl == 0) return 0;

    int32_t go = cfg.gapopen2;
    int32_t ge = cfg.gapextend2;
    int32_t goe = go + ge;
    int32_t xdrop2 = cfg.xdrop2;

    int32_t buf_m[BLASTN_S2_RING];
    int32_t buf_f[BLASTN_S2_RING];

    uint32_t init_max_j = (ge > 0) ? (uint32_t)((xdrop2 - go > 0 ? (xdrop2 - go) : 0) / ge) : BLASTN_S2_MAX_BAND;
    if (init_max_j > sl) init_max_j = sl;
    if (init_max_j > BLASTN_S2_MAX_BAND) init_max_j = BLASTN_S2_MAX_BAND;

    buf_m[0] = 0;
    buf_f[0] = NEG_INF;
    uint32_t j_lo = 0;
    uint32_t j_hi = 0;
    for (uint32_t j = 1; j <= init_max_j; j++) {
        int32_t sc = -(go + (int32_t)j * ge);
        if (sc < -xdrop2) break;
        buf_m[j & BLASTN_S2_MASK] = sc;
        buf_f[j & BLASTN_S2_MASK] = NEG_INF;
        j_hi = j;
    }

    int32_t best_score = 0;

    for (uint32_t i = 1; i <= ql; i++) {
        uint8_t qb = reverse
            ? dev_get_packed_nt(q2, qa, qoff, q_anchor - i)
            : dev_get_packed_nt(q2, qa, qoff, q_anchor + i - 1u);

        uint32_t next_lo = 0xFFFFFFFFu;
        uint32_t next_hi = 0;
        uint32_t row_end = (j_hi + 1u < sl) ? (j_hi + 1u) : sl;

        int32_t prev_m_diag = NEG_INF;
        int32_t cur_e = NEG_INF;

        uint32_t start_j;
        if (j_lo == 0) {
            int32_t m0_prev = buf_m[0];
            int32_t f0_prev = buf_f[0];
            prev_m_diag = m0_prev;
            int32_t f0 = (m0_prev - goe > f0_prev - ge) ? (m0_prev - goe) : (f0_prev - ge);
            buf_f[0] = (f0 >= best_score - xdrop2) ? f0 : NEG_INF;
            buf_m[0] = buf_f[0];
            if (buf_m[0] != NEG_INF) {
                int32_t e0 = buf_m[0] - goe;
                cur_e = (e0 >= best_score - xdrop2) ? e0 : NEG_INF;
                next_lo = 0;
                next_hi = 0;
            }
            start_j = 1u;
        } else {
            start_j = j_lo;
        }

        uint32_t j = start_j;
        while (j <= row_end) {
            if (next_lo != 0xFFFFFFFFu && j - next_lo > BLASTN_S2_MAX_BAND) break;
            uint8_t sb = reverse
                ? dev_get_packed_nt(s2, sa, soff, s_anchor - j)
                : dev_get_packed_nt(s2, sa, soff, s_anchor + j - 1u);
            uint32_t idx = j & BLASTN_S2_MASK;
            int32_t m_up = (j <= j_hi) ? buf_m[idx] : NEG_INF;
            int32_t f_up = (j <= j_hi) ? buf_f[idx] : NEG_INF;

            int32_t f_cur = (m_up - goe > f_up - ge) ? (m_up - goe) : (f_up - ge);
            int32_t diag = prev_m_diag + dev_sub_score(qb, sb, cfg);
            int32_t m_cur = diag;
            if (cur_e > m_cur) m_cur = cur_e;
            if (f_cur > m_cur) m_cur = f_cur;
            if (m_cur < best_score - xdrop2) m_cur = NEG_INF;

            prev_m_diag = m_up;
            buf_m[idx] = m_cur;
            buf_f[idx] = (f_cur >= best_score - xdrop2) ? f_cur : NEG_INF;

            if (m_cur > best_score) best_score = m_cur;
            if (m_cur != NEG_INF) {
                if (next_lo == 0xFFFFFFFFu) next_lo = j;
                next_hi = j;
            }

            int32_t e_open = m_cur - goe;
            int32_t e_ext = cur_e - ge;
            cur_e = (e_open > e_ext) ? e_open : e_ext;
            if (cur_e < best_score - xdrop2) cur_e = NEG_INF;
            j++;
        }

        while (j <= sl && cur_e != NEG_INF && (next_lo == 0xFFFFFFFFu || j - next_lo <= BLASTN_S2_MAX_BAND)) {
            uint32_t idx = j & BLASTN_S2_MASK;
            buf_m[idx] = cur_e;
            buf_f[idx] = NEG_INF;
            if (next_lo == 0xFFFFFFFFu) next_lo = j;
            next_hi = j;
            cur_e -= ge;
            if (cur_e < best_score - xdrop2) break;
            j++;
        }

        if (next_lo == 0xFFFFFFFFu) break;
        j_lo = next_lo;
        j_hi = next_hi;
    }

    return best_score;
}

__global__ void blastn_gapped_score_kernel(
    const uint8_t * __restrict__ s_2bit,
    const uint8_t * __restrict__ s_amb,
    const uint64_t * __restrict__ s_off_2bit,
    const uint32_t * __restrict__ s_len_arr,
    const uint8_t * __restrict__ q_2bit,
    const uint8_t * __restrict__ q_amb,
    const uint64_t * __restrict__ q_off_2bit,
    const uint32_t * __restrict__ q_len_arr,
    const BlastnCudaGapTask * __restrict__ tasks,
    uint32_t num_tasks,
    BlastnCudaGapCfg cfg,
    int32_t * __restrict__ out_scores
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_tasks) return;
    BlastnCudaGapTask t = tasks[tid];
    uint64_t qoff = q_off_2bit[t.q_unit];
    uint32_t qlen = q_len_arr[t.q_unit];
    uint64_t soff = s_off_2bit[t.subj_oid];
    uint32_t slen = s_len_arr[t.subj_oid];

    int32_t sc_l = dev_gapped_extend_one_side(
        q_2bit, q_amb, qoff, qlen, s_2bit, s_amb, soff, slen, t.q_anchor, t.s_anchor, true, cfg);
    int32_t sc_r = dev_gapped_extend_one_side(
        q_2bit, q_amb, qoff, qlen, s_2bit, s_amb, soff, slen, t.q_anchor, t.s_anchor, false, cfg);
    out_scores[tid] = (sc_l + sc_r) / cfg.scale;
}

/* ==================== Exported C ABI ==================== */

extern "C" {

EXPORT int blastn_cuda_abi_version(void) {
    return BLASTN_CUDA_ABI_VERSION;
}

EXPORT int blastn_cuda_device_count(void) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) return 0;
    return count;
}

EXPORT int blastn_cuda_device_info(
    int device_id,
    char *name_out,
    int name_cap,
    int *cc_major,
    int *cc_minor,
    uint64_t *vram_bytes
) {
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) return -1;
    if (name_out && name_cap > 0) {
        snprintf(name_out, (size_t)name_cap, "%s", prop.name);
    }
    if (cc_major) *cc_major = prop.major;
    if (cc_minor) *cc_minor = prop.minor;
    if (vram_bytes) *vram_bytes = (uint64_t)prop.totalGlobalMem;
    return 0;
}

EXPORT void *blastn_cuda_create(int device_id) {
    if (cudaSetDevice(device_id) != cudaSuccess) return nullptr;
    BlastnCudaCtx *c = (BlastnCudaCtx *)calloc(1, sizeof(BlastnCudaCtx));
    if (!c) return nullptr;
    c->device_id = device_id;
    if (cudaStreamCreate(&c->stream) != cudaSuccess) {
        free(c);
        return nullptr;
    }
    if (cudaMalloc(&c->d_hit_count, sizeof(uint32_t)) != cudaSuccess) {
        cudaStreamDestroy(c->stream);
        free(c);
        return nullptr;
    }
    return (void *)c;
}

EXPORT void blastn_cuda_destroy(void *ctx) {
    if (!ctx) return;
    BlastnCudaCtx *c = (BlastnCudaCtx *)ctx;
    cudaSetDevice(c->device_id);
    if (c->d_s_2bit) cudaFree(c->d_s_2bit);
    if (c->d_s_amb) cudaFree(c->d_s_amb);
    if (c->d_s_off_2bit) cudaFree(c->d_s_off_2bit);
    if (c->d_s_len) cudaFree(c->d_s_len);
    if (c->d_q_2bit) cudaFree(c->d_q_2bit);
    if (c->d_q_amb) cudaFree(c->d_q_amb);
    if (c->d_q_off_2bit) cudaFree(c->d_q_off_2bit);
    if (c->d_q_len) cudaFree(c->d_q_len);
    if (c->d_q_ungap_cut) cudaFree(c->d_q_ungap_cut);
    if (c->d_bitset) cudaFree(c->d_bitset);
    if (c->d_offsets) cudaFree(c->d_offsets);
    if (c->d_entries) cudaFree(c->d_entries);
    if (c->d_tiles) cudaFree(c->d_tiles);
    if (c->d_hits) cudaFree(c->d_hits);
    if (c->d_hit_count) cudaFree(c->d_hit_count);
    if (c->d_gap_tasks) cudaFree(c->d_gap_tasks);
    if (c->d_gap_scores) cudaFree(c->d_gap_scores);
    if (c->stream) cudaStreamDestroy(c->stream);
    free(c);
}

EXPORT int blastn_cuda_upload_subjects(
    void *ctx,
    const uint8_t *s_2bit,
    uint64_t s_2bit_len,
    const uint8_t *s_amb,
    uint64_t s_amb_len,
    const uint64_t *s_off_2bit,
    const uint32_t *s_len,
    uint32_t num_subjs
) {
    BlastnCudaCtx *c = (BlastnCudaCtx *)ctx;
    if (cudaSetDevice(c->device_id) != cudaSuccess) return -1;
    if (ensure_dev_buf(&c->d_s_2bit, &c->cap_s_2bit, s_2bit_len) != 0) return -2;
    if (ensure_dev_buf(&c->d_s_amb, &c->cap_s_amb, s_amb_len) != 0) return -3;
    uint32_t cap_o = c->cap_subjs;
    if (ensure_dev_buf32(&c->d_s_off_2bit, &cap_o, num_subjs) != 0) return -4;
    uint32_t cap_l = c->cap_subjs;
    if (ensure_dev_buf32(&c->d_s_len, &cap_l, num_subjs) != 0) return -5;
    c->cap_subjs = (cap_o < cap_l) ? cap_o : cap_l;

    if (s_2bit_len > 0 &&
        cudaMemcpyAsync(c->d_s_2bit, s_2bit, s_2bit_len, cudaMemcpyHostToDevice, c->stream) != cudaSuccess)
        return -6;
    if (s_amb_len > 0 &&
        cudaMemcpyAsync(c->d_s_amb, s_amb, s_amb_len, cudaMemcpyHostToDevice, c->stream) != cudaSuccess)
        return -7;
    if (num_subjs > 0) {
        if (cudaMemcpyAsync(c->d_s_off_2bit, s_off_2bit, (size_t)num_subjs * sizeof(uint64_t), cudaMemcpyHostToDevice, c->stream) != cudaSuccess)
            return -8;
        if (cudaMemcpyAsync(c->d_s_len, s_len, (size_t)num_subjs * sizeof(uint32_t), cudaMemcpyHostToDevice, c->stream) != cudaSuccess)
            return -9;
    }
    return (cudaStreamSynchronize(c->stream) == cudaSuccess) ? 0 : -10;
}

EXPORT int blastn_cuda_upload_queries(
    void *ctx,
    const uint8_t *q_2bit,
    uint64_t q_2bit_len,
    const uint8_t *q_amb,
    uint64_t q_amb_len,
    const uint64_t *q_off_2bit,
    const uint32_t *q_len,
    const int32_t *q_ungap_cut,
    uint32_t num_q_units
) {
    BlastnCudaCtx *c = (BlastnCudaCtx *)ctx;
    if (cudaSetDevice(c->device_id) != cudaSuccess) return -1;
    if (ensure_dev_buf(&c->d_q_2bit, &c->cap_q_2bit, q_2bit_len) != 0) return -2;
    if (ensure_dev_buf(&c->d_q_amb, &c->cap_q_amb, q_amb_len) != 0) return -3;
    uint32_t c1 = c->cap_q_units, c2 = c->cap_q_units, c3 = c->cap_q_units;
    if (ensure_dev_buf32(&c->d_q_off_2bit, &c1, num_q_units) != 0) return -4;
    if (ensure_dev_buf32(&c->d_q_len, &c2, num_q_units) != 0) return -5;
    if (ensure_dev_buf32(&c->d_q_ungap_cut, &c3, num_q_units) != 0) return -6;
    uint32_t cmin = c1 < c2 ? c1 : c2;
    c->cap_q_units = cmin < c3 ? cmin : c3;

    if (q_2bit_len > 0 &&
        cudaMemcpyAsync(c->d_q_2bit, q_2bit, q_2bit_len, cudaMemcpyHostToDevice, c->stream) != cudaSuccess)
        return -7;
    if (q_amb_len > 0 &&
        cudaMemcpyAsync(c->d_q_amb, q_amb, q_amb_len, cudaMemcpyHostToDevice, c->stream) != cudaSuccess)
        return -8;
    if (num_q_units > 0) {
        if (cudaMemcpyAsync(c->d_q_off_2bit, q_off_2bit, (size_t)num_q_units * sizeof(uint64_t), cudaMemcpyHostToDevice, c->stream) != cudaSuccess)
            return -9;
        if (cudaMemcpyAsync(c->d_q_len, q_len, (size_t)num_q_units * sizeof(uint32_t), cudaMemcpyHostToDevice, c->stream) != cudaSuccess)
            return -10;
        if (cudaMemcpyAsync(c->d_q_ungap_cut, q_ungap_cut, (size_t)num_q_units * sizeof(int32_t), cudaMemcpyHostToDevice, c->stream) != cudaSuccess)
            return -11;
    }
    return (cudaStreamSynchronize(c->stream) == cudaSuccess) ? 0 : -12;
}

EXPORT int blastn_cuda_upload_lookup(
    void *ctx,
    const uint32_t *bitset,
    uint32_t bitset_words,
    const uint32_t *offsets,
    uint32_t offsets_len,
    const BlastnCudaSeedEntry *entries,
    uint32_t entries_len
) {
    BlastnCudaCtx *c = (BlastnCudaCtx *)ctx;
    if (cudaSetDevice(c->device_id) != cudaSuccess) return -1;
    if (ensure_dev_buf32(&c->d_bitset, &c->cap_bitset, bitset_words) != 0) return -2;
    if (ensure_dev_buf32(&c->d_offsets, &c->cap_offsets, offsets_len) != 0) return -3;
    if (ensure_dev_buf32(&c->d_entries, &c->cap_entries, entries_len) != 0) return -4;

    if (bitset_words > 0 &&
        cudaMemcpyAsync(c->d_bitset, bitset, (size_t)bitset_words * sizeof(uint32_t), cudaMemcpyHostToDevice, c->stream) != cudaSuccess)
        return -5;
    if (offsets_len > 0 &&
        cudaMemcpyAsync(c->d_offsets, offsets, (size_t)offsets_len * sizeof(uint32_t), cudaMemcpyHostToDevice, c->stream) != cudaSuccess)
        return -6;
    if (entries_len > 0 &&
        cudaMemcpyAsync(c->d_entries, entries, (size_t)entries_len * sizeof(BlastnCudaSeedEntry), cudaMemcpyHostToDevice, c->stream) != cudaSuccess)
        return -7;
    return (cudaStreamSynchronize(c->stream) == cudaSuccess) ? 0 : -8;
}

EXPORT int blastn_cuda_scan_tiles(
    void *ctx,
    const BlastnCudaTile *tiles,
    uint32_t num_tiles,
    const BlastnCudaScanCfg *cfg,
    BlastnCudaRawHit *out_hits,
    uint32_t out_cap,
    uint32_t *out_count
) {
    BlastnCudaCtx *c = (BlastnCudaCtx *)ctx;
    if (cudaSetDevice(c->device_id) != cudaSuccess) return -1;
    if (num_tiles == 0) {
        *out_count = 0;
        return 0;
    }
    if (ensure_dev_buf32(&c->d_tiles, &c->cap_tiles, num_tiles) != 0) return -2;
    if (ensure_dev_buf32(&c->d_hits, &c->cap_hits, out_cap) != 0) return -3;

    if (cudaMemcpyAsync(c->d_tiles, tiles, (size_t)num_tiles * sizeof(BlastnCudaTile), cudaMemcpyHostToDevice, c->stream) != cudaSuccess)
        return -4;
    if (cudaMemsetAsync(c->d_hit_count, 0, sizeof(uint32_t), c->stream) != cudaSuccess)
        return -5;

    dim3 grid(num_tiles);
    dim3 block(256);
    blastn_scan_tiles_kernel<<<grid, block, 0, c->stream>>>(
        c->d_s_2bit, c->d_s_amb, c->d_s_off_2bit, c->d_s_len,
        c->d_q_2bit, c->d_q_amb, c->d_q_off_2bit, c->d_q_len, c->d_q_ungap_cut,
        c->d_bitset, c->d_offsets, c->d_entries,
        c->d_tiles, num_tiles, *cfg,
        c->d_hits, out_cap, c->d_hit_count
    );
    if (cudaGetLastError() != cudaSuccess) return -6;

    uint32_t host_count = 0;
    if (cudaMemcpyAsync(&host_count, c->d_hit_count, sizeof(uint32_t), cudaMemcpyDeviceToHost, c->stream) != cudaSuccess)
        return -7;
    if (cudaStreamSynchronize(c->stream) != cudaSuccess) return -8;

    *out_count = host_count;
    uint32_t copy_n = (host_count < out_cap) ? host_count : out_cap;
    if (copy_n > 0) {
        if (cudaMemcpyAsync(out_hits, c->d_hits, (size_t)copy_n * sizeof(BlastnCudaRawHit), cudaMemcpyDeviceToHost, c->stream) != cudaSuccess)
            return -9;
        if (cudaStreamSynchronize(c->stream) != cudaSuccess) return -10;
    }
    return 0;
}

EXPORT int blastn_cuda_gapped_score_batch(
    void *ctx,
    const BlastnCudaGapTask *tasks,
    uint32_t num_tasks,
    const BlastnCudaGapCfg *cfg,
    int32_t *out_scores
) {
    BlastnCudaCtx *c = (BlastnCudaCtx *)ctx;
    if (cudaSetDevice(c->device_id) != cudaSuccess) return -1;
    if (num_tasks == 0) return 0;

    uint32_t ct = c->cap_gap_tasks;
    if (ensure_dev_buf32(&c->d_gap_tasks, &ct, num_tasks) != 0) return -2;
    uint32_t cs = c->cap_gap_tasks;
    if (ensure_dev_buf32(&c->d_gap_scores, &cs, num_tasks) != 0) return -3;
    c->cap_gap_tasks = (ct < cs) ? ct : cs;

    if (cudaMemcpyAsync(c->d_gap_tasks, tasks, (size_t)num_tasks * sizeof(BlastnCudaGapTask), cudaMemcpyHostToDevice, c->stream) != cudaSuccess)
        return -4;

    uint32_t block = 128;
    uint32_t grid = (num_tasks + block - 1u) / block;
    blastn_gapped_score_kernel<<<grid, block, 0, c->stream>>>(
        c->d_s_2bit, c->d_s_amb, c->d_s_off_2bit, c->d_s_len,
        c->d_q_2bit, c->d_q_amb, c->d_q_off_2bit, c->d_q_len,
        c->d_gap_tasks, num_tasks, *cfg, c->d_gap_scores
    );
    if (cudaGetLastError() != cudaSuccess) return -5;

    if (cudaMemcpyAsync(out_scores, c->d_gap_scores, (size_t)num_tasks * sizeof(int32_t), cudaMemcpyDeviceToHost, c->stream) != cudaSuccess)
        return -6;
    return (cudaStreamSynchronize(c->stream) == cudaSuccess) ? 0 : -7;
}

} /* extern "C" */
