#ifndef BLASTN_FAST_SIMD_KERNELS_H
#define BLASTN_FAST_SIMD_KERNELS_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t q_unit_flag; /* bit 31 = prev_stride_valid, bits 0..30 = q_unit */
    uint32_t q_pos;
} BlastnSeedEntry;

typedef struct {
    uint32_t q_unit;
    uint32_t subj_oid;
    uint32_t q_start;
    uint32_t q_end;
    uint32_t s_start;
    uint32_t s_end;
    int32_t  score;
    uint32_t _pad;
} BlastnRawHit;

typedef struct {
    const uint8_t         *q_2bit;
    const uint8_t         *q_amb;
    const uint64_t        *q_off_2bit;
    const uint32_t        *q_len;
    const int32_t         *q_ungap_cut;
    uint32_t               num_q_units;
    uint32_t               _pad0;

    const uint32_t        *bitset;
    const uint32_t        *offsets;
    const BlastnSeedEntry *entries;

    uint32_t               key_len;
    uint32_t               span;
    uint32_t               exact_word_size;
    uint32_t               scan_stride;
    uint32_t               template_mask;

    int32_t                reward;
    int32_t                penalty;
    int32_t                n_score;
    int32_t                x_drop_ungap;
    int32_t                _pad1;
} BlastnScanParams;

/* ISA levels: 0=scalar, 1=avx2, 2=avx512 */
int blastn_simd_active_isa(void);
const char *blastn_simd_isa_name(void);

uint32_t blastn_scan_subject_range(
    const BlastnScanParams *p,
    const uint8_t *s_2bit,
    const uint8_t *s_amb,
    uint32_t subj_oid,
    uint64_t s_off_2bit,
    uint32_t s_len,
    uint32_t s_begin,
    uint32_t s_end,
    BlastnRawHit *out_hits,
    uint32_t out_cap
);

/* Direct ISA entry points */
uint32_t blastn_scan_subject_range_scalar(
    const BlastnScanParams *p,
    const uint8_t *s_2bit,
    const uint8_t *s_amb,
    uint32_t subj_oid,
    uint64_t s_off_2bit,
    uint32_t s_len,
    uint32_t s_begin,
    uint32_t s_end,
    BlastnRawHit *out_hits,
    uint32_t out_cap
);

#if defined(__x86_64__) || defined(_M_X64)
uint32_t blastn_scan_subject_range_avx2(
    const BlastnScanParams *p,
    const uint8_t *s_2bit,
    const uint8_t *s_amb,
    uint32_t subj_oid,
    uint64_t s_off_2bit,
    uint32_t s_len,
    uint32_t s_begin,
    uint32_t s_end,
    BlastnRawHit *out_hits,
    uint32_t out_cap
);

uint32_t blastn_scan_subject_range_avx512(
    const BlastnScanParams *p,
    const uint8_t *s_2bit,
    const uint8_t *s_amb,
    uint32_t subj_oid,
    uint64_t s_off_2bit,
    uint32_t s_len,
    uint32_t s_begin,
    uint32_t s_end,
    BlastnRawHit *out_hits,
    uint32_t out_cap
);
#endif

#ifdef __cplusplus
}
#endif

#endif /* BLASTN_FAST_SIMD_KERNELS_H */
