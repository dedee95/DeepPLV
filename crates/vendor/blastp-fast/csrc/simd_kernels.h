#ifndef BLASTP_FAST_SIMD_KERNELS_H
#define BLASTP_FAST_SIMD_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int32_t member;
    int32_t q_off;
    int32_t s_off;
    int32_t q_start;
    int32_t s_start;
    int32_t length;
    int32_t score;
} BpRawHit;

typedef struct {
    int32_t score;
    int32_t a_offset;
    int32_t b_offset;
} BpGapExt;

typedef struct {
    uint16_t count;
    uint16_t inline_qc[3];
} BpSmallCell;

typedef struct {
    const uint32_t* pv;
    const uint32_t* start;
    const uint16_t* entries_u16;
    const uint32_t* entries_u32;
    const BpSmallCell* smallbone; /* non-NULL when total <= 65535 (inline 3 entries/cell!) */
    const uint16_t* overflow_u16; /* overflow entries for cells with count > 3 */
    const uint16_t* member_of;
    const int32_t* qstart;
    const uint8_t* const* qseqs;
    const int32_t* qlens;
    const int32_t* x_dropoffs;
    const int32_t* cutoff_scores;
    const int8_t* matrix8;      /* 32x32 int8_t if non-NULL, else use matrix32 */
    const int32_t* matrix32;    /* 32x32 int32_t */
    int32_t word_length;
    int32_t charsize;
    uint32_t mask;
    int32_t window;
    int32_t diag_mask;
    int32_t diag_offset;
    int32_t use_u16;
} BpGroupView;

typedef void (*BpEmitHitFn)(void* ctx, BpRawHit hit);

/* Runtime dispatch queries */
int bp_simd_isa_id(void);
const char* bp_simd_isa_name(void);

/* Dispatched entry points */
void bp_two_hit_group_dispatch(
    const BpGroupView* g,
    const uint8_t* subject,
    int32_t slen,
    int32_t* diag,
    BpEmitHitFn emit,
    void* emit_ctx);

void bp_two_hit_group_d16_dispatch(
    const BpGroupView* g,
    const uint8_t* subject,
    int32_t slen,
    uint16_t* diag16,
    BpEmitHitFn emit,
    void* emit_ctx);

BpGapExt bp_semi_gapped_dispatch(
    const uint8_t* a, int32_t m,
    const uint8_t* b, int32_t n,
    int reverse_sequence,
    const int8_t* matrix8,
    const int32_t* matrix32,
    int32_t gap_open, int32_t gap_extend, int32_t x_dropoff,
    int32_t* dp_best, int32_t* dp_gap);

BpGapExt bp_restricted_gapped_dispatch(
    const uint8_t* a, int32_t m,
    const uint8_t* b, int32_t n,
    int reverse_sequence,
    const int8_t* matrix8,
    const int32_t* matrix32,
    int32_t gap_open, int32_t gap_extend, int32_t x_dropoff,
    int32_t* dp_best, int32_t* dp_gap);

BpGapExt bp_align_ex_dispatch(
    const uint8_t* a, int32_t m,
    const uint8_t* b, int32_t n,
    int reverse_sequence,
    const int8_t* matrix8,
    const int32_t* matrix32,
    int32_t gap_open, int32_t gap_extend, int32_t x_dropoff,
    int32_t* dp_best, int32_t* dp_gap,
    uint8_t** tb_cells_ptr, size_t* tb_cells_len, size_t* tb_cells_cap,
    size_t* tb_row_starts, int32_t* tb_row_first_b, size_t* tb_nrows_out,
    uint8_t* (*grow_tb)(void* ctx, size_t need_cap), void* grow_ctx);

#define BP_DECL_BACKEND(sfx)                                                                   \
    void bp_two_hit_group_##sfx(                                                               \
        const BpGroupView* g, const uint8_t* subject, int32_t slen, int32_t* diag,             \
        BpEmitHitFn emit, void* emit_ctx);                                                     \
    void bp_two_hit_group_d16_##sfx(                                                           \
        const BpGroupView* g, const uint8_t* subject, int32_t slen, uint16_t* diag16,          \
        BpEmitHitFn emit, void* emit_ctx);                                                     \
    BpGapExt bp_semi_gapped_##sfx(                                                             \
        const uint8_t* a, int32_t m, const uint8_t* b, int32_t n, int reverse_sequence,        \
        const int8_t* matrix8, const int32_t* matrix32,                                        \
        int32_t gap_open, int32_t gap_extend, int32_t x_dropoff,                               \
        int32_t* dp_best, int32_t* dp_gap);                                                    \
    BpGapExt bp_restricted_gapped_##sfx(                                                       \
        const uint8_t* a, int32_t m, const uint8_t* b, int32_t n, int reverse_sequence,        \
        const int8_t* matrix8, const int32_t* matrix32,                                        \
        int32_t gap_open, int32_t gap_extend, int32_t x_dropoff,                               \
        int32_t* dp_best, int32_t* dp_gap);                                                    \
    BpGapExt bp_align_ex_##sfx(                                                                \
        const uint8_t* a, int32_t m, const uint8_t* b, int32_t n, int reverse_sequence,        \
        const int8_t* matrix8, const int32_t* matrix32,                                        \
        int32_t gap_open, int32_t gap_extend, int32_t x_dropoff,                               \
        int32_t* dp_best, int32_t* dp_gap,                                                     \
        uint8_t** tb_cells_ptr, size_t* tb_cells_len, size_t* tb_cells_cap,                    \
        size_t* tb_row_starts, int32_t* tb_row_first_b, size_t* tb_nrows_out,                  \
        uint8_t* (*grow_tb)(void* ctx, size_t need_cap), void* grow_ctx);

BP_DECL_BACKEND(scalar)
#if defined(__x86_64__)
BP_DECL_BACKEND(avx2)
BP_DECL_BACKEND(avx512)
#endif

#ifdef __cplusplus
}
#endif
#endif
