#include "simd_kernels.h"
#include <stdlib.h>
#include <string.h>

static int detect_isa_uncached(void) {
    const char* env = getenv("BLASTP_FAST_SIMD");
    if (env) {
        if (strcmp(env, "scalar") == 0) return 0;
#if defined(__x86_64__)
        if (strcmp(env, "avx2") == 0 && __builtin_cpu_supports("avx2")) return 1;
        if (strcmp(env, "avx512") == 0 &&
            __builtin_cpu_supports("avx512f") &&
            __builtin_cpu_supports("avx512bw") &&
            __builtin_cpu_supports("avx512vl")) return 2;
#endif
    }
#if defined(__x86_64__)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl")) {
        return 2;
    }
    if (__builtin_cpu_supports("avx2")) {
        return 1;
    }
#endif
    return 0;
}

static int g_isa = -1;

int bp_simd_isa_id(void) {
    int v = __atomic_load_n(&g_isa, __ATOMIC_ACQUIRE);
    if (v < 0) {
        v = detect_isa_uncached();
        __atomic_store_n(&g_isa, v, __ATOMIC_RELEASE);
    }
    return v;
}

const char* bp_simd_isa_name(void) {
    switch (bp_simd_isa_id()) {
        case 2: return "AVX-512";
        case 1: return "AVX2";
        default: return "scalar";
    }
}

void bp_two_hit_group_dispatch(
    const BpGroupView* g, const uint8_t* subject, int32_t slen, int32_t* diag,
    BpEmitHitFn emit, void* emit_ctx) {
    switch (bp_simd_isa_id()) {
#if defined(__x86_64__)
        case 2: bp_two_hit_group_avx512(g, subject, slen, diag, emit, emit_ctx); return;
        case 1: bp_two_hit_group_avx2(g, subject, slen, diag, emit, emit_ctx); return;
#endif
        default: bp_two_hit_group_scalar(g, subject, slen, diag, emit, emit_ctx); return;
    }
}

void bp_two_hit_group_d16_dispatch(
    const BpGroupView* g, const uint8_t* subject, int32_t slen, uint16_t* diag16,
    BpEmitHitFn emit, void* emit_ctx) {
    switch (bp_simd_isa_id()) {
#if defined(__x86_64__)
        case 2: bp_two_hit_group_d16_avx512(g, subject, slen, diag16, emit, emit_ctx); return;
        case 1: bp_two_hit_group_d16_avx2(g, subject, slen, diag16, emit, emit_ctx); return;
#endif
        default: bp_two_hit_group_d16_scalar(g, subject, slen, diag16, emit, emit_ctx); return;
    }
}

BpGapExt bp_semi_gapped_dispatch(
    const uint8_t* a, int32_t m, const uint8_t* b, int32_t n, int reverse_sequence,
    const int8_t* matrix8, const int32_t* matrix32,
    int32_t gap_open, int32_t gap_extend, int32_t x_dropoff,
    int32_t* dp_best, int32_t* dp_gap) {
    switch (bp_simd_isa_id()) {
#if defined(__x86_64__)
        case 2:
            return bp_semi_gapped_avx512(a, m, b, n, reverse_sequence, matrix8, matrix32,
                                         gap_open, gap_extend, x_dropoff, dp_best, dp_gap);
        case 1:
            return bp_semi_gapped_avx2(a, m, b, n, reverse_sequence, matrix8, matrix32,
                                       gap_open, gap_extend, x_dropoff, dp_best, dp_gap);
#endif
        default:
            return bp_semi_gapped_scalar(a, m, b, n, reverse_sequence, matrix8, matrix32,
                                         gap_open, gap_extend, x_dropoff, dp_best, dp_gap);
    }
}

BpGapExt bp_restricted_gapped_dispatch(
    const uint8_t* a, int32_t m, const uint8_t* b, int32_t n, int reverse_sequence,
    const int8_t* matrix8, const int32_t* matrix32,
    int32_t gap_open, int32_t gap_extend, int32_t x_dropoff,
    int32_t* dp_best, int32_t* dp_gap) {
    switch (bp_simd_isa_id()) {
#if defined(__x86_64__)
        case 2:
            return bp_restricted_gapped_avx512(a, m, b, n, reverse_sequence, matrix8, matrix32,
                                               gap_open, gap_extend, x_dropoff, dp_best, dp_gap);
        case 1:
            return bp_restricted_gapped_avx2(a, m, b, n, reverse_sequence, matrix8, matrix32,
                                             gap_open, gap_extend, x_dropoff, dp_best, dp_gap);
#endif
        default:
            return bp_restricted_gapped_scalar(a, m, b, n, reverse_sequence, matrix8, matrix32,
                                               gap_open, gap_extend, x_dropoff, dp_best, dp_gap);
    }
}

BpGapExt bp_align_ex_dispatch(
    const uint8_t* a, int32_t m, const uint8_t* b, int32_t n, int reverse_sequence,
    const int8_t* matrix8, const int32_t* matrix32,
    int32_t gap_open, int32_t gap_extend, int32_t x_dropoff,
    int32_t* dp_best, int32_t* dp_gap,
    uint8_t** tb_cells_ptr, size_t* tb_cells_len, size_t* tb_cells_cap,
    size_t* tb_row_starts, int32_t* tb_row_first_b, size_t* tb_nrows_out,
    uint8_t* (*grow_tb)(void* ctx, size_t need_cap), void* grow_ctx) {
    switch (bp_simd_isa_id()) {
#if defined(__x86_64__)
        case 2:
            return bp_align_ex_avx512(a, m, b, n, reverse_sequence, matrix8, matrix32,
                                      gap_open, gap_extend, x_dropoff, dp_best, dp_gap,
                                      tb_cells_ptr, tb_cells_len, tb_cells_cap,
                                      tb_row_starts, tb_row_first_b, tb_nrows_out, grow_tb, grow_ctx);
        case 1:
            return bp_align_ex_avx2(a, m, b, n, reverse_sequence, matrix8, matrix32,
                                    gap_open, gap_extend, x_dropoff, dp_best, dp_gap,
                                    tb_cells_ptr, tb_cells_len, tb_cells_cap,
                                    tb_row_starts, tb_row_first_b, tb_nrows_out, grow_tb, grow_ctx);
#endif
        default:
            return bp_align_ex_scalar(a, m, b, n, reverse_sequence, matrix8, matrix32,
                                      gap_open, gap_extend, x_dropoff, dp_best, dp_gap,
                                      tb_cells_ptr, tb_cells_len, tb_cells_cap,
                                      tb_row_starts, tb_row_first_b, tb_nrows_out, grow_tb, grow_ctx);
    }
}
