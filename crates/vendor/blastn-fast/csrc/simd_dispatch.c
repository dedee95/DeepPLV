#include "simd_kernels.h"

#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>

static uint64_t read_xcr0(void) {
    uint32_t eax = 0, edx = 0;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((uint64_t)edx << 32) | eax;
}

static int detect_hw_isa(void) {
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(0, &eax, &ebx, &ecx, &edx) || eax < 7) {
        return 0;
    }
    __get_cpuid(1, &eax, &ebx, &ecx, &edx);
    int has_osxsave = (ecx & (1u << 27)) != 0;
    int has_avx = (ecx & (1u << 28)) != 0;
    int has_popcnt = (ecx & (1u << 23)) != 0;
    if (!has_osxsave || !has_avx || !has_popcnt) {
        return 0;
    }
    uint64_t xcr0 = read_xcr0();
    int ymm_enabled = (xcr0 & 0x6u) == 0x6u;
    int zmm_enabled = (xcr0 & 0xE6u) == 0xE6u;
    if (!ymm_enabled) {
        return 0;
    }

    __get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx);
    int has_avx2 = (ebx & (1u << 5)) != 0;
    int has_avx512f = (ebx & (1u << 16)) != 0;
    int has_avx512bw = (ebx & (1u << 30)) != 0;
    int has_avx512vl = (ebx & (1u << 31)) != 0;

    if (zmm_enabled && has_avx512f && has_avx512bw && has_avx512vl) {
        return 2;
    }
    if (has_avx2) {
        return 1;
    }
    return 0;
}
#else
static int detect_hw_isa(void) {
    return 0;
}
#endif

static int g_isa = -1;

static inline int init_isa(void) {
    int isa = __atomic_load_n(&g_isa, __ATOMIC_ACQUIRE);
    if (isa >= 0) {
        return isa;
    }
    int hw = detect_hw_isa();
    int chosen = hw;
    const char *env = getenv("BLASTN_FAST_SIMD");
    if (env && env[0] != '\0') {
        if (strcmp(env, "scalar") == 0) {
            chosen = 0;
        } else if (strcmp(env, "avx2") == 0 && hw >= 1) {
            chosen = 1;
        } else if (strcmp(env, "avx512") == 0 && hw >= 2) {
            chosen = 2;
        }
    }
    __atomic_store_n(&g_isa, chosen, __ATOMIC_RELEASE);
    return chosen;
}

int blastn_simd_active_isa(void) {
    return init_isa();
}

const char *blastn_simd_isa_name(void) {
    int isa = init_isa();
    if (isa == 2) return "avx512";
    if (isa == 1) return "avx2";
    return "scalar";
}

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
) {
    int isa = init_isa();
#if defined(__x86_64__) || defined(_M_X64)
    if (isa == 2) {
        return blastn_scan_subject_range_avx512(
            p, s_2bit, s_amb, subj_oid, s_off_2bit, s_len, s_begin, s_end, out_hits, out_cap);
    }
    if (isa == 1) {
        return blastn_scan_subject_range_avx2(
            p, s_2bit, s_amb, subj_oid, s_off_2bit, s_len, s_begin, s_end, out_hits, out_cap);
    }
#endif
    return blastn_scan_subject_range_scalar(
        p, s_2bit, s_amb, subj_oid, s_off_2bit, s_len, s_begin, s_end, out_hits, out_cap);
}
