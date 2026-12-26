/* Portable C SIMD kernels with runtime CPUID dispatch (never -march=native). */
#include <stddef.h>
#include <stdint.h>
int pf_simd_level(void) {
#if defined(__x86_64__)
  __builtin_cpu_init();
  if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw")) return 2;
  if (__builtin_cpu_supports("avx2")) return 1;
#endif
  return 0;
}

/* Upstream-composition score of start nodes, 8 nodes per block.
 * idx layout: [blk][32 terms][8 lanes], each entry = term*4 + base (0..127).
 * Each lane accumulates its 32 terms strictly in order starting from 0.0,
 * exactly like upstream's scalar loop, so every lane is bit-identical; the
 * speed comes from running 8 independent addition chains at once. */
#if defined(__x86_64__)
#include <immintrin.h>
__attribute__((target("avx512f")))
static void ups_avx512(const uint8_t *idx, size_t nblk, const double *w, double *out) {
  for (size_t b = 0; b < nblk; b++) {
    const uint8_t *p = idx + b * 256;
    __m512d acc = _mm512_setzero_pd();
    for (int c = 0; c < 32; c++) {
      __m256i ix = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(p + c * 8)));
      acc = _mm512_add_pd(acc, _mm512_i32gather_pd(ix, w, 8));
    }
    _mm512_storeu_pd(out + b * 8, acc);
  }
}
__attribute__((target("avx2")))
static void ups_avx2(const uint8_t *idx, size_t nblk, const double *w, double *out) {
  /* w is 128 doubles (1 KiB, L1d-resident): direct scalar loads beat microcoded
   * vgatherdpd on Zen 2 while keeping the exact 8 ordered FP addition chains. */
  for (size_t b = 0; b < nblk; b++) {
    const uint8_t *p = idx + b * 256;
    __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
    for (int c = 0; c < 32; c++) {
      const uint8_t *q = p + c * 8;
      a0 = _mm256_add_pd(a0, _mm256_set_pd(w[q[3]], w[q[2]], w[q[1]], w[q[0]]));
      a1 = _mm256_add_pd(a1, _mm256_set_pd(w[q[7]], w[q[6]], w[q[5]], w[q[4]]));
    }
    _mm256_storeu_pd(out + b * 8, a0);
    _mm256_storeu_pd(out + b * 8 + 4, a1);
  }
}
#endif
static void ups_scalar(const uint8_t *idx, size_t nblk, const double *w, double *out) {
  for (size_t b = 0; b < nblk; b++) {
    const uint8_t *p = idx + b * 256;
    double a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int c = 0; c < 32; c++)
      for (int l = 0; l < 8; l++) a[l] = a[l] + w[p[c * 8 + l]];
    for (int l = 0; l < 8; l++) out[b * 8 + l] = a[l];
  }
}
void pf_ups_sum(int level, const uint8_t *idx, size_t nblk, const double *w, double *out) {
#if defined(__x86_64__)
  if (level >= 2) { ups_avx512(idx, nblk, w, out); return; }
  if (level >= 1) { ups_avx2(idx, nblk, w, out); return; }
#else
  (void)level;
#endif
  ups_scalar(idx, nblk, w, out);
}

/* Coding-score addition chains for up to 8 models at once (lane = model).
 * terms: hexamer indices of one chain in upstream's order; events: (end,
 * node) pairs - after adding terms[k..end) store the running sum to
 * out[lane*nn + node], or reset the sum to 0.0 when node == UINT32_MAX.
 * dc: all model tables (4096 doubles each), lane l uses table mids[l]. Every lane performs exactly the scalar
 * sequence of additions of its model, so results are bit-identical. */
#if defined(__x86_64__)
__attribute__((target("avx512f")))
static void chain_avx512(const uint16_t *terms, const uint32_t *ev, size_t nev, const double *dc, const int32_t *mids, int nm,
                         double *out, size_t nn) {
  int32_t offs[8];
  for (int l = 0; l < 8; l++) offs[l] = mids[l < nm ? l : 0] * 4096;
  __m256i off = _mm256_loadu_si256((const __m256i *)offs);
  __m512d s = _mm512_setzero_pd();
  size_t k = 0;
  double tmp[8];
  for (size_t e = 0; e < nev; e++) {
    size_t end = ev[2 * e];
    uint32_t node = ev[2 * e + 1];
    for (; k < end; k++) {
      __m256i ix = _mm256_add_epi32(off, _mm256_set1_epi32(terms[k]));
      s = _mm512_add_pd(s, _mm512_i32gather_pd(ix, dc, 8));
    }
    if (node == 0xffffffffu) {
      s = _mm512_setzero_pd();
    } else {
      _mm512_storeu_pd(tmp, s);
      for (int l = 0; l < nm; l++) out[(size_t)l * nn + node] = tmp[l];
    }
  }
}
__attribute__((target("avx2")))
static void chain_avx2(const uint16_t *terms, const uint32_t *ev, size_t nev, const double *dc, const int32_t *mids, int nm,
                       double *out, size_t nn) {
  const double *d[8];
  for (int l = 0; l < 8; l++) d[l] = dc + (size_t)mids[l < nm ? l : 0] * 4096;
  __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
  size_t k = 0;
  double tmp[8];
  int two = nm > 4;
  for (size_t e = 0; e < nev; e++) {
    size_t end = ev[2 * e];
    uint32_t node = ev[2 * e + 1];
    if (two) {
      for (; k < end; k++) {
        uint16_t t = terms[k];
        s0 = _mm256_add_pd(s0, _mm256_set_pd(d[3][t], d[2][t], d[1][t], d[0][t]));
        s1 = _mm256_add_pd(s1, _mm256_set_pd(d[7][t], d[6][t], d[5][t], d[4][t]));
      }
    } else {
      for (; k < end; k++) {
        uint16_t t = terms[k];
        s0 = _mm256_add_pd(s0, _mm256_set_pd(d[3][t], d[2][t], d[1][t], d[0][t]));
      }
    }
    if (node == 0xffffffffu) {
      s0 = _mm256_setzero_pd();
      s1 = _mm256_setzero_pd();
    } else {
      _mm256_storeu_pd(tmp, s0);
      if (two) _mm256_storeu_pd(tmp + 4, s1);
      for (int l = 0; l < nm; l++) out[(size_t)l * nn + node] = tmp[l];
    }
  }
}
#endif
static void chain_scalar(const uint16_t *terms, const uint32_t *ev, size_t nev, const double *dc, const int32_t *mids, int nm,
                         double *out, size_t nn) {
  double s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  size_t k = 0;
  for (size_t e = 0; e < nev; e++) {
    size_t end = ev[2 * e];
    uint32_t node = ev[2 * e + 1];
    for (; k < end; k++)
      for (int l = 0; l < nm; l++) s[l] = s[l] + dc[(size_t)mids[l] * 4096 + terms[k]];
    if (node == 0xffffffffu) {
      for (int l = 0; l < 8; l++) s[l] = 0.0;
    } else {
      for (int l = 0; l < nm; l++) out[(size_t)l * nn + node] = s[l];
    }
  }
}
void pf_chain_multi(int level, const uint16_t *terms, const uint32_t *ev, size_t nev, const double *dc,
                    const int32_t *mids, int nm, double *out, size_t nn) {
#if defined(__x86_64__)
  if (level >= 2) { chain_avx512(terms, ev, nev, dc, mids, nm, out, nn); return; }
  if (level >= 1) { chain_avx2(terms, ev, nev, dc, mids, nm, out, nn); return; }
#else
  (void)level;
#endif
  chain_scalar(terms, ev, nev, dc, mids, nm, out, nn);
}
