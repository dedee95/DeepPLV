// hmmer-fast CUDA backend, part 2: bias filter, Viterbi filter, Forward parser and the fused
// Forward + Backward parser + domain decoding, one thread per (model, sequence) comparison.
// Included by hmmer_fast_cuda.cu (shares its context `g`, `grow`, `CK`, `HF_API`).
//
// Every kernel repeats the CPU implementation (src/bg.rs, src/vit.rs, src/fwdback.rs,
// src/decoding.rs) operation by operation, so results are bit-identical:
//  * float mul/add/div are PTX .rn.ftz (C HMMER runs with MXCSR FTZ|DAZ), never contracted;
//  * striped 4-lane vectors are float4 with the same lane order and the same shift/hsum rules;
//  * double -> float conversions are cvt.rn.ftz;
//  * a double logarithm converted to float (C: (float) log(x) or float += log(x)) goes through
//    cert_f32(): CUDA's log() is within 1 ulp but not bit-identical to glibc, so the result is
//    accepted only if every double within a 2^-48 relative band rounds to the same float.
//    Otherwise the comparison is flagged (HF_UNCERTAIN) and the host recomputes it on the CPU.
//
// DP rows live in global memory, interleaved across the 32 lanes of a warp (coalesced). Jobs
// are sorted by (model, length desc) so the lanes of a warp share a model and similar lengths.

#include <algorithm>

#define HF_UNCERTAIN 1
#define HF_RANGE 2

#define NXC 6
#define X_E 0
#define X_N 1
#define X_J 2
#define X_B 3
#define X_C 4
#define X_SCALE 5
// tfv order inside a q block
#define T_BM 0
#define T_MM 1
#define T_IM 2
#define T_DM 3
#define T_MD 4
#define T_MI 5
#define T_II 6

struct HfModelDesc {
  int32_t M, Q;
  int64_t rfv, tfv;  // float4 offsets into the profile blob: rfv[x*Q + q], tfv[7q + t] then DD at 7Q + q
  int64_t vtr, vem;  // byte offsets: Viterbi transitions int16[8] per k (k = 0..M), emissions int16[32] per k
  float xe_move, xe_loop;  // Forward E transitions
  int32_t e_loop, e_move;  // Viterbi E transitions (words)
  float eo[29 * 2];        // bias filter emission odds eo[x][state]
  float ft1[3];            // bias filter transitions out of state 1 (to 0, 1, end)
  float fpi[2];
  int32_t tw;   // warp Forward/Backward layout: cells per lane, ceil(Q/8) (0: not built)
  int32_t tv;   // warp Viterbi layout: cells per lane, ceil(M/32) (0: not built)
  int32_t pad2;
  int64_t wfb;  // float offset: wfb[(r*tw + c)*32 + lane], r = 0..6 transitions, 7 = DD, 8+x = emissions
  int64_t wvt;  // byte offset: int4 [c][lane] Viterbi transitions of node lane*tv + c + 1
  int64_t wve;  // byte offset: int16 [x][c][lane] Viterbi emissions
  int64_t rft;  // float offset: coalesced canonical emissions rft[(q*4 + z)*20 + x] for k_sto_w (0 if absent)
};
static_assert(sizeof(HfModelDesc) == 352, "HfModelDesc layout");

struct HfJob {
  int32_t model, seq;
  float f[4];  // bias: p1, 1-p1, add1, add2 | vit: f[0] holds the int16 move word | fwd: pmove, ploop
};
static_assert(sizeof(HfJob) == 24, "HfJob layout");

// ------------------------------------------------------------------ exact float helpers

__device__ __forceinline__ float fm(float a, float b) { float r; asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float fa(float a, float b) { float r; asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float fdv(float a, float b) { float r; asm("div.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float narrow(double x) { float r; asm("cvt.rn.ftz.f32.f64 %0, %1;" : "=f"(r) : "d"(x)); return r; }

__device__ __forceinline__ float4 mul4(float4 a, float4 b) { return make_float4(fm(a.x, b.x), fm(a.y, b.y), fm(a.z, b.z), fm(a.w, b.w)); }
__device__ __forceinline__ float4 add4(float4 a, float4 b) { return make_float4(fa(a.x, b.x), fa(a.y, b.y), fa(a.z, b.z), fa(a.w, b.w)); }
__device__ __forceinline__ float4 splat4(float x) { return make_float4(x, x, x, x); }
__device__ __forceinline__ float4 zero4() { return make_float4(0.f, 0.f, 0.f, 0.f); }
__device__ __forceinline__ float4 rshiftz(float4 a) { return make_float4(0.f, a.x, a.y, a.z); }
__device__ __forceinline__ float4 lshiftz(float4 a) { return make_float4(a.y, a.z, a.w, 0.f); }
__device__ __forceinline__ float hsum4(float4 a) { return fa(fa(a.x, a.y), fa(a.z, a.w)); }
__device__ __forceinline__ bool anygt4(float4 a, float4 b) { return (a.x > b.x) | (a.y > b.y) | (a.z > b.z) | (a.w > b.w); }

// (float) s where s = (double) sum of terms of magnitude <= mag, one of them a CUDA log().
__device__ __forceinline__ float cert_f32(double s, double mag, int &flag) {
  if (!isfinite(s)) { flag |= HF_UNCERTAIN; return narrow(s); }
  const double tol = fmax(mag, fabs(s)) * 0x1p-48;
  if (narrow(s - tol) != narrow(s + tol)) flag |= HF_UNCERTAIN;
  return narrow(s);
}

// ------------------------------------------------------------------ bias filter

// p7_bg_FilterScore(): 2-state HMM Forward with per-row rescaling (src/bg.rs).
__global__ void k_bias(const HfJob *__restrict__ jobs, const int32_t *__restrict__ perm, int n,
                       const HfModelDesc *__restrict__ md, const uint8_t *__restrict__ seq,
                       const int64_t *__restrict__ soff, const int32_t *__restrict__ slen, float *__restrict__ out,
                       int32_t *__restrict__ oflag) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  const int j = perm[t];
  const HfJob jb = jobs[j];
  const HfModelDesc &m = md[jb.model];
  const uint8_t *dsq = seq + soff[jb.seq];
  const int L = slen[jb.seq];
  int flag = 0;
  float tr[2][3] = {{jb.f[0], jb.f[1], 1.0f}, {m.ft1[0], m.ft1[1], m.ft1[2]}};
  float dp[2];
  float mx = 0.0f;
  int x = dsq[1];
  for (int k = 0; k < 2; k++) {
    dp[k] = fm(m.eo[x * 2 + k], m.fpi[k]);
    mx = dp[k] > mx ? dp[k] : mx;
  }
  for (int k = 0; k < 2; k++) dp[k] = fdv(dp[k], mx);
  float logsc;
  {
    const double y = log((double)mx);
    logsc = fa(0.0f, cert_f32(y, fabs(y), flag));
  }
  for (int i = 2; i <= L; i++) {
    x = dsq[i];
    float nd[2];
    mx = 0.0f;
    for (int k = 0; k < 2; k++) {
      float v = 0.0f;
      for (int q = 0; q < 2; q++) v = fa(v, fm(dp[q], tr[q][k]));
      v = fm(v, m.eo[x * 2 + k]);
      nd[k] = v;
      mx = v > mx ? v : mx;
    }
    for (int k = 0; k < 2; k++) dp[k] = fdv(nd[k], mx);
    const double y = log((double)mx);
    logsc = fa(logsc, cert_f32(y, fabs(y), flag));
  }
  float s = 0.0f;
  for (int q = 0; q < 2; q++) s = fa(s, fm(dp[q], tr[q][2]));
  {
    const double y = log((double)s);
    logsc = fa(logsc, cert_f32(y, fabs(y), flag));
  }
  out[j] = fa(fa(logsc, jb.f[2]), jb.f[3]);
  oflag[j] = flag;
}

// ------------------------------------------------------------------ Viterbi filter

#define VNEG (-32768)
__device__ __forceinline__ int sat16(int v) { return v < -32768 ? -32768 : (v > 32767 ? 32767 : v); }

// p7_ViterbiFilter (src/vit.rs vit_reference): out = xC word, flag = overflow.
__global__ void k_vit(const HfJob *__restrict__ jobs, const int32_t *__restrict__ perm, int n,
                      const HfModelDesc *__restrict__ md, const uint8_t *__restrict__ blob,
                      const uint8_t *__restrict__ seq, const int64_t *__restrict__ soff,
                      const int32_t *__restrict__ slen, uint8_t *__restrict__ rows, const int64_t *__restrict__ rowoff,
                      int32_t *__restrict__ out) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  const int j = perm[t];
  const HfJob jb = jobs[j];
  const HfModelDesc &m = md[jb.model];
  const uint8_t *dsq = seq + soff[jb.seq];
  const int L = slen[jb.seq];
  const int M = m.M;
  const int4 *tr = (const int4 *)(blob + m.vtr);
  const int16_t *em = (const int16_t *)(blob + m.vem);
  short4 *R = (short4 *)(rows + rowoff[t >> 5]) + (t & 31);
  const short4 negv = make_short4(VNEG, VNEG, VNEG, 0);
  for (int k = 0; k <= M; k++) R[k * 32] = negv;
  const int mv = __float_as_int(jb.f[0]);
  const int xn = 12000;
  int xb = (int16_t)(xn + mv);
  int xj = VNEG, xc = VNEG;
  int ovf = 0;
  for (int i = 1; i <= L; i++) {
    const int x = dsq[i];
    int mp = VNEG, ip = VNEG, dp = VNEG, dcur = VNEG, xe = VNEG;
    for (int k = 1; k <= M; k++) {
      const int4 tw = __ldg(&tr[k]);
      const int bm = (int16_t)(tw.x & 0xffff), mm = (int16_t)(tw.x >> 16);
      const int im = (int16_t)(tw.y & 0xffff), dm = (int16_t)(tw.y >> 16);
      const int tmd = (int16_t)(tw.z & 0xffff), mi = (int16_t)(tw.z >> 16);
      const int ii = (int16_t)(tw.w & 0xffff), dd = (int16_t)(tw.w >> 16);
      int sv = sat16(xb + bm);
      sv = max(sv, sat16(mp + mm));
      sv = max(sv, sat16(ip + im));
      sv = max(sv, sat16(dp + dm));
      sv = sat16(sv + (int)__ldg(&em[k * 32 + x]));
      xe = max(xe, sv);
      const short4 r = R[k * 32];
      mp = r.x;
      ip = r.y;
      dp = r.z;
      R[k * 32] = make_short4((short)sv, (short)max(sat16(mp + mi), sat16(ip + ii)), (short)dcur, 0);
      dcur = max(sat16(sv + tmd), sat16(dcur + dd));
    }
    if (xe >= 32767) { ovf = 1; break; }
    xc = (int16_t)max(xc, xe + m.e_move);
    xj = (int16_t)max(xj, xe + m.e_loop);
    xb = (int16_t)max(xj + mv, xn + mv);
  }
  out[j] = ovf ? 0x7fffffff : xc;
}

// ------------------------------------------------------------------ Forward / Backward parsers

struct FbCtx {
  const float4 *rfv, *tfv;
  int M, Q;
  float pmove, ploop, emove, eloop;
};

#define RW(q, s) R[((q) * 3 + (s)) * 32]
#define SM_ 0
#define SD_ 1
#define SI_ 2

// forward_engine(do_full = false): one striped row R (lane-interleaved), special rows to X
// when STORE. Returns the Forward score (nats); sets HF_RANGE / HF_UNCERTAIN in flag.
template <bool STORE>
__device__ float fwd_parser(const FbCtx &c, const uint8_t *dsq, int L, float4 *R, float *X, int &flag) {
  const int Q = c.Q;
  for (int q = 0; q < Q; q++) { RW(q, SM_) = zero4(); RW(q, SI_) = zero4(); RW(q, SD_) = zero4(); }
  float xe = 0.f, xn = 1.f, xj = 0.f, xb = c.pmove, xc = 0.f;
  if (STORE) { X[X_E] = xe; X[X_N] = xn; X[X_J] = xj; X[X_B] = xb; X[X_C] = xc; X[X_SCALE] = 1.0f; }
  float totscale = 0.f;
  const float4 *dd = c.tfv + 7 * Q;
  for (int i = 1; i <= L; i++) {
    const float4 *rp = c.rfv + (size_t)dsq[i] * Q;
    const float4 *tp = c.tfv;
    float4 dcv = zero4(), xev = zero4();
    const float4 xbv = splat4(xb);
    float4 mpv = rshiftz(RW(Q - 1, SM_));
    float4 dpv = rshiftz(RW(Q - 1, SD_));
    float4 ipv = rshiftz(RW(Q - 1, SI_));
    for (int q = 0; q < Q; q++) {
      float4 sv = mul4(xbv, __ldg(&tp[T_BM]));
      sv = add4(sv, mul4(mpv, __ldg(&tp[T_MM])));
      sv = add4(sv, mul4(ipv, __ldg(&tp[T_IM])));
      sv = add4(sv, mul4(dpv, __ldg(&tp[T_DM])));
      sv = mul4(sv, __ldg(&rp[q]));
      xev = add4(xev, sv);
      mpv = RW(q, SM_);
      dpv = RW(q, SD_);
      ipv = RW(q, SI_);
      RW(q, SM_) = sv;
      RW(q, SD_) = dcv;
      dcv = mul4(sv, __ldg(&tp[T_MD]));
      RW(q, SI_) = add4(mul4(mpv, __ldg(&tp[T_MI])), mul4(ipv, __ldg(&tp[T_II])));
      tp += 7;
    }
    dcv = rshiftz(dcv);
    RW(0, SD_) = zero4();
    for (int q = 0; q < Q; q++) {
      const float4 v = add4(dcv, RW(q, SD_));
      RW(q, SD_) = v;
      dcv = mul4(v, __ldg(&dd[q]));
    }
    if (c.M < 100) {
      for (int jj = 1; jj < 4; jj++) {
        dcv = rshiftz(dcv);
        for (int q = 0; q < Q; q++) {
          RW(q, SD_) = add4(dcv, RW(q, SD_));
          dcv = mul4(dcv, __ldg(&dd[q]));
        }
      }
    } else {
      for (int jj = 1; jj < 4; jj++) {
        dcv = rshiftz(dcv);
        bool cv = false;
        for (int q = 0; q < Q; q++) {
          const float4 old = RW(q, SD_);
          const float4 sv = add4(dcv, old);
          cv |= anygt4(sv, old);
          RW(q, SD_) = sv;
          dcv = mul4(dcv, __ldg(&dd[q]));
        }
        if (!cv) break;
      }
    }
    for (int q = 0; q < Q; q++) xev = add4(RW(q, SD_), xev);
    xe = hsum4(xev);
    xn = fm(xn, c.ploop);
    xc = fa(fm(xc, c.ploop), fm(xe, c.emove));
    xj = fa(fm(xj, c.ploop), fm(xe, c.eloop));
    xb = fa(fm(xj, c.pmove), fm(xn, c.pmove));
    float *xr = X + (size_t)i * NXC;
    if ((double)xe > 1.0e4) {
      xn = fdv(xn, xe);
      xc = fdv(xc, xe);
      xj = fdv(xj, xe);
      xb = fdv(xb, xe);
      const float4 sc = splat4(narrow(1.0 / (double)xe));
      for (int q = 0; q < Q; q++) {
        RW(q, SM_) = mul4(RW(q, SM_), sc);
        RW(q, SD_) = mul4(RW(q, SD_), sc);
        RW(q, SI_) = mul4(RW(q, SI_), sc);
      }
      if (STORE) xr[X_SCALE] = xe;
      const double tt = (double)totscale, y = log((double)xe);
      totscale = cert_f32(tt + y, fmax(fabs(tt), fabs(y)), flag);
      xe = 1.0f;
    } else if (STORE) {
      xr[X_SCALE] = 1.0f;
    }
    if (STORE) { xr[X_E] = xe; xr[X_N] = xn; xr[X_J] = xj; xr[X_B] = xb; xr[X_C] = xc; }
  }
  if (isnan(xc) || (L > 0 && xc == 0.0f) || isinf(xc)) { flag |= HF_RANGE; return 0.f; }
  const double tt = (double)totscale, y = log((double)fm(xc, c.pmove));
  return cert_f32(tt + y, fmax(fabs(tt), fabs(y)), flag);
}

// backward_engine(do_full = false), using the forward special rows FX for the scale factors.
// Writes the backward special rows to BX. Returns has_own_scales.
__device__ bool bck_parser(const FbCtx &c, const uint8_t *dsq, int L, float4 *R, const float *FX, float *BX, int &flag) {
  const int Q = c.Q;
  const float4 *tfv = c.tfv;
  const float4 *dd = c.tfv + 7 * Q;
  float xj = 0.f, xb = 0.f, xn = 0.f;
  float xc = c.pmove;
  float xe = fm(xc, c.emove);
  {
    const float4 xev = splat4(xe);
    for (int q = 0; q < Q; q++) { RW(q, SM_) = xev; RW(q, SD_) = xev; }
    for (int q = 0; q < Q; q++) RW(q, SI_) = zero4();
    float4 dpv = lshiftz(RW(Q - 1, SD_));
    float4 dcv = zero4();
    for (int q = Q - 1; q >= 0; q--) {
      dcv = mul4(dpv, __ldg(&dd[q]));
      const float4 v = add4(RW(q, SD_), dcv);
      RW(q, SD_) = v;
      dpv = v;
    }
    for (int jj = 1; jj < 4; jj++) {
      dcv = lshiftz(dcv);
      for (int q = Q - 1; q >= 0; q--) {
        dcv = mul4(dcv, __ldg(&dd[q]));
        RW(q, SD_) = add4(RW(q, SD_), dcv);
      }
    }
    dcv = lshiftz(RW(0, SD_));
    for (int q = Q - 1; q >= 0; q--) {
      RW(q, SM_) = add4(RW(q, SM_), mul4(dcv, __ldg(&tfv[7 * q + T_MD])));
      dcv = RW(q, SD_);
    }
    const float scl = FX[(size_t)L * NXC + X_SCALE];
    if ((double)scl > 1.0) {
      xe = fdv(xe, scl);
      xn = fdv(xn, scl);
      xc = fdv(xc, scl);
      xj = fdv(xj, scl);
      xb = fdv(xb, scl);
      const float4 sv = splat4(narrow(1.0 / (double)scl));
      for (int q = 0; q < Q; q++) {
        RW(q, SM_) = mul4(RW(q, SM_), sv);
        RW(q, SD_) = mul4(RW(q, SD_), sv);
        RW(q, SI_) = mul4(RW(q, SI_), sv);
      }
    }
    float *xr = BX + (size_t)L * NXC;
    xr[X_SCALE] = scl;
    xr[X_E] = xe; xr[X_N] = xn; xr[X_J] = xj; xr[X_B] = xb; xr[X_C] = xc;
  }
  bool has_own = false;
  const float4 tmm0 = lshiftz(__ldg(&tfv[T_MM]));
  const float4 tim0 = lshiftz(__ldg(&tfv[T_IM]));
  const float4 tdm0 = lshiftz(__ldg(&tfv[T_DM]));
  for (int i = L - 1; i >= 1; i--) {
    const float4 *rp = c.rfv + (size_t)dsq[i + 1] * Q;
    float4 tmmv = tmm0, timv = tim0, tdmv = tdm0;
    float4 mpv = lshiftz(mul4(RW(0, SM_), __ldg(&rp[0])));
    float4 xbv = zero4();
    for (int q = Q - 1; q >= 0; q--) {
      const float4 *t = tfv + 7 * q;
      const float4 ipv = RW(q, SI_);
      RW(q, SI_) = add4(mul4(ipv, __ldg(&t[T_II])), mul4(mpv, timv));
      RW(q, SD_) = mul4(mpv, tdmv);
      const float4 mcv = add4(mul4(ipv, __ldg(&t[T_MI])), mul4(mpv, tmmv));
      mpv = mul4(RW(q, SM_), __ldg(&rp[q]));
      RW(q, SM_) = mcv;
      tdmv = __ldg(&t[T_DM]);
      timv = __ldg(&t[T_IM]);
      tmmv = __ldg(&t[T_MM]);
      xbv = add4(xbv, mul4(mpv, __ldg(&t[T_BM])));
    }
    xb = hsum4(xbv);
    xc = fm(xc, c.ploop);
    xj = fa(fm(xb, c.pmove), fm(xj, c.ploop));
    xn = fa(fm(xb, c.pmove), fm(xn, c.ploop));
    xe = fa(fm(xc, c.emove), fm(xj, c.eloop));
    const float4 xev = splat4(xe);
    float4 dpv = lshiftz(add4(RW(0, SD_), xev));
    float4 dcv = zero4();
    for (int q = Q - 1; q >= 0; q--) {
      dcv = mul4(dpv, __ldg(&dd[q]));
      const float4 v = add4(RW(q, SD_), add4(dcv, xev));
      RW(q, SD_) = v;
      dpv = v;
      RW(q, SM_) = add4(RW(q, SM_), xev);
    }
    for (int jj = 1; jj < 4; jj++) {
      dcv = lshiftz(dcv);
      for (int q = Q - 1; q >= 0; q--) {
        dcv = mul4(dcv, __ldg(&dd[q]));
        RW(q, SD_) = add4(RW(q, SD_), dcv);
      }
    }
    dcv = lshiftz(RW(0, SD_));
    for (int q = Q - 1; q >= 0; q--) {
      RW(q, SM_) = add4(RW(q, SM_), mul4(dcv, __ldg(&tfv[7 * q + T_MD])));
      dcv = RW(q, SD_);
    }
    if ((double)xb > 1.0e16) has_own = true;
    float *xr = BX + (size_t)i * NXC;
    const float s = has_own ? ((double)xb > 1.0e4 ? xb : 1.0f) : FX[(size_t)i * NXC + X_SCALE];
    xr[X_SCALE] = s;
    if ((double)s > 1.0) {
      xe = fdv(xe, s);
      xn = fdv(xn, s);
      xj = fdv(xj, s);
      xb = fdv(xb, s);
      xc = fdv(xc, s);
      const float4 sv = splat4(narrow(1.0 / (double)s));
      for (int q = 0; q < Q; q++) {
        RW(q, SM_) = mul4(RW(q, SM_), sv);
        RW(q, SD_) = mul4(RW(q, SD_), sv);
        RW(q, SI_) = mul4(RW(q, SI_), sv);
      }
    }
    xr[X_E] = xe; xr[X_N] = xn; xr[X_J] = xj; xr[X_B] = xb; xr[X_C] = xc;
  }
  {
    const float4 *rp = c.rfv + (size_t)dsq[1] * Q;
    float4 xbv = zero4();
    for (int q = 0; q < Q; q++) {
      float4 mpv = mul4(RW(q, SM_), __ldg(&rp[q]));
      mpv = mul4(mpv, __ldg(&tfv[7 * q + T_BM]));
      xbv = add4(xbv, mpv);
    }
    xb = hsum4(xbv);
    xn = fa(fm(xb, c.pmove), fm(xn, c.ploop));
    BX[X_B] = xb; BX[X_C] = 0.f; BX[X_J] = 0.f; BX[X_N] = xn; BX[X_E] = 0.f; BX[X_SCALE] = 1.0f;
  }
  if (isnan(xn) || (L > 0 && xn == 0.0f) || isinf(xn)) flag |= HF_RANGE;
  return has_own;
}

__device__ __forceinline__ FbCtx fb_ctx(const HfModelDesc &m, const float4 *prof, const HfJob &jb) {
  FbCtx c;
  c.rfv = prof + m.rfv;
  c.tfv = prof + m.tfv;
  c.M = m.M;
  c.Q = m.Q;
  c.pmove = jb.f[0];
  c.ploop = jb.f[1];
  c.emove = m.xe_move;
  c.eloop = m.xe_loop;
  return c;
}

// Forward parser score (filter stage).
__global__ void k_fwd(const HfJob *__restrict__ jobs, const int32_t *__restrict__ perm, int n,
                      const HfModelDesc *__restrict__ md, const float4 *__restrict__ prof,
                      const uint8_t *__restrict__ seq, const int64_t *__restrict__ soff,
                      const int32_t *__restrict__ slen, uint8_t *__restrict__ rows, const int64_t *__restrict__ rowoff,
                      float *__restrict__ out, int32_t *__restrict__ oflag) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  const int j = perm[t];
  const HfJob jb = jobs[j];
  const FbCtx c = fb_ctx(md[jb.model], prof, jb);
  float4 *R = (float4 *)(rows + rowoff[t >> 5]) + (t & 31);
  int flag = 0;
  out[j] = fwd_parser<false>(c, seq + soff[jb.seq], slen[jb.seq], R, nullptr, flag);
  oflag[j] = flag;
}

// Forward + Backward parsers + p7_DomainDecoding(): out[ooff[j] ..] = btot[0..L], etot[0..L],
// mocc[0..L]. X is per-thread scratch for the two special-state matrices (12 * (L+1) floats).
__global__ void k_fwdbck(const HfJob *__restrict__ jobs, const int32_t *__restrict__ perm, int n,
                         const HfModelDesc *__restrict__ md, const float4 *__restrict__ prof,
                         const uint8_t *__restrict__ seq, const int64_t *__restrict__ soff,
                         const int32_t *__restrict__ slen, uint8_t *__restrict__ rows, const int64_t *__restrict__ rowoff,
                         float *__restrict__ xscr, const int64_t *__restrict__ xoff, float *__restrict__ out,
                         const int64_t *__restrict__ ooff, int32_t *__restrict__ oflag) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  const int j = perm[t];
  const HfJob jb = jobs[j];
  const FbCtx c = fb_ctx(md[jb.model], prof, jb);
  const uint8_t *dsq = seq + soff[jb.seq];
  const int L = slen[jb.seq];
  float4 *R = (float4 *)(rows + rowoff[t >> 5]) + (t & 31);
  float *FX = xscr + xoff[t];
  float *BX = FX + (size_t)(L + 1) * NXC;
  int flag = 0;
  fwd_parser<true>(c, dsq, L, R, FX, flag);
  // the score was certified in the filter stage; only range errors matter here
  flag &= HF_RANGE;
  bool own = false;
  if (!flag) own = bck_parser(c, dsq, L, R, FX, BX, flag);
  if (!flag) {
    float *btot = out + ooff[j];
    float *etot = btot + (L + 1);
    float *mocc = etot + (L + 1);
    float sp = narrow(1.0 / (double)BX[X_N]);
    btot[0] = 0.f; etot[0] = 0.f; mocc[0] = 0.f;
    for (int i = 1; i <= L; i++) {
      const float *fp = FX + (size_t)(i - 1) * NXC, *fi = FX + (size_t)i * NXC;
      const float *bp = BX + (size_t)(i - 1) * NXC, *bi = BX + (size_t)i * NXC;
      btot[i] = fa(btot[i - 1], fm(fm(fm(fp[X_B], bp[X_B]), fp[X_SCALE]), sp));
      if (own) sp = fm(sp, fdv(fp[X_SCALE], bp[X_SCALE]));
      etot[i] = fa(etot[i - 1], fm(fm(fm(fi[X_E], bi[X_E]), fi[X_SCALE]), sp));
      float njcp = fm(fm(fm(fp[X_N], bi[X_N]), c.ploop), sp);
      njcp = fa(njcp, fm(fm(fm(fp[X_J], bi[X_J]), c.ploop), sp));
      njcp = fa(njcp, fm(fm(fm(fp[X_C], bi[X_C]), c.ploop), sp));
      mocc[i] = narrow(1.0 - (double)njcp);
    }
    if (isinf(sp)) flag |= HF_RANGE;
  }
  oflag[j] = flag;
}

#undef RW

#include "hmmer_fast_cuda_warp.cuh"

// ------------------------------------------------------------------ host side

// Upload the profile blob and descriptors of a model block (models indexed 0..nmodels-1 in
// the jobs of every following call).
extern "C" HF_API int hf_cuda_upload_profiles(const uint8_t *blob, size_t nbytes, const HfModelDesc *desc, int nmodels) {
  if (grow(&g.d_prof, &g.prof_cap, nbytes + 16, "alloc profiles")) return -1;
  uint8_t *dd = (uint8_t *)g.d_desc;
  if (grow(&dd, &g.desc_cap, (size_t)nmodels * sizeof(HfModelDesc), "alloc descs")) return -1;
  g.d_desc = dd;
  CK(cudaMemcpyAsync(g.d_prof, blob, nbytes, cudaMemcpyHostToDevice, g.stream), "copy profiles");
  CK(cudaMemcpyAsync(g.d_desc, desc, nmodels * sizeof(HfModelDesc), cudaMemcpyHostToDevice, g.stream), "copy descs");
  g.h_M.resize(nmodels);
  g.h_Q.resize(nmodels);
  g.h_tw.resize(nmodels);
  g.h_tv.resize(nmodels);
  for (int i = 0; i < nmodels; i++) {
    g.h_M[i] = desc[i].M;
    g.h_Q[i] = desc[i].Q;
    g.h_tw[i] = desc[i].tw;
    g.h_tv[i] = desc[i].tv;
  }
  CK(cudaStreamSynchronize(g.stream), "sync profiles");
  return 0;
}

enum Kind { K_BIAS, K_VIT, K_FWD, K_FWDBCK };

// warp kernel buckets: cells per lane (Viterbi: ceil(M/32); Forward/Backward: ceil(Q/8))
static const int VIT_TC[] = {2, 4, 6, 8, 10, 12, 16, 20, 24, 32};
static const int NVIT = sizeof(VIT_TC) / sizeof(int);
static const int FB_T[] = {2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20, 24, 32};
static const int NFB = sizeof(FB_T) / sizeof(int);
static int bucket(const int *b, int nb, int v) {
  if (v <= 0) return -1;
  for (int i = 0; i < nb; i++)
    if (v <= b[i]) return i;
  return -1;
}
// HMMER_FAST_GPU_WARP=0 forces the thread-per-comparison kernels (A/B checks).
static bool warp_enabled() {
  static int on = -1;
  if (on < 0) {
    const char *e = getenv("HMMER_FAST_GPU_WARP");
    on = !(e && e[0] == '0');
  }
  return on;
}

static const size_t ROWS_CAP = (size_t)384 << 20;  // DP row scratch per launch
static const size_t XMX_CAP = (size_t)384 << 20;   // special-state scratch per launch

// Run one kind of kernel over n jobs: sort by (model, length desc), launch in chunks that fit
// the scratch caps, and copy outputs back. fo: float out per job (bias/fwd) or the decoding
// arrays (fwdbck, 3*(L+1) per job in job order); io: int out per job.
static int run_jobs(Kind kind, const HfJob *jobs, int n, float *fo, int32_t *io) {
  if (n <= 0) return 0;
  for (int j = 0; j < n; j++) {
    if (jobs[j].model < 0 || jobs[j].model >= (int)g.h_M.size() || jobs[j].seq < 0 || jobs[j].seq >= g.nseq) {
      snprintf(g.err, sizeof g.err, "job %d: model %d / seq %d out of range", j, jobs[j].model, jobs[j].seq);
      return -1;
    }
  }
  // kernel variant per job: a warp kernel bucket (cells per lane), or -1 = thread kernel
  std::vector<int> var(n);
  for (int j = 0; j < n; j++) {
    const int m = jobs[j].model;
    var[j] = kind == K_VIT ? bucket(VIT_TC, NVIT, g.h_tv[m]) : (kind == K_BIAS ? -1 : bucket(FB_T, NFB, g.h_tw[m]));
    if (!warp_enabled()) var[j] = -1;
  }
  std::vector<int32_t> perm(n);
  for (int j = 0; j < n; j++) perm[j] = j;
  std::sort(perm.begin(), perm.end(), [&](int a, int b) {
    // warp buckets first (widest first: the longest kernels start first), thread jobs last
    const int ka = var[a] < 0 ? -1 << 30 : var[a], kb = var[b] < 0 ? -1 << 30 : var[b];
    if (ka != kb) return ka > kb;
    if (jobs[a].model != jobs[b].model) return jobs[a].model < jobs[b].model;
    const int la = g.h_slen[jobs[a].seq], lb = g.h_slen[jobs[b].seq];
    if (la != lb) return la > lb;
    return a < b;
  });
  auto rowbytes = [&](int j) -> size_t {
    const int m = jobs[j].model;
    if (kind == K_VIT) return (size_t)(g.h_M[m] + 1) * 8;
    if (kind == K_FWD || kind == K_FWDBCK) return (size_t)g.h_Q[m] * 3 * 16;
    return 0;
  };
  auto xmxfloats = [&](int j) -> size_t { return kind == K_FWDBCK ? (size_t)(g.h_slen[jobs[j].seq] + 1) * 2 * NXC : 0; };
  // output offsets (fwdbck): job order
  std::vector<int64_t> ooff;
  size_t nout_f = (size_t)n;
  if (kind == K_FWDBCK) {
    ooff.resize(n);
    size_t o = 0;
    for (int j = 0; j < n; j++) { ooff[j] = (int64_t)o; o += (size_t)3 * (g.h_slen[jobs[j].seq] + 1); }
    nout_f = o;
  }
  uint8_t *dj = (uint8_t *)g.d_jobs;
  if (grow(&dj, &g.jobs_cap, (size_t)n * sizeof(HfJob), "alloc jobs")) return -1;
  g.d_jobs = dj;
  if (grow(&g.d_perm, &g.perm_cap, (size_t)n, "alloc perm")) return -1;
  if (grow(&g.d_fout, &g.fout_cap, nout_f, "alloc fout")) return -1;
  if (grow(&g.d_iout, &g.iout_cap, (size_t)n, "alloc iout")) return -1;
  CK(cudaMemcpyAsync(g.d_jobs, jobs, n * sizeof(HfJob), cudaMemcpyHostToDevice, g.stream), "copy jobs");
  CK(cudaMemcpyAsync(g.d_perm, perm.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream), "copy perm");
  if (kind == K_FWDBCK) {
    if (grow(&g.d_aux2, &g.aux2_cap, (size_t)n, "alloc ooff")) return -1;
    CK(cudaMemcpyAsync(g.d_aux2, ooff.data(), n * sizeof(int64_t), cudaMemcpyHostToDevice, g.stream), "copy ooff");
  }
  const HfModelDesc *md = (const HfModelDesc *)g.d_desc;
  const HfJob *djobs = (const HfJob *)g.d_jobs;
  const float *prof = (const float *)g.d_prof;
  int nwarp = 0;
  while (nwarp < n && var[perm[nwarp]] >= 0) nwarp++;
  // warp kernels: DP rows in registers; chunk only by the special-state scratch (fwdbck), and
  // launch the buckets of a chunk concurrently on the worker streams.
  std::vector<int64_t> xoff;
  int c0 = 0;
  while (c0 < nwarp) {
    size_t xmx = 0;
    xoff.clear();
    int c1 = c0;
    while (c1 < nwarp) {
      const size_t xb = xmxfloats(perm[c1]);
      if (c1 > c0 && (xmx + xb) * 4 > XMX_CAP) break;
      xoff.push_back((int64_t)xmx);
      xmx += xb;
      c1++;
    }
    if (kind == K_FWDBCK) {
      if (grow(&g.d_aux, &g.aux_cap, xoff.size() + 1, "alloc aux")) return -1;
      if (grow(&g.d_xmx, &g.xmx_cap, xmx + 1, "alloc xmx")) return -1;
      CK(cudaMemcpyAsync(g.d_aux, xoff.data(), xoff.size() * sizeof(int64_t), cudaMemcpyHostToDevice, g.stream), "copy aux");
    }
    CK(cudaEventRecord(g.ev, g.stream), "event record");
    int nst = 0;
    for (int r0 = c0; r0 < c1;) {
      const int v = var[perm[r0]];
      int r1 = r0;
      while (r1 < c1 && var[perm[r1]] == v) r1++;
      const int cn = r1 - r0;
      const unsigned nbw = (unsigned)((cn + 3) / 4);
      const int32_t *pp = g.d_perm + r0;
      const int64_t *xo = g.d_aux + (r0 - c0);
      cudaStream_t st = g.ws[nst % 8];
      nst++;
      CK(cudaStreamWaitEvent(st, g.ev, 0), "stream wait");
      const int T = kind == K_VIT ? VIT_TC[v] : FB_T[v];
      switch (kind) {
        case K_VIT:
#define L_VIT(TC) case TC: k_vit_w<TC><<<nbw, 128, 0, st>>>(djobs, pp, cn, md, g.d_prof, g.d_seq, g.d_soff, g.d_slen, g.d_iout); break;
          switch (T) { L_VIT(2) L_VIT(4) L_VIT(6) L_VIT(8) L_VIT(10) L_VIT(12) L_VIT(16) L_VIT(20) L_VIT(24) L_VIT(32) }
#undef L_VIT
          break;
        case K_FWD:
#define L_FWD(T) case T: k_fwd_w<T><<<nbw, 128, 0, st>>>(djobs, pp, cn, md, prof, g.d_seq, g.d_soff, g.d_slen, g.d_fout, g.d_iout); break;
          switch (T) { L_FWD(2) L_FWD(3) L_FWD(4) L_FWD(5) L_FWD(6) L_FWD(7) L_FWD(8) L_FWD(10) L_FWD(12) L_FWD(16) L_FWD(20) L_FWD(24) L_FWD(32) }
#undef L_FWD
          break;
        case K_FWDBCK:
#define L_FB(T) case T: k_fwdbck_w<T><<<nbw, 128, 0, st>>>(djobs, pp, cn, md, prof, g.d_seq, g.d_soff, g.d_slen, g.d_xmx, xo, g.d_fout, g.d_aux2, g.d_iout); break;
          switch (T) { L_FB(2) L_FB(3) L_FB(4) L_FB(5) L_FB(6) L_FB(7) L_FB(8) L_FB(10) L_FB(12) L_FB(16) L_FB(20) L_FB(24) L_FB(32) }
#undef L_FB
          break;
        default:
          break;
      }
      CK(cudaGetLastError(), "launch warp kernel");
      r0 = r1;
    }
    for (int i = 0; i < std::min(nst, 8); i++) CK(cudaStreamSynchronize(g.ws[i]), "sync warp kernels");
    c0 = c1;
  }
  // thread kernels (bias filter; models too wide for the warp kernels)
  std::vector<int64_t> aux;  // per-warp row offsets, then per-thread xmx offsets
  c0 = nwarp;
  while (c0 < n) {
    size_t rows = 0, xmx = 0;
    std::vector<int64_t> rowoff, txoff;
    int c1 = c0;
    while (c1 < n) {
      const int w1 = std::min(n, c1 + 32);
      size_t rb = 0, xb = 0;
      for (int t = c1; t < w1; t++) { rb = std::max(rb, rowbytes(perm[t])); xb += xmxfloats(perm[t]); }
      rb = (rb * 32 + 255) & ~(size_t)255;
      if (c1 > c0 && (rows + rb > ROWS_CAP || (xmx + xb) * 4 > XMX_CAP)) break;
      rowoff.push_back((int64_t)rows);
      for (int t = c1; t < w1; t++) { txoff.push_back((int64_t)xmx); xmx += xmxfloats(perm[t]); }
      rows += rb;
      c1 = w1;
    }
    const int cn = c1 - c0;
    aux.assign(rowoff.begin(), rowoff.end());
    const size_t nw = aux.size();
    aux.insert(aux.end(), txoff.begin(), txoff.end());
    if (grow(&g.d_aux, &g.aux_cap, aux.size() + 1, "alloc aux")) return -1;
    if (rows && grow(&g.d_rows, &g.rows_cap, rows, "alloc rows")) return -1;
    if (xmx && grow(&g.d_xmx, &g.xmx_cap, xmx, "alloc xmx")) return -1;
    CK(cudaMemcpyAsync(g.d_aux, aux.data(), aux.size() * sizeof(int64_t), cudaMemcpyHostToDevice, g.stream), "copy aux");
    const int bs = 128;
    const unsigned nb = (unsigned)((cn + bs - 1) / bs);
    const int32_t *pp = g.d_perm + c0;
    switch (kind) {
      case K_BIAS:
        k_bias<<<nb, bs, 0, g.stream>>>(djobs, pp, cn, md, g.d_seq, g.d_soff, g.d_slen, g.d_fout, g.d_iout);
        break;
      case K_VIT:
        k_vit<<<nb, bs, 0, g.stream>>>(djobs, pp, cn, md, g.d_prof, g.d_seq, g.d_soff, g.d_slen, g.d_rows, g.d_aux, g.d_iout);
        break;
      case K_FWD:
        k_fwd<<<nb, bs, 0, g.stream>>>(djobs, pp, cn, md, (const float4 *)g.d_prof, g.d_seq, g.d_soff, g.d_slen, g.d_rows,
                                       g.d_aux, g.d_fout, g.d_iout);
        break;
      case K_FWDBCK:
        k_fwdbck<<<nb, bs, 0, g.stream>>>(djobs, pp, cn, md, (const float4 *)g.d_prof, g.d_seq, g.d_soff, g.d_slen,
                                          g.d_rows, g.d_aux, g.d_xmx, g.d_aux + nw, g.d_fout, g.d_aux2, g.d_iout);
        break;
    }
    CK(cudaGetLastError(), "launch pipeline kernel");
    CK(cudaStreamSynchronize(g.stream), "sync pipeline kernel");
    c0 = c1;
  }
  if (fo && kind != K_VIT)
    CK(cudaMemcpyAsync(fo, g.d_fout, nout_f * sizeof(float), cudaMemcpyDeviceToHost, g.stream), "copy fout");
  if (io) CK(cudaMemcpyAsync(io, g.d_iout, n * sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream), "copy iout");
  CK(cudaStreamSynchronize(g.stream), "sync outputs");
  return 0;
}

// Bias filter score per job: fs[j], flag[j] (HF_UNCERTAIN -> recompute on the CPU).
extern "C" HF_API int hf_cuda_bias(const HfJob *jobs, int n, float *fs, int32_t *flag) { return run_jobs(K_BIAS, jobs, n, fs, flag); }
// Viterbi filter: xc[j] = final xC word, or 0x7fffffff on overflow.
extern "C" HF_API int hf_cuda_vit(const HfJob *jobs, int n, int32_t *xc) { return run_jobs(K_VIT, jobs, n, nullptr, xc); }
// Forward parser score per job (nats), flag[j] (HF_UNCERTAIN / HF_RANGE -> CPU).
extern "C" HF_API int hf_cuda_fwd(const HfJob *jobs, int n, float *sc, int32_t *flag) { return run_jobs(K_FWD, jobs, n, sc, flag); }
// Forward + Backward + domain decoding: dd = concatenation over jobs of btot[0..L], etot[0..L],
// mocc[0..L]; flag[j] (HF_RANGE -> CPU).
extern "C" HF_API int hf_cuda_fwdbck(const HfJob *jobs, int n, float *dd, int32_t *flag) { return run_jobs(K_FWDBCK, jobs, n, dd, flag); }

#include "hmmer_fast_cuda_region.cuh"
