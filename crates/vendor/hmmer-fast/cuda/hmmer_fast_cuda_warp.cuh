// hmmer-fast CUDA backend, part 3: warp-per-comparison Viterbi, Forward and Backward kernels.
// The whole DP row lives in registers, spread over the 32 lanes of a warp; no DP memory traffic.
// Included by hmmer_fast_cuda_pipe.cuh (uses its helpers and HfModelDesc / HfJob).
//
// Viterbi (16-bit saturating max-plus): lane l owns nodes k = l*tv + 1 .. l*tv + tv. Cells are
// computed exactly as in vit_reference(). The D->D chain within a row is a warp scan: all D
// transitions are <= 0, so the sequential saturating recurrence equals the exact max-plus value
// clamped at -32768, and max-plus is associative.
//
// Forward/Backward (float, striped 4-lane order of C HMMER): lane l = z*8 + b handles SSE lane z
// and striped segments q = b*tw .. b*tw + tw - 1. Every cell operation is the CPU's; the parts
// that are serial in C (xE sums, the D->D passes, the xB sum) run in C's exact order with the
// running value handed from lane to lane.

#define FULLM 0xffffffffu

// Opaque selects: a plain "if (c == dynamic) x = a[c]" chain gets turned back into an indexed
// load, which demotes the register arrays to local memory.
__device__ __forceinline__ int seli(bool p, int a, int b) {
  int r;
  asm("{\n\t.reg .pred q;\n\tsetp.ne.u32 q, %3, 0;\n\tselp.b32 %0, %1, %2, q;\n\t}" : "=r"(r) : "r"(a), "r"(b), "r"((unsigned)p));
  return r;
}
__device__ __forceinline__ float self(bool p, float a, float b) {
  float r;
  asm("{\n\t.reg .pred q;\n\tsetp.ne.u32 q, %3, 0;\n\tselp.f32 %0, %1, %2, q;\n\t}" : "=f"(r) : "f"(a), "f"(b), "r"((unsigned)p));
  return r;
}

// ------------------------------------------------------------------ Viterbi

template <int TC>
__device__ int vit_warp(const HfModelDesc &m, const uint8_t *blob, int mv, const uint8_t *dsq, int L, int lane) {
  const int tv = m.tv, M = m.M;
  const int4 *tr = (const int4 *)(blob + m.wvt);
  const int16_t *em = (const int16_t *)(blob + m.wve);
  int Mv[TC], Iv[TC], Dv[TC];
  bool val[TC];
#pragma unroll
  for (int c = 0; c < TC; c++) {
    val[c] = c < tv && lane * tv + c + 1 <= M;
    Mv[c] = VNEG; Iv[c] = VNEG; Dv[c] = VNEG;
  }
  const int xn = 12000;
  int xb = (int16_t)(xn + mv);
  int xj = VNEG, xc = VNEG;
  for (int i = 1; i <= L; i++) {
    const int x = dsq[i];
    int lm = VNEG, li = VNEG, ld = VNEG;
#pragma unroll
    for (int c = 0; c < TC; c++) {
      const bool p = c == tv - 1;
      lm = seli(p, Mv[c], lm); li = seli(p, Iv[c], li); ld = seli(p, Dv[c], ld);
    }
    int mp = __shfl_up_sync(FULLM, lm, 1), ip = __shfl_up_sync(FULLM, li, 1), dp = __shfl_up_sync(FULLM, ld, 1);
    if (lane == 0) { mp = VNEG; ip = VNEG; dp = VNEG; }
    int xe = VNEG;
    int dloc = VNEG, S = 0;
    int pref[TC];
#pragma unroll
    for (int c = 0; c < TC; c++) {
      pref[c] = 0;
      if (val[c]) {
        const int4 tw = __ldg(&tr[c * 32 + lane]);
        const int bm = (int16_t)(tw.x & 0xffff), mm = (int16_t)(tw.x >> 16);
        const int im = (int16_t)(tw.y & 0xffff), dm = (int16_t)(tw.y >> 16);
        const int tmd = (int16_t)(tw.z & 0xffff), mi = (int16_t)(tw.z >> 16);
        const int ii = (int16_t)(tw.w & 0xffff), dd = (int16_t)(tw.w >> 16);
        int sv = sat16(xb + bm);
        sv = max(sv, sat16(mp + mm));
        sv = max(sv, sat16(ip + im));
        sv = max(sv, sat16(dp + dm));
        sv = sat16(sv + (int)__ldg(&em[(x * tv + c) * 32 + lane]));
        xe = max(xe, sv);
        mp = Mv[c]; ip = Iv[c]; dp = Dv[c];
        Iv[c] = max(sat16(mp + mi), sat16(ip + ii));
        Mv[c] = sv;
        // D entering this node, assuming D = -32768 entering the lane's first node
        Dv[c] = dloc;
        pref[c] = S;
        dloc = max(sat16(sv + tmd), sat16(dloc + dd));
        S += dd;
      }
    }
    // carry into each lane: f_l(x) = max(A_l, x + S_l), composed over lanes 0..l-1
    int A = dloc, Sc = S;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int Ap = __shfl_up_sync(FULLM, A, off), Sp = __shfl_up_sync(FULLM, Sc, off);
      if (lane >= off) { A = max(A, Ap + Sc); Sc = Sp + Sc; }
    }
    int cin = __shfl_up_sync(FULLM, A, 1);
    if (lane == 0) cin = VNEG;
    cin = max(cin, VNEG);
#pragma unroll
    for (int c = 0; c < TC; c++)
      if (val[c]) Dv[c] = max(Dv[c], max(cin + pref[c], VNEG));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) xe = max(xe, __shfl_xor_sync(FULLM, xe, off));
    if (xe >= 32767) return 0x7fffffff;
    xc = (int16_t)max(xc, xe + m.e_move);
    xj = (int16_t)max(xj, xe + m.e_loop);
    xb = (int16_t)max(xj + mv, xn + mv);
  }
  return xc;
}

template <int TC>
__global__ void __launch_bounds__(128) k_vit_w(const HfJob *__restrict__ jobs, const int32_t *__restrict__ perm, int n,
                                               const HfModelDesc *__restrict__ md, const uint8_t *__restrict__ blob,
                                               const uint8_t *__restrict__ seq, const int64_t *__restrict__ soff,
                                               const int32_t *__restrict__ slen, int32_t *__restrict__ out) {
  const int w = blockIdx.x * 4 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (w >= n) return;
  const int j = perm[w];
  const HfJob jb = jobs[j];
  const int r = vit_warp<TC>(md[jb.model], blob, __float_as_int(jb.f[0]), seq + soff[jb.seq], slen[jb.seq], lane);
  if (lane == 0) out[j] = r;
}

// ------------------------------------------------------------------ Forward / Backward

struct WCtx {
  const float *wt;
  int tw, Q, M;
  int lane, z, b, bq, cq, cl, zb;
  float pmove, ploop, emove, eloop;
};

__device__ __forceinline__ WCtx wctx(const HfModelDesc &m, const float *prof, const HfJob &jb, int lane) {
  WCtx w;
  w.wt = prof + m.wfb;
  w.tw = m.tw;
  w.Q = m.Q;
  w.M = m.M;
  w.lane = lane;
  w.z = lane >> 3;
  w.b = lane & 7;
  w.zb = lane & ~7;
  w.bq = (m.Q - 1) / m.tw;
  w.cq = (m.Q - 1) % m.tw;
  w.cl = (w.b == w.bq) ? w.cq : (m.tw - 1);
  w.pmove = jb.f[0];
  w.ploop = jb.f[1];
  w.emove = m.xe_move;
  w.eloop = m.xe_loop;
  return w;
}

// table row r (0..6 transitions in tfv order, 7 = DD, 8 + x = emissions) at cell c of this lane
#define WT(r, c) __ldg(&w.wt[((size_t)(r) * w.tw + (c)) * 32 + w.lane])
#define WR_DD 7
#define WR_EM 8

// Value at striped position "q + 1" for this lane's last cell, given every lane's value at
// its cell 0: the next lane of the same z, or (for q = Q-1) cell 0 of z+1 (0 for z = 3).
__device__ __forceinline__ float wnext(const WCtx &w, float v0) {
  const int src = (w.b < w.bq) ? w.lane + 1 : ((w.z < 3) ? w.zb + 8 : w.lane);
  const float r = __shfl_sync(FULLM, v0, src);
  return (w.b >= w.bq && w.z == 3) ? 0.f : r;
}

// hsum of the four z lanes' running values (C: esl_sse_hsum_ps)
__device__ __forceinline__ float whsum(float acc) {
  const float a0 = __shfl_sync(FULLM, acc, 0), a1 = __shfl_sync(FULLM, acc, 8);
  const float a2 = __shfl_sync(FULLM, acc, 16), a3 = __shfl_sync(FULLM, acc, 24);
  return fa(fa(a0, a1), fa(a2, a3));
}

// FMAT: also store every DP row (after its rescaling) in the CPU's Omx layout,
// MAT[((i*3Q + 3q + s) * 4) + z] for s = M, D, I (forward(do_full = true)).
template <int T, bool STORE, bool FMAT = false>
__device__ float fwd_warp(const WCtx &w, const uint8_t *dsq, int L, float *X, int &flag, float *MAT = nullptr) {
  float Mv[T], Dv[T], Iv[T], ddv[T];
  bool val[T];
#pragma unroll
  for (int c = 0; c < T; c++) {
    val[c] = c < w.tw && w.b * w.tw + c < w.Q;
    Mv[c] = 0.f; Dv[c] = 0.f; Iv[c] = 0.f;
    ddv[c] = val[c] ? WT(WR_DD, c) : 0.f;
  }
  float xe = 0.f, xn = 1.f, xj = 0.f, xb = w.pmove, xc = 0.f;
  if (FMAT) {
#pragma unroll
    for (int c = 0; c < T; c++)
      if (val[c]) {
        float *cell = MAT + (size_t)(3 * (w.b * w.tw + c)) * 4 + w.z;
        cell[0] = 0.f; cell[4] = 0.f; cell[8] = 0.f;
      }
  }
  if (STORE && w.lane == 0) { X[X_E] = xe; X[X_N] = xn; X[X_J] = xj; X[X_B] = xb; X[X_C] = xc; X[X_SCALE] = 1.0f; }
  float totscale = 0.f;
  for (int i = 1; i <= L; i++) {
    const int x = dsq[i];
    float lm = 0.f, ld = 0.f, li = 0.f;
#pragma unroll
    for (int c = 0; c < T; c++) {
      const bool p = c == w.cl;
      lm = self(p, Mv[c], lm); ld = self(p, Dv[c], ld); li = self(p, Iv[c], li);
    }
    const int src = w.b > 0 ? w.lane - 1 : (w.z > 0 ? w.zb - 8 + w.bq : w.lane);
    float mpv = __shfl_sync(FULLM, lm, src), dpv = __shfl_sync(FULLM, ld, src), ipv = __shfl_sync(FULLM, li, src);
    if (w.lane == 0) { mpv = 0.f; dpv = 0.f; ipv = 0.f; }
    float dcv = 0.f;
#pragma unroll
    for (int c = 0; c < T; c++) {
      if (val[c]) {
        float sv = fm(xb, WT(T_BM, c));
        sv = fa(sv, fm(mpv, WT(T_MM, c)));
        sv = fa(sv, fm(ipv, WT(T_IM, c)));
        sv = fa(sv, fm(dpv, WT(T_DM, c)));
        sv = fm(sv, WT(WR_EM + x, c));
        mpv = Mv[c]; dpv = Dv[c]; ipv = Iv[c];
        Mv[c] = sv;
        Dv[c] = dcv;
        dcv = fm(sv, WT(T_MD, c));
        Iv[c] = fa(fm(mpv, WT(T_MI, c)), fm(ipv, WT(T_II, c)));
      }
    }
    {
      const float dprev = __shfl_up_sync(FULLM, dcv, 1);
      if (w.b > 0) Dv[0] = dprev;  // C: D(q) = M(q-1) * t(MD); D(0) = 0 for b = 0
    }
    float dc = __shfl_sync(FULLM, dcv, w.z > 0 ? w.zb - 8 + w.bq : 0);
    if (w.z == 0) dc = 0.f;
    // two independent serial chains in q order: xE (M part) and the first D->D pass
    float acc = 0.f;
#pragma unroll
    for (int s = 0; s < 8; s++) {
      if (w.b == s) {
#pragma unroll
        for (int c = 0; c < T; c++)
          if (val[c]) {
            acc = fa(acc, Mv[c]);
            const float v = fa(dc, Dv[c]);
            Dv[c] = v;
            dc = fm(v, ddv[c]);
          }
      }
      acc = __shfl_sync(FULLM, acc, w.zb + s);
      dc = __shfl_sync(FULLM, dc, w.zb + s);
    }
    // passes 2..4
    for (int jj = 1; jj < 4; jj++) {
      const float in = __shfl_sync(FULLM, dc, w.z > 0 ? w.zb - 8 : 0);
      dc = w.z > 0 ? in : 0.f;
      if (!__any_sync(FULLM, dc > 0.f)) break;
      bool ch = false;
#pragma unroll
      for (int s = 0; s < 8; s++) {
        if (w.b == s) {
#pragma unroll
          for (int c = 0; c < T; c++)
            if (val[c]) {
              const float o = Dv[c];
              const float sv = fa(dc, o);
              ch |= sv > o;
              Dv[c] = sv;
              dc = fm(dc, ddv[c]);
            }
        }
        dc = __shfl_sync(FULLM, dc, w.zb + s);
      }
      if (w.M >= 100 && !__any_sync(FULLM, ch)) break;
    }
    // xE, D part
#pragma unroll
    for (int s = 0; s < 8; s++) {
      if (w.b == s) {
#pragma unroll
        for (int c = 0; c < T; c++)
          if (val[c]) acc = fa(Dv[c], acc);
      }
      acc = __shfl_sync(FULLM, acc, w.zb + s);
    }
    xe = whsum(acc);
    xn = fm(xn, w.ploop);
    xc = fa(fm(xc, w.ploop), fm(xe, w.emove));
    xj = fa(fm(xj, w.ploop), fm(xe, w.eloop));
    xb = fa(fm(xj, w.pmove), fm(xn, w.pmove));
    float *xr = X + (size_t)i * NXC;
    if (xe > 1.0e4f) {
      xn = fdv(xn, xe);
      xc = fdv(xc, xe);
      xj = fdv(xj, xe);
      xb = fdv(xb, xe);
      float sc = 0.f;
      if (w.lane == 0) {
        sc = narrow(1.0 / (double)xe);
        if (STORE) xr[X_SCALE] = xe;
        if (!STORE) {
          const double tt = (double)totscale, y = log((double)xe);
          totscale = cert_f32(tt + y, fmax(fabs(tt), fabs(y)), flag);
        }
      }
      sc = __shfl_sync(FULLM, sc, 0);
#pragma unroll
      for (int c = 0; c < T; c++) { Mv[c] = fm(Mv[c], sc); Dv[c] = fm(Dv[c], sc); Iv[c] = fm(Iv[c], sc); }
      xe = 1.0f;
    } else if (STORE && w.lane == 0) {
      xr[X_SCALE] = 1.0f;
    }
    if (STORE && w.lane == 0) { xr[X_E] = xe; xr[X_N] = xn; xr[X_J] = xj; xr[X_B] = xb; xr[X_C] = xc; }
    if (FMAT) {
      float *row = MAT + (size_t)i * 3 * w.Q * 4;
#pragma unroll
      for (int c = 0; c < T; c++)
        if (val[c]) {
          float *cell = row + (size_t)(3 * (w.b * w.tw + c)) * 4 + w.z;
          cell[0] = Mv[c]; cell[4] = Dv[c]; cell[8] = Iv[c];
        }
    }
  }
  if (isnan(xc) || (L > 0 && xc == 0.0f) || isinf(xc)) { flag |= HF_RANGE; return 0.f; }
  if (!STORE && w.lane == 0) {
    const double tt = (double)totscale, y = log((double)fm(xc, w.pmove));
    return cert_f32(tt + y, fmax(fabs(tt), fabs(y)), flag);
  }
  return 0.f;
}

// The three D->D passes of backward rows (reverse q order), carry in from z+1.
template <int T>
__device__ __forceinline__ void bck_dd_passes(const WCtx &w, const bool *val, const float *ddv, float *Dv, float dcv) {
  for (int jj = 1; jj < 4; jj++) {
    const float in = __shfl_sync(FULLM, dcv, w.z < 3 ? w.zb + 8 : 0);
    dcv = w.z < 3 ? in : 0.f;
    if (!__any_sync(FULLM, dcv > 0.f)) break;
#pragma unroll
    for (int s = 7; s >= 0; s--) {
      if (w.b == s) {
#pragma unroll
        for (int c = T - 1; c >= 0; c--)
          if (val[c]) { dcv = fm(dcv, ddv[c]); Dv[c] = fa(Dv[c], dcv); }
      }
      dcv = __shfl_sync(FULLM, dcv, w.zb + s);
    }
  }
}

// M(q) += D(q+1) * t(MD, q), D(q+1) of q = Q-1 being D(0) of z+1.
template <int T>
__device__ __forceinline__ void bck_md_fix(const WCtx &w, const bool *val, float *Mv, const float *Dv) {
  const float dn = wnext(w, Dv[0]);
#pragma unroll
  for (int c = 0; c < T; c++) {
    if (val[c]) {
      float dnx = dn;
      if (c + 1 < T && c != w.cl) dnx = Dv[c + 1];
      Mv[c] = fa(Mv[c], fm(dnx, WT(T_MD, c)));
    }
  }
}

template <int T>
__device__ bool bck_warp(const WCtx &w, const uint8_t *dsq, int L, const float *FX, float *BX, int &flag) {
  float Mv[T], Dv[T], Iv[T];
  bool val[T];
#pragma unroll
  for (int c = 0; c < T; c++) val[c] = c < w.tw && w.b * w.tw + c < w.Q;
  float ddv[T];
#pragma unroll
  for (int c = 0; c < T; c++) ddv[c] = val[c] ? WT(WR_DD, c) : 0.f;
  float xj = 0.f, xb = 0.f, xn = 0.f;
  float xc = w.pmove;
  float xe = fm(xc, w.emove);
#pragma unroll
  for (int c = 0; c < T; c++) { Mv[c] = xe; Dv[c] = xe; Iv[c] = 0.f; }
  {
    // pass 1, reverse: dcv = dpv * dd; D += dcv; dpv = D. Carry in: D(Q-1) of z+1 (= xe), 0 for z = 3.
    float dp = w.z < 3 ? xe : 0.f, dcv = 0.f;
#pragma unroll
    for (int s = 7; s >= 0; s--) {
      if (w.b == s) {
#pragma unroll
        for (int c = T - 1; c >= 0; c--)
          if (val[c]) { dcv = fm(dp, ddv[c]); const float v = fa(Dv[c], dcv); Dv[c] = v; dp = v; }
      }
      dp = __shfl_sync(FULLM, dp, w.zb + s);
      dcv = __shfl_sync(FULLM, dcv, w.zb + s);
    }
    bck_dd_passes<T>(w, val, ddv, Dv, dcv);
    bck_md_fix<T>(w, val, Mv, Dv);
    const float scl = FX[(size_t)L * NXC + X_SCALE];
    if (scl > 1.0f) {
      xe = fdv(xe, scl);
      xn = fdv(xn, scl);
      xc = fdv(xc, scl);
      xj = fdv(xj, scl);
      xb = fdv(xb, scl);
      float sv = 0.f;
      if (w.lane == 0) sv = narrow(1.0 / (double)scl);
      sv = __shfl_sync(FULLM, sv, 0);
#pragma unroll
      for (int c = 0; c < T; c++) { Mv[c] = fm(Mv[c], sv); Dv[c] = fm(Dv[c], sv); Iv[c] = fm(Iv[c], sv); }
    }
    if (w.lane == 0) {
      float *xr = BX + (size_t)L * NXC;
      xr[X_SCALE] = scl;
      xr[X_E] = xe; xr[X_N] = xn; xr[X_J] = xj; xr[X_B] = xb; xr[X_C] = xc;
    }
  }
  bool has_own = false;
  const float mmn0 = wnext(w, WT(T_MM, 0)), imn0 = wnext(w, WT(T_IM, 0)), dmn0 = wnext(w, WT(T_DM, 0));
  for (int i = L - 1; i >= 1; i--) {
    const int x1 = dsq[i + 1];
    float EE[T], EB[T];
#pragma unroll
    for (int c = 0; c < T; c++) {
      EE[c] = val[c] ? fm(Mv[c], WT(WR_EM + x1, c)) : 0.f;
      EB[c] = val[c] ? fm(EE[c], WT(T_BM, c)) : 0.f;
    }
    const float een = wnext(w, EE[0]);
#pragma unroll
    for (int c = 0; c < T; c++) {
      if (val[c]) {
        float E = een, mmn = mmn0, imn = imn0, dmn = dmn0;
        if (c + 1 < T && c != w.cl) { E = EE[c + 1]; mmn = WT(T_MM, c + 1); imn = WT(T_IM, c + 1); dmn = WT(T_DM, c + 1); }
        const float ipv = Iv[c];
        Iv[c] = fa(fm(ipv, WT(T_II, c)), fm(E, imn));
        Dv[c] = fm(E, dmn);
        Mv[c] = fa(fm(ipv, WT(T_MI, c)), fm(E, mmn));
      }
    }
    float acc = 0.f;
#pragma unroll
    for (int s = 7; s >= 0; s--) {
      if (w.b == s) {
#pragma unroll
        for (int c = T - 1; c >= 0; c--)
          if (val[c]) acc = fa(acc, EB[c]);
      }
      acc = __shfl_sync(FULLM, acc, w.zb + s);
    }
    xb = whsum(acc);
    xc = fm(xc, w.ploop);
    xj = fa(fm(xb, w.pmove), fm(xj, w.ploop));
    xn = fa(fm(xb, w.pmove), fm(xn, w.ploop));
    xe = fa(fm(xc, w.emove), fm(xj, w.eloop));
    {
      float dp = __shfl_sync(FULLM, fa(Dv[0], xe), w.z < 3 ? w.zb + 8 : 0);
      if (w.z == 3) dp = 0.f;
      float dcv = 0.f;
#pragma unroll
      for (int s = 7; s >= 0; s--) {
        if (w.b == s) {
#pragma unroll
          for (int c = T - 1; c >= 0; c--)
            if (val[c]) {
              dcv = fm(dp, ddv[c]);
              const float v = fa(Dv[c], fa(dcv, xe));
              Dv[c] = v;
              dp = v;
              Mv[c] = fa(Mv[c], xe);
            }
        }
        dp = __shfl_sync(FULLM, dp, w.zb + s);
        dcv = __shfl_sync(FULLM, dcv, w.zb + s);
      }
      bck_dd_passes<T>(w, val, ddv, Dv, dcv);
    }
    bck_md_fix<T>(w, val, Mv, Dv);
    if ((double)xb > 1.0e16) has_own = true;
    const float s = has_own ? (xb > 1.0e4f ? xb : 1.0f) : FX[(size_t)i * NXC + X_SCALE];
    if (s > 1.0f) {
      xe = fdv(xe, s);
      xn = fdv(xn, s);
      xj = fdv(xj, s);
      xb = fdv(xb, s);
      xc = fdv(xc, s);
      float sv = 0.f;
      if (w.lane == 0) sv = narrow(1.0 / (double)s);
      sv = __shfl_sync(FULLM, sv, 0);
#pragma unroll
      for (int c = 0; c < T; c++) { Mv[c] = fm(Mv[c], sv); Dv[c] = fm(Dv[c], sv); Iv[c] = fm(Iv[c], sv); }
    }
    if (w.lane == 0) {
      float *xr = BX + (size_t)i * NXC;
      xr[X_SCALE] = s;
      xr[X_E] = xe; xr[X_N] = xn; xr[X_J] = xj; xr[X_B] = xb; xr[X_C] = xc;
    }
  }
  {
    const int x1 = dsq[1];
    float EB[T];
#pragma unroll
    for (int c = 0; c < T; c++) EB[c] = val[c] ? fm(fm(Mv[c], WT(WR_EM + x1, c)), WT(T_BM, c)) : 0.f;
    float acc = 0.f;
#pragma unroll
    for (int s = 0; s < 8; s++) {
      if (w.b == s) {
#pragma unroll
        for (int c = 0; c < T; c++)
          if (val[c]) acc = fa(acc, EB[c]);
      }
      acc = __shfl_sync(FULLM, acc, w.zb + s);
    }
    xb = whsum(acc);
    xn = fa(fm(xb, w.pmove), fm(xn, w.ploop));
    if (w.lane == 0) { BX[X_B] = xb; BX[X_C] = 0.f; BX[X_J] = 0.f; BX[X_N] = xn; BX[X_E] = 0.f; BX[X_SCALE] = 1.0f; }
  }
  if (isnan(xn) || (L > 0 && xn == 0.0f) || isinf(xn)) flag |= HF_RANGE;
  return has_own;
}

template <int T>
__global__ void __launch_bounds__(128) k_fwd_w(const HfJob *__restrict__ jobs, const int32_t *__restrict__ perm, int n,
                                               const HfModelDesc *__restrict__ md, const float *__restrict__ prof,
                                               const uint8_t *__restrict__ seq, const int64_t *__restrict__ soff,
                                               const int32_t *__restrict__ slen, float *__restrict__ out,
                                               int32_t *__restrict__ oflag) {
  const int wi = blockIdx.x * 4 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (wi >= n) return;
  const int j = perm[wi];
  const HfJob jb = jobs[j];
  const WCtx w = wctx(md[jb.model], prof, jb, lane);
  int flag = 0;
  const float sc = fwd_warp<T, false>(w, seq + soff[jb.seq], slen[jb.seq], nullptr, flag);
  if (lane == 0) { out[j] = sc; oflag[j] = flag; }
}

template <int T>
__global__ void __launch_bounds__(128) k_fwdbck_w(const HfJob *__restrict__ jobs, const int32_t *__restrict__ perm, int n,
                                                  const HfModelDesc *__restrict__ md, const float *__restrict__ prof,
                                                  const uint8_t *__restrict__ seq, const int64_t *__restrict__ soff,
                                                  const int32_t *__restrict__ slen, float *__restrict__ xscr,
                                                  const int64_t *__restrict__ xoff, float *__restrict__ out,
                                                  const int64_t *__restrict__ ooff, int32_t *__restrict__ oflag) {
  const int wi = blockIdx.x * 4 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (wi >= n) return;
  const int j = perm[wi];
  const HfJob jb = jobs[j];
  const WCtx w = wctx(md[jb.model], prof, jb, lane);
  const uint8_t *dsq = seq + soff[jb.seq];
  const int L = slen[jb.seq];
  float *FX = xscr + xoff[wi];
  float *BX = FX + (size_t)(L + 1) * NXC;
  int flag = 0;
  fwd_warp<T, true>(w, dsq, L, FX, flag);
  flag &= HF_RANGE;
  __syncwarp();
  bool own = false;
  if (!flag) own = bck_warp<T>(w, dsq, L, FX, BX, flag);
  __syncwarp();
  if (lane == 0) {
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
        float njcp = fm(fm(fm(fp[X_N], bi[X_N]), w.ploop), sp);
        njcp = fa(njcp, fm(fm(fm(fp[X_J], bi[X_J]), w.ploop), sp));
        njcp = fa(njcp, fm(fm(fm(fp[X_C], bi[X_C]), w.ploop), sp));
        mocc[i] = narrow(1.0 - (double)njcp);
      }
      if (isinf(sp)) flag |= HF_RANGE;
    }
    oflag[j] = flag;
  }
}

#undef WT
