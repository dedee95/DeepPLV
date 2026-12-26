// hmmer-fast CUDA backend, part 4: warp-cooperative region trace ensembles of domain definition.
// Included by hmmer_fast_cuda_pipe.cuh after the warp kernels.
//
// For a multidomain region dsq[ireg .. ireg+lr-1]:
//  * k_regfwd_w<T>: warp-per-region Forward (fwd_warp with full-matrix store, CPU Omx layout);
//  * k_sto_w: warp-per-region (32 threads) stochastic tracebacks:
//      - lane 0 walks the trace with division-free choose2/choose4 and incremental (q, r)
//        (exact fallback within 1e-5 of a cumulative boundary);
//      - select_e runs 32-lane coalesced warp prefix scan in double (exact sequential fallback
//        within 1e-11 of roll);
//      - null2 uses a 4-slot exact per-warp domain cache (verified by parallel 32-lane equality)
//        and computes misses 20-way in parallel across lanes 0..19 (exact ascending-q lane order),
//        plus 32-way parallel n2[p] accumulation and gap +1.0 updates.

struct HfRegJob {
  int32_t model, seq;  // model in the uploaded block, sequence in the current batch
  int32_t ireg, lr;    // region dsq[ireg .. ireg+lr-1] (1-based)
  float f[4];          // pmove, ploop (multihit, full target length), emove, eloop
  uint32_t x0;         // LCG state after reseeding
  int32_t cap;         // sampled-domain capacity
};
static_assert(sizeof(HfRegJob) == 40, "HfRegJob layout");

#define RG_K 20
#define RG_KP 29
#define RG_NSAMPLES 200
#define RG_NDMAX 96
#define RG_OVERFLOW 4
#define RG_CACHE_SLOTS 4

__constant__ uint32_t c_degmask[RG_KP];  // bit i set: residue i is a member of degenerate code x
__constant__ int32_t c_ndegen[RG_KP];

enum { ST_M = 1, ST_D = 2, ST_I = 3, ST_S = 4, ST_N = 5, ST_B = 6, ST_E = 7, ST_C = 8, ST_T = 9, ST_J = 10 };

__device__ __forceinline__ float fs(float a, float b) { float r; asm("sub.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }

template <int T>
__global__ void __launch_bounds__(128) k_regfwd_w(const HfRegJob *__restrict__ jobs, const int32_t *__restrict__ perm, int n,
                                                  const HfModelDesc *__restrict__ md, const float *__restrict__ prof,
                                                  const uint8_t *__restrict__ seq, const int64_t *__restrict__ soff,
                                                  float *__restrict__ mat, const int64_t *__restrict__ moff,
                                                  float *__restrict__ xmx, const int64_t *__restrict__ xoff,
                                                  int32_t *__restrict__ oflag) {
  const int wi = blockIdx.x * 4 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (wi >= n) return;
  const int j = perm[wi];
  const HfRegJob rj = jobs[j];
  HfJob jb;
  jb.model = rj.model;
  jb.seq = rj.seq;
  jb.f[0] = rj.f[0];
  jb.f[1] = rj.f[1];
  WCtx w = wctx(md[rj.model], prof, jb, lane);
  w.emove = rj.f[2];
  w.eloop = rj.f[3];
  int flag = 0;
  const uint8_t *dsq = seq + soff[rj.seq] + (rj.ireg - 1);
  fwd_warp<T, true, true>(w, dsq, rj.lr, xmx + xoff[j], flag, mat + moff[j]);
  if (lane == 0) oflag[j] = flag & HF_RANGE;
}

struct RgCtx {
  const float *__restrict__ tf, *__restrict__ rf, *__restrict__ rft;  // tfv / rfv / coalesced rft[(q*4+z)*20 + x]
  const float *__restrict__ mf, *__restrict__ x;   // region matrix and special rows
  int Q;
  float pmove, ploop, emove, eloop;
};

#define RG_C(i, q, s, r) __ldg(&c.mf[((size_t)(i) * 3 * c.Q + 3 * (q) + (s)) * 4 + (r)])
#define RG_V(i, q, s) __ldg(&((const float4 *)c.mf)[(size_t)(i) * 3 * c.Q + 3 * (q) + (s)])
#define RG_T(q, t, r) __ldg(&c.tf[(7 * (q) + (t)) * 4 + (r)])
#define RG_DD(q, r) __ldg(&c.tf[(7 * c.Q + (q)) * 4 + (r)])
#define RG_X(i, s) __ldg(&c.x[(size_t)(i) * NXC + (s)])

__device__ __forceinline__ double rg_rnd(uint32_t &x) {
  x = x * 69069u + 1u;
  return (double)x * 0x1p-32;  // exact: same as x / 2^32
}

// esl_vec_FNorm (Kahan sum)
__device__ __forceinline__ void rg_fnorm(float *v, int n) {
  float sum = 0.f, cc = 0.f;
  for (int i = 0; i < n; i++) {
    const float y = fs(v[i], cc);
    const float t = fa(sum, y);
    cc = fs(fs(t, sum), y);
    sum = t;
  }
  if (sum != 0.f) {
    for (int i = 0; i < n; i++) v[i] = fdv(v[i], sum);
  } else {
    const float u = narrow(__ddiv_rn(1.0, (double)(float)n));
    for (int i = 0; i < n; i++) v[i] = u;
  }
}

// esl_rnd_FChoose with roll already drawn; -1 if nothing chosen
__device__ __forceinline__ int rg_fchoose_roll(double roll, const float *p, int n) {
  double norm = 0.0, sum = 0.0;
  for (int i = 0; i < n; i++) norm = __dadd_rn(norm, (double)p[i]);
  for (int i = 0; i < n; i++) {
    sum = __dadd_rn(sum, (double)p[i]);
    if (roll < __ddiv_rn(sum, norm)) return i;
  }
  return -1;
}

// Exact division-free fast path for 2-way esl_vec_FNorm + esl_rnd_FChoose
__device__ __forceinline__ int rg_choose2(uint32_t &x, float p0, float p1) {
  const double roll = rg_rnd(x);
  const double c0 = (double)p0;
  const double acc = __dadd_rn(c0, (double)p1);
  const double rs = __dmul_rn(roll, acc);
  const double tol = 1e-5 * acc;
  if (rs < c0 - tol) return 0;
  if (rs > c0 + tol) return 1;
  float p[2] = {p0, p1};
  rg_fnorm(p, 2);
  return rg_fchoose_roll(roll, p, 2);
}

// Exact division-free fast path for 4-way esl_vec_FNorm + esl_rnd_FChoose
__device__ __forceinline__ int rg_choose4(uint32_t &x, float p0, float p1, float p2, float p3) {
  const double roll = rg_rnd(x);
  const double c0 = (double)p0;
  const double c1 = __dadd_rn(c0, (double)p1);
  const double c2 = __dadd_rn(c1, (double)p2);
  const double acc = __dadd_rn(c2, (double)p3);
  const double rs = __dmul_rn(roll, acc);
  const double tol = 1e-5 * acc;
  if (rs > c0 + tol && rs < c1 - tol) return 1;
  if (acc > 0.0 && isfinite(acc)) {
    if (fabs(rs - c0) > tol && fabs(rs - c1) > tol && fabs(rs - c2) > tol) {
      return (rs >= c0) + (rs >= c1) + (rs >= c2);
    }
  }
  float p[4] = {p0, p1, p2, p3};
  rg_fnorm(p, 4);
  return rg_fchoose_roll(roll, p, 4);
}

__device__ __forceinline__ int rg_select_m(const RgCtx &c, uint32_t &x, int i, int q, int r) {
  const float xb = RG_X(i - 1, X_B);
  float mp, dp, ip;
  if (q > 0) {
    mp = RG_C(i - 1, q - 1, 0, r);
    dp = RG_C(i - 1, q - 1, 1, r);
    ip = RG_C(i - 1, q - 1, 2, r);
  } else if (r > 0) {
    mp = RG_C(i - 1, c.Q - 1, 0, r - 1);
    dp = RG_C(i - 1, c.Q - 1, 1, r - 1);
    ip = RG_C(i - 1, c.Q - 1, 2, r - 1);
  } else {
    mp = 0.f; dp = 0.f; ip = 0.f;
  }
  const int ch = rg_choose4(x, fm(xb, RG_T(q, T_BM, r)), fm(mp, RG_T(q, T_MM, r)), fm(ip, RG_T(q, T_IM, r)), fm(dp, RG_T(q, T_DM, r)));
  const int st[4] = {ST_B, ST_M, ST_I, ST_D};
  return ch < 0 ? -1 : st[ch];
}

__device__ __forceinline__ int rg_select_d(const RgCtx &c, uint32_t &x, int i, int q, int r) {
  float mp, dp, tmd, tdd;
  if (q > 0) {
    mp = RG_C(i, q - 1, 0, r); dp = RG_C(i, q - 1, 1, r); tmd = RG_T(q - 1, T_MD, r); tdd = RG_DD(q - 1, r);
  } else if (r > 0) {
    mp = RG_C(i, c.Q - 1, 0, r - 1); dp = RG_C(i, c.Q - 1, 1, r - 1); tmd = RG_T(c.Q - 1, T_MD, r - 1); tdd = RG_DD(c.Q - 1, r - 1);
  } else {
    mp = 0.f; dp = 0.f; tmd = 0.f; tdd = 0.f;
  }
  const int ch = rg_choose2(x, fm(mp, tmd), fm(dp, tdd));
  return ch < 0 ? -1 : (ch == 0 ? ST_M : ST_D);
}

__device__ __forceinline__ int rg_select_i(const RgCtx &c, uint32_t &x, int i, int q, int r) {
  const int ch = rg_choose2(x, fm(RG_C(i - 1, q, 0, r), RG_T(q, T_MI, r)), fm(RG_C(i - 1, q, 2, r), RG_T(q, T_II, r)));
  return ch < 0 ? -1 : (ch == 0 ? ST_M : ST_I);
}

__device__ __forceinline__ int rg_select_2(uint32_t &x, float a, float b, int s0, int s1) {
  const int ch = rg_choose2(x, a, b);
  return ch < 0 ? -1 : (ch == 0 ? s0 : s1);
}

// Exact sequential fallback for select_e when roll lands within 1e-11 of a warp-scan prefix sum.
__device__ int rg_select_e_exact(const RgCtx &c, double roll, int i, int &k) {
  const float xev = narrow(__ddiv_rn(1.0, (double)RG_X(i, X_E)));
  double sum = 0.0;
  for (int pass = 0; pass < 4; pass++) {
    for (int q = 0; q < c.Q; q++) {
      const float4 mv = RG_V(i, q, 0);
      const float4 dv = RG_V(i, q, 1);
      const float u[8] = {fm(mv.x, xev), fm(mv.y, xev), fm(mv.z, xev), fm(mv.w, xev),
                          fm(dv.x, xev), fm(dv.y, xev), fm(dv.z, xev), fm(dv.w, xev)};
#pragma unroll
      for (int e = 0; e < 8; e++) {
        sum = __dadd_rn(sum, (double)u[e]);
        if (roll < sum) {
          k = (e & 3) * c.Q + q + 1;
          return e < 4 ? ST_M : ST_D;
        }
      }
    }
    if (!(sum > 0.0)) break;
  }
  return -1;
}

// 32-lane coalesced warp-parallel select_e: evaluates 4 striped q-segments (32 floats) per step
// in exact C order (q, M0..3, D0..3). Falls back to exact sequential scan if within 1e-11 of roll.
__device__ int rg_select_e_warp(const RgCtx &c, double roll, int i, int lane, int &k_out) {
  const float xev = narrow(__ddiv_rn(1.0, (double)RG_X(i, X_E)));
  const size_t row_base = (size_t)i * 3 * c.Q * 4;
  const int qoff = lane >> 3;       // 0..3
  const int is_d = (lane >> 2) & 1; // 0 = M, 1 = D
  const int r = lane & 3;           // 0..3
  double sum = 0.0;
  for (int pass = 0; pass < 4; pass++) {
    for (int q0 = 0; q0 < c.Q; q0 += 4) {
      const int q = q0 + qoff;
      const bool valid = q < c.Q;
      double val = 0.0;
      if (valid) {
        const float cell = __ldg(&c.mf[row_base + (size_t)(3 * q + is_d) * 4 + r]);
        val = (double)fm(cell, xev);
      }
      double ps = val;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const double p = __shfl_up_sync(FULLM, ps, off);
        if (lane >= off) ps = __dadd_rn(ps, p);
      }
      ps = __dadd_rn(sum, ps);
      const bool near = valid && (fabs(ps - roll) <= 1e-11 * fmax(1.0, ps));
      if (__any_sync(FULLM, near)) {
        int s_ex = -1, k_ex = 0;
        if (lane == 0) s_ex = rg_select_e_exact(c, roll, i, k_ex);
        k_out = __shfl_sync(FULLM, k_ex, 0);
        return __shfl_sync(FULLM, s_ex, 0);
      }
      const unsigned mask = __ballot_sync(FULLM, valid && (roll < ps));
      if (mask != 0u) {
        const int win = __ffs(mask) - 1;
        const int qw = q0 + (win >> 3);
        const int dw = (win >> 2) & 1;
        const int rw = win & 3;
        k_out = rw * c.Q + qw + 1;
        return dw ? ST_D : ST_M;
      }
      sum = __shfl_sync(FULLM, ps, 31);
    }
    if (!(sum > 0.0)) break;
  }
  return -1;
}

struct RgDom {
  int sqfrom, sqto, hmmfrom, hmmto;
};

// One warp (32 lanes) per region, 4 warps (128 threads) per block.
__global__ void __launch_bounds__(128) k_sto_w(const HfRegJob *__restrict__ jobs, const int32_t *__restrict__ perm, int n,
                                               const HfModelDesc *__restrict__ md, const float *__restrict__ prof,
                                               const uint8_t *__restrict__ seq, const int64_t *__restrict__ soff,
                                               const float *__restrict__ mat, const int64_t *__restrict__ moff,
                                               const float *__restrict__ xmx, const int64_t *__restrict__ xoff,
                                               float *__restrict__ n2, const int64_t *__restrict__ n2off,
                                               uint16_t *__restrict__ sp, const int64_t *__restrict__ spoff,
                                               int2 *__restrict__ kscr, const int64_t *__restrict__ koff,
                                               int32_t *__restrict__ nsp, int32_t *__restrict__ oflag) {
  __shared__ float sh_nul[4][32];
  __shared__ uint16_t sh_dom[4][RG_NDMAX * 4];
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int wi = blockIdx.x * 4 + warp;
  if (wi >= n) return;
  const int j = perm[wi];
  const HfRegJob rj = jobs[j];
  if (oflag[j]) {
    if (lane == 0) nsp[j] = 0;
    return;
  }
  const HfModelDesc &m = md[rj.model];
  RgCtx c;
  c.tf = prof + m.tfv * 4;
  c.rf = prof + m.rfv * 4;
  c.rft = m.rft > 0 ? (prof + m.rft) : nullptr;
  c.mf = mat + moff[j];
  c.x = xmx + xoff[j];
  c.Q = m.Q;
  c.pmove = rj.f[0];
  c.ploop = rj.f[1];
  c.emove = rj.f[2];
  c.eloop = rj.f[3];
  const int L = rj.lr, Q = m.Q, M1 = m.M + 1;
  const uint8_t *dsq = seq + soff[rj.seq] + (rj.ireg - 1);  // dsq[1..L]
  float *nn = n2 + n2off[j] - 1;                            // nn[1..L]
  uint16_t *spo = sp + spoff[j] * 5;
  int2 *ent = kscr + koff[j];
  uint16_t *wdom = sh_dom[warp];

  // Zero nn[1..L] and check if region contains any degenerate residue (>= 20) in parallel.
  bool loc_degen = false;
  for (int p = 1 + lane; p <= L; p += 32) {
    nn[p] = 0.f;
    if (dsq[p] >= RG_K) loc_degen = true;
  }
  const bool has_degen = __any_sync(FULLM, loc_degen);
  __syncwarp();

  // 4-slot per-warp exact domain-null2 cache: each lane 0..28 holds its own residue's 4 floats.
  float cache_val[RG_CACHE_SLOTS];
  uint64_t cache_hash[RG_CACHE_SLOTS];
  int cache_ld[RG_CACHE_SLOTS], cache_ne[RG_CACHE_SLOTS];
#pragma unroll
  for (int s = 0; s < RG_CACHE_SLOTS; s++) {
    cache_val[s] = 0.f;
    cache_hash[s] = 0;
    cache_ld[s] = -1;
    cache_ne[s] = -1;
  }

  uint32_t x = rj.x0;
  int ns = 0, flag = 0;
  const long maxsteps = 4L * ((long)L + 2) * ((long)m.M + 2);

  for (int tr = 0; tr < RG_NSAMPLES && !flag; tr++) {
    int i = L, k = 0, q = 0, r = 0, s0 = ST_C, nd = 0;
    bool first_m = false;
    int ld = 0, ne = 0, pend = 0;
    uint64_t dhash = 0xcbf29ce484222325ULL;
    RgDom cur = {0, 0, 0, 0};
    long steps = 0;

    while (true) {
      // Lane 0 runs the serial state walk until ST_E, ST_B, ST_S, or error.
      int action = 0;  // 0 = done (ST_S), 1 = ST_E, 2 = ST_B, -1 = error
      int e_i = 0;
      double e_roll = 0.0;
      if (lane == 0) {
        while (s0 != ST_S) {
          if (++steps > maxsteps) { flag = RG_OVERFLOW; action = -1; break; }
          if (s0 == ST_E) {
            e_roll = rg_rnd(x);
            e_i = i;
            action = 1;
            break;
          }
          int s1;
          switch (s0) {
            case ST_M:
              s1 = rg_select_m(c, x, i, q, r);
              k--;
              if (q == 0) { q = Q - 1; r--; } else { q--; }
              i--;
              break;
            case ST_D:
              s1 = rg_select_d(c, x, i, q, r);
              k--;
              if (q == 0) { q = Q - 1; r--; } else { q--; }
              break;
            case ST_I:
              s1 = rg_select_i(c, x, i, q, r);
              i--;
              break;
            case ST_N: s1 = (i == 0) ? ST_S : ST_N; break;
            case ST_C: s1 = rg_select_2(x, fm(RG_X(i - 1, X_C), c.ploop), fm(fm(RG_X(i, X_E), c.emove), RG_X(i, X_SCALE)), ST_C, ST_E); break;
            case ST_J: s1 = rg_select_2(x, fm(RG_X(i - 1, X_J), c.ploop), fm(fm(RG_X(i, X_E), c.eloop), RG_X(i, X_SCALE)), ST_J, ST_E); break;
            case ST_B: s1 = rg_select_2(x, fm(RG_X(i, X_N), c.pmove), fm(RG_X(i, X_J), c.pmove), ST_N, ST_J); break;
            default: s1 = -1; break;
          }
          if (s1 < 0) { flag = RG_OVERFLOW; action = -1; break; }
          if (s1 == ST_E) {
            first_m = true; ld = 0; ne = 0; pend = 0; dhash = 0xcbf29ce484222325ULL;
          } else if (s1 == ST_M) {
            ld++;
            if (ne > m.M) { flag = RG_OVERFLOW; action = -1; break; }
            const int cnt = 1 + pend;
            ent[ne++] = make_int2(k, cnt);
            dhash = dhash * 0x9e3779b97f4a7c15ULL ^ (((uint64_t)k << 16) | (uint64_t)cnt);
            pend = 0;
            if (first_m) { cur.sqto = i; cur.hmmto = k; first_m = false; }
            cur.sqfrom = i;
            cur.hmmfrom = k;
          } else if (s1 == ST_I) {
            ld++;
            pend++;
          } else if (s1 == ST_B) {
            if (first_m || ld == 0 || nd == RG_NDMAX) { flag = RG_OVERFLOW; action = -1; break; }
            wdom[nd * 4 + 0] = (uint16_t)cur.sqfrom;
            wdom[nd * 4 + 1] = (uint16_t)cur.sqto;
            wdom[nd * 4 + 2] = (uint16_t)cur.hmmfrom;
            wdom[nd * 4 + 3] = (uint16_t)cur.hmmto;
            nd++;
            s0 = s1;
            action = 2;
            break;
          }
          if ((s1 == ST_N || s1 == ST_J || s1 == ST_C) && s1 == s0) i--;
          s0 = s1;
        }
      }
      action = __shfl_sync(FULLM, action, 0);
      if (action == 0) break;
      if (action < 0) { flag = RG_OVERFLOW; break; }
      if (action == 1) {
        // Warp-parallel select_e at row e_i with draw e_roll.
        e_i = __shfl_sync(FULLM, e_i, 0);
        e_roll = __shfl_sync(FULLM, e_roll, 0);
        int kw = 0;
        const int s1 = rg_select_e_warp(c, e_roll, e_i, lane, kw);
        if (s1 < 0) { flag = RG_OVERFLOW; break; }
        if (lane == 0) {
          k = kw;
          q = (k - 1) % Q;
          r = (k - 1) / Q;
          if (s1 == ST_M) {
            ld++;
            if (ne > m.M) { flag = RG_OVERFLOW; }
            else {
              ent[ne++] = make_int2(k, 1);
              dhash = dhash * 0x9e3779b97f4a7c15ULL ^ (((uint64_t)k << 16) | 1ULL);
              if (first_m) { cur.sqto = e_i; cur.hmmto = k; first_m = false; }
              cur.sqfrom = e_i;
              cur.hmmfrom = k;
            }
          }
          s0 = s1;
        }
        flag = __shfl_sync(FULLM, flag, 0);
        if (flag) break;
      } else {
        // action == 2: warp-parallel domain null2 (with 4-slot exact cache) + 32-lane nn[p] update.
        const int w_ne = __shfl_sync(FULLM, ne, 0);
        const int w_ld = __shfl_sync(FULLM, ld, 0);
        const int w_sqf = __shfl_sync(FULLM, cur.sqfrom, 0);
        const int w_sqt = __shfl_sync(FULLM, cur.sqto, 0);
        const uint64_t w_hash = __shfl_sync(FULLM, dhash, 0);
        const int slot = (int)(w_hash & (RG_CACHE_SLOTS - 1));
        int maybe_hit = 0;
        if (lane == 0) {
          maybe_hit = (cache_ld[slot] == w_ld && cache_ne[slot] == w_ne && cache_hash[slot] == w_hash) ? 1 : 0;
        }
        bool hit = __shfl_sync(FULLM, maybe_hit, 0) != 0;
        int2 *cent = ent + (size_t)(slot + 1) * M1;
        if (hit) {
          bool eq = true;
          for (int e = lane; e < w_ne; e += 32) {
            const int2 a = ent[e], b = cent[e];
            if (a.x != b.x || a.y != b.y) eq = false;
          }
          hit = __all_sync(FULLM, eq);
        }
        if (hit) {
          if (lane < RG_KP) sh_nul[warp][lane] = cache_val[slot];
          __syncwarp();
        } else {
          // 20-way parallel canonical amino acids (lanes 0..19), exact ascending-q lane order.
          if (lane < RG_K) {
            const float norm = narrow(__ddiv_rn(1.0, (double)(float)w_ld));
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            if (c.rft != nullptr) {
              const float *rft_lane = c.rft + lane;
              for (int e = w_ne - 1; e >= 0; e--) {
                const int2 kv = ent[e];
                const int kk = kv.x - 1;
                const int z = kk / Q, qq = kk - z * Q;
                const float v = fm(fm((float)kv.y, norm), __ldg(&rft_lane[(size_t)(qq * 4 + z) * RG_K]));
                if (z == 0) a0 = fa(a0, v);
                else if (z == 1) a1 = fa(a1, v);
                else if (z == 2) a2 = fa(a2, v);
                else a3 = fa(a3, v);
              }
            } else {
              const float *rf_x = c.rf + (size_t)lane * Q * 4;
              for (int e = w_ne - 1; e >= 0; e--) {
                const int2 kv = ent[e];
                const int kk = kv.x - 1;
                const int z = kk / Q, qq = kk - z * Q;
                const float v = fm(fm((float)kv.y, norm), __ldg(&rf_x[qq * 4 + z]));
                if (z == 0) a0 = fa(a0, v);
                else if (z == 1) a1 = fa(a1, v);
                else if (z == 2) a2 = fa(a2, v);
                else a3 = fa(a3, v);
              }
            }
            sh_nul[warp][lane] = fa(fa(a0, a1), fa(a2, a3));
          }
          __syncwarp();
          if (has_degen) {
            if (lane > RG_K && lane <= RG_KP - 3) {
              float res = 0.f;
              const uint32_t dm = c_degmask[lane];
              for (int ii = 0; ii < RG_K; ii++) {
                if ((dm >> ii) & 1u) res = fa(res, sh_nul[warp][ii]);
              }
              sh_nul[warp][lane] = fdv(res, (float)c_ndegen[lane]);
            } else if (lane == RG_K || lane == RG_KP - 2 || lane == RG_KP - 1) {
              sh_nul[warp][lane] = 1.f;
            }
            __syncwarp();
          }
          if (lane < RG_KP) cache_val[slot] = sh_nul[warp][lane];
          for (int e = lane; e < w_ne; e += 32) cent[e] = ent[e];
          if (lane == 0) {
            cache_hash[slot] = w_hash;
            cache_ld[slot] = w_ld;
            cache_ne[slot] = w_ne;
          }
          __syncwarp();
        }
        // 32-way parallel per-residue accumulation for this domain.
        for (int p = w_sqf + 1 + lane; p <= w_sqt; p += 32) {
          nn[p] = fa(nn[p], sh_nul[warp][dsq[p]]);
        }
        __syncwarp();
      }
    }
    if (flag) break;
    // Emit sampled domains in forward order and add +1.0 to non-domain residues (32-way parallel).
    const int w_nd = __shfl_sync(FULLM, nd, 0);
    int pos = 1;
    for (int d = w_nd - 1; d >= 0; d--) {
      int sqf = 0, sqt = 0, hmf = 0, hmt = 0;
      if (lane == 0) {
        if (ns == rj.cap) {
          flag = RG_OVERFLOW;
        } else {
          sqf = wdom[d * 4 + 0]; sqt = wdom[d * 4 + 1]; hmf = wdom[d * 4 + 2]; hmt = wdom[d * 4 + 3];
          uint16_t *o = spo + (size_t)ns * 5;
          o[0] = (uint16_t)tr; o[1] = (uint16_t)sqf; o[2] = (uint16_t)sqt;
          o[3] = (uint16_t)hmf; o[4] = (uint16_t)hmt;
          ns++;
        }
      }
      flag = __shfl_sync(FULLM, flag, 0);
      if (flag) break;
      sqf = __shfl_sync(FULLM, sqf, 0);
      sqt = __shfl_sync(FULLM, sqt, 0);
      for (int p = pos + lane; p <= sqf; p += 32) nn[p] = fa(nn[p], 1.f);
      if (pos <= sqf) pos = sqf + 1;
      if (pos <= sqt) pos = sqt + 1;
    }
    if (flag) break;
    for (int p = pos + lane; p <= L; p += 32) nn[p] = fa(nn[p], 1.f);
    __syncwarp();
  }
  if (lane == 0) {
    nsp[j] = ns;
    oflag[j] = flag;
  }
}

// pack the sampled domains of a chunk: dst[doff[t] ..] = src[soff[t] .. + nsp]
__global__ void k_spgather(const int32_t *__restrict__ perm, int n, const uint16_t *__restrict__ src, const int64_t *__restrict__ spoff,
                           uint16_t *__restrict__ dst, const int64_t *__restrict__ doff, const int32_t *__restrict__ nsp) {
  for (int t = blockIdx.y; t < n; t += gridDim.y) {
    const int j = perm[t];
    const int64_t cnt = (int64_t)nsp[j] * 5;
    for (int64_t e = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; e < cnt; e += (int64_t)gridDim.x * blockDim.x)
      dst[doff[t] + e] = src[spoff[j] * 5 + e];
  }
}

#undef RG_C
#undef RG_T
#undef RG_DD
#undef RG_X
#undef RG_V

// ------------------------------------------------------------------ host side

static size_t RG_MAT_CAP = (size_t)512 << 20;  // bounded VRAM footprint per chunk (512 MB; safe for 16-shard GPU allocations)
static const size_t RG_SP_CAP = (size_t)64 << 20;

struct RgState {
  HfRegJob *d_jobs = nullptr; size_t jobs_cap = 0;
  int32_t *d_perm = nullptr;  size_t perm_cap = 0;
  int64_t *d_off = nullptr;   size_t off_cap = 0;   // moff, xoff, n2off, spoff, koff, doff (6 x n)
  float *d_mat = nullptr;     size_t mat_cap = 0;
  float *d_xmx = nullptr;     size_t xmx_cap = 0;
  float *d_n2 = nullptr;      size_t n2_cap = 0;
  uint16_t *d_sp = nullptr;   size_t sp_cap = 0;
  uint16_t *d_spk = nullptr;  size_t spk_cap = 0;
  int2 *d_k = nullptr;        size_t k_cap = 0;
  int32_t *d_nsp = nullptr;   size_t nsp_cap = 0;
  int32_t *d_flag = nullptr;  size_t flag_cap = 0;
  std::vector<uint16_t> h_sp;      // packed sampled domains, chunk order
  std::vector<int64_t> h_spat;     // per job: offset (entries) in h_sp
  std::vector<int32_t> h_nsp;
};
static RgState rg;

static void rg_free() {
  cudaFree(rg.d_jobs); cudaFree(rg.d_perm); cudaFree(rg.d_off); cudaFree(rg.d_mat); cudaFree(rg.d_xmx);
  cudaFree(rg.d_n2); cudaFree(rg.d_sp); cudaFree(rg.d_spk); cudaFree(rg.d_k); cudaFree(rg.d_nsp); cudaFree(rg.d_flag);
  rg = RgState();
}

// Degenerate residue codes for null2 (esl_abc_FAvgScVec): mask[x] bit i = residue i in code x.
extern "C" HF_API int hf_cuda_set_degen(const uint32_t *mask, const int32_t *ndegen, int kp) {
  if (kp != RG_KP) { snprintf(g.err, sizeof g.err, "degen table: kp=%d, expected %d", kp, RG_KP); return -1; }
  CK(cudaMemcpyToSymbol(c_degmask, mask, sizeof(uint32_t) * RG_KP), "copy degen mask");
  CK(cudaMemcpyToSymbol(c_ndegen, ndegen, sizeof(int32_t) * RG_KP), "copy degen counts");
  return 0;
}

// Region trace ensembles. n2out: concatenation over jobs (job order) of the lr per-residue
// sums; nsp[j]: number of sampled domains; flag[j] != 0: not computed (CPU redoes the region).
// Returns the total number of sampled domains (fetch them with hf_cuda_regions_sp), or -1.
extern "C" HF_API int64_t hf_cuda_regions(const HfRegJob *jobs, int n, float *n2out, int32_t *nsp, int32_t *flag) {
  if (n <= 0) { rg.h_sp.clear(); rg.h_spat.clear(); return 0; }
  for (int j = 0; j < n; j++) {
    const HfRegJob &r = jobs[j];
    if (r.model < 0 || r.model >= (int)g.h_M.size() || r.seq < 0 || r.seq >= g.nseq || r.ireg < 1 || r.lr < 1 ||
        r.ireg - 1 + r.lr > g.h_slen[r.seq] || r.cap < 0) {
      snprintf(g.err, sizeof g.err, "region job %d out of range", j);
      return -1;
    }
  }
  auto matf = [&](int j) -> size_t { return (size_t)(jobs[j].lr + 1) * 3 * g.h_Q[jobs[j].model] * 4; };
  auto xmxf = [&](int j) -> size_t { return (size_t)(jobs[j].lr + 1) * NXC; };
  std::vector<int64_t> off((size_t)6 * n, 0);
  int64_t *moff = off.data(), *xoff = moff + n, *n2off = xoff + n, *spoff = n2off + n, *koff = spoff + n, *doff = koff + n;
  size_t n2tot = 0;
  for (int j = 0; j < n; j++) { n2off[j] = (int64_t)n2tot; n2tot += jobs[j].lr; }
  std::vector<int> var(n);
  for (int j = 0; j < n; j++) var[j] = bucket(FB_T, NFB, g.h_tw[jobs[j].model]);
  std::vector<int32_t> perm(n);
  for (int j = 0; j < n; j++) perm[j] = j;
  std::sort(perm.begin(), perm.end(), [&](int a, int b) {
    if (jobs[a].lr != jobs[b].lr) return jobs[a].lr > jobs[b].lr;
    return a < b;
  });
  if (grow(&rg.d_jobs, &rg.jobs_cap, (size_t)n, "alloc region jobs")) return -1;
  if (grow(&rg.d_perm, &rg.perm_cap, (size_t)n, "alloc region perm")) return -1;
  if (grow(&rg.d_off, &rg.off_cap, (size_t)6 * n, "alloc region offsets")) return -1;
  if (grow(&rg.d_n2, &rg.n2_cap, n2tot + 1, "alloc region n2")) return -1;
  if (grow(&rg.d_nsp, &rg.nsp_cap, (size_t)n, "alloc region nsp")) return -1;
  if (grow(&rg.d_flag, &rg.flag_cap, (size_t)n, "alloc region flags")) return -1;
  CK(cudaMemcpyAsync(rg.d_jobs, jobs, n * sizeof(HfRegJob), cudaMemcpyHostToDevice, g.stream), "copy region jobs");
  std::vector<int32_t> fl(n, 0);
  for (int j = 0; j < n; j++)
    if (var[j] < 0 || matf(j) * 4 > RG_MAT_CAP || (size_t)jobs[j].cap > RG_SP_CAP) fl[j] = RG_OVERFLOW;
  CK(cudaMemcpyAsync(rg.d_flag, fl.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream), "copy region flags");
  rg.h_sp.clear();
  rg.h_spat.assign(n, 0);
  rg.h_nsp.assign(n, 0);
  const HfModelDesc *md = (const HfModelDesc *)g.d_desc;
  const float *prof = (const float *)g.d_prof;
  std::vector<int32_t> cperm;
  int c0 = 0;
  while (c0 < n) {
    size_t mat = 0, xm = 0, spn = 0, kn = 0;
    int c1 = c0;
    cperm.clear();
    while (c1 < n) {
      const int j = perm[c1];
      if (fl[j]) { c1++; continue; }
      const size_t mf = matf(j), xf = xmxf(j), sf = (size_t)jobs[j].cap;
      const size_t kf = (size_t)(1 + RG_CACHE_SLOTS) * (g.h_M[jobs[j].model] + 1);
      if (!cperm.empty() && ((mat + mf) * 4 > RG_MAT_CAP || spn + sf > RG_SP_CAP)) break;
      moff[j] = (int64_t)mat; xoff[j] = (int64_t)xm; spoff[j] = (int64_t)spn; koff[j] = (int64_t)kn;
      mat += mf; xm += xf; spn += sf; kn += kf;
      cperm.push_back(j);
      c1++;
    }
    const int cn = (int)cperm.size();
    if (cn > 0) {
      if (grow(&rg.d_mat, &rg.mat_cap, mat, "alloc region matrices")) return -1;
      if (grow(&rg.d_xmx, &rg.xmx_cap, xm, "alloc region specials")) return -1;
      if (grow(&rg.d_sp, &rg.sp_cap, spn * 5 + 1, "alloc region domains")) return -1;
      if (grow(&rg.d_k, &rg.k_cap, kn, "alloc region scratch")) return -1;
      if (grow(&rg.d_perm, &rg.perm_cap, (size_t)cn, "alloc region perm")) return -1;
      std::vector<int32_t> fperm(cperm);
      std::stable_sort(fperm.begin(), fperm.end(), [&](int a, int b) { return var[a] > var[b]; });
      CK(cudaMemcpyAsync(rg.d_off, off.data(), (size_t)6 * n * sizeof(int64_t), cudaMemcpyHostToDevice, g.stream), "copy region offsets");
      CK(cudaMemcpyAsync(rg.d_perm, fperm.data(), cn * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream), "copy region perm");
      const int64_t *dm = rg.d_off, *dx = dm + n, *dn2 = dx + n, *dsp = dn2 + n, *dk = dsp + n, *dd = dk + n;
      CK(cudaEventRecord(g.ev, g.stream), "event record");
      int nst = 0;
      for (int r0 = 0; r0 < cn;) {
        const int v = var[fperm[r0]];
        int r1 = r0;
        while (r1 < cn && var[fperm[r1]] == v) r1++;
        const int rn = r1 - r0;
        cudaStream_t st = g.ws[nst % 8];
        nst++;
        CK(cudaStreamWaitEvent(st, g.ev, 0), "stream wait");
        const unsigned nbw = (unsigned)((rn + 3) / 4);
        const int32_t *pp = rg.d_perm + r0;
#define L_RF(T) case T: k_regfwd_w<T><<<nbw, 128, 0, st>>>(rg.d_jobs, pp, rn, md, prof, g.d_seq, g.d_soff, rg.d_mat, dm, rg.d_xmx, dx, rg.d_flag); break;
        switch (FB_T[v]) { L_RF(2) L_RF(3) L_RF(4) L_RF(5) L_RF(6) L_RF(7) L_RF(8) L_RF(10) L_RF(12) L_RF(16) L_RF(20) L_RF(24) L_RF(32) default: break; }
#undef L_RF
        CK(cudaGetLastError(), "launch region forward");
        r0 = r1;
      }
      for (int i = 0; i < std::min(nst, 8); i++) CK(cudaStreamSynchronize(g.ws[i]), "sync region forward");
      // Warp-cooperative tracebacks: 1 warp (32 lanes) per region, 4 warps (128 threads) per block.
      CK(cudaMemcpyAsync(rg.d_perm, cperm.data(), cn * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream), "copy region perm");
      const unsigned nb_sto = (unsigned)((cn + 3) / 4);
      k_sto_w<<<nb_sto, 128, 0, g.stream>>>(rg.d_jobs, rg.d_perm, cn, md, prof, g.d_seq, g.d_soff, rg.d_mat, dm, rg.d_xmx, dx,
                                            rg.d_n2, dn2, rg.d_sp, dsp, rg.d_k, dk, rg.d_nsp, rg.d_flag);
      CK(cudaGetLastError(), "launch region traces");
      std::vector<int32_t> cnsp(n);
      CK(cudaMemcpyAsync(cnsp.data(), rg.d_nsp, n * sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream), "copy nsp");
      CK(cudaStreamSynchronize(g.stream), "sync region traces");
      size_t tot = 0;
      std::vector<int64_t> dof(cn);
      for (int t = 0; t < cn; t++) { dof[t] = (int64_t)tot * 5; tot += (size_t)cnsp[cperm[t]]; }
      for (int t = 0; t < cn; t++) doff[t] = dof[t];
      if (tot > 0) {
        if (grow(&rg.d_spk, &rg.spk_cap, tot * 5, "alloc packed domains")) return -1;
        CK(cudaMemcpyAsync(rg.d_off + (size_t)5 * n, dof.data(), cn * sizeof(int64_t), cudaMemcpyHostToDevice, g.stream), "copy doff");
        dim3 grid(4, (unsigned)std::min(cn, 65535));
        k_spgather<<<grid, 256, 0, g.stream>>>(rg.d_perm, cn, rg.d_sp, dsp, rg.d_spk, dd, rg.d_nsp);
        CK(cudaGetLastError(), "launch domain gather");
        const size_t base = rg.h_sp.size();
        rg.h_sp.resize(base + tot * 5);
        CK(cudaMemcpyAsync(rg.h_sp.data() + base, rg.d_spk, tot * 5 * sizeof(uint16_t), cudaMemcpyDeviceToHost, g.stream), "copy domains");
        for (int t = 0; t < cn; t++) rg.h_spat[cperm[t]] = (int64_t)(base / 5) + dof[t] / 5;
      }
      for (int t = 0; t < cn; t++) rg.h_nsp[cperm[t]] = cnsp[cperm[t]];
      CK(cudaStreamSynchronize(g.stream), "sync domain copy");
    }
    c0 = c1;
  }
  CK(cudaMemcpyAsync(n2out, rg.d_n2, n2tot * sizeof(float), cudaMemcpyDeviceToHost, g.stream), "copy n2");
  CK(cudaMemcpyAsync(flag, rg.d_flag, n * sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream), "copy region flags");
  CK(cudaStreamSynchronize(g.stream), "sync region outputs");
  int64_t total = 0;
  for (int j = 0; j < n; j++) {
    nsp[j] = flag[j] ? 0 : rg.h_nsp[j];
    total += nsp[j];
  }
  return total;
}

// Copy the sampled domains of the last hf_cuda_regions call, job order: per job nsp[j] records
// of 5 x u16 (trace index, i, j relative to the region, hmm from, hmm to).
extern "C" HF_API int hf_cuda_regions_sp(uint16_t *out, int64_t total) {
  int64_t o = 0;
  for (size_t j = 0; j < rg.h_nsp.size(); j++) {
    const int64_t c = rg.h_nsp[j];
    if (c == 0) continue;
    if (o + c > total) { snprintf(g.err, sizeof g.err, "region domains: buffer too small"); return -1; }
    memcpy(out + o * 5, rg.h_sp.data() + rg.h_spat[j] * 5, (size_t)c * 5 * sizeof(uint16_t));
    o += c;
  }
  return 0;
}
