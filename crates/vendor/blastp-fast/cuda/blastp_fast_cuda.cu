// blastp-fast CUDA backend (dlopen'ed at runtime; C ABI only; ABI version 5).
//
// Stage 1A (normal groups, diag_len <= 4096): uint16_t diagonal table in shared memory +
// per-warp 32-entry deferred extension queue (__noinline__ flush -> ~48 regs -> up to 40-48
// warps/SM AND 32-lane lockstep extend_two_hit!) + compact uint16_t lookup + int8_t smem matrix.
// Stage 1B (long queries, diag_len > 4096, e.g. 44,697-aa proteins): 1 block (256 threads) per
// subject chunk with L2-friendly global int32_t diagonal table; zero CPU fallback.
//
// Stage 2 (3-pass lock-free GPU gapped DP, ZERO host fallback):
//   Pass 1 (k_gapped_fast): short2 shared-memory ring (48 cells/thread, 512 threads/SM) handles
//           ~80%+ of tasks 100% on-chip; wide/high-score tasks append to d_retry_idx.
//   Pass 2 (k_gapped_wide): coalesced interleaved int2 global ring (512 cells/thread, up to 32k
//           concurrent threads in 128 MiB) handles ~99.99% of retries with zero lock contention.
//   Pass 3 (k_gapped_huge): 65,536-cell int2 ring handles any extreme outlier on GPU.

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#define EXPORT extern "C" __attribute__((visibility("default")))
#define ABI_VERSION 5
#define AA 28
#define AA_STRIDE 32
#define MININT_DP (-(1 << 30))
#define MIN16_DP ((int16_t)-28000)
#define RESTRICT_SIZE 10
#define HSP_MAX_WINDOW 11
#define LONG_SUBJ_LEN 32000
#define SMEM_DIAG_MAX 4096
#define DIAG_PENDING 0x7FFFu
#define SUBJ_CHUNK 64
#define SUBJ_CHUNK_LONG 2
#define FULL_MASK 0xffffffffu

#define GAPPED_BLOCK 128
#define GAPPED_RING 48
#define WIDE_BLOCK 128
#define WIDE_RING 512
#define MID_BLOCK 64
#define MID_RING 4096
#define HUGE_CAP 65536
#define HUGE_MAX_THREADS 512

static char g_err[512];
static size_t g_alloc_now = 0, g_alloc_peak = 0;

static cudaError_t dev_malloc(void** p, size_t bytes) {
  cudaError_t e = cudaMalloc(p, bytes);
  if (e == cudaSuccess) {
    g_alloc_now += bytes;
    if (g_alloc_now > g_alloc_peak) g_alloc_peak = g_alloc_now;
  }
  return e;
}
static void dev_free(void* p, size_t bytes) {
  if (!p) return;
  cudaFree(p);
  g_alloc_now -= bytes < g_alloc_now ? bytes : g_alloc_now;
}

static cudaDeviceProp g_prop;
static uint8_t* d_res = nullptr;
static size_t d_res_cap = 0;
static int64_t* d_starts = nullptr;
static int32_t* d_lens = nullptr;
static size_t d_seq_cap = 0;
static int g_nseq = 0;
static std::vector<int32_t> g_long_oids;

struct Scratch {
  void* p = nullptr;
  size_t cap = 0;
};
static Scratch s_query, s_lookup, s_out, s_counter, s_long_diag, s_long_oids;
static Scratch s_ext_in, s_ext_out, s_retry1, s_retry2, s_retry3, s_wide_dp, s_mid_dp, s_huge_dp, s_ext_ctrl;

struct QueryDesc {
  int32_t qlen, query_off, lookup_off, diag_mask, window, word_size, x_dropoff, cutoff_score,
      matrix_off, pad;
};
struct GroupDesc {
  int32_t pv_off, start_off, entries_off, qc2m_off, minfo_off, diag_mask, nmem, use_u16;
};
struct InitHit {
  int32_t query, oid, seq, q_off, s_off, q_start, s_start, length, score;
};
struct ExtTask {
  int32_t query, oid, q_off, s_off, q_start, s_start, length, restricted;
};
struct ExtResult {
  int32_t score, q_start, s_start, q_stop, s_stop, q_off, s_off, ok;
};
struct ExtQuery {
  int32_t qlen, query_off, gap_open, gap_extend, x_dropoff, pad;
};

static std::vector<GroupDesc> g_h_gdesc;
static size_t g_qb_off = 0, g_gd_off = 0;
static int g_mat_fits_i8 = 0;

static int fail(const char* what, cudaError_t e) {
  snprintf(g_err, sizeof g_err, "%s: %s", what, cudaGetErrorString(e));
  return -1;
}
#define CK(x, what)                               \
  do {                                            \
    cudaError_t _e = (x);                         \
    if (_e != cudaSuccess) return fail(what, _e); \
  } while (0)

static int ensure(Scratch& s, size_t bytes, const char* what) {
  if (s.cap >= bytes) return 0;
  dev_free(s.p, s.cap);
  s.p = nullptr;
  s.cap = 0;
  size_t want = bytes + bytes / 4 + 4096;
  CK(dev_malloc(&s.p, want), what);
  s.cap = want;
  return 0;
}

EXPORT int bp_cuda_abi_version() { return ABI_VERSION; }
EXPORT size_t bp_cuda_peak_bytes() { return g_alloc_peak; }
EXPORT const char* bp_cuda_last_error() { return g_err; }

EXPORT int bp_cuda_open(int device, char* name, int name_len, int* sm_count, size_t* total_mem) {
  int n = 0;
  cudaError_t e = cudaGetDeviceCount(&n);
  if (e != cudaSuccess) return fail("cudaGetDeviceCount", e);
  if (device < 0 || device >= n) {
    snprintf(g_err, sizeof g_err, "device %d not available (%d visible)", device, n);
    return -1;
  }
  CK(cudaSetDevice(device), "cudaSetDevice");
  CK(cudaGetDeviceProperties(&g_prop, device), "cudaGetDeviceProperties");
  snprintf(name, name_len, "%s", g_prop.name);
  *sm_count = g_prop.multiProcessorCount;
  *total_mem = g_prop.totalGlobalMem;
  CK(cudaFree(0), "context init");
  return 0;
}

EXPORT void bp_cuda_close() {
  Scratch* all[] = {&s_query, &s_lookup, &s_out, &s_counter, &s_long_diag, &s_long_oids,
                    &s_ext_in, &s_ext_out, &s_retry1, &s_retry2, &s_retry3, &s_wide_dp, &s_mid_dp,
                    &s_huge_dp, &s_ext_ctrl};
  for (Scratch* s : all) {
    if (s->p) cudaFree(s->p);
    s->p = nullptr;
    s->cap = 0;
  }
  if (d_res) cudaFree(d_res);
  if (d_starts) cudaFree(d_starts);
  if (d_lens) cudaFree(d_lens);
  d_res = nullptr;
  d_starts = nullptr;
  d_lens = nullptr;
  d_res_cap = d_seq_cap = 0;
  g_nseq = 0;
  g_long_oids.clear();
  g_h_gdesc.clear();
}

EXPORT int bp_cuda_mem_info(size_t* free_b, size_t* total_b) {
  CK(cudaMemGetInfo(free_b, total_b), "cudaMemGetInfo");
  return 0;
}

EXPORT int bp_cuda_upload_subjects(const uint8_t* residues, size_t nbytes, const int64_t* starts,
                                   const int32_t* lens, int nseq) {
  if (d_res_cap < nbytes) {
    dev_free(d_res, d_res_cap + 64);
    d_res = nullptr;
    CK(dev_malloc((void**)&d_res, nbytes + 64), "cudaMalloc residues");
    d_res_cap = nbytes;
  }
  if (d_seq_cap < (size_t)nseq) {
    dev_free(d_starts, sizeof(int64_t) * d_seq_cap + 8);
    dev_free(d_lens, sizeof(int32_t) * d_seq_cap + 8);
    d_starts = nullptr;
    d_lens = nullptr;
    CK(dev_malloc((void**)&d_starts, sizeof(int64_t) * (size_t)nseq + 8), "cudaMalloc starts");
    CK(dev_malloc((void**)&d_lens, sizeof(int32_t) * (size_t)nseq + 8), "cudaMalloc lens");
    d_seq_cap = nseq;
  }
  CK(cudaMemcpy(d_res, residues, nbytes, cudaMemcpyHostToDevice), "upload residues");
  CK(cudaMemcpy(d_starts, starts, sizeof(int64_t) * nseq, cudaMemcpyHostToDevice), "upload starts");
  CK(cudaMemcpy(d_lens, lens, sizeof(int32_t) * nseq, cudaMemcpyHostToDevice), "upload lens");
  g_nseq = nseq;
  g_long_oids.clear();
  for (int i = 0; i < nseq; i++) {
    if (lens[i] >= LONG_SUBJ_LEN) g_long_oids.push_back(i);
  }
  return 0;
}

EXPORT int bp_cuda_upload_queries(const QueryDesc* qdesc, int nq, const int32_t* qblob,
                                  size_t qblob_words, const GroupDesc* gdesc, int ng,
                                  const int32_t* lblob, size_t lblob_words) {
  const size_t qd_bytes = sizeof(QueryDesc) * (size_t)nq;
  const size_t gd_bytes = sizeof(GroupDesc) * (size_t)ng;
  g_qb_off = (qd_bytes + 255) / 256 * 256;
  g_gd_off = g_qb_off + (qblob_words * 4 + 255) / 256 * 256;
  if (ensure(s_query, g_gd_off + gd_bytes + 256, "alloc query blob")) return -1;
  if (ensure(s_lookup, lblob_words * 4 + 64, "alloc lookup blob")) return -1;
  char* qbase = (char*)s_query.p;
  CK(cudaMemcpy(qbase, qdesc, qd_bytes, cudaMemcpyHostToDevice), "upload qdesc");
  CK(cudaMemcpy(qbase + g_qb_off, qblob, qblob_words * 4, cudaMemcpyHostToDevice), "upload qblob");
  CK(cudaMemcpy(qbase + g_gd_off, gdesc, gd_bytes, cudaMemcpyHostToDevice), "upload gdesc");
  CK(cudaMemcpy(s_lookup.p, lblob, lblob_words * 4, cudaMemcpyHostToDevice), "upload lookup");
  g_h_gdesc.assign(gdesc, gdesc + ng);
  g_mat_fits_i8 = 1;
  if (nq > 0) {
    const int32_t* m = qblob + qdesc[0].matrix_off;
    for (int r = 1; r < AA && g_mat_fits_i8; r++) {
      for (int c = 1; c < AA; c++) {
        int v = m[r * AA + c];
        if (v < -127 || v > 127) { g_mat_fits_i8 = 0; break; }
      }
    }
  }
  return 0;
}

// ---------------------------------------------------------------------------------------------
// Device ungapped two-hit extension
// ---------------------------------------------------------------------------------------------

template <typename MatT>
__device__ __forceinline__ int mat_score(const MatT* __restrict__ m, uint8_t q, uint8_t s) {
  return (int)m[((unsigned)q << 5) | (unsigned)s];
}

template <typename MatT>
__device__ __forceinline__ int extend_left_t(const MatT* __restrict__ m, const uint8_t* __restrict__ s,
                                             const uint8_t* __restrict__ q, int s_off, int q_off,
                                             int dropoff, int* length, int maxscore) {
  int n = min(s_off, q_off);
  int best_i = n + 1;
  int score = maxscore;
  const uint8_t* sp = s + s_off - n;
  const uint8_t* qp = q + q_off - n;
  for (int i = n; i >= 0; i--) {
    score += mat_score(m, qp[i], sp[i]);
    if (score > maxscore) { maxscore = score; best_i = i; }
    if ((maxscore - score) >= dropoff) break;
  }
  *length = n - best_i + 1;
  return maxscore;
}

template <typename MatT>
__device__ __forceinline__ int extend_right_t(const MatT* __restrict__ m, const uint8_t* __restrict__ s,
                                              int slen, const uint8_t* __restrict__ q, int qlen,
                                              int s_off, int q_off, int dropoff, int* length,
                                              int maxscore, int* s_last_off) {
  int n = min(slen - s_off, qlen - q_off);
  int best_i = -1;
  int score = maxscore;
  const uint8_t* sp = s + s_off;
  const uint8_t* qp = q + q_off;
  int i;
  for (i = 0; i < n; i++) {
    score += mat_score(m, qp[i], sp[i]);
    if (score > maxscore) { maxscore = score; best_i = i; }
    if (score <= 0 || (maxscore - score) >= dropoff) break;
  }
  *length = best_i + 1;
  *s_last_off = s_off + i;
  return maxscore;
}

template <typename MatT>
__device__ __forceinline__ int extend_two_hit_t(const MatT* __restrict__ m, const uint8_t* __restrict__ s,
                                                int slen, const uint8_t* __restrict__ q, int qlen,
                                                int s_left_off, int s_right_off, int q_right_off,
                                                int dropoff, int* hsp_q, int* hsp_s, int* hsp_len,
                                                int word_size, bool* right_extend, int* s_last_off) {
  int left_d = 0, right_d = 0, left_score = 0, right_score = 0, score = 0;
  for (int i = 0; i < word_size; i++) {
    score += mat_score(m, q[q_right_off + i], s[s_right_off + i]);
    if (score > left_score) { left_score = score; right_d = i + 1; }
  }
  q_right_off += right_d;
  s_right_off += right_d;
  right_d = 0;
  *right_extend = false;
  *s_last_off = s_right_off;
  left_score = extend_left_t(m, s, q, s_right_off - 1, q_right_off - 1, dropoff, &left_d, 0);
  if (left_d >= (s_right_off - s_left_off)) {
    *right_extend = true;
    right_score = extend_right_t(m, s, slen, q, qlen, s_right_off, q_right_off, dropoff, &right_d,
                                 left_score, s_last_off);
  }
  *hsp_q = q_right_off - left_d;
  *hsp_s = s_right_off - left_d;
  *hsp_len = left_d + right_d;
  return max(left_score, right_score);
}

// ---------------------------------------------------------------------------------------------
// Stage 1A: Sub-Warp Multi-Subject uint16_t SMEM Diag + Zero-Spill Warp-Batched Extensions
// ---------------------------------------------------------------------------------------------

struct WarpExtQ {
  int32_t oid[32];
  int32_t seq[32];
  uint16_t so[32];
  uint16_t qc[32];
  uint16_t dc[32];
  uint16_t lh[32];
  uint16_t diag_off[32];
  uint8_t sub_id[32];
};

struct FlushEnv {
  const QueryDesc* qd;
  const uint8_t* qbytes;
  const uint16_t* qc2m16;
  const int32_t* qc2m32;
  const int32_t* minfo;
  const uint8_t* res;
  const int64_t* starts;
  const int32_t* lens;
  InitHit* out;
  int* n_out;
  int* overflow;
  int max_out;
  int ws;
  int use16;
};

// Taking only 6 scalar/pointer args (all loop-invariant ptrs live in sm_env) keeps
// k_word_hits_subwarp at ZERO stack frame and ZERO register spills while batching 32
// extend_two_hit calls in full-warp lockstep across all sub-warps!
template <typename MatT>
__device__ __noinline__ void flush_warp_ext_q(
    const WarpExtQ* __restrict__ wq, int q_cnt, const MatT* __restrict__ sm_matrix,
    const FlushEnv* __restrict__ env, uint16_t* __restrict__ warp_diag, int diag_words) {
  const int lane = threadIdx.x & 31;
  if (lane < q_cnt) {
    const int oid = wq->oid[lane];
    const int so = (int)wq->so[lane];
    const int qc = (int)wq->qc[lane];
    const int dc = (int)wq->dc[lane];
    const int lh = (int)wq->lh[lane];
    const int doff = (int)wq->diag_off[lane];
    const int sid = (int)wq->sub_id[lane];
    const int seq = wq->seq[lane];
    const int ws = env->ws;
    const int mem = env->use16 ? (int)__ldg(env->qc2m16 + qc) : __ldg(env->qc2m32 + qc);
    const int q0 = __ldg(env->minfo + 2 * mem);
    const int qi = __ldg(env->minfo + 2 * mem + 1);
    const QueryDesc d = env->qd[qi];
    const int qo = qc - q0;
    const uint8_t* s = env->res + env->starts[oid];
    const int slen = env->lens[oid];
    int hq, hs, hl, slast;
    bool rext;
    const int score = extend_two_hit_t(sm_matrix, s, slen, env->qbytes + d.query_off, d.qlen,
                                       lh + ws, so, qo, d.x_dropoff, &hq, &hs, &hl,
                                       ws, &rext, &slast);
    if (score >= d.cutoff_score) {
      const int slot = atomicAdd(env->n_out, 1);
      if (slot < env->max_out) {
        InitHit h = {qi, oid, seq, qo, so, hq, hs, hl, score};
        env->out[slot] = h;
      } else {
        atomicExch(env->overflow, 1);
      }
    }
    warp_diag[(size_t)sid * (size_t)diag_words + dc] =
        rext ? (uint16_t)(0x8000u | (unsigned)(slast - (ws - 1) + doff))
             : (uint16_t)(so + doff);
  }
  __syncwarp();
}

template <typename MatT, int SUBW>
__global__ void k_word_hits_subwarp(
    const QueryDesc* __restrict__ qd, const int32_t* __restrict__ qblob,
    const GroupDesc* __restrict__ gd, int g_lo, int g_hi,
    const int32_t* __restrict__ lblob, const uint8_t* __restrict__ res,
    const int64_t* __restrict__ starts, const int32_t* __restrict__ lens,
    int oid_lo, int oid_hi, int diag_words, unsigned long long* __restrict__ work_counter,
    InitHit* __restrict__ out, int max_out, int* __restrict__ n_out, int* __restrict__ overflow) {
  constexpr int NSUB = 32 / SUBW;
  constexpr unsigned SUB_MASK = (SUBW == 32) ? 0xffffffffu : ((1u << SUBW) - 1u);

  extern __shared__ uint8_t sh_raw[];
  MatT* sm_matrix = reinterpret_cast<MatT*>(sh_raw);
  const size_t mat_bytes = ((sizeof(MatT) * AA * AA_STRIDE + 15) / 16) * 16;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int nwarps = blockDim.x >> 5;
  WarpExtQ* sm_q = reinterpret_cast<WarpExtQ*>(sh_raw + mat_bytes);
  const size_t q_bytes = ((sizeof(WarpExtQ) * (size_t)nwarps + 15) / 16) * 16;
  FlushEnv* sm_env = reinterpret_cast<FlushEnv*>(sh_raw + mat_bytes + q_bytes);
  const size_t env_bytes = ((sizeof(FlushEnv) * (size_t)nwarps + 15) / 16) * 16;
  uint16_t* warp_diag = reinterpret_cast<uint16_t*>(sh_raw + mat_bytes + q_bytes + env_bytes) +
                        (size_t)warp * (size_t)NSUB * (size_t)diag_words;

  const int sub_id = lane / SUBW;
  const int sub_lane = lane & (SUBW - 1);
  const int sub_base = sub_id * SUBW;
  uint16_t* diag = warp_diag + (size_t)sub_id * (size_t)diag_words;
  WarpExtQ* wq = sm_q + warp;
  FlushEnv* env = sm_env + warp;

  const int32_t* msrc = qblob + qd[0].matrix_off;
  for (int i = threadIdx.x; i < AA * AA_STRIDE; i += blockDim.x) {
    int r = i >> 5, c = i & 31;
    int v = (r < AA && c < AA) ? msrc[r * AA + c] : 0;
    if (sizeof(MatT) == 1) v = v < -127 ? -127 : (v > 127 ? 127 : v);
    sm_matrix[i] = (MatT)v;
  }
  __syncthreads();

  const int ng = g_hi - g_lo;
  const int nsub = oid_hi - oid_lo;
  const long long nchunk = (nsub + SUBJ_CHUNK - 1) / SUBJ_CHUNK;
  const long long total = nchunk * ng;
  const int window = qd[0].window, ws = qd[0].word_size;
  const uint8_t* qbytes = reinterpret_cast<const uint8_t*>(qblob);

  if (lane == 0) {
    env->qd = qd;
    env->qbytes = qbytes;
    env->res = res;
    env->starts = starts;
    env->lens = lens;
    env->out = out;
    env->n_out = n_out;
    env->overflow = overflow;
    env->max_out = max_out;
    env->ws = ws;
  }
  __syncwarp();

  int cur_g = -1, diag_offset = window;

  for (;;) {
    unsigned long long item = 0;
    if (lane == 0) item = atomicAdd(work_counter, 1ULL);
    item = __shfl_sync(FULL_MASK, item, 0);
    if ((long long)item >= total) break;
    const int g = g_lo + (int)(item / nchunk);
    const int c = (int)(item % nchunk);
    const GroupDesc G = gd[g];
    const int half_w = (G.diag_mask + 1) >> 1;
    if (g != cur_g) {
      __syncwarp();
      uint32_t* wdiag32 = reinterpret_cast<uint32_t*>(warp_diag);
      const int total_w = NSUB * half_w;
      for (int k = lane; k < total_w; k += 32) wdiag32[k] = 0;
      if (lane == 0) {
        env->qc2m16 = reinterpret_cast<const uint16_t*>(lblob + G.qc2m_off);
        env->qc2m32 = lblob + G.qc2m_off;
        env->minfo = lblob + G.minfo_off;
        env->use16 = G.use_u16;
      }
      diag_offset = window;
      cur_g = g;
      __syncwarp();
    }
    const uint32_t* pv = reinterpret_cast<const uint32_t*>(lblob + G.pv_off);
    const int32_t* cstart = lblob + G.start_off;
    const uint16_t* entries16 = reinterpret_cast<const uint16_t*>(lblob + G.entries_off);
    const int32_t* entries32 = lblob + G.entries_off;
    const uint16_t* qc2m16 = reinterpret_cast<const uint16_t*>(lblob + G.qc2m_off);
    const int32_t* qc2m32 = lblob + G.qc2m_off;
    const int32_t* minfo = lblob + G.minfo_off;
    const int use16 = G.use_u16;
    const int o_start = oid_lo + c * SUBJ_CHUNK;
    const int o_end = min(oid_hi, o_start + SUBJ_CHUNK);

    int next_oid = o_start;
    int oid = -1, slen = 0, last = -1, base = 0;
    const uint8_t* s = nullptr;
    int q_cnt = 0;

    for (;;) {
      const bool sub_need = (oid < 0 || base > last);
      if (__any_sync(FULL_MASK, sub_need)) {
        if (q_cnt > 0) {
          flush_warp_ext_q(wq, q_cnt, sm_matrix, env, warp_diag, diag_words);
          q_cnt = 0;
        }
        if (oid >= 0 && base > last) {
          diag_offset += slen + window;
          oid = -1;
        }
        while (next_oid < o_end) {
          unsigned need_mask = __ballot_sync(FULL_MASK, oid < 0 && sub_lane == 0);
          if (!need_mask) break;
          int rank = __popc(need_mask & ((1u << sub_base) - 1u));
          int total_need = __popc(need_mask);
          int cand = next_oid + rank;
          next_oid = min(o_end, next_oid + total_need);
          if (oid < 0 && cand < o_end) {
            int cand_len = lens[cand];
            if (cand_len >= ws && cand_len < LONG_SUBJ_LEN) {
              oid = cand;
              slen = cand_len;
              s = res + starts[cand];
              last = slen - ws;
              base = 0;
              if (diag_offset + slen + window >= 32700) {
                uint32_t* diag32 = reinterpret_cast<uint32_t*>(diag);
                for (int k = sub_lane; k < half_w; k += SUBW) diag32[k] = 0;
                diag_offset = window;
              }
            }
          }
        }
        __syncwarp();
      }
      if (!__any_sync(FULL_MASK, oid >= 0)) break;

      const int p = base + sub_lane;
      int a_l = 0, b_l = 0;
      if (oid >= 0 && p <= last) {
        int index = ((int)s[p] << 10) | ((int)s[p + 1] << 5) | (int)s[p + 2];
        if (__ldg(pv + (index >> 5)) & (1u << (index & 31))) {
          a_l = __ldg(cstart + index);
          b_l = __ldg(cstart + index + 1);
        }
      }
      unsigned m_all = __ballot_sync(FULL_MASK, a_l < b_l);
      unsigned m = (m_all >> sub_base) & SUB_MASK;

      while (__any_sync(FULL_MASK, m != 0)) {
        const bool has_m = (m != 0);
        const int j = has_m ? (__ffs(m) - 1) : 0;
        if (has_m) m &= m - 1;
        const int src = sub_base + j;
        int a = __shfl_sync(FULL_MASK, a_l, src);
        int b = __shfl_sync(FULL_MASK, b_l, src);
        if (!has_m) { a = 0; b = 0; }
        const int so = base + j;
        const int s_abs = so + diag_offset;
        const uint16_t s_abs16 = (uint16_t)s_abs;
        const uint16_t thresh = (uint16_t)(s_abs - window);

        for (int e_off = 0; __any_sync(FULL_MASK, a + e_off < b); e_off += SUBW) {
          const int e = a + e_off + sub_lane;
          const bool active = (a < b) && (e < b);
          int qc = 0, dc = 0;
          uint16_t v = 0;
          if (active) {
            qc = use16 ? (int)__ldg(entries16 + e) : __ldg(entries32 + e);
            dc = (qc - so) & G.diag_mask;
            v = diag[dc];
          }
          if (__any_sync(FULL_MASK, active && v == DIAG_PENDING)) {
            flush_warp_ext_q(wq, q_cnt, sm_matrix, env, warp_diag, diag_words);
            q_cnt = 0;
            if (active) v = diag[dc];
          }
          bool is_trig = false;
          int last_hit = 0;
          if (active) {
            if (v <= thresh) {
              diag[dc] = s_abs16;
            } else if (v & 0x8000u) {
              if (s_abs >= (int)(v & 0x7FFFu)) diag[dc] = s_abs16;
            } else {
              last_hit = (int)v - diag_offset;
              const int diff = so - last_hit;
              const int mem = use16 ? (int)__ldg(qc2m16 + qc) : __ldg(qc2m32 + qc);
              const int q0 = __ldg(minfo + 2 * mem);
              if (qc - diff < q0) {
                diag[dc] = s_abs16;
              } else if (diff >= ws) {
                is_trig = true;
              }
            }
          }
          unsigned tmask = __ballot_sync(FULL_MASK, is_trig);
          if (tmask) {
            int ntrig = __popc(tmask);
            if (q_cnt + ntrig > 32) {
              flush_warp_ext_q(wq, q_cnt, sm_matrix, env, warp_diag, diag_words);
              q_cnt = 0;
            }
            if (is_trig) {
              int pos = q_cnt + __popc(tmask & ((1u << lane) - 1u));
              wq->oid[pos] = oid;
              wq->seq[pos] = e - a;
              wq->so[pos] = (uint16_t)so;
              wq->qc[pos] = (uint16_t)qc;
              wq->dc[pos] = (uint16_t)dc;
              wq->lh[pos] = (uint16_t)last_hit;
              wq->diag_off[pos] = (uint16_t)diag_offset;
              wq->sub_id[pos] = (uint8_t)sub_id;
              diag[dc] = DIAG_PENDING;
            }
            q_cnt += ntrig;
            __syncwarp();
            if (q_cnt >= 28) {
              flush_warp_ext_q(wq, q_cnt, sm_matrix, env, warp_diag, diag_words);
              q_cnt = 0;
            }
          } else {
            __syncwarp();
          }
        }
      }
      if (oid >= 0) base += SUBW;
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Stage 1B: Long-Query / Long-Subject Global-Memory Diagonal Table Kernel
// ---------------------------------------------------------------------------------------------

template <typename MatT, bool USE_D16>
__global__ void k_word_hits_long(
    const QueryDesc* __restrict__ qd, const int32_t* __restrict__ qblob,
    const GroupDesc* __restrict__ gd, int g_lo, int g_hi,
    const int32_t* __restrict__ lblob, const uint8_t* __restrict__ res,
    const int64_t* __restrict__ starts, const int32_t* __restrict__ lens,
    const int32_t* __restrict__ oid_list, int oid_lo, int n_oids, int diag_words,
    void* __restrict__ diag_all, unsigned long long* __restrict__ work_counter,
    InitHit* __restrict__ out, int max_out, int* __restrict__ n_out, int* __restrict__ overflow) {
  constexpr int LONG_BLK = 256;
  constexpr int LONG_NWARPS = LONG_BLK / 32;
  __shared__ MatT sm_matrix[AA * AA_STRIDE];
  __shared__ int32_t sm_so[LONG_BLK];
  __shared__ int32_t sm_a[LONG_BLK];
  __shared__ int32_t sm_b[LONG_BLK];
  __shared__ int32_t sm_warp_cnt[LONG_NWARPS];
  __shared__ int32_t sm_warp_off[LONG_NWARPS];
  __shared__ int32_t sm_nhit;
  __shared__ unsigned long long sm_item;

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int32_t* msrc = qblob + qd[0].matrix_off;
  for (int i = tid; i < AA * AA_STRIDE; i += LONG_BLK) {
    int r = i >> 5, c = i & 31;
    int v = (r < AA && c < AA) ? msrc[r * AA + c] : 0;
    if (sizeof(MatT) == 1) v = v < -127 ? -127 : (v > 127 ? 127 : v);
    sm_matrix[i] = (MatT)v;
  }
  __syncthreads();

  uint16_t* diag16 = reinterpret_cast<uint16_t*>(diag_all) + (size_t)blockIdx.x * (size_t)diag_words;
  int32_t* diag32 = reinterpret_cast<int32_t*>(diag_all) + (size_t)blockIdx.x * (size_t)diag_words;
  const int ng = g_hi - g_lo;
  const int chunk_sz = oid_list ? 1 : SUBJ_CHUNK_LONG;
  const long long nchunk = (n_oids + chunk_sz - 1) / chunk_sz;
  const long long total = nchunk * ng;
  const int window = qd[0].window, ws = qd[0].word_size;
  const uint8_t* qbytes = reinterpret_cast<const uint8_t*>(qblob);
  int cur_g = -1, diag_offset = 0;

  for (;;) {
    if (tid == 0) sm_item = atomicAdd(work_counter, 1ULL);
    __syncthreads();
    const unsigned long long item = sm_item;
    if ((long long)item >= total) break;
    const int g = g_lo + (int)(item / nchunk);
    const int c = (int)(item % nchunk);
    const GroupDesc G = gd[g];
    if (g != cur_g) {
      if (USE_D16) {
        uint32_t* d32 = reinterpret_cast<uint32_t*>(diag16);
        const int half_w = (G.diag_mask + 1) >> 1;
        for (int k = tid; k < half_w; k += LONG_BLK) d32[k] = 0;
      } else {
        for (int k = tid; k <= G.diag_mask; k += LONG_BLK) diag32[k] = 0;
      }
      diag_offset = window;
      cur_g = g;
      __syncthreads();
    }
    const uint32_t* pv = reinterpret_cast<const uint32_t*>(lblob + G.pv_off);
    const int32_t* cstart = lblob + G.start_off;
    const uint16_t* entries16 = reinterpret_cast<const uint16_t*>(lblob + G.entries_off);
    const int32_t* entries32 = lblob + G.entries_off;
    const uint16_t* qc2m16 = reinterpret_cast<const uint16_t*>(lblob + G.qc2m_off);
    const int32_t* qc2m32 = lblob + G.qc2m_off;
    const int32_t* minfo = lblob + G.minfo_off;
    const int use16 = G.use_u16;
    const bool single_mem = (G.nmem == 1);
    const int single_qi = single_mem ? __ldg(minfo + 1) : 0;
    const QueryDesc single_qd = single_mem ? qd[single_qi] : QueryDesc{};
    const int i_end = min(n_oids, (c + 1) * chunk_sz);

    for (int idx_o = c * chunk_sz; idx_o < i_end; idx_o++) {
      const int oid = oid_list ? oid_list[idx_o] : (oid_lo + idx_o);
      const int slen = lens[oid];
      if (USE_D16 && slen >= LONG_SUBJ_LEN) continue;
      if (slen >= ws) {
        if (USE_D16 && diag_offset + slen + window >= 32700) {
          uint32_t* d32 = reinterpret_cast<uint32_t*>(diag16);
          const int half_w = (G.diag_mask + 1) >> 1;
          for (int k = tid; k < half_w; k += LONG_BLK) d32[k] = 0;
          diag_offset = window;
          __syncthreads();
        }
        const uint8_t* s = res + starts[oid];
        const int last = slen - ws;
        for (int base = 0; base <= last; base += LONG_BLK) {
          const int p = base + tid;
          int a_l = 0, b_l = 0;
          if (p <= last) {
            int index = ((int)s[p] << 10) | ((int)s[p + 1] << 5) | (int)s[p + 2];
            if (__ldg(pv + (index >> 5)) & (1u << (index & 31))) {
              a_l = __ldg(cstart + index);
              b_l = __ldg(cstart + index + 1);
            }
          }
          const bool has = (a_l < b_l);
          const unsigned wm = __ballot_sync(FULL_MASK, has);
          if (lane == 0) sm_warp_cnt[warp] = __popc(wm);
          __syncthreads();
          if (tid == 0) {
            int sum = 0;
            for (int w = 0; w < LONG_NWARPS; w++) {
              sm_warp_off[w] = sum;
              sum += sm_warp_cnt[w];
            }
            sm_nhit = sum;
          }
          __syncthreads();
          if (has) {
            const int dst = sm_warp_off[warp] + __popc(wm & ((1u << lane) - 1u));
            sm_so[dst] = p;
            sm_a[dst] = a_l;
            sm_b[dst] = b_l;
          }
          __syncthreads();
          const int nh = sm_nhit;
          for (int h = 0; h < nh; h++) {
            const int so = sm_so[h];
            const int a = sm_a[h], b = sm_b[h];
            const int s_abs = so + diag_offset;
            const uint16_t s_abs16 = (uint16_t)s_abs;
            const uint16_t thresh16 = (uint16_t)(s_abs - window);
            for (int e = a + tid; e < b; e += LONG_BLK) {
              const int qc = use16 ? (int)__ldg(entries16 + e) : __ldg(entries32 + e);
              const int dc = (qc - so) & G.diag_mask;
              int diff = 0;
              if (USE_D16) {
                const uint16_t v = diag16[dc];
                if (v <= thresh16) {
                  diag16[dc] = s_abs16;
                  continue;
                }
                if (v & 0x8000u) {
                  if (s_abs >= (int)(v & 0x7FFFu)) diag16[dc] = s_abs16;
                  continue;
                }
                diff = so - ((int)v - diag_offset);
              } else {
                const int dv = diag32[dc];
                const int last_hit = dv & 0x7fffffff;
                if ((unsigned)dv >> 31) {
                  if (s_abs >= last_hit) diag32[dc] = s_abs;
                  continue;
                }
                diff = so - (last_hit - diag_offset);
                if (diff >= window) {
                  diag32[dc] = s_abs;
                  continue;
                }
              }
              int q0 = 0, qi = single_qi;
              if (!single_mem) {
                const int mem = use16 ? (int)__ldg(qc2m16 + qc) : __ldg(qc2m32 + qc);
                q0 = __ldg(minfo + 2 * mem);
                if (qc - diff < q0) {
                  if (USE_D16) diag16[dc] = s_abs16;
                  else diag32[dc] = s_abs;
                  continue;
                }
                if (diff < ws) continue;
                qi = __ldg(minfo + 2 * mem + 1);
              } else {
                if (qc < diff) {
                  if (USE_D16) diag16[dc] = s_abs16;
                  else diag32[dc] = s_abs;
                  continue;
                }
                if (diff < ws) continue;
              }
              const QueryDesc d = single_mem ? single_qd : qd[qi];
              const int qo = qc - q0;
              int hq, hs, hl, slast;
              bool rext;
              const int score = extend_two_hit_t(sm_matrix, s, slen, qbytes + d.query_off, d.qlen,
                                                 so - diff + ws, so, qo, d.x_dropoff, &hq, &hs, &hl,
                                                 ws, &rext, &slast);
              if (score >= d.cutoff_score) {
                const int slot = atomicAdd(n_out, 1);
                if (slot < max_out) {
                  InitHit hit = {qi, oid, e - a, qo, so, hq, hs, hl, score};
                  out[slot] = hit;
                } else {
                  atomicExch(overflow, 1);
                }
              }
              if (USE_D16) {
                diag16[dc] = rext ? (uint16_t)(0x8000u | (unsigned)(slast - (ws - 1) + diag_offset))
                                  : s_abs16;
              } else {
                diag32[dc] = rext ? (int)(0x80000000u | (unsigned)(slast - (ws - 1) + diag_offset))
                                  : s_abs;
              }
            }
            __syncthreads();
          }
        }
        diag_offset += slen + window;
        if (!USE_D16 && diag_offset >= (1 << 29)) {
          for (int k = tid; k <= G.diag_mask; k += LONG_BLK) diag32[k] = 0;
          diag_offset = window;
          __syncthreads();
        }
      }
    }
  }
}

template <typename MatT, int SUBW>
static int launch_subwarp_stage1(
    const QueryDesc* d_qd, const int32_t* d_qblob, const GroupDesc* d_gd, int g_lo, int g_hi,
    const int32_t* d_lblob, int oid_lo, int oid_hi, int diag_words, unsigned long long* d_work,
    InitHit* d_out, int max_out, int* d_nout, int* d_ovf) {
  constexpr int NSUB = 32 / SUBW;
  const size_t mat_bytes = ((sizeof(MatT) * AA * AA_STRIDE + 15) / 16) * 16;
  const size_t per_warp = (size_t)NSUB * (size_t)diag_words * sizeof(uint16_t);
  const size_t optin = g_prop.sharedMemPerBlockOptin;
  auto calc_smem = [&](int w) -> size_t {
    size_t qb = ((sizeof(WarpExtQ) * (size_t)w + 15) / 16) * 16;
    size_t eb = ((sizeof(FlushEnv) * (size_t)w + 15) / 16) * 16;
    return mat_bytes + qb + eb + per_warp * (size_t)w;
  };
  if (calc_smem(1) > optin) return 1;
  int best_warps = 1, best_active = 0, best_blocks = 1;
  const int candidates[] = {8, 6, 4, 3, 2, 1};
  for (int w : candidates) {
    size_t sm = calc_smem(w);
    if (sm > optin) continue;
    int per_sm = 0;
    cudaFuncSetAttribute(k_word_hits_subwarp<MatT, SUBW>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k_word_hits_subwarp<MatT, SUBW>,
                                                  w * 32, sm);
    if (per_sm * w > best_active) {
      best_active = per_sm * w;
      best_warps = w;
      best_blocks = max(1, per_sm);
    }
  }
  const size_t smem = calc_smem(best_warps);
  const int grid = g_prop.multiProcessorCount * best_blocks;
  CK(cudaFuncSetAttribute(k_word_hits_subwarp<MatT, SUBW>,
                          cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem), "smem attr");
  k_word_hits_subwarp<MatT, SUBW><<<grid, best_warps * 32, smem>>>(
      d_qd, d_qblob, d_gd, g_lo, g_hi, d_lblob, d_res, d_starts, d_lens, oid_lo, oid_hi,
      diag_words, d_work, d_out, max_out, d_nout, d_ovf);
  CK(cudaGetLastError(), "launch k_word_hits_subwarp");
  return 0;
}

EXPORT int bp_cuda_word_hits(int g_lo, int g_hi, int oid_lo, int oid_hi, InitHit* out, int max_out,
                             int* n_out) {
  *n_out = 0;
  if (g_nseq == 0) { snprintf(g_err, sizeof g_err, "no subjects uploaded"); return -1; }
  if (g_lo >= g_hi || oid_lo >= oid_hi) return 0;
  int diag_words = 0;
  for (int i = g_lo; i < g_hi; i++) diag_words = max(diag_words, g_h_gdesc[i].diag_mask + 1);
  if (ensure(s_out, sizeof(InitHit) * (size_t)max_out, "alloc out")) return -1;
  if (ensure(s_counter, 64, "alloc counter")) return -1;
  CK(cudaMemset(s_counter.p, 0, 64), "zero counter");
  unsigned long long* d_work = (unsigned long long*)s_counter.p;
  int* d_nout = (int*)((char*)s_counter.p + 16);
  int* d_ovf = (int*)((char*)s_counter.p + 24);

  const char* qbase = (const char*)s_query.p;
  const QueryDesc* d_qd = (const QueryDesc*)qbase;
  const int32_t* d_qblob = (const int32_t*)(qbase + g_qb_off);
  const GroupDesc* d_gd = (const GroupDesc*)(qbase + g_gd_off);
  const int32_t* d_lblob = (const int32_t*)s_lookup.p;

  int req_subw = 8;
  if (const char* ev = getenv("BLASTP_FAST_GPU_SUBW")) {
    int v = atoi(ev);
    if (v == 4 || v == 8 || v == 32) req_subw = v;
  }

  int launched_smem = 0;
  if (diag_words <= SMEM_DIAG_MAX) {
    int rc = 1;
    if (req_subw == 4) {
      rc = g_mat_fits_i8
          ? launch_subwarp_stage1<int8_t, 4>(d_qd, d_qblob, d_gd, g_lo, g_hi, d_lblob, oid_lo,
                                             oid_hi, diag_words, d_work, (InitHit*)s_out.p, max_out,
                                             d_nout, d_ovf)
          : launch_subwarp_stage1<int32_t, 4>(d_qd, d_qblob, d_gd, g_lo, g_hi, d_lblob, oid_lo,
                                              oid_hi, diag_words, d_work, (InitHit*)s_out.p,
                                              max_out, d_nout, d_ovf);
    }
    if (rc == 1 && req_subw != 32) {
      rc = g_mat_fits_i8
          ? launch_subwarp_stage1<int8_t, 8>(d_qd, d_qblob, d_gd, g_lo, g_hi, d_lblob, oid_lo,
                                             oid_hi, diag_words, d_work, (InitHit*)s_out.p, max_out,
                                             d_nout, d_ovf)
          : launch_subwarp_stage1<int32_t, 8>(d_qd, d_qblob, d_gd, g_lo, g_hi, d_lblob, oid_lo,
                                              oid_hi, diag_words, d_work, (InitHit*)s_out.p,
                                              max_out, d_nout, d_ovf);
    }
    if (rc == 1) {
      rc = g_mat_fits_i8
          ? launch_subwarp_stage1<int8_t, 32>(d_qd, d_qblob, d_gd, g_lo, g_hi, d_lblob, oid_lo,
                                              oid_hi, diag_words, d_work, (InitHit*)s_out.p,
                                              max_out, d_nout, d_ovf)
          : launch_subwarp_stage1<int32_t, 32>(d_qd, d_qblob, d_gd, g_lo, g_hi, d_lblob, oid_lo,
                                               oid_hi, diag_words, d_work, (InitHit*)s_out.p,
                                               max_out, d_nout, d_ovf);
    }
    if (rc < 0) return -1;
    if (rc == 0) launched_smem = 1;
  }

  if (launched_smem) {
    std::vector<int32_t> sub_long;
    for (int32_t oid : g_long_oids) {
      if (oid >= oid_lo && oid < oid_hi) sub_long.push_back(oid);
    }
    if (!sub_long.empty()) {
      const int nlo = (int)sub_long.size();
      const int lgrid = min(g_prop.multiProcessorCount, nlo * (g_hi - g_lo));
      if (ensure(s_long_oids, sizeof(int32_t) * (size_t)nlo + 16, "alloc long oids")) return -1;
      if (ensure(s_long_diag, (size_t)lgrid * (size_t)diag_words * sizeof(int32_t), "alloc long diag"))
        return -1;
      CK(cudaMemcpy(s_long_oids.p, sub_long.data(), sizeof(int32_t) * (size_t)nlo,
                    cudaMemcpyHostToDevice), "upload long oids");
      CK(cudaMemset(d_work, 0, sizeof(unsigned long long)), "zero work");
      if (g_mat_fits_i8) {
        k_word_hits_long<int8_t, false><<<lgrid, 256>>>(
            d_qd, d_qblob, d_gd, g_lo, g_hi, d_lblob, d_res, d_starts, d_lens,
            (const int32_t*)s_long_oids.p, 0, nlo, diag_words, s_long_diag.p, d_work,
            (InitHit*)s_out.p, max_out, d_nout, d_ovf);
      } else {
        k_word_hits_long<int32_t, false><<<lgrid, 256>>>(
            d_qd, d_qblob, d_gd, g_lo, g_hi, d_lblob, d_res, d_starts, d_lens,
            (const int32_t*)s_long_oids.p, 0, nlo, diag_words, s_long_diag.p, d_work,
            (InitHit*)s_out.p, max_out, d_nout, d_ovf);
      }
      CK(cudaGetLastError(), "launch k_word_hits_long (long subjs)");
    }
  } else {
    // Long-query Stage 1B: uint16_t diag table (2x smaller -> fits L2!) + int32_t fallback for
    // rare subjects >= LONG_SUBJ_LEN. Launch up to 2 blocks/SM (256 threads/block) within L2/64MB.
    size_t budget = max((size_t)(64ULL << 20), (size_t)g_prop.l2CacheSize);
    size_t max_blocks = budget / ((size_t)diag_words * sizeof(uint16_t));
    if (max_blocks < 1) max_blocks = 1;
    int lgrid = min(g_prop.multiProcessorCount * 2, (int)max_blocks);
    if (lgrid < 1) lgrid = 1;
    if (ensure(s_long_diag, (size_t)lgrid * (size_t)diag_words * sizeof(uint16_t), "alloc long diag"))
      return -1;
    const int nsub = oid_hi - oid_lo;
    if (g_mat_fits_i8) {
      k_word_hits_long<int8_t, true><<<lgrid, 256>>>(
          d_qd, d_qblob, d_gd, g_lo, g_hi, d_lblob, d_res, d_starts, d_lens, nullptr, oid_lo, nsub,
          diag_words, s_long_diag.p, d_work, (InitHit*)s_out.p, max_out, d_nout, d_ovf);
    } else {
      k_word_hits_long<int32_t, true><<<lgrid, 256>>>(
          d_qd, d_qblob, d_gd, g_lo, g_hi, d_lblob, d_res, d_starts, d_lens, nullptr, oid_lo, nsub,
          diag_words, s_long_diag.p, d_work, (InitHit*)s_out.p, max_out, d_nout, d_ovf);
    }
    CK(cudaGetLastError(), "launch k_word_hits_long (u16)");

    std::vector<int32_t> sub_long;
    for (int32_t oid : g_long_oids) {
      if (oid >= oid_lo && oid < oid_hi) sub_long.push_back(oid);
    }
    if (!sub_long.empty()) {
      const int nlo = (int)sub_long.size();
      const int sgrid = min(g_prop.multiProcessorCount, nlo * (g_hi - g_lo));
      if (ensure(s_long_oids, sizeof(int32_t) * (size_t)nlo + 16, "alloc long oids")) return -1;
      if (ensure(s_long_diag, (size_t)sgrid * (size_t)diag_words * sizeof(int32_t), "alloc long diag32"))
        return -1;
      CK(cudaMemcpy(s_long_oids.p, sub_long.data(), sizeof(int32_t) * (size_t)nlo,
                    cudaMemcpyHostToDevice), "upload long oids");
      CK(cudaMemset(d_work, 0, sizeof(unsigned long long)), "zero work");
      if (g_mat_fits_i8) {
        k_word_hits_long<int8_t, false><<<sgrid, 256>>>(
            d_qd, d_qblob, d_gd, g_lo, g_hi, d_lblob, d_res, d_starts, d_lens,
            (const int32_t*)s_long_oids.p, 0, nlo, diag_words, s_long_diag.p, d_work,
            (InitHit*)s_out.p, max_out, d_nout, d_ovf);
      } else {
        k_word_hits_long<int32_t, false><<<sgrid, 256>>>(
            d_qd, d_qblob, d_gd, g_lo, g_hi, d_lblob, d_res, d_starts, d_lens,
            (const int32_t*)s_long_oids.p, 0, nlo, diag_words, s_long_diag.p, d_work,
            (InitHit*)s_out.p, max_out, d_nout, d_ovf);
      }
      CK(cudaGetLastError(), "launch k_word_hits_long (long subjs i32)");
    }
  }

  CK(cudaDeviceSynchronize(), "word_hits sync");
  int host_n = 0, host_ovf = 0;
  CK(cudaMemcpy(&host_n, d_nout, 4, cudaMemcpyDeviceToHost), "read n_out");
  CK(cudaMemcpy(&host_ovf, d_ovf, 4, cudaMemcpyDeviceToHost), "read overflow");
  *n_out = host_n;
  if (host_ovf || host_n > max_out) {
    snprintf(g_err, sizeof g_err, "init-hit buffer overflow (%d > %d)", host_n, max_out);
    return 1;
  }
  if (host_n > 0) {
    CK(cudaMemcpy(out, s_out.p, sizeof(InitHit) * (size_t)host_n, cudaMemcpyDeviceToHost), "read hits");
  }
  return 0;
}

// ---------------------------------------------------------------------------------------------
// Stage 2: 3-Pass Lock-Free GPU Gapped DP (SMEM short2 ring=48 -> Wide int2=512 -> Huge=65536)
// ---------------------------------------------------------------------------------------------

template <typename MatT>
__device__ __forceinline__ int gpu_get_start_for_gapped(
    const uint8_t* __restrict__ query, const uint8_t* __restrict__ subject,
    const MatT* __restrict__ sm, int q_start, int q_length, int s_start, int s_length) {
  if (q_length <= HSP_MAX_WINDOW) return q_start + q_length / 2;
  const int qo = q_start - s_start;
  int hsp_end = q_start + HSP_MAX_WINDOW;
  int score = 0;
  int sv = s_start;
  for (int k = q_start; k < hsp_end; k++) {
    score += mat_score(sm, query[sv + qo], subject[sv]);
    sv++;
  }
  int max_score = score;
  int max_offset = hsp_end - 1;
  hsp_end = q_start + min(q_length, s_length);
  for (int index1 = q_start + HSP_MAX_WINDOW; index1 < hsp_end; index1++) {
    score -= mat_score(sm, query[sv - HSP_MAX_WINDOW + qo], subject[sv - HSP_MAX_WINDOW]);
    score += mat_score(sm, query[sv + qo], subject[sv]);
    if (score > max_score) { max_score = score; max_offset = index1; }
    sv++;
  }
  return max_score > 0 ? (max_offset - HSP_MAX_WINDOW / 2) : q_start;
}

struct SmemShortRing {
  short2* buf;
  int tid;
  __device__ __forceinline__ int slot(int idx) const {
    return (idx % GAPPED_RING) * GAPPED_BLOCK + tid;
  }
  __device__ __forceinline__ int2 load(int idx) const {
    short2 c = buf[slot(idx)];
    return make_int2(c.x == MIN16_DP ? MININT_DP : (int)c.x,
                     c.y == MIN16_DP ? MININT_DP : (int)c.y);
  }
  __device__ __forceinline__ int load_best(int idx) const {
    int16_t x = buf[slot(idx)].x;
    return x == MIN16_DP ? MININT_DP : (int)x;
  }
  __device__ __forceinline__ int load_gap(int idx) const {
    int16_t y = buf[slot(idx)].y;
    return y == MIN16_DP ? MININT_DP : (int)y;
  }
  __device__ __forceinline__ void store(int idx, int b, int g) const {
    buf[slot(idx)] =
        make_short2(b <= MIN16_DP ? MIN16_DP : (int16_t)b, g <= MIN16_DP ? MIN16_DP : (int16_t)g);
  }
  __device__ __forceinline__ void store_best(int idx, int b) const {
    buf[slot(idx)].x = b <= MIN16_DP ? MIN16_DP : (int16_t)b;
  }
  __device__ __forceinline__ bool check_init(int x_dropoff, int goe) const {
    return x_dropoff <= 2000 && goe <= 1000;
  }
  __device__ __forceinline__ bool check_width(int first_b, int b_size) const {
    return (b_size - first_b + 1) < GAPPED_RING;
  }
  __device__ __forceinline__ bool check_score(int best) const { return best <= 24000; }
};

template <int CAP>
struct GlobalIntRing {
  int2* base;
  size_t stride;
  __device__ __forceinline__ int2 load(int idx) const {
    return base[(size_t)(idx & (CAP - 1)) * stride];
  }
  __device__ __forceinline__ int load_best(int idx) const {
    return base[(size_t)(idx & (CAP - 1)) * stride].x;
  }
  __device__ __forceinline__ int load_gap(int idx) const {
    return base[(size_t)(idx & (CAP - 1)) * stride].y;
  }
  __device__ __forceinline__ void store(int idx, int b, int g) const {
    base[(size_t)(idx & (CAP - 1)) * stride] = make_int2(b, g);
  }
  __device__ __forceinline__ void store_best(int idx, int b) const {
    base[(size_t)(idx & (CAP - 1)) * stride].x = b;
  }
  __device__ __forceinline__ bool check_init(int, int) const { return true; }
  __device__ __forceinline__ bool check_width(int first_b, int b_size) const {
    return (b_size - first_b + 1) < CAP;
  }
  __device__ __forceinline__ bool check_score(int) const { return true; }
};

template <typename MatT, typename RingT>
__device__ bool semi_gapped_t(const MatT* __restrict__ m, const uint8_t* __restrict__ A,
                              const uint8_t* __restrict__ B, int M, int N, int* a_offset,
                              int* b_offset, bool reverse_sequence, int gap_open, int gap_extend,
                              int x_dropoff, const RingT& ring, int* out_score) {
  int gap_open_extend = gap_open + gap_extend;
  *a_offset = 0;
  *b_offset = 0;
  if (x_dropoff < gap_open_extend) x_dropoff = gap_open_extend;
  if (N <= 0 || M <= 0) { *out_score = 0; return true; }
  if (!ring.check_init(x_dropoff, gap_open_extend)) return false;

  int score = -gap_open_extend;
  ring.store(0, 0, -gap_open_extend);
  int i;
  for (i = 1; i <= N; i++) {
    if (score < -x_dropoff) break;
    if (!ring.check_width(0, i)) return false;
    ring.store(i, score, score - gap_open_extend);
    score -= gap_extend;
  }
  int b_size = i;
  int best_score = 0;
  int first_b_index = 0;
  const int b_increment = reverse_sequence ? -1 : 1;

  for (int a_index = 1; a_index <= M; a_index++) {
    const uint8_t ac = reverse_sequence ? A[M - a_index] : A[a_index];
    const MatT* matrix_row = m + ((unsigned)ac << 5);
    const uint8_t* b_ptr = reverse_sequence ? &B[N - first_b_index] : &B[first_b_index];
    score = MININT_DP;
    int score_gap_row = MININT_DP;
    int last_b_index = first_b_index;
    for (int b_index = first_b_index; b_index < b_size; b_index++) {
      b_ptr += b_increment;
      int2 cell = ring.load(b_index);
      int score_gap_col = cell.y;
      int next_score = cell.x + (int)matrix_row[*b_ptr];
      if (score < score_gap_col) score = score_gap_col;
      if (score < score_gap_row) score = score_gap_row;
      if (best_score - score > x_dropoff) {
        if (b_index == first_b_index) first_b_index++;
        else ring.store_best(b_index, MININT_DP);
      } else {
        last_b_index = b_index;
        if (score > best_score) {
          best_score = score;
          *a_offset = a_index;
          *b_offset = b_index;
          if (!ring.check_score(best_score)) return false;
        }
        score_gap_row -= gap_extend;
        score_gap_col -= gap_extend;
        int open_sc = score - gap_open_extend;
        ring.store(b_index, score, max(open_sc, score_gap_col));
        score_gap_row = max(open_sc, score_gap_row);
      }
      score = next_score;
    }
    if (first_b_index == b_size) break;
    if (last_b_index < b_size - 1) {
      b_size = last_b_index + 1;
    } else {
      while (score_gap_row >= (best_score - x_dropoff) && b_size <= N) {
        if (!ring.check_width(first_b_index, b_size)) return false;
        ring.store(b_size, score_gap_row, score_gap_row - gap_open_extend);
        score_gap_row -= gap_extend;
        b_size++;
      }
    }
    if (b_size <= N) {
      if (!ring.check_width(first_b_index, b_size)) return false;
      ring.store(b_size, MININT_DP, MININT_DP);
      b_size++;
    }
  }
  *out_score = best_score;
  return true;
}

template <typename MatT, typename RingT>
__device__ bool restricted_gapped_t(const MatT* __restrict__ m, const uint8_t* __restrict__ A,
                                    const uint8_t* __restrict__ B, int M, int N, int* a_offset,
                                    int* b_offset, bool reverse_sequence, int gap_open,
                                    int gap_extend, int x_dropoff, const RingT& ring,
                                    int* out_score) {
  int gap_open_extend = gap_open + gap_extend;
  *a_offset = 0;
  *b_offset = 0;
  if (x_dropoff < gap_open_extend) x_dropoff = gap_open_extend;
  if (N <= 0 || M <= 0) { *out_score = 0; return true; }
  if (!ring.check_init(x_dropoff, gap_open_extend)) return false;

  int score = -gap_open_extend;
  ring.store(0, 0, -gap_open_extend);
  int i;
  for (i = 1; i <= N; i++) {
    if (score < -x_dropoff) break;
    if (!ring.check_width(0, i)) return false;
    ring.store(i, score, score - gap_open_extend);
    score -= gap_extend;
  }
  int b_size = i;
  int best_score = 0;
  int first_b_index = 0;
  int b_gap = 0;
  const int b_increment = reverse_sequence ? -1 : 1;

  for (int a_index = 1; a_index <= M; a_index++) {
    const uint8_t ac = reverse_sequence ? A[M - a_index] : A[a_index];
    const MatT* matrix_row = m + ((unsigned)ac << 5);
    const uint8_t* b_ptr = reverse_sequence ? &B[N - first_b_index] : &B[first_b_index];
    score = MININT_DP;
    int score_gap_row = MININT_DP;
    int last_b_index = first_b_index;
    if (a_index % RESTRICT_SIZE != 0) {
      for (int b_index = first_b_index; b_index < b_size; b_index++) {
        b_ptr += b_increment;
        int next_score = ring.load_best(b_index) + (int)matrix_row[*b_ptr];
        if (b_index != b_gap) {
          if (best_score - score > x_dropoff) {
            ring.store_best(b_index, MININT_DP);
            if (b_index == first_b_index) first_b_index++;
          } else {
            last_b_index = b_index;
            if (score > best_score) {
              best_score = score; *a_offset = a_index; *b_offset = b_index;
              if (!ring.check_score(best_score)) return false;
            }
            ring.store_best(b_index, score);
          }
        } else {
          b_gap += RESTRICT_SIZE;
          int score_gap_col = ring.load_gap(b_index);
          if (score < score_gap_col) score = score_gap_col;
          if (best_score - score > x_dropoff) {
            ring.store_best(b_index, MININT_DP);
            if (b_index == first_b_index) first_b_index++;
          } else {
            last_b_index = b_index;
            if (score > best_score) {
              best_score = score; *a_offset = a_index; *b_offset = b_index;
              if (!ring.check_score(best_score)) return false;
            }
            score_gap_col -= gap_extend;
            ring.store(b_index, score, max(score - gap_open_extend, score_gap_col));
          }
        }
        score = next_score;
      }
      score_gap_row = score;
    } else {
      for (int b_index = first_b_index; b_index < b_size; b_index++) {
        b_ptr += b_increment;
        int next_score = ring.load_best(b_index) + (int)matrix_row[*b_ptr];
        if (b_index != b_gap) {
          if (score < score_gap_row) score = score_gap_row;
          if (best_score - score > x_dropoff) {
            ring.store_best(b_index, MININT_DP);
            if (b_index == first_b_index) first_b_index++;
          } else {
            last_b_index = b_index;
            if (score > best_score) {
              best_score = score; *a_offset = a_index; *b_offset = b_index;
              if (!ring.check_score(best_score)) return false;
            }
            score_gap_row -= gap_extend;
            score_gap_row = max(score - gap_open_extend, score_gap_row);
            ring.store_best(b_index, score);
          }
        } else {
          b_gap += RESTRICT_SIZE;
          int score_gap_col = ring.load_gap(b_index);
          if (score < score_gap_col) score = score_gap_col;
          if (score < score_gap_row) score = score_gap_row;
          if (best_score - score > x_dropoff) {
            ring.store_best(b_index, MININT_DP);
            if (b_index == first_b_index) first_b_index++;
          } else {
            last_b_index = b_index;
            if (score > best_score) {
              best_score = score; *a_offset = a_index; *b_offset = b_index;
              if (!ring.check_score(best_score)) return false;
            }
            score_gap_row -= gap_extend;
            score_gap_col -= gap_extend;
            int open_sc = score - gap_open_extend;
            ring.store(b_index, score, max(open_sc, score_gap_col));
            score_gap_row = max(open_sc, score_gap_row);
          }
        }
        score = next_score;
      }
    }
    if (first_b_index == b_size) break;
    {
      int r = first_b_index % RESTRICT_SIZE;
      b_gap = first_b_index;
      if (r > 0) b_gap += RESTRICT_SIZE - r;
    }
    if (last_b_index < b_size - 1) {
      b_size = last_b_index + 1;
    } else {
      while (score_gap_row >= (best_score - x_dropoff) && b_size <= N) {
        if (!ring.check_width(first_b_index, b_size)) return false;
        ring.store(b_size, score_gap_row, score_gap_row - gap_open_extend);
        score_gap_row -= gap_extend;
        b_size++;
      }
    }
    if (b_size <= N) {
      if (!ring.check_width(first_b_index, b_size)) return false;
      ring.store(b_size, MININT_DP, MININT_DP);
      b_size++;
    }
  }
  *out_score = best_score;
  return true;
}

template <typename MatT, typename RingT>
__device__ __forceinline__ ExtResult run_one_task(
    const ExtTask& tk, const ExtQuery& qd, const uint8_t* __restrict__ qbytes,
    const MatT* __restrict__ sm, const uint8_t* __restrict__ res,
    const int64_t* __restrict__ starts, const int32_t* __restrict__ lens,
    const RingT& ring) {
  const uint8_t* query = qbytes + qd.query_off;
  const uint8_t* subject = res + starts[tk.oid];
  int query_length = qd.qlen, subject_length = lens[tk.oid];
  int q_off = tk.q_off, s_off = tk.s_off;
  if (tk.length > 0) {
    int max_off = gpu_get_start_for_gapped(query, subject, sm, tk.q_start, tk.length,
                                           tk.s_start, tk.length);
    s_off = tk.s_off + (max_off - tk.q_off);
    q_off = max_off;
  }
  int q_length = q_off + 1, s_length = s_off + 1;
  ExtResult r;
  r.ok = 1;
  r.q_off = q_off;
  r.s_off = s_off;
  int score_left = 0, score_right = 0, pq = 0, ps = 0;
  r.q_start = q_off;
  r.s_start = s_off;
  r.q_stop = q_off;
  r.s_stop = s_off;

  if (q_length != 0 && s_length != 0) {
    bool okl = tk.restricted
        ? restricted_gapped_t(sm, query, subject, q_length, s_length, &pq, &ps, true,
                              qd.gap_open, qd.gap_extend, qd.x_dropoff, ring, &score_left)
        : semi_gapped_t(sm, query, subject, q_length, s_length, &pq, &ps, true, qd.gap_open,
                        qd.gap_extend, qd.x_dropoff, ring, &score_left);
    if (!okl) r.ok = 0;
    r.q_start = q_length - pq;
    r.s_start = s_length - ps;
  }
  if (r.ok && q_length < query_length && s_length < subject_length) {
    int qs = 0, ss = 0;
    bool okr = tk.restricted
        ? restricted_gapped_t(sm, query + q_off, subject + s_off, query_length - q_length,
                              subject_length - s_length, &qs, &ss, false, qd.gap_open,
                              qd.gap_extend, qd.x_dropoff, ring, &score_right)
        : semi_gapped_t(sm, query + q_off, subject + s_off, query_length - q_length,
                        subject_length - s_length, &qs, &ss, false, qd.gap_open, qd.gap_extend,
                        qd.x_dropoff, ring, &score_right);
    if (!okr) r.ok = 0;
    r.q_stop = qs + q_off + 1;
    r.s_stop = ss + s_off + 1;
  }
  r.score = score_left + score_right;
  return r;
}

template <typename MatT>
__global__ void k_gapped_fast(
    const ExtTask* __restrict__ tasks, int ntasks, const ExtQuery* __restrict__ eq,
    const uint8_t* __restrict__ qbytes, const int* __restrict__ matrix,
    const uint8_t* __restrict__ res, const int64_t* __restrict__ starts,
    const int32_t* __restrict__ lens, unsigned int* __restrict__ work_ctr,
    int32_t* __restrict__ retry_idx, int* __restrict__ n_retry, ExtResult* __restrict__ out) {
  extern __shared__ uint8_t sh_raw[];
  MatT* sm = reinterpret_cast<MatT*>(sh_raw);
  const size_t mat_bytes = ((sizeof(MatT) * AA * AA_STRIDE + 15) / 16) * 16;
  short2* sm_ring = reinterpret_cast<short2*>(sh_raw + mat_bytes);
  for (int i = threadIdx.x; i < AA * AA_STRIDE; i += blockDim.x) {
    int r = i >> 5, c = i & 31;
    int v = (r < AA && c < AA) ? matrix[r * AA + c] : 0;
    if (sizeof(MatT) == 1) v = v < -127 ? -127 : (v > 127 ? 127 : v);
    sm[i] = (MatT)v;
  }
  __syncthreads();

  SmemShortRing ring = {sm_ring, (int)threadIdx.x};
  const int lane = threadIdx.x & 31;
  for (;;) {
    int base = 0;
    if (lane == 0) base = (int)atomicAdd(work_ctr, 32u);
    base = __shfl_sync(FULL_MASK, base, 0);
    if (base >= ntasks) break;
    const int k = base + lane;
    if (k < ntasks) {
      ExtTask tk = tasks[k];
      ExtResult r = run_one_task(tk, eq[tk.query], qbytes, sm, res, starts, lens, ring);
      if (r.ok) {
        out[k] = r;
      } else {
        int slot = atomicAdd(n_retry, 1);
        retry_idx[slot] = k;
        out[k] = r;
      }
    }
  }
}

template <typename MatT, int CAP>
__global__ void k_gapped_global_ring(
    const ExtTask* __restrict__ tasks, const int32_t* __restrict__ idx_list, int nitems,
    const ExtQuery* __restrict__ eq, const uint8_t* __restrict__ qbytes,
    const int* __restrict__ matrix, const uint8_t* __restrict__ res,
    const int64_t* __restrict__ starts, const int32_t* __restrict__ lens,
    int2* __restrict__ dp_all, unsigned int* __restrict__ work_ctr,
    int32_t* __restrict__ next_retry, int* __restrict__ n_next_retry, ExtResult* __restrict__ out) {
  __shared__ MatT sm[AA * AA_STRIDE];
  for (int i = threadIdx.x; i < AA * AA_STRIDE; i += blockDim.x) {
    int r = i >> 5, c = i & 31;
    int v = (r < AA && c < AA) ? matrix[r * AA + c] : 0;
    if (sizeof(MatT) == 1) v = v < -127 ? -127 : (v > 127 ? 127 : v);
    sm[i] = (MatT)v;
  }
  __syncthreads();

  const size_t tid_g = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  GlobalIntRing<CAP> ring = {dp_all + tid_g, stride};
  const int lane = threadIdx.x & 31;

  for (;;) {
    int base = 0;
    if (lane == 0) base = (int)atomicAdd(work_ctr, 32u);
    base = __shfl_sync(FULL_MASK, base, 0);
    if (base >= nitems) break;
    const int j = base + lane;
    if (j < nitems) {
      const int k = idx_list[j];
      ExtTask tk = tasks[k];
      ExtResult r = run_one_task(tk, eq[tk.query], qbytes, sm, res, starts, lens, ring);
      out[k] = r;
      if (!r.ok && next_retry) {
        int slot = atomicAdd(n_next_retry, 1);
        next_retry[slot] = k;
      }
    }
  }
}

EXPORT int bp_cuda_gapped(const ExtTask* tasks, int ntasks, const ExtQuery* eq, int nq,
                          const uint8_t* qbytes, size_t qbytes_len, const int32_t* matrix,
                          ExtResult* out) {
  if (ntasks == 0) return 0;
  int fits_i8 = 1;
  for (int r = 1; r < AA && fits_i8; r++) {
    for (int c = 1; c < AA; c++) {
      int v = matrix[r * AA + c];
      if (v < -127 || v > 127) { fits_i8 = 0; break; }
    }
  }
  const size_t mat_bytes = fits_i8
      ? ((sizeof(int8_t) * AA * AA_STRIDE + 15) / 16) * 16
      : ((sizeof(int32_t) * AA * AA_STRIDE + 15) / 16) * 16;
  const size_t smem = mat_bytes + (size_t)GAPPED_RING * GAPPED_BLOCK * sizeof(short2);

  int per_sm = 0;
  if (fits_i8) {
    CK(cudaFuncSetAttribute(k_gapped_fast<int8_t>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            (int)smem), "gapped smem attr");
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k_gapped_fast<int8_t>, GAPPED_BLOCK,
                                                     smem), "gapped occ");
  } else {
    CK(cudaFuncSetAttribute(k_gapped_fast<int32_t>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            (int)smem), "gapped smem attr");
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k_gapped_fast<int32_t>, GAPPED_BLOCK,
                                                     smem), "gapped occ");
  }
  if (per_sm < 1) per_sm = 1;
  int grid = min(g_prop.multiProcessorCount * per_sm, (ntasks + GAPPED_BLOCK - 1) / GAPPED_BLOCK);
  if (grid < 1) grid = 1;

  size_t in_bytes = sizeof(ExtTask) * (size_t)ntasks;
  size_t eq_off = (in_bytes + 255) / 256 * 256;
  size_t qb_off = eq_off + (sizeof(ExtQuery) * (size_t)nq + 255) / 256 * 256;
  size_t mx_off = qb_off + (qbytes_len + 255) / 256 * 256;
  size_t total_in = mx_off + AA * AA * 4;

  if (ensure(s_ext_in, total_in, "alloc ext in")) return -1;
  if (ensure(s_ext_out, sizeof(ExtResult) * (size_t)ntasks, "alloc ext out")) return -1;
  if (ensure(s_retry1, sizeof(int32_t) * (size_t)ntasks + 16, "alloc retry1")) return -1;
  if (ensure(s_ext_ctrl, 64, "alloc ext ctrl")) return -1;

  char* b = (char*)s_ext_in.p;
  CK(cudaMemcpy(b, tasks, in_bytes, cudaMemcpyHostToDevice), "upload tasks");
  CK(cudaMemcpy(b + eq_off, eq, sizeof(ExtQuery) * (size_t)nq, cudaMemcpyHostToDevice), "upload eq");
  CK(cudaMemcpy(b + qb_off, qbytes, qbytes_len, cudaMemcpyHostToDevice), "upload qbytes");
  CK(cudaMemcpy(b + mx_off, matrix, AA * AA * 4, cudaMemcpyHostToDevice), "upload matrix");
  CK(cudaMemset(s_ext_ctrl.p, 0, 64), "zero ext ctrl");

  unsigned int* d_work1 = (unsigned int*)s_ext_ctrl.p;
  int* d_nretry1 = (int*)((char*)s_ext_ctrl.p + 8);
  unsigned int* d_work2 = (unsigned int*)((char*)s_ext_ctrl.p + 16);
  int* d_nretry2 = (int*)((char*)s_ext_ctrl.p + 24);
  unsigned int* d_work3 = (unsigned int*)((char*)s_ext_ctrl.p + 32);
  int* d_nretry3 = (int*)((char*)s_ext_ctrl.p + 40);
  unsigned int* d_work4 = (unsigned int*)((char*)s_ext_ctrl.p + 48);

  if (fits_i8) {
    k_gapped_fast<int8_t><<<grid, GAPPED_BLOCK, smem>>>(
        (const ExtTask*)b, ntasks, (const ExtQuery*)(b + eq_off), (const uint8_t*)(b + qb_off),
        (const int*)(b + mx_off), d_res, d_starts, d_lens, d_work1, (int32_t*)s_retry1.p,
        d_nretry1, (ExtResult*)s_ext_out.p);
  } else {
    k_gapped_fast<int32_t><<<grid, GAPPED_BLOCK, smem>>>(
        (const ExtTask*)b, ntasks, (const ExtQuery*)(b + eq_off), (const uint8_t*)(b + qb_off),
        (const int*)(b + mx_off), d_res, d_starts, d_lens, d_work1, (int32_t*)s_retry1.p,
        d_nretry1, (ExtResult*)s_ext_out.p);
  }
  CK(cudaGetLastError(), "launch k_gapped_fast");
  int h_nretry1 = 0;
  CK(cudaMemcpy(&h_nretry1, d_nretry1, 4, cudaMemcpyDeviceToHost), "read nretry1");

  if (h_nretry1 > 0) {
    int max_wide_threads = min(32768, g_prop.multiProcessorCount * 256);
    int wide_threads = min(max_wide_threads, ((h_nretry1 + WIDE_BLOCK - 1) / WIDE_BLOCK) * WIDE_BLOCK);
    int wide_grid = max(1, wide_threads / WIDE_BLOCK);
    wide_threads = wide_grid * WIDE_BLOCK;
    if (ensure(s_wide_dp, (size_t)wide_threads * WIDE_RING * sizeof(int2), "alloc wide dp"))
      return -1;
    if (ensure(s_retry2, sizeof(int32_t) * (size_t)h_nretry1 + 16, "alloc retry2")) return -1;
    if (fits_i8) {
      k_gapped_global_ring<int8_t, WIDE_RING><<<wide_grid, WIDE_BLOCK>>>(
          (const ExtTask*)b, (const int32_t*)s_retry1.p, h_nretry1, (const ExtQuery*)(b + eq_off),
          (const uint8_t*)(b + qb_off), (const int*)(b + mx_off), d_res, d_starts, d_lens,
          (int2*)s_wide_dp.p, d_work2, (int32_t*)s_retry2.p, d_nretry2, (ExtResult*)s_ext_out.p);
    } else {
      k_gapped_global_ring<int32_t, WIDE_RING><<<wide_grid, WIDE_BLOCK>>>(
          (const ExtTask*)b, (const int32_t*)s_retry1.p, h_nretry1, (const ExtQuery*)(b + eq_off),
          (const uint8_t*)(b + qb_off), (const int*)(b + mx_off), d_res, d_starts, d_lens,
          (int2*)s_wide_dp.p, d_work2, (int32_t*)s_retry2.p, d_nretry2, (ExtResult*)s_ext_out.p);
    }
    CK(cudaGetLastError(), "launch k_gapped_wide");
    int h_nretry2 = 0;
    CK(cudaMemcpy(&h_nretry2, d_nretry2, 4, cudaMemcpyDeviceToHost), "read nretry2");

    if (h_nretry2 > 0) {
      int max_mid_threads = min(4096, g_prop.multiProcessorCount * MID_BLOCK);
      int mid_threads = min(max_mid_threads, ((h_nretry2 + MID_BLOCK - 1) / MID_BLOCK) * MID_BLOCK);
      int mid_grid = max(1, mid_threads / MID_BLOCK);
      mid_threads = mid_grid * MID_BLOCK;
      if (ensure(s_mid_dp, (size_t)mid_threads * MID_RING * sizeof(int2), "alloc mid dp"))
        return -1;
      if (ensure(s_retry3, sizeof(int32_t) * (size_t)h_nretry2 + 16, "alloc retry3")) return -1;
      if (fits_i8) {
        k_gapped_global_ring<int8_t, MID_RING><<<mid_grid, MID_BLOCK>>>(
            (const ExtTask*)b, (const int32_t*)s_retry2.p, h_nretry2,
            (const ExtQuery*)(b + eq_off), (const uint8_t*)(b + qb_off), (const int*)(b + mx_off),
            d_res, d_starts, d_lens, (int2*)s_mid_dp.p, d_work3, (int32_t*)s_retry3.p, d_nretry3,
            (ExtResult*)s_ext_out.p);
      } else {
        k_gapped_global_ring<int32_t, MID_RING><<<mid_grid, MID_BLOCK>>>(
            (const ExtTask*)b, (const int32_t*)s_retry2.p, h_nretry2,
            (const ExtQuery*)(b + eq_off), (const uint8_t*)(b + qb_off), (const int*)(b + mx_off),
            d_res, d_starts, d_lens, (int2*)s_mid_dp.p, d_work3, (int32_t*)s_retry3.p, d_nretry3,
            (ExtResult*)s_ext_out.p);
      }
      CK(cudaGetLastError(), "launch k_gapped_mid");
      int h_nretry3 = 0;
      CK(cudaMemcpy(&h_nretry3, d_nretry3, 4, cudaMemcpyDeviceToHost), "read nretry3");

      if (h_nretry3 > 0) {
        int huge_blocks = min(HUGE_MAX_THREADS / 32, (h_nretry3 + 31) / 32);
        if (huge_blocks < 1) huge_blocks = 1;
        int huge_threads = huge_blocks * 32;
        if (ensure(s_huge_dp, (size_t)huge_threads * HUGE_CAP * sizeof(int2), "alloc huge dp"))
          return -1;
        if (fits_i8) {
          k_gapped_global_ring<int8_t, HUGE_CAP><<<huge_blocks, 32>>>(
              (const ExtTask*)b, (const int32_t*)s_retry3.p, h_nretry3,
              (const ExtQuery*)(b + eq_off), (const uint8_t*)(b + qb_off), (const int*)(b + mx_off),
              d_res, d_starts, d_lens, (int2*)s_huge_dp.p, d_work4, nullptr, nullptr,
              (ExtResult*)s_ext_out.p);
        } else {
          k_gapped_global_ring<int32_t, HUGE_CAP><<<huge_blocks, 32>>>(
              (const ExtTask*)b, (const int32_t*)s_retry3.p, h_nretry3,
              (const ExtQuery*)(b + eq_off), (const uint8_t*)(b + qb_off), (const int*)(b + mx_off),
              d_res, d_starts, d_lens, (int2*)s_huge_dp.p, d_work4, nullptr, nullptr,
              (ExtResult*)s_ext_out.p);
        }
        CK(cudaGetLastError(), "launch k_gapped_huge");
      }
    }
  }

  CK(cudaDeviceSynchronize(), "k_gapped sync");
  CK(cudaMemcpy(out, s_ext_out.p, sizeof(ExtResult) * (size_t)ntasks, cudaMemcpyDeviceToHost),
     "read ext");
  return 0;
}
