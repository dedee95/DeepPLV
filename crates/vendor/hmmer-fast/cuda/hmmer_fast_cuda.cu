// hmmer-fast CUDA backend: the whole HMMER 3.4 filter cascade on the GPU.
//   SSV (warp per comparison, below), then per surviving pair (thread per comparison, file
//   hmmer_fast_cuda_pipe.cuh): bias filter, Viterbi filter, Forward parser, and a fused
//   Forward + Backward parser + domain decoding that returns only btot/etot/mocc per residue.
//
// Exactness: the float kernels repeat the CPU code operation by operation (the striped 4-lane
// order of C HMMER, mul/add/div with flush-to-zero, never fused multiply-add). Where C converts
// a double logarithm to float, the GPU checks that the rounding is certain despite libm
// differences and otherwise flags the pair so the host recomputes it on the CPU.
//
// SSV:
// Clean-room position-striped warp design: one warp runs one (model, sequence) comparison;
// lane l owns the contiguous model positions k = l*TC .. l*TC+TC-1 in registers. Each DP row
// needs one shuffle (the k-1 neighbour across lanes) and one broadcast residue. The model's
// score table is staged in shared memory lane-interleaved ([x][word][lane]) so table loads are
// bank-conflict free; a block's warps share one model and take different sequences.
//
// Cell update (signed): v(i,k) = max(v(i-1,k-1) - s[x_i][k], -128), v(.,0) = -128 (begin);
// xe = max over all cells. Position 0 and positions > M hold the reset pad 127. The host turns
// xe into HMMER's exact unsigned SSV xE or an overflow flag.
//
// Exported C ABI (dlopen'ed by the Rust binary; no link-time CUDA dependency):
//   hf_cuda_abi_version, hf_cuda_last_error, hf_cuda_open, hf_cuda_close,
//   hf_cuda_upload_models, hf_cuda_set_seqs, hf_cuda_ssv, and the pipeline calls in hmmer_fast_cuda_pipe.cuh

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#define HF_ABI_VERSION 5
#define KP 29
#define MAX_TC 48                 // cells per lane => P <= 32*48 = 1536
#define FULL 0xffffffffu

struct HfCtx {
  int device = 0;
  int sm_count = 0;
  uint8_t *d_tab = nullptr;  size_t tab_cap = 0;
  int64_t *d_moff = nullptr; size_t moff_cap = 0;
  int32_t *d_mP = nullptr;   size_t mP_cap = 0;
  int32_t *d_mids = nullptr; size_t mids_cap = 0;
  uint8_t *d_seq = nullptr;  size_t seq_cap = 0;
  int64_t *d_soff = nullptr; size_t soff_cap = 0;
  int32_t *d_slen = nullptr; size_t slen_cap = 0;
  int16_t *d_out = nullptr;  size_t out_cap = 0;
  int nmodels = 0;
  int nseq = 0;
  std::vector<int32_t> h_slen;  // host copy of the current batch's lengths
  // pipeline state (hmmer_fast_cuda_pipe.cuh)
  uint8_t *d_prof = nullptr; size_t prof_cap = 0;     // model profile blob
  void *d_desc = nullptr;    size_t desc_cap = 0;     // ModelDesc[]
  std::vector<int32_t> h_M, h_Q, h_tw, h_tv;          // per model (host)
  void *d_jobs = nullptr;    size_t jobs_cap = 0;
  int32_t *d_perm = nullptr; size_t perm_cap = 0;
  int64_t *d_aux = nullptr;  size_t aux_cap = 0;      // per-warp row offsets / per-job output offsets
  int64_t *d_aux2 = nullptr; size_t aux2_cap = 0;
  uint8_t *d_rows = nullptr; size_t rows_cap = 0;     // DP row scratch (bytes)
  float *d_xmx = nullptr;    size_t xmx_cap = 0;      // fwd/bck special-state scratch (floats)
  float *d_fout = nullptr;   size_t fout_cap = 0;     // float outputs
  int32_t *d_iout = nullptr; size_t iout_cap = 0;     // int outputs/flags
  std::vector<int32_t> P;    // host copy of model widths
  cudaStream_t stream = nullptr;
  cudaStream_t ws[8] = {};  // warp-kernel buckets run concurrently on these
  cudaEvent_t ev = nullptr;
  char err[256] = {0};
};

static HfCtx g;
static void rg_free();  // hmmer_fast_cuda_region.cuh

static int fail(const char *what, cudaError_t e) {
  snprintf(g.err, sizeof g.err, "%s: %s", what, cudaGetErrorString(e));
  return -1;
}

#define CK(x, what) do { cudaError_t _e = (x); if (_e != cudaSuccess) return fail(what, _e); } while (0)

template <typename T>
static int grow(T **p, size_t *cap, size_t n, const char *what) {
  if (n <= *cap) return 0;
  if (*p) cudaFree(*p);
  *p = nullptr;
  *cap = 0;
  size_t nc = n + n / 4 + 1024;
  CK(cudaMalloc((void **)p, nc * sizeof(T)), what);
  *cap = nc;
  return 0;
}

template <int TC>
__global__ void __launch_bounds__(128) ssv_cross(const uint8_t *__restrict__ tab, const int64_t *__restrict__ moff,
                                                 const int32_t *__restrict__ mP, const int32_t *__restrict__ mids, int nmb,
                                                 const uint8_t *__restrict__ seq, const int64_t *__restrict__ soff,
                                                 const int32_t *__restrict__ slen, int nseq, int spb,
                                                 int16_t *__restrict__ out) {
  constexpr int NW = TC / 4;  // 32-bit words per lane per residue row
  extern __shared__ uint32_t sh[];  // [KP][NW][32]
  const int mi = blockIdx.x % nmb;
  const int chunk = blockIdx.x / nmb;
  const int m = mids[mi];
  const int P = mP[m];
  const uint8_t *T = tab + moff[m];
  for (int idx = threadIdx.x; idx < KP * NW * 32; idx += blockDim.x) {
    const int l = idx & 31;
    const int w = (idx >> 5) % NW;
    const int x = idx / (NW * 32);
    uint32_t word = 0;
#pragma unroll
    for (int b = 0; b < 4; b++) {
      const int k = l * TC + 4 * w + b;
      const uint32_t byte = k < P ? T[(size_t)x * P + k] : 127u;
      word |= byte << (8 * b);
    }
    sh[idx] = word;
  }
  __syncthreads();
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int nwarp = blockDim.x >> 5;
  const int s0 = chunk * spb;
  const int s1 = min(nseq, s0 + spb);
  for (int s = s0 + warp; s < s1; s += nwarp) {
    const uint8_t *S = seq + soff[s];
    const int L = slen[s];
    int v[TC];
#pragma unroll
    for (int c = 0; c < TC; c++) v[c] = -128;
    int xe = -128;
    for (int i0 = 1; i0 <= L; i0 += 32) {
      const int xl = (i0 + lane <= L) ? (int)S[i0 + lane] : 0;
      const int nr = min(32, L - i0 + 1);
      for (int j = 0; j < nr; j++) {
        const int x = __shfl_sync(FULL, xl, j);
        int carry = __shfl_up_sync(FULL, v[TC - 1], 1);
        if (lane == 0) carry = -128;
        const uint32_t *row = sh + x * (NW * 32) + lane;
#pragma unroll
        for (int w = NW - 1; w >= 0; w--) {
          const uint32_t sw = row[w * 32];
#pragma unroll
          for (int b = 3; b >= 0; b--) {
            const int c = 4 * w + b;
            const int prev = (c == 0) ? carry : v[c - 1];
            const int sc = (int)(int8_t)(uint8_t)(sw >> (8 * b));
            const int nv = max(prev - sc, -128);
            v[c] = nv;
            xe = max(xe, nv);
          }
        }
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) xe = max(xe, __shfl_xor_sync(FULL, xe, off));
    if (lane == 0) out[(size_t)m * nseq + s] = (int16_t)(xe > 32767 ? 32767 : xe);
  }
}

static const int TCS[] = {4, 8, 12, 16, 20, 24, 32, 40, 48};
static const int NTCS = sizeof(TCS) / sizeof(TCS[0]);

static int bucket_of(int P) {
  const int c = (P + 31) / 32;
  for (int b = 0; b < NTCS; b++)
    if (c <= TCS[b]) return b;
  return -1;
}

template <int TC>
static int launch(int nmb, int nseq, int spb, int nwarp) {
  const int nchunks = (nseq + spb - 1) / spb;
  const long nblocks = (long)nmb * nchunks;
  if (nblocks > 0x7fffffffL) { snprintf(g.err, sizeof g.err, "grid too large"); return -1; }
  const size_t shbytes = (size_t)KP * (TC / 4) * 32 * 4;
  ssv_cross<TC><<<(unsigned)nblocks, nwarp * 32, shbytes, g.stream>>>(g.d_tab, g.d_moff, g.d_mP, g.d_mids, nmb, g.d_seq,
                                                                      g.d_soff, g.d_slen, nseq, spb, g.d_out);
  CK(cudaGetLastError(), "launch ssv_cross");
  return 0;
}

#define HF_API __attribute__((visibility("default")))

extern "C" {

HF_API int hf_cuda_abi_version(void) { return HF_ABI_VERSION; }

HF_API const char *hf_cuda_last_error(void) { return g.err; }

// Returns 0 on success; fills name (<= namelen bytes), SM count, total memory (bytes).
HF_API int hf_cuda_open(int device, char *name, int namelen, int *sm_count, size_t *total_mem) {
  int n = 0;
  CK(cudaGetDeviceCount(&n), "cudaGetDeviceCount");
  if (n <= 0) { snprintf(g.err, sizeof g.err, "no CUDA devices"); return -1; }
  if (device < 0 || device >= n) { snprintf(g.err, sizeof g.err, "device %d out of range (%d)", device, n); return -1; }
  CK(cudaSetDevice(device), "cudaSetDevice");
  // block (not spin) in synchronize calls: the waiting host thread must not steal a CPU core
  cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
  cudaDeviceProp p;
  CK(cudaGetDeviceProperties(&p, device), "cudaGetDeviceProperties");
  if (name && namelen > 0) { strncpy(name, p.name, namelen - 1); name[namelen - 1] = 0; }
  if (sm_count) *sm_count = p.multiProcessorCount;
  if (total_mem) *total_mem = p.totalGlobalMem;
  g.device = device;
  g.sm_count = p.multiProcessorCount;
  CK(cudaStreamCreateWithFlags(&g.stream, cudaStreamNonBlocking), "cudaStreamCreate");
  for (auto &s : g.ws) CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "cudaStreamCreate");
  CK(cudaEventCreateWithFlags(&g.ev, cudaEventDisableTiming), "cudaEventCreate");
  // touch the context with a tiny kernel-free op so failures surface here
  CK(cudaFree(0), "cudaFree(0)");
  return 0;
}

HF_API void hf_cuda_close(void) {
  cudaFree(g.d_tab); cudaFree(g.d_moff); cudaFree(g.d_mP); cudaFree(g.d_mids); cudaFree(g.d_seq);
  cudaFree(g.d_soff); cudaFree(g.d_slen); cudaFree(g.d_out);
  cudaFree(g.d_prof); cudaFree(g.d_desc); cudaFree(g.d_jobs); cudaFree(g.d_perm); cudaFree(g.d_aux);
  cudaFree(g.d_aux2); cudaFree(g.d_rows); cudaFree(g.d_xmx); cudaFree(g.d_fout); cudaFree(g.d_iout);
  if (g.stream) cudaStreamDestroy(g.stream);
  for (auto s : g.ws)
    if (s) cudaStreamDestroy(s);
  if (g.ev) cudaEventDestroy(g.ev);
  rg_free();
  g = HfCtx();
}

// Upload SSV tables for a block of nmodels models: model m's table is
// tables[moff[m] .. moff[m] + 29*P[m]), layout tab[x*P + k] (signed bytes; k = 0 and k > M are
// the reset pad 127). P[m] must be a multiple of 32 and <= 1536.
HF_API int hf_cuda_upload_models(const uint8_t *tables, size_t nbytes, const int64_t *moff, const int32_t *P, int nmodels) {
  for (int m = 0; m < nmodels; m++) {
    if (P[m] % 32 != 0 || bucket_of(P[m]) < 0) {
      snprintf(g.err, sizeof g.err, "model %d: P=%d unsupported (multiple of 32, <= %d)", m, P[m], 32 * MAX_TC);
      return -1;
    }
  }
  if (grow(&g.d_tab, &g.tab_cap, nbytes, "alloc tables")) return -1;
  if (grow(&g.d_moff, &g.moff_cap, (size_t)nmodels, "alloc moff")) return -1;
  if (grow(&g.d_mP, &g.mP_cap, (size_t)nmodels, "alloc mP")) return -1;
  if (grow(&g.d_mids, &g.mids_cap, (size_t)nmodels, "alloc mids")) return -1;
  CK(cudaMemcpyAsync(g.d_tab, tables, nbytes, cudaMemcpyHostToDevice, g.stream), "copy tables");
  CK(cudaMemcpyAsync(g.d_moff, moff, nmodels * sizeof(int64_t), cudaMemcpyHostToDevice, g.stream), "copy moff");
  CK(cudaMemcpyAsync(g.d_mP, P, nmodels * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream), "copy P");
  // model ids grouped by register bucket, so each kernel instantiation gets a contiguous list
  std::vector<int32_t> mids;
  mids.reserve(nmodels);
  for (int b = 0; b < NTCS; b++)
    for (int m = 0; m < nmodels; m++)
      if (bucket_of(P[m]) == b) mids.push_back(m);
  CK(cudaMemcpyAsync(g.d_mids, mids.data(), nmodels * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream), "copy mids");
  CK(cudaStreamSynchronize(g.stream), "sync upload");
  g.P.assign(P, P + nmodels);
  g.nmodels = nmodels;
  return 0;
}

// Upload the sequence batch used by every following kernel call. seq holds digital sequences
// with sentinels; sequence s is seq[soff[s] .. soff[s]+slen[s]+1] (residues at 1..L).
HF_API int hf_cuda_set_seqs(const uint8_t *seq, size_t seq_bytes, const int64_t *soff, const int32_t *slen, int nseq) {
  if (grow(&g.d_seq, &g.seq_cap, seq_bytes + 64, "alloc seq")) return -1;
  if (grow(&g.d_soff, &g.soff_cap, (size_t)nseq + 1, "alloc soff")) return -1;
  if (grow(&g.d_slen, &g.slen_cap, (size_t)nseq + 1, "alloc slen")) return -1;
  CK(cudaMemcpyAsync(g.d_seq, seq, seq_bytes, cudaMemcpyHostToDevice, g.stream), "copy seq");
  CK(cudaMemcpyAsync(g.d_soff, soff, nseq * sizeof(int64_t), cudaMemcpyHostToDevice, g.stream), "copy soff");
  CK(cudaMemcpyAsync(g.d_slen, slen, nseq * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream), "copy slen");
  g.h_slen.assign(slen, slen + nseq);
  g.nseq = nseq;
  CK(cudaStreamSynchronize(g.stream), "sync seqs");
  return 0;
}

// SSV for every uploaded SSV model x every sequence of the current batch. out[m*nseq + s]
// receives the signed max cell value (int16-clamped) for model m, sequence s.
HF_API int hf_cuda_ssv(int16_t *out) {
  const int nseq = g.nseq;
  if (nseq == 0 || g.nmodels == 0) return 0;
  const size_t nout = (size_t)g.nmodels * nseq;
  if (grow(&g.d_out, &g.out_cap, nout, "alloc out")) return -1;
  int cnt[NTCS] = {0};
  for (int m = 0; m < g.nmodels; m++) cnt[bucket_of(g.P[m])]++;
  // Sequences per block: enough blocks to fill the GPU, enough sequences to amortize staging.
  const int nwarp = nseq >= 4 ? 4 : nseq;
  int spb = 64;
  while (spb > nwarp && (long)g.nmodels * ((nseq + spb - 1) / spb) < 8L * g.sm_count) spb /= 2;
  if (spb < nwarp) spb = nwarp;
  int first = 0;
  for (int b = 0; b < NTCS; b++) {
    if (cnt[b] == 0) continue;
    int r;
    // each launch sees its bucket's slice of the model id list
    int32_t *saved = g.d_mids;
    g.d_mids = saved + first;
    switch (TCS[b]) {
      case 4: r = launch<4>(cnt[b], nseq, spb, nwarp); break;
      case 8: r = launch<8>(cnt[b], nseq, spb, nwarp); break;
      case 12: r = launch<12>(cnt[b], nseq, spb, nwarp); break;
      case 16: r = launch<16>(cnt[b], nseq, spb, nwarp); break;
      case 20: r = launch<20>(cnt[b], nseq, spb, nwarp); break;
      case 24: r = launch<24>(cnt[b], nseq, spb, nwarp); break;
      case 32: r = launch<32>(cnt[b], nseq, spb, nwarp); break;
      case 40: r = launch<40>(cnt[b], nseq, spb, nwarp); break;
      default: r = launch<48>(cnt[b], nseq, spb, nwarp); break;
    }
    g.d_mids = saved;
    if (r) return r;
    first += cnt[b];
  }
  CK(cudaMemcpyAsync(out, g.d_out, nout * sizeof(int16_t), cudaMemcpyDeviceToHost, g.stream), "copy out");
  CK(cudaStreamSynchronize(g.stream), "sync ssv");
  return 0;
}

}  // extern "C"

#include "hmmer_fast_cuda_pipe.cuh"
