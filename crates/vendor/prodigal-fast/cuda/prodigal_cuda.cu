// prodigal-fast CUDA backend: metagenomic per-model node scoring.
//
// Scores every (sequence, model) pair of a batch on the GPU: raw coding sums
// (dicodon chains), passes 2/3 of raw_coding_score, RBS / upstream-motif
// choice, upstream composition and score_start_node. This is a line-by-line
// mirror of src/mscore.rs (itself the bit-exact port of Prodigal's node.c):
//   * compiled with -fmad=false: no fused multiply-add contraction,
//   * IEEE double add/mul/div/sqrt (CUDA defaults -prec-div/-prec-sqrt=true),
//   * no transcendental functions: the length-factor log/pow table comes from
//     the host (glibc libm), exactly the values the CPU path uses,
// so every output is bit-identical to the CPU path. The dynamic programming
// stays on the CPU. Loaded with dlopen() by the Rust binary; exposes a small
// C ABI and links the CUDA runtime statically.

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <math.h>

#define F_FWD 1
#define F_STOP 2
#define F_EDGE 4
#define F_NOTSTOP 8
#define F_SIB0 16
#define F_SIB1 32
#define F_BOUND 64

#define EDGE_BONUS 0.74
#define EDGE_UPS -1.00
#define META_PEN 7.5

extern "C" {

typedef struct {
  int32_t ndx;
  int32_t stop_val;
  uint8_t flags;
  uint8_t ntype;
  uint8_t pad[2];
} PfLite;

typedef struct {
  int32_t nm;
  const double *dc;      /* nm * 4096 */
  const double *mot_wt;  /* nm * 65536 */
  const double *rbs_wt;  /* nm * 28 */
  const uint8_t *rank;   /* nm * 28 */
  const double *upsw;    /* nm * 128: 0.4*st_wt*ups_comp[c][b] */
  const double *type_wt; /* nm * 3 */
  const double *st_wt;   /* nm */
  const double *no_mot;  /* nm */
  const int32_t *uses_sd;/* nm */
  const double *lf_tab;  /* nm * 1001 */
  const double *lf_big;  /* nm */
} PfModels;

typedef struct {
  int32_t ng;                /* sequences (groups) */
  int32_t closed;
  uint64_t nnodes;           /* total nodes */
  const int32_t *g_slen;     /* ng */
  const uint64_t *g_node;    /* ng+1: node offset of each group */
  const PfLite *lite;        /* nnodes */
  const uint64_t *ch_term;   /* ng*6+1: offsets into terms */
  const uint16_t *terms;
  const uint64_t *ch_ev;     /* ng*6+1: offsets into events (pairs) */
  const uint32_t *events;    /* (end relative to chain start, local node | ~0) */
  const uint64_t *fl_off;    /* ng*6+1: frame lists (fwd f0..2, rev f0..2) */
  const uint32_t *fl;        /* local node ids */
  const uint64_t *mask_off;  /* group-local, nn+1 per group (index node+g) */
  const uint32_t *masks;     /* pairs (exact, mismatch) */
  const uint64_t *mot_off;   /* group-local, nn+1 per group (index node+g) */
  const uint32_t *mot;       /* idx | slot << 16 */
  const uint8_t *ups;        /* nnodes * 33: count, 32 term indices */
  int32_t npair;
  const int32_t *pair_g;
  const int32_t *pair_m;
  const uint8_t *pair_conv;
  const uint64_t *pair_out; /* output offset of each pair (+ local node) */
  uint64_t nout;
  /* DP plan (src/dpfast.rs DpPlan), node-indexed like lite */
  const uint8_t *dp_kind;    /* 0 FS, 1 FT, 2 RS, 3 RT */
  const uint32_t *dp_min;    /* window start */
  const uint32_t *dp_r;      /* 6 per node: three (lo, hi) list ranges */
  const uint32_t *dp_pos;    /* position of the node in its kind list */
  const uint64_t *dp_loff;   /* ng*9+1: lists ft, rs, rt, fs3[0..3], rt3[0..3] */
  const uint32_t *dp_list;   /* local node ids */
  const int32_t *dp_lval;    /* ft: ndx, rs: ndx, rt: stop_val (else 0) */
  const uint64_t *pair_lsc;  /* per pair offset into list scratch (|ft|+|rs|) */
  uint64_t nlsc;
  const uint64_t *g_mbase;   /* ng: base of the group's masks (pairs) */
  const uint64_t *g_obase;   /* ng: base of the group's motif entries */
} PfBatch;

}  // extern "C"

struct DevModels {
  double *dc, *mot_wt, *rbs_wt, *upsw, *type_wt, *st_wt, *no_mot, *lf_tab, *lf_big;
  uint8_t *rank;
  int32_t *uses_sd;
  int nm;
};

struct Ctx {
  int dev;
  DevModels m;
  cudaStream_t st;
  // reusable device buffers
  void *buf[40];
  size_t cap[40];
  PfBatch g;  // group part of the loaded batch (device pointers)
  char name[256];
  size_t model_bytes, peak;  // bytes allocated by this context
};

static int ck(cudaError_t e, const char *what) {
  if (e != cudaSuccess) {
    fprintf(stderr, "prodigal-fast cuda: %s: %s\n", what, cudaGetErrorString(e));
    return 1;
  }
  return 0;
}

static size_t g_up_bytes;  // model upload accounting (init is single-threaded)

template <class T>
static int up(T **d, const T *h, size_t n) {
  if (ck(cudaMalloc((void **)d, n * sizeof(T) + 8), "cudaMalloc")) return 1;
  g_up_bytes += n * sizeof(T) + 8;
  return ck(cudaMemcpy(*d, h, n * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy");
}

static int ensure(Ctx *c, int k, size_t bytes) {
  if (c->cap[k] >= bytes && c->buf[k]) return 0;
  if (c->buf[k]) cudaFree(c->buf[k]);
  c->buf[k] = NULL;
  size_t want = bytes + bytes / 4 + 64;
  if (ck(cudaMalloc(&c->buf[k], want), "cudaMalloc")) return 1;
  c->cap[k] = want;
  size_t tot = c->model_bytes;
  for (int i = 0; i < 40; i++) tot += c->cap[i];
  if (tot > c->peak) c->peak = tot;
  return 0;
}

static int stage(Ctx *c, int k, const void *h, size_t bytes, const void **d) {
  if (ensure(c, k, bytes + 8)) return 1;
  *d = c->buf[k];
  if (bytes == 0) return 0;
  return ck(cudaMemcpyAsync(c->buf[k], h, bytes, cudaMemcpyHostToDevice, c->st), "H2D");
}

__device__ __forceinline__ double dmax(double x, double y) { return x > y ? x : y; }
__device__ __forceinline__ double dmin(double x, double y) { return x < y ? x : y; }

// ---- K1: raw coding sums, one thread per (pair, chain) --------------------
__global__ void k_chains(PfBatch b, DevModels m, double *cs) {
  int64_t t = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (int64_t)b.npair * 6) return;
  int p = (int)(t / 6), ch = (int)(t % 6);
  int g = b.pair_g[p];
  const double *dc = m.dc + (size_t)b.pair_m[p] * 4096;
  uint64_t gc = (uint64_t)g * 6 + ch;
  const uint16_t *terms = b.terms + b.ch_term[gc];
  const uint32_t *ev = b.events + 2 * b.ch_ev[gc];
  uint64_t nev = b.ch_ev[gc + 1] - b.ch_ev[gc];
  double *out = cs + b.pair_out[p];
  double s = 0.0;
  uint32_t k = 0;
  for (uint64_t e = 0; e < nev; e++) {
    uint32_t end = ev[2 * e], node = ev[2 * e + 1];
    for (; k < end; k++) s = __dadd_rn(s, dc[terms[k]]);
    if (node == 0xffffffffu) s = 0.0;
    else out[node] = s;
  }
}

__device__ __forceinline__ double lfac(const double *tab, double big, double gsize) {
  if (gsize > 1000.0) {
    double l = big;
    l = __dmul_rn(l, __ddiv_rn(__dsub_rn(gsize, 80.0), 920.0));
    return l;
  }
  return tab[(int)gsize];  // integral by construction (host-checked)
}

__device__ __forceinline__ double gsize_of(const PfLite &l) {
  int a = l.stop_val - l.ndx;
  if (a < 0) a = -a;
  return __ddiv_rn((double)__double2float_rn(__dadd_rn((double)a, 3.0)), 3.0);
}

// ---- K2: passes 2/3 of raw_coding_score, one thread per (pair, frame) -----
__global__ void k_finish(PfBatch b, DevModels m, double *cs) {
  int64_t t = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (int64_t)b.npair * 3) return;
  int p = (int)(t / 3), f = (int)(t % 3);
  int g = b.pair_g[p], mi = b.pair_m[p];
  const PfLite *lite = b.lite + b.g_node[g];
  double *c = cs + b.pair_out[p];
  const double *tab = m.lf_tab + (size_t)mi * 1001;
  double big = m.lf_big[mi];
  const uint32_t *fw = b.fl + b.fl_off[(size_t)g * 6 + f];
  uint64_t nfw = b.fl_off[(size_t)g * 6 + f + 1] - b.fl_off[(size_t)g * 6 + f];
  const uint32_t *rv = b.fl + b.fl_off[(size_t)g * 6 + 3 + f];
  uint64_t nrv = b.fl_off[(size_t)g * 6 + 3 + f + 1] - b.fl_off[(size_t)g * 6 + 3 + f];
  double score = -10000.0;
  for (uint64_t q = 0; q < nfw; q++) {
    uint32_t i = fw[q];
    if (lite[i].flags & F_STOP) score = -10000.0;
    else if (c[i] > score) score = c[i];
    else c[i] = __dsub_rn(c[i], __dsub_rn(score, c[i]));
  }
  score = -10000.0;
  for (uint64_t q = 0; q < nrv; q++) {
    uint32_t i = rv[q];
    if (lite[i].flags & F_STOP) score = -10000.0;
    else if (c[i] > score) score = c[i];
    else c[i] = __dsub_rn(c[i], __dsub_rn(score, c[i]));
  }
  for (int pass = 0; pass < 2; pass++) {
    const uint32_t *L = pass == 0 ? fw : rv;
    uint64_t n = pass == 0 ? nfw : nrv;
    for (uint64_t q = 0; q < n; q++) {
      uint32_t i = L[q];
      if (lite[i].flags & F_STOP) {
        score = -10000.0;
        continue;
      }
      double lf = lfac(tab, big, gsize_of(lite[i]));
      if (lf > score) score = lf;
      else lf = __dsub_rn(lf, dmax(dmin(__dsub_rn(score, lf), lf), 0.0));
      if (lf > 3.0 && c[i] < __dmul_rn(0.5, lf)) c[i] = __dmul_rn(0.5, lf);
      c[i] = __dadd_rn(c[i], lf);
    }
  }
}

__device__ __forceinline__ int rbs_pick(uint32_t mask, const uint8_t *rank) {
  int best = 0;
  uint8_t br = rank[0];
  mask &= ~1u;
  while (mask) {
    int v = __ffs(mask) - 1;
    mask &= mask - 1;
    if (rank[v] > br) {
      br = rank[v];
      best = v;
    }
  }
  return best;
}

// ---- K3: RBS/motif, upstream composition, score_start_node ---------------
__global__ void k_starts(PfBatch b, DevModels m, double *cs, double *ss, double *rs, double *us) {
  // grid: x over nodes of the pair (chunked), y over pairs
  int p = blockIdx.y;
  int g = b.pair_g[p], mi = b.pair_m[p];
  uint64_t n0 = b.g_node[g], nn = b.g_node[g + 1] - n0;
  for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < nn; i += (uint64_t)gridDim.x * blockDim.x) {
    PfLite l = b.lite[n0 + i];
    int conv = b.pair_conv[p];
    int closed = b.closed;
    int slen = b.g_slen[g];
    int fwd = (l.flags & F_FWD) != 0;
    int bound = (l.flags & F_BOUND) != 0;
    int edge = (l.flags & F_EDGE) != 0 || (conv && bound && !closed);
    if (l.flags & F_STOP) continue;
    uint64_t o = b.pair_out[p] + i;
    double st_wt = m.st_wt[mi];
    const double *rbs_wt = m.rbs_wt + (size_t)mi * 28;
    int r0 = 0, r1 = 0;
    double mot_score = 0.0;
    double ups = 0.0;
    if (!edge) {
      if (m.uses_sd[mi] == 1) {
        const uint8_t *rank = m.rank + (size_t)mi * 28;
        const uint32_t *mk = b.masks + 2 * b.g_mbase[g];
        const uint64_t *mo = b.mask_off + n0 + g;
        for (uint64_t q = mo[i]; q < mo[i + 1]; q++) {
          int x = rbs_pick(mk[2 * q], rank), y = rbs_pick(mk[2 * q + 1], rank);
          if (x > r0) r0 = x;
          if (y > r1) r1 = y;
        }
      } else {
        const double *mw = m.mot_wt + (size_t)mi * 65536;
        double max_sc = -100.0;
        const uint32_t *mt = b.mot + b.g_obase[g];
        const uint64_t *oo = b.mot_off + n0 + g;
        for (uint64_t q = oo[i]; q < oo[i + 1]; q++) {
          double sc = mw[mt[q] & 0xffff];
          if (sc > max_sc) max_sc = sc;
        }
        double nm = m.no_mot[mi];
        mot_score = (max_sc == -4.0 || max_sc < __dadd_rn(nm, 0.69)) ? nm : max_sc;
      }
      const uint8_t *u = b.ups + (n0 + i) * 33;
      const double *w = m.upsw + (size_t)mi * 128;
      for (int k = 0; k < u[0]; k++) ups = __dadd_rn(ups, w[u[1 + k]]);
    }
    // score_start_node (see src/mscore.rs start_node_lite)
    int ndx = l.ndx, sv = l.stop_val;
    double edge_gene = 0.0;
    if (edge) edge_gene = __dadd_rn(edge_gene, 1.0);
    if (l.flags & F_NOTSTOP) edge_gene = __dadd_rn(edge_gene, 1.0);
    double ts, rsc, usc;
    if (edge) {
      ts = __ddiv_rn(__dmul_rn(EDGE_BONUS, st_wt), edge_gene);
      usc = 0.0;
      rsc = 0.0;
    } else {
      ts = __dmul_rn(m.type_wt[(size_t)mi * 3 + l.ntype], st_wt);
      double sd_score = __dmul_rn(dmax(rbs_wt[r0], rbs_wt[r1]), st_wt);
      if (m.uses_sd[mi] == 1) {
        rsc = sd_score;
      } else {
        rsc = __dmul_rn(st_wt, mot_score);
        if (rsc < sd_score && m.no_mot[mi] > -0.5) rsc = sd_score;
      }
      usc = ups;
      int sib = (l.flags & (conv ? F_SIB1 : F_SIB0)) != 0;
      if (!closed && ndx <= 2 && fwd) usc = __dadd_rn(usc, __dmul_rn(EDGE_UPS, st_wt));
      else if (!closed && ndx >= slen - 3 && !fwd) usc = __dadd_rn(usc, __dmul_rn(EDGE_UPS, st_wt));
      else if (sib) usc = __dadd_rn(usc, __dmul_rn(EDGE_UPS, st_wt));
    }
    if (((ndx <= 2 && fwd) || (ndx >= slen - 3 && !fwd)) && !edge && !closed) {
      edge_gene = __dadd_rn(edge_gene, 1.0);
      edge = 1;
      ts = 0.0;
      usc = __ddiv_rn(__dmul_rn(EDGE_BONUS, st_wt), edge_gene);
      rsc = 0.0;
    }
    if (!edge && edge_gene == 1.0) usc = __dsub_rn(usc, __dmul_rn(__dmul_rn(0.5, EDGE_BONUS), st_wt));
    int alen = ndx - sv;
    if (alen < 0) alen = -alen;
    if (edge_gene == 0.0 && alen < 250) {
      double negf = __ddiv_rn(250.0, (double)__int2float_rn(alen));
      double posf = __ddiv_rn((double)__int2float_rn(alen), 250.0);
      if (rsc < 0.0) rsc = __dmul_rn(rsc, negf);
      if (usc < 0.0) usc = __dmul_rn(usc, negf);
      if (ts < 0.0) ts = __dmul_rn(ts, negf);
      if (rsc > 0.0) rsc = __dmul_rn(rsc, posf);
      if (usc > 0.0) usc = __dmul_rn(usc, posf);
      if (ts > 0.0) ts = __dmul_rn(ts, posf);
    }
    double c = cs[o];
    if (slen < 3000 && edge_gene == 0.0 && (c < 5.0 || alen < 120))
      c = __dsub_rn(c, __dmul_rn(META_PEN, dmax(0.0, __ddiv_rn((double)(3000 - slen), 2700.0))));
    double s = __dadd_rn(__dadd_rn(ts, rsc), usc);
    if (c < 0.0) {
      if (edge_gene > 0.0 && !edge) {
        if (slen > 1500) s = __dsub_rn(s, st_wt);
        else s = __dsub_rn(s, __dsub_rn(10.31, __dmul_rn(0.004, (double)slen)));
      } else if (slen < 3000 && edge) {
        double min_meta_len = __dmul_rn(__dsqrt_rn((double)slen), 5.0);
        if ((double)alen >= min_meta_len) {
          if (c >= 0.0) c = -1.0;
          s = 0.0;
          usc = 0.0;
        }
      } else {
        s = __dsub_rn(s, 0.5);
      }
    } else if (c < 5.0 && alen < 120 && s < 0.0) {
      s = __dsub_rn(s, st_wt);
    }
    cs[o] = c;
    ss[o] = s;
    rs[o] = rsc;
    us[o] = usc;
  }
}


// ---- K4: gene-calling DP (src/dpfast.rs dprog_with, flag 1) -------------
#define K_FS 0
#define K_FT 1
#define K_RS 2
#define K_RT 3
#define MAX_SAM_OVLP 60
#define OPER_DIST 60
#define MAX_OPP_OVLP 200

struct DpNode {
  const PfLite *l;
  const double *c, *s, *r, *u;
  double *sc;
  int32_t *tb, *ov, *sp;
};

__device__ __forceinline__ int strand_of(const PfLite &n) { return (n.flags & F_FWD) ? 1 : -1; }
__device__ __forceinline__ int is_stop(const PfLite &n) { return (n.flags & F_STOP) != 0; }

// intergenic_mod(n1, n2, st_wt), literal
__device__ double imod(const DpNode &N, int a, int b, double st) {
  const PfLite &n1 = N.l[a], &n2 = N.l[b];
  int s1 = strand_of(n1), s2 = strand_of(n2);
  double rval = 0.0, ovlp = 0.0;
  if ((s1 == 1 && s2 == 1 && (n1.ndx + 2 == n2.ndx || n1.ndx - 1 == n2.ndx)) ||
      (s1 == -1 && s2 == -1 && (n1.ndx + 2 == n2.ndx || n1.ndx - 1 == n2.ndx))) {
    if (s1 == 1 && N.r[b] < 0.0) rval = __dsub_rn(rval, N.r[b]);
    if (s1 == -1 && N.r[a] < 0.0) rval = __dsub_rn(rval, N.r[a]);
    if (s1 == 1 && N.u[b] < 0.0) rval = __dsub_rn(rval, N.u[b]);
    if (s1 == -1 && N.u[a] < 0.0) rval = __dsub_rn(rval, N.u[a]);
  }
  int dist = n1.ndx - n2.ndx;
  if (dist < 0) dist = -dist;
  if (s1 == 1 && s2 == 1 && n1.ndx + 2 >= n2.ndx) ovlp = 1.0;
  else if (s1 == -1 && s2 == -1 && n1.ndx >= n2.ndx + 2) ovlp = 1.0;
  if (dist > 3 * OPER_DIST || s1 != s2) {
    rval = __dsub_rn(rval, __dmul_rn(0.15, st));
  } else if ((dist <= OPER_DIST && ovlp == 0.0) || (double)dist < __dmul_rn(0.25, (double)OPER_DIST)) {
    rval = __dadd_rn(rval, __dmul_rn(__dmul_rn(__dsub_rn(2.0, __ddiv_rn((double)dist, (double)OPER_DIST)), 0.15), st));
  }
  return rval;
}

// score_connection (flag 1) without mutation; returns 0 if invalid
__device__ int conn(const DpNode &N, int p1, int p2, double st, double *val, int *mfr) {
  const PfLite &n1 = N.l[p1], &n2 = N.l[p2];
  int s1 = strand_of(n1), s2 = strand_of(n2), t1 = is_stop(n1), t2 = is_stop(n2);
  int left = n1.ndx, right = n2.ndx, ovlp = 0, maxfr = -1;
  double score = 0.0;
  (void)right;
  if (!t1 && !t2 && s1 == s2) return 0;
  else if (s1 == 1 && !t1 && s2 == -1) return 0;
  else if (s1 == -1 && t1 && s2 == 1) return 0;
  else if (s1 == -1 && !t1 && s2 == 1 && t2) return 0;
  if (N.tb[p1] == -1 && s1 == 1 && t1) return 0;
  if (N.tb[p1] == -1 && s1 == -1 && !t1) return 0;
  else if (s1 == s2 && s1 == 1 && !t1 && t2) {
    if (n2.stop_val >= n1.ndx) return 0;
    if (n1.ndx % 3 != n2.ndx % 3) return 0;
    score = __dadd_rn(N.c[p1], N.s[p1]);
  } else if (s1 == s2 && s1 == -1 && t1 && !t2) {
    if (n1.stop_val <= n2.ndx) return 0;
    if (n1.ndx % 3 != n2.ndx % 3) return 0;
    score = __dadd_rn(N.c[p2], N.s[p2]);
  } else if (s1 == 1 && t1 && s2 == 1 && !t2) {
    left += 2;
    if (left >= right) return 0;
    score = imod(N, p1, p2, st);
  } else if (s1 == 1 && t1 && s2 == -1 && t2) {
    left += 2;
    right -= 2;
    if (left >= right) return 0;
    maxfr = -1;
    double maxval = 0.0;
    for (int i = 0; i < 3; i++) {
      int q = N.sp[3 * p2 + i];
      if (q == -1) continue;
      const PfLite &n3 = N.l[q];
      ovlp = left - n3.stop_val + 3;
      if (ovlp <= 0 || ovlp >= MAX_OPP_OVLP) continue;
      if (ovlp >= n3.ndx - left) continue;
      if (N.tb[p1] == -1) continue;
      if (ovlp >= n3.stop_val - N.l[N.tb[p1]].ndx - 2) continue;
      double v = __dadd_rn(__dadd_rn(N.c[q], N.s[q]), imod(N, q, p2, st));
      if (v > maxval) {
        maxfr = i;
        maxval = v;
      }
    }
    if (maxfr != -1) {
      int q = N.sp[3 * p2 + maxfr];
      score = __dadd_rn(__dadd_rn(N.c[q], N.s[q]), imod(N, q, p2, st));
    } else {
      score = imod(N, p1, p2, st);
    }
  } else if (s1 == -1 && !t1 && s2 == -1 && t2) {
    right -= 2;
    if (left >= right) return 0;
    score = imod(N, p1, p2, st);
  } else if (s1 == -1 && !t1 && s2 == 1 && !t2) {
    if (left >= right) return 0;
    score = imod(N, p1, p2, st);
  } else if (s1 == 1 && s2 == 1 && t1 && t2) {
    if (n2.stop_val >= n1.ndx) return 0;
    int q = N.sp[3 * p1 + n2.ndx % 3];
    if (q == -1) return 0;
    score = __dadd_rn(__dadd_rn(N.c[q], N.s[q]), imod(N, p1, q, st));
  } else if (s1 == -1 && s2 == -1 && t1 && t2) {
    if (n1.stop_val <= n2.ndx) return 0;
    int q = N.sp[3 * p2 + n1.ndx % 3];
    if (q == -1) return 0;
    score = __dadd_rn(__dadd_rn(N.c[q], N.s[q]), imod(N, q, p2, st));
  } else if (s1 == 1 && t1 && s2 == -1 && !t2) {
    if (n2.stop_val - 2 >= n1.ndx + 2) return 0;
    ovlp = (n1.ndx + 2) - (n2.stop_val - 2) + 1;
    if (ovlp >= MAX_OPP_OVLP) return 0;
    if ((n1.ndx + 2 - n2.stop_val - 2 + 1) >= (n2.ndx - n1.ndx + 3 + 1)) return 0;
    int bnd = N.tb[p1] == -1 ? 0 : N.l[N.tb[p1]].ndx;
    if ((n1.ndx + 2 - n2.stop_val - 2 + 1) >= (n2.stop_val - 3 - bnd + 1)) return 0;
    score = __dsub_rn(__dadd_rn(N.c[p2], N.s[p2]), __dmul_rn(0.15, st));
  }
  *val = __dadd_rn(N.sc[p1], score);
  *mfr = maxfr;
  return 1;
}

struct Best {
  double v;
  int64_t j;
  int mf;
  __device__ void offer(double nv, int64_t nj, int nmf) {
    if (nv > v || (nv == v && nj > j)) {
      v = nv;
      j = nj;
      mf = nmf;
    }
  }
};

struct Deque {
  double *s;
  uint32_t *j;
  uint32_t head, len;
  __device__ void push(double x, uint32_t jj) {
    if (x != x) return;
    while (len > head && s[len - 1] <= x) len--;
    s[len] = x;
    j[len] = jj;
    len++;
  }
  __device__ void evict(uint32_t mn) {
    while (head < len && j[head] < mn) head++;
  }
  __device__ int query(double c, double *v, uint32_t *jj) {
    if (head >= len) return 0;
    double vv = __dadd_rn(s[head], c);
    uint32_t k = head;
    while (k + 1 < len && __dadd_rn(s[k + 1], c) == vv) k++;
    *v = vv;
    *jj = j[k];
    return 1;
  }
};

__device__ __forceinline__ double dist_tab(int d, double st, double far) {
  if (d > 180) return far;
  double rval = 0.0;
  if (d <= OPER_DIST || (double)d < __dmul_rn(0.25, (double)OPER_DIST))
    rval = __dadd_rn(rval, __dmul_rn(__dmul_rn(__dsub_rn(2.0, __ddiv_rn((double)d, (double)OPER_DIST)), 0.15), st));
  return rval;
}

__device__ __forceinline__ uint64_t lbound(const int32_t *v, uint64_t a, uint64_t b, int32_t x) {
  while (a < b) {
    uint64_t m = (a + b) / 2;
    if (v[m] < x) a = m + 1;
    else b = m;
  }
  return a;
}

__global__ void k_dp(PfBatch b, DevModels m, const double *cs, const double *ss, const double *rs, const double *us,
                     double *nsc, int32_t *ntb, int32_t *nov, int32_t *nsp, double *lsc, double *dqs, uint32_t *dqj,
                     double *out) {
  int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= b.npair) return;
  int g = b.pair_g[p], mi = b.pair_m[p];
  uint64_t n0 = b.g_node[g];
  int nn = (int)(b.g_node[g + 1] - n0);
  uint64_t o = b.pair_out[p];
  DpNode N;
  N.l = b.lite + n0;
  N.c = cs + o;
  N.s = ss + o;
  N.r = rs + o;
  N.u = us + o;
  N.sc = nsc + o;
  N.tb = ntb + o;
  N.ov = nov + o;
  N.sp = nsp + 3 * o;
  double st = m.st_wt[mi];
  const uint8_t *kind = b.dp_kind + n0;
  const uint32_t *dmin = b.dp_min + n0, *dr = b.dp_r + 6 * n0, *dpos = b.dp_pos + n0;
  const uint64_t *lo = b.dp_loff + (uint64_t)g * 9;
  const uint32_t *ft = b.dp_list + lo[0], *rsl = b.dp_list + lo[1], *rt = b.dp_list + lo[2];
  const int32_t *ft_ndx = b.dp_lval + lo[0], *rs_ndx = b.dp_lval + lo[1], *rt_sv = b.dp_lval + lo[2];
  uint32_t nft = (uint32_t)(lo[1] - lo[0]), nrs = (uint32_t)(lo[2] - lo[1]);
  double *ft_sc = lsc + b.pair_lsc[p], *rs_sc = ft_sc + nft;
  // record_overlapping_starts (flag 1)
  for (int i = 0; i < nn; i++) {
    N.sp[3 * i] = N.sp[3 * i + 1] = N.sp[3 * i + 2] = -1;
    N.ov[i] = -1;
    N.sc[i] = 0.0;
    N.tb[i] = -1;
    const PfLite &ni = N.l[i];
    if (!is_stop(ni) || (ni.flags & F_EDGE)) continue;
    double max_sc = -100.0;
    if (ni.flags & F_FWD) {
      for (int j = i + 3; j >= 0; j--) {
        if (j >= nn || N.l[j].ndx > ni.ndx + 2) continue;
        if (N.l[j].ndx + MAX_SAM_OVLP < ni.ndx) break;
        const PfLite &nj = N.l[j];
        if ((nj.flags & F_FWD) && !is_stop(nj)) {
          if (nj.stop_val <= ni.ndx) continue;
          int fr = nj.ndx % 3;
          double v = __dadd_rn(__dadd_rn(N.c[j], N.s[j]), imod(N, i, j, st));
          if (v > max_sc) {
            N.sp[3 * i + fr] = j;
            max_sc = v;
          }
        }
      }
    } else {
      for (int j = i - 3; j < nn; j++) {
        if (j < 0 || N.l[j].ndx < ni.ndx - 2) continue;
        if (N.l[j].ndx - MAX_SAM_OVLP > ni.ndx) break;
        const PfLite &nj = N.l[j];
        if (!(nj.flags & F_FWD) && !is_stop(nj)) {
          if (nj.stop_val >= ni.ndx) continue;
          int fr = nj.ndx % 3;
          double v = __dadd_rn(__dadd_rn(N.c[j], N.s[j]), imod(N, j, i, st));
          if (v > max_sc) {
            N.sp[3 * i + fr] = j;
            max_sc = v;
          }
        }
      }
    }
  }
  for (uint32_t q = 0; q < nft; q++) ft_sc[q] = -INFINITY;
  for (uint32_t q = 0; q < nrs; q++) rs_sc[q] = -INFINITY;
  double far = __dsub_rn(0.0, __dmul_rn(0.15, st));
  uint64_t dq = 2 * b.pair_lsc[p];
  Deque d_fs_ft = {dqs + dq, dqj + dq, 0, 0};
  Deque d_rt_ft = {dqs + dq + nft, dqj + dq + nft, 0, 0};
  Deque d_fs_rs = {dqs + dq + 2 * nft, dqj + dq + 2 * nft, 0, 0};
  Deque d_rt_rs = {dqs + dq + 2 * nft + nrs, dqj + dq + 2 * nft + nrs, 0, 0};
  uint32_t p_fs_ft = 0, p_fs_rs = 0, p_rt_rs = 0, p_rt_ft = 0;
  for (int i = 0; i < nn; i++) {
    uint32_t mn = dmin[i];
    const uint32_t *rr = dr + 6 * i;
    Best best = {0.0, -1, N.ov[i]};
    int ki = kind[i];
    int ndx_i = N.l[i].ndx;
    double v;
    uint32_t jj;
    int mf;
    if (ki == K_FS) {
      while (p_fs_ft < nft && ft[p_fs_ft] < (uint32_t)i && ft_ndx[p_fs_ft] < ndx_i - 180) {
        if (ft_sc[p_fs_ft] > -INFINITY) d_fs_ft.push(ft_sc[p_fs_ft], ft[p_fs_ft]);
        p_fs_ft++;
      }
      d_fs_ft.evict(mn);
      if (d_fs_ft.query(far, &v, &jj)) best.offer(v, jj, -1);
      uint32_t a = rr[0] > p_fs_ft ? rr[0] : p_fs_ft, bb = rr[1];
      for (uint32_t q = a; q < bb; q++) {
        int nj = ft_ndx[q];
        if (nj + 2 >= ndx_i) continue;
        double s = ft_sc[q];
        if (s == -INFINITY) continue;
        best.offer(__dadd_rn(s, dist_tab(ndx_i - nj, st, far)), ft[q], -1);
      }
      while (p_fs_rs < nrs && rsl[p_fs_rs] < (uint32_t)i) {
        if (rs_sc[p_fs_rs] > -INFINITY && rs_ndx[p_fs_rs] < ndx_i) d_fs_rs.push(rs_sc[p_fs_rs], rsl[p_fs_rs]);
        p_fs_rs++;
      }
      d_fs_rs.evict(mn);
      if (d_fs_rs.query(far, &v, &jj)) best.offer(v, jj, -1);
    } else if (ki == K_RT) {
      int svs[3];
      for (int k = 0; k < 3; k++) {
        int q = N.sp[3 * i + k];
        svs[k] = q != -1 ? N.l[q].stop_val : INT_MIN;
      }
      int right = ndx_i - 2;
      while (p_rt_ft < nft && ft[p_rt_ft] < (uint32_t)i && ft_ndx[p_rt_ft] + 2 < right) {
        if (ft_sc[p_rt_ft] > -INFINITY) d_rt_ft.push(ft_sc[p_rt_ft], ft[p_rt_ft]);
        p_rt_ft++;
      }
      d_rt_ft.evict(mn);
      int fallback = 0;
#define IS_NEAR(nj_)                                                                         \
  ((svs[0] != INT_MIN && (nj_) + 2 - svs[0] + 3 > 0 && (nj_) + 2 - svs[0] + 3 < MAX_OPP_OVLP) || \
   (svs[1] != INT_MIN && (nj_) + 2 - svs[1] + 3 > 0 && (nj_) + 2 - svs[1] + 3 < MAX_OPP_OVLP) || \
   (svs[2] != INT_MIN && (nj_) + 2 - svs[2] + 3 > 0 && (nj_) + 2 - svs[2] + 3 < MAX_OPP_OVLP))
      if (d_rt_ft.query(far, &v, &jj)) {
        if (IS_NEAR(N.l[jj].ndx)) fallback = 1;
        else best.offer(v, jj, -1);
      }
      uint32_t a = rr[0], bb = rr[1];
      if (fallback) {
        for (uint32_t q = a; q < bb; q++) {
          double s = ft_sc[q];
          if (s == -INFINITY) continue;
          int nj = ft_ndx[q];
          if (nj + 2 >= right) continue;
          int j = ft[q];
          if (IS_NEAR(nj)) {
            if (conn(N, j, i, st, &v, &mf)) best.offer(v, j, mf);
          } else {
            best.offer(__dadd_rn(s, far), j, -1);
          }
        }
      } else {
        for (int k = 0; k < 3; k++) {
          int sv = svs[k];
          if (sv == INT_MIN) continue;
          uint64_t pa = lbound(ft_ndx, a, bb, sv - 4), pb = lbound(ft_ndx, a, bb, sv + 195);
          for (uint64_t q = pa; q < pb; q++) {
            int nj = ft_ndx[q];
            if (nj + 2 >= right || ft_sc[q] == -INFINITY) continue;
            int first = -1;
            for (int k2 = 0; k2 < 3; k2++) {
              int s2 = svs[k2];
              if (s2 != INT_MIN && nj + 2 - s2 + 3 > 0 && nj + 2 - s2 + 3 < MAX_OPP_OVLP) {
                first = k2;
                break;
              }
            }
            if (svs[first] != sv) continue;
            int j = ft[q];
            if (conn(N, j, i, st, &v, &mf)) best.offer(v, j, mf);
          }
        }
      }
#undef IS_NEAR
      while (p_rt_rs < nrs && rsl[p_rt_rs] < (uint32_t)i && rs_ndx[p_rt_rs] < ndx_i - 180) {
        if (rs_sc[p_rt_rs] > -INFINITY) d_rt_rs.push(rs_sc[p_rt_rs], rsl[p_rt_rs]);
        p_rt_rs++;
      }
      d_rt_rs.evict(mn);
      if (d_rt_rs.query(far, &v, &jj)) best.offer(v, jj, -1);
      a = rr[2] > p_rt_rs ? rr[2] : p_rt_rs;
      bb = rr[3];
      for (uint32_t q = a; q < bb; q++) {
        int nj = rs_ndx[q];
        if (nj >= right) continue;
        double s = rs_sc[q];
        if (s == -INFINITY) continue;
        best.offer(__dadd_rn(s, dist_tab(ndx_i - nj, st, far)), rsl[q], -1);
      }
      for (uint32_t q = rr[4]; q < rr[5]; q++) {
        if (rt_sv[q] <= ndx_i) continue;
        int j = rt[q];
        if (conn(N, j, i, st, &v, &mf)) best.offer(v, j, mf);
      }
    } else {
      int f = ndx_i % 3;
      const uint32_t *l0 = b.dp_list + (ki == K_FT ? lo[3 + f] : lo[6 + f]);
      for (uint32_t q = rr[0]; q < rr[1]; q++) {
        int j = l0[q];
        if (conn(N, j, i, st, &v, &mf)) best.offer(v, j, mf);
      }
      for (uint32_t q = rr[2]; q < rr[3]; q++) {
        int j = ft[q];
        if (conn(N, j, i, st, &v, &mf)) best.offer(v, j, mf);
      }
    }
    if (best.j >= 0) {
      N.sc[i] = best.v;
      N.tb[i] = (int32_t)best.j;
      N.ov[i] = best.mf;
    }
    double ok = N.tb[i] != -1 ? N.sc[i] : -INFINITY;
    if (ki == K_FT) ft_sc[dpos[i]] = ok;
    else if (ki == K_RS) rs_sc[dpos[i]] = ok;
  }
  // dprog_finish: path start = last maximum over fwd stops / rev starts
  double max_sc = -1.0;
  int max_ndx = -1;
  for (int i = nn - 1; i >= 0; i--) {
    const PfLite &n = N.l[i];
    int fwd = (n.flags & F_FWD) != 0, st_ = is_stop(n);
    if (fwd && !st_) continue;
    if (!fwd && st_) continue;
    if (N.sc[i] > max_sc) {
      max_sc = N.sc[i];
      max_ndx = i;
    }
  }
  out[p] = (max_ndx < 0 || N.tb[max_ndx] == -1) ? 0.0 : N.sc[max_ndx];
}

extern "C" {

// Returns an opaque context, or NULL when no usable device exists.
void *pf_cuda_init(int device, const PfModels *hm, char *info, int info_len) {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess || n <= 0) return NULL;
  if (device < 0 || device >= n) device = 0;
  if (cudaSetDevice(device) != cudaSuccess) return NULL;
  cudaDeviceProp pr;
  if (cudaGetDeviceProperties(&pr, device) != cudaSuccess) return NULL;
  Ctx *c = (Ctx *)calloc(1, sizeof(Ctx));
  c->dev = device;
  snprintf(c->name, sizeof c->name, "%.200s (sm_%d%d, %.1f GiB)", pr.name, pr.major, pr.minor,
           pr.totalGlobalMem / 1073741824.0);
  if (info && info_len > 0) snprintf(info, info_len, "%s", c->name);
  int nm = hm->nm;
  c->m.nm = nm;
  g_up_bytes = 0;
  if (up(&c->m.dc, hm->dc, (size_t)nm * 4096) || up(&c->m.mot_wt, hm->mot_wt, (size_t)nm * 65536) ||
      up(&c->m.rbs_wt, hm->rbs_wt, (size_t)nm * 28) || up(&c->m.rank, hm->rank, (size_t)nm * 28) ||
      up(&c->m.upsw, hm->upsw, (size_t)nm * 128) || up(&c->m.type_wt, hm->type_wt, (size_t)nm * 3) ||
      up(&c->m.st_wt, hm->st_wt, (size_t)nm) || up(&c->m.no_mot, hm->no_mot, (size_t)nm) ||
      up(&c->m.uses_sd, hm->uses_sd, (size_t)nm) || up(&c->m.lf_tab, hm->lf_tab, (size_t)nm * 1001) ||
      up(&c->m.lf_big, hm->lf_big, (size_t)nm)) {
    free(c);
    return NULL;
  }
  if (ck(cudaStreamCreate(&c->st), "stream")) {
    free(c);
    return NULL;
  }
  c->model_bytes = c->peak = g_up_bytes;
  return c;
}

// Upload the sequence-level (group) data of a batch; stays resident until
// the next load. Returns 0 on success.
int pf_cuda_load(void *ctx, const PfBatch *hb) {
  Ctx *c = (Ctx *)ctx;
  // the current device is per host thread; callers may use any thread
  if (ck(cudaSetDevice(c->dev), "set device")) return 1;
  PfBatch b = *hb;
  int ng = hb->ng;
  uint64_t nn = hb->nnodes;
  int k = 0;
#define STAGE(field, n)                                                            \
  do {                                                                             \
    const void *dd;                                                                \
    if (stage(c, k++, hb->field, (size_t)(n) * sizeof(*hb->field), &dd)) return 1; \
    b.field = (__typeof__(b.field))dd;                                             \
  } while (0)
  STAGE(g_slen, ng);
  STAGE(g_node, ng + 1);
  STAGE(lite, nn);
  STAGE(ch_term, (size_t)ng * 6 + 1);
  STAGE(terms, hb->ch_term[(size_t)ng * 6]);
  STAGE(ch_ev, (size_t)ng * 6 + 1);
  STAGE(events, 2 * hb->ch_ev[(size_t)ng * 6]);
  STAGE(fl_off, (size_t)ng * 6 + 1);
  STAGE(fl, hb->fl_off[(size_t)ng * 6]);
  STAGE(mask_off, nn + ng);
  STAGE(masks, 2 * (ng ? hb->g_mbase[ng - 1] + hb->mask_off[nn + ng - 1] : 0));
  STAGE(mot_off, nn + ng);
  STAGE(mot, ng ? hb->g_obase[ng - 1] + hb->mot_off[nn + ng - 1] : 0);
  STAGE(g_mbase, ng);
  STAGE(g_obase, ng);
  STAGE(ups, nn * 33);
  STAGE(dp_kind, nn);
  STAGE(dp_min, nn);
  STAGE(dp_r, nn * 6);
  STAGE(dp_pos, nn);
  STAGE(dp_loff, (size_t)ng * 9 + 1);
  STAGE(dp_list, hb->dp_loff[(size_t)ng * 9]);
  STAGE(dp_lval, hb->dp_loff[(size_t)ng * 9]);
  c->g = b;
  return ck(cudaStreamSynchronize(c->st), "load");
}

// Score and run the DP for the pairs in hb (pair_* fields, nout, nlsc,
// npair) against the loaded groups. out_path: npair path scores (the value
// upstream compares across models). If oc != NULL also returns the four node
// score arrays (nout each; for verification).
int pf_cuda_run(void *ctx, const PfBatch *hb, double *out_path, double *oc, double *os, double *orr, double *ou) {
  Ctx *c = (Ctx *)ctx;
  if (ck(cudaSetDevice(c->dev), "set device")) return 1;
  PfBatch b = c->g;
  int k = 24;
  STAGE(pair_g, hb->npair);
  STAGE(pair_m, hb->npair);
  STAGE(pair_conv, hb->npair);
  STAGE(pair_out, hb->npair);
  STAGE(pair_lsc, hb->npair);
#undef STAGE
  b.npair = hb->npair;
  b.nout = hb->nout;
  b.nlsc = hb->nlsc;
  size_t no = hb->nout, nl = hb->nlsc;
  // scores (4 x no), node scratch (sc 8B, tb/ov 4B, sp 12B), list scratch
  // (8B) and deques (2 x nl x (8B + 4B)), path scores
  if (ensure(c, 30, no * 4 * sizeof(double) + 64) || ensure(c, 31, no * sizeof(double) + 64) ||
      ensure(c, 32, no * 5 * sizeof(int32_t) + 64) || ensure(c, 33, nl * sizeof(double) + 64) ||
      ensure(c, 34, 2 * nl * sizeof(double) + 64) || ensure(c, 35, 2 * nl * sizeof(uint32_t) + 64) ||
      ensure(c, 36, hb->npair * sizeof(double) + 64))
    return 1;
  double *cs = (double *)c->buf[30], *ss = cs + no, *rs = ss + no, *us = rs + no;
  if (ck(cudaMemsetAsync(cs, 0, no * 4 * sizeof(double), c->st), "memset")) return 1;
  static int prof = -1;
  if (prof < 0) prof = getenv("PF_PROFILE") != NULL;
  cudaEvent_t ev[5];
  if (prof)
    for (int e = 0; e < 5; e++) cudaEventCreate(&ev[e]);
  if (prof) cudaEventRecord(ev[0], c->st);
  int64_t t1 = (int64_t)hb->npair * 6;
  if (t1 > 0) k_chains<<<(unsigned)((t1 + 127) / 128), 128, 0, c->st>>>(b, c->m, cs);
  int64_t t2 = (int64_t)hb->npair * 3;
  if (prof) cudaEventRecord(ev[1], c->st);
  if (t2 > 0) k_finish<<<(unsigned)((t2 + 127) / 128), 128, 0, c->st>>>(b, c->m, cs);
  if (prof) cudaEventRecord(ev[2], c->st);
  for (int p0 = 0; p0 < hb->npair; p0 += 65535) {
    int np = hb->npair - p0 < 65535 ? hb->npair - p0 : 65535;
    PfBatch bb = b;
    bb.pair_g += p0;
    bb.pair_m += p0;
    bb.pair_conv += p0;
    bb.pair_out += p0;
    dim3 grid(8, np);
    k_starts<<<grid, 128, 0, c->st>>>(bb, c->m, cs, ss, rs, us);
  }
  if (prof) cudaEventRecord(ev[3], c->st);
  int32_t *i32 = (int32_t *)c->buf[32];
  if (hb->npair > 0)
    k_dp<<<(unsigned)((hb->npair + 63) / 64), 64, 0, c->st>>>(
        b, c->m, cs, ss, rs, us, (double *)c->buf[31], i32, i32 + no, i32 + 2 * no, (double *)c->buf[33],
        (double *)c->buf[34], (uint32_t *)c->buf[35], (double *)c->buf[36]);
  if (prof) cudaEventRecord(ev[4], c->st);
  if (ck(cudaGetLastError(), "launch")) return 1;
  if (prof) {
    float ms[4];
    cudaEventSynchronize(ev[4]);
    for (int e = 0; e < 4; e++) cudaEventElapsedTime(&ms[e], ev[e], ev[e + 1]);
    fprintf(stderr, "[gpu] pairs=%d nodes=%llu chains %.1f ms, finish %.1f ms, starts %.1f ms, dp %.1f ms\n", hb->npair,
            (unsigned long long)no, ms[0], ms[1], ms[2], ms[3]);
    for (int e = 0; e < 5; e++) cudaEventDestroy(ev[e]);
  }
  if (ck(cudaMemcpyAsync(out_path, c->buf[36], hb->npair * sizeof(double), cudaMemcpyDeviceToHost, c->st), "D2H"))
    return 1;
  if (oc) {
    if (ck(cudaMemcpyAsync(oc, cs, no * sizeof(double), cudaMemcpyDeviceToHost, c->st), "D2H") ||
        ck(cudaMemcpyAsync(os, ss, no * sizeof(double), cudaMemcpyDeviceToHost, c->st), "D2H") ||
        ck(cudaMemcpyAsync(orr, rs, no * sizeof(double), cudaMemcpyDeviceToHost, c->st), "D2H") ||
        ck(cudaMemcpyAsync(ou, us, no * sizeof(double), cudaMemcpyDeviceToHost, c->st), "D2H"))
      return 1;
  }
  return ck(cudaStreamSynchronize(c->st), "sync");
}

void pf_cuda_free(void *ctx) {
  Ctx *c = (Ctx *)ctx;
  if (!c) return;
  for (int k = 0; k < 40; k++)
    if (c->buf[k]) cudaFree(c->buf[k]);
  cudaStreamDestroy(c->st);
  free(c);
}

// Peak device memory allocated by this context (models + batch buffers).
size_t pf_cuda_mem_used(void *ctx) {
  return ctx ? ((Ctx *)ctx)->peak : 0;
}

}  // extern "C"
