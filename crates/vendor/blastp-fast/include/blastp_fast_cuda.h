/* C ABI of the blastp-fast CUDA backend (libblastp_fast_cuda.so / libblastp_fast_cuda_cu12.so).
 * The backend is loaded with dlopen by the blastp-fast executable; it can also be driven
 * directly. All sequences use the NCBIstdaa encoding (28 letters). ABI version 5. */
#ifndef BLASTP_FAST_CUDA_H
#define BLASTP_FAST_CUDA_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  int32_t qlen, query_off, lookup_off, diag_mask, window, word_size, x_dropoff, cutoff_score,
      matrix_off, pad;
} bp_query_desc;

/* Query group: combined lookup table of several queries over their concatenation (each
 * followed by one separator position). Offsets are int32 words into the lookup blob.
 * When use_u16 == 1, entries_off and qc2m_off point to uint16_t arrays packed inside lblob. */
typedef struct {
  int32_t pv_off, start_off, entries_off, qc2m_off, minfo_off, diag_mask, nmem, use_u16;
} bp_group_desc;

/* seq: rank of the hit's entry within its lookup cell; discovery order is (oid, s_off, seq). */
typedef struct {
  int32_t query, oid, seq, q_off, s_off, q_start, s_start, length, score;
} bp_init_hit;

/* Stage-2 task. When length > 0, the GPU computes BlastGetStartForGappedAlignment from
 * (q_start, s_start, length) and derives (q_off, s_off) from the initial hit's (q_off, s_off). */
typedef struct {
  int32_t query, oid, q_off, s_off, q_start, s_start, length, restricted;
} bp_ext_task;

typedef struct {
  int32_t score, q_start, s_start, q_stop, s_stop, q_off, s_off, ok;
} bp_ext_result;

typedef struct {
  int32_t qlen, query_off, gap_open, gap_extend, x_dropoff, pad;
} bp_ext_query;

int bp_cuda_abi_version(void);
size_t bp_cuda_peak_bytes(void);
const char* bp_cuda_last_error(void);
int bp_cuda_open(int device, char* name, int name_len, int* sm_count, size_t* total_mem);
void bp_cuda_close(void);
int bp_cuda_mem_info(size_t* free_bytes, size_t* total_bytes);
int bp_cuda_upload_subjects(const uint8_t* residues, size_t nbytes, const int64_t* starts,
                            const int32_t* lens, int nseq);
/* Upload query & lookup blobs once per batch; subsequent word_hits calls reuse them. */
int bp_cuda_upload_queries(const bp_query_desc* qdesc, int nq, const int32_t* qblob,
                           size_t qblob_words, const bp_group_desc* gdesc, int ng,
                           const int32_t* lblob, size_t lblob_words);
/* Stage 1 for groups [g_lo, g_hi) against subjects [oid_lo, oid_hi). Handles both shared-memory
 * (uint16_t diag <= 4096) and arbitrarily long queries (global-memory int32_t diag).
 * Returns 0 on success, 1 if `out` overflowed (*n_out holds needed count), -1 on error. */
int bp_cuda_word_hits(int g_lo, int g_hi, int oid_lo, int oid_hi, bp_init_hit* out, int max_out,
                      int* n_out);
/* Score-only semi-gapped / restricted X-drop extension left and right of each task's start point,
 * using on-chip shared-memory ring buffers with a dynamic global-memory overflow pool. */
int bp_cuda_gapped(const bp_ext_task* tasks, int ntasks, const bp_ext_query* eq, int nq,
                   const uint8_t* qbytes, size_t qbytes_len, const int32_t* matrix,
                   bp_ext_result* out);

#ifdef __cplusplus
}
#endif
#endif
