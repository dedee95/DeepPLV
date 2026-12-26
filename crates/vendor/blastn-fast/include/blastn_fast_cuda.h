#ifndef BLASTN_FAST_CUDA_H
#define BLASTN_FAST_CUDA_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BLASTN_CUDA_ABI_VERSION 1

typedef struct {
    uint32_t q_unit_flag;
    uint32_t q_pos;
} BlastnCudaSeedEntry;

typedef struct {
    uint32_t q_unit;
    uint32_t subj_oid;
    uint32_t q_start;
    uint32_t q_end;
    uint32_t s_start;
    uint32_t s_end;
    int32_t  score;
    uint32_t _pad;
} BlastnCudaRawHit;

typedef struct {
    uint32_t q_unit;
    uint32_t subj_oid;
    uint32_t q_anchor;
    uint32_t s_anchor;
} BlastnCudaGapTask;

typedef struct {
    uint32_t subj_oid;
    uint32_t s_begin;
    uint32_t s_end;
    uint32_t _pad;
} BlastnCudaTile;

typedef struct {
    uint32_t key_len;
    uint32_t span;
    uint32_t exact_word_size;
    uint32_t scan_stride;
    uint32_t template_mask;
    int32_t  reward;
    int32_t  penalty;
    int32_t  n_score;
    int32_t  x_drop_ungap;
    uint32_t _pad;
} BlastnCudaScanCfg;

typedef struct {
    int32_t reward2;
    int32_t penalty2;
    int32_t n_score2;
    int32_t gapopen2;
    int32_t gapextend2;
    int32_t scale;
    int32_t xdrop2;
    int32_t _pad;
} BlastnCudaGapCfg;

int blastn_cuda_abi_version(void);
int blastn_cuda_device_count(void);
int blastn_cuda_device_info(
    int device_id,
    char *name_out,
    int name_cap,
    int *cc_major,
    int *cc_minor,
    uint64_t *vram_bytes
);

void *blastn_cuda_create(int device_id);
void  blastn_cuda_destroy(void *ctx);

int blastn_cuda_upload_subjects(
    void *ctx,
    const uint8_t *s_2bit,
    uint64_t s_2bit_len,
    const uint8_t *s_amb,
    uint64_t s_amb_len,
    const uint64_t *s_off_2bit,
    const uint32_t *s_len,
    uint32_t num_subjs
);

int blastn_cuda_upload_queries(
    void *ctx,
    const uint8_t *q_2bit,
    uint64_t q_2bit_len,
    const uint8_t *q_amb,
    uint64_t q_amb_len,
    const uint64_t *q_off_2bit,
    const uint32_t *q_len,
    const int32_t *q_ungap_cut,
    uint32_t num_q_units
);

int blastn_cuda_upload_lookup(
    void *ctx,
    const uint32_t *bitset,
    uint32_t bitset_words,
    const uint32_t *offsets,
    uint32_t offsets_len,
    const BlastnCudaSeedEntry *entries,
    uint32_t entries_len
);

int blastn_cuda_scan_tiles(
    void *ctx,
    const BlastnCudaTile *tiles,
    uint32_t num_tiles,
    const BlastnCudaScanCfg *cfg,
    BlastnCudaRawHit *out_hits,
    uint32_t out_cap,
    uint32_t *out_count
);

int blastn_cuda_gapped_score_batch(
    void *ctx,
    const BlastnCudaGapTask *tasks,
    uint32_t num_tasks,
    const BlastnCudaGapCfg *cfg,
    int32_t *out_scores
);

#ifdef __cplusplus
}
#endif

#endif /* BLASTN_FAST_CUDA_H */
