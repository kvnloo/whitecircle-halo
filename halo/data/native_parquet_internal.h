/* Shared internal types and helpers for Halo's C11 Parquet reader. */

#ifndef HALO_NATIVE_PARQUET_INTERNAL_H
#define HALO_NATIVE_PARQUET_INTERNAL_H

#if defined(__linux__)
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#endif

#include <fcntl.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#if defined(__GNUC__) || defined(__clang__)
#define HALO_NP_INTERNAL __attribute__((visibility("hidden")))
#define HALO_NP_LIKELY(x) __builtin_expect(!!(x), 1)
#define HALO_NP_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define HALO_NP_INTERNAL
#define HALO_NP_LIKELY(x) (x)
#define HALO_NP_UNLIKELY(x) (x)
#endif

typedef struct {
    int type;
    int encoding;
    int64_t file_offset;
    size_t header_size;
    size_t compressed_size;
    size_t uncompressed_size;
    int32_t num_values;
    int32_t num_rows;
    int32_t num_nulls;
    int32_t def_bytes;
    bool compressed;
} PageInput;

typedef struct {
    uint8_t* owned;
    const uint8_t* data;
    size_t size;
    bool in_slab;
} PageDecoded;

typedef struct {
    uint32_t pos;
    uint32_t len;
} StringRef;

typedef struct {
    PageInput input;
    PageDecoded decoded;
    uint8_t* defs;
    size_t defs_len;
    uint32_t* indices;
    size_t indices_len;
    StringRef* refs;
    size_t refs_len;
    int64_t row_begin;
    int64_t data_begin;
    uint32_t nulls;
    bool scan_ok;
    /* Zero-copy page chunk outputs (populated only when zero_copy_chunks=1). */
    uint8_t* chunk_values;
    size_t chunk_values_len;
    bool chunk_values_owned;
    int32_t* chunk_offsets;
    size_t chunk_offsets_size;
    uint8_t* chunk_validity;
    size_t chunk_validity_size;
} PagePlan;

typedef struct {
    int64_t rows;
    bool has_dictionary;
    PageInput dictionary_input;
    PageDecoded dictionary;
    StringRef* dictionary_refs;
    size_t dictionary_refs_len;
    PagePlan* pages;
    size_t num_pages;
} ChunkPlan;

typedef struct {
    char* name;
    bool utf8;
    bool optional;
    int codec;
    int64_t rows;
    ChunkPlan* chunks;
    size_t num_chunks;
    size_t total_pages;
    uint8_t* values;
    bool values_mmapped;
    uint8_t* offsets;
    size_t offsets_size;
    uint8_t* validity;
    size_t validity_size;
    uint64_t value_bytes;
    int64_t null_count;
    bool use_large_offsets;
} ColumnPlan;

typedef struct {
    size_t col_idx;
    size_t chunk_idx;
    size_t page_idx;
} TaskRef;

typedef struct {
    int status;
    char error[256];
    int fd;
    void* mapping;
    size_t file_size;
    int64_t rows;
    ColumnPlan* columns;
    size_t num_columns;
    TaskRef* dict_tasks;
    size_t num_dict_tasks;
    TaskRef* page_tasks;
    size_t num_page_tasks;
    size_t* plain_task_indices;
    size_t num_plain_tasks;
    size_t* dict_page_indices;
    size_t num_dict_page_tasks;
    uint8_t* page_slab;
    size_t page_slab_bytes;
    bool page_slab_mmapped;
    size_t* page_slab_offsets;
    bool zero_copy_chunks;
} ReadContext;

static inline uint32_t halo_np_load_u32le(const uint8_t* p) {
    uint32_t v;
    memcpy(&v, p, 4);
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    v = __builtin_bswap32(v);
#endif
    return v;
}

static inline bool halo_np_read_varint64(const uint8_t** pp, const uint8_t* end, uint64_t* out) {
    const uint8_t* p = *pp;
    uint64_t value = 0;
    unsigned shift = 0;
    while (p < end && shift <= 63) {
        uint8_t c = *p++;
        value |= (uint64_t)(c & 0x7fU) << shift;
        if ((c & 0x80U) == 0) {
            *pp = p;
            *out = value;
            return true;
        }
        shift += 7;
    }
    return false;
}

static inline void halo_np_copy_err(char* dst, size_t cap, const char* msg) {
    if (!dst || cap == 0) return;
    size_t n = strlen(msg);
    if (n >= cap) n = cap - 1U;
    memcpy(dst, msg, n);
    dst[n] = '\0';
}

static inline void halo_np_set_error(ReadContext* ctx, const char* msg) {
    if (ctx->error[0] == '\0') halo_np_copy_err(ctx->error, sizeof(ctx->error), msg);
}

static inline void halo_np_free_col_values(uint8_t* ptr, size_t nbytes, bool mmapped) {
    if (!ptr) return;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (mmapped) {
        munmap(ptr, nbytes);
        return;
    }
#endif
    (void)nbytes;
    (void)mmapped;
    free(ptr);
}

/* Snappy decompressor (native_parquet_snappy.c) */
HALO_NP_INTERNAL bool halo_np_snappy_decompress(const uint8_t* src, size_t src_len, uint8_t* dst, size_t dst_len);

/* Public C ABI */
void* halo_np_open_plan(const char* path, const char* columns_csv);
void halo_np_free(void* ptr);
int64_t halo_np_num_dict_tasks(void* ptr);
int64_t halo_np_num_page_tasks(void* ptr);
int64_t halo_np_num_plain_tasks(void* ptr);
int64_t halo_np_num_dict_page_tasks(void* ptr);
int32_t halo_np_page_needs_dict(void* ptr, int64_t task_idx);
int32_t halo_np_alloc_page_slab(void* ptr);
int32_t halo_np_run_dict_range(void* ptr, int64_t start, int64_t end);
int32_t halo_np_run_page_range(void* ptr, int64_t start, int64_t end);
int32_t halo_np_run_plain_range(void* ptr, int64_t start, int64_t end, int32_t zero_copy);
int32_t halo_np_run_dict_page_range(void* ptr, int64_t start, int64_t end, int32_t zero_copy);
int32_t halo_np_alloc_output(void* ptr);
void halo_np_run_fill_range(void* ptr, int64_t start, int64_t end);
void halo_np_finalize(void* ptr);
int32_t halo_np_finalize_chunks(void* ptr);
int32_t halo_np_status(void* ptr);
const char* halo_np_error(void* ptr);
int64_t halo_np_num_rows(void* ptr);
int64_t halo_np_num_columns(void* ptr);
const char* halo_np_column_name(void* ptr, int64_t i);
int32_t halo_np_column_utf8(void* ptr, int64_t i);
int32_t halo_np_column_has_validity(void* ptr, int64_t i);
int32_t halo_np_column_large_offsets(void* ptr, int64_t i);
int64_t halo_np_column_null_count(void* ptr, int64_t i);
uint64_t halo_np_column_values_ptr(void* ptr, int64_t i);
uint64_t halo_np_column_offsets_ptr(void* ptr, int64_t i);
uint64_t halo_np_column_validity_ptr(void* ptr, int64_t i);
int64_t halo_np_column_values_size(void* ptr, int64_t i);
int64_t halo_np_column_offsets_size(void* ptr, int64_t i);
int64_t halo_np_column_validity_size(void* ptr, int64_t i);
int64_t halo_np_column_num_chunks(void* ptr, int64_t i);
int32_t halo_np_column_chunk_info(
    void* ptr,
    int64_t col_i,
    int64_t chunk_i,
    int64_t* out_rows,
    int64_t* out_nulls,
    uint64_t* out_vals_ptr,
    int64_t* out_vals_sz,
    uint64_t* out_offs_ptr,
    int64_t* out_offs_sz,
    uint64_t* out_val_ptr,
    int64_t* out_val_sz
);

#endif /* HALO_NATIVE_PARQUET_INTERNAL_H */
