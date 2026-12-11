/* Header-free pure C11 kernels for fast EOS append, truncation, mask fill, and
 * O(1) hierarchical-bitset BFD / wrapped sequence packing (bit-exact to TRL).
 * Zero C++ STL, zero <immintrin.h>, zero <pthread.h> for sub-100ms cold GCC compile.
 * Multi-threading is driven by Python ThreadPoolExecutor releasing the GIL via ctypes.CDLL.
 */

#if defined(__linux__)
#define _GNU_SOURCE
#include <sys/mman.h>
#endif
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Large-buffer allocator: anonymous mmap + MADV_HUGEPAGE on Linux (>= 2 MB) to cut 4 KB page-fault traps,
 * plain malloc elsewhere. Exact allocator provenance is recorded in *out_used_mmap for halo_free_buf. */
void* halo_alloc_buf(size_t nbytes, int32_t* out_used_mmap) {
    if (out_used_mmap) *out_used_mmap = 0;
    if (nbytes == 0) return NULL;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (nbytes >= (2U << 20)) {
        void* p = mmap(NULL, nbytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p != MAP_FAILED) {
            madvise(p, nbytes, MADV_HUGEPAGE);
            if (out_used_mmap) *out_used_mmap = 1;
            return p;
        }
    }
#endif
    return malloc(nbytes);
}

void halo_free_buf(void* ptr, size_t nbytes, int32_t used_mmap) {
    if (!ptr) return;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (used_mmap) {
        munmap(ptr, nbytes);
        return;
    }
#endif
    (void)nbytes;
    (void)used_mmap;
    free(ptr);
}

/* -------------------------------------------------------------------------
 * 1. Parallel EOS append + optional truncation + optional attention_mask
 * ------------------------------------------------------------------------- */

void halo_count_eos_range(
    const int64_t* in_off,
    int64_t row_start,
    int64_t row_end,
    int32_t cap_tokens,
    int32_t has_eos,
    int64_t* out_kept_rows,
    int64_t* out_total_tokens
) {
    int64_t kept = 0;
    int64_t total = 0;
    for (int64_t i = row_start; i < row_end; ++i) {
        int64_t len = in_off[i + 1] - in_off[i];
        if (cap_tokens >= 0 && len > (int64_t)cap_tokens) {
            len = (int64_t)cap_tokens;
        }
        int64_t out_len = len + (has_eos ? 1 : 0);
        if (out_len <= 0) {
            continue;
        }
        kept += 1;
        total += out_len;
    }
    *out_kept_rows = kept;
    *out_total_tokens = total;
}

void halo_copy_eos_range(
    const int64_t* in_off,
    const uint32_t* in_val,
    int64_t row_start,
    int64_t row_end,
    int32_t cap_tokens,
    int32_t eos_id,
    int32_t has_eos,
    int64_t out_row_base,
    int64_t out_tok_base,
    void* out_off,
    int32_t large_offsets,
    int32_t* out_val,
    int8_t* out_mask
) {
    int64_t rpos = out_row_base;
    int64_t tpos = out_tok_base;
    int32_t* off32 = (int32_t*)out_off;
    int64_t* off64 = (int64_t*)out_off;
    for (int64_t i = row_start; i < row_end; ++i) {
        int64_t s = in_off[i];
        int64_t len = in_off[i + 1] - s;
        if (cap_tokens >= 0 && len > (int64_t)cap_tokens) {
            len = (int64_t)cap_tokens;
        }
        int64_t out_len = len + (has_eos ? 1 : 0);
        if (out_len <= 0) {
            continue;
        }
        if (len > 0) {
            memcpy(out_val + tpos, in_val + s, (size_t)len * sizeof(int32_t));
        }
        if (has_eos) {
            out_val[tpos + len] = eos_id;
        }
        if (out_mask != NULL) {
            memset(out_mask + tpos, 1, (size_t)out_len);
        }
        tpos += out_len;
        rpos += 1;
        if (large_offsets) {
            off64[rpos] = tpos;
        } else {
            off32[rpos] = (int32_t)tpos;
        }
    }
}

/* -------------------------------------------------------------------------
 * 2. O(1) Hierarchical-Bitset BFD / bfd_split / wrapped Sequence Packer
 *    Bit-exact to TRL _pack_bfd and Halo _pack_wrapped_with_document_lengths.
 *    Supports both standalone multi-column Arrow tables AND fused gigatoken
 *    uint32 flat arrays with virtual trailing EOS (zero intermediate copy!).
 * ------------------------------------------------------------------------- */

typedef struct {
    int64_t orig_start;
    int32_t length;
    int32_t has_eos_tail; /* 1 if last token of this fragment is virtual eos_id */
} FragDesc;

typedef struct {
    FragDesc* ordered_frags;
    int32_t* bin_lengths;
    int32_t* bin_counts;
    int64_t* col_base_delta;
    int64_t num_frags;
    int64_t num_bins;
    int64_t total_elems;
    int32_t status; /* per-batch worker status, reduced only after worker join */
} BatchPlan;

typedef struct {
    int num_cols;
    int64_t num_rows;
    int32_t seq_length;
    int32_t overflow_mode; /* 0 = truncate (bfd), 1 = split (bfd_split), 2 = wrapped */
    int64_t eff_batch;
    int64_t num_batches;
    int32_t virtual_eos_id;
    int32_t use_virtual_eos;
    int32_t status;
    BatchPlan* plans;
    int64_t* elem_starts;
    int64_t* frag_starts;
    int64_t total_bins;
    int64_t total_elements;
    int64_t total_fragments;
    /* Copies of input column metadata pointers owned by caller during pack */
    const void** values_ptrs;
    const void** offsets_ptrs;
    int32_t* is_large;
    int64_t* array_offsets;
    int32_t* elem_bytes;
} PackContext;

static inline void read_list_bounds(
    const void* off_ptr,
    int32_t is_large,
    int64_t row,
    int64_t* out_s,
    int64_t* out_e
) {
    if (is_large) {
        const int64_t* o = (const int64_t*)off_ptr;
        *out_s = o[row];
        *out_e = o[row + 1];
    } else {
        const int32_t* o = (const int32_t*)off_ptr;
        *out_s = (int64_t)o[row];
        *out_e = (int64_t)o[row + 1];
    }
}

/* 3-level 64-bit hierarchical bitset covering spaces [0..seq_length] up to 262,144+ */
typedef struct {
    int32_t max_val;
    int32_t n0;
    int32_t n1;
    int32_t n2;
    uint64_t* l0;
    uint64_t* l1;
    uint64_t* l2;
} HBitset;

static bool hbitset_init(HBitset* bs, int32_t max_val) {
    bs->max_val = max_val;
    bs->n0 = (max_val >> 6) + 1;
    bs->n1 = ((bs->n0 - 1) >> 6) + 1;
    bs->n2 = ((bs->n1 - 1) >> 6) + 1;
    bs->l0 = (uint64_t*)calloc((size_t)bs->n0, sizeof(uint64_t));
    bs->l1 = (uint64_t*)calloc((size_t)bs->n1, sizeof(uint64_t));
    bs->l2 = (uint64_t*)calloc((size_t)bs->n2, sizeof(uint64_t));
    return bs->l0 != NULL && bs->l1 != NULL && bs->l2 != NULL;
}

static void hbitset_free(HBitset* bs) {
    free(bs->l0);
    free(bs->l1);
    free(bs->l2);
    bs->l0 = bs->l1 = bs->l2 = NULL;
}

static void hbitset_reset(HBitset* bs) {
    memset(bs->l0, 0, (size_t)bs->n0 * sizeof(uint64_t));
    memset(bs->l1, 0, (size_t)bs->n1 * sizeof(uint64_t));
    memset(bs->l2, 0, (size_t)bs->n2 * sizeof(uint64_t));
}

static inline void hbitset_set(HBitset* bs, int32_t v) {
    int32_t w0 = v >> 6;
    int32_t w1 = w0 >> 6;
    int32_t w2 = w1 >> 6;
    bs->l0[w0] |= (UINT64_C(1) << (v & 63));
    bs->l1[w1] |= (UINT64_C(1) << (w0 & 63));
    bs->l2[w2] |= (UINT64_C(1) << (w1 & 63));
}

static inline void hbitset_clear(HBitset* bs, int32_t v) {
    int32_t w0 = v >> 6;
    bs->l0[w0] &= ~(UINT64_C(1) << (v & 63));
    if (bs->l0[w0] == 0) {
        int32_t w1 = w0 >> 6;
        bs->l1[w1] &= ~(UINT64_C(1) << (w0 & 63));
        if (bs->l1[w1] == 0) {
            int32_t w2 = w1 >> 6;
            bs->l2[w2] &= ~(UINT64_C(1) << (w1 & 63));
        }
    }
}

static inline int32_t hbitset_find_first_ge(const HBitset* bs, int32_t v) {
    int32_t w0 = v >> 6;
    uint64_t m0 = bs->l0[w0] & (~UINT64_C(0) << (v & 63));
    if (m0 != 0) {
        return (w0 << 6) + __builtin_ctzll(m0);
    }
    int32_t w1 = w0 >> 6;
    int32_t b1 = (w0 & 63) + 1;
    if (b1 < 64) {
        uint64_t m1 = bs->l1[w1] & (~UINT64_C(0) << b1);
        if (m1 != 0) {
            int32_t nw0 = (w1 << 6) + __builtin_ctzll(m1);
            return (nw0 << 6) + __builtin_ctzll(bs->l0[nw0]);
        }
    }
    int32_t w2 = w1 >> 6;
    int32_t b2 = (w1 & 63) + 1;
    if (b2 < 64) {
        uint64_t m2 = bs->l2[w2] & (~UINT64_C(0) << b2);
        if (m2 != 0) {
            int32_t nw1 = (w2 << 6) + __builtin_ctzll(m2);
            int32_t nw0 = (nw1 << 6) + __builtin_ctzll(bs->l1[nw1]);
            return (nw0 << 6) + __builtin_ctzll(bs->l0[nw0]);
        }
    }
    for (int32_t nw2 = w2 + 1; nw2 < bs->n2; ++nw2) {
        uint64_t m2 = bs->l2[nw2];
        if (m2 != 0) {
            int32_t nw1 = (nw2 << 6) + __builtin_ctzll(m2);
            int32_t nw0 = (nw1 << 6) + __builtin_ctzll(bs->l1[nw1]);
            return (nw0 << 6) + __builtin_ctzll(bs->l0[nw0]);
        }
    }
    return bs->max_val;
}

void* halo_pack_create(
    int32_t num_cols,
    const void* const* values_ptrs,
    const void* const* offsets_ptrs,
    const int32_t* is_large,
    const int64_t* array_offsets,
    const int32_t* elem_bytes,
    int64_t num_rows,
    int32_t seq_length,
    int32_t overflow_mode,
    int64_t batch_size,
    int32_t virtual_eos_id,
    int32_t use_virtual_eos
) {
    PackContext* ctx = (PackContext*)calloc(1, sizeof(PackContext));
    if (!ctx) return NULL;
    ctx->num_cols = num_cols;
    ctx->num_rows = num_rows;
    ctx->seq_length = seq_length;
    ctx->overflow_mode = overflow_mode;
    ctx->virtual_eos_id = virtual_eos_id;
    ctx->use_virtual_eos = use_virtual_eos;
    ctx->status = 0;

    if (num_rows <= 0 || num_cols <= 0 || seq_length <= 0) {
        ctx->num_batches = 0;
        return ctx;
    }

    ctx->eff_batch = (batch_size > 0 && batch_size < num_rows) ? batch_size : num_rows;
    ctx->num_batches = (num_rows + ctx->eff_batch - 1) / ctx->eff_batch;
    ctx->plans = (BatchPlan*)calloc((size_t)ctx->num_batches, sizeof(BatchPlan));
    ctx->values_ptrs = (const void**)malloc((size_t)num_cols * sizeof(void*));
    ctx->offsets_ptrs = (const void**)malloc((size_t)num_cols * sizeof(void*));
    ctx->is_large = (int32_t*)malloc((size_t)num_cols * sizeof(int32_t));
    ctx->array_offsets = (int64_t*)malloc((size_t)num_cols * sizeof(int64_t));
    ctx->elem_bytes = (int32_t*)malloc((size_t)num_cols * sizeof(int32_t));
    if (!ctx->plans || !ctx->values_ptrs || !ctx->offsets_ptrs ||
        !ctx->is_large || !ctx->array_offsets || !ctx->elem_bytes) {
        ctx->status = 1;
        return ctx;
    }
    memcpy(ctx->values_ptrs, values_ptrs, (size_t)num_cols * sizeof(void*));
    memcpy(ctx->offsets_ptrs, offsets_ptrs, (size_t)num_cols * sizeof(void*));
    memcpy(ctx->is_large, is_large, (size_t)num_cols * sizeof(int32_t));
    memcpy(ctx->array_offsets, array_offsets, (size_t)num_cols * sizeof(int64_t));
    memcpy(ctx->elem_bytes, elem_bytes, (size_t)num_cols * sizeof(int32_t));
    return ctx;
}

int64_t halo_pack_num_batches(void* ctx_ptr) {
    PackContext* ctx = (PackContext*)ctx_ptr;
    return ctx ? ctx->num_batches : 0;
}

int32_t halo_pack_plan_range(void* ctx_ptr, int64_t b_start, int64_t b_end) {
    PackContext* ctx = (PackContext*)ctx_ptr;
    if (!ctx || ctx->status != 0) return -1;
    if (b_start >= b_end) return 0;
    if (b_start < 0 || b_end > ctx->num_batches) return -1;

    const int32_t seq_len = ctx->seq_length;
    const int32_t mode = ctx->overflow_mode;
    const int32_t v_eos = ctx->use_virtual_eos;
    const void* off0 = ctx->offsets_ptrs[0];
    const int32_t large0 = ctx->is_large[0];
    const int64_t aoff0 = ctx->array_offsets[0];

    HBitset bs;
    memset(&bs, 0, sizeof(bs));
    int32_t* q_head = NULL;
    int32_t* q_tail = NULL;
    int32_t* touched = NULL;
    int32_t* cnt_head = NULL;
    int32_t* cnt_tail = NULL;
    int32_t touched_cap = 0;

    if (mode != 2) {
        if (!hbitset_init(&bs, seq_len)) return -1;
        q_head = (int32_t*)malloc((size_t)(seq_len + 1) * sizeof(int32_t));
        q_tail = (int32_t*)malloc((size_t)(seq_len + 1) * sizeof(int32_t));
        cnt_head = (int32_t*)malloc((size_t)(seq_len + 1) * sizeof(int32_t));
        cnt_tail = (int32_t*)malloc((size_t)(seq_len + 1) * sizeof(int32_t));
        touched_cap = 1024;
        touched = (int32_t*)malloc((size_t)touched_cap * sizeof(int32_t));
        if (!q_head || !q_tail || !cnt_head || !cnt_tail || !touched) {
            hbitset_free(&bs);
            free(q_head); free(q_tail); free(cnt_head); free(cnt_tail); free(touched);
            return -1;
        }
        for (int32_t i = 0; i <= seq_len; ++i) {
            q_head[i] = -1;
            q_tail[i] = -1;
            cnt_head[i] = -1;
            cnt_tail[i] = -1;
        }
    }

    int32_t rc = 0;
    int32_t touched_n = 0;
    size_t frag_cap = 2048;
    FragDesc* frags = (FragDesc*)malloc(frag_cap * sizeof(FragDesc));
    if (!frags) rc = -1;

    for (int64_t bi = b_start; bi < b_end && rc == 0; ++bi) {
        const int64_t r0 = bi * ctx->eff_batch;
        const int64_t r1 = (r0 + ctx->eff_batch < ctx->num_rows) ? (r0 + ctx->eff_batch) : ctx->num_rows;
        BatchPlan* bp = &ctx->plans[bi];

        if (mode == 2) {
            /* Wrapped mode: exact match to TRL _pack_wrapped + _pack_wrapped_with_document_lengths */
            size_t of_cap = 2048, of_n = 0;
            size_t bl_cap = 512, bl_n = 0;
            FragDesc* of = (FragDesc*)malloc(of_cap * sizeof(FragDesc));
            int32_t* bl = (int32_t*)malloc(bl_cap * sizeof(int32_t));
            int32_t* bc = (int32_t*)malloc(bl_cap * sizeof(int32_t));
            if (!of || !bl || !bc) {
                free(of); free(bl); free(bc);
                rc = -1;
                break;
            }
            int32_t cur_len = 0, cur_cnt = 0;
            int64_t batch_elems = 0;
            for (int64_t r = r0; r < r1; ++r) {
                int64_t s = 0, e = 0;
                read_list_bounds(off0, large0, aoff0 + r, &s, &e);
                int64_t raw_len = e - s;
                int64_t rem = raw_len + (v_eos ? 1 : 0);
                int64_t cur = s;
                while (rem > 0) {
                    int32_t space = seq_len - cur_len;
                    int32_t take = (rem < (int64_t)space) ? (int32_t)rem : space;
                    int32_t eos_tail = (v_eos && rem == (int64_t)take) ? 1 : 0;
                    if (of_n == of_cap) {
                        of_cap *= 2;
                        FragDesc* nf = (FragDesc*)realloc(of, of_cap * sizeof(FragDesc));
                        if (!nf) { rc = -1; break; }
                        of = nf;
                    }
                    of[of_n].orig_start = cur;
                    of[of_n].length = take;
                    of[of_n].has_eos_tail = eos_tail;
                    of_n += 1;
                    batch_elems += take;
                    cur_len += take;
                    cur_cnt += 1;
                    cur += (take - eos_tail);
                    rem -= take;
                    if (cur_len == seq_len) {
                        if (bl_n == bl_cap) {
                            bl_cap *= 2;
                            int32_t* nbl = (int32_t*)realloc(bl, bl_cap * sizeof(int32_t));
                            int32_t* nbc = (int32_t*)realloc(bc, bl_cap * sizeof(int32_t));
                            if (!nbl || !nbc) {
                                if (nbl) bl = nbl;
                                if (nbc) bc = nbc;
                                rc = -1;
                                break;
                            }
                            bl = nbl;
                            bc = nbc;
                        }
                        bl[bl_n] = cur_len;
                        bc[bl_n] = cur_cnt;
                        bl_n += 1;
                        cur_len = 0;
                        cur_cnt = 0;
                    }
                }
                if (rc != 0) break;
            }
            if (rc == 0 && cur_len > 0) {
                if (bl_n == bl_cap) {
                    bl_cap *= 2;
                    int32_t* nbl = (int32_t*)realloc(bl, bl_cap * sizeof(int32_t));
                    int32_t* nbc = (int32_t*)realloc(bc, bl_cap * sizeof(int32_t));
                    if (!nbl || !nbc) {
                        if (nbl) bl = nbl;
                        if (nbc) bc = nbc;
                        rc = -1;
                    } else {
                        bl = nbl;
                        bc = nbc;
                    }
                }
                if (rc == 0) {
                    bl[bl_n] = cur_len;
                    bc[bl_n] = cur_cnt;
                    bl_n += 1;
                }
            }
            if (rc != 0) {
                free(of); free(bl); free(bc);
                break;
            }
            bp->ordered_frags = of;
            bp->bin_lengths = bl;
            bp->bin_counts = bc;
            bp->num_frags = (int64_t)of_n;
            bp->num_bins = (int64_t)bl_n;
            bp->total_elems = batch_elems;
            if (batch_elems > 0 && !v_eos) {
                bp->col_base_delta = (int64_t*)calloc((size_t)ctx->num_cols, sizeof(int64_t));
                if (!bp->col_base_delta) { rc = -1; break; }
                int64_t s0 = 0, e0 = 0;
                read_list_bounds(off0, large0, aoff0 + r0, &s0, &e0);
                for (int c = 0; c < ctx->num_cols; ++c) {
                    int64_t sc = 0, ec = 0;
                    read_list_bounds(ctx->offsets_ptrs[c], ctx->is_large[c], ctx->array_offsets[c] + r0, &sc, &ec);
                    bp->col_base_delta[c] = sc - s0;
                }
            }
            continue;
        }

        /* BFD (mode == 0: truncate) or BFD_SPLIT (mode == 1: split) */
        size_t M = 0;
        int64_t batch_elems = 0;
        for (int64_t r = r0; r < r1; ++r) {
            int64_t s = 0, e = 0;
            read_list_bounds(off0, large0, aoff0 + r, &s, &e);
            int64_t raw_len = e - s;
            int64_t len = raw_len + (v_eos ? 1 : 0);
            if (len <= 0) continue;
            if (mode == 0) {
                /* TRL truncate: slice [0:seq_len] of the document (including trailing EOS if len <= seq_len).
                 * Note: if raw_len >= seq_len, slicing [0:seq_len] drops the trailing EOS (exact TRL match!). */
                int32_t fl = (len > (int64_t)seq_len) ? seq_len : (int32_t)len;
                int32_t eos_tail = (v_eos && len <= (int64_t)seq_len) ? 1 : 0;
                if (M == frag_cap) {
                    frag_cap *= 2;
                    FragDesc* nf = (FragDesc*)realloc(frags, frag_cap * sizeof(FragDesc));
                    if (!nf) { rc = -1; break; }
                    frags = nf;
                }
                frags[M].orig_start = s;
                frags[M].length = fl;
                frags[M].has_eos_tail = eos_tail;
                M += 1;
                batch_elems += fl;
            } else {
                int64_t cur = s;
                int64_t rem = len;
                while (rem > 0) {
                    int32_t fl = (rem > (int64_t)seq_len) ? seq_len : (int32_t)rem;
                    int32_t eos_tail = (v_eos && rem == (int64_t)fl) ? 1 : 0;
                    if (M == frag_cap) {
                        frag_cap *= 2;
                        FragDesc* nf = (FragDesc*)realloc(frags, frag_cap * sizeof(FragDesc));
                        if (!nf) { rc = -1; break; }
                        frags = nf;
                    }
                    frags[M].orig_start = cur;
                    frags[M].length = fl;
                    frags[M].has_eos_tail = eos_tail;
                    M += 1;
                    batch_elems += fl;
                    cur += (fl - eos_tail);
                    rem -= fl;
                }
                if (rc != 0) break;
            }
        }
        if (rc != 0 || M == 0) continue;

        /* Stable counting sort descending by frags[i].length (ties keep ascending i). */
        int32_t* sort_next = (int32_t*)malloc(M * sizeof(int32_t));
        int32_t* frag_next = (int32_t*)malloc(M * sizeof(int32_t));
        int32_t* bin_q_next = (int32_t*)malloc(M * sizeof(int32_t));
        int32_t* bin_fhead = (int32_t*)malloc(M * sizeof(int32_t));
        int32_t* bin_ftail = (int32_t*)malloc(M * sizeof(int32_t));
        int32_t* bin_len = (int32_t*)malloc(M * sizeof(int32_t));
        int32_t* bin_cnt = (int32_t*)malloc(M * sizeof(int32_t));
        if (!sort_next || !frag_next || !bin_q_next || !bin_fhead || !bin_ftail || !bin_len || !bin_cnt) {
            free(sort_next); free(frag_next); free(bin_q_next);
            free(bin_fhead); free(bin_ftail); free(bin_len); free(bin_cnt);
            rc = -1;
            break;
        }

        int32_t min_len = seq_len, max_len = 0;
        for (size_t i = 0; i < M; ++i) {
            int32_t fl = frags[i].length;
            sort_next[i] = -1;
            if (cnt_head[fl] < 0) {
                cnt_head[fl] = (int32_t)i;
                cnt_tail[fl] = (int32_t)i;
            } else {
                sort_next[cnt_tail[fl]] = (int32_t)i;
                cnt_tail[fl] = (int32_t)i;
            }
            if (fl < min_len) min_len = fl;
            if (fl > max_len) max_len = fl;
        }

        hbitset_reset(&bs);
        for (int32_t i = 0; i < touched_n; ++i) {
            int32_t sp = touched[i];
            q_head[sp] = -1;
            q_tail[sp] = -1;
        }
        touched_n = 0;
        hbitset_set(&bs, seq_len);

        int32_t num_bins = 0;
        for (int32_t fl = max_len; fl >= min_len; --fl) {
            int32_t fidx = cnt_head[fl];
            cnt_head[fl] = -1;
            cnt_tail[fl] = -1;
            while (fidx >= 0) {
                int32_t next_fidx = sort_next[fidx];
                int32_t space = hbitset_find_first_ge(&bs, fl);
                int32_t b;
                if (space < seq_len) {
                    b = q_head[space];
                    int32_t nxt = bin_q_next[b];
                    q_head[space] = nxt;
                    if (nxt < 0) {
                        q_tail[space] = -1;
                        hbitset_clear(&bs, space);
                    }
                } else {
                    b = num_bins++;
                    bin_q_next[b] = -1;
                    bin_fhead[b] = -1;
                    bin_ftail[b] = -1;
                    bin_len[b] = 0;
                    bin_cnt[b] = 0;
                }

                frag_next[fidx] = -1;
                if (bin_fhead[b] < 0) {
                    bin_fhead[b] = fidx;
                    bin_ftail[b] = fidx;
                } else {
                    frag_next[bin_ftail[b]] = fidx;
                    bin_ftail[b] = fidx;
                }
                bin_len[b] += fl;
                bin_cnt[b] += 1;

                int32_t rem = space - fl;
                if (rem > 0) {
                    bin_q_next[b] = -1;
                    if (q_head[rem] < 0) {
                        q_head[rem] = b;
                        q_tail[rem] = b;
                        if (touched_n == touched_cap) {
                            touched_cap *= 2;
                            int32_t* nt = (int32_t*)realloc(touched, (size_t)touched_cap * sizeof(int32_t));
                            if (!nt) { rc = -1; break; }
                            touched = nt;
                        }
                        touched[touched_n++] = rem;
                        hbitset_set(&bs, rem);
                    } else {
                        bin_q_next[q_tail[rem]] = b;
                        q_tail[rem] = b;
                    }
                }
                fidx = next_fidx;
            }
            if (rc != 0) break;
        }

        if (rc == 0) {
            FragDesc* ordered = (FragDesc*)malloc(M * sizeof(FragDesc));
            int32_t* bl_out = (int32_t*)malloc((size_t)num_bins * sizeof(int32_t));
            int32_t* bc_out = (int32_t*)malloc((size_t)num_bins * sizeof(int32_t));
            if (!ordered || !bl_out || !bc_out) {
                free(ordered); free(bl_out); free(bc_out);
                rc = -1;
            } else {
                memcpy(bl_out, bin_len, (size_t)num_bins * sizeof(int32_t));
                memcpy(bc_out, bin_cnt, (size_t)num_bins * sizeof(int32_t));
                size_t opos = 0;
                for (int32_t b = 0; b < num_bins; ++b) {
                    for (int32_t f = bin_fhead[b]; f >= 0; f = frag_next[f]) {
                        ordered[opos++] = frags[f];
                    }
                }
                bp->ordered_frags = ordered;
                bp->bin_lengths = bl_out;
                bp->bin_counts = bc_out;
                bp->num_frags = (int64_t)M;
                bp->num_bins = (int64_t)num_bins;
                bp->total_elems = batch_elems;
                if (!v_eos) {
                    bp->col_base_delta = (int64_t*)calloc((size_t)ctx->num_cols, sizeof(int64_t));
                    if (!bp->col_base_delta) {
                        rc = -1;
                    } else {
                        int64_t s0 = 0, e0 = 0;
                        read_list_bounds(off0, large0, aoff0 + r0, &s0, &e0);
                        for (int c = 0; c < ctx->num_cols; ++c) {
                            int64_t sc = 0, ec = 0;
                            read_list_bounds(ctx->offsets_ptrs[c], ctx->is_large[c], ctx->array_offsets[c] + r0, &sc, &ec);
                            bp->col_base_delta[c] = sc - s0;
                        }
                    }
                }
            }
        }
        free(sort_next); free(frag_next); free(bin_q_next);
        free(bin_fhead); free(bin_ftail); free(bin_len); free(bin_cnt);
    }

    free(frags);
    if (mode != 2) {
        hbitset_free(&bs);
        free(q_head); free(q_tail); free(cnt_head); free(cnt_tail); free(touched);
    }
    if (rc != 0) {
        /* Record failure in this worker's own disjoint batch slot (no shared writes). */
        ctx->plans[b_start].status = rc;
    }
    return rc;
}

int32_t halo_pack_finalize_plans(
    void* ctx_ptr,
    int64_t* out_num_bins,
    int64_t* out_total_elements,
    int64_t* out_total_fragments
) {
    PackContext* ctx = (PackContext*)ctx_ptr;
    if (!ctx || ctx->status != 0) return -1;
    for (int64_t bi = 0; bi < ctx->num_batches; ++bi) {
        if (ctx->plans[bi].status != 0) {
            ctx->status = -1;
            return -1;
        }
    }
    if (ctx->num_batches == 0) {
        *out_num_bins = 0;
        *out_total_elements = 0;
        *out_total_fragments = 0;
        return 0;
    }
    ctx->elem_starts = (int64_t*)malloc((size_t)ctx->num_batches * sizeof(int64_t));
    ctx->frag_starts = (int64_t*)malloc((size_t)ctx->num_batches * sizeof(int64_t));
    if (!ctx->elem_starts || !ctx->frag_starts) {
        ctx->status = -1;
        return -1;
    }
    int64_t tb = 0, te = 0, tf = 0;
    for (int64_t bi = 0; bi < ctx->num_batches; ++bi) {
        ctx->elem_starts[bi] = te;
        ctx->frag_starts[bi] = tf;
        tb += ctx->plans[bi].num_bins;
        te += ctx->plans[bi].total_elems;
        tf += ctx->plans[bi].num_frags;
    }
    ctx->total_bins = tb;
    ctx->total_elements = te;
    ctx->total_fragments = tf;
    *out_num_bins = tb;
    *out_total_elements = te;
    *out_total_fragments = tf;
    return 0;
}

void halo_pack_write_offsets(
    void* ctx_ptr,
    void* out_col_offsets,
    int32_t large_col_offsets,
    int32_t* out_seq_len_offsets
) {
    PackContext* ctx = (PackContext*)ctx_ptr;
    if (!ctx) return;
    int32_t* off32 = (int32_t*)out_col_offsets;
    int64_t* off64 = (int64_t*)out_col_offsets;
    if (large_col_offsets) off64[0] = 0;
    else off32[0] = 0;
    out_seq_len_offsets[0] = 0;

    int64_t acc_elem = 0;
    int32_t acc_frag = 0;
    int64_t cursor = 0;
    for (int64_t bi = 0; bi < ctx->num_batches; ++bi) {
        const BatchPlan* bp = &ctx->plans[bi];
        for (int64_t k = 0; k < bp->num_bins; ++k) {
            acc_elem += bp->bin_lengths[k];
            acc_frag += bp->bin_counts[k];
            cursor += 1;
            if (large_col_offsets) off64[cursor] = acc_elem;
            else off32[cursor] = (int32_t)acc_elem;
            out_seq_len_offsets[cursor] = acc_frag;
        }
    }
}

void halo_pack_gather_range(
    void* ctx_ptr,
    int64_t b_start,
    int64_t b_end,
    void* const* out_col_values,
    void* out_seq_len_values,
    int32_t seq_len_elem_bytes
) {
    PackContext* ctx = (PackContext*)ctx_ptr;
    if (!ctx || ctx->status != 0) return;
    const int32_t v_eos = ctx->use_virtual_eos;
    const int32_t eos_id = ctx->virtual_eos_id;
    int32_t* sl32 = (int32_t*)out_seq_len_values;
    int64_t* sl64 = (int64_t*)out_seq_len_values;

    for (int64_t bi = b_start; bi < b_end; ++bi) {
        const BatchPlan* bp = &ctx->plans[bi];
        if (bp->total_elems == 0) continue;
        int64_t frag_out = ctx->frag_starts[bi];
        int64_t elem_out = ctx->elem_starts[bi];
        if (v_eos) {
            const uint32_t* src_vals = (const uint32_t*)ctx->values_ptrs[0];
            int32_t* dst_vals = (int32_t*)out_col_values[0];
            for (int64_t fi = 0; fi < bp->num_frags; ++fi) {
                const FragDesc fd = bp->ordered_frags[fi];
                if (seq_len_elem_bytes == 4) sl32[frag_out] = fd.length;
                else sl64[frag_out] = (int64_t)fd.length;
                frag_out += 1;
                int32_t copy_len = fd.length - fd.has_eos_tail;
                if (copy_len > 0) {
                    memcpy(dst_vals + elem_out, src_vals + fd.orig_start, (size_t)copy_len * sizeof(int32_t));
                }
                if (fd.has_eos_tail) {
                    dst_vals[elem_out + copy_len] = eos_id;
                }
                elem_out += fd.length;
            }
        } else {
            for (int64_t fi = 0; fi < bp->num_frags; ++fi) {
                const FragDesc fd = bp->ordered_frags[fi];
                if (seq_len_elem_bytes == 4) sl32[frag_out] = fd.length;
                else sl64[frag_out] = (int64_t)fd.length;
                frag_out += 1;
                for (int c = 0; c < ctx->num_cols; ++c) {
                    const size_t eb = (size_t)ctx->elem_bytes[c];
                    const uint8_t* src = (const uint8_t*)ctx->values_ptrs[c] +
                                         (size_t)(fd.orig_start + bp->col_base_delta[c]) * eb;
                    uint8_t* dst = (uint8_t*)out_col_values[c] + (size_t)elem_out * eb;
                    memcpy(dst, src, (size_t)fd.length * eb);
                }
                elem_out += fd.length;
            }
        }
    }
}

void halo_pack_free(void* ctx_ptr) {
    PackContext* ctx = (PackContext*)ctx_ptr;
    if (!ctx) return;
    if (ctx->plans) {
        for (int64_t bi = 0; bi < ctx->num_batches; ++bi) {
            free(ctx->plans[bi].ordered_frags);
            free(ctx->plans[bi].bin_lengths);
            free(ctx->plans[bi].bin_counts);
            free(ctx->plans[bi].col_base_delta);
        }
        free(ctx->plans);
    }
    free(ctx->elem_starts);
    free(ctx->frag_starts);
    free(ctx->values_ptrs);
    free(ctx->offsets_ptrs);
    free(ctx->is_large);
    free(ctx->array_offsets);
    free(ctx->elem_bytes);
    free(ctx);
}
