/* TU 5: 16-thread work-stealing chunked Arrow tokenization + FUSED 1000-row-batch
 * Tokenize + Virtual-EOS + L3-Hot O(1) Hierarchical-Bitset BFD/wrapped sequence packing.
 */

#include "native_bpe_internal.h"

#if defined(__linux__)
#include <sys/mman.h>
#endif

/* -------------------------------------------------------------------------
 * Arrow string helpers
 * ------------------------------------------------------------------------- */

static inline bool arrow_is_valid(const uint8_t* bitmap, int64_t idx) {
    if (!bitmap) return true;
    return ((bitmap[idx >> 3] >> (idx & 7)) & 1U) != 0;
}

static inline void read_arrow_str_bounds(
    const void* offsets_ptr, int32_t is_large, int64_t row, int64_t* out_s, int64_t* out_e
) {
    if (is_large) {
        const int64_t* o = (const int64_t*)offsets_ptr;
        *out_s = o[row];
        *out_e = o[row + 1];
    } else {
        const int32_t* o = (const int32_t*)offsets_ptr;
        *out_s = (int64_t)o[row];
        *out_e = (int64_t)o[row + 1];
    }
}

static inline void tokenize_one_doc(
    const HaloBpeModel* model,
    const uint8_t* doc,
    size_t len,
    const uint8_t* buf_end,
    bool skip_special,
    HaloThreadScratch* sc,
    HaloTokenBuf* dst,
    bool* out_has_fb
) {
    if (model->mode == HALO_MODE_SPIECE_ASCII || model->mode == HALO_MODE_SPIECE_FULL) {
        halo_tokenize_spiece_doc(model, doc, len, buf_end, skip_special, sc, dst, out_has_fb);
    } else {
        halo_tokenize_bytelevel_doc(model, doc, len, buf_end, skip_special, sc, dst, out_has_fb);
    }
}

/* Single-string probe ABI (for live parity checks against HF backend_tokenizer). */
int64_t halo_bpe_encode_one(
    const void* model_ptr,
    const uint8_t* utf8_bytes,
    size_t len,
    int32_t split_special_tokens,
    int32_t* out_ids,
    int64_t out_cap
) {
    const HaloBpeModel* m = (const HaloBpeModel*)model_ptr;
    if (!m) return -1;
    if (!utf8_bytes || len == 0) return 0;

    HaloThreadScratch sc;
    if (!halo_scratch_init_tiny(&sc)) return -1;
    HaloTokenBuf dst;
    if (!halo_tokbuf_init(&dst, len + 32, false)) {
        halo_scratch_free(&sc);
        return -1;
    }

    bool has_fb = false;
    tokenize_one_doc(m, utf8_bytes, len, utf8_bytes + len, split_special_tokens != 0, &sc, &dst, &has_fb);

    int64_t res = -2;
    if (!has_fb && !dst.oom && !sc.oom) {
        if ((int64_t)dst.len <= out_cap && out_ids) {
            if (dst.len > 0) memcpy(out_ids, dst.data, dst.len * sizeof(int32_t));
            res = (int64_t)dst.len;
        } else {
            res = -(int64_t)dst.len - 10; /* signal buffer too small */
        }
    }
    halo_tokbuf_free(&dst);
    halo_scratch_free(&sc);
    return res;
}

/* -------------------------------------------------------------------------
 * 1. Work-stealing Chunked Arrow Tokenization (ZERO 418 MB merge copy!)
 * ------------------------------------------------------------------------- */

typedef struct {
    HaloTokenBuf tokens;
    int32_t* offsets;
    int8_t* mask;
    int32_t mask_used_mmap;
    size_t mask_bytes;
    int64_t num_rows;
    int32_t status; /* 0=ok, 1=fallback_needed, 2=oom/error */
} TokTaskChunk;

typedef struct {
    int32_t* base;
    size_t bytes;
    int32_t mapped;
} OutputSlabs;

typedef struct {
    TokTaskChunk* chunks;
    int64_t num_chunks;
    int64_t total_rows;
    int64_t total_tokens;
    int32_t status; /* 0=ok, 1=fallback_needed, 2=error */
    int32_t emit_mask;
    OutputSlabs slabs;
} HaloChunkedTokResult;

typedef struct {
    const HaloBpeModel* model;
    const HaloArrowStringChunk* in_chunks;
    int32_t n_in_chunks;
    const int64_t* chunk_row_ends;
    const uint8_t* const* chunk_buf_ends;
    const int64_t* indices_ptr;
    const int64_t* task_bounds;
    int64_t n_tasks;
    int64_t next_task;
    int32_t eos_id;
    int32_t max_length;
    int32_t emit_mask;
    int32_t split_special;
    HaloMemo* words;
    TokTaskChunk* out_chunks;
} TokWorkShared;

typedef struct {
    TokWorkShared* shared;
    int32_t* cursor;
    size_t available;
    bool failed;
} TokWorker;

typedef struct {
    uint8_t* begin;
    size_t bytes;
} MemoStripe;

/* Fault the shared table concurrently so workers don't serialize on first huge-page faults. */
static void* populate_stripe(void* arg) {
    MemoStripe* stripe = arg;
#if defined(__linux__) && defined(MADV_POPULATE_WRITE)
    if (madvise(stripe->begin, stripe->bytes, MADV_POPULATE_WRITE) == 0) return NULL;
#endif
    volatile uint8_t* p = (volatile uint8_t*)stripe->begin;
    for (size_t i = 0; i < stripe->bytes; i += 4096) p[i] = 0;
    return NULL;
}

static inline bool supports_shared_memo(const HaloBpeModel* m) {
    return m->mode == HALO_MODE_BYTELEVEL_O200K || m->mode == HALO_MODE_BYTELEVEL_TEKKEN ||
           m->mode == HALO_MODE_SPIECE_ASCII || m->mode == HALO_MODE_SPIECE_FULL;
}

static HaloMemo* alloc_shared_memo(const HaloBpeModel* m, int threads, int32_t* out_mapped, size_t* out_bytes) {
    const size_t align_mask = HALO_HUGE_PAGE - 1;
    size_t table_bytes = (sizeof(HaloMemo) + align_mask) & ~align_mask;
    HaloMemo* memo = halo_alloc_aligned(table_bytes, out_mapped);
    *out_bytes = table_bytes;
    if (!memo) return NULL;
    if (!*out_mapped) {
        memset(memo, 0, sizeof(*memo));
        return memo;
    }
    enum { MAX_STRIPES = 64 };
    int pages = (int)(table_bytes / HALO_HUGE_PAGE);
    if (pages < 1) pages = 1;
    int count = threads < pages ? threads : pages;
    if (count > MAX_STRIPES) count = MAX_STRIPES;
    MemoStripe stripes[MAX_STRIPES];
    for (int i = 0; i < count; ++i) {
        int lo = (i * pages) / count, hi = ((i + 1) * pages) / count;
        stripes[i].begin = (uint8_t*)memo + (size_t)lo * HALO_HUGE_PAGE;
        stripes[i].bytes = (size_t)(hi - lo) * HALO_HUGE_PAGE;
    }
    halo_run_workers(m->pool, count, populate_stripe, stripes, sizeof(*stripes));
    return memo;
}

static inline void locate_chunk(
    int32_t n_chunks, const int64_t* row_ends, int64_t global_phys, int32_t* out_ci, int64_t* out_local
) {
    if (HALO_LIKELY(n_chunks == 1)) {
        *out_ci = 0;
        *out_local = global_phys;
        return;
    }
    int32_t lo = 0, hi = n_chunks - 1;
    while (lo < hi) {
        int32_t mid = (lo + hi) >> 1;
        if (row_ends[mid] <= global_phys) lo = mid + 1;
        else hi = mid;
    }
    *out_ci = lo;
    *out_local = (lo == 0) ? global_phys : (global_phys - row_ends[lo - 1]);
}

static void* tok_chunked_worker(void* arg) {
    TokWorker* worker = (TokWorker*)arg;
    TokWorkShared* sh = worker->shared;
    HaloThreadScratch sc;
    if (!(sh->words ? halo_scratch_init_tiny(&sc) : halo_scratch_init(&sc))) {
        worker->failed = true;
        return NULL;
    }
    sc.words = sh->words;

    const bool add_eos = (sh->eos_id >= 0);
    const bool do_trunc = (sh->max_length > 0);
    const size_t cap_toks = do_trunc ? (size_t)(add_eos ? (sh->max_length > 0 ? sh->max_length - 1 : 0) : sh->max_length) : SIZE_MAX;
    const bool skip_special = (sh->split_special != 0);

    for (;;) {
        int64_t tid = __atomic_fetch_add(&sh->next_task, 1, __ATOMIC_RELAXED);
        if (tid >= sh->n_tasks) break;

        int64_t r0 = sh->task_bounds[tid];
        int64_t r1 = sh->task_bounds[tid + 1];
        TokTaskChunk* tc = &sh->out_chunks[tid];
        if (r0 >= r1) {
            tc->num_rows = 0;
            tc->status = 0;
            continue;
        }
        int64_t n_local = r1 - r0;
        tc->offsets = (int32_t*)malloc((size_t)(n_local + 1) * sizeof(int32_t));
        if (!tc->offsets) {
            tc->status = 2;
            continue;
        }
        /* Borrow the uncommitted tail directly; halo_tokbuf_grow detaches on overflow. */
        bool borrowed = worker->available >= 1024;
        if (borrowed) {
            tc->tokens = (HaloTokenBuf){
                .data = worker->cursor, .len = 0, .cap = worker->available, .used_mmap = HALO_BORROWED, .oom = false
            };
        } else {
            size_t est_toks = (size_t)n_local * 64U + 1024U;
            if (!sh->indices_ptr && sh->n_in_chunks == 1) {
                int64_t s0 = 0, e0 = 0, s1 = 0, e1 = 0;
                const HaloArrowStringChunk* ch0 = &sh->in_chunks[0];
                read_arrow_str_bounds(ch0->offsets_ptr, ch0->is_large, ch0->array_offset + r0, &s0, &e0);
                read_arrow_str_bounds(ch0->offsets_ptr, ch0->is_large, ch0->array_offset + r1 - 1, &s1, &e1);
                if (e1 > s0) {
                    size_t bytes = (size_t)(e1 - s0);
                    est_toks = (bytes >> 2) + (bytes >> 4) + (size_t)n_local + 2048U;
                }
            }
            if (!halo_tokbuf_init(&tc->tokens, est_toks, true)) {
                tc->status = 2;
                continue;
            }
        }

        tc->offsets[0] = 0;
        int64_t kept = 0;
        bool need_fb = false;
        for (int64_t r = r0; r < r1; ++r) {
            int64_t gphys = sh->indices_ptr ? sh->indices_ptr[r] : r;
            int32_t ci = 0;
            int64_t local_r = 0;
            locate_chunk(sh->n_in_chunks, sh->chunk_row_ends, gphys, &ci, &local_r);
            const HaloArrowStringChunk* ch = &sh->in_chunks[ci];
            int64_t phys = ch->array_offset + local_r;
            if (!arrow_is_valid(ch->null_bitmap_ptr, phys)) continue;
            int64_t s_off = 0, e_off = 0;
            read_arrow_str_bounds(ch->offsets_ptr, ch->is_large, phys, &s_off, &e_off);
            if (e_off <= s_off) continue;

            const uint8_t* buf_end = sh->chunk_buf_ends[ci];

            size_t tok_start = tc->tokens.len;
            tokenize_one_doc(
                sh->model, ch->data_ptr + s_off, (size_t)(e_off - s_off), buf_end,
                skip_special, &sc, &tc->tokens, &need_fb
            );
            if (HALO_UNLIKELY(need_fb || tc->tokens.oom || sc.oom)) break;

            size_t rlen = tc->tokens.len - tok_start;
            if (do_trunc && rlen > cap_toks) {
                rlen = cap_toks;
                tc->tokens.len = tok_start + rlen;
            }
            if (add_eos) {
                halo_tokbuf_push1(&tc->tokens, sh->eos_id);
                if (HALO_UNLIKELY(tc->tokens.oom)) break;
                rlen += 1;
            }
            if (rlen == 0) continue;
            if (HALO_UNLIKELY(tc->tokens.len > (size_t)INT32_MAX)) {
                tc->status = 2;
                break;
            }
            kept += 1;
            tc->offsets[kept] = (int32_t)tc->tokens.len;
        }

        if (need_fb) {
            tc->status = 1;
        } else if (tc->tokens.oom || sc.oom || tc->status != 0) {
            tc->status = 2;
        } else {
            if (borrowed && tc->tokens.used_mmap == HALO_BORROWED) {
                size_t used = (tc->tokens.len + 15U) & ~(size_t)15U;
                if (used > worker->available) used = worker->available;
                worker->cursor += used;
                worker->available -= used;
                tc->tokens.cap = tc->tokens.len;
            }
            tc->num_rows = kept;
            if (sh->emit_mask && tc->tokens.len > 0) {
                tc->mask_bytes = tc->tokens.len;
                tc->mask = (int8_t*)halo_bpe_alloc_buf(tc->mask_bytes, &tc->mask_used_mmap);
                if (!tc->mask) {
                    tc->status = 2;
                } else {
                    memset(tc->mask, 1, tc->mask_bytes);
                }
            }
        }
    }

    halo_scratch_free(&sc);
    return NULL;
}

void* halo_bpe_tokenize_arrow_chunked(
    const void* model_ptr,
    const HaloArrowStringChunk* chunks,
    int32_t n_chunks,
    const int64_t* indices_ptr,
    int64_t num_rows,
    int32_t eos_id,
    int32_t max_length,
    int32_t emit_mask,
    int32_t split_special_tokens,
    int32_t num_threads
) {
    const HaloBpeModel* m = (const HaloBpeModel*)model_ptr;
    if (!m || !chunks || n_chunks <= 0) return NULL;

    HaloChunkedTokResult* res = (HaloChunkedTokResult*)calloc(1, sizeof(HaloChunkedTokResult));
    if (!res) return NULL;
    res->emit_mask = emit_mask;
    if (num_rows <= 0) return res;

    int64_t* chunk_row_ends = (int64_t*)malloc((size_t)n_chunks * sizeof(int64_t));
    int64_t* chunk_byte_starts = (int64_t*)malloc((size_t)n_chunks * sizeof(int64_t));
    int64_t* chunk_byte_ends = (int64_t*)malloc((size_t)n_chunks * sizeof(int64_t));
    const uint8_t** chunk_buf_ends = (const uint8_t**)malloc((size_t)n_chunks * sizeof(const uint8_t*));
    if (!chunk_row_ends || !chunk_byte_starts || !chunk_byte_ends || !chunk_buf_ends) {
        free(chunk_row_ends); free(chunk_byte_starts); free(chunk_byte_ends); free(chunk_buf_ends);
        res->status = 2;
        return res;
    }

    int64_t acc_rows = 0, total_bytes = 0;
    for (int32_t c = 0; c < n_chunks; ++c) {
        acc_rows += chunks[c].length;
        chunk_row_ends[c] = acc_rows;
        int64_t s0 = 0, e0 = 0, s1 = 0, e1 = 0;
        if (chunks[c].length > 0) {
            read_arrow_str_bounds(chunks[c].offsets_ptr, chunks[c].is_large, chunks[c].array_offset, &s0, &e0);
            read_arrow_str_bounds(chunks[c].offsets_ptr, chunks[c].is_large, chunks[c].array_offset + chunks[c].length - 1, &s1, &e1);
            chunk_buf_ends[c] = chunks[c].data_ptr ? (chunks[c].data_ptr + e1) : NULL;
            if (!indices_ptr) {
                chunk_byte_starts[c] = s0;
                if (e1 > s0) total_bytes += (e1 - s0);
            } else {
                chunk_byte_starts[c] = 0;
            }
        } else {
            chunk_buf_ends[c] = chunks[c].data_ptr;
            chunk_byte_starts[c] = 0;
        }
        chunk_byte_ends[c] = total_bytes;
    }

    int threads = num_threads > 0 ? num_threads : 1;
    if (threads > 32) threads = 32;
    if ((int64_t)threads > num_rows) threads = (int)num_rows;

    /* Keep byte-balanced chunks small enough that one slow worker doesn't
     * determine the wall time. The last task still owns its Arrow buffers. */
    bool parallel = threads > 1 && num_rows >= 2048;
    bool shared = parallel && total_bytes >= (1U << 20) && supports_shared_memo(m);
    int64_t n_tasks = threads * (shared ? 16 : parallel ? 2 : 1);
    if (n_tasks > num_rows) n_tasks = num_rows;

    int64_t* bounds = (int64_t*)calloc((size_t)(n_tasks + 1), sizeof(int64_t));
    TokTaskChunk* out_chunks = (TokTaskChunk*)calloc((size_t)n_tasks, sizeof(TokTaskChunk));
    if (!bounds || !out_chunks) {
        free(chunk_row_ends); free(chunk_byte_starts); free(chunk_byte_ends); free(chunk_buf_ends);
        free(bounds); free(out_chunks);
        res->status = 2;
        return res;
    }
    bounds[n_tasks] = num_rows;
    if (n_tasks > 1) {
        if (!indices_ptr && total_bytes > 0) {
            for (int64_t k = 1; k < n_tasks; ++k) {
                int64_t target_b = (total_bytes * k) / n_tasks;
                int32_t ci = 0;
                while (ci + 1 < n_chunks && chunk_byte_ends[ci] < target_b) ++ci;
                int64_t base_b = (ci == 0) ? 0 : chunk_byte_ends[ci - 1];
                int64_t want = chunk_byte_starts[ci] + (target_b - base_b);
                int64_t lo = 0, hi = chunks[ci].length;
                while (lo < hi) {
                    int64_t mid = (lo + hi) >> 1;
                    int64_t ms = 0, me = 0;
                    read_arrow_str_bounds(chunks[ci].offsets_ptr, chunks[ci].is_large, chunks[ci].array_offset + mid, &ms, &me);
                    if (me < want) lo = mid + 1;
                    else hi = mid;
                }
                int64_t gr = ((ci == 0) ? 0 : chunk_row_ends[ci - 1]) + lo;
                if (gr > num_rows) gr = num_rows;
                bounds[k] = (gr > bounds[k - 1]) ? gr : bounds[k - 1];
            }
        } else {
            for (int64_t k = 1; k < n_tasks; ++k) bounds[k] = (num_rows * k) / n_tasks;
        }
    }

    TokWorkShared sh;
    memset(&sh, 0, sizeof(sh));
    sh.model = m;
    sh.in_chunks = chunks;
    sh.n_in_chunks = n_chunks;
    sh.chunk_row_ends = chunk_row_ends;
    sh.chunk_buf_ends = chunk_buf_ends;
    sh.indices_ptr = indices_ptr;
    sh.task_bounds = bounds;
    sh.n_tasks = n_tasks;
    sh.next_task = 0;
    sh.eos_id = eos_id;
    sh.max_length = max_length;
    sh.emit_mask = emit_mask;
    sh.split_special = split_special_tokens;
    sh.out_chunks = out_chunks;
    int32_t mapped = 0;
    size_t table_bytes = 0;
    size_t stride = 0;
    if (shared) {
        sh.words = alloc_shared_memo(m, threads, &mapped, &table_bytes);
        const size_t align_mask = HALO_HUGE_PAGE - 1;
        size_t share = (size_t)total_bytes / (size_t)threads;
        stride = (share + share / 2 + align_mask) & ~align_mask;
        res->slabs.bytes = stride * (size_t)threads;
        res->slabs.base = halo_alloc_aligned(res->slabs.bytes, &res->slabs.mapped);
    }

    TokWorker workers[HALO_BUILD_THREADS];
    for (int i = 0; i < threads; ++i) {
        workers[i] = (TokWorker){.shared = &sh};
        if (res->slabs.base) {
            workers[i].available = stride / sizeof(int32_t);
            workers[i].cursor = res->slabs.base + (size_t)i * workers[i].available;
        }
    }
    halo_run_workers(m->pool, threads, tok_chunked_worker, workers, sizeof(*workers));
    halo_bpe_free_buf(sh.words, table_bytes, mapped);

    int32_t worst = 0;
    for (int i = 0; i < threads; ++i) if (workers[i].failed) worst = 2;
    int64_t tot_r = 0, tot_t = 0;
    for (int64_t k = 0; k < n_tasks; ++k) {
        if (out_chunks[k].status > worst) worst = out_chunks[k].status;
        tot_r += out_chunks[k].num_rows;
        tot_t += (int64_t)out_chunks[k].tokens.len;
    }

    res->chunks = out_chunks;
    res->num_chunks = n_tasks;
    res->total_rows = tot_r;
    res->total_tokens = tot_t;
    res->status = worst;

    free(chunk_row_ends);
    free(chunk_byte_starts);
    free(chunk_byte_ends);
    free(chunk_buf_ends);
    free(bounds);
    return res;
}

int32_t halo_bpe_chunked_info(
    const void* res_ptr,
    int64_t* out_num_chunks,
    int64_t* out_total_rows,
    int64_t* out_total_tokens
) {
    const HaloChunkedTokResult* r = (const HaloChunkedTokResult*)res_ptr;
    if (!r) return 2;
    if (out_num_chunks) *out_num_chunks = r->num_chunks;
    if (out_total_rows) *out_total_rows = r->total_rows;
    if (out_total_tokens) *out_total_tokens = r->total_tokens;
    return r->status;
}

void halo_bpe_chunked_get_chunk(
    const void* res_ptr,
    int64_t idx,
    int64_t* out_rows,
    int64_t* out_tokens,
    const void** out_off_ptr,
    const void** out_val_ptr,
    const void** out_mask_ptr
) {
    const HaloChunkedTokResult* r = (const HaloChunkedTokResult*)res_ptr;
    if (!r || idx < 0 || idx >= r->num_chunks) {
        if (out_rows) *out_rows = 0;
        if (out_tokens) *out_tokens = 0;
        return;
    }
    const TokTaskChunk* tc = &r->chunks[idx];
    if (out_rows) *out_rows = tc->num_rows;
    if (out_tokens) *out_tokens = (int64_t)tc->tokens.len;
    if (out_off_ptr) *out_off_ptr = tc->offsets;
    if (out_val_ptr) *out_val_ptr = tc->tokens.data;
    if (out_mask_ptr) *out_mask_ptr = tc->mask;
}

void halo_bpe_chunked_free(void* res_ptr) {
    HaloChunkedTokResult* r = (HaloChunkedTokResult*)res_ptr;
    if (!r) return;
    if (r->chunks) {
        for (int64_t k = 0; k < r->num_chunks; ++k) {
            halo_tokbuf_free(&r->chunks[k].tokens);
            free(r->chunks[k].offsets);
            halo_bpe_free_buf(r->chunks[k].mask, r->chunks[k].mask_bytes, r->chunks[k].mask_used_mmap);
        }
        free(r->chunks);
    }
    halo_bpe_free_buf(r->slabs.base, r->slabs.bytes, r->slabs.mapped);
    free(r);
}

/* -------------------------------------------------------------------------
 * 2. FUSED 1000-Row-Batch Tokenize + Virtual-EOS + L3-Hot O(1) Bitset BFD Pack
 *    Zero 418 MB intermediate token buffer in DRAM! Bit-exact to TRL _pack_bfd.
 * ------------------------------------------------------------------------- */

typedef struct {
    int32_t max_val;
    int32_t n0, n1, n2;
    uint64_t* l0;
    uint64_t* l1;
    uint64_t* l2;
} FusedHBitset;

static bool fb_init(FusedHBitset* bs, int32_t max_val) {
    bs->max_val = max_val;
    bs->n0 = (max_val >> 6) + 1;
    bs->n1 = ((bs->n0 - 1) >> 6) + 1;
    bs->n2 = ((bs->n1 - 1) >> 6) + 1;
    bs->l0 = (uint64_t*)calloc((size_t)bs->n0, sizeof(uint64_t));
    bs->l1 = (uint64_t*)calloc((size_t)bs->n1, sizeof(uint64_t));
    bs->l2 = (uint64_t*)calloc((size_t)bs->n2, sizeof(uint64_t));
    return bs->l0 && bs->l1 && bs->l2;
}

static void fb_free(FusedHBitset* bs) {
    free(bs->l0); free(bs->l1); free(bs->l2);
    memset(bs, 0, sizeof(*bs));
}

static void fb_reset(FusedHBitset* bs) {
    memset(bs->l0, 0, (size_t)bs->n0 * sizeof(uint64_t));
    memset(bs->l1, 0, (size_t)bs->n1 * sizeof(uint64_t));
    memset(bs->l2, 0, (size_t)bs->n2 * sizeof(uint64_t));
}

static inline void fb_set(FusedHBitset* bs, int32_t v) {
    int32_t w0 = v >> 6, w1 = w0 >> 6, w2 = w1 >> 6;
    bs->l0[w0] |= (UINT64_C(1) << (v & 63));
    bs->l1[w1] |= (UINT64_C(1) << (w0 & 63));
    bs->l2[w2] |= (UINT64_C(1) << (w1 & 63));
}

static inline void fb_clear(FusedHBitset* bs, int32_t v) {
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

static inline int32_t fb_find_ge(const FusedHBitset* bs, int32_t v) {
    int32_t w0 = v >> 6;
    uint64_t m0 = bs->l0[w0] & (~UINT64_C(0) << (v & 63));
    if (m0) return (w0 << 6) + __builtin_ctzll(m0);
    int32_t w1 = w0 >> 6;
    int32_t b1 = (w0 & 63) + 1;
    if (b1 < 64) {
        uint64_t m1 = bs->l1[w1] & (~UINT64_C(0) << b1);
        if (m1) {
            int32_t nw0 = (w1 << 6) + __builtin_ctzll(m1);
            return (nw0 << 6) + __builtin_ctzll(bs->l0[nw0]);
        }
    }
    int32_t w2 = w1 >> 6;
    int32_t b2 = (w1 & 63) + 1;
    if (b2 < 64) {
        uint64_t m2 = bs->l2[w2] & (~UINT64_C(0) << b2);
        if (m2) {
            int32_t nw1 = (w2 << 6) + __builtin_ctzll(m2);
            int32_t nw0 = (nw1 << 6) + __builtin_ctzll(bs->l1[nw1]);
            return (nw0 << 6) + __builtin_ctzll(bs->l0[nw0]);
        }
    }
    for (int32_t nw2 = w2 + 1; nw2 < bs->n2; ++nw2) {
        uint64_t m2 = bs->l2[nw2];
        if (m2) {
            int32_t nw1 = (nw2 << 6) + __builtin_ctzll(m2);
            int32_t nw0 = (nw1 << 6) + __builtin_ctzll(bs->l1[nw1]);
            return (nw0 << 6) + __builtin_ctzll(bs->l0[nw0]);
        }
    }
    return bs->max_val;
}

typedef struct {
    int64_t orig_start;
    int32_t length;
    int32_t has_eos_tail;
} FusedFrag;

typedef struct {
    int32_t* ids_data;
    int32_t ids_used_mmap;
    int32_t ids_owned; /* 1 if individually allocated, 0 if sliced from a worker slab */
    size_t ids_bytes;
    int32_t* ids_offs;
    void* sl_data; /* int64_t for bfd/bfd_split, int32_t for wrapped */
    int32_t* sl_offs;
    int64_t num_bins;
    int64_t total_elems;
    int64_t total_frags;
    int32_t status; /* 0=ok, 1=fallback, 2=error */
} PackedBatchOut;

typedef struct {
    void* ptr;
    size_t bytes;
    size_t used;
    int32_t used_mmap;
} FusedSlab;

typedef struct {
    PackedBatchOut* batches;
    int64_t num_batches;
    FusedSlab* slabs;
    int32_t num_slabs;
    int64_t total_bins;
    int64_t total_elems;
    int64_t total_valid_rows;
    int32_t overflow_mode;
    int32_t status;
} HaloFusedPackResult;

typedef struct {
    const HaloBpeModel* model;
    const HaloArrowStringChunk* in_chunks;
    int32_t n_in_chunks;
    const int64_t* chunk_row_ends;
    const uint8_t* const* chunk_buf_ends;
    const int64_t* valid_rows; /* NULL if all raw rows are valid & non-empty */
    int64_t num_valid_rows;
    int64_t batch_size;
    int64_t num_batches;
    int64_t next_batch;
    int32_t seq_length;
    int32_t overflow_mode; /* 0=bfd, 1=bfd_split, 2=wrapped */
    int32_t eos_id;        /* <0 means no EOS */
    const HaloThreadScratch* warm_sc;
    HaloMemo* words;
    PackedBatchOut* out_batches;
    FusedSlab* slabs;
    size_t slab_bytes;
} FusedPackShared;

typedef struct {
    FusedPackShared* sh;
    int tid;
} FusedWorkerArg;

static int32_t* fused_alloc_ids(FusedSlab* slab, size_t nbytes, int32_t* out_owned, int32_t* out_mmap) {
    if (slab && slab->ptr && slab->used + nbytes <= slab->bytes) {
        int32_t* p = (int32_t*)((uint8_t*)slab->ptr + slab->used);
        slab->used += (nbytes + 63U) & ~(size_t)63U;
        *out_owned = 0;
        *out_mmap = 0;
        return p;
    }
    *out_owned = 1;
    return (int32_t*)halo_bpe_alloc_buf(nbytes, out_mmap);
}

static void* fused_pack_worker(void* arg) {
    FusedWorkerArg* warg = (FusedWorkerArg*)arg;
    FusedPackShared* sh = warg->sh;
    FusedSlab* slab = sh->slabs ? &sh->slabs[warg->tid] : NULL;
    if (slab && sh->slab_bytes > 0) {
        slab->ptr = halo_bpe_alloc_buf(sh->slab_bytes, &slab->used_mmap);
        slab->bytes = slab->ptr ? sh->slab_bytes : 0;
        slab->used = 0;
    }
    HaloThreadScratch sc;
    if (!(sh->words ? halo_scratch_init_tiny(&sc) : halo_scratch_init(&sc))) return NULL;
    sc.words = sh->words;
    if (!sh->words && sh->warm_sc) {
        if (!halo_scratch_copy_warm(&sc, sh->warm_sc)) {
            halo_scratch_free(&sc);
            return NULL;
        }
    }

    const int32_t seq_len = sh->seq_length;
    const int32_t mode = sh->overflow_mode;
    const bool add_eos = (sh->eos_id >= 0);
    const int32_t eos_id = sh->eos_id;

    /* Reusable thread-local L3-hot token buffer for 1,000-row batches (~6 MB). */
    HaloTokenBuf batch_toks;
    if (!halo_tokbuf_init(&batch_toks, 1U << 20, false)) {
        halo_scratch_free(&sc);
        return NULL;
    }
    int64_t* row_offs = (int64_t*)malloc((size_t)(sh->batch_size + 1) * sizeof(int64_t));
    size_t frag_cap = (size_t)sh->batch_size * 2U + 64U;
    FusedFrag* frags = (FusedFrag*)malloc(frag_cap * sizeof(FusedFrag));

    FusedHBitset bs;
    memset(&bs, 0, sizeof(bs));
    int32_t* q_head = NULL;
    int32_t* q_tail = NULL;
    int32_t* cnt_head = NULL;
    int32_t* cnt_tail = NULL;
    int32_t* touched = NULL;
    int32_t touched_cap = 0;

    bool init_ok = (row_offs != NULL && frags != NULL);
    if (init_ok && mode != 2) {
        init_ok = fb_init(&bs, seq_len);
        q_head = (int32_t*)malloc((size_t)(seq_len + 1) * sizeof(int32_t));
        q_tail = (int32_t*)malloc((size_t)(seq_len + 1) * sizeof(int32_t));
        cnt_head = (int32_t*)malloc((size_t)(seq_len + 1) * sizeof(int32_t));
        cnt_tail = (int32_t*)malloc((size_t)(seq_len + 1) * sizeof(int32_t));
        touched_cap = 1024;
        touched = (int32_t*)malloc((size_t)touched_cap * sizeof(int32_t));
        if (!q_head || !q_tail || !cnt_head || !cnt_tail || !touched) init_ok = false;
        if (init_ok) {
            for (int32_t i = 0; i <= seq_len; ++i) {
                q_head[i] = q_tail[i] = cnt_head[i] = cnt_tail[i] = -1;
            }
        }
    }

    int32_t* sort_next = NULL;
    int32_t* frag_next = NULL;
    int32_t* bin_q_next = NULL;
    int32_t* bin_fhead = NULL;
    int32_t* bin_ftail = NULL;
    int32_t* bin_len = NULL;
    int32_t* bin_cnt = NULL;
    size_t work_m_cap = 0;

    for (;;) {
        int64_t bi = __atomic_fetch_add(&sh->next_batch, 1, __ATOMIC_RELAXED);
        if (bi >= sh->num_batches) break;
        PackedBatchOut* bo = &sh->out_batches[bi];
        if (!init_ok) { bo->status = 2; continue; }

        int64_t r0 = bi * sh->batch_size;
        int64_t r1 = r0 + sh->batch_size;
        if (r1 > sh->num_valid_rows) r1 = sh->num_valid_rows;
        int64_t n_rows = r1 - r0;

        /* Step A: Tokenize this 1,000-row batch into L3-hot batch_toks (no EOS stored, virtual EOS!). */
        batch_toks.len = 0;
        row_offs[0] = 0;
        bool need_fb = false;
        for (int64_t i = 0; i < n_rows; ++i) {
            int64_t gphys = sh->valid_rows ? sh->valid_rows[r0 + i] : (r0 + i);
            int32_t ci = 0;
            int64_t local_r = 0;
            locate_chunk(sh->n_in_chunks, sh->chunk_row_ends, gphys, &ci, &local_r);
            const HaloArrowStringChunk* ch = &sh->in_chunks[ci];
            int64_t phys = ch->array_offset + local_r;
            int64_t s_off = 0, e_off = 0;
            read_arrow_str_bounds(ch->offsets_ptr, ch->is_large, phys, &s_off, &e_off);
            tokenize_one_doc(
                sh->model, ch->data_ptr + s_off, (size_t)(e_off - s_off), sh->chunk_buf_ends[ci],
                false, &sc, &batch_toks, &need_fb
            );
            if (HALO_UNLIKELY(need_fb || batch_toks.oom || sc.oom)) break;
            row_offs[i + 1] = (int64_t)batch_toks.len;
        }
        if (need_fb) { bo->status = 1; continue; }
        if (batch_toks.oom || sc.oom) { bo->status = 2; continue; }

        /* Step B: Pack immediately while batch_toks is hot in L2/L3 cache! */
        if (mode == 2) {
            size_t of_cap = (size_t)n_rows * 2U + 64U, of_n = 0;
            size_t bl_cap = 512, bl_n = 0;
            FusedFrag* of = (FusedFrag*)malloc(of_cap * sizeof(FusedFrag));
            int32_t* bl = (int32_t*)malloc(bl_cap * sizeof(int32_t));
            int32_t* bc = (int32_t*)malloc(bl_cap * sizeof(int32_t));
            if (!of || !bl || !bc) { free(of); free(bl); free(bc); bo->status = 2; continue; }
            int32_t cur_len = 0, cur_cnt = 0;
            int64_t batch_elems = 0;
            bool ok = true;
            for (int64_t i = 0; i < n_rows && ok; ++i) {
                int64_t s = row_offs[i], e = row_offs[i + 1];
                int64_t rem = (e - s) + (add_eos ? 1 : 0);
                int64_t cur = s;
                while (rem > 0) {
                    int32_t space = seq_len - cur_len;
                    int32_t take = (rem < (int64_t)space) ? (int32_t)rem : space;
                    int32_t eos_tail = (add_eos && rem == (int64_t)take) ? 1 : 0;
                    if (of_n == of_cap) {
                        of_cap *= 2U;
                        FusedFrag* nf = (FusedFrag*)realloc(of, of_cap * sizeof(FusedFrag));
                        if (!nf) { ok = false; break; }
                        of = nf;
                    }
                    of[of_n].orig_start = cur;
                    of[of_n].length = take;
                    of[of_n].has_eos_tail = eos_tail;
                    of_n++;
                    batch_elems += take;
                    cur_len += take;
                    cur_cnt += 1;
                    cur += (take - eos_tail);
                    rem -= take;
                    if (cur_len == seq_len) {
                        if (bl_n == bl_cap) {
                            bl_cap *= 2U;
                            int32_t* nbl = (int32_t*)realloc(bl, bl_cap * sizeof(int32_t));
                            int32_t* nbc = (int32_t*)realloc(bc, bl_cap * sizeof(int32_t));
                            if (!nbl || !nbc) { if (nbl) bl = nbl; if (nbc) bc = nbc; ok = false; break; }
                            bl = nbl; bc = nbc;
                        }
                        bl[bl_n] = cur_len;
                        bc[bl_n] = cur_cnt;
                        bl_n++;
                        cur_len = 0; cur_cnt = 0;
                    }
                }
            }
            if (ok && cur_len > 0) {
                if (bl_n == bl_cap) {
                    bl_cap *= 2U;
                    int32_t* nbl = (int32_t*)realloc(bl, bl_cap * sizeof(int32_t));
                    int32_t* nbc = (int32_t*)realloc(bc, bl_cap * sizeof(int32_t));
                    if (!nbl || !nbc) { if (nbl) bl = nbl; if (nbc) bc = nbc; ok = false; }
                    else { bl = nbl; bc = nbc; }
                }
                if (ok) { bl[bl_n] = cur_len; bc[bl_n] = cur_cnt; bl_n++; }
            }
            if (!ok) { free(of); free(bl); free(bc); bo->status = 2; continue; }

            bo->num_bins = (int64_t)bl_n;
            bo->total_elems = batch_elems;
            bo->total_frags = (int64_t)of_n;
            if (bl_n > 0) {
                bo->ids_bytes = (size_t)batch_elems * sizeof(int32_t);
                bo->ids_data = fused_alloc_ids(slab, bo->ids_bytes, &bo->ids_owned, &bo->ids_used_mmap);
                bo->ids_offs = (int32_t*)malloc((bl_n + 1) * sizeof(int32_t));
                bo->sl_data = malloc(of_n * sizeof(int32_t));
                bo->sl_offs = (int32_t*)malloc((bl_n + 1) * sizeof(int32_t));
                if (!bo->ids_data || !bo->ids_offs || !bo->sl_data || !bo->sl_offs) {
                    free(of); free(bl); free(bc); bo->status = 2; continue;
                }
                bo->ids_offs[0] = 0;
                bo->sl_offs[0] = 0;
                for (size_t b = 0; b < bl_n; ++b) {
                    bo->ids_offs[b + 1] = bo->ids_offs[b] + bl[b];
                    bo->sl_offs[b + 1] = bo->sl_offs[b] + bc[b];
                }
                int32_t* out_ids = bo->ids_data;
                int32_t* out_sl = (int32_t*)bo->sl_data;
                size_t wpos = 0;
                for (size_t fi = 0; fi < of_n; ++fi) {
                    int32_t fl = of[fi].length;
                    int32_t copy_len = fl - of[fi].has_eos_tail;
                    if (copy_len > 0) {
                        memcpy(out_ids + wpos, batch_toks.data + of[fi].orig_start, (size_t)copy_len * sizeof(int32_t));
                    }
                    if (of[fi].has_eos_tail) out_ids[wpos + copy_len] = eos_id;
                    wpos += (size_t)fl;
                    out_sl[fi] = fl;
                }
            }
            free(of); free(bl); free(bc);
            bo->status = 0;
            continue;
        }

        /* BFD (mode == 0: truncate) or BFD_SPLIT (mode == 1: split) */
        size_t M = 0;
        int64_t batch_elems = 0;
        bool ok = true;
        for (int64_t i = 0; i < n_rows && ok; ++i) {
            int64_t s = row_offs[i], e = row_offs[i + 1];
            int64_t len = (e - s) + (add_eos ? 1 : 0);
            if (len <= 0) continue;
            if (mode == 0) {
                int32_t fl = (len > (int64_t)seq_len) ? seq_len : (int32_t)len;
                int32_t eos_tail = (add_eos && len <= (int64_t)seq_len) ? 1 : 0;
                if (M == frag_cap) {
                    frag_cap *= 2U;
                    FusedFrag* nf = (FusedFrag*)realloc(frags, frag_cap * sizeof(FusedFrag));
                    if (!nf) { ok = false; break; }
                    frags = nf;
                }
                frags[M].orig_start = s;
                frags[M].length = fl;
                frags[M].has_eos_tail = eos_tail;
                M++;
                batch_elems += fl;
            } else {
                int64_t cur = s, rem = len;
                while (rem > 0) {
                    int32_t fl = (rem > (int64_t)seq_len) ? seq_len : (int32_t)rem;
                    int32_t eos_tail = (add_eos && rem == (int64_t)fl) ? 1 : 0;
                    if (M == frag_cap) {
                        frag_cap *= 2U;
                        FusedFrag* nf = (FusedFrag*)realloc(frags, frag_cap * sizeof(FusedFrag));
                        if (!nf) { ok = false; break; }
                        frags = nf;
                    }
                    frags[M].orig_start = cur;
                    frags[M].length = fl;
                    frags[M].has_eos_tail = eos_tail;
                    M++;
                    batch_elems += fl;
                    cur += (fl - eos_tail);
                    rem -= fl;
                }
            }
        }
        if (!ok) { bo->status = 2; continue; }
        if (M == 0) { bo->status = 0; continue; }

        if (M > work_m_cap) {
            size_t nc = M < 2048 ? 2048 : M * 2U;
            free(sort_next); free(frag_next); free(bin_q_next);
            free(bin_fhead); free(bin_ftail); free(bin_len); free(bin_cnt);
            sort_next = (int32_t*)malloc(nc * sizeof(int32_t));
            frag_next = (int32_t*)malloc(nc * sizeof(int32_t));
            bin_q_next = (int32_t*)malloc(nc * sizeof(int32_t));
            bin_fhead = (int32_t*)malloc(nc * sizeof(int32_t));
            bin_ftail = (int32_t*)malloc(nc * sizeof(int32_t));
            bin_len = (int32_t*)malloc(nc * sizeof(int32_t));
            bin_cnt = (int32_t*)malloc(nc * sizeof(int32_t));
            if (!sort_next || !frag_next || !bin_q_next || !bin_fhead || !bin_ftail || !bin_len || !bin_cnt) {
                work_m_cap = 0;
                bo->status = 2;
                continue;
            }
            work_m_cap = nc;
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

        fb_reset(&bs);
        int32_t touched_n = 0;
        fb_set(&bs, seq_len);

        int32_t num_bins = 0;
        for (int32_t fl = max_len; fl >= min_len; --fl) {
            int32_t fidx = cnt_head[fl];
            cnt_head[fl] = -1;
            cnt_tail[fl] = -1;
            while (fidx >= 0) {
                int32_t next_fidx = sort_next[fidx];
                int32_t space = fb_find_ge(&bs, fl);
                int32_t b;
                if (space < seq_len) {
                    b = q_head[space];
                    int32_t nxt = bin_q_next[b];
                    q_head[space] = nxt;
                    if (nxt < 0) {
                        q_tail[space] = -1;
                        fb_clear(&bs, space);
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

                int32_t new_space = seq_len - bin_len[b];
                if (new_space > 0) {
                    bin_q_next[b] = -1;
                    if (q_head[new_space] < 0) {
                        q_head[new_space] = b;
                        q_tail[new_space] = b;
                        fb_set(&bs, new_space);
                        if (touched_n == touched_cap) {
                            touched_cap *= 2;
                            int32_t* nt = (int32_t*)realloc(touched, (size_t)touched_cap * sizeof(int32_t));
                            if (nt) touched = nt;
                        }
                        if (touched_n < touched_cap) touched[touched_n++] = new_space;
                    } else {
                        bin_q_next[q_tail[new_space]] = b;
                        q_tail[new_space] = b;
                    }
                }
                fidx = next_fidx;
            }
        }
        for (int32_t i = 0; i < touched_n; ++i) {
            int32_t sp = touched[i];
            q_head[sp] = -1;
            q_tail[sp] = -1;
        }

        /* Gather directly from L3-hot batch_toks into this batch's output Arrow chunk! */
        bo->num_bins = num_bins;
        bo->total_elems = batch_elems;
        bo->total_frags = (int64_t)M;
        bo->ids_bytes = (size_t)batch_elems * sizeof(int32_t);
        bo->ids_data = fused_alloc_ids(slab, bo->ids_bytes, &bo->ids_owned, &bo->ids_used_mmap);
        bo->ids_offs = (int32_t*)malloc((size_t)(num_bins + 1) * sizeof(int32_t));
        bo->sl_data = malloc(M * sizeof(int64_t));
        bo->sl_offs = (int32_t*)malloc((size_t)(num_bins + 1) * sizeof(int32_t));
        if (!bo->ids_data || !bo->ids_offs || !bo->sl_data || !bo->sl_offs) {
            bo->status = 2;
            continue;
        }
        bo->ids_offs[0] = 0;
        bo->sl_offs[0] = 0;
        int32_t* out_ids = bo->ids_data;
        int64_t* out_sl = (int64_t*)bo->sl_data;
        size_t wpos = 0;
        size_t fpos = 0;
        for (int32_t b = 0; b < num_bins; ++b) {
            bo->ids_offs[b + 1] = bo->ids_offs[b] + bin_len[b];
            bo->sl_offs[b + 1] = bo->sl_offs[b] + bin_cnt[b];
            for (int32_t fi = bin_fhead[b]; fi >= 0; fi = frag_next[fi]) {
                int32_t fl = frags[fi].length;
                int32_t copy_len = fl - frags[fi].has_eos_tail;
                if (copy_len > 0) {
                    memcpy(out_ids + wpos, batch_toks.data + frags[fi].orig_start, (size_t)copy_len * sizeof(int32_t));
                }
                if (frags[fi].has_eos_tail) out_ids[wpos + copy_len] = eos_id;
                wpos += (size_t)fl;
                out_sl[fpos++] = (int64_t)fl;
            }
        }
        bo->status = 0;
    }

    free(sort_next); free(frag_next); free(bin_q_next);
    free(bin_fhead); free(bin_ftail); free(bin_len); free(bin_cnt);
    if (mode != 2) {
        fb_free(&bs);
        free(q_head); free(q_tail); free(cnt_head); free(cnt_tail); free(touched);
    }
    free(row_offs);
    free(frags);
    halo_tokbuf_free(&batch_toks);
    halo_scratch_free(&sc);
    return NULL;
}

void* halo_bpe_tokenize_and_pack_bfd(
    const void* model_ptr,
    const HaloArrowStringChunk* chunks,
    int32_t n_chunks,
    int64_t num_rows,
    int32_t eos_id,
    int32_t seq_length,
    int32_t overflow_mode,
    int64_t batch_size,
    int32_t num_threads
) {
    const HaloBpeModel* m = (const HaloBpeModel*)model_ptr;
    if (!m || !chunks || n_chunks <= 0 || seq_length <= 0) return NULL;

    HaloFusedPackResult* res = (HaloFusedPackResult*)calloc(1, sizeof(HaloFusedPackResult));
    if (!res) return NULL;
    res->overflow_mode = overflow_mode;
    if (num_rows <= 0) return res;

    int64_t* chunk_row_ends = (int64_t*)malloc((size_t)n_chunks * sizeof(int64_t));
    const uint8_t** chunk_buf_ends = (const uint8_t**)malloc((size_t)n_chunks * sizeof(const uint8_t*));
    if (!chunk_row_ends || !chunk_buf_ends) { free(chunk_row_ends); free(chunk_buf_ends); res->status = 2; return res; }
    int64_t acc = 0;
    for (int32_t c = 0; c < n_chunks; ++c) {
        acc += chunks[c].length;
        chunk_row_ends[c] = acc;
        if (chunks[c].length > 0 && chunks[c].data_ptr) {
            int64_t s1 = 0, e1 = 0;
            read_arrow_str_bounds(chunks[c].offsets_ptr, chunks[c].is_large, chunks[c].array_offset + chunks[c].length - 1, &s1, &e1);
            chunk_buf_ends[c] = chunks[c].data_ptr + e1;
        } else {
            chunk_buf_ends[c] = chunks[c].data_ptr;
        }
    }

    /* Fast <0.1ms scan to check whether all rows are valid & non-empty (matches Halo empty-row drop before pack). */
    int64_t n_valid = 0;
    bool all_valid = true;
    for (int32_t c = 0; c < n_chunks; ++c) {
        const HaloArrowStringChunk* ch = &chunks[c];
        for (int64_t i = 0; i < ch->length; ++i) {
            int64_t phys = ch->array_offset + i;
            if (!arrow_is_valid(ch->null_bitmap_ptr, phys)) { all_valid = false; continue; }
            int64_t s = 0, e = 0;
            read_arrow_str_bounds(ch->offsets_ptr, ch->is_large, phys, &s, &e);
            if (e <= s) { all_valid = false; continue; }
            n_valid++;
        }
    }
    res->total_valid_rows = n_valid;
    if (n_valid == 0) {
        free(chunk_row_ends);
        free(chunk_buf_ends);
        return res;
    }

    int64_t* valid_rows = NULL;
    if (!all_valid) {
        valid_rows = (int64_t*)malloc((size_t)n_valid * sizeof(int64_t));
        if (!valid_rows) { free(chunk_row_ends); free(chunk_buf_ends); res->status = 2; return res; }
        int64_t pos = 0, g = 0;
        for (int32_t c = 0; c < n_chunks; ++c) {
            const HaloArrowStringChunk* ch = &chunks[c];
            for (int64_t i = 0; i < ch->length; ++i, ++g) {
                int64_t phys = ch->array_offset + i;
                if (!arrow_is_valid(ch->null_bitmap_ptr, phys)) continue;
                int64_t s = 0, e = 0;
                read_arrow_str_bounds(ch->offsets_ptr, ch->is_large, phys, &s, &e);
                if (e <= s) continue;
                valid_rows[pos++] = g;
            }
        }
    }

    int64_t eff_batch = (batch_size > 0 && batch_size < n_valid) ? batch_size : n_valid;
    int64_t num_batches = (n_valid + eff_batch - 1) / eff_batch;
    PackedBatchOut* out_batches = (PackedBatchOut*)calloc((size_t)num_batches, sizeof(PackedBatchOut));
    if (!out_batches) {
        free(chunk_row_ends);
        free(chunk_buf_ends);
        free(valid_rows);
        res->status = 2;
        return res;
    }

    int threads = num_threads > 0 ? num_threads : 1;
    if (threads > 32) threads = 32;
    if ((int64_t)threads > num_batches) threads = (int)num_batches;

    /* Pre-allocate 1 hugepage output slab per worker thread (~16 VMAs instead of 100+). */
    size_t total_input_bytes = 0;
    for (int32_t c = 0; c < n_chunks; ++c) {
        if (chunks[c].length > 0 && chunks[c].data_ptr) {
            int64_t s0 = 0, e0 = 0, s1 = 0, e1 = 0;
            read_arrow_str_bounds(chunks[c].offsets_ptr, chunks[c].is_large, chunks[c].array_offset, &s0, &e0);
            read_arrow_str_bounds(chunks[c].offsets_ptr, chunks[c].is_large, chunks[c].array_offset + chunks[c].length - 1, &s1, &e1);
            if (e1 > s0) total_input_bytes += (size_t)(e1 - s0);
        }
    }
    FusedSlab* slabs = (FusedSlab*)calloc((size_t)threads, sizeof(FusedSlab));
    size_t slab_bytes = 0;
    if (slabs && total_input_bytes > (4U << 20)) {
        /* Estimated output int32 bytes ~= total_input_bytes * 1.15; give each worker ~1.4x its fair share. */
        slab_bytes = ((total_input_bytes * 3U) / (size_t)(threads * 2) + (4U << 20)) & ~(size_t)((2U << 20) - 1U);
    }

    FusedPackShared sh;
    memset(&sh, 0, sizeof(sh));
    sh.model = m;
    sh.in_chunks = chunks;
    sh.n_in_chunks = n_chunks;
    sh.chunk_row_ends = chunk_row_ends;
    sh.chunk_buf_ends = chunk_buf_ends;
    sh.valid_rows = valid_rows;
    sh.num_valid_rows = n_valid;
    sh.batch_size = eff_batch;
    sh.num_batches = num_batches;
    sh.next_batch = 0;
    sh.seq_length = seq_length;
    sh.overflow_mode = overflow_mode;
    sh.eos_id = eos_id;
    sh.warm_sc = NULL;
    int32_t memo_mapped = 0;
    size_t memo_bytes = 0;
    if (threads > 1 && total_input_bytes >= (1U << 20) && supports_shared_memo(m)) {
        sh.words = alloc_shared_memo(m, threads, &memo_mapped, &memo_bytes);
    }
    sh.out_batches = out_batches;
    sh.slabs = slabs;
    sh.slab_bytes = slab_bytes;

    FusedWorkerArg wargs[32];
    for (int t = 0; t < threads; ++t) {
        wargs[t].sh = &sh;
        wargs[t].tid = t;
    }
    halo_run_workers(m->pool, threads, fused_pack_worker, wargs, sizeof(*wargs));
    halo_bpe_free_buf(sh.words, memo_bytes, memo_mapped);

    int32_t worst = 0;
    int64_t tot_bins = 0, tot_elems = 0;
    for (int64_t bi = 0; bi < num_batches; ++bi) {
        if (out_batches[bi].status > worst) worst = out_batches[bi].status;
        tot_bins += out_batches[bi].num_bins;
        tot_elems += out_batches[bi].total_elems;
    }
    res->batches = out_batches;
    res->num_batches = num_batches;
    res->slabs = slabs;
    res->num_slabs = slabs ? threads : 0;
    res->total_bins = tot_bins;
    res->total_elems = tot_elems;
    res->status = worst;

    free(chunk_row_ends);
    free(chunk_buf_ends);
    free(valid_rows);
    return res;
}

int32_t halo_bpe_fused_pack_info(
    const void* res_ptr,
    int64_t* out_num_batches,
    int64_t* out_total_bins,
    int64_t* out_total_elems,
    int64_t* out_valid_rows
) {
    const HaloFusedPackResult* r = (const HaloFusedPackResult*)res_ptr;
    if (!r) return 2;
    if (out_num_batches) *out_num_batches = r->num_batches;
    if (out_total_bins) *out_total_bins = r->total_bins;
    if (out_total_elems) *out_total_elems = r->total_elems;
    if (out_valid_rows) *out_valid_rows = r->total_valid_rows;
    return r->status;
}

void halo_bpe_fused_pack_get_batch(
    const void* res_ptr,
    int64_t idx,
    int64_t* out_bins,
    int64_t* out_elems,
    int64_t* out_frags,
    const void** out_ids_off,
    const void** out_ids_val,
    const void** out_sl_off,
    const void** out_sl_val
) {
    const HaloFusedPackResult* r = (const HaloFusedPackResult*)res_ptr;
    if (!r || idx < 0 || idx >= r->num_batches) {
        if (out_bins) *out_bins = 0;
        return;
    }
    const PackedBatchOut* bo = &r->batches[idx];
    if (out_bins) *out_bins = bo->num_bins;
    if (out_elems) *out_elems = bo->total_elems;
    if (out_frags) *out_frags = bo->total_frags;
    if (out_ids_off) *out_ids_off = bo->ids_offs;
    if (out_ids_val) *out_ids_val = bo->ids_data;
    if (out_sl_off) *out_sl_off = bo->sl_offs;
    if (out_sl_val) *out_sl_val = bo->sl_data;
}

void halo_bpe_fused_pack_free(void* res_ptr) {
    HaloFusedPackResult* r = (HaloFusedPackResult*)res_ptr;
    if (!r) return;
    if (r->batches) {
        for (int64_t bi = 0; bi < r->num_batches; ++bi) {
            if (r->batches[bi].ids_owned) {
                halo_bpe_free_buf(r->batches[bi].ids_data, r->batches[bi].ids_bytes, r->batches[bi].ids_used_mmap);
            }
            free(r->batches[bi].ids_offs);
            free(r->batches[bi].sl_data);
            free(r->batches[bi].sl_offs);
        }
        free(r->batches);
    }
    if (r->slabs) {
        for (int32_t s = 0; s < r->num_slabs; ++s) {
            halo_bpe_free_buf(r->slabs[s].ptr, r->slabs[s].bytes, r->slabs[s].used_mmap);
        }
        free(r->slabs);
    }
    free(r);
}
