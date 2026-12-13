/* TU 5: 16-thread work-stealing chunked Arrow tokenization (ZERO 418 MB merge copy!). */

#include "native_bpe_internal.h"

#if defined(__linux__)
#include <sys/mman.h>
#endif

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
    halo_tokenize_one_doc(m, utf8_bytes, len, utf8_bytes + len, split_special_tokens != 0, &sc, &dst, &has_fb);

    int64_t res = -2;
    if (!has_fb && !dst.oom && !sc.oom) {
        if ((int64_t)dst.len <= out_cap && out_ids) {
            if (dst.len > 0) memcpy(out_ids, dst.data, dst.len * sizeof(int32_t));
            res = (int64_t)dst.len;
        } else {
            res = -(int64_t)dst.len - 10;
        }
    }
    halo_tokbuf_free(&dst);
    halo_scratch_free(&sc);
    return res;
}

typedef struct {
    HaloTokenBuf tokens;
    int32_t* offsets;
    int8_t* mask;
    int32_t mask_used_mmap;
    size_t mask_bytes;
    int64_t num_rows;
    int32_t status;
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
    int32_t status;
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

HALO_INTERNAL HaloMemo* halo_alloc_shared_memo(
    const HaloBpeModel* m, int threads, int32_t* out_mapped, size_t* out_bytes
) {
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
                halo_read_arrow_str_bounds(ch0->offsets_ptr, ch0->is_large, ch0->array_offset + r0, &s0, &e0);
                halo_read_arrow_str_bounds(ch0->offsets_ptr, ch0->is_large, ch0->array_offset + r1 - 1, &s1, &e1);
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
            halo_locate_chunk(sh->n_in_chunks, sh->chunk_row_ends, gphys, &ci, &local_r);
            const HaloArrowStringChunk* ch = &sh->in_chunks[ci];
            int64_t phys = ch->array_offset + local_r;
            if (!halo_arrow_is_valid(ch->null_bitmap_ptr, phys)) continue;
            int64_t s_off = 0, e_off = 0;
            halo_read_arrow_str_bounds(ch->offsets_ptr, ch->is_large, phys, &s_off, &e_off);
            if (e_off <= s_off) continue;

            const uint8_t* buf_end = sh->chunk_buf_ends[ci];
            size_t tok_start = tc->tokens.len;
            halo_tokenize_one_doc(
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
            halo_read_arrow_str_bounds(chunks[c].offsets_ptr, chunks[c].is_large, chunks[c].array_offset, &s0, &e0);
            halo_read_arrow_str_bounds(chunks[c].offsets_ptr, chunks[c].is_large, chunks[c].array_offset + chunks[c].length - 1, &s1, &e1);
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

    bool parallel = threads > 1 && num_rows >= 2048;
    bool shared = parallel && total_bytes >= (1U << 20) && halo_supports_shared_memo(m);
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
                    halo_read_arrow_str_bounds(chunks[ci].offsets_ptr, chunks[ci].is_large, chunks[ci].array_offset + mid, &ms, &me);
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
        sh.words = halo_alloc_shared_memo(m, threads, &mapped, &table_bytes);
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

/* Verify a live tokenizer's added tokens and reference encodings in one call. */
int32_t halo_bpe_verify_batch(
    const HaloBpeModel* model, const uint8_t* text, const int32_t* offsets,
    int32_t n_added, const int32_t* added_ids, const uint8_t* special,
    int32_t n_probes, const int32_t* id_offsets, const int32_t* ids, int32_t split_special
) {
    if (model->has_complex_added || model->json_added_count != n_added) return 0;
    for (int32_t i = 0; i < n_added; ++i) {
        const uint8_t* s = text + offsets[i];
        size_t len = (size_t)(offsets[i + 1] - offsets[i]);
        HaloTrieMatch match = halo_trie_longest_match(&model->trie, s, len, false);
        if (match.length != len || match.token_id != added_ids[i] ||
            !!(match.flags & HALO_TRIE_FLAG_SPECIAL) != special[i] ||
            halo_bytes_find(&model->full_vocab, s, len) != added_ids[i]) return 0;
    }

    HaloThreadScratch sc;
    if (!halo_scratch_init_tiny(&sc)) return 0;
    HaloTokenBuf dst;
    bool ok = halo_tokbuf_init(&dst, 256, false);
    offsets += n_added;
    const bool spiece = model->mode == HALO_MODE_SPIECE_ASCII || model->mode == HALO_MODE_SPIECE_FULL;
    for (int32_t i = 0; ok && i < n_probes; ++i) {
        const uint8_t* s = text + offsets[i];
        const uint8_t* end = text + offsets[i + 1];
        size_t len = (size_t)(end - s);
        bool fallback = false;
        dst.len = 0;
        if (spiece) halo_tokenize_spiece_doc(model, s, len, end, split_special != 0, &sc, &dst, &fallback);
        else halo_tokenize_bytelevel_doc(model, s, len, end, split_special != 0, &sc, &dst, &fallback);
        ok = !fallback && !sc.oom && !dst.oom && dst.len == (size_t)(id_offsets[i + 1] - id_offsets[i]) &&
             (!dst.len || !memcmp(dst.data, ids + id_offsets[i], dst.len * sizeof(*ids)));
    }
    halo_tokbuf_free(&dst);
    halo_scratch_free(&sc);
    return ok;
}

/* Thread scratch, token buffers, and cold slow-merge fallback (moved from native_bpe_merge.c). */

HALO_INTERNAL bool halo_scratch_init(HaloThreadScratch* sc) {
    memset(sc, 0, sizeof(*sc));
    sc->inline_cache = (HaloInlineSlot*)calloc(HALO_L1_CACHE_SLOTS, sizeof(HaloInlineSlot));
    sc->fast16_cache = (HaloFast16Slot*)calloc(HALO_FAST16_SLOTS, sizeof(HaloFast16Slot));
    sc->med_cache = (HaloMedSlot*)calloc(HALO_MED_CACHE_SLOTS, sizeof(HaloMedSlot));
    sc->key_cap = 1U << 16;
    sc->key_arena = (uint8_t*)malloc(sc->key_cap);
    sc->val_cap = 1U << 15;
    sc->val_arena = (int32_t*)malloc(sc->val_cap * sizeof(int32_t));
    sc->use_cache = true;
    sc->sym_cap = 256;
    sc->sym = (int32_t*)malloc(sc->sym_cap * sizeof(int32_t));
    sc->link_cap = 256;
    sc->prev = (int32_t*)malloc(sc->link_cap * sizeof(int32_t));
    sc->next = (int32_t*)malloc(sc->link_cap * sizeof(int32_t));
    sc->heap_cap = 512;
    sc->heap = (uint64_t*)malloc(sc->heap_cap * sizeof(uint64_t));
    sc->piece_out_cap = 128;
    sc->piece_out = (int32_t*)malloc(sc->piece_out_cap * sizeof(int32_t));
    sc->split_hits_cap = 64;
    sc->split_hits = (HaloSplitHit*)malloc(sc->split_hits_cap * sizeof(HaloSplitHit));
    if (!sc->inline_cache || !sc->fast16_cache || !sc->med_cache || !sc->key_arena || !sc->val_arena ||
        !sc->sym || !sc->prev || !sc->next || !sc->heap || !sc->piece_out || !sc->split_hits) {
        halo_scratch_free(sc);
        return false;
    }
    return true;
}

HALO_INTERNAL bool halo_scratch_init_tiny(HaloThreadScratch* sc) {
    memset(sc, 0, sizeof(*sc));
    sc->use_cache = false;
    sc->sym_cap = 128;
    sc->sym = (int32_t*)malloc(sc->sym_cap * sizeof(int32_t));
    sc->link_cap = 128;
    sc->prev = (int32_t*)malloc(sc->link_cap * sizeof(int32_t));
    sc->next = (int32_t*)malloc(sc->link_cap * sizeof(int32_t));
    sc->heap_cap = 256;
    sc->heap = (uint64_t*)malloc(sc->heap_cap * sizeof(uint64_t));
    sc->piece_out_cap = 128;
    sc->piece_out = (int32_t*)malloc(sc->piece_out_cap * sizeof(int32_t));
    sc->split_hits_cap = 32;
    sc->split_hits = (HaloSplitHit*)malloc(sc->split_hits_cap * sizeof(HaloSplitHit));
    if (!sc->sym || !sc->prev || !sc->next || !sc->heap || !sc->piece_out || !sc->split_hits) {
        halo_scratch_free(sc);
        return false;
    }
    return true;
}

HALO_INTERNAL bool halo_scratch_copy_warm(HaloThreadScratch* dst, const HaloThreadScratch* src) {
    if (!dst->use_cache || !src || !src->use_cache) return true;
    memcpy(dst->inline_cache, src->inline_cache, HALO_L1_CACHE_SLOTS * sizeof(HaloInlineSlot));
    memcpy(dst->fast16_cache, src->fast16_cache, HALO_FAST16_SLOTS * sizeof(HaloFast16Slot));
    memcpy(dst->med_cache, src->med_cache, HALO_MED_CACHE_SLOTS * sizeof(HaloMedSlot));
    if (src->key_len > 0) {
        if (src->key_len > dst->key_cap) {
            uint8_t* np = (uint8_t*)realloc(dst->key_arena, src->key_cap);
            if (!np) return false;
            dst->key_arena = np;
            dst->key_cap = src->key_cap;
        }
        memcpy(dst->key_arena, src->key_arena, src->key_len);
        dst->key_len = src->key_len;
    }
    if (src->val_len > 0) {
        if (src->val_len > dst->val_cap) {
            int32_t* np = (int32_t*)realloc(dst->val_arena, src->val_cap * sizeof(int32_t));
            if (!np) return false;
            dst->val_arena = np;
            dst->val_cap = src->val_cap;
        }
        memcpy(dst->val_arena, src->val_arena, src->val_len * sizeof(int32_t));
        dst->val_len = src->val_len;
    }
    return true;
}

HALO_INTERNAL void halo_scratch_reset(HaloThreadScratch* sc) {
    if (sc->inline_cache) memset(sc->inline_cache, 0, HALO_L1_CACHE_SLOTS * sizeof(HaloInlineSlot));
    if (sc->fast16_cache) memset(sc->fast16_cache, 0, HALO_FAST16_SLOTS * sizeof(HaloFast16Slot));
    if (sc->med_cache) memset(sc->med_cache, 0, HALO_MED_CACHE_SLOTS * sizeof(HaloMedSlot));
    sc->key_len = 0;
    sc->val_len = 0;
    sc->oom = false;
}

HALO_INTERNAL void halo_scratch_free(HaloThreadScratch* sc) {
    free(sc->inline_cache);
    free(sc->fast16_cache);
    free(sc->med_cache);
    free(sc->key_arena);
    free(sc->val_arena);
    free(sc->sym);
    free(sc->prev);
    free(sc->next);
    free(sc->heap);
    free(sc->piece_out);
    free(sc->split_hits);
    memset(sc, 0, sizeof(*sc));
}

HALO_INTERNAL bool halo_tokbuf_init(HaloTokenBuf* b, size_t init_cap, bool allow_mmap) {
    memset(b, 0, sizeof(*b));
    if (init_cap < 256) init_cap = 256;
    size_t nbytes = init_cap * sizeof(int32_t);
    int32_t used_mmap = 0;
    int32_t* p = allow_mmap ? (int32_t*)halo_bpe_alloc_buf(nbytes, &used_mmap) : (int32_t*)malloc(nbytes);
    if (!p) {
        b->oom = true;
        return false;
    }
    b->data = p;
    b->len = 0;
    b->cap = init_cap;
    b->used_mmap = used_mmap;
    b->oom = false;
    return true;
}

HALO_INTERNAL bool halo_tokbuf_grow(HaloTokenBuf* b, size_t min_cap) {
    if (b->oom) return false;
    size_t ncap = b->cap < 256 ? 256 : b->cap;
    while (ncap < min_cap) {
        if (ncap > (SIZE_MAX / sizeof(int32_t)) / 2U) {
            b->oom = true;
            return false;
        }
        ncap = ncap + (ncap >> 1) + 1024U;
    }
    int32_t new_mmap = 0;
    int32_t* np = (int32_t*)halo_bpe_alloc_buf(ncap * sizeof(int32_t), &new_mmap);
    if (!np) {
        b->oom = true;
        return false;
    }
    if (b->data && b->len > 0) {
        memcpy(np, b->data, b->len * sizeof(int32_t));
    }
    halo_bpe_free_buf(b->data, b->cap * sizeof(int32_t), b->used_mmap);
    b->data = np;
    b->cap = ncap;
    b->used_mmap = new_mmap;
    return true;
}

HALO_INTERNAL void halo_tokbuf_free(HaloTokenBuf* b) {
    halo_bpe_free_buf(b->data, b->cap * sizeof(int32_t), b->used_mmap);
    memset(b, 0, sizeof(*b));
}

HALO_INTERNAL bool halo_ensure_sym_cap(HaloThreadScratch* sc, size_t need) {
    if (HALO_LIKELY(need <= sc->sym_cap)) return true;
    size_t ncap = sc->sym_cap * 2U;
    while (ncap < need) ncap *= 2U;
    int32_t* p = (int32_t*)realloc(sc->sym, ncap * sizeof(int32_t));
    if (!p) { sc->oom = true; return false; }
    sc->sym = p;
    sc->sym_cap = ncap;
    return true;
}

enum { SHORT_LIMIT_SLOW = 24 };

static bool ensure_link_cap(HaloThreadScratch* sc, size_t need) {
    if (HALO_LIKELY(need <= sc->link_cap)) return true;
    size_t ncap = sc->link_cap * 2U;
    while (ncap < need) ncap *= 2U;
    int32_t* p1 = (int32_t*)realloc(sc->prev, ncap * sizeof(int32_t));
    if (!p1) { sc->oom = true; return false; }
    sc->prev = p1;
    int32_t* p2 = (int32_t*)realloc(sc->next, ncap * sizeof(int32_t));
    if (!p2) { sc->oom = true; return false; }
    sc->next = p2;
    sc->link_cap = ncap;
    return true;
}

static inline void heap_push(HaloThreadScratch* sc, uint64_t val) {
    if (HALO_UNLIKELY(sc->heap_len >= sc->heap_cap)) {
        size_t ncap = sc->heap_cap * 2U;
        uint64_t* nh = (uint64_t*)realloc(sc->heap, ncap * sizeof(uint64_t));
        if (!nh) { sc->oom = true; return; }
        sc->heap = nh;
        sc->heap_cap = ncap;
    }
    uint64_t* h = sc->heap;
    size_t i = sc->heap_len++;
    while (i > 0) {
        size_t p = (i - 1U) >> 1;
        if (h[p] <= val) break;
        h[i] = h[p];
        i = p;
    }
    h[i] = val;
}

static inline uint64_t heap_pop(HaloThreadScratch* sc) {
    uint64_t* h = sc->heap;
    uint64_t top = h[0];
    size_t n = --sc->heap_len;
    if (n > 0) {
        uint64_t last = h[n];
        size_t i = 0;
        for (;;) {
            size_t l = (i << 1) + 1U;
            if (l >= n) break;
            size_t r = l + 1U;
            size_t best = (r < n && h[r] < h[l]) ? r : l;
            if (last <= h[best]) break;
            h[i] = h[best];
            i = best;
        }
        h[i] = last;
    }
    return top;
}

static inline uint64_t pair_score_unpacked(const HaloMergeTable* t, int32_t left, int32_t right) {
    uint32_t rank;
    int32_t merged;
    if (!halo_merge_find(t, left, right, &rank, &merged)) return UINT64_MAX;
    return ((uint64_t)rank << 32) | (uint32_t)merged;
}

static size_t merge_short_unpacked(
    const HaloMergeTable* t, int32_t* syms, int32_t n, int32_t* out, bool no_single
) {
    const int32_t min_output = 1 + no_single;
    int32_t remaining = n - min_output;
    if (remaining == 0) {
        out[0] = syms[0];
        out[1] = syms[1];
        return 2;
    }
    int32_t prev[SHORT_LIMIT_SLOW], next[SHORT_LIMIT_SLOW];
    uint64_t scores[SHORT_LIMIT_SLOW];
    int32_t pos = 0;
    uint64_t best = UINT64_MAX;
    for (int32_t i = 0; i < n - 1; ++i) {
        prev[i] = i - 1;
        next[i] = i + 1;
        scores[i] = pair_score_unpacked(t, syms[i], syms[i + 1]);
        if (scores[i] < best) {
            best = scores[i];
            pos = i;
        }
    }
    prev[n - 1] = n - 2;
    next[n - 1] = -1;

    while (best != UINT64_MAX) {
        int32_t before = prev[pos], after = next[next[pos]];
        int32_t merged = (int32_t)(uint32_t)best;
        syms[pos] = merged;
        next[pos] = after;
        if (--remaining == 0) {
            out[0] = syms[0];
            if (no_single) out[1] = syms[next[0]];
            return (size_t)min_output;
        }
        if (after >= 0) {
            prev[after] = pos;
            scores[pos] = pair_score_unpacked(t, merged, syms[after]);
        }
        if (before >= 0) scores[before] = pair_score_unpacked(t, syms[before], merged);

        int32_t i = next[0];
        best = scores[0];
        pos = 0;
        for (int32_t left = remaining + min_output - 2; left > 0; --left, i = next[i]) {
            if (scores[i] < best) {
                best = scores[i];
                pos = i;
            }
        }
    }
    size_t count = 0;
    for (int32_t i = 0; i >= 0; i = next[i]) out[count++] = syms[i];
    return count;
}

static inline void queue_pair(const HaloMergeTable* merges, HaloThreadScratch* sc,
                              const int32_t* syms, int32_t left, int32_t right) {
    uint32_t rank;
    int32_t merged;
    if (halo_merge_find(merges, syms[left], syms[right], &rank, &merged))
        heap_push(sc, ((uint64_t)rank << 32) | (uint32_t)left);
}

HALO_INTERNAL HALO_NOINLINE void halo_run_bpe_merges_slow(
    const HaloBpeModel* model,
    int32_t* syms,
    int32_t n,
    HaloThreadScratch* sc
) {
    const HaloMergeTable* merges = &model->merges;
    if (n <= SHORT_LIMIT_SLOW) {
        sc->piece_out_len = merge_short_unpacked(merges, syms, n, sc->piece_out, model->raw_miss_no_single);
        return;
    }

    if (HALO_UNLIKELY(!ensure_link_cap(sc, (size_t)n))) return;
    sc->heap_len = 0;
    for (int32_t i = 0; i < n; ++i) {
        sc->prev[i] = i - 1;
        sc->next[i] = (i + 1 < n) ? (i + 1) : -1;
    }
    for (int32_t i = 0; i < n - 1; ++i) queue_pair(merges, sc, syms, i, i + 1);

    while (sc->heap_len > 0) {
        uint64_t top = heap_pop(sc);
        uint32_t expected_rk = (uint32_t)(top >> 32);
        int32_t pos = (int32_t)(top & 0xFFFFFFFFU);
        if (syms[pos] < 0) continue;
        int32_t right = sc->next[pos];
        if (right < 0 || syms[right] < 0) continue;

        uint32_t actual_rk = 0;
        int32_t mg = -1;
        if (!halo_merge_find(merges, syms[pos], syms[right], &actual_rk, &mg) || actual_rk != expected_rk) {
            continue;
        }

        int32_t after = sc->next[right];
        syms[pos] = mg;
        syms[right] = -1;
        sc->next[pos] = after;
        if (after >= 0) sc->prev[after] = pos;

        int32_t before = sc->prev[pos];
        if (before >= 0) queue_pair(merges, sc, syms, before, pos);
        if (after >= 0) queue_pair(merges, sc, syms, pos, after);
    }

    size_t out_n = 0;
    for (int32_t i = 0; i >= 0; i = sc->next[i]) {
        if (syms[i] >= 0) sc->piece_out[out_n++] = syms[i];
    }
    sc->piece_out_len = out_n;
}
