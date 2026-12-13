/* Parallel vocabulary/merge hash table builder & certified pair-cut constructor (compiled at -O1). */

#include "native_bpe_internal.h"

/* Parallel construction from vocabulary and merge records. */
typedef struct {
    TableBuild* tables;
    int table_count;
    int n;
    int index;
    bool failed;
} BuildWorker;

static HALO_ALWAYS_INLINE bool place_vocab(HaloBytesTable* t, HaloBytesSlot r, bool raw, bool finish) {
    uint32_t hash = halo_vocab_index(r.tag);
    halo_note_vocab(t, hash);
    uint32_t idx = hash & t->mask;
    for (;;) {
        HaloBytesSlot* s = t->slots + idx;
        if (s->id < 0) {
            *s = r;
            return true;
        }
        if (!raw && s->tag == r.tag) {
            if (!finish) return false;
            if (halo_vocab_matches(t, s, r.tag, t->arena + r.off)) {
                s->id = r.id;
                return true;
            }
        }
        ++idx;
        if (!finish && (idx % STRIPE_SIZE == 0 || idx == t->cap)) return false;
        idx &= t->mask;
    }
}

static HALO_ALWAYS_INLINE bool place_pair(HaloMergeTable* t, HaloMergeSlot r, bool finish) {
    uint32_t idx = (uint32_t)halo_hash_pair64(r.key) & t->mask;
    for (;;) {
        HaloMergeSlot* s = t->slots + idx;
        if (s->key == UINT64_MAX || s->key == r.key) {
            if (s->key == UINT64_MAX || r.rank < s->rank) *s = r;
            return true;
        }
        ++idx;
        if (!finish && (idx % STRIPE_SIZE == 0 || idx == t->cap)) return false;
        idx &= t->mask;
    }
}

/* Keep the original records intact until every stripe has succeeded.
 * A pathological cluster can then use the unrestricted wide table. */
static bool pack_bin(TableBuild* b, int n, int bin) {
    HaloMergeTable* t = b->pairs;
    for (int c = 0; c < n; ++c) {
        TableRows* rows = b->rows[c];
        RecordBin* src = &rows->bins[bin];
        const HaloMergeSlot* recs = src->items;
        for (size_t i = 0; i < src->len; ++i) {
            HaloMergeSlot r = recs[i];
            uint64_t hash = halo_hash_pair64(r.key);
            uint32_t idx = (uint32_t)hash & t->mask;
            uint64_t tag = halo_pair_tag(hash);
            for (;;) {
                uint64_t s = t->packed[idx];
                if (s == UINT64_MAX) {
                    uint64_t rank = r.rank + rows->base;
                    t->packed[idx] = (UINT64_C(1) << 63) | tag | (rank << HALO_PAIR_ID_BITS) | (uint32_t)r.merged;
                    break;
                }
                if (halo_pair_matches((s ^ tag) << 1)) break; /* First rank wins. */
                t->packed[idx] = s & INT64_MAX;
                if (!halo_advance_pair(&idx, &tag)) return false;
            }
        }
    }
    return true;
}

static void fill_bin(TableBuild* b, int n, int bin, bool finish) {
    for (int c = 0; c < n; ++c) {
        TableRows* rows = b->rows[c];
        RecordBin* src = &rows->bins[bin];
        size_t spills = 0;
        if (b->bytes) {
            HaloBytesSlot* recs = src->items;
            for (size_t i = 0; i < src->len; ++i) {
                HaloBytesSlot r = recs[i];
                r.off += rows->base;
                if (!place_vocab(b->bytes, r, b->raw, finish)) recs[spills++] = recs[i];
            }
        } else {
            HaloMergeSlot* recs = src->items;
            for (size_t i = 0; i < src->len; ++i) {
                HaloMergeSlot r = recs[i];
                r.rank += rows->base;
                if (!place_pair(b->pairs, r, finish)) recs[spills++] = recs[i];
            }
        }
        src->len = spills;
    }
}

/* While a rank-r pair is live, no rule ranked after r can execute.
 * Close a small rank prefix under concatenation, in either dependency
 * order. Only the outer atoms matter for attacks on an adjacent pair.
 * Ambiguous boundaries or incomplete closure disable the shortcut. */
enum { CUT_PREFIX = 4096 };
typedef struct { uint8_t first, last, atom, used; } CutSpan;

static void build_cut_set(HaloBpeModel* m, const TableBuild* pairs, int n, bool spiece) {
    CutSpan* spans = calloc(HALO_PAIR_ID_LIMIT, sizeof(*spans));
    HaloMergeSlot* prefix = malloc(CUT_PREFIX * sizeof(*prefix));
    if (!spans || !prefix) goto done;
    const int32_t* ids = spiece ? m->ascii_to_id : m->byte_to_id;
    for (unsigned ch = 32; ch < 128; ++ch) {
        if (ch != ' ' && (ch | 32U) - 'a' >= 26) continue;
        uint32_t k = (uint32_t)ids[ch];
        if (k >= HALO_PAIR_ID_LIMIT || spans[k].atom) goto done;
        spans[k] = (CutSpan){ch & 63, ch & 63, 1, 0};
    }
    /* Packed tables have at least 16K rules and 18-bit IDs. Restore
     * rank order across worker chunks and hash stripes. */
    for (int i = 0; i < n && pairs->rows[i]->base < CUT_PREFIX; ++i) {
        const TableRows* tr = pairs->rows[i];
        for (int j = 0; j < BIN_COUNT; ++j) {
            const RecordBin* bin = &tr->bins[j];
            const HaloMergeSlot* p = bin->items;
            for (size_t k = 0; k < bin->len; ++k) {
                unsigned r = p[k].rank + tr->base;
                if (r >= CUT_PREFIX) break;
                prefix[r] = p[k];
            }
        }
    }
    for (unsigned pass = 0; ; ++pass) {
        bool changed = false;
        if (pass == 6) goto done;
        for (unsigned i = 0; i < CUT_PREFIX; ++i) {
            HaloMergeSlot r = prefix[i];
            CutSpan a = spans[r.key >> 32], b = spans[(uint32_t)r.key];
            if (!a.first || !b.first) continue;
            CutSpan* c = &spans[r.merged];
            if (!c->first) {
                *c = (CutSpan){a.first, b.last, 0, 0};
                changed = true;
            } else if (c->atom || c->first != a.first || c->last != b.last) goto done;
        }
        if (!changed) break;
    }
    /* Snapshot all possible boundary competitors. A tie on the left
     * wins, a tie on the right loses. Never expose a result early if
     * an earlier rule could consume it (ranks need not be monotone). */
    HaloCut* cuts = calloc(64 * 64, sizeof(*cuts));
    if (!cuts) goto done;
    uint64_t left[64] = {0}, right[64] = {0}, seen[64] = {0};
    for (unsigned i = 0; i < CUT_PREFIX; ++i) {
        HaloMergeSlot r = prefix[i];
        CutSpan *a = &spans[r.key >> 32], *b = &spans[(uint32_t)r.key];
        if (!a->first || !b->first) continue;
        a->used = b->used = 1;
        if (b->atom) left[b->first] |= UINT64_C(1) << a->last;
        if (a->atom && b->atom) {
            unsigned key = a->first * 64 + b->first;
            uint64_t bit = UINT64_C(1) << b->first;
            if (!(seen[a->first] & bit) && !spans[r.merged].used) {
                cuts[key] = (HaloCut){~left[a->first], ~right[b->first], r.merged};
            }
            seen[a->first] |= bit;
        }
        if (a->atom) right[a->first] |= UINT64_C(1) << b->first;
    }
    m->cuts = cuts;
done:
    free(prefix);
    free(spans);
}

static void* fill_worker(void* arg) {
    BuildWorker* w = (BuildWorker*)arg;
    for (int j = 0; j < w->table_count; ++j) {
        TableBuild* b = &w->tables[j];
        TableRows* rows = b->rows[w->index];
        if (rows->arena_len) memcpy(b->bytes->arena + rows->base, rows->arena, rows->arena_len);
        uint32_t cap = b->bytes ? b->bytes->cap : b->pairs->cap;
        uint32_t width = cap < STRIPE_SIZE ? cap : STRIPE_SIZE;
        /* For small tables several bins alias the same physical stripe.
         * Give them to one worker and clear that stripe only once. */
        for (int i = w->index; i < BIN_COUNT && i < (int)(cap / width); i += w->n) {
            for (uint32_t lo = i * width; lo < cap; lo += BIN_COUNT * width) {
                if (b->bytes) memset(b->bytes->slots + lo, 0xff, width * sizeof(HaloBytesSlot));
                else if (b->pairs->packed) memset(b->pairs->packed + lo, 0xff, width * sizeof(uint64_t));
                else memset(b->pairs->slots + lo, 0xff, width * sizeof(HaloMergeSlot));
            }
            for (int bin = i; bin < BIN_COUNT; bin += (int)(cap / width)) {
                if (b->pairs && b->pairs->packed) {
                    if (!pack_bin(b, w->n, bin)) w->failed = true;
                } else fill_bin(b, w->n, bin, false);
            }
        }
        /* Packed stripes only read the original rows. Overlap certificate
         * construction with packing, using the first worker launched. */
        if (b->cut_model && b->pairs->packed && w->index == (w->n > 1))
            build_cut_set(b->cut_model, b, w->n, b->spiece);
    }
    return NULL;
}

HALO_INTERNAL bool halo_build_tables(HaloPool* pool, TableBuild* tables, int table_count, int n) {
    BuildWorker workers[HALO_BUILD_THREADS];
    for (int i = 0; i < n; ++i) workers[i] = (BuildWorker){tables, table_count, n, i, false};
    halo_run_workers(pool, n, fill_worker, workers, sizeof(*workers));
    if (tables->pairs && tables->pairs->packed) {
        for (int i = 0; i < n; ++i) if (workers[i].failed) return false;
        return true;
    }
    for (int j = 0; j < table_count; ++j)
        for (int bin = 0; bin < BIN_COUNT; ++bin)
            fill_bin(&tables[j], n, bin, true);
    return true;
}
