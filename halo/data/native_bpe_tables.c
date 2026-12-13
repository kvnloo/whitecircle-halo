/* TU 0: Allocators (with exact mmap/malloc provenance), Unicode & ByteLevel static tables,
 * flat open-addressing hash tables, and compact prefix trie.
 */

#include "native_bpe_internal.h"

#if defined(__linux__)
#include <sys/mman.h>
#endif

HALO_INTERNAL uint8_t g_halo_ascii_cc[256];
HALO_INTERNAL uint8_t g_halo_ucd_bmp[65536];
HALO_INTERNAL bool g_halo_ucd_ready = false;
HALO_INTERNAL HaloUcdRange* g_halo_ucd_supp = NULL;
HALO_INTERNAL uint32_t g_halo_ucd_supp_len = 0;

HALO_INTERNAL int16_t g_halo_b2u_inv[512];
HALO_INTERNAL bool g_halo_tables_inited = false;
static pthread_mutex_t g_halo_ucd_mutex = PTHREAD_MUTEX_INITIALIZER;

static uint32_t next_pow2_u32(uint32_t v) {
    uint32_t p = 16U;
    while (p < v && p < (1U << 30)) p <<= 1;
    return p;
}

HALO_INTERNAL void* halo_bpe_alloc_buf(size_t nbytes, int32_t* out_used_mmap) {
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

/* Overmap and trim page-aligned ends. The caller frees the rounded size. */
HALO_INTERNAL void* halo_alloc_aligned(size_t bytes, int32_t* mapped) {
    *mapped = 0;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    size_t span = bytes + HALO_HUGE_PAGE;
    void* p = mmap(NULL, span, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p != MAP_FAILED) {
        size_t lead = -(uintptr_t)p & (HALO_HUGE_PAGE - 1);
        void* start = (uint8_t*)p + lead;
        if (lead) munmap(p, lead);
        munmap((uint8_t*)start + bytes, HALO_HUGE_PAGE - lead);
        madvise(start, bytes, MADV_HUGEPAGE);
        *mapped = 1;
        return start;
    }
#endif
    return aligned_alloc(HALO_HUGE_PAGE, bytes);
}

HALO_INTERNAL void halo_bpe_free_buf(void* ptr, size_t nbytes, int32_t used_mmap) {
    if (!ptr || used_mmap == HALO_BORROWED) return;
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

HALO_INTERNAL void halo_bpe_ensure_static_tables(void) {
    if (HALO_LIKELY(g_halo_tables_inited)) return;
    pthread_mutex_lock(&g_halo_ucd_mutex);
    if (!g_halo_tables_inited) {
        memset(g_halo_ascii_cc, 0, sizeof(g_halo_ascii_cc));
        for (int c = 0; c < 128; ++c) {
            uint8_t cls = 0;
            if (c >= 'a' && c <= 'z') cls |= HALO_CC_LOWER;
            else if (c >= 'A' && c <= 'Z') cls |= HALO_CC_UPPER;
            else if (c >= '0' && c <= '9') cls |= HALO_CC_DIGIT;
            else if (c == '\r' || c == '\n') cls |= HALO_CC_WS | HALO_CC_NL;
            else if (c == ' ' || c == '\t' || c == '\v' || c == '\f') cls |= HALO_CC_WS;
            else cls |= HALO_CC_PUNCT;
            g_halo_ascii_cc[c] = cls;
        }

        for (int i = 0; i < 512; ++i) g_halo_b2u_inv[i] = -1;
        bool allowed[256];
        memset(allowed, 0, sizeof(allowed));
        for (int b = 33; b <= 126; ++b) allowed[b] = true;
        for (int b = 161; b <= 172; ++b) allowed[b] = true;
        for (int b = 174; b <= 255; ++b) allowed[b] = true;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            int cp = allowed[b] ? b : (256 + n++);
            if (cp < 512) g_halo_b2u_inv[cp] = (int16_t)b;
        }
        g_halo_tables_inited = true;
    }
    pthread_mutex_unlock(&g_halo_ucd_mutex);
}

void halo_bpe_init_unicode_tables(
    const uint8_t* bmp_64k,
    const uint32_t* supp_starts,
    const uint32_t* supp_ends,
    const uint8_t* supp_vals,
    uint32_t supp_count
) {
    halo_bpe_ensure_static_tables();
    if (!bmp_64k) return;
    pthread_mutex_lock(&g_halo_ucd_mutex);
    memcpy(g_halo_ucd_bmp, bmp_64k, 65536);
    if (g_halo_ucd_supp) {
        free(g_halo_ucd_supp);
        g_halo_ucd_supp = NULL;
        g_halo_ucd_supp_len = 0;
    }
    if (supp_count > 0 && supp_starts && supp_ends && supp_vals) {
        HaloUcdRange* arr = (HaloUcdRange*)malloc((size_t)supp_count * sizeof(HaloUcdRange));
        if (arr) {
            for (uint32_t i = 0; i < supp_count; ++i) {
                arr[i].start = supp_starts[i];
                arr[i].end = supp_ends[i];
                arr[i].val = supp_vals[i];
            }
            g_halo_ucd_supp = arr;
            g_halo_ucd_supp_len = supp_count;
        }
    }
    g_halo_ucd_ready = true;
    pthread_mutex_unlock(&g_halo_ucd_mutex);
}

HALO_INTERNAL bool halo_bytelevel_str_to_raw(
    const uint8_t* s, size_t len, uint8_t* out, size_t* out_len, size_t out_cap
) {
    size_t pos = 0;
    size_t o = 0;
    while (pos < len) {
        uint32_t cp = 0;
        uint8_t b0 = s[pos];
        if (b0 < 0x80U) {
            cp = b0;
            pos += 1;
        } else if ((b0 & 0xE0U) == 0xC0U && pos + 1 < len && (s[pos + 1] & 0xC0U) == 0x80U) {
            cp = ((uint32_t)(b0 & 0x1FU) << 6) | (uint32_t)(s[pos + 1] & 0x3FU);
            pos += 2;
        } else {
            return false;
        }
        if (cp >= 512U || g_halo_b2u_inv[cp] < 0) return false;
        if (o >= out_cap) return false;
        out[o++] = (uint8_t)g_halo_b2u_inv[cp];
    }
    *out_len = o;
    return true;
}

/* -------------------------------------------------------------------------
 * Open-addressing hash tables
 * ------------------------------------------------------------------------- */

/* Large slot arrays have power-of-two capacities and naturally span whole
 * huge pages. Keep malloc/free ownership even where THP is unavailable. */
static void* alloc_slots(size_t size) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    const size_t page = 2U << 20;
    if (size % page == 0) {
        void* ptr = aligned_alloc(page, size);
        if (ptr) {
            madvise(ptr, size, MADV_HUGEPAGE);
            return ptr;
        }
    }
#endif
    return malloc(size);
}

/* The loader clears allocated byte and merge slots by stripe in parallel
 * before publishing either table. */
HALO_INTERNAL bool halo_bytes_table_init(HaloBytesTable* t, uint32_t expected_items, size_t arena_cap) {
    memset(t, 0, sizeof(*t));
    if (expected_items >= (1U << 30) || arena_cap > UINT32_MAX) return false;
    uint32_t cap = next_pow2_u32(expected_items < 16U ? 32U :
                                 expected_items >= (1U << 29) ? 1U << 30 : expected_items * 5U / 2U);
    t->slots = (HaloBytesSlot*)alloc_slots((size_t)cap * sizeof(HaloBytesSlot));
    if (!t->slots) return false;
    t->cap = cap;
    t->mask = cap - 1U;
    size_t acap = arena_cap < 4096U ? 4096U : arena_cap;
    t->arena = (uint8_t*)malloc(acap);
    if (!t->arena) {
        free(t->slots);
        memset(t, 0, sizeof(*t));
        return false;
    }
    t->arena_cap = (uint32_t)acap;
    t->arena_len = 0;
    return true;
}

HALO_INTERNAL void halo_bytes_table_free(HaloBytesTable* t) {
    free(t->slots);
    free(t->arena);
    free(t->present);
    memset(t, 0, sizeof(*t));
}

HALO_INTERNAL bool halo_bytes_table_insert(HaloBytesTable* t, const uint8_t* p, size_t len, int32_t id) {
    if (t->cap == 0 || len > UINT32_MAX / 2U) return false;
    if (len >= 8 && (uint64_t)t->arena_len + len > t->arena_cap) {
        uint64_t ncap = (uint64_t)t->arena_cap * 2ULL;
        while (ncap < (uint64_t)t->arena_len + len) ncap *= 2ULL;
        if (ncap > UINT32_MAX) return false;
        uint8_t* na = (uint8_t*)realloc(t->arena, (size_t)ncap);
        if (!na) return false;
        t->arena = na;
        t->arena_cap = (uint32_t)ncap;
    }
    uint64_t tag = halo_vocab_tag(p, len);
    uint32_t hash = halo_vocab_index(tag);
    halo_note_vocab(t, hash);
    uint32_t idx = hash & t->mask;
    for (;;) {
        HaloBytesSlot* s = &t->slots[idx];
        if (s->id < 0) {
            uint32_t off = t->arena_len;
            if (len >= 8) {
                memcpy(t->arena + off, p, len);
                t->arena_len += (uint32_t)len;
            }
            s->tag = tag;
            s->off = off;
            s->id = id;
            return true;
        }
        if (halo_vocab_matches(t, s, tag, p)) {
            s->id = id;
            return true;
        }
        idx = (idx + 1U) & t->mask;
    }
}

HALO_INTERNAL bool halo_merge_table_init(HaloMergeTable* t, uint32_t expected_items, bool pack) {
    memset(t, 0, sizeof(*t));
    if (expected_items == 0) return true;
    if (expected_items >= (1U << 30)) return false;
    uint32_t cap;
    if (pack && expected_items >= (1U << 14) && expected_items <= (1U << HALO_PAIR_RANK_BITS)) {
        cap = next_pow2_u32(expected_items * 2U);
        if (cap < (1U << 16)) cap = 1U << 16;
        t->packed = (uint64_t*)alloc_slots((size_t)cap * sizeof(uint64_t));
        if (!t->packed) return false;
    } else {
        cap = next_pow2_u32(expected_items >= (1U << 29) ? 1U << 30 : expected_items * 5U / 2U);
        t->slots = (HaloMergeSlot*)alloc_slots((size_t)cap * sizeof(HaloMergeSlot));
        if (!t->slots) return false;
    }
    t->cap = cap;
    t->mask = cap - 1U;
    t->size = 0;
    return true;
}

HALO_INTERNAL void halo_merge_table_free(HaloMergeTable* t) {
    free(t->slots);
    free(t->packed);
    memset(t, 0, sizeof(*t));
}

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

HALO_INTERNAL bool halo_u32_table_init(HaloU32Table* t, uint32_t expected_items) {
    memset(t, 0, sizeof(*t));
    uint32_t cap = next_pow2_u32(expected_items < 16U ? 32U : expected_items * 2U);
    t->slots = (HaloU32Slot*)malloc((size_t)cap * sizeof(HaloU32Slot));
    if (!t->slots) return false;
    for (uint32_t i = 0; i < cap; ++i) {
        t->slots[i].cp = UINT32_MAX;
        t->slots[i].id = -1;
    }
    t->cap = cap;
    t->mask = cap - 1U;
    return true;
}

HALO_INTERNAL void halo_u32_table_free(HaloU32Table* t) {
    free(t->slots);
    memset(t, 0, sizeof(*t));
}

HALO_INTERNAL void halo_u32_table_insert(HaloU32Table* t, uint32_t cp, int32_t id) {
    if (t->cap == 0) return;
    uint32_t idx = (uint32_t)((cp * 0x9e3779b1U) >> 1) & t->mask;
    for (;;) {
        HaloU32Slot* s = &t->slots[idx];
        if (s->cp == UINT32_MAX || s->cp == cp) {
            s->cp = cp;
            s->id = id;
            return;
        }
        idx = (idx + 1U) & t->mask;
    }
}

/* -------------------------------------------------------------------------
 * Compact Prefix Trie (added tokens + SentencePiece cross-space/nl guards)
 * ------------------------------------------------------------------------- */

typedef struct {
    int32_t token_id;
    uint8_t flags;
    uint32_t first_child;
    uint32_t next_sibling;
    uint8_t edge_ch;
} BuildTrieNode;

HALO_INTERNAL bool halo_trie_build(HaloPrefixTrie* trie, const HaloRawTrieEntry* entries, size_t count) {
    memset(trie, 0, sizeof(*trie));
    if (count == 0) return true;

    size_t bcap = count * 8U + 64U;
    BuildTrieNode* bnodes = (BuildTrieNode*)calloc(bcap, sizeof(BuildTrieNode));
    if (!bnodes) return false;
    bnodes[0].token_id = -1;
    size_t bcount = 1;

    for (size_t i = 0; i < count; ++i) {
        const HaloRawTrieEntry* e = &entries[i];
        if (!e->bytes || e->len == 0) continue;
        trie->starters[e->bytes[0]] = 1;
        trie->has_entries = true;
        uint32_t cur = 0;
        for (uint32_t j = 0; j < e->len; ++j) {
            uint8_t ch = e->bytes[j];
            uint32_t child = bnodes[cur].first_child;
            while (child != 0 && bnodes[child].edge_ch != ch) {
                child = bnodes[child].next_sibling;
            }
            if (child == 0) {
                if (bcount >= bcap) {
                    size_t ncap = bcap * 2U;
                    BuildTrieNode* nb = (BuildTrieNode*)realloc(bnodes, ncap * sizeof(BuildTrieNode));
                    if (!nb) {
                        free(bnodes);
                        return false;
                    }
                    memset(nb + bcap, 0, (ncap - bcap) * sizeof(BuildTrieNode));
                    bnodes = nb;
                    bcap = ncap;
                }
                child = (uint32_t)bcount++;
                bnodes[child].token_id = -1;
                bnodes[child].edge_ch = ch;
                bnodes[child].next_sibling = bnodes[cur].first_child;
                bnodes[cur].first_child = child;
            }
            cur = child;
        }
        if (bnodes[cur].token_id < 0 || e->token_id >= 0) {
            if (e->token_id >= 0) bnodes[cur].token_id = e->token_id;
        }
        bnodes[cur].flags |= e->flags;
    }

    if (!trie->has_entries) {
        free(bnodes);
        return true;
    }

    int nfast = 0;
    for (int c = 0; c < 256; ++c) {
        if (trie->starters[c]) {
            if (nfast < 8) trie->fast_starters[nfast] = (uint8_t)c;
            ++nfast;
        }
    }
    trie->num_fast_starters = (nfast <= 8) ? nfast : -1;

    trie->nodes = (HaloTrieNode*)calloc(bcount, sizeof(HaloTrieNode));
    trie->edges = (HaloTrieEdge*)malloc((bcount > 1 ? bcount - 1 : 1) * sizeof(HaloTrieEdge));
    if (!trie->nodes || !trie->edges) {
        free(bnodes);
        halo_trie_free(trie);
        return false;
    }
    trie->num_nodes = (uint32_t)bcount;

    uint32_t edge_pos = 0;
    for (size_t i = 0; i < bcount; ++i) {
        trie->nodes[i].token_id = bnodes[i].token_id;
        trie->nodes[i].flags = bnodes[i].flags;
        trie->nodes[i].edge_start = edge_pos;
        uint32_t child = bnodes[i].first_child;
        uint32_t start_e = edge_pos;
        while (child != 0) {
            trie->edges[edge_pos].ch = bnodes[child].edge_ch;
            trie->edges[edge_pos].next_node = child;
            ++edge_pos;
            child = bnodes[child].next_sibling;
        }
        uint32_t ec = edge_pos - start_e;
        trie->nodes[i].edge_count = (uint16_t)ec;
        /* Sort edges by byte value for binary search on wide nodes */
        for (uint32_t a = start_e + 1; a < edge_pos; ++a) {
            HaloTrieEdge key = trie->edges[a];
            uint32_t b = a;
            while (b > start_e && trie->edges[b - 1].ch > key.ch) {
                trie->edges[b] = trie->edges[b - 1];
                --b;
            }
            trie->edges[b] = key;
        }
    }
    trie->num_edges = edge_pos;
    free(bnodes);
    return true;
}

HALO_INTERNAL void halo_trie_free(HaloPrefixTrie* trie) {
    free(trie->nodes);
    free(trie->edges);
    memset(trie, 0, sizeof(*trie));
}

HALO_INTERNAL HaloTrieMatch halo_trie_longest_match(
    const HaloPrefixTrie* trie,
    const uint8_t* s,
    size_t rem,
    bool skip_special
) {
    HaloTrieMatch best = {0, -1, 0};
    if (!trie->has_entries || rem == 0) return best;
    uint32_t cur = 0;
    for (size_t i = 0; i < rem; ++i) {
        uint8_t ch = s[i];
        const HaloTrieNode* node = &trie->nodes[cur];
        uint32_t ec = node->edge_count;
        if (ec == 0) break;
        const HaloTrieEdge* es = trie->edges + node->edge_start;
        uint32_t nxt = 0;
        if (ec <= 8U) {
            for (uint32_t k = 0; k < ec; ++k) {
                if (es[k].ch == ch) {
                    nxt = es[k].next_node;
                    break;
                }
            }
        } else {
            uint32_t lo = 0, hi = ec;
            while (lo < hi) {
                uint32_t mid = (lo + hi) >> 1;
                if (es[mid].ch < ch) lo = mid + 1U;
                else hi = mid;
            }
            if (lo < ec && es[lo].ch == ch) nxt = es[lo].next_node;
        }
        if (nxt == 0) break;
        cur = nxt;
        const HaloTrieNode* cn = &trie->nodes[cur];
        if (cn->flags != 0 || cn->token_id >= 0) {
            if (skip_special && (cn->flags & HALO_TRIE_FLAG_SPECIAL) != 0 &&
                (cn->flags & HALO_TRIE_FLAG_GUARD) == 0) {
                continue;
            }
            best.length = (uint32_t)(i + 1U);
            best.token_id = cn->token_id;
            best.flags = cn->flags;
        }
    }
    return best;
}

/* -------------------------------------------------------------------------
 * Model lifecycle & inspection ABI
 * ------------------------------------------------------------------------- */

void halo_bpe_free(void* model_ptr) {
    HaloBpeModel* m = (HaloBpeModel*)model_ptr;
    if (!m) return;
    halo_pool_free(m->pool);
    halo_merge_table_free(&m->merges);
    halo_bytes_table_free(&m->raw_vocab);
    halo_bytes_table_free(&m->full_vocab);
    halo_u32_table_free(&m->spiece_cp);
    halo_trie_free(&m->trie);
    free(m->cuts);
    free(m);
}

int32_t halo_bpe_get_mode(const void* model_ptr) {
    const HaloBpeModel* m = (const HaloBpeModel*)model_ptr;
    return m ? (int32_t)m->mode : (int32_t)HALO_MODE_UNSUPPORTED;
}

int32_t halo_bpe_get_vocab_size(const void* model_ptr) {
    const HaloBpeModel* m = (const HaloBpeModel*)model_ptr;
    return m ? m->vocab_size : 0;
}

int32_t halo_bpe_has_complex_added(const void* model_ptr) {
    const HaloBpeModel* m = (const HaloBpeModel*)model_ptr;
    return (m && m->has_complex_added) ? 1 : 0;
}

int32_t halo_bpe_lookup_token(const void* model_ptr, const uint8_t* utf8_bytes, size_t len) {
    const HaloBpeModel* m = (const HaloBpeModel*)model_ptr;
    if (!m || !utf8_bytes) return -1;
    return halo_bytes_find(&m->full_vocab, utf8_bytes, len);
}
