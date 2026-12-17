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
    return aligned_alloc(HALO_HUGE_PAGE, bytes);
#else
    /* macOS & other POSIX hosts: no size-multiple constraint, free()-compatible. */
    void* ptr = NULL;
    return posix_memalign(&ptr, HALO_HUGE_PAGE, bytes) == 0 ? ptr : NULL;
#endif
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
