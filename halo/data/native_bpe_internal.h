/* Internal definitions for Halo's pure-C11 multi-TU BPE tokenization and fused BFD packing engine.
 * Zero C++ STL, zero <immintrin.h> for sub-250ms cold parallel GCC 13 compilation.
 */

#ifndef HALO_NATIVE_BPE_INTERNAL_H
#define HALO_NATIVE_BPE_INTERNAL_H

#if defined(__linux__)
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#endif

#include <limits.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__GNUC__) || defined(__clang__)
#define HALO_LIKELY(x) __builtin_expect(!!(x), 1)
#define HALO_UNLIKELY(x) __builtin_expect(!!(x), 0)
#define HALO_NOINLINE __attribute__((noinline))
#define HALO_ALWAYS_INLINE __attribute__((always_inline)) inline
#define HALO_INTERNAL __attribute__((visibility("hidden")))
#else
#define HALO_LIKELY(x) (x)
#define HALO_UNLIKELY(x) (x)
#define HALO_NOINLINE
#define HALO_ALWAYS_INLINE inline
#define HALO_INTERNAL
#endif

/* Tokenizer modes dynamically selected from tokenizer.json normalizer + pre_tokenizer. */
enum {
    HALO_MODE_UNSUPPORTED = 0,
    HALO_MODE_BYTELEVEL_O200K = 1,
    HALO_MODE_BYTELEVEL_TEKKEN = 2,
    HALO_MODE_BYTELEVEL_QWEN2 = 3,
    HALO_MODE_BYTELEVEL_CL100K = 4,
    HALO_MODE_BYTELEVEL_GPT2 = 5,
    HALO_MODE_SPIECE_FULL = 6,
    HALO_MODE_SPIECE_ASCII = 7,
};

enum {
    HALO_NORM_NONE = 0,
    HALO_NORM_NFC = 1,
    HALO_NORM_REPLACE_SPACE_SPIECE = 2,
    HALO_NORM_UNSUPPORTED = 3,
};

/* Unicode general category tags (low 4 bits); bit 4 flags NFC-mutable codepoints. */
enum {
    HALO_UC_OTHER = 0,
    HALO_UC_LL = 1,
    HALO_UC_UU = 2,
    HALO_UC_LM_LO = 3,
    HALO_UC_MARK = 4,
    HALO_UC_NUM = 5,
    HALO_UC_WS = 6,
    HALO_UC_FALLBACK = 7,
};

#define HALO_UC_CAT_MASK 0x0FU
#define HALO_UC_NFC_MAYBE 0x10U

/* Prefix-trie match flags. */
#define HALO_TRIE_FLAG_SPECIAL 1U
#define HALO_TRIE_FLAG_COMPLEX 2U
#define HALO_TRIE_FLAG_GUARD 4U

/* ASCII character class bits. */
#define HALO_CC_LOWER 1U
#define HALO_CC_UPPER 2U
#define HALO_CC_ALPHA 3U
#define HALO_CC_DIGIT 4U
#define HALO_CC_WS 8U
#define HALO_CC_NL 16U
#define HALO_CC_PUNCT 32U

/* Ephemeral per-call word cache geometry:
 * - 32K * 16B = 512 KB inline cache for 1..8B words (zero arena for 1-2 tok results)
 * - 16K * 32B = 512 KB inline16 cache for 9..16B words (zero key_arena, zero memcmp!)
 * - 4K  * 32B = 128 KB med cache for 17..96B words (capped 512 KB key_arena, zero 64MB thrash!)
 */
#define HALO_L1_CACHE_SLOTS 65536U
#define HALO_L1_CACHE_MASK (HALO_L1_CACHE_SLOTS - 1U)
#define HALO_FAST16_SLOTS 32768U
#define HALO_FAST16_MASK (HALO_FAST16_SLOTS - 1U)
#define HALO_MED_CACHE_SLOTS 4096U
#define HALO_MED_CACHE_MASK (HALO_MED_CACHE_SLOTS - 1U)
#define HALO_MAX_KEY_ARENA_BYTES (512U << 10)
#define HALO_MAX_VAL_ARENA_ELEMS (256U << 10)
#define HALO_MAX_CACHED_WORD_LEN 96U
#define HALO_FALLBACK_SENTINEL INT32_MIN

/* -------------------------------------------------------------------------
 * Hash tables & prefix trie
 * ------------------------------------------------------------------------- */

typedef struct {
    uint64_t key;    /* ((uint64_t)left << 32) | right; UINT64_MAX = empty */
    uint32_t rank;
    int32_t merged;
} HaloMergeSlot;

typedef struct {
    HaloMergeSlot* slots;
    uint32_t mask;
    uint32_t cap;
    uint32_t size;
} HaloMergeTable;

typedef struct {
    uint64_t hash;
    uint32_t off;
    uint32_t len;
    int32_t id;
} HaloBytesSlot;

typedef struct {
    HaloBytesSlot* slots;
    uint8_t* arena;
    uint32_t mask;
    uint32_t cap;
    uint32_t arena_len;
    uint32_t arena_cap;
} HaloBytesTable;

typedef struct {
    uint32_t cp; /* UINT32_MAX = empty */
    int32_t id;
} HaloU32Slot;

typedef struct {
    HaloU32Slot* slots;
    uint32_t mask;
    uint32_t cap;
} HaloU32Table;

typedef struct {
    uint8_t ch;
    uint32_t next_node;
} HaloTrieEdge;

typedef struct {
    uint32_t edge_start;
    uint16_t edge_count;
    uint8_t flags;
    uint8_t _pad;
    int32_t token_id;
} HaloTrieNode;

typedef struct {
    HaloTrieNode* nodes;
    HaloTrieEdge* edges;
    uint32_t num_nodes;
    uint32_t num_edges;
    uint8_t starters[256];
    uint8_t fast_starters[8];
    int num_fast_starters;
    bool has_entries;
} HaloPrefixTrie;

typedef struct {
    uint32_t start;
    uint32_t end;
    uint8_t val;
} HaloUcdRange;

typedef struct {
    int mode;
    int normalizer;
    bool byte_fallback;
    bool fuse_unk;
    bool ignore_merges;
    bool has_complex_added;
    bool has_guard_nl;
    bool has_guard_space;
    bool fallback_non_ascii_all;
    int32_t unk_id;
    int32_t vocab_size;
    int32_t json_added_count;
    int32_t byte_to_id[256];
    int32_t ascii_to_id[128];
    int32_t byte_fallback_id[256];
    HaloMergeTable merges;
    HaloBytesTable raw_vocab;
    HaloBytesTable full_vocab; /* UTF-8 token string -> id (for O(1) config validation) */
    HaloU32Table spiece_cp;
    HaloPrefixTrie trie;
} HaloBpeModel;

/* -------------------------------------------------------------------------
 * Ephemeral per-call thread scratch + fast TokenWriter
 * ------------------------------------------------------------------------- */

typedef struct __attribute__((aligned(16))) {
    uint64_t tag;        /* exact zero-padded 1..8 byte key */
    uint32_t val_or_off; /* mode 1/2: tok0; mode 3: offset in val_arena */
    uint32_t meta;       /* [31:28]=len(1..8, 0=empty) | [27:24]=mode(1,2,3) | [23:0]=tok1 or n_out */
} HaloInlineSlot;

typedef struct __attribute__((aligned(32))) {
    uint64_t k0;         /* bytes 0..7 */
    uint64_t k1;         /* zero-padded bytes 8..(len-1) */
    uint32_t val_or_off; /* mode 1/2: tok0; mode 3: offset in val_arena */
    uint32_t meta;       /* [31:27]=len(9..16, 0=empty) | [26:24]=mode(1,2,3) | [23:0]=tok1 or n_out */
    uint64_t _pad;
} HaloFast16Slot;

typedef struct {
    uint64_t tag;
    uint32_t val_or_off;
    int32_t val1;
    uint32_t key_off;
    uint16_t key_len;
    uint16_t val_len;
} HaloMedSlot;

typedef struct {
    size_t start;
    size_t end;
    int32_t token_id;
} HaloSplitHit;

typedef struct {
    int32_t* data;
    size_t len;
    size_t cap;
    int32_t used_mmap;
    bool oom;
} HaloTokenBuf;

typedef struct {
    uint64_t byte_start;
    uint32_t byte_len;
    int32_t chunk_idx;
} HaloFallbackSpan;

typedef struct {
    HaloInlineSlot* inline_cache;
    HaloFast16Slot* fast16_cache;
    HaloMedSlot* med_cache;
    uint8_t* key_arena;
    size_t key_len;
    size_t key_cap;
    int32_t* val_arena;
    size_t val_len;
    size_t val_cap;
    bool use_cache;

    int32_t* sym;
    size_t sym_cap;
    int32_t* prev;
    int32_t* next;
    size_t link_cap;
    uint64_t* heap;
    size_t heap_len;
    size_t heap_cap;
    int32_t* piece_out;
    size_t piece_out_len;
    size_t piece_out_cap;
    HaloSplitHit* split_hits;
    size_t split_hits_len;
    size_t split_hits_cap;
    bool oom;
} HaloThreadScratch;

typedef struct {
    const uint8_t* data_ptr;
    const void* offsets_ptr;
    const uint8_t* null_bitmap_ptr;
    int64_t array_offset;
    int64_t length;
    int32_t is_large;
} HaloArrowStringChunk;

/* -------------------------------------------------------------------------
 * Shared global read-only tables (defined in native_bpe_tables.c)
 * ------------------------------------------------------------------------- */

extern HALO_INTERNAL uint8_t g_halo_ascii_cc[256];
extern HALO_INTERNAL uint8_t g_halo_ucd_bmp[65536];
extern HALO_INTERNAL bool g_halo_ucd_ready;
extern HALO_INTERNAL HaloUcdRange* g_halo_ucd_supp;
extern HALO_INTERNAL uint32_t g_halo_ucd_supp_len;

/* ByteLevel UTF-8 <-> raw byte tables (initialized once). */
extern HALO_INTERNAL int16_t g_halo_b2u_inv[512];
extern HALO_INTERNAL bool g_halo_tables_inited;

/* -------------------------------------------------------------------------
 * Fast inline helpers shared across TUs
 * ------------------------------------------------------------------------- */

static inline uint64_t halo_hash_bytes64(const uint8_t* p, size_t len) {
    uint64_t h = 0xcbf29ce484222325ULL ^ (uint64_t)len;
    size_t i = 0;
    while (i + 8 <= len) {
        uint64_t v;
        memcpy(&v, p + i, 8);
        h ^= v;
        h *= 0x100000001b3ULL;
        i += 8;
    }
    while (i < len) {
        h ^= (uint64_t)p[i++];
        h *= 0x100000001b3ULL;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h;
}

static inline uint64_t halo_hash_pair64(uint64_t key) {
    key ^= key >> 33;
    key *= 0xff51afd7ed558ccdULL;
    key ^= key >> 33;
    key *= 0xc4ceb9fe1a85ec53ULL;
    key ^= key >> 33;
    return key;
}

static inline uint64_t halo_load_u64_fast(const uint8_t* p, size_t len, const uint8_t* buf_end) {
    if (HALO_LIKELY(p + 8 <= buf_end)) {
        uint64_t v;
        memcpy(&v, p, 8);
        return v & (~UINT64_C(0) >> ((8U - (unsigned)len) << 3));
    }
    uint64_t v = 0;
    for (size_t i = 0; i < len; ++i) {
        v |= ((uint64_t)p[i]) << (i << 3);
    }
    return v;
}

static inline bool halo_merge_find(const HaloMergeTable* t, int32_t left, int32_t right, uint32_t* out_rk, int32_t* out_mg) {
    if (HALO_UNLIKELY(t->cap == 0)) return false;
    uint64_t key = ((uint64_t)(uint32_t)left << 32) | (uint32_t)right;
    uint32_t idx = (uint32_t)halo_hash_pair64(key) & t->mask;
    for (;;) {
        const HaloMergeSlot* s = &t->slots[idx];
        if (s->key == key) {
            *out_rk = s->rank;
            *out_mg = s->merged;
            return true;
        }
        if (s->key == UINT64_MAX) return false;
        idx = (idx + 1U) & t->mask;
    }
}

static inline int32_t halo_bytes_find(const HaloBytesTable* t, const uint8_t* p, size_t len) {
    if (HALO_UNLIKELY(t->cap == 0)) return -1;
    uint64_t h = halo_hash_bytes64(p, len);
    uint32_t idx = (uint32_t)h & t->mask;
    for (;;) {
        const HaloBytesSlot* s = &t->slots[idx];
        if (s->id < 0) return -1;
        if (s->hash == h && s->len == (uint32_t)len && memcmp(t->arena + s->off, p, len) == 0) {
            return s->id;
        }
        idx = (idx + 1U) & t->mask;
    }
}

static inline int32_t halo_u32_find(const HaloU32Table* t, uint32_t cp) {
    if (HALO_UNLIKELY(t->cap == 0)) return -1;
    uint32_t idx = (uint32_t)((cp * 0x9e3779b1U) >> 1) & t->mask;
    for (;;) {
        const HaloU32Slot* s = &t->slots[idx];
        if (s->cp == cp) return s->id;
        if (s->cp == UINT32_MAX) return -1;
        idx = (idx + 1U) & t->mask;
    }
}

static inline uint8_t halo_ucd_lookup(int32_t cp) {
    if (HALO_LIKELY((uint32_t)cp < 65536U)) {
        return g_halo_ucd_bmp[(uint32_t)cp];
    }
    if (cp < 0 || cp > 0x10FFFF || g_halo_ucd_supp_len == 0) {
        return HALO_UC_FALLBACK;
    }
    uint32_t u = (uint32_t)cp;
    uint32_t lo = 0;
    uint32_t hi = g_halo_ucd_supp_len;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (g_halo_ucd_supp[mid].end <= u) {
            lo = mid + 1U;
        } else {
            hi = mid;
        }
    }
    if (lo < g_halo_ucd_supp_len && u >= g_halo_ucd_supp[lo].start && u < g_halo_ucd_supp[lo].end) {
        return g_halo_ucd_supp[lo].val;
    }
    return HALO_UC_OTHER;
}

static inline bool halo_tokbuf_reserve(HaloTokenBuf* b, size_t need_extra) {
    if (HALO_LIKELY(b->len + need_extra <= b->cap)) return true;
    extern HALO_INTERNAL bool halo_tokbuf_grow(HaloTokenBuf* b, size_t min_cap);
    return halo_tokbuf_grow(b, b->len + need_extra);
}

static inline void halo_tokbuf_push1(HaloTokenBuf* b, int32_t v) {
    if (HALO_LIKELY(b->len < b->cap)) {
        b->data[b->len++] = v;
        return;
    }
    if (halo_tokbuf_reserve(b, 1)) {
        b->data[b->len++] = v;
    }
}

static inline void halo_tokbuf_push2(HaloTokenBuf* b, int32_t v0, int32_t v1) {
    if (HALO_LIKELY(b->len + 2 <= b->cap)) {
        b->data[b->len] = v0;
        b->data[b->len + 1] = v1;
        b->len += 2;
        return;
    }
    if (halo_tokbuf_reserve(b, 2)) {
        b->data[b->len] = v0;
        b->data[b->len + 1] = v1;
        b->len += 2;
    }
}

static inline void halo_tokbuf_pushn(HaloTokenBuf* b, const int32_t* src, size_t n) {
    if (n == 0) return;
    if (HALO_UNLIKELY(!halo_tokbuf_reserve(b, n))) return;
    memcpy(b->data + b->len, src, n * sizeof(int32_t));
    b->len += n;
}

/* -------------------------------------------------------------------------
 * Cross-TU internal function declarations
 * ------------------------------------------------------------------------- */

/* TU 0: native_bpe_tables.c */
HALO_INTERNAL void* halo_bpe_alloc_buf(size_t nbytes, int32_t* out_used_mmap);
HALO_INTERNAL void halo_bpe_free_buf(void* ptr, size_t nbytes, int32_t used_mmap);
HALO_INTERNAL void halo_bpe_ensure_static_tables(void);
HALO_INTERNAL bool halo_bytes_table_init(HaloBytesTable* t, uint32_t expected_items, size_t arena_cap);
HALO_INTERNAL void halo_bytes_table_free(HaloBytesTable* t);
HALO_INTERNAL bool halo_bytes_table_insert(HaloBytesTable* t, const uint8_t* p, size_t len, int32_t id);
HALO_INTERNAL bool halo_merge_table_init(HaloMergeTable* t, uint32_t expected_items);
HALO_INTERNAL void halo_merge_table_free(HaloMergeTable* t);
HALO_INTERNAL bool halo_u32_table_init(HaloU32Table* t, uint32_t expected_items);
HALO_INTERNAL void halo_u32_table_free(HaloU32Table* t);
HALO_INTERNAL void halo_u32_table_insert(HaloU32Table* t, uint32_t cp, int32_t id);

typedef struct {
    const uint8_t* bytes;
    uint32_t len;
    int32_t token_id;
    uint8_t flags;
} HaloRawTrieEntry;

typedef struct {
    uint32_t length;
    int32_t token_id;
    uint8_t flags;
} HaloTrieMatch;

HALO_INTERNAL bool halo_trie_build(HaloPrefixTrie* trie, const HaloRawTrieEntry* entries, size_t count);
HALO_INTERNAL void halo_trie_free(HaloPrefixTrie* trie);
HALO_INTERNAL HaloTrieMatch halo_trie_longest_match(
    const HaloPrefixTrie* trie,
    const uint8_t* s,
    size_t rem,
    bool skip_special
);
HALO_INTERNAL bool halo_bytelevel_str_to_raw(const uint8_t* s, size_t len, uint8_t* out, size_t* out_len, size_t out_cap);

/* TU 2: native_bpe_merge.c */
HALO_INTERNAL bool halo_scratch_init(HaloThreadScratch* sc);
HALO_INTERNAL bool halo_scratch_init_tiny(HaloThreadScratch* sc);
HALO_INTERNAL bool halo_scratch_copy_warm(HaloThreadScratch* dst, const HaloThreadScratch* src);
HALO_INTERNAL void halo_scratch_reset(HaloThreadScratch* sc);
HALO_INTERNAL void halo_scratch_free(HaloThreadScratch* sc);
HALO_INTERNAL bool halo_tokbuf_init(HaloTokenBuf* b, size_t init_cap, bool allow_mmap);
HALO_INTERNAL bool halo_tokbuf_grow(HaloTokenBuf* b, size_t min_cap);
HALO_INTERNAL void halo_tokbuf_free(HaloTokenBuf* b);
HALO_INTERNAL HALO_NOINLINE void halo_run_bpe_merges(
    const HaloBpeModel* model,
    int32_t* syms,
    int32_t n,
    HaloThreadScratch* sc
);
HALO_INTERNAL HALO_NOINLINE void halo_encode_bytelevel_miss(
    const HaloBpeModel* model,
    const uint8_t* p,
    size_t len,
    uint64_t raw,
    uint32_t slot_idx,
    HaloThreadScratch* sc,
    HaloTokenBuf* dst
);
HALO_INTERNAL HALO_NOINLINE void halo_encode_bytelevel_long(
    const HaloBpeModel* model,
    const uint8_t* p,
    size_t len,
    HaloThreadScratch* sc,
    HaloTokenBuf* dst
);
HALO_INTERNAL HALO_NOINLINE void halo_encode_spiece_miss(
    const HaloBpeModel* model,
    const uint8_t* p,
    size_t len,
    bool is_ascii,
    uint64_t raw,
    uint32_t slot_idx,
    HaloThreadScratch* sc,
    HaloTokenBuf* dst
);
HALO_INTERNAL HALO_NOINLINE void halo_encode_spiece_long(
    const HaloBpeModel* model,
    const uint8_t* p,
    size_t len,
    bool is_ascii,
    HaloThreadScratch* sc,
    HaloTokenBuf* dst
);
HALO_INTERNAL HALO_NOINLINE void halo_encode_spiece_unsplit(
    const HaloBpeModel* model,
    const uint8_t* p,
    size_t len,
    HaloThreadScratch* sc,
    HaloTokenBuf* dst
);

/* TU 3: native_bpe_bytelevel.c */
HALO_INTERNAL void halo_tokenize_bytelevel_doc(
    const HaloBpeModel* model,
    const uint8_t* doc,
    size_t len,
    const uint8_t* buf_end,
    bool skip_special,
    HaloThreadScratch* sc,
    HaloTokenBuf* dst,
    bool* out_has_fb
);

/* TU 3b: native_bpe_unicode.c */
HALO_INTERNAL HALO_NOINLINE size_t halo_scan_unicode_bl_piece(
    const HaloBpeModel* model,
    const uint8_t* s,
    size_t pos,
    size_t len,
    bool* out_has_fb
);

/* TU 4: native_bpe_spiece.c */
HALO_INTERNAL void halo_tokenize_spiece_doc(
    const HaloBpeModel* model,
    const uint8_t* doc,
    size_t len,
    const uint8_t* buf_end,
    bool skip_special,
    HaloThreadScratch* sc,
    HaloTokenBuf* dst,
    bool* out_has_fb
);

/* Public C ABI exported across the shared library */
void halo_bpe_init_unicode_tables(
    const uint8_t* bmp_64k,
    const uint32_t* supp_starts,
    const uint32_t* supp_ends,
    const uint8_t* supp_vals,
    uint32_t supp_count
);
void* halo_bpe_load_json(const char* json_bytes, size_t json_len, int compile_threads);
void* halo_bpe_load_file(const char* path, int compile_threads);
void halo_bpe_free(void* model_ptr);
int32_t halo_bpe_get_mode(const void* model_ptr);
int32_t halo_bpe_get_vocab_size(const void* model_ptr);
int32_t halo_bpe_has_complex_added(const void* model_ptr);
int32_t halo_bpe_lookup_token(const void* model_ptr, const uint8_t* utf8_bytes, size_t len);
int64_t halo_bpe_encode_one(
    const void* model_ptr,
    const uint8_t* utf8_bytes,
    size_t len,
    int32_t split_special_tokens,
    int32_t* out_ids,
    int64_t out_cap
);

#endif /* HALO_NATIVE_BPE_INTERNAL_H */
