/* Shared internals of the C11 tokenizer and sequence packer. */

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

/* Portable 128/256-bit SIMD byte-mask helpers.
 * x86-64: SSE2 pmovmskb (128) and AVX2 vpmovmskb (256), unchanged codegen.
 * ARM64 / ARMv7 NEON: the same GCC/Clang vector-extension kernels, with the
 * movemask emulated bit-for-bit by halo_neon_movemask_u8(). Define
 * HALO_NO_NEON to force the scalar fallbacks on ARM. */
#if defined(__SSE2__) && (defined(__GNUC__) || defined(__clang__))
#define HALO_SIMD128 1
#define HALO_MOVEMASK16(v) ((uint32_t)__builtin_ia32_pmovmskb128((char __attribute__((vector_size(16))))(v)))
#elif (defined(__ARM_NEON) || defined(__aarch64__)) && (defined(__GNUC__) || defined(__clang__)) && \
    !defined(HALO_NO_NEON)
#include <arm_neon.h>
#define HALO_NEON 1
#define HALO_SIMD128 1
#define HALO_SIMD256 1

/* Bit i of the result is the most significant bit of byte i: an exact
 * equivalent of x86 _mm_movemask_epi8 / pmovmskb for any input bytes. */
static HALO_ALWAYS_INLINE uint32_t halo_neon_movemask_u8(uint8x16_t v) {
    static const int8_t shift[16] = {0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7};
    uint8x16_t bits = vshlq_u8(vshrq_n_u8(v, 7), vld1q_s8(shift));
#if defined(__aarch64__)
    return (uint32_t)vaddv_u8(vget_low_u8(bits)) | ((uint32_t)vaddv_u8(vget_high_u8(bits)) << 8);
#else
    uint8x8_t s = vpadd_u8(vget_low_u8(bits), vget_high_u8(bits));
    s = vpadd_u8(s, s);
    s = vpadd_u8(s, s);
    return (uint32_t)vget_lane_u8(s, 0) | ((uint32_t)vget_lane_u8(s, 1) << 8);
#endif
}

typedef uint8_t halo_neon_v16u8 __attribute__((vector_size(16)));
typedef uint8_t halo_neon_v32u8 __attribute__((vector_size(32)));

static HALO_ALWAYS_INLINE uint32_t halo_neon_movemask16(halo_neon_v16u8 v) {
    uint8x16_t q;
    memcpy(&q, &v, sizeof(q));
    return halo_neon_movemask_u8(q);
}

/* A 32-byte GCC vector lowers to two q-registers on NEON. */
static HALO_ALWAYS_INLINE uint32_t halo_neon_movemask32(halo_neon_v32u8 v) {
    uint8x16_t lo, hi;
    memcpy(&lo, &v, sizeof(lo));
    memcpy(&hi, (const uint8_t*)&v + 16, sizeof(hi));
    return halo_neon_movemask_u8(lo) | (halo_neon_movemask_u8(hi) << 16);
}
#define HALO_MOVEMASK16(v) halo_neon_movemask16((halo_neon_v16u8)(v))
#define HALO_MOVEMASK32(v) halo_neon_movemask32((halo_neon_v32u8)(v))
#endif

#if defined(__AVX2__)
#define HALO_SIMD256 1
#define HALO_MOVEMASK32(v) ((uint32_t)__builtin_ia32_pmovmskb256((char __attribute__((vector_size(32))))(v)))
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

/* Per-worker caches for short (1..8), medium (9..16) and longer pieces. */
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

/* A packed slot has a 20-bit quotient, 6-bit probe distance, 19-bit
 * rank and 18-bit token ID. The top bit terminates a probe chain.
 * Distance 63 is reserved for empty slots. */
enum {
    HALO_PAIR_STRIPE = 4096, HALO_MAX_PROBE = 63,
    HALO_PAIR_ID_BITS = 18, HALO_PAIR_RANK_BITS = 19,
    HALO_PAIR_ID_LIMIT = 1U << HALO_PAIR_ID_BITS,
    HALO_PAIR_PAYLOAD_BITS = HALO_PAIR_ID_BITS + HALO_PAIR_RANK_BITS,
    HALO_PAIR_DISTANCE_SHIFT = HALO_PAIR_PAYLOAD_BITS + 20,
    HALO_VOCAB_FILTER_BYTES = 1U << 17
};

typedef struct {
    HaloMergeSlot* slots;
    uint64_t* packed;
    uint32_t mask;
    uint32_t cap;
    uint32_t size;
} HaloMergeTable;

typedef struct {
    uint64_t tag;    /* exact for 0..7 bytes; longer keys include length */
    uint32_t off;    /* arena offset for longer keys */
    int32_t id;
} HaloBytesSlot;

typedef struct {
    HaloBytesSlot* slots;
    uint8_t* arena;
    uint32_t mask;
    uint32_t cap;
    uint32_t arena_len;
    uint32_t arena_cap;
    uint8_t* present; /* Optional negative filter for raw-vocabulary probes. */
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
    uint64_t left, right;
    int32_t id;
} HaloCut;

typedef struct HaloPool HaloPool;

typedef struct {
    int mode;
    int normalizer;
    bool byte_fallback;
    bool fuse_unk;
    bool ignore_merges;
    bool raw_miss_no_single;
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
    HaloCut* cuts;
    HaloPool* pool;
} HaloBpeModel;

/* -------------------------------------------------------------------------
 * Ephemeral per-call thread scratch + fast TokenWriter
 * ------------------------------------------------------------------------- */

typedef struct __attribute__((aligned(16))) {
    uint64_t tag;        /* exact zero-padded 1..8 byte key */
    uint32_t val_or_off; /* mode 1/2: tok0; mode 3: offset in val_arena */
    uint32_t meta;       /* [31:28]=len(1..8, 0=empty) | [27:24]=mode(1,2,3) | [23:0]=tok1 or n_out */
} HaloInlineSlot;

/* Keep the 32-byte stride, but require only the alignment calloc guarantees. */
typedef struct {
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

enum { HALO_BORROWED = -1, HALO_HUGE_PAGE = 2U << 20 };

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

/* Keep the memo an exact power of two. Only displaced probes need to wrap.
 * HALO_WORD_BITS sizes the shared word memo: 21 (default, "datacenter") is
 * a 64 MB cell array; 16 ("compact", -DHALO_WORD_BITS=16) is 2 MB for
 * memory-constrained hosts. The memo is a pure cache: token IDs are
 * bit-identical for every size. All translation units must agree. */
#ifndef HALO_WORD_BITS
#define HALO_WORD_BITS 21
#endif
#if HALO_WORD_BITS < 10 || HALO_WORD_BITS > 24
#error "HALO_WORD_BITS must be in [10, 24]"
#endif
enum {
    WORD_BITS = HALO_WORD_BITS,
    WORD_CAP = 1U << WORD_BITS,
    WORD_PROBES = 15,
    WORD_BATCH = 128,
    WORD_OV_CAP = (1U << 20) - 16,
    WORD_OV_TAG = 0x40U
};
typedef struct {
    uint64_t k0, k1;
    int32_t ids[3];
    uint32_t meta;  /* 0 = empty, UINT32_MAX = writing, else ((code | OV_TAG?) << 8) | ID count */
} WordRecord;

typedef struct {
    WordRecord cells[WORD_CAP];
    int32_t ov_ids[WORD_OV_CAP];
    uint32_t ov_used;
} HaloMemo;
_Static_assert(offsetof(HaloMemo, cells) == 0, "cells must lead HaloMemo");

typedef struct {
    HaloMemo* words;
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
    /* Eight packed slots fit in a cache line. For a fixed left ID, keep
     * groups of eight right IDs together, permuting the group number by
     * 17 and the slot within it by XOR. The tag supplies the left ID and
     * high two right bits. Undoing the XOR leaves the low 3 bits and
     * 17 * group mod 2^13; odd 17 is invertible, so the key is exact. */
    uint32_t left = (uint32_t)(key >> 32), right = (uint32_t)key;
    uint32_t grouped = right + ((right >> 3) << 7);
    uint32_t home = (left * UINT32_C(0x9e3779b1)) ^ grouped;
    uint32_t tag = (left << 2) | (right >> 16);
    return ((uint64_t)tag << 44) | home;
}

static inline uint64_t halo_pair_tag(uint64_t hash) {
    return (hash >> 44) << HALO_PAIR_PAYLOAD_BITS;
}

/* Break up contiguous runs of related IDs on collision. An odd step
 * permutes each power-of-two stripe. The probe count still identifies
 * the home slot, and no two builders touch the same stripe. */
static inline uint32_t halo_next_pair_slot(uint32_t idx) {
    return (idx & ~(HALO_PAIR_STRIPE - 1U)) | ((idx + 3U) & (HALO_PAIR_STRIPE - 1U));
}

static inline bool halo_advance_pair(uint32_t* idx, uint64_t* tag) {
    *tag += UINT64_C(1) << HALO_PAIR_DISTANCE_SHIFT;
    *idx = halo_next_pair_slot(*idx);
    return (*tag >> HALO_PAIR_DISTANCE_SHIFT) < HALO_MAX_PROBE;
}

/* XOR cancels the quotient and displacement on an exact hit. Shift out
 * the chain terminator: all mismatches then sort above all (rank, ID)
 * payloads, including a hit at maximum rank and maximum token ID. */
#define HALO_PAIR_LIMIT (UINT64_C(2) << HALO_PAIR_PAYLOAD_BITS)

static inline bool halo_pair_matches(uint64_t score) {
    return score < HALO_PAIR_LIMIT;
}

static inline int32_t halo_pair_id(uint64_t score) {
    return (int32_t)((score >> 1) & (HALO_PAIR_ID_LIMIT - 1));
}

/* The loader uses packed slots only when every model ID fits in 18 bits.
 * Merging two model symbols therefore preserves this bound inductively. */
static HALO_ALWAYS_INLINE uint64_t halo_packed_score_hashed(const HaloMergeTable* t, uint32_t idx, uint64_t tag) {
    for (;;) {
        uint64_t diff = t->packed[idx] ^ tag;
        /* Negative = terminal slot; non-negative and < 2^37 = match. */
        if (HALO_LIKELY((int64_t)diff < (INT64_C(1) << HALO_PAIR_PAYLOAD_BITS))) return diff << 1;
        if (!halo_advance_pair(&idx, &tag)) return UINT64_MAX;
    }
}

static HALO_ALWAYS_INLINE uint64_t halo_packed_score(const HaloMergeTable* t, uint32_t left, uint32_t right) {
    uint64_t hash = halo_hash_pair64(((uint64_t)left << 32) | right);
    return halo_packed_score_hashed(t, (uint32_t)hash & t->mask, halo_pair_tag(hash));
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

/* A miss always writes UINT32_MAX; merged ID is only valid on a hit. */
static inline bool halo_merge_find(const HaloMergeTable* t, int32_t left, int32_t right, uint32_t* out_rk, int32_t* out_mg) {
    if (HALO_LIKELY(t->packed != NULL)) {
        if (HALO_UNLIKELY(((uint32_t)left | (uint32_t)right) >= HALO_PAIR_ID_LIMIT)) goto miss;
        uint64_t score = halo_packed_score(t, left, right);
        if (!halo_pair_matches(score)) goto miss;
        *out_rk = (uint32_t)(score >> (HALO_PAIR_ID_BITS + 1));
        *out_mg = halo_pair_id(score);
        return true;
    }
    if (HALO_UNLIKELY(!t->cap)) goto miss;
    uint64_t key = ((uint64_t)(uint32_t)left << 32) | (uint32_t)right;
    uint32_t idx = (uint32_t)halo_hash_pair64(key) & t->mask;
    for (;;) {
        const HaloMergeSlot* s = &t->slots[idx];
        if (s->key == key) {
            *out_rk = s->rank;
            *out_mg = s->merged;
            return true;
        }
        if (s->key == UINT64_MAX) break;
        idx = (idx + 1U) & t->mask;
    }
miss:
    *out_rk = UINT32_MAX;
    return false;
}

/* Keep short strings inline. Their top byte is the length; for larger
 * strings set bit 63 and store a fingerprint and the full 32-bit length.
 * This leaves each probe in one cache line, with no arena load for a
 * short hit. A fingerprint match alone never identifies a long key. */
static inline uint64_t halo_vocab_long_tag(const uint8_t* p, size_t len) {
    uint64_t h;
    memcpy(&h, p, 8);
    for (size_t i = 8; i + 8 < len; i += 8) {
        uint64_t x;
        memcpy(&x, p + i, 8);
        h = h * UINT64_C(0x9e3779b185ebca87) ^ x;
    }
    uint64_t tail;
    memcpy(&tail, p + len - 8, 8);
    h = (h * UINT64_C(0x9e3779b185ebca87) ^ tail) * UINT64_C(0xd6e8feb86659fd93);
    return (UINT64_C(1) << 63) | (h & UINT64_C(0xffffffff00000000)) | len;
}

static HALO_ALWAYS_INLINE uint64_t halo_vocab_tag(const uint8_t* p, size_t len) {
    if (len >= 8) return halo_vocab_long_tag(p, len);
    uint64_t key = 0;
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    if (len >= 4) {
        uint32_t lo, hi;
        memcpy(&lo, p, 4);
        memcpy(&hi, p + len - 4, 4);
        key = lo | ((uint64_t)hi << ((len - 4) * 8));
    } else if (len) {
        key = p[0] | ((uint64_t)p[len / 2] << ((len / 2) * 8)) |
              ((uint64_t)p[len - 1] << ((len - 1) * 8));
    }
#else
    for (size_t i = 0; i < len; ++i) key |= (uint64_t)p[i] << (8 * i);
#endif
    return key | ((uint64_t)len << 56);
}

static HALO_ALWAYS_INLINE uint32_t halo_vocab_index(uint64_t tag) {
    tag ^= tag >> 29;
    return (uint32_t)((tag * UINT64_C(0x9e3779b185ebca87)) >> 32);
}

static inline uint8_t halo_vocab_bit(uint32_t hash) {
    return (uint8_t)(1U << ((hash / HALO_VOCAB_FILTER_BYTES) & 7));
}

static inline void halo_note_vocab(HaloBytesTable* t, uint32_t hash) {
    if (t->present) t->present[hash % HALO_VOCAB_FILTER_BYTES] |= halo_vocab_bit(hash);
}

static HALO_ALWAYS_INLINE bool halo_vocab_matches(const HaloBytesTable* t, const HaloBytesSlot* s,
                                                  uint64_t tag, const uint8_t* p) {
    return s->tag == tag && (!(tag >> 63) || !memcmp(t->arena + s->off, p, (uint32_t)tag));
}

static inline int32_t halo_bytes_find(const HaloBytesTable* t, const uint8_t* p, size_t len) {
    if (HALO_UNLIKELY(t->cap == 0 || len > UINT32_MAX)) return -1;
    uint64_t tag = halo_vocab_tag(p, len);
    uint32_t hash = halo_vocab_index(tag);
    if (t->present && !(t->present[hash % HALO_VOCAB_FILTER_BYTES] & halo_vocab_bit(hash))) return -1;
    uint32_t idx = hash & t->mask;
    for (;;) {
        const HaloBytesSlot* s = &t->slots[idx];
        if (s->id < 0) return -1;
        if (halo_vocab_matches(t, s, tag, p)) return s->id;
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

/* Bucket by a fixed slice of the hash while parsing, before final capacity
 * is known. Each bin owns every 32nd stripe of 4096 open-addressed slots. */
enum { BIN_COUNT = 32, STRIPE_SIZE = HALO_PAIR_STRIPE };
/* The filter byte index preserves the bin, so only one worker sets its bits. */
_Static_assert(HALO_VOCAB_FILTER_BYTES % (BIN_COUNT * STRIPE_SIZE) == 0, "shared filter stripe");
typedef struct {
    void* items;
    size_t len, cap;
} RecordBin;

typedef struct {
    RecordBin bins[BIN_COUNT];
    size_t count;
    size_t initial;
    uint32_t base;  /* arena offset or merge rank */
    uint8_t* arena;
    size_t arena_len, arena_cap;
} TableRows;

enum { HALO_BUILD_THREADS = 32 };
/* The builders copy their own arena chunks while filling disjoint stripes.
 * Defer probes crossing a stripe or needing an exact duplicate check until
 * after the join. Both passes retain JSON order within each bin. */
typedef struct {
    HaloBytesTable* bytes;
    HaloMergeTable* pairs;
    TableRows* rows[HALO_BUILD_THREADS];
    HaloBpeModel* cut_model;
    bool spiece, raw;
} TableBuild;

/* TU 0: native_bpe_tables.c & native_bpe_pool.c */
HALO_INTERNAL HaloPool* halo_pool_create(int n);
HALO_INTERNAL void halo_pool_free(HaloPool* pool);
HALO_INTERNAL void halo_run_workers(HaloPool* pool, int n, void* (*work)(void*), void* chunks, size_t stride);
HALO_INTERNAL bool halo_build_tables(HaloPool* pool, TableBuild* tables, int table_count, int n);
HALO_INTERNAL void* halo_bpe_alloc_buf(size_t nbytes, int32_t* out_used_mmap);
HALO_INTERNAL void* halo_alloc_aligned(size_t bytes, int32_t* mapped);
HALO_INTERNAL void halo_bpe_free_buf(void* ptr, size_t nbytes, int32_t used_mmap);
HALO_INTERNAL void halo_bpe_ensure_static_tables(void);
HALO_INTERNAL bool halo_bytes_table_init(HaloBytesTable* t, uint32_t expected_items, size_t arena_cap);
HALO_INTERNAL void halo_bytes_table_free(HaloBytesTable* t);
HALO_INTERNAL bool halo_bytes_table_insert(HaloBytesTable* t, const uint8_t* p, size_t len, int32_t id);
HALO_INTERNAL bool halo_merge_table_init(HaloMergeTable* t, uint32_t expected_items, bool pack);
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

/* Thread scratch, token buffers, rank-ordered merges and piece caches. */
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
HALO_INTERNAL HALO_NOINLINE void halo_run_bpe_merges_slow(
    const HaloBpeModel* model,
    int32_t* syms,
    int32_t n,
    HaloThreadScratch* sc
);
HALO_INTERNAL size_t halo_populate_spiece_symbols(
    const HaloBpeModel* model,
    const uint8_t* p,
    size_t len,
    bool is_ascii,
    HaloThreadScratch* sc
);
HALO_INTERNAL bool halo_ensure_sym_cap(HaloThreadScratch* sc, size_t need);
HALO_INTERNAL bool halo_ensure_piece_out_cap(HaloThreadScratch* sc, size_t need);
HALO_INTERNAL bool halo_arena_append_val(HaloThreadScratch* sc, const int32_t* vals, size_t n, uint32_t* out_off);
HALO_INTERNAL bool halo_arena_append_key(HaloThreadScratch* sc, const uint8_t* p, size_t n, uint32_t* out_off);
HALO_INTERNAL void halo_store_inline_and_emit(
    HaloInlineSlot* slot,
    uint64_t raw,
    size_t len,
    HaloThreadScratch* sc,
    HaloTokenBuf* dst
);
HALO_INTERNAL void halo_store_fast16_and_emit(
    HaloFast16Slot* slot,
    uint64_t k0,
    uint64_t k1,
    size_t len,
    HaloThreadScratch* sc,
    HaloTokenBuf* dst
);
static inline uint64_t halo_load_tail_u64(const uint8_t* p, size_t len) {
    uint64_t v = 0;
    memcpy(&v, p, len);
    return v;
}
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

typedef struct {
    uint64_t key[2];
    uint32_t home_offset;
    uint32_t code;  /* (byte length << 1) | SentencePiece ASCII conversion */
} WordProbe;

enum { WORD_RECORD_BITS = 5 };
_Static_assert(sizeof(WordRecord) == (1U << WORD_RECORD_BITS), "memo record stride");
enum { WORD_COPY_IDS = 4, WORD_SLACK = WORD_COPY_IDS - 1 };
_Static_assert(sizeof(WordRecord) - offsetof(WordRecord, ids) == WORD_COPY_IDS * sizeof(int32_t),
               "memo payload must occupy one 16-byte lane");
_Static_assert(WORD_BITS + WORD_RECORD_BITS <= 32, "memo offset overflow");

static HALO_ALWAYS_INLINE WordRecord* halo_word_home(HaloMemo* words, const WordProbe* q) {
    return (WordRecord*)((uint8_t*)words + q->home_offset);
}

typedef struct {
    unsigned count;
    WordProbe probes[WORD_BATCH];
} WordBatch;

HALO_INTERNAL int32_t* halo_drain_words(
    const HaloBpeModel* model, WordBatch* batch, bool spiece, HaloThreadScratch* sc, int32_t* out
);

/* The scanner proves 16 readable bytes. Mask away bytes past the piece,
 * but retain its length: an embedded NUL is data. Issue the home lookup
 * now and carry its byte displacement to the in-order drain. */
static HALO_ALWAYS_INLINE WordProbe halo_probe_piece(HaloMemo* words, const uint8_t* p, size_t n, bool ascii) {
    static const uint8_t mask[32] = {
        255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255
    };
    uint64_t k0, k1, h;
#if defined(__AVX2__) && (defined(__clang__) || __GNUC__ >= 12)
    typedef uint64_t Lane64 __attribute__((vector_size(16)));
    typedef uint32_t Lane32 __attribute__((vector_size(16)));
    Lane64 key, keep;
    memcpy(&key, p, sizeof(key));
    memcpy(&keep, mask + 16 - n, sizeof(keep));
    key &= keep;
    /* Reversing four 32-bit lanes folds the rotated high half into the
     * low half with one shuffle. The unmodified key checks every hit. */
    Lane64 reversed = (Lane64)__builtin_shufflevector((Lane32)key, (Lane32)key, 3, 2, 1, 0);
    h = (key ^ reversed)[0];
    k0 = key[0];
    k1 = key[1];
#else
    uint64_t m0, m1;
    memcpy(&k0, p, 8);
    memcpy(&k1, p + 8, 8);
    memcpy(&m0, mask + 16 - n, 8);
    memcpy(&m1, mask + 24 - n, 8);
    k0 &= m0;
    k1 &= m1;
    h = k0 ^ ((k1 << 32) | (k1 >> 32));
#endif
    /* The top WORD_BITS select the record. Prefetch a byte within it
     * directly from the product, without waiting for the alignment mask. */
    uint64_t hash = h * UINT64_C(0x9e3779b97f4a7c15);
    uint32_t offset = (uint32_t)(hash >> (64 - WORD_BITS - WORD_RECORD_BITS));
    __builtin_prefetch((const uint8_t*)words + offset);
    offset &= ~(uint32_t)(sizeof(WordRecord) - 1);
    return (WordProbe){{k0, k1}, offset, (uint32_t)(n << 1) | ascii};
}

static HALO_ALWAYS_INLINE int32_t* halo_queue_word(
    const HaloBpeModel* model, WordBatch* batch, const uint8_t* p, size_t n, bool spiece, bool ascii,
    HaloThreadScratch* sc, int32_t* out
) {
    batch->probes[batch->count++] = halo_probe_piece(sc->words, p, n, ascii);
    if (HALO_UNLIKELY(batch->count == WORD_BATCH)) return halo_drain_words(model, batch, spiece, sc, out);
    return out;
}

#if defined(HALO_SIMD256)
/* At most 63 boundaries in a tile. Reserve the whole tile once, then
 * consume its set bits in order. Leave long pieces to the scalar scanner. */
static HALO_ALWAYS_INLINE int32_t* halo_queue_tile(
    const HaloBpeModel* model, WordBatch* batch, const uint8_t* s, size_t* pos, uint64_t splits,
    bool spiece, HaloThreadScratch* sc, int32_t* out
) {
    if (batch->count > WORD_BATCH - 64) {
        out = halo_drain_words(model, batch, spiece, sc, out);
        if (!out) return NULL;
    }
    HaloMemo* words = sc->words;
    WordProbe* q = batch->probes + batch->count;
    const size_t base = *pos;
    size_t cursor = base;
    do {
        size_t end = base + __builtin_ctzll(splits);
        if (end - cursor > 16) break;
        *q++ = halo_probe_piece(words, s + cursor, end - cursor, spiece);
        cursor = end;
        splits &= splits - 1;
    } while (splits);
    *pos = cursor;
    batch->count = (unsigned)(q - batch->probes);
    return out;
}
#endif

/* TU 3: native_bpe_bytelevel.c & native_bpe_bytelevel_legacy.c */
static inline size_t halo_match_contraction_ci(const uint8_t* s, size_t pos, size_t len) {
    if (pos + 1 >= len || s[pos] != '\'') return 0;
    uint8_t c1 = s[pos + 1] | 0x20U;
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (pos + 2 < len) {
        uint8_t c2 = s[pos + 2] | 0x20U;
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
    }
    return 0;
}

HALO_INTERNAL size_t halo_scan_bl_o200k_scalar(
    const HaloBpeModel* model,
    const uint8_t* s,
    size_t pos,
    size_t len,
    bool has_contraction,
    size_t max_digits,
    bool* out_has_fb
);
HALO_INTERNAL int32_t* halo_emit_bl_hot(
    const HaloBpeModel* model,
    const uint8_t* p,
    size_t plen,
    const uint8_t* buf_end,
    const int32_t* restrict b2id,
    const HaloInlineSlot* restrict cache,
    const HaloFast16Slot* restrict f16_cache,
    HaloThreadScratch* sc,
    HaloTokenBuf* dst,
    int32_t* out_p
);
HALO_INTERNAL void halo_tokenize_bl_qwen_cl100k(
    const HaloBpeModel* model,
    const uint8_t* s,
    size_t len,
    const uint8_t* buf_end,
    size_t max_digits,
    HaloThreadScratch* sc,
    HaloTokenBuf* dst,
    bool* out_has_fb
);
HALO_INTERNAL void halo_tokenize_bl_gpt2(
    const HaloBpeModel* model,
    const uint8_t* s,
    size_t len,
    const uint8_t* buf_end,
    HaloThreadScratch* sc,
    HaloTokenBuf* dst,
    bool* out_has_fb
);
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

/* TU 4: native_bpe_spiece.c, native_bpe_spiece_scalar.c & native_bpe_spiece_slow.c */
HALO_INTERNAL int32_t* halo_spiece_scan_scalar_step(
    const HaloBpeModel* model,
    const uint8_t* s,
    size_t len,
    size_t* pos_io,
    const uint8_t* buf_end,
    bool ascii_subsplit,
    WordBatch* batch,
    HaloThreadScratch* sc,
    HaloTokenBuf* dst,
    int32_t* out_p
);
HALO_INTERNAL HALO_NOINLINE int32_t* halo_emit_sp_piece_fallback(
    const HaloBpeModel* model,
    const uint8_t* p,
    size_t plen,
    bool is_ascii,
    const uint8_t* buf_end,
    WordBatch* batch,
    HaloThreadScratch* sc,
    HaloTokenBuf* dst,
    int32_t* out_p
);
HALO_INTERNAL void halo_tokenize_spiece_segment(
    const HaloBpeModel* model,
    const uint8_t* s,
    size_t len,
    const uint8_t* buf_end,
    bool ascii_subsplit,
    HaloThreadScratch* sc,
    HaloTokenBuf* dst
);
HALO_INTERNAL void halo_tokenize_spiece_doc_guarded(
    const HaloBpeModel* model,
    const uint8_t* doc,
    size_t len,
    const uint8_t* buf_end,
    bool skip_special,
    bool ascii_subsplit,
    HaloThreadScratch* sc,
    HaloTokenBuf* dst
);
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

/* TU 5: native_bpe_driver.c & native_bpe_pack.c */
static inline bool halo_arrow_is_valid(const uint8_t* bitmap, int64_t idx) {
    if (!bitmap) return true;
    return ((bitmap[idx >> 3] >> (idx & 7)) & 1U) != 0;
}

static inline void halo_read_arrow_str_bounds(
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

static inline void halo_tokenize_one_doc(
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

static inline bool halo_supports_shared_memo(const HaloBpeModel* m) {
    return m->mode == HALO_MODE_BYTELEVEL_O200K || m->mode == HALO_MODE_BYTELEVEL_TEKKEN ||
           m->mode == HALO_MODE_SPIECE_ASCII || m->mode == HALO_MODE_SPIECE_FULL;
}

static inline void halo_locate_chunk(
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

HALO_INTERNAL HaloMemo* halo_alloc_shared_memo(
    const HaloBpeModel* m, int threads, int32_t* out_mapped, size_t* out_bytes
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
int32_t halo_bpe_verify_batch(
    const HaloBpeModel* model,
    const uint8_t* text,
    const int32_t* offsets,
    int32_t n_added,
    const int32_t* added_ids,
    const uint8_t* special,
    int32_t n_probes,
    const int32_t* id_offsets,
    const int32_t* ids,
    int32_t split_special
);

#endif /* HALO_NATIVE_BPE_INTERNAL_H */
