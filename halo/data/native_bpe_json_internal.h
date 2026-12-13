/* Shared internal helpers for tokenizer.json parsing and parallel vocab/merge workers. */

#ifndef HALO_NATIVE_BPE_JSON_INTERNAL_H
#define HALO_NATIVE_BPE_JSON_INTERNAL_H

#include "native_bpe_internal.h"

typedef struct {
    const char* cur;
    const char* end;
} JsonReader;

typedef struct {
    char* data;
    size_t len;
    size_t cap;
} StrBuf;

typedef struct {
    StrBuf regex;
    bool is_bytelevel_split;
    bool is_bytelevel_gpt2;
    bool is_null;
    bool is_space_split;
    bool is_metaspace_never;
    bool ok;
} PreTokInfo;

typedef struct {
    uint8_t* bytes;
    uint32_t len;
    int32_t id;
    uint8_t flags;
} OwnedAdded;

typedef struct {
    OwnedAdded* items;
    size_t len;
    size_t cap;
    bool has_complex;
} AddedVec;

typedef struct {
    StrBuf model_type;
    StrBuf unk_token;
    bool has_dropout;
    bool has_prefix_suffix;
    bool fuse_unk;
    bool byte_fallback;
    bool ignore_merges;
    const char* vocab_start;
    const char* vocab_end;
    const char* merges_start;
    const char* merges_end;
} ModelHeader;

static inline void strbuf_init(StrBuf* b, size_t init_cap) {
    b->cap = init_cap < 64 ? 64 : init_cap;
    b->data = (char*)malloc(b->cap);
    b->len = 0;
    if (b->data) b->data[0] = '\0';
}

static inline void strbuf_free(StrBuf* b) {
    free(b->data);
    b->data = NULL;
    b->len = 0;
    b->cap = 0;
}

static inline bool strbuf_reserve(StrBuf* b, size_t extra) {
    if (!b->data) return false;
    if (HALO_LIKELY(b->len + extra + 1 <= b->cap)) return true;
    size_t ncap = b->cap * 2U;
    while (ncap < b->len + extra + 1) ncap *= 2U;
    char* np = (char*)realloc(b->data, ncap);
    if (!np) return false;
    b->data = np;
    b->cap = ncap;
    return true;
}

static inline bool strbuf_push_bytes(StrBuf* b, const char* s, size_t n) {
    if (!strbuf_reserve(b, n)) return false;
    if (n > 0) memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
    return true;
}

static inline bool strbuf_push_ch(StrBuf* b, char c) {
    if (!strbuf_reserve(b, 1)) return false;
    b->data[b->len++] = c;
    b->data[b->len] = '\0';
    return true;
}

static inline bool strbuf_eq(const StrBuf* b, const char* lit) {
    size_t n = strlen(lit);
    return b->len == n && memcmp(b->data, lit, n) == 0;
}

static inline int jr_hex_digit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

#if defined(__SSE2__) && (defined(__GNUC__) || defined(__clang__))
typedef char HaloJsonBytes16 __attribute__((vector_size(16)));
#endif

static HALO_ALWAYS_INLINE void jr_skip_ws(JsonReader* r) {
    const char* p = r->cur;
    if (p < r->end && *p == '\n') {
        ++p;
#if defined(__SSE2__) && (defined(__GNUC__) || defined(__clang__))
        if (r->end - p >= 16) {
            HaloJsonBytes16 bytes;
            memcpy(&bytes, p, sizeof(bytes));
            unsigned spaces = (unsigned)__builtin_ia32_pmovmskb128((HaloJsonBytes16)(bytes == ' '));
            p += __builtin_ctz(~spaces);
        }
#endif
    }
    while (p < r->end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) ++p;
    r->cur = p;
}

static inline char jr_peek(JsonReader* r) {
    return (r->cur < r->end) ? *r->cur : '\0';
}

static inline bool jr_expect(JsonReader* r, char c) {
    jr_skip_ws(r);
    if (r->cur >= r->end || *r->cur != c) return false;
    ++r->cur;
    return true;
}

static inline int jr_after_item(JsonReader* r, char close_ch) {
    jr_skip_ws(r);
    char c = jr_peek(r);
    if (c == close_ch) {
        ++r->cur;
        return 0;
    }
    if (c == ',') {
        ++r->cur;
        jr_skip_ws(r);
        if (r->cur >= r->end || jr_peek(r) == close_ch) return -1;
        return 1;
    }
    return -1;
}

HALO_INTERNAL bool halo_jr_decode_escaped_str(
    JsonReader* r, const char* start, const char* p, const char** out_p, size_t* out_len, StrBuf* scratch
);

static inline bool jr_read_str_view(JsonReader* r, const char** out_p, size_t* out_len, StrBuf* scratch) {
    jr_skip_ws(r);
    if (r->cur >= r->end || *r->cur != '"') return false;
    ++r->cur;
    const char* start = r->cur;
    const char* p = start;
    const char* end = r->end;
#if defined(__SSE2__) && (defined(__GNUC__) || defined(__clang__))
    if (end - p >= 16) {
        HaloJsonBytes16 bytes;
        memcpy(&bytes, p, sizeof(bytes));
        HaloJsonBytes16 stop = (HaloJsonBytes16)((bytes == '"') | (bytes == '\\') | ((bytes & (char)0xe0) == 0));
        unsigned hits = (unsigned)__builtin_ia32_pmovmskb128(stop);
        p += hits ? __builtin_ctz(hits) : 16;
    }
#endif
    while (p < end && (unsigned char)*p >= 0x20 && *p != '"' && *p != '\\') ++p;
    if (HALO_LIKELY(p < end && *p == '"')) {
        *out_p = start;
        *out_len = (size_t)(p - start);
        r->cur = p + 1;
        return true;
    }
    if (p == end || *p != '\\') return false;
    return halo_jr_decode_escaped_str(r, start, p, out_p, out_len, scratch);
}

static inline bool jr_read_id(JsonReader* r, int32_t* out) {
    jr_skip_ws(r);
    const char* p = r->cur;
    if (p == r->end || *p < '0' || *p > '9') return false;
    if (*p == '0' && r->end - p > 1 && p[1] >= '0' && p[1] <= '9') return false;
    uint64_t v = 0;
    do {
        v = v * 10 + (unsigned)(*p++ - '0');
        if (v >= INT32_MAX) return false;
    } while (p < r->end && *p >= '0' && *p <= '9');
    r->cur = p;
    *out = (int32_t)v;
    return true;
}

typedef struct {
    uint32_t cp;
    int32_t id;
} CpIdRec;

typedef struct {
    const char* lo;
    const char* hi;
    bool last;
    const char* unk_ptr;
    size_t unk_len;
    bool is_spiece;
    bool ignore_merges;

    TableRows recs;
    TableRows raw_recs;

    CpIdRec* cp_recs;
    size_t cp_len;
    size_t cp_cap;

    AddedVec guards;
    int32_t b2id[256];
    int32_t a2id[128];
    int32_t bf2id[256];
    int32_t local_unk_id;
    int32_t max_id;
    int32_t first_id;
    bool unordered_ids;
    bool spiece_ascii_ok;
    bool has_guard_nl;
    bool has_guard_space;
    bool ok;
} VocabChunk;

typedef struct {
    const char* lo;
    const char* hi;
    bool last;
    const HaloBytesTable* vocab;
    TableRows recs;
    int32_t max_merged_id;
    bool ok;
} MergeChunk;

static inline void halo_free_rows(TableRows* rows) {
    free(rows->arena);
    for (int i = 0; i < BIN_COUNT; ++i) free(rows->bins[i].items);
}

HALO_INTERNAL void* halo_parse_vocab_worker(void* arg);
HALO_INTERNAL void* halo_parse_merges_worker(void* arg);

HALO_INTERNAL bool halo_jr_parse_sections(
    const char* json_bytes, size_t json_len, int* out_norm, PreTokInfo* pinfo, AddedVec* added, ModelHeader* mh
);
HALO_INTERNAL void halo_added_vec_free(AddedVec* v);
HALO_INTERNAL bool halo_added_vec_push(AddedVec* v, const char* s, size_t n, int32_t id, uint8_t flags);

#endif /* HALO_NATIVE_BPE_JSON_INTERNAL_H */
