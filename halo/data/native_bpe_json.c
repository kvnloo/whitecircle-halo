/* Parse tokenizer.json and validate the model before exposing it to the encoder. */

#include "native_bpe_internal.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

/* Known exact pre-tokenizer regex strings matching HF tokenizers. */
static const char kPatternO200K[] =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    "|\\p{N}{1,3}"
    "| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*"
    "|\\s*[\\r\\n]+"
    "|\\s+(?!\\S)"
    "|\\s+";

static const char kPatternTekken[] =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*"
    "|\\p{N}"
    "| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*"
    "|\\s*[\\r\\n]+"
    "|\\s+(?!\\S)"
    "|\\s+";

static const char kPatternQwen2[] =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    "|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+"
    "|\\p{N}"
    "| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*"
    "|\\s*[\\r\\n]+"
    "|\\s+(?!\\S)"
    "|\\s+";

static const char kPatternCl100K[] =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    "|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+"
    "|\\p{N}{1,3}"
    "| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*"
    "|\\s*[\\r\\n]+"
    "|\\s+(?!\\S)"
    "|\\s+";

static const char kPatternGpt2[] =
    "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+";

static const uint8_t kSpieceSpace[3] = {0xE2, 0x96, 0x81}; /* U+2581 */

/* -------------------------------------------------------------------------
 * Lightweight RFC-8259 FastJsonReader
 * ------------------------------------------------------------------------- */

typedef struct {
    const char* cur;
    const char* end;
} JsonReader;

typedef struct {
    char* data;
    size_t len;
    size_t cap;
} StrBuf;

static void strbuf_init(StrBuf* b, size_t init_cap) {
    b->cap = init_cap < 64 ? 64 : init_cap;
    b->data = (char*)malloc(b->cap);
    b->len = 0;
    if (b->data) b->data[0] = '\0';
}

static void strbuf_free(StrBuf* b) {
    free(b->data);
    b->data = NULL;
    b->len = 0;
    b->cap = 0;
}

static bool strbuf_reserve(StrBuf* b, size_t extra) {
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

static bool strbuf_push_bytes(StrBuf* b, const char* s, size_t n) {
    if (!strbuf_reserve(b, n)) return false;
    if (n > 0) memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
    return true;
}

static bool strbuf_push_ch(StrBuf* b, char c) {
    if (!strbuf_reserve(b, 1)) return false;
    b->data[b->len++] = c;
    b->data[b->len] = '\0';
    return true;
}

static bool strbuf_eq(const StrBuf* b, const char* lit) {
    size_t n = strlen(lit);
    return b->len == n && memcmp(b->data, lit, n) == 0;
}

static inline int hex_digit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

#if defined(__SSE2__) && (defined(__GNUC__) || defined(__clang__))
typedef char Bytes16 __attribute__((vector_size(16)));
#endif

static HALO_ALWAYS_INLINE void jr_skip_ws(JsonReader* r) {
    const char* p = r->cur;
    if (p < r->end && *p == '\n') {
        ++p;
#if defined(__SSE2__) && (defined(__GNUC__) || defined(__clang__))
        if (r->end - p >= 16) {
            Bytes16 bytes;
            memcpy(&bytes, p, sizeof(bytes));
            unsigned spaces = (unsigned)__builtin_ia32_pmovmskb128((Bytes16)(bytes == ' '));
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

/* After one JSON object member or array element, require either ',' followed by another element
 * (not close_ch) or close_ch. Returns 1 to continue, 0 on close_ch, -1 on syntax error. */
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

static bool append_utf8_cp(StrBuf* b, uint32_t cp) {
    char tmp[4];
    size_t n = 0;
    if (cp < 0x80U) {
        tmp[0] = (char)cp;
        n = 1;
    } else if (cp < 0x800U) {
        tmp[0] = (char)(0xC0U | (cp >> 6));
        tmp[1] = (char)(0x80U | (cp & 0x3FU));
        n = 2;
    } else if (cp < 0x10000U) {
        tmp[0] = (char)(0xE0U | (cp >> 12));
        tmp[1] = (char)(0x80U | ((cp >> 6) & 0x3FU));
        tmp[2] = (char)(0x80U | (cp & 0x3FU));
        n = 3;
    } else if (cp <= 0x10FFFFU) {
        tmp[0] = (char)(0xF0U | (cp >> 18));
        tmp[1] = (char)(0x80U | ((cp >> 12) & 0x3FU));
        tmp[2] = (char)(0x80U | ((cp >> 6) & 0x3FU));
        tmp[3] = (char)(0x80U | (cp & 0x3FU));
        n = 4;
    } else {
        return false;
    }
    return strbuf_push_bytes(b, tmp, n);
}

static bool jr_read_u4(JsonReader* r, uint32_t* out) {
    if (r->end - r->cur < 4) return false;
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
        int d = hex_digit(r->cur[i]);
        if (d < 0) return false;
        v = (v << 4) | (uint32_t)d;
    }
    r->cur += 4;
    *out = v;
    return true;
}

/* Fast zero-copy string view when unescaped, else decodes into scratch. */
static bool jr_read_str_view(JsonReader* r, const char** out_p, size_t* out_len, StrBuf* scratch) {
    jr_skip_ws(r);
    if (r->cur >= r->end || *r->cur != '"') return false;
    ++r->cur;
    const char* start = r->cur;
    const char* p = start;
    const char* end = r->end;
#if defined(__SSE2__) && (defined(__GNUC__) || defined(__clang__))
    /* Stop at quotes, backslashes or unescaped controls within this chunk. */
    if (end - p >= 16) {
        Bytes16 bytes;
        memcpy(&bytes, p, sizeof(bytes));
        Bytes16 stop = (Bytes16)((bytes == '"') | (bytes == '\\') | ((bytes & (char)0xe0) == 0));
        unsigned hits = (unsigned)__builtin_ia32_pmovmskb128(stop);
        p += hits ? __builtin_ctz(hits) : 16;
    }
#endif
    while (p < end && (unsigned char)*p >= 0x20 && *p != '"' && *p != '\\') ++p;
    if (p < end && *p == '"') {
        *out_p = start;
        *out_len = (size_t)(p - start);
        r->cur = p + 1;
        return true;
    }
    if (p == end || *p != '\\') return false;

    scratch->len = 0;
    if (!strbuf_push_bytes(scratch, start, (size_t)(p - start))) return false;
    r->cur = p;
    while (r->cur < r->end) {
        char c = *r->cur++;
        if ((unsigned char)c < 0x20) return false;
        if (c == '"') {
            *out_p = scratch->data;
            *out_len = scratch->len;
            return true;
        }
        if (c == '\\') {
            if (r->cur >= r->end) return false;
            char esc = *r->cur++;
            switch (esc) {
                case '"': if (!strbuf_push_ch(scratch, '"')) return false; break;
                case '\\': if (!strbuf_push_ch(scratch, '\\')) return false; break;
                case '/': if (!strbuf_push_ch(scratch, '/')) return false; break;
                case 'b': if (!strbuf_push_ch(scratch, '\b')) return false; break;
                case 'f': if (!strbuf_push_ch(scratch, '\f')) return false; break;
                case 'n': if (!strbuf_push_ch(scratch, '\n')) return false; break;
                case 'r': if (!strbuf_push_ch(scratch, '\r')) return false; break;
                case 't': if (!strbuf_push_ch(scratch, '\t')) return false; break;
                case 'u': {
                    uint32_t u1 = 0;
                    if (!jr_read_u4(r, &u1)) return false;
                    uint32_t cp = u1;
                    if (u1 >= 0xD800U && u1 <= 0xDBFFU) {
                        if (r->end - r->cur < 6 || r->cur[0] != '\\' || r->cur[1] != 'u') return false;
                        r->cur += 2;
                        uint32_t u2 = 0;
                        if (!jr_read_u4(r, &u2) || u2 < 0xDC00U || u2 > 0xDFFFU) return false;
                        cp = 0x10000U + (((u1 - 0xD800U) << 10) | (u2 - 0xDC00U));
                    } else if (u1 >= 0xDC00U && u1 <= 0xDFFFU) return false;
                    if (!append_utf8_cp(scratch, cp)) return false;
                    break;
                }
                default: return false;
            }
        } else {
            if (!strbuf_push_ch(scratch, c)) return false;
        }
    }
    return false;
}

static bool jr_read_string(JsonReader* r, StrBuf* out) {
    const char* p = NULL;
    size_t n = 0;
    StrBuf tmp;
    strbuf_init(&tmp, 64);
    bool ok = jr_read_str_view(r, &p, &n, &tmp);
    if (ok) {
        out->len = 0;
        ok = strbuf_push_bytes(out, p, n);
    }
    strbuf_free(&tmp);
    return ok;
}

/* Token IDs must fit signed storage including the one-past vocabulary size. */
static bool jr_read_id(JsonReader* r, int32_t* out) {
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

static bool jr_read_bool(JsonReader* r, bool* out) {
    jr_skip_ws(r);
    if (r->end - r->cur >= 4 && memcmp(r->cur, "true", 4) == 0) {
        r->cur += 4;
        *out = true;
        return true;
    }
    if (r->end - r->cur >= 5 && memcmp(r->cur, "false", 5) == 0) {
        r->cur += 5;
        *out = false;
        return true;
    }
    return false;
}

static bool jr_match_null(JsonReader* r) {
    jr_skip_ws(r);
    if (r->end - r->cur >= 4 && memcmp(r->cur, "null", 4) == 0) {
        r->cur += 4;
        return true;
    }
    return false;
}

static bool jr_skip_string(JsonReader* r) {
    if (r->cur >= r->end || *r->cur != '"') return false;
    ++r->cur;
    while (r->cur < r->end) {
        char c = *r->cur++;
        if (c == '"') return true;
        if (c == '\\') {
            if (r->cur >= r->end) return false;
            ++r->cur;
        }
    }
    return false;
}

static bool jr_skip_value(JsonReader* r) {
    jr_skip_ws(r);
    if (r->cur >= r->end) return false;
    char c = *r->cur;
    if (c == '"') return jr_skip_string(r);
    if (c == '{' || c == '[') {
        int depth = 1;
        ++r->cur;
        while (r->cur < r->end && depth > 0) {
            char ch = *r->cur;
            if (ch == '"') {
                if (!jr_skip_string(r)) return false;
            } else if (ch == '{' || ch == '[') {
                ++depth;
                ++r->cur;
            } else if (ch == '}' || ch == ']') {
                --depth;
                ++r->cur;
            } else {
                ++r->cur;
            }
        }
        return depth == 0;
    }
    while (r->cur < r->end) {
        char ch = *r->cur;
        if (ch == ',' || ch == '}' || ch == ']' || ch == ' ' || ch == '\n' || ch == '\r' || ch == '\t') break;
        ++r->cur;
    }
    return true;
}

/* Fast-skip huge pretty-printed objects/arrays (vocab/merges) without scanning every character. */
static const char* find_pretty_block_end(const char* begin, const char* open_ptr, const char* end, char close_ch) {
    if (open_ptr >= end) return NULL;
    /* Check if pretty-printed: open_ptr + 1 has '\n' followed by indentation spaces. */
    const char* p = open_ptr + 1;
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r')) ++p;
    if (p >= end || *p != '\n') return NULL;
    /* Read the enclosing member's indentation, staying within the model object. */
    const char* line_start = open_ptr;
    while (line_start > begin && open_ptr - line_start < 64 && line_start[-1] != '\n') --line_start;
    size_t base_indent = 0;
    while (line_start + base_indent < open_ptr && line_start[base_indent] == ' ') ++base_indent;
    /* Scan backwards from end for '\n' + base_indent spaces + close_ch when close_ch == ']',
     * or scan forwards for '\n' + base_indent spaces + close_ch when close_ch == '}'. */
    if (close_ch == '}') {
        /* Fast AVX2 memmem scan for "\n" + base_indent spaces + "}" (0.3 ms vs 20 ms newline loop!). */
        if (base_indent <= 32) {
            char pat[36];
            size_t plen = 0;
            pat[plen++] = '\n';
            for (size_t i = 0; i < base_indent; ++i) pat[plen++] = ' ';
            pat[plen++] = '}';
            const char* cur = p;
            while (cur < end) {
                const char* hit = NULL;
                size_t rem = (size_t)(end - cur);
                if (rem < plen) break;
                const char* q = cur;
                while (q <= end - plen) {
                    const char* m = (const char*)memchr(q, '}', (size_t)(end - q));
                    if (!m) break;
                    if ((size_t)(m - cur) >= plen - 1 && memcmp(m - (plen - 1), pat, plen) == 0) {
                        hit = m;
                        break;
                    }
                    q = m + 1;
                }
                if (!hit) return NULL;
                const char* after = hit + 1;
                while (after < end && (*after == ' ' || *after == '\t' || *after == '\r')) ++after;
                if (after < end && (*after == ',' || *after == '\n' || *after == '}')) {
                    return hit;
                }
                cur = hit + 1;
            }
            return NULL;
        }
        const char* cur = p;
        while (cur < end) {
            const char* nl = (const char*)memchr(cur, '\n', (size_t)(end - cur));
            if (!nl) return NULL;
            const char* q = nl + 1;
            if ((size_t)(end - q) > base_indent && q[base_indent] == '}') {
                bool all_sp = true;
                for (size_t i = 0; i < base_indent; ++i) {
                    if (q[i] != ' ') { all_sp = false; break; }
                }
                if (all_sp) {
                    const char* after = q + base_indent + 1;
                    while (after < end && (*after == ' ' || *after == '\t' || *after == '\r')) ++after;
                    if (after < end && (*after == ',' || *after == '\n' || *after == '}')) {
                        return q + base_indent;
                    }
                }
            }
            cur = nl + 1;
        }
    } else {
        /* Scan backwards from end for '\n' + base_indent spaces + ']' (merges is near the end of file). */
        const char* cur = end;
        while ((size_t)(cur - p) > base_indent + 1) {
            --cur;
            if (*cur == ']' && (size_t)(cur - open_ptr) > base_indent) {
                const char* q = cur - base_indent;
                if (q > open_ptr && *(q - 1) == '\n') {
                    bool all_sp = true;
                    for (size_t i = 0; i < base_indent; ++i) {
                        if (q[i] != ' ') { all_sp = false; break; }
                    }
                    if (all_sp) return cur;
                }
            }
        }
    }
    return NULL;
}

/* -------------------------------------------------------------------------
 * Section parsers: normalizer, pre_tokenizer, added_tokens, model header
 * ------------------------------------------------------------------------- */

static bool parse_pattern_obj(JsonReader* r, StrBuf* out_str, bool* out_is_string) {
    if (!jr_expect(r, '{')) return false;
    StrBuf k;
    strbuf_init(&k, 32);
    *out_is_string = false;
    out_str->len = 0;
    bool ok = true;
    for (;;) {
        jr_skip_ws(r);
        if (jr_peek(r) == '}') { ++r->cur; break; }
        if (!jr_read_string(r, &k) || !jr_expect(r, ':')) { ok = false; break; }
        if (strbuf_eq(&k, "String")) {
            if (!jr_read_string(r, out_str)) { ok = false; break; }
            *out_is_string = true;
        } else if (strbuf_eq(&k, "Regex")) {
            if (!jr_read_string(r, out_str)) { ok = false; break; }
            *out_is_string = false;
        } else {
            if (!jr_skip_value(r)) { ok = false; break; }
        }
        int nxt = jr_after_item(r, '}');
        if (nxt < 0) { ok = false; break; }
        if (nxt == 0) break;
    }
    strbuf_free(&k);
    return ok;
}

static bool parse_normalizer(JsonReader* r, int* out_norm) {
    jr_skip_ws(r);
    if (jr_match_null(r)) {
        *out_norm = HALO_NORM_NONE;
        return true;
    }
    if (!jr_expect(r, '{')) return false;
    StrBuf k, ntype, pat, content;
    strbuf_init(&k, 32);
    strbuf_init(&ntype, 32);
    strbuf_init(&pat, 32);
    strbuf_init(&content, 32);
    bool pat_is_str = false;
    bool ok = true;
    for (;;) {
        jr_skip_ws(r);
        if (jr_peek(r) == '}') { ++r->cur; break; }
        if (!jr_read_string(r, &k) || !jr_expect(r, ':')) { ok = false; break; }
        if (strbuf_eq(&k, "type")) {
            if (!jr_read_string(r, &ntype)) { ok = false; break; }
        } else if (strbuf_eq(&k, "pattern")) {
            if (!parse_pattern_obj(r, &pat, &pat_is_str)) { ok = false; break; }
        } else if (strbuf_eq(&k, "content")) {
            if (!jr_read_string(r, &content)) { ok = false; break; }
        } else {
            if (!jr_skip_value(r)) { ok = false; break; }
        }
        int nxt = jr_after_item(r, '}');
        if (nxt < 0) { ok = false; break; }
        if (nxt == 0) break;
    }
    if (ok) {
        if (strbuf_eq(&ntype, "NFC")) {
            *out_norm = HALO_NORM_NFC;
        } else if (strbuf_eq(&ntype, "Replace") && pat_is_str && strbuf_eq(&pat, " ") &&
                   content.len == 3 && memcmp(content.data, kSpieceSpace, 3) == 0) {
            *out_norm = HALO_NORM_REPLACE_SPACE_SPIECE;
        } else {
            *out_norm = HALO_NORM_UNSUPPORTED;
        }
    }
    strbuf_free(&k);
    strbuf_free(&ntype);
    strbuf_free(&pat);
    strbuf_free(&content);
    return ok;
}

typedef struct {
    StrBuf regex;
    bool is_bytelevel_split;
    bool is_bytelevel_gpt2;
    bool is_null;
    bool is_space_split;
    bool is_metaspace_never;
    bool ok;
} PreTokInfo;

static bool parse_split_obj(
    JsonReader* r, StrBuf* pat, bool* is_str, StrBuf* behavior, bool* invert
) {
    StrBuf k;
    strbuf_init(&k, 32);
    bool ok = true;
    for (;;) {
        jr_skip_ws(r);
        if (jr_peek(r) == '}') { ++r->cur; break; }
        if (!jr_read_string(r, &k) || !jr_expect(r, ':')) { ok = false; break; }
        if (strbuf_eq(&k, "pattern")) {
            if (!parse_pattern_obj(r, pat, is_str)) { ok = false; break; }
        } else if (strbuf_eq(&k, "behavior")) {
            if (!jr_read_string(r, behavior)) { ok = false; break; }
        } else if (strbuf_eq(&k, "invert")) {
            if (!jr_read_bool(r, invert)) { ok = false; break; }
        } else {
            if (!jr_skip_value(r)) { ok = false; break; }
        }
        int nxt = jr_after_item(r, '}');
        if (nxt < 0) { ok = false; break; }
        if (nxt == 0) break;
    }
    strbuf_free(&k);
    return ok;
}

static bool parse_pre_tokenizer(JsonReader* r, PreTokInfo* info) {
    jr_skip_ws(r);
    if (jr_match_null(r)) {
        info->is_null = true;
        info->ok = true;
        return true;
    }
    info->is_null = false;
    if (!jr_expect(r, '{')) return false;
    StrBuf k, ptype, pat, behav, repl, prepend;
    strbuf_init(&k, 32);
    strbuf_init(&ptype, 32);
    strbuf_init(&pat, 256);
    strbuf_init(&behav, 32);
    strbuf_init(&repl, 16);
    strbuf_init(&prepend, 16);
    bool pat_is_str = false;
    bool invert = false;
    bool add_prefix_space = false;
    bool use_regex = false;
    bool seq_split_ok = false;
    bool seq_bl_ok = false;
    int seq_count = 0;
    bool ok = true;

    for (;;) {
        jr_skip_ws(r);
        if (jr_peek(r) == '}') { ++r->cur; break; }
        if (!jr_read_string(r, &k) || !jr_expect(r, ':')) { ok = false; break; }
        if (strbuf_eq(&k, "type")) {
            if (!jr_read_string(r, &ptype)) { ok = false; break; }
        } else if (strbuf_eq(&k, "pattern")) {
            if (!parse_pattern_obj(r, &pat, &pat_is_str)) { ok = false; break; }
        } else if (strbuf_eq(&k, "behavior")) {
            if (!jr_read_string(r, &behav)) { ok = false; break; }
        } else if (strbuf_eq(&k, "invert")) {
            if (!jr_read_bool(r, &invert)) { ok = false; break; }
        } else if (strbuf_eq(&k, "add_prefix_space")) {
            if (!jr_read_bool(r, &add_prefix_space)) { ok = false; break; }
        } else if (strbuf_eq(&k, "use_regex")) {
            if (!jr_read_bool(r, &use_regex)) { ok = false; break; }
        } else if (strbuf_eq(&k, "replacement")) {
            if (!jr_read_string(r, &repl)) { ok = false; break; }
        } else if (strbuf_eq(&k, "prepend_scheme")) {
            if (!jr_read_string(r, &prepend)) { ok = false; break; }
        } else if (strbuf_eq(&k, "pretokenizers")) {
            if (!jr_expect(r, '[')) { ok = false; break; }
            StrBuf sk, stype, spat, sbehav;
            strbuf_init(&sk, 32);
            strbuf_init(&stype, 32);
            strbuf_init(&spat, 256);
            strbuf_init(&sbehav, 32);
            for (;;) {
                jr_skip_ws(r);
                if (jr_peek(r) == ']') { ++r->cur; break; }
                if (!jr_expect(r, '{')) { ok = false; break; }
                stype.len = spat.len = sbehav.len = 0;
                bool sis_str = false, sinv = false, saps = false, sur = false;
                for (;;) {
                    jr_skip_ws(r);
                    if (jr_peek(r) == '}') { ++r->cur; break; }
                    if (!jr_read_string(r, &sk) || !jr_expect(r, ':')) { ok = false; break; }
                    if (strbuf_eq(&sk, "type")) {
                        if (!jr_read_string(r, &stype)) { ok = false; break; }
                    } else if (strbuf_eq(&sk, "pattern")) {
                        if (!parse_pattern_obj(r, &spat, &sis_str)) { ok = false; break; }
                    } else if (strbuf_eq(&sk, "behavior")) {
                        if (!jr_read_string(r, &sbehav)) { ok = false; break; }
                    } else if (strbuf_eq(&sk, "invert")) {
                        if (!jr_read_bool(r, &sinv)) { ok = false; break; }
                    } else if (strbuf_eq(&sk, "add_prefix_space")) {
                        if (!jr_read_bool(r, &saps)) { ok = false; break; }
                    } else if (strbuf_eq(&sk, "use_regex")) {
                        if (!jr_read_bool(r, &sur)) { ok = false; break; }
                    } else {
                        if (!jr_skip_value(r)) { ok = false; break; }
                    }
                    int snxt = jr_after_item(r, '}');
                    if (snxt < 0) { ok = false; break; }
                    if (snxt == 0) break;
                }
                if (!ok) break;
                if (seq_count == 0 && strbuf_eq(&stype, "Split") && strbuf_eq(&sbehav, "Isolated") &&
                    !sinv && !sis_str && spat.len > 0) {
                    seq_split_ok = true;
                    info->regex.len = 0;
                    strbuf_push_bytes(&info->regex, spat.data, spat.len);
                } else if (seq_count == 1 && strbuf_eq(&stype, "ByteLevel") && !saps && !sur) {
                    seq_bl_ok = true;
                }
                ++seq_count;
                int anxt = jr_after_item(r, ']');
                if (anxt < 0) { ok = false; break; }
                if (anxt == 0) break;
            }
            strbuf_free(&sk);
            strbuf_free(&stype);
            strbuf_free(&spat);
            strbuf_free(&sbehav);
            if (!ok) break;
        } else {
            if (!jr_skip_value(r)) { ok = false; break; }
        }
        int pnxt = jr_after_item(r, '}');
        if (pnxt < 0) { ok = false; break; }
        if (pnxt == 0) break;
    }

    if (ok) {
        if (strbuf_eq(&ptype, "Sequence") && seq_count == 2 && seq_split_ok && seq_bl_ok) {
            info->is_bytelevel_split = true;
            info->ok = true;
        } else if (strbuf_eq(&ptype, "ByteLevel") && !add_prefix_space && use_regex) {
            info->is_bytelevel_gpt2 = true;
            info->ok = true;
        } else if (strbuf_eq(&ptype, "Split") && !invert && pat_is_str && strbuf_eq(&pat, " ")) {
            info->is_space_split = true;
            info->ok = true;
        } else if (strbuf_eq(&ptype, "Metaspace") && strbuf_eq(&prepend, "never") &&
                   repl.len == 3 && memcmp(repl.data, kSpieceSpace, 3) == 0) {
            info->is_metaspace_never = true;
            info->ok = true;
        } else {
            info->ok = false;
        }
    }
    strbuf_free(&k);
    strbuf_free(&ptype);
    strbuf_free(&pat);
    strbuf_free(&behav);
    strbuf_free(&repl);
    strbuf_free(&prepend);
    (void)parse_split_obj;
    return ok;
}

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

static void added_vec_free(AddedVec* v) {
    for (size_t i = 0; i < v->len; ++i) free(v->items[i].bytes);
    free(v->items);
    memset(v, 0, sizeof(*v));
}

static bool added_vec_push(AddedVec* v, const char* s, size_t n, int32_t id, uint8_t flags) {
    if (v->len >= v->cap) {
        size_t ncap = v->cap < 32 ? 32 : v->cap * 2U;
        OwnedAdded* np = (OwnedAdded*)realloc(v->items, ncap * sizeof(OwnedAdded));
        if (!np) return false;
        v->items = np;
        v->cap = ncap;
    }
    uint8_t* copy = (uint8_t*)malloc(n > 0 ? n : 1);
    if (!copy) return false;
    if (n > 0) memcpy(copy, s, n);
    v->items[v->len].bytes = copy;
    v->items[v->len].len = (uint32_t)n;
    v->items[v->len].id = id;
    v->items[v->len].flags = flags;
    v->len++;
    return true;
}

static bool parse_added_tokens(JsonReader* r, AddedVec* out) {
    if (!jr_expect(r, '[')) return false;
    StrBuf k, content;
    strbuf_init(&k, 32);
    strbuf_init(&content, 64);
    bool ok = true;
    for (;;) {
        jr_skip_ws(r);
        if (jr_peek(r) == ']') { ++r->cur; break; }
        if (!jr_expect(r, '{')) { ok = false; break; }
        int32_t tid = -1;
        content.len = 0;
        bool single_word = false, lstrip = false, rstrip = false, normalized = false, special = false;
        for (;;) {
            jr_skip_ws(r);
            if (jr_peek(r) == '}') { ++r->cur; break; }
            if (!jr_read_string(r, &k) || !jr_expect(r, ':')) { ok = false; break; }
            if (strbuf_eq(&k, "id")) {
                if (!jr_read_id(r, &tid)) { ok = false; break; }
            } else if (strbuf_eq(&k, "content")) {
                if (!jr_read_string(r, &content)) { ok = false; break; }
            } else if (strbuf_eq(&k, "single_word")) {
                if (!jr_read_bool(r, &single_word)) { ok = false; break; }
            } else if (strbuf_eq(&k, "lstrip")) {
                if (!jr_read_bool(r, &lstrip)) { ok = false; break; }
            } else if (strbuf_eq(&k, "rstrip")) {
                if (!jr_read_bool(r, &rstrip)) { ok = false; break; }
            } else if (strbuf_eq(&k, "normalized")) {
                if (!jr_read_bool(r, &normalized)) { ok = false; break; }
            } else if (strbuf_eq(&k, "special")) {
                if (!jr_read_bool(r, &special)) { ok = false; break; }
            } else {
                if (!jr_skip_value(r)) { ok = false; break; }
            }
            int fnxt = jr_after_item(r, '}');
            if (fnxt < 0) { ok = false; break; }
            if (fnxt == 0) break;
        }
        if (!ok) break;
        if (tid >= 0 && content.len > 0) {
            uint8_t flags = 0;
            if (special) flags |= HALO_TRIE_FLAG_SPECIAL;
            if (single_word || lstrip || rstrip || normalized) {
                flags |= HALO_TRIE_FLAG_COMPLEX;
                out->has_complex = true;
            }
            if (!added_vec_push(out, content.data, content.len, tid, flags)) {
                ok = false;
                break;
            }
        }
        int anxt = jr_after_item(r, ']');
        if (anxt < 0) { ok = false; break; }
        if (anxt == 0) break;
    }
    strbuf_free(&k);
    strbuf_free(&content);
    return ok;
}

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

static bool parse_model_header(JsonReader* r, ModelHeader* mh) {
    const char* begin = r->cur;
    if (!jr_expect(r, '{')) return false;
    StrBuf k, tmp;
    strbuf_init(&k, 32);
    strbuf_init(&tmp, 32);
    bool ok = true;
    for (;;) {
        jr_skip_ws(r);
        if (jr_peek(r) == '}') { ++r->cur; break; }
        if (!jr_read_string(r, &k) || !jr_expect(r, ':')) { ok = false; break; }
        jr_skip_ws(r);
        if (strbuf_eq(&k, "type")) {
            if (!jr_read_string(r, &mh->model_type)) { ok = false; break; }
        } else if (strbuf_eq(&k, "dropout")) {
            if (!jr_match_null(r)) {
                mh->has_dropout = true;
                if (!jr_skip_value(r)) { ok = false; break; }
            }
        } else if (strbuf_eq(&k, "unk_token")) {
            if (!jr_match_null(r)) {
                if (!jr_read_string(r, &mh->unk_token)) { ok = false; break; }
            }
        } else if (strbuf_eq(&k, "continuing_subword_prefix") || strbuf_eq(&k, "end_of_word_suffix")) {
            if (!jr_match_null(r)) {
                if (!jr_read_string(r, &tmp)) { ok = false; break; }
                if (tmp.len > 0) mh->has_prefix_suffix = true;
            }
        } else if (strbuf_eq(&k, "fuse_unk")) {
            if (!jr_read_bool(r, &mh->fuse_unk)) { ok = false; break; }
        } else if (strbuf_eq(&k, "byte_fallback")) {
            if (!jr_read_bool(r, &mh->byte_fallback)) { ok = false; break; }
        } else if (strbuf_eq(&k, "ignore_merges")) {
            if (!jr_read_bool(r, &mh->ignore_merges)) { ok = false; break; }
        } else if (strbuf_eq(&k, "vocab")) {
            mh->vocab_start = r->cur;
            if (jr_peek(r) != '{') { ok = false; break; }
            const char* fast_end = find_pretty_block_end(begin, r->cur, r->end, '}');
            if (fast_end) {
                mh->vocab_end = fast_end;
                r->cur = fast_end + 1;
            } else {
                if (!jr_skip_value(r)) { ok = false; break; }
                mh->vocab_end = r->cur - 1;
                if (*mh->vocab_end != '}') { ok = false; break; }
            }
        } else if (strbuf_eq(&k, "merges")) {
            mh->merges_start = r->cur;
            if (jr_peek(r) != '[') { ok = false; break; }
            const char* fast_end = find_pretty_block_end(begin, r->cur, r->end, ']');
            if (fast_end) {
                mh->merges_end = fast_end;
                r->cur = fast_end + 1;
            } else {
                if (!jr_skip_value(r)) { ok = false; break; }
                mh->merges_end = r->cur - 1;
                if (*mh->merges_end != ']') { ok = false; break; }
            }
        } else {
            if (!jr_skip_value(r)) { ok = false; break; }
        }
        int mnxt = jr_after_item(r, '}');
        if (mnxt < 0) { ok = false; break; }
        if (mnxt == 0) break;
    }
    strbuf_free(&k);
    strbuf_free(&tmp);
    return ok;
}

/* Parse independent chunks only at line-aligned entry boundaries. Compact
 * JSON and small tables use the same parser with a single chunk. */
static int split_entries(const char* body, const char* end, char entry, int threads, const char** splits) {
    size_t len = (size_t)(end - body);
    int n = 1;
    splits[0] = body;
    if (threads > 1 && len >= 32768 && memchr(body, '\n', 128)) {
        for (int i = 1; i < threads; ++i) {
            const char* p = body + len * (size_t)i / (size_t)threads;
            if (p <= splits[n - 1]) continue;
            while ((p = memchr(p, '\n', (size_t)(end - p))) != NULL) {
                ++p;
                while (p < end && (*p == ' ' || *p == '\t' || *p == '\r')) ++p;
                if (p < end && *p == entry) {
                    splits[n++] = p;
                    break;
                }
            }
        }
    }
    splits[n] = end;
    return n;
}

/* A non-final chunk owns the comma before the next worker's first entry.
 * The closing delimiter is outside the final chunk. */
static inline bool next_entry(JsonReader* r, bool last, bool* ok) {
    jr_skip_ws(r);
    if (r->cur == r->end || *r->cur != ',') {
        *ok = last && r->cur == r->end;
        return false;
    }
    ++r->cur;
    jr_skip_ws(r);
    if (r->cur < r->end) return true;
    *ok = !last;
    return false;
}

static HALO_ALWAYS_INLINE void* append_record(TableRows* rows, uint64_t hash, size_t size) {
    RecordBin* bin = &rows->bins[(hash / STRIPE_SIZE) % BIN_COUNT];
    if (bin->len == bin->cap) {
        size_t cap = bin->cap ? bin->cap * 2 : rows->initial;
        void* items = realloc(bin->items, cap * size);
        if (!items) return NULL;
        bin->items = items;
        bin->cap = cap;
    }
    ++rows->count;
    return (char*)bin->items + size * bin->len++;
}

static void free_rows(TableRows* rows) {
    free(rows->arena);
    for (int i = 0; i < BIN_COUNT; ++i) free(rows->bins[i].items);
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

static bool vchunk_push_rec(TableRows* recs, const uint8_t* p, size_t n, int32_t id) {
    if (n > UINT32_MAX - recs->arena_len) return false;
    uint32_t off = (uint32_t)recs->arena_len;
    if (n >= 8) {
        if (off + n > recs->arena_cap) {
            size_t nc = recs->arena_cap < 4096 ? 4096 : recs->arena_cap * 2U;
            while (nc < off + n) nc *= 2U;
            uint8_t* na = (uint8_t*)realloc(recs->arena, nc);
            if (!na) return false;
            recs->arena = na;
            recs->arena_cap = nc;
        }
        memcpy(recs->arena + off, p, n);
        recs->arena_len += n;
    }
    uint64_t tag = halo_vocab_tag(p, n);
    HaloBytesSlot* rec = append_record(recs, halo_vocab_index(tag), sizeof(*rec));
    if (!rec) return false;
    *rec = (HaloBytesSlot){.tag = tag, .off = off, .id = id};
    return true;
}

static bool decode_single_utf8_cp(const uint8_t* p, size_t n, uint32_t* out_cp) {
    if (n == 0) return false;
    uint8_t b0 = p[0];
    if (b0 < 0x80U) {
        if (n != 1) return false;
        *out_cp = b0;
        return true;
    }
    if ((b0 & 0xE0U) == 0xC0U && n == 2 && (p[1] & 0xC0U) == 0x80U) {
        uint32_t cp = ((uint32_t)(b0 & 0x1FU) << 6) | (uint32_t)(p[1] & 0x3FU);
        if (cp >= 0x80U) { *out_cp = cp; return true; }
    } else if ((b0 & 0xF0U) == 0xE0U && n == 3 && (p[1] & 0xC0U) == 0x80U && (p[2] & 0xC0U) == 0x80U) {
        uint32_t cp = ((uint32_t)(b0 & 0x0FU) << 12) | ((uint32_t)(p[1] & 0x3FU) << 6) | (uint32_t)(p[2] & 0x3FU);
        if (cp >= 0x800U && (cp < 0xD800U || cp > 0xDFFFU)) { *out_cp = cp; return true; }
    } else if ((b0 & 0xF8U) == 0xF0U && n == 4 &&
               (p[1] & 0xC0U) == 0x80U && (p[2] & 0xC0U) == 0x80U && (p[3] & 0xC0U) == 0x80U) {
        uint32_t cp = ((uint32_t)(b0 & 0x07U) << 18) | ((uint32_t)(p[1] & 0x3FU) << 12) |
                      ((uint32_t)(p[2] & 0x3FU) << 6) | (uint32_t)(p[3] & 0x3FU);
        if (cp >= 0x10000U && cp <= 0x10FFFFU) { *out_cp = cp; return true; }
    }
    return false;
}

static void* parse_vocab_worker(void* arg) {
    VocabChunk* vc = (VocabChunk*)arg;
    JsonReader lr = {vc->lo, vc->hi};
    size_t approx = (size_t)(vc->hi - vc->lo) / 20U + 64U;
    vc->recs.arena_cap = approx * 8U;
    vc->recs.arena = (uint8_t*)malloc(vc->recs.arena_cap);
    vc->recs.initial = vc->raw_recs.initial = approx / BIN_COUNT + 8;
    if (!vc->recs.arena) {
        vc->ok = false;
        return NULL;
    }
    StrBuf scratch, guard_buf;
    strbuf_init(&scratch, 128);
    strbuf_init(&guard_buf, 64);
    uint8_t raw_tmp[1024];

    vc->ok = true;
    jr_skip_ws(&lr);
    while (lr.cur < lr.end) {
        const char* tok_p = NULL;
        size_t tlen = 0;
        int32_t id;
        if (!jr_read_str_view(&lr, &tok_p, &tlen, &scratch) || !jr_expect(&lr, ':') || !jr_read_id(&lr, &id)) {
            vc->ok = false;
            break;
        }
        if (!vc->recs.count) vc->first_id = id;
        if (id <= vc->max_id) vc->unordered_ids = true;
        if (id > vc->max_id) vc->max_id = id;
        const uint8_t* tp = (const uint8_t*)tok_p;
        if (!vchunk_push_rec(&vc->recs, tp, tlen, id)) {
            vc->ok = false;
            break;
        }
        if (vc->unk_len > 0 && tlen == vc->unk_len && memcmp(tok_p, vc->unk_ptr, tlen) == 0) {
            vc->local_unk_id = id;
        }
        if (!vc->is_spiece) {
            if (vc->ignore_merges || tlen <= 2) {
                size_t rlen = 0;
                if (tlen <= sizeof(raw_tmp) && halo_bytelevel_str_to_raw(tp, tlen, raw_tmp, &rlen, sizeof(raw_tmp))) {
                    if (rlen == 1) vc->b2id[raw_tmp[0]] = id;
                    if (vc->ignore_merges) {
                        if (!vchunk_push_rec(&vc->raw_recs, raw_tmp, rlen, id)) {
                            vc->ok = false;
                            break;
                        }
                    }
                }
            }
        } else {
            if (tlen == 1 && tp[0] < 128U && tp[0] != ' ') {
                vc->a2id[tp[0]] = id;
            } else if (tlen == 3 && memcmp(tp, kSpieceSpace, 3) == 0) {
                vc->a2id[(uint8_t)' '] = id;
                if (vc->cp_len >= vc->cp_cap) {
                    size_t nc = vc->cp_cap < 256 ? 256 : vc->cp_cap * 2U;
                    CpIdRec* np = (CpIdRec*)realloc(vc->cp_recs, nc * sizeof(CpIdRec));
                    if (!np) { vc->ok = false; break; }
                    vc->cp_recs = np;
                    vc->cp_cap = nc;
                }
                vc->cp_recs[vc->cp_len].cp = 0x2581U;
                vc->cp_recs[vc->cp_len].id = id;
                vc->cp_len++;
            } else if (tlen == 6 && tp[0] == '<' && tp[1] == '0' && tp[2] == 'x' && tp[5] == '>') {
                int hv = hex_digit((char)tp[3]);
                int lv = hex_digit((char)tp[4]);
                if (hv >= 0 && lv >= 0) vc->bf2id[(hv << 4) | lv] = id;
            } else {
                uint32_t cp = 0;
                if (decode_single_utf8_cp(tp, tlen, &cp) && cp >= 128U) {
                    if (vc->cp_len >= vc->cp_cap) {
                        size_t nc = vc->cp_cap < 256 ? 256 : vc->cp_cap * 2U;
                        CpIdRec* np = (CpIdRec*)realloc(vc->cp_recs, nc * sizeof(CpIdRec));
                        if (!np) { vc->ok = false; break; }
                        vc->cp_recs = np;
                        vc->cp_cap = nc;
                    }
                    vc->cp_recs[vc->cp_len].cp = cp;
                    vc->cp_recs[vc->cp_len].id = id;
                    vc->cp_len++;
                }
            }

            /* Detect tokens crossing U+2581 or '\n' (SentencePiece guards) and ASCII subsplit eligibility. */
            bool pure_sp = (tlen > 0);
            for (size_t pos = 0; pos < tlen;) {
                if (pos + 3 <= tlen && memcmp(tp + pos, kSpieceSpace, 3) == 0) pos += 3;
                else { pure_sp = false; break; }
            }
            bool crosses_space = false;
            if (!pure_sp && tlen >= 3) {
                size_t sf = (memcmp(tp, kSpieceSpace, 3) == 0) ? 3 : 0;
                for (size_t pos = sf; pos + 3 <= tlen; ++pos) {
                    if (tp[pos] == 0xE2 && tp[pos + 1] == 0x96 && tp[pos + 2] == 0x81) {
                        crosses_space = true;
                        break;
                    }
                }
            }
            bool pure_nl = (tlen > 0);
            bool has_nl = false;
            for (size_t pos = 0; pos < tlen; ++pos) {
                if (tp[pos] == '\n') has_nl = true;
                else pure_nl = false;
            }
            bool crosses_nl = has_nl && tlen > 1 && !pure_nl;
            if (crosses_space || crosses_nl) {
                if (crosses_nl) vc->has_guard_nl = true;
                if (crosses_space) vc->has_guard_space = true;
                guard_buf.len = 0;
                for (size_t pos = 0; pos < tlen;) {
                    if (pos + 3 <= tlen && memcmp(tp + pos, kSpieceSpace, 3) == 0) {
                        strbuf_push_ch(&guard_buf, ' ');
                        pos += 3;
                    } else {
                        strbuf_push_ch(&guard_buf, (char)tp[pos++]);
                    }
                }
                if (vc->guards.len <= 128) {
                    added_vec_push(&vc->guards, guard_buf.data, guard_buf.len, -1, HALO_TRIE_FLAG_GUARD);
                }
            } else if (vc->spiece_ascii_ok && tlen > 1 && tp[0] != '<' && tp[0] != '[') {
                size_t roff = (tlen >= 3 && memcmp(tp, kSpieceSpace, 3) == 0) ? 3 : 0;
                size_t rlen = tlen - roff;
                if (rlen > 1) {
                    bool all_ascii = true, has_alpha = false, has_non_alpha = false, has_digit = false;
                    for (size_t i = roff; i < tlen; ++i) {
                        uint8_t c = tp[i];
                        if (c >= 128U) { all_ascii = false; break; }
                        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) has_alpha = true;
                        else {
                            has_non_alpha = true;
                            if (c >= '0' && c <= '9') has_digit = true;
                        }
                    }
                    if (all_ascii && ((has_alpha && has_non_alpha) || has_digit)) {
                        vc->spiece_ascii_ok = false;
                    }
                }
            }
        }
        if (!next_entry(&lr, vc->last, &vc->ok)) break;
    }
    strbuf_free(&scratch);
    strbuf_free(&guard_buf);
    return NULL;
}

typedef struct {
    const char* lo;
    const char* hi;
    bool last;
    const HaloBytesTable* vocab;
    TableRows recs;
    int32_t max_merged_id;
    bool ok;
} MergeChunk;

static HALO_ALWAYS_INLINE bool mchunk_push(MergeChunk* mc, int32_t left, int32_t right, int32_t merged) {
    uint64_t key = ((uint64_t)(uint32_t)left << 32) | (uint32_t)right;
    if (merged > mc->max_merged_id) mc->max_merged_id = merged;
    uint32_t rank = (uint32_t)mc->recs.count;
    HaloMergeSlot* r = append_record(&mc->recs, halo_hash_pair64(key), sizeof(*r));
    if (!r) return false;
    *r = (HaloMergeSlot){.key = key, .rank = rank, .merged = merged};
    return true;
}

/* The three lookups per merge are independent. Stage short batches to overlap
 * cold hash-table loads; keep actual bytes for exact collision checks. */
enum { MERGE_BATCH = 32 };
typedef struct {
    size_t off;
    uint64_t tag;
} MergeLookup;

static HALO_ALWAYS_INLINE void stage_lookup(const HaloBytesTable* t, MergeLookup* q, const char* bytes,
                                             size_t off, size_t len) {
    q->off = off;
    const uint8_t* p = (const uint8_t*)bytes + off;
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    /* The batch always reserves 16 bytes of tail space. */
    if (len < 8) {
        uint64_t key;
        memcpy(&key, p, 8);
        key &= (UINT64_C(1) << (8 * len)) - 1;
        q->tag = key | ((uint64_t)len << 56);
    } else {
        q->tag = halo_vocab_long_tag(p, len);
    }
#else
    q->tag = halo_vocab_tag(p, len);
#endif
    __builtin_prefetch(&t->slots[halo_vocab_index(q->tag) & t->mask]);
}

static bool resolve_merges(MergeChunk* mc, const MergeLookup* lookups, size_t count, StrBuf* joined) {
    char* bytes = joined->data;
    const HaloBytesTable* t = mc->vocab;
    int32_t ids[MERGE_BATCH * 3];
    for (size_t i = 0; i < count; ++i) {
        const MergeLookup* q = &lookups[i];
        uint32_t idx = halo_vocab_index(q->tag) & t->mask;
        for (;;) {
            const HaloBytesSlot* s = &t->slots[idx];
            if (s->id < 0 || halo_vocab_matches(t, s, q->tag, (const uint8_t*)bytes + q->off)) {
                ids[i] = s->id;
                break;
            }
            idx = (idx + 1U) & t->mask;
        }
    }
    for (size_t i = 0; i < count; i += 3) {
        if (ids[i] >= 0 && ids[i + 1] >= 0 && ids[i + 2] >= 0 &&
            !mchunk_push(mc, ids[i], ids[i + 1], ids[i + 2])) return false;
    }
    return true;
}

#if defined(__SSE2__) && (defined(__GNUC__) || defined(__clang__))
/* Learn a pair's delimiters from the first array entry. Compare them in
 * parallel with both string scans. This avoids a serial whitespace search
 * between every pair of fields, without assuming any indentation width. */
typedef struct {
    Bytes16 bytes;
    unsigned mask, len;
} Separator;

typedef struct {
    Separator head, mid, tail;
} PairLayout;

static bool read_separator(Separator* sep, const char* a, const char* b) {
    if (b - a > 16) return false;
    sep->len = (unsigned)(b - a);
    sep->mask = (1U << sep->len) - 1U;
    memset(&sep->bytes, 0, 16);
    memcpy(&sep->bytes, a, sep->len);
    return true;
}

static bool read_layout(JsonReader r, PairLayout* fmt, StrBuf* scratch) {
    const char *start = r.cur, *s;
    size_t len;
    if (!jr_expect(&r, '[')) return false;
    jr_skip_ws(&r);
    if (jr_peek(&r) != '"' || !read_separator(&fmt->head, start, r.cur + 1) ||
        !jr_read_str_view(&r, &s, &len, scratch)) return false;
    start = r.cur;
    if (!jr_expect(&r, ',')) return false;
    jr_skip_ws(&r);
    if (jr_peek(&r) != '"' || !read_separator(&fmt->mid, start, r.cur + 1) ||
        !jr_read_str_view(&r, &s, &len, scratch)) return false;
    start = r.cur;
    if (!jr_expect(&r, ']') || !jr_expect(&r, ',')) return false;
    jr_skip_ws(&r);
    return read_separator(&fmt->tail, start, r.cur);
}

static HALO_ALWAYS_INLINE bool matches_separator(const Separator* sep, const char* p) {
    Bytes16 bytes;
    memcpy(&bytes, p, 16);
    unsigned diff = (unsigned)__builtin_ia32_pmovmskb128((Bytes16)(bytes != sep->bytes));
    return !(diff & sep->mask);
}

static HALO_ALWAYS_INLINE unsigned plain_length(const char* p) {
    Bytes16 bytes;
    memcpy(&bytes, p, 16);
    Bytes16 stop = (Bytes16)((bytes == '"') | (bytes == '\\') | ((bytes & (char)0xe0) == 0));
    return (unsigned)__builtin_ctz(0x10000U | (unsigned)__builtin_ia32_pmovmskb128(stop));
}

static HALO_ALWAYS_INLINE bool read_plain_pair(JsonReader* r, const PairLayout* fmt,
                                               const char** p1, size_t* n1, const char** p2, size_t* n2) {
    /* Three separators of at most 16 bytes, two strings of at most 16
     * bytes, and two quotes. The next entry must be present as well. */
    if (r->end - r->cur <= 82) return false;
    const char* a = r->cur + fmt->head.len;
    unsigned x = plain_length(a);
    const char* mid = a + x + 1;
    const char* b = mid + fmt->mid.len;
    unsigned y = plain_length(b);
    const char* tail = b + y + 1;
    if (!(matches_separator(&fmt->head, r->cur) & (a[x] == '"') &
          matches_separator(&fmt->mid, mid) & (b[y] == '"') &
          matches_separator(&fmt->tail, tail) & (tail[fmt->tail.len] == '['))) return false;
    *p1 = a;
    *n1 = x;
    *p2 = b;
    *n2 = y;
    r->cur = tail + fmt->tail.len;
    return true;
}
#endif

static void* parse_merges_worker(void* arg) {
    MergeChunk* mc = (MergeChunk*)arg;
    JsonReader lr = {mc->lo, mc->hi};
    size_t approx = (size_t)(mc->hi - mc->lo) / 40U + 64U;
    mc->recs.initial = approx / BIN_COUNT + 8;

    StrBuf s1, s2, joined;
    strbuf_init(&s1, 64);
    strbuf_init(&s2, 64);
    strbuf_init(&joined, MERGE_BATCH * 32);
    MergeLookup lookups[MERGE_BATCH * 3];
    size_t count = 0;
    mc->ok = true;
    jr_skip_ws(&lr);
#if defined(__SSE2__) && (defined(__GNUC__) || defined(__clang__))
    PairLayout fmt;
    bool regular = read_layout(lr, &fmt, &s1);
#endif

    while (lr.cur < lr.end) {
        const char* p1 = NULL;
        const char* p2 = NULL;
        size_t n1 = 0, n2 = 0;
        bool pair = *lr.cur == '[';
        bool has_separator = false;
#if defined(__SSE2__) && (defined(__GNUC__) || defined(__clang__))
        has_separator = regular && read_plain_pair(&lr, &fmt, &p1, &n1, &p2, &n2);
#endif
        if (pair && !has_separator) {
            ++lr.cur;
            if (!jr_read_str_view(&lr, &p1, &n1, &s1) || !jr_expect(&lr, ',') ||
                !jr_read_str_view(&lr, &p2, &n2, &s2) || !jr_expect(&lr, ']')) {
                mc->ok = false;
                break;
            }
        } else if (!pair && *lr.cur == '"') {
            const char* raw_p = NULL;
            size_t raw_n = 0;
            if (!jr_read_str_view(&lr, &raw_p, &raw_n, &s1)) {
                mc->ok = false;
                break;
            }
            const char* sp = (const char*)memchr(raw_p, ' ', raw_n);
            if (!sp) {
                mc->ok = false;
                break;
            }
            p1 = raw_p;
            n1 = (size_t)(sp - raw_p);
            p2 = sp + 1;
            n2 = raw_n - n1 - 1;
        } else if (!pair) {
            mc->ok = false;
            break;
        }

        size_t off = joined.len;
        if (n1 > UINT32_MAX || n2 > UINT32_MAX - n1 || !strbuf_reserve(&joined, n1 + n2 + 16)) {
            mc->ok = false;
            break;
        }
        /* For array pairs the views either point into the input before lr.cur
         * or start at a scratch allocation of at least 64 bytes. */
        if (pair && (n1 | n2) < 16 && lr.end - lr.cur >= 16) {
            memcpy(joined.data + off, p1, 16);
            memcpy(joined.data + off + n1, p2, 16);
        } else {
            memcpy(joined.data + off, p1, n1);
            memcpy(joined.data + off + n1, p2, n2);
        }
        joined.len += n1 + n2;
        stage_lookup(mc->vocab, &lookups[count++], joined.data, off, n1);
        stage_lookup(mc->vocab, &lookups[count++], joined.data, off + n1, n2);
        stage_lookup(mc->vocab, &lookups[count++], joined.data, off, n1 + n2);
        if (count == MERGE_BATCH * 3) {
            if (!resolve_merges(mc, lookups, count, &joined)) { mc->ok = false; break; }
            count = 0;
            joined.len = 0;
        }
        if (!has_separator && !next_entry(&lr, mc->last, &mc->ok)) break;
    }
    if (mc->ok && count) mc->ok = resolve_merges(mc, lookups, count, &joined);
    strbuf_free(&s1);
    strbuf_free(&s2);
    strbuf_free(&joined);
    return NULL;
}

void* halo_bpe_load_json(const char* json_bytes, size_t json_len, int compile_threads) {
    halo_bpe_ensure_static_tables();
    if (!json_bytes || json_len < 2) return NULL;

    HaloBpeModel* m = (HaloBpeModel*)calloc(1, sizeof(HaloBpeModel));
    if (!m) return NULL;
    m->mode = HALO_MODE_UNSUPPORTED;
    m->normalizer = HALO_NORM_NONE;
    m->unk_id = -1;
    for (int i = 0; i < 256; ++i) {
        m->byte_to_id[i] = -1;
        m->byte_fallback_id[i] = -1;
    }
    for (int i = 0; i < 128; ++i) m->ascii_to_id[i] = -1;

    PreTokInfo pinfo;
    memset(&pinfo, 0, sizeof(pinfo));
    strbuf_init(&pinfo.regex, 256);
    pinfo.is_null = true;

    AddedVec added;
    memset(&added, 0, sizeof(added));

    ModelHeader mh;
    memset(&mh, 0, sizeof(mh));
    strbuf_init(&mh.model_type, 32);
    strbuf_init(&mh.unk_token, 32);

    JsonReader r = {json_bytes, json_bytes + json_len};
    StrBuf k;
    strbuf_init(&k, 64);
    bool parse_ok = jr_expect(&r, '{');
    while (parse_ok) {
        jr_skip_ws(&r);
        if (jr_peek(&r) == '}') { ++r.cur; break; }
        if (!jr_read_string(&r, &k) || !jr_expect(&r, ':')) { parse_ok = false; break; }
        if (strbuf_eq(&k, "normalizer")) {
            parse_ok = parse_normalizer(&r, &m->normalizer);
        } else if (strbuf_eq(&k, "pre_tokenizer")) {
            parse_ok = parse_pre_tokenizer(&r, &pinfo);
        } else if (strbuf_eq(&k, "added_tokens")) {
            parse_ok = parse_added_tokens(&r, &added);
        } else if (strbuf_eq(&k, "model")) {
            parse_ok = parse_model_header(&r, &mh);
        } else {
            parse_ok = jr_skip_value(&r);
        }
        if (!parse_ok) break;
        int rnxt = jr_after_item(&r, '}');
        if (rnxt < 0) { parse_ok = false; break; }
        if (rnxt == 0) break;
    }
    if (parse_ok) {
        jr_skip_ws(&r);
        if (r.cur != r.end) parse_ok = false;
    }
    strbuf_free(&k);

    if (!parse_ok || !strbuf_eq(&mh.model_type, "BPE") || mh.has_dropout || mh.has_prefix_suffix ||
        !mh.vocab_start || !mh.vocab_end || !mh.merges_start || !mh.merges_end ||
        m->normalizer == HALO_NORM_UNSUPPORTED || !pinfo.ok) {
        goto fail;
    }

    m->byte_fallback = mh.byte_fallback;
    m->fuse_unk = mh.fuse_unk;
    m->ignore_merges = mh.ignore_merges;
    m->has_complex_added = added.has_complex;
    m->json_added_count = (int32_t)added.len;

    if (m->normalizer == HALO_NORM_NONE || m->normalizer == HALO_NORM_NFC) {
        if (pinfo.is_bytelevel_split) {
            if (strbuf_eq(&pinfo.regex, kPatternO200K)) m->mode = HALO_MODE_BYTELEVEL_O200K;
            else if (strbuf_eq(&pinfo.regex, kPatternTekken)) m->mode = HALO_MODE_BYTELEVEL_TEKKEN;
            else if (strbuf_eq(&pinfo.regex, kPatternQwen2)) m->mode = HALO_MODE_BYTELEVEL_QWEN2;
            else if (strbuf_eq(&pinfo.regex, kPatternCl100K)) m->mode = HALO_MODE_BYTELEVEL_CL100K;
            else if (strbuf_eq(&pinfo.regex, kPatternGpt2)) m->mode = HALO_MODE_BYTELEVEL_GPT2;
            else goto fail;
        } else if (pinfo.is_bytelevel_gpt2) {
            m->mode = HALO_MODE_BYTELEVEL_GPT2;
        } else {
            goto fail;
        }
    } else if (m->normalizer == HALO_NORM_REPLACE_SPACE_SPIECE) {
        if (pinfo.is_null || pinfo.is_space_split || pinfo.is_metaspace_never) {
            if (m->fuse_unk && !m->byte_fallback) goto fail;
            m->mode = HALO_MODE_SPIECE_ASCII;
        } else {
            goto fail;
        }
    } else {
        goto fail;
    }

    /* Strictly reject complex added tokens (single_word/lstrip/rstrip/normalized). */
    if (m->has_complex_added) goto fail;

    const bool is_spiece = (m->mode == HALO_MODE_SPIECE_ASCII || m->mode == HALO_MODE_SPIECE_FULL);
    int n_thr = compile_threads > 0 ? compile_threads : 16;
    if (n_thr > HALO_BUILD_THREADS) n_thr = HALO_BUILD_THREADS;
    m->pool = halo_pool_create(n_thr);

    /* 1. Parallel vocab parse */
    const char* vsplits[HALO_BUILD_THREADS + 1];
    int vthr = split_entries(mh.vocab_start + 1, mh.vocab_end, '"', n_thr, vsplits);
    VocabChunk vchunks[HALO_BUILD_THREADS];
    memset(vchunks, 0, sizeof(vchunks));
    for (int t = 0; t < vthr; ++t) {
        vchunks[t].lo = vsplits[t];
        vchunks[t].hi = vsplits[t + 1];
        vchunks[t].last = t + 1 == vthr;
        vchunks[t].unk_ptr = mh.unk_token.data;
        vchunks[t].unk_len = mh.unk_token.len;
        vchunks[t].is_spiece = is_spiece;
        vchunks[t].ignore_merges = m->ignore_merges;
        vchunks[t].local_unk_id = -1;
        vchunks[t].max_id = -1;
        vchunks[t].spiece_ascii_ok = true;
        for (int i = 0; i < 256; ++i) { vchunks[t].b2id[i] = -1; vchunks[t].bf2id[i] = -1; }
        for (int i = 0; i < 128; ++i) vchunks[t].a2id[i] = -1;
    }
    halo_run_workers(m->pool, vthr, parse_vocab_worker, vchunks, sizeof(*vchunks));

    size_t total_vocab = 0, total_arena = 0, total_raw = 0, total_raw_arena = 0, total_cp = 0;
    size_t total_guards = 0;
    int32_t max_id = -1;
    bool spiece_ascii_ok = true;
    /* Strictly increasing IDs (including across chunk boundaries) suffice
     * to prove each base ID has one spelling. Other orders still work, but
     * must use the ordinary last-pair lookup. */
    bool raw_proof = m->ignore_merges && !is_spiece;
    bool vok = true;
    for (int t = 0; t < vthr; ++t) {
        if (!vchunks[t].ok) vok = false;
        total_vocab += vchunks[t].recs.count;
        total_arena += vchunks[t].recs.arena_len;
        total_raw += vchunks[t].raw_recs.count;
        total_raw_arena += vchunks[t].raw_recs.arena_len;
        total_cp += vchunks[t].cp_len;
        total_guards += vchunks[t].guards.len;
        if (vchunks[t].unordered_ids || vchunks[t].first_id <= max_id) raw_proof = false;
        if (vchunks[t].max_id > max_id) max_id = vchunks[t].max_id;
        if (vchunks[t].local_unk_id >= 0) m->unk_id = vchunks[t].local_unk_id;
        if (!vchunks[t].spiece_ascii_ok) spiece_ascii_ok = false;
        if (vchunks[t].has_guard_nl) m->has_guard_nl = true;
        if (vchunks[t].has_guard_space) m->has_guard_space = true;
        for (int i = 0; i < 256; ++i) {
            if (vchunks[t].b2id[i] >= 0) m->byte_to_id[i] = vchunks[t].b2id[i];
            if (vchunks[t].bf2id[i] >= 0) m->byte_fallback_id[i] = vchunks[t].bf2id[i];
        }
        for (int i = 0; i < 128; ++i) {
            if (vchunks[t].a2id[i] >= 0) m->ascii_to_id[i] = vchunks[t].a2id[i];
        }
    }

    if (!vok || total_vocab == 0 || (is_spiece && total_guards > 64)) {
        goto fail_vocab;
    }
    if (is_spiece && !spiece_ascii_ok) m->mode = HALO_MODE_SPIECE_FULL;

    for (size_t i = 0; i < added.len; ++i) total_arena += added.items[i].len;
    if (total_vocab + added.len >= (1U << 30) ||
        !halo_bytes_table_init(&m->full_vocab, (uint32_t)(total_vocab + added.len), total_arena) ||
        (total_raw && !halo_bytes_table_init(&m->raw_vocab, (uint32_t)total_raw, total_raw_arena + 256U)) ||
        (total_cp && !halo_u32_table_init(&m->spiece_cp, (uint32_t)total_cp))) goto fail_vocab;
    if (total_raw >= 16384) m->raw_vocab.present = calloc(HALO_VOCAB_FILTER_BYTES, 1);

    TableBuild vocab_tables[] = {{.bytes = &m->full_vocab}, {.bytes = &m->raw_vocab, .raw = true}};
    for (int t = 0; t < vthr; ++t) {
        VocabChunk* v = &vchunks[t];
        vocab_tables[0].rows[t] = &v->recs;
        v->recs.base = m->full_vocab.arena_len;
        m->full_vocab.arena_len += (uint32_t)v->recs.arena_len;
        vocab_tables[1].rows[t] = &v->raw_recs;
        v->raw_recs.base = m->raw_vocab.arena_len;
        m->raw_vocab.arena_len += (uint32_t)v->raw_recs.arena_len;
        for (size_t i = 0; i < v->cp_len; ++i)
            halo_u32_table_insert(&m->spiece_cp, v->cp_recs[i].cp, v->cp_recs[i].id);
    }
    halo_build_tables(m->pool, vocab_tables, total_raw ? 2 : 1, vthr);

    /* Added tokens enter full_vocab but not raw_vocab. For the proof, an
     * in-range ID must retain its base spelling, and no merge may produce
     * an out-of-range ID. Initial byte symbols always come from the base. */
    const int32_t base_max_id = max_id;
    for (size_t i = 0; i < added.len; ++i) {
        if (raw_proof && added.items[i].id <= base_max_id &&
            halo_bytes_find(&m->full_vocab, added.items[i].bytes, added.items[i].len) != added.items[i].id)
            raw_proof = false;
        if (added.items[i].id > max_id) max_id = added.items[i].id;
        if (!halo_bytes_table_insert(&m->full_vocab, added.items[i].bytes, added.items[i].len,
                                     added.items[i].id)) goto fail_vocab;
    }
    m->vocab_size = max_id + 1;

    /* Build combined prefix trie (added tokens + SentencePiece guards). */
    size_t trie_count = added.len + total_guards;
    if (trie_count > 0) {
        HaloRawTrieEntry* entries = (HaloRawTrieEntry*)malloc(trie_count * sizeof(HaloRawTrieEntry));
        if (!entries) goto fail_vocab;
        size_t pos = 0;
        for (size_t i = 0; i < added.len; ++i) {
            entries[pos].bytes = added.items[i].bytes;
            entries[pos].len = added.items[i].len;
            entries[pos].token_id = added.items[i].id;
            entries[pos].flags = added.items[i].flags;
            ++pos;
        }
        for (int t = 0; t < vthr; ++t) {
            for (size_t i = 0; i < vchunks[t].guards.len; ++i) {
                entries[pos].bytes = vchunks[t].guards.items[i].bytes;
                entries[pos].len = vchunks[t].guards.items[i].len;
                entries[pos].token_id = -1;
                entries[pos].flags = HALO_TRIE_FLAG_GUARD;
                ++pos;
            }
        }
        bool tok_ok = halo_trie_build(&m->trie, entries, pos);
        free(entries);
        if (!tok_ok) goto fail_vocab;
    }

    goto free_vocab;
fail_vocab:
    vok = false;
free_vocab:
    for (int t = 0; t < vthr; ++t) {
        free_rows(&vchunks[t].recs);
        free_rows(&vchunks[t].raw_recs);
        free(vchunks[t].cp_recs);
        added_vec_free(&vchunks[t].guards);
    }
    if (!vok) goto fail;

    /* Verify ByteLevel 256 byte_to_id coverage. */
    if (!is_spiece) {
        for (int i = 0; i < 256; ++i) {
            if (m->byte_to_id[i] < 0) goto fail;
        }
    } else {
        for (int i = 0; i < 128; ++i) {
            if (m->ascii_to_id[i] < 0) {
                if (m->byte_fallback && m->byte_fallback_id[i] >= 0) {
                    m->ascii_to_id[i] = m->byte_fallback_id[i];
                } else if (m->unk_id >= 0) {
                    m->ascii_to_id[i] = m->unk_id;
                } else {
                    goto fail;
                }
            }
        }
    }

    /* 2. Parallel merges parse and striped table construction. */
    const char* mbody = mh.merges_start + 1;

    JsonReader first = {mbody, mh.merges_end};
    jr_skip_ws(&first);
    const char* msplits[HALO_BUILD_THREADS + 1];
    int mthr = split_entries(mbody, mh.merges_end, jr_peek(&first) == '[' ? '[' : '"', n_thr, msplits);
    MergeChunk mchunks[HALO_BUILD_THREADS];
    memset(mchunks, 0, sizeof(mchunks));
    for (int t = 0; t < mthr; ++t) {
        mchunks[t].lo = msplits[t];
        mchunks[t].hi = msplits[t + 1];
        mchunks[t].last = t + 1 == mthr;
        mchunks[t].vocab = &m->full_vocab;
    }
    halo_run_workers(m->pool, mthr, parse_merges_worker, mchunks, sizeof(*mchunks));

    TableBuild pairs = {.pairs = &m->merges, .cut_model = m, .spiece = is_spiece};
    uint32_t total_merges = 0;
    bool mok = true;
    for (int t = 0; t < mthr; ++t) {
        if (!mchunks[t].ok) mok = false;
        if (mchunks[t].max_merged_id > base_max_id) raw_proof = false;
        if (mchunks[t].recs.count >= (1U << 30) - total_merges) { mok = false; break; }
        pairs.rows[t] = &mchunks[t].recs;
        mchunks[t].recs.base = total_merges;
        total_merges += (uint32_t)mchunks[t].recs.count;
    }
    if (mok && total_merges) {
        mok = halo_merge_table_init(&m->merges, total_merges, (uint32_t)max_id < HALO_PAIR_ID_LIMIT);
        if (mok && !halo_build_tables(m->pool, &pairs, 1, mthr)) {
            free(m->cuts);
            m->cuts = NULL;
            halo_merge_table_free(&m->merges);
            mok = halo_merge_table_init(&m->merges, total_merges, false);
            if (mok) mok = halo_build_tables(m->pool, &pairs, 1, mthr);
        }
        m->merges.size = total_merges;
    }
    for (int t = 0; t < mthr; ++t) free_rows(&mchunks[t].recs);
    if (!mok) goto fail;
    m->raw_miss_no_single = raw_proof;

    strbuf_free(&pinfo.regex);
    added_vec_free(&added);
    strbuf_free(&mh.model_type);
    strbuf_free(&mh.unk_token);
    return m;

fail:
    strbuf_free(&pinfo.regex);
    added_vec_free(&added);
    strbuf_free(&mh.model_type);
    strbuf_free(&mh.unk_token);
    halo_bpe_free(m);
    return NULL;
}

void* halo_bpe_load_file(const char* path, int compile_threads) {
    if (!path || !path[0]) return NULL;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        return NULL;
    }
    size_t sz = (size_t)st.st_size;
    /* Fault input pages from the parallel readers, not a serial prefault pass. */
    void* mapped = mmap(NULL, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) return NULL;
    void* res = halo_bpe_load_json((const char*)mapped, sz, compile_threads);
    munmap(mapped, sz);
    return res;
}
