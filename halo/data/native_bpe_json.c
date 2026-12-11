/* TU 1: Zero-dependency RFC-8259 JSON parser & 16-thread parallel tokenizer.json loader.
 * Strictly validates model.type, normalizer, pre_tokenizer, added_tokens flags, vocab, and merges.
 */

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

static inline void jr_skip_ws(JsonReader* r) {
    while (r->cur < r->end) {
        unsigned char c = (unsigned char)*r->cur;
        if (c == ' ' || c == '\n' || c == '\r' || c == '\t') {
            ++r->cur;
        } else {
            break;
        }
    }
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
    while (p < end) {
        unsigned char c = (unsigned char)*p;
        if (c == '"') {
            *out_p = start;
            *out_len = (size_t)(p - start);
            r->cur = p + 1;
            return true;
        }
        if (c == '\\') break;
        ++p;
    }
    if (p >= end) return false;

    scratch->len = 0;
    if (!strbuf_push_bytes(scratch, start, (size_t)(p - start))) return false;
    r->cur = p;
    while (r->cur < r->end) {
        char c = *r->cur++;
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
                    }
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

static bool jr_read_int64(JsonReader* r, int64_t* out) {
    jr_skip_ws(r);
    if (r->cur >= r->end) return false;
    bool neg = false;
    if (*r->cur == '-') {
        neg = true;
        ++r->cur;
    }
    if (r->cur >= r->end || *r->cur < '0' || *r->cur > '9') return false;
    uint64_t v = 0;
    while (r->cur < r->end && *r->cur >= '0' && *r->cur <= '9') {
        v = v * 10ULL + (uint64_t)(*r->cur - '0');
        ++r->cur;
    }
    *out = neg ? -(int64_t)v : (int64_t)v;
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
static const char* find_pretty_block_end(const char* open_ptr, const char* end, char close_ch) {
    if (open_ptr >= end) return NULL;
    /* Check if pretty-printed: open_ptr + 1 has '\n' followed by indentation spaces. */
    const char* p = open_ptr + 1;
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r')) ++p;
    if (p >= end || *p != '\n') return NULL;
    /* Determine line indent of open_ptr's closing bracket: indent of first child minus 2 spaces. */
    const char* line_start = open_ptr;
    while (line_start > open_ptr - 64 && *(line_start - 1) != '\n') --line_start;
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
        while (cur > p + base_indent + 1) {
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
        int64_t tid = -1;
        content.len = 0;
        bool single_word = false, lstrip = false, rstrip = false, normalized = false, special = false;
        for (;;) {
            jr_skip_ws(r);
            if (jr_peek(r) == '}') { ++r->cur; break; }
            if (!jr_read_string(r, &k) || !jr_expect(r, ':')) { ok = false; break; }
            if (strbuf_eq(&k, "id")) {
                if (!jr_read_int64(r, &tid)) { ok = false; break; }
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
            if (!added_vec_push(out, content.data, content.len, (int32_t)tid, flags)) {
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
            const char* fast_end = find_pretty_block_end(r->cur, r->end, '}');
            if (fast_end) {
                mh->vocab_end = fast_end;
                r->cur = fast_end + 1;
            } else {
                if (!jr_skip_value(r)) { ok = false; break; }
                mh->vocab_end = r->cur - 1;
            }
        } else if (strbuf_eq(&k, "merges")) {
            mh->merges_start = r->cur;
            const char* fast_end = find_pretty_block_end(r->cur, r->end, ']');
            if (fast_end) {
                mh->merges_end = fast_end;
                r->cur = fast_end + 1;
            } else {
                if (!jr_skip_value(r)) { ok = false; break; }
                mh->merges_end = r->cur - 1;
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

/* -------------------------------------------------------------------------
 * 16-thread Parallel Vocab & Merges Loaders
 * ------------------------------------------------------------------------- */

typedef struct {
    uint64_t hash;
    uint32_t off;
    uint32_t len;
    int32_t id;
} VocabRec;

typedef struct {
    uint32_t cp;
    int32_t id;
} CpIdRec;

typedef struct {
    const char* lo;
    const char* hi;
    const char* unk_ptr;
    size_t unk_len;
    bool is_spiece;
    bool ignore_merges;

    uint8_t* arena;
    size_t arena_len;
    size_t arena_cap;
    VocabRec* recs;
    size_t recs_len;
    size_t recs_cap;

    uint8_t* raw_arena;
    size_t raw_arena_len;
    size_t raw_arena_cap;
    VocabRec* raw_recs;
    size_t raw_recs_len;
    size_t raw_recs_cap;

    CpIdRec* cp_recs;
    size_t cp_len;
    size_t cp_cap;

    AddedVec guards;
    int32_t b2id[256];
    int32_t a2id[128];
    int32_t bf2id[256];
    int32_t local_unk_id;
    int32_t max_id;
    bool spiece_ascii_ok;
    bool has_guard_nl;
    bool has_guard_space;
    bool ok;
} VocabChunk;

static bool vchunk_push_rec(
    uint8_t** arena, size_t* alen, size_t* acap,
    VocabRec** recs, size_t* rlen, size_t* rcap,
    const uint8_t* p, size_t n, int32_t id
) {
    if (*alen + n > *acap) {
        size_t nc = *acap < 4096 ? 4096 : *acap * 2U;
        while (nc < *alen + n) nc *= 2U;
        uint8_t* na = (uint8_t*)realloc(*arena, nc);
        if (!na) return false;
        *arena = na;
        *acap = nc;
    }
    if (*rlen >= *rcap) {
        size_t nc = *rcap < 256 ? 256 : *rcap * 2U;
        VocabRec* nr = (VocabRec*)realloc(*recs, nc * sizeof(VocabRec));
        if (!nr) return false;
        *recs = nr;
        *rcap = nc;
    }
    uint32_t off = (uint32_t)*alen;
    if (n > 0) memcpy(*arena + off, p, n);
    *alen += n;
    VocabRec* rec = &(*recs)[(*rlen)++];
    rec->hash = halo_hash_bytes64(p, n);
    rec->off = off;
    rec->len = (uint32_t)n;
    rec->id = id;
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
    vc->arena_cap = approx * 8U;
    vc->arena = (uint8_t*)malloc(vc->arena_cap);
    vc->recs_cap = approx;
    vc->recs = (VocabRec*)malloc(vc->recs_cap * sizeof(VocabRec));
    if (!vc->arena || !vc->recs) {
        vc->ok = false;
        return NULL;
    }
    StrBuf scratch, guard_buf;
    strbuf_init(&scratch, 128);
    strbuf_init(&guard_buf, 64);
    uint8_t raw_tmp[1024];

    vc->ok = true;
    for (;;) {
        jr_skip_ws(&lr);
        if (lr.cur >= lr.end || *lr.cur == '}') break;
        const char* tok_p = NULL;
        size_t tlen = 0;
        int64_t id_val = 0;
        if (!jr_read_str_view(&lr, &tok_p, &tlen, &scratch) || !jr_expect(&lr, ':') || !jr_read_int64(&lr, &id_val)) {
            vc->ok = false;
            break;
        }
        int32_t id = (int32_t)id_val;
        if (id > vc->max_id) vc->max_id = id;
        const uint8_t* tp = (const uint8_t*)tok_p;
        if (!vchunk_push_rec(&vc->arena, &vc->arena_len, &vc->arena_cap,
                             &vc->recs, &vc->recs_len, &vc->recs_cap, tp, tlen, id)) {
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
                        if (!vchunk_push_rec(&vc->raw_arena, &vc->raw_arena_len, &vc->raw_arena_cap,
                                             &vc->raw_recs, &vc->raw_recs_len, &vc->raw_recs_cap,
                                             raw_tmp, rlen, id)) {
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
        jr_skip_ws(&lr);
        if (lr.cur >= lr.end || *lr.cur == '}') break;
        if (*lr.cur != ',') {
            vc->ok = false;
            break;
        }
        ++lr.cur;
        jr_skip_ws(&lr);
        if (lr.cur < lr.end && *lr.cur == '}') {
            vc->ok = false;
            break;
        }
    }
    strbuf_free(&scratch);
    strbuf_free(&guard_buf);
    return NULL;
}

typedef struct {
    uint64_t key;
    uint32_t rank;
    int32_t merged;
} MergeRec;

typedef struct {
    const char* lo;
    const char* hi;
    const HaloBytesTable* vocab;
    MergeRec* recs;
    size_t len;
    size_t cap;
    bool ok;
} MergeChunk;

static bool mchunk_push(MergeChunk* mc, int32_t left, int32_t right, int32_t merged) {
    if (mc->len >= mc->cap) {
        size_t nc = mc->cap < 512 ? 512 : mc->cap * 2U;
        MergeRec* np = (MergeRec*)realloc(mc->recs, nc * sizeof(MergeRec));
        if (!np) return false;
        mc->recs = np;
        mc->cap = nc;
    }
    mc->recs[mc->len].key = ((uint64_t)(uint32_t)left << 32) | (uint32_t)right;
    mc->recs[mc->len].rank = (uint32_t)mc->len;
    mc->recs[mc->len].merged = merged;
    mc->len++;
    return true;
}

static void* parse_merges_worker(void* arg) {
    MergeChunk* mc = (MergeChunk*)arg;
    JsonReader lr = {mc->lo, mc->hi};
    size_t approx = (size_t)(mc->hi - mc->lo) / 28U + 64U;
    mc->cap = approx;
    mc->recs = (MergeRec*)malloc(mc->cap * sizeof(MergeRec));
    if (!mc->recs) { mc->ok = false; return NULL; }

    StrBuf s1, s2, joined;
    strbuf_init(&s1, 64);
    strbuf_init(&s2, 64);
    strbuf_init(&joined, 128);
    mc->ok = true;

    for (;;) {
        jr_skip_ws(&lr);
        if (lr.cur >= lr.end || *lr.cur == ']') break;
        const char* p1 = NULL;
        const char* p2 = NULL;
        size_t n1 = 0, n2 = 0;
        if (*lr.cur == '[') {
            ++lr.cur;
            if (!jr_read_str_view(&lr, &p1, &n1, &s1) || !jr_expect(&lr, ',') ||
                !jr_read_str_view(&lr, &p2, &n2, &s2) || !jr_expect(&lr, ']')) {
                mc->ok = false;
                break;
            }
        } else if (*lr.cur == '"') {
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
        } else {
            mc->ok = false;
            break;
        }

        int32_t lid = halo_bytes_find(mc->vocab, (const uint8_t*)p1, n1);
        int32_t rid = halo_bytes_find(mc->vocab, (const uint8_t*)p2, n2);
        if (lid >= 0 && rid >= 0) {
            joined.len = 0;
            strbuf_push_bytes(&joined, p1, n1);
            strbuf_push_bytes(&joined, p2, n2);
            int32_t mid = halo_bytes_find(mc->vocab, (const uint8_t*)joined.data, joined.len);
            if (mid >= 0) {
                if (!mchunk_push(mc, lid, rid, mid)) {
                    mc->ok = false;
                    break;
                }
            }
        }
        jr_skip_ws(&lr);
        if (lr.cur >= lr.end || *lr.cur == ']') break;
        if (*lr.cur != ',') {
            mc->ok = false;
            break;
        }
        ++lr.cur;
        jr_skip_ws(&lr);
        if (lr.cur < lr.end && *lr.cur == ']') {
            mc->ok = false;
            break;
        }
    }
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
    if (n_thr > 32) n_thr = 32;
    if (n_thr < 1) n_thr = 1;

    /* 1. Parallel vocab parse */
    const char* vbody = mh.vocab_start;
    while (vbody < mh.vocab_end && *vbody != '{') ++vbody;
    if (vbody >= mh.vocab_end) goto fail;
    ++vbody;

    const char* vsplits[33];
    int vthr = 1;
    vsplits[0] = vbody;
    size_t vlen = (size_t)(mh.vocab_end - vbody);
    if (n_thr > 1 && vlen >= 32768U && memchr(vbody, '\n', vlen < 128 ? vlen : 128) != NULL) {
        int s = 1;
        for (int t = 1; t < n_thr; ++t) {
            const char* cur = vbody + (vlen * (size_t)t) / (size_t)n_thr;
            if (cur <= vsplits[s - 1]) continue;
            while (cur < mh.vocab_end) {
                const char* nl = (const char*)memchr(cur, '\n', (size_t)(mh.vocab_end - cur));
                if (!nl) break;
                const char* q = nl + 1;
                while (q < mh.vocab_end && (*q == ' ' || *q == '\t' || *q == '\r')) ++q;
                if (q < mh.vocab_end && *q == '"') {
                    if (q > vsplits[s - 1]) vsplits[s++] = q;
                    break;
                }
                cur = nl + 1;
            }
        }
        vsplits[s] = mh.vocab_end;
        vthr = s;
    } else {
        vsplits[1] = mh.vocab_end;
    }

    VocabChunk vchunks[32];
    memset(vchunks, 0, sizeof(vchunks));
    pthread_t th[32];
    for (int t = 0; t < vthr; ++t) {
        vchunks[t].lo = vsplits[t];
        vchunks[t].hi = vsplits[t + 1];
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
    if (vthr == 1) {
        parse_vocab_worker(&vchunks[0]);
    } else {
        for (int t = 0; t < vthr; ++t) pthread_create(&th[t], NULL, parse_vocab_worker, &vchunks[t]);
        for (int t = 0; t < vthr; ++t) pthread_join(th[t], NULL);
    }

    size_t total_vocab = 0, total_arena = 0, total_raw = 0, total_raw_arena = 0, total_cp = 0;
    size_t total_guards = 0;
    int32_t max_id = -1;
    bool spiece_ascii_ok = true;
    bool vok = true;
    for (int t = 0; t < vthr; ++t) {
        if (!vchunks[t].ok) vok = false;
        total_vocab += vchunks[t].recs_len;
        total_arena += vchunks[t].arena_len;
        total_raw += vchunks[t].raw_recs_len;
        total_raw_arena += vchunks[t].raw_arena_len;
        total_cp += vchunks[t].cp_len;
        total_guards += vchunks[t].guards.len;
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
        for (int t = 0; t < vthr; ++t) {
            free(vchunks[t].arena);
            free(vchunks[t].recs);
            free(vchunks[t].raw_arena);
            free(vchunks[t].raw_recs);
            free(vchunks[t].cp_recs);
            added_vec_free(&vchunks[t].guards);
        }
        goto fail;
    }
    if (is_spiece && !spiece_ascii_ok) m->mode = HALO_MODE_SPIECE_FULL;

    /* Populate full_vocab (for merges lookup + fast config validation). */
    if (!halo_bytes_table_init(&m->full_vocab, (uint32_t)(total_vocab + added.len), total_arena + 4096U)) {
        for (int t = 0; t < vthr; ++t) {
            free(vchunks[t].arena); free(vchunks[t].recs);
            free(vchunks[t].raw_arena); free(vchunks[t].raw_recs);
            free(vchunks[t].cp_recs); added_vec_free(&vchunks[t].guards);
        }
        goto fail;
    }
    if (m->ignore_merges && total_raw > 0) {
        if (!halo_bytes_table_init(&m->raw_vocab, (uint32_t)total_raw, total_raw_arena + 256U)) {
            for (int t = 0; t < vthr; ++t) {
                free(vchunks[t].arena); free(vchunks[t].recs);
                free(vchunks[t].raw_arena); free(vchunks[t].raw_recs);
                free(vchunks[t].cp_recs); added_vec_free(&vchunks[t].guards);
            }
            goto fail;
        }
    }
    if (is_spiece && total_cp > 0) {
        if (!halo_u32_table_init(&m->spiece_cp, (uint32_t)total_cp)) {
            for (int t = 0; t < vthr; ++t) {
                free(vchunks[t].arena); free(vchunks[t].recs);
                free(vchunks[t].raw_arena); free(vchunks[t].raw_recs);
                free(vchunks[t].cp_recs); added_vec_free(&vchunks[t].guards);
            }
            goto fail;
        }
    }

    /* Fast bulk arena copy + sequential hash insert (zero atomic MESI cache-line bouncing!). */
    uint32_t fv_mask = m->full_vocab.mask;
    HaloBytesSlot* fv_slots = m->full_vocab.slots;
    for (int t = 0; t < vthr; ++t) {
        uint32_t base_off = m->full_vocab.arena_len;
        if (vchunks[t].arena_len > 0) {
            memcpy(m->full_vocab.arena + base_off, vchunks[t].arena, vchunks[t].arena_len);
            m->full_vocab.arena_len += (uint32_t)vchunks[t].arena_len;
        }
        for (size_t i = 0; i < vchunks[t].recs_len; ++i) {
            VocabRec rec = vchunks[t].recs[i];
            uint32_t off = base_off + rec.off;
            uint32_t idx = (uint32_t)rec.hash & fv_mask;
            for (;;) {
                HaloBytesSlot* s = &fv_slots[idx];
                if (s->id < 0) {
                    s->hash = rec.hash;
                    s->off = off;
                    s->len = rec.len;
                    s->id = rec.id;
                    break;
                }
                if (s->hash == rec.hash && s->len == rec.len &&
                    memcmp(m->full_vocab.arena + s->off, m->full_vocab.arena + off, rec.len) == 0) {
                    s->id = rec.id;
                    break;
                }
                idx = (idx + 1U) & fv_mask;
            }
        }
        if (m->ignore_merges && vchunks[t].raw_recs_len > 0) {
            uint32_t rbase = m->raw_vocab.arena_len;
            memcpy(m->raw_vocab.arena + rbase, vchunks[t].raw_arena, vchunks[t].raw_arena_len);
            m->raw_vocab.arena_len += (uint32_t)vchunks[t].raw_arena_len;
            uint32_t rmask = m->raw_vocab.mask;
            HaloBytesSlot* rslots = m->raw_vocab.slots;
            for (size_t i = 0; i < vchunks[t].raw_recs_len; ++i) {
                VocabRec rec = vchunks[t].raw_recs[i];
                uint32_t off = rbase + rec.off;
                uint32_t idx = (uint32_t)rec.hash & rmask;
                while (rslots[idx].id >= 0) idx = (idx + 1U) & rmask;
                rslots[idx].hash = rec.hash;
                rslots[idx].off = off;
                rslots[idx].len = rec.len;
                rslots[idx].id = rec.id;
            }
        }
        if (is_spiece) {
            for (size_t i = 0; i < vchunks[t].cp_len; ++i) {
                halo_u32_table_insert(&m->spiece_cp, vchunks[t].cp_recs[i].cp, vchunks[t].cp_recs[i].id);
            }
        }
    }

    /* Insert added tokens into full_vocab & compute total vocab_size (matching HF get_vocab_size(True)). */
    for (size_t i = 0; i < added.len; ++i) {
        if (added.items[i].id > max_id) max_id = added.items[i].id;
        halo_bytes_table_insert(&m->full_vocab, added.items[i].bytes, added.items[i].len, added.items[i].id);
    }
    m->vocab_size = max_id + 1;

    /* Build combined prefix trie (added tokens + SentencePiece guards). */
    size_t trie_count = added.len + total_guards;
    if (trie_count > 0) {
        HaloRawTrieEntry* entries = (HaloRawTrieEntry*)malloc(trie_count * sizeof(HaloRawTrieEntry));
        if (!entries) {
            for (int t = 0; t < vthr; ++t) {
                free(vchunks[t].arena); free(vchunks[t].recs);
                free(vchunks[t].raw_arena); free(vchunks[t].raw_recs);
                free(vchunks[t].cp_recs); added_vec_free(&vchunks[t].guards);
            }
            goto fail;
        }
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
        if (!tok_ok) {
            for (int t = 0; t < vthr; ++t) {
                free(vchunks[t].arena); free(vchunks[t].recs);
                free(vchunks[t].raw_arena); free(vchunks[t].raw_recs);
                free(vchunks[t].cp_recs); added_vec_free(&vchunks[t].guards);
            }
            goto fail;
        }
    }

    for (int t = 0; t < vthr; ++t) {
        free(vchunks[t].arena);
        free(vchunks[t].recs);
        free(vchunks[t].raw_arena);
        free(vchunks[t].raw_recs);
        free(vchunks[t].cp_recs);
        added_vec_free(&vchunks[t].guards);
    }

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

    /* 2. Parallel merges parse + parallel lock-free insert into HaloMergeTable */
    const char* mbody = mh.merges_start;
    while (mbody < mh.merges_end && *mbody != '[') ++mbody;
    if (mbody >= mh.merges_end) goto fail;
    ++mbody;

    const char* mfirst = mbody;
    while (mfirst < mh.merges_end && (*mfirst == ' ' || *mfirst == '\t' || *mfirst == '\r' || *mfirst == '\n')) ++mfirst;
    bool merges_are_arrays = (mfirst < mh.merges_end && *mfirst == '[');

    const char* msplits[33];
    int mthr = 1;
    msplits[0] = mbody;
    size_t mlen = (size_t)(mh.merges_end - mbody);
    if (n_thr > 1 && mlen >= 32768U && memchr(mbody, '\n', mlen < 128 ? mlen : 128) != NULL) {
        int s = 1;
        char target_ch = merges_are_arrays ? '[' : '"';
        for (int t = 1; t < n_thr; ++t) {
            const char* cur = mbody + (mlen * (size_t)t) / (size_t)n_thr;
            if (cur <= msplits[s - 1]) continue;
            while (cur < mh.merges_end) {
                const char* nl = (const char*)memchr(cur, '\n', (size_t)(mh.merges_end - cur));
                if (!nl) break;
                const char* q = nl + 1;
                while (q < mh.merges_end && (*q == ' ' || *q == '\t' || *q == '\r')) ++q;
                if (q < mh.merges_end && *q == target_ch) {
                    if (q > msplits[s - 1]) msplits[s++] = q;
                    break;
                }
                cur = nl + 1;
            }
        }
        msplits[s] = mh.merges_end;
        mthr = s;
    } else {
        msplits[1] = mh.merges_end;
    }

    MergeChunk mchunks[32];
    memset(mchunks, 0, sizeof(mchunks));
    for (int t = 0; t < mthr; ++t) {
        mchunks[t].lo = msplits[t];
        mchunks[t].hi = msplits[t + 1];
        mchunks[t].vocab = &m->full_vocab;
    }
    if (mthr == 1) {
        parse_merges_worker(&mchunks[0]);
    } else {
        for (int t = 0; t < mthr; ++t) pthread_create(&th[t], NULL, parse_merges_worker, &mchunks[t]);
        for (int t = 0; t < mthr; ++t) pthread_join(th[t], NULL);
    }

    uint32_t rank_bases[32];
    uint32_t total_merges = 0;
    bool mok = true;
    for (int t = 0; t < mthr; ++t) {
        if (!mchunks[t].ok) mok = false;
        rank_bases[t] = total_merges;
        total_merges += (uint32_t)mchunks[t].len;
    }
    if (!mok || !halo_merge_table_init(&m->merges, total_merges)) {
        for (int t = 0; t < mthr; ++t) free(mchunks[t].recs);
        goto fail;
    }
    m->merges.size = total_merges;
    if (total_merges > 0) {
        /* Sequential fill into flat merge table avoids 16-core atomic CAS cache-line ping-pong on EPYC. */
        HaloMergeSlot* mslots = m->merges.slots;
        uint32_t mmask = m->merges.mask;
        for (int c = 0; c < mthr; ++c) {
            uint32_t base_rank = rank_bases[c];
            const MergeRec* recs = mchunks[c].recs;
            size_t n = mchunks[c].len;
            for (size_t i = 0; i < n; ++i) {
                uint64_t key = recs[i].key;
                uint32_t rank = base_rank + recs[i].rank;
                int32_t merged = recs[i].merged;
                uint32_t idx = (uint32_t)halo_hash_pair64(key) & mmask;
                for (;;) {
                    HaloMergeSlot* s = &mslots[idx];
                    if (s->key == UINT64_MAX) {
                        s->key = key;
                        s->rank = rank;
                        s->merged = merged;
                        break;
                    }
                    if (s->key == key) {
                        if (rank < s->rank) { s->rank = rank; s->merged = merged; }
                        break;
                    }
                    idx = (idx + 1U) & mmask;
                }
            }
        }
    }
    for (int t = 0; t < mthr; ++t) free(mchunks[t].recs);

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
    int mflags = MAP_PRIVATE;
#if defined(__linux__) && defined(MAP_POPULATE)
    mflags |= MAP_POPULATE;
#endif
    void* mapped = mmap(NULL, sz, PROT_READ, mflags, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) return NULL;
    void* res = halo_bpe_load_json((const char*)mapped, sz, compile_threads);
    munmap(mapped, sz);
    return res;
}
