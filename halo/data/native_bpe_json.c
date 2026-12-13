/* Parse top-level tokenizer.json sections (normalizer, pre_tokenizer, added_tokens, model header). */

#include "native_bpe_json_internal.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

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
        int d = jr_hex_digit(r->cur[i]);
        if (d < 0) return false;
        v = (v << 4) | (uint32_t)d;
    }
    r->cur += 4;
    *out = v;
    return true;
}

HALO_INTERNAL bool halo_jr_decode_escaped_str(
    JsonReader* r, const char* start, const char* p, const char** out_p, size_t* out_len, StrBuf* scratch
) {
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

static const char* find_pretty_block_end(const char* begin, const char* open_ptr, const char* end, char close_ch) {
    if (open_ptr >= end) return NULL;
    const char* p = open_ptr + 1;
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r')) ++p;
    if (p >= end || *p != '\n') return NULL;
    const char* line_start = open_ptr;
    while (line_start > begin && open_ptr - line_start < 64 && line_start[-1] != '\n') --line_start;
    size_t base_indent = 0;
    while (line_start + base_indent < open_ptr && line_start[base_indent] == ' ') ++base_indent;
    if (close_ch == '}') {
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
    return ok;
}

HALO_INTERNAL void halo_added_vec_free(AddedVec* v) {
    for (size_t i = 0; i < v->len; ++i) free(v->items[i].bytes);
    free(v->items);
    memset(v, 0, sizeof(*v));
}

HALO_INTERNAL bool halo_added_vec_push(AddedVec* v, const char* s, size_t n, int32_t id, uint8_t flags) {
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
            if (!halo_added_vec_push(out, content.data, content.len, tid, flags)) {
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

HALO_INTERNAL bool halo_jr_parse_sections(
    const char* json_bytes, size_t json_len, int* out_norm, PreTokInfo* pinfo, AddedVec* added, ModelHeader* mh
) {
    JsonReader r = {json_bytes, json_bytes + json_len};
    StrBuf k;
    strbuf_init(&k, 64);
    bool parse_ok = jr_expect(&r, '{');
    while (parse_ok) {
        jr_skip_ws(&r);
        if (jr_peek(&r) == '}') { ++r.cur; break; }
        if (!jr_read_string(&r, &k) || !jr_expect(&r, ':')) { parse_ok = false; break; }
        if (strbuf_eq(&k, "normalizer")) {
            parse_ok = parse_normalizer(&r, out_norm);
        } else if (strbuf_eq(&k, "pre_tokenizer")) {
            parse_ok = parse_pre_tokenizer(&r, pinfo);
        } else if (strbuf_eq(&k, "added_tokens")) {
            parse_ok = parse_added_tokens(&r, added);
        } else if (strbuf_eq(&k, "model")) {
            parse_ok = parse_model_header(&r, mh);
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
    return parse_ok;
}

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

    bool parse_ok = halo_jr_parse_sections(json_bytes, json_len, &m->normalizer, &pinfo, &added, &mh);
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

    if (m->has_complex_added) goto fail;

    const bool is_spiece = (m->mode == HALO_MODE_SPIECE_ASCII || m->mode == HALO_MODE_SPIECE_FULL);
    int n_thr = compile_threads > 0 ? compile_threads : 16;
    if (n_thr > HALO_BUILD_THREADS) n_thr = HALO_BUILD_THREADS;
    m->pool = halo_pool_create(n_thr);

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
    halo_run_workers(m->pool, vthr, halo_parse_vocab_worker, vchunks, sizeof(*vchunks));

    size_t total_vocab = 0, total_arena = 0, total_raw = 0, total_raw_arena = 0, total_cp = 0;
    size_t total_guards = 0;
    int32_t max_id = -1;
    bool spiece_ascii_ok = true;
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
        halo_free_rows(&vchunks[t].recs);
        halo_free_rows(&vchunks[t].raw_recs);
        free(vchunks[t].cp_recs);
        halo_added_vec_free(&vchunks[t].guards);
    }
    if (!vok) goto fail;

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
    halo_run_workers(m->pool, mthr, halo_parse_merges_worker, mchunks, sizeof(*mchunks));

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
    for (int t = 0; t < mthr; ++t) halo_free_rows(&mchunks[t].recs);
    if (!mok) goto fail;
    m->raw_miss_no_single = raw_proof;

    strbuf_free(&pinfo.regex);
    halo_added_vec_free(&added);
    strbuf_free(&mh.model_type);
    strbuf_free(&mh.unk_token);
    return m;

fail:
    strbuf_free(&pinfo.regex);
    halo_added_vec_free(&added);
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
    void* mapped = mmap(NULL, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) return NULL;
    void* res = halo_bpe_load_json((const char*)mapped, sz, compile_threads);
    munmap(mapped, sz);
    return res;
}
