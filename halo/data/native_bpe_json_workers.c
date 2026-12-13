/* Parallel tokenizer.json vocab and merges workers (compiled at -Og). */

#include "native_bpe_json_internal.h"

static const uint8_t kSpieceSpace[3] = {0xE2, 0x96, 0x81}; /* U+2581 */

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

HALO_INTERNAL void* halo_parse_vocab_worker(void* arg) {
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
                int hv = jr_hex_digit((char)tp[3]);
                int lv = jr_hex_digit((char)tp[4]);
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
                    halo_added_vec_push(&vc->guards, guard_buf.data, guard_buf.len, -1, HALO_TRIE_FLAG_GUARD);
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

static HALO_ALWAYS_INLINE bool mchunk_push(MergeChunk* mc, int32_t left, int32_t right, int32_t merged) {
    uint64_t key = ((uint64_t)(uint32_t)left << 32) | (uint32_t)right;
    if (merged > mc->max_merged_id) mc->max_merged_id = merged;
    uint32_t rank = (uint32_t)mc->recs.count;
    HaloMergeSlot* r = append_record(&mc->recs, halo_hash_pair64(key), sizeof(*r));
    if (!r) return false;
    *r = (HaloMergeSlot){.key = key, .rank = rank, .merged = merged};
    return true;
}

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
typedef struct {
    HaloJsonBytes16 bytes;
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
    HaloJsonBytes16 bytes;
    memcpy(&bytes, p, 16);
    unsigned diff = (unsigned)__builtin_ia32_pmovmskb128((HaloJsonBytes16)(bytes != sep->bytes));
    return !(diff & sep->mask);
}

static HALO_ALWAYS_INLINE unsigned plain_length(const char* p) {
    HaloJsonBytes16 bytes;
    memcpy(&bytes, p, 16);
    HaloJsonBytes16 stop = (HaloJsonBytes16)((bytes == '"') | (bytes == '\\') | ((bytes & (char)0xe0) == 0));
    return (unsigned)__builtin_ctz(0x10000U | (unsigned)__builtin_ia32_pmovmskb128(stop));
}

static HALO_ALWAYS_INLINE bool read_plain_pair(JsonReader* r, const PairLayout* fmt,
                                               const char** p1, size_t* n1, const char** p2, size_t* n2) {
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

HALO_INTERNAL void* halo_parse_merges_worker(void* arg) {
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
