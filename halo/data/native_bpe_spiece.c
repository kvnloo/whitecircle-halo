/* TU 4: Hot SentencePiece BPE scanner (Gemma 4 / Llama SentencePiece).
 * Handles both MODE_SPIECE_ASCII and MODE_SPIECE_FULL with direct in-C11 unsplit
 * segment encoding on guarded lines/literal U+2581 (zero Rust fallback!).
 */

#include "native_bpe_internal.h"

#if defined(__SSE2__)
typedef uint8_t halo_sp_v16u8 __attribute__((vector_size(16)));
typedef char halo_sp_v16i8 __attribute__((vector_size(16)));
#endif
#if defined(__AVX2__)
typedef uint8_t halo_sp_v32u8 __attribute__((vector_size(32)));
typedef char halo_sp_v32i8 __attribute__((vector_size(32)));
#endif

static inline size_t sp_find_next_trigger(
    const uint8_t* s, size_t pos, size_t len, const HaloPrefixTrie* trie, bool check_e2
) {
#if defined(__AVX2__)
    const int nfast = trie->has_entries ? trie->num_fast_starters : 0;
    if (nfast >= 0 && nfast <= 3) {
        uint8_t trig[4];
        int nt = 0;
        for (int i = 0; i < nfast; ++i) trig[nt++] = trie->fast_starters[i];
        if (check_e2) trig[nt++] = 0xE2U;
        if (nt > 0) {
            halo_sp_v32u8 f0 = (halo_sp_v32u8){0} + trig[0];
            halo_sp_v32u8 f1 = (halo_sp_v32u8){0} + trig[nt > 1 ? 1 : 0];
            halo_sp_v32u8 f2 = (halo_sp_v32u8){0} + trig[nt > 2 ? 2 : 0];
            halo_sp_v32u8 f3 = (halo_sp_v32u8){0} + trig[nt > 3 ? 3 : 0];
            while (pos + 32 <= len) {
                halo_sp_v32u8 chunk;
                memcpy(&chunk, s + pos, 32);
                halo_sp_v32i8 m = (halo_sp_v32i8)(chunk == f0);
                if (nt > 1) m |= (halo_sp_v32i8)(chunk == f1);
                if (nt > 2) m |= (halo_sp_v32i8)(chunk == f2);
                if (nt > 3) m |= (halo_sp_v32i8)(chunk == f3);
                uint32_t mask = (uint32_t)__builtin_ia32_pmovmskb256(m);
                if (HALO_UNLIKELY(mask != 0U)) return pos + (size_t)__builtin_ctz(mask);
                pos += 32;
            }
        }
    }
#endif
    const uint8_t* starters = trie->starters;
    const bool has_t = trie->has_entries;
    while (pos < len) {
        uint8_t b = s[pos];
        if ((check_e2 && b == 0xE2U) || (has_t && starters[b])) return pos;
        ++pos;
    }
    return len;
}

static inline size_t sp_scan_alpha_16(const uint8_t* s, size_t pos, size_t len) {
#if defined(__SSE2__)
    const halo_sp_v16u8 v_or = {0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20};
    const halo_sp_v16u8 v_a = {'a','a','a','a','a','a','a','a','a','a','a','a','a','a','a','a'};
    const halo_sp_v16u8 v_26 = {26,26,26,26,26,26,26,26,26,26,26,26,26,26,26,26};
    while (pos + 16 <= len) {
        halo_sp_v16u8 chunk;
        memcpy(&chunk, s + pos, 16);
        halo_sp_v16u8 diff = (chunk | v_or) - v_a;
        halo_sp_v16i8 cmp = (halo_sp_v16i8)(diff < v_26);
        uint32_t mask = (uint32_t)__builtin_ia32_pmovmskb128(cmp);
        if (HALO_LIKELY(mask != 0xFFFFU)) {
            return pos + (size_t)__builtin_ctz(~mask);
        }
        pos += 16;
    }
#endif
    while (pos < len && (uint8_t)((s[pos] | 0x20U) - 'a') < 26U) ++pos;
    return pos;
}

static inline bool contains_literal_spiece_space(const uint8_t* s, size_t len) {
    size_t pos = 0;
    while (pos + 2 < len) {
        const uint8_t* hit = (const uint8_t*)memchr(s + pos, 0xE2, len - pos - 2);
        if (!hit) return false;
        size_t idx = (size_t)(hit - s);
        if (s[idx + 1] == 0x96 && s[idx + 2] == 0x81) return true;
        pos = idx + 1;
    }
    return false;
}

static inline void encode_spiece_piece(
    const HaloBpeModel* model,
    const uint8_t* p,
    size_t len,
    bool is_ascii,
    const uint8_t* buf_end,
    HaloThreadScratch* sc,
    HaloTokenBuf* dst
) {
    if (HALO_UNLIKELY(len == 0)) return;
    if (len == 1 && is_ascii && !model->ignore_merges) {
        halo_tokbuf_push1(dst, model->ascii_to_id[p[0]]);
        return;
    }
    if (HALO_LIKELY(len <= 8)) {
        uint64_t raw = halo_load_u64_fast(p, len, buf_end);
        if (HALO_LIKELY(sc->use_cache)) {
            uint32_t slot_idx = (uint32_t)((raw * 0x9e3779b97f4a7c15ULL) >> 48) & HALO_L1_CACHE_MASK;
            const HaloInlineSlot* slot = &sc->inline_cache[slot_idx];
            uint32_t meta = slot->meta;
            if (HALO_LIKELY(slot->tag == raw && (meta >> 28) == (uint32_t)len)) {
                uint32_t mode = (meta >> 24) & 0xFU;
                if (HALO_LIKELY(mode == 1U)) {
                    halo_tokbuf_push1(dst, (int32_t)slot->val_or_off);
                } else if (mode == 2U) {
                    halo_tokbuf_push2(dst, (int32_t)slot->val_or_off, (int32_t)(meta & 0xFFFFFFU));
                } else {
                    halo_tokbuf_pushn(dst, sc->val_arena + slot->val_or_off, meta & 0xFFFFFFU);
                }
                return;
            }
            halo_encode_spiece_miss(model, p, len, is_ascii, raw, slot_idx, sc, dst);
            return;
        }
        halo_encode_spiece_miss(model, p, len, is_ascii, raw, 0, sc, dst);
        return;
    }
    halo_encode_spiece_long(model, p, len, is_ascii, sc, dst);
}

static HALO_NOINLINE int32_t* emit_sp_slow(
    const HaloBpeModel* model,
    const uint8_t* p,
    size_t plen,
    bool is_ascii,
    uint64_t raw,
    uint32_t sidx,
    HaloThreadScratch* sc,
    HaloTokenBuf* dst,
    int32_t* out_p
) {
    dst->len = (size_t)(out_p - dst->data);
    if (plen <= 8U) {
        halo_encode_spiece_miss(model, p, plen, is_ascii, raw, sidx, sc, dst);
    } else {
        halo_encode_spiece_long(model, p, plen, is_ascii, sc, dst);
    }
    return dst->oom ? NULL : (dst->data + dst->len);
}

static HALO_ALWAYS_INLINE int32_t* emit_sp_hot(
    const HaloBpeModel* model,
    const uint8_t* p,
    size_t plen,
    bool is_ascii,
    const uint8_t* buf_end,
    const int32_t* restrict a2id,
    const HaloInlineSlot* restrict cache,
    const HaloFast16Slot* restrict f16_cache,
    bool ignore_merges,
    HaloThreadScratch* sc,
    HaloTokenBuf* dst,
    int32_t* out_p
) {
    if (plen == 1U && is_ascii && !ignore_merges) {
        *out_p++ = a2id[p[0]];
        return out_p;
    }
    if (HALO_LIKELY(plen <= 8U)) {
        uint64_t raw = halo_load_u64_fast(p, plen, buf_end);
        if (HALO_LIKELY(cache != NULL)) {
            uint32_t sidx = (uint32_t)((raw * 0x9e3779b97f4a7c15ULL) >> 48) & HALO_L1_CACHE_MASK;
            const HaloInlineSlot* sl = &cache[sidx];
            uint32_t meta = sl->meta;
            if (HALO_LIKELY(sl->tag == raw && (meta >> 28) == (uint32_t)plen)) {
                uint32_t mode = (meta >> 24) & 0xFU;
                if (HALO_LIKELY(mode == 1U)) {
                    *out_p++ = (int32_t)sl->val_or_off;
                } else if (mode == 2U) {
                    out_p[0] = (int32_t)sl->val_or_off;
                    out_p[1] = (int32_t)(meta & 0xFFFFFFU);
                    out_p += 2;
                } else {
                    uint32_t cnt = meta & 0xFFFFFFU;
                    memcpy(out_p, sc->val_arena + sl->val_or_off, cnt * sizeof(int32_t));
                    out_p += cnt;
                }
                return out_p;
            }
            return emit_sp_slow(model, p, plen, is_ascii, raw, sidx, sc, dst, out_p);
        }
        return emit_sp_slow(model, p, plen, is_ascii, raw, 0, sc, dst, out_p);
    }
    if (HALO_LIKELY(plen <= 16U && f16_cache != NULL)) {
        uint64_t k0;
        memcpy(&k0, p, 8);
        uint64_t k1 = halo_load_u64_fast(p + 8, plen - 8U, buf_end);
        uint64_t h = (k0 ^ (k1 * 0x9e3779b97f4a7c15ULL)) * 0xbf58476d1ce4e5b9ULL;
        uint32_t idx = (uint32_t)(h >> 49) & HALO_FAST16_MASK;
        const HaloFast16Slot* sl = &f16_cache[idx];
        uint32_t meta = sl->meta;
        if (HALO_LIKELY(sl->k0 == k0 && sl->k1 == k1 && (meta >> 27) == (uint32_t)plen)) {
            uint32_t mode = (meta >> 24) & 7U;
            if (HALO_LIKELY(mode == 1U)) {
                *out_p++ = (int32_t)sl->val_or_off;
            } else if (mode == 2U) {
                out_p[0] = (int32_t)sl->val_or_off;
                out_p[1] = (int32_t)(meta & 0xFFFFFFU);
                out_p += 2;
            } else {
                uint32_t cnt = meta & 0xFFFFFFU;
                memcpy(out_p, sc->val_arena + sl->val_or_off, cnt * sizeof(int32_t));
                out_p += cnt;
            }
            return out_p;
        }
    }
    return emit_sp_slow(model, p, plen, is_ascii, 0, 0, sc, dst, out_p);
}

/* Split an unguarded SentencePiece segment into independent cacheable pieces without
 * crossing any vocab merge boundary. Matches Wave 201 _split_space_nl_pieces bit-for-bit. */
static void tokenize_spiece_segment(
    const HaloBpeModel* model,
    const uint8_t* s,
    size_t len,
    const uint8_t* buf_end,
    bool ascii_subsplit,
    HaloThreadScratch* sc,
    HaloTokenBuf* dst
) {
    if (HALO_UNLIKELY(!halo_tokbuf_reserve(dst, len + 2))) return;
    int32_t* restrict out_p = dst->data + dst->len;
    const int32_t* restrict a2id = model->ascii_to_id;
    const HaloInlineSlot* restrict cache = sc->inline_cache;
    const HaloFast16Slot* restrict f16_cache = sc->fast16_cache;
    const bool ignore_merges = model->ignore_merges;
    size_t pos = 0;

#define EMIT_SP_HOT(start_idx, end_idx, is_asc)                                                                  \
    do {                                                                                                         \
        out_p = emit_sp_hot(                                                                                     \
            model, s + (start_idx), (end_idx) - (start_idx), (is_asc), buf_end, a2id, cache, f16_cache,          \
            ignore_merges, sc, dst, out_p                                                                        \
        );                                                                                                       \
        if (HALO_UNLIKELY(!out_p)) return;                                                                       \
    } while (0)

    while (pos < len) {
        uint8_t b0 = s[pos];
        if (b0 == '\n') {
            size_t st = pos++;
            while (pos < len && s[pos] == '\n') ++pos;
            EMIT_SP_HOT(st, pos, true);
            continue;
        }
        size_t st = pos;
        size_t sp_end = pos;
        while (sp_end < len && s[sp_end] == ' ') ++sp_end;
        if (sp_end == len || s[sp_end] == '\n') {
            EMIT_SP_HOT(st, sp_end, true);
            pos = sp_end;
            continue;
        }

        if (!ascii_subsplit) {
            size_t p = sp_end;
            bool is_ascii = true;
            while (p < len && s[p] != ' ' && s[p] != '\n') {
                if (s[p] >= 0x80U) is_ascii = false;
                ++p;
            }
            EMIT_SP_HOT(st, p, is_ascii);
            pos = p;
            continue;
        }

        /* Ultra-hot ASCII English word fast path: " word" or "word" (single-pass, zero rescan!). */
        if (HALO_LIKELY(sp_end - st <= 1 && (uint8_t)((s[sp_end] | 0x20U) - 'a') < 26U)) {
            size_t wend = sp_scan_alpha_16(s, sp_end + 1, len);
            if (HALO_LIKELY(wend == len || s[wend] == ' ' || s[wend] == '\n')) {
                EMIT_SP_HOT(st, wend, true);
                pos = wend;
                continue;
            }
            size_t p = wend;
            bool safe_ascii = true;
            while (p < len && s[p] != ' ' && s[p] != '\n') {
                uint8_t c = s[p];
                if (c >= 0x80U || c == '<' || c == '[') { safe_ascii = false; }
                ++p;
            }
            if (safe_ascii) {
                EMIT_SP_HOT(st, wend, true);
                size_t cur = wend;
                while (cur < p) {
                    uint8_t c = s[cur];
                    if ((uint8_t)((c | 0x20U) - 'a') < 26U) {
                        size_t e = sp_scan_alpha_16(s, cur + 1, p);
                        EMIT_SP_HOT(cur, e, true);
                        cur = e;
                    } else if ((uint8_t)(c - '0') < 10U) {
                        EMIT_SP_HOT(cur, cur + 1, true);
                        cur += 1;
                    } else {
                        size_t e = cur + 1;
                        while (e < p) {
                            uint8_t d = s[e];
                            if ((uint8_t)((d | 0x20U) - 'a') < 26U || (uint8_t)(d - '0') < 10U) break;
                            ++e;
                        }
                        EMIT_SP_HOT(cur, e, true);
                        cur = e;
                    }
                }
                pos = p;
                continue;
            }
            EMIT_SP_HOT(st, p, false);
            pos = p;
            continue;
        }

        size_t p = sp_end;
        bool is_ascii = true;
        bool has_bracket = false;
        while (p < len && s[p] != ' ' && s[p] != '\n') {
            uint8_t c = s[p];
            if (c >= 0x80U) is_ascii = false;
            else if (c == '<' || c == '[') has_bracket = true;
            ++p;
        }
        if (!is_ascii || has_bracket) {
            EMIT_SP_HOT(st, p, is_ascii);
            pos = p;
            continue;
        }
        size_t cur = st;
        size_t lead_end = sp_end;
        while (cur < p) {
            size_t body = (cur == st) ? lead_end : cur;
            uint8_t c = s[body];
            if ((uint8_t)((c | 0x20U) - 'a') < 26U) {
                size_t e = sp_scan_alpha_16(s, body + 1, p);
                EMIT_SP_HOT(cur, e, true);
                cur = e;
            } else if ((uint8_t)(c - '0') < 10U) {
                EMIT_SP_HOT(cur, body + 1, true);
                cur = body + 1;
            } else {
                size_t e = body + 1;
                while (e < p) {
                    uint8_t d = s[e];
                    if ((uint8_t)((d | 0x20U) - 'a') < 26U || (uint8_t)(d - '0') < 10U) break;
                    ++e;
                }
                EMIT_SP_HOT(cur, e, true);
                cur = e;
            }
        }
        pos = p;
    }
    dst->len = (size_t)(out_p - dst->data);
#undef EMIT_SP_HOT
}

static bool push_split_hit(HaloThreadScratch* sc, size_t start, size_t end, int32_t tid) {
    if (sc->split_hits_len >= sc->split_hits_cap) {
        size_t nc = sc->split_hits_cap * 2U;
        HaloSplitHit* np = (HaloSplitHit*)realloc(sc->split_hits, nc * sizeof(HaloSplitHit));
        if (!np) { sc->oom = true; return false; }
        sc->split_hits = np;
        sc->split_hits_cap = nc;
    }
    sc->split_hits[sc->split_hits_len].start = start;
    sc->split_hits[sc->split_hits_len].end = end;
    sc->split_hits[sc->split_hits_len].token_id = tid;
    sc->split_hits_len++;
    return true;
}

/* Encode a line/segment that triggered a SentencePiece guard or literal U+2581:
 * splits out any non-guard added tokens, then runs exact whole-segment SentencePiece BPE in C11. */
static void encode_spiece_guarded_span(
    const HaloBpeModel* model,
    const uint8_t* seg,
    size_t len,
    bool skip_special,
    HaloThreadScratch* sc,
    HaloTokenBuf* dst
) {
    if (len == 0) return;
    if (!model->trie.has_entries) {
        halo_encode_spiece_unsplit(model, seg, len, sc, dst);
        return;
    }
    size_t cursor = 0;
    size_t scan = 0;
    const uint8_t* starters = model->trie.starters;
    while (scan < len) {
        if (!starters[seg[scan]]) {
            ++scan;
            continue;
        }
        HaloTrieMatch m = halo_trie_longest_match(&model->trie, seg + scan, len - scan, skip_special);
        if (m.length > 0 && m.token_id >= 0 && (m.flags & HALO_TRIE_FLAG_GUARD) == 0) {
            if (cursor < scan) {
                halo_encode_spiece_unsplit(model, seg + cursor, scan - cursor, sc, dst);
            }
            halo_tokbuf_push1(dst, m.token_id);
            scan += m.length;
            cursor = scan;
        } else {
            ++scan;
        }
    }
    if (cursor < len) {
        halo_encode_spiece_unsplit(model, seg + cursor, len - cursor, sc, dst);
    }
}

HALO_INTERNAL void halo_tokenize_spiece_doc(
    const HaloBpeModel* model,
    const uint8_t* doc,
    size_t len,
    const uint8_t* buf_end,
    bool skip_special,
    HaloThreadScratch* sc,
    HaloTokenBuf* dst,
    bool* out_has_fb
) {
    (void)out_has_fb;
    if (len == 0) return;
    const bool ascii_subsplit = (model->mode == HALO_MODE_SPIECE_ASCII);
    const bool check_trie = model->trie.has_entries;
    const uint8_t* starters = model->trie.starters;

    /* Fast single-pass check: if the entire doc has zero trie starters and zero 0xE2 bytes,
     * tokenize the entire doc in ONE pass with zero line-carving or rescanning! */
    if (!model->has_guard_nl) {
        size_t first_trig = sp_find_next_trigger(doc, 0, len, &model->trie, true);
        if (HALO_LIKELY(first_trig >= len)) {
            tokenize_spiece_segment(model, doc, len, buf_end, ascii_subsplit, sc, dst);
            return;
        }
    }

    /* Fast path: if any guard crosses '\n', scan whole document once. */
    if (model->has_guard_nl) {
        bool has_guard = contains_literal_spiece_space(doc, len);
        sc->split_hits_len = 0;
        if (!has_guard && check_trie) {
            size_t scan = 0;
            while (scan < len) {
                if (!starters[doc[scan]]) { ++scan; continue; }
                HaloTrieMatch m = halo_trie_longest_match(&model->trie, doc + scan, len - scan, skip_special);
                if (m.length > 0) {
                    if ((m.flags & HALO_TRIE_FLAG_GUARD) != 0 || m.token_id < 0) {
                        has_guard = true;
                        break;
                    }
                    push_split_hit(sc, scan, scan + m.length, m.token_id);
                    scan += m.length;
                } else {
                    ++scan;
                }
            }
        }
        if (has_guard) {
            encode_spiece_guarded_span(model, doc, len, skip_special, sc, dst);
        } else if (sc->split_hits_len == 0) {
            tokenize_spiece_segment(model, doc, len, buf_end, ascii_subsplit, sc, dst);
        } else {
            size_t cursor = 0;
            for (size_t i = 0; i < sc->split_hits_len; ++i) {
                HaloSplitHit h = sc->split_hits[i];
                if (cursor < h.start) {
                    tokenize_spiece_segment(model, doc + cursor, h.start - cursor, buf_end, ascii_subsplit, sc, dst);
                }
                halo_tokbuf_push1(dst, h.token_id);
                cursor = h.end;
            }
            if (cursor < len) {
                tokenize_spiece_segment(model, doc + cursor, len - cursor, buf_end, ascii_subsplit, sc, dst);
            }
        }
        return;
    }

    /* Line-carved fast path (exact when no vocab token crosses '\n' <-> non-'\n', true for Gemma 4). */
    size_t pos = 0;
    while (pos < len) {
        if (doc[pos] == '\n') {
            size_t run_end = pos + 1;
            while (run_end < len && doc[run_end] == '\n') ++run_end;
            encode_spiece_piece(model, doc + pos, run_end - pos, true, buf_end, sc, dst);
            pos = run_end;
            continue;
        }
        const uint8_t* nl = (const uint8_t*)memchr(doc + pos, '\n', len - pos);
        const size_t line_end = nl ? (size_t)(nl - doc) : len;
        const size_t line_len = line_end - pos;

        if (HALO_UNLIKELY(contains_literal_spiece_space(doc + pos, line_len))) {
            encode_spiece_guarded_span(model, doc + pos, line_len, skip_special, sc, dst);
            pos = line_end;
            continue;
        }
        if (!check_trie) {
            tokenize_spiece_segment(model, doc + pos, line_len, buf_end, ascii_subsplit, sc, dst);
            pos = line_end;
            continue;
        }

        sc->split_hits_len = 0;
        bool line_guarded = false;
        size_t scan = sp_find_next_trigger(doc, pos, line_end, &model->trie, false);
        while (scan < line_end) {
            HaloTrieMatch m = halo_trie_longest_match(&model->trie, doc + scan, line_end - scan, skip_special);
            if (m.length > 0) {
                if ((m.flags & HALO_TRIE_FLAG_GUARD) != 0 || m.token_id < 0) {
                    line_guarded = true;
                    break;
                }
                push_split_hit(sc, scan, scan + m.length, m.token_id);
                scan += m.length;
            } else {
                ++scan;
            }
            scan = sp_find_next_trigger(doc, scan, line_end, &model->trie, false);
        }
        if (HALO_UNLIKELY(line_guarded)) {
            encode_spiece_guarded_span(model, doc + pos, line_len, skip_special, sc, dst);
        } else if (sc->split_hits_len == 0) {
            tokenize_spiece_segment(model, doc + pos, line_len, buf_end, ascii_subsplit, sc, dst);
        } else {
            size_t cursor = pos;
            for (size_t i = 0; i < sc->split_hits_len; ++i) {
                HaloSplitHit h = sc->split_hits[i];
                if (cursor < h.start) {
                    tokenize_spiece_segment(model, doc + cursor, h.start - cursor, buf_end, ascii_subsplit, sc, dst);
                }
                halo_tokbuf_push1(dst, h.token_id);
                cursor = h.end;
            }
            if (cursor < line_end) {
                tokenize_spiece_segment(model, doc + cursor, line_end - cursor, buf_end, ascii_subsplit, sc, dst);
            }
        }
        pos = line_end;
    }
}
