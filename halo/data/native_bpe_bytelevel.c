/* TU 3: Hot Mixed-UTF8 / ASCII ByteLevel BPE scanner (O200K, Tekken, Qwen2, CL100K, GPT2).
 * Stays inside the register-cached AVX2 hot loop for 99.8% of tokens even in docs with
 * curly quotes / em-dashes / emoji, calling halo_scan_unicode_bl_piece only on non-ASCII pieces.
 */

#include "native_bpe_internal.h"

#if defined(__SSE2__)
typedef uint8_t halo_v16u8 __attribute__((vector_size(16)));
typedef char halo_v16i8 __attribute__((vector_size(16)));
#endif
#if defined(__AVX2__)
typedef uint8_t halo_v32u8 __attribute__((vector_size(32)));
typedef char halo_v32i8 __attribute__((vector_size(32)));
#endif

static inline size_t scan_lower_run(const uint8_t* s, size_t pos, size_t len) {
#if defined(__SSE2__)
    const halo_v16u8 v_a = {'a','a','a','a','a','a','a','a','a','a','a','a','a','a','a','a'};
    const halo_v16u8 v_26 = {26,26,26,26,26,26,26,26,26,26,26,26,26,26,26,26};
    while (pos + 16 <= len) {
        halo_v16u8 chunk;
        memcpy(&chunk, s + pos, 16);
        halo_v16u8 diff = chunk - v_a;
        halo_v16i8 cmp = (halo_v16i8)(diff < v_26);
        uint32_t mask = (uint32_t)__builtin_ia32_pmovmskb128(cmp);
        if (HALO_LIKELY(mask != 0xFFFFU)) {
            return pos + (size_t)__builtin_ctz(~mask);
        }
        pos += 16;
    }
#endif
    while (pos < len && (uint8_t)(s[pos] - 'a') < 26U) ++pos;
    return pos;
}

static inline size_t scan_alpha_run(const uint8_t* s, size_t pos, size_t len) {
#if defined(__SSE2__)
    const halo_v16u8 v_or = {0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20};
    const halo_v16u8 v_a = {'a','a','a','a','a','a','a','a','a','a','a','a','a','a','a','a'};
    const halo_v16u8 v_26 = {26,26,26,26,26,26,26,26,26,26,26,26,26,26,26,26};
    while (pos + 16 <= len) {
        halo_v16u8 chunk;
        memcpy(&chunk, s + pos, 16);
        halo_v16u8 diff = (chunk | v_or) - v_a;
        halo_v16i8 cmp = (halo_v16i8)(diff < v_26);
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

static inline size_t find_next_starter(
    const uint8_t* s, size_t pos, size_t len, const HaloPrefixTrie* trie
) {
#if defined(__AVX2__)
    const int nfast = trie->num_fast_starters;
    if (nfast > 0 && nfast <= 4) {
        halo_v32u8 f0 = (halo_v32u8){0} + trie->fast_starters[0];
        halo_v32u8 f1 = (halo_v32u8){0} + trie->fast_starters[nfast > 1 ? 1 : 0];
        halo_v32u8 f2 = (halo_v32u8){0} + trie->fast_starters[nfast > 2 ? 2 : 0];
        halo_v32u8 f3 = (halo_v32u8){0} + trie->fast_starters[nfast > 3 ? 3 : 0];
        while (pos + 32 <= len) {
            halo_v32u8 chunk;
            memcpy(&chunk, s + pos, 32);
            halo_v32i8 m = (halo_v32i8)(chunk == f0);
            if (nfast > 1) m |= (halo_v32i8)(chunk == f1);
            if (nfast > 2) m |= (halo_v32i8)(chunk == f2);
            if (nfast > 3) m |= (halo_v32i8)(chunk == f3);
            uint32_t mask = (uint32_t)__builtin_ia32_pmovmskb256(m);
            if (HALO_UNLIKELY(mask != 0U)) {
                return pos + (size_t)__builtin_ctz(mask);
            }
            pos += 32;
        }
    }
#endif
    const uint8_t* starters = trie->starters;
    while (pos < len && !starters[s[pos]]) ++pos;
    return pos;
}

static inline size_t match_contraction_ci(const uint8_t* s, size_t pos, size_t len) {
    if (pos + 1 >= len || s[pos] != '\'') return 0;
    uint8_t c1 = s[pos + 1] | 0x20U;
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (pos + 2 < len) {
        uint8_t c2 = s[pos + 2] | 0x20U;
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
    }
    return 0;
}

static inline size_t match_contraction_exact(const uint8_t* s, size_t pos, size_t len) {
    if (pos + 1 >= len || s[pos] != '\'') return 0;
    uint8_t c1 = s[pos + 1];
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (pos + 2 < len) {
        uint8_t c2 = s[pos + 2];
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
    }
    return 0;
}

static HALO_NOINLINE int32_t* emit_bl_slow(
    const HaloBpeModel* model,
    const uint8_t* p,
    size_t plen,
    uint64_t raw,
    uint32_t sidx,
    HaloThreadScratch* sc,
    HaloTokenBuf* dst,
    int32_t* out_p
) {
    dst->len = (size_t)(out_p - dst->data);
    if (plen <= 8U) {
        halo_encode_bytelevel_miss(model, p, plen, raw, sidx, sc, dst);
    } else {
        halo_encode_bytelevel_long(model, p, plen, sc, dst);
    }
    return dst->oom ? NULL : (dst->data + dst->len);
}

static HALO_NOINLINE int32_t* emit_bl_hot(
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
) {
    if (plen == 1U) {
        *out_p++ = b2id[p[0]];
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
                if (HALO_LIKELY(mode <= 2U)) {
                    /* Segment reserve includes two spare IDs; the next piece
                     * overwrites the extra store for one-token hits. */
                    out_p[0] = (int32_t)sl->val_or_off;
                    out_p[1] = (int32_t)(meta & 0xFFFFFFU);
                    out_p += mode;
                } else {
                    uint32_t cnt = meta & 0xFFFFFFU;
                    memcpy(out_p, sc->val_arena + sl->val_or_off, cnt * sizeof(int32_t));
                    out_p += cnt;
                }
                return out_p;
            }
            return emit_bl_slow(model, p, plen, raw, sidx, sc, dst, out_p);
        }
        return emit_bl_slow(model, p, plen, raw, 0, sc, dst, out_p);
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
            if (HALO_LIKELY(mode <= 2U)) {
                out_p[0] = (int32_t)sl->val_or_off;
                out_p[1] = (int32_t)(meta & 0xFFFFFFU);
                out_p += mode;
            } else {
                uint32_t cnt = meta & 0xFFFFFFU;
                memcpy(out_p, sc->val_arena + sl->val_or_off, cnt * sizeof(int32_t));
                out_p += cnt;
            }
            return out_p;
        }
    }
    return emit_bl_slow(model, p, plen, 0, 0, sc, dst, out_p);
}

/* -------------------------------------------------------------------------
 * Unified Mixed-UTF8 / ASCII ByteLevel DFAs (stay in AVX2 hot loop for 99.8%!)
 * ------------------------------------------------------------------------- */
#if defined(__AVX2__)
typedef int8_t halo_v32s8 __attribute__((vector_size(32)));

static inline uint64_t mask64(halo_v32u8 a, halo_v32u8 b) {
    uint32_t lo = __builtin_ia32_pmovmskb256((halo_v32i8)a);
    uint32_t hi = __builtin_ia32_pmovmskb256((halo_v32i8)b);
    return lo | ((uint64_t)hi << 32);
}

static inline halo_v32u8 ascii_range(halo_v32u8 v, uint8_t first, uint8_t count) {
    /* Bias the start of the interval to INT8_MIN for a signed byte compare. */
    return (halo_v32u8)((halo_v32s8)(v + (uint8_t)(128 - first)) < (int8_t)(count - 128));
}

/* Bit i marks a boundary just before byte i. Never commit the last piece:
 * the rest of the document can extend it, including across the tile edge. */
static inline uint64_t ascii_piece_breaks(const uint8_t* p, bool contractions, bool* blocked) {
    halo_v32u8 a, b;
    memcpy(&a, p, 32);
    memcpy(&b, p + 32, 32);
    uint64_t stop = mask64((halo_v32u8)((halo_v32s8)a < ' '), (halo_v32u8)((halo_v32s8)b < ' '));
    uint64_t space = mask64(a == ' ', b == ' ');
    uint64_t lower = mask64(ascii_range(a, 'a', 26), ascii_range(b, 'a', 26));
    uint64_t upper = mask64(ascii_range(a, 'A', 26), ascii_range(b, 'A', 26));
    uint64_t digit = mask64(ascii_range(a, '0', 10), ascii_range(b, '0', 10));
    uint64_t nl = 0;
    if (stop) {
        nl = mask64((a == '\r') | (a == '\n'), (b == '\r') | (b == '\n'));
        stop &= ~nl;
    }
    uint64_t punct = ~(lower | upper | digit | space | nl);
    /* A single punctuation byte may introduce a word unless already
     * consumed by a punctuation run (which may start with a space). */
    uint64_t in_punct = punct & ((punct | space) << 1);
    uint64_t prefix = space | (punct & ~in_punct);
    uint64_t joined = in_punct | ((lower | upper) & ((prefix | upper) << 1))
                               | (lower & (lower << 1));
    stop |= space & (space << 1);
    if (nl) {
        joined |= nl & ((punct | space | nl) << 1);
        /* Whitespace can consume through the last newline, and punctuation
         * through a mixed newline/slash suffix. Restart the unfinished piece
         * when deciding either join requires more than adjacent classes. */
        uint64_t after_nl = nl << 1;
        uint64_t before_ws = ((space | nl | stop) >> 1) | (UINT64_C(1) << 63);
        stop |= after_nl & ((space & before_ws) | mask64(a == '/', b == '/'));
    }
    if (contractions) {
        uint64_t quotes = mask64(a == '\'', b == '\'') & ((lower | upper) << 1);
        while (quotes) {
            unsigned i = (unsigned)__builtin_ctzll(quotes);
            uint64_t q = UINT64_C(1) << i;
            quotes &= quotes - 1;
            /* The caller guarantees at least two lookahead bytes. */
            size_t n = match_contraction_ci(p, i, 66);
            if (n) {
                uint64_t end = q << n;
                joined |= (end - q); /* The quote and all suffix letters. */
                joined &= ~end;
                quotes &= ~end; /* One contraction per word. */
            }
        }
        uint64_t pairs = digit & (digit << 1);
        joined |= pairs;
        uint64_t fourth = pairs & (pairs << 2);
        while (fourth) {
            uint64_t first = fourth & -fourth;
            uint64_t end = (digit + first) & ~digit;
            uint64_t run = end - first;
            /* Split every third byte, anchored to this digit run. */
            joined &= ~(run & (first * UINT64_C(0x9249249249249249)));
            fourth &= ~run;
        }
    }
    /* Retain only complete pieces; unsigned wrap keeps all bits when
     * there is no stop. The start of the block isn't an end boundary. */
    *blocked = stop != 0;
    return ~joined & ((stop & -stop) - 1U) & ~UINT64_C(1);
}
#endif

static void tokenize_bl_o200k_tekken(
    const HaloBpeModel* model,
    const uint8_t* s,
    size_t len,
    const uint8_t* buf_end,
    bool has_contraction,
    size_t max_digits,
    HaloThreadScratch* sc,
    HaloTokenBuf* dst,
    bool* out_has_fb
) {
    if (HALO_UNLIKELY(!halo_tokbuf_reserve(dst, len + WORD_SLACK))) return;
    int32_t* restrict out_p = dst->data + dst->len;
    const int32_t* restrict b2id = model->byte_to_id;
    const HaloInlineSlot* restrict cache = sc->inline_cache;
    const HaloFast16Slot* restrict f16_cache = sc->fast16_cache;
    const uint8_t* cc = g_halo_ascii_cc;
    size_t pos = 0;
    WordBatch batch;
    batch.count = 0;

    while (pos < len) {
        size_t start = pos;
        uint8_t b0 = s[pos];
        size_t ep;
#if defined(__AVX2__)
        /* Last possible piece starts at byte 62; the key load reads 16. */
        if (sc->words && len - pos >= 78 && b0 < 0x80U) {
            bool blocked;
            uint64_t splits = ascii_piece_breaks(s + pos, has_contraction, &blocked);
            if (HALO_LIKELY(splits)) {
                out_p = halo_queue_tile(model, &batch, s, &pos, splits, false, sc, out_p);
                if (HALO_UNLIKELY(!out_p)) return;
                if (!blocked && pos != start) continue;
                /* A stop or a long piece needs the scalar scanner. Do not
                 * classify another overlapping tile from that same piece. */
                start = pos;
                b0 = s[pos];
            }
        }
#endif

        if (HALO_LIKELY(b0 < 0x80U)) {
            const uint8_t c0 = cc[b0];
            /* Hot branch #1: " lower..." */
            if (HALO_LIKELY(b0 == ' ' && pos + 1 < len && (uint8_t)(s[pos + 1] - 'a') < 26U)) {
                ep = scan_lower_run(s, pos + 2, len);
                if (HALO_LIKELY(ep == len || s[ep] < 0x80U)) {
                    if (has_contraction && ep < len && s[ep] == '\'') ep += match_contraction_ci(s, ep, len);
                    goto emit_piece;
                }
                goto slow_unicode;
            }
            if (c0 & HALO_CC_ALPHA) {
                if (c0 & HALO_CC_UPPER) {
                    ep = pos + 1;
                    while (ep < len && (cc[s[ep]] & HALO_CC_UPPER)) ++ep;
                    if (ep < len && (uint8_t)(s[ep] - 'a') < 26U) ep = scan_lower_run(s, ep + 1, len);
                } else {
                    ep = scan_lower_run(s, pos + 1, len);
                }
                if (HALO_LIKELY(ep == len || s[ep] < 0x80U)) {
                    if (has_contraction && ep < len && s[ep] == '\'') ep += match_contraction_ci(s, ep, len);
                    goto emit_piece;
                }
                goto slow_unicode;
            }
            if (!(c0 & (HALO_CC_NL | HALO_CC_DIGIT)) && pos + 1 < len && (cc[s[pos + 1]] & HALO_CC_ALPHA)) {
                ep = pos + 1;
                if (cc[s[ep]] & HALO_CC_UPPER) {
                    ++ep;
                    while (ep < len && (cc[s[ep]] & HALO_CC_UPPER)) ++ep;
                    if (ep < len && (uint8_t)(s[ep] - 'a') < 26U) ep = scan_lower_run(s, ep + 1, len);
                } else {
                    ep = scan_lower_run(s, ep + 1, len);
                }
                if (HALO_LIKELY(ep == len || s[ep] < 0x80U)) {
                    if (has_contraction && ep < len && s[ep] == '\'') ep += match_contraction_ci(s, ep, len);
                    goto emit_piece;
                }
                goto slow_unicode;
            }
            if (c0 & HALO_CC_DIGIT) {
                ep = pos + 1;
                if (max_digits > 1 && ep < len && (cc[s[ep]] & HALO_CC_DIGIT)) {
                    ++ep;
                    if (ep < len && (cc[s[ep]] & HALO_CC_DIGIT)) ++ep;
                }
                if (HALO_LIKELY(ep == len || s[ep] < 0x80U || (ep - pos) == max_digits)) goto emit_piece;
                goto slow_unicode;
            }
            if (c0 & HALO_CC_PUNCT) {
                if (HALO_LIKELY(pos + 1 == len || (s[pos + 1] < 0x80U && !(cc[s[pos + 1]] & HALO_CC_ALPHA)))) {
                    ep = pos + 1;
                    while (ep < len && (cc[s[ep]] & HALO_CC_PUNCT)) ++ep;
                    if (HALO_LIKELY(ep == len || s[ep] < 0x80U)) {
                        while (ep < len && (s[ep] == '\r' || s[ep] == '\n' || s[ep] == '/')) ++ep;
                        goto emit_piece;
                    }
                }
                goto slow_unicode;
            }
            if (b0 == ' ' && pos + 1 < len && (cc[s[pos + 1]] & HALO_CC_PUNCT)) {
                ep = pos + 2;
                while (ep < len && (cc[s[ep]] & HALO_CC_PUNCT)) ++ep;
                if (HALO_LIKELY(ep == len || s[ep] < 0x80U)) {
                    while (ep < len && (s[ep] == '\r' || s[ep] == '\n' || s[ep] == '/')) ++ep;
                    goto emit_piece;
                }
                goto slow_unicode;
            }
            if (HALO_LIKELY(pos + 1 == len || s[pos + 1] < 0x80U)) {
                size_t ws_end = pos + 1;
                size_t last_nl = (c0 & HALO_CC_NL) ? (pos + 1) : 0;
                while (ws_end < len && (cc[s[ws_end]] & HALO_CC_WS)) {
                    if (cc[s[ws_end]] & HALO_CC_NL) last_nl = ws_end + 1;
                    ++ws_end;
                }
                if (HALO_LIKELY(ws_end == len || s[ws_end] < 0x80U)) {
                    if (last_nl > 0) ep = last_nl;
                    else if (ws_end == len || ws_end - pos == 1) ep = ws_end;
                    else ep = ws_end - 1;
                    goto emit_piece;
                }
            }
        }

    slow_unicode:
        ep = halo_scan_unicode_bl_piece(model, s, pos, len, out_has_fb);
        if (HALO_UNLIKELY(*out_has_fb)) {
            dst->len = (size_t)(out_p - dst->data);
            return;
        }

    emit_piece:
        pos = ep;
        if (sc->words && pos - start <= 16 && (size_t)(buf_end - (s + start)) >= 16) {
            out_p = halo_queue_word(model, &batch, s + start, pos - start, false, false, sc, out_p);
            if (HALO_UNLIKELY(!out_p)) return;
            continue;
        }
        if (batch.count) {
            out_p = halo_drain_words(model, &batch, false, sc, out_p);
            if (!out_p) return;
        }
        out_p = emit_bl_hot(model, s + start, pos - start, buf_end, b2id, cache, f16_cache, sc, dst, out_p);
        if (!out_p) return;
    }
    if (batch.count) {
        out_p = halo_drain_words(model, &batch, false, sc, out_p);
        if (!out_p) return;
    }
    dst->len = (size_t)(out_p - dst->data);
}

static void tokenize_bl_qwen_cl100k(
    const HaloBpeModel* model,
    const uint8_t* s,
    size_t len,
    const uint8_t* buf_end,
    size_t max_digits,
    HaloThreadScratch* sc,
    HaloTokenBuf* dst,
    bool* out_has_fb
) {
    if (HALO_UNLIKELY(!halo_tokbuf_reserve(dst, len + 2))) return;
    int32_t* restrict out_p = dst->data + dst->len;
    const int32_t* restrict b2id = model->byte_to_id;
    const HaloInlineSlot* restrict cache = sc->inline_cache;
    const HaloFast16Slot* restrict f16_cache = sc->fast16_cache;
    const uint8_t* cc = g_halo_ascii_cc;
    size_t pos = 0;

    while (pos < len) {
        const size_t start = pos;
        const uint8_t b0 = s[pos];
        size_t ep;

        if (HALO_LIKELY(b0 < 0x80U)) {
            const uint8_t c0 = cc[b0];
            if (b0 == '\'') {
                size_t clen = match_contraction_ci(s, pos, len);
                if (clen > 0) {
                    ep = pos + clen;
                    if (HALO_LIKELY(ep == len || s[ep] < 0x80U || model->normalizer != HALO_NORM_NFC)) goto emit_piece;
                    goto slow_unicode;
                }
            }
            if (c0 & HALO_CC_ALPHA) {
                ep = scan_alpha_run(s, pos + 1, len);
                if (HALO_LIKELY(ep == len || s[ep] < 0x80U)) goto emit_piece;
                goto slow_unicode;
            }
            if (!(c0 & (HALO_CC_NL | HALO_CC_DIGIT)) && pos + 1 < len && (cc[s[pos + 1]] & HALO_CC_ALPHA)) {
                ep = scan_alpha_run(s, pos + 2, len);
                if (HALO_LIKELY(ep == len || s[ep] < 0x80U)) goto emit_piece;
                goto slow_unicode;
            }
            if (c0 & HALO_CC_DIGIT) {
                ep = pos + 1;
                if (max_digits > 1 && ep < len && (cc[s[ep]] & HALO_CC_DIGIT)) {
                    ++ep;
                    if (ep < len && (cc[s[ep]] & HALO_CC_DIGIT)) ++ep;
                }
                if (HALO_LIKELY(ep == len || s[ep] < 0x80U || ((ep - pos) == max_digits && model->normalizer != HALO_NORM_NFC))) {
                    goto emit_piece;
                }
                goto slow_unicode;
            }
            if (c0 & HALO_CC_PUNCT) {
                if (HALO_LIKELY(pos + 1 == len || (s[pos + 1] < 0x80U && !(cc[s[pos + 1]] & HALO_CC_ALPHA)))) {
                    ep = pos + 1;
                    while (ep < len && (cc[s[ep]] & HALO_CC_PUNCT)) ++ep;
                    if (HALO_LIKELY(ep == len || s[ep] < 0x80U)) {
                        while (ep < len && (s[ep] == '\r' || s[ep] == '\n')) ++ep;
                        goto emit_piece;
                    }
                }
                goto slow_unicode;
            }
            if (b0 == ' ' && pos + 1 < len && (cc[s[pos + 1]] & HALO_CC_PUNCT)) {
                ep = pos + 2;
                while (ep < len && (cc[s[ep]] & HALO_CC_PUNCT)) ++ep;
                if (HALO_LIKELY(ep == len || s[ep] < 0x80U)) {
                    while (ep < len && (s[ep] == '\r' || s[ep] == '\n')) ++ep;
                    goto emit_piece;
                }
                goto slow_unicode;
            }
            if (HALO_LIKELY(pos + 1 == len || s[pos + 1] < 0x80U)) {
                size_t ws_end = pos + 1;
                size_t last_nl = (c0 & HALO_CC_NL) ? (pos + 1) : 0;
                while (ws_end < len && (cc[s[ws_end]] & HALO_CC_WS)) {
                    if (cc[s[ws_end]] & HALO_CC_NL) last_nl = ws_end + 1;
                    ++ws_end;
                }
                if (HALO_LIKELY(ws_end == len || s[ws_end] < 0x80U)) {
                    if (last_nl > 0) ep = last_nl;
                    else if (ws_end == len || ws_end - pos == 1) ep = ws_end;
                    else ep = ws_end - 1;
                    goto emit_piece;
                }
            }
        }

    slow_unicode:
        ep = halo_scan_unicode_bl_piece(model, s, pos, len, out_has_fb);
        if (HALO_UNLIKELY(*out_has_fb)) {
            dst->len = (size_t)(out_p - dst->data);
            return;
        }

    emit_piece:
        pos = ep;
        out_p = emit_bl_hot(model, s + start, pos - start, buf_end, b2id, cache, f16_cache, sc, dst, out_p);
        if (HALO_UNLIKELY(!out_p)) return;
    }
    dst->len = (size_t)(out_p - dst->data);
}

static void tokenize_bl_gpt2(
    const HaloBpeModel* model,
    const uint8_t* s,
    size_t len,
    const uint8_t* buf_end,
    HaloThreadScratch* sc,
    HaloTokenBuf* dst,
    bool* out_has_fb
) {
    if (HALO_UNLIKELY(!halo_tokbuf_reserve(dst, len + 2))) return;
    int32_t* restrict out_p = dst->data + dst->len;
    const int32_t* restrict b2id = model->byte_to_id;
    const HaloInlineSlot* restrict cache = sc->inline_cache;
    const HaloFast16Slot* restrict f16_cache = sc->fast16_cache;
    const uint8_t* cc = g_halo_ascii_cc;
    size_t pos = 0;

    while (pos < len) {
        const size_t start = pos;
        const uint8_t b0 = s[pos];
        if (HALO_UNLIKELY(b0 >= 0x80U)) {
            *out_has_fb = true;
            dst->len = (size_t)(out_p - dst->data);
            return;
        }
        const uint8_t c0 = cc[b0];
        if (b0 == '\'') {
            size_t clen = match_contraction_exact(s, pos, len);
            if (clen > 0) {
                pos += clen;
                out_p = emit_bl_hot(model, s + start, pos - start, buf_end, b2id, cache, f16_cache, sc, dst, out_p);
                if (HALO_UNLIKELY(!out_p)) return;
                continue;
            }
        }
        if (b0 == ' ' && pos + 1 < len) {
            if (HALO_UNLIKELY(s[pos + 1] >= 0x80U)) {
                *out_has_fb = true;
                dst->len = (size_t)(out_p - dst->data);
                return;
            }
            uint8_t c1 = cc[s[pos + 1]];
            if (c1 & HALO_CC_ALPHA) {
                pos = scan_alpha_run(s, pos + 2, len);
                out_p = emit_bl_hot(model, s + start, pos - start, buf_end, b2id, cache, f16_cache, sc, dst, out_p);
                if (HALO_UNLIKELY(!out_p)) return;
                continue;
            }
            if (c1 & HALO_CC_DIGIT) {
                pos += 2;
                while (pos < len && (cc[s[pos]] & HALO_CC_DIGIT)) ++pos;
                out_p = emit_bl_hot(model, s + start, pos - start, buf_end, b2id, cache, f16_cache, sc, dst, out_p);
                if (HALO_UNLIKELY(!out_p)) return;
                continue;
            }
            if (c1 & HALO_CC_PUNCT) {
                pos += 2;
                while (pos < len && (cc[s[pos]] & HALO_CC_PUNCT)) ++pos;
                out_p = emit_bl_hot(model, s + start, pos - start, buf_end, b2id, cache, f16_cache, sc, dst, out_p);
                if (HALO_UNLIKELY(!out_p)) return;
                continue;
            }
        }
        if (c0 & HALO_CC_ALPHA) {
            pos = scan_alpha_run(s, pos + 1, len);
        } else if (c0 & HALO_CC_DIGIT) {
            ++pos;
            while (pos < len && (cc[s[pos]] & HALO_CC_DIGIT)) ++pos;
        } else if (c0 & HALO_CC_PUNCT) {
            ++pos;
            while (pos < len && (cc[s[pos]] & HALO_CC_PUNCT)) ++pos;
        } else {
            size_t ws_end = pos + 1;
            while (ws_end < len && (cc[s[ws_end]] & HALO_CC_WS)) ++ws_end;
            if (ws_end == len || ws_end - pos == 1) pos = ws_end;
            else pos = ws_end - 1;
        }
        if (HALO_UNLIKELY(pos < len && s[pos] >= 0x80U)) {
            *out_has_fb = true;
            dst->len = (size_t)(out_p - dst->data);
            return;
        }
        out_p = emit_bl_hot(model, s + start, pos - start, buf_end, b2id, cache, f16_cache, sc, dst, out_p);
        if (HALO_UNLIKELY(!out_p)) return;
    }
    dst->len = (size_t)(out_p - dst->data);
}

static void tokenize_bl_segment(
    const HaloBpeModel* model,
    const uint8_t* s,
    size_t len,
    const uint8_t* buf_end,
    HaloThreadScratch* sc,
    HaloTokenBuf* dst,
    bool* out_has_fb
) {
    if (len == 0) return;
    switch (model->mode) {
        case HALO_MODE_BYTELEVEL_O200K:
            tokenize_bl_o200k_tekken(model, s, len, buf_end, true, 3, sc, dst, out_has_fb);
            break;
        case HALO_MODE_BYTELEVEL_TEKKEN:
            tokenize_bl_o200k_tekken(model, s, len, buf_end, false, 1, sc, dst, out_has_fb);
            break;
        case HALO_MODE_BYTELEVEL_QWEN2:
            tokenize_bl_qwen_cl100k(model, s, len, buf_end, 1, sc, dst, out_has_fb);
            break;
        case HALO_MODE_BYTELEVEL_CL100K:
            tokenize_bl_qwen_cl100k(model, s, len, buf_end, 3, sc, dst, out_has_fb);
            break;
        case HALO_MODE_BYTELEVEL_GPT2:
            tokenize_bl_gpt2(model, s, len, buf_end, sc, dst, out_has_fb);
            break;
        default:
            *out_has_fb = true;
            break;
    }
}

HALO_INTERNAL void halo_tokenize_bytelevel_doc(
    const HaloBpeModel* model,
    const uint8_t* doc,
    size_t len,
    const uint8_t* buf_end,
    bool skip_special,
    HaloThreadScratch* sc,
    HaloTokenBuf* dst,
    bool* out_has_fb
) {
    if (len == 0) return;
    if (!model->trie.has_entries) {
        tokenize_bl_segment(model, doc, len, buf_end, sc, dst, out_has_fb);
        return;
    }
    size_t scan = find_next_starter(doc, 0, len, &model->trie);
    if (HALO_LIKELY(scan >= len)) {
        tokenize_bl_segment(model, doc, len, buf_end, sc, dst, out_has_fb);
        return;
    }

    size_t cursor = 0;
    while (scan < len) {
        HaloTrieMatch m = halo_trie_longest_match(&model->trie, doc + scan, len - scan, skip_special);
        if (m.length > 0 && m.token_id >= 0) {
            if (cursor < scan) {
                tokenize_bl_segment(model, doc + cursor, scan - cursor, buf_end, sc, dst, out_has_fb);
                if (*out_has_fb) return;
            }
            halo_tokbuf_push1(dst, m.token_id);
            scan += m.length;
            cursor = scan;
        } else {
            ++scan;
        }
        scan = find_next_starter(doc, scan, len, &model->trie);
    }
    if (cursor < len) {
        tokenize_bl_segment(model, doc + cursor, len - cursor, buf_end, sc, dst, out_has_fb);
    }
}
