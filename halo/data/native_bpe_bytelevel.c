/* TU 3: Hot AVX2 ByteLevel BPE scanner (O200K, Tekken) + doc dispatcher (compiled at -O2 -mavx2).
 * Keeps the SIMD tile scanner compact and fast to compile, delegating scalar tail/non-ASCII
 * piece boundaries and legacy models to native_bpe_bytelevel_legacy.c and native_bpe_unicode.c.
 */

#include "native_bpe_internal.h"

#if defined(__AVX2__)
typedef uint8_t halo_v32u8 __attribute__((vector_size(32)));
typedef int8_t halo_v32s8 __attribute__((vector_size(32)));
typedef char halo_v32i8 __attribute__((vector_size(32)));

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
    uint64_t in_punct = punct & ((punct | space) << 1);
    uint64_t prefix = space | (punct & ~in_punct);
    uint64_t joined = in_punct | ((lower | upper) & ((prefix | upper) << 1))
                               | (lower & (lower << 1));
    stop |= space & (space << 1);
    if (nl) {
        joined |= nl & ((punct | space | nl) << 1);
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
            size_t n = halo_match_contraction_ci(p, i, 66);
            if (n) {
                uint64_t end = q << n;
                joined |= (end - q);
                joined &= ~end;
                quotes &= ~end;
            }
        }
        uint64_t pairs = digit & (digit << 1);
        joined |= pairs;
        uint64_t fourth = pairs & (pairs << 2);
        while (fourth) {
            uint64_t first = fourth & -fourth;
            uint64_t end = (digit + first) & ~digit;
            uint64_t run = end - first;
            joined &= ~(run & (first * UINT64_C(0x9249249249249249)));
            fourth &= ~run;
        }
    }
    *blocked = stop != 0;
    return ~joined & ((stop & -stop) - 1U) & ~UINT64_C(1);
}
#endif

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

static HALO_NOINLINE void tokenize_bl_o200k_tekken(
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
    size_t pos = 0;
    WordBatch batch;
    batch.count = 0;

    while (pos < len) {
        size_t start = pos;
#if defined(__AVX2__)
        if (sc->words && len - pos >= 78 && s[pos] < 0x80U) {
            bool blocked;
            uint64_t splits = ascii_piece_breaks(s + pos, has_contraction, &blocked);
            if (HALO_LIKELY(splits)) {
                out_p = halo_queue_tile(model, &batch, s, &pos, splits, false, sc, out_p);
                if (HALO_UNLIKELY(!out_p)) return;
                if (!blocked && pos != start) continue;
                start = pos;
            }
        }
#endif
        size_t ep = halo_scan_bl_o200k_scalar(model, s, pos, len, has_contraction, max_digits, out_has_fb);
        if (HALO_UNLIKELY(*out_has_fb)) {
            dst->len = (size_t)(out_p - dst->data);
            return;
        }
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
        out_p = halo_emit_bl_hot(model, s + start, pos - start, buf_end, b2id, cache, f16_cache, sc, dst, out_p);
        if (!out_p) return;
    }
    if (batch.count) {
        out_p = halo_drain_words(model, &batch, false, sc, out_p);
        if (!out_p) return;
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
            halo_tokenize_bl_qwen_cl100k(model, s, len, buf_end, 1, sc, dst, out_has_fb);
            break;
        case HALO_MODE_BYTELEVEL_CL100K:
            halo_tokenize_bl_qwen_cl100k(model, s, len, buf_end, 3, sc, dst, out_has_fb);
            break;
        case HALO_MODE_BYTELEVEL_GPT2:
            halo_tokenize_bl_gpt2(model, s, len, buf_end, sc, dst, out_has_fb);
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
