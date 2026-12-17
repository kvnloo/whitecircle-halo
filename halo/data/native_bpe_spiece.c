/* TU 4: Hot AVX2 SentencePiece BPE scanner (Gemma 4 / Llama SentencePiece, compiled at -O2 -mavx2).
 * Handles unguarded AVX2 ASCII word-tile scanning on the fast path, delegating scalar tails and
 * guarded/literal-U+2581 segments to native_bpe_spiece_slow.c.
 */

#include "native_bpe_internal.h"

#if defined(HALO_SIMD256)
typedef uint8_t halo_sp_v32u8 __attribute__((vector_size(32)));
typedef char halo_sp_v32i8 __attribute__((vector_size(32)));

typedef struct {
    uint32_t unsafe, spaces, nl, alpha, digits;
} SpByteMasks;

#if defined(HALO_NEON)
/* One 16-byte lane of sp_classify. Two per 32-byte half, four per tile. */
static HALO_ALWAYS_INLINE void sp_classify16(const uint8_t* s, unsigned shift, SpByteMasks* m) {
    uint8x16_t v = vld1q_u8(s);
    uint8x16_t unsafe = vorrq_u8(v, vorrq_u8(vceqq_u8(v, vdupq_n_u8('<')), vceqq_u8(v, vdupq_n_u8('['))));
    uint8x16_t alpha = vcltq_u8(vsubq_u8(vorrq_u8(v, vdupq_n_u8(0x20)), vdupq_n_u8('a')), vdupq_n_u8(26));
    uint8x16_t digits = vcltq_u8(vsubq_u8(v, vdupq_n_u8('0')), vdupq_n_u8(10));
    m->unsafe |= halo_neon_movemask_u8(unsafe) << shift;
    m->spaces |= halo_neon_movemask_u8(vceqq_u8(v, vdupq_n_u8(' '))) << shift;
    m->nl |= halo_neon_movemask_u8(vceqq_u8(v, vdupq_n_u8('\n'))) << shift;
    m->alpha |= halo_neon_movemask_u8(alpha) << shift;
    m->digits |= halo_neon_movemask_u8(digits) << shift;
}

static HALO_ALWAYS_INLINE SpByteMasks sp_classify(const uint8_t* s) {
    SpByteMasks m = {0, 0, 0, 0, 0};
    sp_classify16(s, 0, &m);
    sp_classify16(s + 16, 16, &m);
    return m;
}
#else
static HALO_ALWAYS_INLINE SpByteMasks sp_classify(const uint8_t* s) {
    halo_sp_v32u8 v;
    memcpy(&v, s, sizeof(v));
#define SP_MASK(x) ((uint32_t)__builtin_ia32_pmovmskb256((halo_sp_v32i8)(x)))
    return (SpByteMasks){
        SP_MASK(v | (v == '<') | (v == '[')),
        SP_MASK(v == ' '),
        SP_MASK(v == '\n'),
        SP_MASK(((v | 0x20) - 'a') < 26),
        SP_MASK((v - '0') < 10)
    };
#undef SP_MASK
}
#endif

static HALO_ALWAYS_INLINE uint64_t sp_join(uint32_t lo, uint32_t hi) {
    return lo | ((uint64_t)hi << 32);
}

static HALO_ALWAYS_INLINE uint64_t sp_ascii_splits(const uint8_t* s, bool* blocked) {
    SpByteMasks lo = sp_classify(s);
    SpByteMasks hi = sp_classify(s + 32);
    uint64_t unsafe = sp_join(lo.unsafe, hi.unsafe);
    *blocked = unsafe != 0;
    uint64_t spaces = sp_join(lo.spaces, hi.spaces);
    uint64_t nl = sp_join(lo.nl, hi.nl);
    uint64_t words = ((spaces & ~(spaces << 1)) | (nl ^ (nl << 1))) & ~1ULL;
    words &= (unsafe & -unsafe) - 1U;
    if (!words) return 0;

    uint64_t alpha = sp_join(lo.alpha, hi.alpha);
    uint64_t digits = sp_join(lo.digits, hi.digits);
    uint64_t splits = (alpha ^ (alpha << 1)) | digits | (digits << 1);
    splits &= ~((spaces << 1) | 1U);
    return (words | splits) & (UINT64_MAX >> __builtin_clzll(words));
}
#endif

static inline size_t sp_find_next_trigger(
    const uint8_t* s, size_t pos, size_t len, const HaloPrefixTrie* trie
) {
#if defined(__AVX2__)
    const int nfast = trie->has_entries ? trie->num_fast_starters : 0;
    if (nfast >= 0 && nfast <= 3) {
        uint8_t trig[4];
        int nt = 0;
        for (int i = 0; i < nfast; ++i) trig[nt++] = trie->fast_starters[i];
        trig[nt++] = 0xE2U;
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
#elif defined(HALO_NEON)
    const int nfast = trie->has_entries ? trie->num_fast_starters : 0;
    if (nfast >= 0 && nfast <= 3) {
        uint8_t trig[4];
        int nt = 0;
        for (int i = 0; i < nfast; ++i) trig[nt++] = trie->fast_starters[i];
        trig[nt++] = 0xE2U;
        uint8x16_t f0 = vdupq_n_u8(trig[0]);
        uint8x16_t f1 = vdupq_n_u8(trig[nt > 1 ? 1 : 0]);
        uint8x16_t f2 = vdupq_n_u8(trig[nt > 2 ? 2 : 0]);
        uint8x16_t f3 = vdupq_n_u8(trig[nt > 3 ? 3 : 0]);
        while (pos + 16 <= len) {
            uint8x16_t chunk = vld1q_u8(s + pos);
            uint8x16_t m = vorrq_u8(vorrq_u8(vceqq_u8(chunk, f0), vceqq_u8(chunk, f1)),
                                    vorrq_u8(vceqq_u8(chunk, f2), vceqq_u8(chunk, f3)));
            uint32_t mask = halo_neon_movemask_u8(m);
            if (HALO_UNLIKELY(mask != 0U)) return pos + (size_t)__builtin_ctz(mask);
            pos += 16;
        }
    }
#endif
    const uint8_t* starters = trie->starters;
    const bool has_t = trie->has_entries;
    while (pos < len) {
        uint8_t b = s[pos];
        if (b == 0xE2U || (has_t && starters[b])) return pos;
        ++pos;
    }
    return len;
}

HALO_INTERNAL void halo_tokenize_spiece_segment(
    const HaloBpeModel* model,
    const uint8_t* s,
    size_t len,
    const uint8_t* buf_end,
    bool ascii_subsplit,
    HaloThreadScratch* sc,
    HaloTokenBuf* dst
) {
    if (HALO_UNLIKELY(!halo_tokbuf_reserve(dst, len + WORD_SLACK))) return;
    int32_t* restrict out_p = dst->data + dst->len;
    size_t pos = 0;
    WordBatch batch;
    batch.count = 0;

    while (pos < len) {
#if defined(HALO_SIMD256)
        if (ascii_subsplit && sc->words && len - pos >= 78) {
            bool blocked;
            uint64_t splits = sp_ascii_splits(s + pos, &blocked);
            if (HALO_LIKELY(splits)) {
                const size_t base = pos;
                out_p = halo_queue_tile(model, &batch, s, &pos, splits, true, sc, out_p);
                if (HALO_UNLIKELY(!out_p)) return;
                if (!blocked && pos != base) continue;
            }
        }
#endif
        out_p = halo_spiece_scan_scalar_step(
            model, s, len, &pos, buf_end, ascii_subsplit, &batch, sc, dst, out_p
        );
        if (HALO_UNLIKELY(!out_p)) return;
    }
    if (batch.count) {
        out_p = halo_drain_words(model, &batch, true, sc, out_p);
        if (!out_p) return;
    }
    dst->len = (size_t)(out_p - dst->data);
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

    if (!model->has_guard_nl) {
        size_t first_trig = sp_find_next_trigger(doc, 0, len, &model->trie);
        while (first_trig < len) {
            if (doc[first_trig] == 0xE2 && first_trig + 2 < len &&
                doc[first_trig + 1] == 0x96 && doc[first_trig + 2] == 0x81) break;
            if (check_trie && starters[doc[first_trig]]) {
                HaloTrieMatch m = halo_trie_longest_match(&model->trie, doc + first_trig, len - first_trig, skip_special);
                if (m.length) break;
            }
            first_trig = sp_find_next_trigger(doc, first_trig + 1, len, &model->trie);
        }
        if (HALO_LIKELY(first_trig >= len)) {
            halo_tokenize_spiece_segment(model, doc, len, buf_end, ascii_subsplit, sc, dst);
            return;
        }
    }
    halo_tokenize_spiece_doc_guarded(model, doc, len, buf_end, skip_special, ascii_subsplit, sc, dst);
}
