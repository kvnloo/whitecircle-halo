/* TU 3c: Legacy / non-O200K ByteLevel BPE scanners (Qwen2, CL100K, GPT2) + out-of-line cache fallback. */

#include "native_bpe_internal.h"

#if defined(__SSE2__)
typedef uint8_t halo_bll_v16u8 __attribute__((vector_size(16)));
typedef char halo_bll_v16i8 __attribute__((vector_size(16)));
#endif

static inline size_t scan_alpha_run(const uint8_t* s, size_t pos, size_t len) {
#if defined(__SSE2__)
    const halo_bll_v16u8 v_or = {0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20};
    const halo_bll_v16u8 v_a = {'a','a','a','a','a','a','a','a','a','a','a','a','a','a','a','a'};
    const halo_bll_v16u8 v_26 = {26,26,26,26,26,26,26,26,26,26,26,26,26,26,26,26};
    while (pos + 16 <= len) {
        halo_bll_v16u8 chunk;
        memcpy(&chunk, s + pos, 16);
        halo_bll_v16u8 diff = (chunk | v_or) - v_a;
        halo_bll_v16i8 cmp = (halo_bll_v16i8)(diff < v_26);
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

HALO_INTERNAL void halo_tokenize_bl_qwen_cl100k(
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
                size_t clen = halo_match_contraction_ci(s, pos, len);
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
        out_p = halo_emit_bl_hot(model, s + start, pos - start, buf_end, b2id, cache, f16_cache, sc, dst, out_p);
        if (HALO_UNLIKELY(!out_p)) return;
    }
    dst->len = (size_t)(out_p - dst->data);
}

HALO_INTERNAL void halo_tokenize_bl_gpt2(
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
                out_p = halo_emit_bl_hot(model, s + start, pos - start, buf_end, b2id, cache, f16_cache, sc, dst, out_p);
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
                out_p = halo_emit_bl_hot(model, s + start, pos - start, buf_end, b2id, cache, f16_cache, sc, dst, out_p);
                if (HALO_UNLIKELY(!out_p)) return;
                continue;
            }
            if (c1 & HALO_CC_DIGIT) {
                pos += 2;
                while (pos < len && (cc[s[pos]] & HALO_CC_DIGIT)) ++pos;
                out_p = halo_emit_bl_hot(model, s + start, pos - start, buf_end, b2id, cache, f16_cache, sc, dst, out_p);
                if (HALO_UNLIKELY(!out_p)) return;
                continue;
            }
            if (c1 & HALO_CC_PUNCT) {
                pos += 2;
                while (pos < len && (cc[s[pos]] & HALO_CC_PUNCT)) ++pos;
                out_p = halo_emit_bl_hot(model, s + start, pos - start, buf_end, b2id, cache, f16_cache, sc, dst, out_p);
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
        out_p = halo_emit_bl_hot(model, s + start, pos - start, buf_end, b2id, cache, f16_cache, sc, dst, out_p);
        if (HALO_UNLIKELY(!out_p)) return;
    }
    dst->len = (size_t)(out_p - dst->data);
}
