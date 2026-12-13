/* Hot scalar/SSE2 ByteLevel piece boundary scanner & cache emitter (compiled at -O2 -mavx2). */

#include "native_bpe_internal.h"

#if defined(__SSE2__)
typedef uint8_t halo_bl_v16u8 __attribute__((vector_size(16)));
typedef char halo_bl_v16i8 __attribute__((vector_size(16)));
#endif

static inline size_t scan_lower_run(const uint8_t* s, size_t pos, size_t len) {
#if defined(__SSE2__)
    const halo_bl_v16u8 v_a = {'a','a','a','a','a','a','a','a','a','a','a','a','a','a','a','a'};
    const halo_bl_v16u8 v_26 = {26,26,26,26,26,26,26,26,26,26,26,26,26,26,26,26};
    while (pos + 16 <= len) {
        halo_bl_v16u8 chunk;
        memcpy(&chunk, s + pos, 16);
        halo_bl_v16u8 diff = chunk - v_a;
        halo_bl_v16i8 cmp = (halo_bl_v16i8)(diff < v_26);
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

HALO_INTERNAL int32_t* halo_emit_bl_hot(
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

HALO_INTERNAL size_t halo_scan_bl_o200k_scalar(
    const HaloBpeModel* model,
    const uint8_t* s,
    size_t pos,
    size_t len,
    bool has_contraction,
    size_t max_digits,
    bool* out_has_fb
) {
    const uint8_t* cc = g_halo_ascii_cc;
    const uint8_t b0 = s[pos];
    if (HALO_LIKELY(b0 < 0x80U)) {
        const uint8_t c0 = cc[b0];
        size_t ep;
        if (HALO_LIKELY(b0 == ' ' && pos + 1 < len && (uint8_t)(s[pos + 1] - 'a') < 26U)) {
            ep = scan_lower_run(s, pos + 2, len);
            if (HALO_LIKELY(ep == len || s[ep] < 0x80U)) {
                if (has_contraction && ep < len && s[ep] == '\'') ep += halo_match_contraction_ci(s, ep, len);
                return ep;
            }
            return halo_scan_unicode_bl_piece(model, s, pos, len, out_has_fb);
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
                if (has_contraction && ep < len && s[ep] == '\'') ep += halo_match_contraction_ci(s, ep, len);
                return ep;
            }
            return halo_scan_unicode_bl_piece(model, s, pos, len, out_has_fb);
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
                if (has_contraction && ep < len && s[ep] == '\'') ep += halo_match_contraction_ci(s, ep, len);
                return ep;
            }
            return halo_scan_unicode_bl_piece(model, s, pos, len, out_has_fb);
        }
        if (c0 & HALO_CC_DIGIT) {
            ep = pos + 1;
            if (max_digits > 1 && ep < len && (cc[s[ep]] & HALO_CC_DIGIT)) {
                ++ep;
                if (ep < len && (cc[s[ep]] & HALO_CC_DIGIT)) ++ep;
            }
            if (HALO_LIKELY(ep == len || s[ep] < 0x80U || (ep - pos) == max_digits)) return ep;
            return halo_scan_unicode_bl_piece(model, s, pos, len, out_has_fb);
        }
        if (c0 & HALO_CC_PUNCT) {
            if (HALO_LIKELY(pos + 1 == len || (s[pos + 1] < 0x80U && !(cc[s[pos + 1]] & HALO_CC_ALPHA)))) {
                ep = pos + 1;
                while (ep < len && (cc[s[ep]] & HALO_CC_PUNCT)) ++ep;
                if (HALO_LIKELY(ep == len || s[ep] < 0x80U)) {
                    while (ep < len && (s[ep] == '\r' || s[ep] == '\n' || s[ep] == '/')) ++ep;
                    return ep;
                }
            }
            return halo_scan_unicode_bl_piece(model, s, pos, len, out_has_fb);
        }
        if (b0 == ' ' && pos + 1 < len && (cc[s[pos + 1]] & HALO_CC_PUNCT)) {
            ep = pos + 2;
            while (ep < len && (cc[s[ep]] & HALO_CC_PUNCT)) ++ep;
            if (HALO_LIKELY(ep == len || s[ep] < 0x80U)) {
                while (ep < len && (s[ep] == '\r' || s[ep] == '\n' || s[ep] == '/')) ++ep;
                return ep;
            }
            return halo_scan_unicode_bl_piece(model, s, pos, len, out_has_fb);
        }
        if (HALO_LIKELY(pos + 1 == len || s[pos + 1] < 0x80U)) {
            size_t ws_end = pos + 1;
            size_t last_nl = (c0 & HALO_CC_NL) ? (pos + 1) : 0;
            while (ws_end < len && (cc[s[ws_end]] & HALO_CC_WS)) {
                if (cc[s[ws_end]] & HALO_CC_NL) last_nl = ws_end + 1;
                ++ws_end;
            }
            if (HALO_LIKELY(ws_end == len || s[ws_end] < 0x80U)) {
                if (last_nl > 0) return last_nl;
                if (ws_end == len || ws_end - pos == 1) return ws_end;
                return ws_end - 1;
            }
        }
    }
    return halo_scan_unicode_bl_piece(model, s, pos, len, out_has_fb);
}
