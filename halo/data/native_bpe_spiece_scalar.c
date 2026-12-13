/* Hot scalar/SSE2 SentencePiece scanner step (compiled at -O2 -mavx2). */

#include "native_bpe_internal.h"

#if defined(__SSE2__)
typedef uint8_t halo_sps_v16u8 __attribute__((vector_size(16)));
typedef char halo_sps_v16i8 __attribute__((vector_size(16)));
#endif

static inline size_t sp_scan_alpha_16(const uint8_t* s, size_t pos, size_t len) {
#if defined(__SSE2__)
    const halo_sps_v16u8 v_or = {0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20};
    const halo_sps_v16u8 v_a = {'a','a','a','a','a','a','a','a','a','a','a','a','a','a','a','a'};
    const halo_sps_v16u8 v_26 = {26,26,26,26,26,26,26,26,26,26,26,26,26,26,26,26};
    while (pos + 16 <= len) {
        halo_sps_v16u8 chunk;
        memcpy(&chunk, s + pos, 16);
        halo_sps_v16u8 diff = (chunk | v_or) - v_a;
        halo_sps_v16i8 cmp = (halo_sps_v16i8)(diff < v_26);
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

static inline int32_t* emit_sp_step(
    const HaloBpeModel* model,
    const uint8_t* p,
    size_t plen,
    bool is_ascii,
    const uint8_t* buf_end,
    WordBatch* batch,
    HaloThreadScratch* sc,
    HaloTokenBuf* dst,
    int32_t* out_p
) {
    if (HALO_LIKELY(sc->words && plen <= 16U && (size_t)(buf_end - p) >= 16U)) {
        return halo_queue_word(model, batch, p, plen, true, is_ascii, sc, out_p);
    }
    return halo_emit_sp_piece_fallback(model, p, plen, is_ascii, buf_end, batch, sc, dst, out_p);
}

HALO_INTERNAL int32_t* halo_spiece_scan_scalar_step(
    const HaloBpeModel* model,
    const uint8_t* s,
    size_t len,
    size_t* pos_io,
    const uint8_t* buf_end,
    bool ascii_subsplit,
    WordBatch* batch,
    HaloThreadScratch* sc,
    HaloTokenBuf* dst,
    int32_t* out_p
) {
#define EMIT_SP_HOT(start_idx, end_idx, is_asc)                                                                  \
    do {                                                                                                         \
        out_p = emit_sp_step(model, s + (start_idx), (end_idx) - (start_idx), (is_asc), buf_end,                 \
                             batch, sc, dst, out_p);                                                             \
        if (HALO_UNLIKELY(!out_p)) return NULL;                                                                  \
    } while (0)

    size_t pos = *pos_io;
    uint8_t b0 = s[pos];
    if (b0 == '\n') {
        size_t st = pos++;
        while (pos < len && s[pos] == '\n') ++pos;
        EMIT_SP_HOT(st, pos, true);
        *pos_io = pos;
        return out_p;
    }
    size_t st = pos;
    size_t sp_end = pos;
    while (sp_end < len && s[sp_end] == ' ') ++sp_end;
    if (sp_end == len || s[sp_end] == '\n') {
        EMIT_SP_HOT(st, sp_end, true);
        *pos_io = sp_end;
        return out_p;
    }

    if (!ascii_subsplit) {
        size_t p = sp_end;
        bool is_ascii = true;
        while (p < len && s[p] != ' ' && s[p] != '\n') {
            if (s[p] >= 0x80U) is_ascii = false;
            ++p;
        }
        EMIT_SP_HOT(st, p, is_ascii);
        *pos_io = p;
        return out_p;
    }

    if (HALO_LIKELY(sp_end - st <= 1 && (uint8_t)((s[sp_end] | 0x20U) - 'a') < 26U)) {
        size_t wend = sp_scan_alpha_16(s, sp_end + 1, len);
        if (HALO_LIKELY(wend == len || s[wend] == ' ' || s[wend] == '\n')) {
            EMIT_SP_HOT(st, wend, true);
            *pos_io = wend;
            return out_p;
        }
        size_t p = wend;
        bool safe_ascii = true;
        while (p < len && s[p] != ' ' && s[p] != '\n') {
            uint8_t c = s[p];
            if (c >= 0x80U || c == '<' || c == '[') safe_ascii = false;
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
            *pos_io = p;
            return out_p;
        }
        EMIT_SP_HOT(st, p, false);
        *pos_io = p;
        return out_p;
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
        *pos_io = p;
        return out_p;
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
    *pos_io = p;
    return out_p;
#undef EMIT_SP_HOT
}
