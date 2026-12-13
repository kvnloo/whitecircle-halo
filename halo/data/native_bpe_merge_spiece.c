/* SentencePiece symbol population and out-of-line cache miss/long encoders. */

#include "native_bpe_internal.h"

static inline uint32_t decode_utf8_spiece(const uint8_t* p, size_t len, size_t* pos_io) {
    size_t pos = *pos_io;
    uint8_t b0 = p[pos];
    if (b0 < 0x80U) {
        *pos_io = pos + 1;
        return b0;
    }
    if ((b0 & 0xE0U) == 0xC0U && pos + 1 < len && (p[pos + 1] & 0xC0U) == 0x80U) {
        uint32_t cp = ((uint32_t)(b0 & 0x1FU) << 6) | (uint32_t)(p[pos + 1] & 0x3FU);
        if (cp >= 0x80U) {
            *pos_io = pos + 2;
            return cp;
        }
    } else if ((b0 & 0xF0U) == 0xE0U && pos + 2 < len &&
               (p[pos + 1] & 0xC0U) == 0x80U && (p[pos + 2] & 0xC0U) == 0x80U) {
        uint32_t cp = ((uint32_t)(b0 & 0x0FU) << 12) | ((uint32_t)(p[pos + 1] & 0x3FU) << 6) |
                      (uint32_t)(p[pos + 2] & 0x3FU);
        if (cp >= 0x800U && (cp < 0xD800U || cp > 0xDFFFU)) {
            *pos_io = pos + 3;
            return cp;
        }
    } else if ((b0 & 0xF8U) == 0xF0U && pos + 3 < len &&
               (p[pos + 1] & 0xC0U) == 0x80U && (p[pos + 2] & 0xC0U) == 0x80U &&
               (p[pos + 3] & 0xC0U) == 0x80U) {
        uint32_t cp = ((uint32_t)(b0 & 0x07U) << 18) | ((uint32_t)(p[pos + 1] & 0x3FU) << 12) |
                      ((uint32_t)(p[pos + 2] & 0x3FU) << 6) | (uint32_t)(p[pos + 3] & 0x3FU);
        if (cp >= 0x10000U && cp <= 0x10FFFFU) {
            *pos_io = pos + 4;
            return cp;
        }
    }
    *pos_io = pos + 1;
    return 0xFFFD0000U | b0; /* invalid byte -> force byte fallback */
}

HALO_INTERNAL size_t halo_populate_spiece_symbols(
    const HaloBpeModel* model, const uint8_t* p, size_t len, bool is_ascii, HaloThreadScratch* sc
) {
    /* Worst case: byte_fallback emits 1 symbol per byte */
    if (!halo_ensure_sym_cap(sc, len)) return 0;
    if (is_ascii) {
        for (size_t i = 0; i < len; ++i) sc->sym[i] = model->ascii_to_id[p[i]];
        return len;
    }
    size_t n = 0;
    size_t pos = 0;
    bool last_unk = false;
    while (pos < len) {
        uint8_t b0 = p[pos];
        if (b0 < 128U) {
            int32_t id = model->ascii_to_id[b0];
            if (!(model->fuse_unk && id == model->unk_id && last_unk)) {
                sc->sym[n++] = id;
            }
            last_unk = (id == model->unk_id && model->unk_id >= 0);
            ++pos;
        } else {
            size_t start_pos = pos;
            uint32_t cp = decode_utf8_spiece(p, len, &pos);
            int32_t id = (cp <= 0x10FFFFU) ? halo_u32_find(&model->spiece_cp, cp) : -1;
            if (id >= 0) {
                sc->sym[n++] = id;
                last_unk = false;
            } else if (model->byte_fallback) {
                for (size_t k = start_pos; k < pos; ++k) {
                    int32_t bid = model->byte_fallback_id[p[k]];
                    if (bid >= 0) {
                        sc->sym[n++] = bid;
                        last_unk = false;
                    } else if (model->unk_id >= 0) {
                        if (!(model->fuse_unk && last_unk)) sc->sym[n++] = model->unk_id;
                        last_unk = true;
                    }
                }
            } else if (model->unk_id >= 0) {
                if (!(model->fuse_unk && last_unk)) sc->sym[n++] = model->unk_id;
                last_unk = true;
            }
        }
    }
    return n;
}

HALO_INTERNAL HALO_NOINLINE void halo_encode_spiece_miss(
    const HaloBpeModel* model,
    const uint8_t* p,
    size_t len,
    bool is_ascii,
    uint64_t raw,
    uint32_t slot_idx,
    HaloThreadScratch* sc,
    HaloTokenBuf* dst
) {
    HaloInlineSlot* slot = sc->use_cache ? &sc->inline_cache[slot_idx] : NULL;
    if (model->ignore_merges) {
        int32_t direct = halo_bytes_find(&model->raw_vocab, p, len);
        if (direct >= 0) {
            if (slot) {
                slot->tag = raw;
                slot->val_or_off = (uint32_t)direct;
                slot->meta = ((uint32_t)len << 28) | (1U << 24);
            }
            halo_tokbuf_push1(dst, direct);
            return;
        }
    }
    size_t n = halo_populate_spiece_symbols(model, p, len, is_ascii, sc);
    halo_run_bpe_merges(model, sc->sym, (int32_t)n, sc);
    halo_store_inline_and_emit(slot, raw, len, sc, dst);
}

HALO_INTERNAL HALO_NOINLINE void halo_encode_spiece_long(
    const HaloBpeModel* model,
    const uint8_t* p,
    size_t len,
    bool is_ascii,
    HaloThreadScratch* sc,
    HaloTokenBuf* dst
) {
    if (sc->use_cache && len <= 16U) {
        uint64_t k0;
        memcpy(&k0, p, 8);
        uint64_t k1 = halo_load_tail_u64(p + 8, len - 8U);
        uint64_t h = (k0 ^ (k1 * 0x9e3779b97f4a7c15ULL)) * 0xbf58476d1ce4e5b9ULL;
        uint32_t idx = (uint32_t)(h >> 49) & HALO_FAST16_MASK;
        HaloFast16Slot* slot = &sc->fast16_cache[idx];
        uint32_t meta = slot->meta;
        if (HALO_LIKELY(slot->k0 == k0 && slot->k1 == k1 && (meta >> 27) == (uint32_t)len)) {
            uint32_t mode = (meta >> 24) & 7U;
            if (HALO_LIKELY(mode == 1U)) {
                halo_tokbuf_push1(dst, (int32_t)slot->val_or_off);
            } else if (mode == 2U) {
                halo_tokbuf_push2(dst, (int32_t)slot->val_or_off, (int32_t)(meta & 0xFFFFFFU));
            } else {
                halo_tokbuf_pushn(dst, sc->val_arena + slot->val_or_off, meta & 0xFFFFFFU);
            }
            return;
        }
        if (model->ignore_merges) {
            int32_t direct = halo_bytes_find(&model->raw_vocab, p, len);
            if (direct >= 0) {
                slot->k0 = k0;
                slot->k1 = k1;
                slot->val_or_off = (uint32_t)direct;
                slot->meta = ((uint32_t)len << 27) | (1U << 24);
                halo_tokbuf_push1(dst, direct);
                return;
            }
        }
        size_t n = halo_populate_spiece_symbols(model, p, len, is_ascii, sc);
        halo_run_bpe_merges(model, sc->sym, (int32_t)n, sc);
        halo_store_fast16_and_emit(slot, k0, k1, len, sc, dst);
        return;
    }
    if (sc->use_cache && len <= HALO_MAX_CACHED_WORD_LEN) {
        uint64_t h = halo_hash_bytes64(p, len);
        uint32_t idx = (uint32_t)h & HALO_MED_CACHE_MASK;
        HaloMedSlot* slot = &sc->med_cache[idx];
        if (slot->key_len == (uint16_t)len && slot->tag == h &&
            memcmp(sc->key_arena + slot->key_off, p, len) == 0) {
            if (slot->val_len == 1) {
                halo_tokbuf_push1(dst, (int32_t)slot->val_or_off);
            } else if (slot->val_len == 2) {
                halo_tokbuf_push2(dst, (int32_t)slot->val_or_off, slot->val1);
            } else {
                halo_tokbuf_pushn(dst, sc->val_arena + slot->val_or_off, slot->val_len);
            }
            return;
        }
        if (model->ignore_merges) {
            int32_t direct = halo_bytes_find(&model->raw_vocab, p, len);
            if (direct >= 0) {
                uint32_t koff = 0;
                if (halo_arena_append_key(sc, p, len, &koff)) {
                    slot->tag = h;
                    slot->key_off = koff;
                    slot->val_or_off = (uint32_t)direct;
                    slot->key_len = (uint16_t)len;
                    slot->val_len = 1;
                }
                halo_tokbuf_push1(dst, direct);
                return;
            }
        }
        size_t n = halo_populate_spiece_symbols(model, p, len, is_ascii, sc);
        halo_run_bpe_merges(model, sc->sym, (int32_t)n, sc);
        size_t n_out = sc->piece_out_len;
        if (n_out > 0) {
            uint32_t koff = 0;
            if (n_out <= UINT16_MAX && halo_arena_append_key(sc, p, len, &koff)) {
                if (n_out == 1) {
                    slot->tag = h;
                    slot->key_off = koff;
                    slot->key_len = (uint16_t)len;
                    slot->val_len = 1;
                    slot->val_or_off = (uint32_t)sc->piece_out[0];
                } else if (n_out == 2) {
                    slot->tag = h;
                    slot->key_off = koff;
                    slot->key_len = (uint16_t)len;
                    slot->val_len = 2;
                    slot->val_or_off = (uint32_t)sc->piece_out[0];
                    slot->val1 = sc->piece_out[1];
                } else {
                    uint32_t voff = 0;
                    if (halo_arena_append_val(sc, sc->piece_out, n_out, &voff)) {
                        slot->tag = h;
                        slot->key_off = koff;
                        slot->key_len = (uint16_t)len;
                        slot->val_len = (uint16_t)n_out;
                        slot->val_or_off = voff;
                    }
                }
            }
            halo_tokbuf_pushn(dst, sc->piece_out, n_out);
        }
        return;
    }
    size_t n = halo_populate_spiece_symbols(model, p, len, is_ascii, sc);
    halo_run_bpe_merges(model, sc->sym, (int32_t)n, sc);
    halo_tokbuf_pushn(dst, sc->piece_out, sc->piece_out_len);
}

HALO_INTERNAL HALO_NOINLINE void halo_encode_spiece_unsplit(
    const HaloBpeModel* model,
    const uint8_t* p,
    size_t len,
    HaloThreadScratch* sc,
    HaloTokenBuf* dst
) {
    if (len == 0) return;
    size_t n = halo_populate_spiece_symbols(model, p, len, false, sc);
    halo_run_bpe_merges(model, sc->sym, (int32_t)n, sc);
    halo_tokbuf_pushn(dst, sc->piece_out, sc->piece_out_len);
}
