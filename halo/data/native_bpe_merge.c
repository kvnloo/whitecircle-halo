/* Arena helpers and ByteLevel cache-miss/long BPE encoders. */

#include "native_bpe_internal.h"

HALO_INTERNAL bool halo_arena_append_val(HaloThreadScratch* sc, const int32_t* vals, size_t n, uint32_t* out_off) {
    if (sc->val_len + n > HALO_MAX_VAL_ARENA_ELEMS) return false;
    if (sc->val_len + n > sc->val_cap) {
        size_t ncap = sc->val_cap * 2U;
        while (ncap < sc->val_len + n) ncap *= 2U;
        if (ncap > HALO_MAX_VAL_ARENA_ELEMS) ncap = HALO_MAX_VAL_ARENA_ELEMS;
        int32_t* np = (int32_t*)realloc(sc->val_arena, ncap * sizeof(int32_t));
        if (!np) return false;
        sc->val_arena = np;
        sc->val_cap = ncap;
    }
    *out_off = (uint32_t)sc->val_len;
    memcpy(sc->val_arena + sc->val_len, vals, n * sizeof(int32_t));
    sc->val_len += n;
    return true;
}

HALO_INTERNAL bool halo_arena_append_key(HaloThreadScratch* sc, const uint8_t* p, size_t n, uint32_t* out_off) {
    if (sc->key_len + n > HALO_MAX_KEY_ARENA_BYTES) return false;
    if (sc->key_len + n > sc->key_cap) {
        size_t ncap = sc->key_cap * 2U;
        while (ncap < sc->key_len + n) ncap *= 2U;
        if (ncap > HALO_MAX_KEY_ARENA_BYTES) ncap = HALO_MAX_KEY_ARENA_BYTES;
        uint8_t* np = (uint8_t*)realloc(sc->key_arena, ncap);
        if (!np) return false;
        sc->key_arena = np;
        sc->key_cap = ncap;
    }
    *out_off = (uint32_t)sc->key_len;
    memcpy(sc->key_arena + sc->key_len, p, n);
    sc->key_len += n;
    return true;
}

HALO_INTERNAL void halo_store_inline_and_emit(
    HaloInlineSlot* slot,
    uint64_t raw,
    size_t len,
    HaloThreadScratch* sc,
    HaloTokenBuf* dst
) {
    const size_t n_out = sc->piece_out_len;
    if (n_out == 1) {
        int32_t t0 = sc->piece_out[0];
        if (slot) {
            slot->tag = raw;
            slot->val_or_off = (uint32_t)t0;
            slot->meta = ((uint32_t)len << 28) | (1U << 24);
        }
        halo_tokbuf_push1(dst, t0);
    } else if (n_out == 2 && sc->piece_out[1] >= 0 && sc->piece_out[1] < (1 << 24)) {
        int32_t t0 = sc->piece_out[0];
        int32_t t1 = sc->piece_out[1];
        if (slot) {
            slot->tag = raw;
            slot->val_or_off = (uint32_t)t0;
            slot->meta = ((uint32_t)len << 28) | (2U << 24) | (uint32_t)t1;
        }
        halo_tokbuf_push2(dst, t0, t1);
    } else if (n_out > 0) {
        if (slot) {
            uint32_t voff = 0;
            if (n_out < (1U << 24) && halo_arena_append_val(sc, sc->piece_out, n_out, &voff)) {
                slot->tag = raw;
                slot->val_or_off = voff;
                slot->meta = ((uint32_t)len << 28) | (3U << 24) | (uint32_t)n_out;
            }
        }
        halo_tokbuf_pushn(dst, sc->piece_out, n_out);
    }
}

HALO_INTERNAL void halo_store_fast16_and_emit(
    HaloFast16Slot* slot,
    uint64_t k0,
    uint64_t k1,
    size_t len,
    HaloThreadScratch* sc,
    HaloTokenBuf* dst
) {
    const size_t n_out = sc->piece_out_len;
    if (n_out == 1) {
        int32_t t0 = sc->piece_out[0];
        slot->k0 = k0;
        slot->k1 = k1;
        slot->val_or_off = (uint32_t)t0;
        slot->meta = ((uint32_t)len << 27) | (1U << 24);
        halo_tokbuf_push1(dst, t0);
    } else if (n_out == 2 && sc->piece_out[1] >= 0 && sc->piece_out[1] < (1 << 24)) {
        int32_t t0 = sc->piece_out[0];
        int32_t t1 = sc->piece_out[1];
        slot->k0 = k0;
        slot->k1 = k1;
        slot->val_or_off = (uint32_t)t0;
        slot->meta = ((uint32_t)len << 27) | (2U << 24) | (uint32_t)t1;
        halo_tokbuf_push2(dst, t0, t1);
    } else if (n_out > 0) {
        uint32_t voff = 0;
        if (n_out < (1U << 24) && halo_arena_append_val(sc, sc->piece_out, n_out, &voff)) {
            slot->k0 = k0;
            slot->k1 = k1;
            slot->val_or_off = voff;
            slot->meta = ((uint32_t)len << 27) | (3U << 24) | (uint32_t)n_out;
        }
        halo_tokbuf_pushn(dst, sc->piece_out, n_out);
    }
}

HALO_INTERNAL HALO_NOINLINE void halo_encode_bytelevel_miss(
    const HaloBpeModel* model,
    const uint8_t* p,
    size_t len,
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
    int32_t syms[8];
    for (size_t i = 0; i < len; ++i) syms[i] = model->byte_to_id[p[i]];
    halo_run_bpe_merges(model, syms, (int32_t)len, sc);
    halo_store_inline_and_emit(slot, raw, len, sc, dst);
}

HALO_INTERNAL HALO_NOINLINE void halo_encode_bytelevel_long(
    const HaloBpeModel* model,
    const uint8_t* p,
    size_t len,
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
        int32_t syms[16];
        for (size_t i = 0; i < len; ++i) syms[i] = model->byte_to_id[p[i]];
        halo_run_bpe_merges(model, syms, (int32_t)len, sc);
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
        if (!halo_ensure_sym_cap(sc, len)) return;
        for (size_t i = 0; i < len; ++i) sc->sym[i] = model->byte_to_id[p[i]];
        halo_run_bpe_merges(model, sc->sym, (int32_t)len, sc);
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

    if (model->ignore_merges) {
        int32_t direct = halo_bytes_find(&model->raw_vocab, p, len);
        if (direct >= 0) {
            halo_tokbuf_push1(dst, direct);
            return;
        }
    }
    if (!halo_ensure_sym_cap(sc, len)) return;
    for (size_t i = 0; i < len; ++i) sc->sym[i] = model->byte_to_id[p[i]];
    halo_run_bpe_merges(model, sc->sym, (int32_t)len, sc);
    halo_tokbuf_pushn(dst, sc->piece_out, sc->piece_out_len);
}
