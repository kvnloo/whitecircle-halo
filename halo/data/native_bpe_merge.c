/* Thread scratch, token buffers and piece caches for ByteLevel and SentencePiece. */

#include "native_bpe_internal.h"

HALO_INTERNAL bool halo_scratch_init(HaloThreadScratch* sc) {
    memset(sc, 0, sizeof(*sc));
    sc->inline_cache = (HaloInlineSlot*)calloc(HALO_L1_CACHE_SLOTS, sizeof(HaloInlineSlot));
    sc->fast16_cache = (HaloFast16Slot*)calloc(HALO_FAST16_SLOTS, sizeof(HaloFast16Slot));
    sc->med_cache = (HaloMedSlot*)calloc(HALO_MED_CACHE_SLOTS, sizeof(HaloMedSlot));
    sc->key_cap = 1U << 16;
    sc->key_arena = (uint8_t*)malloc(sc->key_cap);
    sc->val_cap = 1U << 15;
    sc->val_arena = (int32_t*)malloc(sc->val_cap * sizeof(int32_t));
    sc->use_cache = true;
    sc->sym_cap = 256;
    sc->sym = (int32_t*)malloc(sc->sym_cap * sizeof(int32_t));
    sc->link_cap = 256;
    sc->prev = (int32_t*)malloc(sc->link_cap * sizeof(int32_t));
    sc->next = (int32_t*)malloc(sc->link_cap * sizeof(int32_t));
    sc->heap_cap = 512;
    sc->heap = (uint64_t*)malloc(sc->heap_cap * sizeof(uint64_t));
    sc->piece_out_cap = 128;
    sc->piece_out = (int32_t*)malloc(sc->piece_out_cap * sizeof(int32_t));
    sc->split_hits_cap = 64;
    sc->split_hits = (HaloSplitHit*)malloc(sc->split_hits_cap * sizeof(HaloSplitHit));
    if (!sc->inline_cache || !sc->fast16_cache || !sc->med_cache || !sc->key_arena || !sc->val_arena ||
        !sc->sym || !sc->prev || !sc->next || !sc->heap || !sc->piece_out || !sc->split_hits) {
        halo_scratch_free(sc);
        return false;
    }
    return true;
}

HALO_INTERNAL bool halo_scratch_init_tiny(HaloThreadScratch* sc) {
    memset(sc, 0, sizeof(*sc));
    sc->use_cache = false;
    sc->sym_cap = 128;
    sc->sym = (int32_t*)malloc(sc->sym_cap * sizeof(int32_t));
    sc->link_cap = 128;
    sc->prev = (int32_t*)malloc(sc->link_cap * sizeof(int32_t));
    sc->next = (int32_t*)malloc(sc->link_cap * sizeof(int32_t));
    sc->heap_cap = 256;
    sc->heap = (uint64_t*)malloc(sc->heap_cap * sizeof(uint64_t));
    sc->piece_out_cap = 128;
    sc->piece_out = (int32_t*)malloc(sc->piece_out_cap * sizeof(int32_t));
    sc->split_hits_cap = 32;
    sc->split_hits = (HaloSplitHit*)malloc(sc->split_hits_cap * sizeof(HaloSplitHit));
    if (!sc->sym || !sc->prev || !sc->next || !sc->heap || !sc->piece_out || !sc->split_hits) {
        halo_scratch_free(sc);
        return false;
    }
    return true;
}

HALO_INTERNAL bool halo_scratch_copy_warm(HaloThreadScratch* dst, const HaloThreadScratch* src) {
    if (!dst->use_cache || !src || !src->use_cache) return true;
    memcpy(dst->inline_cache, src->inline_cache, HALO_L1_CACHE_SLOTS * sizeof(HaloInlineSlot));
    memcpy(dst->fast16_cache, src->fast16_cache, HALO_FAST16_SLOTS * sizeof(HaloFast16Slot));
    memcpy(dst->med_cache, src->med_cache, HALO_MED_CACHE_SLOTS * sizeof(HaloMedSlot));
    if (src->key_len > 0) {
        if (src->key_len > dst->key_cap) {
            uint8_t* np = (uint8_t*)realloc(dst->key_arena, src->key_cap);
            if (!np) return false;
            dst->key_arena = np;
            dst->key_cap = src->key_cap;
        }
        memcpy(dst->key_arena, src->key_arena, src->key_len);
        dst->key_len = src->key_len;
    }
    if (src->val_len > 0) {
        if (src->val_len > dst->val_cap) {
            int32_t* np = (int32_t*)realloc(dst->val_arena, src->val_cap * sizeof(int32_t));
            if (!np) return false;
            dst->val_arena = np;
            dst->val_cap = src->val_cap;
        }
        memcpy(dst->val_arena, src->val_arena, src->val_len * sizeof(int32_t));
        dst->val_len = src->val_len;
    }
    return true;
}

HALO_INTERNAL void halo_scratch_reset(HaloThreadScratch* sc) {
    if (sc->inline_cache) memset(sc->inline_cache, 0, HALO_L1_CACHE_SLOTS * sizeof(HaloInlineSlot));
    if (sc->fast16_cache) memset(sc->fast16_cache, 0, HALO_FAST16_SLOTS * sizeof(HaloFast16Slot));
    if (sc->med_cache) memset(sc->med_cache, 0, HALO_MED_CACHE_SLOTS * sizeof(HaloMedSlot));
    sc->key_len = 0;
    sc->val_len = 0;
    sc->oom = false;
}

HALO_INTERNAL void halo_scratch_free(HaloThreadScratch* sc) {
    free(sc->inline_cache);
    free(sc->fast16_cache);
    free(sc->med_cache);
    free(sc->key_arena);
    free(sc->val_arena);
    free(sc->sym);
    free(sc->prev);
    free(sc->next);
    free(sc->heap);
    free(sc->piece_out);
    free(sc->split_hits);
    memset(sc, 0, sizeof(*sc));
}

HALO_INTERNAL bool halo_tokbuf_init(HaloTokenBuf* b, size_t init_cap, bool allow_mmap) {
    memset(b, 0, sizeof(*b));
    if (init_cap < 256) init_cap = 256;
    size_t nbytes = init_cap * sizeof(int32_t);
    int32_t used_mmap = 0;
    int32_t* p = allow_mmap ? (int32_t*)halo_bpe_alloc_buf(nbytes, &used_mmap) : (int32_t*)malloc(nbytes);
    if (!p) {
        b->oom = true;
        return false;
    }
    b->data = p;
    b->len = 0;
    b->cap = init_cap;
    b->used_mmap = used_mmap;
    b->oom = false;
    return true;
}

HALO_INTERNAL bool halo_tokbuf_grow(HaloTokenBuf* b, size_t min_cap) {
    if (b->oom) return false;
    size_t ncap = b->cap < 256 ? 256 : b->cap;
    while (ncap < min_cap) {
        if (ncap > (SIZE_MAX / sizeof(int32_t)) / 2U) {
            b->oom = true;
            return false;
        }
        ncap = ncap + (ncap >> 1) + 1024U;
    }
    int32_t new_mmap = 0;
    int32_t* np = (int32_t*)halo_bpe_alloc_buf(ncap * sizeof(int32_t), &new_mmap);
    if (!np) {
        b->oom = true;
        return false;
    }
    if (b->data && b->len > 0) {
        memcpy(np, b->data, b->len * sizeof(int32_t));
    }
    halo_bpe_free_buf(b->data, b->cap * sizeof(int32_t), b->used_mmap);
    b->data = np;
    b->cap = ncap;
    b->used_mmap = new_mmap;
    return true;
}

HALO_INTERNAL void halo_tokbuf_free(HaloTokenBuf* b) {
    halo_bpe_free_buf(b->data, b->cap * sizeof(int32_t), b->used_mmap);
    memset(b, 0, sizeof(*b));
}

static bool ensure_sym_cap(HaloThreadScratch* sc, size_t need) {
    if (HALO_LIKELY(need <= sc->sym_cap)) return true;
    size_t ncap = sc->sym_cap * 2U;
    while (ncap < need) ncap *= 2U;
    int32_t* p = (int32_t*)realloc(sc->sym, ncap * sizeof(int32_t));
    if (!p) { sc->oom = true; return false; }
    sc->sym = p;
    sc->sym_cap = ncap;
    return true;
}

static bool arena_append_val(HaloThreadScratch* sc, const int32_t* vals, size_t n, uint32_t* out_off) {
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

static bool arena_append_key(HaloThreadScratch* sc, const uint8_t* p, size_t n, uint32_t* out_off) {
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

static void store_inline_and_emit(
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
            if (n_out < (1U << 24) && arena_append_val(sc, sc->piece_out, n_out, &voff)) {
                slot->tag = raw;
                slot->val_or_off = voff;
                slot->meta = ((uint32_t)len << 28) | (3U << 24) | (uint32_t)n_out;
            }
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
    store_inline_and_emit(slot, raw, len, sc, dst);
}

static inline uint64_t load_tail_u64(const uint8_t* p, size_t len) {
    uint64_t v = 0;
    memcpy(&v, p, len);
    return v;
}

static void store_fast16_and_emit(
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
        if (n_out < (1U << 24) && arena_append_val(sc, sc->piece_out, n_out, &voff)) {
            slot->k0 = k0;
            slot->k1 = k1;
            slot->val_or_off = voff;
            slot->meta = ((uint32_t)len << 27) | (3U << 24) | (uint32_t)n_out;
        }
        halo_tokbuf_pushn(dst, sc->piece_out, n_out);
    }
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
        uint64_t k1 = load_tail_u64(p + 8, len - 8U);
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
        store_fast16_and_emit(slot, k0, k1, len, sc, dst);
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
                if (arena_append_key(sc, p, len, &koff)) {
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
        if (!ensure_sym_cap(sc, len)) return;
        for (size_t i = 0; i < len; ++i) sc->sym[i] = model->byte_to_id[p[i]];
        halo_run_bpe_merges(model, sc->sym, (int32_t)len, sc);
        size_t n_out = sc->piece_out_len;
        if (n_out > 0) {
            uint32_t koff = 0;
            if (n_out <= UINT16_MAX && arena_append_key(sc, p, len, &koff)) {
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
                    if (arena_append_val(sc, sc->piece_out, n_out, &voff)) {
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
    if (!ensure_sym_cap(sc, len)) return;
    for (size_t i = 0; i < len; ++i) sc->sym[i] = model->byte_to_id[p[i]];
    halo_run_bpe_merges(model, sc->sym, (int32_t)len, sc);
    halo_tokbuf_pushn(dst, sc->piece_out, sc->piece_out_len);
}

/* -------------------------------------------------------------------------
 * SentencePiece symbol population & out-of-line cache miss/long/unsplit
 * ------------------------------------------------------------------------- */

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

static size_t populate_spiece_symbols(
    const HaloBpeModel* model, const uint8_t* p, size_t len, bool is_ascii, HaloThreadScratch* sc
) {
    /* Worst case: byte_fallback emits 1 symbol per byte */
    if (!ensure_sym_cap(sc, len)) return 0;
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
    size_t n = populate_spiece_symbols(model, p, len, is_ascii, sc);
    halo_run_bpe_merges(model, sc->sym, (int32_t)n, sc);
    store_inline_and_emit(slot, raw, len, sc, dst);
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
        uint64_t k1 = load_tail_u64(p + 8, len - 8U);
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
        size_t n = populate_spiece_symbols(model, p, len, is_ascii, sc);
        halo_run_bpe_merges(model, sc->sym, (int32_t)n, sc);
        store_fast16_and_emit(slot, k0, k1, len, sc, dst);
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
                if (arena_append_key(sc, p, len, &koff)) {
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
        size_t n = populate_spiece_symbols(model, p, len, is_ascii, sc);
        halo_run_bpe_merges(model, sc->sym, (int32_t)n, sc);
        size_t n_out = sc->piece_out_len;
        if (n_out > 0) {
            uint32_t koff = 0;
            if (n_out <= UINT16_MAX && arena_append_key(sc, p, len, &koff)) {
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
                    if (arena_append_val(sc, sc->piece_out, n_out, &voff)) {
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
    size_t n = populate_spiece_symbols(model, p, len, is_ascii, sc);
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
    size_t n = populate_spiece_symbols(model, p, len, false, sc);
    halo_run_bpe_merges(model, sc->sym, (int32_t)n, sc);
    halo_tokbuf_pushn(dst, sc->piece_out, sc->piece_out_len);
}

/* Space and both cases of A-Z have unique, nonzero low six bits. */
static inline bool cut_alphabet(const uint8_t* p, size_t n) {
#if defined(__SSE2__) && (defined(__GNUC__) || defined(__clang__))
    typedef uint8_t Bytes __attribute__((vector_size(16)));
    typedef char Mask __attribute__((vector_size(16)));
    Bytes v;
    memcpy(&v, p, 16);
    Mask bad = (Mask)((((v | 32) - 'a') > 25) & (v != ' '));
    return !(__builtin_ia32_pmovmskb128(bad) & ((1U << n) - 1));
#else
    for (size_t i = 0; i < n; ++i)
        if (p[i] != ' ' && (p[i] | 32U) - 'a' >= 26) return false;
    return true;
#endif
}

/* A certified pair cannot be stolen by either neighbor, even if that
 * neighbor grows. These disjoint contractions commute with earlier
 * work. Test the original adjacent bytes, not the compacted output.
 * The masked probe key provides a zero right sentinel for n < 16. */
static inline size_t cut_symbols(const HaloCut* cuts, const uint8_t* p, size_t n,
                                 int32_t* sym, const int32_t* ids) {
    size_t count = 0;
    unsigned last = 0;
    size_t i = 0;
    while (i + 1 < n) {
        unsigned key = (p[i] & 63) * 64 + (p[i + 1] & 63);
        const HaloCut* cut = &cuts[key];
        bool win = ((cut->left >> last) & (cut->right >> (p[i + 2] & 63))) & 1;
        sym[count++] = win ? cut->id : ids[p[i]];
        if (win) ++i;
        last = p[i++] & 63;
    }
    if (i < n) sym[count++] = ids[p[i]];
    return count;
}

/* Meta transitions only from empty to writing to a published answer.
 * Neither sentinel can match a nonempty piece code. Only read the key
 * and IDs after an acquire observes a matching, committed code. */
static HALO_NOINLINE int32_t* resolve_word(
    const HaloBpeModel* model, const WordProbe* q, bool spiece, HaloThreadScratch* sc, int32_t* out
) {
    WordRecord* cell = NULL;
    unsigned home = q->home_offset >> WORD_RECORD_BITS;
    for (unsigned i = 0; i < WORD_PROBES; ++i) {
        WordRecord* slot = &sc->words->cells[(home + i) & (WORD_CAP - 1)];
        uint32_t meta = __atomic_load_n(&slot->meta, __ATOMIC_ACQUIRE);
        if (!meta) {
            cell = slot;
            break;
        }
        uint32_t tag = meta >> 8;
        if ((tag & ~WORD_OV_TAG) == q->code && slot->k0 == q->key[0] && slot->k1 == q->key[1]) {
            uint32_t cnt = (uint8_t)meta;
            if (HALO_LIKELY(!(tag & WORD_OV_TAG))) {
                memcpy(out, slot->ids, sizeof(slot->ids));
            } else {
                memcpy(out, sc->words->ov_ids + (uint32_t)slot->ids[0], cnt * sizeof(int32_t));
            }
            return out + cnt;
        }
    }

    const uint8_t* p = (const uint8_t*)q->key;
    size_t n = q->code >> 1;
    int32_t id = model->ignore_merges ? halo_bytes_find(&model->raw_vocab, p, n) : -1;
    size_t count;
    if (id >= 0) {
        out[0] = id;
        count = 1;
    } else {
        size_t nsym = n;
        if (model->cuts && n >= 3 && n < 16 && (!spiece || (q->code & 1U)) && cut_alphabet(p, n)) {
            const int32_t* ids = spiece ? model->ascii_to_id : model->byte_to_id;
            nsym = cut_symbols(model->cuts, p, n, sc->sym, ids);
        } else if (spiece) {
            nsym = populate_spiece_symbols(model, p, n, q->code & 1U, sc);
        } else {
            for (size_t i = 0; i < n; ++i) sc->sym[i] = model->byte_to_id[p[i]];
        }
        halo_run_bpe_merges(model, sc->sym, (int32_t)nsym, sc);
        if (sc->oom) return NULL;
        count = sc->piece_out_len;
        memcpy(out, sc->piece_out, count * sizeof(int32_t));
    }

    /* Losing the claim only costs a future lookup; the caller already
     * has the exact result. Never wait for or overwrite another writer. */
    uint32_t empty = 0;
    if (cell && count > 0 && count <= 255) {
        uint32_t ov_off = 0;
        if (count > 3) {
            if (__atomic_load_n(&sc->words->ov_used, __ATOMIC_RELAXED) + (uint32_t)count > WORD_OV_CAP) {
                cell = NULL;
            } else {
                ov_off = __atomic_fetch_add(&sc->words->ov_used, (uint32_t)count, __ATOMIC_RELAXED);
                if (ov_off > WORD_OV_CAP || count > WORD_OV_CAP - ov_off) cell = NULL;
            }
        }
        if (cell && __atomic_compare_exchange_n(&cell->meta, &empty, UINT32_MAX, false,
                                                __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
            cell->k0 = q->key[0];
            cell->k1 = q->key[1];
            if (count <= 3) {
                memcpy(cell->ids, out, count * sizeof(int32_t));
                __atomic_store_n(&cell->meta, (q->code << 8) | (uint32_t)count, __ATOMIC_RELEASE);
            } else {
                memcpy(sc->words->ov_ids + ov_off, out, count * sizeof(int32_t));
                cell->ids[0] = (int32_t)ov_off;
                __atomic_store_n(&cell->meta, ((q->code | WORD_OV_TAG) << 8) | (uint32_t)count, __ATOMIC_RELEASE);
            }
        }
    }
    return out + count;
}

HALO_INTERNAL int32_t* halo_drain_words(
    const HaloBpeModel* model, WordBatch* batch, bool spiece, HaloThreadScratch* sc, int32_t* out
) {
    const WordProbe* list = batch->probes;
    unsigned count = batch->count;
    batch->count = 0;
    HaloMemo* m = sc->words;
    for (unsigned i = 0; i < count; i++) {
        const WordProbe* q = &list[i];
        const WordRecord* slot = halo_word_home(m, q);
        uint32_t meta = __atomic_load_n(&slot->meta, __ATOMIC_ACQUIRE);
        if (HALO_LIKELY((meta >> 8) == q->code && !memcmp(slot, q->key, sizeof(q->key)))) {
            /* One lane copies the IDs and the immutable metadata. Only the
             * published IDs advance out. Both scanners reserve WORD_SLACK
             * extra IDs for the worst case: a final one-ID hit. */
            memcpy(out, (const uint8_t*)slot + offsetof(WordRecord, ids), WORD_COPY_IDS * sizeof(*out));
            out += (uint8_t)meta;
        } else {
            out = resolve_word(model, q, spiece, sc, out);
            if (!out) return NULL;
        }
    }
    return out;
}
