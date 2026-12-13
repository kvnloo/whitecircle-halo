/* TU 4b: SentencePiece literal-U+2581/guarded fallback encoders (compiled at -O0). */

#include "native_bpe_internal.h"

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

HALO_INTERNAL HALO_NOINLINE int32_t* halo_emit_sp_piece_fallback(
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
    if (batch->count) {
        out_p = halo_drain_words(model, batch, true, sc, out_p);
        if (!out_p) return NULL;
    }
    const int32_t* a2id = model->ascii_to_id;
    const HaloInlineSlot* cache = sc->inline_cache;
    const HaloFast16Slot* f16_cache = sc->fast16_cache;
    const bool ignore_merges = model->ignore_merges;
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

static size_t find_trigger_scalar(
    const uint8_t* s, size_t pos, size_t len, const HaloPrefixTrie* trie
) {
    const uint8_t* starters = trie->starters;
    if (!trie->has_entries) return len;
    while (pos < len && !starters[s[pos]]) ++pos;
    return pos;
}

HALO_INTERNAL void halo_tokenize_spiece_doc_guarded(
    const HaloBpeModel* model,
    const uint8_t* doc,
    size_t len,
    const uint8_t* buf_end,
    bool skip_special,
    bool ascii_subsplit,
    HaloThreadScratch* sc,
    HaloTokenBuf* dst
) {
    const bool check_trie = model->trie.has_entries;
    const uint8_t* starters = model->trie.starters;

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
            halo_tokenize_spiece_segment(model, doc, len, buf_end, ascii_subsplit, sc, dst);
        } else {
            size_t cursor = 0;
            for (size_t i = 0; i < sc->split_hits_len; ++i) {
                HaloSplitHit h = sc->split_hits[i];
                if (cursor < h.start) {
                    halo_tokenize_spiece_segment(model, doc + cursor, h.start - cursor, buf_end, ascii_subsplit, sc, dst);
                }
                halo_tokbuf_push1(dst, h.token_id);
                cursor = h.end;
            }
            if (cursor < len) {
                halo_tokenize_spiece_segment(model, doc + cursor, len - cursor, buf_end, ascii_subsplit, sc, dst);
            }
        }
        return;
    }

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
            halo_tokenize_spiece_segment(model, doc + pos, line_len, buf_end, ascii_subsplit, sc, dst);
            pos = line_end;
            continue;
        }

        sc->split_hits_len = 0;
        bool line_guarded = false;
        size_t scan = find_trigger_scalar(doc, pos, line_end, &model->trie);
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
            scan = find_trigger_scalar(doc, scan, line_end, &model->trie);
        }
        if (HALO_UNLIKELY(line_guarded)) {
            encode_spiece_guarded_span(model, doc + pos, line_len, skip_special, sc, dst);
        } else if (sc->split_hits_len == 0) {
            halo_tokenize_spiece_segment(model, doc + pos, line_len, buf_end, ascii_subsplit, sc, dst);
        } else {
            size_t cursor = pos;
            for (size_t i = 0; i < sc->split_hits_len; ++i) {
                HaloSplitHit h = sc->split_hits[i];
                if (cursor < h.start) {
                    halo_tokenize_spiece_segment(model, doc + cursor, h.start - cursor, buf_end, ascii_subsplit, sc, dst);
                }
                halo_tokbuf_push1(dst, h.token_id);
                cursor = h.end;
            }
            if (cursor < line_end) {
                halo_tokenize_spiece_segment(model, doc + cursor, line_end - cursor, buf_end, ascii_subsplit, sc, dst);
            }
        }
        pos = line_end;
    }
}
