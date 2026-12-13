/* Rank-ordered BPE merges for short and long pieces. */
#include "native_bpe_internal.h"

static bool ensure_link_cap(HaloThreadScratch* sc, size_t need) {
    if (HALO_LIKELY(need <= sc->link_cap)) return true;
    size_t ncap = sc->link_cap * 2U;
    while (ncap < need) ncap *= 2U;
    int32_t* p1 = (int32_t*)realloc(sc->prev, ncap * sizeof(int32_t));
    if (!p1) { sc->oom = true; return false; }
    sc->prev = p1;
    int32_t* p2 = (int32_t*)realloc(sc->next, ncap * sizeof(int32_t));
    if (!p2) { sc->oom = true; return false; }
    sc->next = p2;
    sc->link_cap = ncap;
    return true;
}

static bool ensure_piece_out_cap(HaloThreadScratch* sc, size_t need) {
    if (HALO_LIKELY(need <= sc->piece_out_cap)) return true;
    size_t ncap = sc->piece_out_cap * 2U;
    while (ncap < need) ncap *= 2U;
    int32_t* p = (int32_t*)realloc(sc->piece_out, ncap * sizeof(int32_t));
    if (!p) { sc->oom = true; return false; }
    sc->piece_out = p;
    sc->piece_out_cap = ncap;
    return true;
}

static inline void heap_push(HaloThreadScratch* sc, uint64_t val) {
    if (HALO_UNLIKELY(sc->heap_len >= sc->heap_cap)) {
        size_t ncap = sc->heap_cap * 2U;
        uint64_t* nh = (uint64_t*)realloc(sc->heap, ncap * sizeof(uint64_t));
        if (!nh) { sc->oom = true; return; }
        sc->heap = nh;
        sc->heap_cap = ncap;
    }
    uint64_t* h = sc->heap;
    size_t i = sc->heap_len++;
    while (i > 0) {
        size_t p = (i - 1U) >> 1;
        if (h[p] <= val) break;
        h[i] = h[p];
        i = p;
    }
    h[i] = val;
}

static inline uint64_t heap_pop(HaloThreadScratch* sc) {
    uint64_t* h = sc->heap;
    uint64_t top = h[0];
    size_t n = --sc->heap_len;
    if (n > 0) {
        uint64_t last = h[n];
        size_t i = 0;
        for (;;) {
            size_t l = (i << 1) + 1U;
            if (l >= n) break;
            size_t r = l + 1U;
            size_t best = (r < n && h[r] < h[l]) ? r : l;
            if (last <= h[best]) break;
            h[i] = h[best];
            i = best;
        }
        h[i] = last;
    }
    return top;
}

static HALO_ALWAYS_INLINE uint64_t pair_score(
    const HaloMergeTable* t, int32_t left, int32_t right, bool packed
) {
    if (packed) return halo_packed_score(t, left, right);
    uint32_t rank;
    int32_t merged;
    if (!halo_merge_find(t, left, right, &rank, &merged)) return UINT64_MAX;
    return ((uint64_t)rank << 32) | (uint32_t)merged;
}

enum { SHORT_LIMIT = 24 };

/* Each rank names a single rule, so equal ranks have identical payloads.
 * Retain the first minimum in live order to break ties by original position.
 * Decode only the winning ID, never both neighbors on every iteration. */
static HALO_ALWAYS_INLINE size_t merge_short(
    const HaloMergeTable* t, int32_t* syms, int32_t n, int32_t* out, bool packed, bool no_single
) {
    /* ByteLevel callers with ignore_merges already missed the raw piece.
     * With unique spellings, each merge concatenates adjacent byte spans;
     * a final merge would reproduce the missing key. Short byte pieces
     * fit inside the loader's raw conversion buffer. */
    const int32_t min_output = 1 + no_single;
    int32_t remaining = n - min_output;
    if (remaining == 0) {
        out[0] = syms[0];
        out[1] = syms[1];
        return 2;
    }
    int32_t prev[SHORT_LIMIT], next[SHORT_LIMIT];
    uint64_t scores[SHORT_LIMIT];
    int32_t pos = 0;
    uint64_t best = UINT64_MAX;
    if (packed) {
        uint32_t idxs[SHORT_LIMIT];
        uint64_t tags[SHORT_LIMIT];
        for (int32_t i = 0; i < n - 1; ++i) {
            uint64_t h = halo_hash_pair64(((uint64_t)(uint32_t)syms[i] << 32) | (uint32_t)syms[i + 1]);
            idxs[i] = (uint32_t)h & t->mask;
            tags[i] = halo_pair_tag(h);
            __builtin_prefetch(&t->packed[idxs[i]], 0, 2);
        }
        for (int32_t i = 0; i < n - 1; ++i) {
            prev[i] = i - 1;
            next[i] = i + 1;
            scores[i] = halo_packed_score_hashed(t, idxs[i], tags[i]);
            if (scores[i] < best) {
                best = scores[i];
                pos = i;
            }
        }
    } else {
        for (int32_t i = 0; i < n - 1; ++i) {
            prev[i] = i - 1;
            next[i] = i + 1;
            scores[i] = pair_score(t, syms[i], syms[i + 1], false);
            if (scores[i] < best) {
                best = scores[i];
                pos = i;
            }
        }
    }
    prev[n - 1] = n - 2;
    next[n - 1] = -1;

    while (packed ? halo_pair_matches(best) : best != UINT64_MAX) {
        int32_t before = prev[pos], after = next[next[pos]];
        int32_t merged = packed ? halo_pair_id(best) : (int32_t)(uint32_t)best;
        syms[pos] = merged;
        next[pos] = after;
        if (--remaining == 0) {
            out[0] = syms[0];
            if (no_single) out[1] = syms[next[0]];
            return min_output;
        }
        if (packed && before >= 0 && after >= 0) {
            prev[after] = pos;
            uint64_t ha = halo_hash_pair64(((uint64_t)(uint32_t)merged << 32) | (uint32_t)syms[after]);
            uint64_t hb = halo_hash_pair64(((uint64_t)(uint32_t)syms[before] << 32) | (uint32_t)merged);
            uint32_t ia = (uint32_t)ha & t->mask, ib = (uint32_t)hb & t->mask;
            __builtin_prefetch(&t->packed[ia], 0, 2);
            __builtin_prefetch(&t->packed[ib], 0, 2);
            scores[pos] = halo_packed_score_hashed(t, ia, halo_pair_tag(ha));
            scores[before] = halo_packed_score_hashed(t, ib, halo_pair_tag(hb));
        } else {
            if (after >= 0) {
                prev[after] = pos;
                scores[pos] = pair_score(t, merged, syms[after], packed);
            }
            if (before >= 0) scores[before] = pair_score(t, syms[before], merged, packed);
        }

        /* The left endpoint survives every contraction. Seed from its
         * edge and compare only the other live pairs, never the tail.
         * With m symbols this takes m-2 comparisons, including zero
         * when only one edge is left. */
        int32_t i = next[0];
        best = scores[0];
        pos = 0;
        for (int32_t left = remaining + min_output - 2; left > 0; --left, i = next[i]) {
            if (scores[i] < best) {
                best = scores[i];
                pos = i;
            }
        }
    }
    size_t count = 0;
    for (int32_t i = 0; i >= 0; i = next[i]) out[count++] = syms[i];
    return count;
}

static inline void queue_pair(const HaloMergeTable* merges, HaloThreadScratch* sc,
                              const int32_t* syms, int32_t left, int32_t right) {
    uint32_t rank;
    int32_t merged;
    if (halo_merge_find(merges, syms[left], syms[right], &rank, &merged))
        heap_push(sc, ((uint64_t)rank << 32) | (uint32_t)left);
}

/* Both paths select the lowest rank, then the leftmost live pair. */
HALO_INTERNAL HALO_NOINLINE void halo_run_bpe_merges(
    const HaloBpeModel* model,
    int32_t* syms,
    int32_t n,
    HaloThreadScratch* sc
) {
    sc->piece_out_len = 0;
    if (n <= 0) return;
    if (n == 1) {
        sc->piece_out[0] = syms[0];
        sc->piece_out_len = 1;
        return;
    }
    if (HALO_UNLIKELY(!ensure_piece_out_cap(sc, (size_t)n))) return;

    const HaloMergeTable* merges = &model->merges;
    if (HALO_LIKELY(n <= SHORT_LIMIT)) {
        if (HALO_LIKELY(merges->packed != NULL))
            sc->piece_out_len = merge_short(merges, syms, n, sc->piece_out, true, model->raw_miss_no_single);
        else
            sc->piece_out_len = merge_short(merges, syms, n, sc->piece_out, false, model->raw_miss_no_single);
        return;
    }

    if (HALO_UNLIKELY(!ensure_link_cap(sc, (size_t)n))) return;
    sc->heap_len = 0;
    for (int32_t i = 0; i < n; ++i) {
        sc->prev[i] = i - 1;
        sc->next[i] = (i + 1 < n) ? (i + 1) : -1;
    }
    for (int32_t i = 0; i < n - 1; ++i) queue_pair(merges, sc, syms, i, i + 1);

    while (sc->heap_len > 0) {
        uint64_t top = heap_pop(sc);
        uint32_t expected_rk = (uint32_t)(top >> 32);
        int32_t pos = (int32_t)(top & 0xFFFFFFFFU);
        if (syms[pos] < 0) continue;
        int32_t right = sc->next[pos];
        if (right < 0 || syms[right] < 0) continue;

        uint32_t actual_rk = 0;
        int32_t mg = -1;
        if (!halo_merge_find(merges, syms[pos], syms[right], &actual_rk, &mg) || actual_rk != expected_rk) {
            continue;
        }

        int32_t after = sc->next[right];
        syms[pos] = mg;
        syms[right] = -1;
        sc->next[pos] = after;
        if (after >= 0) sc->prev[after] = pos;

        int32_t before = sc->prev[pos];
        if (before >= 0) queue_pair(merges, sc, syms, before, pos);
        if (after >= 0) queue_pair(merges, sc, syms, pos, after);
    }

    size_t out_n = 0;
    for (int32_t i = 0; i >= 0; i = sc->next[i]) {
        if (syms[i] >= 0) sc->piece_out[out_n++] = syms[i];
    }
    sc->piece_out_len = out_n;
}
