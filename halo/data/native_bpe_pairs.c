/* Hot rank-ordered BPE merges for packed short pieces (compiled at -O2). */
#include "native_bpe_internal.h"

enum { SHORT_LIMIT = 24 };

HALO_INTERNAL bool halo_ensure_piece_out_cap(HaloThreadScratch* sc, size_t need) {
    if (HALO_LIKELY(need <= sc->piece_out_cap)) return true;
    size_t ncap = sc->piece_out_cap * 2U;
    while (ncap < need) ncap *= 2U;
    int32_t* p = (int32_t*)realloc(sc->piece_out, ncap * sizeof(int32_t));
    if (!p) { sc->oom = true; return false; }
    sc->piece_out = p;
    sc->piece_out_cap = ncap;
    return true;
}

static HALO_ALWAYS_INLINE size_t merge_short_packed(
    const HaloMergeTable* t, int32_t* syms, int32_t n, int32_t* out, bool no_single
) {
    const int32_t min_output = 1 + no_single;
    int32_t remaining = n - min_output;
    if (remaining == 0) {
        out[0] = syms[0];
        out[1] = syms[1];
        return 2;
    }
    int32_t prev[SHORT_LIMIT], next[SHORT_LIMIT];
    uint64_t scores[SHORT_LIMIT];
    uint32_t idxs[SHORT_LIMIT];
    uint64_t tags[SHORT_LIMIT];
    int32_t pos = 0;
    uint64_t best = UINT64_MAX;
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
    prev[n - 1] = n - 2;
    next[n - 1] = -1;

    while (halo_pair_matches(best)) {
        int32_t before = prev[pos], after = next[next[pos]];
        int32_t merged = halo_pair_id(best);
        syms[pos] = merged;
        next[pos] = after;
        if (--remaining == 0) {
            out[0] = syms[0];
            if (no_single) out[1] = syms[next[0]];
            return (size_t)min_output;
        }
        if (before >= 0 && after >= 0) {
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
                scores[pos] = halo_packed_score(t, merged, syms[after]);
            }
            if (before >= 0) scores[before] = halo_packed_score(t, syms[before], merged);
        }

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
    if (HALO_UNLIKELY(!halo_ensure_piece_out_cap(sc, (size_t)n))) return;

    const HaloMergeTable* merges = &model->merges;
    if (HALO_LIKELY(n <= SHORT_LIMIT && merges->packed != NULL)) {
        sc->piece_out_len = merge_short_packed(merges, syms, n, sc->piece_out, model->raw_miss_no_single);
        return;
    }
    halo_run_bpe_merges_slow(model, syms, n, sc);
}
