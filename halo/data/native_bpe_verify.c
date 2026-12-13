/* Verify a live tokenizer's added tokens and reference encodings in one call. */
#include "native_bpe_internal.h"

/* Strings are Arrow UTF-8 buffers, added tokens first, then parity probes.
 * Probe ID lists have their own (zero-based) int32 offsets. */
int32_t halo_bpe_verify_batch(
    const HaloBpeModel* model, const uint8_t* text, const int32_t* offsets,
    int32_t n_added, const int32_t* added_ids, const uint8_t* special,
    int32_t n_probes, const int32_t* id_offsets, const int32_t* ids, int32_t split_special
) {
    if (model->has_complex_added || model->json_added_count != n_added) return 0;
    for (int32_t i = 0; i < n_added; ++i) {
        const uint8_t* s = text + offsets[i];
        size_t len = (size_t)(offsets[i + 1] - offsets[i]);
        HaloTrieMatch match = halo_trie_longest_match(&model->trie, s, len, false);
        if (match.length != len || match.token_id != added_ids[i] ||
            !!(match.flags & HALO_TRIE_FLAG_SPECIAL) != special[i] ||
            halo_bytes_find(&model->full_vocab, s, len) != added_ids[i]) return 0;
    }

    HaloThreadScratch sc;
    if (!halo_scratch_init_tiny(&sc)) return 0;
    HaloTokenBuf dst;
    bool ok = halo_tokbuf_init(&dst, 256, false);
    offsets += n_added;
    const bool spiece = model->mode == HALO_MODE_SPIECE_ASCII || model->mode == HALO_MODE_SPIECE_FULL;
    for (int32_t i = 0; ok && i < n_probes; ++i) {
        const uint8_t* s = text + offsets[i];
        const uint8_t* end = text + offsets[i + 1];
        size_t len = (size_t)(end - s);
        bool fallback = false;
        dst.len = 0;
        if (spiece) halo_tokenize_spiece_doc(model, s, len, end, split_special != 0, &sc, &dst, &fallback);
        else halo_tokenize_bytelevel_doc(model, s, len, end, split_special != 0, &sc, &dst, &fallback);
        ok = !fallback && !sc.oom && !dst.oom && dst.len == (size_t)(id_offsets[i + 1] - id_offsets[i]) &&
             (!dst.len || !memcmp(dst.data, ids + id_offsets[i], dst.len * sizeof(*ids)));
    }
    halo_tokbuf_free(&dst);
    halo_scratch_free(&sc);
    return ok;
}
