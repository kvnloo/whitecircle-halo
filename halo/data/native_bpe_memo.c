/* TU 2b: Hot shared HaloMemo word-probe drain & certified cut fast-path (compiled at -O2 -mavx2). */

#include "native_bpe_internal.h"

/* Space and both cases of A-Z have unique, nonzero low six bits. */
static inline bool cut_alphabet(const uint8_t* p, size_t n) {
#if defined(__SSE2__) && (defined(__GNUC__) || defined(__clang__))
    typedef uint8_t Bytes __attribute__((vector_size(16)));
    typedef char Mask __attribute__((vector_size(16)));
    Bytes v;
    memcpy(&v, p, 16);
    Mask bad = (Mask)((((v | 32) - 'a') > 25) & (v != ' '));
    return !(__builtin_ia32_pmovmskb128(bad) & ((1U << n) - 1));
#elif defined(HALO_NEON)
    uint8x16_t v = vld1q_u8(p);
    uint8x16_t letter = vcleq_u8(vsubq_u8(vorrq_u8(v, vdupq_n_u8(32)), vdupq_n_u8('a')), vdupq_n_u8(25));
    uint8x16_t bad = vbicq_u8(vmvnq_u8(letter), vceqq_u8(v, vdupq_n_u8(' ')));
    return !(halo_neon_movemask_u8(bad) & ((1U << n) - 1));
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
            nsym = halo_populate_spiece_symbols(model, p, n, q->code & 1U, sc);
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
            memcpy(out, (const uint8_t*)slot + offsetof(WordRecord, ids), WORD_COPY_IDS * sizeof(*out));
            out += (uint8_t)meta;
        } else {
            out = resolve_word(model, q, spiece, sc, out);
            if (!out) return NULL;
        }
    }
    return out;
}
