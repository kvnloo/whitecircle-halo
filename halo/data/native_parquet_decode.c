/* Parallel Parquet page scan, zero-copy chunk compaction, and column assembly (compiled at -Og). */

#include "native_parquet_internal.h"

static uint8_t* alloc_col_values(size_t nbytes, bool* out_mmapped) {
    *out_mmapped = false;
    if (nbytes == 0) return NULL;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (nbytes >= (2U << 20)) {
        void* p = mmap(NULL, nbytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p != MAP_FAILED) {
            madvise(p, nbytes, MADV_HUGEPAGE);
            *out_mmapped = true;
            return (uint8_t*)p;
        }
    }
#endif
    return (uint8_t*)malloc(nbytes);
}

/* -------------------------------------------------------------------------
 * RLE / bit-packed hybrid decoder (specialized bit-1 def fast path + generic)
 * ------------------------------------------------------------------------- */

static bool decode_rle_values(const uint8_t** pp, const uint8_t* end, uint32_t bit_width, size_t count, uint32_t* out) {
    const uint8_t* p = *pp;
    uint32_t byte_width = (bit_width + 7U) / 8U;
    uint64_t mask = (bit_width == 32U) ? UINT64_MAX : ((UINT64_C(1) << bit_width) - 1U);
    size_t produced = 0;
    while (produced < count) {
        uint64_t header = 0;
        if (!halo_np_read_varint64(&p, end, &header)) return false;
        if ((header & 1U) == 0U) {
            uint64_t run_len64 = header >> 1;
            if (run_len64 == 0U || run_len64 > (uint64_t)(count - produced) || (size_t)(end - p) < byte_width) {
                return false;
            }
            size_t run_len = (size_t)run_len64;
            uint64_t value = 0;
            for (uint32_t j = 0; j < byte_width; ++j) value |= (uint64_t)(*p++) << (8U * j);
            uint32_t v32 = (uint32_t)(value & mask);
            for (size_t k = 0; k < run_len; ++k) out[produced + k] = v32;
            produced += run_len;
        } else {
            uint64_t groups64 = header >> 1;
            size_t limit = count - produced;
            size_t max_groups = ((limit - 1U) >> 3) + 1U;
            size_t rem_bytes = (size_t)(end - p);
            if (groups64 == 0U || groups64 > (uint64_t)max_groups || groups64 > (uint64_t)(SIZE_MAX / 8U)) {
                return false;
            }
            size_t groups = (size_t)groups64;
            if (bit_width > 32U || (bit_width > 0U && groups > rem_bytes / (size_t)bit_width)) return false;
            size_t nvalues = groups * 8U;
            size_t nbytes = groups * (size_t)bit_width;
            const uint8_t* bitp = p;
            size_t bitpos = 0;
            for (size_t i = 0; i < nvalues; ++i) {
                size_t byte_index = bitpos >> 3;
                uint32_t shift = (uint32_t)(bitpos & 7U);
                uint64_t raw = 0;
                size_t available = nbytes - byte_index;
                size_t take = available < 8U ? available : 8U;
                memcpy(&raw, bitp + byte_index, take);
                if (i < limit) out[produced + i] = (uint32_t)((raw >> shift) & mask);
                bitpos += bit_width;
            }
            p += nbytes;
            produced += (nvalues < limit) ? nvalues : limit;
        }
    }
    *pp = p;
    return true;
}

static bool decode_def_levels_bit1(const uint8_t* p, const uint8_t* end, size_t rows, uint8_t* defs, size_t* out_nulls) {
    if (rows == 0U) {
        *out_nulls = 0U;
        return true;
    }
    uint64_t header = 0;
    if (!halo_np_read_varint64(&p, end, &header)) return false;
    /* Fast path for 0-null columns: one RLE run covering all `rows` with value 1. */
    if (HALO_NP_LIKELY((header & 1U) == 0U && (header >> 1) == (uint64_t)rows && p < end && (*p & 1U) == 1U)) {
        memset(defs, 1, rows);
        *out_nulls = 0U;
        return true;
    }

    size_t produced = 0;
    size_t nulls = 0;
    for (;;) {
        if ((header & 1U) == 0U) {
            uint64_t run_len64 = header >> 1;
            if (run_len64 == 0U || run_len64 > (uint64_t)(rows - produced) || p >= end) return false;
            size_t run_len = (size_t)run_len64;
            uint8_t v = (*p++) & 1U;
            memset(defs + produced, v, run_len);
            if (!v) nulls += run_len;
            produced += run_len;
        } else {
            uint64_t groups64 = header >> 1;
            size_t limit = rows - produced;
            size_t max_groups = ((limit - 1U) >> 3) + 1U;
            size_t rem_bytes = (size_t)(end - p);
            if (groups64 == 0U || groups64 > (uint64_t)max_groups || groups64 > rem_bytes) return false;
            size_t groups = (size_t)groups64;
            size_t nvalues = groups * 8U;
            for (size_t i = 0; i < nvalues; ++i) {
                uint8_t b = p[i >> 3];
                uint8_t v = (uint8_t)((b >> (i & 7U)) & 1U);
                if (i < limit) {
                    defs[produced + i] = v;
                    if (!v) nulls += 1U;
                }
            }
            p += groups;
            produced += (nvalues < limit) ? nvalues : limit;
        }
        if (produced >= rows) break;
        if (!halo_np_read_varint64(&p, end, &header)) return false;
    }
    *out_nulls = nulls;
    return true;
}

static bool extract_def_bounds(
    const ColumnPlan* col,
    const PageInput* in,
    const uint8_t* data,
    size_t size,
    uint8_t* defs,
    size_t rows,
    size_t* out_value_start,
    size_t* out_nulls
) {
    if (!col->optional) {
        *out_value_start = (in->type == 3 && in->def_bytes > 0) ? (size_t)in->def_bytes : 0U;
        *out_nulls = 0U;
        return *out_value_start <= size;
    }
    const uint8_t* lp = NULL;
    const uint8_t* lend = NULL;
    if (in->type == 0) {
        if (size < 4U) return false;
        uint32_t level_len = halo_np_load_u32le(data);
        if ((size_t)level_len > size - 4U) return false;
        lp = data + 4;
        lend = lp + level_len;
        *out_value_start = 4U + (size_t)level_len;
    } else {
        if (in->def_bytes < 0 || (size_t)in->def_bytes > size) return false;
        lp = data;
        lend = data + in->def_bytes;
        *out_value_start = (size_t)in->def_bytes;
    }
    return decode_def_levels_bit1(lp, lend, rows, defs, out_nulls);
}

/* -------------------------------------------------------------------------
 * Page slab allocator, inflation, scan and zero-copy chunk compaction
 * ------------------------------------------------------------------------- */

static inline void write_offset(uint8_t* base, int64_t row, int64_t value, bool wide) {
    if (wide) {
        int64_t v = value;
        memcpy(base + (size_t)row * 8U, &v, 8);
    } else {
        int32_t v = (int32_t)value;
        memcpy(base + (size_t)row * 4U, &v, 4);
    }
}

int32_t halo_np_alloc_page_slab(void* ptr) {
    ReadContext* ctx = (ReadContext*)ptr;
    if (!ctx || ctx->status != 0) return -1;
    if (ctx->num_page_tasks == 0 || ctx->page_slab != NULL) return 0;

    size_t n = ctx->num_page_tasks;
    size_t* offs = (size_t*)malloc((n + 1U) * sizeof(size_t));
    if (!offs) { halo_np_set_error(ctx, "out of memory"); return -1; }

    size_t total = 0;
    for (size_t i = 0; i < n; ++i) {
        TaskRef t = ctx->page_tasks[i];
        const ColumnPlan* col = &ctx->columns[t.col_idx];
        const PageInput* in = &col->chunks[t.chunk_idx].pages[t.page_idx].input;
        if (col->codec == 1 && in->compressed) {
            size_t need = in->uncompressed_size;
            size_t aligned = (need + 63U) & ~(size_t)63U;
            if (aligned < need || total > SIZE_MAX - aligned - 64U) {
                free(offs);
                halo_np_set_error(ctx, "page slab overflow");
                return -1;
            }
            offs[i] = total;
            total += aligned;
        } else {
            offs[i] = SIZE_MAX;
        }
    }
    offs[n] = total;
    ctx->page_slab_offsets = offs;
    if (total > 0U) {
        size_t alloc_bytes = total + 64U;
        ctx->page_slab = alloc_col_values(alloc_bytes, &ctx->page_slab_mmapped);
        if (!ctx->page_slab) { halo_np_set_error(ctx, "out of memory"); return -1; }
        ctx->page_slab_bytes = alloc_bytes;
    }
    return 0;
}

static bool inflate_page(
    const uint8_t* fdata, size_t fsize, const PageInput* input, int codec, uint8_t* slab_dst, PageDecoded* out
) {
    if (input->file_offset < 0 || (uint64_t)input->file_offset > (uint64_t)fsize) return false;
    size_t off = (size_t)input->file_offset;
    if (input->header_size > fsize - off) return false;
    size_t begin = off + input->header_size;
    if (input->compressed_size > fsize - begin) return false;
    const uint8_t* encoded = fdata + begin;
    size_t encoded_size = input->compressed_size;
    size_t payload_uncompressed = input->uncompressed_size;
    size_t level_prefix = 0;
    if (input->type == 3) {
        if (input->def_bytes < 0) return false;
        level_prefix = (size_t)input->def_bytes;
        if (level_prefix > input->uncompressed_size || level_prefix > encoded_size) return false;
        payload_uncompressed = input->uncompressed_size - level_prefix;
    }
    if (codec == 0 || !input->compressed) {
        free(out->owned);
        out->owned = NULL;
        out->data = encoded;
        out->size = encoded_size;
        out->in_slab = false;
        return encoded_size >= level_prefix;
    }
    if (codec != 1 || encoded_size < level_prefix) return false;
    uint8_t* buf = slab_dst;
    bool owned = false;
    if (!buf) {
        buf = (uint8_t*)malloc(payload_uncompressed + level_prefix);
        if (!buf) return false;
        owned = true;
    }
    if (level_prefix != 0U) memcpy(buf, encoded, level_prefix);
    if (!halo_np_snappy_decompress(encoded + level_prefix, encoded_size - level_prefix, buf + level_prefix, payload_uncompressed)) {
        if (owned) free(buf);
        return false;
    }
    free(out->owned);
    out->owned = owned ? buf : NULL;
    out->data = buf;
    out->size = payload_uncompressed + level_prefix;
    out->in_slab = !owned;
    return true;
}

static bool scan_plain_refs(
    const uint8_t* data, size_t size, size_t start, size_t count, StringRef** out_refs, uint64_t* out_bytes
) {
    StringRef* refs = count > 0U ? (StringRef*)malloc(count * sizeof(StringRef)) : NULL;
    if (count > 0U && !refs) return false;
    uint64_t bytes = 0;
    size_t pos = start;
    for (size_t i = 0; i < count; ++i) {
        if (pos + 4U > size) { free(refs); return false; }
        uint32_t len = halo_np_load_u32le(data + pos);
        pos += 4U;
        if (len > size - pos) { free(refs); return false; }
        refs[i].pos = (uint32_t)pos;
        refs[i].len = len;
        bytes += len;
        pos += len;
    }
    *out_refs = refs;
    if (out_bytes) *out_bytes = bytes;
    return true;
}

static bool build_validity_bitmap(size_t rows, const uint8_t* defs, uint8_t** out_buf, size_t* out_sz) {
    size_t vsz = (rows + 7U) / 8U;
    uint8_t* vbuf = (uint8_t*)calloc(vsz, 1);
    if (!vbuf) return false;
    for (size_t r = 0; r < rows; ++r) {
        if (defs[r] != 0U) vbuf[r >> 3] |= (uint8_t)(1U << (r & 7U));
    }
    *out_buf = vbuf;
    *out_sz = vsz;
    return true;
}

static bool scan_data_page(const ColumnPlan* col, const ChunkPlan* chunk, PagePlan* page) {
    const PageInput* in = &page->input;
    const uint8_t* data = page->decoded.data;
    size_t size = page->decoded.size;
    size_t rows = (size_t)in->num_rows;
    page->defs = rows > 0U ? (uint8_t*)malloc(rows) : NULL;
    if (rows > 0U && !page->defs) return false;
    if (rows > 0U && !col->optional) memset(page->defs, 1, rows);
    page->defs_len = rows;
    page->nulls = 0;

    size_t value_start = 0;
    size_t nulls = 0;
    if (!extract_def_bounds(col, in, data, size, page->defs, rows, &value_start, &nulls)) return false;
    page->nulls = (uint32_t)nulls;
    size_t valid_count = rows - nulls;

    if (in->encoding == 0) {
        StringRef* compact = NULL;
        uint64_t ignored = 0;
        if (!scan_plain_refs(data, size, value_start, valid_count, &compact, &ignored)) return false;
        page->refs = rows > 0U ? (StringRef*)calloc(rows, sizeof(StringRef)) : NULL;
        if (rows > 0U && !page->refs) { free(compact); return false; }
        page->refs_len = rows;
        size_t at = 0;
        uint64_t bytes = 0;
        for (size_t i = 0; i < rows; ++i) {
            if (page->defs[i] == 0U) continue;
            page->refs[i] = compact[at++];
            bytes += page->refs[i].len;
        }
        free(compact);
        page->data_begin = (int64_t)bytes;
        page->scan_ok = true;
        return true;
    }

    if (in->encoding == 2 || in->encoding == 8) {
        if (chunk->dictionary_refs_len == 0U || value_start >= size) return false;
        uint32_t bit_width = data[value_start];
        const uint8_t* p = data + value_start + 1;
        uint32_t* compact = valid_count > 0U ? (uint32_t*)malloc(valid_count * sizeof(uint32_t)) : NULL;
        if (valid_count > 0U && !compact) return false;
        bool ok = true;
        if (bit_width == 0U) {
            if (valid_count > 0U) memset(compact, 0, valid_count * sizeof(uint32_t));
        } else if (bit_width > 32U || !decode_rle_values(&p, data + size, bit_width, valid_count, compact)) {
            ok = false;
        }
        if (!ok) { free(compact); return false; }
        page->indices = rows > 0U ? (uint32_t*)malloc(rows * sizeof(uint32_t)) : NULL;
        if (rows > 0U && !page->indices) { free(compact); return false; }
        page->indices_len = rows;
        size_t at = 0;
        uint64_t bytes = 0;
        for (size_t i = 0; i < rows; ++i) {
            if (page->defs[i] == 0U) {
                page->indices[i] = UINT32_MAX;
                continue;
            }
            uint32_t idx = compact[at++];
            if (idx >= chunk->dictionary_refs_len) { free(compact); return false; }
            page->indices[i] = idx;
            bytes += chunk->dictionary_refs[idx].len;
        }
        free(compact);
        page->data_begin = (int64_t)bytes;
        page->scan_ok = true;
        return true;
    }
    return false;
}

static bool scan_data_page_chunk_zerocopy(
    ReadContext* ctx, size_t task_idx, const ColumnPlan* col, const ChunkPlan* chunk, PagePlan* pg
) {
    const PageInput* in = &pg->input;
    const uint8_t* data = pg->decoded.data;
    size_t size = pg->decoded.size;
    size_t rows = (size_t)in->num_rows;
    if (rows > (size_t)INT32_MAX || size > (size_t)INT32_MAX) return false;

    uint8_t stack_defs[4096];
    uint8_t* defs = NULL;
    bool defs_owned = false;
    if (col->optional && rows > 0U) {
        if (rows <= sizeof(stack_defs)) {
            defs = stack_defs;
        } else {
            defs = (uint8_t*)malloc(rows);
            if (!defs) return false;
            defs_owned = true;
        }
    }

    size_t value_start = 0;
    size_t nulls = 0;
    if (!extract_def_bounds(col, in, data, size, defs, rows, &value_start, &nulls)) {
        if (defs_owned) free(defs);
        return false;
    }
    pg->defs_len = rows;
    pg->nulls = (uint32_t)nulls;
    size_t valid_count = rows - nulls;

    int32_t* offs = (int32_t*)malloc((rows + 1U) * sizeof(int32_t));
    if (!offs) {
        if (defs_owned) free(defs);
        return false;
    }
    pg->chunk_offsets = offs;
    pg->chunk_offsets_size = (rows + 1U) * sizeof(int32_t);

    if (rows == 0U) {
        offs[0] = 0;
        pg->chunk_values = NULL;
        pg->chunk_values_len = 0;
        pg->chunk_values_owned = false;
        pg->data_begin = 0;
        pg->scan_ok = true;
        if (defs_owned) free(defs);
        return true;
    }

    if (in->encoding == 0) {
        if (pg->decoded.in_slab && ctx->page_slab && ctx->page_slab_offsets &&
            ctx->page_slab_offsets[task_idx] != SIZE_MAX) {
            uint8_t* dst = ctx->page_slab + ctx->page_slab_offsets[task_idx];
            size_t rpos = value_start;
            size_t wpos = 0;
            for (size_t r = 0; r < rows; ++r) {
                offs[r] = (int32_t)wpos;
                if (col->optional && defs[r] == 0U) continue;
                if (rpos + 4U > size) { if (defs_owned) free(defs); return false; }
                uint32_t len = halo_np_load_u32le(data + rpos);
                rpos += 4U;
                if (len > size - rpos || wpos + (size_t)len > (size_t)INT32_MAX) {
                    if (defs_owned) free(defs);
                    return false;
                }
                if (len != 0U) memmove(dst + wpos, data + rpos, len);
                wpos += len;
                rpos += len;
            }
            offs[rows] = (int32_t)wpos;
            pg->chunk_values = dst;
            pg->chunk_values_len = wpos;
            pg->chunk_values_owned = false;
            pg->data_begin = (int64_t)wpos;
        } else {
            StringRef* compact = NULL;
            uint64_t total_bytes = 0;
            if (!scan_plain_refs(data, size, value_start, valid_count, &compact, &total_bytes) ||
                total_bytes > (uint64_t)INT32_MAX) {
                free(compact);
                if (defs_owned) free(defs);
                return false;
            }
            uint8_t* vals = total_bytes > 0U ? (uint8_t*)malloc((size_t)total_bytes) : NULL;
            if (total_bytes > 0U && !vals) {
                free(compact);
                if (defs_owned) free(defs);
                return false;
            }
            size_t at = 0;
            size_t wpos = 0;
            for (size_t r = 0; r < rows; ++r) {
                offs[r] = (int32_t)wpos;
                if (col->optional && defs[r] == 0U) continue;
                StringRef sr = compact[at++];
                if (sr.len != 0U) memcpy(vals + wpos, data + sr.pos, sr.len);
                wpos += sr.len;
            }
            offs[rows] = (int32_t)wpos;
            free(compact);
            pg->chunk_values = vals;
            pg->chunk_values_len = wpos;
            pg->chunk_values_owned = (vals != NULL);
            pg->data_begin = (int64_t)wpos;
        }
    } else if (in->encoding == 2 || in->encoding == 8) {
        if (chunk->dictionary_refs_len == 0U || value_start >= size) {
            if (defs_owned) free(defs);
            return false;
        }
        uint32_t bit_width = data[value_start];
        const uint8_t* p = data + value_start + 1;
        uint32_t* compact = valid_count > 0U ? (uint32_t*)malloc(valid_count * sizeof(uint32_t)) : NULL;
        if (valid_count > 0U && !compact) {
            if (defs_owned) free(defs);
            return false;
        }
        bool ok = true;
        if (bit_width == 0U) {
            if (valid_count > 0U) memset(compact, 0, valid_count * sizeof(uint32_t));
        } else if (bit_width > 32U || !decode_rle_values(&p, data + size, bit_width, valid_count, compact)) {
            ok = false;
        }
        if (!ok) {
            free(compact);
            if (defs_owned) free(defs);
            return false;
        }
        uint64_t total_bytes = 0;
        for (size_t i = 0; i < valid_count; ++i) {
            uint32_t idx = compact[i];
            if (idx >= chunk->dictionary_refs_len) {
                free(compact);
                if (defs_owned) free(defs);
                return false;
            }
            total_bytes += chunk->dictionary_refs[idx].len;
        }
        if (total_bytes > (uint64_t)INT32_MAX) {
            free(compact);
            if (defs_owned) free(defs);
            return false;
        }
        uint8_t* vals = total_bytes > 0U ? (uint8_t*)malloc((size_t)total_bytes) : NULL;
        if (total_bytes > 0U && !vals) {
            free(compact);
            if (defs_owned) free(defs);
            return false;
        }
        size_t at = 0;
        size_t wpos = 0;
        for (size_t r = 0; r < rows; ++r) {
            offs[r] = (int32_t)wpos;
            if (col->optional && defs[r] == 0U) continue;
            StringRef sr = chunk->dictionary_refs[compact[at++]];
            if (sr.len != 0U) memcpy(vals + wpos, chunk->dictionary.data + sr.pos, sr.len);
            wpos += sr.len;
        }
        offs[rows] = (int32_t)wpos;
        free(compact);
        pg->chunk_values = vals;
        pg->chunk_values_len = wpos;
        pg->chunk_values_owned = (vals != NULL);
        pg->data_begin = (int64_t)wpos;
    } else {
        if (defs_owned) free(defs);
        return false;
    }

    if (nulls > 0U) {
        if (!build_validity_bitmap(rows, defs, &pg->chunk_validity, &pg->chunk_validity_size)) {
            if (defs_owned) free(defs);
            return false;
        }
    }
    if (defs_owned) free(defs);
    free(pg->decoded.owned);
    pg->decoded.owned = NULL;
    pg->decoded.data = NULL;
    pg->decoded.size = 0;
    pg->scan_ok = true;
    return true;
}

static int32_t run_one_page_task(ReadContext* ctx, size_t task_idx, bool zero_copy) {
    const uint8_t* fdata = (const uint8_t*)ctx->mapping;
    TaskRef t = ctx->page_tasks[task_idx];
    ColumnPlan* col = &ctx->columns[t.col_idx];
    ChunkPlan* ch = &col->chunks[t.chunk_idx];
    PagePlan* pg = &ch->pages[t.page_idx];
    uint8_t* slab_dst = NULL;
    if (ctx->page_slab && ctx->page_slab_offsets && ctx->page_slab_offsets[task_idx] != SIZE_MAX) {
        slab_dst = ctx->page_slab + ctx->page_slab_offsets[task_idx];
    }
    if (!inflate_page(fdata, ctx->file_size, &pg->input, col->codec, slab_dst, &pg->decoded)) return -1;
    if (zero_copy) {
        return scan_data_page_chunk_zerocopy(ctx, task_idx, col, ch, pg) ? 0 : -1;
    }
    return scan_data_page(col, ch, pg) ? 0 : -1;
}

int32_t halo_np_run_dict_range(void* ptr, int64_t start, int64_t end) {
    ReadContext* ctx = (ReadContext*)ptr;
    if (!ctx) return -1;
    const uint8_t* fdata = (const uint8_t*)ctx->mapping;
    for (int64_t i = start; i < end; ++i) {
        TaskRef t = ctx->dict_tasks[i];
        ColumnPlan* col = &ctx->columns[t.col_idx];
        ChunkPlan* ch = &col->chunks[t.chunk_idx];
        if (!inflate_page(fdata, ctx->file_size, &ch->dictionary_input, col->codec, NULL, &ch->dictionary)) {
            return -1;
        }
        uint64_t ignored = 0;
        if (!scan_plain_refs(ch->dictionary.data, ch->dictionary.size, 0,
                             (size_t)ch->dictionary_input.num_values, &ch->dictionary_refs, &ignored)) {
            return -2;
        }
        ch->dictionary_refs_len = (size_t)ch->dictionary_input.num_values;
    }
    return 0;
}

int32_t halo_np_run_page_range(void* ptr, int64_t start, int64_t end) {
    ReadContext* ctx = (ReadContext*)ptr;
    if (!ctx) return -1;
    for (int64_t i = start; i < end; ++i) {
        if (run_one_page_task(ctx, (size_t)i, false) != 0) return -1;
    }
    return 0;
}

int32_t halo_np_run_plain_range(void* ptr, int64_t start, int64_t end, int32_t zero_copy) {
    ReadContext* ctx = (ReadContext*)ptr;
    if (!ctx) return -1;
    for (int64_t i = start; i < end; ++i) {
        if (run_one_page_task(ctx, ctx->plain_task_indices[i], zero_copy != 0) != 0) return -1;
    }
    return 0;
}

int32_t halo_np_run_dict_page_range(void* ptr, int64_t start, int64_t end, int32_t zero_copy) {
    ReadContext* ctx = (ReadContext*)ptr;
    if (!ctx) return -1;
    for (int64_t i = start; i < end; ++i) {
        if (run_one_page_task(ctx, ctx->dict_page_indices[i], zero_copy != 0) != 0) return -1;
    }
    return 0;
}

int32_t halo_np_alloc_output(void* ptr) {
    ReadContext* ctx = (ReadContext*)ptr;
    if (!ctx || ctx->rows < 0) {
        if (ctx) { ctx->status = 1; halo_np_set_error(ctx, "negative row count"); }
        return -1;
    }
    for (size_t ci = 0; ci < ctx->num_columns; ++ci) {
        ColumnPlan* col = &ctx->columns[ci];
        int64_t row_cursor = 0;
        uint64_t byte_cursor = 0;
        int64_t nulls = 0;
        for (size_t ki = 0; ki < col->num_chunks; ++ki) {
            ChunkPlan* ch = &col->chunks[ki];
            int64_t chunk_rows = 0;
            for (size_t pi = 0; pi < ch->num_pages; ++pi) {
                PagePlan* pg = &ch->pages[pi];
                int64_t page_rows = (int64_t)pg->defs_len;
                if (!pg->scan_ok || pg->input.num_rows < 0 || page_rows != pg->input.num_rows || pg->data_begin < 0 ||
                    chunk_rows > INT64_MAX - page_rows || row_cursor > INT64_MAX - page_rows) {
                    ctx->status = 1;
                    halo_np_set_error(ctx, "page row count mismatch or overflow");
                    return -1;
                }
                uint64_t page_bytes = (uint64_t)pg->data_begin;
                if (byte_cursor > UINT64_MAX - page_bytes) {
                    ctx->status = 1;
                    halo_np_set_error(ctx, "column byte size overflow");
                    return -1;
                }
                pg->row_begin = row_cursor;
                pg->data_begin = (int64_t)byte_cursor;
                chunk_rows += page_rows;
                row_cursor += page_rows;
                byte_cursor += page_bytes;
                nulls += (int64_t)pg->nulls;
            }
            if (chunk_rows != ch->rows) {
                ctx->status = 1;
                halo_np_set_error(ctx, "row group page row count mismatch");
                return -1;
            }
        }
        if (row_cursor != col->rows || row_cursor != ctx->rows ||
            (uint64_t)col->rows >= (SIZE_MAX / 8U) - 1U || byte_cursor > (uint64_t)INT64_MAX) {
            ctx->status = 1;
            halo_np_set_error(ctx, "decoded column row count mismatch or overflow");
            return -1;
        }
        col->value_bytes = byte_cursor;
        col->null_count = nulls;
        col->use_large_offsets = (byte_cursor > (uint64_t)INT32_MAX) || (col->rows > INT32_MAX);
        if (byte_cursor > 0U) {
            col->values = alloc_col_values((size_t)byte_cursor, &col->values_mmapped);
            if (!col->values) { ctx->status = 2; halo_np_set_error(ctx, "out of memory"); return -1; }
        }
        col->offsets_size = (size_t)(col->rows + 1) * (col->use_large_offsets ? 8U : 4U);
        col->offsets = (uint8_t*)malloc(col->offsets_size);
        if (!col->offsets) { ctx->status = 2; halo_np_set_error(ctx, "out of memory"); return -1; }
    }
    return 0;
}

void halo_np_run_fill_range(void* ptr, int64_t start, int64_t end) {
    ReadContext* ctx = (ReadContext*)ptr;
    if (!ctx) return;
    for (int64_t i = start; i < end; ++i) {
        TaskRef t = ctx->page_tasks[i];
        ColumnPlan* col = &ctx->columns[t.col_idx];
        ChunkPlan* ch = &col->chunks[t.chunk_idx];
        PagePlan* pg = &ch->pages[t.page_idx];
        uint8_t* values = col->values;
        uint8_t* offsets = col->offsets;
        int64_t cursor = pg->data_begin;
        for (size_t r = 0; r < pg->defs_len; ++r) {
            int64_t row = pg->row_begin + (int64_t)r;
            write_offset(offsets, row, cursor, col->use_large_offsets);
            if (pg->defs[r] == 0U) continue;
            const uint8_t* src = NULL;
            uint32_t len = 0;
            if (pg->refs != NULL) {
                src = pg->decoded.data + pg->refs[r].pos;
                len = pg->refs[r].len;
            } else {
                StringRef sr = ch->dictionary_refs[pg->indices[r]];
                src = ch->dictionary.data + sr.pos;
                len = sr.len;
            }
            if (len != 0U) memcpy(values + cursor, src, len);
            cursor += len;
        }
    }
}

void halo_np_finalize(void* ptr) {
    ReadContext* ctx = (ReadContext*)ptr;
    if (!ctx) return;
    for (size_t ci = 0; ci < ctx->num_columns; ++ci) {
        ColumnPlan* col = &ctx->columns[ci];
        if (col->optional && col->null_count > 0 && col->rows > 0) {
            col->validity_size = (size_t)((col->rows + 7) / 8);
            col->validity = (uint8_t*)calloc(col->validity_size, 1);
            if (col->validity) {
                int64_t row = 0;
                for (size_t ki = 0; ki < col->num_chunks; ++ki) {
                    ChunkPlan* ch = &col->chunks[ki];
                    for (size_t pi = 0; pi < ch->num_pages; ++pi) {
                        const uint8_t* defs = ch->pages[pi].defs;
                        size_t n = ch->pages[pi].defs_len;
                        for (size_t r = 0; r < n; ++r, ++row) {
                            if (defs[r] != 0U) col->validity[row >> 3] |= (uint8_t)(1U << (row & 7));
                        }
                    }
                }
            }
        }
        write_offset(col->offsets, col->rows, (int64_t)col->value_bytes, col->use_large_offsets);
    }
    /* Release intermediate page buffers and page slab now that contiguous Arrow buffers are filled. */
    for (size_t ci = 0; ci < ctx->num_columns; ++ci) {
        ColumnPlan* col = &ctx->columns[ci];
        for (size_t ki = 0; ki < col->num_chunks; ++ki) {
            ChunkPlan* ch = &col->chunks[ki];
            free(ch->dictionary.owned); ch->dictionary.owned = NULL;
            free(ch->dictionary_refs); ch->dictionary_refs = NULL; ch->dictionary_refs_len = 0;
            for (size_t pi = 0; pi < ch->num_pages; ++pi) {
                PagePlan* pg = &ch->pages[pi];
                free(pg->decoded.owned); pg->decoded.owned = NULL;
                pg->decoded.data = NULL; pg->decoded.size = 0;
                free(pg->defs); pg->defs = NULL; pg->defs_len = 0;
                free(pg->indices); pg->indices = NULL; pg->indices_len = 0;
                free(pg->refs); pg->refs = NULL; pg->refs_len = 0;
            }
        }
    }
    halo_np_free_col_values(ctx->page_slab, ctx->page_slab_bytes, ctx->page_slab_mmapped);
    ctx->page_slab = NULL;
    ctx->page_slab_bytes = 0;
    ctx->page_slab_mmapped = false;
    ctx->status = 0;
}

int32_t halo_np_finalize_chunks(void* ptr) {
    ReadContext* ctx = (ReadContext*)ptr;
    if (!ctx || ctx->rows < 0) {
        if (ctx) { ctx->status = 1; halo_np_set_error(ctx, "negative row count"); }
        return -1;
    }
    for (size_t ci = 0; ci < ctx->num_columns; ++ci) {
        ColumnPlan* col = &ctx->columns[ci];
        int64_t row_cursor = 0;
        int64_t nulls = 0;
        for (size_t ki = 0; ki < col->num_chunks; ++ki) {
            ChunkPlan* ch = &col->chunks[ki];
            int64_t chunk_rows = 0;
            for (size_t pi = 0; pi < ch->num_pages; ++pi) {
                PagePlan* pg = &ch->pages[pi];
                int64_t page_rows = (int64_t)pg->defs_len;
                if (!pg->scan_ok || !pg->chunk_offsets || pg->input.num_rows < 0 || page_rows != pg->input.num_rows ||
                    chunk_rows > INT64_MAX - page_rows || row_cursor > INT64_MAX - page_rows) {
                    ctx->status = 1;
                    halo_np_set_error(ctx, "chunk page row count mismatch");
                    return -1;
                }
                chunk_rows += page_rows;
                row_cursor += page_rows;
                nulls += (int64_t)pg->nulls;
            }
            if (chunk_rows != ch->rows) {
                ctx->status = 1;
                halo_np_set_error(ctx, "row group chunk row count mismatch");
                return -1;
            }
            free(ch->dictionary.owned); ch->dictionary.owned = NULL;
            free(ch->dictionary_refs); ch->dictionary_refs = NULL; ch->dictionary_refs_len = 0;
        }
        if (row_cursor != col->rows || row_cursor != ctx->rows) {
            ctx->status = 1;
            halo_np_set_error(ctx, "chunked column row count mismatch");
            return -1;
        }
        col->null_count = nulls;
    }
    ctx->zero_copy_chunks = true;
    ctx->status = 0;
    return 0;
}
