/* Parquet Thrift footer + page-header parser, plan builder, cleanup and ABI accessors.
 * Compiled at -O0 for ~70 ms cold GCC build; runs once per Parquet file in <1 ms.
 */

#include "native_parquet_internal.h"

/* -------------------------------------------------------------------------
 * Minimal Thrift Compact Protocol tree (arena-free clean recursive structs)
 * ------------------------------------------------------------------------- */

enum { TV_NIL = 0, TV_BOOL = 1, TV_I64 = 2, TV_BYTES = 3, TV_LIST = 4, TV_STRUCT = 5 };

typedef struct TValue TValue;
typedef struct TField TField;

struct TValue {
    uint8_t kind;
    bool boolean;
    int64_t integer;
    char* bytes;
    size_t bytes_len;
    TValue* list;
    size_t list_len;
    TField* fields;
    size_t fields_len;
};

struct TField {
    int16_t id;
    TValue val;
};

static void tv_free(TValue* v) {
    if (!v) return;
    free(v->bytes);
    if (v->list) {
        for (size_t i = 0; i < v->list_len; ++i) tv_free(&v->list[i]);
        free(v->list);
    }
    if (v->fields) {
        for (size_t i = 0; i < v->fields_len; ++i) tv_free(&v->fields[i].val);
        free(v->fields);
    }
    memset(v, 0, sizeof(*v));
}

static const TValue* tv_field(const TValue* v, int16_t id) {
    if (!v || v->kind != TV_STRUCT) return NULL;
    for (size_t i = 0; i < v->fields_len; ++i) {
        if (v->fields[i].id == id) return &v->fields[i].val;
    }
    return NULL;
}

static int64_t tv_i64(const TValue* v, int16_t id, int64_t fallback) {
    const TValue* f = tv_field(v, id);
    if (!f) return fallback;
    if (f->kind == TV_BOOL) return f->boolean ? 1 : 0;
    return (f->kind == TV_I64) ? f->integer : fallback;
}

static const char* tv_str(const TValue* v, int16_t id, size_t* out_len) {
    const TValue* f = tv_field(v, id);
    if (f && f->kind == TV_BYTES && f->bytes) {
        if (out_len) *out_len = f->bytes_len;
        return f->bytes;
    }
    if (out_len) *out_len = 0;
    return "";
}

typedef struct {
    const uint8_t* p;
    const uint8_t* end;
    bool ok;
} CompactReader;

static bool cr_byte(CompactReader* r, uint8_t* v) {
    if (r->p >= r->end) { r->ok = false; return false; }
    *v = *r->p++;
    return true;
}

static bool cr_varint(CompactReader* r, uint64_t* v) {
    if (!halo_np_read_varint64(&r->p, r->end, v)) { r->ok = false; return false; }
    return true;
}

static bool cr_zigzag(CompactReader* r, int64_t* v) {
    uint64_t u = 0;
    if (!cr_varint(r, &u)) return false;
    *v = (int64_t)((u >> 1) ^ (~(u & 1U) + 1U));
    return true;
}

static TValue cr_struct(CompactReader* r, int depth);

static TValue cr_value(CompactReader* r, uint8_t type, int depth) {
    TValue out;
    memset(&out, 0, sizeof(out));
    if (depth > 32 || !r->ok) { r->ok = false; return out; }
    uint8_t b = 0;
    uint64_t n = 0;
    int64_t z = 0;
    switch (type) {
        case 1:
        case 2:
            out.kind = TV_BOOL;
            out.boolean = (type == 1);
            return out;
        case 3:
            if (!cr_byte(r, &b)) return out;
            out.kind = TV_I64;
            out.integer = (int8_t)b;
            return out;
        case 4:
        case 5:
        case 6:
            if (!cr_zigzag(r, &z)) return out;
            out.kind = TV_I64;
            out.integer = z;
            return out;
        case 7:
            if (r->end - r->p < 8) { r->ok = false; return out; }
            r->p += 8;
            out.kind = TV_I64;
            return out;
        case 8:
            if (!cr_varint(r, &n) || n > (uint64_t)(r->end - r->p)) { r->ok = false; return out; }
            out.kind = TV_BYTES;
            out.bytes = (char*)malloc((size_t)n + 1);
            if (!out.bytes) { r->ok = false; return out; }
            if (n) memcpy(out.bytes, r->p, (size_t)n);
            out.bytes[n] = '\0';
            out.bytes_len = (size_t)n;
            r->p += n;
            return out;
        case 9:
        case 10: {
            if (!cr_byte(r, &b)) return out;
            uint32_t count = b >> 4;
            uint8_t elem_type = b & 0x0fU;
            if (count == 15) {
                uint64_t wide = 0;
                if (!cr_varint(r, &wide) || wide > 100000000U) { r->ok = false; return out; }
                count = (uint32_t)wide;
            }
            out.kind = TV_LIST;
            if (count > 0) {
                out.list = (TValue*)calloc(count, sizeof(TValue));
                if (!out.list) { r->ok = false; return out; }
                for (uint32_t i = 0; i < count && r->ok; ++i) {
                    out.list[i] = cr_value(r, elem_type, depth + 1);
                    out.list_len = (size_t)(i + 1);
                }
            }
            return out;
        }
        case 11: {
            if (!cr_byte(r, &b)) return out;
            if (b != 0) {
                if (!cr_varint(r, &n) || n > 1000000U) { r->ok = false; return out; }
                uint8_t kt = b >> 4, vt = b & 0x0fU;
                for (uint64_t i = 0; i < n && r->ok; ++i) {
                    TValue k = cr_value(r, kt, depth + 1);
                    TValue v = cr_value(r, vt, depth + 1);
                    tv_free(&k);
                    tv_free(&v);
                }
            }
            out.kind = TV_LIST;
            return out;
        }
        case 12:
            return cr_struct(r, depth + 1);
        default:
            r->ok = false;
            return out;
    }
}

static TValue cr_struct(CompactReader* r, int depth) {
    TValue out;
    memset(&out, 0, sizeof(out));
    out.kind = TV_STRUCT;
    size_t cap = 0;
    int16_t last_id = 0;
    while (r->ok) {
        uint8_t header = 0;
        if (!cr_byte(r, &header)) { tv_free(&out); return out; }
        uint8_t type = header & 0x0fU;
        if (type == 0) return out;
        uint8_t delta = header >> 4;
        int16_t id = 0;
        if (delta != 0) {
            id = (int16_t)(last_id + delta);
        } else {
            int64_t z = 0;
            if (!cr_zigzag(r, &z) || z < -32768 || z > 32767) { r->ok = false; tv_free(&out); return out; }
            id = (int16_t)z;
        }
        last_id = id;
        TValue v = cr_value(r, type, depth + 1);
        if (!r->ok) { tv_free(&v); tv_free(&out); return out; }
        if (out.fields_len == cap) {
            size_t ncap = cap ? cap * 2 : 8;
            TField* nf = (TField*)realloc(out.fields, ncap * sizeof(TField));
            if (!nf) { r->ok = false; tv_free(&v); tv_free(&out); return out; }
            out.fields = nf;
            cap = ncap;
        }
        out.fields[out.fields_len].id = id;
        out.fields[out.fields_len].val = v;
        out.fields_len += 1;
    }
    tv_free(&out);
    return out;
}

static bool is_utf8_schema(const TValue* schema) {
    if (tv_i64(schema, 6, -1) == 0) return true;
    const TValue* logical = tv_field(schema, 10);
    return logical && logical->kind == TV_STRUCT && tv_field(logical, 1) != NULL;
}

static bool enum_pages(
    const uint8_t* fdata,
    size_t fsize,
    const TValue* col_meta,
    PageInput** out_pages,
    size_t* out_num_pages,
    PageInput* out_dict,
    bool* out_has_dict,
    char* errbuf,
    size_t errcap
) {
    int64_t num_values = tv_i64(col_meta, 5, -1);
    int64_t data_off0 = tv_i64(col_meta, 9, -1);
    int64_t dict_off = tv_i64(col_meta, 11, -1);
    *out_has_dict = dict_off > 0;
    *out_pages = NULL;
    *out_num_pages = 0;
    if (num_values < 0 || data_off0 < 0) {
        halo_np_copy_err(errbuf, errcap, "missing column offsets");
        return false;
    }
    if (num_values == 0) {
        *out_has_dict = false;
        return true;
    }

    if (*out_has_dict) {
        if (dict_off < 0 || (uint64_t)dict_off >= fsize) {
            halo_np_copy_err(errbuf, errcap, "malformed dictionary page header");
            return false;
        }
        CompactReader r = {fdata + dict_off, fdata + fsize, true};
        TValue h = cr_struct(&r, 0);
        if (!r.ok || h.kind != TV_STRUCT) {
            tv_free(&h);
            halo_np_copy_err(errbuf, errcap, "malformed dictionary page header");
            return false;
        }
        size_t hlen = (size_t)(r.p - (fdata + dict_off));
        memset(out_dict, 0, sizeof(*out_dict));
        int64_t dict_uncomp = tv_i64(&h, 2, -1);
        int64_t dict_comp = tv_i64(&h, 3, -1);
        size_t dict_rem = fsize - (size_t)dict_off - hlen;
        if (dict_uncomp <= 0 || dict_comp <= 0 || (uint64_t)dict_comp > (uint64_t)dict_rem) {
            tv_free(&h);
            halo_np_copy_err(errbuf, errcap, "malformed dictionary page bounds");
            return false;
        }
        out_dict->type = (int)tv_i64(&h, 1, -1);
        out_dict->uncompressed_size = (size_t)dict_uncomp;
        out_dict->compressed_size = (size_t)dict_comp;
        out_dict->file_offset = dict_off;
        out_dict->header_size = hlen;
        out_dict->compressed = true;
        const TValue* dh = tv_field(&h, 7);
        if (out_dict->type != 2 || !dh) {
            tv_free(&h);
            halo_np_copy_err(errbuf, errcap, "unsupported dictionary page layout");
            return false;
        }
        int64_t dict_nvals = tv_i64(dh, 1, -1);
        out_dict->encoding = (int)tv_i64(dh, 2, -1);
        tv_free(&h);
        if (dict_nvals < 0 || dict_nvals > INT32_MAX || out_dict->encoding != 0) {
            halo_np_copy_err(errbuf, errcap, "dictionary page is not PLAIN or has invalid count");
            return false;
        }
        out_dict->num_values = (int32_t)dict_nvals;
    }

    size_t cap = 64, np = 0;
    PageInput* pages = (PageInput*)malloc(cap * sizeof(PageInput));
    if (!pages) { halo_np_copy_err(errbuf, errcap, "out of memory"); return false; }

    int64_t offset = data_off0;
    int64_t values_seen = 0;
    while (values_seen < num_values) {
        if (offset < 0 || (uint64_t)offset >= fsize) {
            free(pages);
            halo_np_copy_err(errbuf, errcap, "malformed data page header");
            return false;
        }
        CompactReader r = {fdata + offset, fdata + fsize, true};
        TValue h = cr_struct(&r, 0);
        if (!r.ok || h.kind != TV_STRUCT) {
            tv_free(&h);
            free(pages);
            halo_np_copy_err(errbuf, errcap, "malformed data page header");
            return false;
        }
        size_t hlen = (size_t)(r.p - (fdata + offset));
        PageInput pi;
        memset(&pi, 0, sizeof(pi));
        int64_t uncomp_i64 = tv_i64(&h, 2, -1);
        int64_t comp_i64 = tv_i64(&h, 3, -1);
        size_t rem_bytes = fsize - (size_t)offset - hlen;
        pi.type = (int)tv_i64(&h, 1, -1);
        pi.file_offset = offset;
        pi.header_size = hlen;
        if (uncomp_i64 <= 0 || comp_i64 <= 0 || (uint64_t)comp_i64 > (uint64_t)rem_bytes) {
            tv_free(&h);
            free(pages);
            halo_np_copy_err(errbuf, errcap, "malformed page bounds");
            return false;
        }
        pi.uncompressed_size = (size_t)uncomp_i64;
        pi.compressed_size = (size_t)comp_i64;
        if (pi.type == 0) {
            const TValue* dh = tv_field(&h, 5);
            if (!dh) { tv_free(&h); free(pages); halo_np_copy_err(errbuf, errcap, "missing v1 page header"); return false; }
            int64_t nvals = tv_i64(dh, 1, -1);
            if (nvals <= 0 || nvals > INT32_MAX) {
                tv_free(&h); free(pages); halo_np_copy_err(errbuf, errcap, "invalid page row count"); return false;
            }
            pi.num_values = (int32_t)nvals;
            pi.encoding = (int)tv_i64(dh, 2, -1);
            pi.num_rows = pi.num_values;
            pi.compressed = true;
        } else if (pi.type == 3) {
            const TValue* dh = tv_field(&h, 8);
            if (!dh) { tv_free(&h); free(pages); halo_np_copy_err(errbuf, errcap, "missing v2 page header"); return false; }
            int64_t nvals = tv_i64(dh, 1, -1);
            int64_t nnulls = tv_i64(dh, 2, 0);
            int64_t nrows = tv_i64(dh, 3, nvals);
            int64_t def_b = tv_i64(dh, 5, 0);
            if (nvals <= 0 || nvals > INT32_MAX || nrows < 0 || nrows > INT32_MAX ||
                nnulls < 0 || nnulls > INT32_MAX || def_b < 0 || def_b > uncomp_i64 || def_b > INT32_MAX) {
                tv_free(&h); free(pages); halo_np_copy_err(errbuf, errcap, "invalid v2 page header"); return false;
            }
            pi.num_values = (int32_t)nvals;
            pi.num_nulls = (int32_t)nnulls;
            pi.num_rows = (int32_t)nrows;
            pi.encoding = (int)tv_i64(dh, 4, -1);
            pi.def_bytes = (int32_t)def_b;
            pi.compressed = tv_i64(dh, 7, 1) != 0;
        } else {
            tv_free(&h);
            free(pages);
            halo_np_copy_err(errbuf, errcap, "unsupported non-data page inside column chunk");
            return false;
        }
        tv_free(&h);
        if (pi.num_values <= 0 || pi.num_rows < 0) {
            free(pages);
            halo_np_copy_err(errbuf, errcap, "invalid page row count");
            return false;
        }
        if (np == cap) {
            cap *= 2;
            PageInput* npages = (PageInput*)realloc(pages, cap * sizeof(PageInput));
            if (!npages) { free(pages); halo_np_copy_err(errbuf, errcap, "out of memory"); return false; }
            pages = npages;
        }
        pages[np++] = pi;
        values_seen += pi.num_values;
        offset += (int64_t)(pi.header_size + pi.compressed_size);
    }
    if (values_seen != num_values) {
        free(pages);
        halo_np_copy_err(errbuf, errcap, "page row accounting mismatch");
        return false;
    }
    *out_pages = pages;
    *out_num_pages = np;
    return true;
}

void halo_np_free(void* ptr) {
    ReadContext* ctx = (ReadContext*)ptr;
    if (!ctx) return;
    if (ctx->columns) {
        for (size_t ci = 0; ci < ctx->num_columns; ++ci) {
            ColumnPlan* col = &ctx->columns[ci];
            free(col->name);
            halo_np_free_col_values(col->values, (size_t)col->value_bytes, col->values_mmapped);
            free(col->offsets);
            free(col->validity);
            if (col->chunks) {
                for (size_t ki = 0; ki < col->num_chunks; ++ki) {
                    ChunkPlan* ch = &col->chunks[ki];
                    free(ch->dictionary.owned);
                    free(ch->dictionary_refs);
                    if (ch->pages) {
                        for (size_t pi = 0; pi < ch->num_pages; ++pi) {
                            PagePlan* pg = &ch->pages[pi];
                            free(pg->decoded.owned);
                            free(pg->defs);
                            free(pg->indices);
                            free(pg->refs);
                            if (pg->chunk_values_owned) free(pg->chunk_values);
                            free(pg->chunk_offsets);
                            free(pg->chunk_validity);
                        }
                        free(ch->pages);
                    }
                }
                free(col->chunks);
            }
        }
        free(ctx->columns);
    }
    halo_np_free_col_values(ctx->page_slab, ctx->page_slab_bytes, ctx->page_slab_mmapped);
    free(ctx->page_slab_offsets);
    free(ctx->dict_tasks);
    free(ctx->page_tasks);
    free(ctx->plain_task_indices);
    free(ctx->dict_page_indices);
    if (ctx->mapping && ctx->mapping != MAP_FAILED) munmap(ctx->mapping, ctx->file_size);
    if (ctx->fd >= 0) close(ctx->fd);
    free(ctx);
}

void* halo_np_open_plan(const char* path, const char* columns_csv) {
    ReadContext* ctx = (ReadContext*)calloc(1, sizeof(ReadContext));
    if (!ctx) return NULL;
    ctx->status = 1;
    ctx->fd = open(path, O_RDONLY);
    if (ctx->fd < 0) { halo_np_set_error(ctx, "cannot read file"); return ctx; }
    off_t end = lseek(ctx->fd, 0, SEEK_END);
    if (end < 0) { halo_np_set_error(ctx, "cannot stat file"); return ctx; }
    ctx->file_size = (size_t)end;
    if (ctx->file_size < 12) { halo_np_set_error(ctx, "not a Parquet file"); return ctx; }
    ctx->mapping = mmap(NULL, ctx->file_size, PROT_READ, MAP_PRIVATE, ctx->fd, 0);
    if (ctx->mapping == MAP_FAILED) { ctx->mapping = NULL; halo_np_set_error(ctx, "mmap failed"); return ctx; }

    const uint8_t* fdata = (const uint8_t*)ctx->mapping;
    size_t fsize = ctx->file_size;
    if (memcmp(fdata, "PAR1", 4) != 0 || memcmp(fdata + fsize - 4, "PAR1", 4) != 0) {
        halo_np_set_error(ctx, "not a Parquet file");
        return ctx;
    }
    uint32_t footer_len = halo_np_load_u32le(fdata + fsize - 8);
    if ((uint64_t)footer_len + 12ULL > fsize) { halo_np_set_error(ctx, "malformed footer"); return ctx; }
    size_t footer_off = fsize - 8 - footer_len;
    CompactReader fr = {fdata + footer_off, fdata + footer_off + footer_len, true};
    TValue meta = cr_struct(&fr, 0);
    if (!fr.ok || meta.kind != TV_STRUCT) { tv_free(&meta); halo_np_set_error(ctx, "malformed thrift footer"); return ctx; }

    const TValue* schema_list = tv_field(&meta, 2);
    const TValue* rg_list = tv_field(&meta, 4);
    if (!schema_list || schema_list->kind != TV_LIST || schema_list->list_len < 2 ||
        !rg_list || rg_list->kind != TV_LIST) {
        tv_free(&meta);
        halo_np_set_error(ctx, "unsupported empty/nested schema");
        return ctx;
    }
    int64_t nchildren = tv_i64(&schema_list->list[0], 5, 0);
    if (nchildren <= 0 || nchildren + 1 != (int64_t)schema_list->list_len) {
        tv_free(&meta);
        halo_np_set_error(ctx, "nested schema unsupported");
        return ctx;
    }

    /* Parse requested column names CSV (empty => all columns) */
    size_t nwant = 0;
    const char** want_ptr = NULL;
    size_t* want_len = NULL;
    if (!columns_csv || columns_csv[0] == '\0') {
        nwant = (size_t)nchildren;
        want_ptr = (const char**)malloc(nwant * sizeof(char*));
        want_len = (size_t*)malloc(nwant * sizeof(size_t));
        if (!want_ptr || !want_len) { free(want_ptr); free(want_len); tv_free(&meta); halo_np_set_error(ctx, "out of memory"); return ctx; }
        for (size_t i = 0; i < nwant; ++i) {
            want_ptr[i] = tv_str(&schema_list->list[i + 1], 4, &want_len[i]);
        }
    } else {
        size_t cnt = 1;
        for (const char* p = columns_csv; *p; ++p) if (*p == ',') cnt += 1;
        want_ptr = (const char**)malloc(cnt * sizeof(char*));
        want_len = (size_t*)malloc(cnt * sizeof(size_t));
        if (!want_ptr || !want_len) { free(want_ptr); free(want_len); tv_free(&meta); halo_np_set_error(ctx, "out of memory"); return ctx; }
        const char* s = columns_csv;
        for (const char* p = columns_csv; ; ++p) {
            if (*p == ',' || *p == '\0') {
                want_ptr[nwant] = s;
                want_len[nwant] = (size_t)(p - s);
                nwant += 1;
                if (*p == '\0') break;
                s = p + 1;
            }
        }
    }

    ctx->rows = tv_i64(&meta, 3, 0);
    ctx->columns = (ColumnPlan*)calloc(nwant, sizeof(ColumnPlan));
    ctx->num_columns = nwant;
    if (!ctx->columns) { free(want_ptr); free(want_len); tv_free(&meta); halo_np_set_error(ctx, "out of memory"); return ctx; }

    size_t total_dict = 0, total_pages = 0, total_plain = 0, total_dict_pages = 0;
    for (size_t wi = 0; wi < nwant; ++wi) {
        int schema_idx = -1;
        for (int64_t si = 1; si <= nchildren; ++si) {
            size_t slen = 0;
            const char* sname = tv_str(&schema_list->list[si], 4, &slen);
            if (slen == want_len[wi] && memcmp(sname, want_ptr[wi], slen) == 0) {
                schema_idx = (int)si;
                break;
            }
        }
        if (schema_idx < 0) { free(want_ptr); free(want_len); tv_free(&meta); halo_np_set_error(ctx, "selected column missing"); return ctx; }

        const TValue* schema = &schema_list->list[schema_idx];
        ColumnPlan* col = &ctx->columns[wi];
        col->name = (char*)malloc(want_len[wi] + 1);
        if (!col->name) { free(want_ptr); free(want_len); tv_free(&meta); halo_np_set_error(ctx, "out of memory"); return ctx; }
        memcpy(col->name, want_ptr[wi], want_len[wi]);
        col->name[want_len[wi]] = '\0';
        col->utf8 = is_utf8_schema(schema);
        int64_t physical = tv_i64(schema, 1, -1);
        int64_t repetition = tv_i64(schema, 3, -1);
        col->optional = (repetition == 1);
        if (physical != 6 || repetition < 0 || repetition > 1 || tv_i64(schema, 5, 0) != 0) {
            free(want_ptr); free(want_len); tv_free(&meta);
            halo_np_set_error(ctx, "only flat BYTE_ARRAY columns are supported");
            return ctx;
        }

        col->num_chunks = rg_list->list_len;
        col->chunks = col->num_chunks > 0 ? (ChunkPlan*)calloc(col->num_chunks, sizeof(ChunkPlan)) : NULL;
        if (col->num_chunks > 0 && !col->chunks) {
            free(want_ptr); free(want_len); tv_free(&meta);
            halo_np_set_error(ctx, "out of memory");
            return ctx;
        }

        for (size_t rgi = 0; rgi < rg_list->list_len; ++rgi) {
            const TValue* rg = &rg_list->list[rgi];
            const TValue* chunks = tv_field(rg, 1);
            if (!chunks || chunks->kind != TV_LIST || (size_t)(schema_idx - 1) >= chunks->list_len) {
                free(want_ptr); free(want_len); tv_free(&meta);
                halo_np_set_error(ctx, "row group column mismatch");
                return ctx;
            }
            const TValue* cmeta = tv_field(&chunks->list[schema_idx - 1], 3);
            if (!cmeta) { free(want_ptr); free(want_len); tv_free(&meta); halo_np_set_error(ctx, "missing column metadata"); return ctx; }
            int codec = (int)tv_i64(cmeta, 4, -1);
            if (codec != 0 && codec != 1) { free(want_ptr); free(want_len); tv_free(&meta); halo_np_set_error(ctx, "unsupported compression codec"); return ctx; }
            if (rgi == 0) col->codec = codec;
            else if (col->codec != codec) { free(want_ptr); free(want_len); tv_free(&meta); halo_np_set_error(ctx, "mixed codecs unsupported"); return ctx; }

            const TValue* path_list = tv_field(cmeta, 3);
            if (!path_list || path_list->kind != TV_LIST || path_list->list_len != 1 ||
                path_list->list[0].kind != TV_BYTES || path_list->list[0].bytes_len != want_len[wi] ||
                memcmp(path_list->list[0].bytes, want_ptr[wi], want_len[wi]) != 0) {
                free(want_ptr); free(want_len); tv_free(&meta);
                halo_np_set_error(ctx, "nested or mismatched column path");
                return ctx;
            }

            ChunkPlan* ch = &col->chunks[rgi];
            ch->rows = tv_i64(rg, 3, tv_i64(cmeta, 5, 0));
            if (ch->rows < 0 || col->rows > INT64_MAX - ch->rows) {
                free(want_ptr); free(want_len); tv_free(&meta);
                halo_np_set_error(ctx, "invalid row group row count");
                return ctx;
            }

            PageInput* inputs = NULL;
            size_t n_inputs = 0;
            if (!enum_pages(fdata, fsize, cmeta, &inputs, &n_inputs, &ch->dictionary_input, &ch->has_dictionary,
                            ctx->error, sizeof(ctx->error))) {
                free(want_ptr); free(want_len); tv_free(&meta);
                return ctx;
            }
            ch->pages = n_inputs > 0 ? (PagePlan*)calloc(n_inputs, sizeof(PagePlan)) : NULL;
            if (n_inputs > 0 && !ch->pages) {
                free(inputs); free(want_ptr); free(want_len); tv_free(&meta);
                halo_np_set_error(ctx, "out of memory");
                return ctx;
            }
            ch->num_pages = n_inputs;
            for (size_t pi = 0; pi < n_inputs; ++pi) {
                int enc = inputs[pi].encoding;
                if (enc != 0 && enc != 2 && enc != 8) {
                    free(inputs); free(want_ptr); free(want_len); tv_free(&meta);
                    halo_np_set_error(ctx, "unsupported page encoding");
                    return ctx;
                }
                if (enc == 0) total_plain += 1;
                else total_dict_pages += 1;
                ch->pages[pi].input = inputs[pi];
            }
            free(inputs);
            col->rows += ch->rows;
            col->total_pages += n_inputs;
            if (ch->has_dictionary) total_dict += 1;
            total_pages += n_inputs;
        }
        if (col->rows != ctx->rows) {
            free(want_ptr); free(want_len); tv_free(&meta);
            halo_np_set_error(ctx, "column row count mismatch");
            return ctx;
        }
    }

    free(want_ptr);
    free(want_len);
    tv_free(&meta);

    if (total_dict > 0) {
        ctx->dict_tasks = (TaskRef*)malloc(total_dict * sizeof(TaskRef));
        if (!ctx->dict_tasks) { halo_np_set_error(ctx, "out of memory"); return ctx; }
        size_t di = 0;
        for (size_t ci = 0; ci < ctx->num_columns; ++ci) {
            for (size_t ki = 0; ki < ctx->columns[ci].num_chunks; ++ki) {
                if (ctx->columns[ci].chunks[ki].has_dictionary) {
                    ctx->dict_tasks[di++] = (TaskRef){ci, ki, 0};
                }
            }
        }
        ctx->num_dict_tasks = di;
    }
    if (total_pages > 0) {
        ctx->page_tasks = (TaskRef*)malloc(total_pages * sizeof(TaskRef));
        if (!ctx->page_tasks) { halo_np_set_error(ctx, "out of memory"); return ctx; }
        if (total_plain > 0) {
            ctx->plain_task_indices = (size_t*)malloc(total_plain * sizeof(size_t));
            if (!ctx->plain_task_indices) { halo_np_set_error(ctx, "out of memory"); return ctx; }
        }
        if (total_dict_pages > 0) {
            ctx->dict_page_indices = (size_t*)malloc(total_dict_pages * sizeof(size_t));
            if (!ctx->dict_page_indices) { halo_np_set_error(ctx, "out of memory"); return ctx; }
        }
        size_t ti = 0, pi_plain = 0, pi_dict = 0;
        for (size_t ci = 0; ci < ctx->num_columns; ++ci) {
            for (size_t ki = 0; ki < ctx->columns[ci].num_chunks; ++ki) {
                ChunkPlan* ch = &ctx->columns[ci].chunks[ki];
                for (size_t pi = 0; pi < ch->num_pages; ++pi) {
                    ctx->page_tasks[ti] = (TaskRef){ci, ki, pi};
                    if (ch->pages[pi].input.encoding == 0) ctx->plain_task_indices[pi_plain++] = ti;
                    else ctx->dict_page_indices[pi_dict++] = ti;
                    ti++;
                }
            }
        }
        ctx->num_page_tasks = ti;
        ctx->num_plain_tasks = pi_plain;
        ctx->num_dict_page_tasks = pi_dict;
    }
    ctx->status = 0;
    return ctx;
}

int64_t halo_np_num_dict_tasks(void* ptr) {
    ReadContext* ctx = (ReadContext*)ptr;
    return ctx ? (int64_t)ctx->num_dict_tasks : 0;
}

int64_t halo_np_num_page_tasks(void* ptr) {
    ReadContext* ctx = (ReadContext*)ptr;
    return ctx ? (int64_t)ctx->num_page_tasks : 0;
}

int64_t halo_np_num_plain_tasks(void* ptr) {
    ReadContext* ctx = (ReadContext*)ptr;
    return ctx ? (int64_t)ctx->num_plain_tasks : 0;
}

int64_t halo_np_num_dict_page_tasks(void* ptr) {
    ReadContext* ctx = (ReadContext*)ptr;
    return ctx ? (int64_t)ctx->num_dict_page_tasks : 0;
}

int32_t halo_np_page_needs_dict(void* ptr, int64_t task_idx) {
    ReadContext* ctx = (ReadContext*)ptr;
    if (!ctx || task_idx < 0 || (size_t)task_idx >= ctx->num_page_tasks) return 0;
    TaskRef t = ctx->page_tasks[task_idx];
    int enc = ctx->columns[t.col_idx].chunks[t.chunk_idx].pages[t.page_idx].input.encoding;
    return (enc == 2 || enc == 8) ? 1 : 0;
}

int32_t halo_np_status(void* ptr) { return ptr ? ((ReadContext*)ptr)->status : 2; }
const char* halo_np_error(void* ptr) { return ptr ? ((ReadContext*)ptr)->error : "missing result"; }
int64_t halo_np_num_rows(void* ptr) { return ptr ? ((ReadContext*)ptr)->rows : 0; }
int64_t halo_np_num_columns(void* ptr) { return ptr ? (int64_t)((ReadContext*)ptr)->num_columns : 0; }

static ColumnPlan* col_at(void* ptr, int64_t index) {
    ReadContext* ctx = (ReadContext*)ptr;
    if (!ctx || index < 0 || (size_t)index >= ctx->num_columns) return NULL;
    return &ctx->columns[index];
}

const char* halo_np_column_name(void* ptr, int64_t i) { ColumnPlan* c = col_at(ptr, i); return c && c->name ? c->name : ""; }
int32_t halo_np_column_utf8(void* ptr, int64_t i) { ColumnPlan* c = col_at(ptr, i); return c && c->utf8 ? 1 : 0; }
int32_t halo_np_column_has_validity(void* ptr, int64_t i) { ColumnPlan* c = col_at(ptr, i); return c && c->validity ? 1 : 0; }
int32_t halo_np_column_large_offsets(void* ptr, int64_t i) { ColumnPlan* c = col_at(ptr, i); return c && c->use_large_offsets ? 1 : 0; }
int64_t halo_np_column_null_count(void* ptr, int64_t i) { ColumnPlan* c = col_at(ptr, i); return c ? c->null_count : 0; }
uint64_t halo_np_column_values_ptr(void* ptr, int64_t i) { ColumnPlan* c = col_at(ptr, i); return c ? (uint64_t)(uintptr_t)c->values : 0; }
uint64_t halo_np_column_offsets_ptr(void* ptr, int64_t i) { ColumnPlan* c = col_at(ptr, i); return c ? (uint64_t)(uintptr_t)c->offsets : 0; }
uint64_t halo_np_column_validity_ptr(void* ptr, int64_t i) { ColumnPlan* c = col_at(ptr, i); return c ? (uint64_t)(uintptr_t)c->validity : 0; }
int64_t halo_np_column_values_size(void* ptr, int64_t i) { ColumnPlan* c = col_at(ptr, i); return c ? (int64_t)c->value_bytes : 0; }
int64_t halo_np_column_offsets_size(void* ptr, int64_t i) { ColumnPlan* c = col_at(ptr, i); return c ? (int64_t)c->offsets_size : 0; }
int64_t halo_np_column_validity_size(void* ptr, int64_t i) { ColumnPlan* c = col_at(ptr, i); return c ? (int64_t)c->validity_size : 0; }
int64_t halo_np_column_num_chunks(void* ptr, int64_t i) { ColumnPlan* c = col_at(ptr, i); return c ? (int64_t)c->total_pages : 0; }

int32_t halo_np_column_chunk_info(
    void* ptr,
    int64_t col_i,
    int64_t chunk_i,
    int64_t* out_rows,
    int64_t* out_nulls,
    uint64_t* out_vals_ptr,
    int64_t* out_vals_sz,
    uint64_t* out_offs_ptr,
    int64_t* out_offs_sz,
    uint64_t* out_val_ptr,
    int64_t* out_val_sz
) {
    ColumnPlan* col = col_at(ptr, col_i);
    if (!col || chunk_i < 0 || (size_t)chunk_i >= col->total_pages) return -1;
    size_t rem = (size_t)chunk_i;
    const PagePlan* pg = NULL;
    for (size_t ki = 0; ki < col->num_chunks; ++ki) {
        ChunkPlan* ch = &col->chunks[ki];
        if (rem < ch->num_pages) {
            pg = &ch->pages[rem];
            break;
        }
        rem -= ch->num_pages;
    }
    if (!pg || !pg->chunk_offsets) return -1;
    *out_rows = (int64_t)pg->defs_len;
    *out_nulls = (int64_t)pg->nulls;
    *out_vals_ptr = (uint64_t)(uintptr_t)pg->chunk_values;
    *out_vals_sz = (int64_t)pg->chunk_values_len;
    *out_offs_ptr = (uint64_t)(uintptr_t)pg->chunk_offsets;
    *out_offs_sz = (int64_t)pg->chunk_offsets_size;
    *out_val_ptr = (uint64_t)(uintptr_t)pg->chunk_validity;
    *out_val_sz = (int64_t)pg->chunk_validity_size;
    return 0;
}
