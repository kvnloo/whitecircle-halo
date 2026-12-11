/* Pure header-free C11 page-parallel Parquet BYTE_ARRAY reader.
 * Zero C++ STL, zero <pthread.h> for ~120 ms cold GCC compile.
 * Thread parallelism is driven by Python ThreadPoolExecutor releasing the GIL via ctypes.CDLL.
 * Supports flat optional/required BYTE_ARRAY columns (PLAIN, PLAIN_DICTIONARY, RLE_DICTIONARY),
 * uncompressed and Snappy compression, data page v1 and v2, with checked row accounting and
 * race-free post-fill Arrow validity bitmap assembly.
 */

#if defined(__linux__)
#define _GNU_SOURCE
#endif
#include <fcntl.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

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

static void free_col_values(uint8_t* ptr, size_t nbytes, bool mmapped) {
    if (!ptr) return;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (mmapped) {
        munmap(ptr, nbytes);
        return;
    }
#endif
    (void)nbytes;
    (void)mmapped;
    free(ptr);
}

static inline uint32_t load_u32le(const uint8_t* p) {
    uint32_t v;
    memcpy(&v, p, 4);
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    v = __builtin_bswap32(v);
#endif
    return v;
}

static inline bool read_varint64(const uint8_t** pp, const uint8_t* end, uint64_t* out) {
    const uint8_t* p = *pp;
    uint64_t value = 0;
    unsigned shift = 0;
    while (p < end && shift <= 63) {
        uint8_t c = *p++;
        value |= (uint64_t)(c & 0x7fU) << shift;
        if ((c & 0x80U) == 0) {
            *pp = p;
            *out = value;
            return true;
        }
        shift += 7;
    }
    return false;
}

/* -------------------------------------------------------------------------
 * Snappy block decompressor (public wire format)
 * ------------------------------------------------------------------------- */

static inline void copy16(uint8_t* dstp, const uint8_t* srcp) {
    memcpy(dstp, srcp, 16);
}

static inline void copy_nonoverlap(uint8_t* dstp, const uint8_t* srcp, uint64_t n) {
    while (n >= 32) {
        copy16(dstp, srcp);
        copy16(dstp + 16, srcp + 16);
        dstp += 32;
        srcp += 32;
        n -= 32;
    }
    if (n >= 16) {
        copy16(dstp, srcp);
        dstp += 16;
        srcp += 16;
        n -= 16;
    }
    if (n) memcpy(dstp, srcp, (size_t)n);
}

static bool snappy_decompress(const uint8_t* src, size_t src_len, uint8_t* dst, size_t dst_len) {
    const uint8_t* ip = src;
    const uint8_t* const iend = src + src_len;
    uint64_t expected = 0;
    if (!read_varint64(&ip, iend, &expected) || expected != dst_len) return false;
    uint8_t* op = dst;
    uint8_t* const oend = dst + dst_len;
    while (ip < iend) {
        uint8_t tag = *ip++;
        uint32_t kind = tag & 3U;
        if (kind == 0) {
            uint32_t len_code = tag >> 2;
            uint64_t len = 0;
            if (len_code < 60) {
                len = (uint64_t)len_code + 1;
            } else {
                uint32_t nbytes = len_code - 59;
                if ((size_t)(iend - ip) < nbytes) return false;
                uint32_t encoded = 0;
                for (uint32_t j = 0; j < nbytes; ++j) encoded |= (uint32_t)(*ip++) << (8U * j);
                len = (uint64_t)encoded + 1;
            }
            if (len > (uint64_t)(iend - ip) || len > (uint64_t)(oend - op)) return false;
            if (len <= 64 && (uint64_t)(iend - ip) >= 64 && (uint64_t)(oend - op) >= 64) {
                uint64_t chunks = (len + 15U) >> 4;
                for (uint64_t j = 0; j < chunks; ++j) copy16(op + j * 16U, ip + j * 16U);
            } else {
                memcpy(op, ip, (size_t)len);
            }
            ip += len;
            op += len;
            continue;
        }
        uint64_t len = 0;
        uint64_t offset = 0;
        if (kind == 1) {
            if (ip >= iend) return false;
            len = ((tag >> 2) & 7U) + 4U;
            offset = ((uint64_t)(tag & 0xe0U) << 3) | *ip++;
        } else if (kind == 2) {
            if ((size_t)(iend - ip) < 2) return false;
            len = (tag >> 2) + 1U;
            offset = (uint64_t)ip[0] | ((uint64_t)ip[1] << 8);
            ip += 2;
        } else {
            if ((size_t)(iend - ip) < 4) return false;
            len = (tag >> 2) + 1U;
            offset = load_u32le(ip);
            ip += 4;
        }
        if (offset == 0 || offset > (uint64_t)(op - dst) || len > (uint64_t)(oend - op)) return false;
        const uint8_t* copy_src = op - offset;
        if (offset >= 16 && len <= 64 && (uint64_t)(oend - op) >= 64) {
            uint64_t chunks = (len + 15U) >> 4;
            for (uint64_t j = 0; j < chunks; ++j) copy16(op + j * 16U, copy_src + j * 16U);
        } else if (offset >= len) {
            copy_nonoverlap(op, copy_src, len);
        } else {
            for (uint64_t j = 0; j < len; ++j) op[j] = copy_src[j];
        }
        op += len;
    }
    return op == oend;
}

/* -------------------------------------------------------------------------
 * RLE / bit-packed hybrid decoder
 * ------------------------------------------------------------------------- */

static bool decode_rle_values(const uint8_t** pp, const uint8_t* end, uint32_t bit_width, size_t count, uint32_t* out) {
    const uint8_t* p = *pp;
    uint32_t byte_width = (bit_width + 7U) / 8U;
    uint64_t mask = (bit_width == 32) ? UINT64_MAX : ((UINT64_C(1) << bit_width) - 1U);
    size_t produced = 0;
    while (produced < count) {
        uint64_t header = 0;
        if (!read_varint64(&p, end, &header)) return false;
        if ((header & 1U) == 0) {
            uint64_t run_len64 = header >> 1;
            if (run_len64 == 0 || run_len64 > (uint64_t)(count - produced) || (size_t)(end - p) < byte_width) {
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
            if (groups64 == 0 || groups64 > (uint64_t)max_groups || groups64 > (uint64_t)(SIZE_MAX / 8U)) {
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
                size_t take = available < 8 ? available : 8;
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
    if (!read_varint64(&r->p, r->end, v)) { r->ok = false; return false; }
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

/* -------------------------------------------------------------------------
 * Parquet plan and page decoding structures
 * ------------------------------------------------------------------------- */

typedef struct {
    int type;
    int encoding;
    int64_t file_offset;
    size_t header_size;
    size_t compressed_size;
    size_t uncompressed_size;
    int32_t num_values;
    int32_t num_rows;
    int32_t num_nulls;
    int32_t def_bytes;
    bool compressed;
} PageInput;

typedef struct {
    uint8_t* owned;
    const uint8_t* data;
    size_t size;
} PageDecoded;

typedef struct {
    uint32_t pos;
    uint32_t len;
} StringRef;

typedef struct {
    PageInput input;
    PageDecoded decoded;
    uint8_t* defs;
    size_t defs_len;
    uint32_t* indices;
    size_t indices_len;
    StringRef* refs;
    size_t refs_len;
    int64_t row_begin;
    int64_t data_begin;
    uint32_t nulls;
    bool scan_ok;
} PagePlan;

typedef struct {
    int64_t rows;
    bool has_dictionary;
    PageInput dictionary_input;
    PageDecoded dictionary;
    StringRef* dictionary_refs;
    size_t dictionary_refs_len;
    PagePlan* pages;
    size_t num_pages;
} ChunkPlan;

typedef struct {
    char* name;
    bool utf8;
    bool optional;
    int codec;
    int64_t rows;
    ChunkPlan* chunks;
    size_t num_chunks;
    uint8_t* values;
    bool values_mmapped;
    uint8_t* offsets;
    size_t offsets_size;
    uint8_t* validity;
    size_t validity_size;
    uint64_t value_bytes;
    int64_t null_count;
    bool use_large_offsets;
} ColumnPlan;

typedef struct {
    size_t col_idx;
    size_t chunk_idx;
    size_t page_idx;
} TaskRef;

typedef struct {
    int status;
    char error[256];
    int fd;
    void* mapping;
    size_t file_size;
    int64_t rows;
    ColumnPlan* columns;
    size_t num_columns;
    TaskRef* dict_tasks;
    size_t num_dict_tasks;
    TaskRef* page_tasks;
    size_t num_page_tasks;
} ReadContext;

static void set_error(ReadContext* ctx, const char* msg) {
    if (ctx->error[0] == '\0') {
        size_t n = strlen(msg);
        if (n >= sizeof(ctx->error)) n = sizeof(ctx->error) - 1;
        memcpy(ctx->error, msg, n);
        ctx->error[n] = '\0';
    }
}

static inline void write_offset(uint8_t* base, int64_t row, int64_t value, bool wide) {
    if (wide) {
        int64_t v = value;
        memcpy(base + (size_t)row * 8, &v, 8);
    } else {
        int32_t v = (int32_t)value;
        memcpy(base + (size_t)row * 4, &v, 4);
    }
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
        strncpy(errbuf, "missing column offsets", errcap - 1);
        return false;
    }

    if (*out_has_dict) {
        if (dict_off < 0 || (uint64_t)dict_off >= fsize) {
            strncpy(errbuf, "malformed dictionary page header", errcap - 1);
            return false;
        }
        CompactReader r = {fdata + dict_off, fdata + fsize, true};
        TValue h = cr_struct(&r, 0);
        if (!r.ok || h.kind != TV_STRUCT) {
            tv_free(&h);
            strncpy(errbuf, "malformed dictionary page header", errcap - 1);
            return false;
        }
        size_t hlen = (size_t)(r.p - (fdata + dict_off));
        memset(out_dict, 0, sizeof(*out_dict));
        int64_t dict_uncomp = tv_i64(&h, 2, -1);
        int64_t dict_comp = tv_i64(&h, 3, -1);
        size_t dict_rem = fsize - (size_t)dict_off - hlen;
        if (dict_uncomp <= 0 || dict_comp <= 0 || (uint64_t)dict_comp > (uint64_t)dict_rem) {
            tv_free(&h);
            strncpy(errbuf, "malformed dictionary page bounds", errcap - 1);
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
            strncpy(errbuf, "unsupported dictionary page layout", errcap - 1);
            return false;
        }
        int64_t dict_nvals = tv_i64(dh, 1, -1);
        out_dict->encoding = (int)tv_i64(dh, 2, -1);
        tv_free(&h);
        if (dict_nvals < 0 || dict_nvals > INT32_MAX || out_dict->encoding != 0) {
            strncpy(errbuf, "dictionary page is not PLAIN or has invalid count", errcap - 1);
            return false;
        }
        out_dict->num_values = (int32_t)dict_nvals;
    }

    size_t cap = 64, np = 0;
    PageInput* pages = (PageInput*)malloc(cap * sizeof(PageInput));
    if (!pages) { strncpy(errbuf, "out of memory", errcap - 1); return false; }

    int64_t offset = data_off0;
    int64_t values_seen = 0;
    while (values_seen < num_values) {
        if (offset < 0 || (uint64_t)offset >= fsize) {
            free(pages);
            strncpy(errbuf, "malformed data page header", errcap - 1);
            return false;
        }
        CompactReader r = {fdata + offset, fdata + fsize, true};
        TValue h = cr_struct(&r, 0);
        if (!r.ok || h.kind != TV_STRUCT) {
            tv_free(&h);
            free(pages);
            strncpy(errbuf, "malformed data page header", errcap - 1);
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
            strncpy(errbuf, "malformed page bounds", errcap - 1);
            return false;
        }
        pi.uncompressed_size = (size_t)uncomp_i64;
        pi.compressed_size = (size_t)comp_i64;
        if (pi.type == 0) {
            const TValue* dh = tv_field(&h, 5);
            if (!dh) { tv_free(&h); free(pages); strncpy(errbuf, "missing v1 page header", errcap - 1); return false; }
            int64_t nvals = tv_i64(dh, 1, -1);
            if (nvals <= 0 || nvals > INT32_MAX) {
                tv_free(&h); free(pages); strncpy(errbuf, "invalid page row count", errcap - 1); return false;
            }
            pi.num_values = (int32_t)nvals;
            pi.encoding = (int)tv_i64(dh, 2, -1);
            pi.num_rows = pi.num_values;
            pi.compressed = true;
        } else if (pi.type == 3) {
            const TValue* dh = tv_field(&h, 8);
            if (!dh) { tv_free(&h); free(pages); strncpy(errbuf, "missing v2 page header", errcap - 1); return false; }
            int64_t nvals = tv_i64(dh, 1, -1);
            int64_t nnulls = tv_i64(dh, 2, 0);
            int64_t nrows = tv_i64(dh, 3, nvals);
            int64_t def_b = tv_i64(dh, 5, 0);
            if (nvals <= 0 || nvals > INT32_MAX || nrows < 0 || nrows > INT32_MAX ||
                nnulls < 0 || nnulls > INT32_MAX || def_b < 0 || def_b > uncomp_i64 || def_b > INT32_MAX) {
                tv_free(&h); free(pages); strncpy(errbuf, "invalid v2 page header", errcap - 1); return false;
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
            strncpy(errbuf, "unsupported non-data page inside column chunk", errcap - 1);
            return false;
        }
        tv_free(&h);
        if (pi.num_values <= 0 || pi.num_rows < 0) {
            free(pages);
            strncpy(errbuf, "invalid page row count", errcap - 1);
            return false;
        }
        if (np == cap) {
            cap *= 2;
            PageInput* npages = (PageInput*)realloc(pages, cap * sizeof(PageInput));
            if (!npages) { free(pages); strncpy(errbuf, "out of memory", errcap - 1); return false; }
            pages = npages;
        }
        pages[np++] = pi;
        values_seen += pi.num_values;
        offset += (int64_t)(pi.header_size + pi.compressed_size);
    }
    if (values_seen != num_values) {
        free(pages);
        strncpy(errbuf, "page row accounting mismatch", errcap - 1);
        return false;
    }
    *out_pages = pages;
    *out_num_pages = np;
    return true;
}

static bool inflate_page(const uint8_t* fdata, size_t fsize, const PageInput* input, int codec, PageDecoded* out) {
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
        return encoded_size >= level_prefix;
    }
    if (codec != 1 || encoded_size < level_prefix) return false;
    uint8_t* buf = (uint8_t*)malloc(payload_uncompressed + level_prefix);
    if (!buf) return false;
    if (level_prefix != 0) memcpy(buf, encoded, level_prefix);
    if (!snappy_decompress(encoded + level_prefix, encoded_size - level_prefix, buf + level_prefix, payload_uncompressed)) {
        free(buf);
        return false;
    }
    free(out->owned);
    out->owned = buf;
    out->data = buf;
    out->size = payload_uncompressed + level_prefix;
    return true;
}

static bool scan_plain_refs(const uint8_t* data, size_t size, size_t start, size_t count, StringRef** out_refs, uint64_t* out_bytes) {
    StringRef* refs = count > 0 ? (StringRef*)malloc(count * sizeof(StringRef)) : NULL;
    if (count > 0 && !refs) return false;
    uint64_t bytes = 0;
    size_t pos = start;
    for (size_t i = 0; i < count; ++i) {
        if (pos + 4 > size) { free(refs); return false; }
        uint32_t len = load_u32le(data + pos);
        pos += 4;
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

static bool scan_data_page(const ColumnPlan* col, const ChunkPlan* chunk, PagePlan* page) {
    const PageInput* in = &page->input;
    const uint8_t* data = page->decoded.data;
    size_t size = page->decoded.size;
    size_t rows = (size_t)in->num_rows;
    size_t value_start = 0;
    page->defs = rows > 0 ? (uint8_t*)malloc(rows) : NULL;
    if (rows > 0 && !page->defs) return false;
    if (rows > 0) memset(page->defs, 1, rows);
    page->defs_len = rows;
    page->nulls = 0;

    if (col->optional) {
        const uint8_t* lp = NULL;
        const uint8_t* lend = NULL;
        if (in->type == 0) {
            if (size < 4) return false;
            uint32_t level_len = load_u32le(data);
            if ((size_t)level_len > size - 4) return false;
            lp = data + 4;
            lend = lp + level_len;
            value_start = 4 + (size_t)level_len;
        } else {
            if (in->def_bytes < 0 || (size_t)in->def_bytes > size) return false;
            lp = data;
            lend = data + in->def_bytes;
            value_start = (size_t)in->def_bytes;
        }
        uint32_t* wide = rows > 0 ? (uint32_t*)malloc(rows * sizeof(uint32_t)) : NULL;
        if (rows > 0 && !wide) return false;
        bool ok = decode_rle_values(&lp, lend, 1, rows, wide);
        if (ok) {
            for (size_t i = 0; i < rows; ++i) page->defs[i] = (uint8_t)wide[i];
        }
        free(wide);
        if (!ok) return false;
    }

    size_t valid_count = 0;
    for (size_t i = 0; i < rows; ++i) {
        if (page->defs[i] != 0) valid_count += 1;
        else page->nulls += 1;
    }

    if (in->encoding == 0) {
        StringRef* compact = NULL;
        uint64_t ignored = 0;
        if (!scan_plain_refs(data, size, value_start, valid_count, &compact, &ignored)) return false;
        page->refs = rows > 0 ? (StringRef*)calloc(rows, sizeof(StringRef)) : NULL;
        if (rows > 0 && !page->refs) { free(compact); return false; }
        page->refs_len = rows;
        size_t at = 0;
        uint64_t bytes = 0;
        for (size_t i = 0; i < rows; ++i) {
            if (page->defs[i] == 0) continue;
            page->refs[i] = compact[at++];
            bytes += page->refs[i].len;
        }
        free(compact);
        page->data_begin = (int64_t)bytes;
        page->scan_ok = true;
        return true;
    }

    if (in->encoding == 2 || in->encoding == 8) {
        if (chunk->dictionary_refs_len == 0 || value_start >= size) return false;
        uint32_t bit_width = data[value_start];
        const uint8_t* p = data + value_start + 1;
        uint32_t* compact = valid_count > 0 ? (uint32_t*)malloc(valid_count * sizeof(uint32_t)) : NULL;
        if (valid_count > 0 && !compact) return false;
        bool ok = true;
        if (bit_width == 0) {
            if (valid_count > 0) memset(compact, 0, valid_count * sizeof(uint32_t));
        } else if (bit_width > 32 || !decode_rle_values(&p, data + size, bit_width, valid_count, compact)) {
            ok = false;
        }
        if (!ok) { free(compact); return false; }
        page->indices = rows > 0 ? (uint32_t*)malloc(rows * sizeof(uint32_t)) : NULL;
        if (rows > 0 && !page->indices) { free(compact); return false; }
        page->indices_len = rows;
        size_t at = 0;
        uint64_t bytes = 0;
        for (size_t i = 0; i < rows; ++i) {
            if (page->defs[i] == 0) {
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

/* -------------------------------------------------------------------------
 * Exported C ABI (phased so Python ThreadPoolExecutor drives parallelism!)
 * ------------------------------------------------------------------------- */

void halo_np_free(void* ptr) {
    ReadContext* ctx = (ReadContext*)ptr;
    if (!ctx) return;
    if (ctx->columns) {
        for (size_t ci = 0; ci < ctx->num_columns; ++ci) {
            ColumnPlan* col = &ctx->columns[ci];
            free(col->name);
            free_col_values(col->values, (size_t)col->value_bytes, col->values_mmapped);
            free(col->offsets);
            free(col->validity);
            if (col->chunks) {
                for (size_t ki = 0; ki < col->num_chunks; ++ki) {
                    ChunkPlan* ch = &col->chunks[ki];
                    free(ch->dictionary.owned);
                    free(ch->dictionary_refs);
                    if (ch->pages) {
                        for (size_t pi = 0; pi < ch->num_pages; ++pi) {
                            free(ch->pages[pi].decoded.owned);
                            free(ch->pages[pi].defs);
                            free(ch->pages[pi].indices);
                            free(ch->pages[pi].refs);
                        }
                        free(ch->pages);
                    }
                }
                free(col->chunks);
            }
        }
        free(ctx->columns);
    }
    free(ctx->dict_tasks);
    free(ctx->page_tasks);
    if (ctx->mapping && ctx->mapping != MAP_FAILED) munmap(ctx->mapping, ctx->file_size);
    if (ctx->fd >= 0) close(ctx->fd);
    free(ctx);
}

void* halo_np_open_plan(const char* path, const char* columns_csv) {
    ReadContext* ctx = (ReadContext*)calloc(1, sizeof(ReadContext));
    if (!ctx) return NULL;
    ctx->status = 1;
    ctx->fd = open(path, O_RDONLY);
    if (ctx->fd < 0) { set_error(ctx, "cannot read file"); return ctx; }
    off_t end = lseek(ctx->fd, 0, SEEK_END);
    if (end < 0) { set_error(ctx, "cannot stat file"); return ctx; }
    ctx->file_size = (size_t)end;
    if (ctx->file_size < 12) { set_error(ctx, "not a Parquet file"); return ctx; }
    ctx->mapping = mmap(NULL, ctx->file_size, PROT_READ, MAP_PRIVATE, ctx->fd, 0);
    if (ctx->mapping == MAP_FAILED) { ctx->mapping = NULL; set_error(ctx, "mmap failed"); return ctx; }

    const uint8_t* fdata = (const uint8_t*)ctx->mapping;
    size_t fsize = ctx->file_size;
    if (memcmp(fdata, "PAR1", 4) != 0 || memcmp(fdata + fsize - 4, "PAR1", 4) != 0) {
        set_error(ctx, "not a Parquet file");
        return ctx;
    }
    uint32_t footer_len = load_u32le(fdata + fsize - 8);
    if ((uint64_t)footer_len + 12ULL > fsize) { set_error(ctx, "malformed footer"); return ctx; }
    size_t footer_off = fsize - 8 - footer_len;
    CompactReader fr = {fdata + footer_off, fdata + footer_off + footer_len, true};
    TValue meta = cr_struct(&fr, 0);
    if (!fr.ok || meta.kind != TV_STRUCT) { tv_free(&meta); set_error(ctx, "malformed thrift footer"); return ctx; }

    const TValue* schema_list = tv_field(&meta, 2);
    const TValue* rg_list = tv_field(&meta, 4);
    if (!schema_list || schema_list->kind != TV_LIST || schema_list->list_len < 2 ||
        !rg_list || rg_list->kind != TV_LIST) {
        tv_free(&meta);
        set_error(ctx, "unsupported empty/nested schema");
        return ctx;
    }
    int64_t nchildren = tv_i64(&schema_list->list[0], 5, 0);
    if (nchildren <= 0 || nchildren + 1 != (int64_t)schema_list->list_len) {
        tv_free(&meta);
        set_error(ctx, "nested schema unsupported");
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
        if (!want_ptr || !want_len) { free(want_ptr); free(want_len); tv_free(&meta); set_error(ctx, "out of memory"); return ctx; }
        for (size_t i = 0; i < nwant; ++i) {
            want_ptr[i] = tv_str(&schema_list->list[i + 1], 4, &want_len[i]);
        }
    } else {
        size_t cnt = 1;
        for (const char* p = columns_csv; *p; ++p) if (*p == ',') cnt += 1;
        want_ptr = (const char**)malloc(cnt * sizeof(char*));
        want_len = (size_t*)malloc(cnt * sizeof(size_t));
        if (!want_ptr || !want_len) { free(want_ptr); free(want_len); tv_free(&meta); set_error(ctx, "out of memory"); return ctx; }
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
    if (!ctx->columns) { free(want_ptr); free(want_len); tv_free(&meta); set_error(ctx, "out of memory"); return ctx; }

    size_t total_dict = 0, total_pages = 0;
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
        if (schema_idx < 0) { free(want_ptr); free(want_len); tv_free(&meta); set_error(ctx, "selected column missing"); return ctx; }

        const TValue* schema = &schema_list->list[schema_idx];
        ColumnPlan* col = &ctx->columns[wi];
        col->name = (char*)malloc(want_len[wi] + 1);
        if (!col->name) { free(want_ptr); free(want_len); tv_free(&meta); set_error(ctx, "out of memory"); return ctx; }
        memcpy(col->name, want_ptr[wi], want_len[wi]);
        col->name[want_len[wi]] = '\0';
        col->utf8 = is_utf8_schema(schema);
        int64_t physical = tv_i64(schema, 1, -1);
        int64_t repetition = tv_i64(schema, 3, -1);
        col->optional = (repetition == 1);
        if (physical != 6 || repetition < 0 || repetition > 1 || tv_i64(schema, 5, 0) != 0) {
            free(want_ptr); free(want_len); tv_free(&meta);
            set_error(ctx, "only flat BYTE_ARRAY columns are supported");
            return ctx;
        }

        col->num_chunks = rg_list->list_len;
        col->chunks = col->num_chunks > 0 ? (ChunkPlan*)calloc(col->num_chunks, sizeof(ChunkPlan)) : NULL;
        if (col->num_chunks > 0 && !col->chunks) {
            free(want_ptr); free(want_len); tv_free(&meta);
            set_error(ctx, "out of memory");
            return ctx;
        }

        for (size_t rgi = 0; rgi < rg_list->list_len; ++rgi) {
            const TValue* rg = &rg_list->list[rgi];
            const TValue* chunks = tv_field(rg, 1);
            if (!chunks || chunks->kind != TV_LIST || (size_t)(schema_idx - 1) >= chunks->list_len) {
                free(want_ptr); free(want_len); tv_free(&meta);
                set_error(ctx, "row group column mismatch");
                return ctx;
            }
            const TValue* cmeta = tv_field(&chunks->list[schema_idx - 1], 3);
            if (!cmeta) { free(want_ptr); free(want_len); tv_free(&meta); set_error(ctx, "missing column metadata"); return ctx; }
            int codec = (int)tv_i64(cmeta, 4, -1);
            if (codec != 0 && codec != 1) { free(want_ptr); free(want_len); tv_free(&meta); set_error(ctx, "unsupported compression codec"); return ctx; }
            if (rgi == 0) col->codec = codec;
            else if (col->codec != codec) { free(want_ptr); free(want_len); tv_free(&meta); set_error(ctx, "mixed codecs unsupported"); return ctx; }

            const TValue* path_list = tv_field(cmeta, 3);
            if (!path_list || path_list->kind != TV_LIST || path_list->list_len != 1 ||
                path_list->list[0].kind != TV_BYTES || path_list->list[0].bytes_len != want_len[wi] ||
                memcmp(path_list->list[0].bytes, want_ptr[wi], want_len[wi]) != 0) {
                free(want_ptr); free(want_len); tv_free(&meta);
                set_error(ctx, "nested or mismatched column path");
                return ctx;
            }

            ChunkPlan* ch = &col->chunks[rgi];
            ch->rows = tv_i64(rg, 3, tv_i64(cmeta, 5, 0));
            if (ch->rows < 0 || col->rows > INT64_MAX - ch->rows) {
                free(want_ptr); free(want_len); tv_free(&meta);
                set_error(ctx, "invalid row group row count");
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
                set_error(ctx, "out of memory");
                return ctx;
            }
            ch->num_pages = n_inputs;
            for (size_t pi = 0; pi < n_inputs; ++pi) {
                if (inputs[pi].encoding != 0 && inputs[pi].encoding != 2 && inputs[pi].encoding != 8) {
                    free(inputs); free(want_ptr); free(want_len); tv_free(&meta);
                    set_error(ctx, "unsupported page encoding");
                    return ctx;
                }
                ch->pages[pi].input = inputs[pi];
            }
            free(inputs);
            col->rows += ch->rows;
            if (ch->has_dictionary) total_dict += 1;
            total_pages += n_inputs;
        }
        if (col->rows != ctx->rows) {
            free(want_ptr); free(want_len); tv_free(&meta);
            set_error(ctx, "column row count mismatch");
            return ctx;
        }
    }

    free(want_ptr);
    free(want_len);
    tv_free(&meta);

    if (total_dict > 0) {
        ctx->dict_tasks = (TaskRef*)malloc(total_dict * sizeof(TaskRef));
        if (!ctx->dict_tasks) { set_error(ctx, "out of memory"); return ctx; }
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
        if (!ctx->page_tasks) { set_error(ctx, "out of memory"); return ctx; }
        size_t ti = 0;
        for (size_t ci = 0; ci < ctx->num_columns; ++ci) {
            for (size_t ki = 0; ki < ctx->columns[ci].num_chunks; ++ki) {
                for (size_t pi = 0; pi < ctx->columns[ci].chunks[ki].num_pages; ++pi) {
                    ctx->page_tasks[ti++] = (TaskRef){ci, ki, pi};
                }
            }
        }
        ctx->num_page_tasks = ti;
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

int32_t halo_np_run_dict_range(void* ptr, int64_t start, int64_t end) {
    ReadContext* ctx = (ReadContext*)ptr;
    if (!ctx) return -1;
    const uint8_t* fdata = (const uint8_t*)ctx->mapping;
    for (int64_t i = start; i < end; ++i) {
        TaskRef t = ctx->dict_tasks[i];
        ColumnPlan* col = &ctx->columns[t.col_idx];
        ChunkPlan* ch = &col->chunks[t.chunk_idx];
        if (!inflate_page(fdata, ctx->file_size, &ch->dictionary_input, col->codec, &ch->dictionary)) {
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
    const uint8_t* fdata = (const uint8_t*)ctx->mapping;
    for (int64_t i = start; i < end; ++i) {
        TaskRef t = ctx->page_tasks[i];
        ColumnPlan* col = &ctx->columns[t.col_idx];
        ChunkPlan* ch = &col->chunks[t.chunk_idx];
        PagePlan* pg = &ch->pages[t.page_idx];
        if (!inflate_page(fdata, ctx->file_size, &pg->input, col->codec, &pg->decoded) ||
            !scan_data_page(col, ch, pg)) {
            return -1;
        }
    }
    return 0;
}

int32_t halo_np_alloc_output(void* ptr) {
    ReadContext* ctx = (ReadContext*)ptr;
    if (!ctx || ctx->rows < 0) {
        if (ctx) { ctx->status = 1; set_error(ctx, "negative row count"); }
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
                if (pg->input.num_rows < 0 || page_rows != pg->input.num_rows || pg->data_begin < 0 ||
                    chunk_rows > INT64_MAX - page_rows || row_cursor > INT64_MAX - page_rows) {
                    ctx->status = 1;
                    set_error(ctx, "page row count mismatch or overflow");
                    return -1;
                }
                uint64_t page_bytes = (uint64_t)pg->data_begin;
                if (byte_cursor > UINT64_MAX - page_bytes) {
                    ctx->status = 1;
                    set_error(ctx, "column byte size overflow");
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
                set_error(ctx, "row group page row count mismatch");
                return -1;
            }
        }
        if (row_cursor != col->rows || row_cursor != ctx->rows ||
            (uint64_t)col->rows >= (SIZE_MAX / 8) - 1 || byte_cursor > (uint64_t)INT64_MAX) {
            ctx->status = 1;
            set_error(ctx, "decoded column row count mismatch or overflow");
            return -1;
        }
        col->value_bytes = byte_cursor;
        col->null_count = nulls;
        col->use_large_offsets = (byte_cursor > (uint64_t)INT32_MAX) || (col->rows > INT32_MAX);
        if (byte_cursor > 0) {
            col->values = alloc_col_values((size_t)byte_cursor, &col->values_mmapped);
            if (!col->values) { ctx->status = 2; set_error(ctx, "out of memory"); return -1; }
        }
        col->offsets_size = (size_t)(col->rows + 1) * (col->use_large_offsets ? 8 : 4);
        col->offsets = (uint8_t*)malloc(col->offsets_size);
        if (!col->offsets) { ctx->status = 2; set_error(ctx, "out of memory"); return -1; }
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
            if (pg->defs[r] == 0) continue;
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
            if (len != 0) memcpy(values + cursor, src, len);
            cursor += len;
        }
    }
}

void halo_np_finalize(void* ptr) {
    ReadContext* ctx = (ReadContext*)ptr;
    if (!ctx) return;
    for (size_t ci = 0; ci < ctx->num_columns; ++ci) {
        ColumnPlan* col = &ctx->columns[ci];
        if (col->optional && col->rows > 0) {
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
                            if (defs[r] != 0) col->validity[row >> 3] |= (uint8_t)(1U << (row & 7));
                        }
                    }
                }
            }
        }
        write_offset(col->offsets, col->rows, (int64_t)col->value_bytes, col->use_large_offsets);
    }
    /* Release intermediate page buffers now that contiguous Arrow buffers are filled. */
    for (size_t ci = 0; ci < ctx->num_columns; ++ci) {
        ColumnPlan* col = &ctx->columns[ci];
        for (size_t ki = 0; ki < col->num_chunks; ++ki) {
            ChunkPlan* ch = &col->chunks[ki];
            free(ch->dictionary.owned); ch->dictionary.owned = NULL;
            free(ch->dictionary_refs); ch->dictionary_refs = NULL; ch->dictionary_refs_len = 0;
            for (size_t pi = 0; pi < ch->num_pages; ++pi) {
                free(ch->pages[pi].decoded.owned); ch->pages[pi].decoded.owned = NULL;
                free(ch->pages[pi].defs); ch->pages[pi].defs = NULL; ch->pages[pi].defs_len = 0;
                free(ch->pages[pi].indices); ch->pages[pi].indices = NULL; ch->pages[pi].indices_len = 0;
                free(ch->pages[pi].refs); ch->pages[pi].refs = NULL; ch->pages[pi].refs_len = 0;
            }
        }
    }
    ctx->status = 0;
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
