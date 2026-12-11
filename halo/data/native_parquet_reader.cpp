// Clean-room parallel Parquet BYTE_ARRAY reader: Thrift Compact metadata parsing,
// Snappy page decompression, PLAIN/RLE-dictionary decoding, and contiguous Arrow buffers.

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#if !defined(HALO_NP_TU) || HALO_NP_TU == 1
#include <thread>
#endif
#include <utility>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#if defined(__GNUC__) || defined(__clang__)
#define HALO_NP_INTERNAL __attribute__((visibility("hidden")))
#else
#define HALO_NP_INTERNAL
#endif

namespace halo_np {

inline uint32_t load_u32le(const uint8_t* p) noexcept {
    uint32_t v;
    std::memcpy(&v, p, 4);
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    v = __builtin_bswap32(v);
#endif
    return v;
}

inline bool read_varint64(const uint8_t*& p, const uint8_t* end, uint64_t& out) noexcept {
    uint64_t value = 0;
    unsigned shift = 0;
    while (p < end && shift <= 63) {
        const uint8_t c = *p++;
        value |= static_cast<uint64_t>(c & 0x7fU) << shift;
        if ((c & 0x80U) == 0) {
            out = value;
            return true;
        }
        shift += 7;
    }
    return false;
}

#if !defined(HALO_NP_TU) || HALO_NP_TU == 2
// Snappy block decompressor, implemented directly from the public wire format.
static inline void copy16(uint8_t* dstp, const uint8_t* srcp) noexcept {
    std::memcpy(dstp, srcp, 16);
}

static inline void copy_nonoverlap(uint8_t* dstp, const uint8_t* srcp, uint64_t n) noexcept {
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
    if (n) std::memcpy(dstp, srcp, static_cast<size_t>(n));
}

static bool snappy_decompress(const uint8_t* src, size_t src_len, uint8_t* dst, size_t dst_len) noexcept {
    const uint8_t* ip = src;
    const uint8_t* const iend = src + src_len;
    uint64_t expected = 0;
    if (!read_varint64(ip, iend, expected) || expected != dst_len) return false;
    uint8_t* op = dst;
    uint8_t* const oend = dst + dst_len;
    while (ip < iend) {
        const uint8_t tag = *ip++;
        const uint32_t kind = tag & 3U;
        if (kind == 0) {
            const uint32_t len_code = tag >> 2;
            uint64_t len = 0;
            if (len_code < 60) {
                len = len_code + 1;
            } else {
                const uint32_t nbytes = len_code - 59;
                if (static_cast<size_t>(iend - ip) < nbytes) return false;
                uint32_t encoded = 0;
                for (uint32_t j = 0; j < nbytes; ++j) encoded |= static_cast<uint32_t>(*ip++) << (8U * j);
                len = static_cast<uint64_t>(encoded) + 1;
            }
            if (len > static_cast<uint64_t>(iend - ip) || len > static_cast<uint64_t>(oend - op)) return false;
            if (len <= 64 && static_cast<uint64_t>(iend - ip) >= 64 && static_cast<uint64_t>(oend - op) >= 64) {
                const uint64_t chunks = (len + 15U) >> 4;
                for (uint64_t j = 0; j < chunks; ++j) copy16(op + j * 16U, ip + j * 16U);
            } else {
                std::memcpy(op, ip, len);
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
            offset = (static_cast<uint64_t>(tag & 0xe0U) << 3) | *ip++;
        } else if (kind == 2) {
            if (static_cast<size_t>(iend - ip) < 2) return false;
            len = (tag >> 2) + 1U;
            offset = static_cast<uint64_t>(ip[0]) | (static_cast<uint64_t>(ip[1]) << 8);
            ip += 2;
        } else {
            if (static_cast<size_t>(iend - ip) < 4) return false;
            len = (tag >> 2) + 1U;
            offset = load_u32le(ip);
            ip += 4;
        }
        if (offset == 0 || offset > static_cast<uint64_t>(op - dst) || len > static_cast<uint64_t>(oend - op)) return false;
        const uint8_t* copy_src = op - offset;
        if (offset >= 16 && len <= 64 && static_cast<uint64_t>(oend - op) >= 64) {
            const uint64_t chunks = (len + 15U) >> 4;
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
#endif

#if !defined(HALO_NP_TU) || HALO_NP_TU == 1
// Minimal generic Thrift Compact Protocol reader sufficient for Parquet metadata.
struct TValue {
    enum Kind : uint8_t { NIL, BOOL, I64, BYTES, LIST, STRUCT } kind = NIL;
    bool boolean = false;
    int64_t integer = 0;
    std::string bytes;
    std::vector<TValue> list;
    std::vector<std::pair<int16_t, TValue>> fields;

    const TValue* field(int16_t id) const noexcept {
        for (const auto& item : fields) if (item.first == id) return &item.second;
        return nullptr;
    }
    int64_t get_i64(int16_t id, int64_t fallback = -1) const noexcept {
        const TValue* v = field(id);
        if (v && v->kind == BOOL) return v->boolean ? 1 : 0;
        return (v && v->kind == I64) ? v->integer : fallback;
    }
    std::string get_string(int16_t id) const {
        const TValue* v = field(id);
        return (v && v->kind == BYTES) ? v->bytes : std::string();
    }
};

struct CompactReader {
    const uint8_t* p;
    const uint8_t* end;
    bool ok = true;
    CompactReader(const uint8_t* data, size_t len) : p(data), end(data + len) {}

    bool byte(uint8_t& v) noexcept {
        if (p >= end) { ok = false; return false; }
        v = *p++;
        return true;
    }
    bool varint(uint64_t& v) noexcept {
        if (!read_varint64(p, end, v)) { ok = false; return false; }
        return true;
    }
    bool zigzag(int64_t& v) noexcept {
        uint64_t u = 0;
        if (!varint(u)) return false;
        v = static_cast<int64_t>((u >> 1) ^ (~(u & 1U) + 1U));
        return true;
    }

    TValue value(uint8_t type, int depth = 0) noexcept {
        TValue out;
        if (depth > 32 || !ok) { ok = false; return out; }
        uint8_t b = 0;
        uint64_t n = 0;
        int64_t z = 0;
        switch (type) {
            case 1:
            case 2:
                out.kind = TValue::BOOL; out.boolean = type == 1; return out;
            case 3:
                if (!byte(b)) return out;
                out.kind = TValue::I64; out.integer = static_cast<int8_t>(b); return out;
            case 4:
            case 5:
            case 6:
                if (!zigzag(z)) return out;
                out.kind = TValue::I64; out.integer = z; return out;
            case 7:
                if (end - p < 8) { ok = false; return out; }
                p += 8; out.kind = TValue::I64; return out;
            case 8:
                if (!varint(n) || n > static_cast<uint64_t>(end - p)) { ok = false; return out; }
                out.kind = TValue::BYTES;
                out.bytes.assign(reinterpret_cast<const char*>(p), static_cast<size_t>(n));
                p += n;
                return out;
            case 9:
            case 10: {
                if (!byte(b)) return out;
                uint32_t count = b >> 4;
                const uint8_t elem_type = b & 0x0fU;
                if (count == 15) {
                    uint64_t wide = 0;
                    if (!varint(wide) || wide > 100000000U) { ok = false; return out; }
                    count = static_cast<uint32_t>(wide);
                }
                out.kind = TValue::LIST;
                out.list.reserve(count);
                for (uint32_t i = 0; i < count && ok; ++i) out.list.push_back(value(elem_type, depth + 1));
                return out;
            }
            case 11: {
                if (!byte(b)) return out;
                if (b != 0) {
                    if (!varint(n) || n > 1000000U) { ok = false; return out; }
                    const uint8_t key_type = b >> 4;
                    const uint8_t val_type = b & 0x0fU;
                    for (uint64_t i = 0; i < n && ok; ++i) {
                        (void)value(key_type, depth + 1);
                        (void)value(val_type, depth + 1);
                    }
                }
                out.kind = TValue::LIST;
                return out;
            }
            case 12:
                return struct_value(depth + 1);
            default:
                ok = false; return out;
        }
    }

    TValue struct_value(int depth = 0) noexcept {
        TValue out;
        out.kind = TValue::STRUCT;
        int16_t last_id = 0;
        while (ok) {
            uint8_t header = 0;
            if (!byte(header)) { out.kind = TValue::NIL; return out; }
            const uint8_t type = header & 0x0fU;
            if (type == 0) return out;
            const uint8_t delta = header >> 4;
            int16_t id = 0;
            if (delta != 0) {
                id = static_cast<int16_t>(last_id + delta);
            } else {
                int64_t z = 0;
                if (!zigzag(z) || z < -32768 || z > 32767) { ok = false; out.kind = TValue::NIL; return out; }
                id = static_cast<int16_t>(z);
            }
            last_id = id;
            TValue v = value(type, depth + 1);
            if (!ok) { out.kind = TValue::NIL; return out; }
            out.fields.emplace_back(id, std::move(v));
        }
        out.kind = TValue::NIL;
        return out;
    }
};
#endif

#if !defined(HALO_NP_TU) || HALO_NP_TU == 2
// RLE/bit-packed hybrid decoder. Values are packed little-endian, LSB first.
static bool decode_rle_values(const uint8_t*& p, const uint8_t* end, uint32_t bit_width, size_t count, uint32_t* out) noexcept {
    const uint32_t byte_width = (bit_width + 7U) / 8U;
    const uint64_t mask = bit_width == 32 ? UINT64_MAX : ((uint64_t{1} << bit_width) - 1U);
    size_t produced = 0;
    while (produced < count) {
        uint64_t header = 0;
        if (!read_varint64(p, end, header)) return false;
        if ((header & 1U) == 0) {
            const size_t run_len = static_cast<size_t>(header >> 1);
            if (run_len == 0 || run_len > count - produced || static_cast<size_t>(end - p) < byte_width) return false;
            uint64_t value = 0;
            for (uint32_t j = 0; j < byte_width; ++j) value |= static_cast<uint64_t>(*p++) << (8U * j);
            std::fill_n(out + produced, run_len, static_cast<uint32_t>(value & mask));
            produced += run_len;
        } else {
            const size_t groups = static_cast<size_t>(header >> 1);
            const size_t nvalues = groups * 8U;
            const size_t nbytes = groups * bit_width;
            if (static_cast<size_t>(end - p) < nbytes) return false;
            const uint8_t* bitp = p;
            size_t bitpos = 0;
            for (size_t i = 0; i < nvalues; ++i) {
                const size_t byte_index = bitpos >> 3;
                const uint32_t shift = static_cast<uint32_t>(bitpos & 7U);
                uint64_t raw = 0;
                const size_t available = nbytes - byte_index;
                const size_t take = std::min<size_t>(available, 8);
                std::memcpy(&raw, bitp + byte_index, take);
                if (i < count - produced) out[produced + i] = static_cast<uint32_t>((raw >> shift) & mask);
                bitpos += bit_width;
            }
            p += nbytes;
            produced += std::min(nvalues, count - produced);
        }
    }
    return true;
}
#endif

struct PageInput {
    int type = 0;
    int encoding = 0;
    int64_t file_offset = 0;
    size_t header_size = 0;
    size_t compressed_size = 0;
    size_t uncompressed_size = 0;
    int32_t num_values = 0;
    int32_t num_rows = 0;
    int32_t num_nulls = 0;
    int32_t def_bytes = 0;
    bool compressed = true;
};
struct PageDecoded {
    std::unique_ptr<uint8_t[]> owned;
    const uint8_t* data = nullptr;
    size_t size = 0;
};

struct StringRef { uint32_t pos = 0; uint32_t len = 0; };

struct PagePlan {
    PageInput input;
    PageDecoded decoded;
    std::vector<uint8_t> defs;
    std::vector<uint32_t> indices;
    std::vector<StringRef> refs;
    int64_t row_begin = 0;
    int64_t data_begin = 0;
    uint32_t nulls = 0;
    bool scan_ok = false;
};

struct ChunkPlan {
    int64_t rows = 0;
    bool has_dictionary = false;
    PageInput dictionary_input;
    PageDecoded dictionary;
    std::vector<StringRef> dictionary_refs;
    std::vector<PagePlan> pages;
};

struct ColumnPlan {
    std::string name;
    bool utf8 = false;
    bool optional = false;
    int codec = 0;
    int64_t rows = 0;
    std::vector<ChunkPlan> chunks;
    std::unique_ptr<uint8_t[]> values;
    std::vector<uint8_t> offsets;
    std::vector<uint8_t> validity;
    uint64_t value_bytes = 0;
    uint32_t null_count = 0;
    bool use_large_offsets = false;
    bool ok = false;
};

struct ReadResult {
    int status = 1;
    std::string error;
    int64_t rows = 0;
    std::vector<std::unique_ptr<ColumnPlan>> columns;
};

struct FileImage {
    int fd = -1;
    void* mapping = nullptr;
    size_t length = 0;

    FileImage() = default;
    FileImage(const FileImage&) = delete;
    FileImage& operator=(const FileImage&) = delete;
    ~FileImage() {
        if (mapping != nullptr && mapping != MAP_FAILED) munmap(mapping, length);
        if (fd >= 0) close(fd);
    }

    const uint8_t* data() const noexcept { return static_cast<const uint8_t*>(mapping); }
    size_t size() const noexcept { return length; }

    bool open(const char* path) noexcept {
        fd = ::open(path, O_RDONLY);
        if (fd < 0) return false;
        const off_t end = lseek(fd, 0, SEEK_END);
        if (end < 0) return false;
        length = static_cast<size_t>(end);
        if (length == 0) return true;
        mapping = mmap(nullptr, length, PROT_READ, MAP_PRIVATE, fd, 0);
        return mapping != MAP_FAILED;
    }
};

struct InflateTask {
    const FileImage* file;
    const PageInput* input;
    int codec;
    PageDecoded* out;
    std::atomic<bool>* ok;
};

struct DataTask {
    const FileImage* file;
    ColumnPlan* col;
    ChunkPlan* chunk;
    PagePlan* page;
    std::atomic<bool>* ok;
};

struct DictTask {
    ChunkPlan* chunk;
    std::atomic<bool>* ok;
};

struct FillTask {
    ColumnPlan* col;
    ChunkPlan* chunk;
    PagePlan* page;
};

inline void write_offset(uint8_t* base, int64_t row, int64_t value, bool wide) noexcept {
    if (wide) {
        int64_t v = value;
        std::memcpy(base + static_cast<size_t>(row) * 8, &v, 8);
    } else {
        int32_t v = static_cast<int32_t>(value);
        std::memcpy(base + static_cast<size_t>(row) * 4, &v, 4);
    }
}

HALO_NP_INTERNAL void inflate_task_fn(InflateTask& task);
HALO_NP_INTERNAL void data_task_fn(DataTask& task);
HALO_NP_INTERNAL void dict_task_fn(DictTask& task);
HALO_NP_INTERNAL void fill_task_fn(FillTask& task);
HALO_NP_INTERNAL void build_validity_bitmap(ColumnPlan& col);
HALO_NP_INTERNAL ReadResult read_parquet_impl(const char* path, const char* columns_csv, int32_t threads) noexcept;

#if !defined(HALO_NP_TU) || HALO_NP_TU == 1
static const TValue* list_at(const TValue* v, size_t i) noexcept {
    return (v && v->kind == TValue::LIST && i < v->list.size()) ? &v->list[i] : nullptr;
}

static bool is_utf8_schema(const TValue& schema) noexcept {
    if (schema.get_i64(6, -1) == 0) return true;  // ConvertedType.UTF8
    const TValue* logical = schema.field(10);
    return logical && logical->kind == TValue::STRUCT && logical->field(1) != nullptr;
}

static bool enum_pages(
    const FileImage& file,
    const TValue& column_meta,
    std::vector<PageInput>& pages,
    PageInput& dictionary,
    bool& has_dictionary,
    std::string& error
) {
    const int64_t num_values = column_meta.get_i64(5, -1);
    const int64_t data_offset0 = column_meta.get_i64(9, -1);
    const int64_t dict_offset = column_meta.get_i64(11, -1);
    has_dictionary = dict_offset > 0;
    if (num_values < 0 || data_offset0 < 0) { error = "missing column offsets"; return false; }

    auto parse_header = [&](int64_t offset, TValue& header, size_t& header_len) -> bool {
        if (offset < 0 || static_cast<uint64_t>(offset) >= file.size()) return false;
        CompactReader reader(file.data() + offset, file.size() - static_cast<size_t>(offset));
        header = reader.struct_value();
        if (!reader.ok || header.kind != TValue::STRUCT) return false;
        header_len = static_cast<size_t>(reader.p - (file.data() + offset));
        return true;
    };
    auto fill_common = [](const TValue& h, PageInput& out, int64_t offset, size_t header_len) {
        out.type = static_cast<int>(h.get_i64(1, -1));
        out.uncompressed_size = static_cast<size_t>(h.get_i64(2, 0));
        out.compressed_size = static_cast<size_t>(h.get_i64(3, 0));
        out.file_offset = offset;
        out.header_size = header_len;
    };

    if (has_dictionary) {
        TValue h;
        size_t hlen = 0;
        if (!parse_header(dict_offset, h, hlen)) { error = "malformed dictionary page header"; return false; }
        fill_common(h, dictionary, dict_offset, hlen);
        const TValue* dh = h.field(7);
        if (dictionary.type != 2 || !dh) { error = "unsupported dictionary page layout"; return false; }
        dictionary.num_values = static_cast<int32_t>(dh->get_i64(1, -1));
        dictionary.encoding = static_cast<int>(dh->get_i64(2, -1));
        if (dictionary.encoding != 0) { error = "dictionary page is not PLAIN"; return false; }
    }

    int64_t offset = data_offset0;
    int64_t values_seen = 0;
    while (values_seen < num_values) {
        TValue h;
        size_t hlen = 0;
        if (!parse_header(offset, h, hlen)) { error = "malformed data page header"; return false; }
        PageInput pi;
        fill_common(h, pi, offset, hlen);
        if (pi.compressed_size == 0 || pi.uncompressed_size == 0 ||
            pi.file_offset + static_cast<int64_t>(pi.header_size + pi.compressed_size) > static_cast<int64_t>(file.size())) {
            error = "malformed page bounds"; return false;
        }
        if (pi.type == 0) {
            const TValue* dh = h.field(5);
            if (!dh) { error = "missing v1 page header"; return false; }
            pi.num_values = static_cast<int32_t>(dh->get_i64(1, -1));
            pi.encoding = static_cast<int>(dh->get_i64(2, -1));
            pi.num_rows = pi.num_values;
            pi.compressed = true;
        } else if (pi.type == 3) {
            const TValue* dh = h.field(8);
            if (!dh) { error = "missing v2 page header"; return false; }
            pi.num_values = static_cast<int32_t>(dh->get_i64(1, -1));
            pi.num_nulls = static_cast<int32_t>(dh->get_i64(2, 0));
            pi.num_rows = static_cast<int32_t>(dh->get_i64(3, pi.num_values));
            pi.encoding = static_cast<int>(dh->get_i64(4, -1));
            pi.def_bytes = static_cast<int32_t>(dh->get_i64(5, 0));
            pi.compressed = dh->get_i64(7, 1) != 0;
        } else {
            error = "unsupported non-data page inside column chunk"; return false;
        }
        if (pi.num_values <= 0 || pi.num_rows < 0) { error = "invalid page row count"; return false; }
        pages.push_back(pi);
        values_seen += pi.num_values;
        offset += static_cast<int64_t>(pi.header_size + pi.compressed_size);
    }
    if (values_seen != num_values) { error = "page row accounting mismatch"; return false; }
    return true;
}
#endif

#if !defined(HALO_NP_TU) || HALO_NP_TU == 2
static bool inflate_page(const FileImage& file, const PageInput& input, int codec, PageDecoded& out) noexcept {
    const size_t begin = static_cast<size_t>(input.file_offset) + input.header_size;
    if (begin + input.compressed_size > file.size()) return false;
    const uint8_t* encoded = file.data() + begin;
    const size_t encoded_size = input.compressed_size;
    size_t payload_uncompressed = input.uncompressed_size;
    size_t level_prefix = 0;
    if (input.type == 3) {
        level_prefix = static_cast<size_t>(input.def_bytes);
        if (level_prefix > input.uncompressed_size) return false;
        payload_uncompressed = input.uncompressed_size - level_prefix;
    }
    if (codec == 0 || !input.compressed) {
        out.owned.reset();
        out.data = encoded;
        out.size = encoded_size;
        return encoded_size >= level_prefix;
    }
    if (codec != 1 || encoded_size < level_prefix) return false;
    out.owned.reset(new (std::nothrow) uint8_t[payload_uncompressed + level_prefix]);
    if (!out.owned) return false;
    if (level_prefix != 0) std::memcpy(out.owned.get(), encoded, level_prefix);
    if (!snappy_decompress(encoded + level_prefix, encoded_size - level_prefix, out.owned.get() + level_prefix, payload_uncompressed)) {
        out.owned.reset();
        return false;
    }
    out.data = out.owned.get();
    out.size = payload_uncompressed + level_prefix;
    return true;
}

static bool scan_plain_refs(const uint8_t* data, size_t size, size_t start, size_t count, std::vector<StringRef>& refs, uint64_t& bytes) noexcept {
    refs.resize(count);
    bytes = 0;
    size_t pos = start;
    for (size_t i = 0; i < count; ++i) {
        if (pos + 4 > size) return false;
        const uint32_t len = load_u32le(data + pos);
        pos += 4;
        if (len > size - pos) return false;
        refs[i] = {static_cast<uint32_t>(pos), len};
        bytes += len;
        pos += len;
    }
    return true;
}

HALO_NP_INTERNAL void inflate_task_fn(InflateTask& task) {
    if (!inflate_page(*task.file, *task.input, task.codec, *task.out)) task.ok->store(false, std::memory_order_relaxed);
}

static bool scan_data_page(ColumnPlan& col, ChunkPlan& chunk, PagePlan& page) noexcept {
    const PageInput& in = page.input;
    const uint8_t* data = page.decoded.data;
    const size_t size = page.decoded.size;
    const size_t rows = static_cast<size_t>(in.num_rows);
    size_t value_start = 0;
    page.defs.assign(rows, 1);
    page.nulls = 0;

    if (col.optional) {
        const uint8_t* lp = nullptr;
        const uint8_t* lend = nullptr;
        if (in.type == 0) {
            if (size < 4) return false;
            const uint32_t level_len = load_u32le(data);
            if (4ULL + level_len > size) return false;
            lp = data + 4;
            lend = lp + level_len;
            value_start = 4ULL + level_len;
        } else {
            if (static_cast<size_t>(in.def_bytes) > size) return false;
            lp = data;
            lend = data + in.def_bytes;
            value_start = static_cast<size_t>(in.def_bytes);
        }
        std::vector<uint32_t> wide(rows);
        if (!decode_rle_values(lp, lend, 1, rows, wide.data())) return false;
        for (size_t i = 0; i < rows; ++i) page.defs[i] = static_cast<uint8_t>(wide[i]);
    }

    size_t valid_count = 0;
    for (uint8_t d : page.defs) {
        if (d != 0) ++valid_count;
        else ++page.nulls;
    }

    if (in.encoding == 0) {  // PLAIN
        std::vector<StringRef> compact;
        uint64_t ignored = 0;
        if (!scan_plain_refs(data, size, value_start, valid_count, compact, ignored)) return false;
        page.refs.assign(rows, {0, 0});
        size_t at = 0;
        uint64_t bytes = 0;
        for (size_t i = 0; i < rows; ++i) {
            if (page.defs[i] == 0) continue;
            page.refs[i] = compact[at++];
            bytes += page.refs[i].len;
        }
        page.data_begin = static_cast<int64_t>(bytes);  // temporarily stores this page's byte count
        page.scan_ok = true;
        return true;
    }

    if (in.encoding == 2 || in.encoding == 8) {  // PLAIN_DICTIONARY / RLE_DICTIONARY
        if (chunk.dictionary_refs.empty() || value_start >= size) return false;
        const uint32_t bit_width = data[value_start];
        const uint8_t* p = data + value_start + 1;
        std::vector<uint32_t> compact(valid_count);
        if (bit_width == 0) {
            std::fill(compact.begin(), compact.end(), 0);
        } else if (bit_width > 32 || !decode_rle_values(p, data + size, bit_width, valid_count, compact.data())) {
            return false;
        }
        page.indices.assign(rows, UINT32_MAX);
        size_t at = 0;
        uint64_t bytes = 0;
        for (size_t i = 0; i < rows; ++i) {
            if (page.defs[i] == 0) continue;
            const uint32_t idx = compact[at++];
            if (idx >= chunk.dictionary_refs.size()) return false;
            page.indices[i] = idx;
            bytes += chunk.dictionary_refs[idx].len;
        }
        page.data_begin = static_cast<int64_t>(bytes);  // temporarily stores this page's byte count
        page.scan_ok = true;
        return true;
    }
    return false;
}


HALO_NP_INTERNAL void data_task_fn(DataTask& task) {
    if (!inflate_page(*task.file, task.page->input, task.col->codec, task.page->decoded) ||
        !scan_data_page(*task.col, *task.chunk, *task.page)) {
        task.ok->store(false, std::memory_order_relaxed);
    }
}

HALO_NP_INTERNAL void dict_task_fn(DictTask& task) {
    if (!task.chunk->has_dictionary) return;
    uint64_t ignored = 0;
    if (!scan_plain_refs(task.chunk->dictionary.data, task.chunk->dictionary.size, 0,
                         static_cast<size_t>(task.chunk->dictionary_input.num_values), task.chunk->dictionary_refs, ignored)) {
        task.ok->store(false, std::memory_order_relaxed);
    }
}

HALO_NP_INTERNAL void fill_task_fn(FillTask& task) {
    ColumnPlan& col = *task.col;
    PagePlan& page = *task.page;
    uint8_t* values = col.values.get();
    uint8_t* offsets = col.offsets.data();
    int64_t cursor = page.data_begin;
    for (size_t i = 0; i < page.defs.size(); ++i) {
        const int64_t row = page.row_begin + static_cast<int64_t>(i);
        write_offset(offsets, row, cursor, col.use_large_offsets);
        if (page.defs[i] == 0) continue;
        const uint8_t* src = nullptr;
        uint32_t len = 0;
        if (!page.refs.empty()) {
            const StringRef r = page.refs[i];
            src = page.decoded.data + r.pos;
            len = r.len;
        } else {
            const StringRef r = task.chunk->dictionary_refs[page.indices[i]];
            src = task.chunk->dictionary.data + r.pos;
            len = r.len;
        }
        if (len != 0) std::memcpy(values + cursor, src, len);
        cursor += len;
    }
}

HALO_NP_INTERNAL void build_validity_bitmap(ColumnPlan& col) {
    if (!col.optional || col.rows <= 0) return;
    col.validity.assign(static_cast<size_t>((col.rows + 7) / 8), 0);
    uint8_t* dst = col.validity.data();
    int64_t row = 0;
    for (const auto& chunk : col.chunks) {
        for (const auto& page : chunk.pages) {
            const uint8_t* defs = page.defs.data();
            const size_t n = page.defs.size();
            for (size_t i = 0; i < n; ++i, ++row) {
                if (defs[i] != 0) dst[row >> 3] |= static_cast<uint8_t>(1U << (row & 7));
            }
        }
    }
}
#endif

#if !defined(HALO_NP_TU) || HALO_NP_TU == 1
template <typename Task>
static void parallel_for_each(std::vector<Task>& tasks, int threads, void (*fn)(Task&)) {
    if (tasks.empty()) return;
    threads = std::max(1, std::min<int>(threads, static_cast<int>(tasks.size())));
    std::atomic<size_t> next{0};
    auto worker = [&]() {
        for (;;) {
            const size_t i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= tasks.size()) break;
            fn(tasks[i]);
        }
    };
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(threads));
    for (int i = 0; i < threads; ++i) pool.emplace_back(worker);
    for (auto& t : pool) t.join();
}

static std::vector<std::string> split_columns(const char* csv) {
    std::vector<std::string> out;
    std::string cur;
    for (const char* p = csv; p && *p; ++p) {
        if (*p == ',') { out.push_back(cur); cur.clear(); }
        else cur.push_back(*p);
    }
    if (!cur.empty() || out.empty()) out.push_back(cur);
    return out;
}

HALO_NP_INTERNAL ReadResult read_parquet_impl(const char* path, const char* columns_csv, int32_t threads) noexcept {
    ReadResult result;
    FileImage file;
    if (!file.open(path)) { result.error = "cannot read file"; return result; }
        if (file.size() < 12 || std::memcmp(file.data(), "PAR1", 4) != 0 || std::memcmp(file.data() + file.size() - 4, "PAR1", 4) != 0) {
            result.error = "not a Parquet file"; return result;
        }
        const uint32_t footer_len = load_u32le(file.data() + file.size() - 8);
        if (footer_len + 12ULL > file.size()) { result.error = "malformed footer"; return result; }
        const size_t footer_off = file.size() - 8 - footer_len;
        CompactReader footer_reader(file.data() + footer_off, footer_len);
        TValue meta = footer_reader.struct_value();
        if (!footer_reader.ok || meta.kind != TValue::STRUCT) { result.error = "malformed thrift footer"; return result; }

        const TValue* schema_list = meta.field(2);
        const TValue* rg_list = meta.field(4);
        if (!schema_list || schema_list->kind != TValue::LIST || schema_list->list.size() < 2 || !rg_list || rg_list->kind != TValue::LIST) {
            result.error = "unsupported empty/nested schema"; return result;
        }
        const TValue& root = schema_list->list[0];
        const int64_t nchildren = root.get_i64(5, 0);
        if (nchildren <= 0 || nchildren + 1 != static_cast<int64_t>(schema_list->list.size())) {
            result.error = "nested schema unsupported"; return result;
        }

        std::vector<std::string> wanted = split_columns(columns_csv);
        const bool select_all = wanted.size() == 1 && wanted[0].empty();
        if (select_all) {
            wanted.clear();
            for (int64_t i = 1; i <= nchildren; ++i) wanted.push_back(schema_list->list[static_cast<size_t>(i)].get_string(4));
        }
        result.rows = meta.get_i64(3, 0);
        result.columns.resize(wanted.size());

        for (size_t wi = 0; wi < wanted.size(); ++wi) {
            int schema_index = -1;
            for (int64_t si = 1; si <= nchildren; ++si) {
                if (schema_list->list[static_cast<size_t>(si)].get_string(4) == wanted[wi]) { schema_index = static_cast<int>(si); break; }
            }
            if (schema_index < 0) { result.error = "selected column missing"; return result; }
            const TValue& schema = schema_list->list[static_cast<size_t>(schema_index)];
            auto col = std::make_unique<ColumnPlan>();
            col->name = wanted[wi];
            col->utf8 = is_utf8_schema(schema);
            const int64_t physical = schema.get_i64(1, -1);
            const int64_t repetition = schema.get_i64(3, -1);
            col->optional = repetition == 1;  // OPTIONAL
            if (physical != 6 || repetition < 0 || repetition > 1 || schema.get_i64(5, 0) != 0) {
                result.error = "only flat BYTE_ARRAY columns are supported"; return result;
            }

            for (const TValue& rg : rg_list->list) {
                const TValue* chunks = rg.field(1);
                const TValue* chunkv = list_at(chunks, static_cast<size_t>(schema_index - 1));
                if (!chunkv) { result.error = "row group column mismatch"; return result; }
                const TValue* cmeta = chunkv->field(3);
                if (!cmeta) { result.error = "missing column metadata"; return result; }
                const int codec = static_cast<int>(cmeta->get_i64(4, -1));
                if (codec != 0 && codec != 1) { result.error = "unsupported compression codec"; return result; }
                if (col->chunks.empty()) col->codec = codec;
                else if (col->codec != codec) { result.error = "mixed codecs unsupported"; return result; }
                const TValue* path_list = cmeta->field(3);
                if (!path_list || path_list->kind != TValue::LIST || path_list->list.size() != 1 ||
                    path_list->list[0].bytes != col->name) {
                    result.error = "nested or mismatched column path"; return result;
                }

                ChunkPlan chunk;
                chunk.rows = rg.get_i64(3, cmeta->get_i64(5, 0));
                if (chunk.rows < 0 || col->rows > INT64_MAX - chunk.rows) {
                    result.error = "invalid row group row count"; return result;
                }
                std::vector<PageInput> inputs;
                std::string err;
                if (!enum_pages(file, *cmeta, inputs, chunk.dictionary_input, chunk.has_dictionary, err)) {
                    result.error = err; return result;
                }
                for (const PageInput& pi : inputs) {
                    if (pi.encoding != 0 && pi.encoding != 2 && pi.encoding != 8) {
                        result.error = "unsupported page encoding"; return result;
                    }
                    PagePlan pp;
                    pp.input = pi;
                    chunk.pages.push_back(std::move(pp));
                }
                col->rows += chunk.rows;
                col->chunks.push_back(std::move(chunk));
            }
            if (col->rows != result.rows) { result.error = "column row count mismatch"; return result; }
            result.columns[wi] = std::move(col);
        }

        // Inflate dictionaries first (they are small), then fuse data-page inflation
        // and scanning in one dynamically scheduled task pipeline.
        std::vector<InflateTask> inflate_tasks;
        std::atomic<bool> inflate_ok{true};
        for (auto& cuptr : result.columns) {
            for (auto& chunk : cuptr->chunks) {
                if (chunk.has_dictionary) {
                    inflate_tasks.push_back({&file, &chunk.dictionary_input, cuptr->codec, &chunk.dictionary, &inflate_ok});
                }
            }
        }
        parallel_for_each(inflate_tasks, threads, inflate_task_fn);
        if (!inflate_ok.load()) { result.error = "dictionary decompression failed"; return result; }

        std::vector<DictTask> dict_tasks;
        std::atomic<bool> dict_ok{true};
        for (auto& cuptr : result.columns) for (auto& chunk : cuptr->chunks) dict_tasks.push_back({&chunk, &dict_ok});
        parallel_for_each(dict_tasks, threads, dict_task_fn);
        if (!dict_ok.load()) { result.error = "dictionary decode failed"; return result; }

        std::vector<DataTask> data_tasks;
        std::atomic<bool> scan_ok{true};
        for (auto& cuptr : result.columns) {
            for (auto& chunk : cuptr->chunks) {
                for (auto& page : chunk.pages) data_tasks.push_back({&file, cuptr.get(), &chunk, &page, &scan_ok});
            }
        }
        parallel_for_each(data_tasks, threads, data_task_fn);
        if (!scan_ok.load()) { result.error = "page decode failed"; return result; }

        // Reconcile decoded page row counts with checked arithmetic, then allocate contiguous output buffers.
        if (result.rows < 0) { result.error = "negative row count"; return result; }
        for (auto& cuptr : result.columns) {
            int64_t row_cursor = 0;
            uint64_t byte_cursor = 0;
            int64_t nulls = 0;
            for (auto& chunk : cuptr->chunks) {
                int64_t chunk_rows = 0;
                for (auto& page : chunk.pages) {
                    const int64_t page_rows = static_cast<int64_t>(page.defs.size());
                    if (page.input.num_rows < 0 || page_rows != page.input.num_rows || page.data_begin < 0 ||
                        chunk_rows > INT64_MAX - page_rows || row_cursor > INT64_MAX - page_rows) {
                        result.error = "page row count mismatch or overflow";
                        return result;
                    }
                    const uint64_t page_bytes = static_cast<uint64_t>(page.data_begin);
                    if (byte_cursor > UINT64_MAX - page_bytes) {
                        result.error = "column byte size overflow";
                        return result;
                    }
                    page.row_begin = row_cursor;
                    page.data_begin = static_cast<int64_t>(byte_cursor);
                    chunk_rows += page_rows;
                    row_cursor += page_rows;
                    byte_cursor += page_bytes;
                    nulls += static_cast<int64_t>(page.nulls);
                }
                if (chunk_rows != chunk.rows) {
                    result.error = "row group page row count mismatch";
                    return result;
                }
            }
            if (row_cursor != cuptr->rows || row_cursor != result.rows ||
                static_cast<uint64_t>(cuptr->rows) >= (SIZE_MAX / 8) - 1 ||
                byte_cursor > static_cast<uint64_t>(INT64_MAX)) {
                result.error = "decoded column row count mismatch or overflow";
                return result;
            }
            cuptr->value_bytes = byte_cursor;
            cuptr->null_count = nulls;
            cuptr->use_large_offsets = byte_cursor > INT32_MAX || cuptr->rows > INT32_MAX;
            if (byte_cursor > 0) {
                cuptr->values.reset(new (std::nothrow) uint8_t[static_cast<size_t>(byte_cursor)]);
                if (!cuptr->values) {
                    result.status = 2;
                    result.error = "out of memory";
                    return result;
                }
            }
            cuptr->offsets.resize(static_cast<size_t>(cuptr->rows + 1) * (cuptr->use_large_offsets ? 8 : 4));
        }

        std::vector<FillTask> fill_tasks;
        for (auto& cuptr : result.columns) {
            for (auto& chunk : cuptr->chunks) {
                for (auto& page : chunk.pages) fill_tasks.push_back({cuptr.get(), &chunk, &page});
            }
        }
        parallel_for_each(fill_tasks, threads, fill_task_fn);
        for (auto& cuptr : result.columns) {
            build_validity_bitmap(*cuptr);
            write_offset(cuptr->offsets.data(), cuptr->rows, static_cast<int64_t>(cuptr->value_bytes), cuptr->use_large_offsets);
            cuptr->ok = true;
        }
        result.status = 0;
        return result;
}
#endif

}  // namespace halo_np

#if !defined(HALO_NP_TU) || HALO_NP_TU == 2
extern "C" {

void* halo_np_read_file(const char* path, const char* columns_csv, int32_t threads) {
    auto* out = new halo_np::ReadResult(halo_np::read_parquet_impl(path, columns_csv ? columns_csv : "", threads));
    return out;
}

void halo_np_free(void* ptr) {
    delete static_cast<halo_np::ReadResult*>(ptr);
}

int32_t halo_np_status(void* ptr) {
    return ptr ? static_cast<halo_np::ReadResult*>(ptr)->status : 2;
}

const char* halo_np_error(void* ptr) {
    return ptr ? static_cast<halo_np::ReadResult*>(ptr)->error.c_str() : "missing result";
}

int64_t halo_np_num_rows(void* ptr) {
    return ptr ? static_cast<halo_np::ReadResult*>(ptr)->rows : 0;
}

int64_t halo_np_num_columns(void* ptr) {
    return ptr ? static_cast<int64_t>(static_cast<halo_np::ReadResult*>(ptr)->columns.size()) : 0;
}

static halo_np::ColumnPlan* column_at(void* ptr, int64_t index) {
    auto* r = static_cast<halo_np::ReadResult*>(ptr);
    if (!r || index < 0 || static_cast<size_t>(index) >= r->columns.size()) return nullptr;
    return r->columns[static_cast<size_t>(index)].get();
}

const char* halo_np_column_name(void* ptr, int64_t index) {
    halo_np::ColumnPlan* c = column_at(ptr, index);
    return c ? c->name.c_str() : "";
}

int32_t halo_np_column_utf8(void* ptr, int64_t index) {
    halo_np::ColumnPlan* c = column_at(ptr, index);
    return c && c->utf8 ? 1 : 0;
}

int32_t halo_np_column_has_validity(void* ptr, int64_t index) {
    halo_np::ColumnPlan* c = column_at(ptr, index);
    return c && !c->validity.empty() ? 1 : 0;
}

int32_t halo_np_column_large_offsets(void* ptr, int64_t index) {
    halo_np::ColumnPlan* c = column_at(ptr, index);
    return c && c->use_large_offsets ? 1 : 0;
}

int64_t halo_np_column_null_count(void* ptr, int64_t index) {
    halo_np::ColumnPlan* c = column_at(ptr, index);
    return c ? c->null_count : 0;
}

uint64_t halo_np_column_values_ptr(void* ptr, int64_t index) {
    halo_np::ColumnPlan* c = column_at(ptr, index);
    return c ? static_cast<uint64_t>(reinterpret_cast<uintptr_t>(c->values.get())) : 0;
}

uint64_t halo_np_column_offsets_ptr(void* ptr, int64_t index) {
    halo_np::ColumnPlan* c = column_at(ptr, index);
    return c ? static_cast<uint64_t>(reinterpret_cast<uintptr_t>(c->offsets.data())) : 0;
}

uint64_t halo_np_column_validity_ptr(void* ptr, int64_t index) {
    halo_np::ColumnPlan* c = column_at(ptr, index);
    return c ? static_cast<uint64_t>(reinterpret_cast<uintptr_t>(c->validity.data())) : 0;
}

int64_t halo_np_column_values_size(void* ptr, int64_t index) {
    halo_np::ColumnPlan* c = column_at(ptr, index);
    return c ? static_cast<int64_t>(c->value_bytes) : 0;
}

int64_t halo_np_column_offsets_size(void* ptr, int64_t index) {
    halo_np::ColumnPlan* c = column_at(ptr, index);
    return c ? static_cast<int64_t>(c->offsets.size()) : 0;
}

int64_t halo_np_column_validity_size(void* ptr, int64_t index) {
    halo_np::ColumnPlan* c = column_at(ptr, index);
    return c ? static_cast<int64_t>(c->validity.size()) : 0;
}

}  // extern "C"
#endif
