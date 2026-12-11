// Clean-room C++20/SIMD universal BPE tokenizer and O(1) hierarchical bitset BFD packer.
// Supports ByteLevel BPE (O200K/Tekken/Qwen2/CL100K/GPT2) and SentencePiece BPE with
// dynamic tokenizer.json compilation, ephemeral per-call L1 word cache, and zero-copy Arrow I/O.

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#if defined(__AVX512F__) && defined(__AVX512BW__)
#include <immintrin.h>
#define HALO_SIMD_AVX512 1
#elif defined(__AVX2__)
#include <immintrin.h>
#define HALO_SIMD_AVX2 1
#elif defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define HALO_SIMD_NEON 1
#endif

namespace halo_native {

// ---------------------------------------------------------------------------
// Constants & fast hashing
// ---------------------------------------------------------------------------

static constexpr int32_t kFallbackSentinel = INT32_MIN;
static constexpr uint64_t kEmptyMergeKey = UINT64_MAX;
static constexpr uint32_t kL1CacheSlots = 16384;  // Power of 2; direct-mapped ephemeral per-call cache
static constexpr uint32_t kL1CacheMask = kL1CacheSlots - 1;
static constexpr size_t kMaxInlineCacheWordLen = 8;
static constexpr size_t kMaxCachedWordLen = 96;

enum TokenizerMode : int {
    MODE_UNSUPPORTED = 0,
    MODE_BYTELEVEL_O200K = 1,
    MODE_BYTELEVEL_TEKKEN = 2,
    MODE_BYTELEVEL_QWEN2 = 3,
    MODE_BYTELEVEL_CL100K = 4,
    MODE_BYTELEVEL_GPT2 = 5,
    MODE_SPIECE_FULL = 6,
    MODE_SPIECE_ASCII = 7,
};

enum NormalizerKind : int {
    NORM_NONE = 0,
    NORM_NFC = 1,
    NORM_REPLACE_SPACE_SPIECE = 2,
    NORM_UNSUPPORTED = 3,
};

static inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline uint64_t hash_bytes64(const uint8_t* p, size_t len) noexcept {
    uint64_t h = 0x517cc1b727220a95ULL ^ (len * 0x9e3779b97f4a7c15ULL);
    size_t i = 0;
    while (i + 8 <= len) {
        uint64_t v;
        std::memcpy(&v, p + i, 8);
        h ^= v;
        h *= 0xbf58476d1ce4e5b9ULL;
        h ^= h >> 31;
        i += 8;
    }
    if (i < len) {
        uint64_t tail = 0;
        std::memcpy(&tail, p + i, len - i);
        h ^= tail;
        h *= 0x94d049bb133111ebULL;
        h ^= h >> 29;
    }
    return h ? h : 1ULL;
}

static inline uint64_t load_padded_u64(const uint8_t* p, size_t len) noexcept {
    uint64_t v = 0;
    std::memcpy(&v, p, len);
    return v;
}

static inline int ctz64(uint64_t x) noexcept {
    return __builtin_ctzll(x);
}

// ---------------------------------------------------------------------------
// ASCII character class table (bitmask)
// ---------------------------------------------------------------------------

enum CharClass : uint8_t {
    CC_NONE = 0,
    CC_LOWER = 1 << 0,      // a-z
    CC_UPPER = 1 << 1,      // A-Z
    CC_ALPHA = CC_LOWER | CC_UPPER,
    CC_DIGIT = 1 << 2,      // 0-9
    CC_ALNUM = CC_ALPHA | CC_DIGIT,
    CC_WS = 1 << 3,         // ' ', \t, \n, \v, \f, \r
    CC_NL = 1 << 4,         // \r, \n
    CC_PUNCT = 1 << 5,      // ASCII not ws, not alpha, not digit
};

static inline const uint8_t* ascii_class_table() noexcept {
    static const struct Table {
        uint8_t cls[256];
        constexpr Table() : cls{} {
            for (int c = 0; c < 128; ++c) {
                uint8_t m = CC_NONE;
                if (c >= 'a' && c <= 'z') m |= CC_LOWER;
                else if (c >= 'A' && c <= 'Z') m |= CC_UPPER;
                else if (c >= '0' && c <= '9') m |= CC_DIGIT;
                else if (c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f' || c == '\r') {
                    m |= CC_WS;
                    if (c == '\r' || c == '\n') m |= CC_NL;
                } else {
                    m |= CC_PUNCT;
                }
                cls[c] = m;
            }
        }
    } tbl;
    return tbl.cls;
}

// ---------------------------------------------------------------------------
// SIMD byte-stream scanners (AVX-512 / AVX2 / ARM64 NEON / Portable SWAR)
// ---------------------------------------------------------------------------

struct PrescanFlags {
    bool has_non_ascii;
    bool has_starter;
};

static inline PrescanFlags simd_prescan_doc(
    const uint8_t* data,
    size_t len,
    const uint8_t* starter_bytes,
    int num_starters,
    const uint64_t starter_bitmap[4]
) noexcept {
    bool has_non_ascii = false;
    bool has_starter = false;
    size_t i = 0;

#if defined(HALO_SIMD_AVX512)
    if (num_starters <= 4 && len >= 64) {
        const __m512i v_high = _mm512_set1_epi8(static_cast<char>(0x80));
        const __m512i s0 = num_starters > 0 ? _mm512_set1_epi8(static_cast<char>(starter_bytes[0])) : _mm512_setzero_si512();
        const __m512i s1 = num_starters > 1 ? _mm512_set1_epi8(static_cast<char>(starter_bytes[1])) : s0;
        const __m512i s2 = num_starters > 2 ? _mm512_set1_epi8(static_cast<char>(starter_bytes[2])) : s0;
        const __m512i s3 = num_starters > 3 ? _mm512_set1_epi8(static_cast<char>(starter_bytes[3])) : s0;
        __mmask64 acc_non_ascii = 0;
        __mmask64 acc_starter = 0;
        for (; i + 64 <= len; i += 64) {
            __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(data + i));
            acc_non_ascii |= _mm512_test_epi8_mask(v, v_high);
            if (num_starters > 0) {
                __mmask64 m = _mm512_cmpeq_epi8_mask(v, s0);
                if (num_starters > 1) m |= _mm512_cmpeq_epi8_mask(v, s1);
                if (num_starters > 2) m |= _mm512_cmpeq_epi8_mask(v, s2);
                if (num_starters > 3) m |= _mm512_cmpeq_epi8_mask(v, s3);
                acc_starter |= m;
            }
        }
        has_non_ascii = (acc_non_ascii != 0);
        has_starter = (acc_starter != 0);
    }
#elif defined(HALO_SIMD_AVX2)
    if (num_starters <= 4 && len >= 32) {
        const __m256i s0 = num_starters > 0 ? _mm256_set1_epi8(static_cast<char>(starter_bytes[0])) : _mm256_setzero_si256();
        const __m256i s1 = num_starters > 1 ? _mm256_set1_epi8(static_cast<char>(starter_bytes[1])) : s0;
        const __m256i s2 = num_starters > 2 ? _mm256_set1_epi8(static_cast<char>(starter_bytes[2])) : s0;
        const __m256i s3 = num_starters > 3 ? _mm256_set1_epi8(static_cast<char>(starter_bytes[3])) : s0;
        __m256i acc_or = _mm256_setzero_si256();
        __m256i acc_st = _mm256_setzero_si256();
        for (; i + 32 <= len; i += 32) {
            __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
            acc_or = _mm256_or_si256(acc_or, v);
            if (num_starters > 0) {
                __m256i m = _mm256_cmpeq_epi8(v, s0);
                if (num_starters > 1) m = _mm256_or_si256(m, _mm256_cmpeq_epi8(v, s1));
                if (num_starters > 2) m = _mm256_or_si256(m, _mm256_cmpeq_epi8(v, s2));
                if (num_starters > 3) m = _mm256_or_si256(m, _mm256_cmpeq_epi8(v, s3));
                acc_st = _mm256_or_si256(acc_st, m);
            }
        }
        has_non_ascii = (_mm256_movemask_epi8(acc_or) != 0);
        has_starter = (_mm256_movemask_epi8(acc_st) != 0);
    }
#elif defined(HALO_SIMD_NEON)
    if (num_starters <= 4 && len >= 16) {
        const uint8x16_t s0 = num_starters > 0 ? vdupq_n_u8(starter_bytes[0]) : vdupq_n_u8(0);
        const uint8x16_t s1 = num_starters > 1 ? vdupq_n_u8(starter_bytes[1]) : s0;
        const uint8x16_t s2 = num_starters > 2 ? vdupq_n_u8(starter_bytes[2]) : s0;
        const uint8x16_t s3 = num_starters > 3 ? vdupq_n_u8(starter_bytes[3]) : s0;
        uint8x16_t acc_or = vdupq_n_u8(0);
        uint8x16_t acc_st = vdupq_n_u8(0);
        for (; i + 16 <= len; i += 16) {
            uint8x16_t v = vld1q_u8(data + i);
            acc_or = vorrq_u8(acc_or, v);
            if (num_starters > 0) {
                uint8x16_t m = vceqq_u8(v, s0);
                if (num_starters > 1) m = vorrq_u8(m, vceqq_u8(v, s1));
                if (num_starters > 2) m = vorrq_u8(m, vceqq_u8(v, s2));
                if (num_starters > 3) m = vorrq_u8(m, vceqq_u8(v, s3));
                acc_st = vorrq_u8(acc_st, m);
            }
        }
        has_non_ascii = (vmaxvq_u8(acc_or) >= 0x80);
        has_starter = (vmaxvq_u8(acc_st) != 0);
    }
#endif

    if (num_starters == 0) {
        while (i + 8 <= len) {
            uint64_t v;
            std::memcpy(&v, data + i, 8);
            if (v & 0x8080808080808080ULL) has_non_ascii = true;
            i += 8;
        }
        for (; i < len; ++i) {
            if (data[i] >= 0x80) has_non_ascii = true;
        }
    } else if (num_starters <= 4) {
        for (; i < len; ++i) {
            uint8_t b = data[i];
            if (b >= 0x80) has_non_ascii = true;
            if ((starter_bitmap[b >> 6] >> (b & 63)) & 1ULL) has_starter = true;
        }
    } else {
        for (; i < len; ++i) {
            uint8_t b = data[i];
            if (b >= 0x80) has_non_ascii = true;
            if ((starter_bitmap[b >> 6] >> (b & 63)) & 1ULL) has_starter = true;
        }
    }
    return {has_non_ascii, has_starter};
}

// SIMD accelerated scanner for ASCII lowercase runs [a-z]+ (for long tokens)
static inline size_t scan_lower_run(const uint8_t* p, size_t pos, size_t len) noexcept {
#if defined(HALO_SIMD_AVX2)
    while (pos + 32 <= len) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + pos));
        // (b - 'a') <= ('z' - 'a') using signed comparison after bias by -128
        __m256i shifted = _mm256_sub_epi8(v, _mm256_set1_epi8(static_cast<char>('a' + 128)));
        __m256i gt = _mm256_cmpgt_epi8(shifted, _mm256_set1_epi8(static_cast<char>(25 - 128)));
        uint32_t mask = static_cast<uint32_t>(_mm256_movemask_epi8(gt));
        if (mask != 0) return pos + static_cast<size_t>(__builtin_ctz(mask));
        pos += 32;
    }
#elif defined(HALO_SIMD_NEON)
    while (pos + 16 <= len) {
        uint8x16_t v = vld1q_u8(p + pos);
        uint8x16_t d = vsubq_u8(v, vdupq_n_u8('a'));
        uint8x16_t bad = vcgtq_u8(d, vdupq_n_u8('z' - 'a'));
        if (vmaxvq_u8(bad) != 0) break;
        pos += 16;
    }
#endif
    while (pos < len && static_cast<uint8_t>(p[pos] - 'a') <= static_cast<uint8_t>('z' - 'a')) {
        ++pos;
    }
    return pos;
}

static inline size_t scan_alpha_run(const uint8_t* p, size_t pos, size_t len) noexcept {
#if defined(HALO_SIMD_AVX2)
    while (pos + 32 <= len) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + pos));
        __m256i lower = _mm256_or_si256(v, _mm256_set1_epi8(0x20));
        __m256i shifted = _mm256_sub_epi8(lower, _mm256_set1_epi8(static_cast<char>('a' + 128)));
        __m256i gt = _mm256_cmpgt_epi8(shifted, _mm256_set1_epi8(static_cast<char>(25 - 128)));
        uint32_t mask = static_cast<uint32_t>(_mm256_movemask_epi8(gt));
        if (mask != 0) return pos + static_cast<size_t>(__builtin_ctz(mask));
        pos += 32;
    }
#elif defined(HALO_SIMD_NEON)
    while (pos + 16 <= len) {
        uint8x16_t v = vld1q_u8(p + pos);
        uint8x16_t lower = vorrq_u8(v, vdupq_n_u8(0x20));
        uint8x16_t d = vsubq_u8(lower, vdupq_n_u8('a'));
        uint8x16_t bad = vcgtq_u8(d, vdupq_n_u8('z' - 'a'));
        if (vmaxvq_u8(bad) != 0) break;
        pos += 16;
    }
#endif
    while (pos < len && static_cast<uint8_t>((p[pos] | 0x20) - 'a') <= static_cast<uint8_t>('z' - 'a')) {
        ++pos;
    }
    return pos;
}

// ---------------------------------------------------------------------------
// GPT-2 ByteLevel inverse mapping (Unicode codepoint -> raw byte)
// ---------------------------------------------------------------------------

struct ByteLevelTables {
    int16_t cp_to_byte[384];
    uint16_t byte_to_cp[256];

    ByteLevelTables() {
        for (int i = 0; i < 384; ++i) cp_to_byte[i] = -1;
        bool direct[256]{};
        for (int b = '!'; b <= '~'; ++b) direct[b] = true;
        for (int b = 0xA1; b <= 0xAC; ++b) direct[b] = true;
        for (int b = 0xAE; b <= 0xFF; ++b) direct[b] = true;
        int extra = 256;
        for (int b = 0; b < 256; ++b) {
            uint16_t cp = direct[b] ? static_cast<uint16_t>(b) : static_cast<uint16_t>(extra++);
            byte_to_cp[b] = cp;
            cp_to_byte[cp] = static_cast<int16_t>(b);
        }
    }
};

static inline const ByteLevelTables& byte_level_tables() noexcept {
    static const ByteLevelTables tbl;
    return tbl;
}

static inline bool decode_utf8_cp(const uint8_t* s, size_t len, size_t& pos, uint32_t& cp) noexcept {
    if (pos >= len) return false;
    uint8_t b0 = s[pos];
    if (b0 < 0x80) {
        cp = b0;
        pos += 1;
        return true;
    }
    if ((b0 & 0xE0) == 0xC0 && pos + 1 < len) {
        cp = ((b0 & 0x1F) << 6) | (s[pos + 1] & 0x3F);
        pos += 2;
        return true;
    }
    if ((b0 & 0xF0) == 0xE0 && pos + 2 < len) {
        cp = ((b0 & 0x0F) << 12) | ((s[pos + 1] & 0x3F) << 6) | (s[pos + 2] & 0x3F);
        pos += 3;
        return true;
    }
    if ((b0 & 0xF8) == 0xF0 && pos + 3 < len) {
        cp = ((b0 & 0x07) << 18) | ((s[pos + 1] & 0x3F) << 12) | ((s[pos + 2] & 0x3F) << 6) | (s[pos + 3] & 0x3F);
        pos += 4;
        return true;
    }
    cp = b0;
    pos += 1;
    return false;
}

static inline void append_utf8_cp(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

// Convert a ByteLevel-encoded UTF-8 vocab string back to raw bytes.
static inline bool bytelevel_str_to_raw(const uint8_t* s, size_t len, std::string& out) {
    out.clear();
    out.reserve(len);
    const auto& tbl = byte_level_tables();
    size_t pos = 0;
    while (pos < len) {
        uint32_t cp = 0;
        if (!decode_utf8_cp(s, len, pos, cp)) return false;
        if (cp >= 384 || tbl.cp_to_byte[cp] < 0) return false;
        out.push_back(static_cast<char>(static_cast<uint8_t>(tbl.cp_to_byte[cp])));
    }
    return true;
}

// ---------------------------------------------------------------------------
// Flat open-addressed hash tables (zero heap nodes, cache-friendly)
// ---------------------------------------------------------------------------

struct MergeSlot {
    uint64_t key;  // (left_id << 32) | right_id, kEmptyMergeKey when empty
    uint64_t val;  // (rank << 32) | merged_id
};

class MergeHashTable {
public:
    void init(size_t expected_items) {
        size_t cap = 64;
        while (cap < expected_items * 2 + 16) cap <<= 1;
        slots_.assign(cap, {kEmptyMergeKey, 0});
        mask_ = cap - 1;
    }

    void insert_if_absent(int32_t left, int32_t right, uint32_t rank, int32_t merged) {
        uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(left)) << 32) | static_cast<uint32_t>(right);
        uint64_t val = (static_cast<uint64_t>(rank) << 32) | static_cast<uint32_t>(merged);
        size_t idx = splitmix64(key) & mask_;
        while (true) {
            if (slots_[idx].key == kEmptyMergeKey) {
                slots_[idx] = {key, val};
                return;
            }
            if (slots_[idx].key == key) return;  // First (lowest rank) wins
            idx = (idx + 1) & mask_;
        }
    }

    inline bool find(int32_t left, int32_t right, uint32_t& out_rank, int32_t& out_merged) const noexcept {
        uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(left)) << 32) | static_cast<uint32_t>(right);
        size_t idx = splitmix64(key) & mask_;
        while (true) {
            const uint64_t k = slots_[idx].key;
            if (k == key) {
                const uint64_t v = slots_[idx].val;
                out_rank = static_cast<uint32_t>(v >> 32);
                out_merged = static_cast<int32_t>(v & 0xFFFFFFFFU);
                return true;
            }
            if (k == kEmptyMergeKey) return false;
            idx = (idx + 1) & mask_;
        }
    }

    size_t capacity() const noexcept { return slots_.size(); }

private:
    std::vector<MergeSlot> slots_;
    size_t mask_ = 0;
};

struct BytesHashSlot {
    uint64_t hash;     // 0 = empty
    uint32_t offset;
    uint32_t length;
    int32_t value;
};

class BytesToIdTable {
public:
    void init(size_t expected_items, size_t expected_bytes) {
        size_t cap = 64;
        while (cap < expected_items * 2 + 16) cap <<= 1;
        slots_.assign(cap, {0, 0, 0, -1});
        mask_ = cap - 1;
        arena_.clear();
        arena_.reserve(expected_bytes);
    }

    void insert(const uint8_t* p, size_t len, int32_t id) {
        uint64_t h = hash_bytes64(p, len);
        size_t idx = h & mask_;
        while (true) {
            if (slots_[idx].hash == 0) {
                uint32_t off = static_cast<uint32_t>(arena_.size());
                arena_.insert(arena_.end(), p, p + len);
                slots_[idx] = {h, off, static_cast<uint32_t>(len), id};
                return;
            }
            if (slots_[idx].hash == h && slots_[idx].length == len &&
                std::memcmp(arena_.data() + slots_[idx].offset, p, len) == 0) {
                slots_[idx].value = id;
                return;
            }
            idx = (idx + 1) & mask_;
        }
    }

    inline int32_t find(const uint8_t* p, size_t len) const noexcept {
        if (slots_.empty()) return -1;
        uint64_t h = hash_bytes64(p, len);
        size_t idx = h & mask_;
        while (true) {
            const auto& s = slots_[idx];
            if (s.hash == 0) return -1;
            if (s.hash == h && s.length == len &&
                (len == 0 || std::memcmp(arena_.data() + s.offset, p, len) == 0)) {
                return s.value;
            }
            idx = (idx + 1) & mask_;
        }
    }

    bool empty() const noexcept { return slots_.empty(); }

private:
    std::vector<BytesHashSlot> slots_;
    std::vector<uint8_t> arena_;
    size_t mask_ = 0;
};

struct U32HashSlot {
    uint32_t key;    // 0 = empty (valid non-ASCII UTF-8 packed bytes are always non-zero)
    int32_t value;
};

class CodepointToIdTable {
public:
    void init(size_t expected_items) {
        size_t cap = 64;
        while (cap < expected_items * 2 + 16) cap <<= 1;
        slots_.assign(cap, {0, -1});
        mask_ = cap - 1;
    }

    void insert(uint32_t cp, int32_t id) {
        if (cp == 0) return;
        size_t idx = splitmix64(cp) & mask_;
        while (true) {
            if (slots_[idx].key == 0 || slots_[idx].key == cp) {
                slots_[idx] = {cp, id};
                return;
            }
            idx = (idx + 1) & mask_;
        }
    }

    inline int32_t find(uint32_t cp) const noexcept {
        if (slots_.empty() || cp == 0) return -1;
        size_t idx = splitmix64(cp) & mask_;
        while (true) {
            const auto& s = slots_[idx];
            if (s.key == cp) return s.value;
            if (s.key == 0) return -1;
            idx = (idx + 1) & mask_;
        }
    }

private:
    std::vector<U32HashSlot> slots_;
    size_t mask_ = 0;
};

// ---------------------------------------------------------------------------
// Compact Prefix-Trie for LeftmostLongest added_tokens & SentencePiece guards
// ---------------------------------------------------------------------------

struct TrieEdge {
    uint8_t byte;
    int32_t child;
};

struct TrieNode {
    int32_t first_edge = -1;
    int32_t num_edges = 0;
    int32_t token_id = -1;     // >= 0 if terminal added_token
    uint8_t flags = 0;         // bit 0: special, bit 1: complex (lstrip/rstrip/single_word/normalized), bit 2: guard
};

static constexpr uint8_t kTrieFlagSpecial = 1 << 0;
static constexpr uint8_t kTrieFlagComplex = 1 << 1;
static constexpr uint8_t kTrieFlagGuard = 1 << 2;

class CompactPrefixTrie {
public:
    struct RawEntry {
        std::string bytes;
        int32_t token_id;
        uint8_t flags;
    };

    void build(const std::vector<RawEntry>& entries) {
        nodes_.clear();
        edges_.clear();
        std::memset(starter_bitmap_, 0, sizeof(starter_bitmap_));
        num_starters_ = 0;
        if (entries.empty()) return;

        struct BuildNode {
            std::vector<std::pair<uint8_t, int32_t>> children;
            int32_t token_id = -1;
            uint8_t flags = 0;
        };
        std::vector<BuildNode> bnodes(1);

        for (const auto& e : entries) {
            if (e.bytes.empty()) continue;
            uint8_t first = static_cast<uint8_t>(e.bytes[0]);
            starter_bitmap_[first >> 6] |= (1ULL << (first & 63));
            int32_t cur = 0;
            for (unsigned char ch : e.bytes) {
                int32_t nxt = -1;
                for (const auto& kv : bnodes[cur].children) {
                    if (kv.first == ch) {
                        nxt = kv.second;
                        break;
                    }
                }
                if (nxt < 0) {
                    nxt = static_cast<int32_t>(bnodes.size());
                    bnodes[cur].children.push_back({ch, nxt});
                    bnodes.emplace_back();
                }
                cur = nxt;
            }
            // If both a real added_token and a guard share exact bytes, preserve flags & token_id
            if (bnodes[cur].token_id < 0 && e.token_id >= 0) {
                bnodes[cur].token_id = e.token_id;
            }
            bnodes[cur].flags |= e.flags;
        }

        // Flatten into contiguous CSR arrays for cache locality
        nodes_.resize(bnodes.size());
        for (size_t i = 0; i < bnodes.size(); ++i) {
            auto& ch = bnodes[i].children;
            std::sort(ch.begin(), ch.end());
            nodes_[i].first_edge = static_cast<int32_t>(edges_.size());
            nodes_[i].num_edges = static_cast<int32_t>(ch.size());
            nodes_[i].token_id = bnodes[i].token_id;
            nodes_[i].flags = bnodes[i].flags;
            for (const auto& kv : ch) {
                edges_.push_back({kv.first, kv.second});
            }
        }

        // Collect starter bytes (fast SIMD path when <= 4 unique starters)
        int count = 0;
        for (int b = 0; b < 256; ++b) {
            if ((starter_bitmap_[b >> 6] >> (b & 63)) & 1ULL) {
                if (count < 4) starter_bytes_[count] = static_cast<uint8_t>(b);
                ++count;
            }
        }
        num_starters_ = count;
    }

    inline bool is_starter(uint8_t b) const noexcept {
        return ((starter_bitmap_[b >> 6] >> (b & 63)) & 1ULL) != 0;
    }

    struct Match {
        size_t length = 0;
        int32_t token_id = -1;
        uint8_t flags = 0;
    };

    inline Match longest_match(const uint8_t* p, size_t max_len, bool skip_special) const noexcept {
        Match best;
        if (nodes_.empty()) return best;
        int32_t cur = 0;
        for (size_t k = 0; k < max_len; ++k) {
            uint8_t b = p[k];
            const TrieNode& node = nodes_[cur];
            int32_t lo = node.first_edge;
            int32_t hi = lo + node.num_edges - 1;
            int32_t nxt = -1;
            if (node.num_edges <= 8) {
                for (int32_t e = lo; e <= hi; ++e) {
                    if (edges_[e].byte == b) {
                        nxt = edges_[e].child;
                        break;
                    }
                }
            } else {
                while (lo <= hi) {
                    int32_t mid = (lo + hi) >> 1;
                    uint8_t mb = edges_[mid].byte;
                    if (mb == b) {
                        nxt = edges_[mid].child;
                        break;
                    }
                    if (mb < b) lo = mid + 1;
                    else hi = mid - 1;
                }
            }
            if (nxt < 0) break;
            cur = nxt;
            const TrieNode& cn = nodes_[cur];
            if (cn.flags != 0 || cn.token_id >= 0) {
                bool is_guard = (cn.flags & kTrieFlagGuard) != 0;
                bool is_complex = (cn.flags & kTrieFlagComplex) != 0;
                bool is_special = (cn.flags & kTrieFlagSpecial) != 0;
                if (is_guard || is_complex || (cn.token_id >= 0 && !(skip_special && is_special))) {
                    best.length = k + 1;
                    best.token_id = cn.token_id;
                    best.flags = cn.flags;
                }
            }
        }
        return best;
    }

    const uint8_t* starter_bytes() const noexcept { return starter_bytes_; }
    int num_starters() const noexcept { return num_starters_; }
    const uint64_t* starter_bitmap() const noexcept { return starter_bitmap_; }
    bool empty() const noexcept { return nodes_.empty(); }

private:
    std::vector<TrieNode> nodes_;
    std::vector<TrieEdge> edges_;
    uint64_t starter_bitmap_[4]{};
    uint8_t starter_bytes_[4]{};
    int num_starters_ = 0;
};

// ---------------------------------------------------------------------------
// Fast zero-allocation streaming JSON parser for tokenizer.json
// ---------------------------------------------------------------------------

class FastJsonReader {
public:
    FastJsonReader(const char* data, size_t len) : p_(data), end_(data + len) {}

    inline void skip_ws() noexcept {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\r' || *p_ == '\n')) ++p_;
    }

    inline bool eof() const noexcept { return p_ >= end_; }
    inline char peek() const noexcept { return p_ < end_ ? *p_ : '\0'; }
    inline void advance() noexcept { if (p_ < end_) ++p_; }

    inline bool expect(char c) noexcept {
        skip_ws();
        if (p_ < end_ && *p_ == c) {
            ++p_;
            return true;
        }
        return false;
    }

    static inline int hex_val(char c) noexcept {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    }

    bool parse_hex4(uint32_t& out) noexcept {
        if (p_ + 4 > end_) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            int h = hex_val(p_[i]);
            if (h < 0) return false;
            v = (v << 4) | static_cast<uint32_t>(h);
        }
        p_ += 4;
        out = v;
        return true;
    }

    bool read_string(std::string& out) {
        skip_ws();
        if (p_ >= end_ || *p_ != '"') return false;
        ++p_;
        out.clear();
        const char* seg_start = p_;
        while (p_ < end_) {
            // Fast scan for quote or backslash
            const char* q = static_cast<const char*>(std::memchr(p_, '"', static_cast<size_t>(end_ - p_)));
            if (!q) return false;
            const char* bs = static_cast<const char*>(std::memchr(p_, '\\', static_cast<size_t>(q - p_)));
            if (!bs) {
                out.append(seg_start, static_cast<size_t>(q - seg_start));
                p_ = q + 1;
                return true;
            }
            out.append(seg_start, static_cast<size_t>(bs - seg_start));
            p_ = bs + 1;
            if (p_ >= end_) return false;
            char esc = *p_++;
            switch (esc) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!parse_hex4(cp)) return false;
                    if (cp >= 0xD800 && cp <= 0xDBFF) {
                        if (p_ + 2 <= end_ && p_[0] == '\\' && p_[1] == 'u') {
                            p_ += 2;
                            uint32_t low = 0;
                            if (!parse_hex4(low)) return false;
                            if (low >= 0xDC00 && low <= 0xDFFF) {
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
                            }
                        }
                    }
                    append_utf8_cp(out, cp);
                    break;
                }
                default:
                    return false;
            }
            seg_start = p_;
        }
        return false;
    }

    // Zero-copy string view when unescaped (98%+ of vocab/merge entries); falls back to scratch when escaped.
    bool read_string_view(std::string_view& out, std::string& scratch) {
        skip_ws();
        if (p_ >= end_ || *p_ != '"') return false;
        const char* start = p_ + 1;
        const char* q = static_cast<const char*>(std::memchr(start, '"', static_cast<size_t>(end_ - start)));
        if (!q) return false;
        const char* bs = static_cast<const char*>(std::memchr(start, '\\', static_cast<size_t>(q - start)));
        if (!bs) {
            out = std::string_view(start, static_cast<size_t>(q - start));
            p_ = q + 1;
            return true;
        }
        if (!read_string(scratch)) return false;
        out = scratch;
        return true;
    }

    bool read_int64(int64_t& out) noexcept {
        skip_ws();
        if (p_ >= end_) return false;
        bool neg = false;
        if (*p_ == '-') {
            neg = true;
            ++p_;
        }
        if (p_ >= end_ || *p_ < '0' || *p_ > '9') return false;
        int64_t val = 0;
        while (p_ < end_ && *p_ >= '0' && *p_ <= '9') {
            val = val * 10 + (*p_ - '0');
            ++p_;
        }
        out = neg ? -val : val;
        return true;
    }

    bool read_bool(bool& out) noexcept {
        skip_ws();
        if (p_ + 4 <= end_ && std::memcmp(p_, "true", 4) == 0) {
            p_ += 4;
            out = true;
            return true;
        }
        if (p_ + 5 <= end_ && std::memcmp(p_, "false", 5) == 0) {
            p_ += 5;
            out = false;
            return true;
        }
        return false;
    }

    bool read_null() noexcept {
        skip_ws();
        if (p_ + 4 <= end_ && std::memcmp(p_, "null", 4) == 0) {
            p_ += 4;
            return true;
        }
        return false;
    }

    bool skip_value() noexcept {
        skip_ws();
        if (p_ >= end_) return false;
        char c = *p_;
        if (c == '"') {
            ++p_;
            while (p_ < end_) {
                if (*p_ == '\\') {
                    p_ += 2;
                    continue;
                }
                if (*p_ == '"') {
                    ++p_;
                    return true;
                }
                ++p_;
            }
            return false;
        }
        if (c == '{' || c == '[') {
            int depth = 0;
            while (p_ < end_) {
                char ch = *p_++;
                if (ch == '"') {
                    while (p_ < end_) {
                        if (*p_ == '\\') {
                            p_ += 2;
                            continue;
                        }
                        if (*p_ == '"') {
                            ++p_;
                            break;
                        }
                        ++p_;
                    }
                } else if (ch == '{' || ch == '[') {
                    ++depth;
                } else if (ch == '}' || ch == ']') {
                    if (--depth == 0) return true;
                }
            }
            return false;
        }
        while (p_ < end_ && *p_ != ',' && *p_ != '}' && *p_ != ']' &&
               *p_ != ' ' && *p_ != '\t' && *p_ != '\r' && *p_ != '\n') {
            ++p_;
        }
        return true;
    }

    const char* ptr() const noexcept { return p_; }

private:
    const char* p_;
    const char* end_;
};

// Standard HuggingFace BPE split regex strings
static constexpr std::string_view kPatternO200K =
    R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
static constexpr std::string_view kPatternTekken =
    R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
static constexpr std::string_view kPatternQwen2 =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
static constexpr std::string_view kPatternCl100K =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
static constexpr std::string_view kPatternGpt2 =
    R"('s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+)";
static constexpr std::string_view kSpieceSpace = "\xe2\x96\x81";

// ---------------------------------------------------------------------------
// Compiled Universal BPE Model
// ---------------------------------------------------------------------------

struct NativeBpeModel {
    TokenizerMode mode = MODE_UNSUPPORTED;
    NormalizerKind normalizer = NORM_NONE;
    bool ignore_merges = false;
    bool byte_fallback = false;
    bool fuse_unk = false;
    bool fallback_non_ascii_all = false;
    bool has_complex_added = false;
    int32_t unk_id = -1;

    int32_t byte_to_id[256]{};
    int32_t byte_fallback_id[256]{};
    int32_t ascii_to_id[128]{};

    MergeHashTable merges;
    BytesToIdTable raw_vocab;       // Raw bytes -> id (used when ignore_merges == true)
    CodepointToIdTable spiece_cp;   // Non-ASCII UTF-8 codepoint -> id (for SentencePiece BPE)
    CompactPrefixTrie trie;         // Added tokens + SentencePiece crossing guards

    size_t vocab_size = 0;
    size_t merge_count = 0;
    size_t added_count = 0;

    bool compile_from_json(const char* json_bytes, size_t json_len) {
        mode = MODE_UNSUPPORTED;
        normalizer = NORM_NONE;
        for (int i = 0; i < 256; ++i) {
            byte_to_id[i] = -1;
            byte_fallback_id[i] = -1;
        }
        for (int i = 0; i < 128; ++i) ascii_to_id[i] = -1;

        // Pass 1: parse top-level keys of tokenizer.json
        FastJsonReader r(json_bytes, json_len);
        if (!r.expect('{')) return false;

        std::string pretok_regex;
        bool pretok_is_bytelevel_split = false;
        bool pretok_is_bytelevel_gpt2 = false;
        bool pretok_is_null = true;
        bool pretok_is_space_split = false;
        bool pretok_is_metaspace_never = false;
        bool pretok_ok = true;

        std::vector<CompactPrefixTrie::RawEntry> added_entries;
        std::vector<std::string> norm_spiece_added;

        std::string model_type;
        bool model_has_dropout = false;
        bool model_has_prefix_suffix = false;
        std::string unk_token;

        // Remember byte spans of vocab & merges so we parse them after knowing normalizer/pre_tokenizer
        const char* vocab_start = nullptr;
        const char* merges_start = nullptr;

        std::string key, tmp;
        while (true) {
            r.skip_ws();
            if (r.peek() == '}') {
                r.advance();
                break;
            }
            if (!r.read_string(key) || !r.expect(':')) return false;

            if (key == "normalizer") {
                if (!parse_normalizer(r)) return false;
            } else if (key == "pre_tokenizer") {
                if (!parse_pre_tokenizer(r, pretok_regex, pretok_is_bytelevel_split, pretok_is_bytelevel_gpt2,
                                         pretok_is_null, pretok_is_space_split, pretok_is_metaspace_never,
                                         pretok_ok)) {
                    return false;
                }
            } else if (key == "added_tokens") {
                if (!parse_added_tokens(r, added_entries, norm_spiece_added)) return false;
            } else if (key == "model") {
                if (!parse_model_header(r, model_type, model_has_dropout, model_has_prefix_suffix, unk_token,
                                        vocab_start, merges_start)) {
                    return false;
                }
            } else {
                if (!r.skip_value()) return false;
            }
            r.skip_ws();
            if (r.peek() == ',') r.advance();
        }

        if (model_type != "BPE" || model_has_dropout || model_has_prefix_suffix || !vocab_start || !merges_start) {
            mode = MODE_UNSUPPORTED;
            return true;
        }
        if (normalizer == NORM_UNSUPPORTED || !pretok_ok) {
            mode = MODE_UNSUPPORTED;
            return true;
        }

        // Determine tokenizer mode dynamically from normalizer + pre_tokenizer
        if (normalizer == NORM_NONE || normalizer == NORM_NFC) {
            if (pretok_is_bytelevel_split) {
                if (pretok_regex == kPatternO200K) mode = MODE_BYTELEVEL_O200K;
                else if (pretok_regex == kPatternTekken) mode = MODE_BYTELEVEL_TEKKEN;
                else if (pretok_regex == kPatternQwen2) mode = MODE_BYTELEVEL_QWEN2;
                else if (pretok_regex == kPatternCl100K) mode = MODE_BYTELEVEL_CL100K;
                else if (pretok_regex == kPatternGpt2) mode = MODE_BYTELEVEL_GPT2;
                else {
                    mode = MODE_UNSUPPORTED;
                    return true;
                }
            } else if (pretok_is_bytelevel_gpt2) {
                mode = MODE_BYTELEVEL_GPT2;
            } else {
                mode = MODE_UNSUPPORTED;
                return true;
            }
        } else if (normalizer == NORM_REPLACE_SPACE_SPIECE) {
            if (pretok_is_null || pretok_is_space_split || pretok_is_metaspace_never) {
                if (fuse_unk && !byte_fallback) {
                    mode = MODE_UNSUPPORTED;
                    return true;
                }
                mode = MODE_SPIECE_ASCII;  // May downgrade to MODE_SPIECE_FULL during vocab scan
            } else {
                mode = MODE_UNSUPPORTED;
                return true;
            }
        } else {
            mode = MODE_UNSUPPORTED;
            return true;
        }

        if (normalizer == NORM_NFC) {
            for (const auto& e : added_entries) {
                if (e.flags & kTrieFlagComplex) {
                    for (unsigned char ch : e.bytes) {
                        if (ch >= 0x80) {
                            fallback_non_ascii_all = true;
                            break;
                        }
                    }
                }
            }
        }

        // Parse vocab into temporary exact UTF-8 table + permanent runtime tables
        const bool is_spiece = (mode == MODE_SPIECE_ASCII || mode == MODE_SPIECE_FULL);
        const size_t est_vocab = std::max<size_t>(4096, std::min<size_t>(300000, json_len / 70));
        BytesToIdTable utf8_vocab;
        utf8_vocab.init(est_vocab, est_vocab * 10);
        if (ignore_merges) {
            raw_vocab.init(est_vocab, est_vocab * 10);
        }
        if (is_spiece) {
            spiece_cp.init(65536);
        }

        std::vector<std::string> spiece_guards;
        bool spiece_ascii_ok = true;
        {
            FastJsonReader vr(vocab_start, static_cast<size_t>((json_bytes + json_len) - vocab_start));
            if (!vr.expect('{')) return false;
            std::string_view tok;
            std::string tok_scratch;
            std::string raw_buf;
            int64_t id_val = 0;
            while (true) {
                vr.skip_ws();
                if (vr.peek() == '}') {
                    vr.advance();
                    break;
                }
                if (!vr.read_string_view(tok, tok_scratch) || !vr.expect(':') || !vr.read_int64(id_val)) return false;
                int32_t id = static_cast<int32_t>(id_val);
                utf8_vocab.insert(reinterpret_cast<const uint8_t*>(tok.data()), tok.size(), id);
                ++vocab_size;

                if (!unk_token.empty() && tok == unk_token) {
                    unk_id = id;
                }

                if (!is_spiece) {
                    if (bytelevel_str_to_raw(reinterpret_cast<const uint8_t*>(tok.data()), tok.size(), raw_buf)) {
                        if (raw_buf.size() == 1) {
                            byte_to_id[static_cast<uint8_t>(raw_buf[0])] = id;
                        }
                        if (ignore_merges) {
                            raw_vocab.insert(reinterpret_cast<const uint8_t*>(raw_buf.data()), raw_buf.size(), id);
                        }
                    }
                } else {
                    // SentencePiece BPE vocab analysis (space maps solely to U+2581)
                    if (tok.size() == 1 && static_cast<uint8_t>(tok[0]) < 128 && tok[0] != ' ') {
                        ascii_to_id[static_cast<uint8_t>(tok[0])] = id;
                    } else if (tok == kSpieceSpace) {
                        ascii_to_id[static_cast<uint8_t>(' ')] = id;
                    } else if (tok.size() == 6 && tok[0] == '<' && tok[1] == '0' && tok[2] == 'x' && tok[5] == '>') {
                        int hi = FastJsonReader::hex_val(tok[3]);
                        int lo = FastJsonReader::hex_val(tok[4]);
                        if (hi >= 0 && lo >= 0) {
                            byte_fallback_id[(hi << 4) | lo] = id;
                        }
                    } else {
                        // Single non-ASCII UTF-8 codepoint check
                        size_t p0 = 0;
                        uint32_t cp = 0;
                        if (decode_utf8_cp(reinterpret_cast<const uint8_t*>(tok.data()), tok.size(), p0, cp) &&
                            p0 == tok.size() && cp >= 128) {
                            spiece_cp.insert(cp, id);
                        }
                    }

                    // Check if token crosses ▁ (past leading ▁) or \n (other than pure runs)
                    bool pure_spiece = !tok.empty();
                    for (size_t pos = 0; pos < tok.size();) {
                        if (pos + 3 <= tok.size() && std::memcmp(tok.data() + pos, kSpieceSpace.data(), 3) == 0) {
                            pos += 3;
                        } else {
                            pure_spiece = false;
                            break;
                        }
                    }
                    bool crosses_space = false;
                    if (!pure_spiece) {
                        size_t search_from = (tok.size() >= 3 && std::memcmp(tok.data(), kSpieceSpace.data(), 3) == 0) ? 3 : 0;
                        if (tok.find(kSpieceSpace, search_from) != std::string::npos) {
                            crosses_space = true;
                        }
                    }
                    bool pure_nl = !tok.empty();
                    bool has_nl = false;
                    for (char ch : tok) {
                        if (ch == '\n') has_nl = true;
                        else pure_nl = false;
                    }
                    bool crosses_nl = has_nl && tok.size() > 1 && !pure_nl;

                    if (crosses_space || crosses_nl) {
                        // Replace ▁ with ' ' to form guard string
                        std::string guard;
                        guard.reserve(tok.size());
                        for (size_t pos = 0; pos < tok.size();) {
                            if (pos + 3 <= tok.size() && std::memcmp(tok.data() + pos, kSpieceSpace.data(), 3) == 0) {
                                guard.push_back(' ');
                                pos += 3;
                            } else {
                                guard.push_back(tok[pos++]);
                            }
                        }
                        spiece_guards.push_back(std::move(guard));
                        if (spiece_guards.size() > 64) {
                            mode = MODE_UNSUPPORTED;
                            return true;
                        }
                    } else if (spiece_ascii_ok && tok.size() > 1 && tok[0] != '<' && tok[0] != '[') {
                        size_t off = (tok.size() >= 3 && std::memcmp(tok.data(), kSpieceSpace.data(), 3) == 0) ? 3 : 0;
                        if (tok.size() - off > 1) {
                            bool all_ascii = true;
                            bool has_alpha = false;
                            bool has_non_alpha = false;
                            bool has_digit = false;
                            for (size_t j = off; j < tok.size(); ++j) {
                                uint8_t b = static_cast<uint8_t>(tok[j]);
                                if (b >= 128) {
                                    all_ascii = false;
                                    break;
                                }
                                if ((b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z')) has_alpha = true;
                                else {
                                    has_non_alpha = true;
                                    if (b >= '0' && b <= '9') has_digit = true;
                                }
                            }
                            if (all_ascii && ((has_alpha && has_non_alpha) || has_digit)) {
                                spiece_ascii_ok = false;
                            }
                        }
                    }

                    if (ignore_merges) {
                        std::string raw_sp;
                        raw_sp.reserve(tok.size());
                        for (size_t pos = 0; pos < tok.size();) {
                            if (pos + 3 <= tok.size() && std::memcmp(tok.data() + pos, kSpieceSpace.data(), 3) == 0) {
                                raw_sp.push_back(' ');
                                pos += 3;
                            } else {
                                raw_sp.push_back(tok[pos++]);
                            }
                        }
                        raw_vocab.insert(reinterpret_cast<const uint8_t*>(raw_sp.data()), raw_sp.size(), id);
                    }
                }

                vr.skip_ws();
                if (vr.peek() == ',') vr.advance();
            }
        }

        // Verify base symbol tables are complete
        if (!is_spiece) {
            for (int b = 0; b < 256; ++b) {
                if (byte_to_id[b] < 0) {
                    mode = MODE_UNSUPPORTED;
                    return true;
                }
            }
        } else {
            mode = spiece_ascii_ok ? MODE_SPIECE_ASCII : MODE_SPIECE_FULL;
            if (ascii_to_id[static_cast<uint8_t>(' ')] < 0) {
                mode = MODE_UNSUPPORTED;
                return true;
            }
            for (int b = 0; b < 128; ++b) {
                if (ascii_to_id[b] < 0) {
                    if (byte_fallback && byte_fallback_id[b] >= 0) {
                        ascii_to_id[b] = byte_fallback_id[b];
                    } else if (unk_id >= 0) {
                        ascii_to_id[b] = unk_id;
                    } else {
                        mode = MODE_UNSUPPORTED;
                        return true;
                    }
                }
            }
            for (const auto& g : spiece_guards) {
                added_entries.push_back({g, -1, kTrieFlagGuard});
            }
            for (const auto& g : norm_spiece_added) {
                added_entries.push_back({g, -1, kTrieFlagGuard});
            }
        }

        // Parse merges into flat open-addressed MergeHashTable
        {
            // Estimate merge count quickly by counting newlines/commas? Or load into vector of pairs then size hash table.
            std::vector<std::pair<uint64_t, int32_t>> parsed_merges;
            parsed_merges.reserve(vocab_size * 2);

            FastJsonReader mr(merges_start, static_cast<size_t>((json_bytes + json_len) - merges_start));
            if (!mr.expect('[')) return false;
            std::string_view left_v, right_v, pair_v;
            std::string left_scratch, right_scratch, merged_s;
            merged_s.reserve(64);
            while (true) {
                mr.skip_ws();
                char c = mr.peek();
                if (c == ']') {
                    mr.advance();
                    break;
                }
                if (c == '[') {
                    mr.advance();
                    if (!mr.read_string_view(left_v, left_scratch) || !mr.expect(',') ||
                        !mr.read_string_view(right_v, right_scratch) || !mr.expect(']')) {
                        return false;
                    }
                } else if (c == '"') {
                    if (!mr.read_string_view(pair_v, left_scratch)) return false;
                    size_t sp = pair_v.find(' ');
                    if (sp == std::string_view::npos) return false;
                    left_v = pair_v.substr(0, sp);
                    right_v = pair_v.substr(sp + 1);
                } else {
                    return false;
                }

                int32_t id_l = utf8_vocab.find(reinterpret_cast<const uint8_t*>(left_v.data()), left_v.size());
                int32_t id_r = utf8_vocab.find(reinterpret_cast<const uint8_t*>(right_v.data()), right_v.size());
                if (id_l >= 0 && id_r >= 0) {
                    merged_s.clear();
                    merged_s.append(left_v.data(), left_v.size());
                    merged_s.append(right_v.data(), right_v.size());
                    int32_t id_m = utf8_vocab.find(reinterpret_cast<const uint8_t*>(merged_s.data()), merged_s.size());
                    if (id_m >= 0) {
                        uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(id_l)) << 32) |
                                       static_cast<uint32_t>(id_r);
                        parsed_merges.push_back({key, id_m});
                    }
                }

                mr.skip_ws();
                if (mr.peek() == ',') mr.advance();
            }

            merge_count = parsed_merges.size();
            merges.init(merge_count);
            for (uint32_t rank = 0; rank < static_cast<uint32_t>(parsed_merges.size()); ++rank) {
                int32_t id_l = static_cast<int32_t>(parsed_merges[rank].first >> 32);
                int32_t id_r = static_cast<int32_t>(parsed_merges[rank].first & 0xFFFFFFFFU);
                merges.insert_if_absent(id_l, id_r, rank, parsed_merges[rank].second);
            }
        }

        added_count = added_entries.size();
        trie.build(added_entries);
        return true;
    }

private:
    bool parse_normalizer(FastJsonReader& r) {
        r.skip_ws();
        if (r.peek() == 'n') {
            if (!r.read_null()) return false;
            normalizer = NORM_NONE;
            return true;
        }
        if (!r.expect('{')) return false;
        std::string type, content, pat_str;
        bool has_pat_str = false;
        int extra_fields = 0;
        std::string k;
        while (true) {
            r.skip_ws();
            if (r.peek() == '}') {
                r.advance();
                break;
            }
            if (!r.read_string(k) || !r.expect(':')) return false;
            if (k == "type") {
                if (!r.read_string(type)) return false;
            } else if (k == "content") {
                if (!r.read_string(content)) return false;
            } else if (k == "pattern") {
                if (!parse_pattern_string(r, pat_str, has_pat_str)) return false;
            } else {
                ++extra_fields;
                if (!r.skip_value()) return false;
            }
            r.skip_ws();
            if (r.peek() == ',') r.advance();
        }
        if (type == "NFC" && extra_fields == 0) {
            normalizer = NORM_NFC;
        } else if (type == "Replace" && has_pat_str && pat_str == " " && content == kSpieceSpace && extra_fields == 0) {
            normalizer = NORM_REPLACE_SPACE_SPIECE;
        } else {
            normalizer = NORM_UNSUPPORTED;
        }
        return true;
    }

    static bool parse_pattern_string(FastJsonReader& r, std::string& out_str, bool& is_string_pat) {
        is_string_pat = false;
        if (!r.expect('{')) return false;
        std::string k;
        while (true) {
            r.skip_ws();
            if (r.peek() == '}') {
                r.advance();
                break;
            }
            if (!r.read_string(k) || !r.expect(':')) return false;
            if (k == "String") {
                if (!r.read_string(out_str)) return false;
                is_string_pat = true;
            } else {
                if (!r.skip_value()) return false;
            }
            r.skip_ws();
            if (r.peek() == ',') r.advance();
        }
        return true;
    }

    static bool parse_split_obj(
        FastJsonReader& r, std::string& out_regex, std::string& out_str, bool& is_regex, bool& is_str,
        std::string& behavior, bool& invert
    ) {
        is_regex = false;
        is_str = false;
        invert = false;
        behavior.clear();
        std::string k;
        while (true) {
            r.skip_ws();
            if (r.peek() == '}') {
                r.advance();
                break;
            }
            if (!r.read_string(k) || !r.expect(':')) return false;
            if (k == "behavior") {
                if (!r.read_string(behavior)) return false;
            } else if (k == "invert") {
                if (!r.read_bool(invert)) return false;
            } else if (k == "pattern") {
                if (!r.expect('{')) return false;
                std::string pk;
                while (true) {
                    r.skip_ws();
                    if (r.peek() == '}') {
                        r.advance();
                        break;
                    }
                    if (!r.read_string(pk) || !r.expect(':')) return false;
                    if (pk == "Regex") {
                        if (!r.read_string(out_regex)) return false;
                        is_regex = true;
                    } else if (pk == "String") {
                        if (!r.read_string(out_str)) return false;
                        is_str = true;
                    } else {
                        if (!r.skip_value()) return false;
                    }
                    r.skip_ws();
                    if (r.peek() == ',') r.advance();
                }
            } else {
                if (!r.skip_value()) return false;
            }
            r.skip_ws();
            if (r.peek() == ',') r.advance();
        }
        return true;
    }

    static bool parse_pre_tokenizer(
        FastJsonReader& r,
        std::string& out_regex,
        bool& is_bytelevel_split,
        bool& is_bytelevel_gpt2,
        bool& is_null,
        bool& is_space_split,
        bool& is_metaspace_never,
        bool& pretok_ok
    ) {
        r.skip_ws();
        is_null = false;
        if (r.peek() == 'n') {
            if (!r.read_null()) return false;
            is_null = true;
            return true;
        }
        if (!r.expect('{')) return false;
        std::string type;
        std::string k;
        // Read top-level pre_tokenizer object
        bool add_prefix_space = false;
        bool use_regex = true;
        std::string replacement, prepend_scheme;
        bool split_invert = false;
        std::string split_behavior, split_regex, split_str;
        bool split_is_str = false;

        struct SubPre {
            std::string type;
            std::string regex;
            std::string behavior;
            bool invert = false;
            bool is_regex = false;
            bool add_prefix_space = false;
            bool use_regex = false;
        };
        std::vector<SubPre> seq_parts;

        while (true) {
            r.skip_ws();
            if (r.peek() == '}') {
                r.advance();
                break;
            }
            if (!r.read_string(k) || !r.expect(':')) return false;
            if (k == "type") {
                if (!r.read_string(type)) return false;
            } else if (k == "add_prefix_space") {
                if (!r.read_bool(add_prefix_space)) return false;
            } else if (k == "use_regex") {
                if (!r.read_bool(use_regex)) return false;
            } else if (k == "replacement") {
                if (!r.read_string(replacement)) return false;
            } else if (k == "prepend_scheme") {
                if (!r.read_string(prepend_scheme)) return false;
            } else if (k == "behavior") {
                if (!r.read_string(split_behavior)) return false;
            } else if (k == "invert") {
                if (!r.read_bool(split_invert)) return false;
            } else if (k == "pattern") {
                if (!r.expect('{')) return false;
                std::string pk;
                while (true) {
                    r.skip_ws();
                    if (r.peek() == '}') {
                        r.advance();
                        break;
                    }
                    if (!r.read_string(pk) || !r.expect(':')) return false;
                    if (pk == "Regex") {
                        if (!r.read_string(split_regex)) return false;
                    } else if (pk == "String") {
                        if (!r.read_string(split_str)) return false;
                        split_is_str = true;
                    } else {
                        if (!r.skip_value()) return false;
                    }
                    r.skip_ws();
                    if (r.peek() == ',') r.advance();
                }
            } else if (k == "pretokenizers") {
                if (!r.expect('[')) return false;
                while (true) {
                    r.skip_ws();
                    if (r.peek() == ']') {
                        r.advance();
                        break;
                    }
                    if (!r.expect('{')) return false;
                    SubPre sp;
                    std::string sk;
                    while (true) {
                        r.skip_ws();
                        if (r.peek() == '}') {
                            r.advance();
                            break;
                        }
                        if (!r.read_string(sk) || !r.expect(':')) return false;
                        if (sk == "type") {
                            if (!r.read_string(sp.type)) return false;
                        } else if (sk == "behavior") {
                            if (!r.read_string(sp.behavior)) return false;
                        } else if (sk == "invert") {
                            if (!r.read_bool(sp.invert)) return false;
                        } else if (sk == "add_prefix_space") {
                            if (!r.read_bool(sp.add_prefix_space)) return false;
                        } else if (sk == "use_regex") {
                            if (!r.read_bool(sp.use_regex)) return false;
                        } else if (sk == "pattern") {
                            if (!r.expect('{')) return false;
                            std::string pk;
                            while (true) {
                                r.skip_ws();
                                if (r.peek() == '}') {
                                    r.advance();
                                    break;
                                }
                                if (!r.read_string(pk) || !r.expect(':')) return false;
                                if (pk == "Regex") {
                                    if (!r.read_string(sp.regex)) return false;
                                    sp.is_regex = true;
                                } else {
                                    if (!r.skip_value()) return false;
                                }
                                r.skip_ws();
                                if (r.peek() == ',') r.advance();
                            }
                        } else {
                            if (!r.skip_value()) return false;
                        }
                        r.skip_ws();
                        if (r.peek() == ',') r.advance();
                    }
                    seq_parts.push_back(std::move(sp));
                    r.skip_ws();
                    if (r.peek() == ',') r.advance();
                }
            } else {
                if (!r.skip_value()) return false;
            }
            r.skip_ws();
            if (r.peek() == ',') r.advance();
        }

        if (type == "Sequence" && seq_parts.size() == 2) {
            const auto& p0 = seq_parts[0];
            const auto& p1 = seq_parts[1];
            if (p0.type == "Split" && p0.behavior == "Isolated" && !p0.invert && p0.is_regex &&
                p1.type == "ByteLevel" && !p1.add_prefix_space && !p1.use_regex) {
                is_bytelevel_split = true;
                out_regex = p0.regex;
                return true;
            }
        } else if (type == "ByteLevel" && !add_prefix_space && use_regex) {
            is_bytelevel_gpt2 = true;
            return true;
        } else if (type == "Split" && !split_invert && split_is_str && split_str == " ") {
            is_space_split = true;
            return true;
        } else if (type == "Metaspace" && replacement == kSpieceSpace && prepend_scheme == "never") {
            is_metaspace_never = true;
            return true;
        }
        pretok_ok = false;
        return true;
    }

    bool parse_added_tokens(
        FastJsonReader& r,
        std::vector<CompactPrefixTrie::RawEntry>& out_entries,
        std::vector<std::string>& norm_spiece_guards
    ) {
        if (!r.expect('[')) return false;
        std::string k, content;
        while (true) {
            r.skip_ws();
            if (r.peek() == ']') {
                r.advance();
                break;
            }
            if (!r.expect('{')) return false;
            int64_t id = -1;
            content.clear();
            bool single_word = false, lstrip = false, rstrip = false, normalized = false, special = false;
            while (true) {
                r.skip_ws();
                if (r.peek() == '}') {
                    r.advance();
                    break;
                }
                if (!r.read_string(k) || !r.expect(':')) return false;
                if (k == "id") {
                    if (!r.read_int64(id)) return false;
                } else if (k == "content") {
                    if (!r.read_string(content)) return false;
                } else if (k == "single_word") {
                    if (!r.read_bool(single_word)) return false;
                } else if (k == "lstrip") {
                    if (!r.read_bool(lstrip)) return false;
                } else if (k == "rstrip") {
                    if (!r.read_bool(rstrip)) return false;
                } else if (k == "normalized") {
                    if (!r.read_bool(normalized)) return false;
                } else if (k == "special") {
                    if (!r.read_bool(special)) return false;
                } else {
                    if (!r.skip_value()) return false;
                }
                r.skip_ws();
                if (r.peek() == ',') r.advance();
            }
            if (!content.empty() && id >= 0) {
                uint8_t flags = 0;
                if (special) flags |= kTrieFlagSpecial;
                if (single_word || lstrip || rstrip || normalized) {
                    flags |= kTrieFlagComplex;
                    has_complex_added = true;
                }
                if (normalized && content.find(kSpieceSpace) != std::string::npos) {
                    std::string g;
                    g.reserve(content.size());
                    for (size_t pos = 0; pos < content.size();) {
                        if (pos + 3 <= content.size() && std::memcmp(content.data() + pos, kSpieceSpace.data(), 3) == 0) {
                            g.push_back(' ');
                            pos += 3;
                        } else {
                            g.push_back(content[pos++]);
                        }
                    }
                    norm_spiece_guards.push_back(std::move(g));
                }
                out_entries.push_back({content, static_cast<int32_t>(id), flags});
            }
            r.skip_ws();
            if (r.peek() == ',') r.advance();
        }
        return true;
    }

    bool parse_model_header(
        FastJsonReader& r,
        std::string& model_type,
        bool& has_dropout,
        bool& has_prefix_suffix,
        std::string& unk_token,
        const char*& vocab_start,
        const char*& merges_start
    ) {
        if (!r.expect('{')) return false;
        std::string k, tmp;
        while (true) {
            r.skip_ws();
            if (r.peek() == '}') {
                r.advance();
                break;
            }
            if (!r.read_string(k) || !r.expect(':')) return false;
            r.skip_ws();
            if (k == "type") {
                if (!r.read_string(model_type)) return false;
            } else if (k == "dropout") {
                if (r.peek() == 'n') {
                    if (!r.read_null()) return false;
                } else {
                    has_dropout = true;
                    if (!r.skip_value()) return false;
                }
            } else if (k == "continuing_subword_prefix" || k == "end_of_word_suffix") {
                if (r.peek() == 'n') {
                    if (!r.read_null()) return false;
                } else if (r.peek() == '"') {
                    if (!r.read_string(tmp)) return false;
                    if (!tmp.empty()) has_prefix_suffix = true;
                } else {
                    has_prefix_suffix = true;
                    if (!r.skip_value()) return false;
                }
            } else if (k == "unk_token") {
                if (r.peek() == 'n') {
                    if (!r.read_null()) return false;
                } else if (r.peek() == '"') {
                    if (!r.read_string(unk_token)) return false;
                } else {
                    if (!r.skip_value()) return false;
                }
            } else if (k == "ignore_merges") {
                if (!r.read_bool(ignore_merges)) return false;
            } else if (k == "byte_fallback") {
                if (!r.read_bool(byte_fallback)) return false;
            } else if (k == "fuse_unk") {
                if (!r.read_bool(fuse_unk)) return false;
            } else if (k == "vocab") {
                vocab_start = r.ptr();
                if (!r.skip_value()) return false;
            } else if (k == "merges") {
                merges_start = r.ptr();
                if (!r.skip_value()) return false;
            } else {
                if (!r.skip_value()) return false;
            }
            r.skip_ws();
            if (r.peek() == ',') r.advance();
        }
        return true;
    }
};

// ---------------------------------------------------------------------------
// Ephemeral Per-Call Thread-Local L1 Word Cache + Zero-Allocation BPE Merger
// ---------------------------------------------------------------------------

struct EphemeralWordSlot {
    uint64_t tag;         // key_len <= 8: exact zero-padded 8-byte key; else: 64-bit hash
    uint32_t val_or_off;  // val_len == 1: token_id directly; else: offset in val_arena
    uint32_t key_off;     // used only when key_len > 8
    uint16_t key_len;     // 0 = empty slot
    uint16_t val_len;
};

struct MergeHeapItem {
    uint64_t key;  // (rank << 32) | pos
};

struct ThreadBpeScratch {
    // Ephemeral L1 word cache — freshly zeroed on every tokenize call (zero cross-run state!).
    std::vector<EphemeralWordSlot> cache;
    std::vector<uint8_t> key_arena;
    std::vector<int32_t> val_arena;

    // Reusable zero-allocation BPE arena for long pieces (> 64 symbols)
    std::vector<int32_t> sym;
    std::vector<int32_t> prev;
    std::vector<int32_t> next;
    std::vector<uint64_t> heap;  // binary min-heap of ((rank << 32) | pos)
    std::vector<int32_t> piece_out;

    ThreadBpeScratch() {
        cache.resize(kL1CacheSlots);
        key_arena.reserve(1 << 18);
        val_arena.reserve(1 << 16);
        sym.reserve(256);
        prev.reserve(256);
        next.reserve(256);
        heap.reserve(512);
        piece_out.reserve(64);
    }

    // Explicitly zeroed at the start of every call: 100% ephemeral, zero cross-call state.
    void reset_ephemeral_cache() noexcept {
        std::memset(cache.data(), 0, cache.size() * sizeof(EphemeralWordSlot));
        key_arena.clear();
        val_arena.clear();
    }
};

static inline void heap_push(std::vector<uint64_t>& h, uint64_t val) {
    h.push_back(val);
    size_t i = h.size() - 1;
    while (i > 0) {
        size_t parent = (i - 1) >> 1;
        if (h[parent] <= val) break;
        h[i] = h[parent];
        i = parent;
    }
    h[i] = val;
}

static inline uint64_t heap_pop(std::vector<uint64_t>& h) noexcept {
    uint64_t top = h[0];
    uint64_t last = h.back();
    h.pop_back();
    const size_t n = h.size();
    if (n > 0) {
        size_t i = 0;
        while (true) {
            size_t l = (i << 1) + 1;
            if (l >= n) break;
            size_t r = l + 1;
            size_t best = (r < n && h[r] < h[l]) ? r : l;
            if (last <= h[best]) break;
            h[i] = h[best];
            i = best;
        }
        h[i] = last;
    }
    return top;
}

// Zero-allocation stack fast path for pieces <= 24 symbols (98%+ of BPE cache misses),
// exact min-heap arena path for longer pieces. Exact HF tokenizers (rank, pos) tie-breaking.
static inline void run_bpe_merges(
    const NativeBpeModel& model,
    int32_t* syms,
    int32_t n,
    ThreadBpeScratch& sc,
    std::vector<int32_t>& out
) {
    out.clear();
    if (n <= 0) return;
    if (n == 1) {
        out.push_back(syms[0]);
        return;
    }

    const auto& merges = model.merges;
    if (n <= 24) {
        // Stack doubly-linked array + cached pair ranks: zero heap touches!
        int32_t prev_s[24];
        int32_t next_s[24];
        uint32_t rank_s[24];
        int32_t merged_s[24];

        for (int32_t i = 0; i < n; ++i) {
            prev_s[i] = i - 1;
            next_s[i] = (i + 1 < n) ? (i + 1) : -1;
        }
        for (int32_t i = 0; i < n - 1; ++i) {
            uint32_t rk = UINT32_MAX;
            int32_t mg = -1;
            if (merges.find(syms[i], syms[i + 1], rk, mg)) {
                rank_s[i] = rk;
                merged_s[i] = mg;
            } else {
                rank_s[i] = UINT32_MAX;
                merged_s[i] = -1;
            }
        }
        rank_s[n - 1] = UINT32_MAX;

        while (true) {
            uint32_t best_rk = UINT32_MAX;
            int32_t best_i = -1;
            for (int32_t i = 0; i >= 0; i = next_s[i]) {
                if (rank_s[i] < best_rk) {
                    best_rk = rank_s[i];
                    best_i = i;
                }
            }
            if (best_i < 0) break;

            int32_t right = next_s[best_i];
            int32_t after = next_s[right];
            syms[best_i] = merged_s[best_i];
            next_s[best_i] = after;
            if (after >= 0) prev_s[after] = best_i;

            int32_t before = prev_s[best_i];
            if (before >= 0) {
                uint32_t rk = UINT32_MAX;
                int32_t mg = -1;
                if (merges.find(syms[before], syms[best_i], rk, mg)) {
                    rank_s[before] = rk;
                    merged_s[before] = mg;
                } else {
                    rank_s[before] = UINT32_MAX;
                }
            }
            if (after >= 0) {
                uint32_t rk = UINT32_MAX;
                int32_t mg = -1;
                if (merges.find(syms[best_i], syms[after], rk, mg)) {
                    rank_s[best_i] = rk;
                    merged_s[best_i] = mg;
                } else {
                    rank_s[best_i] = UINT32_MAX;
                }
            } else {
                rank_s[best_i] = UINT32_MAX;
            }
        }

        for (int32_t i = 0; i >= 0; i = next_s[i]) {
            out.push_back(syms[i]);
        }
        return;
    }

    // General O(n log n) min-heap path on thread-local reusable arenas
    sc.prev.resize(static_cast<size_t>(n));
    sc.next.resize(static_cast<size_t>(n));
    sc.heap.clear();
    for (int32_t i = 0; i < n; ++i) {
        sc.prev[i] = i - 1;
        sc.next[i] = (i + 1 < n) ? (i + 1) : -1;
    }
    for (int32_t i = 0; i < n - 1; ++i) {
        uint32_t rk = 0;
        int32_t mg = -1;
        if (merges.find(syms[i], syms[i + 1], rk, mg)) {
            heap_push(sc.heap, (static_cast<uint64_t>(rk) << 32) | static_cast<uint32_t>(i));
        }
    }

    while (!sc.heap.empty()) {
        uint64_t top = heap_pop(sc.heap);
        uint32_t expected_rk = static_cast<uint32_t>(top >> 32);
        int32_t pos = static_cast<int32_t>(top & 0xFFFFFFFFU);
        if (syms[pos] < 0) continue;
        int32_t right = sc.next[pos];
        if (right < 0 || syms[right] < 0) continue;

        uint32_t actual_rk = 0;
        int32_t mg = -1;
        if (!merges.find(syms[pos], syms[right], actual_rk, mg) || actual_rk != expected_rk) {
            continue;
        }

        int32_t after = sc.next[right];
        syms[pos] = mg;
        syms[right] = -1;
        sc.next[pos] = after;
        if (after >= 0) sc.prev[after] = pos;

        int32_t before = sc.prev[pos];
        if (before >= 0) {
            uint32_t rk = 0;
            int32_t nmg = -1;
            if (merges.find(syms[before], syms[pos], rk, nmg)) {
                heap_push(sc.heap, (static_cast<uint64_t>(rk) << 32) | static_cast<uint32_t>(before));
            }
        }
        if (after >= 0) {
            uint32_t rk = 0;
            int32_t nmg = -1;
            if (merges.find(syms[pos], syms[after], rk, nmg)) {
                heap_push(sc.heap, (static_cast<uint64_t>(rk) << 32) | static_cast<uint32_t>(pos));
            }
        }
    }

    for (int32_t i = 0; i >= 0; i = sc.next[i]) {
        if (syms[i] >= 0) out.push_back(syms[i]);
    }
}

// Encode one ByteLevel raw-byte piece using L1 cache -> ignore_merges vocab -> stack BPE
static inline void encode_bytelevel_piece(
    const NativeBpeModel& model,
    const uint8_t* p,
    size_t len,
    ThreadBpeScratch& sc,
    std::vector<int32_t>& dst
) {
    if (len == 0) return;
    if (len == 1) {
        dst.push_back(model.byte_to_id[p[0]]);
        return;
    }

    // Fast path 1: inline 8-byte key L1 cache lookup (zero memcmp, zero key_arena!)
    if (len <= kMaxInlineCacheWordLen) {
        uint64_t raw = load_padded_u64(p, len);
        uint32_t slot_idx = static_cast<uint32_t>(splitmix64(raw ^ (static_cast<uint64_t>(len) << 56))) & kL1CacheMask;
        EphemeralWordSlot& slot = sc.cache[slot_idx];
        if (slot.key_len == len && slot.tag == raw) {
            if (slot.val_len == 1) {
                dst.push_back(static_cast<int32_t>(slot.val_or_off));
            } else {
                const int32_t* vp = sc.val_arena.data() + slot.val_or_off;
                dst.insert(dst.end(), vp, vp + slot.val_len);
            }
            return;
        }

        // Cache miss: check direct raw vocab if ignore_merges == true
        if (model.ignore_merges) {
            int32_t direct = model.raw_vocab.find(p, len);
            if (direct >= 0) {
                slot.tag = raw;
                slot.val_or_off = static_cast<uint32_t>(direct);
                slot.key_len = static_cast<uint16_t>(len);
                slot.val_len = 1;
                dst.push_back(direct);
                return;
            }
        }

        int32_t syms[8];
        for (size_t i = 0; i < len; ++i) syms[i] = model.byte_to_id[p[i]];
        run_bpe_merges(model, syms, static_cast<int32_t>(len), sc, sc.piece_out);

        const size_t n_out = sc.piece_out.size();
        if (n_out == 1) {
            slot.tag = raw;
            slot.val_or_off = static_cast<uint32_t>(sc.piece_out[0]);
            slot.key_len = static_cast<uint16_t>(len);
            slot.val_len = 1;
            dst.push_back(sc.piece_out[0]);
        } else {
            if (sc.val_arena.size() + n_out < (1U << 28)) {
                uint32_t voff = static_cast<uint32_t>(sc.val_arena.size());
                sc.val_arena.insert(sc.val_arena.end(), sc.piece_out.begin(), sc.piece_out.end());
                slot.tag = raw;
                slot.val_or_off = voff;
                slot.key_len = static_cast<uint16_t>(len);
                slot.val_len = static_cast<uint16_t>(n_out);
            }
            dst.insert(dst.end(), sc.piece_out.begin(), sc.piece_out.end());
        }
        return;
    }

    // Fast path 2: medium word (9..96 bytes) L1 cache lookup
    if (len <= kMaxCachedWordLen) {
        uint64_t h = hash_bytes64(p, len);
        uint32_t slot_idx = static_cast<uint32_t>(h) & kL1CacheMask;
        EphemeralWordSlot& slot = sc.cache[slot_idx];
        if (slot.key_len == len && slot.tag == h &&
            std::memcmp(sc.key_arena.data() + slot.key_off, p, len) == 0) {
            if (slot.val_len == 1) {
                dst.push_back(static_cast<int32_t>(slot.val_or_off));
            } else {
                const int32_t* vp = sc.val_arena.data() + slot.val_or_off;
                dst.insert(dst.end(), vp, vp + slot.val_len);
            }
            return;
        }

        if (model.ignore_merges) {
            int32_t direct = model.raw_vocab.find(p, len);
            if (direct >= 0) {
                if (sc.key_arena.size() + len < (1U << 28)) {
                    uint32_t koff = static_cast<uint32_t>(sc.key_arena.size());
                    sc.key_arena.insert(sc.key_arena.end(), p, p + len);
                    slot.tag = h;
                    slot.key_off = koff;
                    slot.val_or_off = static_cast<uint32_t>(direct);
                    slot.key_len = static_cast<uint16_t>(len);
                    slot.val_len = 1;
                }
                dst.push_back(direct);
                return;
            }
        }

        sc.sym.resize(len);
        for (size_t i = 0; i < len; ++i) sc.sym[i] = model.byte_to_id[p[i]];
        run_bpe_merges(model, sc.sym.data(), static_cast<int32_t>(len), sc, sc.piece_out);

        const size_t n_out = sc.piece_out.size();
        if (sc.key_arena.size() + len < (1U << 28) && sc.val_arena.size() + n_out < (1U << 28)) {
            uint32_t koff = static_cast<uint32_t>(sc.key_arena.size());
            sc.key_arena.insert(sc.key_arena.end(), p, p + len);
            slot.tag = h;
            slot.key_off = koff;
            slot.key_len = static_cast<uint16_t>(len);
            slot.val_len = static_cast<uint16_t>(n_out);
            if (n_out == 1) {
                slot.val_or_off = static_cast<uint32_t>(sc.piece_out[0]);
            } else {
                uint32_t voff = static_cast<uint32_t>(sc.val_arena.size());
                sc.val_arena.insert(sc.val_arena.end(), sc.piece_out.begin(), sc.piece_out.end());
                slot.val_or_off = voff;
            }
        }
        dst.insert(dst.end(), sc.piece_out.begin(), sc.piece_out.end());
        return;
    }

    // Long piece (> 96 bytes): bypass L1 cache to prevent thrashing
    if (model.ignore_merges) {
        int32_t direct = model.raw_vocab.find(p, len);
        if (direct >= 0) {
            dst.push_back(direct);
            return;
        }
    }
    sc.sym.resize(len);
    for (size_t i = 0; i < len; ++i) sc.sym[i] = model.byte_to_id[p[i]];
    run_bpe_merges(model, sc.sym.data(), static_cast<int32_t>(len), sc, sc.piece_out);
    dst.insert(dst.end(), sc.piece_out.begin(), sc.piece_out.end());
}

// Encode one SentencePiece (Replace " " -> "▁") piece (ASCII or full UTF-8 with byte_fallback!)
static inline void encode_spiece_piece(
    const NativeBpeModel& model,
    const uint8_t* p,
    size_t len,
    bool is_ascii,
    ThreadBpeScratch& sc,
    std::vector<int32_t>& dst
) {
    if (len == 0) return;
    if (len == 1 && is_ascii) {
        dst.push_back(model.ascii_to_id[p[0]]);
        return;
    }

    auto populate_symbols = [&]() {
        sc.sym.clear();
        if (is_ascii) {
            sc.sym.resize(len);
            for (size_t i = 0; i < len; ++i) sc.sym[i] = model.ascii_to_id[p[i]];
        } else {
            size_t pos = 0;
            bool last_unk = false;
            while (pos < len) {
                uint8_t b0 = p[pos];
                if (b0 < 128) {
                    int32_t id = model.ascii_to_id[b0];
                    if (!(model.fuse_unk && id == model.unk_id && last_unk)) {
                        sc.sym.push_back(id);
                    }
                    last_unk = (id == model.unk_id && model.unk_id >= 0);
                    ++pos;
                } else {
                    size_t start_pos = pos;
                    uint32_t cp = 0;
                    decode_utf8_cp(p, len, pos, cp);
                    int32_t id = model.spiece_cp.find(cp);
                    if (id >= 0) {
                        sc.sym.push_back(id);
                        last_unk = false;
                    } else if (model.byte_fallback) {
                        for (size_t k = start_pos; k < pos; ++k) {
                            int32_t bid = model.byte_fallback_id[p[k]];
                            if (bid >= 0) {
                                sc.sym.push_back(bid);
                                last_unk = false;
                            } else if (model.unk_id >= 0) {
                                if (!(model.fuse_unk && last_unk)) sc.sym.push_back(model.unk_id);
                                last_unk = true;
                            }
                        }
                    } else if (model.unk_id >= 0) {
                        if (!(model.fuse_unk && last_unk)) sc.sym.push_back(model.unk_id);
                        last_unk = true;
                    }
                }
            }
        }
    };

    if (len <= kMaxInlineCacheWordLen) {
        uint64_t raw = load_padded_u64(p, len);
        uint32_t slot_idx = static_cast<uint32_t>(splitmix64(raw ^ (static_cast<uint64_t>(len) << 56))) & kL1CacheMask;
        EphemeralWordSlot& slot = sc.cache[slot_idx];
        if (slot.key_len == len && slot.tag == raw) {
            if (slot.val_len == 1) {
                dst.push_back(static_cast<int32_t>(slot.val_or_off));
            } else {
                const int32_t* vp = sc.val_arena.data() + slot.val_or_off;
                dst.insert(dst.end(), vp, vp + slot.val_len);
            }
            return;
        }
        if (model.ignore_merges) {
            int32_t direct = model.raw_vocab.find(p, len);
            if (direct >= 0) {
                slot.tag = raw;
                slot.val_or_off = static_cast<uint32_t>(direct);
                slot.key_len = static_cast<uint16_t>(len);
                slot.val_len = 1;
                dst.push_back(direct);
                return;
            }
        }
        populate_symbols();
        run_bpe_merges(model, sc.sym.data(), static_cast<int32_t>(sc.sym.size()), sc, sc.piece_out);
        const size_t n_out = sc.piece_out.size();
        if (n_out == 1) {
            slot.tag = raw;
            slot.val_or_off = static_cast<uint32_t>(sc.piece_out[0]);
            slot.key_len = static_cast<uint16_t>(len);
            slot.val_len = 1;
            dst.push_back(sc.piece_out[0]);
        } else if (n_out > 0) {
            if (sc.val_arena.size() + n_out < (1U << 28)) {
                uint32_t voff = static_cast<uint32_t>(sc.val_arena.size());
                sc.val_arena.insert(sc.val_arena.end(), sc.piece_out.begin(), sc.piece_out.end());
                slot.tag = raw;
                slot.val_or_off = voff;
                slot.key_len = static_cast<uint16_t>(len);
                slot.val_len = static_cast<uint16_t>(n_out);
            }
            dst.insert(dst.end(), sc.piece_out.begin(), sc.piece_out.end());
        }
        return;
    }

    if (len <= kMaxCachedWordLen) {
        uint64_t h = hash_bytes64(p, len);
        uint32_t slot_idx = static_cast<uint32_t>(h) & kL1CacheMask;
        EphemeralWordSlot& slot = sc.cache[slot_idx];
        if (slot.key_len == len && slot.tag == h &&
            std::memcmp(sc.key_arena.data() + slot.key_off, p, len) == 0) {
            if (slot.val_len == 1) {
                dst.push_back(static_cast<int32_t>(slot.val_or_off));
            } else {
                const int32_t* vp = sc.val_arena.data() + slot.val_or_off;
                dst.insert(dst.end(), vp, vp + slot.val_len);
            }
            return;
        }
        if (model.ignore_merges) {
            int32_t direct = model.raw_vocab.find(p, len);
            if (direct >= 0) {
                if (sc.key_arena.size() + len < (1U << 28)) {
                    uint32_t koff = static_cast<uint32_t>(sc.key_arena.size());
                    sc.key_arena.insert(sc.key_arena.end(), p, p + len);
                    slot.tag = h;
                    slot.key_off = koff;
                    slot.val_or_off = static_cast<uint32_t>(direct);
                    slot.key_len = static_cast<uint16_t>(len);
                    slot.val_len = 1;
                }
                dst.push_back(direct);
                return;
            }
        }
        populate_symbols();
        run_bpe_merges(model, sc.sym.data(), static_cast<int32_t>(sc.sym.size()), sc, sc.piece_out);
        const size_t n_out = sc.piece_out.size();
        if (n_out > 0) {
            if (sc.key_arena.size() + len < (1U << 28) && sc.val_arena.size() + n_out < (1U << 28)) {
                uint32_t koff = static_cast<uint32_t>(sc.key_arena.size());
                sc.key_arena.insert(sc.key_arena.end(), p, p + len);
                slot.tag = h;
                slot.key_off = koff;
                slot.key_len = static_cast<uint16_t>(len);
                slot.val_len = static_cast<uint16_t>(n_out);
                if (n_out == 1) {
                    slot.val_or_off = static_cast<uint32_t>(sc.piece_out[0]);
                } else {
                    uint32_t voff = static_cast<uint32_t>(sc.val_arena.size());
                    sc.val_arena.insert(sc.val_arena.end(), sc.piece_out.begin(), sc.piece_out.end());
                    slot.val_or_off = voff;
                }
            }
            dst.insert(dst.end(), sc.piece_out.begin(), sc.piece_out.end());
        }
        return;
    }

    if (model.ignore_merges) {
        int32_t direct = model.raw_vocab.find(p, len);
        if (direct >= 0) {
            dst.push_back(direct);
            return;
        }
    }
    populate_symbols();
    run_bpe_merges(model, sc.sym.data(), static_cast<int32_t>(sc.sym.size()), sc, sc.piece_out);
    dst.insert(dst.end(), sc.piece_out.begin(), sc.piece_out.end());
}

// ---------------------------------------------------------------------------
// Exact Compiled Pre-Tokenizer DFAs (Zero Backtracking, SIMD-Accelerated)
// ---------------------------------------------------------------------------

// Match case-insensitive English contraction at p[pos..len]: (?i:'s|'t|'re|'ve|'m|'ll|'d)
static inline size_t match_contraction_ci(const uint8_t* p, size_t pos, size_t len) noexcept {
    if (pos + 2 > len || p[pos] != '\'') return 0;
    uint8_t c1 = p[pos + 1] | 0x20;
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (pos + 3 <= len) {
        uint8_t c2 = p[pos + 2] | 0x20;
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
    }
    return 0;
}

// Match exact lowercase English contraction for GPT-2: 's|'t|'re|'ve|'m|'ll|'d
static inline size_t match_contraction_exact(const uint8_t* p, size_t pos, size_t len) noexcept {
    if (pos + 2 > len || p[pos] != '\'') return 0;
    uint8_t c1 = p[pos + 1];
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (pos + 3 <= len) {
        uint8_t c2 = p[pos + 2];
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
    }
    return 0;
}

template <TokenizerMode Mode>
static inline void tokenize_ascii_bytelevel_dfa(
    const NativeBpeModel& model,
    const uint8_t* s,
    size_t len,
    ThreadBpeScratch& sc,
    std::vector<int32_t>& dst
) {
    const uint8_t* cc = ascii_class_table();
    size_t pos = 0;

    while (pos < len) {
        const size_t start = pos;
        const uint8_t b0 = s[pos];
        const uint8_t c0 = cc[b0];

        if constexpr (Mode == MODE_BYTELEVEL_O200K || Mode == MODE_BYTELEVEL_TEKKEN) {
            constexpr bool kHasContraction = (Mode == MODE_BYTELEVEL_O200K);
            constexpr size_t kMaxDigits = (Mode == MODE_BYTELEVEL_O200K) ? 3 : 1;

            // Ultra-common hot branch: " lower..." or "lower..."
            if (b0 == ' ' && pos + 1 < len && (cc[s[pos + 1]] & CC_LOWER)) {
                pos = scan_lower_run(s, pos + 2, len);
                if constexpr (kHasContraction) pos += match_contraction_ci(s, pos, len);
                encode_bytelevel_piece(model, s + start, pos - start, sc, dst);
                continue;
            }
            if (c0 & CC_ALPHA) {
                if (c0 & CC_UPPER) {
                    ++pos;
                    while (pos < len && (cc[s[pos]] & CC_UPPER)) ++pos;
                    if (pos < len && (cc[s[pos]] & CC_LOWER)) pos = scan_lower_run(s, pos + 1, len);
                } else {
                    pos = scan_lower_run(s, pos + 1, len);
                }
                if constexpr (kHasContraction) pos += match_contraction_ci(s, pos, len);
                encode_bytelevel_piece(model, s + start, pos - start, sc, dst);
                continue;
            }
            // Optional prefix [^\r\nA-Za-z0-9] followed by [A-Z]*[a-z]+ | [A-Z]+[a-z]*
            if (!(c0 & (CC_NL | CC_DIGIT)) && pos + 1 < len && (cc[s[pos + 1]] & CC_ALPHA)) {
                ++pos;
                if (cc[s[pos]] & CC_UPPER) {
                    ++pos;
                    while (pos < len && (cc[s[pos]] & CC_UPPER)) ++pos;
                    if (pos < len && (cc[s[pos]] & CC_LOWER)) pos = scan_lower_run(s, pos + 1, len);
                } else {
                    pos = scan_lower_run(s, pos + 1, len);
                }
                if constexpr (kHasContraction) pos += match_contraction_ci(s, pos, len);
                encode_bytelevel_piece(model, s + start, pos - start, sc, dst);
                continue;
            }
            // Digits: [0-9]{1,3} or [0-9]
            if (c0 & CC_DIGIT) {
                ++pos;
                if constexpr (kMaxDigits > 1) {
                    if (pos < len && (cc[s[pos]] & CC_DIGIT)) {
                        ++pos;
                        if (pos < len && (cc[s[pos]] & CC_DIGIT)) ++pos;
                    }
                }
                encode_bytelevel_piece(model, s + start, pos - start, sc, dst);
                continue;
            }
            // Punctuation:  ?[^\sA-Za-z0-9]+[\r\n/]*
            if ((c0 & CC_PUNCT) || (b0 == ' ' && pos + 1 < len && (cc[s[pos + 1]] & CC_PUNCT))) {
                if (b0 == ' ') ++pos;
                ++pos;
                while (pos < len && (cc[s[pos]] & CC_PUNCT)) ++pos;
                while (pos < len && (s[pos] == '\r' || s[pos] == '\n' || s[pos] == '/')) ++pos;
                encode_bytelevel_piece(model, s + start, pos - start, sc, dst);
                continue;
            }
            // Whitespace branches: \s*[\r\n]+ | \s+(?!\S) | \s+
            size_t ws_end = pos + 1;
            size_t last_nl = (c0 & CC_NL) ? (pos + 1) : 0;
            while (ws_end < len && (cc[s[ws_end]] & CC_WS)) {
                if (cc[s[ws_end]] & CC_NL) last_nl = ws_end + 1;
                ++ws_end;
            }
            if (last_nl > 0) {
                pos = last_nl;
            } else if (ws_end == len || ws_end - pos == 1) {
                pos = ws_end;
            } else {
                pos = ws_end - 1;
            }
            encode_bytelevel_piece(model, s + start, pos - start, sc, dst);
            continue;
        } else if constexpr (Mode == MODE_BYTELEVEL_QWEN2 || Mode == MODE_BYTELEVEL_CL100K) {
            constexpr size_t kMaxDigits = (Mode == MODE_BYTELEVEL_CL100K) ? 3 : 1;

            // Branch 1: contraction (?i:'s|'t|'re|'ve|'m|'ll|'d)
            if (b0 == '\'') {
                size_t clen = match_contraction_ci(s, pos, len);
                if (clen > 0) {
                    pos += clen;
                    encode_bytelevel_piece(model, s + start, pos - start, sc, dst);
                    continue;
                }
            }
            // Branch 2: [^\r\nA-Za-z0-9]?[A-Za-z]+
            if (c0 & CC_ALPHA) {
                pos = scan_alpha_run(s, pos + 1, len);
                encode_bytelevel_piece(model, s + start, pos - start, sc, dst);
                continue;
            }
            if (!(c0 & (CC_NL | CC_DIGIT)) && pos + 1 < len && (cc[s[pos + 1]] & CC_ALPHA)) {
                pos = scan_alpha_run(s, pos + 2, len);
                encode_bytelevel_piece(model, s + start, pos - start, sc, dst);
                continue;
            }
            // Branch 3: [0-9] or [0-9]{1,3}
            if (c0 & CC_DIGIT) {
                ++pos;
                if constexpr (kMaxDigits > 1) {
                    if (pos < len && (cc[s[pos]] & CC_DIGIT)) {
                        ++pos;
                        if (pos < len && (cc[s[pos]] & CC_DIGIT)) ++pos;
                    }
                }
                encode_bytelevel_piece(model, s + start, pos - start, sc, dst);
                continue;
            }
            // Branch 4:  ?[^\sA-Za-z0-9]+[\r\n]*
            if ((c0 & CC_PUNCT) || (b0 == ' ' && pos + 1 < len && (cc[s[pos + 1]] & CC_PUNCT))) {
                if (b0 == ' ') ++pos;
                ++pos;
                while (pos < len && (cc[s[pos]] & CC_PUNCT)) ++pos;
                while (pos < len && (s[pos] == '\r' || s[pos] == '\n')) ++pos;
                encode_bytelevel_piece(model, s + start, pos - start, sc, dst);
                continue;
            }
            // Branch 5, 6, 7: \s*[\r\n]+ | \s+(?!\S) | \s+
            size_t ws_end = pos + 1;
            size_t last_nl = (c0 & CC_NL) ? (pos + 1) : 0;
            while (ws_end < len && (cc[s[ws_end]] & CC_WS)) {
                if (cc[s[ws_end]] & CC_NL) last_nl = ws_end + 1;
                ++ws_end;
            }
            if (last_nl > 0) {
                pos = last_nl;
            } else if (ws_end == len || ws_end - pos == 1) {
                pos = ws_end;
            } else {
                pos = ws_end - 1;
            }
            encode_bytelevel_piece(model, s + start, pos - start, sc, dst);
            continue;
        } else if constexpr (Mode == MODE_BYTELEVEL_GPT2) {
            // 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
            if (b0 == '\'') {
                size_t clen = match_contraction_exact(s, pos, len);
                if (clen > 0) {
                    pos += clen;
                    encode_bytelevel_piece(model, s + start, pos - start, sc, dst);
                    continue;
                }
            }
            if ((c0 & CC_ALPHA) || (b0 == ' ' && pos + 1 < len && (cc[s[pos + 1]] & CC_ALPHA))) {
                if (b0 == ' ') ++pos;
                pos = scan_alpha_run(s, pos + 1, len);
                encode_bytelevel_piece(model, s + start, pos - start, sc, dst);
                continue;
            }
            if ((c0 & CC_DIGIT) || (b0 == ' ' && pos + 1 < len && (cc[s[pos + 1]] & CC_DIGIT))) {
                if (b0 == ' ') ++pos;
                ++pos;
                while (pos < len && (cc[s[pos]] & CC_DIGIT)) ++pos;
                encode_bytelevel_piece(model, s + start, pos - start, sc, dst);
                continue;
            }
            if ((c0 & CC_PUNCT) || (b0 == ' ' && pos + 1 < len && (cc[s[pos + 1]] & CC_PUNCT))) {
                if (b0 == ' ') ++pos;
                ++pos;
                while (pos < len && (cc[s[pos]] & CC_PUNCT)) ++pos;
                encode_bytelevel_piece(model, s + start, pos - start, sc, dst);
                continue;
            }
            size_t ws_end = pos + 1;
            while (ws_end < len && (cc[s[ws_end]] & CC_WS)) ++ws_end;
            if (ws_end == len || ws_end - pos == 1) pos = ws_end;
            else pos = ws_end - 1;
            encode_bytelevel_piece(model, s + start, pos - start, sc, dst);
            continue;
        }
    }
}

static inline void dispatch_ascii_bytelevel(
    const NativeBpeModel& model,
    const uint8_t* s,
    size_t len,
    ThreadBpeScratch& sc,
    std::vector<int32_t>& dst
) {
    switch (model.mode) {
        case MODE_BYTELEVEL_O200K:
            tokenize_ascii_bytelevel_dfa<MODE_BYTELEVEL_O200K>(model, s, len, sc, dst);
            break;
        case MODE_BYTELEVEL_TEKKEN:
            tokenize_ascii_bytelevel_dfa<MODE_BYTELEVEL_TEKKEN>(model, s, len, sc, dst);
            break;
        case MODE_BYTELEVEL_QWEN2:
            tokenize_ascii_bytelevel_dfa<MODE_BYTELEVEL_QWEN2>(model, s, len, sc, dst);
            break;
        case MODE_BYTELEVEL_CL100K:
            tokenize_ascii_bytelevel_dfa<MODE_BYTELEVEL_CL100K>(model, s, len, sc, dst);
            break;
        case MODE_BYTELEVEL_GPT2:
            tokenize_ascii_bytelevel_dfa<MODE_BYTELEVEL_GPT2>(model, s, len, sc, dst);
            break;
        default:
            break;
    }
}

// SentencePiece Space/Newline DFA:
//   full:  \n+ | ' '*[^ \n]+ | ' '+
//   ascii: \n+ | ' '*[A-Za-z]+ | ' '*[0-9] | ' '*[^ A-Za-z0-9\n]+ | ' '+  (when piece has no '<', '[', or non-ASCII)
static inline void tokenize_spiece_segment(
    const NativeBpeModel& model,
    const uint8_t* s,
    size_t len,
    bool ascii_subsplit,
    ThreadBpeScratch& sc,
    std::vector<int32_t>& dst
) {
    const uint8_t* cc = ascii_class_table();
    size_t pos = 0;

    while (pos < len) {
        const size_t start = pos;
        if (s[pos] == '\n') {
            ++pos;
            while (pos < len && s[pos] == '\n') ++pos;
            encode_spiece_piece(model, s + start, pos - start, true, sc, dst);
            continue;
        }
        // Consume leading spaces ' '*
        while (pos < len && s[pos] == ' ') ++pos;
        if (pos == len || s[pos] == '\n') {
            encode_spiece_piece(model, s + start, pos - start, true, sc, dst);
            continue;
        }
        // Scan full [^ \n]+ chunk and check if it is pure ASCII without '<' or '['
        const size_t body_start = pos;
        bool piece_ascii = true;
        bool has_bracket = false;
        while (pos < len && s[pos] != ' ' && s[pos] != '\n') {
            uint8_t b = s[pos];
            if (b >= 128) piece_ascii = false;
            else if (b == '<' || b == '[') has_bracket = true;
            ++pos;
        }
        if (!ascii_subsplit || !piece_ascii || has_bracket) {
            encode_spiece_piece(model, s + start, pos - start, piece_ascii, sc, dst);
            continue;
        }
        // Sub-split pure-ASCII non-bracket chunk into [A-Za-z]+ | [0-9] | [^ A-Za-z0-9\n]+
        // First sub-piece carries the leading spaces [start..body_start)!
        size_t sub_pos = body_start;
        bool first = true;
        while (sub_pos < pos) {
            const size_t piece_start = first ? start : sub_pos;
            first = false;
            const uint8_t b = s[sub_pos];
            const uint8_t c = cc[b];
            if (c & CC_ALPHA) {
                sub_pos = scan_alpha_run(s, sub_pos + 1, pos);
            } else if (c & CC_DIGIT) {
                ++sub_pos;
            } else {
                ++sub_pos;
                while (sub_pos < pos && !(cc[s[sub_pos]] & CC_ALNUM)) ++sub_pos;
            }
            encode_spiece_piece(model, s + piece_start, sub_pos - piece_start, true, sc, dst);
        }
    }
}

// ---------------------------------------------------------------------------
// Document-level tokenization (handles added_tokens, non-ASCII safe cuts, fallbacks)
// ---------------------------------------------------------------------------

struct FallbackSpan {
    uint64_t byte_start;  // offset inside Arrow data buffer
    uint32_t byte_len;
};

static inline bool is_safe_ascii_cut(const uint8_t* s, size_t len, size_t pos) noexcept {
    const uint8_t* cc = ascii_class_table();
    return pos >= 1 && pos + 1 < len && s[pos] == ' ' &&
           (cc[s[pos - 1]] & CC_ALPHA) != 0 && (cc[s[pos + 1]] & CC_ALPHA) != 0;
}

static inline bool contains_literal_spiece_space(const uint8_t* s, size_t len) noexcept {
    if (len < 3) return false;
    for (size_t i = 0; i + 2 < len; ++i) {
        if (s[i] == 0xE2 && s[i + 1] == 0x96 && s[i + 2] == 0x81) return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// 64 KB BMP Unicode General-Category + NFC-Quick-Check Table & DFA
// ---------------------------------------------------------------------------

enum UniCat : uint8_t {
    UC_OTHER = 0,
    UC_LL = 1,
    UC_UU = 2,
    UC_LM_LO = 3,
    UC_MARK = 4,
    UC_NUM = 5,
    UC_WS = 6,
    UC_FALLBACK = 7,
};
static constexpr uint8_t UC_CAT_MASK = 0x0F;
static constexpr uint8_t UC_NFC_MAYBE = 0x10;

alignas(64) static uint8_t g_ucd_bmp[65536];
static bool g_ucd_bmp_ready = false;

static inline int32_t decode_bmp_utf8_strict(const uint8_t* s, size_t len, size_t& pos) noexcept {
    if (pos >= len) return -1;
    uint8_t b0 = s[pos];
    if (b0 < 0x80) {
        pos += 1;
        return static_cast<int32_t>(b0);
    }
    if ((b0 & 0xE0) == 0xC0) {
        if (pos + 1 >= len) { pos += 1; return -1; }
        uint8_t b1 = s[pos + 1];
        if ((b1 & 0xC0) != 0x80) { pos += 1; return -1; }
        int32_t cp = ((b0 & 0x1F) << 6) | (b1 & 0x3F);
        pos += 2;
        return (cp >= 0x80) ? cp : -1;
    }
    if ((b0 & 0xF0) == 0xE0) {
        if (pos + 2 >= len) { pos += 1; return -1; }
        uint8_t b1 = s[pos + 1], b2 = s[pos + 2];
        if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80) { pos += 1; return -1; }
        int32_t cp = ((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F);
        pos += 3;
        return (cp >= 0x800 && (cp < 0xD800 || cp > 0xDFFF)) ? cp : -1;
    }
    if ((b0 & 0xF8) == 0xF0) {
        if (pos + 3 >= len) { pos += 1; return -1; }
        uint8_t b1 = s[pos + 1], b2 = s[pos + 2], b3 = s[pos + 3];
        if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80 || (b3 & 0xC0) != 0x80) { pos += 1; return -1; }
        pos += 4;
        return -1;  // supplementary plane -> fallback
    }
    pos += 1;
    return -1;
}

static inline uint8_t bmp_ucd_entry(int32_t cp) noexcept {
    if (static_cast<uint32_t>(cp) < 65536U) return g_ucd_bmp[static_cast<uint32_t>(cp)];
    return UC_FALLBACK;
}

static inline void peek_bmp_cp(const uint8_t* s, size_t pos, size_t len, int32_t& cp, size_t& next_pos, uint8_t& cat) noexcept {
    size_t p = pos;
    cp = decode_bmp_utf8_strict(s, len, p);
    next_pos = p;
    cat = bmp_ucd_entry(cp) & UC_CAT_MASK;
}

static inline bool uc_is_letter(uint8_t cat) noexcept {
    return cat == UC_LL || cat == UC_UU || cat == UC_LM_LO;
}
static inline bool uc_is_o200k_upper_grp(uint8_t cat) noexcept {
    return cat == UC_UU || cat == UC_LM_LO || cat == UC_MARK;
}
static inline bool uc_is_o200k_lower_grp(uint8_t cat) noexcept {
    return cat == UC_LL || cat == UC_LM_LO || cat == UC_MARK;
}
static inline bool uc_is_o200k_word_char(uint8_t cat) noexcept {
    return cat == UC_LL || cat == UC_UU || cat == UC_LM_LO || cat == UC_MARK;
}
static inline bool uc_is_alnum(uint8_t cat) noexcept {
    return uc_is_letter(cat) || cat == UC_NUM;
}
static inline bool uc_is_punct(uint8_t cat) noexcept {
    return cat == UC_OTHER || cat == UC_MARK;
}

template <TokenizerMode Mode>
static inline size_t scan_unicode_bytelevel_piece(const uint8_t* s, size_t pos, size_t len) noexcept {
    constexpr bool kIsO200kFamily = (Mode == MODE_BYTELEVEL_O200K || Mode == MODE_BYTELEVEL_TEKKEN);
    constexpr bool kHasContractions = (Mode == MODE_BYTELEVEL_O200K || Mode == MODE_BYTELEVEL_QWEN2 || Mode == MODE_BYTELEVEL_CL100K);
    constexpr size_t kMaxDigits = (Mode == MODE_BYTELEVEL_O200K || Mode == MODE_BYTELEVEL_CL100K) ? 3 : 1;
    constexpr bool kPunctEatsSlash = (Mode == MODE_BYTELEVEL_O200K || Mode == MODE_BYTELEVEL_TEKKEN);

    // Ultra-hot ASCII lowercase fast path inside mixed-UTF8 segments (SIMD scan_lower_run!).
    if (s[pos] == ' ' && pos + 1 < len && (s[pos + 1] >= 'a' && s[pos + 1] <= 'z')) {
        size_t end_p = scan_lower_run(s, pos + 2, len);
        if (end_p == len || s[end_p] < 0x80) {
            if constexpr (kIsO200kFamily) {
                if constexpr (kHasContractions) end_p += match_contraction_ci(s, end_p, len);
                return end_p;
            } else {
                // Qwen2 / CL100K: " \p{L}+" can continue with ASCII uppercase too
                const uint8_t* cc = ascii_class_table();
                if (end_p < len && (cc[s[end_p]] & CC_ALPHA)) {
                    end_p = scan_alpha_run(s, end_p + 1, len);
                    if (end_p == len || s[end_p] < 0x80) return end_p;
                } else {
                    return end_p;
                }
            }
        }
    }

    int32_t cp0;
    size_t np0;
    uint8_t cat0;
    peek_bmp_cp(s, pos, len, cp0, np0, cat0);

    if constexpr (!kIsO200kFamily && kHasContractions) {
        if (cp0 == '\'') {
            size_t clen = match_contraction_ci(s, pos, len);
            if (clen) return pos + clen;
        }
    }

    if constexpr (kIsO200kFamily) {
        auto try_word_from = [&](size_t wstart) -> size_t {
            if (wstart >= len) return 0;
            int32_t c;
            size_t np;
            uint8_t cat;
            peek_bmp_cp(s, wstart, len, c, np, cat);
            if (!uc_is_o200k_word_char(cat)) return 0;
            size_t p = wstart;
            size_t last_both_end = 0;
            while (p < len) {
                peek_bmp_cp(s, p, len, c, np, cat);
                if (!uc_is_o200k_upper_grp(cat)) break;
                if (cat == UC_LM_LO || cat == UC_MARK) last_both_end = np;
                p = np;
            }
            if (p < len) {
                peek_bmp_cp(s, p, len, c, np, cat);
                if (cat == UC_LL) {
                    p = np;
                    while (p < len) {
                        peek_bmp_cp(s, p, len, c, np, cat);
                        if (!uc_is_o200k_lower_grp(cat)) break;
                        p = np;
                    }
                    if constexpr (kHasContractions) p += match_contraction_ci(s, p, len);
                    return p;
                }
            }
            if (last_both_end > 0) {
                size_t end_p = last_both_end;
                if constexpr (kHasContractions) end_p += match_contraction_ci(s, end_p, len);
                return end_p;
            }
            if (p > wstart) {
                size_t end_p = p;
                if constexpr (kHasContractions) end_p += match_contraction_ci(s, end_p, len);
                return end_p;
            }
            return 0;
        };

        bool can_be_prefix = (cp0 != '\r' && cp0 != '\n' && !uc_is_alnum(cat0));
        if (can_be_prefix && np0 < len) {
            int32_t cp1;
            size_t np1;
            uint8_t cat1;
            peek_bmp_cp(s, np0, len, cp1, np1, cat1);
            if (uc_is_o200k_word_char(cat1)) {
                if (cat0 != UC_MARK) {
                    size_t end_p = try_word_from(np0);
                    if (end_p > 0) return end_p;
                } else {
                    size_t p = np0;
                    size_t last_b = 0;
                    bool hit_ll = false;
                    while (p < len) {
                        peek_bmp_cp(s, p, len, cp1, np1, cat1);
                        if (!uc_is_o200k_upper_grp(cat1)) break;
                        if (cat1 == UC_LM_LO || cat1 == UC_MARK) last_b = np1;
                        p = np1;
                    }
                    if (p < len) {
                        peek_bmp_cp(s, p, len, cp1, np1, cat1);
                        if (cat1 == UC_LL) {
                            hit_ll = true;
                            p = np1;
                            while (p < len) {
                                peek_bmp_cp(s, p, len, cp1, np1, cat1);
                                if (!uc_is_o200k_lower_grp(cat1)) break;
                                p = np1;
                            }
                        }
                    }
                    if (hit_ll) {
                        if constexpr (kHasContractions) p += match_contraction_ci(s, p, len);
                        return p;
                    }
                    if (last_b > 0) {
                        if constexpr (kHasContractions) last_b += match_contraction_ci(s, last_b, len);
                        return last_b;
                    }
                    size_t end_p = np0;
                    if constexpr (kHasContractions) end_p += match_contraction_ci(s, end_p, len);
                    return end_p;
                }
            }
        }
        if (uc_is_o200k_word_char(cat0)) {
            size_t end_p = try_word_from(pos);
            if (end_p > 0) return end_p;
        }
    } else {
        size_t start = pos;
        if (cp0 != '\r' && cp0 != '\n' && !uc_is_alnum(cat0) && np0 < len) {
            int32_t cp1;
            size_t np1;
            uint8_t cat1;
            peek_bmp_cp(s, np0, len, cp1, np1, cat1);
            if (uc_is_letter(cat1)) start = np0;
        }
        if (start > pos || uc_is_letter(cat0)) {
            size_t p = start;
            int32_t c;
            size_t np;
            uint8_t cat;
            while (p < len) {
                peek_bmp_cp(s, p, len, c, np, cat);
                if (!uc_is_letter(cat)) break;
                p = np;
            }
            return p;
        }
    }

    if (cat0 == UC_NUM) {
        size_t p = np0;
        size_t cnt = 1;
        while (cnt < kMaxDigits && p < len) {
            int32_t c;
            size_t np;
            uint8_t cat;
            peek_bmp_cp(s, p, len, c, np, cat);
            if (cat != UC_NUM) break;
            p = np;
            ++cnt;
        }
        return p;
    }

    {
        size_t p = pos;
        uint8_t pcat = cat0;
        size_t pnp = np0;
        if (cp0 == ' ' && np0 < len) {
            int32_t cp1;
            size_t np1;
            uint8_t cat1;
            peek_bmp_cp(s, np0, len, cp1, np1, cat1);
            if (uc_is_punct(cat1)) {
                p = np0;
                pcat = cat1;
                pnp = np1;
            }
        }
        if (uc_is_punct(pcat)) {
            p = pnp;
            while (p < len) {
                int32_t c;
                size_t np;
                uint8_t cat;
                peek_bmp_cp(s, p, len, c, np, cat);
                if (!uc_is_punct(cat)) break;
                p = np;
            }
            if constexpr (kPunctEatsSlash) {
                while (p < len && (s[p] == '\r' || s[p] == '\n' || s[p] == '/')) ++p;
            } else {
                while (p < len && (s[p] == '\r' || s[p] == '\n')) ++p;
            }
            return p;
        }
    }

    {
        size_t p = pos;
        size_t last_crlf = len;
        size_t prev_p = pos;
        size_t ws_count = 0;
        while (p < len) {
            int32_t c;
            size_t np;
            uint8_t cat;
            peek_bmp_cp(s, p, len, c, np, cat);
            if (cat != UC_WS) break;
            if (c == '\r' || c == '\n') last_crlf = p;
            prev_p = p;
            p = np;
            ++ws_count;
        }
        if (last_crlf != len) return last_crlf + 1;
        if (p == len) return p;
        if (ws_count > 1) return prev_p;
        return p;
    }
}

template <TokenizerMode Mode>
static inline void tokenize_unicode_bytelevel_dfa(
    const NativeBpeModel& model,
    const uint8_t* s,
    size_t len,
    ThreadBpeScratch& sc,
    std::vector<int32_t>& dst
) {
    size_t pos = 0;
    while (pos < len) {
        size_t next_pos = scan_unicode_bytelevel_piece<Mode>(s, pos, len);
        encode_bytelevel_piece(model, s + pos, next_pos - pos, sc, dst);
        pos = next_pos;
    }
}

static inline void dispatch_unicode_bytelevel(
    const NativeBpeModel& model,
    const uint8_t* s,
    size_t len,
    ThreadBpeScratch& sc,
    std::vector<int32_t>& dst
) {
    switch (model.mode) {
        case MODE_BYTELEVEL_O200K:
            tokenize_unicode_bytelevel_dfa<MODE_BYTELEVEL_O200K>(model, s, len, sc, dst);
            break;
        case MODE_BYTELEVEL_TEKKEN:
            tokenize_unicode_bytelevel_dfa<MODE_BYTELEVEL_TEKKEN>(model, s, len, sc, dst);
            break;
        case MODE_BYTELEVEL_QWEN2:
            tokenize_unicode_bytelevel_dfa<MODE_BYTELEVEL_QWEN2>(model, s, len, sc, dst);
            break;
        case MODE_BYTELEVEL_CL100K:
            tokenize_unicode_bytelevel_dfa<MODE_BYTELEVEL_CL100K>(model, s, len, sc, dst);
            break;
        default:
            break;
    }
}

static inline void tokenize_bytelevel_segment_with_non_ascii(
    const NativeBpeModel& model,
    const uint8_t* s,
    size_t len,
    uint64_t base_byte_off,
    ThreadBpeScratch& sc,
    std::vector<int32_t>& dst,
    std::vector<FallbackSpan>& fallbacks,
    bool& row_has_fb
) {
    if (len == 0) return;
    if (model.fallback_non_ascii_all) {
        dst.push_back(kFallbackSentinel);
        fallbacks.push_back({base_byte_off, static_cast<uint32_t>(len)});
        row_has_fb = true;
        return;
    }

    const bool use_bmp_dfa =
        g_ucd_bmp_ready &&
        (model.mode == MODE_BYTELEVEL_O200K || model.mode == MODE_BYTELEVEL_TEKKEN ||
         model.mode == MODE_BYTELEVEL_QWEN2 || model.mode == MODE_BYTELEVEL_CL100K);
    const bool need_nfc = (model.normalizer == NORM_NFC);

    auto emit_safe_slice = [&](size_t a, size_t b, bool slice_has_non_ascii) {
        if (a >= b) return;
        if (!slice_has_non_ascii) {
            dispatch_ascii_bytelevel(model, s + a, b - a, sc, dst);
        } else {
            dispatch_unicode_bytelevel(model, s + a, b - a, sc, dst);
        }
    };

    // Collect merged unsafe intervals, cutting only at (?<=[A-Za-z])(?= [A-Za-z]).
    size_t cur_cursor = 0;
    bool cur_slice_non_ascii = false;
    size_t i = 0;
    size_t bad_start = 0;
    size_t bad_end = 0;
    bool have_bad = false;

    auto flush_bad = [&](size_t bs, size_t be) {
        if (cur_cursor < bs) {
            bool has_na = false;
            if (use_bmp_dfa) {
                for (size_t k = cur_cursor; k < bs; ++k) {
                    if (s[k] >= 0x80) { has_na = true; break; }
                }
            }
            emit_safe_slice(cur_cursor, bs, has_na);
        }
        dst.push_back(kFallbackSentinel);
        fallbacks.push_back({base_byte_off + bs, static_cast<uint32_t>(be - bs)});
        row_has_fb = true;
        cur_cursor = be;
    };

    while (i < len) {
        if (s[i] < 0x80) {
            ++i;
            continue;
        }
        size_t run_start = i;
        if (use_bmp_dfa) {
            size_t p = i;
            int32_t cp = decode_bmp_utf8_strict(s, len, p);
            uint8_t entry = bmp_ucd_entry(cp);
            bool is_bad = ((entry & UC_CAT_MASK) == UC_FALLBACK) || (need_nfc && (entry & UC_NFC_MAYBE) != 0);
            if (!is_bad) {
                cur_slice_non_ascii = true;
                i = p;
                continue;
            }
            i = p;
        } else {
            while (i < len && s[i] >= 0x80) ++i;
        }
        size_t run_end = i;

        // Scan left for safe ASCII cut
        size_t left = 0;
        if (run_start > 0) {
            size_t p = run_start;
            while (p > 0) {
                --p;
                if (s[p] == ' ' && is_safe_ascii_cut(s, len, p)) {
                    left = p;
                    break;
                }
            }
        }
        // Scan right for safe ASCII cut
        size_t right = len;
        for (size_t p = run_end; p + 1 < len; ++p) {
            if (s[p] == ' ' && is_safe_ascii_cut(s, len, p)) {
                right = p;
                break;
            }
        }
        if (have_bad) {
            if (left <= bad_end) {
                if (right > bad_end) bad_end = right;
            } else {
                flush_bad(bad_start, bad_end);
                bad_start = left;
                bad_end = right;
            }
        } else {
            have_bad = true;
            bad_start = left;
            bad_end = right;
        }
        if (right > i) i = right;
    }

    if (have_bad) {
        flush_bad(bad_start, bad_end);
        if (cur_cursor < len) {
            bool has_na = false;
            if (use_bmp_dfa) {
                for (size_t k = cur_cursor; k < len; ++k) {
                    if (s[k] >= 0x80) { has_na = true; break; }
                }
            }
            emit_safe_slice(cur_cursor, len, has_na);
        }
    } else if (cur_cursor < len) {
        emit_safe_slice(cur_cursor, len, cur_slice_non_ascii);
    }
}

static inline void tokenize_one_document(
    const NativeBpeModel& model,
    const uint8_t* doc,
    size_t len,
    uint64_t doc_byte_off,
    bool skip_special,
    ThreadBpeScratch& sc,
    std::vector<int32_t>& dst,
    std::vector<FallbackSpan>& fallbacks,
    bool& row_has_fb
) {
    const bool is_spiece = (model.mode == MODE_SPIECE_ASCII || model.mode == MODE_SPIECE_FULL);
    const PrescanFlags pf = simd_prescan_doc(
        doc, len, model.trie.starter_bytes(), model.trie.num_starters(), model.trie.starter_bitmap());

    // Ultra-fast path: no added_token starters and (pure ASCII or SentencePiece without literal ▁)
    if (!pf.has_starter) {
        if (!is_spiece) {
            if (!pf.has_non_ascii) {
                dispatch_ascii_bytelevel(model, doc, len, sc, dst);
            } else {
                tokenize_bytelevel_segment_with_non_ascii(model, doc, len, doc_byte_off, sc, dst, fallbacks, row_has_fb);
            }
            return;
        } else {
            if (pf.has_non_ascii && contains_literal_spiece_space(doc, len)) {
                dst.push_back(kFallbackSentinel);
                fallbacks.push_back({doc_byte_off, static_cast<uint32_t>(len)});
                row_has_fb = true;
                return;
            }
            tokenize_spiece_segment(model, doc, len, model.mode == MODE_SPIECE_ASCII, sc, dst);
            return;
        }
    }

    // Document contains at least one starter byte: scan LeftmostLongest in prefix-trie.
    if (is_spiece && pf.has_non_ascii && contains_literal_spiece_space(doc, len)) {
        dst.push_back(kFallbackSentinel);
        fallbacks.push_back({doc_byte_off, static_cast<uint32_t>(len)});
        row_has_fb = true;
        return;
    }

    // First verify no guard or complex added token triggers; if one does, fallback this whole document cleanly.
    // While scanning, record exact literal added_token split points.
    struct SplitHit {
        size_t start;
        size_t end;
        int32_t token_id;
    };
    std::vector<SplitHit> hits;
    size_t scan = 0;
    while (scan < len) {
        if (!model.trie.is_starter(doc[scan])) {
            ++scan;
            continue;
        }
        auto m = model.trie.longest_match(doc + scan, len - scan, skip_special);
        if (m.length > 0) {
            if ((m.flags & (kTrieFlagComplex | kTrieFlagGuard)) != 0 || m.token_id < 0) {
                dst.push_back(kFallbackSentinel);
                fallbacks.push_back({doc_byte_off, static_cast<uint32_t>(len)});
                row_has_fb = true;
                return;
            }
            hits.push_back({scan, scan + m.length, m.token_id});
            scan += m.length;
        } else {
            ++scan;
        }
    }

    // Emit alternating [plain_segment, added_token_id, plain_segment, ...]
    auto emit_plain = [&](size_t seg_start, size_t seg_end) {
        if (seg_start >= seg_end) return;
        const size_t seg_len = seg_end - seg_start;
        if (!is_spiece) {
            bool seg_non_ascii = false;
            if (pf.has_non_ascii) {
                for (size_t k = seg_start; k < seg_end; ++k) {
                    if (doc[k] >= 0x80) {
                        seg_non_ascii = true;
                        break;
                    }
                }
            }
            if (!seg_non_ascii) {
                dispatch_ascii_bytelevel(model, doc + seg_start, seg_len, sc, dst);
            } else {
                tokenize_bytelevel_segment_with_non_ascii(
                    model, doc + seg_start, seg_len, doc_byte_off + seg_start, sc, dst, fallbacks, row_has_fb);
            }
        } else {
            tokenize_spiece_segment(model, doc + seg_start, seg_len, model.mode == MODE_SPIECE_ASCII, sc, dst);
        }
    };

    size_t cursor = 0;
    for (const auto& h : hits) {
        emit_plain(cursor, h.start);
        dst.push_back(h.token_id);
        cursor = h.end;
    }
    emit_plain(cursor, len);
}

// ---------------------------------------------------------------------------
// Parallel Tokenization Result Handle
// ---------------------------------------------------------------------------

struct TokenizeResult {
    std::vector<int32_t> tokens;
    std::vector<int64_t> row_offsets;    // length = out_rows + 1
    std::vector<int32_t> row_offsets32;  // populated when total_tokens <= INT32_MAX for zero-copy ListArray
    std::vector<FallbackSpan> fallbacks;
    // Retained only when !fallbacks.empty() so splice_fallbacks knows raw row boundaries
    std::vector<uint8_t> row_has_fb;
    bool needs_splice = false;

    void refresh_offsets32() {
        if (!row_offsets.empty() && row_offsets.back() <= INT32_MAX) {
            row_offsets32.resize(row_offsets.size());
            for (size_t i = 0; i < row_offsets.size(); ++i) {
                row_offsets32[i] = static_cast<int32_t>(row_offsets[i]);
            }
        } else {
            row_offsets32.clear();
        }
    }
};

static inline bool arrow_is_valid(const uint8_t* bitmap, int64_t idx) noexcept {
    if (!bitmap) return true;
    return ((bitmap[idx >> 3] >> (idx & 7)) & 1) != 0;
}

static inline void read_arrow_str_bounds(
    const void* offsets_ptr, int is_large, int64_t phys_idx, int64_t& out_start, int64_t& out_end
) noexcept {
    if (is_large) {
        const auto* off = static_cast<const int64_t*>(offsets_ptr);
        out_start = off[phys_idx];
        out_end = off[phys_idx + 1];
    } else {
        const auto* off = static_cast<const int32_t*>(offsets_ptr);
        out_start = static_cast<int64_t>(off[phys_idx]);
        out_end = static_cast<int64_t>(off[phys_idx + 1]);
    }
}

static TokenizeResult* tokenize_arrow_impl(
    const NativeBpeModel& model,
    const uint8_t* data_ptr,
    const void* offsets_ptr,
    const uint8_t* null_bitmap_ptr,
    int64_t array_offset,
    const int64_t* indices_ptr,
    int64_t num_rows,
    int is_large,
    int32_t max_length,
    int32_t eos_id,
    int split_special_tokens,
    int num_threads
) {
    auto* res = new TokenizeResult();
    if (num_rows <= 0) {
        res->row_offsets.push_back(0);
        res->row_offsets32.push_back(0);
        return res;
    }

    const int threads = std::max(1, std::min<int>(num_threads, static_cast<int>(num_rows)));
    const bool add_eos = (eos_id >= 0);
    const bool do_truncate = (max_length > 0);
    const int32_t cap = do_truncate ? (add_eos ? std::max(0, max_length - 1) : max_length) : INT32_MAX;
    const bool skip_special = (split_special_tokens != 0);

    // Byte-balanced partition across threads
    std::vector<int64_t> bounds(static_cast<size_t>(threads + 1), 0);
    bounds[static_cast<size_t>(threads)] = num_rows;
    if (threads > 1) {
        if (!indices_ptr) {
            int64_t first_s = 0, first_e = 0, last_s = 0, last_e = 0;
            read_arrow_str_bounds(offsets_ptr, is_large, array_offset, first_s, first_e);
            read_arrow_str_bounds(offsets_ptr, is_large, array_offset + num_rows - 1, last_s, last_e);
            int64_t total_bytes = last_e - first_s;
            if (total_bytes > 0) {
                for (int t = 1; t < threads; ++t) {
                    int64_t target = first_s + (total_bytes * t) / threads;
                    // Binary search in [0, num_rows]
                    int64_t lo = 0, hi = num_rows;
                    while (lo < hi) {
                        int64_t mid = (lo + hi) >> 1;
                        int64_t ms = 0, me = 0;
                        read_arrow_str_bounds(offsets_ptr, is_large, array_offset + mid, ms, me);
                        if (me < target) lo = mid + 1;
                        else hi = mid;
                    }
                    bounds[static_cast<size_t>(t)] = std::max(bounds[static_cast<size_t>(t - 1)], lo);
                }
            } else {
                for (int t = 1; t < threads; ++t) bounds[static_cast<size_t>(t)] = (num_rows * t) / threads;
            }
        } else {
            for (int t = 1; t < threads; ++t) bounds[static_cast<size_t>(t)] = (num_rows * t) / threads;
        }
    }

    struct WorkerOut {
        std::vector<int32_t> tokens;
        std::vector<int32_t> row_lens;
        std::vector<uint8_t> row_has_fb;
        std::vector<FallbackSpan> fallbacks;
    };
    std::vector<WorkerOut> wouts(static_cast<size_t>(threads));

    auto run_worker = [&](int tid) {
        const int64_t r_start = bounds[static_cast<size_t>(tid)];
        const int64_t r_end = bounds[static_cast<size_t>(tid + 1)];
        if (r_start >= r_end) return;

        thread_local ThreadBpeScratch sc;
        sc.reset_ephemeral_cache();

        WorkerOut& wo = wouts[static_cast<size_t>(tid)];
        const int64_t n_local = r_end - r_start;
        wo.row_lens.reserve(static_cast<size_t>(n_local));
        wo.row_has_fb.reserve(static_cast<size_t>(n_local));
        // Heuristic initial reservation (~1 token per 4 bytes)
        if (!indices_ptr) {
            int64_t s0 = 0, e0 = 0, s1 = 0, e1 = 0;
            read_arrow_str_bounds(offsets_ptr, is_large, array_offset + r_start, s0, e0);
            read_arrow_str_bounds(offsets_ptr, is_large, array_offset + r_end - 1, s1, e1);
            wo.tokens.reserve(static_cast<size_t>((e1 - s0) / 3 + n_local + 64));
        } else {
            wo.tokens.reserve(static_cast<size_t>(n_local * 64));
        }

        std::vector<int32_t> row_buf;
        row_buf.reserve(512);

        for (int64_t r = r_start; r < r_end; ++r) {
            int64_t phys = array_offset + (indices_ptr ? indices_ptr[r] : r);
            if (!arrow_is_valid(null_bitmap_ptr, phys)) continue;
            int64_t s_off = 0, e_off = 0;
            read_arrow_str_bounds(offsets_ptr, is_large, phys, s_off, e_off);
            if (e_off <= s_off) continue;

            row_buf.clear();
            bool has_fb = false;
            tokenize_one_document(
                model,
                data_ptr + s_off,
                static_cast<size_t>(e_off - s_off),
                static_cast<uint64_t>(s_off),
                skip_special,
                sc,
                row_buf,
                wo.fallbacks,
                has_fb
            );

            if (!has_fb) {
                if (do_truncate && static_cast<int32_t>(row_buf.size()) > cap) {
                    row_buf.resize(static_cast<size_t>(cap));
                }
                if (add_eos) {
                    row_buf.push_back(eos_id);
                }
                if (row_buf.empty()) continue;
                wo.tokens.insert(wo.tokens.end(), row_buf.begin(), row_buf.end());
                wo.row_lens.push_back(static_cast<int32_t>(row_buf.size()));
                wo.row_has_fb.push_back(0);
            } else {
                // Defer truncation & EOS until fallback spans are spliced in exact order
                wo.tokens.insert(wo.tokens.end(), row_buf.begin(), row_buf.end());
                wo.row_lens.push_back(static_cast<int32_t>(row_buf.size()));
                wo.row_has_fb.push_back(1);
            }
        }
    };

    if (threads == 1) {
        run_worker(0);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(threads));
        for (int t = 0; t < threads; ++t) pool.emplace_back(run_worker, t);
        for (auto& th : pool) th.join();
    }

    // Compute prefix sums across workers and stitch into contiguous output
    size_t total_toks = 0;
    size_t total_rows = 0;
    size_t total_fbs = 0;
    std::vector<size_t> tok_starts(static_cast<size_t>(threads), 0);
    for (int t = 0; t < threads; ++t) {
        tok_starts[static_cast<size_t>(t)] = total_toks;
        total_toks += wouts[static_cast<size_t>(t)].tokens.size();
        total_rows += wouts[static_cast<size_t>(t)].row_lens.size();
        total_fbs += wouts[static_cast<size_t>(t)].fallbacks.size();
    }

    res->tokens.resize(total_toks);
    if (threads == 1 || total_toks < 65536) {
        for (int t = 0; t < threads; ++t) {
            if (!wouts[static_cast<size_t>(t)].tokens.empty()) {
                std::memcpy(
                    res->tokens.data() + tok_starts[static_cast<size_t>(t)],
                    wouts[static_cast<size_t>(t)].tokens.data(),
                    wouts[static_cast<size_t>(t)].tokens.size() * sizeof(int32_t)
                );
            }
        }
    } else {
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(threads));
        for (int t = 0; t < threads; ++t) {
            pool.emplace_back([&, t]() {
                if (!wouts[static_cast<size_t>(t)].tokens.empty()) {
                    std::memcpy(
                        res->tokens.data() + tok_starts[static_cast<size_t>(t)],
                        wouts[static_cast<size_t>(t)].tokens.data(),
                        wouts[static_cast<size_t>(t)].tokens.size() * sizeof(int32_t)
                    );
                }
            });
        }
        for (auto& th : pool) th.join();
    }

    res->row_offsets.resize(total_rows + 1);
    res->row_offsets[0] = 0;
    int64_t acc = 0;
    size_t ridx = 0;
    if (total_fbs > 0) {
        res->needs_splice = true;
        res->row_has_fb.reserve(total_rows);
        res->fallbacks.reserve(total_fbs);
    }
    for (int t = 0; t < threads; ++t) {
        const auto& wo = wouts[static_cast<size_t>(t)];
        for (int32_t rl : wo.row_lens) {
            acc += rl;
            res->row_offsets[++ridx] = acc;
        }
        if (total_fbs > 0) {
            res->row_has_fb.insert(res->row_has_fb.end(), wo.row_has_fb.begin(), wo.row_has_fb.end());
            res->fallbacks.insert(res->fallbacks.end(), wo.fallbacks.begin(), wo.fallbacks.end());
        }
    }
    if (total_fbs == 0) {
        res->refresh_offsets32();
    }
    return res;
}

static void splice_fallbacks_impl(
    TokenizeResult& res,
    const int32_t* fb_tokens,
    const int64_t* fb_offsets,
    int64_t num_fb,
    int32_t max_length,
    int32_t eos_id,
    int num_threads
) {
    if (!res.needs_splice) return;
    const bool add_eos = (eos_id >= 0);
    const bool do_truncate = (max_length > 0);
    const int32_t cap = do_truncate ? (add_eos ? std::max(0, max_length - 1) : max_length) : INT32_MAX;

    const size_t n_rows = res.row_offsets.size() - 1;
    // Pass 1 (O(rows), <1ms): compute exact starting fallback index and final output length for every row.
    std::vector<int64_t> row_fb_start(n_rows, 0);
    std::vector<int64_t> out_row_starts(n_rows, 0);
    std::vector<int32_t> out_row_lens(n_rows, 0);
    int64_t fb_cursor = 0;
    int64_t total_out_toks = 0;
    size_t kept_rows = 0;

    for (size_t r = 0; r < n_rows; ++r) {
        const int64_t s = res.row_offsets[r];
        const int64_t e = res.row_offsets[r + 1];
        if (!res.row_has_fb[r]) {
            int32_t rl = static_cast<int32_t>(e - s);
            out_row_starts[r] = total_out_toks;
            out_row_lens[r] = rl;
            total_out_toks += rl;
            ++kept_rows;
            continue;
        }
        row_fb_start[r] = fb_cursor;
        int64_t raw_len = 0;
        for (int64_t k = s; k < e; ++k) {
            if (res.tokens[static_cast<size_t>(k)] == kFallbackSentinel) {
                if (fb_cursor < num_fb) {
                    raw_len += (fb_offsets[fb_cursor + 1] - fb_offsets[fb_cursor]);
                    ++fb_cursor;
                }
            } else {
                ++raw_len;
            }
        }
        if (do_truncate && raw_len > cap) raw_len = cap;
        if (add_eos) ++raw_len;
        out_row_starts[r] = total_out_toks;
        out_row_lens[r] = static_cast<int32_t>(raw_len);
        if (raw_len > 0) {
            total_out_toks += raw_len;
            ++kept_rows;
        }
    }

    std::vector<int32_t> final_tokens(static_cast<size_t>(total_out_toks));
    std::vector<int64_t> final_offsets(kept_rows + 1);
    final_offsets[0] = 0;
    {
        size_t o = 0;
        int64_t acc = 0;
        for (size_t r = 0; r < n_rows; ++r) {
            if (out_row_lens[r] > 0) {
                acc += out_row_lens[r];
                final_offsets[++o] = acc;
            }
        }
    }

    // Pass 2 (parallel across threads): materialize spliced tokens directly into final_tokens.
    const int threads = std::max(1, std::min<int>(num_threads, static_cast<int>(n_rows)));
    auto splice_worker = [&](int tid) {
        const size_t r0 = (n_rows * static_cast<size_t>(tid)) / static_cast<size_t>(threads);
        const size_t r1 = (n_rows * static_cast<size_t>(tid + 1)) / static_cast<size_t>(threads);
        for (size_t r = r0; r < r1; ++r) {
            const int32_t rl = out_row_lens[r];
            if (rl <= 0) continue;
            const int64_t s = res.row_offsets[r];
            const int64_t e = res.row_offsets[r + 1];
            int32_t* dst = final_tokens.data() + out_row_starts[r];
            if (!res.row_has_fb[r]) {
                std::memcpy(dst, res.tokens.data() + s, static_cast<size_t>(rl) * sizeof(int32_t));
                continue;
            }
            int32_t max_body = add_eos ? (rl - 1) : rl;
            int32_t written = 0;
            int64_t fc = row_fb_start[r];
            for (int64_t k = s; k < e && written < max_body; ++k) {
                int32_t tok = res.tokens[static_cast<size_t>(k)];
                if (tok == kFallbackSentinel) {
                    if (fc < num_fb) {
                        int64_t fs = fb_offsets[fc];
                        int64_t fe = fb_offsets[fc + 1];
                        ++fc;
                        int32_t take = static_cast<int32_t>(std::min<int64_t>(fe - fs, max_body - written));
                        if (take > 0) {
                            std::memcpy(dst + written, fb_tokens + fs, static_cast<size_t>(take) * sizeof(int32_t));
                            written += take;
                        }
                    }
                } else {
                    dst[written++] = tok;
                }
            }
            if (add_eos) {
                dst[written] = eos_id;
            }
        }
    };

    if (threads == 1 || total_out_toks < 65536) {
        for (int t = 0; t < threads; ++t) splice_worker(t);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(threads));
        for (int t = 0; t < threads; ++t) pool.emplace_back(splice_worker, t);
        for (auto& th : pool) th.join();
    }

    res.tokens.swap(final_tokens);
    res.row_offsets.swap(final_offsets);
    res.fallbacks.clear();
    res.row_has_fb.clear();
    res.needs_splice = false;
    res.refresh_offsets32();
}

// ---------------------------------------------------------------------------
// O(1) 3-Level 64-Bit Hierarchical Bitset Exact Best-Fit-Decreasing Packer
// ---------------------------------------------------------------------------

class HierarchicalBitset {
public:
    explicit HierarchicalBitset(int32_t max_val) : max_val_(max_val) {
        n_l0_ = (static_cast<size_t>(max_val) >> 6) + 1;
        n_l1_ = (n_l0_ >> 6) + 1;
        n_l2_ = (n_l1_ >> 6) + 1;
        l0_.assign(n_l0_, 0ULL);
        l1_.assign(n_l1_, 0ULL);
        l2_.assign(n_l2_, 0ULL);
    }

    void reset() noexcept {
        std::memset(l0_.data(), 0, l0_.size() * sizeof(uint64_t));
        std::memset(l1_.data(), 0, l1_.size() * sizeof(uint64_t));
        std::memset(l2_.data(), 0, l2_.size() * sizeof(uint64_t));
    }

    inline void set(int32_t idx) noexcept {
        const size_t w0 = static_cast<size_t>(idx) >> 6;
        const uint64_t prev0 = l0_[w0];
        l0_[w0] = prev0 | (1ULL << (idx & 63));
        if (prev0 == 0) {
            const size_t w1 = w0 >> 6;
            const uint64_t prev1 = l1_[w1];
            l1_[w1] = prev1 | (1ULL << (w0 & 63));
            if (prev1 == 0) {
                const size_t w2 = w1 >> 6;
                l2_[w2] |= (1ULL << (w1 & 63));
            }
        }
    }

    inline void clear(int32_t idx) noexcept {
        const size_t w0 = static_cast<size_t>(idx) >> 6;
        const uint64_t next0 = l0_[w0] & ~(1ULL << (idx & 63));
        l0_[w0] = next0;
        if (next0 == 0) {
            const size_t w1 = w0 >> 6;
            const uint64_t next1 = l1_[w1] & ~(1ULL << (w0 & 63));
            l1_[w1] = next1;
            if (next1 == 0) {
                const size_t w2 = w1 >> 6;
                l2_[w2] &= ~(1ULL << (w1 & 63));
            }
        }
    }

    // O(1) exact smallest set bit >= val (2-3 ctzll instructions for max_val <= 262,144!)
    inline int32_t find_first_ge(int32_t val) const noexcept {
        const size_t w0 = static_cast<size_t>(val) >> 6;
        const uint64_t m0 = l0_[w0] & (~0ULL << (val & 63));
        if (m0 != 0) {
            return static_cast<int32_t>((w0 << 6) + static_cast<size_t>(ctz64(m0)));
        }

        const size_t next_w0 = w0 + 1;
        if (next_w0 < n_l0_) {
            const size_t w1 = next_w0 >> 6;
            const uint64_t m1 = l1_[w1] & (~0ULL << (next_w0 & 63));
            if (m1 != 0) {
                const size_t found_w0 = (w1 << 6) + static_cast<size_t>(ctz64(m1));
                return static_cast<int32_t>((found_w0 << 6) + static_cast<size_t>(ctz64(l0_[found_w0])));
            }
            const size_t next_w1 = w1 + 1;
            if (next_w1 < n_l1_) {
                size_t w2 = next_w1 >> 6;
                uint64_t m2 = l2_[w2] & (~0ULL << (next_w1 & 63));
                while (m2 == 0 && ++w2 < n_l2_) {
                    m2 = l2_[w2];
                }
                if (m2 != 0) {
                    const size_t found_w1 = (w2 << 6) + static_cast<size_t>(ctz64(m2));
                    const size_t found_w0 = (found_w1 << 6) + static_cast<size_t>(ctz64(l1_[found_w1]));
                    return static_cast<int32_t>((found_w0 << 6) + static_cast<size_t>(ctz64(l0_[found_w0])));
                }
            }
        }
        return max_val_;
    }

private:
    int32_t max_val_;
    size_t n_l0_, n_l1_, n_l2_;
    std::vector<uint64_t> l0_, l1_, l2_;
};

struct PackBfdResult {
    int num_cols = 0;
    std::vector<std::vector<uint8_t>> col_values;  // raw byte buffer per column
    std::vector<int64_t> col_offsets;              // length = total_bins + 1
    std::vector<int32_t> col_offsets32;            // populated when total_elements <= INT32_MAX
    std::vector<int32_t> seq_len_offsets;          // length = total_bins + 1
    std::vector<int64_t> seq_len_values;           // flattened per-fragment lengths (int64)
    std::vector<int32_t> seq_len_values32;         // flattened per-fragment lengths (int32)
    int64_t total_bins = 0;
    int64_t total_elements = 0;
    int64_t total_fragments = 0;
};

struct FragDesc {
    int64_t orig_start;
    int32_t length;
};

static PackBfdResult* pack_bfd_impl(
    int num_cols,
    const void* const* values_ptrs,
    const void* const* offsets_ptrs,
    const int* is_large,
    const int64_t* array_offsets,
    const int* elem_bytes,
    int64_t num_rows,
    int32_t seq_length,
    int overflow_mode,  // 0 = truncate, 1 = split
    int64_t batch_size,
    int num_threads
) {
    auto* res = new PackBfdResult();
    res->num_cols = num_cols;
    res->col_values.resize(static_cast<size_t>(num_cols));
    if (num_rows <= 0 || num_cols <= 0 || seq_length <= 0) {
        res->col_offsets.push_back(0);
        res->col_offsets32.push_back(0);
        res->seq_len_offsets.push_back(0);
        return res;
    }

    const int64_t eff_batch = (batch_size > 0 && batch_size < num_rows) ? batch_size : num_rows;
    const int64_t num_batches = (num_rows + eff_batch - 1) / eff_batch;
    const int threads = std::max(1, std::min<int>(num_threads, static_cast<int>(num_batches)));

    struct BatchPlan {
        std::vector<FragDesc> ordered_frags;  // fragments in final bin order (zero intermediate token copy!)
        std::vector<int32_t> bin_lengths;
        std::vector<int32_t> bin_counts;
        std::vector<int64_t> col_base_delta;
        int64_t total_elems = 0;
    };
    std::vector<BatchPlan> plans(static_cast<size_t>(num_batches));

    // Pass 1 (parallel): O(1) hierarchical-bitset BFD binning only (fits in L1 cache, zero token copies!).
    auto plan_range = [&](int tid) {
        const int64_t b_start = (num_batches * tid) / threads;
        const int64_t b_end = (num_batches * (tid + 1)) / threads;
        if (b_start >= b_end) return;

        HierarchicalBitset bitset(seq_length);
        std::vector<int32_t> q_head(static_cast<size_t>(seq_length + 1), -1);
        std::vector<int32_t> q_tail(static_cast<size_t>(seq_length + 1), -1);
        std::vector<int32_t> touched_spaces;
        touched_spaces.reserve(1024);

        std::vector<FragDesc> frags;
        std::vector<uint64_t> sort_keys;
        std::vector<int32_t> bin_q_next;
        std::vector<int32_t> bin_frag_head;
        std::vector<int32_t> bin_frag_tail;
        std::vector<int32_t> bin_len;
        std::vector<int32_t> bin_cnt;
        std::vector<int32_t> frag_next;

        const void* off0 = offsets_ptrs[0];
        const int large0 = is_large[0];
        const int64_t aoff0 = array_offsets[0];

        for (int64_t bi = b_start; bi < b_end; ++bi) {
            const int64_t r0 = bi * eff_batch;
            const int64_t r1 = std::min(num_rows, r0 + eff_batch);
            frags.clear();
            int64_t batch_elems = 0;

            if (overflow_mode == 2) {
                // Exact TRL _pack_wrapped + _pack_wrapped_with_document_lengths
                BatchPlan& bp = plans[static_cast<size_t>(bi)];
                int32_t cur_len = 0;
                int32_t cur_cnt = 0;
                for (int64_t r = r0; r < r1; ++r) {
                    int64_t s = 0, e = 0;
                    read_arrow_str_bounds(off0, large0, aoff0 + r, s, e);
                    int64_t cur = s;
                    int64_t rem = e - s;
                    while (rem > 0) {
                        int32_t space = seq_length - cur_len;
                        int32_t take = static_cast<int32_t>(std::min<int64_t>(rem, space));
                        bp.ordered_frags.push_back({cur, take});
                        batch_elems += take;
                        cur_len += take;
                        cur_cnt += 1;
                        cur += take;
                        rem -= take;
                        if (cur_len == seq_length) {
                            bp.bin_lengths.push_back(cur_len);
                            bp.bin_counts.push_back(cur_cnt);
                            cur_len = 0;
                            cur_cnt = 0;
                        }
                    }
                }
                if (cur_len > 0) {
                    bp.bin_lengths.push_back(cur_len);
                    bp.bin_counts.push_back(cur_cnt);
                }
                bp.total_elems = batch_elems;
                if (batch_elems > 0) {
                    bp.col_base_delta.assign(static_cast<size_t>(num_cols), 0);
                    int64_t s0 = 0, e0 = 0;
                    read_arrow_str_bounds(off0, large0, aoff0 + r0, s0, e0);
                    for (int c = 0; c < num_cols; ++c) {
                        int64_t sc = 0, ec = 0;
                        read_arrow_str_bounds(offsets_ptrs[c], is_large[c], array_offsets[c] + r0, sc, ec);
                        bp.col_base_delta[static_cast<size_t>(c)] = sc - s0;
                    }
                }
                continue;
            }

            for (int64_t r = r0; r < r1; ++r) {
                int64_t s = 0, e = 0;
                read_arrow_str_bounds(off0, large0, aoff0 + r, s, e);
                int64_t len = e - s;
                if (len <= 0) continue;
                if (overflow_mode == 0) {
                    int32_t fl = static_cast<int32_t>(std::min<int64_t>(len, seq_length));
                    frags.push_back({s, fl});
                    batch_elems += fl;
                } else {
                    int64_t cur = s;
                    int64_t rem = len;
                    while (rem > 0) {
                        int32_t fl = static_cast<int32_t>(std::min<int64_t>(rem, seq_length));
                        frags.push_back({cur, fl});
                        batch_elems += fl;
                        cur += fl;
                        rem -= fl;
                    }
                }
            }

            const size_t M = frags.size();
            if (M == 0) continue;

            sort_keys.resize(M);
            for (size_t i = 0; i < M; ++i) {
                sort_keys[i] = (static_cast<uint64_t>(static_cast<uint32_t>(seq_length - frags[i].length)) << 32) |
                               static_cast<uint32_t>(i);
            }
            std::sort(sort_keys.begin(), sort_keys.end());

            bitset.reset();
            for (int32_t sp : touched_spaces) {
                q_head[static_cast<size_t>(sp)] = -1;
                q_tail[static_cast<size_t>(sp)] = -1;
            }
            touched_spaces.clear();
            bitset.set(seq_length);

            bin_q_next.clear();
            bin_frag_head.clear();
            bin_frag_tail.clear();
            bin_len.clear();
            bin_cnt.clear();
            frag_next.assign(M, -1);

            for (size_t k = 0; k < M; ++k) {
                const int32_t fidx = static_cast<int32_t>(sort_keys[k] & 0xFFFFFFFFU);
                const int32_t flen = frags[static_cast<size_t>(fidx)].length;

                const int32_t space = bitset.find_first_ge(flen);
                int32_t b = -1;
                if (space < seq_length) {
                    b = q_head[static_cast<size_t>(space)];
                    int32_t nxt = bin_q_next[static_cast<size_t>(b)];
                    q_head[static_cast<size_t>(space)] = nxt;
                    if (nxt < 0) {
                        q_tail[static_cast<size_t>(space)] = -1;
                        bitset.clear(space);
                    }
                } else {
                    b = static_cast<int32_t>(bin_len.size());
                    bin_q_next.push_back(-1);
                    bin_frag_head.push_back(-1);
                    bin_frag_tail.push_back(-1);
                    bin_len.push_back(0);
                    bin_cnt.push_back(0);
                }

                frag_next[static_cast<size_t>(fidx)] = -1;
                if (bin_frag_head[static_cast<size_t>(b)] < 0) {
                    bin_frag_head[static_cast<size_t>(b)] = fidx;
                    bin_frag_tail[static_cast<size_t>(b)] = fidx;
                } else {
                    frag_next[static_cast<size_t>(bin_frag_tail[static_cast<size_t>(b)])] = fidx;
                    bin_frag_tail[static_cast<size_t>(b)] = fidx;
                }
                bin_len[static_cast<size_t>(b)] += flen;
                bin_cnt[static_cast<size_t>(b)] += 1;

                const int32_t rem = space - flen;
                if (rem > 0) {
                    bin_q_next[static_cast<size_t>(b)] = -1;
                    if (q_head[static_cast<size_t>(rem)] < 0) {
                        q_head[static_cast<size_t>(rem)] = b;
                        q_tail[static_cast<size_t>(rem)] = b;
                        touched_spaces.push_back(rem);
                        bitset.set(rem);
                    } else {
                        bin_q_next[static_cast<size_t>(q_tail[static_cast<size_t>(rem)])] = b;
                        q_tail[static_cast<size_t>(rem)] = b;
                    }
                }
            }

            BatchPlan& bp = plans[static_cast<size_t>(bi)];
            bp.total_elems = batch_elems;
            bp.bin_lengths = bin_len;
            bp.bin_counts = bin_cnt;
            bp.ordered_frags.reserve(M);
            bp.col_base_delta.assign(static_cast<size_t>(num_cols), 0);
            int64_t s0 = 0, e0 = 0;
            read_arrow_str_bounds(off0, large0, aoff0 + r0, s0, e0);
            for (int c = 0; c < num_cols; ++c) {
                int64_t sc = 0, ec = 0;
                read_arrow_str_bounds(offsets_ptrs[c], is_large[c], array_offsets[c] + r0, sc, ec);
                bp.col_base_delta[static_cast<size_t>(c)] = sc - s0;
            }
            for (size_t b = 0; b < bin_len.size(); ++b) {
                for (int32_t f = bin_frag_head[b]; f >= 0; f = frag_next[static_cast<size_t>(f)]) {
                    bp.ordered_frags.push_back(frags[static_cast<size_t>(f)]);
                }
            }
        }
    };

    if (threads == 1) {
        plan_range(0);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(threads));
        for (int t = 0; t < threads; ++t) pool.emplace_back(plan_range, t);
        for (auto& th : pool) th.join();
    }

    // Prefix sums & single allocation of final contiguous output buffers
    int64_t total_bins = 0;
    int64_t total_elems = 0;
    int64_t total_frags = 0;
    std::vector<int64_t> elem_starts(static_cast<size_t>(num_batches), 0);
    std::vector<int64_t> frag_starts(static_cast<size_t>(num_batches), 0);
    for (int64_t bi = 0; bi < num_batches; ++bi) {
        elem_starts[static_cast<size_t>(bi)] = total_elems;
        frag_starts[static_cast<size_t>(bi)] = total_frags;
        total_bins += static_cast<int64_t>(plans[static_cast<size_t>(bi)].bin_lengths.size());
        total_elems += plans[static_cast<size_t>(bi)].total_elems;
        total_frags += static_cast<int64_t>(plans[static_cast<size_t>(bi)].ordered_frags.size());
    }

    res->total_bins = total_bins;
    res->total_elements = total_elems;
    res->total_fragments = total_frags;
    res->col_offsets.resize(static_cast<size_t>(total_bins + 1));
    res->seq_len_offsets.resize(static_cast<size_t>(total_bins + 1));
    res->seq_len_values.resize(static_cast<size_t>(total_frags));
    res->seq_len_values32.resize(static_cast<size_t>(total_frags));
    const bool fit32 = (total_elems <= INT32_MAX);
    if (fit32) res->col_offsets32.resize(static_cast<size_t>(total_bins + 1));
    for (int c = 0; c < num_cols; ++c) {
        res->col_values[static_cast<size_t>(c)].resize(
            static_cast<size_t>(total_elems) * static_cast<size_t>(elem_bytes[c]));
    }

    res->col_offsets[0] = 0;
    if (fit32) res->col_offsets32[0] = 0;
    res->seq_len_offsets[0] = 0;
    int64_t acc_elem = 0;
    int32_t acc_frag = 0;
    size_t bin_cursor = 0;
    for (int64_t bi = 0; bi < num_batches; ++bi) {
        const auto& bp = plans[static_cast<size_t>(bi)];
        for (size_t k = 0; k < bp.bin_lengths.size(); ++k) {
            acc_elem += bp.bin_lengths[k];
            acc_frag += bp.bin_counts[k];
            res->col_offsets[++bin_cursor] = acc_elem;
            if (fit32) res->col_offsets32[bin_cursor] = static_cast<int32_t>(acc_elem);
            res->seq_len_offsets[bin_cursor] = acc_frag;
        }
    }

    // Pass 2 (parallel): single-pass direct gather from input Arrow buffers into final contiguous output buffers!
    auto gather_range = [&](int tid) {
        const int64_t b_start = (num_batches * tid) / threads;
        const int64_t b_end = (num_batches * (tid + 1)) / threads;
        for (int64_t bi = b_start; bi < b_end; ++bi) {
            const auto& bp = plans[static_cast<size_t>(bi)];
            if (bp.total_elems == 0) continue;
            size_t frag_out = static_cast<size_t>(frag_starts[static_cast<size_t>(bi)]);
            size_t elem_out = static_cast<size_t>(elem_starts[static_cast<size_t>(bi)]);
            for (const auto& fd : bp.ordered_frags) {
                res->seq_len_values[frag_out] = fd.length;
                res->seq_len_values32[frag_out] = fd.length;
                ++frag_out;
                for (int c = 0; c < num_cols; ++c) {
                    const size_t eb = static_cast<size_t>(elem_bytes[c]);
                    const uint8_t* src = static_cast<const uint8_t*>(values_ptrs[c]) +
                                         static_cast<size_t>(fd.orig_start + bp.col_base_delta[static_cast<size_t>(c)]) * eb;
                    uint8_t* dst = res->col_values[static_cast<size_t>(c)].data() + elem_out * eb;
                    std::memcpy(dst, src, static_cast<size_t>(fd.length) * eb);
                }
                elem_out += static_cast<size_t>(fd.length);
            }
        }
    };

    if (threads == 1 || total_elems < 65536) {
        for (int t = 0; t < threads; ++t) gather_range(t);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(threads));
        for (int t = 0; t < threads; ++t) pool.emplace_back(gather_range, t);
        for (auto& th : pool) th.join();
    }
    return res;
}

}  // namespace halo_native

// ---------------------------------------------------------------------------
// Stable C ABI exports for ctypes
// ---------------------------------------------------------------------------

extern "C" {

void halo_init_unicode_table(const uint8_t* table_64k) {
    if (!table_64k) return;
    std::memcpy(halo_native::g_ucd_bmp, table_64k, 65536);
    halo_native::g_ucd_bmp_ready = true;
}

const char* halo_native_simd_isa() {
#if defined(HALO_SIMD_AVX512)
    return "avx512";
#elif defined(HALO_SIMD_AVX2)
    return "avx2";
#elif defined(HALO_SIMD_NEON)
    return "neon";
#else
    return "scalar";
#endif
}

int halo_native_has_openmp() {
#if defined(_OPENMP)
    return 1;
#else
    return 0;
#endif
}

void* halo_bpe_load_json(const char* json_bytes, size_t json_len, int* out_mode, size_t* out_vocab, size_t* out_merges) {
    auto* m = new halo_native::NativeBpeModel();
    if (!m->compile_from_json(json_bytes, json_len)) {
        delete m;
        if (out_mode) *out_mode = halo_native::MODE_UNSUPPORTED;
        return nullptr;
    }
    if (out_mode) *out_mode = static_cast<int>(m->mode);
    if (out_vocab) *out_vocab = m->vocab_size;
    if (out_merges) *out_merges = m->merge_count;
    return m;
}

void halo_bpe_free(void* model_ptr) {
    delete static_cast<halo_native::NativeBpeModel*>(model_ptr);
}

void* halo_bpe_tokenize_arrow(
    void* model_ptr,
    const uint8_t* data_ptr,
    const void* offsets_ptr,
    const uint8_t* null_bitmap_ptr,
    int64_t array_offset,
    const int64_t* indices_ptr,
    int64_t num_rows,
    int is_large,
    int32_t max_length,
    int32_t eos_id,
    int split_special_tokens,
    int num_threads
) {
    auto* model = static_cast<const halo_native::NativeBpeModel*>(model_ptr);
    if (!model || model->mode == halo_native::MODE_UNSUPPORTED) return nullptr;
    return halo_native::tokenize_arrow_impl(
        *model,
        data_ptr,
        offsets_ptr,
        null_bitmap_ptr,
        array_offset,
        indices_ptr,
        num_rows,
        is_large,
        max_length,
        eos_id,
        split_special_tokens,
        num_threads
    );
}

void halo_tok_result_info(
    void* res_ptr,
    const int32_t** out_tokens,
    int64_t* out_num_tokens,
    const int64_t** out_row_offsets,
    const int32_t** out_row_offsets32,
    int64_t* out_num_rows,
    int64_t* out_num_fallbacks
) {
    auto* res = static_cast<const halo_native::TokenizeResult*>(res_ptr);
    *out_tokens = res->tokens.empty() ? nullptr : res->tokens.data();
    *out_num_tokens = static_cast<int64_t>(res->tokens.size());
    *out_row_offsets = res->row_offsets.data();
    *out_row_offsets32 = res->row_offsets32.empty() ? nullptr : res->row_offsets32.data();
    *out_num_rows = static_cast<int64_t>(res->row_offsets.size()) - 1;
    *out_num_fallbacks = static_cast<int64_t>(res->fallbacks.size());
}

void halo_tok_result_copy_fallbacks(void* res_ptr, uint64_t* out_starts, uint32_t* out_lens) {
    auto* res = static_cast<const halo_native::TokenizeResult*>(res_ptr);
    for (size_t i = 0; i < res->fallbacks.size(); ++i) {
        out_starts[i] = res->fallbacks[i].byte_start;
        out_lens[i] = res->fallbacks[i].byte_len;
    }
}

void halo_tok_result_splice_fallbacks(
    void* res_ptr,
    const int32_t* fb_tokens,
    const int64_t* fb_offsets,
    int64_t num_fb,
    int32_t max_length,
    int32_t eos_id,
    int num_threads
) {
    auto* res = static_cast<halo_native::TokenizeResult*>(res_ptr);
    halo_native::splice_fallbacks_impl(*res, fb_tokens, fb_offsets, num_fb, max_length, eos_id, num_threads);
}

void halo_tok_result_free(void* res_ptr) {
    delete static_cast<halo_native::TokenizeResult*>(res_ptr);
}

void* halo_pack_bfd_arrow(
    int num_cols,
    const void* const* values_ptrs,
    const void* const* offsets_ptrs,
    const int* is_large,
    const int64_t* array_offsets,
    const int* elem_bytes,
    int64_t num_rows,
    int32_t seq_length,
    int overflow_mode,
    int64_t batch_size,
    int num_threads
) {
    return halo_native::pack_bfd_impl(
        num_cols,
        values_ptrs,
        offsets_ptrs,
        is_large,
        array_offsets,
        elem_bytes,
        num_rows,
        seq_length,
        overflow_mode,
        batch_size,
        num_threads
    );
}

void halo_pack_result_info(
    void* res_ptr,
    int64_t* out_num_bins,
    int64_t* out_total_elements,
    int64_t* out_total_fragments,
    const int64_t** out_col_offsets,
    const int32_t** out_col_offsets32,
    const int32_t** out_seq_len_offsets,
    const int64_t** out_seq_len_values,
    const int32_t** out_seq_len_values32
) {
    auto* res = static_cast<const halo_native::PackBfdResult*>(res_ptr);
    *out_num_bins = res->total_bins;
    *out_total_elements = res->total_elements;
    *out_total_fragments = res->total_fragments;
    *out_col_offsets = res->col_offsets.data();
    *out_col_offsets32 = res->col_offsets32.empty() ? nullptr : res->col_offsets32.data();
    *out_seq_len_offsets = res->seq_len_offsets.data();
    *out_seq_len_values = res->seq_len_values.empty() ? nullptr : res->seq_len_values.data();
    *out_seq_len_values32 = res->seq_len_values32.empty() ? nullptr : res->seq_len_values32.data();
}

const uint8_t* halo_pack_result_col_data(void* res_ptr, int col_idx, int64_t* out_byte_len) {
    auto* res = static_cast<const halo_native::PackBfdResult*>(res_ptr);
    const auto& buf = res->col_values[static_cast<size_t>(col_idx)];
    if (out_byte_len) *out_byte_len = static_cast<int64_t>(buf.size());
    return buf.empty() ? nullptr : buf.data();
}

void halo_pack_result_free(void* res_ptr) {
    delete static_cast<halo_native::PackBfdResult*>(res_ptr);
}

}  // extern "C"
