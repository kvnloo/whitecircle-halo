// Clean-room C++20/SIMD universal BPE tokenizer and O(1) hierarchical bitset BFD packer.
// Supports ByteLevel BPE (O200K/Tekken/Qwen2/CL100K/GPT2) and SentencePiece BPE with
// dynamic tokenizer.json compilation, ephemeral per-call L1 word cache, and zero-copy Arrow I/O.

#if !defined(HALO_TU) || HALO_TU == 1 || HALO_TU == 5 || HALO_TU == 6 || HALO_TU == 7
#include <algorithm>
#include <atomic>
#include <thread>
#endif
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#if defined(__AVX512F__) && defined(__AVX512BW__)
#if !defined(HALO_TU) || HALO_TU == 3 || HALO_TU == 4 || HALO_TU == 5
#include <immintrin.h>
#endif
#define HALO_SIMD_AVX512 1
#elif defined(__AVX2__)
#if !defined(HALO_TU) || HALO_TU == 3 || HALO_TU == 4 || HALO_TU == 5
#include <immintrin.h>
#endif
#define HALO_SIMD_AVX2 1
#elif defined(__ARM_NEON) || defined(__aarch64__)
#if !defined(HALO_TU) || HALO_TU == 3 || HALO_TU == 4 || HALO_TU == 5
#include <arm_neon.h>
#endif
#define HALO_SIMD_NEON 1
#endif

#if defined(__GNUC__) || defined(__clang__)
#define HALO_INTERNAL __attribute__((visibility("hidden")))
#define HALO_NOINLINE __attribute__((noinline))
#define HALO_LIKELY(x) __builtin_expect(!!(x), 1)
#else
#define HALO_INTERNAL
#define HALO_NOINLINE
#define HALO_LIKELY(x) (x)
#endif

namespace halo_native {

// ---------------------------------------------------------------------------
// Constants & fast hashing
// ---------------------------------------------------------------------------

inline constexpr int32_t kFallbackSentinel = INT32_MIN;
inline constexpr uint64_t kEmptyMergeKey = UINT64_MAX;
inline constexpr uint32_t kL1CacheBits = 15;
inline constexpr uint32_t kL1CacheSlots = 1U << kL1CacheBits;  // 32,768 x 16B = 512 KB zero-split inline cache
inline constexpr uint32_t kMedCacheBits = 12;
inline constexpr uint32_t kMedCacheSlots = 1U << kMedCacheBits;  // 4,096 x 24B = 96 KB medium-word cache (9..96B)
inline constexpr uint32_t kMedCacheMask = kMedCacheSlots - 1;
inline constexpr size_t kMaxInlineCacheWordLen = 8;
inline constexpr size_t kMaxCachedWordLen = 96;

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

inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline uint64_t hash_bytes64(const uint8_t* p, size_t len) noexcept {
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

inline uint32_t cache_slot_inline(uint64_t raw, size_t len) noexcept {
    // 1-multiply Fibonacci hash into kL1CacheBits high bits (uniform avalanche, 3 cycles).
    return static_cast<uint32_t>(
        ((raw ^ (static_cast<uint64_t>(len) << 56)) * 11400714819323198485ULL) >> (64 - kL1CacheBits)
    );
}

inline uint64_t load_padded_u64(const uint8_t* p, size_t len) noexcept {
    // Exact zero-padded little-endian load for 1 <= len <= 8 with zero library calls.
    if (len >= 4) {
        uint32_t lo = 0, hi = 0;
        std::memcpy(&lo, p, 4);
        std::memcpy(&hi, p + len - 4, 4);
        return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << ((len - 4) * 8));
    }
    if (len >= 2) {
        uint16_t lo = 0;
        std::memcpy(&lo, p, 2);
        uint64_t v = lo;
        if (len == 3) v |= static_cast<uint64_t>(p[2]) << 16;
        return v;
    }
    return len ? static_cast<uint64_t>(p[0]) : 0ULL;
}

inline int ctz64(uint64_t x) noexcept {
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

inline const uint8_t* ascii_class_table() noexcept {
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

#if !defined(HALO_TU) || HALO_TU == 5
struct PrescanFlags {
    bool has_non_ascii;
    bool has_starter;
};

static inline PrescanFlags simd_prescan_doc(
    const uint8_t* data,
    size_t len,
    const uint8_t* starter_bytes,
    int num_starters,
    const uint64_t starter_bitmap[4],
    const uint8_t starter_lo_mask[16],
    const uint8_t starter_hi_mask[16]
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
    if (num_starters <= 8 && len >= 32) {
        __m256i acc_or0 = _mm256_setzero_si256();
        __m256i acc_or1 = _mm256_setzero_si256();
        __m256i acc_st0 = _mm256_setzero_si256();
        __m256i acc_st1 = _mm256_setzero_si256();
        if (num_starters == 0) {
            for (; i + 64 <= len; i += 64) {
                acc_or0 = _mm256_or_si256(acc_or0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i)));
                acc_or1 = _mm256_or_si256(acc_or1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 32)));
            }
            for (; i + 32 <= len; i += 32) {
                acc_or0 = _mm256_or_si256(acc_or0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i)));
            }
            has_non_ascii = (_mm256_movemask_epi8(_mm256_or_si256(acc_or0, acc_or1)) != 0);
        } else if (num_starters <= 4) {
            const __m256i s0 = _mm256_set1_epi8(static_cast<char>(starter_bytes[0]));
            const __m256i s1 = num_starters > 1 ? _mm256_set1_epi8(static_cast<char>(starter_bytes[1])) : s0;
            const __m256i s2 = num_starters > 2 ? _mm256_set1_epi8(static_cast<char>(starter_bytes[2])) : s0;
            const __m256i s3 = num_starters > 3 ? _mm256_set1_epi8(static_cast<char>(starter_bytes[3])) : s0;
            auto chk = [&](__m256i v) -> __m256i {
                __m256i m = _mm256_cmpeq_epi8(v, s0);
                if (num_starters > 1) m = _mm256_or_si256(m, _mm256_cmpeq_epi8(v, s1));
                if (num_starters > 2) m = _mm256_or_si256(m, _mm256_cmpeq_epi8(v, s2));
                if (num_starters > 3) m = _mm256_or_si256(m, _mm256_cmpeq_epi8(v, s3));
                return m;
            };
            for (; i + 64 <= len; i += 64) {
                __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
                __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 32));
                acc_or0 = _mm256_or_si256(acc_or0, v0);
                acc_or1 = _mm256_or_si256(acc_or1, v1);
                acc_st0 = _mm256_or_si256(acc_st0, chk(v0));
                acc_st1 = _mm256_or_si256(acc_st1, chk(v1));
            }
            for (; i + 32 <= len; i += 32) {
                __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
                acc_or0 = _mm256_or_si256(acc_or0, v0);
                acc_st0 = _mm256_or_si256(acc_st0, chk(v0));
            }
            has_non_ascii = (_mm256_movemask_epi8(_mm256_or_si256(acc_or0, acc_or1)) != 0);
            has_starter = (_mm256_movemask_epi8(_mm256_or_si256(acc_st0, acc_st1)) != 0);
        } else {
            const __m128i lo128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(starter_lo_mask));
            const __m128i hi128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(starter_hi_mask));
            const __m256i vlo = _mm256_broadcastsi128_si256(lo128);
            const __m256i vhi = _mm256_broadcastsi128_si256(hi128);
            const __m256i mask0f = _mm256_set1_epi8(0x0F);
            auto chk_tbl = [&](__m256i v) -> __m256i {
                __m256i lo = _mm256_shuffle_epi8(vlo, _mm256_and_si256(v, mask0f));
                __m256i hi = _mm256_shuffle_epi8(vhi, _mm256_and_si256(_mm256_srli_epi16(v, 4), mask0f));
                return _mm256_and_si256(lo, hi);
            };
            for (; i + 64 <= len; i += 64) {
                __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
                __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 32));
                acc_or0 = _mm256_or_si256(acc_or0, v0);
                acc_or1 = _mm256_or_si256(acc_or1, v1);
                acc_st0 = _mm256_or_si256(acc_st0, chk_tbl(v0));
                acc_st1 = _mm256_or_si256(acc_st1, chk_tbl(v1));
            }
            for (; i + 32 <= len; i += 32) {
                __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
                acc_or0 = _mm256_or_si256(acc_or0, v0);
                acc_st0 = _mm256_or_si256(acc_st0, chk_tbl(v0));
            }
            __m256i st = _mm256_or_si256(acc_st0, acc_st1);
            has_non_ascii = (_mm256_movemask_epi8(_mm256_or_si256(acc_or0, acc_or1)) != 0);
            has_starter = (!_mm256_testz_si256(st, st));
        }
    }
#elif defined(HALO_SIMD_NEON)
    if (num_starters <= 8 && len >= 16) {
        uint8x16_t acc_or0 = vdupq_n_u8(0), acc_or1 = vdupq_n_u8(0);
        uint8x16_t acc_st0 = vdupq_n_u8(0), acc_st1 = vdupq_n_u8(0);
        if (num_starters == 0) {
            for (; i + 64 <= len; i += 64) {
                acc_or0 = vorrq_u8(acc_or0, vorrq_u8(vld1q_u8(data + i), vld1q_u8(data + i + 16)));
                acc_or1 = vorrq_u8(acc_or1, vorrq_u8(vld1q_u8(data + i + 32), vld1q_u8(data + i + 48)));
            }
            for (; i + 16 <= len; i += 16) acc_or0 = vorrq_u8(acc_or0, vld1q_u8(data + i));
            has_non_ascii = (vmaxvq_u8(vorrq_u8(acc_or0, acc_or1)) >= 0x80);
        } else if (num_starters <= 4) {
            const uint8x16_t s0 = vdupq_n_u8(starter_bytes[0]);
            const uint8x16_t s1 = num_starters > 1 ? vdupq_n_u8(starter_bytes[1]) : s0;
            const uint8x16_t s2 = num_starters > 2 ? vdupq_n_u8(starter_bytes[2]) : s0;
            const uint8x16_t s3 = num_starters > 3 ? vdupq_n_u8(starter_bytes[3]) : s0;
            auto chk = [&](uint8x16_t v) -> uint8x16_t {
                uint8x16_t m = vceqq_u8(v, s0);
                if (num_starters > 1) m = vorrq_u8(m, vceqq_u8(v, s1));
                if (num_starters > 2) m = vorrq_u8(m, vceqq_u8(v, s2));
                if (num_starters > 3) m = vorrq_u8(m, vceqq_u8(v, s3));
                return m;
            };
            for (; i + 32 <= len; i += 32) {
                uint8x16_t v0 = vld1q_u8(data + i);
                uint8x16_t v1 = vld1q_u8(data + i + 16);
                acc_or0 = vorrq_u8(acc_or0, v0);
                acc_or1 = vorrq_u8(acc_or1, v1);
                acc_st0 = vorrq_u8(acc_st0, chk(v0));
                acc_st1 = vorrq_u8(acc_st1, chk(v1));
            }
            for (; i + 16 <= len; i += 16) {
                uint8x16_t v0 = vld1q_u8(data + i);
                acc_or0 = vorrq_u8(acc_or0, v0);
                acc_st0 = vorrq_u8(acc_st0, chk(v0));
            }
            has_non_ascii = (vmaxvq_u8(vorrq_u8(acc_or0, acc_or1)) >= 0x80);
            has_starter = (vmaxvq_u8(vorrq_u8(acc_st0, acc_st1)) != 0);
        } else {
            const uint8x16_t vlo = vld1q_u8(starter_lo_mask);
            const uint8x16_t vhi = vld1q_u8(starter_hi_mask);
            const uint8x16_t mask0f = vdupq_n_u8(0x0F);
            for (; i + 32 <= len; i += 32) {
                uint8x16_t v0 = vld1q_u8(data + i);
                uint8x16_t v1 = vld1q_u8(data + i + 16);
                acc_or0 = vorrq_u8(acc_or0, v0);
                acc_or1 = vorrq_u8(acc_or1, v1);
                acc_st0 = vorrq_u8(acc_st0, vandq_u8(vqtbl1q_u8(vlo, vandq_u8(v0, mask0f)), vqtbl1q_u8(vhi, vshrq_n_u8(v0, 4))));
                acc_st1 = vorrq_u8(acc_st1, vandq_u8(vqtbl1q_u8(vlo, vandq_u8(v1, mask0f)), vqtbl1q_u8(vhi, vshrq_n_u8(v1, 4))));
            }
            for (; i + 16 <= len; i += 16) {
                uint8x16_t v0 = vld1q_u8(data + i);
                acc_or0 = vorrq_u8(acc_or0, v0);
                acc_st0 = vorrq_u8(acc_st0, vandq_u8(vqtbl1q_u8(vlo, vandq_u8(v0, mask0f)), vqtbl1q_u8(vhi, vshrq_n_u8(v0, 4))));
            }
            has_non_ascii = (vmaxvq_u8(vorrq_u8(acc_or0, acc_or1)) >= 0x80);
            has_starter = (vmaxvq_u8(vorrq_u8(acc_st0, acc_st1)) != 0);
        }
    }
#endif
    (void)starter_bytes;
    (void)starter_lo_mask;
    (void)starter_hi_mask;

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
    } else {
        for (; i < len; ++i) {
            uint8_t b = data[i];
            if (b >= 0x80) has_non_ascii = true;
            if ((starter_bitmap[b >> 6] >> (b & 63)) & 1ULL) has_starter = true;
        }
    }
    return {has_non_ascii, has_starter};
}
#endif

#if !defined(HALO_TU) || HALO_TU == 4 || HALO_TU == 5
// SIMD accelerated scanner for the next non-ASCII byte (>= 0x80) in s[pos..len)
static inline size_t find_next_non_ascii(const uint8_t* p, size_t pos, size_t len) noexcept {
#if defined(HALO_SIMD_AVX512)
    const __m512i v_high = _mm512_set1_epi8(static_cast<char>(0x80));
    while (pos + 64 <= len) {
        __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(p + pos));
        __mmask64 m = _mm512_test_epi8_mask(v, v_high);
        if (m != 0) return pos + static_cast<size_t>(__builtin_ctzll(m));
        pos += 64;
    }
#elif defined(HALO_SIMD_AVX2)
    while (pos + 32 <= len) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + pos));
        uint32_t m = static_cast<uint32_t>(_mm256_movemask_epi8(v));
        if (m != 0) return pos + static_cast<size_t>(__builtin_ctz(m));
        pos += 32;
    }
#elif defined(HALO_SIMD_NEON)
    while (pos + 16 <= len) {
        uint8x16_t v = vld1q_u8(p + pos);
        if (vmaxvq_u8(v) >= 0x80) {
            while (pos < len && p[pos] < 0x80) ++pos;
            return pos;
        }
        pos += 16;
    }
#endif
    while (pos + 8 <= len) {
        uint64_t v;
        std::memcpy(&v, p + pos, 8);
        if (v & 0x8080808080808080ULL) {
            while (pos < len && p[pos] < 0x80) ++pos;
            return pos;
        }
        pos += 8;
    }
    while (pos < len && p[pos] < 0x80) ++pos;
    return pos;
}
#endif

#if !defined(HALO_TU) || HALO_TU == 3 || HALO_TU == 4
// SIMD accelerated scanner for ASCII lowercase runs [a-z]+ (for long tokens)
inline size_t scan_lower_run(const uint8_t* p, size_t pos, size_t len) noexcept {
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

inline size_t scan_alpha_run(const uint8_t* p, size_t pos, size_t len) noexcept {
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
#endif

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

inline const ByteLevelTables& byte_level_tables() noexcept {
    static const ByteLevelTables tbl;
    return tbl;
}

inline bool decode_utf8_cp(const uint8_t* s, size_t len, size_t& pos, uint32_t& cp) noexcept {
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

inline void append_utf8_cp(std::string& out, uint32_t cp) {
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
inline bool bytelevel_str_to_raw(const uint8_t* s, size_t len, std::string& out) {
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

    uint32_t append_arena(const uint8_t* p, size_t len) {
        uint32_t off = static_cast<uint32_t>(arena_.size());
        arena_.insert(arena_.end(), p, p + len);
        return off;
    }

    inline void insert_prehashed(uint64_t h, uint32_t off, uint32_t len, int32_t id) noexcept {
        size_t idx = h & mask_;
        while (true) {
            if (slots_[idx].hash == 0) {
                slots_[idx] = {h, off, len, id};
                return;
            }
            if (slots_[idx].hash == h && slots_[idx].length == len &&
                (len == 0 || std::memcmp(arena_.data() + slots_[idx].offset, arena_.data() + off, len) == 0)) {
                slots_[idx].value = id;
                return;
            }
            idx = (idx + 1) & mask_;
        }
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

inline constexpr uint8_t kTrieFlagSpecial = 1 << 0;
inline constexpr uint8_t kTrieFlagComplex = 1 << 1;
inline constexpr uint8_t kTrieFlagGuard = 1 << 2;

class CompactPrefixTrie {
public:
    struct RawEntry {
        std::string bytes;
        int32_t token_id;
        uint8_t flags;
    };

    HALO_INTERNAL void build(const std::vector<RawEntry>& entries);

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
    const uint8_t* starter_lo_mask() const noexcept { return starter_lo_mask_; }
    const uint8_t* starter_hi_mask() const noexcept { return starter_hi_mask_; }
    int num_starters() const noexcept { return num_starters_; }
    const uint64_t* starter_bitmap() const noexcept { return starter_bitmap_; }
    bool empty() const noexcept { return nodes_.empty(); }

private:
    std::vector<TrieNode> nodes_;
    std::vector<TrieEdge> edges_;
    uint64_t starter_bitmap_[4]{};
    uint8_t starter_bytes_[8]{};
    uint8_t starter_lo_mask_[16]{};
    uint8_t starter_hi_mask_[16]{};
    int num_starters_ = 0;
};

class FastJsonReader;

// Standard HuggingFace BPE split regex strings
inline constexpr std::string_view kPatternO200K =
    R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
inline constexpr std::string_view kPatternTekken =
    R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
inline constexpr std::string_view kPatternQwen2 =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
inline constexpr std::string_view kPatternCl100K =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
inline constexpr std::string_view kPatternGpt2 =
    R"('s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+)";
inline constexpr std::string_view kSpieceSpace = "\xe2\x96\x81";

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
    bool has_strip_added = false;
    bool any_guard_has_nl = false;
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
    size_t json_added_count = 0;

    HALO_INTERNAL bool compile_from_json(const char* json_bytes, size_t json_len, int compile_threads = 0);

private:
    bool parse_normalizer(FastJsonReader& r);
    static bool parse_pattern_string(FastJsonReader& r, std::string& out_str, bool& is_string_pat);
    static bool parse_split_obj(
        FastJsonReader& r, std::string& out_regex, std::string& out_str, bool& is_regex, bool& is_str,
        std::string& behavior, bool& invert);
    static bool parse_pre_tokenizer(
        FastJsonReader& r,
        std::string& out_regex,
        bool& is_bytelevel_split,
        bool& is_bytelevel_gpt2,
        bool& is_null,
        bool& is_space_split,
        bool& is_metaspace_never,
        bool& pretok_ok);
    bool parse_added_tokens(
        FastJsonReader& r,
        std::vector<CompactPrefixTrie::RawEntry>& out_entries,
        std::vector<std::string>& norm_spiece_guards);
    static const char* find_pretty_vocab_end(const char* obj_start, const char* json_end) noexcept;
    static const char* find_tail_merges_end(const char* arr_start, const char* json_end) noexcept;
    bool parse_model_header(
        FastJsonReader& r,
        std::string& model_type,
        bool& has_dropout,
        bool& has_prefix_suffix,
        std::string& unk_token,
        const char*& vocab_start,
        const char*& vocab_end,
        const char*& merges_start,
        const char*& merges_end);
};

#if !defined(HALO_TU) || HALO_TU == 7
void CompactPrefixTrie::build(const std::vector<RawEntry>& entries) {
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

    // Collect starter bytes (exact SIMD path up to 8 unique starters via nibble lookup)
    std::memset(starter_lo_mask_, 0, sizeof(starter_lo_mask_));
    std::memset(starter_hi_mask_, 0, sizeof(starter_hi_mask_));
    int count = 0;
    for (int b = 0; b < 256; ++b) {
        if ((starter_bitmap_[b >> 6] >> (b & 63)) & 1ULL) {
            if (count < 8) {
                starter_bytes_[count] = static_cast<uint8_t>(b);
                uint8_t bit = static_cast<uint8_t>(1U << count);
                starter_lo_mask_[b & 0x0F] |= bit;
                starter_hi_mask_[(b >> 4) & 0x0F] |= bit;
            }
            ++count;
        }
    }
    num_starters_ = count;
}
#endif

#if !defined(HALO_TU) || HALO_TU == 1 || HALO_TU == 7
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
    inline void seek(const char* ptr) noexcept { p_ = ptr; }
    inline const char* end_ptr() const noexcept { return end_; }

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
#endif

#if !defined(HALO_TU) || HALO_TU == 1
bool NativeBpeModel::compile_from_json(const char* json_bytes, size_t json_len, int compile_threads) {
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
        const char* vocab_end = nullptr;
        const char* merges_start = nullptr;
        const char* merges_end = nullptr;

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
                json_added_count = added_entries.size();
            } else if (key == "model") {
                if (!parse_model_header(r, model_type, model_has_dropout, model_has_prefix_suffix, unk_token,
                                        vocab_start, vocab_end, merges_start, merges_end)) {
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

        // Parse vocab into temporary exact UTF-8 table + permanent runtime tables (parallelized for pretty-printed JSON)
        const bool is_spiece = (mode == MODE_SPIECE_ASCII || mode == MODE_SPIECE_FULL);
        const char* json_end = json_bytes + json_len;
        const int hw = static_cast<int>(std::thread::hardware_concurrency());
        const int n_thr = compile_threads > 0 ? compile_threads : std::max(1, std::min(16, hw > 0 ? hw : 4));

        BytesToIdTable utf8_vocab;
        if (is_spiece) {
            spiece_cp.init(65536);
        }

        std::vector<std::string> spiece_guards;
        bool spiece_ascii_ok = true;
        {
            FastJsonReader vr(vocab_start, static_cast<size_t>(json_end - vocab_start));
            if (!vr.expect('{')) return false;
            const char* obj_body = vr.ptr();
            bool used_parallel_vocab = false;

            if (n_thr > 1 && vocab_end != nullptr && vocab_end > obj_body &&
                static_cast<size_t>(vocab_end - obj_body) >= 32768 &&
                std::memchr(obj_body, '\n', std::min<size_t>(128, static_cast<size_t>(vocab_end - obj_body))) !=
                    nullptr) {
                // Split pretty-printed vocab object across threads on RFC-8259 guaranteed '\n' + ws + '"' boundaries.
                std::vector<const char*> vsplits;
                vsplits.reserve(static_cast<size_t>(n_thr + 1));
                vsplits.push_back(obj_body);
                const size_t vlen = static_cast<size_t>(vocab_end - obj_body);
                for (int t = 1; t < n_thr; ++t) {
                    const char* cur = obj_body + (vlen * static_cast<size_t>(t)) / static_cast<size_t>(n_thr);
                    if (cur <= vsplits.back()) continue;
                    const char* found = nullptr;
                    while (cur < vocab_end) {
                        const char* nl = static_cast<const char*>(
                            std::memchr(cur, '\n', static_cast<size_t>(vocab_end - cur)));
                        if (!nl) break;
                        const char* q = nl + 1;
                        while (q < vocab_end && (*q == ' ' || *q == '\t' || *q == '\r')) ++q;
                        if (q < vocab_end && *q == '"') {
                            found = q;
                            break;
                        }
                        cur = nl + 1;
                    }
                    if (found && found > vsplits.back()) vsplits.push_back(found);
                }
                vsplits.push_back(vocab_end);
                const int vthr = static_cast<int>(vsplits.size()) - 1;
                if (vthr > 1) {
                    struct VocabRec {
                        uint64_t hash;
                        uint32_t off;
                        uint32_t len;
                        int32_t id;
                    };
                    struct ThreadVocabChunk {
                        std::vector<uint8_t> arena;
                        std::vector<VocabRec> recs;
                        std::vector<uint8_t> raw_arena;
                        std::vector<VocabRec> raw_recs;
                        int32_t b2id[256];
                        int32_t a2id[128];
                        int32_t bf2id[256];
                        std::vector<std::pair<uint32_t, int32_t>> cp_ids;
                        std::vector<std::string> guards;
                        int32_t local_unk_id = -1;
                        bool ascii_ok = true;
                        ThreadVocabChunk() {
                            for (int i = 0; i < 256; ++i) {
                                b2id[i] = -1;
                                bf2id[i] = -1;
                            }
                            for (int i = 0; i < 128; ++i) a2id[i] = -1;
                        }
                    };
                    std::vector<ThreadVocabChunk> vchunks(static_cast<size_t>(vthr));
                    std::atomic<bool> vok{true};

                    auto parse_vchunk = [&](int tid) {
                        const char* lo = vsplits[static_cast<size_t>(tid)];
                        const char* hi = vsplits[static_cast<size_t>(tid + 1)];
                        FastJsonReader lr(lo, static_cast<size_t>(hi - lo));
                        auto& vc = vchunks[static_cast<size_t>(tid)];
                        const size_t approx = static_cast<size_t>(hi - lo) / 20 + 64;
                        vc.recs.reserve(approx);
                        vc.arena.reserve(approx * 8);
                        if (ignore_merges) {
                            vc.raw_recs.reserve(approx);
                            vc.raw_arena.reserve(approx * 8);
                        }
                        std::string_view tok;
                        std::string tok_scratch;
                        std::string raw_buf;
                        int64_t id_val = 0;
                        while (true) {
                            lr.skip_ws();
                            if (lr.eof()) break;
                            if (!lr.read_string_view(tok, tok_scratch) || !lr.expect(':') || !lr.read_int64(id_val)) {
                                vok.store(false, std::memory_order_relaxed);
                                return;
                            }
                            int32_t id = static_cast<int32_t>(id_val);
                            const auto* tp = reinterpret_cast<const uint8_t*>(tok.data());
                            const size_t tlen = tok.size();
                            uint32_t off = static_cast<uint32_t>(vc.arena.size());
                            vc.arena.insert(vc.arena.end(), tp, tp + tlen);
                            vc.recs.push_back({hash_bytes64(tp, tlen), off, static_cast<uint32_t>(tlen), id});

                            if (!unk_token.empty() && tok == unk_token) vc.local_unk_id = id;

                            if (!is_spiece) {
                                if (ignore_merges || tlen <= 2) {
                                    if (bytelevel_str_to_raw(tp, tlen, raw_buf)) {
                                        if (raw_buf.size() == 1) {
                                            vc.b2id[static_cast<uint8_t>(raw_buf[0])] = id;
                                        }
                                        if (ignore_merges) {
                                            const auto* rp = reinterpret_cast<const uint8_t*>(raw_buf.data());
                                            const size_t rlen = raw_buf.size();
                                            uint32_t roff = static_cast<uint32_t>(vc.raw_arena.size());
                                            vc.raw_arena.insert(vc.raw_arena.end(), rp, rp + rlen);
                                            vc.raw_recs.push_back(
                                                {hash_bytes64(rp, rlen), roff, static_cast<uint32_t>(rlen), id});
                                        }
                                    }
                                }
                            } else {
                                if (tlen == 1 && static_cast<uint8_t>(tok[0]) < 128 && tok[0] != ' ') {
                                    vc.a2id[static_cast<uint8_t>(tok[0])] = id;
                                } else if (tok == kSpieceSpace) {
                                    vc.a2id[static_cast<uint8_t>(' ')] = id;
                                } else if (tlen == 6 && tok[0] == '<' && tok[1] == '0' && tok[2] == 'x' &&
                                           tok[5] == '>') {
                                    int hv = FastJsonReader::hex_val(tok[3]);
                                    int lv = FastJsonReader::hex_val(tok[4]);
                                    if (hv >= 0 && lv >= 0) vc.bf2id[(hv << 4) | lv] = id;
                                } else {
                                    size_t p0 = 0;
                                    uint32_t cp = 0;
                                    if (decode_utf8_cp(tp, tlen, p0, cp) && p0 == tlen && cp >= 128) {
                                        vc.cp_ids.push_back({cp, id});
                                    }
                                }

                                bool pure_spiece = !tok.empty();
                                for (size_t pos = 0; pos < tlen;) {
                                    if (pos + 3 <= tlen && std::memcmp(tok.data() + pos, kSpieceSpace.data(), 3) == 0) {
                                        pos += 3;
                                    } else {
                                        pure_spiece = false;
                                        break;
                                    }
                                }
                                bool crosses_space = false;
                                if (!pure_spiece) {
                                    size_t search_from =
                                        (tlen >= 3 && std::memcmp(tok.data(), kSpieceSpace.data(), 3) == 0) ? 3 : 0;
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
                                bool crosses_nl = has_nl && tlen > 1 && !pure_nl;

                                if (crosses_space || crosses_nl) {
                                    std::string guard;
                                    guard.reserve(tlen);
                                    for (size_t pos = 0; pos < tlen;) {
                                        if (pos + 3 <= tlen &&
                                            std::memcmp(tok.data() + pos, kSpieceSpace.data(), 3) == 0) {
                                            guard.push_back(' ');
                                            pos += 3;
                                        } else {
                                            guard.push_back(tok[pos++]);
                                        }
                                    }
                                    vc.guards.push_back(std::move(guard));
                                } else if (vc.ascii_ok && tlen > 1 && tok[0] != '<' && tok[0] != '[') {
                                    size_t off2 =
                                        (tlen >= 3 && std::memcmp(tok.data(), kSpieceSpace.data(), 3) == 0) ? 3 : 0;
                                    if (tlen - off2 > 1) {
                                        bool all_ascii = true;
                                        bool has_alpha = false;
                                        bool has_non_alpha = false;
                                        bool has_digit = false;
                                        for (size_t j = off2; j < tlen; ++j) {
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
                                            vc.ascii_ok = false;
                                        }
                                    }
                                }

                                if (ignore_merges) {
                                    raw_buf.clear();
                                    for (size_t pos = 0; pos < tlen;) {
                                        if (pos + 3 <= tlen &&
                                            std::memcmp(tok.data() + pos, kSpieceSpace.data(), 3) == 0) {
                                            raw_buf.push_back(' ');
                                            pos += 3;
                                        } else {
                                            raw_buf.push_back(tok[pos++]);
                                        }
                                    }
                                    const auto* rp = reinterpret_cast<const uint8_t*>(raw_buf.data());
                                    const size_t rlen = raw_buf.size();
                                    uint32_t roff = static_cast<uint32_t>(vc.raw_arena.size());
                                    vc.raw_arena.insert(vc.raw_arena.end(), rp, rp + rlen);
                                    vc.raw_recs.push_back(
                                        {hash_bytes64(rp, rlen), roff, static_cast<uint32_t>(rlen), id});
                                }
                            }
                            lr.skip_ws();
                            if (lr.peek() == ',') lr.advance();
                        }
                    };

                    std::vector<std::thread> vpool;
                    vpool.reserve(static_cast<size_t>(vthr));
                    for (int t = 0; t < vthr; ++t) vpool.emplace_back(parse_vchunk, t);
                    for (auto& th : vpool) th.join();

                    if (vok.load(std::memory_order_relaxed)) {
                        used_parallel_vocab = true;
                        size_t total_items = 0;
                        size_t total_bytes = 0;
                        size_t total_raw_items = 0;
                        size_t total_raw_bytes = 0;
                        for (const auto& vc : vchunks) {
                            total_items += vc.recs.size();
                            total_bytes += vc.arena.size();
                            total_raw_items += vc.raw_recs.size();
                            total_raw_bytes += vc.raw_arena.size();
                        }
                        vocab_size = total_items;
                        utf8_vocab.init(total_items, total_bytes);
                        if (ignore_merges) raw_vocab.init(total_raw_items, total_raw_bytes);

                        for (auto& vc : vchunks) {
                            uint32_t base_off = utf8_vocab.append_arena(vc.arena.data(), vc.arena.size());
                            for (const auto& rec : vc.recs) {
                                utf8_vocab.insert_prehashed(rec.hash, base_off + rec.off, rec.len, rec.id);
                            }
                            if (ignore_merges && !vc.raw_recs.empty()) {
                                uint32_t rbase = raw_vocab.append_arena(vc.raw_arena.data(), vc.raw_arena.size());
                                for (const auto& rec : vc.raw_recs) {
                                    raw_vocab.insert_prehashed(rec.hash, rbase + rec.off, rec.len, rec.id);
                                }
                            }
                            if (vc.local_unk_id >= 0) unk_id = vc.local_unk_id;
                            for (int i = 0; i < 256; ++i) {
                                if (vc.b2id[i] >= 0) byte_to_id[i] = vc.b2id[i];
                                if (vc.bf2id[i] >= 0) byte_fallback_id[i] = vc.bf2id[i];
                            }
                            for (int i = 0; i < 128; ++i) {
                                if (vc.a2id[i] >= 0) ascii_to_id[i] = vc.a2id[i];
                            }
                            for (const auto& p : vc.cp_ids) spiece_cp.insert(p.first, p.second);
                            for (auto& g : vc.guards) spiece_guards.push_back(std::move(g));
                            if (!vc.ascii_ok) spiece_ascii_ok = false;
                        }
                        if (spiece_guards.size() > 64) {
                            mode = MODE_UNSUPPORTED;
                            return true;
                        }
                    }
                }
            }

            if (!used_parallel_vocab) {
                const size_t est_vocab = std::max<size_t>(4096, std::min<size_t>(300000, json_len / 70));
                utf8_vocab.init(est_vocab, est_vocab * 10);
                if (ignore_merges) {
                    raw_vocab.init(est_vocab, est_vocab * 10);
                }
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
                    if (!vr.read_string_view(tok, tok_scratch) || !vr.expect(':') || !vr.read_int64(id_val)) {
                        return false;
                    }
                    int32_t id = static_cast<int32_t>(id_val);
                    utf8_vocab.insert(reinterpret_cast<const uint8_t*>(tok.data()), tok.size(), id);
                    ++vocab_size;

                    if (!unk_token.empty() && tok == unk_token) {
                        unk_id = id;
                    }

                    if (!is_spiece) {
                        if (ignore_merges || tok.size() <= 2) {
                            if (bytelevel_str_to_raw(
                                    reinterpret_cast<const uint8_t*>(tok.data()), tok.size(), raw_buf)) {
                                if (raw_buf.size() == 1) {
                                    byte_to_id[static_cast<uint8_t>(raw_buf[0])] = id;
                                }
                                if (ignore_merges) {
                                    raw_vocab.insert(
                                        reinterpret_cast<const uint8_t*>(raw_buf.data()), raw_buf.size(), id);
                                }
                            }
                        }
                    } else {
                        if (tok.size() == 1 && static_cast<uint8_t>(tok[0]) < 128 && tok[0] != ' ') {
                            ascii_to_id[static_cast<uint8_t>(tok[0])] = id;
                        } else if (tok == kSpieceSpace) {
                            ascii_to_id[static_cast<uint8_t>(' ')] = id;
                        } else if (tok.size() == 6 && tok[0] == '<' && tok[1] == '0' && tok[2] == 'x' &&
                                   tok[5] == '>') {
                            int hi = FastJsonReader::hex_val(tok[3]);
                            int lo = FastJsonReader::hex_val(tok[4]);
                            if (hi >= 0 && lo >= 0) {
                                byte_fallback_id[(hi << 4) | lo] = id;
                            }
                        } else {
                            size_t p0 = 0;
                            uint32_t cp = 0;
                            if (decode_utf8_cp(reinterpret_cast<const uint8_t*>(tok.data()), tok.size(), p0, cp) &&
                                p0 == tok.size() && cp >= 128) {
                                spiece_cp.insert(cp, id);
                            }
                        }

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
                            size_t search_from =
                                (tok.size() >= 3 && std::memcmp(tok.data(), kSpieceSpace.data(), 3) == 0) ? 3 : 0;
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
                            std::string guard;
                            guard.reserve(tok.size());
                            for (size_t pos = 0; pos < tok.size();) {
                                if (pos + 3 <= tok.size() &&
                                    std::memcmp(tok.data() + pos, kSpieceSpace.data(), 3) == 0) {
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
                            size_t off =
                                (tok.size() >= 3 && std::memcmp(tok.data(), kSpieceSpace.data(), 3) == 0) ? 3 : 0;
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
                                if (pos + 3 <= tok.size() &&
                                    std::memcmp(tok.data() + pos, kSpieceSpace.data(), 3) == 0) {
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
        any_guard_has_nl = has_strip_added;
        for (const auto& e : added_entries) {
            if ((e.flags & (kTrieFlagGuard | kTrieFlagComplex)) != 0 || e.token_id < 0) {
                if (e.bytes.find('\n') != std::string::npos) {
                    any_guard_has_nl = true;
                    break;
                }
            }
        }

        // Parse merges into flat open-addressed MergeHashTable (parallelized across threads; zero redundant 25MB scan!)
        {
            FastJsonReader mr(merges_start, static_cast<size_t>(json_end - merges_start));
            if (!mr.expect('[')) return false;
            const char* arr_body = mr.ptr();

            mr.skip_ws();
            char first_elem = mr.peek();
            bool used_parallel = false;
            std::vector<std::vector<std::pair<uint64_t, int32_t>>> thread_merges;

            if (n_thr > 1 && (first_elem == '[' || first_elem == '"') && merges_end != nullptr &&
                merges_end > arr_body && static_cast<size_t>(merges_end - arr_body) >= 32768) {
                const size_t probe_len = std::min<size_t>(256, static_cast<size_t>(merges_end - arr_body));
                if (std::memchr(arr_body, '\n', probe_len) != nullptr) {
                    const char* arr_end = merges_end;
                    // Compute RFC-8259 guaranteed element-start split points (raw '\n' never appears in JSON strings).
                    std::vector<const char*> splits;
                    splits.reserve(static_cast<size_t>(n_thr + 1));
                    splits.push_back(arr_body);
                    const size_t body_len = static_cast<size_t>(arr_end - arr_body);
                    for (int t = 1; t < n_thr; ++t) {
                        const char* cur = arr_body + (body_len * static_cast<size_t>(t)) / static_cast<size_t>(n_thr);
                        if (cur <= splits.back()) continue;
                        const char* found = nullptr;
                        while (cur < arr_end) {
                            const char* nl = static_cast<const char*>(
                                std::memchr(cur, '\n', static_cast<size_t>(arr_end - cur)));
                            if (!nl) break;
                            const char* q = nl + 1;
                            while (q < arr_end && (*q == ' ' || *q == '\t' || *q == '\r')) ++q;
                            if (q < arr_end && *q == first_elem) {
                                found = q;
                                break;
                            }
                            cur = nl + 1;
                        }
                        if (found && found > splits.back()) {
                            splits.push_back(found);
                        }
                    }
                    splits.push_back(arr_end);
                    const int actual_thr = static_cast<int>(splits.size()) - 1;
                    if (actual_thr > 1) {
                        thread_merges.resize(static_cast<size_t>(actual_thr));
                        std::atomic<bool> parse_ok{true};
                        auto parse_chunk = [&](int tid) {
                            const char* lo = splits[static_cast<size_t>(tid)];
                            const char* hi = splits[static_cast<size_t>(tid + 1)];
                            FastJsonReader lr(lo, static_cast<size_t>(hi - lo));
                            auto& dst = thread_merges[static_cast<size_t>(tid)];
                            dst.reserve(static_cast<size_t>(hi - lo) / 16 + 64);
                            std::string_view left_v, right_v, pair_v;
                            std::string left_s, right_s, merged_s;
                            merged_s.reserve(64);
                            while (true) {
                                lr.skip_ws();
                                if (lr.eof()) break;
                                char c = lr.peek();
                                if (c == '[') {
                                    lr.advance();
                                    if (!lr.read_string_view(left_v, left_s) || !lr.expect(',') ||
                                        !lr.read_string_view(right_v, right_s) || !lr.expect(']')) {
                                        parse_ok.store(false, std::memory_order_relaxed);
                                        return;
                                    }
                                } else if (c == '"') {
                                    if (!lr.read_string_view(pair_v, left_s)) {
                                        parse_ok.store(false, std::memory_order_relaxed);
                                        return;
                                    }
                                    size_t sp = pair_v.find(' ');
                                    if (sp == std::string_view::npos) {
                                        parse_ok.store(false, std::memory_order_relaxed);
                                        return;
                                    }
                                    left_v = pair_v.substr(0, sp);
                                    right_v = pair_v.substr(sp + 1);
                                } else {
                                    parse_ok.store(false, std::memory_order_relaxed);
                                    return;
                                }
                                int32_t id_l = utf8_vocab.find(
                                    reinterpret_cast<const uint8_t*>(left_v.data()), left_v.size());
                                int32_t id_r = utf8_vocab.find(
                                    reinterpret_cast<const uint8_t*>(right_v.data()), right_v.size());
                                if (id_l >= 0 && id_r >= 0) {
                                    merged_s.clear();
                                    merged_s.append(left_v.data(), left_v.size());
                                    merged_s.append(right_v.data(), right_v.size());
                                    int32_t id_m = utf8_vocab.find(
                                        reinterpret_cast<const uint8_t*>(merged_s.data()), merged_s.size());
                                    if (id_m >= 0) {
                                        uint64_t key =
                                            (static_cast<uint64_t>(static_cast<uint32_t>(id_l)) << 32) |
                                            static_cast<uint32_t>(id_r);
                                        dst.push_back({key, id_m});
                                    }
                                }
                                lr.skip_ws();
                                if (lr.peek() == ',') lr.advance();
                            }
                        };
                        std::vector<std::thread> pool;
                        pool.reserve(static_cast<size_t>(actual_thr));
                        for (int t = 0; t < actual_thr; ++t) pool.emplace_back(parse_chunk, t);
                        for (auto& th : pool) th.join();
                        if (parse_ok.load(std::memory_order_relaxed)) {
                            used_parallel = true;
                        }
                    }
                }
            }

            if (used_parallel) {
                size_t total_m = 0;
                for (const auto& v : thread_merges) total_m += v.size();
                merge_count = total_m;
                merges.init(merge_count);
                uint32_t rank = 0;
                for (const auto& v : thread_merges) {
                    for (const auto& kv : v) {
                        int32_t id_l = static_cast<int32_t>(kv.first >> 32);
                        int32_t id_r = static_cast<int32_t>(kv.first & 0xFFFFFFFFU);
                        merges.insert_if_absent(id_l, id_r, rank++, kv.second);
                    }
                }
            } else {
                std::vector<std::pair<uint64_t, int32_t>> parsed_merges;
                parsed_merges.reserve(vocab_size * 2);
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
        }

        added_count = added_entries.size();
        trie.build(added_entries);
        return true;
    }
#endif

#if !defined(HALO_TU) || HALO_TU == 7
bool NativeBpeModel::parse_normalizer(FastJsonReader& r) {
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

bool NativeBpeModel::parse_pattern_string(FastJsonReader& r, std::string& out_str, bool& is_string_pat) {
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

bool NativeBpeModel::parse_split_obj(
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

bool NativeBpeModel::parse_pre_tokenizer(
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

bool NativeBpeModel::parse_added_tokens(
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
                if (lstrip || rstrip) {
                    has_strip_added = true;
                }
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

const char* NativeBpeModel::find_pretty_vocab_end(const char* obj_start, const char* json_end) noexcept {
        if (!obj_start || obj_start >= json_end || *obj_start != '{') return nullptr;
        const size_t probe = std::min<size_t>(64, static_cast<size_t>(json_end - obj_start - 1));
        if (!std::memchr(obj_start + 1, '\n', probe)) return nullptr;
        // RFC-8259: raw '\n' cannot appear inside a JSON string; the first line starting with ws + '}' closes flat vocab.
        const char* cur = obj_start + 1;
        while (cur < json_end) {
            const char* brace = static_cast<const char*>(std::memchr(cur, '}', static_cast<size_t>(json_end - cur)));
            if (!brace) return nullptr;
            const char* q = brace;
            while (q > obj_start && (*(q - 1) == ' ' || *(q - 1) == '\t' || *(q - 1) == '\r')) --q;
            if (q > obj_start && *(q - 1) == '\n') {
                const char* after = brace + 1;
                while (after < json_end && (*after == ' ' || *after == '\t' || *after == '\r' || *after == '\n')) {
                    ++after;
                }
                if (after < json_end && (*after == ',' || *after == '}')) {
                    return brace;
                }
            }
            cur = brace + 1;
        }
        return nullptr;
    }

const char* NativeBpeModel::find_tail_merges_end(const char* arr_start, const char* json_end) noexcept {
        if (!arr_start || arr_start >= json_end || *arr_start != '[') return nullptr;
        const char* p = json_end;
        auto skip_ws_back = [&]() {
            while (p > arr_start && (*(p - 1) == ' ' || *(p - 1) == '\t' || *(p - 1) == '\r' || *(p - 1) == '\n')) {
                --p;
            }
        };
        skip_ws_back();
        if (p <= arr_start || *(p - 1) != '}') return nullptr;  // root '}'
        --p;
        skip_ws_back();
        if (p <= arr_start || *(p - 1) != '}') return nullptr;  // model '}'
        --p;
        skip_ws_back();
        if (p <= arr_start || *(p - 1) != ']') return nullptr;  // merges ']'
        return p - 1;
    }

bool NativeBpeModel::parse_model_header(
        FastJsonReader& r,
        std::string& model_type,
        bool& has_dropout,
        bool& has_prefix_suffix,
        std::string& unk_token,
        const char*& vocab_start,
        const char*& vocab_end,
        const char*& merges_start,
        const char*& merges_end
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
                const char* ve = find_pretty_vocab_end(vocab_start, r.end_ptr());
                if (ve) {
                    vocab_end = ve;
                    r.seek(ve + 1);
                } else {
                    if (!r.skip_value()) return false;
                    vocab_end = r.ptr() - 1;
                }
            } else if (k == "merges") {
                merges_start = r.ptr();
                const char* me = find_tail_merges_end(merges_start, r.end_ptr());
                if (me) {
                    merges_end = me;
                    r.seek(me + 1);
                } else {
                    if (!r.skip_value()) return false;
                    merges_end = r.ptr() - 1;
                }
            } else {
                if (!r.skip_value()) return false;
            }
            r.skip_ws();
            if (r.peek() == ',') r.advance();
        }
        return true;
    }
#endif

// ---------------------------------------------------------------------------
// Ephemeral Per-Call Thread-Local L1 Word Cache + Zero-Allocation BPE Merger
// ---------------------------------------------------------------------------

// Compact 16-byte slot (4 per 64B cache line, zero splits!) for hot short pieces (1..8 bytes, ~92% of tokens).
// meta layout: [31:28] key_len (1..8, 0=empty) | [27:24] mode (1=1tok, 2=2tok_inline, 3=arena) | [23:0] val1 or val_len
struct alignas(16) InlineWordSlot {
    uint64_t tag;         // exact zero-padded 8-byte key
    uint32_t val_or_off;  // mode 1/2: token_id[0]; mode 3: offset in val_arena
    uint32_t meta;
};
static_assert(sizeof(InlineWordSlot) == 16, "InlineWordSlot must be exactly 16 bytes");

struct EphemeralWordSlot {
    uint64_t tag;         // 64-bit hash for medium pieces (9..96 bytes)
    uint32_t val_or_off;  // val_len <= 2: token_id[0]; else: offset in val_arena
    int32_t val1;         // val_len == 2: token_id[1] inline
    uint32_t key_off;
    uint16_t key_len;     // 0 = empty slot
    uint16_t val_len;
};

struct SplitHit {
    size_t start;
    size_t end;
    int32_t token_id;
};

struct MergeHeapItem {
    uint64_t key;  // (rank << 32) | pos
};

struct ThreadBpeScratch {
    // Ephemeral L1/L2 word caches — freshly zeroed on every tokenize call (zero cross-run state!).
    std::vector<InlineWordSlot> inline_cache;
    std::vector<EphemeralWordSlot> med_cache;
    std::vector<uint8_t> key_arena;
    std::vector<int32_t> val_arena;

    // Reusable zero-allocation BPE arena for long pieces (> 24 symbols) & trie split hits
    std::vector<int32_t> sym;
    std::vector<int32_t> prev;
    std::vector<int32_t> next;
    std::vector<uint64_t> heap;  // binary min-heap of ((rank << 32) | pos)
    std::vector<int32_t> piece_out;
    std::vector<SplitHit> split_hits;

    ThreadBpeScratch() {
        inline_cache.resize(kL1CacheSlots);
        med_cache.resize(kMedCacheSlots);
        key_arena.reserve(1 << 18);
        val_arena.reserve(1 << 16);
        sym.reserve(256);
        prev.reserve(256);
        next.reserve(256);
        heap.reserve(512);
        piece_out.reserve(64);
        split_hits.reserve(32);
    }

    // Explicitly zeroed at the start of every call: 100% ephemeral, zero cross-call state.
    void reset_ephemeral_cache() noexcept {
        std::memset(inline_cache.data(), 0, inline_cache.size() * sizeof(InlineWordSlot));
        std::memset(med_cache.data(), 0, med_cache.size() * sizeof(EphemeralWordSlot));
        key_arena.clear();
        val_arena.clear();
    }
};

struct FallbackSpan {
    uint64_t byte_start;  // offset inside chunk's Arrow data buffer
    uint32_t byte_len;
    int32_t chunk_idx;
};

struct ArrowStringChunk {
    const uint8_t* data_ptr;
    const void* offsets_ptr;
    const uint8_t* null_bitmap_ptr;
    int64_t array_offset;
    int64_t length;
    int32_t is_large;
};

alignas(64) extern HALO_INTERNAL uint8_t g_ucd_bmp[65536];
extern HALO_INTERNAL bool g_ucd_bmp_ready;

HALO_INTERNAL HALO_NOINLINE void run_bpe_merges(
    const NativeBpeModel& model,
    int32_t* syms,
    int32_t n,
    ThreadBpeScratch& sc,
    std::vector<int32_t>& out
);

HALO_INTERNAL HALO_NOINLINE void encode_bytelevel_piece_miss(
    const NativeBpeModel& model,
    const uint8_t* p,
    size_t len,
    uint64_t raw,
    uint32_t slot_idx,
    ThreadBpeScratch& sc,
    std::vector<int32_t>& dst
);

HALO_INTERNAL HALO_NOINLINE void encode_bytelevel_piece_long(
    const NativeBpeModel& model,
    const uint8_t* p,
    size_t len,
    ThreadBpeScratch& sc,
    std::vector<int32_t>& dst
);

HALO_INTERNAL HALO_NOINLINE void encode_spiece_piece_miss(
    const NativeBpeModel& model,
    const uint8_t* p,
    size_t len,
    bool is_ascii,
    uint64_t raw,
    uint32_t slot_idx,
    ThreadBpeScratch& sc,
    std::vector<int32_t>& dst
);

HALO_INTERNAL HALO_NOINLINE void encode_spiece_piece_long(
    const NativeBpeModel& model,
    const uint8_t* p,
    size_t len,
    bool is_ascii,
    ThreadBpeScratch& sc,
    std::vector<int32_t>& dst
);

HALO_INTERNAL void dispatch_ascii_bytelevel(
    const NativeBpeModel& model,
    const uint8_t* s,
    size_t len,
    ThreadBpeScratch& sc,
    std::vector<int32_t>& dst
);

HALO_INTERNAL void tokenize_spiece_segment(
    const NativeBpeModel& model,
    const uint8_t* s,
    size_t len,
    bool ascii_subsplit,
    ThreadBpeScratch& sc,
    std::vector<int32_t>& dst
);

HALO_INTERNAL void tokenize_bytelevel_segment_with_non_ascii(
    const NativeBpeModel& model,
    const uint8_t* s,
    size_t len,
    int32_t chunk_idx,
    uint64_t base_byte_off,
    ThreadBpeScratch& sc,
    std::vector<int32_t>& dst,
    std::vector<FallbackSpan>& fallbacks,
    bool& row_has_fb
);

HALO_INTERNAL void tokenize_spiece_line_carved(
    const NativeBpeModel& model,
    const uint8_t* doc,
    size_t len,
    int32_t chunk_idx,
    uint64_t doc_byte_off,
    bool skip_special,
    bool check_trie,
    ThreadBpeScratch& sc,
    std::vector<int32_t>& dst,
    std::vector<FallbackSpan>& fallbacks,
    bool& row_has_fb
);

// Encode one ByteLevel raw-byte piece: tiny inline L1-cache hit path + out-of-line noinline miss/long path.
inline void encode_bytelevel_piece(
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
    if (HALO_LIKELY(len <= kMaxInlineCacheWordLen)) {
        const uint64_t raw = load_padded_u64(p, len);
        const uint32_t slot_idx = cache_slot_inline(raw, len);
        const InlineWordSlot& slot = sc.inline_cache[slot_idx];
        const uint32_t meta = slot.meta;
        if (HALO_LIKELY((meta >> 28) == len && slot.tag == raw)) {
            const uint32_t mode = (meta >> 24) & 0xFU;
            if (HALO_LIKELY(mode == 1)) {
                dst.push_back(static_cast<int32_t>(slot.val_or_off));
            } else if (mode == 2) {
                dst.push_back(static_cast<int32_t>(slot.val_or_off));
                dst.push_back(static_cast<int32_t>(meta & 0x00FFFFFFU));
            } else {
                const uint32_t vlen = meta & 0x00FFFFFFU;
                const int32_t* vp = sc.val_arena.data() + slot.val_or_off;
                dst.insert(dst.end(), vp, vp + vlen);
            }
            return;
        }
        encode_bytelevel_piece_miss(model, p, len, raw, slot_idx, sc, dst);
        return;
    }
    encode_bytelevel_piece_long(model, p, len, sc, dst);
}

// Encode one SentencePiece (Replace " " -> "▁") piece: tiny inline L1-cache hit path + out-of-line miss/long path.
inline void encode_spiece_piece(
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
    if (HALO_LIKELY(len <= kMaxInlineCacheWordLen)) {
        const uint64_t raw = load_padded_u64(p, len);
        const uint32_t slot_idx = cache_slot_inline(raw, len);
        const InlineWordSlot& slot = sc.inline_cache[slot_idx];
        const uint32_t meta = slot.meta;
        if (HALO_LIKELY((meta >> 28) == len && slot.tag == raw)) {
            const uint32_t mode = (meta >> 24) & 0xFU;
            if (HALO_LIKELY(mode == 1)) {
                dst.push_back(static_cast<int32_t>(slot.val_or_off));
            } else if (mode == 2) {
                dst.push_back(static_cast<int32_t>(slot.val_or_off));
                dst.push_back(static_cast<int32_t>(meta & 0x00FFFFFFU));
            } else {
                const uint32_t vlen = meta & 0x00FFFFFFU;
                const int32_t* vp = sc.val_arena.data() + slot.val_or_off;
                dst.insert(dst.end(), vp, vp + vlen);
            }
            return;
        }
        encode_spiece_piece_miss(model, p, len, is_ascii, raw, slot_idx, sc, dst);
        return;
    }
    encode_spiece_piece_long(model, p, len, is_ascii, sc, dst);
}

#if !defined(HALO_TU) || HALO_TU == 2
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
HALO_INTERNAL HALO_NOINLINE void run_bpe_merges(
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

// Out-of-line ByteLevel short-piece cache miss (1..8 bytes)
HALO_INTERNAL HALO_NOINLINE void encode_bytelevel_piece_miss(
    const NativeBpeModel& model,
    const uint8_t* p,
    size_t len,
    uint64_t raw,
    uint32_t slot_idx,
    ThreadBpeScratch& sc,
    std::vector<int32_t>& dst
) {
    InlineWordSlot& slot = sc.inline_cache[slot_idx];

    // Cache miss: check direct raw vocab if ignore_merges == true
    if (model.ignore_merges) {
        int32_t direct = model.raw_vocab.find(p, len);
        if (direct >= 0) {
            slot.tag = raw;
            slot.val_or_off = static_cast<uint32_t>(direct);
            slot.meta = (static_cast<uint32_t>(len) << 28) | (1U << 24);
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
        slot.meta = (static_cast<uint32_t>(len) << 28) | (1U << 24);
        dst.push_back(sc.piece_out[0]);
    } else if (n_out == 2 && sc.piece_out[1] >= 0 && sc.piece_out[1] < (1 << 24)) {
        slot.tag = raw;
        slot.val_or_off = static_cast<uint32_t>(sc.piece_out[0]);
        slot.meta = (static_cast<uint32_t>(len) << 28) | (2U << 24) | static_cast<uint32_t>(sc.piece_out[1]);
        dst.push_back(sc.piece_out[0]);
        dst.push_back(sc.piece_out[1]);
    } else {
        if (n_out < (1U << 24) && sc.val_arena.size() + n_out < (1U << 28)) {
            uint32_t voff = static_cast<uint32_t>(sc.val_arena.size());
            sc.val_arena.insert(sc.val_arena.end(), sc.piece_out.begin(), sc.piece_out.end());
            slot.tag = raw;
            slot.val_or_off = voff;
            slot.meta = (static_cast<uint32_t>(len) << 28) | (3U << 24) | static_cast<uint32_t>(n_out);
        }
        dst.insert(dst.end(), sc.piece_out.begin(), sc.piece_out.end());
    }
}

// Out-of-line ByteLevel medium (9..96B) and long (>96B) piece encoder
HALO_INTERNAL HALO_NOINLINE void encode_bytelevel_piece_long(
    const NativeBpeModel& model,
    const uint8_t* p,
    size_t len,
    ThreadBpeScratch& sc,
    std::vector<int32_t>& dst
) {
    // Fast path 2: medium word (9..96 bytes) dedicated cache (zero conflict with hot short words!)
    if (len <= kMaxCachedWordLen) {
        uint64_t h = hash_bytes64(p, len);
        uint32_t slot_idx = static_cast<uint32_t>(h) & kMedCacheMask;
        EphemeralWordSlot& slot = sc.med_cache[slot_idx];
        if (slot.key_len == len && slot.tag == h &&
            std::memcmp(sc.key_arena.data() + slot.key_off, p, len) == 0) {
            if (slot.val_len == 1) {
                dst.push_back(static_cast<int32_t>(slot.val_or_off));
            } else if (slot.val_len == 2) {
                dst.push_back(static_cast<int32_t>(slot.val_or_off));
                dst.push_back(slot.val1);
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
            } else if (n_out == 2) {
                slot.val_or_off = static_cast<uint32_t>(sc.piece_out[0]);
                slot.val1 = sc.piece_out[1];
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

static inline void populate_spiece_symbols(
    const NativeBpeModel& model, const uint8_t* p, size_t len, bool is_ascii, ThreadBpeScratch& sc
) {
    sc.sym.clear();
    if (is_ascii) {
        sc.sym.resize(len);
        for (size_t i = 0; i < len; ++i) sc.sym[i] = model.ascii_to_id[p[i]];
        return;
    }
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

// Out-of-line SentencePiece short-piece cache miss (1..8 bytes)
HALO_INTERNAL HALO_NOINLINE void encode_spiece_piece_miss(
    const NativeBpeModel& model,
    const uint8_t* p,
    size_t len,
    bool is_ascii,
    uint64_t raw,
    uint32_t slot_idx,
    ThreadBpeScratch& sc,
    std::vector<int32_t>& dst
) {
    InlineWordSlot& slot = sc.inline_cache[slot_idx];
    if (model.ignore_merges) {
        int32_t direct = model.raw_vocab.find(p, len);
        if (direct >= 0) {
            slot.tag = raw;
            slot.val_or_off = static_cast<uint32_t>(direct);
            slot.meta = (static_cast<uint32_t>(len) << 28) | (1U << 24);
            dst.push_back(direct);
            return;
        }
    }
    populate_spiece_symbols(model, p, len, is_ascii, sc);
    run_bpe_merges(model, sc.sym.data(), static_cast<int32_t>(sc.sym.size()), sc, sc.piece_out);
    const size_t n_out = sc.piece_out.size();
    if (n_out == 1) {
        slot.tag = raw;
        slot.val_or_off = static_cast<uint32_t>(sc.piece_out[0]);
        slot.meta = (static_cast<uint32_t>(len) << 28) | (1U << 24);
        dst.push_back(sc.piece_out[0]);
    } else if (n_out == 2 && sc.piece_out[1] >= 0 && sc.piece_out[1] < (1 << 24)) {
        slot.tag = raw;
        slot.val_or_off = static_cast<uint32_t>(sc.piece_out[0]);
        slot.meta = (static_cast<uint32_t>(len) << 28) | (2U << 24) | static_cast<uint32_t>(sc.piece_out[1]);
        dst.push_back(sc.piece_out[0]);
        dst.push_back(sc.piece_out[1]);
    } else if (n_out > 0) {
        if (n_out < (1U << 24) && sc.val_arena.size() + n_out < (1U << 28)) {
            uint32_t voff = static_cast<uint32_t>(sc.val_arena.size());
            sc.val_arena.insert(sc.val_arena.end(), sc.piece_out.begin(), sc.piece_out.end());
            slot.tag = raw;
            slot.val_or_off = voff;
            slot.meta = (static_cast<uint32_t>(len) << 28) | (3U << 24) | static_cast<uint32_t>(n_out);
        }
        dst.insert(dst.end(), sc.piece_out.begin(), sc.piece_out.end());
    }
}

// Out-of-line SentencePiece medium (9..96B) and long (>96B) piece encoder
HALO_INTERNAL HALO_NOINLINE void encode_spiece_piece_long(
    const NativeBpeModel& model,
    const uint8_t* p,
    size_t len,
    bool is_ascii,
    ThreadBpeScratch& sc,
    std::vector<int32_t>& dst
) {
    if (len <= kMaxCachedWordLen) {
        uint64_t h = hash_bytes64(p, len);
        uint32_t slot_idx = static_cast<uint32_t>(h) & kMedCacheMask;
        EphemeralWordSlot& slot = sc.med_cache[slot_idx];
        if (slot.key_len == len && slot.tag == h &&
            std::memcmp(sc.key_arena.data() + slot.key_off, p, len) == 0) {
            if (slot.val_len == 1) {
                dst.push_back(static_cast<int32_t>(slot.val_or_off));
            } else if (slot.val_len == 2) {
                dst.push_back(static_cast<int32_t>(slot.val_or_off));
                dst.push_back(slot.val1);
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
        populate_spiece_symbols(model, p, len, is_ascii, sc);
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
                } else if (n_out == 2) {
                    slot.val_or_off = static_cast<uint32_t>(sc.piece_out[0]);
                    slot.val1 = sc.piece_out[1];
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
    populate_spiece_symbols(model, p, len, is_ascii, sc);
    run_bpe_merges(model, sc.sym.data(), static_cast<int32_t>(sc.sym.size()), sc, sc.piece_out);
    dst.insert(dst.end(), sc.piece_out.begin(), sc.piece_out.end());
}
#endif

#if !defined(HALO_TU) || HALO_TU == 3 || HALO_TU == 4
// Match case-insensitive English contraction at p[pos..len]: (?i:'s|'t|'re|'ve|'m|'ll|'d)
inline size_t match_contraction_ci(const uint8_t* p, size_t pos, size_t len) noexcept {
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
inline size_t match_contraction_exact(const uint8_t* p, size_t pos, size_t len) noexcept {
    if (pos + 2 > len || p[pos] != '\'') return 0;
    uint8_t c1 = p[pos + 1];
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (pos + 3 <= len) {
        uint8_t c2 = p[pos + 2];
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
    }
    return 0;
}
#endif

#if !defined(HALO_TU) || HALO_TU == 3
// ---------------------------------------------------------------------------
// Exact Compiled Pre-Tokenizer DFAs (Zero Backtracking, SIMD-Accelerated)
// ---------------------------------------------------------------------------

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

HALO_INTERNAL void dispatch_ascii_bytelevel(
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
HALO_INTERNAL void tokenize_spiece_segment(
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
        // Single-pass fast path for ASCII alpha words (covers ~85% of English tokens without scanning twice!).
        const size_t body_start = pos;
        if (ascii_subsplit && (cc[s[body_start]] & CC_ALPHA)) {
            const size_t alpha_end = scan_alpha_run(s, body_start + 1, len);
            if (alpha_end == len || s[alpha_end] == ' ' || s[alpha_end] == '\n') {
                encode_spiece_piece(model, s + start, alpha_end - start, true, sc, dst);
                pos = alpha_end;
                continue;
            }
            const uint8_t b_after = s[alpha_end];
            if (b_after < 128 && b_after != '<' && b_after != '[' && !(cc[b_after] & CC_ALNUM) &&
                (alpha_end + 1 == len || s[alpha_end + 1] == ' ' || s[alpha_end + 1] == '\n')) {
                encode_spiece_piece(model, s + start, alpha_end - start, true, sc, dst);
                encode_spiece_piece(model, s + alpha_end, 1, true, sc, dst);
                pos = alpha_end + 1;
                continue;
            }
        }
        // Scan full [^ \n]+ chunk and check if it is pure ASCII without '<' or '['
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

#endif

// ---------------------------------------------------------------------------
// Document-level tokenization (handles added_tokens, non-ASCII safe cuts, fallbacks)
// ---------------------------------------------------------------------------

inline bool is_safe_ascii_cut(const uint8_t* s, size_t len, size_t pos) noexcept {
    const uint8_t* cc = ascii_class_table();
    return pos >= 1 && pos + 1 < len && s[pos] == ' ' &&
           (cc[s[pos - 1]] & CC_ALPHA) != 0 && (cc[s[pos + 1]] & CC_ALPHA) != 0;
}

inline bool contains_literal_spiece_space(const uint8_t* s, size_t len) noexcept {
    if (len < 3) return false;
    const uint8_t* cur = s;
    const uint8_t* lim = s + len - 2;
    while (cur < lim) {
        const uint8_t* hit = static_cast<const uint8_t*>(std::memchr(cur, 0xE2, static_cast<size_t>(lim - cur)));
        if (!hit) return false;
        if (hit[1] == 0x96 && hit[2] == 0x81) return true;
        cur = hit + 1;
    }
    return false;
}

#if !defined(HALO_TU) || HALO_TU == 4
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

    // Full SIMD ASCII fast paths inside mixed-UTF8 segments (exact whenever the terminating byte is < 0x80!).
    const uint8_t b0 = s[pos];
    if (b0 < 0x80) {
        const uint8_t* cc = ascii_class_table();
        const uint8_t c0 = cc[b0];
        if constexpr (kIsO200kFamily) {
            if (b0 == ' ' && pos + 1 < len && (cc[s[pos + 1]] & CC_LOWER)) {
                size_t end_p = scan_lower_run(s, pos + 2, len);
                if (end_p == len || s[end_p] < 0x80) {
                    if constexpr (kHasContractions) end_p += match_contraction_ci(s, end_p, len);
                    return end_p;
                }
            } else if (c0 & CC_ALPHA) {
                size_t end_p = pos + 1;
                if (c0 & CC_UPPER) {
                    while (end_p < len && (cc[s[end_p]] & CC_UPPER)) ++end_p;
                    if (end_p < len && (cc[s[end_p]] & CC_LOWER)) end_p = scan_lower_run(s, end_p + 1, len);
                } else {
                    end_p = scan_lower_run(s, end_p, len);
                }
                if (end_p == len || s[end_p] < 0x80) {
                    if constexpr (kHasContractions) end_p += match_contraction_ci(s, end_p, len);
                    return end_p;
                }
            } else if (!(c0 & (CC_NL | CC_DIGIT)) && pos + 1 < len && (cc[s[pos + 1]] & CC_ALPHA)) {
                size_t end_p = pos + 1;
                if (cc[s[end_p]] & CC_UPPER) {
                    ++end_p;
                    while (end_p < len && (cc[s[end_p]] & CC_UPPER)) ++end_p;
                    if (end_p < len && (cc[s[end_p]] & CC_LOWER)) end_p = scan_lower_run(s, end_p + 1, len);
                } else {
                    end_p = scan_lower_run(s, end_p + 1, len);
                }
                if (end_p == len || s[end_p] < 0x80) {
                    if constexpr (kHasContractions) end_p += match_contraction_ci(s, end_p, len);
                    return end_p;
                }
            } else if (c0 & CC_DIGIT) {
                size_t end_p = pos + 1;
                if constexpr (kMaxDigits > 1) {
                    if (end_p < len && (cc[s[end_p]] & CC_DIGIT)) {
                        ++end_p;
                        if (end_p < len && (cc[s[end_p]] & CC_DIGIT)) ++end_p;
                    }
                }
                if (end_p == len || s[end_p] < 0x80 || (end_p - pos == kMaxDigits)) return end_p;
            } else if ((c0 & CC_PUNCT) && (pos + 1 == len || (s[pos + 1] < 0x80 && !(cc[s[pos + 1]] & CC_ALPHA)))) {
                size_t end_p = pos + 1;
                while (end_p < len && (cc[s[end_p]] & CC_PUNCT)) ++end_p;
                if (end_p == len || s[end_p] < 0x80) {
                    while (end_p < len && (s[end_p] == '\r' || s[end_p] == '\n' || s[end_p] == '/')) ++end_p;
                    return end_p;
                }
            } else if ((c0 & CC_WS) && (pos + 1 == len || (s[pos + 1] < 0x80 && !(cc[s[pos + 1]] & (CC_ALPHA | CC_PUNCT))))) {
                size_t ws_end = pos + 1;
                size_t last_nl = (c0 & CC_NL) ? (pos + 1) : 0;
                while (ws_end < len && (cc[s[ws_end]] & CC_WS)) {
                    if (cc[s[ws_end]] & CC_NL) last_nl = ws_end + 1;
                    ++ws_end;
                }
                if (ws_end == len || s[ws_end] < 0x80) {
                    if (last_nl > 0) return last_nl;
                    if (ws_end == len || ws_end - pos == 1) return ws_end;
                    return ws_end - 1;
                }
            }
        } else {
            // Qwen2 / CL100K ASCII fast paths
            if (b0 == ' ' && pos + 1 < len && (cc[s[pos + 1]] & CC_ALPHA)) {
                size_t end_p = scan_alpha_run(s, pos + 2, len);
                if (end_p == len || s[end_p] < 0x80) return end_p;
            } else if (c0 & CC_ALPHA) {
                size_t end_p = scan_alpha_run(s, pos + 1, len);
                if (end_p == len || s[end_p] < 0x80) return end_p;
            } else if (b0 == '\'' && match_contraction_ci(s, pos, len) > 0) {
                return pos + match_contraction_ci(s, pos, len);
            } else if (!(c0 & (CC_NL | CC_DIGIT)) && pos + 1 < len && (cc[s[pos + 1]] & CC_ALPHA)) {
                size_t end_p = scan_alpha_run(s, pos + 2, len);
                if (end_p == len || s[end_p] < 0x80) return end_p;
            } else if (c0 & CC_DIGIT) {
                size_t end_p = pos + 1;
                if constexpr (kMaxDigits > 1) {
                    if (end_p < len && (cc[s[end_p]] & CC_DIGIT)) {
                        ++end_p;
                        if (end_p < len && (cc[s[end_p]] & CC_DIGIT)) ++end_p;
                    }
                }
                if (end_p == len || s[end_p] < 0x80 || (end_p - pos == kMaxDigits)) return end_p;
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

HALO_INTERNAL void tokenize_bytelevel_segment_with_non_ascii(
    const NativeBpeModel& model,
    const uint8_t* s,
    size_t len,
    int32_t chunk_idx,
    uint64_t base_byte_off,
    ThreadBpeScratch& sc,
    std::vector<int32_t>& dst,
    std::vector<FallbackSpan>& fallbacks,
    bool& row_has_fb
) {
    if (len == 0) return;
    if (model.fallback_non_ascii_all) {
        dst.push_back(kFallbackSentinel);
        fallbacks.push_back({base_byte_off, static_cast<uint32_t>(len), chunk_idx});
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

    // Collect merged unsafe intervals using SIMD find_next_non_ascii, cutting only at (?<=[A-Za-z])(?= [A-Za-z]).
    size_t cur_cursor = 0;
    bool cur_slice_non_ascii = false;
    size_t i = 0;
    size_t bad_start = 0;
    size_t bad_end = 0;
    bool have_bad = false;

    auto flush_bad = [&](size_t bs, size_t be) {
        if (cur_cursor < bs) {
            bool has_na = use_bmp_dfa && (find_next_non_ascii(s, cur_cursor, bs) < bs);
            emit_safe_slice(cur_cursor, bs, has_na);
        }
        dst.push_back(kFallbackSentinel);
        fallbacks.push_back({base_byte_off + bs, static_cast<uint32_t>(be - bs), chunk_idx});
        row_has_fb = true;
        cur_cursor = be;
    };

    while (i < len) {
        i = find_next_non_ascii(s, i, len);
        if (i >= len) break;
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
            bool has_na = use_bmp_dfa && (find_next_non_ascii(s, cur_cursor, len) < len);
            emit_safe_slice(cur_cursor, len, has_na);
        }
    } else if (cur_cursor < len) {
        emit_safe_slice(cur_cursor, len, cur_slice_non_ascii);
    }
}

// For SentencePiece docs when no guard/complex added_token contains '\n':
// Cut ONLY at exact newline-run boundaries (never splitting a '\n'+ run, since no token crosses '\n' <-> non-'\n'),
// routing only the individual line(s) containing literal U+2581 or a guard/complex match to Rust fallback.
HALO_INTERNAL void tokenize_spiece_line_carved(
    const NativeBpeModel& model,
    const uint8_t* doc,
    size_t len,
    int32_t chunk_idx,
    uint64_t doc_byte_off,
    bool skip_special,
    bool check_trie,
    ThreadBpeScratch& sc,
    std::vector<int32_t>& dst,
    std::vector<FallbackSpan>& fallbacks,
    bool& row_has_fb
) {
    const bool ascii_subsplit = (model.mode == MODE_SPIECE_ASCII);
    size_t pos = 0;
    while (pos < len) {
        if (doc[pos] == '\n') {
            size_t run_end = pos + 1;
            while (run_end < len && doc[run_end] == '\n') ++run_end;
            tokenize_spiece_segment(model, doc + pos, run_end - pos, ascii_subsplit, sc, dst);
            pos = run_end;
            continue;
        }
        const uint8_t* nl = static_cast<const uint8_t*>(std::memchr(doc + pos, '\n', len - pos));
        const size_t line_end = nl ? static_cast<size_t>(nl - doc) : len;
        const size_t line_len = line_end - pos;
        if (contains_literal_spiece_space(doc + pos, line_len)) {
            dst.push_back(kFallbackSentinel);
            fallbacks.push_back({doc_byte_off + pos, static_cast<uint32_t>(line_len), chunk_idx});
            row_has_fb = true;
            pos = line_end;
            continue;
        }
        if (!check_trie) {
            tokenize_spiece_segment(model, doc + pos, line_len, ascii_subsplit, sc, dst);
            pos = line_end;
            continue;
        }
        auto& hits = sc.split_hits;
        hits.clear();
        bool line_needs_fb = false;
        size_t scan = pos;
        while (scan < line_end) {
            if (!model.trie.is_starter(doc[scan])) {
                ++scan;
                continue;
            }
            auto m = model.trie.longest_match(doc + scan, line_end - scan, skip_special);
            if (m.length > 0) {
                if ((m.flags & (kTrieFlagComplex | kTrieFlagGuard)) != 0 || m.token_id < 0) {
                    line_needs_fb = true;
                    break;
                }
                hits.push_back({scan, scan + m.length, m.token_id});
                scan += m.length;
            } else {
                ++scan;
            }
        }
        if (line_needs_fb) {
            dst.push_back(kFallbackSentinel);
            fallbacks.push_back({doc_byte_off + pos, static_cast<uint32_t>(line_len), chunk_idx});
            row_has_fb = true;
        } else if (hits.empty()) {
            tokenize_spiece_segment(model, doc + pos, line_len, ascii_subsplit, sc, dst);
        } else {
            size_t cursor = pos;
            for (const auto& h : hits) {
                if (cursor < h.start) {
                    tokenize_spiece_segment(model, doc + cursor, h.start - cursor, ascii_subsplit, sc, dst);
                }
                dst.push_back(h.token_id);
                cursor = h.end;
            }
            if (cursor < line_end) {
                tokenize_spiece_segment(model, doc + cursor, line_end - cursor, ascii_subsplit, sc, dst);
            }
        }
        pos = line_end;
    }
}
#endif

#if !defined(HALO_TU) || HALO_TU == 5 || HALO_TU == 6
// ---------------------------------------------------------------------------
// Parallel Tokenization Result Handle (Zero-Init Raw Buffer + Deferred Single-Copy Splice)
// ---------------------------------------------------------------------------

struct RawInt32Buf {
    int32_t* ptr = nullptr;
    size_t len = 0;

    RawInt32Buf() = default;
    ~RawInt32Buf() { reset(); }
    RawInt32Buf(const RawInt32Buf&) = delete;
    RawInt32Buf& operator=(const RawInt32Buf&) = delete;

    void reset() noexcept {
        if (ptr) {
            std::free(ptr);
            ptr = nullptr;
        }
        len = 0;
    }

    bool alloc(size_t n) noexcept {
        reset();
        if (n == 0) return true;
        ptr = static_cast<int32_t*>(std::malloc(n * sizeof(int32_t)));
        if (!ptr) return false;
        len = n;
        return true;
    }
};

struct RawU8Buf {
    uint8_t* ptr = nullptr;
    size_t len = 0;

    RawU8Buf() = default;
    ~RawU8Buf() { reset(); }
    RawU8Buf(const RawU8Buf&) = delete;
    RawU8Buf& operator=(const RawU8Buf&) = delete;

    void reset() noexcept {
        if (ptr) {
            std::free(ptr);
            ptr = nullptr;
        }
        len = 0;
    }

    bool alloc(size_t n) noexcept {
        reset();
        if (n == 0) return true;
        ptr = static_cast<uint8_t*>(std::malloc(n));
        if (!ptr) return false;
        len = n;
        return true;
    }
};

struct TaskOut {
    std::vector<int32_t> tokens;
    std::vector<int32_t> row_lens;
    std::vector<uint8_t> row_has_fb;
    std::vector<FallbackSpan> fallbacks;
};

struct TokenizeResult {
    RawInt32Buf tokens;
    RawU8Buf mask;
    std::vector<int64_t> row_offsets;    // length = out_rows + 1
    std::vector<int32_t> row_offsets32;  // populated when total_tokens <= INT32_MAX for zero-copy ListArray
    std::vector<FallbackSpan> fallbacks;
    // Retained only when !fallbacks.empty() so splice_fallbacks writes directly into final tokens in ONE copy!
    std::vector<TaskOut> pending_tasks;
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

inline void read_arrow_str_bounds(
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

HALO_INTERNAL TokenizeResult* tokenize_arrow_chunks_impl(
    const NativeBpeModel& model,
    const ArrowStringChunk* chunks,
    int32_t n_chunks,
    const int64_t* indices_ptr,
    int64_t num_rows,
    int32_t max_length,
    int32_t eos_id,
    int split_special_tokens,
    int num_threads
);

HALO_INTERNAL void splice_fallbacks_impl(
    TokenizeResult& res,
    const int32_t* fb_tokens,
    const int64_t* fb_offsets,
    int64_t num_fb,
    int32_t max_length,
    int32_t eos_id,
    int num_threads
);
#endif

#if !defined(HALO_TU) || HALO_TU == 5
static inline void tokenize_one_document(
    const NativeBpeModel& model,
    const uint8_t* doc,
    size_t len,
    int32_t chunk_idx,
    uint64_t doc_byte_off,
    bool skip_special,
    ThreadBpeScratch& sc,
    std::vector<int32_t>& dst,
    std::vector<FallbackSpan>& fallbacks,
    bool& row_has_fb
) {
    const bool is_spiece = (model.mode == MODE_SPIECE_ASCII || model.mode == MODE_SPIECE_FULL);
    const PrescanFlags pf = simd_prescan_doc(
        doc,
        len,
        model.trie.starter_bytes(),
        model.trie.num_starters(),
        model.trie.starter_bitmap(),
        model.trie.starter_lo_mask(),
        model.trie.starter_hi_mask()
    );

    // Ultra-fast path: no added_token starters and (pure ASCII or SentencePiece without literal ▁)
    if (!pf.has_starter) {
        if (!is_spiece) {
            if (!pf.has_non_ascii) {
                dispatch_ascii_bytelevel(model, doc, len, sc, dst);
            } else {
                tokenize_bytelevel_segment_with_non_ascii(
                    model, doc, len, chunk_idx, doc_byte_off, sc, dst, fallbacks, row_has_fb);
            }
            return;
        } else {
            if (pf.has_non_ascii && contains_literal_spiece_space(doc, len)) {
                if (!model.any_guard_has_nl) {
                    tokenize_spiece_line_carved(
                        model, doc, len, chunk_idx, doc_byte_off, skip_special, false, sc, dst, fallbacks, row_has_fb);
                } else {
                    dst.push_back(kFallbackSentinel);
                    fallbacks.push_back({doc_byte_off, static_cast<uint32_t>(len), chunk_idx});
                    row_has_fb = true;
                }
                return;
            }
            tokenize_spiece_segment(model, doc, len, model.mode == MODE_SPIECE_ASCII, sc, dst);
            return;
        }
    }

    // Document contains at least one starter byte: scan LeftmostLongest in prefix-trie.
    if (is_spiece && pf.has_non_ascii && contains_literal_spiece_space(doc, len)) {
        if (!model.any_guard_has_nl) {
            tokenize_spiece_line_carved(
                model, doc, len, chunk_idx, doc_byte_off, skip_special, true, sc, dst, fallbacks, row_has_fb);
        } else {
            dst.push_back(kFallbackSentinel);
            fallbacks.push_back({doc_byte_off, static_cast<uint32_t>(len), chunk_idx});
            row_has_fb = true;
        }
        return;
    }

    // First verify no guard or complex added token triggers; on SentencePiece without '\n' guards, carve only the line.
    // While scanning, record exact literal added_token split points into reusable sc.split_hits.
    auto& hits = sc.split_hits;
    hits.clear();
    size_t scan = 0;
    while (scan < len) {
        if (!model.trie.is_starter(doc[scan])) {
            ++scan;
            continue;
        }
        auto m = model.trie.longest_match(doc + scan, len - scan, skip_special);
        if (m.length > 0) {
            if ((m.flags & (kTrieFlagComplex | kTrieFlagGuard)) != 0 || m.token_id < 0) {
                if (is_spiece && !model.any_guard_has_nl) {
                    tokenize_spiece_line_carved(
                        model, doc, len, chunk_idx, doc_byte_off, skip_special, true, sc, dst, fallbacks, row_has_fb);
                } else {
                    dst.push_back(kFallbackSentinel);
                    fallbacks.push_back({doc_byte_off, static_cast<uint32_t>(len), chunk_idx});
                    row_has_fb = true;
                }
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
            bool seg_non_ascii = pf.has_non_ascii && (find_next_non_ascii(doc, seg_start, seg_end) < seg_end);
            if (!seg_non_ascii) {
                dispatch_ascii_bytelevel(model, doc + seg_start, seg_len, sc, dst);
            } else {
                tokenize_bytelevel_segment_with_non_ascii(
                    model, doc + seg_start, seg_len, chunk_idx, doc_byte_off + seg_start, sc, dst, fallbacks, row_has_fb);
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

static inline bool arrow_is_valid(const uint8_t* bitmap, int64_t idx) noexcept {
    if (!bitmap) return true;
    return ((bitmap[idx >> 3] >> (idx & 7)) & 1) != 0;
}

HALO_INTERNAL TokenizeResult* tokenize_arrow_chunks_impl(
    const NativeBpeModel& model,
    const ArrowStringChunk* chunks,
    int32_t n_chunks,
    const int64_t* indices_ptr,
    int64_t num_rows,
    int32_t max_length,
    int32_t eos_id,
    int split_special_tokens,
    int num_threads
) {
    auto* res = new TokenizeResult();
    if (num_rows <= 0 || n_chunks <= 0) {
        res->row_offsets.push_back(0);
        res->row_offsets32.push_back(0);
        return res;
    }

    // Build chunk row prefix sums and byte totals for multi-chunk zero-copy access.
    std::vector<int64_t> chunk_row_ends(static_cast<size_t>(n_chunks), 0);
    std::vector<int64_t> chunk_byte_starts(static_cast<size_t>(n_chunks), 0);
    std::vector<int64_t> chunk_byte_ends(static_cast<size_t>(n_chunks), 0);
    int64_t acc_rows = 0;
    int64_t total_input_bytes = 0;
    for (int32_t c = 0; c < n_chunks; ++c) {
        acc_rows += chunks[c].length;
        chunk_row_ends[static_cast<size_t>(c)] = acc_rows;
        if (!indices_ptr && chunks[c].length > 0) {
            int64_t s0 = 0, e0 = 0, s1 = 0, e1 = 0;
            read_arrow_str_bounds(chunks[c].offsets_ptr, chunks[c].is_large, chunks[c].array_offset, s0, e0);
            read_arrow_str_bounds(
                chunks[c].offsets_ptr, chunks[c].is_large, chunks[c].array_offset + chunks[c].length - 1, s1, e1);
            chunk_byte_starts[static_cast<size_t>(c)] = s0;
            total_input_bytes += std::max<int64_t>(0, e1 - s0);
        }
        chunk_byte_ends[static_cast<size_t>(c)] = total_input_bytes;
    }

    auto locate_chunk = [&](int64_t global_phys, int32_t& out_ci, int64_t& out_local) noexcept {
        if (n_chunks == 1) {
            out_ci = 0;
            out_local = global_phys;
            return;
        }
        const int64_t* it = std::upper_bound(chunk_row_ends.data(), chunk_row_ends.data() + n_chunks, global_phys);
        out_ci = static_cast<int32_t>(it - chunk_row_ends.data());
        if (out_ci >= n_chunks) out_ci = n_chunks - 1;
        out_local = (out_ci == 0) ? global_phys : (global_phys - chunk_row_ends[static_cast<size_t>(out_ci - 1)]);
    };

    const int threads = std::max(1, std::min<int>(num_threads, static_cast<int>(num_rows)));
    const bool add_eos = (eos_id >= 0);
    const bool do_truncate = (max_length > 0);
    const int32_t cap = do_truncate ? (add_eos ? std::max(0, max_length - 1) : max_length) : INT32_MAX;
    const bool skip_special = (split_special_tokens != 0);

    // Fine-grained byte-balanced work-stealing tasks (eliminates straggler tail imbalance while keeping alloc count low).
    const int64_t n_tasks = (threads == 1 || num_rows < 2048)
                                ? static_cast<int64_t>(threads)
                                : std::min<int64_t>(num_rows, static_cast<int64_t>(threads) * 4);
    std::vector<int64_t> bounds(static_cast<size_t>(n_tasks + 1), 0);
    bounds[static_cast<size_t>(n_tasks)] = num_rows;
    if (n_tasks > 1) {
        if (!indices_ptr && total_input_bytes > 0) {
            for (int64_t k = 1; k < n_tasks; ++k) {
                int64_t target_b = (total_input_bytes * k) / n_tasks;
                // Locate chunk holding target_b
                int32_t ci = 0;
                while (ci + 1 < n_chunks && chunk_byte_ends[static_cast<size_t>(ci)] < target_b) ++ci;
                int64_t base_b = (ci == 0) ? 0 : chunk_byte_ends[static_cast<size_t>(ci - 1)];
                int64_t want_in_chunk = chunk_byte_starts[static_cast<size_t>(ci)] + (target_b - base_b);
                int64_t lo = 0, hi = chunks[ci].length;
                while (lo < hi) {
                    int64_t mid = (lo + hi) >> 1;
                    int64_t ms = 0, me = 0;
                    read_arrow_str_bounds(chunks[ci].offsets_ptr, chunks[ci].is_large, chunks[ci].array_offset + mid, ms, me);
                    if (me < want_in_chunk) lo = mid + 1;
                    else hi = mid;
                }
                int64_t global_r = ((ci == 0) ? 0 : chunk_row_ends[static_cast<size_t>(ci - 1)]) + lo;
                if (global_r > num_rows) global_r = num_rows;
                bounds[static_cast<size_t>(k)] = std::max(bounds[static_cast<size_t>(k - 1)], global_r);
            }
        } else {
            for (int64_t k = 1; k < n_tasks; ++k) bounds[static_cast<size_t>(k)] = (num_rows * k) / n_tasks;
        }
    }

    std::vector<TaskOut> tasks(static_cast<size_t>(n_tasks));
    std::atomic<int64_t> next_task{0};

    auto run_worker = [&]() {
        thread_local ThreadBpeScratch sc;
        sc.reset_ephemeral_cache();

        while (true) {
            const int64_t tid = next_task.fetch_add(1, std::memory_order_relaxed);
            if (tid >= n_tasks) break;

            const int64_t r_start = bounds[static_cast<size_t>(tid)];
            const int64_t r_end = bounds[static_cast<size_t>(tid + 1)];
            if (r_start >= r_end) continue;

            TaskOut& wo = tasks[static_cast<size_t>(tid)];
            const int64_t n_local = r_end - r_start;
            wo.row_lens.reserve(static_cast<size_t>(n_local));
            wo.row_has_fb.reserve(static_cast<size_t>(n_local));
            wo.tokens.reserve(static_cast<size_t>(
                (!indices_ptr && total_input_bytes > 0)
                    ? (static_cast<size_t>(total_input_bytes / n_tasks) / 3 + static_cast<size_t>(n_local) + 64)
                    : static_cast<size_t>(n_local) * 64
            ));

            for (int64_t r = r_start; r < r_end; ++r) {
                int64_t gphys = indices_ptr ? indices_ptr[r] : r;
                int32_t ci = 0;
                int64_t local_r = 0;
                locate_chunk(gphys, ci, local_r);
                const ArrowStringChunk& ch = chunks[ci];
                int64_t phys = ch.array_offset + local_r;
                if (!arrow_is_valid(ch.null_bitmap_ptr, phys)) continue;
                int64_t s_off = 0, e_off = 0;
                read_arrow_str_bounds(ch.offsets_ptr, ch.is_large, phys, s_off, e_off);
                if (e_off <= s_off) continue;

                // Tokenize DIRECTLY into wo.tokens (eliminates per-document row_buf copy!).
                const size_t tok_start = wo.tokens.size();
                bool has_fb = false;
                tokenize_one_document(
                    model,
                    ch.data_ptr + s_off,
                    static_cast<size_t>(e_off - s_off),
                    ci,
                    static_cast<uint64_t>(s_off),
                    skip_special,
                    sc,
                    wo.tokens,
                    wo.fallbacks,
                    has_fb
                );

                size_t rlen = wo.tokens.size() - tok_start;
                if (!has_fb) {
                    if (do_truncate && rlen > static_cast<size_t>(cap)) {
                        rlen = static_cast<size_t>(cap);
                        wo.tokens.resize(tok_start + rlen);
                    }
                    if (add_eos) {
                        wo.tokens.push_back(eos_id);
                        ++rlen;
                    }
                    if (rlen == 0) continue;
                    wo.row_lens.push_back(static_cast<int32_t>(rlen));
                    wo.row_has_fb.push_back(0);
                } else {
                    // Defer truncation & EOS until fallback spans are spliced in exact order
                    wo.row_lens.push_back(static_cast<int32_t>(rlen));
                    wo.row_has_fb.push_back(1);
                }
            }
        }
    };

    if (threads == 1) {
        run_worker();
    } else {
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(threads));
        for (int t = 0; t < threads; ++t) pool.emplace_back(run_worker);
        for (auto& th : pool) th.join();
    }

    // Compute prefix sums across tasks
    size_t total_toks = 0;
    size_t total_rows = 0;
    size_t total_fbs = 0;
    std::vector<size_t> tok_starts(static_cast<size_t>(n_tasks), 0);
    for (int64_t k = 0; k < n_tasks; ++k) {
        tok_starts[static_cast<size_t>(k)] = total_toks;
        total_toks += tasks[static_cast<size_t>(k)].tokens.size();
        total_rows += tasks[static_cast<size_t>(k)].row_lens.size();
        total_fbs += tasks[static_cast<size_t>(k)].fallbacks.size();
    }

    if (total_fbs > 0) {
        // DEFERRED SINGLE-COPY SPLICE: keep per-task tokens intact (ZERO intermediate 450 MB alloc/copy!).
        res->needs_splice = true;
        res->fallbacks.reserve(total_fbs);
        for (int64_t k = 0; k < n_tasks; ++k) {
            const auto& wo = tasks[static_cast<size_t>(k)];
            res->fallbacks.insert(res->fallbacks.end(), wo.fallbacks.begin(), wo.fallbacks.end());
        }
        res->pending_tasks.swap(tasks);
        res->row_offsets.assign(1, 0);
        return res;
    }

    // Zero-fallback path: allocate ONE uninitialized RawInt32Buf (no single-threaded memset(0)!) and parallel memcpy.
    if (!res->tokens.alloc(total_toks)) {
        delete res;
        return nullptr;
    }
    if (threads == 1 || total_toks < 65536) {
        for (int64_t k = 0; k < n_tasks; ++k) {
            const auto& tv = tasks[static_cast<size_t>(k)].tokens;
            if (!tv.empty()) {
                std::memcpy(res->tokens.ptr + tok_starts[static_cast<size_t>(k)], tv.data(), tv.size() * sizeof(int32_t));
            }
        }
    } else {
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(threads));
        for (int t = 0; t < threads; ++t) {
            pool.emplace_back([&, t]() {
                const int64_t k0 = (n_tasks * t) / threads;
                const int64_t k1 = (n_tasks * (t + 1)) / threads;
                for (int64_t k = k0; k < k1; ++k) {
                    const auto& tv = tasks[static_cast<size_t>(k)].tokens;
                    if (!tv.empty()) {
                        std::memcpy(
                            res->tokens.ptr + tok_starts[static_cast<size_t>(k)],
                            tv.data(),
                            tv.size() * sizeof(int32_t));
                    }
                }
            });
        }
        for (auto& th : pool) th.join();
    }

    res->row_offsets.resize(total_rows + 1);
    res->row_offsets[0] = 0;
    int64_t acc = 0;
    size_t ridx = 0;
    for (int64_t k = 0; k < n_tasks; ++k) {
        for (int32_t rl : tasks[static_cast<size_t>(k)].row_lens) {
            acc += rl;
            res->row_offsets[++ridx] = acc;
        }
    }
    res->refresh_offsets32();
    return res;
}

HALO_INTERNAL void splice_fallbacks_impl(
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

    const auto& tasks = res.pending_tasks;
    const size_t n_tasks = tasks.size();

    // Pass 1 (<1 ms): compute exact final output offsets directly over pending_tasks (zero intermediate buffer!).
    struct TaskSplicePlan {
        int64_t out_tok_base = 0;
        size_t out_row_base = 0;
        std::vector<int64_t> row_out_rel;
        std::vector<int32_t> row_out_len;
        std::vector<int64_t> row_fb_start;
    };
    std::vector<TaskSplicePlan> plans(n_tasks);
    int64_t fb_cursor = 0;
    int64_t total_out_toks = 0;
    size_t kept_rows = 0;

    for (size_t k = 0; k < n_tasks; ++k) {
        const auto& wo = tasks[k];
        auto& pl = plans[k];
        pl.out_tok_base = total_out_toks;
        pl.out_row_base = kept_rows;
        const size_t nr = wo.row_lens.size();
        pl.row_out_rel.resize(nr);
        pl.row_out_len.resize(nr);
        pl.row_fb_start.resize(nr, 0);
        size_t src_pos = 0;
        int64_t task_toks = 0;
        for (size_t r = 0; r < nr; ++r) {
            const int32_t slen = wo.row_lens[r];
            if (!wo.row_has_fb[r]) {
                pl.row_out_rel[r] = task_toks;
                pl.row_out_len[r] = slen;
                task_toks += slen;
                ++kept_rows;
                src_pos += static_cast<size_t>(slen);
                continue;
            }
            pl.row_fb_start[r] = fb_cursor;
            int64_t raw_len = 0;
            const int32_t* sp = wo.tokens.data() + src_pos;
            for (int32_t j = 0; j < slen; ++j) {
                if (sp[j] == kFallbackSentinel) {
                    if (fb_cursor < num_fb) {
                        raw_len += (fb_offsets[fb_cursor + 1] - fb_offsets[fb_cursor]);
                        ++fb_cursor;
                    }
                } else {
                    ++raw_len;
                }
            }
            src_pos += static_cast<size_t>(slen);
            if (do_truncate && raw_len > cap) raw_len = cap;
            if (add_eos) ++raw_len;
            pl.row_out_rel[r] = task_toks;
            pl.row_out_len[r] = static_cast<int32_t>(raw_len);
            if (raw_len > 0) {
                task_toks += raw_len;
                ++kept_rows;
            }
        }
        total_out_toks += task_toks;
    }

    // Allocate ONE single uninitialized RawInt32Buf (zero single-threaded memset(0)!)
    if (!res.tokens.alloc(static_cast<size_t>(total_out_toks))) {
        return;
    }
    res.row_offsets.resize(kept_rows + 1);
    res.row_offsets[0] = 0;
    {
        size_t o = 0;
        int64_t acc = 0;
        for (size_t k = 0; k < n_tasks; ++k) {
            for (int32_t rl : plans[k].row_out_len) {
                if (rl > 0) {
                    acc += rl;
                    res.row_offsets[++o] = acc;
                }
            }
        }
    }

    // Pass 2 (parallel across threads): single-copy stitch directly from pending_tasks + fb_tokens into res.tokens.ptr!
    const int threads = std::max(1, std::min<int>(num_threads, static_cast<int>(n_tasks)));
    auto splice_worker = [&](int tid) {
        const size_t k0 = (n_tasks * static_cast<size_t>(tid)) / static_cast<size_t>(threads);
        const size_t k1 = (n_tasks * static_cast<size_t>(tid + 1)) / static_cast<size_t>(threads);
        for (size_t k = k0; k < k1; ++k) {
            const auto& wo = tasks[k];
            const auto& pl = plans[k];
            const size_t nr = wo.row_lens.size();
            size_t src_pos = 0;
            size_t r = 0;
            while (r < nr) {
                if (!wo.row_has_fb[r]) {
                    // Batch-copy contiguous runs of non-fallback rows in ONE single memcpy!
                    const size_t run_src = src_pos;
                    const int64_t run_dst = pl.out_tok_base + pl.row_out_rel[r];
                    size_t run_toks = 0;
                    while (r < nr && !wo.row_has_fb[r]) {
                        run_toks += static_cast<size_t>(wo.row_lens[r]);
                        src_pos += static_cast<size_t>(wo.row_lens[r]);
                        ++r;
                    }
                    if (run_toks > 0) {
                        std::memcpy(res.tokens.ptr + run_dst, wo.tokens.data() + run_src, run_toks * sizeof(int32_t));
                    }
                    continue;
                }
                const int32_t slen = wo.row_lens[r];
                const int32_t rl = pl.row_out_len[r];
                const int32_t* sp = wo.tokens.data() + src_pos;
                src_pos += static_cast<size_t>(slen);
                if (rl > 0) {
                    int32_t* dst = res.tokens.ptr + pl.out_tok_base + pl.row_out_rel[r];
                    int32_t max_body = add_eos ? (rl - 1) : rl;
                    int32_t written = 0;
                    int64_t fc = pl.row_fb_start[r];
                    for (int32_t j = 0; j < slen && written < max_body; ++j) {
                        int32_t tok = sp[j];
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
                ++r;
            }
            // Release per-task token arena inside this worker thread in parallel (avoids serial munmap on thread 0).
            std::vector<int32_t>().swap(res.pending_tasks[k].tokens);
            std::vector<int32_t>().swap(res.pending_tasks[k].row_lens);
            std::vector<uint8_t>().swap(res.pending_tasks[k].row_has_fb);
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

    res.pending_tasks.clear();
    res.pending_tasks.shrink_to_fit();
    res.fallbacks.clear();
    res.needs_splice = false;
    res.refresh_offsets32();
}
#endif

#if !defined(HALO_TU) || HALO_TU == 6
alignas(64) HALO_INTERNAL uint8_t g_ucd_bmp[65536];
HALO_INTERNAL bool g_ucd_bmp_ready = false;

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
#endif

}  // namespace halo_native

#if !defined(HALO_TU) || HALO_TU == 6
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

void* halo_bpe_load_json_mt(
    const char* json_bytes,
    size_t json_len,
    int num_threads,
    int* out_mode,
    size_t* out_vocab,
    size_t* out_merges,
    size_t* out_json_added
) {
    auto* m = new halo_native::NativeBpeModel();
    if (!m->compile_from_json(json_bytes, json_len, num_threads)) {
        delete m;
        if (out_mode) *out_mode = halo_native::MODE_UNSUPPORTED;
        return nullptr;
    }
    if (out_mode) *out_mode = static_cast<int>(m->mode);
    if (out_vocab) *out_vocab = m->vocab_size;
    if (out_merges) *out_merges = m->merge_count;
    if (out_json_added) *out_json_added = m->json_added_count;
    return m;
}

void* halo_bpe_load_json(const char* json_bytes, size_t json_len, int* out_mode, size_t* out_vocab, size_t* out_merges) {
    return halo_bpe_load_json_mt(json_bytes, json_len, 0, out_mode, out_vocab, out_merges, nullptr);
}

void halo_bpe_free(void* model_ptr) {
    delete static_cast<halo_native::NativeBpeModel*>(model_ptr);
}

void* halo_bpe_tokenize_arrow_chunks(
    void* model_ptr,
    const halo_native::ArrowStringChunk* chunks,
    int32_t n_chunks,
    const int64_t* indices_ptr,
    int64_t num_rows,
    int32_t max_length,
    int32_t eos_id,
    int split_special_tokens,
    int num_threads
) {
    auto* model = static_cast<const halo_native::NativeBpeModel*>(model_ptr);
    if (!model || model->mode == halo_native::MODE_UNSUPPORTED) return nullptr;
    return halo_native::tokenize_arrow_chunks_impl(
        *model, chunks, n_chunks, indices_ptr, num_rows, max_length, eos_id, split_special_tokens, num_threads);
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
    halo_native::ArrowStringChunk ch{data_ptr, offsets_ptr, null_bitmap_ptr, array_offset, num_rows, is_large};
    return halo_bpe_tokenize_arrow_chunks(
        model_ptr, &ch, 1, indices_ptr, num_rows, max_length, eos_id, split_special_tokens, num_threads);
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
    *out_tokens = (res->tokens.len == 0) ? nullptr : res->tokens.ptr;
    *out_num_tokens = static_cast<int64_t>(res->tokens.len);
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

void halo_tok_result_copy_fallbacks_ex(
    void* res_ptr, int32_t* out_chunks, uint64_t* out_starts, uint32_t* out_lens
) {
    auto* res = static_cast<const halo_native::TokenizeResult*>(res_ptr);
    for (size_t i = 0; i < res->fallbacks.size(); ++i) {
        out_chunks[i] = res->fallbacks[i].chunk_idx;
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

const uint8_t* halo_tok_result_build_mask(void* res_ptr, int num_threads) {
    auto* res = static_cast<halo_native::TokenizeResult*>(res_ptr);
    const size_t n = res->tokens.len;
    if (n == 0) return nullptr;
    if (res->mask.len == n && res->mask.ptr != nullptr) return res->mask.ptr;
    if (!res->mask.alloc(n)) return nullptr;
    const int threads = std::max(1, num_threads);
    if (threads == 1 || n < 262144) {
        std::memset(res->mask.ptr, 1, n);
    } else {
        auto fill_slice = [&](int t) {
            const size_t s = (n * static_cast<size_t>(t)) / static_cast<size_t>(threads);
            const size_t e = (n * static_cast<size_t>(t + 1)) / static_cast<size_t>(threads);
            if (e > s) std::memset(res->mask.ptr + s, 1, e - s);
        };
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(threads));
        for (int t = 0; t < threads; ++t) pool.emplace_back(fill_slice, t);
        for (auto& th : pool) th.join();
    }
    return res->mask.ptr;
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
#endif
